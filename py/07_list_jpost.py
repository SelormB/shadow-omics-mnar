#!/usr/bin/env python3
"""
List files in the main PYE deposit (ProteomeXchange PXD056598 / jPOST
JPST003358) to find per-run processed outputs (DIA-NN report.tsv /
report.parquet, MaxQuant evidence.txt / peptides.txt).

1. Read the ProteomeXchange dataset XML to get the repository FTP/HTTP link.
2. Walk that location (FTP or HTTP index) and list files with sizes.
Writes results/jpost_files.csv
"""
import csv, ftplib, os, re, sys, urllib.parse
import requests

PX = "PXD056598"
HINTS = ("report", "evidence", "peptides", "proteingroups", "pg_matrix", "pr_matrix",
         "summary", "parameters", ".tsv", ".parquet", ".txt", "combined", "sdrf")


def px_links():
    url = f"https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID={PX}&outputMode=XML"
    r = requests.get(url, timeout=60); r.raise_for_status()
    links = re.findall(r'value="((?:ftp|https?)://[^"]+)"', r.text)
    print("ProteomeXchange links:"); [print("  ", l) for l in links]
    return links


def walk_ftp(url, rows, depth=0, max_depth=4):
    p = urllib.parse.urlparse(url)
    ftp = ftplib.FTP(p.hostname, timeout=60); ftp.login()
    def rec(path, d):
        try:
            entries = list(ftp.mlsd(path))
        except Exception:
            entries = [(n, {"type": "file"}) for n in ftp.nlst(path)]
        for name, facts in entries:
            if name in (".", ".."):
                continue
            full = f"{path.rstrip('/')}/{name}"
            if facts.get("type") == "dir" and d < max_depth:
                rec(full, d + 1)
            elif facts.get("type") != "dir":
                rows.append((f"ftp://{p.hostname}{full}", int(facts.get("size", 0) or 0)))
    rec(p.path, depth)
    ftp.quit()


def walk_http(url, rows, depth=0, max_depth=3, seen=None):
    seen = seen or set()
    if url in seen or depth > max_depth:
        return
    seen.add(url)
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        return
    for href in re.findall(r'href="([^"?#]+)"', r.text):
        if href.startswith(("/", "..", "http")) and not href.startswith(url):
            continue
        full = urllib.parse.urljoin(url, href)
        if full.endswith("/"):
            walk_http(full, rows, depth + 1, max_depth, seen)
        else:
            rows.append((full, 0))


def main():
    rows = []
    for l in px_links():
        try:
            if l.startswith("ftp://"):
                walk_ftp(l, rows)
            elif "jpost" in l or "biosciencedbc" in l:
                walk_http(l if l.endswith("/") else l + "/", rows)
        except Exception as e:
            print("  could not list", l, "->", e)
    rows = sorted(set(rows))
    os.makedirs("results", exist_ok=True)
    with open("results/jpost_files.csv", "w", newline="") as f:
        csv.writer(f).writerows([("url", "bytes")] + rows)
    raw_ext = (".raw", ".d.zip", ".wiff", ".wiff.scan", ".mzml", ".raw.zip")
    proc = [r for r in rows if any(h in r[0].lower() for h in HINTS)
            and not r[0].lower().endswith(raw_ext)]
    print(f"\n{len(rows)} files listed; {len(proc)} look like processed outputs:")
    for u, s in proc[:200]:
        print(f"  {s/1e6:10.1f} MB  {u}")
    print("\nwrote results/jpost_files.csv")


if __name__ == "__main__":
    sys.exit(main())
