#!/usr/bin/env python3
"""
List (and optionally download) files for candidate label-free datasets.

  Zenodo 17131745 : processed MaxQuant (DDA) + DIA-NN (DIA) peptide/protein
                    summaries for the PYE plasma benchmark (PXD056598)
  PRIDE projects  : file lists, to see whether processed search outputs
                    (DIA-NN report, MaxQuant evidence/peptides, *.tsv) exist

Usage
  python 05_list_datasets.py                       # list everything
  python 05_list_datasets.py --download PATTERN    # download Zenodo files
                                                   # whose name contains PATTERN
Output: results/dataset_files.csv ; downloads go to
        /scratch/alpine/$USER/shadow_omics/raw/pye/
"""
import argparse, csv, os, sys, requests

ZENODO = "17131745"
PRIDE = ["PXD056598", "PXD053154", "PXD001819", "PXD028735"]
PROCESSED_HINT = ("report", "evidence", "peptide", "protein", "pg_matrix",
                  "pr_matrix", ".tsv", ".txt", ".csv", ".parquet", ".zip", "mzTab")


def zenodo_files(rec):
    r = requests.get(f"https://zenodo.org/api/records/{rec}", timeout=60)
    r.raise_for_status()
    j = r.json()
    print(f"\nZenodo {rec}: {j.get('metadata', {}).get('title', '?')}")
    print(f"  license: {j.get('metadata', {}).get('license', {})}")
    out = []
    for f in j.get("files", []):
        name = f.get("key") or f.get("filename")
        size = f.get("size") or f.get("filesize") or 0
        link = (f.get("links") or {}).get("self") or (f.get("links") or {}).get("download")
        out.append(("zenodo:" + rec, name, size, link))
    return out


def pride_files(acc):
    urls = [f"https://www.ebi.ac.uk/pride/ws/archive/v3/projects/{acc}/files?pageSize=1000&page=0",
            f"https://www.ebi.ac.uk/pride/ws/archive/v2/files/byProject?accession={acc}"]
    for u in urls:
        try:
            r = requests.get(u, timeout=60)
            if r.status_code != 200:
                continue
            j = r.json()
            items = j if isinstance(j, list) else j.get("_embedded", {}).get("files", j.get("files", []))
            out = []
            for f in items:
                name = f.get("fileName") or f.get("name")
                size = f.get("fileSizeBytes") or f.get("fileSize") or 0
                cat = (f.get("fileCategory") or {}).get("value", "")
                loc = ""
                for l in f.get("publicFileLocations", []) or []:
                    if "ftp" in (l.get("value") or "") or "http" in (l.get("value") or ""):
                        loc = l.get("value"); break
                out.append((f"pride:{acc}:{cat}", name, size, loc))
            if out:
                return out
        except Exception as e:
            print(f"  {acc}: {u} failed ({e})")
    return [(f"pride:{acc}", "COULD_NOT_LIST", 0, "")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", default=None, help="substring of Zenodo file names to download")
    ap.add_argument("--dest", default=os.path.expandvars("/scratch/alpine/$USER/shadow_omics/raw/pye"))
    a = ap.parse_args()

    rows = zenodo_files(ZENODO)
    for acc in PRIDE:
        fl = pride_files(acc)
        n = len(fl); tot = sum(int(x[2] or 0) for x in fl) / 1e9
        proc = [x for x in fl if any(h in (x[1] or "").lower() for h in PROCESSED_HINT)
                and not (x[1] or "").lower().endswith((".raw", ".d.zip", ".wiff", ".wiff.scan", ".mzml"))]
        print(f"\nPRIDE {acc}: {n} files, {tot:.1f} GB; candidate processed files: {len(proc)}")
        for x in proc[:25]:
            print(f"   {x[1]}  ({int(x[2] or 0)/1e6:.1f} MB)")
        rows += fl

    print("\nZenodo files:")
    for x in rows:
        if x[0].startswith("zenodo"):
            print(f"   {x[1]}  ({int(x[2] or 0)/1e6:.1f} MB)")

    os.makedirs("results", exist_ok=True)
    with open("results/dataset_files.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source", "file", "bytes", "url"]); w.writerows(rows)
    print("\nwrote results/dataset_files.csv")

    if a.download:
        os.makedirs(a.dest, exist_ok=True)
        for src, name, size, link in rows:
            if src.startswith("zenodo") and a.download.lower() in name.lower() and link:
                dest = os.path.join(a.dest, name)
                if os.path.exists(dest):
                    print("skip", dest); continue
                print(f"downloading {name} ({int(size)/1e6:.1f} MB)")
                with requests.get(link, stream=True, timeout=600) as r:
                    r.raise_for_status()
                    with open(dest, "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
        print("DONE downloads ->", a.dest)


if __name__ == "__main__":
    sys.exit(main())
