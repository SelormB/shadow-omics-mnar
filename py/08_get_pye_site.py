#!/usr/bin/env python3
"""
Download DIA-NN report.tsv files for one site/setup at all three dilutions
from jPOST JPST003358, then summarise them.

  python 08_get_pye_site.py --list             # show available site_setup prefixes
  python 08_get_pye_site.py --site D --setup Vanq_ex

For each dilution file: runs (names), precursors, species split, and the
precursor x run missing rate by species -- the MNAR gradient check.
Writes results/pye_site_<site>_<setup>.txt
"""
import argparse, csv, ftplib, os, re, sys
import pandas as pd

HOST, ROOT = "ftp.jpostdb.org", "/JPST003358/JPST003358"
RAW = os.path.expandvars("/scratch/alpine/$USER/shadow_omics/raw/pye_sites")


def prefixes():
    rows = list(csv.reader(open("results/jpost_files.csv")))[1:]
    names = [os.path.basename(r[0]) for r in rows]
    combos = sorted({re.sub(r"^([A-Z])\d_", r"\1_", re.match(r"^([A-Z]\d_.+?)_report\.tsv$", n).group(1))
                     for n in names if re.match(r"^[A-Z]\d_.+?_report\.tsv$", n)
                     and "fragpipe" not in n})
    return names, combos


def url_for(name):
    for r in list(csv.reader(open("results/jpost_files.csv")))[1:]:
        if os.path.basename(r[0]) == name:
            return r[0]
    return None


def fetch(ftp, name, dest):
    """Use the exact path from the listing; cd into the directory step by step
    (the listing had a double slash) and RETR the bare file name."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("skip", dest); return
    url = url_for(name)
    path = url.split(HOST, 1)[1] if url else f"{ROOT}/{name}"
    parts = [p for p in os.path.dirname(path).split("/") if p]
    tried = []
    for variant in (parts, parts[-1:], []):
        try:
            ftp.cwd("/")
            for p in variant:
                ftp.cwd(p)
            try:
                size = ftp.size(name) or 0
            except Exception:
                size = 0
            print(f"downloading {name} ({size/1e6:.1f} MB) from /{'/'.join(variant)}")
            with open(dest + ".part", "wb") as fh:
                ftp.retrbinary(f"RETR {name}", fh.write, blocksize=1 << 20)
            os.replace(dest + ".part", dest)
            return
        except ftplib.all_errors as e:
            tried.append(f"/{'/'.join(variant)}: {e}")
    raise RuntimeError(f"could not download {name}; tried " + " | ".join(tried))


def species(pn):
    s = str(pn).upper()
    if "_ECOLI" in s: return "ECOLI"
    if "_YEAST" in s: return "YEAST"
    if "_HUMAN" in s: return "HUMAN"
    return "OTHER"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--site", default="D")
    ap.add_argument("--setup", default="Vanq_ex")
    a = ap.parse_args()
    names, combos = prefixes()
    if a.list:
        print("site_setup combinations with a DIA-NN report.tsv (dilution digit removed):")
        for c in combos:
            have = [d for d in "139" if f"{c[0]}{d}{c[1:]}_report.tsv" in names]
            print(f"  {c:30s} dilutions: {','.join(have)}")
        return

    os.makedirs(RAW, exist_ok=True)
    ftp = ftplib.FTP(HOST, timeout=120); ftp.login()
    out = []
    def say(s=""):
        print(s); out.append(s)
    for d in "139":
        name = f"{a.site}{d}_{a.setup}_report.tsv"
        if name not in names:
            say(f"PYE{d}: {name} not in deposit"); continue
        dest = os.path.join(RAW, name)
        fetch(ftp, name, dest)
        hdr = pd.read_csv(dest, sep="\t", nrows=0).columns.tolist()
        need = [c for c in ("Run", "Protein.Names", "Protein.Group", "Precursor.Id",
                            "Modified.Sequence", "Precursor.Quantity", "Precursor.Normalised",
                            "Q.Value") if c in hdr]
        df = pd.read_csv(dest, sep="\t", usecols=need, low_memory=False)
        say("=" * 90)
        say(f"PYE{d}  {name}: {len(df):,} rows; columns used {need}")
        say(f"all columns ({len(hdr)}): {hdr[:30]}")
        runs = sorted(df["Run"].unique()) if "Run" in df else []
        say(f"runs ({len(runs)}): {runs}")
        pid = "Precursor.Id" if "Precursor.Id" in df else "Modified.Sequence"
        df["species"] = df["Protein.Names"].map(species) if "Protein.Names" in df else "?"
        qty = "Precursor.Normalised" if "Precursor.Normalised" in df else "Precursor.Quantity"
        wide = df.pivot_table(index=[pid, "species"], columns="Run", values=qty, aggfunc="first")
        say(f"precursors: {wide.shape[0]:,} x runs: {wide.shape[1]}")
        for sp, g in wide.groupby(level="species"):
            say(f"  {sp:6s} precursors {g.shape[0]:7,}   % missing across runs {100*g.isna().values.mean():5.1f}")
    ftp.quit()
    os.makedirs("results", exist_ok=True)
    fn = f"results/pye_site_{a.site}_{a.setup}.txt"
    open(fn, "w").write("\n".join(out) + "\n")
    print("\nwrote", fn)


if __name__ == "__main__":
    sys.exit(main())
