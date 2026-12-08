#!/usr/bin/env python3
"""
Inspect the PYE plasma benchmark summary workbooks (Zenodo 17131745).
For each sheet: shape, first columns, numeric (intensity-like) columns,
% missing in those columns, and whether rows look like peptides or proteins.
Writes results/pye_inspect.txt
"""
import os, glob, sys
import pandas as pd

RAW = os.path.expandvars("/scratch/alpine/$USER/shadow_omics/raw/pye")
files = sorted(glob.glob(os.path.join(RAW, "*summary*.xlsx")))
if not files:
    sys.exit(f"no summary files in {RAW}; run 05_list_datasets.py --download summary first")

lines = []
def say(s=""):
    print(s); lines.append(s)

for f in files:
    say("=" * 100)
    say(f"FILE {os.path.basename(f)}  ({os.path.getsize(f)/1e6:.1f} MB)")
    xl = pd.ExcelFile(f)
    say(f"sheets ({len(xl.sheet_names)}): {xl.sheet_names}")
    for sh in xl.sheet_names:
        df = xl.parse(sh, nrows=200000)
        num = df.select_dtypes("number")
        say("-" * 100)
        say(f"SHEET '{sh}': {df.shape[0]:,} rows x {df.shape[1]} cols "
            f"({num.shape[1]} numeric)")
        say(f"  first 12 columns: {list(df.columns[:12])}")
        say(f"  last 6 columns:   {list(df.columns[-6:])}")
        txt = [c for c in df.columns if df[c].dtype == object][:6]
        for c in txt:
            say(f"  e.g. {c!r}: {df[c].dropna().astype(str).head(3).tolist()}")
        if num.shape[1]:
            miss = num.isna().mean()
            say(f"  numeric cols: mean % missing = {100*miss.mean():.1f}, "
                f"range {100*miss.min():.1f}-{100*miss.max():.1f}")
            say(f"  numeric col names (first 15): {list(num.columns[:15])}")
        pep = any(k in " ".join(map(str, df.columns)).lower()
                  for k in ("peptide", "precursor", "sequence", "modified"))
        say(f"  looks peptide-level: {pep}")

os.makedirs("results", exist_ok=True)
open("results/pye_inspect.txt", "w").write("\n".join(lines) + "\n")
print("\nwrote results/pye_inspect.txt")
