#!/usr/bin/env python3
"""Diagnose species labelling in the downloaded DIA-NN reports: which suffixes
appear in Protein.Names, how many precursors per label, and how many protein
groups mix species. Writes results/species_check.txt"""
import glob, os, re, collections
import pandas as pd

RAW = os.path.expandvars("/scratch/alpine/$USER/shadow_omics/raw/pye_sites")
out = []
def say(s=""):
    print(s); out.append(s)

for fn in sorted(glob.glob(os.path.join(RAW, "*_report.tsv")))[:3]:
    hdr = pd.read_csv(fn, sep="\t", nrows=0).columns.tolist()
    cols = [c for c in ("Protein.Names", "Protein.Group", "Protein.Ids", "Genes", "Precursor.Id") if c in hdr]
    df = pd.read_csv(fn, sep="\t", usecols=cols, low_memory=False).drop_duplicates("Precursor.Id")
    say("=" * 90); say(f"{os.path.basename(fn)}: {len(df):,} unique precursors; columns {cols}")
    for c in ("Protein.Names", "Protein.Ids", "Protein.Group"):
        if c not in df: continue
        suf = collections.Counter()
        for v in df[c].astype(str):
            labs = sorted(set(re.findall(r"_([A-Z0-9]{3,6})\b", v.upper())))
            suf[";".join(labs) if labs else "(none)"] += 1
        say(f"  {c}: top label combinations -> {suf.most_common(12)}")
    say(f"  example Protein.Names: {df['Protein.Names'].dropna().astype(str).sample(8, random_state=100).tolist() if 'Protein.Names' in df else '-'}")
    if "Protein.Ids" in df:
        say(f"  example Protein.Ids:   {df['Protein.Ids'].dropna().astype(str).sample(8, random_state=100).tolist()}")
os.makedirs("results", exist_ok=True)
open("results/species_check.txt", "w").write("\n".join(out) + "\n")
