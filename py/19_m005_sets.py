"""Real application: randomized longevity interventions in UM-HET3 mice (PXD040497,
Burns et al. 2023, GeroScience), dia-PASEF peptide data, liver / kidney / gastrocnemius.

For each tissue x randomized intervention (acarbose, canagliflozin, 17aE2, rapamycin,
caloric restriction) vs control, and each protein set (GO term), estimate the
treatment effect on the set's mean log2 abundance with the validated estimators:
  CC          complete-case means
  MIN         missing = the mouse's minimum observed value
  SHADOW      shadow-variable NPMLE (pooled detection curve)
  SHADOW_RUN  shadow-variable NPMLE with one detection curve per mouse
Bootstrap: mice resampled within arm (B replicates), proteins resampled with their
peptides (two-level, as validated on PYE).

Normalization: each mouse is shifted by the median of peptides observed in EVERY mouse of
that tissue (these have no missing values, so the normalization cannot carry MNAR bias).

usage:  python py/19_m005_sets.py --tissue liver --B 500
        python py/19_m005_sets.py --combine
"""
import argparse, glob, os, re, sys, time, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import importlib.util
import multiprocessing as mp
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
v14 = _load("v14", "14_gpu_validation.py")
pipe, gpu = v14.pipe, v14.gpu
SEED = 100
RAW = os.path.expandvars("/scratch/alpine/$USER/shadow_omics/raw/m005")
ARMS = {"acarbose": "acarbose", "canagliflozin": "canagliflozin", "17aE2": "17a-estradiol",
        "rapamycin": "rapamycin", "calorierestriction": "caloric restriction"}
# GO terms: id -> label. Chosen before looking at any result.
SETS = {"GO:0022626": "cytosolic ribosome",
        "GO:0006412": "translation",
        "GO:0006119": "oxidative phosphorylation",
        "GO:0006635": "fatty acid beta-oxidation",
        "GO:0006096": "glycolytic process",
        "GO:0006094": "gluconeogenesis",
        "GO:0006695": "cholesterol biosynthetic process",
        "GO:0000502": "proteasome complex"}
UNIPROT_URL = ("https://rest.uniprot.org/uniprotkb/stream?query=organism_id:10090"
               "&fields=accession,go_id&format=tsv")


def go_ancestors(obo):
    """GO term -> set of all ancestors (is_a and part_of), from go-basic.obo."""
    parents, cur = {}, None
    for line in open(obo):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: GO:"):
            cur = line[4:]; parents.setdefault(cur, set())
        elif cur and line.startswith("is_a: GO:"):
            parents[cur].add(line[6:16])
        elif cur and line.startswith("relationship: part_of GO:"):
            parents[cur].add(line[22:32])
    memo = {}
    def anc(t):
        if t not in memo:
            memo[t] = set()
            out = set()
            for p in parents.get(t, ()):
                out |= {p} | anc(p)
            memo[t] = out
        return memo[t]
    return anc


def go_annotations(path, obo=None):
    if not os.path.exists(path):
        import requests
        print("downloading mouse GO annotations from UniProt ...", flush=True)
        r = requests.get(UNIPROT_URL, timeout=600); r.raise_for_status()
        open(path, "w").write(r.text)
    a = pd.read_csv(path, sep="\t")
    a.columns = ["acc", "go"]
    a["go"] = a["go"].fillna("")
    ann = {acc: set(t for t in g.split("; ") if t) for acc, g in zip(a.acc, a.go)}
    if obo and os.path.exists(obo):                       # add every ancestor term (standard GO propagation)
        anc = go_ancestors(obo)
        ann = {acc: ts.union(*[anc(t) for t in ts]) if ts else ts for acc, ts in ann.items()}
    else:
        print("WARNING: go-basic.obo not found -- sets use direct annotations only", flush=True)
    return ann


def accession(p):
    """First UniProt accession in a protein field ('sp|P12345|NAME_MOUSE', 'P12345;Q9...', 'P12345-2')."""
    s = str(p)
    m = re.search(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b", s)
    return m.group(1) if m else s.split(";")[0].split("|")[0]


def load_tissue(tissue):
    meta = pd.read_csv(os.path.join(RAW, "lcproteomics_M005_sample_metadata.csv"))
    meta = meta[meta.tissue == tissue].set_index("sampleid")
    x = pd.read_csv(os.path.join(RAW, f"lcproteomics_M005_peptide_proteotypic_unnormalized_{tissue}.csv"))
    cols = [c for c in x.columns[2:] if c in meta.index]
    v = x[cols].astype(float)
    v = np.log2(v.where(v > 0))
    full = v.notna().all(axis=1)
    shift = v[full].median(axis=0)                       # per-mouse normalization on fully observed peptides
    v = v - shift + shift.median()
    return x[["Peptide", "Protein"]], v, meta.loc[cols], int(full.sum())


def comparison_units(pep, v, meta, arm, proteins):
    """Long table for one set and one comparison, in the format build_units expects."""
    samp = meta.index[meta.intervention.isin([arm, "control"])]
    keep = pep.Protein.isin(proteins)
    sub = v.loc[keep, samp]
    obs = sub.notna().sum(axis=1)
    sub = sub[obs >= 2]                                   # peptides seen at least twice in this comparison
    long = sub.stack().dropna().rename("y").reset_index()
    long.columns = ["row", "Run", "y"]
    long["Precursor.Id"] = pep.loc[long.row, "Peptide"].values
    long["Protein.Group"] = pep.loc[long.row, "Protein"].values
    long["species"] = "SET"
    mix = {s: ("A" if meta.loc[s, "intervention"] == arm else "B") for s in samp}
    return long[["Run", "Protein.Group", "Precursor.Id", "species", "y"]], mix


_G = {}
def _np_rep(b):
    D, M = gpu.rep_tensors_np(_G["Cd"], _G["Cm"], _G["W"][b], _G["S"][b], _G["sa"])
    return gpu.effects_np(D, M, _G["mids"], _G["K"])


def estimate_with_ci(u, K, L, B, rng, workers):
    est = pipe.estimate(u, K, L)
    yb, zb, mids = gpu.bins(u, K, L)
    Cd, Cm, arm, P = gpu.unit_counts(u, yb, zb, K, L)
    W, S, sa = gpu.draw_reps(rng, B, P, arm)
    cc_b, mn_b = v14.cc_min_batch(W, S, sa, *v14.simple_sums(u))
    _G.update(Cd=Cd, Cm=Cm, W=W, S=S, sa=sa, mids=mids, K=K)
    with mp.get_context("fork").Pool(workers) as pool:
        out = np.array(pool.map(_np_rep, range(B), chunksize=max(1, B // (4 * workers))))
    draws = dict(CC=cc_b, MIN=mn_b, SHADOW=out[:, 0], SHADOW_RUN=out[:, 1])
    ci = {k: (np.nanquantile(d, 0.025), np.nanquantile(d, 0.975)) for k, d in draws.items()}
    return est, ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tissue", default="liver")
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--outdir", default="results_m005")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.outdir); os.makedirs(out, exist_ok=True)
    log = []
    def say(s=""):
        print(s, flush=True); log.append(s)
    if a.combine:
        res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "sets_*.csv")))], ignore_index=True)
        res["ci"] = res.apply(lambda r: f"{r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]", axis=1)
        for t in res.tissue.unique():
            say("=" * 110); say(f"{t.upper()}: effect on mean log2 abundance (treated - control), 95% bootstrap CI")
            p = res[res.tissue == t].pivot_table(index=["intervention", "set"], columns="method", values="ci", aggfunc="first")
            say(p[["CC", "MIN", "SHADOW", "SHADOW_RUN"]].to_string())
        res["excludes0"] = (res.ci_low > 0) | (res.ci_high < 0)
        say("\nShare of set x comparison cells whose CI excludes 0, by method:")
        say(res.groupby("method").excludes0.mean().round(2).to_string())
        res.to_csv(os.path.join(out, "m005_sets_all.csv"), index=False)
        open(os.path.join(out, "m005_sets.txt"), "w").write("\n".join(log) + "\n"); return 0
    a.workers = a.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    np.random.seed(SEED); rng = np.random.default_rng(SEED)
    go = go_annotations(os.path.join(RAW, "uniprot_mouse_go.tsv"), os.path.join(RAW, "go-basic.obo"))
    pep, v, meta, nfull = load_tissue(a.tissue)
    pep = pep.assign(acc=pep.Protein.map(accession))
    say(f"{a.tissue}: {len(pep)} peptides, {pep.Protein.nunique()} proteins, {v.shape[1]} mice; "
        f"normalized on {nfull} peptides seen in every mouse; {100*v.isna().mean().mean():.1f}% missing")
    sets = {lab: set(pep.Protein[pep.acc.map(lambda c: gid in go.get(c, ()))]) for gid, lab in SETS.items()}
    sets["all proteins (global check)"] = set(pep.Protein)
    for lab, s in sets.items():
        say(f"  set {lab}: {len(s)} proteins")
    rows = []
    for arm, armlab in ARMS.items():
        for lab, prots in sets.items():
            if len(prots) < 5:
                say(f"{armlab} / {lab}: fewer than 5 proteins -- skipped"); continue
            t0 = time.time()
            long, mix = comparison_units(pep, v, meta, arm, prots)
            nA0 = sum(v_ == "A" for v_ in mix.values())
            if nA0 < 3 or len(mix) - nA0 < 3:
                say(f"{armlab} / {lab}: fewer than 3 mice in an arm -- skipped"); continue
            u = pipe.build_units(long, mix, "SET")
            if lab.startswith("all proteins") and u["Precursor.Id"].nunique() > 5000:
                keep = set(np.random.default_rng(SEED).choice(u["Precursor.Id"].unique(), 5000, replace=False))
                u = u[u["Precursor.Id"].isin(keep)].reset_index(drop=True)   # global check: 5,000-peptide random subset
            try:
                est, ci = estimate_with_ci(u, a.K, a.L, a.B, rng, a.workers)
            except Exception as e:
                say(f"{armlab} / {lab}: failed ({type(e).__name__}: {e})"); continue
            nA = sum(v_ == "A" for v_ in mix.values())
            miss = 1 - u.r.mean()
            say(f"{armlab:20s} {lab:34s} peptides={u['Precursor.Id'].nunique():6d} mice={nA}+{len(mix)-nA} "
                f"missing={miss:.2f}  " + "  ".join(f"{k}={est[k]:+.3f}" for k in ("CC", "MIN", "SHADOW", "SHADOW_RUN"))
                + f"  ({time.time()-t0:.0f}s)")
            for k in ("CC", "MIN", "SHADOW", "SHADOW_RUN"):
                rows.append(dict(tissue=a.tissue, intervention=armlab, set=lab, method=k, estimate=est[k],
                                 ci_low=ci[k][0], ci_high=ci[k][1], peptides=u["Precursor.Id"].nunique(),
                                 proteins=u["Protein.Group"].nunique(), treated=nA, control=len(mix) - nA,
                                 missing=miss, B=a.B))
    pd.DataFrame(rows).to_csv(os.path.join(out, f"sets_{a.tissue}.csv"), index=False)
    open(os.path.join(out, f"log_{a.tissue}.txt"), "w").write("\n".join(log) + "\n")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
