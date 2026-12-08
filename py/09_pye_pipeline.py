#!/usr/bin/env python3
"""
END-TO-END VALIDATION on the PYE plasma spike-in benchmark (PXD056598 / jPOST
JPST003358). One run does everything:

  1. download DIA-NN report.tsv for the chosen sites at PYE1, PYE3, PYE9
  2. build precursor x run tables (Q.Value <= 0.01; log2 Precursor.Normalised)
  3. assign each run to mixture A or B (run-name tokens, else the
     E.coli/yeast intensity ratio, which differs ~6-fold between mixtures)
  4. shadow variable Z for each precursor in each run: mean log2 intensity of
     the OTHER precursors of the same protein in that run (own bin if none)
  5. estimate the A-vs-B log2 fold change per species with
        CC        complete case
        MIN       minimum-value imputation
        SHADOW    nonparametric shadow EM, one detection curve
        SHADOW_RUN  shadow EM with one detection curve per run
  6. compare with the KNOWN truth: human 0, yeast log2(2/6)=-1.585,
     E.coli log2(8/4)=+1

Outputs: results/pye_validation.csv and results/pye_validation.txt
Seed 100.  Usage:
  python 09_pye_pipeline.py                       # 3 default sites
  python 09_pye_pipeline.py --sites all           # all 15 site/setups
  python 09_pye_pipeline.py --sites D_Vanq_ex,E_ulti_lumos
"""
import argparse, csv, ftplib, os, re, sys, time
import numpy as np
import pandas as pd
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
toy = _load("toy", "01_toy_npmle_em.py")
toy2 = _load("toy2", "04_toy_samples_sites.py")

HOST, ROOT = "ftp.jpostdb.org", "/JPST003358/JPST003358"
RAW = os.path.expandvars("/scratch/alpine/$USER/shadow_omics/raw/pye_sites")
TRUTH = {"HUMAN": 0.0, "YEAST": np.log2(2 / 6), "ECOLI": np.log2(8 / 4)}
DEFAULT_SITES = ["D_Vanq_ex", "E_ulti_lumos", "H_ulti_ex"]
ALL_SITES = ["D_Vanq_ex", "D_ulti_ecl", "E_Vanq_ex", "E_ulti_lumos", "G_nLC_tTOF", "G_ulti_ex",
             "H_ulti_ecl", "H_ulti_ex", "I_nLC_ex", "J_nLC_tTOF", "K_Mclass_zTOF", "L_nAcqu_tTOF",
             "L_nE_tTOF", "L_ulti_ex", "L_ulti_ex_FAIMS"]
SEED = 100


# ----------------------------------------------------------------------------- download
def listing():
    fn = "results/jpost_files.csv"
    if not os.path.exists(fn):
        return {}
    return {os.path.basename(r[0]): r[0] for r in list(csv.reader(open(fn)))[1:]}


def fetch(name, dest, urls):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("  have", name); return True
    url = urls.get(name)
    path = url.split(HOST, 1)[1] if url else f"{ROOT}/{name}"
    parts = [p for p in os.path.dirname(path).split("/") if p]
    variants = [parts, parts[-1:], ["JPST003358"], []]
    errs = []
    for attempt in range(8):
        busy = False
        for v in variants:
            ftp = None
            try:
                ftp = ftplib.FTP(HOST, timeout=120); ftp.login()
                ftp.cwd("/")
                for p in v:
                    ftp.cwd(p)
                print(f"  downloading {name} from /{'/'.join(v)}", flush=True)
                with open(dest + ".part", "wb") as fh:
                    ftp.retrbinary(f"RETR {name}", fh.write, blocksize=1 << 20)
                ftp.quit()
                os.replace(dest + ".part", dest)
                print(f"    {os.path.getsize(dest)/1e6:.1f} MB", flush=True)
                return True
            except ftplib.all_errors as e:
                errs.append(f"/{'/'.join(v)}: {e}")
                try: ftp.close()
                except Exception: pass
                if str(e).startswith("421"):      # server busy: wait, then retry
                    busy = True; break
        time.sleep(min(30 * (attempt + 1), 180) if busy else 10)
    print("  FAILED", name, "| tried:", " | ".join(errs[-4:]))
    return False


# ----------------------------------------------------------------------------- load + shape
SPECIES_PATTERNS = {
    "HUMAN": r"_HUMAN\b|OS=HOMO SAPIENS|\bHOMO_SAPIENS\b|\bHUMAN\b",
    "YEAST": r"_YEAST\b|_YEAS[0-9A-Z]\b|_SACCE\b|OS=SACCHAROMYCES|SACCHAROMYCES|\bYEAST\b",
    "ECOLI": r"_ECO[0-9A-Z]{2,3}\b|OS=ESCHERICHIA|ESCHERICHIA|\bECOLI\b",
}


def species_of(text):
    s = str(text).upper()
    hits = [k for k, pat in SPECIES_PATTERNS.items() if re.search(pat, s)]
    if len(hits) == 1:
        return hits[0]
    return "MIXED" if hits else "UNKNOWN"


def load_report(fn):
    hdr = pd.read_csv(fn, sep="\t", nrows=0).columns.tolist()
    qty = "Precursor.Normalised" if "Precursor.Normalised" in hdr else "Precursor.Quantity"
    prot_fields = [c for c in ("Protein.Names", "Protein.Ids", "Genes", "First.Protein.Description",
                               "Protein.Group") if c in hdr]
    cols = [c for c in ("Run", "Precursor.Id", qty, "Q.Value") if c in hdr] + prot_fields
    df = pd.read_csv(fn, sep="\t", usecols=list(dict.fromkeys(cols)), low_memory=False)
    if "Q.Value" in df:
        df = df[df["Q.Value"] <= 0.01]
    need = [c for c in ("Run", "Protein.Group", "Precursor.Id", qty) if c in df]
    n0 = len(df); df = df.dropna(subset=need)
    if len(df) < n0:
        print(f"  dropped {n0-len(df)} rows with blank Run/Protein/Precursor/quantity", flush=True)
    df["Run"] = df["Run"].astype(str); df["Precursor.Id"] = df["Precursor.Id"].astype(str)
    df = df[df[qty] > 0]
    df["y"] = np.log2(df[qty].astype(float))
    # label each protein group once, from all of its text fields
    grp = df.drop_duplicates("Protein.Group")
    text = grp[prot_fields].apply(
        lambda row: " ".join("" if pd.isna(v) else str(v) for v in row), axis=1)
    lab = dict(zip(grp["Protein.Group"], text.map(species_of)))
    df["species"] = df["Protein.Group"].map(lab)
    examples = text[grp["Protein.Group"].map(lab) == "UNKNOWN"].head(5).tolist()
    return df[["Run", "Protein.Group", "Precursor.Id", "species", "y"]], qty, examples


def assign_mixture(df):
    """Return dict run -> 'A'/'B' and the method used.
    Score per run = median E.coli - median human (log2); A has twice the E.coli
    of B (+1 log2). If >=100 yeast precursors are labelled, subtract the yeast
    analogue too (A has 1/3 of B's yeast), widening the gap. Runs are split at
    the largest gap in the sorted scores. Run-name tokens are used only if they
    split the runs and agree with the scores."""
    runs = sorted(df["Run"].unique())
    med = df.groupby(["Run", "species"])["y"].median().unstack()
    score = med.get("ECOLI") - med.get("HUMAN")
    n_yeast = df[df.species == "YEAST"]["Precursor.Id"].nunique()
    if n_yeast >= 100 and "YEAST" in med:
        score = score - (med["YEAST"] - med["HUMAN"])
    score = score.reindex(runs)
    if score.isna().any():
        score = score.fillna(score.median())
    srt = score.sort_values()
    gaps = np.diff(srt.values)
    cut = srt.values[np.argmax(gaps)] if len(gaps) else srt.values[0]
    by_score = {r: ("A" if score[r] > cut else "B") for r in runs}

    def tok(r):
        u = r.upper()
        for pat, lab in ((r"(?:^|[_\-.])(?:MIX|COND|CONDITION|SAMPLE)?[_\-]?A(?:[_\-.]|\d|$)", "A"),
                         (r"(?:^|[_\-.])(?:MIX|COND|CONDITION|SAMPLE)?[_\-]?B(?:[_\-.]|\d|$)", "B")):
            if re.search(pat, u):
                return lab
        return None
    by_name = {r: tok(r) for r in runs}
    if all(by_name.values()) and len(set(by_name.values())) == 2 and by_name == by_score:
        return by_name, "run names (agree with E.coli/human intensity score)"
    how = "E.coli/human" + ("/yeast" if n_yeast >= 100 else "") + " intensity score (largest-gap split)"
    if all(by_name.values()) and len(set(by_name.values())) == 2 and by_name != by_score:
        how += "; NOTE run-name tokens disagreed and were ignored"
    return by_score, how


def build_units(df, mix, sp):
    """All (precursor, run) cells for one species; Y missing if not quantified;
    Z = leave-one-out mean of other precursors of the same protein in that run."""
    d = df[df.species == sp]
    peps = d[["Precursor.Id", "Protein.Group"]].drop_duplicates("Precursor.Id")
    runs = sorted(mix)
    grid = pd.MultiIndex.from_product([peps["Precursor.Id"], runs], names=["Precursor.Id", "Run"])
    u = pd.DataFrame(index=grid).reset_index()
    u = u.merge(peps, on="Precursor.Id", how="left")
    u = u.merge(d[["Precursor.Id", "Run", "y"]].drop_duplicates(["Precursor.Id", "Run"]),
                on=["Precursor.Id", "Run"], how="left")
    u["r"] = u["y"].notna()
    g = u.groupby(["Protein.Group", "Run"])["y"]
    s, n = g.transform("sum"), g.transform("count")
    own = u["y"].fillna(0.0); own_n = u["r"].astype(int)
    u["z"] = (s - own) / (n - own_n)
    u.loc[(n - own_n) <= 0, "z"] = np.nan
    u["g"] = u["Run"].map(lambda k: 1 if mix[k] == "A" else 0)   # effect = A - B
    u["run_idx"] = u["Run"].map({k: i for i, k in enumerate(runs)})
    return u


# ----------------------------------------------------------------------------- estimators
def estimate(u, K=12, L=16):
    y, z, r, g = u["y"].values, u["z"].values, u["r"].values, u["g"].values
    cc = np.nanmean(y[r & (g == 1)]) - np.nanmean(y[r & (g == 0)])
    ymin = np.nanmin(y[r]); ym = np.where(r, y, ymin)
    mn = ym[g == 1].mean() - ym[g == 0].mean()
    # grids: Y from observed values; Z quantile bins + one bin for "no other precursor"
    ye, _ = toy.make_grids(y[r], np.nan_to_num(z, nan=0.0), K, 2)
    mids = 0.5 * (ye[:-1] + ye[1:])
    yb = toy.to_bin(np.where(r, y, ye[0]), ye)
    zobs = ~np.isnan(z)
    zq = np.quantile(z[zobs], np.linspace(0, 1, L))
    zq[0], zq[-1] = -np.inf, np.inf
    zb = np.where(zobs, toy.to_bin(np.nan_to_num(z), zq), L - 1)    # L-1 value bins + 1 missing bin
    _, q1, _, _ = toy.shadow_em(yb, zb, r, g, K, L)
    sh = toy.effect_from_q(q1, mids)
    H = int(u["run_idx"].max()) + 1
    qh, Nh = toy2.strat_em(yb, zb, r, g, u["run_idx"].values, K, L, H)
    m = toy2.arm_means(qh, Nh, mids)
    return dict(CC=cc, MIN=mn, SHADOW=sh, SHADOW_RUN=m[1] - m[0])


def bootstrap(u, B, K, L, rng):
    """Two-level bootstrap: resample runs within each mixture (the experimental
    units), then protein groups (keeping a protein's precursors together)."""
    runs_by_arm = {g: u.loc[u.g == g, "Run"].unique() for g in (0, 1)}
    prots = u["Protein.Group"].unique()
    draws = {m: [] for m in ("CC", "MIN", "SHADOW", "SHADOW_RUN")}
    for _ in range(B):
        # protein multiplicities
        cnt = pd.Series(rng.choice(prots, prots.size, replace=True)).value_counts()
        parts = []
        new_id = 0
        for g, rr in runs_by_arm.items():
            for r_ in rng.choice(rr, rr.size, replace=True):
                block = u[u.Run == r_]
                block = block[block["Protein.Group"].isin(cnt.index)]
                block = block.loc[block.index.repeat(block["Protein.Group"].map(cnt).values)].copy()
                block["run_idx"] = new_id; new_id += 1
                parts.append(block)
        ub = pd.concat(parts, ignore_index=True)
        try:
            e = estimate(ub, K, L)
        except Exception:
            continue
        for k, v in e.items():
            draws[k].append(v)
    return {k: (np.nanquantile(v, 0.025), np.nanquantile(v, 0.975)) if len(v) >= 10 else (np.nan, np.nan)
            for k, v in draws.items()}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="all")
    ap.add_argument("--boot", type=int, default=50)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--tag", default="", help="suffix for per-site outputs (job arrays)")
    ap.add_argument("--download_only", action="store_true", help="only download the report files (one connection at a time)")
    ap.add_argument("--no_download", action="store_true", help="never connect to FTP; use files already downloaded")
    ap.add_argument("--combine", action="store_true", help="combine per-site CSVs into the final summary")
    ap.add_argument("--max_precursors", type=int, default=6000,
                    help="cap per species (random subset, seed 100) to bound run time")
    a = ap.parse_args()
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    if a.combine:
        import glob
        parts = []
        for fn in sorted(glob.glob("results/pye_validation_*.csv")):
            try:
                p = pd.read_csv(fn)
                if len(p): parts.append(p)
                else: print(f"note: {fn} has no rows (site skipped)")
            except pd.errors.EmptyDataError:
                print(f"note: {fn} is empty (site skipped)")
        if not parts:
            print("ERROR: no per-site results found (results/pye_validation_*.csv). "
                  "Check the site task logs in logs/pye_site_*.out"); sys.exit(1)
        res = pd.concat(parts, ignore_index=True)
        if "flag" not in res: res["flag"] = ""
        res["flag"] = res["flag"].fillna("")
        log = []
        def say(s=""):
            print(s, flush=True); log.append(s)
        say(f"combined {len(parts)} per-site files")
        summarize(res, say)
        open("results/pye_validation.txt", "w").write("\n".join(log) + "\n")
        print("wrote results/pye_validation.csv, .txt, .png"); return
    urls = listing()
    if a.sites == "all":
        sites = sorted({re.sub(r"^([A-Z])\d_", r"\1_", m.group(1)) for n in urls
                        if (m := re.match(r"^([A-Z]\d_.+?)_report\.tsv$", n)) and "fragpipe" not in n})
        if not sites:
            sites = ALL_SITES
    else:
        sites = [s.strip() for s in a.sites.split(",") if s.strip()]
    os.makedirs(RAW, exist_ok=True); os.makedirs("results", exist_ok=True)
    rows, log = [], []
    def say(s=""):
        print(s, flush=True); log.append(s)

    for site in sites:
        for d in "139":
            name = f"{site[0]}{d}{site[1:]}_report.tsv"
            dest = os.path.join(RAW, name)
            say("=" * 100)
            say(f"{site}  PYE{d}  ({name})")
            if a.no_download:
                ok = os.path.exists(dest) and os.path.getsize(dest) > 0
                if not ok: say("  file not downloaded -- skipped"); continue
            elif not fetch(name, dest, urls):
                say("  download failed -- skipped"); continue
            if a.download_only:
                continue
            try:
                df, qty, unk = load_report(dest)
            except Exception as e:
                say(f"  could not read: {e}"); continue
            counts = df.drop_duplicates("Precursor.Id")["species"].value_counts().to_dict()
            say(f"  precursors by species label: {counts}")
            if unk:
                say(f"  examples of UNKNOWN labels: {unk[:3]}")
            try:
                mix, how = assign_mixture(df)
            except Exception as e:
                say(f"  could not assign mixtures: {e} -- skipped"); continue
            nA = sum(v == "A" for v in mix.values()); nB = len(mix) - nA
            say(f"  quantity={qty}; runs={len(mix)} (A={nA}, B={nB}); mixture assigned by {how}")
            say(f"  run names: {sorted(mix)}")
            if nA == 0 or nB == 0:
                say("  only one mixture present -- skipped"); continue
            for sp in ("HUMAN", "YEAST", "ECOLI"):
                u = build_units(df, mix, sp)
                peps = u["Precursor.Id"].unique()
                if len(peps) > a.max_precursors:
                    keep = set(np.random.choice(peps, a.max_precursors, replace=False))
                    u = u[u["Precursor.Id"].isin(keep)]
                n_sp = counts.get(sp, 0); n_ec = counts.get("ECOLI", 0)
                flag = ""
                if u["Precursor.Id"].nunique() < 200:
                    flag = "too_few_precursors"
                elif sp == "YEAST" and n_ec and n_sp < 0.2 * n_ec:
                    flag = "yeast_undercounted_vs_ecoli"   # expected yeast:E.coli >= ~0.5
                if u["r"].sum() < 200:
                    say(f"  {sp}: too few observations -- skipped"); continue
                miss_A = 1 - u.loc[u.g == 1, "r"].mean(); miss_B = 1 - u.loc[u.g == 0, "r"].mean()
                t0 = time.time()
                try:
                    est = estimate(u, a.K, a.L)
                    ci = bootstrap(u, a.boot, a.K, a.L, rng) if a.boot > 0 else {k: (np.nan, np.nan) for k in est}
                except Exception as e:
                    say(f"  {sp}: estimation failed: {e} -- skipped"); continue
                truth = TRUTH[sp]
                say(f"  {sp:5s} precursors={u['Precursor.Id'].nunique():6d}  missing A={miss_A:.2f} B={miss_B:.2f}  "
                    f"truth={truth:+.3f}  " + "  ".join(f"{k}={v:+.3f}" for k, v in est.items())
                    + f"  ({time.time()-t0:.0f}s){'  FLAG: ' + flag if flag else ''}")
                for k, v in est.items():
                    lo, hi = ci[k]
                    rows.append(dict(site=site, dilution=f"PYE{d}", species=sp, method=k,
                                     estimate=v, ci_low=lo, ci_high=hi,
                                     covers_truth=(lo <= truth <= hi) if np.isfinite(lo) else np.nan,
                                     flag=flag, truth=truth, error=v - truth,
                                     n_precursors=u["Precursor.Id"].nunique(), runs=len(mix),
                                     missing_A=miss_A, missing_B=miss_B))
    if a.download_only:
        have = [f"{st[0]}{d}{st[1:]}" for st in sites for d in "139"
                if os.path.exists(os.path.join(RAW, f"{st[0]}{d}{st[1:]}_report.tsv"))]
        print(f"\nDOWNLOADS: {len(have)} of {3*len(sites)} report files present in {RAW}")
        return 0 if have else 1
    res = pd.DataFrame(rows)
    tag = f"_{a.tag}" if a.tag else ""
    res.to_csv(f"results/pye_validation{tag}.csv", index=False)
    if not a.tag:
        summarize(res, say)
    open(f"results/pye_validation{tag}.txt", "w").write("\n".join(log) + "\n")
    print(f"\nwrote results/pye_validation{tag}.csv")


def site_calibrated(ok, z=1.96):
    """Leave-one-site-out interval: est_j +/- z*sqrt(se_j^2 + tau^2), where
    tau^2 = max(0, var(est_k) - mean(se_k^2)) over the other sites k != j."""
    d = ok.dropna(subset=["ci_low", "ci_high"]).copy()
    if d.empty or d.site.nunique() < 4:
        return None
    d["se"] = (d.ci_high - d.ci_low) / (2 * z)
    out = []
    for _, g in d.groupby(["species", "dilution", "method"]):
        for i, r in g.iterrows():
            o = g.drop(index=i)
            tau2 = max(0.0, o.estimate.var(ddof=1) - (o.se ** 2).mean()) if len(o) >= 3 else 0.0
            half = z * np.sqrt(r.se ** 2 + tau2)
            out.append(dict(site=r.site, species=r.species, dilution=r.dilution, method=r.method,
                            covers_cal=(r.estimate - half <= r.truth <= r.estimate + half),
                            width_cal=2 * half, tau=np.sqrt(tau2)))
    return pd.DataFrame(out)


def summarize(res, say):
    res.to_csv("results/pye_validation.csv", index=False)
    if len(res):
        ok = res[res.flag == ""]
        say("\n" + "=" * 100)
        say(f"SUMMARY over {ok.site.nunique()} sites (flagged rows excluded: "
            f"{(res.flag != '').sum() // 4} site-dilution-species combinations)")
        say("\nMean absolute error vs known log2 fold change (lower is better):")
        say(ok.assign(abs_err=ok.error.abs()).pivot_table(
            index=["species", "dilution"], columns="method", values="abs_err", aggfunc="mean").round(3).to_string())
        say("\nMean signed error (bias):")
        say(ok.pivot_table(index=["species", "dilution"], columns="method",
                           values="error", aggfunc="mean").round(3).to_string())
        if ok.covers_truth.notna().any():
            say("\n95% bootstrap CI covers the truth (proportion of site x dilution cells):")
            say(ok.pivot_table(index=["species", "dilution"], columns="method",
                               values="covers_truth", aggfunc="mean").round(2).to_string())
        cal = site_calibrated(ok)
        if cal is not None:
            say("\nSite-calibrated 95% CI covers the truth (bootstrap SE combined with between-site")
            say("variance estimated from the OTHER sites' estimates only -- truth is never used):")
            say(cal.pivot_table(index=["species", "dilution"], columns="method",
                                values="covers_cal", aggfunc="mean").round(2).to_string())
            say("\nMedian width of the site-calibrated CI (log2):")
            say(cal.pivot_table(index=["species", "dilution"], columns="method",
                                values="width_cal", aggfunc="median").round(2).to_string())
            cal.to_csv("results/pye_calibrated_intervals.csv", index=False)
        say("\nSites x dilutions where each method had the smallest error (non-human):")
        nh = ok[ok.species != "HUMAN"].assign(abs_err=lambda x: x.error.abs())
        best = nh.loc[nh.groupby(["site", "dilution", "species"]).abs_err.idxmin(), "method"]
        say(best.value_counts().to_string())
        flagged = res[res.flag != ""][["site", "dilution", "species", "flag"]].drop_duplicates()
        if len(flagged):
            say("\nFlagged (excluded) combinations:")
            say(flagged.to_string(index=False))
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            order = ["CC", "MIN", "SHADOW", "SHADOW_RUN"]
            fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
            for ax, sp in zip(axes, ("HUMAN", "YEAST", "ECOLI")):
                sub = ok[ok.species == sp]
                for i, dil in enumerate(("PYE1", "PYE3", "PYE9")):
                    vals = [sub[(sub.dilution == dil) & (sub.method == m)].error.abs().mean() for m in order]
                    ax.bar(np.arange(4) + (i - 1) * 0.27, vals, width=0.27, label=dil)
                ax.set_xticks(range(4)); ax.set_xticklabels(order, rotation=20)
                ax.set_title(f"{sp} (truth {TRUTH[sp]:+.2f})")
            axes[0].set_ylabel("mean |estimate - truth| (log2)"); axes[0].legend(title="dilution")
            fig.suptitle("PYE plasma benchmark: error vs known fold change")
            fig.tight_layout(); fig.savefig("results/pye_validation.png", dpi=150)
            say("\nfigure: results/pye_validation.png")
        except Exception as e:
            say(f"(figure skipped: {e})")


if __name__ == "__main__":
    sys.exit(main())
