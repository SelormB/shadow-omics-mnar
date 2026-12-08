#!/usr/bin/env python3
"""
Stronger comparators for the PYE validation: two standard left-censoring imputations
used in proteomics, applied to exactly the same (precursor, run) units as 09/14.

  MINPROB  per run, draw each missing value from N(q_h, sd), where q_h is the 1% quantile
           of the run's observed log2 intensities and sd is the median across precursors of
           the per-precursor SD of observed values (imputeLCMD defaults: q = 0.01, tune.sigma = 1)
  QRILC    per run, fit a normal N(mu_h, sigma_h) to the observed values as the upper part of a
           left-censored normal (regression of sorted observed values on normal quantiles at
           levels p_h + (1 - p_h)(i - 0.5)/n_obs, p_h = run's missing share), then draw missing
           values from that normal truncated above at its p_h quantile (imputeLCMD's QRILC idea)

Each method imputes M = 5 times; the effect (mean log2 A - mean log2 B, as for CC and MIN) is
averaged over the imputations. Intervals: the same two-level bootstrap as 09 (runs within
mixture, then protein groups), B replicates.

One call = one or more sites -> <outdir>/results/comparators_<tag>.csv
--combine -> merges with the existing 4-method results (<outdir>/results/pye_validation.csv)
             and writes <outdir>/results/comparators_summary.{txt,csv} (does NOT overwrite
             pye_validation.*).
Seed 100.  usage:
  python py/20_comparators.py --sites D_Vanq_ex --tag D_Vanq_ex --outdir results_final
  python py/20_comparators.py --combine --outdir results_final
"""
import argparse, glob, os, sys, time
import importlib.util
import numpy as np
import pandas as pd
from scipy.stats import norm, truncnorm

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
pipe = _load("pipe", "09_pye_pipeline.py")

SEED = 100
NEW = ("MINPROB", "QRILC")
M_IMP = 5


# ----------------------------------------------------------------------------- imputations
def _impute_minprob(y, r, run, prec, rng):
    yo = pd.Series(y[r]); sd_prec = yo.groupby(prec[r]).std().dropna()
    sd = float(np.nanmedian(sd_prec)) if len(sd_prec) else 0.3
    out = y.copy()
    for h in np.unique(run):
        m = run == h; miss = m & ~r
        if not miss.any(): continue
        obs = y[m & r]
        q = np.quantile(obs, 0.01) if obs.size else np.nanmin(y[r])
        out[miss] = rng.normal(q, sd, miss.sum())
    return out


def _impute_qrilc(y, r, run, rng):
    out = y.copy()
    for h in np.unique(run):
        m = run == h; miss = m & ~r
        if not miss.any(): continue
        obs = np.sort(y[m & r]); n_obs = obs.size; p = miss.sum() / m.sum()
        if n_obs < 10:
            out[miss] = np.nanmin(y[r]); continue
        lev = p + (1 - p) * (np.arange(1, n_obs + 1) - 0.5) / n_obs
        sig, mu = np.polyfit(norm.ppf(lev), obs, 1)
        sig = max(sig, 1e-3)
        upper = (mu + sig * norm.ppf(p) - mu) / sig          # standardized truncation point
        out[miss] = truncnorm.rvs(-np.inf, upper, loc=mu, scale=sig, size=miss.sum(), random_state=rng)
    return out


def estimate_new(u, rng):
    y = u["y"].values.astype(float); r = u["r"].values; g = u["g"].values
    run = u["run_idx"].values; prec = u["Precursor.Id"].values
    res = {}
    for name, f in (("MINPROB", lambda: _impute_minprob(y, r, run, prec, rng)),
                    ("QRILC", lambda: _impute_qrilc(y, r, run, rng))):
        eff = []
        for _ in range(M_IMP):
            yi = f()
            eff.append(yi[g == 1].mean() - yi[g == 0].mean())
        res[name] = float(np.mean(eff))
    return res


def bootstrap_new(u, B, rng):
    """Same two-level bootstrap as 09: runs within mixture, then protein groups."""
    runs_by_arm = {g: u.loc[u.g == g, "Run"].unique() for g in (0, 1)}
    prots = u["Protein.Group"].unique()
    draws = {m: [] for m in NEW}
    for _ in range(B):
        cnt = pd.Series(rng.choice(prots, prots.size, replace=True)).value_counts()
        parts, new_id = [], 0
        for g, rr in runs_by_arm.items():
            for r_ in rng.choice(rr, rr.size, replace=True):
                block = u[u.Run == r_]
                block = block[block["Protein.Group"].isin(cnt.index)]
                block = block.loc[block.index.repeat(block["Protein.Group"].map(cnt).values)].copy()
                block["run_idx"] = new_id; new_id += 1
                parts.append(block)
        ub = pd.concat(parts, ignore_index=True)
        try:
            e = estimate_new(ub, rng)
        except Exception:
            continue
        for k, v in e.items():
            draws[k].append(v)
    return {k: (np.nanquantile(v, 0.025), np.nanquantile(v, 0.975)) if len(v) >= 10 else (np.nan, np.nan)
            for k, v in draws.items()}


# ----------------------------------------------------------------------------- combine
def combine(out):
    base_fn = os.path.join(out, "results", "pye_validation.csv")
    if not os.path.exists(base_fn):
        print(f"ERROR: {base_fn} not found (run the 4-method validation first)"); return 1
    base = pd.read_csv(base_fn)
    parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "results", "comparators_*.csv")))
             if not f.endswith("comparators_summary.csv")]
    parts = [p for p in parts if len(p)]
    if not parts:
        print("ERROR: no comparators_<site>.csv files found"); return 1
    new = pd.concat(parts, ignore_index=True)
    res = pd.concat([base[~base.method.isin(NEW)], new], ignore_index=True)
    res["flag"] = res["flag"].fillna("")
    ok = res[res.flag == ""]
    log = []
    def say(s=""):
        print(s, flush=True); log.append(s)
    order = ["CC", "MIN", "MINPROB", "QRILC", "SHADOW", "SHADOW_RUN"]
    say(f"base results: {base_fn} ({base.site.nunique()} sites); comparator files: {len(parts)}")
    say(f"sites with all six methods: {ok.groupby('site').method.nunique().eq(6).sum()}")
    say("\nMean absolute error vs known log2 fold change (lower is better):")
    say(ok.assign(abs_err=ok.error.abs()).pivot_table(index=["species", "dilution"], columns="method",
        values="abs_err", aggfunc="mean").reindex(columns=order).round(3).to_string())
    say("\nMean signed error (bias):")
    say(ok.pivot_table(index=["species", "dilution"], columns="method", values="error",
                       aggfunc="mean").reindex(columns=order).round(3).to_string())
    say("\n95% bootstrap CI covers the truth:")
    say(ok.pivot_table(index=["species", "dilution"], columns="method", values="covers_truth",
                       aggfunc="mean").reindex(columns=order).round(2).to_string())
    cal = pipe.site_calibrated(ok)
    if cal is not None:
        say("\nSite-calibrated 95% CI covers the truth (truth never used):")
        say(cal.pivot_table(index=["species", "dilution"], columns="method", values="covers_cal",
                            aggfunc="mean").reindex(columns=order).round(2).to_string())
        say("\nMedian width of the site-calibrated CI (log2):")
        say(cal.pivot_table(index=["species", "dilution"], columns="method", values="width_cal",
                            aggfunc="median").reindex(columns=order).round(2).to_string())
    nh = ok[ok.species != "HUMAN"].assign(abs_err=lambda x: x.error.abs())
    nh = nh.groupby(["site", "dilution", "species"]).filter(lambda x: x.method.nunique() == 6)
    best = nh.loc[nh.groupby(["site", "dilution", "species"]).abs_err.idxmin(), "method"]
    say("\nCells (site x dilution x species, non-human) where each method had the smallest error:")
    say(best.value_counts().reindex(order).fillna(0).astype(int).to_string())
    say("\nOverall mean absolute error, non-human cells:")
    say(nh.groupby("method").abs_err.mean().reindex(order).round(3).to_string())
    res.to_csv(os.path.join(out, "results", "comparators_summary.csv"), index=False)
    open(os.path.join(out, "results", "comparators_summary.txt"), "w").write("\n".join(log) + "\n")
    print(f"\nwrote {out}/results/comparators_summary.txt and .csv")
    return 0


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="all")
    ap.add_argument("--tag", default="")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--max_precursors", type=int, default=0, help="0 = no cap (as in results_final)")
    ap.add_argument("--outdir", default="results_final")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.outdir); os.makedirs(os.path.join(out, "results"), exist_ok=True)
    if a.combine:
        return combine(out)
    np.random.seed(SEED); rng = np.random.default_rng(SEED)
    sites = pipe.ALL_SITES if a.sites == "all" else [s.strip() for s in a.sites.split(",") if s.strip()]
    rows = []
    for site in sites:
        for d in "139":
            fn = os.path.join(pipe.RAW, f"{site[0]}{d}{site[1:]}_report.tsv")
            print("=" * 80, f"\n{site} PYE{d}", flush=True)
            if not (os.path.exists(fn) and os.path.getsize(fn) > 0):
                print("  file not found -- skipped"); continue
            try:
                df, _, _ = pipe.load_report(fn); mix, _ = pipe.assign_mixture(df)
            except Exception as e:
                print(f"  could not read: {e} -- skipped"); continue
            counts = df.drop_duplicates("Precursor.Id")["species"].value_counts().to_dict()
            if all(v == "A" for v in mix.values()) or all(v == "B" for v in mix.values()):
                print("  one mixture only -- skipped"); continue
            for sp in ("HUMAN", "YEAST", "ECOLI"):
                u = pipe.build_units(df, mix, sp)
                peps = u["Precursor.Id"].unique()
                if a.max_precursors and len(peps) > a.max_precursors:
                    keep = set(np.random.choice(peps, a.max_precursors, replace=False))
                    u = u[u["Precursor.Id"].isin(keep)]
                u = u.reset_index(drop=True)
                n_sp = counts.get(sp, 0); n_ec = counts.get("ECOLI", 0); flag = ""
                if u["Precursor.Id"].nunique() < 200: flag = "too_few_precursors"
                elif sp == "YEAST" and n_ec and n_sp < 0.2 * n_ec: flag = "yeast_undercounted_vs_ecoli"
                if u["r"].sum() < 200:
                    print(f"  {sp}: too few observations -- skipped"); continue
                t0 = time.time()
                est = estimate_new(u, rng)
                ci = bootstrap_new(u, a.B, rng) if a.B > 0 else {k: (np.nan, np.nan) for k in est}
                truth = pipe.TRUTH[sp]
                print(f"  {sp:5s} truth={truth:+.3f}  " + "  ".join(f"{k}={v:+.3f}" for k, v in est.items())
                      + f"  ({time.time() - t0:.0f}s)", flush=True)
                for k, v in est.items():
                    lo, hi = ci[k]
                    rows.append(dict(site=site, dilution=f"PYE{d}", species=sp, method=k, estimate=v,
                                     ci_low=lo, ci_high=hi,
                                     covers_truth=(lo <= truth <= hi) if np.isfinite(lo) else np.nan,
                                     flag=flag, truth=truth, error=v - truth,
                                     n_precursors=u["Precursor.Id"].nunique(), runs=len(mix),
                                     missing_A=1 - u.loc[u.g == 1, "r"].mean(),
                                     missing_B=1 - u.loc[u.g == 0, "r"].mean()))
    tag = f"_{a.tag}" if a.tag else "_all"
    pd.DataFrame(rows).to_csv(os.path.join(out, "results", f"comparators{tag}.csv"), index=False)
    print(f"wrote {out}/results/comparators{tag}.csv ({len(rows)} rows)")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
