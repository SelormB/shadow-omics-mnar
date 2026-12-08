"""Protein-level shadow-variable estimator, validated on PYE.

Two stages:
  1. DETECTION CURVES (the shadow-variable step). For every run h, a monotone
     detection curve pi_h(y) is estimated by the nonparametric shadow EM from ALL
     precursors of that run (Y = log2 intensity, Z = mean of the protein's other
     precursors in the run). Tens of thousands of precursors per run make the
     curves precise: this is where p >> n helps.
  2. PER-PROTEIN EFFECTS. With the curves fixed, each protein j has only its own
     intensity distribution p_ja(y) in each arm a (K bins). A missing cell in run h
     contributes sum_k (1 - pi_h(k)) p_ja(k); an observed cell pi_h(k) p_ja(k).
     All proteins are fitted at once (vectorised EM). The arm mean uses the exact
     observed values plus the posterior mean of each missing cell, so the binning
     only affects the missing part.

Uncertainty: bootstrap of runs within arm, curves held fixed (they are estimated
from far more data than any single protein); coverage is checked against PYE truth.

Methods compared per protein: CC (complete-case means), MIN (missing = run minimum),
SHADOW_P (this estimator).

usage:  python py/18_protein_level.py --sites D_Vanq_ex --tag D_Vanq_ex --B 200
        python py/18_protein_level.py --combine
"""
import argparse, glob, os, sys, time
import importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
pipe = _load("pipe", "09_pye_pipeline.py")
toy = pipe.toy
SEED = 100
TOL, MAXIT = 1e-9, 5000


# ----------------------------------------------------------------------------- stage 1: detection curves
def detection_curves(yb, zb, r, h, H, K, L):
    """pi[h, k]: monotone (in k) detection probability for run h, from the shadow EM
    with a run-specific joint q[h, y, z] (all arms pooled: detection does not depend on arm)."""
    D = np.zeros((H, K, L)); M = np.zeros((H, L))
    np.add.at(D, (h[r], yb[r], zb[r]), 1.0)
    np.add.at(M, (h[~r], zb[~r]), 1.0)
    N = D.sum(axis=(1, 2)) + M.sum(axis=1)
    pi = np.tile(np.linspace(0.2, 0.9, K), (H, 1)); q = np.full((H, K, L), 1.0 / (K * L))
    ll_old = -np.inf
    for it in range(MAXIT):
        miss = (1 - pi)[:, :, None] * q
        den = miss.sum(axis=1, keepdims=True)
        W = M[:, None, :] * miss / np.maximum(den, 1e-300)
        ll = (D * np.log(np.maximum(pi[:, :, None] * q, 1e-300))).sum() + \
             (M * np.log(np.maximum(den[:, 0, :], 1e-300))).sum()
        q = (D + W) / np.maximum(N[:, None, None], 1e-300)
        num = D.sum(axis=2); tot = (D + W).sum(axis=2)
        for hh in range(H):
            raw = np.where(tot[hh] > 0, num[hh] / np.maximum(tot[hh], 1e-300), 0.5)
            pi[hh] = np.clip(toy.pava(raw, tot[hh]), 1e-6, 1 - 1e-6)
        if abs(ll - ll_old) < TOL * (1 + abs(ll)):
            break
        ll_old = ll
    return pi, it + 1


# ----------------------------------------------------------------------------- stage 2: per-protein EM
def protein_em(Obs, Miss, run_arm, pi, maxit=MAXIT, tol=1e-10):
    """Obs[J, H, K]: observed bin counts per protein x run; Miss[J, H]: missing cells.
    Returns p[J, 2, K] and post[J, H, K] (posterior bin probabilities of a missing cell)."""
    J, H, K = Obs.shape
    A = np.eye(2)[run_arm]                                    # [H, 2]
    obs_a = np.einsum("jhk,ha->jak", Obs, A)                   # observed counts per arm
    n_a = np.einsum("jhk,ha->ja", Obs, A) + Miss @ A           # cells per arm
    p = np.full((J, 2, K), 1.0 / K)
    for it in range(maxit):
        pr = p[:, run_arm, :]                                  # [J, H, K]
        w = (1 - pi)[None] * pr
        post = w / np.maximum(w.sum(axis=2, keepdims=True), 1e-300)
        mis_a = np.einsum("jh,jhk,ha->jak", Miss, post, A)
        p_new = (obs_a + mis_a) / np.maximum(n_a[:, :, None], 1e-300)
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new; break
        p = p_new
    pr = p[:, run_arm, :]; w = (1 - pi)[None] * pr
    post = w / np.maximum(w.sum(axis=2, keepdims=True), 1e-300)
    return p, post, it + 1


def arm_means(Ysum, Nobs, Miss, post, mids, run_arm, wrun=None):
    """Arm mean of Y per protein: exact observed values + posterior mean of missing cells.
    wrun[H] = run multiplicities (bootstrap); default 1."""
    H = Ysum.shape[1]
    wrun = np.ones(H) if wrun is None else wrun
    mpost = post @ mids                                         # [J, H] posterior mean of a missing cell
    out = np.zeros((Ysum.shape[0], 2))
    for a in (0, 1):
        s = (run_arm == a) * wrun
        out[:, a] = (Ysum @ s + (Miss * mpost) @ s) / np.maximum((Nobs + Miss) @ s, 1e-300)
    return out[:, 1] - out[:, 0]


def simple_effects(Ysum, Nobs, Ymin, Miss, run_arm, wrun=None):
    H = Ysum.shape[1]
    wrun = np.ones(H) if wrun is None else wrun
    cc = np.zeros((Ysum.shape[0], 2)); mn = np.zeros_like(cc)
    for a in (0, 1):
        s = (run_arm == a) * wrun
        cc[:, a] = (Ysum @ s) / np.maximum(Nobs @ s, 1e-300)
        mn[:, a] = (Ysum @ s + Miss @ (s * Ymin)) / np.maximum((Nobs + Miss) @ s, 1e-300)
    cc_eff = cc[:, 1] - cc[:, 0]
    cc_eff[(Nobs @ ((run_arm == 1) * wrun) == 0) | (Nobs @ ((run_arm == 0) * wrun) == 0)] = np.nan
    return cc_eff, mn[:, 1] - mn[:, 0]


# ----------------------------------------------------------------------------- one PYE site x dilution
def run_cell(df, mix, K, L, B, rng, say):
    units = []
    for sp in ("HUMAN", "YEAST", "ECOLI"):
        u = pipe.build_units(df, mix, sp); u["species"] = sp; units.append(u)
    u = pd.concat(units, ignore_index=True)
    y, z, r = u["y"].values, u["z"].values, u["r"].values.astype(bool)
    H = int(u["run_idx"].max()) + 1
    run_arm = u.groupby("run_idx")["g"].first().reindex(range(H)).values.astype(int)
    # grids (as in the species-level estimator): Y from observed values, Z quantile bins + "no other precursor" bin
    ye, _ = toy.make_grids(y[r], np.nan_to_num(z, nan=0.0), K, 2)
    mids = 0.5 * (ye[:-1] + ye[1:])
    yb = toy.to_bin(np.where(r, y, ye[0]), ye)
    zobs = ~np.isnan(z)
    zq = np.quantile(z[zobs], np.linspace(0, 1, L)); zq[0], zq[-1] = -np.inf, np.inf
    zb = np.where(zobs, toy.to_bin(np.nan_to_num(z), zq), L - 1)
    h = u["run_idx"].values
    t0 = time.time()
    pi, it1 = detection_curves(yb, zb, r, h, H, K, L)
    # per-protein tensors
    pcode, prots = pd.factorize(u["Protein.Group"]); J = len(prots)
    Obs = np.zeros((J, H, K)); Miss = np.zeros((J, H)); Ysum = np.zeros((J, H)); Nobs = np.zeros((J, H))
    np.add.at(Obs, (pcode[r], h[r], yb[r]), 1.0)
    np.add.at(Miss, (pcode[~r], h[~r]), 1.0)
    np.add.at(Ysum, (pcode[r], h[r]), y[r]); np.add.at(Nobs, (pcode[r], h[r]), 1.0)
    Ymin = np.array([np.nanmin(y[r & (h == hh)]) for hh in range(H)])
    species = u.groupby(pcode)["species"].first().values
    p, post, it2 = protein_em(Obs, Miss, run_arm, pi)
    sh = arm_means(Ysum, Nobs, Miss, post, mids, run_arm)
    cc, mn = simple_effects(Ysum, Nobs, Ymin, Miss, run_arm)
    say(f"    {J} proteins, {H} runs; curves {it1} it, proteins {it2} it ({time.time()-t0:.0f}s)")
    # bootstrap: runs resampled within arm (curves fixed)
    runs0, runs1 = np.where(run_arm == 0)[0], np.where(run_arm == 1)[0]
    bs = {k: np.full((B, J), np.nan) for k in ("CC", "MIN", "SHADOW_P")}
    for b in range(B):
        w = np.bincount(np.concatenate([rng.choice(runs0, runs0.size), rng.choice(runs1, runs1.size)]),
                        minlength=H).astype(float)
        Ob = Obs * w[None, :, None]; Mb = Miss * w[None, :]
        _, pb, _ = protein_em(Ob, Mb, run_arm, pi, maxit=2000, tol=1e-8)
        bs["SHADOW_P"][b] = arm_means(Ysum, Nobs, Miss, pb, mids, run_arm, w)
        bs["CC"][b], bs["MIN"][b] = simple_effects(Ysum, Nobs, Ymin, Miss, run_arm, w)
    est = {"CC": cc, "MIN": mn, "SHADOW_P": sh}
    rows = []
    n_obs_prot = Nobs.sum(1); n_cells = (Nobs + Miss).sum(1)
    for k, e in est.items():
        lo = np.nanquantile(bs[k], 0.025, axis=0); hi = np.nanquantile(bs[k], 0.975, axis=0)
        for j in range(J):
            rows.append(dict(protein=prots[j], species=species[j], method=k, estimate=e[j],
                             ci_low=lo[j], ci_high=hi[j], n_obs=n_obs_prot[j], n_cells=n_cells[j]))
    return pd.DataFrame(rows)


def summarize(res, say):
    res = res.dropna(subset=["estimate"]).copy()
    res["truth"] = res.species.map(pipe.TRUTH)
    res["error"] = res.estimate - res.truth
    res["covers"] = (res.ci_low <= res.truth) & (res.truth <= res.ci_high)
    res["called"] = (res.ci_low > 0) | (res.ci_high < 0)
    res["called_right"] = ((res.ci_low > 0) & (res.truth > 0)) | ((res.ci_high < 0) & (res.truth < 0))
    g = res.groupby(["species", "dilution", "method"])
    t = pd.DataFrame({"proteins": g.size(), "median_error": g.error.median(), "MAE": g.error.apply(lambda e: e.abs().mean()),
                      "coverage": g.covers.mean(), "called_changed": g.called.mean(),
                      "called_right_sign": g.called_right.mean()}).round(3)
    say("\nPer-protein results (truth: HUMAN 0, YEAST -1.585, ECOLI +1; averaged over sites)")
    say("called_changed for HUMAN = false-positive rate; called_right_sign for YEAST/ECOLI = power")
    say(t.to_string())
    for col in ("MAE", "coverage", "called_changed"):
        say(f"\n{col} by method (all sites, all dilutions):")
        say(res.assign(abs_err=res.error.abs()).groupby(["species", "method"])
            [{"MAE": "abs_err", "coverage": "covers", "called_changed": "called"}[col]].mean().unstack().round(3).to_string())
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="D_Vanq_ex")
    ap.add_argument("--tag", default="")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--outdir", default="results_protein")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.outdir); os.makedirs(out, exist_ok=True)
    log = []
    def say(s=""):
        print(s, flush=True); log.append(s)
    if a.combine:
        fs = sorted(glob.glob(os.path.join(out, "protein_*.csv")))
        res = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        say(f"combined {len(fs)} files, {res.site.nunique()} sites")
        t = summarize(res, say)
        t.to_csv(os.path.join(out, "protein_summary.csv"))
        open(os.path.join(out, "protein_summary.txt"), "w").write("\n".join(log) + "\n"); return 0
    np.random.seed(SEED); rng = np.random.default_rng(SEED)
    sites = pipe.ALL_SITES if a.sites == "all" else [s.strip() for s in a.sites.split(",") if s.strip()]
    allr = []
    for site in sites:
        for d in "139":
            fn = os.path.join(pipe.RAW, f"{site[0]}{d}{site[1:]}_report.tsv")
            say(f"{site} PYE{d}")
            if not os.path.exists(fn):
                say("    file missing -- skipped"); continue
            try:
                df, _, _ = pipe.load_report(fn); mix, _ = pipe.assign_mixture(df)
                if len(set(mix.values())) < 2:
                    say("    one mixture -- skipped"); continue
                res = run_cell(df, mix, a.K, a.L, a.B, rng, say)
                res["site"], res["dilution"] = site, f"PYE{d}"; allr.append(res)
            except Exception as e:
                say(f"    failed: {type(e).__name__}: {e}")
    if allr:
        res = pd.concat(allr, ignore_index=True)
        res.to_csv(os.path.join(out, f"protein_{a.tag or 'all'}.csv"), index=False)
        summarize(res, say)
    open(os.path.join(out, f"log_{a.tag or 'all'}.txt"), "w").write("\n".join(log) + "\n")
    return 0 if allr else 1


if __name__ == "__main__":
    sys.exit(main())
