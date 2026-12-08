"""Final PYE validation with the bootstrap on the GPU.

Same data, units, estimators, flags and summary as 09_pye_pipeline.py, with two changes:
  * B bootstrap replicates (default 1,000) for every method, run as one GPU batch
    (SHADOW, SHADOW_RUN) or one matrix product (CC, MIN) instead of a Python loop;
  * no precursor cap by default (--max_precursors 0 = use every precursor).
The two-level bootstrap is the same as in 09 (runs within mixture, then protein
groups); it is done in count space with the bins fixed at the original sample's bins.

One call = one or more sites -> <outdir>/results/pye_validation_<tag>.csv
--combine  -> <outdir>/results/pye_validation.{csv,txt,png} (09's summary, incl. the
              site-calibrated intervals), leaving the earlier B = 50 results untouched.

usage:  python py/14_gpu_validation.py --sites D_Vanq_ex --tag D_Vanq_ex
        python py/14_gpu_validation.py --combine
"""
import argparse, glob, os, sys, time
import multiprocessing as mp
import importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
pipe = _load("pipe", "09_pye_pipeline.py")
gpu = _load("gpu", "13_gpu_em.py")          # binning, count tensors, rep draws, JAX EM
import jax, jax.numpy as jnp

SEED = 100
METHODS = ("CC", "MIN", "SHADOW", "SHADOW_RUN")


# ----------------------------------------------------------------------------- batched estimators
@jax.jit
def _shadow_batch(W, S, Cd, Cm, gmask, mids):
    """W[B,P] protein multiplicities, S[B,H] run sources -> SHADOW, SHADOW_RUN per replicate.
    Count tensors are arguments (not constants), so cells of the same shape share one compile."""
    def one(w, src):
        Td = jnp.einsum("p,rpkl->rkl", w, Cd)[src]
        Tm = jnp.einsum("p,rpl->rl", w, Cm)[src]
        D = gmask[:, :, None, None] * Td[None]
        M = gmask[:, :, None] * Tm[None]
        s, r, _, _ = gpu.effects_jax(D, M, mids)
        return s, r
    return jax.vmap(one)(W, S)


def pad_proteins(W, Cd, Cm, step=512):
    """Pad the protein axis to a multiple of `step` with zero counts and zero weight
    (changes nothing; lets cells of similar size reuse the compiled program)."""
    P = Cd.shape[1]; Pp = int(np.ceil(P / step) * step)
    if Pp == P:
        return W, Cd, Cm
    return (np.pad(W, ((0, 0), (0, Pp - P))), np.pad(Cd, ((0, 0), (0, Pp - P), (0, 0), (0, 0))),
            np.pad(Cm, ((0, 0), (0, Pp - P), (0, 0))))


def simple_sums(u):
    """Per-(run, protein) sums for CC and MIN: observed y sum and count; y-with-minimum sum and count."""
    runs = np.sort(u["run_idx"].unique())
    pcode, _ = pd.factorize(u["Protein.Group"])
    ri = u["run_idx"].values; r = u["r"].values; y = u["y"].values
    R, P = runs.size, pcode.max() + 1
    ymin = np.nanmin(y[r]); ym = np.where(r, y, ymin)
    So = np.zeros((R, P)); No = np.zeros((R, P)); Sm = np.zeros((R, P)); Nm = np.zeros((R, P))
    np.add.at(So, (ri[r], pcode[r]), y[r]); np.add.at(No, (ri[r], pcode[r]), 1.0)
    np.add.at(Sm, (ri, pcode), ym); np.add.at(Nm, (ri, pcode), 1.0)
    return So, No, Sm, Nm


def cc_min_batch(W, S, slot_arm, So, No, Sm, Nm):
    def diff(Sx, Nx):
        a = np.take_along_axis(W @ Sx.T, S, axis=1); n = np.take_along_axis(W @ Nx.T, S, axis=1)
        g1, g0 = slot_arm == 1, slot_arm == 0
        return a[:, g1].sum(1) / n[:, g1].sum(1) - a[:, g0].sum(1) / n[:, g0].sum(1)
    return diff(So, No), diff(Sm, Nm)


_G = {}
def _np_rep(b):
    D, M = gpu.rep_tensors_np(_G["Cd"], _G["Cm"], _G["W"][b], _G["S"][b], _G["sa"])
    return gpu.effects_np(D, M, _G["mids"], _G["K"])


# ----------------------------------------------------------------------------- one cell
def run_cell(site, d, sp, df, mix, counts, a, rng, say):
    u = pipe.build_units(df, mix, sp)
    peps = u["Precursor.Id"].unique()
    if a.max_precursors and len(peps) > a.max_precursors:
        keep = set(np.random.choice(peps, a.max_precursors, replace=False))
        u = u[u["Precursor.Id"].isin(keep)]
    u = u.reset_index(drop=True)
    n_sp = counts.get(sp, 0); n_ec = counts.get("ECOLI", 0)
    flag = ""
    if u["Precursor.Id"].nunique() < 200:
        flag = "too_few_precursors"
    elif sp == "YEAST" and n_ec and n_sp < 0.2 * n_ec:
        flag = "yeast_undercounted_vs_ecoli"
    if u["r"].sum() < 200:
        say(f"  {sp}: too few observations -- skipped"); return []
    t0 = time.time()
    est = pipe.estimate(u, a.K, a.L)                                   # point estimates, as in 09
    yb, zb, mids = gpu.bins(u, a.K, a.L)
    Cd, Cm, arm, P = gpu.unit_counts(u, yb, zb, a.K, a.L)
    W, S, slot_arm = gpu.draw_reps(rng, a.B, P, arm)
    So, No, Sm, Nm = simple_sums(u)
    cc_b, mn_b = cc_min_batch(W, S, slot_arm, So, No, Sm, Nm)
    if a.backend == "numpy":                                          # CPU node: same EM, one replicate per core
        _G.update(Cd=Cd, Cm=Cm, W=W, S=S, sa=slot_arm, mids=mids, K=a.K)
        with mp.get_context("fork").Pool(a.workers) as pool:
            out = np.array(pool.map(_np_rep, range(a.B), chunksize=max(1, a.B // (4 * a.workers))))
        sh_all, sr_all = out[:, 0], out[:, 1]
    else:
        Wp, Cdp, Cmp = pad_proteins(W, Cd, Cm)
        gmask = np.eye(2)[slot_arm].T
        sh, sr = [], []
        for c0 in range(0, a.B, a.chunk):
            s_, r_ = _shadow_batch(jnp.asarray(Wp[c0:c0 + a.chunk]), jnp.asarray(S[c0:c0 + a.chunk]),
                                   jnp.asarray(Cdp), jnp.asarray(Cmp), jnp.asarray(gmask), jnp.asarray(mids))
            sh.append(np.asarray(s_)); sr.append(np.asarray(r_))
        sh_all, sr_all = np.concatenate(sh), np.concatenate(sr)
    draws = dict(CC=cc_b, MIN=mn_b, SHADOW=sh_all, SHADOW_RUN=sr_all)
    truth = pipe.TRUTH[sp]
    miss_A = 1 - u.loc[u.g == 1, "r"].mean(); miss_B = 1 - u.loc[u.g == 0, "r"].mean()
    say(f"  {sp:5s} precursors={u['Precursor.Id'].nunique():6d}  missing A={miss_A:.2f} B={miss_B:.2f}  "
        f"truth={truth:+.3f}  " + "  ".join(f"{k}={est[k]:+.3f}" for k in METHODS)
        + f"  (B={a.B}, {time.time()-t0:.0f}s){'  FLAG: ' + flag if flag else ''}")
    rows = []
    for k in METHODS:
        v = draws[k]; v = v[np.isfinite(v)]
        lo, hi = (np.quantile(v, 0.025), np.quantile(v, 0.975)) if len(v) >= 10 else (np.nan, np.nan)
        rows.append(dict(site=site, dilution=f"PYE{d}", species=sp, method=k, estimate=est[k],
                         ci_low=lo, ci_high=hi,
                         covers_truth=(lo <= truth <= hi) if np.isfinite(lo) else np.nan,
                         flag=flag, truth=truth, error=est[k] - truth,
                         n_precursors=u["Precursor.Id"].nunique(), runs=len(mix),
                         missing_A=miss_A, missing_B=miss_B, B=len(v)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="all")
    ap.add_argument("--tag", default="")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--max_precursors", type=int, default=0, help="0 = no cap")
    ap.add_argument("--outdir", default="results_final")
    ap.add_argument("--backend", default="jax", choices=["jax", "numpy"],
                    help="jax = batched on the GPU; numpy = the same EM, one replicate per CPU core")
    ap.add_argument("--workers", type=int, default=0, help="numpy backend: processes (0 = all cores Slurm gave)")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.outdir); os.makedirs(os.path.join(out, "results"), exist_ok=True)
    if a.combine:
        os.chdir(out)
        sys.argv = [sys.argv[0], "--combine"]
        return pipe.main()                                   # 09's combine + summary, inside outdir
    a.workers = a.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    np.random.seed(SEED); rng = np.random.default_rng(SEED)
    sites = pipe.ALL_SITES if a.sites == "all" else [s.strip() for s in a.sites.split(",") if s.strip()]
    log, rows = [], []
    def say(s=""):
        print(s, flush=True); log.append(s)
    say(f"backend={a.backend} " + (f"({a.workers} CPU cores)" if a.backend == "numpy" else f"JAX {jax.__version__} {jax.devices()}")
        + f"  |  B={a.B}  cap={a.max_precursors or 'none'}")
    for site in sites:
        for d in "139":
            name = f"{site[0]}{d}{site[1:]}_report.tsv"
            fn = os.path.join(pipe.RAW, name)
            say("=" * 100); say(f"{site}  PYE{d}  ({name})")
            if not (os.path.exists(fn) and os.path.getsize(fn) > 0):
                say("  file not downloaded -- skipped"); continue
            try:
                df, qty, _ = pipe.load_report(fn)
                mix, how = pipe.assign_mixture(df)
            except Exception as e:
                say(f"  could not read: {e} -- skipped"); continue
            counts = df.drop_duplicates("Precursor.Id")["species"].value_counts().to_dict()
            nA = sum(v == "A" for v in mix.values()); nB = len(mix) - nA
            say(f"  precursors by species: {counts}; runs={len(mix)} (A={nA}, B={nB}); {how}")
            if nA == 0 or nB == 0:
                say("  only one mixture present -- skipped"); continue
            for sp in ("HUMAN", "YEAST", "ECOLI"):
                try:
                    rows += run_cell(site, d, sp, df, mix, counts, a, rng, say)
                except Exception as e:
                    say(f"  {sp}: failed: {type(e).__name__}: {e} -- skipped")
    tag = f"_{a.tag}" if a.tag else "_all"
    pd.DataFrame(rows).to_csv(os.path.join(out, "results", f"pye_validation{tag}.csv"), index=False)
    open(os.path.join(out, f"log{tag}.txt"), "w").write("\n".join(log) + "\n")
    print(f"wrote {out}/results/pye_validation{tag}.csv ({len(rows)} rows)")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
