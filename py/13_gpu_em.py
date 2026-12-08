"""GPU (JAX) version of the shadow-variable NPMLE-EM + CPU vs GPU benchmark.

What it does, for each benchmark cell (site x dilution x species) of the PYE data:
  1. builds the same units / bins as 09_pye_pipeline.estimate()
  2. PARITY: runs the original NumPy EMs (toy.shadow_em, toy2.strat_em) and the
     JAX EM on the original data, and on the first --b_cpu bootstrap replicates;
     reports the largest absolute difference in the estimates
  3. SPEED: times the NumPy EM per bootstrap replicate on the CPU, and the JAX EM
     with all replicates batched (vmap) on the GPU, for several B
Bootstrap = the pipeline's two-level scheme (runs within mixture, then protein
groups), done in count space: because a protein's precursors and a run's cells
move together, a replicate's count tensor is an exact weighted sum of
per-(run, protein) count tensors. Grids are fixed at the original sample's
grids (the CPU pipeline re-derives them per replicate; stated in the output).

usage:  python py/13_gpu_em.py                      (default cells)
        python py/13_gpu_em.py --B 100,500,2000 --b_cpu 30
"""
import argparse, os, sys, time, json
import importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
pipe = _load("pipe", "09_pye_pipeline.py")
toy, toy2 = pipe.toy, pipe.toy2

import jax
jax.config.update("jax_enable_x64", True)        # same precision as NumPy
import jax.numpy as jnp
from jax import lax

SEED = 100
TOL, MAXIT = 1e-9, 20000


# ----------------------------------------------------------------------------- binning (as in 09 estimate)
def bins(u, K, L):
    y, z, r = u["y"].values, u["z"].values, u["r"].values
    ye, _ = toy.make_grids(y[r], np.nan_to_num(z, nan=0.0), K, 2)
    mids = 0.5 * (ye[:-1] + ye[1:])
    yb = toy.to_bin(np.where(r, y, ye[0]), ye)
    zobs = ~np.isnan(z)
    zq = np.quantile(z[zobs], np.linspace(0, 1, L)); zq[0], zq[-1] = -np.inf, np.inf
    zb = np.where(zobs, toy.to_bin(np.nan_to_num(z), zq), L - 1)
    return yb, zb, mids


def unit_counts(u, yb, zb, K, L):
    """Per-(run, protein) detected counts Cd[R,P,K,L] and undetected counts Cm[R,P,L]."""
    runs = np.sort(u["run_idx"].unique()); R = runs.size
    pcode, prots = pd.factorize(u["Protein.Group"]); P = prots.size
    ri = u["run_idx"].values; r = u["r"].values
    Cd = np.zeros((R, P, K, L)); Cm = np.zeros((R, P, L))
    np.add.at(Cd, (ri[r], pcode[r], yb[r], zb[r]), 1.0)
    np.add.at(Cm, (ri[~r], pcode[~r], zb[~r]), 1.0)
    arm = u.groupby("run_idx")["g"].first().reindex(runs).values.astype(int)
    return Cd, Cm, arm, P


def draw_reps(rng, B, P, arm):
    """Protein multiplicities W[B,P] and run sources S[B,H] (H = number of runs;
    slots 0..nB-1 are mixture B (g=0), then mixture A (g=1), as in 09 bootstrap)."""
    runs0, runs1 = np.where(arm == 0)[0], np.where(arm == 1)[0]
    W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(B)]).astype(float)
    S = np.stack([np.concatenate([rng.choice(runs0, runs0.size), rng.choice(runs1, runs1.size)])
                  for _ in range(B)])
    slot_arm = np.concatenate([np.zeros(runs0.size, int), np.ones(runs1.size, int)])
    return W, S, slot_arm


def rep_tensors_np(Cd, Cm, w, src, slot_arm):
    """Counts for one replicate: D[2,H,K,L], M[2,H,L]."""
    H = src.size; K, L = Cd.shape[2:]
    D = np.zeros((2, H, K, L)); M = np.zeros((2, H, L))
    for h in range(H):
        D[slot_arm[h], h] = np.tensordot(w, Cd[src[h]], axes=(0, 0))
        M[slot_arm[h], h] = w @ Cm[src[h]]
    return D, M


# ----------------------------------------------------------------------------- NumPy EM on counts (reference)
def em_np(D, M, K):
    """Identical algorithm to toy.shadow_em (H=1) and toy2.strat_em, on count tensors."""
    H = D.shape[1]; L = D.shape[3]
    N = D.sum(axis=(2, 3)) + M.sum(axis=2)
    pi = np.tile(np.linspace(0.2, 0.9, K), (H, 1)); q = np.full((2, H, K, L), 1.0 / (K * L))
    ll_old = -np.inf
    for it in range(MAXIT):
        miss = (1 - pi)[None, :, :, None] * q
        den = miss.sum(axis=2, keepdims=True)
        W = M[:, :, None, :] * miss / np.maximum(den, 1e-300)
        ll = (D * np.log(np.maximum(pi[None, :, :, None] * q, 1e-300))).sum() + \
             (M * np.log(np.maximum(den[:, :, 0, :], 1e-300))).sum()
        q = (D + W) / np.maximum(N[:, :, None, None], 1e-300)
        num = D.sum(axis=(0, 3)); tot = (D + W).sum(axis=(0, 3))
        for hh in range(H):
            raw = np.where(tot[hh] > 0, num[hh] / np.maximum(tot[hh], 1e-300), 0.5)
            pi[hh] = np.clip(toy.pava(raw, tot[hh]), 1e-6, 1 - 1e-6)
        if abs(ll - ll_old) < TOL * (1 + abs(ll)):
            break
        ll_old = ll
    return q, N


def effects_np(D, M, mids, K):
    q1, N1 = em_np(D.sum(axis=1, keepdims=True), M.sum(axis=1, keepdims=True), K)
    qh, Nh = em_np(D, M, K)
    return toy2.arm_means(q1, N1, mids)[1] - toy2.arm_means(q1, N1, mids)[0], \
           toy2.arm_means(qh, Nh, mids)[1] - toy2.arm_means(qh, Nh, mids)[0]


# ----------------------------------------------------------------------------- JAX EM
def pava_jax(y, w):
    """Weighted nondecreasing isotonic regression via the max-min formula
    fit_i = max_{j<=i} min_{k>=i} avg_w(y[j..k]); exact, O(K^3), K is small."""
    w = jnp.maximum(w, 1e-12)
    cw = jnp.concatenate([jnp.zeros(1), jnp.cumsum(w)])
    cy = jnp.concatenate([jnp.zeros(1), jnp.cumsum(w * y)])
    K = y.shape[0]
    j = jnp.arange(K)[:, None]; k = jnp.arange(K)[None, :]
    A = (cy[k + 1] - cy[j]) / (cw[k + 1] - cw[j])                 # A[j,k] = avg over j..k
    i = jnp.arange(K)
    valid = (j[None] <= i[:, None, None]) & (k[None] >= i[:, None, None]) & (j[None] <= k[None])
    big = jnp.where(valid, A[None], jnp.inf)                        # [i,j,k]
    inner = big.min(axis=2)                                         # min over k>=i
    inner = jnp.where(j[None, :, 0] <= i[:, None], inner, -jnp.inf)
    return inner.max(axis=1)


def em_jax(D, M):
    K, L = D.shape[2], D.shape[3]; H = D.shape[1]
    N = D.sum(axis=(2, 3)) + M.sum(axis=2)
    pi0 = jnp.tile(jnp.linspace(0.2, 0.9, K), (H, 1)); q0 = jnp.full((2, H, K, L), 1.0 / (K * L))

    def step(state):
        it, pi, q, ll_old, done = state
        miss = (1 - pi)[None, :, :, None] * q
        den = miss.sum(axis=2, keepdims=True)
        W = M[:, :, None, :] * miss / jnp.maximum(den, 1e-300)
        ll = (D * jnp.log(jnp.maximum(pi[None, :, :, None] * q, 1e-300))).sum() + \
             (M * jnp.log(jnp.maximum(den[:, :, 0, :], 1e-300))).sum()
        qn = (D + W) / jnp.maximum(N[:, :, None, None], 1e-300)
        num = D.sum(axis=(0, 3)); tot = (D + W).sum(axis=(0, 3))
        raw = jnp.where(tot > 0, num / jnp.maximum(tot, 1e-300), 0.5)
        pin = jnp.clip(jax.vmap(pava_jax)(raw, tot), 1e-6, 1 - 1e-6)
        conv = jnp.abs(ll - ll_old) < TOL * (1 + jnp.abs(ll))
        return it + 1, pin, qn, ll, conv

    def cond(state):
        return (state[0] < MAXIT) & (~state[4])

    it, pi, q, _, done = lax.while_loop(cond, step, (0, pi0, q0, -jnp.inf, False))
    return q, N, it


def arm_means_jax(q, N, mids):
    m = (q.sum(axis=3) * mids[None, None, :]).sum(axis=2)
    return (m * N / N.sum(axis=1, keepdims=True)).sum(axis=1)


def effects_jax(D, M, mids):
    q1, N1, it1 = em_jax(D.sum(axis=1, keepdims=True), M.sum(axis=1, keepdims=True))
    qh, Nh, ith = em_jax(D, M)
    a1, ah = arm_means_jax(q1, N1, mids), arm_means_jax(qh, Nh, mids)
    return a1[1] - a1[0], ah[1] - ah[0], it1, ith


def make_batched(Cd, Cm, slot_arm, mids):
    Cd = jnp.asarray(Cd); Cm = jnp.asarray(Cm); mids = jnp.asarray(mids)
    sa = jnp.asarray(slot_arm)
    gmask = jax.nn.one_hot(sa, 2).T                                  # [2,H]

    def one(w, src):
        Td = jnp.einsum("p,rpkl->rkl", w, Cd)[src]                   # [H,K,L]
        Tm = jnp.einsum("p,rpl->rl", w, Cm)[src]                     # [H,L]
        D = gmask[:, :, None, None] * Td[None]
        M = gmask[:, :, None] * Tm[None]
        return effects_jax(D, M, mids)

    return jax.jit(jax.vmap(one))


# ----------------------------------------------------------------------------- one cell
def run_cell(site, d, sp, a, rng, say):
    name = f"{site[0]}{d}{site[1:]}_report.tsv"
    fn = os.path.join(pipe.RAW, name)
    if not os.path.exists(fn):
        say(f"{site} PYE{d} {sp}: file not found ({fn}) -- skipped"); return []
    df, _, _ = pipe.load_report(fn)
    mix, _ = pipe.assign_mixture(df)
    u = pipe.build_units(df, mix, sp)
    if a.max_precursors:
        peps = u["Precursor.Id"].unique()
        if len(peps) > a.max_precursors:
            keep = set(np.random.default_rng(SEED).choice(peps, a.max_precursors, replace=False))
            u = u[u["Precursor.Id"].isin(keep)]
    u = u.reset_index(drop=True)
    yb, zb, mids = bins(u, a.K, a.L)
    Cd, Cm, arm, P = unit_counts(u, yb, zb, a.K, a.L)
    R = arm.size
    say(f"\n{site} PYE{d} {sp}: precursors={u['Precursor.Id'].nunique()} proteins={P} runs={R} "
        f"cells={len(u)}  truth={pipe.TRUTH[sp]:+.3f}")

    # --- parity on the original data: pipeline functions vs count-space NumPy vs JAX
    e_pipe = pipe.estimate(u, a.K, a.L)
    ident = np.ones(P); src0 = np.concatenate([np.where(arm == 0)[0], np.where(arm == 1)[0]])
    sa0 = np.concatenate([np.zeros((arm == 0).sum(), int), np.ones((arm == 1).sum(), int)])
    D0, M0 = rep_tensors_np(Cd, Cm, ident, src0, sa0)
    s_np, r_np = effects_np(D0, M0, mids, a.K)
    f = make_batched(Cd, Cm, sa0, mids)
    s_j, r_j, it1, ith = [np.asarray(x) for x in f(jnp.asarray(ident[None]), jnp.asarray(src0[None]))]
    say(f"  original data   SHADOW: pipeline={e_pipe['SHADOW']:+.6f} numpy={s_np:+.6f} jax={s_j[0]:+.6f}"
        f"   SHADOW_RUN: pipeline={e_pipe['SHADOW_RUN']:+.6f} numpy={r_np:+.6f} jax={r_j[0]:+.6f}"
        f"   (EM iterations {int(it1[0])}, {int(ith[0])})")
    par0 = max(abs(s_j[0] - e_pipe["SHADOW"]), abs(r_j[0] - e_pipe["SHADOW_RUN"]))

    # --- bootstrap replicates (same draws for CPU and GPU)
    Bmax = max(a.B_list + [a.b_cpu])
    W, S, slot_arm = draw_reps(rng, Bmax, P, arm)
    assert (slot_arm == sa0).all()
    t = time.perf_counter(); cpu = []
    for b in range(a.b_cpu):
        D, M = rep_tensors_np(Cd, Cm, W[b], S[b], slot_arm)
        cpu.append(effects_np(D, M, mids, a.K))
    cpu_per = (time.perf_counter() - t) / a.b_cpu
    cpu = np.array(cpu)

    rows = []
    for B in a.B_list:
        def run_all():
            outs = []
            for c0 in range(0, B, a.chunk):
                o = f(jnp.asarray(W[c0:min(B, c0 + a.chunk)]), jnp.asarray(S[c0:min(B, c0 + a.chunk)]))
                jax.block_until_ready(o); outs.append([np.asarray(x) for x in o])
            return [np.concatenate([o[i] for o in outs]) for i in range(4)]
        t = time.perf_counter(); out = run_all(); first = time.perf_counter() - t
        t = time.perf_counter(); out = run_all(); steady = time.perf_counter() - t
        s_b, r_b = np.asarray(out[0]), np.asarray(out[1])
        m = min(B, a.b_cpu)
        par = float(np.max(np.abs(np.c_[s_b[:m], r_b[:m]] - cpu[:m])))
        ci_s = np.quantile(s_b, [0.025, 0.975]); ci_r = np.quantile(r_b, [0.025, 0.975])
        rows.append(dict(site=site, dilution=f"PYE{d}", species=sp, precursors=u["Precursor.Id"].nunique(),
                         proteins=P, runs=R, B=B, cpu_sec_per_rep=cpu_per, cpu_sec_total=cpu_per * B,
                         gpu_sec_first_call=first, gpu_sec=steady, speedup=cpu_per * B / steady,
                         max_abs_diff_vs_cpu=par, max_abs_diff_original=par0,
                         shadow_ci_low=ci_s[0], shadow_ci_high=ci_s[1],
                         shadowrun_ci_low=ci_r[0], shadowrun_ci_high=ci_r[1],
                         em_iters_max=int(np.asarray(out[3]).max())))
        say(f"  B={B:5d}  CPU {cpu_per*B:8.1f}s (={cpu_per:.3f}s/rep x B)   GPU {steady:7.2f}s "
            f"(first call incl. compile {first:6.1f}s)   speedup x{cpu_per*B/steady:7.1f}   "
            f"max |GPU-CPU| on {m} shared reps = {par:.1e}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="D_Vanq_ex:1:ECOLI,D_Vanq_ex:1:YEAST,H_ulti_ex:3:ECOLI,"
                                        "H_ulti_ex:3:YEAST,L_ulti_ex:9:ECOLI,L_ulti_ex:9:YEAST")
    ap.add_argument("--B", default="50,200,1000,5000")
    ap.add_argument("--b_cpu", type=int, default=20, help="replicates timed on the CPU (per-rep time x B)")
    ap.add_argument("--chunk", type=int, default=1000, help="replicates per GPU batch (bounds memory)")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--max_precursors", type=int, default=6000, help="0 = use all precursors")
    a = ap.parse_args()
    a.B_list = [int(x) for x in a.B.split(",")]
    np.random.seed(SEED); rng = np.random.default_rng(SEED)
    os.makedirs("results", exist_ok=True)
    log = []
    def say(s=""):
        print(s, flush=True); log.append(s)
    dev = jax.devices()
    say(f"JAX {jax.__version__}  devices: {dev}")
    say(f"CPU reference: NumPy, 1 core ({os.cpu_count()} visible)  |  float64 on both")
    if dev[0].platform != "gpu":
        say("WARNING: no GPU visible -- timings below are JAX-on-CPU, not GPU")
    rows = []
    for cell in a.cells.split(","):
        site, d, sp = cell.split(":")
        try:
            rows += run_cell(site, d, sp, a, rng, say)
        except Exception as e:
            say(f"{cell}: failed: {type(e).__name__}: {e}")
    res = pd.DataFrame(rows)
    res.to_csv("results/gpu_benchmark.csv", index=False)
    if len(res):
        say("\n" + "=" * 100)
        say("SUMMARY (speedup = CPU NumPy time for B replicates / GPU batched time, steady state)")
        say(res.pivot_table(index=["site", "dilution", "species"], columns="B", values="speedup").round(1).to_string())
        say(f"\nlargest |GPU - CPU| difference in any estimate: original data {res.max_abs_diff_original.max():.1e}, "
            f"bootstrap replicates {res.max_abs_diff_vs_cpu.max():.1e}")
        say("note: bootstrap grids are fixed at the original sample's grids (CPU pipeline re-derives them)")
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            g = res.groupby("B")[["cpu_sec_total", "gpu_sec"]].median()
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            ax[0].plot(g.index, g.cpu_sec_total, "o-", label="CPU (NumPy)")
            ax[0].plot(g.index, g.gpu_sec, "s-", label=f"GPU (JAX, {dev[0].device_kind})")
            ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("bootstrap replicates B")
            ax[0].set_ylabel("seconds (median over cells)"); ax[0].legend()
            ax[1].plot(g.index, g.cpu_sec_total / g.gpu_sec, "o-")
            ax[1].set_xscale("log"); ax[1].set_xlabel("bootstrap replicates B"); ax[1].set_ylabel("speedup (x)")
            fig.suptitle("Shadow-variable NPMLE-EM bootstrap: CPU vs GPU")
            fig.tight_layout(); fig.savefig("results/gpu_benchmark.png", dpi=150)
            say("figure: results/gpu_benchmark.png")
        except Exception as e:
            say(f"(figure skipped: {e})")
    open("results/gpu_benchmark.txt", "w").write("\n".join(log) + "\n")
    print("wrote results/gpu_benchmark.csv, .txt")
    return 0 if len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
