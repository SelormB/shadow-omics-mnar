#!/usr/bin/env python3
"""
Toy simulation: nonparametric shadow-variable EM for MNAR omics outcomes.

Setting (one pooled "phosphosite population", two randomized groups):
  Y  = true log-intensity (outcome; missing when not detected)
  Z  = parent-protein abundance (shadow variable; always observed)
  R  = 1 if Y detected
  G  = randomized group (0 = sedentary, 1 = trained)

Shadow assumption: R independent of (Z, G) given Y.
Nothing parametric: Y and Z are put on grids (K and L bins); the joint
q_g(y, z) is an unrestricted multinomial per group and the detection
function pi(y) is an unrestricted vector shared across groups.
Identification needs rank(P(Z|Y)) = K, so L >= K.

The NPMLE is computed by EM:
  E-step: spread each undetected observation with shadow value z over
          y-bins in proportion to (1 - pi[y]) * q_g[y, z]
  M-step: q_g = (detected counts + expected missing counts) / N_g
          pi[y] = detected[y] / (detected[y] + expected missing[y])

Compared estimators of the training effect (difference in mean Y):
  CC      complete-case mean difference (ignores missing values)
  MIN     impute undetected values with the minimum observed value
  SHADOW  the nonparametric shadow-variable NPMLE-EM (proposed)

Scenarios:
  A  shadow assumption holds (detection depends on Y only)
  B  violated: a sample-level loading factor drives both Z and detection,
     equally in both arms (bias largely cancels in the randomized contrast)
  C  violated and unbalanced: loading differs by arm (e.g. arms run in
     different TMT plexes) -- the case the delta sensitivity analysis targets

Seed fixed at 100. Pure numpy; runs on a laptop / Alpine CPU in minutes.
"""
import argparse
import time
import numpy as np

SEED = 100


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def detect_prob(y):
    """Nonparametric-looking detection curve: low, a flat shelf, then high.
    Deliberately NOT logistic/probit so parametric MNAR models are wrong."""
    xp = [-4.0, -1.2, -0.6, 0.0, 0.3, 0.8, 4.0]
    fp = [0.02, 0.05, 0.45, 0.55, 0.90, 0.97, 0.97]
    return np.interp(y, xp, fp)


def simulate(rng, n_per_group, effect, delta_violation=0.0, imbalance=0.0):
    """Return arrays y (true), z, r, g for 2 * n_per_group observations.

    A sample-level factor u (e.g. amount of material loaded / enrichment
    efficiency) always shifts the measured parent protein Z. When
    delta_violation != 0 it also shifts detection of Y, so R depends on Z
    given Y and the shadow assumption fails -- the realistic way it breaks."""
    g = np.repeat([0, 1], n_per_group)
    y = rng.normal(loc=effect * g, scale=1.0)
    u = rng.normal(loc=imbalance * g, scale=0.4, size=y.size)  # sample-level factor
    # imbalance > 0: loading differs by arm (e.g. arms run in different plexes)
    z = y + u + rng.normal(scale=0.45, size=y.size)      # shadow variable
    p = detect_prob(y)
    if delta_violation != 0.0:                           # loading also drives detection
        lp = np.log(p / (1 - p)) + delta_violation * (u / 0.4)
        p = 1 / (1 + np.exp(-lp))
    r = rng.uniform(size=y.size) < p
    return y, z, r, g


# ---------------------------------------------------------------------------
# Discretisation (grids are built from observable information only)
# ---------------------------------------------------------------------------
def make_grids(y_obs, z, K, L):
    """Y-grid: K equal-width bins spanning the observed Y range. Values below the
    lowest observed Y are pooled into the bottom bin. Every bin must contain some
    detections: identification needs positivity, pi(y) > 0 for all y-bins
    (bins with no detections cannot be identified by any shadow variable).
    Z-grid: L quantile bins of the always-observed Z."""
    # robust anchors: the extreme order statistics drift with n and stretch the
    # end bins into regions with almost no detections (weak positivity)
    y_lo, y_hi = np.quantile(y_obs, [0.01, 0.99])
    y_edges = np.linspace(y_lo, y_hi, K + 1)
    z_edges = np.quantile(z, np.linspace(0, 1, L + 1))
    z_edges[0], z_edges[-1] = -np.inf, np.inf
    return y_edges, z_edges


def to_bin(x, edges):
    k = np.searchsorted(edges, x, side="right") - 1
    return np.clip(k, 0, len(edges) - 2)


# ---------------------------------------------------------------------------
# Weighted isotonic regression (pool-adjacent-violators)
# ---------------------------------------------------------------------------
def pava(y, w):
    """Nondecreasing least-squares fit of y with weights w (PAVA)."""
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(max(wi, 1e-12)); sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, s2 = vals.pop(), wts.pop(), sizes.pop()
            v1, w1, s1 = vals.pop(), wts.pop(), sizes.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); sizes.append(s1 + s2)
    return np.repeat(vals, sizes)


# ---------------------------------------------------------------------------
# Nonparametric shadow-variable EM (NPMLE)
# ---------------------------------------------------------------------------
def shadow_em(yb, zb, r, g, K, L, tol=1e-9, maxit=20000, monotone=True):
    """yb: y-bin (only used where r==1); zb: z-bin; r: detected; g: group.
    monotone=True constrains detection to be nondecreasing in Y (a shape
    constraint, still nonparametric): the M-step for pi is a weighted isotonic
    regression, which is the exact constrained maximiser for binomial counts.
    Without it the unrestricted pi is weakly identified on a fine grid and EM
    drifts to boundary solutions (pi = 1 in most bins).
    Returns pi (K,), q (2,K,L), iterations, converged flag."""
    D = np.zeros((2, K, L))          # detected counts
    M = np.zeros((2, L))             # undetected counts by shadow bin
    for gg in (0, 1):
        sel = (g == gg)
        np.add.at(D[gg], (yb[sel & r], zb[sel & r]), 1.0)
        np.add.at(M[gg], zb[sel & ~r], 1.0)
    N = D.sum(axis=(1, 2)) + M.sum(axis=1)

    pi = np.linspace(0.2, 0.9, K)        # increasing start
    q = np.full((2, K, L), 1.0 / (K * L))
    ll_old = -np.inf
    for it in range(1, maxit + 1):
        # E-step
        miss = (1 - pi)[None, :, None] * q                       # (2,K,L)
        denom = miss.sum(axis=1, keepdims=True)                  # (2,1,L)
        W = M[:, None, :] * miss / np.maximum(denom, 1e-300)
        # observed-data log-likelihood (for convergence)
        det = pi[None, :, None] * q
        ll = (D * np.log(np.maximum(det, 1e-300))).sum() + \
             (M * np.log(np.maximum(denom[:, 0, :], 1e-300))).sum()
        # M-step
        q = (D + W) / N[:, None, None]
        num = D.sum(axis=(0, 2))
        tot = (D + W).sum(axis=(0, 2))
        pi = np.where(tot > 0, num / np.maximum(tot, 1e-300), 0.5)
        if monotone:
            pi = pava(pi, tot)
        pi = np.clip(pi, 1e-6, 1 - 1e-6)
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            return pi, q, it, True
        ll_old = ll
    return pi, q, maxit, False


def effect_from_q(q, mids):
    py = q.sum(axis=2)                                           # (2,K)
    means = (py * mids[None, :]).sum(axis=1)
    return means[1] - means[0]


# ---------------------------------------------------------------------------
# One replicate
# ---------------------------------------------------------------------------
def one_rep(rng, n, effect, K, L, delta_violation, imbalance=0.0):
    y, z, r, g = simulate(rng, n, effect, delta_violation, imbalance)
    y_edges, z_edges = make_grids(y[r], z, K, L)
    mids = 0.5 * (y_edges[:-1] + y_edges[1:])
    yb = to_bin(y, y_edges)            # true bins (used only where r==1 in EM)
    zb = to_bin(z, z_edges)

    # discretised truth (isolates MNAR bias from grid error)
    truth_disc = mids[yb[g == 1]].mean() - mids[yb[g == 0]].mean()

    cc = y[r & (g == 1)].mean() - y[r & (g == 0)].mean()
    y_min = np.where(r, y, y[r].min())
    mn = y_min[g == 1].mean() - y_min[g == 0].mean()

    pi_hat, q_hat, iters, conv = shadow_em(yb, zb, r, g, K, L)
    sh = effect_from_q(q_hat, mids)
    return dict(truth_cont=effect, truth_disc=truth_disc, CC=cc, MIN=mn,
                SHADOW=sh, iters=iters, conv=conv,
                miss_rate=1 - r.mean(),
                miss_g0=1 - r[g == 0].mean(), miss_g1=1 - r[g == 1].mean())


# ---------------------------------------------------------------------------
# Randomization test (exact under randomization; sharp null of no effect)
# ---------------------------------------------------------------------------
def randomization_test(rng, n, effect, K, L, n_perm):
    y, z, r, g = simulate(rng, n, effect)
    y_edges, z_edges = make_grids(y[r], z, K, L)
    mids = 0.5 * (y_edges[:-1] + y_edges[1:])
    yb, zb = to_bin(y, y_edges), to_bin(z, z_edges)
    _, q, _, _ = shadow_em(yb, zb, r, g, K, L)
    obs = effect_from_q(q, mids)
    perm = np.empty(n_perm)
    for b in range(n_perm):
        gp = rng.permutation(g)
        _, qp, _, _ = shadow_em(yb, zb, r, gp, K, L, tol=1e-7)
        perm[b] = effect_from_q(qp, mids)
    p = (1 + np.sum(np.abs(perm) >= abs(obs))) / (n_perm + 1)
    return obs, p


# ---------------------------------------------------------------------------
def summarise(rows, label):
    est = ["CC", "MIN", "SHADOW"]
    tr = np.mean([r["truth_disc"] for r in rows])
    print(f"\n=== {label} ===")
    print(f"reps={len(rows)}  mean missing={np.mean([r['miss_rate'] for r in rows]):.3f} "
          f"(sedentary {np.mean([r['miss_g0'] for r in rows]):.3f}, "
          f"trained {np.mean([r['miss_g1'] for r in rows]):.3f})")
    print(f"EM converged: {np.mean([r['conv'] for r in rows])*100:.1f}%  "
          f"median iterations: {int(np.median([r['iters'] for r in rows]))}")
    print(f"true effect on the binned scale = {tr:.4f} (values beyond the 1st/99th observed percentiles pooled; continuous truth = {rows[0]['truth_cont']})")
    print(f"{'method':8s} {'mean':>8s} {'bias':>8s} {'SD':>8s} {'RMSE':>8s} {'MCSE(bias)':>11s}")
    out = []
    for m in est:
        v = np.array([r[m] for r in rows]); t = np.array([r["truth_disc"] for r in rows])
        b = (v - t).mean(); sd = v.std(ddof=1); rmse = np.sqrt(((v - t) ** 2).mean())
        mcse = sd / np.sqrt(len(v))
        print(f"{m:8s} {v.mean():8.4f} {b:8.4f} {sd:8.4f} {rmse:8.4f} {mcse:11.4f}")
        out.append((label, m, v.mean(), b, sd, rmse, mcse))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n", type=int, default=6000, help="observations per group (sites x animals)")
    ap.add_argument("--effect", type=float, default=0.4)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--violation", type=float, default=1.0, help="logit slope on Z when violated")
    ap.add_argument("--imbalance", type=float, default=0.4,
                    help="shift in loading factor for the trained arm (scenario C)")
    ap.add_argument("--perm", type=int, default=199)
    ap.add_argument("--null_sets", type=int, default=40)
    ap.add_argument("--null_perm", type=int, default=49)
    ap.add_argument("--out", default="toy_results.csv")
    a = ap.parse_args()

    rng = np.random.default_rng(SEED)
    t0 = time.time()
    res = []
    scenarios = (("A: shadow assumption holds", 0.0, 0.0),
                 (f"B: violated, balanced across arms (delta={a.violation})", a.violation, 0.0),
                 (f"C: violated, unbalanced across arms (delta={a.violation}, imbalance={a.imbalance})",
                  a.violation, a.imbalance))
    for label, dv, imb in scenarios:
        rows = [one_rep(rng, a.n, a.effect, a.K, a.L, dv, imb) for _ in range(a.reps)]
        res += summarise(rows, label)

    obs, p = randomization_test(rng, a.n, a.effect, a.K, a.L, a.perm)
    print(f"\nRandomization test, true effect {a.effect} "
          f"({a.perm} permutations): estimate={obs:.4f}, p={p:.4f}")
    p_null = np.array([randomization_test(rng, a.n, 0.0, a.K, a.L, a.null_perm)[1]
                       for _ in range(a.null_sets)])
    print(f"Type I error check: {a.null_sets} null datasets x {a.null_perm} permutations, "
          f"rejection rate at 0.05 = {np.mean(p_null <= 0.05):.3f} "
          f"(nominal 0.05; MCSE {np.sqrt(0.05*0.95/a.null_sets):.3f})")

    with open(a.out, "w") as f:
        f.write("scenario,method,mean,bias,sd,rmse,mcse_bias\n")
        for row in res:
            f.write(",".join([row[0], row[1]] + [f"{x:.6f}" for x in row[2:]]) + "\n")
    print(f"\nwrote {a.out}; total time {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
