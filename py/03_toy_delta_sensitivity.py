#!/usr/bin/env python3
"""
Delta sensitivity analysis and tipping point for the shadow-variable EM.

The shadow assumption says detection depends on the true value Y only:
    R independent of (Z, G) given Y.
The most damaging violation (scenario C of 01_toy) is arm-differential
detection, e.g. trained and sedentary samples run in different batches.
Sensitivity model (delta fixed, never estimated):

    logit P(R=1 | Y=y, G=1) = logit P(R=1 | Y=y, G=0) + delta

delta = 0 is the primary analysis. For each delta on a grid we refit the
nonparametric EM (pi_0(y) unrestricted, q_g(y,z) unrestricted), get a
bootstrap 95% CI, and report the TIPPING POINT: the smallest |delta| at which
the CI for the training effect includes 0.

Detection is constrained to be nondecreasing in Y (isotonic; still
nonparametric). Default effect 0.1 so a tipping point is visible.
Seed 100. Pure numpy; ~5 min on one CPU core.
"""
import argparse, time
import numpy as np
import importlib.util, os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("toy", os.path.join(HERE, "01_toy_npmle_em.py"))
toy = importlib.util.module_from_spec(spec); spec.loader.exec_module(toy)

SEED = 100
expit = lambda x: 1 / (1 + np.exp(-x))
logit = lambda p: np.log(p / (1 - p))


def counts(yb, zb, r, g, K, L):
    D = np.zeros((2, K, L)); M = np.zeros((2, L))
    for gg in (0, 1):
        s = g == gg
        np.add.at(D[gg], (yb[s & r], zb[s & r]), 1.0)
        np.add.at(M[gg], zb[s & ~r], 1.0)
    return D, M


def em_delta(D, M, K, L, delta, tol=1e-10, maxit=20000):
    """Nonparametric EM with arm-differential detection fixed at delta."""
    N = D.sum(axis=(1, 2)) + M.sum(axis=1)
    a = logit(np.linspace(0.2, 0.9, K))  # a = logit pi_0(y); increasing start
    q = np.full((2, K, L), 1.0 / (K * L))
    Dy = D.sum(axis=2)                   # (2,K) detected by y
    ll_old = -np.inf
    for it in range(1, maxit + 1):
        p = np.stack([expit(a), expit(a + delta)])                 # (2,K)
        miss = (1 - p)[:, :, None] * q
        den = miss.sum(axis=1, keepdims=True)
        W = M[:, None, :] * miss / np.maximum(den, 1e-300)
        ll = (D * np.log(np.maximum(p[:, :, None] * q, 1e-300))).sum() + \
             (M * np.log(np.maximum(den[:, 0, :], 1e-300))).sum()
        q = (D + W) / N[:, None, None]
        Wy = W.sum(axis=2)                                         # (2,K)
        # M-step for a: maximise sum_g [Dy_g log p_g + Wy_g log(1-p_g)]
        # with p_0 = expit(a), p_1 = expit(a+delta): a few Newton steps per bin
        for _ in range(3):
            p0, p1 = expit(a), expit(a + delta)
            grad = (Dy[0] - (Dy[0] + Wy[0]) * p0) + (Dy[1] - (Dy[1] + Wy[1]) * p1)
            hess = -(Dy[0] + Wy[0]) * p0 * (1 - p0) - (Dy[1] + Wy[1]) * p1 * (1 - p1)
            a = np.clip(a - grad / np.minimum(hess, -1e-12), -15, 15)
        # monotone detection (shape constraint): project a onto nondecreasing
        # sequences, weighted by the observed information
        p0, p1 = expit(a), expit(a + delta)
        info = (Dy[0] + Wy[0]) * p0 * (1 - p0) + (Dy[1] + Wy[1]) * p1 * (1 - p1)
        a = toy.pava(a, info + 1e-9)
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            break
        ll_old = ll
    return q


def effect(D, M, K, L, delta, mids):
    return toy.effect_from_q(em_delta(D, M, K, L, delta), mids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--effect", type=float, default=0.1)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--out", default="delta_sensitivity.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    grid = np.round(np.arange(-1.0, 2.01, 0.25), 2)
    t0 = time.time()

    rows = []
    for label, dv, imb in (("A: assumption holds", 0.0, 0.0),
                           ("C: arm-differential violation", 1.0, 0.4)):
        y, z, r, g = toy.simulate(rng, a.n, a.effect, dv, imb)
        ye, ze = toy.make_grids(y[r], z, a.K, a.L)
        mids = 0.5 * (ye[:-1] + ye[1:])
        yb, zb = toy.to_bin(y, ye), toy.to_bin(z, ze)
        truth = mids[yb[g == 1]].mean() - mids[yb[g == 0]].mean()
        D, M = counts(yb, zb, r, g, a.K, a.L)
        # bootstrap within arm (preserves randomization structure)
        idx = [np.where(g == 0)[0], np.where(g == 1)[0]]
        boots = [np.concatenate([rng.choice(ix, ix.size) for ix in idx]) for _ in range(a.boot)]
        print(f"\n=== {label} ===   true effect (binned) = {truth:.3f}")
        print(f"{'delta':>6s} {'estimate':>9s} {'95% CI':>18s}")
        tip = None
        for d in grid:
            est = effect(D, M, a.K, a.L, d, mids)
            bs = []
            for b in boots:
                Db, Mb = counts(yb[b], zb[b], r[b], g[b], a.K, a.L)
                bs.append(effect(Db, Mb, a.K, a.L, d, mids))
            lo, hi = np.quantile(bs, [0.025, 0.975])
            flag = "  <- CI includes 0" if lo <= 0 <= hi else ""
            if flag and tip is None and d >= 0:
                tip = d
            print(f"{d:6.2f} {est:9.3f}   [{lo:6.3f}, {hi:6.3f}]{flag}")
            rows.append((label, d, est, lo, hi, truth))
        print(f"tipping point (smallest delta >= 0 whose CI includes 0): "
              f"{tip if tip is not None else '> ' + str(grid.max())}")
    with open(a.out, "w") as f:
        f.write("scenario,delta,estimate,ci_low,ci_high,true_effect_binned\n")
        for r_ in rows:
            f.write(f"{r_[0]},{r_[1]:.2f},{r_[2]:.5f},{r_[3]:.5f},{r_[4]:.5f},{r_[5]:.5f}\n")
    print(f"\nwrote {a.out}; time {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
