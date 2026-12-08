#!/usr/bin/env python3
"""
Toy 2: samples x sites structure, and fixing the loading violation by
conditioning on a sample-level technical QC measure.

Design (mimics MoTrPAC: few animals, many sites):
  S samples per arm (rats), P phosphosites; site baselines mu_j vary.
  y_sj = mu_j + effect*g_s + e_sj            (true log-intensity, MNAR)
  u_s  = sample loading factor (technical); may differ by arm (imbalance)
  z_sj = y_sj + u_s + noise                   (parent protein = shadow)
  detection depends on y and, when violated, on u_s
  w_s  = u_s + small noise                    (observed technical QC, e.g.
                                               loading / total-ion measure)

Estimators of the arm difference in mean Y:
  CC        complete-case
  MIN       minimum-value imputation
  SHADOW    shadow EM, detection pi(y) (ignores loading)
  SHADOW-W  shadow EM with a separate detection curve pi_h(y) per sample
            (default) or per QC stratum h; conditional shadow assumption
            R indep of (Z, G) given (Y, H). With many sites per sample the
            per-sample curves are estimable and remove the loading bias:
            bias falls as the number of sites grows (blessing of dimensionality).
Detection is monotone nondecreasing in y within each stratum (PAVA).
Seed 100.
"""
import argparse, time
import numpy as np
import importlib.util, os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("toy", os.path.join(HERE, "01_toy_npmle_em.py"))
toy = importlib.util.module_from_spec(spec); spec.loader.exec_module(toy)
SEED = 100


def simulate(rng, S, P, effect, viol, imbalance, qc_noise=0.1):
    g_s = np.repeat([0, 1], S)                                   # 2S samples
    u_s = rng.normal(imbalance * g_s, 0.4)
    w_s = u_s + rng.normal(0, qc_noise, size=u_s.size)           # observed QC
    mu = rng.normal(0, 1, size=P)
    y = mu[None, :] + effect * g_s[:, None] + rng.normal(0, 0.5, (2 * S, P))
    z = y + u_s[:, None] + rng.normal(0, 0.45, (2 * S, P))
    p = toy.detect_prob(y)
    if viol:
        lp = np.log(p / (1 - p)) + viol * (u_s[:, None] / 0.4)
        p = 1 / (1 + np.exp(-lp))
    r = rng.uniform(size=y.shape) < p
    g = np.repeat(g_s[:, None], P, axis=1)
    return y.ravel(), z.ravel(), r.ravel(), g.ravel(), np.repeat(w_s, P), w_s, g_s


def strat_em(yb, zb, r, g, h, K, L, H, tol=1e-9, maxit=20000):
    """Shadow EM with detection pi[h, y] (monotone in y) and joint q[g,h,y,z]."""
    D = np.zeros((2, H, K, L)); M = np.zeros((2, H, L))
    for gg in (0, 1):
        for hh in range(H):
            s = (g == gg) & (h == hh)
            np.add.at(D[gg, hh], (yb[s & r], zb[s & r]), 1.0)
            np.add.at(M[gg, hh], zb[s & ~r], 1.0)
    N = D.sum(axis=(2, 3)) + M.sum(axis=2)                        # (2,H)
    pi = np.tile(np.linspace(0.2, 0.9, K), (H, 1))
    q = np.full((2, H, K, L), 1.0 / (K * L))
    ll_old = -np.inf
    for it in range(maxit):
        miss = (1 - pi)[None, :, :, None] * q
        den = miss.sum(axis=2, keepdims=True)
        W = M[:, :, None, :] * miss / np.maximum(den, 1e-300)
        ll = (D * np.log(np.maximum(pi[None, :, :, None] * q, 1e-300))).sum() + \
             (M * np.log(np.maximum(den[:, :, 0, :], 1e-300))).sum()
        q = (D + W) / np.maximum(N[:, :, None, None], 1e-300)
        num = D.sum(axis=(0, 3)); tot = (D + W).sum(axis=(0, 3))   # (H,K)
        for hh in range(H):
            raw = np.where(tot[hh] > 0, num[hh] / np.maximum(tot[hh], 1e-300), 0.5)
            pi[hh] = np.clip(toy.pava(raw, tot[hh]), 1e-6, 1 - 1e-6)
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            break
        ll_old = ll
    return q, N


def arm_means(q, N, mids):
    """Marginal arm means of Y: average stratum means weighted by N[g,h]."""
    py = q.sum(axis=3)                                            # (2,H,K)
    m = (py * mids[None, None, :]).sum(axis=2)                    # (2,H)
    wts = N / N.sum(axis=1, keepdims=True)
    return (m * wts).sum(axis=1)


def one_rep(rng, a, viol, imb):
    y, z, r, g, w, w_s, g_s = simulate(rng, a.S, a.P, a.effect, viol, imb)
    ye, ze = toy.make_grids(y[r], z, a.K, a.L)
    mids = 0.5 * (ye[:-1] + ye[1:])
    yb, zb = toy.to_bin(y, ye), toy.to_bin(z, ze)
    truth = mids[yb[g == 1]].mean() - mids[yb[g == 0]].mean()
    cc = y[r & (g == 1)].mean() - y[r & (g == 0)].mean()
    ym = np.where(r, y, y[r].min()); mn = ym[g == 1].mean() - ym[g == 0].mean()
    _, q1, _, _ = toy.shadow_em(yb, zb, r, g, a.K, a.L)
    sh = toy.effect_from_q(q1, mids)
    if a.H == 0:            # one detection curve per sample (rat)
        H = 2 * a.S
        h = np.repeat(np.arange(H), a.P)
    else:                   # quantile strata of the sample-level QC measure
        H = a.H
        cuts = np.quantile(w_s, np.linspace(0, 1, H + 1)[1:-1])
        h = np.searchsorted(cuts, w, side="right")
    qh, Nh = strat_em(yb, zb, r, g, h, a.K, a.L, H)
    m = arm_means(qh, Nh, mids)
    return dict(truth=truth, CC=cc, MIN=mn, SHADOW=sh, SHADOW_W=m[1] - m[0],
                miss=1 - r.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--S", type=int, default=12, help="samples (rats) per arm")
    ap.add_argument("--P", type=int, default=2000, help="phosphosites")
    ap.add_argument("--effect", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--H", type=int, default=0,
                    help="QC strata; 0 = one detection curve per sample (default)")
    ap.add_argument("--out", default="toy2_results.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED); t0 = time.time()
    lines = ["scenario,method,mean,bias,sd,rmse,mcse_bias"]
    for label, viol, imb in (("A: assumption holds", 0.0, 0.0),
                             ("C: loading violation, unbalanced arms", 1.0, 0.4)):
        rows = [one_rep(rng, a, viol, imb) for _ in range(a.reps)]
        t = np.array([r["truth"] for r in rows])
        print(f"\n=== {label} ===  reps={a.reps}  samples/arm={a.S}  sites={a.P}  "
              f"missing={np.mean([r['miss'] for r in rows]):.3f}  true effect={t.mean():.3f}")
        print(f"{'method':9s} {'mean':>7s} {'bias':>8s} {'SD':>7s} {'RMSE':>7s} {'MCSE':>7s}")
        for mth in ("CC", "MIN", "SHADOW", "SHADOW_W"):
            v = np.array([r[mth] for r in rows]); b = (v - t).mean(); sd = v.std(ddof=1)
            rmse = np.sqrt(((v - t) ** 2).mean()); mc = sd / np.sqrt(len(v))
            print(f"{mth:9s} {v.mean():7.3f} {b:8.4f} {sd:7.4f} {rmse:7.4f} {mc:7.4f}")
            lines.append(f"{label},{mth},{v.mean():.5f},{b:.5f},{sd:.5f},{rmse:.5f},{mc:.5f}")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nwrote {a.out}; time {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
