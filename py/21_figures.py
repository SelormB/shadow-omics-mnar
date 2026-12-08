#!/usr/bin/env python3
"""Paper figures for the shadow-variable project, built only from the result files the
pipeline wrote on the cluster. Run from the project folder:  python py/21_figures.py
Writes figures/fig1_simulation.{pdf,png} ... figures/fig5_application.{pdf,png}
and figures/numbers.txt (every number quoted in the paper, recomputed here)."""
import glob, importlib.util, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs("figures", exist_ok=True)
spec = importlib.util.spec_from_file_location("pipe", os.path.join(HERE, "09_pye_pipeline.py"))
pipe = importlib.util.module_from_spec(spec); spec.loader.exec_module(pipe)

OK = {"CC": "#999999", "MIN": "#E69F00", "MINPROB": "#56B4E9", "QRILC": "#009E73",
      "SHADOW": "#0072B2", "SHADOW_RUN": "#D55E00"}                   # Okabe-Ito
LAB = {"CC": "Complete case", "MIN": "Minimum value", "MINPROB": "MinProb", "QRILC": "QRILC",
       "SHADOW": "Shadow EM", "SHADOW_RUN": "Shadow EM (per run)"}
ORDER = ["CC", "MIN", "MINPROB", "QRILC", "SHADOW", "SHADOW_RUN"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif"})
num = []


def read_unquoted(fn, ntail):
    """CSV whose first column (scenario label) may contain unquoted commas."""
    lines = open(fn).read().strip().splitlines()
    hdr = lines[0].split(","); rows = []
    for ln in lines[1:]:
        parts = ln.split(","); head, tail = ",".join(parts[:-ntail]), parts[-ntail:]
        rows.append([head] + tail)
    d = pd.DataFrame(rows, columns=hdr)
    for c in hdr[1:]:
        try:
            d[c] = pd.to_numeric(d[c])
        except (ValueError, TypeError):
            pass
    return d


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("wrote figures/" + name)


# ------------------------------------------------------------------ Figure 1: simulation
toy = read_unquoted("results/toy_results.csv", 6)
dl = read_unquoted("results/delta_sensitivity.csv", 5)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
scen = list(dict.fromkeys(toy.scenario))
short = ["A: assumption\nholds", "B: violated,\nbalanced", "C: violated,\nunbalanced"]
w = 0.26
for j, m in enumerate(["CC", "MIN", "SHADOW"]):
    d = toy[toy.method == m].set_index("scenario").loc[scen]
    ax[0].bar(np.arange(3) + (j - 1) * w, d.bias, w, yerr=1.96 * d.mcse_bias, color=OK[m], label=LAB[m])
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xticks(range(3)); ax[0].set_xticklabels(short, fontsize=7.5)
ax[0].set_ylabel("Bias of the arm difference (log2)"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("a  Shadow EM vs simple fixes", loc="left", fontsize=9)
P, sh, sw = [], [], []
for f in sorted(glob.glob("results/toy2_results_P*.csv"), key=lambda s: int(s.split("_P")[1][:-4])):
    t = read_unquoted(f, 6); c = t[t.scenario.str.startswith("C")].set_index("method")
    P.append(int(f.split("_P")[1][:-4])); sh.append(c.loc["SHADOW", "bias"]); sw.append(c.loc["SHADOW_W", "bias"])
ax[1].plot(P, sh, "o-", color=OK["SHADOW"], label="Shadow EM, one detection curve")
ax[1].plot(P, sw, "s-", color=OK["SHADOW_RUN"], label="Shadow EM, one curve per sample")
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xscale("log"); ax[1].minorticks_off(); ax[1].set_xticks(P); ax[1].set_xticklabels([str(p) for p in P])
ax[1].set_xlabel("Features per sample (P)"); ax[1].set_ylabel("Bias, scenario C (log2)")
ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("b  Per-sample curves remove loading bias", loc="left", fontsize=9)
for s, col, mk in (("A", "#0072B2", "o"), ("C", "#D55E00", "s")):
    d = dl[dl.scenario.str.startswith(s)]
    ax[2].plot(d.delta, d.estimate, mk + "-", color=col, ms=3, label=f"scenario {s}")
    ax[2].fill_between(d.delta, d.ci_low, d.ci_high, color=col, alpha=0.15, lw=0)
    ax[2].axhline(d.true_effect_binned.iloc[0], color=col, ls=":", lw=1)
ax[2].axhline(0, color="k", lw=0.6); ax[2].set_xlabel(r"Sensitivity parameter $\delta$ (log-odds)")
ax[2].set_ylabel("Estimated effect (log2)"); ax[2].legend(frameon=False, fontsize=7)
ax[2].set_title(r"c  $\delta$ sensitivity analysis", loc="left", fontsize=9)
save(fig, "fig1_simulation")
for _, r in toy.iterrows():
    num.append(f"toy | {r.scenario} | {r.method}: bias {r.bias:+.3f} (MCSE {r.mcse_bias:.3f}), RMSE {r.rmse:.3f}")
for p_, a_, b_ in zip(P, sh, sw):
    num.append(f"toy2 scenario C, P={p_}: SHADOW bias {a_:+.3f}, SHADOW_W bias {b_:+.3f}")

# ------------------------------------------------------------------ PYE results (6 methods)
base = pd.read_csv("results_final/results/pye_validation.csv")
cmp_ = pd.concat([pd.read_csv(f) for f in glob.glob("results_final/results/comparators_*.csv")
                  if not f.endswith("summary.csv")], ignore_index=True)
res = pd.concat([base[~base.method.isin(["MINPROB", "QRILC"])], cmp_], ignore_index=True)
res["flag"] = res["flag"].fillna(""); ok = res[res.flag == ""].copy()
num.append(f"PYE: sites {ok.site.nunique()}, cells {len(ok) // 6}, methods {sorted(ok.method.unique())}")
nh = ok[ok.species != "HUMAN"]
mae = nh.assign(a=nh.error.abs()).groupby("method").a.mean()
num.append("PYE non-human MAE: " + ", ".join(f"{m} {mae[m]:.3f}" for m in ORDER))
best = nh.loc[nh.assign(a=nh.error.abs()).groupby(["site", "dilution", "species"]).a.idxmin(), "method"].value_counts()
num.append("PYE best-method counts (non-human cells): " + ", ".join(f"{m} {best.get(m, 0)}" for m in ORDER)
           + f" of {best.sum()}")
for sp in ("ECOLI", "YEAST", "HUMAN"):
    d = ok[ok.species == sp].groupby("method").error.agg(["mean", lambda x: x.abs().mean()])
    num.append(f"PYE {sp}: " + ", ".join(f"{m} bias {d.loc[m].iloc[0]:+.3f} MAE {d.loc[m].iloc[1]:.3f}" for m in ORDER))
num.append("PYE missing share (median over cells): A {:.2f}, B {:.2f}".format(ok.missing_A.median(), ok.missing_B.median()))
num.append("PYE precursors per cell: median {:.0f}, range {:.0f}-{:.0f}".format(
    ok.n_precursors.median(), ok.n_precursors.min(), ok.n_precursors.max()))

# Figure 2: errors by method, species, dilution
fig, ax = plt.subplots(1, 3, figsize=(10, 3.3), sharey=False)
rng = np.random.default_rng(100)
for k, sp in enumerate(["ECOLI", "YEAST", "HUMAN"]):
    d = ok[ok.species == sp]
    for j, m in enumerate(ORDER):
        e = d[d.method == m].error.values
        ax[k].boxplot(e, positions=[j], widths=0.55, showfliers=False, medianprops=dict(color="k"),
                      boxprops=dict(color=OK[m]), whiskerprops=dict(color=OK[m]), capprops=dict(color=OK[m]))
        ax[k].scatter(j + rng.uniform(-0.18, 0.18, e.size), e, s=6, color=OK[m], alpha=0.7, lw=0)
    ax[k].axhline(0, color="k", lw=0.6)
    ax[k].set_xticks(range(6)); ax[k].set_xticklabels([LAB[m] for m in ORDER], rotation=40, ha="right", fontsize=7)
    tr = {"ECOLI": "+1.00", "YEAST": "-1.58", "HUMAN": "0"}[sp]
    ax[k].set_title(f"{'abc'[k]}  {sp.title() if sp != 'ECOLI' else 'E. coli'} (true log2 FC {tr})", loc="left", fontsize=9)
ax[0].set_ylabel("Estimate - truth (log2)")
save(fig, "fig2_pye_errors")

# Figure 3: coverage, bootstrap vs site-calibrated (non-human)
cal = pipe.site_calibrated(ok)
cov = nh.groupby("method").covers_truth.mean()
cc = cal[cal.species != "HUMAN"].groupby("method").agg(c=("covers_cal", "mean"), w=("width_cal", "median"))
fig, ax = plt.subplots(1, 2, figsize=(8, 3.1))
x = np.arange(6)
ax[0].bar(x - 0.2, [cov[m] for m in ORDER], 0.38, color=[OK[m] for m in ORDER], alpha=0.45, label="Bootstrap only")
ax[0].bar(x + 0.2, [cc.c[m] for m in ORDER], 0.38, color=[OK[m] for m in ORDER], label="Site-calibrated")
ax[0].axhline(0.95, color="k", ls="--", lw=0.8)
ax[0].set_xticks(x); ax[0].set_xticklabels([LAB[m] for m in ORDER], rotation=40, ha="right", fontsize=7)
ax[0].set_ylabel("Coverage of the true fold change"); ax[0].set_ylim(0, 1.05)
ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("a  95% interval coverage (E. coli, yeast)", loc="left", fontsize=9)
ax[1].bar(x, [cc.w[m] for m in ORDER], 0.6, color=[OK[m] for m in ORDER])
ax[1].set_xticks(x); ax[1].set_xticklabels([LAB[m] for m in ORDER], rotation=40, ha="right", fontsize=7)
ax[1].set_ylabel("Median width (log2)"); ax[1].set_title("b  Site-calibrated interval width", loc="left", fontsize=9)
save(fig, "fig3_pye_coverage")
num.append("PYE non-human coverage, bootstrap: " + ", ".join(f"{m} {cov[m]:.2f}" for m in ORDER))
num.append("PYE non-human coverage, site-calibrated: " + ", ".join(f"{m} {cc.c[m]:.2f}" for m in ORDER))
num.append("PYE non-human calibrated width (median): " + ", ".join(f"{m} {cc.w[m]:.2f}" for m in ORDER))
hc = ok[ok.species == "HUMAN"].groupby("method").covers_truth.mean()
num.append("PYE human coverage, bootstrap: " + ", ".join(f"{m} {hc[m]:.2f}" for m in ORDER))

# ------------------------------------------------------------------ Figure 4: GPU
gb = pd.read_csv("results/gpu_benchmark.csv")
fig, ax = plt.subplots(1, 2, figsize=(8, 3.1))
mk = iter("osD^v<")
for (s, dl_, sp), d in gb.groupby(["site", "dilution", "species"]):
    m_ = next(mk)
    ax[0].plot(d.B, d.speedup, m_ + "-", ms=4, label=f"{s} {dl_} {sp.title()} ({d.precursors.iloc[0]} prec.)")
    ax[1].plot(d.B, d.cpu_sec_total / 60, m_ + "--", ms=3, color="0.5")
    ax[1].plot(d.B, d.gpu_sec / 60, m_ + "-", ms=4)
ax[0].set_xscale("log"); ax[0].set_xlabel("Bootstrap replicates B"); ax[0].set_ylabel("Speed-up vs one CPU core")
ax[0].legend(frameon=False, fontsize=6); ax[0].set_title("a  GPU speed-up (A100 slice)", loc="left", fontsize=9)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("Bootstrap replicates B")
ax[1].set_ylabel("Wall time (minutes)"); ax[1].set_title("b  Time: CPU (dashed) vs GPU (solid)", loc="left", fontsize=9)
save(fig, "fig4_gpu")
num.append(f"GPU speed-up vs 1 core: min {gb.speedup.min():.1f}, max {gb.speedup.max():.1f}; at B=1000: "
           f"{gb[gb.B == 1000].speedup.min():.1f}-{gb[gb.B == 1000].speedup.max():.1f}")
num.append(f"GPU max |GPU-CPU| bootstrap {gb.max_abs_diff_vs_cpu.max():.1e}, original {gb.max_abs_diff_original.max():.1e}")
if os.path.exists("results/cpu_vs_gpu.csv"):
    cg = pd.read_csv("results/cpu_vs_gpu.csv")
    num.append(f"GPU vs 64-core CPU node at B=1000: {cg.speedup_vs_cpu_node.min():.1f}-{cg.speedup_vs_cpu_node.max():.1f}x")

# ------------------------------------------------------------------ Figure 5: application
ap = pd.read_csv("results_m005/m005_sets_all.csv")
ap["width"] = ap.ci_high - ap.ci_low
meth4 = ["CC", "MIN", "SHADOW", "SHADOW_RUN"]
sel = ap[(ap.tissue == "liver") & (ap.intervention == "17a-estradiol")]
sets = [s for s in sel.set.unique() if not s.startswith("all")] + [s for s in sel.set.unique() if s.startswith("all")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
for j, m in enumerate(meth4):
    d = sel[sel.method == m].set_index("set").loc[sets]
    y = np.arange(len(sets)) + (j - 1.5) * 0.18
    ax[0].errorbar(d.estimate, y, xerr=[d.estimate - d.ci_low, d.ci_high - d.estimate], fmt="o", ms=3,
                   color=OK[m], lw=1, label=dict(LAB, SHADOW_RUN="Shadow EM (per mouse)")[m])
ax[0].axvline(0, color="k", lw=0.6); ax[0].set_yticks(range(len(sets))); ax[0].set_yticklabels(sets, fontsize=7)
ax[0].invert_yaxis(); ax[0].set_xlabel("Effect on mean log2 abundance (treated - control)")
ax[0].legend(frameon=False, fontsize=7, loc="lower right")
ax[0].set_title("a  Liver, 17α-estradiol vs control (95% bootstrap CI)", loc="left", fontsize=9)
wd = [ap[ap.method == m].width.values for m in meth4]
bp = ax[1].boxplot(wd, positions=range(4), widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="k"))
for b, m in zip(bp["boxes"], meth4):
    b.set_facecolor(OK[m]); b.set_alpha(0.6)
L5 = dict(LAB, SHADOW_RUN="Shadow EM (per mouse)")
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([L5[m] for m in meth4], rotation=30, ha="right", fontsize=7)
ax[1].set_ylabel("95% CI width (log2)"); ax[1].set_title("b  Interval width, all 90 comparisons", loc="left", fontsize=9)
save(fig, "fig5_application")
n_cells = ap.groupby(["tissue", "intervention", "set"]).ngroups
num.append(f"M005: tissues {sorted(ap.tissue.unique())}, interventions {sorted(ap.intervention.unique())}, "
           f"comparisons {n_cells}, missing share median {ap.missing.median():.2f} (range {ap.missing.min():.2f}-{ap.missing.max():.2f})")
num.append("M005 median CI width: " + ", ".join(f"{m} {ap[ap.method == m].width.median():.3f}" for m in meth4))
num.append("M005 share of CIs excluding 0: " + ", ".join(f"{m} {ap[ap.method == m].excludes0.mean():.3f}" for m in meth4))
num.append("M005 mice per arm (treated+control) examples: " + ", ".join(
    sorted({f"{r.tissue}/{r.intervention}: {r.treated}+{r.control}" for r in ap.itertuples()})[:10]))
cs = ap.pivot_table(index=["tissue", "intervention", "set"], columns="method", values="estimate")
num.append("M005 correlation of estimates: " + ", ".join(
    f"SHADOW~{m} {cs.SHADOW.corr(cs[m]):.2f}" for m in ["CC", "MIN", "SHADOW_RUN"]))
num.append("M005 SHADOW between CC and MIN in share of comparisons: {:.2f}".format(
    ((cs.SHADOW - cs.CC) * (cs.MIN - cs.SHADOW) >= 0).mean()))
open("figures/numbers.txt", "w").write("\n".join(num) + "\n")
print("\n".join(num))
