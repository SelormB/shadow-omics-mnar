# Sibling Peptides as Shadow Variables: Nonparametric Missing-Not-at-Random Inference for Label-Free Proteomics

**Author:** Selorm Buaka, PhD Student, Applied Statistics and Research Methods, University of Northern Colorado ([ORCID 0009-0005-3991-4859](https://orcid.org/0009-0005-3991-4859))

**Compute:** CU Boulder Alpine (RMACC): CPU nodes and an NVIDIA A100 slice · **Language:** Python 3 (NumPy, pandas, JAX), R 4 · **Seed:** 100

**Final report:** [`shadow_omics_final_report.pdf`](shadow_omics_final_report.pdf) (LaTeX source: [`paper/main.tex`](paper/main.tex))

---

## Contents

1. [Summary](#summary)
2. [Why this study](#why-this-study)
3. [Research questions](#research-questions)
4. [Main findings](#main-findings)
5. [Data](#data)
6. [Methods](#methods)
7. [Results: simulation study](#results-simulation-study)
8. [Results: spike-in benchmark accuracy](#results-spike-in-benchmark-accuracy)
9. [Results: interval coverage](#results-interval-coverage)
10. [Results: GPU computation](#results-gpu-computation)
11. [Results: mouse longevity application](#results-mouse-longevity-application)
12. [Interpretation](#interpretation)
13. [Limitations](#limitations)
14. [Reproducing the study](#reproducing-the-study)
15. [Repository layout](#repository-layout)
16. [How to cite](#how-to-cite)
17. [References](#references)
18. [Data use](#data-use)

---

## Summary

In label-free mass-spectrometry proteomics, a peptide that is not detected is usually a peptide whose abundance was low. The missing values are therefore **missing not at random (MNAR)**, and the two standard responses are both biased: analysing only detected values (complete case) shrinks fold changes toward zero, and filling missing values with a low number (minimum value, MinProb, QRILC) pushes them past the truth.

This project uses the **other peptides of the same protein, measured in the same run, as a shadow variable**. They predict the missing peptide's abundance, and by assumption they do not affect whether it is detected once its own abundance is fixed. That assumption identifies the full distribution without any parametric model of detection.

- **Identification:** on discretised grids, the arm distributions and the fold change are identified when a matrix of observed detection probabilities has full column rank (paper, Proposition 1).
- **Estimator:** the nonparametric maximum-likelihood estimator (NPMLE), computed by EM with a monotone (isotonic) detection curve; optionally one curve per run.
- **Sensitivity analysis:** a parameter δ for detection that differs by arm.
- **Inference:** a two-level bootstrap (runs within arm, then proteins), plus a site-calibrated interval when several laboratories are available.
- **GPU:** the bootstrap runs as one batched JAX computation.
- **Evaluation:** a simulation, a 15-site plasma spike-in benchmark with known fold changes, and a randomized mouse longevity study.

**On the benchmark, the shadow-variable EM roughly halved the error of the best standard imputation (mean absolute error 0.13 vs 0.25 log2 units for MinProb) and was nearly unbiased where the other methods were biased in a consistent direction. Bootstrap intervals were too narrow for every method; intervals that add between-site variance from the other sites covered the truth 91% of the time.**

![PYE benchmark: estimate minus known fold change by method and species](figures/fig2_pye_errors.png)

---

## Why this study

- **Missing values in proteomics are informative.** Detection depends on abundance, so the missing values are the low ones (O'Brien et al., 2018).
- **Standard fixes are biased in a predictable direction.** Complete case keeps only the higher values; low-value imputation assumes a detection limit and a distribution the data cannot confirm (Lazar et al., 2016; Wei et al., 2018).
- **Parametric selection models depend on their functional form.** A wrong detection curve gives a wrong answer with no warning.
- **Shadow variables give nonparametric identification** (d'Haultfœuille, 2010; Wang et al., 2014; Miao & Tchetgen Tchetgen, 2016; Miao et al., 2024), and proteomics has a natural one: sibling peptides of the same protein.
- **Benchmarks with known truth now exist.** The PYE plasma spike-in set was measured at many laboratories (Distler et al., 2025), so accuracy and coverage can be checked directly.

---

## Research questions

1. Under what condition are arm-level mean abundances identified with a sibling-peptide shadow variable, and how is the NPMLE computed?
2. How biased is the estimator when the shadow assumption holds and when it is violated, compared with complete case and minimum-value imputation?
3. On real data with known fold changes, how accurate are the estimator and its intervals compared with complete case, minimum value, MinProb and QRILC?
4. How much faster is a batched GPU bootstrap, and does it reproduce the CPU estimates?
5. What does the method change in a randomized proteomics study?

---

## Main findings

1. **Identification is a rank condition.** Under the shadow assumption, the nonresponse odds solve a linear system in observed probabilities; they, the arm distributions and the fold change are identified exactly when its coefficient matrix has full column rank (paper, Proposition 1).
2. **Unbiased when the assumption holds.** In simulation, bias was +0.007 log2 units (MCSE 0.001) for the shadow-variable EM, −0.084 for complete case and +0.226 for minimum value. A loading effect balanced across arms left it unbiased (+0.007).
3. **Arm-differential loading is the real threat, and per-sample curves fix most of it.** An unbalanced loading biased the estimator by +0.108 (complete case −0.191, minimum value +0.484). With one detection curve per sample, the bias fell from +0.127 to +0.046, +0.026 and +0.011 as features per sample grew from 500 to 2000 to 6000.
4. **Best accuracy on the 15-site benchmark.** Over 90 spiked-species cells, mean absolute error was 0.132 (shadow EM), 0.140 (shadow EM, per run), 0.248 (MinProb), 0.406 (QRILC), 0.623 (complete case) and 0.676 (minimum value). The shadow-variable variants had the smallest error in 70 of 90 cells.
5. **Nearly unbiased where others are not.** Mean bias for *E. coli* (true +1) and yeast (true −1.585): complete case −0.389 / +0.856, minimum value +0.535 / −0.815, MinProb +0.211 / −0.222, QRILC +0.296 / −0.487, shadow EM +0.064 / +0.028.
6. **Within-site bootstrap intervals undercover for every method** (22% for shadow EM, 0–11% for the others). Adding between-site variance from the other sites raised coverage to 91% (shadow EM) and 92% (per run), against 83% (MinProb) and 79% (QRILC) with wider intervals.
7. **GPU:** identical estimates (largest difference 4.8 × 10⁻¹³) and 99–180× faster than one CPU core at 1000 bootstrap replicates; 2.8–4.2× faster than a 64-core node.
8. **Application:** in a randomized mouse longevity study, the shadow-variable estimates sat between complete case and minimum value in 90% of comparisons, with complete-case precision. Few pathway effects were distinguishable from zero (6.7% of 90 intervals, no multiplicity correction).

---

## Data

All data are public.

| Data set | Source | Use |
|---|---|---|
| PYE plasma spike-in benchmark (human plasma + yeast + *E. coli*), DIA-NN reports | ProteomeXchange PXD056598 / jPOST JPST003358 (Distler et al., 2025) | Validation with known fold changes |
| Longevity interventions in UM-HET3 mice, dia-PASEF peptide data | ProteomeXchange PXD040497 (Burns et al., 2024) | Application |
| Gene Ontology `go-basic.obo` and mouse annotations | Gene Ontology Consortium | Protein sets for the application |

**PYE design.** Two mixtures A and B with known spike-in ratios: yeast 2:6 (log2 fold change −1.585), *E. coli* 8:4 (+1), human 1:1 (0), at three dilutions (PYE1, PYE3, PYE9). We used 15 site-setups from 8 laboratories, 6 to 12 runs each: 135 site × dilution × species cells, 90 of them for spiked species. Precursors with Q ≤ 0.01 were kept, intensities were log2 `Precursor.Normalised`. Cells had a median of 6,089 precursors (361 to 32,257). Missingness followed abundance: 35% of yeast precursor-runs were undetected in mixture A (where yeast is scarce), 17% of *E. coli* in mixture B, and 6–7% of human precursors.

**Mouse data.** Liver (122,438 peptides, 5,686 proteins, 291 mice; 66.7% missing) and kidney (134,627 peptides, 6,348 proteins, 290 mice; 65.3% missing). Five interventions (rapamycin, acarbose, canagliflozin, 17α-estradiol, caloric restriction) against control, 26–27 treated and 52 control mice per comparison.

---

## Methods

**Shadow assumption.** For precursor *i* in run *h*: *Y* is its true log2 intensity, *R* = 1 if detected, *Z* the mean log2 intensity of the protein's other detected precursors in that run (a separate level when none). The assumption is R ⊥ (Z, G) | Y: detection depends on a precursor's own intensity, not on its siblings or its arm once that is fixed. Nothing is assumed about the shape of P(R = 1 | Y) or the joint law of (Y, Z).

**Identification (Proposition 1).** With Y on K bins and Z on L bins, P(Z = l, R = 0 | G = g) = Σₖ oₖ · P(Y = k, Z = l, R = 1 | G = g), where oₖ = (1 − πₖ)/πₖ are the nonresponse odds. This is a linear system in the odds; they are identified exactly when the 2L × K matrix of observed probabilities has rank K. Positivity (πₖ > 0) limits the Y-grid to the observed range.

**NPMLE by EM.** The E-step spreads each undetected precursor over Y-bins in proportion to (1 − πₖ) q_g(k, l); the M-step updates q_g by multinomial counts and π by weighted isotonic regression (pool-adjacent-violators), so detection is nondecreasing in intensity. K = 12 and L = 16 on the benchmark.

**Per-run curves (SHADOW_RUN).** The assumption is weakened to R ⊥ (Z, G) | (Y, H) with H the run, and one monotone curve is fitted per run (per mouse in the application).

**Sensitivity analysis.** logit P(R = 1 | Y, G = 1) = logit P(R = 1 | Y, G = 0) + δ, refitted over a grid of δ; the tipping point is the smallest |δ| at which the interval includes zero.

**Inference.** Two-level bootstrap: runs within arm, then protein groups with their precursors (B = 1000 on the benchmark, 500 in the application). **Site-calibrated interval** for site *j*: estimate ± 1.96 √(se² + τ̂²), with the between-site variance τ̂² estimated from the *other* sites only; the truth is never used.

**Comparators.** Complete case; minimum value; MinProb (draws from N(run's 1% quantile, median precursor SD)); QRILC (left-censored normal per run fitted by quantile regression, draws from its truncated lower tail). MinProb and QRILC average five imputations. All methods use the same units and bootstrap.

**GPU.** Each bootstrap replicate's count tensors are exact weighted sums of per-(run, protein) tensors, so all replicates' EMs run as one batched JAX computation in float64.

---

## Results: simulation study

![Simulation: bias by scenario, per-sample curves, and δ sensitivity](figures/fig1_simulation.png)

200 replicates with 6,000 observations per arm (first design) and 100 replicates with 12 samples per arm (second design); seed 100 (`results/toy_results.csv`, `results/toy2_results_P*.csv`, `results/delta_sensitivity.csv`).

| Scenario | Complete case | Minimum value | Shadow EM |
|---|---|---|---|
| A: assumption holds | −0.084 | +0.226 | **+0.007** |
| B: loading violation, balanced arms | −0.080 | +0.209 | **+0.007** |
| C: loading violation, unbalanced arms | −0.191 | +0.484 | +0.108 |

Bias of the arm difference (log2 units; MCSE ≤ 0.005).

| Features per sample (scenario C) | Shadow EM, one curve | Shadow EM, one curve per sample |
|---|---|---|
| 500 | +0.127 | +0.046 |
| 2000 | +0.125 | +0.026 |
| 6000 | +0.118 | **+0.011** |

The δ analysis moved the estimate in the right direction. In scenario A the δ = 0 interval (0.078 to 0.140) covered the truth (0.104). In scenario C the δ = 0 estimate (0.219) was far above the truth (0.067), δ = 1.5 pulled it to 0.104, but no interval in [−1, 2] covered the truth: the sensitivity analysis shows the direction and size of the problem but does not by itself recover a strongly arm-differential mechanism.

---

## Results: spike-in benchmark accuracy

15 site-setups × 3 dilutions × 3 species, B = 1000 (`results_final/results/pye_validation.csv`, `results_final/results/comparators_*.csv`, summary in `results_final/results/comparators_summary.txt`).

| Method | MAE, spiked species | Bias, *E. coli* (true +1) | Bias, yeast (true −1.585) | Cells with smallest error (of 90) |
|---|---|---|---|---|
| Complete case | 0.623 | −0.389 | +0.856 | 0 |
| Minimum value | 0.676 | +0.535 | −0.815 | 2 |
| MinProb | 0.248 | +0.211 | −0.222 | 7 |
| QRILC | 0.406 | +0.296 | −0.487 | 11 |
| **Shadow EM** | **0.132** | **+0.064** | **+0.028** | **49** |
| Shadow EM, per run | 0.140 | +0.067 | +0.023 | 21 |

For human precursors (true fold change 0, low balanced missingness), all six methods were close (MAE 0.047–0.058), as they should be.

---

## Results: interval coverage

![Coverage and width of 95% intervals](figures/fig3_pye_coverage.png)

| Method | Bootstrap coverage | Site-calibrated coverage | Calibrated width (median, log2) |
|---|---|---|---|
| Complete case | 0.00 | 0.03 | 0.55 |
| Minimum value | 0.04 | 0.29 | 1.08 |
| MinProb | 0.10 | 0.83 | 0.79 |
| QRILC | 0.11 | 0.79 | 1.13 |
| **Shadow EM** | 0.22 | **0.91** | **0.58** |
| Shadow EM, per run | 0.38 | **0.92** | 0.65 |

Spiked species, 90 cells. Within-site bootstrap intervals capture run and protein sampling, not laboratory-to-laboratory shifts; even for human precursors their coverage was only 0.56–0.69. Calibration cannot rescue complete case or minimum value, whose bias exceeds any plausible between-site spread.

---

## Results: GPU computation

![GPU speed-up and wall time](figures/fig4_gpu.png)

| Cell | Precursors | CPU, 1 core (s) | GPU (s) | Speed-up vs 1 core | vs 64-core node |
|---|---|---|---|---|---|
| D_Vanq_ex PYE1 *E. coli* | 6000 | 373.0 | 2.11 | 177 | 3.9 |
| D_Vanq_ex PYE1 yeast | 6000 | 422.3 | 2.35 | 180 | 4.2 |
| H_ulti_ex PYE3 *E. coli* | 6000 | 268.2 | 1.72 | 156 | 3.8 |
| H_ulti_ex PYE3 yeast | 6000 | 384.4 | 2.74 | 141 | 3.3 |
| L_ulti_ex PYE9 *E. coli* | 826 | 63.2 | 0.53 | 120 | 3.4 |
| L_ulti_ex PYE9 yeast | 415 | 76.4 | 0.77 | 99 | 2.8 |

B = 1000, steady state (`results/gpu_benchmark.txt`, `results/cpu_baseline.txt`). Largest GPU–CPU difference: 7 × 10⁻¹⁵ on the original data, 4.8 × 10⁻¹³ on bootstrap replicates. A 5000-replicate bootstrap took 3–13 s on the GPU against 5–35 min on one core. The first GPU call includes compilation (up to six minutes for a new shape).

---

## Results: mouse longevity application

![Liver 17α-estradiol effects and interval widths](figures/fig5_application.png)

90 comparisons (2 tissues × 5 interventions × 9 protein sets), B = 500 (`results_m005/m005_sets_all.csv`, `results_m005/m005_sets.txt`).

| Method | Median 95% CI width | Share of CIs excluding 0 |
|---|---|---|
| Complete case | 0.209 | 1.1% |
| Minimum value | 0.451 | 7.8% |
| **Shadow EM** | 0.224 | 6.7% |
| Shadow EM, per mouse | 0.634 | 0.0% |

- The shadow-variable estimates lay between complete case and minimum value in 90% of comparisons and tracked minimum value in direction (correlation 0.95), with intervals as narrow as complete case.
- Liver, 17α-estradiol: cytosolic ribosome +0.139 (95% CI 0.029 to 0.232) and translation +0.111 (0.023 to 0.176), where complete case gave −0.046 and −0.026.
- Liver, caloric restriction: oxidative phosphorylation +0.227 (0.110 to 0.339), against +0.075 (−0.041 to 0.180) for complete case.
- 6.7% of intervals excluding zero is close to the 5% expected by chance without multiplicity correction: these are hypotheses, not findings. Per-mouse detection curves were unstable at this size.

---

## Interpretation

- **The standard methods are wrong in a consistent direction,** so more replicates do not fix them: complete case toward zero, low-value imputation past the truth.
- **Sibling peptides carry enough information to correct this without a parametric detection model,** and the correction held across 15 laboratory set-ups and three dilutions.
- **Single-laboratory intervals are too narrow for every method.** Honest coverage needs multi-site data or an external estimate of between-site variance.
- **Per-run detection curves help when features are plentiful** (thousands of precursors per run) and hurt when they are not (about 80 mice and modest protein sets).

---

## Limitations

1. **The shadow assumption can fail.** Run-level loading that differs by arm violates it; per-run curves repair most of this only with many features per run. The δ analysis shows the direction but did not recover the truth under a strong violation.
2. **The shadow variable uses detected siblings,** so it is itself shaped by detection, and it carries no information when no sibling is detected.
3. **Positivity:** below the lowest detected intensity nothing is identified; the bottom bin absorbs that region.
4. **Within-site bootstrap intervals undercover** for every method; calibration needs several sites.
5. **One benchmark design:** DIA-NN output and spike-in species; other software and acquisition modes may differ.
6. **The application** found few effects distinguishable from zero and used no multiplicity correction.
7. **GPU gains need a reused compiled computation;** single fits are faster on CPU.

---

## Reproducing the study

All jobs ran on CU Boulder Alpine with a conda environment named `shadow` (NumPy, pandas, SciPy, JAX with CUDA, matplotlib). Each `slurm/*.sh` script sources `slurm/env.sh`, which finds the environment.

| Step | Script | Output |
|---|---|---|
| Simulation | `slurm/01_toy.sh`, `slurm/04_samples_sites.sh`, `slurm/03_delta.sh` | `results/toy*_results*.csv`, `results/delta_sensitivity.csv` |
| Benchmark download | `slurm/11_pye_download.sh` (uses `py/07_list_jpost.py`, `py/08_get_pye_site.py`) | raw DIA-NN reports (not in the repo) |
| Benchmark validation, GPU bootstrap | `slurm/16_run_final.sh` (`py/14_gpu_validation.py`) | `results_final/results/pye_validation*.csv` |
| Comparators | `slurm/20_run_comparators.sh` (`py/20_comparators.py`) | `results_final/results/comparators_*` |
| GPU benchmark | `slurm/13_gpu_benchmark.sh`, `slurm/17_cpu_baseline.sh` | `results/gpu_benchmark.*`, `results/cpu_baseline.*`, `results/cpu_vs_gpu.csv` |
| Application | `slurm/19_run_m005.sh` (`py/19_m005_sets.py`) | `results_m005/*` |
| Figures and every quoted number | `slurm/21_figures.sh` (`py/21_figures.py`) | `figures/*.pdf`, `figures/*.png`, `figures/numbers.txt` |

`results/` also holds the earlier B = 50 benchmark run (`pye_validation_*.csv`) and data checks (`pye_inspect.txt`, `jpost_files.csv`, `dataset_files.csv`). The `R/` scripts and `results/motrpac_*`, `results/plex_*`, `results/metab_*` are a preliminary missingness survey of the MoTrPAC rat data that motivated the design; they are not part of the paper's analyses.

---

## Repository layout

```
py/               simulation, benchmark pipeline, GPU EM, comparators, application, figures
R/                preliminary MoTrPAC missingness survey
slurm/            Alpine job scripts (one per step) and env.sh
results/          simulation results, GPU and CPU benchmarks, earlier B = 50 benchmark run
results_final/    final benchmark results (B = 1000), comparators, per-site logs
results_m005/     mouse longevity application
figures/          paper figures (generated on Alpine by py/21_figures.py) and numbers.txt
paper/            LaTeX source of the report, with code/ for the appendix listing
shadow_omics_final_report.pdf
CITATION.cff
```

---

## How to cite

> Buaka, S. (2026). *Sibling Peptides as Shadow Variables: Nonparametric Missing-Not-at-Random Inference for Label-Free Proteomics, with a GPU-Accelerated EM Validated on a 15-Site Spike-In Benchmark.* GitHub repository, https://github.com/SelormB/shadow-omics-mnar

See [`CITATION.cff`](CITATION.cff).

---

## References

- Bradbury, J., Frostig, R., Hawkins, P., et al. (2018). JAX: composable transformations of Python+NumPy programs. https://github.com/jax-ml/jax
- Burns, A. R., Wiedrick, J., Feryn, A., et al. (2024). Proteomic changes induced by longevity-promoting interventions in mice. *GeroScience*, 46(2), 1543–1560.
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society, Series B*, 39(1), 1–38.
- Demichev, V., Messner, C. B., Vernardis, S. I., Lilley, K. S., & Ralser, M. (2020). DIA-NN: neural networks and interference correction enable deep proteome coverage in high throughput. *Nature Methods*, 17(1), 41–44.
- D'Haultfœuille, X. (2010). A new instrumental method for dealing with endogenous selection. *Journal of Econometrics*, 154(1), 1–15.
- Distler, U., Yoo, H. B., Kardell, O., et al. (2025). Multicenter evaluation of label-free quantification in human plasma on a high dynamic range benchmark set. *Nature Communications*, 16, 8774.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Kiefer, J., & Wolfowitz, J. (1956). Consistency of the maximum likelihood estimator in the presence of infinitely many incidental parameters. *Annals of Mathematical Statistics*, 27(4), 887–906.
- Lazar, C., Gatto, L., Ferro, M., Bruley, C., & Burger, T. (2016). Accounting for the multiple natures of missing values in label-free quantitative proteomics data sets to compare imputation strategies. *Journal of Proteome Research*, 15(4), 1116–1125.
- Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley.
- Miao, W., & Tchetgen Tchetgen, E. J. (2016). On varieties of doubly robust estimators under missingness not at random with a shadow variable. *Biometrika*, 103(2), 475–482.
- Miao, W., Liu, L., Li, Y., Tchetgen Tchetgen, E. J., & Geng, Z. (2024). Identification and semiparametric efficiency theory of nonignorable missing data with a shadow variable. *ACM/IMS Journal of Data Science*, 1(2), 1–23.
- Morris, T. P., White, I. R., & Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine*, 38(11), 2074–2102.
- O'Brien, J. J., Gunawardena, H. P., Paulo, J. A., et al. (2018). The effects of nonignorable missing data on label-free mass spectrometry proteomics experiments. *Annals of Applied Statistics*, 12(4), 2075–2095.
- Robertson, T., Wright, F. T., & Dykstra, R. L. (1988). *Order Restricted Statistical Inference*. Wiley.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581–592.
- Wang, S., Shao, J., & Kim, J. K. (2014). An instrumental variable approach for identification and estimation with nonignorable nonresponse. *Statistica Sinica*, 24(3), 1097–1116.
- Wei, R., Wang, J., Su, M., et al. (2018). Missing value imputation approach for mass spectrometry-based metabolomics data. *Scientific Reports*, 8, 663.

---

## Data use

All data are public ProteomeXchange deposits (PXD056598, PXD040497) and public Gene Ontology files. Raw downloads are not redistributed here; the scripts download them. Result tables contain only summary estimates.
