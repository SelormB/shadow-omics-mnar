"""Fair CPU baseline for the GPU benchmark: the same NumPy EM (13_gpu_em.em_np) on the
same cells and the same bootstrap scheme, spread over every core of a CPU node
(one replicate per worker process). Compared against results/gpu_benchmark.csv.

usage:  python py/15_cpu_baseline.py --B 1000            (workers = all visible cores)
"""
import argparse, os, sys, time
import importlib.util
import multiprocessing as mp
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gpu", os.path.join(HERE, "13_gpu_em.py"))
gpu = importlib.util.module_from_spec(spec); spec.loader.exec_module(gpu)
pipe = gpu.pipe
SEED = 100
_G = {}


def _one(b):
    D, M = gpu.rep_tensors_np(_G["Cd"], _G["Cm"], _G["W"][b], _G["S"][b], _G["sa"])
    return gpu.effects_np(D, M, _G["mids"], _G["K"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="D_Vanq_ex:1:ECOLI,D_Vanq_ex:1:YEAST,H_ulti_ex:3:ECOLI,"
                                        "H_ulti_ex:3:YEAST,L_ulti_ex:9:ECOLI,L_ulti_ex:9:YEAST")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=0, help="0 = all cores Slurm gave the job")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--max_precursors", type=int, default=6000, help="match the GPU benchmark")
    a = ap.parse_args()
    nw = a.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("SLURM_NTASKS", os.cpu_count())))
    rng = np.random.default_rng(SEED)
    log, rows = [], []
    def say(s=""):
        print(s, flush=True); log.append(s)
    say(f"CPU baseline: NumPy EM, {nw} worker processes (1 thread each), B={a.B}")
    for cell in a.cells.split(","):
        site, d, sp = cell.split(":")
        fn = os.path.join(pipe.RAW, f"{site[0]}{d}{site[1:]}_report.tsv")
        if not os.path.exists(fn):
            say(f"{cell}: file missing -- skipped"); continue
        df, _, _ = pipe.load_report(fn); mix, _ = pipe.assign_mixture(df)
        u = pipe.build_units(df, mix, sp)
        peps = u["Precursor.Id"].unique()
        if a.max_precursors and len(peps) > a.max_precursors:   # same subset as 13_gpu_em.py
            keep = set(np.random.default_rng(SEED).choice(peps, a.max_precursors, replace=False))
            u = u[u["Precursor.Id"].isin(keep)]
        u = u.reset_index(drop=True)
        yb, zb, mids = gpu.bins(u, a.K, a.L)
        Cd, Cm, arm, P = gpu.unit_counts(u, yb, zb, a.K, a.L)
        W, S, sa = gpu.draw_reps(rng, a.B, P, arm)
        _G.update(Cd=Cd, Cm=Cm, W=W, S=S, sa=sa, mids=mids, K=a.K)
        t = time.perf_counter()
        with mp.get_context("fork").Pool(nw) as pool:
            out = pool.map(_one, range(a.B), chunksize=max(1, a.B // (4 * nw)))
        secs = time.perf_counter() - t
        rows.append(dict(site=site, dilution=f"PYE{d}", species=sp, B=a.B, workers=nw, cpu_node_sec=secs))
        say(f"{site} PYE{d} {sp}: {a.B} replicates on {nw} cores in {secs:.1f} s "
            f"({secs / a.B * nw:.3f} core-s per replicate)")
    res = pd.DataFrame(rows)
    res.to_csv("results/cpu_baseline.csv", index=False)
    gb = "results/gpu_benchmark.csv"
    if len(res) and os.path.exists(gb):
        g = pd.read_csv(gb)
        m = res.merge(g[g.B == a.B][["site", "dilution", "species", "gpu_sec", "cpu_sec_total"]],
                      on=["site", "dilution", "species"], how="left")
        m["speedup_vs_1_core"] = m.cpu_sec_total / m.gpu_sec
        m["speedup_vs_cpu_node"] = m.cpu_node_sec / m.gpu_sec
        m.to_csv("results/cpu_vs_gpu.csv", index=False)
        say("\n" + "=" * 90)
        say(f"GPU vs CPU at B = {a.B} (GPU = A100 3g.20gb slice, steady state)")
        say(m[["site", "dilution", "species", "cpu_sec_total", "cpu_node_sec", "gpu_sec",
               "speedup_vs_1_core", "speedup_vs_cpu_node"]].round(2).to_string(index=False))
    open("results/cpu_baseline.txt", "w").write("\n".join(log) + "\n")
    return 0 if len(res) else 1


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
