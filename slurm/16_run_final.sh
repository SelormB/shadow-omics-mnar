#!/bin/bash
# Run from the login node:   bash shadow_omics/slurm/16_run_final.sh
# Submits (1) the final GPU validation, one site at a time, then its combine step, and
# (2) the 64-core CPU baseline, which runs at the same time on a CPU node.
cd /projects/$USER
if ! bash -c 'export ENV_NAME=shadow; source shadow_omics/slurm/env.sh >/dev/null && python -c "import numpy, pandas, jax"'; then
  echo "STOP: the shadow environment is not usable (see the messages above)"; exit 1
fi
n=$(ls /scratch/alpine/$USER/shadow_omics/raw/pye_sites/*_report.tsv 2>/dev/null | wc -l)
echo "PYE report files on scratch: $n (45 expected)"
if [ "$n" -lt 40 ]; then echo "STOP: files missing (scratch purge?) -- run: bash shadow_omics/slurm/11_run_pye_all.sh first"; exit 1; fi
mkdir -p shadow_omics/results_final/results
ARR=$(sbatch --parsable shadow_omics/slurm/16_val_cpu_site.sh) || { echo "STOP: job not accepted (see the messages above)"; exit 1; }
CMB=$(sbatch --parsable --dependency=afterany:$ARR shadow_omics/slurm/16_gpu_val_combine.sh)
squeue -u $USER -h -n cpu_base | grep -q . && CPU="already queued" || CPU=$(sbatch --parsable shadow_omics/slurm/17_cpu_baseline.sh)
echo "validation: job $ARR (15 sites in parallel, CPU)   combine: job $CMB   CPU baseline: job $CPU"
echo "results:  shadow_omics/results_final/results/pye_validation.txt   and   shadow_omics/results/cpu_baseline.txt"
