#!/bin/bash
# Run from the login node:   bash shadow_omics/slurm/20_run_comparators.sh
# Adds MinProb and QRILC to the PYE validation (15 site tasks in parallel, then a combine job).
cd /projects/$USER
if ! bash -c 'export ENV_NAME=shadow; source shadow_omics/slurm/env.sh >/dev/null && python -c "import numpy, pandas, scipy"'; then
  echo "STOP: the shadow environment is not usable (see the messages above)"; exit 1
fi
n=$(ls /scratch/alpine/$USER/shadow_omics/raw/pye_sites/*_report.tsv 2>/dev/null | wc -l)
echo "PYE report files on scratch: $n (45 expected)"
if [ "$n" -lt 40 ]; then echo "STOP: report files missing (scratch purge?) -- run: bash shadow_omics/slurm/11_run_pye_all.sh first, then rerun this"; exit 1; fi
# compare against the final (B = 1000, no cap) results if they exist, else the B = 50, 6000-cap results
if [ -s shadow_omics/results_final/results/pye_validation.csv ]; then
  export CMP_OUT=results_final CMP_CAP=""
else
  export CMP_OUT=. CMP_CAP="--max_precursors 6000"
fi
echo "comparing against: shadow_omics/$CMP_OUT/results/pye_validation.csv"
ARR=$(sbatch --parsable --export=ALL shadow_omics/slurm/20_comparators_site.sh) || { echo "STOP: job not accepted"; exit 1; }
CMB=$(sbatch --parsable --export=ALL --dependency=afterany:$ARR shadow_omics/slurm/20_comparators_combine.sh)
echo "site tasks: job $ARR (15 tasks)   combine: job $CMB (starts when all tasks end)"
echo "result: shadow_omics/$CMP_OUT/results/comparators_summary.txt"
