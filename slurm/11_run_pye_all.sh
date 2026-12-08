#!/bin/bash
# Run from the login node:   bash shadow_omics/slurm/11_run_pye_all.sh
# Submits 15 site tasks in parallel, then a combine job that starts when they finish.
cd /projects/$USER
# preflight: make sure the environment is found before submitting anything
bash -c 'source shadow_omics/slurm/env.sh >/dev/null && (python -c "import matplotlib" 2>/dev/null || python -m pip install --quiet matplotlib)'
if ! bash -c 'source shadow_omics/slurm/env.sh >/dev/null && python -c "import numpy, pandas, scipy, matplotlib"'; then
  echo "STOP: python environment not usable (see the messages above)"; exit 1
fi
rm -f shadow_omics/results/pye_validation*
rm -f shadow_omics/results/pye_validation_*.csv
GET=$(sbatch --parsable shadow_omics/slurm/11_pye_download.sh)
ARR=$(sbatch --parsable --dependency=afterany:$GET shadow_omics/slurm/11_pye_site_task.sh)
CMB=$(sbatch --parsable --dependency=afterany:$ARR shadow_omics/slurm/11_pye_combine.sh)
echo "download: job $GET   site tasks: job $ARR (15 tasks)   combine: job $CMB (starts automatically when all tasks end)"
echo "check with:  squeue -u \$USER"
echo "final results: shadow_omics/results/pye_validation.txt and .png"
