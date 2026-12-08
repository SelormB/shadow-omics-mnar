#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=val_comb
#SBATCH --output=/projects/%u/shadow_omics/logs/val_comb_%j.out
set -eo pipefail
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
python -c "import matplotlib" 2>/dev/null || python -m pip install --quiet matplotlib
cd /projects/$USER/shadow_omics
JAX_PLATFORMS=cpu python py/14_gpu_validation.py --combine --outdir results_final
echo "DONE combine"
