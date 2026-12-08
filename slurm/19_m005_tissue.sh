#!/bin/bash
# Real application: one tissue per task (liver, kidney, gastroc), 5 randomized interventions x 9 protein sets.
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --job-name=m005
#SBATCH --array=0-2
#SBATCH --output=/projects/%u/shadow_omics/logs/m005_%A_%a.out
set -eo pipefail
T=(liver kidney gastroc); TISSUE=${T[$SLURM_ARRAY_TASK_ID]}
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
cd /projects/$USER/shadow_omics
python py/19_m005_sets.py --tissue $TISSUE --B 500
echo "DONE $TISSUE"
