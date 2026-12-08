#!/bin/bash
# Fair CPU baseline: the GPU benchmark's cells at B = 1,000 on one full 64-core CPU node.
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=cpu_base
#SBATCH --output=/projects/%u/shadow_omics/logs/cpu_base_%j.out
set -eo pipefail
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
cd /projects/$USER/shadow_omics
python py/15_cpu_baseline.py --B 1000
echo "DONE cpu_base"
