#!/bin/bash
# GPU vs CPU benchmark of the shadow-variable EM on the PYE data (files already downloaded).
# Run from the login node:   sbatch shadow_omics/slurm/13_gpu_benchmark.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=00:59:00
#SBATCH --job-name=gpu_bench
#SBATCH --output=/projects/%u/shadow_omics/logs/gpu_bench_%j.out
set -eo pipefail
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
python -c "import matplotlib" 2>/dev/null || python -m pip install --quiet matplotlib
nvidia-smi --query-gpu=name,memory.total --format=csv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # CPU reference = 1 core
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /projects/$USER/shadow_omics
python py/13_gpu_em.py --B 50,200,1000,5000 --b_cpu 20
echo "DONE gpu_bench"
