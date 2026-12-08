#!/bin/bash
# Paper figures from the saved results (CPU, a few minutes). Output: figures/ and figures/numbers.txt
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --job-name=so_figs
#SBATCH --output=/projects/%u/shadow_omics/logs/so_figs_%j.out
set -eo pipefail
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
cd /projects/$USER/shadow_omics
python py/21_figures.py
tar czf figures.tar.gz figures
echo "DONE figures -> /projects/$USER/shadow_omics/figures.tar.gz"
