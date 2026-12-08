#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=m005_comb
#SBATCH --output=/projects/%u/shadow_omics/logs/m005_comb_%j.out
set -eo pipefail
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
cd /projects/$USER/shadow_omics
JAX_PLATFORMS=cpu python py/19_m005_sets.py --combine
