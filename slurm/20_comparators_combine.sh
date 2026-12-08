#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=cmp_combine
#SBATCH --output=/projects/%u/shadow_omics/logs/cmp_combine_%j.out
set -eo pipefail
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
cd /projects/$USER/shadow_omics
python py/20_comparators.py --combine --outdir ${CMP_OUT:-results_final}
echo "DONE combine"
