#!/bin/bash
# One job: download + build + estimate + compare with known truth.
# usage:  sbatch shadow_omics/slurm/10_pye_pipeline.sh            (3 sites)
#         sbatch shadow_omics/slurm/10_pye_pipeline.sh all        (all 15)
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=pye_pipe
#SBATCH --output=/projects/%u/shadow_omics/logs/pye_pipe_%j.out
set -eo pipefail
source /projects/$USER/shadow_omics/slurm/env.sh
cd /projects/$USER/shadow_omics
SITES=${1:-D_Vanq_ex,E_ulti_lumos,H_ulti_ex}
python py/09_pye_pipeline.py --sites $SITES
echo "DONE pye_pipe"
