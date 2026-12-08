#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=pye_combine
#SBATCH --output=/projects/%u/shadow_omics/logs/pye_combine_%j.out
set -eo pipefail
source /projects/$USER/shadow_omics/slurm/env.sh
cd /projects/$USER/shadow_omics
python py/09_pye_pipeline.py --combine
echo "DONE combine"
