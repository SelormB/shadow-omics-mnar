#!/bin/bash
# Step 1: download all report files, ONE connection at a time (jPOST refuses parallel connections).
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --job-name=pye_get
#SBATCH --output=/projects/%u/shadow_omics/logs/pye_get_%j.out
set -eo pipefail
source /projects/$USER/shadow_omics/slurm/env.sh
cd /projects/$USER/shadow_omics
python py/09_pye_pipeline.py --sites all --download_only
echo "DONE download"
