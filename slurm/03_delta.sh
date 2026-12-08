#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --job-name=shadow_delta
#SBATCH --output=/projects/%u/shadow_omics/logs/delta_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda activate shadow
cd /projects/$USER/shadow_omics
python py/03_toy_delta_sensitivity.py --boot 100 --out results/delta_sensitivity.csv
echo "DONE delta"
