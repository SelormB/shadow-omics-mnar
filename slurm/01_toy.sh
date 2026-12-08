#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --job-name=shadow_toy
#SBATCH --output=/projects/%u/shadow_omics/logs/toy_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda activate shadow
cd /projects/$USER/shadow_omics
python py/01_toy_npmle_em.py --reps 200 --out results/toy_results.csv
echo "DONE toy"
