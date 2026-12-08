#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=shadow_toy2
#SBATCH --output=/projects/%u/shadow_omics/logs/toy2_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda activate shadow
cd /projects/$USER/shadow_omics
for P in 500 2000 6000; do
  echo "######## sites per sample = $P ########"
  python py/04_toy_samples_sites.py --reps 100 --P $P --out results/toy2_results_P${P}.csv
done
echo "DONE toy2"
