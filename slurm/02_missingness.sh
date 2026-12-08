#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=motrpac_miss
#SBATCH --output=/projects/%u/shadow_omics/logs/missingness_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda activate shadow
export PROJ=/projects/$USER/shadow_omics
cd $PROJ
Rscript R/02_motrpac_missingness.R
