#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=pye_get
#SBATCH --output=/projects/%u/shadow_omics/logs/pye_get_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda activate wildfire
pip install --quiet openpyxl
cd /projects/$USER/shadow_omics
python py/05_list_datasets.py --download summary
python py/06_inspect_pye.py
mkdir -p data/pye && cp /scratch/alpine/$USER/shadow_omics/raw/pye/*summary*.xlsx data/pye/
echo "DONE pye_get"
