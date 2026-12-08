#!/bin/bash
# usage: sbatch shadow_omics/slurm/09_pye_site.sh D Vanq_ex
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=pye_site
#SBATCH --output=/projects/%u/shadow_omics/logs/pye_site_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda activate wildfire
cd /projects/$USER/shadow_omics
python py/08_get_pye_site.py --list
python py/08_get_pye_site.py --site ${1:-D} --setup ${2:-Vanq_ex}
echo "DONE pye_site"
