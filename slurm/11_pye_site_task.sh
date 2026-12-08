#!/bin/bash
# One array task = one site/setup (all three dilutions). Called by 11_run_pye_all.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --job-name=pye_site
#SBATCH --array=0-14
#SBATCH --output=/projects/%u/shadow_omics/logs/pye_site_%A_%a.out
SITES=(D_Vanq_ex D_ulti_ecl E_Vanq_ex E_ulti_lumos G_nLC_tTOF G_ulti_ex H_ulti_ecl H_ulti_ex
       I_nLC_ex J_nLC_tTOF K_Mclass_zTOF L_nAcqu_tTOF L_nE_tTOF L_ulti_ex L_ulti_ex_FAIMS)
SITE=${SITES[$SLURM_ARRAY_TASK_ID]}
set -eo pipefail
source /projects/$USER/shadow_omics/slurm/env.sh
cd /projects/$USER/shadow_omics
python py/09_pye_pipeline.py --sites $SITE --tag $SITE --boot 50 --no_download
echo "DONE $SITE"
