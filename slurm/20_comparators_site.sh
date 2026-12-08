#!/bin/bash
# Comparators (MinProb, QRILC) for one site per task, same units as the final validation. Called by 20_run_comparators.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --job-name=cmp_site
#SBATCH --array=0-14
#SBATCH --output=/projects/%u/shadow_omics/logs/cmp_site_%A_%a.out
SITES=(D_Vanq_ex D_ulti_ecl E_Vanq_ex E_ulti_lumos G_nLC_tTOF G_ulti_ex H_ulti_ecl H_ulti_ex
       I_nLC_ex J_nLC_tTOF K_Mclass_zTOF L_nAcqu_tTOF L_nE_tTOF L_ulti_ex L_ulti_ex_FAIMS)
SITE=${SITES[$SLURM_ARRAY_TASK_ID]}
set -eo pipefail
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
cd /projects/$USER/shadow_omics
python py/20_comparators.py --sites $SITE --tag $SITE --B 200 --outdir ${CMP_OUT:-results_final} ${CMP_CAP:-}
echo "DONE $SITE"
