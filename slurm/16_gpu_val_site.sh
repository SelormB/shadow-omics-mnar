#!/bin/bash
# Final validation, one site per task, bootstrap on the GPU (B = 1,000, no precursor cap).
# Runs one task at a time (%1): the gpu-testing QoS allows a single job. Called by 16_run_final.sh
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=36G
#SBATCH --time=00:59:00
#SBATCH --job-name=val_gpu
#SBATCH --array=0-14%1
#SBATCH --output=/projects/%u/shadow_omics/logs/val_gpu_%A_%a.out
set -eo pipefail
SITES=(D_Vanq_ex D_ulti_ecl E_Vanq_ex E_ulti_lumos G_nLC_tTOF G_ulti_ex H_ulti_ecl H_ulti_ex
       I_nLC_ex J_nLC_tTOF K_Mclass_zTOF L_nAcqu_tTOF L_nE_tTOF L_ulti_ex L_ulti_ex_FAIMS)
SITE=${SITES[$SLURM_ARRAY_TASK_ID]}
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /projects/$USER/shadow_omics
python py/14_gpu_validation.py --sites $SITE --tag $SITE --B 1000 --max_precursors 0 --outdir results_final
echo "DONE $SITE"
