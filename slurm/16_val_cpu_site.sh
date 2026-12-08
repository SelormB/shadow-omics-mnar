#!/bin/bash
# Final validation, one site per task, B = 1,000, no precursor cap, on CPU nodes:
# the same EM as the GPU version, one bootstrap replicate per core (identical results).
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=val_cpu
#SBATCH --array=0-14
#SBATCH --output=/projects/%u/shadow_omics/logs/val_cpu_%A_%a.out
set -eo pipefail
SITES=(D_Vanq_ex D_ulti_ecl E_Vanq_ex E_ulti_lumos G_nLC_tTOF G_ulti_ex H_ulti_ecl H_ulti_ex
       I_nLC_ex J_nLC_tTOF K_Mclass_zTOF L_nAcqu_tTOF L_nE_tTOF L_ulti_ex L_ulti_ex_FAIMS)
SITE=${SITES[$SLURM_ARRAY_TASK_ID]}
export ENV_NAME=shadow
source /projects/$USER/shadow_omics/slurm/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
cd /projects/$USER/shadow_omics
python py/14_gpu_validation.py --sites $SITE --tag $SITE --B 1000 --max_precursors 0 --backend numpy --outdir results_final
echo "DONE $SITE"
