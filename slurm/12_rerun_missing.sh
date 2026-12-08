#!/bin/bash
# Run from the login node:   bash shadow_omics/slurm/12_rerun_missing.sh
# Reruns only the sites with no results, then rebuilds the summary (all 15 sites).
cd /projects/$USER
SITES=(D_Vanq_ex D_ulti_ecl E_Vanq_ex E_ulti_lumos G_nLC_tTOF G_ulti_ex H_ulti_ecl H_ulti_ex
       I_nLC_ex J_nLC_tTOF K_Mclass_zTOF L_nAcqu_tTOF L_nE_tTOF L_ulti_ex L_ulti_ex_FAIMS)
IDX=""
for i in "${!SITES[@]}"; do
  f=shadow_omics/results/pye_validation_${SITES[$i]}.csv
  if [ ! -s "$f" ] || [ $(wc -l < "$f") -le 1 ]; then IDX="$IDX${IDX:+,}$i"; echo "rerun: ${SITES[$i]}"; fi
done
if [ -n "$IDX" ]; then
  ARR=$(sbatch --parsable --array=$IDX shadow_omics/slurm/11_pye_site_task.sh)
  CMB=$(sbatch --parsable --dependency=afterany:$ARR shadow_omics/slurm/11_pye_combine.sh)
  echo "site tasks: job $ARR   combine: job $CMB"
else
  CMB=$(sbatch --parsable shadow_omics/slurm/11_pye_combine.sh)
  echo "all sites present; combine: job $CMB"
fi
echo "when squeue -u \$USER is empty:  cat shadow_omics/results/pye_validation.txt"
