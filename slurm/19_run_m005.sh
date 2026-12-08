#!/bin/bash
# Run from the login node:   bash shadow_omics/slurm/19_run_m005.sh
cd /projects/$USER
D=/scratch/alpine/$USER/shadow_omics/raw/m005
for t in liver kidney gastroc; do
  [ -s $D/lcproteomics_M005_peptide_proteotypic_unnormalized_$t.csv ] || { echo "STOP: $t peptide file missing in $D"; exit 1; }
done
if [ ! -s $D/uniprot_mouse_go.tsv ]; then
  echo "downloading mouse GO annotations from UniProt (one time) ..."
  curl -s -o $D/uniprot_mouse_go.tsv "https://rest.uniprot.org/uniprotkb/stream?query=organism_id:10090&fields=accession,go_id&format=tsv"
fi
if [ ! -s $D/go-basic.obo ]; then
  echo "downloading the GO ontology (one time) ..."
  curl -sL -o $D/go-basic.obo http://purl.obolibrary.org/obo/go/go-basic.obo
fi
grep -q "^id: GO:0006119" $D/go-basic.obo || { echo "STOP: GO ontology download failed (see the messages above)"; exit 1; }
n=$(wc -l < $D/uniprot_mouse_go.tsv); echo "GO annotation rows: $n"
[ "$n" -gt 10000 ] || { echo "STOP: GO annotation download failed (see the messages above)"; exit 1; }
ARR=$(sbatch --parsable shadow_omics/slurm/19_m005_tissue.sh) || { echo "STOP: job not accepted (see the messages above)"; exit 1; }
CMB=$(sbatch --parsable --dependency=afterany:$ARR shadow_omics/slurm/19_m005_combine.sh)
echo "tissues: job $ARR (liver, kidney, gastroc)   combine: job $CMB"
echo "results: shadow_omics/results_m005/m005_sets.txt"
