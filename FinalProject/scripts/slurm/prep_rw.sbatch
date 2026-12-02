#!/bin/bash
#SBATCH -A bhsv-delta-cpu
#SBATCH -p cpu
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -J rw-prep
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# Preprocess the RoundedWedge LF and HF runs into DomainMesh stores (prep_rw.py), one after the other.
set -euo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
for FID in LF HF; do
  apptainer exec --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" /projects/bhsv/PHYSICS_NEMO/physicsnemo_26.08.sif \
    env PYTHONPATH=/projects/bhsv/PHYSICS_NEMO:/projects/bhsv/PHYSICS_NEMO/Preprocessing:$P \
    python -u $P/prep_rw.py $FID /work/nvme/bhsv/sdeep/RoundedWedge_DM/$FID --max-workers 12
done
