#!/bin/bash
#SBATCH -A bhsv-delta-cpu
#SBATCH -p cpu
#SBATCH -J wd-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# WedgeDuct LF and HF stores (prep_wd.py, wd_multifidelity.py): seed-42 split shared by both, into WedgeDuct_DM.
set -euo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
for F in ${FIDS:-LF HF}; do
  apptainer exec --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$REPO/physicsnemo_26.08.sif" \
    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO:$REPO/Preprocessing:$P \
    python -u $P/prep_wd.py $F /work/nvme/bhsv/sdeep/WedgeDuct_DM/$F --max-workers 14
done
