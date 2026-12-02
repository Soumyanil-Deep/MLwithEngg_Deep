#!/bin/bash
#SBATCH -A bhsv-delta-cpu
#SBATCH -p cpu
#SBATCH -J rw-prep-v4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# LF stores again with the repo at c16a744 (they now hold cell_volume for volume-weighted sampling), same
# seed-42 split, into RoundedWedge_DM_v4/LF. The old stores (RoundedWedge_DM) stay as they are.
set -euo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
apptainer exec --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$REPO/physicsnemo_26.08.sif" \
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO:$REPO/Preprocessing:$P \
  python -u $P/prep_rw.py LF /work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/LF --max-workers 12
