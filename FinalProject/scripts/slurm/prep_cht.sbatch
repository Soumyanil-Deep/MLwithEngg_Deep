#!/bin/bash
#SBATCH -A bhsv-delta-cpu
#SBATCH -p cpu
#SBATCH -J cht-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# CHT solid stores (prep_cht.py, cht_multifidelity.py): XLF and LF, LF-first split, into CHT_DM.
set -euo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
for F in ${FIDS:-XLF LF}; do
  apptainer exec --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$REPO/physicsnemo_26.08.sif" \
    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO:$REPO/Preprocessing:$P \
    python -u $P/prep_cht.py $F /work/nvme/bhsv/sdeep/CHT_DM/$F --max-workers 14
done
