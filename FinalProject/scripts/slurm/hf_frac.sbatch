#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# HF data-size study: fine-tune rw_lf_full_s42/best on N HF runs (every point, 1.31M parameters, as rw_hf_full_s42).
#   sbatch -J rw-hf-n20 -t 3:30:00 --export=ALL,N=20,EPOCHS=1640 --dependency=afterok:<LF job> hf_frac.sbatch
# Stores: RoundedWedge_DM_v4/HF_n$N (make_hf_frac.py). EPOCHS = 32,800 / N: every model gets the same number of
# optimiser steps as the 328-run x 100-epoch HF run, so smaller sets are not simply trained less.
set -uo pipefail
: "${N:?set N}" "${EPOCHS:?set EPOCHS}"
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
D=/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n$N
LOG=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs
cd "$P"
[ -f "$D/split.json" ] || { echo "missing $D/split.json (run make_hf_frac.py)"; exit 1; }
ls /work/nvme/bhsv/sdeep/Runs/Domino/rw_lf_full_s42/best/*.mdlus >/dev/null 2>&1 || { echo "no LF best weights"; exit 1; }
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" &
SMI=$!
source "$REPO/BashScripts/SetRendezvous.sh"
echo "== $(date '+%F %T') HF n=$N: $(ls $D/train | wc -l) train / $(ls $D/val | wc -l) val / $(ls $D/test | wc -l) test, $EPOCHS epochs"
run env -u SLURM_PROCID python -u fm.py --exp rw_lf.yaml --exp rw_lf_full.yaml --exp rw_hf_full.yaml \
    train domino -d RoundedWedge --here -p Delta -n rw_hf_full_n$N \
    "++platform.datasets.rw_hf=$D" "++training.epochs=$EPOCHS"
rc=$?
kill $SMI
echo "peak GPU memory $(cut -d, -f2 "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" | sort -n | tail -1)"
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
