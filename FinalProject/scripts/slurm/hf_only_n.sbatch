#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# HF-only data-size study: rw_hf_only.yaml (1.31M network, random start, 60 % sampling, lr 1e-4 -> 1e-6) on the
# nested HF_n$N stores (make_hf_frac.py), run rw_hf_only_n$N.
#   sbatch -J rw-hfo-n50 -t 4:30:00 --export=ALL,N=50,EPOCHS=1312 hf_only_n.sbatch
# EPOCHS = 65,600 / N: the same number of optimiser steps as rw_hf_only_s42 (328 runs x 200 epochs).
# Normalisation statistics come from the N training runs only (HF_n$N/data_stats.pt, written here if missing).
set -uo pipefail
: "${N:?set N}" "${EPOCHS:?set EPOCHS}"
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
D=/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n$N
LOG=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs
cd "$P"
[ -f "$D/split.json" ] || { echo "missing $D/split.json (run make_hf_frac.py)"; exit 1; }
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }
if [ ! -f "$D/data_stats.pt" ]; then
    echo "== $(date '+%F %T') stats from $D/train"
    run env PYTHONPATH=$REPO:$REPO/Preprocessing:$P python -u -c \
        "from PreprocessingUtils import compute_stats; print(compute_stats('$D/train'))" || exit 1
fi
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" &
SMI=$!
source "$REPO/BashScripts/SetRendezvous.sh"
echo "== $(date '+%F %T') HF-only n=$N: $(ls $D/train | wc -l) train / $(ls $D/val | wc -l) val / $(ls $D/test | wc -l) test, $EPOCHS epochs"
run env -u SLURM_PROCID python -u fm.py --exp rw_lf.yaml --exp rw_lf_wide.yaml --exp rw_hf_only.yaml \
    train domino -d RoundedWedge --here -p Delta -n rw_hf_only_n$N \
    "++platform.datasets.rw_hf=$D" "++paths.data_stats_path=$D/data_stats.pt" "++training.epochs=$EPOCHS"
rc=$?
kill $SMI
echo "peak GPU memory $(cut -d, -f2 "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" | sort -n | tail -1)"
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
