#!/bin/bash -l
#SBATCH -A rp_osahni_hypersonic
#SBATCH -p alpha
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Rounded wedge, HF only (no LF pre-training) on N = 5 or 10 HF runs: the 1,309,460-parameter N5 network from random
# weights, 60 % point sampling, lr 1e-4 -> 1e-6, 65,600 optimiser steps. Same as Delta's hf_only_n.sbatch. Submit from this folder:
#   sbatch -J rw-hfo-n5  --export=ALL,N=5  train_hfonly.sbatch    # 13,120 epochs
#   sbatch -J rw-hfo-n10 --export=ALL,N=10 train_hfonly.sbatch    #  6,560 epochs
# Optional: SIF=<path to physicsnemo_26.08.sif>, EPOCHS=<n> (default 65600 / N), SHOW=1 (print the resolved config and stop).
# Resubmitting the same N continues from the newest checkpoint in runs/rw_hf_only_n$N/ (saved every epoch).
set -uo pipefail
: "${N:?set N=5 or 10}"
EPOCHS=${EPOCHS:-$((65600 / N))}
PKG=$(cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" && pwd)
SIF=${SIF:-/mnt/lustre/rpi/ewhitehead/FluentModeling/physicsnemo_26.08.sif}
D=$PKG/data/HF_n$N
cd "$PKG/plugins"
[ -d "$D" ] || { echo "no split $D"; exit 1; }
[ -f "$SIF" ] || { echo "container not found: $SIF (set SIF=...)"; exit 1; }
module load apptainer 2>/dev/null || true
run() { apptainer exec --nv --bind "$PKG,$(dirname "$SIF")" "$SIF" env PYTHONDONTWRITEBYTECODE=1 FM_REPO=$PKG/repo "$@"; }
RUN=rw_hf_only_n$N
ARGS=("++platform.datasets.rw_hf=$D" "++platform.datasets.rw_lf=$D" "++platform.runs.domino=$PKG/runs"
      "++paths.data_stats_path=$D/data_stats.pt" "++sdeep.fps_bank=$PKG/data/HF_fps_bank" "++training.epochs=$EPOCHS")
EXP="--exp rw_lf.yaml --exp rw_lf_wide.yaml --exp rw_hf_only.yaml"

if [ -n "${SHOW:-}" ]; then
    run python -u fm.py $EXP show domino -d RoundedWedge --here -p EmpireAI -n $RUN "${ARGS[@]}"
    exit $?
fi

# HF normalisation from the N training runs only (written once)
if [ ! -f "$D/data_stats.pt" ]; then
    echo "== $(date '+%F %T') stats from $D/train"
    run env PYTHONPATH=$PKG/repo:$PKG/repo/Preprocessing:$PKG/plugins python -u -c \
        "from PreprocessingUtils import compute_stats; print(compute_stats('$D/train'))" || exit 1
fi

source "$PKG/repo/BashScripts/SetRendezvous.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== $(date '+%F %T') $RUN: $(ls $D/train | wc -l) train / $(ls $D/val | wc -l) val / $(ls $D/test | wc -l) test HF runs, $EPOCHS epochs"
run env -u SLURM_PROCID python -u fm.py $EXP train domino -d RoundedWedge --here -p EmpireAI -n $RUN "${ARGS[@]}"
rc=$?
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
