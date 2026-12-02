#!/usr/bin/env bash
# DoMINO launcher for this checkout. Run from the login node; it submits the
# GPU work itself. Paths are derived from where this script lives, so it works
# from any clone (the upstream scripts hardcode /projects/bhsv/PHYSICS_NEMO).
#
# Usage:
#   BashScripts/domino.sh inspect ZARR_PATH        Print a zarr sample's arrays + attrs (login node, CPU, ~20 s)
#   BashScripts/domino.sh smoke [overrides...]     1 epoch, 1 A40 (interactive partition), streams output
#   BashScripts/domino.sh train [overrides...]     sbatch a full training run via TrainJob.sh
#   BashScripts/domino.sh shell                    Interactive GPU shell inside the container (1 A40, 1 h max)
#
# [overrides] are Hydra overrides passed straight to TrainDomino.py, e.g.
#   BashScripts/domino.sh train training.epochs=50 model.model_type=combined
#   BashScripts/domino.sh train run.test_only=true          # evaluate latest checkpoint only
#
# Environment knobs (defaults in brackets):
#   CONFIG     Hydra config name in conf/              [config_domino_solid]
#   SMOKE_DATA Folder with train/ val/ test/ for `smoke` [the config's own data]
#              (wedge subset: /work/nvme/bhsv/sdeep/domino_wedge_smoke)
#   GPUS       GPUs for `train` (1-4, one node)        [1]
#   TIME       Wall time for `train`                   [04:00:00]
#   PARTITION  Partition for `train`                   [gpuA40x4]
#   JOB_NAME   Slurm job name for `train`              [domino-$CONFIG]
#   ACCOUNT    Slurm account                           [bhsv-delta-gpu]
#
# Batch logs land in BashScripts/slurm/<job>-<id>/ (rank-N.out, GPU stats).

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Read by TrainJob.sh, so batch jobs bind and run this checkout.
export BIND_PATH="$PROJECT_DIR"
export NVME_PATH="${NVME_PATH:-/work/nvme/bhsv}"
# Emmet's shared image.
export SIF_PATH="${SIF_PATH:-/projects/bhsv/PHYSICS_NEMO/physicsnemo_26.08.sif}"

CONFIG="${CONFIG:-config_domino_solid}"
ACCOUNT="${ACCOUNT:-bhsv-delta-gpu}"
GPUS="${GPUS:-1}"
TIME="${TIME:-04:00:00}"
PARTITION="${PARTITION:-gpuA40x4}"
JOB_NAME="${JOB_NAME:-domino-$CONFIG}"

SMOKE_DATA="${SMOKE_DATA:-}"
SMOKE_CKPT="$PROJECT_DIR/Checkpoints/Domino/smoke"

# srun from the login node sets SLURM_LAUNCH_NODE_IPADDR to the login node, which
# DistributedManager uses as its rendezvous address and then hangs 10 min trying
# to reach. Single-GPU interactive runs drop SLURM_PROCID so it runs as a plain
# single process instead. Batch jobs (sbatch -> TrainJob.sh) are unaffected.
SINGLE_PROC=(env -u SLURM_PROCID)

usage() { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"; }

[[ -f "$SIF_PATH" ]] || { echo "Container image not found: $SIF_PATH" >&2; exit 1; }

cmd="${1:-}"
[[ $# -gt 0 ]] && shift

case "$cmd" in
    inspect)
        [[ $# -eq 1 ]] || { echo "Usage: $0 inspect ZARR_PATH" >&2; exit 1; }
        apptainer exec --bind "$PROJECT_DIR,$NVME_PATH" "$SIF_PATH" python -c '
import sys, zarr
g = zarr.open_group(sys.argv[1], mode="r")
for k, v in g.attrs.items():
    print(f"attr  {k}: {v}")
for k, a in g.arrays():
    print(f"array {k:22s} {str(a.shape):18s} {a.dtype}")
' "$1"
        ;;

    smoke)
        # Fresh checkpoint dir each time, otherwise the run resumes past epoch 1 and does nothing.
        rm -rf "$SMOKE_CKPT"
        data_overrides=()
        if [[ -n "$SMOKE_DATA" ]]; then
            data_overrides=(
                paths.train_data_dir="$SMOKE_DATA/train"
                paths.val_data_dir="$SMOKE_DATA/val"
                paths.test_data_dir="$SMOKE_DATA/test"
                paths.data_stats_path="$SMOKE_DATA/train_data_stats.pt"
            )
        fi
        cd "$PROJECT_DIR"
        srun -A "$ACCOUNT" -p gpuA40x4-interactive --nodes=1 --ntasks=1 \
            --gres=gpu:1 --cpus-per-task=8 --mem=64G -t 00:30:00 -J domino-smoke \
            apptainer exec --nv --bind "$PROJECT_DIR,$NVME_PATH" "$SIF_PATH" \
            "${SINGLE_PROC[@]}" python -u TrainDomino.py --config-name="$CONFIG" \
                "${data_overrides[@]}" \
                paths.ckpt_dir="$SMOKE_CKPT" \
                paths.log_dir="$SMOKE_CKPT/tb" \
                training.epochs=1 run.log_every=20 \
                "$@"
        ;;

    train)
        mem=$(( GPUS > 1 ? GPUS * 32 : 64 ))
        cd "$PROJECT_DIR/BashScripts"
        sbatch -A "$ACCOUNT" -p "$PARTITION" -t "$TIME" -J "$JOB_NAME" \
            --gres="gpu:$GPUS" --ntasks-per-node="$GPUS" --mem="${mem}G" \
            TrainJob.sh "$PROJECT_DIR/TrainDomino.py" --config-name="$CONFIG" "$@"
        echo "Logs: $PROJECT_DIR/BashScripts/slurm/$JOB_NAME-<jobid>/   (squeue -u $USER)"
        ;;

    shell)
        cd "$PROJECT_DIR"
        srun -A "$ACCOUNT" -p gpuA40x4-interactive --nodes=1 --ntasks=1 \
            --gres=gpu:1 --cpus-per-task=8 --mem=64G -t 01:00:00 --pty \
            apptainer exec --nv --bind "$PROJECT_DIR,$NVME_PATH" "$SIF_PATH" "${SINGLE_PROC[@]}" bash
        ;;

    -h|--help|"") usage ;;
    *) echo "Unknown command: $cmd" >&2; usage >&2; exit 1 ;;
esac
