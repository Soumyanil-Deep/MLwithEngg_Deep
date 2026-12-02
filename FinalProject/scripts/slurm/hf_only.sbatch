#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH -J rw-hf-only
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -t 4:30:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# HF-only baseline (rw_hf_only.yaml): 1.31M-parameter N5 network, random start, 328 HF runs, 200 epochs, 60 % sampling.
# Run: Runs/Domino/rw_hf_only_s42. Resubmitting continues from the newest checkpoint.
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
LOG=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs
cd "$P"
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" &
SMI=$!
source "$REPO/BashScripts/SetRendezvous.sh"
echo "== $(date '+%F %T') HF-only training"
run env -u SLURM_PROCID python -u fm.py --exp rw_lf.yaml --exp rw_lf_wide.yaml --exp rw_hf_only.yaml \
    train domino -d RoundedWedge --here -p Delta -n rw_hf_only_s42
rc=$?
kill $SMI
echo "peak GPU memory $(cut -d, -f2 "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" | sort -n | tail -1)"
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
