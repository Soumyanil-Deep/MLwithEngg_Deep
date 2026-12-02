#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH -J rw-full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -t 11:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# N5, every point, 1.31M-parameter DoMINO: LF 200 epochs (rw_lf_full_s42), then HF 100 epochs from its best weights
# (rw_hf_full_s42). Stores already prepared (RoundedWedge_DM_v4); no FPS bank needed.
# STAGES=lf (sbatch --export=ALL,STAGES=lf) stops after the LF stage; default runs both.
# Resubmitting resumes: a finished LF stage (best/ + inference/metrics.csv) is skipped, HF resumes from its checkpoint.
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
RUNS=/work/nvme/bhsv/sdeep/Runs/Domino
LOG=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs
cd "$P"
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }
for f in /work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/{LF,HF}/split.json; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done

nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" &
SMI=$!
source "$REPO/BashScripts/SetRendezvous.sh"

if [ -f "$RUNS/rw_lf_full_s42/inference/metrics.csv" ] && ls "$RUNS/rw_lf_full_s42/best/"*.mdlus >/dev/null 2>&1; then
  echo "== LF stage already finished, skipping"
else
  echo "== $(date '+%F %T') LF training (every point, 200 epochs)"
  run env -u SLURM_PROCID python -u fm.py --exp rw_lf.yaml --exp rw_lf_full.yaml \
      train domino -d RoundedWedge --here -p Delta -n rw_lf_full_s42
  rc=$?; echo "== $(date '+%F %T') LF exit $rc"
  [ $rc -eq 0 ] || { kill $SMI; exit $rc; }
fi
ls "$RUNS/rw_lf_full_s42/best/"*.mdlus >/dev/null 2>&1 || { echo "no LF best weights"; kill $SMI; exit 1; }
if [ "${STAGES:-lf,hf}" = "lf" ]; then
  kill $SMI
  echo "peak GPU memory $(cut -d, -f2 "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" | sort -n | tail -1)"
  echo "== $(date '+%F %T') LF only: done, exit 0"; exit 0
fi

echo "== $(date '+%F %T') HF training from rw_lf_full_s42/best (every point, 100 epochs)"
run env -u SLURM_PROCID python -u fm.py --exp rw_lf.yaml --exp rw_lf_full.yaml --exp rw_hf_full.yaml \
    train domino -d RoundedWedge --here -p Delta -n rw_hf_full_s42
rc=$?
kill $SMI
echo "peak GPU memory $(cut -d, -f2 "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" | sort -n | tail -1)"
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
