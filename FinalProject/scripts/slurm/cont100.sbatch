#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# Continue an N-HF-run model (N=100 default; N=50 too) for 32,800 more steps (32,800 / N epochs; EPOCHS to change) at a FIXED learning rate (lr = lr_min = 1e-5:
# the cosine schedule then stays flat), from its best weights with a fresh optimiser. Same data, normalisation and
# 60 % sampling as the run it continues; validation on every point each epoch shows where it stops improving.
#   sbatch -J rw-c100-ft   --export=ALL,MODE=ft   cont100.sbatch   # rw_hf_mixw_n100 (LF pre-trained) -> rw_hf_mixw_n100_c1e5
#   sbatch -J rw-c100-only --export=ALL,MODE=only cont100.sbatch   # rw_hf_only_n100 (HF only)        -> rw_hf_only_n100_c1e5
#   sbatch -J rw-c50-ft    --export=ALL,MODE=ft,N=50 cont100.sbatch # rw_hf_mixw_n50 -> rw_hf_mixw_n50_c1e5 (656 epochs)
set -uo pipefail
: "${MODE:?set MODE=ft or only}"
LR=${LR:-1.0e-5}
N=${N:-100}
EPOCHS=${EPOCHS:-$((32800 / N))}
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
RUNS=/work/nvme/bhsv/sdeep/Runs/Domino
D=/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n$N
LOG=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs
cd "$P"
case $MODE in
  ft)   SRC=rw_hf_mixw_n$N; EXP="--exp rw_lf.yaml --exp rw_lf_wide.yaml --exp rw_hf_mixw.yaml"; EXTRA=() ;;
  only) SRC=rw_hf_only_n$N; EXP="--exp rw_lf.yaml --exp rw_lf_wide.yaml --exp rw_hf_only.yaml"; EXTRA=("++paths.data_stats_path=$D/data_stats.pt") ;;
  *) echo "MODE must be ft or only"; exit 1 ;;
esac
# Chained 1 h pieces (gpuA100x4-interactive, -d afterany:<previous>): each resumes from the newest checkpoint
# (saved every epoch); a piece that finds the finished test pass exits at once.
[ -f "$RUNS/${SRC}_c1e5/inference/metrics.csv" ] && { echo "${SRC}_c1e5 already finished"; exit 0; }
ls $RUNS/$SRC/best/*.mdlus >/dev/null || { echo "no best weights in $RUNS/$SRC"; exit 1; }
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" &
SMI=$!
source "$REPO/BashScripts/SetRendezvous.sh"
echo "== $(date '+%F %T') continue $SRC at fixed lr $LR, $EPOCHS epochs -> ${SRC}_c1e5"
run env -u SLURM_PROCID python -u fm.py $EXP train domino -d RoundedWedge --here -p Delta -n ${SRC}_c1e5 \
    "++platform.datasets.rw_hf=$D" "${EXTRA[@]}" "++training.epochs=$EPOCHS" "++training.lr=$LR" "++training.lr_min=$LR" \
    "++sdeep.init_weights=$RUNS/$SRC/best"
rc=$?
kill $SMI
echo "peak GPU memory $(cut -d, -f2 "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" | sort -n | tail -1)"
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
