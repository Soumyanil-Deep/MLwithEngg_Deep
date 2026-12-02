#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# CHT solid temperature, 386,172-parameter DoMINO. RUN and EXPS (extra --exp files after cht_xlf.yaml):
#   sbatch -J cht-xlf     -t 3:00:00 --export=ALL,RUN=cht_xlf_s42 cht_train.sbatch                      # stage 1
#   sbatch -J cht-lf-ft   -t 3:00:00 --export=ALL,RUN=cht_lf_ft_s42,EXPS=cht_lf_ft.yaml cht_train.sbatch     # stage 2
#   sbatch -J cht-lf-only -t 3:00:00 --export=ALL,RUN=cht_lf_only_s42,EXPS=cht_lf_only.yaml cht_train.sbatch # baseline
# Resubmitting continues from the newest checkpoint.
set -uo pipefail
: "${RUN:?set RUN}"
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
LOG=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs
cd "$P"
EXP="--exp cht_xlf.yaml"; for e in ${EXPS:-}; do EXP="$EXP --exp $e"; done
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }
# STATS=<store dir>: write <store>/data_stats.pt from <store>/train first if it is missing (LF subset stores)
if [ -n "${STATS:-}" ] && [ ! -f "$STATS/data_stats.pt" ]; then
    echo "== $(date '+%F %T') stats from $STATS/train"
    run env PYTHONPATH=$REPO:$REPO/Preprocessing:$P python -u -c \
        "from PreprocessingUtils import compute_stats; print(compute_stats('$STATS/train'))" || exit 1
fi
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" &
SMI=$!
source "$REPO/BashScripts/SetRendezvous.sh"
echo "== $(date '+%F %T') $RUN: $EXP"
run env -u SLURM_PROCID python -u fm.py $EXP train domino -d RoundedWedge --here -p Delta -n $RUN
rc=$?
kill $SMI
echo "peak GPU memory $(cut -d, -f2 "$LOG/$SLURM_JOB_NAME-$SLURM_JOB_ID.gpumem" | sort -n | tail -1)"
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
