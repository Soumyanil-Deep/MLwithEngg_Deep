#!/bin/bash -l
#SBATCH -A rp_osahni_hypersonic
#SBATCH -p alpha
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# CHT solid-temperature DoMINO (386,172 parameters), stage 2 on 50 LF runs. Submit from this folder:
#   sbatch -J cht-lf-ft   --export=ALL,MODE=ft   train_cht.sbatch   # fine-tune the XLF model (data/cht_xlf_s42_best)
#   sbatch -J cht-lf-only --export=ALL,MODE=only train_cht.sbatch   # same network from random weights, LF only
# Optional: SIF=<path to physicsnemo_26.08.sif>, SHOW=1 (print the resolved config and stop).
# Resubmitting the same MODE continues from the newest checkpoint in runs/<run>/ (saved every epoch).
set -uo pipefail
: "${MODE:?set MODE=ft or only}"
PKG=$(cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" && pwd)
SIF=${SIF:-/mnt/lustre/rpi/ewhitehead/FluentModeling/physicsnemo_26.08.sif}
D=$PKG/data
cd "$PKG/plugins"
[ -f "$SIF" ] || { echo "container not found: $SIF (set SIF=...)"; exit 1; }
module load apptainer 2>/dev/null || true
run() { apptainer exec --nv --bind "$PKG,$(dirname "$SIF")" "$SIF" env PYTHONDONTWRITEBYTECODE=1 FM_REPO=$PKG/repo "$@"; }

COMMON=("++platform.datasets.cht_lf=$D/LF_n50" "++platform.datasets.cht_xlf=$D/LF_n50" "++platform.runs.domino=$PKG/runs"
        "++sdeep.fps_bank=$D/LF_fps_bank")
case $MODE in
  ft)   RUN=cht_lf_ft_n50_s42;   EXP="--exp cht_xlf.yaml --exp cht_lf_ft.yaml --exp cht_lf_n50.yaml"
        EXTRA=("++paths.data_stats_path=$D/XLF_data_stats.pt" "++sdeep.init_weights=$D/cht_xlf_s42_best") ;;
  only) RUN=cht_lf_only_n50_s42; EXP="--exp cht_xlf.yaml --exp cht_lf_only.yaml --exp cht_lf_n50.yaml"
        EXTRA=("++paths.data_stats_path=$D/LF_n50/data_stats.pt") ;;
  *) echo "MODE must be ft or only"; exit 1 ;;
esac

if [ -n "${SHOW:-}" ]; then
    run python -u fm.py $EXP show domino -d RoundedWedge --here -p EmpireAI -n $RUN "${COMMON[@]}" "${EXTRA[@]}"
    exit $?
fi

# LF-only normalisation: statistics of the 50 LF training runs (written once)
if [ "$MODE" = only ] && [ ! -f "$D/LF_n50/data_stats.pt" ]; then
    echo "== $(date '+%F %T') stats from $D/LF_n50/train"
    run env PYTHONPATH=$PKG/repo:$PKG/repo/Preprocessing:$PKG/plugins python -u -c \
        "from PreprocessingUtils import compute_stats; print(compute_stats('$D/LF_n50/train'))" || exit 1
fi

source "$PKG/repo/BashScripts/SetRendezvous.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== $(date '+%F %T') $RUN ($MODE): 50 train / 10 val / 194 test LF runs, 712 epochs = 35,600 steps"
run env -u SLURM_PROCID python -u fm.py $EXP train domino -d RoundedWedge --here -p EmpireAI -n $RUN "${COMMON[@]}" "${EXTRA[@]}"
rc=$?
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
