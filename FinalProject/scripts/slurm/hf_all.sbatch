#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA40x4
#SBATCH -J rw-hf-all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -t 10:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# N5 stage 2 in one job (replaces hf_prep_bank.sbatch + hf_mix.sbatch):
#   1. HF stores with cell_volume (repo 5ebc1ba) -> RoundedWedge_DM_v4/HF, same seed-42 HF split (checked)
#   2. HF FPS bank: 100 subsets of 26,855 points per run (one per epoch); timed first on 2 runs
#   3. sampler check: each read = FPS subset + 26,855 weighted extra points
#   4. fine-tune rw_lf_mix_s42/best on HF (rw_hf_mix.yaml): 100 epochs, then test + inference on every point.
#      Run: Runs/Domino/rw_hf_mix_s42. GPU memory logged every 10 s to logs/rw-hf-all-<job>.gpumem.
# Every step skips work already done, so resubmitting continues (training from its newest checkpoint).
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
D=/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF
LOGS=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs
cd "$P"
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }
[ -d /work/nvme/bhsv/sdeep/Runs/Domino/rw_lf_mix_s42/best ] || { echo "no rw_lf_mix_s42/best"; exit 1; }

echo "== $(date '+%F %T') HF stores"
if [ ! -f "$D/split.json" ]; then
  [ -e "$D" ] && { echo "$D exists without split.json (interrupted prep?): remove it and resubmit"; exit 1; }
  run env PYTHONPATH="$REPO:$REPO/Preprocessing:$P" python -u prep_rw.py HF "$D" --max-workers 12 || exit 1
fi
python3 -c "
import json, sys
a = json.load(open('$D/split.json')); b = json.load(open('/work/nvme/bhsv/sdeep/RoundedWedge_DM/HF/split.json'))
print('HF split', {k: len(v) for k, v in a.items()}, 'same as the earlier HF stores:', a == b); sys.exit(a != b)" || exit 1

echo "== $(date '+%F %T') HF FPS bank"
[ -f "${D}_fps_bank/bank.json" ] || run python -u fps_bank.py "$D" --probe 2 -k 100 || exit 1
run python -u fps_bank.py "$D" "${D}_fps_bank" -k 100 || exit 1

echo "== $(date '+%F %T') sampler check"
run python -u checks/mix_check.py "$D" "${D}_fps_bank" 53710 || { echo "sampler check failed"; exit 1; }

echo "== $(date '+%F %T') HF fine-tuning"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 > "$LOGS/rw-hf-all-$SLURM_JOB_ID.gpumem" &
SMI=$!
source "$REPO/BashScripts/SetRendezvous.sh"
run env -u SLURM_PROCID python -u fm.py --exp rw_lf.yaml --exp rw_hf_mix.yaml \
    train domino -d RoundedWedge --here -p Delta -n rw_hf_mix_s42
rc=$?
kill $SMI
echo "peak GPU memory $(sort -n "$LOGS/rw-hf-all-$SLURM_JOB_ID.gpumem" | tail -1) MiB of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)"
echo "== $(date '+%F %T') done, exit $rc"
exit $rc
