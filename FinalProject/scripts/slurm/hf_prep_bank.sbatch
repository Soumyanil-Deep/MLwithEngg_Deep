#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA40x4
#SBATCH -J rw-hf-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# Everything stage 2 needs that does not depend on the LF model, so it runs while rw_lf_mix_s42 waits / trains:
#   1. HF stores with cell_volume (repo at 5ebc1ba) -> RoundedWedge_DM_v4/HF, same seed-42 HF split (checked)
#   2. HF FPS bank: 100 subsets of 26,855 points per run (one per epoch)
#   3. sampler check: each read = FPS subset + 26,855 weighted extra points
#   4. probe: 1 epoch of rw_hf_mix from rw_lf_fpsep_s42/best (same architecture), to see that 53,710 training and
#      89,516 validation points fit an A40 and how long an epoch takes; peak GPU memory logged by nvidia-smi
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
D=/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF
cd "$P"
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }

echo "== $(date '+%F %T') HF stores"
if [ ! -f "$D/split.json" ]; then
  run env PYTHONPATH="$REPO:$REPO/Preprocessing:$P" python -u prep_rw.py HF "$D" --max-workers 12 || exit 1
fi
python3 -c "
import json, sys
a = json.load(open('$D/split.json')); b = json.load(open('/work/nvme/bhsv/sdeep/RoundedWedge_DM/HF/split.json'))
print('HF split', {k: len(v) for k, v in a.items()}, 'same as the earlier HF stores:', a == b); sys.exit(a != b)" || exit 1
echo "== $(date '+%F %T') HF FPS bank"
run python -u fps_bank.py "$D" --probe 2 -k 100 || exit 1
run python -u fps_bank.py "$D" "${D}_fps_bank" -k 100 || exit 1
echo "== $(date '+%F %T') sampler check"
run python -u checks/mix_check.py "$D" "${D}_fps_bank" 53710 || { echo "sampler check failed"; exit 1; }
echo "== $(date '+%F %T') 1-epoch probe"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$P/../logs/rw-hf-prep-$SLURM_JOB_ID.gpumem" &
SMI=$!
source "$REPO/BashScripts/SetRendezvous.sh"
run env -u SLURM_PROCID python -u fm.py --exp rw_lf.yaml --exp rw_hf_mix.yaml \
    train domino -d RoundedWedge --here -p Delta -n rw_hf_mix_probe \
    training.epochs=1 ++sdeep.init_weights=/work/nvme/bhsv/sdeep/Runs/Domino/rw_lf_fpsep_s42/best
rc=$?
kill $SMI
echo "probe exit $rc, peak GPU memory $(sort -n "$P/../logs/rw-hf-prep-$SLURM_JOB_ID.gpumem" | tail -1) MiB of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)"
echo "== $(date '+%F %T') done"
