#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH -J wd-lf-mix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# WedgeDuct stage 1 (wd_lf.yaml): DoMINO 1,009,820 parameters, 30 % FPS + 30 % volume-weight points per step,
# validation / test on every point. Split seed 42. Run: Runs/Domino/wd_lf_mix_s42.
#   sbatch --dependency=afterok:<prep job> wd_lf.sbatch
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
D=/work/nvme/bhsv/sdeep/WedgeDuct_DM/LF
cd "$P"
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }

# FPS bank + sampler check only on the first piece; later pieces resume training from the newest checkpoint.
if [ ! -f "${D}_fps_bank/.checked" ]; then
  echo "== $(date '+%F %T') FPS bank"
  run python -u fps_bank.py "$D" "${D}_fps_bank" -k 200 || exit 1
  echo "== $(date '+%F %T') sampler check"
  run python -u checks/mix_check.py "$D" "${D}_fps_bank" 4442 || { echo "sampler check failed"; exit 1; }
  touch "${D}_fps_bank/.checked"
fi
echo "== $(date '+%F %T') training"
source "$REPO/BashScripts/SetRendezvous.sh"
run env -u SLURM_PROCID python -u fm.py --exp wd_lf.yaml \
    train domino -d RoundedWedge --here -p Delta -n wd_lf_mix_s42
echo "== $(date '+%F %T') done, exit $?"
