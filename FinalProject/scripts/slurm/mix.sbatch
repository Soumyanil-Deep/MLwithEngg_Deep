#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA40x4
#SBATCH -J rw-lf-mix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# N5 stage 1, 30 % FPS (new start every epoch) + 30 % volume-weighted random (power 0.5) per step; validation and
# test on every point. Split seed 42. Run: Runs/Domino/rw_lf_mix_s42. Submit after prep_v4.sbatch:
#   sbatch --dependency=afterok:<prep job> mix.sbatch
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
D=/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/LF
cd "$P"
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }

echo "== $(date '+%F %T') FPS bank for the v4 stores"
run python -u fps_bank.py "$D" "${D}_fps_bank" -k 200 || exit 1
echo "== $(date '+%F %T') sampler check"
run python -u checks/mix_check.py || { echo "sampler check failed"; exit 1; }
echo "== $(date '+%F %T') training"
source "$REPO/BashScripts/SetRendezvous.sh"
run env -u SLURM_PROCID python -u fm.py --exp rw_lf.yaml --exp rw_lf_mix.yaml \
    train domino -d RoundedWedge --here -p Delta -n rw_lf_mix_s42
echo "== $(date '+%F %T') done, exit $?"
