#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA40x4
#SBATCH -J rw-hf-mix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# N5 stage 2: fine-tune rw_lf_mix_s42/best on the HF runs (rw_hf_mix.yaml), 100 epochs, then test + inference on
# every point of the 71 HF test runs. Run: Runs/Domino/rw_hf_mix_s42. Submit after the LF run and hf_prep_bank:
#   sbatch --dependency=afterok:<LF job>:<hf_prep_bank job> hf_mix.sbatch
# Resubmitting continues from the run's newest checkpoint.
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
cd "$P"
[ -d /work/nvme/bhsv/sdeep/Runs/Domino/rw_lf_mix_s42/best ] || { echo "no rw_lf_mix_s42/best"; exit 1; }
source "$REPO/BashScripts/SetRendezvous.sh"
apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env -u SLURM_PROCID PYTHONDONTWRITEBYTECODE=1 \
    python -u fm.py --exp rw_lf.yaml --exp rw_hf_mix.yaml train domino -d RoundedWedge --here -p Delta -n rw_hf_mix_s42
rc=$?
echo "== $(date '+%F %T') done, exit $rc"
