#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x4-interactive
#SBATCH -J cht-bank
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# FPS banks (200 subsets of 30 %) for the CHT XLF and LF stores, then the sampler check of each.
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
SIF=/projects/bhsv/PHYSICS_NEMO/physicsnemo_26.08.sif
cd "$P"
run() { apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 "$@"; }
for F in XLF:530 LF:4138; do
  D=/work/nvme/bhsv/sdeep/CHT_DM/${F%%:*}
  echo "== $(date '+%F %T') FPS bank $D"
  run python -u fps_bank.py "$D" "${D}_fps_bank" -k 200 || exit 1
  run python -u checks/mix_check.py "$D" "${D}_fps_bank" "${F##*:}" temperature || { echo "sampler check failed"; exit 1; }
done
echo "== $(date '+%F %T') done"
