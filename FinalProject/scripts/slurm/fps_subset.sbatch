#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -J rw-fps
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# Fixed 30 % FPS subsets of the LF and HF train / val stores (fps_subset.py), on one GPU.
set -euo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
for FID in LF HF; do
  apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" /projects/bhsv/PHYSICS_NEMO/physicsnemo_26.08.sif \
    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/projects/bhsv/PHYSICS_NEMO:/projects/bhsv/PHYSICS_NEMO/Preprocessing:$P \
    python -u $P/fps_subset.py /work/nvme/bhsv/sdeep/RoundedWedge_DM/$FID /work/nvme/bhsv/sdeep/RoundedWedge_DM_fps30/$FID
done
