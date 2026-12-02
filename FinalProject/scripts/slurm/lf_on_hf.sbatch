#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA100x8-interactive
#SBATCH -J rw-lf-on-hf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH -t 1:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# The LF-only models on every HF run (469; HF_all = symlinks to HF/{train,val,test}), predictions vs the HF truth.
# Output: Runs/Domino/<run>/on_hf/. Metrics: checks/lf_on_hf.py.
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
RUNS=/work/nvme/bhsv/sdeep/Runs/Domino
cd "$P"
source "$REPO/BashScripts/SetRendezvous.sh"
for R in ${MODELS:-rw_lf_mixw_s42 rw_lf_mix_s42}; do
    echo "== $(date '+%F %T') $R on HF"
    apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" env PYTHONDONTWRITEBYTECODE=1 \
        env -u SLURM_PROCID python -u lf_on_hf.py $RUNS/$R /work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_all $RUNS/$R/on_hf || exit 1
done
echo "== $(date '+%F %T') done"
