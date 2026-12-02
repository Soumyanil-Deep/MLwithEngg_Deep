#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# DoMINO training with Emmet's repo (unchanged) through fm.py. Submit from the plugins folder:
#   sbatch -J rw-lf-v1 --export=ALL,NAME=rw_lf_v1,EXPS="rw_lf.yaml" train.sbatch
#   sbatch -J rw-hf-ft-v1 -t 08:00:00 --export=ALL,NAME=rw_hf_ft_v1,EXPS="rw_lf.yaml rw_hf.yaml" train.sbatch
# Extra Hydra overrides go in OVERRIDES="key=value ...". Runs land in /work/nvme/bhsv/sdeep/Runs/Domino/<NAME>.
set -uo pipefail
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
EXP_ARGS=(); for f in ${EXPS}; do EXP_ARGS+=(--exp "$P/$f"); done
source "$REPO/BashScripts/SetRendezvous.sh"          # free port for torch.distributed (read only)
# One GPU: SLURM_PROCID is hidden so physicsnemo runs as a single process. With it set, DistributedManager
# sets up a TCP rendezvous at the node's public address, which is not reachable, and hangs for 10 min.
cd "$P"
srun apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$REPO/physicsnemo_26.08.sif" \
    env -u SLURM_PROCID PYTHONDONTWRITEBYTECODE=1 python -u "$P/fm.py" "${EXP_ARGS[@]}" \
    train domino -d RoundedWedge --here -p Delta -n "$NAME" ${OVERRIDES:-}
