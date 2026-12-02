#!/bin/bash
#SBATCH -A bhsv-delta-gpu
#SBATCH -p gpuA40x4
#SBATCH -J rw-lf-seeds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gpus-per-node=3
#SBATCH --mem=192G
#SBATCH -t 10:00:00
#SBATCH -o /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/%x-%j.out
# N5 stage 1 with a different FPS subset (30 %) of each run every epoch, for three split seeds, in one job:
#   0. fps_bank.py: 200 FPS subsets per LF run, each from a different seeded random start (skipped once built)
#   1. make_seed_split.py: per-seed split folders (symlinks to the full stores) and train statistics
#   2. three trainings side by side, one A40 each: 200 epochs, then the repo's test (best weights, every point
#      of every test run) and full-mesh inference, as for rw_lf_v1
#   3. compare_seeds.py: test-set table of rw_lf_v1 and the three new runs
# The old FPS model (Runs/Domino/rw_lf_v1) is not touched. Runs land in Runs/Domino/rw_lf_fpsep_s<seed>;
# per-seed logs in logs/rw-lf-seeds-<job id>.s<seed>.out. Resubmitting resumes each run from its newest checkpoint.
#   cd /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src && sbatch seeds.sbatch
set -uo pipefail
SEEDS=(${SEEDS:-42 1 2})
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
REPO=/projects/bhsv/PHYSICS_NEMO
SIF="$REPO/physicsnemo_26.08.sif"
LOGS=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs
SPLITS=/work/nvme/bhsv/sdeep/RoundedWedge_DM_splits
cd "$P"

echo "== $(date '+%F %T') FPS bank"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" \
    env PYTHONDONTWRITEBYTECODE=1 python -u "$P/fps_bank.py" /work/nvme/bhsv/sdeep/RoundedWedge_DM/LF \
    /work/nvme/bhsv/sdeep/RoundedWedge_DM/LF_fps_bank -k 200 || { echo "FPS bank failed"; exit 1; }

echo "== $(date '+%F %T') split folders for seeds ${SEEDS[*]}"
apptainer exec --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" \
    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO:$REPO/Preprocessing:$P" \
    python -u "$P/make_seed_split.py" "${SEEDS[@]}" || { echo "split step failed"; exit 1; }

echo "== $(date '+%F %T') training + test, one GPU per seed"
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
echo "GPUs: ${GPUS[*]}"
i=0
for S in "${SEEDS[@]}"; do
  G=${GPUS[$i]}; i=$((i + 1))
  (
    source "$REPO/BashScripts/SetRendezvous.sh" >/dev/null   # own free port per run (single process anyway)
    # One GPU and 16 threads each; SLURM_PROCID hidden so each run is a single process (see train.sbatch).
    echo "seed $S on GPU $G, $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=16 apptainer exec --nv --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" "$SIF" \
      env -u SLURM_PROCID PYTHONDONTWRITEBYTECODE=1 python -u "$P/fm.py" --exp "$P/rw_lf.yaml" --exp "$P/rw_lf_fpsep.yaml" \
      train domino -d RoundedWedge --here -p Delta -n "rw_lf_fpsep_s$S" \
      "++platform.datasets.rw_lf=$SPLITS/s$S/LF" "++platform.datasets.rw_hf=$SPLITS/s$S/HF"
    echo "seed $S exit $?"
  ) > "$LOGS/rw-lf-seeds-$SLURM_JOB_ID.s$S.out" 2>&1 &
  sleep 20   # stagger the start-up reads
done
wait
grep -h "^seed .* exit" "$LOGS"/rw-lf-seeds-$SLURM_JOB_ID.s*.out

echo "== $(date '+%F %T') comparison"
python3 "$P/compare_seeds.py" "${SEEDS[@]}"
echo "== $(date '+%F %T') done"
