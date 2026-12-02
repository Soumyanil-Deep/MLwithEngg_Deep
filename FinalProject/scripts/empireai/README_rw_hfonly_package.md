# Rounded wedge: HF-only DoMINO on 5 and 10 HF runs (Empire AI package)

Two runs of the HF-only baseline from the Delta data-size study. Each uses the 1,309,460-parameter N5 network with
random starting weights and no LF data. They match Delta's `rw_hf_only_n50` / `rw_hf_only_n100` except for the
amount of HF data.

| N | run name | train / val / test HF runs | epochs × runs = steps |
|---|---|---|---|
| 5  | `rw_hf_only_n5`  | 5 / 1 / 463  | 13,120 × 5 = 65,600 |
| 10 | `rw_hf_only_n10` | 10 / 2 / 457 | 6,560 × 10 = 65,600 |

- Train runs (HF ids). n5: 219, 248, 275, 304, 401; val 500. n10: 14, 79, 124, 219, 225, 248, 275, 304, 329, 401; val 422, 500.
  These are the same runs as LF+5 / LF+10 on Delta (nested). `data/HF_n$N/split.json` lists the test runs and the clean 71.
- Points per step: 30 % farthest-point sampling (a different precomputed subset each epoch from `data/HF_fps_bank`) plus
  30 % drawn ∝ cell volume^0.5 = 53,710 of 89,516. Validation and test use every point.
- lr 1e-4 → 1e-6 cosine, AdamW (weight decay 1e-5), batch of one run.
- Normalisation: statistics of the N training runs only. `data/HF_n$N/data_stats.pt` is written at the start of the first job.

## Run

```bash
tar xf rw_hfonly_empireai.tar && cd rw_hfonly_empireai
SHOW=1 N=5 bash train_hfonly.sbatch          # optional: print the resolved config, no training
sbatch -J rw-hfo-n5  --export=ALL,N=5  train_hfonly.sbatch
sbatch -J rw-hfo-n10 --export=ALL,N=10 train_hfonly.sbatch
```

- Container: defaults to `/mnt/lustre/rpi/ewhitehead/FluentModeling/physicsnemo_26.08.sif`. Set `SIF=...` otherwise.
- `rp_osahni_hypersonic` / `alpha`, 1 GPU, 16 CPUs, 96 GB, 8 h. Change these with `-p/-t/--gres` on the sbatch line. On Delta an A100 took
  about 1.8 s/epoch for n10 and 0.9 s/epoch for n5, roughly 3 h 20 min of training either way, plus test inference.
  Any 1-GPU node is fine. An RTX PRO 6000 gives the same results, only the speed differs.
- Hit the time limit? Resubmit the same command. Training resumes from the newest checkpoint (saved every epoch).
- Results: `runs/rw_hf_only_n$N/` (checkpoints, `best/`, TensorBoard) and `runs/rw_hf_only_n$N/inference/`
  (`metrics.csv` + one `*_volume.vtu` per test run with `*_true` / `*_pred` fields).

## Send back to Delta

Delta scores every model the same way (`plugins/checks/hf_size.py`, per-run relative L2 and physical RMSE on the
clean 71 and on the shared test set). It needs the inference folder and the training log:

```bash
tar cf rw_hfonly_results.tar runs/rw_hf_only_n5/inference runs/rw_hf_only_n10/inference \
       runs/rw_hf_only_n5/best runs/rw_hf_only_n10/best logs/
```

and copy it to Delta under `/work/nvme/bhsv/sdeep/Runs/Domino/` (the `runs/<name>` folders go there as they are).

## Contents

- `repo/`: PHYSICS_NEMO code snapshot (Delta, 26 Nov 2026).
- `plugins/`: `fm.py` (repo from `$FM_REPO`), `rw_fps_epoch.py`, `rw_lf.yaml`, `rw_lf_wide.yaml`, `rw_hf_only.yaml`.
  The YAML paths are Delta's. `train_hfonly.sbatch` replaces every one of them with a path in this package.
- `data/stores/`: all 469 rounded-wedge HF DomainMesh stores (dimensionless fields, from Delta's `RoundedWedge_DM_v4/HF`).
  `data/HF_n5`, `data/HF_n10`: train / val / test folders of relative symlinks into `stores/`.
  `data/HF_fps_bank/`: 100 FPS subsets for each of the 12 train / val runs.
