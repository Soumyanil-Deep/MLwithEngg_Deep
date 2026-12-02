# CHT solid-temperature DoMINO: stage-2 training package for Empire AI

Two runs on the 50-run LF split. Both use the same 386,172-parameter network, 60 % point sampling (4,138 of 6,896 cells
per step: 2,069 FPS from `data/LF_fps_bank` + 2,069 drawn by cell volume) and 712 epochs × 50 runs = 35,600 steps.

| MODE | run name | start | normalisation | lr |
|---|---|---|---|---|
| `ft`   | `cht_lf_ft_n50_s42`   | XLF model (`data/cht_xlf_s42_best`, epoch 192, trained on 350 XLF runs on Delta) | XLF stats | 3e-5 → 1e-6 |
| `only` | `cht_lf_only_n50_s42` | random weights | stats of the 50 LF train runs (computed at job start) | 1e-4 → 1e-6 |

Split (`data/LF_n50/split.json`): 50 train / 10 val / 194 test LF runs; `test38` lists the original 38 LF test runs.

## Run

```bash
tar xf cht_empireai.tar && cd cht_empireai
mkdir -p logs
# optional: check the resolved config (prints it, no training)
SHOW=1 MODE=ft bash train_cht.sbatch
sbatch -J cht-lf-ft   --export=ALL,MODE=ft   train_cht.sbatch
sbatch -J cht-lf-only --export=ALL,MODE=only train_cht.sbatch
```

- Container: defaults to `/mnt/lustre/rpi/ewhitehead/FluentModeling/physicsnemo_26.08.sif`; set `SIF=/path/to/physicsnemo_26.08.sif` otherwise.
- Account / partition: `rp_osahni_hypersonic` / `alpha`, 1 GPU, 16 CPUs, 64 GB, 8 h (edit the `#SBATCH` lines or pass `-A/-p/-t`).
- Time limit hit? Resubmit the same command: training resumes from the newest checkpoint (saved every epoch).
- Results: `runs/<run>/` (checkpoints, `best/`, TensorBoard logs) and `runs/<run>/inference/` (per-run test metrics,
  `metrics.csv`, VTUs with `temperature_true` / `temperature_pred` on the 194 test runs). Copy `runs/` back to Delta.

## Evaluate (after both runs finish)

Same metrics and figures as the XLF stage-1 results in the report (`xlf_reference/cht_xlf_s42_eval.json`):

```bash
SIF=/mnt/lustre/rpi/ewhitehead/FluentModeling/physicsnemo_26.08.sif
for M in ft only; do
  apptainer exec --bind $PWD $SIF env MPLCONFIGDIR=$PWD/.mpl python cht_eval.py runs/cht_lf_${M}_n50_s42 results \
      --split data/LF_n50/split.json --subset test38 --params data/params.csv --log logs/cht-lf-$M-*.out
done
```

Writes `results/<run>_eval.json` (summaries on all 194 test runs and on the original 38 LF test runs, worst runs with
their parameter percentiles, training history) and `results/fig_<run>_{training,fields,params}.{png,pdf}`.

## Updating the report artifact (for Claude on Empire AI)

Report: https://claude.ai/artifact/D5mueKDmvQa2xGMxD4GcET (read it first with the Artifact tool, `action: "read"`).
Fill the section `<section id="lf">`: replace each `—` in its two tables with the numbers from `results/*_eval.json`
(median / mean / pooled / max RMSE in K, median relative L2, median and max rise-relative error, best epoch, best val
loss, wall time from the logs), add the training and field figures of both runs (publish the PNGs with the page through
`files`), state which model wins on the 194 test runs and on the 38, and compare with the XLF − LF gap (median 14.5 K)
and the XLF stage-1 test errors already in the page. Set the two status rows to done. Keep everything else unchanged.

## Contents

- `repo/`: code snapshot of PHYSICS_NEMO (Delta, 26 Nov 2026), without the container, data or checkpoints.
- `plugins/`: `fm.py` (repo path from `$FM_REPO`, default `../repo`), `rw_fps_epoch.py`, experiment YAMLs. Paths
  inside the YAMLs are Delta's; `train_cht.sbatch` overrides every one of them with paths inside this package.
- `data/LF_n50/`: the 254 LF zarr stores; `data/LF_fps_bank/`: 200 FPS subsets per LF run; `data/XLF_data_stats.pt`;
  `data/cht_xlf_s42_best/`: stage-1 weights.
