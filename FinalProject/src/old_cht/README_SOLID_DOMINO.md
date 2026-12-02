# DoMINO: solid temperature model

Predicts the temperature field inside the solid body from 5 global parameters
(`k_0, k_1, k_3, q_back, q_side`), trained on the low-fidelity (LF) Fluent runs.

Run everything from the **login node** in `/projects/bhsv/sdeep/PHYSICS_NEMO`.
The scripts submit the GPU work themselves.

---

## 1. Workflow

```
VTM_DATA (vtu + csv) ──► PreprocessSolidThermal.py ──► ZarrData/{train,val,test}
                                                            │
                         conf/config_domino_solid.yaml ─────┤
                                                            ▼
                          BashScripts/domino.sh smoke / train ──► Checkpoints/Domino/solid_lf_v1
```

| Step | Command | Time / cost |
|---|---|---|
| Preprocess (only when the data changes) | see section 3 | ~20 s, CPU |
| Smoke test (1 epoch, checks everything works) | `BashScripts/domino.sh smoke` | ~3 min + queue, 1 A40 |
| Full training | `BashScripts/domino.sh train` | ~23 s/epoch → 200 epochs ≈ 1.5 GPU-h |
| Test only (latest checkpoint) | `BashScripts/domino.sh train run.test_only=true` | minutes |
| Check job | `squeue -u $USER` | |

GPU allocation `bhsv-delta-gpu` is limited (191 h left as of 2026-10-14). Check with `accounts`.

---

## 2. Inputs

| What | Location |
|---|---|
| Raw runs (LF, 237 runs) | `/projects/bhsv/sdeep/VTM_DATA/LF_vtm_data/VTM_xxxx/xxxx/xxxx_0_0.vtu` |
| Per-run parameters | `/projects/bhsv/sdeep/VTM_DATA/LF_Dataset_Params.csv` (first column `Sample` = run id `xxxx`) |
| HF runs (20, not used yet) | `/projects/bhsv/sdeep/VTM_DATA/HF_vtm_data`, `HF_Dataset_Params.csv` (different column names) |
| Container | `/projects/bhsv/PHYSICS_NEMO/physicsnemo_26.06.sif` (Emmet's) |

Each `.vtm` has 4 blocks. Only block `_0_0` (`solid_body`) is used. The solid mesh is the
same in every run: 7821 points, 38.1 × 6 × 22.5 mm. Only `temperature` is non-zero in the solid.

**Global parameters used:** `k_0, k_1, k_3, q_back, q_side`.
The CSV's other columns are stored in the zarrs but not used:
- `b, Fs, n_star, e`: inputs you chose not to use.
- `T_min_solid, T_le, TC_3mm, TL_8mm, TR_13mm`: results of the run. Never use these as inputs.

## 3. Preprocessing → model-ready data

```bash
apptainer exec --bind /projects/bhsv,/work/nvme/bhsv /projects/bhsv/PHYSICS_NEMO/physicsnemo_26.06.sif \
  python Preprocessing/PreprocessSolidThermal.py \
    /projects/bhsv/sdeep/VTM_DATA/LF_vtm_data \
    /projects/bhsv/sdeep/VTM_DATA/LF_Dataset_Params.csv \
    /work/nvme/bhsv/sdeep/SolidThermal_LF/ZarrData
```
Options: `--train 0.7 --val 0.15 --seed 42` (split), `--block 0_0`, `--prefix solid`.
The split is fixed by the seed: 166 train, 36 val, 35 test.

Output: one `solid_xxxx.zarr` per run in `/work/nvme/bhsv/sdeep/SolidThermal_LF/ZarrData/{train,val,test}/`:

| Array | Shape | Meaning |
|---|---|---|
| `volume_mesh_centers` | (7821, 3) | solid mesh points [m] (what the model predicts at) |
| `volume_fields` | (7821, 1) | temperature [K] (the target) |
| `stl_*` | 2655 verts | triangulated outer surface of the solid (geometry input) |
| `surface_*` | 2686 faces | boundary faces + face temperature (only for surface/combined mode) |
| attrs | | every CSV column, plus field names |

Inspect any sample: `BashScripts/domino.sh inspect /work/nvme/bhsv/sdeep/SolidThermal_LF/ZarrData/train/solid_0000.zarr`

Rerun preprocessing only when the raw data or the CSV changes. After that, delete
`ZarrData/train_data_stats.pt` so the normalisation stats are recomputed.

---

## 4. Outputs

`/projects/bhsv/sdeep/PHYSICS_NEMO/Checkpoints/Domino/solid_lf_v1/` (`paths.ckpt_dir`):

| File | What |
|---|---|
| `best.pt` | checkpoint with lowest validation loss (used for test) |
| `epoch_NNNN.pt` | per-epoch checkpoints. **Training resumes from the latest one**, so change `ckpt_dir` for a fresh run |
| `config.yaml` | exact config used |
| `plots/` | true / predicted / error slices (XY, XZ, YZ) for 2 test samples, plus `geometry.png` |
| `tb/` | TensorBoard logs |

Batch-job logs: `BashScripts/slurm/domino-config_domino_solid-<jobid>/rank-0.out` (and `.err`, GPU stats).
At the end the log prints test loss and per-sample MAE/RMSE in Kelvin.

---

## 5. Settings you'll actually change

All in `conf/config_domino_solid.yaml`. Any of them can also be overridden on the command line
without editing the file:

```bash
BashScripts/domino.sh train training.epochs=400 training.lr=5e-4 paths.ckpt_dir=/projects/bhsv/sdeep/PHYSICS_NEMO/Checkpoints/Domino/solid_lf_v2
```

| Key | Default | Notes |
|---|---|---|
| `variables.global_vars` | `[k_0, k_1, k_3, q_back, q_side]` | inputs. Must be CSV column names |
| `variables.volume` | `[temperature]` | target field |
| `model.model_type` | `volume` | `combined` also trains surface temperature (set `variables.surface: [temperature]`) |
| `training.epochs` | 200 | |
| `training.lr` / `lr_min` | 1e-4 / 1e-6 | cosine decay from `lr` to `lr_min` over `epochs` |
| `training.use_amp` | true | mixed precision |
| `data.volume_points_sample` | 7821 | points per sample per step (7821 = all) |
| `data.geom_points_sample` | 2048 | surface points fed to geometry encoder (≤ 2655) |
| `data.grid_resolution` **and** `model.interp_res` | `[64, 16, 32]` | latent grid. **Must be equal**; each axis ≥ 8 |
| `data.bbox_min/max`, `vol_bbox_*` | solid bounds ± 1 mm | change only if the geometry changes |
| `model.*` (layer sizes, radii, …) | DoMINO defaults | leave unless tuning architecture |
| `paths.*` | see file | data, stats, checkpoint locations |
| `run.checkpoint` | null | explicit checkpoint to resume / test from |

### Launcher options (environment variables)

| Var | Default | |
|---|---|---|
| `CONFIG` | `config_domino_solid` | config name in `conf/` |
| `GPUS` | 1 | 1–4 on one node. This dataset is small, so 1 is enough |
| `TIME` | `04:00:00` | wall time for `train` |
| `PARTITION` | `gpuA40x4` | |

e.g. `TIME=02:00:00 BashScripts/domino.sh train training.epochs=300`

---

## 6. Notes

- **Normalisation:** temperature uses mean/std from the training set. DoMINO divides each
  global parameter by its training mean, which is fine here because none of them crosses zero.
  Stats are cached in `ZarrData/train_data_stats.pt` and recomputed automatically if `global_vars` changes.
- **Fixed geometry:** the geometry is identical in every run, so DoMINO's geometry encoder adds
  no information. The model is learning temperature = f(position, 5 parameters).
- **Smoke test result** (1 epoch, 2026-10-14): val loss 0.13 (normalised), test-sample MAE 6–21 K.
- Files added for this model: `Preprocessing/PreprocessSolidThermal.py`, `conf/config_domino_solid.yaml`,
  `BashScripts/domino.sh`, and the `viz.field_inside_body` option in `TrainUtils.py`
  (without it, plots blank out the solid).

---

# Second model: LF → HF correction (delta)

Predicts the correction **ΔT = T_HF − T_LF** on the HF solid mesh. The HF temperature is then
**T_HF ≈ T_LF + ΔT**.

Inputs:
- the same 5 global parameters as the LF model
- the LF temperature interpolated onto each HF point (a per-point input)

Config: `conf/config_domino_lfhf_delta.yaml`. Use it by prefixing commands with `CONFIG=config_domino_lfhf_delta`:

```bash
CONFIG=config_domino_lfhf_delta BashScripts/domino.sh smoke
CONFIG=config_domino_lfhf_delta BashScripts/domino.sh train
```

## Data

| What | Location |
|---|---|
| HF runs (20) | `/projects/bhsv/sdeep/VTM_DATA/HF_vtm_data/VTM_xxxx/xxxx/xxxx_0_0.vtu`. All share one mesh, 55,312 points |
| Matching LF runs | `/projects/bhsv/sdeep/VTM_DATA/LF_vtm_data/` (same run ids) |
| Parameters | the LF CSV. The HF CSV has identical values under other names (`coeff_0` = `k_0`, …) |
| Model-ready zarrs | `/work/nvme/bhsv/sdeep/SolidThermal_Delta/ZarrData/{train,val,test}/delta_xxxx.zarr` |

Build or rebuild the zarrs:
```bash
apptainer exec --bind /projects/bhsv,/work/nvme/bhsv /projects/bhsv/PHYSICS_NEMO/physicsnemo_26.06.sif \
  python Preprocessing/PreprocessDeltaLFHF.py \
    /projects/bhsv/sdeep/VTM_DATA/HF_vtm_data /projects/bhsv/sdeep/VTM_DATA/LF_vtm_data \
    /projects/bhsv/sdeep/VTM_DATA/LF_Dataset_Params.csv /work/nvme/bhsv/sdeep/SolidThermal_Delta/ZarrData
```
Options: `--n-val 2 --n-test 2 --seed 42`.

The LF→HF interpolation is the same `vtkProbeFilter` setup as `VTM_DATA/interpolate_LF_to_HF.py`.
The script stops with an error if any HF point falls outside the LF mesh.

Split (seed 42):
- **train:** 0, 11, 163, 167, 232, 285, 312, 327, 336, 355, 363, 395, 428, 429, 450, 486
- **val:** 222, 491
- **test:** 197, 419

`volume_fields` columns:

| Column | Role |
|---|---|
| `temperature_delta` | T_HF − T_LF_interp: the **target**. Ranges −39 to +55 K across runs |
| `temperature_lf` | LF temperature on the HF points: **per-point input** |
| `temperature_hf` | HF temperature: stored for evaluation only |

## How the LF field gets into DoMINO

`Models/FeatureDomino.py` (`FeatureDoMINO`) widens DoMINO's volume node encoder. Each point's
existing features (distance to the surface, offsets) get extra columns appended before the first MLP.
`TrainDomino.py` uses `FeatureDoMINO` whenever `variables.volume_inputs` is non-empty.
The input columns come out of `volume_fields`, so they're subsampled and mean/std-normalised
together with the target.

Remove `volume_inputs` from the config to get a params-only delta model with stock DoMINO.

## Delta-specific settings

| Key | Value | Notes |
|---|---|---|
| `variables.volume` | `[temperature_delta]` | target |
| `variables.volume_inputs` | `[temperature_lf]` | per-point inputs |
| `data.volume_points_sample` | 16000 | random subset of the 55,312 points, redrawn every step |
| `data.geom_points_sample` | 4096 | of 10,554 HF surface vertices |
| `training.epochs` | 500 | only 16 samples per epoch |
| `paths.ckpt_dir` | `Checkpoints/Domino/lfhf_delta_v1` | |

With only 16 training runs, expect overfitting. Watch the gap between train and val loss in the log.

---

# More HF models: N2a and N3

Both use the same HF zarrs and the same 16 / 2 / 2 split as N2. They are stock DoMINO with no `volume_inputs`.

| Model | Config | Predicts | Inputs |
|---|---|---|---|
| **N2a** | `conf/config_domino_lfhf_delta_nolf.yaml` | ΔT = T_HF − T_LF, then HF = T_LF + ΔT | 5 parameters, HF geometry, HF points. No LF field input. |
| **N3** | `conf/config_domino_hf.yaml` | T_HF directly | 5 parameters, HF geometry, HF points. No LF data at all. |

```bash
CONFIG=config_domino_lfhf_delta_nolf TIME=01:00:00 BashScripts/domino.sh train   # N2a
CONFIG=config_domino_hf              TIME=01:00:00 BashScripts/domino.sh train   # N3
```

Each takes about 20 minutes on one A40 (500 epochs).

Checkpoints go to `/work/nvme/bhsv/sdeep/Checkpoints/Domino/{lfhf_delta_nolf_v1,hf_v1}`, not `/projects`. The group's `/projects` quota is tight.

Both configs set `run.keep_epoch_checkpoints: false`, which keeps only `best.pt` and the latest epoch. That's about 94 MB per run, versus about 23 GB when every epoch is kept.

Evaluate on all HF points of the test runs, writing VTUs and a metrics CSV:
```bash
apptainer exec --bind /projects/bhsv,/work/nvme/bhsv /projects/bhsv/PHYSICS_NEMO/physicsnemo_26.06.sif \
  python Postprocessing/EvalDomino.py /work/nvme/bhsv/sdeep/Checkpoints/Domino/hf_v1 \
  --split test --vtm-dir /projects/bhsv/sdeep/VTM_DATA/HF_vtm_data
```

## Test results (runs 197, 419; all 55,312 points; mean |error| against HF)

| | Run 197 | Run 419 |
|---|---|---|
| LF alone | 14.9 K | 12.9 K |
| N2 (correction, with LF field input) | 3.4 K | 3.8 K |
| N2a (correction, parameters only) | 3.7 K | 1.9 K |
| N3 (HF directly) | 8.2 K | 5.9 K |

- **Correction vs direct:** predicting the correction (N2, N2a) works much better than predicting HF directly (N3).
- **The LF field input:** it didn't help on these 2 runs. They're too few to rank N2 against N2a, so cross-validation is the next step.
- **Parameter counts:** N1, N2a and N3 have 4,366,015 trainable parameters each. N2 has 4,371,647.
