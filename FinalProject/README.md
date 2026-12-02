# Learning High-Fidelity Thermal Fields from Low-Fidelity Simulations

**Multi-fidelity neural-operator surrogates for a heated graphite solid and hypersonic flow over a rounded wedge**

Author: **Soumyanil Deep** · Final project, MANE-4961: Engineering with Machine Learning · December 2026

---

## Objective

High-fidelity (HF) CFD and conjugate-heat-transfer simulations take hours per run; low-fidelity (LF) ones take minutes
but are less accurate. This project trains **DoMINO** neural-operator surrogates (NVIDIA PhysicsNeMo) that return a full
HF field in a fraction of a second, and asks: **how much expensive HF data does such a surrogate need, and can plentiful
LF data replace most of it?** Three ways of reaching an HF prediction are compared:

- **Direct training:** train only on the higher-fidelity runs (random start).
- **Correction learning:** learn the HF − LF difference ΔT and add it to an LF solution of the new case.
- **Transfer learning:** pre-train on many LF runs, then fine-tune all weights on a few HF runs.

## Datasets

All runs were computed with ANSYS Fluent by our group. The raw VTU exports are too large (and not public) for this
repository; see [data/README.md](data/README.md) for what is included (splits, parameter tables, geometry) and the
download link.

| Case | Physics | Runs | Points per run | Inputs | Output |
|---|---|---|---|---|---|
| CHT solid (old) | graphite solid heated by a Mach 4.6 flow | 237 LF, 20 HF | — | 5: k₀, k₁, k₃, q_back, q_side | solid temperature |
| CHT solid (XLF → LF) | same solid, new mesh pair | 350+ XLF, 254 LF | 884 (XLF) / 6,896 (LF) cells | 7 conductivities / heat losses | solid temperature |
| Rounded wedge | hypersonic external flow | 710 LF, 469 HF | 13,244 (LF) / 89,516 (HF) | flight condition (T₀, P₀, M, …) | p, T, \|V\| (dimensionless) |
| Wedge duct (in progress) | hypersonic internal flow | 220 LF, 220 HF | 7,402 (LF) | T₀, P₀, M | p, T, \|V\| |

Splits are fixed by seed 42 (HF-first for the rounded wedge: HF 70/15/15 and LF twins follow their HF run). The CHT
XLF → LF study trains on 50 LF runs, validates on 10 and tests on 194; 38 of those were seen by no model at either
fidelity.

## Method

- **Model.** DoMINO predicts the field at any query point from the geometry (STL + signed distance), multi-scale local
  neighbourhood features and the global input parameters. It is a neural operator: it is evaluated at arbitrary points,
  so LF and HF meshes with different resolution share one network. Sizes: 386,172 parameters (CHT), 1,309,460 (rounded
  wedge), 1,009,820 (wedge duct).
- **Point sampling.** Each training step reads 60 % of a run's points: 30 % from a precomputed farthest-point-sampling
  (FPS) subset (a different one each epoch, `src/fps_bank.py`, `src/rw_fps_epoch.py`) plus 30 % drawn by cell volume
  ("volume-weight sampling"). Validation and testing use every point.
- **Training.** Adam, cosine learning-rate decay (LF: 1e-4 → 1e-6, fine-tuning: 3e-5 → 1e-6), 200 LF epochs; HF data-size
  runs use the same number of optimiser steps (32,800) for every N. Fine-tuning keeps the LF normalisation and starts a
  fresh optimiser from the LF model's best weights.
- **CHT correction model.** ΔT = T_LF − T_XLF, with the XLF solution carried to the LF cells by a thin-plate-spline RBF
  (`src/prep_cht_delta.py`). The **surrogate** variant replaces the XLF simulation by the XLF model's own prediction, so
  no simulation is needed at prediction time.

## Repository layout

```
src/              training, preprocessing and sampling code + experiment configs (*.yaml, loaded with fm.py --exp)
  fm.py           wrapper around the FluentModeling CLI: --exp configs, fine-tuning init, FPS bank, full-point eval
  prep_*.py       VTU -> Zarr store builders per dataset (*_multifidelity.py: LF/HF pairing and splits)
  fps_bank.py     precomputed FPS subsets; rw_fps_epoch.py reads a different subset each epoch
  make_*.py       nested HF_n<N> / LF_n50 subsets and split-seed variants
  checks/         evaluation scripts: every number in the report comes from one of these (JSON in results/metrics)
  old_cht/        earlier pipeline for the old CHT dataset (preprocessing, eval, fine-tune init)
configs/old_cht/  Hydra configs of the old CHT runs (LF, HF, ΔT correction)
scripts/slurm/    SLURM launchers used on NCSA Delta (A100/A40), one per experiment; chain*.sh for 1-h interactive pieces
scripts/empireai/ launchers + package READMEs for the runs done on Empire AI (CHT stage 2, HF-only N=5/10)
scripts/set_paths.sh  relocate every hard-coded path to your machine
figures/          scripts that make every figure in the report and slides
data/             splits, parameter tables, geometry STLs, download link (data/README.md)
results/          metrics JSON, per-run test metrics (results/runs/<run>/metrics.csv), figures, trained weights
```

## Dependencies

The DoMINO model and training loop are **not** re-implemented here; this repository only adds experiment code on top
of two upstream projects, used unchanged:

1. **NVIDIA PhysicsNeMo** (DoMINO model): https://github.com/NVIDIA/physicsnemo, used through the container
   `physicsnemo_26.08.sif` (Python 3.12, PyTorch 2.13, nvidia-physicsnemo 2.2.0). Versions are pinned in
   [requirements.txt](requirements.txt).
2. **FluentModeling** (training CLI, datasets, trainers for Fluent data, by E. Whitehead):
   https://github.com/EmmetW5/FluentModeling at commit `5ebc1ba` (16 Nov 2026). `src/fm.py` imports it from its path.
   The old-CHT runs used an earlier clone of the same repository (Sept 2026) plus the files in `src/old_cht/`.

## How to run

All steps run on a SLURM GPU cluster inside the container (`python` lines below: run them with
`apptainer exec --nv --bind $BIND FluentModeling/physicsnemo_26.08.sif python ...`). Every launcher and script states its
usage in its header comment.

```bash
# 0. setup
git clone https://github.com/Soumyanil-Deep/MLwithEngg_Deep.git && cd MLwithEngg_Deep/FinalProject
git clone https://github.com/EmmetW5/FluentModeling.git && git -C FluentModeling checkout 5ebc1ba
#    put physicsnemo_26.08.sif in FluentModeling/ (apptainer pull from NVIDIA NGC, PhysicsNeMo 26.08)
scripts/set_paths.sh --fm $PWD/FluentModeling --data /scratch/me/mf_work --raw /scratch/me/raw
export BIND=...           # printed by set_paths.sh
#    edit the "#SBATCH -A / -p" lines in scripts/slurm/*.sbatch for your account and partitions
cd scripts/slurm
```

**CHT solid, XLF → LF (report/slides Case 1)**

```bash
sbatch prep_cht.sbatch                                                    # XLF + LF Zarr stores, LF-first split
sbatch cht_bank.sbatch                                                    # FPS banks + sampler check
sbatch -J cht-xlf -t 3:00:00 --export=ALL,RUN=cht_xlf_s42 cht_train.sbatch     # stage 1: XLF model
python ../../src/make_cht_lf_n.py 50 10                                   # 50 train / 10 val / 194 test LF runs
# stage 2 (fine-tune vs LF-only baseline): scripts/empireai/train_cht.sbatch, MODE=ft | only
python ../../src/prep_cht_delta.py                                        # ΔT stores (TPS-interpolated XLF base)
./chain_cht_delta.sh                                                      # correction model (cht_lf_delta.yaml)
python ../../src/checks/cht_delta_eval.py; python ../../src/checks/cht_surrogate_eval.py   # -> results/metrics
```

**Rounded wedge (Case 2)**

```bash
sbatch prep_rw.sbatch && sbatch prep_v4.sbatch                            # LF/HF stores (with cell volume), seed-42 split
sbatch lf_mixw.sbatch                                                     # LF pre-training, 1.31M params, 200 epochs
sbatch hf_all.sbatch                                                      # HF stores + HF FPS bank
python ../../src/make_hf_frac.py && python ../../src/make_hf_frac.py 5:1 10:2   # nested HF_n5 ... HF_n100 subsets
for N in 5 10 20 50 100; do                                               # fine-tuning, 32,800 steps each
  sbatch -J rw-hfm-n$N --export=ALL,N=$N,EPOCHS=$((32800/N)) hf_frac_mix.sbatch; done
for N in 50 100; do sbatch -J rw-hfo-n$N --export=ALL,N=$N,EPOCHS=$((65600/N)) hf_only_n.sbatch; done  # HF only
sbatch --export=ALL,MODE=ft cont100.sbatch; sbatch --export=ALL,MODE=only cont100.sbatch   # continued, fixed lr
python ../../src/checks/hf_size.py                                        # data-efficiency table -> results/metrics
```

**Old CHT (237 LF / 20 HF):** `src/old_cht/README_SOLID_DOMINO.md` (LF training with `configs/old_cht/config_domino_solid.yaml`,
ΔT correction with `config_domino_lfhf_delta*.yaml`), then `src/old_cht/make_ft_init.py` and `config_domino_hf.yaml`
for fine-tuning; `src/old_cht/EvalDomino.py` scores a checkpoint.

**Wedge duct:** `sbatch prep_wd.sbatch && ./chain_wd_lf.sh` (LF stage, 200 epochs).

**Figures:** `python figures/<script>.py` (each writes to `results/figures/`). `figures/paper_figs.py` and
`figures/fig_*.py` make the report figures from the JSON in `results/metrics/`.

**Using a trained model:** `results/checkpoints/<run>/DoMINO.*.mdlus` with its `data_stats.pt`; run
`python src/fm.py --exp <configs> test domino -d RoundedWedge --here -p Delta -n <run> --test-only` with
`run.checkpoint=` pointing at it (see `results/runs/<run>/config.yaml` for the exact configuration).

## Results

**CHT solid, XLF → LF: 194 LF test runs, 50 LF training runs** (RMSE in K; brackets: 38 runs no model saw)

| Model | Needs a simulation of the new case | Median RMSE | Worst run |
|---|---|---|---|
| Simulated XLF + learned ΔT (correction) | yes (XLF) | **0.49** (0.47) | 4.3 |
| Predicted XLF + learned ΔT (surrogate) | no | 1.78 (1.67) | 20.8 |
| XLF pre-trained, LF fine-tuned | no | 2.66 (2.51) | 21.3 |
| LF only (random start) | no | 5.37 | 29.3 |
| XLF simulation alone (interpolated) | yes | 6.19 | 19.5 |

**Rounded wedge: 71 HF test runs**, median / worst-run relative L2 error in % (pressure / temperature / velocity)

| Model | HF runs | Median | Worst run |
|---|---|---|---|
| LF model only | 0 | 13.35 / 8.81 / 3.92 | 13.95 / 10.20 / 5.34 |
| LF pre-trained + HF fine-tuned | 5 | 1.61 / 1.12 / 0.48 | 8.12 / 3.78 / 1.95 |
| | 10 | 0.84 / 0.67 / 0.31 | 4.74 / 1.82 / 2.49 |
| | 20 | 0.82 / 0.60 / 0.29 | 4.77 / 2.51 / 1.24 |
| | 50 | 0.81 / 0.57 / 0.32 | 4.40 / 1.60 / 1.21 |
| | 100 | 0.83 / 0.59 / 0.30 | 2.31 / 1.18 / 1.09 |
| HF only (random start) | 5 | 3.13 / 1.87 / 1.12 | — |
| | 10 | 0.97 / 0.84 / 0.58 | — |
| | 50 | 0.96 / 0.61 / 0.33 | 4.93 / 1.61 / 1.15 |
| | 100 | 0.99 / 0.60 / 0.31 | 2.32 / 1.17 / 0.94 |

**Old CHT (2 HF test runs, MAE in K):** LF pre-trained + HF fine-tuned 2.08 mean MAE, against 2.79 for the ΔT
correction, 7.03 for direct HF training and 13.92 for the interpolated LF solution.

### Key findings

1. **LF pre-training replaces most HF runs.** On the rounded wedge, 10 HF runs on top of an LF model match the median
   error of 100; extra HF runs mainly reduce the worst cases (worst-run pressure error 4.7 % → 2.3 % from 10 to 100).
   Without pre-training, 5 HF runs give twice the error (3.13 vs 1.61 % median pressure error).
2. **Pre-training halves the CHT error** with the same 50 LF runs (5.37 → 2.66 K).
3. **Learning a correction on top of a cheap solution is the most accurate** (0.49 K, five times lower than
   fine-tuning), because the cheap solution already carries each case's field shape, including the hard
   low-conductivity case the other models miss. Replacing that simulation by the XLF model's prediction still beats
   fine-tuning (1.78 K) and needs no simulation.
4. On the old CHT dataset (20 HF runs) fine-tuning beat the ΔT correction (2.08 vs 2.79 K mean MAE), so the better
   strategy depends on how closely the cheap solution resembles the expensive one.

## Reproducibility notes

- Seeds: data splits use seed 42 (`src/*_multifidelity.py`, `src/make_cht_lf_n.py`, `src/make_seed_split.py`);
  FPS subsets are seeded per subset index (`src/fps_bank.py`). Three split seeds (42, 1, 2) of the LF stage were run to
  measure seed spread (`src/compare_seeds.py`, `results/metrics/lf_seed_comparison.json`).
- Every reported number is recomputed from per-point predictions by a script in `src/checks/` (outputs in
  `results/metrics/`); `results/runs/<run>/metrics.csv` holds the per-run test metrics written by the trainer.
- Hardware: NCSA Delta, one NVIDIA A100 or A40 per run (Empire AI for the CHT stage-2 and HF-only N=5/10 runs).
  Typical times: CHT correction model 1.2 h (A40), rounded-wedge LF stage 4.7 h (A100).
