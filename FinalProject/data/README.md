# Data

The raw Fluent exports (VTU volume fields per run) and the Zarr stores built from them are several GB and belong to our
research group, so they are **not** in this repository.

**Download:** [Box / Google Drive link to be added] (raw VTU + parameter CSVs per dataset; the stores can be rebuilt
with the `prep_*.sbatch` launchers in `scripts/slurm/`).

## What is here

| Folder | Contents |
|---|---|
| `geometry/` | STL surfaces DoMINO uses for its geometry encoding: `cht_solid.stl`, `wedge_body.stl`, `wedge_duct.stl` |
| `splits/` | `split.json` of every store used in the report (run names per train / val / test), so the exact splits are reproducible without re-running the split code |
| `parameters/` | input parameters of every run (one row per run) |

### splits/

| File | Store | Note |
|---|---|---|
| `CHT_XLF.json`, `CHT_LF.json` | CHT XLF / LF stores | LF-first split |
| `CHT_LF_n50.json` | 50 train / 10 val / 194 test LF runs | `test38`: runs in no stage's training or validation |
| `RoundedWedge_LF.json`, `RoundedWedge_HF.json` | rounded wedge, seed 42 | HF 70/15/15; LF twins follow their HF run |
| `RoundedWedge_HF_n{5,10,20,50,100}.json` | nested HF subsets (`src/make_hf_frac.py`) | the 71-run test set of the full split is reported |
| `WedgeDuct_LF.json` | wedge duct, seed 42 | 154 / 33 / 33, shared by LF and HF |

### parameters/

| File | Dataset |
|---|---|
| `cht_parameters.csv` | CHT XLF → LF (7 conductivity / heat-loss inputs) |
| `old_cht_LF_params.csv`, `old_cht_HF_params.csv` | old CHT dataset (k₀, k₁, k₃, q_back, q_side) |
| `rw_LF_samples.csv`, `rw_HF_samples.csv` | rounded wedge flight conditions |
| `wd_samples.csv` | wedge duct flight conditions |
