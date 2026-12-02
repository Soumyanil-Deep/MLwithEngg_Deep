# Data

The raw Fluent exports (VTU volume fields per run) and the Zarr stores built from them are several GB and belong to our
research group, so they are **not** in this repository.

**Download (RPI Box, access restricted; shared with the course instructor, others on request from the authors):**

| Dataset | Link | Contents |
|---|---|---|
| Case 1: CHT solid (XLF → LF) | https://rpi.box.com/s/xm81yf11ah69inxj8peb4b2vq1ovjxn6 | 500 XLF and 254 LF coupled CHT runs (solid volume VTU per run) and the parameter table |
| Case 2: Rounded wedge (LF → HF) | https://rpi.box.com/s/ffyvjxdknpgi571s0oc48mbz6adfrsaa | 710 LF and 469 HF VTU files and the flight-condition tables |

The Zarr stores used for training are rebuilt from these files with the `prep_*.sbatch` launchers in `scripts/slurm/`
(after `scripts/set_paths.sh --raw <download folder>`).

## What is here

| Folder | Contents |
|---|---|
| `geometry/` | STL surfaces DoMINO uses for its geometry encoding: `cht_solid.stl` (Case 1), `wedge_body.stl` (Case 2) |
| `splits/` | `split.json` of every store used in the report (run names per train / val / test), so the exact splits are reproducible without re-running the split code |
| `parameters/` | input parameters of every run (one row per run) |

### splits/

| File | Store | Note |
|---|---|---|
| `CHT_XLF.json`, `CHT_LF.json` | CHT XLF / LF stores | LF-first split |
| `CHT_LF_n50.json` | 50 train / 10 val / 194 test LF runs | `test38`: runs in no stage's training or validation |
| `RoundedWedge_LF.json`, `RoundedWedge_HF.json` | rounded wedge, seed 42 | HF 70/15/15; LF twins follow their HF run |
| `RoundedWedge_HF_n{5,10,20,50,100}.json` | nested HF subsets (`src/make_hf_frac.py`) | the 71-run test set of the full split is reported |

### parameters/

| File | Dataset |
|---|---|
| `cht_parameters.csv` | CHT XLF → LF (7 conductivity / heat-loss inputs) |
| `rw_LF_samples.csv`, `rw_HF_samples.csv` | rounded wedge flight conditions |
