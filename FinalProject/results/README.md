# Results

| Folder | Contents |
|---|---|
| `metrics/` | JSON written by the evaluation scripts in `src/checks/` (each JSON has the name of its script). Key files: `cht_delta_eval.json` and `cht_surrogate_eval.json` (CHT XLF → LF table), `cht_xlf_s42_eval.json` (CHT stage 1), `hf_size.json` (rounded-wedge data efficiency), `lf_on_hf.json` (LF model scored against HF), `lf_seed_comparison.json` (split-seed spread) |
| `runs/<run>/` | `metrics.csv`: per-test-run relative L2 and MAE written by the trainer; `config.yaml`: the run's full resolved configuration |
| `checkpoints/<run>/` | best weights (`DoMINO.0.<epoch>.mdlus`, PhysicsNeMo format) and the normalisation file `data_stats.pt` |
| `figures/` | every figure in the report and slides (scripts in `figures/`) |

## Runs

| Run | What |
|---|---|
| `cht_xlf_s42` | CHT stage 1: XLF model (386,172 parameters) |
| `cht_xlf_s42_onLF` | stage-1 model queried at LF cell centres (shows why the surrogate interpolates instead) |
| `cht_lf_delta_n50_s42` | CHT correction model (ΔT = T_LF − T_XLF), 50 LF runs |
| `rw_lf_mixw_s42` | rounded wedge LF pre-training (1,309,460 parameters), start of every `rw_hf_mixw_n*` |
| `rw_lf_mix_s42`, `rw_lf_full_s42` | LF stage with the smaller network / with every point (sampling study) |
| `rw_hf_mixw_n{5,10,20,50,100}` | LF pre-trained, fine-tuned on N HF runs (32,800 steps each) |
| `rw_hf_only_n{50,100}` | HF only, random start |
| `*_c1e5` | the run above continued 32,800 more steps at fixed lr 1e-5 |
| `rw_hf_full_n{20,50,100}` | fine-tuning on every point (sampling study) |

The CHT stage-2 runs (`cht_lf_ft_n50_s42`, `cht_lf_only_n50_s42`) and the HF-only N = 5 and 10 runs were trained on
Empire AI (`scripts/empireai/`); their scores are in the README and the metrics JSON.
