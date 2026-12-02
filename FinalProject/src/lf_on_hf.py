"""Evaluate a trained (LF) run on other stores, e.g. every HF run, without touching the run's own outputs.

    python lf_on_hf.py <run dir> <data dir> <out dir>

Loads the run's best weights, config and normalisation statistics (Predict.load_trainer, as `CLI.py infer`), then
the repo's full-mesh inference (BaseTrainer.infer: every point of every store) writes <store>_volume.vtu with
_true / _pred / _error fields, metrics.csv and figures/ into <out dir>.
"""
import sys
from pathlib import Path

sys.path[:0] = ["/projects/bhsv/PHYSICS_NEMO", str(Path(__file__).resolve().parent)]
from Predict import load_trainer

run, data, out = sys.argv[1:4]
trainer = load_trainer(run)
trainer.infer(data_dir=data, output_dir=out)
