"""Run Emmet's CLI (/projects/bhsv/PHYSICS_NEMO/CLI.py) unchanged, plus three things kept out of his repo.

    python fm.py --exp rw_lf.yaml [--exp more.yaml] train domino -d RoundedWedge --here -p Delta [key=value ...]

1. ``--exp FILE``: an experiment config (YAML) layered on the composed config, before the command-line
   ``key=value`` overrides, which still win. Our dataset / model settings live in these files rather than in his
   ``conf/``. Keys are applied as Hydra ``++key=value`` overrides, so new keys are allowed.
2. ``sdeep.weight_decay`` (> 0): AdamW with that decoupled weight decay instead of Adam.
3. ``sdeep.init_weights``: a checkpoint directory (e.g. a run's ``best/``) whose model weights start this run, with a
   fresh optimizer, scheduler and epoch count: fine-tuning. A checkpoint of this run itself, if any, is restored after
   it, so a resubmitted fine-tuning job continues where it stopped.
4. ``sdeep.fps_bank``: a folder of precomputed FPS subsets (fps_bank.py); training then reads a different FPS
   subset of each run every epoch and validation a fixed one (rw_fps_epoch.py); ``sdeep.extra_random_fraction``
   adds that fraction of weighted random points (data.volume_weight_power) to each training read.
5. ``sdeep.full_eval``: validation and the test pass read every point of every run (no subsampling).
6. ``sdeep.full_train``: training reads every point of every run too (no subsampling; volume_points_sample unused).

The patches apply to this process only. Must run inside the container (``--here``); set
PYTHONDONTWRITEBYTECODE=1 so nothing is written into the repo folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path("/projects/bhsv/PHYSICS_NEMO")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO), str(HERE)]


def _dotlist(node, prefix=""):
    """Flatten a YAML mapping into Hydra ``++key=value`` overrides (values as JSON, which Hydra parses)."""
    out = []
    for k, v in node.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out += _dotlist(v, key + ".")
        else:
            out.append(f"++{key}={json.dumps(v)}")
    return out


def main() -> int:
    argv, exps = [], []
    it = iter(sys.argv[1:])
    for word in it:
        if word == "--exp":
            exps.append(Path(next(it)))
        else:
            argv.append(word)

    import yaml
    exp_overrides = []
    for f in exps:
        exp_overrides += _dotlist(yaml.safe_load(f.read_text()) or {})

    import Commands.Common as common
    original_compose = common.compose_config

    def compose_config(args):
        args.overrides = [*exp_overrides, *args.overrides]   # experiment files first, command line wins
        return original_compose(args)

    common.compose_config = compose_config

    import torch
    import TrainUtils
    from physicsnemo.utils.checkpoint import load_checkpoint

    base_optimizer = TrainUtils.BaseTrainer.build_optimizer
    base_resume = TrainUtils.BaseTrainer._resume

    def build_optimizer(self, model):
        wd = float(self.cfg.get("sdeep", {}).get("weight_decay", 0.0) or 0.0)
        if wd > 0:
            return torch.optim.AdamW(model.parameters(), lr=torch.tensor(self.cfg.training.lr), weight_decay=wd)
        return base_optimizer(self, model)

    def _resume(self):
        init = self.cfg.get("sdeep", {}).get("init_weights")
        if init:
            load_checkpoint(str(init), models=self.model, device=self.device)
            if self.is_main:
                print(f"Initialised model weights from {init}", flush=True)
        return base_resume(self)

    TrainUtils.BaseTrainer.build_optimizer = build_optimizer
    TrainUtils.BaseTrainer._resume = _resume

    base_build_datapipe = TrainUtils.BaseTrainer.build_datapipe

    def build_datapipe(self, data_path, *args, **kwargs):
        sd = self.cfg.get("sdeep", {})
        bank = sd.get("fps_bank")
        if bank:
            import rw_fps_epoch
            if rw_fps_epoch.STATE["bank"] is None:
                rw_fps_epoch.enable(bank, sd.get("extra_random_fraction", 0.0) or 0.0,
                                    self.cfg.data.get("volume_weight_power", 0.0) or 0.0)
        full = [self.cfg.paths.val_data_dir, self.cfg.paths.test_data_dir] if sd.get("full_eval") else []
        full += [self.cfg.paths.train_data_dir] if sd.get("full_train") else []
        if Path(data_path) in {Path(d) for d in full}:
            kwargs["subsample"] = False   # every point of every run
            if self.is_main:
                print(f"Every point of every run in {data_path}", flush=True)
        return base_build_datapipe(self, data_path, *args, **kwargs)

    TrainUtils.BaseTrainer.build_datapipe = build_datapipe

    import CLI
    return CLI.main(argv)


if __name__ == "__main__":
    sys.exit(main())
