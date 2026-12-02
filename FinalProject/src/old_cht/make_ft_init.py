"""Old CHT dataset (report Case 1): starting checkpoint and normalisation for LF -> HF fine-tuning.

The LF model (solid_lf_v1, trained on 237 LF runs with config_domino_solid.yaml) is fine-tuned on the 20 HF runs with
config_domino_hf.yaml. Two things make that a fine-tuning run rather than a fresh one:

1. Normalisation stays the LF one. The HF config's stats file is copied, but the temperature mean / std and the
   global-parameter factors are replaced by the LF values, so the pre-trained weights see inputs and targets on the
   scale they were trained on (ft_stats.pt).
2. The checkpoint is restarted: LF weights, epoch -1 (the trainer starts at epoch 0), best validation loss infinite and
   an empty optimizer state with the new learning rate (n1_init_lr<lr>.pt). One file per learning rate tried.

Run inside the PhysicsNeMo container, from the FluentModeling clone (paths below are NCSA Delta's):

    python make_ft_init.py
    CONFIG=config_domino_hf TIME=01:30:00 JOB_NAME=cht-hf_ft_n1_lr3e-5_i BashScripts/domino.sh train \
        paths.ckpt_dir=$OUT/../hf_ft_n1_lr3e-5_i paths.log_dir=$OUT/../hf_ft_n1_lr3e-5_i/tb \
        paths.data_stats_path=$OUT/ft_stats.pt run.checkpoint=$OUT/n1_init_lr3e-05.pt training.lr=3e-05
"""
import copy
from pathlib import Path

import torch

OUT = Path("/work/nvme/bhsv/sdeep/Checkpoints/Domino/ft_init")
LF_STATS = "/work/nvme/bhsv/sdeep/SolidThermal_LF/ZarrData/train_data_stats.pt"
HF_STATS = "/work/nvme/bhsv/sdeep/SolidThermal_Delta/ZarrData/train_data_stats.pt"
LF_BEST = "Checkpoints/Domino/solid_lf_v1/best.pt"     # relative to the FluentModeling clone
LRS = (3e-5, 1e-4)

OUT.mkdir(parents=True, exist_ok=True)

# 1. HF stats file with the LF temperature (HF volume field 2 = LF volume field 0) and LF global-parameter factors
lf = torch.load(LF_STATS, weights_only=False)
hf = torch.load(HF_STATS, weights_only=False)
s = copy.deepcopy(hf)
f = s["field_factors"]
f["means"]["volume_fields"][2] = lf["field_factors"]["means"]["volume_fields"][0]
f["stds"]["volume_fields"][2] = lf["field_factors"]["stds"]["volume_fields"][0]
f["global_params"] = copy.deepcopy(lf["field_factors"]["global_params"])
s["global_params_reference"] = lf["global_params_reference"].clone()
torch.save(s, OUT / "ft_stats.pt")

# 2. LF weights with a fresh optimizer, epoch -1, for each learning rate
c = torch.load(LF_BEST, weights_only=True, map_location="cpu")
for lr in LRS:
    opt = copy.deepcopy(c["optimizer"])
    opt["state"] = {}
    for g in opt["param_groups"]:
        g["lr"] = lr
        g["initial_lr"] = lr
    torch.save({"epoch": -1, "model": c["model"], "optimizer": opt, "best_val_loss": float("inf")},
               OUT / f"n1_init_lr{lr:.0e}.pt")
print("wrote", sorted(p.name for p in OUT.iterdir()))
