"""Per-epoch FPS for Emmet's StoreReader: each epoch reads a different precomputed FPS subset of each run.

Enabled by ``sdeep.fps_bank: <folder>`` (fm.py), a bank written by fps_bank.py: <folder>/<store name>.pt holds
K subsets of interior row indices per run. When a pipeline asks for a window of volume points (training and
validation; full-mesh test and inference ask for none and read every point, unchanged):

    train runs       subset (epoch + run index) mod K: a different FPS subset of every run each epoch, and in a
                     given epoch different runs use different subsets
    val runs         subset 0, the fixed FPS subset of rw_lf_v1 (a store in a folder named "val"), so the
                     validation loss is measured on the same points every epoch and compares with rw_lf_v1
                     (with sdeep.full_eval, fm.py has validation read every point instead, and this is unused)

Optionally (``sdeep.extra_random_fraction`` f > 0) a training read adds round(f * N) more points, drawn without
replacement from the rows the FPS subset left out, with probability proportional to cell_volume ** p where
p = data.volume_weight_power (the repo's weighting: 0 uniform over the mesh rows, 1 uniform in space), from the
reader's generator (seeded per epoch and run, as the repo's own windows are).

The pipeline's own SamplePoints then keeps every one of these points (it only samples when a run has more than
data.volume_points_sample points), so volume_points_sample must equal the total (subset + extra).
Patches StoreReader in this process only; the repo is unchanged.
"""
from __future__ import annotations

from pathlib import Path

import torch

import StoreReader as SR

_ORIGINAL = SR.StoreReader._read_interior
STATE: dict = {"bank": None, "cache": {}, "extra": 0.0, "power": 0.0}


def enable(bank: str | Path, extra_fraction: float = 0.0, power: float = 0.0) -> None:
    bank = Path(bank)
    if not bank.is_dir():
        raise FileNotFoundError(f"FPS bank {bank} not found (fps_bank.py)")
    STATE.update(bank=bank, extra=float(extra_fraction), power=float(power))
    SR.StoreReader._read_interior = _read_interior
    extra = (f", plus {STATE['extra']:.0%} more drawn with weight cell_volume ** {STATE['power']:g}"
             if STATE["extra"] > 0 else "")
    print(f"Per-epoch FPS subsets from {bank}{extra}", flush=True)


def _subset(reader, index: int) -> torch.Tensor:
    path = Path(reader._paths[index])
    table = STATE["cache"].get(path.name)
    if table is None:
        f = STATE["bank"] / (path.name[:-5] + ".pt")
        if not f.exists():
            raise FileNotFoundError(f"no FPS subsets for {path.name} in {STATE['bank']}")
        table = STATE["cache"][path.name] = torch.load(f)
    k = 0 if path.parent.name == "val" else (int(getattr(reader, "_epoch", 0)) + index) % table.shape[0]
    return table[k].to(torch.int64)


def _read_interior(self, root, index, generator):
    spec = self.spec
    if spec.interior_window is None or STATE["bank"] is None:
        return _ORIGINAL(self, root, index, generator)
    group = root[SR.INTERIOR]
    total = group["points"].shape[0]
    runs = [(0, total)]
    keep = torch.zeros(total, dtype=torch.bool)
    keep[_subset(self, index)] = True
    xyz = SR.io_zarr._read_rows(group["points"], runs)
    if spec.interior_bbox is not None:
        keep &= ((xyz >= spec.interior_bbox[0]) & (xyz <= spec.interior_bbox[1])).all(-1)
    names = tuple(spec.interior_fields) + (SR.SOURCE_INDEX,)
    if STATE["extra"] > 0 and Path(self._paths[index]).parent.name != "val":
        names = tuple(dict.fromkeys(names + ("cell_volume",)))
    arrays = SR._arrays(group, "point_data", names, runs)
    if STATE["extra"] > 0 and Path(self._paths[index]).parent.name != "val":
        rest = ~keep
        if spec.interior_bbox is not None:
            rest &= ((xyz >= spec.interior_bbox[0]) & (xyz <= spec.interior_bbox[1])).all(-1)
        rest &= arrays["cell_volume"].reshape(-1) > 0
        candidates = torch.nonzero(rest).reshape(-1)
        n_extra = min(int(round(STATE["extra"] * total)), candidates.numel())
        w = arrays["cell_volume"].reshape(-1)[candidates].double() ** STATE["power"]
        pick = torch.multinomial(w, n_extra, replacement=False, generator=generator)
        keep[candidates[pick]] = True
        if "cell_volume" not in spec.interior_fields:
            arrays.pop("cell_volume")
    point_data = {k: v[keep] for k, v in arrays.items()}
    mesh = SR.Mesh(points=xyz[keep], point_data=point_data)
    for feature in spec.features:
        if feature.where == "interior":
            stored = SR.read_feature(root, feature, runs=runs, keep=keep)
            if stored is not None:
                for name, value in stored.items():
                    mesh.point_data[name] = value
    return mesh
