#!/usr/bin/env python3
"""Evaluate a trained DoMINO checkpoint on one split: per-sample metrics CSV + prediction VTUs.

Rebuilds the trainer from the run's saved ``config.yaml`` (so the transform
chain and normalization are exactly those used in training), loads a checkpoint,
and predicts every point of every sample in the split. Predictions are
denormalized to physical units and mapped back to the original mesh points by
coordinate, so the datapipe's point shuffling cannot misalign them.

Outputs (in --out-dir, default <ckpt_dir>/eval_<split>):
  metrics_<split>.csv   one row per sample: global params, MAE, RMSE, max |error|
                        (peak error) and where it occurs, true/pred peak (max) and
                        min values, R^2
  vtu/<name>.vtu        original solid mesh with <var>_true, <var>_pred, <var>_error
                        (pred - true) point arrays

For a delta model (target temperature_delta with temperature_lf/temperature_hf
in the zarr), the reconstructed HF field T_LF + dT_pred is evaluated too, next
to the LF baseline (T_LF vs T_HF).

    python Postprocessing/EvalDomino.py Checkpoints/Domino/solid_lf_v1 \
        --vtm-dir /projects/bhsv/sdeep/VTM_DATA/LF_vtm_data
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
import zarr
from omegaconf import OmegaConf, open_dict
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TrainDomino import DominoTrainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt_dir", type=Path, help="Run folder holding config.yaml and checkpoints.")
    p.add_argument("--checkpoint", default="best.pt", help="File in ckpt_dir (default: best.pt).")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--vtm-dir", type=Path, default=None,
                   help="Raw VTM_<id> folder, for writing VTUs on the original mesh (omit to skip VTUs).")
    p.add_argument("--block", default="0_0", help="Solid block of each VTU (default: 0_0).")
    p.add_argument("--vtu-limit", type=int, default=None, help="Write VTUs for only the first N samples.")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0, help="DoMINO samples random neighbor points; fixes them.")
    return p.parse_args()


def field_columns(attrs) -> dict[str, slice]:
    cols, off = {}, 0
    for name, dim in zip(attrs["volume_field_names"], attrs["volume_field_dims"]):
        cols[name] = slice(off, off + dim)
        off += dim
    return cols


def metrics(prefix: str, true: np.ndarray, pred: np.ndarray, pts: np.ndarray) -> dict:
    err = pred - true
    i = int(np.argmax(np.abs(err)))
    ss_res, ss_tot = float((err ** 2).sum()), float(((true - true.mean()) ** 2).sum())
    return {
        f"{prefix}_MAE": float(np.abs(err).mean()),
        f"{prefix}_RMSE": float(np.sqrt((err ** 2).mean())),
        f"{prefix}_bias": float(err.mean()),
        f"{prefix}_max_abs_err": float(np.abs(err[i])),
        f"{prefix}_max_abs_err_x": float(pts[i, 0]),
        f"{prefix}_max_abs_err_y": float(pts[i, 1]),
        f"{prefix}_max_abs_err_z": float(pts[i, 2]),
        f"{prefix}_true_at_max_err": float(true[i]),
        f"{prefix}_pred_at_max_err": float(pred[i]),
        f"{prefix}_true_peak": float(true.max()),
        f"{prefix}_pred_peak": float(pred.max()),
        f"{prefix}_peak_err": float(pred.max() - true.max()),
        f"{prefix}_true_min": float(true.min()),
        f"{prefix}_pred_min": float(pred.min()),
        f"{prefix}_min_err": float(pred.min() - true.min()),
        f"{prefix}_R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def main() -> None:
    args = parse_args()
    ckpt_dir = args.ckpt_dir.resolve()
    out_dir = (args.out_dir or ckpt_dir / f"eval_{args.split}").resolve()
    (out_dir / "vtu").mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(ckpt_dir / "config.yaml")
    split_dir = Path(cfg.paths[f"{args.split}_data_dir"])
    files = sorted(split_dir.glob("*.zarr"))
    n_pts = {f.name: zarr.open_group(str(f), mode="r")["volume_mesh_centers"].shape[0] for f in files}
    with open_dict(cfg):
        # Every sample goes through the test pipe, in file order, with all its points.
        cfg.paths.test_data_dir = str(split_dir)
        cfg.data.volume_points_sample = min(n_pts.values())
        cfg.data_loading.shuffle = False
        cfg.data_loading.num_workers = 2
        cfg.data_loading.pin_memory = torch.cuda.is_available()  # also runs on a CPU-only node
        cfg.run.log_every = 0
        # trainer.setup() writes config.yaml (and TensorBoard logs) into ckpt_dir;
        # point it at the eval folder so the training run's own config is untouched.
        cfg.paths.ckpt_dir = str(out_dir / "_trainer")
        cfg.paths.log_dir = str(out_dir / "_trainer")

    trainer = DominoTrainer(cfg)
    trainer.setup()
    state = torch.load(ckpt_dir / args.checkpoint, map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(state["model"])
    trainer.model.eval()
    print(f"Loaded {ckpt_dir / args.checkpoint} (epoch {state.get('epoch')}); "
          f"{len(files)} {args.split} samples, {cfg.data.volume_points_sample} points each")

    pipe = trainer.test_pipe
    groups = [Path(g).name for g in pipe.dataset.reader._groups]
    if groups != [f.name for f in files]:
        raise RuntimeError("Datapipe sample order does not match the sorted zarr files")

    targets = list(cfg.variables.volume)
    rows = []
    torch.manual_seed(args.seed)
    for k, batch in enumerate(pipe):
        name = groups[k]
        with torch.no_grad(), torch.autocast(trainer.device.type, enabled=trainer.use_amp):
            coords, pred, _ = trainer.viz_predict(batch)["volume"]
        coords = trainer._physical_coords("volume", trainer._np(coords))[0]
        pred = trainer._denorm(trainer._np(pred), trainer._stats_for("volume", len(targets)))

        z = zarr.open_group(str(split_dir / name), mode="r")
        pts = z["volume_mesh_centers"][:].astype(np.float64)
        fields = z["volume_fields"][:].astype(np.float64)
        cols = field_columns(z.attrs)

        dist, idx = cKDTree(pts).query(coords)
        if dist.max() > 1e-6:
            raise RuntimeError(f"{name}: predicted points do not match mesh points (max dist {dist.max():.2e} m)")
        full_pred = np.full((len(pts), len(targets)), np.nan)
        full_pred[idx] = pred
        covered = np.isfinite(full_pred[:, 0])

        row = {"sample": name, "n_points": int(covered.sum()),
               **{p: float(z.attrs[p]) for p in cfg.variables.global_vars}}
        per_point = {}
        for j, var in enumerate(targets):
            true = fields[:, cols[var]][:, 0]
            row |= metrics(var, true[covered], full_pred[covered, j], pts[covered])
            per_point |= {f"{var}_true": true, f"{var}_pred": full_pred[:, j], f"{var}_error": full_pred[:, j] - true}

        # Delta model: evaluate the reconstructed HF field and the LF baseline.
        if "temperature_delta" in targets and {"temperature_lf", "temperature_hf"} <= set(cols):
            t_lf = fields[:, cols["temperature_lf"]][:, 0]
            t_hf = fields[:, cols["temperature_hf"]][:, 0]
            hf_pred = t_lf + full_pred[:, targets.index("temperature_delta")]
            row |= metrics("hf_reconstructed", t_hf[covered], hf_pred[covered], pts[covered])
            row |= metrics("lf_baseline", t_hf[covered], t_lf[covered], pts[covered])
            per_point |= {"temperature_hf_true": t_hf, "temperature_lf": t_lf,
                          "temperature_hf_pred": hf_pred, "temperature_hf_error": hf_pred - t_hf}
        rows.append(row)
        first = targets[0]
        print(f"[{k + 1}/{len(groups)}] {name}  {first}: MAE {row[f'{first}_MAE']:.3f}  "
              f"RMSE {row[f'{first}_RMSE']:.3f}  max|err| {row[f'{first}_max_abs_err']:.3f}", flush=True)

        if args.vtm_dir is not None and (args.vtu_limit is None or k < args.vtu_limit):
            run = re.search(r"(\d+)\.zarr$", name).group(1)
            mesh = pv.read(args.vtm_dir / f"VTM_{run}" / run / f"{run}_{args.block}.vtu")
            if mesh.n_points != len(pts):
                raise RuntimeError(f"{name}: VTU has {mesh.n_points} points, zarr has {len(pts)}")
            # Map zarr rows onto the VTU's own point order (identical unless the
            # preprocessing reordered points).
            d2, to_zarr = cKDTree(pts).query(np.asarray(mesh.points, np.float64))
            if d2.max() > 1e-6:
                raise RuntimeError(f"{name}: VTU points do not match zarr points")
            mesh.clear_data()
            for key, arr in per_point.items():
                mesh.point_data[key] = arr[to_zarr].astype(np.float32)
            mesh.save(out_dir / "vtu" / f"{Path(name).stem}.vtu")

    csv_path = out_dir / f"metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        # Summary rows: mean and worst over samples for every numeric column.
        for label, fn in (("MEAN", np.nanmean), ("MAX", np.nanmax)):
            w.writerow({k: (label if k == "sample" else fn([r[k] for r in rows]))
                        for k in rows[0]})
    print(f"wrote {csv_path}" + (f" and VTUs in {out_dir / 'vtu'}" if args.vtm_dir else ""))


if __name__ == "__main__":
    main()
