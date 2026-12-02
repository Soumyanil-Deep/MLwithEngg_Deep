#!/usr/bin/env python3
"""Curate HF/LF run pairs into zarrs for the LF -> HF correction (delta) model.

For every HF run, the LF solid solution of the same run id is interpolated onto
the HF solid mesh (vtkProbeFilter, same settings as VTM_DATA/interpolate_LF_to_HF.py)
and written as:

  volume_mesh_centers   HF solid mesh points
  volume_fields         columns: temperature_delta = T_HF - T_LF_interp   (the target)
                                 temperature_lf    = T_LF_interp          (per-point input)
                                 temperature_hf    = T_HF                 (for evaluation)
  stl_*                 HF solid outer surface (geometry), as in PreprocessSolidThermal.py
                        (no surface_* arrays: this model has no surface target)

Parameters come from the LF CSV (the HF CSV holds identical values under other
column names: coeff_0 -> k_0, ...), so both models share one naming scheme.

Examples
--------
    python PreprocessDeltaLFHF.py \
        /projects/bhsv/sdeep/VTM_DATA/HF_vtm_data \
        /projects/bhsv/sdeep/VTM_DATA/LF_vtm_data \
        /projects/bhsv/sdeep/VTM_DATA/LF_Dataset_Params.csv \
        /work/nvme/bhsv/sdeep/SolidThermal_Delta/ZarrData
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pyvista as pv
import zarr
from vtkmodules.vtkCommonDataModel import vtkCellLocatorStrategy
from vtkmodules.vtkFiltersCore import vtkProbeFilter
from zarr.codecs import BloscCodec

from PreprocessSolidThermal import read_params, surface_arrays

FIELDS = ["temperature_delta", "temperature_lf", "temperature_hf"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hf_dir", type=Path, help="Folder of HF VTM_<id> run folders.")
    p.add_argument("lf_dir", type=Path, help="Folder of LF VTM_<id> run folders.")
    p.add_argument("csv_path", type=Path, help="Per-run parameter CSV (first column = run id).")
    p.add_argument("output_path", type=Path, help="Writes train/ val/ test/ subfolders of *.zarr here.")
    p.add_argument("--block", default="0_0", help="Which VTU block is the solid (default: 0_0).")
    p.add_argument("--n-val", type=int, default=2)
    p.add_argument("--n-test", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def solid(vtm_dir: Path, run_id: int, block: str) -> pv.UnstructuredGrid:
    sid = f"{run_id:04d}"
    return pv.read(vtm_dir / f"VTM_{sid}" / sid / f"{sid}_{block}.vtu")


def lf_on_hf(lf: pv.UnstructuredGrid, hf: pv.UnstructuredGrid) -> np.ndarray:
    """LF temperature probed at the HF points (settings from interpolate_LF_to_HF.py)."""
    prober = vtkProbeFilter()
    prober.SetInputData(hf)
    prober.SetSourceData(lf)
    prober.SetComputeTolerance(False)
    prober.SetTolerance(2.5e-7)
    prober.SetCategoricalData(False)
    prober.SetSnapToCellWithClosestPoint(True)
    prober.SetFindCellStrategy(vtkCellLocatorStrategy())
    prober.Update()
    out = pv.wrap(prober.GetOutput())
    valid = np.asarray(out.point_data["vtkValidPointMask"])
    if not valid.all():
        raise ValueError(f"{(valid == 0).sum()} HF points fell outside the LF mesh")
    return np.asarray(out.point_data["temperature"], np.float64)


def main() -> None:
    args = parse_args()
    params = read_params(args.csv_path)

    runs = sorted(int(p.name.split("_")[1]) for p in args.hf_dir.glob("VTM_*") if p.is_dir())
    missing = [r for r in runs if r not in params]
    if missing:
        raise SystemExit(f"HF runs with no CSV row: {missing}")

    order = runs[:]
    random.Random(args.seed).shuffle(order)
    split = {r: "val" for r in order[:args.n_val]}
    split |= {r: "test" for r in order[args.n_val:args.n_val + args.n_test]}
    split |= {r: "train" for r in order[args.n_val + args.n_test:]}

    compressors = [BloscCodec(cname="zstd", clevel=3, shuffle="shuffle")]
    for i, r in enumerate(runs, 1):
        hf = solid(args.hf_dir, r, args.block)
        lf = solid(args.lf_dir, r, args.block)
        t_hf = np.asarray(hf.point_data["temperature"], np.float64)
        t_lf = lf_on_hf(lf, hf)
        fields = np.stack([t_hf - t_lf, t_lf, t_hf], -1).astype(np.float32)

        stl, _ = surface_arrays(hf)
        arrays = {
            **stl,
            "volume_mesh_centers": np.asarray(hf.points, np.float32),
            "volume_fields": fields,
        }
        attrs = {
            **params[r],
            "global_param_names": list(params[r]),
            "volume_field_names": FIELDS,
            "volume_field_dims": [1] * len(FIELDS),
        }

        out = args.output_path / split[r] / f"delta_{r:04d}.zarr"
        out.parent.mkdir(parents=True, exist_ok=True)
        store = zarr.open_group(str(out), mode="w")
        for key, arr in arrays.items():
            store.create_array(key, data=arr, compressors=compressors)
        store.attrs.update(attrs)

        d = fields[:, 0]
        print(f"[{i}/{len(runs)}] {split[r]:5s} {out.name}  dT min {d.min():7.2f}  max {d.max():7.2f}  mean {d.mean():6.2f}",
              flush=True)

    for s in ("train", "val", "test"):
        print(f"{s:5s}: {sorted(r for r, v in split.items() if v == s)}")


if __name__ == "__main__":
    main()
