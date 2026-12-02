#!/usr/bin/env python3
"""Curate the solid-body thermal runs (VTM_DATA) into the shared zarr layout.

Each run lives at ``<vtm_dir>/VTM_<id>/<id>/<id>_0_0.vtu`` (block 0 of the .vtm,
the solid body). Per-run parameters come from a CSV whose first column is the
run id. Every CSV column is stored as a zarr attr; the training config's
``variables.global_vars`` picks which ones condition the model.

DoMINO mapping (the solid is the "volume" domain):
  stl_*                 triangulated outer surface of the solid (the geometry)
  volume_mesh_centers   solid mesh points (temperature is point data)
  volume_fields         temperature, (N, 1)
  surface_*             the solid's boundary faces, temperature averaged to faces,
                        so a surface or combined DoMINO can also be trained

Examples
--------
    python PreprocessSolidThermal.py \
        /projects/bhsv/sdeep/VTM_DATA/LF_vtm_data \
        /projects/bhsv/sdeep/VTM_DATA/LF_Dataset_Params.csv \
        /work/nvme/bhsv/sdeep/SolidThermal_LF/ZarrData
"""
from __future__ import annotations

import argparse
import csv
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyvista as pv
import zarr
from zarr.codecs import BloscCodec

FIELDS = ["temperature"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vtm_dir", type=Path, help="Folder holding the VTM_<id> run folders.")
    p.add_argument("csv_path", type=Path, help="Per-run parameter CSV (first column = run id).")
    p.add_argument("output_path", type=Path, help="Writes train/ val/ test/ subfolders of *.zarr here.")
    p.add_argument("--block", default="0_0", help="Which VTU block is the solid (default: 0_0).")
    p.add_argument("--prefix", default="solid", help="Output name prefix (default: solid).")
    p.add_argument("--train", type=float, default=0.7)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-workers", type=int, default=8)
    return p.parse_args()


def read_params(csv_path: Path) -> dict[int, dict[str, float]]:
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    id_col = next(iter(rows[0]))
    return {int(float(r[id_col])): {k: float(v) for k, v in r.items() if k != id_col}
            for r in rows}


def surface_arrays(solid: pv.UnstructuredGrid):
    """(stl arrays, surface-face arrays) from the solid's outer boundary."""
    boundary = solid.extract_surface(algorithm="dataset_surface")  # carries point temperature along

    tri = boundary.triangulate().clean()
    tri = tri.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=True)
    tri = tri.compute_cell_sizes(length=False, area=True, volume=False)
    stl = {
        "stl_coordinates": np.asarray(tri.points, np.float32),
        "stl_faces": tri.faces.reshape(-1, 4)[:, 1:].reshape(-1).astype(np.int32),
        "stl_centers": np.asarray(tri.cell_centers().points, np.float32),
        "stl_areas": np.asarray(tri.cell_data["Area"], np.float32),
    }

    faces = boundary.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=True)
    faces = faces.compute_cell_sizes(length=False, area=True, volume=False)
    on_cells = faces.point_data_to_cell_data()
    surf = {
        "surface_mesh_centers": np.asarray(faces.cell_centers().points, np.float32),
        "surface_normals": np.asarray(faces.cell_data["Normals"], np.float32),
        "surface_areas": np.asarray(faces.cell_data["Area"], np.float32),
        "surface_fields": np.stack([np.asarray(on_cells.cell_data[k]) for k in FIELDS], -1).astype(np.float32),
    }
    return stl, surf


def process(run_id: int, vtm_dir: Path, block: str, params: dict[str, float], out: Path) -> str:
    sid = f"{run_id:04d}"
    solid = pv.read(vtm_dir / f"VTM_{sid}" / sid / f"{sid}_{block}.vtu")
    stl, surf = surface_arrays(solid)

    arrays = {
        **stl,
        **surf,
        "volume_mesh_centers": np.asarray(solid.points, np.float32),
        "volume_fields": np.stack([np.asarray(solid.point_data[k]) for k in FIELDS], -1).astype(np.float32),
    }
    attrs = {
        **params,
        "global_param_names": list(params),
        "surface_field_names": FIELDS,
        "surface_field_dims": [1] * len(FIELDS),
        "volume_field_names": FIELDS,
        "volume_field_dims": [1] * len(FIELDS),
    }

    store = zarr.open_group(str(out), mode="w")
    compressors = [BloscCodec(cname="zstd", clevel=3, shuffle="shuffle")]
    for key, arr in arrays.items():
        store.create_array(key, data=arr, compressors=compressors)
    store.attrs.update(attrs)
    return out.name


def main() -> None:
    args = parse_args()
    params = read_params(args.csv_path)

    runs = sorted(int(p.name.split("_")[1]) for p in args.vtm_dir.glob("VTM_*") if p.is_dir())
    missing = [r for r in runs if r not in params]
    if missing:
        raise SystemExit(f"Runs with no CSV row: {missing}")
    unused = sorted(set(params) - set(runs))
    if unused:
        print(f"Note: {len(unused)} CSV rows have no run folder: {unused[:10]}")

    # Fixed-seed split, recorded by folder so every model sees the same partition.
    order = runs[:]
    random.Random(args.seed).shuffle(order)
    n_train = int(round(args.train * len(order)))
    n_val = int(round(args.val * len(order)))
    split = {r: "train" for r in order[:n_train]}
    split |= {r: "val" for r in order[n_train:n_train + n_val]}
    split |= {r: "test" for r in order[n_train + n_val:]}

    for s in ("train", "val", "test"):
        (args.output_path / s).mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [
            pool.submit(process, r, args.vtm_dir, args.block, params[r],
                        args.output_path / split[r] / f"{args.prefix}_{r:04d}.zarr")
            for r in runs
        ]
        for i, f in enumerate(futures, 1):
            name = f.result()
            if i % 25 == 0 or i == len(futures):
                print(f"[{i}/{len(futures)}] {name}", flush=True)

    counts = {s: sum(v == s for v in split.values()) for s in ("train", "val", "test")}
    print(f"Done: {counts} -> {args.output_path}")


if __name__ == "__main__":
    main()
