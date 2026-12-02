"""Fixed farthest-point-sampled (FPS) subset of every train / val store: the training data for the 30 % runs.

For each store of <full>/train and <full>/val, PhysicsNeMo's ``farthest_point_sampling`` picks
round(fraction * N) of the volume points once (Warp kernel on the GPU; deterministic: it starts from row 0,
which is a random point since the writer shuffled the rows). The subset is written as a new store in the same
DomainMesh format: the interior becomes a point cloud of the selected points (fields and ``source_index`` kept,
rows re-shuffled so the reader's windows stay unbiased); wall, STL, globals and the surface neighbour table are
copied unchanged. ``test/`` is a link to the full test stores and ``data_stats.pt`` is copied from the full set,
so testing and full-mesh inference use every point and the normalisation is that of the full data.

Run on a GPU node, in the container (see prep_rw.py for the bind / PYTHONPATH):
    python fps_subset.py /work/nvme/bhsv/sdeep/RoundedWedge_DM/LF /work/nvme/bhsv/sdeep/RoundedWedge_DM_fps30/LF
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
import zarr
from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.io import from_zarr, to_zarr
from physicsnemo.nn.functional import farthest_point_sampling

from PreprocessingUtils import DEFAULT_CHUNK_ROWS, SOURCE_INDEX


def subset_store(src: Path, dst: Path, fraction: float, device: str) -> tuple[int, int]:
    dm = from_zarr(src)
    interior = dm.interior
    n_total = interior.n_points
    n_keep = int(round(fraction * n_total))
    idx = farthest_point_sampling(interior.points.to(device, torch.float32), n_keep).cpu()
    # FPS returns points in selection order (spatially coherent); shuffle so any window of rows is random.
    idx = idx[torch.randperm(n_keep, generator=torch.Generator().manual_seed(n_total))]
    cloud = Mesh(points=interior.points[idx],
                 point_data={k: interior.point_data[k][idx] for k in interior.point_data.keys()})
    assert SOURCE_INDEX in cloud.point_data.keys()
    out = DomainMesh(interior=cloud, boundaries={k: dm.boundaries[k] for k in dm.boundary_names},
                     global_data=dict(dm.global_data.items()))
    shutil.rmtree(dst, ignore_errors=True)
    to_zarr(out, dst, chunk_rows=DEFAULT_CHUNK_ROWS)
    if (src / "derived").exists():
        shutil.copytree(src / "derived", dst / "derived")
    root = zarr.open_group(str(dst), mode="a")
    root.attrs.update({**dict(zarr.open_group(str(src), mode="r").attrs),
                       "fps_fraction": fraction, "fps_points": n_keep, "full_points": n_total})
    zarr.consolidate_metadata(root.store)
    return n_keep, n_total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("full", type=Path, help="dataset folder with train/ val/ test/ and data_stats.pt")
    p.add_argument("out", type=Path)
    p.add_argument("--fraction", type=float, default=0.3)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU; FPS runs on the (slow) torch backend", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        stores = sorted((args.full / split).glob("*.zarr"))
        (args.out / split).mkdir(exist_ok=True)
        t0 = time.time()
        for i, src in enumerate(stores, 1):
            n_keep, n_total = subset_store(src, args.out / split / src.name, args.fraction, device)
            if i == 1 or i % 50 == 0 or i == len(stores):
                print(f"[{split} {i}/{len(stores)}] {src.name}: {n_keep:,} of {n_total:,} points "
                      f"({time.time() - t0:.0f} s)", flush=True)
    test = args.out / "test"
    if not test.exists():
        test.symlink_to((args.full / "test").resolve())
    for f in ("data_stats.pt", "split.json"):
        if (args.full / f).exists():
            shutil.copy2(args.full / f, args.out / f)
    (args.out / "fps.json").write_text(json.dumps({"source": str(args.full), "fraction": args.fraction,
                                                   "method": "physicsnemo.nn.functional.farthest_point_sampling"}))
    print(f"done -> {args.out} (test/ links to the full test stores)", flush=True)


if __name__ == "__main__":
    main()
