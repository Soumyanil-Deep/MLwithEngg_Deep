"""CHT (CC-HC1-02) solid-temperature reader for Emmet's repo (/projects/bhsv/PHYSICS_NEMO), kept outside it as a plugin.

Raw data: /projects/bhsv/sdeep/CHT_dataset/{LF,XLF}/volume_data/sample_<id>_solid.vtu (the ONLY file read per run;
the fluid VTUs and all surface VTMs are ignored) and parameters.csv for both fidelities.
LF: 254 runs (sample_0000-0249, 0352, 0384, 0401, 0423); XLF: 500 runs (sample_0000-0499). Run <id> is the same
parameter set at both fidelities.

The case: Mach 4.64 facility flow (P0 1500 psi, T0 850 K) heats a solid block through its fluid interface (coupled
CHT, Robin-Neumann). Per run only the solid changes: conductivity k = a T^beta diag(kxx, kyy, kzz) and convective
contacts to 300 K on side1 (h_side) and back (h_back). The model predicts the SOLID temperature only (no shock).

What it does:
  - Globals (``write_params``): kxx, kyy, kzz, a, beta as given; h_side and h_back as log10 (they span 50-5000
    W/m2K, sampled log-uniformly).
  - Interior: one row per solid cell at the mean of its vertices (fields are cell data; VTK's cell_centers() is wrong
    for these polyhedral cells, see ``vertex_centroids``), temperature_K -> temperature; every other array
    dropped (heat flux and kappa follow from T). cell_volume = the cell volume.
  - Surface: the outer surface of the same solid VTU as ``surface_mesh``, no fields (the writer needs one; unused
    by a volume-only model).
  - Geometry (``write_solid_stl``): the closed outer surface of the LF solid mesh (finer of the two), shared by
    both fidelities.
  - ``make_split``: LF first (seed 42, 70 / 15 / 15); an XLF run whose id is an LF val / test run goes to the same
    split, LF training ids to XLF train, the XLF-only ids 70 / 15 / 15 with seed 43. No stage trains on the
    condition of a val / test run.
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import pyvista as pv
from physicsnemo.mesh import DomainMesh
from physicsnemo.mesh.io import from_pyvista
from PreprocessingUtils import SimSource, _with_cell_volume

RAW = Path("/projects/bhsv/sdeep/CHT_dataset")
FLAT = Path("/work/nvme/bhsv/sdeep/CHT_raw")             # params.csv (globals with log10 h)
GLOBALS = ["kxx", "kyy", "kzz", "a", "beta", "log10_h_side", "log10_h_back"]


def ids(fid: str, raw: Path = RAW) -> list[str]:
    with open(raw / fid / f"{fid}_results.csv", newline="") as f:
        out = [r["sample_id"] for r in csv.DictReader(f) if r["status"] == "converged"]
    return sorted(i for i in out if (raw / fid / "volume_data" / f"{i}_solid.vtu").exists())


def write_params(raw: Path = RAW, flat: Path = FLAT) -> Path:
    out = flat / "params.csv"
    flat.mkdir(parents=True, exist_ok=True)
    with open(raw / "parameters.csv", newline="") as f, open(out, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["sample_id", *GLOBALS])
        for r in csv.DictReader(f):
            w.writerow([r["sample_id"], r["kxx"], r["kyy"], r["kzz"], r["a"], r["beta"],
                        f"{math.log10(float(r['h_side'])):.10g}", f"{math.log10(float(r['h_back'])):.10g}"])
    return out


def write_solid_stl(out: Path, raw: Path = RAW) -> Path:
    import pyvista as pv
    solid = pv.read(raw / "LF" / "volume_data" / "sample_0000_solid.vtu")
    surf = solid.extract_surface(algorithm="dataset_surface").triangulate().clean()
    if surf.n_open_edges or not surf.is_manifold:
        raise RuntimeError("solid outer surface is not closed")
    surf.clear_data()
    surf = surf.compute_normals(auto_orient_normals=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    surf.save(out)
    return out


def make_split(raw: Path = RAW, train: float = 0.7, val: float = 0.15) -> dict[str, dict[str, str]]:
    def frac(xs, seed):
        xs = sorted(xs)
        random.Random(seed).shuffle(xs)
        a, b = int(round(train * len(xs))), int(round(val * len(xs)))
        return {i: "train" for i in xs[:a]} | {i: "val" for i in xs[a:a + b]} | {i: "test" for i in xs[a + b:]}

    lf = frac(ids("LF", raw), 42)
    xlf_ids = ids("XLF", raw)
    xlf = {i: lf[i] for i in xlf_ids if i in lf} | frac([i for i in xlf_ids if i not in lf], 43)
    return {"LF": lf, "XLF": xlf}


def vertex_centroids(grid) -> np.ndarray:
    """Mean of each cell's vertices. The solid cells are hexahedra and prisms stored as VTK polyhedra (type 42),
    for which VTK's cell_centers() is wrong (5,259 of 6,896 LF cells off by up to 229 mm, some outside the block);
    the vertex mean lies inside every cell's bounding box."""
    conn, off = np.asarray(grid.cell_connectivity), np.asarray(grid.offset)
    count = np.diff(off)
    out = np.zeros((grid.n_cells, 3))
    np.add.at(out, np.repeat(np.arange(grid.n_cells), count), np.asarray(grid.points)[conn])
    return out / count[:, None]


class CHTSolid(SimSource):
    """One run = <raw>/<fid>/volume_data/<id>_solid.vtu: interior = cell centroids with temperature (K)."""

    def __init__(self, fid: str, stl: Path, raw: Path = RAW):
        self.fid, self.raw, self.stl = fid, raw, Path(stl)
        self.params = pd.read_csv(write_params(raw), index_col="sample_id")

    def run_ids(self) -> list[str]:
        return ids(self.fid, self.raw)

    def source_files(self, run_id: str) -> dict[str, str]:
        return {"solid": str(self.raw / self.fid / "volume_data" / f"{run_id}_solid.vtu"), "stl": str(self.stl)}

    def load(self, run_id: str):
        solid = pv.read(self.source_files(run_id)["solid"])
        temperature = torch.as_tensor(solid.cell_data["temperature_K"], dtype=torch.float32)
        if not torch.isfinite(temperature).all():
            raise ValueError(f"{run_id}: non-finite temperature")
        solid.clear_data()
        cloud = pv.PolyData(vertex_centroids(solid))       # one row per cell, in cell order
        interior = from_pyvista(cloud, manifold_dim=0, point_source="vertices")
        interior = _with_cell_volume(interior, solid, "cell_centroids")   # VTK's cell volumes are right
        interior.point_data["temperature"] = temperature
        surface = from_pyvista(solid.extract_surface(algorithm="dataset_surface").triangulate(), manifold_dim=2)
        geometry = from_pyvista(pv.read(self.stl), manifold_dim=2)
        row = self.params.loc[run_id]
        global_data = {g: torch.tensor(float(row[g]), dtype=torch.float32) for g in GLOBALS}
        return DomainMesh(interior=interior, boundaries={"surface_mesh": surface}, global_data=global_data), geometry


def make_source(fid: str, stl: Path, raw: Path = RAW):
    return CHTSolid(fid, stl, raw)
