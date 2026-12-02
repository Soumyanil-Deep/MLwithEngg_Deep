"""RoundedWedge LF / HF reader for Emmet's repo (/projects/bhsv/PHYSICS_NEMO), kept outside it as a plugin.

Raw data: /projects/bhsv/sdeep/Rounded_Wedge/{LF_vtu, HF_vtu, samplesMarked_LF.csv, samplesMarked_HF.csv}
(710 LF runs with 13,244 points, 469 HF runs with 89,516 points; the same domain and wedge).

What it adds to the repo's FluentSimSource:
  - LF and HF in one reader: the LF solver names (Static_Pressure, ...) are mapped onto the HF ones, and both
    CSV layouts are read (LF: "ID","Status","T0",...; HF: "ID","Valid?","T0 (K)",...).
  - Dimensionless fields next to the physical ones (gamma = 1.4, R = 287.05; the CSVs follow the gamma = 1.4
    isentropic relations to round-off, so Ts and Ps come from T0, P0 and M):
        pressure_nd            p / (gamma Ps M^2) = p / (2 q_inf)
        temperature_nd         T / T0
        velocity_magnitude_nd  |V| / V_inf,  V_inf = M sqrt(gamma R Ts)
    Every other solver array is dropped from the stores (the repo's cell_volume is kept).
  - The geometry is the closed wedge body (wall traced on the HF mesh, closed along the base, extruded across the
    slab), written once by ``write_wedge_stl``; the flow domain's outline would make the SDF mostly the distance to
    the slab's side planes.
  - ``make_split``: one split for both fidelities. HF runs are split first (seeded); an LF run whose id is an HF
    val/test run goes to the same LF split, so neither stage trains on an HF val/test flight condition.

Used by prep_rw.py (this folder; it must be on PYTHONPATH so worker processes can import this module). Registered as datasets ``RoundedWedgeLF`` / ``RoundedWedgeHF`` too, for
``CLI.py prep ... --plugin <this file>``.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

from Datasets import register

GAMMA, R_AIR = 1.4, 287.05
RAW = Path("/projects/bhsv/sdeep/Rounded_Wedge")
PHYS = ("pressure", "temperature", "velocity_magnitude")
ND = ("pressure_nd", "temperature_nd", "velocity_magnitude_nd")
LF_NAMES = {"Static_Pressure": "pressure", "Static_Temperature": "temperature", "Velocity_Magnitude": "velocity_magnitude"}
CSV = {  # fidelity: (valid column, {stored name: CSV column})
    "LF": ("Status", {"T0": "T0", "P0": "P0", "Ts": "Ts", "Ps": "Ps", "M": "M", "Alt": "AltitudeKm"}),
    "HF": ("Valid?", {"T0": "T0 (K)", "P0": "P0 (Pa)", "Ts": "Ts (K)", "Ps": "Ps (Pa)", "M": "M", "Alt": "Altitude (km)"}),
}
WALL_HALF_WIDTH, WALL_TOP_LIMIT = 6.0e-3, 10.0e-3   # m: the wedge is |y| <= 6 mm, its nose at z ~ 4.5 mm


def valid_ids(raw: Path, fid: str) -> list[int]:
    """Runs with a VTU and a valid CSV row."""
    with open(raw / f"samplesMarked_{fid}.csv", newline="") as f:
        rows = list(csv.reader(f))[1:]
    ok = {int(float(r[0])) for r in rows if float(r[1]) == 1}
    return sorted(i for i in (int(p.stem) for p in (raw / f"{fid}_vtu").glob("*.vtu")) if i in ok)


def make_split(raw: Path = RAW, train: float = 0.7, val: float = 0.15, seed: int = 42) -> dict[str, dict[int, str]]:
    def frac(ids, rng):
        ids = ids[:]
        rng.shuffle(ids)
        a, b = int(round(train * len(ids))), int(round(val * len(ids)))
        return {i: "train" for i in ids[:a]} | {i: "val" for i in ids[a:a + b]} | {i: "test" for i in ids[a + b:]}

    hf = frac(valid_ids(raw, "HF"), random.Random(seed))
    lf_ids = valid_ids(raw, "LF")
    lf = {i: hf[i] for i in lf_ids if i in hf} | frac([i for i in lf_ids if i not in hf], random.Random(seed + 1))
    return {"HF": hf, "LF": lf}


def write_wedge_stl(out: Path, raw: Path = RAW) -> Path:
    """Closed wedge body (metres) from the wall of the first HF mesh."""
    import numpy as np
    import pyvista as pv

    mesh = pv.read(sorted((raw / "HF_vtu").glob("*.vtu"))[0])
    x0, x1, _, _, z0, _ = mesh.bounds
    face = mesh.extract_surface(algorithm="dataset_surface")
    face = face.extract_cells(np.flatnonzero(np.abs(face.cell_centers().points[:, 0] - x0) < 1e-9))
    edges = face.extract_surface(algorithm="dataset_surface").extract_feature_edges(
        boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False)
    pts, lines = np.asarray(edges.points), edges.lines.reshape(-1, 3)[:, 1:]
    on_base = np.abs(pts[:, 2] - z0) < 1e-9
    keep = ((np.abs(pts[lines, 1]) <= WALL_HALF_WIDTH + 1e-7).all(1)
            & (pts[lines, 2] <= WALL_TOP_LIMIT).all(1) & ~on_base[lines].all(1))
    nbr: dict[int, list[int]] = {}
    for a, b in lines[keep]:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    ends = [k for k, v in nbr.items() if len(v) == 1]
    if len(ends) != 2 or any(len(v) > 2 for v in nbr.values()):
        raise RuntimeError(f"wall edges do not form one open polyline (ends {len(ends)})")
    cur, prev = min(ends, key=lambda k: pts[k, 1]), None
    chain = [cur]
    while len(chain) < len(nbr):
        prev, cur = cur, [k for k in nbr[cur] if k != prev][0]
        chain.append(cur)
    ring = np.column_stack([np.full(len(chain), x0), pts[chain][:, 1:]])
    poly = pv.PolyData(ring, faces=np.r_[len(ring), np.arange(len(ring))])
    body = poly.triangulate().extrude((x1 - x0, 0.0, 0.0), capping=True).triangulate().clean()
    if body.n_open_edges:
        raise RuntimeError(f"wedge body is not closed ({body.n_open_edges} open edges)")
    body = body.compute_normals(auto_orient_normals=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    body.save(out)
    return out


import numpy as np
import torch
import PreprocessingUtils
from PreprocessingUtils import FluentSimSource

# The repo's wall selection builds the shell's face adjacency for every run (25 s per LF run, minutes per HF run),
# but every run of a fidelity has the same mesh. The first call per mesh runs it and records the wall's face
# centres; later calls keep the shell faces at those centres (by position, so runs that store their points in
# another order still match). Patched in this process only; the repo file is unchanged.
# Workers import this file twice (the plugin loader by path, the pickled reader class by name), so keep the
# repo's function once on its module: a second import must not wrap the first wrapper.
if not hasattr(PreprocessingUtils, "_sdeep_original_select_wall"):
    PreprocessingUtils._sdeep_original_select_wall = PreprocessingUtils._select_wall
_ORIGINAL_SELECT_WALL = PreprocessingUtils._sdeep_original_select_wall
_WALL_CACHE: dict = {}


def _centre_keys(mesh) -> np.ndarray:
    return np.round(np.asarray(mesh.cell_centers().points) * 1e7).astype(np.int64)


def _cached_select_wall(volume, surface, *args, **kwargs):
    key = (surface.n_cells, tuple(np.round(surface.bounds, 7)))
    if key not in _WALL_CACHE:
        tagged = surface.copy()
        tagged.cell_data["_quad"] = np.arange(surface.n_cells)
        wall = _ORIGINAL_SELECT_WALL(volume, tagged, *args, **kwargs)
        quads = np.unique(np.asarray(wall.cell_data["_quad"]))
        _WALL_CACHE[key] = set(map(tuple, _centre_keys(surface)[quads])), len(quads)
        del wall.cell_data["_quad"]
        return wall
    # The wall quads are matched by centre (triangle diagonals follow each run's point order); the shell is then
    # triangulated whole, as the original does, and the triangles of those quads are kept.
    centres, n = _WALL_CACHE[key]
    quads = np.flatnonzero([tuple(c) in centres for c in _centre_keys(surface)])
    if len(quads) != n:
        raise RuntimeError(f"cached wall matched {len(quads)} faces, expected {n}")
    tagged = surface.copy()
    tagged.cell_data["_quad"] = np.arange(surface.n_cells)
    tri = tagged.triangulate()
    keep = np.flatnonzero(np.isin(np.asarray(tri.cell_data["_quad"]), quads))
    wall = tri.extract_cells(keep).extract_surface(algorithm="dataset_surface")
    del wall.cell_data["_quad"]
    return wall


PreprocessingUtils._select_wall = _cached_select_wall


class RoundedWedgeMF(FluentSimSource):
    def load(self, run_id):
        dm, geometry = super().load(run_id)
        g = self.global_table()[run_id]
        M, T0, P0 = g["M"], g["T0"], g["P0"]
        f = 1.0 + 0.5 * (GAMMA - 1.0) * M ** 2
        Ts, Ps = T0 / f, P0 / f ** (GAMMA / (GAMMA - 1.0))
        scale = {"pressure_nd": ("pressure", GAMMA * Ps * M ** 2), "temperature_nd": ("temperature", T0),
                 "velocity_magnitude_nd": ("velocity_magnitude", M * (GAMMA * R_AIR * Ts) ** 0.5)}
        for mesh in (dm.interior, *dm.boundaries.values()):
            pd = mesh.point_data
            for nd, (phys, s) in scale.items():
                pd[nd] = (pd[phys].double() / s).float()
            # cell_volume: each row's control volume, written by the repo since c16a744 (volume-weighted sampling)
            for key in [k for k in pd.keys() if k not in (*PHYS, *ND, "source_index", "cell_volume")]:
                del pd[key]
            cd = mesh.cell_data
            for key in list(cd.keys()):
                del cd[key]
        for nd in ND:
            if not torch.isfinite(dm.interior.point_data[nd]).all():
                raise ValueError(f"{run_id}: non-finite {nd}")
        return dm, geometry


def make_source(fid: str, stl: Path, raw: Path = RAW, interior: str = "tets"):
    valid, cols = CSV[fid]
    return RoundedWedgeMF(
        vtu_dir=raw / f"{fid}_vtu", stl_path=stl, global_csv=raw / f"samplesMarked_{fid}.csv",
        csv_columns=cols, field_names=LF_NAMES if fid == "LF" else None, stl_scale=1.0,  # STL already in metres
        index_col="ID", valid_col=valid, interior=interior,
        # The repo's RoundedWedge wall selection: grow from the faces pointing down (-z), skip the floor.
        surface_normal=[0.0, 0.0, -1.0], surface_normal_tol_deg=5.0, surface_feature_angle_deg=45.0,
        surface_seed_skip_min_axis=2,
    )


for _fid in ("LF", "HF"):
    @register(f"RoundedWedge{_fid}", inputs={"raw": "Rounded_Wedge folder (LF_vtu, HF_vtu, CSVs)", "stl": "wedge body STL (m)"},
              interior="tets", name_template=f"rw_{_fid.lower()}_{{run_id}}",
              help=f"RoundedWedge {_fid} runs with dimensionless fields (sdeep plugin)")
    def _make(args, _fid=_fid):
        return make_source(_fid, Path(args.stl), Path(args.raw), args.interior)
