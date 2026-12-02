"""WedgeDuct LF / HF reader for Emmet's repo (/projects/bhsv/PHYSICS_NEMO), kept outside it as a plugin.

Raw data: /projects/bhsv/sdeep/wedge_duct/{LF,HF}/<id>/volume.vtu and samples.csv (220 runs per fidelity, ids
0000-0219, one CSV for both: run <id> is the same flight condition at LF and HF).

The case: a pseudo-2D compression-ramp duct in the x-y plane, one prism cell thick in z (+-3.26 mm). Inlet
x = -0.06 m; floor flat to x = 0, a ~10 deg ramp up to (0.2954, 0.0521), flat to the outlet x = 0.8954; top wall
flat at y = 0.1521. LF: one fixed mesh, 7,402 points. HF: shock-adapted, a different mesh per run
(4,152-8,830 points).

What it does, as rw_multifidelity.py does for the RoundedWedge:
  - Flat <id>.vtu symlinks (the repo's FluentSimSource reads <vtu_dir>/<id>.vtu), made by ``link_raw``.
  - Dimensionless fields next to the physical ones (gamma = 1.4, R = 287.05; samples.csv follows the gamma = 1.4
    isentropic relations to 2e-15, so Ts and Ps come from T0, P0 and M):
        pressure_nd            p / (gamma Ps M^2) = p / (2 q_inf)
        temperature_nd         T / T0
        velocity_magnitude_nd  |V| / V_inf,  V_inf = M sqrt(gamma R Ts)
    Every other solver array is dropped (the repo's cell_volume is kept).
  - Geometry (``write_duct_stl``): the duct walls as two closed solids extruded across the slab, the ramp body
    under the floor and a plate over the top wall, 4 mm thick. Wetted edges resampled every 5 mm so the
    geometry encoder sees points along the walls; the SDF is then the in-plane distance to the nearest wall.
  - Stored surface: the floor + ramp (outward normal -y, grown across the 10 deg ramp bend, stopped by the
    90 deg corners at inlet, outlet and slab faces). Unused by a volume-only model.
  - ``make_split``: one seeded split of the 228 ids, used for both fidelities.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PreprocessingUtils import FluentSimSource

GAMMA, R_AIR = 1.4, 287.05
RAW = Path("/projects/bhsv/sdeep/wedge_duct")
FLAT = Path("/work/nvme/bhsv/sdeep/WedgeDuct_raw")       # <fid>/<id>.vtu -> RAW/<fid>/<id>/volume.vtu
PHYS = ("pressure", "temperature", "velocity_magnitude")
ND = ("pressure_nd", "temperature_nd", "velocity_magnitude_nd")
NAMES = {"Static_Pressure": "pressure", "Static_Temperature": "temperature", "Velocity_Magnitude": "velocity_magnitude"}
CSV_COLS = {"T0": "T0", "P0": "P0", "Ts": "Ts", "Ps": "Ps", "M": "M", "Alt": "altitude_km"}

# Duct outline (m), checked on LF 0001, HF 0001 and HF 0100: the same corners at both fidelities.
X_IN, X_OUT, Y_TOP = -0.06, 0.89544, 0.15209
FLOOR = [(-0.06, 0.0), (0.0, 0.0), (0.29544, 0.05209), (0.89544, 0.05209)]
Z_HALF = 0.00326
WALL_T, SPACING = 0.004, 0.005


def all_ids(raw: Path = RAW) -> list[str]:
    with open(raw / "samples.csv", newline="") as f:
        ids = [r["sample_id"] for r in csv.DictReader(f)]
    return sorted(i for i in ids if (raw / "LF" / i / "volume.vtu").exists() and (raw / "HF" / i / "volume.vtu").exists())


def link_raw(fid: str, raw: Path = RAW, flat: Path = FLAT) -> Path:
    out = flat / fid
    out.mkdir(parents=True, exist_ok=True)
    for i in all_ids(raw):
        link = out / f"{i}.vtu"
        if not link.exists():
            link.symlink_to(raw / fid / i / "volume.vtu")
    return out


def make_split(raw: Path = RAW, train: float = 0.7, val: float = 0.15, seed: int = 42) -> dict[str, str]:
    ids = all_ids(raw)
    rng = random.Random(seed)
    rng.shuffle(ids)
    a, b = int(round(train * len(ids))), int(round(val * len(ids)))
    return {i: "train" for i in ids[:a]} | {i: "val" for i in ids[a:a + b]} | {i: "test" for i in ids[a + b:]}


def _resample(poly: list[tuple[float, float]], spacing: float) -> list[tuple[float, float]]:
    """Points along an open polyline, every ``spacing`` or closer, corners kept."""
    out = [poly[0]]
    for (x0, y0), (x1, y1) in zip(poly[:-1], poly[1:]):
        n = max(1, int(np.ceil(np.hypot(x1 - x0, y1 - y0) / spacing)))
        out += [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) for t in np.arange(1, n + 1) / n]
    return out


def write_duct_stl(out: Path) -> Path:
    """Ramp body + top plate, closed, metres."""
    import pyvista as pv

    def body(ring):
        ring = np.column_stack([np.asarray(ring), np.full(len(ring), -Z_HALF)])
        poly = pv.PolyData(ring, faces=np.r_[len(ring), np.arange(len(ring))])
        b = poly.triangulate().extrude((0.0, 0.0, 2 * Z_HALF), capping=True).triangulate().clean()
        if b.n_open_edges:
            raise RuntimeError(f"duct body not closed ({b.n_open_edges} open edges)")
        return b

    floor = _resample(FLOOR, SPACING)                                       # wetted, inlet -> outlet
    lower = floor + [(X_OUT, -WALL_T), (X_IN, -WALL_T)]
    top = _resample([(X_OUT, Y_TOP), (X_IN, Y_TOP)], SPACING)              # wetted, outlet -> inlet
    upper = top + [(X_IN, Y_TOP + WALL_T), (X_OUT, Y_TOP + WALL_T)]
    duct = (body(lower) + body(upper)).compute_normals(auto_orient_normals=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    duct.save(out)
    return out


class WedgeDuctMF(FluentSimSource):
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
    return WedgeDuctMF(
        vtu_dir=link_raw(fid, raw), stl_path=stl, global_csv=raw / "samples.csv",
        csv_columns=CSV_COLS, field_names=NAMES, stl_scale=1.0,        # STL already in metres
        index_col="sample_id", valid_col=None, interior=interior,
        surface_normal=[0.0, -1.0, 0.0], surface_normal_tol_deg=5.0, surface_feature_angle_deg=45.0,
    )
