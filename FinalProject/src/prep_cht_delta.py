"""CHT correction (delta) stores: copy of the LF_n50 split where interior/point_data/temperature holds
dT = T_LF - T_XLF, with T_XLF the same run's XLF solution interpolated to the LF cell centres
with a global thin-plate-spline RBF through the 884 XLF cell centres (linear interpolation + nearest fill was 2x worse). Writes CHT_DM/LF_delta_n50/{train,val,test}
and base.npz (per run: T_XLF at the LF cells, T_LF, LF cell centres) for evaluation. Run in the container."""
import glob, json, os, shutil, numpy as np, zarr
from scipy.interpolate import RBFInterpolator
SRC = "/work/nvme/bhsv/sdeep/CHT_DM/LF_n50"; OUT = "/work/nvme/bhsv/sdeep/CHT_DM/LF_delta_n50"
os.makedirs(OUT, exist_ok=True); shutil.copy(f"{SRC}/split.json", OUT)
xl = {os.path.basename(p).replace("cht_xlf_", "").replace(".zarr", ""): p for p in glob.glob("/work/nvme/bhsv/sdeep/CHT_DM/XLF/*/cht_xlf_sample_*.zarr")}
base, stats = {}, []
for split in ("train", "val", "test"):
    os.makedirs(f"{OUT}/{split}", exist_ok=True)
    for s in sorted(glob.glob(f"{SRC}/{split}/*.zarr")):
        name = os.path.basename(s); sid = name.replace("cht_lf_", "").replace(".zarr", ""); dst = f"{OUT}/{split}/{name}"
        if not os.path.exists(dst): shutil.copytree(os.path.realpath(s), dst)
        g = zarr.open_group(os.path.realpath(s), mode="r"); p = g["interior/points"][:].astype(np.float64); tl = g["interior/point_data/temperature"][:].astype(np.float64)
        h = zarr.open_group(xl[sid], mode="r"); px = h["interior/points"][:].astype(np.float64); tx = h["interior/point_data/temperature"][:].astype(np.float64)
        ti = RBFInterpolator(px * 1e3, tx, kernel="thin_plate_spline", degree=1)(p * 1e3); out = np.zeros(len(p), bool)
        d = (tl - ti).astype(np.float32)
        z = zarr.open_group(dst, mode="r+"); z["interior/point_data/temperature"][:] = d
        assert np.allclose(zarr.open_group(dst, mode="r")["interior/point_data/temperature"][:], d)
        base[sid] = np.stack([ti, tl]).astype(np.float32); base[sid + "_xyz"] = p.astype(np.float32)
        stats.append((split, sid, float(np.sqrt(np.mean((ti - tl) ** 2))), float(out.mean()), float(d.mean()), float(np.abs(d).max())))
np.savez_compressed(f"{OUT}/base.npz", **base)
a = np.array([r[2:] for r in stats])
print(len(stats), "runs; XLF-interp vs LF RMSE median/max", np.median(a[:, 0]), a[:, 0].max(), "| outside hull", a[:, 1].mean(), "| dT mean", a[:, 2].mean(), "| max|dT|", a[:, 3].max())
json.dump(stats, open(f"{OUT}/prep_stats.json", "w"))
