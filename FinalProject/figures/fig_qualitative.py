"""Qualitative results, one figure per dataset: true high-fidelity field | cheap solution interpolated onto it | prediction,
for the runs whose error is closest to the mean, closest to the median, and the worst. Writes figures/qual_*.png."""
import glob, json, os, numpy as np, pandas as pd, pyvista as pv, zarr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.tri as mtri
from scipy.spatial import cKDTree
from scipy.interpolate import griddata
OUT = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/figures"
plt.rcParams.update({"font.size": 12})

def pick(err):
    """err: dict id -> error. Returns [(label, id)] for closest-to-mean, closest-to-median, worst (distinct)."""
    ids = sorted(err, key=err.get); v = np.array([err[i] for i in ids]); used = set(); out = []
    worst = ids[-1]; used.add(worst)
    for lab, target in (("closest to mean", v.mean()), ("closest to median", np.median(v))):
        cand = sorted((i for i in ids if i not in used), key=lambda i: abs(err[i] - target))[0]; used.add(cand); out.append((lab, cand))
    out.append(("worst", worst)); return out

def grid(rows, title_cols, fname, unit, fmt_err, aspect="equal", cmap="inferno", xlabel="", ylabel=""):
    fig, ax = plt.subplots(3, 3, figsize=(15, 3.0 * 3 if aspect == "equal" else 8.4), squeeze=False)
    for r, row in enumerate(rows):
        vals = [p["v"] for p in row["panels"]]; lo = min(np.nanmin(v) for v in vals); hi = max(np.nanmax(v) for v in vals)
        for c, p in enumerate(row["panels"]):
            a = ax[r, c]; h = p["draw"](a, p["v"], lo, hi, cmap)
            a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
            if aspect != "auto": a.set_aspect(aspect)
            if r == 0: a.set_title(title_cols[c], fontsize=13, fontweight="bold")
            if p.get("err") is not None:
                a.text(0.98, 0.04, fmt_err(p["err"]), transform=a.transAxes, ha="right", va="bottom", fontsize=11.5, bbox=dict(fc="white", ec="none", alpha=.85, pad=2))
            if c == 0: a.text(-0.03, 0.5, row["label"], transform=a.transAxes, ha="right", va="center", fontsize=12, rotation=90)
        cb = fig.colorbar(h, ax=ax[r, :].tolist(), shrink=.85, pad=.01); cb.set_label(unit)
    fig.savefig(f"{OUT}/{fname}", dpi=180, bbox_inches="tight"); plt.close(fig)

def xzmap_draw(xyz):
    x, z = xyz[:, 0], np.round(xyz[:, 2] * 1e6); lev = np.unique(z); zi = np.searchsorted(lev, z)
    nx = 76; xi = np.clip(((x - x.min()) / np.ptp(x) * nx).astype(int), 0, nx - 1)
    def binned(v):
        s = np.zeros((len(lev), nx)); n = np.zeros_like(s); np.add.at(s, (zi, xi), v); np.add.at(n, (zi, xi), 1); return s / np.maximum(n, 1)
    ext = [0, np.ptp(x) * 1e3, 0, np.ptp(xyz[:, 2]) * 1e3]
    return lambda a, v, lo, hi, cm: a.imshow(binned(v), origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi, aspect="auto")

# ---------------- old CHT: 4 held-out HF runs (2 validation + 2 test), LF pre-trained + HF fine-tuned
FT = "/work/nvme/bhsv/sdeep/Checkpoints/Domino/hf_ft_n1_lr3e-5_i"; ZD = "/work/nvme/bhsv/sdeep/SolidThermal_Delta/ZarrData"
runs = {}
for split, sub in (("val", "eval_val"), ("test", "eval_test")):
    for v in sorted(glob.glob(f"{FT}/{sub}/vtu/delta_*.vtu")):
        rid = int(os.path.basename(v)[6:10]); m = pv.read(v); xyz = np.asarray(m.points, float)
        g = zarr.open_group(f"{ZD}/{split}/delta_{rid:04d}.zarr", mode="r"); zc = np.asarray(g["volume_mesh_centers"][:], float)
        vf = np.asarray(g["volume_fields"][:], float); j = cKDTree(zc).query(xyz)[1]
        runs[rid] = dict(xyz=xyz, hf=np.asarray(m["temperature_hf_true"], float), pred=np.asarray(m["temperature_hf_pred"], float), lf=vf[j, 1], split=split)
        assert np.abs(vf[j, 2] - runs[rid]["hf"]).max() < 1e-2
err = {r: float(np.abs(d["pred"] - d["hf"]).mean()) for r, d in runs.items()}
print("old CHT MAE", {k: round(v, 2) for k, v in err.items()})
rows = []
for lab, rid in pick(err):
    d = runs[rid]; dr = xzmap_draw(d["xyz"])
    rows.append(dict(label=f"{lab}\nrun {rid} ({d['split']})", panels=[dict(v=d["hf"], draw=dr), dict(v=d["lf"], draw=dr, err=np.abs(d["lf"] - d["hf"]).mean()), dict(v=d["pred"], draw=dr, err=err[rid])]))
grid(rows, ["True HF", "LF interpolated onto HF", "Prediction (fine-tuned)"], "qual_cht_old.png", "temperature [K]", lambda e: f"MAE {e:.1f} K", aspect="auto")
json_out = {"cht_old": {str(k): v for k, v in err.items()}}

# ---------------- new CHT: 194 LF test runs, XLF + learned dT
R = "/work/nvme/bhsv/sdeep/Runs/Domino/cht_lf_delta_n50_s42"; base = np.load("/work/nvme/bhsv/sdeep/CHT_DM/LF_delta_n50/base.npz")
ev = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/cht_delta_eval.json"))["per_run"]
err = {k: v["rmse_K"] for k, v in ev.items()}
def yslice(xyz):
    z = np.round(xyz[:, 2] * 1e4); lev = np.unique(z); k = z == lev[len(lev) // 2]
    x, y = xyz[k, 0] * 1e3, xyz[k, 1] * 1e3 * 2.5; t = mtri.Triangulation(x, y); c = t.triangles
    L = np.max(np.hypot(x[c] - np.roll(x[c], 1, 1), y[c] - np.roll(y[c], 1, 1)), 1); t.set_mask(L > 2.5)
    def draw(a, v, lo, hi, cm):
        return a.tripcolor(t, v[k], shading="gouraud", cmap=cm, vmin=lo, vmax=hi)
    return draw
rows = []
for lab, sid in pick(err):
    v = glob.glob(f"{R}/inference/*{sid}*_volume.vtu")[0]; m = pv.read(v); xyz = np.asarray(m.points, float)
    ti, tl = base[sid].astype(float); j = cKDTree(base[sid + "_xyz"].astype(float)).query(xyz)[1]; ti, tl = ti[j], tl[j]
    pred = ti + np.asarray(m["temperature_pred"], float); dr = yslice(xyz)
    rows.append(dict(label=f"{lab}\n{sid}", panels=[dict(v=tl, draw=dr), dict(v=ti, draw=dr, err=np.sqrt(np.mean((ti - tl) ** 2))), dict(v=pred, draw=dr, err=err[sid])]))
grid(rows, ["True LF", "XLF interpolated onto LF", "Prediction (XLF + ΔT)"], "qual_cht_new.png", "temperature [K]", lambda e: f"RMSE {e:.2f} K", aspect="equal")
json_out["cht_new"] = {k: err[k] for k in [r for _, r in pick(err)]}

# ---------------- rounded wedge: 71 unseen HF test runs, LF + 100 HF (continued), temperature T/T0
RUN = "/work/nvme/bhsv/sdeep/Runs/Domino/rw_hf_mixw_n100_c1e5"
cache = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/hf_size_runs.json"))["m100c"]
clean = [int(i) for i in json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n20/split.json"))["clean71"]]
err = {i: cache[str(i)]["temperature_nd"][0] for i in clean if str(i) in cache and os.path.exists(f"/projects/bhsv/sdeep/Rounded_Wedge/LF_vtu/{i:04d}.vtu")}
print("wedge test runs with an LF solution:", len(err))
lfp = pd.read_csv("/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_LF.csv").set_index("ID")
rows = []
for lab, rid in pick(err):
    m = pv.read(f"{RUN}/inference/rw_hf_{rid:04d}_volume.vtu"); p = np.asarray(m.points); k = np.isclose(p[:, 0], p[:, 0].min(), atol=1e-6)
    y, z = p[k, 1] * 1e3, p[k, 2] * 1e3; tri = mtri.Triangulation(y, z); c = tri.triangles
    L = np.max(np.hypot(y[c] - np.roll(y[c], 1, 1), z[c] - np.roll(z[c], 1, 1)), 1); tri.set_mask(L > 1.5)
    true = np.asarray(m["temperature_nd_true"], float)[k]; pred = np.asarray(m["temperature_nd_pred"], float)[k]
    lm = pv.read(f"/projects/bhsv/sdeep/Rounded_Wedge/LF_vtu/{rid:04d}.vtu")
    lm = lm if "Static_Temperature" in lm.point_data else lm.cell_data_to_point_data()
    lp = np.asarray(lm.points); kk = np.isclose(lp[:, 0], lp[:, 0].min(), atol=1e-6)
    tlf = np.asarray(lm.point_data["Static_Temperature"], float)[kk] / float(lfp.loc[rid, "T0"])
    li = griddata(lp[kk][:, 1:] * 1e3, tlf, np.c_[y, z], method="linear"); nanm = np.isnan(li)
    if nanm.any(): li[nanm] = griddata(lp[kk][:, 1:] * 1e3, tlf, np.c_[y, z][nanm], method="nearest")
    rel = lambda a: float(np.linalg.norm(a - true) / np.linalg.norm(true) * 100)
    draw = (lambda t: (lambda a, v, lo, hi, cm: a.tripcolor(t, v, shading="gouraud", cmap=cm, vmin=lo, vmax=hi)))(tri)
    M = float(lfp.loc[rid, "M"])
    rows.append(dict(label=f"{lab}\nrun {rid}, Mach {M:.1f}", panels=[dict(v=true, draw=draw), dict(v=li, draw=draw, err=rel(li)), dict(v=pred, draw=draw, err=rel(pred))]))
grid(rows, ["True HF", "LF interpolated onto HF", "Prediction (LF + 100 HF)"], "qual_rw.png", "temperature T / T0", lambda e: f"rel. L2 {e:.2f} %", aspect="equal")
json_out["rw"] = {str(r): err[r] for _, r in pick(err)}
print(json.dumps(json_out, indent=1))
