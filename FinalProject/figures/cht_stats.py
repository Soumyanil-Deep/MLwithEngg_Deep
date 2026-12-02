"""Statistics and figures for the CHT dataset report (solid only). Run in the container:
    python cht_stats.py      -> cht_stats.json, fig_*.png/pdf in this folder"""
import csv, json, math, numpy as np, pyvista as pv, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
R = "/projects/bhsv/sdeep/CHT_dataset"; OUT = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/figures"
P = {r["sample_id"]: r for r in csv.DictReader(open(f"{R}/parameters.csv"))}
def cc(m):   # vertex-mean cell centres (VTK's cell_centers() is wrong for these polyhedral cells)
    conn, off = np.asarray(m.cell_connectivity), np.asarray(m.offset); n = np.diff(off)
    out = np.zeros((m.n_cells, 3)); np.add.at(out, np.repeat(np.arange(m.n_cells), n), np.asarray(m.points)[conn]); return out / n[:, None]
res = {"fid": {}}
rows = {F: {r["sample_id"]: r for r in csv.DictReader(open(f"{R}/{F}/{F}_results.csv"))} for F in ("LF", "XLF")}
for F in ("LF", "XLF"):
    rr = list(rows[F].values()); g = lambda k: np.array([float(r[k]) for r in rr])
    so = pv.read(f"{R}/{F}/volume_data/sample_0000_solid.vtu")
    v = np.asarray(so.compute_cell_sizes(length=False, area=False, volume=True).cell_data["Volume"])
    surf = so.extract_surface(algorithm="dataset_surface")
    res["fid"][F] = {"n": len(rr), "status": sorted(set(r["status"] for r in rr)), "points": so.n_points, "cells": so.n_cells,
        "celltypes": [int(c) for c in np.unique(so.celltypes)], "cell_vol_um3": [float(v.min() * 1e18) / 1e9, float(v.max() * 1e18) / 1e9],
        "volume_mm3": float(v.sum() * 1e9), "surface_points": surf.n_points,
        "bounds_mm": [round(float(b) * 1000, 3) for b in so.bounds],
        **{k: [float(g(k).min()), float(np.median(g(k))), float(g(k).max())] for k in ("steps", "final_dT_K", "T_min_K", "T_max_K", "TC1_K", "TC2_K", "TC3_K", "Q_interface_W", "imbalance_pct")}}
mb = pv.read(f"{R}/LF/surface_data/sample_0000/sample_0000_solid.vtm")
res["faces_mm"] = {n: [round(float(b) * 1000, 2) for b in mb[i].bounds] for i, n in enumerate(mb.keys())}
res["params"] = {k: [float(min(float(r[k]) for r in P.values())), float(max(float(r[k]) for r in P.values()))] for k in ("kxx", "kyy", "kzz", "a", "beta", "h_side", "h_back")}
# XLF vs LF on the shared ids: XLF cell temperature at the LF centroids (nearest XLF centroid)
lf0 = pv.read(f"{R}/LF/volume_data/sample_0000_solid.vtu"); xl0 = pv.read(f"{R}/XLF/volume_data/sample_0000_solid.vtu")
cl, cx = cc(lf0), cc(xl0); nn = cKDTree(cx).query(cl)[1]
gap = []
for sid in sorted(set(rows["LF"]) & set(rows["XLF"])):
    tl = np.asarray(pv.read(f"{R}/LF/volume_data/{sid}_solid.vtu").cell_data["temperature_K"], float)
    tx = np.asarray(pv.read(f"{R}/XLF/volume_data/{sid}_solid.vtu").cell_data["temperature_K"], float)[nn]
    d = tx - tl; rise = tl - 300.0
    gap.append([float(np.sqrt(np.mean(d ** 2))), float(np.abs(d).max()), float(d.mean()), float(np.linalg.norm(d) / np.linalg.norm(rise)),
                float(tl.max() - tl.min())] + [float(rows["XLF"][sid][f"TC{k}_K"]) - float(rows["LF"][sid][f"TC{k}_K"]) for k in (1, 2, 3)])
gap = np.array(gap)
res["xlf_vs_lf"] = {"n": len(gap), **{k: [float(np.min(gap[:, j])), float(np.median(gap[:, j])), float(np.max(gap[:, j]))]
                    for j, k in enumerate(["rmse_K", "maxabs_K", "bias_K", "rel_rise", "lf_range_K", "dTC1_K", "dTC2_K", "dTC3_K"])}}
json.dump(res, open(f"{OUT}/cht_stats.json", "w"), indent=1)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
# Fig A: solid temperature of one run on the x-y cross-section (middle z cell layer), LF and XLF
sid = "sample_0001"
fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.3))
fig.subplots_adjust(hspace=0.55)
vmin, vmax = 340, 860
for ax, F in zip(axs, ("LF", "XLF")):
    m = pv.read(f"{R}/{F}/volume_data/{sid}_solid.vtu"); c = cc(m) * 1000; T = np.asarray(m.cell_data["temperature_K"])
    zs = np.unique(np.round(c[:, 2], 3)); z0 = zs[len(zs) // 2]; s_ = np.abs(c[:, 2] - z0) < 1e-3
    sc = ax.scatter(c[s_, 0], c[s_, 1], c=T[s_], s=16 if F == "LF" else 70, marker="s", cmap="inferno", vmin=vmin, vmax=vmax, lw=0)
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 38.6); ax.set_ylim(-0.3, 6.3); ax.set_ylabel("y (mm)")
    ax.set_title(f"{F}: {m.n_cells:,} cells, {len(zs)} layers in z; cell centres of the layer at z = {z0:.1f} mm", fontsize=8.5, loc="left")
axs[1].set_xlabel("x (mm)")
fig.colorbar(sc, ax=axs, label="Solid temperature (K)", shrink=0.9)
for e in ("png", "pdf"): fig.savefig(f"{OUT}/fig_cht_fields.{e}", dpi=250)
plt.close(fig)
# Fig B: parameter distributions (all 500 parameter sets; LF ids marked)
keys = ["kxx", "kyy", "kzz", "a", "beta", "h_side", "h_back"]; lfids = set(rows["LF"])
fig, axs = plt.subplots(1, 7, figsize=(7.2, 1.6), sharey=True)
for ax, k in zip(axs, keys):
    x = np.array([float(P[i][k]) for i in sorted(P)]); xl = np.array([float(P[i][k]) for i in sorted(P) if i in lfids])
    if k.startswith("h_"): x, xl = np.log10(x), np.log10(xl)
    bins = np.linspace(x.min(), x.max(), 15)
    ax.hist(x, bins=bins, color="#9cc3ee", label="XLF (500)"); ax.hist(xl, bins=bins, color="#1f5fae", label="LF (254)")
    ax.set_title(("log₁₀ " if k.startswith("h_") else "") + k, fontsize=8); ax.tick_params(labelsize=6.5)
axs[0].set_ylabel("runs"); axs[-1].legend(fontsize=6.5, frameon=False, loc="upper right")
for e in ("png", "pdf"): fig.savefig(f"{OUT}/fig_cht_params.{e}", dpi=250)
plt.close(fig)
print(json.dumps(res, indent=1)[:3000])
