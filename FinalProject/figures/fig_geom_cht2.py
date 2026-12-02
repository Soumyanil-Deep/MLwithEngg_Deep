import numpy as np, pyvista as pv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
D, O, B, G = "#15233F", "#e8692b", "#1f5bb5", "#9aa3ad"
def face_edges(path):
    m = pv.read(path); s = m.extract_surface(algorithm="dataset_surface"); P = s.points * 1e3
    segs = []
    for i in range(s.n_cells):
        ids = s.get_cell(i).point_ids; q = P[ids]
        if np.all(np.abs(q[:, 2]) < 1e-6):
            segs += [[q[k, :2], q[(k + 1) % len(q), :2]] for k in range(len(q))]
    return m, LineCollection(segs, lw=.5, color=G)
def dim(ax, p1, p2, t, off=(0, 0), rot=0, c=D):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="<->", color=c, lw=1.2, shrinkA=0, shrinkB=0))
    ax.text((p1[0]+p2[0])/2+off[0], (p1[1]+p2[1])/2+off[1], t, ha="center", va="center", color=c, fontsize=11.5, rotation=rot, bbox=dict(fc="white", ec="none", pad=1.2))
fig, ax = plt.subplots(2, 1, figsize=(12, 6.2))
for a, F in zip(ax, ("XLF", "LF")):
    m, lc = face_edges(f"/projects/bhsv/sdeep/CHT_dataset/{F}/volume_data/sample_0000_solid.vtu")
    a.add_collection(lc); a.set_xlim(-3, 44); a.set_ylim(-3.2, 9.5); a.set_aspect("equal"); a.set_yticks([0, 3, 6]); a.set_ylabel("y [mm]")
    a.set_title(f"{F} mesh: {m.n_cells:,} cells, {m.n_points:,} vertices (face z = 0)", loc="left", fontsize=12.5)
    dim(a, (0, -2), (38.1, -2), "38.1 mm"); dim(a, (40, 0), (40, 6), "6 mm", off=(2.2, 0))
    if F == "XLF":
        a.annotate("", xy=(6, 7.2), xytext=(-2.5, 7.2), arrowprops=dict(arrowstyle="-|>", color=B, lw=2.2), annotation_clip=False)
        a.text(-2.5, 8.2, "Mach 4.64 gas, T0 850 K", color=B, fontsize=11)
        a.text(14, 7.6, "fluid interface (curved top)", color=O, fontsize=11)
ax[1].set_xlabel("x [mm]   (extruded 22.5 mm in z; convective cooling on the back face x = 38.1 mm (h_back) and side z = 22.5 mm (h_side))")
fig.tight_layout(); fig.savefig("figures/geom_cht2.png", dpi=200, bbox_inches="tight")
