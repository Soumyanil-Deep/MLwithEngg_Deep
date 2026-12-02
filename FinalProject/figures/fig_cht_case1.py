"""Case 1 (CHT solid, XLF -> LF) report figures:
  cht2_data.png      XLF vs LF on one run (mid-depth section) and the XLF-LF gap over all 254 runs
  cht2_pca.png       PCA of the 254 LF temperature fields and what drives the leading modes
  cht2_methods.png   test error of every approach, and fine-tuning error against the number of LF training runs
  cht2_training.png  training curves: XLF pre-training (stage 1) and the correction model
Inputs: base.npz from src/prep_cht_delta.py (per run: XLF thin-plate-spline interpolated to the LF cells, and the LF
truth), the parameter table, the evaluation JSON in results/metrics, and the runs' TensorBoard logs.
Run inside the PhysicsNeMo container (needs numpy, scipy, matplotlib, tensorboard)."""
import glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.tri as mtri
from scipy.stats import spearmanr

ROOT = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject"
OUT, MET = f"{ROOT}/results/figures", f"{ROOT}/results/metrics"
RUNS = "/work/nvme/bhsv/sdeep/Runs/Domino"
base = np.load("/work/nvme/bhsv/sdeep/CHT_DM/LF_delta_n50/base.npz")
par = pd.read_csv(f"{ROOT}/data/parameters/cht_parameters.csv").set_index("sample_id")
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
B, O, G, D = "#1f5bb5", "#e8692b", "#9aa3ad", "#15233F"

sids = sorted(k for k in base.files if not k.endswith("_xyz"))
xyz0 = base[sids[0] + "_xyz"].astype(float)
# runs list the same LF cells in different orders: put every run in the order of the first, matched by coordinates
from scipy.spatial import cKDTree
def ordered(s):
    dist, j = cKDTree(base[s + "_xyz"].astype(float)).query(xyz0); assert dist.max() < 1e-7
    return base[s][:, j].astype(float)
F = np.stack([ordered(s) for s in sids])
TX, TL = F[:, 0], F[:, 1]                                      # XLF interpolated to the LF cells; LF truth
gap = np.sqrt(((TX - TL) ** 2).mean(1)); dmean = (TL - TX).mean(1)
stats = dict(n=len(sids), T_range=[TL.min(), TL.max()], gap_rmse_median=np.median(gap), gap_rmse_max=gap.max(),
             dT_mean_median=np.median(dmean), dT_range=[(TL - TX).min(), (TL - TX).max()])


def section(xyz):
    """Mid-depth (z) layer of cell centres, triangulated; thickness (y) stretched 2.5x for legibility."""
    z = np.round(xyz[:, 2] * 1e4); lev = np.unique(z); k = z == lev[len(lev) // 2]
    x, y = xyz[k, 0] * 1e3, xyz[k, 1] * 1e3 * 2.5; t = mtri.Triangulation(x, y); c = t.triangles
    L = np.max(np.hypot(x[c] - np.roll(x[c], 1, 1), y[c] - np.roll(y[c], 1, 1)), 1); t.set_mask(L > 2.5)
    return k, t


# ---------- cht2_data.png
k, tri = section(xyz0)
i = int(np.argsort(gap)[len(gap) // 2]); s = sids[i]
fig = plt.figure(figsize=(13, 6.6)); gs = fig.add_gridspec(2, 3, height_ratios=[.62, 1], hspace=.38, wspace=.3)
lo, hi = min(TL[i].min(), TX[i].min()), max(TL[i].max(), TX[i].max())
for c, (v, ttl, cm, vr) in enumerate([(TX[i], "XLF (884 cells), on the LF cells", "inferno", (lo, hi)),
                                      (TL[i], "LF (6,896 cells)", "inferno", (lo, hi)),
                                      (TL[i] - TX[i], "ΔT = T_LF − T_XLF", "RdBu_r", None)]):
    a = fig.add_subplot(gs[0, c])
    if vr is None: m = np.abs(v[k]).max(); vr = (-m, m)
    h = a.tripcolor(tri, v[k], shading="gouraud", cmap=cm, vmin=vr[0], vmax=vr[1]); a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
    a.set_title(ttl, fontsize=12); fig.colorbar(h, ax=a, orientation="horizontal", pad=.05, shrink=.9).set_label("K")
fig.text(.5, .93, f"Run {s} (median XLF–LF gap): mid-depth section, flow from the left, thickness stretched 2.5×",
         ha="center", fontsize=12.5)
a = fig.add_subplot(gs[1, 0]); a.hist(gap, bins=30, color=B); a.axvline(np.median(gap), color=D, ls="--")
a.set_xlabel("XLF–LF RMSE per run (K)"); a.set_ylabel("runs"); a.set_title("Gap over 254 runs", fontsize=12)
for c, (col, lab) in enumerate([("kyy", "k_yy (through-thickness)"), ("h_side", "h_side (W/m²K)")]):
    a = fig.add_subplot(gs[1, c + 1]); x = par.loc[sids, col].values
    a.scatter(x, gap, s=12, color=B, alpha=.7); a.set_xlabel(lab); a.set_ylabel("XLF–LF RMSE (K)")
    if col.startswith("h"): a.set_xscale("log")
    a.set_title(f"Spearman ρ = {spearmanr(x, gap)[0]:+.2f}", fontsize=12)
fig.savefig(f"{OUT}/cht2_data.png", dpi=180, bbox_inches="tight"); plt.close(fig)

# ---------- cht2_pca.png
X = TL - TL.mean(0); U, S, Vt = np.linalg.svd(X, full_matrices=False); ev = S ** 2 / (S ** 2).sum()
sc = U[:, :3] * S[:3]
inputs = ["kxx", "kyy", "kzz", "a", "beta", "h_side", "h_back"]
rho = {f"PC{j+1}": {c: spearmanr(par.loc[sids, c].values, sc[:, j])[0] for c in inputs} for j in range(3)}
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].bar(np.arange(1, 9), ev[:8] * 100, color=B); ax[0].plot(np.arange(1, 9), np.cumsum(ev[:8]) * 100, "o-", color=O)
ax[0].set_xlabel("component"); ax[0].set_ylabel("variance explained (%)"); ax[0].set_ylim(0, 102)
ax[0].set_title("Explained variance (bars), cumulative (line)", fontsize=11.5)
for a, col, lab in ((ax[1], "h_back", "log10 h_back"), (ax[2], "kyy", "k_yy")):
    v = par.loc[sids, col].values; v = np.log10(v) if col.startswith("h") else v
    h = a.scatter(sc[:, 0], sc[:, 1], c=v, s=14, cmap="viridis"); fig.colorbar(h, ax=a).set_label(lab)
    a.set_xlabel(f"PC1 score ({ev[0]*100:.1f} %)"); a.set_ylabel(f"PC2 score ({ev[1]*100:.1f} %)")
fig.tight_layout(); fig.savefig(f"{OUT}/cht2_pca.png", dpi=180); plt.close(fig)
stats.update(pca_ev=[float(e) for e in ev[:5]], pca_rho=rho)

# ---------- cht2_methods.png
d = json.load(open(f"{MET}/cht_delta_eval.json")); su = json.load(open(f"{MET}/cht_surrogate_eval.json"))["summary"]
# fine-tuned / LF-only rows come from cht_eval.py on the Empire AI runs (scripts/empireai/README_cht_package.md)
M = [("Simulated XLF + learned ΔT\n(correction)", d["delta"]["test194"]["rmse_K"]["median"], d["delta"]["test194"]["rmse_K"]["max"], O),
     ("Predicted XLF + learned ΔT\n(surrogate)", su["surrogate_tps"]["test194"]["rmse_median"], su["surrogate_tps"]["test194"]["rmse_max"], O),
     ("XLF pre-trained,\nLF fine-tuned", 2.66, 21.3, B), ("LF only\n(random start)", 5.37, 29.3, D),
     ("Simulated XLF alone\n(interpolated)", d["xlf_interp"]["test194"]["rmse_K"]["median"], d["xlf_interp"]["test194"]["rmse_K"]["max"], G)]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
y = np.arange(len(M))[::-1]
for yy, (lab, med, mx, c) in zip(y, M):
    ax[0].barh(yy, med, color=c, height=.6); ax[0].scatter(mx, yy, marker="D", color="white", edgecolor="k", zorder=3, s=36)
    ax[0].text(max(med, mx) + .6, yy, f"{med:.2f} K  (worst {mx:.1f})", va="center", fontsize=11)
ax[0].set_yticks(y); ax[0].set_yticklabels([m[0] for m in M], fontsize=11); ax[0].set_xlim(0, 40)
ax[0].set_xlabel("RMSE per run (K): bar = median, ◇ = worst of 194 test runs")
n = [8, 15, 20, 50]; ft = [5.46, 3.71, 3.24, 2.66]
ax[1].plot(n, ft, "o-", color=B, label="XLF pre-trained, LF fine-tuned")
ax[1].scatter([50], [5.37], color=D, marker="s", s=50, zorder=3, label="LF only (random start)")
ax[1].scatter([50], [M[0][1]], color=O, marker="^", s=60, zorder=3, label="Simulated XLF + learned ΔT")
ax[1].set_xlabel("LF training runs"); ax[1].set_ylabel("median RMSE, 194 test runs (K)"); ax[1].set_xticks(n)
ax[1].set_ylim(0, 6.2); ax[1].legend(frameon=False, fontsize=10.5, loc="upper center", bbox_to_anchor=(.5, 1.0))
fig.tight_layout(); fig.savefig(f"{OUT}/cht2_methods.png", dpi=180); plt.close(fig)

# ---------- cht2_training.png
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
def curve(run, tag):
    ep = {}
    for f in sorted(glob.glob(f"{RUNS}/{run}/{tag}/events.*")):
        acc = EventAccumulator(f); acc.Reload()
        for t in acc.Tags()["scalars"]:
            for e in acc.Scalars(t): ep[e.step] = e.value            # a resumed piece overwrites the same epochs
    s = sorted(ep); return np.array(s), np.array([ep[i] for i in s])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a, run, ttl in ((ax[0], "cht_xlf_s42", "Stage 1: XLF pre-training (350 XLF runs)"),
                    (ax[1], "cht_lf_delta_n50_s42", "Correction model: ΔT on 50 LF runs")):
    for tag, c, lab in (("Loss_epoch_train", B, "train"), ("Loss_epoch_val", O, "validation")):
        x, v = curve(run, tag); a.semilogy(x, v, color=c, label=lab, lw=1.3)
    a.set_xlabel("epoch"); a.set_ylabel("loss (normalised MSE)"); a.set_title(ttl, fontsize=12); a.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/cht2_training.png", dpi=180); plt.close(fig)

json.dump(stats, open(f"{MET}/cht_case1_figs.json", "w"), indent=1, default=float)
print(json.dumps(stats, indent=1, default=float))
