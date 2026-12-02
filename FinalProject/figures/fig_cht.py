"""CHT solid (old dataset): figures and numbers for N1 -> HF fine-tuning vs the Delta (correction) and direct HF models.
usage: python fig_cht.py <ft_ckpt_dir> [<ft_ckpt_dir2> ...] <out_dir>"""
import sys, re, json, glob, numpy as np, pandas as pd, pyvista as pv, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
*FT, OUT = sys.argv[1:]
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
B, O, G, D = "#1f5bb5", "#e8692b", "#9aa3ad", "#15233F"
LBL = {"N3: direct HF": "Direct HF (random start)", "N2: ΔT, LF field input": "ΔT correction, LF field as input", "N2a: ΔT": "ΔT correction", "FT: LF-pre-trained N1, fine-tuned": "LF pre-trained + HF fine-tuned"}
PP = "/projects/bhsv/sdeep/ProjectProgress4_Results"
pr = np.load(f"{PP}/predictions.npz")
T4 = pd.read_csv(f"{PP}/tables/T4_HF_test_metrics.csv").set_index("Method")
RUNS = (197, 419)

def metr(pred, true):
    e = pred - true
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e**2).mean())), MAX=float(np.abs(e).max()),
                R2=float(1 - (e**2).sum() / ((true - true.mean())**2).sum()))

true = {r: pr[f"hf_true_{r}"] for r in RUNS}
xyz = {r: pr[f"hf_xyz_{r}"] for r in RUNS}
preds = {"LF only (interpolated)": {r: pr[f"lf_{r}"] for r in RUNS},
         "N3: direct HF": {r: pr[f"N3_pred_{r}"] for r in RUNS},
         "N2: ΔT, LF field input": {r: pr[f"N2_pred_{r}"] for r in RUNS},
         "N2a: ΔT": {r: pr[f"N2a_pred_{r}"] for r in RUNS}}
ftnames = {}
for d in FT:
    lr = re.search(r"lr([0-9e\-]+)", d).group(1)
    name = "FT: LF-pre-trained N1, fine-tuned"; ftnames[name] = d; preds[name] = {}
    for r in RUNS:
        m = pv.read(f"{d}/eval_test/vtu/delta_{r:04d}.vtu")
        assert np.allclose(np.asarray(m.points), xyz[r], atol=1e-7)
        preds[name][r] = np.asarray(m["temperature_hf_pred"], float)
rows = []
for k, p in preds.items():
    ms = {r: metr(np.asarray(p[r], float), np.asarray(true[r], float)) for r in RUNS}
    rows.append(dict(method=k, **{f"{q}_{r}": ms[r][q] for r in RUNS for q in ("MAE", "RMSE", "MAX", "R2")},
                     MAE_mean=np.mean([ms[r]["MAE"] for r in RUNS]), RMSE_mean=np.mean([ms[r]["RMSE"] for r in RUNS]),
                     MAX_mean=np.mean([ms[r]["MAX"] for r in RUNS]), R2_mean=np.mean([ms[r]["R2"] for r in RUNS])))
for k, lab in (("LF + PCA(3) + GP on ΔT", "PCA + GP on ΔT (baseline)"), ("LF + mean training ΔT", "LF + mean ΔT (baseline)"), ("PCA(3) + GP on T_HF", "PCA + GP on T_HF (baseline)")):
    t = T4.loc[k]
    rows.append(dict(method=lab, MAE_197=t["MAE run 197"], MAE_419=t["MAE run 419"], RMSE_197=t["RMSE run 197"], RMSE_419=t["RMSE run 419"],
                     MAX_197=t["max_abs_err run 197"], MAX_419=t["max_abs_err run 419"], MAE_mean=t["MAE mean"], R2_mean=t["R² mean"],
                     RMSE_mean=(t["RMSE run 197"] + t["RMSE run 419"]) / 2, MAX_mean=(t["max_abs_err run 197"] + t["max_abs_err run 419"]) / 2))
df = pd.DataFrame(rows).sort_values("MAE_mean", ascending=False)
df.to_csv(f"{OUT}/cht_hf_methods.csv", index=False)
print(df[["method", "MAE_197", "MAE_419", "MAE_mean", "RMSE_mean", "MAX_197", "MAX_419", "R2_mean"]].round(3).to_string(index=False))

# ---- fig: bar chart of mean MAE, per-run dots
best_ft = min(ftnames, key=lambda k: df.set_index("method").loc[k, "MAE_mean"])
show = ["LF only (interpolated)", "N3: direct HF", "PCA + GP on T_HF (baseline)", "LF + mean ΔT (baseline)", "N2: ΔT, LF field input", "N2a: ΔT", "PCA + GP on ΔT (baseline)"] + list(ftnames)
sub = df.set_index("method").loc[show].sort_values("MAE_mean", ascending=True)
fig, ax = plt.subplots(figsize=(10.5, 5.2))
y = np.arange(len(sub))
col = [B if k.startswith("FT") else (O if k.startswith("N2") else (D if k.startswith("N3") else G)) for k in sub.index]
ax.barh(y, sub.MAE_mean, color=col, height=.62)
ax.scatter(sub.MAE_197, y, marker="o", s=34, color="white", edgecolor="k", zorder=3, label="test run 197")
ax.scatter(sub.MAE_419, y, marker="s", s=34, color="white", edgecolor="k", zorder=3, label="test run 419")
for i, (v, a, b) in enumerate(zip(sub.MAE_mean, sub.MAE_197, sub.MAE_419)): ax.text(max(v, a, b) + .35, i, f"{v:.2f} K", va="center", fontsize=12, fontweight="bold")
ax.set_yticks(y, [LBL.get(k, k) for k in sub.index]); ax.invert_yaxis(); ax.set_xlabel("Mean absolute error on the HF test runs [K]  (bar: mean of the two)")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.62)); ax.set_xlim(0, 17.5); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(f"{OUT}/cht_methods.png", dpi=200); plt.close(fig)

# ---- fig: error maps (prediction - HF, averaged over y)
def xzmap(x, v, nx=76, nz=15):
    xi = np.clip(((x[:, 0] - x[:, 0].min()) / np.ptp(x[:, 0]) * nx).astype(int), 0, nx - 1)
    zr = np.round(x[:, 2] * 1e6); lev = np.unique(zr); nz = len(lev) if len(lev) <= 64 else nz
    zi = np.searchsorted(lev, zr) if len(lev) <= 64 else np.clip(((x[:, 2] - x[:, 2].min()) / np.ptp(x[:, 2]) * nz).astype(int), 0, nz - 1)
    s = np.zeros((nz, nx)); c = np.zeros((nz, nx)); np.add.at(s, (zi, xi), v); np.add.at(c, (zi, xi), 1)
    return s / np.maximum(c, 1), [0, np.ptp(x[:, 0]) * 1e3, 0, np.ptp(x[:, 2]) * 1e3]
cols = ["LF only (interpolated)", "N3: direct HF", "N2a: ΔT", best_ft]
titles = ["LF only", "Direct HF", "ΔT correction", "LF pre-trained + fine-tuned"]
fig, ax = plt.subplots(2, 4, figsize=(15, 5.4), sharex=True, sharey=True)
for i, r in enumerate(RUNS):
    for j, k in enumerate(cols):
        e = np.asarray(preds[k][r], float) - np.asarray(true[r], float)
        im, ext = xzmap(xyz[r], e)
        h = ax[i, j].imshow(im, origin="lower", extent=ext, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
        ax[i, j].text(.97, .06, f"MAE {np.abs(e).mean():.1f} K", transform=ax[i, j].transAxes, ha="right", fontsize=12,
                      bbox=dict(fc="white", ec="none", alpha=.85))
        if i == 0: ax[i, j].set_title(titles[j], fontsize=13, loc="left", fontweight="bold")
        if j == 0: ax[i, j].set_ylabel(f"run {r}\nz [mm]")
        if i == 1: ax[i, j].set_xlabel("x [mm]")
cb = fig.colorbar(h, ax=ax, shrink=.85, extend="both"); cb.set_label("prediction − HF truth [K], mean over y")
fig.savefig(f"{OUT}/cht_maps.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- fig: validation curves in kelvin (sqrt(normalised loss) * target std)
SL = "/projects/bhsv/sdeep/PHYSICS_NEMO_DATA/old_repo/BashScripts/slurm"
def hist(path):
    t, v = [], []
    for l in open(path):
        m = re.match(r"epoch (\d+)/\d+\s+train=(\S+)\s+val=(\S+)", l)
        if m: t.append(float(m.group(2))); v.append(float(m.group(3)))
    return np.array(t), np.array(v)
curves = {"Direct HF (random start)": (f"{SL}/domino-N3-hf-23048712/rank-0.out", 80.7171, D)}
for k, d in ftnames.items():
    logs = sorted(glob.glob(f"{SL}/cht-{d.rstrip('/').split('/')[-1]}-*/rank-0.out"))
    curves[LBL.get(k, k)] = (logs[-1], 87.6835, B if k == best_ft else "#7fa6e0")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
summ = {}
for k, (p, sd, c) in curves.items():
    t, v = hist(p); e = np.arange(1, len(v) + 1)
    ax[0].plot(e, np.sqrt(t) * sd, color=c, lw=1.4, label=k); ax[1].plot(e, np.sqrt(v) * sd, color=c, lw=1.4, label=k)
    summ[k] = dict(best_val_K=float(np.sqrt(v.min()) * sd), best_epoch=int(v.argmin() + 1), epochs=len(v), first_val_K=float(np.sqrt(v[0]) * sd))
for a, t in zip(ax, ("Training (16 HF runs)", "Validation (2 HF runs)")):
    a.set_yscale("log"); a.set_title(t, loc="left"); a.set_xlabel("Epoch"); a.grid(alpha=.25)
ax[0].set_ylabel("RMS error on sampled nodes [K]"); ax[1].legend(frameon=False, fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/cht_curves.png", dpi=200); plt.close(fig)

# ---- fig: data (LF, HF, ΔT for run 197)
r = 197
lf, hf = np.asarray(preds["LF only (interpolated)"][r], float), np.asarray(true[r], float)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
for a, (v, t, cm, lim) in zip(ax, [(lf, "LF solution on the HF mesh [K]", "inferno", (None, None)), (hf, "HF solution [K]", "inferno", (None, None)), (hf - lf, "ΔT = HF − LF [K]", "RdBu_r", (-30, 30))]):
    im, ext = xzmap(xyz[r], v)
    vmin, vmax = lim if lim[0] is not None else (min(lf.min(), hf.min()), max(lf.max(), hf.max()))
    h = a.imshow(im, origin="lower", extent=ext, cmap=cm, vmin=vmin, vmax=vmax, aspect="auto"); a.set_title(t, loc="left")
    a.set_xlabel("x [mm]  (flow →)"); fig.colorbar(h, ax=a, shrink=.9)
ax[0].set_ylabel("z [mm]")
fig.tight_layout(); fig.savefig(f"{OUT}/cht_data.png", dpi=200); plt.close(fig)
json.dump(dict(curves=summ, best_ft=best_ft, table=df.to_dict(orient="records")), open(f"{OUT}/cht_ft_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
