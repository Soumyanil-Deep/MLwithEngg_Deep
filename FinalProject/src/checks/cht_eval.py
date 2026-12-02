"""Evaluate a CHT solid-temperature DoMINO run from its test inference VTUs (one cell-centred point cloud per run,
arrays temperature_true / temperature_pred in K) and its Slurm log(s). The same script is shipped in the Empire AI
package, so every CHT model is scored the same way.

    python cht_eval.py RUN_DIR OUT_DIR [--split split.json] [--subset test38] [--params params.csv] [--log a.out b.out ...]

Per run: relative L2 of T, relative L2 of the rise above 300 K (||T_pred - T|| / ||T - 300||, the measure used for the
XLF - LF gap), RMSE (K), largest point error (K), mean signed error (K). Summaries (median / mean / pooled RMSE / max) on
all test runs and, with --split/--subset, on that subset. Writes OUT_DIR/<run>_eval.json and figures
OUT_DIR/fig_<run>_{training,fields,params}.{png,pdf} (training needs --log, params needs --params).
"""
import argparse, csv, glob, json, re
from pathlib import Path
import numpy as np, pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("run_dir"); ap.add_argument("out_dir")
ap.add_argument("--split"); ap.add_argument("--subset", default="test38")
ap.add_argument("--params"); ap.add_argument("--log", nargs="*", default=[])
a = ap.parse_args()
run_dir, out = Path(a.run_dir), Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
run = run_dir.name
T_AMB = 300.0
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

# ---- per-run errors
per, fields = {}, {}
for v in sorted(glob.glob(str(run_dir / "inference" / "*_volume.vtu"))):
    sid = re.search(r"(sample_\d+)", Path(v).name).group(1)
    m = pv.read(v); t = np.asarray(m["temperature_true"], float); p = np.asarray(m["temperature_pred"], float); e = p - t
    per[sid] = {"rel_l2": float(np.linalg.norm(e) / np.linalg.norm(t)),
                "rel_rise": float(np.linalg.norm(e) / np.linalg.norm(t - T_AMB)),
                "rmse_K": float(np.sqrt(np.mean(e**2))), "max_abs_K": float(np.abs(e).max()),
                "mean_K": float(e.mean()), "range_K": float(t.max() - t.min()), "n": int(t.size)}
    fields[sid] = (np.asarray(m.points), t, p)
assert per, f"no inference VTUs in {run_dir}/inference"

def summary(ids):
    s = {"n": len(ids)}
    for k in ("rel_l2", "rel_rise", "rmse_K", "max_abs_K", "mean_K"):
        x = np.array([per[i][k] for i in ids])
        s[k] = {"median": float(np.median(x)), "mean": float(x.mean()), "min": float(x.min()), "max": float(x.max())}
    r = np.array([per[i]["rmse_K"] for i in ids]); n = np.array([per[i]["n"] for i in ids])
    s["rmse_K"]["pooled"] = float(np.sqrt(np.sum(r**2 * n) / n.sum()))
    return s

ids = sorted(per)
res = {"run": run, "sets": {"test": summary(ids)}}
if a.split:
    sub = [i for i in json.load(open(a.split)).get(a.subset, []) if i in per]
    if sub: res["sets"][a.subset] = summary(sub)
params = {}
if a.params:
    params = {r["sample_id"]: {k: float(v) for k, v in r.items() if k != "sample_id"} for r in csv.DictReader(open(a.params))}
worst = sorted(ids, key=lambda i: -per[i]["rel_rise"])[:5]
res["worst"] = [{"sample": i, **per[i], "params": params.get(i, {})} for i in worst]
if params:   # parameter percentiles of the worst runs among all parameter sets
    allp = list(params.values())
    for w in res["worst"]:
        w["param_percentile"] = {k: round(100 * sum(q[k] < w["params"][k] for q in allp) / len(allp)) for k in w["params"]}

# ---- training history from the Slurm log(s): "epoch N/M  train=..  val=..  lr=..  best=.." (later pieces win)
hist = {}
for f in a.log:
    for line in open(f, errors="replace"):
        mm = re.match(r"epoch (\d+)/(\d+)\s+train=([\d.eE+-]+)\s+val=([\d.eE+-]+)\s+lr=([\d.eE+-]+)", line)
        if mm: hist[int(mm.group(1))] = (float(mm.group(3)), float(mm.group(4)), float(mm.group(5)))
if hist:
    ep = sorted(hist); tr = [hist[e][0] for e in ep]; va = [hist[e][1] for e in ep]
    b = max(i for i, x in enumerate(va) if x == min(va))
    res["training"] = {"epochs": ep[-1], "best_epoch": ep[b], "best_val": va[b], "final_train": tr[-1], "final_val": va[-1],
                       "first_val": va[0]}
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.semilogy(ep, tr, color="#1d6a86", lw=1.2, label="train")
    ax.semilogy(ep, va, color="#b9530d", lw=1.2, label="validation")
    ax.plot(ep[b], va[b], "o", ms=5, mfc="none", mec="#172027", label=f"best (epoch {ep[b]})")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss (normalised MSE)"); ax.legend(frameon=False); ax.grid(alpha=.25, which="both", lw=.5)
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(out / f"fig_{run}_training.{ext}", bbox_inches="tight")
    plt.close(fig)

# ---- fields: the median run and the worst run, cells of the z layer nearest mid-depth, true / predicted / error
order = sorted(ids, key=lambda i: per[i]["rel_rise"])
show = [("median", order[len(order) // 2]), ("worst", order[-1])]
fig, axs = plt.subplots(len(show), 3, figsize=(10.5, 1.25 * len(show) + 0.4), squeeze=False)
for r_, (lab, sid) in enumerate(show):
    pts, t, p = fields[sid]
    zs = np.unique(np.round(pts[:, 2], 4)); z0 = zs[np.argmin(np.abs(zs - np.median(pts[:, 2])))]
    gap = np.diff(zs[np.abs(np.diff(np.r_[zs, zs[-1] + 1])) > 2e-4]).min() if len(zs) > 1 else 1.0
    k = np.abs(pts[:, 2] - z0) < 0.3 * gap      # cells of one z layer (prism centroids sit slightly off the hexes')
    x, y = pts[k, 0] * 1e3, pts[k, 1] * 1e3
    lo, hi = min(t[k].min(), p[k].min()), max(t[k].max(), p[k].max()); em = np.abs(p[k] - t[k]).max()
    for c_, (val, ttl, cmap, vmin, vmax) in enumerate(((t[k], "true T (K)", "inferno", lo, hi), (p[k], "predicted T (K)", "inferno", lo, hi),
                                                         (p[k] - t[k], "error (K)", "RdBu_r", -em, em))):
        ax = axs[r_, c_]
        sc = ax.scatter(x, y, c=val, s=14 if k.sum() < 400 else 5, cmap=cmap, vmin=vmin, vmax=vmax, marker="s", lw=0)
        ax.set_aspect("equal"); ax.set_xlim(0, 38.5); ax.set_ylim(0, 6.5)
        ax.set_title(f"{sid} ({lab}): {ttl}" if c_ == 0 else ttl, fontsize=8.5, loc="left")
        if r_ == len(show) - 1: ax.set_xlabel("x (mm)")
        if c_ == 0: ax.set_ylabel("y (mm)")
        fig.colorbar(sc, ax=ax, fraction=.035, pad=.015)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(out / f"fig_{run}_fields.{ext}", bbox_inches="tight")
plt.close(fig)
res["field_runs"] = {lab: sid for lab, sid in show}

# ---- error against each input
if params:
    keys = list(next(iter(params.values())))
    fig, axs = plt.subplots(1, len(keys), figsize=(1.45 * len(keys), 2.0), sharey=True)
    y = np.array([per[i]["rmse_K"] for i in ids])
    for ax, kk in zip(axs, keys):
        ax.scatter([params[i][kk] for i in ids], y, s=7, color="#1d6a86", lw=0)
        ax.set_xlabel(kk.replace("log10_h_", "log h_"), fontsize=8); ax.tick_params(labelsize=7)
    axs[0].set_ylabel("RMSE (K)"); axs[0].set_yscale("log")
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(out / f"fig_{run}_params.{ext}", bbox_inches="tight")
    plt.close(fig)

json.dump(res, open(out / f"{run}_eval.json", "w"), indent=1)
for name, s in res["sets"].items():
    print(f"{run} {name} n={s['n']}: relL2 median {s['rel_l2']['median']*100:.3f}% | rise median {s['rel_rise']['median']*100:.2f}% max {s['rel_rise']['max']*100:.2f}%"
          f" | RMSE median {s['rmse_K']['median']:.2f} mean {s['rmse_K']['mean']:.2f} pooled {s['rmse_K']['pooled']:.2f} max {s['rmse_K']['max']:.2f} K"
          f" | max point {s['max_abs_K']['median']:.1f} / {s['max_abs_K']['max']:.1f} K | mean err {s['mean_K']['median']:+.2f} K")
if hist: print("training", res["training"])
print("worst", [(w["sample"], round(w["rmse_K"], 2)) for w in res["worst"]])
