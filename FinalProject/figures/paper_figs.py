"""Paper figures for the 1.31M N5 model family (60 % point sampling): LF-only, LF + 5-100 HF, HF-only (50, 100).
All on the clean 71 HF test runs. Writes reports/paper_figs/fig*.{pdf,png,svg} and paper_data.json.
Run in the container: python paper_figs.py"""
import json, re
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics"
OUT = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/figures"
LOG = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs"
F = ["pressure_nd", "temperature_nd", "velocity_magnitude_nd"]
FL = {"pressure_nd": "Pressure", "temperature_nd": "Temperature", "velocity_magnitude_nd": "Velocity magnitude"}
clean = [int(i) for i in json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n20/split.json"))["clean71"]]
hf = json.load(open(f"{C}/hf_size_runs.json")); lfh = json.load(open(f"{C}/lf_on_hf_runs.json"))
# model key -> (label, per-run dict, colour, n HF runs)
BLUE = ["#cfe2f8", "#b3d1f3", "#9cc3ee", "#4f95e0", "#1f5fae"]      # light -> dark: more HF data (5, 10, 20, 50, 100)
M = {
    "lf":   ("LF\nonly",        lfh["lf_mixw"], "#8a8f94", 0),
    "m20":  ("LF+\n20",             hf["m20"],      BLUE[2], 20),
    "m50":  ("LF+\n50",             hf["m50"],      BLUE[3], 50),
    "m100": ("LF+\n100",            hf["m100"],     BLUE[4], 100),
}
for extra, n, col in (("m5", 5, BLUE[0]), ("m10", 10, BLUE[1])):
    if extra in hf: M[extra] = (f"LF+\n{n}", hf[extra], col, n)
ORANGE = {5: "#fbd9c8", 10: "#f8c0a5", 50: "#f4a27f", 100: "#ef844f"}
for extra, n in (("only_n5", 5), ("only_n10", 10), ("only_n50", 50), ("only_n100", 100)):
    if extra in hf: M[extra] = (f"HF\n{n}", hf[extra], ORANGE[n], n)
order = [k for k in ("lf", "m5", "m10", "m20", "m50", "m100", "only_n5", "only_n10", "only_n50", "only_n100", "only") if k in M]
val = lambda k, f, j: np.array([M[k][1][str(i)][f][j] for i in clean])   # j=0 relL2, 1 RMSE (physical)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.6, "axes.edgecolor": "#444",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "svg.fonttype": "none"})
def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
    t = open(f"{OUT}/{name}.svg").read()          # no DOCTYPE: the artifact host rejects DTDs
    open(f"{OUT}/{name}.svg", "w").write(re.sub(r"<!DOCTYPE[^>]*>\s*", "", t, count=1))
    plt.close(fig)

# ---- Fig 1: per-run relative L2 error, clean 71, box + points, log scale
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 3, figsize=(7.2 if len(order) <= 7 else 9.0, 2.7), sharey=True)
for ax, f in zip(axs, F):
    for x, k in enumerate(order):
        v = val(k, f, 0) * 100
        ax.boxplot(v, positions=[x], widths=0.55, whis=(0, 100), showfliers=False, patch_artist=True,
                   medianprops=dict(color="#111", lw=1.2), boxprops=dict(facecolor=M[k][2], edgecolor="#333", lw=0.6, alpha=0.9),
                   whiskerprops=dict(color="#333", lw=0.6), capprops=dict(color="#333", lw=0.6))
        ax.scatter(x + rng.uniform(-0.17, 0.17, v.size), v, s=4, color="#222", alpha=0.35, lw=0, zorder=3)
    ax.set_yscale("log"); ax.set_title(FL[f], fontsize=9.5)
    ax.set_xticks(range(len(order)), [M[k][0] for k in order], fontsize=7)
    ax.grid(axis="y", which="major", color="#ddd", lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel("Relative L2 error per run (%)")
fig.supxlabel("Model: LF only, LF pre-trained + n HF runs (LF+n), HF only on n runs (HF n)", fontsize=8.5, y=-0.09)
axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
save(fig, "fig1_relL2_clean71")

# ---- Fig 2: data efficiency: median (IQR bars) vs number of HF training runs
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=False)
pre = [k for k in ("m5", "m10", "m20", "m50", "m100") if k in M]; ho = [k for k in ("only_n5", "only_n10", "only_n50", "only_n100", "only") if k in M]
for ax, f in zip(axs, F):
    for keys, col, mk, lab, ls, dx in ((pre, BLUE[-1], "o", "LF pre-trained + HF fine-tuning", "-", 0.97), (ho, "#eb6834", "s", "HF only (random start)", "--", 1.03)):
        n = np.array([M[k][3] for k in keys]) * dx; q = np.array([np.percentile(val(k, f, 0) * 100, [25, 50, 75]) for k in keys])
        ax.errorbar(n, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], color=col, marker=mk, ms=5, lw=1.4, ls=ls,
                    capsize=2.5, elinewidth=0.8, label=lab, mec="white", mew=0.8)
    ax.set_xscale("log"); tk = sorted({M[k][3] for k in pre + ho}); ax.set_xticks(tk, [str(t) for t in tk]); ax.minorticks_off()
    ax.set_title(FL[f], fontsize=9.5); ax.set_xlabel("HF training runs"); ax.grid(color="#e4e4e4", lw=0.5); ax.set_axisbelow(True)
    lo = min(np.percentile(val(k, f, 0) * 100, 25) for k in pre + ho); hi = max(np.percentile(val(k, f, 0) * 100, 75) for k in pre + ho)
    ax.set_ylim(0, hi * 1.15)
axs[0].set_ylabel("Relative L2 error (%)\nmedian, IQR over 71 runs")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
save(fig, "fig2_data_efficiency")

# ---- Fig 3: training curves (validation loss) - LF stage and HF fine-tuning by optimiser step
def curve(path):
    rows = [l.split() for l in open(path) if re.match(r"^\s+\d+\s+[\d.]+\s+[\d.]+\s+[\d.e+-]+\s+[\d.]+s", l)]
    return np.array([[float(r[0]), float(r[1]), float(r[2])] for r in rows])
lfc = curve(f"{LOG}/rw-lf-mixw-24199612.out")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
axs[0].plot(lfc[:, 0], lfc[:, 1], color="#8a8f94", lw=1.2, label="train"); axs[0].plot(lfc[:, 0], lfc[:, 2], color="#2a2a2a", lw=1.2, label="validation")
axs[0].set_yscale("log"); axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("Loss (normalised MSE)"); axs[0].set_title("LF pre-training (501 LF runs)", fontsize=9.5)
axs[0].legend(frameon=False, fontsize=7.5)
import glob as _g
JOBS = {"m5": "rw-hfm-n5-24528584", "m10": "rw-hfm-n10-24528585", "m20": "rw-hfm-n20-24352980", "m50": "rw-hfm-n50-24352982", "m100": "rw-hfm-n100-24352985"}
for k, job, n in [(k, JOBS[k], M[k][3]) for k in ("m5", "m10", "m20", "m50", "m100") if k in M]:
    c = curve(f"{LOG}/{job}.out"); axs[1].plot(c[:, 0] * n, c[:, 2], color=M[k][2], lw=1.2, label=M[k][0].replace("\n", " ") + " HF")
axs[1].set_yscale("log"); axs[1].set_xlabel("Optimiser step"); axs[1].set_title("HF fine-tuning: validation loss", fontsize=9.5)
axs[1].legend(frameon=False, fontsize=7.5)
axs[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1000:g}k" if x else "0"))
for ax in axs: ax.grid(color="#e4e4e4", lw=0.5); ax.set_axisbelow(True)
save(fig, "fig3_training")

# ---- Fig 4: HF-only training: train and validation loss per epoch, one panel per HF-run count
runs4 = [(50, "rw-hfo-n50-24373112"), (100, "rw-hfo-n100-24373114")]
fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.4), sharey=True)
for ax, (n, job) in zip(axs, runs4):
    c = curve(f"{LOG}/{job}.out")
    ax.plot(c[:, 0], c[:, 1], color="#f4a27f", lw=1.0, label="train")
    ax.plot(c[:, 0], c[:, 2], color="#b8420f", lw=1.0, label="validation")
    b = len(c) - 1 - np.argmin(c[::-1, 2]); ax.plot(c[b, 0], c[b, 2], "o", ms=4, color="#b8420f", mec="white", mew=0.6)
    ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_xlim(0, c[-1, 0])
    ax.set_title(f"HF only, {n} HF runs", fontsize=9)
    ax.grid(color="#e4e4e4", lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel("Loss (normalised MSE)"); axs[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout()
save(fig, "fig4_hf_only_training")

# ---- data for the HTML tables
data = {}
for k in order:
    d = {"label": M[k][0].replace("\n", " "), "n_hf": M[k][3]}
    for f in F:
        rl = val(k, f, 0); rm = val(k, f, 1); ss = np.array([M[k][1][str(i)][f][2] for i in clean]); nn = np.array([M[k][1][str(i)][f][3] for i in clean])
        d[f] = {"median": float(np.median(rl)), "mean": float(rl.mean()), "p25": float(np.percentile(rl, 25)), "p75": float(np.percentile(rl, 75)),
                "max": float(rl.max()), "rmse_mean": float(rm.mean()), "rmse_std": float(rm.std(ddof=1)), "pooled": float(np.sqrt(ss.sum() / nn.sum()))}
    data[k] = d
data["lf_curve"] = {"best_val": float(lfc[:, 2].min()), "best_epoch": int(lfc[np.argmin(lfc[:, 2]), 0])}
json.dump(data, open(f"{OUT}/paper_data.json", "w"), indent=1)
print("ok", order)
