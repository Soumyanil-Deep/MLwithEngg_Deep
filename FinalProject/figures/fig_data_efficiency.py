"""Fig: data efficiency on the rounded wedge, without the HF-only 328-run model (under-trained: 200 epochs, still improving)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics"
F = ["pressure_nd", "temperature_nd", "velocity_magnitude_nd"]; FL = {"pressure_nd": "Pressure", "temperature_nd": "Temperature", "velocity_magnitude_nd": "Velocity magnitude"}
clean = [int(i) for i in json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n20/split.json"))["clean71"]]
hf = json.load(open(f"{C}/hf_size_runs.json"))
val = lambda k, f: np.array([hf[k][str(i)][f][0] for i in clean]) * 100
pre = [("m5", 5), ("m10", 10), ("m20", 20), ("m50", 50), ("m100", 100)]; ho = [(k, n) for k, n in (("only_n5", 5), ("only_n10", 10), ("only_n50", 50), ("only_n100", 100)) if k in hf]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
for ax, f in zip(axs, F):
    for keys, col, mk, lab, ls, dx in ((pre, "#1f5fae", "o", "LF pre-trained + HF fine-tuning", "-", 0.97), (ho, "#eb6834", "s", "HF only (random start)", "--", 1.03)):
        n = np.array([m for _, m in keys]) * dx; q = np.array([np.percentile(val(k, f), [25, 50, 75]) for k, _ in keys])
        ax.errorbar(n, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], color=col, marker=mk, ms=5, lw=1.4, ls=ls, capsize=2.5, elinewidth=0.8, label=lab, mec="white", mew=0.8)
    tk = [5, 10, 20, 50, 100]; ax.set_xscale("log"); ax.set_xticks(tk, [str(t) for t in tk]); ax.minorticks_off()
    ax.set_title(FL[f], fontsize=9.5); ax.set_xlabel("HF training runs"); ax.grid(color="#e4e4e4", lw=0.5); ax.set_axisbelow(True)
    hi = max(np.percentile(val(k, f), 75) for k, _ in pre + ho); ax.set_ylim(0, hi * 1.15)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Relative L2 error (%)\nmedian, IQR over 71 runs")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(); fig.savefig("figures/fig2_data_efficiency.png", dpi=300, bbox_inches="tight")
print({k: [round(float(np.median(val(k, f))), 2) for f in F] for k, _ in pre + ho})
