import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
B, O, G, D = "#1f5bb5", "#e8692b", "#9aa3ad", "#15233F"
df = pd.read_csv("figures/cht_hf_methods.csv").set_index("method")
rows = [("FT: LF-pre-trained N1, fine-tuned", "LF pre-trained + HF fine-tuned", B), ("N2a: ΔT", "ΔT correction", O),
        ("N2: ΔT, LF field input", "ΔT correction, LF field as input", O), ("N3: direct HF", "Direct HF (random start)", D),
        ("LF only (interpolated)", "LF only (interpolated)", G)]
fig, ax = plt.subplots(figsize=(10.5, 4.6)); y = np.arange(len(rows))
for i, (k, lab, c) in enumerate(rows):
    r = df.loc[k]; ax.barh(i, r.MAE_mean, color=c, height=.6)
    ax.scatter(r.MAE_197, i, marker="o", s=38, color="white", edgecolor="k", zorder=3, label="test run 197" if i == 0 else None)
    ax.scatter(r.MAE_419, i, marker="s", s=38, color="white", edgecolor="k", zorder=3, label="test run 419" if i == 0 else None)
    ax.text(max(r.MAE_mean, r.MAE_197, r.MAE_419) + .35, i, f"{r.MAE_mean:.2f} K", va="center", fontsize=13, fontweight="bold")
ax.set_yticks(y, [r[1] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 17.5); ax.grid(axis="x", alpha=.25)
ax.set_xlabel("Mean absolute error on the HF test runs [K]  (bar: mean of the two)"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.25))
fig.tight_layout(); fig.savefig("figures/cht_methods_slide.png", dpi=200)
