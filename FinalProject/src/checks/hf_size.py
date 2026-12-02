"""HF data-size study: per-run relative L2 and physical RMSE of the HF models, summarised on the clean 71 HF test
runs, on the 349 test runs the n20 / n50 / n100 models share, on each model's own test set, and on each model's own
UNSEEN set: its test runs whose flight condition is in neither its HF train / val nor the LF training set (LF val runs,
used only to pick the LF checkpoint, count as unseen). Writes checks/hf_size.json and the per-run values
checks/hf_size_runs.json."""
import csv, glob, json
import numpy as np, pyvista as pv
G, R = 1.4, 287.05
RUNS = "/work/nvme/bhsv/sdeep/Runs/Domino"
rows = {int(float(r["ID"])): r for r in csv.DictReader(open("/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_HF.csv"), skipinitialspace=True)}
def sc(i):
    r = rows[i]; M, T0, P0 = float(r["M"]), float(r["T0 (K)"]), float(r["P0 (Pa)"]); f = 1 + 0.2 * M**2; Ts, Ps = T0 / f, P0 / f**3.5
    return {"pressure_nd": G * Ps * M**2, "temperature_nd": T0, "velocity_magnitude_nd": M * (G * R * Ts) ** .5}
F = ["pressure_nd", "temperature_nd", "velocity_magnitude_nd"]
MODELS = {"mix": "rw_hf_mix_s42", "n20": "rw_hf_full_n20", "n50": "rw_hf_full_n50", "n100": "rw_hf_full_n100",
          "m20": "rw_hf_mixw_n20", "m50": "rw_hf_mixw_n50", "m100": "rw_hf_mixw_n100",
          "only": "rw_hf_only_s42", "only_n50": "rw_hf_only_n50", "only_n100": "rw_hf_only_n100",   # only: HF data alone, random start   # m*: 60 % sampling
          "m5": "rw_hf_mixw_n5", "m10": "rw_hf_mixw_n10", "only_n5": "rw_hf_only_n5", "only_n10": "rw_hf_only_n10",
          "m100c": "rw_hf_mixw_n100_c1e5", "only_n100c": "rw_hf_only_n100_c1e5", "m50c": "rw_hf_mixw_n50_c1e5", "only_n50c": "rw_hf_only_n50_c1e5"}   # *c: continued 32,800 more steps at lr 1e-5
import os
MODELS = {k: r for k, r in MODELS.items() if os.path.exists(f"{RUNS}/{r}/inference/metrics.csv")}   # finished runs only
try: cache = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/hf_size_runs.json"))
except FileNotFoundError: cache = {}
split = json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n20/split.json"))
clean = set(int(i) for i in split["clean71"])
lf_train = set(int(i) for i in json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/LF/split.json"))["train"])
per = {}
for k, run in MODELS.items():
    if k in cache and len(cache[k]) == len(glob.glob(f"{RUNS}/{run}/inference/*_volume.vtu")):   # per-run values already computed
        per[k] = {int(i): v for i, v in cache[k].items()}; print(k, len(per[k]), "(cached)", flush=True); continue
    d = {}
    for v in sorted(glob.glob(f"{RUNS}/{run}/inference/*_volume.vtu")):
        i = int(v.split("/")[-1].split("_")[2]); m = pv.read(v); s = sc(i); d[i] = {}
        for f in F:
            t = np.asarray(m[f + "_true"], float); e = np.asarray(m[f + "_pred"], float) - t
            d[i][f] = (float(np.linalg.norm(e) / np.linalg.norm(t)), float(np.sqrt(np.mean((e * s[f]) ** 2))), float(np.sum((e * s[f]) ** 2)), t.size)
    per[k] = d; print(k, len(d), flush=True)
common = set(per["n20"]) & set(per["n50"]) & set(per["n100"])
def summ(d, ids):
    out = {"n": len(ids)}
    for f in F:
        rl = np.array([d[i][f][0] for i in ids]); rm = np.array([d[i][f][1] for i in ids])
        out[f] = {"rel_median": float(np.median(rl)), "rel_mean": float(rl.mean()), "rel_max": float(rl.max()),
                  "rmse_mean": float(rm.mean()), "rmse_std": float(rm.std(ddof=1)), "rmse_median": float(np.median(rm)),
                  "pooled": float(np.sqrt(sum(d[i][f][2] for i in ids) / sum(d[i][f][3] for i in ids)))}
    return out
res = {"clean71": {}, "common": {}, "own": {}, "unseen": {}, "wins_vs_mix_clean71": {}}
for k, d in per.items():
    res["clean71"][k] = summ(d, sorted(clean & set(d)))
    res["own"][k] = summ(d, sorted(d))
    res["unseen"][k] = summ(d, sorted(set(d) - lf_train))
    if k != "mix" and common <= set(d):
        res["common"][k] = summ(d, sorted(common))
    if k != "mix":
        res["wins_vs_mix_clean71"][k] = [sum(d[i][f][0] < per["mix"][i][f][0] for i in clean) for f in F]
res["n_common"] = len(common)
res["wins_60_vs_full_own"] = {f"m{n}": [sum(per[f"m{n}"][i][f][0] < per[f"n{n}"][i][f][0] for i in per[f"m{n}"]) for f in F] + [len(per[f"m{n}"])] for n in (20, 50, 100)}
# LF pre-trained (60 %) vs HF only at equal HF data, on the same test runs (their test sets are identical)
res["pre_vs_only"] = {n: {"n": len(per[f"m{n}"]), "clean_n": 71,
    "own": [sum(per[f"m{n}"][i][f][0] < per[f"only_n{n}"][i][f][0] for i in per[f"m{n}"]) for f in F],
    "clean71": [sum(per[f"m{n}"][i][f][0] < per[f"only_n{n}"][i][f][0] for i in clean) for f in F]} for n in (5, 10, 50, 100)
    if f"m{n}" in per and f"only_n{n}" in per}
json.dump(res, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/hf_size.json", "w"), indent=1)
json.dump({k: {str(i): v for i, v in d.items()} for k, d in per.items()}, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/hf_size_runs.json", "w"))
for sset in ("unseen", "clean71", "common", "own"):
    print("==", sset)
    for k, r in res[sset].items():
        print(f"  {k:5} n={r['n']:3}  median relL2 " + " / ".join(f"{r[f]['rel_median']*100:.2f}" for f in F)
              + "  mean " + " / ".join(f"{r[f]['rel_mean']*100:.2f}" for f in F)
              + "  max " + " / ".join(f"{r[f]['rel_max']*100:.2f}" for f in F)
              + f"  | RMSE {r['pressure_nd']['rmse_mean']:.0f}±{r['pressure_nd']['rmse_std']:.0f} Pa, {r['temperature_nd']['rmse_mean']:.3f}±{r['temperature_nd']['rmse_std']:.3f} K, {r['velocity_magnitude_nd']['rmse_mean']:.3f}±{r['velocity_magnitude_nd']['rmse_std']:.3f} m/s"
              + f"  pooled {r['pressure_nd']['pooled']:.0f} / {r['temperature_nd']['pooled']:.2f} / {r['velocity_magnitude_nd']['pooled']:.2f}")
print("wins vs mix on clean71 (p/T/V):", res["wins_vs_mix_clean71"])
