"""LF-only models scored against the HF truth (lf_on_hf.sbatch predictions in Runs/Domino/<run>/on_hf).
Per-run relative L2 and physical RMSE (same definitions as hf_size.py), summarised on:
  all       every HF run (469)
  clean71   the HF test runs (flight condition in no model's training at either fidelity)
  lf_unseen HF runs whose flight condition is not in LF train (LF val / test)
  lf_seen   HF runs whose flight condition IS in LF train: the model saw that case, but at LF
plus, on clean71, the HF models from hf_size_runs.json for comparison. Writes checks/lf_on_hf.json."""
import csv, glob, json
import numpy as np, pyvista as pv
G, R = 1.4, 287.05
RUNS = "/work/nvme/bhsv/sdeep/Runs/Domino"
OUT = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics"
rows = {int(float(r["ID"])): r for r in csv.DictReader(open("/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_HF.csv"), skipinitialspace=True)}
def sc(i):
    r = rows[i]; M, T0, P0 = float(r["M"]), float(r["T0 (K)"]), float(r["P0 (Pa)"]); f = 1 + 0.2 * M**2; Ts, Ps = T0 / f, P0 / f**3.5
    return {"pressure_nd": G * Ps * M**2, "temperature_nd": T0, "velocity_magnitude_nd": M * (G * R * Ts) ** .5}
F = ["pressure_nd", "temperature_nd", "velocity_magnitude_nd"]
MODELS = {"lf_mixw": "rw_lf_mixw_s42", "lf_mix": "rw_lf_mix_s42"}
clean = set(int(i) for i in json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n20/split.json"))["clean71"])
lf_train = set(int(i) for i in json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/LF/split.json"))["train"])
per = {}
for k, run in MODELS.items():
    d = {}
    for v in sorted(glob.glob(f"{RUNS}/{run}/on_hf/*_volume.vtu")):
        i = int(v.split("/")[-1].split("_")[2]); m = pv.read(v); s = sc(i); d[i] = {}
        for f in F:
            t = np.asarray(m[f + "_true"], float); e = np.asarray(m[f + "_pred"], float) - t
            ok = np.isfinite(e)
            t, e = t[ok], e[ok]
            d[i][f] = (float(np.linalg.norm(e) / np.linalg.norm(t)), float(np.sqrt(np.mean((e * s[f]) ** 2))), float(np.sum((e * s[f]) ** 2)), t.size)
    if d: per[k] = d; print(k, len(d), flush=True)
hf = {k: {int(i): v for i, v in d.items()} for k, d in json.load(open(f"{OUT}/hf_size_runs.json")).items()}
def summ(d, ids):
    out = {"n": len(ids)}
    for f in F:
        rl = np.array([d[i][f][0] for i in ids]); rm = np.array([d[i][f][1] for i in ids])
        out[f] = {"rel_median": float(np.median(rl)), "rel_mean": float(rl.mean()), "rel_max": float(rl.max()),
                  "rmse_mean": float(rm.mean()), "rmse_std": float(rm.std(ddof=1)), "rmse_median": float(np.median(rm)),
                  "pooled": float(np.sqrt(sum(d[i][f][2] for i in ids) / sum(d[i][f][3] for i in ids)))}
    return out
res = {}
for k, d in per.items():
    ids = set(d)
    res[k] = {"all": summ(d, sorted(ids)), "clean71": summ(d, sorted(ids & clean)),
              "lf_unseen": summ(d, sorted(ids - lf_train)), "lf_seen": summ(d, sorted(ids & lf_train))}
res["hf_models_clean71"] = {k: summ(d, sorted(clean)) for k, d in hf.items()}
res["hf_mix_wins_vs_lf_mixw_clean71"] = ([sum(hf["mix"][i][f][0] < per["lf_mixw"][i][f][0] for i in clean) for f in F]
                                         if "lf_mixw" in per else None)
json.dump(res, open(f"{OUT}/lf_on_hf.json", "w"), indent=1)
json.dump({k: {str(i): v for i, v in d.items()} for k, d in per.items()}, open(f"{OUT}/lf_on_hf_runs.json", "w"))
def line(name, r):
    return (f"  {name:16} n={r['n']:3}  median relL2 " + " / ".join(f"{r[f]['rel_median']*100:.2f}" for f in F)
            + "  max " + " / ".join(f"{r[f]['rel_max']*100:.2f}" for f in F)
            + f"  | RMSE {r['pressure_nd']['rmse_mean']:.0f}±{r['pressure_nd']['rmse_std']:.0f} Pa, {r['temperature_nd']['rmse_mean']:.2f}±{r['temperature_nd']['rmse_std']:.2f} K, {r['velocity_magnitude_nd']['rmse_mean']:.2f}±{r['velocity_magnitude_nd']['rmse_std']:.2f} m/s"
            + f"  pooled {r['pressure_nd']['pooled']:.0f} / {r['temperature_nd']['pooled']:.2f} / {r['velocity_magnitude_nd']['pooled']:.2f}")
for k in per:
    print("==", k)
    for s in ("all", "clean71", "lf_unseen", "lf_seen"): print(line(s, res[k][s]))
print("== HF models, clean71")
for k, r in res["hf_models_clean71"].items(): print(line(k, r))
print("HF mix beats LF mixw on clean71 (p/T/V of 71):", res["hf_mix_wins_vs_lf_mixw_clean71"])
