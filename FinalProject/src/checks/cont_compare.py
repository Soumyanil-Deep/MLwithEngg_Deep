"""Fixed-lr continuations (*_c1e5) vs the 100-HF-run models they continue: per-run relL2 / physical RMSE on the 349
n100 test runs, the clean 71 and the unseen set (test - LF train). Writes checks/cont_compare.json."""
import csv, glob, json, os, sys
import numpy as np, pyvista as pv
G, R = 1.4, 287.05
RUNS = "/work/nvme/bhsv/sdeep/Runs/Domino"
rows = {int(float(r["ID"])): r for r in csv.DictReader(open("/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_HF.csv"), skipinitialspace=True)}
def sc(i):
    r = rows[i]; M, T0, P0 = float(r["M"]), float(r["T0 (K)"]), float(r["P0 (Pa)"]); f = 1 + 0.2 * M**2; Ts, Ps = T0 / f, P0 / f**3.5
    return {"pressure_nd": G * Ps * M**2, "temperature_nd": T0, "velocity_magnitude_nd": M * (G * R * Ts) ** .5}
F = ["pressure_nd", "temperature_nd", "velocity_magnitude_nd"]
cache = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/hf_size_runs.json"))
split = json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n20/split.json"))
clean = set(int(i) for i in split["clean71"])
lf_train = set(int(i) for i in json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/LF/split.json"))["train"])
PAIRS = {"m100": ("m100", "rw_hf_mixw_n100_c1e5"), "only_n100": ("only_n100", "rw_hf_only_n100_c1e5")}
out_runs, res = {}, {}
for k, (base, run) in PAIRS.items():
    if not os.path.exists(f"{RUNS}/{run}/inference/metrics.csv"): continue
    d = {}
    for v in sorted(glob.glob(f"{RUNS}/{run}/inference/*_volume.vtu")):
        i = int(v.split("/")[-1].split("_")[2]); m = pv.read(v); s = sc(i); d[i] = {}
        for f in F:
            t = np.asarray(m[f + "_true"], float); e = np.asarray(m[f + "_pred"], float) - t
            d[i][f] = (float(np.linalg.norm(e) / np.linalg.norm(t)), float(np.sqrt(np.mean((e * s[f]) ** 2))))
    out_runs[k + "_c1e5"] = d
    b = {int(i): v for i, v in cache[base].items()}
    ids = sorted(d)
    for name, S in (("test349", ids), ("clean71", sorted(clean & set(ids))), ("unseen", sorted(set(ids) - lf_train))):
        r = {"n": len(S)}
        for f in F:
            a = np.array([b[i][f][0] for i in S]); c = np.array([d[i][f][0] for i in S])
            ra = np.array([b[i][f][1] for i in S]); rc = np.array([d[i][f][1] for i in S])
            r[f] = {"rel_median": [float(np.median(a)), float(np.median(c))], "rel_mean": [float(a.mean()), float(c.mean())],
                    "rel_max": [float(a.max()), float(c.max())], "rmse_pooled": [float(np.sqrt(np.mean(ra**2))), float(np.sqrt(np.mean(rc**2)))],
                    "wins_cont": int((c < a).sum())}
        res.setdefault(k, {})[name] = r
json.dump(res, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/cont_compare.json", "w"), indent=1)
json.dump({k: {str(i): v for i, v in d.items()} for k, d in out_runs.items()}, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/cont_compare_runs.json", "w"))
for k, sets in res.items():
    for name, r in sets.items():
        print(f"{k:9} {name:8} n={r['n']:3} " + " | ".join(
            f"{f[:4]} med {r[f]['rel_median'][0]*100:.3f}->{r[f]['rel_median'][1]*100:.3f} mean {r[f]['rel_mean'][0]*100:.3f}->{r[f]['rel_mean'][1]*100:.3f} max {r[f]['rel_max'][0]*100:.2f}->{r[f]['rel_max'][1]*100:.2f} wins {r[f]['wins_cont']}"
            for f in F))
