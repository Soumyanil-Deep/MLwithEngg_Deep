"""RMSE of the LF test predictions (every point of every test run), dimensionless and physical."""
import csv, glob, json, sys
import numpy as np, pyvista as pv
G, R = 1.4, 287.05
rows = {int(float(r["ID"])): r for r in csv.DictReader(open("/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_LF.csv"))}
def scales(i):
    r = rows[i]; M, T0, P0 = float(r["M"]), float(r["T0"]), float(r["P0"])
    f = 1 + 0.5 * (G - 1) * M**2; Ts, Ps = T0 / f, P0 / f ** (G / (G - 1))
    return {"pressure_nd": G * Ps * M**2, "temperature_nd": T0, "velocity_magnitude_nd": M * (G * R * Ts) ** 0.5}
F = ["pressure_nd", "temperature_nd", "velocity_magnitude_nd"]
out = {}
for run in sys.argv[1:]:
    acc = {k: {"nd": [], "ph": [], "true_ph": [], "id": []} for k in F}
    for v in sorted(glob.glob(f"/work/nvme/bhsv/sdeep/Runs/Domino/{run}/inference/*_volume.vtu")):
        i = int(v.split("_")[-2]); m = pv.read(v); s = scales(i)
        for k in F:
            e = np.asarray(m[k + "_pred"], float) - np.asarray(m[k + "_true"], float)
            acc[k]["nd"].append(e); acc[k]["ph"].append(e * s[k]); acc[k]["true_ph"].append(np.asarray(m[k + "_true"], float) * s[k]); acc[k]["id"].append(i)
    res = {}
    for k in F:
        a = acc[k]; keep = [j for j, i in enumerate(a["id"]) if i != 1376]
        pooled = lambda L, idx: float(np.sqrt(np.mean(np.concatenate([L[j] for j in idx]) ** 2)))
        allj = range(len(a["id"]))
        res[k] = {"n_runs": len(a["id"]), "rmse_nd": pooled(a["nd"], allj), "rmse_nd_wo1376": pooled(a["nd"], keep),
                  "rmse_phys": pooled(a["ph"], allj), "rmse_phys_wo1376": pooled(a["ph"], keep),
                  "true_phys_range": [float(min(t.min() for t in a["true_ph"])), float(max(t.max() for t in a["true_ph"]))],
                  "true_phys_rms": float(np.sqrt(np.mean(np.concatenate(a["true_ph"]) ** 2))),
                  "median_run_rmse_phys": float(np.median([np.sqrt(np.mean(x**2)) for x in a["ph"]])),
                  "has1376": 1376 in a["id"]}
    out[run] = res
json.dump(out, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/rmse.json", "w"), indent=1)
for run, res in out.items():
    print(run)
    for k, r in res.items():
        print(f"  {k:22} RMSE nd {r['rmse_nd']:.3e} (w/o 1376 {r['rmse_nd_wo1376']:.3e}) | phys {r['rmse_phys']:.4g} (w/o 1376 {r['rmse_phys_wo1376']:.4g}, median run {r['median_run_rmse_phys']:.4g}) | true range {r['true_phys_range'][0]:.4g}..{r['true_phys_range'][1]:.4g}, rms {r['true_phys_rms']:.4g} | 1376 in test {r['has1376']}")
