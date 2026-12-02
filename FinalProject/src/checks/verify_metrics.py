"""Independent check of the LF test metrics, and RMSE / %RMSE definitions for the report.

For every test run of each model:
  1. recompute rel L2 and MAE from the inference VTU and compare with the repo's inference/metrics.csv
  2. compare the VTU's *_true fields with the Fluent fields in the test store (matched by source_index / position)
  3. compare true_nd * scale (scale from T0, P0, M in the CSV) with the store's physical field
Then RMSE (physical units) and %RMSE:
  rmse_run      sqrt(mean_i (pred_i - true_i)^2) over a run's 13,244 points, physical units
  pct_rms       rmse_run / sqrt(mean_i true_i^2)        (= the relative L2 error)
  pct_range     rmse_run / (max_i true_i - min_i true_i)
  pct_mean      rmse_run / mean_i |true_i|
  rmse_vol      sqrt(sum_i v_i e_i^2 / sum_i v_i)        v_i = control volume of point i (each point weighted by the space it represents)
  pooled        the same over all points of all runs (one RMSE for the whole test set)
"""
import csv, glob, json, sys
import numpy as np, pyvista as pv, zarr

G, R = 1.4, 287.05
RAW = "/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_LF.csv"
STORE = "/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/LF/test"
F = {"pressure_nd": "pressure", "temperature_nd": "temperature", "velocity_magnitude_nd": "velocity_magnitude"}
rows = {int(float(r["ID"])): r for r in csv.DictReader(open(RAW))}

def scales(i):
    r = rows[i]; M, T0, P0 = float(r["M"]), float(r["T0"]), float(r["P0"])
    f = 1 + 0.5 * (G - 1) * M**2; Ts, Ps = T0 / f, P0 / f ** (G / (G - 1))
    return {"pressure_nd": G * Ps * M**2, "temperature_nd": T0, "velocity_magnitude_nd": M * (G * R * Ts) ** 0.5}

out = {}
for run in sys.argv[1:]:
    met = {r["sample"]: r for r in csv.DictReader(open(f"/work/nvme/bhsv/sdeep/Runs/Domino/{run}/inference/metrics.csv"))}
    chk = {"relL2_vs_repo": 0.0, "mae_vs_repo": 0.0, "true_vs_store_nd": 0.0, "phys_vs_store_rel": 0.0, "xyz_vs_store": 0.0}
    per = {f: [] for f in F}
    pool = {f: {"se": [], "t": [], "v": [], "id": []} for f in F}
    for v in sorted(glob.glob(f"/work/nvme/bhsv/sdeep/Runs/Domino/{run}/inference/*_volume.vtu")):
        name = v.split("/")[-1].replace("_volume.vtu", ""); i = int(name.split("_")[-1])
        m = pv.read(v); s = scales(i)
        g = zarr.open_group(f"{STORE}/{name}.zarr", mode="r")["interior"]
        order = np.argsort(np.asarray(g["point_data"]["source_index"][:]))
        sxyz = np.asarray(g["points"][:])[order]
        chk["xyz_vs_store"] = max(chk["xyz_vs_store"], float(np.abs(sxyz - np.asarray(m.points)).max()))
        vol = np.asarray(g["point_data"]["cell_volume"][:], float)[order]
        for f, phys in F.items():
            t = np.asarray(m[f + "_true"], float); p = np.asarray(m[f + "_pred"], float); e = p - t
            rel = np.linalg.norm(e) / np.linalg.norm(t); mae = np.abs(e).mean()
            chk["relL2_vs_repo"] = max(chk["relL2_vs_repo"], abs(rel - float(met[name][f"volume/{f}:rel_l2"])) / rel)
            chk["mae_vs_repo"] = max(chk["mae_vs_repo"], abs(mae - float(met[name][f"volume/{f}:mae"])) / mae)
            st_nd = np.asarray(g["point_data"][f][:], float)[order]
            st_ph = np.asarray(g["point_data"][phys][:], float)[order]
            chk["true_vs_store_nd"] = max(chk["true_vs_store_nd"], float(np.abs(st_nd - t).max() / np.abs(t).max()))
            chk["phys_vs_store_rel"] = max(chk["phys_vs_store_rel"], float(np.abs(t * s[f] - st_ph).max() / np.abs(st_ph).max()))
            ep, tp = e * s[f], t * s[f]
            rmse = float(np.sqrt(np.mean(ep**2)))
            per[f].append({"id": i, "rmse": rmse, "pct_rms": rmse / float(np.sqrt(np.mean(tp**2))),
                           "pct_range": rmse / float(tp.max() - tp.min()), "pct_mean": rmse / float(np.abs(tp).mean()),
                           "rmse_vol": float(np.sqrt(np.sum(vol * ep**2) / vol.sum()))})
            pool[f]["se"].append(ep**2); pool[f]["t"].append(tp); pool[f]["v"].append(vol); pool[f]["id"].append(i)
    res = {"checks": chk}
    for f in F:
        r = {}
        for tag, keep in (("all", lambda i: True), ("wo1376", lambda i: i != 1376)):
            P = [x for x in per[f] if keep(x["id"])]
            idx = [j for j, i in enumerate(pool[f]["id"]) if keep(i)]
            se = np.concatenate([pool[f]["se"][j] for j in idx]); t = np.concatenate([pool[f]["t"][j] for j in idx])
            vv = np.concatenate([pool[f]["v"][j] for j in idx])
            rm = float(np.sqrt(se.mean()))
            r[tag] = {"n": len(P),
                      "pooled_rmse": rm, "pooled_pct_rms": rm / float(np.sqrt(np.mean(t**2))),
                      "pooled_pct_range": rm / float(t.max() - t.min()), "pooled_pct_mean": rm / float(np.abs(t).mean()),
                      "pooled_rmse_vol": float(np.sqrt(np.sum(vv * se) / vv.sum())),
                      **{f"{k}_{a}": float(fn([x[k] for x in P])) for k in ("rmse", "pct_rms", "pct_range", "pct_mean", "rmse_vol")
                         for a, fn in (("median", np.median), ("mean", np.mean), ("max", np.max))}}
        res[f] = r
    out[run] = res
    print(run, "checks:", {k: f"{v:.1e}" for k, v in chk.items()})
    for f in F:
        a, w = res[f]["all"], res[f]["wo1376"]
        print(f"  {f:22} pooled RMSE {a['pooled_rmse']:.4g} (w/o 1376 {w['pooled_rmse']:.4g}, vol-weighted {w['pooled_rmse_vol']:.4g}) | "
              f"per run median RMSE {w['rmse_median']:.4g} | %RMSE median: of RMS {w['pct_rms_median']*100:.3f}%, of range {w['pct_range_median']*100:.3f}%, "
              f"of mean {w['pct_mean_median']*100:.3f}% | pooled w/o1376: of RMS {w['pooled_pct_rms']*100:.3f}%, of range {w['pooled_pct_range']*100:.4f}%")
json.dump(out, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/verify_metrics.json", "w"), indent=1)
