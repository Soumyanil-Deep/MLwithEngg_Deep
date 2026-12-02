"""CHT correction model (cht_lf_delta_n50_s42): rebuild T_LF_pred = T_XLF(TPS at the LF cells) + dT_pred for every
test run and score it like cht_eval.py (relative L2 of T, of the rise above 300 K, RMSE, max error, mean error),
on the 194 test runs and the original 38. Also scores the XLF-interpolation base alone. Writes cht_delta_eval.json."""
import glob, json, os, numpy as np, pyvista as pv
from scipy.spatial import cKDTree
RUN = "/work/nvme/bhsv/sdeep/Runs/Domino/cht_lf_delta_n50_s42"; D = "/work/nvme/bhsv/sdeep/CHT_DM/LF_delta_n50"
T_AMB = 300.0
base = np.load(f"{D}/base.npz"); split = json.load(open(f"{D}/split.json"))
t38 = {f"sample_{int(i):04d}" if not str(i).startswith("sample") else i for i in split["test38"]}
def metr(p, t):
    e = p - t
    return {"rel_l2": float(np.linalg.norm(e) / np.linalg.norm(t)), "rel_rise": float(np.linalg.norm(e) / np.linalg.norm(t - T_AMB)),
            "rmse_K": float(np.sqrt(np.mean(e ** 2))), "max_abs_K": float(np.abs(e).max()), "mean_K": float(e.mean()), "n": int(len(e))}
per, per_base, chk = {}, {}, []
for v in sorted(glob.glob(f"{RUN}/inference/*_volume.vtu")):
    sid = "sample_" + os.path.basename(v).split("sample_")[1][:4]
    m = pv.read(v); xyz = np.asarray(m.points if m.n_points else m.cell_centers().points, float)
    dt_p = np.asarray(m["temperature_pred"], float); dt_t = np.asarray(m["temperature_true"], float)
    ti, tl = base[sid].astype(float); bx = base[sid + "_xyz"].astype(float)
    d, j = cKDTree(bx).query(xyz); assert d.max() < 1e-6, (sid, d.max())
    ti, tl = ti[j], tl[j]
    chk.append(np.abs(ti + dt_t - tl).max())
    per[sid] = metr(ti + dt_p, tl); per_base[sid] = metr(ti, tl)
def summ(P, ids):
    s = {"n": len(ids)}
    for k in ("rel_l2", "rel_rise", "rmse_K", "max_abs_K", "mean_K"):
        a = np.array([P[i][k] for i in ids]); s[k] = {"median": float(np.median(a)), "mean": float(a.mean()), "max": float(a.max())}
    r = np.array([P[i]["rmse_K"] for i in ids]); n = np.array([P[i]["n"] for i in ids])
    s["rmse_K"]["pooled"] = float(np.sqrt(np.sum(r ** 2 * n) / n.sum())); return s
ids = sorted(per); i38 = sorted(set(ids) & t38)
res = {"check_max_abs_K": float(max(chk)), "n_runs": len(ids), "n_test38": len(i38),
       "delta": {"test194": summ(per, ids), "test38": summ(per, i38)},
       "xlf_interp": {"test194": summ(per_base, ids), "test38": summ(per_base, i38)},
       "per_run": per, "worst": sorted(ids, key=lambda i: -per[i]["rmse_K"])[:5]}
json.dump(res, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/cht_delta_eval.json", "w"), indent=1)
print("consistency XLF+dT_true vs LF, max |diff| K:", round(res["check_max_abs_K"], 4), "| runs", len(ids), "| test38", len(i38))
for k in ("delta", "xlf_interp"):
    for sname in ("test194", "test38"):
        s = res[k][sname]
        print(f"{k:10s} {sname}: RMSE median {s['rmse_K']['median']:.2f} mean {s['rmse_K']['mean']:.2f} pooled {s['rmse_K']['pooled']:.2f} max {s['rmse_K']['max']:.2f} K"
              f" | relL2 median {s['rel_l2']['median']*100:.3f} % | rise median {s['rel_rise']['median']*100:.2f} % max {s['rel_rise']['max']*100:.2f} % | max|e| median {s['max_abs_K']['median']:.1f} max {s['max_abs_K']['max']:.1f} K")
print("worst", [(w, round(per[w]["rmse_K"], 2)) for w in res["worst"]])
