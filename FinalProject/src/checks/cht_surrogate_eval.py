"""Inputs-only surrogate for CHT case: T_LF_pred = XLF-model prediction at the LF cells + learned dT.
Compares with the correction model on the simulated XLF field, the XLF-model alone, on 194 test runs and the clean 38."""
import glob, json, os, numpy as np, pyvista as pv
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
X2 = "/work/nvme/bhsv/sdeep/Runs/Domino/cht_xlf_s42_onXLF194/inference"
X = "/work/nvme/bhsv/sdeep/Runs/Domino/cht_xlf_s42_onLF/inference"; DT = "/work/nvme/bhsv/sdeep/Runs/Domino/cht_lf_delta_n50_s42/inference"
base = np.load("/work/nvme/bhsv/sdeep/CHT_DM/LF_delta_n50/base.npz"); split = json.load(open("/work/nvme/bhsv/sdeep/CHT_DM/LF_delta_n50/split.json"))
t38 = set(split["test38"])
def metr(p, t):
    e = p - t
    return dict(rmse=float(np.sqrt(np.mean(e**2))), mx=float(np.abs(e).max()), rise=float(np.linalg.norm(e) / np.linalg.norm(t - 300)), rel=float(np.linalg.norm(e) / np.linalg.norm(t)))
per = {"surrogate_tps": {}, "xlf_model_tps": {}, "surrogate": {}, "xlf_model": {}, "corr_sim_xlf": {}, "xlf_sim": {}}
for v in sorted(glob.glob(f"{X}/*_volume.vtu")):
    sid = "sample_" + os.path.basename(v).split("sample_")[1][:4]
    mx = pv.read(v); xyz = np.asarray(mx.points, float); txp = np.asarray(mx["temperature_pred"], float); tl = np.asarray(mx["temperature_true"], float)
    md = pv.read(glob.glob(f"{DT}/*{sid}*_volume.vtu")[0]); j = cKDTree(np.asarray(md.points, float)).query(xyz)
    assert j[0].max() < 1e-7; dtp = np.asarray(md["temperature_pred"], float)[j[1]]
    jb = cKDTree(base[sid + "_xyz"].astype(float)).query(xyz)[1]; ti, tlb = base[sid].astype(float)[:, jb]
    assert np.abs(tlb - tl).max() < 1e-3
    m2 = pv.read(f"{X2}/cht_xlf_{sid}_volume.vtu"); px = np.asarray(m2.points, float) * 1e3
    tps = RBFInterpolator(px, np.asarray(m2["temperature_pred"], float), kernel="thin_plate_spline", degree=1)(xyz * 1e3)
    per["surrogate_tps"][sid] = metr(tps + dtp, tl); per["xlf_model_tps"][sid] = metr(tps, tl)
    per["surrogate"][sid] = metr(txp + dtp, tl); per["xlf_model"][sid] = metr(txp, tl)
    per["corr_sim_xlf"][sid] = metr(ti + dtp, tl); per["xlf_sim"][sid] = metr(ti, tl)
ids = sorted(per["surrogate"]); i38 = [i for i in ids if i in t38]
out = {}
for k, P in per.items():
    for name, S in (("test194", ids), ("test38", i38)):
        r = np.array([P[i]["rmse"] for i in S]); m = np.array([P[i]["mx"] for i in S]); ri = np.array([P[i]["rise"] for i in S])
        out.setdefault(k, {})[name] = dict(n=len(S), rmse_median=float(np.median(r)), rmse_mean=float(r.mean()), rmse_pooled=float(np.sqrt(np.mean(r**2))), rmse_max=float(r.max()),
                                           max_median=float(np.median(m)), max_max=float(m.max()), rise_median=float(np.median(ri)) * 100,
                                           worst=S[int(np.argmax(r))])
        o = out[k][name]; print(f"{k:13s} {name}: RMSE median {o['rmse_median']:.2f} mean {o['rmse_mean']:.2f} pooled {o['rmse_pooled']:.2f} max {o['rmse_max']:.2f} K | max|e| med {o['max_median']:.1f} max {o['max_max']:.1f} | rise {o['rise_median']:.2f}% | worst {o['worst']}")
json.dump(dict(summary=out, per_run=per), open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/cht_surrogate_eval.json", "w"), indent=1)
