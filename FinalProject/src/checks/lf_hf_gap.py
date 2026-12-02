import glob, json, numpy as np, pyvista as pv
from scipy.spatial import cKDTree
R="/work/nvme/bhsv/sdeep/Runs/Domino"
F=["pressure_nd","temperature_nd","velocity_magnitude_nd"]
lf={int(v.split("/")[-1].split("_")[2]):v for v in glob.glob(f"{R}/rw_lf_mixw_s42/inference/*_volume.vtu")}
hf={int(v.split("/")[-1].split("_")[2]):v for v in glob.glob(f"{R}/rw_lf_mixw_s42/on_hf/*_volume.vtu")}
ids=sorted(set(lf)&set(hf)); gap={f:[] for f in F}; mod={f:[] for f in F}; bias={f:[] for f in F}
for i in ids:
    a,b=pv.read(lf[i]),pv.read(hf[i]); j=cKDTree(a.points).query(b.points)[1]
    for f in F:
        th=np.asarray(b[f+"_true"],float); tl=np.asarray(a[f+"_true"],float)[j]; ph=np.asarray(b[f+"_pred"],float)
        gap[f].append(np.linalg.norm(tl-th)/np.linalg.norm(th)); mod[f].append(np.linalg.norm(ph-th)/np.linalg.norm(th))
        bias[f].append(np.mean(ph-th)/np.mean(th))
r={"n":len(ids),**{f:{"lf_truth_vs_hf_median":float(np.median(gap[f])),"lf_model_vs_hf_median":float(np.median(mod[f])),"bias_median":float(np.median(bias[f]))} for f in F}}
print(json.dumps(r,indent=1)); json.dump(r,open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/lf_hf_gap.json","w"),indent=1)
