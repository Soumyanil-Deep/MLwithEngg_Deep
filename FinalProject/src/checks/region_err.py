"""Relative L2 per test run in the densest 10 % of points (smallest nearest-neighbour spacing) and the rest.
Median over every test run, run 1376 included (since 18 Nov)."""
import glob, json, sys
import numpy as np, pyvista as pv
from scipy.spatial import cKDTree
F = ["pressure_nd", "temperature_nd", "velocity_magnitude_nd"]
out = {}
for run in sys.argv[1:]:
    res = {f: {"dense": [], "rest": []} for f in F}
    for v in sorted(glob.glob(f"/work/nvme/bhsv/sdeep/Runs/Domino/{run}/inference/*_volume.vtu")):
        m = pv.read(v); p = np.asarray(m.points)
        d = cKDTree(p).query(p, k=2)[0][:, 1]; dense = d <= np.quantile(d, 0.1)
        for f in F:
            t = np.asarray(m[f + "_true"], float); e = np.asarray(m[f + "_pred"], float) - t
            for k, s in (("dense", dense), ("rest", ~dense)):
                res[f][k].append(np.linalg.norm(e[s]) / np.linalg.norm(t[s]))
    out[run] = {f: {k: float(np.median(x)) for k, x in r.items()} for f, r in res.items()}
    print(run, {f: {k: f"{x*100:.3f}%" for k, x in r.items()} for f, r in out[run].items()})
json.dump(out, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/region_err.json", "w"), indent=1)
