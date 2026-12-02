"""Pivoted-QR (error_summary_pivoted_qr.csv) vs the n50 DoMINO models on the QR samples in the n50 test set.
Physical RMSE per sample (Pa, K) and RMSE / stagnation value (P0, T0), as in the QR CSV. Writes checks/qr_compare.json."""
import csv, json, numpy as np
QR = "/projects/bhsv/sdeep/Rounded_Wedge/error_summary_pivoted_qr.csv"
D = "/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4"
q = {}
for r in csv.DictReader(open(QR)):
    q.setdefault(int(r["sample_id"]), {})[r["field"]] = r
per = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/hf_size_runs.json"))
hf = {int(float(r["ID"])): r for r in csv.DictReader(open("/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_HF.csv"), skipinitialspace=True)}
test = set(json.load(open(f"{D}/HF_n50/split.json"))["test"]); lf_train = set(json.load(open(f"{D}/LF/split.json"))["train"])
ids = sorted(set(q) & test); unseen = [i for i in ids if i not in lf_train]
# stagnation values in the QR CSV must equal ours
assert all(abs(float(q[i]["Static_Pressure"]["stagnation_value"]) - float(hf[i]["P0 (Pa)"])) < 1e-3 * float(hf[i]["P0 (Pa)"]) for i in ids)
F = {"pressure": ("Static_Pressure", "pressure_nd", "P0 (Pa)"), "temperature": ("Static_Temperature", "temperature_nd", "T0 (K)")}
M = {"QR": None, "LF+50": "m50", "HF-only 50": "only_n50"}
def rm(m, i, f):
    qf, nf, _ = F[f]
    return float(q[i][qf]["rmse"]) if M[m] is None else per[M[m]][str(i)][nf][1]
res = {"n": len(ids), "n_unseen": len(unseen)}
for name, S in (("all", ids), ("unseen", unseen)):
    res[name] = {}
    for f, (_, _, st) in F.items():
        out = {}
        for m in M:
            a = np.array([rm(m, i, f) for i in S]); s = np.array([float(hf[i][st]) for i in S])
            out[m] = {"rmse_median": float(np.median(a)), "rmse_mean": float(a.mean()), "rmse_pooled": float(np.sqrt(np.mean(a**2))),
                      "rmse_max": float(a.max()), "over_stag_median_pct": float(np.median(a / s) * 100), "over_stag_mean_pct": float(np.mean(a / s) * 100)}
        for m in ("LF+50", "HF-only 50"):
            out[m]["wins_vs_QR"] = int(sum(rm(m, i, f) < rm("QR", i, f) for i in S))
        res[name][f] = out
json.dump(res, open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/qr_compare.json", "w"), indent=1)
for name in ("all", "unseen"):
    print(f"== {name}: n = {len(ids) if name == 'all' else len(unseen)}")
    for f, u in (("pressure", "Pa"), ("temperature", "K")):
        for m, r in res[name][f].items():
            w = f"  wins vs QR {r['wins_vs_QR']}" if "wins_vs_QR" in r else ""
            print(f"  {f:11} {m:10} RMSE median {r['rmse_median']:8.2f} mean {r['rmse_mean']:8.2f} pooled {r['rmse_pooled']:8.2f} max {r['rmse_max']:8.2f} {u}"
                  f" | /stag median {r['over_stag_median_pct']:.4f}% mean {r['over_stag_mean_pct']:.4f}%{w}")
