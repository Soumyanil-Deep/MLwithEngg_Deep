"""Stage-1 results for the report: loss per epoch (from the job log) and per-run test metrics."""
import csv, json, re
LOG = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs/rw-lf-v1-23831978.out"
MET = "/work/nvme/bhsv/sdeep/Runs/Domino/rw_lf_v1/inference/metrics.csv"
ep = [tuple(map(float, m.groups())) for m in re.finditer(
    r"epoch (\d+)/200\s+train=([\d.e-]+)\s+val=([\d.e-]+)", open(LOG).read())]
runs = []
for r in csv.DictReader(open(MET)):
    runs.append({"id": r["sample"].split("_")[-1],
                 "p": float(r["volume/pressure_nd:rel_l2"]), "T": float(r["volume/temperature_nd:rel_l2"]),
                 "V": float(r["volume/velocity_magnitude_nd:rel_l2"])})
json.dump({"epochs": [[int(e), t, v] for e, t, v in ep], "runs": runs}, open("lf_results.json", "w"))
print(len(ep), len(runs), ep[0], ep[-1])
