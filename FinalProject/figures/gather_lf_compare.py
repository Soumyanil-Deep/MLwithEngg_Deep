"""Stage-1 sampling comparison for the report: loss per epoch and per-run test metrics of the five LF models."""
import csv, json, re
RUNS = "/work/nvme/bhsv/sdeep/Runs/Domino"
LOGS = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs"
MODELS = {"v1": ("rw_lf_v1", f"{LOGS}/rw-lf-v1-23831978.out"),
          "fpsep": ("rw_lf_fpsep_s42", f"{LOGS}/rw-lf-seeds-24034749.s42.out"),
          "mix": ("rw_lf_mix_s42", f"{LOGS}/rw-lf-mix-24043450.out"),
          "full": ("rw_lf_full_s42", f"{LOGS}/rw-lf-full-24107006.out"),
          "mixw": ("rw_lf_mixw_s42", f"{LOGS}/rw-lf-mixw-24199612.out")}
out = {}
for k, (run, log) in MODELS.items():
    text = open(log).read()
    ep = [[int(m[1]), float(m[2]), float(m[3])] for m in re.finditer(r"epoch (\d+)/200\s+train=([\d.e-]+)\s+val=([\d.e-]+)", text)]
    secs = [float(s) for s in re.findall(r"epoch \d+/200 .*?\(([\d.]+)s,", text)]
    test = re.findall(r"Test loss ([\d.e+-]+)", text)
    runs = [{"id": r["sample"].split("_")[-1], "p": float(r["volume/pressure_nd:rel_l2"]),
             "T": float(r["volume/temperature_nd:rel_l2"]), "V": float(r["volume/velocity_magnitude_nd:rel_l2"])}
            for r in csv.DictReader(open(f"{RUNS}/{run}/inference/metrics.csv"))]
    best = min(ep, key=lambda e: e[2])
    out[k] = {"run": run, "epochs": ep, "runs": runs, "best_val": best[2], "best_epoch": best[0],
              "test_loss": float(test[-1]) if test else None, "median_epoch_s": sorted(secs)[len(secs) // 2]}
    print(k, len(ep), len(runs), best, out[k]["test_loss"], out[k]["median_epoch_s"])
out["rmse"] = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/rmse.json"))
out["region"] = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/region_err.json"))
json.dump(out, open("lf_compare.json", "w"))
