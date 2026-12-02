"""Test-set summary of the stage-1 runs: rw_lf_v1 (fixed 30 % FPS, split seed 42) and the per-epoch FPS runs
rw_lf_fpsep_s<seed>. Reads each run's inference/metrics.csv (every point of every test run) and the best
validation loss from its log. Writes <runs>/lf_seed_comparison.json and prints a table.

    python3 compare_seeds.py 42 1 2
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

RUNS = Path("/work/nvme/bhsv/sdeep/Runs/Domino")
SPLITS = Path("/work/nvme/bhsv/sdeep/RoundedWedge_DM_splits")
LOGS = Path("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/logs")
FIELDS = {"p": "pressure_nd", "T": "temperature_nd", "V": "velocity_magnitude_nd"}
SUSPECT = "1376"   # LF run whose Fluent fields disagree with its neighbours (see the report)


def summarise(name: str, log: Path | None) -> dict | None:
    f = RUNS / name / "inference" / "metrics.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    out = {"name": name, "n_test": len(rows), "suspect_in_test": any(r["sample"].endswith(SUSPECT) for r in rows)}
    for k, col in FIELDS.items():
        v = [float(r[f"volume/{col}:rel_l2"]) for r in rows]
        w = [float(r[f"volume/{col}:rel_l2"]) for r in rows if not r["sample"].endswith(SUSPECT)]
        worst = max(rows, key=lambda r: float(r[f"volume/{col}:rel_l2"]))
        out[k] = {"median": st.median(v), "mean": st.mean(v), "mean_wo_suspect": st.mean(w),
                  "max": max(v), "worst_run": worst["sample"].split("_")[-1]}
    if log is not None and log.exists():
        text = log.read_text()
        best = re.findall(r"best=([\d.e+-]+)", text)
        test = re.findall(r"Test loss ([\d.e+-]+)", text)
        out["best_val"] = float(best[-1]) if best else None
        out["test_loss"] = float(test[-1]) if test else None
    return out


def where_suspect(seed: int) -> str:
    f = SPLITS / f"s{seed}" / "LF" / "split.json"
    if not f.exists():
        return "?"
    split = json.loads(f.read_text())
    return next((s for s, ids in split.items() if int(SUSPECT) in ids), "absent")


def main() -> None:
    seeds = [int(s) for s in sys.argv[1:]] or [42, 1, 2]
    v1_logs = sorted(LOGS.glob("rw-lf-v1-*.out"))
    runs = [("rw_lf_v1", "fixed 30 % FPS", 42, v1_logs[-1] if v1_logs else None)]
    for s in seeds:
        logs = sorted(LOGS.glob(f"rw-lf-seeds-*.s{s}.out"))
        runs.append((f"rw_lf_fpsep_s{s}", "new FPS 30 % per epoch", s, logs[-1] if logs else None))
    results = []
    print(f"{'run':18} {'sampling':22} {'seed':>4} {'1376 in':>7} {'best val':>9} {'test loss':>9}   "
          + "   ".join(f"{k} median / mean (w/o 1376) / max" for k in FIELDS))
    for name, how, seed, log in runs:
        r = summarise(name, log)
        if r is None:
            print(f"{name:18} {how:22} {seed:>4}  no inference/metrics.csv")
            continue
        r.update(sampling=how, split_seed=seed, suspect_split=where_suspect(seed))
        results.append(r)
        fmt = lambda x: f"{x * 100:.2f}%"
        bv = f"{r['best_val']:.2e}" if r.get("best_val") else "-"
        tl = f"{r['test_loss']:.2e}" if r.get("test_loss") else "-"
        print(f"{name:18} {how:22} {seed:>4} {r['suspect_split']:>7} {bv:>9} {tl:>9}   "
              + "   ".join(f"{fmt(r[k]['median'])} / {fmt(r[k]['mean'])} ({fmt(r[k]['mean_wo_suspect'])}) / "
                           f"{fmt(r[k]['max'])} [{r[k]['worst_run']}]" for k in FIELDS))
    (RUNS / "lf_seed_comparison.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {RUNS / 'lf_seed_comparison.json'}")


if __name__ == "__main__":
    main()
