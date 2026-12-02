"""Train / val / test split of the RoundedWedge stores for one split seed, without copying any store.

The stores written once by prep_rw.py (/work/nvme/bhsv/sdeep/RoundedWedge_DM/{LF,HF}/<split>/*.zarr) hold
every point of every run. For split seed S this makes

    <out>/s<S>/{LF,HF}/{train,val,test}/rw_<fid>_<id>.zarr   symlinks to those stores
    <out>/s<S>/{LF,HF}/split.json                            run ids per split
    <out>/s<S>/{LF,HF}/data_stats.pt                         the repo's statistics over this split's train runs

with the same HF-first rule as before (rw_multifidelity.make_split): HF 70 / 15 / 15 with seed S, LF twins
follow their HF run, LF-only runs 70 / 15 / 15 with seed S + 1. Seed 42 reproduces the split of rw_lf_v1.
Already-finished seeds are skipped, so the job can be resubmitted.

Run inside the container with the repo on the path (see seeds.sbatch):
    python make_seed_split.py 42 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FULL = Path("/work/nvme/bhsv/sdeep/RoundedWedge_DM")
OUT = Path("/work/nvme/bhsv/sdeep/RoundedWedge_DM_splits")
SPLITS = ("train", "val", "test")


def build(seed: int, out: Path) -> None:
    import rw_multifidelity as rw
    from PreprocessingUtils import compute_stats

    split = rw.make_split(seed=seed)
    for fid in ("LF", "HF"):
        dst = out / f"s{seed}" / fid
        if (dst / "data_stats.pt").exists() and (dst / "split.json").exists():
            print(f"s{seed} {fid}: already built", flush=True)
            continue
        stores = {p.name: p.resolve() for s in SPLITS for p in (FULL / fid / s).glob("*.zarr")}
        for s in SPLITS:
            (dst / s).mkdir(parents=True, exist_ok=True)
            for old in (dst / s).glob("*.zarr"):
                old.unlink()
        for i, s in sorted(split[fid].items()):
            name = f"rw_{fid.lower()}_{i:04d}.zarr"
            (dst / s / name).symlink_to(stores.pop(name))
        if stores:
            raise RuntimeError(f"s{seed} {fid}: stores not in the split: {sorted(stores)[:5]}")
        ids = {s: sorted(i for i, t in split[fid].items() if t == s) for s in SPLITS}
        (dst / "split.json").write_text(json.dumps(ids))
        print(f"s{seed} {fid}: " + " / ".join(f"{s} {len(ids[s])}" for s in SPLITS), flush=True)
        compute_stats(dst / "train")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("seeds", type=int, nargs="+")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    for seed in args.seeds:
        build(seed, args.out)


if __name__ == "__main__":
    main()
