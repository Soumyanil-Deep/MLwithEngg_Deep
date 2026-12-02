"""Preprocess the WedgeDuct LF or HF runs into DomainMesh stores with one seeded split for both fidelities.

Uses the repo's writer and statistics (as prep_rw.py does), so the stores are what ``CLI.py train`` reads.
Run inside the container with the repo and this folder on the path (prep_wd.sbatch):

    python prep_wd.py LF /work/nvme/bhsv/sdeep/WedgeDuct_DM/LF --max-workers 12
    python prep_wd.py HF /work/nvme/bhsv/sdeep/WedgeDuct_DM/HF --max-workers 12
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fidelity", choices=["LF", "HF"])
    p.add_argument("out", type=Path)
    p.add_argument("--stl", type=Path, default=HERE / "wedge_duct.stl")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only the first N runs (test)")
    args = p.parse_args()

    from PreprocessingUtils import DomainMeshWriter, compute_stats, run_preprocess
    import wd_multifidelity as wd

    if not args.stl.exists():
        print(f"writing {wd.write_duct_stl(args.stl)}", flush=True)
    if any((args.out / s).exists() for s in ("train", "val", "test")):
        raise SystemExit(f"{args.out} already holds a split; pass a new folder")
    split = wd.make_split()
    ids = sorted(split)[: args.limit]
    template = f"wd_{args.fidelity.lower()}_{{run_id}}"

    source = wd.make_source(args.fidelity, args.stl)
    sink = DomainMeshWriter(args.out, naming_template=template, knn_k=12)
    run_preprocess(source, sink, max_workers=args.max_workers, run_ids=ids)

    for s in ("train", "val", "test"):
        (args.out / s).mkdir()
    for i in ids:
        name = template.format(run_id=i) + ".zarr"
        shutil.move(str(args.out / name), str(args.out / split[i] / name))
    (args.out / "split.json").write_text(json.dumps({s: [i for i in ids if split[i] == s] for s in ("train", "val", "test")}))
    print({s: sum(split[i] == s for i in ids) for s in ("train", "val", "test")}, flush=True)
    compute_stats(args.out / "train")


if __name__ == "__main__":
    main()
