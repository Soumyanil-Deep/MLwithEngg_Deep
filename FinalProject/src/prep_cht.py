"""Preprocess the CHT XLF or LF runs (solid temperature) into DomainMesh stores with the LF-first split.

Uses the repo's writer and statistics (as prep_rw.py does). Run inside the container (prep_cht.sbatch):

    python prep_cht.py XLF /work/nvme/bhsv/sdeep/CHT_DM/XLF --max-workers 14
    python prep_cht.py LF  /work/nvme/bhsv/sdeep/CHT_DM/LF  --max-workers 14
    python prep_cht.py LF  /tmp/x --limit 2          # test on two runs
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
    p.add_argument("fidelity", choices=["LF", "XLF"])
    p.add_argument("out", type=Path)
    p.add_argument("--stl", type=Path, default=HERE / "cht_solid.stl")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only the first N runs (test)")
    args = p.parse_args()

    from PreprocessingUtils import DomainMeshWriter, compute_stats, run_preprocess
    import cht_multifidelity as cht

    if not args.stl.exists():
        print(f"writing {cht.write_solid_stl(args.stl)}", flush=True)
    if any((args.out / s).exists() for s in ("train", "val", "test")):
        raise SystemExit(f"{args.out} already holds a split; pass a new folder")
    split = cht.make_split()[args.fidelity]
    run_ids = sorted(split)[: args.limit]
    template = f"cht_{args.fidelity.lower()}_{{run_id}}"

    source = cht.make_source(args.fidelity, args.stl)
    sink = DomainMeshWriter(args.out, naming_template=template, knn_k=12)
    run_preprocess(source, sink, max_workers=args.max_workers, run_ids=run_ids)

    for s in ("train", "val", "test"):
        (args.out / s).mkdir()
    for i in run_ids:
        name = template.format(run_id=i) + ".zarr"
        shutil.move(str(args.out / name), str(args.out / split[i] / name))
    (args.out / "split.json").write_text(json.dumps({s: [i for i in run_ids if split[i] == s] for s in ("train", "val", "test")}))
    print({s: sum(split[i] == s for i in run_ids) for s in ("train", "val", "test")}, flush=True)
    compute_stats(args.out / "train")


if __name__ == "__main__":
    main()
