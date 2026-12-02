"""Preprocess the RoundedWedge LF or HF runs into DomainMesh stores with the shared HF-first split.

Uses the repo's own writer and statistics, so the stores are exactly what ``CLI.py train`` reads; only the split
differs from ``CLI.py prep`` (its split is random per dataset, which would not keep LF and HF consistent).

Run inside the container with the repo on the path, e.g. on a CPU node:
    srun -A bhsv-delta-cpu -p cpu -c 16 --mem 64G -t 1:00:00 apptainer exec --bind "${BIND:-/projects/bhsv,/work/nvme/bhsv}" \
        /projects/bhsv/PHYSICS_NEMO/physicsnemo_26.08.sif env PYTHONPATH=/projects/bhsv/PHYSICS_NEMO:/projects/bhsv/PHYSICS_NEMO/Preprocessing:/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src \
        python /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/prep_rw.py LF /work/nvme/bhsv/sdeep/RoundedWedge_DM/LF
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
    p.add_argument("--stl", type=Path, default=HERE / "wedge_body.stl")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only the first N runs (test)")
    args = p.parse_args()

    import Datasets
    from PreprocessingUtils import DomainMeshWriter, compute_stats, run_preprocess
    import rw_multifidelity as rw

    if not args.stl.exists():
        print(f"writing {rw.write_wedge_stl(args.stl)}", flush=True)
    if any((args.out / s).exists() for s in ("train", "val", "test")):
        raise SystemExit(f"{args.out} already holds a split; pass a new folder")
    split = rw.make_split()[args.fidelity]
    ids = sorted(split)[: args.limit]
    template = f"rw_{args.fidelity.lower()}_{{run_id}}"

    source = rw.make_source(args.fidelity, args.stl)
    sink = DomainMeshWriter(args.out, naming_template=template, knn_k=12)
    run_preprocess(source, sink, max_workers=args.max_workers, run_ids=[f"{i:04d}" for i in ids],
                   initializer=Datasets.load_plugins, initargs=([str(HERE / "rw_multifidelity.py")],))

    for s in ("train", "val", "test"):
        (args.out / s).mkdir()
    for i in ids:
        name = template.format(run_id=f"{i:04d}") + ".zarr"
        shutil.move(str(args.out / name), str(args.out / split[i] / name))
    (args.out / "split.json").write_text(json.dumps({s: [i for i in ids if split[i] == s] for s in ("train", "val", "test")}))
    print({s: sum(split[i] == s for i in ids) for s in ("train", "val", "test")}, flush=True)
    compute_stats(args.out / "train")


if __name__ == "__main__":
    main()
