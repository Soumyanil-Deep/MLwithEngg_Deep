"""Nested HF data-size splits for the "how much HF data is needed" study (stores are symlinks, nothing copied).

    python make_hf_frac.py            -> /work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n{20,50,100}/{train,val,test}

Train / val runs are drawn (seed 42) from the existing HF train / val pools of RoundedWedge_DM_v4/HF, nested:
train 5 c 10 c 20 c 50 c 100, val 1 c 2 c 4 c 10 c 20 (5 and 10 added 25 Nov: python make_hf_frac.py 5:1 10:2). Test = every other HF run (445 / 409 / 349). The original 71 HF test runs are
in every test set: their flight conditions were in neither the LF nor the HF training of any model ("clean71").
The other test runs share flight conditions with LF training runs (LF id i = HF id i), so the LF model has seen
them at low fidelity.
"""
import json, random, sys
from pathlib import Path

SRC = Path("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF")
SIZES = [(20, 4), (50, 10), (100, 20)]
if len(sys.argv) > 1:                      # e.g. python make_hf_frac.py 5:1 10:2   (only these sizes)
    SIZES = [tuple(int(x) for x in a.split(":")) for a in sys.argv[1:]]
split = json.loads((SRC / "split.json").read_text())
where = {i: s for s in ("train", "val", "test") for i in split[s]}
tr, va = split["train"][:], split["val"][:]
random.Random(42).shuffle(tr); random.Random(43).shuffle(va)
for nt, nv in SIZES:
    out = SRC.parent / f"HF_n{nt}"
    sel = {"train": sorted(tr[:nt]), "val": sorted(va[:nv])}
    used = set(sel["train"]) | set(sel["val"])
    sel["test"] = sorted(i for i in where if i not in used)
    for s, ids in sel.items():
        d = out / s; d.mkdir(parents=True, exist_ok=True)
        for i in ids:
            link, tgt = d / f"rw_hf_{i:04d}.zarr", SRC / where[i] / f"rw_hf_{i:04d}.zarr"
            assert tgt.is_dir(), tgt
            if not link.exists(): link.symlink_to(tgt)
    (out / "split.json").write_text(json.dumps({**sel, "clean71": sorted(split["test"]), "source": str(SRC)}, indent=0))
    print(out, {s: len(v) for s, v in sel.items()}, "clean71 in test:", set(split["test"]) <= set(sel["test"]))
