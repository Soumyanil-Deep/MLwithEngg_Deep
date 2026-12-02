"""CHT LF subset for the data-size study (symlinks, nothing copied):
    python make_cht_lf_n.py 50 10   -> /work/nvme/bhsv/sdeep/CHT_DM/LF_n50/{train,val,test}
Train = N runs drawn (seed 42) from the 178 LF training runs; val = V runs drawn (seed 43) from the 38 LF val runs;
test = every other LF run (the 38 LF test runs + unused train and val runs) (split.json "test38" lists the original 38, common to every LF model). The FPS bank (LF_fps_bank) is keyed by store name and is reused."""
import json, random, sys
from pathlib import Path
SRC = Path("/work/nvme/bhsv/sdeep/CHT_DM/LF")
n, nv = int(sys.argv[1]), int(sys.argv[2])
split = json.loads((SRC / "split.json").read_text())
tr = split["train"][:]; random.Random(42).shuffle(tr)
va = split["val"][:]; random.Random(43).shuffle(va)
sel = {"train": sorted(tr[:n]), "val": sorted(va[:nv]), "test": sorted(split["test"] + tr[n:] + va[nv:])}
where = {i: s for s in ("train", "val", "test") for i in split[s]}
out = SRC.parent / f"LF_n{n}"
for s, ids in sel.items():
    d = out / s; d.mkdir(parents=True, exist_ok=True)
    for i in ids:
        tgt = SRC / where[i] / f"cht_lf_{i}.zarr"; assert tgt.is_dir(), tgt
        link = d / tgt.name
        if not link.exists(): link.symlink_to(tgt)
(out / "split.json").write_text(json.dumps({**sel, "test38": split["test"], "source": str(SRC), "seed": 42}, indent=0))
print(out, {s: len(v) for s, v in sel.items()})
