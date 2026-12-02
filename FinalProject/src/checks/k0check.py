import sys; sys.path.insert(0, "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src")
import torch, zarr
from pathlib import Path
from fps_bank import subset, read_points, run_id
for fid, name in (("LF", "train/rw_lf_0001.zarr"), ("LF", "val/rw_lf_0030.zarr")):
    full = Path(f"/work/nvme/bhsv/sdeep/RoundedWedge_DM/{fid}/{name}")
    old = Path(f"/work/nvme/bhsv/sdeep/RoundedWedge_DM_fps30/{fid}/{name}")
    pts = read_points(full).cuda()
    k0 = subset(pts, int(round(0.3 * pts.shape[0])), run_id(full), 0).cpu()
    fsrc = torch.as_tensor(zarr.open_group(str(full), mode="r")["interior"]["point_data"]["source_index"][:])
    osrc = torch.as_tensor(zarr.open_group(str(old), mode="r")["interior"]["point_data"]["source_index"][:])
    print(name, "k=0 equals the rw_lf_v1 fixed subset:", set(fsrc[k0].tolist()) == set(osrc.tolist()))
# batched == one at a time
from fps_bank import subsets
full = Path("/work/nvme/bhsv/sdeep/RoundedWedge_DM/LF/train/rw_lf_0001.zarr"); pts = read_points(full).cuda()
b = subsets(pts, 3973, 1, range(5)); print("batched == single:", all(torch.equal(b[k], subset(pts, 3973, 1, k)) for k in range(5)))
