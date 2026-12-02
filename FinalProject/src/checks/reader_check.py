import sys
sys.path[:0] = ["/projects/bhsv/PHYSICS_NEMO", "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src"]
import torch
from StoreReader import StoreReader, ReadSpec
import rw_fps_epoch
BANK = "/work/nvme/bhsv/sdeep/RoundedWedge_DM/LF_fps_bank"
rw_fps_epoch.enable(BANK)
spec = ReadSpec(interior_fields=("pressure_nd",), interior_window=3973, geometry=False)
for split in ("train", "val"):
    r = StoreReader(f"/work/nvme/bhsv/sdeep/RoundedWedge_DM_splits/s1/LF/{split}", spec)
    r.set_generator(torch.Generator().manual_seed(42))
    for idx in (0, 7):
        name = r._paths[idx].name
        bank = torch.load(f"{BANK}/{name[:-5]}.pt")
        full_src = None
        got = []
        for ep in (1, 2, 3):
            r.set_epoch(ep)
            dm, _ = r[idx]
            got.append(dm.interior.n_points)
            src = set(dm.interior.point_data["source_index"].tolist())
            # bank rows are interior row indices; map to source_index via a full read
            import zarr
            if full_src is None:
                full_src = torch.as_tensor(zarr.open_group(str(r._paths[idx]), mode="r")["interior"]["point_data"]["source_index"][:])
            k = 0 if split == "val" else (ep + idx) % bank.shape[0]
            ok = src == set(full_src[bank[k].long()].tolist())
            print(f"{split} {name} epoch {ep}: {dm.interior.n_points} points, subset k={k} matches: {ok}")
