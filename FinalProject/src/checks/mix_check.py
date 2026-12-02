"""Sampler check for rw_lf_mix: every training read = FPS subset k of that epoch + weighted extra points."""
import sys
sys.path[:0] = ["/projects/bhsv/PHYSICS_NEMO", "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src"]
import torch
from StoreReader import StoreReader, ReadSpec
import rw_fps_epoch
# python checks/mix_check.py [dataset folder] [bank] [points per read]   (default: the LF v4 stores, 7,946)
D = sys.argv[1] if len(sys.argv) > 1 else "/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/LF"
BANK = sys.argv[2] if len(sys.argv) > 2 else D + "_fps_bank"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 7946
FIELD = sys.argv[4] if len(sys.argv) > 4 else "pressure_nd"   # any stored interior field
rw_fps_epoch.enable(BANK, 0.3, 0.5)
spec = ReadSpec(interior_fields=(FIELD, "cell_volume"), interior_window=N * 8, geometry=False)
r = StoreReader(f"{D}/train", spec)
r.set_generator(torch.Generator().manual_seed(42))
ok = True
for idx in (0, 5):
    name = r._paths[idx].name
    bank = torch.load(f"{BANK}/{name[:-5]}.pt")
    import zarr
    g = zarr.open_group(str(r._paths[idx]), mode="r")["interior"]["point_data"]
    src_all = torch.as_tensor(g["source_index"][:]); cv_all = torch.as_tensor(g["cell_volume"][:]).double()
    prev = None
    for ep in (1, 2):
        r.set_epoch(ep)
        dm, _ = r[idx]
        src = dm.interior.point_data["source_index"]
        k = (ep + idx) % bank.shape[0]
        fps = set(src_all[bank[k].long()].tolist())
        extra = [i for i in src.tolist() if i not in fps]
        has_fps = fps <= set(src.tolist())
        rest = torch.ones(len(src_all), dtype=torch.bool); rest[bank[k].long()] = False
        sel = torch.isin(src_all, torch.tensor(extra))
        print(f"{name} epoch {ep}: {len(src)} points = FPS k={k} ({len(fps)}, all present: {has_fps}) + {len(extra)} extra | "
              f"mean cell volume of extra points / of the points FPS left out: {cv_all[sel].mean() / cv_all[rest].mean():.2f} "
              f"(uniform over rows ~1, p = 0.5 > 1)")
        ok &= len(src) == N and has_fps and len(extra) == N - len(fps)
        if prev is not None:
            print(f"  epochs 1 and 2 share {len(set(src.tolist()) & prev) / N:.0%} of points")
        prev = set(src.tolist())
sys.exit(0 if ok else 1)
