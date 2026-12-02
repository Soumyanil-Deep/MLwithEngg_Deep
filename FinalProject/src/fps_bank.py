"""A bank of K farthest-point-sampled (FPS) subsets per run, one for each start point: per-epoch FPS for training.

For every store in <full>/{train,val,test} (all of them, since the split seeds move runs between splits) this
writes <bank>/<store name>.pt, an int32 tensor (K, n_keep) of interior row indices, sorted per row:

    k = 0      FPS from row 0, exactly the fixed subset of rw_lf_v1 (fps_subset.py); validation always uses it
    k >= 1     FPS after a seeded random permutation of the rows: a random start point, and ties between
               equidistant points broken in a random order. Seed = BANK_SEED * 1_000_003 + run id * 1_000 + k,
               so every subset can be rebuilt exactly.

Training draws subset (epoch + index) mod K for each run (rw_fps_epoch.py), so with K = 200 every one of the
200 epochs sees a different FPS subset of each run, each spread evenly over the domain.

    python fps_bank.py /work/nvme/bhsv/sdeep/RoundedWedge_DM/LF /work/nvme/bhsv/sdeep/RoundedWedge_DM/LF_fps_bank -k 200
    python fps_bank.py ... --probe 3      # timing and how different the subsets are, on 3 runs; writes nothing
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import zarr
from physicsnemo.nn.functional import farthest_point_sampling

BANK_SEED = 2026


def run_id(store: Path) -> int:
    return int(store.name.split("_")[-1].split(".")[0])


def read_points(store: Path) -> torch.Tensor:
    return torch.as_tensor(zarr.open_group(str(store), mode="r")["interior"]["points"][:], dtype=torch.float32)


def perm(n: int, rid: int, k: int) -> torch.Tensor:
    """Row order for subset k: identity for k = 0, a seeded random permutation otherwise."""
    if k == 0:
        return torch.arange(n)
    return torch.randperm(n, generator=torch.Generator().manual_seed(BANK_SEED * 1_000_003 + rid * 1_000 + k))


def subsets(points: torch.Tensor, n_keep: int, rid: int, ks) -> torch.Tensor:
    """Row indices (each row sorted) of FPS subsets ``ks`` of a run, in one batched FPS call (one thread
    block per subset); ``points`` already on the device."""
    perms = torch.stack([perm(points.shape[0], rid, k) for k in ks]).to(points.device)    # (K, N)
    sel = farthest_point_sampling(points[perms], n_keep)                                   # (K, n_keep)
    return torch.sort(torch.gather(perms, 1, sel.to(torch.int64)), dim=1).values


def subset(points: torch.Tensor, n_keep: int, rid: int, k: int) -> torch.Tensor:
    return subsets(points, n_keep, rid, [k])[0]


def probe(stores: list[Path], fraction: float, k: int, device: str) -> None:
    for store in stores:
        pts = read_points(store).to(device)
        n, n_keep = pts.shape[0], int(round(fraction * pts.shape[0]))
        torch.cuda.synchronize() if device == "cuda" else None
        t0 = time.perf_counter()
        bank = list(subsets(pts, n_keep, run_id(store), range(k)).cpu())
        dt = (time.perf_counter() - t0) / k
        seen = torch.zeros(n, dtype=torch.int32)
        cover = {}
        for j, idx in enumerate(bank, 1):
            seen[idx] += 1
            if j in (1, 2, 5, 10, 25, 50, 100, 200, k):
                cover[j] = float((seen > 0).float().mean())
        sets = [set(b.tolist()) for b in bank[:20]]
        jac = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        # Dense mesh (boundary layer, shock): the 10 % of points with the smallest nearest-neighbour distance.
        d = torch.cdist(pts, pts).fill_diagonal_(float("inf")).min(1).values.cpu()
        dense = d <= d.quantile(0.1)
        rand_cover = 1 - (1 - fraction) ** k
        print(f"{store.name}: {n:,} points, {n_keep:,} kept, {dt * 1e3:.1f} ms per subset on {device} ({k} batched)", flush=True)
        print("  points ever selected after j epochs: " + "  ".join(f"{j}: {c:.1%}" for j, c in cover.items())
              + f"   (uniform random 30 %: {rand_cover:.1%} after {k})")
        print(f"  overlap of two FPS subsets (Jaccard, 20 subsets): mean {sum(jac) / len(jac):.3f}, "
              f"min {min(jac):.3f}, max {max(jac):.3f}   (two random 30 % subsets: {fraction / (2 - fraction):.3f})")
        print(f"  densest 10 % of points: selected {float(seen[dense].float().mean()) / k:.1%} of the time, "
              f"ever selected {float((seen[dense] > 0).float().mean()):.1%}; other points "
              f"{float(seen[~dense].float().mean()) / k:.1%} of the time", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("full", type=Path, help="dataset folder with train/ val/ test/ stores (every point)")
    p.add_argument("bank", type=Path, nargs="?")
    p.add_argument("-k", type=int, default=200, help="subsets per run")
    p.add_argument("--fraction", type=float, default=0.3)
    p.add_argument("--probe", type=int, default=0, help="only time and compare subsets on this many runs")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stores = sorted(s for split in ("train", "val", "test") for s in (args.full / split).glob("*.zarr"))
    if args.probe:
        probe(stores[:: max(1, len(stores) // args.probe)][: args.probe], args.fraction, args.k, device)
        return
    args.bank.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, store in enumerate(stores, 1):
        out = args.bank / (store.name[:-5] + ".pt")
        if out.exists():
            continue
        pts = read_points(store).to(device)
        n_keep = int(round(args.fraction * pts.shape[0]))
        bank = subsets(pts, n_keep, run_id(store), range(args.k)).cpu().to(torch.int32)
        torch.save(bank, out.with_suffix(".tmp"))
        out.with_suffix(".tmp").rename(out)
        if i == 1 or i % 50 == 0 or i == len(stores):
            print(f"[{i}/{len(stores)}] {store.name}: {args.k} x {n_keep:,} of {pts.shape[0]:,} ({time.time() - t0:.0f} s)",
                  flush=True)
    (args.bank / "bank.json").write_text(json.dumps({
        "source": str(args.full), "k": args.k, "fraction": args.fraction, "bank_seed": BANK_SEED,
        "k0": "FPS from row 0 (= the fixed rw_lf_v1 subset)",
        "k>=1": "FPS after a seeded random row permutation (random start and tie order)",
        "method": "physicsnemo.nn.functional.farthest_point_sampling"}, indent=1))
    print(f"done -> {args.bank}", flush=True)


if __name__ == "__main__":
    main()
