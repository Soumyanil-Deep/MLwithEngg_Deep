import zarr, numpy as np, glob, sys
for s in sorted(glob.glob(sys.argv[1] + "/*/*.zarr")):
    g = zarr.open_group(s, mode="r")
    pd = g["interior"]["point_data"]
    cv = pd["cell_volume"][:]
    print(s.split("/")[-2], s.split("/")[-1], "rows", g["interior"]["points"].shape[0], "fields", sorted(pd.keys()),
          "| cell_volume min %.3g max %.3g sum %.4g m^3 (zero: %d)" % (cv.min(), cv.max(), cv.sum(), (cv <= 0).sum()),
          "| format", g.attrs.get("format_version", g.attrs.get("version")))
