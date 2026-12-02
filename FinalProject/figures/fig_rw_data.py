import numpy as np, pandas as pd, pyvista as pv, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.tri as mtri, json, sys
out=sys.argv[1]
plt.rcParams.update({"font.size":13,"axes.spines.top":False,"axes.spines.right":False})
B,O,G="#1f5bb5","#e8692b","#9aa3ad"
lf=pd.read_csv("/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_LF.csv",skipinitialspace=True)
hf=pd.read_csv("/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_HF.csv",skipinitialspace=True)
L=json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/LF/split.json")); H=json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF/split.json"))
lid=set(int(i) for k in ("train","val","test") for i in L[k]); hid=set(int(i) for k in ("train","val","test") for i in H[k])
lf=lf[lf.ID.isin(lid)].rename(columns={"T0":"T0 (K)","P0":"P0 (Pa)"}); hf=hf[hf.ID.isin(hid)]
sp=json.load(open("/work/nvme/bhsv/sdeep/RoundedWedge_DM_v4/HF_n20/split.json")); clean=set(map(int,sp["clean71"]))
print(len(lf),len(hf))
fig,ax=plt.subplots(1,2,figsize=(12,4.6))
for a,(x,y,xl,yl) in zip(ax,[("M","T0 (K)","Mach number","Stagnation temperature T0 [K]"),("M","P0 (Pa)","Mach number","Stagnation pressure P0 [MPa]")]):
    sc=1e-6 if "P0" in y else 1
    a.scatter(lf[x],lf[y]*sc,s=10,c=G,label=f"LF runs ({len(lf)})",lw=0)
    h=hf[~hf.ID.isin(clean)]; a.scatter(h[x],h[y]*sc,s=16,c=B,label=f"HF runs ({len(hf)})",lw=0)
    t=hf[hf.ID.isin(clean)]; a.scatter(t[x],t[y]*sc,s=34,facecolors="none",edgecolors=O,lw=1.4,label="HF test runs (71)")
    a.set_xlabel(xl); a.set_ylabel(yl); a.grid(alpha=.25)
ax[0].legend(frameon=False,loc="upper left",fontsize=11)
fig.tight_layout(); fig.savefig(f"{out}/rw_samples.png",dpi=200)
m=pv.read("/work/nvme/bhsv/sdeep/Runs/Domino/rw_hf_mixw_n100_c1e5/inference/rw_hf_0012_volume.vtu")
p=m.points; k=np.isclose(p[:,0],p[:,0].min(),atol=1e-6); y,z=p[k,1]*1e3,p[k,2]*1e3
tri=mtri.Triangulation(y,z); c=tri.triangles; cy=y[c].mean(1); cz=z[c].mean(1)
L=np.max(np.hypot(y[c]-np.roll(y[c],1,1),z[c]-np.roll(z[c],1,1)),1); tri.set_mask(L>1.5)
fig,ax=plt.subplots(1,3,figsize=(13,4.3))
for a,(f,t,cm) in zip(ax,[("pressure_nd","Pressure  p / (γ Ps M²)","viridis"),("temperature_nd","Temperature  T / T0","inferno"),("velocity_magnitude_nd","Velocity  |V| / V∞","cividis")]):
    v=np.asarray(m[f+"_true"])[k]; im=a.tripcolor(tri,v,shading="gouraud",cmap=cm); a.set_aspect("equal"); a.set_title(t,fontsize=13)
    a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; fig.colorbar(im,ax=a,shrink=.8)
fig.tight_layout(); fig.savefig(f"{out}/rw_fields.png",dpi=200)
