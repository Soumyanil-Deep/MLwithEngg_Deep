import numpy as np, pyvista as pv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
OUT="/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/figures"
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False})
B,O,D,G="#1f5bb5","#e8692b","#15233F","#9aa3ad"
def dim(ax,p1,p2,txt,off=(0,0),c=D,fs=12,rot=0):
    ax.annotate("",xy=p2,xytext=p1,arrowprops=dict(arrowstyle="<->",color=c,lw=1.3,shrinkA=0,shrinkB=0))
    ax.text((p1[0]+p2[0])/2+off[0],(p1[1]+p2[1])/2+off[1],txt,ha="center",va="center",fontsize=fs,color=c,rotation=rot,
            bbox=dict(fc="white",ec="none",pad=1.5))
def edges2d(mesh,i,j):
    e=mesh.extract_all_edges(); L=e.lines.reshape(-1,3)[:,1:]; P=e.points*1e3
    return LineCollection(np.stack([P[L[:,0]][:,[i,j]],P[L[:,1]][:,[i,j]]],1),lw=.35,color=G)
# ---------- CHT solid (old dataset)
def block(path,k):
    mb=pv.read(path); b=mb[k]
    while isinstance(b,pv.MultiBlock): b=b[0]
    return b
lf=block("/projects/bhsv/sdeep/VTM_DATA_abstract/LF_vtm_data/VTM_0000/0000.vtm",0)
fl=block("/projects/bhsv/sdeep/VTM_DATA_abstract/LF_vtm_data/VTM_0000/0000.vtm",1)
fig,ax=plt.subplots(1,2,figsize=(14,4.6),gridspec_kw=dict(width_ratios=[1.25,1]))
a=ax[0]
sl=fl.slice(normal="z",origin=(0,0,0.0112)); a.add_collection(edges2d(sl,0,1))
ss=lf.slice(normal="z",origin=(0,0,0.0112)); lc=edges2d(ss,0,1); lc.set_color(O); lc.set_linewidth(.5); a.add_collection(lc)
a.fill([0,38.1,38.1,0],[0,0,6,6],color=O,alpha=.18,lw=0)
a.set_xlim(-45,42); a.set_ylim(-9,53); a.set_aspect("equal"); a.set_xlabel("x [mm]"); a.set_ylabel("y [mm]")
a.annotate("",xy=(-30,30),xytext=(-44,30),arrowprops=dict(arrowstyle="-|>",color=B,lw=2.5)); a.text(-44,33,"Mach 4.64 gas\nT0 850 K",color=B,fontsize=11,va="bottom")
a.text(0,24,"fluid domain (LF mesh shown)\n80 × 50 × 22.5 mm",fontsize=11,color=D,ha="center")
a.annotate("solid 38.1 × 6 × 22.5 mm\nfluid interface: top face + rounded leading edge",xy=(22,5.5),xytext=(4,13),fontsize=10.5,color=O,arrowprops=dict(arrowstyle="-",color=O,lw=1.2),bbox=dict(fc="white",ec="none",pad=1.5))
dim(a,(0,-4.5),(38.1,-4.5),"38.1 mm"); dim(a,(40.5,0),(40.5,6),"6",off=(1.6,0))
a.set_title("CHT solid: side view (mid-plane z = 11.2 mm)",loc="left",fontsize=13)
a=ax[1]
f=lf.slice(normal="y",origin=(0,0.003,0)); a.add_collection(edges2d(f,0,2))
a.set_xlim(-4,43); a.set_ylim(-5,26); a.set_aspect("equal"); a.set_xlabel("x [mm]  (flow →)"); a.set_ylabel("z [mm]")
dim(a,(0,-2.5),(38.1,-2.5),"38.1 mm"); dim(a,(40.5,0),(40.5,22.5),"22.5 mm",off=(0,0),rot=90)
a.set_title("CHT solid: LF mesh, plan view (y = 3 mm)",loc="left",fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/geom_cht.png",dpi=200); plt.close(fig)
# ---------- Rounded wedge
m=pv.read("/projects/bhsv/sdeep/Rounded_Wedge/HF_vtu/0000.vtu"); ml=pv.read("/projects/bhsv/sdeep/Rounded_Wedge/LF_vtu/0001.vtu")
s=m.slice(normal="x",origin=(0,0,0)); sL=ml.slice(normal="x",origin=(0,0,0))
bd=s.extract_feature_edges(boundary_edges=True,feature_edges=False,manifold_edges=False,non_manifold_edges=False); P=bd.points*1e3
inner=P[(np.abs(P[:,1])<12)&(P[:,2]<10)&(P[:,2]>-33.5)]
zt=inner[:,2].max(); tip=inner[inner[:,2]>zt-1.0]
A=np.c_[2*tip[:,2],np.ones(len(tip))]; bb=tip[:,1]**2+tip[:,2]**2; zc,c0=np.linalg.lstsq(A,bb,rcond=None)[0]; R=np.sqrt(c0+zc**2)
hw=np.abs(inner[np.abs(inner[:,2]+33.0)<1.0,1]).max()
hw_mid=np.abs(inner[np.abs(inner[:,2]+17.0)<0.6,1]).max()
print(f"nose tip z {zt:.2f} mm, nose radius {R:.2f} mm, base half-width {hw:.2f} mm, half-width at z=-17: {hw_mid:.2f}")
fig,ax=plt.subplots(1,2,figsize=(14,5.6))
for a,mm,tt in ((ax[0],s,f"HF mesh: 89,516 points, 44,320 hexahedra"),(ax[1],sL,f"LF mesh: 13,244 points, 6,460 hexahedra")):
    a.add_collection(edges2d(mm,1,2)); a.set_xlim(-50,50); a.set_ylim(-38,28); a.set_aspect("equal"); a.set_xlabel("y [mm]"); a.set_ylabel("z [mm]"); a.set_title(tt,loc="left",fontsize=13)
a=ax[0]
dim(a,(-44.1,-36),(44.1,-36),"88.2 mm"); dim(a,(47,-33.6),(47,23.55),"57.2 mm",rot=90)
a.annotate("",xy=(-42,6),xytext=(-42,19),arrowprops=dict(arrowstyle="-|>",color=B,lw=2.5)); a.text(-49,3,"free stream\nM 2.7–6.4",color=B,fontsize=11,va="top")
a.annotate(f"nose radius {R:.1f} mm",xy=(0,zt),xytext=(14,10),arrowprops=dict(arrowstyle="-",color=O,lw=1.2),color=O,fontsize=11)
a.annotate("",xy=(hw,-30),xytext=(-hw,-30),arrowprops=dict(arrowstyle="<->",color=O,lw=1.3,shrinkA=0,shrinkB=0)); a.annotate(f"body width {2*hw:.0f} mm",xy=(hw,-30),xytext=(12,-24),color=O,fontsize=11,arrowprops=dict(arrowstyle="-",color=O,lw=1),bbox=dict(fc="white",ec="none",pad=1.5))
a.text(-48,-31,"slab 12 mm thick in x\n(one cell layer)",fontsize=10,color=D)
fig.tight_layout(); fig.savefig(f"{OUT}/geom_rw.png",dpi=200); plt.close(fig)
