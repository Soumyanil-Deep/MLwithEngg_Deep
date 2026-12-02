import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
B,O,G,D="#1f5bb5","#e8692b","#6b7280","#15233F"
fig,ax=plt.subplots(figsize=(12,6.2)); ax.set_xlim(0,12); ax.set_ylim(0,6.2); ax.axis("off")
def box(x,y,w,h,t,c,fc="#ffffff",fs=11,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec=c,lw=1.8))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=D,fontweight="bold" if bold else "normal",wrap=True)
def arr(x1,y1,x2,y2,c=G): ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=1.6))
box(0.1,4.9,2.3,1.1,"Fluent CFD runs\nLF (many) and HF (few)\nsame inputs",G,fc="#f3f4f6",bold=True)
box(2.9,4.9,2.6,1.1,"Preprocess\nVTU → Zarr stores, split runs,\nnormalise, FPS point banks",G)
box(6.0,4.9,2.6,1.1,"Global inputs per run\n(k₀, k₁, k₃, q_side, q_back)\nor (Mach, T0, P0)",G)
box(9.1,4.9,2.8,1.1,"DoMINO neural operator\ngeometry + point + inputs\n→ field at each point",G,fc="#f3f4f6",bold=True)
arr(2.4,5.45,2.9,5.45); arr(5.5,5.45,6.0,5.45); arr(8.6,5.45,9.1,5.45)
ax.text(0.1,4.3,"Three ways to reach a high-fidelity prediction",fontsize=13,fontweight="bold",color=D)
y=2.75
box(0.1,y,3.7,1.25,"A. Direct HF\ntrain on HF runs only, random start\n(N3; rounded-wedge “HF only”)",D)
box(4.15,y,3.7,1.25,"B. Correction (ΔT)\nlearn ΔT = T_HF − T_LF on HF runs;\nT̂_HF = T_LF(new run) + ΔT̂   (N2, N2a)",O)
box(8.2,y,3.7,1.25,"C. Transfer learning\npre-train on LF runs, then fine-tune\nall weights on HF runs (N1 → FT)",B)
for x in (1.95,6.0,10.05): arr(x,4.2,x,y+1.27)
box(0.1,0.6,3.7,1.4,"Needs: inputs only\nRisk: few HF runs → over-fit,\nno physics prior",D,fc="#eef0f4",fs=10.5)
box(4.15,0.6,3.7,1.4,"Needs: an LF simulation of every\nnew run at prediction time\nPrior: LF field itself",O,fc="#fdf0e8",fs=10.5)
box(8.2,0.6,3.7,1.4,"Needs: inputs only\nPrior: LF physics stored in the\nnetwork weights",B,fc="#e8eef8",fs=10.5)
for x in (1.95,6.0,10.05): arr(x,y,x,2.02)
ax.text(6,0.15,"Evaluation: held-out HF test runs never used for training or model selection; MAE / RMSE (K) and relative L2 error",ha="center",fontsize=10.5,color=G)
fig.tight_layout(); fig.savefig("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/figures/fig_flow.png",dpi=200)
