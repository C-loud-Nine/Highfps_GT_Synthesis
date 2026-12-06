"""Regenerate Figures 2-10 of the paper from the result tables in ../results.
Figure 1 (pipeline) is built from figures/pipeline/fig_pipeline.tex with pdflatex.
Usage: python figures/make_figures.py   (writes figures/out/Figure_N.pdf)
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
RES1 = os.path.join(HERE, "..", "results", "run1_320px") + os.sep
RES2 = os.path.join(HERE, "..", "results", "run2_160px_main") + os.sep
OUT = os.path.join(HERE, "out") + os.sep
os.makedirs(OUT, exist_ok=True)

# ======== Figures 2, 4, 5
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.titlesize":8,"legend.fontsize":6.5})
R=RES1; O=OUT
# one palette for the whole paper
M={"Conventional":"#B8B8B8","Duration weighting":"#F2CC8F","Blind upsampling":"#81B29A","Crossfade":"#A9C5E8","Label only":"#CDB4DB","Input only":"#9FC5C7","TAR (proposed)":"#E07A5F","Oracle":"#3D405B"}
EDGE="#5f5f5f"
REC,MISS,LAB="#3D405B","#D3D3D3","#4F8A6E"
DEV={"uni":"#81B29A","red17":"#E9B86A","red13":"#3D405B"}

# ---- anatomy of one exposure
T=np.array([0,1,2,3,4,5,6,8,9,10,11,13,14,16,18,20,22,24]); K=24
fig,ax=plt.subplots(3,1,figsize=(7.0,2.5),sharex=True)
miss=np.setdiff1d(np.arange(K+1),T); c=K//2; mid=T[len(T)//2]; m=np.mean(T)
rows=["Capture (container time)","Conventional pair","Timing-aware resampling"]
for r,a in enumerate(ax):
    a.set_ylim(-1.05,1.05); a.set_yticks([]); a.spines["left"].set_visible(False); a.axvspan(-0.5,K+0.5,color="#f4f6f9",zorder=0)
    a.text(-1.0,0,rows[r],ha="right",va="center",fontsize=8)
for k in range(K+1):
    ax[0].plot([k,k],[-0.45,0.45],color=REC if k in T else MISS,lw=2.2 if k in T else 1.1,ls="-" if k in T else (0,(1.5,1.5)))
for k in T: ax[1].plot([k,k],[-0.45,0.45],color=REC,lw=2.2)
ax[1].plot([mid,mid],[-0.8,0.8],color=LAB,lw=1.8); ax[1].text(mid+0.35,0.62,"label: middle recorded frame",color=LAB,fontsize=7)
ax[1].plot([m],[-0.72],marker="^",color="k",ms=4.5); ax[1].text(m-0.45,-0.86,"blur centroid",fontsize=6.5,ha="right",va="center")
ax[1].plot([c,c],[-0.45,0.45],color=M["Oracle"],lw=0.8,ls=(0,(2,2))); ax[1].text(c+0.35,-0.72,"exposure centre",fontsize=6.5,color=M["Oracle"],va="center")
for k in range(K+1): ax[2].plot([k,k],[-0.45,0.45],color=REC if k in T else M["TAR (proposed)"],lw=2.2)
ax[2].plot([c,c],[-0.8,0.8],color=LAB,lw=1.8); ax[2].text(c+0.35,0.62,"label: exposure centre (synthesised here)",color=LAB,fontsize=7)
ax[2].set_xticks(range(0,K+1,4)); ax[2].set_xlabel("nominal slot $k$ (1 slot = 1/240 s)")
ax[0].legend(handles=[plt.Line2D([],[],color=REC,lw=2.2,label="recorded frame"),plt.Line2D([],[],color=MISS,lw=1.1,ls=(0,(1.5,1.5)),label="slot not recorded"),
    plt.Line2D([],[],color=M["TAR (proposed)"],lw=2.2,label="synthesised at container time"),plt.Line2D([],[],color=LAB,lw=1.8,label="sharp label")],
    ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.6))
plt.subplots_adjust(left=0.2,right=0.99,top=0.85,bottom=0.17,hspace=0.22); fig.savefig(O+"Figure_2.pdf"); plt.close()

# ---- capture timing per clip
A=pd.read_csv(R+"A_timing_per_clip.csv")
grp=[("17 Pro outdoor (original)","uniform","iPhone 17 Pro\nuniform",DEV["uni"]),("17 Pro outdoor (original)","non-uniform","iPhone 17 Pro\nreduced",DEV["red17"]),
     ("13 Pro Max outdoor","non-uniform","iPhone 13 Pro Max\nreduced",DEV["red13"])]
fig,ax=plt.subplots(1,2,figsize=(7.0,2.0),gridspec_kw={"width_ratios":[1,1.1]})
rng=np.random.default_rng(0)
for i,(s,t,l,col) in enumerate(grp):
    d=A[(A.set==s)&(A.timing==t)]; ax[0].scatter(i+rng.uniform(-.2,.2,len(d)),d.effective_fps,s=10,color=col,alpha=.85,lw=0)
    ax[0].text(i,d.effective_fps.max()+4,f"{len(d)} clips",ha="center",fontsize=6.5)
    b=[d.one_slot.mean(),d.two_slot.mean(),d.three_plus.mean()]; x=np.arange(3)+(i-1)*0.27
    ax[1].bar(x,b,0.26,color=col,edgecolor=EDGE,lw=0.4,label=l.replace("\n"," "))
ax[0].axhline(240,ls="--",lw=.7,color="k"); ax[0].text(2.45,241.5,"nominal 240 fps",ha="right",fontsize=6.5)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([g[2] for g in grp],fontsize=6.5)
ax[0].set_ylabel("effective frame rate (fps)"); ax[0].set_ylim(160,256); ax[0].set_title("(a) effective capture rate per clip",loc="left")
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["1 slot","2 slots","3 slots"]); ax[1].set_ylabel("share of frame intervals (%)")
ax[1].set_title("(b) length of each frame interval",loc="left"); ax[1].legend(frameon=False)
plt.tight_layout(); fig.savefig(O+"Figure_4.pdf"); plt.close()

# ---- timestamp validation
Cv=pd.read_csv(R+"C_timing_validation.csv")
fig,ax=plt.subplots(1,2,figsize=(7.0,2.2))
lo=Cv[Cv.motion_px<60]; hi=Cv[Cv.motion_px>=60]
ax[0].scatter(lo.t_true,lo.t_star,s=6,color=MISS,lw=0,label="motion < 60 px")
ax[0].scatter(hi.t_true,hi.t_star,s=11,color=M["Oracle"],lw=0,label="motion $\\geq$ 60 px")
s,i=np.polyfit(hi.t_true,hi.t_star,1); xx=np.linspace(.35,.65,10)
ax[0].plot(xx,xx,"k--",lw=.7,label="identity"); ax[0].plot(xx,s*xx+i,color=M["TAR (proposed)"],lw=1.6,label=f"fit, slope {s:.2f}")
ax[0].set_xlabel("container time $t_{\\mathrm{true}}$"); ax[0].set_ylabel("best-fitting time $t^\\star$"); ax[0].set_xlim(.33,.67); ax[0].set_ylim(0,1)
ax[0].legend(frameon=False,loc="upper left"); ax[0].set_title("(a) when was the middle frame captured?",loc="left")
bins=[4,15,30,60,300]; lab=["4-15","15-30","30-60","$\\geq$60"]; g=[];n=[]
for a,b in zip(bins[:-1],bins[1:]):
    d=Cv[(Cv.motion_px>=a)&(Cv.motion_px<b)]; g.append((d.psnr_ttrue-d.psnr_t05).mean()); n.append(len(d))
ax[1].bar(range(4),g,0.6,color=[MISS if v<0 else M["Blind upsampling"] for v in g],edgecolor=EDGE,lw=0.4); ax[1].axhline(0,color="k",lw=.6)
for k,(v,mm) in enumerate(zip(g,n)): ax[1].text(k,v+0.04 if v>0 else v-0.05,f"{mm} triplets",ha="center",va="bottom" if v>0 else "top",fontsize=6.5)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(lab); ax[1].set_xlabel("motion across the triplet (px)"); ax[1].set_ylim(-0.35,1.35)
ax[1].set_ylabel("PSNR gain (dB)"); ax[1].set_title("(b) interpolating at $t_{\\mathrm{true}}$ instead of 0.5",loc="left")
plt.tight_layout(); fig.savefig(O+"Figure_5.pdf"); plt.close()


# ======== Figures 6-10
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.titlesize":8,"legend.fontsize":6.5})
R=RES2; O=OUT
M={"Conventional":"#B8B8B8","Duration weighting":"#F2CC8F","Blind upsampling":"#81B29A","Crossfade":"#A9C5E8","Label only":"#CDB4DB","Input only":"#9FC5C7","TAR (proposed)":"#E07A5F","Oracle":"#3D405B"}
EDGE="#5f5f5f"
# ---- forest plot (gain over conventional, 95% clip-bootstrap CI)
F={"(a) NAFNet, 17 Pro":[("Duration weighting",.192,.098,.276),("Blind upsampling",.047,.013,.074),("Crossfade",.228,.120,.323),("Label only",-.056,-.150,.029),("Input only",-.044,-.121,.019),("TAR (proposed)",.308,.214,.381),("Oracle",.282,.193,.359)],
   "(b) NAFNet, 13 Pro Max":[("Duration weighting",-.026,-.165,.098),("Blind upsampling",.051,.020,.081),("TAR (proposed)",.428,.333,.512),("Oracle",.424,.329,.507)],
   "(c) U-Net, 17 Pro":[("Duration weighting",.080,-.007,.169),("Blind upsampling",.038,.017,.063),("TAR (proposed)",.091,.048,.134),("Oracle",.212,.143,.281)],
   "(d) NAFNet, 320 px":[("Duration weighting",.023,.017,.029),("Blind upsampling",.012,-.013,.036),("Label only",.038,-.001,.066),("Input only",.020,.002,.036),("TAR (proposed)",.071,.046,.100),("Oracle",.075,.050,.101)]}
order=["Duration weighting","Blind upsampling","Crossfade","Label only","Input only","TAR (proposed)","Oracle"]
fig,ax=plt.subplots(1,4,figsize=(7.0,2.15),sharey=True)
for a,(t,rows) in zip(ax,F.items()):
    for nm,v,l,h in rows:
        j=order.index(nm); a.errorbar(v,j,xerr=[[v-l],[h-v]],fmt="o",ms=4.6,color=M[nm],mec=EDGE,mew=0.5,ecolor=M[nm],elinewidth=1.6,capsize=2.2)
    a.axvline(0,color="k",lw=.6,ls=":"); a.set_title(t,loc="left",fontsize=6.6); a.tick_params(axis="x",labelsize=6.2)
    a.set_xlabel("$\\Delta$PSNR vs conventional (dB)",fontsize=6.5); a.set_ylim(-0.6,len(order)-0.4)
ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels(order,fontsize=6.8)
plt.tight_layout(w_pad=0.5); fig.savefig(O+"Figure_7.pdf"); plt.close()
# ---- dose-response
q=["8-14","14-24","24-35","35-48"]; qf=["16-29","29-52","52-106","106-310"]
D=pd.read_csv(R+"dose.csv",index_col=0); D1=pd.read_csv(RES1+"E_dose.csv",index_col=0)
P=[("(a) NAFNet, 17 Pro holds",q,D["NAFNet: holds_tar - holds_naive"].values,D["NAFNet: oracle - holds_naive"].values),
   ("(b) NAFNet, 13 Pro Max holds",q,[0.3768,0.3968,0.3734,0.5661],[0.3663,0.3885,0.3554,0.5844]),
   ("(c) U-Net, 17 Pro holds",q,D["UNet: holds_tar - holds_naive"].values,D["UNet: oracle - holds_naive"].values),
   ("(d) NAFNet, 320 px",qf,D1["holds_tar - holds_naive"].values,D1["oracle - holds_naive"].values)]
fig,ax=plt.subplots(1,4,figsize=(7.0,1.95))
for a,(t,lab_,tv,ov) in zip(ax,P):
    x=np.arange(4); a.bar(x-0.18,tv,0.34,color=M["TAR (proposed)"],edgecolor=EDGE,lw=0.4,label="TAR (proposed)"); a.bar(x+0.18,ov,0.34,color=M["Oracle"],edgecolor=EDGE,lw=0.4,label="Oracle")
    a.axhline(0,color="k",lw=.6); a.set_xticks(x); a.set_xticklabels(lab_,fontsize=5.6,rotation=25); a.set_title(t,loc="left",fontsize=7); a.set_xlabel("blur quartile (px)",fontsize=6.5)
    a.tick_params(axis="y",labelsize=6.5)
ax[0].set_ylabel("$\\Delta$PSNR vs conventional (dB)",fontsize=6.5); ax[0].legend(frameon=False,loc="upper left",ncol=1,fontsize=6)
plt.tight_layout(w_pad=0.6); fig.savefig(O+"Figure_10.pdf"); plt.close()
# ---- sharpness test of Proposition 2
S=pd.read_csv(R+"sharpness.csv"); nm={"holds_naive":"Conventional","zoh":"Duration weighting","uniform_upsample":"Blind upsampling","holds_tar":"TAR (proposed)","oracle":"Oracle"}
fig,ax=plt.subplots(1,2,figsize=(3.45,1.9),sharey=True)
for a,arch in zip(ax,["NAFNet","UNet"]):
    d=S[S.arch==arch].set_index("arm").loc[list(nm)]
    a.bar(range(5),d.eff_sigma_px,0.7,color=[M[nm[k]] for k in nm],edgecolor=EDGE,lw=0.4); a.set_xticks(range(5)); a.set_xticklabels([nm[k].replace(" (proposed)","").replace("Duration weighting","Dur. wt.").replace("Blind upsampling","Blind ups.") for k in nm],rotation=40,ha="right",fontsize=6)
    a.set_ylim(1.8,3.0); a.set_title(arch.replace("UNet","U-Net"),fontsize=7.5,loc="left")
    for i,v in enumerate(d.eff_sigma_px): a.text(i,v+0.02,f"{v:.2f}",ha="center",fontsize=5.8)
ax[0].set_ylabel("effective blur $\\sigma$ of output (px)",fontsize=6.5)
plt.tight_layout(w_pad=0.4); fig.savefig(O+"Figure_9.pdf"); plt.close()
# ---- qualitative restorations with zoom insets
Q=np.load(R+"qualitative_test.npz")
cols=[("input","Blurred input"),("pred_holds_naive","Conventional"),("pred_zoh","Duration wt."),("pred_uniform_upsample","Blind upsampling"),("pred_holds_tar","TAR (proposed)"),("pred_oracle","Oracle"),("gt","Ground truth")]
ps={"pred_holds_naive":"psnr_holds_naive","pred_zoh":"psnr_zoh","pred_uniform_upsample":"psnr_uniform_upsample","pred_holds_tar":"psnr_holds_tar","pred_oracle":"psnr_oracle"}
def psnr(a,b,m=4):
    a=a[m:-m,m:-m].astype(float); b=b[m:-m,m:-m].astype(float); return 10*np.log10(255**2/np.mean((a-b)**2))
fig,ax=plt.subplots(4,7,figsize=(7.0,4.55)); W=44
for r in range(4):
    diff=np.abs(Q["pred_holds_tar"][r].astype(float)-Q["pred_holds_naive"][r].astype(float)).mean(2)
    best=(0,0,-1)
    for y in range(8,160-W-8,4):
        for x in range(8,160-W-8,4):
            v=diff[y:y+W,x:x+W].mean()
            if v>best[2]: best=(y,x,v)
    y0,x0,_=best
    for c,(k,t) in enumerate(cols):
        im=Q[k][r]; a=ax[r,c]; a.imshow(im); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(True); s.set_linewidth(0.4); s.set_color("#999")
        a.add_patch(Rectangle((x0,y0),W,W,fill=False,ec="#E07A5F",lw=0.8))
        ins=a.inset_axes([0.52,0.0,0.48,0.48]); ins.imshow(im[y0:y0+W,x0:x0+W],interpolation="nearest"); ins.set_xticks([]); ins.set_yticks([])
        for s in ins.spines.values(): s.set_color("#E07A5F"); s.set_linewidth(0.8)
        if r==0: a.set_title(t,fontsize=7.2,fontweight="bold" if "TAR" in t else "normal")
        lab=f"{psnr(im,Q['gt'][r]):.2f} dB" if k!="gt" else f"blur {Q['blur_half_px'][r]:.0f} px"
        a.set_xlabel(lab,fontsize=6.5,labelpad=1.5,fontweight="bold" if k=="pred_holds_tar" else "normal")
plt.subplots_adjust(left=0.005,right=0.995,top=0.955,bottom=0.035,wspace=0.04,hspace=0.2); fig.savefig(O+"Figure_8.pdf",dpi=300); plt.close()
# ---- example training pairs with label error maps
T=np.load(R+"example_training_pairs.npz")
cols=[("full","True blur\n(oracle input)"),("gapped","Conventional\ninput"),("filled","TAR input"),("Y_centre","True centre\nframe"),("Y_mid","Conventional\nlabel"),("Y_tar","TAR label")]
fig,ax=plt.subplots(3,8,figsize=(7.0,3.15))
for r in range(3):
    for c,(k,t) in enumerate(cols):
        a=ax[r,c]; a.imshow(T[k][r]); a.set_xticks([]); a.set_yticks([])
        if r==0: a.set_title(t,fontsize=6.6)
    for c,k,t in ((6,"Y_mid","Conventional\nlabel error"),(7,"Y_tar","TAR\nlabel error")):
        d=np.abs(T[k][r].astype(float)-T["Y_centre"][r].astype(float)).mean(2); a=ax[r,c]
        a.imshow(d,cmap="magma",vmin=0,vmax=60); a.set_xticks([]); a.set_yticks([]); a.set_xlabel(f"mean |error| {d.mean():.1f}",fontsize=6,labelpad=1.5)
        if r==0: a.set_title(t,fontsize=6.6)
    ax[r,0].set_ylabel(f"offset {T['offset_slots'][r]:+.2f} slots",fontsize=6.2)
plt.subplots_adjust(left=0.03,right=0.995,top=0.9,bottom=0.06,wspace=0.04,hspace=0.42); fig.savefig(O+"Figure_6.pdf",dpi=300); plt.close()
print("ok")

# ======== Figure 3
import numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.linewidth":0.6,"pdf.fonttype":42})
H,W=120,220
img=np.full((H,W),235,np.uint8)
cv2.putText(img,"timing",(14,58),cv2.FONT_HERSHEY_DUPLEX,1.55,25,3,cv2.LINE_AA)
for i,x in enumerate(range(20,200,12)): cv2.rectangle(img,(x,80),(x+5,108),25 if i%2==0 else 120,-1)
img=img.astype(np.float32)
rng=np.random.default_rng(0); K=24
eps=rng.choice(__import__('pandas').read_csv(RES2+'pairs_meta.csv').query('split=="train"').label_offset_slots.values,4000)                       # label offset in slots (measured mean, sd)
sgn=rng.choice([-1,1],4000)                          # motion direction is not readable from the blur
def shift(a,dx):
    M=np.float32([[1,0,dx],[0,1,0]]); return cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def expected(L):
    v=L/K; return np.mean([shift(img,s*e*v) for e,s in zip(eps[:600],sgn[:600])],0)
def blurred(L):
    v=L/K; return np.mean([shift(img,(k-K/2)*v) for k in range(K+1)],0)
E48,E96=expected(48),expected(96)
fig=plt.figure(figsize=(7.0,1.75))
pos=[[0.0,0.08,0.215,0.72],[0.225,0.08,0.215,0.72],[0.45,0.08,0.215,0.72]]
pan=[(blurred(48),"(a) blurred input, 48 px"),(img,"(b) TAR / oracle target"),(E48,"(c) conventional target")]
for j,(a,t) in enumerate(pan):
    ax=fig.add_axes(pos[j]); ax.imshow(a,cmap="gray",vmin=0,vmax=255,aspect="auto"); ax.set_title(t,fontsize=7.5,loc="left",pad=3); ax.set_xticks([]); ax.set_yticks([])
    if j>0: ax.axhline(94,color="#E07A5F",lw=0.8,ls=":")
ax=fig.add_axes([0.725,0.2,0.27,0.6]); xs=np.arange(60,130)
ax.plot(xs,img[94,xs],color="#E07A5F",lw=1.3,label="TAR / oracle")
ax.plot(xs,E48[94,xs],color="#3D405B",lw=1.1,label="conv., 48 px")
ax.plot(xs,E96[94,xs],color="#9A9A9A",lw=1.1,ls="--",label="conv., 96 px")
ax.set_title("(d) profile along the dotted row",fontsize=7.5,loc="left",pad=3); ax.set_xlabel("x (px)",fontsize=7); ax.set_ylabel("intensity",fontsize=7)
ax.tick_params(labelsize=6.5); ax.set_ylim(0,300)
ax.legend(frameon=False,fontsize=6,loc="upper center",ncol=3,bbox_to_anchor=(0.5,1.0),handlelength=1.4,columnspacing=0.7)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.savefig(OUT+"Figure_3.pdf",bbox_inches="tight"); plt.close()
