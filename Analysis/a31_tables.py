import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
P=pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"]=(pd.PeriodIndex(P.Period,freq="M")+1).astype(str); P=P[P.rec<="2023-12"]
X=["Coreness_Z","Network_Coreness","Degree_Gini_Z","gateway_centrality","eca_capres","Market_Integration"]
cm=P.groupby("Country")[X+["Spillover_Reception"]].mean(); reg=P.groupby("Country").Region.first()
cw=pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv"); cw=cw[(cw.Month>="2013-01")&(cw.Month<="2023-12")].groupby("Country")[["comov","contag"]].mean()
cd=pd.read_csv("Data/thesis24_panel/dependent_variable_clustered.csv").groupby("Country")[["comov","contag"]].mean()
D=pd.read_csv("Data/panel_A2_N20_daily.csv").dropna(subset=["Spillover_Reception"]).groupby("Country").Spillover_Reception.mean()
n=18; eu=(reg=="Europe").astype(float)
def p(r,k=0): df=n-2-k; t=r*np.sqrt(df/(1-r*r)); return 2*stats.t.sf(abs(t),df)
def preg(x,y):
    d=pd.DataFrame({"x":x,"y":y,"R":reg}); d=d[["x","y"]]-d.groupby("R")[["x","y"]].transform("mean"); return d.x.corr(d.y)
print("CONTAGION TABLE: weekly total | comov | contag | contag|region || daily total | contag")
for x in X:
    a=[cm[x].corr(cm.Spillover_Reception),cm[x].corr(cw.comov.reindex(cm.index)),cm[x].corr(cw.contag.reindex(cm.index)),preg(cm[x],cw.contag.reindex(cm.index)),cm[x].corr(D.reindex(cm.index)),cm[x].corr(cd.contag.reindex(cm.index))]
    print(f"{x:20s} "+"  ".join(f"{v:+.3f}({p(v):.2f})" for v in a))
# figure 1: rolling daily vs weekly clustered decomposition, Europe vs non-Europe, 2013-2023
cdm=pd.read_csv("Data/thesis24_panel/dependent_variable_clustered.csv"); cdm=cdm[(cdm.Month>="2013-01")&(cdm.Month<="2023-12")&cdm.Country.isin(cm.index)].groupby("Country")[["own","comov","contag"]].mean()
cwm=pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv"); cwm=cwm[(cwm.Month>="2013-01")&(cwm.Month<="2023-12")&cwm.Country.isin(cm.index)].groupby("Country")[["own","comov","contag"]].mean()
C={"own":"#2a78d6","comov":"#eb6834","contag":"#1baf7a"}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(5.6,3.0)); i=0; xs=[]; lab=[]
for nm,T in [("daily",cdm),("weekly",cwm)]:
    for g in ["Europe","Non-Europe"]:
        rows=[c for c in T.index if (reg[c]=="Europe")==(g=="Europe")]; b=0
        for comp,name in [("own","Own"),("comov","Within-region co-movement"),("contag","Cross-region contagion")]:
            v=T.loc[rows,comp].mean(); ax.bar(i,v,bottom=b,color=C[comp],width=0.7,edgecolor="white",linewidth=1.5,label=name if i==0 else None)
            ax.text(i,b+v/2,f"{v:.0f}",ha="center",va="center",color="white",fontsize=8); b+=v
        xs.append(i); lab.append(f"{g}\n{nm}"); i+=1
    i+=0.5
ax.set_xticks(xs); ax.set_xticklabels(lab,fontsize=8); ax.set_ylim(0,100); ax.set_ylabel("Share of forecast-error variance (%)")
ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(0.5,1.15),fontsize=7.5); ax.grid(axis="y",color="#e6e5e0",lw=.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("Analysis/A2/fig_frequency_decomposition.pdf"); fig.savefig("Analysis/A2/fig_frequency_decomposition.png",dpi=160)
print("daily E/NE", cdm[[reg[c]=="Europe" for c in cdm.index]].mean().round(1).to_dict(), cdm[[reg[c]!="Europe" for c in cdm.index]].mean().round(1).to_dict())
# figure 2: regime (daily DV, A2)
Q=pd.read_csv("Data/panel_A2_N20_daily.csv").dropna(subset=["Spillover_Reception"]); g=Q.groupby("Period"); mr=g.Spillover_Reception.mean(); z=(mr-mr.mean())/mr.std()
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for ax,x,t in [(axs[0],"Coreness_Z","Normalised coreness"),(axs[1],"Degree_Gini_Z","Normalised degree Gini")]:
    cc=g.apply(lambda d: d[x].corr(d.Spillover_Reception)).dropna(); zz=z.loc[cc.index]
    ax.axhline(0,color="#52514e",lw=.8); ax.scatter(zz,cc,s=12,color=C["own"],alpha=.75,edgecolor="white",linewidth=.4)
    b=np.polyfit(zz,cc,1); xx=np.linspace(zz.min(),zz.max(),50); ax.plot(xx,np.polyval(b,xx),color="black",lw=1.4)
    ax.set_title(t,fontsize=9); ax.set_xlabel("Mean reception in month (standardised)"); ax.grid(color="#e6e5e0",lw=.6); ax.set_axisbelow(True)
axs[0].set_ylabel("Cross-sectional corr. with\nnext-month reception")
fig.tight_layout(); fig.savefig("Analysis/A2/fig_regime.pdf"); fig.savefig("Analysis/A2/fig_regime.png",dpi=160)
