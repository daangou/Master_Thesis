"""a21_amended_extras.py -- dyadic (weekly), regime (daily, registered), ex-ante 2020 (weekly) under Amendment 2."""
import importlib.util, sys, numpy as np, pandas as pd, statsmodels.api as sm
sp=importlib.util.spec_from_file_location("d32","Code/32_dyadic_clustered.py"); d32=importlib.util.module_from_spec(sp); sys.argv=["x"]; sp.loader.exec_module(d32)
TOPO="Results/network_panel_t24_A2_N20.csv"
rng=np.random.default_rng(1)
# ---------------- dyadic weekly
dy=pd.read_csv("Data/thesis24_panel/dyadic_weekly.csv"); topo=pd.read_csv(TOPO)
ren={"coreness_z_deg":"Coreness_Z","degree_gini_z_er":"Degree_Gini_Z","coreness":"Network_Coreness","mean_wk":"Market_Integration","kappa_z_er":"Kappa_Z"}
topo=topo.rename(columns=ren)
MEAS=["Coreness_Z","Network_Coreness","Degree_Gini_Z","Kappa_Z","gateway_centrality","mean_abs_corr","Market_Integration"]
topo["M"]=pd.PeriodIndex(topo.Month,freq="M"); dy["M"]=pd.PeriodIndex(dy.Month,freq="M"); dy["M_lag"]=dy.M-1
dy=dy[dy.Month<="2023-12"]
m=dy.merge(topo[["Country","M"]+MEAS],left_on=["receiver","M_lag"],right_on=["Country","M"]).dropna(subset=MEAS)
cmeans=topo[topo.Country.isin(m.receiver.unique())].groupby("Country")[MEAS].mean()
y=m.theta.to_numpy(float); gid=(m.sender+"|"+m.Month).to_numpy(); cl=m.receiver.to_numpy()
def wild(yd,Xd,cl,B=499):
    b,se,G=d32.ols_cluster(yd,Xd,cl,0); t0=b[0]/se[0]
    groups=pd.Series(range(len(cl))).groupby(cl).indices; keys=list(groups); ts=[]
    for _ in range(B):
        v=rng.choice([-1.0,1.0],len(keys)); w=np.empty(len(yd))
        for k,s in zip(keys,v): w[groups[k]]=s
        bb,ss,_=d32.ols_cluster(yd*w,Xd,cl,0); ts.append(bb[0]/ss[0])
    return b[0],se[0],np.mean(np.abs(ts)>=abs(t0))
print(f"DYADIC weekly: {len(m)} dyad-months, {m.receiver.nunique()} receivers, mean theta {m.theta.mean():.3f}")
for c in MEAS:
    x=m.receiver.map(cmeans[c]).to_numpy(float); X=((x-x.mean())/cmeans[c].std())[:,None]
    yd,Xd=d32.absorb(y,X,gid); b,se,p=wild(yd,Xd,cl)
    print(f"  {c:20s} beta/betweenSD {b:+.3f} se {se:.3f} p_wild {p:.3f} bound {100*max(abs(b-1.96*se),abs(b+1.96*se))/m.theta.mean():5.1f}%")
# ---------------- regime (daily DV, as registered)
P=pd.read_csv("Data/panel_A2_N20_daily.csv").dropna(subset=["Spillover_Reception"])
g=P.groupby("Period"); mr=g.Spillover_Reception.mean(); z=(mr-mr.mean())/mr.std()
print("\nREGIME (daily DV): slope of monthly cross-sectional corr on standardised mean reception")
for x in ["Coreness_Z","Degree_Gini_Z","Network_Coreness","gateway_centrality"]:
    cc=g.apply(lambda d: d[x].corr(d.Spillover_Reception)).dropna(); zz=z.loc[cc.index]
    mm=sm.OLS(cc,sm.add_constant(zz)).fit(cov_type="HAC",cov_kwds={"maxlags":12})
    obs=np.polyfit(zz,cc,1)[0]; sl=[np.polyfit(np.roll(zz.values,s),cc.values,1)[0] for s in range(12,len(zz)-12)]
    print(f"  {x:20s} slope {mm.params.iloc[1]:+.3f} p_HAC12 {mm.pvalues.iloc[1]:.3f} perm_p {np.mean(np.abs(sl)>=abs(obs)):.3f} R2 {mm.rsquared:.3f}")
# ---------------- ex-ante: topology 2015-12..2019-12 -> weekly reception 2020
W=pd.read_csv("Data/thesis24_panel/dependent_variable_weekly.csv",parse_dates=["Date"]); W["M"]=W.Date.dt.strftime("%Y-%m")
C=pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv")
pre=topo[(topo.Month>="2015-12")&(topo.Month<="2019-12")]; cnt=pre.groupby("Country").size(); keep=cnt[cnt>=24].index
T=pre.groupby("Country")[MEAS].mean().loc[[k for k in keep if k in cmeans.index]]
T["rec2020"]=W[W.M.str.startswith("2020")].groupby("Country").Spillover_Reception.mean()
T["contag2020"]=C[C.Month.str.startswith("2020")].groupby("Country").contag.mean()
from scipy import stats
print(f"\nEX-ANTE (weekly DV 2020), n={len(T)}")
for x in MEAS:
    r1=T[x].corr(T.rec2020); r2=T[x].corr(T.contag2020)
    print(f"  {x:20s} rec2020 {r1:+.3f} (p {stats.pearsonr(T[x],T.rec2020)[1]:.3f})  contag2020 {r2:+.3f} (p {stats.pearsonr(T[x],T.contag2020)[1]:.3f})")
