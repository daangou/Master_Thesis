import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings, sys; warnings.filterwarnings("ignore")
P=pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"]=(pd.PeriodIndex(P.Period,freq="M")+1).astype(str); P=P[P.rec<="2023-12"]; P["yr"]=P.Period.str[:4]
rng=np.random.default_rng(3); CC=P.Country.unique()
for x in ["Coreness_Z","Degree_Gini_Z"]:
    D0=P.dropna(subset=[x]).copy(); D0["xz"]=(D0[x]-D0[x].mean())/D0[x].std()
    for tau in [.1,.25,.5,.75,.9]:
        f="Spillover_Reception ~ xz + C(Region) + C(yr)"; b=smf.quantreg(f,D0).fit(q=tau,max_iter=3000).params["xz"]; bs=[]
        for _ in range(100):
            s=rng.choice(CC,len(CC)); D=pd.concat([D0[D0.Country==c] for c in s])
            try: bs.append(smf.quantreg(f,D).fit(q=tau,max_iter=3000).params["xz"])
            except Exception: pass
        lo,hi=np.percentile(bs,[2.5,97.5]); print(f"{x:14s} tau={tau:.2f} b={b:+.3f} CI [{lo:+.3f},{hi:+.3f}]",flush=True)
