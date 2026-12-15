"""Trading-session overlap (UTC, standard time, continuous session approx.) vs DV and wbar."""
import numpy as np, pandas as pd
from scipy import stats
S={ # open, close in UTC hours (winter time); NZ session wraps -> express on prior-day axis
"New Zealand":(-2.0,4.75),"Australia":(-1.0,5.0),"Japan":(0.0,6.0),"South Korea":(0.0,6.5),
"Hong Kong":(1.5,8.0),"Singapore":(1.0,9.0),"India":(3.75,10.0),"Israel":(7.0,15.4),
"UK":(8.0,16.5),"Ireland":(8.0,16.5),"Belgium":(8.0,16.5),"Finland":(8.0,16.5),"France":(8.0,16.5),
"Germany":(8.0,16.5),"Italy":(8.0,16.5),"Netherlands":(8.0,16.5),"Spain":(8.0,16.5),"Sweden":(8.0,16.5),
"Switzerland":(8.0,16.5),"Brazil":(13.0,20.0),"USA":(14.5,21.0),"Canada":(14.5,21.0),"Mexico":(14.5,21.0)}
def ov(a,b): return max(0,min(a[1],b[1])-max(a[0],b[0]))
ovl={c:np.mean([ov(S[c],S[d])/(S[c][1]-S[c][0]) for d in S if d!=c]) for c in S}
P=pd.read_csv("Data/master_thesis_panel_matchedN_macro.csv").dropna(subset=["Spillover_Reception"])
cm=P.groupby("Country")[["Spillover_Reception","Market_Integration","gateway_centrality","Coreness_Z","Degree_Gini_Z"]].mean()
cl=pd.read_csv("Data/dependent_variable_clustered.csv").groupby("Country")[["comov","contag"]].mean()
cm=cm.join(cl); cm["overlap"]=pd.Series(ovl); cm["Europe"]=(P.groupby("Country").Region.first()=="Europe").astype(float)
print(cm.overlap.round(2).sort_values().to_string())
n=len(cm)
def pr(y,x,c):
    Z=np.column_stack([np.ones(n)]+[cm[k] for k in c]); f=lambda v: cm[v]-Z@np.linalg.lstsq(Z,cm[v],rcond=None)[0]
    return np.corrcoef(f(y),f(x))[0,1]
for y in ["Spillover_Reception","Market_Integration","comov","contag","gateway_centrality"]:
    r=cm.overlap.corr(cm[y]); print(f"corr(overlap,{y:20s}) = {r:+.3f} p={stats.pearsonr(cm.overlap,cm[y])[1]:.4f} | partial on Europe: {pr(y,'overlap',['Europe']):+.3f}")
import statsmodels.api as sm
for X in [["overlap"],["Europe"],["overlap","Europe"],["Market_Integration"],["Market_Integration","overlap"]]:
    m=sm.OLS(cm.Spillover_Reception,sm.add_constant(cm[X])).fit(); print(X,"R2=",round(m.rsquared,3), m.params.round(2).to_dict(), m.pvalues.round(3).to_dict())
print("partial corr(wbar, DV | overlap) =",round(pr("Spillover_Reception","Market_Integration",["overlap"]),3))
cm.to_csv("Analysis/out_overlap.csv")
