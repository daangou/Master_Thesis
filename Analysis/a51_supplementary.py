"""a51_supplementary.py -- two numbers in the thesis that no other script writes out.
1. Table 6.4, column "| region": partial correlation of each measure with weekly reception
   given the three regional means (Europe, Americas, Asia-Pacific), country means, n = 18.
2. Section 6.11: the firm-level regression of Code/41_firm_fomc.py with country x sector x event
   fixed effects, on the stored stock-event data (Results/firm_fomc/firm_fomc_data.csv).
Usage: python Analysis/a51_supplementary.py   Writes Analysis/A2/a51_supplementary.txt."""
import importlib.util
import numpy as np, pandas as pd

out = []
def say(s): print(s); out.append(s)

P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str); P = P[P.rec <= "2023-12"]
X = ["Coreness_Z", "Network_Coreness", "Degree_Gini_Z", "Degree_Gini", "kappa", "gateway_centrality",
     "eca_capres", "freeman_centralization", "mean_abs_corr", "Market_Integration"]
cm = P.groupby("Country")[X + ["Spillover_Reception"]].mean(); reg = P.groupby("Country").Region.first()
D = pd.get_dummies(reg).astype(float).to_numpy()
def resid(v):
    return v - D @ np.linalg.lstsq(D, v, rcond=None)[0]
y = resid(cm.Spillover_Reception.to_numpy())
say("== 1. Table 6.4, partial r with weekly reception given regional means (n = 18)")
for x in X:
    say(f"  {x:24s} {np.corrcoef(resid(cm[x].to_numpy()), y)[0, 1]:+.3f}")

spec = importlib.util.spec_from_file_location("ff", "Code/41_firm_fomc.py")
ff = importlib.util.module_from_spec(spec); spec.loader.exec_module(ff)
df = pd.read_csv("Results/firm_fomc/firm_fomc_data.csv", dtype={"event": str})
say("\n== 2. Section 6.11, firm-level regression by fixed-effect structure (SE clustered by event)")
for fe in [("country", "event"), ("sector", "event"), ("country", "sector", "event")]:
    T, n, G = ff.estimate(df, fe=fe)
    say(f"  FE {' x '.join(fe):26s} own exposure b1 {T.loc['S_w', 'b']:+.4f} (p {T.loc['S_w', 'p_two']:.3f}) | "
        f"neighbour b2 {T.loc['S_N', 'b']:+.4f} (one-sided p {T.loc['S_N', 'p_one_neg']:.3f}) | n {n}")
open("Analysis/A2/a51_supplementary.txt", "w").write("\n".join(out) + "\n")
