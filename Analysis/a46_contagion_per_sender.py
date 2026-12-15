"""
a46_contagion_per_sender.py (review 2026-12-08) -- cross-region contagion per
cross-region sender in the 22-market weekly VAR. Europe receivers have 10 senders
outside their cluster, Asia-Pacific 16, Americas 18 (Spain/Ireland in Europe,
New Zealand/Singapore in Asia-Pacific). Same month convention as a20_amended.py.
Run: python Analysis/a46_contagion_per_sender.py > Analysis/A2/a46_contagion_per_sender.txt
"""
import math
import pandas as pd
from scipy import stats

cl = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv")
P = pd.read_csv("Data/panel_A2_N20_weekly.csv").dropna(subset=["Spillover_Reception"])
P["rec"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str)
P = P[P.rec <= "2023-12"]
X = ["Coreness_Z", "Degree_Gini_Z", "gateway_centrality", "eca_capres", "Network_Coreness", "Market_Integration"]
cm = P.groupby("Country")[X].mean()
cm = cm.join(cl[cl.Month.isin(P.rec.unique())].groupby("Country")[["contag"]].mean())
NS = {"Brazil": 18, "Canada": 18, "Mexico": 18, "USA": 18,
      "Australia": 16, "Hong Kong": 16, "India": 16, "Japan": 16}
cm["ns"] = [NS.get(c, 10) for c in cm.index]
cm["ps"] = cm.contag / cm.ns
cm["eu"] = (cm.ns == 10).astype(float)
n = len(cm)
print(cm[["contag", "ns", "ps"]].round(2).to_string())
print("per-sender by group:", cm.groupby("ns").ps.mean().round(2).to_dict())
print("Europe dummy R2: contag %.2f | per-sender %.2f (corr %+.2f)"
      % (cm.eu.corr(cm.contag) ** 2, cm.eu.corr(cm.ps) ** 2, cm.eu.corr(cm.ps)))
for x in X:
    for yv in ["contag", "ps"]:
        r = cm[x].corr(cm[yv]); t = r * math.sqrt((n - 2) / (1 - r * r))
        print(f"{x:20s} {yv:7s} r={r:+.3f} p={2 * stats.t.sf(abs(t), n - 2):.3f}")
