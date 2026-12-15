"""a41_construction_sensitivity.py -- construction sensitivity pre-specified in v1
(stability threshold beta in {0.05, 0.15}; added: 500-day network window).
Networks re-estimated with Code/03_network_panel.py (--stars-beta / --window), all other
settings as the primary run. Usage (thesis root):
  python Analysis/a41_construction_sensitivity.py Results/network_panel_t24_A2_N20.csv Results/sens_beta005.csv ...
Writes Analysis/A2/a41_sensitivity.txt"""
import sys, numpy as np, pandas as pd
from scipy import stats
REN = {"coreness_z_deg": "Coreness_Z", "degree_gini_z_er": "Degree_Gini_Z", "coreness": "Network_Coreness", "mean_wk": "Market_Integration"}
MEAS = ["Coreness_Z", "Network_Coreness", "Degree_Gini_Z", "gateway_centrality", "eca_capres", "Market_Integration"]
P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str); P = P[P.rec <= "2023-12"]
y = P.groupby("Country").Spillover_Reception.mean()
cl = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv")
cl = cl[(cl.Month >= "2013-01") & (cl.Month <= "2023-12")].groupby("Country").contag.mean()
yr = pd.PeriodIndex(P.rec, freq="M").year
months = set(P.Period.astype(str).str[:7])
out = []
for f in sys.argv[1:]:
    T = pd.read_csv(f).rename(columns=REN); T["Month"] = T.Month.astype(str).str[:7]
    T = T[T.Month.isin(months) & T.Country.isin(y.index)]
    cm = T.groupby("Country")[MEAS].mean()
    out.append(f"== {f}: {len(T)} country-months, {T.Country.nunique()} markets, mean edges {T.n_edges.mean():.1f}, "
               f"mean largest-component share {T.largest_comp_share.mean():.2f}, non-converged windows {(T.glasso_nonconverged > 0).sum()}")
    for c in MEAS:
        r, p = stats.pearsonr(cm[c], y.reindex(cm.index)); r2, p2 = stats.pearsonr(cm[c], cl.reindex(cm.index))
        Tm = T.copy(); Tm["yr"] = pd.PeriodIndex(Tm.Month, freq="M").year
        a = Tm[Tm.yr % 2 == 0].groupby("Country")[c].mean(); b = Tm[Tm.yr % 2 == 1].groupby("Country")[c].mean()
        out.append(f"  {c:20s} r {r:+.3f} (p {p:.3f}) | contagion {r2:+.3f} (p {p2:.3f}) | split-half {a.corr(b):+.2f}")
open("Analysis/A2/a41_sensitivity.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
