"""a44_common_factor.py -- H1 measured on the domestic common factor (added 17 Nov 2026).
The graph is estimated after the dominant factors are removed, so it cannot see the
strength of the common component that H1's mechanism is about. Code/03_network_panel.py
now also stores, per window, on the GARCH-normalised returns of the same twenty nodes:
  pc1_share     = largest eigenvalue / p of the correlation matrix (absorption ratio, 1 PC)
  pck_share     = share of the Bai-Ng k components
  mean_raw_corr = mean pairwise correlation before factor adjustment
Usage: python Analysis/a44_common_factor.py Results/network_panel_t24_A2_N20_cf.csv
Writes Analysis/A2/a44_common_factor.txt."""
import sys, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
f = sys.argv[1] if len(sys.argv) > 1 else "Results/network_panel_t24_A2_N20_cf.csv"
N = pd.read_csv(f); O = pd.read_csv("Results/network_panel_t24_A2_N20.csv")
m = N.merge(O, on=["Country", "Month"], suffixes=("", "_old"))
diff = max((m[c] - m[c + "_old"]).abs().max() for c in ["n_edges", "coreness", "coreness_z_deg", "degree_gini_z_er", "gateway_centrality", "mean_wk"])
say(f"== re-run reproduces primary panel: {len(m)}/{len(O)} windows matched, max abs difference in topology columns {diff}")
CF = ["pc1_share", "pck_share", "mean_raw_corr"]
P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str); P = P[P.rec <= "2023-12"]
P["Month"] = P.Period.astype(str).str[:7]; N["Month"] = N.Month.astype(str).str[:7]
P = P.merge(N[["Country", "Month"] + CF], on=["Country", "Month"], how="left")
say(f"  merged {P[CF[0]].notna().sum()} of {len(P)} country-months")
reg = P.groupby("Country").Region.first()
cm = P.groupby("Country")[CF + ["Coreness_Z", "Network_Coreness", "mean_abs_corr", "Market_Integration", "Spillover_Reception"]].mean()
cl = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv")
cl = cl[(cl.Month >= "2013-01") & (cl.Month <= "2023-12")].groupby("Country")[["comov", "contag"]].mean().reindex(cm.index)
y = cm.Spillover_Reception

say("\n== descriptives and reliability")
yr = pd.PeriodIndex(P.rec, freq="M").year
for c in CF:
    s = P[c]; ar = P.sort_values("rec").groupby("Country")[c].apply(lambda v: v.autocorr()).mean()
    btw = cm[c].var() / s.var(); a = P[yr % 2 == 0].groupby("Country")[c].mean(); b = P[yr % 2 == 1].groupby("Country")[c].mean()
    say(f"  {c:14s} mean {s.mean():.3f} sd {s.std():.3f} | AR(1) {ar:.2f} | between share {100*btw:.1f}% | split-half {a.corr(b):+.2f}")
say("  correlations of country means: pc1_share with raw coreness %+.2f, coreness z %+.2f, residual corr %+.2f, mean exposure %+.2f"
    % tuple(cm.pc1_share.corr(cm[c]) for c in ["Network_Coreness", "Coreness_Z", "mean_abs_corr", "Market_Integration"]))

def pcor(x, yy, Z):
    d = pd.concat([x, yy, Z], axis=1).dropna(); k = Z.shape[1]; A = np.column_stack([np.ones(len(d)), d.iloc[:, 2:].to_numpy(float)])
    rx = d.iloc[:, 0] - A @ np.linalg.lstsq(A, d.iloc[:, 0], rcond=None)[0]; ry = d.iloc[:, 1] - A @ np.linalg.lstsq(A, d.iloc[:, 1], rcond=None)[0]
    r = np.corrcoef(rx, ry)[0, 1]; df = len(d) - 2 - k; t = r * np.sqrt(df / (1 - r * r)); return r, 2 * stats.t.sf(abs(t), df)
eu = pd.DataFrame({"eu": (reg.reindex(cm.index) == "Europe").astype(float)})
say("\n== country level (n = 18): r with reception | | w-bar | | region | contagion | co-movement")
for c in CF:
    r, p = stats.pearsonr(cm[c], y); a = pcor(cm[c], y, cm[["Market_Integration"]]); b = pcor(cm[c], y, eu)
    r2, p2 = stats.pearsonr(cm[c], cl.contag); r3, p3 = stats.pearsonr(cm[c], cl.comov)
    say(f"  {c:14s} {r:+.3f} (p {p:.3f}) | {a[0]:+.3f} (p {a[1]:.3f}) | {b[0]:+.3f} (p {b[1]:.3f}) | {r2:+.3f} (p {p2:.3f}) | {r3:+.3f} (p {p3:.3f})")

say("\n== regime dependence (daily DV, as for the graph measures): slope of monthly cross-sectional corr on standardised mean reception")
Q = pd.read_csv("Data/panel_A2_N20_daily.csv").dropna(subset=["Spillover_Reception"]); Q["Month"] = Q.Period.astype(str).str[:7]
Q = Q.merge(N[["Country", "Month"] + CF], on=["Country", "Month"], how="left")
g = Q.groupby("Period"); mr = g.Spillover_Reception.mean(); z = (mr - mr.mean()) / mr.std()
for c in CF:
    cc = g.apply(lambda d: d[c].corr(d.Spillover_Reception)).dropna(); zz = z.loc[cc.index]
    mm = sm.OLS(cc, sm.add_constant(zz)).fit(cov_type="HAC", cov_kwds={"maxlags": 24})
    obs = np.polyfit(zz, cc, 1)[0]; sl = [np.polyfit(np.roll(zz.values, s), cc.values, 1)[0] for s in range(12, len(zz) - 12)]
    say(f"  {c:14s} slope {mm.params.iloc[1]:+.3f} (HAC p {mm.pvalues.iloc[1]:.3f}; permutation p {np.mean(np.abs(sl) >= abs(obs)):.3f}); mean monthly corr {cc.mean():+.3f}")

say("\n== within country (two-way FE, clustered by country), weekly reception")
from linearmodels.panel import PanelOLS
W = P.copy(); W["t"] = pd.PeriodIndex(W.rec, freq="M").to_timestamp(); W = W.set_index(["Country", "t"])
for c in CF:
    x = ((W[c] - W[c].mean()) / W[c].std()).rename("x").to_frame()
    r = PanelOLS(W.Spillover_Reception, x, entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)
    say(f"  {c:14s} {r.params['x']:+.3f} (p {r.pvalues['x']:.3f})")
open("Analysis/A2/a44_common_factor.txt", "w").write("\n".join(out) + "\n")
