"""a47_regime_lags.py -- in-sample regime test (daily DV) with one HAC lag rule.
Primary: Newey-West 12 lags (one year of monthly data) for all in-sample regime
regressions; 6 and 24 lags reported as sensitivity (Roger, 15 Dec 2026)."""
import numpy as np, pandas as pd, statsmodels.api as sm
P = pd.read_csv("Data/panel_A2_N20_daily.csv").dropna(subset=["Spillover_Reception"])
g = P.groupby("Period"); mr = g.Spillover_Reception.mean(); z = (mr - mr.mean()) / mr.std()
for x in ["Coreness_Z", "Degree_Gini_Z", "Network_Coreness", "gateway_centrality"]:
    cc = g.apply(lambda d: d[x].corr(d.Spillover_Reception)).dropna(); zz = z.loc[cc.index]
    out = []
    for L in (6, 12, 24):
        m = sm.OLS(cc, sm.add_constant(zz)).fit(cov_type="HAC", cov_kwds={"maxlags": L})
        out.append(f"HAC{L} p={m.pvalues.iloc[1]:.3f}")
    print(f"{x:20s} slope {m.params.iloc[1]:+.3f} R2 {m.rsquared:.3f} n={len(cc)} | " + " | ".join(out))

print("\nRobustness on the current panel, HAC 12:")
P["eu"] = (P.Region == "Europe").astype(float)
for x in ["Coreness_Z", "Degree_Gini_Z"]:
    g = P.groupby("Period")
    cc = g.apply(lambda d: d[x].corr(d.Spillover_Reception), include_groups=False).dropna()
    cs = g.apply(lambda d: d[x].corr(d.Spillover_Reception, method="spearman"), include_groups=False).dropna()
    def pc(d):
        d = d.dropna(subset=[x, "Spillover_Reception"])
        Z = np.column_stack([np.ones(len(d)), d.eu])
        f = lambda v: d[v] - Z @ np.linalg.lstsq(Z, d[v], rcond=None)[0]
        return np.corrcoef(f(x), f("Spillover_Reception"))[0, 1]
    cr = g.apply(pc, include_groups=False).dropna()
    idx = cc.index.astype(str)
    for lab, c, mask in [("spearman", cs, None), ("ex-2020", cc, ~idx.str.startswith("2020")),
                         ("ex-2020-21", cc, ~(idx.str.startswith("2020") | idx.str.startswith("2021"))),
                         ("region-partialled", cr, None)]:
        c2 = c if mask is None else c[mask]
        m = sm.OLS(c2, sm.add_constant(z.loc[c2.index])).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        print(f"  {x:14s} {lab:18s} slope {m.params.iloc[1]:+.3f} p {m.pvalues.iloc[1]:.3f}")
    obs = np.polyfit(z.loc[cc.index], cc, 1)[0]
    sl = [np.polyfit(np.roll(z.loc[cc.index].values, s), cc.values, 1)[0] for s in range(12, len(cc) - 12)]
    print(f"  {x:14s} circular-shift permutation p {np.mean(np.abs(sl) >= abs(obs)):.3f}")
