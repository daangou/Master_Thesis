"""a49_gateway_permutation.py -- gateway centrality relative to a node-label permutation null.
The graph is held fixed and the exposures w_k are shuffled over the twenty nodes (500 draws),
so the z-score asks whether exposed firms are more central than randomly chosen firms in the
same graph, independent of the overall level of betweenness (density, components).
Uses the stored networks (Results/networks_t24_A2_N20.pkl: the 17 non-US markets)."""
import pickle, numpy as np, pandas as pd, networkx as nx
from scipy import stats
nets = pickle.load(open("Results/networks_t24_A2_N20.pkl", "rb"))
rng = np.random.default_rng(20261215); rows = []
for (c, m), d in nets.items():
    pc, wk = np.asarray(d["pc"]), np.asarray(d["wk"], float)
    A = np.abs(pc); np.fill_diagonal(A, 0); p = len(wk)
    G = nx.Graph(); G.add_nodes_from(range(p))
    for i in range(p):
        for j in range(i + 1, p):
            if A[i, j] > 0: G.add_edge(i, j, distance=1 / A[i, j])
    bc = np.array([nx.betweenness_centrality(G, weight="distance", normalized=True)[i] for i in range(p)])
    obs = wk @ bc / wk.sum()
    draws = np.array([rng.permutation(wk) @ bc / wk.sum() for _ in range(500)])
    sd = draws.std(ddof=1)
    rows.append((c, m, obs, (obs - draws.mean()) / sd if sd > 1e-12 else np.nan))
T = pd.DataFrame(rows, columns=["Country", "Month", "gateway", "gateway_z_perm"])
T.to_csv("Analysis/A2/a49_gateway_perm_panel.csv", index=False)
print(f"{len(T)} windows, {T.Country.nunique()} markets; z undefined in {T.gateway_z_perm.isna().sum()} windows (no betweenness)")
print("corr(raw, z) across windows: %.2f" % T[["gateway", "gateway_z_perm"]].corr().iloc[0, 1])
W = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly.csv"); W["Month"] = W.Date.str[:7]
C = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv")
y = W[(W.Month >= "2013-01") & (W.Month <= "2023-12")].groupby("Country").Spillover_Reception.mean()
yc = C[(C.Month >= "2013-01") & (C.Month <= "2023-12")].groupby("Country").contag.mean()
P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv"); wbar = P.groupby("Country").Market_Integration.mean()
Tm = T[(T.Month >= "2012-12") & (T.Month <= "2023-11")].groupby("Country")[["gateway", "gateway_z_perm"]].mean()
Tm = Tm.join(y).join(yc).join(wbar).dropna()
print(f"\nBetween-country, n = {len(Tm)} (non-US markets)")
for x in ["gateway", "gateway_z_perm"]:
    r, p = stats.pearsonr(Tm[x], Tm.Spillover_Reception); rc, pc_ = stats.pearsonr(Tm[x], Tm.contag)
    e = lambda v, z: v - np.polyval(np.polyfit(z, v, 1), z)
    rw, pw = stats.pearsonr(e(Tm[x], Tm.Market_Integration), e(Tm.Spillover_Reception, Tm.Market_Integration))
    print(f"  {x:16s} reception r {r:+.3f} (p {p:.3f}) | given w {rw:+.3f} (p {pw:.3f}) | contagion r {rc:+.3f} (p {pc_:.3f})")
