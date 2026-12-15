"""a30_thesis_numbers.py -- every number for chapters 4-6 under Amendment 2."""
import numpy as np, pandas as pd, warnings, importlib.util, sys, itertools
warnings.filterwarnings("ignore")
from scipy import stats
from linearmodels.panel import PanelOLS
pd.set_option("display.width", 220)
OUT = open("Analysis/A2/thesis_numbers.txt", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n")
P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str); P = P[P.rec <= "2023-12"].copy()
P["yr"] = P.Period.str[:4].astype(int)
OLD = pd.read_csv("Data/master_thesis_panel_matchedN_macro.csv").dropna(subset=["Spillover_Reception"])
M = ["Coreness_Z", "Coreness_Z_ER", "Network_Coreness", "Net_Density", "Degree_Gini_Z", "Degree_Gini",
     "kappa", "Kappa_Z", "freeman_centralization", "gateway_centrality", "eca_capres", "eca_capres_placebo",
     "mean_abs_corr", "Market_Integration", "Spillover_Reception"]
def diag(D, c):
    D = D.sort_values(["Country", "Period" if "Period" in D else "Month"])
    ar = np.mean([g.autocorr(1) for _, g in D.groupby("Country")[c] if g.notna().sum() > 10])
    b = D.groupby("Country")[c].mean().var(); w = (D[c] - D.groupby("Country")[c].transform("mean")).var()
    F, pF = stats.f_oneway(*[g.dropna().values for _, g in D.groupby("Country")[c]])
    yr = (D.Period if "Period" in D else D.Month).str[:4].astype(int)
    a = D[yr % 2 == 0].groupby("Country")[c].mean(); bb = D[yr % 2 == 1].groupby("Country")[c].mean()
    return ar, 100 * b / (b + w), pF, a.corr(bb)
say("== DIAGNOSTICS (A2 primary panel) | old legacy panel")
for c in M:
    n = diag(P, c); o = diag(OLD, c) if c in OLD else (np.nan,) * 4
    say(f"{c:24s} AR1 {n[0]:.2f} btw {n[1]:5.1f}% pF {n[2]:.3f} split {n[3]:+.2f} || old AR1 {o[0]:.2f} btw {o[1]:5.1f}% split {o[3]:+.2f}")
cm = P.groupby("Country")[M].mean()
say("corr country means raw coreness vs density", round(cm.Network_Coreness.corr(cm.Net_Density), 3))
say("placebo alignment vs DV", round(cm.eca_capres_placebo.corr(cm.Spillover_Reception), 3), "real", round(cm.eca_capres.corr(cm.Spillover_Reception), 3))
# size dependence: pooled corr with edges
T = pd.read_csv("Results/network_panel_t24_A2_N20.csv")
say("\n== SIZE: corr with n_edges (pooled, A2 network panel)")
for raw, nm in [("coreness", "coreness raw"), ("degree_gini", "gini raw"), ("coreness_z_deg", "coreness z"), ("degree_gini_z_er", "gini z"), ("kappa_z_er", "kappa z")]:
    say(f"  {nm:14s} {T[raw].corr(T.n_edges):+.2f}")
say("  mean edges", round(T.n_edges.mean(), 1), "mean degree", round(2 * T.n_edges.mean() / 20, 2))
say("\n== ORTHOGONALITY pooled (country means)")
for a, b in itertools.combinations(["Coreness_Z", "Degree_Gini_Z", "gateway_centrality"], 2):
    say(f"  {a} x {b}: {P[a].corr(P[b]):+.2f} ({cm[a].corr(cm[b]):+.2f})")
say("  kappa_z vs gini_z", round(P.Kappa_Z.corr(P.Degree_Gini_Z), 3), "kappa_z vs coreness_z", round(P.Kappa_Z.corr(P.Coreness_Z), 3))
# Driscoll-Kraay vs wild (Mundlak)
P["t"] = pd.PeriodIndex(P.Period, freq="M").to_timestamp(); Q = P.set_index(["Country", "t"])
say("\n== MUNDLAK between coef: DK auto p, DK24 p")
for x in ["Coreness_Z", "Network_Coreness", "Degree_Gini_Z", "Degree_Gini", "kappa", "gateway_centrality", "eca_capres", "mean_abs_corr", "Market_Integration"]:
    d = Q[["Spillover_Reception", x]].dropna().copy(); d["xz"] = (d[x] - d[x].mean()) / d[x].std()
    d["xB"] = d.groupby(level=0).xz.transform("mean"); d["xW"] = d.xz - d.xB
    m = PanelOLS(d.Spillover_Reception, d[["xB", "xW"]].assign(const=1.0), time_effects=True)
    a1 = m.fit(cov_type="kernel"); a2 = m.fit(cov_type="kernel", bandwidth=24)
    say(f"  {x:22s} bB {a1.params.xB:+7.3f} pDK {a1.pvalues.xB:.4f} pDK24 {a2.pvalues.xB:.4f}")
rng = np.random.default_rng(42); C = sorted(Q.index.get_level_values(0).unique()); ctry = Q.index.get_level_values(0)
rej = {"DK": 0, "DK24": 0, "cl": 0}; R = 300
for _ in range(R):
    v = dict(zip(C, rng.standard_normal(len(C))))
    X = pd.DataFrame({"x_B": [v[c] for c in ctry], "x_W": rng.standard_normal(len(Q)), "const": 1.0}, index=Q.index)
    mod = PanelOLS(Q.Spillover_Reception, X, time_effects=True)
    rej["DK"] += mod.fit(cov_type="kernel").pvalues["x_B"] < .05
    rej["DK24"] += mod.fit(cov_type="kernel", bandwidth=24).pvalues["x_B"] < .05
    rej["cl"] += mod.fit(cov_type="clustered", cluster_entity=True).pvalues["x_B"] < .05
say("  placebo rejection rates", {k: round(v / R, 3) for k, v in rej.items()})
say("\n== WITHIN (2WFE, two-way clustered)")
for x in ["Coreness_Z", "Degree_Gini_Z", "Network_Coreness", "gateway_centrality", "Market_Integration"]:
    d = Q[["Spillover_Reception", x]].dropna(); xz = ((d[x] - d[x].mean()) / d[x].std()).to_frame("xz")
    r = PanelOLS(d.Spillover_Reception, xz, entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
    say(f"  {x:22s} b {r.params.xz:+.3f} p {r.pvalues.xz:.3f}")
# DV structure weekly
cl = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv"); cl = cl[(cl.Month >= "2013-01") & (cl.Month <= "2023-12")]
clm = cl[cl.Country.isin(cm.index)].groupby("Country")[["own", "comov", "contag", "total"]].mean()
gen = cm.Spillover_Reception; reg = P.groupby("Country").Region.first()
say("\n== DV STRUCTURE (weekly, 2013-2023)")
say("  regional means gen:", gen.groupby(reg).mean().round(1).to_dict(), " SD", round(gen.std(), 2), " range", round(gen.min(), 1), round(gen.max(), 1))
eu = (reg == "Europe").astype(float)
say("  Europe R2 gen", round(eu.corr(gen) ** 2, 3), "contag", round(eu.corr(clm.contag) ** 2, 3), "ex-Israel gen", round(eu.drop("Israel").corr(gen.drop("Israel")) ** 2, 3))
say("  regional clustered means:\n" + clm.groupby(reg).mean().round(1).to_string())
eur = clm[reg == "Europe"].mean(); non = clm[reg != "Europe"].mean()
say("  Europe own/comov/contag", eur.round(1).to_dict(), " non-Europe", non.round(1).to_dict())
tab = pd.concat([reg, gen.rename("gen"), clm], axis=1).sort_values("contag")
say(tab.round(1).to_string())
# daily vs weekly for the same markets
dd = pd.read_csv("Data/panel_A2_N20_daily.csv").dropna(subset=["Spillover_Reception"]).groupby("Country").Spillover_Reception.mean()
cld = pd.read_csv("Data/thesis24_panel/dependent_variable_clustered.csv"); cld = cld[cld.Country.isin(cm.index)].groupby("Country")[["comov", "contag"]].mean()
say("  DAILY: Europe comov/contag", cld[reg == "Europe"].mean().round(1).to_dict(), "non-Europe", cld[reg != "Europe"].mean().round(1).to_dict(), "Europe R2 contag", round(eu.corr(cld.contag) ** 2, 3), "SD gen", round(dd.std(), 2), "Israel daily", round(dd.Israel, 1), "weekly", round(gen.Israel, 1))
exec(open("Analysis/a5_overlap.py").read().split("ovl=")[0].split("P=pd.read_csv")[0])
ovl = pd.Series({c: np.mean([ov(S[c], S[d]) / (S[c][1] - S[c][0]) for d in S if d != c]) for c in S}).reindex(cm.index)
for nm, ser in [("gen weekly", gen), ("wbar(lag)", cm.Market_Integration), ("comov w", clm.comov), ("contag w", clm.contag), ("gen daily", dd), ("comov d", cld.comov), ("contag d", cld.contag)]:
    say(f"  corr(overlap, {nm}) {ovl.corr(ser):+.3f}")
# COVID & contagion done elsewhere; regional means of contagion weekly by region
