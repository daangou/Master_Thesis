"""a40_supplementary_checks.py -- analyses promised in the design chapter that
were not yet reported (added 17 Nov 2026). Run from the thesis root:
    python Analysis/a40_supplementary_checks.py
Writes Analysis/A2/a40_checks.txt. Uses only files already on disk."""
import sys, importlib.util, numpy as np, pandas as pd
from scipy import stats
from linearmodels.panel import PanelOLS
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str); P = P[P.rec <= "2023-12"].copy()
reg = P.groupby("Country").Region.first()
cl = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv")
cl = cl[(cl.Month >= "2013-01") & (cl.Month <= "2023-12")].groupby("Country")[["comov", "contag"]].mean()
PRIM = ["Coreness_Z", "Degree_Gini_Z", "gateway_centrality", "eca_capres", "Market_Integration"]
H1R = ["Coreness_Z_ER", "Net_Density", "largest_comp_share", "Network_Coreness"]
DESC = ["n_edges", "Net_Density", "Network_Coreness", "n_components", "largest_comp_share", "Degree_Gini",
        "kappa", "Coreness_Z", "Degree_Gini_Z", "gateway_centrality", "eca_capres", "mean_abs_corr",
        "Market_Integration", "k_factors", "stars_lambda", "Spillover_Reception"]
cm = P.groupby("Country")[list(dict.fromkeys(PRIM + H1R + DESC + ["ka_open", "trade_gdp", "mcap_gdp"]))].mean()
y = cm.Spillover_Reception

def pc(x, yv, Z):
    """partial correlation of x and y given columns Z (country means), with p-value"""
    d = pd.concat([x, yv, Z], axis=1).dropna(); n = len(d); k = Z.shape[1]
    A = np.column_stack([np.ones(n), d.iloc[:, 2:].to_numpy(float)])
    rx = d.iloc[:, 0] - A @ np.linalg.lstsq(A, d.iloc[:, 0], rcond=None)[0]
    ry = d.iloc[:, 1] - A @ np.linalg.lstsq(A, d.iloc[:, 1], rcond=None)[0]
    r = np.corrcoef(rx, ry)[0, 1]; df = n - 2 - k; t = r * np.sqrt(df / (1 - r * r))
    return r, 2 * stats.t.sf(abs(t), df), n

say("== 1. DESCRIPTIVES, pooled country-months (n = %d) and SD of country means" % len(P))
for c in DESC:
    s = P[c]; say(f"  {c:22s} mean {s.mean():8.3f} sd {s.std():7.3f} min {s.min():8.3f} p50 {s.median():8.3f} max {s.max():8.3f} | between-SD {cm[c].std():7.3f}")
say("  share of country-months with max shell index >= 2: n/a (panel stores the mean shell index only)")
say("  isolated-node share = not stored; mean n_components %.2f, mean largest-component share %.3f" % (P.n_components.mean(), P.largest_comp_share.mean()))

say("\n== 2. H1 robustness measures (country means, n = 18): r with reception | with contagion")
for c in H1R + ["Coreness_Z"]:
    r, p = stats.pearsonr(cm[c], y); r2, p2 = stats.pearsonr(cm[c], cl.contag.reindex(cm.index))
    say(f"  {c:22s} {r:+.3f} (p {p:.3f}) | {r2:+.3f} (p {p2:.3f})")

say("\n== 3. Within-region subsamples (country means): Europe n=%d, non-Europe n=%d" % ((reg == "Europe").sum(), (reg != "Europe").sum()))
for c in PRIM:
    a = []
    for msk in [reg == "Europe", reg != "Europe"]:
        r, p = stats.pearsonr(cm.loc[msk, c], y[msk]); a.append(f"{r:+.3f} (p {p:.2f})")
    say(f"  {c:22s} Europe {a[0]} | non-Europe {a[1]}")

say("\n== 4. Macro controls (country means): partial r given [ka_open, trade_gdp] (n=18) and + mcap_gdp")
for c in PRIM:
    r1, p1, n1 = pc(cm[c], y, cm[["ka_open", "trade_gdp"]]); r2, p2, n2 = pc(cm[c], y, cm[["ka_open", "trade_gdp", "mcap_gdp"]])
    say(f"  {c:22s} {r1:+.3f} (p {p1:.3f}, n {n1}) | {r2:+.3f} (p {p2:.3f}, n {n2})")
for c in ["ka_open", "trade_gdp", "mcap_gdp"]:
    d = pd.concat([cm[c], y], axis=1).dropna(); r, p = stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1]); say(f"  control {c:14s} r with reception {r:+.3f} (p {p:.3f}, n {len(d)})")

say("\n== 5. Specification ladder, coefficient per pooled SD of the regressor, country-clustered SE")
Q = P.copy(); Q["t"] = pd.PeriodIndex(Q.rec, freq="M").to_timestamp(); Q = Q.set_index(["Country", "t"])
for c in PRIM:
    x = ((Q[c] - Q[c].mean()) / Q[c].std()).rename("x").to_frame()
    row = []
    for nm, kw in [("M1 month FE", dict(time_effects=True)), ("M4 country FE", dict(entity_effects=True)), ("M5 two-way FE", dict(entity_effects=True, time_effects=True))]:
        r = PanelOLS(Q.Spillover_Reception, x, **kw).fit(cov_type="clustered", cluster_entity=True)
        row.append(f"{nm}: {r.params['x']:+.3f} (p {r.pvalues['x']:.3f})")
    say(f"  {c:22s} " + " | ".join(row))
say("  note: M1 with 18 clusters over-rejects for between-identified coefficients; shown for completeness, not for decisions.")

say("\n== 6. Reliability of country means (Spearman-Brown from split-half) and implied attenuation")
yr = pd.PeriodIndex(P.rec, freq="M").year
for c in PRIM + ["Network_Coreness"]:
    a = P[yr % 2 == 0].groupby("Country")[c].mean(); b = P[yr % 2 == 1].groupby("Country")[c].mean()
    sh = a.corr(b); sb = 2 * sh / (1 + sh)
    say(f"  {c:22s} split-half {sh:+.2f}  full-sample reliability {sb:.2f}  attenuation factor {np.sqrt(max(sb,0)):.2f}")

say("\n== 7. Dyadic design: analytic SEs clustered by receiver, and two-way (receiver, month)")
sp = importlib.util.spec_from_file_location("d32", "Code/32_dyadic_clustered.py"); d32 = importlib.util.module_from_spec(sp); _a = sys.argv; sys.argv = ["x"]; sp.loader.exec_module(d32); sys.argv = _a
dy = pd.read_csv("Data/thesis24_panel/dyadic_weekly.csv"); topo = pd.read_csv("Results/network_panel_t24_A2_N20.csv")
topo = topo.rename(columns={"coreness_z_deg": "Coreness_Z", "degree_gini_z_er": "Degree_Gini_Z", "mean_wk": "Market_Integration"})
M = ["Coreness_Z", "Degree_Gini_Z", "gateway_centrality", "Market_Integration"]
topo["M"] = pd.PeriodIndex(topo.Month, freq="M"); dy["M"] = pd.PeriodIndex(dy.Month, freq="M"); dy["M_lag"] = dy.M - 1; dy = dy[dy.Month <= "2023-12"]
m = dy.merge(topo[["Country", "M"] + M], left_on=["receiver", "M_lag"], right_on=["Country", "M"]).dropna(subset=M)
cmd = topo[topo.Country.isin(m.receiver.unique())].groupby("Country")[M].mean()
yy = m.theta.to_numpy(float); gid = (m.sender + "|" + m.Month).to_numpy()
def cv(s, g):
    return (pd.Series(s).groupby(g).sum() ** 2).sum()
for c in M:
    x = m.receiver.map(cmd[c]).to_numpy(float); X = ((x - x.mean()) / cmd[c].std())[:, None]
    yd, Xd = d32.absorb(yy, X, gid); xd = Xd[:, 0]; b = (xd @ yd) / (xd @ xd); e = yd - b * xd; s = xd * e; den = (xd @ xd) ** 2
    v1 = cv(s, m.receiver.to_numpy()) / den; v2 = cv(s, m.Month.to_numpy()) / den; v12 = cv(s, (m.receiver + "|" + m.Month).to_numpy()) / den
    se1 = np.sqrt(v1); se2 = np.sqrt(max(v1 + v2 - v12, 0))
    say(f"  {c:22s} beta {b:+.3f} | receiver-clustered se {se1:.3f} (t {b/se1:+.2f}) | two-way se {se2:.3f} (t {b/se2:+.2f}; p t(17) {2*stats.t.sf(abs(b/se2),17):.3f})")

say("\n== 8. Dyadic table, all columns: restricted wild cluster bootstrap over receivers (Rademacher, B = 999, seed 11)")
rng = np.random.default_rng(11)
ALL = ["Coreness_Z", "Network_Coreness", "Degree_Gini_Z", "Kappa_Z", "gateway_centrality", "mean_abs_corr", "Market_Integration"]
topo2 = pd.read_csv("Results/network_panel_t24_A2_N20.csv").rename(columns={"coreness_z_deg": "Coreness_Z", "degree_gini_z_er": "Degree_Gini_Z",
        "coreness": "Network_Coreness", "mean_wk": "Market_Integration", "kappa_z_er": "Kappa_Z"})
topo2["M"] = pd.PeriodIndex(topo2.Month, freq="M")
m2 = dy.merge(topo2[["Country", "M"] + ALL], left_on=["receiver", "M_lag"], right_on=["Country", "M"]).dropna(subset=ALL)
cm2 = topo2[topo2.Country.isin(m2.receiver.unique())].groupby("Country")[ALL].mean()
y2 = m2.theta.to_numpy(float); rcv = m2.receiver.to_numpy(); keys = np.unique(rcv); idx = {k: np.where(rcv == k)[0] for k in keys}
def zx(c):
    x = m2.receiver.map(cm2[c]).to_numpy(float); return (x - x.mean()) / cm2[c].std()
def fit(yd, Xd):
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]; e = yd - Xd @ b
    XtXi = np.linalg.inv(Xd.T @ Xd); meat = sum(np.outer(Xd[i].T @ e[i], Xd[i].T @ e[i]) for i in idx.values())
    G = len(keys); n, k = Xd.shape; V = XtXi @ meat @ XtXi * G / (G - 1) * (n - 1) / (n - k)
    return b, np.sqrt(np.diag(V))
def wildr(yd, Xd, B=999):
    b, se = fit(yd, Xd); t0 = b[0] / se[0]
    if Xd.shape[1] > 1:
        br = np.linalg.lstsq(Xd[:, 1:], yd, rcond=None)[0]; fitted = Xd[:, 1:] @ br
    else:
        fitted = np.zeros_like(yd)
    er = yd - fitted; ts = []
    for _ in range(B):
        w = np.empty(len(yd)); v = rng.choice([-1.0, 1.0], len(keys))
        for k_, s_ in zip(keys, v): w[idx[k_]] = s_
        bb, ss = fit(fitted + er * w, Xd); ts.append(bb[0] / ss[0])
    return b[0], se[0], np.mean(np.abs(ts) >= abs(t0))
g_sm = (m2.sender + "|" + m2.Month).to_numpy(); g_smr = (m2.sender + "|" + m2.Month + "|" + m2.recv_region).to_numpy()
mean_theta = m2.theta.mean()
say(f"  {len(m2)} dyad-months, {len(keys)} receivers, mean theta {mean_theta:.3f}")
for c in ALL:
    row = []
    for gname, g in [("sxm", g_sm), ("sxm+region", g_smr)]:
        for ctrl in [False, True]:
            if ctrl and c == "Market_Integration":
                row.append("   ---          "); continue
            X = zx(c)[:, None] if not ctrl else np.column_stack([zx(c), zx("Market_Integration")])
            yd, Xd = d32.absorb(y2, X, g); b, se, p = wildr(yd, Xd)
            row.append(f"{b:+.3f} (p {p:.3f})")
            if gname == "sxm" and not ctrl:
                bound = 100 * max(abs(b - 1.96 * se), abs(b + 1.96 * se)) / mean_theta
    say(f"  {c:20s} sxm {row[0]} | sxm+wbar {row[1]} | +region {row[2]} | +region+wbar {row[3]} | bound {bound:.1f}%")

say("\n== 9. Country-level correlations excluding Sweden (12 of its 20 node tickers are foreign listing lines), n = 17")
ex = cm.index != "Sweden"
for c in PRIM + ["Network_Coreness"]:
    r, p = stats.pearsonr(cm.loc[ex, c], y[ex]); r2, p2 = stats.pearsonr(cm.loc[ex, c], cl.contag.reindex(cm.index)[ex])
    say(f"  {c:22s} reception {r:+.3f} (p {p:.3f}) | contagion {r2:+.3f} (p {p2:.3f})")

open("Analysis/A2/a40_checks.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
