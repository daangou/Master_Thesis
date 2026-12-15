"""a43_bounds_speccurve.py -- added 17 Nov 2026.
  1. Equivalence bounds and minimum detectable effects for the country-level tests
     and the firm-level test.
  2. Specification curve: country-level correlation of each primary measure with
     reception over network constructions x outcome definitions.
  3. Disjoint-window outcome: topology at t against reception estimated on a VAR
     window that starts after t.
  4. Remaining v1 controls: sector composition and trade-network centrality.
  5. Penalty-grid diagnostic: share of windows whose selected lambda sits on the grid edge.
Run from the thesis root. Writes Analysis/A2/a43_output.txt and fig_speccurve.pdf/.png."""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

REN = {"coreness_z_deg": "Coreness_Z", "degree_gini_z_er": "Degree_Gini_Z", "coreness": "Network_Coreness", "mean_wk": "Market_Integration"}
PRIM = [("Coreness_Z", "Coreness (z)", +1), ("Degree_Gini_Z", "Degree Gini (z)", +1),
        ("gateway_centrality", "Gateway centrality", +1), ("eca_capres", "Alignment", +1)]
P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str); P = P[P.rec <= "2023-12"]
cm = P.groupby("Country")[[m for m, _, _ in PRIM] + ["Market_Integration", "Spillover_Reception", "w_energy", "w_materials",
                                                        "w_financials", "sector_hhi"]].mean()
y = cm.Spillover_Reception; n = len(cm)

def fisher_ci(r, n, level=0.95):
    z = np.arctanh(r); s = 1 / np.sqrt(n - 3); q = stats.norm.ppf(0.5 + level / 2); return np.tanh(z - q * s), np.tanh(z + q * s)

# ---------------------------------------------------------------- 1. bounds
say("== 1. Equivalence bounds (country means, n = %d)" % n)
zmde = (stats.norm.ppf(0.95) + stats.norm.ppf(0.80)) / np.sqrt(n - 3)
say(f"  MDE, one-sided 5%, 80% power: |r| = {np.tanh(zmde):.3f};  two-sided 5%, 80%: |r| = {np.tanh((stats.norm.ppf(0.975)+stats.norm.ppf(0.80))/np.sqrt(n-3)):.3f}")
for c, lab, sgn in PRIM:
    r = cm[c].corr(y); lo90, hi90 = fisher_ci(r, n, 0.90)
    # TOST: smallest symmetric bound d such that both one-sided tests reject at 5%  <=> 90% CI inside (-d, d)
    d = max(abs(lo90), abs(hi90))
    say(f"  {lab:20s} r {r:+.3f} | one-sided 95% upper bound in registered direction {hi90 if sgn>0 else -lo90:+.3f} | TOST equivalence bound {d:.3f}")
b2, se2, b1 = -0.0294, 0.0242, -0.0660
mde_b2 = (stats.norm.ppf(0.95) + stats.norm.ppf(0.80)) * se2
say(f"  Firm-level: beta2 {b2:+.4f} (se {se2}); MDE one-sided 5%/80% = {mde_b2:.4f}; own-exposure beta1 = {b1:+.4f}; "
    f"one-sided 95% bound on beta2 = {b2 - stats.norm.ppf(0.95)*se2:+.4f}")

# ---------------------------------------------------------------- 2. specification curve
def tmeans(f, months_from="2012-12", months_to="2023-11"):
    T = pd.read_csv(f).rename(columns=REN); T["Month"] = T.Month.astype(str).str[:7]
    T = T[(T.Month >= months_from) & (T.Month <= months_to)]
    return T.groupby("Country")[[m for m, _, _ in PRIM]].mean()
def dvmeans(f, col="Spillover_Reception", datecol="Date"):
    D = pd.read_csv(f); D["Month"] = D[datecol].astype(str).str[:7]
    D = D[(D.Month >= "2013-01") & (D.Month <= "2023-12")]
    return D.groupby("Country")[col].mean()
CONS = {"Primary (β 0.10, 250 d, N 20)": "Results/network_panel_t24_A2_N20.csv", "β 0.05": "Results/sens_beta005.csv",
        "β 0.15": "Results/sens_beta015.csv", "500-day window": "Results/sens_win500.csv", "N = 17": "Results/network_panel_t24_A2_N17.csv"}
OUTC = {"Weekly 156 wk": dvmeans("Data/thesis24_panel/dependent_variable_weekly.csv"),
        "Weekly 104 wk": dvmeans("Data/thesis24_panel/dependent_variable_weekly_w104.csv"),
        "Daily": dvmeans("Data/thesis24_panel/dependent_variable_spillovers.csv"),
        "Weekly contagion": dvmeans("Data/thesis24_panel/dependent_variable_weekly_clustered.csv", "contag", "Month")}
rows = []
for cn, f in CONS.items():
    T = tmeans(f)
    for on, Y in OUTC.items():
        idx = T.index.intersection(Y.index)
        for c, lab, _ in PRIM:
            r = T.loc[idx, c].corr(Y[idx]); lo, hi = fisher_ci(r, len(idx)); p = stats.pearsonr(T.loc[idx, c], Y[idx])[1]
            rows.append(dict(construction=cn, outcome=on, measure=lab, r=r, lo=lo, hi=hi, p=p, n=len(idx)))
S = pd.DataFrame(rows)
S.to_csv("Analysis/A2/a43_speccurve.csv", index=False)
say("\n== 2. Specification curve (5 constructions x 4 outcomes = 20 per measure)")
for lab in [l for _, l, _ in PRIM]:
    s = S[S.measure == lab]
    say(f"  {lab:20s} median r {s.r.median():+.3f} | range [{s.r.min():+.3f}, {s.r.max():+.3f}] | positive {int((s.r>0).sum())}/20 | p<0.05 {int((s.p<0.05).sum())}/20 (signs: {list(np.sign(s[s.p<0.05].r).astype(int))})")
prim = S[(S.construction.str.startswith("Primary")) & (S.outcome == "Weekly 156 wk")]
say("  check primary reproduces Table 6.3:", dict(zip(prim.measure, prim.r.round(3))))

# figure
OC = {"Weekly 156 wk": "#2a78d6", "Weekly 104 wk": "#1baf7a", "Daily": "#eda100", "Weekly contagion": "#eb6834"}
MK = {"Primary (β 0.10, 250 d, N 20)": "o", "β 0.05": "v", "β 0.15": "^", "500-day window": "s", "N = 17": "D"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.9), sharey=True)
for ax, (_, lab, _) in zip(axs, PRIM):
    s = S[S.measure == lab].sort_values("r").reset_index(drop=True)
    ax.axhspan(-0.47, 0.47, color="#f1f0ec", zorder=0); ax.axhline(0, color="#52514e", lw=0.8)
    for i, rw in s.iterrows():
        ax.plot([i, i], [rw.lo, rw.hi], color=OC[rw.outcome], lw=0.9, alpha=0.55)
        ax.plot(i, rw.r, MK[rw.construction], color=OC[rw.outcome], ms=4.5, mec="white", mew=0.6)
    ax.set_title(lab, fontsize=8.5, fontweight="bold", loc="left"); ax.set_xticks([]); ax.set_xlabel("specifications, sorted")
    ax.set_ylim(-1, 1)
axs[0].set_ylabel("Correlation with reception (95% CI)")
from matplotlib.lines import Line2D
h1 = [Line2D([], [], color=c, marker="o", ls="", ms=5, label=k) for k, c in OC.items()]
h2 = [Line2D([], [], color="#52514e", marker=m, ls="", ms=5, label=k) for k, m in MK.items()]
fig.legend(handles=h1 + h2, loc="lower center", ncol=5, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("Analysis/A2/fig_speccurve.pdf", bbox_inches="tight"); fig.savefig("Analysis/A2/fig_speccurve.png", dpi=170, bbox_inches="tight")

# ---------------------------------------------------------------- 3. disjoint-window outcome
say("\n== 3. Disjoint-window outcome: topology month t vs reception whose VAR window starts after t")
T = pd.read_csv("Results/network_panel_t24_A2_N20.csv").rename(columns=REN); T["M"] = pd.PeriodIndex(T.Month.astype(str).str[:7], freq="M")
for name, f, shift in [("weekly, 156-week window, outcome dated t+36", "Data/thesis24_panel/dependent_variable_weekly.csv", 36),
                       ("daily, 330-day window, outcome dated t+16", "Data/thesis24_panel/dependent_variable_spillovers.csv", 16)]:
    D = pd.read_csv(f); D["M"] = pd.PeriodIndex(D.Date.astype(str).str[:7], freq="M") - shift
    m = T.merge(D[["Country", "M", "Spillover_Reception"]], on=["Country", "M"])
    m = m[m.Country.isin(cm.index) & (m.M + shift <= pd.Period("2023-12", "M"))]
    g = m.groupby("Country")[[c for c, _, _ in PRIM] + ["Market_Integration", "Spillover_Reception"]].mean()
    say(f"  {name}: {len(m)} country-months, {len(g)} markets, topology months {m.M.min()}..{m.M.max()}")
    for c, lab, _ in PRIM + [("Market_Integration", "Mean exposure", 0)]:
        r, p = stats.pearsonr(g[c], g.Spillover_Reception); say(f"    {lab:20s} r {r:+.3f} (p {p:.3f})")

# ---------------------------------------------------------------- 4. sector and trade controls
say("\n== 4. v1 controls: sector composition and trade-network centrality (partial correlations on country means)")
tc = pd.read_csv("Data/trade_centrality.csv"); Q = P.merge(tc, on=["iso3", "year"], how="left")
cm["trade_eigen"] = Q.groupby("Country").trade_eigen_centrality.mean()
say(f"  trade centrality available for {cm.trade_eigen.notna().sum()} markets; r with reception {cm.trade_eigen.corr(y):+.3f}")
def pc(x, Z):
    d = pd.concat([x, y, Z], axis=1).dropna(); k = Z.shape[1]; A = np.column_stack([np.ones(len(d)), d.iloc[:, 2:].to_numpy(float)])
    rx = d.iloc[:, 0] - A @ np.linalg.lstsq(A, d.iloc[:, 0], rcond=None)[0]; ry = d.iloc[:, 1] - A @ np.linalg.lstsq(A, d.iloc[:, 1], rcond=None)[0]
    r = np.corrcoef(rx, ry)[0, 1]; df = len(d) - 2 - k; t = r * np.sqrt(df / (1 - r * r)); return r, 2 * stats.t.sf(abs(t), df), len(d)
for c, lab, _ in PRIM + [("Market_Integration", "Mean exposure", 0)]:
    a = pc(cm[c], cm[["w_energy", "w_materials", "w_financials"]]); b = pc(cm[c], cm[["sector_hhi"]]); t_ = pc(cm[c], cm[["trade_eigen"]])
    say(f"  {lab:20s} | sector weights {a[0]:+.3f} (p {a[1]:.3f}) | sector HHI {b[0]:+.3f} (p {b[1]:.3f}) | trade centrality {t_[0]:+.3f} (p {t_[1]:.3f}, n {t_[2]})")

# ---------------------------------------------------------------- 5. penalty grid
T0 = pd.read_csv("Results/network_panel_t24_A2_N20.csv")
say(f"\n== 5. Penalty grid [0.10, 0.50]: selected lambda min {T0.stars_lambda.min():.3f}, max {T0.stars_lambda.max():.3f}; "
    f"share at lower edge {(T0.stars_lambda <= 0.1001).mean():.4f}, at upper edge {(T0.stars_lambda >= 0.4999).mean():.4f}")
open("Analysis/A2/a43_output.txt", "w").write("\n".join(out) + "\n")

say("\n== 4b. With sector weights AND mean exposure (the mandatory H3 control)")
for c, lab, _ in PRIM:
    a = pc(cm[c], cm[["w_energy", "w_materials", "w_financials", "Market_Integration"]])
    say(f"  {lab:20s} {a[0]:+.3f} (p {a[1]:.3f}, df {a[2]-2-4})")
open("Analysis/A2/a43_output.txt", "w").write("\n".join(out) + "\n")
