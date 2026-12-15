"""a42_figures.py -- descriptive and summary figures added 17 Nov 2026.
Run from the thesis root:  python Analysis/a42_figures.py
Writes Analysis/A2/fig_networks.pdf, fig_reception_time.pdf, fig_forest.pdf,
fig_country_scatter.pdf (and .png previews)."""
import pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from scipy import stats

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
REGC = {"Europe": BLUE, "Americas": ORANGE, "AsiaPacific": AQUA}
REGN = {"Europe": "Europe", "Americas": "Americas", "AsiaPacific": "Asia-Pacific"}
ISO = {"Australia": "AUS", "Belgium": "BEL", "Brazil": "BRA", "Canada": "CAN", "Finland": "FIN", "France": "FRA",
       "Germany": "DEU", "Hong Kong": "HKG", "India": "IND", "Israel": "ISR", "Italy": "ITA", "Japan": "JPN",
       "Mexico": "MEX", "Netherlands": "NLD", "Sweden": "SWE", "Switzerland": "CHE", "UK": "GBR", "USA": "USA"}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False,
                     "pdf.fonttype": 42})

def save(fig, name):
    fig.savefig(f"Analysis/A2/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"Analysis/A2/{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- panel
P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
P["rec"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str); P = P[P.rec <= "2023-12"]
reg = P.groupby("Country").Region.first()

# ---------------------------------------------------------------- 1. example networks
nets = pickle.load(open("Results/networks_t24_A2_N20.pkl", "rb"))
topo = pd.read_csv("Results/network_panel_t24_A2_N20.csv").set_index(["Country", "Month"])
EX = [("Germany", "2019-12"), ("Japan", "2019-12"), ("Brazil", "2019-12")]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.75))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#dce9f8", "#0f3f7a"])
wmax = max(np.max(nets[k]["wk"]) for k in EX)
for ax, key in zip(axs, EX):
    v = nets[key]; pc = np.asarray(v["pc"]); A = np.abs(pc); np.fill_diagonal(A, 0)
    G = nx.from_numpy_array(A)
    pos = nx.spring_layout(G, seed=3, k=0.55, weight="weight")
    core = nx.core_number(G)
    ew = [1.0 + 6 * G[u][w]["weight"] for u, w in G.edges()]
    nx.draw_networkx_edges(G, pos, ax=ax, width=ew, edge_color="#9b9a95", alpha=0.85)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=70, node_color=[cmap(x / wmax) for x in v["wk"]],
                           edgecolors="white", linewidths=1.0)
    row = topo.loc[key]
    iso = sum(1 for _, d in G.degree() if d == 0)
    ax.set_title(f"{key[0]}, {key[1]}", color=INK)
    ax.text(0.5, -0.04, f"{G.number_of_edges()} edges · {iso} isolated · max core {max(core.values())}",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK2)
    ax.axis("off")
sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0, wmax))
cb = fig.colorbar(sm, ax=axs, fraction=0.025, pad=0.01); cb.set_label("Foreign exposure $w_k$", color=INK)
cb.outline.set_visible(False)
save(fig, "fig_networks")

# ---------------------------------------------------------------- 2. reception over time by region
W = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly.csv"); W["Month"] = W.Date.str[:7]
C = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv")
keep = set(reg.index)
W = W[W.Country.isin(keep) & (W.Month >= "2013-01") & (W.Month <= "2023-12")]
C = C[C.Country.isin(keep) & (C.Month >= "2013-01") & (C.Month <= "2023-12")]
W["Region"] = W.Country.map(reg); C["Region"] = C.Country.map(reg)
gw = W.groupby(["Month", "Region"]).Spillover_Reception.mean().unstack()
gc = C.groupby(["Month", "Region"]).contag.mean().unstack()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7))
for ax, D, t in [(axs[0], gw, "Generalised reception (FROM)"), (axs[1], gc, "Cross-region contagion share")]:
    x = pd.PeriodIndex(D.index, freq="M").to_timestamp()
    for r in ["Europe", "Americas", "AsiaPacific"]:
        ax.plot(x, D[r], color=REGC[r], lw=1.6, label=REGN[r])
    ax.set_title(t, loc="left", color=INK); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylabel("% of forecast-error variance")
axs[0].legend(loc="lower right", fontsize=7.5, handlelength=1.5)
fig.tight_layout(); save(fig, "fig_reception_time")

# ---------------------------------------------------------------- 3. forest plot of country-level correlations
cm = P.groupby("Country")[["Coreness_Z", "Network_Coreness", "Degree_Gini_Z", "Degree_Gini", "kappa",
                           "gateway_centrality", "eca_capres", "mean_abs_corr", "Market_Integration",
                           "Spillover_Reception"]].mean()
cl = pd.read_csv("Data/thesis24_panel/dependent_variable_weekly_clustered.csv")
cl = cl[(cl.Month >= "2013-01") & (cl.Month <= "2023-12")].groupby("Country").contag.mean().reindex(cm.index)
LAB = [("Coreness_Z", "H1  Coreness (z)"), ("Network_Coreness", "H1  Coreness (raw)"),
       ("Degree_Gini_Z", "H2  Degree Gini (z)"), ("Degree_Gini", "H2  Degree Gini (raw)"), ("kappa", "H2  $\\kappa$ (raw)"),
       ("gateway_centrality", "H3  Gateway centrality"), ("eca_capres", "H3  Alignment"),
       ("mean_abs_corr", "     Mean residual corr. $\\bar c$"), ("Market_Integration", "     Mean exposure $\\bar w$")]
def ci(r, n=18):
    z = np.arctanh(r); s = 1 / np.sqrt(n - 3); return np.tanh(z - 1.96 * s), np.tanh(z + 1.96 * s)
fig, ax = plt.subplots(figsize=(5.6, 3.3))
ax.axvspan(-0.47, 0.47, color="#f1f0ec", zorder=0)
ax.axvline(0, color=INK2, lw=0.8)
for i, (c, lab) in enumerate(LAB):
    y = len(LAB) - 1 - i
    for dy, yv, col, mk in [(0.14, cm.Spillover_Reception, BLUE, "o"), (-0.14, cl, ORANGE, "s")]:
        r = cm[c].corr(yv); lo, hi = ci(r)
        ax.plot([lo, hi], [y + dy, y + dy], color=col, lw=1.6, solid_capstyle="round")
        ax.plot(r, y + dy, mk, color=col, ms=5, mec="white", mew=0.8)
ax.set_yticks(range(len(LAB))); ax.set_yticklabels([l for _, l in LAB][::-1])
ax.set_xlim(-1, 1); ax.set_xlabel("Correlation across 18 country means (95% CI)")
ax.plot([], [], "o-", color=BLUE, label="Total reception"); ax.plot([], [], "s-", color=ORANGE, label="Cross-region contagion")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, "fig_forest")

# ---------------------------------------------------------------- 4. country scatter
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
for ax, (c, t) in zip(axs, [("Market_Integration", "Mean exposure $\\bar w$"), ("Coreness_Z", "Coreness ($z$)"),
                            ("gateway_centrality", "Gateway centrality")]):
    for r in ["Europe", "Americas", "AsiaPacific"]:
        m = reg.reindex(cm.index) == r
        ax.scatter(cm.loc[m, c], cm.loc[m, "Spillover_Reception"], s=30, color=REGC[r], edgecolor="white",
                   linewidth=0.8, label=REGN[r], zorder=3)
    for k, row in cm.iterrows():
        ax.annotate(ISO[k], (row[c], row.Spillover_Reception), xytext=(3, 2), textcoords="offset points",
                    fontsize=6, color=INK2)
    r, p = stats.pearsonr(cm[c], cm.Spillover_Reception)
    ax.set_title(f"{t}:  r = {r:+.2f}", loc="left", color=INK); ax.set_xlabel(t)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("Weekly reception, country mean"); axs[0].legend(loc="lower right", fontsize=7, handletextpad=0.2)
fig.tight_layout(); save(fig, "fig_country_scatter")
print("figures written")
