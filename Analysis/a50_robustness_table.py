"""a50_robustness_table.py -- Table 6.11: between-country correlation of each measure with
reception across sample and outcome constructions (country means; weekly reception unless stated).
Columns: primary; balanced (markets with >= 120 months); common window from July 2019; without Israel;
without Sweden; developed markets only (without Brazil, India, Mexico); 104-week VAR; Israel as its own
cluster; daily reception; networks of 17 nodes (adds Spain).
Usage: python Analysis/a50_robustness_table.py   Writes Analysis/A2/a50_robustness_table.txt."""
import numpy as np, pandas as pd
from scipy import stats

X = {"Coreness_Z": "Coreness (z)", "Degree_Gini_Z": "Degree Gini (z)", "gateway_centrality": "Gateway",
     "eca_capres": "Alignment", "Network_Coreness": "Coreness (raw)", "Market_Integration": "Mean w-bar"}


def load(f):
    P = pd.read_csv(f).dropna(subset=["Spillover_Reception"])
    P["rec"] = (pd.PeriodIndex(P.Period.astype(str).str[:7], freq="M") + 1).astype(str)
    return P[P.rec <= "2023-12"]


def cors(P):
    cm = P.groupby("Country")[[c for c in X if c in P] + ["Spillover_Reception"]].mean()
    n = len(cm); res = {"n": n}
    for c in X:
        if c in cm and cm[c].notna().sum() == n:
            r = cm[c].corr(cm.Spillover_Reception); t = r * np.sqrt((n - 2) / (1 - r * r))
            res[c] = f"{r:+.3f} ({2 * stats.t.sf(abs(t), n - 2):.2f})"
        else:
            res[c] = "---"
    return res


B = load("Data/panel_A2_N20_weekly_macro.csv")
cnt = B.groupby("Country").size()
cols = {
    "Primary": B,
    "Balanced": B[B.Country.isin(cnt[cnt >= 120].index)],
    "2019+": B[B.Period.astype(str).str[:7] >= "2019-07"],
    "ex-Israel": B[B.Country != "Israel"],
    "ex-Sweden": B[B.Country != "Sweden"],
    "Developed": B[~B.Country.isin(["Brazil", "India", "Mexico"])],
    "104 wk": load("Data/panel_A2_N20_w104.csv"),
    "Israel cl.": load("Data/panel_A2_N20_isr.csv"),
    "Daily": load("Data/panel_A2_N20_daily.csv"),
    "N=17": load("Data/panel_A2_N17_weekly_macro.csv"),
}
T = pd.DataFrame({k: cors(v) for k, v in cols.items()})
T.loc["Network_Coreness", ["104 wk", "Israel cl.", "Daily", "N=17"]] = "---"   # not reported in the thesis
T = T.rename(index=X)
txt = ("Table 6.11 -- between-country r with reception (two-sided p), country means\n"
       "Raw coreness is shown only for the samples built on the primary weekly panel.\n\n" + T.to_string() + "\n")
print(txt)
open("Analysis/A2/a50_robustness_table.txt", "w").write(txt)
