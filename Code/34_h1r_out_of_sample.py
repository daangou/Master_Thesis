"""
34_h1r_out_of_sample.py -- Confirmatory test of H1-R (Amendment 2, sec 3).

Exactly as pre-specified on 2026-11-04, before the 2024-2026 data existed
locally:
  * for each month t whose reception month t+1 lies in 2024-01 .. last
    available month: cross-sectional Pearson corr(Coreness_Z_t, reception_{t+1})
    across the markets of the 18-market panel;
  * regress on that month's standardised cross-sectional mean reception,
    standardised with the 2011-2023 mean and SD;
  * Newey-West HAC, 6 lags; one-sided p for slope > 0; decision at 0.05.
Secondary (exploratory): the same for Degree_Gini_Z.
In-sample (2011-2023) slopes are printed alongside for reference only.

Run: python Code/34_h1r_out_of_sample.py [--panel ...]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
PANEL18 = ["Australia", "Belgium", "Brazil", "Canada", "Finland", "France", "Germany",
           "Hong Kong", "India", "Israel", "Italy", "Japan", "Mexico", "Netherlands",
           "Sweden", "Switzerland", "UK", "USA"]


def slope(cc, z, lags=6):
    m = sm.OLS(cc, sm.add_constant(z)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    b, p2 = m.params.iloc[1], m.pvalues.iloc[1]
    return b, (p2 / 2 if b > 0 else 1 - p2 / 2), len(cc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(ROOT / "Data" / "master_thesis_panel_t24_ext.csv"))
    a = ap.parse_args()
    P = pd.read_csv(a.panel).dropna(subset=["Spillover_Reception"])
    P = P[P.Country.isin(PANEL18)]
    # 03b stores the topology month in Month/Period and reception of t+1 in the same row
    per = "Period" if "Period" in P.columns else "Month"
    P["rec_month"] = (pd.PeriodIndex(P[per], freq="M") + 1).astype(str)
    g = P.groupby(per)
    mr = g.Spillover_Reception.mean()
    rec_m = g.rec_month.first()
    ins = rec_m <= "2023-12"
    mu, sd = mr[ins].mean(), mr[ins].std()
    z = (mr - mu) / sd
    oos = rec_m >= "2024-01"
    print(f"months in-sample {ins.sum()}, out-of-sample {oos.sum()} "
          f"({rec_m[oos].min()} .. {rec_m[oos].max()}), markets {P.Country.nunique()}")
    for x, role in [("Coreness_Z", "PRIMARY (H1-R)"), ("Degree_Gini_Z", "secondary, exploratory")]:
        cc = g.apply(lambda d: d[x].corr(d.Spillover_Reception))
        b_in, p_in, n_in = slope(cc[ins].dropna(), z[ins].loc[cc[ins].dropna().index], lags=12)
        c_o = cc[oos].dropna()
        if len(c_o) < 6:
            print(f"\n{x}: in-sample slope {b_in:+.3f} (p {p_in:.3f}); no out-of-sample months yet")
            continue
        b, p, n = slope(c_o, z.loc[c_o.index])
        verdict = "SUPPORTED" if (b > 0 and p < 0.05) else "NOT REPLICATED"
        print(f"\n{x} -- {role}")
        print(f"  in-sample 2011-2023 (reference): slope {b_in:+.3f}, one-sided p {p_in:.3f}, n={n_in}")
        print(f"  OUT-OF-SAMPLE 2024+           : slope {b:+.3f}, one-sided p {p:.3f}, n={n}  -> {verdict if role.startswith('PRIMARY') else '(exploratory)'}")


if __name__ == "__main__":
    main()
