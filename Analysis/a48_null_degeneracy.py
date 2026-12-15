"""a48_null_degeneracy.py -- how often the random-graph null is (near-)degenerate,
and whether the between-country results depend on extreme z-scores (Roger, 15 Dec 2026).
z = NaN when the SD over the 50 null graphs is below 1e-12 (Code/03_network_panel.py,
null_normalise); such windows drop out of every analysis of that measure."""
import numpy as np, pandas as pd
from scipy import stats
T = pd.read_csv("Results/network_panel_t24_A2_N20.csv")
print(f"Primary network panel: {len(T)} windows")
for c, lab in [("coreness_z_deg", "Coreness z (degree-preserving)"), ("coreness_z_er", "Coreness z (ER)"),
               ("degree_gini_z_er", "Degree Gini z (ER)"), ("kappa_z_er", "kappa z (ER)")]:
    s = T[c]
    print(f"  {lab:32s} null SD=0 (NaN): {s.isna().sum():3d}  |z|>4: {(s.abs()>4).sum():4d} ({100*(s.abs()>4).mean():.1f}%)"
          f"  |z|>6: {(s.abs()>6).sum():3d}  range [{s.min():.2f}, {s.max():.2f}]")
nan = T[T.coreness_z_deg.isna()]
print("\nCoreness z NaN windows: mean edges %.1f (panel %.1f); by country:" % (nan.n_edges.mean(), T.n_edges.mean()))
print(nan.Country.value_counts().to_string())
big = T[T.coreness_z_deg.abs() > 6]
print("Coreness |z|>6 windows: mean edges %.1f, mean largest-comp share %.2f" % (big.n_edges.mean(), big.largest_comp_share.mean()))

P = pd.read_csv("Data/panel_A2_N20_weekly_macro.csv").dropna(subset=["Spillover_Reception"])
y = P.groupby("Country").Spillover_Reception.mean()
print(f"\nBetween-country correlation with weekly reception (n={len(y)}):")
for c in ["Coreness_Z", "Degree_Gini_Z"]:
    x = P[c]
    variants = {"primary": x, "winsorised at +/-4": x.clip(-4, 4),
                "|z|>4 windows dropped": x.where(x.abs() <= 4),
                "rank within month": P.groupby("Month")[c].rank(pct=True)}
    for k, v in variants.items():
        cm = v.groupby(P.Country).mean().loc[y.index]
        r, p = stats.pearsonr(cm, y)
        print(f"  {c:14s} {k:24s} r {r:+.3f} (p {p:.3f})")
