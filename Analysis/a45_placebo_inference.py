"""
a45_placebo_inference.py -- Size of the decision procedures under a true null
(review 2026-12-08). Extends the last row of Table 6.2: the regressor is replaced
by noise drawn once per country, and we record how often each procedure rejects
at nominal 5%:
  * restricted wild cluster bootstrap on the Mundlak between coefficient
    (Webb weights, country clusters, as in a20_amended.mundlak_wild)
  * analytic country-clustered t-test on the same coefficient
  * exact t-test on the correlation across the 18 country means
Noise is constant within country, so xW = 0 and the Mundlak regression reduces
to the month-demeaned outcome on the country-level regressor.

Run: python Analysis/a45_placebo_inference.py [--draws 600 --boot 399]
Writes Analysis/A2/a45_placebo_inference.txt (the thesis reports the 600-draw run).
"""
import argparse, math
import numpy as np, pandas as pd
from scipy import stats

WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])

ap = argparse.ArgumentParser()
ap.add_argument("--panel", default="Data/panel_A2_N20_weekly.csv")
ap.add_argument("--draws", type=int, default=600)
ap.add_argument("--boot", type=int, default=399)
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()

P = pd.read_csv(a.panel).dropna(subset=["Spillover_Reception"])
P["rec_month"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str)
P = P[P.rec_month <= "2023-12"].reset_index(drop=True)
y = (P.Spillover_Reception - P.groupby("Month").Spillover_Reception.transform("mean")).to_numpy()
codes, C = pd.factorize(P.Country); G = len(C)
mon = pd.factorize(P.Month)[0]
ybar = P.groupby("Country").Spillover_Reception.mean().reindex(C).to_numpy()
out = [f"{len(P)} country-months, {G} countries, {a.draws} draws, {a.boot} bootstrap replications, seed {a.seed}"]; print(out[0])

def month_demean(v):
    s = np.bincount(mon, v); n = np.bincount(mon); return v - (s / n)[mon]

def clustered_t(x, yy):
    xx = x @ x; b = (x @ yy) / xx; e = yy - x * b
    sc = np.bincount(codes, x * e, minlength=G)
    V = G / (G - 1) * (sc @ sc) / xx**2
    return b, b / math.sqrt(V)

rng = np.random.default_rng(a.seed)
rej = dict(boot=0, analytic=0, means=0)
for d in range(a.draws):
    v = rng.standard_normal(G)
    x = month_demean(v[codes]); x = x / x.std()
    b0, t0 = clustered_t(x, y)
    # restricted: impose b=0 -> fitted = 0 (no other regressors), residual = y
    W = rng.choice(WEBB, size=(a.boot, G))
    ts = np.empty(a.boot)
    for k in range(a.boot):
        ts[k] = clustered_t(x, y * W[k][codes])[1]
    rej["boot"] += np.mean(np.abs(ts) >= abs(t0)) < 0.05
    rej["analytic"] += 2 * stats.t.sf(abs(t0), G - 1) < 0.05
    r = np.corrcoef(v, ybar)[0, 1]; t = r * math.sqrt((G - 2) / (1 - r * r))
    rej["means"] += 2 * stats.t.sf(abs(t), G - 2) < 0.05
for k, n in rej.items():
    p = n / a.draws
    out.append(f"{k:9s} rejection rate {p:.3f}  (MC s.e. {math.sqrt(p*(1-p)/a.draws):.3f})"); print(out[-1])
open("Analysis/A2/a45_placebo_inference.txt", "w").write("\n".join(out) + "\n")
