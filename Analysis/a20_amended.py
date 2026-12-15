"""
a20_amended.py -- Results under Amendment 2 (2026-11-04).

Primary: 18 markets, matched N = 20 (cap-ranked), lag-augmented w_k, weekly
generalised FROM (156-week VAR) and weekly cross-region contagion.
Decision basis: between-country correlations on country means (exact t,
Fisher-z CI), Holm over four primary measures; Mundlak between coefficient
with restricted wild cluster bootstrap (Webb weights, country clusters).

Usage:
  python Analysis/a20_amended.py --panel <merged weekly panel> \
      --clustered Data/thesis24_panel/dependent_variable_weekly_clustered.csv \
      --label primary
"""
import argparse, math
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

PRIMARY = {"Coreness_Z": +1, "Degree_Gini_Z": +1, "gateway_centrality": +1, "eca_capres": +1}
OTHER = ["Network_Coreness", "Degree_Gini", "kappa", "Kappa_Z", "freeman_centralization",
         "mean_abs_corr", "Market_Integration"]
WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])


def pval(r, n, k=0):
    df = n - 2 - k; t = r * math.sqrt(df / (1 - r * r)); return 2 * stats.t.sf(abs(t), df)


def ci(r, n):
    z = math.atanh(r); se = 1 / math.sqrt(n - 3)
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


def partial(d, y, x, ctrl):
    Z = np.column_stack([np.ones(len(d))] + [d[c].values for c in ctrl])
    f = lambda v: d[v].values - Z @ np.linalg.lstsq(Z, d[v].values, rcond=None)[0]
    return float(np.corrcoef(f(y), f(x))[0, 1])


def mundlak_wild(P, x, y, ctrl=(), B=999, seed=7):
    rng = np.random.default_rng(seed)
    D = P[["Country", "Month", y, x] + list(ctrl)].dropna().copy()
    D["xz"] = (D[x] - D[x].mean()) / D[x].std()
    D["xB"] = D.groupby("Country").xz.transform("mean"); D["xW"] = D.xz - D.xB
    cols = ["xB", "xW"]
    for c in ctrl:
        D[c + "B"] = D.groupby("Country")[c].transform("mean"); D[c + "W"] = D[c] - D[c + "B"]
        cols += [c + "B", c + "W"]
    dm = lambda v: (v - v.groupby(D.Month).transform("mean")).values
    yv = dm(D[y]); X = np.column_stack([dm(D[c]) for c in cols])
    D = D.reset_index(drop=True); cl = {k: np.array(v) for k, v in D.groupby("Country").indices.items()}

    def fit(yy):
        XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ X.T @ yy; e = yy - X @ b
        meat = sum(np.outer(X[i].T @ e[i], X[i].T @ e[i]) for i in cl.values())
        G = len(cl); V = G / (G - 1) * XtXi @ meat @ XtXi
        return b[0], b[0] / math.sqrt(V[0, 0])
    b0, t0 = fit(yv)
    Xr = X[:, 1:]; fitted = Xr @ np.linalg.lstsq(Xr, yv, rcond=None)[0]; er = yv - fitted
    keys = list(cl); ts = []
    for _ in range(B):
        w = np.empty(len(yv)); v = rng.choice(WEBB, len(keys))
        for k, s in zip(keys, v): w[cl[k]] = s
        ts.append(fit(fitted + er * w)[1])
    return b0, float(np.mean(np.abs(ts) >= abs(t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--clustered", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--max-month", default="2023-12")
    ap.add_argument("--no-bootstrap", action="store_true")
    a = ap.parse_args()
    P = pd.read_csv(a.panel).dropna(subset=["Spillover_Reception"])
    P["rec_month"] = (pd.PeriodIndex(P.Period, freq="M") + 1).astype(str)
    P = P[P.rec_month <= a.max_month]
    cl = pd.read_csv(a.clustered)
    cm = P.groupby("Country")[list(PRIMARY) + OTHER + ["Spillover_Reception"]].mean()
    clm = cl[cl.Month.isin(P.rec_month.unique())].groupby("Country")[["comov", "contag"]].mean()
    cm = cm.join(clm)
    cm["Region"] = P.groupby("Country").Region.first()
    cm["Europe"] = (cm.Region == "Europe").astype(float)
    n = len(cm)
    print(f"=== {a.label}: {n} markets, {len(P)} country-months, reception months "
          f"{P.rec_month.min()}..{P.rec_month.max()}")
    print(f"Europe-dummy R2: total {cm.Europe.corr(cm.Spillover_Reception)**2:.2f}, "
          f"contagion {cm.Europe.corr(cm.contag)**2:.2f};  wbar R2 {cm.Market_Integration.corr(cm.Spillover_Reception)**2:.2f}; "
          f"SD of reception across markets {cm.Spillover_Reception.std():.2f}")
    rows = []
    for x in list(PRIMARY) + OTHER:
        r = cm[x].corr(cm.Spillover_Reception); lo, hi = ci(r, n)
        rc = cm[x].corr(cm.contag)
        rows.append(dict(measure=x, r=r, p=pval(r, n), lo=lo, hi=hi,
                         r_w=partial(cm, "Spillover_Reception", x, ["Market_Integration"]) if x != "Market_Integration" else np.nan,
                         r_rho=partial(cm, "Spillover_Reception", x, ["mean_abs_corr"]) if x != "mean_abs_corr" else np.nan,
                         r_eur=partial(cm, "Spillover_Reception", x, ["Europe"]),
                         contag=rc, p_contag=pval(rc, n),
                         contag_eur=partial(cm, "contag", x, ["Europe"])))
    T = pd.DataFrame(rows).set_index("measure")
    # Holm over primary, one-tailed in the registered direction
    p1 = [T.loc[m, "p"] / 2 if np.sign(T.loc[m, "r"]) == s else 1 - T.loc[m, "p"] / 2 for m, s in PRIMARY.items()]
    T.loc[list(PRIMARY), "p_holm_1t"] = multipletests(p1, method="holm")[1]
    pd.set_option("display.width", 220)
    print(T.round(3).to_string())
    if not a.no_bootstrap:
        print("\nMundlak between coefficient, wild cluster bootstrap p (no control | + wbar):")
        for x in list(PRIMARY) + ["Network_Coreness", "Market_Integration"]:
            b, p = mundlak_wild(P, x, "Spillover_Reception")
            if x != "Market_Integration":
                b2, p2 = mundlak_wild(P, x, "Spillover_Reception", ("Market_Integration",))
            else:
                b2, p2 = np.nan, np.nan
            print(f"  {x:20s} bB {b:+7.3f} p {p:.3f} | +wbar bB {b2:+7.3f} p {p2:.3f}")
    out = a.panel.replace(".csv", "") + f"_A2results_{a.label}.csv"
    T.to_csv(out)
    print(f"[saved {out}]")


if __name__ == "__main__":
    main()
