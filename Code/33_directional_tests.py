"""
33_directional_tests.py -- the registered DIRECTIONAL predictions.

METHODOLOGY sec 3.6.3 states that the sign and frequency decompositions are not
robustness checks: "a hypothesis that survives on total reception but fails its
decomposition is treated as unsupported, because the decomposition is where the
proposed mechanism makes a prediction that a generic association does not."

Registered predictions:
    H1 cohesion      -> loads more on the LONG-horizon band than the SHORT
                        (Barunik & Krehlik 2018; long band = persistent/systemic)
    H2 concentration -> loads more on BAD than on GOOD reception
                        (Barunik, Kocenda & Vacha 2016; targeted-attack
                         fragility is a downside mechanism)

Because both members of each pair are correlations with the SAME predictor,
the difference is tested with the Hotelling-Williams test for two dependent
correlations sharing one variable, on n-3 df.

Input decompositions come from 02b_spillover_decompositions.R. Three markets
are stored under R-mangled names (Hong.Kong, New.Zealand, South.Korea); these
are normalised back before use. short + long reconciles to total within 0.002.

Run:  python Code/33_directional_tests.py
"""
from __future__ import annotations
import argparse, math, os
import numpy as np
import pandas as pd


def _bcf(a, b, x):
    TINY = 1e-30; qab = a + b; qap = a + 1.0; qam = a - 1.0
    c = 1.0; dd = 1 - qab * x / qap
    if abs(dd) < TINY: dd = TINY
    dd = 1 / dd; h = dd
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        dd = 1 + aa * dd; c = 1 + aa / c
        if abs(dd) < TINY: dd = TINY
        if abs(c) < TINY: c = TINY
        dd = 1 / dd; h *= dd * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        dd = 1 + aa * dd; c = 1 + aa / c
        if abs(dd) < TINY: dd = TINY
        if abs(c) < TINY: c = TINY
        dd = 1 / dd; de = dd * c; h *= de
        if abs(de - 1) < 3e-9: break
    return h


def betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lb = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
          + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2.0):
        return math.exp(lb) * _bcf(a, b, x) / a
    return 1 - math.exp(lb) * _bcf(b, a, 1 - x) / b


def p_from_t(t, df):
    if df <= 0 or not np.isfinite(t): return float("nan")
    return betai(df / 2.0, 0.5, df / (df + t * t))


def p_from_r(r, n, k=0):
    df = n - 2 - k
    if df <= 0 or abs(r) >= 1: return float("nan")
    return p_from_t(r * math.sqrt(df / (1 - r * r)), df)


def williams(r12, r13, r23, n):
    """
    Hotelling-Williams test that r12 == r13 when both share variable 1.
    Returns (t, p, df). Positive t means r12 > r13.
    """
    if n < 5: return float("nan"), float("nan"), 0
    detR = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2.0
    denom = (2 * ((n - 1) / (n - 3)) * detR
             + (rbar**2) * (1 - r23)**3)
    if denom <= 0: return float("nan"), float("nan"), n - 3
    t = (r12 - r13) * math.sqrt(((n - 1) * (1 + r23)) / denom)
    return t, p_from_t(t, n - 3), n - 3


def stars(p):
    if not np.isfinite(p): return ""
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decomp", default="Data/spillover_decompositions.csv")
    ap.add_argument("--topo", default="Data/master_thesis_panel_matchedN_macro.csv")
    ap.add_argument("--out", default="Results/null_matchedN/directional_tests.txt")
    args = ap.parse_args()

    d = pd.read_csv(args.decomp)
    d["Country"] = d.Country.str.replace(".", " ", regex=False)
    d["Month"] = pd.to_datetime(d.Date).dt.to_period("M").astype(str)
    COMP = ["Spillover_Total", "Spillover_Bad", "Spillover_Good",
            "Spillover_Short", "Spillover_Long"]
    d = d.groupby(["Country", "Month"])[COMP].mean(numeric_only=True).reset_index()
    d = d.dropna(subset=COMP)

    topo = pd.read_csv(args.topo)
    MEAS = ["Coreness_Z", "Degree_Gini_Z", "gateway_centrality", "Kappa_Z",
            "eca_capres", "mean_abs_corr", "Market_Integration"]
    for c in MEAS: topo[c] = pd.to_numeric(topo[c], errors="coerce")
    topo["M"] = pd.PeriodIndex(topo.Month, freq="M")
    d["M"] = pd.PeriodIndex(d.Month, freq="M")
    d["M_lag"] = d.M - 1                       # topology t -> reception t+1
    m = topo.merge(d[["Country", "M_lag"] + COMP],
                   left_on=["Country", "M"], right_on=["Country", "M_lag"])

    lines = []
    def w(s=""): lines.append(s); print(s)

    w("=" * 74)
    w("REGISTERED DIRECTIONAL PREDICTIONS -- matched-N panel")
    w("=" * 74)
    w(f"merged: {len(m)} country-months, {m.Country.nunique()} markets, "
      f"{m.Month.min()} to {m.Month.max()}")

    cm = m.groupby("Country")[MEAS + COMP].mean()
    cm["Region"] = m.groupby("Country").Region.first()
    n = len(cm)
    w(f"\nComponent means (share of forecast-error variance):")
    for c in COMP:
        w(f"   {c:<20} {cm[c].mean():6.2f}   cross-country SD {cm[c].std():5.2f}")

    for label, hi, lo, who, pred in [
        ("H1 -- COHESION: long-horizon > short-horizon",
         "Spillover_Long", "Spillover_Short", "Coreness_Z",
         "coreness should load MORE on the persistent (long) band"),
        ("H2 -- CONCENTRATION: bad > good",
         "Spillover_Bad", "Spillover_Good", "Degree_Gini_Z",
         "degree concentration should load MORE on downside (bad) reception"),
    ]:
        w("\n" + "-" * 74)
        w(label)
        w(f"  prediction: {pred}")
        w("-" * 74)
        r23 = cm[hi].corr(cm[lo])
        w(f"  corr({hi}, {lo}) = {r23:+.3f}")
        w(f"\n  {'measure':<22}{hi.split('_')[1]:>10}{lo.split('_')[1]:>10}"
          f"{'diff':>9}{'t':>8}{'p':>8}")
        for c in MEAS:
            r12 = cm[c].corr(cm[hi]); r13 = cm[c].corr(cm[lo])
            t, p, df = williams(r12, r13, r23, n)
            flag = " <<" if c == who else ""
            w(f"  {c:<22}{r12:>+10.3f}{r13:>+10.3f}{r12 - r13:>+9.3f}"
              f"{t:>8.2f}{p:>8.3f} {stars(p):<3}{flag}")
        r12 = cm[who].corr(cm[hi]); r13 = cm[who].corr(cm[lo])
        t, p, df = williams(r12, r13, r23, n)
        ok = (r12 > r13) and np.isfinite(p) and p < 0.10
        w(f"\n  VERDICT for {who}: difference {r12 - r13:+.3f}, "
          f"t({df}) = {t:.2f}, p = {p:.3f}")
        w(f"  -> directional prediction {'SUPPORTED' if ok else 'NOT supported'}"
          f"{'' if ok else ' (difference is not distinguishable from zero)'}")

    w("\n" + "=" * 74)
    w("Each component separately, all measures (between-country, N=%d)" % n)
    w("=" * 74)
    w(f"  {'measure':<22}" + "".join(f"{c.split('_')[1]:>11}" for c in COMP))
    for c in MEAS:
        row = f"  {c:<22}"
        for comp in COMP:
            r = cm[c].corr(cm[comp])
            row += f"{r:+.3f}{stars(p_from_r(r, n)):<3}".rjust(11)
        w(row)

    # ---------------------------------------------------- regime dependence
    w("\n" + "=" * 74)
    w("H1/H2 -- REGIME DEPENDENCE: does architecture matter more in crises?")
    w("=" * 74)
    w("Registered: the topology effects should strengthen in the upper tail of")
    w("the spillover distribution (Acemoglu et al. small-shock/large-shock")
    w("asymmetry for H1; targeted-attack fragility for H2). Months are split on")
    w("the cross-sectional mean of total reception; the between-country")
    w("correlation is then re-estimated within each regime.")
    gm = m.groupby("Month").Spillover_Total.mean()
    hi_m = set(gm[gm >= gm.quantile(0.75)].index)
    lo_m = set(gm[gm <= gm.quantile(0.25)].index)
    w(f"\n  calm months n={len(lo_m)} (mean reception {gm[gm.index.isin(lo_m)].mean():.1f}), "
      f"crisis months n={len(hi_m)} (mean {gm[gm.index.isin(hi_m)].mean():.1f})")
    w(f"\n  {'measure':<22}{'calm':>10}{'crisis':>10}{'diff':>9}")
    for c in MEAS:
        lo_cm = m[m.Month.isin(lo_m)].groupby("Country")[[c, "Spillover_Total"]].mean()
        hi_cm = m[m.Month.isin(hi_m)].groupby("Country")[[c, "Spillover_Total"]].mean()
        rl = lo_cm[c].corr(lo_cm.Spillover_Total)
        rh = hi_cm[c].corr(hi_cm.Spillover_Total)
        w(f"  {c:<22}{rl:>+10.3f}{rh:>+10.3f}{rh - rl:>+9.3f}")
    w("\n  Note: the two columns are estimated on the same 21 countries in")
    w("  different months, so they are not independent; the difference column is")
    w("  descriptive and no test is attached to it.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
