"""
41_firm_fomc.py -- Standalone firm-level test (PRESPEC_FIRM_FOMC_2026-11-04.md).

R_kce = a_ce + b1 S_e w_k + b2 S_e N_k + b3 S_e s_k + g1 w_k + g2 N_k + g3 s_k + e
country x event FE, SE clustered by event. HF1: b2 < 0 (one-sided), and b2
below the 5th percentile of the network-rewiring (P1) and timing (P2)
placebo distributions.

Inputs: Results/networks_t24_A2_N20.pkl (40_dump_networks.py),
        Data/thesis24_panel/<Country>_prices.csv,
        Data/shocks/harmonized_instruments.xlsx (Adams v04.10)
Run:    python Code/41_firm_fomc.py [--draws 200]
"""
from __future__ import annotations
import argparse, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Data" / "thesis24_panel"
RNG = np.random.default_rng(20261104)


# ------------------------------------------------------------------ inputs
def load_shocks(col):
    d = pd.read_excel(ROOT / "Data" / "shocks" / "harmonized_instruments.xlsx", "Daily_Instruments")
    d["day"] = pd.to_datetime(d["day"])
    s = d.set_index("day")[col]
    s = s[(s.index >= "2011-01-01") & (s.index <= "2023-12-31")].dropna()
    s = s[s != 0]
    return s / s.std()


def load_logprices(country):
    px = pd.read_csv(DATA / f"{country}_prices.csv", parse_dates=["Date"], index_col="Date")
    px = px.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    px = px[px.notna().mean(axis=1) >= 0.5]            # same holiday rule as 03
    return np.log(px.where(px > 0))


def response(lp, d):
    """100 x log(P first close > d / P last close < d), own calendar."""
    before = lp.index[lp.index < d]; after = lp.index[lp.index > d]
    if len(before) == 0 or len(after) == 0:
        return None
    return 100 * (lp.loc[after[0]] - lp.loc[before[-1]])


def stock_vars(net, pc=None, weighted=True):
    Aw = np.abs(np.asarray(net["pc"] if pc is None else pc, float)).copy()
    np.fill_diagonal(Aw, 0.0)
    A = Aw if weighted else (Aw > 0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        N = (A @ net["wk"]) / A.sum(axis=1)
    return N, Aw.sum(axis=1)                         # strength = sum |rho|


def rewire(pc, rng, nswap_factor=10):
    """Degree-preserving double-edge swaps; |rho| weights travel with edges."""
    A = np.abs(np.asarray(pc, float)).copy(); np.fill_diagonal(A, 0)
    iu = np.argwhere(np.triu(A) > 0)
    E = [tuple(e) for e in iu]; W = [A[i, j] for i, j in E]
    if len(E) < 2:
        return A
    adj = {tuple(sorted(e)) for e in E}
    for _ in range(nswap_factor * len(E)):
        a, b = rng.choice(len(E), 2, replace=False)
        (u, v), (x, y) = E[a], E[b]
        if rng.random() < 0.5:
            x, y = y, x
        if len({u, v, x, y}) < 4:
            continue
        n1, n2 = tuple(sorted((u, x))), tuple(sorted((v, y)))
        if n1 in adj or n2 in adj:
            continue
        adj -= {tuple(sorted((u, v))), tuple(sorted((x, y)))}; adj |= {n1, n2}
        E[a], E[b] = (u, x), (v, y)
    R = np.zeros_like(A)
    for (i, j), w in zip(E, W):
        R[i, j] = R[j, i] = w
    return R


# ------------------------------------------------------------------ data set
def build(nets, lps, shocks, pcs=None, weighted=True):
    rows = []
    for d, S in shocks.items():
        key_m = (pd.Timestamp(d).to_period("M") - 1).strftime("%Y-%m")
        for c, lp in lps.items():
            net = nets.get((c, key_m))
            if net is None:
                continue
            R = response(lp, pd.Timestamp(d))
            if R is None:
                continue
            pc = None if pcs is None else pcs[(c, key_m)]
            N, s = stock_vars(net, pc, weighted)
            for k, stck in enumerate(net["stocks"]):
                rows.append((c, str(pd.Timestamp(d).date()), stck, net["sector"][k],
                             R.get(stck, np.nan), S, net["wk"][k], N[k], s[k]))
    df = pd.DataFrame(rows, columns=["country", "event", "stock", "sector", "R", "S", "w", "N", "s"])
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=["R", "w", "N", "s"])


def estimate(df, fe=("country", "event"), cluster="event", twoway=None):
    d = df.copy()
    for v in ["w", "N", "s"]:
        d[v] = (d[v] - d[v].mean()) / d[v].std()
        d["S_" + v] = d.S * d[v]
    X = ["S_w", "S_N", "S_s", "w", "N", "s"]
    g = d[list(fe)].astype(str).agg("|".join, axis=1)
    Z = d[X + ["R"]].groupby(g).transform(lambda v: v - v.mean())
    Xm, y = Z[X].to_numpy(), Z["R"].to_numpy()
    XtXi = np.linalg.pinv(Xm.T @ Xm); b = XtXi @ Xm.T @ y; e = y - Xm @ b

    def V(cl):
        meat = np.zeros((len(X), len(X)))
        for idx in pd.Series(range(len(y))).groupby(cl.values).indices.values():
            sc = Xm[idx].T @ e[idx]; meat += np.outer(sc, sc)
        G = cl.nunique(); return G / (G - 1) * XtXi @ meat @ XtXi
    Vc = V(d[cluster].reset_index(drop=True))
    if twoway:
        Vc = Vc + V(d[twoway].reset_index(drop=True)) - V((d[cluster] + "|" + d[twoway]).reset_index(drop=True))
    se = np.sqrt(np.clip(np.diag(Vc), 0, None))
    G = d[cluster].nunique()
    t = b / se; p1 = stats.t.cdf(t, G - 1)              # one-sided p for b < 0
    return pd.DataFrame({"b": b, "se": se, "t": t, "p_two": 2 * stats.t.sf(np.abs(t), G - 1),
                         "p_one_neg": p1}, index=X), len(y), G


def wild_event(df, B=499):
    d = df.copy()
    for v in ["w", "N", "s"]:
        d[v] = (d[v] - d[v].mean()) / d[v].std(); d["S_" + v] = d.S * d[v]
    X = ["S_w", "S_N", "S_s", "w", "N", "s"]
    g = d.country + "|" + d.event
    Z = d[X + ["R"]].groupby(g).transform(lambda v: v - v.mean())
    Xm, y = Z[X].to_numpy(), Z["R"].to_numpy()
    cl = pd.Series(range(len(y))).groupby(d.event.values).indices; keys = list(cl)

    def tstat(yy):
        XtXi = np.linalg.pinv(Xm.T @ Xm); b = XtXi @ Xm.T @ yy; e = yy - Xm @ b
        meat = sum(np.outer(Xm[i].T @ e[i], Xm[i].T @ e[i]) for i in cl.values())
        V = len(cl) / (len(cl) - 1) * XtXi @ meat @ XtXi
        return b[1] / np.sqrt(V[1, 1])
    t0 = tstat(y)
    Xr = np.delete(Xm, 1, axis=1); fit = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]; er = y - fit
    ts = []
    for _ in range(B):
        w = np.empty(len(y)); v = RNG.choice([-1.0, 1.0], len(keys))
        for k, s in zip(keys, v): w[cl[k]] = s
        ts.append(tstat(fit + er * w))
    return float(np.mean(np.array(ts) <= t0))         # one-sided, b2 < 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "Results" / "firm_fomc"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    nets = pickle.load(open(ROOT / "Results" / "networks_t24_A2_N20.pkl", "rb"))
    countries = sorted({c for c, _ in nets})
    lps = {c: load_logprices(c) for c in countries}
    S = load_shocks("mps_USMPD_me")
    lines = []
    def say(s=""):
        print(s); lines.append(s)

    df = build(nets, lps, S)
    df.to_csv(out / "firm_fomc_data.csv", index=False)
    say(f"PRIMARY: {df.event.nunique()} events x {df.country.nunique()} markets, {len(df)} stock-events")
    say(f"corr(w, N) = {df.w.corr(df.N):+.3f}; corr(N, s) = {df.N.corr(df.s):+.3f}")
    T, n, G = estimate(df)
    say(T.round(4).to_string())
    b2, p2 = T.loc["S_N", "b"], T.loc["S_N", "p_one_neg"]

    # ---- placebos
    say(f"\nP1 network rewiring ({a.draws} draws) ...")
    keys = {(c, (pd.Timestamp(d).to_period('M') - 1).strftime('%Y-%m')) for d in S.index for c in countries}
    keys = [k for k in keys if k in nets]
    p1 = []
    for i in range(a.draws):
        pcs = {k: rewire(nets[k]["pc"], RNG) for k in keys}
        p1.append(estimate(build(nets, lps, S, pcs=pcs))[0].loc["S_N", "b"])
    p1 = np.array(p1)
    say(f"  observed b2 {b2:+.4f}; placebo mean {p1.mean():+.4f}, 5th pct {np.percentile(p1, 5):+.4f}; "
        f"share of placebo <= observed {np.mean(p1 <= b2):.3f}")

    say(f"\nP2 random non-event days ({a.draws} draws) ...")
    us = lps["Canada"].index    # a western calendar for candidate days
    ev = pd.DatetimeIndex(S.index)
    cand = [d for d in us[(us >= "2011-02-01") & (us <= "2023-12-20")]
            if np.min(np.abs((ev - d).days)) > 3]
    p2d = []
    for i in range(a.draws):
        days = RNG.choice(cand, len(S), replace=False)
        Sp = pd.Series(RNG.permutation(S.values), index=pd.DatetimeIndex(days))
        p2d.append(estimate(build(nets, lps, Sp))[0].loc["S_N", "b"])
    p2d = np.array(p2d)
    say(f"  observed b2 {b2:+.4f}; placebo mean {p2d.mean():+.4f}, 5th pct {np.percentile(p2d, 5):+.4f}; "
        f"share of placebo <= observed {np.mean(p2d <= b2):.3f}")

    ok = (b2 < 0) and (p2 < 0.05) and (b2 < np.percentile(p1, 5)) and (b2 < np.percentile(p2d, 5))
    say(f"\nHF1 DECISION: {'SUPPORTED' if ok else 'NOT SUPPORTED'} "
        f"(b2 = {b2:+.4f}, one-sided p = {p2:.4f}, P1 share {np.mean(p1 <= b2):.3f}, P2 share {np.mean(p2d <= b2):.3f})")

    # ---- robustness
    say("\nROBUSTNESS (row S_N: b, se, one-sided p)")
    def row(lbl, T):
        r = T.loc["S_N"]; say(f"  {lbl:42s} b2 {r.b:+.4f} se {r.se:.4f} p1 {r.p_one_neg:.4f} | b1(S_w) {T.loc['S_w','b']:+.4f} (p {T.loc['S_w','p_two']:.3f})")
    row("primary", T)
    row("two-way cluster event + country", estimate(df, twoway="country")[0])
    say(f"  {'wild cluster bootstrap over events':42s} one-sided p {wild_event(df):.4f}")
    Sjk = load_shocks("mps_jk20_mp")
    row("Jarocinski-Karadi pure monetary shock", estimate(build(nets, lps, Sjk))[0])
    row("excluding March 2020", estimate(df[~df.event.str.startswith("2020-03")])[0])
    row("unweighted neighbour exposure", estimate(build(nets, lps, S, weighted=False))[0])
    row("sector x event FE", estimate(df, fe=("sector", "event"))[0])
    (out / "firm_fomc_results.txt").write_text("\n".join(lines))
    np.save(out / "placebo_P1.npy", p1); np.save(out / "placebo_P2.npy", p2d)


if __name__ == "__main__":
    main()
