"""
32_dyadic_clustered.py -- Dyadic cross-region contagion panel.

Why this exists
---------------
The country-level design identifies off 21 cross-sectional units, and the
between-country variation in every reception measure is largely regional
membership (a Europe indicator explains 52% of generalized reception and 86%
of clustered contagion). No country-level specification can escape that.

The clustered decomposition of 31_clustered_dv.py yields the full VD matrix
with shocks orthogonalised ACROSS clusters. Its cross-cluster elements
theta_{i<-j} are therefore directional transmissions that admit a causal
reading, unlike the within-cluster elements. Keeping them rather than
summing them gives ~320 ordered cross-region pairs per month instead of 21
country means.

With sender x month fixed effects, everything about the transmitting market
and the global environment in that month is absorbed, so receiver topology
is identified off the SAME shock being absorbed differently by differently
wired receivers. Adding receiver-region x sender x month effects forces the
comparison to be within receiver region -- European receivers against each
other, facing the same sender in the same month -- which is the only design
here in which the outcome's variation is not regional membership.

Inference: cluster-robust by receiver. The dyadic design sharpens
identification and precision; it does NOT escape the small-n ceiling,
because receiver topology is a receiver-level property and there are still
only 21 receiver clusters.

Run:
    python Code/32_dyadic_clustered.py
"""
from __future__ import annotations
import argparse, importlib.util, itertools, os
import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "cdv", os.path.join(os.path.dirname(__file__), "31_clustered_dv.py"))
cdv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cdv)


def build_dyadic(indices, window, horizon):
    df = pd.read_csv(indices, parse_dates=["Date"]).set_index("Date").sort_index()
    countries = [c for c in df.columns if c in cdv.REGION]
    df = df[countries]; X = df.to_numpy(float); N = len(countries)

    groups = {}
    for i, c in enumerate(countries):
        groups.setdefault(cdv.REGION[c], []).append(i)
    names = sorted(groups); blocks = [np.array(groups[k]) for k in names]
    same = np.zeros((N, N), bool)
    for b in blocks: same[np.ix_(b, b)] = True
    cross = (~same) & (~np.eye(N, dtype=bool))
    orders = list(itertools.permutations(range(len(blocks))))
    ri, rj = np.where(cross)
    print(f"{N} markets | {cross.sum()} ordered cross-region pairs | "
          f"{len(orders)} orderings")

    dates, mat = [], []
    for t in range(window, len(X)):
        W = X[t - window:t]
        if not np.isfinite(W).all(): continue
        try:
            Phi, Sigma = cdv.fit_var1(W)
            acc = np.zeros((N, N))
            for o in orders:
                acc += cdv.clustered_vd(Phi, Sigma, [blocks[k] for k in o], horizon)
            th = acc / len(orders)
        except np.linalg.LinAlgError:
            continue
        dates.append(df.index[t]); mat.append(100 * th[ri, rj])

    d = pd.DataFrame(mat, index=pd.Index(dates, name="Date"))
    d.columns = pd.MultiIndex.from_arrays(
        [[countries[i] for i in ri], [countries[j] for j in rj]],
        names=["receiver", "sender"])
    long = (d.stack([0, 1], future_stack=True).rename("theta").reset_index())
    long["Month"] = long.Date.dt.to_period("M").astype(str)
    out = long.groupby(["receiver", "sender", "Month"]).theta.mean().reset_index()
    out["recv_region"] = out.receiver.map(cdv.REGION)
    out["send_region"] = out.sender.map(cdv.REGION)
    return out


def absorb(y, Xm, gid):
    """Within-transform y and X by group id (absorbs that fixed effect)."""
    g = pd.Series(gid)
    def dm(v):
        s = pd.Series(v)
        return (s - s.groupby(g).transform("mean")).to_numpy()
    return dm(y), np.column_stack([dm(Xm[:, k]) for k in range(Xm.shape[1])])


def ols_cluster(y, Xm, cluster, n_absorbed):
    """OLS with cluster-robust SE. Xm already demeaned (no intercept)."""
    XtX = Xm.T @ Xm
    XtXi = np.linalg.pinv(XtX)
    b = XtXi @ (Xm.T @ y)
    e = y - Xm @ b
    meat = np.zeros_like(XtX)
    for _, idx in pd.DataFrame({"c": cluster}).groupby("c").groups.items():
        idx = np.asarray(idx)
        s = Xm[idx].T @ e[idx]
        meat += np.outer(s, s)
    G = len(set(cluster)); n = len(y); k = Xm.shape[1]
    c = (G / (G - 1)) * ((n - 1) / max(n - k - n_absorbed, 1))
    V = c * (XtXi @ meat @ XtXi)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return b, se, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indices", default="Data/country_daily_indices.csv")
    ap.add_argument("--topo", default="Data/master_thesis_panel_matchedN_macro.csv")
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--out", default="Data/dyadic_clustered.csv")
    args = ap.parse_args()

    dy = build_dyadic(args.indices, args.window, args.horizon)
    dy.to_csv(args.out, index=False)
    print(f"[OK] wrote {args.out}  ({len(dy)} dyad-months)")

    topo = pd.read_csv(args.topo)
    MEAS = ["Coreness_Z", "Degree_Gini_Z", "gateway_centrality", "Kappa_Z",
            "Market_Integration", "mean_abs_corr"]
    for c in MEAS: topo[c] = pd.to_numeric(topo[c], errors="coerce")
    topo["M"] = pd.PeriodIndex(topo.Month, freq="M")
    dy["M"] = pd.PeriodIndex(dy.Month, freq="M")
    dy["M_lag"] = dy.M - 1                      # topology at t -> theta at t+1
    m = dy.merge(topo[["Country", "M"] + MEAS], left_on=["receiver", "M_lag"],
                 right_on=["Country", "M"], how="inner").dropna(subset=MEAS)
    print(f"merged: {len(m)} dyad-months | {m.receiver.nunique()} receivers | "
          f"{m.sender.nunique()} senders | {m.Month.nunique()} months")

    y = m.theta.to_numpy(float)
    sm = (m.sender + "|" + m.Month).to_numpy()
    rsm = (m.recv_region + "|" + m.sender + "|" + m.Month).to_numpy()

    for label, gid in [("sender x month FE", sm),
                       ("receiver-region x sender x month FE", rsm)]:
        print(f"\n=== {label} ===")
        print(f"{'measure':<22}{'beta':>10}{'SE':>10}{'t':>8}{'p':>8}")
        nabs = len(set(gid))
        for c in MEAS:
            X = m[[c]].to_numpy(float)
            X = (X - X.mean(0)) / X.std(0)      # standardise for comparability
            yd, Xd = absorb(y, X, gid)
            b, se, G = ols_cluster(yd, Xd, m.receiver.to_numpy(), nabs)
            t = b[0] / se[0] if se[0] > 0 else np.nan
            # normal approx on G-1 df is generous at G=21; report t and flag
            from math import erf, sqrt
            p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
            s = "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""
            print(f"{c:<22}{b[0]:>+10.4f}{se[0]:>10.4f}{t:>8.2f}{p:>8.3f} {s}")
        print(f"  (receiver clusters G = {G}; absorbed groups = {nabs})")


if __name__ == "__main__":
    main()
