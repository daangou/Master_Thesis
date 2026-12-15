"""
31_clustered_dv.py -- Clustered-identification spillover reception.

Implements the clustered connectedness framework of Buchwalter, Diebold &
Yilmaz (2026, J. Econometrics), which nests the two identifications the
literature actually uses as its extreme cases:

    C = 1  -> all markets in one cluster, shocks left correlated
              = the generalized (Pesaran-Shin) decomposition used as the
                baseline DV in this thesis
    C = N  -> every market its own cluster, shocks fully orthogonal
              = the Cholesky decomposition
    1<C<N  -> shocks orthogonal ACROSS clusters, correlated WITHIN

With regional clusters the row of the VD matrix splits three ways:

    own        theta_ii            variance from the market's own shocks
    comovement sum_{j!=i, same c}  correlated shocks -> NOT attributable
    contagion  sum_{j, other c}    orthogonal across clusters -> causal

"contagion" is cross-border transmission net of the intra-regional
co-movement that dominates the C=1 measure. It is the outcome the
hypotheses of this thesis are actually about.

Q_C^{-1} is built by sequential linear projection across clusters
(Appendix A of the paper -- block Gram-Schmidt): each cluster's residuals
are projected on all preceding clusters' residuals and the remainder kept.
Cluster ORDER therefore matters across clusters but not within, so we
average the VD over all C! orderings, as the paper does.

Validation: run with --clusters none to force C=1 and check the resulting
FROM reproduces Data/dependent_variable_spillovers.csv.

Run:
    python Code/31_clustered_dv.py --validate
    python Code/31_clustered_dv.py
"""
from __future__ import annotations
import argparse, itertools, os
import numpy as np
import pandas as pd

REGION = {
    "Brazil": "Americas", "Canada": "Americas", "Mexico": "Americas", "USA": "Americas",
    "Belgium": "Europe", "Finland": "Europe", "France": "Europe", "Germany": "Europe",
    "Ireland": "Europe", "Israel": "Europe", "Italy": "Europe", "Netherlands": "Europe",
    "Spain": "Europe", "Sweden": "Europe", "Switzerland": "Europe", "UK": "Europe",
    "Australia": "AsiaPacific", "Hong Kong": "AsiaPacific", "India": "AsiaPacific",
    "Japan": "AsiaPacific", "New Zealand": "AsiaPacific", "Singapore": "AsiaPacific",
    "South Korea": "AsiaPacific",
}

# ----------------------------------------------------------------- VAR + VD
def fit_var1(X):
    """OLS VAR(1) with intercept. X is (T, N). Returns (Phi, Sigma)."""
    Y, L = X[1:], X[:-1]
    Z = np.column_stack([np.ones(len(L)), L])
    B, *_ = np.linalg.lstsq(Z, Y, rcond=None)      # (N+1, N)
    E = Y - Z @ B
    Phi = B[1:].T                                   # (N, N), x_t = Phi x_{t-1}
    Sigma = (E.T @ E) / (len(E) - Z.shape[1])
    return Phi, Sigma

def ma_coefs(Phi, H):
    """A_0..A_{H-1} for a VAR(1): A_h = Phi^h."""
    N = Phi.shape[0]
    A = [np.eye(N)]
    for _ in range(1, H):
        A.append(Phi @ A[-1])
    return np.stack(A)                              # (H, N, N)

def q_inverse(Sigma, blocks):
    """
    Block Gram-Schmidt across clusters (paper Appendix A).
    `blocks` is a list of index arrays, in the cluster ORDER to impose.
    Returns M = Q_C^{-1} such that eps = M u has block-diagonal covariance.
    """
    N = Sigma.shape[0]
    M = np.zeros((N, N))
    prev = []
    for blk in blocks:
        M[np.ix_(blk, blk)] = np.eye(len(blk))
        if prev:
            pi = np.concatenate(prev)
            # regress this block's residuals on all preceding blocks
            B = Sigma[np.ix_(blk, pi)] @ np.linalg.pinv(Sigma[np.ix_(pi, pi)])
            M[np.ix_(blk, pi)] = -B
        prev.append(blk)
    return M

def clustered_vd(Phi, Sigma, blocks, H):
    """
    Clustered variance decomposition, paper Eq. (9), normalised by rows.
    blocks: list of index arrays in the imposed cluster order.
    Returns theta (N, N) with rows summing to 1.
    """
    N = Sigma.shape[0]
    A = ma_coefs(Phi, H)
    M = q_inverse(Sigma, blocks)                    # Q^{-1}
    Q = np.linalg.inv(M)
    Om = M @ Sigma @ M.T                            # block diagonal
    om_jj = np.clip(np.diag(Om), 1e-300, None)

    # numerator_ij = om_jj^{-1} * sum_h (e_i' A_h Q Om e_j)^2
    QOm = Q @ Om
    Bh = A @ QOm                                    # (H, N, N)
    num = (Bh ** 2).sum(axis=0) / om_jj[None, :]

    # denominator_i = sum_h (A_h Sigma A_h')_ii
    den = np.einsum('hij,jk,hik->hi', A, Sigma, A).sum(axis=0)
    theta = num / np.clip(den, 1e-300, None)[:, None]
    return theta / np.clip(theta.sum(axis=1, keepdims=True), 1e-300, None)

# ----------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indices", default="Data/country_daily_indices.csv")
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--out", default="Data/dependent_variable_clustered.csv")
    ap.add_argument("--validate", action="store_true",
                    help="also compute C=1 and compare against the existing FROM")
    ap.add_argument("--max-windows", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.indices, parse_dates=["Date"]).set_index("Date").sort_index()
    countries = [c for c in df.columns if c in REGION]
    missing = [c for c in df.columns if c not in REGION]
    if missing:
        print(f"[warn] no region for {missing} -- dropped")
    df = df[countries]
    X = df.to_numpy(float)
    N = len(countries)

    groups = {}
    for i, c in enumerate(countries):
        groups.setdefault(REGION[c], []).append(i)
    names = sorted(groups)
    blocks = [np.array(groups[k]) for k in names]
    same = np.zeros((N, N), bool)
    for b in blocks:
        same[np.ix_(b, b)] = True
    orders = list(itertools.permutations(range(len(blocks))))
    print(f"{N} markets | clusters: " +
          ", ".join(f"{k}({len(groups[k])})" for k in names) +
          f" | {len(orders)} orderings | window {args.window}")

    idx = range(args.window, len(X))
    if args.max_windows: idx = list(idx)[:args.max_windows]
    rows = []
    for t in idx:
        W = X[t - args.window:t]
        if not np.isfinite(W).all(): continue
        try:
            Phi, Sigma = fit_var1(W)
            acc = np.zeros((N, N))
            for o in orders:
                acc += clustered_vd(Phi, Sigma, [blocks[k] for k in o], args.horizon)
            th = acc / len(orders)
        except np.linalg.LinAlgError:
            continue
        off = ~np.eye(N, dtype=bool)
        rec = dict(Date=df.index[t])
        for i, c in enumerate(countries):
            rec[f"{c}|own"]   = 100 * th[i, i]
            rec[f"{c}|comov"] = 100 * th[i][off[i] & same[i]].sum()
            rec[f"{c}|contag"]= 100 * th[i][off[i] & ~same[i]].sum()
        if args.validate:
            g = clustered_vd(Phi, Sigma, [np.arange(N)], args.horizon)
            for i, c in enumerate(countries):
                rec[f"{c}|gen"] = 100 * (g[i].sum() - g[i, i])
        rows.append(rec)

    daily = pd.DataFrame(rows).set_index("Date")
    long = []
    for c in countries:
        sub = pd.DataFrame({
            "Country": c,
            "own":     daily[f"{c}|own"],
            "comov":   daily[f"{c}|comov"],
            "contag":  daily[f"{c}|contag"],
        }, index=daily.index)
        if args.validate: sub["gen"] = daily[f"{c}|gen"]
        long.append(sub.reset_index())
    out = pd.concat(long)
    out["Month"] = out.Date.dt.to_period("M").astype(str)
    cols = ["own", "comov", "contag"] + (["gen"] if args.validate else [])
    monthly = out.groupby(["Country", "Month"])[cols].mean().reset_index()
    monthly["Region"] = monthly.Country.map(REGION)
    monthly["total"] = monthly.comov + monthly.contag
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    monthly.to_csv(args.out, index=False)
    print(f"[OK] wrote {args.out}  ({len(monthly)} country-months, "
          f"{monthly.Month.min()} to {monthly.Month.max()})")

    if args.validate:
        ref = pd.read_csv("Data/dependent_variable_spillovers.csv")
        ref["Month"] = pd.to_datetime(ref.Date).dt.to_period("M").astype(str)
        ref = ref.groupby(["Country", "Month"]).Spillover_Reception.mean().reset_index()
        m = monthly.merge(ref, on=["Country", "Month"])
        print(f"\nVALIDATION against existing FROM ({len(m)} matched country-months)")
        print(f"  corr(my C=1 FROM, existing FROM) = "
              f"{m.gen.corr(m.Spillover_Reception):.4f}")
        print(f"  mean abs diff                    = "
              f"{(m.gen - m.Spillover_Reception).abs().mean():.3f} points")
        print(f"  corr(my clustered total, existing) = "
              f"{m.total.corr(m.Spillover_Reception):.4f}")

if __name__ == "__main__":
    main()
