"""
02p_indices_spillovers.py -- Country indices and Diebold-Yilmaz FROM in Python.

Port of Code/02_build_indices_and_spillovers.R (index construction, VAR(1),
10-step generalised FEVD, rolling window max(250, 15K), monthly means), so
the dependent variable can be rebuilt on the pre-registered universe without
an R installation. Validated against the R output on the legacy panel with
--validate (see the docstring of validate()).

Index construction follows the R script exactly:
  * per market: drop tickers with >= 10% missing prices over the sample,
    drop tickers with non-positive prices, drop days on which fewer than 50%
    of tickers report (national holidays), log returns, equally weighted
    mean of available returns;
  * full outer join across markets; closed-market days imputed as 0;
  * drop markets with >= 25% zero returns; trim leading rows until no market
    has a zero return.

Outputs (in --data-dir):
  country_daily_indices.csv, dependent_variable_spillovers.csv

Run:
  python Code/02p_indices_spillovers.py --data-dir Data/thesis24_panel
  python Code/02p_indices_spillovers.py --validate      # legacy check
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MIN_REPORT = 0.50


def country_index(f: Path) -> pd.Series:
    px = pd.read_csv(f, parse_dates=["Date"]).set_index("Date").sort_index()
    px = px.apply(pd.to_numeric, errors="coerce")
    px = px.loc[:, px.isna().sum() < 0.1 * len(px)]
    bad = [c for c in px.columns if (px[c].dropna() <= 0).any()
           or not np.isfinite(px[c].dropna()).all()]
    px = px.drop(columns=bad)
    px = px[px.notna().mean(axis=1) >= MIN_REPORT]
    ret = np.log(px / px.shift(1)).iloc[1:]
    return ret.mean(axis=1, skipna=True)


def build_indices(data_dir: Path) -> pd.DataFrame:
    cols = {}
    for f in sorted(data_dir.glob("*_prices.csv")):
        cols[f.name.replace("_prices.csv", "")] = country_index(f)
    df = pd.DataFrame(cols).sort_index()
    imputed = df.isna().mean()
    print("closed-market days imputed as zero (share):")
    print(imputed.sort_values(ascending=False).round(4).to_string())
    df = df.fillna(0.0)
    zf = (df == 0).mean()
    keep = zf[zf < 0.25].index
    if len(keep) < df.shape[1]:
        print("dropping (>=25% zeros):", sorted(set(df.columns) - set(keep)))
    df = df[keep]
    first = np.where((df != 0).all(axis=1))[0][0]
    return df.iloc[first:]


def gfevd(Phi: np.ndarray, Sigma: np.ndarray, H: int = 10) -> np.ndarray:
    """Pesaran-Shin generalised FEVD of a VAR(1), rows normalised to 1."""
    N = Phi.shape[0]
    A = np.empty((H, N, N)); A[0] = np.eye(N)
    for h in range(1, H):
        A[h] = Phi @ A[h - 1]
    num = ((A @ Sigma) ** 2).sum(axis=0) / np.diag(Sigma)[None, :]
    den = np.einsum("hij,jk,hik->i", A, Sigma, A)
    th = num / den[:, None]
    return th / th.sum(axis=1, keepdims=True)


def fit_var1(X: np.ndarray):
    Y, L = X[1:], X[:-1]
    Z = np.column_stack([np.ones(len(L)), L])
    B, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    E = Y - Z @ B
    return B[1:].T, (E.T @ E) / len(E)


def rolling_from(idx: pd.DataFrame, H: int = 10, window: int | None = None,
                 store_theta: bool = False):
    X = idx.to_numpy(float); K = X.shape[1]
    window = window or max(250, 15 * K)
    rows, thetas = [], []
    for t in range(window, len(X) + 1):
        Phi, Sig = fit_var1(X[t - window:t])
        th = gfevd(Phi, Sig, H)
        rows.append(100 * (th.sum(1) - np.diag(th)))
        if store_theta:
            thetas.append(100 * th)
    dates = idx.index[window - 1:]
    daily = pd.DataFrame(rows, index=dates, columns=idx.columns)
    return (daily, thetas, window) if store_theta else (daily, window)


def monthly(daily: pd.DataFrame) -> pd.DataFrame:
    m = daily.copy(); m["Month"] = m.index.to_period("M")
    out = (m.groupby("Month").agg(["mean", "count"]))
    rec = []
    for c in daily.columns:
        sub = pd.DataFrame({"Country": c,
                            "Date": out.index.to_timestamp("M"),
                            "Spillover_Reception": out[(c, "mean")].values,
                            "Trading_Days_Processed": out[(c, "count")].values})
        rec.append(sub)
    return pd.concat(rec).sort_values(["Country", "Date"])


def validate():
    """Recompute the legacy DV from the legacy index file and compare with the
    R output (Data/dependent_variable_spillovers.csv)."""
    idx = pd.read_csv(ROOT / "Data" / "country_daily_indices.csv",
                      parse_dates=["Date"]).set_index("Date")
    daily, w = rolling_from(idx)
    py = monthly(daily)
    r = pd.read_csv(ROOT / "Data" / "dependent_variable_spillovers.csv",
                    parse_dates=["Date"])
    m = py.merge(r, on=["Country", "Date"], suffixes=("_py", "_R"))
    d = m.Spillover_Reception_py - m.Spillover_Reception_R
    print(f"window {w} | matched {len(m)} country-months | "
          f"corr {m.Spillover_Reception_py.corr(m.Spillover_Reception_R):.5f} | "
          f"mean abs diff {d.abs().mean():.4f} | max abs diff {d.abs().max():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "Data" / "thesis24_panel"))
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    if a.validate:
        validate(); return
    d = Path(a.data_dir)
    idx = build_indices(d)
    idx.reset_index().rename(columns={"index": "Date"}).to_csv(
        d / "country_daily_indices.csv", index=False)
    print(f"indices: {idx.shape[0]} days x {idx.shape[1]} markets, "
          f"{idx.index.min().date()} to {idx.index.max().date()}")
    daily, w = rolling_from(idx)
    monthly(daily).to_csv(d / "dependent_variable_spillovers.csv", index=False)
    print(f"[OK] FROM written (window {w})")


if __name__ == "__main__":
    main()
