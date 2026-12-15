"""
02q_decompositions.py -- Sign and frequency decompositions of FROM in Python.

Port of Code/02b_spillover_decompositions.R:
  * sign (Barunik, Kocenda & Vacha 2016, daily proxy): the rolling FROM
    measure of 02p re-estimated on r^2 1{r<0} (bad) and r^2 1{r>0} (good);
  * frequency (Barunik & Krehlik 2018): generalised spectral FEVD of the
    rolling VAR(1), MA truncated at 100 lags, absolute ("ABS") connectedness
    in two bands: short = frequencies in (pi/5, pi] (cycles up to 10 trading
    days), long = [0, pi/5].
Validated against the R output on the legacy panel with --validate.

Run:
  python Code/02q_decompositions.py --data-dir Data/thesis24_panel
  python Code/02q_decompositions.py --validate
"""
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_sp = importlib.util.spec_from_file_location("p02", ROOT / "Code" / "02p_indices_spillovers.py")
p02 = importlib.util.module_from_spec(_sp); sys.modules["p02"] = p02; _sp.loader.exec_module(p02)


def spectral_from(Phi, Sigma, H=100, cut=np.pi / 5):
    """Absolute band FROM (short, long) in percent, Barunik-Krehlik."""
    N = Phi.shape[0]
    A = np.empty((H, N, N)); A[0] = np.eye(N)
    for h in range(1, H):
        A[h] = Phi @ A[h - 1]
    # Psi(w) = sum_h A_h exp(-i w h) on the FFT grid w_k = 2 pi k / H
    Psi = np.fft.fft(A, axis=0)                     # (H, N, N)
    w = 2 * np.pi * np.arange(H) / H
    w = np.where(w > np.pi, 2 * np.pi - w, w)       # |omega| in [0, pi]
    PS = Psi @ Sigma                                # (H, N, N)
    num = np.abs(PS) ** 2 / np.diag(Sigma)[None, None, :]
    den = np.einsum("hij,jk,hik->hi", Psi, Sigma, Psi.conj()).real.sum(axis=0)
    f = num / den[None, :, None]                    # (H, N, N)
    tot = f.sum(axis=0)
    norm = tot.sum(axis=1, keepdims=True)           # ABS: normalise by total row sum
    out = []
    for mask in (w >= cut - 1e-12, w < cut - 1e-12):
        th = f[mask].sum(axis=0) / norm
        out.append(100 * (th.sum(1) - np.diag(th)))
    return out


def rolling_freq(idx: pd.DataFrame):
    X = idx.to_numpy(float); K = X.shape[1]; window = max(250, 15 * K)
    S, L = [], []
    for t in range(window, len(X) + 1):
        Phi, Sig = p02.fit_var1(X[t - window:t])
        s, l = spectral_from(Phi, Sig)
        S.append(s); L.append(l)
    dates = idx.index[window - 1:]
    return (pd.DataFrame(S, index=dates, columns=idx.columns),
            pd.DataFrame(L, index=dates, columns=idx.columns))


def build(idx: pd.DataFrame, total: pd.DataFrame | None) -> pd.DataFrame:
    R = idx
    bad, _ = p02.rolling_from((R ** 2) * (R < 0))
    good, _ = p02.rolling_from((R ** 2) * (R > 0))
    short, long_ = rolling_freq(R)
    parts = {"Spillover_Bad": bad, "Spillover_Good": good,
             "Spillover_Short": short, "Spillover_Long": long_}
    out = None
    for name, d in parts.items():
        m = p02.monthly(d).rename(columns={"Spillover_Reception": name}) \
                          .drop(columns="Trading_Days_Processed")
        out = m if out is None else out.merge(m, on=["Country", "Date"])
    if total is not None:
        out = total.rename(columns={"Spillover_Reception": "Spillover_Total"})[
            ["Country", "Date", "Spillover_Total"]].merge(out, on=["Country", "Date"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "Data" / "thesis24_panel"))
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    d = ROOT / "Data" if a.validate else Path(a.data_dir)
    idx = pd.read_csv(d / "country_daily_indices.csv", parse_dates=["Date"]).set_index("Date")
    tot = pd.read_csv(d / "dependent_variable_spillovers.csv", parse_dates=["Date"])
    out = build(idx, tot)
    if a.validate:
        ref = pd.read_csv(ROOT / "Data" / "spillover_decompositions.csv", parse_dates=["Date"])
        m = out.merge(ref, on=["Country", "Date"], suffixes=("_py", "_R"))
        for c in ["Spillover_Bad", "Spillover_Good", "Spillover_Short", "Spillover_Long"]:
            print(f"{c:16s} corr {m[c+'_py'].corr(m[c+'_R']):.4f}  "
                  f"mean py {m[c+'_py'].mean():6.2f}  R {m[c+'_R'].mean():6.2f}")
        return
    out.to_csv(d / "spillover_decompositions.csv", index=False)
    print(f"[OK] {len(out)} rows -> {d / 'spillover_decompositions.csv'}")


if __name__ == "__main__":
    main()
