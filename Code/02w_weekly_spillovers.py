"""
02w_weekly_spillovers.py -- Weekly reception measures (Amendment 2, sec 2.1-2.2).

Weekly country-index returns are sums of daily log returns over
Thursday-to-Wednesday weeks (Buchwalter, Diebold & Yilmaz 2026). On each
week a rolling VAR(1) (default window 156 weeks) gives
  * generalised FROM (C = 1)                   -> dependent_variable_weekly.csv
  * clustered own / co-movement / contagion     -> dependent_variable_weekly_clustered.csv
    (regional clusters, averaged over all cluster orderings)
  * cross-region dyadic theta_{i<-j}            -> dyadic_weekly.csv
Weekly values are averaged within calendar months (month of the week end).

Run:
  python Code/02w_weekly_spillovers.py --data-dir Data/thesis24_panel
  python Code/02w_weekly_spillovers.py --data-dir Data/thesis24_panel --window 104 --tag w104
  python Code/02w_weekly_spillovers.py --data-dir Data/thesis24_panel --israel-own --tag isr
"""
from __future__ import annotations
import argparse, importlib.util, itertools, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
def _load(name, file):
    sp = importlib.util.spec_from_file_location(name, ROOT / "Code" / file)
    m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
p02 = _load("p02", "02p_indices_spillovers.py")
_argv = sys.argv; sys.argv = ["x"]; cdv = _load("cdv", "31_clustered_dv.py"); sys.argv = _argv


def weekly_returns(daily: pd.DataFrame) -> pd.DataFrame:
    return daily.resample("W-WED").sum(min_count=1).dropna(how="all").fillna(0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "Data" / "thesis24_panel"))
    ap.add_argument("--window", type=int, default=156)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--israel-own", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    d = Path(a.data_dir); sfx = f"_{a.tag}" if a.tag else ""
    daily = pd.read_csv(d / "country_daily_indices.csv", parse_dates=["Date"]).set_index("Date")
    W = weekly_returns(daily)
    countries = list(W.columns); N = len(countries); X = W.to_numpy(float)
    region = {c: cdv.REGION[c] for c in countries}
    if a.israel_own and "Israel" in region:
        region["Israel"] = "Israel"
    groups = {}
    for i, c in enumerate(countries):
        groups.setdefault(region[c], []).append(i)
    blocks = [np.array(v) for v in groups.values()]
    orders = list(itertools.permutations(range(len(blocks))))
    same = np.array([[region[x] == region[y] for y in countries] for x in countries])
    off = ~np.eye(N, dtype=bool); cross = ~same
    ri, rj = np.where(cross)
    print(f"{len(W)} weeks x {N} markets | window {a.window} | clusters "
          + ", ".join(f"{k}({len(v)})" for k, v in groups.items()))
    gen_rows, cl_rows, dy_rows, dates = [], [], [], []
    for t in range(a.window, len(X) + 1):
        Phi, Sig = p02.fit_var1(X[t - a.window:t])
        g = p02.gfevd(Phi, Sig, a.horizon)
        acc = np.zeros((N, N))
        for o in orders:
            acc += cdv.clustered_vd(Phi, Sig, [blocks[k] for k in o], a.horizon)
        th = acc / len(orders)
        dates.append(W.index[t - 1])
        gen_rows.append(100 * (g.sum(1) - np.diag(g)))
        cl_rows.append(np.concatenate([100 * np.diag(th),
                                       100 * (th * (same & off)).sum(1),
                                       100 * (th * cross).sum(1)]))
        dy_rows.append(100 * th[ri, rj])
    idx = pd.DatetimeIndex(dates)
    gen = pd.DataFrame(gen_rows, index=idx, columns=countries)
    p02.monthly(gen).to_csv(d / f"dependent_variable_weekly{sfx}.csv", index=False)
    cl = pd.DataFrame(cl_rows, index=idx)
    rec = []
    for k, c in enumerate(countries):
        sub = pd.DataFrame({"Country": c, "own": cl[k], "comov": cl[N + k],
                            "contag": cl[2 * N + k]}, index=idx)
        rec.append(sub)
    cl = pd.concat(rec); cl["Month"] = cl.index.to_period("M").astype(str)
    clm = cl.groupby(["Country", "Month"])[["own", "comov", "contag"]].mean().reset_index()
    clm["Region"] = clm.Country.map(region); clm["total"] = clm.comov + clm.contag
    clm.to_csv(d / f"dependent_variable_weekly_clustered{sfx}.csv", index=False)
    dy = pd.DataFrame(dy_rows, index=idx,
                      columns=pd.MultiIndex.from_arrays([[countries[i] for i in ri],
                                                         [countries[j] for j in rj]],
                                                        names=["receiver", "sender"]))
    dl = dy.stack([0, 1], future_stack=True).rename("theta").reset_index()
    dl["Month"] = dl.iloc[:, 0].dt.to_period("M").astype(str)
    out = dl.groupby(["receiver", "sender", "Month"]).theta.mean().reset_index()
    out["recv_region"] = out.receiver.map(region); out["send_region"] = out.sender.map(region)
    out.to_csv(d / f"dyadic_weekly{sfx}.csv", index=False)
    print(f"[OK] weekly DV {idx.min().date()} to {idx.max().date()} "
          f"({len(idx)} weeks); files suffix '{sfx}'")


if __name__ == "__main__":
    main()
