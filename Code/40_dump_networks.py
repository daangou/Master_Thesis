"""
40_dump_networks.py -- Store the per-window networks (nodes, partial
correlations, w_k) that 03_network_panel.py computes but does not save.

Identical construction to 03_network_panel.py under Amendment 2 (same
functions are imported, not re-implemented): GARCH-normalised returns,
cap-ranked matched N = 20 with the per-window stale rule, Bai-Ng factor
adjustment, StARS glasso (beta = 0.10), lag-augmented w_k.

Output: Results/networks_t24_A2_N20.pkl
  dict[(country, 'YYYY-MM')] -> {"stocks": [...], "pc": ndarray(20,20),
                                 "wk": ndarray(20), "sector": [...]}

Run: python Code/40_dump_networks.py --jobs 2
"""
from __future__ import annotations
import argparse, importlib.util, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_sp = importlib.util.spec_from_file_location("np03", ROOT / "Code" / "03_network_panel.py")
np03 = importlib.util.module_from_spec(_sp); sys.modules["np03"] = np03; _sp.loader.exec_module(np03)
CFG = np03.PanelConfig(n_stocks=20, strict_n=True, wk_lags=1)
DATA = ROOT / "Data" / "thesis24_panel"
_G: dict = {}


def _window(task):
    country, me = task
    g = _G[country]
    filt, ret, cap, foreign, sectors = g["filt"], g["ret"], g["cap"], g["foreign"], g["sectors"]
    wfull = filt.loc[:me].tail(CFG.window)
    if len(wfull) < CFG.window:
        return None
    stocks = np03.select_stocks(wfull, CFG.n_stocks, CFG.min_coverage, mktcap=cap,
                                raw=ret.reindex(wfull.index), max_stale=CFG.max_stale)
    if len(stocks) < CFG.n_stocks:
        return None
    win = wfull[stocks].dropna()
    fwin = foreign.reindex(win.index).dropna(how="all").fillna(0.0)
    X, _ = np03.factor_adjust(win)
    pc, lam, _ = np03.stars_glasso(X, CFG)
    dom = win.mean(axis=1)
    scores, _ = np03.foreign_pcs(fwin, CFG.foreign_pc_var)
    wk = np03.compute_wk(win.loc[fwin.index], dom.loc[fwin.index],
                         np03.with_lags(scores, CFG.wk_lags))
    return (country, me.strftime("%Y-%m")), {
        "stocks": list(win.columns), "pc": np.asarray(pc, float), "wk": wk,
        "sector": [sectors.get(s, "NA") for s in win.columns], "lambda": lam}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--exclude", nargs="*", default=["USA"])
    ap.add_argument("--out", default=str(ROOT / "Results" / "networks_t24_A2_N20.pkl"))
    a = ap.parse_args()
    idx = pd.read_csv(DATA / "country_daily_indices.csv", parse_dates=["Date"], index_col="Date")
    idx = np03.garch_normalise(idx)
    panel = sorted(pd.read_csv(ROOT / "Results" / "network_panel_t24_A2_N20.csv").Country.unique())
    countries = [c for c in panel if c not in a.exclude]
    tasks = []
    for c in countries:
        ret = np03.load_country_returns(DATA, c, CFG.min_report)
        _G[c] = {"ret": ret, "filt": np03.garch_normalise(ret), "cap": np03.load_mktcap(DATA, c),
                 "foreign": idx.drop(columns=[c], errors="ignore"),
                 "sectors": np03.load_sectors(DATA, c)}
        for me in pd.period_range(ret.index.min(), ret.index.max(), freq="M").to_timestamp("M"):
            tasks.append((c, me))
        print(f"{c}: prepared", flush=True)
    out, t0 = {}, time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, r in enumerate(ex.map(_window, tasks, chunksize=8)):
            if r is not None:
                out[r[0]] = r[1]
            if i % 300 == 0:
                print(f"  {i}/{len(tasks)} ({time.time()-t0:.0f}s)", flush=True)
    with open(a.out, "wb") as f:
        pickle.dump(out, f)
    print(f"[OK] {len(out)} networks -> {a.out}")


if __name__ == "__main__":
    main()
