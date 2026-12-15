"""
01c_prepare_t24_panel.py -- Estimation inputs from the pre-registered universe.

Why this exists (review of 2026-11-04)
--------------------------------------
The September matched-N build ran 03_network_panel.py and the R spillover
step on the legacy step-01 files in Data/*_prices.csv (full ETF holdings,
up to 564 names for the USA, no screening), and select_stocks() never
received market capitalisations, so the 20 nodes were the 20 series with
the largest window variance of GARCH-normalised returns. This script
writes the inputs the pre-specification describes:

  * universe  = Data/thesis24/raw (iShares holdings, top-60 by market cap,
                SAMPLE_SELECTION_RULE sec. 7), prices from 2009-12-31
                (drop-out decision) to 2023-12-29;
  * screening = the calendar-NEUTRAL R&K rules applied once to the full
                sample (twin listings, penny prices, taken from
                Data/thesis24/exclusions.csv). The calendar-DEPENDENT rules
                (coverage, stale prices, halts) are applied per window on
                each market's own trading calendar inside
                03_network_panel.py, because the thesis24 build evaluated
                them on the London-and-New-York calendar, where every Asian
                holiday and every Israeli Friday counts as a stale or
                missing day (it excluded 59 of 60 Israeli names);
  * mktcap    = market_cap from Data/thesis24/universe/*_universe.csv,
                written as <Country>_mktcap.csv and used by select_stocks()
                to rank the matched-N nodes.

Output: Data/thesis24_panel/{Country}_prices.csv, _sectors.csv, _mktcap.csv

Run:  python Code/01c_prepare_t24_panel.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "Data" / "thesis24"
OUT = ROOT / "Data" / "thesis24_panel"
START, END = "2009-12-31", "2023-12-29"


def main():
    import argparse
    global OUT, END
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(SRC / "raw"),
                    help="folder with <Country>_prices.csv / _sectors.csv")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--end", default=END)
    a = ap.parse_args()
    OUT, END, RAW = Path(a.out), a.end, Path(a.raw_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    excl = pd.read_csv(SRC / "exclusions.csv")
    neutral = excl[excl.rule.isin(["twin", "penny_price"])]
    for f in sorted(RAW.glob("*_prices.csv")):
        c = f.name.replace("_prices.csv", "")
        px = pd.read_csv(f, parse_dates=["Date"]).set_index("Date").sort_index()
        px = px.loc[START:END]
        drop = set(neutral.loc[neutral.country == c, "ticker"])
        px = px[[t for t in px.columns if t not in drop]]
        px.to_csv(OUT / f"{c}_prices.csv")
        sec = pd.read_csv(RAW / f"{c}_sectors.csv")
        sec[sec.iloc[:, 0].isin(px.columns)].to_csv(OUT / f"{c}_sectors.csv", index=False)
        u = pd.read_csv(SRC / "universe" / f"{c}_universe.csv")
        cap = (u[["yf_ticker", "market_cap"]].dropna()
               .rename(columns={"yf_ticker": "Symbol"}))
        cap = cap[cap.Symbol.isin(px.columns)]
        cap.to_csv(OUT / f"{c}_mktcap.csv", index=False)
        print(f"{c:12s} tickers={px.shape[1]:3d} dropped(twin/penny)={len(drop)} "
              f"with_mktcap={len(cap):3d} days={len(px)}")


if __name__ == "__main__":
    main()
