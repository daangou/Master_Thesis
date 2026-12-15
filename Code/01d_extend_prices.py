"""
01d_extend_prices.py -- Download the thesis24 universe through 2026 (Amendment 2, sec 3).

Same tickers as Data/thesis24/raw/<Country>_prices.csv, same source (Yahoo
Finance adjusted closes, local currency), extended to --end. Nothing about the
universe changes: no new tickers, no re-ranking. Writes
Data/thesis24_ext/raw/<Country>_prices.csv and copies the sector files.

Must run on a machine that can reach Yahoo Finance (your Windows venv):
    uv run python Code/01d_extend_prices.py
then:
    uv run python Code/01c_prepare_t24_panel.py --raw-dir Data/thesis24_ext/raw --out Data/thesis24_ext_panel --end 2026-10-31
    uv run python Code/02p_indices_spillovers.py --data-dir Data/thesis24_ext_panel
    uv run python Code/03_network_panel.py --data-dir Data/thesis24_ext_panel --n-stocks 20 --strict-n --jobs 4 --out Results/network_panel_t24_ext_N20.csv
    uv run python Code/03b_merge_singlelayer_panel.py --topo Results/network_panel_t24_ext_N20.csv --dv Data/thesis24_ext_panel/dependent_variable_spillovers.csv --out Data/master_thesis_panel_t24_ext.csv
    uv run python Code/34_h1r_out_of_sample.py
"""
from pathlib import Path
import shutil
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "Data" / "thesis24" / "raw"
OUT = ROOT / "Data" / "thesis24_ext" / "raw"
START, END = "2009-12-31", "2026-11-01"   # yfinance end is exclusive


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in sorted(SRC.glob("*_prices.csv")):
        c = f.name.replace("_prices.csv", "")
        tickers = [t for t in pd.read_csv(f, nrows=0).columns if t != "Date"]
        df = yf.download(tickers, start=START, end=END, auto_adjust=True,
                         progress=False, threads=True)["Close"]
        if isinstance(df, pd.Series):
            df = df.to_frame(tickers[0])
        df = df.reindex(columns=tickers)
        df.index.name = "Date"
        df.to_csv(OUT / f"{c}_prices.csv")
        shutil.copy(SRC / f"{c}_sectors.csv", OUT / f"{c}_sectors.csv")
        last = df.dropna(how="all").index.max()
        print(f"{c:12s} {len(tickers):3d} tickers, {df.notna().any().sum():3d} with data, last {last.date()}")


if __name__ == "__main__":
    main()
