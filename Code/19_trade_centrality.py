"""
ITEM 19 — TRADE-NETWORK CENTRALITY CONTROL
==========================================
Richmond (2019, J. Finance, "Trade Network Centrality and Currency Risk
Premia") shows a country's position in the global trade network prices
into its assets. Adding trade centrality as a control upgrades the thesis
claim to: "domestic wiring predicts spillover reception OVER AND ABOVE the
country's external network position."

Richmond's own series is not freely redistributable, so this script
rebuilds the same object from public bilateral trade data: a yearly
world trade network (nodes = countries, edges = bilateral trade values)
and each country's EIGENVECTOR centrality in it (Richmond's measure; Katz
is reported alongside as robustness).

INPUT (free, manual download — one file, once):
  CEPII Gravity dataset CSV (https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele.asp
  -> "Gravity"), which contains bilateral trade flows. Place the csv at
  Data/gravity.csv, or pass any CSV with columns mappable to
  (year, iso_o, iso_d, tradeflow) via the CLI flags.

OUTPUT:
  Data/trade_centrality.csv  — Country x Year panel:
      iso3, year, trade_eigen_centrality, trade_katz_centrality
  Merge into the regression panel in step 06 on (Country, Year).

Self-check (no download needed):
    python Code/19_trade_centrality.py --self-test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# thesis24 country name -> ISO3 used by CEPII
ISO3 = {
    "Australia": "AUS", "Austria": "AUT", "Belgium": "BEL", "Brazil": "BRA",
    "Canada": "CAN", "Denmark": "DNK", "Finland": "FIN", "France": "FRA",
    "Germany": "DEU", "Hong Kong": "HKG", "India": "IND", "Ireland": "IRL",
    "Israel": "ISR", "Italy": "ITA", "Japan": "JPN", "Mexico": "MEX",
    "Netherlands": "NLD", "New Zealand": "NZL", "Singapore": "SGP",
    "Spain": "ESP", "Sweden": "SWE", "Switzerland": "CHE", "UK": "GBR",
    "USA": "USA", "South Korea": "KOR", "China": "CHN",
}


def centrality_panel(trade: pd.DataFrame,
                     year_col="year", o_col="iso_o", d_col="iso_d",
                     v_col="tradeflow") -> pd.DataFrame:
    """Eigenvector + Katz centrality per country-year from bilateral flows.

    The network is undirected and weighted by total bilateral trade
    (exports + imports), row-normalised, following Richmond (2019)."""
    import networkx as nx
    rows = []
    for year, g in trade.groupby(year_col):
        # symmetrise: total bilateral trade
        f = g.groupby([o_col, d_col])[v_col].sum().reset_index()
        G = nx.Graph()
        for _, r in f.iterrows():
            if r[o_col] == r[d_col] or not np.isfinite(r[v_col]) or r[v_col] <= 0:
                continue
            w = G[r[o_col]][r[d_col]]["weight"] + r[v_col] \
                if G.has_edge(r[o_col], r[d_col]) else r[v_col]
            G.add_edge(r[o_col], r[d_col], weight=w)
        if G.number_of_nodes() < 3:
            continue
        # numpy solver: exact, and immune to the power-iteration oscillation
        # that bipartite-ish trade stars trigger
        eig = nx.eigenvector_centrality_numpy(G, weight="weight")
        A = nx.to_numpy_array(G, weight="weight")
        lam1 = np.max(np.abs(np.linalg.eigvalsh(A)))
        katz = nx.katz_centrality_numpy(G, alpha=0.5 / lam1, weight="weight")
        for c in G.nodes:
            rows.append({"iso3": c, "year": int(year),
                         "trade_eigen_centrality": eig[c],
                         "trade_katz_centrality": katz[c]})
    return pd.DataFrame(rows)


def self_test() -> None:
    """Synthetic check: a 'hub' country trading with everyone must be more
    central than a peripheral pair that only trades with each other."""
    rows = []
    countries = ["HUB", "A", "B", "C", "P1", "P2"]
    for y in (2020, 2021):
        for c in ("A", "B", "C"):
            rows.append({"year": y, "iso_o": "HUB", "iso_d": c, "tradeflow": 100.0})
        rows.append({"year": y, "iso_o": "P1", "iso_d": "P2", "tradeflow": 5.0})
        rows.append({"year": y, "iso_o": "P1", "iso_d": "A", "tradeflow": 1.0})
    panel = centrality_panel(pd.DataFrame(rows))
    for y in (2020, 2021):
        py = panel[panel.year == y].set_index("iso3")
        assert py.loc["HUB", "trade_eigen_centrality"] > py.loc["P1", "trade_eigen_centrality"], y
        assert py.loc["HUB", "trade_katz_centrality"] > py.loc["P2", "trade_katz_centrality"], y
    assert panel.groupby("year").size().nunique() == 1
    print("self-test OK — hub more central than periphery in both years, "
          f"{len(panel)} rows")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="bilateral trade CSV")
    ap.add_argument("--year-col", default="year")
    ap.add_argument("--o-col", default="iso3_o")
    ap.add_argument("--d-col", default="iso3_d")
    ap.add_argument("--value-col", default="tradeflow_baci")
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        self_test()
        return

    root = Path(__file__).resolve().parent.parent
    src = Path(args.input) if args.input else root / "Data" / "gravity.csv"
    if not src.exists():
        raise SystemExit(
            f"{src} not found. Download the CEPII Gravity CSV (free) and "
            "place it there, or pass --input. See module docstring.")
    usecols = [args.year_col, args.o_col, args.d_col, args.value_col]
    trade = pd.read_csv(src, usecols=usecols)
    panel = centrality_panel(trade, args.year_col, args.o_col,
                             args.d_col, args.value_col)
    out = Path(args.out) if args.out else root / "Data" / "trade_centrality.csv"
    panel.to_csv(out, index=False)
    print(f"wrote {out} ({len(panel)} rows, "
          f"{panel.year.min()}-{panel.year.max()})")


if __name__ == "__main__":
    main()
