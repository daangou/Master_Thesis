"""
06_merge_macro_controls.py
==========================
Build a panel that augments  master_thesis_panel_multilayer.csv  with
three country-year macro / policy controls:

   ka_open    Chinn-Ito capital account openness (normalised 0..1)
   trade_gdp  Trade (% of GDP)                       WDI NE.TRD.GNFS.ZS
   mcap_gdp   Market cap of listed dom. cos (% GDP)  WDI CM.MKT.LCAP.GD.ZS

Annual values are forward-filled within country (year-end value held
for all months of that year), then any remaining NA is linearly
interpolated within country and finally any leading NA is back-filled.

PIPELINE
  Step 06 in the thesis pipeline. See Code/README.md for the full DAG.

INPUTS
  Data/master_thesis_panel_multilayer.csv  from step 05
  Data/Chin-Ito-Index.xls                  external (downloaded once)
  Data/Trade Openess.csv                   external (WDI)
  Data/Market Capatilazation.csv           external (WDI)

OUTPUT
  Data/master_thesis_panel_multilayer_macro.csv

Run from anywhere:
    python Code/06_merge_macro_controls.py
"""

from __future__ import annotations
import argparse
import os, sys, re
import numpy as np
import pandas as pd

# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
THESIS_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR    = os.path.join(THESIS_ROOT, "Data")

# Panel in/out are overridable so this step can run on any merged panel
# (the single-layer v4 panel as well as the multilayer one it was written
# for): python Code/06_merge_macro_controls.py --panel ... --out ...
_ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
_ap.add_argument("--panel", default=None, help="merged panel CSV to augment")
_ap.add_argument("--out", default=None, help="output CSV")
_ARGS, _ = _ap.parse_known_args()

PANEL_FILE   = _ARGS.panel or os.path.join(DATA_DIR, "master_thesis_panel_multilayer.csv")
CHINN_FILE   = os.path.join(DATA_DIR, "Chin-Ito-Index.xls")
TRADE_FILE   = os.path.join(DATA_DIR, "Trade Openess.csv")          # WDI
MCAP_FILE    = os.path.join(DATA_DIR, "Market Capatilazation.csv")  # WDI
OUT_FILE     = _ARGS.out or os.path.join(DATA_DIR, "master_thesis_panel_multilayer_macro.csv")

# Maps the country names used in the multilayer panel to the names used in the
# WDI / Chinn-Ito source files.  WDI names follow World Bank convention
# (e.g. "Korea, Rep.", "Hong Kong SAR, China"); Chinn-Ito uses ISO3 in `ccode`.
NAME_TO_WDI = {
    "Australia":    "Australia",
    "Austria":      "Austria",
    "Belgium":      "Belgium",
    "Brazil":       "Brazil",
    "Canada":       "Canada",
    "Denmark":      "Denmark",
    "Finland":      "Finland",
    "France":       "France",
    "Germany":      "Germany",
    "Hong Kong":    "Hong Kong SAR, China",
    "India":        "India",
    "Ireland":      "Ireland",
    "Israel":       "Israel",
    "Italy":        "Italy",
    "Japan":        "Japan",
    "Mexico":       "Mexico",
    "Netherlands":  "Netherlands",
    "New Zealand":  "New Zealand",
    "Singapore":    "Singapore",
    "South Korea":  "Korea, Rep.",
    "Spain":        "Spain",
    "Sweden":       "Sweden",
    "Switzerland":  "Switzerland",
    "UK":           "United Kingdom",
    "USA":          "United States",
}

NAME_TO_ISO3 = {
    "Australia":    "AUS",
    "Austria":      "AUT",
    "Belgium":      "BEL",
    "Brazil":       "BRA",
    "Canada":       "CAN",
    "Denmark":      "DNK",
    "Finland":      "FIN",
    "France":       "FRA",
    "Germany":      "DEU",
    "Hong Kong":    "HKG",
    "India":        "IND",
    "Ireland":      "IRL",
    "Israel":       "ISR",
    "Italy":        "ITA",
    "Japan":        "JPN",
    "Mexico":       "MEX",
    "Netherlands":  "NLD",
    "New Zealand":  "NZL",
    "Singapore":    "SGP",
    "South Korea":  "KOR",
    "Spain":        "ESP",
    "Sweden":       "SWE",
    "Switzerland":  "CHE",
    "UK":           "GBR",
    "USA":          "USA",
}

# =============================================================================
# LOADERS
# =============================================================================
def _read_wdi(path: str, value_name: str) -> pd.DataFrame:
    """
    World Bank WDI files have 4 header lines, then a wide table with
    one column per year.  Returns a tidy DataFrame [country_wdi, year, <value_name>].
    """
    df = pd.read_csv(path, skiprows=4, dtype=str, encoding="utf-8")
    df.columns = [c.strip().strip('"') for c in df.columns]
    id_cols  = ["Country Name", "Country Code"]
    year_cols = [c for c in df.columns if re.fullmatch(r"\d{4}", c)]
    long = df.melt(id_vars=id_cols, value_vars=year_cols,
                    var_name="year", value_name=value_name)
    long["year"] = long["year"].astype(int)
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")
    long = long.rename(columns={"Country Name": "country_wdi",
                                 "Country Code": "iso3"})
    return long[["country_wdi", "iso3", "year", value_name]]


def _read_chinn_ito(path: str) -> pd.DataFrame:
    """
    Chinn-Ito KAOPEN: cn, ccode, country_name, year, kaopen, ka_open.
    We use ka_open (normalised 0..1).
    """
    df = pd.read_excel(path)
    df = df[["ccode", "country_name", "year", "kaopen", "ka_open"]].copy()
    df["year"] = df["year"].astype(int)
    return df.rename(columns={"ccode": "iso3"})


def _load_panel(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Period is "YYYY-MM" -> derive year/month
    df["year"]  = df["Period"].str.slice(0, 4).astype(int)
    df["month"] = df["Period"].str.slice(5, 7).astype(int)
    return df

# =============================================================================
# MERGE + FILL
# =============================================================================
def merge_macros(panel: pd.DataFrame,
                  chinn: pd.DataFrame,
                  trade: pd.DataFrame,
                  mcap:  pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy()
    panel["iso3"]        = panel["Country"].map(NAME_TO_ISO3)
    panel["country_wdi"] = panel["Country"].map(NAME_TO_WDI)
    missing_iso = panel[panel["iso3"].isna()]["Country"].unique()
    if len(missing_iso):
        print(f"[warn] Countries in panel without ISO3 mapping: {missing_iso}")

    # Chinn-Ito by ISO3 + year
    out = panel.merge(chinn[["iso3", "year", "ka_open", "kaopen"]],
                       on=["iso3", "year"], how="left")

    # WDI series by country_wdi + year (more reliable than ISO3 for HK)
    out = out.merge(trade[["country_wdi", "year", "trade_gdp"]],
                     on=["country_wdi", "year"], how="left")
    out = out.merge(mcap[["country_wdi", "year", "mcap_gdp"]],
                     on=["country_wdi", "year"], how="left")

    # Forward-fill within country (annual values held across months),
    # then linear-interpolate, then back-fill at the very start.
    for col in ["ka_open", "kaopen", "trade_gdp", "mcap_gdp"]:
        out[col] = (out.sort_values(["Country", "Period"])
                       .groupby("Country")[col]
                       .transform(lambda s: s.ffill()
                                              .interpolate(limit_direction="both")
                                              .bfill()))
    return out

# =============================================================================
# MAIN
# =============================================================================
def main():
    for f in (PANEL_FILE, CHINN_FILE, TRADE_FILE, MCAP_FILE):
        if not os.path.exists(f):
            sys.exit(f"[err] missing input: {f}")

    print("[+] loading multilayer panel ...")
    panel = _load_panel(PANEL_FILE)
    print(f"      {len(panel)} obs  ·  {panel['Country'].nunique()} countries  "
          f"·  {panel['Period'].min()}..{panel['Period'].max()}")

    print("[+] loading Chinn-Ito ...")
    chinn = _read_chinn_ito(CHINN_FILE)

    print("[+] loading WDI Trade (% of GDP) ...")
    trade = _read_wdi(TRADE_FILE, "trade_gdp")

    print("[+] loading WDI Market cap (% of GDP) ...")
    mcap  = _read_wdi(MCAP_FILE,  "mcap_gdp")

    print("[+] merging ...")
    merged = merge_macros(panel, chinn, trade, mcap)

    # Diagnostic — coverage of macro columns by country
    cov = (merged
           .groupby("Country")[["ka_open", "trade_gdp", "mcap_gdp"]]
           .apply(lambda s: s.notna().mean().round(3))
           .reset_index())
    print("\nFraction of panel months with non-NA macro value (after fill):")
    print(cov.to_string(index=False))

    # Within-country variation (within-country SD) -- this is what 2WFE actually uses
    sd = (merged
          .groupby("Country")[["ka_open", "trade_gdp", "mcap_gdp"]]
          .apply(lambda s: s.std(ddof=0).round(3))
          .reset_index())
    print("\nWithin-country SD of the macro controls:")
    print(sd.to_string(index=False))

    merged.to_csv(OUT_FILE, index=False)
    print(f"\n[OK] wrote {OUT_FILE}  ({len(merged)} rows × {len(merged.columns)} cols)")


if __name__ == "__main__":
    main()
