"""
RADDANT & KENETT (2021) DATA REPLICATION — CONFIGURATION
=========================================================
Author: Daan Gouwy · MSc Thesis · TU Eindhoven / JADS
Created: August 2026

Reference
---------
Raddant, M., & Kenett, D. Y. (2021). Interconnectedness in the global
financial market. *Journal of International Money and Finance*, 110, 102280.

This module holds every tunable constant for the R&K-style data
extraction. It contains NO logic, so it can be imported by the pipeline,
by notebooks, and by the thesis text-generation scripts without side
effects.

WHAT R&K ACTUALLY DID (paper §2, footnotes 1-2)
------------------------------------------------
  * 15 countries, N = 3,828 stocks, T = 1,329 trading days
    (1 July 2006 - 30 June 2013; seven years).
  * Universe = "stocks that were components of a benchmark index AT THE
    END OF THE SAMPLE PERIOD and were continuously traded with
    sufficient volume."  -> deliberately survivorship-biased, point-in-
    time-at-the-END selection. NOT a union of historical snapshots.
  * Where a country had many qualifying stocks, they kept the top 500 by
    market capitalisation (India, Japan, China, Korea).
    USA = S&P 500 members. UK = FTSE 350 members.
  * Sector labels: GICS where available, TRBC (Thomson Reuters) otherwise.
    Ten sectors -- i.e. the PRE-2016 GICS scheme (no Real Estate, and
    "Telecommunication Services" not yet renamed to Communication
    Services).
  * Exclusions (footnote 1):
      - exempt from trading for more than 10 days in a row;
      - no price movement and/or negligible trading volume for more than
        8 percent of total trading days;
      - 5 stocks with penny-stock-like price or market-cap behaviour;
      - twin stocks removed.
  * Prices in LOCAL currency (footnote 3): using USD returns would inject
    the dollar as a factor into every single stock.
  * Trading days restricted to days on which BOTH London and New York
    are open.
  * Sample LENGTH chosen by a drop-out analysis: they measured how many
    stocks are lost per extra half-year of history and found attrition
    accelerates past seven years.
  * Weekly returns for the static / long-run network (T' = 365);
    daily returns + a non-synchronicity correction for the rolling
    windows (190-day windows, 95-day overlap, 13 windows).

DEVIATIONS IN THIS IMPLEMENTATION (all deliberate; justify in the text)
-----------------------------------------------------------------------
  D1. SOURCE. R&K used Compustat Global + Thomson Reuters. This project
      has no Datastream/Compustat seat, so the constituent universe comes
      from single-country iShares MSCI ETF holdings (already the source
      used in step 01 of this thesis) and prices come from Yahoo Finance.
      The iShares route has one methodological ADVANTAGE over R&K: the
      selection rule is *identical* across all 15 markets, whereas R&K
      mixed S&P 500 / FTSE 350 / "top 500 by market cap" country by
      country.
  D2. CHINA. R&K's China = stocks traded *within* mainland China
      (A-shares). The generic iShares MSCI China ETF (MCHI) holds
      HK-listed and US-listed Chinese names, which is NOT what R&K mean,
      so mainland China uses the iShares MSCI China A ETF (CNYA) with a
      CSV fallback. See CHINA_NOTE below.
  D3. PRICES. Yahoo `auto_adjust=True` closes are total-return adjusted
      for splits and dividends. R&K do not state their adjustment. This
      is the more standard choice and is applied uniformly.
  D4. SECTORS. Post-2016 GICS has 11 sectors. To reproduce R&K's 10-sector
      grid exactly, Real Estate is folded back into Financials and
      Communication Services back into Telecommunication Services. Set
      GICS_SCHEME = "gics11" to disable.
  D5. PENNY-STOCK RULE. R&K report dropping 5 named stocks but give no
      threshold. This implementation uses an explicit, per-currency price
      floor (below) so the rule is reproducible.
  D6. TWIN STOCKS. R&K give no rule. This implementation flags pairs
      inside one country whose daily log returns correlate above
      TWIN_CORR_THRESHOLD and drops the lower-market-cap leg.
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# THE 15 R&K MARKETS
# ─────────────────────────────────────────────────────────────────────────────
# `key`        - the country name used for filenames, matching the naming
#                already used in Data/ by step 01.
# `iso`        - R&K's Table 1 country code, so the replication tables line
#                up with theirs cell for cell.
# `cap`        - max number of stocks kept, ranked by market capitalisation.
#                None = keep the whole index.
# `rk_n`       - number of stocks R&K ended up with, for comparison only.
# `benchmark`  - R&K's stated benchmark, for the thesis data appendix.
#
# NOTE on R&K's own country codes: their Table 1 caption labels "AUS" as
# Austria and "GER" as Germany while the Data section lists Australia and
# not Austria. The row totals (129 stocks, incl. a large Materials and
# Financials block) match Australia, so AUS = Australia is used here and
# the caption is treated as a typo in the published paper.

RK_COUNTRIES: dict[str, dict] = {
    "Australia":   {"iso": "AUS", "cap": None, "rk_n": 129,
                    "benchmark": "S&P/ASX benchmark constituents"},
    "Brazil":      {"iso": "BRA", "cap": None, "rk_n": 66,
                    "benchmark": "Ibovespa constituents"},
    "China":       {"iso": "CHN", "cap": 500,  "rk_n": 500,
                    "benchmark": "Mainland A-shares, top 500 by mkt cap"},
    "Spain":       {"iso": "ESP", "cap": None, "rk_n": 60,
                    "benchmark": "IBEX constituents"},
    "France":      {"iso": "FRA", "cap": None, "rk_n": 257,
                    "benchmark": "SBF/CAC constituents"},
    "UK":          {"iso": "GBR", "cap": 350,  "rk_n": 295,
                    "benchmark": "FTSE 350"},
    "Hong Kong":   {"iso": "HKG", "cap": None, "rk_n": 78,
                    "benchmark": "HK-listed constituents"},
    "India":       {"iso": "IND", "cap": 500,  "rk_n": 500,
                    "benchmark": "Top 500 by mkt cap"},
    "Japan":       {"iso": "JPN", "cap": 500,  "rk_n": 500,
                    "benchmark": "Top 500 by mkt cap"},
    "South Korea": {"iso": "KOR", "cap": 500,  "rk_n": 500,
                    "benchmark": "Top 500 by mkt cap"},
    "Netherlands": {"iso": "NLD", "cap": None, "rk_n": 61,
                    "benchmark": "AEX/AMX constituents"},
    "Singapore":   {"iso": "SGP", "cap": None, "rk_n": 39,
                    "benchmark": "STI constituents"},
    "USA":         {"iso": "USA", "cap": 500,  "rk_n": 461,
                    "benchmark": "S&P 500"},
    "Canada":      {"iso": "CAN", "cap": None, "rk_n": 199,
                    "benchmark": "S&P/TSX constituents"},
    "Germany":     {"iso": "GER", "cap": None, "rk_n": 183,
                    "benchmark": "HDAX constituents"},
}

# ─────────────────────────────────────────────────────────────────────────────
# CHINA — the one market with no existing pipeline support
# ─────────────────────────────────────────────────────────────────────────────
# Step 01's COUNTRY_CONFIG has no China entry, and the obvious candidate
# (MCHI, iShares MSCI China ETF) is WRONG for this purpose: its holdings
# are overwhelmingly Hong Kong H-shares and US-listed ADRs, which R&K
# already count under Hong Kong / would double-count against HKG.
#
# R&K, footnote 2: "'China' refers to mainland China and stocks that are
# traded within mainland China."  The correct instrument is therefore an
# A-share fund. CNYA (iShares MSCI China A ETF) holds Shanghai- and
# Shenzhen-listed A-shares directly.
#
# The numeric product_id below could NOT be verified from this environment
# (Yahoo, Wikipedia and web.archive.org are all blocked from the sandbox),
# so it carries the "VERIFY" sentinel already used elsewhere in this
# codebase. The pipeline SKIPS any country whose product_id is "VERIFY"
# and tells you exactly what to do, so it can never scrape a malformed URL.
#
# TO ACTIVATE CHINA, either:
#   (a) look up CNYA on ishares.com, copy the number out of the product
#       URL  .../products/<NUMBER>/<slug>/...  into `product_id`; or
#   (b) drop a CSV at  Data/rk/manual_universe/China.csv  with columns
#       raw_ticker,name,sector   (raw_ticker as a bare 6-digit code, e.g.
#       600519) and set CHINA_SOURCE = "csv". The pipeline will append the
#       .SS / .SZ suffix automatically from the numbering convention.
CHINA_SOURCE = "ishares"          # "ishares" | "csv"
CHINA_ISHARES = {
    "ticker": "CNYA", "product_id": "VERIFY",
    "slug": "ishares-msci-china-a-etf", "alt_slugs": [],
}

# Mainland A-share code -> Yahoo suffix. Shanghai codes start 60/68/900,
# Shenzhen codes start 00/30/200.
CHINA_SUFFIX_RULES = [
    (("600", "601", "603", "605", "688", "689", "900"), ".SS"),
    (("000", "001", "002", "003", "300", "301", "200"), ".SZ"),
]

# Yahoo suffixes for the R&K markets not already in step 01's
# EXCHANGE_SUFFIXES. Everything else is inherited from that module so the
# two pipelines can never drift apart.
EXTRA_EXCHANGE_SUFFIXES = {
    "China":       [".SS", ".SZ"],
    "South Korea": [".KS", ".KQ"],
}

# ─────────────────────────────────────────────────────────────────────────────
# SAMPLE PERIOD
# ─────────────────────────────────────────────────────────────────────────────
# The END date is fixed; the START date is chosen by the drop-out analysis
# (`--dropout`), which mirrors R&K §2. DEFAULT_START is only the fallback
# used before that analysis has been run.
SAMPLE_END        = "2024-12-31"
DEFAULT_START     = "2015-01-01"
# Widest history the drop-out analysis will probe, in half-year steps back
# from SAMPLE_END.
DROPOUT_MAX_YEARS = 15.0
DROPOUT_STEP_YRS  = 0.5

# ─────────────────────────────────────────────────────────────────────────────
# R&K EXCLUSION FILTERS (paper footnote 1)
# ─────────────────────────────────────────────────────────────────────────────
# "exempt from trading for more than 10 days in a row"
MAX_CONSECUTIVE_HALT_DAYS = 10
# "no price movement and/or negligible trading volume for more than
#  8 percent of the total trading days"
MAX_STALE_FRACTION        = 0.08
# A day counts as "negligible volume" if reported volume is at or below
# this. Yahoo reports 0 for non-traded days on most exchanges.
NEGLIGIBLE_VOLUME         = 0
# A stock must still have this fraction of the window's trading days
# populated at all, otherwise it cannot support a GARCH fit.
MIN_COVERAGE_FRACTION     = 0.90

# Penny-stock floors, in LOCAL currency units, applied to the MEDIAN close
# over the sample. R&K dropped 5 such names without publishing a rule; this
# makes the rule explicit and reproducible.
# NB: Yahoo quotes London (.L) in PENCE, not pounds.
PENNY_PRICE_FLOOR = {
    "USA": 1.0,      "Canada": 1.0,      "Australia": 0.5,
    "UK": 50.0,      "Germany": 1.0,     "France": 1.0,
    "Netherlands": 1.0, "Spain": 1.0,    "Singapore": 0.5,
    "Brazil": 1.0,   "Hong Kong": 1.0,   "India": 10.0,
    "Japan": 100.0,  "South Korea": 1000.0, "China": 2.0,
}
# Secondary penny screen: minimum market cap in local currency. Set to
# None to disable for a market.
PENNY_MIN_MARKET_CAP = None

# Twin / dual-listed share detection: two stocks in the SAME country whose
# daily log returns correlate above this are treated as the same security
# and the lower-market-cap leg is dropped (Shell A/B, Unilever, etc.).
TWIN_CORR_THRESHOLD = 0.95
# Cross-country duplicates (the CCL / CNP / NXPI failure mode documented in
# 01_scrape_prices.py) are flagged above this correlation.
CROSS_COUNTRY_DUP_THRESHOLD = 0.999

# ─────────────────────────────────────────────────────────────────────────────
# CALENDAR
# ─────────────────────────────────────────────────────────────────────────────
# R&K: "we use data from trading days when the stock markets in London and
# New York are both open."
CALENDAR_ANCHORS = ["UK", "USA"]
# A date counts as a trading day for an anchor market if at least this
# fraction of that market's stocks report a price. Data-derived, so no
# exchange-holiday package is required.
CALENDAR_QUORUM  = 0.50

# ─────────────────────────────────────────────────────────────────────────────
# RETURNS
# ─────────────────────────────────────────────────────────────────────────────
# R&K use weekly returns for the static analysis (to sidestep the time-zone
# asynchrony) and daily returns for the 190-day rolling windows.
WEEKLY_ANCHOR   = "W-WED"   # mid-week anchor limits holiday distortion

# Rolling-window geometry. R&K §5's prose ("190 days ... 13 time steps ...
# 95-day overlap") contradicts their own Table 4, whose 13 windows are
# plainly 12-month spans stepping 6 months (Jul06-Jun07, Jan07-Dec07, ...,
# Jul12-Jun13). 190/95 over T=1,329 gives 12 windows, not 13; 12-month/
# 6-month over seven years gives exactly 13. Table 4 is therefore treated
# as authoritative — see rolling_windows() in 01_rk_clean.py.
ROLLING_SCHEME  = "calendar"   # "calendar" (Table 4) | "trading" (§5 prose)
ROLLING_WINDOW  = 190          # trading days, used when scheme="trading"
ROLLING_OVERLAP = 95           # trading days, used when scheme="trading"

# ─────────────────────────────────────────────────────────────────────────────
# SECTORS
# ─────────────────────────────────────────────────────────────────────────────
GICS_SCHEME = "rk10"        # "rk10" (R&K's 10 sectors) | "gics11"

# The ten sectors of the pre-2016 GICS scheme, in R&K's Table 1 order.
RK_SECTORS = [
    "Energy", "Materials", "Industrials", "Consumer Discretionary",
    "Consumer Staples", "Health Care", "Financials",
    "Information Technology", "Telecommunication Services", "Utilities",
]

# Normalisation of the many sector spellings iShares/Yahoo/TRBC emit.
SECTOR_ALIASES = {
    "energy": "Energy",
    "materials": "Materials", "basic materials": "Materials",
    "industrials": "Industrials", "industrial": "Industrials",
    "consumer discretionary": "Consumer Discretionary",
    "consumer cyclical": "Consumer Discretionary",
    "consumer cyclicals": "Consumer Discretionary",
    "consumer staples": "Consumer Staples",
    "consumer defensive": "Consumer Staples",
    "consumer non-cyclicals": "Consumer Staples",
    "health care": "Health Care", "healthcare": "Health Care",
    "financials": "Financials", "financial services": "Financials",
    "financial": "Financials",
    "information technology": "Information Technology",
    "technology": "Information Technology",
    "telecommunication services": "Telecommunication Services",
    "telecommunications services": "Telecommunication Services",
    "telecommunications": "Telecommunication Services",
    "communication": "Telecommunication Services",
    "communication services": "Communication Services",
    "communications": "Communication Services",
    "utilities": "Utilities",
    "real estate": "Real Estate",
}

# D4: fold the post-2016 additions back into R&K's ten.
GICS11_TO_RK10 = {
    "Real Estate": "Financials",
    "Communication Services": "Telecommunication Services",
}

# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
# Everything lands under Data/rk/ so the existing Data/*.csv panel from the
# original pipeline is left completely untouched.
OUTPUT_SUBDIR = "rk"
