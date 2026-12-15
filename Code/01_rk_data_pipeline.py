"""
RADDANT & KENETT (2021) DATA REPLICATION — EXTRACTION PIPELINE
================================================================
Author: Daan Gouwy · MSc Thesis · TU Eindhoven / JADS
Created: August 2026

Rebuilds the stock-level panel following the data construction of

    Raddant, M., & Kenett, D. Y. (2021). Interconnectedness in the global
    financial market. Journal of International Money and Finance, 110,
    102280.

for the fifteen R&K markets: Australia, Brazil, China, Spain, France, the
United Kingdom, Hong Kong, India, Japan, South Korea, the Netherlands,
Singapore, the United States, Canada and Germany.

Read 01_rk_config.py first — it documents what R&K did, every threshold
used here, and the six deliberate deviations (D1-D6).

RELATIONSHIP TO THE EXISTING PIPELINE
--------------------------------------
This does NOT replace Code/01_scrape_prices.py and does NOT overwrite
anything in Data/. It writes to Data/rk/ and reuses the proven iShares /
Wayback / ticker-resolution machinery from step 01 by importing it, so the
two cannot drift apart.

Two substantive behavioural differences from step 01:

  1. POINT-IN-TIME UNIVERSE.  Step 01 unions every historical Wayback
     snapshot to fight survivorship bias. R&K do the opposite on purpose:
     "stocks that were components of a benchmark index AT THE END OF THE
     SAMPLE PERIOD". To follow the paper, this pipeline takes the single
     snapshot closest to SAMPLE_END. That IS survivorship bias, it is
     R&K's, and it should be stated as such in the data chapter.

  2. VOLUME IS DOWNLOADED.  R&K's "negligible trading volume" filter needs
     it; step 01 keeps Close only.

USAGE
-----
    # 0. one-off: confirm the iShares URLs resolve (esp. China)
    python Code/01_rk_data_pipeline.py --probe

    # 1. build the point-in-time universes and rank by market cap
    python Code/01_rk_data_pipeline.py --universe

    # 2. download prices + volume for the widest history to be probed
    python Code/01_rk_data_pipeline.py --download

    # 3. R&K's sample-length choice (writes the attrition curve + figure)
    python Code/01_rk_data_pipeline.py --dropout

    # 4. clean, intersect calendars, emit daily + weekly return panels
    python Code/01_rk_data_pipeline.py --build --start 2015-01-01

    # or the whole thing
    python Code/01_rk_data_pipeline.py --all

    # single country, for debugging
    python Code/01_rk_data_pipeline.py --download --country China

OUTPUTS (all under Data/rk/)
-----------------------------
    universe/{Country}_universe.csv    ranked constituents + market caps
    raw/{Country}_prices.csv           local-currency adjusted closes
    raw/{Country}_volume.csv           daily volume
    raw/{Country}_sectors.csv          ticker -> R&K 10-sector GICS
    dropout_analysis.csv               attrition per half-year of history
    dropout_analysis.png               the figure for the data appendix
    trading_calendar.csv               London-and-New-York open days
    exclusions.csv                     every dropped stock and why
    exclusions_summary.csv             counts by country x rule
    cross_country_duplicates.csv       suspected same-security-twice
    returns_daily.csv                  cleaned daily log returns
    returns_weekly.csv                 cleaned weekly log returns
    stock_metadata.csv                 id, ticker, country, iso, sector
    table1_replication.csv             R&K Table 1 (stocks by country x sector)
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
THESIS_ROOT = SCRIPT_DIR.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("rk")


# ─────────────────────────────────────────────────────────────────────────────
# MODULE LOADING
# ─────────────────────────────────────────────────────────────────────────────
# The sibling modules start with a digit, so they are not importable by
# name. Load them by path.

def _load(name: str, filename: str):
    path = SCRIPT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Expected {path} next to this script.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Config selection. Default is the R&K replication config; set the
# RK_CONFIG environment variable to run the same pipeline under another
# sample definition, e.g. the pre-committed 24-country thesis panel:
#
#     RK_CONFIG=01_thesis24_config.py python Code/01_rk_data_pipeline.py --probe
#
# (PowerShell:  $env:RK_CONFIG="01_thesis24_config.py"; python Code\01_rk_data_pipeline.py --probe)
cfg = _load("rk_config", os.environ.get("RK_CONFIG", "01_rk_config.py"))
clean = _load("rk_clean", "01_rk_clean.py")

OUT_DIR = THESIS_ROOT / "Data" / cfg.OUTPUT_SUBDIR
UNIVERSE_DIR = OUT_DIR / "universe"
RAW_DIR = OUT_DIR / "raw"
MANUAL_DIR = OUT_DIR / "manual_universe"
FIG_DIR = THESIS_ROOT / "Figures"
for d in (OUT_DIR, UNIVERSE_DIR, RAW_DIR, MANUAL_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _load_legacy():
    """Import Code/01_scrape_prices.py for its iShares/Wayback/ticker
    machinery. Imported lazily so that --build and the unit tests work with
    no network stack and no yfinance installed."""
    return _load("scrape01", "01_scrape_prices.py")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — POINT-IN-TIME UNIVERSE
# ─────────────────────────────────────────────────────────────────────────────


def _china_yahoo_ticker(raw: str) -> str | None:
    """Mainland A-share code -> Yahoo symbol, e.g. 600519 -> 600519.SS."""
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    if len(digits) < 6:
        return None
    code = digits[-6:]
    for prefixes, suffix in cfg.CHINA_SUFFIX_RULES:
        if code.startswith(prefixes):
            return code + suffix
    return None


def _constituents_at_end(country: str, legacy) -> pd.DataFrame:
    """The index membership as of SAMPLE_END — R&K's selection point.

    Prefers the live iShares holdings file (which is 'as of today' and
    therefore the closest available proxy for end-of-sample membership).
    Falls back to the latest Wayback snapshot at or before SAMPLE_END.
    """
    if country == "China":
        return _china_constituents(legacy)

    # Generic manual fallback (added 2026-08-05, when both the live iShares
    # endpoint and Wayback CDX broke): drop the fund's hand-downloaded
    # holdings CSV at  <MANUAL_DIR>/<Country>.csv  and it wins over any
    # scrape. The raw file from the ishares.com "Download" button works
    # as-is — the preamble is skipped automatically.
    manual = MANUAL_DIR / f"{country}.csv"
    if manual.exists():
        log.info("%s: reading manual universe from %s", country, manual)
        return _normalise_holdings(_read_manual_csv(manual))

    if country not in legacy.COUNTRY_CONFIG:
        log.error("%s: no iShares entry in 01_scrape_prices.COUNTRY_CONFIG.",
                  country)
        return pd.DataFrame()

    if legacy.COUNTRY_CONFIG[country].get("product_id") == "VERIFY":
        log.warning("%s: product_id is the VERIFY sentinel — skipping. "
                    "Look the fund up on ishares.com and paste the number "
                    "from the product URL into COUNTRY_CONFIG.", country)
        return pd.DataFrame()

    # ORDER (changed 2026-08-05): the research period ends at SAMPLE_END,
    # so the R&K point-in-time-at-END universe must come from a Wayback
    # snapshot at (or just before) SAMPLE_END — NOT from live holdings,
    # which are years later than the sample. Live is the last resort only,
    # and its use is logged loudly as a documented deviation.
    end_tag = cfg.SAMPLE_END.replace("-", "")
    df = None
    for url in legacy.all_holdings_urls(country):        # canonical + legacy slugs
        snaps = legacy.get_wayback_snapshots(url, "20200101", end_tag)
        # closest to (at or before) the sample end first
        usable = [s for s in snaps if s[0] <= end_tag] or snaps
        for ts, archive_url in sorted(usable, key=lambda s: s[0], reverse=True):
            df = legacy.fetch_holdings_csv(
                archive_url, f"rk_{country}_{ts}".replace(" ", "_"))
            if df is not None and not df.empty:
                log.info("%s: universe = Wayback snapshot %s", country, ts)
                break
        if df is not None and not df.empty:
            break
    if df is None or df.empty:
        # Second fallback: snapshots already sitting in msci_cache/ from
        # the earlier (working) scrape runs — offline, instant, and all
        # dated <= 2023. Newest one at or before the sample end wins.
        cache_dir = Path(legacy.CACHE_DIR)
        stem = country.replace(" ", "_")
        cached = sorted(cache_dir.glob(f"{stem}_20*.csv"), reverse=True)
        for f in cached:
            ts = f.stem.rsplit("_", 1)[-1]
            if ts.isdigit() and ts <= end_tag:
                df = legacy.fetch_holdings_csv("unused://cache-only",
                                               f.stem)
                if df is not None and not df.empty:
                    log.info("%s: universe = cached snapshot %s (%s)",
                             country, ts, f.name)
                    break
    if df is None or df.empty:
        log.warning("%s: no usable Wayback snapshot near %s — falling back "
                    "to LIVE holdings. NOTE: live membership postdates the "
                    "sample; document this in the data appendix if kept.",
                    country, cfg.SAMPLE_END)
        url = legacy.build_holdings_url(country)
        _warm_up_ishares(legacy, country)
        df = legacy.fetch_holdings_csv(url, f"rk_{country}_live".replace(" ", "_"))
    if df is None or df.empty:
        return pd.DataFrame()

    return _normalise_holdings(df)


def _warm_up_ishares(legacy, country: str) -> None:
    """iShares now serves a consent/interstitial HTML page from the .ajax
    holdings endpoint until the session carries its cookies (observed
    2026-08-05: Content-Type text/csv, body = full HTML product page).
    Visiting the product page once with the passthrough params sets the
    cookies on the shared SESSION; the CSV fetch then goes through."""
    c = legacy.COUNTRY_CONFIG.get(country, {})
    if not c or c.get("product_id") == "VERIFY":
        return
    page = (f"https://www.ishares.com/us/products/{c['product_id']}/"
            f"{c['slug']}?switchLocale=y&siteEntryPassthrough=true")
    try:
        legacy.SESSION.get(page, timeout=30)
    except Exception as e:                                  # pragma: no cover
        log.debug("%s: iShares warm-up failed (%s)", country, e)


def _read_manual_csv(path) -> pd.DataFrame:
    """Read a hand-downloaded iShares holdings CSV, skipping the variable-
    length preamble above the real header row (the row containing 'Ticker').
    Also accepts the bare 3-column format (raw_ticker,name,sector)."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header_i = 0
    for i, line in enumerate(lines[:40]):
        low = line.lower()
        if ("ticker" in low or "raw_ticker" in low) and "," in line:
            header_i = i
            break
    from io import StringIO
    return pd.read_csv(StringIO("\n".join(lines[header_i:])),
                       on_bad_lines="skip")


def _normalise_holdings(df: pd.DataFrame) -> pd.DataFrame:
    """iShares holdings CSV -> raw_ticker / name / sector."""
    col_map = {}
    for col in df.columns:
        low = str(col).lower().strip()
        if low == "ticker":
            col_map[col] = "raw_ticker"
        elif low == "name":
            col_map[col] = "name"
        elif low == "sector":
            col_map[col] = "sector"
    df = df.rename(columns=col_map)
    for need in ("raw_ticker", "name", "sector"):
        if need not in df.columns:
            for c in df.columns:
                if need.split("_")[-1] in str(c).lower():
                    df = df.rename(columns={c: need})
                    break
    if "raw_ticker" not in df.columns:
        return pd.DataFrame()
    for need in ("name", "sector"):
        if need not in df.columns:
            df[need] = None
    out = df[["raw_ticker", "name", "sector"]].copy()
    out["raw_ticker"] = out["raw_ticker"].astype(str).str.strip()
    out = out[out["raw_ticker"].str.len() > 0]
    out = out[~out["raw_ticker"].isin(["nan", "None", "-", ""])]
    return out.drop_duplicates("raw_ticker").reset_index(drop=True)


def _china_constituents(legacy) -> pd.DataFrame:
    """Mainland China A-shares. See CHINA_NOTE in 01_rk_config.py."""
    manual = MANUAL_DIR / "China.csv"
    if cfg.CHINA_SOURCE == "csv" or manual.exists():
        if not manual.exists():
            log.error("CHINA_SOURCE='csv' but %s does not exist.", manual)
            return pd.DataFrame()
        log.info("China: reading manual universe from %s", manual)
        return _normalise_holdings(pd.read_csv(manual))

    if cfg.CHINA_ISHARES["product_id"] == "VERIFY":
        log.warning(
            "China: CNYA product_id is the VERIFY sentinel, so China is "
            "SKIPPED.\n"
            "        Fix by EITHER pasting the real product number from "
            "ishares.com into\n"
            "        CHINA_ISHARES['product_id'] in 01_rk_config.py, OR "
            "dropping a CSV with\n"
            "        columns raw_ticker,name,sector at %s", manual)
        return pd.DataFrame()

    url = legacy.ISHARES_HOLDINGS_URL.format(**cfg.CHINA_ISHARES)
    df = legacy.fetch_holdings_csv(url, "rk_China_live")
    return _normalise_holdings(df) if df is not None else pd.DataFrame()


def _resolve_tickers(country: str, universe: pd.DataFrame, legacy) -> pd.DataFrame:
    """Attach a working Yahoo symbol to each constituent."""
    if country == "China":
        universe = universe.copy()
        universe["yf_ticker"] = universe["raw_ticker"].map(_china_yahoo_ticker)
        return universe.dropna(subset=["yf_ticker"])

    # Temporarily widen step 01's suffix table for markets it does not cover.
    extra = cfg.EXTRA_EXCHANGE_SUFFIXES.get(country)
    if extra and country not in legacy.EXCHANGE_SUFFIXES:
        legacy.EXCHANGE_SUFFIXES[country] = extra

    resolved = legacy.batch_resolve_tickers(universe, country)
    if "yf_ticker" not in resolved.columns:
        log.error("%s: ticker resolution returned no yf_ticker column.", country)
        return pd.DataFrame()
    return resolved.dropna(subset=["yf_ticker"])


def fetch_market_caps(tickers: list[str], pause: float = 0.15) -> pd.Series:
    """Market cap per ticker, for R&K's top-N-by-size rule.

    yfinance's fast_info is cheap and usually sufficient; .info is the
    fallback. Missing caps come back as NaN and rank last, which is the
    safe direction — an unrankable stock should not displace a ranked one.
    """
    import yfinance as yf

    caps: dict[str, float] = {}
    for i, t in enumerate(tickers, 1):
        cap = np.nan
        try:
            tk = yf.Ticker(t)
            try:
                cap = float(tk.fast_info["market_cap"])
            except Exception:
                cap = float((tk.info or {}).get("marketCap", np.nan))
        except Exception as e:
            log.debug("market cap failed for %s: %s", t, e)
        caps[t] = cap
        if i % 100 == 0:
            log.info("    market caps: %d/%d", i, len(tickers))
        time.sleep(pause)
    return pd.Series(caps, name="market_cap")


def build_universe(countries: list[str]) -> None:
    """Step 1: point-in-time constituents -> resolved -> ranked -> capped."""
    legacy = _load_legacy()
    for country in countries:
        meta = cfg.RK_COUNTRIES[country]
        log.info("=" * 68)
        log.info("%s (%s) — building universe, cap=%s",
                 country, meta["iso"], meta["cap"] or "all")

        cons = _constituents_at_end(country, legacy)
        if cons.empty:
            log.warning("%s: no constituents retrieved — skipped.", country)
            continue
        log.info("  %d raw constituents", len(cons))

        resolved = _resolve_tickers(country, cons, legacy)
        log.info("  %d resolved to Yahoo symbols", len(resolved))
        if resolved.empty:
            continue

        caps = fetch_market_caps(resolved["yf_ticker"].tolist())
        resolved = resolved.copy()
        resolved["market_cap"] = resolved["yf_ticker"].map(caps)
        # NaN caps sort last, so a ranked stock always wins a tie.
        resolved = resolved.sort_values("market_cap", ascending=False,
                                        na_position="last").reset_index(drop=True)
        resolved["mktcap_rank"] = np.arange(1, len(resolved) + 1)

        cap_n = meta["cap"]
        if cap_n is not None and len(resolved) > cap_n:
            log.info("  applying R&K cap: %d -> %d by market cap",
                     len(resolved), cap_n)
            resolved = resolved.head(cap_n)

        resolved["sector_rk"] = resolved["sector"].map(
            lambda s: clean.normalise_sector(s, cfg))
        unmapped = resolved["sector_rk"].isna().sum()
        if unmapped:
            log.warning("  %d stocks have an unmappable sector label: %s",
                        unmapped,
                        sorted(set(resolved.loc[resolved["sector_rk"].isna(),
                                                "sector"].dropna().astype(str)))[:8])

        path = UNIVERSE_DIR / f"{country}_universe.csv"
        resolved.to_csv(path, index=False)
        log.info("  wrote %s (%d stocks)", path.name, len(resolved))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — PRICES AND VOLUME
# ─────────────────────────────────────────────────────────────────────────────


def download_prices_and_volume(tickers: list[str], start: str, end: str,
                               chunk_size: int = 150
                               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Local-currency adjusted closes AND volume.

    Step 01's download_prices keeps Close only; R&K's "negligible trading
    volume" filter needs Volume, so this is a parallel implementation
    rather than a call into it. The non-finite / non-positive price guard
    from step 01 is carried over verbatim — it catches Yahoo's corrupted
    split adjustments, which produce literal Inf or negative "prices" that
    dropna() does not see.
    """
    import yfinance as yf

    tickers = sorted({t for t in tickers if t and pd.notna(t)})
    if not tickers:
        return pd.DataFrame(), pd.DataFrame()

    close_parts, vol_parts = [], []
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        log.info("    chunk %d/%d (%d tickers)…",
                 i // chunk_size + 1,
                 (len(tickers) + chunk_size - 1) // chunk_size, len(chunk))
        try:
            df = yf.download(chunk, start=start, end=end, group_by="ticker",
                             auto_adjust=True, threads=True, progress=False,
                             actions=False)
        except Exception as e:
            log.warning("    chunk failed: %s", e)
            continue
        if df is None or df.empty:
            continue

        if isinstance(df.columns, pd.MultiIndex):
            for field, store in (("Close", close_parts), ("Volume", vol_parts)):
                try:
                    sub = df.xs(field, axis=1, level=1, drop_level=True)
                except KeyError:
                    continue
                sub = sub.dropna(axis=1, how="all")
                if not sub.empty:
                    store.append(sub)
        else:
            if "Close" in df.columns:
                close_parts.append(df[["Close"]].rename(columns={"Close": chunk[0]}))
            if "Volume" in df.columns:
                vol_parts.append(df[["Volume"]].rename(columns={"Volume": chunk[0]}))
        time.sleep(1)

    def _combine(parts):
        if not parts:
            return pd.DataFrame()
        c = pd.concat(parts, axis=1)
        return c.loc[:, ~c.columns.duplicated()].dropna(axis=1, how="all")

    closes = _combine(close_parts)
    vols = _combine(vol_parts)

    # Guard inherited from step 01: drop columns holding Inf or <= 0 prices.
    if not closes.empty:
        numeric = closes.select_dtypes(include="number")
        vals = numeric.to_numpy(dtype=float)
        present = ~np.isnan(vals)
        bad = present & (~np.isfinite(vals) | (vals <= 0))
        bad_cols = numeric.columns[bad.any(axis=0)].tolist()
        if bad_cols:
            log.warning("    dropping %d ticker(s) with non-finite/non-positive "
                        "prices (corrupted Yahoo split adjustment): %s",
                        len(bad_cols), ", ".join(map(str, bad_cols[:10])))
            closes = closes.drop(columns=bad_cols)
            vols = vols.drop(columns=[c for c in bad_cols if c in vols.columns])

    return closes, vols


def download_all(countries: list[str], start: str, end: str) -> None:
    """Step 2: download the widest history the drop-out analysis will probe."""
    for country in countries:
        upath = UNIVERSE_DIR / f"{country}_universe.csv"
        if not upath.exists():
            log.warning("%s: no universe file — run --universe first.", country)
            continue
        uni = pd.read_csv(upath)
        tickers = uni["yf_ticker"].dropna().astype(str).tolist()
        log.info("=" * 68)
        log.info("%s — downloading %d tickers, %s to %s", country,
                 len(tickers), start, end)

        closes, vols = download_prices_and_volume(tickers, start, end)
        if closes.empty:
            log.warning("%s: no price data returned.", country)
            continue

        closes.index.name = "Date"
        vols.index.name = "Date"
        closes.to_csv(RAW_DIR / f"{country}_prices.csv")
        vols.to_csv(RAW_DIR / f"{country}_volume.csv")

        sect = (uni.dropna(subset=["yf_ticker"])
                   .set_index("yf_ticker")["sector_rk"]
                   .reindex(closes.columns))
        sect.rename("GICS_Sector").to_frame().to_csv(
            RAW_DIR / f"{country}_sectors.csv", index_label="Symbol")
        log.info("  %d tickers x %d days", closes.shape[1], closes.shape[0])


# ─────────────────────────────────────────────────────────────────────────────
# LOADING RAW PANELS
# ─────────────────────────────────────────────────────────────────────────────


def _read_panel(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.sort_index()


def load_raw(countries: list[str]) -> tuple[dict, dict, dict]:
    prices, volumes, sectors = {}, {}, {}
    for country in countries:
        px = _read_panel(RAW_DIR / f"{country}_prices.csv")
        if px.empty:
            log.warning("%s: no raw prices — run --download first.", country)
            continue
        prices[country] = px
        volumes[country] = _read_panel(RAW_DIR / f"{country}_volume.csv")
        spath = RAW_DIR / f"{country}_sectors.csv"
        if spath.exists():
            s = pd.read_csv(spath).set_index("Symbol")["GICS_Sector"]
            sectors[country] = s
    return prices, volumes, sectors


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — DROP-OUT ANALYSIS (R&K §2)
# ─────────────────────────────────────────────────────────────────────────────


def run_dropout(countries: list[str]) -> None:
    prices, volumes, _ = load_raw(countries)
    if not prices:
        log.error("No raw panels loaded; nothing to analyse.")
        return

    log.info("Running sample-length drop-out analysis "
             "(half-year steps back from %s)…", cfg.SAMPLE_END)
    d = clean.dropout_analysis(prices, volumes, cfg)
    d.to_csv(OUT_DIR / "dropout_analysis.csv", index=False)

    years, reason = clean.suggest_sample_start(d)
    start = (pd.Timestamp(cfg.SAMPLE_END)
             - pd.DateOffset(months=int(round(years * 12)))).date()
    log.info("-" * 68)
    log.info("SUGGESTED SAMPLE: %.1f years, %s to %s", years, start, cfg.SAMPLE_END)
    log.info("REASON: %s", reason)
    log.info("Re-run with:  --build --start %s", start)
    log.info("-" * 68)
    print(d.to_string(index=False))

    (OUT_DIR / "dropout_decision.txt").write_text(
        f"Sample length chosen by the Raddant & Kenett (2021) §2 drop-out rule.\n"
        f"Probed: half-year steps back from {cfg.SAMPLE_END}, "
        f"up to {cfg.DROPOUT_MAX_YEARS} years.\n"
        f"Chosen: {years:.1f} years  ({start} to {cfg.SAMPLE_END})\n"
        f"Reason: {reason}\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax1 = plt.subplots(figsize=(8, 4.5))
        ax1.plot(d["years"], d["n_stocks"], marker="o", lw=1.6, color="#1f4e79")
        ax1.set_xlabel("Length of sample history (years)")
        ax1.set_ylabel("Stocks surviving all filters", color="#1f4e79")
        ax1.tick_params(axis="y", labelcolor="#1f4e79")
        ax2 = ax1.twinx()
        ax2.bar(d["years"], d["lost_vs_prev"].fillna(0), width=0.32,
                alpha=0.35, color="#b02418")
        ax2.set_ylabel("Stocks lost per extra half-year", color="#b02418")
        ax2.tick_params(axis="y", labelcolor="#b02418")
        ax1.axvline(years, ls="--", lw=1.2, color="black")
        ax1.annotate(f"chosen: {years:.1f}y", xy=(years, ax1.get_ylim()[1]),
                     xytext=(4, -12), textcoords="offset points", fontsize=9)
        ax1.set_title("Sample-length drop-out analysis (Raddant & Kenett 2021, §2)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "dropout_analysis.png", dpi=200)
        fig.savefig(OUT_DIR / "dropout_analysis.png", dpi=200)
        plt.close(fig)
        log.info("Figure written to Figures/dropout_analysis.png")
    except Exception as e:
        log.warning("Could not draw the drop-out figure: %s", e)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — CLEAN AND BUILD RETURN PANELS
# ─────────────────────────────────────────────────────────────────────────────


def run_build(countries: list[str], start: str, end: str) -> None:
    prices, volumes, sectors = load_raw(countries)
    if not prices:
        log.error("No raw panels loaded; run --download first.")
        return

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    prices = {c: df.loc[start_ts:end_ts] for c, df in prices.items()}
    volumes = {c: df.loc[start_ts:end_ts] for c, df in volumes.items()}

    # 4a. Calendar: days when both London and New York are open.
    calendar = clean.intersect_calendars(prices, cfg.CALENDAR_ANCHORS,
                                         cfg.CALENDAR_QUORUM)
    log.info("Trading calendar (London AND New York open): %d days, %s to %s",
             len(calendar),
             calendar.min().date() if len(calendar) else "-",
             calendar.max().date() if len(calendar) else "-")
    pd.Series(calendar, name="date").to_csv(
        OUT_DIR / "trading_calendar.csv", index=False)

    # 4b. Stock-level exclusions.
    exclusions = clean.ExclusionLog()
    cleaned: dict[str, pd.DataFrame] = {}
    for country, px in prices.items():
        px = px.reindex(calendar)
        vol = volumes.get(country)
        if vol is not None and not vol.empty:
            vol = vol.reindex(calendar)

        upath = UNIVERSE_DIR / f"{country}_universe.csv"
        caps = None
        if upath.exists():
            u = pd.read_csv(upath).dropna(subset=["yf_ticker"])
            caps = u.set_index("yf_ticker")["market_cap"]

        n0 = px.shape[1]
        kept = clean.apply_rk_filters(px, vol, country, cfg, caps, exclusions)
        kept = clean.drop_twin_stocks(kept, country, cfg, caps, exclusions)
        cleaned[country] = kept
        log.info("%-13s %4d -> %4d stocks kept (%d dropped)",
                 country, n0, kept.shape[1], n0 - kept.shape[1])

    exclusions.to_frame().to_csv(OUT_DIR / "exclusions.csv", index=False)
    summ = exclusions.summary()
    if not summ.empty:
        summ.to_csv(OUT_DIR / "exclusions_summary.csv", index=False)
        log.info("Exclusions by rule:\n%s", summ.to_string(index=False))

    # 4c. Same security appearing in two country panels.
    dups = clean.find_cross_country_duplicates(
        cleaned, cfg.CROSS_COUNTRY_DUP_THRESHOLD)
    dups.to_csv(OUT_DIR / "cross_country_duplicates.csv", index=False)
    if not dups.empty:
        log.warning("%d suspected cross-country duplicate(s) — review "
                    "Data/rk/cross_country_duplicates.csv BEFORE estimating; "
                    "each one manufactures a spurious perfect cross-market "
                    "link.", len(dups))

    # 4d. Return panels.
    daily, weekly, meta = clean.build_panels(cleaned, sectors, calendar, cfg)
    daily.to_csv(OUT_DIR / "returns_daily.csv")
    weekly.to_csv(OUT_DIR / "returns_weekly.csv")
    meta.to_csv(OUT_DIR / "stock_metadata.csv", index=False)

    log.info("=" * 68)
    log.info("FINAL PANEL")
    log.info("  N stocks      : %d", daily.shape[1])
    log.info("  T daily       : %d", daily.shape[0])
    log.info("  T weekly      : %d", weekly.shape[0])
    log.info("  countries     : %d", meta["country"].nunique() if not meta.empty else 0)
    log.info("  R&K reference : N=3828, T=1329 daily, T'=365 weekly")

    windows = clean.rolling_windows(daily.index, cfg.ROLLING_WINDOW,
                                    cfg.ROLLING_OVERLAP, cfg.ROLLING_SCHEME)
    log.info("  rolling windows (%s scheme): %d  [R&K Table 4 had 13]",
             cfg.ROLLING_SCHEME, len(windows))
    pd.DataFrame(windows, columns=["start", "end"]).to_csv(
        OUT_DIR / "rolling_windows.csv", index=False)

    # 4e. R&K Table 1 — stocks by country x sector.
    if not meta.empty:
        t1 = (meta.pivot_table(index="iso", columns="sector",
                               values="id", aggfunc="count")
                  .reindex(columns=cfg.RK_SECTORS)
                  .fillna(0).astype(int))
        t1["Total"] = t1.sum(axis=1)
        order = [cfg.RK_COUNTRIES[c]["iso"] for c in cfg.RK_COUNTRIES
                 if cfg.RK_COUNTRIES[c]["iso"] in t1.index]
        t1 = t1.reindex(order)
        t1.to_csv(OUT_DIR / "table1_replication.csv")
        log.info("Table 1 replication:\n%s", t1.to_string())


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def probe(countries: list[str]) -> None:
    """Confirm each country has a usable constituent source before a
    multi-hour download. China is the one expected to fail on a fresh
    checkout — see CHINA_NOTE in 01_rk_config.py."""
    legacy = _load_legacy()
    rows = []
    for country in countries:
        if country == "China":
            manual = MANUAL_DIR / "China.csv"
            ok = manual.exists() or cfg.CHINA_ISHARES["product_id"] != "VERIFY"
            rows.append({"country": country, "source": cfg.CHINA_SOURCE,
                         "status": "OK" if ok else "NEEDS SETUP",
                         "detail": "" if ok else
                                   "set CHINA_ISHARES['product_id'] or add "
                                   f"{manual}"})
            continue
        conf = legacy.COUNTRY_CONFIG.get(country)
        if conf is None:
            rows.append({"country": country, "source": "-",
                         "status": "MISSING",
                         "detail": "not in 01_scrape_prices.COUNTRY_CONFIG"})
        elif conf.get("product_id") == "VERIFY":
            rows.append({"country": country, "source": conf["ticker"],
                         "status": "NEEDS SETUP",
                         "detail": "product_id is the VERIFY sentinel"})
        else:
            rows.append({"country": country, "source": conf["ticker"],
                         "status": "OK", "detail": conf["slug"]})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    bad = out[out["status"] != "OK"]
    if not bad.empty:
        log.warning("%d market(s) need setup before --universe will work.",
                    len(bad))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="Raddant & Kenett (2021) data replication pipeline.")
    p.add_argument("--probe", action="store_true",
                   help="check that every country has a constituent source")
    p.add_argument("--universe", action="store_true",
                   help="step 1: point-in-time constituents, ranked by mkt cap")
    p.add_argument("--download", action="store_true",
                   help="step 2: download prices and volume")
    p.add_argument("--dropout", action="store_true",
                   help="step 3: R&K sample-length drop-out analysis")
    p.add_argument("--build", action="store_true",
                   help="step 4: clean, intersect calendars, emit returns")
    p.add_argument("--all", action="store_true", help="steps 1-4 in order")
    p.add_argument("--country", nargs="+", default=None,
                   help="restrict to these countries")
    p.add_argument("--start", default=None,
                   help="sample start (default: widest probed history for "
                        "--download, DEFAULT_START for --build)")
    p.add_argument("--end", default=cfg.SAMPLE_END)
    args = p.parse_args(argv)

    countries = args.country or list(cfg.RK_COUNTRIES.keys())
    unknown = [c for c in countries if c not in cfg.RK_COUNTRIES]
    if unknown:
        p.error(f"unknown country/countries: {unknown}. "
                f"Valid: {list(cfg.RK_COUNTRIES)}")

    if not any([args.probe, args.universe, args.download,
                args.dropout, args.build, args.all]):
        p.print_help()
        return

    if args.probe:
        probe(countries)
    if args.universe or args.all:
        build_universe(countries)
    if args.download or args.all:
        # Download the widest history so --dropout has something to probe.
        dl_start = args.start or (
            pd.Timestamp(args.end)
            - pd.DateOffset(years=int(cfg.DROPOUT_MAX_YEARS) + 1)
        ).strftime("%Y-%m-%d")
        download_all(countries, dl_start, args.end)
    if args.dropout or args.all:
        run_dropout(countries)
    if args.build or args.all:
        build_start = args.start
        if build_start is None:
            dec = OUT_DIR / "dropout_decision.txt"
            if dec.exists():
                for line in dec.read_text(encoding="utf-8").splitlines():
                    if line.startswith("Chosen:"):
                        build_start = line.split("(")[1].split(" to ")[0].strip()
                        log.info("Using drop-out-selected start: %s", build_start)
                        break
        build_start = build_start or cfg.DEFAULT_START
        run_build(countries, build_start, args.end)


if __name__ == "__main__":
    main()
