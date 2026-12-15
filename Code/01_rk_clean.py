"""
RADDANT & KENETT (2021) DATA REPLICATION — CLEANING & RETURN CONSTRUCTION
==========================================================================
Author: Daan Gouwy · MSc Thesis · TU Eindhoven / JADS
Created: August 2026

Pure, network-free logic. Every function here takes DataFrames in and
gives DataFrames out, so the whole module is unit-testable offline
(see  Code/tests/test_rk_clean.py).  All Yahoo / iShares / Wayback
traffic lives in 01_rk_data_pipeline.py instead.

Implements paper §2 footnote 1 (exclusions), §2 (calendar intersection and
the sample-length drop-out analysis) and §2/§3 (daily vs weekly returns).
See 01_rk_config.py for every threshold and for the list of deliberate
deviations from the published procedure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# EXCLUSION BOOKKEEPING
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ExclusionLog:
    """Accumulates every drop decision so the data appendix can report
    exactly how many stocks each R&K filter removed, per country."""

    rows: list[dict] = field(default_factory=list)

    def drop(self, country: str, ticker: str, rule: str, detail: str = "") -> None:
        self.rows.append({"country": country, "ticker": ticker,
                          "rule": rule, "detail": detail})

    def to_frame(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=["country", "ticker", "rule", "detail"])
        return pd.DataFrame(self.rows)

    def summary(self) -> pd.DataFrame:
        """Counts by country x rule — this is the table for the appendix."""
        df = self.to_frame()
        if df.empty:
            return df
        return (df.groupby(["country", "rule"]).size()
                  .unstack(fill_value=0)
                  .assign(total=lambda d: d.sum(axis=1))
                  .reset_index())


# ─────────────────────────────────────────────────────────────────────────────
# TRADING CALENDAR — R&K §2
# ─────────────────────────────────────────────────────────────────────────────


def infer_trading_days(prices: pd.DataFrame, quorum: float = 0.50) -> pd.DatetimeIndex:
    """Dates on which this market was open, inferred from the data itself.

    A date is a trading day when at least `quorum` of the market's stocks
    report a price. Deriving it from the panel rather than from an
    exchange-holiday package keeps the pipeline dependency-free and, more
    importantly, means the calendar reflects what is actually IN the data
    rather than what should theoretically be there.
    """
    if prices.empty or prices.shape[1] == 0:
        return pd.DatetimeIndex([])
    coverage = prices.notna().sum(axis=1) / prices.shape[1]
    return pd.DatetimeIndex(coverage.index[coverage >= quorum]).sort_values()


def intersect_calendars(panels: dict[str, pd.DataFrame],
                        anchors: list[str],
                        quorum: float = 0.50) -> pd.DatetimeIndex:
    """R&K: keep only days when London AND New York are both open.

    `panels` maps country -> price DataFrame (dates x tickers).
    Anchors missing from `panels` are skipped with a warning rather than
    silently producing an empty calendar.
    """
    cal: pd.DatetimeIndex | None = None
    for anchor in anchors:
        if anchor not in panels or panels[anchor].empty:
            log.warning("Calendar anchor %r missing or empty — skipped.", anchor)
            continue
        days = infer_trading_days(panels[anchor], quorum)
        cal = days if cal is None else cal.intersection(days)
    if cal is None:
        log.error("No calendar anchors available; falling back to the union "
                  "of all dates present. Cross-market results will be biased "
                  "by non-synchronous holidays.")
        idx: pd.DatetimeIndex | None = None
        for df in panels.values():
            idx = df.index if idx is None else idx.union(df.index)
        return pd.DatetimeIndex(idx if idx is not None else [])
    return cal.sort_values()


# ─────────────────────────────────────────────────────────────────────────────
# R&K EXCLUSION FILTERS — paper footnote 1
# ─────────────────────────────────────────────────────────────────────────────


def max_consecutive_missing(series: pd.Series) -> int:
    """Longest run of consecutive NaNs — R&K's 'exempt from trading for
    more than 10 days in a row'."""
    isna = series.isna().to_numpy()
    if not isna.any():
        return 0
    # Run-length encode the boolean mask.
    idx = np.flatnonzero(np.diff(np.concatenate(([0], isna.view(np.int8), [0]))))
    return int((idx[1::2] - idx[::2]).max())


def stale_fraction(price: pd.Series,
                   volume: pd.Series | None = None,
                   negligible_volume: float = 0) -> float:
    """Fraction of trading days with no price movement and/or negligible
    volume.

    R&K's wording is "no price movement AND/OR negligible trading volume",
    i.e. a union: a day is stale if EITHER condition holds. Missing days
    count as stale, because a day the stock did not trade is exactly the
    situation the filter targets.
    """
    n = len(price)
    if n == 0:
        return 1.0
    no_move = price.diff() == 0
    no_move = no_move.fillna(False) | price.isna()
    if volume is not None:
        vol = volume.reindex(price.index)
        thin = (vol <= negligible_volume) | vol.isna()
        stale = no_move | thin
    else:
        stale = no_move
    return float(stale.sum()) / n


def apply_rk_filters(prices: pd.DataFrame,
                     volumes: pd.DataFrame | None,
                     country: str,
                     cfg,
                     market_caps: pd.Series | None = None,
                     exclusions: ExclusionLog | None = None
                     ) -> pd.DataFrame:
    """Apply every stock-level R&K exclusion to one country's panel.

    Returns the surviving columns. `cfg` is the 01_rk_config module.
    """
    exclusions = exclusions if exclusions is not None else ExclusionLog()
    keep: list[str] = []
    n_days = len(prices)
    penny_floor = cfg.PENNY_PRICE_FLOOR.get(country)

    for ticker in prices.columns:
        px = prices[ticker]

        # (0) Coverage — a column too sparse to fit a GARCH on.
        coverage = px.notna().sum() / n_days if n_days else 0.0
        if coverage < cfg.MIN_COVERAGE_FRACTION:
            exclusions.drop(country, ticker, "coverage",
                            f"{coverage:.1%} of {n_days} days")
            continue

        # (1) Halted for more than 10 consecutive days.
        run = max_consecutive_missing(px)
        if run > cfg.MAX_CONSECUTIVE_HALT_DAYS:
            exclusions.drop(country, ticker, "halt_run", f"{run} days")
            continue

        # (2) No price movement and/or negligible volume on >8% of days.
        vol = volumes[ticker] if (volumes is not None
                                  and ticker in volumes.columns) else None
        stale = stale_fraction(px, vol, cfg.NEGLIGIBLE_VOLUME)
        if stale > cfg.MAX_STALE_FRACTION:
            exclusions.drop(country, ticker, "stale", f"{stale:.1%}")
            continue

        # (3) Penny-stock behaviour, by median local-currency price...
        if penny_floor is not None:
            med = float(px.median(skipna=True))
            if np.isfinite(med) and med < penny_floor:
                exclusions.drop(country, ticker, "penny_price",
                                f"median {med:.2f} < {penny_floor}")
                continue
        # ...or by market capitalisation.
        if (cfg.PENNY_MIN_MARKET_CAP is not None
                and market_caps is not None
                and ticker in market_caps.index):
            mc = market_caps.get(ticker)
            if pd.notna(mc) and mc < cfg.PENNY_MIN_MARKET_CAP:
                exclusions.drop(country, ticker, "penny_mktcap", f"{mc:,.0f}")
                continue

        keep.append(ticker)

    return prices[keep]


def drop_twin_stocks(prices: pd.DataFrame,
                     country: str,
                     cfg,
                     market_caps: pd.Series | None = None,
                     exclusions: ExclusionLog | None = None) -> pd.DataFrame:
    """Remove twin / dual-class listings within one market.

    R&K say only "twin stocks were removed". Operationalised here as:
    within a country, any pair of stocks whose DAILY LOG RETURNS correlate
    above TWIN_CORR_THRESHOLD is one economic security listed twice; keep
    the leg with the larger market cap (or, absent caps, the one with more
    observations).

    Working on returns rather than prices matters — two unrelated stocks
    can have highly correlated price LEVELS through a shared trend while
    their returns are nearly independent.
    """
    exclusions = exclusions if exclusions is not None else ExclusionLog()
    if prices.shape[1] < 2:
        return prices

    rets = np.log(prices).diff()
    corr = rets.corr(min_periods=60)
    cols = list(prices.columns)
    dropped: set[str] = set()

    # Upper triangle only, so each pair is considered once.
    for i, a in enumerate(cols):
        if a in dropped:
            continue
        for b in cols[i + 1:]:
            if b in dropped:
                continue
            c = corr.loc[a, b]
            if pd.isna(c) or c < cfg.TWIN_CORR_THRESHOLD:
                continue
            # Decide which leg survives.
            if market_caps is not None and a in market_caps.index and b in market_caps.index:
                loser = b if (market_caps.get(a, 0) or 0) >= (market_caps.get(b, 0) or 0) else a
            else:
                loser = b if prices[a].notna().sum() >= prices[b].notna().sum() else a
            winner = a if loser == b else b
            dropped.add(loser)
            exclusions.drop(country, loser, "twin",
                            f"rho={c:.3f} with {winner}")

    return prices[[c for c in cols if c not in dropped]]


def find_cross_country_duplicates(panels: dict[str, pd.DataFrame],
                                  threshold: float = 0.999) -> pd.DataFrame:
    """Detect the same security appearing in two different country panels.

    This is the CCL / CNP / NXPI failure mode already documented in
    01_scrape_prices.py: a bare ticker resolving to a US listing and
    landing in both the local and the USA panel. In a cross-country
    network this manufactures a spurious perfect link between markets, so
    it has to be caught before estimation rather than explained away
    afterwards.

    Returns one row per suspect pair; nothing is dropped automatically,
    because which leg to keep is a judgement call.
    """
    tagged = {}
    for country, df in panels.items():
        if df.empty:
            continue
        r = np.log(df).diff()
        r.columns = pd.MultiIndex.from_product([[country], r.columns])
        tagged[country] = r
    if len(tagged) < 2:
        return pd.DataFrame(columns=["country_a", "ticker_a",
                                     "country_b", "ticker_b", "corr"])

    allr = pd.concat(tagged.values(), axis=1)
    # Identical ticker strings across panels are the cheap, certain case.
    hits: list[dict] = []
    by_ticker: dict[str, list[tuple[str, str]]] = {}
    for country, ticker in allr.columns:
        by_ticker.setdefault(str(ticker), []).append((country, ticker))
    for ticker, locs in by_ticker.items():
        if len(locs) < 2:
            continue
        for i in range(len(locs)):
            for j in range(i + 1, len(locs)):
                ca, ta = locs[i]
                cb, tb = locs[j]
                c = allr[(ca, ta)].corr(allr[(cb, tb)])
                hits.append({"country_a": ca, "ticker_a": ta,
                             "country_b": cb, "ticker_b": tb,
                             "corr": c, "reason": "identical_ticker"})

    out = pd.DataFrame(hits)
    if out.empty:
        return pd.DataFrame(columns=["country_a", "ticker_a",
                                     "country_b", "ticker_b", "corr", "reason"])
    return out[out["corr"].fillna(0) >= threshold].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# SECTORS — R&K's ten-sector grid
# ─────────────────────────────────────────────────────────────────────────────


def normalise_sector(raw: str, cfg) -> str | None:
    """Map any vendor sector spelling onto R&K's ten GICS sectors."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    key = str(raw).strip().lower()
    name = cfg.SECTOR_ALIASES.get(key)
    if name is None:
        return None
    if cfg.GICS_SCHEME == "rk10":
        name = cfg.GICS11_TO_RK10.get(name, name)
    return name


# ─────────────────────────────────────────────────────────────────────────────
# SAMPLE-LENGTH DROP-OUT ANALYSIS — R&K §2
# ─────────────────────────────────────────────────────────────────────────────


def dropout_analysis(panels: dict[str, pd.DataFrame],
                     volumes: dict[str, pd.DataFrame],
                     cfg,
                     end: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Replicate R&K's sample-length choice.

    "we analyzed how many stocks we would loose from our sample for every
     half years of sample time extension. We found that in our case the
     number of drop-outs increased significantly after 7 years."

    For each candidate history length (half-year steps back from `end`),
    re-apply the full stock-level filter set and count survivors. The
    output is the attrition curve; the sample start is then set where the
    marginal loss per extra half-year jumps.

    Returns columns:
        years, start, end, n_days, n_stocks, lost_vs_prev, pct_lost_vs_prev
    """
    end_ts = pd.Timestamp(end or cfg.SAMPLE_END)
    steps = int(cfg.DROPOUT_MAX_YEARS / cfg.DROPOUT_STEP_YRS)
    rows: list[dict] = []
    prev_n: int | None = None

    for k in range(1, steps + 1):
        years = k * cfg.DROPOUT_STEP_YRS
        start_ts = end_ts - pd.DateOffset(months=int(round(years * 12)))

        n_stocks = 0
        n_days = 0
        for country, px in panels.items():
            sub = px.loc[(px.index >= start_ts) & (px.index <= end_ts)]
            if sub.empty:
                continue
            n_days = max(n_days, len(sub))
            vol = volumes.get(country)
            if vol is not None:
                vol = vol.loc[(vol.index >= start_ts) & (vol.index <= end_ts)]
            kept = apply_rk_filters(sub, vol, country, cfg,
                                    exclusions=ExclusionLog())
            n_stocks += kept.shape[1]

        lost = None if prev_n is None else prev_n - n_stocks
        pct = None if (prev_n in (None, 0)) else (prev_n - n_stocks) / prev_n
        rows.append({"years": years,
                     "start": start_ts.date(), "end": end_ts.date(),
                     "n_days": n_days, "n_stocks": n_stocks,
                     "lost_vs_prev": lost, "pct_lost_vs_prev": pct})
        prev_n = n_stocks

    return pd.DataFrame(rows)


def suggest_sample_start(dropout: pd.DataFrame,
                         min_years: float = 5.0) -> tuple[float, str]:
    """Pick the sample length from the attrition curve.

    Rule: extend the history while the marginal loss per additional
    half-year stays below the median marginal loss; stop at the first
    half-year step whose loss exceeds TWICE that median. This is a
    concrete reading of R&K's "increased significantly", and it is applied
    before any network is estimated, so it cannot be tuned on results.
    """
    d = dropout.dropna(subset=["lost_vs_prev"]).copy()
    d = d[d["years"] >= min_years]
    if d.empty:
        return (min_years, "insufficient drop-out data; fell back to min_years")
    med = d["lost_vs_prev"].median()
    breach = d[d["lost_vs_prev"] > 2 * med]
    if breach.empty:
        chosen = float(d["years"].max())
        return (chosen, f"no step exceeded 2x the median loss ({med:.0f}); "
                        f"took the longest probed history")
    row = breach.iloc[0]
    chosen = float(row["years"]) - 0.5   # stop BEFORE the jump
    return (max(chosen, min_years),
            f"attrition jumped to {row['lost_vs_prev']:.0f} stocks at "
            f"{row['years']:.1f}y vs median {med:.0f}; sample set to "
            f"{max(chosen, min_years):.1f}y")


# ─────────────────────────────────────────────────────────────────────────────
# RETURNS — R&K §2 / §3
# ─────────────────────────────────────────────────────────────────────────────


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns, r_t = log(p_t) - log(p_{t-1})."""
    px = prices.where(prices > 0)
    return np.log(px).diff().iloc[1:]


def weekly_log_returns(prices: pd.DataFrame, anchor: str = "W-WED") -> pd.DataFrame:
    """Weekly log returns from the last observed close in each week.

    R&K compute weekly returns for the long-run/static analysis because
    daily data under-represents comovement between markets that never
    trade at the same time (§2). Aggregating prices first and then
    differencing (rather than summing daily returns) keeps weeks with a
    missing day intact.
    """
    px = prices.where(prices > 0)
    wk = px.resample(anchor).last()
    return np.log(wk).diff().iloc[1:]


def build_panels(prices_by_country: dict[str, pd.DataFrame],
                 sectors_by_country: dict[str, pd.Series],
                 calendar: pd.DatetimeIndex,
                 cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble the final wide return panels plus stock metadata.

    Columns are namespaced as "<ISO>|<ticker>" so the downstream network
    code can recover country and sector from the column label alone and
    two markets can never collide on a shared ticker string.

    Returns (daily_returns, weekly_returns, metadata).
    """
    daily_parts, weekly_parts, meta_rows = [], [], []

    for country, px in prices_by_country.items():
        if px.empty:
            continue
        iso = cfg.RK_COUNTRIES[country]["iso"]
        px = px.reindex(calendar)
        # Bridge single missing days so one holiday does not void a return.
        px = px.ffill(limit=1)

        d = log_returns(px)
        w = weekly_log_returns(px, cfg.WEEKLY_ANCHOR)
        rename = {t: f"{iso}|{t}" for t in px.columns}
        daily_parts.append(d.rename(columns=rename))
        weekly_parts.append(w.rename(columns=rename))

        sectors = sectors_by_country.get(country, pd.Series(dtype=object))
        for t in px.columns:
            meta_rows.append({
                "id": f"{iso}|{t}", "ticker": t, "country": country,
                "iso": iso, "sector": sectors.get(t),
                "n_obs": int(px[t].notna().sum()),
            })

    daily = pd.concat(daily_parts, axis=1) if daily_parts else pd.DataFrame()
    weekly = pd.concat(weekly_parts, axis=1) if weekly_parts else pd.DataFrame()
    meta = pd.DataFrame(meta_rows)
    return daily, weekly, meta


def rolling_windows(index: pd.DatetimeIndex,
                    window: int = 190,
                    overlap: int = 95,
                    scheme: str = "calendar"
                    ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Rolling estimation windows.

    NOTE — AN INCONSISTENCY IN THE PUBLISHED PAPER.
    R&K §5 says: "a rolling window approach that uses 190 days of data in
    13 time steps with a 95-day overlap." But their Table 4 lists the 13
    windows explicitly, and they are TWELVE-MONTH spans stepping SIX
    months: Jul06-Jun07, Jan07-Dec07, Jul07-Jun08, ..., Jul12-Jun13.
    Those two descriptions cannot both be true. With T = 1,329 trading
    days, 190-day windows at a 95-day step yield 12 windows, not 13;
    12-month windows at a 6-month step over seven years yield exactly 13,
    matching Table 4 row for row.

    So the window labels in Table 4 are taken as authoritative and the
    "190/95" figures are treated as an approximate description of them
    (190 trading days ~= 9 months, 95 ~= 4.5 months; both are roughly, but
    not exactly, the 12-month/6-month geometry actually reported).

      scheme="calendar" (default) reproduces Table 4: a 12-month window
        stepping 6 months, anchored to the start of the sample.
      scheme="trading" applies the literal §5 text: `window` trading days
        stepping `window - overlap` trading days.

    Either way, state in the thesis which one was used.
    """
    out: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if len(index) == 0:
        return out

    if scheme == "trading":
        step = window - overlap
        i = 0
        while i + window <= len(index):
            out.append((index[i], index[i + window - 1]))
            i += step
        return out

    if scheme != "calendar":
        raise ValueError(f"unknown scheme {scheme!r}; use 'calendar' or 'trading'")

    # Table 4 geometry: 12-month windows, 6-month steps. Worked out on
    # MONTH periods rather than on raw dates, so that a window is included
    # iff its twelve calendar months are all covered by the sample —
    # otherwise whether the last window survives depends on which weekday
    # the sample happens to end on.
    m0 = index[0].to_period("M")
    m_last = index[-1].to_period("M")
    k = 0
    while True:
        m_start = m0 + 6 * k
        m_end = m_start + 11
        if m_end > m_last:
            break
        lo_ts = m_start.to_timestamp(how="start")
        hi_ts = m_end.to_timestamp(how="end").normalize()
        lo_pos = index.searchsorted(lo_ts, side="left")
        hi_pos = index.searchsorted(hi_ts, side="right") - 1
        if lo_pos <= hi_pos < len(index):
            out.append((index[lo_pos], index[hi_pos]))
        k += 1
    return out
