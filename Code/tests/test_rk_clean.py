"""
Unit tests for the Raddant & Kenett (2021) cleaning logic.

Every test builds a synthetic panel where the correct answer is known by
construction, so a filter that silently stops firing is caught. Run with:

    python -m pytest Code/tests/test_rk_clean.py -v

No network, no yfinance, no Yahoo — 01_rk_clean.py is deliberately pure.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parent.parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, CODE_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cfg = _load("rk_config", "01_rk_config.py")
clean = _load("rk_clean", "01_rk_clean.py")


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def dates():
    return pd.bdate_range("2020-01-01", periods=250)


def gbm(dates, seed, start=100.0, sigma=0.015):
    """A well-behaved price series that should survive every filter."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0, sigma, len(dates))
    return pd.Series(start * np.exp(np.cumsum(r)), index=dates)


# ─────────────────────────────────────────────────────────────────────────────
# max_consecutive_missing
# ─────────────────────────────────────────────────────────────────────────────


def test_max_consecutive_missing_none(dates):
    assert clean.max_consecutive_missing(gbm(dates, 1)) == 0


def test_max_consecutive_missing_counts_longest_run(dates):
    s = gbm(dates, 2)
    s.iloc[10:13] = np.nan      # run of 3
    s.iloc[50:57] = np.nan      # run of 7  <- longest
    s.iloc[100:102] = np.nan    # run of 2
    assert clean.max_consecutive_missing(s) == 7


def test_max_consecutive_missing_handles_edges(dates):
    s = gbm(dates, 3)
    s.iloc[:4] = np.nan
    s.iloc[-6:] = np.nan
    assert clean.max_consecutive_missing(s) == 6


def test_max_consecutive_missing_all_nan(dates):
    s = pd.Series(np.nan, index=dates)
    assert clean.max_consecutive_missing(s) == len(dates)


# ─────────────────────────────────────────────────────────────────────────────
# stale_fraction
# ─────────────────────────────────────────────────────────────────────────────


def test_stale_fraction_clean_series_is_near_zero(dates):
    # Only the first diff is NaN, which is not counted as no-movement.
    assert clean.stale_fraction(gbm(dates, 4)) < 0.02


def test_stale_fraction_flat_prices(dates):
    s = pd.Series(50.0, index=dates)
    assert clean.stale_fraction(s) > 0.95


def test_stale_fraction_counts_zero_volume(dates):
    px = gbm(dates, 5)
    vol = pd.Series(1_000_000, index=dates)
    vol.iloc[:60] = 0                       # 60/250 = 24% negligible volume
    frac = clean.stale_fraction(px, vol, negligible_volume=0)
    assert 0.23 < frac < 0.27


def test_stale_fraction_union_not_intersection(dates):
    """R&K's rule is 'no price movement AND/OR negligible volume' — a
    union. Days that are stale for either reason must both count."""
    px = gbm(dates, 6)
    px.iloc[0:20] = px.iloc[0]              # 20 flat days
    vol = pd.Series(1_000_000, index=dates)
    vol.iloc[100:130] = 0                   # 30 disjoint zero-volume days
    frac = clean.stale_fraction(px, vol, 0)
    assert frac > 45 / 250, "union should exceed either component alone"


# ─────────────────────────────────────────────────────────────────────────────
# apply_rk_filters
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def panel(dates):
    """One good stock plus one deliberate violation of each R&K rule."""
    good = gbm(dates, 10)

    halted = gbm(dates, 11)
    halted.iloc[40:56] = np.nan            # 16 > 10 consecutive days

    stale = gbm(dates, 12)
    stale.iloc[:40] = stale.iloc[0]        # 40/250 = 16% > 8% flat

    penny = gbm(dates, 13, start=0.30)     # median well under the USA floor

    sparse = gbm(dates, 14)
    sparse.iloc[::3] = np.nan              # ~33% missing -> under 90% coverage

    px = pd.DataFrame({"GOOD": good, "HALT": halted, "STALE": stale,
                       "PENNY": penny, "SPARSE": sparse})
    vol = pd.DataFrame(1_000_000, index=dates, columns=px.columns)
    return px, vol


def test_filters_keep_the_good_stock(panel):
    px, vol = panel
    kept = clean.apply_rk_filters(px, vol, "USA", cfg)
    assert "GOOD" in kept.columns


def test_filters_drop_each_violation(panel):
    px, vol = panel
    kept = clean.apply_rk_filters(px, vol, "USA", cfg)
    for bad in ("HALT", "STALE", "PENNY", "SPARSE"):
        assert bad not in kept.columns, f"{bad} should have been excluded"
    assert list(kept.columns) == ["GOOD"]


def test_exclusion_log_records_the_right_rule(panel):
    px, vol = panel
    exc = clean.ExclusionLog()
    clean.apply_rk_filters(px, vol, "USA", cfg, exclusions=exc)
    rules = exc.to_frame().set_index("ticker")["rule"].to_dict()
    assert rules["HALT"] == "halt_run"
    assert rules["STALE"] == "stale"
    assert rules["PENNY"] == "penny_price"
    assert rules["SPARSE"] == "coverage"


def test_halt_threshold_is_strictly_greater_than_10(dates):
    """R&K: 'more than 10 days in a row'. Exactly 10 must survive."""
    exactly10 = gbm(dates, 20)
    exactly10.iloc[30:40] = np.nan
    eleven = gbm(dates, 21)
    eleven.iloc[30:41] = np.nan
    px = pd.DataFrame({"TEN": exactly10, "ELEVEN": eleven})
    vol = pd.DataFrame(1_000_000, index=dates, columns=px.columns)
    kept = clean.apply_rk_filters(px, vol, "USA", cfg)
    assert "TEN" in kept.columns
    assert "ELEVEN" not in kept.columns


def test_penny_floor_is_currency_specific(dates):
    """A 300-yen Japanese stock is normal; a 300-pence UK stock is normal;
    a $0.30 US stock is not. The per-market floors must reflect that."""
    jp = pd.DataFrame({"JP": gbm(dates, 30, start=300.0)})
    vol = pd.DataFrame(1_000_000, index=dates, columns=["JP"])
    assert "JP" in clean.apply_rk_filters(jp, vol, "Japan", cfg).columns

    tiny_jp = pd.DataFrame({"JP": gbm(dates, 31, start=40.0)})
    assert "JP" not in clean.apply_rk_filters(tiny_jp, vol, "Japan", cfg).columns

    uk = pd.DataFrame({"UK": gbm(dates, 32, start=300.0)})
    vol_uk = pd.DataFrame(1_000_000, index=dates, columns=["UK"])
    assert "UK" in clean.apply_rk_filters(uk, vol_uk, "UK", cfg).columns


# ─────────────────────────────────────────────────────────────────────────────
# twin stocks
# ─────────────────────────────────────────────────────────────────────────────


def test_twin_stocks_dropped_keeping_larger_cap(dates):
    base = gbm(dates, 40)
    rng = np.random.default_rng(41)
    twin = base * (1 + rng.normal(0, 0.0002, len(dates))).cumprod()
    other = gbm(dates, 42)
    px = pd.DataFrame({"SHELL_A": base, "SHELL_B": twin, "OTHER": other})
    caps = pd.Series({"SHELL_A": 200e9, "SHELL_B": 80e9, "OTHER": 50e9})

    kept = clean.drop_twin_stocks(px, "Netherlands", cfg, caps)
    assert "SHELL_A" in kept.columns, "larger-cap leg should survive"
    assert "SHELL_B" not in kept.columns
    assert "OTHER" in kept.columns


def test_unrelated_stocks_with_shared_trend_are_not_twins(dates):
    """Prices trending together must not be mistaken for the same security
    — this is why the check runs on returns, not on levels."""
    rng = np.random.default_rng(50)
    n = len(dates)
    trend = np.linspace(0, 1.2, n)          # strong shared bull market
    a = pd.Series(100 * np.exp(trend + np.cumsum(rng.normal(0, 0.012, n))),
                  index=dates)
    b = pd.Series(100 * np.exp(trend + np.cumsum(rng.normal(0, 0.012, n))),
                  index=dates)
    px = pd.DataFrame({"A": a, "B": b})
    # Levels look almost identical...
    assert px["A"].corr(px["B"]) > 0.9
    # ...but the returns that drive the twin test are near-independent.
    assert abs(np.log(px["A"]).diff().corr(np.log(px["B"]).diff())) < 0.3
    kept = clean.drop_twin_stocks(px, "USA", cfg)
    assert set(kept.columns) == {"A", "B"}


# ─────────────────────────────────────────────────────────────────────────────
# calendar
# ─────────────────────────────────────────────────────────────────────────────


def test_infer_trading_days_uses_quorum():
    idx = pd.bdate_range("2020-01-01", periods=10)
    px = pd.DataFrame(100.0, index=idx, columns=["A", "B", "C", "D"])
    px.iloc[3] = np.nan                     # 0% coverage -> holiday
    px.iloc[5, :3] = np.nan                 # 25% coverage -> below quorum
    days = clean.infer_trading_days(px, quorum=0.5)
    assert idx[3] not in days
    assert idx[5] not in days
    assert len(days) == 8


def test_intersect_calendars_takes_london_and_new_york():
    idx = pd.bdate_range("2020-01-01", periods=20)
    uk = pd.DataFrame(100.0, index=idx, columns=["U1", "U2"])
    us = pd.DataFrame(100.0, index=idx, columns=["A1", "A2"])
    uk.iloc[4] = np.nan                     # UK bank holiday
    us.iloc[9] = np.nan                     # US holiday (July 4 etc.)
    jp = pd.DataFrame(100.0, index=idx, columns=["J1"])
    jp.iloc[14] = np.nan                    # Japanese holiday: irrelevant

    cal = clean.intersect_calendars({"UK": uk, "USA": us, "Japan": jp},
                                    ["UK", "USA"], 0.5)
    assert idx[4] not in cal
    assert idx[9] not in cal
    assert idx[14] in cal, "only London and NY define the calendar"
    assert len(cal) == 18


def test_intersect_calendars_survives_missing_anchor():
    idx = pd.bdate_range("2020-01-01", periods=10)
    us = pd.DataFrame(100.0, index=idx, columns=["A"])
    cal = clean.intersect_calendars({"USA": us}, ["UK", "USA"], 0.5)
    assert len(cal) == 10


# ─────────────────────────────────────────────────────────────────────────────
# returns
# ─────────────────────────────────────────────────────────────────────────────


def test_log_returns_are_correct(dates):
    px = pd.DataFrame({"A": gbm(dates, 60)})
    r = clean.log_returns(px)
    expected = np.log(px["A"].iloc[5]) - np.log(px["A"].iloc[4])
    assert r["A"].iloc[4] == pytest.approx(expected)
    assert len(r) == len(px) - 1


def test_weekly_returns_aggregate_correctly():
    idx = pd.bdate_range("2020-01-06", periods=20)   # 4 clean Mon-Fri weeks
    px = pd.DataFrame({"A": np.arange(100.0, 120.0)}, index=idx)
    w = clean.weekly_log_returns(px, "W-WED")
    assert len(w) < len(px) / 3
    assert w["A"].notna().all()


def test_weekly_return_equals_sum_of_daily_within_week():
    idx = pd.bdate_range("2020-01-06", periods=15)
    rng = np.random.default_rng(70)
    px = pd.DataFrame(
        {"A": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 15)))}, index=idx)
    daily = clean.log_returns(px)
    weekly = clean.weekly_log_returns(px, "W-WED")
    # A weekly log return is by construction the sum of the daily log
    # returns it spans. Check the first fully-covered week.
    wk_end = weekly.index[1]
    wk_start = weekly.index[0]
    span = daily.loc[(daily.index > wk_start) & (daily.index <= wk_end), "A"].sum()
    assert weekly["A"].iloc[1] == pytest.approx(span, abs=1e-9)


def test_non_positive_prices_do_not_produce_inf(dates):
    px = pd.DataFrame({"A": gbm(dates, 80)})
    px.iloc[10, 0] = 0.0
    px.iloc[20, 0] = -5.0
    r = clean.log_returns(px)
    assert np.isfinite(r["A"].dropna()).all()


# ─────────────────────────────────────────────────────────────────────────────
# panels and metadata
# ─────────────────────────────────────────────────────────────────────────────


def test_build_panels_namespaces_columns_and_carries_sectors(dates):
    us = pd.DataFrame({"AAPL": gbm(dates, 90), "XOM": gbm(dates, 91)})
    jp = pd.DataFrame({"7203.T": gbm(dates, 92)})
    sectors = {"USA": pd.Series({"AAPL": "Information Technology",
                                 "XOM": "Energy"}),
               "Japan": pd.Series({"7203.T": "Consumer Discretionary"})}
    daily, weekly, meta = clean.build_panels(
        {"USA": us, "Japan": jp}, sectors, pd.DatetimeIndex(dates), cfg)

    assert "USA|AAPL" in daily.columns
    assert "JPN|7203.T" in daily.columns
    assert set(meta["iso"]) == {"USA", "JPN"}
    assert meta.set_index("id").loc["USA|XOM", "sector"] == "Energy"
    assert not weekly.empty


def test_shared_ticker_across_countries_does_not_collide(dates):
    """UK 'CCL' and US 'CCL' are different companies; namespacing by ISO is
    what stops one overwriting the other."""
    uk = pd.DataFrame({"CCL": gbm(dates, 100)})
    us = pd.DataFrame({"CCL": gbm(dates, 101)})
    daily, _, meta = clean.build_panels(
        {"UK": uk, "USA": us}, {}, pd.DatetimeIndex(dates), cfg)
    assert "GBR|CCL" in daily.columns and "USA|CCL" in daily.columns
    assert daily.shape[1] == 2
    assert len(meta) == 2


# ─────────────────────────────────────────────────────────────────────────────
# cross-country duplicates
# ─────────────────────────────────────────────────────────────────────────────


def test_cross_country_duplicate_detected(dates):
    """The documented CCL / CNP / NXPI failure mode: an identical series
    landing in two country panels."""
    series = gbm(dates, 110)
    uk = pd.DataFrame({"CCL": series, "BP": gbm(dates, 111)})
    us = pd.DataFrame({"CCL": series.copy(), "AAPL": gbm(dates, 112)})
    dups = clean.find_cross_country_duplicates({"UK": uk, "USA": us}, 0.999)
    assert len(dups) == 1
    assert set(dups.iloc[0][["ticker_a", "ticker_b"]]) == {"CCL"}


def test_distinct_companies_sharing_a_ticker_are_not_flagged(dates):
    uk = pd.DataFrame({"CCL": gbm(dates, 120)})
    us = pd.DataFrame({"CCL": gbm(dates, 121)})
    dups = clean.find_cross_country_duplicates({"UK": uk, "USA": us}, 0.999)
    assert dups.empty


# ─────────────────────────────────────────────────────────────────────────────
# sectors
# ─────────────────────────────────────────────────────────────────────────────


def test_sector_normalisation_and_rk10_folding():
    assert clean.normalise_sector("Financials", cfg) == "Financials"
    assert clean.normalise_sector("  HEALTHCARE ", cfg) == "Health Care"
    assert clean.normalise_sector("Consumer Cyclical", cfg) == "Consumer Discretionary"
    # D4: post-2016 GICS sectors fold back into R&K's ten.
    assert clean.normalise_sector("Real Estate", cfg) == "Financials"
    assert (clean.normalise_sector("Communication Services", cfg)
            == "Telecommunication Services")
    assert clean.normalise_sector("Nonsense Sector", cfg) is None
    assert clean.normalise_sector(None, cfg) is None


def test_rk10_sector_list_matches_paper_table1():
    assert len(cfg.RK_SECTORS) == 10
    assert cfg.RK_SECTORS[0] == "Energy"
    assert "Real Estate" not in cfg.RK_SECTORS
    assert "Telecommunication Services" in cfg.RK_SECTORS


# ─────────────────────────────────────────────────────────────────────────────
# drop-out analysis
# ─────────────────────────────────────────────────────────────────────────────


def test_dropout_analysis_trends_down_with_history_length():
    """Longer history means fewer survivors.

    NOT asserted as strictly monotone, and that is deliberate: the
    coverage and staleness filters are FRACTIONS of the window, so a stock
    with a short patch of bad data can fail a two-year window and pass a
    five-year one, in which the same patch is a smaller share. Small
    upticks are therefore expected. What must hold is the overall
    direction and a large net loss once the window predates most listings.
    """
    idx = pd.bdate_range("2012-01-01", "2024-12-31")
    rng = np.random.default_rng(200)
    cols = {}
    for i in range(40):
        s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.015, len(idx)))),
                      index=idx)
        # Stagger IPO dates so older windows progressively lose names.
        ipo = rng.integers(0, len(idx) - 400)
        s.iloc[:ipo] = np.nan
        cols[f"S{i}"] = s
    px = pd.DataFrame(cols)
    vol = pd.DataFrame(1_000_000, index=idx, columns=px.columns)

    d = clean.dropout_analysis({"USA": px}, {"USA": vol}, cfg, end="2024-12-31")
    counts = d["n_stocks"].to_numpy()
    assert counts[-1] < counts[0], "long histories must retain fewer stocks"
    # No single half-year step may ADD a meaningful number of stocks.
    assert np.diff(counts).max() <= 2, "survivor count should not jump upward"
    assert d["years"].iloc[0] == cfg.DROPOUT_STEP_YRS
    assert d["years"].iloc[-1] == pytest.approx(cfg.DROPOUT_MAX_YEARS)


def test_suggest_sample_start_finds_the_jump():
    d = pd.DataFrame({
        "years": [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0],
        "lost_vs_prev": [5, 4, 6, 5, 5, 60, 55],
    })
    years, reason = clean.suggest_sample_start(d, min_years=5.0)
    assert years == pytest.approx(7.0), "should stop just before the 7.5y jump"
    assert "jumped" in reason


def test_suggest_sample_start_handles_smooth_attrition():
    d = pd.DataFrame({"years": [5.0, 5.5, 6.0, 6.5],
                      "lost_vs_prev": [5, 5, 5, 5]})
    years, reason = clean.suggest_sample_start(d, min_years=5.0)
    assert years == 6.5
    assert "no step exceeded" in reason


# ─────────────────────────────────────────────────────────────────────────────
# rolling windows
# ─────────────────────────────────────────────────────────────────────────────


def test_calendar_scheme_reproduces_rk_table4():
    """R&K Table 4 lists 13 windows over 1 Jul 2006 - 30 Jun 2013, each a
    12-month span stepping 6 months: Jul06-Jun07 ... Jul12-Jun13."""
    idx = pd.bdate_range("2006-07-01", "2013-06-30")
    w = clean.rolling_windows(idx, scheme="calendar")
    assert len(w) == 13, f"Table 4 has 13 windows, got {len(w)}"
    assert w[0][0].date().isoformat().startswith("2006-07")
    assert w[-1][1].date().isoformat().startswith("2013-06")
    # Each window spans about a year.
    for s, e in w:
        assert 320 <= (e - s).days <= 370
    # Consecutive windows start about six months apart.
    for (s1, _), (s2, _) in zip(w, w[1:]):
        assert 150 <= (s2 - s1).days <= 200


def test_trading_scheme_applies_the_literal_text():
    """The §5 prose (190 trading days, 95-day step) is also available, and
    demonstrably yields 12 windows over T=1329 rather than the 13 the same
    sentence claims — which is the inconsistency documented in the code."""
    idx = pd.bdate_range("2006-07-01", periods=1329)
    w = clean.rolling_windows(idx, 190, 95, scheme="trading")
    assert len(w) == 12
    starts = [idx.get_loc(s) for s, _ in w]
    assert all(b - a == 95 for a, b in zip(starts, starts[1:]))
    for s, e in w:
        assert idx.get_loc(e) - idx.get_loc(s) == 189


def test_rolling_windows_empty_when_history_too_short():
    idx = pd.bdate_range("2020-01-01", periods=100)
    assert clean.rolling_windows(idx, 190, 95, scheme="trading") == []
    assert clean.rolling_windows(idx, scheme="calendar") == []


def test_rolling_windows_rejects_unknown_scheme():
    idx = pd.bdate_range("2020-01-01", periods=300)
    with pytest.raises(ValueError):
        clean.rolling_windows(idx, scheme="nonsense")


# ─────────────────────────────────────────────────────────────────────────────
# config sanity
# ─────────────────────────────────────────────────────────────────────────────


def test_config_has_the_fifteen_rk_markets():
    assert len(cfg.RK_COUNTRIES) == 15
    isos = {v["iso"] for v in cfg.RK_COUNTRIES.values()}
    assert isos == {"AUS", "BRA", "CHN", "ESP", "FRA", "GBR", "HKG", "IND",
                    "JPN", "KOR", "NLD", "SGP", "USA", "CAN", "GER"}


def test_every_country_has_a_penny_floor():
    missing = set(cfg.RK_COUNTRIES) - set(cfg.PENNY_PRICE_FLOOR)
    assert not missing, f"no penny-stock floor defined for {missing}"


def test_rk_thresholds_match_the_paper():
    assert cfg.MAX_CONSECUTIVE_HALT_DAYS == 10
    assert cfg.MAX_STALE_FRACTION == 0.08
    assert cfg.ROLLING_WINDOW == 190
    assert cfg.ROLLING_OVERLAP == 95
    assert cfg.ROLLING_SCHEME in ("calendar", "trading")
    assert cfg.CALENDAR_ANCHORS == ["UK", "USA"]
