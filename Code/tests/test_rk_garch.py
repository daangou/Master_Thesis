"""
Tests for the R&K §3.1 GARCH filter.

The important ones simulate data from a KNOWN GARCH process, so the fitted
parameters and the behaviour of the filter can be checked against the truth
rather than against themselves.

    python -m pytest Code/tests/test_rk_garch.py -v
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
pytest.importorskip("arch", reason="the `arch` package is required")


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, CODE_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


g = _load("rk_garch", "02_rk_garch_filter.py")


# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION
# ─────────────────────────────────────────────────────────────────────────────


def simulate_garch(n=2000, omega=2e-6, alpha=0.08, beta=0.90, seed=0):
    """Simulate a GARCH(1,1) with Gaussian innovations.

    Persistence alpha+beta = 0.98 is typical of daily equity returns.
    Returns (r, sigma) so tests can compare against the TRUE h_t.
    """
    rng = np.random.default_rng(seed)
    burn = 500
    N = n + burn
    h = np.empty(N)
    e = np.empty(N)
    h[0] = omega / max(1 - alpha - beta, 1e-6)
    for t in range(N):
        if t > 0:
            h[t] = omega + alpha * e[t - 1] ** 2 + beta * h[t - 1]
        e[t] = rng.normal(0, np.sqrt(h[t]))
    idx = pd.bdate_range("2010-01-01", periods=n)
    return (pd.Series(e[burn:], index=idx, name="SIM"),
            pd.Series(np.sqrt(h[burn:]), index=idx, name="SIM"))


@pytest.fixture(scope="module")
def sim():
    return simulate_garch()


# ─────────────────────────────────────────────────────────────────────────────
# PARAMETER RECOVERY
# ─────────────────────────────────────────────────────────────────────────────


def test_recovers_known_garch_parameters(sim):
    r, _ = sim
    _, d = g.fit_garch_series(r, dist="normal")
    assert d["status"] == "ok"
    assert d["converged"]
    assert d["alpha"] == pytest.approx(0.08, abs=0.05)
    assert d["beta"] == pytest.approx(0.90, abs=0.06)
    assert d["persistence"] == pytest.approx(0.98, abs=0.03)


def test_omega_is_rescaled_back_to_input_units(sim):
    """Estimation runs on returns x100 for conditioning; the reported omega
    must be in the units of the INPUT series, not the rescaled one."""
    r, _ = sim
    _, d = g.fit_garch_series(r, dist="normal")
    # True omega is 2e-6. Unrescaled it would come back ~1e4 times larger.
    assert d["omega"] == pytest.approx(2e-6, rel=2.0)
    assert d["omega"] < 1e-3


# ─────────────────────────────────────────────────────────────────────────────
# EQUATION (2): THE FILTER ITSELF
# ─────────────────────────────────────────────────────────────────────────────


def test_filtered_returns_have_unit_volatility(sim):
    r, _ = sim
    f, d = g.fit_garch_series(r, dist="normal")
    assert d["status"] == "ok"
    assert f.std() == pytest.approx(1.0, abs=0.12)


def test_filter_tracks_the_true_conditional_volatility(sim):
    """The fitted sigma_t must line up with the sigma_t that generated the
    data — otherwise equation (2) is dividing by the wrong thing."""
    r, sigma = sim
    f, _ = g.fit_garch_series(r, dist="normal")
    implied = (r / f).dropna()               # = sigma_hat_t
    common = implied.index.intersection(sigma.index)
    assert implied.loc[common].corr(sigma.loc[common]) > 0.95


def test_filter_removes_volatility_clustering(sim):
    """The point of the step. ACF(1) of |r| must fall substantially."""
    r, _ = sim
    f, _ = g.fit_garch_series(r, dist="normal")
    before = r.abs().autocorr(1)
    after = f.dropna().abs().autocorr(1)
    assert before > 0.10, "the simulated series should cluster to begin with"
    assert after < before / 2


def test_filter_preserves_the_sign_of_every_return(sim):
    """Dividing by a positive sqrt(h_t) must not flip any return — the
    dependency estimate that follows is all about co-movement signs."""
    r, _ = sim
    f, _ = g.fit_garch_series(r, dist="normal")
    both = pd.concat([r, f], axis=1, keys=["r", "f"]).dropna()
    assert (np.sign(both["r"]) == np.sign(both["f"])).all()


def test_filter_preserves_the_index(sim):
    r, _ = sim
    f, _ = g.fit_garch_series(r, dist="normal")
    assert f.index.equals(r.index)


# ─────────────────────────────────────────────────────────────────────────────
# THE FORBES-RIGOBON MOTIVATION
# ─────────────────────────────────────────────────────────────────────────────


def test_filtering_breaks_the_volatility_correlation_link():
    """The bias this whole step exists to remove.

    Build two series with a CONSTANT underlying dependence but a common
    volatility regime shift. Raw correlation rises in the high-volatility
    regime purely mechanically. After filtering, the measured correlation
    should be far more stable across regimes — which is precisely why
    crisis-window graphs should stop densifying for spurious reasons.
    """
    rng = np.random.default_rng(42)
    n = 3000
    rho = 0.4
    z1 = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    # Common volatility regime: calm, then a crisis, then calm.
    vol = np.where((np.arange(n) > 1200) & (np.arange(n) < 1800), 4.0, 1.0)
    idx = pd.bdate_range("2010-01-01", periods=n)
    a = pd.Series(z1 * vol * 0.01, index=idx, name="A")
    b = pd.Series(z2 * vol * 0.01, index=idx, name="B")

    calm = slice(0, 1200)
    crisis = slice(1200, 1800)

    raw_gap = abs(a.iloc[crisis].corr(b.iloc[crisis])
                  - a.iloc[calm].corr(b.iloc[calm]))

    fa, _ = g.fit_garch_series(a, dist="normal")
    fb, _ = g.fit_garch_series(b, dist="normal")
    filt_gap = abs(fa.iloc[crisis].corr(fb.iloc[crisis])
                   - fa.iloc[calm].corr(fb.iloc[calm]))

    # Both correlations still estimate the same true rho; what matters is
    # that the filtered panel is not MORE regime-dependent than the raw one.
    assert filt_gap <= raw_gap + 0.05
    assert fa.iloc[crisis].std() == pytest.approx(fb.iloc[crisis].std(), abs=0.5)


def test_filtered_volatility_is_regime_independent():
    """After filtering, the crisis window should no longer look more
    volatile than the calm window — that is what 'unit volatility' means."""
    rng = np.random.default_rng(7)
    n = 3000
    vol = np.where((np.arange(n) > 1200) & (np.arange(n) < 1800), 5.0, 1.0)
    idx = pd.bdate_range("2010-01-01", periods=n)
    r = pd.Series(rng.normal(size=n) * vol * 0.01, index=idx, name="X")

    raw_ratio = r.iloc[1200:1800].std() / r.iloc[:1200].std()
    f, _ = g.fit_garch_series(r, dist="normal")
    filt_ratio = f.iloc[1200:1800].std() / f.iloc[:1200].std()

    assert raw_ratio > 3.0
    assert filt_ratio < 2.0
    assert filt_ratio < raw_ratio / 2


# ─────────────────────────────────────────────────────────────────────────────
# DEGENERATE INPUT
# ─────────────────────────────────────────────────────────────────────────────


def test_short_series_rejected_not_crashed():
    idx = pd.bdate_range("2020-01-01", periods=50)
    r = pd.Series(np.random.default_rng(1).normal(0, 0.01, 50), index=idx, name="S")
    f, d = g.fit_garch_series(r)
    assert f is None
    assert "too_few_obs" in d["status"]


def test_zero_variance_series_rejected():
    idx = pd.bdate_range("2020-01-01", periods=600)
    r = pd.Series(0.0, index=idx, name="FLAT")
    f, d = g.fit_garch_series(r)
    assert f is None
    assert d["status"] == "zero_variance"


def test_non_finite_series_rejected():
    idx = pd.bdate_range("2020-01-01", periods=600)
    v = np.random.default_rng(2).normal(0, 0.01, 600)
    v[10] = np.inf
    f, d = g.fit_garch_series(pd.Series(v, index=idx, name="INF"))
    assert f is None
    assert d["status"] == "non_finite"


def test_internal_nans_are_handled(sim):
    """A series with gaps should still filter, on its observed dates."""
    r, _ = sim
    r = r.copy()
    r.iloc[100:110] = np.nan
    f, d = g.fit_garch_series(r, dist="normal")
    assert d["status"] == "ok"
    assert f.iloc[100:110].isna().all()
    assert f.notna().sum() == len(r) - 10


# ─────────────────────────────────────────────────────────────────────────────
# PANEL LEVEL
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def panel():
    cols = {}
    for i in range(5):
        r, _ = simulate_garch(n=1200, seed=100 + i)
        cols[f"USA|S{i}"] = r
    idx = list(cols.values())[0].index
    cols["USA|SHORT"] = pd.Series(
        np.random.default_rng(9).normal(0, 0.01, 100), index=idx[:100])
    cols["USA|FLAT"] = pd.Series(0.0, index=idx)
    return pd.DataFrame(cols)


def test_panel_filter_keeps_good_drops_bad(panel):
    filtered, diags = g.garch_filter_panel(panel, dist="normal")
    assert filtered.shape[1] == 5
    assert "USA|SHORT" not in filtered.columns
    assert "USA|FLAT" not in filtered.columns
    assert len(diags) == 7
    st = diags.set_index("series")["status"].to_dict()
    assert st["USA|FLAT"] == "zero_variance"
    assert "too_few_obs" in st["USA|SHORT"]


def test_panel_filter_preserves_column_names_and_index(panel):
    filtered, _ = g.garch_filter_panel(panel, dist="normal")
    assert filtered.index.equals(panel.index)
    assert all(c in panel.columns for c in filtered.columns)
    assert all("|" in c for c in filtered.columns)


def test_filter_quality_reports_the_reduction(panel):
    filtered, _ = g.garch_filter_panel(panel, dist="normal")
    q = g.filter_quality(panel, filtered)
    assert len(q) == 5
    assert q["sd_filtered"].median() == pytest.approx(1.0, abs=0.15)
    # Volatility clustering must fall for the majority of series.
    assert (q["acf1_reduction"] > 0).mean() >= 0.8


def test_volatility_bias_check_runs_and_reports_both_panels(panel):
    filtered, _ = g.garch_filter_panel(panel, dist="normal")
    vb = g.volatility_bias_check(panel, filtered, window=250)
    assert not vb.empty
    assert set(vb["panel"].unique()) == {"raw", "filtered"}
    assert "corr_of_vol_and_meancorr" in vb.columns
