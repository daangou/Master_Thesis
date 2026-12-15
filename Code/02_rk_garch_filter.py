"""
RADDANT & KENETT (2021) §3.1 — GARCH FILTERING OF RETURNS
==========================================================
Author: Daan Gouwy · MSc Thesis · TU Eindhoven / JADS
Created: August 2026

Action item 10: GARCH-normalise returns BEFORE estimating any dependency
structure.

WHY THIS STEP EXISTS
---------------------
Raddant & Kenett (2021, §3.1):

    "Although an analysis of the correlation of these returns can be
     informative, changes in volatility in all time series would govern
     the results, since volatility in financial markets around the world
     is largely synchronized. The long memory in volatility would also
     complicate the assessment of significance bounds."

This is the Forbes & Rigobon (2002) problem. Correlation estimated on raw
returns is mechanically increasing in volatility: if two markets' variances
both rise in a crisis, their measured correlation rises even when the
underlying transmission mechanism is unchanged. For a *network* built by
thresholding pairwise dependence, the consequence is worse than a biased
coefficient — the graph densifies in exactly the windows you care about,
so "the network becomes more connected in crises" is partly an artefact of
the estimator rather than a finding.

That matters directly for the reverse-causality threat to H2: if crisis
windows mechanically produce denser graphs, then any regression of an
outcome on network density in crisis periods is contaminated.

THE FILTER (R&K equations 1-2)
-------------------------------
Assume returns follow  e_t = v_t * sqrt(h_t)  with v_t white noise and

    h_t = a0 + sum_i a_i e_{t-i}^2 + sum_i b_i h_{t-i}                (1)

then form filtered returns

    r_f_{i,t} = r_{i,t} / sqrt(h_{i,t})                              (2)

which have unit conditional volatility by construction. Dependence is then
estimated on r_f rather than on r, so common movements in volatility can no
longer drive it.

R&K use GARCH(1,1) and report (footnote 5) that it "fits very well and
yields the expected coefficients for a and b", except for a handful of
emerging-market names; they check robustness by dropping the 83 worst-
fitting stocks and find no material change. `--robustness` reproduces that
check.

WHAT THIS SCRIPT DOES *NOT* DO
-------------------------------
It stops at the filtered returns. The pairwise robust t-regressions of
R&K §3.2, the non-synchronous-trading correction and the p-value-to-
adjacency step are separate, and in this thesis the dependency estimator is
GLASSO rather than R&K's pairwise regression. The filter is common to both
and is what action item 10 asks for.

Note the ordering relative to action item 11: GARCH-filter FIRST, then
extract principal components from the filtered panel and run GLASSO on the
PC residuals. Doing it the other way round lets synchronised volatility
leak into the factor estimates.

USAGE
-----
    # filter the daily panel produced by 01_rk_data_pipeline.py --build
    python Code/02_rk_garch_filter.py

    # filter an arbitrary wide return panel
    python Code/02_rk_garch_filter.py --input Data/rk/returns_weekly.csv \
                                      --output Data/rk/returns_weekly_garch.csv

    # R&K footnote 5 robustness check: drop the worst-fitting series
    python Code/02_rk_garch_filter.py --robustness --drop-worst 83

INPUT   wide CSV, dates x series (the `returns_daily.csv` layout)
OUTPUT  <name>_garch.csv          filtered unit-volatility returns
        <name>_garch_params.csv   per-series omega/alpha/beta, persistence,
                                  convergence flag and fit diagnostics
        <name>_garch_excluded.csv series that could not be filtered, and why
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
THESIS_ROOT = SCRIPT_DIR.parent

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("garch")

# Returns are rescaled by this before estimation. GARCH likelihoods are
# badly conditioned on raw daily returns of order 1e-2; the `arch` package
# warns about exactly this. The scaling cancels out of equation (2), since
# both the numerator and sqrt(h) scale together, so filtered returns are
# unaffected. Reported omega is rescaled back for interpretability.
RESCALE = 100.0

# Minimum usable observations. Below this a GARCH(1,1) is not identified.
MIN_OBS = 250

# A fit is flagged as poor when persistence (alpha+beta) is at or above
# this, i.e. the conditional variance is effectively integrated and the
# filter is not doing its job.
MAX_PERSISTENCE = 0.9999


# ─────────────────────────────────────────────────────────────────────────────
# CORE FILTER — R&K equations (1) and (2)
# ─────────────────────────────────────────────────────────────────────────────


def fit_garch_series(r: pd.Series,
                     p: int = 1,
                     q: int = 1,
                     dist: str = "t") -> tuple[pd.Series | None, dict]:
    """Fit a univariate GARCH(p,q) and return (filtered returns, diagnostics).

    Returns (None, diag) when the series cannot be filtered; `diag["status"]`
    then says why.

    The conditional mean is held at a constant. R&K filter volatility and
    autocorrelation, and for daily equity returns a constant mean is the
    standard choice; a fitted mean equation would remove predictable
    variation that the dependency estimate is supposed to see.

    `dist="t"` because equity returns are heavy-tailed — R&K report tail
    exponents near 3 (their Table 2), so Gaussian errors would understate
    the tails and distort h_t in exactly the extreme periods of interest.
    """
    from arch import arch_model

    diag: dict = {"series": r.name, "n_obs": 0, "status": "ok",
                  "omega": np.nan, "alpha": np.nan, "beta": np.nan,
                  "persistence": np.nan, "nu": np.nan,
                  "loglik": np.nan, "aic": np.nan, "converged": False}

    clean = r.dropna()
    diag["n_obs"] = int(len(clean))

    if len(clean) < MIN_OBS:
        diag["status"] = f"too_few_obs(<{MIN_OBS})"
        return None, diag
    if not np.isfinite(clean.to_numpy()).all():
        diag["status"] = "non_finite"
        return None, diag
    if clean.std() == 0 or not np.isfinite(clean.std()):
        diag["status"] = "zero_variance"
        return None, diag

    y = clean * RESCALE
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_model(y, mean="Constant", vol="GARCH",
                            p=p, q=q, dist=dist, rescale=False)
            res = am.fit(disp="off", show_warning=False)
    except Exception as e:                       # noqa: BLE001
        diag["status"] = f"fit_failed:{type(e).__name__}"
        return None, diag

    params = res.params
    alpha = float(sum(params.get(f"alpha[{i}]", 0.0) for i in range(1, p + 1)))
    beta = float(sum(params.get(f"beta[{i}]", 0.0) for i in range(1, q + 1)))
    diag.update({
        "omega": float(params.get("omega", np.nan)) / (RESCALE ** 2),
        "alpha": alpha, "beta": beta, "persistence": alpha + beta,
        "nu": float(params.get("nu", np.nan)),
        "loglik": float(res.loglikelihood), "aic": float(res.aic),
        "converged": bool(getattr(res, "convergence_flag", 0) == 0),
    })

    h = res.conditional_volatility          # sigma_t, on the rescaled series
    if h is None or not np.isfinite(np.asarray(h, dtype=float)).all():
        diag["status"] = "bad_conditional_variance"
        return None, diag
    h = np.asarray(h, dtype=float)
    if (h <= 0).any():
        diag["status"] = "non_positive_variance"
        return None, diag

    # Equation (2). The RESCALE factor cancels: y = r*RESCALE and h is in
    # the same units, so y/h == r/(h/RESCALE).
    filtered = pd.Series(y.to_numpy() / h, index=clean.index, name=r.name)

    if diag["persistence"] >= MAX_PERSISTENCE:
        diag["status"] = "near_integrated"
    return filtered.reindex(r.index), diag


def garch_filter_panel(returns: pd.DataFrame,
                       p: int = 1, q: int = 1, dist: str = "t",
                       progress_every: int = 100
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the filter to every column. Returns (filtered_panel, diagnostics)."""
    filtered: dict[str, pd.Series] = {}
    diags: list[dict] = []
    n = returns.shape[1]

    for i, col in enumerate(returns.columns, 1):
        f, d = fit_garch_series(returns[col], p, q, dist)
        diags.append(d)
        if f is not None:
            filtered[col] = f
        if i % progress_every == 0 or i == n:
            ok = sum(1 for x in diags if x["status"] in ("ok", "near_integrated"))
            log.info("  %d/%d fitted (%d usable)", i, n, ok)

    panel = (pd.DataFrame(filtered).reindex(returns.index)
             if filtered else pd.DataFrame(index=returns.index))
    return panel, pd.DataFrame(diags)


# ─────────────────────────────────────────────────────────────────────────────
# DIAGNOSTICS
# ─────────────────────────────────────────────────────────────────────────────


def filter_quality(raw: pd.DataFrame, filtered: pd.DataFrame) -> pd.DataFrame:
    """Did the filter actually do its job?

    Three checks per series:

      * `sd_filtered` should sit near 1 — that is what equation (2) buys.
      * `abs_acf1_*` is the first-order autocorrelation of |returns|, the
        standard volatility-clustering diagnostic. It must FALL. If it does
        not, h_t did not capture the clustering and the dependency estimate
        is still exposed to the Forbes-Rigobon bias.
      * `kurtosis_*` should fall too, though heavy tails will not vanish.
    """
    rows = []
    for col in filtered.columns:
        a = raw[col].dropna()
        b = filtered[col].dropna()
        if len(a) < 30 or len(b) < 30:
            continue
        rows.append({
            "series": col,
            "sd_raw": float(a.std()), "sd_filtered": float(b.std()),
            "abs_acf1_raw": float(a.abs().autocorr(1)),
            "abs_acf1_filtered": float(b.abs().autocorr(1)),
            "kurtosis_raw": float(a.kurtosis()),
            "kurtosis_filtered": float(b.kurtosis()),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["acf1_reduction"] = out["abs_acf1_raw"] - out["abs_acf1_filtered"]
    return out


def volatility_bias_check(raw: pd.DataFrame, filtered: pd.DataFrame,
                          window: int = 250) -> pd.DataFrame:
    """The check that justifies the whole step.

    For each rolling window, compute mean cross-sectional volatility and
    mean pairwise correlation, on raw and on filtered returns. On RAW
    returns the two should move together — that is the Forbes & Rigobon
    (2002) bias, and it is what mechanically densifies crisis-window
    graphs. On FILTERED returns the association should be much weaker.

    Report both correlations in the thesis. It converts "we GARCH-filter
    following Raddant & Kenett" from an assertion into a demonstration on
    your own data.
    """
    rows = []
    idx = raw.index
    for start in range(0, len(idx) - window + 1, window // 2):
        sl = slice(start, start + window)
        win = idx[sl]
        for label, df in (("raw", raw), ("filtered", filtered)):
            sub = df.loc[win].dropna(axis=1, thresh=int(0.8 * window))
            if sub.shape[1] < 5:
                continue
            c = sub.corr()
            iu = np.triu_indices_from(c.to_numpy(), k=1)
            rows.append({"window_start": win[0], "window_end": win[-1],
                         "panel": label,
                         "mean_vol": float(sub.std().mean()),
                         "mean_corr": float(np.nanmean(c.to_numpy()[iu]))})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    summary = []
    for label, g in df.groupby("panel"):
        if len(g) >= 3:
            summary.append({"panel": label,
                            "corr_of_vol_and_meancorr": float(
                                g["mean_vol"].corr(g["mean_corr"])),
                            "n_windows": len(g)})
    return pd.DataFrame(summary).merge(df, on="panel", how="right")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def main(argv=None) -> None:
    default_in = THESIS_ROOT / "Data" / "rk" / "returns_daily.csv"
    ap = argparse.ArgumentParser(
        description="GARCH(1,1)-filter returns, per Raddant & Kenett (2021) §3.1.")
    ap.add_argument("--input", default=str(default_in))
    ap.add_argument("--output", default=None,
                    help="default: <input stem>_garch.csv alongside the input")
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--q", type=int, default=1)
    ap.add_argument("--dist", default="t", choices=["normal", "t", "skewt", "ged"])
    ap.add_argument("--robustness", action="store_true",
                    help="R&K footnote 5: also write a panel with the "
                         "worst-fitting series dropped")
    ap.add_argument("--drop-worst", type=int, default=83,
                    help="how many worst-fitting series to drop (R&K used 83)")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        ap.error(f"{in_path} not found. Run "
                 f"`python Code/01_rk_data_pipeline.py --build` first.")
    out_path = Path(args.output) if args.output else \
        in_path.with_name(in_path.stem + "_garch.csv")

    returns = pd.read_csv(in_path, index_col=0, parse_dates=True).sort_index()
    log.info("Input: %s  (%d dates x %d series)",
             in_path.name, returns.shape[0], returns.shape[1])

    log.info("Fitting GARCH(%d,%d) with %s errors…", args.p, args.q, args.dist)
    filtered, diags = garch_filter_panel(returns, args.p, args.q, args.dist)

    usable = diags["status"].isin(["ok", "near_integrated"])
    log.info("-" * 68)
    log.info("Fitted     : %d / %d", int(usable.sum()), len(diags))
    if (~usable).any():
        log.warning("Not filtered (%d):\n%s", int((~usable).sum()),
                    diags.loc[~usable, "status"].value_counts().to_string())
    ok = diags[usable]
    if not ok.empty:
        log.info("alpha      : median %.3f  [R&K expect a small positive]",
                 ok["alpha"].median())
        log.info("beta       : median %.3f  [R&K expect ~0.8-0.9]",
                 ok["beta"].median())
        log.info("persistence: median %.3f, %d series >= %.4f",
                 ok["persistence"].median(),
                 int((ok["persistence"] >= MAX_PERSISTENCE).sum()),
                 MAX_PERSISTENCE)

    filtered.to_csv(out_path)
    diags.to_csv(out_path.with_name(out_path.stem + "_params.csv"), index=False)
    diags[~usable].to_csv(out_path.with_name(out_path.stem + "_excluded.csv"),
                          index=False)

    q = filter_quality(returns, filtered)
    if not q.empty:
        q.to_csv(out_path.with_name(out_path.stem + "_quality.csv"), index=False)
        log.info("-" * 68)
        log.info("Filtered sd  : median %.3f  [target 1.000]",
                 q["sd_filtered"].median())
        log.info("ACF1 of |r|  : %.3f raw -> %.3f filtered  (median)",
                 q["abs_acf1_raw"].median(), q["abs_acf1_filtered"].median())
        log.info("Kurtosis     : %.2f raw -> %.2f filtered  (median)",
                 q["kurtosis_raw"].median(), q["kurtosis_filtered"].median())
        worse = int((q["acf1_reduction"] < 0).sum())
        if worse:
            log.warning("%d series show HIGHER volatility autocorrelation "
                        "after filtering — inspect them before trusting any "
                        "dependency estimate built on this panel.", worse)

    vb = volatility_bias_check(returns, filtered)
    if not vb.empty:
        vb.to_csv(out_path.with_name(out_path.stem + "_volbias.csv"), index=False)
        s = vb.drop_duplicates("panel")[["panel", "corr_of_vol_and_meancorr"]]
        log.info("-" * 68)
        log.info("Forbes-Rigobon check — corr(mean volatility, mean pairwise "
                 "correlation) across windows:\n%s", s.to_string(index=False))
        log.info("The filtered value should be materially closer to zero. "
                 "That is the evidence that crisis-window graphs are not "
                 "densifying for purely mechanical reasons.")

    if args.robustness and not ok.empty:
        # R&K footnote 5: drop the worst-fitting series and confirm nothing
        # material changes downstream.
        rank = ok.sort_values(["converged", "persistence"],
                              ascending=[True, False])
        drop = rank.head(args.drop_worst)["series"].tolist()
        keep = [c for c in filtered.columns if c not in drop]
        rob = filtered[keep]
        rob_path = out_path.with_name(out_path.stem + "_robust.csv")
        rob.to_csv(rob_path)
        pd.Series(drop, name="dropped_series").to_csv(
            out_path.with_name(out_path.stem + "_robust_dropped.csv"), index=False)
        log.info("Robustness panel: dropped %d worst-fitting series -> %s "
                 "(%d remain). Re-run the dependency estimation on this and "
                 "confirm the results do not move.",
                 len(drop), rob_path.name, rob.shape[1])

    log.info("=" * 68)
    log.info("Wrote %s  (%d dates x %d series)",
             out_path.name, filtered.shape[0], filtered.shape[1])
    log.info("NEXT: extract principal components from THIS panel (action item "
             "11), then run GLASSO on the residuals. Filtering after factor "
             "extraction would let synchronised volatility leak into the "
             "factor estimates.")


if __name__ == "__main__":
    main()
