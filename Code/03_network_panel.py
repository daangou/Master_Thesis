"""
REBUILT NETWORK-CONSTRUCTION PANEL (V4)
=======================================
Author: Daan Gouwy · MSc Thesis · TU Eindhoven / JADS · August 2026

Implements the Phase-2/Phase-3 fixes from the August 2026 review, replacing
the network construction in `03_singlelayer_network_metrics.R` /
`04_multilayer_network_metrics.py`. Panel-agnostic: runs on the legacy
`Data/*_prices.csv` layout today and on `Data/thesis24/` unchanged.

Item -> implementation map (numbers = review items):
  9   Matched N per market            -> --n-stocks (top-N by mkt cap when
                                         available, else coverage+variance)
  10  GARCH(1,1) normalisation        -> garch_normalise(), full series,
                                         before any dependency estimation
                                         (Raddant & Kenett 2021 §3.1;
                                         Forbes & Rigobon 2002)
  11  Factor adjustment               -> factor_adjust(): k PCs by Bai-Ng
                                         IC1, GLASSO on residuals
  12  250-day rolling windows         -> --window 250 (matches DY VAR)
  13  StARS model selection           -> stars_glasso(): Liu, Roeder &
                                         Wasserman (2010), b=floor(10*sqrt(n)),
                                         instability threshold 0.05; replaces
                                         the adaptive density ratchet; edge
                                         stability scores stored
  14  Betweenness distance            -> d = 1/|rho_p| (strength->distance,
                                         never strength-as-distance)
  15  Measure set                     -> lambda1 (spectral radius), kappa
                                         (Molloy-Reed <k^2>/<k>), mean
                                         coreness, Freeman centralization,
                                         degree-Gini, Katz-Bonacich
  16  Stored per country-month        -> ECA_capres, kappa, coreness,
                                         lambda1, kappa_x_eca interaction
  17  Component structure             -> n_components, largest_comp_share
  20  Sector composition controls     -> sector weights (energy/materials/
                                         financials) + sector Herfindahl
  21  w_k residualised on sector FE   -> wk_sector_resid
  23  Placebo w_k                     -> PC weights estimated on an earlier,
                                         non-overlapping window, applied to
                                         the current window
  24  Region indicators               -> REGION map column

w_k itself is the single PCA definition (METHODOLOGY_v3 §1.2, Pukthuanthong
& Roll 2009 adapted): partial R^2 of the foreign-PC block after partialling
out the equal-weighted domestic return.

Run `python -m pytest Code/tests/test_network_panel.py -v` for the
item-by-item verification suite.

Usage (legacy data, smoke test):
    python Code/03_network_panel.py --countries Germany France --n-stocks 30 \
        --max-windows 3 --out Results/network_panel_v2_smoke.csv
Full run:
    python Code/03_network_panel.py --n-stocks 40 --out Results/network_panel_v2.csv
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
import time
import warnings
from concurrent.futures import (FIRST_COMPLETED, ProcessPoolExecutor,
                                as_completed, wait)
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("netpanel")

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

REGION = {
    "Austria": "Europe", "Belgium": "Europe", "Denmark": "Europe",
    "Finland": "Europe", "France": "Europe", "Germany": "Europe",
    "Ireland": "Europe", "Israel": "Europe", "Italy": "Europe",
    "Netherlands": "Europe", "Norway": "Europe", "Portugal": "Europe",
    "Spain": "Europe", "Sweden": "Europe", "Switzerland": "Europe",
    "UK": "Europe",
    "USA": "Americas", "Canada": "Americas", "Brazil": "Americas",
    "Mexico": "Americas",
    "Australia": "AsiaPacific", "Hong Kong": "AsiaPacific",
    "Japan": "AsiaPacific", "New Zealand": "AsiaPacific",
    "Singapore": "AsiaPacific", "South Korea": "AsiaPacific",
    "India": "AsiaPacific", "China": "AsiaPacific",
}

SECTOR_CONTROL_WEIGHTS = ["Energy", "Materials", "Financials"]


@dataclass
class PanelConfig:
    window: int = 250            # item 12: matches the DY VAR window
    n_stocks: int | None = 40    # item 9: matched N (None = keep all)
    garch: bool = True           # item 10
    factor_adjust: bool = True   # item 11
    # item 18 / interpretive package: "glasso" = coupling/aggregation arm,
    # "granger" = transmission/diffusion arm (Billio et al. 2012), built on
    # IDENTICAL GARCH-normalised, factor-adjusted windows.
    arm: str = "glasso"
    granger_lag: int = 1
    granger_alpha: float = 0.05
    granger_fdr: bool = True     # Benjamini-Hochberg across the p(p-1) tests
    # CONSTRUCT_VALIDITY_CHECK §3: kappa also on a plain thresholded
    # correlation graph, so the degree tail is not an artefact of the L1
    # penalty (Tan et al. 2014 JMLR).
    kappa_corr_threshold: float = 0.30
    # StARS (item 13), Liu et al. (2010) defaults
    stars_subsamples: int = 20
    # beta = 0.10 (amended 2026-08-06, BEFORE estimation; recorded in
    # PRE_SPECIFICATION_v1 §5). Liu, Roeder & Wasserman (2010) propose 0.05
    # as a default, not a requirement. On this data beta=0.05 selects
    # lambda ~0.22, which leaves the graph shattered (20+ components,
    # mean coreness ~1) so the k-core measure H2 rests on has no shell
    # structure to measure; beta=0.10 gives ~60 edges, coreness ~1.9, with
    # essentially unchanged selected-edge stability (0.77 -> 0.74).
    # beta in {0.05, 0.15} is reported in the construction-sensitivity
    # battery, per METHODOLOGY §robustness.
    stars_beta: float = 0.10
    # Grid brackets the selected region (0.17-0.23 on the pilot) without
    # wasting fits at penalties StARS never reaches.
    lam_grid: np.ndarray = field(default_factory=lambda: np.geomspace(0.10, 0.50, 20))
    # w_k
    foreign_pc_var: float = 0.70
    placebo_wk: bool = True      # item 23
    min_coverage: float = 0.90
    # R&K (2021) stale-price rule, applied PER WINDOW on the market's own
    # calendar (review 2026-11-04): a series with more than this share of
    # exact-zero returns in the window is not eligible as a node.
    max_stale: float = 0.08
    # Amendment 2 (2026-11-04, PRE_SPECIFICATION_AMENDMENT_2026-11-04 sec 2.3):
    # w_k is the partial R^2 of the foreign-PC block at t AND t-1 (Dimson
    # 1979-style correction for non-synchronous trading). 0 = contemporaneous
    # only (the September specification).
    wk_lags: int = 1
    # SAMPLE_SELECTION_RULE §2.3 constituent floor; lowered only for the
    # matched-N sensitivity run (Amendment 2 sec 1).
    floor: int = 20
    # A day on which fewer than this fraction of a market's tickers report is
    # a national holiday, not missing data. See load_country_returns().
    min_report: float = 0.50
    seed: int = 42
    # ── Size/density confound (added 2026-09-01, BEFORE re-estimation) ──
    # Raw coreness correlates 0.91 with n_edges and 0.64 with n_stocks on the
    # v2 panel: the H1 coefficient did not survive controlling for edge count
    # (b = 3.61, t = 1.64 -> b = -1.70, t = -0.47). Coreness therefore cannot
    # be read as "core depth" until it is expressed relative to what a graph
    # of the same size and degree sequence would give by chance. Two nulls:
    #   * degree-preserving (Maslov-Sneppen double-edge swap) -> isolates core
    #     depth BEYOND the degree sequence, i.e. separates H1 from H2;
    #   * Erdos-Renyi with the same n and m -> isolates structure beyond size
    #     and density.
    # null_reps = 0 disables the block (fast smoke tests).
    null_reps: int = 50
    # Matched N (item 9) is only matched if it is ENFORCED. select_stocks()
    # returns everything it has when a market holds fewer than n_stocks, which
    # is how Hong Kong entered the v2 panel with 23-25 stocks against Japan's
    # 58-59 - and coreness tracks that difference almost perfectly. With
    # strict_n the window is dropped instead, so every country-month graph is
    # estimated on the same number of nodes.
    strict_n: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Item 10 — GARCH(1,1) normalisation (full series, before estimation)
# ─────────────────────────────────────────────────────────────────────────────

def garch_normalise(returns: pd.DataFrame) -> pd.DataFrame:
    """r_t / sigma_t per column via GARCH(1,1). Columns where the fit fails
    fall back to unconditional standardisation (flagged in the log)."""
    from arch import arch_model
    out = {}
    for col in returns.columns:
        r = returns[col].dropna()
        if len(r) < 100 or r.std() == 0:
            out[col] = (returns[col] - returns[col].mean()) / (returns[col].std() or 1.0)
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # scale x100 for optimiser stability, standard practice
                res = arch_model(r * 100, vol="Garch", p=1, q=1,
                                 mean="Constant", rescale=False).fit(disp="off")
            sigma = res.conditional_volatility / 100.0
            filt = (r - r.mean()) / sigma
            out[col] = filt.reindex(returns.index)
        except Exception:                                    # pragma: no cover
            log.warning("GARCH failed for %s; unconditional standardisation", col)
            out[col] = (returns[col] - returns[col].mean()) / (returns[col].std() or 1.0)
    return pd.DataFrame(out, index=returns.index)


# ─────────────────────────────────────────────────────────────────────────────
# Item 11 — factor adjustment (Bai–Ng k, GLASSO on residuals)
# ─────────────────────────────────────────────────────────────────────────────

def bai_ng_k(X: np.ndarray, kmax: int = 8) -> int:
    """Bai & Ng (2002) IC_p1 number of factors on a standardised T x N panel."""
    T, N = X.shape
    kmax = min(kmax, N - 1, T - 1)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    best_k, best_ic = 0, np.inf
    for k in range(0, kmax + 1):
        if k == 0:
            ssr = (X ** 2).sum()
        else:
            F = u[:, :k] * s[:k]
            resid = X - F @ (np.linalg.lstsq(F, X, rcond=None)[0])
            ssr = (resid ** 2).sum()
        v = ssr / (N * T)
        penalty = k * ((N + T) / (N * T)) * np.log((N * T) / (N + T))
        ic = np.log(v) + penalty
        if ic < best_ic:
            best_ic, best_k = ic, k
    return best_k


def factor_adjust(X: pd.DataFrame, kmax: int = 8) -> tuple[pd.DataFrame, int]:
    """Remove the first k (Bai–Ng) principal components; return residuals."""
    Z = (X - X.mean()) / X.std().replace(0, 1.0)
    Zv = Z.to_numpy()
    k = bai_ng_k(Zv, kmax=kmax)
    if k == 0:
        return Z, 0
    u, s, _ = np.linalg.svd(Zv, full_matrices=False)
    F = u[:, :k] * s[:k]
    resid = Zv - F @ np.linalg.lstsq(F, Zv, rcond=None)[0]
    return pd.DataFrame(resid, index=X.index, columns=X.columns), k


# ─────────────────────────────────────────────────────────────────────────────
# Item 13 — StARS graphical lasso (replaces the adaptive density ratchet)
# ─────────────────────────────────────────────────────────────────────────────

# Non-convergence counter. graphical_lasso's ConvergenceWarning used to be
# discarded here, which hid a real defect: scikit-learn 1.9.0 fails to
# converge at penalties INSIDE the range StARS walks (lambda ~ 0.30 on this
# data, 382 ms/fit against 5 ms on 1.7.2) and returns an under-converged
# precision matrix. Since the edge set feeds StARS' stability estimate, and
# stability selects lambda, a silent max_iter hit corrupts the graph and
# every topology measure computed from it. Estimation is pinned to
# scikit-learn 1.7.2 (see pyproject.toml) and the count is now reported per
# window as glasso_nonconverged, so a recurrence is visible in the panel
# rather than invisible in a suppressed warning.
_GLASSO_FAILS = {"nonconverged": 0, "errors": 0}

_SKLEARN_VERIFIED = ("1.7.2",)


def _check_sklearn_version() -> None:
    import sklearn
    if sklearn.__version__ not in _SKLEARN_VERIFIED:
        log.warning(
            "scikit-learn %s is NOT the verified solver version %s. Version "
            "1.9.0 is known to hit max_iter inside the StARS search range and "
            "return under-converged precision matrices. Check the "
            "glasso_nonconverged column before trusting this panel.",
            sklearn.__version__, "/".join(_SKLEARN_VERIFIED))


def _glasso_pcorr(corr: np.ndarray, lam: float) -> np.ndarray:
    """Partial-correlation matrix from a graphical lasso fit at penalty lam."""
    from sklearn.covariance import graphical_lasso
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, prec = graphical_lasso(corr, alpha=lam, max_iter=200)
        if any("converge" in str(c.message).lower() for c in caught):
            _GLASSO_FAILS["nonconverged"] += 1
    except Exception:
        _GLASSO_FAILS["errors"] += 1
        return np.zeros_like(corr)
    d = np.sqrt(np.diag(prec))
    with np.errstate(divide="ignore", invalid="ignore"):
        pc = -prec / np.outer(d, d)
    np.fill_diagonal(pc, 0.0)
    pc[np.abs(pc) < 1e-8] = 0.0
    return np.nan_to_num(pc)


def stars_glasso(X: pd.DataFrame, cfg: PanelConfig
                 ) -> tuple[np.ndarray, float, np.ndarray]:
    """StARS (Liu, Roeder & Wasserman 2010): choose the least-sparse lambda
    whose edge-set instability over subsamples stays below beta.

    Returns (partial-correlation matrix at chosen lambda on the full window,
    chosen lambda, edge stability matrix in [0,1])."""
    rng = np.random.default_rng(cfg.seed)
    n, p = X.shape
    b = min(n - 1, int(np.floor(10 * np.sqrt(n))))
    subs = [rng.choice(n, size=b, replace=False) for _ in range(cfg.stars_subsamples)]
    Xv = X.to_numpy()

    lam_desc = np.sort(cfg.lam_grid)[::-1]          # sparse -> dense
    chosen_lam, chosen_theta = None, None
    dbar_sup = 0.0
    for lam in lam_desc:
        thetas = []
        for idx in subs:
            sub = Xv[idx]
            c = np.corrcoef(sub, rowvar=False)
            c = np.nan_to_num(c, nan=0.0)
            np.fill_diagonal(c, 1.0)
            thetas.append((_glasso_pcorr(c, lam) != 0).astype(float))
        theta_bar = np.mean(thetas, axis=0)              # edge selection freq
        xi = 2 * theta_bar * (1 - theta_bar)             # edge instability
        iu = np.triu_indices(p, 1)
        d = xi[iu].mean()
        dbar_sup = max(dbar_sup, d)                      # monotonised D
        if dbar_sup <= cfg.stars_beta:
            chosen_lam, chosen_theta = lam, theta_bar
        else:
            break
    if chosen_lam is None:                               # nothing stable: sparsest
        chosen_lam = lam_desc[0]
        chosen_theta = np.zeros((p, p))
    corr_full = np.nan_to_num(np.corrcoef(Xv, rowvar=False), nan=0.0)
    np.fill_diagonal(corr_full, 1.0)
    pc = _glasso_pcorr(corr_full, chosen_lam)
    return pc, float(chosen_lam), chosen_theta


# ─────────────────────────────────────────────────────────────────────────────
# Item 18 — Granger (transmission) arm on the same inputs
# ─────────────────────────────────────────────────────────────────────────────

def granger_adjacency(X: pd.DataFrame, lag: int = 1, alpha: float = 0.05,
                      fdr: bool = True) -> np.ndarray:
    """Directed Granger-causality adjacency (Billio, Getmansky, Lo &
    Pelizzon 2012): edge j->i iff lagged x_j improves the prediction of x_i
    beyond x_i's own lags (bivariate regression, t-test on the cross term).
    BH-FDR (Benjamini & Hochberg 1995) across the p(p-1) tests by default —
    naive per-test 5% is exactly what densifies crisis windows.

    Returns a binary DIRECTED adjacency A with A[j, i] = 1 for j -> i."""
    from scipy import stats
    Xv = X.to_numpy()
    T, p = Xv.shape
    y_t = Xv[lag:]
    lags = [Xv[lag - m - 1: T - m - 1] for m in range(lag)]
    pvals, pairs = [], []
    for i in range(p):
        own = np.column_stack([np.ones(T - lag)] + [L[:, i] for L in lags])
        for j in range(p):
            if i == j:
                continue
            Z = np.column_stack([own] + [L[:, j] for L in lags])
            beta, res, *_ = np.linalg.lstsq(Z, y_t[:, i], rcond=None)
            resid = y_t[:, i] - Z @ beta
            dof = (T - lag) - Z.shape[1]
            s2 = (resid @ resid) / dof
            XtX_inv = np.linalg.pinv(Z.T @ Z)
            # test the FIRST cross-lag coefficient (index own.shape[1])
            se = np.sqrt(s2 * XtX_inv[own.shape[1], own.shape[1]])
            tstat = beta[own.shape[1]] / se if se > 0 else 0.0
            pvals.append(2 * stats.t.sf(abs(tstat), dof))
            pairs.append((j, i))
    pvals = np.array(pvals)
    if fdr:
        order = np.argsort(pvals)
        m = len(pvals)
        thresh = alpha * (np.arange(1, m + 1)) / m
        passed = pvals[order] <= thresh
        k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
        sig = np.zeros(m, dtype=bool)
        sig[order[:k]] = True
    else:
        sig = pvals <= alpha
    A = np.zeros((p, p))
    for (j, i), s in zip(pairs, sig):
        if s:
            A[j, i] = 1.0
    return A


# ─────────────────────────────────────────────────────────────────────────────
# Items 14, 15, 17 — graph measures on the partial-correlation graph
# ─────────────────────────────────────────────────────────────────────────────

def _selected_edge_stability(pc: np.ndarray, stability: np.ndarray) -> float:
    """Mean subsample-selection frequency over the edges present in the
    final graph. ~1 means the graph is reproducible across subsamples;
    ~0.5 means half the edges are coin flips."""
    iu = np.triu_indices_from(pc, 1)
    sel = pc[iu] != 0
    if not sel.any() or np.isnan(stability).all():
        return float("nan")
    return float(np.nanmean(stability[iu][sel]))


def gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    xs = np.sort(x)
    n = len(xs)
    return float((2 * np.arange(1, n + 1) - n - 1) @ xs / (n * xs.sum()))


def graph_measures(pc: np.ndarray) -> dict:
    """All topology measures from one partial-correlation matrix."""
    import networkx as nx
    p = pc.shape[0]
    A = np.abs(pc)
    G = nx.from_numpy_array(A)
    # item 14: strength -> DISTANCE. Never pass |rho| itself as a weight.
    for u, v, d in G.edges(data=True):
        d["distance"] = 1.0 / d["weight"] if d["weight"] > 0 else np.inf

    deg = np.array([d for _, d in G.degree()])           # unweighted degree
    m = {}
    # item 15
    m["kappa"] = float((deg ** 2).mean() / deg.mean()) if deg.mean() > 0 else 0.0
    core = nx.core_number(G) if G.number_of_edges() else {i: 0 for i in G}
    m["coreness"] = float(np.mean(list(core.values())))
    m["degree_gini"] = gini(deg)
    m["lambda1"] = float(np.max(np.abs(np.linalg.eigvalsh(A)))) if A.any() else 0.0
    # Freeman degree centralization (star = 1, regular = 0)
    if p > 2 and deg.max() > 0:
        m["freeman_centralization"] = float(
            (deg.max() - deg).sum() / ((p - 1) * (p - 2)))
    else:
        m["freeman_centralization"] = 0.0
    # Katz–Bonacich with alpha safely below 1/lambda1 (binary adjacency)
    if m["lambda1"] > 0:
        try:
            katz = nx.katz_centrality_numpy(
                G, alpha=0.5 / m["lambda1"], weight=None)
            m["katz_mean"] = float(np.mean(list(katz.values())))
        except Exception:
            m["katz_mean"] = np.nan
    else:
        m["katz_mean"] = 0.0
    m["density"] = float(nx.density(G))
    # Average (binary, unweighted) local clustering coefficient on the
    # GLASSO-thresholded graph - same edge set as kappa/coreness/degree_gini
    # above. Added so this panel is schema-complete for
    # Code/07_regression_singlelayer.R, which reads it as Avg_Clustering (a
    # VIF-diagnostic control, not one of the H1/H2/H3 headline variables).
    m["avg_clustering"] = float(nx.average_clustering(G))
    # item 14: betweenness on distances
    bc = nx.betweenness_centrality(G, weight="distance", normalized=True) \
        if G.number_of_edges() else {i: 0.0 for i in G}
    m["_betweenness"] = np.array([bc[i] for i in range(p)])
    m["mean_betweenness"] = float(m["_betweenness"].mean())
    # item 17: component structure
    comps = list(nx.connected_components(G))
    m["n_components"] = len(comps)
    m["largest_comp_share"] = float(max(len(c) for c in comps) / p) if comps else 0.0
    return m


def _binary_topology(G) -> dict:
    """Size-sensitive measures on a BINARY graph, for null comparison.
    Deliberately the unweighted versions: the nulls preserve edge count and
    (optionally) the degree sequence, not the partial-correlation weights."""
    import networkx as nx
    deg = np.array([d for _, d in G.degree()], dtype=float)
    if deg.sum() == 0:
        return {"coreness": 0.0, "degree_gini": 0.0, "kappa": 0.0,
                "avg_clustering": 0.0, "largest_comp_share": 0.0}
    core = nx.core_number(G)
    comps = list(nx.connected_components(G))
    return {
        "coreness": float(np.mean(list(core.values()))),
        "degree_gini": gini(deg),
        "kappa": float((deg ** 2).mean() / deg.mean()),
        "avg_clustering": float(nx.average_clustering(G)),
        "largest_comp_share": float(max(len(c) for c in comps) / G.number_of_nodes()),
    }


NULL_MEASURES = ("coreness", "degree_gini", "kappa", "avg_clustering",
                 "largest_comp_share")


def null_normalise(pc: np.ndarray, cfg: PanelConfig) -> dict:
    """Express the size/density-sensitive topology measures as z-scores
    against two random-graph nulls.

    Returns, for each measure in NULL_MEASURES:
        <m>_z_deg  observed vs. degree-preserving rewiring of the same graph
                   (Maslov & Sneppen 2002). Because rewiring preserves the
                   degree sequence exactly, degree_gini_z_deg and kappa_z_deg
                   are identically zero by construction and are NOT returned -
                   that invariance is the point: it is what makes
                   coreness_z_deg a test of H1 that H2 cannot contaminate.
        <m>_z_er   observed vs. Erdos-Renyi G(n, m) with the same node and
                   edge count - structure beyond size and density.

    A z of +2 means "this market's core is two null standard deviations
    deeper than a random graph with the same wiring budget", which is the
    quantity H1 actually claims and the raw statistic does not deliver.
    """
    import networkx as nx
    keys = ([f"{m}_z_er" for m in NULL_MEASURES]
            + [f"{m}_z_deg" for m in NULL_MEASURES
               if m not in ("degree_gini", "kappa")])
    if cfg.null_reps <= 0:
        return {k: np.nan for k in keys}

    A = (np.abs(np.asarray(pc, dtype=float)) > 0).astype(float)
    np.fill_diagonal(A, 0.0)
    p = A.shape[0]
    n_edges = int(A.sum() // 2)
    # Too small/sparse for a meaningful null: rewiring needs >= 2 edges and
    # G(n, m) needs m <= C(n, 2).
    if p < 5 or n_edges < 2:
        return {k: np.nan for k in keys}

    G = nx.from_numpy_array(A)
    obs = _binary_topology(G)
    rng = np.random.default_rng(cfg.seed + p * 1000 + n_edges)

    deg_draws, er_draws = [], []
    for _ in range(cfg.null_reps):
        H = G.copy()
        try:
            # 10 swaps per edge is the usual mixing rule of thumb; max_tries
            # bounds the work when the degree sequence is near-degenerate.
            nx.double_edge_swap(H, nswap=10 * n_edges,
                                max_tries=200 * n_edges,
                                seed=int(rng.integers(1, 2 ** 31 - 1)))
        except (nx.NetworkXError, nx.NetworkXAlgorithmError):
            pass          # keep the un-swapped copy rather than losing the draw
        deg_draws.append(_binary_topology(H))
        er_draws.append(_binary_topology(
            nx.gnm_random_graph(p, n_edges,
                                seed=int(rng.integers(1, 2 ** 31 - 1)))))

    def _z(measure, draws):
        vals = np.array([d[measure] for d in draws], dtype=float)
        sd = vals.std(ddof=1)
        if not np.isfinite(sd) or sd < 1e-12:
            return np.nan
        return float((obs[measure] - vals.mean()) / sd)

    out = {f"{m}_z_er": _z(m, er_draws) for m in NULL_MEASURES}
    out.update({f"{m}_z_deg": _z(m, deg_draws) for m in NULL_MEASURES
                if m not in ("degree_gini", "kappa")})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# w_k (single PCA definition) + item 23 placebo + item 21 sector residual
# ─────────────────────────────────────────────────────────────────────────────

def foreign_pcs(foreign_idx: pd.DataFrame, var_target: float
                ) -> tuple[np.ndarray, np.ndarray]:
    """PC scores covering >= var_target of foreign-index variance.
    Returns (scores T x K, loading weights p x K) so weights can be reapplied
    to a different window (placebo, item 23)."""
    Z = (foreign_idx - foreign_idx.mean()) / foreign_idx.std().replace(0, 1.0)
    Zv = np.nan_to_num(Z.to_numpy())
    u, s, vt = np.linalg.svd(Zv, full_matrices=False)
    var = s ** 2 / (s ** 2).sum()
    K = int(np.searchsorted(np.cumsum(var), var_target) + 1)
    return u[:, :K] * s[:K], vt[:K].T


def with_lags(scores: np.ndarray, lags: int) -> np.ndarray:
    """Stack PC scores with their own lags 1..lags (zero-padded at the start)."""
    blocks = [scores]
    for l in range(1, lags + 1):
        blocks.append(np.vstack([np.zeros((l, scores.shape[1])), scores[:-l]]))
    return np.column_stack(blocks)


def compute_wk(stock_ret: pd.DataFrame, dom_ret: pd.Series,
               pc_scores: np.ndarray) -> np.ndarray:
    """Partial R^2 of the foreign-PC block after the domestic return
    (Pukthuanthong & Roll 2009, stock-level; METHODOLOGY_v3 §1.2)."""
    T = len(stock_ret)
    ones = np.ones((T, 1))
    Xd = np.column_stack([ones, dom_ret.to_numpy()])
    Xf = np.column_stack([Xd, pc_scores])
    wk = np.zeros(stock_ret.shape[1])
    for j, col in enumerate(stock_ret.columns):
        y = np.nan_to_num(stock_ret[col].to_numpy())
        ssr_d = _ssr(Xd, y)
        ssr_f = _ssr(Xf, y)
        wk[j] = max(0.0, (ssr_d - ssr_f) / ssr_d) if ssr_d > 0 else 0.0
    return wk


def _ssr(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(((y - X @ beta) ** 2).sum())


def sector_residualise(wk: np.ndarray, sectors: pd.Series) -> np.ndarray:
    """Item 21: remove sector fixed effects -> within-sector variation."""
    s = pd.Series(wk, index=sectors.index)
    return (s - s.groupby(sectors).transform("mean")).to_numpy()


def residual_corr(a: np.ndarray, b: np.ndarray,
                  control: np.ndarray | None) -> float:
    """corr(a, b) after residualising both on `control` (item 16:
    cap-residualised ECA). Falls back to raw corr when no control."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if control is not None:
        X = np.column_stack([np.ones_like(control), control])
        a = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
        b = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ─────────────────────────────────────────────────────────────────────────────
# Item 20 — sector composition controls
# ─────────────────────────────────────────────────────────────────────────────

def sector_controls(sectors: pd.Series,
                    mktcap: pd.Series | None = None) -> dict:
    w = (mktcap.reindex(sectors.index) if mktcap is not None
         else pd.Series(1.0, index=sectors.index))
    w = w.fillna(w.median() if w.notna().any() else 1.0)
    sw = w.groupby(sectors).sum() / w.sum()
    out = {f"w_{s.lower().split()[0]}": float(sw.get(s, 0.0))
           for s in SECTOR_CONTROL_WEIGHTS}
    out["sector_hhi"] = float((sw ** 2).sum())
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Window assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_window_row(stock_ret: pd.DataFrame,
                     foreign_idx: pd.DataFrame,
                     sectors: pd.Series,
                     cfg: PanelConfig,
                     mktcap: pd.Series | None = None,
                     placebo_foreign: pd.DataFrame | None = None) -> dict:
    """One country-month observation from one (already GARCH-normalised)
    250-day window. `placebo_foreign` = earlier, NON-overlapping foreign
    window used only to estimate PC weights (item 23)."""
    _GLASSO_FAILS["nonconverged"] = 0
    _GLASSO_FAILS["errors"] = 0
    X, k_factors = (factor_adjust(stock_ret) if cfg.factor_adjust
                    else ((stock_ret - stock_ret.mean()) / stock_ret.std().replace(0, 1), 0))
    if cfg.arm == "granger":                                   # item 18
        A_dir = granger_adjacency(X, cfg.granger_lag,
                                  cfg.granger_alpha, cfg.granger_fdr)
        pc = np.maximum(A_dir, A_dir.T)     # undirected collapse for shared
        lam, stability = np.nan, np.full_like(pc, np.nan)      # measures
        m = graph_measures(pc)
        # directed extras only this arm can provide
        m["out_degree_gini"] = gini(A_dir.sum(axis=1))
        m["in_degree_gini"] = gini(A_dir.sum(axis=0))
        m["net_transmitter_share"] = float(
            (A_dir.sum(axis=1) > A_dir.sum(axis=0)).mean())
    else:
        pc, lam, stability = stars_glasso(X, cfg)
        m = graph_measures(pc)
    bc = m.pop("_betweenness")
    # CONSTRUCT_VALIDITY_CHECK §3: penalty-free kappa on a thresholded
    # correlation graph — if it disagrees with the StARS kappa, H3's degree
    # tail is an estimator artefact, and that is reportable.
    C = np.nan_to_num(np.corrcoef(X.to_numpy(), rowvar=False), nan=0.0)
    np.fill_diagonal(C, 0.0)
    deg_thr = (np.abs(C) > cfg.kappa_corr_threshold).sum(axis=1).astype(float)
    m["kappa_corrgraph"] = float((deg_thr ** 2).mean() / deg_thr.mean()) \
        if deg_thr.mean() > 0 else 0.0
    # The H2 near-tautology control (PIPELINE audit C.3 / validity check §4):
    # coreness must predict reception BEYOND overall co-movement.
    iu = np.triu_indices(C.shape[0], 1)
    m["mean_abs_corr"] = float(np.abs(C[iu]).mean())
    # Size/density-free topology (see null_normalise): the H1 measure the
    # regressions should use is coreness_z_deg, not raw coreness.
    m.update(null_normalise(pc, cfg))

    # The domestic graph uses every day the market traded, but the foreign
    # exposure attribute can only be estimated where the two calendars
    # overlap. foreign_idx has already dropped days on which no foreign
    # market reported, so aligning the domestic side to it is what keeps
    # w_k estimable for markets whose week differs from the Mon-Fri norm -
    # Israel trades Sunday-Thursday, and without this its every window dies
    # on a row-count mismatch inside compute_wk. For markets whose calendar
    # already matches, foreign_idx.index == stock_ret.index and this is a
    # no-op.
    dom = stock_ret.mean(axis=1)
    scores, _ = foreign_pcs(foreign_idx, cfg.foreign_pc_var)
    dom_aligned = stock_ret.loc[foreign_idx.index]
    wk = compute_wk(dom_aligned, dom.loc[foreign_idx.index],
                    with_lags(scores, cfg.wk_lags))

    logcap = (np.log(mktcap.reindex(stock_ret.columns).to_numpy())
              if mktcap is not None and
              mktcap.reindex(stock_ret.columns).notna().all() else None)

    row = {k: v for k, v in m.items()}
    row.update({
        "n_stocks": stock_ret.shape[1],
        "k_factors": k_factors,
        "stars_lambda": lam,
        # Stability of the edges actually SELECTED (the interpretable
        # number). The all-pairs mean is kept separately because it just
        # tracks density and is not a stability diagnostic.
        "edge_stability_sel": _selected_edge_stability(pc, stability),
        "edge_stability_allpairs": float(
            stability[np.triu_indices_from(stability, 1)].mean()),
        "n_edges": int((pc[np.triu_indices_from(pc, 1)] != 0).sum()),
        # Solver health for THIS window. Anything > 0 means at least one
        # graphical-lasso fit stopped at max_iter rather than at the
        # optimum; the resulting graph is not the estimate the method
        # specifies. Should be 0 everywhere on scikit-learn 1.7.2.
        "glasso_nonconverged": _GLASSO_FAILS["nonconverged"],
        "glasso_errors": _GLASSO_FAILS["errors"],
        "mean_wk": float(wk.mean()),
        "wk_gini": gini(wk),
        "eca_raw": residual_corr(bc, wk, None),
        "eca_capres": residual_corr(bc, wk, logcap),          # item 16
        "gateway_centrality": float((wk @ bc) / wk.sum()) if wk.sum() > 0 else 0.0,
        "wk_sector_resid_sd": float(np.std(
            sector_residualise(wk, sectors.reindex(stock_ret.columns)))),  # item 21
    })
    row["kappa_x_eca"] = row["kappa"] * row["eca_capres"]     # item 16 / 26
    # Common-factor cohesion (added 2026-11-17): the strength of the domestic
    # common component that factor adjustment removes before the graph is
    # estimated. pc1_share = largest eigenvalue / p of the correlation matrix
    # of the GARCH-normalised window (absorption ratio, first component);
    # pck_share = share of the k_factors Bai-Ng components; mean_raw_corr =
    # mean pairwise correlation before factor adjustment.
    R = np.nan_to_num(np.corrcoef(stock_ret.to_numpy(), rowvar=False), nan=0.0)
    np.fill_diagonal(R, 1.0)
    ev = np.sort(np.linalg.eigvalsh(R))[::-1]
    row["pc1_share"] = float(ev[0] / R.shape[0])
    row["pck_share"] = float(ev[:max(k_factors, 1)].sum() / R.shape[0])
    row["mean_raw_corr"] = float(R[np.triu_indices_from(R, 1)].mean())
    row.update(sector_controls(sectors.reindex(stock_ret.columns).dropna(),
                               mktcap))                        # item 20
    if placebo_foreign is not None:                            # item 23
        _, w_load = foreign_pcs(placebo_foreign, cfg.foreign_pc_var)
        Zc = (foreign_idx - foreign_idx.mean()) / foreign_idx.std().replace(0, 1.0)
        placebo_scores = np.nan_to_num(Zc.to_numpy()) @ w_load
        wk_p = compute_wk(dom_aligned, dom.loc[foreign_idx.index],
                          with_lags(placebo_scores, cfg.wk_lags))
        row["eca_capres_placebo"] = residual_corr(bc, wk_p, logcap)
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Legacy-data driver (Data/{Country}_prices.csv layout)
# ─────────────────────────────────────────────────────────────────────────────

def load_country_returns(data_dir: Path, country: str,
                         min_report: float = 0.50) -> pd.DataFrame:
    """Daily log returns for one market, on that market's OWN trading calendar.

    Market-holiday correction (added 2026-09-01). Dropping only all-NaN rows
    is not enough: on a national holiday a handful of cross-listed names still
    trade abroad, so the row survives with a couple of tickers reporting while
    every domestic stock is recorded as MISSING rather than as not-trading.
    Japan showed this plainly - its bad days are 29 April to 6 May every year
    (Golden Week) plus New Year, ~15 days a year, on which the USA (92%), UK
    (94%) and Korea (91%) all traded normally. Windows straddling a holiday
    cluster then failed the 90% coverage floor and the market-month was lost:
    Japan retained 68 of 157 windows, its usable-stock count flipping between
    2 and 60 from one month to the next.

    A day on which fewer than `min_report` of a market's tickers report is
    therefore treated as a non-trading day for that market and removed BEFORE
    differencing, so the return spanning the closure is a proper close-to-close
    return rather than a run of missing values.
    """
    px = pd.read_csv(data_dir / f"{country}_prices.csv",
                     parse_dates=["Date"], index_col="Date")
    px = px.apply(pd.to_numeric, errors="coerce")
    px = px.dropna(how="all")
    px = px[px.notna().mean(axis=1) >= min_report]      # market holidays out
    ret = np.log(px).diff()
    # NO zero-filling (audit B.4): keep NaN, drop all-NaN days per market.
    return ret.dropna(how="all")


def load_sectors(data_dir: Path, country: str) -> pd.Series:
    sec = pd.read_csv(data_dir / f"{country}_sectors.csv")
    return sec.set_index(sec.columns[0])[sec.columns[1]]


def load_mktcap(data_dir: Path, country: str) -> pd.Series | None:
    """Per-stock market capitalisation (<Country>_mktcap.csv: Symbol,market_cap),
    written by 01c_prepare_t24_panel.py. None when the file is absent (legacy
    layout), in which case select_stocks() falls back to variance ranking."""
    f = data_dir / f"{country}_mktcap.csv"
    if not f.exists():
        return None
    cap = pd.read_csv(f)
    return cap.set_index(cap.columns[0])[cap.columns[1]].astype(float)


def select_stocks(ret: pd.DataFrame, n: int | None, min_cov: float,
                  mktcap: pd.Series | None = None,
                  raw: pd.DataFrame | None = None,
                  max_stale: float | None = None) -> list[str]:
    """Item 9: matched N. Rank by market cap when available; otherwise
    coverage then variance (documented fallback for the legacy panel).

    Constant series are excluded. A stock that did not trade across the whole
    window has zero return variance, so its correlation with everything else
    is 0/0: numpy emits `invalid value encountered in divide`, the NaNs are
    zeroed downstream, and the stock enters the graph as an ISOLATED NODE it
    never earned. That inflates degree inequality -- the measure H2 rests on
    -- and depresses coreness. It affects 62 of 1,274 windows on this panel,
    concentrated in Mexico (39 of 144), Hong Kong and Brazil, at most two
    series per window."""
    cov = ret.notna().mean()
    ok = cov[(cov >= min_cov) & (ret.std() > 0)].index
    if raw is not None and max_stale is not None:
        r = raw.reindex(columns=ok)
        stale = (r == 0).sum() / r.notna().sum().replace(0, np.nan)
        ok = stale[stale <= max_stale].index
    if n is None or len(ok) <= n:
        return list(ok)
    if mktcap is not None and mktcap.reindex(ok).notna().any():
        return list(mktcap.reindex(ok).sort_values(ascending=False).index[:n])
    var = ret[ok].var()
    return list(var.sort_values(ascending=False).index[:n])


def _process_window_task(task: dict) -> dict:
    """Top-level (picklable) worker: one (country, month) window ->
    one output row, or an error marker. Must stay at module level - Windows'
    spawn-based multiprocessing pickles the callable and its arguments to
    ship them to a worker process, and a closure/nested function can't be
    pickled.

    Deterministic regardless of which process runs it / in which order:
    stars_glasso() reseeds its own RNG from cfg.seed on every call, so
    parallelising across windows does not change any window's result, only
    the wall-clock time and (harmlessly) the completion order.
    """
    country, me = task["country"], task["month_end"]
    try:
        row = build_window_row(task["win"], task["fwin"], task["sectors"],
                               task["cfg"], mktcap=task.get("mktcap"),
                               placebo_foreign=task["placebo"])
    except Exception as e:                  # pragma: no cover
        return {"_ok": False, "country": country, "month_end": me, "error": str(e)}
    row.update({"Country": country, "Month": me.strftime("%Y-%m"),
                "Region": REGION.get(country, "Other")})   # item 24
    row["_ok"] = True
    return row


def run(data_dir: Path, out_path: Path, countries: list[str] | None,
        cfg: PanelConfig, max_windows: int | None = None,
        jobs: int | None = None, in_flight: int | None = None,
        checkpoint_every: int = 100, resume: bool = False,
        plan_only: bool = False) -> pd.DataFrame:
    _check_sklearn_version()
    idx = pd.read_csv(data_dir / "country_daily_indices.csv",
                      parse_dates=["Date"], index_col="Date")
    if cfg.garch:
        # CONSTRUCT_VALIDITY_CHECK §5: filter the foreign index panel the
        # same way as the stock panel, once, so w_k is not computed from a
        # filtered/unfiltered mixture. Declared deviation from raw-return
        # Pukthuanthong & Roll (2009).
        log.info("GARCH-normalising %d country indices …", idx.shape[1])
        idx = garch_normalise(idx)
    all_countries = countries or [
        p.name.replace("_prices.csv", "")
        for p in sorted(data_dir.glob("*_prices.csv"))]

    # ── Phase 1: PLAN the work; do not materialise it. ────────────────
    # The first v3 run built all ~850 window slices up front and handed the
    # whole list to ProcessPoolExecutor at once. Each payload carries a
    # 250 x N returns window plus two foreign-index windows (~150-200 KB
    # pickled), so the parent process held several hundred MB of queued
    # payloads on top of 12 spawned interpreters — enough to push a 16 GB
    # machine into paging, where it runs slower than with a third of the
    # workers. Phase 1 now retains only each country's filtered return
    # matrix (a few MB) plus the (month_end, stocks) plan; the windows
    # themselves are cut lazily in phase 2, so parent memory is bounded by
    # the number of tasks IN FLIGHT rather than by the size of the panel.
    plans: list[dict] = []
    per_country_eligible = {}
    total_windows = 0
    for country in all_countries:
        try:
            ret = load_country_returns(data_dir, country, cfg.min_report)
            sectors = load_sectors(data_dir, country)
            mktcap = load_mktcap(data_dir, country)
        except FileNotFoundError as e:
            log.warning("%s: %s — skipped", country, e)
            continue
        log.info("%s: GARCH-normalising %d series …", country, ret.shape[1])
        filt = garch_normalise(ret) if cfg.garch else ret
        foreign = idx.drop(columns=[country], errors="ignore")

        month_ends = pd.period_range(ret.index.min(), ret.index.max(),
                                     freq="M").to_timestamp("M")
        windows: list[tuple] = []
        short = 0
        for me in month_ends:
            win = filt.loc[:me].tail(cfg.window)
            if len(win) < cfg.window:
                continue
            raw_win = ret.reindex(win.index)
            stocks = select_stocks(win, cfg.n_stocks, cfg.min_coverage,
                                   mktcap=mktcap, raw=raw_win,
                                   max_stale=cfg.max_stale)
            if len(stocks) < cfg.floor:     # SAMPLE_SELECTION_RULE §2.3 floor (20)
                continue
            if cfg.strict_n and cfg.n_stocks is not None \
                    and len(stocks) < cfg.n_stocks:
                # Matched N: a window with fewer than n_stocks usable series
                # is dropped rather than estimated on a smaller graph, so
                # coreness is comparable across markets.
                short += 1
                continue
            windows.append((me, stocks))
            if max_windows and len(windows) >= max_windows:
                break
        per_country_eligible[country] = len(windows)
        total_windows += len(windows)
        if short:
            log.warning("%s: %d windows dropped by matched-N (< %d usable "
                        "stocks)", country, short, cfg.n_stocks)
        log.info("%s: %d windows queued", country, len(windows))
        if windows:
            plans.append({"country": country, "filt": filt,
                          "foreign": foreign, "sectors": sectors,
                          "mktcap": mktcap,
                          "windows": windows})

    if plan_only:
        # Sample preview: what the frame + coverage floor actually leave,
        # window by window, before paying for any GLASSO fit. This is the
        # table the Sample section of the methodology is written against.
        import statistics as _st
        print(f"\n{'country':14s} {'windows':>8s} {'stocks min':>11s} "
              f"{'median':>7s} {'max':>5s}   first      last")
        for pl in plans:
            ns = [len(st) for _, st in pl["windows"]]
            mes = [me for me, _ in pl["windows"]]
            print(f"{pl['country']:14s} {len(ns):8d} {min(ns):11d} "
                  f"{int(_st.median(ns)):7d} {max(ns):5d}   "
                  f"{mes[0].strftime('%Y-%m')}    {mes[-1].strftime('%Y-%m')}")
        dropped = [c for c in all_countries if c not in
                   {pl["country"] for pl in plans}]
        print(f"\n{len(plans)} of {len(all_countries)} markets survive the "
              f"coverage floor; {total_windows} country-months.")
        if dropped:
            print("excluded by the floor: " + ", ".join(sorted(dropped)))
        return pd.DataFrame()

    if not total_windows:
        log.warning("No eligible windows across %d countries — nothing to run.",
                    len(all_countries))
        return pd.DataFrame()

    # ── Resume: recover a checkpoint from an interrupted run. ─────────────
    partial_path = out_path.with_name(out_path.stem + ".partial.csv")
    rows: list[dict] = []
    already: set[tuple[str, str]] = set()
    if resume and partial_path.exists():
        prev = pd.read_csv(partial_path)
        if {"Country", "Month"} <= set(prev.columns):
            rows = prev.to_dict("records")
            already = set(zip(prev["Country"].astype(str),
                              prev["Month"].astype(str)))
            log.info("resume: %d completed windows recovered from %s",
                     len(already), partial_path.name)
        else:
            log.warning("resume: %s has no Country/Month columns — ignoring",
                        partial_path.name)

    def _task_stream():
        """Cut each window only when a worker slot is free."""
        for plan in plans:
            filt_, foreign_ = plan["filt"], plan["foreign"]
            for me, stocks in plan["windows"]:
                if (plan["country"], me.strftime("%Y-%m")) in already:
                    continue
                win = filt_.loc[:me].tail(cfg.window)[stocks].dropna()
                fwin = foreign_.reindex(win.index).dropna(how="all").fillna(0.0)
                placebo = None
                if cfg.placebo_wk:
                    prev_f = foreign_.loc[:win.index.min()].iloc[:-1] \
                        .tail(cfg.window)
                    placebo = prev_f if len(prev_f) >= cfg.window // 2 else None
                yield {"country": plan["country"], "month_end": me,
                       "win": win, "fwin": fwin, "sectors": plan["sectors"],
                       "mktcap": plan.get("mktcap"),
                       "cfg": cfg, "placebo": placebo}

    # ── Phase 2: run the windows in parallel, bounded. ────────────────────
    # Each window is a fully independent StARS-GLASSO fit (the expensive
    # part - up to stars_subsamples x len(lam_grid) graphical_lasso calls),
    # so this is embarrassingly parallel across the flattened task list, not
    # just across countries. Only `max_in_flight` payloads exist at any
    # moment, which is what keeps memory flat as the panel grows.
    n_jobs = jobs or max(1, (os.cpu_count() or 4) - 10)
    max_in_flight = in_flight or 3 * n_jobs
    todo = total_windows - len(already)
    log.info("Running %d windows across %d worker process(es), "
             "%d in flight …", todo, n_jobs, max_in_flight)
    log.info("  (spawning workers — on Windows each is a fresh interpreter "
             "importing numpy/sklearn/arch, which can take a while before the "
             "first window lands)")
    failed = 0
    done = 0
    last_ckpt = 0
    t0 = time.monotonic()

    def _collect(finished):
        nonlocal done, failed
        for fut in finished:
            result = fut.result()
            done += 1
            if not result.pop("_ok"):
                failed += 1
                log.warning("%s %s: %s", result["country"],
                            result["month_end"].date(), result["error"])
            else:
                rows.append(result)

    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        stream = _task_stream()
        pending = {pool.submit(_process_window_task, t)
                   for t in itertools.islice(stream, max_in_flight)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            _collect(finished)
            # Refill exactly the slots that just freed up.
            pending |= {pool.submit(_process_window_task, t)
                        for t in itertools.islice(stream, len(finished))}
            # Progress: every window for the first 20 (so worker startup
            # and per-window cost are visible immediately on any machine),
            # then every 5%. The previous every-5%-only logging left a large
            # run silent for minutes, which made "slow" and "stuck"
            # indistinguishable from the outside.
            first = done <= 20 and len(finished) <= 20
            if done == todo or first \
                    or done % max(1, todo // 20) < len(finished):
                elapsed = time.monotonic() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (todo - done) / rate if rate > 0 else float("nan")
                if done == 1:
                    log.info("  first window back after %.0fs "
                             "(includes worker startup)", elapsed)
                log.info("  %d/%d windows done (%.0fs elapsed, ETA %.0fs, "
                         "%d failed)", done, todo, elapsed, eta, failed)
            if checkpoint_every and (done - last_ckpt) >= checkpoint_every \
                    and rows:
                pd.DataFrame(rows).to_csv(partial_path, index=False)
                last_ckpt = done
                log.info("  checkpoint: %d rows -> %s (rerun with --resume "
                         "to continue from here)", len(rows), partial_path.name)

    panel = pd.DataFrame(rows)
    if not panel.empty:
        # Deterministic row order regardless of which worker finished first.
        panel = panel.sort_values(["Country", "Month"]).reset_index(drop=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(out_path, index=False)
        log.info("Wrote %s (%d rows, %d failed windows)",
                out_path, len(panel), failed)
        if "glasso_nonconverged" in panel:
            bad = int((panel["glasso_nonconverged"] > 0).sum())
            if bad:
                log.warning("SOLVER: %d of %d windows contain at least one "
                            "non-converged graphical-lasso fit. Those graphs "
                            "are estimated at max_iter, not at the optimum. "
                            "Pin scikit-learn==1.7.2 and rebuild.",
                            bad, len(panel))
            else:
                log.info("solver: all %d windows converged cleanly", len(panel))
        if partial_path.exists():       # run completed - checkpoint is stale
            try:
                partial_path.unlink()
            except OSError:             # pragma: no cover - Windows file lock
                log.warning("could not remove %s", partial_path.name)
    return panel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--countries", nargs="+", default=None)
    ap.add_argument("--n-stocks", type=int, default=40)
    ap.add_argument("--strict-n", action="store_true",
                    help="ENFORCE matched N: drop any country-month with "
                         "fewer than --n-stocks usable series instead of "
                         "estimating the graph on a smaller node set. "
                         "Without this, coreness is confounded with market "
                         "size (r = 0.64 with n_stocks on the v2 panel).")
    ap.add_argument("--null-reps", type=int, default=50,
                    help="random-graph draws per window used to z-score the "
                         "size/density-sensitive topology measures against "
                         "degree-preserving and Erdos-Renyi nulls. 0 disables "
                         "(smoke tests only - the H1 measure needs it).")
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--stars-beta", type=float, default=0.10,
                    help="StARS instability threshold (construction sensitivity: 0.05, 0.15).")
    ap.add_argument("--floor", type=int, default=20,
                    help="constituent floor (rule: 20); lower only for N-sensitivity")
    ap.add_argument("--wk-lags", type=int, default=1,
                    help="lags of the foreign PCs in w_k (Amendment 2); 0 = September spec")
    ap.add_argument("--arm", choices=["glasso", "granger"], default="glasso",
                    help="coupling (GLASSO) or transmission (Granger) arm")
    ap.add_argument("--no-garch", action="store_true")
    ap.add_argument("--no-factor-adjust", action="store_true")
    ap.add_argument("--no-placebo", action="store_true")
    ap.add_argument("--max-windows", type=int, default=None,
                    help="per-country cap, for smoke tests")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", "-j", type=int, default=None,
                    help="worker processes for the window loop (default: "
                         "cpu_count - 2). Each (country, month) window is an "
                         "independent StARS-GLASSO fit, so this parallelises "
                         "across the flattened (country, month) list, not "
                         "just across countries — a single-country run "
                         "benefits too. Pass --jobs 1 to force the old "
                         "sequential behaviour (e.g. for debugging). Each "
                         "worker is a separate spawned interpreter holding "
                         "its own numpy/sklearn/arch (~300 MB), so on a "
                         "16 GB machine 6 is usually faster than 12 - a "
                         "paging machine is slower than a smaller pool.")
    ap.add_argument("--in-flight", type=int, default=None,
                    help="max window payloads queued at once (default: "
                         "3 x --jobs). Each carries a 250 x N returns window, "
                         "so this - not the panel size - is what bounds the "
                         "parent process's memory. Lower it if the machine "
                         "starts paging.")
    ap.add_argument("--checkpoint-every", type=int, default=100,
                    help="write completed rows to <out>.partial.csv every N "
                         "windows, so an interrupted run is not lost. "
                         "0 disables.")
    ap.add_argument("--plan-only", action="store_true",
                    help="report which markets and country-months survive the "
                         "frame and the coverage floor, then exit without "
                         "estimating anything. Add --no-garch: the GARCH "
                         "filter preserves the missingness pattern, so it "
                         "cannot change the plan, and skipping it makes the "
                         "preview fast.")
    ap.add_argument("--resume", action="store_true",
                    help="skip windows already present in <out>.partial.csv "
                         "and continue from there.")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    data_dir = Path(args.data_dir) if args.data_dir else root / "Data"
    out = Path(args.out) if args.out else root / "Results" / "network_panel_v2.csv"
    cfg = PanelConfig(window=args.window, n_stocks=args.n_stocks,
                      garch=not args.no_garch,
                      factor_adjust=not args.no_factor_adjust,
                      placebo_wk=not args.no_placebo, arm=args.arm,
                      null_reps=args.null_reps, strict_n=args.strict_n,
                      wk_lags=args.wk_lags, floor=args.floor,
                      stars_beta=args.stars_beta)
    if args.arm == "granger" and args.out is None:
        args.out = str(Path(__file__).resolve().parent.parent
                       / "Results" / "network_panel_v2_granger.csv")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")
    run(data_dir, out, args.countries, cfg, args.max_windows, args.jobs,
        in_flight=args.in_flight, checkpoint_every=args.checkpoint_every,
        resume=args.resume, plan_only=args.plan_only)


if __name__ == "__main__":
    # Required on Windows: ProcessPoolExecutor uses spawn, which re-imports
    # this module in every worker process. Without this guard, each worker
    # would re-run main() itself and recursively spawn its own pool.
    main()
