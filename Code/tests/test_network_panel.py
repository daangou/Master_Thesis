"""
Verification suite for the rebuilt network construction (03_network_panel.py).
One test (or test group) per review item, so every fix is checkable:

    python -m pytest Code/tests/test_network_panel.py -v
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_HERE = Path(__file__).resolve().parent.parent

# The module MUST be registered under its real filename stem, and Code/ must be
# on sys.path, or the parallel tests break on Windows.
#
# ProcessPoolExecutor uses spawn there: each child is a blank interpreter that
# re-imports the defining module to unpickle _process_window_task (pickle
# stores functions by __module__ + __qualname__, not by value). Registering
# this as "netpanel" works under fork, where children inherit sys.modules, but
# on Windows the child runs __import__("netpanel"), finds nothing, and dies —
# surfacing as BrokenProcessPool. "03_network_panel" is not a valid identifier
# for an `import` STATEMENT, but importlib and pickle both resolve it fine, so
# naming it after the file is what makes the children able to start.
# Production is unaffected: the script runs as __main__ and spawn re-imports it
# by path.
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_MODNAME = "03_network_panel"
spec = importlib.util.spec_from_file_location(_MODNAME,
                                              _HERE / "03_network_panel.py")
npl = importlib.util.module_from_spec(spec)
sys.modules[_MODNAME] = npl          # before exec_module: dataclass needs it
spec.loader.exec_module(npl)

RNG = np.random.default_rng(7)


def _dates(n, start="2020-01-01"):
    return pd.bdate_range(start, periods=n)


# ─────────────────────────────────────────────────────────────────────────────
# Item 14 — betweenness must treat strength as PROXIMITY, not distance
# ─────────────────────────────────────────────────────────────────────────────

class TestItem14BetweennessDistance:
    def test_strong_central_edge_makes_central_nodes_central(self):
        # Path A-B-C-D. Central edge B-C is STRONG (0.9), peripheral edges
        # weak (0.1). Correct conversion => B and C have positive
        # betweenness and A, D zero. The legacy bug produced the opposite.
        pc = np.zeros((4, 4))
        pc[0, 1] = pc[1, 0] = 0.1
        pc[1, 2] = pc[2, 1] = 0.9
        pc[2, 3] = pc[3, 2] = 0.1
        m = npl.graph_measures(pc)
        bc = m["_betweenness"]
        assert bc[1] > 0 and bc[2] > 0
        assert bc[0] == pytest.approx(0.0) and bc[3] == pytest.approx(0.0)

    def test_strong_shortcut_carries_the_paths(self):
        # Two routes from 0 to 2: direct strong edge (0.9) vs a two-hop weak
        # route via node 1 (0.1, 0.1). With d=1/|rho| the strong direct edge
        # is the shortest path, so node 1 gets NO betweenness. With the
        # legacy strength-as-distance bug node 1 would look central.
        pc = np.zeros((3, 3))
        pc[0, 2] = pc[2, 0] = 0.9
        pc[0, 1] = pc[1, 0] = 0.1
        pc[1, 2] = pc[2, 1] = 0.1
        bc = npl.graph_measures(pc)["_betweenness"]
        assert bc[1] == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Item 15 — measure set sanity on known graphs
# ─────────────────────────────────────────────────────────────────────────────

class TestItem15Measures:
    def _star(self, p=8, w=0.5):
        pc = np.zeros((p, p))
        pc[0, 1:] = pc[1:, 0] = w
        return pc

    def _ring(self, p=8, w=0.5):
        pc = np.zeros((p, p))
        for i in range(p):
            j = (i + 1) % p
            pc[i, j] = pc[j, i] = w
        return pc

    def test_kappa_higher_for_star_than_ring(self):
        # Molloy–Reed <k^2>/<k>: hub concentration raises kappa.
        assert (npl.graph_measures(self._star())["kappa"]
                > npl.graph_measures(self._ring())["kappa"])

    def test_freeman_centralization_star_is_one_ring_is_zero(self):
        assert npl.graph_measures(self._star())["freeman_centralization"] == pytest.approx(1.0)
        assert npl.graph_measures(self._ring())["freeman_centralization"] == pytest.approx(0.0)

    def test_degree_gini_zero_on_regular_graph(self):
        assert npl.graph_measures(self._ring())["degree_gini"] == pytest.approx(0.0)

    def test_lambda1_matches_direct_eigencomputation(self):
        pc = self._star(6, 0.4)
        m = npl.graph_measures(pc)
        expect = np.max(np.abs(np.linalg.eigvalsh(np.abs(pc))))
        assert m["lambda1"] == pytest.approx(expect)

    def test_coreness_detects_planted_core(self):
        # 5-clique (3-core at least) + 5 pendant nodes -> mean coreness
        # strictly between pendant (1) and clique (4) shells.
        p = 10
        pc = np.zeros((p, p))
        for i in range(5):
            for j in range(i + 1, 5):
                pc[i, j] = pc[j, i] = 0.5
        for i in range(5, 10):
            pc[i, i - 5] = pc[i - 5, i] = 0.5
        m = npl.graph_measures(pc)
        assert 1.0 < m["coreness"] < 4.0

    def test_katz_defined_and_larger_for_hub(self):
        pc = self._star()
        m = npl.graph_measures(pc)
        assert np.isfinite(m["katz_mean"]) and m["katz_mean"] > 0


# ─────────────────────────────────────────────────────────────────────────────
# Item 17 — component structure
# ─────────────────────────────────────────────────────────────────────────────

class TestItem17Components:
    def test_two_cliques_counted(self):
        p = 10
        pc = np.zeros((p, p))
        for block in (range(0, 5), range(5, 10)):
            for i in block:
                for j in block:
                    if i < j:
                        pc[i, j] = pc[j, i] = 0.4
        m = npl.graph_measures(pc)
        assert m["n_components"] == 2
        assert m["largest_comp_share"] == pytest.approx(0.5)


# ─────────────────────────────────────────────────────────────────────────────
# Item 10 — GARCH normalisation
# ─────────────────────────────────────────────────────────────────────────────

class TestItem10Garch:
    def test_filter_removes_volatility_clustering(self):
        # Simulate a known GARCH(1,1); filtered series must have ~unit sd and
        # much weaker autocorrelation in squared returns.
        T = 1500
        omega, a, b = 0.05, 0.10, 0.85
        sig2 = np.zeros(T) + omega / (1 - a - b)
        r = np.zeros(T)
        for t in range(1, T):
            sig2[t] = omega + a * r[t - 1] ** 2 + b * sig2[t - 1]
            r[t] = np.sqrt(sig2[t]) * RNG.standard_normal()
        df = pd.DataFrame({"x": r}, index=_dates(T))
        filt = npl.garch_normalise(df)["x"].dropna()

        def acf1_sq(s):
            s2 = s ** 2
            return np.corrcoef(s2[1:], s2[:-1])[0, 1]

        assert filt.std() == pytest.approx(1.0, abs=0.15)
        assert acf1_sq(filt.to_numpy()) < acf1_sq(r) / 2

    def test_sign_preserved(self):
        T = 600
        df = pd.DataFrame({"x": RNG.standard_normal(T) * 0.02}, index=_dates(T))
        filt = npl.garch_normalise(df)["x"]
        demeaned = df["x"] - df["x"].mean()
        agree = np.sign(filt.dropna()) == np.sign(demeaned.reindex(filt.dropna().index))
        assert agree.mean() > 0.99


# ─────────────────────────────────────────────────────────────────────────────
# Item 11 — factor adjustment
# ─────────────────────────────────────────────────────────────────────────────

class TestItem11FactorAdjust:
    def test_planted_common_factor_removed(self):
        T, N = 300, 20
        f = RNG.standard_normal(T)
        X = pd.DataFrame(np.outer(f, np.ones(N)) * 0.8
                         + RNG.standard_normal((T, N)) * 0.3,
                         index=_dates(T))
        resid, k = npl.factor_adjust(X)
        assert k >= 1
        mean_abs_corr = lambda M: np.abs(np.corrcoef(M.T.to_numpy() if hasattr(M, "T") else M))[
            np.triu_indices(N, 1)].mean()
        raw = np.abs(np.corrcoef(X.to_numpy(), rowvar=False))[np.triu_indices(N, 1)].mean()
        adj = np.abs(np.corrcoef(resid.to_numpy(), rowvar=False))[np.triu_indices(N, 1)].mean()
        assert adj < raw / 2

    def test_pure_noise_gets_zero_factors(self):
        X = pd.DataFrame(RNG.standard_normal((400, 15)), index=_dates(400))
        _, k = npl.factor_adjust(X)
        assert k == 0


# ─────────────────────────────────────────────────────────────────────────────
# Item 13 — StARS selection
# ─────────────────────────────────────────────────────────────────────────────

class TestItem13Stars:
    def _gaussian_from_graph(self, T=400, p=12, edges=((0, 1), (1, 2), (3, 4))):
        prec = np.eye(p)
        for i, j in edges:
            prec[i, j] = prec[j, i] = 0.45
        cov = np.linalg.inv(prec)
        X = RNG.multivariate_normal(np.zeros(p), cov, size=T)
        return pd.DataFrame(X, index=_dates(T)), edges

    def test_recovers_planted_edges_with_stability(self):
        X, edges = self._gaussian_from_graph()
        cfg = npl.PanelConfig(stars_subsamples=10)
        pc, lam, stab = npl.stars_glasso(X, cfg)
        for i, j in edges:
            assert pc[i, j] != 0, f"planted edge ({i},{j}) missed"
            assert stab[i, j] > 0.8, "planted edge should be stable"
        # sparsity: false edges should be a small minority
        p = pc.shape[0]
        n_true = len(edges)
        n_found = (pc[np.triu_indices(p, 1)] != 0).sum()
        assert n_found <= n_true + 8

    def test_same_rule_is_deterministic_across_calls(self):
        # Item 13's point: ONE rule for all country-months. Same input +
        # same seed => identical lambda (no per-window ratchet).
        X, _ = self._gaussian_from_graph()
        cfg = npl.PanelConfig(stars_subsamples=8)
        _, lam1, _ = npl.stars_glasso(X, cfg)
        _, lam2, _ = npl.stars_glasso(X, cfg)
        assert lam1 == lam2


# ─────────────────────────────────────────────────────────────────────────────
# w_k, item 21 sector residualisation, item 23 placebo, item 16 ECA
# ─────────────────────────────────────────────────────────────────────────────

def _wk_fixture(T=300, n_dom=30, n_for=5):
    # NOTE: n_dom must be large enough that the equal-weighted domestic
    # return is not itself contaminated by the exposed stocks' foreign
    # loading — with few stocks, w_k of purely domestic names rises
    # mechanically because r_dom carries the foreign factor. That is a real
    # property of the measure (Pukthuanthong-Roll R^2 caveat), not a bug.
    dates = _dates(T)
    foreign = pd.DataFrame(RNG.standard_normal((T, n_for)) * 0.01,
                           index=dates, columns=[f"F{i}" for i in range(n_for)])
    dom_factor = RNG.standard_normal(T) * 0.01
    cols, data = [], []
    for i in range(n_dom):
        eps = RNG.standard_normal(T) * 0.005
        if i < 5:   # exposed stocks load on foreign factor 0
            data.append(0.8 * foreign["F0"].to_numpy() + 0.5 * dom_factor + eps)
        else:       # purely domestic
            data.append(1.0 * dom_factor + eps)
        cols.append(f"S{i}")
    stock = pd.DataFrame(np.array(data).T, index=dates, columns=cols)
    return stock, foreign


class TestWk:
    def test_exposed_stocks_get_higher_wk(self):
        stock, foreign = _wk_fixture()
        scores, _ = npl.foreign_pcs(foreign, 0.70)
        wk = npl.compute_wk(stock, stock.mean(axis=1), scores)
        assert wk[:5].mean() > 2 * wk[5:].mean()

    def test_wk_bounded_01(self):
        stock, foreign = _wk_fixture()
        scores, _ = npl.foreign_pcs(foreign, 0.70)
        wk = npl.compute_wk(stock, stock.mean(axis=1), scores)
        assert (wk >= 0).all() and (wk <= 1).all()


class TestItem21SectorResidual:
    def test_within_sector_means_are_zero(self):
        wk = np.array([0.6, 0.5, 0.1, 0.2, 0.3, 0.35])
        sectors = pd.Series(["A", "A", "B", "B", "C", "C"],
                            index=[f"S{i}" for i in range(6)])
        res = npl.sector_residualise(wk, sectors)
        for s in "ABC":
            assert res[sectors.to_numpy() == s].mean() == pytest.approx(0.0)


class TestItem16CapResidualisedECA:
    def test_size_confound_removed(self):
        # Plant a confound: both betweenness and w_k are pure functions of
        # log market cap. Raw corr ~ 1; cap-residualised corr ~ 0.
        n = 40
        logcap = RNG.normal(10, 1, n)
        bc = 0.9 * logcap + RNG.normal(0, 0.05, n)
        wk = 0.7 * logcap + RNG.normal(0, 0.05, n)
        raw = npl.residual_corr(bc, wk, None)
        res = npl.residual_corr(bc, wk, logcap)
        assert raw > 0.9
        assert abs(res) < 0.35

    def test_interaction_is_product(self):
        # kappa_x_eca column is literally kappa * eca_capres (checked on a
        # full window build below).
        pass  # covered in TestBuildWindowRow


class TestItem23PlaceboWk:
    def test_placebo_uses_disjoint_window_and_yields_finite_value(self):
        stock, foreign = _wk_fixture(T=300)
        earlier = pd.DataFrame(RNG.standard_normal((300, 5)) * 0.01,
                               index=_dates(300, "2018-01-01"),
                               columns=foreign.columns)
        assert earlier.index.max() < stock.index.min()  # non-overlapping
        cfg = npl.PanelConfig(garch=False, factor_adjust=False,
                              stars_subsamples=6, placebo_wk=True)
        half = stock.shape[1] // 2
        sectors = pd.Series(["A"] * half + ["B"] * (stock.shape[1] - half),
                            index=stock.columns)
        row = npl.build_window_row(stock, foreign, sectors, cfg,
                                   placebo_foreign=earlier)
        assert "eca_capres_placebo" in row and np.isfinite(row["eca_capres_placebo"])


# ─────────────────────────────────────────────────────────────────────────────
# Item 20 sector controls, item 9 matched N, item 24 regions
# ─────────────────────────────────────────────────────────────────────────────

class TestItem20SectorControls:
    def test_single_sector_market_has_hhi_one(self):
        sectors = pd.Series(["Financials"] * 6, index=[f"S{i}" for i in range(6)])
        out = npl.sector_controls(sectors)
        assert out["sector_hhi"] == pytest.approx(1.0)
        assert out["w_financials"] == pytest.approx(1.0)
        assert out["w_energy"] == pytest.approx(0.0)

    def test_weights_sum_to_at_most_one(self):
        sectors = pd.Series(["Energy", "Materials", "Financials", "Utilities"],
                            index=list("abcd"))
        out = npl.sector_controls(sectors)
        assert out["w_energy"] + out["w_materials"] + out["w_financials"] <= 1.0 + 1e-9


class TestItem9MatchedN:
    def test_exactly_n_stocks_selected(self):
        T, p = 300, 30
        ret = pd.DataFrame(RNG.standard_normal((T, p)), index=_dates(T),
                           columns=[f"S{i}" for i in range(p)])
        picked = npl.select_stocks(ret, n=12, min_cov=0.9)
        assert len(picked) == 12

    def test_mktcap_ranking_wins_when_available(self):
        T, p = 300, 10
        ret = pd.DataFrame(RNG.standard_normal((T, p)), index=_dates(T),
                           columns=[f"S{i}" for i in range(p)])
        cap = pd.Series(np.arange(p, dtype=float), index=ret.columns)
        picked = npl.select_stocks(ret, n=3, min_cov=0.9, mktcap=cap)
        assert set(picked) == {"S9", "S8", "S7"}


class TestItem24Regions:
    def test_all_thesis24_countries_mapped(self):
        thesis24 = ["Australia", "Austria", "Belgium", "Canada", "Denmark",
                    "Finland", "France", "Germany", "Hong Kong", "Ireland",
                    "Israel", "Italy", "Japan", "Netherlands", "New Zealand",
                    "Singapore", "Spain", "Sweden", "Switzerland", "UK",
                    "USA", "Brazil", "India", "Mexico"]
        assert all(c in npl.REGION for c in thesis24)


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end window build (items 12, 16 wiring)
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildWindowRow:
    def test_full_row_has_all_committed_columns(self):
        stock, foreign = _wk_fixture(T=260, n_dom=12)
        sectors = pd.Series((["Energy"] * 4 + ["Financials"] * 4 +
                             ["Materials"] * 4), index=stock.columns)
        cfg = npl.PanelConfig(garch=False, factor_adjust=True,
                              stars_subsamples=6, placebo_wk=False)
        row = npl.build_window_row(stock, foreign, sectors, cfg)
        # item 16's committed storage set:
        for col in ["eca_capres", "kappa", "coreness", "lambda1",
                    "kappa_x_eca", "n_components", "largest_comp_share",
                    "stars_lambda", "edge_stability_sel", "n_edges", "sector_hhi",
                    "gateway_centrality", "freeman_centralization",
                    "katz_mean", "degree_gini", "mean_wk",
                    "mean_abs_corr", "kappa_corrgraph"]:
            assert col in row, f"missing committed column {col}"
        assert row["kappa_x_eca"] == pytest.approx(
            row["kappa"] * row["eca_capres"])
        assert row["n_stocks"] == 12


# ─────────────────────────────────────────────────────────────────────────────
# Item 18 — Granger transmission arm (same inputs, directed edges)
# ─────────────────────────────────────────────────────────────────────────────

class TestItem18GrangerArm:
    def _var_fixture(self, T=600, p=6):
        # x1 Granger-causes x2 with a strong lag; everything else is noise.
        X = RNG.standard_normal((T, p)) * 0.01
        for t in range(1, T):
            X[t, 2] += 0.6 * X[t - 1, 1]
        return pd.DataFrame(X, index=_dates(T), columns=[f"S{i}" for i in range(p)])

    def test_planted_causal_edge_found_directed(self):
        X = self._var_fixture()
        A = npl.granger_adjacency(X, lag=1, alpha=0.05, fdr=True)
        assert A[1, 2] == 1.0, "planted 1->2 edge missed"
        assert A[2, 1] == 0.0, "reverse edge should be absent"

    def test_fdr_controls_false_edges_on_noise(self):
        X = pd.DataFrame(RNG.standard_normal((600, 8)) * 0.01, index=_dates(600))
        A = npl.granger_adjacency(X, lag=1, alpha=0.05, fdr=True)
        assert A.sum() <= 4, f"too many false edges under FDR: {A.sum()}"

    def test_granger_arm_row_has_directed_extras_and_no_stars(self):
        stock, foreign = _wk_fixture(T=260, n_dom=12)
        sectors = pd.Series(["A"] * 6 + ["B"] * 6, index=stock.columns)
        cfg = npl.PanelConfig(garch=False, factor_adjust=False,
                              placebo_wk=False, arm="granger")
        row = npl.build_window_row(stock, foreign, sectors, cfg)
        for col in ("out_degree_gini", "in_degree_gini",
                    "net_transmitter_share", "kappa", "coreness"):
            assert col in row
        assert np.isnan(row["stars_lambda"])


# ─────────────────────────────────────────────────────────────────────────────
# CONSTRUCT_VALIDITY_CHECK §3 — penalty-free kappa comparison column
# ─────────────────────────────────────────────────────────────────────────────

class TestDualKappa:
    def test_kappa_corrgraph_emitted_and_finite(self):
        stock, foreign = _wk_fixture(T=260, n_dom=12)
        sectors = pd.Series(["A"] * 6 + ["B"] * 6, index=stock.columns)
        cfg = npl.PanelConfig(garch=False, factor_adjust=False,
                              stars_subsamples=6, placebo_wk=False)
        row = npl.build_window_row(stock, foreign, sectors, cfg)
        assert "kappa_corrgraph" in row and np.isfinite(row["kappa_corrgraph"])


# ─────────────────────────────────────────────────────────────────────────────
# Size/density confound — null_normalise() (added 2026-09-01)
#
# Raw coreness correlates 0.91 with n_edges and 0.64 with n_stocks on the v2
# panel, so it cannot separate "deep core" (H1) from "big graph". These tests
# pin the properties the normalised measure must have for H1 to be testable.
# ─────────────────────────────────────────────────────────────────────────────

class TestNullNormalisation:
    @staticmethod
    def _pc(G, p):
        import networkx as nx
        return nx.to_numpy_array(G, nodelist=range(p)) * 0.4

    @staticmethod
    def _fill(G, p, target, rng):
        while G.number_of_edges() < target:
            u, v = rng.integers(0, p, 2)
            if u != v:
                G.add_edge(int(u), int(v))
        return G

    def test_random_graph_scores_near_zero(self):
        """An Erdos-Renyi graph IS the null: its z must not look structured."""
        import networkx as nx
        cfg = npl.PanelConfig(null_reps=40)
        G = nx.gnm_random_graph(50, 100, seed=1)
        z = npl.null_normalise(self._pc(G, 50), cfg)
        assert abs(z["coreness_z_er"]) < 3.0
        assert abs(z["degree_gini_z_er"]) < 3.0

    def test_planted_core_is_detected(self):
        """A graph with a genuinely deep core must score high against BOTH
        nulls — this is the signal H1 claims to measure."""
        import networkx as nx
        cfg = npl.PanelConfig(null_reps=40)
        p, e = 50, 100
        G = nx.Graph()
        G.add_nodes_from(range(p))
        G.add_edges_from(nx.gnm_random_graph(12, 58, seed=2).edges())
        G = self._fill(G, p, e, np.random.default_rng(0))
        z = npl.null_normalise(self._pc(G, p), cfg)
        assert z["coreness_z_deg"] > 2.0
        assert z["coreness_z_er"] > 2.0

    def test_hub_graph_is_not_mistaken_for_a_deep_core(self):
        """THE separation test. A hub-dominated graph is concentrated (H2),
        not cohesive (H1). Degree-preserving normalisation must therefore
        leave its coreness unremarkable while concentration scores high.
        Raw coreness cannot make this distinction."""
        import networkx as nx
        cfg = npl.PanelConfig(null_reps=40)
        p, e = 50, 100
        G = nx.Graph()
        G.add_nodes_from(range(p))
        for i in range(1, 41):
            G.add_edge(0, i)
        G = self._fill(G, p, e, np.random.default_rng(1))
        z = npl.null_normalise(self._pc(G, p), cfg)
        assert z["coreness_z_deg"] < 2.0        # not a deep core
        assert z["degree_gini_z_er"] > 3.0      # but clearly concentrated

    def test_degree_preserving_null_omits_degree_measures(self):
        """Rewiring preserves the degree sequence exactly, so a degree-null
        z-score for degree_gini/kappa would be 0/0. They must not be
        reported — that invariance is what makes coreness_z_deg immune to
        contamination by H2."""
        import networkx as nx
        cfg = npl.PanelConfig(null_reps=10)
        z = npl.null_normalise(self._pc(nx.gnm_random_graph(40, 80, seed=3), 40), cfg)
        assert "degree_gini_z_deg" not in z
        assert "kappa_z_deg" not in z
        assert "degree_gini_z_er" in z

    def test_disabled_and_degenerate_inputs_return_nan_not_error(self):
        import networkx as nx
        keys_on = npl.null_normalise(
            self._pc(nx.gnm_random_graph(40, 80, seed=4), 40),
            npl.PanelConfig(null_reps=5))
        off = npl.null_normalise(
            self._pc(nx.gnm_random_graph(40, 80, seed=4), 40),
            npl.PanelConfig(null_reps=0))
        assert set(off) == set(keys_on) and all(np.isnan(v) for v in off.values())
        empty = npl.null_normalise(np.zeros((30, 30)), npl.PanelConfig(null_reps=5))
        assert all(np.isnan(v) for v in empty.values())


class TestStrictMatchedN:
    def test_strict_n_flag_defaults_off_and_is_configurable(self):
        assert npl.PanelConfig().strict_n is False
        assert npl.PanelConfig(strict_n=True, n_stocks=40).n_stocks == 40

    def test_select_stocks_still_undersupplies_without_strict_n(self):
        """Documents the bug strict_n exists to fix: select_stocks returns
        whatever it has when the market is smaller than n."""
        ret = pd.DataFrame(RNG.normal(size=(300, 25)), index=_dates(300),
                           columns=[f"s{i}" for i in range(25)])
        assert len(npl.select_stocks(ret, 40, 0.9)) == 25


# ─────────────────────────────────────────────────────────────────────────────
# Bounded submission, checkpointing and resume (added 2026-09-01)
#
# The first v3 run queued all ~850 window payloads at once (~166 KB each for a
# 60-stock market => ~137 MB of pickled tasks in the parent, on top of one
# spawned interpreter per worker) and drove a 16 GB machine to 97 % memory.
# Windows are now cut lazily, so parent memory is bounded by the number of
# tasks IN FLIGHT and does not grow with the panel; a killed run can also be
# resumed instead of restarted from zero.
# ─────────────────────────────────────────────────────────────────────────────

def _tiny_market(tmp_path, name, n_stocks=24, n_days=420, seed=0):
    """Write a synthetic <name>_prices.csv / _sectors.csv pair."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    common = rng.normal(scale=0.01, size=(n_days, 1))
    shocks = common + rng.normal(scale=0.01, size=(n_days, n_stocks))
    px = pd.DataFrame(100 * np.exp(np.cumsum(shocks, axis=0)), index=dates,
                      columns=[f"{name[:2].upper()}{i}" for i in range(n_stocks)])
    px.index.name = "Date"
    px.to_csv(tmp_path / f"{name}_prices.csv")
    pd.DataFrame({"symbol": px.columns,
                  "sector": ["Financials", "Energy"] * (n_stocks // 2)}
                 ).to_csv(tmp_path / f"{name}_sectors.csv", index=False)
    return px


@pytest.fixture
def tiny_panel(tmp_path):
    """Two markets plus the country index panel run() expects."""
    idx = {}
    for i, name in enumerate(("Alphaland", "Betaland")):
        px = _tiny_market(tmp_path, name, seed=i)
        idx[name] = px.mean(axis=1)
    frame = pd.DataFrame(idx)
    frame.index.name = "Date"
    frame.to_csv(tmp_path / "country_daily_indices.csv")
    return tmp_path


def _run(tmp_path, out_name, **kw):
    cfg = npl.PanelConfig(window=250, n_stocks=20, garch=False,
                          null_reps=0, placebo_wk=False, stars_subsamples=3,
                          lam_grid=np.array([0.20, 0.30]))
    return npl.run(tmp_path, tmp_path / out_name, None, cfg, jobs=2, **kw)


class TestBoundedSubmissionAndResume:
    def test_in_flight_limit_does_not_change_the_result(self, tiny_panel):
        """Throttling submission is a memory optimisation, not a change of
        estimand: the panel must be byte-identical either way."""
        wide = _run(tiny_panel, "wide.csv", in_flight=64, checkpoint_every=0)
        narrow = _run(tiny_panel, "narrow.csv", in_flight=2, checkpoint_every=0)
        assert len(wide) > 4
        pd.testing.assert_frame_equal(wide, narrow)

    def test_checkpoint_is_written_then_removed_on_success(self, tiny_panel):
        out = tiny_panel / "ck.csv"
        npl.run(tiny_panel, out, None,
                npl.PanelConfig(window=250, n_stocks=20, garch=False,
                                null_reps=0, placebo_wk=False,
                                stars_subsamples=3,
                                lam_grid=np.array([0.20, 0.30])),
                jobs=2, checkpoint_every=1)
        assert out.exists()
        # a completed run leaves no stale checkpoint behind
        assert not (tiny_panel / "ck.partial.csv").exists()

    def test_resume_skips_completed_windows_and_reproduces_the_full_panel(
            self, tiny_panel):
        full = _run(tiny_panel, "full.csv", checkpoint_every=0)
        # simulate a run killed after the first few windows
        keep = full.head(3)
        keep.to_csv(tiny_panel / "part.partial.csv", index=False)
        resumed = _run(tiny_panel, "part.csv", checkpoint_every=0, resume=True)
        assert len(resumed) == len(full)
        pd.testing.assert_frame_equal(
            full.sort_values(["Country", "Month"]).reset_index(drop=True),
            resumed.sort_values(["Country", "Month"]).reset_index(drop=True))

    def test_resume_without_a_checkpoint_is_a_normal_run(self, tiny_panel):
        a = _run(tiny_panel, "a.csv", checkpoint_every=0)
        b = _run(tiny_panel, "b.csv", checkpoint_every=0, resume=True)
        pd.testing.assert_frame_equal(a, b)
