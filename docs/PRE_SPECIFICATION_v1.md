# Pre-Specification of Primary Analysis (v1 — DRAFT for supervisor email)
*Daan Gouwy · MSc Thesis · TU Eindhoven / JADS*
*Drafted 2026-08-05 · **Item 8: email this to your supervisors and let the timestamp be the record.** Fixed before any estimation on the thesis24 panel.*

With ~24 countries and 200+ potential coefficients, this document is what
separates Chapter 4 from a forking-paths exercise. Everything below is fixed
now; deviations get a dated amendment, never a silent change.

## 1. Primary construction (one, not five)

- **Network:** GLASSO partial-correlation graph per country-month, estimated by
  `Code/03_network_panel.py`: GARCH(1,1)-normalised returns (Raddant & Kenett
  2021 §3.1; Forbes & Rigobon 2002), Bai–Ng-selected principal components
  removed, StARS-selected penalty (Liu, Roeder & Wasserman 2010; β = 0.05,
  same rule for every country-month), 250-day windows matching the DY VAR,
  matched N per market (N fixed after `--universe` runs; recorded by amendment).
- **Interpretive package (item 7):** the GLASSO arm measures **coupling /
  aggregation** — contemporaneous conditional dependence, the structure over
  which shocks aggregate. The Granger arm measures **transmission / diffusion**
  — directed lead-lag propagation. The two arms carry matched theory and are
  both pre-specified; the GLASSO arm is primary, the Granger arm
  (`03g_granger_panel.R`, rebuilt on the same normalised inputs) is the
  pre-specified secondary arm. This resolves the July audit's objection (an
  unframed horse-race) by framing: the comparison is itself a research
  question about which dependence concept carries cross-border reception.

## 2. Primary specification

- **M3 — Mundlak / correlated-random-effects** with Driscoll–Kraay SEs is THE
  decision specification for all hypotheses. M1 (time-FE) and M2 (between) are
  supporting; **M4–M6 (country-FE, 2WFE, FD) are predicted null in advance** —
  the variance decomposition shows topology is 60–95% between-country, so
  within-estimators remove the identifying variation. A null there confirms
  the variance structure; it is not a failed robustness check (item 30 — this
  prediction is written here, before estimation).
- **Dyadic specification is co-equal headline** (item 29): θ_{i←j,t+1} on
  receiver topology with sender×month FE, two-way clustered SEs. Aggregate
  and dyadic results are reported side by side.
- **For H2, quantile regression is primary** (item 25): MM-QR, prediction
  β(τ) increasing in τ, plausibly ≤0 at τ=0.10 and >0 at τ=0.90. The mean
  effect is secondary.
- **Headline identification check for H2** (item 27): topology estimated on
  2015–19 predicting 2020 COVID-window reception (ex-ante architecture →
  crisis reception), promoted from robustness to headline, because it is the
  design least contaminated by a shared crisis driver.

## 3. Primary measures (item 16 — stored per country-month, no additions after the first run)

ECA (cap-residualised), κ = ⟨k²⟩/⟨k⟩, mean coreness, λ₁ (spectral radius),
κ×ECA interaction. Supporting: degree-Gini, Freeman centralization,
Katz–Bonacich, density, component count + largest-component share, edge
stability. Gateway: mean w_k, gateway centrality, sector-residualised w_k.

- **H2 primary:** mean coreness; near-tautology control (mean |ρ|) mandatory.
- **H3 primary:** κ (the statistic the AJB theorem is actually about), with
  degree-Gini as the bounded cross-market summary.
- **H3′ (item 26):** the κ×ECA interaction — hub fragility conditional on hubs
  being the exposed stocks. ECA is a generated regressor inside an
  interaction: **bootstrap the SEs** (block bootstrap by country).
- **H1:** conditional — reported as primary only if rebuilt ECA clears
  AR(1) ≥ 0.3 and between-share ≥ 15% on the new panel (gate fixed now,
  before results). Otherwise exploratory.
- **Placebo (item 23):** w_k built from PC weights estimated on an earlier,
  non-overlapping window must NOT predict reception if the mechanism is real
  exposure rather than window-overlap artifact. Computed as `eca_capres_placebo`.

## 4. Controls fixed in advance

Trade-network centrality (item 19; Richmond 2019 — via `19_trade_centrality.py`),
sector weights energy/materials/financials + sector HHI (item 20), mean |ρ|
(tautology control), mcap/GDP; region indicators reported with within-region
scatter (item 24). ka_open and trade_gdp only in the between/Mundlak means
(near-zero within variance).

## 4b. Amendment — StARS threshold (2026-08-06, before estimation)

`stars_beta` 0.05 → **0.10**, and the λ grid tightened to 20 points over
[0.10, 0.50]. Reason, from a pilot on Germany (3 windows, N = 40, 250-day
windows; the only data seen when this was decided):

| β | λ | edges | components | largest comp. | mean coreness | selected-edge stability |
|---|---|---|---|---|---|---|
| 0.05 | 0.22 | 20–37 | 21–25 | 0.33–0.45 | 0.75–1.38 | 0.76–0.79 |
| **0.10** | **0.17–0.18** | **55–63** | **8–14** | **0.63–0.75** | **1.58–2.08** | **0.67–0.78** |
| 0.15 | 0.15 | 90–92 | 3–4 | 0.93–0.95 | 2.70–2.88 | 0.72–0.75 |

At β = 0.05 the graph is shattered and mean coreness sits at ≈ 1, i.e. the
k-core statistic H2 rests on has no shell structure to measure — a null
there would be uninformative about the mechanism. β = 0.10 restores shell
structure at essentially unchanged edge reliability. Liu, Roeder &
Wasserman (2010) propose 0.05 as a default, not a requirement.
**β ∈ {0.05, 0.15} is reported in the construction-sensitivity battery**,
so the choice is exposed rather than hidden.

Also recorded: the two dependence constructions were compared on the same
pilot. Removing the market factor (item 11) is *retained* — the
unadjusted alternative pinned λ at the grid maximum and produced 7 edges
across 33 components, i.e. strong common correlation makes every
moderately dense graph unstable across subsamples. Factor adjustment is
therefore both the theoretically motivated choice (tautology protection)
and the better-conditioned one.

## 5. What remains open (and only these)

Matched N (after `--universe`; set to what the smallest market supports),
the exact sample start (chosen by the pre-registered drop-out analysis), and
§2.2(b)'s process-classification paragraph (item 6 — to be agreed with
Leenders before estimation; if the threshold claim cannot be defended, H2 is
rethought, not reworded).
