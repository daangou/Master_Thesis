# Pre-Specification Amendment 2 — 4 November 2026

*Daan Gouwy · MSc Thesis · TU Eindhoven / JADS. Amends `PRE_SPECIFICATION_v1.md` (5 Aug 2026). Written before any of the estimations listed in §2 and §3 were run, and before the 2024–2026 price data in §3 were downloaded.*

## 0. What had been seen when this was written

Honesty about the information set is what makes an amendment credible, so it is listed first.

- All results on the legacy panel (unscreened holdings, variance-ranked nodes, 21 markets), including a static full-sample weekly decomposition of reception (generalised and clustered). On that panel, weekly topology–reception correlations were null, like the daily ones.
- All results on the corrected panel (thesis24 universe, cap-ranked nodes, 18 markets) with the **daily** dependent variable: no topology measure significant in levels; regime slope for normalised coreness +0.077 (p = 0.01); Israel's daily reception distorted by Friday zero-imputation.
- **Not seen:** any rolling weekly DV on the corrected panel, any result using the lag-augmented w_k (§2.3), any N = 17 network, and any data after 29 December 2023.

## 1. Sample (confirmation of the rule, no change)

The pre-registered rule (thesis24 universe, ≥ 20 constituents, matched N = 20) yields **18 markets**. Spain, New Zealand, Ireland and Singapore fail the floor; South Korea is outside the thesis24 frame. This is accepted as the primary sample. Israel is retained; no market is excluded on the basis of its outcome values.

**Sensitivity (already promised in v1 §robustness):** matched N = 17, which re-admits Spain, New Zealand and Ireland as receivers. Reported, never primary.

## 2. Changes to measurement

### 2.1 Primary dependent variable: weekly returns

Reception is re-estimated on **weekly** country-index returns. Weekly returns are sums of daily log returns over Thursday-to-Wednesday weeks (Buchwalter, Diebold & Yilmaz 2026). The model is a rolling VAR(1) with a **156-week window**, a 10-step generalised FEVD, and FROM computed weekly and averaged within each month.

*Reason:* daily VARs across time zones attribute non-synchronous trading to connectedness. That effect has been measured on this panel, and it forces zero-imputation for closed markets (23% of Israeli days). Weekly data are the standard in the applications this thesis follows (Diebold & Yilmaz 2009; BDY 2026).

The daily measure is kept as a robustness check and as the operationalisation of the regime test in §3, where it was originally specified.

The weekly DV is available from January 2013, because the window needs three years of history after the 2009-12-31 sample start. Primary tests therefore cover 2013–2023. A **104-week** window is reported as a sensitivity check.

### 2.2 Clustered decomposition and dyadic panel

Both are computed on the same weekly VAR. Cross-region contagion is the **co-primary outcome**, because the hypotheses concern transmission. Israel forms its own cluster in a sensitivity check.

### 2.3 Foreign exposure w_k: lag-augmented

w_k becomes the partial R² of the foreign principal-component block **at t and t−1**, after the contemporaneous domestic return. This is a Dimson (1979)-style correction for non-synchronous trading. It lets a stock in a market that closes before the others record foreign news on the following day. Only the lag is added, not a lead, because a lead would measure foreign markets following the domestic stock, which is not exposure. The placebo w_k uses the same construction.

### 2.4 Sign and frequency decompositions

These remain on **daily** data, as registered. They decompose the daily measure. Redefining frequency bands on weekly data would be a new choice.

## 3. Confirmatory out-of-sample test (new)

**Hypothesis H1-R:** the cross-country association between normalised core depth and next-month reception is stronger in months of high average reception.

**Test:**

- For each month from **January 2024 to the last available month of 2026**, compute the cross-sectional Pearson correlation between `Coreness_Z` (month t) and daily-DV reception (month t+1) across the 18 markets.
- Regress these correlations on the month's standardised cross-sectional mean reception, standardised with the 2011–2023 mean and SD.
- Inference: HAC (Newey–West), 6 lags.
- Construction otherwise identical to the corrected pipeline of 4 November 2026: same tickers, same code, no re-tuning.

**Decision rule:** supported if the slope is positive with a one-sided p < 0.05. If the slope is ≤ 0 or p ≥ 0.05, the in-sample regime result is reported as not replicated. The same test for `Degree_Gini_Z` is secondary and labelled exploratory.

*Known limitation, stated in advance:* about 30 months, so power is low. A null here is weak evidence against H1-R; a positive result is a genuine out-of-sample confirmation.

## 4. Decision specification (confirms Amendment 1 as recorded in the thesis)

Between-country tests on country means, with exact t-tests and Fisher-z confidence intervals. The Mundlak between coefficient uses a restricted wild cluster bootstrap over countries (Webb weights). Holm adjustment across the four primary measures. Driscoll–Kraay results are reported but not used for decisions, because their placebo size is 0.83.

## 5. Not pursued

The firm-level FOMC-shock design is not pursued within the thesis deadline (mid-December 2026). It is described as future work with a full design sketch.
