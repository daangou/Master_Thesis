# Pre-specification — Firm-level propagation of US monetary policy shocks (standalone test)

*Daan Gouwy · 4 November 2026. Written before any stock return around any FOMC event was computed. At the time of writing, only the descriptive statistics of the shock series had been seen (event count, dates, standard deviation, correlations between shock series).*

## Question

When a foreign shock hits a domestic equity market, does it travel through the domestic network? Specifically: does a stock respond more strongly when its **network neighbours** are internationally exposed, beyond its own exposure?

This is the firm-level counterpart of H3 (entry structure). Foreign shocks enter through exposed firms and propagate to their domestic neighbours. Related literature:

- Ozdagli & Weber (2017): monetary policy propagates through production networks.
- Leenders (2002): network autocorrelation.
- Miranda-Agrippino & Rey (2020): US monetary policy drives the global financial cycle.

## Data

- **Shock.** Primary: the US Monetary Policy Event-Study Database (Acosta et al. 2025) high-frequency monetary policy surprise `mps_USMPD_me`. Source: the harmonised instrument file of Adams (`harmonized_instruments.xlsx`, sheet *Daily_Instruments*, v04.10). The sample is every non-zero, non-missing event from 1 January 2011 to 31 December 2023, which is 110 events. The shock is standardised to unit SD over these events; a positive value is hawkish. Secondary: the pure monetary policy shock of Jarociński & Karadi (2020), `mps_jk20_mp`, which strips out central-bank information effects.
- **Markets.** The 17 non-US markets of the 18-market panel (Amendment 2). The USA is the source country and is excluded.
- **Stocks.** For each market and event, the 20 matched-N nodes of the network. The network is estimated on the 250 local trading days ending at the **last month-end before the event month**, so it is entirely pre-event. The construction is exactly that of `03_network_panel.py` under Amendment 2: GARCH, Bai–Ng factors, StARS glasso with β = 0.10, cap-ranked nodes, stale rule, and lag-augmented w_k.
- **Response.** `R_k` = 100 × log(P at the first local close strictly after the event date ÷ P at the last local close strictly before the event date). It is computed on the market's own trading calendar, from raw adjusted prices. The window spans the event day and the next day, so it contains the announcement in every time zone. Weekend events map naturally.

## Stock-level variables (from the pre-event network)

- `w_k`: the stock's foreign exposure (lag-augmented partial R²).
- `N_k`: neighbour exposure, Σ_j |ρ_kj| w_j / Σ_j |ρ_kj| over the stock's glasso neighbours. Isolated nodes are dropped, and their number is reported.
- `s_k`: strength, Σ_j |ρ_kj|.

All three are standardised over the pooled sample.

## Model

```
R_kce = α_ce + β1·S_e·w_k + β2·S_e·N_k + β3·S_e·s_k + γ1·w_k + γ2·N_k + γ3·s_k + ε
```

`α_ce` is the country × event fixed effect. It absorbs the country's average response, including the main effect of the shock. Identification therefore comes from differences between stocks in the same market on the same event.

## Hypothesis and decision rule

- **HF1 (primary):** β2 < 0. A hawkish surprise lowers the prices of stocks with internationally exposed neighbours by more, conditional on the stock's own exposure and connectedness. One-sided test at 5%, with standard errors clustered by event (110 clusters). **Supported** only if, in addition, the observed β2 lies below the 5th percentile of **both** placebo distributions below.
- **Expected but not decisive:** β1 < 0, i.e. directly exposed stocks respond more.

## Placebos (pre-specified)

- **P1 (network):** replace each pre-event network by a degree-preserving rewiring (double-edge swaps, |ρ| weights carried with the edges), recompute N_k, re-estimate. 200 draws.
- **P2 (timing):** assign the 110 shock values in random order to 110 random non-event trading days (excluding ±3 days around any event), recompute responses and networks for those days, re-estimate. 200 draws.

## Robustness (reported regardless of outcome)

- SEs two-way clustered by event and country.
- Wild cluster bootstrap over events.
- The secondary shock series (JK pure monetary).
- Excluding the March 2020 events.
- Unweighted neighbour exposure (simple mean over neighbours).
- Sector × event fixed effects in place of country × event.

## What would not be claimed

- The design identifies differential responses within markets, not total absorption by markets.
- Partial-correlation neighbours are statistical, not contractual. P1 tests whether the specific wiring matters beyond the degree sequence; it does not establish a causal channel.
