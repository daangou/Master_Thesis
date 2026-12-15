# Country Sample Selection Rule
*Daan Gouwy · MSc Thesis · TU Eindhoven / JADS*
*Pre-committed: June 2026 — fixed before re-estimation, see §5*

This document fixes, in advance, which countries enter the panel and why. It exists so that the sample is determined by an external, citable rule rather than by which set of countries happens to produce significant coefficients. The full sample produced by this rule is reported regardless of the results, and the original 15-country panel is reported as a subsample.

---

## 1. The rule (one sentence)

> The panel consists of **every MSCI Developed Market for which a representative, investable national benchmark equity index is available on Datastream and meets a minimum data-coverage threshold**, extended by a **fixed, pre-specified set of three large emerging markets** (Brazil, India, Mexico) carried over from the original proposal.

## 2. Inclusion criteria (in order)

1. **Classification frame — MSCI Developed Markets.** The sampling frame is the MSCI Developed Markets list, which is governed by MSCI's published Market Classification Framework (economic development; size & liquidity; market accessibility). Using an index provider's own classification makes membership exogenous to this study. As of the June 2025 review the 23 DM countries are: Australia, Austria, Belgium, Canada, Denmark, Finland, France, Germany, Hong Kong, Ireland, Israel, Italy, Japan, Netherlands, New Zealand, Norway, Portugal, Singapore, Spain, Sweden, Switzerland, United Kingdom, United States.

2. **Investability / data-consistency filter — a representative national benchmark index must be available on Datastream.** The constituent universe for every country is recovered from Datastream's constituent lists for the broadest available national benchmark index (e.g., S&P 500 / Russell 3000 for the USA, FTSE All-Share for the UK, HDAX for Germany, TOPIX for Japan). For the data-generating process to be *identical* across countries, every market must have a Datastream index with sufficient coverage and liquidity. This replaces the previous iShares single-country ETF filter; it transparently excludes DM markets whose national benchmark is not available or not liquid enough on Datastream, historically **Norway** and **Portugal**.

3. **Size / coverage filter — estimability of the domestic network.** Because the domestic topology is a GLASSO partial-correlation network estimated on a rolling window, a market must have enough liquid constituents to estimate that network. We require **≥ 20 usable constituents** with **≥ 5 years of daily price coverage**. To respect the Datastream 10-million-data-point monthly limit, the per-country universe is capped at **60 stocks** (top 60 by market cap from the chosen benchmark; all constituents are kept if the benchmark has ≤ 60). Markets failing the threshold at run time are dropped and listed explicitly in the data appendix.

4. **Emerging-market extension — fixed and pre-specified.** Three large emerging markets used in the original proposal and standard in the connectedness literature — **Brazil, India, Mexico** — are retained. They are *not* selected on results; the set is fixed here. Following Billio et al. (2016), the **developed-market panel is the baseline** and the **developed + EM panel is reported as an extension**, so the developed-only and extended specifications are shown side by side.

## 3. Resulting sample

**Developed markets with a Datastream benchmark index (target 21):**
Australia, Austria, Belgium, Canada, Denmark, Finland, France, Germany, Hong Kong, Ireland, Israel, Italy, Japan, Netherlands, New Zealand, Singapore, Spain, Sweden, Switzerland, United Kingdom, United States.

**Excluded DM (no usable Datastream benchmark):** Norway, Portugal.

**Fixed emerging-market extension:** Brazil, India, Mexico.

**Markets not in the pre-committed rule:** South Korea is *not* included, even though it is an MSCI Developed Market and has a Datastream benchmark. Keeping the sample fixed to the original rule preserves the pre-commitment in §5.

This yields a **developed-market baseline of 21** and an **extended panel of 24**. The exact count at run time is whatever survives the §2.3 coverage filter, reported transparently.

## 4. Justification from the literature

- **Index-provider classification as the frame:** MSCI Market Classification Framework (2025). Using it makes inclusion exogenous.
- **National benchmarks as MSCI proxies:** Broad national benchmark indices (e.g., S&P 500, FTSE All-Share, TOPIX, DAX/HDAX) are the standard unit of analysis in cross-country connectedness studies and are highly correlated with the corresponding MSCI country indexes. See Diebold & Yilmaz (2009, 2012, 2014), Forbes & Rigobon (2002), and King & Wadhwani (1990).
- **Datastream as a data source:** Ince & Porter (2006) review the quality of individual equity data from Thomson Datastream and recommend careful code validation; the mapping here uses Datastream's own constituent codes, avoiding ad-hoc ticker crosswalks.
- **Developed-baseline + EM-extension structure:** Billio et al. (2016) use 15 developed markets; reporting a developed baseline plus an emerging extension mirrors standard practice.
- **Sample size is squarely in range:** Diebold & Yilmaz (2009) use 7 developed + 12 emerging = 19; G20-style connectedness studies (e.g. Naeem et al.) use ~19; 20–25 markets is the conventional band for cross-country equity-connectedness work.

## 5. Pre-commitment statement

This rule is fixed **before** re-estimating the expanded panel. The sample it produces is reported in full irrespective of statistical significance. The original 15-country panel is reported as a subsample for comparability. Countries are **not** added, dropped, or swapped on the basis of whether they move any coefficient or p-value. Any deviation from this rule (e.g. a market dropped by the §2.3 coverage filter) is documented explicitly in the data chapter.

## 6. References

- MSCI Market Classification Framework (June 2025). https://www.msci.com/indexes/index-resources/market-classification
- Billio, M., Getmansky, M., Lo, A. W., & Pelizzon, L. (2012); Billio et al. (2016).
- Diebold, F. X., & Yilmaz, K. (2009, 2012, 2014).
- Forbes, K. J., & Rigobon, R. (2002). No contagion, only interdependence: Measuring stock market comovements. *Journal of Finance*, 57(5), 2223–2261.
- Ince, O. S., & Porter, R. B. (2006). Individual equity return data from Thomson Datastream: Handle with care! *Journal of Financial Research*, 29(4), 463–479.
- King, M. A., & Wadhwani, S. (1990). Transmission of volatility between stock markets. *Review of Economic Studies*, 57(1), 3–41.
- Naeem, Chatziantoniou, Gabauer & Karim (2024).
- Pukthuanthong, K., & Roll, R. (2009).

## 7. Amendment — data source (2026-08-05)

**Amended before any estimation on this panel.** The §2.2 source clause specified Datastream constituent lists and total-return indices. No Datastream seat became available (`Data/datastream_exports/` was never populated), so the source clause is amended as follows; **the country set, the 60-stock cap, and the §2.3 coverage thresholds (≥ 20 constituents, ≥ 5 years) are unchanged.**

- **Constituent universe:** holdings of the single-country **iShares MSCI ETF** for each market (identical instrument type across all 24 markets, so the selection rule is uniform — an improvement over per-country national benchmarks, which mix index construction rules across markets).
- **Prices:** Yahoo Finance daily adjusted closes (splits + dividends), **local currency** (Raddant & Kenett 2021 fn. 3: USD returns would inject the dollar as a common factor into every stock).
- **Screening:** the Raddant & Kenett (2021) exclusion rules (halt > 10 consecutive days; stale price/volume > 8 % of days; per-currency penny floor; twin-stock removal), applied uniformly by `Code/01_rk_clean.py` — serving the role Ince & Porter (2006) screening plays for Datastream data.
- **Exclusions by the amended rule:** Norway and Portugal remain excluded (no iShares single-country MSCI ETF — same markets the Datastream clause excluded). South Korea remains excluded (§3).
- **The 60-stock cap is retained** although the Datastream download limit no longer binds: relaxing a pre-registered threshold after the fact invites exactly the criticism this document exists to prevent, and the GLASSO stage requires n ≥ ~1.5·p per estimation window regardless (see `PIPELINE_AND_NETWORK_AUDIT.md` §B.3).
- **Survivorship:** constituents are point-in-time as of the sample end with the sample start chosen by a drop-out analysis (R&K §2 design). This is stated openly in the data chapter.

Implementation: `Code/01_thesis24_config.py` run through `Code/01_rk_data_pipeline.py` (`RK_CONFIG=01_thesis24_config.py`); outputs under `Data/thesis24/`. The R&K 15-market panel (`Data/rk/`) is reported as a **separate replication exercise**, not as a change to this sample.
