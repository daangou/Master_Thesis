"""
PRE-COMMITTED 24-COUNTRY THESIS SAMPLE — CONFIGURATION
======================================================
Author: Daan Gouwy · MSc Thesis · TU Eindhoven / JADS
Created: August 2026

Run the shared acquisition pipeline under this config with:

    RK_CONFIG=01_thesis24_config.py python Code/01_rk_data_pipeline.py --probe
    RK_CONFIG=01_thesis24_config.py python Code/01_rk_data_pipeline.py --universe
    RK_CONFIG=01_thesis24_config.py python Code/01_rk_data_pipeline.py --download
    RK_CONFIG=01_thesis24_config.py python Code/01_rk_data_pipeline.py --dropout
    RK_CONFIG=01_thesis24_config.py python Code/01_rk_data_pipeline.py --build

PowerShell:
    $env:RK_CONFIG = "01_thesis24_config.py"
    python Code\\01_rk_data_pipeline.py --probe

WHAT THIS IS
------------
This module redefines ONLY the sample frame on top of `01_rk_config.py`:
the country set becomes the pre-committed panel of SAMPLE_SELECTION_RULE.md
(21 MSCI Developed Markets + the fixed EM extension Brazil/India/Mexico),
and outputs land under Data/thesis24/ instead of Data/rk/. Every cleaning
rule, calendar rule, return definition and threshold is inherited unchanged
from the R&K config, so the replication panel and the thesis panel are
built by IDENTICAL code and differ only in membership. That symmetry is
itself a robustness argument: any difference in results between the two
panels is attributable to the sample, not the pipeline.

GROUNDING (for the data chapter)
--------------------------------
* Sampling frame: the MSCI Market Classification Framework governs DM
  membership, making inclusion exogenous to this study (see
  SAMPLE_SELECTION_RULE.md §2.1). The DM-baseline + fixed-EM-extension
  structure follows Billio et al. (2016); the panel size (24) sits in the
  conventional 20–25 band of the cross-country connectedness literature
  (Diebold & Yilmaz 2009 use 19).
* Constituent universe: single-country iShares MSCI ETF holdings. Using
  the SAME instrument type for every market makes the selection rule
  identical across countries — an advantage over mixed per-country
  benchmarks (cf. Raddant & Kenett 2021, who mix S&P 500 / FTSE 350 /
  top-500-by-cap). The ETF holdings ARE the investable MSCI single-country
  universe, which is closer to the MSCI frame than any national benchmark
  proxy the Datastream route would have used.
* Prices: Yahoo Finance adjusted closes (splits + dividends), local
  currency. Local currency avoids injecting the USD as a common factor
  into every stock (Raddant & Kenett 2021, fn. 3; cf. Forbes & Rigobon
  2002 on common-factor contamination).
* Screening: the R&K exclusion rules (halt > 10 consecutive days, stale
  price/volume > 8% of days, penny floor, twin stocks) play the role that
  Ince & Porter (2006) screening plays for Datastream data: mechanical
  removal of padded, non-trading and erroneous series, applied uniformly.
* Survivorship: point-in-time-at-end constituents (R&K design). The
  drop-out analysis (`--dropout`) chooses the sample start by measuring
  attrition per extra half-year of history, exactly as in R&K §2. State
  this openly in the data chapter; do not let the reader assume a
  survivorship-free union.

DEVIATION FROM THE PRE-REGISTERED RULE (declare in the thesis)
--------------------------------------------------------------
The June 2026 rule specified Datastream as the source. No Datastream seat
materialised, so the source clause is amended (2026-08-05, before any
estimation on this panel — see SAMPLE_SELECTION_RULE.md §7) to iShares +
Yahoo. The COUNTRY SET, the 60-stock cap and the ≥20-constituent /
≥5-year coverage thresholds are unchanged from the pre-registered rule.
The cap is retained even though the Datastream download limit no longer
binds, because (a) changing a pre-registered threshold post hoc invites
exactly the criticism the rule exists to prevent, and (b) the GLASSO
estimation stage needs n ≥ ~1.5·p per window (PIPELINE_AND_NETWORK_AUDIT
§B.3), which a 60-name universe already strains.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# ── Inherit everything from the R&K config ──────────────────────────────────
_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "rk_base_config", _HERE / "01_rk_config.py")
_base = importlib.util.module_from_spec(_spec)
sys.modules["rk_base_config"] = _base
_spec.loader.exec_module(_base)
globals().update({k: v for k, v in vars(_base).items()
                  if not k.startswith("_") and k != "annotations"})

# ── Overrides ───────────────────────────────────────────────────────────────

# Everything below lands in Data/thesis24/, leaving Data/rk/ and the legacy
# Data/*.csv untouched, so all three panels can be compared.
OUTPUT_SUBDIR = "thesis24"

# The pre-committed sample: 21 MSCI DM with an iShares single-country MSCI
# ETF (Norway and Portugal excluded by the rule — no iShares fund) plus the
# fixed EM extension Brazil / India / Mexico. South Korea deliberately NOT
# added (SAMPLE_SELECTION_RULE.md §3). `cap` = pre-registered 60-stock cap,
# top-60 by market capitalisation; countries whose ETF holds fewer names
# keep everything. `rk_n` is not applicable outside the replication.
_CAP = 60
RK_COUNTRIES: dict[str, dict] = {
    # ── MSCI Developed Markets (21) ─────────────────────────────────────
    "Australia":   {"iso": "AUS", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Australia (EWA) holdings"},
    "Austria":     {"iso": "AUT", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Austria (EWO) holdings"},
    "Belgium":     {"iso": "BEL", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Belgium (EWK) holdings"},
    "Canada":      {"iso": "CAN", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Canada (EWC) holdings"},
    "Denmark":     {"iso": "DNK", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Denmark (EDEN) holdings"},
    "Finland":     {"iso": "FIN", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Finland (EFNL) holdings"},
    "France":      {"iso": "FRA", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI France (EWQ) holdings"},
    "Germany":     {"iso": "DEU", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Germany (EWG) holdings"},
    "Hong Kong":   {"iso": "HKG", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Hong Kong (EWH) holdings"},
    "Ireland":     {"iso": "IRL", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Ireland (EIRL) holdings"},
    "Israel":      {"iso": "ISR", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Israel (EIS) holdings"},
    "Italy":       {"iso": "ITA", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Italy (EWI) holdings"},
    "Japan":       {"iso": "JPN", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Japan (EWJ) holdings"},
    "Netherlands": {"iso": "NLD", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Netherlands (EWN) holdings"},
    "New Zealand": {"iso": "NZL", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI New Zealand (ENZL) holdings"},
    "Singapore":   {"iso": "SGP", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Singapore (EWS) holdings"},
    "Spain":       {"iso": "ESP", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Spain (EWP) holdings"},
    "Sweden":      {"iso": "SWE", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Sweden (EWD) holdings"},
    "Switzerland": {"iso": "CHE", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Switzerland (EWL) holdings"},
    "UK":          {"iso": "GBR", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI United Kingdom (EWU) holdings"},
    "USA":         {"iso": "USA", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI USA (EUSA) holdings"},
    # ── Fixed EM extension (pre-specified; Billio et al. 2016 structure) ─
    "Brazil":      {"iso": "BRA", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Brazil (EWZ) holdings"},
    "India":       {"iso": "IND", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI India (INDA) holdings"},
    "Mexico":      {"iso": "MEX", "cap": _CAP, "rk_n": None,
                    "benchmark": "iShares MSCI Mexico (EWW) holdings"},
}

# China is not in the pre-committed sample; make sure nothing routes to it.
CHINA_SOURCE = "csv"   # inert: "China" is not a key of RK_COUNTRIES

# Penny-stock floors for the markets not covered by the R&K config, in
# LOCAL currency as quoted by Yahoo, applied to the median close.
# Verify quote units on first --build (Israel: Yahoo quotes .TA in ILS,
# but TASE natively quotes in agorot — check one name by hand).
PENNY_PRICE_FLOOR = dict(_base.PENNY_PRICE_FLOOR)
PENNY_PRICE_FLOOR.update({
    "Austria": 1.0, "Belgium": 1.0, "Finland": 1.0, "Ireland": 1.0,
    "Italy": 1.0, "Switzerland": 1.0, "New Zealand": 0.5,
    "Denmark": 5.0,   # DKK
    "Sweden": 5.0,    # SEK
    "Israel": 1.0,    # ILS — verify unit, see note above
    "Mexico": 5.0,    # MXN
})

# Coverage thresholds from the pre-registered rule (§2.3): a market must
# retain ≥ 20 usable constituents with ≥ 5 years of coverage after
# cleaning, or it is dropped and listed in the data appendix. The
# per-stock coverage fraction is inherited (MIN_COVERAGE_FRACTION).
MIN_CONSTITUENTS_PER_MARKET = 20
MIN_YEARS_COVERAGE = 5.0

# Calendar anchors inherited: London AND New York open (both in-sample).
# Start chosen by --dropout, exactly as in the replication branch, so the
# two panels are built symmetrically.

# End-of-sample = the selection point of the point-in-time-at-end universe.
# The pre-committed target period is 2000-2023 (METHODOLOGY_v3 §1.7), the
# existing DY spillover series ends 2023-12, and the research period does
# not extend past 2023 — so the universe is the Wayback holdings snapshot
# closest to 2023-12-31, and prices stop there.
SAMPLE_END = "2023-12-31"
