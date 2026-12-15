"""
03b_merge_singlelayer_panel.py
================================
Joins the single-layer GLASSO topology metrics (produced by
03_network_panel.py) with the Diebold-Yilmaz spillover dependent variable,
and renames columns to the schema Code/07_regression_singlelayer.R expects.

WHY THIS SCRIPT EXISTS
-----------------------
The pipeline used to go straight from a (now-missing) `03_network_metrics.R`
to `Data/master_thesis_panel_data.csv`, already merged with the spillover DV
and already in the column names 07_regression_singlelayer.R reads. The
rebuilt `03_network_panel.py` only does the network-construction half - it
writes topology measures under its own snake_case column names (kappa,
coreness, degree_gini, eca_raw, ...) and does NOT merge in
Spillover_Reception at all. This script closes that gap without touching
03_network_panel.py's estimation logic or 07_regression_singlelayer.R's
regression logic - it only reshapes the join, exactly the same role
05_merge_multilayer_panel.py plays for the multilayer arm.

TEMPORAL LAG (same convention as 05_merge_multilayer_panel.py)
-----------------------------------------------------------------
Topology at month t is matched against spillover at month t+1: "does the
architecture of the domestic market at month t forecast the amount of
cross-border spillover the country absorbs in month t+1?" This mirrors what
the old 03_singlelayer_network_metrics.R did internally (see
05_merge_multilayer_panel.py's docstring) and what 07_regression_singlelayer.R
was written against. The last month per country is dropped (its t+1
spillover does not exist).

COLUMN MAPPING
--------------
    03_network_panel.py output      ->  07_regression_singlelayer.R expects
    Month ("YYYY-MM")                    Date (end-of-month date, join key)
    coreness                              Network_Coreness
    degree_gini                           Degree_Gini
    eca_raw  (or eca_capres, see below)   ECA
    mean_wk                               Market_Integration
    mean_betweenness                      Mean_Betweenness
    density                               Net_Density
    avg_clustering                        Avg_Clustering
    kappa, gateway_centrality             carried through unchanged - not
                                           read by 07_regression_singlelayer.R
                                           today, but HYPOTHESIS_AUDIT.md
                                           recommends GatewayCentrality as
                                           H1 CO-PRIMARY alongside ECA, and
                                           kappa as the H3 robustness check
                                           for Degree-Gini. Both are in the
                                           output so 07's model spec can be
                                           extended to use them without
                                           another merge.

ECA CHOICE (--eca-col, default eca_raw)
----------------------------------------
HYPOTHESIS_AUDIT.md defines ECA operationally as the *plain* correlation
corr(BC_k, w_k) (Nicosia & Latora 2015) - that is `eca_raw` in
03_network_panel.py's output, not the cap-residualized `eca_capres`
("item 16", a further refinement not part of the audited definition). This
script therefore maps eca_raw -> ECA by default. Pass --eca-col eca_capres
to use the cap-residualized version instead as a documented robustness
choice, not a silent swap.

Inputs
  Results/network_panel_v2.csv (or --topo)      produced by 03_network_panel.py
  Data/dependent_variable_spillovers.csv
    (or --dv / $THESIS_DATA_DIR)                produced by 02_build_indices_and_spillovers.R

Output
  Data/master_thesis_panel_data_v2.csv (or --out)
    Deliberately NOT the legacy Data/master_thesis_panel_data.csv path -
    that file is a stale (pre-rebuild, wrong-sample) artifact from the old
    R step 03. Pass --out Data/master_thesis_panel_data.csv explicitly once
    you're ready to make this the canonical panel.

Run:
  python Code/03b_merge_singlelayer_panel.py \\
      --topo Results/network_panel_v2.csv \\
      --dv Data/yahoo_nl_network/dependent_variable_spillovers.csv \\
      --out Data/master_thesis_panel_data_v2.csv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
THESIS_ROOT = SCRIPT_DIR.parent

RENAME = {
    "coreness": "Network_Coreness",
    "degree_gini": "Degree_Gini",
    "mean_wk": "Market_Integration",
    "mean_betweenness": "Mean_Betweenness",
    "density": "Net_Density",
    "avg_clustering": "Avg_Clustering",
    # Null-normalised topology (03_network_panel.null_normalise). These are
    # the measures the H1/H2 tests should use: the raw statistics are
    # confounded with graph size and edge count. Coreness_Z is coreness
    # against a DEGREE-PRESERVING null, so it cannot be contaminated by the
    # degree concentration H2 is about; Degree_Gini_Z is concentration
    # against an Erdos-Renyi null of the same n and m.
    "coreness_z_deg": "Coreness_Z",
    "coreness_z_er": "Coreness_Z_ER",
    "degree_gini_z_er": "Degree_Gini_Z",
    "kappa_z_er": "Kappa_Z",
    "avg_clustering_z_deg": "Avg_Clustering_Z",
    "largest_comp_share_z_deg": "Largest_Comp_Share_Z",
}

REQUIRED_FOR_REGRESSION = [
    "Country", "Date", "Spillover_Reception", "ECA", "Network_Coreness",
    "Degree_Gini", "Market_Integration", "Mean_Betweenness", "Net_Density",
    "Avg_Clustering",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--topo", type=Path,
                    default=THESIS_ROOT / "Results" / "network_panel_v2.csv",
                    help="03_network_panel.py output CSV")
    ap.add_argument("--dv", type=Path, default=None,
                    help="dependent_variable_spillovers.csv (default: "
                         "$THESIS_DATA_DIR/dependent_variable_spillovers.csv, "
                         "falling back to Data/dependent_variable_spillovers.csv "
                         "- same env var 02_build_indices_and_spillovers.R uses)")
    ap.add_argument("--out", type=Path,
                    default=THESIS_ROOT / "Data" / "master_thesis_panel_data_v2.csv",
                    help="output path (NOT the legacy master_thesis_panel_data.csv "
                         "by default - see module docstring)")
    ap.add_argument("--eca-col", default="eca_raw", choices=["eca_raw", "eca_capres"],
                    help="which 03_network_panel.py column becomes ECA "
                         "(default eca_raw, matching HYPOTHESIS_AUDIT.md's "
                         "corr(BC_k, w_k) definition; eca_capres is a "
                         "documented robustness alternative, not the default)")
    args = ap.parse_args()

    dv_path = args.dv
    if dv_path is None:
        data_dir = Path(os.environ.get("THESIS_DATA_DIR", THESIS_ROOT / "Data"))
        dv_path = data_dir / "dependent_variable_spillovers.csv"

    for f in (args.topo, dv_path):
        if not f.exists():
            raise SystemExit(
                f"[err] missing input: {f}\n"
                "      Run 03_network_panel.py (topology) and "
                "02_build_indices_and_spillovers.R (spillovers) first."
            )

    print(f"[+] loading topology metrics ... {args.topo}")
    topo = pd.read_csv(args.topo)
    if "Month" not in topo.columns or "Country" not in topo.columns:
        raise SystemExit(
            f"[err] {args.topo} is missing Month/Country columns - is this "
            "really a 03_network_panel.py output file?"
        )
    if args.eca_col not in topo.columns:
        raise SystemExit(f"[err] {args.topo} has no column {args.eca_col!r}")

    topo = topo.rename(columns=RENAME)
    topo["ECA"] = topo[args.eca_col]
    # Month is "YYYY-MM"; Date must be the end-of-month date to match the
    # spillover file's convention (as.Date(Year_Month, frac=1) in step 02).
    topo["Date"] = (pd.to_datetime(topo["Month"], format="%Y-%m")
                     + pd.offsets.MonthEnd(0))
    topo["Period"] = topo["Month"]

    print(f"[+] loading DY spillovers   ... {dv_path}")
    dy = pd.read_csv(dv_path)
    dy["Period"] = pd.to_datetime(dy["Date"]).dt.strftime("%Y-%m")
    dy = dy[["Country", "Period", "Spillover_Reception"]].copy()

    # TEMPORAL LAG: shift spillover BACK by one month within each country, so
    # the row for (Country, Period=t) carries Spillover_{t+1}. Same
    # convention as 05_merge_multilayer_panel.py.
    dy = dy.sort_values(["Country", "Period"]).reset_index(drop=True)
    dy["Spillover_Reception"] = dy.groupby("Country")["Spillover_Reception"].shift(-1)
    n_leadable = dy["Spillover_Reception"].notna().sum()
    print(f"[+] applying t+1 lead: {n_leadable} matchable (Country, Period) keys "
          f"(last month of each country drops out)")

    print("[+] left-joining on (Country, Period) with t+1 spillover ...")
    merged = topo.merge(dy, on=["Country", "Period"], how="left")

    before = len(merged)
    merged = merged.dropna(subset=["Spillover_Reception"]).reset_index(drop=True)
    dropped = before - len(merged)
    print(f"[+] dropped {dropped} rows with missing t+1 spillover "
          f"(should be roughly n_countries for a balanced panel)")

    missing_cols = [c for c in REQUIRED_FOR_REGRESSION if c not in merged.columns]
    if missing_cols:
        print(f"[WARN] output is missing columns 07_regression_singlelayer.R "
              f"needs: {missing_cols}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(f"\n[OK] wrote {args.out}  ({len(merged)} rows x {len(merged.columns)} cols)")
    print(f"     Each row: topology at Period t -> Spillover_Reception at t+1")
    print(f"     ECA sourced from: {args.eca_col}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
