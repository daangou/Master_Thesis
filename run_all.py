"""run_all.py -- reproduce the thesis from the files in this repository.

    uv run python run_all.py              # stage 'analysis' (default): every table, figure and
                                          #   number in Chapters 5-6 from the stored panels (~1 h)
    uv run python run_all.py build        # stage 'build': rebuild the panels from the stored raw
                                          #   prices (Data/thesis24/raw), then run 'analysis' (~2-3 h)
    uv run python run_all.py oos          # out-of-sample test (H1-R) from Data/thesis24_ext/raw
    uv run python run_all.py <stage> --dry-run   # print the commands only

Data collection itself (Yahoo Finance downloads, Code/01_rk_data_pipeline.py and
Code/01d_extend_prices.py) is NOT run by default: Yahoo's history is revised over time, so a fresh
download will not reproduce the stored raw prices exactly. See README.md.
Every step is run from the repository root.
"""
import shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = [sys.executable, "-W", "ignore"]
P = "Data/thesis24_panel"

BUILD = [
    ["Code/01c_prepare_t24_panel.py"],
    ["Code/02p_indices_spillovers.py", "--data-dir", P],
    ["Code/02q_decompositions.py", "--data-dir", P],
    ["Code/02w_weekly_spillovers.py", "--data-dir", P],
    ["Code/02w_weekly_spillovers.py", "--data-dir", P, "--window", "104", "--tag", "_w104"],
    ["Code/02w_weekly_spillovers.py", "--data-dir", P, "--israel-own", "--tag", "_isr"],
    ["Code/03_network_panel.py", "--data-dir", P, "--n-stocks", "20", "--strict-n", "--jobs", "4",
     "--out", "Results/network_panel_t24_A2_N20_cf.csv"],
    ["Code/03_network_panel.py", "--data-dir", P, "--n-stocks", "17", "--strict-n", "--jobs", "4",
     "--out", "Results/network_panel_t24_A2_N17.csv"],
    ["Code/03_network_panel.py", "--data-dir", P, "--n-stocks", "20", "--strict-n", "--jobs", "4",
     "--stars-beta", "0.05", "--out", "Results/sens_beta005.csv"],
    ["Code/03_network_panel.py", "--data-dir", P, "--n-stocks", "20", "--strict-n", "--jobs", "4",
     "--stars-beta", "0.15", "--out", "Results/sens_beta015.csv"],
    ["Code/03_network_panel.py", "--data-dir", P, "--n-stocks", "20", "--strict-n", "--jobs", "4",
     "--window", "500", "--out", "Results/sens_win500.csv"],
    "COPY_CF",
    ["Code/03b_merge_singlelayer_panel.py", "--topo", "Results/network_panel_t24_A2_N20.csv",
     "--dv", f"{P}/dependent_variable_weekly.csv", "--out", "Data/panel_A2_N20_weekly.csv"],
    ["Code/03b_merge_singlelayer_panel.py", "--topo", "Results/network_panel_t24_A2_N20.csv",
     "--dv", f"{P}/dependent_variable_spillovers.csv", "--out", "Data/panel_A2_N20_daily.csv"],
    ["Code/03b_merge_singlelayer_panel.py", "--topo", "Results/network_panel_t24_A2_N20.csv",
     "--dv", f"{P}/dependent_variable_weekly_w104.csv", "--out", "Data/panel_A2_N20_w104.csv"],
    ["Code/03b_merge_singlelayer_panel.py", "--topo", "Results/network_panel_t24_A2_N20.csv",
     "--dv", f"{P}/dependent_variable_weekly_isr.csv", "--out", "Data/panel_A2_N20_isr.csv"],
    ["Code/03b_merge_singlelayer_panel.py", "--topo", "Results/network_panel_t24_A2_N17.csv",
     "--dv", f"{P}/dependent_variable_weekly.csv", "--out", "Data/panel_A2_N17_weekly.csv"],
    ["Code/06_merge_macro_controls.py", "--panel", "Data/panel_A2_N20_weekly.csv",
     "--out", "Data/panel_A2_N20_weekly_macro.csv"],
    ["Code/06_merge_macro_controls.py", "--panel", "Data/panel_A2_N17_weekly.csv",
     "--out", "Data/panel_A2_N17_weekly_macro.csv"],
    ["Code/40_dump_networks.py", "--jobs", "4"],
    ["Code/41_firm_fomc.py"],
]

OOS = [
    ["Code/01c_prepare_t24_panel.py", "--raw-dir", "Data/thesis24_ext/raw", "--out", "Data/thesis24_ext_panel",
     "--end", "2026-10-31"],
    ["Code/02p_indices_spillovers.py", "--data-dir", "Data/thesis24_ext_panel"],
    ["Code/03_network_panel.py", "--data-dir", "Data/thesis24_ext_panel", "--n-stocks", "20", "--strict-n",
     "--jobs", "4", "--out", "Results/network_panel_t24_ext_N20.csv"],
    ["Code/03b_merge_singlelayer_panel.py", "--topo", "Results/network_panel_t24_ext_N20.csv",
     "--dv", "Data/thesis24_ext_panel/dependent_variable_spillovers.csv", "--out", "Data/master_thesis_panel_t24_ext.csv"],
    ["Code/34_h1r_out_of_sample.py"],
]

W = f"{P}/dependent_variable_weekly_clustered.csv"
ANALYSIS = [
    ["Analysis/a20_amended.py", "--panel", "Data/panel_A2_N20_weekly_macro.csv", "--clustered", W, "--label", "primary"],
    ["Analysis/a30_thesis_numbers.py"],
    ["Analysis/a31_tables.py"],
    ["Analysis/a32_qr.py"],
    ["Analysis/a21_amended_extras.py"],
    ["Code/33_directional_tests.py", "--decomp", f"{P}/spillover_decompositions.csv",
     "--topo", "Data/panel_A2_N20_daily.csv", "--out", "Analysis/A2/a33_directional_tests.txt"],
    ["Analysis/a40_supplementary_checks.py"],
    ["Analysis/a41_construction_sensitivity.py", "Results/network_panel_t24_A2_N20.csv",
     "Results/sens_beta005.csv", "Results/sens_beta015.csv", "Results/sens_win500.csv"],
    ["Analysis/a43_bounds_speccurve.py"],
    ["Analysis/a44_common_factor.py"],
    ["Analysis/a45_placebo_inference.py", "--draws", "600"],
    ["Analysis/a46_contagion_per_sender.py"],
    ["Analysis/a47_regime_lags.py"],
    ["Analysis/a48_null_degeneracy.py"],
    ["Analysis/a49_gateway_permutation.py"],
    ["Analysis/a50_robustness_table.py"],
    ["Analysis/a51_supplementary.py"],
    ["Analysis/a42_figures.py"],
]


def run(steps, dry):
    for st in steps:
        if st == "COPY_CF":
            print("$ copy Results/network_panel_t24_A2_N20_cf.csv -> Results/network_panel_t24_A2_N20.csv")
            if not dry:
                shutil.copy(ROOT / "Results/network_panel_t24_A2_N20_cf.csv", ROOT / "Results/network_panel_t24_A2_N20.csv")
            continue
        print("$ python " + " ".join(st), flush=True)
        if dry:
            continue
        t = time.time()
        log = ROOT / "logs" / (Path(st[0]).stem + ".log")
        log.parent.mkdir(exist_ok=True)
        with open(log, "a", encoding="utf-8") as fh:
            rc = subprocess.call(PY + st, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        print(f"  -> exit {rc}, {time.time() - t:.0f}s, log: {log.relative_to(ROOT)}", flush=True)
        if rc != 0:
            sys.exit(f"step failed: {st[0]} (see {log})")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry-run" in sys.argv
    stage = args[0] if args else "analysis"
    if stage == "build":
        run(BUILD, dry); run(ANALYSIS, dry)
    elif stage == "oos":
        run(OOS, dry)
    elif stage == "analysis":
        run(ANALYSIS, dry)
    else:
        sys.exit(__doc__)
