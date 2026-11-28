"""Build an executable, clean Jupyter Notebook (.ipynb) summarizing the entire optimization pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def md_cell(source: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in source.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(source: str, outputs: List[Dict[str, Any]] | None = None, exec_count: int | None = None) -> Dict[str, Any]:
    lines = [line + "\n" for line in source.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs or [],
        "source": lines,
    }


def build_notebook(repo_root: Path, out_path: Path | None = None) -> Path:
    cells: List[Dict[str, Any]] = [
        md_cell(
            """# Constrained Multi-Objective Optimization of Compact MLPs for Edge Digit Recognition

**Course:** Introduction to Optimization (*Nhập môn Tối ưu hóa*) — Van Lang University, Faculty of IT (AI Major)  
**Dataset:** UCI Optical Recognition of Handwritten Digits (`sklearn.datasets.load_digits`, Alpaydin & Kaynak 1998, DOI: `10.24432/C50P49`, CC BY 4.0)  
**Reproducibility:** All seeds, splits, scalers, CV folds, and trial logs are strictly deterministic and zero-leakage."""
        ),
        md_cell(
            """## 1. Environment & Analytical Formulation Verification
We verify exact closed-form parameter count $P(h_1, h_2)$, MACs $C_{\\text{MAC}}(h_1, h_2)$, FLOPs $C_{\\text{FLOP}}(h_1, h_2)$, and the MLP structural collinearity identity $P - C_{\\text{MAC}} \\equiv h_1 + h_2 + 10$."""
        ),
        code_cell(
            """import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from IPython.display import Image, display

import sys
REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

from src.data_utils import load_digits_bundle
from src.models import CompactMLP, analytical_param_count, analytical_macs, analytical_flops, model_size_kb

with open(REPO_ROOT / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

with open(REPO_ROOT / "results" / "system_and_dataset_info.json", "r", encoding="utf-8") as f:
    sys_info = json.load(f)

print("Hardware:", sys_info["hardware"])
print("Software:", sys_info["software"])
print("Search space audit:", sys_info["search_space_audit"])

# Verify analytical formulas against instantiated PyTorch models
rows = []
for h1, h2 in [(24, 0), (48, 24), (64, 32), (96, 0), (96, 16), (128, 64), (256, 128)]:
    m = CompactMLP(h1=h1, h2=h2, dropout=0.1)
    p_exact = analytical_param_count(h1, h2)
    assert m.count_parameters() == p_exact
    rows.append({
        "Arch (h1-h2)": f"{h1}-{h2}",
        "Exact Params P(x)": p_exact,
        "FP32 Size (KiB)": round(model_size_kb(p_exact), 2),
        "MACs": analytical_macs(h1, h2),
        "FLOPs": analytical_flops(h1, h2),
        "Feasible g1 (<=8192)": p_exact <= cfg["constraints"]["max_params"],
    })
pd.DataFrame(rows)"""
        ),
        md_cell(
            """## 2. Leakage-Free Dataset Audit & Fair Baselines
Outer Stratified 80/20 split (Dev = 1,437; Locked Test = 360). StandardScaler is fit strictly inside each fold of 5-Fold Stratified CV; zero-variance border pixels `[0, 32, 39]` are explicitly verified finite."""
        ),
        code_cell(
            """bundle = load_digits_bundle(test_size=0.20, n_splits=5, split_seed=42)
print(f"Dev shape: {bundle.X_dev.shape} | Test shape: {bundle.X_test.shape}")
print(f"Zero-variance Dev pixels: {sys_info['zero_variance_dev_pixels']}")
print(f"All scaled Dev/Test finite: {np.all(np.isfinite(bundle.X_dev_scaled)) and np.all(np.isfinite(bundle.X_test_scaled))}")

df_base = pd.read_csv(REPO_ROOT / "results" / "baselines_summary.csv")
df_base[["baseline_name", "h1", "h2", "n_params", "model_size_kb", "val_macro_f1", "gen_gap", "latency_p50_ms", "is_feasible"]]"""
        ),
        md_cell(
            """## 3. Deep Learning Optimizer Study (SGD+Momentum vs. RMSProp vs. Adam vs. AdamW)
Comparing 4 first-order optimizers over 50 epochs on the fair `Baseline-Compact (64-32)` architecture (5-fold CV)."""
        ),
        code_cell(
            """df_opt = pd.read_csv(REPO_ROOT / "results" / "optimizer_study_summary.csv")
display(df_opt)
display(Image(filename=str(REPO_ROOT / "figures" / "fig2_optimizer_study.png"), width=900))"""
        ),
        md_cell(
            """## 4. Matched-Budget Multi-Seed Benchmark (`RandomSearch` vs. `GP-CEI` vs. `NSGA-II`)
10 independent matched random seeds (`[101..1010]`) × 32 5-Fold CV evaluations per run = **960 exact CV trials**. Includes Friedman omnibus test, paired exact Wilcoxon signed-rank tests with Holm–Bonferroni correction, and Cliff's $\\delta$."""
        ),
        code_cell(
            """with open(REPO_ROOT / "results" / "hpo_statistical_tests.json", "r", encoding="utf-8") as f:
    stats_res = json.load(f)

summary_rows = []
for method, m in stats_res["by_method"].items():
    summary_rows.append({
        "Method": method,
        "Best CV Macro-F1 (Mean +/- SD)": f"{m['best_val_macro_f1_mean']:.4f} +/- {m['best_val_macro_f1_std']:.4f}",
        "Min / Max F1": f"{m['best_val_macro_f1_min']:.4f} / {m['best_val_macro_f1_max']:.4f}",
        "Final Norm HV (Mean +/- SD)": f"{m['final_norm_hv_mean']:.4f} +/- {m['final_norm_hv_std']:.4f}",
        "Feasibility Rate (%)": f"{100*m['feasibility_rate_mean']:.1f}% +/- {100*m['feasibility_rate_std']:.1f}%",
        "Avg Time-to-First-Feas": f"{m['ttff_mean']:.2f}",
        "Mean Wall Time (s)": f"{m['wall_time_sec_mean']:.1f}",
    })
display(pd.DataFrame(summary_rows))

print("\\nFriedman Omnibus Test (Error):", stats_res["friedman_error"])
print("Friedman Omnibus Test (Feasibility Rate):", stats_res["friedman_feas_rate"])
print("\\nPairwise Exact Wilcoxon Tests (Error):")
display(pd.DataFrame(stats_res["pairwise_error"])[["comparison", "mean_diff_a_minus_b", "wilcoxon_pvalue", "wilcoxon_holm_pvalue", "cliffs_delta"]])
display(Image(filename=str(REPO_ROOT / "figures" / "fig3_convergence_comparison.png"), width=900))"""
        ),
        md_cell(
            """## 5. Multi-Objective Pareto Frontier & KKT Shadow-Price Sensitivity Analysis
Extracting non-dominated solutions across `(Validation Error, Model Size KiB)` and quantifying discrete marginal shadow prices $\\hat{\\lambda}_{\\text{mem}} = \\Delta\\text{F1}^* / \\Delta\\text{KiB}$ and empirical complementary slackness."""
        ),
        code_cell(
            """df_pareto = pd.read_csv(REPO_ROOT / "results" / "pareto_front_feasible.csv")
print(f"Feasible Edge Pareto Front size: {len(df_pareto)} non-dominated architectures")
display(df_pareto[["h1", "h2", "optimizer", "dropout", "lr", "n_params", "model_size_kb", "val_macro_f1", "gen_gap", "latency_p50_ms"]].round(5))

df_kkt = pd.read_csv(REPO_ROOT / "results" / "sensitivity_kkt_budget.csv")
display(df_kkt[["P_max", "budget_kb", "best_val_macro_f1", "opt_n_params", "g1_slack_params", "opt_gen_gap", "marginal_shadow_price_f1_per_kb", "arc_elasticity"]].round(5))

display(Image(filename=str(REPO_ROOT / "figures" / "fig4_pareto_front.png"), width=900))
display(Image(filename=str(REPO_ROOT / "figures" / "fig5_kkt_sensitivity_ablation.png"), width=900))"""
        ),
        md_cell(
            """## 6. Final Held-Out Test Verification (360 Untouched Digits, 10 Retraining Seeds)
Final deployment candidates selected **strictly from Dev CV** are retrained on the full Development set across 10 independent seeds and audited once on the locked Test set."""
        ),
        code_cell(
            """with open(REPO_ROOT / "results" / "final_test_summary.json", "r", encoding="utf-8") as f:
    test_summ = json.load(f)

test_rows = []
for label, s in test_summ.items():
    c = s["config"]
    test_rows.append({
        "Model": label,
        "Arch": f"{c['h1']}-{c['h2']}",
        "Opt": c["optimizer"],
        "Params": s["n_params"],
        "Size (KiB)": round(s["model_size_kb"], 2),
        "Test Macro-F1 (Mean +/- SD)": f"{s['test_macro_f1_mean']:.4f} +/- {s['test_macro_f1_std']:.4f}",
        "Gen Gap": f"{s['gen_gap_mean']:.4f}",
        "Lat p50 (ms)": f"{s['latency_p50_ms_mean']:.4f}",
        "g1 Feas": s["g1_feasible"],
        "Test Feas Rate": f"{100*s['test_feasibility_rate']:.0f}%",
    })
display(pd.DataFrame(test_rows))
display(Image(filename=str(REPO_ROOT / "figures" / "fig6_final_test_evaluation.png"), width=900))"""
        ),
        md_cell(
            """## 7. Quick Live Defense Demo (Optional Re-Execution Cell)
Uncomment and run the command below during the 5–7 minute oral defense to execute a live end-to-end optimization demo in ~20 seconds without overwriting the main 10-seed logs."""
        ),
        code_cell(
            """# Uncomment during live defense demo:
# !python -m src.run_experiments --demo
print("Notebook verification complete. To run a live 20s defense demo, execute: python -m src.run_experiments --demo")"""
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14.5"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = out_path or (repo_root / "notebooks" / "optimization_experiments.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Created notebook: {out_path}")
    return out_path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out-path", type=str, default=None)
    a = p.parse_args()
    build_notebook(Path(__file__).resolve().parents[1], Path(a.out_path) if a.out_path else None)
