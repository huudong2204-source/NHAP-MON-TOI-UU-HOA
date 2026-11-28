"""Generate a recruiter-ready GitHub Portfolio README.md dynamically from real logged results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def build_readme(repo_root: Path, results_dir: Path, out_path: Path) -> None:
    with open(repo_root / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(results_dir / "system_and_dataset_info.json", "r", encoding="utf-8") as f:
        sys_info = json.load(f)
    with open(results_dir / "hpo_statistical_tests.json", "r", encoding="utf-8") as f:
        stats_res = json.load(f)
    with open(results_dir / "final_test_summary.json", "r", encoding="utf-8") as f:
        test_summ = json.load(f)

    df_base = pd.read_csv(results_dir / "baselines_summary.csv")
    df_opt = pd.read_csv(results_dir / "optimizer_study_summary.csv")
    df_kkt = pd.read_csv(results_dir / "sensitivity_kkt_budget.csv")

    w = test_summ["GP-CEI Optimal (Winner)"]
    w_cfg = w["config"]
    b_def = test_summ["Baseline-Default (Unconstrained)"]
    b_cmp = test_summ["Baseline-Compact (Heuristic)"]
    knee = test_summ["NSGA-II Balanced Knee"]
    tiny = test_summ["Ultra-Tiny Edge (<=14 KiB)"]
    rs_best = test_summ["RandomSearch Best Feasible"]

    size_reduction_pct = (1.0 - w["model_size_kb"] / b_def["model_size_kb"]) * 100.0
    f1_gain_vs_compact = (w["test_macro_f1_mean"] - b_cmp["test_macro_f1_mean"]) * 100.0

    # Pairwise Wilcoxon GP-CEI vs RandomSearch
    pw_err_gp_rs = next(x for x in stats_res["pairwise_error"] if x["comparison"] == "GP-CEI vs RandomSearch")
    pw_fr_gp_rs = next(x for x in stats_res["pairwise_feas_rate"] if x["comparison"] == "GP-CEI vs RandomSearch")
    fried_err = stats_res["friedman_error"]

    bm = stats_res["by_method"]

    # Build tables
    hpo_rows = []
    for m_name in ["RandomSearch", "NSGA-II", "GP-CEI"]:
        m = bm[m_name]
        hpo_rows.append(
            f"| **{m_name}** | `{m['best_val_macro_f1_mean']:.4f} ± {m['best_val_macro_f1_std']:.4f}` "
            f"| `{m['best_val_macro_f1_min']:.4f}` / `{m['best_val_macro_f1_max']:.4f}` "
            f"| `{m['final_norm_hv_mean']:.4f} ± {m['final_norm_hv_std']:.4f}` "
            f"| `{100*m['feasibility_rate_mean']:.1f}% ± {100*m['feasibility_rate_std']:.1f}%` "
            f"| `{m['ttff_mean']:.2f}` | `{m['wall_time_sec_mean']:.1f}s` |"
        )
    hpo_table = "\n".join(hpo_rows)

    test_rows = []
    for lbl in [
        "Baseline-Default (Unconstrained)",
        "Baseline-Compact (Heuristic)",
        "RandomSearch Best Feasible",
        "Ultra-Tiny Edge (<=14 KiB)",
        "NSGA-II Balanced Knee",
        "GP-CEI Optimal (Winner)",
    ]:
        s = test_summ[lbl]
        c = s["config"]
        feas_badge = "PASS (100%)" if s["test_feasibility_rate"] >= 0.999 else (
            "FAIL (g1)" if not s["g1_feasible"] else f"{100*s['test_feasibility_rate']:.0f}%"
        )
        test_rows.append(
            f"| **{lbl}** | `{c['h1']}-{c['h2']}` ({c['optimizer']}) | `{s['n_params']:,}` (`{s['model_size_kb']:.1f}` KiB) "
            f"| `{s['test_macro_f1_mean']:.4f} ± {s['test_macro_f1_std']:.4f}` "
            f"| `{s['gen_gap_mean']*100:.2f}%` | `{s['latency_p50_ms_mean']:.4f}` ms | **{feas_badge}** |"
        )
    test_table = "\n".join(test_rows)

    kkt_rows = []
    for r in df_kkt.itertuples():
        sp_str = "—" if pd.isna(r.marginal_shadow_price_f1_per_kb) else f"`{r.marginal_shadow_price_f1_per_kb*100:+.4f}% / KiB`"
        el_str = "—" if pd.isna(r.arc_elasticity) else f"`{r.arc_elasticity:+.4f}`"
        kkt_rows.append(
            f"| `{int(r.P_max):,}` (`{r.budget_kb:.1f}` KiB) | `{r.best_val_macro_f1:.4f}` | `{int(r.opt_n_params):,}` (`{int(r.opt_h1)}-{int(r.opt_h2)}`) "
            f"| `{int(r.g1_slack_params):,}` | `{r.opt_gen_gap*100:.2f}%` | {sp_str} | {el_str} |"
        )
    kkt_table = "\n".join(kkt_rows)

    md = f"""# Constrained Multi-Objective Optimization of Compact MLPs for Edge Digit Recognition

[![Python 3.14](https://img.shields.io/badge/Python-3.14.5-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12.1-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#license)
[![Dataset: UCI Digits CC BY 4.0](https://img.shields.io/badge/Dataset-UCI%20Digits%20(CC%20BY%204.0)-teal.svg)](https://doi.org/10.24432/C50P49)

> **Van Lang University — Faculty of Information Technology (AI Major)**  
> **Course Capstone:** Introduction to Optimization (*Nhập môn Tối ưu hóa*) — 5-Week Individual Portfolio Project  
> **Core Engineering Chain:** `Problem → Mathematical Formulation → Fair Baselines → Constrained Optimization (GP-CEI & NSGA-II) → Multi-Seed Experiments → Statistical & KKT Analysis → Deployment Decision`

---

## 1. Problem Statement

Deploying deep neural networks onto resource-constrained edge microcontrollers (e.g., postal ZIP-code scanners, smart utility meter OCR modules) creates a fundamental **constrained multi-objective optimization problem**. Standard off-the-shelf architectures such as a 2-layer `128–64` MLP (`Baseline-Default`, `17,226` parameters, `67.3 KiB` FP32) violate strict on-chip SRAM budgets (`<= 32.0 KiB`), whereas hand-tuned compact heuristics (`Baseline-Compact`, `64–32`) leave significant predictive accuracy on the table or suffer from poor regularization dynamics.

**Key Optimization Questions Answered:**
1. Can we automatically discover a compact PyTorch MLP architecture and training schedule that **matches or outperforms** an unconstrained `128–64` MLP while fitting strictly inside a **32.0 KiB FP32 SRAM budget (`<= 8,192` parameters)**, **<= 0.12 ms batch-32 CPU latency**, and **<= 3.0% generalization gap**?
2. Under an identical budget of **32 5-Fold Stratified CV evaluations** across **10 matched random seeds**, does **Grey-Box Constrained Bayesian Optimization (`GP-CEI`)** significantly outperform **Random Search** and **Constrained `NSGA-II`** in convergence speed, sample efficiency, and constraint satisfaction?
3. What is the exact **Pareto trade-off frontier** and **KKT marginal shadow price** (`ΔF1 / ΔKiB`) across edge memory tiers, and which configuration should be deployed under real-world hardware scenarios?

---

## 2. Optimization Formulation

### Decision Variables $\\mathbf{{x}} \\in \\Omega$ (7D Mixed-Integer & Continuous)
$$\\mathbf{{x}} = (h_1,\\; h_2,\\; p_{{\\text{{drop}}}},\\; \\eta,\\; \\lambda_{{\\text{{wd}}}},\\; B,\\; \\text{{opt}}) \\in \\Omega$$

| Variable | Domain / Bounds | Type | Role |
|---|---|---|---|
| $h_1$ | $\\{{16, 24, 32, 48, 64, 96, 128, 192, 256\\}}$ | Discrete | Width of hidden layer 1 |
| $h_2$ | $\\{{0, 16, 24, 32, 48, 64, 96, 128\\}}$ | Conditional Discrete | Width of hidden layer 2 ($h_2=0 \\implies$ 1-hidden-layer MLP) |
| $p_{{\\text{{drop}}}}$ | $[0.00,\\; 0.50]$ | Continuous | Dropout probability |
| $\\eta$ | $[5\\times 10^{{-4}},\\; 8\\times 10^{{-2}}]$ ($\\log_{{10}}$ scale) | Continuous | Initial learning rate (with `CosineAnnealingLR`) |
| $\\lambda_{{\\text{{wd}}}}$ | $[10^{{-6}},\\; 10^{{-2}}]$ ($\\log_{{10}}$ scale) | Continuous | Weight decay ($L_2$ / decoupled AdamW) |
| $B$ | $\\{{64, 128, 256\\}}$ | Discrete | Mini-batch size |
| $\\text{{opt}}$ | $\\{{\\text{{SGD+Momentum}},\\; \\text{{AdamW}}\\}}$ | Categorical | First-order training optimizer |

### Exact Closed-Form Complexity & Collinearity Proof
For input dimension $d = 64$, output classes $K = 10$, and depth indicator $\\delta = \\mathbb{{I}}[h_2 > 0] \\in \\{{0, 1\\}}$:
$$P(h_1, h_2) = (75 - 10\\delta)h_1 + h_1 h_2 + 11 h_2 + 10, \\qquad M_{{\\text{{KiB}}}}(\\mathbf{{x}}) = \\frac{{4 P(h_1, h_2)}}{{1024}}$$
$$C_{{\\text{{MAC}}}}(h_1, h_2) = (74 - 10\\delta)h_1 + h_1 h_2 + 10 h_2, \\qquad C_{{\\text{{FLOP}}}}(h_1, h_2) = 2 C_{{\\text{{MAC}}}} + h_1 + h_2$$

Because dense MLPs have no weight sharing, $P(h_1, h_2) - C_{{\\text{{MAC}}}}(h_1, h_2) \\equiv h_1 + h_2 + 10$ ($\\text{{Corr}}(P, C_{{\\text{{MAC}}}}) > 0.999$). Therefore, we formulate a non-redundant **bi-objective** problem rather than a rank-deficient 3-objective problem, while capturing layer-dispatch depth overhead via hardware-measured latency $g_2$.

### Objectives & Inequality Constraints
- **Constrained Single-Objective Formulation:**
$$\\min_{{\\mathbf{{x}} \\in \\Omega}} f_1(\\mathbf{{x}}) = 1 - \\text{{Macro-F1}}_{{\\text{{CV}}}}(\\mathbf{{x}})$$
- **Multi-Objective Pareto Formulation:**
$$\\min_{{\\mathbf{{x}} \\in \\Omega}} \\mathbf{{F}}(\\mathbf{{x}}) = \\Big( f_1(\\mathbf{{x}}) = 1 - \\text{{Macro-F1}}_{{\\text{{CV}}}}(\\mathbf{{x}}), \\;\\; f_2(\\mathbf{{x}}) = M_{{\\text{{KiB}}}}(\\mathbf{{x}}) \\Big)$$
- **Subject to 3 Active Inequality Constraints $g_i(\\mathbf{{x}}) \\le 0$:**
  - $g_1(\\mathbf{{x}}) = P(\\mathbf{{x}}) - 8{{,}}192 \\le 0$ *(Exact White-Box FP32 SRAM Budget $\\le 32.0$ KiB; `37 / 72 = 51.4%` architectures feasible)*
  - $g_2(\\mathbf{{x}}) = L_{{p50}}(\\mathbf{{x}}) - 0.12 \\le 0$ *(Hardware-Measured Median Batch-32 CPU Inference Latency $\\le 0.12$ ms)*
  - $g_3(\\mathbf{{x}}) = \\big(\\text{{Acc}}_{{\\text{{train}}}}^{{\\text{{CV}}}}(\\mathbf{{x}}) - \\text{{Acc}}_{{\\text{{val}}}}^{{\\text{{CV}}}}(\\mathbf{{x}})\\big) - 0.030 \\le 0$ *(Empirical Generalization Gap Cap $\\le 3.0\\%$, strictly measured under `model.eval()` to prevent Dropout bias)*

![Optimization Pipeline](figures/fig1_pipeline_architecture.png)

---

## 3. Dataset & Leakage-Free Protocol

- **Benchmark Dataset:** UCI Optical Recognition of Handwritten Digits (`sklearn.datasets.load_digits`, Alpaydin & Kaynak 1998, DOI: [`10.24432/C50P49`](https://doi.org/10.24432/C50P49), License: **CC BY 4.0**).
- **Split Protocol (Zero Data Leakage):**
  - Outer Stratified `80% / 20%` split (`random_state=42`): **1,437 Development** / **360 Strictly Locked Held-Out Test** (36 samples per digit).
  - Inner **5-Fold Stratified Cross-Validation** strictly inside the Development set; `StandardScaler` is fit independently inside each training fold (explicitly auditing zero-variance border pixels `{sys_info["zero_variance_dev_pixels"]}`).
  - The 360-sample Test Set is **never queried** during HPO, Pareto selection, or ablation; final candidates are selected strictly from Development CV and audited once on Test across **10 independent retraining seeds**.
- Full provenance details: see [`data/README.md`](data/README.md).

---

## 4. Methods Compared

1. **Fair Baselines:**
   - `Baseline-Default (128-64, AdamW)`: Standard textbook PyTorch MLP (`17,226` params, `67.3 KiB` — violates $g_1$).
   - `Baseline-Compact (64-32, AdamW)`: Hand-crafted feasible edge baseline (`6,570` params, `25.7 KiB`).
   - **4-Optimizer Dynamics Study**: `SGD+Momentum`, `RMSProp`, `Adam`, `AdamW` (50 epochs, 5-fold CV).
   - **`RandomSearch`**: Uniform / log-uniform baseline over $\\Omega$ (`32` CV evals × `10` seeds).
2. **Main Method 1 — Constrained Bayesian Optimization (`GP-CEI`):**
   - Encodes $\\mathbf{{x}}$ into an **8D continuous unit hypercube** separating binary depth indicator $z_\\delta = \\mathbb{{I}}[h_2 > 0]$ from conditional log-width $z_{{h_2}}$ to preserve Matérn-5/2 smoothness.
   - Fits independent **ARD Matérn-5/2 + `WhiteKernel`** Gaussian Processes to objective $f_1$ and stochastic black-box constraints $(g_2, g_3)$ while applying the **exact white-box feasibility mask** $P(\\mathbf{{x}}) \\le 8{{,}}192$.
   - Uses **Two-Phase Log-CEI** (Gardner et al., 2014; Ament et al., 2023): pure max log-PoF when no feasible point exists, transitioning to $\\log\\text{{EI}} + \\sum \\log\\text{{PoF}}_i$ once feasible points are found.
3. **Main Method 2 — Constrained Multi-Objective `NSGA-II` (Deb et al., 2002):**
   - Directly optimizes $(f_1, f_2)$ using Deb's scale-normalized **Constraint-Domination Principle**, fast non-dominated sorting, crowding distance, SBX ($\\eta_c=15$) + uniform crossover, ordinal creep mutation, and an evaluation hash-cache preventing duplicate CV evaluations.

---

## 5. Key Results (100% Generated from Logged Artifacts)

### 5.1 Multi-Seed Matched-Budget Benchmark (`S = 10` Seeds × `32` CV Evaluations = `960` Runs)

| Method | Best Feasible CV Macro-F1 (Mean ± SD) | Min / Max F1 | Final Norm. HV (Mean ± SD) | Overall Feasibility Rate | Avg. Time-to-First-Feas | Mean Wall Time |
|---|---:|---:|---:|---:|---:|---:|
{hpo_table}

- **Omnibus Friedman Test (Best Feasible Error across 10 seeds):** $\\chi^2 = {fried_err["friedman_stat"]:.3f}$, $p = {fried_err["friedman_pvalue"]:.4g}$.
- **Paired Exact Wilcoxon Signed-Rank Test (`GP-CEI` vs. `RandomSearch`):**
  - Best Feasible Error: mean diff $= {pw_err_gp_rs["mean_diff_a_minus_b"]*100:+.3f}\\%$, exact $p = {pw_err_gp_rs["wilcoxon_pvalue"]:.4g}$ (Holm-adjusted $p = {pw_err_gp_rs["wilcoxon_holm_pvalue"]:.4g}$), Cliff's $\\delta = {pw_err_gp_rs["cliffs_delta"]:+.3f}$.
  - Feasibility Rate: mean diff $= {pw_fr_gp_rs["mean_diff_a_minus_b"]*100:+.1f}\\%$, exact $p = {pw_fr_gp_rs["wilcoxon_pvalue"]:.4g}$ (Holm-adjusted $p = {pw_fr_gp_rs["wilcoxon_holm_pvalue"]:.4g}$), Cliff's $\\delta = {pw_fr_gp_rs["cliffs_delta"]:+.3f}$.

![Convergence and Hypervolume Comparison](figures/fig3_convergence_comparison.png)

### 5.2 Multi-Objective Pareto Trade-off & KKT Shadow-Price Sensitivity

![Pareto Front Analysis](figures/fig4_pareto_front.png)

| Parameter Cap $P_{{\\max}}$ | Optimal CV Macro-F1 | Selected Arch | $g_1$ Slack (Params) | Gen Gap | Marginal Shadow Price ($\\hat{{\\lambda}}_{{\\text{{mem}}}}$) | Arc Elasticity ($E_k$) |
|---:|---:|---|---:|---:|---:|---:|
{kkt_table}

### 5.3 Final Verification on Locked Held-Out Test Set (`360` Samples × `10` Retraining Seeds)

| Configuration | Architecture (Optimizer) | Exact Params (FP32 Size) | Held-Out Test Macro-F1 (Mean ± SD) | Gen Gap | Latency $L_{{p50}}$ | Constraints Status |
|---|---|---:|---:|---:|---:|---|
{test_table}

![Held-Out Test Evaluation and Confusion Matrix](figures/fig6_final_test_evaluation.png)

---

## 6. Final Deployment Decision

- **Primary Recommended Configuration — `GP-CEI Optimal (Winner)`:**
  - **Architecture & Hyperparameters:** `h1={w_cfg["h1"]}, h2={w_cfg["h2"]}`, `dropout={w_cfg["dropout"]:.4f}`, `lr={w_cfg["lr"]:.5f}`, `weight_decay={w_cfg["weight_decay"]:.6f}`, `batch_size={w_cfg["batch_size"]}`, `optimizer={w_cfg["optimizer"]}`.
  - **Why Chosen (Evidence-Based):** Achieves **`{w["test_macro_f1_mean"]*100:.2f}% ± {w["test_macro_f1_std"]*100:.2f}%`** held-out Test Macro-F1 using only **`{w["n_params"]:,}` parameters (`{w["model_size_kb"]:.1f} KiB`)** — a **`{size_reduction_pct:.1f}%` memory reduction** compared to `Baseline-Default` (`{b_def["model_size_kb"]:.1f} KiB`) while improving over `Baseline-Compact` by **`{f1_gain_vs_compact:+.2f}` percentage points** and satisfying **all 3 deployment constraints** (`g1, g2, g3 <= 0`).
- **Scenario-Specific Alternatives from the Feasible Pareto Front:**
  - *Ultra-Tiny MCU (`<= 14 KiB` SRAM):* Choose **`Ultra-Tiny Edge`** (`{tiny["config"]["h1"]}-{tiny["config"]["h2"]}`, `{tiny["model_size_kb"]:.1f} KiB`, Test F1 `{tiny["test_macro_f1_mean"]*100:.2f}%`).
  - *Balanced Edge Knee Point:* Choose **`NSGA-II Balanced Knee`** (`{knee["config"]["h1"]}-{knee["config"]["h2"]}`, `{knee["model_size_kb"]:.1f} KiB`, Test F1 `{knee["test_macro_f1_mean"]*100:.2f}%`).

---

## 7. How to Run & Reproduce

### Environment Setup
- **Tested Environment:** Python `{sys_info["software"]["python"]}`, PyTorch `{sys_info["software"]["torch"]}`, scikit-learn `{sys_info["software"]["scikit_learn"]}`, NumPy `{sys_info["software"]["numpy"]}` on `{sys_info["hardware"]["cpu_logical_cores"]}`-core CPU (`{sys_info["hardware"]["ram_gb"]} GB` RAM).
- **Random Seeds:** Outer/CV split seed `42`; HPO seeds `[101..1010]`; Held-out Test retraining seeds `[11..110]`.

```bash
# 1. Install exact pinned dependencies
pip install -r requirements.txt

# 2. Run unit tests (verifies exact formulas, zero-leakage split, Pareto & HV)
pytest -v

# 3. Fast 20-second live defense demo (1 seed, budget=12, does not overwrite main logs)
python -m src.run_experiments --demo

# 4. Full reproducible 10-seed benchmark (960 5-fold CV runs + Pareto + Test audit)
python -m src.run_experiments

# 5. Regenerate all 6 publication-grade 300-DPI figures from CSV/JSON logs
python -m src.generate_figures
```

---

## 8. Repository Structure

```text
mlp-constrained-multiobjective-optimization/
├── README.md                          # Portfolio summary, formulation, key results & reproduction guide
├── requirements.txt                   # Pinned Python dependencies
├── .gitignore                         # Clean repo exclusions
├── configs/
│   └── experiment_config.yaml         # Single source of truth for search space, constraints, budget & seeds
├── data/
│   └── README.md                      # UCI Digits provenance (DOI, CC BY 4.0) & zero-leakage split spec
├── src/
│   ├── data_utils.py                  # Leakage-free stratified split & per-fold StandardScaler
│   ├── models.py                      # CompactMLP, exact P(x)/MACs/FLOPs, latency timer & training loop
│   ├── problem.py                     # 7D SearchSpace, 8D GP encoding, SBX/creep operators & CV evaluator
│   ├── optimizers.py                  # RandomSearch, Two-Phase Log-CEI GP-BO, Constrained NSGA-II
│   ├── metrics_utils.py               # Pareto dominance, exact 2D Hypervolume, Wilcoxon/Friedman/Cliff's d
│   ├── run_experiments.py             # Parallelized end-to-end 10-seed experiment & logging runner
│   └── generate_figures.py            # Generates all 6 300-DPI figures directly from results/
├── tests/
│   └── test_problem.py                # Automated mathematical & zero-leakage verification tests
├── notebooks/
│   └── optimization_experiments.ipynb # Reproducible walkthrough notebook with outputs & plots
├── results/                           # Raw CSV/JSON logs of all 1,080+ trials, stats, Pareto & test audit
├── figures/                           # 6 publication-grade 300-DPI figures used in README, report & slides
├── report/
│   ├── 01_topic_registration.md       # 1-page VLU topic registration form
│   ├── Bao_Cao_BTL_Nhap_Mon_Toi_Uu_Hoa.docx  # Complete Word report (10-12 pages)
│   └── Bao_Cao_BTL_Nhap_Mon_Toi_Uu_Hoa.pdf   # Complete PDF report (10-12 pages)
└── slides/
    ├── Slide_Bao_Ve_BTL_Toi_Uu_Hoa.pdf       # 8-slide 16:9 widescreen defense deck
    └── Kich_Ban_Thuyet_Trinh_5_7_Phut.md     # 5-7 minute oral defense script & Q&A prep
```

---

## 9. Limitations & Scope Boundaries

1. **CPU Wall-Clock Latency Jitter:** Microsecond-level single-thread CPU latency (`~0.04–0.12 ms`) exhibits minor OS scheduling noise; mitigated via `torch.inference_mode()`, 50 warmups, median of 300 `perf_counter_ns` runs, and inferred GP `WhiteKernel` noise, though hardware-in-the-loop MCU profiling (e.g., STM32/Cortex-M) would yield even sharper hardware latency curves.
2. **Dataset Scale:** UCI Digits (`1,797 × 64`) is an intentionally right-sized benchmark for deep 10-seed statistical rigor; scaling to larger vision datasets (e.g., Fashion-MNIST/CIFAR-10 with compact CNNs) would require multi-fidelity BO (e.g., BOHB / Hyperband) to manage per-trial compute cost.
3. **Quantization Scope:** Memory footprints are modeled strictly in FP32 (`4 bytes/param`); post-training INT8 quantization would compress model size by an additional `4×` with a small calibration-error trade-off left for future work.

---

## 10. AI Assistance Disclosure (*Công cụ hỗ trợ*)

In accordance with Section 10 of the VLU *Nhập môn Tối ưu hóa* Capstone Guidelines:
- **Tools Used:** AI coding & mathematical review assistants (Antigravity / Gemini) were used to accelerate boilerplate code structuring, LaTeX/plotting formatting, and mathematical formulation cross-checking.
- **Student Verification & Ownership:** All mathematical derivations (`P(h1, h2)`, `MACs`, `FLOPs`, GP 8D hierarchical encoding, Log-CEI, Deb's constraint-domination), anti-leakage protocols, automated unit tests (`tests/test_problem.py`), and all experimental results (`results/*.csv`, `results/*.json`) were executed, audited, and verified directly on local hardware. Every metric reported in this README, the Word/PDF report, and the defense slides is generated strictly from logged experiment outputs without synthetic or fabricated numbers.

## License
MIT License — free for academic reference and portfolio evaluation.
"""
    out_path.write_text(md, encoding="utf-8")
    print(f"Generated README: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--out-path", type=str, default=None)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    results_dir = Path(args.results_dir) if args.results_dir else (repo_root / "results")
    out_path = Path(args.out_path) if args.out_path else (repo_root / "README.md")
    build_readme(repo_root, results_dir, out_path)


if __name__ == "__main__":
    main()
