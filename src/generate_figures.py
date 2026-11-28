"""Generate 6 publication-grade 300-DPI figures directly from logged CSV/JSON experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from .metrics_utils import compute_best_so_far, compute_hv_trajectory, select_knee_point

# Clean academic publication style
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

COLORS = {
    "RandomSearch": "#7F8C8D",
    "GP-CEI": "#0F4C81",
    "NSGA-II": "#D95F02",
    "SGD+Momentum": "#C0392B",
    "RMSProp": "#8E44AD",
    "Adam": "#2980B9",
    "AdamW": "#16A085",
    "Feasible": "#1B9E77",
    "Infeasible": "#E74C3C",
}


def fig1_pipeline_architecture(figures_dir: Path, cfg: dict) -> None:
    """Figure 1: End-to-End Leakage-Free Optimization Pipeline Diagram."""
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    ax.text(
        50,
        34.0,
        "End-to-End Constrained Multi-Objective MLP Optimization Pipeline (Zero Test Leakage)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#1A252F",
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center", fontsize=8.4, color="#2C3E50", linespacing=1.35)

    draw_box(
        1.5, 13.0, 16.5, 16.5,
        "1. Benchmark Data",
        "UCI Digits (1,797 x 64)\n10 balanced classes\nDOI: 10.24432/C50P49\n\nStratified 80/20 Split\nDev: 1,437 | Test: 360",
        "#EBF5FB", "#1F618D",
    )
    draw_box(
        21.5, 13.0, 18.5, 16.5,
        "2. Optimization Problem",
        "x = (h1, h2, drop, lr, wd, B, opt)\n7D Mixed-Integer Space\n\nmin f1 = 1 - CV Macro-F1\nmin f2 = Model Size (KiB)\ng1: P(x) <= 8,192 (32 KiB)\ng2: Lat <= 0.12ms | g3: Gap <= 3%",
        "#FEF9E7", "#B7950B",
    )
    draw_box(
        43.5, 13.0, 18.5, 16.5,
        "3. Optimizers (B = 32)",
        "10 Matched Random Seeds\n• Random Search (Baseline)\n• GP-CEI (ARD Matern-5/2\n   + Log-CEI + Exact g1 Mask)\n• NSGA-II (Deb Constraint-\n   Domination + SBX/Creep)",
        "#E8F8F5", "#117A65",
    )
    draw_box(
        65.5, 13.0, 15.5, 16.5,
        "4. Leakage-Free CV",
        "5-Fold Stratified CV\non Dev Set ONLY\n\nStandardScaler fit inside\neach training fold only\nEval under model.eval()\nCSV/JSON trial logging",
        "#F4ECF7", "#6C3483",
    )
    draw_box(
        84.0, 13.0, 14.8, 16.5,
        "5. Final Decision",
        "Pareto Front & Knee\nKKT Shadow Price\nWilcoxon + Friedman\n\nSingle Locked Test\nEvaluation (10 Seeds)\non 360 Held-Out Digits",
        "#FDEDEC", "#922B21",
    )

    arrow_kw = dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=2.0, color="#34495E")
    for x0, x1 in [(18.4, 21.1), (40.4, 43.1), (62.4, 65.1), (81.4, 83.6)]:
        ax.annotate("", xy=(x1, 21.2), xytext=(x0, 21.2), arrowprops=arrow_kw)

    # Feedback loop arrow cleanly curving DOWN between CV Evaluator (4) and Optimizers (3)
    ax.annotate(
        "",
        xy=(52.8, 12.6),
        xytext=(73.2, 12.6),
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=1.8, color="#117A65", connectionstyle="arc3,rad=-0.24"),
    )
    ax.text(
        63.0,
        8.6,
        "Iterative Feedback Loop: (f1, f2, g1, g2, g3) -> Surrogate / Evolutionary Update",
        ha="center",
        va="center",
        fontsize=8.4,
        style="italic",
        color="#117A65",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#E8F8F5", edgecolor="#117A65", lw=1.0),
    )

    # Bottom strict anti-leakage callout cleanly below the green loop
    ax.annotate(
        "",
        xy=(91.4, 12.6),
        xytext=(9.8, 12.6),
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=1.6, ls="--", color="#922B21", connectionstyle="arc3,rad=0.14"),
    )
    ax.text(
        50.0,
        1.6,
        "LOCKED TEST BOUNDARY: Held-Out Test Set (360 samples) bypasses Stages 2-4 completely and is touched ONCE in Stage 5",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#922B21",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FDEDEC", edgecolor="#922B21", lw=1.0),
    )

    plt.tight_layout()
    fig.savefig(figures_dir / "fig1_pipeline_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig2_optimizer_study(results_dir: Path, figures_dir: Path, cfg: dict) -> None:
    """Figure 2: Deep Learning Optimizer Comparison (60 Epochs, 5-Fold CV)."""
    df_hist = pd.read_csv(results_dir / "optimizer_study_history.csv")
    df_sum = pd.read_csv(results_dir / "optimizer_study_summary.csv")
    max_gap = float(cfg["constraints"]["max_gen_gap"])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    opts = ["SGD+Momentum", "RMSProp", "Adam", "AdamW"]

    # Panel A: Validation Loss Curves
    ax = axes[0]
    for opt in opts:
        sub = df_hist[df_hist["optimizer"] == opt].sort_values("epoch")
        c = COLORS[opt]
        ax.plot(sub["epoch"], sub["val_loss_mean"], label=f"{opt} (Val)", color=c, lw=2.1)
        ax.fill_between(
            sub["epoch"],
            sub["val_loss_mean"] - sub["val_loss_std"],
            sub["val_loss_mean"] + sub["val_loss_std"],
            color=c,
            alpha=0.14,
        )
        ax.plot(sub["epoch"], sub["train_loss_mean"], color=c, lw=1.1, ls="--", alpha=0.65)
    ax.set_title("(a) Train (dashed) & Val (solid) Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Validation Macro-F1 Curves
    ax = axes[1]
    for opt in opts:
        sub = df_hist[df_hist["optimizer"] == opt].sort_values("epoch")
        c = COLORS[opt]
        ax.plot(sub["epoch"], sub["val_macro_f1_mean"], label=opt, color=c, lw=2.1)
        ax.fill_between(
            sub["epoch"],
            sub["val_macro_f1_mean"] - sub["val_macro_f1_std"],
            sub["val_macro_f1_mean"] + sub["val_macro_f1_std"],
            color=c,
            alpha=0.14,
        )
    ax.set_title("(b) 5-Fold CV Macro-F1 Trajectory")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_ylim(0.88, 1.00)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")

    # Panel C: Final Generalization Gap & F1 Bar Summary
    ax = axes[2]
    df_sum = df_sum.set_index("optimizer").loc[opts].reset_index()
    x_pos = np.arange(len(opts))
    bars = ax.bar(
        x_pos,
        df_sum["final_gen_gap_mean"] * 100.0,
        yerr=df_sum["final_gen_gap_std"] * 100.0,
        capsize=4,
        color=[COLORS[o] for o in opts],
        alpha=0.88,
        width=0.58,
    )
    ax.axhline(max_gap * 100.0, color="#C0392B", ls="--", lw=1.8, label=f"Constraint g3 cap ({max_gap*100:.1f}%)")
    for b, row in zip(bars, df_sum.itertuples()):
        y_top = b.get_height() + row.final_gen_gap_std * 100.0 + 0.14
        ax.text(
            b.get_x() + b.get_width() / 2,
            y_top,
            f"F1={row.final_val_macro_f1_mean:.3f}\n({row.total_5fold_time_sec:.1f}s)",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["SGD+Mom", "RMSProp", "Adam", "AdamW"])
    ax.set_title("(c) Final Generalization Gap & Runtime")
    ax.set_ylabel("Train - Val Accuracy Gap (%)")
    ax.set_ylim(0, 5.2)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    fig.suptitle("Deep Learning Optimizer Dynamics on Compact Baseline MLP (64-32, 6,570 Params, 5-Fold CV)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(figures_dir / "fig2_optimizer_study.png", bbox_inches="tight")
    plt.close(fig)


def fig3_convergence_comparison(results_dir: Path, figures_dir: Path, cfg: dict) -> None:
    """Figure 3: Multi-Seed Convergence, Anytime Hypervolume, and Constraint Feasibility Rates."""
    df_trials = pd.read_csv(results_dir / "hpo_trials_all.csv")
    df_seed = pd.read_csv(results_dir / "hpo_seed_summary.csv")
    df_base = pd.read_csv(results_dir / "baselines_summary.csv")

    budget = int(cfg["optimization"]["budget_evals"])
    max_params = float(cfg["constraints"]["max_params"])
    hv_ref: Tuple[float, float] = tuple(float(v) for v in cfg["optimization"]["hv_norm_ref_point"])  # type: ignore[assignment]
    methods = ["RandomSearch", "NSGA-II", "GP-CEI"]
    trials_axis = np.arange(1, budget + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Panel A: Best-So-Far Feasible Validation Error (monotone median + IQR for robust visualization)
    ax = axes[0]
    infeas_cap = max(0.65, float(df_trials.loc[df_trials["is_feasible"], "val_error"].max()) + 0.02)
    for m in methods:
        curves = []
        for _, grp in df_trials[df_trials["method"] == m].groupby("seed"):
            grp = grp.sort_values("trial")
            bsf = compute_best_so_far(grp["val_error"].values, grp["is_feasible"].values, infeasible_fill=infeas_cap)
            curves.append(bsf)
        mat = np.vstack(curves) * 100.0
        med_c = np.median(mat, axis=0)
        q25_c = np.percentile(mat, 25, axis=0)
        q75_c = np.percentile(mat, 75, axis=0)
        ax.plot(trials_axis, med_c, label=f"{m} (Med={med_c[-1]:.2f}%)", color=COLORS[m], lw=2.3)
        ax.fill_between(trials_axis, q25_c, q75_c, color=COLORS[m], alpha=0.16)

    # Baseline horizontal references
    base_compact_err = float(df_base.loc[df_base["baseline_key"] == "compact_heuristic", "val_error"].iloc[0]) * 100.0
    base_default_err = float(df_base.loc[df_base["baseline_key"] == "default_unconstrained", "val_error"].iloc[0]) * 100.0
    ax.axhline(base_compact_err, color="#27AE60", ls="--", lw=1.6, label=f"Baseline-Compact ({base_compact_err:.2f}%)")
    ax.axhline(base_default_err, color="#C0392B", ls=":", lw=1.7, label=f"Baseline-Default* ({base_default_err:.2f}%)")
    ax.set_title("(a) Best-So-Far Feasible Error (Median & IQR)")
    ax.set_xlabel("CV Evaluation Budget (Trial #)")
    ax.set_ylabel("Best Feasible CV Error = 1 - F1 (%)")
    ax.set_xlim(1, budget)
    ax.set_ylim(0, 42)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right", fontsize=8.1)

    # Panel B: Anytime Normalized 2D Hypervolume Trajectory
    ax = axes[1]
    for m in methods:
        hv_curves = []
        for _, grp in df_trials[df_trials["method"] == m].groupby("seed"):
            grp = grp.sort_values("trial")
            hvc = compute_hv_trajectory(
                grp["val_error"].values,
                grp["n_params"].values / max_params,
                grp["is_feasible"].values,
                ref_point=hv_ref,
            )
            hv_curves.append(hvc)
        mat = np.vstack(hv_curves)
        mean_h = mat.mean(axis=0)
        std_h = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean_h)
        ax.plot(trials_axis, mean_h, label=f"{m} (Final={mean_h[-1]:.4f})", color=COLORS[m], lw=2.3)
        ax.fill_between(trials_axis, np.maximum(0, mean_h - std_h), mean_h + std_h, color=COLORS[m], alpha=0.16)

    ax.set_title("(b) Anytime Feasible Hypervolume (S=10 Seeds)")
    ax.set_xlabel("CV Evaluation Budget (Trial #)")
    ax.set_ylabel("Normalized 2D Hypervolume (Higher = Better)")
    ax.set_xlim(1, budget)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)

    # Panel C: Constraint Satisfaction Breakdown
    ax = axes[2]
    metrics_cols = [("g1_feas_rate", "g1: Memory\n(<=32 KiB)"), ("g2_feas_rate", "g2: Latency\n(<=0.12ms)"), ("g3_feas_rate", "g3: Gen Gap\n(<=3.0%)"), ("feasibility_rate", "All Constraints\nFeasible")]
    x = np.arange(len(metrics_cols))
    width = 0.25
    for idx, m in enumerate(methods):
        sub = df_seed[df_seed["method"] == m]
        means = [float(sub[col].mean()) * 100.0 for col, _ in metrics_cols]
        stds = [float(sub[col].std(ddof=1)) * 100.0 if len(sub) > 1 else 0.0 for col, _ in metrics_cols]
        bars = ax.bar(x + (idx - 1) * width, means, width, yerr=stds, capsize=3, label=m, color=COLORS[m], alpha=0.90)
        for b, val, sd in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, val + sd + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_cols], fontsize=8.6)
    ax.set_ylim(0, 128)
    ax.set_title("(c) Constraint Satisfaction Rate Across Budget")
    ax.set_ylabel("Feasible Evaluations (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=8.2)

    fig.suptitle(f"Matched-Budget Constrained Optimization Performance (10 Independent Seeds x {budget} CV Evaluations)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(figures_dir / "fig3_convergence_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig4_pareto_front(results_dir: Path, figures_dir: Path, cfg: dict) -> None:
    """Figure 4: Multi-Objective Pareto Frontier (Validation Error vs Model Size KiB)."""
    df_trials = pd.read_csv(results_dir / "hpo_trials_all.csv")
    df_ext = pd.read_csv(results_dir / "pareto_extended_trials.csv")
    df_base = pd.read_csv(results_dir / "baselines_summary.csv")
    df_feas_p = pd.read_csv(results_dir / "pareto_front_feasible.csv").sort_values("model_size_kb")
    df_glob_p = pd.read_csv(results_dir / "pareto_front_global.csv").sort_values("model_size_kb")

    df_all = pd.concat([df_trials, df_ext], ignore_index=True)
    df_all = df_all[~df_all["diverged"].fillna(False)].copy()
    max_kb = float(cfg["constraints"]["max_params"]) * 4.0 / 1024.0

    # Identify deployment picks strictly from CV archive
    gp_feas = df_trials[(df_trials["method"] == "GP-CEI") & (df_trials["is_feasible"])]
    best_gp = gp_feas.loc[gp_feas["val_error"].idxmin()]
    knee_idx = select_knee_point(df_feas_p[["val_error", "model_size_kb"]].values)
    knee_pt = df_feas_p.iloc[knee_idx]
    tiny_pool = df_feas_p[df_feas_p["model_size_kb"] <= 14.0]
    tiny_pt = tiny_pool.loc[tiny_pool["val_error"].idxmin()] if len(tiny_pool) > 0 else df_feas_p.iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Full Multi-Objective Landscape
    ax = axes[0]
    infeas = df_all[~df_all["is_feasible"]]
    feas = df_all[df_all["is_feasible"]]

    ax.scatter(infeas["model_size_kb"], infeas["val_error"] * 100.0, c="#BDC3C7", s=16, alpha=0.45, label=f"Infeasible Configs (n={len(infeas)})", zorder=1)
    ax.scatter(feas["model_size_kb"], feas["val_error"] * 100.0, c="#76D7C4", edgecolor="#148F77", s=24, alpha=0.65, lw=0.5, label=f"Feasible Configs (n={len(feas)})", zorder=2)

    # Global & Feasible Pareto fronts
    ax.step(df_glob_p["model_size_kb"], df_glob_p["val_error"] * 100.0, where="post", color="#7D3C98", ls="--", lw=1.8, label="Global Unconstrained Pareto", zorder=3)
    ax.plot(df_feas_p["model_size_kb"], df_feas_p["val_error"] * 100.0, color="#0F4C81", lw=2.5, marker="o", ms=5.5, label=f"Feasible Edge Pareto (n={len(df_feas_p)})", zorder=4)

    # Budget constraint line
    ax.axvline(max_kb, color="#C0392B", ls="--", lw=2.0, label=f"g1 Memory Cap ({max_kb:.1f} KiB)")
    ax.axvspan(max_kb, df_all["model_size_kb"].max() + 5, color="#FDEDEC", alpha=0.35, zorder=0)

    # Baselines
    b_def = df_base[df_base["baseline_key"] == "default_unconstrained"].iloc[0]
    b_cmp = df_base[df_base["baseline_key"] == "compact_heuristic"].iloc[0]
    ax.scatter([b_def["model_size_kb"]], [b_def["val_error"] * 100.0], marker="X", s=110, c="#C0392B", edgecolor="black", lw=0.8, label="Baseline-Default (Infeasible g1)", zorder=6)
    ax.scatter([b_cmp["model_size_kb"]], [b_cmp["val_error"] * 100.0], marker="s", s=85, c="#27AE60", edgecolor="black", lw=0.8, label="Baseline-Compact (Heuristic)", zorder=6)

    ax.set_title("(a) Full Accuracy-Size Trade-off & Constraint Boundary")
    ax.set_xlabel("Model Weight Footprint f2(x) [KiB, FP32]")
    ax.set_ylabel("5-Fold CV Error f1(x) = 1 - Macro-F1 (%)")
    ax.set_ylim(0.5, min(14.0, float(np.percentile(df_all["val_error"] * 100.0, 92))))
    ax.set_xlim(0, min(210, df_all["model_size_kb"].max() + 8))
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0, loc="upper right")

    # Panel B: Zoom-In on Feasible Edge Region (<= 32 KiB) with Latency Colorbar & 3 Decision Picks
    ax = axes[1]
    sc = ax.scatter(
        feas["model_size_kb"],
        feas["val_error"] * 100.0,
        c=feas["latency_p50_ms"],
        cmap="viridis_r",
        s=32,
        alpha=0.72,
        edgecolor="white",
        lw=0.3,
        zorder=2,
    )
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Median CPU Latency L_p50 (ms)", fontsize=9.2)

    ax.plot(df_feas_p["model_size_kb"], df_feas_p["val_error"] * 100.0, color="#0F4C81", lw=2.6, marker="o", ms=6.5, label="Feasible Pareto Front", zorder=4)

    # Chord connecting Pareto extremes to show Knee Point geometry
    if len(df_feas_p) >= 2:
        ax.plot(
            [df_feas_p["model_size_kb"].iloc[0], df_feas_p["model_size_kb"].iloc[-1]],
            [df_feas_p["val_error"].iloc[0] * 100.0, df_feas_p["val_error"].iloc[-1] * 100.0],
            color="#95A5A6",
            ls=":",
            lw=1.4,
            label="Utopia-Nadir Chord",
            zorder=3,
        )

    # Highlight deployment scenarios cleanly (avoid overlapping boxes if Ultra-Tiny coincides with Knee)
    if int(tiny_pt["n_params"]) == int(knee_pt["n_params"]):
        sub_ultra = df_feas_p[df_feas_p["n_params"] < int(knee_pt["n_params"])]
        ultra_pt = sub_ultra.iloc[-1] if len(sub_ultra) > 0 else df_feas_p.iloc[0]
        picks = [
            (ultra_pt, "Ultra-Tiny MCU (<=8 KiB)", "#8E44AD", "^", (1.2, 0.92)),
            (knee_pt, "Balanced Knee & <=14 KiB", "#D95F02", "D", (1.8, 0.85)),
            (best_gp, "GP-CEI Winner (Optimal)", "#0F4C81", "*", (-12.5, 0.42)),
        ]
    else:
        picks = [
            (tiny_pt, "Scenario A: Ultra-Tiny", "#8E44AD", "^", (1.8, 0.55)),
            (knee_pt, "Scenario B: Balanced Knee", "#D95F02", "D", (1.6, 0.45)),
            (best_gp, "Scenario C: GP-CEI Winner", "#0F4C81", "*", (-12.5, 0.45)),
        ]
    for pt, name, col, mk, offset in picks:
        px, py = float(pt["model_size_kb"]), float(pt["val_error"]) * 100.0
        ax.scatter([px], [py], marker=mk, s=160 if mk == "*" else 110, c=col, edgecolor="black", lw=0.9, zorder=7, label=f"{name} ({px:.1f} KiB, {100-py:.2f}% F1)")
        ax.annotate(
            f"{name}\n({int(pt['h1'])}-{int(pt['h2'])}, {px:.1f} KiB)",
            xy=(px, py),
            xytext=(max(2.0, min(max_kb - 8.5, px + offset[0])), py + offset[1]),
            fontsize=7.9,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=col, alpha=0.9),
            zorder=8,
        )

    ax.scatter([b_cmp["model_size_kb"]], [b_cmp["val_error"] * 100.0], marker="s", s=85, c="#27AE60", edgecolor="black", lw=0.8, zorder=6, label="Baseline-Compact")
    ax.axvline(max_kb, color="#C0392B", ls="--", lw=1.8)
    ax.set_title("(b) Zoom: Feasible Edge Region (<= 32 KiB) & Scenario Picks")
    ax.set_xlabel("Model Weight Footprint f2(x) [KiB, FP32]")
    ax.set_ylabel("5-Fold CV Error f1(x) = 1 - Macro-F1 (%)")
    ax.set_xlim(3.0, max_kb + 2.0)
    ax.set_ylim(max(0.5, float(df_feas_p["val_error"].min() * 100.0) - 0.35), min(5.5, float(df_feas_p["val_error"].max() * 100.0) + 1.4))
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6, loc="upper right")

    fig.suptitle("Multi-Objective Pareto Analysis: Accuracy vs. Memory Footprint & Latency", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(figures_dir / "fig4_pareto_front.png", bbox_inches="tight")
    plt.close(fig)


def fig5_kkt_sensitivity_ablation(results_dir: Path, figures_dir: Path, cfg: dict) -> None:
    """Figure 5: KKT Shadow-Price Sensitivity & Empirical Complementary Slackness."""
    df_b = pd.read_csv(results_dir / "sensitivity_kkt_budget.csv")
    df_g = pd.read_csv(results_dir / "sensitivity_kkt_grid.csv")
    max_kb = float(cfg["constraints"]["max_params"]) * 4.0 / 1024.0

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8))

    # Panel A: Dual-axis Optimal CV Macro-F1 & Discrete KKT Shadow Price vs Parameter Budget
    ax1 = axes[0]
    ax1.plot(df_b["budget_kb"], df_b["best_val_macro_f1"] * 100.0, color="#0F4C81", marker="o", lw=2.4, ms=7, label="Optimal Feasible CV Macro-F1 (%)")
    ax1.axvline(max_kb, color="#C0392B", ls="--", lw=1.7, label=f"Selected Edge Cap ({max_kb:.1f} KiB)")
    ax1.set_xlabel("Memory Budget Constraint P_max [KiB FP32]")
    ax1.set_ylabel("Best Feasible CV Macro-F1 (%)", color="#0F4C81")
    ax1.tick_params(axis="y", labelcolor="#0F4C81")
    ax1.set_xscale("log")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    valid_sp = df_b.dropna(subset=["marginal_shadow_price_f1_per_kb"])
    ax2.bar(
        valid_sp["budget_kb"],
        valid_sp["marginal_shadow_price_f1_per_kb"] * 100.0,
        width=valid_sp["budget_kb"] * 0.22,
        color="#D95F02",
        alpha=0.45,
        edgecolor="#A04000",
        label="Marginal Shadow Price (delta F1% / KiB)",
    )
    ax2.set_ylabel("Marginal Shadow Price [delta F1% per KiB]", color="#A04000")
    ax2.tick_params(axis="y", labelcolor="#A04000")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=True, facecolor="white", loc="lower right", fontsize=8.3)
    ax1.set_title("(a) Memory Budget Perturbation & KKT Shadow Price")

    # Panel B: 2D Heatmap of (P_max x Delta_max) Complementary Slackness
    ax = axes[1]
    piv = df_g.pivot(index="Delta_max", columns="P_max", values="best_val_macro_f1") * 100.0
    piv.index = [f"{v*100:.1f}%" for v in piv.index]
    piv.columns = [
        "8.2k*\n(32KB)" if c == 8192 else (f"{c/1000:.1f}k\n({c*4/1024:.0f}KB)" if c % 1000 != 0 else f"{int(c)//1000}k\n({c*4/1024:.0f}KB)")
        for c in piv.columns
    ]
    sns.heatmap(
        piv,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.6,
        cbar_kws={"label": "Optimal Feasible CV Macro-F1 (%)"},
        ax=ax,
    )
    ax.set_title("(b) Complementary Slackness Grid: F1*(P_max, Delta_max)")
    ax.set_xlabel("Parameter Budget Cap P_max (g1)")
    ax.set_ylabel("Max Generalization Gap Delta_max (g3)")

    fig.suptitle("Sensitivity Analysis: Diminishing Returns (Shadow Price) & Active-Constraint Regimes", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(figures_dir / "fig5_kkt_sensitivity_ablation.png", bbox_inches="tight")
    plt.close(fig)


def fig6_final_test_evaluation(results_dir: Path, figures_dir: Path) -> None:
    """Figure 6: Locked Held-Out Test Evaluation (10 Seeds) & Winning Model Confusion Matrix."""
    df_test = pd.read_csv(results_dir / "final_test_evaluation.csv")
    cm_df = pd.read_csv(results_dir / "final_winner_confusion_matrix.csv", index_col=0)
    with open(results_dir / "final_test_summary.json", "r", encoding="utf-8") as f:
        summ = json.load(f)

    order = [
        "Baseline-Default (Unconstrained)",
        "Baseline-Compact (Heuristic)",
        "RandomSearch Best Feasible",
        "Ultra-Tiny Edge (<=14 KiB)",
        "NSGA-II Balanced Knee",
        "GP-CEI Optimal (Winner)",
    ]
    short_names = [
        "Baseline\nDefault*",
        "Baseline\nCompact",
        "RandomSearch\nBest",
        "Ultra-Tiny\n(<=14 KiB)",
        "NSGA-II\nKnee",
        "GP-CEI\nWinner",
    ]
    palette = ["#C0392B", "#27AE60", "#7F8C8D", "#8E44AD", "#D95F02", "#0F4C81"]

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Held-Out Test Macro-F1 across 10 independent retraining seeds
    ax = axes[0]
    means = [summ[k]["test_macro_f1_mean"] * 100.0 for k in order]
    stds = [summ[k]["test_macro_f1_std"] * 100.0 for k in order]
    sizes = [summ[k]["model_size_kb"] for k in order]
    x = np.arange(len(order))

    bars = ax.bar(x, means, yerr=stds, capsize=4, color=palette, alpha=0.84, width=0.58, edgecolor="black", lw=0.6)
    # Overlay individual 10 seed observations
    rng = np.random.default_rng(42)
    for i, k in enumerate(order):
        vals = df_test[df_test["model_label"] == k]["test_macro_f1"].values * 100.0
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full_like(vals, i) + jitter, vals, color="#1C2833", s=16, alpha=0.65, zorder=5)

    for b, m_val, s_val, kb, k in zip(bars, means, stds, sizes, order):
        tag = "INFEAS" if not summ[k]["g1_feasible"] else f"{kb:.1f} KiB"
        vals_max = float(df_test[df_test["model_label"] == k]["test_macro_f1"].max()) * 100.0
        y_lbl = max(m_val + s_val, vals_max) + 0.16
        ax.text(
            b.get_x() + b.get_width() / 2,
            y_lbl,
            f"{m_val:.2f}%\n({tag})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold" if k == "GP-CEI Optimal (Winner)" else "normal",
            color="#C0392B" if not summ[k]["g1_feasible"] else "#1A252F",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.0)
    ax.set_ylabel("Held-Out Test Macro-F1 (%) [10 Seeds]")
    ax.set_ylim(max(94.5, min(means) - 2.2), 100.4)
    ax.set_title("(a) Final Held-Out Test Performance (360 Untouched Digits)")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Confusion Matrix of Winning Model (Median Seed)
    ax = axes[1]
    sns.heatmap(
        cm_df.values,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=list(range(10)),
        yticklabels=list(range(10)),
        linewidths=0.4,
        linecolor="#ECF0F1",
        ax=ax,
    )
    w_cfg = summ["GP-CEI Optimal (Winner)"]["config"]
    w_kb = summ["GP-CEI Optimal (Winner)"]["model_size_kb"]
    ax.set_title(f"(b) Winner Confusion Matrix ({w_cfg['h1']}-{w_cfg['h2']}, {w_kb:.1f} KiB)")
    ax.set_xlabel("Predicted Digit Class")
    ax.set_ylabel("True Digit Class")

    fig.suptitle("Final Verification on Strictly Held-Out Test Set (*Baseline-Default Violates g1 Memory Budget)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(figures_dir / "fig6_final_test_evaluation.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate 6 publication-grade 300-DPI figures.")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--figures-dir", type=str, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    results_dir = Path(args.results_dir) if args.results_dir else (repo_root / "results")
    figures_dir = Path(args.figures_dir) if args.figures_dir else (repo_root / "figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(repo_root / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("Generating 6 publication-grade 300-DPI figures...")
    fig1_pipeline_architecture(figures_dir, cfg)
    fig2_optimizer_study(results_dir, figures_dir, cfg)
    fig3_convergence_comparison(results_dir, figures_dir, cfg)
    fig4_pareto_front(results_dir, figures_dir, cfg)
    fig5_kkt_sensitivity_ablation(results_dir, figures_dir, cfg)
    fig6_final_test_evaluation(results_dir, figures_dir)
    print(f"All 6 figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()
