"""Master reproducible experiment pipeline for Constrained Multi-Objective MLP Optimization.

Usage:
    python -m src.run_experiments                      # Full 10-seed benchmark + analysis
    python -m src.run_experiments --demo               # Fast 1-seed live defense demo (~20s)
"""

from __future__ import annotations

import os

# Prevent BLAS / OpenMP thread oversubscription across ProcessPoolExecutor workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data_utils import DatasetBundle, load_digits_bundle
from .metrics_utils import (
    compute_best_so_far,
    compute_hv_trajectory,
    friedman_omnibus_test,
    hypervolume_2d,
    is_pareto_efficient,
    paired_comparison_stats,
    select_knee_point,
)
from .models import (
    analytical_flops,
    analytical_macs,
    analytical_param_count,
    measure_inference_latency_ms,
    model_size_kb,
    train_and_evaluate_split,
)
from .optimizers import run_gp_cei, run_nsga2, run_random_search
from .problem import CandidateConfig, ConstrainedMLPOptimizationProblem, EvaluationResult


def _run_single_hpo_worker(args: Tuple[str, int, Dict[str, Any]]) -> Tuple[str, int, List[Dict[str, Any]], float]:
    """Top-level picklable worker running one (method, seed) optimization trajectory."""
    method, seed, cfg = args
    torch.set_num_threads(1)

    bundle = load_digits_bundle(
        test_size=float(cfg["dataset"]["test_size"]),
        n_splits=int(cfg["dataset"]["n_cv_splits"]),
        split_seed=int(cfg["dataset"]["split_seed"]),
    )
    problem = ConstrainedMLPOptimizationProblem(bundle=bundle, cfg=cfg, eval_base_seed=42)
    budget = int(cfg["optimization"]["budget_evals"])

    t0 = time.perf_counter()
    if method == "RandomSearch":
        evals = run_random_search(problem, budget=budget, seed=seed)
    elif method == "GP-CEI":
        gp_cfg = cfg["optimization"]["gp_cei"]
        evals = run_gp_cei(
            problem,
            budget=budget,
            seed=seed,
            n_initial_lhs=int(gp_cfg["n_initial_lhs"]),
            n_candidates=int(gp_cfg["n_candidates"]),
            xi=float(gp_cfg["xi"]),
        )
    elif method == "NSGA-II":
        nsga_cfg = cfg["optimization"]["nsga2"]
        evals = run_nsga2(
            problem,
            pop_size=int(nsga_cfg["pop_size"]),
            n_generations=int(nsga_cfg["n_generations"]),
            seed=seed,
            crossover_prob=float(nsga_cfg["crossover_prob"]),
            mutation_prob=float(nsga_cfg["mutation_prob"]),
            enforce_param_mask=False,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    wall_sec = float(time.perf_counter() - t0)

    rows: List[Dict[str, Any]] = []
    best_feas = float("inf")
    for trial_idx, r in enumerate(evals, start=1):
        if r.is_feasible and r.val_error < best_feas:
            best_feas = r.val_error
        rows.append(
            r.to_flat_dict(
                extra={
                    "method": method,
                    "seed": seed,
                    "trial": trial_idx,
                    "best_feas_error_so_far": best_feas if np.isfinite(best_feas) else np.nan,
                }
            )
        )
    return method, seed, rows, wall_sec


def _run_optimizer_study_worker(args: Tuple[str, float, Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Run 60-epoch 5-fold CV learning curve study for a single DL optimizer on Compact Baseline."""
    opt_name, lr_val, cfg = args
    torch.set_num_threads(1)

    bundle = load_digits_bundle(
        test_size=float(cfg["dataset"]["test_size"]),
        n_splits=int(cfg["dataset"]["n_cv_splits"]),
        split_seed=int(cfg["dataset"]["split_seed"]),
    )
    base = cfg["baselines"]["compact_heuristic"]
    epochs = int(cfg["training"]["optimizer_study_epochs"])

    fold_histories: List[List[Dict[str, float]]] = []
    fold_times: List[float] = []
    final_f1s: List[float] = []
    final_gaps: List[float] = []
    final_val_losses: List[float] = []

    for fold in bundle.folds:
        _, m = train_and_evaluate_split(
            X_train=fold.X_train,
            y_train=fold.y_train,
            X_val=fold.X_val,
            y_val=fold.y_val,
            h1=int(base["h1"]),
            h2=int(base["h2"]),
            dropout=float(base["dropout"]),
            lr=float(lr_val),
            weight_decay=float(base["weight_decay"]),
            batch_size=int(base["batch_size"]),
            opt_name=opt_name,
            epochs=epochs,
            use_cosine_lr=True,
            seed=42 + fold.fold_idx * 17,
            record_history=True,
        )
        fold_histories.append(m["history"])  # type: ignore[arg-type]
        fold_times.append(float(m["train_time_sec"]))
        final_f1s.append(float(m["val_macro_f1"]))
        final_gaps.append(float(m["gen_gap"]))
        final_val_losses.append(float(m["val_loss"]))

    # Aggregate mean +/- std per epoch across 5 folds
    epoch_rows: List[Dict[str, Any]] = []
    for ep_idx in range(epochs):
        tr_losses = [fh[ep_idx]["train_loss"] for fh in fold_histories]
        va_losses = [fh[ep_idx]["val_loss"] for fh in fold_histories]
        va_f1s = [fh[ep_idx]["val_macro_f1"] for fh in fold_histories]
        gaps = [fh[ep_idx]["gen_gap"] for fh in fold_histories]
        epoch_rows.append(
            {
                "optimizer": opt_name,
                "lr": lr_val,
                "epoch": ep_idx + 1,
                "train_loss_mean": float(np.mean(tr_losses)),
                "train_loss_std": float(np.std(tr_losses, ddof=1)),
                "val_loss_mean": float(np.mean(va_losses)),
                "val_loss_std": float(np.std(va_losses, ddof=1)),
                "val_macro_f1_mean": float(np.mean(va_f1s)),
                "val_macro_f1_std": float(np.std(va_f1s, ddof=1)),
                "gen_gap_mean": float(np.mean(gaps)),
                "gen_gap_std": float(np.std(gaps, ddof=1)),
            }
        )

    summary = {
        "optimizer": opt_name,
        "lr": lr_val,
        "epochs": epochs,
        "final_val_macro_f1_mean": float(np.mean(final_f1s)),
        "final_val_macro_f1_std": float(np.std(final_f1s, ddof=1)),
        "final_val_loss_mean": float(np.mean(final_val_losses)),
        "final_gen_gap_mean": float(np.mean(final_gaps)),
        "final_gen_gap_std": float(np.std(final_gaps, ddof=1)),
        "total_5fold_time_sec": float(np.sum(fold_times)),
    }
    return opt_name, epoch_rows, summary


def evaluate_on_heldout_test(
    bundle: DatasetBundle,
    cfg: Dict[str, Any],
    named_configs: Dict[str, CandidateConfig],
    test_seeds: List[int],
) -> Tuple[pd.DataFrame, Dict[str, Any], np.ndarray]:
    """Train each final selected configuration on full Dev set across S=10 seeds and evaluate ONCE on Test."""
    torch.set_num_threads(1)
    epochs = int(cfg["training"]["epochs"])
    use_cosine = bool(cfg["training"].get("use_cosine_lr", True))
    max_params = int(cfg["constraints"]["max_params"])
    max_lat = float(cfg["constraints"]["max_latency_ms"])
    max_gap = float(cfg["constraints"]["max_gen_gap"])

    rows: List[Dict[str, Any]] = []
    winner_cm = np.zeros((10, 10), dtype=np.int64)
    winner_preds_list: List[np.ndarray] = []

    for label, cand in named_configs.items():
        n_params = analytical_param_count(cand.h1, cand.h2)
        macs = analytical_macs(cand.h1, cand.h2)
        flops = analytical_flops(cand.h1, cand.h2)
        size_kb = model_size_kb(n_params)

        for seed in test_seeds:
            model, m = train_and_evaluate_split(
                X_train=bundle.X_dev_scaled,
                y_train=bundle.y_dev,
                X_val=bundle.X_test_scaled,
                y_val=bundle.y_test,
                h1=cand.h1,
                h2=cand.h2,
                dropout=cand.dropout,
                lr=cand.lr,
                weight_decay=cand.weight_decay,
                batch_size=cand.batch_size,
                opt_name=cand.optimizer,
                epochs=epochs,
                use_cosine_lr=use_cosine,
                seed=seed,
                record_history=False,
            )
            lat_p50, lat_p95 = measure_inference_latency_ms(
                model,
                batch_size=int(cfg["training"]["latency_batch_size"]),
                d_in=bundle.n_features,
                warmup_runs=int(cfg["training"]["latency_warmup_runs"]),
                timed_runs=int(cfg["training"]["latency_timed_runs"]),
                seed=seed,
            )
            gen_gap = float(m["gen_gap"])
            is_feas = (n_params <= max_params) and (lat_p50 <= max_lat) and (gen_gap <= max_gap)
            rows.append(
                {
                    "model_label": label,
                    "seed": seed,
                    "h1": cand.h1,
                    "h2": cand.h2,
                    "dropout": cand.dropout,
                    "lr": cand.lr,
                    "weight_decay": cand.weight_decay,
                    "batch_size": cand.batch_size,
                    "optimizer": cand.optimizer,
                    "n_params": n_params,
                    "model_size_kb": size_kb,
                    "macs": macs,
                    "flops": flops,
                    "test_acc": float(m["val_acc"]),
                    "test_macro_f1": float(m["val_macro_f1"]),
                    "test_error": float(m["val_error"]),
                    "test_loss": float(m["val_loss"]),
                    "train_acc": float(m["train_acc"]),
                    "gen_gap": gen_gap,
                    "latency_p50_ms": lat_p50,
                    "latency_p95_ms": lat_p95,
                    "train_time_sec": float(m["train_time_sec"]),
                    "g1_feasible": n_params <= max_params,
                    "g2_feasible": lat_p50 <= max_lat,
                    "g3_feasible": gen_gap <= max_gap,
                    "all_feasible_test": is_feas,
                }
            )
            if label == "GP-CEI Optimal (Winner)":
                winner_preds_list.append(m["val_preds"])  # type: ignore[arg-type]

    # Confusion matrix for median-performing seed of winning model (representative, not cherry-picked)
    df = pd.DataFrame(rows)
    if winner_preds_list:
        w_df = df[df["model_label"] == "GP-CEI Optimal (Winner)"].reset_index(drop=True)
        med_idx = int(np.argsort(w_df["test_macro_f1"].values)[len(w_df) // 2])
        winner_cm = confusion_matrix(bundle.y_test, winner_preds_list[med_idx], labels=list(range(10)))

    summary: Dict[str, Any] = {}
    for label, grp in df.groupby("model_label", sort=False):
        summary[str(label)] = {
            "n_params": int(grp["n_params"].iloc[0]),
            "model_size_kb": float(grp["model_size_kb"].iloc[0]),
            "macs": int(grp["macs"].iloc[0]),
            "flops": int(grp["flops"].iloc[0]),
            "config": {
                "h1": int(grp["h1"].iloc[0]),
                "h2": int(grp["h2"].iloc[0]),
                "dropout": float(grp["dropout"].iloc[0]),
                "lr": float(grp["lr"].iloc[0]),
                "weight_decay": float(grp["weight_decay"].iloc[0]),
                "batch_size": int(grp["batch_size"].iloc[0]),
                "optimizer": str(grp["optimizer"].iloc[0]),
            },
            "test_macro_f1_mean": float(grp["test_macro_f1"].mean()),
            "test_macro_f1_std": float(grp["test_macro_f1"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "test_acc_mean": float(grp["test_acc"].mean()),
            "test_acc_std": float(grp["test_acc"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "test_loss_mean": float(grp["test_loss"].mean()),
            "gen_gap_mean": float(grp["gen_gap"].mean()),
            "gen_gap_std": float(grp["gen_gap"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "latency_p50_ms_mean": float(grp["latency_p50_ms"].mean()),
            "latency_p95_ms_mean": float(grp["latency_p95_ms"].mean()),
            "g1_feasible": bool(grp["g1_feasible"].iloc[0]),
            "test_feasibility_rate": float(grp["all_feasible_test"].mean()),
        }
    return df, summary, winner_cm


def compute_kkt_sensitivity_analysis(
    archive_df: pd.DataFrame,
    param_budgets: List[int],
    gap_thresholds: List[float],
    max_latency_ms: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute discrete KKT Marginal Shadow Prices, Arc Elasticities, and Complementary Slackness."""
    valid_df = archive_df[~archive_df["diverged"]].copy()

    # 1. Parameter budget sweep at fixed Delta_max = 0.030
    fixed_gap = 0.030
    budget_rows: List[Dict[str, Any]] = []
    for p_max in param_budgets:
        feas = valid_df[
            (valid_df["n_params"] <= p_max)
            & (valid_df["latency_p50_ms"] <= max_latency_ms)
            & (valid_df["gen_gap"] <= fixed_gap)
        ]
        if len(feas) == 0:
            continue
        best = feas.loc[feas["val_error"].idxmin()]
        budget_rows.append(
            {
                "P_max": int(p_max),
                "budget_kb": model_size_kb(int(p_max)),
                "n_feasible_archive": int(len(feas)),
                "best_val_macro_f1": float(best["val_macro_f1"]),
                "best_val_error": float(best["val_error"]),
                "opt_n_params": int(best["n_params"]),
                "opt_size_kb": float(best["model_size_kb"]),
                "opt_h1": int(best["h1"]),
                "opt_h2": int(best["h2"]),
                "opt_dropout": float(best["dropout"]),
                "opt_wd": float(best["weight_decay"]),
                "opt_gen_gap": float(best["gen_gap"]),
                "g1_slack_params": int(p_max - int(best["n_params"])),
                "g3_slack_gap": float(fixed_gap - float(best["gen_gap"])),
                "g1_binding": bool((p_max - int(best["n_params"])) / p_max < 0.15),
                "g3_binding": bool((fixed_gap - float(best["gen_gap"])) < 0.005),
            }
        )

    b_df = pd.DataFrame(budget_rows)
    shadow_prices = [np.nan]
    arc_elasticities = [np.nan]
    for i in range(1, len(b_df)):
        df1 = b_df.loc[i, "best_val_macro_f1"] - b_df.loc[i - 1, "best_val_macro_f1"]
        dkb = b_df.loc[i, "budget_kb"] - b_df.loc[i - 1, "budget_kb"]
        sp = float(df1 / dkb) if dkb > 0 else 0.0
        pct_f1 = df1 / max(b_df.loc[i - 1, "best_val_macro_f1"], 1e-9)
        pct_p = (b_df.loc[i, "P_max"] - b_df.loc[i - 1, "P_max"]) / b_df.loc[i - 1, "P_max"]
        elas = float(pct_f1 / pct_p) if pct_p > 0 else 0.0
        shadow_prices.append(sp)
        arc_elasticities.append(elas)
    b_df["marginal_shadow_price_f1_per_kb"] = shadow_prices
    b_df["arc_elasticity"] = arc_elasticities

    # 2. 2D (P_max x Delta_max) complementary slackness grid
    grid_rows: List[Dict[str, Any]] = []
    for p_max in param_budgets:
        for d_max in gap_thresholds:
            feas = valid_df[
                (valid_df["n_params"] <= p_max)
                & (valid_df["latency_p50_ms"] <= max_latency_ms)
                & (valid_df["gen_gap"] <= d_max)
            ]
            if len(feas) == 0:
                grid_rows.append(
                    {
                        "P_max": int(p_max),
                        "Delta_max": float(d_max),
                        "best_val_macro_f1": np.nan,
                        "opt_n_params": np.nan,
                        "opt_gen_gap": np.nan,
                        "opt_dropout": np.nan,
                        "n_feasible": 0,
                    }
                )
            else:
                best = feas.loc[feas["val_error"].idxmin()]
                grid_rows.append(
                    {
                        "P_max": int(p_max),
                        "Delta_max": float(d_max),
                        "best_val_macro_f1": float(best["val_macro_f1"]),
                        "opt_n_params": int(best["n_params"]),
                        "opt_gen_gap": float(best["gen_gap"]),
                        "opt_dropout": float(best["dropout"]),
                        "n_feasible": int(len(feas)),
                    }
                )
    return b_df, pd.DataFrame(grid_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Constrained Multi-Objective MLP Optimization Capstone.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "configs" / "experiment_config.yaml"),
        help="Path to YAML experiment configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional custom output directory for results (defaults to <repo>/results).",
    )
    parser.add_argument("--demo", action="store_true", help="Fast 1-seed live demo mode for oral defense.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    results_dir = Path(args.output_dir) if args.output_dir else (repo_root / "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.demo:
        print("[DEMO MODE] Running fast 1-seed live demonstration (budget=12, epochs=15)...")
        cfg["optimization"]["seeds"] = [101]
        cfg["optimization"]["budget_evals"] = 12
        cfg["optimization"]["gp_cei"]["n_initial_lhs"] = 4
        cfg["optimization"]["nsga2"]["pop_size"] = 6
        cfg["optimization"]["nsga2"]["n_generations"] = 2
        cfg["training"]["epochs"] = 15
        cfg["training"]["optimizer_study_epochs"] = 20
        cfg["final_evaluation"]["test_seeds"] = [11, 22, 33]
        results_dir = repo_root / "results" / "demo_run"
        results_dir.mkdir(parents=True, exist_ok=True)

    t_global = time.perf_counter()
    print("=" * 78)
    print("VLU OPTIMIZATION CAPSTONE: CONSTRAINED MULTI-OBJECTIVE MLP OPTIMIZATION")
    print("=" * 78)

    # 1. Load dataset & verify zero-variance pixels
    bundle = load_digits_bundle(
        test_size=float(cfg["dataset"]["test_size"]),
        n_splits=int(cfg["dataset"]["n_cv_splits"]),
        split_seed=int(cfg["dataset"]["split_seed"]),
    )
    zero_var_pixels = [int(i) for i in np.where(np.std(bundle.X_dev, axis=0) == 0.0)[0]]
    problem = ConstrainedMLPOptimizationProblem(bundle=bundle, cfg=cfg, eval_base_seed=42)
    n_arch_total = len(problem.space.valid_architectures(None))
    n_arch_feas = len(problem.space.valid_architectures(problem.max_params))

    sys_info = {
        "hardware": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "cpu_logical_cores": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
            "cuda_available": torch.cuda.is_available(),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "dataset": bundle.metadata,
        "zero_variance_dev_pixels": zero_var_pixels,
        "search_space_audit": {
            "total_arch_combinations": n_arch_total,
            "g1_feasible_arch_combinations": n_arch_feas,
            "g1_feasibility_ratio": round(n_arch_feas / n_arch_total, 4),
            "max_params_budget": problem.max_params,
            "max_size_kb_budget": model_size_kb(problem.max_params),
            "max_latency_ms": problem.max_latency_ms,
            "max_gen_gap": problem.max_gen_gap,
        },
    }
    with open(results_dir / "system_and_dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(sys_info, f, indent=2)
    print(f"[1/6] Dataset loaded: Dev={len(bundle.X_dev)}, Test={len(bundle.X_test)}, Zero-var pixels={zero_var_pixels}")
    print(f"      Search space: {n_arch_feas}/{n_arch_total} ({100*n_arch_feas/n_arch_total:.1f}%) archs satisfy P(x) <= {problem.max_params}")

    # 2. Evaluate Baselines (Default Unconstrained & Compact Heuristic)
    print("[2/6] Evaluating fair baselines on 5-fold Stratified CV...")
    baseline_rows: List[Dict[str, Any]] = []
    baseline_cfgs: Dict[str, CandidateConfig] = {}
    for b_key, b_dict in cfg["baselines"].items():
        c = CandidateConfig(
            h1=int(b_dict["h1"]),
            h2=int(b_dict["h2"]),
            dropout=float(b_dict["dropout"]),
            lr=float(b_dict["lr"]),
            weight_decay=float(b_dict["weight_decay"]),
            batch_size=int(b_dict["batch_size"]),
            optimizer=str(b_dict["optimizer"]),
        )
        baseline_cfgs[b_key] = c
        res = problem.evaluate(c)
        baseline_rows.append(res.to_flat_dict(extra={"baseline_key": b_key, "baseline_name": b_dict["name"]}))
        print(
            f"      {b_dict['name']:34s} | Params={res.n_params:5d} ({res.model_size_kb:5.1f} KiB) | "
            f"CV F1={res.val_macro_f1:.4f} | Gap={res.gen_gap:.4f} | Lat={res.latency_p50_ms:.4f}ms | Feas={res.is_feasible}"
        )
    df_baselines = pd.DataFrame(baseline_rows)
    df_baselines.to_csv(results_dir / "baselines_summary.csv", index=False)

    # 3. Deep Learning Optimizer Study (SGD+Momentum vs RMSProp vs Adam vs AdamW)
    print(f"[3/6] Running {cfg['training']['optimizer_study_epochs']}-epoch Deep Learning Optimizer Study (4 optimizers, 5-fold CV)...")
    opt_jobs = [
        ("SGD+Momentum", 0.025, cfg),
        ("RMSProp", 0.003, cfg),
        ("Adam", 0.003, cfg),
        ("AdamW", 0.003, cfg),
    ]
    opt_hist_rows: List[Dict[str, Any]] = []
    opt_summary_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        for opt_name, ep_rows, summ in ex.map(_run_optimizer_study_worker, opt_jobs):
            opt_hist_rows.extend(ep_rows)
            opt_summary_rows.append(summ)
            print(
                f"      {opt_name:14s} (lr={summ['lr']}) | Final CV F1={summ['final_val_macro_f1_mean']:.4f} "
                f"+/- {summ['final_val_macro_f1_std']:.4f} | Gap={summ['final_gen_gap_mean']:.4f} | Time={summ['total_5fold_time_sec']:.2f}s"
            )
    pd.DataFrame(opt_hist_rows).to_csv(results_dir / "optimizer_study_history.csv", index=False)
    pd.DataFrame(opt_summary_rows).to_csv(results_dir / "optimizer_study_summary.csv", index=False)

    # 4. Main Multi-Seed Constrained Optimization Benchmark (RandomSearch vs GP-CEI vs NSGA-II)
    seeds: List[int] = [int(s) for s in cfg["optimization"]["seeds"]]
    methods = ["RandomSearch", "GP-CEI", "NSGA-II"]
    n_workers = min(int(cfg["optimization"].get("n_parallel_workers", 8)), os.cpu_count() or 1)
    hpo_jobs = [(m, s, cfg) for m in methods for s in seeds]
    print(f"[4/6] Running {len(hpo_jobs)} matched HPO runs ({len(methods)} methods x {len(seeds)} seeds x {cfg['optimization']['budget_evals']} evals) on {n_workers} workers...")

    all_trial_rows: List[Dict[str, Any]] = []
    run_wall_times: Dict[Tuple[str, int], float] = {}
    t_hpo = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(_run_single_hpo_worker, job) for job in hpo_jobs]
        done_count = 0
        for fut in concurrent.futures.as_completed(futures):
            method, seed, rows, wall_sec = fut.result()
            all_trial_rows.extend(rows)
            run_wall_times[(method, seed)] = wall_sec
            done_count += 1
            feas_errs = [r["val_error"] for r in rows if r["is_feasible"]]
            best_f1 = 1.0 - min(feas_errs) if feas_errs else float("nan")
            print(
                f"      [{done_count:2d}/{len(hpo_jobs)}] {method:12s} seed={seed:4d} | "
                f"Best Feas CV F1={best_f1:.4f} | FeasRate={len(feas_errs)}/{len(rows)} ({100*len(feas_errs)/len(rows):4.1f}%) | {wall_sec:.1f}s"
            )

    df_trials = pd.DataFrame(all_trial_rows).sort_values(["method", "seed", "trial"]).reset_index(drop=True)
    df_trials.to_csv(results_dir / "hpo_trials_all.csv", index=False)
    print(f"      Completed {len(df_trials)} total 5-fold CV evaluations in {time.perf_counter() - t_hpo:.1f}s.")

    # Aggregate per-seed metrics & statistical tests
    hv_ref = tuple(float(v) for v in cfg["optimization"]["hv_norm_ref_point"])
    max_params = float(cfg["constraints"]["max_params"])
    seed_summary_rows: List[Dict[str, Any]] = []
    for (method, seed), grp in df_trials.groupby(["method", "seed"]):
        grp = grp.sort_values("trial")
        feas = grp[grp["is_feasible"]]
        best_err = float(feas["val_error"].min()) if len(feas) > 0 else 0.25
        best_f1 = 1.0 - best_err
        best_row = feas.loc[feas["val_error"].idxmin()] if len(feas) > 0 else None

        hv_traj = compute_hv_trajectory(
            grp["val_error"].values,
            grp["n_params"].values / max_params,
            grp["is_feasible"].values,
            ref_point=(hv_ref[0], hv_ref[1]),
        )
        first_feas_trials = grp.loc[grp["is_feasible"], "trial"].values
        ttff = int(first_feas_trials[0]) if len(first_feas_trials) > 0 else int(len(grp) + 1)

        seed_summary_rows.append(
            {
                "method": method,
                "seed": int(seed),
                "best_feas_val_error": best_err,
                "best_feas_val_macro_f1": best_f1,
                "best_n_params": int(best_row["n_params"]) if best_row is not None else -1,
                "best_size_kb": float(best_row["model_size_kb"]) if best_row is not None else -1.0,
                "best_gen_gap": float(best_row["gen_gap"]) if best_row is not None else np.nan,
                "best_latency_p50_ms": float(best_row["latency_p50_ms"]) if best_row is not None else np.nan,
                "final_norm_hv": float(hv_traj[-1]),
                "auc_norm_hv": float(np.mean(hv_traj)),
                "feasibility_rate": float(grp["is_feasible"].mean()),
                "g1_feas_rate": float(grp["g1_feasible"].mean()),
                "g2_feas_rate": float(grp["g2_feasible"].mean()),
                "g3_feas_rate": float(grp["g3_feasible"].mean()),
                "time_to_first_feasible": ttff,
                "wall_time_sec": float(run_wall_times[(str(method), int(seed))]),
            }
        )

    df_seed_summary = pd.DataFrame(seed_summary_rows).sort_values(["method", "seed"]).reset_index(drop=True)
    df_seed_summary.to_csv(results_dir / "hpo_seed_summary.csv", index=False)

    # Statistical hypothesis tests across matched S=10 seeds
    stats_out: Dict[str, Any] = {"by_method": {}, "pairwise_error": [], "pairwise_hv": [], "pairwise_feas_rate": []}
    for m, grp in df_seed_summary.groupby("method"):
        stats_out["by_method"][str(m)] = {
            "best_val_macro_f1_mean": float(grp["best_feas_val_macro_f1"].mean()),
            "best_val_macro_f1_std": float(grp["best_feas_val_macro_f1"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "best_val_macro_f1_min": float(grp["best_feas_val_macro_f1"].min()),
            "best_val_macro_f1_max": float(grp["best_feas_val_macro_f1"].max()),
            "best_val_error_mean": float(grp["best_feas_val_error"].mean()),
            "best_val_error_std": float(grp["best_feas_val_error"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "final_norm_hv_mean": float(grp["final_norm_hv"].mean()),
            "final_norm_hv_std": float(grp["final_norm_hv"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "auc_norm_hv_mean": float(grp["auc_norm_hv"].mean()),
            "feasibility_rate_mean": float(grp["feasibility_rate"].mean()),
            "feasibility_rate_std": float(grp["feasibility_rate"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "ttff_mean": float(grp["time_to_first_feasible"].mean()),
            "wall_time_sec_mean": float(grp["wall_time_sec"].mean()),
        }

    if len(seeds) >= 3:
        pivot_err = df_seed_summary.pivot(index="seed", columns="method", values="best_feas_val_error")
        pivot_hv = df_seed_summary.pivot(index="seed", columns="method", values="final_norm_hv")
        pivot_fr = df_seed_summary.pivot(index="seed", columns="method", values="feasibility_rate")

        stats_out["friedman_error"] = friedman_omnibus_test({m: pivot_err[m].values for m in methods})
        stats_out["friedman_hv"] = friedman_omnibus_test({m: pivot_hv[m].values for m in methods})
        stats_out["friedman_feas_rate"] = friedman_omnibus_test({m: pivot_fr[m].values for m in methods})

        pairs = [("GP-CEI", "RandomSearch"), ("GP-CEI", "NSGA-II"), ("NSGA-II", "RandomSearch")]
        for ma, mb in pairs:
            stats_out["pairwise_error"].append(paired_comparison_stats(pivot_err[ma].values, pivot_err[mb].values, ma, mb))
            stats_out["pairwise_hv"].append(paired_comparison_stats(pivot_hv[ma].values, pivot_hv[mb].values, ma, mb))
            stats_out["pairwise_feas_rate"].append(paired_comparison_stats(pivot_fr[ma].values, pivot_fr[mb].values, ma, mb))

        # Apply Holm-Bonferroni correction across the 3 pairwise comparisons per metric
        for key in ("pairwise_error", "pairwise_hv", "pairwise_feas_rate"):
            items = stats_out[key]
            order = np.argsort([x["wilcoxon_pvalue"] for x in items])
            m_tests = len(items)
            running_max = 0.0
            for rank_idx, orig_idx in enumerate(order):
                adj = min(1.0, items[orig_idx]["wilcoxon_pvalue"] * (m_tests - rank_idx))
                running_max = max(running_max, adj)
                items[orig_idx]["wilcoxon_holm_pvalue"] = float(running_max)

    with open(results_dir / "hpo_statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)

    # 5. Extended Multi-Objective Pareto Exploration & KKT Shadow-Price Sensitivity Analysis
    print("[5/6] Running extended NSGA-II Pareto exploration & KKT shadow-price sensitivity analysis...")
    pareto_cfg = cfg["optimization"]["pareto_extended"]
    if args.demo:
        ext_evals = run_nsga2(problem, pop_size=8, n_generations=2, seed=101, enforce_param_mask=False)
    else:
        ext_evals = run_nsga2(
            problem,
            pop_size=int(pareto_cfg["pop_size"]),
            n_generations=int(pareto_cfg["n_generations"]),
            seed=int(pareto_cfg["seed"]),
            enforce_param_mask=False,
        )
    df_ext = pd.DataFrame([r.to_flat_dict(extra={"method": "NSGA-II-Extended", "seed": int(pareto_cfg["seed"]), "trial": i + 1}) for i, r in enumerate(ext_evals)])
    df_ext.to_csv(results_dir / "pareto_extended_trials.csv", index=False)

    # Unified evaluated archive (all HPO runs + extended NSGA-II + baselines)
    df_archive = pd.concat([df_trials, df_ext, df_baselines], ignore_index=True)
    df_archive_valid = df_archive[~df_archive["diverged"].fillna(False)].copy()

    # Global unconstrained Pareto front vs Feasible edge Pareto front
    all_costs = df_archive_valid[["val_error", "model_size_kb"]].values
    df_archive_valid["is_global_pareto"] = is_pareto_efficient(all_costs)

    feas_archive = df_archive_valid[df_archive_valid["is_feasible"]].copy().reset_index(drop=True)
    feas_costs = feas_archive[["val_error", "model_size_kb"]].values
    feas_archive["is_feasible_pareto"] = is_pareto_efficient(feas_costs)

    df_feas_pareto = feas_archive[feas_archive["is_feasible_pareto"]].sort_values("model_size_kb").reset_index(drop=True)
    df_global_pareto = df_archive_valid[df_archive_valid["is_global_pareto"]].sort_values("model_size_kb").reset_index(drop=True)
    df_feas_pareto.to_csv(results_dir / "pareto_front_feasible.csv", index=False)
    df_global_pareto.to_csv(results_dir / "pareto_front_global.csv", index=False)

    # KKT Sensitivity & Complementary Slackness
    df_kkt_budget, df_kkt_grid = compute_kkt_sensitivity_analysis(
        df_archive_valid,
        param_budgets=[int(p) for p in cfg["sensitivity"]["param_budgets"]],
        gap_thresholds=[float(g) for g in cfg["sensitivity"]["gap_thresholds"]],
        max_latency_ms=problem.max_latency_ms,
    )
    df_kkt_budget.to_csv(results_dir / "sensitivity_kkt_budget.csv", index=False)
    df_kkt_grid.to_csv(results_dir / "sensitivity_kkt_grid.csv", index=False)

    # 6. Select Deployment Scenario Candidates STRICTLY from Development CV & Evaluate ONCE on Held-Out Test Set!
    print("[6/6] Selecting deployment candidates strictly from Dev CV and evaluating ONCE on Held-Out Test Set...")

    def row_to_cfg(row: pd.Series) -> CandidateConfig:
        return CandidateConfig(
            h1=int(row["h1"]),
            h2=int(row["h2"]),
            dropout=float(row["dropout"]),
            lr=float(row["lr"]),
            weight_decay=float(row["weight_decay"]),
            batch_size=int(row["batch_size"]),
            optimizer=str(row["optimizer"]),
        )

    # Select candidates STRICTLY from CV metrics (zero test peeking!)
    gp_feas = df_trials[(df_trials["method"] == "GP-CEI") & (df_trials["is_feasible"])]
    rs_feas = df_trials[(df_trials["method"] == "RandomSearch") & (df_trials["is_feasible"])]

    best_gp_row = gp_feas.loc[gp_feas["val_error"].idxmin()]
    best_rs_row = rs_feas.loc[rs_feas["val_error"].idxmin()]

    knee_idx = select_knee_point(df_feas_pareto[["val_error", "model_size_kb"]].values)
    knee_row = df_feas_pareto.iloc[knee_idx]

    tiny_pool = df_feas_pareto[df_feas_pareto["model_size_kb"] <= 14.0]
    tiny_row = tiny_pool.loc[tiny_pool["val_error"].idxmin()] if len(tiny_pool) > 0 else df_feas_pareto.iloc[0]

    selected_for_test: Dict[str, CandidateConfig] = {
        "Baseline-Default (Unconstrained)": baseline_cfgs["default_unconstrained"],
        "Baseline-Compact (Heuristic)": baseline_cfgs["compact_heuristic"],
        "RandomSearch Best Feasible": row_to_cfg(best_rs_row),
        "Ultra-Tiny Edge (<=14 KiB)": row_to_cfg(tiny_row),
        "NSGA-II Balanced Knee": row_to_cfg(knee_row),
        "GP-CEI Optimal (Winner)": row_to_cfg(best_gp_row),
    }

    test_seeds = [int(s) for s in cfg["final_evaluation"]["test_seeds"]]
    df_test, test_summary, winner_cm = evaluate_on_heldout_test(bundle, cfg, selected_for_test, test_seeds)
    df_test.to_csv(results_dir / "final_test_evaluation.csv", index=False)
    with open(results_dir / "final_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)
    pd.DataFrame(winner_cm, index=[f"True_{i}" for i in range(10)], columns=[f"Pred_{i}" for i in range(10)]).to_csv(
        results_dir / "final_winner_confusion_matrix.csv"
    )

    print("\n" + "=" * 78)
    print("FINAL HELD-OUT TEST SET SUMMARY (360 UNTOUCHED SAMPLES, 10 SEEDS)")
    print("=" * 78)
    for label, s in test_summary.items():
        print(
            f"  {label:34s} | {s['n_params']:5d}p ({s['model_size_kb']:5.1f} KiB) | "
            f"Test F1={s['test_macro_f1_mean']:.4f} +/- {s['test_macro_f1_std']:.4f} | "
            f"Gap={s['gen_gap_mean']:.4f} | Lat={s['latency_p50_ms_mean']:.4f}ms | Feas={100*s['test_feasibility_rate']:5.1f}%"
        )
    print(f"\nAll results saved to: {results_dir}")
    print(f"Total pipeline wall-clock time: {time.perf_counter() - t_global:.1f}s")


if __name__ == "__main__":
    main()
