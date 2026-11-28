"""Multi-objective Pareto analysis, normalized Hypervolume, and statistical test utilities."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def is_pareto_efficient(costs: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated points for minimization across all objectives."""
    n = costs.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)

    efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if not efficient[i]:
            continue
        dominated_by_other = np.any(
            np.all(costs <= costs[i], axis=1) & np.any(costs < costs[i], axis=1)
        )
        if dominated_by_other:
            efficient[i] = False
    return efficient


def hypervolume_2d(
    points: np.ndarray,
    ref_point: Tuple[float, float],
) -> float:
    """Exact 2D hypervolume dominated by a set of minimization points w.r.t. ref_point."""
    if len(points) == 0:
        return 0.0

    pts = np.asarray(points, dtype=np.float64)
    valid = (pts[:, 0] < ref_point[0]) & (pts[:, 1] < ref_point[1])
    pts = pts[valid]
    if len(pts) == 0:
        return 0.0

    nd_mask = is_pareto_efficient(pts)
    front = pts[nd_mask]
    order = np.lexsort((front[:, 1], front[:, 0]))
    front = front[order]

    hv = 0.0
    prev_y = float(ref_point[1])
    ref_x = float(ref_point[0])
    for x, y in front:
        if y < prev_y:
            hv += (ref_x - x) * (prev_y - y)
            prev_y = y
    return float(hv)


def compute_best_so_far(
    objectives: Sequence[float],
    feasible_flags: Sequence[bool],
    infeasible_fill: float = 0.25,
) -> np.ndarray:
    """Compute monotone best-so-far feasible objective trajectory (minimization)."""
    out = np.full(len(objectives), float(infeasible_fill), dtype=np.float64)
    best = float("inf")
    for idx, (val, feas) in enumerate(zip(objectives, feasible_flags)):
        if feas and val < best:
            best = float(val)
        if np.isfinite(best):
            out[idx] = best
    return out


def compute_hv_trajectory(
    f1_vals: Sequence[float],
    f2_norm_vals: Sequence[float],
    feasible_flags: Sequence[bool],
    ref_point: Tuple[float, float] = (0.20, 1.05),
) -> np.ndarray:
    """Compute anytime feasible 2D Hypervolume curve HV_t for t = 1..T."""
    n = len(f1_vals)
    hv_curve = np.zeros(n, dtype=np.float64)
    feas_pts: List[List[float]] = []
    for t in range(n):
        if feasible_flags[t]:
            feas_pts.append([float(f1_vals[t]), float(f2_norm_vals[t])])
        if feas_pts:
            hv_curve[t] = hypervolume_2d(np.asarray(feas_pts, dtype=np.float64), ref_point=ref_point)
    return hv_curve


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Non-parametric Cliff's delta effect size in [-1, 1] (negative => a < b)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a[:, None] - arr_b[None, :]
    n_pos = np.sum(diff > 0)
    n_neg = np.sum(diff < 0)
    return float((n_pos - n_neg) / (len(arr_a) * len(arr_b)))


def paired_comparison_stats(
    method_a: Sequence[float],
    method_b: Sequence[float],
    label_a: str,
    label_b: str,
) -> Dict[str, object]:
    """Paired exact Wilcoxon signed-rank test, paired t-test, and Cliff's delta."""
    a = np.asarray(method_a, dtype=np.float64)
    b = np.asarray(method_b, dtype=np.float64)
    diff = a - b

    if np.allclose(diff, 0.0):
        t_stat, t_p = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
    else:
        t_res = stats.ttest_rel(a, b)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        try:
            w_res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="exact")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        except ValueError:
            w_res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)

    return {
        "comparison": f"{label_a} vs {label_b}",
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "paired_t_stat": t_stat,
        "paired_t_pvalue": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_p,
        "cliffs_delta": cliffs_delta(a, b),
        "n_pairs": int(len(a)),
    }


def friedman_omnibus_test(groups: Dict[str, Sequence[float]]) -> Dict[str, object]:
    """Omnibus Friedman non-parametric test across K >= 3 matched optimization methods."""
    labels = list(groups.keys())
    arrays = [np.asarray(groups[k], dtype=np.float64) for k in labels]
    res = stats.friedmanchisquare(*arrays)
    return {
        "methods": labels,
        "n_seeds": int(len(arrays[0])),
        "friedman_stat": float(res.statistic),
        "friedman_pvalue": float(res.pvalue),
    }


def select_knee_point(front_costs: np.ndarray) -> int:
    """Select knee point on a 2D Pareto front via maximum perpendicular distance to Utopia-Nadir line."""
    if len(front_costs) <= 2:
        return 0
    # Min-max normalize both objectives onto [0, 1]
    mins = front_costs.min(axis=0)
    maxs = front_costs.max(axis=0)
    span = np.where((maxs - mins) > 1e-12, maxs - mins, 1.0)
    norm = (front_costs - mins) / span

    # Extreme points after sorting by obj 0
    order = np.argsort(norm[:, 0])
    p_start = norm[order[0]]
    p_end = norm[order[-1]]
    line_vec = p_end - p_start
    line_len = np.linalg.norm(line_vec)
    if line_len < 1e-12:
        return int(order[0])

    # Exact 2D scalar cross-product magnitude for perpendicular distance to Utopia-Nadir chord
    diff = p_start - norm
    dists = np.abs(line_vec[0] * diff[:, 1] - line_vec[1] * diff[:, 0]) / line_len
    return int(np.argmax(dists))
