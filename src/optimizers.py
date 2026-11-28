"""Optimization algorithms: Random Search, GP-CEI (Log-CEI Bayesian Optimization), and Constrained NSGA-II.

All methods share the exact same evaluation budget, objective evaluator, and logging schema.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import log_ndtr
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .problem import CandidateConfig, ConstrainedMLPOptimizationProblem, EvaluationResult


def _log_expected_improvement(
    mu: np.ndarray,
    sigma: np.ndarray,
    f_best: float,
    xi: float = 0.001,
) -> np.ndarray:
    """Numerically stable log Expected Improvement (minimization) avoiding float64 underflow."""
    sigma_safe = np.maximum(sigma, 1e-12)
    imp = f_best - mu - xi
    z = imp / sigma_safe

    # Standard region vs deep negative tail asymptotic approximation (Ament et al., 2023)
    log_ei = np.full_like(z, -1e6, dtype=np.float64)
    normal_mask = z > -25.0
    if np.any(normal_mask):
        zm = z[normal_mask]
        sm = sigma_safe[normal_mask]
        ei_val = np.maximum(imp[normal_mask] * norm.cdf(zm) + sm * norm.pdf(zm), 1e-300)
        log_ei[normal_mask] = np.log(ei_val)

    tail_mask = ~normal_mask
    if np.any(tail_mask):
        zt = z[tail_mask]
        st = sigma_safe[tail_mask]
        # Asymptotic expansion for z << 0: Phi(z) * z + phi(z) ~ phi(z) / z^2
        log_ei[tail_mask] = np.log(st) + norm.logpdf(zt) - 2.0 * np.log(np.abs(zt))

    return log_ei


def run_random_search(
    problem: ConstrainedMLPOptimizationProblem,
    budget: int,
    seed: int,
) -> List[EvaluationResult]:
    """Fair Random Search baseline over the full mixed-integer search space Omega."""
    rng = np.random.default_rng(seed)
    results: List[EvaluationResult] = []
    seen = set()

    while len(results) < budget:
        cand = problem.space.sample_random(rng, max_params_filter=None)
        if cand.cache_key() in seen:
            continue
        seen.add(cand.cache_key())
        results.append(problem.evaluate(cand))

    return results


def _fit_ard_matern_gp(X: np.ndarray, y: np.ndarray, seed: int) -> GaussianProcessRegressor:
    """Fit ARD Matérn-5/2 GP with inferred homoscedastic WhiteKernel noise."""
    n_dim = X.shape[1]
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(n_dim), length_scale_bounds=(1e-2, 1e2), nu=2.5)
        + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 1e-1))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=2,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        gp.fit(X, y)
    return gp


def run_gp_cei(
    problem: ConstrainedMLPOptimizationProblem,
    budget: int,
    seed: int,
    n_initial_lhs: int = 8,
    n_candidates: int = 2500,
    xi: float = 0.001,
) -> List[EvaluationResult]:
    """Constrained Bayesian Optimization using Two-Phase Log-CEI (Gardner et al. 2014; Ament et al. 2023).

    - Hard white-box constraint g1(x) = P(x) - P_max <= 0 enforced exactly on the candidate domain.
    - Empirical stochastic constraints g2 (latency) and g3 (generalization gap) modeled via
      independent ARD Matérn-5/2 + WhiteKernel GPs.
    - Phase I (no feasible point yet): maximize sum log PoF_i(x).
    - Phase II (feasible point exists): maximize log EI(x; f_min_feas) + sum log PoF_i(x).
    """
    rng = np.random.default_rng(seed)
    results: List[EvaluationResult] = []
    seen = set()

    # Step 1: Space-filling LHS initialization strictly within white-box feasible domain g1(x) <= 0
    init_configs = problem.space.sample_lhs(
        n_samples=min(n_initial_lhs, budget),
        rng=rng,
        max_params_filter=problem.max_params,
    )
    for cfg in init_configs:
        seen.add(cfg.cache_key())
        results.append(problem.evaluate(cfg))

    # Step 2: Sequential Log-CEI acquisition loop
    for step_idx in range(len(results), budget):
        X_obs = problem.space.encode_batch([r.config for r in results])
        y_obj = np.array([r.val_error for r in results], dtype=np.float64)
        y_g2 = np.array([r.g2_latency for r in results], dtype=np.float64)
        y_g3 = np.array([r.g3_gen_gap for r in results], dtype=np.float64)

        gp_obj = _fit_ard_matern_gp(X_obs, y_obj, seed=seed + step_idx * 3)
        gp_g2 = _fit_ard_matern_gp(X_obs, y_g2, seed=seed + step_idx * 3 + 1)
        gp_g3 = _fit_ard_matern_gp(X_obs, y_g3, seed=seed + step_idx * 3 + 2)

        # Draw large candidate pool strictly inside exact white-box constraint g1(x) <= 0
        cand_pool: List[CandidateConfig] = []
        while len(cand_pool) < n_candidates:
            c = problem.space.sample_random(rng, max_params_filter=problem.max_params)
            if c.cache_key() not in seen:
                cand_pool.append(c)

        X_cand = problem.space.encode_batch(cand_pool)
        mu_f, std_f = gp_obj.predict(X_cand, return_std=True)
        mu_g2, std_g2 = gp_g2.predict(X_cand, return_std=True)
        mu_g3, std_g3 = gp_g3.predict(X_cand, return_std=True)

        # Log probability of feasibility: log Phi(-mu_g / sigma_g)
        log_pof_g2 = log_ndtr(-mu_g2 / np.maximum(std_g2, 1e-9))
        log_pof_g3 = log_ndtr(-mu_g3 / np.maximum(std_g3, 1e-9))
        log_pof_total = log_pof_g2 + log_pof_g3

        feasible_errors = [r.val_error for r in results if r.is_feasible]
        if feasible_errors:
            # Phase II: Log Constrained Expected Improvement
            f_best_feas = float(min(feasible_errors))
            log_ei = _log_expected_improvement(mu_f, std_f, f_best=f_best_feas, xi=xi)
            acq = log_ei + log_pof_total
        else:
            # Phase I: Pure Feasibility Restoration (Max Log Probability of Feasibility)
            acq = log_pof_total

        best_idx = int(np.argmax(acq))
        next_cfg = cand_pool[best_idx]
        seen.add(next_cfg.cache_key())
        results.append(problem.evaluate(next_cfg))

    return results


def _constraint_dominates(a: EvaluationResult, b: EvaluationResult) -> bool:
    """Deb's Constraint-Domination Principle (Deb et al., 2002) for bi-objective (val_error, model_size_kb)."""
    if a.is_feasible and not b.is_feasible:
        return True
    if not a.is_feasible and b.is_feasible:
        return False
    if not a.is_feasible and not b.is_feasible:
        return a.total_violation < b.total_violation

    # Both feasible: standard Pareto dominance over (f1=val_error, f2=model_size_kb)
    le_all = (a.val_error <= b.val_error) and (a.model_size_kb <= b.model_size_kb)
    lt_any = (a.val_error < b.val_error) or (a.model_size_kb < b.model_size_kb)
    return le_all and lt_any


def _fast_nondominated_sort(pop: List[EvaluationResult]) -> List[List[int]]:
    """NSGA-II fast non-dominated sorting using Deb's constraint-domination."""
    n = len(pop)
    dominates_list: List[List[int]] = [[] for _ in range(n)]
    domination_count = [0] * n
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _constraint_dominates(pop[p], pop[q]):
                dominates_list[p].append(q)
            elif _constraint_dominates(pop[q], pop[p]):
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dominates_list[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)

    return [f for f in fronts if f]


def _crowding_distance(pop: List[EvaluationResult], front: List[int]) -> Dict[int, float]:
    """Compute crowding distance over (val_error, model_size_kb) within a Pareto front."""
    dist = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            dist[idx] = float("inf")
        return dist

    for obj_getter in (lambda r: r.val_error, lambda r: r.model_size_kb):
        sorted_f = sorted(front, key=lambda idx: obj_getter(pop[idx]))
        dist[sorted_f[0]] = float("inf")
        dist[sorted_f[-1]] = float("inf")
        f_min = obj_getter(pop[sorted_f[0]])
        f_max = obj_getter(pop[sorted_f[-1]])
        span = f_max - f_min
        if span <= 1e-12:
            continue
        for k in range(1, len(sorted_f) - 1):
            prev_val = obj_getter(pop[sorted_f[k - 1]])
            next_val = obj_getter(pop[sorted_f[k + 1]])
            dist[sorted_f[k]] += (next_val - prev_val) / span

    return dist


def run_nsga2(
    problem: ConstrainedMLPOptimizationProblem,
    pop_size: int,
    n_generations: int,
    seed: int,
    crossover_prob: float = 0.90,
    mutation_prob: float = 0.25,
    enforce_param_mask: bool = False,
) -> List[EvaluationResult]:
    """Constrained Multi-Objective NSGA-II optimizing (val_error, model_size_kb) under g1, g2, g3 <= 0.

    Returns the exact chronological evaluation trace of length <= pop_size * n_generations.
    Uses a canonical evaluation hash-cache so zero CV budget is wasted on duplicate configs.
    """
    rng = np.random.default_rng(seed)
    total_budget = pop_size * n_generations
    all_evals: List[EvaluationResult] = []
    cache: Dict[Tuple[object, ...], EvaluationResult] = {}

    def eval_cached(cfg: CandidateConfig) -> EvaluationResult:
        key = cfg.cache_key()
        if key in cache:
            return cache[key]
        res = problem.evaluate(cfg)
        cache[key] = res
        all_evals.append(res)
        return res

    # Generation 0: LHS space-filling initial population
    max_p_filter = problem.max_params if enforce_param_mask else None
    init_cfgs = problem.space.sample_lhs(pop_size, rng=rng, max_params_filter=max_p_filter)
    population: List[EvaluationResult] = [eval_cached(c) for c in init_cfgs]

    # Generations 1 .. n_generations-1
    for _gen in range(1, n_generations):
        if len(all_evals) >= total_budget:
            break

        fronts = _fast_nondominated_sort(population)
        rank_map: Dict[int, int] = {}
        crowd_map: Dict[int, float] = {}
        for r_idx, front in enumerate(fronts):
            cd = _crowding_distance(population, front)
            for idx in front:
                rank_map[idx] = r_idx
                crowd_map[idx] = cd[idx]

        def tournament_select() -> CandidateConfig:
            i, j = rng.choice(len(population), size=2, replace=False)
            if rank_map[i] < rank_map[j]:
                return population[i].config
            if rank_map[j] < rank_map[i]:
                return population[j].config
            return population[i].config if crowd_map[i] >= crowd_map[j] else population[j].config

        offspring_results: List[EvaluationResult] = []
        attempts = 0
        while len(offspring_results) < pop_size and len(all_evals) < total_budget and attempts < pop_size * 10:
            attempts += 1
            p1 = tournament_select()
            p2 = tournament_select()
            c1, c2 = problem.space.crossover(p1, p2, rng=rng, crossover_prob=crossover_prob)
            for child in (c1, c2):
                if len(offspring_results) >= pop_size or len(all_evals) >= total_budget:
                    break
                child = problem.space.mutate(child, rng=rng, mutation_prob=mutation_prob)
                if child.cache_key() in cache:
                    # Force small perturbation to avoid wasting offspring slot on exact duplicate
                    child = problem.space.mutate(child, rng=rng, mutation_prob=0.60)
                if child.cache_key() not in cache:
                    offspring_results.append(eval_cached(child))

        # Environmental selection (mu + lambda) -> next population of size pop_size
        combined = population + offspring_results
        combined_fronts = _fast_nondominated_sort(combined)
        next_pop: List[EvaluationResult] = []
        for front in combined_fronts:
            if len(next_pop) + len(front) <= pop_size:
                next_pop.extend([combined[idx] for idx in front])
            else:
                cd = _crowding_distance(combined, front)
                sorted_rem = sorted(front, key=lambda idx: cd[idx], reverse=True)
                slots = pop_size - len(next_pop)
                next_pop.extend([combined[idx] for idx in sorted_rem[:slots]])
                break
        population = next_pop

    # Fill any remaining budget slots if crossover hit duplicates
    while len(all_evals) < total_budget:
        cand = problem.space.sample_random(rng, max_params_filter=max_p_filter)
        if cand.cache_key() not in cache:
            eval_cached(cand)

    return all_evals[:total_budget]
