"""Mathematical optimization problem formulation, search space encoding, and CV evaluator."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .data_utils import DatasetBundle
from .models import (
    analytical_flops,
    analytical_macs,
    analytical_param_count,
    measure_inference_latency_ms,
    model_size_kb,
    train_and_evaluate_split,
)


@dataclass(frozen=True)
class CandidateConfig:
    """Decision variable vector x = (h1, h2, dropout, lr, weight_decay, batch_size, optimizer)."""

    h1: int
    h2: int
    dropout: float
    lr: float
    weight_decay: float
    batch_size: int
    optimizer: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def cache_key(self) -> Tuple[Any, ...]:
        """Rounded canonical key to prevent duplicate CV evaluations."""
        return (
            self.h1,
            self.h2,
            round(self.dropout, 3),
            round(math.log10(self.lr), 3),
            round(math.log10(self.weight_decay), 3),
            self.batch_size,
            self.optimizer,
        )


@dataclass
class EvaluationResult:
    """Complete trial record containing objectives, constraints, feasibility, and diagnostics."""

    config: CandidateConfig
    # Primary objective (minimize)
    val_error: float            # f1(x) = 1 - CV Macro-F1
    val_macro_f1: float
    val_macro_f1_std: float
    val_acc: float
    train_acc: float
    val_loss: float
    train_loss: float
    # Secondary objective & hardware metrics
    n_params: int
    model_size_kb: float        # f2(x) = 4 * P(x) / 1024  (FP32 KiB)
    macs: int
    flops: int
    latency_p50_ms: float
    latency_p95_ms: float
    gen_gap: float              # Acc_train - Acc_val  (both under model.eval())
    # Inequality constraints g_i(x) <= 0
    g1_params: float            # P(x) - P_max
    g2_latency: float           # L_p50(x) - L_max
    g3_gen_gap: float           # gen_gap - Delta_max
    g1_feasible: bool
    g2_feasible: bool
    g3_feasible: bool
    is_feasible: bool
    total_violation: float      # Scale-normalized aggregate violation >= 0
    diverged: bool
    eval_time_sec: float
    fold_f1s: List[float]

    def to_flat_dict(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        if extra:
            row.update(extra)
        row.update(self.config.to_dict())
        row.update(
            {
                "val_error": self.val_error,
                "val_macro_f1": self.val_macro_f1,
                "val_macro_f1_std": self.val_macro_f1_std,
                "val_acc": self.val_acc,
                "train_acc": self.train_acc,
                "val_loss": self.val_loss,
                "train_loss": self.train_loss,
                "n_params": self.n_params,
                "model_size_kb": self.model_size_kb,
                "macs": self.macs,
                "flops": self.flops,
                "latency_p50_ms": self.latency_p50_ms,
                "latency_p95_ms": self.latency_p95_ms,
                "gen_gap": self.gen_gap,
                "g1_params": self.g1_params,
                "g2_latency": self.g2_latency,
                "g3_gen_gap": self.g3_gen_gap,
                "g1_feasible": self.g1_feasible,
                "g2_feasible": self.g2_feasible,
                "g3_feasible": self.g3_feasible,
                "is_feasible": self.is_feasible,
                "total_violation": self.total_violation,
                "diverged": self.diverged,
                "eval_time_sec": self.eval_time_sec,
            }
        )
        return row


class SearchSpace:
    """Mixed-integer / continuous decision space with GP-friendly 8D encoding."""

    def __init__(self, space_cfg: Dict[str, Any]) -> None:
        self.h1_choices: List[int] = [int(v) for v in space_cfg["h1_choices"]]
        self.h2_choices: List[int] = [int(v) for v in space_cfg["h2_choices"]]
        self.h2_nonzero: List[int] = [v for v in self.h2_choices if v > 0]
        self.dropout_min, self.dropout_max = [float(v) for v in space_cfg["dropout_bounds"]]
        self.lr_min, self.lr_max = [float(v) for v in space_cfg["lr_bounds"]]
        self.wd_min, self.wd_max = [float(v) for v in space_cfg["weight_decay_bounds"]]
        self.batch_choices: List[int] = [int(v) for v in space_cfg["batch_size_choices"]]
        self.opt_choices: List[str] = [str(v) for v in space_cfg["optimizer_choices"]]

        self._log2_h1_min = math.log2(min(self.h1_choices))
        self._log2_h1_max = math.log2(max(self.h1_choices))
        self._log2_h2_min = math.log2(min(self.h2_nonzero))
        self._log2_h2_max = math.log2(max(self.h2_nonzero))
        self._log10_lr_min = math.log10(self.lr_min)
        self._log10_lr_max = math.log10(self.lr_max)
        self._log10_wd_min = math.log10(self.wd_min)
        self._log10_wd_max = math.log10(self.wd_max)
        self._log2_bs_min = math.log2(min(self.batch_choices))
        self._log2_bs_max = math.log2(max(self.batch_choices))

    def valid_architectures(self, max_params_filter: Optional[int] = None) -> List[Tuple[int, int]]:
        pairs = [
            (h1, h2)
            for h1 in self.h1_choices
            for h2 in self.h2_choices
            if (max_params_filter is None or analytical_param_count(h1, h2) <= max_params_filter)
        ]
        pairs.sort(key=lambda p: analytical_param_count(p[0], p[1]))
        return pairs

    def sample_random(
        self,
        rng: np.random.Generator,
        max_params_filter: Optional[int] = None,
    ) -> CandidateConfig:
        """Sample uniformly (log-uniform for lr, wd) from Omega, optionally respecting P(x) <= max_params."""
        pairs = self.valid_architectures(max_params_filter)
        h1, h2 = pairs[int(rng.integers(0, len(pairs)))]
        dropout = float(np.round(rng.uniform(self.dropout_min, self.dropout_max), 4))
        lr = float(10.0 ** rng.uniform(self._log10_lr_min, self._log10_lr_max))
        wd = float(10.0 ** rng.uniform(self._log10_wd_min, self._log10_wd_max))
        bs = int(rng.choice(self.batch_choices))
        opt = str(rng.choice(self.opt_choices))
        return CandidateConfig(h1=h1, h2=h2, dropout=dropout, lr=lr, weight_decay=wd, batch_size=bs, optimizer=opt)

    def sample_lhs(
        self,
        n_samples: int,
        rng: np.random.Generator,
        max_params_filter: Optional[int] = None,
    ) -> List[CandidateConfig]:
        """Stratified Latin Hypercube-like initial design for space-filling exploration."""
        valid_arch_pairs = self.valid_architectures(max_params_filter)

        def strat_u(k: int) -> np.ndarray:
            edges = np.linspace(0.0, 1.0, k + 1)
            u = rng.uniform(edges[:-1], edges[1:])
            rng.shuffle(u)
            return u

        u_arch = strat_u(n_samples)
        u_drop = strat_u(n_samples)
        u_lr = strat_u(n_samples)
        u_wd = strat_u(n_samples)
        u_bs = strat_u(n_samples)
        u_opt = strat_u(n_samples)

        configs: List[CandidateConfig] = []
        n_arch = len(valid_arch_pairs)
        for i in range(n_samples):
            arch_idx = min(int(u_arch[i] * n_arch), n_arch - 1)
            h1, h2 = valid_arch_pairs[arch_idx]
            dropout = float(np.round(self.dropout_min + u_drop[i] * (self.dropout_max - self.dropout_min), 4))
            lr = float(10.0 ** (self._log10_lr_min + u_lr[i] * (self._log10_lr_max - self._log10_lr_min)))
            wd = float(10.0 ** (self._log10_wd_min + u_wd[i] * (self._log10_wd_max - self._log10_wd_min)))
            bs = self.batch_choices[min(int(u_bs[i] * len(self.batch_choices)), len(self.batch_choices) - 1)]
            opt = self.opt_choices[min(int(u_opt[i] * len(self.opt_choices)), len(self.opt_choices) - 1)]
            configs.append(
                CandidateConfig(h1=h1, h2=h2, dropout=dropout, lr=lr, weight_decay=wd, batch_size=bs, optimizer=opt)
            )
        return configs

    def encode_for_gp(self, cfg: CandidateConfig) -> np.ndarray:
        """Encode mixed-integer CandidateConfig into 8D unit hypercube [0, 1]^8.

        Separates the binary 2nd-layer indicator z1 = I(h2 > 0) from conditional log-width z2
        to avoid a kernel discontinuity between 1-layer and 2-layer topologies.
        """
        z0 = (math.log2(cfg.h1) - self._log2_h1_min) / (self._log2_h1_max - self._log2_h1_min)
        z1 = 1.0 if cfg.h2 > 0 else 0.0
        z2 = (
            (math.log2(cfg.h2) - self._log2_h2_min) / (self._log2_h2_max - self._log2_h2_min)
            if cfg.h2 > 0
            else 0.0
        )
        z3 = (cfg.dropout - self.dropout_min) / (self.dropout_max - self.dropout_min)
        z4 = (math.log10(cfg.lr) - self._log10_lr_min) / (self._log10_lr_max - self._log10_lr_min)
        z5 = (math.log10(cfg.weight_decay) - self._log10_wd_min) / (self._log10_wd_max - self._log10_wd_min)
        z6 = (math.log2(cfg.batch_size) - self._log2_bs_min) / (self._log2_bs_max - self._log2_bs_min)
        z7 = 1.0 if cfg.optimizer == "AdamW" else 0.0
        return np.array([z0, z1, z2, z3, z4, z5, z6, z7], dtype=np.float64)

    def encode_batch(self, configs: List[CandidateConfig]) -> np.ndarray:
        return np.vstack([self.encode_for_gp(c) for c in configs])

    def mutate(
        self,
        cfg: CandidateConfig,
        rng: np.random.Generator,
        mutation_prob: float = 0.25,
    ) -> CandidateConfig:
        """Ordinal creep (+-1 step / reset) for discrete widths + polynomial/Gaussian mutation for continuous."""
        h1, h2 = cfg.h1, cfg.h2
        dropout, lr, wd = cfg.dropout, cfg.lr, cfg.weight_decay
        bs, opt = cfg.batch_size, cfg.optimizer

        if rng.random() < mutation_prob:
            if rng.random() < 0.80:
                idx = self.h1_choices.index(h1)
                step = int(rng.choice([-1, 1]))
                h1 = self.h1_choices[int(np.clip(idx + step, 0, len(self.h1_choices) - 1))]
            else:
                h1 = int(rng.choice(self.h1_choices))

        if rng.random() < mutation_prob:
            if rng.random() < 0.80:
                idx = self.h2_choices.index(h2)
                step = int(rng.choice([-1, 1]))
                h2 = self.h2_choices[int(np.clip(idx + step, 0, len(self.h2_choices) - 1))]
            else:
                h2 = int(rng.choice(self.h2_choices))

        if rng.random() < mutation_prob:
            dropout = float(np.round(np.clip(dropout + rng.normal(0.0, 0.08), self.dropout_min, self.dropout_max), 4))

        if rng.random() < mutation_prob:
            log_lr = math.log10(lr) + float(rng.normal(0.0, 0.30))
            lr = float(10.0 ** np.clip(log_lr, self._log10_lr_min, self._log10_lr_max))

        if rng.random() < mutation_prob:
            log_wd = math.log10(wd) + float(rng.normal(0.0, 0.45))
            wd = float(10.0 ** np.clip(log_wd, self._log10_wd_min, self._log10_wd_max))

        if rng.random() < mutation_prob:
            bs = int(rng.choice(self.batch_choices))

        if rng.random() < mutation_prob:
            opt = self.opt_choices[1 - self.opt_choices.index(opt)]

        return CandidateConfig(h1=h1, h2=h2, dropout=dropout, lr=lr, weight_decay=wd, batch_size=bs, optimizer=opt)

    def crossover(
        self,
        parent_a: CandidateConfig,
        parent_b: CandidateConfig,
        rng: np.random.Generator,
        crossover_prob: float = 0.90,
        eta_c: float = 15.0,
    ) -> Tuple[CandidateConfig, CandidateConfig]:
        """Uniform crossover on discrete genes + SBX (eta_c=15) on continuous normalized genes."""
        if rng.random() > crossover_prob:
            return parent_a, parent_b

        def pick(a: Any, b: Any) -> Tuple[Any, Any]:
            return (a, b) if rng.random() < 0.5 else (b, a)

        def sbx_scalar(x1: float, x2: float, lo: float, hi: float) -> Tuple[float, float]:
            u = float(rng.random())
            beta = (2.0 * u) ** (1.0 / (eta_c + 1.0)) if u <= 0.5 else (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta_c + 1.0))
            c1 = 0.5 * ((1.0 + beta) * x1 + (1.0 - beta) * x2)
            c2 = 0.5 * ((1.0 - beta) * x1 + (1.0 + beta) * x2)
            return float(np.clip(c1, lo, hi)), float(np.clip(c2, lo, hi))

        h1_1, h1_2 = pick(parent_a.h1, parent_b.h1)
        h2_1, h2_2 = pick(parent_a.h2, parent_b.h2)
        bs_1, bs_2 = pick(parent_a.batch_size, parent_b.batch_size)
        opt_1, opt_2 = pick(parent_a.optimizer, parent_b.optimizer)

        d_1, d_2 = sbx_scalar(parent_a.dropout, parent_b.dropout, self.dropout_min, self.dropout_max)
        d_1, d_2 = float(np.round(d_1, 4)), float(np.round(d_2, 4))

        llr_1, llr_2 = sbx_scalar(math.log10(parent_a.lr), math.log10(parent_b.lr), self._log10_lr_min, self._log10_lr_max)
        lwd_1, lwd_2 = sbx_scalar(
            math.log10(parent_a.weight_decay), math.log10(parent_b.weight_decay), self._log10_wd_min, self._log10_wd_max
        )

        c1 = CandidateConfig(h1=h1_1, h2=h2_1, dropout=d_1, lr=float(10.0**llr_1), weight_decay=float(10.0**lwd_1), batch_size=bs_1, optimizer=opt_1)
        c2 = CandidateConfig(h1=h1_2, h2=h2_2, dropout=d_2, lr=float(10.0**llr_2), weight_decay=float(10.0**lwd_2), batch_size=bs_2, optimizer=opt_2)
        return c1, c2


class ConstrainedMLPOptimizationProblem:
    """5-Fold Stratified CV objective and constraint evaluator (strictly zero test leakage)."""

    def __init__(
        self,
        bundle: DatasetBundle,
        cfg: Dict[str, Any],
        eval_base_seed: int = 42,
    ) -> None:
        self.bundle = bundle
        self.cfg = cfg
        self.eval_base_seed = int(eval_base_seed)
        self.space = SearchSpace(cfg["search_space"])

        self.epochs = int(cfg["training"]["epochs"])
        self.use_cosine_lr = bool(cfg["training"].get("use_cosine_lr", True))
        self.lat_bs = int(cfg["training"]["latency_batch_size"])
        self.lat_warmup = int(cfg["training"]["latency_warmup_runs"])
        self.lat_runs = int(cfg["training"]["latency_timed_runs"])

        self.max_params = int(cfg["constraints"]["max_params"])
        self.max_latency_ms = float(cfg["constraints"]["max_latency_ms"])
        self.max_gen_gap = float(cfg["constraints"]["max_gen_gap"])

    def evaluate(self, candidate: CandidateConfig) -> EvaluationResult:
        """Run full 5-fold Stratified CV on Development set and verify all constraints."""
        torch.set_num_threads(1)
        t0 = time.perf_counter()

        n_params_exact = analytical_param_count(candidate.h1, candidate.h2, self.bundle.n_features, self.bundle.n_classes)
        macs_exact = analytical_macs(candidate.h1, candidate.h2, self.bundle.n_features, self.bundle.n_classes)
        flops_exact = analytical_flops(candidate.h1, candidate.h2, self.bundle.n_features, self.bundle.n_classes)
        size_kb = model_size_kb(n_params_exact)

        fold_f1s: List[float] = []
        fold_val_accs: List[float] = []
        fold_tr_accs: List[float] = []
        fold_val_losses: List[float] = []
        fold_tr_losses: List[float] = []
        any_diverged = False
        last_model = None

        for fold in self.bundle.folds:
            model, m = train_and_evaluate_split(
                X_train=fold.X_train,
                y_train=fold.y_train,
                X_val=fold.X_val,
                y_val=fold.y_val,
                h1=candidate.h1,
                h2=candidate.h2,
                dropout=candidate.dropout,
                lr=candidate.lr,
                weight_decay=candidate.weight_decay,
                batch_size=candidate.batch_size,
                opt_name=candidate.optimizer,
                epochs=self.epochs,
                use_cosine_lr=self.use_cosine_lr,
                seed=self.eval_base_seed + fold.fold_idx * 17,
                record_history=False,
            )
            last_model = model
            any_diverged = any_diverged or bool(m.get("diverged", False))
            fold_f1s.append(float(m["val_macro_f1"]))
            fold_val_accs.append(float(m["val_acc"]))
            fold_tr_accs.append(float(m["train_acc"]))
            fold_val_losses.append(float(m["val_loss"]))
            fold_tr_losses.append(float(m["train_loss"]))

        assert last_model is not None
        assert last_model.count_parameters() == n_params_exact, (
            f"Analytical param mismatch: {last_model.count_parameters()} != {n_params_exact}"
        )

        lat_p50, lat_p95 = measure_inference_latency_ms(
            last_model,
            batch_size=self.lat_bs,
            d_in=self.bundle.n_features,
            warmup_runs=self.lat_warmup,
            timed_runs=self.lat_runs,
            seed=self.eval_base_seed,
        )

        val_f1_mean = float(np.mean(fold_f1s))
        val_f1_std = float(np.std(fold_f1s, ddof=1))
        val_acc_mean = float(np.mean(fold_val_accs))
        tr_acc_mean = float(np.mean(fold_tr_accs))
        val_loss_mean = float(np.mean(fold_val_losses))
        tr_loss_mean = float(np.mean(fold_tr_losses))
        val_error = 1.0 - val_f1_mean
        gen_gap = tr_acc_mean - val_acc_mean

        # Inequality constraints g_i(x) <= 0
        g1 = float(n_params_exact - self.max_params)
        g2 = float(lat_p50 - self.max_latency_ms)
        g3 = float(gen_gap - self.max_gen_gap)

        g1_ok = g1 <= 0.0
        g2_ok = g2 <= 0.0
        g3_ok = g3 <= 0.0
        is_feasible = (not any_diverged) and g1_ok and g2_ok and g3_ok

        total_violation = (
            max(0.0, g1) / float(self.max_params)
            + max(0.0, g2) / float(self.max_latency_ms)
            + max(0.0, g3) / float(self.max_gen_gap)
            + (1.0 if any_diverged else 0.0)
        )

        elapsed = float(time.perf_counter() - t0)
        return EvaluationResult(
            config=candidate,
            val_error=val_error,
            val_macro_f1=val_f1_mean,
            val_macro_f1_std=val_f1_std,
            val_acc=val_acc_mean,
            train_acc=tr_acc_mean,
            val_loss=val_loss_mean,
            train_loss=tr_loss_mean,
            n_params=n_params_exact,
            model_size_kb=size_kb,
            macs=macs_exact,
            flops=flops_exact,
            latency_p50_ms=lat_p50,
            latency_p95_ms=lat_p95,
            gen_gap=gen_gap,
            g1_params=g1,
            g2_latency=g2,
            g3_gen_gap=g3,
            g1_feasible=g1_ok,
            g2_feasible=g2_ok,
            g3_feasible=g3_ok,
            is_feasible=is_feasible,
            total_violation=float(total_violation),
            diverged=any_diverged,
            eval_time_sec=elapsed,
            fold_f1s=fold_f1s,
        )
