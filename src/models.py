"""Compact PyTorch MLP architecture, exact complexity formulas, and training utilities."""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


def set_global_seed(seed: int) -> None:
    """Enforce deterministic seeding across Python, NumPy, and PyTorch CPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def analytical_param_count(h1: int, h2: int, d_in: int = 64, n_classes: int = 10) -> int:
    """Exact unified closed-form parameter count P(h1, h2) including all bias terms.

    Let delta = I[h2 > 0] in {0, 1}:
        P(h1, h2) = (d_in + n_classes + 1 - n_classes * delta) * h1
                    + h1 * h2 + (n_classes + 1) * h2 + n_classes
    For d_in=64, n_classes=10:
        h2 == 0: 75 * h1 + 10
        h2 >  0: 65 * h1 + h1 * h2 + 11 * h2 + 10
    """
    delta = 1 if h2 > 0 else 0
    return (d_in + n_classes + 1 - n_classes * delta) * h1 + h1 * h2 + (n_classes + 1) * h2 + n_classes


def analytical_macs(h1: int, h2: int, d_in: int = 64, n_classes: int = 10) -> int:
    """Exact single-sample Multiply-Accumulate operations C_MAC(h1, h2).

    Let delta = I[h2 > 0]:
        C_MAC(h1, h2) = (d_in + n_classes - n_classes * delta) * h1 + h1 * h2 + n_classes * h2
    Note the structural collinearity identity for dense MLPs:
        P(h1, h2) - C_MAC(h1, h2) == h1 + h2 + n_classes  (bias count only).
    """
    delta = 1 if h2 > 0 else 0
    return (d_in + n_classes - n_classes * delta) * h1 + h1 * h2 + n_classes * h2


def analytical_flops(h1: int, h2: int, d_in: int = 64, n_classes: int = 10) -> int:
    """Exact single-sample inference FLOPs: 2 * C_MAC (mult + add + bias) + ReLU ops."""
    return 2 * analytical_macs(h1, h2, d_in, n_classes) + h1 + h2


def model_size_kb(param_count: int, bytes_per_param: int = 4) -> float:
    """FP32 model weight footprint in KiB (1 KiB = 1024 bytes)."""
    return (param_count * bytes_per_param) / 1024.0


class CompactMLP(nn.Module):
    """Variable-depth (1 or 2 hidden layers) MLP for edge classification."""

    def __init__(
        self,
        h1: int,
        h2: int,
        dropout: float,
        d_in: int = 64,
        n_classes: int = 10,
    ) -> None:
        super().__init__()
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.dropout = float(dropout)

        layers: List[nn.Module] = [nn.Linear(d_in, self.h1), nn.ReLU()]
        if self.dropout > 0.0:
            layers.append(nn.Dropout(p=self.dropout))

        if self.h2 > 0:
            layers.append(nn.Linear(self.h1, self.h2))
            layers.append(nn.ReLU())
            if self.dropout > 0.0:
                layers.append(nn.Dropout(p=self.dropout))
            layers.append(nn.Linear(self.h2, n_classes))
        else:
            layers.append(nn.Linear(self.h1, n_classes))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_optimizer(
    model: nn.Module,
    opt_name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Construct first-order optimizer by name."""
    name = opt_name.lower()
    if name in ("adamw",):
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name in ("adam",):
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name in ("rmsprop",):
        return torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.0)
    if name in ("sgd", "sgd_momentum", "sgd+momentum"):
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


def measure_inference_latency_ms(
    model: nn.Module,
    batch_size: int = 32,
    d_in: int = 64,
    warmup_runs: int = 50,
    timed_runs: int = 300,
    seed: int = 0,
) -> Tuple[float, float]:
    """Measure median (p50) and p95 single-thread CPU inference latency in milliseconds."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    x_dummy = torch.randn(batch_size, d_in, generator=g)

    with torch.inference_mode():
        for _ in range(warmup_runs):
            _ = model(x_dummy)

        timings = np.empty(timed_runs, dtype=np.float64)
        for i in range(timed_runs):
            t0 = time.perf_counter_ns()
            _ = model(x_dummy)
            timings[i] = (time.perf_counter_ns() - t0) / 1e6

    return float(np.median(timings)), float(np.percentile(timings, 95))


def train_and_evaluate_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    h1: int,
    h2: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    batch_size: int,
    opt_name: str,
    epochs: int = 35,
    use_cosine_lr: bool = True,
    seed: int = 42,
    record_history: bool = False,
) -> Tuple[CompactMLP, Dict[str, object]]:
    """Train a CompactMLP on a single train/val split and evaluate strictly under model.eval()."""
    set_global_seed(seed)
    X_tr_t = torch.from_numpy(X_train)
    y_tr_t = torch.from_numpy(y_train)
    X_va_t = torch.from_numpy(X_val)
    y_va_t = torch.from_numpy(y_val)

    model = CompactMLP(h1=h1, h2=h2, dropout=dropout, d_in=X_train.shape[1], n_classes=10)
    optimizer = build_optimizer(model, opt_name=opt_name, lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
        if use_cosine_lr
        else None
    )
    criterion = nn.CrossEntropyLoss()

    n_samples = len(X_tr_t)
    gen = torch.Generator().manual_seed(seed)

    history: List[Dict[str, float]] = []
    diverged = False
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, generator=gen)
        X_shuf = X_tr_t[perm]
        y_shuf = y_tr_t[perm]
        for start in range(0, n_samples, batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_shuf[start : start + batch_size])
            loss = criterion(logits, y_shuf[start : start + batch_size])
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        if diverged:
            break
        if scheduler is not None:
            scheduler.step()

        if record_history:
            model.eval()
            with torch.inference_mode():
                tr_logits = model(X_tr_t)
                va_logits = model(X_va_t)
                tr_loss = float(criterion(tr_logits, y_tr_t).item())
                va_loss = float(criterion(va_logits, y_va_t).item())
                tr_pred = tr_logits.argmax(dim=1).numpy()
                va_pred = va_logits.argmax(dim=1).numpy()
                tr_acc = float(accuracy_score(y_train, tr_pred))
                va_acc = float(accuracy_score(y_val, va_pred))
                va_f1 = float(f1_score(y_val, va_pred, average="macro"))
            history.append(
                {
                    "epoch": ep,
                    "train_loss": tr_loss,
                    "val_loss": va_loss,
                    "train_acc": tr_acc,
                    "val_acc": va_acc,
                    "val_macro_f1": va_f1,
                    "gen_gap": tr_acc - va_acc,
                }
            )

    train_time_sec = float(time.perf_counter() - t_start)

    if diverged:
        # Winsorized worst-case finite fallback (10-class random guess) so GP kernels remain stable
        metrics: Dict[str, object] = {
            "train_loss": 10.0,
            "val_loss": 10.0,
            "train_acc": 0.10,
            "val_acc": 0.10,
            "val_macro_f1": 0.10,
            "val_error": 0.90,
            "gen_gap": 0.50,
            "train_time_sec": train_time_sec,
            "diverged": True,
            "val_preds": np.zeros_like(y_val),
        }
        if record_history:
            metrics["history"] = history
        return model, metrics

    # Strictly evaluate BOTH train and val under model.eval() to avoid Dropout train-mode bias
    model.eval()
    with torch.inference_mode():
        tr_logits = model(X_tr_t)
        va_logits = model(X_va_t)
        tr_loss = float(criterion(tr_logits, y_tr_t).item())
        va_loss = float(criterion(va_logits, y_va_t).item())
        if not (math.isfinite(tr_loss) and math.isfinite(va_loss)):
            diverged = True
            tr_loss, va_loss = 10.0, 10.0
            tr_acc, va_acc, va_f1 = 0.10, 0.10, 0.10
            va_pred = np.zeros_like(y_val)
        else:
            tr_pred = tr_logits.argmax(dim=1).numpy()
            va_pred = va_logits.argmax(dim=1).numpy()
            tr_acc = float(accuracy_score(y_train, tr_pred))
            va_acc = float(accuracy_score(y_val, va_pred))
            va_f1 = float(f1_score(y_val, va_pred, average="macro"))

    metrics = {
        "train_loss": tr_loss,
        "val_loss": va_loss,
        "train_acc": tr_acc,
        "val_acc": va_acc,
        "val_macro_f1": va_f1,
        "val_error": 1.0 - va_f1,
        "gen_gap": 0.50 if diverged else (tr_acc - va_acc),
        "train_time_sec": train_time_sec,
        "diverged": diverged,
        "val_preds": va_pred,
    }
    if record_history:
        metrics["history"] = history
    return model, metrics
