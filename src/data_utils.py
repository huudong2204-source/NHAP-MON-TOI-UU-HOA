"""Leakage-free dataset loading, splitting, and fold standardization utilities.

Dataset: UCI Optical Recognition of Handwritten Digits (Alpaydin & Kaynak, 1998)
DOI: https://doi.org/10.24432/C50P49
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class FoldData:
    """Single standardized cross-validation fold (zero leakage)."""

    fold_idx: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray


@dataclass(frozen=True)
class DatasetBundle:
    """Complete dataset bundle with strictly separated dev folds and held-out test set."""

    X_dev: np.ndarray
    y_dev: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    folds: List[FoldData]
    X_dev_scaled: np.ndarray
    X_test_scaled: np.ndarray
    n_features: int
    n_classes: int
    metadata: Dict[str, object]


def load_digits_bundle(
    test_size: float = 0.20,
    n_splits: int = 5,
    split_seed: int = 42,
) -> DatasetBundle:
    """Load UCI Digits and build strictly leakage-free CV folds and held-out test split.

    Protocol:
    1. Stratified outer split (80% development, 20% strictly held-out test).
    2. Stratified K-Fold CV strictly inside development set.
    3. StandardScaler fit independently on each training fold and applied to validation fold.
    4. Separate StandardScaler fit on full development set and applied to held-out test set
       (for single final evaluation only).
    """
    raw = load_digits()
    X = raw.data.astype(np.float32)
    y = raw.target.astype(np.int64)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=split_seed,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    folds: List[FoldData] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_dev, y_dev)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev[tr_idx]).astype(np.float32)
        X_va = scaler.transform(X_dev[va_idx]).astype(np.float32)
        folds.append(
            FoldData(
                fold_idx=fold_idx,
                X_train=X_tr,
                y_train=y_dev[tr_idx].copy(),
                X_val=X_va,
                y_val=y_dev[va_idx].copy(),
            )
        )

    final_scaler = StandardScaler()
    X_dev_scaled = final_scaler.fit_transform(X_dev).astype(np.float32)
    X_test_scaled = final_scaler.transform(X_test).astype(np.float32)

    class_counts_total = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    class_counts_test = {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}

    metadata = {
        "name": "UCI Optical Recognition of Handwritten Digits",
        "source": "UCI Machine Learning Repository via sklearn.datasets.load_digits",
        "citation": "Alpaydin, E., & Kaynak, C. (1998). Optical Recognition of Handwritten Digits.",
        "doi": "10.24432/C50P49",
        "license": "CC BY 4.0",
        "n_samples_total": int(len(X)),
        "n_samples_dev": int(len(X_dev)),
        "n_samples_test": int(len(X_test)),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(np.unique(y))),
        "n_splits": int(n_splits),
        "split_seed": int(split_seed),
        "class_counts_total": class_counts_total,
        "class_counts_test": class_counts_test,
    }

    return DatasetBundle(
        X_dev=X_dev,
        y_dev=y_dev,
        X_test=X_test,
        y_test=y_test,
        folds=folds,
        X_dev_scaled=X_dev_scaled,
        X_test_scaled=X_test_scaled,
        n_features=int(X.shape[1]),
        n_classes=int(len(np.unique(y))),
        metadata=metadata,
    )
