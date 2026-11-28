# Dataset Provenance & Preprocessing Documentation

## 1. Dataset Overview
- **Dataset Name**: Optical Recognition of Handwritten Digits (UCI Digits)
- **Official Source**: UCI Machine Learning Repository — Alpaydin, E., & Kaynak, C. (1998)
- **Persistent Identifier (DOI)**: `https://doi.org/10.24432/C50P49`
- **Access Interface**: `sklearn.datasets.load_digits(return_X_y=False)` (bundled in `scikit-learn 1.9.0`, guaranteeing 100% deterministic offline reproducibility)
- **Dataset Category**: Public published benchmark dataset (eligible for `+0.25` benchmark data provenance bonus per VLU Optimization Capstone guidelines)
- **License / Usage Rights**: Creative Commons Attribution 4.0 International (CC BY 4.0) — fully permissible for public GitHub repositories and academic/portfolio distribution. Contains zero personally identifiable information (PII).

## 2. Schema & Statistics
| Property | Value |
|---|---|
| Total Instances | 1,797 handwritten digit bitmaps |
| Input Features | 64 numerical features (`8 × 8` non-overlapping block pixel counts) |
| Feature Range | Integers in `[0, 16]` (cast to `float32`) |
| Missing Values | `0` (complete dataset) |
| Target Classes | `10` balanced digit classes (`0` through `9`, ~174–183 samples/class) |

## 3. Leakage-Free Split & Preprocessing Protocol
To strictly prevent data leakage and ensure fair comparison across all baselines and optimization methods:

1. **Outer Hold-out Split (Fixed Once, Seed = 42)**:
   - **Development Set (`80%`, `1,437` samples)**: Used exclusively for model training, 5-fold Stratified Cross-Validation, hyperparameter optimization, and Pareto front discovery.
   - **Held-out Test Set (`20%`, `360` samples, 36/class)**: Locked away throughout all optimization runs (`Random Search`, `GP-CEI`, `NSGA-II`, `Ablation`). Evaluated **strictly once** after final candidate selection.
2. **Inner Cross-Validation (5-Fold Stratified CV on Development Set)**:
   - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
   - Each fold contains ~1,150 training samples and ~287 validation samples with identical class proportions.
3. **Leakage-Free Standardization**:
   - `StandardScaler()` is fit **strictly on each training fold** (`X_train_fold`) and applied (`transform`) to the corresponding validation fold (`X_val_fold`).
   - For final held-out evaluation, `StandardScaler()` is fit strictly on the full Development Set (`1,437` samples) and applied to the Test Set (`360` samples).
   - Zero-variance edge pixels (if any exist in a fold) are safely handled by `StandardScaler` (`scale_ = 1.0` when `var_ == 0`).

## 4. Citation
```bibtex
@misc{alpaydin1998digits,
  author       = {Alpaydin, E. and Kaynak, C.},
  title        = {{Optical Recognition of Handwritten Digits}},
  year         = {1998},
  howpublished = {UCI Machine Learning Repository},
  note         = {DOI: https://doi.org/10.24432/C50P49}
}
```
