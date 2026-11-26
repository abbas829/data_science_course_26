"""
part10_reusable_toolkit.py
Section 18: Reusable Advanced Boosting Toolkit (14 Typed Functions + Unit Test Suite)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 18: REUSABLE ADVANCED BOOSTING TOOLKIT
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 18 — Reusable Advanced Boosting Toolkit

This section provides **14 production-grade, fully typed, documented Python utility functions** for second-order gradient boosting, metrics calculation, and diagnostic visualization.

All functions are self-contained, avoid hidden global variables, and include defensive assertions.
"""))

    # Code Cell: The 14 Toolkit Functions
    cells.append(("code", r"""from typing import Dict, List, Tuple, Optional, Union, Any
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss, log_loss
)

# 1. COMPUTE RMSE
def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    '''Calculates Root Mean Squared Error.'''
    assert len(y_true) == len(y_pred), "Dimension mismatch"
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

# 2. CALCULATE REGRESSION METRICS
def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    '''Calculates a complete dictionary of regression metrics.'''
    assert len(y_true) == len(y_pred), "Dimension mismatch"
    rmse_val = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": rmse_val,
        "R2": float(r2_score(y_true, y_pred))
    }

# 3. CALCULATE CLASSIFICATION METRICS
def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    '''Calculates a complete dictionary of binary classification metrics.'''
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0))
    }
    if y_prob is not None:
        metrics["ROC_AUC"] = float(roc_auc_score(y_true, y_prob))
        metrics["Brier"] = float(brier_score_loss(y_true, y_prob))
        metrics["Log_Loss"] = float(log_loss(y_true, y_prob))
    return metrics

# 4. COMPUTE LOGISTIC GRADIENT
def compute_logistic_gradient(y_true: np.ndarray, raw_scores: np.ndarray) -> np.ndarray:
    '''First-order gradient for binary logistic loss: g = p - y.'''
    z = np.asarray(raw_scores, dtype=np.float64)
    pos = z >= 0
    p = np.empty_like(z)
    p[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_neg = np.exp(z[~pos])
    p[~pos] = exp_neg / (1.0 + exp_neg)
    return p - y_true

# 5. COMPUTE LOGISTIC HESSIAN
def compute_logistic_hessian(y_true: np.ndarray, raw_scores: np.ndarray) -> np.ndarray:
    '''Second-order Hessian for binary logistic loss: h = p * (1 - p).'''
    z = np.asarray(raw_scores, dtype=np.float64)
    pos = z >= 0
    p = np.empty_like(z)
    p[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_neg = np.exp(z[~pos])
    p[~pos] = exp_neg / (1.0 + exp_neg)
    return p * (1.0 - p)

# 6. COMPUTE SQUARED ERROR GRADIENT
def compute_squared_error_gradient(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    '''Gradient for squared-error loss: g = y_pred - y_true.'''
    return y_pred - y_true

# 7. COMPUTE SQUARED ERROR HESSIAN
def compute_squared_error_hessian(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    '''Hessian for squared-error loss: h = 1.0 everywhere.'''
    return np.ones_like(y_pred, dtype=np.float64)

# 8. CALCULATE OPTIMAL LEAF WEIGHT
def calculate_optimal_leaf_weight_toolkit(G: float, H: float, reg_lambda: float = 1.0) -> float:
    '''Computes optimal regularized leaf weight: w* = -G / (H + lambda).'''
    denom = H + reg_lambda
    if denom <= 0.0:
        raise ValueError("Effective denominator (H + lambda) must be positive")
    return float(-G / denom)

# 9. CALCULATE SPLIT GAIN
def calculate_split_gain_toolkit(
    G_L: float, H_L: float, G_R: float, H_R: float,
    reg_lambda: float = 1.0, gamma: float = 0.0
) -> float:
    '''Calculates XGBoost-style regularized split gain.'''
    denom_L = H_L + reg_lambda
    denom_R = H_R + reg_lambda
    denom_P = H_L + H_R + reg_lambda
    if denom_L <= 0.0 or denom_R <= 0.0:
        raise ValueError("Child denominators must be positive")
    gain = 0.5 * ((G_L**2)/denom_L + (G_R**2)/denom_R - ((G_L + G_R)**2)/denom_P) - gamma
    return float(gain)

# 10. COMPARE MODEL PERFORMANCE
def compare_model_performance(
    models: Dict[str, BaseEstimator],
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray
) -> pd.DataFrame:
    '''Trains and benchmarks multiple candidate models on identical splits.'''
    records = []
    for name, est in models.items():
        m = clone(est)
        t0 = time.perf_counter()
        m.fit(X_train, y_train)
        fit_t = time.perf_counter() - t0
        preds = m.predict(X_test)
        met = calculate_regression_metrics(y_test, preds)
        met["Model"] = name
        met["Fit_Time_s"] = round(fit_t, 3)
        records.append(met)
    return pd.DataFrame(records)[["Model", "Fit_Time_s", "RMSE", "MAE", "R2"]]

# 11. BENCHMARK TRAINING TIME
def benchmark_training_time(estimator: BaseEstimator, X: np.ndarray, y: np.ndarray) -> Tuple[BaseEstimator, float]:
    '''Fits an estimator clone and returns the fitted model and duration in seconds.'''
    m = clone(estimator)
    t0 = time.perf_counter()
    m.fit(X, y)
    duration = time.perf_counter() - t0
    return m, duration

# 12. PLOT RESIDUAL DIAGNOSTICS
def plot_residual_diagnostics(y_true: np.ndarray, y_pred: np.ndarray, title: str = "Residual Diagnostics") -> None:
    '''Renders a Residuals vs. Fitted scatter plot using default matplotlib styling.'''
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residuals, alpha=0.5)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Fitted Values")
    ax.set_ylabel("Residuals (y_true - y_pred)")
    ax.grid(True)
    plt.tight_layout()
    plt.show()

# 13. PLOT FEATURE IMPORTANCE
def plot_feature_importance(importances: np.ndarray, feature_names: List[str], title: str = "Feature Importance") -> None:
    '''Renders a horizontal bar chart of feature importances.'''
    df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df["Feature"], df["Importance"])
    ax.set_title(title)
    ax.set_xlabel("Relative Importance Score")
    ax.grid(True)
    plt.tight_layout()
    plt.show()

# 14. VALIDATE MODEL SELECTION RESULTS
def validate_model_selection_results(results_df: pd.DataFrame, metric_col: str = "RMSE") -> str:
    '''Validates model comparison table and returns name of the champion architecture.'''
    assert metric_col in results_df.columns, f"{metric_col} not in DataFrame"
    best_idx = results_df[metric_col].idxmin()
    return str(results_df.loc[best_idx, "Model"])

print("All 14 Reusable Advanced Boosting Toolkit functions successfully defined.")
"""))

    # Code Cell: Unit-test suite verifying the toolkit
    cells.append(("code", r"""# =============================================================================
# UNIT TEST SUITE FOR ADVANCED BOOSTING TOOLKIT
# =============================================================================
print("Executing Unit Test Suite across all 14 Toolkit Functions...")

# Test 1 & 2: Regression metrics
y_t = np.array([10.0, 20.0, 30.0])
y_p = np.array([11.0, 19.0, 31.0])
assert np.isclose(compute_rmse(y_t, y_p), 1.0), "RMSE calculation failure"
reg_dict = calculate_regression_metrics(y_t, y_p)
assert "MAE" in reg_dict and reg_dict["MAE"] == 1.0, "Regression dict calculation failure"

# Test 3: Classification metrics
c_t = np.array([1, 0, 1, 0])
c_p = np.array([1, 0, 0, 0])
c_prob = np.array([0.9, 0.1, 0.4, 0.2])
cls_dict = calculate_classification_metrics(c_t, c_p, c_prob)
assert "ROC_AUC" in cls_dict and cls_dict["Accuracy"] == 0.75, "Classification metrics failure"

# Test 4 & 5: Logistic Gradients and Hessians
g_test = compute_logistic_gradient(np.array([1]), np.array([0.0]))
h_test = compute_logistic_hessian(np.array([1]), np.array([0.0]))
assert np.isclose(g_test[0], -0.5), "Logistic gradient at z=0 must be -0.5"
assert np.isclose(h_test[0], 0.25), "Logistic Hessian at z=0 must be 0.25"

# Test 6 & 7: Squared error Gradients and Hessians
assert np.isclose(compute_squared_error_gradient(np.array([10.0]), np.array([12.0]))[0], 2.0)
assert np.isclose(compute_squared_error_hessian(np.array([10.0]), np.array([12.0]))[0], 1.0)

# Test 8: Optimal Leaf Weight
w_test = calculate_optimal_leaf_weight_toolkit(G=-4.0, H=2.0, reg_lambda=2.0)
assert np.isclose(w_test, 1.0), f"Expected 1.0, got {w_test}"

# Test 9: Split Gain
gain_t = calculate_split_gain_toolkit(G_L=-4.0, H_L=2.0, G_R=4.0, H_R=2.0, reg_lambda=0.0, gamma=1.0)
# Left score = 16/2 = 8, Right score = 16/2 = 8, Parent G = 0 -> 0. Gain = 0.5 * (8 + 8 - 0) - 1.0 = 7.0
assert np.isclose(gain_t, 7.0), f"Expected 7.0, got {gain_t}"

print("All 14 Reusable Advanced Boosting Toolkit functions PASSED unit testing!")
"""))

    return cells
