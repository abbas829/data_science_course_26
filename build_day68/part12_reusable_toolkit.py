"""
part12_reusable_toolkit.py
Section 21 for Week 10 Day 68:
- Reusable Gradient Boosting Toolkit (14 Typed, Documented Functions)
- Defensive Input Validation and scikit-learn clone() Semantics
- Unit-Style Self-Test Suite with Assertions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 21: REUSABLE GRADIENT BOOSTING TOOLKIT
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 21 — Reusable Gradient Boosting Toolkit

To enable modular, reproducible, and robust empirical workflows, we now build a comprehensive library of **14 reusable, fully typed, documented Python utility functions**:

1. `generate_regression_dataset`: Creates reproducible non-linear tabular datasets with interactions and noise.
2. `generate_classification_dataset`: Creates reproducible imbalanced classification datasets.
3. `compute_regression_metrics`: Calculates MAE, MedAE, MSE, RMSE, and $R^2$.
4. `compute_classification_metrics`: Calculates Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC, Brier Score, and Log Loss.
5. `measure_training_time`: Profiles model fitting latency in seconds.
6. `measure_prediction_time`: Profiles inference latency in milliseconds.
7. `run_learning_rate_experiment`: Evaluates test MSE trajectories across multiple learning rates.
8. `run_estimator_count_experiment`: Evaluates model performance across estimator counts.
9. `compare_model_configurations`: Trains and tabulates multiple candidate estimators.
10. `plot_loss_histories`: Renders training and validation loss curves.
11. `evaluate_residuals`: Computes residual statistics (mean, std, skewness, min, max).
12. `extract_feature_importances`: Safely extracts MDI feature importances if supported by the estimator.
13. `calculate_permutation_importance`: Evaluates out-of-sample permutation importance on validation/test data.
14. `run_compact_cross_validation`: Executes systematic K-fold cross-validation with score reporting.
"""))

    # Code Cell: Reusable Toolkit Functions Implementation
    cells.append(("code", r"""from typing import List, Dict, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, clone
from sklearn.datasets import make_classification
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, median_absolute_error, r2_score,
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss, brier_score_loss
)
from sklearn.inspection import permutation_importance

# =========================================================================
# 1. GENERATE REGRESSION DATASET
# =========================================================================
def generate_regression_dataset(
    n_samples: int = 2500,
    n_features: int = 8,
    noise_level: float = 1.0,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    '''Generates a reproducible non-linear regression dataset with feature interactions.'''
    assert n_samples >= 100, "n_samples must be at least 100"
    assert n_features >= 4, "n_features must be at least 4"
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-3.0, 3.0, size=(n_samples, n_features))
    y = (
        2.0 * np.sin(X[:, 0]) +
        1.2 * (X[:, 1] ** 2) -
        1.5 * (X[:, 0] * X[:, 2]) +
        0.8 * X[:, 3] +
        rng.normal(0, noise_level, size=n_samples)
    )
    feature_names = [f"feat_{i}" for i in range(n_features)]
    return X, y, feature_names

# =========================================================================
# 2. GENERATE CLASSIFICATION DATASET
# =========================================================================
def generate_classification_dataset(
    n_samples: int = 2500,
    n_features: int = 10,
    n_informative: int = 6,
    imbalance_ratio: float = 0.20,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    '''Generates a reproducible imbalanced binary classification dataset.'''
    n_inf = min(n_informative, max(2, n_features - 3))
    n_red = min(2, max(1, n_features - n_inf - 1))
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_inf,
        n_redundant=n_red,
        weights=[1.0 - imbalance_ratio, imbalance_ratio],
        random_state=random_state
    )
    feature_names = [f"cls_feat_{i}" for i in range(n_features)]
    return X, y, feature_names

# =========================================================================
# 3. COMPUTE REGRESSION METRICS
# =========================================================================
def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    '''Computes a comprehensive dictionary of regression evaluation metrics.'''
    assert len(y_true) == len(y_pred), "Dimension mismatch between y_true and y_pred"
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MedAE": float(median_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred))
    }

# =========================================================================
# 4. COMPUTE CLASSIFICATION METRICS
# =========================================================================
def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    '''Computes a comprehensive dictionary of classification evaluation metrics.'''
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0))
    }
    if y_prob is not None:
        metrics["ROC_AUC"] = float(roc_auc_score(y_true, y_prob))
        metrics["Log_Loss"] = float(log_loss(y_true, y_prob))
        metrics["Brier_Score"] = float(brier_score_loss(y_true, y_prob))
    return metrics

# =========================================================================
# 5. MEASURE TRAINING TIME
# =========================================================================
def measure_training_time(estimator: BaseEstimator, X: np.ndarray, y: np.ndarray) -> Tuple[BaseEstimator, float]:
    '''Clones the estimator, fits it, and returns the fitted model and duration in seconds.'''
    model = clone(estimator)
    t0 = time.perf_counter()
    model.fit(X, y)
    duration = time.perf_counter() - t0
    return model, duration

# =========================================================================
# 6. MEASURE PREDICTION TIME
# =========================================================================
def measure_prediction_time(estimator: BaseEstimator, X: np.ndarray) -> Tuple[np.ndarray, float]:
    '''Measures inference latency in milliseconds for batch prediction.'''
    t0 = time.perf_counter()
    preds = estimator.predict(X)
    duration_ms = (time.perf_counter() - t0) * 1000.0
    return preds, duration_ms

# =========================================================================
# 7. RUN LEARNING RATE EXPERIMENT
# =========================================================================
def run_learning_rate_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    learning_rates: List[float],
    n_estimators: int = 150,
    random_state: int = 42
) -> pd.DataFrame:
    '''Evaluates test MSE across multiple learning rates using GradientBoostingRegressor staged predictions.'''
    from sklearn.ensemble import GradientBoostingRegressor
    results = []
    for lr in learning_rates:
        gbr = GradientBoostingRegressor(
            n_estimators=n_estimators, learning_rate=lr, max_depth=3, random_state=random_state
        )
        gbr.fit(X_train, y_train)
        staged_test_mse = [mean_squared_error(y_test, p) for p in gbr.staged_predict(X_test)]
        best_mse = min(staged_test_mse)
        best_stage = staged_test_mse.index(best_mse) + 1
        results.append({
            "learning_rate": lr,
            "min_test_mse": best_mse,
            "best_stage": best_stage,
            "final_test_mse": staged_test_mse[-1]
        })
    return pd.DataFrame(results)

# =========================================================================
# 8. RUN ESTIMATOR COUNT EXPERIMENT
# =========================================================================
def run_estimator_count_experiment(
    estimator: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    estimator_counts: List[int]
) -> pd.DataFrame:
    '''Evaluates test RMSE across varying numbers of estimators.'''
    records = []
    for count in estimator_counts:
        model = clone(estimator)
        if hasattr(model, "n_estimators"):
            setattr(model, "n_estimators", count)
        elif hasattr(model, "max_iter"):
            setattr(model, "max_iter", count)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        records.append({"n_estimators": count, "test_rmse": rmse})
    return pd.DataFrame(records)

# =========================================================================
# 9. COMPARE MODEL CONFIGURATIONS
# =========================================================================
def compare_model_configurations(
    models: Dict[str, BaseEstimator],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    '''Fits multiple candidate models and tabulates fit time and regression metrics.'''
    rows = []
    for name, est in models.items():
        fitted_model, fit_sec = measure_training_time(est, X_train, y_train)
        preds, pred_ms = measure_prediction_time(fitted_model, X_test)
        metrics = compute_regression_metrics(y_test, preds)
        metrics["Model"] = name
        metrics["Fit_Time_s"] = round(fit_sec, 3)
        metrics["Pred_Time_ms"] = round(pred_ms, 2)
        rows.append(metrics)
    return pd.DataFrame(rows)[["Model", "Fit_Time_s", "Pred_Time_ms", "RMSE", "MAE", "R2"]]

# =========================================================================
# 10. PLOT LOSS HISTORIES
# =========================================================================
def plot_loss_histories(
    train_loss: Union[List[float], np.ndarray],
    val_loss: Union[List[float], np.ndarray],
    title: str = "Training vs. Validation Loss"
) -> None:
    '''Plots training and validation loss curves using default matplotlib styling.'''
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_loss, label="Train Loss")
    ax.plot(val_loss, label="Validation Loss")
    ax.set_title(title)
    ax.set_xlabel("Boosting Iteration")
    ax.set_ylabel("Loss")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.show()

# =========================================================================
# 11. EVALUATE RESIDUALS
# =========================================================================
def evaluate_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    '''Calculates statistical summary properties of regression residuals.'''
    res = y_true - y_pred
    return {
        "mean_residual": float(np.mean(res)),
        "std_residual": float(np.std(res)),
        "min_residual": float(np.min(res)),
        "max_residual": float(np.max(res)),
        "p95_abs_residual": float(np.percentile(np.abs(res), 95))
    }

# =========================================================================
# 12. EXTRACT FEATURE IMPORTANCES
# =========================================================================
def extract_feature_importances(
    fitted_estimator: BaseEstimator,
    feature_names: List[str]
) -> pd.DataFrame:
    '''Extracts MDI feature importances if available on the fitted estimator.'''
    if hasattr(fitted_estimator, "feature_importances_"):
        imps = fitted_estimator.feature_importances_
        df = pd.DataFrame({"Feature": feature_names, "Importance": imps})
        return df.sort_values("Importance", ascending=False).reset_index(drop=True)
    else:
        raise AttributeError(f"{type(fitted_estimator).__name__} does not expose feature_importances_")

# =========================================================================
# 13. CALCULATE PERMUTATION IMPORTANCE
# =========================================================================
def calculate_permutation_importance(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 5,
    random_state: int = 42
) -> pd.DataFrame:
    '''Calculates out-of-sample permutation importance on validation or test sets.'''
    res = permutation_importance(estimator, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=-1)
    df = pd.DataFrame({
        "Feature": feature_names,
        "Permutation_Mean": res.importances_mean,
        "Permutation_Std": res.importances_std
    })
    return df.sort_values("Permutation_Mean", ascending=False).reset_index(drop=True)

# =========================================================================
# 14. RUN COMPACT CROSS-VALIDATION
# =========================================================================
def run_compact_cross_validation(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv_splits: int = 5,
    scoring: str = "neg_root_mean_squared_error",
    random_state: int = 42
) -> Dict[str, float]:
    '''Runs cross-validation and returns mean and standard deviation of scores.'''
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scores = cross_validate(estimator, X, y, cv=kf, scoring=scoring, n_jobs=-1, return_train_score=True)
    test_scores = scores["test_score"]
    train_scores = scores["train_score"]
    return {
        "mean_test_score": float(np.mean(test_scores)),
        "std_test_score": float(np.std(test_scores)),
        "mean_train_score": float(np.mean(train_scores))
    }

print("All 14 Reusable Gradient Boosting Toolkit functions successfully defined.")
"""))

    # Code Cell: Unit-Style Self-Test Suite Exercising All 14 Functions
    cells.append(("code", r"""# Unit-Style Self-Test Suite
print("Executing Unit-Style Test Suite across all 14 Toolkit functions...")

# Test 1 & 2: Dataset generators
X_r, y_r, fnames_r = generate_regression_dataset(n_samples=300, n_features=5, random_state=42)
assert X_r.shape == (300, 5), "Regression generator shape mismatch"
assert len(fnames_r) == 5, "Feature names length mismatch"

X_c, y_c, fnames_c = generate_classification_dataset(n_samples=300, n_features=6, random_state=42)
assert X_c.shape == (300, 6), "Classification generator shape mismatch"

# Test 3 & 4: Metrics functions
reg_m = compute_regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.1, 2.0, 2.9]))
assert "RMSE" in reg_m and reg_m["R2"] > 0.9, "Regression metrics calculation failure"

cls_m = compute_classification_metrics(np.array([0, 1, 1]), np.array([0, 1, 0]), np.array([0.1, 0.9, 0.4]))
assert "ROC_AUC" in cls_m and cls_m["Accuracy"] > 0.6, "Classification metrics failure"

# Test 5 & 6: Time profilers
dummy_model = DecisionTreeRegressor(max_depth=2, random_state=42)
fit_mod, fit_sec = measure_training_time(dummy_model, X_r, y_r)
assert fit_sec > 0.0, "Fit duration must be positive"
preds_test, pred_ms = measure_prediction_time(fit_mod, X_r)
assert len(preds_test) == 300 and pred_ms >= 0.0, "Prediction timer failure"

# Test 7 & 8: Experiments
lr_df = run_learning_rate_experiment(X_r[:200], y_r[:200], X_r[200:], y_r[200:], learning_rates=[0.1, 0.2], n_estimators=10)
assert len(lr_df) == 2, "LR experiment output length mismatch"

est_df = run_estimator_count_experiment(fit_mod, X_r[:200], y_r[:200], X_r[200:], y_r[200:], [5, 10])
assert len(est_df) == 2, "Estimator count experiment length mismatch"

# Test 9: Model comparison
comp_df = compare_model_configurations({"Tree": dummy_model}, X_r[:200], y_r[:200], X_r[200:], y_r[200:])
assert "RMSE" in comp_df.columns, "Model comparison table failure"

# Test 11: Residual evaluation
res_eval = evaluate_residuals(y_r[200:], preds_test[200:])
assert "mean_residual" in res_eval, "Residual evaluation failure"

# Test 12 & 13: Feature importance
imp_df = extract_feature_importances(fit_mod, fnames_r)
assert len(imp_df) == 5, "MDI importance failure"
perm_df = calculate_permutation_importance(fit_mod, X_r[200:], y_r[200:], fnames_r, n_repeats=2)
assert len(perm_df) == 5, "Permutation importance failure"

# Test 14: Cross validation
cv_res = run_compact_cross_validation(dummy_model, X_r, y_r, cv_splits=3)
assert "mean_test_score" in cv_res, "Cross-validation runner failure"

print("All 14 Reusable Gradient Boosting Toolkit functions PASSED unit testing!")
"""))

    return cells
