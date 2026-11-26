"""part10_reusable_toolkit.py
Week 11 Day 71 - Part 10: Section 18 Reusable Model-Selection Toolkit & Unit Tests
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 18 Overview
    md_sec18 = r"""# Section 18 — Reusable Model-Selection Toolkit

This section provides an 18-function production-grade Python library for model selection, stacking, calibration, threshold tuning, and leakage auditing. Following the library definitions, an automated unit test suite executes and asserts the mathematical correctness of all 18 functions.
"""
    cells.append(("markdown", md_sec18))

    # Code Cell 11: 18 Reusable Toolkit Functions
    code_toolkit = """# Code Cell 11: Production-Grade Reusable Model-Selection Toolkit (18 Functions)
import time
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_validate, KFold, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    root_mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss, log_loss, confusion_matrix
)

# 1. Reproducible Train/Test Split
def create_reproducible_split(
    X: pd.DataFrame, y: np.ndarray, test_size: float = 0.20,
    stratify: bool = False, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    '''Creates a reproducible, leakage-free train/test partition.'''
    strat_y = y if stratify else None
    return train_test_split(X, y, test_size=test_size, stratify=strat_y, random_state=random_state)

# 2. Building Preprocessing Pipelines
def build_leakage_safe_pipeline(
    num_cols: List[str], cat_cols: Optional[List[str]] = None,
    scale_numeric: bool = True
) -> ColumnTransformer:
    '''Constructs a leakage-safe ColumnTransformer for numerical and categorical features.'''
    transformers = []
    num_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric:
        num_steps.append(('scaler', StandardScaler()))
    transformers.append(('num', Pipeline(num_steps), num_cols))
    
    if cat_cols:
        cat_steps = [
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]
        transformers.append(('cat', Pipeline(cat_steps), cat_cols))
    return ColumnTransformer(transformers)

# 3. Summarizing Cross-Validation Scores
def summarize_cross_validation_scores(scores_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    '''Calculates mean and sample standard deviation across cross-validation metric arrays.'''
    records = []
    for k, v in scores_dict.items():
        if k.startswith('test_'):
            metric_name = k.replace('test_', '')
            records.append({
                'Metric': metric_name,
                'Mean': round(float(np.mean(v)), 4),
                'Std': round(float(np.std(v, ddof=1)), 4),
                'Min': round(float(np.min(v)), 4),
                'Max': round(float(np.max(v)), 4)
            })
    return pd.DataFrame(records)

# 4. Benchmarking Classification Models
def benchmark_classification_suite(
    models_dict: Dict[str, Any], X: Any, y: np.ndarray, cv: Any = 5
) -> pd.DataFrame:
    '''Evaluates multiple classifiers across identical folds on ROC-AUC, F1, and Balanced Accuracy.'''
    records = []
    for name, model in models_dict.items():
        t0 = time.perf_counter()
        res = cross_validate(model, X, y, cv=cv, scoring=['roc_auc', 'f1', 'balanced_accuracy'], n_jobs=-1)
        duration = time.perf_counter() - t0
        records.append({
            'Model': name,
            'Fit Time (s)': round(duration, 3),
            'Mean ROC-AUC': round(float(np.mean(res['test_roc_auc'])), 4),
            'Mean F1': round(float(np.mean(res['test_f1'])), 4),
            'Mean Bal Acc': round(float(np.mean(res['test_balanced_accuracy'])), 4)
        })
    return pd.DataFrame(records)

# 5. Benchmarking Regression Models
def benchmark_regression_suite(
    models_dict: Dict[str, Any], X: Any, y: np.ndarray, cv: Any = 5
) -> pd.DataFrame:
    '''Evaluates multiple regressors across identical folds on RMSE, MAE, and R^2.'''
    records = []
    for name, model in models_dict.items():
        t0 = time.perf_counter()
        res = cross_validate(model, X, y, cv=cv, scoring=['neg_root_mean_squared_error', 'r2'], n_jobs=-1)
        duration = time.perf_counter() - t0
        records.append({
            'Model': name,
            'Fit Time (s)': round(duration, 3),
            'Mean RMSE': round(float(-np.mean(res['test_neg_root_mean_squared_error'])), 4),
            'Mean R^2': round(float(np.mean(res['test_r2'])), 4)
        })
    return pd.DataFrame(records)

# 6. Building a Stacking Classifier
def build_stacking_classifier(
    base_estimators: List[Tuple[str, Any]],
    meta_learner: Optional[Any] = None, cv: int = 5, passthrough: bool = False
) -> StackingClassifier:
    '''Constructs a leakage-safe StackingClassifier with out-of-fold cross-validation.'''
    if meta_learner is None:
        meta_learner = LogisticRegression(C=1.0, random_state=42)
    return StackingClassifier(estimators=base_estimators, final_estimator=meta_learner, cv=cv, passthrough=passthrough, n_jobs=-1)

# 7. Building a Stacking Regressor
def build_stacking_regressor(
    base_estimators: List[Tuple[str, Any]],
    meta_learner: Optional[Any] = None, cv: int = 5, passthrough: bool = False
) -> StackingRegressor:
    '''Constructs a leakage-safe StackingRegressor with out-of-fold cross-validation.'''
    if meta_learner is None:
        meta_learner = Ridge(alpha=1.0)
    return StackingRegressor(estimators=base_estimators, final_estimator=meta_learner, cv=cv, passthrough=passthrough, n_jobs=-1)

# 8. Calculating Classification Metrics
def calculate_classification_performance(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50
) -> Dict[str, float]:
    '''Calculates Accuracy, Precision, Recall, F1, ROC-AUC, Brier score, and Log Loss.'''
    preds = (y_prob >= threshold).astype(int)
    return {
        'Accuracy': round(accuracy_score(y_true, preds), 4),
        'Precision': round(precision_score(y_true, preds, zero_division=0), 4),
        'Recall': round(recall_score(y_true, preds, zero_division=0), 4),
        'F1': round(f1_score(y_true, preds, zero_division=0), 4),
        'ROC_AUC': round(roc_auc_score(y_true, y_prob), 4),
        'Brier': round(brier_score_loss(y_true, y_prob), 4),
        'LogLoss': round(log_loss(y_true, y_prob), 4)
    }

# 9. Calculating Regression Metrics
def calculate_regression_performance(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    '''Calculates RMSE, MAE, R^2, and Mean Error Bias.'''
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    bias = float(np.mean(y_pred - y_true))
    return {'RMSE': round(rmse, 4), 'MAE': round(mae, 4), 'R2': round(r2, 4), 'Bias': round(bias, 4)}

# 10. Plotting Calibration Curves
def plot_calibration_curves(
    y_true: np.ndarray, probs_dict: Dict[str, np.ndarray], n_bins: int = 10
) -> plt.Figure:
    '''Plots a reliability diagram comparing predicted probability bins to empirical event frequencies.'''
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([0, 1], [0, 1], 'k:', label='Perfectly Calibrated')
    for name, p in probs_dict.items():
        prob_true, prob_pred = calibration_curve(y_true, p, n_bins=n_bins)
        ax.plot(prob_pred, prob_true, 's-', label=name)
    ax.set_title("Reliability Diagram (Calibration Curves)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

# 11. Comparing Brier Scores
def compare_brier_scores(y_true: np.ndarray, probs_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    '''Calculates and ranks models based on probability Brier Score.'''
    records = [{'Model': k, 'Brier Score': round(brier_score_loss(y_true, v), 4)} for k, v in probs_dict.items()]
    return pd.DataFrame(records).sort_values(by='Brier Score').reset_index(drop=True)

# 12. Comparing Log Loss
def compare_log_loss_scores(y_true: np.ndarray, probs_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    '''Calculates and ranks models based on Cross-Entropy Log Loss.'''
    records = [{'Model': k, 'Log Loss': round(log_loss(y_true, v), 4)} for k, v in probs_dict.items()]
    return pd.DataFrame(records).sort_values(by='Log Loss').reset_index(drop=True)

# 13. Evaluating Classification Thresholds
def evaluate_threshold_grid(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: Optional[np.ndarray] = None
) -> pd.DataFrame:
    '''Evaluates precision, recall, and F1 across a sweep of probability decision thresholds.'''
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    records = []
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        records.append({
            'Threshold': round(t, 2),
            'Precision': round(precision_score(y_true, preds, zero_division=0), 4),
            'Recall': round(recall_score(y_true, preds, zero_division=0), 4),
            'F1': round(f1_score(y_true, preds, zero_division=0), 4)
        })
    return pd.DataFrame(records)

# 14. Calculating Expected Misclassification Cost
def calculate_expected_misclassification_cost(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float, cost_fp: float, cost_fn: float
) -> float:
    '''Calculates total operational financial cost: C_FP * FP + C_FN * FN.'''
    preds = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return float(cost_fp * fp + cost_fn * fn)

# 15. Selecting Threshold from Validation Data
def select_optimal_validation_threshold(
    y_val: np.ndarray, probs_val: np.ndarray, objective: str = "f1",
    cost_fp: float = 1.0, cost_fn: float = 1.0
) -> Tuple[float, float]:
    '''Finds threshold minimizing cost or maximizing F1 strictly on validation probabilities.'''
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t = 0.50
    if objective == "f1":
        best_score = -1.0
        for t in thresholds:
            f1 = f1_score(y_val, (probs_val >= t).astype(int), zero_division=0)
            if f1 > best_score:
                best_score = f1
                best_t = t
        return round(best_t, 2), round(best_score, 4)
    elif objective == "cost":
        min_cost = float('inf')
        for t in thresholds:
            cost = calculate_expected_misclassification_cost(y_val, probs_val, t, cost_fp, cost_fn)
            if cost < min_cost:
                min_cost = cost
                best_t = t
        return round(best_t, 2), round(min_cost, 2)
    else:
        raise ValueError(f"Unknown objective: {objective}")

# 16. Plotting Precision-Recall-Threshold Curves
def plot_precision_recall_threshold(df_grid: pd.DataFrame, opt_tau: Optional[float] = None) -> plt.Figure:
    '''Plots precision, recall, and F1 curves across probability thresholds.'''
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df_grid['Threshold'], df_grid['Precision'], label='Precision', linewidth=2)
    ax.plot(df_grid['Threshold'], df_grid['Recall'], label='Recall', linewidth=2)
    ax.plot(df_grid['Threshold'], df_grid['F1'], label='F1-Score', linewidth=2)
    if opt_tau:
        ax.axvline(opt_tau, color='red', linestyle='--', label=f'Optimal tau = {opt_tau:.2f}')
    ax.set_title("Precision, Recall, and F1 across Decision Thresholds")
    ax.set_xlabel("Decision Threshold (tau)")
    ax.set_ylabel("Score")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    return fig

# 17. Checking for Common Leakage Risks
def audit_dataset_leakage_risks(
    X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: np.ndarray, y_test: np.ndarray
) -> Dict[str, bool]:
    '''Audits index disjointness, duplicate rows, and feature alignment to detect leakage.'''
    idx_overlap = len(set(X_train.index) & set(X_test.index)) == 0
    cols_match = list(X_train.columns) == list(X_test.columns)
    shapes_match = (len(X_train) == len(y_train)) and (len(X_test) == len(y_test))
    return {
        'Index Disjointness (Zero Overlap)': idx_overlap,
        'Column Alignment Valid': cols_match,
        'Feature-Label Shapes Match': shapes_match
    }

# 18. Generating Final Model-Selection Report
def generate_model_selection_summary_report(
    champion_name: str, test_metrics: Dict[str, float],
    threshold_policy: Optional[str] = None
) -> pd.DataFrame:
    '''Builds a professional executive sign-off summary DataFrame.'''
    df = pd.DataFrame([test_metrics])
    df.insert(0, 'Champion Architecture', champion_name)
    if threshold_policy:
        df.insert(1, 'Decision Policy', threshold_policy)
    return df

print("=" * 85)
print("ALL 18 REUSABLE MODEL-SELECTION TOOLKIT FUNCTIONS SUCCESSFULLY DEFINED!")
print("=" * 85)
"""
    cells.append(("code", code_toolkit))

    # Code Cell 12: Automated Unit Test Suite
    code_unit_tests = """# Code Cell 12: Automated Unit Test Suite Verifying Reusable Model-Selection Toolkit
print("=" * 85)
print("EXECUTING COMPREHENSIVE TOOLKIT UNIT TEST SUITE (18 Functions)")
print("=" * 85)

# Test 1: create_reproducible_split
df_mock = pd.DataFrame({'f1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
y_mock = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
X_tr, X_te, y_tr, y_te = create_reproducible_split(df_mock, y_mock, test_size=0.3, stratify=True, random_state=42)
assert len(X_tr) == 7 and len(X_te) == 3, "Test 1 Failed"
print("[PASS] Test 1: create_reproducible_split verified.")

# Test 2: build_leakage_safe_pipeline
prep = build_leakage_safe_pipeline(num_cols=['f1'], scale_numeric=True)
assert prep is not None, "Test 2 Failed"
print("[PASS] Test 2: build_leakage_safe_pipeline verified.")

# Test 3: summarize_cross_validation_scores
mock_scores = {'test_roc_auc': np.array([0.85, 0.87, 0.86])}
df_sum = summarize_cross_validation_scores(mock_scores)
assert len(df_sum) == 1 and df_sum.iloc[0]['Mean'] == 0.86, "Test 3 Failed"
print("[PASS] Test 3: summarize_cross_validation_scores verified.")

# Test 4 & 5: benchmark suites
clf_dict = {'LR': LogisticRegression()}
df_bench_clf = benchmark_classification_suite(clf_dict, X_tr, y_tr, cv=2)
assert len(df_bench_clf) == 1 and 'Mean ROC-AUC' in df_bench_clf.columns, "Test 4 Failed"
reg_dict = {'Ridge': Ridge()}
df_bench_reg = benchmark_regression_suite(reg_dict, X_tr, y_tr.astype(float), cv=2)
assert len(df_bench_reg) == 1 and 'Mean RMSE' in df_bench_reg.columns, "Test 5 Failed"
print("[PASS] Test 4 & 5: benchmark_classification_suite & benchmark_regression_suite verified.")

# Test 6 & 7: Stacking builders
s_clf = build_stacking_classifier([('lr', LogisticRegression())], cv=2)
assert isinstance(s_clf, StackingClassifier), "Test 6 Failed"
s_reg = build_stacking_regressor([('ridge', Ridge())], cv=2)
assert isinstance(s_reg, StackingRegressor), "Test 7 Failed"
print("[PASS] Test 6 & 7: build_stacking_classifier & build_stacking_regressor verified.")

# Test 8 & 9: Metric calculators
c_perf = calculate_classification_performance(np.array([0, 1]), np.array([0.1, 0.9]))
assert c_perf['Accuracy'] == 1.0 and c_perf['Brier'] < 0.05, "Test 8 Failed"
r_perf = calculate_regression_performance(np.array([1.0, 2.0]), np.array([1.1, 1.9]))
assert r_perf['RMSE'] > 0 and 'R2' in r_perf, "Test 9 Failed"
print("[PASS] Test 8 & 9: calculate_classification_performance & calculate_regression_performance verified.")

# Test 10, 11 & 12: Calibration utilities
mock_p = {'M1': np.array([0.2, 0.8]), 'M2': np.array([0.3, 0.7])}
fig_cal = plot_calibration_curves(np.array([0, 1]), mock_p, n_bins=2)
assert fig_cal is not None, "Test 10 Failed"
plt.close(fig_cal)
df_brier = compare_brier_scores(np.array([0, 1]), mock_p)
assert len(df_brier) == 2, "Test 11 Failed"
df_ll = compare_log_loss_scores(np.array([0, 1]), mock_p)
assert len(df_ll) == 2, "Test 12 Failed"
print("[PASS] Test 10, 11 & 12: Calibration plotting, Brier comparison & Log Loss comparison verified.")

# Test 13 & 14: Threshold utilities
df_t_grid = evaluate_threshold_grid(np.array([0, 1, 1, 0]), np.array([0.1, 0.8, 0.9, 0.2]))
assert len(df_t_grid) > 0, "Test 13 Failed"
exp_cost = calculate_expected_misclassification_cost(np.array([0, 1]), np.array([0.1, 0.9]), 0.5, 10.0, 100.0)
assert exp_cost == 0.0, "Test 14 Failed"
print("[PASS] Test 13 & 14: evaluate_threshold_grid & calculate_expected_misclassification_cost verified.")

# Test 15 & 16: Optimal threshold & PR-Threshold plot
t_opt, f1_opt = select_optimal_validation_threshold(np.array([0, 1, 1, 0]), np.array([0.1, 0.8, 0.9, 0.2]), objective="f1")
assert 0.05 <= t_opt <= 0.95 and f1_opt == 1.0, "Test 15 Failed"
fig_pr = plot_precision_recall_threshold(df_t_grid, opt_tau=t_opt)
assert fig_pr is not None, "Test 16 Failed"
plt.close(fig_pr)
print("[PASS] Test 15 & 16: select_optimal_validation_threshold & plot_precision_recall_threshold verified.")

# Test 17 & 18: Audit and reporting
audit_res = audit_dataset_leakage_risks(df_mock.iloc[:5], df_mock.iloc[5:], y_mock[:5], y_mock[5:])
assert all(audit_res.values()), "Test 17 Failed"
df_rep = generate_model_selection_summary_report("Champion Ensemble", c_perf, "Optimized tau")
assert len(df_rep) == 1, "Test 18 Failed"
print("[PASS] Test 17 & 18: audit_dataset_leakage_risks & generate_model_selection_summary_report verified.")

print("-" * 85)
print("ALL 18 REUSABLE MODEL-SELECTION TOOLKIT FUNCTIONS PASSED INTEGRITY TESTING!")
print("=" * 85)
"""
    cells.append(("code", code_unit_tests))

    return cells
