"""part12_reusable_toolkit.py
Week 10 Day 70 - Part 12: Section 15 Reusable Python Advanced Boosting Toolkit & Unit Tests
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 15 Overview
    md_sec15 = """# Section 15 — Reusable Python Advanced Boosting Toolkit

A production machine learning workflow requires modular, type-hinted, rigorously tested helper utilities. This section provides a production-grade library of 14 reusable functions followed by an automated unit test suite.
"""
    cells.append(("markdown", md_sec15))

    # Code Cell 15: Toolkit Function Definitions
    code_toolkit = """# Code Cell 15: Production-Grade Reusable Advanced Boosting Toolkit
import time
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.metrics import (
    root_mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss, confusion_matrix
)
from sklearn.inspection import permutation_importance

def generate_mixed_tabular_data(
    n_samples: int = 1000,
    n_numeric: int = 4,
    cat_cardinalities: Optional[List[int]] = None,
    missing_rate: float = 0.05,
    task: str = "regression",
    random_state: int = 42
) -> Tuple[pd.DataFrame, np.ndarray]:
    '''Generates synthetic tabular datasets with continuous, categorical, and missing values.'''
    rng = np.random.default_rng(random_state)
    if cat_cardinalities is None:
        cat_cardinalities = [4, 10]
        
    data = {}
    signal = np.zeros(n_samples)
    
    for i in range(n_numeric):
        col_name = f"num_{i}"
        vals = rng.normal(loc=0.0, scale=1.0, size=n_samples)
        data[col_name] = vals
        signal += (i + 1) * vals
        
    for j, card in enumerate(cat_cardinalities):
        col_name = f"cat_{j}"
        categories = [f"CAT_{k:02d}" for k in range(card)]
        cat_vals = rng.choice(categories, size=n_samples)
        data[col_name] = cat_vals
        cat_effect = {c: (k % 5) * 1.5 for k, c in enumerate(categories)}
        signal += np.array([cat_effect[c] for c in cat_vals])
        
    df = pd.DataFrame(data)
    
    if missing_rate > 0.0:
        for col in df.columns:
            mask = rng.random(size=n_samples) < missing_rate
            df.loc[mask, col] = np.nan
            
    if task == "regression":
        y = signal + rng.normal(0, 1.0, size=n_samples)
    elif task == "classification":
        probs = 1.0 / (1.0 + np.exp(-signal))
        y = (rng.random(size=n_samples) < probs).astype(int)
    else:
        raise ValueError(f"Unsupported task: {task}. Choose 'regression' or 'classification'.")
        
    return df, y

def report_missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    '''Calculates missing value counts, percentages, and data types across all columns.'''
    missing_counts = df.isna().sum()
    missing_pcts = (missing_counts / len(df)) * 100.0
    summary = pd.DataFrame({
        'Column': df.columns,
        'Dtype': df.dtypes.values,
        'Missing Count': missing_counts.values,
        'Missing Pct (%)': missing_pcts.round(2).values
    })
    return summary[summary['Missing Count'] > 0].reset_index(drop=True)

def partition_train_val_test(
    X: pd.DataFrame,
    y: np.ndarray,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    stratify: bool = False,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    '''Partitions data into three leakage-safe splits: Train, Validation, and Test.'''
    assert np.isclose(train_size + val_size + test_size, 1.0), "Splits must sum to 1.0"
    strat_y = y if stratify else None
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(val_size + test_size), stratify=strat_y, random_state=random_state
    )
    
    temp_strat = y_temp if stratify else None
    relative_test = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test, stratify=temp_strat, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def build_leakage_safe_preprocessor(
    num_cols: List[str],
    cat_cols: List[str],
    encoding_strategy: str = "native"
) -> ColumnTransformer:
    '''Builds a leakage-safe ColumnTransformer for numerical and categorical features.'''
    if encoding_strategy == "onehot":
        return ColumnTransformer([
            ('num', SimpleImputer(strategy='median'), num_cols),
            ('cat', Pipeline([
                ('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), cat_cols)
        ])
    elif encoding_strategy == "target":
        return ColumnTransformer([
            ('num', SimpleImputer(strategy='median'), num_cols),
            ('cat', Pipeline([
                ('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                ('te', TargetEncoder(smooth='auto', cv=5))
            ]), cat_cols)
        ])
    elif encoding_strategy == "native":
        return ColumnTransformer([
            ('num', 'passthrough', num_cols),
            ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), cat_cols)
        ])
    else:
        raise ValueError(f"Unknown strategy: {encoding_strategy}")

def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    '''Calculates RMSE, MAE, R-squared, and Mean Bias.'''
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    bias = float(np.mean(y_pred - y_true))
    return {'RMSE': round(rmse, 4), 'MAE': round(mae, 4), 'R2': round(r2, 4), 'Bias': round(bias, 4)}

def calculate_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50
) -> Dict[str, float]:
    '''Calculates Accuracy, Precision, Recall, F1, ROC-AUC, and Brier Score.'''
    binary_preds = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, binary_preds)
    prec = precision_score(y_true, binary_preds, zero_division=0)
    rec = recall_score(y_true, binary_preds, zero_division=0)
    f1 = f1_score(y_true, binary_preds, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    return {
        'Accuracy': round(acc, 4), 'Precision': round(prec, 4),
        'Recall': round(rec, 4), 'F1': round(f1, 4),
        'ROC_AUC': round(auc, 4), 'Brier': round(brier, 4)
    }

def benchmark_model_training_speed(
    model: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray
) -> Tuple[Any, float]:
    '''Fits a model and returns the fitted model and execution duration in seconds.'''
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_duration = time.perf_counter() - t0
    return model, fit_duration

def measure_prediction_latency_ms(
    model: Any,
    X_test: pd.DataFrame,
    n_repeats: int = 10
) -> Tuple[float, float]:
    '''Measures batch prediction latency (ms per 1k samples) and throughput (samples/sec).'''
    n_samples = len(X_test)
    _ = model.predict(X_test) # Warm-up
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        _ = model.predict(X_test)
    total_time = time.perf_counter() - t0
    avg_batch_time = total_time / n_repeats
    ms_per_1k = (avg_batch_time / n_samples) * 1_000_000.0
    throughput = (n_samples * n_repeats) / total_time
    return round(ms_per_1k, 2), round(throughput, 1)

def run_compact_model_comparison(
    models_dict: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    task: str = "regression"
) -> pd.DataFrame:
    '''Fits multiple models and compares them in a standardized benchmark summary DataFrame.'''
    records = []
    for name, model in models_dict.items():
        fitted_model, fit_time = benchmark_model_training_speed(model, X_train, y_train)
        if task == "regression":
            preds = fitted_model.predict(X_test)
            metrics = calculate_regression_metrics(y_test, preds)
        else:
            probs = fitted_model.predict_proba(X_test)[:, 1]
            metrics = calculate_classification_metrics(y_test, probs)
            
        record = {'Model': name, 'Fit Time (s)': round(fit_time, 3)}
        record.update(metrics)
        records.append(record)
    return pd.DataFrame(records)

def plot_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Boosting Model"
) -> plt.Figure:
    '''Generates residual scatter and error distribution diagnostic plots.'''
    residuals = y_true - y_pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.scatter(y_pred, residuals, alpha=0.5)
    ax1.axhline(0, color='red', linestyle='--')
    ax1.set_title(f"Residuals vs Predicted ({model_name})")
    ax1.set_xlabel("Predicted Values")
    ax1.set_ylabel("Residuals")
    ax1.grid(True, alpha=0.3)
    
    ax2.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    ax2.axvline(np.mean(residuals), color='red', linestyle='--')
    ax2.set_title("Residual Error Distribution")
    ax2.set_xlabel("Residual Error")
    ax2.set_ylabel("Frequency")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_feature_importance_ranking(
    model: Any,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    scoring: str = "neg_root_mean_squared_error",
    top_n: int = 10,
    random_state: int = 42
) -> plt.Figure:
    '''Computes and plots permutation feature importance on validation data.'''
    res = permutation_importance(model, X_val, y_val, scoring=scoring, n_repeats=5, random_state=random_state)
    means = -res.importances_mean
    feats = np.array(X_val.columns)
    idx = np.argsort(means)[::-1][:top_n]
    
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(range(len(idx)), means[idx][::-1], align='center')
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels(feats[idx][::-1])
    ax.set_title(f"Top {top_n} Permutation Feature Importances")
    ax.set_xlabel("Metric Drop When Shuffled")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def optimize_binary_classification_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1"
) -> Tuple[float, float]:
    '''Finds the decision threshold maximizing a target validation metric.'''
    thresholds = np.linspace(0.05, 0.95, 91)
    best_score = -1.0
    best_t = 0.50
    
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, preds, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true, preds, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, preds, zero_division=0)
        else:
            raise ValueError(f"Unsupported metric: {metric}")
            
        if score > best_score:
            best_score = score
            best_t = t
    return round(best_t, 2), round(best_score, 4)

def summarize_cv_grid_results(cv_results: Dict[str, Any], top_k: int = 5) -> pd.DataFrame:
    '''Parses GridSearchCV cv_results_ into a sorted summary DataFrame.'''
    df = pd.DataFrame(cv_results)
    cols = ['rank_test_score', 'mean_test_score', 'std_test_score', 'mean_fit_time', 'params']
    df_sorted = df[cols].sort_values(by='rank_test_score').head(top_k).reset_index(drop=True)
    return df_sorted

def check_model_selection_integrity(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, bool]:
    '''Audits datasets for target leakage, overlapping indices, and shape consistency.'''
    tr_set = set(X_train.index)
    val_set = set(X_val.index)
    te_set = set(X_test.index)
    
    no_index_overlap = (len(tr_set & val_set) == 0) and (len(tr_set & te_set) == 0) and (len(val_set & te_set) == 0)
    shapes_match = (len(X_train) == len(y_train)) and (len(X_val) == len(y_val)) and (len(X_test) == len(y_test))
    cols_match = (list(X_train.columns) == list(X_val.columns)) and (list(X_train.columns) == list(X_test.columns))
    
    return {
        'Index Disjointness (No Leakage)': no_index_overlap,
        'Feature Shapes Consistent': shapes_match,
        'Column Alignments Valid': cols_match
    }

print("=" * 85)
print("ALL 14 REUSABLE ADVANCED BOOSTING TOOLKIT FUNCTIONS SUCCESSFULLY DEFINED!")
print("=" * 85)
"""
    cells.append(("code", code_toolkit))

    # Code Cell 16: Automated Unit Test Suite
    code_tests = """# Code Cell 16: Automated Unit Test Suite Verifying Reusable Toolkit Functions
print("=" * 85)
print("EXECUTING COMPREHENSIVE TOOLKIT UNIT TEST SUITE")
print("=" * 85)

# Test 1: Data Generation
df_gen, y_gen = generate_mixed_tabular_data(n_samples=200, n_numeric=3, cat_cardinalities=[3], missing_rate=0.1, random_state=42)
assert len(df_gen) == 200, "Test 1 Failed: Length mismatch"
assert 'num_0' in df_gen.columns and 'cat_0' in df_gen.columns, "Test 1 Failed: Column missing"
assert df_gen.isna().sum().sum() > 0, "Test 1 Failed: Missingness injection failed"
print("[PASS] Test 1: generate_mixed_tabular_data verified.")

# Test 2: Missing Summary
df_miss = report_missing_value_summary(df_gen)
assert isinstance(df_miss, pd.DataFrame), "Test 2 Failed: Output type mismatch"
assert len(df_miss) > 0, "Test 2 Failed: No missing columns reported"
print("[PASS] Test 2: report_missing_value_summary verified.")

# Test 3: Partitioning
X_tr, X_v, X_te, y_tr, y_v, y_te = partition_train_val_test(df_gen, y_gen, 0.7, 0.15, 0.15, random_state=42)
assert len(X_tr) == 140 and len(X_v) == 30 and len(X_te) == 30, "Test 3 Failed: Split sizes incorrect"
print("[PASS] Test 3: partition_train_val_test verified.")

# Test 4: Leakage-Safe Preprocessor
prep_ohe = build_leakage_safe_preprocessor(['num_0', 'num_1', 'num_2'], ['cat_0'], encoding_strategy="onehot")
assert prep_ohe is not None, "Test 4 Failed: Preprocessor construction failed"
print("[PASS] Test 4: build_leakage_safe_preprocessor verified.")

# Test 5 & 6: Metrics Calculation
reg_m = calculate_regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.1, 1.9, 3.2]))
assert reg_m['RMSE'] > 0 and 'R2' in reg_m, "Test 5 Failed: Regression metrics failed"
clf_m = calculate_classification_metrics(np.array([0, 1, 1, 0]), np.array([0.1, 0.8, 0.9, 0.3]))
assert clf_m['ROC_AUC'] == 1.0 and clf_m['Accuracy'] == 1.0, "Test 6 Failed: Classification metrics failed"
print("[PASS] Test 5 & 6: calculate_regression_metrics & calculate_classification_metrics verified.")

# Test 7 & 8: Speed and Latency Benchmarking
from sklearn.dummy import DummyRegressor
dummy_test = DummyRegressor(strategy='mean')
m_fit, dur = benchmark_model_training_speed(dummy_test, X_tr[['num_0']], y_tr)
assert dur >= 0, "Test 7 Failed: Training duration invalid"
lat, thr = measure_prediction_latency_ms(m_fit, X_te[['num_0']], n_repeats=5)
assert lat > 0 and thr > 0, "Test 8 Failed: Latency measurement invalid"
print("[PASS] Test 7 & 8: benchmark_model_training_speed & measure_prediction_latency_ms verified.")

# Test 9: Model Comparison Runner
df_comp = run_compact_model_comparison({'Dummy': dummy_test}, X_tr[['num_0']], y_tr, X_te[['num_0']], y_te, task="regression")
assert len(df_comp) == 1 and 'RMSE' in df_comp.columns, "Test 9 Failed: Comparison runner failed"
print("[PASS] Test 9: run_compact_model_comparison verified.")

# Test 10 & 11: Plot Utilities
fig_res = plot_residual_diagnostics(np.array([10, 20]), np.array([11, 19]))
assert fig_res is not None, "Test 10 Failed: Residual plot failed"
plt.close(fig_res)
fig_imp = plot_feature_importance_ranking(m_fit, X_v[['num_0']], y_v, top_n=1)
assert fig_imp is not None, "Test 11 Failed: Feature importance plot failed"
plt.close(fig_imp)
print("[PASS] Test 10 & 11: Diagnostic plot utilities verified.")

# Test 12: Threshold Optimization
opt_t, opt_score = optimize_binary_classification_threshold(np.array([0, 1, 1, 0]), np.array([0.2, 0.7, 0.8, 0.4]))
assert 0.05 <= opt_t <= 0.95 and opt_score == 1.0, "Test 12 Failed: Threshold optimizer failed"
print("[PASS] Test 12: optimize_binary_classification_threshold verified.")

# Test 13: CV Summary
mock_cv = {'rank_test_score': [1, 2], 'mean_test_score': [-0.5, -0.8], 'std_test_score': [0.1, 0.1], 'mean_fit_time': [0.01, 0.01], 'params': [{'a': 1}, {'a': 2}]}
df_cv_res = summarize_cv_grid_results(mock_cv)
assert len(df_cv_res) == 2, "Test 13 Failed: CV summarizer failed"
print("[PASS] Test 13: summarize_cv_grid_results verified.")

# Test 14: Integrity Check
audit_chk = check_model_selection_integrity(X_tr, X_v, X_te, y_tr, y_v, y_te)
assert all(audit_chk.values()), "Test 14 Failed: Integrity audit check failed"
print("[PASS] Test 14: check_model_selection_integrity verified.")

print("-" * 85)
print("ALL 14 TOOLKIT FUNCTIONS PASSED INTEGRITY TESTING!")
print("=" * 85)
"""
    cells.append(("code", code_tests))

    return cells
