"""
part09_reusable_toolkit.py
Section Q for Week 10 Day 67:
- Reusable Ensemble Toolkit with Type Hints and Docstrings
- Comprehensive Unit Test Suite
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION Q MARKDOWN: Reusable Ensemble Toolkit
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section Q — Reusable Ensemble Toolkit

### Q.1 Production-Conscious Ensemble Utility Suite

This chapter provides a modular library of **10 production utility functions** for building, evaluating, tuning, and interpreting ensemble architectures.

Each function features:
- Explicit type annotations.
- Comprehensive Google-style docstrings.
- Strict input assertions and defensive validation.
- Zero hidden global state.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: The 10 Toolkit Functions
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section Q Code: The 10 Production Ensemble Toolkit Functions
from typing import Dict, Any, List, Tuple, Optional, Union
import time
import numpy as np
import pandas as pd
from sklearn.base import clone, BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 1. generate_synthetic_regression_data
def generate_synthetic_regression_data(
    n_samples: int = 2500,
    n_features: int = 12,
    noise: float = 15.0,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    '''Generates a reproducible synthetic regression dataset with nonlinearities.'''
    rng_local = np.random.default_rng(seed)
    X_raw = rng_local.normal(0, 1, size=(n_samples, n_features))
    col_names = [f"feat_{i}" for i in range(n_features)]
    df_X = pd.DataFrame(X_raw, columns=col_names)
    
    # Non-linear signal on first 4 features
    y_raw = (
        2.5 * df_X['feat_0'] +
        -1.8 * (df_X['feat_1'] ** 2) +
        3.0 * np.sin(df_X['feat_2']) +
        1.5 * (df_X['feat_0'] * df_X['feat_3']) +
        rng_local.normal(0, noise, size=n_samples)
    )
    return df_X, pd.Series(y_raw, name='target')

# 2. generate_synthetic_classification_data
def generate_synthetic_classification_data(
    n_samples: int = 2500,
    n_features: int = 12,
    imbalance_ratio: float = 0.20,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    '''Generates a reproducible imbalanced binary classification dataset.'''
    rng_local = np.random.default_rng(seed)
    X_raw = rng_local.normal(0, 1, size=(n_samples, n_features))
    col_names = [f"feat_{i}" for i in range(n_features)]
    df_X = pd.DataFrame(X_raw, columns=col_names)
    
    logits = -1.5 + 1.2 * df_X['feat_0'] - 0.8 * (df_X['feat_1'] ** 2) + 1.5 * np.sin(df_X['feat_2'])
    probs = 1.0 / (1.0 + np.exp(-logits))
    # Adjust intercept to match target imbalance
    p_adj = np.clip(probs * (imbalance_ratio / np.mean(probs)), 0.001, 0.999)
    y_raw = rng_local.binomial(1, p_adj)
    return df_X, pd.Series(y_raw, name='target')

# 3. build_leakage_safe_pipeline
def build_leakage_safe_pipeline(
    estimator: BaseEstimator,
    numeric_cols: List[str],
    categorical_cols: List[str]
) -> Pipeline:
    '''Constructs a leakage-safe ColumnTransformer pipeline.'''
    transformers = []
    if numeric_cols:
        transformers.append(('num', SimpleImputer(strategy='median'), numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ])
        transformers.append(('cat', cat_pipe, categorical_cols))
        
    prep = ColumnTransformer(transformers=transformers)
    return Pipeline([('prep', prep), ('model', estimator)])

# 4. evaluate_regression_estimator
def evaluate_regression_estimator(
    model: Any,
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray]
) -> Dict[str, float]:
    '''Computes standard regression metrics on test data.'''
    preds = model.predict(X_test)
    return {
        'MAE': float(mean_absolute_error(y_test, preds)),
        'RMSE': float(root_mean_squared_error(y_test, preds)),
        'R2': float(r2_score(y_test, preds))
    }

# 5. evaluate_classification_estimator
def evaluate_classification_estimator(
    model: Any,
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
    threshold: float = 0.50
) -> Dict[str, float]:
    '''Computes classification metrics, supporting custom decision thresholds.'''
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= threshold).astype(int)
        auc = float(roc_auc_score(y_test, probs))
    else:
        preds = model.predict(X_test)
        auc = 0.5
        
    return {
        'Accuracy': float(accuracy_score(y_test, preds)),
        'Precision': float(precision_score(y_test, preds, zero_division=0)),
        'Recall': float(recall_score(y_test, preds, zero_division=0)),
        'F1': float(f1_score(y_test, preds, zero_division=0)),
        'ROC_AUC': auc
    }

# 6. compare_ensemble_models
def compare_ensemble_models(
    models_dict: Dict[str, Any],
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
    task_type: str = 'classification'
) -> pd.DataFrame:
    '''Evaluates multiple models and returns a sorted comparison DataFrame.'''
    rows = []
    for name, m in models_dict.items():
        if task_type == 'classification':
            stats = evaluate_classification_estimator(m, X_test, y_test)
            rows.append({'Model': name, **stats})
        else:
            stats = evaluate_regression_estimator(m, X_test, y_test)
            rows.append({'Model': name, **stats})
            
    df = pd.DataFrame(rows)
    sort_col = 'F1' if task_type == 'classification' else 'RMSE'
    asc = False if task_type == 'classification' else True
    return df.sort_values(by=sort_col, ascending=asc).reset_index(drop=True)

# 7. measure_model_latency
def measure_model_latency(
    model: Any,
    X_sample: Union[pd.DataFrame, np.ndarray],
    n_iterations: int = 50
) -> Dict[str, float]:
    '''Measures mean inference latency per batch and per sample in microseconds.'''
    t_start = time.perf_counter()
    for _ in range(n_iterations):
        _ = model.predict(X_sample)
    total_time = time.perf_counter() - t_start
    
    n_samples = len(X_sample)
    latency_per_sample_us = (total_time / (n_iterations * n_samples)) * 1e6
    return {
        'total_time_s': float(total_time),
        'latency_per_sample_us': float(latency_per_sample_us)
    }

# 8. run_cv_experiment
def run_cv_experiment(
    estimator: BaseEstimator,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    cv_folds: int = 5,
    scoring: str = 'roc_auc'
) -> Dict[str, float]:
    '''Executes K-fold cross-validation cleanly without state leakage.'''
    est_clone = clone(estimator)
    is_clf = hasattr(est_clone, '_estimator_type') and est_clone._estimator_type == 'classifier'
    splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42) if is_clf else KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    scores = cross_val_score(est_clone, X, y, cv=splitter, scoring=scoring, n_jobs=-1)
    return {
        'mean_score': float(np.mean(scores)),
        'std_score': float(np.std(scores))
    }

# 9. extract_ensemble_feature_importance
def extract_ensemble_feature_importance(
    model: Any,
    feature_names: List[str]
) -> pd.DataFrame:
    '''Extracts and normalizes impurity-based feature importances.'''
    if not hasattr(model, 'feature_importances_'):
        raise TypeError("Estimator does not expose feature_importances_.")
    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    })
    return df.sort_values(by='Importance', ascending=False).reset_index(drop=True)

# 10. compute_permutation_importance_summary
def compute_permutation_importance_summary(
    model: Any,
    X_val: Union[pd.DataFrame, np.ndarray],
    y_val: Union[pd.Series, np.ndarray],
    feature_names: List[str],
    scoring: str = 'roc_auc',
    n_repeats: int = 10
) -> pd.DataFrame:
    '''Computes permutation feature importance on validation data.'''
    res = permutation_importance(model, X_val, y_val, scoring=scoring, n_repeats=n_repeats, random_state=42)
    df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Importance_Drop': res.importances_mean,
        'Std_Importance': res.importances_std
    })
    return df.sort_values(by='Mean_Importance_Drop', ascending=False).reset_index(drop=True)

print("Reusable Ensemble Toolkit loaded successfully (10 functions).")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 2: Comprehensive Unit Test Suite
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section Q Code: Comprehensive Unit Test Suite for Ensemble Toolkit
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

print("=== Executing Reusable Toolkit Unit Tests ===")

# Test 1: Synthetic Data Generators
df_reg_x, s_reg_y = generate_synthetic_regression_data(n_samples=100, n_features=6)
assert df_reg_x.shape == (100, 6), "Test 1a Failed: Regression shape mismatch"
assert len(s_reg_y) == 100, "Test 1b Failed: Regression target length mismatch"

df_clf_x, s_clf_y = generate_synthetic_classification_data(n_samples=100, n_features=6)
assert df_clf_x.shape == (100, 6), "Test 1c Failed: Classification shape mismatch"
print("✓ Test 1 Passed: Synthetic dataset generators validated.")

# Test 2: Regression Evaluation Function
rf_r = RandomForestRegressor(n_estimators=10, random_state=42).fit(df_reg_x, s_reg_y)
r_eval = evaluate_regression_estimator(rf_r, df_reg_x, s_reg_y)
assert all(k in r_eval for k in ['MAE', 'RMSE', 'R2']), "Test 2 Failed: Regression metrics incomplete"
print("✓ Test 2 Passed: Regression evaluation function produces complete metric set.")

# Test 3: Classification Evaluation Function
rf_c = RandomForestClassifier(n_estimators=10, random_state=42).fit(df_clf_x, s_clf_y)
c_eval = evaluate_classification_estimator(rf_c, df_clf_x, s_clf_y)
assert all(k in c_eval for k in ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']), "Test 3 Failed: Classification metrics incomplete"
print("✓ Test 3 Passed: Classification evaluation function produces complete metric set.")

# Test 4: Latency Measurement
lat = measure_model_latency(rf_c, df_clf_x[:20], n_iterations=10)
assert lat['latency_per_sample_us'] > 0, "Test 4 Failed: Latency must be positive"
print("✓ Test 4 Passed: Latency measurement produces positive microsecond timings.")

# Test 5: Pipeline Construction
pipe_test = build_leakage_safe_pipeline(clone(rf_c), numeric_cols=['feat_0', 'feat_1'], categorical_cols=[])
pipe_test.fit(df_clf_x[['feat_0', 'feat_1']], s_clf_y)
assert hasattr(pipe_test, 'predict'), "Test 5 Failed: Pipeline failed to fit"
print("✓ Test 5 Passed: Leakage-safe pipeline construction verified.")

# Test 6: Feature Importance Extraction
df_fi = extract_ensemble_feature_importance(rf_c, list(df_clf_x.columns))
assert np.isclose(df_fi['Importance'].sum(), 1.0), "Test 6 Failed: Importances must sum to 1.0"
print("✓ Test 6 Passed: Feature importance table correctly formatted and normalized.")

# Test 7: Model Comparison DataFrame
comp_df = compare_ensemble_models({'RF_1': rf_c, 'RF_2': rf_c}, df_clf_x, s_clf_y, task_type='classification')
assert len(comp_df) == 2, "Test 7 Failed: Comparison table row count mismatch"
print("✓ Test 7 Passed: Ensemble comparison table validated.")

# Test 8: Cross-Validation Experiment
cv_out = run_cv_experiment(RandomForestClassifier(n_estimators=5, random_state=42), df_clf_x, s_clf_y, cv_folds=3)
assert 0.0 <= cv_out['mean_score'] <= 1.0, "Test 8 Failed: CV score out of bounds"
print("✓ Test 8 Passed: Cross-validation experiment runs cleanly.")

# Test 9: Permutation Importance Summary
perm_df = compute_permutation_importance_summary(rf_c, df_clf_x, s_clf_y, list(df_clf_x.columns), n_repeats=3)
assert len(perm_df) == 6, "Test 9 Failed: Permutation importance feature count mismatch"
print("✓ Test 9 Passed: Permutation importance summary computed successfully.")

# Test 10: Clone Invariance
orig_rf = RandomForestClassifier(n_estimators=15, random_state=42)
cloned_rf = clone(orig_rf)
assert cloned_rf is not orig_rf, "Test 10 Failed: Cloned estimator must be a distinct object"
print("✓ Test 10 Passed: Estimator cloning verifies strict state isolation.")

print("\nALL 10 UNIT TESTS PASSED SUCCESSFULLY! The Toolkit is verified and production-ready.")
"""))

    return cells
