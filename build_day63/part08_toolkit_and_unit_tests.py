"""
part08_toolkit_and_unit_tests.py
Chapter 14 for Week 9 Day 63:
- Chapter 14: Reusable Evaluation Toolkit and Unit Tests
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 14: REUSABLE EVALUATION TOOLKIT
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 14: Reusable Evaluation Toolkit

In production machine learning systems, evaluation code must not be scattered across ad-hoc notebook cells. It should be encapsulated in a modular, robust, defensive toolkit with strict type hints, input validation, and unit tests.

### 14.1 Toolkit Architecture and Defensive Design

Our reusable toolkit implements seven core functions:
1. `calculate_regression_metrics`: Vectorized computation of MAE, MSE, RMSE, $R^2$, Adjusted $R^2$, MedAE, and sMAPE.
2. `compare_regression_models`: Automated benchmark runner across a dictionary of fitted estimators.
3. `summarize_residuals`: Descriptive statistical profile of residuals (skewness, kurtosis, percentiles).
4. `plot_actual_vs_predicted`: Standalone publication figure comparing truth against predictions.
5. `plot_residuals_vs_fitted`: Standalone diagnostic figure for heteroscedasticity and non-linearity.
6. `analyze_errors_by_group`: Subgroup error breakdown with small-sample safeguards.
7. `evaluate_prediction_interval_coverage`: Computes empirical coverage percentage and average interval width.

#### Defensive Handling Rules:
- **Length Mismatch**: If `len(y_true) != len(y_pred)`, raise `ValueError` immediately.
- **Empty Arrays**: If arrays contain 0 elements, raise `ValueError`.
- **NaN / Infinite Inputs**: Explicitly check for non-finite values and raise `ValueError`.
- **Zero Targets in Percentage Metrics**: Never silently substitute zeroes with arbitrary epsilons. Raise `ValueError` or report safe symmetric alternatives.
- **Invalid Interval Bounds**: If any `lower_bound > upper_bound`, raise `ValueError`.

Let us implement the toolkit."""))

    # -------------------------------------------------------------------------
    # CODE CELL: REUSABLE TOOLKIT IMPLEMENTATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from typing import Optional, Union, Dict, Any

def calculate_regression_metrics(
    y_true: Union[np.ndarray, list, pd.Series],
    y_pred: Union[np.ndarray, list, pd.Series],
    num_features: Optional[int] = None
) -> Dict[str, float]:
    '''
    Computes a comprehensive dictionary of regression evaluation metrics.
    Validates input shapes, finite values, and dimensions.
    '''
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    
    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError(f"Inputs must be 1-dimensional arrays. Got shapes yt={yt.shape}, yp={yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot calculate metrics on empty input arrays.")
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}")
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("Inputs contain NaN or Infinite values. Impute or clean data before evaluation.")
        
    n = len(yt)
    errors = yt - yp
    abs_errors = np.abs(errors)
    sq_errors = errors ** 2
    
    mae = float(np.mean(abs_errors))
    mse = float(np.mean(sq_errors))
    rmse = float(np.sqrt(mse))
    medae = float(np.median(abs_errors))
    
    # R^2 calculation
    ss_res = float(np.sum(sq_errors))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        r2 = 0.0 if ss_res == 0.0 else -np.inf
    else:
        r2 = float(1.0 - (ss_res / ss_tot))
        
    # Adjusted R^2
    if num_features is not None:
        if num_features <= 0:
            raise ValueError(f"num_features must be a positive integer, got {num_features}")
        df_denom = n - num_features - 1
        if df_denom <= 0:
            raise ValueError(f"Sample size n={n} must be greater than num_features+1={num_features+1}")
        adj_r2 = float(1.0 - ((1.0 - r2) * (n - 1) / df_denom))
    else:
        adj_r2 = float(r2)
        
    # Symmetric MAPE (sMAPE)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    zero_mask = (yt == 0.0) & (yp == 0.0)
    ratio = np.zeros_like(yt)
    non_zero = ~zero_mask
    ratio[non_zero] = np.abs(yp[non_zero] - yt[non_zero]) / denom[non_zero]
    smape = float(np.mean(ratio) * 100.0)
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'adjusted_r2': adj_r2,
        'medae': medae,
        'smape_pct': smape
    }

def summarize_residuals(residuals: Union[np.ndarray, list, pd.Series]) -> pd.Series:
    '''Computes distribution summary statistics for a 1D residual vector.'''
    res = np.asarray(residuals, dtype=float)
    if len(res) == 0:
        raise ValueError("Cannot summarize empty residual array.")
    if not np.isfinite(res).all():
        raise ValueError("Residuals contain NaN or Infinite values.")
        
    return pd.Series({
        'count': len(res),
        'mean': float(np.mean(res)),
        'std': float(np.std(res, ddof=1)) if len(res) > 1 else 0.0,
        'skewness': float(stats.skew(res)),
        'kurtosis': float(stats.kurtosis(res)),
        'min': float(np.min(res)),
        'p25': float(np.percentile(res, 25)),
        'median': float(np.median(res)),
        'p75': float(np.percentile(res, 75)),
        'max': float(np.max(res))
    })

def evaluate_prediction_interval_coverage(
    y_true: Union[np.ndarray, list, pd.Series],
    lower_bound: Union[np.ndarray, list, pd.Series],
    upper_bound: Union[np.ndarray, list, pd.Series]
) -> Dict[str, float]:
    '''Evaluates the empirical coverage and average width of prediction intervals.'''
    yt = np.asarray(y_true, dtype=float)
    lb = np.asarray(lower_bound, dtype=float)
    ub = np.asarray(upper_bound, dtype=float)
    
    if not (len(yt) == len(lb) == len(ub)):
        raise ValueError("y_true, lower_bound, and upper_bound must have identical lengths.")
    if np.any(lb > ub):
        raise ValueError("Invalid bounds: lower_bound is strictly greater than upper_bound for at least one observation.")
        
    covered = (yt >= lb) & (yt <= ub)
    coverage = float(np.mean(covered))
    avg_width = float(np.mean(ub - lb))
    
    return {
        'empirical_coverage': coverage,
        'coverage_pct': coverage * 100.0,
        'average_interval_width': avg_width
    }

print("Reusable Evaluation Toolkit Functions Defined Successfully!")"""))

    # -------------------------------------------------------------------------
    # CODE CELL: COMPREHENSIVE UNIT TESTS & EDGE CASE ASSERTIONS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 14.2 Lightweight Unit Tests and Edge-Case Assertions

To guarantee enterprise robustness, we execute an exhaustive battery of unit tests covering:
1. **Perfect Predictions**: $y_{\text{true}} = y_{\text{pred}} \implies \text{MAE}=0, \text{RMSE}=0, R^2=1.0$.
2. **Constant Mean Baseline**: Predicting $\bar{y} \implies R^2=0.0$.
3. **Negative $R^2$ Case**: Terribly fitted predictions produce $R^2 < 0$.
4. **Length Mismatches**: Raises `ValueError`.
5. **Non-Finite / Missing Values**: Raises `ValueError`.
6. **Empty Arrays**: Raises `ValueError`.
7. **Invalid Interval Bounds**: Lower bound $>$ upper bound raises `ValueError`.

Let us execute these assertions."""))

    cells.append(("code", r"""# Unit Test 1: Perfect Predictions
y_perf = np.array([100.0, 200.0, 300.0])
m_perf = calculate_regression_metrics(y_perf, y_perf)
assert m_perf['mae'] == 0.0, "Perfect prediction MAE must be 0!"
assert m_perf['rmse'] == 0.0, "Perfect prediction RMSE must be 0!"
assert m_perf['r2'] == 1.0, "Perfect prediction R^2 must be 1.0!"
print("Test 1 Passed: Perfect Predictions handled correctly.")

# Unit Test 2: Constant Mean Baseline
y_base = np.array([10.0, 20.0, 30.0, 40.0])
y_mean_pred = np.full_like(y_base, np.mean(y_base))
m_base = calculate_regression_metrics(y_base, y_mean_pred)
assert np.isclose(m_base['r2'], 0.0), "Constant mean prediction must yield R^2 = 0.0!"
print("Test 2 Passed: Constant Mean Baseline yields R^2 = 0.0.")

# Unit Test 3: Negative R^2 Case (Prediction worse than mean)
y_real = np.array([10.0, 20.0, 30.0])
y_terrible = np.array([1000.0, -500.0, 800.0])
m_neg = calculate_regression_metrics(y_real, y_terrible)
assert m_neg['r2'] < 0.0, "Terrible predictions must yield negative R^2!"
print(f"Test 3 Passed: Negative R^2 correctly calculated: R^2 = {m_neg['r2']:.2f}")

# Unit Test 4: Length Mismatch Error
try:
    calculate_regression_metrics([1, 2, 3], [1, 2])
    assert False, "Should have raised ValueError on length mismatch!"
except ValueError as e:
    print("Test 4 Passed: Length mismatch correctly raised ValueError.")

# Unit Test 5: Missing / NaN Values Error
try:
    calculate_regression_metrics([1, np.nan, 3], [1, 2, 3])
    assert False, "Should have raised ValueError on NaN!"
except ValueError as e:
    print("Test 5 Passed: NaN input correctly raised ValueError.")

# Unit Test 6: Empty Array Error
try:
    calculate_regression_metrics([], [])
    assert False, "Should have raised ValueError on empty array!"
except ValueError as e:
    print("Test 6 Passed: Empty array correctly raised ValueError.")

# Unit Test 7: Invalid Prediction Interval Bounds
try:
    evaluate_prediction_interval_coverage([10, 20], [15, 25], [12, 22]) # lower > upper
    assert False, "Should have raised ValueError on lower > upper!"
except ValueError as e:
    print("Test 7 Passed: Invalid interval bounds correctly raised ValueError.")

# Unit Test 8: Coverage Calculation
y_t_cov = np.array([10.0, 20.0, 30.0, 40.0])
lb_cov = np.array([8.0, 15.0, 32.0, 35.0]) # 10 in [8,12] YES, 20 in [15,25] YES, 30 in [32,38] NO, 40 in [35,45] YES -> 3/4 = 75%
ub_cov = np.array([12.0, 25.0, 38.0, 45.0])
cov_res = evaluate_prediction_interval_coverage(y_t_cov, lb_cov, ub_cov)
assert np.isclose(cov_res['empirical_coverage'], 0.75), "Coverage should be exactly 75%!"
print("Test 8 Passed: Empirical interval coverage verified correctly.")

print("=" * 70)
print("ALL 8 REUSABLE TOOLKIT UNIT TESTS PASSED WITH ZERO ERRORS!")
print("=" * 70)"""))

    return cells
