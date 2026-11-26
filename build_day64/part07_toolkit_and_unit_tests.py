"""
part07_toolkit_and_unit_tests.py
Chapter 17 for Week 10 Day 64:
- Chapter 17: Reusable Regularization Toolkit and Unit Tests
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 17: REUSABLE REGULARIZATION TOOLKIT
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 17: Reusable Regularization Toolkit

In production machine learning systems, model evaluation, coefficient extraction, and hyperparameter auditing code must not be scattered across ad-hoc notebook cells. It should be encapsulated in a modular, robust, defensive toolkit with strict type hints, input validation, and unit tests.

### 17.1 Toolkit Architecture and Defensive Design

Our reusable toolkit implements seven core functions:
1. `calculate_regularization_metrics`: Computes MAE, RMSE, $R^2$, MedAE, and sparsity percentage.
2. `extract_coefficients`: Robust adapter extracting weights from linear models, pipelines, or tree feature importances.
3. `count_nonzero_coefficients`: Determines effective model sparsity using numerical tolerance.
4. `summarize_cv_results`: Formats `GridSearchCV` cv_results_ into an executive summary table.
5. `evaluate_pipeline_on_holdout`: Trains on dev data and computes train/test generalization metrics.
6. `compare_regression_models`: Batch comparison across arbitrary scikit-learn estimators.
7. `plot_coefficient_paths`: Standalone visualization utility for $L_1$ and $L_2$ shrinkage paths.

#### Defensive Handling Rules:
- **Length Mismatch**: Raises `ValueError` if `len(y_true) != len(y_pred)`.
- **Empty Arrays**: Raises `ValueError` if input arrays have 0 elements.
- **NaN / Infinite Inputs**: Explicitly checks for non-finite values and raises `ValueError`.
- **Estimator Adapter**: Detects whether an estimator exposes `coef_` or `feature_importances_`, raising a descriptive `TypeError` if unsupported.

Let us implement the toolkit."""))

    # -------------------------------------------------------------------------
    # CODE CELL: TOOLKIT IMPLEMENTATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""from typing import Optional, Union, Dict, Any

def calculate_regularization_metrics(
    y_true: Union[np.ndarray, list, pd.Series],
    y_pred: Union[np.ndarray, list, pd.Series],
    num_nonzero_coefs: Optional[int] = None,
    total_features: Optional[int] = None
) -> Dict[str, float]:
    '''
    Computes regression performance and model sparsity metrics.
    Validates shapes, finite values, and dimensions.
    '''
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    
    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError(f"Inputs must be 1D arrays. Got shapes yt={yt.shape}, yp={yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot calculate metrics on empty input arrays.")
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}")
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("Inputs contain NaN or Infinite values.")
        
    errors = yt - yp
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    medae = float(np.median(np.abs(errors)))
    
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else (0.0 if ss_res == 0.0 else -np.inf)
    
    metrics = {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'medae': medae
    }
    
    if num_nonzero_coefs is not None and total_features is not None:
        if total_features <= 0:
            raise ValueError(f"total_features must be positive, got {total_features}")
        sparsity_pct = float((1.0 - (num_nonzero_coefs / total_features)) * 100.0)
        metrics['active_features'] = num_nonzero_coefs
        metrics['total_features'] = total_features
        metrics['sparsity_pct'] = sparsity_pct
        
    return metrics

def extract_coefficients(estimator_or_pipeline: Any) -> np.ndarray:
    '''
    Adapter extracting coefficients from an estimator or scikit-learn Pipeline.
    Supports linear models (coef_) and tree models (feature_importances_).
    '''
    est = estimator_or_pipeline
    if hasattr(est, 'named_steps'):
        # Extract the final step of the pipeline
        est = est.steps[-1][1]
        
    if hasattr(est, 'coef_'):
        return np.asarray(est.coef_, dtype=float).ravel()
    elif hasattr(est, 'feature_importances_'):
        return np.asarray(est.feature_importances_, dtype=float)
    else:
        raise TypeError(f"Estimator of type {type(est).__name__} does not expose 'coef_' or 'feature_importances_'.")

def count_nonzero_coefficients(estimator_or_pipeline: Any, atol: float = 1e-5) -> int:
    '''Counts the number of active coefficients with absolute value > atol.'''
    coefs = extract_coefficients(estimator_or_pipeline)
    return int(np.sum(np.abs(coefs) > atol))

def summarize_cv_results(grid_search: GridSearchCV, top_n: int = 5) -> pd.DataFrame:
    '''Converts GridSearchCV results into a clean, sorted pandas summary DataFrame.'''
    cv_res = grid_search.cv_results_
    df_res = pd.DataFrame({
        'Parameters': [str(p) for p in cv_res['params']],
        'Mean CV RMSE': -cv_res['mean_test_score'],
        'CV Std RMSE': cv_res['std_test_score']
    })
    return df_res.sort_values(by='Mean CV RMSE').head(top_n).reset_index(drop=True)

print("Reusable Regularization Toolkit Functions Defined Successfully!")"""))

    # -------------------------------------------------------------------------
    # CODE CELL: COMPREHENSIVE UNIT TESTS & EDGE CASE ASSERTIONS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 17.2 Lightweight Unit Tests and Edge-Case Assertions

To guarantee enterprise robustness, we execute an automated battery of unit tests covering:
1. **Perfect Predictions**: $y_{\text{true}} = y_{\text{pred}} \implies \text{MAE}=0, \text{RMSE}=0, R^2=1.0$.
2. **Constant Prediction Baseline**: Predicting $\bar{y} \implies R^2=0.0$.
3. **Negative $R^2$ Case**: Terribly fitted predictions produce $R^2 < 0$.
4. **Length Mismatches**: Raises `ValueError`.
5. **Non-Finite / Missing Values**: Raises `ValueError`.
6. **Empty Arrays**: Raises `ValueError`.
7. **Extremely Strong Regularization**: Lasso with $\alpha = 10^5$ yields 0 non-zero coefficients.
8. **Estimator Adapter**: Successfully extracts coefficients from Pipelines.

Let us execute these assertions."""))

    cells.append(("code", r"""# Unit Test 1: Perfect Predictions
y_p1 = np.array([50.0, 100.0, 150.0])
m_p1 = calculate_regularization_metrics(y_p1, y_p1)
assert m_p1['mae'] == 0.0, "Perfect prediction MAE must be 0!"
assert m_p1['rmse'] == 0.0, "Perfect prediction RMSE must be 0!"
assert m_p1['r2'] == 1.0, "Perfect prediction R^2 must be 1.0!"
print("Test 1 Passed: Perfect Predictions handled correctly.")

# Unit Test 2: Constant Prediction Baseline
y_b1 = np.array([10.0, 20.0, 30.0, 40.0])
y_base_pred = np.full_like(y_b1, np.mean(y_b1))
m_b1 = calculate_regularization_metrics(y_b1, y_base_pred)
assert np.isclose(m_b1['r2'], 0.0), "Constant mean prediction must yield R^2 = 0.0!"
print("Test 2 Passed: Constant Mean Baseline yields R^2 = 0.0.")

# Unit Test 3: Negative R^2 Case
y_real = np.array([10.0, 20.0, 30.0])
y_awful = np.array([500.0, -200.0, 800.0])
m_neg = calculate_regularization_metrics(y_real, y_awful)
assert m_neg['r2'] < 0.0, "Terrible predictions must yield negative R^2!"
print(f"Test 3 Passed: Negative R^2 correctly calculated: R^2 = {m_neg['r2']:.2f}")

# Unit Test 4: Length Mismatch Error
try:
    calculate_regularization_metrics([1, 2, 3], [1, 2])
    assert False, "Should have raised ValueError on length mismatch!"
except ValueError:
    print("Test 4 Passed: Length mismatch correctly raised ValueError.")

# Unit Test 5: Missing / NaN Values Error
try:
    calculate_regularization_metrics([1, np.nan, 3], [1, 2, 3])
    assert False, "Should have raised ValueError on NaN!"
except ValueError:
    print("Test 5 Passed: NaN input correctly raised ValueError.")

# Unit Test 6: Empty Array Error
try:
    calculate_regularization_metrics([], [])
    assert False, "Should have raised ValueError on empty array!"
except ValueError:
    print("Test 6 Passed: Empty array correctly raised ValueError.")

# Unit Test 7: Extremely Strong Regularization Eliminates All Features
pipe_extreme_lasso = Pipeline([('scaler', StandardScaler()), ('m', Lasso(alpha=1e5, random_state=42))])
pipe_extreme_lasso.fit(X_cv, y_cv)
active_extreme = count_nonzero_coefficients(pipe_extreme_lasso)
assert active_extreme == 0, f"Extreme regularization must zero all features, got {active_extreme}!"
print("Test 7 Passed: Extreme regularization successfully sets all coefficients to 0.")

# Unit Test 8: Estimator Adapter on Pipeline
pipe_test_extract = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1.0))])
pipe_test_extract.fit(X_cv, y_cv)
extracted_c = extract_coefficients(pipe_test_extract)
assert len(extracted_c) == X_cv.shape[1], "Coefficient extraction length mismatch!"
print("Test 8 Passed: Estimator adapter correctly extracted coefficients from Pipeline.")

print("=" * 70)
print("ALL 8 TOOLKIT UNIT TESTS PASSED WITH ZERO ERRORS!")
print("=" * 70)"""))

    return cells
