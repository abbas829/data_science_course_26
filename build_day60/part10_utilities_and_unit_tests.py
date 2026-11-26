"""
part10_utilities_and_unit_tests.py
Chapter 18: Reusable Machine-Learning Utilities and Executable Unit Tests
"""

def get_cells():
    cells = []
    
    # Chapter 18 Markdown: Overview of Utilities
    cells.append(("markdown", r"""# Chapter 18: Reusable Machine-Learning Utilities

## 1. Concept and Definition
A hallmark of professional machine learning engineering is **code modularity and defensive design**. Rather than writing ad-hoc evaluation loops and manual validation checks across notebooks, engineers maintain tested, typed utility libraries.

In this chapter, we formalize six production-ready helper functions:
1. `evaluate_regression(y_true, y_pred)`: Strict regression metric computation.
2. `evaluate_classification(y_true, y_pred, y_prob)`: Strict classification metric computation.
3. `build_model_comparison_table(models, X, y, task)`: Automated benchmarking across estimator dictionaries.
4. `inspect_prediction_errors(X, y_true, y_pred, task, top_n)`: Automated residual and misclassification auditing.
5. `validate_feature_columns(df, required_columns)`: Schema integrity verification.
6. `save_ml_pipeline(pipeline, filepath)` & `load_ml_pipeline(filepath)`: Validated artifact persistence.

Following the definitions, we execute an end-to-end automated unit test suite with strict Python `assert` statements.
"""))

    # Chapter 18 Code: Function Definitions with Type Hints & Docstrings
    cells.append(("code", r'''# =========================================================================
# PRODUCTION REUSABLE MACHINE LEARNING UTILITIES MODULE
# =========================================================================

def evaluate_regression(
    y_true: Union[np.ndarray, pd.Series, List[float]],
    y_pred: Union[np.ndarray, pd.Series, List[float]]
) -> Dict[str, float]:
    """Compute comprehensive regression metrics with input validation.
    
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth continuous targets.
    y_pred : array-like of shape (n_samples,)
        Model predicted continuous values.
        
    Returns
    -------
    Dict[str, float]
        Dictionary with keys 'MAE', 'MSE', 'RMSE', 'R2'.
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    
    if len(yt) != len(yp):
        raise ValueError(f"Array length mismatch: y_true ({len(yt)}) != y_pred ({len(yp)})")
    if len(yt) == 0:
        raise ValueError("Cannot evaluate empty target arrays")
        
    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(yt, yp))
    
    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2}


def evaluate_classification(
    y_true: Union[np.ndarray, pd.Series, List[int]],
    y_pred: Union[np.ndarray, pd.Series, List[int]],
    y_prob: Optional[Union[np.ndarray, pd.Series, List[float]]] = None
) -> Dict[str, float]:
    """Compute comprehensive binary classification metrics with input validation.
    
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth binary class labels in {0, 1}.
    y_pred : array-like of shape (n_samples,)
        Predicted binary class labels in {0, 1}.
    y_prob : array-like of shape (n_samples,), optional
        Predicted positive class probabilities P(Y=1|X) in [0, 1].
        
    Returns
    -------
    Dict[str, float]
        Dictionary with keys 'Accuracy', 'Precision', 'Recall', 'F1',
        and optionally 'ROC-AUC' and 'PR-AUC'.
    """
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    
    if len(yt) != len(yp):
        raise ValueError(f"Array length mismatch: y_true ({len(yt)}) != y_pred ({len(yp)})")
    if len(yt) == 0:
        raise ValueError("Cannot evaluate empty target arrays")
    unique_vals = set(np.unique(yt))
    if not unique_vals.issubset({0, 1}):
        raise ValueError(f"Classification targets must be binary {0, 1}, got: {unique_vals}")
        
    metrics = {
        'Accuracy': float(accuracy_score(yt, yp)),
        'Precision': float(precision_score(yt, yp, zero_division=0)),
        'Recall': float(recall_score(yt, yp, zero_division=0)),
        'F1': float(f1_score(yt, yp, zero_division=0))
    }
    
    if y_prob is not None:
        ypr = np.asarray(y_prob, dtype=float).ravel()
        if len(yt) != len(ypr):
            raise ValueError(f"Probability length mismatch: {len(yt)} vs {len(ypr)}")
        if np.any((ypr < 0.0) | (ypr > 1.0)):
            raise ValueError("Probabilities must lie strictly within [0, 1]")
        metrics['ROC-AUC'] = float(roc_auc_score(yt, ypr))
        metrics['PR-AUC'] = float(average_precision_score(yt, ypr))
        
    return metrics


def build_model_comparison_table(
    models: Dict[str, Any],
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = 'regression'
) -> pd.DataFrame:
    """Benchmark multiple estimators on a held-out dataset and return a summary DataFrame.
    
    Parameters
    ----------
    models : Dict[str, Any]
        Dictionary mapping model names to fitted estimators or pipelines.
    X : pd.DataFrame
        Evaluation feature matrix.
    y : Union[pd.Series, np.ndarray]
        Evaluation ground truth target.
    task : str, default='regression'
        Either 'regression' or 'classification'.
        
    Returns
    -------
    pd.DataFrame
        Summary table comparing metrics across all provided models.
    """
    if task not in {'regression', 'classification'}:
        raise ValueError("task must be either 'regression' or 'classification'")
        
    records = []
    for name, model in models.items():
        preds = model.predict(X)
        if task == 'regression':
            scores = evaluate_regression(y, preds)
            row = {'Model': name, **scores}
        else:
            probs = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None
            scores = evaluate_classification(y, preds, probs)
            row = {'Model': name, **scores}
        records.append(row)
        
    df_res = pd.DataFrame(records)
    sort_col = 'RMSE' if task == 'regression' else 'ROC-AUC'
    if sort_col in df_res.columns:
        df_res = df_res.sort_values(by=sort_col, ascending=(task == 'regression')).reset_index(drop=True)
    return df_res


def inspect_prediction_errors(
    X: pd.DataFrame,
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    task: str = 'regression',
    top_n: int = 5
) -> pd.DataFrame:
    """Identify and extract the most severe prediction errors for diagnostic audit.
    
    Parameters
    ----------
    X : pd.DataFrame
        Input feature matrix.
    y_true : Union[pd.Series, np.ndarray]
        Ground truth labels or targets.
    y_pred : Union[pd.Series, np.ndarray]
        Model predictions.
    task : str, default='regression'
        Either 'regression' or 'classification'.
    top_n : int, default=5
        Number of extreme error records to return.
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing features, ground truth, prediction, and error metrics.
    """
    audit_df = X.copy().reset_index(drop=True)
    audit_df['y_true'] = np.asarray(y_true).ravel()
    audit_df['y_pred'] = np.asarray(y_pred).ravel()
    
    if task == 'regression':
        audit_df['residual'] = audit_df['y_true'] - audit_df['y_pred']
        audit_df['abs_error'] = np.abs(audit_df['residual'])
        return audit_df.sort_values(by='abs_error', ascending=False).head(top_n).reset_index(drop=True)
    elif task == 'classification':
        # Return False Positives and False Negatives
        audit_df['is_error'] = (audit_df['y_true'] != audit_df['y_pred']).astype(int)
        audit_df['error_type'] = np.where(
            (audit_df['y_true'] == 0) & (audit_df['y_pred'] == 1), 'FP',
            np.where((audit_df['y_true'] == 1) & (audit_df['y_pred'] == 0), 'FN', 'Correct')
        )
        return audit_df[audit_df['is_error'] == 1].head(top_n).reset_index(drop=True)
    else:
        raise ValueError("task must be 'regression' or 'classification'")


def validate_feature_columns(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate that an incoming DataFrame contains all expected feature columns.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to validate.
    required_columns : List[str]
        List of mandatory column names.
        
    Returns
    -------
    bool
        True if all required columns are present.
        
    Raises
    ------
    ValueError
        If one or more required columns are missing.
    """
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Schema validation failed: Missing mandatory columns: {missing_cols}")
    return True


def save_ml_pipeline(pipeline: Any, filepath: str) -> None:
    """Safely serialize a fitted pipeline or estimator to disk.
    
    Parameters
    ----------
    pipeline : Any
        Fitted Scikit-learn estimator or Pipeline.
    filepath : str
        Target destination path for .joblib artifact.
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, filepath)
    if not os.path.exists(filepath):
        raise IOError(f"Failed to verify saved artifact at {filepath}")


def load_ml_pipeline(filepath: str) -> Any:
    """Safely deserialize a fitted pipeline artifact from disk.
    
    Parameters
    ----------
    filepath : str
        Path to existing .joblib file.
        
    Returns
    -------
    Any
        Loaded pipeline or estimator.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model artifact not found at {filepath}")
    return joblib.load(filepath)

print("Reusable ML utilities compiled successfully.")
'''))

    # Chapter 18 Code: Automated Unit Test Suite
    cells.append(("markdown", r"""### 18.1 Comprehensive Automated Unit Test Suite
We now execute strict unit tests to verify mathematical correctness, schema validation, persistence invariance, and error handling.
"""))

    cells.append(("code", r'''# =========================================================================
# EXECUTABLE UNIT TEST SUITE FOR REUSABLE ML UTILITIES
# =========================================================================

def run_ml_utility_tests():
    print("Running automated unit test suite for ML utilities...")
    
    # ---------------------------------------------------------------------
    # Test 1: Regression Metric Precision & Output Dimensions
    # ---------------------------------------------------------------------
    y_true_reg = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred_reg = np.array([110.0, 190.0, 310.0, 390.0])  # All errors are exactly 10
    
    m_reg = evaluate_regression(y_true_reg, y_pred_reg)
    assert m_reg['MAE'] == 10.0, f"MAE failed: {m_reg['MAE']}"
    assert m_reg['MSE'] == 100.0, f"MSE failed: {m_reg['MSE']}"
    assert m_reg['RMSE'] == 10.0, f"RMSE failed: {m_reg['RMSE']}"
    assert 0.0 < m_reg['R2'] <= 1.0, f"R2 bounds failed: {m_reg['R2']}"
    print("  [PASS] Test 1: Regression Metric Precision & Ranges")

    # ---------------------------------------------------------------------
    # Test 2: Classification Metric Bounds & Imbalanced Accuracy
    # ---------------------------------------------------------------------
    y_true_clf = np.array([0, 0, 0, 0, 1, 1])
    y_pred_clf = np.array([0, 0, 0, 1, 1, 1])  # 1 FP, 0 FN
    y_prob_clf = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    
    m_clf = evaluate_classification(y_true_clf, y_pred_clf, y_prob_clf)
    assert m_clf['Accuracy'] == 5 / 6, f"Accuracy failed: {m_clf['Accuracy']}"
    assert m_clf['Precision'] == 2 / 3, f"Precision failed: {m_clf['Precision']}"
    assert m_clf['Recall'] == 1.0, f"Recall failed: {m_clf['Recall']}"
    assert 0.0 <= m_clf['ROC-AUC'] <= 1.0, f"ROC-AUC bounds failed: {m_clf['ROC-AUC']}"
    print("  [PASS] Test 2: Classification Metric Bounds & Precision/Recall Calculation")

    # ---------------------------------------------------------------------
    # Test 3: Schema Validation Function
    # ---------------------------------------------------------------------
    sample_df = pd.DataFrame({'feature_a': [1, 2], 'feature_b': [3, 4]})
    assert validate_feature_columns(sample_df, ['feature_a', 'feature_b']) is True
    try:
        validate_feature_columns(sample_df, ['feature_a', 'missing_column'])
        assert False, "Failed to raise ValueError on missing column"
    except ValueError:
        pass  # Expected behavior
    print("  [PASS] Test 3: Schema Validation Integrity")

    # ---------------------------------------------------------------------
    # Test 4: Serialization Invariance (Save and Reload)
    # ---------------------------------------------------------------------
    test_artifact_path = "test_persistence_pipeline.joblib"
    save_ml_pipeline(winning_reg_pipeline, test_artifact_path)
    loaded_pipe = load_ml_pipeline(test_artifact_path)
    
    preds_orig = winning_reg_pipeline.predict(X_house_val)
    preds_loaded = loaded_pipe.predict(X_house_val)
    np.testing.assert_allclose(preds_orig, preds_loaded, atol=1e-7, err_msg="Loaded model predictions drifted!")
    
    # Clean up test artifact
    if os.path.exists(test_artifact_path):
        os.remove(test_artifact_path)
    print("  [PASS] Test 4: Pipeline Serialization & Deserialization Invariance")

    # ---------------------------------------------------------------------
    # Test 5: Error Inspection Table Extraction
    # ---------------------------------------------------------------------
    df_err = inspect_prediction_errors(X_house_val, y_house_val, y_val_house_pred, task='regression', top_n=3)
    assert len(df_err) == 3, f"Expected 3 rows, got {len(df_err)}"
    assert 'residual' in df_err.columns
    assert 'abs_error' in df_err.columns
    assert df_err['abs_error'].iloc[0] >= df_err['abs_error'].iloc[1] >= df_err['abs_error'].iloc[2]
    print("  [PASS] Test 5: Error Inspection Extraction & Sorting")

    # ---------------------------------------------------------------------
    # Test 6: Model Comparison Table Builder
    # ---------------------------------------------------------------------
    test_models = {'Dummy': reg_dummy, 'Ridge': winning_reg_pipeline}
    df_comp = build_model_comparison_table(test_models, X_house_val, y_house_val, task='regression')
    assert len(df_comp) == 2
    assert 'RMSE' in df_comp.columns
    print("  [PASS] Test 6: Model Comparison Table Builder")

    print("\nALL UNIT TESTS PASSED SUCCESSFULLY! (6/6 Suites Verified)")

# Execute test suite
run_ml_utility_tests()
'''))

    return cells
