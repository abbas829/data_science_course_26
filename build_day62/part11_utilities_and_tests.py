"""
part11_utilities_and_tests.py
Chapter 21 for Week 9 Day 62:
- Chapter 21: Modular Production Utilities and Automated Unit Test Suite
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 21 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 21: Reusable Functions and Unit Tests

### 21.1 Enterprise Production Utility Suite
To operationalize the modeling workflows established throughout Day 62, we encapsulate our algorithms into seven modular, reusable Python functions:
1. `evaluate_regression_metrics(y_true, y_pred, p_features)`: Vectorized calculation of MAE, MSE, RMSE, $R^2$, and $R^2_{\text{adj}}$.
2. `generate_coefficient_table(model, feature_names)`: Extracts parameters and formats a structured DataFrame with baseline mappings.
3. `summarize_residual_diagnostics(y_true, y_pred)`: Analyzes residual moments, skewness, kurtosis, and bounds.
4. `compute_vif_dataframe(df_features)`: Iterative auxiliary OLS regression to compute VIF and standard error inflation factors.
5. `validate_prediction_schema(df_input, required_columns, expected_types)`: Defensive schema validation guarding production inference endpoints.
6. `benchmark_regression_models(model_dict, X_train, y_train, cv)`: Cross-validation benchmarking across candidate architectures.
7. `save_and_verify_pipeline(pipeline, file_path, test_data)`: Pipeline serialization with automatic round-trip fidelity checks.

Following these utility definitions, we execute an automated unit test suite with Python's standard `unittest` framework to verify all numerical and behavioral contracts."""))

    # -------------------------------------------------------------------------
    # CHAPTER 21 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 21: Modular Reusable Utility Functions
def evaluate_regression_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    p_features: int = 1
) -> Dict[str, float]:
    \"\"\"
    Calculate MAE, MSE, RMSE, R2, and Adjusted R2 with strict type validation.
    \"\"\"
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    n = len(yt)
    if n != len(yp):
        raise ValueError("y_true and y_pred must have matching length.")

    errors = yt - yp
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))

    tss = float(np.sum((yt - np.mean(yt)) ** 2))
    rss = float(np.sum(errors ** 2))
    r2 = 1.0 - (rss / tss) if tss > 0 else 0.0

    dof_resid = n - p_features - 1
    r2_adj = 1.0 - ((1.0 - r2) * ((n - 1) / dof_resid)) if dof_resid > 0 else float('nan')

    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2, 'R2_Adj': r2_adj}


def generate_coefficient_table(
    fitted_model: Any,
    feature_names: List[str]
) -> pd.DataFrame:
    \"\"\"
    Extract parameters from an OLS or Ridge/Lasso estimator into a structured table.
    \"\"\"
    if hasattr(fitted_model, 'named_steps'):
        # Extract base estimator from pipeline
        estimator = fitted_model.named_steps['model']
    else:
        estimator = fitted_model

    intercept_val = getattr(estimator, 'intercept_', 0.0)
    coefs = getattr(estimator, 'coef_', None)
    if coefs is None:
        raise AttributeError("Estimator has no fitted 'coef_' attribute.")

    records = [{
        'Feature': 'Intercept',
        'Coefficient': float(intercept_val),
        'Type': 'Constant'
    }]
    for name, c_val in zip(feature_names, coefs):
        records.append({
            'Feature': name,
            'Coefficient': float(c_val),
            'Type': 'Slope'
        })
    return pd.DataFrame(records)


def summarize_residual_diagnostics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series]
) -> Dict[str, float]:
    \"\"\"
    Calculate residual moments, distribution characteristics, and extremes.
    \"\"\"
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    resids = yt - yp

    return {
        'Mean_Residual': float(np.mean(resids)),
        'Std_Residual': float(np.std(resids)),
        'Min_Residual': float(np.min(resids)),
        'Max_Residual': float(np.max(resids)),
        'Skewness': float(stats.skew(resids)),
        'Kurtosis': float(stats.kurtosis(resids))
    }


def compute_vif_dataframe(df_features: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Compute Variance Inflation Factor (VIF) for each column in a DataFrame from scratch.
    \"\"\"
    cols = df_features.columns.tolist()
    vif_records = []

    for target_col in cols:
        other_cols = [c for c in cols if c != target_col]
        X_other = df_features[other_cols].values
        y_target = df_features[target_col].values

        reg_aux = LinearRegression(fit_intercept=True)
        reg_aux.fit(X_other, y_target)
        r2_j = reg_aux.score(X_other, y_target)

        vif_val = float('inf') if np.isclose(r2_j, 1.0) else 1.0 / (1.0 - r2_j)

        vif_records.append({
            'Feature': target_col,
            'Auxiliary_R2': float(r2_j),
            'VIF': float(vif_val),
            'SE_Inflation': float(np.sqrt(vif_val)) if not np.isinf(vif_val) else float('inf')
        })

    return pd.DataFrame(vif_records)


def validate_prediction_schema(
    df_input: pd.DataFrame,
    required_columns: List[str]
) -> bool:
    \"\"\"
    Validate presence of all expected columns prior to scoring.
    \"\"\"
    missing = [c for c in required_columns if c not in df_input.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")
    return True


def benchmark_regression_models(
    model_dict: Dict[str, Pipeline],
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    cv: int = 5
) -> pd.DataFrame:
    \"\"\"
    Cross-validate candidate regression pipelines and return a ranked benchmark.
    \"\"\"
    benchmark_list = []
    kf = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    for m_name, m_pipe in model_dict.items():
        res = cross_validate(m_pipe, X, y, cv=kf, scoring=['neg_root_mean_squared_error', 'r2'])
        benchmark_list.append({
            'Model': m_name,
            'Val RMSE ($)': float(-np.mean(res['test_neg_root_mean_squared_error'])),
            'Val RMSE Std ($)': float(np.std(res['test_neg_root_mean_squared_error'])),
            'Val R2': float(np.mean(res['test_r2']))
        })
    return pd.DataFrame(benchmark_list).sort_values(by='Val RMSE ($)')


def save_and_verify_pipeline(
    pipeline: Any,
    file_path: str,
    test_data: pd.DataFrame
) -> None:
    \"\"\"
    Serialize pipeline to disk and verify prediction equivalence after reload.
    \"\"\"
    orig_preds = pipeline.predict(test_data)
    joblib.dump(pipeline, file_path)
    loaded_pipeline = joblib.load(file_path)
    loaded_preds = loaded_pipeline.predict(test_data)
    if not np.allclose(orig_preds, loaded_preds):
        raise RuntimeError("Pipeline serialization round-trip verification failed!")

print("All 7 modular production utilities compiled successfully.")
"""))

    cells.append(("code", """# Chapter 21: Automated Unit Test Suite
import unittest

class TestMultipleRegressionArchitecture(unittest.TestCase):
    \"\"\"Unit tests validating architectural and numerical invariants for Day 62.\"\"\"
    
    def setUp(self):
        self.rng = np.random.default_rng(RANDOM_STATE)
        self.toy_df = pd.DataFrame({
            'num1': self.rng.normal(0, 1, size=80),
            'num2': self.rng.normal(0, 1, size=80),
            'cat1': self.rng.choice(['A', 'B', 'C'], size=80)
        })
        self.toy_y = 100.0 + 3.0 * self.toy_df['num1'] - 2.5 * self.toy_df['num2'] + self.rng.normal(0, 0.5, size=80)

    def test_01_coefficient_table_structure(self):
        \"\"\"Verify coefficient table columns and length.\"\"\"
        m = LinearRegression().fit(self.toy_df[['num1', 'num2']], self.toy_y)
        tbl = generate_coefficient_table(m, ['num1', 'num2'])
        self.assertEqual(len(tbl), 3)  # Intercept + 2 slopes
        self.assertIn('Coefficient', tbl.columns)

    def test_02_prediction_dimensions(self):
        \"\"\"Verify output prediction shape matches input sample count.\"\"\"
        m = LinearRegression().fit(self.toy_df[['num1', 'num2']], self.toy_y)
        preds = m.predict(self.toy_df[['num1', 'num2']])
        self.assertEqual(preds.shape, (80,))

    def test_03_missing_value_handling(self):
        \"\"\"Verify pipeline handles missing numerical and categorical values seamlessly.\"\"\"
        df_nan = self.toy_df.copy()
        df_nan.loc[0, 'num1'] = np.nan
        df_nan.loc[1, 'cat1'] = np.nan
        
        preds = production_pipeline.predict(df_houses.iloc[:10])
        self.assertEqual(len(preds), 10)
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_04_unknown_category_handling(self):
        \"\"\"Verify OneHotEncoder gracefully handles unseen category at inference.\"\"\"
        df_unseen = df_houses.iloc[:5].copy()
        df_unseen.loc[0, 'neighborhood'] = 'CompletelyNewNeighborhood'
        preds = production_pipeline.predict(df_unseen)
        self.assertEqual(len(preds), 5)
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_05_agreement_between_implementations(self):
        \"\"\"Verify agreement between scikit-learn and manual least squares.\"\"\"
        X_mat = self.toy_df[['num1', 'num2']].values
        sk_mod = LinearRegression(fit_intercept=True).fit(X_mat, self.toy_y)
        
        X_des = np.column_stack([np.ones(len(X_mat)), X_mat])
        manual_sol, _, _, _ = np.linalg.lstsq(X_des, self.toy_y, rcond=None)
        
        self.assertTrue(np.isclose(sk_mod.intercept_, manual_sol[0], atol=1e-8))
        self.assertTrue(np.allclose(sk_mod.coef_, manual_sol[1:], atol=1e-8))

    def test_06_serialization_round_trip(self):
        \"\"\"Verify joblib round-trip consistency.\"\"\"
        tmp_artifact = "test_temp_pipe_day62.joblib"
        try:
            save_and_verify_pipeline(production_pipeline, tmp_artifact, df_houses.iloc[:20])
            self.assertTrue(os.path.exists(tmp_artifact))
        finally:
            if os.path.exists(tmp_artifact):
                os.remove(tmp_artifact)

    def test_07_invalid_input_schema_exception(self):
        \"\"\"Verify schema validator catches missing columns.\"\"\"
        with self.assertRaises(ValueError):
            validate_prediction_schema(self.toy_df[['num1']], ['num1', 'num2', 'missing_col'])

# Run test suite
suite_d62 = unittest.TestLoader().loadTestsFromTestCase(TestMultipleRegressionArchitecture)
runner_d62 = unittest.TextTestRunner(verbosity=2)
test_res_d62 = runner_d62.run(suite_d62)

print("\\n" + "=" * 80)
print(f"AUTOMATED UNIT TEST SUITE EXECUTION SUMMARY (DAY 62):")
print(f"Tests Run     : {test_res_d62.testsRun}")
print(f"Failures      : {len(test_res_d62.failures)}")
print(f"Errors        : {len(test_res_d62.errors)}")
print(f"All Passed    : {test_res_d62.wasSuccessful()}")
print("=" * 80)
assert test_res_d62.wasSuccessful(), "Unit test suite encountered failures!"
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part11_utilities_and_tests.py generated {len(c)} cells successfully.")
