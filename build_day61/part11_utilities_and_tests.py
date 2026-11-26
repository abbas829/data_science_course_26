"""
part11_utilities_and_tests.py
Chapter 20 for Week 9 Day 61:
- Chapter 20: Reusable Production Utilities and Automated Unit Test Suite
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 20 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 20: Reusable Utilities and Unit Tests

### 20.1 Modular Production Utilities
To facilitate rapid experimentation and reliable production deployment, we package our validated regression algorithms into reusable, standalone Python functions equipped with complete type annotations, docstrings, and error handling:
1. `fit_simple_ols(x, y)`: Computes exact bivariate OLS slope and intercept.
2. `evaluate_regression_metrics(y_true, y_pred, p_features)`: Vectorized calculation of MAE, MSE, RMSE, $R^2$, and $R^2_{\\text{adj}}$.
3. `summarize_residual_diagnostics(y_true, y_pred)`: Computes residual moments, skewness, kurtosis, and bounds.
4. `compute_vif(df_features)`: Computes VIF for all covariates.
5. `compare_models(model_dict, X_train, y_train, cv)`: Automated multi-model benchmark across $K$-fold cross-validation.
6. `serve_pipeline_predictions(pipeline, raw_df)`: Validates schema and generates batch inferences.

Following the utility definitions, we execute an automated test suite utilizing Python's standard `unittest` framework to verify all numerical and behavioral contracts."""))

    # -------------------------------------------------------------------------
    # CHAPTER 20 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 20: Modular Reusable Utility Functions
def fit_simple_ols(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    \"\"\"
    Compute analytical slope and intercept for simple bivariate linear regression.
    
    Parameters
    ----------
    x : np.ndarray
        1D array of predictor values.
    y : np.ndarray
        1D array of target values.
        
    Returns
    -------
    Tuple[float, float]
        (intercept, slope)
    \"\"\"
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if len(x_arr) != len(y_arr):
        raise ValueError("x and y must have identical length.")
    if len(x_arr) < 2:
        raise ValueError("At least 2 samples required to compute OLS slope.")

    x_mean = np.mean(x_arr)
    y_mean = np.mean(y_arr)
    denom = np.sum((x_arr - x_mean) ** 2)
    if np.isclose(denom, 0.0):
        raise ValueError("Predictor variance is zero (constant column); slope undefined.")

    slope = float(np.sum((x_arr - x_mean) * (y_arr - y_mean)) / denom)
    intercept = float(y_mean - slope * x_mean)
    return intercept, slope


def evaluate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, p_features: int = 1) -> Dict[str, float]:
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


def summarize_residual_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    \"\"\"
    Compute comprehensive residual distribution characteristics and moments.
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


def compute_vif(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Calculate Variance Inflation Factor (VIF) for all numerical columns in a DataFrame.
    \"\"\"
    return calculate_vif_dataframe(df)


def compare_models(
    model_dict: Dict[str, Pipeline],
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    cv: int = 5
) -> pd.DataFrame:
    \"\"\"
    Cross-validate multiple pipelines and return a sorted performance benchmark.
    \"\"\"
    records = []
    kf = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    for name, pipe in model_dict.items():
        res = cross_validate(pipe, X, y, cv=kf, scoring=['neg_root_mean_squared_error', 'r2'])
        records.append({
            'Model': name,
            'Val RMSE ($)': float(-np.mean(res['test_neg_root_mean_squared_error'])),
            'Val RMSE Std ($)': float(np.std(res['test_neg_root_mean_squared_error'])),
            'Val R2': float(np.mean(res['test_r2']))
        })
    return pd.DataFrame(records).sort_values(by='Val RMSE ($)')


def serve_pipeline_predictions(pipeline: Pipeline, raw_records: pd.DataFrame) -> np.ndarray:
    \"\"\"
    Serve predictions on new raw records using a fitted scikit-learn Pipeline.
    \"\"\"
    if not hasattr(pipeline, 'predict'):
        raise TypeError("Object passed is not a valid scikit-learn estimator or pipeline.")
    return pipeline.predict(raw_records)

print("All 6 reusable regression utilities compiled successfully.")
"""))

    cells.append(("code", """# Chapter 20: Comprehensive Unit Test Suite
import unittest

class TestRegressionSystem(unittest.TestCase):
    \"\"\"Automated unit tests validating core mathematical and architectural behaviors.\"\"\"
    
    def setUp(self):
        self.rng = np.random.default_rng(42)
        # Perfect synthetic dataset
        self.X_toy = self.rng.normal(0, 1, size=(100, 3))
        self.true_beta = np.array([4.0, -2.5, 1.2])
        self.true_intercept = 15.0
        self.y_toy = self.true_intercept + self.X_toy @ self.true_beta

    def test_01_noiseless_recovery(self):
        \"\"\"Verify exact parameter recovery on noiseless linear data.\"\"\"
        reg = LinearRegressionScratch(fit_intercept=True).fit(self.X_toy, self.y_toy)
        self.assertTrue(np.isclose(reg.intercept_, self.true_intercept, atol=1e-8))
        self.assertTrue(np.allclose(reg.coef_, self.true_beta, atol=1e-8))

    def test_02_agreement_with_sklearn(self):
        \"\"\"Verify exact numerical equivalence between scratch solver and scikit-learn.\"\"\"
        reg_scratch = LinearRegressionScratch(fit_intercept=True).fit(self.X_toy, self.y_toy)
        reg_sk = LinearRegression(fit_intercept=True).fit(self.X_toy, self.y_toy)
        self.assertTrue(np.isclose(reg_scratch.intercept_, reg_sk.intercept_, atol=1e-8))
        self.assertTrue(np.allclose(reg_scratch.coef_, reg_sk.coef_, atol=1e-8))

    def test_03_prediction_shapes(self):
        \"\"\"Verify prediction array shapes on 2D matrices and 1D target arrays.\"\"\"
        reg = LinearRegressionScratch().fit(self.X_toy, self.y_toy)
        preds = reg.predict(self.X_toy)
        self.assertEqual(preds.shape, (100,))

    def test_04_invalid_input_exceptions(self):
        \"\"\"Verify robust exception raising for shape mismatches and un-fitted predict.\"\"\"
        reg = LinearRegressionScratch()
        with self.assertRaises(RuntimeError):
            reg.predict(self.X_toy)
        with self.assertRaises(ValueError):
            reg.fit(self.X_toy, self.y_toy[:50])  # Mismatched samples

    def test_05_pipeline_execution(self):
        \"\"\"Verify that a full ColumnTransformer + Pipeline trains and executes seamlessly.\"\"\"
        df_toy = pd.DataFrame(self.X_toy, columns=['f1', 'f2', 'f3'])
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('reg', LinearRegression())
        ])
        pipe.fit(df_toy, self.y_toy)
        preds = pipe.predict(df_toy)
        self.assertEqual(len(preds), 100)

    def test_06_model_serialization_round_trip(self):
        \"\"\"Verify that joblib serialization preserves exact prediction fidelity.\"\"\"
        df_toy = pd.DataFrame(self.X_toy, columns=['f1', 'f2', 'f3'])
        pipe = Pipeline([('scaler', StandardScaler()), ('reg', LinearRegression())])
        pipe.fit(df_toy, self.y_toy)
        
        orig_preds = pipe.predict(df_toy)
        test_artifact = "test_temp_pipe.joblib"
        try:
            joblib.dump(pipe, test_artifact)
            loaded = joblib.load(test_artifact)
            loaded_preds = loaded.predict(df_toy)
            self.assertTrue(np.allclose(orig_preds, loaded_preds))
        finally:
            if os.path.exists(test_artifact):
                os.remove(test_artifact)

# Execute test suite cleanly inside notebook kernel
suite = unittest.TestLoader().loadTestsFromTestCase(TestRegressionSystem)
runner = unittest.TextTestRunner(verbosity=2)
test_output = runner.run(suite)

print("\\n" + "=" * 80)
print(f"AUTOMATED UNIT TEST SUITE EXECUTION SUMMARY:")
print(f"Tests Run     : {test_output.testsRun}")
print(f"Failures      : {len(test_output.failures)}")
print(f"Errors        : {len(test_output.errors)}")
print(f"All Passed    : {test_output.wasSuccessful()}")
print("=" * 80)
assert test_output.wasSuccessful(), "Unit test suite encountered failures!"
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part11_utilities_and_tests.py generated {len(c)} cells successfully.")
