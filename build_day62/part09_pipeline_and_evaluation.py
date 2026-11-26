"""
part09_pipeline_and_evaluation.py
Chapters 17, 18, & 19 for Week 9 Day 62:
- Chapter 17: Leakage-Safe Pipelines with Missing Value Imputation and Categorical Encoders
- Chapter 18: Comprehensive Model Evaluation, Metrics, and Cross-Validation Protocols
- Chapter 19: Feature Stability, Bootstrap Resampling, and Sensitivity Analysis
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 17 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 17: Categorical Features, Missing Values, and a Complete Pipeline

### 17.1 The Imperative for Integrated Preprocessing Architectures
In practical production machine learning, data arrives with dirty real-world characteristics: missing values in numerical columns, missing entries in categorical strings, and novel categories appearing during inference.

A common failure mode is executing transformations globally before data splitting:
- Imputing missing values with the whole-dataset median leaks target distribution information into test records.
- Standardizing with global means and standard deviations creates **preprocessing data leakage**, yielding over-optimistic cross-validation scores that collapse in production.

#### The Composite Pipeline Architecture:
To guarantee leakage-safe execution, all transformations must be bundled into a composite Scikit-Learn `Pipeline` utilizing `ColumnTransformer`:
1. **Numerical Transformer**:
   - `SimpleImputer(strategy='median')`: Imputes missing numbers using training medians.
   - `StandardScaler()`: Learns $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ strictly from training folds.
2. **Categorical Transformer**:
   - `SimpleImputer(strategy='most_frequent')`: Replaces missing categories with the training mode.
   - `OneHotEncoder(handle_unknown='ignore')`: Converts categories to binary indicators, automatically assigning unseen categories to all zeros without crashing.

Let us construct this production pipeline, test it on raw records containing missingness, and verify unseen-category robustness via assertions."""))

    # -------------------------------------------------------------------------
    # CHAPTER 17 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 17: Building the Leakage-Safe Composite Pipeline
numerical_cols = ['area_sqft', 'bedrooms', 'bathrooms', 'house_age', 'distance_to_city', 'lot_size_sqft']
categorical_cols = ['neighborhood', 'property_type', 'renovated']

# 1. Sub-pipelines
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 2. Master Preprocessor
preprocessor_master = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ]
)

# 3. Full Production Estimator Pipeline
production_pipeline = Pipeline([
    ('prep', preprocessor_master),
    ('model', RidgeCV(alphas=np.logspace(-2, 4, 30), cv=5))
])

# 4. Partition Raw Data (containing NaNs)
X_raw_df = df_houses[numerical_cols + categorical_cols]
y_raw_ser = df_houses['price']

X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(
    X_raw_df, y_raw_ser, test_size=0.20, random_state=RANDOM_STATE
)

# Fit pipeline strictly on raw training records
production_pipeline.fit(X_tr_raw, y_tr_raw)

# 5. Robustness Verification: Inference on Raw Record with Missingness and Unseen Category
test_unseen_record = pd.DataFrame([{
    'area_sqft': 2400.0,
    'bedrooms': 3,
    'bathrooms': np.nan,             # Missing numeric!
    'house_age': 15.0,
    'distance_to_city': 10.0,
    'lot_size_sqft': np.nan,         # Missing numeric!
    'neighborhood': 'OuterSpace',    # Completely unseen category!
    'property_type': np.nan,         # Missing category!
    'renovated': 1
}])

unseen_pred = production_pipeline.predict(test_unseen_record)
print(f"Prediction on Raw Record with Missingness and Unseen Category:")
print(f"  Estimated Valuation: ${unseen_pred[0]:,.2f}")
assert np.isfinite(unseen_pred[0]), "Pipeline failed to handle unseen category or missingness!"
print("Assertion Passed: Pipeline seamlessly handled missing numerical data and unseen categories!")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 18 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 18: Model Evaluation and Cross-Validation

### 18.1 Multi-Metric Regression Evaluation Protocol
Relying on a single metric is a dangerous anti-pattern. We evaluate multiple regression models across five complementary metrics:
1. **MAE**: Median-aligned error in dollars; robust to outlier contamination.
2. **RMSE**: Quadratic penalty; sensitive to large appraisal misses.
3. **$R^2$**: Proportion of explained variance relative to mean baseline.
4. **Adjusted $R^2$**: Degrees-of-freedom adjusted in-sample summary.
5. **Validation Generalization Gap**: Difference between training and out-of-fold validation RMSE.

---

### 18.2 Splitting Strategies: Random vs. Grouped vs. Chronological
- **Standard $K$-Fold / Random Split**: Appropriate when observations are independently and identically distributed (i.i.d.).
- **Group $K$-Fold**: Mandatory when multiple observations originate from the same cluster (e.g., multiple sales of the same property, or multiple patients at the same hospital). Failing to split by group leaks cluster-specific idiosyncrasies into validation folds!
- **Time Series / Chronological Split**: Mandatory when observations have temporal ordering. Future records must never inform past predictions."""))

    # -------------------------------------------------------------------------
    # CHAPTER 18 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 18: Vectorized Metric Evaluation Engine
def evaluate_regression_performance(y_true: np.ndarray, y_pred: np.ndarray, p_dim: int) -> Dict[str, float]:
    \"\"\"Vectorized computation of MAE, MSE, RMSE, R2, and Adjusted R2.\"\"\"
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    n_s = len(yt)
    
    errs = yt - yp
    mae = float(np.mean(np.abs(errs)))
    mse = float(np.mean(errs ** 2))
    rmse = float(np.sqrt(mse))
    
    tss = float(np.sum((yt - np.mean(yt)) ** 2))
    rss = float(np.sum(errs ** 2))
    r2 = 1.0 - (rss / tss) if tss > 0 else 0.0
    
    dof_r = n_s - p_dim - 1
    r2_adj = 1.0 - ((1.0 - r2) * ((n_s - 1) / dof_r)) if dof_r > 0 else float('nan')
    
    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2, 'R2_Adj': r2_adj}

# Cross-validate production pipeline across 5 folds
kf_eval = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_eval_results = cross_validate(
    production_pipeline, X_tr_raw, y_tr_raw,
    cv=kf_eval,
    scoring=['neg_mean_absolute_error', 'neg_root_mean_squared_error', 'r2'],
    return_train_score=True
)

print("5-Fold Cross-Validation Metrics on Training Set (Production Pipeline):")
print(f"  Train RMSE ($) : ${-np.mean(cv_eval_results['train_neg_root_mean_squared_error']):10,.2f}")
print(f"  Val CV RMSE ($): ${-np.mean(cv_eval_results['test_neg_root_mean_squared_error']):10,.2f} (+/- ${np.std(cv_eval_results['test_neg_root_mean_squared_error']):,.2f})")
print(f"  Val CV MAE ($) : ${-np.mean(cv_eval_results['test_neg_mean_absolute_error']):10,.2f}")
print(f"  Val CV R2      : {np.mean(cv_eval_results['test_r2']):10.4f}")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 19 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 19: Feature Stability and Sensitivity Analysis

### 19.1 Sampling Uncertainty and Coefficient Stability
In multiple regression, coefficients are random variables that fluctuate across different draws from the population. When predictors are correlated, individual coefficients exhibit high variance: a single data perturbation can cause coefficients to swing widely.

#### Bootstrap Resampling for Coefficient Stability:
By generating $B = 50$ bootstrap resamples ($n$ samples drawn with replacement) and fitting both unconstrained OLS and regularized Ridge regression:
- We quantify the **empirical stability distribution** of each parameter.
- We directly observe how $L_2$ Ridge shrinkage stabilizes parameter variance in correlated regimes."""))

    # -------------------------------------------------------------------------
    # CHAPTER 19 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 19: Bootstrap Resampling: OLS vs Ridge Coefficient Stability
B_BOOTSTRAP = 40
n_boot = len(X_clean_num)

ols_boot_slopes = []
ridge_boot_slopes = []

for b in range(B_BOOTSTRAP):
    boot_indices = rng.integers(0, n_boot, size=n_boot)
    X_b = X_scaled_num[boot_indices]
    y_b = y_clean_price.iloc[boot_indices].values
    
    m_ols_b = LinearRegression().fit(X_b, y_b)
    m_ridge_b = Ridge(alpha=50.0).fit(X_b, y_b)
    
    ols_boot_slopes.append(m_ols_b.coef_)
    ridge_boot_slopes.append(m_ridge_b.coef_)

ols_boot_slopes = np.array(ols_boot_slopes)
ridge_boot_slopes = np.array(ridge_boot_slopes)

# Compare stability of bedroom slope (which correlates heavily with area)
bed_idx = num_covariates.index('bedrooms')
ols_bed_std = np.std(ols_boot_slopes[:, bed_idx])
ridge_bed_std = np.std(ridge_boot_slopes[:, bed_idx])

print("Bootstrap Coefficient Stability Audit (40 Resamples):")
print(f"  OLS Bedroom Coef Mean ($)   : ${np.mean(ols_boot_slopes[:, bed_idx]):10,.2f} | Std Dev: ${ols_bed_std:,.2f}")
print(f"  Ridge Bedroom Coef Mean ($) : ${np.mean(ridge_boot_slopes[:, bed_idx]):10,.2f} | Std Dev: ${ridge_bed_std:,.2f}")
print(f"  Variance Reduction via Ridge: {((ols_bed_std - ridge_bed_std) / ols_bed_std) * 100:.1f}% reduction in coefficient volatility!")
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part09_pipeline_and_evaluation.py generated {len(c)} cells successfully.")
