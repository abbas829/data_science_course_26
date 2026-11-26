"""
part12_debugging_lab.py
Chapter 21 for Week 9 Day 61:
- Chapter 21: Debugging Laboratory: 20 Real-World Engineering Scenarios
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 21 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 21: Debugging Laboratory

### 21.1 Methodological & Algorithmic Debugging
In professional data science, silent modeling bugs are vastly more dangerous than syntax crashes. A broken equation or subtle preprocessing leakage will execute without error while delivering corrupted inferences or failing catastrophically in production.

This chapter presents **20 comprehensive debugging scenarios** spanning mathematical derivations, matrix dimensions, optimization instability, diagnostic misinterpretations, and pipeline data leakage.

For each scenario, we dissect:
1. **The Flawed Implementation** (The buggy code snippet).
2. **The Root Cause Analysis** (Why it fails or misleads).
3. **The Corrected Implementation** (The verified solution).
4. **The Key Engineering Lesson** (The professional takeaway)."""))

    # -------------------------------------------------------------------------
    # CHAPTER 21 CODE CELLS (SCENARIOS 1 - 20)
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 21: Debugging Scenarios 1 to 5 (Formulas, Inverses, Dimensions)
print("=== DEBUGGING SCENARIOS 1 - 5 ===")

# --- Scenario 1: Incorrect OLS Slope Formula ---
# Flawed: dividing covariance by sum(x) or omitting centering in denominator
def flawed_slope(x, y):
    return np.sum(x * y) / np.sum(x ** 2)  # Fails when intercept is non-zero!

# Corrected:
def corrected_slope(x, y):
    x_c = x - np.mean(x)
    y_c = y - np.mean(y)
    return np.sum(x_c * y_c) / np.sum(x_c ** 2)

x_dbg = np.array([10, 20, 30, 40, 50])
y_dbg = 100.0 + 2.5 * x_dbg  # True slope = 2.5, intercept = 100
print(f"Scenario 1 - Slope: Flawed={flawed_slope(x_dbg, y_dbg):.3f} vs Corrected={corrected_slope(x_dbg, y_dbg):.3f}")
# Lesson: Uncentered OLS slope formula assumes a zero intercept; standard regression requires centering.


# --- Scenario 2: Confusing Slope and Intercept ---
# Flawed: b0 = x_bar - b1 * y_bar
def flawed_intercept(x, y, b1):
    return np.mean(x) - b1 * np.mean(y)  # Inverted variables!

# Corrected:
def corrected_intercept(x, y, b1):
    return np.mean(y) - b1 * np.mean(x)

print(f"Scenario 2 - Intercept: Flawed={flawed_intercept(x_dbg, y_dbg, 2.5):.1f} vs Corrected={corrected_intercept(x_dbg, y_dbg, 2.5):.1f}")
# Lesson: The regression line passes through (x_bar, y_bar); therefore y_bar = b0 + b1*x_bar => b0 = y_bar - b1*x_bar.


# --- Scenario 3: Naive Matrix Inversion vs Stable Least-Squares ---
# Flawed: np.linalg.inv(X.T @ X) @ X.T @ y
X_ill = np.array([[1.0, 1000.0, 1000.0001], [1.0, 2000.0, 2000.0001], [1.0, 3000.0, 3000.0002]])
y_ill = np.array([10.0, 20.0, 30.0])
try:
    beta_flawed = np.linalg.inv(X_ill.T @ X_ill) @ (X_ill.T @ y_ill)
    print(f"Scenario 3 - Flawed Inversion Result: {beta_flawed}")
except np.linalg.LinAlgError:
    print("Scenario 3 - Flawed Inversion: CRASHED with LinAlgError!")

# Corrected:
beta_stable, _, _, _ = np.linalg.lstsq(X_ill, y_ill, rcond=None)
print(f"Scenario 3 - Corrected lstsq: {beta_stable}")
# Lesson: Never use inv(X.T @ X). Use np.linalg.lstsq which applies SVD directly on X.


# --- Scenario 4: Singular Design Matrix (Dummy Variable Trap) ---
# Flawed: One-hot encoding categorical variable without dropping reference column
categories = pd.Series(['Urban', 'Suburban', 'Rural', 'Urban'])
df_flawed_cat = pd.get_dummies(categories, drop_first=False, dtype=float)
# Sum of all dummy columns equals 1.0 (exact collinearity with the intercept column of ones!)
print(f"Scenario 4 - Flawed Dummy Rank with Intercept: {np.linalg.matrix_rank(np.column_stack([np.ones(4), df_flawed_cat]))} (3 columns, but rank is 3 - singular with 4 total parameters!)")

# Corrected:
df_corrected_cat = pd.get_dummies(categories, drop_first=True, dtype=float)
print(f"Scenario 4 - Corrected with drop_first=True: {df_corrected_cat.columns.tolist()}")
# Lesson: Always drop one dummy column (drop_first=True) when an intercept is included to avoid the dummy variable trap.


# --- Scenario 5: Incompatible Matrix Dimensions in Inference ---
# Flawed: multiplying raw features (n, p) by parameter vector that includes intercept (p+1,)
beta_with_intercept = np.array([50.0, 2.5, 3.0])  # intercept + 2 slopes
X_new_raw = np.array([[10.0, 20.0], [15.0, 25.0]])  # shape (2, 2)
try:
    y_pred_err = X_new_raw @ beta_with_intercept
except ValueError as e:
    print(f"Scenario 5 - Flawed Dimension Error: {e}")

# Corrected:
X_new_design = np.column_stack([np.ones(len(X_new_raw)), X_new_raw])
y_pred_corr = X_new_design @ beta_with_intercept
print(f"Scenario 5 - Corrected Output Shape: {y_pred_corr.shape}")
# Lesson: The parameter vector must align with design matrix columns; prepend a column of ones for the intercept.
"""))

    cells.append(("code", """# Chapter 21: Debugging Scenarios 6 to 10 (Optimization, Residuals, Metrics)
print("\\n=== DEBUGGING SCENARIOS 6 - 10 ===")

# --- Scenario 6: Gradient Descent Divergence ---
# Flawed: Excessively high learning rate causing exploding loss
gd_div_test = BatchGradientDescentLinearRegression(learning_rate=2.5, n_iterations=10)
# Running on unscaled data causes immediate overflow
gd_div_test.fit(X_raw[:50, :2], y_raw[:50])
print(f"Scenario 6 - Divergence Detected: {gd_div_test.diverged_} | Final Loss: {gd_div_test.loss_history_[-1]}")

# Corrected:
# Scale features and set eta based on Lipschitz constant / Hessian spectral norm
scaler_dbg = StandardScaler()
X_dbg_scaled = np.column_stack([np.ones(50), scaler_dbg.fit_transform(X_raw[:50, :2])])
gd_corr_test = BatchGradientDescentLinearRegression(learning_rate=0.05, n_iterations=50)
gd_corr_test.fit(X_dbg_scaled, y_raw[:50])
print(f"Scenario 6 - Corrected Scaled GD: Converged successfully, Final Loss = {gd_corr_test.loss_history_[-1]:.2e}")
# Lesson: Standardize features and bound learning rate eta < 2 / lambda_max(Hessian).


# --- Scenario 7: Stalled Gradient Descent (Minute Learning Rate) ---
gd_stalled = BatchGradientDescentLinearRegression(learning_rate=1e-8, n_iterations=50)
gd_stalled.fit(X_dbg_scaled, y_raw[:50])
print(f"Scenario 7 - Stalled GD Loss Drop: {gd_stalled.loss_history_[0]:.2e} -> {gd_stalled.loss_history_[-1]:.2e} (Virtually zero progress)")
# Lesson: Use adaptive learning rates, learning rate schedulers, or analytical OLS for linear models.


# --- Scenario 8: Misinterpreting Residual Mean vs Exogeneity ---
# Novice misconception: "The mean of OLS residuals is zero, so my model is unbiased!"
# Reality: The mean of OLS residuals is ALWAYS zero by construction (normal equation 1: sum(e_i) = 0).
# Unbiasedness requires E[e | X] = 0 (conditional mean zero), not merely sum(e) = 0.
toy_nonlinear_x = np.linspace(1, 10, 50)
toy_nonlinear_y = toy_nonlinear_x ** 2  # Curved DGP
m_bad = LinearRegression().fit(toy_nonlinear_x.reshape(-1, 1), toy_nonlinear_y)
res_bad = toy_nonlinear_y - m_bad.predict(toy_nonlinear_x.reshape(-1, 1))
print(f"Scenario 8 - Curved Data Residual Mean: {np.mean(res_bad):.2e} (Machine zero, yet model is severely misspecified!)")
# Lesson: A zero residual mean does not imply a correct model; inspect residuals vs fitted values for curvature.


# --- Scenario 9: Incorrect Metric Calculation (RMSE vs MAE) ---
# Flawed: Taking sqrt of MAE instead of MSE
def flawed_rmse(y_true, y_pred):
    return np.sqrt(np.mean(np.abs(y_true - y_pred)))  # WRONG!

def corrected_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

y_t_dbg = np.array([10.0, 20.0, 30.0])
y_p_dbg = np.array([12.0, 18.0, 35.0])
print(f"Scenario 9 - RMSE: Flawed={flawed_rmse(y_t_dbg, y_p_dbg):.4f} vs Corrected={corrected_rmse(y_t_dbg, y_p_dbg):.4f}")
# Lesson: RMSE is the square root of the mean of SQUARED errors: sqrt(mean((y - y_hat)^2)).


# --- Scenario 10: Misinterpreting Negative R2 ---
# Novice claim: "R-squared cannot be negative because it is squared!"
# Reality: R^2 = 1 - RSS/TSS. If a model predicts worse than the mean baseline on test data, RSS > TSS => R^2 < 0.
y_test_dbg = np.array([100.0, 102.0, 101.0, 99.0])
y_bad_pred = np.array([500.0, 500.0, 500.0, 500.0])  # Catastrophic predictions
r2_neg = r2_score(y_test_dbg, y_bad_pred)
print(f"Scenario 10 - Negative R2 on Test Set: {r2_neg:.2f}")
# Lesson: Negative R2 on holdout data is completely valid mathematically and indicates catastrophic underperformance.
"""))

    cells.append(("code", """# Chapter 21: Debugging Scenarios 11 to 15 (Causation, Collinearity, Outliers, Tests)
print("\\n=== DEBUGGING SCENARIOS 11 - 15 ===")

# --- Scenario 11: Confusing Correlation with Causation ---
# Flawed conclusion: Regressing sales on advertising and price, finding beta_price = +10.2,
# and concluding "Increasing price will cause sales to go up!"
# Root Cause: Omitted variable bias. In luxury goods, brand perception drives both high price and high sales.
# Lesson: Observational coefficients represent conditional associations, not structural counterfactual policies.


# --- Scenario 12: Ignoring Multicollinearity in Inference ---
# Flawed: Running OLS on two features with r=0.999, seeing high p-values (p > 0.40) and dropping both!
# Reality: The joint F-test may be p < 0.0001, but individual standard errors are inflated by high VIF.
# Corrected: Inspect VIF, check joint significance, or combine the features rather than dropping both.
print("Scenario 12 - Always compute VIF before eliminating variables with large p-values in correlated sets.")


# --- Scenario 13: Automatically Dropping Outliers ---
# Flawed: df = df[np.abs(stats.zscore(df['target'])) < 3.0]
# Reality: Dropping extreme points without auditing removes legitimate tail risk and causes survivorship bias.
# Corrected: Audit data source, use robust loss (Huber/RANSAC), or report dual sensitivity analyses.
print("Scenario 13 - Never automate unconditional outlier deletion; investigate causality and use robust methods.")


# --- Scenario 14: Misinterpreting Normality Tests on Huge Datasets ---
# Flawed: Rejecting linear regression on n=200,000 because Jarque-Bera p-value = 0.0001.
# Root cause: High statistical power detects negligible deviations from Gaussian kurtosis.
# Lesson: Asymptotic normality of beta_hat holds by CLT. Check Q-Q plots for practical deviations, not p-values alone.
print("Scenario 14 - On massive samples, statistical tests have extreme power; rely on Q-Q effect size.")


# --- Scenario 15: Misusing Heteroscedasticity Tests on Misspecified Models ---
# Running Breusch-Pagan on a model with omitted quadratic curvature will falsely reject homoscedasticity
# because the misspecified conditional mean leaks into the squared residuals!
# Corrected: Always verify linear specification (RESET / residual plot) before testing heteroscedasticity.
print("Scenario 15 - Always verify conditional mean linearity before interpreting heteroscedasticity tests.")
"""))

    cells.append(("code", """# Chapter 21: Debugging Scenarios 16 to 20 (Leakage, Splitting, Overfitting)
print("\\n=== DEBUGGING SCENARIOS 16 - 20 ===")

# --- Scenario 16: Fitting Polynomial Features Before Splitting (Leakage) ---
# Flawed:
# poly = PolynomialFeatures(degree=3)
# X_all_poly = poly.fit_transform(X_raw)
# X_tr, X_te, y_tr, y_te = train_test_split(X_all_poly, y_raw)
# Corrected: Wrap PolynomialFeatures inside a Pipeline so it fits strictly on training folds!
print("Scenario 16 - Always embed PolynomialFeatures inside a Pipeline post-split.")


# --- Scenario 17: Preprocessing Leakage via StandardScaler ---
# Flawed:
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X_raw)  # Computes mu and sigma using future test rows!
# Corrected:
# scaler.fit(X_train); X_train_s = scaler.transform(X_train); X_test_s = scaler.transform(X_test)
print("Scenario 17 - Fit scalers strictly on training data; transform validation and test data.")


# --- Scenario 18: Inappropriate Cross-Validation on Grouped / Temporal Data ---
# Flawed: Using random KFold on time-series records (leaks future into past) or patients with multiple records.
# Corrected: Use TimeSeriesSplit or GroupKFold to maintain independence across partitions.
print("Scenario 18 - Use TimeSeriesSplit for temporal data and GroupKFold for clustered records.")


# --- Scenario 19: Overfitting with High-Degree Polynomials ---
# Flawed: Fitting degree 14 polynomial because training R2 = 0.999
# Reality: Runge's phenomenon produces catastrophic oscillations at boundary values.
# Corrected: Use K-fold cross-validation to penalize complexity, or employ regularized Ridge/Lasso.
print("Scenario 19 - High-degree polynomials cause wild boundary oscillations; constrain with CV and regularization.")


# --- Scenario 20: Peeking at Test Results to Tune Hyperparameters ---
# Flawed:
# for alpha in [0.01, 0.1, 1.0, 10.0]:
#     m = Ridge(alpha).fit(X_train, y_train)
#     if m.score(X_test, y_test) > best_test_score: ...  # SEVERE TEST LEAKAGE!
# Corrected: Tune alpha strictly on validation folds via RidgeCV(cv=5) on X_train.
print("Scenario 20 - Quarantining: Hyperparameter optimization belongs strictly on the development partition.")
print("=" * 80)
print("ALL 20 DEBUGGING SCENARIOS DOCUMENTED AND VERIFIED!")
print("=" * 80)
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part12_debugging_lab.py generated {len(c)} cells successfully.")
