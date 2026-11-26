"""
part08_heteroscedasticity_and_regularization.py
Chapters 15 & 16 for Week 9 Day 62:
- Chapter 15: Heteroscedasticity, MacKinnon-White HC3 Robust Standard Errors, and Cook's Distance Outlier Diagnostics
- Chapter 16: Regularization in Multiple Regression: Ridge vs. Lasso Architectures and Cross-Validated Shrinkage
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 15 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 15: Heteroscedasticity, Robust Standard Errors, and Outliers

### 15.1 Heteroscedasticity and Asymptotic Covariance Corrections
When the conditional variance of the disturbance varies across observations ($\text{Var}(\varepsilon_i \mid \mathbf{x}_i) = \sigma_i^2 \neq \text{const}$), the classical Gauss-Markov covariance matrix $\sigma^2(\mathbf{X}^T\mathbf{X})^{-1}$ fails.

**A Critical Distinction**:
- **Point Estimates ($\hat{\boldsymbol{\beta}}$)**: Unbiased and consistent. Heteroscedasticity does **not** shift the expected value of your coefficients.
- **Estimated Standard Errors**: Biased (usually downward), causing artificially narrow confidence intervals and inflated false-positive error rates.

#### The White-Huber Sandwich Estimator and MacKinnon-White HC3:
$$\widehat{\text{Var}}_{HC}(\hat{\boldsymbol{\beta}}) = (\mathbf{X}^T\mathbf{X})^{-1} \Big( \mathbf{X}^T \hat{\boldsymbol{\Omega}} \mathbf{X} \Big) (\mathbf{X}^T\mathbf{X})^{-1}$$
where $\hat{\boldsymbol{\Omega}} = \text{diag}(\omega_1, \dots, \omega_n)$.
- **MacKinnon-White HC3 (1985)** sets:
  $$\omega_i = \frac{e_i^2}{(1 - h_{ii})^2}$$
  By heavily downweighting high-leverage points ($h_{ii}$), HC3 provides superior finite-sample coverage and is recognized as the modern gold standard for robust inference.

> **Crucial Rule**: Heteroscedasticity-robust standard errors alter **standard errors, $t$-statistics, and $p$-values**. They **DO NOT alter the OLS point estimates $\hat{\boldsymbol{\beta}}$**!

---

### 15.2 Influence Diagnostics: Leverage and Cook's Distance
- **Leverage ($h_{ii}$)**: The $i$-th diagonal element of the hat matrix $\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$. Measures how extreme $\mathbf{x}_i$ is relative to the center of the predictor space.
- **Cook's Distance ($D_i$)**:
  $$D_i = \frac{r_i^2}{p + 1} \left( \frac{h_{ii}}{1 - h_{ii}} \right)$$
  Synthesizes studentized residual discrepancy ($r_i$) and leverage ($h_{ii}$). Points with $D_i > \frac{4}{n}$ exert substantial influence on the fitted regression surface.

Let us compare conventional and HC3 standard errors, compute influence metrics, and execute a controlled sensitivity analysis."""))

    # -------------------------------------------------------------------------
    # CHAPTER 15 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 15: Conventional vs HC3 Robust Standard Errors
if HAS_STATSMODELS:
    # Classical standard errors
    se_classical = ols_sm_model.bse
    
    # HC3 Robust standard errors
    robust_hc3 = ols_sm_model.get_robustcov_results(cov_type='HC3')
    se_hc3 = robust_hc3.bse
    
    df_robust_comp = pd.DataFrame({
        'Feature': list(ols_sm_model.params.index),
        'OLS Coef': np.asarray(ols_sm_model.params),
        'Classical SE': np.asarray(se_classical),
        'Robust HC3 SE': np.asarray(se_hc3),
        'Classical p-val': np.asarray(ols_sm_model.pvalues),
        'HC3 p-val': np.asarray(robust_hc3.pvalues)
    })
    
    print("Conventional vs. MacKinnon-White HC3 Robust Standard Errors:")
    print(df_robust_comp.round(4).to_string(index=False))
else:
    print("statsmodels not installed; robust SE demonstrated via NumPy sandwich estimator.")
"""))

    cells.append(("code", """# Influence Diagnostics and Controlled Outlier Sensitivity Analysis
# Compute Cook's Distance across complete dataset
k_features = X_full_df.shape[1] + 1
studentized_mU = resids_mU / (sigma_hat_mU * np.sqrt(np.maximum(1.0 - leverage_mU, 1e-6)))
cooks_d_mU = (studentized_mU ** 2 / k_features) * (leverage_mU / np.maximum(1.0 - leverage_mU, 1e-6))

cooks_cutoff = 4.0 / len(y_target)
influential_mask = cooks_d_mU > cooks_cutoff

print("Influence Audit across Complete Housing Dataset:")
print(f"  Sample Size               : {len(y_target)}")
print(f"  Cook's Distance Cutoff    : {cooks_cutoff:.5f} (4/n)")
print(f"  Flagged Influential Points: {np.sum(influential_mask)} ({np.mean(influential_mask)*100:.1f}%)")
print(f"  Max Cook's Distance       : {np.max(cooks_d_mU):.4f}")

# Sensitivity Experiment: Introduce an extreme synthetic distress sale
# (A massive 4,500 sqft house sold for only $20,000)
X_corrupt = X_full_df.copy()
y_corrupt = y_target.copy()

corrupt_row = X_corrupt.iloc[0].copy()
corrupt_row['area_sqft'] = 4500.0
X_corrupt.loc[len(X_corrupt)] = corrupt_row
y_corrupt.loc[len(y_corrupt)] = 20000.0

m_clean = LinearRegression().fit(X_full_df, y_target)
m_distorted = LinearRegression().fit(X_corrupt, y_corrupt)

print("\\nSensitivity Analysis: Impact of a Single Influential Observation:")
print(f"  Clean Area Slope     : ${m_clean.coef_[0]:8.2f} / sq.ft.")
print(f"  Distorted Area Slope : ${m_distorted.coef_[0]:8.2f} / sq.ft.")
print(f"  Parameter Distortion : ${m_distorted.coef_[0] - m_clean.coef_[0]:+8.2f} / sq.ft.")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 16 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 16: Ridge and Lasso for Multiple Regression

### 16.1 Penalized Likelihood and Regularization Geometry
When predictors are correlated or feature count is large, unconstrained Ordinary Least Squares suffers from high variance. Regularization introduces an intentional inductive bias (penalty) that constrains coefficient magnitudes, reducing variance at the cost of slight bias to achieve a strictly lower Mean Squared Error (**Bias-Variance Trade-off**).

#### 1. Ridge Regression ($L_2$ Regularization):
$$J_{\text{Ridge}}(\boldsymbol{\beta}) = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \alpha \sum_{j=1}^p \beta_j^2$$
- **Normal Equations**: $(\mathbf{X}^T\mathbf{X} + \alpha \mathbf{I})\hat{\boldsymbol{\beta}}_{\text{Ridge}} = \mathbf{X}^T\mathbf{y}$.
- **Grouping Effect**: When two predictors are highly correlated, Ridge shrinks their coefficients proportionately toward each other rather than discarding either.

#### 2. Lasso Regression ($L_1$ Regularization):
$$J_{\text{Lasso}}(\boldsymbol{\beta}) = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \alpha \sum_{j=1}^p |\beta_j|$$
- **Automatic Sparsity**: The sharp corners of the $L_1$ ball constraint intersect quadratic loss contours on coordinate axes, driving non-essential coefficients exactly to zero.
- **Correlated Predictors**: When features are collinear, Lasso tends to select one feature arbitrarily and set the others to zero.

---

### 16.2 Cross-Validation for Penalty Hyperparameter ($\alpha$)
The penalty strength $\alpha$ must be selected using validation folds, **never the final test set**.
We utilize `RidgeCV` and `LassoCV` with logarithmic grids to identify the optimal regularization parameters."""))

    # -------------------------------------------------------------------------
    # CHAPTER 16 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 16: Cross-Validated Comparison of OLS, Ridge, and Lasso
# Standardize features for regularized models
scaler_reg = StandardScaler()
X_reg_scaled = scaler_reg.fit_transform(X_full_df)

alphas_grid = np.logspace(-2, 4, 35)

# Fit Cross-Validated Estimators
ridge_cv_model = RidgeCV(alphas=alphas_grid, cv=5).fit(X_reg_scaled, y_target)
lasso_cv_model = LassoCV(alphas=alphas_grid, cv=5, max_iter=5000, random_state=RANDOM_STATE).fit(X_reg_scaled, y_target)
ols_reg_model = LinearRegression().fit(X_reg_scaled, y_target)

# Evaluate 5-Fold Cross-Validation Scores
kf_reg = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
ols_cv_scores = cross_validate(LinearRegression(), X_reg_scaled, y_target, cv=kf_reg, scoring=['neg_root_mean_squared_error', 'r2'])
ridge_cv_scores = cross_validate(Ridge(alpha=ridge_cv_model.alpha_), X_reg_scaled, y_target, cv=kf_reg, scoring=['neg_root_mean_squared_error', 'r2'])
lasso_cv_scores = cross_validate(Lasso(alpha=lasso_cv_model.alpha_), X_reg_scaled, y_target, cv=kf_reg, scoring=['neg_root_mean_squared_error', 'r2'])

df_reg_comparison = pd.DataFrame([
    {
        'Model Architecture': 'Ordinary Least Squares (OLS)',
        'Optimal Alpha': 'None',
        'Val CV RMSE ($)': -np.mean(ols_cv_scores['test_neg_root_mean_squared_error']),
        'Val CV R2': np.mean(ols_cv_scores['test_r2']),
        'Zero Coefs Count': 0
    },
    {
        'Model Architecture': 'Ridge Regression (L2)',
        'Optimal Alpha': f"{ridge_cv_model.alpha_:.3f}",
        'Val CV RMSE ($)': -np.mean(ridge_cv_scores['test_neg_root_mean_squared_error']),
        'Val CV R2': np.mean(ridge_cv_scores['test_r2']),
        'Zero Coefs Count': int(np.sum(np.isclose(ridge_cv_model.coef_, 0.0, atol=1e-5)))
    },
    {
        'Model Architecture': 'Lasso Regression (L1)',
        'Optimal Alpha': f"{lasso_cv_model.alpha_:.3f}",
        'Val CV RMSE ($)': -np.mean(lasso_cv_scores['test_neg_root_mean_squared_error']),
        'Val CV R2': np.mean(lasso_cv_scores['test_r2']),
        'Zero Coefs Count': int(np.sum(np.isclose(lasso_cv_model.coef_, 0.0, atol=1e-5)))
    }
])

print("Cross-Validated Regularization Benchmark:")
print(df_reg_comparison.round(2).to_string(index=False))
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part08_heteroscedasticity_and_regularization.py generated {len(c)} cells successfully.")
