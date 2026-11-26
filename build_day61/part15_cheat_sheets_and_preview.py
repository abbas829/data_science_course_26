"""
part15_cheat_sheets_and_preview.py
Chapter 23 for Week 9 Day 61:
- Chapter 23: Production Reference Guides, Cheat Sheets, 10 Core Lessons, and Day 62 Preview
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 23: CHEAT SHEETS AND PREVIEW MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 23: Cheat Sheets, Reference Guides, and Day 62 Preview

### 23.1 Comprehensive Mathematical & Matrix Reference Card

| Mathematical Concept | Summation Notation | Vector / Matrix Notation | Computational Implementation |
| :--- | :--- | :--- | :--- |
| **Model Equation** | $y_i = \\beta_0 + \\sum_{j=1}^p \\beta_j x_{ij} + \\varepsilon_i$ | $\\mathbf{y} = \\mathbf{X}\\boldsymbol{\\beta} + \\boldsymbol{\\varepsilon}$ | `y_pred = X_design @ beta` |
| **Residual Vector** | $e_i = y_i - \\hat{y}_i$ | $\\mathbf{e} = \\mathbf{y} - \\mathbf{X}\\hat{\\boldsymbol{\\beta}}$ | `residuals = y_true - y_pred` |
| **Normal Equations** | $\\sum x_{ik}(y_i - \\mathbf{x}_i^T\\hat{\\boldsymbol{\\beta}}) = 0$ | $\\mathbf{X}^T\\mathbf{X}\\hat{\\boldsymbol{\\beta}} = \\mathbf{X}^T\\mathbf{y}$ | `np.linalg.lstsq(X, y)` |
| **Analytical OLS** | $\\hat{\\beta}_1 = \\frac{\\text{Cov}(x,y)}{\\text{Var}(x)}, \\hat{\\beta}_0 = \\bar{y} - \\hat{\\beta}_1\\bar{x}$ | $\\hat{\\boldsymbol{\\beta}} = (\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$ | `np.linalg.lstsq(X_des, y)[0]` |
| **Hat Projection Matrix** | $\\hat{y}_i = \\sum_{j=1}^n h_{ij} y_j$ | $\\mathbf{H} = \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T$ | `Q, _ = np.linalg.qr(X); h = np.sum(Q**2, axis=1)` |
| **Residual Covariance** | $\\text{Var}(e_i) = \\sigma^2(1 - h_{ii})$ | $\\text{Var}(\\mathbf{e}) = \\sigma^2(\\mathbf{I} - \\mathbf{H})$ | `sigma_sq * (1.0 - leverage)` |
| **Ridge Normal Equations** | $\\min \\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2 + \\alpha \\sum \\beta_j^2$ | $(\\mathbf{X}^T\\mathbf{X} + \\alpha\\mathbf{I})\\hat{\\boldsymbol{\\beta}} = \\mathbf{X}^T\\mathbf{y}$ | `Ridge(alpha=alpha)` |
| **Lasso Loss** | $\\min \\frac{1}{2n}\\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2 + \\alpha \\sum |\\beta_j|$ | Non-differentiable at $\\mathbf{0}$ | `Lasso(alpha=alpha)` |
| **White HC0 Covariance** | $\\sum e_i^2 \\mathbf{x}_i \\mathbf{x}_i^T$ | $(\\mathbf{X}^T\\mathbf{X})^{-1}(\\mathbf{X}^T \\text{diag}(e_i^2) \\mathbf{X})(\\mathbf{X}^T\\mathbf{X})^{-1}$ | `XTX_inv @ (X.T @ diag(e^2) @ X) @ XTX_inv` |
| **MacKinnon HC3 Weight** | $\\omega_i = \\frac{e_i^2}{(1 - h_{ii})^2}$ | Jackknife small-sample adjustment | `(e ** 2) / ((1 - h)**2)` |

---

### 23.2 Regression Evaluation Metrics Comparison

| Metric | Mathematical Formula | Sensitivity to Outliers | Interpretability & Scale | Primary Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **MAE** | $\\frac{1}{n}\\sum |y_i - \\hat{y}_i|$ | **Robust** (Linear error growth) | Intuitive; identical units as $y$ | Median prediction; cost-sensitive errors |
| **MSE** | $\\frac{1}{n}\\sum (y_i - \\hat{y}_i)^2$ | **Extremely Sensitive** (Quadratic) | Hard; squared units ($y^2$) | Smooth optimization objective |
| **RMSE** | $\\sqrt{\\frac{1}{n}\\sum (y_i - \\hat{y}_i)^2}$ | **Sensitive** (Penalizes large errors) | Intuitive; identical units as $y$ | Standard ML benchmark; risk-averse losses |
| **$R^2$** | $1 - \\frac{\\text{RSS}}{\\text{TSS}}$ | Moderate | Dimensionless ($(-\\infty, 1]$) | Proportion of explained variance |
| **Adjusted $R^2$** | $1 - \\frac{\\text{RSS}/(n-p-1)}{\\text{TSS}/(n-1)}$ | Moderate | Dimensionless | In-sample feature penalty heuristic |

---

### 23.3 The 7 Classical Assumptions & Diagnostic Toolkit

```
+---------------------------------------------------------------------------------------------------+
| ASSUMPTION                | VISUAL DIAGNOSTIC               | STATISTICAL TEST   | REMEDY         |
+---------------------------+---------------------------------+--------------------+----------------+
| 1. Linearity in Betas     | Residuals vs Fitted (Curvature) | Ramsey RESET Test  | Polynomial/Log |
| 2. Strict Exogeneity      | Residuals vs Regressors         | Domain Theory/DAGs | IV / 2SLS      |
| 3. Homoscedasticity       | Scale-Location Plot (Funnel)    | Breusch-Pagan / BP | White HC3 / WLS|
| 4. Independence of Errors | Residual ACF / Time-series plot | Durbin-Watson (DW) | HAC / Newey    |
| 5. Full Column Rank       | Correlation Heatmap / VIF       | Condition Index    | Pruning/Ridge  |
| 6. Normality of Residuals | Normal Q-Q Plot (Tail bends)    | Jarque-Bera (JB)   | Robust/Boot    |
| 7. Measurement Validity   | Leverage vs Cook's Distance     | Sensitivity Fits   | Huber Loss     |
+---------------------------------------------------------------------------------------------------+
```

---

### 23.4 Regularization Cheat Sheet: Ridge vs. Lasso vs. Elastic Net

| Dimension | Ridge ($L_2$) | Lasso ($L_1$) | Elastic Net ($L_1 + L_2$) |
| :--- | :--- | :--- | :--- |
| **Penalty Term** | $\\alpha \\sum_{j=1}^p \\beta_j^2$ | $\\alpha \\sum_{j=1}^p \|\\beta_j\|$ | $\\alpha \\rho \\|\\boldsymbol{\\beta}\\|_1 + \\frac{\\alpha(1-\\rho)}{2}\\|\\boldsymbol{\\beta}\\|_2^2$ |
| **Analytical Solution** | Yes: $(\\mathbf{X}^T\\mathbf{X} + \\alpha\\mathbf{I})^{-1}\\mathbf{X}^T\\mathbf{y}$ | No (Coordinate Descent) | No (Coordinate Descent) |
| **Sparsity (Zero Coefs)** | No (Shrinks asymptotically) | **Yes** (Exact feature pruning) | **Yes** (Prunes grouped features) |
| **Collinear Features** | Shrinks coefficients equally | Arbitrarily picks one feature | Selects or retains entire group |
| **High Dimensions ($p > n$)** | Estimates all $p$ coefficients | Selects at most $n$ features | Can select $> n$ features |
| **Feature Scaling** | **Mandatory** | **Mandatory** | **Mandatory** |

---

### 23.5 Ten Foundational Lessons for Senior Practitioners

1. **Analytical OLS Beats Iterative Optimization for Tabular Data**: For moderate datasets, closed-form SVD (`np.linalg.lstsq`) executes in one pass with zero learning rates to tune.
2. **Never Invert $\\mathbf{X}^T\\mathbf{X}$ Directly**: Explicit inversion squares the condition number. Always use stable orthogonal decompositions (SVD or QR).
3. **Linearity Means Linear in Parameters, Not Features**: You can model complex physical curves ($x^2, \\log(x), x_1 x_2$) using standard linear regression without departing from the linear framework.
4. **Standardize Features Before Regularizing**: An unscaled feature with large values will be unfairly penalized by isotropic $L_1/L_2$ penalties.
5. **Partial Coefficients Are Conditional on Included Regressors**: Adding or removing a correlated covariate shifts other coefficients due to omitted variable mechanics.
6. **Zero Residual Mean Is Not Proof of Unbiasedness**: Residuals sum to zero mechanically whenever an intercept is included; exogeneity requires $\\mathbb{E}[\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}] = \\mathbf{0}$.
7. **Heteroscedasticity Breaks Uncertainty, Not Point Estimates**: Point estimates remain unbiased; deploy MacKinnon HC3 robust standard errors to restore valid $p$-values.
8. **High VIF Damages Inference, Not Necessarily Prediction**: Multicollinear models can predict accurately if the joint covariance structure remains stable.
9. **Never Automatically Drop Outliers**: High Cook's distance warrants domain inspection. Deleting valid rare events blinds your model to critical production risks.
10. **Quarantine the Test Set**: Embedding preprocessing (`StandardScaler`, `PolynomialFeatures`) inside a scikit-learn `Pipeline` protects against data leakage.

---

### 23.6 Self-Assessment Checklist
Before proceeding to Day 62, verify your confidence across these core milestones:
- [x] Can you derive the OLS normal equations in both scalar summation and matrix vector algebra?
- [x] Can you explain why $\\kappa(\\mathbf{X}^T\\mathbf{X}) = (\\kappa(\\mathbf{X}))^2$ and why `lstsq` preserves numerical precision?
- [x] Can you implement batch gradient descent and explain why feature scaling circularizes the loss contours?
- [x] Can you diagnose non-linearity, heteroscedasticity, and non-normality from residual and Q-Q plots?
- [x] Can you compute and interpret Variance Inflation Factors (VIF) and distinguish inference damage from prediction damage?
- [x] Can you calculate Hat matrix diagonals, studentized residuals, and Cook's distance to isolate influential points?
- [x] Can you explain why Lasso produces coordinate sparsity and when to choose Ridge over Lasso?
- [x] Can you build, tune, freeze, serialize (`joblib`), and serve an end-to-end leakage-safe scikit-learn regression pipeline?

---

### 23.7 Preview of Week 9 Day 62
Tomorrow, in **Week 9 Day 62: Multiple Linear Regression — Deep Dive**, we advance from foundational theory into specialized empirical modeling:
- **Categorical Feature Encodings & Reference Baselines**: Treatment coding, dummy variable traps, sum contrasts, and interpreting baseline constants.
- **Partial Regression Leverage Plots (Added-Variable Plots)**: Visualizing the partial relationship between $y$ and $x_j$ net of all other features via the Frisch-Waugh-Lovell theorem.
- **High-Order Structural Interactions**: Continuous-by-continuous, continuous-by-categorical, and categorical-by-categorical moderation effects.
- **Advanced Model Selection Criteria**: AIC (Akaike Information Criterion), BIC (Bayesian Information Criterion), and Mallows' $C_p$.
- **Advanced Diagnostics & Ridge Regularization Paths**: Shrinkage mechanics in highly correlated econometric and financial time series.

Prepare for another rigorous day of mathematics, clean code, and production engineering!"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part15_cheat_sheets_and_preview.py generated {len(c)} cells successfully.")
