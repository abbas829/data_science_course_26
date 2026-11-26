"""
part15_cheat_sheets_and_preview.py
Chapter 24 for Week 9 Day 62:
- Chapter 24: Comprehensive Cheat Sheets, Reference Architectures, 10 Core Lessons, and Day 63 Preview
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 24: CHEAT SHEETS AND PREVIEW MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 24: Cheat Sheets, Reference Guides, and Day 63 Preview

### 24.1 Multiple Regression Mathematical Reference Card

| Mathematical Concept | Scalar Summation Form | Matrix Vector Form | Python / NumPy Primitives |
| :--- | :--- | :--- | :--- |
| **Model Formulation** | $y_i = \beta_0 + \sum_{j=1}^p \beta_j x_{ij} + \varepsilon_i$ | $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ | `X_des = np.column_stack([np.ones(n), X])` |
| **Normal Equations** | $\sum x_{ik}(y_i - \mathbf{x}_i^T\hat{\boldsymbol{\beta}}) = 0$ | $\mathbf{X}^T\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^T\mathbf{y}$ | `np.linalg.lstsq(X_des, y, rcond=None)` |
| **Hat Projection Matrix** | $\hat{y}_i = \sum_{j=1}^n h_{ij} y_j$ | $\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$ | `Q, _ = np.linalg.qr(X_des); h = np.sum(Q**2, axis=1)` |
| **Residual Vector** | $e_i = y_i - \hat{y}_i$ | $\mathbf{e} = (\mathbf{I} - \mathbf{H})\mathbf{y}$ | `residuals = y_true - y_pred` |
| **Residual Standard Error** | $\hat{\sigma} = \sqrt{\frac{\sum e_i^2}{n - p - 1}}$ | $\hat{\sigma} = \sqrt{\frac{\mathbf{e}^T\mathbf{e}}{n - p - 1}}$ | `np.sqrt(np.sum(e**2) / (n - p - 1))` |
| **Parameter Covariance** | $\text{Var}(\hat{\beta}_j) = \frac{\hat{\sigma}^2}{\sum (x_j - \bar{x}_j)^2}\text{VIF}_j$ | $\widehat{\text{Var}}(\hat{\boldsymbol{\beta}}) = \hat{\sigma}^2 (\mathbf{X}^T\mathbf{X})^{-1}$ | `sigma_sq * np.linalg.inv(X.T @ X)` |
| **Student's t-Statistic** | $t_j = \hat{\beta}_j / \text{SE}(\hat{\beta}_j)$ | $t_j = \hat{\beta}_j / \sqrt{\hat{\sigma}^2 [(\mathbf{X}^T\mathbf{X})^{-1}]_{jj}}$ | `stats.t.sf(np.abs(t), df) * 2` |
| **Omnibus F-Statistic** | $F = \frac{(\text{TSS}-\text{RSS})/p}{\text{RSS}/(n-p-1)}$ | $F = \frac{\mathbf{y}^T(\mathbf{H} - \frac{1}{n}\mathbf{J})\mathbf{y} / p}{\mathbf{y}^T(\mathbf{I} - \mathbf{H})\mathbf{y} / (n - p - 1)}$ | `stats.f.sf(f_stat, p, n - p - 1)` |
| **Nested Partial F-Test** | $F = \frac{(\text{RSS}_R - \text{RSS}_U)/q}{\text{RSS}_U/(n - p_U - 1)}$ | Compares restricted and unrestricted spaces | `(rss_R - rss_U)/q / (rss_U / (n - p_U - 1))` |
| **Frisch-Waugh-Lovell** | $\tilde{\mathbf{y}} = \mathbf{M}_2 \mathbf{y}, \, \tilde{\mathbf{X}}_1 = \mathbf{M}_2 \mathbf{X}_1$ | $\hat{\boldsymbol{\beta}}_1 = (\tilde{\mathbf{X}}_1^T\tilde{\mathbf{X}}_1)^{-1}\tilde{\mathbf{X}}_1^T\tilde{\mathbf{y}}$ | Added-Variable residualized OLS |

---

### 24.2 Coefficient Interpretation Quick Reference

| Feature Type | Model Specification | Mathematical Interpretation of Slope $\hat{\beta}$ | Key Caveat / Baseline |
| :--- | :--- | :--- | :--- |
| **Continuous Regressor** | $\hat{y} = \dots + \beta_1 x_1 + \dots$ | Expected change in $y$ for a 1-unit increase in $x_1$, holding others fixed. | Does not imply causal physical intervention. |
| **Standardized Regressor** | $\hat{y} = \dots + \beta_1^* z_1 + \dots$ | Expected change in $y$ for a 1-standard-deviation increase in $x_1$. | Dependent on sample variance $s_{x_1}$. |
| **Binary Indicator** | $\hat{y} = \dots + \beta_k d_k + \dots$ | Expected difference in $y$ between group $d_k=1$ and group $d_k=0$. | Contrast against the omitted reference level. |
| **Categorical Dummy** | $\hat{y} = \dots + \beta_{\text{sub}} D_{\text{sub}} + \dots$ | Expected premium/discount relative to the omitted reference category. | Intercept absorbs the reference category. |
| **Continuous x Binary** | $\hat{y} = \dots + \beta_1 x_1 + \beta_3 (x_1 d) + \dots$ | Slope is $\beta_1$ when $d=0$; slope is $\beta_1 + \beta_3$ when $d=1$. | Retain both main effects (Hierarchical Rule). |
| **Continuous x Continuous** | $\hat{y} = \dots + \beta_1 x_1 + \beta_3 (x_1 x_2) + \dots$ | Slope of $x_1$ is dynamic: $\beta_1 + \beta_3 x_2$. | $\beta_1$ is slope strictly when $x_2 = 0$. |
| **Mean-Centered Quadratic** | $\hat{y} = \dots + \beta_1 \tilde{x} + \beta_2 \tilde{x}^2 + \dots$ | $\beta_1$ is slope at sample mean; $\beta_2$ is curvature rate. | Centering breaks extreme structural collinearity. |

---

### 24.3 Multicollinearity Troubleshooting Guide

```
+---------------------------------------------------------------------------------------------------+
| SYMPTOM                            | ROOT CAUSE                     | REMEDY                      |
+------------------------------------+--------------------------------+-----------------------------+
| VIF > 10, high p-values, high R^2  | Correlated numerical features  | Ridge regression / Prune    |
| LinAlgError: Singular Matrix       | Dummy-variable trap / Redundant| Use drop_first=True / Drop  |
| Raw x and x^2 have r > 0.95        | Positive variable polynomial   | Mean-center x before square |
| Individual t-tests insignificant   | Shared covariance among features| Nested partial F-test       |
| Severe coefficient flip in bootstrap| Ill-conditioned Gram matrix    | L2 Ridge shrinkage (alpha)  |
+---------------------------------------------------------------------------------------------------+
```

---

### 24.4 Ten Foundational Lessons for Senior Practitioners

1. **Multiple Regression Slopes are Conditional Partial Derivatives**: $\hat{\beta}_j = \frac{\partial \mathbb{E}[y \mid \mathbf{x}]}{\partial x_j}$. They measure unique variation net of other covariates, not total bivariate correlation.
2. **The Dummy Variable Trap is Fatal in Unconstrained OLS**: Retain exactly $K-1$ dummy indicators when an intercept is included. In production pipelines, deploy `OneHotEncoder(handle_unknown='ignore')`.
3. **Respect the Hierarchical Modeling Rule**: Never include an interaction term $x_1 x_2$ without retaining both main effects $x_1$ and $x_2$.
4. **Mean-Center Predictors Before Polynomial Expansion**: Centering breaks the mechanical correlation between $x$ and $x^2$, preserving numerical stability.
5. **Multicollinearity Destroys Attribution, Not Prediction**: VIF inflates parameter standard errors, but out-of-sample predictions remain accurate under stable covariance distributions.
6. **Omitted Variable Bias Requires Two Conditions**: $\text{OVB} = \beta_2 \frac{\text{Cov}(x_1, x_2)}{\text{Var}(x_1)}$. Omitting an irrelevant variable merely wastes a degree of freedom; omitting a true confounder causes permanent bias.
7. **Statistical Significance is Not Practical Importance**: In large samples, trivial penny-level effects achieve $p < 0.0001$. Always evaluate economic effect size and confidence interval bounds.
8. **In-Sample $R^2$ Always Increases with Added Complexity**: Use held-out cross-validation or nested partial $F$-tests to benchmark model architectures.
9. **Deploy MacKinnon-White HC3 for Robust Inference**: Robust standard errors adjust confidence intervals and $p$-values without altering OLS point estimates.
10. **Quarantine the Final Test Partition**: Preprocessing transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) must be fitted strictly inside training pipelines.

---

### 24.5 Preview of Week 9 Day 63
Tomorrow, in **Week 9 Day 63: Regression Evaluation, Residual Analysis, and Model Validation in Depth**, we take a deep dive into evaluation diagnostics and validation design:
- **Deconstructing Prediction Loss**: MAE vs MSE vs Huber loss surfaces, loss sensitivity, and asymmetry in financial risk.
- **Deep Residual Pattern Recognition**: Detecting autoregressive temporal persistence, spatial autocorrelation, heteroscedastic clusters, and structural breaks.
- **Validation Architectures**: Stratified continuous binning, GroupKFold across temporal clusters, and Purged Time-Series cross-validation.
- **Learning Curves & Empirical Sample Complexity**: Diagnosing bias-variance saturation limits as sample size scales.
- **Prediction Intervals vs Confidence Bands**: Constructing valid non-parametric Conformal Prediction intervals with exact finite-sample coverage.

Prepare for another rigorous day of mathematics, clean code, and production machine learning!"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part15_cheat_sheets_and_preview.py generated {len(c)} cells successfully.")
