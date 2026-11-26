"""
part06_diagnostics_and_tests.py
Chapters 10 & 11 for Week 9 Day 61:
- Chapter 10: Residual Diagnostics and Visualizations (6 Dedicated Figures)
- Chapter 11: Statistical Tests for Regression Diagnostics
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 10 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 10: Residual Diagnostics and Visualization

### 10.1 The Diagnostic Power of Residuals
Residuals represent the empirical realization of what the model failed to capture:
$$e_i = y_i - \\hat{y}_i$$

If all Gauss-Markov assumptions hold, the true disturbances $\\varepsilon_i$ are independent, homoscedastic white noise. Consequently, the empirical residuals $e_i$ should exhibit:
1. An unconditional mean of zero: $\\frac{1}{n}\\sum e_i = 0$ (enforced mechanically by the intercept).
2. Uniform vertical scatter around zero across all ranges of fitted values $\\hat{y}$.
3. No discernible patterns, systematic curvature, or expanding/contracting envelopes.
4. Approximate symmetry and bell-shaped quantile alignment.

We generate six dedicated diagnostic charts to inspect model behavior thoroughly.
*Standards notice: Each visualization is generated in its own figure without explicit color or style overrides.*"""))

    # -------------------------------------------------------------------------
    # CHAPTER 10 CODE CELLS (6 FIGURES)
    # -------------------------------------------------------------------------
    cells.append(("code", """# Compute residuals and standardized residuals for the full multiple model
y_pred_full = ols_full.predict(X_raw)
residuals_full = y_raw - y_pred_full

# Standardized residuals: e_i / sigma_hat
residual_std = np.std(residuals_full, ddof=len(feature_cols) + 1)
standardized_residuals = residuals_full / residual_std

print("Residual Summary Statistics:")
print(f"Mean Residual           : {np.mean(residuals_full):.4f} (Machine zero)")
print(f"Residual Std Deviation  : ${residual_std:,.2f}")
print(f"Min Residual            : ${np.min(residuals_full):,.2f}")
print(f"Max Residual            : ${np.max(residuals_full):,.2f}")
"""))

    cells.append(("code", """# Figure 8: Residuals vs Fitted Values
plt.figure(figsize=(8, 5))
plt.scatter(y_pred_full, residuals_full, alpha=0.5)
plt.axhline(0, linestyle="--")
plt.title("Figure 8: Residuals vs. Fitted Values (Testing Linearity and Homoscedasticity)")
plt.xlabel("Fitted Values $\\\\hat{y}$ ($)")
plt.ylabel("Residuals $e_i$ ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 9: Residual Distribution Histogram
plt.figure(figsize=(8, 5))
plt.hist(residuals_full, bins=35, edgecolor="none", density=True)
# Overlay normal reference PDF
res_grid = np.linspace(residuals_full.min(), residuals_full.max(), 200)
pdf_grid = stats.norm.pdf(res_grid, loc=0, scale=residual_std)
plt.plot(res_grid, pdf_grid, linewidth=2.0, label="Theoretical Normal PDF")
plt.title("Figure 9: Empirical Residual Distribution vs Normal Density")
plt.xlabel("Residual ($)")
plt.ylabel("Density")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 10: Normal Q-Q Plot
plt.figure(figsize=(8, 5))
# Compute theoretical vs sample quantiles
(osm, osr), (slope_qq, intercept_qq, r_qq) = stats.probplot(residuals_full, dist="norm")
plt.scatter(osm, osr, alpha=0.5, label="Residual Quantiles")
plt.plot(osm, slope_qq * np.array(osm) + intercept_qq, linewidth=2.0, label=f"Ref Line (R={r_qq:.4f})")
plt.title("Figure 10: Normal Q-Q Plot (Quantile-Quantile)")
plt.xlabel("Theoretical Normal Quantiles")
plt.ylabel("Ordered Standardized Residuals")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 11: Actual vs Predicted Calibration Line
plt.figure(figsize=(8, 5))
plt.scatter(y_pred_full, y_raw, alpha=0.5, label="Observed Samples")
lim_min = min(y_pred_full.min(), y_raw.min())
lim_max = max(y_pred_full.max(), y_raw.max())
plt.plot([lim_min, lim_max], [lim_min, lim_max], linestyle="--", linewidth=2.0, label="Perfect Calibration (y = y_hat)")
plt.title("Figure 11: Actual vs. Predicted Target Values")
plt.xlabel("Predicted Price $\\\\hat{y}$ ($)")
plt.ylabel("Actual Price $y$ ($)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 12: Residuals vs Selected Predictor (Living Area)
plt.figure(figsize=(8, 5))
plt.scatter(df_housing['area_sqft'], residuals_full, alpha=0.5)
plt.axhline(0, linestyle="--")
plt.title("Figure 12: Residuals vs. Predictor 'area_sqft' (Testing Predictor Exogeneity)")
plt.xlabel("Living Area (sq. ft.)")
plt.ylabel("Residuals ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 13: Scale-Location Plot
sqrt_abs_std_res = np.sqrt(np.abs(standardized_residuals))

plt.figure(figsize=(8, 5))
plt.scatter(y_pred_full, sqrt_abs_std_res, alpha=0.5)
# Compute smoothed rolling median to inspect variance trend
sorted_idx = np.argsort(y_pred_full)
trend_y = pd.Series(sqrt_abs_std_res[sorted_idx]).rolling(window=100, min_periods=20).mean()
plt.plot(y_pred_full[sorted_idx], trend_y, linewidth=2.5, label="Smoothed Trend")
plt.title("Figure 13: Scale-Location Diagnostic (Testing Homoscedasticity)")
plt.xlabel("Fitted Values $\\\\hat{y}$ ($)")
plt.ylabel("$\\\\sqrt{|\\\\text{Standardized Residuals}|}$")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("markdown", """### 10.2 Diagnostic Pattern Recognition Guide

| Visual Pattern in Residual Plot | Mathematical Symptom | Primary Diagnostic Implication | Corrective Engineering Action |
| :--- | :--- | :--- | :--- |
| **Parabolic / U-shaped curve** | $\\mathbb{E}[e \\mid X] \\neq 0$ | Non-linear relationship (omitted power of $x$) | Add polynomial feature $x^2$ or spline term |
| **Funnel / Fan opening right** | $\\text{Var}(e \\mid \\hat{y})$ grows with $\\hat{y}$ | Heteroscedasticity (variance scales with magnitude) | Log-transform target $\\log(y)$, or deploy White HC3 / WLS |
| **Heavy S-curve on Q-Q ends** | Kurtosis $> 3$ | Heavy-tailed / leptokurtic error distribution | Use robust regression (Huber/RANSAC) or bootstrap inference |
| **Isolated remote points** | $|e_i| > 3.5\\sigma$ | Extreme outliers or data entry transcription errors | Audit data provenance; inspect leverage and Cook's distance |
| **Systematic cycles / waves** | $\\text{Cov}(e_i, e_{i-1}) > 0$ | Autocorrelation in ordered observations | Add autoregressive terms; use Newey-West HAC errors |

> **Diagnostic Caveat**: Plots provide diagnostic *signals*, not mathematical proofs. In finite samples, sampling noise can mimic minor patterns. Always combine visual inspection with formal statistical hypothesis testing and domain knowledge."""))

    # -------------------------------------------------------------------------
    # CHAPTER 11 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 11: Statistical Tests for Regression Diagnostics

### 11.1 Formal Hypothesis Testing Frameworks
Visual inspection must be paired with rigorous hypothesis testing. We examine four critical econometric tests:

1. **Breusch-Pagan Test for Heteroscedasticity**:
   - Null Hypothesis $H_0$: Error variance is homoscedastic (constant across observations): $\\sigma_i^2 = \\sigma^2$.
   - Alternative Hypothesis $H_1$: Error variance depends linearly on the predictors: $\\sigma_i^2 = h(\\mathbf{z}_i^T\\boldsymbol{\\alpha})$.
   - Test Mechanism: Regress squared residuals $e_i^2$ on the predictors $\\mathbf{X}$ and test whether the regression $R^2$ is significantly greater than zero via Lagrange Multiplier statistic $\\text{LM} = n R^2 \\sim \\chi^2(p)$.
2. **Durbin-Watson Test for Serial Correlation**:
   - Statistic: $d = \\frac{\\sum_{i=2}^n (e_i - e_{i-1})^2}{\\sum_{i=1}^n e_i^2} \\approx 2(1 - r_1)$.
   - Interpretation: $d \\approx 2.0$ indicates zero first-order autocorrelation. $d < 1.5$ signals positive autocorrelation; $d > 2.5$ signals negative autocorrelation.
   - *Crucial Assumption*: Requires observations to have a meaningful consecutive physical sequence (e.g., chronological time).
3. **Jarque-Bera Test for Error Normality**:
   - Null Hypothesis $H_0$: Skewness is $0$ and excess kurtosis is $0$ (Gaussian distribution).
   - Statistic: $\\text{JB} = \\frac{n}{6}\\left(S^2 + \\frac{(K - 3)^2}{4}\\right) \\sim \\chi^2(2)$.
4. **Ramsey RESET Test for Functional Form Misspecification**:
   - Null Hypothesis $H_0$: The linear model specification is correct.
   - Mechanism: Re-fits the model augmenting features with powers of predictions $(\\hat{y}^2, \\hat{y}^3)$ and conducts an $F$-test on whether their coefficients are zero."""))

    # -------------------------------------------------------------------------
    # CHAPTER 11 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 11: Statistical Hypothesis Testing for Diagnostics
def run_regression_diagnostics(X_mat: np.ndarray, y_vec: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
    \"\"\"
    Run formal statistical diagnostic tests on linear regression residuals.
    Uses statsmodels if available, with robust NumPy fallbacks.
    \"\"\"
    n_samples, n_feats = X_mat.shape
    results: Dict[str, Any] = {}

    if HAS_STATSMODELS:
        # Construct statsmodels OLS model
        X_sm = sm.add_constant(X_mat)
        sm_model = sm.OLS(y_vec, X_sm).fit()
        resids = sm_model.resid
        fitted = sm_model.fittedvalues

        # 1. Breusch-Pagan Test
        bp_test = het_breuschpagan(resids, sm_model.model.exog)
        results['Breusch-Pagan'] = {
            'LM Statistic': float(bp_test[0]),
            'LM p-value': float(bp_test[1]),
            'F Statistic': float(bp_test[2]),
            'F p-value': float(bp_test[3]),
            'H0_Homoscedastic': bp_test[1] > 0.05
        }

        # 2. Durbin-Watson Statistic
        dw_stat = float(durbin_watson(resids))
        results['Durbin-Watson'] = {
            'Statistic': dw_stat,
            'Interpretation': 'No autocorrelation' if 1.7 < dw_stat < 2.3 else 'Possible autocorrelation'
        }

        # 3. Jarque-Bera Normality Test
        jb_stat, jb_p, skew, kurt = sm.stats.stattools.jarque_bera(resids)
        results['Jarque-Bera'] = {
            'Statistic': float(jb_stat),
            'p-value': float(jb_p),
            'Skewness': float(skew),
            'Kurtosis': float(kurt),
            'H0_Normal': float(jb_p) > 0.05
        }
    else:
        # Pure NumPy/SciPy fallback
        beta_sol, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(n_samples), X_mat]), y_vec, rcond=None)
        fitted = np.column_stack([np.ones(n_samples), X_mat]) @ beta_sol
        resids = y_vec - fitted

        # Durbin-Watson fallback
        dw_stat = float(np.sum(np.diff(resids) ** 2) / np.sum(resids ** 2))
        results['Durbin-Watson'] = {
            'Statistic': dw_stat,
            'Interpretation': 'No autocorrelation' if 1.7 < dw_stat < 2.3 else 'Possible autocorrelation'
        }

        # Jarque-Bera fallback
        jb_stat, jb_p = stats.jarque_bera(resids)
        results['Jarque-Bera'] = {
            'Statistic': float(jb_stat),
            'p-value': float(jb_p),
            'H0_Normal': float(jb_p) > 0.05
        }

    return results

diagnostic_results = run_regression_diagnostics(X_raw, y_raw, feature_cols)
print("=== STATISTICAL REGRESSION DIAGNOSTICS REPORT ===")
for test_name, metrics in diagnostic_results.items():
    print(f"\\n--- {test_name} ---")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:18s}: {v:10.4f}")
        else:
            print(f"  {k:18s}: {v}")
"""))

    cells.append(("markdown", """### 11.2 Interpreting Statistical Diagnostic Test Outcomes

1. **The Fallacy of "Failing to Reject $H_0$ Means the Assumption is True"**:
   Failing to reject homoscedasticity ($p = 0.42$) means only that our sample does not provide sufficient evidence to detect variance non-constancy of the specific functional form tested. It does **not** prove true variance homogeneity.
2. **The "Large Sample Curse" in Normality Testing**:
   With $n = 100{,}000$, a Jarque-Bera test will reject normality ($p < 0.0001$) if skewness deviates by as little as $0.02$. In practical machine learning, tiny deviations from normality have zero negative impact on predictive performance or asymptotic standard errors. Always inspect Q-Q plots alongside $p$-values.
3. **Ordering Preconditions for Autocorrelation Tests**:
   Applying Durbin-Watson to randomly shuffled cross-sectional housing records tests only whether adjacent rows in the arbitrary CSV file correlate. Only apply serial correlation diagnostics when data has genuine temporal or spatial ordering."""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part06_diagnostics_and_tests.py generated {len(c)} cells successfully.")
