"""
part07_diagnostics_and_partial_regression.py
Chapters 13 & 14 for Week 9 Day 62:
- Chapter 13: Residual Diagnostics for Multiple Regression (Dedicated Figures)
- Chapter 14: Partial Relationships, Added-Variable Plots, and the Frisch-Waugh-Lovell (FWL) Theorem
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 13 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 13: Residual Diagnostics for Multiple Regression

### 13.1 Visual Diagnostic Methodology
Residual diagnostics evaluate whether the empirical residuals $e_i = y_i - \hat{y}_i$ conform to the classical Gauss-Markov conditions.

In multiple regression, residuals must be evaluated across multiple dimensions:
1. **Against Fitted Values ($\hat{y}$)**: Detects global functional misspecification and variance non-constancy.
2. **Against Individual Covariates ($x_j$)**: Detects feature-specific non-linearities (e.g., omitted quadratic terms in a single variable).
3. **Quantile-Quantile (Q-Q) Projection**: Evaluates distributional tail thickness and kurtosis.
4. **Scale-Location ($\sqrt{|\text{std res}|}$ vs $\hat{y}$)**: Isolates pure heteroscedasticity independent of residual sign.

*Publication Styling: Each diagnostic visualization is rendered in a dedicated figure using default aesthetics without artificial style overrides.*"""))

    # -------------------------------------------------------------------------
    # CHAPTER 13 CODE CELLS (FIGURES 4 TO 9)
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 13: Compute Full Model Residuals and Diagnostics
y_pred_mU = m_U.predict(X_U)
resids_mU = y_target.values - y_pred_mU

# Standardized residuals: e_i / (sigma_hat * sqrt(1 - h_ii))
# Using QR decomposition for leverage h_ii
X_des_mU = np.column_stack([np.ones(len(X_U)), X_U.values])
Q_mU, _ = np.linalg.qr(X_des_mU)
leverage_mU = np.sum(Q_mU ** 2, axis=1)

dof_mU = len(y_target) - X_U.shape[1] - 1
sigma_hat_mU = np.sqrt(np.sum(resids_mU ** 2) / dof_mU)
std_resids_mU = resids_mU / (sigma_hat_mU * np.sqrt(np.maximum(1.0 - leverage_mU, 1e-6)))

print("Residual Distribution Characteristics:")
print(f"  Residual Mean           : ${np.mean(resids_mU):.4f} (Unbiased)")
print(f"  Residual Std Deviation  : ${sigma_hat_mU:,.2f} (True DGP sigma = $26,000)")
print(f"  Skewness                : {stats.skew(resids_mU):.4f}")
print(f"  Kurtosis (Excess)       : {stats.kurtosis(resids_mU):.4f}")
"""))

    cells.append(("code", """# Figure 4: Residuals vs Fitted Values
plt.figure(figsize=(8, 5))
plt.scatter(y_pred_mU, resids_mU, alpha=0.35)
plt.axhline(0, linestyle="--")
plt.title("Figure 4: Residuals vs. Fitted Values (Evaluating Linearity and Homoscedasticity)")
plt.xlabel("Fitted Values $\\\\hat{y}$ ($)")
plt.ylabel("Residuals $e_i$ ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 5: Residuals vs Living Area
plt.figure(figsize=(8, 5))
plt.scatter(df_clean['area_sqft'], resids_mU, alpha=0.35)
plt.axhline(0, linestyle="--")
plt.title("Figure 5: Residuals vs. Living Area (Testing Single-Feature Linearity)")
plt.xlabel("Living Area (sq. ft.)")
plt.ylabel("Residuals ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 6: Empirical Residual Distribution Histogram
plt.figure(figsize=(8, 5))
plt.hist(resids_mU, bins=35, density=True, edgecolor='none')
r_grid = np.linspace(resids_mU.min(), resids_mU.max(), 200)
plt.plot(r_grid, stats.norm.pdf(r_grid, loc=0, scale=sigma_hat_mU), linewidth=2.0, label="Theoretical Gaussian PDF")
plt.title("Figure 6: Residual Distribution vs Normal Density")
plt.xlabel("Residual ($)")
plt.ylabel("Density")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 7: Normal Q-Q Plot
plt.figure(figsize=(8, 5))
(osm, osr), (slope_q, int_q, r_q) = stats.probplot(resids_mU, dist="norm")
plt.scatter(osm, osr, alpha=0.35, label="Residual Quantiles")
plt.plot(osm, slope_q * np.array(osm) + int_q, linewidth=2.0, label=f"Fit Line (R={r_q:.4f})")
plt.title("Figure 7: Normal Q-Q Plot (Quantile-Quantile)")
plt.xlabel("Theoretical Normal Quantiles")
plt.ylabel("Sample Residual Quantiles ($)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 8: Scale-Location Plot
sqrt_std_res = np.sqrt(np.abs(std_resids_mU))

plt.figure(figsize=(8, 5))
plt.scatter(y_pred_mU, sqrt_std_res, alpha=0.35)
sort_ord = np.argsort(y_pred_mU)
trend_smooth = pd.Series(sqrt_std_res[sort_ord]).rolling(window=120, min_periods=20).mean()
plt.plot(y_pred_mU[sort_ord], trend_smooth, linewidth=2.5, label="Smoothed Trend")
plt.title("Figure 8: Scale-Location Diagnostic (Evaluating Homoscedasticity)")
plt.xlabel("Fitted Values $\\\\hat{y}$ ($)")
plt.ylabel("$\\\\sqrt{|\\\\text{Standardized Residuals}|}$")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 9: Actual vs Predicted Calibration Line
plt.figure(figsize=(8, 5))
plt.scatter(y_pred_mU, y_target, alpha=0.35, label="Observed Properties")
min_val = min(y_pred_mU.min(), y_target.min())
max_val = max(y_pred_mU.max(), y_target.max())
plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=2.0, label="Ideal Calibration (y = y_hat)")
plt.title("Figure 9: Actual vs. Predicted Real Estate Valuations")
plt.xlabel("Predicted Price $\\\\hat{y}$ ($)")
plt.ylabel("Actual Price $y$ ($)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 14 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 14: Partial Relationships and Partial Regression

### 14.1 Visualizing Multiple Regression: The Frisch-Waugh-Lovell (FWL) Theorem
In simple regression, plotting $y$ vs $x$ is straightforward on a 2D Cartesian plane. But how do you visualize the partial relationship between $y$ and $x_j$ in a 14-dimensional multiple regression model?

The **Frisch-Waugh-Lovell (FWL) Theorem (1933)** provides the exact mathematical foundation for **Partial Regression Plots (Added-Variable Plots)**:

#### The Three-Step FWL Algorithm:
1. **Residualize the Target**: Regress $y$ on all predictors *except* $x_j$, obtaining residuals $\tilde{\mathbf{y}}_{(-j)}$. These residuals represent the variation in $y$ that cannot be explained by the other covariates.
2. **Residualize the Regressor**: Regress $x_j$ on all other predictors, obtaining residuals $\tilde{\mathbf{x}}_{j(-j)}$. These residuals represent the unique variation in $x_j$ orthogonal to all other covariates.
3. **Fit Univariate Regression**: Regress $\tilde{\mathbf{y}}_{(-j)}$ on $\tilde{\mathbf{x}}_{j(-j)}$:
   $$\tilde{\mathbf{y}}_{(-j)} = \gamma_1 \tilde{\mathbf{x}}_{j(-j)} + u$$

**The Fundamental Theorems of FWL**:
- The univariate slope $\hat{\gamma}_1$ **identically equals the multiple regression coefficient $\hat{\beta}_j$**!
- The residuals $u_i$ **identically equal the full multiple regression residuals $e_i$**!
- Outliers and high-leverage points in this 2D scatter plot correspond exactly to observations exerting leverage on $\hat{\beta}_j$ in the full multidimensional model.

Let us construct an added-variable plot for `area_sqft` from first principles and verify the FWL theorem."""))

    # -------------------------------------------------------------------------
    # CHAPTER 14 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 14: Partial Regression (Added-Variable Plot) via Frisch-Waugh-Lovell Engine
def compute_fwl_residuals(X_mat_df: pd.DataFrame, y_vec: pd.Series, focal_feature: str) -> Tuple[np.ndarray, np.ndarray, float]:
    \"\"\"
    Compute Frisch-Waugh-Lovell residualized vectors for a focal feature.
    Returns: (resid_x, resid_y, slope)
    \"\"\"
    other_features = [c for c in X_mat_df.columns if c != focal_feature]
    X_others = X_mat_df[other_features]
    x_focal = X_mat_df[focal_feature]

    # Step 1: Regress y on others
    m_y_on_others = LinearRegression().fit(X_others, y_vec)
    resid_y = y_vec.values - m_y_on_others.predict(X_others)

    # Step 2: Regress focal x on others
    m_x_on_others = LinearRegression().fit(X_others, x_focal)
    resid_x = x_focal.values - m_x_on_others.predict(X_others)

    # Step 3: Bivariate OLS of resid_y on resid_x
    fwl_slope = float(np.sum(resid_x * resid_y) / np.sum(resid_x ** 2))

    return resid_x, resid_y, fwl_slope

focal_col = 'area_sqft'
resid_x_area, resid_y_price, fwl_slope_area = compute_fwl_residuals(X_full_df, y_target, focal_col)

# Multiple regression full coefficient for comparison
full_col_idx = X_full_df.columns.get_loc(focal_col)
beta_full_area = float(m_U.coef_[full_col_idx])

print("Frisch-Waugh-Lovell (FWL) Verification:")
print(f"  Focal Predictor                        : {focal_col}")
print(f"  FWL Univariate Residualized Slope      : ${fwl_slope_area:10.4f} / sq.ft.")
print(f"  Full Multiple Regression Partial Slope : ${beta_full_area:10.4f} / sq.ft.")
print(f"  Absolute Discrepancy                   : {abs(fwl_slope_area - beta_full_area):.2e}")

assert np.isclose(fwl_slope_area, beta_full_area, atol=1e-6), "FWL Theorem verification failed!"
print("\\nVerification Passed: FWL residualized slope perfectly reproduces the full multiple regression parameter!")
"""))

    cells.append(("code", """# Figure 10: Partial Regression (Added-Variable) Plot for Living Area
plt.figure(figsize=(8, 5))
plt.scatter(resid_x_area, resid_y_price, alpha=0.35, label="Residualized Properties")
rx_grid = np.linspace(resid_x_area.min(), resid_x_area.max(), 200)
plt.plot(rx_grid, fwl_slope_area * rx_grid, linewidth=2.5, label=f"Partial Fit (Slope = ${fwl_slope_area:.2f}/sq.ft.)")
plt.title("Figure 10: Partial Regression Plot for Living Area (Frisch-Waugh-Lovell)")
plt.xlabel("Living Area Residuals $\\\\tilde{x}_{\\\\text{area}}$ (sq. ft. net of other features)")
plt.ylabel("Price Residuals $\\\\tilde{y}$ ($ net of other features)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part07_diagnostics_and_partial_regression.py generated {len(c)} cells successfully.")
