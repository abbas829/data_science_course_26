"""
part07_multicollinearity_and_influence.py
Chapters 12 & 13 for Week 9 Day 61:
- Chapter 12: Multicollinearity: Mechanisms, VIF Calculations, and Remedies
- Chapter 13: Outliers, Leverage, and Influence (Hat Matrix, Cook's Distance, Sensitivity Analysis)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 12 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 12: Multicollinearity

### 12.1 The Phenomenon of Multicollinearity
In multiple regression, multicollinearity arises when two or more predictor variables are highly linearly correlated with each other.

To understand its mathematical impact, recall the covariance matrix of the OLS estimator:
$$\\text{Var}(\\hat{\\boldsymbol{\\beta}} \\mid \\mathbf{X}) = \\sigma^2 (\\mathbf{X}^T\\mathbf{X})^{-1}$$

For any specific coefficient $\\hat{\\beta}_j$, its sampling variance can be algebraically decomposed as:
$$\\text{Var}(\\hat{\\beta}_j) = \\frac{\\sigma^2}{\\sum_{i=1}^n (x_{ij} - \\bar{x}_j)^2} \\times \\frac{1}{1 - R_j^2}$$
where $R_j^2$ is the coefficient of determination obtained from regressing predictor $x_j$ onto all remaining $p-1$ predictors.

The second factor is defined as the **Variance Inflation Factor (VIF)**:
$$\\text{VIF}_j = \\frac{1}{1 - R_j^2}$$

---

### 12.2 What VIF Values Mean
- $\\text{VIF}_j = 1.0$ ($R_j^2 = 0$): Predictor $x_j$ is completely orthogonal to all other regressors. Minimum possible variance.
- $\\text{VIF}_j = 5.0$ ($R_j^2 = 0.80$): The variance of $\\hat{\\beta}_j$ is five times larger than it would be under orthogonality; standard errors are inflated by $\\sqrt{5} \\approx 2.24$.
- $\\text{VIF}_j = 10.0$ ($R_j^2 = 0.90$): Severe multicollinearity. Standard errors are inflated by $\\sqrt{10} \\approx 3.16$.
- $\\text{VIF}_j \\to \\infty$ ($R_j^2 \\to 1.0$): Perfect collinearity; the matrix is singular and $\\hat{\\beta}_j$ cannot be uniquely estimated.

> **Crucial Rule-of-Thumb Warning**: VIF thresholds like $5$ or $10$ are arbitrary rules of thumb, not natural laws. A model with high VIF can still produce highly accurate predictions.

---

### 12.3 Prediction vs. Statistical Inference under Multicollinearity
A critical conceptual insight is the differing impact of multicollinearity on inference versus prediction:
1. **Impact on Statistical Inference (Severe Damage)**:
   - Inflates standard errors, resulting in artificially wide confidence intervals and high $p$-values.
   - Individual coefficients become unstable, often swinging wildly in magnitude or flipping signs upon adding or dropping a single observation.
   - You cannot reliably determine which specific regressor is driving the outcome.
2. **Impact on Predictive Performance (Often Benign)**:
   - As long as the future test data follows the same joint covariance structure among predictors as the training set, the overall prediction $\\hat{y} = \\mathbf{x}^T\\hat{\\boldsymbol{\\beta}}$ remains stable, consistent, and accurate!"""))

    # -------------------------------------------------------------------------
    # CHAPTER 12 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 12: Computing Variance Inflation Factors (VIF) from Scratch
def calculate_vif_dataframe(df_features: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Compute Variance Inflation Factor (VIF) for each column in a DataFrame from scratch.
    
    Formula: VIF_j = 1 / (1 - R_j^2)
    where R_j^2 is the R-squared from regressing feature j on all other features.
    \"\"\"
    cols = df_features.columns.tolist()
    vif_records = []

    for target_col in cols:
        other_cols = [c for c in cols if c != target_col]
        X_other = df_features[other_cols].values
        y_target = df_features[target_col].values

        # Fit auxiliary OLS regression
        reg_aux = LinearRegression(fit_intercept=True)
        reg_aux.fit(X_other, y_target)
        r2_j = reg_aux.score(X_other, y_target)

        # Avoid division by zero in perfect collinearity
        if np.isclose(r2_j, 1.0):
            vif_val = float('inf')
        else:
            vif_val = 1.0 / (1.0 - r2_j)

        vif_records.append({
            'Feature': target_col,
            'Auxiliary R2': r2_j,
            'VIF': vif_val,
            'SE Inflation Factor': np.sqrt(vif_val) if not np.isinf(vif_val) else float('inf')
        })

    return pd.DataFrame(vif_records)

df_vif = calculate_vif_dataframe(df_housing[feature_cols])
print("Variance Inflation Factors (Clean Synthetic Real Estate Data):")
print(df_vif.round(3).to_string(index=False))

# Calculate Condition Number of design matrix
X_des = np.column_stack([np.ones(len(X_raw)), X_raw])
cond_num = np.linalg.cond(X_des)
print(f"\\nCondition Number of Design Matrix kappa(X): {cond_num:,.2f}")
"""))

    cells.append(("code", """# Inducing Severe Multicollinearity Experiment
# Introduce two near-duplicate features: 'area_sqm' and 'living_space_index'
df_collinear = df_housing[feature_cols].copy()
df_collinear['area_sqm'] = df_collinear['area_sqft'] * 0.092903 + rng.normal(0, 0.05, size=n_samples)
df_collinear['living_space_idx'] = df_collinear['area_sqft'] * 1.5 + df_collinear['bedrooms'] * 200.0 + rng.normal(0, 1.0, size=n_samples)

df_vif_inflated = calculate_vif_dataframe(df_collinear)
print("VIF Table with Induced Multicollinear Features:")
print(df_vif_inflated.round(2).to_string(index=False))

# Condition number of collinear matrix
X_coll_des = np.column_stack([np.ones(len(df_collinear)), df_collinear.values])
cond_num_coll = np.linalg.cond(X_coll_des)
print(f"\\nCondition Number After Collinearity kappa(X): {cond_num_coll:,.2f} (Massive ill-conditioning!)")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 13 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 13: Outliers, Leverage, and Influence

### 13.1 Distinguishing Outliers, Leverage, and Influential Points
In linear regression diagnostics, precision in vocabulary is essential:
1. **Outlier in the Response ($y$)**: An observation with an unusually large residual $|e_i|$. The model fails to predict it well, but it does not necessarily tilt the regression hyperplane if its predictor values are near the center.
2. **High Leverage Point ($x$)**: An observation possessing extreme or unusual predictor coordinates $\\mathbf{x}_i$, situated far from the data centroid.
   - Leverage is determined solely by the **Hat Matrix $\\mathbf{H}$**:
     $$\\hat{\\mathbf{y}} = \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y} = \\mathbf{H}\\mathbf{y}$$
   - The diagonal element $h_{ii}$ is the leverage of observation $i$, representing $\\frac{\\partial \\hat{y}_i}{\\partial y_i}$.
   - Properties: $0 \\le h_{ii} \\le 1$ and $\\sum_{i=1}^n h_{ii} = p + 1$. The average leverage is $\\bar{h} = \\frac{p+1}{n}$. A point is flagged as high leverage if $h_{ii} > 2\\bar{h}$ or $3\\bar{h}$.
3. **Influential Observation**: A data point that simultaneously has **both** high leverage and a large residual, exerting profound pull on the parameter estimates.
   $$\\text{Influence} = \\text{Leverage} \\times \\text{Discrepancy (Outlyingness)}$$

```
                   y
                   |          * Outlier (High residual, Low leverage)
                   |
                   |               * Influential Point (High leverage + High residual)
                   |             /
                   |  *  *  *   /
                   | *  *  * * /  <-- Line tilted toward influential point
                   |*  *  *   /
                   +----------------------- x
                              * High Leverage Point (On regression line; does not distort slope)
```

---

### 13.2 Studentized Residuals and Cook's Distance
- **Internally Studentized Residual ($r_i$)**:
  $$r_i = \\frac{e_i}{\\hat{\\sigma} \\sqrt{1 - h_{ii}}}$$
  Divides the raw residual by its exact individual standard deviation $\\text{SD}(e_i) = \\hat{\\sigma} \\sqrt{1 - h_{ii}}$.
- **Cook's Distance ($D_i$)**:
  Measures the aggregate shift in all $n$ fitted values when observation $i$ is deleted from the training set:
  $$D_i = \\frac{\\sum_{j=1}^n (\\hat{y}_j - \\hat{y}_{j(i)})^2}{(p + 1)\\hat{\\sigma}^2} = \\frac{r_i^2}{p + 1} \\left( \\frac{h_{ii}}{1 - h_{ii}} \\right)$$
  - Observations with $D_i > \\frac{4}{n}$ or $D_i > 1.0$ warrant immediate domain investigation."""))

    # -------------------------------------------------------------------------
    # CHAPTER 13 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 13: Computing Leverage and Cook's Distance from Scratch
def compute_influence_diagnostics(X_mat: np.ndarray, y_vec: np.ndarray) -> pd.DataFrame:
    \"\"\"
    Compute Hat matrix diagonals (leverage), studentized residuals, and Cook's distance.
    \"\"\"
    n, p = X_mat.shape
    # Add intercept column
    X_design = np.column_stack([np.ones(n), X_mat])
    k = p + 1  # number of parameters

    # Hat Matrix diagonals: h_ii = x_i (X^T X)^{-1} x_i^T
    # Using stable SVD / QR: Q from QR decomposition satisfies H = Q Q^T, so h_ii = sum(Q^2, axis=1)
    Q, _ = np.linalg.qr(X_design)
    leverage = np.sum(Q ** 2, axis=1)

    # Fitted values and residuals
    beta_sol, _, _, _ = np.linalg.lstsq(X_design, y_vec, rcond=None)
    y_pred = X_design @ beta_sol
    residuals = y_vec - y_pred

    # Residual variance estimate
    dof = n - k
    sigma_sq = np.sum(residuals ** 2) / dof

    # Studentized residuals
    studentized_res = residuals / (np.sqrt(sigma_sq * (1.0 - leverage)))

    # Cook's Distance: (r_i^2 / k) * (h_ii / (1 - h_ii))
    cooks_d = (studentized_res ** 2 / k) * (leverage / (1.0 - leverage))

    return pd.DataFrame({
        'Residual': residuals,
        'Leverage': leverage,
        'Studentized_Residual': studentized_res,
        'Cooks_Distance': cooks_d
    })

df_influence = compute_influence_diagnostics(X_raw, y_raw)
k_params = len(feature_cols) + 1
leverage_threshold = 2.0 * k_params / n_obs
cooks_threshold = 4.0 / n_obs

print("Influence Diagnostics Summary (Synthetic Dataset):")
print(f"Average Leverage (k/n)       : {k_params / n_obs:.4f}")
print(f"Leverage Cutoff (2*k/n)      : {leverage_threshold:.4f}")
print(f"Cook's Distance Cutoff (4/n) : {cooks_threshold:.4f}")
print(f"High Leverage Points Count   : {np.sum(df_influence['Leverage'] > leverage_threshold)}")
print(f"Influential Points Count     : {np.sum(df_influence['Cooks_Distance'] > cooks_threshold)}")
"""))

    cells.append(("code", """# Sensitivity Analysis: Demonstrating the Impact of an Influential Observation
# Create a small dataset of 25 points
x_small = np.linspace(10, 50, 25)
y_small = 100.0 + 3.0 * x_small + rng.normal(0, 10, size=25)

# Fit baseline model without outlier
b1_clean, b0_clean = np.polyfit(x_small, y_small, 1)

# Introduce a severe influential outlier at an extreme leverage point (x=55, y=50 instead of ~265)
x_corrupt = np.append(x_small, [55.0])
y_corrupt = np.append(y_small, [50.0])  # Severely depressed price at extreme area!

b1_corrupt, b0_corrupt = np.polyfit(x_corrupt, y_corrupt, 1)

print("Sensitivity Analysis: Clean vs Corrupted Fit:")
print(f"Clean Data Fit    : y = {b0_clean:6.2f} + {b1_clean:5.2f} * x")
print(f"Corrupted Data Fit: y = {b0_corrupt:6.2f} + {b1_corrupt:5.2f} * x")
print(f"Slope Shift       : {b1_corrupt - b1_clean:+.2f} ({((b1_corrupt - b1_clean)/b1_clean)*100:+.1f}%)")
"""))

    cells.append(("code", """# Figure 14: Sensitivity Comparison - Clean Fit vs Influential Point Fit
x_line = np.linspace(8, 58, 200)

plt.figure(figsize=(8, 5))
plt.scatter(x_small, y_small, label="Legitimate Observations")
plt.scatter([55.0], [50.0], s=120, marker="x", label="Deliberate Influential Outlier (x=55, y=50)")
plt.plot(x_line, b0_clean + b1_clean * x_line, label=f"Clean Fit (Slope = {b1_clean:.2f})")
plt.plot(x_line, b0_corrupt + b1_corrupt * x_line, linestyle="--", label=f"Tilted Fit with Outlier (Slope = {b1_corrupt:.2f})")
plt.title("Figure 14: Sensitivity Analysis: Distortion Caused by a Single Influential Observation")
plt.xlabel("Predictor x")
plt.ylabel("Outcome y")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 15: Cook's Distance Stem Plot
df_small_inf = compute_influence_diagnostics(x_corrupt.reshape(-1, 1), y_corrupt)

plt.figure(figsize=(8, 5))
plt.stem(range(len(x_corrupt)), df_small_inf['Cooks_Distance'])
plt.axhline(4.0 / len(x_corrupt), linestyle="--", label=f"Threshold (4/n = {4.0/len(x_corrupt):.3f})")
plt.title("Figure 15: Cook's Distance Stem Plot Identifying the Influential Observation")
plt.xlabel("Observation Index")
plt.ylabel("Cook's Distance $D_i$")
plt.legend()
plt.grid(True)
plt.show()

print(f"Outlier Cook's Distance: {df_small_inf['Cooks_Distance'].iloc[-1]:.3f} (Massively exceeds threshold!)")
"""))

    cells.append(("markdown", """### 13.3 Best Practices: Why Never Automatically Delete Outliers
When diagnostic tools flag an observation with extreme Cook's distance, novice practitioners often reflexively drop the record. 

In professional machine learning and empirical research, **automatic outlier deletion is a severe flaw**:
1. **Valid Rare Phenomena**: In financial fraud, rare extreme transactions are precisely the phenomenon of interest. Deleting them blinds your model to critical edge cases.
2. **Model Misspecification Indicator**: Often, an apparent outlier is not "bad data", but a signal that the underlying model requires a logarithmic transformation or polynomial feature.
3. **Data Integrity Audit**: When an outlier is identified, first verify data provenance:
   - Was it a clerical entry error (e.g., area recorded as $30{,}000$ instead of $3{,}000$)? If verifiable, correct or document it.
   - Is it a legitimate extreme event? Retain it and utilize **robust estimation** (Huber loss, RANSAC) or report sensitivity analyses comparing results with and without the point."""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part07_multicollinearity_and_influence.py generated {len(c)} cells successfully.")
