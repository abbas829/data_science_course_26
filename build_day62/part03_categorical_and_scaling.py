"""
part03_categorical_and_scaling.py
Chapters 5 & 6 for Week 9 Day 62:
- Chapter 5: Categorical Predictors, Reference Levels, and the Dummy-Variable Trap
- Chapter 6: Feature Standardization, Coefficient Comparability, and OLS Invariance
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 5 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 5: Categorical Predictors and Dummy Variables

### 5.1 Projecting Qualitative Attributes into Vector Space
Standard linear regression requires input features to be real-valued numerical vectors so that matrix operations ($\mathbf{X}^T\mathbf{X}$) can be computed. Qualitative features such as `neighborhood` or `property_type` have no inherent ordering or numerical scale.

To incorporate categorical factors without imposing arbitrary numerical distances (which integer encoding would mistakenly do), we map each discrete level onto a set of binary indicator variables (dummy variables):
$$D_{ik} = \begin{cases} 1 & \text{if observation } i \text{ belongs to category } k \\ 0 & \text{otherwise} \end{cases}$$

---

### 5.2 The Dummy-Variable Trap and Reference Categories
Consider a categorical factor with $K$ distinct levels (e.g., `neighborhood` with 4 levels: Downtown, Suburban, Waterfront, Rural).
If we include an explicit intercept column of ones $\mathbf{1}_n$ **and** create dummy indicators for all $K$ categories, we encounter exact linear dependence:
$$\sum_{k=1}^K D_{ik} = 1 = \mathbf{x}_{i0} \quad \forall i \in \{1, \dots, n\}$$

In matrix form:
$$\mathbf{D}_1 + \mathbf{D}_2 + \dots + \mathbf{D}_K = \mathbf{1}_n$$
The sum of the dummy columns is identical to the intercept column!
- **Consequence**: The design matrix $\mathbf{X}$ has rank at most $p$, not $p + 1$. The Grammian matrix $\mathbf{X}^T\mathbf{X}$ is singular ($\det(\mathbf{X}^T\mathbf{X}) = 0$), and unique OLS parameters cannot be identified.

#### The Solution: Drop One Reference Level ($K - 1$ Indicators)
To eliminate the singularity, we omit exactly one level, designated as the **reference category** (baseline level).
- The omitted category is absorbed into the intercept $\beta_0$.
- Each remaining dummy coefficient $\beta_k$ represents the **expected difference in the response between category $k$ and the reference category**, holding all other regressors constant.

Let us demonstrate the dummy-variable trap in NumPy/Pandas, fit an educational model with `drop_first=True`, and construct a production pipeline using scikit-learn's `OneHotEncoder(handle_unknown='ignore')`."""))

    # -------------------------------------------------------------------------
    # CHAPTER 5 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 5: Dummy Variable Trap Demonstration and Reference Coding
# 1. Inspect categorical features in clean complete data
df_clean = df_houses.dropna().copy()
print("Unique Category Distributions:")
print("  Neighborhood :", df_clean['neighborhood'].value_counts().to_dict())
print("  Property Type:", df_clean['property_type'].value_counts().to_dict())

# 2. Demonstration: The Dummy Variable Trap (K dummies + Intercept)
dummies_all = pd.get_dummies(df_clean['neighborhood'], drop_first=False, dtype=float)
X_trap = np.column_stack([np.ones(len(df_clean)), dummies_all.values])

print(f"\\nTrap Matrix Shape: {X_trap.shape} (1 intercept + 4 neighborhood dummies = 5 columns)")
trap_rank = np.linalg.matrix_rank(X_trap)
print(f"Matrix Column Rank : {trap_rank} (Rank deficient! 4 < 5)")

try:
    np.linalg.inv(X_trap.T @ X_trap)
    print("WARNING: inv() did not raise error!")
except np.linalg.LinAlgError as e:
    print(f"SUCCESSFUL DIAGNOSIS: np.linalg.inv raised LinAlgError: {e}")

# 3. Proper Reference Coding via drop_first=True
dummies_proper = pd.get_dummies(df_clean[['neighborhood', 'property_type']], drop_first=True, dtype=float)
print(f"\\nProper Dummies Columns (K-1 per factor):\\n  {dummies_proper.columns.tolist()}")
"""))

    cells.append(("code", """# Fitting OLS with Categorical Dummy Regressors
X_cat_model = pd.concat([df_clean[num_covariates], dummies_proper], axis=1)
y_cat_model = df_clean['price']

cat_ols = LinearRegression(fit_intercept=True)
cat_ols.fit(X_cat_model, y_cat_model)

df_cat_summary = pd.DataFrame({
    'Feature / Contrast': ['Intercept (Baseline)'] + X_cat_model.columns.tolist(),
    'Estimated Coef ($)': [cat_ols.intercept_] + list(cat_ols.coef_),
    'Reference Baseline': ['Downtown & Townhouse'] + ['Continuous'] * len(num_covariates) + ['vs Downtown'] * 3 + ['vs Townhouse'] * 2
})

print("Multiple Regression with Reference-Coded Categorical Dummies:")
print(df_cat_summary.round(2).to_string(index=False))
"""))

    cells.append(("markdown", r"""### 5.3 Production Handling of Unseen Categories

In production machine learning systems, new data incoming at inference time may contain categories never observed during training (e.g., a new neighborhood `'HistoricDistrict'`).
- If using `drop_first=True`, an unseen category cannot be represented, causing downstream dimension mismatch crashes.
- In scikit-learn, setting **`OneHotEncoder(handle_unknown='ignore', drop='first')`** or **`OneHotEncoder(handle_unknown='ignore')`** with a regularized or unconstrained pipeline resolves this: when an unseen category is encountered, all dummy indicator columns are set to zero ($[0, 0, \dots, 0]$).
- In effect, the model defensively assigns the record to the reference baseline rather than crashing the production service!"""))

    # -------------------------------------------------------------------------
    # CHAPTER 6 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 6: Scaling and Coefficient Comparability

### 6.1 Original Physical Units vs. Standardized Coefficients
In multiple regression with raw features, each coefficient reflects its specific measurement scale:
- $\hat{\beta}_{\text{area}} \approx \$160$ per square foot.
- $\hat{\beta}_{\text{age}} \approx -\$1{,}000$ per year.
- $\hat{\beta}_{\text{lot}} \approx \$3.20$ per square foot.

A novice mistake is to glance at the magnitudes and conclude that `house_age` ($1000$) is "300 times more important" than `lot_size_sqft` ($3.2$). In reality, lot sizes range over tens of thousands of square feet, while age ranges over decades!

#### The Standardization Transformation:
To evaluate relative sensitivity across disparate units, we standardize continuous predictors using $Z$-score transformation:
$$z_{ij} = \frac{x_{ij} - \bar{x}_j}{s_j}$$

When the model is fitted on standardized predictors $\mathbf{Z}$:
$$\hat{y}_i = \beta_0^* + \beta_1^* z_{i1} + \dots + \beta_p^* z_{ip}$$

- **Interpretation of Standardized Coefficient ($\beta_j^*$)**:
  The expected dollar change in $y$ associated with a **one-standard-deviation increase in $x_j$**, holding all other included variables constant.
- **Conversion Back to Original Physical Units**:
  $$\hat{\beta}_j = \frac{\beta_j^*}{s_j}$$

---

### 6.2 OLS Invariance vs. Regularization Sensitivity
1. **Ordinary Least Squares is Scale-Equivariant**:
   In exact arithmetic, scaling a column by a constant $c$ divides its OLS slope by $c$, leaving predictions $\hat{y}$ and $R^2$ identically unchanged.
2. **Ridge and Lasso REQUIRE Feature Standardization**:
   Because regularization adds a penalty on the sum of squared ($\sum \beta_j^2$) or absolute ($\sum |\beta_j|$) weights, an unscaled feature with small numeric values (e.g., distance in thousands of miles) will receive artificially massive coefficients and be severely over-penalized.

Let us fit both raw and standardized models, verify coefficient conversions, and demonstrate invariance."""))

    # -------------------------------------------------------------------------
    # CHAPTER 6 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 6: Standardized vs Raw Coefficients and Mathematical Conversion
# Fit raw continuous model
raw_scaler = StandardScaler()
X_clean_num = df_clean[num_covariates]
y_clean_price = df_clean['price']

# 1. Fit Raw Model
m_raw = LinearRegression(fit_intercept=True).fit(X_clean_num, y_clean_price)

# 2. Fit Standardized Model (standardizing continuous features only)
X_scaled_num = raw_scaler.fit_transform(X_clean_num)
m_std = LinearRegression(fit_intercept=True).fit(X_scaled_num, y_clean_price)

# 3. Mathematical conversion: raw_coef = std_coef / scale_
converted_raw_coefs = m_std.coef_ / raw_scaler.scale_

# Feature standard deviations
feature_stds = raw_scaler.scale_

df_scale_comp = pd.DataFrame({
    'Feature': num_covariates,
    'Feature SD (s_j)': feature_stds,
    'Raw Coef (b_j)': m_raw.coef_,
    'Std Coef (b_j*)': m_std.coef_,
    'Converted from Std': converted_raw_coefs,
    'Relative Impact (|b*|)': np.abs(m_std.coef_)
}).sort_values(by='Relative Impact (|b*|)', ascending=False)

print("Standardized vs. Raw Physical Coefficients:")
print(df_scale_comp.round(2).to_string(index=False))

# Assert conversion matches raw coefficients exactly
assert np.allclose(m_raw.coef_, converted_raw_coefs, atol=1e-8), "Conversion formula failed!"
print("\\nAssertion Passed: Standardized coefficients map exactly back to raw units via division by feature SD!")

# Verify prediction invariance in OLS
preds_raw = m_raw.predict(X_clean_num)
preds_std = m_std.predict(X_scaled_num)
assert np.allclose(preds_raw, preds_std, atol=1e-6), "OLS prediction invariance violated!"
print("Assertion Passed: OLS predictions are completely invariant to feature standardization.")
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part03_categorical_and_scaling.py generated {len(c)} cells successfully.")
