"""
part02_dataset_and_interpretation.py
Chapters 3 & 4 for Week 9 Day 62:
- Chapter 3: Building a Realistic Real-Estate Dataset with Categorical Features, Interactions, and Controlled Missingness
- Chapter 4: Rigorous Interpretation of Multiple Regression Coefficients and Omitted Variable Bias
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 3 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 3: Build a Realistic House-Price Dataset

### 3.1 Designing the Data-Generating Process (DGP)
To study multiple regression under realistic enterprise conditions, we construct a synthetic real-estate dataset comprising $N = 4{,}000$ housing transactions.

The dataset incorporates real-world complexities:
1. **Multicollinearity / Correlated Predictors**: Living area (`area_sqft`) and bedroom count (`bedrooms`) share strong positive covariance.
2. **Discrete and Continuous Numerical Features**: Living area, lot dimensions, room counts, commute distance, and property age.
3. **Categorical Regressors**: Multi-level nominal variables (`neighborhood`, `property_type`) requiring reference-category dummy contrasts.
4. **Structural Interaction**: An interaction effect between interior living area (`area_sqft`) and renovation status (`renovated`): renovated homes gain a higher dollar premium per square foot than non-renovated homes.
5. **Controlled Missing Values**: Realistic missingness injected into numerical and categorical fields to require defensive imputation.

---

### 3.2 Mathematical Specification of the True DGP
For each property $i \in \{1, \dots, N\}$:
- `area_sqft` $\sim \text{Uniform}(800, 3800)$
- `bedrooms` = $\text{round}(1.2 + 0.0011 \times \text{area\_sqft} + \mathcal{N}(0, 0.45))$, clipped to $[1, 6]$
- `bathrooms` = $\text{round}((1.0 + 0.0007 \times \text{area\_sqft} + 0.3 \times \text{bedrooms} + \mathcal{N}(0, 0.3)) \times 2) / 2$, clipped to $[1.0, 4.5]$
- `house_age` $\sim \text{Uniform}(0, 65)$ years
- `distance_to_city` $\sim \text{Uniform}(1.0, 32.0)$ miles
- `lot_size_sqft` = $\text{area\_sqft} \times 2.2 + \text{Uniform}(1500, 18000)$
- `neighborhood` $\in \{\text{'Downtown'}, \text{'Suburban'}, \text{'Waterfront'}, \text{'Rural'}\}$
- `property_type` $\in \{\text{'Townhouse'}, \text{'SingleFamily'}, \text{'Condo'}\}$
- `renovated` $\sim \text{Bernoulli}(p = 0.28)$

The true target valuation equation is:
$$\begin{aligned}
\text{price}_i = &\; 75{,}000 \\
&+ 160.0 \times \text{area\_sqft}_i \\
&+ 12{,}000.0 \times \text{bedrooms}_i \\
&+ 15{,}000.0 \times \text{bathrooms}_i \\
&- 1{,}000.0 \times \text{house\_age}_i \\
&- 2{,}800.0 \times \text{distance\_to\_city}_i \\
&+ 3.2 \times \text{lot\_size\_sqft}_i \\
&+ \gamma_{\text{neighborhood}} + \delta_{\text{property\_type}} \\
&+ 32{,}000.0 \times \text{renovated}_i \\
&+ 24.0 \times (\text{area\_sqft}_i \times \text{renovated}_i) \\
&+ \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, \sigma^2 = 26{,}000^2)
\end{aligned}$$

where categorical effects relative to reference baselines are:
- `neighborhood`: Downtown = $0$ (Reference), Suburban = $+35{,}000$, Waterfront = $+130{,}000$, Rural = $-28{,}000$.
- `property_type`: Townhouse = $0$ (Reference), SingleFamily = $+22{,}000$, Condo = $-18{,}000$.

> **Transparency Note**: This dataset is synthetic and constructed strictly for mathematical and pedagogical demonstration. It does not represent actual appraisal guidelines for any physical housing market."""))

    # -------------------------------------------------------------------------
    # CHAPTER 3 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 3: Generating the Synthetic Real Estate Dataset (N = 4,000)
N_HOUSES: int = 4000

# Continuous numerical regressors
area_sqft = rng.uniform(850.0, 3850.0, size=N_HOUSES)
house_age = rng.uniform(0.0, 65.0, size=N_HOUSES)
distance_to_city = rng.uniform(1.0, 32.0, size=N_HOUSES)

# Correlated discrete counts
bedrooms_raw = 1.1 + 0.0011 * area_sqft + rng.normal(0, 0.45, size=N_HOUSES)
bedrooms = np.clip(np.round(bedrooms_raw), 1, 6).astype(int)

bathrooms_raw = 0.8 + 0.0006 * area_sqft + 0.35 * bedrooms + rng.normal(0, 0.25, size=N_HOUSES)
bathrooms = np.clip(np.round(bathrooms_raw * 2.0) / 2.0, 1.0, 4.5)

lot_size_sqft = area_sqft * 2.2 + rng.uniform(1500.0, 18000.0, size=N_HOUSES)

# Categorical predictors
neighborhood_choices = ['Downtown', 'Suburban', 'Waterfront', 'Rural']
neighborhood_probs = [0.25, 0.45, 0.12, 0.18]
neighborhood = rng.choice(neighborhood_choices, size=N_HOUSES, p=neighborhood_probs)

property_type_choices = ['Townhouse', 'SingleFamily', 'Condo']
property_type_probs = [0.30, 0.52, 0.18]
property_type = rng.choice(property_type_choices, size=N_HOUSES, p=property_type_probs)

# Binary renovation indicator
renovated = rng.binomial(n=1, p=0.28, size=N_HOUSES)

# Structural parameters
TRUE_BASE_INTERCEPT: float = 75000.0
TRUE_B_AREA: float = 160.0
TRUE_B_BEDS: float = 12000.0
TRUE_B_BATHS: float = 15000.0
TRUE_B_AGE: float = -1000.0
TRUE_B_DIST: float = -2800.0
TRUE_B_LOT: float = 3.2
TRUE_B_RENOVATED: float = 32000.0
TRUE_B_INTERACTION: float = 24.0  # area_sqft * renovated
TRUE_SIGMA: float = 26000.0

neighborhood_effects = {
    'Downtown': 0.0,      # Reference baseline
    'Suburban': 35000.0,
    'Waterfront': 130000.0,
    'Rural': -28000.0
}

property_type_effects = {
    'Townhouse': 0.0,     # Reference baseline
    'SingleFamily': 22000.0,
    'Condo': -18000.0
}

# Vectorized effect mappings
neigh_eff = np.array([neighborhood_effects[n] for n in neighborhood])
prop_eff = np.array([property_type_effects[p] for p in property_type])

# Random disturbance
epsilon = rng.normal(loc=0.0, scale=TRUE_SIGMA, size=N_HOUSES)

# Assemble structural target
price = (
    TRUE_BASE_INTERCEPT
    + TRUE_B_AREA * area_sqft
    + TRUE_B_BEDS * bedrooms
    + TRUE_B_BATHS * bathrooms
    + TRUE_B_AGE * house_age
    + TRUE_B_DIST * distance_to_city
    + TRUE_B_LOT * lot_size_sqft
    + neigh_eff
    + prop_eff
    + TRUE_B_RENOVATED * renovated
    + TRUE_B_INTERACTION * (area_sqft * renovated)
    + epsilon
)

# Create Master DataFrame
df_houses = pd.DataFrame({
    'area_sqft': area_sqft,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'house_age': house_age,
    'distance_to_city': distance_to_city,
    'lot_size_sqft': lot_size_sqft,
    'neighborhood': neighborhood,
    'property_type': property_type,
    'renovated': renovated,
    'price': price
})

# Controlled Missingness Injection (~2.5% to 3.5% across selected columns)
missing_mask_lot = rng.uniform(0, 1, size=N_HOUSES) < 0.035
df_houses.loc[missing_mask_lot, 'lot_size_sqft'] = np.nan

missing_mask_bath = rng.uniform(0, 1, size=N_HOUSES) < 0.025
df_houses.loc[missing_mask_bath, 'bathrooms'] = np.nan

missing_mask_prop = rng.uniform(0, 1, size=N_HOUSES) < 0.020
df_houses.loc[missing_mask_prop, 'property_type'] = np.nan

print(f"Generated Synthetic Housing Dataset: {df_houses.shape[0]} rows, {df_houses.shape[1]} columns")
print("\\nDataset Head (First 5 Rows):")
print(df_houses.head())
"""))

    cells.append(("code", """# Dataset Schema and Missingness Audit
print("=== DATASET SCHEMA & MISSINGNESS AUDIT ===")
audit_df = pd.DataFrame({
    'Dtype': df_houses.dtypes,
    'Non-Null Count': df_houses.notnull().sum(),
    'Null Count': df_houses.isnull().sum(),
    'Null Pct (%)': (df_houses.isnull().sum() / N_HOUSES) * 100.0,
    'Unique Values': df_houses.nunique()
})
print(audit_df.to_string())

print("\\nNumerical Descriptive Statistics (Excluding Target):")
num_cols = ['area_sqft', 'bedrooms', 'bathrooms', 'house_age', 'distance_to_city', 'lot_size_sqft']
print(df_houses[num_cols].describe().round(2))
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 4 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 4: Interpret Multiple Regression Coefficients

### 4.1 What Does a Partial Regression Slope Mean?
In an estimated model:
$$\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x_1 + \hat{\beta}_2 x_2 + \dots + \hat{\beta}_p x_p$$

The coefficient $\hat{\beta}_j$ represents the **partial derivative**:
$$\hat{\beta}_j = \frac{\partial \hat{y}}{\partial x_j}$$
- **For a continuous predictor $x_j$**: An increase of $1$ physical unit in $x_j$ is associated with an expected change of $\hat{\beta}_j$ units in $y$, **holding all other included regressors constant** (*ceteris paribus*).
- **For a binary indicator $d_k \in \{0, 1\}$**: $\hat{\beta}_k$ represents the expected difference in $y$ between the group with $d_k = 1$ and the baseline group with $d_k = 0$, holding all other variables constant.
- **For the intercept $\hat{\beta}_0$**: The expected value of $y$ when all continuous predictors are $0$ and all categorical indicators are at their reference levels.

---

### 4.2 Simple vs. Multiple Regression: Why Slopes Shift
Let us compare two empirical models:
1. **Simple Model**: Regress `price` solely on `area_sqft`.
2. **Multiple Model**: Regress `price` on `area_sqft`, `bedrooms`, `bathrooms`, `house_age`, `distance_to_city`, and `lot_size_sqft`.

In the simple model, the slope for `area_sqft` will be significantly **higher** than its true partial effect ($160.0$). 
Why? Because larger houses naturally have more bedrooms, more bathrooms, and larger lots. In a bivariate regression, `area_sqft` acts as a proxy for all those unincluded, positively correlated features, absorbing their value!

---

### 4.3 Controlled Mathematical Proof of Omitted Variable Bias (OVB)
Suppose the true DGP is:
$$y = \beta_1 x_1 + \beta_2 x_2 + \varepsilon$$
where $\mathbb{E}[\varepsilon \mid x_1, x_2] = 0$.

If a researcher mistakenly omits $x_2$ and fits the simple model:
$$y = \gamma_1 x_1 + u$$
The expected value of the OLS estimator $\hat{\gamma}_1$ is:
$$\mathbb{E}[\hat{\gamma}_1] = \frac{\text{Cov}(x_1, y)}{\text{Var}(x_1)} = \frac{\text{Cov}(x_1, \beta_1 x_1 + \beta_2 x_2 + \varepsilon)}{\text{Var}(x_1)} = \beta_1 + \beta_2 \cdot \frac{\text{Cov}(x_1, x_2)}{\text{Var}(x_1)}$$

$$\text{OVB} = \mathbb{E}[\hat{\gamma}_1] - \beta_1 = \beta_2 \cdot \frac{\text{Cov}(x_1, x_2)}{\text{Var}(x_1)}$$

**The Two Necessary Conditions for Omitted Variable Bias**:
1. The omitted variable must be a true determinant of the target ($\beta_2 \neq 0$).
2. The omitted variable must be linearly correlated with the included predictor ($\text{Cov}(x_1, x_2) \neq 0$).

If either condition is zero, omitting $x_2$ does not bias $\hat{\beta}_1$ (though it increases residual variance).

Let us demonstrate this empirically with a complete regression and a controlled OVB experiment."""))

    # -------------------------------------------------------------------------
    # CHAPTER 4 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 4: Simple vs Multiple Regression and Omitted Variable Bias Demonstration
# Use complete cases for initial direct comparison
df_complete = df_houses.dropna().copy()

# Model 1: Simple Bivariate Regression of Price on Area
slr_model = LinearRegression(fit_intercept=True)
slr_model.fit(df_complete[['area_sqft']], df_complete['price'])
slope_simple = float(slr_model.coef_[0])
intercept_simple = float(slr_model.intercept_)

# Model 2: Multiple Regression on Numerical Covariates
num_covariates = ['area_sqft', 'bedrooms', 'bathrooms', 'house_age', 'distance_to_city', 'lot_size_sqft']
mlr_model = LinearRegression(fit_intercept=True)
mlr_model.fit(df_complete[num_covariates], df_complete['price'])
slope_multiple = float(mlr_model.coef_[0])

print("Comparison of Living Area Slope Estimates:")
print(f"  Simple Regression Slope (Bivariate) : ${slope_simple:8.2f} / sq.ft.")
print(f"  Multiple Regression Slope (Partial) : ${slope_multiple:8.2f} / sq.ft.")
print(f"  True DGP Base Slope                 : ${TRUE_B_AREA:8.2f} / sq.ft.")
print(f"  Slope Difference (Omitted Bias Gap) : ${slope_simple - slope_multiple:+8.2f} / sq.ft.")
print("\\nObservation: The bivariate slope is heavily inflated because area_sqft captures omitted room and lot premiums!")
"""))

    cells.append(("code", """# Controlled Synthetic Omitted Variable Bias (OVB) Experiment
n_ovb = 1000
# Two positively correlated predictors: x1 and x2
x1 = rng.normal(0, 1, size=n_ovb)
x2 = 0.75 * x1 + np.sqrt(1 - 0.75**2) * rng.normal(0, 1, size=n_ovb)  # Correlation r = 0.75

true_b1 = 120.0
true_b2 = 80.0
ovb_noise = rng.normal(0, 15.0, size=n_ovb)
y_ovb = 50.0 + true_b1 * x1 + true_b2 * x2 + ovb_noise

# 1. Fit Long (Correct) Regression: y on x1 and x2
m_long = LinearRegression().fit(np.column_stack([x1, x2]), y_ovb)

# 2. Fit Short (Omitted) Regression: y on x1 alone
m_short = LinearRegression().fit(x1.reshape(-1, 1), y_ovb)

# 3. Calculate Theoretical OVB
cov_x1_x2 = np.cov(x1, x2)[0, 1]
var_x1 = np.var(x1, ddof=1)
theoretical_bias = true_b2 * (cov_x1_x2 / var_x1)
expected_short_slope = true_b1 + theoretical_bias

print("Controlled Omitted Variable Bias (OVB) Numerical Verification:")
print(f"  True Direct Parameter b1            : {true_b1:8.2f}")
print(f"  True Direct Parameter b2            : {true_b2:8.2f}")
print(f"  Estimated b1 in Long Model (x1, x2) : {m_long.coef_[0]:8.2f} (Unbiased)")
print(f"  Estimated b1 in Short Model (x1)    : {m_short.coef_[0]:8.2f} (Severely Biased!)")
print(f"  Theoretical Expected Short Slope    : {expected_short_slope:8.2f}")
print(f"  Empirical vs Theoretical Bias Match : {abs(m_short.coef_[0] - expected_short_slope):.4f}")

assert np.isclose(m_short.coef_[0], expected_short_slope, atol=2.0), "OVB formula derivation mismatch!"
print("\\nVerification Passed: Omitted Variable Bias matches mathematical theory to precision.")
"""))

    cells.append(("code", """# Comprehensive Coefficient Interpretation Table for the Numerical Model
coef_records = []
coef_records.append({
    'Feature': 'Intercept',
    'Coefficient ($)': mlr_model.intercept_,
    'Units': 'USD ($)',
    'Interpretation': 'Expected baseline price when all continuous predictors equal zero.',
    'Caveat': 'Non-physical: homes with 0 sq.ft. and 0 rooms do not exist.'
})

units_map = {
    'area_sqft': '$/sq.ft.',
    'bedrooms': '$/bedroom',
    'bathrooms': '$/bathroom',
    'house_age': '$/year',
    'distance_to_city': '$/mile',
    'lot_size_sqft': '$/sq.ft.'
}

caveats_map = {
    'area_sqft': 'Holding bedrooms, baths, age, commute, and lot constant.',
    'bedrooms': 'Holding area constant (reflects dividing space into smaller rooms).',
    'bathrooms': 'Holding area and bedroom count constant.',
    'house_age': 'Depreciation rate holding physical dimensions constant.',
    'distance_to_city': 'Commute penalty holding property size constant.',
    'lot_size_sqft': 'Land value independent of building interior size.'
}

for col, coef in zip(num_covariates, mlr_model.coef_):
    coef_records.append({
        'Feature': col,
        'Coefficient ($)': coef,
        'Units': units_map[col],
        'Interpretation': f'Expected price change per 1 unit increase in {col}, holding others fixed.',
        'Caveat': caveats_map[col]
    })

df_coef_table = pd.DataFrame(coef_records)
print("Multiple Regression Numerical Feature Coefficient Table:")
print(df_coef_table[['Feature', 'Coefficient ($)', 'Units', 'Caveat']].to_string(index=False))
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part02_dataset_and_interpretation.py generated {len(c)} cells successfully.")
