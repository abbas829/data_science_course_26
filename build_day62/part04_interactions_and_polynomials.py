"""
part04_interactions_and_polynomials.py
Chapters 7 & 8 for Week 9 Day 62:
- Chapter 7: Interaction Effects (Numerical x Categorical, Numerical x Numerical, and Conditional Slopes)
- Chapter 8: Polynomial Regressors, Predictor Centering, and Non-linear Basis Expansions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 7 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 7: Interaction Effects

### 7.1 Non-Additive Relationships and Conditional Slopes
A standard linear model assumes **additivity**: the effect of predictor $x_1$ on the response $y$ is constant, regardless of the value of $x_2$.

In real-world systems, features frequently moderate each other. An **interaction effect** occurs when the relationship between one explanatory predictor and the target depends dynamically on the level of a second predictor:
$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 (x_1 \cdot x_2) + \varepsilon$$

Taking the partial derivative with respect to $x_1$:
$$\frac{\partial \mathbb{E}[y \mid x_1, x_2]}{\partial x_1} = \beta_1 + \beta_3 x_2$$

This reveals three crucial insights:
1. **The slope of $x_1$ is no longer a single number**: It is a linear function of $x_2$.
2. **Interpretation of $\beta_1$ (Conditional Main Effect)**: $\beta_1$ is the expected change in $y$ per unit increase in $x_1$ **strictly when $x_2 = 0$**.
3. **Interpretation of $\beta_3$ (Interaction Coefficient)**: The rate at which the slope of $x_1$ changes for every one-unit increase in $x_2$.

---

### 7.2 The Three Types of Interaction Topologies
1. **Numerical-by-Binary / Categorical**:
   Let $x_1 = \text{area\_sqft}$ and $d = \text{renovated} \in \{0, 1\}$.
   $$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 d + \beta_3 (x_1 \cdot d)$$
   - For non-renovated homes ($d = 0$): $\hat{y} = \beta_0 + \beta_1 x_1$ (Slope = $\beta_1$).
   - For renovated homes ($d = 1$): $\hat{y} = (\beta_0 + \beta_2) + (\beta_1 + \beta_3) x_1$ (Intercept = $\beta_0 + \beta_2$; Slope = $\beta_1 + \beta_3$).
   The interaction $\beta_3$ represents the extra price premium per square foot earned by renovated homes!
2. **Numerical-by-Numerical**:
   Both regressors are continuous (e.g., area $\times$ lot size). The slope of area increases with lot size.
3. **Categorical-by-Categorical**:
   Indicators for two factors are crossed (e.g., `neighborhood` $\times$ `property_type`), allowing condo discounts to vary by neighborhood.

---

### 7.3 The Hierarchical Principle
> **The Hierarchical Modeling Rule**: Whenever an interaction term $x_1 \cdot x_2$ is included in a regression model, **both constituent main effects ($x_1$ and $x_2$) MUST be retained in the model**, regardless of their individual $p$-values.

Omitting the main effect $x_1$ forces the model to assume that when $x_2 = 0$, the slope of $x_1$ is identically zero. This makes the model origin-dependent and biologically/economically irrational.

Let us fit an interaction model and visualize the conditional slopes across separate figures."""))

    # -------------------------------------------------------------------------
    # CHAPTER 7 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 7: Fitting Numerical-by-Binary Interaction Model (Area x Renovated)
df_clean['area_x_renovated'] = df_clean['area_sqft'] * df_clean['renovated']

interaction_features = ['area_sqft', 'renovated', 'area_x_renovated', 'bedrooms', 'bathrooms', 'house_age', 'distance_to_city']
m_inter = LinearRegression(fit_intercept=True)
m_inter.fit(df_clean[interaction_features], df_clean['price'])

b_area = float(m_inter.coef_[0])
b_renov = float(m_inter.coef_[1])
b_inter = float(m_inter.coef_[2])

print("Fitted Interaction Parameters:")
print(f"  Base Area Slope (Non-Renovated, d=0) : ${b_area:8.2f} / sq.ft.")
print(f"  Renovation Base Shift (Intercept d)  : ${b_renov:8.2f}")
print(f"  Interaction Slope Premium (Area x d) : ${b_inter:8.2f} / sq.ft.")
print(f"  Effective Area Slope for Renovated   : ${b_area + b_inter:8.2f} / sq.ft.")
print(f"  True DGP Interaction Weight          : ${TRUE_B_INTERACTION:8.2f} / sq.ft.")
"""))

    cells.append(("code", """# Figure 1: Fitted Area vs Price Relationship for Non-Renovated Properties
df_non_renov = df_clean[df_clean['renovated'] == 0]
area_grid = np.linspace(df_clean['area_sqft'].min(), df_clean['area_sqft'].max(), 200)

# Evaluate conditional expectation fixing other covariates at sample means
mean_beds = df_clean['bedrooms'].mean()
mean_baths = df_clean['bathrooms'].mean()
mean_age = df_clean['house_age'].mean()
mean_dist = df_clean['distance_to_city'].mean()

pred_non_renov = (
    m_inter.intercept_
    + b_area * area_grid
    + b_renov * 0
    + b_inter * 0
    + m_inter.coef_[3] * mean_beds
    + m_inter.coef_[4] * mean_baths
    + m_inter.coef_[5] * mean_age
    + m_inter.coef_[6] * mean_dist
)

plt.figure(figsize=(8, 5))
plt.scatter(df_non_renov['area_sqft'], df_non_renov['price'], alpha=0.3, label="Non-Renovated Homes (Observed)")
plt.plot(area_grid, pred_non_renov, linewidth=2.5, label=f"Conditional Fit (Slope = ${b_area:.2f}/sq.ft.)")
plt.title("Figure 1: Living Area vs Price — Non-Renovated Properties")
plt.xlabel("Living Area (sq. ft.)")
plt.ylabel("Sale Price ($)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 2: Fitted Area vs Price Relationship for Renovated Properties
df_renov = df_clean[df_clean['renovated'] == 1]

pred_renov = (
    m_inter.intercept_
    + b_area * area_grid
    + b_renov * 1
    + b_inter * (area_grid * 1)
    + m_inter.coef_[3] * mean_beds
    + m_inter.coef_[4] * mean_baths
    + m_inter.coef_[5] * mean_age
    + m_inter.coef_[6] * mean_dist
)

plt.figure(figsize=(8, 5))
plt.scatter(df_renov['area_sqft'], df_renov['price'], alpha=0.3, label="Renovated Homes (Observed)")
plt.plot(area_grid, pred_renov, linewidth=2.5, label=f"Conditional Fit (Slope = ${b_area + b_inter:.2f}/sq.ft.)")
plt.title("Figure 2: Living Area vs Price — Renovated Properties (Higher Slope)")
plt.xlabel("Living Area (sq. ft.)")
plt.ylabel("Sale Price ($)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 8 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 8: Polynomial Terms and Nonlinear Relationships

### 8.1 Linear in Parameters vs. Non-linear in Features
A model can capture curved, non-linear trajectories while remaining fully within the Ordinary Least Squares framework:
$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + \dots + \varepsilon$$

Because $\frac{\partial y}{\partial \beta_j} = x^j$ contains no unknown parameters, this model is **linear in its coefficients**.

---

### 8.2 The Necessity of Mean-Centering Predictors
When constructing raw polynomial terms $x$ and $x^2$ for strictly positive features (e.g., `house_age` $\in [0, 65]$):
- $x$ and $x^2$ have an extremely high correlation ($r > 0.95$).
- This structural collinearity inflates standard errors and causes severe numerical ill-conditioning in $\mathbf{X}^T\mathbf{X}$.
- **Mean-Centering**: Transforming $\tilde{x} = x - \bar{x}$ before squaring breaks the structural correlation:
  $$\text{Cov}(\tilde{x}, \tilde{x}^2) \approx 0 \quad \text{for symmetric distributions}$$
- **Interpretation Benefit**: In $y = \beta_0 + \beta_1 \tilde{x} + \beta_2 \tilde{x}^2$, $\beta_1$ becomes the marginal slope **at the average property age**, rather than at age zero!

Let us demonstrate polynomial modeling and centering on `house_age`."""))

    # -------------------------------------------------------------------------
    # CHAPTER 8 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 8: Polynomial Feature Expansion and Mean-Centering Comparison
age_raw = df_clean['house_age'].values
age_raw_sq = age_raw ** 2

# Raw correlation
corr_raw = np.corrcoef(age_raw, age_raw_sq)[0, 1]

# Mean-centered feature
age_mean = np.mean(age_raw)
age_centered = age_raw - age_mean
age_centered_sq = age_centered ** 2

# Centered correlation
corr_centered = np.corrcoef(age_centered, age_centered_sq)[0, 1]

print("Impact of Mean-Centering on Polynomial Collinearity:")
print(f"  Correlation between raw age and age^2     : r = {corr_raw:8.4f} (Extreme Collinearity!)")
print(f"  Correlation between centered age and age^2: r = {corr_centered:8.4f} (Near Orthogonal!)")

# Fit models with and without quadratic age term
X_poly_no = df_clean[['area_sqft', 'bedrooms', 'bathrooms', 'distance_to_city']].copy()
X_poly_no['age'] = age_raw

X_poly_yes = X_poly_no.copy()
X_poly_yes['age_centered'] = age_centered
X_poly_yes['age_centered_sq'] = age_centered_sq
X_poly_yes = X_poly_yes.drop(columns=['age'])

# 5-Fold Cross-Validation Benchmark
kf_poly = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scores_no = cross_validate(LinearRegression(), X_poly_no, df_clean['price'], cv=kf_poly, scoring='neg_root_mean_squared_error')
scores_yes = cross_validate(LinearRegression(), X_poly_yes, df_clean['price'], cv=kf_poly, scoring='neg_root_mean_squared_error')

print("\\n5-Fold CV Validation RMSE:")
print(f"  Linear Age Model   : ${-np.mean(scores_no['test_score']):10,.2f}")
print(f"  Quadratic Age Model: ${-np.mean(scores_yes['test_score']):10,.2f}")
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part04_interactions_and_polynomials.py generated {len(c)} cells successfully.")
