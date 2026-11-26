"""
part03_numerical_transforms_and_polynomials.py
Week 9 Day 57: Feature Engineering: Feature Creation, Transformation, and Practical Implementation
Covers:
- Part 5: Mathematical Transformations (Log, Log1p, Sqrt, Reciprocal, Powers, Scalers, Skewness Correction)
- Part 6: Polynomial Features (Formulation, Expansion, Combinatorial Explosion, Polynomial Regression Benchmark)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 5: Mathematical Transformations
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 5: Mathematical Transformations & Distribution Normalization

Raw continuous measurements in real-world tabular data rarely follow ideal Gaussian distributions. Variables such as real estate square footage, lot acreage, financial income, transaction volume, and prices exhibit **heavy right-skewness**, heteroscedasticity (variance scaling with magnitude), and long Pareto tails.

### Mathematical Foundations of Common Transformations

| Transformation | Formula | Valid Domain | Primary Purpose & Mathematical Effect |
| :--- | :--- | :--- | :--- |
| **Identity** | $f(x) = x$ | $x \in \mathbb{R}$ | Preserves original units and scale. Baseline reference. |
| **Natural Logarithm** | $f(x) = \ln(x)$ | $x > 0$ | Compresses extreme upper tails; linearizes multiplicative dynamics. |
| **Log1p** | $f(x) = \ln(1 + x)$ | $x \ge 0$ | Zero-safe log transform; avoids $-\infty$ when $x = 0$. For $x \approx 0$, $\ln(1+x) \approx x$. |
| **Square Root** | $f(x) = \sqrt{x}$ | $x \ge 0$ | Moderate tail compression; variance-stabilizing transform for Poisson/count processes. |
| **Reciprocal** | $f(x) = 1 / (x + \epsilon)$ | $x \ne 0$ | Inverts dimension into a rate or frequency (e.g., travel time $\to$ speed). |
| **Power / Quadratic** | $f(x) = x^2$ | $x \in \mathbb{R}$ | Expands upper tail; captures accelerating returns or convex physical laws. |
| **Cubic** | $f(x) = x^3$ | $x \in \mathbb{R}$ | Captures inflection and volumetric scaling while preserving algebraic sign. |
| **Box-Cox** | $f(x; \lambda) = \frac{x^\lambda - 1}{\lambda}$ | $x > 0$ | Parametric power transform optimizing log-likelihood towards Gaussianity. |
| **Yeo-Johnson** | Parametric | $x \in \mathbb{R}$ | Generalized Box-Cox family supporting zero and negative values. |

### Why Log Transforms Convert Multiplicative Dynamics to Additive Signals
In economic systems, many processes operate multiplicatively. For example, if a luxury neighborhood increases property values by a factor of $1.30$, and an extra acre multiplies value by $1.15$:
$$\text{Price} = \text{Base} \times 1.30 \times 1.15 \times \dots$$
A linear model $\hat{y} = w^T x + b$ assumes **additive** superposition. By taking the logarithm of both sides:
$$\ln(\text{Price}) = \ln(\text{Base}) + \ln(1.30) + \ln(1.15) + \dots$$
The multiplicative factors convert into purely **linear, additive offsets**, allowing linear models to fit complex interactions without requiring explicit cross-product terms.

### Feature Scaling Paradigms

1. **Standardization (`StandardScaler`):**
   $$z = \frac{x - \mu}{\sigma}$$
   Centers distribution at mean 0 with unit variance ($\sigma=1$). Sensitive to extreme outliers.
2. **Min-Max Normalization (`MinMaxScaler`):**
   $$z = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$
   Binds values strictly in $[0, 1]$. Highly sensitive to boundary outliers.
3. **Robust Scaling (`RobustScaler`):**
   $$z = \frac{x - Q_2}{Q_3 - Q_1} = \frac{x - \text{median}}{\text{IQR}}$$
   Uses the median and interquartile range; resistant to contamination by extreme anomalies.
4. **Quantile Transformation (`QuantileTransformer`):**
   Non-linear mapping mapping empirical quantiles to a uniform or standard normal distribution. Breaks linear spacing.

### Model Sensitivity to Feature Scaling
* **Highly Sensitive:** Linear Regression (with regularization), Ridge, Lasso, ElasticNet, Logistic Regression, Support Vector Machines, K-Nearest Neighbors, Neural Networks, PCA, K-Means.
* **Invariant:** Decision Trees, Random Forests, Extra Trees, Gradient Boosted Trees (XGBoost, LightGBM, CatBoost, Scikit-Learn `HistGradientBoostingRegressor`). Tree splits are determined solely by ordinal order: if $x_a < x_b$, any monotonic transformation preserves $f(x_a) < f(x_b)$.
"""))

    cells.append(("code", """# Distribution Skewness Analysis & Mathematical Transformations
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, QuantileTransformer

print("=== Continuous Feature Skewness Audit (Training Split) ===")
num_audit_cols = ['house_size', 'lot_size', 'house_age', 'distance_to_city', 'sale_price']

skewness_report = []
for col in num_audit_cols:
    val = df_train[col].dropna()
    raw_skew = stats.skew(val)
    log_skew = stats.skew(np.log1p(val))
    sqrt_skew = stats.skew(np.sqrt(val))
    skewness_report.append({
        'Feature': col,
        'Raw Skewness': raw_skew,
        'Log1p Skewness': log_skew,
        'Sqrt Skewness': sqrt_skew,
        'Evaluation': 'Highly Right-Skewed' if raw_skew > 1.0 else ('Moderately Skewed' if raw_skew > 0.5 else 'Near-Symmetric')
    })

df_skew = pd.DataFrame(skewness_report)
display(df_skew)

# Demonstrate Mathematical Transformations on skewed feature: lot_size
lot_raw = df_train['lot_size'].fillna(df_train['lot_size'].median())

df_transforms = pd.DataFrame({
    'lot_raw': lot_raw,
    'lot_log1p': np.log1p(lot_raw),
    'lot_sqrt': np.sqrt(lot_raw),
    'lot_reciprocal': 1.0 / (lot_raw + 1.0),
    'lot_square': (lot_raw / 1000.0) ** 2  # scaled square to avoid float overflow
})

print("\\n--- Transformed Feature Distributions Summary ---")
display(df_transforms.describe().round(4).T[['mean', 'std', 'min', '50%', 'max']])

# Scaler Comparison on house_size
scaler_std = StandardScaler()
scaler_minmax = MinMaxScaler()
scaler_robust = RobustScaler()
scaler_quantile = QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=GLOBAL_SEED)

hs_reshaped = df_train[['house_size']]
df_scalers = pd.DataFrame({
    'raw': df_train['house_size'],
    'standard_scaled': scaler_std.fit_transform(hs_reshaped).flatten(),
    'minmax_scaled': scaler_minmax.fit_transform(hs_reshaped).flatten(),
    'robust_scaled': scaler_robust.fit_transform(hs_reshaped).flatten(),
    'quantile_scaled': scaler_quantile.fit_transform(hs_reshaped).flatten()
})

print("\\n--- Scaler Transformation Output Comparison (First 5 Rows) ---")
display(df_scalers.head(5).round(4))
"""))

    # -------------------------------------------------------------------------
    # PART 6: Polynomial Features
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 6: Polynomial Features & Combinatorial Expansion

Linear regression models are fundamentally constrained to planar hyperplanes:
$$\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_p x_p + b$$
When the underlying physical or economic data generating process has non-linear curvature—such as the quadratic depreciation and appreciation of real estate over age, or gravitational diminishing returns with distance to city center—a linear model suffers from **underfitting (high bias)** unless non-linear bases are explicitly constructed.

### Mathematical Formulation
For a 2-dimensional feature vector $\mathbf{x} = [x_1, x_2]$, a degree-2 polynomial expansion without bias yields:
$$\phi_2(\mathbf{x}) = \left[ x_1,\; x_2,\; x_1^2,\; x_1 x_2,\; x_2^2 \right]$$
For degree $d$ and $p$ original features, the total number of terms generated (excluding the intercept) is given by the binomial coefficient:
$$N_{\text{poly}} = \binom{p + d}{d} - 1 = \frac{(p + d)!}{p! \, d!} - 1$$

### Combinatorial Explosion & The Curse of Dimensionality
As feature dimension $p$ or polynomial degree $d$ increases, the feature count explodes exponentially:
* $p = 5, d = 2 \implies \binom{7}{2} - 1 = 20$ features.
* $p = 10, d = 2 \implies \binom{12}{2} - 1 = 65$ features.
* $p = 10, d = 3 \implies \binom{13}{3} - 1 = 285$ features.
* $p = 30, d = 2 \implies \binom{32}{2} - 1 = 495$ features.
* $p = 30, d = 3 \implies \binom{33}{3} - 1 = 5,455$ features.

### Risks and Countermeasures:
1. **Severe Multicollinearity:** $x_1$ and $x_1^2$ are heavily correlated, causing variance inflation in standard OLS coefficients.
2. **Extreme Value Divergence:** Powers of large numbers ($x^3$ on square footage $3000^3 = 2.7 \times 10^{10}$) lead to numerical instability. Always **scale features prior to or immediately after polynomial expansion**.
3. **Overfitting (High Variance):** Unconstrained polynomial regression fits random sample noise, especially near data boundaries (Runge's phenomenon). Always pair polynomial expansions with **$L_2$ (Ridge) or $L_1$ (Lasso) regularization**.
"""))

    cells.append(("code", """# Polynomial Feature Expansion & Combinatorial Analysis
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Combinatorial Growth Demonstration
poly_dim_data = []
for p in [3, 5, 10, 20, 30]:
    cnt_d2 = PolynomialFeatures(degree=2, include_bias=False).fit(np.zeros((1, p))).n_output_features_
    cnt_d3 = PolynomialFeatures(degree=3, include_bias=False).fit(np.zeros((1, p))).n_output_features_
    poly_dim_data.append({
        'Original Features (p)': p,
        'Degree 2 Features': cnt_d2,
        'Expansion Factor (d=2)': f"{cnt_d2 / p:.1f}x",
        'Degree 3 Features': cnt_d3,
        'Expansion Factor (d=3)': f"{cnt_d3 / p:.1f}x"
    })

print("=== Polynomial Feature Count Combinatorial Growth ===")
display(pd.DataFrame(poly_dim_data))

# 2. Empirical Benchmark: Linear vs Polynomial Regression
# We select continuous core attributes that exhibit non-linear physical dynamics
from sklearn.impute import SimpleImputer
poly_source_cols = ['house_size', 'house_age', 'distance_to_city']

imputer_poly = SimpleImputer(strategy='median')
X_train_sub = imputer_poly.fit_transform(df_train[poly_source_cols])
X_test_sub = imputer_poly.transform(df_test[poly_source_cols])
y_train_sub = df_train['sale_price'].copy()
y_test_sub = df_test['sale_price'].copy()

# A. Baseline Standard Linear Regression (Degree 1)
scaler_poly = StandardScaler()
X_tr_scaled = scaler_poly.fit_transform(X_train_sub)
X_te_scaled = scaler_poly.transform(X_test_sub)

lr_base = LinearRegression()
lr_base.fit(X_tr_scaled, y_train_sub)
pred_lr_base = lr_base.predict(X_te_scaled)
mae_base = mean_absolute_error(y_test_sub, pred_lr_base)
r2_base = r2_score(y_test_sub, pred_lr_base)

# B. Degree 2 Polynomial Regression (Unregularized OLS)
poly_d2 = PolynomialFeatures(degree=2, include_bias=False)
X_tr_poly2 = poly_d2.fit_transform(X_tr_scaled)
X_te_poly2 = poly_d2.transform(X_te_scaled)

lr_poly2 = LinearRegression()
lr_poly2.fit(X_tr_poly2, y_train_sub)
pred_poly2 = lr_poly2.predict(X_te_poly2)
mae_poly2 = mean_absolute_error(y_test_sub, pred_poly2)
r2_poly2 = r2_score(y_test_sub, pred_poly2)

# C. Degree 2 Polynomial Regression with L2 Regularization (Ridge)
ridge_poly2 = Ridge(alpha=100.0, random_state=GLOBAL_SEED)
ridge_poly2.fit(X_tr_poly2, y_train_sub)
pred_ridge2 = ridge_poly2.predict(X_te_poly2)
mae_ridge2 = mean_absolute_error(y_test_sub, pred_ridge2)
r2_ridge2 = r2_score(y_test_sub, pred_ridge2)

poly_benchmark_df = pd.DataFrame([
    {
        'Model Configuration': '1. Baseline Linear Regression (Degree 1)',
        'Feature Count': X_tr_scaled.shape[1],
        'Test MAE ($)': mae_base,
        'Test R2': r2_base
    },
    {
        'Model Configuration': '2. Polynomial Regression (Degree 2, OLS)',
        'Feature Count': X_tr_poly2.shape[1],
        'Test MAE ($)': mae_poly2,
        'Test R2': r2_poly2
    },
    {
        'Model Configuration': '3. Polynomial Regression (Degree 2, Ridge alpha=100)',
        'Feature Count': X_tr_poly2.shape[1],
        'Test MAE ($)': mae_ridge2,
        'Test R2': r2_ridge2
    }
])

print("\\n=== Polynomial Expansion Benchmark Results ===")
display(poly_benchmark_df.round(4))
print(f"Polynomial expansion reduced Test MAE by ${(mae_base - mae_ridge2):,.2f} ({((mae_base - mae_ridge2)/mae_base)*100:.1f}% error reduction)!")
"""))

    return cells
