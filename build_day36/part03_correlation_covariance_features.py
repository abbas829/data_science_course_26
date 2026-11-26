"""
part03_correlation_covariance_features.py - Sections 16 to 30 for Week 6 Day 36
Correlation, Covariance, Causation, Feature Engineering, Transformations, Scaling, Binning, Ranks, Normalization & Distances
"""

def get_cells():
    cells = []

    # Section 16: Correlation Analysis
    cells.append(('markdown', """## 16. Correlation Analysis & The Correlation Matrix

### 1. Concept & Mathematical Formulation
Pearson's correlation coefficient $r \\in [-1.0, 1.0]$ measures the **strength and direction of a linear relationship** between two continuous variables:
$$r_{XY} = \\frac{\\sum_{i=1}^n (x_i - \\bar{x})(y_i - \\bar{y})}{\\sqrt{\\sum_{i=1}^n (x_i - \\bar{x})^2} \\sqrt{\\sum_{i=1}^n (y_i - \\bar{y})^2}} = \\frac{\\text{Cov}(X, Y)}{s_X s_Y}$$

### 2. NumPy Implementation: `np.corrcoef`
In NumPy, `np.corrcoef(X, rowvar=False)` computes the full pairwise $P \\times P$ correlation matrix where each entry $R_{ij} = \\text{corr}(X_{*, i}, X_{*, j})$.
* $r = +1.0$: Perfect positive linear association.
* $+0.7 \\le r < +1.0$: Strong positive association.
* $+0.3 \\le r < +0.7$: Moderate positive association.
* $-0.1 \\le r \\le +0.1$: Approximately zero linear correlation.
* $-1.0 \\le r \\le -0.7$: Strong negative linear association.
"""))

    cells.append(('code', """# Vectorized Correlation Matrix Calculation with NaN Handling
# Impute missing values with column medians temporarily for clean linear algebra demonstration
X_imputed = raw_X.copy()
for j in range(X_imputed.shape[1]):
    col = X_imputed[:, j]
    nan_mask = np.isnan(col)
    if np.any(nan_mask):
        col_med = np.nanmedian(col)
        X_imputed[nan_mask, j] = col_med

# Compute Pearson correlation matrix
corr_matrix = np.corrcoef(X_imputed, rowvar=False)

print("=" * 85)
print("PEARSON CORRELATION MATRIX (PURE NUMPY ENGINE)")
print("=" * 85)

# Format header
col_abbrev = [f"F{j}" for j in range(len(feature_names))]
header = " " * 22 + " | " + " | ".join(f"{abbr:>6}" for abbr in col_abbrev)
print(header)
print("-" * len(header))

for i, name in enumerate(feature_names):
    row_vals = " | ".join(f"{corr_matrix[i, j]:>6.2f}" for j in range(len(feature_names)))
    print(f"{name:<22} | {row_vals}")
print("=" * 85)
"""))

    # Section 17: Correlation vs Causation
    cells.append(('markdown', """## 17. Correlation Does NOT Mean Causation

### 1. Conceptual Foundation
One of the most dangerous errors in analytics is assuming that a high correlation implies that variable $X$ directly causes changes in variable $Y$.

Three primary mechanisms produce strong correlation **without** direct causation:
1. **Confounding (Lurking Variable):** A hidden third variable $Z$ causally drives both $X$ and $Y$.
   * Classic Example: Daily Ice Cream Sales ($X$) and Shark Attacks ($Y$) correlate strongly ($r > 0.85$). Does eating ice cream attract sharks? No! Both are driven by Summer Temperature ($Z$).
2. **Spurious Correlation (Non-Stationary Drift):** Two independent random walks drift in the same direction over time by sheer mathematical coincidence.
3. **Reverse Causality:** $Y$ actually causes $X$, but the modeler assumes $X$ causes $Y$.

Let us simulate the Ice Cream & Shark Attack confounding phenomenon with NumPy.
"""))

    cells.append(('code', """# Simulation of Confounding Variable (Ice Cream vs Shark Attacks)
sim_rng = np.random.default_rng(999)
N_DAYS = 365

# Hidden Confounder Z: Daily Temperature in Celsius (Summer peak)
day_of_year = np.linspace(0, 2 * np.pi, N_DAYS)
temperature = 22.0 + 10.0 * np.sin(day_of_year) + sim_rng.normal(0, 2.0, N_DAYS)

# X: Ice Cream Sales (Driven by Temperature)
ice_cream_sales = 50.0 + 4.5 * temperature + sim_rng.normal(0, 8.0, N_DAYS)

# Y: Shark Attacks / Beach Drownings (Driven by Temperature - more swimmers)
beach_accidents = 2.0 + 0.35 * temperature + sim_rng.normal(0, 1.5, N_DAYS)

# Compute Correlation
r_xy = np.corrcoef(ice_cream_sales, beach_accidents)[0, 1]
r_xz = np.corrcoef(ice_cream_sales, temperature)[0, 1]
r_yz = np.corrcoef(beach_accidents, temperature)[0, 1]

print("=" * 70)
print("CONFOUNDING SIMULATION RESULTS:")
print(f"  * Correlation(Ice Cream, Accidents) : r = {r_xy:.3f} (Extremely Strong!)")
print(f"  * Correlation(Ice Cream, Temp)      : r = {r_xz:.3f}")
print(f"  * Correlation(Accidents, Temp)      : r = {r_yz:.3f}")
print("-" * 70)
print("STRATEGIC DATA SCIENCE CONCLUSION:")
print("Banning ice cream sales will NOT reduce beach accidents!")
print("Both variables are causally driven by the latent confounder (Temperature).")
print("=" * 70)
"""))

    # Section 18: Pearson Correlation Limitations
    cells.append(('markdown', """## 18. Limitations of Pearson's Correlation Coefficient

### 1. Where Pearson Fails
Pearson's correlation $r$ is an indicator of **strictly linear** relationships between continuous, normally-distributed variables without severe outliers. It breaks down in four classic scenarios:
1. **Non-Linear Relationships:** If $y = x^2$ on $x \\in [-5, 5]$, the relationship is $100\\%$ deterministic, but Pearson's $r \\approx 0.0$!
2. **Single Outlier Leverage:** A single extreme point can fabricate a strong correlation where none exists, or destroy a true correlation.
3. **Clustered Subpopulations (Simpson's Paradox):** Within separate customer segments, the trend is negative, but pooled together, $r > 0$.
4. **Range Restriction:** Truncating or filtering data suppresses variance and artificially deflates $r$.
"""))

    cells.append(('code', """# Numerical Demonstration of Pearson Correlation Failure Cases
lim_rng = np.random.default_rng(77)

# Case 1: Perfect Non-Linear Quadratic Dependence (y = x^2)
x_quad = np.linspace(-10, 10, 500)
y_quad = x_quad ** 2
r_quad = np.corrcoef(x_quad, y_quad)[0, 1]

# Case 2: Outlier Leverage (True random noise r ~ 0 + single outlier)
x_noise = lim_rng.normal(0, 1, 100)
y_noise = lim_rng.normal(0, 1, 100)
r_clean = np.corrcoef(x_noise, y_noise)[0, 1]

# Inject single extreme leverage point
x_leverage = np.append(x_noise, 35.0)
y_leverage = np.append(y_noise, 35.0)
r_distorted = np.corrcoef(x_leverage, y_leverage)[0, 1]

print("=" * 70)
print("PEARSON CORRELATION FAILURE CASEBOOK:")
print(f"  1. Deterministic Non-Linear (y = x^2) : Pearson r = {r_quad:>6.3f} (Completely missed!)")
print(f"  2. Random Noise Without Outlier       : Pearson r = {r_clean:>6.3f}")
print(f"  3. Same Noise + 1 Extreme Point       : Pearson r = {r_distorted:>6.3f} (Massive False Positive!)")
print("=" * 70)
"""))

    # Section 19: Covariance
    cells.append(('markdown', """## 19. Covariance vs. Correlation

### 1. Mathematical Distinction
* **Sample Covariance:**
  $$\\text{Cov}(X, Y) = \\frac{1}{n-1}\\sum_{i=1}^n (x_i - \\bar{x})(y_i - \\bar{y})$$
* **Scale Dependency:** Covariance preserves physical units ($[\\text{Units of } X] \\times [\\text{Units of } Y]$). If $X$ is measured in dollars instead of thousands of dollars, $\\text{Cov}(X, Y)$ scales by $1000\\times$!
* **Correlation:** Standardized dimensionless ratio $r = \\frac{\\text{Cov}(X, Y)}{s_X s_Y} \\in [-1, 1]$. Invariant to changes in scale and location.
"""))

    cells.append(('code', """# Vectorized Demonstration of Scale Invariance in NumPy
income_usd = X_imputed[:, 1]
spending_usd = X_imputed[:, 2]

# Income in Thousands of USD
income_thousands = income_usd / 1000.0

cov_raw = np.cov(income_usd, spending_usd)[0, 1]
cov_rescaled = np.cov(income_thousands, spending_usd)[0, 1]

corr_raw = np.corrcoef(income_usd, spending_usd)[0, 1]
corr_rescaled = np.corrcoef(income_thousands, spending_usd)[0, 1]

print("=" * 70)
print("COVARIANCE VS. CORRELATION SCALE TEST:")
print(f"  * Covariance (USD * USD)            : {cov_raw:>12.2f}")
print(f"  * Covariance (Thousands USD * USD)  : {cov_rescaled:>12.2f} (Shrank by exactly 1000x)")
print(f"  * Correlation (Raw)                 : {corr_raw:>12.4f}")
print(f"  * Correlation (Rescaled)            : {corr_rescaled:>12.4f} (Completely Invariant!)")
print("=" * 70)
"""))

    # Section 20: Feature Relationship Analysis
    cells.append(('markdown', """## 20. Feature Relationship Analysis on Synthetic Dataset

Now let us examine the true linear associations with our target `customer_lifetime_value` ($y$) and evaluate feature redundancies across our 8 input attributes.
"""))

    cells.append(('code', """# Calculate Feature-to-Target and Feature-to-Feature Correlations
target_corrs = []
for j in range(X_imputed.shape[1]):
    r = np.corrcoef(X_imputed[:, j], raw_y)[0, 1]
    target_corrs.append((feature_names[j], r))

target_corrs.sort(key=lambda x: abs(x[1]), reverse=True)

print("=" * 65)
print("FEATURE ASSOCIATIONS WITH CUSTOMER LIFETIME VALUE (TARGET y)")
print("=" * 65)
for feat, r in target_corrs:
    strength = (
        "Primary Driver (Strong Positive)" if r > 0.6 else
        "Moderate Positive Driver" if r > 0.3 else
        "Weak Positive Association" if r > 0.05 else
        "Negligible Linear Influence"
    )
    print(f"  {feat:<22} : r = {r:>6.3f} | {strength}")
print("=" * 65)
"""))

    # Section 21: Feature Engineering with NumPy
    cells.append(('markdown', """## 21. Vectorized Feature Engineering with Pure NumPy

### 1. Concept: Domain-Driven Transformation
Raw data is rarely in the optimal representation for machine learning. Feature engineering injects domain expertise into raw numerical matrices.
Using array broadcasting, NumPy computes complex composite metrics across 10,000 observations in microseconds.

### 2. Engineering 7 Strategic Domain Features:
1. `spending_per_visit`: Efficiency of website traffic conversion.
2. `spending_per_purchase`: Average transaction basket size ($AOV$).
3. `income_per_age`: Career earnings velocity.
4. `tenure_years`: Scaled loyalty duration.
5. `engagement_score`: Composite weighting of transactions and platform sessions.
6. `financial_health_score`: Scaled creditworthiness and income capacity index.
7. `customer_activity_density`: Non-linear joint logarithmic activity measure.
"""))

    cells.append(('code', """# Pure NumPy Vectorized Feature Engineering Suite
def engineer_domain_features(X):
    \"\"\"
    Engineers 7 strategic domain features from raw customer matrix.
    
    Parameters:
        X (np.ndarray): Shape (N, 8) with columns:
          0: age, 1: income, 2: spending, 3: frequency,
          4: credit_score, 5: visits, 6: tenure, 7: satisfaction
          
    Returns:
        X_eng (np.ndarray): Shape (N, 15) concatenated feature matrix
        eng_names (list): List of all 15 feature names
    \"\"\"
    age = X[:, 0]
    income = X[:, 1]
    spending = X[:, 2]
    frequency = X[:, 3]
    credit = X[:, 4]
    visits = X[:, 5]
    tenure = X[:, 6]
    satisfaction = X[:, 7]
    
    eps = 1e-5
    
    # 1. Spending per Website Visit (Monetization density)
    spending_per_visit = spending / (visits + eps)
    
    # 2. Average Order Value (AOV): Annual spending / frequency
    annual_spending = spending * 12.0
    spending_per_purchase = annual_spending / (frequency + eps)
    
    # 3. Income per Age (Earning acceleration)
    income_per_age = income / (age + eps)
    
    # 4. Engagement Composite Index (Weighted transactions + visits)
    engagement_score = (frequency * 0.45) + (visits * 0.55)
    
    # 5. Financial Health Index (Credit tier + normalized income)
    financial_health = (credit / 850.0) * 0.5 + (income / 250000.0) * 0.5
    
    # 6. Customer Activity Density (Logarithmic interaction)
    activity_density = np.log1p(visits) * np.log1p(frequency)
    
    # 7. Satisfaction Retention Multiplier
    satisfaction_retention = satisfaction * np.log1p(tenure)
    
    new_features = np.column_stack([
        spending_per_visit, spending_per_purchase, income_per_age,
        engagement_score, financial_health, activity_density, satisfaction_retention
    ])
    
    new_feature_names = [
        "spending_per_visit", "spending_per_purchase", "income_per_age",
        "engagement_score", "financial_health_score", "customer_activity_density",
        "satisfaction_retention_index"
    ]
    
    X_engineered = np.column_stack([X, new_features])
    all_names = feature_names + new_feature_names
    return X_engineered, all_names

X_eng, all_feature_names = engineer_domain_features(X_imputed)

print("=" * 70)
print("FEATURE ENGINEERING SUMMARY:")
print(f"  * Original Matrix Shape   : {X_imputed.shape} (8 features)")
print(f"  * Engineered Matrix Shape : {X_eng.shape} (15 features)")
print(f"  * Total Elements Processed: {X_eng.size:,}")
print("=" * 70)
"""))

    # Section 22: Interaction Features
    cells.append(('markdown', """## 22. Interaction Features: Capturing Multiplicative Synergy

### 1. Concept: Non-Additive Effects
Linear models assume features contribute additively: $\\hat{y} = w_1 x_1 + w_2 x_2$.
However, business outcomes often involve **multiplicative synergy**:
* Having high visits without purchases is irrelevant (window shoppers).
* Having high purchases without visits is rare.
* Having **both** high visits AND high frequency signals a brand evangelist ($x_1 \\cdot x_2$).
"""))

    cells.append(('code', """# Constructing Multiplicative Interaction Matrix
# Select 3 key feature pairs: (income * spending), (visits * frequency), (tenure * frequency)
interaction_terms = np.column_stack([
    X_imputed[:, 1] * X_imputed[:, 2],  # income * monthly_spending
    X_imputed[:, 5] * X_imputed[:, 3],  # visits * purchase_frequency
    X_imputed[:, 6] * X_imputed[:, 3]   # tenure * purchase_frequency
])

interaction_names = [
    "interact_income_spending",
    "interact_visits_frequency",
    "interact_tenure_frequency"
]

print("=" * 65)
print("INTERACTION FEATURES CONSTRUCTED:")
print(f"  * Interaction Matrix Shape : {interaction_terms.shape}")
for idx, name in enumerate(interaction_names):
    r_target = np.corrcoef(interaction_terms[:, idx], raw_y)[0, 1]
    print(f"  {name:<28} : corr with y = {r_target:>6.3f}")
print("=" * 65)
"""))

    # Section 23: Polynomial Features
    cells.append(('markdown', """## 23. Polynomial Features & The Curse of Dimensionality

### 1. Motivation: Non-Linear Response Curves
Customer response functions often follow non-linear diminishing returns (e.g. logarithmic or concave quadratic) or exponential thresholds.
Expanding a feature $x$ into $[x, x^2, x^3]$ allows linear models to fit quadratic parabolas and cubic curves.

### 2. The Danger: Multicollinearity & Exploding Dimensions
* $x$ and $x^2$ are inherently correlated ($r > 0.9$).
* For $P$ features, generating all polynomial terms up to degree $d$ scales combinatorially:
  $$P_{\\text{poly}} = \\binom{P + d}{d} - 1$$
For 10 features at degree 3, this explodes to 285 features!
"""))

    cells.append(('code', """# Pure NumPy Vectorized Degree-3 Polynomial Feature Generator for Customer Tenure
tenure_col = X_imputed[:, 6]

# Create [x, x^2, x^3]
tenure_poly = np.column_stack([
    tenure_col,
    tenure_col ** 2,
    tenure_col ** 3
])

print("=" * 65)
print("POLYNOMIAL EXPANSION (TENURE):")
print(f"  * Original Shape : {tenure_col.shape}")
print(f"  * Expanded Shape : {tenure_poly.shape}")
print("-" * 65)
corr_poly = np.corrcoef(tenure_poly, rowvar=False)
print("Internal Multicollinearity (Notice severe inter-correlation):")
print(f"  corr(x, x^2)   = {corr_poly[0, 1]:.4f}")
print(f"  corr(x^2, x^3) = {corr_poly[1, 2]:.4f}")
print("=" * 65)
"""))

    # Section 24: Log Transformation
    cells.append(('markdown', """## 24. Logarithmic Transformations & Handling Zeros with `np.log1p`

### 1. Why Transform Skewed Features?
Many statistical algorithms and linear models assume feature normality and homoscedasticity (constant variance).
When a feature has severe right skewness:
1. High-value tail observations exert immense leverage on gradient descent steps.
2. The variance of residuals increases with feature magnitude.

### 2. Why `np.log1p(x)` Instead of `np.log(x)`?
* $\\ln(0) = -\\infty$ (Mathematical catastrophe in code!).
* `np.log1p(x)` computes $\\ln(1 + x)$ with high numerical precision for small $x$, preserving $0 \\to 0$.
"""))

    cells.append(('code', """# Log Transformation Analysis on Annual Income
income_raw = X_imputed[:, 1]
log_income = np.log1p(income_raw)

# Statistical comparison before and after
skew_before = calculate_skewness(income_raw)
kurt_before = calculate_kurtosis(income_raw)
skew_after = calculate_skewness(log_income)
kurt_after = calculate_kurtosis(log_income)

print("=" * 70)
print("LOGARITHMIC TRANSFORMATION (np.log1p) PERFORMANCE:")
print("=" * 70)
print(f"  {'Metric':<20} | {'Before Log':<15} | {'After Log1p':<15}")
print("-" * 55)
print(f"  {'Mean':<20} | ${np.mean(income_raw):<14.2f} | {np.mean(log_income):<14.2f}")
print(f"  {'Median':<20} | ${np.median(income_raw):<14.2f} | {np.median(log_income):<14.2f}")
print(f"  {'Skewness':<20} | {skew_before:<15.3f} | {skew_after:<15.3f} (Near zero = symmetric!)")
print(f"  {'Excess Kurtosis':<20} | {kurt_before:<15.3f} | {kurt_after:<15.3f} (Near zero = normal tails!)")
print("=" * 70)
"""))

    # Section 25: Other Transformations
    cells.append(('markdown', """## 25. Alternative Mathematical Transformations & Domain Restrictions

| Transformation | Mathematical Form | Domain Requirement | Primary Data Science Utility |
| :--- | :--- | :--- | :--- |
| **Log1p** | $\\ln(1 + x)$ | $x > -1$ (Typically $x \\ge 0$) | Severe right skewness (wealth, spending) |
| **Square Root** | $\\sqrt{x}$ | $x \\ge 0$ | Moderate right skew, Poisson counts |
| **Cube Root** | $\\text{cbrt}(x)$ | All real $x \\in \\mathbb{R}$ | Mild skew, preserves negative numbers |
| **Reciprocal** | $1 / (x + \\epsilon)$ | $x \\neq 0$ | Rate conversions (e.g. time $\\to$ speed) |
"""))

    cells.append(('code', """# Comparing Multiple Transformations on Purchase Frequency
freq_raw = X_imputed[:, 3]

t_sqrt = np.sqrt(freq_raw)
t_cbrt = np.cbrt(freq_raw)
t_recip = 1.0 / (freq_raw + 1.0)

print("=" * 70)
print("SKEWNESS REDUCTION ACROSS TRANSFORMATION FAMILIES:")
print("=" * 70)
print(f"  * Raw Frequency Skewness   : {calculate_skewness(freq_raw):.3f}")
print(f"  * Sqrt Transform Skewness  : {calculate_skewness(t_sqrt):.3f}")
print(f"  * Cbrt Transform Skewness  : {calculate_skewness(t_cbrt):.3f}")
print(f"  * Reciprocal Skewness      : {calculate_skewness(t_recip):.3f}")
print("=" * 70)
"""))

    # Section 26: Feature Scaling
    cells.append(('markdown', """## 26. Feature Scaling: Standardization, Min-Max & Robust Scaling

### 1. The Scaling Imperative
Features with large magnitudes (e.g. Income $\\sim 10^5$) completely dominate features with small magnitudes (e.g. Tenure $\\sim 10^0$) in distance calculations (KNN, K-Means, SVM) and gradient optimization.

### 2. The Three Canonical Scalers:
1. **Z-Score Standardization:**
   $$z = \\frac{x - \\mu}{\\sigma} \\implies \\mu = 0, \\; \\sigma = 1$$
   * Best for: Gaussian features, linear regression, neural networks, PCA.
2. **Min-Max Normalization:**
   $$x_{\\text{scaled}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}} \\in [0, 1]$$
   * Best for: Bounded neural network inputs, image pixel values, algorithms requiring non-negative inputs.
3. **Robust Scaler (IQR-based):**
   $$x_{\\text{robust}} = \\frac{x - \\text{Median}}{\\text{IQR}}$$
   * Best for: Datasets contaminated with extreme outliers.
"""))

    cells.append(('code', """# Pure NumPy Vectorized Implementations of All 3 Scalers
def scale_standard(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0, ddof=1)
    std_safe = np.where(std == 0, 1.0, std)
    return (X - mean) / std_safe, mean, std

def scale_minmax(X, feature_range=(0, 1)):
    low, high = feature_range
    x_min = np.min(X, axis=0)
    x_max = np.max(X, axis=0)
    denom = np.where(x_max == x_min, 1.0, x_max - x_min)
    X_std = (X - x_min) / denom
    return X_std * (high - low) + low, x_min, x_max

def scale_robust(X):
    med = np.median(X, axis=0)
    q25 = np.percentile(X, 25.0, axis=0)
    q75 = np.percentile(X, 75.0, axis=0)
    iqr = q75 - q25
    iqr_safe = np.where(iqr == 0, 1.0, iqr)
    return (X - med) / iqr_safe, med, iqr

# Test scalers on feature 1 (Income)
sample_inc = X_imputed[:10, 1]
inc_std, _, _ = scale_standard(sample_inc)
inc_mm, _, _ = scale_minmax(sample_inc)
inc_rob, _, _ = scale_robust(sample_inc)

print("=" * 70)
print("FEATURE SCALER OUTPUT COMPARISON (FIRST 5 CUSTOMERS):")
print("=" * 70)
print(f"{'Raw Income':<14} | {'Standardized':<14} | {'MinMax [0,1]':<14} | {'Robust (IQR)':<14}")
print("-" * 62)
for k in range(5):
    print(f"${sample_inc[k]:<13.1f} | {inc_std[k]:<14.3f} | {inc_mm[k]:<14.3f} | {inc_rob[k]:<14.3f}")
print("=" * 70)
"""))

    # Section 27: Binning
    cells.append(('markdown', """## 27. Numerical Binning: Discretization with `np.digitize`

### 1. Concept: Continuous to Ordinal Conversion
Binning groups continuous values into discrete buckets (e.g. credit score tiers: Poor, Fair, Good, Excellent).
* **Benefits:** Simplifies complex rules for human consumption; handles non-linear step functions.
* **Cost:** Loss of numerical granularity and intra-bin variance.

### 2. NumPy Implementation: `np.digitize`
`np.digitize(x, bins)` assigns each value to the index of the bin interval it occupies.
"""))

    cells.append(('code', """# Vectorized Discretization of Credit Scores into 4 Industry Tiers
credit_col = X_imputed[:, 4]

# Bin edges: [Poor < 580, Fair 580-669, Good 670-739, Excellent >= 740]
credit_bins = np.array([580.0, 670.0, 740.0])
# np.digitize returns 0 for < 580, 1 for [580, 670), 2 for [670, 740), 3 for >= 740
tier_indices = np.digitize(credit_col, credit_bins)

tier_labels = ["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Excellent (740+)"]
unique_tiers, counts = np.unique(tier_indices, return_counts=True)

print("=" * 65)
print("CREDIT SCORE DISCRETIZATION TIERS (np.digitize):")
print("=" * 65)
for idx, count in zip(unique_tiers, counts):
    pct = (count / len(credit_col)) * 100.0
    print(f"  Tier {idx} ({tier_labels[idx]:<18}) : {count:>5} customers ({pct:>5.1f}%)")
print("=" * 65)
"""))

    # Section 28: Rank Features
    cells.append(('markdown', """## 28. Rank Features with `np.argsort`

### 1. Why Rank Transformations?
Ranks replace raw numerical magnitudes with their relative positions in the sorted dataset ($1, 2, \\dots, N$).
* Ranks are completely invariant to any monotonic non-linear transformation ($x \\to \\log(x)$ or $x \\to x^3$ preserves identical ranks).
* Ranks are $100\\%$ immune to extreme outlier distortion.
* Percentile ranking maps any arbitrary distribution into a uniform distribution $\\mathcal{U}(0, 1)$.
"""))

    cells.append(('code', """# Vectorized Ranking and Percentile Ranks via argsort
def compute_percentile_ranks(arr):
    \"\"\"
    Computes normalized percentile ranks in [0, 1] using pure NumPy.
    \"\"\"
    n = len(arr)
    # Double argsort gives the rank of each element
    ranks = np.argsort(np.argsort(arr))
    return ranks / (n - 1)

spending_ranks = compute_percentile_ranks(X_imputed[:, 2])

print("=" * 65)
print("CUSTOMER SPENDING PERCENTILE RANKS (FIRST 5 CUSTOMERS):")
print("=" * 65)
for k in range(5):
    print(f"  Customer {k} : Spending = ${X_imputed[k, 2]:>8.2f} | Percentile Rank = {spending_ranks[k]*100:>5.1f}%")
print("=" * 65)
"""))

    # Section 29: Normalization
    cells.append(('markdown', """## 29. Row-Wise Normalization ($L_1$ and $L_2$ Vector Norms)

### 1. Column Scaling vs. Row Normalization
* **Column Scaling (Section 26):** Operates down columns (across samples) so features have comparable scale.
* **Row Normalization:** Operates across columns (within a single observation vector):
  * **$L_1$ Normalization (Unit Sum):** $\\mathbf{x} / \\sum |x_i|$. Transforms a row into a probability distribution or budget portfolio.
  * **$L_2$ Normalization (Unit Hypersphere):** $\\mathbf{x} / \\sqrt{\\sum x_i^2}$. Ensures Euclidean length $\\|\\mathbf{x}\\|_2 = 1$. Essential for text TF-IDF, LLM embeddings, and Cosine Similarity.
"""))

    cells.append(('code', """# Vectorized Row-Wise L1 and L2 Normalization in NumPy
def normalize_rows(X, norm='l2'):
    \"\"\"
    Normalizes each row of matrix X to unit L1 or L2 norm.
    \"\"\"
    if norm == 'l2':
        norms = np.linalg.norm(X, axis=1, keepdims=True)
    elif norm == 'l1':
        norms = np.sum(np.abs(X), axis=1, keepdims=True)
    else:
        raise ValueError("norm must be 'l1' or 'l2'")
        
    norms_safe = np.where(norms == 0, 1.0, norms)
    return X / norms_safe

# Demonstrate on a mini feature subset (age, visits, tenure)
mini_X = X_imputed[:4, [0, 5, 6]]
l2_normalized = normalize_rows(mini_X, norm='l2')

print("=" * 65)
print("ROW-WISE L2 NORMALIZATION DEMONSTRATION:")
print("=" * 65)
print("Raw Vectors (Age, Visits, Tenure):")
print(mini_X)
print("\\nL2 Normalized Vectors (Euclidean length = 1.0):")
print(np.round(l2_normalized, 4))
print(f"\\nVerification of Row Norms: {np.linalg.norm(l2_normalized, axis=1)}")
print("=" * 65)
"""))

    # Section 30: Distance-Based Features
    cells.append(('markdown', """## 30. Distance-Based Features: Centroids & Proximity Metrics

### 1. Concept: Distance as a Feature
In clustering (K-Means), anomaly detection, and classification, measuring the distance from an observation to reference archetypes (e.g. VIP Customer Centroid, Churned Customer Centroid) creates powerful non-linear features:
* **Euclidean Distance ($L_2$):** $d_2(\\mathbf{x}, \\mathbf{c}) = \\sqrt{\\sum_{j=1}^P (x_j - c_j)^2}$
* **Manhattan Distance ($L_1$):** $d_1(\\mathbf{x}, \\mathbf{c}) = \\sum_{j=1}^P |x_j - c_j|$
"""))

    cells.append(('code', """# Vectorized Distance-to-Centroid Feature Engineering
# Define a synthetic "VIP Ideal Profile" benchmark vector across scaled features
X_scaled_all, _, _ = scale_standard(X_imputed)

vip_centroid = np.array([
    0.5,   # mature age (~47)
    2.0,   # high income
    2.5,   # high spending
    1.5,   # high purchase frequency
    1.2,   # high credit score
    1.0,   # frequent visits
    1.0,   # long tenure
    1.5    # high satisfaction
])

# Compute Euclidean distance using vectorized broadcasting
euclidean_dist_vip = np.linalg.norm(X_scaled_all - vip_centroid, axis=1)

# Compute Manhattan distance
manhattan_dist_vip = np.sum(np.abs(X_scaled_all - vip_centroid), axis=1)

print("=" * 65)
print("DISTANCE-TO-VIP CENTROID FEATURES (FIRST 5 CUSTOMERS):")
print("=" * 65)
for k in range(5):
    print(f"  Customer {k} : L2 Distance = {euclidean_dist_vip[k]:>6.2f} | L1 Distance = {manhattan_dist_vip[k]:>6.2f}")
print("-" * 65)
closest_customer = np.argmin(euclidean_dist_vip)
print(f"  Closest Customer to VIP Archetype: Customer #{closest_customer} (Dist = {euclidean_dist_vip[closest_customer]:.2f})")
print("=" * 65)
"""))

    return cells
