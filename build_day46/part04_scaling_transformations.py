"""
part04_scaling_transformations.py - Sections 30 to 38
Numerical Scaling & Algorithm Sensitivity, StandardScaler, MinMaxScaler, RobustScaler,
Scaling Comparison Visualization (4-panel Matplotlib/Seaborn plot), Skewed Data & np.log1p(),
PowerTransformer (Box-Cox vs Yeo-Johnson), QuantileTransformer, Date Feature Engineering.
"""

def get_cells():
    cells = []

    # Section 30: Numerical Scaling
    cells.append(('markdown', """## 30. Numerical Scaling: Why It Matters for Machine Learning

Feature scaling transforms numerical variables of disparate physical magnitudes (e.g., Annual Income in \\$100,000s vs. Debt-to-Income Ratio in 0.3s) onto a common mathematical scale.

```text
                        ALGORITHM SENSITIVITY TO FEATURE SCALE
                                          │
         ┌────────────────────────────────┴────────────────────────────────┐
         ▼                                                                 ▼
[HIGHLY SENSITIVE TO SCALE]                                       [INVARIANT TO SCALE]
 • K-Nearest Neighbors (KNN): Distance metric                    • Decision Trees (CART, ID3)
   dominated entirely by largest feature magnitude.              • Random Forests
 • Support Vector Machines (SVM): Hyperplane margin               • Gradient Boosted Trees (XGBoost,
   distorted by large scale components.                            LightGBM, CatBoost)
 • Logistic & Linear Regression (L1/L2 Regularized):              
   Regularization penalty unfairly shrinks small-magnitude        Reason: Split points are determined
   features while ignoring large ones.                            by monotonic ordering / percentiles,
 • Neural Networks & Deep Learning: Gradient flow                 which are completely unaffected by
   explodes or vanishes without balanced activations.             linear or affine transformations.
 • Principal Component Analysis (PCA): First principal
   component will simply capture the largest scale column.
```
"""))

    # Section 31: Standardization
    cells.append(('markdown', """## 31. Standardization (`StandardScaler`)

Standardization centers the feature distribution at a mean of $0.0$ and scales it to a unit standard deviation of $1.0$:

$$z = \\frac{x - \\mu}{\\sigma}$$

Where:
* $\\mu = \\frac{1}{N} \\sum_{i=1}^N x_i$ is the empirical training mean.
* $\\sigma = \\sqrt{\\frac{1}{N} \\sum_{i=1}^N (x_i - \\mu)^2}$ is the empirical training standard deviation.

### Properties:
* Preserves the shape of normal (Gaussian) distributions.
* Does not bound features into an arbitrary minimum or maximum range.
* Highly sensitive to extreme outliers, as both $\\mu$ and $\\sigma$ are pulled by outlier magnitude.
"""))

    # Code cell: StandardScaler demo
    cells.append(('code', """# Demonstrating StandardScaler
scaler_std = StandardScaler()
sample_credit_scores = np.array([[600.0], [650.0], [700.0], [750.0], [800.0]])

scaled_std = scaler_std.fit_transform(sample_credit_scores)

print("STANDARD SCALER DEMONSTRATION:")
print(f"  * Original Scores       : {sample_credit_scores.flatten().tolist()}")
print(f"  * Learned Mean (mu)     : {scaler_std.mean_[0]:.2f}")
print(f"  * Learned Std Dev (sig) : {scaler_std.scale_[0]:.2f}")
print(f"  * Transformed z-scores  : {scaled_std.flatten().round(4).tolist()}")
print(f"  * Transformed Mean      : {scaled_std.mean():.6f} (Target: 0.0)")
print(f"  * Transformed Std Dev   : {scaled_std.std():.6f} (Target: 1.0)")
"""))

    # Section 32: Min-Max Scaling
    cells.append(('markdown', """## 32. Min-Max Scaling (`MinMaxScaler`)

Min-Max Scaling linearly bounds the feature distribution strictly within a specified interval, conventionally $[0, 1]$:

$$x_{\\text{scaled}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}}$$

### Properties:
* Guarantees all features reside strictly within the exact same finite bounds $[0, 1]$.
* Highly effective for image pixel intensities ($[0, 255] \\to [0, 1]$) and neural networks with bounded activations (Sigmoid: $(0, 1)$).
* Vulnerable to outliers: An extreme outlier compresses all ordinary observations into a microscopically narrow band near zero.
"""))

    # Code cell: MinMaxScaler demo
    cells.append(('code', """# Demonstrating MinMaxScaler
scaler_minmax = MinMaxScaler(feature_range=(0, 1))
scaled_mm = scaler_minmax.fit_transform(sample_credit_scores)

print("MIN-MAX SCALER DEMONSTRATION:")
print(f"  * Learned Minimum : {scaler_minmax.data_min_[0]:.2f}")
print(f"  * Learned Maximum : {scaler_minmax.data_max_[0]:.2f}")
print(f"  * Transformed [0, 1] Bounds: {scaled_mm.flatten().round(4).tolist()}")
"""))

    # Section 33: Robust Scaling
    cells.append(('markdown', """## 33. Robust Scaling (`RobustScaler`)

When a feature contains significant outliers or heavy-tailed skewness, standard deviation and mean become unreliable.

`RobustScaler` uses the **median** ($Q_2$) for central tendency and the **Interquartile Range** ($\\text{IQR} = Q_3 - Q_1$) for dispersion:

$$x_{\\text{robust}} = \\frac{x - Q_2}{Q_3 - Q_1}$$

### Properties:
* Outliers do not distort the centering or scaling factors because median and IQR have high breakdown points ($50\\%$ and $25\\%$ respectively).
* Extreme outliers remain present in the output array, but their z-scores do not pull or compress the inlier bulk distribution.
"""))

    # Code cell: RobustScaler demo
    cells.append(('code', """# Demonstrating RobustScaler under Outliers
scores_with_outlier = np.array([[600.0], [650.0], [680.0], [700.0], [720.0], [750.0], [2500.0]]) # 2500 is a data glitch

scaler_robust = RobustScaler()
scaled_rob = scaler_robust.fit_transform(scores_with_outlier)

print("ROBUST SCALER DEMONSTRATION:")
print(f"  * Learned Center (Median, Q2) : {scaler_robust.center_[0]:.2f}")
print(f"  * Learned Scale (IQR, Q3-Q1)  : {scaler_robust.scale_[0]:.2f}")
print(f"  * Transformed Values          : {scaled_rob.flatten().round(4).tolist()}")
"""))

    # Section 34: Scaling Comparison Visualization
    cells.append(('markdown', """## 34. Comparative Distribution Visualization: Raw vs. Scalers

Let us visualize how `StandardScaler`, `MinMaxScaler`, and `RobustScaler` alter the geometric distribution of an income feature with heavy right-tail outliers.
"""))

    # Code cell: 4-panel comparison plot
    cells.append(('code', """# Visualizing Distribution Shifts across Scaling Paradigms
np.random.seed(42)
# Create a synthetic distribution: 95% lognormal incomes + 5% extreme outliers
typical_incomes = np.random.lognormal(mean=10.8, sigma=0.4, size=1900)
extreme_outliers = np.random.uniform(500000, 1500000, size=100)
income_experiment = np.concatenate([typical_incomes, extreme_outliers]).reshape(-1, 1)

# Apply scalers
exp_standard = StandardScaler().fit_transform(income_experiment)
exp_minmax = MinMaxScaler().fit_transform(income_experiment)
exp_robust = RobustScaler().fit_transform(income_experiment)

# Create 4-panel comparative visualization
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))

sns.histplot(income_experiment, bins=40, kde=True, ax=axes[0], color='#2b5c8f')
axes[0].set_title("1. Raw Incomes (With Outliers)", fontweight='bold', fontsize=12)
axes[0].set_xlabel("Annual Income ($)")

sns.histplot(exp_standard, bins=40, kde=True, ax=axes[1], color='#e26d5c')
axes[1].set_title("2. StandardScaler (z-score)", fontweight='bold', fontsize=12)
axes[1].set_xlabel("Standardized z-score")

sns.histplot(exp_minmax, bins=40, kde=True, ax=axes[2], color='#38b000')
axes[2].set_title("3. MinMaxScaler ([0, 1])", fontweight='bold', fontsize=12)
axes[2].set_xlabel("Bounded Score [0, 1]")

sns.histplot(exp_robust, bins=40, kde=True, ax=axes[3], color='#7209b7')
axes[3].set_title("4. RobustScaler (Median / IQR)", fontweight='bold', fontsize=12)
axes[3].set_xlabel("Robust Scaled Units")

plt.tight_layout()
plt.show()
"""))

    # Section 35: Skewed Data
    cells.append(('markdown', """## 35. Handling Heavily Skewed Data: `np.log1p()`

Economic and financial metrics (annual income, loan amounts, transaction volumes) exhibit heavy positive (right) skewness.

### Why Log-Transformation Stabilizes Modeling:
1. **Compresses Extreme Positive Magnitudes**: Spreads dense low-value clusters while pulling extreme million-dollar outliers into a manageable range.
2. **Harmonizes Residual Variance**: Stabilizes variance (homoscedasticity) for linear regression and logistic loss landscapes.

### Why `np.log1p(x)` Instead of `np.log(x)`?
$$\\log1p(x) = \\ln(1 + x)$$
If an applicant earns \\$0 or has \\$0 credit balance, $\\ln(0)$ evaluates to $-\\infty$ (raising `RuntimeWarning: divide by zero encountered in log`).
`np.log1p(0) = \ln(1) = 0.0`, safely mapping zero to zero.

*Limitation:* Requires $x \\ge 0$. Cannot be applied to negative numbers.
"""))

    # Code cell: log1p demo
    cells.append(('code', """# Demonstrating np.log1p Skewness Reduction on Income
raw_skewed_incomes = df_master['income'].dropna()
log_transformed_incomes = np.log1p(raw_skewed_incomes)

print(f"Raw Income Skewness Coefficient       : {raw_skewed_incomes.skew():.2f} (Severe Right Skew!)")
print(f"Log1p Transformed Skewness Coefficient: {log_transformed_incomes.skew():.2f} (Near-Gaussian Symmetry!)")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(raw_skewed_incomes, bins=50, ax=axes[0], color='#d90429')
axes[0].set_title("Raw Income Distribution (Severe Skew)", fontweight='bold')
axes[0].set_xlim(0, 300000)

sns.histplot(log_transformed_incomes, bins=50, ax=axes[1], color='#0077b6')
axes[1].set_title("Log1p Transformed Income (Symmetric)", fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    # Section 36: Power Transformations
    cells.append(('markdown', """## 36. Power Transformations: Box-Cox vs. Yeo-Johnson

When simple logarithms fail to produce normality, power transformations parameterize a continuous family of transformations via a learned parameter $\\lambda$:

```text
                        POWER TRANSFORMER VARIANTS
                                    │
         ┌──────────────────────────┴──────────────────────────┐
         ▼                                                     ▼
     [BOX-COX]                                           [YEO-JOHNSON]
Strictly requires strictly                          Supports positive, zero,
positive data (x > 0).                             and negative numbers!
Cannot handle zeros or negative values.            Universal choice for modern ML.
```

Let us demonstrate `PowerTransformer(method='yeo-johnson')`:
"""))

    # Code cell: PowerTransformer demo
    cells.append(('code', """# Demonstrating Yeo-Johnson PowerTransformer
pt_yeo = PowerTransformer(method='yeo-johnson', standardize=True)
income_pt = pt_yeo.fit_transform(df_master[['avg_monthly_spend']].dropna())

print("YEO-JOHNSON POWER TRANSFORMATION:")
print(f"  * Learned Optimal Lambda (lmbda_) : {pt_yeo.lambdas_[0]:.4f}")
print(f"  * Transformed Mean                : {income_pt.mean():.6f}")
print(f"  * Transformed Std Dev             : {income_pt.std():.6f}")
print(f"  * Pre-Transform Skewness          : {df_master['avg_monthly_spend'].skew():.2f}")
print(f"  * Post-Transform Skewness         : {pd.Series(income_pt.flatten()).skew():.2f}")
"""))

    # Section 37: Quantile Transformation
    cells.append(('markdown', """## 37. Quantile Transformations (`QuantileTransformer`)

When data distributions contain complex non-linear artifacts or multi-modal spikes, parametric power transforms struggle.

`QuantileTransformer` applies a non-parametric rank-based mapping that transforms any empirical distribution into:
1. `output_distribution='uniform'`: Uniform distribution $[0, 1]$.
2. `output_distribution='normal'`: Standard Gaussian normal distribution $\\mathcal{N}(0, 1)$.

*Note:* Because it is non-linear and rank-based, it can distort linear correlations between features; use with care on small sample sizes.
"""))

    # Code cell: QuantileTransformer demo
    cells.append(('code', """# Demonstrating QuantileTransformer
qt_normal = QuantileTransformer(output_distribution='normal', random_state=RANDOM_STATE)
qt_uniform = QuantileTransformer(output_distribution='uniform', random_state=RANDOM_STATE)

spend_sample = df_master[['avg_monthly_spend']].dropna().iloc[:5000]
spend_norm = qt_normal.fit_transform(spend_sample)
spend_unif = qt_uniform.fit_transform(spend_sample)

print("QUANTILE TRANSFORMER OUTPUT STATISTICS:")
print(f"  * Normal Mapping Mean / Std   : {spend_norm.mean():.4f} / {spend_norm.std():.4f}")
print(f"  * Uniform Mapping Min / Max   : {spend_unif.min():.4f} / {spend_unif.max():.4f}")
"""))

    # Section 38: Date Features
    cells.append(('markdown', """## 38. Engineering Model-Ready Features from Datetime Timestamps

Raw ISO datetime strings (e.g., `'2023-04-18 14:32:05'`) cannot be ingested directly into linear models, neural networks, or tree algorithms.

We must extract discrete calendar and cyclical numerical representations:
1. `year`: Long-term macro trends.
2. `month`: Annual seasonality (Q4 holiday surge vs. Q1 slowdown).
3. `quarter`: Fiscal calendar cycles.
4. `day`: Intra-month billing and paycheck cycles.
5. `dayofweek`: Weekly behavioral variations (Monday vs. Saturday).
6. `is_weekend`: Binary flag for non-business day applications.
"""))

    # Code cell: Date Feature Extraction
    cells.append(('code', """# Feature Engineering: Extracting Numerical Attributes from Datetime
def extract_datetime_features(df, date_col='application_date'):
    \"\"\"Extracts structured numerical and binary features from an ISO datetime series.\"\"\"
    dt_series = pd.to_datetime(df[date_col])
    dt_features = pd.DataFrame({
        f'{date_col}_year': dt_series.dt.year,
        f'{date_col}_month': dt_series.dt.month,
        f'{date_col}_quarter': dt_series.dt.quarter,
        f'{date_col}_day': dt_series.dt.day,
        f'{date_col}_dayofweek': dt_series.dt.dayofweek,
        f'{date_col}_is_weekend': dt_series.dt.dayofweek.isin([5, 6]).astype(int)
    }, index=df.index)
    return dt_features

extracted_dates = extract_datetime_features(df_master.head(5), date_col='application_date')
print("EXTRACTED MODEL-READY DATETIME ATTRIBUTES:")
display(extracted_dates)
"""))

    return cells
