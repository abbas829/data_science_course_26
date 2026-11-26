"""
part04_advanced_numerical_transforms.py
PART 4 — Advanced Numerical Feature Representation
Power, Quantile, Robust Transformations, Missingness Indicators, and Distribution-Aware Selection
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - In-Depth Numerical Representation Theory
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 4 — Advanced Numerical Feature Representation

---

## 1. Beyond Elementary Standard Scaling

Standard zero-mean, unit-variance scaling ($z = \frac{x - \mu}{\sigma}$) assumes the underlying feature is unimodal and roughly symmetric. When applied to heavy-tailed financial distributions (e.g., transaction amounts with Pareto bursts or incomes with exponential tails), standard scaling yields pathological results: a single $\$15,000$ outlier drags $\mu$ and balloons $\sigma$, compressing $99\%$ of ordinary transactions into a narrow band near $z \approx -0.2$.

To engineer robust representations, we deploy eight advanced mathematical transformations.

---

## 2. Comprehensive Mathematical Breakdown of Techniques

### 2.1 Logarithmic and Power Transformations (Box-Cox & Yeo-Johnson)

**Mathematical Formulation:**
- **Natural Log / Log1p:** $T(x) = \ln(x + 1)$ for $x \ge 0$.
- **Box-Cox (1964):** Requires strictly positive data ($x > 0$):
  $$
  T^{(\lambda)}(x) = \begin{cases} \frac{x^\lambda - 1}{\lambda}, & \text{if } \lambda \neq 0 \\ \ln(x), & \text{if } \lambda = 0 \end{cases}
  $$
- **Yeo-Johnson (2000):** Generalizes Box-Cox to handle zero and negative values ($x \in \mathbb{R}$):
  $$
  \psi(\lambda, x) = \begin{cases}
  \frac{(x + 1)^\lambda - 1}{\lambda}, & \text{if } \lambda \neq 0, x \ge 0 \\
  \ln(x + 1), & \text{if } \lambda = 0, x \ge 0 \\
  -\frac{(-x + 1)^{2 - \lambda} - 1}{2 - \lambda}, & \text{if } \lambda \neq 2, x < 0 \\
  -\ln(-x + 1), & \text{if } \lambda = 2, x < 0
  \end{cases}
  $$
  Parameter $\lambda$ is estimated via maximum likelihood estimation (MLE) strictly on training samples.

1. **Mathematical Intuition:** Compresses large values exponentially while expanding differences between small positive numbers, pulling heavy right tails into Gaussian-like symmetry.
2. **Appropriate Conditions:** Continuous features with positive right-skewness and multiplicative variance.
3. **Benefits:** Stabilizes heteroscedastic variance, reduces outlier leverage, aligns with Gaussian error assumptions.
4. **Limitations:** Undefined for negative values in Box-Cox; compresses extreme valid signals in fraud scenarios.
5. **Effect on Models:** Vital for linear models and neural networks; neutral for tree ensembles (preserves rank).
6. **Risks of Over-Transformation:** Over-transforming multi-modal distributions creates artificial clustering; parameter inversion complicates business explainability.

---

### 2.2 Robust Scaling (IQR / Median Absolute Deviation)

**Mathematical Formulation:**
$$
x_{\text{robust}} = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)} = \frac{x - \text{median}(x)}{\text{IQR}(x)}
$$

1. **Mathematical Intuition:** Uses order statistics (median and interquartile range) rather than sample moments ($\mu, \sigma$) which possess a breakdown point of $0\%$ (a single infinite outlier corrupts the mean).
2. **Appropriate Conditions:** Outlier-contaminated datasets where preserving the relative magnitude of extreme values is critical.
3. **Benefits:** Immune to outlier inflation; centers the bulk of data between $[-0.5, +0.5]$ without compressing tails.
4. **Limitations:** Does not alter the underlying skewness or shape of the distribution.
5. **Effect on Models:** Ensures stable gradient updates in neural networks and prevents extreme regularization penalties in ridge/lasso.
6. **Risks of Over-Transformation:** Sparse features with $\text{IQR} = 0$ cause division-by-zero errors without epsilon guards.

---

### 2.3 Quantile Transformations (Uniform & Normal)

**Mathematical Formulation:**
Using the empirical cumulative distribution function $\hat{F}(x) = \frac{1}{N}\sum_{i=1}^N \mathbb{I}_{[x_i \le x]}$:
- **Uniform Mapping:** $u = \hat{F}(x) \in [0, 1]$.
- **Normal Mapping:** $z = \Phi^{-1}(\hat{F}(x)) \sim \mathcal{N}(0, 1)$, where $\Phi^{-1}$ is the Gaussian quantile function (probit).

1. **Mathematical Intuition:** Non-parametric monotonic mapping that forces any arbitrary distribution into a uniform or standard Gaussian distribution.
2. **Appropriate Conditions:** Bimodal, multi-modal, or highly irregular distributions that cannot be normalized by power transforms.
3. **Benefits:** Eliminates all outlier leverage; standardizes feature scales identically across disparate domains.
4. **Limitations:** Completely obliterates absolute distance and metric spacing between observations in the tails.
5. **Effect on Models:** Boosts performance of linear and distance-based models; trees unaffected.
6. **Risks of Over-Transformation:** Severe overfitting if sample size is small ($N < 500$); treats $\$10,000$ and $\$100,000$ transactions as virtually identical percentiles ($0.999$ vs $0.9999$).

---

### 2.4 Percentile Rank & Winsorization (Clipping)

**Mathematical Formulation:**
- **Winsorization at quantiles $[\alpha, 1 - \alpha]$ (e.g., $1\%$ and $99\%$):**
  $$
  x_{\text{clipped}} = \min(\max(x, q_{\alpha}), q_{1 - \alpha})
  $$
- **Percentile Rank:** $R(x) = \frac{\text{rank}(x) - 1}{N - 1} \in [0, 1]$.

1. **Mathematical Intuition:** Replaces unbounded extreme values with designated upper/lower threshold boundaries, retaining tail information without unbounded leverage.
2. **Appropriate Conditions:** Sensor noise, fat-tailed variables, high-leverage data points.
3. **Benefits:** Simple, highly explainable, preserves linear relationships in the central distribution.
4. **Limitations:** Artificially clumps observations at the boundary thresholds.
5. **Effect on Models:** Prevents runaway gradient norms and hinge/log loss explosions.
6. **Risks of Over-Transformation:** Clipping too aggressively (e.g., $5\%$ and $95\%$) discards genuine anomaly signals.

---

### 2.5 Missingness Indicators & Relative Deviation Ratios

- **Missingness Indicator:** Binary flag $M_j = \mathbb{I}_{[x_j = \text{NaN}]}$. Allows the imputer (e.g., median) to replace missing entries while preserving the statistical information that the value was absent.
- **Relative Deviation from Reference:** Ratio of observation relative to a peer baseline:
  $$
  r_i = \frac{x_i - \text{baseline}}{\text{baseline} + \epsilon} \quad \text{or} \quad \text{ratio}_i = \frac{\text{amount}_i}{\frac{\text{income}_i}{365} + \epsilon}
  $$
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Fitting Numerical Transformers on Training Data
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# DEMONSTRATING ADVANCED NUMERICAL TRANSFORMATIONS
# =============================================================================

# Extract raw skewed features from training set
raw_amount_train = df_train[['transaction_amount']].values
raw_income_train = df_train[['annual_income']].values

# 1. Yeo-Johnson Power Transformation (Fitted on Train Only)
pt_yeojohnson = PowerTransformer(method='yeo-johnson', standardize=True)
amount_yeo_train = pt_yeojohnson.fit_transform(raw_amount_train)
amount_yeo_val = pt_yeojohnson.transform(df_val[['transaction_amount']].values)

# 2. Robust Scaler (Median & IQR, Fitted on Train Only)
robust_scaler = RobustScaler()
amount_robust_train = robust_scaler.fit_transform(raw_amount_train)
amount_robust_val = robust_scaler.transform(df_val[['transaction_amount']].values)

# 3. Quantile Transformer (Mapped to Normal & Uniform, Fitted on Train Only)
qt_normal = QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=RANDOM_STATE)
amount_qt_norm_train = qt_normal.fit_transform(raw_amount_train)
amount_qt_norm_val = qt_normal.transform(df_val[['transaction_amount']].values)

qt_uniform = QuantileTransformer(output_distribution='uniform', n_quantiles=1000, random_state=RANDOM_STATE)
amount_qt_unif_train = qt_uniform.fit_transform(raw_amount_train)

# 4. Winsorization (Clipping at 1st and 99th percentiles of Training Set)
lower_q1 = float(np.percentile(raw_amount_train, 1))
upper_q99 = float(np.percentile(raw_amount_train, 99))
amount_clipped_train = np.clip(raw_amount_train, lower_q1, upper_q99)
amount_clipped_val = np.clip(df_val[['transaction_amount']].values, lower_q1, upper_q99)

# 5. Missingness Indicator on risk_score
miss_indicator = MissingIndicator(features='missing-only')
risk_missing_train = miss_indicator.fit_transform(df_train[['risk_score']]).astype(int)
risk_missing_val = miss_indicator.transform(df_val[['risk_score']]).astype(int)

# Print Summary Statistics of Numerical Transformations
print("=" * 80)
print("NUMERICAL TRANSFORMATIONS STATISTICAL COMPARISON (TRAINING SET)")
print("=" * 80)
transform_summary = pd.DataFrame({
    'Representation': ['Raw Amount', 'Yeo-Johnson', 'Robust Scaler', 'Quantile Normal', 'Quantile Uniform', 'Winsorized (1-99%)'],
    'Mean': [raw_amount_train.mean(), amount_yeo_train.mean(), amount_robust_train.mean(), amount_qt_norm_train.mean(), amount_qt_unif_train.mean(), amount_clipped_train.mean()],
    'Median': [np.median(raw_amount_train), np.median(amount_yeo_train), np.median(amount_robust_train), np.median(amount_qt_norm_train), np.median(amount_qt_unif_train), np.median(amount_clipped_train)],
    'Std': [raw_amount_train.std(), amount_yeo_train.std(), amount_robust_train.std(), amount_qt_norm_train.std(), amount_qt_unif_train.std(), amount_clipped_train.std()],
    'Skewness': [
        float(stats.skew(raw_amount_train.ravel())),
        float(stats.skew(amount_yeo_train.ravel())),
        float(stats.skew(amount_robust_train.ravel())),
        float(stats.skew(amount_qt_norm_train.ravel())),
        float(stats.skew(amount_qt_unif_train.ravel())),
        float(stats.skew(amount_clipped_train.ravel()))
    ]
})
print(transform_summary.round(3))
print(f"\nMissingness Indicator on risk_score: {risk_missing_train.sum()} missing rows ({risk_missing_train.mean()*100:.2f}%)")
'''))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Distribution Visualizations (Standalone Figures)
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# VISUALIZING NUMERICAL DISTRIBUTIONS BEFORE AND AFTER TRANSFORMATION
# (Adhering to rule: Each chart has its own figure, no subplots, default styles)
# =============================================================================

# Chart 1: Raw Transaction Amount Distribution
plt.figure(figsize=(8, 5))
plt.hist(raw_amount_train, bins=60)
plt.title("Raw Transaction Amount Distribution (Severe Right Skew)")
plt.xlabel("Amount ($)")
plt.ylabel("Frequency")
plt.show()

# Chart 2: Yeo-Johnson Transformed Amount
plt.figure(figsize=(8, 5))
plt.hist(amount_yeo_train, bins=60)
plt.title(f"Yeo-Johnson Transformed Amount (Lambda = {pt_yeojohnson.lambdas_[0]:.3f})")
plt.xlabel("Transformed Value (Gaussian-like Scale)")
plt.ylabel("Frequency")
plt.show()

# Chart 3: Robust Scaler Transformed Amount
plt.figure(figsize=(8, 5))
plt.hist(amount_robust_train, bins=60)
plt.title("Robust Scaler Transformed Amount (Centered at Median, Scaled by IQR)")
plt.xlabel("Robust Z-Score")
plt.ylabel("Frequency")
plt.show()

# Chart 4: Quantile Transformed (Normal Output)
plt.figure(figsize=(8, 5))
plt.hist(amount_qt_norm_train, bins=60)
plt.title("Quantile Transformer (Mapped to Standard Normal Distribution)")
plt.xlabel("Theoretical Normal Quantiles")
plt.ylabel("Frequency")
plt.show()

# Chart 5: Quantile Transformed (Uniform Output)
plt.figure(figsize=(8, 5))
plt.hist(amount_qt_unif_train, bins=60)
plt.title("Quantile Transformer (Mapped to Uniform [0, 1] Distribution)")
plt.xlabel("Cumulative Probability / Percentile")
plt.ylabel("Frequency")
plt.show()
'''))

    # -------------------------------------------------------------------------
    # Cell 4: Code - Distribution-Aware Transformation Selector Heuristic
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# DISTRIBUTION-AWARE TRANSFORMATION SELECTION HEURISTIC
# =============================================================================

def recommend_numerical_transformation(series: pd.Series) -> Dict[str, Any]:
    """
    Automated statistical heuristic to determine the optimal mathematical
    transformation for a continuous numerical series based on skewness,
    kurtosis, outlier leverage, and domain constraints.
    
    Parameters
    ----------
    series : pd.Series
        Raw numerical feature data (training split only).
        
    Returns
    -------
    dict
        Diagnostic statistics and recommended transformation strategy.
    """
    clean_s = series.dropna()
    n = len(clean_s)
    if n < 30:
        return {'Strategy': 'StandardScaler', 'Reason': 'Sample size too small for non-parametric estimates.'}
        
    sk = float(stats.skew(clean_s))
    kurt = float(stats.kurtosis(clean_s))
    min_val = float(clean_s.min())
    q1 = float(clean_s.quantile(0.25))
    q3 = float(clean_s.quantile(0.75))
    iqr = q3 - q1
    outlier_pct = float(((clean_s < (q1 - 1.5 * iqr)) | (clean_s > (q3 + 1.5 * iqr))).mean() * 100.0)
    
    if abs(sk) < 0.75 and kurt < 2.0 and outlier_pct < 2.0:
        recommendation = 'StandardScaler'
        rationale = 'Distribution is approximately symmetric and thin-tailed; standard scaling preserves original linear scale.'
    elif outlier_pct > 5.0 and abs(sk) < 2.0:
        recommendation = 'RobustScaler'
        rationale = f'High outlier contamination ({outlier_pct:.1f}%); median and IQR resist leverage while maintaining relative order.'
    elif sk > 1.5 and min_val > 0:
        recommendation = 'PowerTransformer(Yeo-Johnson) or Log1p'
        rationale = f'Severe positive skew (skewness={sk:.2f}); power transformation compresses multiplicative variance into additive Gaussian symmetry.'
    elif abs(sk) > 3.0 or kurt > 10.0:
        recommendation = 'QuantileTransformer(output_distribution="normal")'
        rationale = f'Extreme heavy tail or complex multimodality (kurtosis={kurt:.2f}); quantile mapping enforces strict Gaussian margins.'
    else:
        recommendation = 'PowerTransformer(Yeo-Johnson)'
        rationale = f'Moderate non-normality (skewness={sk:.2f}); Yeo-Johnson handles general real-valued inputs gracefully.'
        
    return {
        'Feature': series.name,
        'Skewness': round(sk, 2),
        'Kurtosis': round(kurt, 2),
        'Min_Value': round(min_val, 2),
        'Outlier_Pct': round(outlier_pct, 2),
        'Recommended_Strategy': recommendation,
        'Rationale': rationale
    }

# Run diagnostic on key continuous training variables
for col in ['customer_age', 'annual_income', 'transaction_amount', 'account_tenure_days']:
    rec = recommend_numerical_transformation(df_train[col])
    print(f"Feature: {rec['Feature']}")
    print(f"  -> Skew: {rec['Skewness']} | Kurt: {rec['Kurtosis']} | Outliers: {rec['Outlier_Pct']}%")
    print(f"  -> Recommended: {rec['Recommended_Strategy']}")
    print(f"  -> Rationale  : {rec['Rationale']}\n")
'''))

    return cells
