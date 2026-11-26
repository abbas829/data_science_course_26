"""
part04_transformations_and_ranks.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Sections 16 to 25:
- Sec 16: Logarithmic Features (np.log1p, right skew, heavy tails, diminishing returns)
- Sec 17: Log Transformation Mathematical Interpretation (log-level, level-log, log-log)
- Sec 18: Power Transformations (Box-Cox vs Yeo-Johnson via PowerTransformer)
- Sec 19: Quantile Transformations (QuantileTransformer uniform vs normal, benefits & distortion)
- Sec 20: Rank Features (Percentile rank, rank(pct=True), tie breaking)
- Sec 21: Quantile Features (pd.qcut, equal frequency, train-to-test leakage risk)
- Sec 22: Numerical Binning (pd.cut vs pd.qcut vs Domain FICO cutoffs)
- Sec 23: Z-Score Features (Preprocessing scaling vs anomaly signal feature)
- Sec 24: Deviation from Mean (Absolute vs relative deviation)
- Sec 25: Deviation from Median (Robust deviations using median & MAD)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 22: Section 16 & 17 — Log Features & Mathematical Interpretation
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 16. Log Features & 17. Log Transformation Interpretation

### 16. The Logarithmic Transformation ($\ln(1 + x)$)
When numerical variables span multiple orders of magnitude or follow heavy-tailed distributions (income, transaction volume, balances), standard models struggle with high-leverage outliers.

We use `np.log1p(x)`:
$$\text{log1p}(x) = \ln(1 + x)$$
* **Zero Safeguard**: For $x=0$, $\ln(1+0) = 0$. Avoids undefined $\ln(0) \to -\infty$.
* **Diminishing Returns**: Compresses huge values while expanding discrimination among smaller values.

---

### 17. Mathematical Interpretation of Coefficients in Log Models
In linear and logistic regression models, transforming variables changes the interpretation of weights $\beta$:

```text
========================================================================================================
MODEL SPECIFICATION          EQUATION                                 COEFFICIENT INTERPRETATION
========================================================================================================
Level-Level                  y = β₀ + β₁ x                            A 1 unit change in x changes y by β₁ units
Level-Log                    y = β₀ + β₁ ln(x)                        A 1% increase in x changes y by (β₁ / 100) units
Log-Level                    ln(y) = β₀ + β₁ x                        A 1 unit increase in x changes y by (100 × β₁)%
Log-Log (Elasticity)         ln(y) = β₀ + β₁ ln(x)                    A 1% increase in x changes y by β₁%
========================================================================================================
```

* **Example in Credit Risk (Level-Log)**: If log-odds of repayment scales with $\beta \ln(\text{income})$, doubling income (a 100% increase) produces a constant incremental improvement in solvency, regardless of whether income increases from $\$20k \to \$40k$ or from $\$200k \to \$400k$.
"""))

    # -------------------------------------------------------------------------
    # CELL 23: Code for Log Transforms and Visualization
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Log Transformation Implementation and Comparison
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def engineer_log_features(df: pd.DataFrame) -> pd.DataFrame:
    # Apply safe log1p transformation to heavy-tailed positive features
    feats = pd.DataFrame(index=df.index)
    
    feats['log_annual_income'] = np.log1p(np.maximum(df['annual_income'], 0.0))
    feats['log_debt'] = np.log1p(np.maximum(df['debt'], 0.0))
    feats['log_monthly_spend'] = np.log1p(np.maximum(df['monthly_spend'], 0.0))
    feats['log_account_balance'] = np.log1p(np.maximum(df['account_balance'], 0.0))
    feats['log_transactions'] = np.log1p(np.maximum(df['num_transactions'], 0.0))
    
    return feats

df_log_sample = engineer_log_features(df_master)

print("Distribution Comparison for Annual Income:")
print(f"  Raw Income   -> Mean: ${df_master['annual_income'].mean():,.2f}, Std: ${df_master['annual_income'].std():,.2f}, Skewness: {stats.skew(df_master['annual_income']):.3f}")
print(f"  Log1p Income -> Mean: {df_log_sample['log_annual_income'].mean():.2f}, Std: {df_log_sample['log_annual_income'].std():.2f}, Skewness: {stats.skew(df_log_sample['log_annual_income']):.3f}")

# Distribution Chart (Matplotlib, single figure, default style)
fig = plt.figure(figsize=(9, 5))
plt.hist(df_log_sample['log_annual_income'], bins=50, edgecolor='black', alpha=0.7)
plt.title('Log1p-Transformed Annual Income Distribution (Near Gaussian)')
plt.xlabel('log1p(Annual Income)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CELL 24: Section 18 — Power Transformations (Box-Cox vs Yeo-Johnson)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 18. Power Transformations: Box-Cox vs. Yeo-Johnson

Power transformations map non-normal features to approximate Gaussian distributions via parameter $\lambda$:

### 1. Box-Cox (Strictly Positive: $x > 0$)
$$y^{(\lambda)} = \begin{cases} \frac{x^\lambda - 1}{\lambda} & \text{if } \lambda \ne 0 \\ \ln(x) & \text{if } \lambda = 0 \end{cases}$$
* **Limitation**: Cannot accept zero or negative values. Fails on debt or balances where zero is prevalent.

---

### 2. Yeo-Johnson (All Real Numbers: $\mathbb{R}$)
$$y^{(\lambda)} = \begin{cases}
\frac{(x + 1)^\lambda - 1}{\lambda} & \text{if } \lambda \ne 0, x \ge 0 \\
\ln(x + 1) & \text{if } \lambda = 0, x \ge 0 \\
-\frac{(-x + 1)^{2 - \lambda} - 1}{2 - \lambda} & \text{if } \lambda \ne 2, x < 0 \\
-\ln(-x + 1) & \text{if } \lambda = 2, x < 0
\end{cases}$$
* **Production Advantage**: Seamlessly processes zero and negative entries without artificial constants!
"""))

    # -------------------------------------------------------------------------
    # CELL 25: Code for Power Transformations
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Scikit-Learn PowerTransformer Demonstration
from sklearn.preprocessing import PowerTransformer

# Compare Box-Cox (requires strictly positive) vs Yeo-Johnson on Annual Income
pt_boxcox = PowerTransformer(method='box-cox', standardize=True)
income_pos = df_master[['annual_income']].copy()
boxcox_income = pt_boxcox.fit_transform(income_pos)

pt_yeojohnson = PowerTransformer(method='yeo-johnson', standardize=True)
# Yeo-Johnson handles zero-inflated variables like debt directly
yj_debt = pt_yeojohnson.fit_transform(df_master[['debt']])

print(f"Box-Cox Optimal Lambda for Annual Income : {pt_boxcox.lambdas_[0]:.4f}")
print(f"Yeo-Johnson Optimal Lambda for Debt      : {pt_yeojohnson.lambdas_[0]:.4f}")
print(f"Debt Raw Skew: {stats.skew(df_master['debt']):.3f} -> Yeo-Johnson Transformed Skew: {stats.skew(yj_debt.ravel()):.3f}")
"""))

    # -------------------------------------------------------------------------
    # CELL 26: Section 19 — Quantile Transformations
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 19. Quantile Transformations

`QuantileTransformer` applies a non-parametric mapping by calculating the empirical cumulative distribution function (CDF) and projecting onto a uniform or normal distribution:
$$F(x) = P(X \le x) \sim \mathcal{U}(0, 1) \quad \xrightarrow{\Phi^{-1}} \quad \mathcal{N}(0, 1)$$

* **Superpower**: Completely neutralizes extreme outliers. The most extreme value is mapped to the 99.9th percentile.
* **Severe Drawback / Information Distortion**:
  * Destroys linear distances and relative cluster spacing.
  * Flattens bimodal or multimodal distributions into a uniform or standard normal shape, erasing authentic physical clustering.
  * May introduce high variance in small sample sizes ($N < 1,000$).
"""))

    # -------------------------------------------------------------------------
    # CELL 27: Code for Quantile Transformations
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# QuantileTransformer: Uniform vs Normal Mapping
from sklearn.preprocessing import QuantileTransformer

qt_uniform = QuantileTransformer(output_distribution='uniform', random_state=42, n_quantiles=1000)
qt_normal = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=1000)

income_uniform = qt_uniform.fit_transform(df_master[['annual_income']])
income_normal = qt_normal.fit_transform(df_master[['annual_income']])

print("Quantile Transformation Output Ranges:")
print(f"  Uniform: Min={income_uniform.min():.4f}, Max={income_uniform.max():.4f}, Mean={income_uniform.mean():.4f}")
print(f"  Normal : Min={income_normal.min():.4f}, Max={income_normal.max():.4f}, Std={income_normal.std():.4f}")
"""))

    # -------------------------------------------------------------------------
    # CELL 28: Section 20, 21 & 22 — Rank Features, Quantiles & Binning
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 20. Rank Features, 21. Quantile Features & 22. Numerical Binning

### 20. Percentile Rank Features
`df[col].rank(pct=True)` converts raw numbers into their fractional rank within $[0, 1]$:
* **Invariance**: Monotonically invariant to nonlinear scaling.
* **Tie Handling**: Defaults to `'average'`, which evenly distributes ties (e.g., zero-inflation).

---

### 21. Quantile Discretization (`pd.qcut`)
Divides data into $K$ equal-frequency buckets (e.g., quartiles, deciles).
* **Leakage Warning**: Bin edges must be computed strictly on training data! Applying `pd.qcut` directly to the entire dataset leaks validation distribution quantiles.

---

### 22. Numerical Binning: `pd.cut` vs `pd.qcut` vs Domain Tiers
* `pd.cut`: Equal-width intervals ($[a, b], [b, c]$). Sensitive to outliers.
* `pd.qcut`: Equal-count intervals ($25\%, 50\%, 75\%$). Outlier-robust.
* **Domain Bins (Recommended)**: Industry-standard thresholds, such as credit bureaus:
  * Very Poor ($[300, 579]$), Fair ($[580, 669]$), Good ($[670, 739]$), Very Good ($[740, 799]$), Exceptional ($[800, 850]$).
"""))

    # -------------------------------------------------------------------------
    # CELL 29: Code for Ranks, Quantiles, and Safe Discretization
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Rank and Domain-Binning Implementation
def engineer_ranks_and_bins(df: pd.DataFrame) -> pd.DataFrame:
    # Create percentile ranks and domain-standard credit score tiers
    feats = pd.DataFrame(index=df.index)
    
    # 1. Percentile Ranks (0.0 to 1.0)
    feats['income_percentile_rank'] = df['annual_income'].rank(pct=True, method='average')
    feats['debt_percentile_rank'] = df['debt'].rank(pct=True, method='average')
    feats['credit_percentile_rank'] = df['credit_score'].rank(pct=True, method='average')
    
    # 2. Industry Standard FICO Credit Score Bins (Categorical & Ordinal Code)
    fico_bins = [300, 580, 670, 740, 800, 851]
    fico_labels = ['Poor', 'Fair', 'Good', 'VeryGood', 'Exceptional']
    
    feats['fico_tier'] = pd.cut(df['credit_score'], bins=fico_bins, labels=fico_labels, right=False)
    feats['fico_tier_code'] = feats['fico_tier'].cat.codes
    
    return feats

df_ranks_sample = engineer_ranks_and_bins(df_master.head(6))
print("Sample Ranks and Domain Credit Bins:")
print(df_ranks_sample.to_string())
"""))

    # -------------------------------------------------------------------------
    # CELL 30: Section 23, 24 & 25 — Z-Scores & Deviations from Mean/Median
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 23. Z-Score Features, 24. Deviation from Mean & 25. Deviation from Median

### 23. Z-Score: Preprocessing vs. Feature Engineering
* **Preprocessing Z-Score**: Centers and scales the entire column to $\mathcal{N}(0, 1)$ so optimization algorithms (SGD) converge efficiently.
* **Engineered Z-Score**: Creating features like:
  $$\text{extreme\_debt\_flag} = \mathbb{I}(z_{\text{debt}} > 2.5) \quad \text{or} \quad \text{excess\_debt\_zscore} = \max(0, \frac{\text{debt} - \mu}{\sigma} - 1.5)$$
  This captures anomaly intensity as a distinct non-linear signal.

---

### 24. Deviation from Mean vs. 25. Robust Deviation from Median
* **Parametric Mean Deviation**: $\Delta_{\mu} = x - \mu$. Distorted by extreme outliers in heavy-tailed distributions.
* **Robust Median Deviation**: $\Delta_{\text{median}} = x - \text{median}(X)$. For skewed variables like income, the median represents true typical behavior, making $x - \text{median}$ much more representative of individual financial surplus.
* **Median Absolute Deviation (MAD) Normalization**:
  $$\text{Robust } z = \frac{x - \text{median}}{1.4826 \times \text{MAD}}$$
"""))

    # -------------------------------------------------------------------------
    # CELL 31: Code for Deviations from Mean and Median
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Deviation from Mean and Median Implementation
def engineer_deviations(df: pd.DataFrame, stats_dict: dict = None) -> tuple:
    # Compute parametric and robust median deviations with optional learned statistics
    feats = pd.DataFrame(index=df.index)
    
    if stats_dict is None:
        stats_dict = {
            'income_mean': float(df['annual_income'].mean()),
            'income_median': float(df['annual_income'].median()),
            'income_mad': float(np.median(np.abs(df['annual_income'] - df['annual_income'].median()))),
            'spend_mean': float(df['monthly_spend'].mean()),
            'spend_median': float(df['monthly_spend'].median())
        }
        
    # Parametric deviations
    feats['income_dev_from_mean'] = df['annual_income'] - stats_dict['income_mean']
    feats['spend_dev_from_mean'] = df['monthly_spend'] - stats_dict['spend_mean']
    
    # Robust median deviations
    feats['income_dev_from_median'] = df['annual_income'] - stats_dict['income_median']
    feats['spend_dev_from_median'] = df['monthly_spend'] - stats_dict['spend_median']
    
    # MAD-scaled robust z-score
    mad_denom = max(stats_dict['income_mad'] * 1.4826, 1.0)
    feats['income_robust_zscore'] = feats['income_dev_from_median'] / mad_denom
    
    return feats, stats_dict

df_dev_sample, learned_stats = engineer_deviations(df_master.head(5))
print("Learned Central Statistics:")
for k, v in learned_stats.items():
    print(f"  {k}: {v:,.2f}")
print("\nEngineered Deviations:")
print(df_dev_sample.to_string())
"""))

    return cells
