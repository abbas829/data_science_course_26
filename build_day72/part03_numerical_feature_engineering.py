"""part03_numerical_feature_engineering.py
Week 11 Day 72 - Part 03:
Section 4: Numerical Feature Engineering:
4.1 Missing-Value Indicators
4.2 Scaling and Standardization
4.3 Logarithmic & Power Transformations
4.4 Outlier Handling (IQR & Winsorization)
4.5 Binning & Discretization (KBinsDiscretizer)
4.6 Ratios, Differences & Domain-Specific Features
Code Cell 04: Numerical Transformations & Outlier Handling in Action
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 4 Content
    md_sec4 = r"""# Section 4 — Numerical Feature Engineering

Continuous and numerical variables are the workhorses of tabular data. However, raw numerical measurements rarely adhere to Gaussian assumptions, often exhibit high skewness, contain sensor dropouts, and harbor extreme outliers.

---

## 4.1 Missing-Value Indicators: When Absence is Informative

In real-world data collection, missingness is rarely Missing Completely at Random (MCAR). In medical diagnostics, a missing lab test implies the physician deemed the condition unlikely; in credit underwriting, an unpopulated `years_in_business` field indicates a nascent startup.
- **The Imputation Fallacy:** Merely imputing the median substitutes an average value, erasing the predictive signal that the value was absent.
- **The Dual-Track Solution:** Impute the numerical value *and* append a binary indicator column $I_{\text{missing}} \in \{0, 1\}$.
- **Scikit-Learn Implementation:** `SimpleImputer(strategy='median', add_indicator=True)`.

---

## 4.2 Scaling and Standardization: Geometry and Optimization

Many machine learning estimators rely on distance metrics (k-NN, SVMs), dot products (Linear/Ridge/Lasso, Neural Networks), or gradient steps. If Feature A has range $[0, 1]$ and Feature B has range $[0, 1,000,000]$, gradient descent oscillates violently and distance metrics collapse along Feature B.

```
+----------------------------------------------------------------------------------------------------+
|                                    SCALING TECHNIQUES COMPARED                                     |
+----------------------------------------------------------------------------------------------------+
| Scaler               Formula                             Outlier Robustness  Target Model Families  |
+----------------------------------------------------------------------------------------------------+
| StandardScaler       z = (x - mu) / sigma                Low (distorted)     Ridge, Lasso, Logistic|
| MinMaxScaler         z = (x - min) / (max - min)         Very Low (squeezed) Neural Nets, k-NN     |
| RobustScaler         z = (x - Q2) / (Q3 - Q1)            High (IQR bounded)  Linear models w/ tails|
| Tree-Based Models    Threshold splits: I(x <= theta)     Completely Invariant Random Forest, LightGBM|
+----------------------------------------------------------------------------------------------------+
```

---

## 4.3 Logarithmic and Power Transformations

For variables with heavy right skewness (income, real estate prices, web traffic), extreme positive values exert disproportionate leverage on least-squares loss functions ($\sum (y - \hat{y})^2$).
1. **Natural Logarithm:** $z = \log(1 + x) = \text{np.log1p}(x)$, valid for $x \ge 0$.
2. **Box-Cox Transformation:** Parametric power transform $\frac{x^\lambda - 1}{\lambda}$, strictly requiring $x > 0$.
3. **Yeo-Johnson Transformation:** Extends power transforms to continuous real numbers including zero and negative values:
   $$
   \psi(\lambda, x) = \begin{cases} \frac{(x + 1)^\lambda - 1}{\lambda} & \text{if } \lambda \ne 0, x \ge 0 \\ \log(x + 1) & \text{if } \lambda = 0, x \ge 0 \\ -\frac{(-x + 1)^{2 - \lambda} - 1}{2 - \lambda} & \text{if } \lambda \ne 2, x < 0 \\ -\log(-x + 1) & \text{if } \lambda = 2, x < 0 \end{cases}
   $$

---

## 4.4 Outlier Handling: Truncation, Winsorization, and Robust Bounds

Automatically dropping outlier rows removes legitimate business edge cases and destroys data volume. In predictive systems, we prefer **leakage-safe Winsorization (clipping)**:
- Learn the lower bound $L = Q_1 - 1.5 \cdot \text{IQR}$ and upper bound $U = Q_3 + 1.5 \cdot \text{IQR}$ **strictly from the training set**.
- During `.transform()`, clip values to $[L, U]$: $x_{\text{clipped}} = \min(\max(x, L), U)$.

---

## 4.5 Binning and Discretization: Trade-Offs and Information Loss

Discretization converts continuous variables into discrete ordinal bins via `KBinsDiscretizer`:
- **Equal-Width:** Partitions $[x_{\min}, x_{\max}]$ into intervals of equal range. Sensitive to outliers.
- **Equal-Frequency (Quantile):** Partitions data so each bin contains approximately equal sample counts. Robust to skewness.
- **Caution:** Binning discards fine-grained continuous variance. It should be reserved for domain thresholds (e.g. Credit Score tiers) or non-linear step-function relationships.

---

## 4.6 Ratios, Differences, and Domain-Specific Features

Engineered domain features capture physical and economic equilibria:
- $\text{Price per Square Foot} = \frac{\text{Sale Price}}{\text{Area}}$ (Valuation density).
- $\text{Spending-to-Income Ratio} = \frac{\text{Monthly Spend}}{\text{Monthly Income}}$ (Financial leverage).
- $\text{Complaints per Month} = \frac{\text{Total Complaints}}{\text{Tenure Months}}$ (Discontent velocity).
- **Division-by-Zero Guardrail:** Always protect denominators using $\epsilon > 0$ or explicit masks:
  $$\text{ratio} = \frac{x_{\text{num}}}{\max(x_{\text{denom}}, \epsilon)}$$
"""
    cells.append(("markdown", md_sec4))

    # Code Cell 4: Numerical Transformations & Outlier Handling in Action
    code_num = """# Code Cell 04: Numerical Transformations & Outlier Handling in Action
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer, KBinsDiscretizer
from sklearn.impute import SimpleImputer

# Extract raw numerical features from Dataset A (House Prices)
X_num_raw = df_house[['area_sqft', 'dist_center_km', 'lot_frontage', 'garage_cars']].copy()

print("=" * 85)
print("NUMERICAL FEATURE ENGINEERING & TRANSFORMATIONS AUDIT")
print("=" * 85)

# 1. Missingness Indicator Demonstration
imputer_with_ind = SimpleImputer(strategy='median', add_indicator=True)
X_imputed = imputer_with_ind.fit_transform(X_num_raw)
n_indicators = X_imputed.shape[1] - X_num_raw.shape[1]
print(f"1. Missing-Value Imputation: Appended {n_indicators} binary missingness indicator column(s).")
print(f"   Original shape: {X_num_raw.shape} -> Imputed & Augmented shape: {X_imputed.shape}")
print("-" * 85)

# 2. Skewness Reduction via PowerTransformer (Yeo-Johnson)
dist_raw = df_house['dist_center_km'].values.reshape(-1, 1)
pt_yj = PowerTransformer(method='yeo-johnson')
dist_transformed = pt_yj.fit_transform(dist_raw)

skew_before = skew(dist_raw)[0]
skew_after = skew(dist_transformed)[0]
print("2. Power Transformation (Yeo-Johnson) on Distance to Center:")
print(f"   Skewness Before: {skew_before:+.4f} (Heavy Right Tail)")
print(f"   Skewness After:  {skew_after:+.4f} (Near-Gaussian Symmetry)")
print("-" * 85)

# 3. RobustScaler vs StandardScaler on Outlier-Injected Feature
lot_raw = df_house['lot_frontage'].dropna().values.reshape(-1, 1)
std_scaled = StandardScaler().fit_transform(lot_raw)
rob_scaled = RobustScaler().fit_transform(lot_raw)

print("3. Scaling Comparison on Feature with Extreme Outliers (Lot Frontage):")
print(f"   StandardScaler Mean = {std_scaled.mean():.2f}, Std = {std_scaled.std():.2f}, Max = {std_scaled.max():.2f}")
print(f"   RobustScaler   Median = {np.median(rob_scaled):.2f}, IQR = {np.percentile(rob_scaled, 75) - np.percentile(rob_scaled, 25):.2f}, Max = {rob_scaled.max():.2f}")
print("-" * 85)

# 4. Domain Ratio Engineering with Division-by-Zero Protection
eps = 1e-6
df_house['area_per_bed'] = df_house['area_sqft'] / np.maximum(df_house['bedrooms'], 1.0)
df_house['bed_to_bath'] = df_house['bedrooms'] / np.maximum(df_house['bathrooms'], 0.5)

print("4. Domain Feature Construction:")
print(f"   Engineered 'area_per_bed': Mean = {df_house['area_per_bed'].mean():.1f} sqft/bed (Min: {df_house['area_per_bed'].min():.1f}, Max: {df_house['area_per_bed'].max():.1f})")
print(f"   Engineered 'bed_to_bath':  Mean = {df_house['bed_to_bath'].mean():.2f} (Min: {df_house['bed_to_bath'].min():.2f}, Max: {df_house['bed_to_bath'].max():.2f})")
print("=" * 85)

# Visualizing Distribution Normalization (One chart per figure)
fig_num1, ax_n1 = plt.subplots(figsize=(7, 4.5))
ax_n1.hist(dist_raw, bins=35, edgecolor='black', alpha=0.7)
ax_n1.set_title(f"Raw Distance to City Center (Skewness = {skew_before:+.2f})")
ax_n1.set_xlabel("Distance (km)")
ax_n1.set_ylabel("Count")
ax_n1.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

fig_num2, ax_n2 = plt.subplots(figsize=(7, 4.5))
ax_n2.hist(dist_transformed, bins=35, edgecolor='black', alpha=0.7)
ax_n2.set_title(f"Yeo-Johnson Transformed Distance (Skewness = {skew_after:+.2f})")
ax_n2.set_xlabel("Normalized Transformed Values")
ax_n2.set_ylabel("Count")
ax_n2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_num))

    return cells
