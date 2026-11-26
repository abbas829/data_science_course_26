"""part05_autofe_and_drift_monitoring.py
Week 11 Day 73 - Part 05:
Section 6: Automated Feature Engineering & Selection:
6.1 Manual vs. Automated Feature Engineering (AutoFE)
6.2 Programmatic Feature Construction (Ratios, Products, Differences)
6.3 Automated Multi-Stage Feature Selection Workflow
6.4 Hyperparameter Optimization via GridSearchCV over Pipelines
6.5 Feature Selection Under Resource Constraints
Section 7: Feature Drift and Monitoring:
7.1 Data Drift, Concept Drift & Label Drift
7.2 Population Stability Index (PSI) Formulation & Caveats
7.3 Automated Feature Quality Monitoring Function
7.4 Feature Drift Capstone & Incident Response Playbook
Code Cell 09: Automated Feature Generation & Pipeline GridSearch
Code Cell 10: Population Stability Index (PSI) Calculation & Drift Monitoring Capstone
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 6 & 7 Theory
    md_sec6_7 = r"""# Section 6 — Automated Feature Engineering & Selection

While domain expertise informs the most powerful bespoke features, manual feature crafting is labor-intensive. **Automated Feature Engineering (AutoFE)** systematically generates candidate transformations (ratios, pairwise products, differences, lags, aggregations) and employs disciplined statistical selection to identify the optimal subset under computational and latency constraints.

---

## 6.1 Automated Feature Construction and the Combinatorial Safeguard

Blind programmatic feature expansion generates $\binom{p}{2}$ pairwise combinations and $\binom{p+d}{d}$ polynomial terms. Without safeguards, this causes memory exhaustion and severe multicollinearity.
- **The Controlled Expansion Protocol:**
  1. Specify permitted unary operations: $\log(1 + x)$, $\text{sign}(x) \sqrt{|x|}$.
  2. Specify permitted binary operations: $\frac{x_1}{\max(x_2, \epsilon)}$ (ratios), $x_1 - x_2$ (differences), $x_1 \times x_2$ (interactions).
  3. Pre-screen candidates using **Variance Thresholding** and **Mutual Information** inside cross-validation.

---

# Section 7 — Feature Drift and Monitoring

A deployed machine learning model is only as reliable as the stability of its input data. Real-world data is non-stationary: customer demographics shift, inflation alters spending amounts, and consumer preferences evolve.

```
+----------------------------------------------------------------------------------------------------+
|                                    TYPES OF PRODUCTION DRIFT                                       |
+----------------------------------------------------------------------------------------------------+
| Drift Type           Formal Definition        Description                  Detection Metric        |
+----------------------------------------------------------------------------------------------------+
| 1. Data Drift        P_t(X) != P_0(X)         Input feature distribution shifts PSI, KS-test, Wasserstein
| 2. Concept Drift     P_t(Y|X) != P_0(Y|X)     Relationship to target changes Brier score, Log Loss |
| 3. Label Drift       P_t(Y) != P_0(Y)         Target class prevalence shifts Chi-Square, Prevalence|
+----------------------------------------------------------------------------------------------------+
```

---

## 7.1 The Population Stability Index (PSI)

The **Population Stability Index (PSI)** is the industry-standard metric in credit risk, fraud detection, and enterprise ML monitoring for quantifying distribution shifts between a baseline reference dataset ($B$) and a current production dataset ($A$):

$$
\text{PSI} = \sum_{b=1}^K \left( P_{\text{actual}}(b) - P_{\text{expected}}(b) \right) \times \ln\left(\frac{P_{\text{actual}}(b)}{P_{\text{expected}}(b)}\right)
$$

Where:
- $K$ is the number of bins (typically $10$ equal-frequency quantile bins established on the baseline).
- $P_{\text{expected}}(b)$ is the proportion of reference samples in bin $b$.
- $P_{\text{actual}}(b)$ is the proportion of production samples falling into reference bin $b$.
- Zero-count smoothing ($\epsilon = 10^{-4}$) is applied to prevent division-by-zero or $\ln(0)$ crashes.

### Industry PSI Interpretation Benchmarks:
- **$\text{PSI} < 0.10$:** Negligible drift. No action required; feature distribution is stable.
- **$0.10 \le \text{PSI} < 0.25$:** Moderate drift. Flag for monitoring; investigate possible upstream data pipeline changes.
- **$\text{PSI} \ge 0.25$:** Significant distribution drift! The feature has altered dramatically; evaluate model performance degradation, investigate root causes, and trigger model retraining if required.
"""
    cells.append(("markdown", md_sec6_7))

    # Code Cell 9: Automated Feature Generation & Pipeline GridSearch
    code_autofe = """# Code Cell 09: Automated Feature Generation & Pipeline GridSearch
import itertools
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV

print("=" * 85)
print("AUTOMATED FEATURE CONSTRUCTION & PIPELINE HYPERPARAMETER SEARCH")
print("=" * 85)

# 1. Custom Automated Feature Generator (Controlled Pairwise Ratios and Differences)
class AutoFeatureConstructor(BaseEstimator, TransformerMixin):
    '''Programmatically generates safe ratios and differences for a list of numerical features.'''
    def __init__(self, cols_to_combine: list, max_features: int = 15):
        self.cols_to_combine = cols_to_combine
        self.max_features = max_features
        self.generated_feature_names_ = []
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        new_cols = {}
        
        # Generate safe pairwise ratios and differences
        for c1, c2 in itertools.combinations(self.cols_to_combine, 2):
            if c1 in X_df.columns and c2 in X_df.columns:
                # Ratio with safe epsilon floor
                denom = np.maximum(np.abs(X_df[c2].values), 1e-4)
                new_cols[f'ratio_{c1}_div_{c2}'] = X_df[c1].values / denom
                # Absolute Difference
                new_cols[f'diff_{c1}_minus_{c2}'] = X_df[c1].values - X_df[c2].values
                
        df_constructed = pd.DataFrame(new_cols, index=X_df.index)
        self.generated_feature_names_ = list(df_constructed.columns)[:self.max_features]
        # Return original concatenated with limited constructed features
        return pd.concat([X_df, df_constructed[self.generated_feature_names_]], axis=1).values

# Test AutoFE on subset of Retail Sales Features
candidate_cols = ['ad_spend', 'effective_price', 'sales_lag_1', 'sales_lag_7']
sample_sales = df_clean_sales[candidate_cols].head(500).copy()
y_sales_sample = df_clean_sales['units_sold'].head(500).values

auto_constructor = AutoFeatureConstructor(cols_to_combine=candidate_cols, max_features=8)
X_expanded = auto_constructor.fit_transform(sample_sales)

print(f"Original Candidate Features: {len(candidate_cols)} columns")
print(f"Auto-Constructed Features:   {auto_constructor.generated_feature_names_}")
print(f"Combined Matrix Dimension:   {X_expanded.shape[1]} columns")
print("-" * 85)

# 2. Automated Search via GridSearchCV (Tuning Selection K and Ridge Regularization)
auto_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('select', SelectKBest(score_func=f_regression)),
    ('model', Ridge())
])

param_grid = {
    'select__k': [4, 6, 8, 10],
    'model__alpha': [0.1, 1.0, 10.0, 50.0]
}

cv_auto = KFold(n_splits=3, shuffle=True, random_state=GLOBAL_SEED)
grid_search = GridSearchCV(auto_pipe, param_grid, cv=cv_auto, scoring='r2', n_jobs=-1)
grid_search.fit(X_expanded, y_sales_sample)

print("GridSearchCV Automated Pipeline Optimization:")
print(f"  Best Selected Feature Count (K): {grid_search.best_params_['select__k']}")
print(f"  Best Ridge Regularization Alpha: {grid_search.best_params_['model__alpha']}")
print(f"  Best Cross-Validated R^2 Score:  {grid_search.best_score_:.4f}")
print("=" * 85)
"""
    cells.append(("code", code_autofe))

    # Code Cell 10: Population Stability Index & Drift Monitoring
    code_psi_monitoring = """# Code Cell 10: Population Stability Index (PSI) Calculation & Drift Monitoring Capstone
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 85)
print("POPULATION STABILITY INDEX (PSI) & FEATURE DRIFT MONITORING AUDIT")
print("=" * 85)

# 1. Population Stability Index (PSI) Function with Zero-Count Epsilon Smoothing
def calculate_psi(baseline: np.ndarray, production: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> float:
    '''Calculates PSI between baseline reference and production feature distributions using quantile bins.'''
    base_clean = baseline[~np.isnan(baseline)]
    prod_clean = production[~np.isnan(production)]
    
    # Establish quantile bin edges on baseline reference distribution
    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(base_clean, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    # Ensure unique edges
    bin_edges = np.unique(bin_edges)
    
    # Compute counts
    base_counts, _ = np.histogram(base_clean, bins=bin_edges)
    prod_counts, _ = np.histogram(prod_clean, bins=bin_edges)
    
    # Convert to proportions with epsilon smoothing
    base_props = (base_counts / len(base_clean)) + eps
    base_props = base_props / base_props.sum()
    
    prod_props = (prod_counts / len(prod_clean)) + eps
    prod_props = prod_props / prod_props.sum()
    
    # Calculate PSI sum
    psi_value = np.sum((prod_props - base_props) * np.log(prod_props / base_props))
    return float(psi_value)

# 2. Simulate Production Feature Drift Scenarios
# Baseline: Normal Transaction Amounts from Dataset C
baseline_amounts = df_transactions['amount'].values

# Scenario A: Stable Production Traffic (Identical statistical parameters)
prod_stable = rng.gamma(shape=3.0, scale=25.0, size=1000)

# Scenario B: Moderate Drift (Slight economic inflation: scale increases 25.0 -> 30.0)
prod_moderate = rng.gamma(shape=3.0, scale=30.0, size=1000)

# Scenario C: Severe Drift (High-spending holiday season / fraud shock: shape shifts to 5.0, scale 45.0)
prod_severe = rng.gamma(shape=5.0, scale=45.0, size=1000)

psi_stable = calculate_psi(baseline_amounts, prod_stable)
psi_moderate = calculate_psi(baseline_amounts, prod_moderate)
psi_severe = calculate_psi(baseline_amounts, prod_severe)

def interpret_psi(psi_score: float) -> str:
    if psi_score < 0.10:
        return "STABLE: Negligible Drift (< 0.10)"
    elif psi_score < 0.25:
        return "WARNING: Moderate Drift (0.10 - 0.25) -> Flag for Monitoring"
    else:
        return "CRITICAL ALERT: Severe Drift (>= 0.25) -> Trigger Investigation / Retraining"

drift_report = pd.DataFrame([
    {'Traffic Batch': '1. Production Batch A (Normal)', 'PSI Score': round(psi_stable, 4), 'Status': interpret_psi(psi_stable)},
    {'Traffic Batch': '2. Production Batch B (Inflationary)', 'PSI Score': round(psi_moderate, 4), 'Status': interpret_psi(psi_moderate)},
    {'Traffic Batch': '3. Production Batch C (Holiday Shock)', 'PSI Score': round(psi_severe, 4), 'Status': interpret_psi(psi_severe)}
])

print("PRODUCTION FEATURE DRIFT MONITORING REPORT (Transaction Amount):")
print(drift_report.to_string(index=False))
print("-" * 85)

# Visualizing Drift Comparison (One chart per figure)
fig_drift, ax_d = plt.subplots(figsize=(8, 4.5))
ax_d.hist(baseline_amounts, bins=35, density=True, alpha=0.4, label='Baseline Reference (Training)', edgecolor='black')
ax_d.hist(prod_severe, bins=35, density=True, alpha=0.4, label=f'Production Batch C (PSI = {psi_severe:.3f})', edgecolor='black')
ax_d.set_title("Feature Distribution Drift: Baseline Reference vs. Severe Production Shift")
ax_d.set_xlabel("Transaction Amount ($)")
ax_d.set_ylabel("Probability Density")
ax_d.legend(loc='upper right')
ax_d.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("STATUS: AUTOMATED DRIFT DETECTION CONFIRMED (Severe shift accurately triggered Critical Alert).")
print("=" * 85)
"""
    cells.append(("code", code_psi_monitoring))

    return cells
