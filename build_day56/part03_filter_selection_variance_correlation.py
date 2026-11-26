"""
part03_filter_selection_variance_correlation.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 6: Feature Selection Fundamentals (Filter vs Wrapper vs Embedded taxonomy & comparison table)
- Part 7: Variance Filtering, Correlation Analysis, Training-Only Pruning, Multicollinearity & VIF
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 6: Feature Selection Fundamentals
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 6: Feature Selection Fundamentals

Feature selection is the process of identifying a subset of relevant, informative, and non-redundant features from an expanded candidate space to construct an optimal learning model.

### The Tripartite Taxonomy of Feature Selection
Feature selection algorithms belong to three primary paradigms:
1. **Filter Methods:** Evaluate individual features or subsets using intrinsic statistical properties (variance, correlation, mutual information, hypothesis tests) *before* fitting any predictive model.
2. **Wrapper Methods:** Treat the predictive model as a black box evaluation engine. Repeatedly train and evaluate models on varying feature subsets (e.g., RFE, RFECV, Forward/Backward Stepwise Selection) to find the subset optimizing a target metric.
3. **Embedded Methods:** Perform feature selection directly during the model fitting procedure. The algorithm penalizes model complexity or calculates intrinsic feature importance during optimization (e.g., $L_1$ Lasso regularized logistic regression, decision tree split impurity reduction).

---

### Comparative Evaluation Matrix
| Dimension | Filter Methods | Wrapper Methods | Embedded Methods |
| :--- | :--- | :--- | :--- |
| **Core Idea** | Statistical scoring independent of model | Iterative search using model validation feedback | Selection integrated into model optimization |
| **Model Independence** | 100% agnostic | Dependent on chosen estimator | Model-specific ($L_1$, trees) |
| **Computational Cost** | Very Low: $\mathcal{O}(N \cdot p)$ | Very High: $\mathcal{O}(K \cdot N \cdot p^2)$ | Moderate: $\mathcal{O}(N \cdot p \cdot \text{epochs})$ |
| **Feature Interactions** | Ignored by univariate filters | Captured through model evaluation | Captured through tree splits or non-linear terms |
| **Overfitting Risk** | Minimal | High (especially with small sample size $N$) | Moderate (controlled by regularization hyperparameter) |
| **Scalability** | Scales to millions of rows and features | Limited to small/moderate feature spaces | Scales well to large tabular datasets |
| **Interpretability** | Transparent statistical tests ($p$-values, $r$) | Clear metric trajectory per iteration | Direct weight sparsity or split importance |
| **Data Leakage Risk** | High if fitted before split | Extreme if evaluated without outer CV | High if regularization tuned on test split |

---

### The Fundamental Rule: Feature Selection Must Occur Inside the Training Pipeline
> [!CAUTION]
> **Selection Bias & Freedman's Paradox:**
> A classic disaster in applied machine learning occurs when a practitioner computes correlation or mutual information on the **entire dataset (all $N$ rows)**, selects the top 20 features, splits the data into train/test, and trains a model.
>
> If you evaluate 1,000 completely random, uninformative noise features against a random binary target across 10,000 samples, roughly 50 features will exhibit statistically significant correlation ($p < 0.05$) purely by chance. If you filter to those 50 features before splitting, a standard logistic regression model will report an apparent training and testing accuracy $> 80\%$, despite the features containing zero true signal.
>
> **The Golden Law:** Feature selection parameters (variance thresholds, correlation masks, ANOVA scores, and model weights) must be **learned strictly on training data** and applied as static transformations to validation and test data.
"""))

    # -------------------------------------------------------------------------
    # PART 7: Variance and Correlation-Based Selection
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 7: Variance and Correlation-Based Selection

### 7.1 Variance Thresholding
The simplest filter method is the **Variance Threshold**. It calculates the empirical variance of each feature and eliminates any column where $\sigma^2 \le \tau$.

#### Mathematical Mechanics
For a continuous feature $X$:
$$\sigma^2 = \frac{1}{N} \sum_{i=1}^N (x_i - \bar{x})^2$$

For a binary Bernoulli feature $X \in \{0, 1\}$ with probability $p = P(X = 1)$:
$$\sigma^2 = p(1 - p)$$
If a binary indicator has $p = 0.001$ (occurs once per 1,000 transactions):
$$\sigma^2 = 0.001 \times 0.999 = 0.000999$$
Setting a threshold of $\tau = 0.01$ would discard any binary feature with fewer than $\approx 1\%$ positive frequency.

#### Crucial Nuance: Low Variance $\ne$ Low Predictive Value
* In fraud detection, an extremely rare flag (e.g., `is_sanctioned_country`) might be $1$ in only $0.05\%$ of transactions. Its variance is tiny ($\approx 0.0005$), yet when present, it guarantees a $100\%$ fraud probability!
* Conversely, standard scaling ($z$-score standardization) forces all numerical features to have variance $\sigma^2 = 1.0$, rendering raw variance filtering meaningless after standardization.
* **Best Practice:** Apply `VarianceThreshold` strictly on unscaled raw or non-negative numerical data to catch constants ($\tau = 0.0$) or near-constants ($\tau = 0.0001$).
"""))

    cells.append(("code", """# Demonstration: Variance Thresholding Behavior on Numerical & Binary Columns
from sklearn.feature_selection import VarianceThreshold

# Extract numeric training columns from our sanitized dataset
num_cols = df_train_sanitized.select_dtypes(include=[np.number]).columns.drop('is_fraud')
X_num_train = df_train_sanitized[num_cols].dropna()

# Compute raw variances
variances = X_num_train.var()
var_df = pd.DataFrame({
    'feature': variances.index,
    'variance': variances.values
}).sort_values('variance', ascending=True).reset_index(drop=True)

print("--- Empirical Feature Variances (Raw Unscaled) ---")
display(var_df.head(10))

# Test VarianceThreshold with a conservative threshold tau = 1e-4
selector_var = VarianceThreshold(threshold=1e-4)
selector_var.fit(X_num_train)
retained_features = X_num_train.columns[selector_var.get_support()].tolist()
dropped_features = set(X_num_train.columns) - set(retained_features)

print(f"Features Retained by VarianceThreshold ({len(retained_features)}/{len(X_num_train.columns)}): {retained_features}")
print(f"Features Dropped: {list(dropped_features) if dropped_features else 'None (All non-constant features retained)'}")
"""))

    cells.append(("markdown", """### 7.2 Correlation Analysis: Pearson vs. Spearman & Redundancy Pruning

Correlation quantifies the bivariate linear or monotonic relationship between two variables.
1. **Pearson Correlation ($r$):**
   $$r_{xy} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$$
   Assumes continuous, normally distributed variables and measures strict linear co-movement. Highly sensitive to extreme outliers.
2. **Spearman Rank Correlation ($\rho$):**
   $$\rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}$$
   Computes Pearson correlation on the ranks of the data. Captures non-linear monotonic relationships and is robust to heavy-tailed distributions.

#### Correlation $\ne$ Redundancy
Two features can have high pairwise correlation ($r = 0.85$) while still containing complementary variance:
* Example: `amount` and `historical_avg_amount` are naturally correlated ($r \approx 0.75$). However, their **ratio** (`amount / historical_avg_amount`) reveals abnormal spending bursts that neither feature can explain alone.
* **Indiscriminately dropping correlated predictors can degrade gradient-boosted trees and neural networks.**

#### Production-Grade Training-Only Correlation Pruning Policy
When two features exhibit extreme collinearity ($|r| > 0.85$), one should be pruned to stabilize linear model coefficients and reduce dimensionality. We implement a pruning algorithm with an explicit retention policy:
* **Retention Policy:** Between feature $A$ and feature $B$, retain the feature with higher absolute correlation with the target $y$.
"""))

    cells.append(("code", """# Training-Only Correlation Matrix & Production-Grade Correlation Pruning Algorithm

def compute_pairwise_correlation(df: pd.DataFrame, method: str = 'pearson') -> pd.DataFrame:
    \"\"\"Computes pairwise correlation matrix for numerical features.\"\"\"
    numeric_df = df.select_dtypes(include=[np.number])
    return numeric_df.corr(method=method)

def prune_correlated_features(
    X_train: pd.DataFrame,
    y_train: Optional[pd.Series] = None,
    threshold: float = 0.85,
    method: str = 'pearson'
) -> Tuple[List[str], List[Dict[str, Any]]]:
    \"\"\"
    Identifies and prunes collinear feature pairs (|r| > threshold) on training data.
    Retention Policy:
      - If y_train is provided, retains the feature having higher absolute correlation with y.
      - If y_train is None, retains the feature with lower missingness or lower column index.
    Returns:
      - retained_cols: List of preserved feature names
      - prune_log: Detailed audit trail of dropped features and rationale
    \"\"\"
    corr_matrix = X_train.corr(method=method).abs()
    cols = list(X_train.columns)
    
    # Calculate target correlation if target provided
    target_corrs = {}
    if y_train is not None:
        y_clean = y_train.fillna(0)
        for col in cols:
            s_clean = X_train[col].fillna(X_train[col].median() if not X_train[col].isna().all() else 0)
            if s_clean.std() > 1e-9 and y_clean.std() > 1e-9:
                target_corrs[col] = abs(stats.pearsonr(s_clean, y_clean)[0])
            else:
                target_corrs[col] = 0.0

    dropped_cols = set()
    prune_log = []

    for i in range(len(cols)):
        col_i = cols[i]
        if col_i in dropped_cols:
            continue
            
        for j in range(i + 1, len(cols)):
            col_j = cols[j]
            if col_j in dropped_cols:
                continue
                
            r_val = corr_matrix.loc[col_i, col_j]
            if r_val >= threshold:
                # Decide which feature to drop based on retention policy
                if y_train is not None:
                    target_corr_i = target_corrs.get(col_i, 0.0)
                    target_corr_j = target_corrs.get(col_j, 0.0)
                    if target_corr_i >= target_corr_j:
                        drop_candidate = col_j
                        keep_candidate = col_i
                        reason = f"|r|={r_val:.3f} >= {threshold}; target_corr({col_i})={target_corr_i:.3f} >= target_corr({col_j})={target_corr_j:.3f}"
                    else:
                        drop_candidate = col_i
                        keep_candidate = col_j
                        reason = f"|r|={r_val:.3f} >= {threshold}; target_corr({col_j})={target_corr_j:.3f} > target_corr({col_i})={target_corr_i:.3f}"
                else:
                    drop_candidate = col_j
                    keep_candidate = col_i
                    reason = f"|r|={r_val:.3f} >= {threshold}; default index precedence"
                    
                dropped_cols.add(drop_candidate)
                prune_log.append({
                    "dropped_feature": drop_candidate,
                    "retained_counterpart": keep_candidate,
                    "collinear_correlation": round(r_val, 4),
                    "rationale": reason
                })
                
                if drop_candidate == col_i:
                    break

    retained_cols = [c for c in cols if c not in dropped_cols]
    return retained_cols, prune_log

# Test Correlation Pruning on Training Numerical Features
y_train = df_train_sanitized['is_fraud']
X_train_num = df_train_sanitized[num_cols].fillna(df_train_sanitized[num_cols].median())

retained_num_cols, prune_audit = prune_correlated_features(
    X_train_num,
    y_train=y_train,
    threshold=0.85
)

print(f"Total Candidate Numerical Features : {len(num_cols)}")
print(f"Retained Features After Pruning    : {len(retained_num_cols)}")
print(f"Pruned Features Count              : {len(prune_audit)}")

if prune_audit:
    display(pd.DataFrame(prune_audit))
else:
    print("No features exceeded collinearity threshold |r| >= 0.85 in base numeric set.")
"""))

    cells.append(("markdown", """### Pairwise Correlation Heatmap Visualization
Visualizing the correlation matrix helps verify that no extreme collinear pairs remain undetected.
"""))

    cells.append(("code", """# Pairwise Correlation Heatmap (Matplotlib)
corr_subset = X_train_num.corr().round(2)

fig, ax = plt.subplots(figsize=(10, 8))
cax = ax.imshow(corr_subset, cmap='coolwarm', vmin=-1.0, vmax=1.0)
fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

ax.set_xticks(np.arange(len(corr_subset.columns)))
ax.set_yticks(np.arange(len(corr_subset.columns)))
ax.set_xticklabels(corr_subset.columns, rotation=45, ha='right')
ax.set_yticklabels(corr_subset.columns)
ax.set_title("Training Set Numerical Pairwise Correlation Heatmap (|r|)")

# Annotate correlation values
for i in range(len(corr_subset.columns)):
    for j in range(len(corr_subset.columns)):
        val = corr_subset.iloc[i, j]
        ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                color='white' if abs(val) > 0.5 else 'black', fontsize=8)

plt.tight_layout()
plt.show()
"""))

    cells.append(("markdown", """### 7.3 Multicollinearity and the Variance Inflation Factor (VIF)

Multicollinearity occurs when one predictor feature can be linearly predicted from the other predictors with a high degree of accuracy.

#### Mathematical Formulation of VIF
For predictor $X_j$, we regress $X_j$ against all other $p - 1$ predictors:
$$X_j = \gamma_0 + \sum_{k \ne j} \gamma_k X_k + \epsilon$$
The Variance Inflation Factor for $X_j$ is defined as:
$$VIF_j = \frac{1}{1 - R_j^2}$$
where $R_j^2$ is the coefficient of determination of that auxiliary regression.

#### Interpretation Benchmarks:
* **$VIF_j = 1.0$:** Complete orthogonality (zero linear relationship with other predictors).
* **$1.0 < VIF_j < 5.0$:** Moderate, acceptable collinearity.
* **$VIF_j \ge 5.0$ ($R^2 \ge 0.80$):** High collinearity; requires attention if interpreting regression coefficients.
* **$VIF_j \ge 10.0$ ($R^2 \ge 0.90$):** Severe collinearity; matrix $X^T X$ approaches singularity. Standard errors of estimated weights $\text{Var}(\hat{\beta}_j) = \sigma^2 (X^T X)^{-1}_{jj}$ explode.

#### Prediction vs. Statistical Inference:
* **Statistical Inference:** If your objective is hypothesis testing, determining causal effect sizes, or evaluating feature $p$-values, multicollinearity is dangerous because it inflates confidence intervals and causes sign-flipping.
* **Predictive Machine Learning:** For out-of-sample prediction accuracy with regularized models (Ridge regression, Elastic Net) or decision trees, collinearity does not degrade predictive accuracy. **Regularization naturally stabilizes the inversion of $(X^T X + \lambda I)$**, eliminating the need to discard informative correlated features.
"""))

    cells.append(("code", """# Demonstrating VIF Calculation on a Controlled Numerical Feature Matrix
from sklearn.linear_model import LinearRegression

def compute_vif_dataframe(X: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Computes Variance Inflation Factor (VIF) for all numerical features in X
    by performing auxiliary linear regressions X_j ~ X_{-j}.
    \"\"\"
    vif_results = []
    feature_names = list(X.columns)
    
    # Standardize data to ensure numerical stability
    X_std = (X - X.mean()) / (X.std() + 1e-9)
    
    for i, col in enumerate(feature_names):
        y_aux = X_std[col]
        X_aux = X_std.drop(columns=[col])
        
        lr = LinearRegression()
        lr.fit(X_aux, y_aux)
        r_squared = lr.score(X_aux, y_aux)
        
        # Calculate VIF with safeguard against division by zero
        r_squared = min(r_squared, 0.99999)
        vif = 1.0 / (1.0 - r_squared)
        
        vif_results.append({
            "feature": col,
            "r_squared": round(r_squared, 4),
            "vif": round(vif, 2),
            "collinearity_status": "Severe (VIF >= 10)" if vif >= 10 else ("Moderate (5 <= VIF < 10)" if vif >= 5 else "Low (VIF < 5)")
        })
        
    return pd.DataFrame(vif_results).sort_values('vif', ascending=False).reset_index(drop=True)

# Compute VIF on the candidate numeric features
vif_report = compute_vif_dataframe(X_train_num)
print("--- Variance Inflation Factor (VIF) Analysis ---")
display(vif_report)
"""))

    return cells
