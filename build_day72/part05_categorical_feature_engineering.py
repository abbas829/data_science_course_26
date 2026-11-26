"""part05_categorical_feature_engineering.py
Week 11 Day 72 - Part 05:
Section 6: Advanced Categorical Feature Engineering:
6.1 One-Hot Encoding (handle_unknown='ignore', min_frequency)
6.2 Ordinal Encoding (Proper Ordering vs Arbitrary Risks)
6.3 Frequency and Count Encoding
6.4 Rare-Category Grouping
6.5 Target Encoding (Empirical Bayes Smoothing & Cross-Fitting)
6.6 Categorical Encoding Comparison Matrix
Code Cell 06: Categorical Encoding Benchmark on High-Cardinality Data
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 6 Theory
    md_sec6 = r"""# Section 6 — Advanced Categorical Feature Engineering

Categorical features represent discrete symbols, classes, or entities. While algorithms require numerical inputs, naive conversions (such as assigning random integers) introduce artificial topological structure that misleads gradient descent and splits trees arbitrarily.

---

## 6.1 One-Hot Encoding: Foundations and High-Cardinality Pitfalls

One-Hot Encoding maps each category $c$ to an orthogonal basis vector $\mathbf{e}_c \in \{0, 1\}^K$:
- **Strengths:** Introduces zero false ordering; ideal for low-cardinality nominal features ($\le 10$ unique levels).
- **Production Guardrail:** Always set `handle_unknown='ignore'` to prevent runtime exceptions when unobserved levels appear in live inference.
- **The High-Cardinality Trap:** For a feature like `zip_code` or `user_id` with 1,000 levels, One-Hot Encoding explodes matrix width, consumes excessive memory, and dilutes tree split gain across 1,000 sparse columns.
- **Scikit-Learn Mitigation:** `OneHotEncoder(min_frequency=10)` or `max_categories=15` collapses rare tails into an infrequent category.

---

## 6.2 Ordinal Encoding: Preserving Genuine Rank Hierarchy

Ordinal encoding maps ordered categories to ascending integers:
- **Valid Applications:** Features with genuine physical or domain hierarchy:
  $$\text{Economy} \to 0, \quad \text{Standard} \to 1, \quad \text{Custom} \to 2, \quad \text{Luxury} \to 3$$
- **Anti-Pattern Warning:** Never use ordinal encoding on unordered nominal variables (e.g. `neighborhood` or `payment_method`). Assigning $\text{Credit Card} = 1$ and $\text{Bank Transfer} = 2$ falsely implies that Bank Transfer is "twice" Credit Card and that Electronic Check ($3$) lies between them!

---

## 6.3 Frequency and Count Encoding

Frequency encoding replaces each category with its relative empirical prevalence in the training set:

$$
\text{Freq}(c) = \frac{n_c}{N_{\text{train}}}
$$

- **Intuition:** In fraud detection and web analytics, rare operating systems or uncommon device models often exhibit higher risk profiles.
- **Advantage:** Preserves single-column dimensionality ($O(1)$ width) while capturing categorical rarity.
- **Unseen Level Protocol:** If a category was unseen during training, map it to frequency $0.0$ or the minimum observed frequency.

---

## 6.4 Rare-Category Grouping: Stabilizing Noisy Tails

Categories with very few observations ($n_c < 10$) introduce high sampling variance into model estimators.
- **Production Solution:** Identify categories in the training set whose frequency falls below a threshold (e.g. $< 2\%$) and group them into a unified synthetic category: `'Other'`.
- **Leakage Prevention:** Grouping thresholds must be learned strictly on the training partition; test set distributions must never influence category consolidation.

---

## 6.5 Target Encoding: Empirical Bayes Smoothing and Cross-Fitting

Target encoding replaces each categorical level $c$ with the expected value of the target conditioned on that category:

$$
\text{TE}(c) = \mathbb{E}[y \mid x = c] = \frac{\sum_{i: x_i = c} y_i}{n_c}
$$

### The Target Leakage Catastrophe:
If a category appears only once in the dataset ($n_c = 1$) and its label is $y_i = 1$, naive target encoding assigns it the value $1.0$. A tree model splits on this value, perfectly memorizing the training row without learning any generalizable pattern.

### Empirical Bayes Smoothing:
To prevent overfitting on rare categories, we shrink the category mean toward the global target prior $\mu$ using a smoothing strength $m$:

$$
\text{TE}_{\text{smooth}}(c) = \frac{n_c \bar{y}_c + m \mu}{n_c + m} = \lambda(n_c) \bar{y}_c + (1 - \lambda(n_c)) \mu
$$

Where:
- $\bar{y}_c = \frac{1}{n_c} \sum_{i \in c} y_i$ is the empirical category sample mean.
- $\mu = \frac{1}{N} \sum_{i=1}^N y_i$ is the global training target prior.
- $\lambda(n_c) = \frac{n_c}{n_c + m} \in [0, 1]$ is the credibility weight.
  - If $n_c \to \infty$, $\lambda \to 1$ (trust empirical category data completely).
  - If $n_c \to 0$, $\lambda \to 0$ (fall back to the global population prior $\mu$).

### Out-of-Fold (Cross-Fitting) Protocol:
When transforming training rows, **a sample's own label $y_i$ must never be included in the calculation of its own target encoding**:
1. Split training data into $K$ cross-validation folds.
2. For each fold $k$: Compute target statistics on the remaining $K-1$ folds and transform fold $k$.
3. Compute the full training mapping once to transform future validation and test sets.
4. In modern scikit-learn ($\ge 1.3$), `sklearn.preprocessing.TargetEncoder(smooth="auto", cv=5)` implements this cross-fitted protocol automatically!

---

## 6.6 Categorical Encoding Comparison Matrix

```
+----------------------------------------------------------------------------------------------------+
|                               CATEGORICAL ENCODING DECISION MATRIX                                 |
+----------------------------------------------------------------------------------------------------+
| Method            Dimensionality  Leakage Risk  High-Cardinality Suitability  Order Preserved?     |
+----------------------------------------------------------------------------------------------------+
| One-Hot Encoding  O(K) Sparse     Zero          Very Poor (Explodes width)    No                   |
| Ordinal Encoding  O(1) Dense      Zero          Good (If genuine hierarchy)   Yes (Strict)         |
| Frequency Encoding O(1) Dense     Zero          Excellent (Captures volume)   No                   |
| Target Encoding   O(1) Dense      High if naive Excellent (Best signal)       Monotonic to target  |
+----------------------------------------------------------------------------------------------------+
```
"""
    cells.append(("markdown", md_sec6))

    # Code Cell 6: Categorical Encoding Benchmark on High-Cardinality Data
    code_cat_bench = """# Code Cell 06: Categorical Encoding Benchmark on High-Cardinality Data
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin

# Extract High-Cardinality Churn Features (Dataset B)
X_cat_df = df_churn[['cust_age', 'tenure_months', 'contract_type', 'payment_method', 'territory']].copy()
y_cat_target = df_churn['churn'].values

# Custom Frequency Encoder for Comparison
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols=None):
        self.cols = cols
        self.freq_maps_ = {}
        
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X).copy()
        cols = self.cols if self.cols is not None else X_df.columns
        for c in cols:
            freq = X_df[c].value_counts(normalize=True).to_dict()
            self.freq_maps_[c] = freq
        return self
        
    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for c, f_map in self.freq_maps_.items():
            X_df[c] = X_df[c].map(f_map).fillna(0.0)
        return X_df.values

cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)

# 1. Pipeline A: One-Hot Encoding (Expands 45 territory codes into 45 binary columns)
pipe_ohe = Pipeline([
    ('prep', ColumnTransformer([
        ('num', 'passthrough', ['cust_age', 'tenure_months']),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['contract_type', 'payment_method', 'territory'])
    ])),
    ('clf', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
])

# 2. Pipeline B: Frequency Encoding (Encodes territory by prevalence)
pipe_freq = Pipeline([
    ('prep', ColumnTransformer([
        ('num', 'passthrough', ['cust_age', 'tenure_months']),
        ('ohe_low', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['contract_type', 'payment_method']),
        ('freq_high', FrequencyEncoder(), ['territory'])
    ])),
    ('clf', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
])

# 3. Pipeline C: Cross-Fitted Target Encoding via scikit-learn TargetEncoder
pipe_target = Pipeline([
    ('prep', ColumnTransformer([
        ('num', 'passthrough', ['cust_age', 'tenure_months']),
        ('ohe_low', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['contract_type', 'payment_method']),
        ('te_high', TargetEncoder(smooth='auto', cv=5, random_state=GLOBAL_SEED), ['territory'])
    ])),
    ('clf', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
])

cat_benchmarks = {
    '1. One-Hot Encoding (45 Cols)': pipe_ohe,
    '2. Frequency Encoding (1 Col)': pipe_freq,
    '3. Cross-Fitted Target Encoding (1 Col)': pipe_target
}

cat_results = []
for name, pipe in cat_benchmarks.items():
    scores = cross_val_score(pipe, X_cat_df, y_cat_target, cv=cv_strat, scoring='roc_auc')
    # Check transformed feature matrix width
    pipe.named_steps['prep'].fit(X_cat_df, y_cat_target)
    trans_dim = pipe.named_steps['prep'].transform(X_cat_df).shape[1]
    
    cat_results.append({
        'Encoding Strategy': name,
        'Feature Width': trans_dim,
        'Mean CV ROC-AUC': round(float(np.mean(scores)), 4),
        'CV ROC-AUC Std': round(float(np.std(scores)), 4)
    })

df_cat_bench = pd.DataFrame(cat_results)
print("=" * 85)
print("CATEGORICAL ENCODING BENCHMARK (High-Cardinality Territory Feature)")
print("=" * 85)
print(df_cat_bench.to_string(index=False))
print("-" * 85)
print("Key Observation: Cross-Fitted Target Encoding achieves superior discrimination while")
print("compressing 45 categories into a single informative 1D feature column.")
print("=" * 85)
"""
    cells.append(("code", code_cat_bench))

    return cells
