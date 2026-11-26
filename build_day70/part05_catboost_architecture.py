"""part05_catboost_architecture.py
Week 10 Day 70 - Part 05: Section 5 CatBoost Architecture & Categorical Variables
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 5 Explanation and Math
    md_sec5 = """# Section 5 — CatBoost Architecture: Categorical Processing, Ordered Boosting, and Oblivious Trees

Developed by Yandex in 2017, **CatBoost** (Categorical Boosting) was designed to solve two fundamental flaws in traditional gradient boosting:
1. **Target Leakage and Overfitting in Categorical Encoding.**
2. **Prediction Shift in Gradient Estimation.**

In addition, CatBoost introduced **Oblivious (Symmetric) Decision Trees**, enabling lightning-fast CPU/GPU inference through bitwise operations.

---

## 5.1 Why Categorical Features Are Difficult

Tabular data in business applications contains nominal categorical columns such as:
- `Payment_Method`: `["CreditCard", "PayPal", "BankTransfer", "ApplePay"]`
- `City`: `["New York", "Tokyo", "London", "Berlin", "Paris", ...]`
- `Merchant_Category`: `["Grocery", "Electronics", "Fashion", "Automotive", ...]`

These categories have **no natural numerical ordering** or metric distance.

### The Pitfall of Arbitrary Integer (Label) Encoding:
If we arbitrarily encode categories as integers:
$$\\text{Red} = 0, \\quad \\text{Blue} = 1, \\quad \\text{Green} = 2$$
A standard decision tree can only split with inequalities:
$$X_j \\le 1.5 \\implies \\text{Red or Blue vs Green}$$
This implies that Green is "greater than" Blue, and that the "distance" between Green and Red is twice the distance between Blue and Red. This artificial topological ordering forces trees to make unnatural, fragmented splits, severely degrading model generalization!

Let us demonstrate this pitfall with a clear numerical example.
"""
    cells.append(("markdown", md_sec5))

    # Code Cell 5: Demonstration of Arbitrary Integer Encoding Pitfall
    code_label_pitfall = """# Code Cell 5: Demonstration of Arbitrary Integer Encoding Pitfall
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

# Create nominal categories where target has no linear relationship with arbitrary IDs
np.random.seed(GLOBAL_SEED)
categories = ["Electronics", "Books", "Clothing", "Home", "Garden", "Automotive"]
# True underlying mean response per category
true_category_effects = {
    "Electronics": 150.0,
    "Books": 25.0,
    "Clothing": 80.0,
    "Home": 95.0,
    "Garden": 40.0,
    "Automotive": 210.0
}

N = 1200
cat_data = np.random.choice(categories, size=N)
noise = np.random.normal(0, 10.0, size=N)
y_sim = np.array([true_category_effects[c] for c in cat_data]) + noise

# Arbitrary integer encoding: Alphabetical order
alpha_map = {c: i for i, c in enumerate(sorted(categories))}
X_alpha = np.array([alpha_map[c] for c in cat_data]).reshape(-1, 1)

# Fit a shallow decision tree (depth 2)
tree_alpha = DecisionTreeRegressor(max_depth=2, random_state=GLOBAL_SEED)
tree_alpha.fit(X_alpha, y_sim)
mse_alpha = mean_squared_error(y_sim, tree_alpha.predict(X_alpha))

print("=" * 80)
print("ARBITRARY INTEGER ENCODING PITFALL DEMONSTRATION")
print("=" * 80)
print("Alphabetical Integer Mapping:")
for c, i in sorted(alpha_map.items(), key=lambda x: x[1]):
    print(f"  {c:<12} -> Integer {i} | True Mean Value: {true_category_effects[c]:.1f}")
print("-" * 80)
print(f"Shallow Decision Tree (Depth 2) MSE with Arbitrary Integer Order: {mse_alpha:.2f}")
print("Tree split points forced onto arbitrary integers:")
print(f"  Root split threshold: {tree_alpha.tree_.threshold[0]:.2f}")
print("Notice how 'Automotive' (210) and 'Books' (25) are forced into adjacent integers (0 and 1)!")
print("=" * 80)
"""
    cells.append(("code", code_label_pitfall))

    # Markdown Cell 2: Target Encoding and Ordered Target Statistics
    md_target_encoding = """## 5.2 One-Hot Encoding vs Target Encoding

To avoid artificial ordering, practitioners commonly turn to:
1. **One-Hot Encoding (OHE):** Converts each category into a binary column.
   - *Limitation:* For high-cardinality features (e.g., $1,000$ unique postal codes), OHE introduces $1,000$ sparse columns. Trees must split repeatedly on individual sparse indicators, leading to extreme tree depth, poor sample efficiency, and cache bottlenecks.
2. **Target (Mean) Encoding:** Replaces category $c$ with the expected value of target $y$ within that category:
   $$
   \\operatorname{TE}(c) = \\frac{\\sum_{i: x_i = c} y_i + \\alpha \\mu}{n_c + \\alpha}
   $$
   Where:
   - $n_c$ is the frequency of category $c$ in the training set.
   - $\\mu$ is the global mean of target $y$ across all training data.
   - $\\alpha > 0$ is a Bayesian smoothing parameter (pseudo-counts). When $n_c$ is small (rare category), the estimate shrinks toward global mean $\\mu$; when $n_c$ is large, the empirical category mean dominates.

---

## 5.3 Target Leakage in Naive Target Encoding

A catastrophic failure mode occurs when target encoding is computed **naively in-sample**:
If observation $i$ is included in the computation of its own feature:

$$
\\hat{x}_i = \\frac{\\sum_{j: x_j = x_i} y_j + \\alpha \\mu}{n_c + \\alpha}
$$

The target value $y_i$ leaks directly into the input feature $\\hat{x}_i$! On a unique categorical feature (e.g., Customer ID), naive target encoding achieves an $R^2$ of nearly $1.0$ on training data, but yields completely worthless predictions on unseen test data.

### Standard Remedy: Out-of-Fold (K-Fold) Target Encoding
In classical ML pipelines, target encoding must be calculated using **out-of-fold cross-fitting**: partition the training data into $K$ folds, encode fold $k$ using only folds $\\{1, \\dots, K\\} \\setminus \\{k\\}$, and encode the test set using the full training set statistics.

Let us compare Naive Target Encoding against Leakage-Free Out-of-Fold Target Encoding in Python.
"""
    cells.append(("markdown", md_target_encoding))

    # Code Cell 6: Naive vs Out-of-Fold Target Encoding Demonstration
    code_te_demo = """# Code Cell 6: Naive Target Encoding vs Out-of-Fold Target Encoding Demonstration
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Create high-cardinality noise feature (pure random IDs, zero true predictive signal!)
np.random.seed(GLOBAL_SEED)
N = 1000
unique_ids = [f"ID_{i:04d}" for i in range(500)]
X_cats = np.random.choice(unique_ids, size=N)
# Target is purely random white noise (R^2 should be ~0.0)
y_noise = np.random.normal(loc=50.0, scale=10.0, size=N)

# Split into Train (80%) and Test (20%)
train_mask = np.arange(N) < 800
test_mask = ~train_mask

X_train_cat, y_train = X_cats[train_mask], y_noise[train_mask]
X_test_cat, y_test = X_cats[test_mask], y_noise[test_mask]

# Method 1: Naive (Leaky) In-Sample Target Encoding
global_mean = np.mean(y_train)
cat_means = pd.Series(y_train).groupby(X_train_cat).mean()
X_train_leaky = pd.Series(X_train_cat).map(cat_means).fillna(global_mean).values.reshape(-1, 1)
X_test_leaky = pd.Series(X_test_cat).map(cat_means).fillna(global_mean).values.reshape(-1, 1)

ridge_leaky = Ridge().fit(X_train_leaky, y_train)
train_r2_leaky = r2_score(y_train, ridge_leaky.predict(X_train_leaky))
test_r2_leaky = r2_score(y_test, ridge_leaky.predict(X_test_leaky))

# Method 2: Leakage-Safe 5-Fold Out-of-Fold Target Encoding
kf = KFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
X_train_oof = np.zeros(len(y_train))

for tr_idx, val_idx in kf.split(X_train_cat):
    fold_global_mean = np.mean(y_train[tr_idx])
    fold_cat_means = pd.Series(y_train[tr_idx]).groupby(X_train_cat[tr_idx]).mean()
    X_train_oof[val_idx] = pd.Series(X_train_cat[val_idx]).map(fold_cat_means).fillna(fold_global_mean).values

X_train_oof = X_train_oof.reshape(-1, 1)
# Test set encoded using full training statistics
X_test_safe = pd.Series(X_test_cat).map(cat_means).fillna(global_mean).values.reshape(-1, 1)

ridge_safe = Ridge().fit(X_train_oof, y_train)
train_r2_safe = r2_score(y_train, ridge_safe.predict(X_train_oof))
test_r2_safe = r2_score(y_test, ridge_safe.predict(X_test_safe))

print("=" * 80)
print("TARGET LEAKAGE AUDIT: NAIVE VS OUT-OF-FOLD (K-FOLD) TARGET ENCODING")
print("=" * 80)
print("Feature: High-cardinality random ID (Zero true predictive relationship with target)")
print("-" * 80)
print("METHOD 1: NAIVE (LEAKY) TARGET ENCODING")
print(f"  Training Set R^2: {train_r2_leaky:.4f}  <-- SEVERE TARGET LEAKAGE! Memorized its own labels!")
print(f"  Test Set R^2:     {test_r2_leaky:.4f}  <-- Collapses on unseen data!")
print("-" * 80)
print("METHOD 2: LEAKAGE-SAFE OUT-OF-FOLD (K-FOLD) TARGET ENCODING")
print(f"  Training Set R^2: {train_r2_safe:.4f}  <-- Correctly reflects zero predictive power!")
print(f"  Test Set R^2:     {test_r2_safe:.4f}  <-- Honest, leak-free generalization estimate!")
print("=" * 80)
"""
    cells.append(("code", code_te_demo))

    # Markdown Cell 3: CatBoost Ordered Target Statistics & Oblivious Trees
    md_ordered_oblivious = """## 5.4 CatBoost's Breakthrough: Ordered Target Statistics

Even out-of-fold target encoding suffers from a subtle statistical bias known as **prediction shift**: the distribution of features computed over $K-1$ folds differs systematically from the distribution computed on the full dataset during test inference.

CatBoost completely eliminates this bias through **Ordered Target Statistics**:
1. At each boosting iteration, CatBoost draws a random permutation $\\sigma = (\\sigma_1, \\sigma_2, \\dots, \\sigma_N)$ of the training instances.
2. For any sample $\\sigma_p$, its target statistic is computed **strictly using samples preceding it in the permutation**:
   $$
   \\hat{x}_{\\sigma_p, k} = \\frac{\\sum_{j=1}^{p-1} [x_{\\sigma_j, k} = x_{\\sigma_p, k}] \\cdot y_{\\sigma_j} + \\alpha \\mu}{\\sum_{j=1}^{p-1} [x_{\\sigma_j, k} = x_{\\sigma_p, k}] + \\alpha}
   $$
3. Because observation $\\sigma_p$ never sees its own target $y_{\\sigma_p}$ or any subsequent targets $\\{y_{\\sigma_{p+1}}, \\dots, y_{\\sigma_N}\\}$, target leakage is mathematically impossible!
4. By averaging across multiple independent random permutations, CatBoost obtains an exceptionally robust, low-variance representation of high-cardinality categorical features.

---

## 5.5 Symmetric / Oblivious Decision Trees

While LightGBM uses asymmetric leaf-wise trees, CatBoost uses **Symmetric (Oblivious) Decision Trees**:

```
CatBoost Oblivious Tree Structure (Depth = 3, exactly 2^3 = 8 leaves):
                       [Split Condition 1: Age <= 35]
                         /                        \\
             [Split 2: Income <= 50k]      [Split 2: Income <= 50k]
                  /            \\              /            \\
          [Split 3: Region] [Split 3: Region] [Split 3: Region] [Split 3: Region]
           /    \\            /    \\           /    \\           /    \\
         [L0]   [L1]        [L2]   [L3]       [L4]   [L5]       [L6]   [L7]
```

### Architectural Properties:
1. **Identical Splitting Predicate per Depth:** All internal nodes at depth $d$ share the exact same feature and split threshold.
2. **Exact Structural Balance:** A tree of depth $D$ always has exactly $2^D$ leaves.
3. **Bitwise SIMD Inference Speed:**
   To evaluate a test sample $x$, the model evaluates the $D$ split conditions:
   $$b_1 = \\mathbb{I}(x_{f_1} \\le t_1), \\quad b_2 = \\mathbb{I}(x_{f_2} \\le t_2), \\quad \\dots, \\quad b_D = \\mathbb{I}(x_{f_D} \\le t_D)$$
   These boolean flags form a $D$-bit binary integer index:
   $$
   \\text{Leaf Index} = \\sum_{d=1}^{D} b_d \\cdot 2^{d-1}
   $$
   The leaf prediction is retrieved by a single flat array lookup: `weights[Leaf Index]`. No tree pointer traversal, no branch mispredictions, and full CPU vectorization!
4. **Regularization through Structural Simplicity:** Oblivious trees cannot overfit isolated edge-cases, acting as a powerful natural regularizer on complex tabular data.
"""
    cells.append(("markdown", md_ordered_oblivious))

    return cells
