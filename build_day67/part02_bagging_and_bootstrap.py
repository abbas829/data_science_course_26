"""
part02_bagging_and_bootstrap.py
Section C for Week 10 Day 67:
- Bootstrap Sampling Theory and Mathematical Derivation
- Pure NumPy Bootstrap Implementation and Inclusion Probability Proof
- Practical Bagging Implementation (BaggingRegressor & BaggingClassifier)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION C MARKDOWN: Bootstrap Sampling and Bagging
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section C — Bootstrap Sampling and Bagging

### C.1 The Mechanics of Bootstrap Sampling

The term **bootstrap** originates from statistics (Bradley Efron, 1979). In supervised machine learning:
Given a training dataset $\mathcal{D} = \{(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), \dots, (\mathbf{x}_n, y_n)\}$ containing $n$ observations:
A **bootstrap sample** $\mathcal{D}^{*b}$ is constructed by drawing $n$ observations uniformly **at random with replacement** from $\mathcal{D}$.

Because sampling is conducted *with replacement*:
1. Any specific training point $(\mathbf{x}_i, y_i)$ can be selected multiple times in a single bootstrap sample.
2. Some observations will not be selected at all. These unselected observations form the **Out-of-Bag (OOB)** sample:
   $$\mathcal{D}_{\text{OOB}}^{*b} = \mathcal{D} \setminus \mathcal{D}^{*b}$$

---

### C.2 Mathematical Derivation: Why ~36.8% of Samples Are Excluded

What is the exact probability that an observation $(\mathbf{x}_i, y_i)$ is omitted from a bootstrap sample of size $n$?

1. On any single draw from $n$ items, the probability of selecting observation $i$ is $\frac{1}{n}$.
2. The probability of **not** selecting observation $i$ on that single draw is:
   $$1 - \frac{1}{n}$$
3. Because draws are independent and identically distributed with replacement, the probability that observation $i$ is not selected across all $n$ successive draws is:
   $$P(\text{excluded}) = \left( 1 - \frac{1}{n} \right)^n$$
4. Taking the limit as sample size $n \to \infty$, we invoke the standard mathematical definition of the exponential constant:
   $$\lim_{n \to \infty} \left( 1 - \frac{1}{n} \right)^n = e^{-1} = \frac{1}{e} \approx 0.367879 \dots \approx \mathbf{36.8\%}$$

Consequently:
- In any bootstrap sample of size $n$, approximately **63.2%** of the original unique training observations are selected at least once.
- The remaining **36.8%** of observations are entirely withheld from the training of that specific base estimator, providing an intrinsic validation set.

---

### C.3 Bootstrap Sampling vs. Cross-Validation

| Feature | Bootstrap Sampling (Bagging) | K-Fold Cross-Validation |
| :--- | :--- | :--- |
| **Sampling Mechanism** | Sampling **with replacement** ($n$ draws from $n$ items). | Partitioning **without replacement** into $K$ mutually exclusive subsets. |
| **Sample Overlap** | High overlap: different bootstrap samples share ~63.2% of the same rows. | Zero overlap between validation folds: each observation appears in test exactly once. |
| **Primary Purpose** | Induce model diversity to train an ensemble for **variance reduction**. | Provide an unbiased statistical estimate of out-of-sample generalization performance. |
| **Estimator Destination** | All $M$ estimators are preserved and combined at inference time. | Models are discarded; CV evaluates pipeline performance to select final hyperparameters. |
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Pure NumPy Bootstrap Demonstration
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section C Code: Demonstrating Bootstrap Sampling and Excluded Proportions in NumPy
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# Small educational demonstration on n=10 observations
n_toy = 10
obs_toy = np.arange(n_toy)

# Draw bootstrap sample of size n_toy with replacement
boot_indices = rng.choice(obs_toy, size=n_toy, replace=True)
unique_selected = np.unique(boot_indices)
oob_indices = np.setdiff1d(obs_toy, boot_indices)

print("=== TOY BOOTSTRAP EXPERIMENT (n=10) ===")
print(f"Original Indices:       {obs_toy.tolist()}")
print(f"Sampled Indices:        {boot_indices.tolist()}")
print(f"Unique Selected ({len(unique_selected)}):   {unique_selected.tolist()}")
print(f"Excluded (OOB) ({len(oob_indices)}):     {oob_indices.tolist()}")
print(f"Empirical OOB Rate:     {len(oob_indices) / n_toy * 100:.1f}%\n")

# Large-scale convergence simulation across sample sizes n
sample_sizes = [10, 50, 100, 500, 1000, 10000, 50000]
n_trials = 200

conv_rows = []
for n in sample_sizes:
    oob_proportions = []
    for _ in range(n_trials):
        idx = rng.choice(n, size=n, replace=True)
        unique_cnt = len(np.unique(idx))
        oob_prop = (n - unique_cnt) / n
        oob_proportions.append(oob_prop)
        
    mean_oob = np.mean(oob_proportions)
    theory_exact = (1.0 - 1.0 / n) ** n
    
    conv_rows.append({
        "Sample Size (n)": n,
        "Exact (1 - 1/n)^n": round(theory_exact, 6),
        "Simulated OOB Mean": round(mean_oob, 6),
        "Simulated Unique %": round((1.0 - mean_oob) * 100, 2),
        "Asymptotic Limit (1/e)": round(1.0 / np.e, 6)
    })

df_bootstrap = pd.DataFrame(conv_rows)
print("Bootstrap OOB Probability Convergence Across Sample Sizes:")
print(df_bootstrap.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # SECTION C.4 MARKDOWN: Bagging Implementation
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### C.4 Practical Bagging with Scikit-Learn

**Bagging** (Bootstrap Aggregating, Leo Breiman 1996) trains $M$ independent base estimators on $M$ separate bootstrap samples and aggregates their predictions:
- For regression: $\hat{y}_{\text{bag}}(\mathbf{x}) = \frac{1}{M} \sum_{m=1}^M \hat{f}_m(\mathbf{x})$
- For classification: $\hat{y}_{\text{bag}}(\mathbf{x}) = \text{mode}(\hat{f}_1(\mathbf{x}), \dots, \hat{f}_M(\mathbf{x}))$ or probability average.

In scikit-learn, bagging is implemented via `BaggingRegressor` and `BaggingClassifier`.
Key parameters:
- `estimator`: The base estimator to clone and fit. (Note: `base_estimator` was deprecated in scikit-learn $\ge 1.2$; always use `estimator`).
- `n_estimators`: Number of base estimators in the ensemble (typically 10 to 100).
- `max_samples`: Fraction or number of samples drawn from $X$ to train each base estimator. Default is `1.0` (draw $n$ samples with replacement).
- `max_features`: Fraction or number of features drawn to train each base estimator.
- `bootstrap`: Whether samples are drawn with replacement (`True` = Bagging; `False` = Pasting).
- `bootstrap_features`: Whether features are drawn with replacement.
- `random_state`: Governs reproducibility of random subsamples.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Bagging vs. Single Decision Tree Benchmark
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section C Code: Benchmarking Single Decision Tree vs. Bagging Ensemble
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import BaggingRegressor, BaggingClassifier, RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import root_mean_squared_error, r2_score, accuracy_score, f1_score

# 1. Regression Comparison
rng = np.random.default_rng(42)
X_r, y_r = make_regression(n_samples=1200, n_features=12, n_informative=8, noise=15.0, random_state=42)
X_r_tr, X_r_te, y_r_tr, y_r_te = train_test_split(X_r, y_r, test_size=0.3, random_state=42)

single_tree_reg = DecisionTreeRegressor(random_state=42).fit(X_r_tr, y_r_tr)
bag_tree_reg = BaggingRegressor(estimator=DecisionTreeRegressor(random_state=42), n_estimators=40, random_state=42).fit(X_r_tr, y_r_tr)
rf_reg = RandomForestRegressor(n_estimators=40, random_state=42).fit(X_r_tr, y_r_tr)

reg_results = [
    {
        "Model": "Single Decision Tree (Unconstrained)",
        "Train RMSE": round(root_mean_squared_error(y_r_tr, single_tree_reg.predict(X_r_tr)), 2),
        "Test RMSE": round(root_mean_squared_error(y_r_te, single_tree_reg.predict(X_r_te)), 2),
        "Test R²": round(r2_score(y_r_te, single_tree_reg.predict(X_r_te)), 4)
    },
    {
        "Model": "Bagging Regressor (40 Trees)",
        "Train RMSE": round(root_mean_squared_error(y_r_tr, bag_tree_reg.predict(X_r_tr)), 2),
        "Test RMSE": round(root_mean_squared_error(y_r_te, bag_tree_reg.predict(X_r_te)), 2),
        "Test R²": round(r2_score(y_r_te, bag_tree_reg.predict(X_r_te)), 4)
    },
    {
        "Model": "Random Forest Regressor (40 Trees)",
        "Train RMSE": round(root_mean_squared_error(y_r_tr, rf_reg.predict(X_r_tr)), 2),
        "Test RMSE": round(root_mean_squared_error(y_r_te, rf_reg.predict(X_r_te)), 2),
        "Test R²": round(r2_score(y_r_te, rf_reg.predict(X_r_te)), 4)
    }
]

print("=== REGRESSION: Single Tree vs. Bagging vs. Random Forest ===")
print(pd.DataFrame(reg_results).to_string(index=False))

# 2. Classification Comparison
X_c, y_c = make_classification(n_samples=1200, n_features=12, n_informative=8, n_classes=2, random_state=42)
X_c_tr, X_c_te, y_c_tr, y_c_te = train_test_split(X_c, y_c, test_size=0.3, stratify=y_c, random_state=42)

single_tree_clf = DecisionTreeClassifier(random_state=42).fit(X_c_tr, y_c_tr)
bag_tree_clf = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=42), n_estimators=40, random_state=42).fit(X_c_tr, y_c_tr)
rf_clf = RandomForestClassifier(n_estimators=40, random_state=42).fit(X_c_tr, y_c_tr)

clf_results = [
    {
        "Model": "Single Decision Tree (Unconstrained)",
        "Train Accuracy": round(accuracy_score(y_c_tr, single_tree_clf.predict(X_c_tr)), 4),
        "Test Accuracy": round(accuracy_score(y_c_te, single_tree_clf.predict(X_c_te)), 4),
        "Test F1": round(f1_score(y_c_te, single_tree_clf.predict(X_c_te)), 4)
    },
    {
        "Model": "Bagging Classifier (40 Trees)",
        "Train Accuracy": round(accuracy_score(y_c_tr, bag_tree_clf.predict(X_c_tr)), 4),
        "Test Accuracy": round(accuracy_score(y_c_te, bag_tree_clf.predict(X_c_te)), 4),
        "Test F1": round(f1_score(y_c_te, bag_tree_clf.predict(X_c_te)), 4)
    },
    {
        "Model": "Random Forest Classifier (40 Trees)",
        "Train Accuracy": round(accuracy_score(y_c_tr, rf_clf.predict(X_c_tr)), 4),
        "Test Accuracy": round(accuracy_score(y_c_te, rf_clf.predict(X_c_te)), 4),
        "Test F1": round(f1_score(y_c_te, rf_clf.predict(X_c_te)), 4)
    }
]

print("\n=== CLASSIFICATION: Single Tree vs. Bagging vs. Random Forest ===")
print(pd.DataFrame(clf_results).to_string(index=False))
"""))

    return cells
