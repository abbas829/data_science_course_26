"""
part03_random_forests_and_oob.py
Sections D and E for Week 10 Day 67:
- Section D: Random Forests Explained from First Principles
- Section E: Out-of-Bag (OOB) Evaluation
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION D MARKDOWN: Random Forests Explained from First Principles
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section D — Random Forests Explained from First Principles

### D.1 The Double-Randomization Architecture

**Random Forests** (Leo Breiman, 2001) represent one of the most successful algorithm designs in applied machine learning.
While standard Bagging reduces variance by training trees on bootstrap samples, bagged trees often suffer from high pairwise correlation ($\rho$). If the dataset contains one or two dominant predictors, almost every bagged tree will select that dominant predictor at the root node. Consequently, all trees develop similar topologies, limiting variance reduction.

Random Forests solve this problem through **double randomization**:
1. **Row Randomization (Bootstrap Aggregation)**: Each tree is trained on an independent bootstrap sample $\mathcal{D}^{*b}$ drawn with replacement from the training data.
2. **Feature Randomization (Random Subspace at Each Split)**: At **every internal decision node**, the algorithm considers only a random subset of $m$ candidate features rather than all $p$ features:
   - For **Classification**: The standard default is $m = \lfloor \sqrt{p} \rfloor$ (`max_features='sqrt'`).
   - For **Regression**: The standard default is $m = \lfloor p / 3 \rfloor$ or $m = p$ (`max_features=1.0` in scikit-learn).

---

### D.2 Why Feature Subsampling Decorrelates Trees

Suppose a dataset has one dominant feature $X_1$ with overwhelming predictive power, and several moderate features $X_2, \dots, X_p$.
- In standard bagging ($m = p$), almost 100% of trees will choose $X_1$ at the root split. The resulting trees will have correlated errors ($\rho \approx 0.8$).
- In a Random Forest with $m = \sqrt{p}$, the probability that the dominant feature $X_1$ is excluded from the candidate set at any given node is:
  $$P(X_1 \notin \text{Candidate Set}) = \frac{\binom{p-1}{m}}{\binom{p}{m}} = 1 - \frac{m}{p}$$
  If $p = 16$ and $m = 4$, in **75% of nodes**, the dominant feature cannot be chosen! The tree is forced to explore alternative predictors, constructing diverse sub-branches that capture orthogonal signal.
- By shrinking the pairwise correlation $\rho$, the asymptotic variance floor $\rho \sigma^2$ is drastically lowered.

---

### D.3 Key Hyperparameters and Their Trade-Offs

| Hyperparameter | Primary Role | Effect on Complexity | Practical Recommendation |
| :--- | :--- | :--- | :--- |
| **`n_estimators`** | Total number of trees grown in the forest. | More trees = strictly lower variance; never causes overfitting. | 100 to 300; diminishing returns beyond 200. |
| **`max_features`** | Number of features considered at each split ($m$). | Lower $m$ = lower correlation $\rho$, higher bias per tree. | `'sqrt'` for classification; `1.0` or `0.33` for regression. |
| **`max_depth`** | Maximum depth of individual trees. | Higher = lower bias, higher variance. | Usually `None` (full depth) or 10–20 for large datasets. |
| **`min_samples_leaf`** | Minimum samples required in terminal leaves. | Higher = smoother leaf predictions, lower variance. | 1 for classification; 2 to 5 for regression. |
| **`bootstrap`** | Whether bootstrap sampling is enabled. | If `False`, uses full dataset with feature randomization only. | Default `True`. Set to `True` for standard Random Forest. |
| **`oob_score`** | Enables automatic out-of-bag validation. | None on model structure; slight computational overhead. | Set to `True` when tuning without separate validation fold. |
| **`n_jobs`** | CPU cores used for parallel training. | Faster training; zero impact on model predictions. | Set to `-1` to utilize all CPU cores. |
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Factor-at-a-Time Hyperparameter Sweeps
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section D Code: Sweeping n_estimators and max_features to Observe Diminishing Returns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

# Generate complex nonlinear regression dataset
rng = np.random.default_rng(42)
X_rf, y_rf = make_regression(n_samples=1500, n_features=20, n_informative=12, noise=20.0, random_state=42)
X_rf_tr, X_rf_te, y_rf_tr, y_rf_te = train_test_split(X_rf, y_rf, test_size=0.3, random_state=42)

# Experiment 1: Number of Trees (n_estimators) sweep
n_tree_list = [5, 10, 20, 40, 80, 150, 250]
train_rmse_trees = []
test_rmse_trees = []

for n_trees in n_tree_list:
    rf = RandomForestRegressor(n_estimators=n_trees, random_state=42, n_jobs=-1)
    rf.fit(X_rf_tr, y_rf_tr)
    train_rmse_trees.append(root_mean_squared_error(y_rf_tr, rf.predict(X_rf_tr)))
    test_rmse_trees.append(root_mean_squared_error(y_rf_te, rf.predict(X_rf_te)))

# Figure D.1: RMSE vs. Number of Estimators (Diminishing Returns)
plt.figure(figsize=(9, 5))
plt.plot(n_tree_list, train_rmse_trees, marker='o', label='Train RMSE')
plt.plot(n_tree_list, test_rmse_trees, marker='s', label='Test RMSE')
plt.xlabel("Number of Estimators (n_estimators)")
plt.ylabel("Root Mean Squared Error (RMSE)")
plt.title("Figure D.1: Random Forest Performance vs. Number of Trees (Diminishing Returns)")
plt.legend()
plt.show()

# Experiment 2: max_features sweep (from 1 to 20)
max_feat_list = [1, 2, 4, 6, 8, 12, 16, 20]
test_rmse_mf = []

for mf in max_feat_list:
    rf_mf = RandomForestRegressor(n_estimators=80, max_features=mf, random_state=42, n_jobs=-1)
    rf_mf.fit(X_rf_tr, y_rf_tr)
    test_rmse_mf.append(root_mean_squared_error(y_rf_te, rf_mf.predict(X_rf_te)))

# Figure D.2: Test RMSE vs. max_features
plt.figure(figsize=(9, 5))
plt.plot(max_feat_list, test_rmse_mf, marker='^', label='Test RMSE')
plt.xlabel("max_features (Features evaluated per split)")
plt.ylabel("Test Root Mean Squared Error (RMSE)")
plt.title("Figure D.2: Impact of Feature Subsampling (max_features) on Generalization")
plt.legend()
plt.show()

df_summary_trees = pd.DataFrame({
    'n_estimators': n_tree_list,
    'Train_RMSE': np.round(train_rmse_trees, 2),
    'Test_RMSE': np.round(test_rmse_trees, 2)
})
print("Random Forest Tree Count Scaling Summary:")
print(df_summary_trees.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # SECTION E MARKDOWN: Out-of-Bag (OOB) Evaluation
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section E — Out-of-Bag (OOB) Evaluation

### E.1 The Mathematics of Out-of-Bag Evaluation

In a Random Forest with $B$ bootstrap trees, each observation $\mathbf{x}_i$ is omitted from approximately $36.8\%$ of the trees.
Let $\mathcal{B}_i \subset \{1, \dots, B\}$ denote the subset of trees whose bootstrap sample **did not** contain observation $i$:
$$\mathcal{B}_i = \{b \in \{1, \dots, B\} \mid (\mathbf{x}_i, y_i) \notin \mathcal{D}^{*b}\}$$

The **Out-of-Bag prediction** for observation $i$ is obtained by aggregating strictly across the trees in $\mathcal{B}_i$:
- For **Regression**:
  $$\hat{y}_{\text{OOB}}(\mathbf{x}_i) = \frac{1}{|\mathcal{B}_i|} \sum_{b \in \mathcal{B}_i} \hat{f}^{*b}(\mathbf{x}_i)$$
- For **Classification**:
  $$\hat{y}_{\text{OOB}}(\mathbf{x}_i) = \arg\max_{k} \sum_{b \in \mathcal{B}_i} \mathbb{I}(\hat{f}^{*b}(\mathbf{x}_i) = k)$$

The **OOB Score** is the evaluation metric ($R^2$ for regression, Accuracy for classification) computed across the entire training set using these OOB predictions:
$$\text{OOB Score} = \text{Metric}(y, \hat{y}_{\text{OOB}})$$

---

### E.2 Benefits, Constraints, and Pitfalls of OOB

- **Primary Benefit**: Provides a computationally "free" validation score during a single training pass, eliminating the need to train $K$ separate models as required by K-fold cross-validation.
- **Requirement**: Must set `oob_score=True` and `bootstrap=True`. If `bootstrap=False`, every tree sees 100% of the data, so the OOB set is empty and scikit-learn raises a `ValueError`.
- **Not an Untouched Test Set**: While OOB scores approximate cross-validation closely on moderate to large datasets, if you iteratively tune hyperparameters to maximize `oob_score_`, you leak information and overfit the OOB score. An untouched holdout test set is still mandatory for the final audit.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: OOB Score vs. Independent Validation Score
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section E Code: Comparing OOB Score with an Independent Holdout Validation Score
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Generate binary classification dataset
X_oob, y_oob = make_classification(n_samples=2000, n_features=15, n_informative=10, random_state=42)

# Strict 3-way split: 60% Train, 20% Validation, 20% Untouched Test
X_oob_tr, X_temp, y_oob_tr, y_temp = train_test_split(X_oob, y_oob, test_size=0.40, stratify=y_oob, random_state=42)
X_oob_val, X_oob_te, y_oob_val, y_oob_te = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

# Train Random Forest with OOB scoring enabled
rf_oob = RandomForestClassifier(n_estimators=150, oob_score=True, random_state=42, n_jobs=-1)
rf_oob.fit(X_oob_tr, y_oob_tr)

# Extract OOB score and compare with Validation and Test accuracies
oob_accuracy = rf_oob.oob_score_
val_accuracy = accuracy_score(y_oob_val, rf_oob.predict(X_oob_val))
test_accuracy = accuracy_score(y_oob_te, rf_oob.predict(X_oob_te))

print("=== OUT-OF-BAG EVALUATION COMPARISON ===")
print(f"OOB Accuracy (Training Set OOB):       {oob_accuracy:.4f}")
print(f"Validation Accuracy (Held-out 20%):     {val_accuracy:.4f}")
print(f"Final Test Accuracy (Untouched 20%):   {test_accuracy:.4f}")
print(f"Absolute Difference |OOB - Validation|: {abs(oob_accuracy - val_accuracy):.4f}")

# Inspect OOB decision function shape
print(f"\nOOB Decision Function (Probabilities) Shape: {rf_oob.oob_decision_function_.shape}")
print(f"Sample 0 OOB Class Probabilities [P(0), P(1)]: {np.round(rf_oob.oob_decision_function_[0], 4)}")
"""))

    return cells
