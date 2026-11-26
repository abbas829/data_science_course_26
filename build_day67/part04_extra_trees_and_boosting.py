"""
part04_extra_trees_and_boosting.py
Sections F, G, and H for Week 10 Day 67:
- Section F: Extra Trees (Extremely Randomized Trees)
- Section G: Boosting Intuition and Mathematical Foundations (AdaBoost, GBDT, HistGBDT)
- Section H: Learning Rate, Estimator Count, Depth, and Overfitting
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION F MARKDOWN: Extra Trees (Extremely Randomized Trees)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section F — Extra Trees (Extremely Randomized Trees)

### F.1 The Extra Trees Algorithm (Geurts et al., 2006)

**Extra Trees** (Extremely Randomized Trees) take the randomization principles of Random Forests one step further:
1. **Randomized Split Thresholds**: In standard Random Forests, for each candidate feature selected at a node, the algorithm exhaustively evaluates all possible midpoints to find the optimal threshold that maximizes impurity reduction. In Extra Trees, the algorithm **draws a random split threshold uniformly** from the feature's empirical range $[\min(X_j), \max(X_j)]$ within that node.
2. **Whole-Sample Training**: By default, Extra Trees does not use bootstrap sampling (`bootstrap=False`). Instead, each tree is grown on the entire original training dataset, relying entirely on extreme split randomization to induce diversity.

---

### F.2 Bias-Variance and Computational Trade-Offs

- **Variance vs. Bias**: Randomizing the split thresholds injects substantial stochastic noise into individual trees, increasing individual tree bias slightly. However, it drives inter-tree correlation $\rho$ to near zero, resulting in a dramatic reduction in ensemble variance that often yields superior test accuracy on noisy datasets.
- **Computational Speed**: Because Extra Trees bypasses the computationally expensive step of sorting feature values and scanning all midpoints, it trains substantially faster than standard Random Forests on high-dimensional data.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Benchmarking Decision Trees vs. Random Forests vs. Extra Trees
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section F Code: Benchmarking Single Tree vs. Random Forest vs. Extra Trees
import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, f1_score, root_mean_squared_error, r2_score

# 1. Classification Benchmark
X_c, y_c = make_classification(n_samples=2500, n_features=25, n_informative=15, n_redundant=5, random_state=42)
X_c_tr, X_c_te, y_c_tr, y_c_te = train_test_split(X_c, y_c, test_size=0.3, stratify=y_c, random_state=42)

clf_models = {
    "1. Decision Tree": DecisionTreeClassifier(random_state=42),
    "2. Random Forest (100 Trees)": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "3. Extra Trees (100 Trees)": ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

clf_bench = []
for name, model in clf_models.items():
    t0 = time.time()
    model.fit(X_c_tr, y_c_tr)
    fit_time = time.time() - t0
    
    preds_te = model.predict(X_c_te)
    clf_bench.append({
        "Model": name,
        "Fit Time (s)": round(fit_time, 3),
        "Test Accuracy": round(accuracy_score(y_c_te, preds_te), 4),
        "Test F1 Score": round(f1_score(y_c_te, preds_te), 4)
    })

print("=== CLASSIFICATION BENCHMARK: Tree vs. Random Forest vs. Extra Trees ===")
print(pd.DataFrame(clf_bench).to_string(index=False))

# 2. Regression Benchmark
X_r, y_r = make_regression(n_samples=2500, n_features=25, n_informative=15, noise=25.0, random_state=42)
X_r_tr, X_r_te, y_r_tr, y_r_te = train_test_split(X_r, y_r, test_size=0.3, random_state=42)

reg_models = {
    "1. Decision Tree": DecisionTreeRegressor(random_state=42),
    "2. Random Forest (100 Trees)": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "3. Extra Trees (100 Trees)": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1)
}

reg_bench = []
for name, model in reg_models.items():
    t0 = time.time()
    model.fit(X_r_tr, y_r_tr)
    fit_time = time.time() - t0
    
    preds_te = model.predict(X_r_te)
    reg_bench.append({
        "Model": name,
        "Fit Time (s)": round(fit_time, 3),
        "Test RMSE": round(root_mean_squared_error(y_r_te, preds_te), 2),
        "Test R²": round(r2_score(y_r_te, preds_te), 4)
    })

print("\n=== REGRESSION BENCHMARK: Tree vs. Random Forest vs. Extra Trees ===")
print(pd.DataFrame(reg_bench).to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # SECTION G MARKDOWN: Boosting Intuition and Mathematical Foundations
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section G — Boosting: Intuition and Mathematical Foundations

### G.1 The Sequential Additive Learning Paradigm

While Bagging constructs base models **in parallel** on perturbed datasets to reduce variance, **Boosting** constructs base models **sequentially** in an iterative forward stagewise process:
$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta h_m(\mathbf{x})$$
where:
- $F_{m-1}(\mathbf{x})$ is the ensemble model accumulated after $m-1$ rounds.
- $h_m(\mathbf{x})$ is a new base learner trained to compensate for the deficiencies of $F_{m-1}$.
- $\eta \in (0, 1]$ is the **learning rate** (shrinkage factor) that scales each step's contribution.

In boosting:
- Base learners are typically **weak learners** (shallow decision trees with high bias, e.g. depth 2 to 6).
- Each new learner targets the errors, residuals, or loss gradients left unresolved by prior models.
- The primary statistical objective is **reducing bias**, followed by controlled variance reduction via shrinkage.

---

### G.2 AdaBoost (Adaptive Boosting)

In **AdaBoost** (Yoav Freund & Robert Schapire, 1997):
1. Initialize uniform sample weights $w_i = \frac{1}{n}$ for all $i = 1, \dots, n$.
2. For $m = 1$ to $M$:
   - Fit weak learner $h_m(\mathbf{x})$ using current sample weights.
   - Compute the weighted error rate: $\epsilon_m = \frac{\sum_{i: y_i \ne h_m(\mathbf{x}_i)} w_i}{\sum_{i=1}^n w_i}$.
   - Compute learner weight: $\alpha_m = \frac{1}{2} \ln\left( \frac{1 - \epsilon_m}{\epsilon_m} \right)$.
   - Update sample weights: $w_i \leftarrow w_i \exp\left( -\alpha_m y_i h_m(\mathbf{x}_i) \right)$. Misclassified samples receive increased weight; correctly classified samples receive decreased weight.
   - Renormalize weights so $\sum w_i = 1$.
3. Final ensemble prediction: $\hat{y}_{\text{ens}}(\mathbf{x}) = \text{sign}\left( \sum_{m=1}^M \alpha_m h_m(\mathbf{x}) \right)$.

> [!WARNING]
> **Sensitivity to Outliers**: Because AdaBoost exponentially increases the weights of persistently misclassified observations, severe outliers or mislabeled training points will absorb massive weights, causing AdaBoost to distort its decision boundaries.

---

### G.3 Gradient Boosted Decision Trees (GBDT)

**Gradient Boosting** (Jerome Friedman, 2001) generalizes boosting to any differentiable loss function $\mathcal{L}(y, F(\mathbf{x}))$.
Instead of reweighting data points, GBDT computes the **negative gradient** of the loss function with respect to the current ensemble's predictions (termed the **pseudo-residuals**):
$$r_{im} = -\left[ \frac{\partial \mathcal{L}(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)} \right]_{F=F_{m-1}}$$

- For **Squared Error Loss** ($\mathcal{L} = \frac{1}{2}(y - F)^2$):
  $$-\frac{\partial \mathcal{L}}{\partial F} = y_i - F_{m-1}(\mathbf{x}_i) \quad \text{(Ordinary Residual)}$$
- For **Log-Loss (Binary Classification)** ($\mathcal{L} = -[y \ln p + (1-y)\ln(1-p)]$):
  $$-\frac{\partial \mathcal{L}}{\partial F} = y_i - \hat{p}_{m-1}(\mathbf{x}_i) \quad \text{(Residual between binary label and predicted probability)}$$

The algorithm fits a regression tree $h_m(\mathbf{x})$ directly to these pseudo-residuals $r_{im}$, takes a step along the negative gradient, and updates the ensemble:
$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta h_m(\mathbf{x})$$

---

### G.4 Histogram-Based Gradient Boosting (HistGradientBoosting)

Standard GBDT sorts continuous features at every node, taking $O(p \cdot n \log n)$ time.
`HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` (inspired by LightGBM):
1. Pre-bins continuous features into integer bins (up to 256 discrete bins) once at the beginning.
2. Computes split statistics using integer histogram arrays in $O(p \cdot \text{n\_bins})$, reducing training runtime by 10x to 50x on large datasets.
3. Provides native support for missing values and categorical data.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Comparing AdaBoost, GBDT, and HistGBDT
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section G Code: Comparing AdaBoost, Gradient Boosting, and HistGradientBoosting
import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

X_boost, y_boost = make_classification(n_samples=3000, n_features=20, n_informative=12, random_state=42)
X_b_tr, X_b_te, y_b_tr, y_b_te = train_test_split(X_boost, y_boost, test_size=0.3, stratify=y_boost, random_state=42)

boosting_models = {
    "1. AdaBoost (100 Stumps)": AdaBoostClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    "2. Gradient Boosting (100 Trees, depth=3)": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
    "3. HistGradientBoosting (100 Trees, depth=3)": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=3, random_state=42)
}

boost_results = []
for name, model in boosting_models.items():
    t0 = time.time()
    model.fit(X_b_tr, y_b_tr)
    fit_time = time.time() - t0
    
    preds_te = model.predict(X_b_te)
    probs_te = model.predict_proba(X_b_te)[:, 1]
    
    boost_results.append({
        "Model": name,
        "Fit Time (s)": round(fit_time, 3),
        "Test Accuracy": round(accuracy_score(y_b_te, preds_te), 4),
        "Test ROC-AUC": round(roc_auc_score(y_b_te, probs_te), 4)
    })

print("=== BOOSTING COMPARISON TABLE ===")
print(pd.DataFrame(boost_results).to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # SECTION H MARKDOWN: Learning Rate, Estimator Count, Depth, and Overfitting
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section H — Learning Rate, Estimator Count, Depth, and Overfitting

### H.1 The Interaction Between Learning Rate ($\eta$) and Estimator Count ($M$)

In boosting, the learning rate $\eta$ controls the step size along the gradient:
- **Small Learning Rate ($\eta = 0.02$)**: Takes cautious, incremental steps. Requires a larger number of estimators $M$ (e.g. 200–500) to reach the loss minimum, but yields superior generalization and guards against overfitting.
- **Large Learning Rate ($\eta = 0.5$)**: Converges quickly in few iterations, but risks oscillating around or overshooting the optimal solution, quickly memorizing training noise.

---

### H.2 Tree Depth in Boosting vs. Random Forests

- In **Random Forests**: Trees are grown **deep and unpruned** to minimize bias, relying on ensemble averaging across hundreds of trees to eliminate variance.
- In **Boosting**: Trees must be **shallow** (depth 2 to 6). Deep boosting trees introduce high variance at each sequential step, causing the model to overfit within a few iterations.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 3: Learning Rate and Depth Experiments in GBDT
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section H Code: Tracking Validation Loss Across Learning Rates and Tree Depths
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss

X_h, y_h = make_classification(n_samples=2000, n_features=15, n_informative=10, random_state=42)
X_h_tr, X_h_val, y_h_tr, y_h_val = train_test_split(X_h, y_h, test_size=0.3, stratify=y_h, random_state=42)

# Experiment 1: Learning Rate Tracking
lrs = [0.02, 0.1, 0.5]
n_trees_eval = 120

plt.figure(figsize=(9, 5))
for lr in lrs:
    gb = GradientBoostingClassifier(n_estimators=n_trees_eval, learning_rate=lr, max_depth=3, random_state=42)
    gb.fit(X_h_tr, y_h_tr)
    
    # Track staged validation log-loss
    val_losses = [log_loss(y_h_val, p) for p in gb.staged_predict_proba(X_h_val)]
    plt.plot(range(1, n_trees_eval + 1), val_losses, label=f"Learning Rate eta = {lr}")

plt.xlabel("Boosting Iterations (Number of Trees)")
plt.ylabel("Validation Log-Loss")
plt.title("Figure H.1: Validation Loss vs. Iterations Across Learning Rates")
plt.legend()
plt.show()

# Experiment 2: Tree Depth Tracking in GBDT
depths = [1, 3, 7]
plt.figure(figsize=(9, 5))
for d in depths:
    gb_d = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=d, random_state=42)
    gb_d.fit(X_h_tr, y_h_tr)
    
    val_losses_d = [log_loss(y_h_val, p) for p in gb_d.staged_predict_proba(X_h_val)]
    plt.plot(range(1, 101), val_losses_d, label=f"Tree Depth = {d}")

plt.xlabel("Boosting Iterations")
plt.ylabel("Validation Log-Loss")
plt.title("Figure H.2: Impact of Tree Depth on GBDT Overfitting")
plt.legend()
plt.show()
"""))

    return cells
