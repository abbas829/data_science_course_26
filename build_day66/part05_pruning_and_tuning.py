"""
part05_pruning_and_tuning.py
Chapters 13, 14, and 15 for Week 10 Day 66:
- Chapter 13: Pre-Pruning
- Chapter 14: Post-Pruning and Cost-Complexity Pruning
- Chapter 15: Hyperparameter Tuning with Cross-Validation
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 13 MARKDOWN: Pre-Pruning
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 13 — Pre-Pruning

### 13.1 Pre-Pruning vs. Post-Pruning

Controlling the complexity of a decision tree can be achieved through two fundamentally distinct paradigms:
1. **Pre-Pruning (Early Stopping)**: Halting the recursive expansion of nodes during top-down growth when specified thresholds are reached.
2. **Post-Pruning (Pruning After Full Growth)**: Allowing the tree to grow to full capacity (memorizing training data), then systematically collapsing subtrees from the bottom up that contribute insufficient generalization gain.

---

### 13.2 Pre-Pruning Strategies in Practice

Common pre-pruning stopping criteria:
- **`max_depth`**: Caps the hierarchical depth. Prevents complex multi-way feature interactions.
- **`min_samples_split`**: Refuses to split internal nodes containing fewer than $k$ samples.
- **`min_samples_leaf`**: Prohibits splits where either prospective child would contain fewer than $m$ samples.
- **`max_leaf_nodes`**: Grows the tree in a best-first order (using a priority queue on impurity decrease) until exactly $K$ leaves are created.
- **`min_impurity_decrease`**: Halts splitting if the weighted impurity reduction is below $\epsilon$.

> [!WARNING]
> **The Horizon Effect in Pre-Pruning**: Aggressive pre-pruning runs the severe risk of premature termination. A feature split might yield a very low immediate impurity decrease, but that split could separate the feature space into subspaces where a subsequent split yields perfect separation. Pre-pruning cannot anticipate downstream gains, often causing severe underfitting.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Comparing Pre-Pruned Models
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 13 Code: Comparing Multiple Pre-Pruning Configurations
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Generate complex synthetic classification dataset
X_syn, y_syn = make_classification(
    n_samples=2500,
    n_features=15,
    n_informative=10,
    n_redundant=3,
    n_clusters_per_class=2,
    random_state=42
)

# Strict 3-way split: 60% Train, 20% Validation (Model Selection), 20% Test (Final Audit)
X_tr, X_temp, y_tr, y_temp = train_test_split(X_syn, y_syn, test_size=0.4, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Define 5 candidate pre-pruning configurations
configs = [
    ("Unconstrained (Baseline)", {}),
    ("Max Depth = 4", {'max_depth': 4}),
    ("Min Samples Leaf = 25", {'min_samples_leaf': 25}),
    ("Max Leaf Nodes = 16", {'max_leaf_nodes': 16}),
    ("Min Impurity Decrease = 0.01", {'min_impurity_decrease': 0.01}),
    ("Combined Balanced Constraints", {'max_depth': 6, 'min_samples_leaf': 15, 'min_samples_split': 30})
]

results = []
for name, params in configs:
    clf = DecisionTreeClassifier(random_state=42, **params)
    clf.fit(X_tr, y_tr)
    
    tr_acc = accuracy_score(y_tr, clf.predict(X_tr))
    val_acc = accuracy_score(y_val, clf.predict(X_val))
    val_f1 = f1_score(y_val, clf.predict(X_val))
    
    results.append({
        "Configuration": name,
        "Total Nodes": clf.tree_.node_count,
        "Leaf Count": clf.get_n_leaves(),
        "Max Depth": clf.get_depth(),
        "Train Accuracy": round(tr_acc, 4),
        "Val Accuracy": round(val_acc, 4),
        "Val F1 Score": round(val_f1, 4),
        "Generalization Gap": round(tr_acc - val_acc, 4)
    })

df_preprune = pd.DataFrame(results)
print("Pre-Pruning Architecture & Performance Comparison Table:")
print(df_preprune.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 14 MARKDOWN: Post-Pruning and Cost-Complexity Pruning
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 14 — Post-Pruning and Cost-Complexity Pruning

### 14.1 Minimal Cost-Complexity Pruning Theory

Rather than guessing where to stop growth early, **Minimal Cost-Complexity Pruning** (Breiman et al., 1984) adopts a mathematically rigorous approach:
1. Grow an unconstrained tree $T_{\text{max}}$ until pure.
2. Define a cost-complexity objective function that penalizes tree size:
   $$R_\alpha(T) = R(T) + \alpha |T|$$
   where:
   - $R(T) = \sum_{m=1}^{|T|} N_m I(m)$ is the total empirical impurity or error of tree $T$.
   - $|T|$ is the number of terminal leaf nodes in $T$.
   - $\alpha \ge 0$ is the **complexity parameter** (penalty per leaf).

When $\alpha = 0$, $R_\alpha(T) = R(T)$, so the unpruned tree $T_{\text{max}}$ minimizes the objective.
As $\alpha \to \infty$, the penalty for leaves dominates, and the objective is minimized by a tree with $|T| = 1$ (the root node alone).

---

### 14.2 Effective Alpha ($\alpha_{\text{eff}}$) and Weakest-Link Pruning

For any internal node $t$, let $T_t$ denote the subtree rooted at $t$.
- If we collapse subtree $T_t$ into a single leaf $t$, its empirical error increases from $R(T_t)$ to $R(t)$, but its leaf count drops from $|T_t|$ to $1$.
- The cost-complexity of the collapsed leaf is $R(t) + \alpha(1)$.
- The cost-complexity of the uncollapsed subtree is $R(T_t) + \alpha |T_t|$.

The two costs are equal when:
$$R(t) + \alpha = R(T_t) + \alpha |T_t| \implies \alpha_{\text{eff}}(t) = \frac{R(t) - R(T_t)}{|T_t| - 1}$$

The node with the smallest $\alpha_{\text{eff}}(t)$ represents the **weakest link** in the tree (the subtree that provides the least empirical error reduction per leaf). Cost-complexity pruning iteratively prunes the weakest link, producing a nested sequence of subtrees:
$$T_{\text{max}} = T_0 \supset T_1 \supset T_2 \supset \dots \supset T_{\text{root}}$$
corresponding to an increasing sequence of effective alphas: $0 = \alpha_0 < \alpha_1 < \dots < \alpha_K$.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Cost-Complexity Pruning Path & Selection
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 14 Code: Cost-Complexity Pruning Path Extraction and Optimal Alpha Selection
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. Fit unconstrained tree on training set
unpruned_tree = DecisionTreeClassifier(random_state=42)
unpruned_tree.fit(X_tr, y_tr)

# 2. Extract cost-complexity pruning path
path = unpruned_tree.cost_complexity_pruning_path(X_tr, y_tr)
ccp_alphas, impurities = path.ccp_alphas, path.impurities

print(f"Total Unique Candidate Alphas: {len(ccp_alphas)}")
print(f"Alpha Range: [{ccp_alphas.min():.6f}, {ccp_alphas.max():.6f}]")

# Subsample alphas for evaluation if path is very dense
if len(ccp_alphas) > 40:
    eval_indices = np.linspace(0, len(ccp_alphas) - 1, 35, dtype=int)
    eval_alphas = ccp_alphas[eval_indices]
else:
    eval_alphas = ccp_alphas

# 3. Train pruned trees along the alpha path
clfs = []
node_counts = []
depths = []
train_accs = []
val_accs = []

for alpha in eval_alphas:
    clf = DecisionTreeClassifier(random_state=42, ccp_alpha=alpha)
    clf.fit(X_tr, y_tr)
    clfs.append(clf)
    node_counts.append(clf.tree_.node_count)
    depths.append(clf.get_depth())
    train_accs.append(accuracy_score(y_tr, clf.predict(X_tr)))
    val_accs.append(accuracy_score(y_val, clf.predict(X_val)))

# Figure 14.1: Tree Complexity (Node Count) vs. Alpha
plt.figure(figsize=(9, 5))
plt.plot(eval_alphas[:-1], node_counts[:-1], marker='o', drawstyle="steps-post")
plt.xlabel("Effective Alpha (ccp_alpha)")
plt.ylabel("Number of Nodes")
plt.title("Figure 14.1: Monotonic Reduction in Node Count with Increasing Alpha")
plt.show()

# Figure 14.2: Maximum Tree Depth vs. Alpha
plt.figure(figsize=(9, 5))
plt.plot(eval_alphas[:-1], depths[:-1], marker='s', drawstyle="steps-post")
plt.xlabel("Effective Alpha (ccp_alpha)")
plt.ylabel("Maximum Depth")
plt.title("Figure 14.2: Tree Depth Reduction Across Pruning Path")
plt.show()

# Figure 14.3: Training vs. Validation Accuracy vs. Alpha
plt.figure(figsize=(9, 5))
plt.plot(eval_alphas[:-1], train_accs[:-1], marker='o', label='Training Accuracy', drawstyle="steps-post")
plt.plot(eval_alphas[:-1], val_accs[:-1], marker='s', label='Validation Accuracy', drawstyle="steps-post")
plt.xlabel("Effective Alpha (ccp_alpha)")
plt.ylabel("Accuracy")
plt.title("Figure 14.3: Validation Peak Identifies Optimal Pruning Alpha")
plt.legend()
plt.show()

# Identify best alpha on validation set
best_idx = int(np.argmax(val_accs))
optimal_alpha = eval_alphas[best_idx]
optimal_clf = clfs[best_idx]

# Final Unbiased Evaluation on Test Set
unpruned_test_acc = accuracy_score(y_te, unpruned_tree.predict(X_te))
optimal_test_acc = accuracy_score(y_te, optimal_clf.predict(X_te))

print(f"\nOptimal Alpha Selection Summary:")
print(f"Optimal Alpha:            {optimal_alpha:.6f}")
print(f"Unpruned Tree:            Nodes = {unpruned_tree.tree_.node_count}, Test Accuracy = {unpruned_test_acc:.4f}")
print(f"Optimal Pruned Tree:      Nodes = {optimal_clf.tree_.node_count}, Test Accuracy = {optimal_test_acc:.4f}")
print(f"Node Reduction:           {(1 - optimal_clf.tree_.node_count / unpruned_tree.tree_.node_count) * 100:.1f}%")
print(f"Test Accuracy Improvement:{(optimal_test_acc - unpruned_test_acc) * 100:+.2f}%")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 15 MARKDOWN: Hyperparameter Tuning with Cross-Validation
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 15 — Hyperparameter Tuning with Cross-Validation

### 15.1 Leakage-Safe Tuning Architecture

When optimizing tree hyperparameters, standard practices must prevent data leakage:
1. **Holdout Test Set Sequestering**: The test set ($X_{\text{test}}, y_{\text{test}}$) must remain locked until the final model pipeline is chosen.
2. **K-Fold Stratification**: For classification, use `StratifiedKFold` to ensure each fold maintains identical class proportions. For regression, standard `KFold` is appropriate.
3. **Pipeline Encapsulation**: Any preprocessing (such as scaling or one-hot encoding) must be fitted strictly inside the cross-validation folds.

---

### 15.2 Scikit-Learn Scoring Conventions: Negative Loss Scorers

In scikit-learn, all cross-validation scorers follow the convention that **higher is always better**.
- For metrics where higher values indicate superior performance (e.g., Accuracy, F1, ROC-AUC), scores are positive.
- For loss metrics where smaller values indicate superior performance (e.g., MAE, MSE, RMSE), scikit-learn negates the metric:
  - `scoring='neg_mean_absolute_error'` $\implies -\text{MAE}$
  - `scoring='neg_root_mean_squared_error'` $\implies -\text{RMSE}$
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 3: GridSearchCV Tuning Example
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 15 Code: Leakage-Safe GridSearchCV with StratifiedKFold
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score

# Parameter grid for DecisionTreeClassifier
param_grid = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_leaf': [5, 15, 30],
    'min_samples_split': [10, 30],
    'criterion': ['gini', 'entropy']
}

cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    scoring='roc_auc',
    cv=cv_strat,
    n_jobs=-1,
    return_train_score=True
)

grid_search.fit(X_tr, y_tr)

print("GridSearchCV Model Optimization Complete:")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best 5-Fold Cross-Validation ROC-AUC: {grid_search.best_score_:.4f}")

# Final unbiased audit on strictly sequestered test set
best_model = grid_search.best_estimator_
y_te_pred = best_model.predict(X_te)
y_te_proba = best_model.predict_proba(X_te)[:, 1]
test_auc = roc_auc_score(y_te, y_te_proba)

print(f"\nFinal Audited Test Set Performance:")
print(f"Test ROC-AUC: {test_auc:.4f}")
print("\nClassification Report (Test Set):")
print(classification_report(y_te, y_te_pred, digits=4))
"""))

    return cells
