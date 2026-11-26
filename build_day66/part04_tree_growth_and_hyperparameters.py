"""
part04_tree_growth_and_hyperparameters.py
Chapters 10, 11, and 12 for Week 10 Day 66:
- Chapter 10: How Trees Grow
- Chapter 11: Overfitting and Generalization
- Chapter 12: Tree Hyperparameters
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 10 MARKDOWN: How Trees Grow
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART III — TREE GROWTH AND OVERFITTING

# Chapter 10 — How Trees Grow

### 10.1 The Greedy Recursive Splitting Procedure

The growth of a decision tree follows a top-down, greedy divide-and-conquer paradigm:
1. Start with the full training dataset $\mathcal{D}$ at the root node.
2. If stopping criteria are met, designate the node as a terminal leaf.
3. Otherwise, search across all available features $j \in \{1, \dots, p\}$ and all candidate thresholds $s$.
4. Identify the pair $(j^*, s^*)$ that produces the maximum reduction in within-node impurity or mean squared error.
5. Partition $\mathcal{D}$ into two subsets: $\mathcal{D}_L = \{\mathbf{x} \mid x_{j^*} \le s^*\}$ and $\mathcal{D}_R = \{\mathbf{x} \mid x_{j^*} > s^*\}$.
6. Recursively apply the algorithm independently to $\mathcal{D}_L$ and $\mathcal{D}_R$.

---

### 10.2 Stopping Criteria (Termination Conditions)

Without constraints, a tree will continue recursively splitting until every leaf contains observations of only a single class (for classification) or a single sample (for regression). In practice, algorithms terminate a branch when any of the following conditions are satisfied:
1. **Node Purity**: All observations in the node have identical target values ($G = 0, H = 0, \text{MSE} = 0$).
2. **Maximum Depth Reached (`max_depth`)**: The distance from the root equals the specified threshold.
3. **Sample Threshold for Splitting (`min_samples_split`)**: The number of samples in the node is strictly less than `min_samples_split`.
4. **Child Sample Constraint (`min_samples_leaf`)**: Splitting would result in at least one child node containing fewer than `min_samples_leaf` samples.
5. **Impurity Decrease Threshold (`min_impurity_decrease`)**: The best available split produces an impurity reduction smaller than this threshold:
   $$\frac{N_{\text{node}}}{N} \left( I(\text{node}) - \frac{N_L}{N_{\text{node}}} I(L) - \frac{N_R}{N_{\text{node}}} I(R) \right) < \text{threshold}$$

---

### 10.3 The Sub-Optimality of Greedy Splitting: The XOR Dilemma

Because CART makes myopic, local decisions, it cannot look ahead to see the consequences of joint feature combinations.

A classic illustration is the **XOR (Exclusive OR) Problem**:
Suppose class labels are determined by:
$$y = X_1 \oplus X_2$$
where $X_1, X_2 \in \{0, 1\}$.
- When evaluating $X_1$ alone at the root: splitting at $X_1 \le 0.5$ results in both children having exactly 50% Class 0 and 50% Class 1. The immediate impurity reduction $\Delta I = 0$.
- When evaluating $X_2$ alone at the root: splitting at $X_2 \le 0.5$ also produces zero impurity reduction.
- A greedy algorithm evaluating immediate gain sees $\Delta I = 0$ for all splits and terminates or picks arbitrarily, even though executing both splits sequentially would achieve 100% classification accuracy.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Demonstrating the XOR Problem
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 10 Code: Demonstrating Greedy Split Myopia on the XOR Problem
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

# Generate classic XOR dataset
X_xor = np.array([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])
y_xor = np.array([0, 1, 1, 0])

# A greedy tree with min_impurity_decrease > 0 will fail to split!
tree_xor_stump = DecisionTreeClassifier(min_impurity_decrease=0.01, random_state=42)
tree_xor_stump.fit(X_xor, y_xor)
print("Tree with min_impurity_decrease=0.01 on XOR:")
print(f"Total Nodes: {tree_xor_stump.tree_.node_count} (Failed to split because individual feature gains are 0.0!)")

# An unconstrained tree forces an arbitrary split first, then resolves the leaves
tree_xor_full = DecisionTreeClassifier(random_state=42)
tree_xor_full.fit(X_xor, y_xor)
print("\nUnconstrained Tree on XOR (Forced to split):")
print(export_text(tree_xor_full, feature_names=['X1', 'X2']))
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 11 MARKDOWN: Overfitting and Generalization
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 11 — Overfitting and Generalization

### 11.1 The Anatomy of Overfitting in Decision Trees

Because decision trees make no parametric assumptions about the underlying distribution, an unconstrained tree has infinite capacity to partition the predictor space into microscopic neighborhoods.

As tree depth increases:
1. **Bias Decreases**: The model can approximate arbitrarily complex non-linear functions and boundary curves.
2. **Variance Explodes**: Leaf predictions become conditioned on tiny clusters or individual noisy observations. The model memorizes random noise rather than systemic underlying patterns.
3. **The Generalization Gap**: Training loss continues driving monotonically toward zero (e.g. 100% training accuracy or 0 MSE), while validation/test loss begins deteriorating sharply.

---

### 11.2 Empirical Generalization Curves

To observe the onset of overfitting, we generate a noisy continuous regression dataset and track training vs. validation MAE and RMSE across depth levels and minimum leaf sizes.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Overfitting Curves (Depth & Min Samples Leaf)
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 11 Code: Tracking Overfitting across Tree Depth and Leaf Size
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Generate noisy nonlinear regression data
rng = np.random.default_rng(42)
n_data = 800
X_nonlin = rng.uniform(-4, 4, size=(n_data, 1))
y_nonlin = 2.0 * np.sin(X_nonlin.ravel()) + 0.5 * X_nonlin.ravel() + rng.normal(0, 0.8, size=n_data)

X_train, X_val, y_train, y_val = train_test_split(X_nonlin, y_nonlin, test_size=0.3, random_state=42)

# 1. Depth sweep
depth_range = list(range(1, 21))
train_rmse_depth = []
val_rmse_depth = []

for d in depth_range:
    reg = DecisionTreeRegressor(max_depth=d, random_state=42)
    reg.fit(X_train, y_train)
    train_rmse_depth.append(np.sqrt(mean_squared_error(y_train, reg.predict(X_train))))
    val_rmse_depth.append(np.sqrt(mean_squared_error(y_val, reg.predict(X_val))))

# Figure 11.1: Training vs Validation Error by Tree Depth
plt.figure(figsize=(9, 5))
plt.plot(depth_range, train_rmse_depth, marker='o', label='Training RMSE')
plt.plot(depth_range, val_rmse_depth, marker='s', label='Validation RMSE')
plt.xlabel("Maximum Tree Depth (max_depth)")
plt.ylabel("Root Mean Squared Error (RMSE)")
plt.title("Figure 11.1: The Overfitting Curve as Tree Depth Increases")
plt.legend()
plt.show()

# 2. Minimum Samples Leaf sweep
leaf_range = list(range(1, 51, 2))
train_rmse_leaf = []
val_rmse_leaf = []

for l in leaf_range:
    reg = DecisionTreeRegressor(min_samples_leaf=l, random_state=42)
    reg.fit(X_train, y_train)
    train_rmse_leaf.append(np.sqrt(mean_squared_error(y_train, reg.predict(X_train))))
    val_rmse_leaf.append(np.sqrt(mean_squared_error(y_val, reg.predict(X_val))))

# Figure 11.2: Training vs Validation Error by Minimum Leaf Size
plt.figure(figsize=(9, 5))
plt.plot(leaf_range, train_rmse_leaf, marker='o', label='Training RMSE')
plt.plot(leaf_range, val_rmse_leaf, marker='s', label='Validation RMSE')
plt.xlabel("Minimum Samples per Leaf (min_samples_leaf)")
plt.ylabel("Root Mean Squared Error (RMSE)")
plt.title("Figure 11.2: Generalization Error Controlled by min_samples_leaf")
plt.legend()
plt.show()

# Find optimal depth and leaf size on validation set
best_depth = depth_range[int(np.argmin(val_rmse_depth))]
best_leaf = leaf_range[int(np.argmin(val_rmse_leaf))]
print(f"Optimal max_depth on validation set:        {best_depth} (Val RMSE = {min(val_rmse_depth):.4f})")
print(f"Optimal min_samples_leaf on validation set: {best_leaf} (Val RMSE = {min(val_rmse_leaf):.4f})")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 3: Visualizing Memorization in 1D Space
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 11 Code: Visualizing Underfitting, Optimal Fit, and Noise Memorization
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

x_dense = np.linspace(-4, 4, 400).reshape(-1, 1)

# Fit Underfitted (Depth 1), Balanced (Depth 4), and Overfitted (Depth 15)
m_under = DecisionTreeRegressor(max_depth=1, random_state=42).fit(X_train, y_train)
m_opt = DecisionTreeRegressor(max_depth=4, random_state=42).fit(X_train, y_train)
m_over = DecisionTreeRegressor(max_depth=15, random_state=42).fit(X_train, y_train)

# Figure 11.3: Underfitting
plt.figure(figsize=(9, 5))
plt.scatter(X_train, y_train, alpha=0.3, label='Train Samples')
plt.plot(x_dense, m_under.predict(x_dense), linewidth=2, label='Decision Stump (Depth=1)')
plt.title("Figure 11.3: Underfitting (High Bias) — Fails to Capture Curvature")
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.legend()
plt.show()

# Figure 11.4: Optimal Fit
plt.figure(figsize=(9, 5))
plt.scatter(X_train, y_train, alpha=0.3, label='Train Samples')
plt.plot(x_dense, m_opt.predict(x_dense), linewidth=2, label='Pruned Tree (Depth=4)')
plt.title("Figure 11.4: Well-Regularized Fit (Balanced Bias-Variance)")
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.legend()
plt.show()

# Figure 11.5: Overfitting (Memorization of Noise)
plt.figure(figsize=(9, 5))
plt.scatter(X_train, y_train, alpha=0.3, label='Train Samples')
plt.plot(x_dense, m_over.predict(x_dense), linewidth=1.5, label='Deep Tree (Depth=15)')
plt.title("Figure 11.5: Overfitting (High Variance) — Memorizes Random Noise Spikes")
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.legend()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 12 MARKDOWN: Tree Hyperparameters
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 12 — Tree Hyperparameters

### 12.1 Detailed Specification of the 12 Core Hyperparameters

In `sklearn.tree.DecisionTreeClassifier` and `DecisionTreeRegressor`, hyperparameters provide mechanisms to govern growth rate, search heuristics, and complexity:

| Hyperparameter | Primary Function | Growth Effect | Bias / Variance Impact | Practical Guidance |
| :--- | :--- | :--- | :--- | :--- |
| **`criterion`** | Objective function for split quality (`gini`/`entropy` or `squared_error`/`absolute_error`). | Governs split preference. | Neutral. | Gini is faster; Absolute Error is robust to extreme outliers. |
| **`splitter`** | Strategy to choose splits (`best` vs `random`). | `random` picks random thresholds; faster. | Increases bias, lowers variance. | Default `best` for single trees; `random` used in ExtraTrees. |
| **`max_depth`** | Hard ceiling on path length from root to leaf. | Truncates recursive growth at depth $d$. | Low depth: $\uparrow$ Bias, $\downarrow$ Variance. | Most intuitive pre-pruning constraint; typically 3 to 10. |
| **`min_samples_split`** | Min samples required in a node to attempt a split. | Blocks splitting small internal nodes. | Higher: $\uparrow$ Bias, $\downarrow$ Variance. | Typically set to 10–50 for large datasets. |
| **`min_samples_leaf`** | Min samples required in each terminal child leaf. | Guarantees minimum sample support in leaves. | Higher: $\uparrow$ Bias, $\downarrow$ Variance. Smooths predictions. | Crucial for smoothing regression predictions and stabilizing class probabilities. |
| **`min_weight_fraction_leaf`** | Min fraction of total sample weight required per leaf. | Identical to `min_samples_leaf` when unweighted. | Higher: $\uparrow$ Bias, $\downarrow$ Variance. | Useful when sample weights are applied (e.g. cost-sensitive learning). |
| **`max_features`** | Number of features scanned at each split. | Evaluates random feature subset at each node. | Lower: $\uparrow$ Bias, $\downarrow$ Variance, $\downarrow$ Correlation. | Essential for Random Forests (`sqrt` for clf); usually `None` for single trees. |
| **`max_leaf_nodes`** | Hard ceiling on total terminal leaves. | Grows tree best-first (priority queue on gain). | Lower: $\uparrow$ Bias, $\downarrow$ Variance. | Alternative to `max_depth`; produces asymmetric trees. |
| **`min_impurity_decrease`** | Minimum gain required to justify splitting a node. | Halts splitting when gains become marginal. | Higher: $\uparrow$ Bias, $\downarrow$ Variance. | Prevents tiny noise splits near leaves. |
| **`ccp_alpha`** | Cost-complexity pruning penalty parameter ($\alpha \ge 0$). | Prunes weakest subtrees post-growth. | Higher $\alpha$: $\uparrow$ Bias, $\downarrow$ Variance, smaller tree. | Mathematically principled post-pruning approach. |
| **`class_weight`** | Weights associated with target classes (clf only). | Multiplies loss penalty for minority class. | Adjusts sensitivity/recall for imbalanced data. | Set to `'balanced'` for imbalanced fraud/churn classification. |
| **`random_state`** | Controls random number generator. | Ensures reproducible tie-breaking and feature sampling. | None. | Set to 42 for deterministic results across runs. |

---

### 12.2 Smoothing Regression Trees with `min_samples_leaf`

In regression, if `min_samples_leaf=1`, each leaf prediction can be determined by an isolated training point, producing jagged steps. Setting `min_samples_leaf` to a moderate value (e.g. 15 or 30) forces the leaf prediction to average over multiple points, smoothing the piecewise-constant steps and eliminating extreme local variance.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 4: Demonstration of min_samples_leaf Smoothing
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 12 Code: Smoothing Regression Trees via min_samples_leaf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# Fit trees with min_samples_leaf = 1, 10, and 40
tree_l1 = DecisionTreeRegressor(min_samples_leaf=1, random_state=42).fit(X_train, y_train)
tree_l10 = DecisionTreeRegressor(min_samples_leaf=10, random_state=42).fit(X_train, y_train)
tree_l40 = DecisionTreeRegressor(min_samples_leaf=40, random_state=42).fit(X_train, y_train)

# Figure 12.1: min_samples_leaf = 1 (Jagged Steps)
plt.figure(figsize=(9, 5))
plt.scatter(X_train, y_train, alpha=0.25, label='Train Data')
plt.plot(x_dense, tree_l1.predict(x_dense), linewidth=2, label='min_samples_leaf = 1 (Jagged)')
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.title("Figure 12.1: Unconstrained Leaf Size (min_samples_leaf=1) Produces Jagged Steps")
plt.legend()
plt.show()

# Figure 12.2: min_samples_leaf = 10 (Moderate Smoothing)
plt.figure(figsize=(9, 5))
plt.scatter(X_train, y_train, alpha=0.25, label='Train Data')
plt.plot(x_dense, tree_l10.predict(x_dense), linewidth=2, label='min_samples_leaf = 10 (Smooth)')
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.title("Figure 12.2: Moderate Leaf Size (min_samples_leaf=10) Balances Smoothness")
plt.legend()
plt.show()

# Figure 12.3: min_samples_leaf = 40 (Strong Smoothing)
plt.figure(figsize=(9, 5))
plt.scatter(X_train, y_train, alpha=0.25, label='Train Data')
plt.plot(x_dense, tree_l40.predict(x_dense), linewidth=2, label='min_samples_leaf = 40 (Very Smooth)')
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.title("Figure 12.3: Large Leaf Size (min_samples_leaf=40) Produces Broad Macro-Steps")
plt.legend()
plt.show()

print(f"Leaf=1  Tree Leaf Count: {tree_l1.get_n_leaves()}, Max Depth: {tree_l1.get_depth()}")
print(f"Leaf=10 Tree Leaf Count: {tree_l10.get_n_leaves()}, Max Depth: {tree_l10.get_depth()}")
print(f"Leaf=40 Tree Leaf Count: {tree_l40.get_n_leaves()}, Max Depth: {tree_l40.get_depth()}")
"""))

    return cells
