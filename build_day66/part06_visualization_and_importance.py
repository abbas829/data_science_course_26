"""
part06_visualization_and_importance.py
Chapters 16, 17, and 18 for Week 10 Day 66:
- Chapter 16: Visualizing and Reading Trees
- Chapter 17: Decision Regions and Decision Boundaries
- Chapter 18: Feature Importance and Interpretability
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 16 MARKDOWN: Visualizing and Reading Trees
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART IV — VISUALIZATION AND INTERPRETATION

# Chapter 16 — Visualizing and Reading Trees

### 16.1 Reading Decision Tree Visualizations

Decision trees offer a unique degree of local interpretability: every individual prediction can be traced through an explicit sequence of Boolean conditions.

In a standard `plot_tree` diagram, each internal node and leaf contains:
1. **Splitting Condition**: The feature and threshold evaluated (e.g., `Income <= 67.50`). Observations satisfying the condition follow the **Left Branch**; those failing it follow the **Right Branch**.
2. **Impurity Metric**: The numerical value of Gini, Entropy, or MSE within that subset.
3. **Sample Count (`samples`)**: The number of training observations that reached that node.
4. **Value Array (`value`)**:
   - For classification: The distribution of observations across classes (e.g., `value = [18, 2]`).
   - For regression: The mean target value of samples in that node.
5. **Class Assignment (`class`)**: The majority class label in that node.

---

### 16.2 Extracting Text Rules

Scikit-learn provides `export_text` (`sklearn.tree.export_text`), which converts the internal binary tree into an indented string representation suitable for logging, regulatory compliance, or embedding into business rule engines.

---

### 16.3 The Illusion of White-Box Interpretability

While shallow trees (depth $\le 3$ or $4$) are genuinely human-interpretable, this interpretability breaks down rapidly as depth increases:
- A tree of depth 8 can have 256 leaves and hundreds of complex interacting rules.
- Tracing an individual path may be simple, but understanding the **global interaction structure** becomes cognitively impossible.
- Furthermore, because CART splits are greedy, the chosen features near the root reflect local variance rather than true underlying causal relationships.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Plotting and Rule Extraction
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 16 Code: Visualizing Tree Topologies and Extracting Text Rules
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

# Load standard benchmark dataset
iris = load_iris()
X_iris, y_iris = iris.data, iris.target
feature_names = iris.feature_names
class_names = list(iris.target_names)

# Fit shallow classification tree (depth=3)
clf_iris = DecisionTreeClassifier(max_depth=3, random_state=42)
clf_iris.fit(X_iris, y_iris)

# Figure 16.1: High-Resolution Tree Diagram
plt.figure(figsize=(12, 8))
plot_tree(
    clf_iris,
    feature_names=feature_names,
    class_names=class_names,
    rounded=True,
    proportion=False
)
plt.title("Figure 16.1: Full Decision Tree Diagram (Iris Dataset, Depth=3)")
plt.show()

# Print formal text decision rules
print("Formal Extracted Decision Rules:")
print(export_text(clf_iris, feature_names=feature_names))
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 17 MARKDOWN: Decision Regions and Decision Boundaries
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 17 — Decision Regions and Decision Boundaries

### 17.1 Axis-Aligned Boundaries vs. Continuous Curves

Decision trees can only partition feature space using orthogonal cuts parallel to coordinate axes.
When the true decision boundary between classes is diagonal or curved (e.g., $X_1 + X_2 = c$):
- A **Logistic Regression** model captures the boundary with a single linear parameter: $\beta_1 X_1 + \beta_2 X_2 = 0$.
- A **Decision Tree** must approximate the smooth diagonal boundary using a **staircase pattern** of alternating horizontal and vertical cuts. Capturing a smooth diagonal line with high fidelity requires an enormous number of splits and large sample sizes, making trees inefficient for inherently linear relationships.

Let us visualize the evolution of decision boundaries as tree depth increases from a stump to an unconstrained tree.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Visualizing 2D Decision Boundaries
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 17 Code: Visualizing 2D Decision Boundaries Across Depths
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# Generate two interleaving half-moons
X_moons, y_moons = make_moons(n_samples=400, noise=0.25, random_state=42)

# Define grid for contour plots
x_min, x_max = X_moons[:, 0].min() - 0.5, X_moons[:, 0].max() + 0.5
y_min, y_max = X_moons[:, 1].min() - 0.5, X_moons[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
grid_data = np.c_[xx.ravel(), yy.ravel()]

# Figure 17.1: Logistic Regression Boundary (Smooth Linear)
lr = LogisticRegression(random_state=42).fit(X_moons, y_moons)
z_lr = lr.predict(grid_data).reshape(xx.shape)
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, z_lr, alpha=0.3)
plt.scatter(X_moons[:, 0], X_moons[:, 1], edgecolors='black', alpha=0.8)
plt.title("Figure 17.1: Logistic Regression Boundary (Smooth Global Line)")
plt.xlabel("Feature X1")
plt.ylabel("Feature X2")
plt.show()

# Figure 17.2: Decision Tree Depth = 1 (Stump)
t_d1 = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_moons, y_moons)
z_d1 = t_d1.predict(grid_data).reshape(xx.shape)
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, z_d1, alpha=0.3)
plt.scatter(X_moons[:, 0], X_moons[:, 1], edgecolors='black', alpha=0.8)
plt.title("Figure 17.2: Decision Stump (Depth=1, Single Orthogonal Cut)")
plt.xlabel("Feature X1")
plt.ylabel("Feature X2")
plt.show()

# Figure 17.3: Decision Tree Depth = 3 (Balanced Stepwise Boundary)
t_d3 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_moons, y_moons)
z_d3 = t_d3.predict(grid_data).reshape(xx.shape)
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, z_d3, alpha=0.3)
plt.scatter(X_moons[:, 0], X_moons[:, 1], edgecolors='black', alpha=0.8)
plt.title("Figure 17.3: Decision Tree (Depth=3, Balanced Rectangular Partition)")
plt.xlabel("Feature X1")
plt.ylabel("Feature X2")
plt.show()

# Figure 17.4: Unconstrained Decision Tree (Overfitted Staircase)
t_dfull = DecisionTreeClassifier(random_state=42).fit(X_moons, y_moons)
z_dfull = t_dfull.predict(grid_data).reshape(xx.shape)
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, z_dfull, alpha=0.3)
plt.scatter(X_moons[:, 0], X_moons[:, 1], edgecolors='black', alpha=0.8)
plt.title("Figure 17.4: Unconstrained Tree (Severe Overfitting, Memorizes Island Noise)")
plt.xlabel("Feature X1")
plt.ylabel("Feature X2")
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 18 MARKDOWN: Feature Importance and Interpretability
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 18 — Feature Importance and Interpretability

### 18.1 Impurity-Based Feature Importance (MDI)

Scikit-learn computes feature importance via **Mean Decrease in Impurity (MDI)**:
$$\text{MDI}(j) = \sum_{t \in \mathcal{T}, v(t) = j} \frac{N_t}{N} \Delta I(t)$$
where:
- $\mathcal{T}$ is the set of all internal nodes in the tree.
- $v(t) = j$ indicates that feature $j$ was selected to split node $t$.
- $N_t / N$ is the fraction of total samples reaching node $t$.
- $\Delta I(t)$ is the impurity decrease achieved by the split at node $t$.

The values are normalized across all features such that $\sum_{j=1}^p \text{MDI}(j) = 1.0$.

---

### 18.2 The Pitfalls and Biases of MDI

While widely cited, MDI has severe vulnerabilities in real-world applications:
1. **High-Cardinality Bias**: Features with many unique continuous values or high-cardinality categorical encodings offer many more candidate cutpoints. As a result, random numerical noise columns often receive artificially elevated MDI scores simply because greedy algorithms can exploit minor variance fluctuations in the training set.
2. **Correlation Dilution**: When two features $X_1$ and $X_2$ are highly collinear, the tree selects one at an early node. The second feature's importance drops substantially, even though both carry identical predictive signal.
3. **Training Data Overfitting**: MDI is computed entirely on the **training set**. If an unpruned tree memorizes noise, pure noise features can receive substantial MDI scores.

---

### 18.3 Permutation Feature Importance (MDA)

To overcome the training-set bias of MDI, **Permutation Feature Importance** (Breiman, 2001) is evaluated on a held-out validation set:
1. Record baseline evaluation score (e.g., ROC-AUC, accuracy, or negative RMSE) on the validation set.
2. For each feature $j$:
   - Randomly shuffle (permute) the values in column $j$, destroying its relationship with target $y$.
   - Compute the new evaluation score on the shuffled validation data.
   - The drop in score defines the permutation importance of feature $j$.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 3: MDI vs. Permutation Importance
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 18 Code: Contrasting MDI (Impurity) vs. Permutation Feature Importance
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

# Generate synthetic data with 2 informative features, 1 correlated feature, and 1 pure noise feature
rng = np.random.default_rng(42)
n_obs = 1000
x_inf1 = rng.normal(0, 1, size=n_obs)
x_inf2 = rng.normal(0, 1, size=n_obs)
x_corr = x_inf1 + rng.normal(0, 0.1, size=n_obs) # 99% correlated with x_inf1
x_noise = rng.uniform(0, 100, size=n_obs)        # High-cardinality pure random noise

# Ground truth: y depends solely on x_inf1 and x_inf2
y_imp = ((x_inf1 + x_inf2) > 0.0).astype(int)

X_imp_df = pd.DataFrame({
    'Informative_1': x_inf1,
    'Informative_2': x_inf2,
    'Correlated_to_1': x_corr,
    'Random_Noise': x_noise
})

X_tr_imp, X_val_imp, y_tr_imp, y_val_imp = train_test_split(X_imp_df, y_imp, test_size=0.3, random_state=42)

# Train decision tree
clf_imp = DecisionTreeClassifier(max_depth=5, random_state=42)
clf_imp.fit(X_tr_imp, y_tr_imp)

# 1. MDI Impurity Importance
mdi_importances = clf_imp.feature_importances_

# 2. Permutation Importance on Held-Out Validation Set
perm_result = permutation_importance(
    clf_imp, X_val_imp, y_val_imp,
    n_repeats=15, random_state=42, scoring='accuracy'
)
perm_importances = perm_result.importances_mean

# Summary DataFrame
df_feat_imp = pd.DataFrame({
    'Feature': X_imp_df.columns,
    'MDI (Impurity)': np.round(mdi_importances, 4),
    'Permutation (Val Score Drop)': np.round(perm_importances, 4)
})
print("Feature Importance Comparison Table:")
print(df_feat_imp.to_string(index=False))

# Figure 18.1: MDI Feature Importance Bar Chart
plt.figure(figsize=(8, 4))
plt.barh(X_imp_df.columns, mdi_importances)
plt.xlabel("MDI Importance (Normalized)")
plt.title("Figure 18.1: Impurity-Based Feature Importance (MDI)")
plt.show()

# Figure 18.2: Permutation Feature Importance Bar Chart
plt.figure(figsize=(8, 4))
plt.barh(X_imp_df.columns, perm_importances)
plt.xlabel("Drop in Validation Accuracy")
plt.title("Figure 18.2: Permutation Feature Importance on Held-Out Validation Data")
plt.show()
"""))

    return cells
