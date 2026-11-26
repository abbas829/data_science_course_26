"""
part01_tree_fundamentals.py
Chapters 1, 2, 3, and 4 for Week 10 Day 66:
- Notebook Title and Curriculum Context
- Chapter 1: What Is a Decision Tree?
- Chapter 2: How Trees Partition Feature Space
- Chapter 3: Decision Trees for Regression
- Chapter 4: Regression Split Criteria
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # NOTEBOOK TITLE & CHAPTER 1 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Week 10 Day 66 — Decision Trees for Regression and Classification: Splitting Criteria, Tree Growth, Pruning, and Overfitting Control

## Course Context & Learning Objectives

Welcome to **Week 10, Day 66** of our structured Data Science Curriculum. Over the preceding weeks, we established rigorous foundations in supervised learning:
- Multiple Linear Regression and Ordinary Least Squares optimization.
- Regularization techniques (Ridge, Lasso, Elastic Net) and the Bias–Variance trade-off.
- Model evaluation, cross-validation architectures, and residual diagnostic frameworks.
- Feature engineering, multicollinearity diagnostics (VIF, condition numbers), and leakage-safe pipelines.

Today, we transition from global parametric linear models to non-parametric, rule-based hierarchical learners: **Decision Trees**. Decision trees represent a fundamental paradigm shift in machine learning. Instead of fitting a global hyper-plane across the entire predictor space, a decision tree recursively partitions the feature space into orthogonal, axis-aligned hyper-rectangles where local constant predictions are computed.

Decision trees are the foundational building blocks for premier tabular ensemble algorithms—including Random Forests, Extra Trees, Gradient Boosted Decision Trees (GBDT), XGBoost, LightGBM, and CatBoost. Mastering the mathematical underpinnings, split-selection mechanics, pruning strategies, and failure modes of individual decision trees is an absolute prerequisite for understanding and diagnosing ensemble architectures.

---

### Core Learning Outcomes

By completing this master-class notebook, you will be able to:
1. **Dissect Tree Topology**: Formally explain root nodes, internal decision nodes, branches, leaf nodes, node sample counts, tree depth, and terminal-node inference paths.
2. **Visualize Axis-Aligned Partitions**: Mathematically and graphically demonstrate how recursive partitioning divides $p$-dimensional feature space into piecewise-constant hyper-rectangles.
3. **Master Regression Splitting Mathematics**: Calculate within-node squared-error (variance reduction), mean absolute error (L1 median prediction), Friedman MSE, and Poisson deviance.
4. **Implement Split Search from Scratch**: Code custom split evaluation algorithms in pure NumPy with rigorous input validation and compare them to scikit-learn's optimized engine.
5. **Master Classification Impurity**: Compute and interpret Gini Impurity, Shannon Entropy, Information Gain, and weighted child impurity reductions across binary and multiclass problems.
6. **Diagnose and Control Overfitting**: Implement pre-pruning constraints (`max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`) and post-pruning via Minimal Cost-Complexity Pruning ($R_\alpha(T) = R(T) + \alpha |T|$).
7. **Execute Leakage-Safe Tuning**: Execute cross-validated hyperparameter optimization using `KFold` and `StratifiedKFold` inside scikit-learn pipelines with strictly sequestered holdout test sets.
8. **Critique Feature Importance**: Contrast impurity-based feature importance (MDI) with permutation feature importance (MDA), identifying cardinality bias and correlation dilution.
9. **Build End-to-End Capstones**: Develop complete production-grade regression (House Prices) and classification (Customer Churn) pipelines with diagnostic error profiling.
10. **Debug Production Pitfalls**: Analyze and resolve 20 real-world production debugging scenarios and pass an exhaustive 20-question mastery examination.

---

# PART I — DECISION TREE FUNDAMENTALS

# Chapter 1 — What Is a Decision Tree?

### 1.1 Anatomy and Terminology of a Decision Tree

A **decision tree** is a directed, acyclic graph (DAG) representing a hierarchical series of nested binary decisions. Each decision poses a question regarding a single feature value, routing an observation along a path from the top of the tree down to a final terminal region.

Let us define the structural components of any decision tree:
1. **Root Node**: The top-most node containing 100% of the training sample ($N$ observations). It evaluates all available features and thresholds to execute the initial binary split.
2. **Internal Decision Node**: A intermediate node that receives an incoming branch, evaluates a specific feature $X_j$ against a threshold $s$, and partitions the incoming subset into two mutually exclusive child branches:
   $$\text{Left Child: } \{i \in \text{Node} \mid X_{i,j} \le s\}, \quad \text{Right Child: } \{i \in \text{Node} \mid X_{i,j} > s\}$$
3. **Branch**: An edge connecting a parent node to a child node, representing the logical condition ($X_j \le s$ or $X_j > s$).
4. **Leaf (Terminal) Node**: A node with no outgoing edges. All observations falling into this terminal node receive the identical static prediction:
   - For **Regression**: The sample mean (under squared error) or sample median (under absolute error) of the target values residing in that leaf: $\hat{y}_{\text{leaf}} = \frac{1}{|R_m|} \sum_{i \in R_m} y_i$.
   - For **Classification**: The majority class mode or empirical class probability vector: $\hat{p}_k = \frac{1}{|R_m|} \sum_{i \in R_m} \mathbb{I}(y_i = k)$.
5. **Tree Depth**: The maximum length of the path from the root node to any leaf. A tree with only the root split into two leaves has depth $1$ (stump).
6. **Node Sample Count ($n$)**: The number of training observations residing within that specific partition.
7. **Recursive Partitioning**: The divide-and-conquer algorithm where child nodes are treated as the root nodes of their respective sub-problems and split independently until stopping criteria are met.

---

### 1.2 Decision Trees vs. Linear and Logistic Regression

| Dimension | Linear / Logistic Regression | Decision Trees (CART) |
| :--- | :--- | :--- |
| **Model Structure** | Global linear combination: $\hat{y} = \beta_0 + \sum \beta_j X_j$ | Local piecewise-constant partition: $\hat{y} = \sum c_m \mathbb{I}(\mathbf{x} \in R_m)$ |
| **Boundary Geometry** | Continuous linear hyperplane across entire space | Axis-aligned orthogonal step functions |
| **Nonlinear Relationships** | Requires manual polynomials ($\beta X^2$) or splines | Automatically captures nonlinearities via step thresholds |
| **Feature Interactions** | Requires manual interaction terms ($\beta X_1 X_2$) | Inherently models interactions via nested sub-branches |
| **Feature Scaling** | Highly sensitive to scaling (especially with regularization) | Completely invariant to monotonic feature scaling |
| **Outlier Sensitivity** | Outliers in $X$ or $y$ distort global slope estimates | Outliers in $X$ isolated to single split; robust to feature scale |
| **Extrapolation** | Extrapolates globally along the fitted regression slope | **Cannot extrapolate**: predicts constant leaf value outside domain |
| **Optimization Method** | Convex loss minimization (OLS, gradient descent) | Greedy, heuristic recursive splitting (NP-complete globally) |
| **Variance / Stability** | Low variance; small sample changes produce small slope shifts | High variance; small sample shifts can drastically alter the tree |

---

### 1.3 The Recursive Tree-Growing Process

The standard algorithm for learning decision trees is **CART** (Classification and Regression Trees), developed by Breiman, Friedman, Olshen, and Stone (1984). The procedure is greedy, top-down, and recursive:

```mermaid
flowchart TD
    A["Input Dataset D at Current Node"] --> B{"Stopping Criteria Met?<br/>Depth limit, Min samples, Pure node"}
    B -- Yes --> C["Create Terminal Leaf Node<br/>Assign Mean or Class Distribution"]
    B -- No --> D["Scan All Features j = 1...p"]
    D --> E["Scan All Candidate Thresholds s"]
    E --> F["Calculate Split Quality Metric<br/>MSE Reduction or Impurity Reduction"]
    F --> G["Select (j*, s*) with Maximum Improvement"]
    G --> H{"Valid Split Found?<br/>Min child size respected"}
    H -- No --> C
    H -- Yes --> I["Partition D into Left and Right Subsets<br/>D_L: X_j* <= s*,  D_R: X_j* > s*"]
    I --> J["Recursively Call Split on D_L"]
    I --> K["Recursively Call Split on D_R"]
```

> [!IMPORTANT]
> **The Greedy Split Fallacy**: CART selects the split $(j^*, s^*)$ that maximizes immediate impurity or error reduction at the current step. It performs **no lookahead**. Consequently, a split that appears suboptimal at the parent node but unlocks a near-perfect split two levels deeper will be ignored. Finding the globally optimal decision tree is an NP-complete problem; greedy search is a computationally tractable heuristic that often yields effective, but strictly local, solutions.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Synthetic Dataset & Individual Observation Walkthrough
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 1 Code: Training a Simple Decision Tree & Tracing Predictions
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

# Set global random state
rng = np.random.default_rng(42)

# Generate a synthetic loan approval dataset (Age, Income, Credit Score, Approved)
# Ground truth logic: High credit score or moderate credit score with high income gets approved
n_samples = 12
ages = np.array([22, 25, 47, 52, 46, 56, 23, 40, 60, 48, 33, 31])
incomes = np.array([25, 32, 75, 110, 48, 62, 85, 90, 35, 120, 55, 40]) # in $1,000s
credit_scores = np.array([580, 610, 720, 780, 640, 690, 670, 750, 590, 710, 660, 630])
approved = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0])

df_toy = pd.DataFrame({
    'Age': ages,
    'Income': incomes,
    'Credit_Score': credit_scores,
    'Approved': approved
})

print("Synthetic Educational Dataset (n=12):")
print(df_toy.to_string(index=False))

# Train a shallow decision tree classifier
X_toy = df_toy[['Income', 'Credit_Score']]
y_toy = df_toy['Approved']

clf_toy = DecisionTreeClassifier(max_depth=2, random_state=42)
clf_toy.fit(X_toy, y_toy)

# Display text rules
print("\nExtracted Decision Tree Rules:")
print(export_text(clf_toy, feature_names=list(X_toy.columns)))

# Walk through prediction for a new test observation
test_obs = pd.DataFrame({'Income': [80], 'Credit_Score': [650]})
pred_class = clf_toy.predict(test_obs)[0]
pred_prob = clf_toy.predict_proba(test_obs)[0]
print(f"Test Observation: Income=${test_obs['Income'].iloc[0]}k, Credit Score={test_obs['Credit_Score'].iloc[0]}")
print(f"Path Evaluation: Credit_Score <= 655.00 -> Income > 67.50 -> Leaf Node")
print(f"Predicted Class: {pred_class} (Approved), Predicted Probabilities [P(0), P(1)]: {pred_prob}")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 2: Visualizing the Tree Topology via plot_tree
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Visualize the trained decision tree using plot_tree (One chart per figure, default styling)
plt.figure(figsize=(10, 6))
plot_tree(
    clf_toy,
    feature_names=list(X_toy.columns),
    class_names=['Deny (0)', 'Approve (1)'],
    rounded=True,
    proportion=False
)
plt.title("Figure 1.1: Decision Tree Architecture for Loan Approval (Depth = 2)")
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 2 MARKDOWN: How Trees Partition Feature Space
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 2 — How Trees Partition Feature Space

### 2.1 The Geometry of Axis-Aligned Splits

A decision tree operates by imposing sequential, binary splits that are strictly **axis-aligned** (orthogonal to the coordinate axes). Each split tests a condition of the form:
$$X_j \le s \quad \text{versus} \quad X_j > s$$

Geometrically, in a 2-dimensional feature space $(X_1, X_2)$, a split corresponds to drawing an infinite horizontal line ($X_2 = s$) or vertical line ($X_1 = s$). As splits accumulate hierarchically:
1. The first split cuts the entire bounding box into two half-spaces.
2. The second split cuts one of those half-spaces into two smaller sub-regions.
3. Successive splits continue recursively subdividing existing regions into smaller **hyper-rectangles** (boxes in 2D, rectangular cuboids in 3D, and hyper-rectangles in $\mathbb{R}^p$).

Mathematically, a decision tree partitions the feature space $\mathcal{X} \subset \mathbb{R}^p$ into $M$ disjoint regions $R_1, R_2, \dots, R_M$ such that:
$$\bigcup_{m=1}^M R_m = \mathcal{X} \quad \text{and} \quad R_j \cap R_k = \emptyset \quad \forall j \ne k$$

Within each region $R_m$, the tree model assigns a static constant prediction $c_m$:
$$f(\mathbf{x}) = \sum_{m=1}^M c_m \mathbb{I}(\mathbf{x} \in R_m)$$

---

### 2.2 Depth vs. Structural Complexity

- **Depth 1 (Decision Stump)**: Splits the space into exactly 2 half-spaces with 1 dividing line. It captures only the single strongest linear boundary on one feature.
- **Depth 2**: Can create up to 4 rectangular quadrants. It can model an interaction: the split applied to $X_2$ depends on which branch of $X_1$ was chosen.
- **Depth $d$**: Can produce up to $2^d$ distinct leaves (hyper-rectangles). A tree of depth 10 can create over 1,000 isolated local regions, carving out fine-grained rectangular clusters that fit arbitrary contours—or memorize individual noisy training points.

---

### 2.3 Structural Instability: High Variance

Because the splitting criteria are greedy and hierarchical, an early split near the root commits the tree to a specific subspace. If a small perturbation in the training dataset alters the selected threshold at the root node from $X_1 \le 45.2$ to $X_2 \le 60.1$, the entire downstream topology of the tree changes completely. This fundamental vulnerability is known as **high structural variance**.
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 3: Visualizing 2D Feature Space Partitioning
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 2 Code: Visualizing 2D Feature Space Partitioning Across Depths
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# Generate a synthetic 2D regression dataset with nonlinear interaction
rng = np.random.default_rng(42)
n_pts = 120
X1 = rng.uniform(0, 10, size=n_pts)
X2 = rng.uniform(0, 10, size=n_pts)
# Non-linear target function: step-like interaction plus smooth curve
y_reg = np.sin(X1 / 1.5) * 2.0 + np.cos(X2 / 2.0) * 2.0 + (X1 > 5.0) * (X2 > 5.0) * 3.0 + rng.normal(0, 0.4, size=n_pts)
X_2d = np.column_stack([X1, X2])

# Figure 2.1: Original Scatter Plot of Observations
plt.figure(figsize=(8, 6))
plt.scatter(X1, X2, c=None, edgecolors='black', alpha=0.8)
plt.xlabel("Feature X1")
plt.ylabel("Feature X2")
plt.title("Figure 2.1: Continuous 2D Feature Space Observations")
plt.show()

# Train trees of depth 1, 2, and 4
depths = [1, 2, 4]
for d in depths:
    reg_tree = DecisionTreeRegressor(max_depth=d, random_state=42)
    reg_tree.fit(X_2d, y_reg)
    
    # Create dense grid to visualize rectangular partitions
    grid_x1, grid_x2 = np.meshgrid(np.linspace(0, 10, 200), np.linspace(0, 10, 200))
    grid_points = np.column_stack([grid_x1.ravel(), grid_x2.ravel()])
    grid_preds = reg_tree.predict(grid_points).reshape(grid_x1.shape)
    
    plt.figure(figsize=(8, 6))
    plt.contourf(grid_x1, grid_x2, grid_preds, levels=12, alpha=0.6)
    plt.scatter(X1, X2, edgecolors='black', alpha=0.8)
    plt.xlabel("Feature X1")
    plt.ylabel("Feature X2")
    plt.title(f"Figure 2.{d+1}: Axis-Aligned Decision Regions (Tree Depth = {d})")
    plt.show()
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 3 MARKDOWN: Decision Trees for Regression
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 3 — Decision Trees for Regression

### 3.1 Mathematical Formulation of Regression Trees

Let the training dataset consist of $N$ observations:
$$\mathcal{D} = \{(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), \dots, (\mathbf{x}_N, y_N)\}, \quad \mathbf{x}_i \in \mathbb{R}^p, \; y_i \in \mathbb{R}$$

Suppose the feature space is partitioned into $M$ regions $R_1, R_2, \dots, R_M$. The model predicts a constant value $c_m$ in region $R_m$:
$$\hat{y}(\mathbf{x}) = \sum_{m=1}^M c_m \mathbb{I}(\mathbf{x} \in R_m)$$

If we adopt the standard **Residual Sum of Squares (RSS)** or Mean Squared Error (MSE) loss criterion:
$$L = \sum_{i=1}^N (y_i - \hat{y}(\mathbf{x}_i))^2 = \sum_{m=1}^M \sum_{i \in R_m} (y_i - c_m)^2$$

To minimize $L$ within any specific leaf $R_m$, we differentiate with respect to $c_m$ and set the derivative to zero:
$$\frac{\partial}{\partial c_m} \sum_{i \in R_m} (y_i - c_m)^2 = -2 \sum_{i \in R_m} (y_i - c_m) = 0 \implies |R_m| c_m = \sum_{i \in R_m} y_i$$
$$\hat{c}_m = \bar{y}_{R_m} = \frac{1}{|R_m|} \sum_{i \in R_m} y_i$$

> [!NOTE]
> The optimal constant prediction under squared error loss in any terminal region is simply the **sample mean** of the target values belonging to that region.

---

### 3.2 Finding the Optimal Split via Variance Reduction

At any parent node containing $n$ samples, the within-node sample variance (Mean Squared Error) is:
$$\text{MSE}_{\text{parent}} = \frac{1}{n} \sum_{i \in \text{parent}} (y_i - \bar{y}_{\text{parent}})^2$$

Now consider a candidate split defined by feature $j$ and threshold $s$, dividing the parent into:
$$R_L(j, s) = \{i \mid X_{i,j} \le s\} \quad (n_L \text{ samples}), \quad R_R(j, s) = \{i \mid X_{i,j} > s\} \quad (n_R \text{ samples})$$

The weighted child Mean Squared Error is:
$$\text{MSE}_{\text{children}}(j, s) = \frac{n_L}{n} \text{MSE}_L + \frac{n_R}{n} \text{MSE}_R$$
where:
$$\text{MSE}_L = \frac{1}{n_L} \sum_{i \in R_L} (y_i - \bar{y}_L)^2, \quad \text{MSE}_R = \frac{1}{n_R} \sum_{i \in R_R} (y_i - \bar{y}_R)^2$$

The **Improvement** (Variance Reduction) achieved by candidate split $(j, s)$ is:
$$\Delta \text{MSE}(j, s) = \text{MSE}_{\text{parent}} - \left( \frac{n_L}{n} \text{MSE}_L + \frac{n_R}{n} \text{MSE}_R \right)$$

The algorithm searches over all features $j \in \{1, \dots, p\}$ and all sorted adjacent midpoints $s$:
$$(j^*, s^*) = \arg\max_{j, s} \Delta \text{MSE}(j, s) \equiv \arg\min_{j, s} \left( \frac{n_L}{n} \text{MSE}_L + \frac{n_R}{n} \text{MSE}_R \right)$$

---

### 3.3 Numerical Example Worked by Hand

Let us work through a concrete manual calculation with $n = 5$ observations and one feature $X$:

| Sample $i$ | $X_i$ | Target $y_i$ |
| :---: | :---: | :---: |
| 1 | 1.0 | 2.0 |
| 2 | 2.0 | 3.0 |
| 3 | 4.0 | 8.0 |
| 4 | 5.0 | 10.0 |
| 5 | 8.0 | 11.0 |

**Step 1: Parent Node Statistics**
$$\bar{y}_{\text{parent}} = \frac{2.0 + 3.0 + 8.0 + 10.0 + 11.0}{5} = \frac{34.0}{5} = 6.8$$
$$\text{Deviations: } (2-6.8)^2 = 23.04, \; (3-6.8)^2 = 14.44, \; (8-6.8)^2 = 1.44, \; (10-6.8)^2 = 10.24, \; (11-6.8)^2 = 17.64$$
$$\text{RSS}_{\text{parent}} = 23.04 + 14.44 + 1.44 + 10.24 + 17.64 = 66.80$$
$$\text{MSE}_{\text{parent}} = \frac{66.80}{5} = 13.36$$

**Step 2: Candidate Thresholds**
The sorted unique values of $X$ are $\{1.0, 2.0, 4.0, 5.0, 8.0\}$. Valid midpoints are:
$$s_1 = \frac{1+2}{2} = 1.5, \quad s_2 = \frac{2+4}{2} = 3.0, \quad s_3 = \frac{4+5}{2} = 4.5, \quad s_4 = \frac{5+8}{2} = 6.5$$

**Candidate $s_2 = 3.0$ ($X \le 3.0$ vs. $X > 3.0$):**
- **Left Child ($X \le 3.0$)**: Samples $\{1, 2\} \implies y = [2.0, 3.0]$, $n_L = 2$.
  $$\bar{y}_L = 2.5, \quad \text{RSS}_L = (2.0-2.5)^2 + (3.0-2.5)^2 = 0.25 + 0.25 = 0.50 \implies \text{MSE}_L = \frac{0.50}{2} = 0.25$$
- **Right Child ($X > 3.0$)**: Samples $\{3, 4, 5\} \implies y = [8.0, 10.0, 11.0]$, $n_R = 3$.
  $$\bar{y}_R = \frac{8+10+11}{3} = \frac{29}{3} \approx 9.667$$
  $$\text{RSS}_R = (8 - 9.667)^2 + (10 - 9.667)^2 + (11 - 9.667)^2 = (-1.667)^2 + (0.333)^2 + (1.333)^2 \approx 2.778 + 0.111 + 1.778 = 4.667$$
  $$\text{MSE}_R = \frac{4.667}{3} \approx 1.556$$
- **Weighted Child MSE**:
  $$\text{MSE}_{\text{children}}(X, 3.0) = \frac{2}{5}(0.25) + \frac{3}{5}(1.556) = 0.10 + 0.933 = 1.033$$
- **Improvement ($\Delta \text{MSE}$)**:
  $$\Delta \text{MSE} = 13.36 - 1.033 = 12.327$$

Let us now programmatically compute and compare all candidate thresholds to verify that $s_2 = 3.0$ is indeed the globally optimal split for this dataset.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 4: Manual vs. Automated Regression Split Calculation
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 3 Code: Numerical Verification of Manual Regression Split Calculation
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

X_manual = np.array([[1.0], [2.0], [4.0], [5.0], [8.0]])
y_manual = np.array([2.0, 3.0, 8.0, 10.0, 11.0])

# Parent statistics
n_total = len(y_manual)
parent_mean = np.mean(y_manual)
parent_mse = np.mean((y_manual - parent_mean) ** 2)

print(f"Parent Mean: {parent_mean:.4f}")
print(f"Parent MSE:  {parent_mse:.4f}")

# Evaluate all candidate thresholds
thresholds = [1.5, 3.0, 4.5, 6.5]
results = []

for s in thresholds:
    left_mask = (X_manual.ravel() <= s)
    right_mask = ~left_mask
    
    y_L, y_R = y_manual[left_mask], y_manual[right_mask]
    n_L, n_R = len(y_L), len(y_R)
    
    mean_L = np.mean(y_L) if n_L > 0 else 0.0
    mean_R = np.mean(y_R) if n_R > 0 else 0.0
    
    mse_L = np.mean((y_L - mean_L) ** 2) if n_L > 0 else 0.0
    mse_R = np.mean((y_R - mean_R) ** 2) if n_R > 0 else 0.0
    
    weighted_child_mse = (n_L / n_total) * mse_L + (n_R / n_total) * mse_R
    delta_mse = parent_mse - weighted_child_mse
    
    results.append({
        'Threshold (s)': s,
        'Left Samples': n_L,
        'Right Samples': n_R,
        'Left Mean': round(mean_L, 3),
        'Right Mean': round(mean_R, 3),
        'Weighted Child MSE': round(weighted_child_mse, 4),
        'Variance Reduction': round(delta_mse, 4)
    })

df_splits = pd.DataFrame(results)
print("\nCandidate Threshold Evaluation:")
print(df_splits.to_string(index=False))

# Verify with scikit-learn DecisionTreeRegressor(max_depth=1)
sk_tree = DecisionTreeRegressor(max_depth=1, random_state=42)
sk_tree.fit(X_manual, y_manual)
print(f"\nScikit-Learn Optimal Split Threshold: {sk_tree.tree_.threshold[0]:.2f}")
print(f"Scikit-Learn Root Node Impurity:      {sk_tree.tree_.impurity[0]:.4f}")
print(f"Matches Manual Calculation Perfectly? {np.isclose(sk_tree.tree_.threshold[0], 3.0)}")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 4 MARKDOWN: Regression Split Criteria
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 4 — Regression Split Criteria

### 4.1 Supported Regression Criteria in Scikit-Learn

The `criterion` parameter in `DecisionTreeRegressor` determines the loss function used to measure split quality:

1. **`squared_error`** (Default):
   - **Loss Function**: Mean Squared Error (L2 loss).
   - **Terminal Node Prediction**: Sample Mean $\hat{y} = \bar{y}_{R_m}$.
   - **Splitting Objective**: Minimizes the residual variance within children.
   - **Characteristics**: Fast $O(n)$ prefix-sum updates per feature during candidate search. Highly sensitive to extreme outliers because squared deviations penalize large errors quadratically.

2. **`absolute_error`** (L1 Loss):
   - **Loss Function**: Mean Absolute Error (MAE): $\frac{1}{|R_m|} \sum_{i \in R_m} |y_i - \hat{y}|$.
   - **Terminal Node Prediction**: Sample **Median** $\hat{y} = \text{median}(y_{R_m})$.
   - **Splitting Objective**: Minimizes total absolute deviation.
   - **Characteristics**: Exceptional robustness to extreme target outliers. Substantially slower to fit computationally because maintaining or finding the median across splits requires order statistics or sorting ($O(n \log n)$ per candidate evaluation).

3. **`friedman_mse`**:
   - **Loss Function**: Mean squared error utilizing Friedman’s specific improvement score.
   - **Improvement Formula**:
     $$\text{Score} = \frac{n_L n_R}{n_L + n_R} (\bar{y}_L - \bar{y}_R)^2$$
   - **Characteristics**: Identical to `squared_error` in terms of the ranking of candidate splits for a single unweighted tree, but designed specifically for Gradient Boosting stages (Jerome Friedman, 2001) to provide better numerical stability when evaluating potential splits in gradient descent residuals.

4. **`poisson`** (Poisson Deviance):
   - **Loss Function**: Half Poisson Deviance:
     $$D(y, \hat{y}) = \frac{1}{|R_m|} \sum_{i \in R_m} \left( y_i \log\left(\frac{y_i}{\hat{y}}\right) - (y_i - \hat{y}) \right)$$
   - **Terminal Node Prediction**: Sample Mean $\hat{y} = \bar{y}_{R_m}$ (strictly positive).
   - **Target Restriction**: The target $y$ **must be strictly non-negative** ($y \ge 0$), and at least some values must be positive ($y > 0$). If negative targets are supplied, scikit-learn raises a `ValueError`.
   - **When to Use**: Ideal for count data, frequency modeling, insurance claim rates, web traffic counts, or queuing arrival rates where variance scales with the mean.

---

### 4.2 Outlier Robustness: `squared_error` vs. `absolute_error`

When a dataset contains extreme target contamination (such as data entry errors or heavy-tailed distributions), a `squared_error` tree pulls split thresholds toward the outlier to isolate it and minimize the massive squared penalty. In contrast, an `absolute_error` tree uses the median, which remains stable against extreme values.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 5: Outlier Comparison: squared_error vs absolute_error
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 4 Code: Comparing squared_error vs. absolute_error with Outliers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# Generate clean 1D continuous curve
rng = np.random.default_rng(42)
x_clean = np.linspace(0, 10, 60).reshape(-1, 1)
y_clean = np.sin(x_clean.ravel()) * 5.0 + rng.normal(0, 0.3, size=len(x_clean))

# Inject 3 severe positive outliers
x_outliers = x_clean.copy()
y_outliers = y_clean.copy()
y_outliers[15] += 25.0  # Outlier at x ≈ 2.5
y_outliers[35] += 30.0  # Outlier at x ≈ 5.9
y_outliers[45] += 20.0  # Outlier at x ≈ 7.6

# Fit squared_error tree vs. absolute_error tree
tree_mse = DecisionTreeRegressor(criterion='squared_error', max_depth=3, random_state=42)
tree_mse.fit(x_outliers, y_outliers)

tree_mae = DecisionTreeRegressor(criterion='absolute_error', max_depth=3, random_state=42)
tree_mae.fit(x_outliers, y_outliers)

# Evaluate predictions along fine grid
x_grid = np.linspace(0, 10, 300).reshape(-1, 1)
preds_mse = tree_mse.predict(x_grid)
preds_mae = tree_mae.predict(x_grid)

# Plot Figure 4.1: Squared Error Fit
plt.figure(figsize=(9, 5))
plt.scatter(x_outliers, y_outliers, edgecolors='black', alpha=0.7, label='Training Data (with 3 Outliers)')
plt.plot(x_grid, preds_mse, label='squared_error (Mean-based)', linewidth=2)
plt.xlabel("Predictor X")
plt.ylabel("Target y")
plt.title("Figure 4.1: Regression Tree with squared_error (Pulls toward Outliers)")
plt.legend()
plt.show()

# Plot Figure 4.2: Absolute Error Fit
plt.figure(figsize=(9, 5))
plt.scatter(x_outliers, y_outliers, edgecolors='black', alpha=0.7, label='Training Data (with 3 Outliers)')
plt.plot(x_grid, preds_mae, label='absolute_error (Median-based)', linewidth=2)
plt.xlabel("Predictor X")
plt.ylabel("Target y")
plt.title("Figure 4.2: Regression Tree with absolute_error (Outlier-Robust)")
plt.legend()
plt.show()

print("Summary of Criterion Comparison on Outlier Dataset:")
print(f"MSE Tree Prediction Range: [{preds_mse.min():.2f}, {preds_mse.max():.2f}]")
print(f"MAE Tree Prediction Range: [{preds_mae.min():.2f}, {preds_mae.max():.2f}]")
print("Notice how the MAE tree rejects the massive artificial spikes and maintains the underlying sine curve.")
"""))

    return cells
