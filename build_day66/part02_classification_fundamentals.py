"""
part02_classification_fundamentals.py
Chapters 5, 6, and 7 for Week 10 Day 66:
- Chapter 5: Decision Trees for Classification
- Chapter 6: Gini Impurity, Entropy, and Information Gain
- Chapter 7: Classification Tree Predictions and Probabilities
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 5 MARKDOWN: Decision Trees for Classification
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 5 — Decision Trees for Classification

### 5.1 Classification in Terminal Nodes

In a classification tree, the target variable $y$ takes discrete class labels $k \in \{1, 2, \dots, K\}$.

Let node $m$ represent a region $R_m$ containing $N_m$ observations. The number of observations belonging to class $k$ in node $m$ is:
$$N_{m,k} = \sum_{i \in R_m} \mathbb{I}(y_i = k)$$

The empirical probability of class $k$ in node $m$ is the sample proportion:
$$\hat{p}_{m,k} = \frac{N_{m,k}}{N_m} = \frac{1}{N_m} \sum_{i \in R_m} \mathbb{I}(y_i = k)$$

The **predicted class** for any observation falling into leaf $R_m$ is determined by the majority vote (mode):
$$\hat{y}_{R_m} = \arg\max_{k \in \{1, \dots, K\}} \hat{p}_{m,k}$$

The **predicted probability vector** is:
$$\hat{\mathbf{p}}(\mathbf{x}) = [\hat{p}_{m,1}, \hat{p}_{m,2}, \dots, \hat{p}_{m,K}]^T \quad \text{for } \mathbf{x} \in R_m$$

---

### 5.2 Mathematical Definitions of Impurity Metrics

To decide how to split a node, we need a mathematical function that quantifies the "impurity" or disorder of the class distribution within the node. An ideal node is **pure** (contains only observations of a single class), where impurity is zero.

#### 1. Gini Impurity (Breiman et al., 1984)
Gini impurity measures the probability that a randomly chosen element from the node would be incorrectly labeled if it were randomly labeled according to the class distribution:
$$G(m) = \sum_{k=1}^K \hat{p}_{m,k} (1 - \hat{p}_{m,k}) = \sum_{k=1}^K \hat{p}_{m,k} - \sum_{k=1}^K \hat{p}_{m,k}^2 = 1 - \sum_{k=1}^K \hat{p}_{m,k}^2$$

- **Pure Node**: If all samples belong to class 1 ($\hat{p}_1 = 1$, $\hat{p}_{k \ne 1} = 0$):
  $$G = 1 - (1^2 + 0^2 + \dots) = 0$$
- **Maximum Impurity (Binary)**: When classes are equally balanced ($\hat{p}_1 = 0.5, \hat{p}_2 = 0.5$):
  $$G_{\text{max}} = 1 - (0.5^2 + 0.5^2) = 1 - 0.50 = 0.50$$
- **Maximum Impurity ($K$ classes)**: When all $K$ classes are uniformly distributed ($\hat{p}_k = 1/K$):
  $$G_{\text{max}} = 1 - K \left(\frac{1}{K}\right)^2 = 1 - \frac{1}{K}$$

#### 2. Shannon Entropy (Quinlan, 1986 / ID3, C4.5)
Entropy originates from information theory (Claude Shannon, 1948) and quantifies the expected information content (uncertainty in bits) of a message drawn from the distribution:
$$H(m) = -\sum_{k=1}^K \hat{p}_{m,k} \log_2(\hat{p}_{m,k})$$

- **The Limit Convention**: In information theory, if a class has zero probability ($\hat{p}_k = 0$), its contribution is defined as:
  $$0 \log_2(0) \equiv \lim_{p \to 0^+} p \log_2(p) = \lim_{p \to 0^+} \frac{\log_2(p)}{1/p} \stackrel{\text{L'Hôpital}}{=} \lim_{p \to 0^+} \frac{1 / (p \ln 2)}{-1/p^2} = \lim_{p \to 0^+} \frac{-p}{\ln 2} = 0$$
- **Pure Node**: $H = - (1 \log_2 1) = 0$ bits.
- **Maximum Impurity (Binary)**: $\hat{p}_1 = 0.5, \hat{p}_2 = 0.5 \implies H_{\text{max}} = - (0.5 \log_2 0.5 + 0.5 \log_2 0.5) = - (0.5(-1) + 0.5(-1)) = 1.0$ bit.
- **Maximum Impurity ($K$ classes)**: $\hat{p}_k = 1/K \implies H_{\text{max}} = \log_2(K)$ bits.

---

### 5.3 Step-by-Step Numerical Calculations

Let us calculate Gini Impurity and Entropy for four diagnostic node distributions:

1. **Pure Binary Node** ($N_1 = 10, N_2 = 0$, Total $N = 10$):
   $$\hat{p} = [1.0, 0.0]$$
   $$G = 1 - (1.0^2 + 0.0^2) = 0.0000$$
   $$H = -(1.0 \log_2 1.0 + 0) = 0.0000 \text{ bits}$$

2. **Balanced Binary Node** ($N_1 = 10, N_2 = 10$, Total $N = 20$):
   $$\hat{p} = [0.5, 0.5]$$
   $$G = 1 - (0.5^2 + 0.5^2) = 1 - 0.50 = 0.5000$$
   $$H = -(0.5 \log_2 0.5 + 0.5 \log_2 0.5) = 1.0000 \text{ bit}$$

3. **Imbalanced Binary Node** ($N_1 = 16, N_2 = 4$, Total $N = 20$):
   $$\hat{p} = [0.8, 0.2]$$
   $$G = 1 - (0.8^2 + 0.2^2) = 1 - (0.64 + 0.04) = 1 - 0.68 = 0.3200$$
   $$H = -(0.8 \log_2 0.8 + 0.2 \log_2 0.2) \approx -(0.8(-0.3219) + 0.2(-2.3219)) = -(-0.2575 - 0.4644) = 0.7219 \text{ bits}$$

4. **Multiclass Node** ($N_1 = 10, N_2 = 20, N_3 = 20$, Total $N = 50$):
   $$\hat{p} = [0.2, 0.4, 0.4]$$
   $$G = 1 - (0.2^2 + 0.4^2 + 0.4^2) = 1 - (0.04 + 0.16 + 0.16) = 1 - 0.36 = 0.6400$$
   $$H = -(0.2 \log_2 0.2 + 0.4 \log_2 0.4 + 0.4 \log_2 0.4) \approx -(0.2(-2.3219) + 2 \times 0.4(-1.3219)) \approx 1.5219 \text{ bits}$$
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Numerical Impurity Verification
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 5 Code: Automated Computation & Verification of Gini Impurity and Entropy
import numpy as np
import pandas as pd

def compute_gini(counts: list[int]) -> float:
    '''Calculates Gini Impurity for a list of class counts.'''
    arr = np.array(counts, dtype=float)
    total = np.sum(arr)
    if total == 0:
        return 0.0
    probs = arr / total
    return float(1.0 - np.sum(probs ** 2))

def compute_entropy(counts: list[int]) -> float:
    '''Calculates Shannon Entropy (in bits) for a list of class counts.'''
    arr = np.array(counts, dtype=float)
    total = np.sum(arr)
    if total == 0:
        return 0.0
    probs = arr / total
    # Convention: 0 * log2(0) = 0
    nonzero_probs = probs[probs > 0]
    return float(-np.sum(nonzero_probs * np.log2(nonzero_probs)))

# Evaluate the 4 cases
scenarios = [
    ("Pure Binary Node", [10, 0]),
    ("Balanced Binary Node", [10, 10]),
    ("Imbalanced Binary Node", [16, 4]),
    ("Multiclass Node (3 Classes)", [10, 20, 20])
]

table_rows = []
for name, counts in scenarios:
    p = np.array(counts) / np.sum(counts)
    g = compute_gini(counts)
    h = compute_entropy(counts)
    table_rows.append({
        "Scenario": name,
        "Counts": str(counts),
        "Probabilities": str(np.round(p, 3).tolist()),
        "Gini Impurity": round(g, 4),
        "Entropy (bits)": round(h, 4)
    })

df_imp = pd.DataFrame(table_rows)
print("Diagnostic Node Impurity Calculations:")
print(df_imp.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 6 MARKDOWN: Impurity Reduction & Information Gain
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 6 — Gini Impurity, Entropy, and Information Gain

### 6.1 Weighted Child Impurity and Impurity Reduction

When evaluating a split candidate at parent node $m$ with $n$ samples, the candidate divides the data into left child $L$ with $n_L$ samples and right child $R$ with $n_R$ samples ($n = n_L + n_R$).

The **Weighted Impurity of the Child Nodes** is:
$$I_{\text{children}}(j, s) = \frac{n_L}{n} I(L) + \frac{n_R}{n} I(R)$$
where $I(\cdot)$ is either Gini impurity $G(\cdot)$ or Shannon entropy $H(\cdot)$.

The **Impurity Reduction** (Improvement) produced by split $(j, s)$ is:
$$\Delta I(j, s) = I(\text{parent}) - I_{\text{children}}(j, s) = I(\text{parent}) - \left( \frac{n_L}{n} I(L) + \frac{n_R}{n} I(R) \right)$$

When Shannon Entropy $H$ is chosen as the impurity metric $I$, this reduction is formally known as **Information Gain**:
$$\text{Information Gain}(j, s) = H(\text{parent}) - \left( \frac{n_L}{n} H(L) + \frac{n_R}{n} H(R) \right)$$

---

### 6.2 Comparison of Two Candidate Splits

Consider a parent node with 40 observations: 20 Class 0 and 20 Class 1 ($\hat{p} = [0.5, 0.5]$).
Parent Gini: $G_{\text{parent}} = 0.5000$. Parent Entropy: $H_{\text{parent}} = 1.0000$ bit.

- **Split A**:
  - Left Child: 18 Class 0, 2 Class 1 ($n_L = 20$). $\hat{p}_L = [0.9, 0.1]$.
    $$G_L = 1 - (0.81 + 0.01) = 0.1800, \quad H_L = -(0.9 \log_2 0.9 + 0.1 \log_2 0.1) \approx 0.4690 \text{ bits}$$
  - Right Child: 2 Class 0, 18 Class 1 ($n_R = 20$). $\hat{p}_R = [0.1, 0.9]$.
    $$G_R = 0.1800, \quad H_R \approx 0.4690 \text{ bits}$$
  - Weighted Gini: $\frac{20}{40}(0.18) + \frac{20}{40}(0.18) = 0.1800 \implies \Delta G = 0.50 - 0.18 = \mathbf{0.3200}$.
  - Weighted Entropy: $\frac{20}{40}(0.4690) + \frac{20}{40}(0.4690) = 0.4690 \implies \text{Info Gain} = 1.00 - 0.4690 = \mathbf{0.5310 \text{ bits}}$.

- **Split B**:
  - Left Child: 20 Class 0, 10 Class 1 ($n_L = 30$). $\hat{p}_L = [0.667, 0.333]$.
    $$G_L = 1 - (0.444 + 0.111) = 0.4444, \quad H_L \approx 0.9183 \text{ bits}$$
  - Right Child: 0 Class 0, 10 Class 1 ($n_R = 10$). $\hat{p}_R = [0.0, 1.0]$ (Pure!).
    $$G_R = 0.0000, \quad H_R = 0.0000 \text{ bits}$$
  - Weighted Gini: $\frac{30}{40}(0.4444) + \frac{10}{40}(0.0) = 0.3333 \implies \Delta G = 0.50 - 0.3333 = \mathbf{0.1667}$.
  - Weighted Entropy: $\frac{30}{40}(0.9183) + 0 = 0.6887 \implies \text{Info Gain} = 1.00 - 0.6887 = \mathbf{0.3113 \text{ bits}}$.

**Conclusion**: Split A yields dramatically superior impurity reduction under both metrics ($\Delta G: 0.3200 > 0.1667$ and Info Gain: $0.5310 > 0.3113$).

---

### 6.3 Empirical Comparison: Gini vs. Entropy

Why do Gini and Entropy almost always produce nearly identical trees in practice?
Using the Taylor series expansion of $\ln(p)$ around $p = 1$:
$$\ln(p) \approx (p - 1) = -(1 - p)$$
Hence:
$$-p \ln(p) \approx p(1 - p)$$
Summing over all classes, Entropy is closely approximated by Gini impurity scaled by a constant factor ($\frac{1}{\ln 2} \approx 1.4427$):
$$H(m) \approx 1.4427 \times G(m)$$

**Computational Consideration**:
- **Gini**: Requires only multiplications and subtractions ($1 - \sum p_k^2$). Extremely fast on modern CPUs.
- **Entropy**: Requires computing logarithmic functions ($\log_2 p_k$), which involve floating-point series approximations and are computationally slower.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Empirical Comparison of Gini vs. Entropy
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 6 Code: Empirical Comparison of Gini Impurity vs. Entropy on Synthetic Data
import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Generate moderate binary classification dataset
X_clf, y_clf = make_classification(
    n_samples=2000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    n_classes=2,
    weights=[0.65, 0.35],
    random_state=42
)

X_tr, X_val, y_tr, y_val = train_test_split(X_clf, y_clf, test_size=0.3, random_state=42)

# Train Gini Tree
t0 = time.time()
tree_gini = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
tree_gini.fit(X_tr, y_tr)
time_gini = time.time() - t0
val_acc_gini = accuracy_score(y_val, tree_gini.predict(X_val))

# Train Entropy Tree
t0 = time.time()
tree_entropy = DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=42)
tree_entropy.fit(X_tr, y_tr)
time_entropy = time.time() - t0
val_acc_entropy = accuracy_score(y_val, tree_entropy.predict(X_val))

print(f"Gini Tree:    Validation Accuracy = {val_acc_gini:.4f}, Fit Time = {time_gini*1000:.2f} ms, Nodes = {tree_gini.tree_.node_count}")
print(f"Entropy Tree: Validation Accuracy = {val_acc_entropy:.4f}, Fit Time = {time_entropy*1000:.2f} ms, Nodes = {tree_entropy.tree_.node_count}")
print(f"Prediction Agreement Rate: {np.mean(tree_gini.predict(X_val) == tree_entropy.predict(X_val)) * 100:.2f}%")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 7 MARKDOWN: Classification Tree Predictions and Probabilities
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 7 — Classification Tree Predictions and Probabilities

### 7.1 Inspecting Decision Tree Internals Safely

Scikit-learn exposes the low-level C-structure of a fitted decision tree via the `.tree_` attribute (`sklearn.tree._tree.Tree`). Understanding these arrays allows you to programmatically trace inference paths, inspect sample counts, and verify internal state:

| Array Attribute | Dimensions | Description |
| :--- | :--- | :--- |
| `tree_.node_count` | Scalar `int` | Total number of nodes (internal + terminal leaves) in the tree. |
| `tree_.feature` | `(n_nodes,)` | Index of feature used for split; equals `-2` for leaf nodes. |
| `tree_.threshold` | `(n_nodes,)` | Split threshold value; equals `-2.0` for leaf nodes. |
| `tree_.children_left` | `(n_nodes,)` | Index of left child node; equals `-1` for leaf nodes. |
| `tree_.children_right` | `(n_nodes,)` | Index of right child node; equals `-1` for leaf nodes. |
| `tree_.impurity` | `(n_nodes,)` | Numerical impurity (Gini, Entropy, or MSE) at each node. |
| `tree_.n_node_samples`| `(n_nodes,)` | Number of unweighted training observations reaching each node. |
| `tree_.value` | `(n_nodes, 1, K)`| Sample counts or class distributions within each node. |

> [!CAUTION]
> **Scikit-Learn Version Sensitivity**: In scikit-learn $\ge 1.3$, `tree_.value` contains class frequencies or distributions. In custom code or extensions, always normalize `tree_.value[node_id, 0]` by its sum to ensure accurate class probability extraction across versions.

---

### 7.2 Class-Probability Calibration and Small Leaves

A decision tree computes predicted probabilities as the raw empirical proportion of training samples in the terminal leaf:
$$\hat{p}_{m,k} = \frac{N_{m,k}}{N_m}$$

This creates severe operational vulnerabilities:
1. **Uncalibrated Probabilities**: If a deep tree grows until leaves contain only 1 or 2 samples, a leaf with 1 observation of Class 1 outputs $\hat{p}_1 = 1.0$ (100% certainty). In reality, that leaf might be located in an overlapping distribution where true population probability is 55%. Decision trees are notoriously **poorly calibrated**—they output extreme 0.0 or 1.0 probabilities for small leaves.
2. **Threshold Selection vs. Default 0.5**: By default, `predict()` applies an argmax threshold (0.5 for binary classification). In imbalanced domains (e.g. 5% fraud or churn), a decision threshold of 0.5 will miss the vast majority of minority cases. The operational threshold must be tuned on validation data according to business costs.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 3: Safe Inspection of Tree Internals and Probabilities
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 7 Code: Deep Inspection of Tree Internals and Probability Distributions
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Train a shallow tree on a small binary dataset
X_demo = np.array([
    [2.1, 15], [1.8, 12], [2.4, 25], [3.5, 45],
    [3.8, 55], [4.1, 60], [1.5, 30], [4.5, 20]
])
y_demo = np.array([0, 0, 0, 1, 1, 1, 0, 1])

clf_demo = DecisionTreeClassifier(max_depth=2, random_state=42)
clf_demo.fit(X_demo, y_demo)

# Safely extract internal node properties
tree_obj = clf_demo.tree_
node_info = []

for node_idx in range(tree_obj.node_count):
    is_leaf = (tree_obj.children_left[node_idx] == -1)
    # Safely extract class distribution
    raw_val = tree_obj.value[node_idx][0]
    prob_dist = raw_val / np.sum(raw_val)
    
    node_info.append({
        "Node ID": node_idx,
        "Type": "Leaf" if is_leaf else "Internal",
        "Feature Index": tree_obj.feature[node_idx] if not is_leaf else None,
        "Threshold": round(tree_obj.threshold[node_idx], 3) if not is_leaf else None,
        "Samples": tree_obj.n_node_samples[node_idx],
        "Impurity (Gini)": round(tree_obj.impurity[node_idx], 4),
        "P(Class 0)": round(prob_dist[0], 3),
        "P(Class 1)": round(prob_dist[1], 3)
    })

df_tree_internals = pd.DataFrame(node_info)
print("Fitted Decision Tree Internal Architecture Table:")
print(df_tree_internals.to_string(index=False))

# Demonstrate predict vs predict_proba
sample_obs = np.array([[3.0, 40]])
print(f"\nInference for Sample [3.0, 40]:")
print(f"Hard Class Prediction (predict):       {clf_demo.predict(sample_obs)[0]}")
print(f"Empirical Probabilities (predict_proba): {clf_demo.predict_proba(sample_obs)[0]}")
"""))

    return cells
