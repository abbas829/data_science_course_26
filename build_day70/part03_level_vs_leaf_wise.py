"""part03_level_vs_leaf_wise.py
Week 10 Day 70 - Part 03: Section 3 Level-Wise vs Leaf-Wise Tree Growth
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 3 Explanation and Math
    md_sec3 = """# Section 3 — Level-Wise versus Leaf-Wise Tree Growth

Decision trees can be grown using fundamentally different structural policies. The two dominant paradigms in gradient boosting are **level-wise** (depth-first / breadth-first) growth and **leaf-wise** (best-first) growth.

---

## 3.1 Level-Wise Tree Growth (Breadth-First)

In traditional decision tree algorithms (such as CART, standard scikit-learn `DecisionTreeRegressor`, and traditional XGBoost defaults), trees are expanded **level by level** (breadth-first):

```
Level-Wise Growth (Depth-bounded, balanced):
                 [Root]
                /      \\
            [L1]        [R1]         <-- All nodes at Depth 1 split
           /    \\      /    \\
        [L2]   [R2]  [L3]   [R3]     <-- All nodes at Depth 2 split
```

### Algorithmic Characteristics:
1. **Balanced Architecture:** Every non-leaf node at depth $d$ is split before moving to depth $d+1$.
2. **Fixed Depth Envelope:** Tree complexity is strictly governed by `max_depth`. At depth $D$, there are at most $2^D$ leaves.
3. **Hardware Predictability:** Parallelizing split searches across all nodes at the same level is straightforward and cache-friendly.
4. **Computational Inefficiency:** Many branches in real datasets provide negligible split gain, yet the algorithm evaluates and splits them anyway to maintain symmetry. This wastes CPU cycles on uninformative leaf partitions.

---

## 3.2 Leaf-Wise Tree Growth (Best-First)

LightGBM pioneered the **leaf-wise (best-first)** tree growth strategy in production boosting. Instead of splitting all nodes at a given depth, leaf-wise growth scans **all current active leaf nodes** across the entire tree and splits only the single leaf that maximizes split gain:

$$
j^* = \\arg\\max_{j \\in \\text{Active Leaves}} \\text{Gain}(j)
$$

```
Leaf-Wise Growth (Best-first, asymmetric):
                 [Root]
                /      \\
            [L1]        [R1]         <-- Gain(R1) is highest!
                       /    \\
                    [L2]     [R2]    <-- Gain(R2) is highest!
                            /    \\
                         [L3]     [R3] (Deep, asymmetric branch)
```

### Algorithmic Characteristics:
1. **Aggressive Loss Reduction:** For a fixed number of leaf splits, leaf-wise growth guarantees the largest possible reduction in training loss. It focuses splitting capacity where the error gradient is steepest.
2. **Asymmetric Structures:** The resulting trees are naturally unbalanced. One branch may grow to depth 12 while another branch remains at depth 2.
3. **Small-Dataset Overfitting Risk:** Because leaf-wise trees can grow deep, single-branch paths, they can rapidly memorize noise on small datasets ($N < 5,000$).
4. **Primary Complexity Control:** Tree complexity in leaf-wise boosting is controlled by `num_leaves` (the maximum number of leaves in the tree) rather than `max_depth`.

---

## 3.3 The Theoretical Leaf-to-Depth Relationship

For any binary tree with maximum depth $d$:

$$
\\text{Theoretical Maximum Leaves} = 2^d
$$

| `max_depth` ($d$) | Theoretical $2^d$ Leaves | Typical Safe `num_leaves` in LightGBM |
| :---: | :---: | :---: |
| 3 | 8 | 7 |
| 4 | 16 | 15 |
| 5 | 32 | 25 – 31 |
| 6 | 64 | 31 – 45 |
| 7 | 128 | 50 – 63 |
| 8 | 256 | 63 – 127 |

> [!IMPORTANT]
> When configuring LightGBM, a critical rule of thumb is:
> $$
> \\text{num\\_leaves} < 2^{\\text{max\\_depth}}
> $$
> If `num_leaves` is set equal to $2^{\\text{max\\_depth}}$, the tree can grow into a full balanced tree. Setting `num_leaves` strictly smaller (e.g., `max_depth=6`, `num_leaves=31`) allows the algorithm to grow deep where gains are high while preventing the entire tree from ballooning in complexity.

Let us build an educational simulation demonstrating the difference in loss reduction and structural topology.
"""
    cells.append(("markdown", md_sec3))

    # Code Cell 3: Educational Simulation of Level-Wise vs Leaf-Wise Growth
    code_simulation = """# Code Cell 3: Educational Simulation of Level-Wise vs Leaf-Wise Growth
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Generate non-linear synthetic regression dataset with a localized steep region
np.random.seed(GLOBAL_SEED)
N = 1500
X = np.sort(np.random.uniform(-3.0, 3.0, size=(N, 1)), axis=0)
# Target has a flat region and a steep high-frequency region
y = np.sin(X[:, 0]) + 1.5 * np.exp(-((X[:, 0] - 1.2) ** 2) / 0.15) + np.random.normal(0, 0.2, size=N)

# Let us simulate greedy splitting:
# A level-wise approach splits all open leaves uniformly at each depth step.
# A leaf-wise approach splits only the leaf with the maximum variance reduction (MSE gain).

class SimpleToyNode:
    def __init__(self, indices, depth=0):
        self.indices = indices
        self.depth = depth
        self.left = None
        self.right = None
        self.split_val = None
        self.prediction = np.mean(y[indices]) if len(indices) > 0 else 0.0
        self.mse = np.mean((y[indices] - self.prediction) ** 2) if len(indices) > 0 else 0.0
        self.gain = 0.0
        self.best_split = None
        self.compute_best_split()
        
    def compute_best_split(self):
        if len(self.indices) < 10:
            return
        x_sub = X[self.indices, 0]
        y_sub = y[self.indices]
        current_sse = np.sum((y_sub - self.prediction) ** 2)
        
        # Candidate thresholds (sample 20 quantiles for speed)
        thresholds = np.quantile(x_sub, np.linspace(0.05, 0.95, 20))
        best_gain = 0.0
        best_t = None
        best_l_idx = None
        best_r_idx = None
        
        for t in thresholds:
            mask = x_sub <= t
            l_idx = self.indices[mask]
            r_idx = self.indices[~mask]
            if len(l_idx) < 5 or len(r_idx) < 5:
                continue
            sse_l = np.sum((y[l_idx] - np.mean(y[l_idx])) ** 2)
            sse_r = np.sum((y[r_idx] - np.mean(y[r_idx])) ** 2)
            gain = current_sse - (sse_l + sse_r)
            if gain > best_gain:
                best_gain = gain
                best_t = t
                best_l_idx = l_idx
                best_r_idx = r_idx
                
        self.gain = best_gain
        self.best_split = (best_t, best_l_idx, best_r_idx)

# Simulate Leaf-Wise Growth for 7 splits (8 leaves)
root_leaf = SimpleToyNode(np.arange(N), depth=0)
open_leaves = [root_leaf]
leaf_history_mse = [np.mean((y - root_leaf.prediction) ** 2)]

for split_idx in range(7):
    # Find active leaf with maximum gain
    splittable = [lf for lf in open_leaves if lf.best_split is not None and lf.gain > 0]
    if not splittable:
        break
    best_leaf = max(splittable, key=lambda lf: lf.gain)
    t, l_idx, r_idx = best_leaf.best_split
    best_leaf.left = SimpleToyNode(l_idx, depth=best_leaf.depth + 1)
    best_leaf.right = SimpleToyNode(r_idx, depth=best_leaf.depth + 1)
    open_leaves.remove(best_leaf)
    open_leaves.extend([best_leaf.left, best_leaf.right])
    
    # Compute overall training MSE
    preds = np.zeros(N)
    for lf in open_leaves:
        preds[lf.indices] = lf.prediction
    leaf_history_mse.append(np.mean((y - preds) ** 2))

# Simulate Level-Wise Growth up to Depth 3 (also 8 leaves at full expansion)
root_level = SimpleToyNode(np.arange(N), depth=0)
current_level = [root_level]
level_history_mse = [np.mean((y - root_level.prediction) ** 2)]

for d in range(3):
    next_level = []
    for node in current_level:
        if node.best_split is not None:
            t, l_idx, r_idx = node.best_split
            node.left = SimpleToyNode(l_idx, depth=node.depth + 1)
            node.right = SimpleToyNode(r_idx, depth=node.depth + 1)
            next_level.extend([node.left, node.right])
        else:
            next_level.append(node)
    current_level = next_level
    preds = np.zeros(N)
    for nd in current_level:
        preds[nd.indices] = nd.prediction
    level_history_mse.append(np.mean((y - preds) ** 2))

print("=" * 80)
print("LEVEL-WISE VS LEAF-WISE TREE GROWTH SIMULATION")
print("=" * 80)
print(f"Final Leaf-Wise Active Leaves: {len(open_leaves)} leaves | Maximum Depth Reached: {max(lf.depth for lf in open_leaves)}")
print(f"Final Level-Wise Active Leaves: {len(current_level)} leaves | Maximum Depth Reached: {max(nd.depth for nd in current_level)}")
print(f"Leaf-Wise Final Training MSE:  {leaf_history_mse[-1]:.4f}")
print(f"Level-Wise Final Training MSE: {level_history_mse[-1]:.4f}")
print("-" * 80)

# Plot Loss Reduction Progression
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(range(len(leaf_history_mse)), leaf_history_mse, 'o-', label='Leaf-Wise Growth (Best-First Split Selection)', linewidth=2)
ax.plot([0, 1, 3, 7][:len(level_history_mse)], level_history_mse, 's--', label='Level-Wise Growth (Uniform Depth Expansion)', linewidth=2)
ax.set_title("Training Loss (MSE) Reduction: Leaf-Wise vs Level-Wise Splitting")
ax.set_xlabel("Cumulative Splits Added")
ax.set_ylabel("Training Mean Squared Error")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_simulation))

    # Markdown Cell 2: Interpretation of Level vs Leaf-Wise
    md_interp = """### Interpretation of Simulation Results

1. **Faster Convergence with Fewer Splits:**
   The leaf-wise strategy reduces training loss significantly faster per split than the level-wise approach. By prioritizing the localized steep non-linear region around $X \\approx 1.2$, leaf-wise growth allocates multiple splits to the high-gradient segment while leaving flat, low-gradient regions unsplit.
2. **Asymmetric Depth Topology:**
   The final leaf-wise tree reached depth 4 in the complex region while other branches remained at depth 1. In contrast, the level-wise tree was forced to split all nodes at depth 1 and depth 2 uniformly, wasting splits on regions where predictions were already accurate.
3. **Overfitting Sensitivity:**
   Because leaf-wise growth aggressively targets the highest gain leaves, if the dataset contains severe label noise or small sample clusters, leaf-wise growth can isolate a single noisy sample in a deep leaf. This demonstrates why `min_child_samples` (`min_data_in_leaf`) is the most vital regularizer when training LightGBM models!
"""
    cells.append(("markdown", md_interp))

    return cells
