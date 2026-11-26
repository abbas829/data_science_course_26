"""
part03_scratch_split_search.py
Chapters 8 and 9 for Week 10 Day 66:
- Chapter 8: Build a Simple Regression Split Search from Scratch
- Chapter 9: Build a Simple Gini Split Search from Scratch
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 8 MARKDOWN: Build a Simple Regression Split Search
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART II — IMPLEMENTATION FROM SCRATCH

# Chapter 8 — Build a Simple Regression Split Search

### 8.1 The Algorithmic Architecture of a 1D Split Search

To truly comprehend how decision trees evaluate splits, we will construct a teaching implementation of a 1-dimensional regression split evaluator in pure NumPy.

The split search algorithm follows these sequential stages:
1. **Input Validation**: Check that inputs are 1D numeric NumPy arrays, have identical lengths, contain no NaNs or infinite values, and contain sufficient observations ($n \ge 2 \times \text{min\_samples\_leaf}$).
2. **Sort Predictor Values**: Obtain sorted indices of the feature vector $X$. Sorting aligns the target values $y$ in feature order.
3. **Generate Candidate Midpoint Thresholds**: Identify unique adjacent sorted values $x_{(i)}$ and $x_{(i+1)}$ where $x_{(i)} \ne x_{(i+1)}$. The candidate threshold is the midpoint:
   $$s = \frac{x_{(i)} + x_{(i+1)}}{2}$$
4. **Evaluate Child Error Metrics**:
   - For each valid threshold, partition samples into Left ($\le s$) and Right ($> s$).
   - Verify that $|R_L| \ge \text{min\_samples\_leaf}$ and $|R_R| \ge \text{min\_samples\_leaf}$.
   - Compute $\bar{y}_L$, $\text{MSE}_L$, $\bar{y}_R$, and $\text{MSE}_R$.
   - Compute the weighted child MSE:
     $$\text{MSE}_{\text{children}} = \frac{n_L}{n} \text{MSE}_L + \frac{n_R}{n} \text{MSE}_R$$
5. **Optimize and Return**: Find the split maximizing variance reduction:
   $$\Delta \text{MSE} = \text{MSE}_{\text{parent}} - \text{MSE}_{\text{children}}$$

---

### 8.2 Architectural Differences: Scratch vs. Scikit-Learn

While our teaching function implements the exact mathematical logic of CART, production libraries like scikit-learn employ low-level C/Cython optimizations:
- **Prefix Sum Accumulators**: Scikit-learn updates child sums $\sum y$ and $\sum y^2$ in $O(1)$ time by maintaining running cumulative sums, reducing the complexity per feature from $O(n^2)$ to $O(n \log n)$ (dominated by initial sorting).
- **Threshold Conventions**: Scikit-learn computes midpoints using double-precision float arithmetic and may handle exact boundary ties differently depending on machine epsilon.
- **Handling Invariant Features**: Scikit-learn terminates immediately if all feature values in a node are identical.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Scratch Implementation of Regression Split Search
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 8 Code: Pure NumPy Teaching Implementation of 1D Regression Split Search
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

def find_best_regression_split_1d(
    X: np.ndarray,
    y: np.ndarray,
    min_samples_leaf: int = 1
) -> Dict[str, Any]:
    '''
    Searches for the optimal binary split threshold for a single continuous feature
    to minimize Mean Squared Error (variance reduction).
    
    Parameters
    ----------
    X : np.ndarray
        1D array of feature values of length n.
    y : np.ndarray
        1D array of continuous target values of length n.
    min_samples_leaf : int, default=1
        Minimum number of samples required to reside in each child leaf.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary containing:
        - 'best_threshold': float or None if no valid split exists
        - 'best_improvement': float (variance reduction)
        - 'left_mean': float (prediction for left leaf)
        - 'right_mean': float (prediction for right leaf)
        - 'parent_mse': float
        - 'weighted_child_mse': float
        - 'n_left': int
        - 'n_right': int
    '''
    # 1. Rigorous Input Validation
    X_arr = np.asarray(X, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    
    if len(X_arr) != len(y_arr):
        raise ValueError(f"Length mismatch: X has {len(X_arr)} samples, y has {len(y_arr)}.")
    if len(X_arr) == 0:
        raise ValueError("Cannot split an empty dataset.")
    if np.any(np.isnan(X_arr)) or np.any(np.isnan(y_arr)):
        raise ValueError("Input contains NaN values. Impute missing data before splitting.")
    if np.any(np.isinf(X_arr)) or np.any(np.isinf(y_arr)):
        raise ValueError("Input contains infinite values.")
    if min_samples_leaf < 1:
        raise ValueError("min_samples_leaf must be at least 1.")
        
    n = len(y_arr)
    parent_mean = float(np.mean(y_arr))
    parent_mse = float(np.mean((y_arr - parent_mean) ** 2))
    
    # If insufficient samples to split into two valid leaves, return immediately
    if n < 2 * min_samples_leaf:
        return {
            'best_threshold': None,
            'best_improvement': 0.0,
            'left_mean': parent_mean,
            'right_mean': parent_mean,
            'parent_mse': parent_mse,
            'weighted_child_mse': parent_mse,
            'n_left': n,
            'n_right': 0
        }
        
    # 2. Sort predictor and target
    sort_idx = np.argsort(X_arr)
    x_sorted = X_arr[sort_idx]
    y_sorted = y_arr[sort_idx]
    
    # 3. Identify valid candidate midpoints
    unique_x = np.unique(x_sorted)
    if len(unique_x) < 2:
        # All feature values are identical; no valid split possible
        return {
            'best_threshold': None,
            'best_improvement': 0.0,
            'left_mean': parent_mean,
            'right_mean': parent_mean,
            'parent_mse': parent_mse,
            'weighted_child_mse': parent_mse,
            'n_left': n,
            'n_right': 0
        }
        
    candidate_thresholds = (unique_x[:-1] + unique_x[1:]) / 2.0
    
    best_threshold: Optional[float] = None
    best_improvement = -1.0
    best_stats = {}
    
    # 4. Search over candidate thresholds
    for thresh in candidate_thresholds:
        left_mask = (x_sorted <= thresh)
        n_L = int(np.sum(left_mask))
        n_R = n - n_L
        
        # Enforce min_samples_leaf
        if n_L < min_samples_leaf or n_R < min_samples_leaf:
            continue
            
        y_L = y_sorted[left_mask]
        y_R = y_sorted[~left_mask]
        
        mean_L = float(np.mean(y_L))
        mean_R = float(np.mean(y_R))
        
        mse_L = float(np.mean((y_L - mean_L) ** 2))
        mse_R = float(np.mean((y_R - mean_R) ** 2))
        
        weighted_mse = (n_L / n) * mse_L + (n_R / n) * mse_R
        improvement = parent_mse - weighted_mse
        
        if improvement > best_improvement:
            best_improvement = improvement
            best_threshold = float(thresh)
            best_stats = {
                'left_mean': mean_L,
                'right_mean': mean_R,
                'parent_mse': parent_mse,
                'weighted_child_mse': weighted_mse,
                'n_left': n_L,
                'n_right': n_R
            }
            
    return {
        'best_threshold': best_threshold,
        'best_improvement': max(0.0, best_improvement),
        **best_stats
    }

# -------------------------------------------------------------------------
# Test & Verification against scikit-learn
# -------------------------------------------------------------------------
rng = np.random.default_rng(42)
X_test = rng.uniform(0, 10, size=15)
y_test = 2.5 * (X_test > 4.5) + rng.normal(0, 0.2, size=15)

# Run custom scratch implementation
custom_res = find_best_regression_split_1d(X_test, y_test, min_samples_leaf=2)

# Run scikit-learn DecisionTreeRegressor
sk_reg = DecisionTreeRegressor(max_depth=1, min_samples_leaf=2, random_state=42)
sk_reg.fit(X_test.reshape(-1, 1), y_test)
sk_thresh = float(sk_reg.tree_.threshold[0])

print("Regression Split Search Verification Results:")
print(f"Custom Scratch Threshold:    {custom_res['best_threshold']:.4f}")
print(f"Scikit-Learn Tree Threshold: {sk_thresh:.4f}")
print(f"Difference:                  {abs(custom_res['best_threshold'] - sk_thresh):.6e}")
print(f"Parent MSE:                  {custom_res['parent_mse']:.4f}")
print(f"Variance Reduction (Gain):   {custom_res['best_improvement']:.4f}")
print(f"Left Leaf Mean Prediction:   {custom_res['left_mean']:.4f} (n={custom_res['n_left']})")
print(f"Right Leaf Mean Prediction:  {custom_res['right_mean']:.4f} (n={custom_res['n_right']})")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 9 MARKDOWN: Build a Simple Gini Split Search
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 9 — Build a Simple Gini Split Search

### 9.1 Algorithmic Formulation of Classification Gini Search

For classification, instead of minimizing variance (MSE), we minimize the weighted Gini impurity.

Given binary class labels $y \in \{0, 1\}$ and a single feature $X$:
1. **Parent Gini**:
   $$p_0 = \frac{n_0}{n}, \quad p_1 = \frac{n_1}{n} \implies G_{\text{parent}} = 1 - (p_0^2 + p_1^2)$$
2. **Child Gini**:
   For candidate split threshold $s$:
   $$G(L) = 1 - (p_{L,0}^2 + p_{L,1}^2), \quad G(R) = 1 - (p_{R,0}^2 + p_{R,1}^2)$$
3. **Impurity Reduction**:
   $$\Delta G = G_{\text{parent}} - \left( \frac{n_L}{n} G(L) + \frac{n_R}{n} G(R) \right)$$
4. We maximize $\Delta G$ subject to $n_L \ge \text{min\_samples\_leaf}$ and $n_R \ge \text{min\_samples\_leaf}$.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Scratch Implementation of Gini Split Search
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 9 Code: Pure NumPy Teaching Implementation of 1D Gini Classification Split Search
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

def calculate_node_gini(y_subset: np.ndarray) -> float:
    '''Calculates Gini Impurity for binary class array.'''
    if len(y_subset) == 0:
        return 0.0
    p1 = np.mean(y_subset == 1)
    p0 = 1.0 - p1
    return float(1.0 - (p0 ** 2 + p1 ** 2))

def find_best_gini_split_1d(
    X: np.ndarray,
    y: np.ndarray,
    min_samples_leaf: int = 1
) -> Dict[str, Any]:
    '''
    Searches for optimal binary split threshold for 1D feature minimizing Gini Impurity.
    '''
    X_arr = np.asarray(X, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=int).ravel()
    
    if len(X_arr) != len(y_arr):
        raise ValueError("Length mismatch between X and y.")
    if len(X_arr) == 0:
        raise ValueError("Input arrays cannot be empty.")
    if not np.all(np.isin(y_arr, [0, 1])):
        raise ValueError("Binary classification split requires targets in {0, 1}.")
    if min_samples_leaf < 1:
        raise ValueError("min_samples_leaf must be >= 1.")
        
    n = len(y_arr)
    parent_gini = calculate_node_gini(y_arr)
    
    if n < 2 * min_samples_leaf or parent_gini == 0.0:
        return {
            'best_threshold': None,
            'impurity_reduction': 0.0,
            'parent_gini': parent_gini,
            'weighted_child_gini': parent_gini,
            'n_left': n,
            'n_right': 0
        }
        
    sort_idx = np.argsort(X_arr)
    x_sorted = X_arr[sort_idx]
    y_sorted = y_arr[sort_idx]
    
    unique_x = np.unique(x_sorted)
    if len(unique_x) < 2:
        return {
            'best_threshold': None,
            'impurity_reduction': 0.0,
            'parent_gini': parent_gini,
            'weighted_child_gini': parent_gini,
            'n_left': n,
            'n_right': 0
        }
        
    candidate_thresholds = (unique_x[:-1] + unique_x[1:]) / 2.0
    
    best_threshold: Optional[float] = None
    best_reduction = -1.0
    best_stats = {}
    
    for thresh in candidate_thresholds:
        left_mask = (x_sorted <= thresh)
        n_L = int(np.sum(left_mask))
        n_R = n - n_L
        
        if n_L < min_samples_leaf or n_R < min_samples_leaf:
            continue
            
        y_L = y_sorted[left_mask]
        y_R = y_sorted[~left_mask]
        
        gini_L = calculate_node_gini(y_L)
        gini_R = calculate_node_gini(y_R)
        
        weighted_gini = (n_L / n) * gini_L + (n_R / n) * gini_R
        reduction = parent_gini - weighted_gini
        
        if reduction > best_reduction:
            best_reduction = reduction
            best_threshold = float(thresh)
            best_stats = {
                'left_gini': gini_L,
                'right_gini': gini_R,
                'parent_gini': parent_gini,
                'weighted_child_gini': weighted_gini,
                'left_p1': float(np.mean(y_L)),
                'right_p1': float(np.mean(y_R)),
                'n_left': n_L,
                'n_right': n_R
            }
            
    return {
        'best_threshold': best_threshold,
        'impurity_reduction': max(0.0, best_reduction),
        **best_stats
    }

# -------------------------------------------------------------------------
# Test & Comparison against scikit-learn DecisionTreeClassifier(max_depth=1)
# -------------------------------------------------------------------------
X_clf_toy = np.array([1.2, 1.8, 2.5, 3.1, 4.8, 5.2, 6.7, 7.1, 8.4])
y_clf_toy = np.array([0,   0,   0,   0,   1,   1,   1,   1,   1])

scratch_clf_res = find_best_gini_split_1d(X_clf_toy, y_clf_toy, min_samples_leaf=2)

sk_clf = DecisionTreeClassifier(criterion='gini', max_depth=1, min_samples_leaf=2, random_state=42)
sk_clf.fit(X_clf_toy.reshape(-1, 1), y_clf_toy)
sk_clf_thresh = float(sk_clf.tree_.threshold[0])

print("Gini Classification Split Search Verification Results:")
print(f"Scratch Best Threshold:     {scratch_clf_res['best_threshold']:.4f}")
print(f"Scikit-Learn Tree Threshold:{sk_clf_thresh:.4f}")
print(f"Matches Exactly?            {np.isclose(scratch_clf_res['best_threshold'], sk_clf_thresh)}")
print(f"Parent Gini:                {scratch_clf_res['parent_gini']:.4f}")
print(f"Gini Impurity Reduction:    {scratch_clf_res['impurity_reduction']:.4f}")
print(f"Left Child Gini:            {scratch_clf_res['left_gini']:.4f} (P(1)={scratch_clf_res['left_p1']:.2f})")
print(f"Right Child Gini:           {scratch_clf_res['right_gini']:.4f} (P(1)={scratch_clf_res['right_p1']:.2f})")
"""))

    return cells
