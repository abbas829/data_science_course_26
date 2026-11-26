"""
part04_split_gain_and_regularization.py
Sections 5 & 6: Split Gain, Tree Construction, and L1/L2 Regularization
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 5: SPLIT GAIN AND TREE CONSTRUCTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 5 — Split Gain and Tree Construction

### 5.1 Intuitive Concept: Deciding When to Split a Node

In standard CART decision trees (Day 66), a node is split by evaluating variance reduction (regression) or Gini impurity reduction (classification).

In **Second-Order Regularized Boosting (XGBoost-Style)**, a split is evaluated directly on its ability to **maximize the reduction in the regularized objective function**:

$$\text{Gain} = (\text{Loss Reduction from Split}) - (\text{Complexity Cost of New Leaf})$$

Suppose an internal parent node contains instances with gradient sum $G$ and Hessian sum $H$.
If we split the node into a **Left Child** ($I_L$) and a **Right Child** ($I_R$), conservation of gradients and Hessians guarantees:

$$G = G_L + G_R \quad \text{and} \quad H = H_L + H_R$$

From Section 4, the optimal quality score of a node is $-\frac{1}{2}\frac{G^2}{H + \lambda}$.
Therefore:
- **Parent Node Quality Score**: $-\frac{1}{2} \frac{G^2}{H + \lambda}$
- **Children Nodes Quality Score**: $-\frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} \right]$
- **Additional Leaf Penalty**: Adding one split increases the total leaf count $T$ by $1$ ($+ \gamma$).

Subtracting the post-split objective from the pre-split objective yields the **Simplified Split Gain Equation**:

$$\text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda} \right] - \gamma$$

#### Deconstructing Every Term:
1. $\frac{G_L^2}{H_L + \lambda}$: The empirical quality score of the proposed left child node.
2. $\frac{G_R^2}{H_R + \lambda}$: The empirical quality score of the proposed right child node.
3. $\frac{G^2}{H + \lambda}$: The baseline quality score if the parent node is left unsplit.
4. $\frac{1}{2}$: Mathematical scaling factor originating from the Taylor expansion.
5. $\gamma$ (Gamma): The explicit penalty for adding an extra leaf.

> [!IMPORTANT]
> **Pre-Pruning Criterion**:
> If $\text{Gain} \le 0$, the loss reduction achieved by splitting does **not** justify the complexity penalty $\gamma$. The algorithm terminates splitting and declares the node a terminal leaf. This acts as built-in pre-pruning during tree construction.
"""))

    # Code Cell: Implementation of calculate_split_gain with validation and unit tests
    cells.append(("code", r"""import numpy as np
import pandas as pd
from typing import Tuple

def calculate_split_gain(
    G_L: float,
    H_L: float,
    G_R: float,
    H_R: float,
    reg_lambda: float = 1.0,
    gamma: float = 0.0
) -> float:
    '''
    Calculates the second-order regularized split gain (XGBoost-style).
    
    Formula:
      Gain = 0.5 * [ G_L^2/(H_L + lambda) + G_R^2/(H_R + lambda) - G^2/(H + lambda) ] - gamma
      where G = G_L + G_R and H = H_L + H_R.
      
    Parameters
    ----------
    G_L : float
        Sum of first-order gradients in the proposed left child node.
    H_L : float
        Sum of second-order Hessians in the proposed left child node.
    G_R : float
        Sum of first-order gradients in the proposed right child node.
    H_R : float
        Sum of second-order Hessians in the proposed right child node.
    reg_lambda : float, default=1.0
        L2 regularization parameter on leaf weights (lambda >= 0).
    gamma : float, default=0.0
        Minimum loss reduction penalty required to create an additional leaf (gamma >= 0).
        
    Returns
    -------
    gain : float
        The net score gain. If gain <= 0, the split should be rejected.
    '''
    if reg_lambda < 0.0:
        raise ValueError(f"reg_lambda must be non-negative, got {reg_lambda}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    if (H_L + reg_lambda) <= 0.0 or (H_R + reg_lambda) <= 0.0:
        raise ValueError("Effective child denominator (H + lambda) must be strictly positive.")
        
    G_total = G_L + G_R
    H_total = H_L + H_R
    
    left_score = (G_L ** 2) / (H_L + reg_lambda)
    right_score = (G_R ** 2) / (H_R + reg_lambda)
    parent_score = (G_total ** 2) / (H_total + reg_lambda)
    
    gain = 0.5 * (left_score + right_score - parent_score) - gamma
    return float(gain)

# =============================================================================
# UNIT TESTS FOR calculate_split_gain
# =============================================================================
# Test 1: Symmetrical split where G_L = -G_R (Parent G = 0)
g_test1 = calculate_split_gain(G_L=-5.0, H_L=5.0, G_R=5.0, H_R=5.0, reg_lambda=0.0, gamma=0.0)
# Parent G = 0 -> parent_score = 0. Left score = 25/5 = 5. Right score = 25/5 = 5. Gain = 0.5 * (5 + 5 - 0) = 5.0
assert np.isclose(g_test1, 5.0), f"Expected gain 5.0, got {g_test1}"

# Test 2: Ineffective split where child gradient densities equal parent density
# G_L/H_L == G_R/H_R == G/H
g_test2 = calculate_split_gain(G_L=2.0, H_L=4.0, G_R=2.0, H_R=4.0, reg_lambda=0.0, gamma=0.0)
assert np.isclose(g_test2, 0.0), f"Uninformative split should yield exactly 0.0 gain, got {g_test2}"

# Test 3: Rejection via gamma penalty
g_test3 = calculate_split_gain(G_L=-5.0, H_L=5.0, G_R=5.0, H_R=5.0, reg_lambda=0.0, gamma=6.0)
assert g_test3 < 0.0, "Gain with gamma=6.0 must be negative (-1.0)"

print("calculate_split_gain defined and verified with unit tests.")
"""))

    # Code Cell: Split demonstrations (Beneficial, Weak, Rejected)
    cells.append(("code", r"""# -----------------------------------------------------------------------------
# THREE PRACTICAL SPLIT SCENARIOS
# -----------------------------------------------------------------------------
scenarios = [
    {
        "Name": "Scenario 1: Highly Informative Split",
        "Description": "Separates positive and negative gradients sharply (G_L = -12.0, G_R = +10.0)",
        "G_L": -12.0, "H_L": 4.0, "G_R": 10.0, "H_R": 4.0, "lambda": 1.0, "gamma": 1.5
    },
    {
        "Name": "Scenario 2: Weak Marginal Split",
        "Description": "Mild separation of gradients (G_L = -3.0, G_R = -1.0)",
        "G_L": -3.0, "H_L": 3.0, "G_R": -1.0, "H_R": 3.0, "lambda": 1.0, "gamma": 0.5
    },
    {
        "Name": "Scenario 3: Split Rejected by Gamma Penalty",
        "Description": "Modest raw gain of 1.10 overshadowed by gamma = 2.0",
        "G_L": -4.0, "H_L": 2.0, "G_R": 2.0, "H_R": 2.0, "lambda": 1.0, "gamma": 2.0
    }
]

scenario_results = []
for sc in scenarios:
    gain_val = calculate_split_gain(
        sc["G_L"], sc["H_L"], sc["G_R"], sc["H_R"],
        reg_lambda=sc["lambda"], gamma=sc["gamma"]
    )
    decision = "ACCEPT SPLIT" if gain_val > 0.0 else "REJECT (PRUNE)"
    scenario_results.append({
        "Scenario": sc["Name"],
        "G_L": sc["G_L"], "H_L": sc["H_L"], "G_R": sc["G_R"], "H_R": sc["H_R"],
        "Lambda": sc["lambda"], "Gamma": sc["gamma"],
        "Calculated Gain": round(gain_val, 4),
        "Split Decision": decision
    })

print("=" * 85)
print("SPLIT GAIN EVALUATION IN THREE REALISTIC SCENARIOS")
print("=" * 85)
display(pd.DataFrame(scenario_results))
"""))

    # -------------------------------------------------------------------------
    # SECTION 6: L1 AND L2 REGULARIZATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 6 — L1 and L2 Regularization in Tree Boosting

### 6.1 L2 Regularization (Ridge Penalty on Leaf Weights)

As derived in Section 4, L2 regularization penalizes the squared magnitude of leaf weights:

$$\Omega_{\text{L2}}(f) = \frac{1}{2} \lambda \sum_{j=1}^{T} w_j^2$$

- **Effect on Optimal Weights**: $w_j^* = -\frac{G_j}{H_j + \lambda}$.
- **Smooth Shrinkage**: Increasing $\lambda$ shrinks leaf weights continuously toward zero. However, $w_j^*$ **never becomes exactly zero** unless the gradient sum $G_j$ is precisely zero.

---

### 6.2 L1 Regularization (Lasso Penalty and Leaf Sparsity)

When L1 regularization ($\alpha \ge 0$) is incorporated into the tree complexity penalty:

$$\Omega_{\text{L1}}(f) = \alpha \sum_{j=1}^{T} |w_j|$$

The optimization objective for leaf $j$ becomes non-smooth at $w_j = 0$:

$$\min_{w_j} \left[ G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2 + \alpha |w_j| \right]$$

Using subgradient calculus, the exact closed-form minimizer is governed by the **Soft-Thresholding Operator** $S(G_j, \alpha)$:

$$S(G_j, \alpha) = \begin{cases}
G_j - \alpha & \text{if } G_j > \alpha \\
G_j + \alpha & \text{if } G_j < -\alpha \\
0 & \text{if } |G_j| \le \alpha
\end{cases}$$

#### The L1-Regularized Optimal Leaf Weight:
$$w_j^* = -\frac{S(G_j, \alpha)}{H_j + \lambda}$$

> [!IMPORTANT]
> **Exact Sparsity Mechanism**:
> If the absolute gradient magnitude in leaf $j$ is smaller than $\alpha$ ($|G_j| \le \alpha$), the soft-thresholding function evaluates to **exactly 0**. 
> 
> Consequently, $w_j^* = 0.00$. The tree produces **zero prediction offset** for all samples assigned to that leaf, effectively neutralizing spurious terminal partitions and creating structural sparsity in the additive model.
"""))

    # Code Cell: Visual comparison of L1 and L2 regularization
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def soft_threshold(G: np.ndarray, alpha: float) -> np.ndarray:
    '''Applies the soft-thresholding operator: S(G, alpha).'''
    return np.sign(G) * np.maximum(np.abs(G) - alpha, 0.0)

def calculate_regularized_weight(
    G: np.ndarray,
    H: float,
    reg_lambda: float = 0.0,
    reg_alpha: float = 0.0
) -> np.ndarray:
    '''Calculates the combined L1 + L2 regularized leaf weight.'''
    numerator = -soft_threshold(G, reg_alpha)
    denominator = H + reg_lambda
    return numerator / denominator

# Generate gradient range from -5.0 to +5.0 for fixed Hessian H = 2.0
G_range = np.linspace(-5.0, 5.0, 500)
H_fixed = 2.0

# 1. Unregularized: lambda = 0, alpha = 0
w_unreg = calculate_regularized_weight(G_range, H_fixed, reg_lambda=0.0, reg_alpha=0.0)

# 2. Pure L2 Regularization: lambda = 3.0, alpha = 0.0
w_l2 = calculate_regularized_weight(G_range, H_fixed, reg_lambda=3.0, reg_alpha=0.0)

# 3. Pure L1 Regularization: lambda = 0.0, alpha = 2.0
w_l1 = calculate_regularized_weight(G_range, H_fixed, reg_lambda=0.0, reg_alpha=2.0)

# 4. Combined Elastic Net: lambda = 2.0, alpha = 1.5
w_elastic = calculate_regularized_weight(G_range, H_fixed, reg_lambda=2.0, reg_alpha=1.5)

# Figure 1: L2 Smooth Shrinkage vs. L1 Hard Deadzone
fig1, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(G_range, w_unreg, "--", label="Unregularized (w* = -G / H)")
ax1.plot(G_range, w_l2, label="Pure L2 Regularization (lambda = 3.0)")
ax1.plot(G_range, w_l1, label="Pure L1 Regularization (alpha = 2.0)")
ax1.plot(G_range, w_elastic, label="Elastic Net (lambda = 2.0, alpha = 1.5)")
ax1.axhline(0, color="gray", linestyle=":", alpha=0.6)
ax1.axvline(0, color="gray", linestyle=":", alpha=0.6)
ax1.set_title("Optimal Leaf Weight (w*) as a Function of Gradient (G) Across Regularizers")
ax1.set_xlabel("Leaf Gradient Sum (G)")
ax1.set_ylabel("Optimal Leaf Weight (w*)")
ax1.grid(True)
ax1.legend()
plt.tight_layout()
plt.show()

# Verification table at specific gradient values
sample_gradients = np.array([-4.0, -1.5, 0.0, 1.5, 4.0])
df_reg_table = pd.DataFrame({
    "Gradient G": sample_gradients,
    "Unregularized": calculate_regularized_weight(sample_gradients, H_fixed, 0.0, 0.0),
    "L2 Only (lam=3.0)": calculate_regularized_weight(sample_gradients, H_fixed, 3.0, 0.0),
    "L1 Only (alp=2.0)": calculate_regularized_weight(sample_gradients, H_fixed, 0.0, 2.0),
    "Elastic Net (lam=2, alp=1.5)": calculate_regularized_weight(sample_gradients, H_fixed, 2.0, 1.5)
})

print("=" * 80)
print("LEAF WEIGHT VALUES UNDER VARYING REGULARIZATION REGIMES")
print("=" * 80)
display(df_reg_table)
"""))

    # Interpretation Markdown
    cells.append(("markdown", r"""### 6.3 Interpretation of Regularization Geometries

Notice the stark geometric divergence in the plot above:
1. **L2 Regularization (Green Line)**: Rotates the slope of the line downward continuously. The relationship between $G$ and $w^*$ remains linear everywhere: $w^* = -\frac{1}{H + \lambda} G$. The weight is dampened, but non-zero for any non-zero gradient.
2. **L1 Regularization (Orange Line)**: Creates a distinct **horizontal deadzone** across the interval $[-\alpha, +\alpha] = [-2.0, +2.0]$. When $|G| \le 2.0$, $w^* = 0.0000$ exactly! Only when the gradient magnitude exceeds $2.0$ does the weight activate, scaling linearly beyond the threshold.
3. **Elastic Net (Red Line)**: Combines both worlds: enforces an exact sparsity deadzone of width $\alpha = 1.5$ around the origin, while dampening the slope outside the deadzone via $\lambda = 2.0$.
"""))

    return cells
