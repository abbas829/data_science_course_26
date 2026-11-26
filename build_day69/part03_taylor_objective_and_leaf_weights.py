"""
part03_taylor_objective_and_leaf_weights.py
Sections 3 & 4: Taylor Approximation of the Boosting Objective and Optimal Leaf Weights
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 3: TAYLOR APPROXIMATION AND THE BOOSTING OBJECTIVE
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 3 — Taylor Approximation and the Regularized Objective

### 3.1 The Optimization Dilemma in Tree Boosting

In classical Gradient Boosting, at each stage $t$, we want to find a tree $f_t(x)$ that minimizes the total empirical loss:

$$\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\left(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\right)$$

Where:
- $n$ is the total number of training samples.
- $y_i$ is the actual target for sample $i$.
- $\hat{y}_i^{(t-1)}$ is the accumulated prediction from the first $t-1$ trees (fixed and frozen).
- $f_t(x_i)$ is the prediction of the new tree being added at stage $t$.

For general non-linear, non-quadratic losses (such as logistic loss, gamma deviance, or Cox proportional hazards), evaluating and minimizing this sum across all possible tree split topologies is computationally intractable ($NP$-hard).

---

### 3.2 The Second-Order Taylor Approximation

In 2014–2016, Tianqi Chen and Carlos Guestrin formulated the theoretical foundation of **XGBoost** by applying a **second-order Taylor polynomial expansion** around the current prediction $\hat{y}_i^{(t-1)}$:

$$l\left(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\right) \approx l\left(y_i, \hat{y}_i^{(t-1)}\right) + g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2$$

#### Variable and Term Breakdown:
1. **$l(y_i, \hat{y}_i^{(t-1)})$ (The Zeroth-Order Term)**: The loss already incurred by the existing ensemble. Because the previous trees are frozen, this term is a **pure constant** with respect to the new tree $f_t$. It has zero gradient with respect to $f_t$ and can be completely discarded from the optimization objective!
2. **$g_i = \frac{\partial l(y_i, \hat{y}_i)}{\partial \hat{y}_i}$ (First-Order Gradient)**: The local slope of the loss at the current prediction.
3. **$f_t(x_i)$ (The Step Size / Tree Output)**: The value predicted by the new tree for sample $x_i$.
4. **$h_i = \frac{\partial^2 l(y_i, \hat{y}_i)}{\partial \hat{y}_i^2}$ (Second-Order Hessian)**: The local curvature of the loss.
5. **$\frac{1}{2} h_i f_t(x_i)^2$ (The Quadratic Curvature Term)**: Penalizes steps that move into regions where the loss surface curves upwards aggressively.

Omitting the constant zeroth-order term, the simplified empirical objective at round $t$ becomes:

$$\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{n} \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2 \right]$$

---

### 3.3 The Regularized Objective Function

To prevent the newly added tree from growing arbitrarily deep and memorizing training noise, modern boosting adds an explicit **tree complexity penalty** $\Omega(f_t)$:

$$\text{Obj}^{(t)} = \sum_{i=1}^{n} \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2 \right] + \Omega(f_t)$$

#### The Tree Complexity Penalty $\Omega(f)$:
$$\Omega(f) = \gamma T + \frac{1}{2} \lambda \sum_{j=1}^{T} w_j^2$$

| Symbol | Mathematical Entity | Role in Regularization |
| :--- | :--- | :--- |
| $T$ | Number of Terminal Leaves | Total leaf count of the tree. Penalizes tree complexity. |
| $w_j \in \mathbb{R}$ | Leaf Weight | The continuous output score assigned to leaf $j$. |
| $\gamma \ge 0$ | Leaf Complexity Cost | Minimum loss reduction required to split a node into additional leaves. |
| $\lambda \ge 0$ | $L_2$ Regularization Parameter | Ridge penalty shrinking leaf weights $w_j$ toward zero. |

This regularized objective formalizes Occam's Razor: it rewards trees that reduce empirical loss (via $g_i$ and $h_i$) while penalizing trees with too many leaves ($T$) or excessively large output magnitudes ($w_j^2$).
"""))

    # -------------------------------------------------------------------------
    # SECTION 4: OPTIMAL LEAF WEIGHTS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 4 — Derivation of Optimal Leaf Weights

### 4.1 Grouping Observations by Leaf Instance Sets

Let $q: \mathbb{R}^p \to \{1, 2, \dots, T\}$ represent the decision tree structure mapping a feature vector $x$ to a terminal leaf index $j$.
The tree prediction for an input $x_i$ is simply the scalar weight assigned to its corresponding leaf:

$$f_t(x_i) = w_{q(x_i)}$$

We can partition all $n$ training samples into $T$ disjoint subsets:

$$I_j = \{i \mid q(x_i) = j\}$$

Where $I_j$ represents the set of sample indices assigned to leaf $j$.

Now, we rewrite the regularized objective by regrouping the summation from sample-by-sample ($i=1 \dots n$) to leaf-by-leaf ($j=1 \dots T$):

$$\text{Obj}^{(t)} = \sum_{j=1}^{T} \left[ \left(\sum_{i \in I_j} g_i\right) w_j + \frac{1}{2} \left(\sum_{i \in I_j} h_i + \lambda\right) w_j^2 \right] + \gamma T$$

#### Defining Leaf Gradient and Hessian Sums:
$$G_j = \sum_{i \in I_j} g_i \quad (\text{Total gradient in leaf } j)$$

$$H_j = \sum_{i \in I_j} h_i \quad (\text{Total Hessian in leaf } j)$$

Substituting $G_j$ and $H_j$ yields a sum of $T$ independent 1D quadratic functions:

$$\text{Obj}^{(t)} = \sum_{j=1}^{T} \left[ G_j w_j + \frac{1}{2} (H_j + \lambda) w_j^2 \right] + \gamma T$$

---

### 4.2 Deriving the Optimal Weight $w_j^*$

Notice that each leaf weight $w_j$ appears only in its own quadratic term! Because the leaves are mutually disjoint, we can optimize each leaf weight $w_j$ independently.

For a fixed leaf $j$, differentiate with respect to $w_j$:

$$\frac{\partial \text{Obj}^{(t)}}{\partial w_j} = G_j + (H_j + \lambda) w_j$$

Setting this derivative to zero to find the stationary point:

$$G_j + (H_j + \lambda) w_j = 0 \implies (H_j + \lambda) w_j = -G_j$$

Solving for the **optimal leaf weight** $w_j^*$:

$$w_j^* = -\frac{G_j}{H_j + \lambda}$$

> [!IMPORTANT]
> **The Geometry of $w_j^*$**:
> 1. **Gradient in Numerator ($-G_j$)**: If the sum of gradients in leaf $j$ is negative ($G_j < 0$), the true targets exceed predictions, so $w_j^* > 0$ pushes the predictions higher.
> 2. **Hessian in Denominator ($H_j$)**: The sum of second derivatives acts as an adaptive curvature metric. If curvature is high ($H_j \gg 0$), $w_j^*$ is scaled down to prevent overshooting.
> 3. **L2 Regularizer ($\lambda$)**: Adding $\lambda > 0$ in the denominator guarantees the denominator is strictly positive ($H_j + \lambda > 0$), preventing division by zero and smoothly shrinking $w_j^*$ toward zero.

---

### 4.3 The Optimal Objective Value (Tree Structure Score)

Substituting the optimal weights $w_j^* = -\frac{G_j}{H_j + \lambda}$ back into the objective function:

$$\text{Obj}^* = \sum_{j=1}^{T} \left[ G_j \left(-\frac{G_j}{H_j + \lambda}\right) + \frac{1}{2} (H_j + \lambda) \left(-\frac{G_j}{H_j + \lambda}\right)^2 \right] + \gamma T$$

$$\text{Obj}^* = \sum_{j=1}^{T} \left[ -\frac{G_j^2}{H_j + \lambda} + \frac{1}{2} \frac{G_j^2}{H_j + \lambda} \right] + \gamma T$$

$$\text{Obj}^* = -\frac{1}{2} \sum_{j=1}^{T} \frac{G_j^2}{H_j + \lambda} + \gamma T$$

This scalar value $\text{Obj}^*$ measures the **quality of a tree structure** $q$. A smaller (more negative) value indicates a superior tree that achieves greater loss reduction while respecting complexity penalties.
"""))

    # Code Cell: Calculation of optimal leaf weights and lambda shrinkage
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def calculate_optimal_leaf_weight(G: float, H: float, reg_lambda: float = 1.0) -> float:
    '''
    Calculates the second-order optimal leaf weight with L2 regularization:
      w* = -G / (H + lambda)
    '''
    denom = H + reg_lambda
    if denom <= 0.0:
        raise ValueError(f"Hessian + lambda must be strictly positive, got {denom}")
    return -G / denom

# -----------------------------------------------------------------------------
# WORKED NUMERICAL WALKTHROUGH
# -----------------------------------------------------------------------------
# Suppose Leaf 1 contains 4 observations with gradients and Hessians:
# Gradients: [-0.6, -0.4, -0.8, -0.2]  -> G_1 = -2.0 (Model underpredicted)
# Hessians:  [ 0.2,  0.2,  0.25, 0.15] -> H_1 =  0.8 (Sum of Bernoulli variances)
G_val = -2.0
H_val = 0.8

# Calculate optimal weight across various L2 penalties (lambda = 0, 1, 5, 20)
lambdas = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
weights_by_lambda = []

for lam in lambdas:
    w_star = calculate_optimal_leaf_weight(G_val, H_val, reg_lambda=lam)
    # Tree quality score for a single leaf: -0.5 * G^2 / (H + lambda)
    leaf_score = -0.5 * (G_val ** 2) / (H_val + lam)
    weights_by_lambda.append({
        "L2 Penalty (lambda)": lam,
        "Total Gradient (G)": G_val,
        "Total Hessian (H)": H_val,
        "Optimal Weight (w*)": round(w_star, 4),
        "Leaf Quality Score": round(leaf_score, 4),
        "Shrinkage vs Unregularized": f"{(1.0 - w_star / ( -G_val / H_val )) * 100:.1f}%" if lam > 0 else "0.0%"
    })

df_weights = pd.DataFrame(weights_by_lambda)
print("=" * 85)
print("EFFECT OF L2 REGULARIZATION (LAMBDA) ON OPTIMAL LEAF WEIGHT")
print("=" * 85)
display(df_weights)

# Visualize shrinkage curve
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(df_weights["L2 Penalty (lambda)"], df_weights["Optimal Weight (w*)"], "o-", linewidth=2)
ax.axhline(0, color="red", linestyle="--", alpha=0.5)
ax.set_title("Shrinkage of Optimal Leaf Weight as L2 Regularization (lambda) Increases")
ax.set_xlabel("L2 Regularization Parameter (lambda)")
ax.set_ylabel("Optimal Leaf Weight (w*)")
ax.grid(True)
plt.tight_layout()
plt.show()
"""))

    # Practice task markdown
    cells.append(("markdown", r"""### 4.4 Numerical Practice Questions (With Solutions)

#### Practice Question 4.1
A node contains observations with total gradient $G = +4.5$ and total Hessian $H = 2.0$.
If $\lambda = 1.0$, calculate the optimal leaf weight $w^*$ by hand.
- **Solution**: $w^* = -\frac{G}{H + \lambda} = -\frac{4.5}{2.0 + 1.0} = -\frac{4.5}{3.0} = -1.50$. Because $G > 0$ (overpredicting), $w^*$ is negative to reduce predictions.

#### Practice Question 4.2
In binary classification with squared-error surrogate loss ($h_i = 1$), a leaf has $n = 50$ observations and total residual sum $\sum (y_i - \hat{y}_i) = +10.0$.
What is $G$, $H$, and $w^*$ with $\lambda = 0$?
- **Solution**: Residual sum is $+10.0 \implies G = -\sum r_i = -10.0$. For squared error, $h_i = 1 \implies H = 50 \times 1 = 50.0$. With $\lambda = 0$, $w^* = -\frac{-10.0}{50.0} = +0.20$. Notice this is exactly the mean residual of the leaf ($\bar{r} = 10 / 50 = 0.20$), recovering classical GBDT!

#### Practice Question 4.3
What happens to $w^*$ as $\lambda \to \infty$?
- **Solution**: As $\lambda \to \infty$, the denominator $H + \lambda \to \infty$, causing $w^* \to 0$. Infinite L2 regularization completely forces all leaf predictions to zero, preserving the baseline model $F_0$.
"""))

    return cells
