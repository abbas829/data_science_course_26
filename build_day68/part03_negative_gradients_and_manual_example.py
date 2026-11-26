"""
part03_negative_gradients_and_manual_example.py
Section 5 for Week 10 Day 68:
- General Pseudo-Residual Definition
- The Complete 7-Step Gradient Boosting Algorithm
- Terminal Leaf-Value Optimization (Gamma_jm)
- Step-by-Step Manual Trace with Executable Calculations
- Training Error Reduction vs. Test Generalization
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 5: NEGATIVE GRADIENTS AND PSEUDO-RESIDUALS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 5 — Negative Gradients, Pseudo-Residuals, and Algorithmic Mechanics

### 5.1 Intuitive Concept: Gradient Descent in Function Space

In standard numerical optimization, if we want to minimize an objective function $f(\theta)$, we take a step proportional to the negative gradient:

$$\theta^{(t+1)} = \theta^{(t)} - \alpha \nabla f(\theta^{(t)})$$

In 1999–2001, Jerome Friedman formulated **Gradient Boosting** by asking: *What if our parameter is not a vector of numbers $\theta$, but a function $F$?*

When training an ensemble on a dataset of $n$ points, the model's predictions form an $n$-dimensional vector in "prediction space":

$$\mathbf{F} = \begin{bmatrix} F(x_1) \\ F(x_2) \\ \vdots \\ F(x_n) \end{bmatrix} \in \mathbb{R}^n$$

The total empirical loss across the training set is $\mathcal{L}(\mathbf{F}) = \sum_{i=1}^n L(y_i, F(x_i))$.
To minimize this loss, the unconstrained direction of steepest descent is given by the negative gradient vector:

$$-\nabla_{\mathbf{F}} \mathcal{L}(\mathbf{F}) = \begin{bmatrix} 
-\left[\frac{\partial L(y_1, F(x_1))}{\partial F(x_1)}\right] \\
\vdots \\
-\left[\frac{\partial L(y_n, F(x_n))}{\partial F(x_n)}\right]
\end{bmatrix} = \begin{bmatrix} r_{1m} \\ \vdots \\ r_{nm} \end{bmatrix} = \mathbf{r}_m$$

If we could alter $\mathbf{F}$ arbitrarily at each training point without constraints, we would simply set $F(x_i) \leftarrow F(x_i) + \eta r_{im}$. However, this would only minimize error on the training points and provide **zero ability to generalize to new, unseen test points $x^*$**.

**Friedman's Breakthrough**: Fit a parameterized base learner $h_m(x)$ (such as a decision tree) to approximate these negative gradient vectors across the entire feature space $\mathcal{X}$. By fitting a decision tree to the pseudo-residuals, the tree learns a continuous mapping $h_m: \mathbb{R}^p \to \mathbb{R}$ that projects the gradient descent step onto unseen regions of the input space.

---

### 5.2 Mathematical Formulation: Pseudo-Residuals

The **pseudo-residual** for observation $i$ at boosting stage $m$ is defined as:

$$r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F(x) = F_{m-1}(x)}$$

The prefix "pseudo" is used because unless the loss function is squared error ($L_2$), $r_{im}$ is not an ordinary arithmetic difference $(y_i - F(x_i))$, but rather the local sensitivity of the loss function with respect to the model's prediction.

---

### 5.3 The Complete 7-Step Gradient Boosting Algorithm

Here is the exact mathematical algorithm formulated by Jerome Friedman for general differentiable loss functions:

```
┌────────────────────────────────────────────────────────────────────────┐
│             Jerome Friedman's Gradient Boosting Algorithm              │
└────────────────────────────────────────────────────────────────────────┘

Input: Training dataset {(x_i, y_i)}_{i=1}^n, differentiable loss L(y, F),
       number of boosting iterations M, learning rate η in (0, 1].

1. Initialize model with constant prediction:
      F_0(x) = argmin_γ Σ_{i=1}^n L(y_i, γ)

2. For m = 1 to M:
      a. Compute pseudo-residuals for each observation i = 1, ..., n:
            r_{im} = - [ ∂L(y_i, F(x_i)) / ∂F(x_i) ] evaluated at F = F_{m-1}

      b. Fit a regression tree to targets {r_{im}}_{i=1}^n, creating J_m terminal
         regions (leaves): R_{1m}, R_{2m}, ..., R_{J_m, m}.

      c. For each leaf region j = 1, ..., J_m, compute optimal leaf update:
            γ_{jm} = argmin_γ Σ_{x_i ∈ R_{jm}} L(y_i, F_{m-1}(x_i) + γ)

      d. Update the ensemble with learning rate shrinkage η:
            F_m(x) = F_{m-1}(x) + η Σ_{j=1}^{J_m} γ_{jm} · I(x ∈ R_{jm})

3. Output the final ensemble model:
      F_M(x) = F_0(x) + Σ_{m=1}^M η · h_m(x)
```

#### Why Leaf-Value Optimization ($\gamma_{jm}$) is Critical
In Step 2b, the tree's split points are determined using squared error on the pseudo-residuals $r_{im}$ (because standard CART split finders optimize variance reduction). 

However, the final predictions assigned to each leaf must minimize the **original loss function** $L$, not the surrogate squared error of the gradients! Step 2c performs a one-dimensional line search within each leaf $R_{jm}$ to determine the optimal step size $\gamma_{jm}$:
- Under **Squared Error**: $\gamma_{jm} = \frac{1}{|R_{jm}|}\sum_{x_i \in R_{jm}} r_{im}$ (the mean residual in the leaf, which CART already computes).
- Under **Absolute Error**: $\gamma_{jm} = \text{Median}_{x_i \in R_{jm}} (y_i - F_{m-1}(x_i))$.
- Under **Binary Log Loss**: $\gamma_{jm} \approx \frac{\sum_{x_i \in R_{jm}} (y_i - p_i)}{\sum_{x_i \in R_{jm}} p_i(1 - p_i)}$ (a single Newton-Raphson second-order update step).
"""))

    # Code Cell: Manual numerical trace of 1 boosting step
    cells.append(("code", r"""import numpy as np
import pandas as pd

# Define a small, reproducible 6-observation dataset
# Feature x (e.g., years of experience), Target y (e.g., salary in $10k)
x_manual = np.array([1.0, 2.0, 3.0, 6.0, 7.0, 8.0])
y_manual = np.array([3.0, 5.0, 4.0, 9.0, 11.0, 10.0])

# =========================================================================
# STAGE 0: BASELINE INITIALIZATION
# =========================================================================
# For squared-error loss, optimal constant F_0 is the sample mean
F_0 = np.mean(y_manual)
F_0_arr = np.full_like(y_manual, F_0)

# Calculate Stage 0 Residuals: r_1 = y - F_0
r_stage1 = y_manual - F_0_arr
initial_mse = np.mean(r_stage1 ** 2)

# =========================================================================
# STAGE 1: FIT A WEAK LEARNER (DECISION STUMP) TO RESIDUALS
# =========================================================================
# Suppose our decision stump splits at x <= 4.5
# Left Leaf (Region 1): x in {1.0, 2.0, 3.0}
# Right Leaf (Region 2): x in {6.0, 7.0, 8.0}
left_mask = x_manual <= 4.5
right_mask = ~left_mask

gamma_1 = np.mean(r_stage1[left_mask])
gamma_2 = np.mean(r_stage1[right_mask])

# Weak learner prediction h_1(x)
h_1 = np.where(left_mask, gamma_1, gamma_2)

# =========================================================================
# STAGE 1 UPDATE WITH LEARNING RATE (SHRINKAGE)
# =========================================================================
eta = 0.5  # Learning rate

# Updated prediction F_1 = F_0 + eta * h_1(x)
F_1 = F_0_arr + eta * h_1

# New residuals after update: r_2 = y - F_1
r_stage2 = y_manual - F_1
updated_mse = np.mean(r_stage2 ** 2)

# Build manual trace summary table
df_manual_trace = pd.DataFrame({
    "Feature x": x_manual,
    "Target y": y_manual,
    "F_0 (Mean)": np.round(F_0_arr, 3),
    "Residual r_1 (y - F_0)": np.round(r_stage1, 3),
    "Stump Split": np.where(left_mask, "x <= 4.5", "x > 4.5"),
    "Tree h_1(x)": np.round(h_1, 3),
    "Shrunk Update (η·h_1)": np.round(eta * h_1, 3),
    "Updated F_1": np.round(F_1, 3),
    "Residual r_2 (y - F_1)": np.round(r_stage2, 3),
    "Initial SqErr": np.round((y_manual - F_0_arr)**2, 3),
    "Updated SqErr": np.round((y_manual - F_1)**2, 3)
})

print("=" * 80)
print(f"STEP-BY-STEP MANUAL GRADIENT BOOSTING TRACE (η = {eta})")
print("=" * 80)
display(df_manual_trace)

print("\nPerformance Comparison:")
print(f"  Stage 0 Initial MSE: {initial_mse:.4f}")
print(f"  Stage 1 Updated MSE: {updated_mse:.4f}")
print(f"  MSE Improvement:     {((initial_mse - updated_mse) / initial_mse) * 100:.2f}%")
print(f"  Leaf 1 (x <= 4.5) gamma: {gamma_1:.3f}")
print(f"  Leaf 2 (x >  4.5) gamma: {gamma_2:.3f}")
"""))

    # Practice task & test generalization discussion
    cells.append(("markdown", r"""### 5.4 Training Error Reduction vs. Test Generalization

**Critical Pedagogic Insight**:
In the code execution above, observe what happened:
1. At Stage 0, every sample received the global mean prediction $F_0 = 7.000$. The Mean Squared Error was $10.000$.
2. The decision stump partitioned the data at $x = 4.5$. Samples with $x \le 4.5$ had an average residual of $-3.000$, while samples with $x > 4.5$ had an average residual of $+3.000$.
3. With learning rate $\eta = 0.5$, the model added $-1.500$ to the left group and $+1.500$ to the right group.
4. The updated prediction $F_1$ shifted to $5.500$ for the left cluster and $8.500$ for the right cluster, cutting the training MSE in half (from $10.00$ down to $5.50$, a $45\%$ reduction).

> [!WARNING]
> **Why Training Loss Reduction Does Not Guarantee Generalization**:
> Every boosting iteration is guaranteed to decrease training empirical risk (or at least leave it unchanged) if the base learner has non-zero correlation with the negative gradient. 
> 
> However, training residuals contain both **true functional signal** and **random irreducible noise** ($\epsilon \sim \mathcal{N}(0, \sigma^2)$). As $m$ grows large, the ensemble begins fitting trees to the idiosyncratic noise of individual training points. This drives training error toward zero while validation error begins climbing sharply—the classic hallmark of **overfitting**.

#### Practice Task 5.1
1. What would the updated predictions $F_1$ be if we used a learning rate of $\eta = 1.0$ instead of $0.5$?
2. What would the MSE become if $\eta = 1.0$?
3. Why do production models prefer smaller learning rates (e.g., $\eta = 0.05$) combined with more trees ($M = 500$) rather than $\eta = 1.0$ with few trees?
"""))

    return cells
