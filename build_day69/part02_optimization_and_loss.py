"""
part02_optimization_and_loss.py
Section 2: First-Order and Second-Order Optimization (Gradients, Hessians, and Numerically Stable Link Functions)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 2: FIRST-ORDER AND SECOND-ORDER OPTIMIZATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 2 — First-Order and Second-Order Optimization

### 2.1 First-Order Optimization: Gradients and Directions of Descent

In numerical optimization, first-order methods rely exclusively on the **first derivative (gradient)** to identify the direction of steepest descent.

For a differentiable loss function $l(y_i, \hat{y}_i)$ measuring the penalty between the true target $y_i$ and the model's raw prediction $\hat{y}_i$, the **first-order gradient** is defined as:

$$g_i = \frac{\partial l(y_i, \hat{y}_i)}{\partial \hat{y}_i}$$

#### Intuitive Meaning of the Gradient:
- **Sign**: The sign of $g_i$ tells the algorithm whether increasing the prediction $\hat{y}_i$ will increase or decrease the loss.
  - If $g_i > 0$, the loss is locally increasing with respect to $\hat{y}_i$. To reduce loss, the prediction must be **decreased** (step in direction $-g_i$).
  - If $g_i < 0$, the loss is locally decreasing with respect to $\hat{y}_i$. To reduce loss, the prediction must be **increased** (step in direction $-g_i$).
- **Magnitude**: $|g_i|$ indicates the steepness of the loss slope at the current prediction. A larger magnitude implies a larger error and warrants a stronger corrective step.

#### The Squared-Error Loss Example:
Consider standard half-squared error:

$$l(y_i, \hat{y}_i) = \frac{1}{2}(y_i - \hat{y}_i)^2$$

Differentiating with respect to the prediction $\hat{y}_i$ using the chain rule:

$$g_i = \frac{\partial}{\partial \hat{y}_i} \left[ \frac{1}{2}(y_i - \hat{y}_i)^2 \right] = -(y_i - \hat{y}_i) = \hat{y}_i - y_i$$

Notice the exact relationships:
- The **ordinary residual** is: $r_i = y_i - \hat{y}_i$.
- The **gradient** is: $g_i = \hat{y}_i - y_i = -r_i$.
- The **negative gradient** is: $-g_i = y_i - \hat{y}_i = r_i$.

> [!NOTE]
> In classical Gradient Boosting, we fit trees to the **negative gradient** $-g_i$. In modern second-order boosting (such as XGBoost), we work directly with the **gradient** $g_i$ and the **Hessian** $h_i$.

---

### 2.2 Second-Order Optimization: Hessians and Loss Curvature

While the gradient indicates the *direction* and *slope* of descent, it provides zero information about how quickly that slope is changing. This is the domain of **second-order optimization (Newton's method)**.

The **second-order gradient (Hessian)** is the derivative of the gradient with respect to the prediction:

$$h_i = \frac{\partial^2 l(y_i, \hat{y}_i)}{\partial \hat{y}_i^2} = \frac{\partial g_i}{\partial \hat{y}_i}$$

#### What Does the Hessian Describe?
1. **Local Curvature**: The Hessian measures the geometric curvature (the second derivative) of the loss surface around the current prediction point.
2. **Confidence and Step-Size Scaling**:
   - If $h_i$ is very large (high curvature, narrow steep parabolic valley), a tiny step in prediction changes the gradient dramatically. The algorithm must take a **cautious, small step** to avoid overshooting.
   - If $h_i$ is small (low curvature, broad flat valley), the prediction can be adjusted substantially without the gradient reversing. The algorithm can take a **larger step**.
3. **Adaptive Metric**: In multivariate optimization, Newton's update step is $-\mathbf{H}^{-1}\mathbf{g}$. In scalar tree-boosting, the optimal leaf step size is scaled inversely by the sum of Hessians: $w^* \propto -\frac{G}{H}$.

#### Hessian for Squared-Error Loss:
Differentiating the squared-error gradient $g_i = \hat{y}_i - y_i$ with respect to $\hat{y}_i$:

$$h_i = \frac{\partial}{\partial \hat{y}_i} (\hat{y}_i - y_i) = 1$$

For squared-error loss, the curvature is constant ($h_i = 1$) everywhere across the entire prediction space. Every sample provides identical second-order information.

---

### 2.3 Binary Logistic Loss: Gradients and Hessians in Log-Odds Space

In binary classification with labels $y_i \in \{0, 1\}$, the model outputs an unconstrained raw score $\hat{y}_i \in (-\infty, +\infty)$ representing the log-odds:

$$\hat{y}_i = \ln\left(\frac{p_i}{1 - p_i}\right)$$

Probabilities are mapped onto $(0, 1)$ via the **standard logistic (sigmoid) link function**:

$$p_i = \sigma(\hat{y}_i) = \frac{1}{1 + e^{-\hat{y}_i}}$$

#### Derivative of the Sigmoid Function:
$$\frac{\partial p_i}{\partial \hat{y}_i} = \frac{\partial}{\partial \hat{y}_i}(1 + e^{-\hat{y}_i})^{-1} = -(1 + e^{-\hat{y}_i})^{-2} (-e^{-\hat{y}_i}) = \frac{1}{1 + e^{-\hat{y}_i}} \cdot \frac{e^{-\hat{y}_i}}{1 + e^{-\hat{y}_i}} = p_i (1 - p_i)$$

#### Derivation of the Logistic Loss Gradient:
The negative log-likelihood (binary cross-entropy) loss is:

$$l(y_i, \hat{y}_i) = - \left[ y_i \ln(p_i) + (1 - y_i) \ln(1 - p_i) \right]$$

Differentiating with respect to raw score $\hat{y}_i$ using the chain rule:

$$g_i = \frac{\partial l}{\partial \hat{y}_i} = \frac{\partial l}{\partial p_i} \cdot \frac{\partial p_i}{\partial \hat{y}_i} = \left[ -\frac{y_i}{p_i} + \frac{1 - y_i}{1 - p_i} \right] \cdot [p_i (1 - p_i)] = -y_i(1 - p_i) + (1 - y_i)p_i = p_i - y_i$$

#### Derivation of the Logistic Loss Hessian:
Now, differentiate the gradient $g_i = p_i - y_i$ with respect to $\hat{y}_i$:

$$h_i = \frac{\partial g_i}{\partial \hat{y}_i} = \frac{\partial}{\partial \hat{y}_i} (p_i - y_i) = \frac{\partial p_i}{\partial \hat{y}_i} = p_i (1 - p_i)$$

#### Key Takeaways for Binary Logistic Loss:
1. **The Gradient ($g_i = p_i - y_i$)**: The error between the predicted probability $p_i \in (0, 1)$ and the true discrete label $y_i \in \{0, 1\}$.
   - If $y_i = 1$ and $p_i = 0.9$, $g_i = -0.1$ (minor negative gradient; increase score slightly).
   - If $y_i = 1$ and $p_i = 0.1$, $g_i = -0.9$ (severe negative gradient; increase score aggressively).
2. **The Hessian ($h_i = p_i(1 - p_i)$)**: Exactly the **variance of a Bernoulli random variable** with parameter $p_i$.
   - The Hessian is maximized at $p_i = 0.5$ ($h_i = 0.5 \times 0.5 = 0.25$), where uncertainty is highest.
   - As predictions become confident ($p_i \to 0$ or $p_i \to 1$), $h_i \to 0$. The curvature vanishes because the model is already certain about the outcome.
"""))

    # Code Cell: Numerical implementations of gradients, Hessians, and numerically stable sigmoid
    cells.append(("code", r"""import numpy as np
import pandas as pd

# =============================================================================
# NUMERICALLY STABLE SIGMOID IMPLEMENTATION
# =============================================================================
def sigmoid_stable(z: np.ndarray) -> np.ndarray:
    '''
    Computes the logistic sigmoid function using a branch-stable implementation
    to completely prevent floating-point overflow for large positive or negative inputs.
    
    Formula:
      For z >= 0: 1 / (1 + exp(-z))
      For z < 0:  exp(z) / (1 + exp(z))
    '''
    z = np.asarray(z, dtype=np.float64)
    # Branching avoids calculating exp(-z) when z is a large negative number (which overflows to inf)
    positive_mask = z >= 0
    negative_mask = ~positive_mask
    
    result = np.empty_like(z)
    result[positive_mask] = 1.0 / (1.0 + np.exp(-z[positive_mask]))
    exp_neg = np.exp(z[negative_mask])
    result[negative_mask] = exp_neg / (1.0 + exp_neg)
    return result

# =============================================================================
# GRADIENT AND HESSIAN FUNCTIONS
# =============================================================================
def squared_error_gradient(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    '''First-order gradient for squared error: g = y_pred - y_true.'''
    return y_pred - y_true

def squared_error_hessian(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    '''Second-order Hessian for squared error: h = 1.0 everywhere.'''
    return np.ones_like(y_pred, dtype=np.float64)

def logistic_gradient(y_true: np.ndarray, raw_scores: np.ndarray) -> np.ndarray:
    '''First-order gradient for binary logistic loss: g = p - y.'''
    p = sigmoid_stable(raw_scores)
    return p - y_true

def logistic_hessian(y_true: np.ndarray, raw_scores: np.ndarray) -> np.ndarray:
    '''Second-order Hessian for binary logistic loss: h = p * (1 - p).'''
    p = sigmoid_stable(raw_scores)
    return p * (1.0 - p)

# =============================================================================
# NUMERICAL VERIFICATION & TESTS
# =============================================================================
# 1. Test numerical stability on extreme values [-1000, 0, 1000]
extreme_z = np.array([-1000.0, -10.0, 0.0, 10.0, 1000.0])
probs = sigmoid_stable(extreme_z)
assert np.all(np.isfinite(probs)), "Sigmoid returned non-finite numbers!"
assert np.isclose(probs[0], 0.0), "Sigmoid(-1000) must be 0.0"
assert np.isclose(probs[2], 0.5), "Sigmoid(0) must be 0.5"
assert np.isclose(probs[4], 1.0), "Sigmoid(1000) must be 1.0"

# 2. Test Logistic Gradients and Hessians on sample data
y_sample = np.array([1, 0, 1, 0, 1])
raw_scores_sample = np.array([2.5, 1.8, -0.5, -2.0, 0.0])

g_log = logistic_gradient(y_sample, raw_scores_sample)
h_log = logistic_hessian(y_sample, raw_scores_sample)

# Assert mathematical bounds for logistic loss
assert np.all((g_log >= -1.0) & (g_log <= 1.0)), "Logistic gradient must lie in [-1, 1]"
assert np.all((h_log > 0.0) & (h_log <= 0.25)), "Logistic Hessian must lie in (0, 0.25]"
assert np.isclose(h_log[4], 0.25), "Hessian at raw score 0.0 must equal 0.25"

# Build illustrative display table
df_opt = pd.DataFrame({
    "Target (y)": y_sample,
    "Raw Score (y_hat)": raw_scores_sample,
    "Probability p = sigma(y_hat)": np.round(sigmoid_stable(raw_scores_sample), 4),
    "Gradient g = p - y": np.round(g_log, 4),
    "Hessian h = p(1 - p)": np.round(h_log, 4),
    "Negative Gradient (-g)": np.round(-g_log, 4),
    "Newton Ratio (-g / h)": np.round(-g_log / h_log, 4)
})

print("=" * 85)
print("FIRST-ORDER AND SECOND-ORDER QUANTITIES FOR BINARY LOGISTIC LOSS")
print("=" * 85)
display(df_opt)
print("Numerical assertions PASSED: Gradients, Hessians, and sigmoid stability validated.")
"""))

    # Interpretation Markdown
    cells.append(("markdown", r"""### 2.4 Interpretation & Key Pedagogic Insights

Look closely at the final column: **The Newton Ratio** $\left(-\frac{g_i}{h_i}\right)$.
- When raw score $\hat{y}_i = 0.0$ and $y_i = 1$: $p_i = 0.50$, $g_i = -0.50$, $h_i = 0.25$.
  The Newton ratio is $-\frac{-0.50}{0.25} = +2.00$. The second-order step recommends adding $+2.00$ to the raw score to push $p_i$ closer to 1.
- When raw score $\hat{y}_i = 1.8$ and $y_i = 0$ (a confident false positive): $p_i = 0.8581$, $g_i = +0.8581$, $h_i = 0.1217$.
  The Newton ratio is $-\frac{0.8581}{0.1217} = -7.05$. The second-order step recommends a massive negative correction of $-7.05$ because the model was confidently wrong.

> [!TIP]
> **Why Second-Order Information is Revolutionary in Tree Boosting**:
> In first-order boosting, the algorithm only knows that $y_i = 0$ was misclassified with error $g_i = 0.8581$. In second-order boosting, the algorithm simultaneously knows that $h_i = 0.1217$ is small, telling it that the loss is locally flat and requires a substantially larger log-odds displacement to reach the decision boundary.
"""))

    return cells
