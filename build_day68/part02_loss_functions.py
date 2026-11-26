"""
part02_loss_functions.py
Section 4 for Week 10 Day 68:
- Empirical Risk Minimization
- 4.1 Squared-Error Loss (L2) & Residual Identity
- 4.2 Absolute-Error Loss (L1 / Laplace) & Median Baseline
- 4.3 Huber Loss (Piecewise Robust Objective)
- 4.4 Quantile Loss (Pinball Loss & Asymmetric Penalties)
- 4.5 Classification Losses (Log Loss, Log-Odds, Sigmoid Link)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 4: LOSS FUNCTIONS AND OPTIMIZATION FOUNDATIONS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 4 — Loss Functions and Optimization Foundations

### 4.1 Empirical Risk Minimization in Function Space

In standard parametric machine learning (such as linear regression or logistic regression), we minimize empirical risk over a fixed vector of model weights $\mathbf{w} \in \mathbb{R}^p$:

$$\min_{\mathbf{w}} \sum_{i=1}^{n} L(y_i, f(x_i; \mathbf{w}))$$

In **Gradient Boosting**, we abandon fixed parametric weight vectors. Instead, we formulate the learning objective as **Empirical Risk Minimization in Function Space**:

$$\mathcal{L}(F) = \sum_{i=1}^{n} L(y_i, F(x_i))$$

#### Core Symbol Definitions
- $n$: The total number of training observations.
- $i \in \{1, \dots, n\}$: The index of a specific observation.
- $y_i$: The ground-truth response or label for observation $i$.
- $x_i \in \mathbb{R}^p$: The $p$-dimensional feature vector for observation $i$.
- $F(x_i)$: The current ensemble prediction (or raw score) evaluated at $x_i$.
- $L(y, F)$: A user-selected loss function quantifying the penalty incurred when the true target is $y$ and the prediction is $F$.
- $\mathcal{L}(F)$: The total empirical risk accumulated across the entire training dataset.

The choice of loss function $L(y, F)$ determines the entire character of the learned model:
- Choosing **Squared-Error Loss** penalizes large errors quadratically, training the ensemble to estimate the **conditional mean** $\mathbb{E}[Y \mid X=x]$.
- Choosing **Absolute-Error Loss** penalizes errors linearly, training the ensemble to estimate the **conditional median** $\text{Median}(Y \mid X=x)$, which is robust to outliers.
- Choosing **Huber Loss** blends quadratic precision for small residuals with linear robustness for extreme outliers.
- Choosing **Quantile Loss** creates an asymmetric loss function, enabling the ensemble to estimate arbitrary **conditional percentiles** $Q_q(Y \mid X=x)$ (e.g., the 90th percentile for safety stock forecasting).
- Choosing **Binary Cross-Entropy (Log Loss)** trains the ensemble in log-odds space to estimate **calibrated class probabilities** $P(Y=1 \mid X=x)$.

---

### 4.2 Squared-Error Loss ($L_2$ Loss)

#### Mathematical Formulation
The squared-error loss for a single observation is defined as:

$$L(y, F(x)) = \frac{1}{2}(y - F(x))^2$$

*(The factor of $\frac{1}{2}$ is an algebraic convention that cancels out when taking the derivative).*

#### Gradient and Negative Gradient Derivation
We differentiate $L(y, F(x))$ with respect to the prediction $F(x)$ using the chain rule:

$$\frac{\partial L}{\partial F(x)} = \frac{\partial}{\partial F(x)}\left[\frac{1}{2}(y - F(x))^2\right] = -(y - F(x)) = F(x) - y$$

To move in the direction of steepest descent, we take the **negative gradient**:

$$r_i = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right] = -\left(F(x_i) - y_i\right) = y_i - F(x_i)$$

> [!IMPORTANT]
> **The Residual-Gradient Identity**:
> Under squared-error loss, and **only** under squared-error loss, the negative gradient $r_i$ is algebraically identical to the ordinary arithmetic residual $y_i - F(x_i)$. This special coincidence often confuses beginners into thinking that Gradient Boosting always fits ordinary residuals. For all other loss functions, the negative gradient is a *pseudo-residual* that differs significantly from $y_i - F(x_i)$.

#### Initial Prediction $F_0(x)$
To minimize total squared error at Stage 0 with a constant $F_0$:

$$F_0 = \arg\min_{\gamma} \sum_{i=1}^n \frac{1}{2}(y_i - \gamma)^2 \implies \sum_{i=1}^n (\gamma - y_i) = 0 \implies F_0 = \frac{1}{n}\sum_{i=1}^n y_i = \bar{y}$$

The optimal constant starting prediction under squared error is the empirical mean of the target.
"""))

    # Code Cell: Manual calculation of squared-error gradients
    cells.append(("code", r"""import numpy as np
import pandas as pd

# Small synthetic dataset for manual gradient verification
y_sample = np.array([12.0, 15.0, 19.0, 24.0, 50.0])  # Note outlier at 50.0

# 1. Optimal initial prediction F_0 is the sample mean
F_0 = np.mean(y_sample)

# 2. Gradient of loss: dL/dF = F - y
loss_gradients = F_0 - y_sample

# 3. Negative gradient: r = -(dL/dF) = y - F
negative_gradients = -loss_gradients
ordinary_residuals = y_sample - F_0

# 4. Total initial empirical loss: 0.5 * sum((y - F_0)^2)
initial_loss = 0.5 * np.sum((y_sample - F_0) ** 2)

df_squared_loss = pd.DataFrame({
    "Target y_i": y_sample,
    "Initial F_0": F_0,
    "Loss dL/dF": loss_gradients,
    "Negative Gradient (r_i)": negative_gradients,
    "Ordinary Residual": ordinary_residuals,
    "Squared Error": 0.5 * (y_sample - F_0) ** 2
})

print(f"Squared-Error Loss Baseline (F_0 = {F_0:.2f}):")
print(f"Total Empirical Risk: {initial_loss:.2f}")
display(df_squared_loss)

# Assert that negative gradient matches ordinary residuals identically
np.testing.assert_allclose(negative_gradients, ordinary_residuals, err_msg="Negative gradients must match residuals!")
print("Verification: Negative gradient perfectly matches ordinary residual under L2 loss.")
"""))

    # Section 4.3: Absolute-Error Loss
    cells.append(("markdown", r"""---

### 4.3 Absolute-Error Loss ($L_1$ Loss / Least Absolute Deviations)

#### Mathematical Formulation
The absolute-error loss is defined as:

$$L(y, F(x)) = |y - F(x)|$$

#### Subgradient and Negative Gradient
The absolute value function $|u|$ is continuous everywhere, but non-differentiable at $u = 0$. In optimization, we utilize its **subgradient**:

$$\frac{\partial L}{\partial F(x)} = \begin{cases} 
+1 & \text{if } F(x) > y \\
\text{undefined / } [-1, 1] & \text{if } F(x) = y \\
-1 & \text{if } F(x) < y
\end{cases} = -\text{sign}(y - F(x))$$

Taking the negative gradient yields:

$$r_i = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right] = \text{sign}(y_i - F(x_i)) = \begin{cases}
+1 & \text{if } y_i > F(x_i) \\
0 & \text{if } y_i = F(x_i) \\
-1 & \text{if } y_i < F(x_i)
\end{cases}$$

#### Architectural Consequences
Notice the profound difference between $L_1$ and $L_2$ negative gradients:
1. In $L_2$, if an observation has an error of $+100$, its negative gradient is $+100$. The tree must bend aggressively to accommodate this single outlier, distorting predictions for normal samples.
2. In $L_1$, an observation with an error of $+100$ has a negative gradient of **exactly $+1$**, identically weighted to an observation with an error of $+0.1$. The model cares only about the *direction* of the error, making it exceptionally robust against extreme outliers.

#### Initial Prediction $F_0(x)$
To minimize total absolute error with a constant prediction:

$$F_0 = \arg\min_{\gamma} \sum_{i=1}^n |y_i - \gamma| \implies F_0 = \text{Median}(y)$$

The optimal constant starting prediction under absolute error is the empirical **median** of the target.
"""))

    # Section 4.4: Huber Loss
    cells.append(("markdown", r"""---

### 4.4 Huber Loss: The Best of Both Worlds

While absolute error is robust to outliers, its gradient discontinuous at zero can cause optimization oscillations near the optimum. **Huber Loss** provides a smooth, hybrid loss function parameterized by a threshold parameter $\delta > 0$:

$$L_\delta(y, F(x)) = \begin{cases}
\frac{1}{2}(y - F(x))^2 & \text{if } |y - F(x)| \le \delta \\
\delta \left(|y - F(x)| - \frac{1}{2}\delta\right) & \text{if } |y - F(x)| > \delta
\end{cases}$$

#### Huber Negative Gradient (Pseudo-Residual)
Differentiating with respect to $F(x)$ and negating:

$$r_i = -\frac{\partial L_\delta}{\partial F(x_i)} = \begin{cases}
y_i - F(x_i) & \text{if } |y_i - F(x_i)| \le \delta \\
\delta \cdot \text{sign}(y_i - F(x_i)) & \text{if } |y_i - F(x_i)| > \delta
\end{cases}$$

#### Intuition & Selection of $\delta$
- For small errors ($|r| \le \delta$), Huber loss behaves like squared-error ($L_2$), smoothly guiding the gradient to zero without oscillation.
- For large errors ($|r| > \delta$), Huber loss transitions to linear ($L_1$), clipping the gradient at $\pm \delta$ so extreme outliers cannot hijack the ensemble.
- In scikit-learn's `GradientBoostingRegressor(loss='huber', alpha=0.9)`, $\delta$ is dynamically adapted at each iteration to match the $\alpha$-percentile (e.g., 90th percentile) of the absolute residuals.
"""))

    # Section 4.5: Quantile Loss
    cells.append(("markdown", r"""---

### 4.5 Quantile Loss (Pinball Loss) for Asymmetric Objectives

In many real-world machine learning applications, underpredicting is far more costly than overpredicting, or vice versa. For example:
- **Supply Chain Safety Stock**: Stocking out of inventory costs $\$100$ in lost sales, while overstocking costs $\$5$ in holding costs.
- **Electricity Grid Dispatch**: Underestimating peak load causes blackouts, while overestimating causes minor idle reserve spinning.

**Quantile Loss** (also known as **Pinball Loss**) allows training a model to predict a specific conditional quantile $q \in (0, 1)$ of the response distribution:

$$L_q(y, F(x)) = \begin{cases}
q (y - F(x)) & \text{if } y \ge F(x) \quad (\text{underprediction penalty}) \\
(1 - q) (F(x) - y) & \text{if } y < F(x) \quad (\text{overprediction penalty})
\end{cases}$$

#### Quantile Negative Gradient
$$r_i = -\frac{\partial L_q}{\partial F(x_i)} = \begin{cases}
q & \text{if } y_i \ge F(x_i) \\
-(1 - q) = q - 1 & \text{if } y_i < F(x_i)
\end{cases}$$

- When $q = 0.5$, $L_{0.5}(y, F) = \frac{1}{2}|y - F|$, which is equivalent to median regression ($L_1$).
- When $q = 0.9$, an underprediction ($y \ge F$) receives a penalty weight of $0.9$, while an overprediction ($y < F$) receives a penalty weight of only $0.1$. The model learns to predict a high upper bound such that $90\%$ of observed values fall below it.
- **Important Limitation**: Training separate models for $q=0.1$ and $q=0.9$ can occasionally produce **quantile crossing** (where $\hat{y}_{q=0.1} > \hat{y}_{q=0.9}$) on unseen test points because the trees are fitted independently without joint monotonicity constraints.
"""))

    # Code Cell: Visual comparison of loss functions
    cells.append(("code", r"""import numpy as np
import matplotlib.pyplot as plt

# Generate residual error range from -4 to +4
residual_range = np.linspace(-4.0, 4.0, 500)

# 1. Squared-Error Loss: 0.5 * r^2
loss_squared = 0.5 * (residual_range ** 2)

# 2. Absolute-Error Loss: |r|
loss_absolute = np.abs(residual_range)

# 3. Huber Loss with delta = 1.0 and delta = 1.5
def compute_huber(r, delta=1.0):
    is_small = np.abs(r) <= delta
    return np.where(is_small, 0.5 * (r ** 2), delta * (np.abs(r) - 0.5 * delta))

loss_huber_10 = compute_huber(residual_range, delta=1.0)
loss_huber_20 = compute_huber(residual_range, delta=2.0)

# 4. Quantile Loss for q = 0.9 and q = 0.2
def compute_quantile(r, q=0.5):
    # r = y - F. If r >= 0, underprediction; if r < 0, overprediction
    return np.where(r >= 0, q * r, (1 - q) * (-r))

loss_q90 = compute_quantile(residual_range, q=0.9)
loss_q20 = compute_quantile(residual_range, q=0.2)

# Plot Loss Geometries
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Subplot 1: Symmetric Regression Losses
axes[0].plot(residual_range, loss_squared, label="Squared Error ($L_2$)")
axes[0].plot(residual_range, loss_absolute, label="Absolute Error ($L_1$)")
axes[0].plot(residual_range, loss_huber_10, "--", label="Huber ($\\delta=1.0$)")
axes[0].plot(residual_range, loss_huber_20, ":", label="Huber ($\\delta=2.0$)")
axes[0].set_title("Symmetric Losses: Squared vs. Absolute vs. Huber")
axes[0].set_xlabel("Residual Error $r = y - F(x)$")
axes[0].set_ylabel("Loss Penalty $L(y, F)$")
axes[0].set_ylim(0, 8)
axes[0].grid(True)
axes[0].legend()

# Subplot 2: Asymmetric Quantile (Pinball) Losses
axes[1].plot(residual_range, compute_quantile(residual_range, q=0.5), label="Quantile $q=0.5$ (Median)")
axes[1].plot(residual_range, loss_q90, label="Quantile $q=0.9$ (High Upper Bound)")
axes[1].plot(residual_range, loss_q20, label="Quantile $q=0.2$ (Low Lower Bound)")
axes[1].set_title("Asymmetric Quantile Losses ($q=0.2, 0.5, 0.9$)")
axes[1].set_xlabel("Residual Error $r = y - F(x)$")
axes[1].set_ylabel("Pinball Loss $L_q(y, F)$")
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.show()

# Verification table of loss values at r = 3.0
print("Loss penalties at positive error r = +3.0 (True y = 13.0, Prediction F = 10.0):")
print(f"  Squared Error (L2):    {0.5 * (3.0**2):.3f}")
print(f"  Absolute Error (L1):   {np.abs(3.0):.3f}")
print(f"  Huber (delta=1.0):     {compute_huber(3.0, delta=1.0):.3f}")
print(f"  Quantile (q=0.9):      {compute_quantile(3.0, q=0.9):.3f} (Severe penalty for underprediction)")
print(f"  Quantile (q=0.2):      {compute_quantile(3.0, q=0.2):.3f} (Mild penalty for underprediction)")
"""))

    # Section 4.6: Classification Losses
    cells.append(("markdown", r"""---

### 4.6 Classification Losses: Why We Boost in Log-Odds Space

In binary classification with labels $y \in \{0, 1\}$, attempting to fit decision trees directly to discrete 0/1 residuals ($y_i - \hat{y}_i \in \{-1, 0, 1\}$) fails because probabilities must remain strictly bounded in $[0, 1]$, whereas additive models unbounded sums: $F(x) = F_0 + \sum \eta h_m(x) \in (-\infty, +\infty)$.

To resolve this, Gradient Boosting operates in **Log-Odds (Logit) Space**. The model's raw score $F(x)$ represents the unconstrained log-odds:

$$F(x) = \ln\left(\frac{p(x)}{1 - p(x)}\right) \in (-\infty, +\infty)$$

Probabilities are recovered via the standard **sigmoid link function**:

$$p(x) = P(Y=1 \mid X=x) = \sigma(F(x)) = \frac{1}{1 + e^{-F(x)}}$$

#### Binary Cross-Entropy (Log Loss)
The loss for a single sample is the negative log-likelihood:

$$L(y, F(x)) = - \left[y \ln p(x) + (1 - y) \ln (1 - p(x))\right]$$

Substituting $p(x) = \frac{1}{1 + e^{-F(x)}}$ and $1 - p(x) = \frac{e^{-F(x)}}{1 + e^{-F(x)}} = \frac{1}{1 + e^{F(x)}}$:

$$L(y, F(x)) = - y \ln\left(\frac{1}{1 + e^{-F(x)}}\right) - (1 - y) \ln\left(\frac{e^{-F(x)}}{1 + e^{-F(x)}}\right) = \ln\left(1 + e^{F(x)}\right) - y F(x)$$

#### Gradient and Pseudo-Residual Derivation
Differentiating with respect to the raw ensemble score $F(x)$:

$$\frac{\partial L}{\partial F(x)} = \frac{e^{F(x)}}{1 + e^{F(x)}} - y = \sigma(F(x)) - y = p(x) - y$$

Taking the negative gradient:

$$r_i = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right] = y_i - p(x_i) = y_i - \sigma(F(x_i))$$

#### Core Takeaways for Classification Boosting:
1. **Continuous Targets for Regression Trees**: Even though the classification task is discrete ($y \in \{0, 1\}$), every weak learner $h_m(x)$ is a **regression tree** fitted to continuous pseudo-residuals $r_i = y_i - p_i \in (-1, 1)$.
2. **Three Layers of Output**:
   - **Raw Decision Score**: $F(x) \in (-\infty, +\infty)$, produced by `estimator.decision_function(X)`.
   - **Calibrated Probability**: $p(x) = \sigma(F(x)) \in [0, 1]$, produced by `estimator.predict_proba(X)`.
   - **Discrete Predicted Label**: $\hat{y} = \mathbb{I}(p(x) \ge 0.5) \in \{0, 1\}$, produced by `estimator.predict(X)`.
3. **Stage 0 Initialization**: To minimize initial log loss, $F_0$ is set to the log-odds of the positive class prevalence:
   $$F_0 = \ln\left(\frac{\bar{y}}{1 - \bar{y}}\right), \quad \text{where } \bar{y} = \frac{1}{n}\sum_{i=1}^n y_i$$
"""))

    # Code Cell: Numerical verification of classification gradients
    cells.append(("code", r"""import numpy as np
import pandas as pd

# Binary classification targets
y_cls = np.array([1, 1, 0, 1, 0])
p_positive = np.mean(y_cls)  # 3/5 = 0.60

# 1. Optimal initial raw score F_0 is log-odds
F_0_cls = np.log(p_positive / (1.0 - p_positive))

# 2. Convert initial score to probability via sigmoid
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

p_init = sigmoid(F_0_cls)

# 3. Compute continuous pseudo-residuals: r = y - p
cls_pseudo_residuals = y_cls - p_init

df_cls_loss = pd.DataFrame({
    "Target y_i": y_cls,
    "Initial Raw Score F_0": F_0_cls,
    "Predicted Prob p_i": p_init,
    "Pseudo-Residual (y - p)": cls_pseudo_residuals,
    "Individual Log Loss": - (y_cls * np.log(p_init) + (1 - y_cls) * np.log(1 - p_init))
})

print(f"Classification Initial Baseline (Prevalence = {p_positive:.2f}, Log-Odds F_0 = {F_0_cls:.4f}):")
display(df_cls_loss)
print(f"Mean Binary Log Loss: {df_cls_loss['Individual Log Loss'].mean():.4f}")
"""))

    # Practice task markdown
    cells.append(("markdown", r"""### 4.7 Practice Task 4.1

1. Suppose sample $A$ has $y_A = 1$ and current probability $p_A = 0.95$. What is its pseudo-residual $r_A$?
2. Suppose sample $B$ has $y_B = 1$ and current probability $p_B = 0.10$. What is its pseudo-residual $r_B$?
3. Which sample will exert 18 times more influence on the next tree's split criteria, and why?
4. If a regression dataset has extreme financial transaction amounts with heavy-tailed fraudulent spikes, explain why selecting `loss='huber'` is statistically superior to `loss='squared_error'`.
"""))

    return cells
