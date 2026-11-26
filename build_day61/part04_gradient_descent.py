"""
part04_gradient_descent.py
Chapter 7 for Week 9 Day 61:
- Chapter 7: Gradient Descent and Optimization: Theory, Dynamics, and Scaled Implementation
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 7 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 7: Gradient Descent and Optimization

### 7.1 Analytical OLS vs. First-Order Iterative Optimization
In Chapter 5, we derived the closed-form normal equations: $\\hat{\\boldsymbol{\\beta}} = (\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$.

While closed-form solutions are mathematically elegant and computationally optimal for moderate tabular datasets ($n < 100{,}000$ and $p < 2{,}000$), they encounter physical computational walls in modern machine learning:
1. **Computational Complexity**: Direct matrix decomposition scales as $\\mathcal{O}(n p^2 + p^3)$. When $p = 100{,}000$ (as in genomics, NLP, or computer vision), storing and factoring $\\mathbf{X}^T\\mathbf{X}$ requires petabytes of RAM and trillions of floating-point operations.
2. **Streaming and Distributed Settings**: When data arrives as an infinite stream or is partitioned across hundreds of cluster nodes, storing the full design matrix in memory is impossible.
3. **Nonlinear Extensions**: In deep neural networks and generalized linear models with non-quadratic losses, closed-form solutions do not exist.

**Gradient Descent** is the foundational iterative optimization paradigm that resolves these challenges by taking incremental steps downhill along the negative gradient of the loss surface.

---

### 7.2 Mathematical Formulation of the MSE Objective and Gradient

We formulate the empirical risk minimization under Mean Squared Error (MSE):
$$J(\\boldsymbol{\\beta}) = \\frac{1}{n} \\|\\mathbf{X}\\boldsymbol{\\beta} - \\mathbf{y}\\|_2^2 = \\frac{1}{n} (\\mathbf{X}\\boldsymbol{\\beta} - \\mathbf{y})^T (\\mathbf{X}\\boldsymbol{\\beta} - \\mathbf{y})$$

Let us derive the gradient vector $\\nabla_{\\boldsymbol{\\beta}} J(\\boldsymbol{\\beta}) \\in \\mathbb{R}^{(p+1) \\times 1}$ step-by-step:
1. Expand the quadratic form:
   $$J(\\boldsymbol{\\beta}) = \\frac{1}{n} \\Big[ \\mathbf{y}^T\\mathbf{y} - 2\\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{y} + \\boldsymbol{\\beta}^T(\\mathbf{X}^T\\mathbf{X})\\boldsymbol{\\beta} \\Big]$$
2. Differentiate with respect to vector $\\boldsymbol{\\beta}$:
   $$\\nabla_{\\boldsymbol{\\beta}} J(\\boldsymbol{\\beta}) = \\frac{1}{n} \\Big[ -2\\mathbf{X}^T\\mathbf{y} + 2\\mathbf{X}^T\\mathbf{X}\\boldsymbol{\\beta} \\Big] = \\frac{2}{n} \\mathbf{X}^T(\\mathbf{X}\\boldsymbol{\\beta} - \\mathbf{y})$$
3. Recognizing that the prediction error vector is $\\hat{\\mathbf{y}} - \\mathbf{y} = \\mathbf{X}\\boldsymbol{\\beta} - \\mathbf{y}$:
   $$\\nabla_{\\boldsymbol{\\beta}} J(\\boldsymbol{\\beta}) = \\frac{2}{n} \\mathbf{X}^T (\\hat{\\mathbf{y}} - \\mathbf{y})$$

#### The Gradient Descent Parameter Update Rule:
At iteration $t$, the parameter vector is adjusted in the direction opposite to the steepest ascent:
$$\\boldsymbol{\\beta}_{t+1} = \\boldsymbol{\\beta}_t - \\eta \\nabla_{\\boldsymbol{\\beta}} J(\\boldsymbol{\\beta}_t) = \\boldsymbol{\\beta}_t - \\frac{2\\eta}{n} \\mathbf{X}^T (\\mathbf{X}\\boldsymbol{\\beta}_t - \\mathbf{y})$$
where $\\eta > 0$ is the **learning rate** (step size).

---

### 7.3 The Critical Necessity of Feature Scaling in Gradient Descent

The geometry of the quadratic loss function $J(\\boldsymbol{\\beta})$ is governed by the Hessian matrix:
$$\\mathbf{H} = \\nabla^2 J(\\boldsymbol{\\beta}) = \\frac{2}{n} \\mathbf{X}^T\\mathbf{X}$$

- If features have vastly different numerical magnitudes (e.g., `area_sqft` $\\approx 2500$ vs. `bathrooms` $\\approx 2.5$), the eigenvalues of $\\mathbf{H}$ differ by several orders of magnitude.
- The resulting loss surface forms an **elongated, highly eccentric elliptical canyon**.
- In such ill-conditioned ravines, the gradient vector points almost perpendicular to the direction of the global minimum. Standard gradient descent oscillates wildly back and forth across the steep canyon walls while making frustratingly slow progress along the shallow floor.
- **Z-score Standardization** ($z = \\frac{x - \\mu}{\\sigma}$) scales the features so that the Hessian eigenvalues are balanced, transforming the elliptical contours into near-spherical level sets where gradients point directly toward the minimum."""))

    # -------------------------------------------------------------------------
    # CHAPTER 7 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 7: Batch Gradient Descent Implementation from First Principles
class BatchGradientDescentLinearRegression:
    \"\"\"
    Vectorized Batch Gradient Descent Linear Regression.
    
    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size parameter eta.
    n_iterations : int, default=1000
        Maximum number of gradient steps.
    tolerance : float, default=1e-7
        Early stopping threshold on gradient norm.
    \"\"\"
    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000, tolerance: float = 1e-7) -> None:
        self.learning_rate: float = learning_rate
        self.n_iterations: int = n_iterations
        self.tolerance: float = tolerance
        self.weights_: Optional[np.ndarray] = None
        self.loss_history_: List[float] = []
        self.diverged_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray, initial_weights: Optional[np.ndarray] = None) -> 'BatchGradientDescentLinearRegression':
        n_samples, n_features = X.shape
        # Initialize weights reproducibly
        if initial_weights is not None:
            self.weights_ = initial_weights.copy()
        else:
            local_rng = np.random.default_rng(RANDOM_STATE)
            self.weights_ = local_rng.normal(0.0, 0.01, size=n_features)

        self.loss_history_ = []
        self.diverged_ = False

        for iteration in range(self.n_iterations):
            # Compute predictions and error vector
            y_pred = X @ self.weights_
            errors = y_pred - y

            # Current MSE loss
            mse_loss = float(np.mean(errors ** 2))
            
            # Divergence and numerical stability guard
            if np.isnan(mse_loss) or np.isinf(mse_loss) or mse_loss > 1e16:
                self.diverged_ = True
                self.loss_history_.append(float('inf'))
                break

            self.loss_history_.append(mse_loss)

            # Gradient: (2 / n) * X^T @ errors
            gradient = (2.0 / n_samples) * (X.T @ errors)

            # Check convergence
            grad_norm = float(np.linalg.norm(gradient))
            if grad_norm < self.tolerance:
                break

            # Parameter update step
            self.weights_ -= self.learning_rate * gradient

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model is not fitted.")
        return X @ self.weights_

print("BatchGradientDescentLinearRegression defined successfully.")
"""))

    cells.append(("code", """# Empirical Demonstration: Gradient Descent Dynamics on Scaled Data
# 1. Standardize features for stable condition number
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
# Prepend column of ones for intercept
X_scaled_design = np.column_stack([np.ones(n_obs), X_scaled])

# Reference OLS on scaled data
beta_ols_scaled, _, _, _ = np.linalg.lstsq(X_scaled_design, y_raw, rcond=None)

# 2. Train with Optimal Learning Rate (eta = 0.05)
gd_optimal = BatchGradientDescentLinearRegression(learning_rate=0.05, n_iterations=300)
gd_optimal.fit(X_scaled_design, y_raw)

# 3. Train with Too Small Learning Rate (eta = 0.001)
gd_small = BatchGradientDescentLinearRegression(learning_rate=0.001, n_iterations=300)
gd_small.fit(X_scaled_design, y_raw)

# 4. Train with Excessively Large Learning Rate (eta = 1.05 - Divergent)
gd_divergent = BatchGradientDescentLinearRegression(learning_rate=1.05, n_iterations=50)
gd_divergent.fit(X_scaled_design, y_raw)

# Compare final estimates
feature_names_scaled = ['Intercept'] + [f'{col}_std' for col in feature_cols]
df_gd_comp = pd.DataFrame({
    'Feature': feature_names_scaled,
    'Analytical OLS': beta_ols_scaled,
    'GD (eta=0.05, 300 iters)': gd_optimal.weights_,
    'Absolute Diff': np.abs(beta_ols_scaled - gd_optimal.weights_)
})

print("GD vs OLS Convergence on Standardized Features:")
print(df_gd_comp.round(2).to_string(index=False))

# Assert GD converges close to OLS under optimal learning rate
assert np.allclose(gd_optimal.weights_, beta_ols_scaled, rtol=1e-2, atol=1e-1), "GD failed to converge to OLS!"
print("\\nVerification Passed: Batch Gradient Descent converges reliably to analytical OLS.")
"""))

    cells.append(("code", """# Figure 6: Loss Curve for Optimal Learning Rate
plt.figure(figsize=(8, 5))
plt.plot(gd_optimal.loss_history_, linewidth=2.0, label="Loss (eta = 0.05)")
plt.title("Figure 6: Smooth Monotonic Loss Convergence (Optimal Learning Rate)")
plt.xlabel("Iteration Step")
plt.ylabel("Mean Squared Error ($^2)")
plt.yscale("log")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 7: Comparative Loss Dynamics Across Learning Rates
plt.figure(figsize=(8, 5))
plt.plot(gd_optimal.loss_history_[:80], label="Optimal eta = 0.05 (Rapid convergence)")
plt.plot(gd_small.loss_history_[:80], label="Too Small eta = 0.001 (Stalled progress)")
# Show first few steps of divergent run safely
div_steps = min(len(gd_divergent.loss_history_), 8)
plt.plot(range(div_steps), gd_divergent.loss_history_[:div_steps], label="Too Large eta = 1.05 (Explosion/Divergence)")

plt.title("Figure 7: Impact of Learning Rate on Convergence Behavior")
plt.xlabel("Iteration Step")
plt.ylabel("Mean Squared Error ($^2)")
plt.yscale("log")
plt.legend()
plt.grid(True)
plt.show()

print(f"Optimal GD Final Loss: {gd_optimal.loss_history_[-1]:.2e}")
print(f"Small GD Final Loss  : {gd_small.loss_history_[-1]:.2e} (Far above optimal!)")
print(f"Divergent GD Status  : Divergence Detected = {gd_divergent.diverged_}")
"""))

    cells.append(("markdown", """### 7.4 Architectural Comparison: Batch vs. Mini-Batch vs. Stochastic Gradient Descent

In practical machine learning, three primary variants of gradient descent exist:

| Characteristic | Batch Gradient Descent (BGD) | Stochastic Gradient Descent (SGD) | Mini-Batch Gradient Descent (MBGD) |
| :--- | :--- | :--- | :--- |
| **Sample Size per Step** | Full dataset ($n$) | Single observation ($1$) | Small batch ($b \\in [32, 512]$) |
| **Computational Efficiency** | High vectorization; slow when $n$ is massive | Low vectorization; frequent memory access | Maximum GPU/CPU SIMD efficiency |
| **Gradient Variance** | Zero variance; exact true gradient | Extremely high variance; noisy steps | Moderate variance; smooth path |
| **Loss Surface Trajectory** | Smooth, direct monotonic descent | Ergodic random walk around minimum | Stable descent with noise escape |
| **Memory Footprint** | $\\mathcal{O}(n p)$ — must store all data | $\\mathcal{O}(p)$ — single sample in memory | $\\mathcal{O}(b p)$ — fits in GPU VRAM |
| **Primary Use Case** | Small/moderate tabular datasets | Massive online streaming systems | Deep Learning and Large-Scale ML |

#### Summary Takeaway for Linear Regression:
For standard tabular datasets with up to several hundred thousand records, **analytical Ordinary Least Squares via SVD (`np.linalg.lstsq`) is strictly superior to iterative gradient descent**. It solves the global optimum in a single deterministic pass with zero hyperparameter tuning (no learning rate to guess, no convergence criteria to debug). 

Gradient descent is deployed when datasets exceed RAM capacity or when training architectures with non-convex or non-linear parameterizations."""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part04_gradient_descent.py generated {len(c)} cells successfully.")
