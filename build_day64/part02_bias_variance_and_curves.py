"""
part02_bias_variance_and_curves.py
Chapters 3 & 4 for Week 10 Day 64:
- Chapter 3: Bias–Variance Trade-off
- Chapter 4: Learning Curves and Validation Curves
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 3: BIAS-VARIANCE TRADE-OFF
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 3: Bias–Variance Trade-off

The **Bias–Variance Trade-off** is the unifying theoretical framework governing generalization in statistical learning. It explains why minimizing training error does not guarantee out-of-sample success.

### 3.1 The Classical Squared-Error Decomposition

Suppose the true data-generating process is:
$$Y = f(X) + \epsilon$$
where $\mathbb{E}[\epsilon] = 0$, $\text{Var}(\epsilon) = \sigma^2$, and the noise $\epsilon$ is independent of the training dataset $\mathcal{D}$.

Let $\hat{f}(X; \mathcal{D})$ denote the prediction model estimated on a random training set $\mathcal{D}$. We wish to evaluate the **Expected Prediction Error** at an arbitrary test query point $x_0$ across all possible realization datasets $\mathcal{D}$:
$$\text{EPE}(x_0) = \mathbb{E}_{\mathcal{D}, \epsilon} \left[ (Y - \hat{f}(x_0))^2 \right]$$

Expanding this quadratic expectation yields the celebrated three-part decomposition:

$$\begin{aligned}
\text{EPE}(x_0) &= \mathbb{E}\left[ \left( f(x_0) + \epsilon - \hat{f}(x_0) \right)^2 \right] \\
&= \mathbb{E}\left[ \left( (f(x_0) - \mathbb{E}[\hat{f}(x_0)]) + (\mathbb{E}[\hat{f}(x_0)] - \hat{f}(x_0)) + \epsilon \right)^2 \right] \\
&= \underbrace{\left( f(x_0) - \mathbb{E}[\hat{f}(x_0)] \right)^2}_{\mathbf{Bias}^2(\hat{f}(x_0))} + \underbrace{\mathbb{E}\left[ (\hat{f}(x_0) - \mathbb{E}[\hat{f}(x_0)])^2 \right]}_{\mathbf{Variance}(\hat{f}(x_0))} + \underbrace{\sigma^2}_{\mathbf{Irreducible\ Noise}}
\end{aligned}$$

$$\mathbf{Expected\ Prediction\ Error} = \mathbf{Bias}^2 + \mathbf{Variance} + \mathbf{Irreducible\ Error}$$

#### Deconstructing Each Component:
1. **$\mathbf{Bias}^2$ (Structural Misspecification)**:
   Measures the difference between the **average prediction across infinite training datasets** and the true underlying signal $f(x_0)$.
   - High bias means the model makes rigid, simplifying assumptions (e.g., fitting a linear model to a periodic wave).
   - Bias does *not* vanish by adding more training data if the model class lacks sufficient expressive capacity.
2. **$\mathbf{Variance}$ (Estimation Sensitivity)**:
   Measures how much the prediction $\hat{f}(x_0)$ **fluctuates** when the model is trained on different random samples $\mathcal{D}$ drawn from the population.
   - High variance means the model is hyper-sensitive to the specific points present in the training set.
3. **$\mathbf{Irreducible\ Noise}\ (\sigma^2)$**:
   The intrinsic stochasticity of the universe (unobserved covariates, measurement noise, sensor error). No algorithm, regardless of capacity or sample size, can reduce error below $\sigma^2$.

> [!NOTE]
> **Scope of the Decomposition**:
> This exact additive decomposition ($\text{Bias}^2 + \text{Var} + \sigma^2$) holds strictly for **quadratic loss** ($L_2$ error). For other loss functions (such as $L_1$ absolute error or classification 0–1 loss), bias and variance interact multiplicatively or non-linearly (as proven by Domingos, 2000).

---

### 3.2 Repeated Simulation Experiment: Visualizing Prediction Variance

To make bias and variance tangible, we conduct an empirical simulation:
- We draw $M = 150$ independent training datasets of size $N = 45$ from our non-linear distribution.
- We select a specific query point: $x_0 = 0.65$. The true value is $f(0.65) = \cos(1.5 \pi \cdot 0.65) + 0.3(0.65)^2 = -0.0469$.
- On each of the 150 datasets, we fit three models:
  1. **Low Complexity**: Degree-1 Polynomial (Linear Regression)
  2. **Optimal Complexity**: Degree-3 Polynomial
  3. **High Complexity**: Degree-10 Polynomial (Unregularized)
- We record all 150 predictions $\hat{y}_0^{(m)}$ and calculate empirical Bias$^2$, Variance, and MSE."""))

    # -------------------------------------------------------------------------
    # CODE CELL: BIAS-VARIANCE SIMULATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Simulation Parameters
n_simulations = 150
sample_size = 45
query_x0 = 0.65
true_y0 = float(true_function(np.array([query_x0]))[0])

preds_deg1 = []
preds_deg3 = []
preds_deg10 = []

for sim_idx in range(n_simulations):
    # Draw an independent random training dataset
    sim_rng = np.random.default_rng(1000 + sim_idx)
    x_sim = sim_rng.uniform(0.0, 1.0, size=sample_size)
    y_sim = true_function(x_sim) + sim_rng.normal(0.0, noise_std, size=sample_size)
    
    # Fit Degree 1
    m1 = Pipeline([('p', PolynomialFeatures(degree=1, include_bias=False)), ('lr', LinearRegression())])
    m1.fit(x_sim.reshape(-1, 1), y_sim)
    preds_deg1.append(float(m1.predict([[query_x0]])[0]))
    
    # Fit Degree 3
    m3 = Pipeline([('p', PolynomialFeatures(degree=3, include_bias=False)), ('lr', LinearRegression())])
    m3.fit(x_sim.reshape(-1, 1), y_sim)
    preds_deg3.append(float(m3.predict([[query_x0]])[0]))
    
    # Fit Degree 10
    m10 = Pipeline([('p', PolynomialFeatures(degree=10, include_bias=False)), ('lr', LinearRegression())])
    m10.fit(x_sim.reshape(-1, 1), y_sim)
    preds_deg10.append(float(m10.predict([[query_x0]])[0]))

preds_deg1 = np.array(preds_deg1)
preds_deg3 = np.array(preds_deg3)
preds_deg10 = np.array(preds_deg10)

def compute_bias_var_breakdown(predictions: np.ndarray, true_val: float, noise_variance: float) -> dict:
    '''Calculates empirical Bias^2, Variance, and Expected Prediction Error.'''
    mean_pred = float(np.mean(predictions))
    bias_sq = float((mean_pred - true_val) ** 2)
    variance = float(np.var(predictions, ddof=1))
    total_mse = bias_sq + variance + noise_variance
    return {
        'Expected Prediction E[y_hat]': mean_pred,
        'Squared Bias': bias_sq,
        'Variance': variance,
        'Irreducible Noise (sigma^2)': noise_variance,
        'Total Expected Loss (EPE)': total_mse
    }

breakdown_deg1 = compute_bias_var_breakdown(preds_deg1, true_y0, noise_std**2)
breakdown_deg3 = compute_bias_var_breakdown(preds_deg3, true_y0, noise_std**2)
breakdown_deg10 = compute_bias_var_breakdown(preds_deg10, true_y0, noise_std**2)

df_bv = pd.DataFrame({
    'Degree 1 (Linear)': breakdown_deg1,
    'Degree 3 (Cubic)': breakdown_deg3,
    'Degree 10 (High Capacity)': breakdown_deg10
})

print(f"Bias-Variance Breakdown at Query Point x0={query_x0} (True f(x0) = {true_y0:.4f}):")
print("=" * 75)
display(df_bv.style.format('{:.4f}'))"""))

    # -------------------------------------------------------------------------
    # CODE CELL: BIAS-VARIANCE VISUALIZATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Plot: Distribution of Predictions Across 150 Independent Training Datasets
plt.figure()
plt.boxplot([preds_deg1, preds_deg3, preds_deg10], labels=['Degree 1 (Linear)', 'Degree 3 (Optimal)', 'Degree 10 (High Var)'])
plt.axhline(true_y0, color='red', linestyle='--', linewidth=2, label=f'True f(x0) = {true_y0:.4f}')
plt.ylabel('Prediction Value at x0=0.65')
plt.title('Empirical Prediction Distributions Across 150 Independent Datasets')
plt.ylim(-1.5, 1.5)
plt.legend()
plt.show()"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: PREDICTION VARIANCE VS CV SCORE VARIANCE
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 3.3 Crucial Distinction: Prediction Variance vs. CV Score Variance

Junior practitioners frequently confuse two distinct statistical variances:

| Concept | What It Measures | How It Is Computed | Mathematical Notation |
| :--- | :--- | :--- | :--- |
| **Model Prediction Variance** | How much the model's fitted predictions $\hat{f}(x_0)$ fluctuate across different random training datasets drawn from the population. | $\mathbb{E}_{\mathcal{D}}[(\hat{f}(x_0) - \mathbb{E}[\hat{f}(x_0)])^2]$ across independent training sets. | $\text{Var}_{\mathcal{D}}(\hat{f}(x_0))$ |
| **Cross-Validation Score Variance** | How much the evaluation metric (e.g., RMSE) varies across the $K$ folds of a specific cross-validation split. | Sample variance of fold metrics: $\frac{1}{K-1}\sum_{k=1}^K (\text{Score}_k - \overline{\text{Score}})^2$. | $\hat{\sigma}^2_{\text{CV}}$ |

- A model can have **high prediction variance** (overfitting wildly to noise) while showing **moderate CV score variance** across folds if all folds suffer similar overfit penalties.
- Never cite the standard deviation of CV fold scores as the "variance" in the bias–variance decomposition!

---

# Chapter 4: Learning Curves and Validation Curves

To diagnose bias and variance in practice without needing 150 hypothetical datasets, we use **Learning Curves** and **Validation Curves**.

### 4.1 Diagnostic Principles of Learning Curves

A learning curve plots model training performance and validation performance as a function of **training set size** ($N$):

```
       Error (RMSE)                               Error (RMSE)
         ^                                          ^
         |  Validation Error                        |  Validation Error
         |  -----------------                       |  \
         |                                          |   \   Large Generalization Gap
         |  -----------------                       |    \--------------------
         |  Training Error                          |    --------------------- Training Error
         +-------------------------> N              +-------------------------> N
              HIGH BIAS (Underfitting)                   HIGH VARIANCE (Overfitting)
```

1. **High Bias (Underfitting)**:
   - **Visual Signature**: Both training error and validation error are high. They converge early and plateau horizontally.
   - **Strategic Action**: **Collecting more data will NOT help!** You must increase model capacity (add polynomial features, non-linear kernels, or use tree ensembles).
2. **High Variance (Overfitting)**:
   - **Visual Signature**: Training error is very low, but validation error is substantially higher, leaving a persistent **generalization gap**.
   - **Strategic Action**: **Collecting more data WILL help!** The validation curve is still sloping downward as $N$ grows. Additionally, apply regularization (Ridge, Lasso) or reduce feature count.

Let us generate empirical learning curves and validation curves using `scikit-learn`."""))

    # -------------------------------------------------------------------------
    # CODE CELL: LEARNING CURVES IMPLEMENTATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Generate larger dataset for robust curve estimation
rng_curves = np.random.default_rng(42)
n_large = 250
x_large = rng_curves.uniform(0.0, 1.0, size=n_large)
y_large = true_function(x_large) + rng_curves.normal(0.0, noise_std, size=n_large)

# 1. Compute Learning Curve for Underfit Model (Degree 1 Linear)
train_sizes_d1, tr_scores_d1, va_scores_d1 = learning_curve(
    estimator=Pipeline([('p', PolynomialFeatures(degree=1, include_bias=False)), ('lr', LinearRegression())]),
    X=x_large.reshape(-1, 1),
    y=y_large,
    train_sizes=np.linspace(0.15, 1.0, 6),
    cv=5,
    scoring='neg_root_mean_squared_error',
    random_state=RANDOM_STATE
)

# 2. Compute Learning Curve for Overfit Model (Degree 10 Polynomial)
train_sizes_d10, tr_scores_d10, va_scores_d10 = learning_curve(
    estimator=Pipeline([('p', PolynomialFeatures(degree=10, include_bias=False)), ('lr', LinearRegression())]),
    X=x_large.reshape(-1, 1),
    y=y_large,
    train_sizes=np.linspace(0.15, 1.0, 6),
    cv=5,
    scoring='neg_root_mean_squared_error',
    random_state=RANDOM_STATE
)

# Convert negative RMSE to positive error
tr_err_d1 = -np.mean(tr_scores_d1, axis=1)
va_err_d1 = -np.mean(va_scores_d1, axis=1)
tr_err_d10 = -np.mean(tr_scores_d10, axis=1)
va_err_d10 = -np.mean(va_scores_d10, axis=1)

# Plot Learning Curve 1: High Bias (Degree 1)
plt.figure()
plt.plot(train_sizes_d1, tr_err_d1, 'o-', linewidth=2, label='Training RMSE')
plt.plot(train_sizes_d1, va_err_d1, 's-', linewidth=2, label='Validation RMSE')
plt.xlabel('Training Set Sample Size')
plt.ylabel('Root Mean Squared Error (RMSE)')
plt.title('Learning Curve: Degree 1 Linear Model (Classic High Bias / Plateau)')
plt.ylim(0.15, 0.60)
plt.legend()
plt.show()

# Plot Learning Curve 2: High Variance (Degree 10)
plt.figure()
plt.plot(train_sizes_d10, tr_err_d10, 'o-', linewidth=2, label='Training RMSE')
plt.plot(train_sizes_d10, va_err_d10, 's-', linewidth=2, label='Validation RMSE')
plt.xlabel('Training Set Sample Size')
plt.ylabel('Root Mean Squared Error (RMSE)')
plt.title('Learning Curve: Degree 10 Model (High Variance / Generalization Gap)')
plt.ylim(0.15, 0.60)
plt.legend()
plt.show()"""))

    # -------------------------------------------------------------------------
    # CODE CELL: VALIDATION CURVES IMPLEMENTATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# 3. Compute Validation Curve across Polynomial Degrees (1 to 10)
param_degrees = np.arange(1, 11)
tr_scores_vc, va_scores_vc = validation_curve(
    estimator=Pipeline([('p', PolynomialFeatures(include_bias=False)), ('lr', LinearRegression())]),
    X=x_large.reshape(-1, 1),
    y=y_large,
    param_name='p__degree',
    param_range=param_degrees,
    cv=5,
    scoring='neg_root_mean_squared_error'
)

tr_err_vc = -np.mean(tr_scores_vc, axis=1)
va_err_vc = -np.mean(va_scores_vc, axis=1)

# Plot Validation Curve
plt.figure()
plt.plot(param_degrees, tr_err_vc, 'o-', linewidth=2, label='Training RMSE')
plt.plot(param_degrees, va_err_vc, 's-', linewidth=2, label='Validation RMSE')
plt.xlabel('Polynomial Degree (Hyperparameter)')
plt.ylabel('Root Mean Squared Error (RMSE)')
plt.title('Validation Curve: Identifying Optimal Model Complexity Sweet Spot')
plt.ylim(0.15, 0.55)
plt.legend()
plt.show()

best_deg = param_degrees[np.argmin(va_err_vc)]
print("Validation Curve Diagnosis:")
print("=" * 60)
print(f"Optimal Polynomial Degree Identified by CV : Degree {best_deg}")
print(f"Validation RMSE at Optimal Degree         : {np.min(va_err_vc):.4f}")
print(f"Training RMSE at Optimal Degree           : {tr_err_vc[best_deg-1]:.4f}")
print("=" * 60)"""))

    return cells
