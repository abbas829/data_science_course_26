"""
part04_regression_fundamentals.py
Chapter 7: Regression Fundamentals
"""

def get_cells():
    cells = []
    
    # Chapter 7 Markdown: Linear Regression Theory
    cells.append(("markdown", r"""# Chapter 7: Regression Fundamentals

## 1. Concept and Definition
**Linear Regression** is the foundational statistical learning algorithm for modeling a continuous scalar target $y$ as a linear combination of input features $\mathbf{x} = [x_1, x_2, \dots, x_p]^T$:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p = \beta_0 + \sum_{j=1}^p \beta_j x_j$$

In compact matrix-vector notation:
$$\hat{\mathbf{y}} = \mathbf{X} \boldsymbol{\beta}$$
where $\mathbf{X} \in \mathbb{R}^{N \times (p+1)}$ includes an initial column of ones for the intercept, and $\boldsymbol{\beta} \in \mathbb{R}^{p+1}$.

## 2. Key Terminology
* **Intercept ($\beta_0$):** The expected value of $y$ when all input features equal zero ($x_1 = \dots = x_p = 0$).
* **Slope Coefficients ($\beta_j$):** The expected marginal change in $y$ for a one-unit increase in feature $x_j$, holding all other features strictly constant (*ceteris paribus*).
* **Residual ($e_i$):** The difference between the actual observed target value and the model's prediction:
$$e_i = y_i - \hat{y}_i$$

## 3. Classical Assumptions of Ordinary Least Squares (OLS)
For Ordinary Least Squares estimators to be the Best Linear Unbiased Estimator (BLUE) under the Gauss-Markov Theorem:
1. **Linearity in Parameters:** The true data-generating relationship between $X$ and the conditional expectation $E[Y|X]$ is linear in $\boldsymbol{\beta}$.
2. **Strict Exogeneity:** The expected error given the features is zero: $E[\epsilon_i | \mathbf{x}_i] = 0$.
3. **No Multicollinearity:** The feature matrix $\mathbf{X}$ has full column rank ($\text{rank}(\mathbf{X}) = p+1$), meaning no feature is an exact linear combination of others.
4. **Homoscedasticity:** The variance of the error term is constant across all feature levels: $\text{Var}(\epsilon_i | \mathbf{x}_i) = \sigma^2$.
5. **No Autocorrelation:** Observations and errors are independent: $\text{Cov}(\epsilon_i, \epsilon_k) = 0$ for $i \ne k$.
6. **Normality of Errors (Inference):** $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$ (required for valid $p$-values and confidence intervals, though not for parameter consistency).
"""))

    # Chapter 7 Code: Fit Linear Regression
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Train Ordinary Least Squares (LinearRegression) on House Prices
# -------------------------------------------------------------------------
ols_model = LinearRegression()
ols_model.fit(X_house_train, y_house_train)

# Display learned parameters vs known synthetic ground truth
feature_names = list(X_house_train.columns)
learned_coeffs = ols_model.coef_
learned_intercept = ols_model.intercept_

true_coeffs_dict = {
    'area_sqft': 175.0,
    'bedrooms': 14000.0,
    'bathrooms': 9500.0,
    'house_age': -1400.0,
    'distance_to_city': -3200.0
}

df_coef_comparison = pd.DataFrame({
    'Feature': ['Intercept'] + feature_names,
    'True Parameter': [65000.0] + [true_coeffs_dict[col] for col in feature_names],
    'Learned Parameter': [learned_intercept] + list(learned_coeffs),
    'Estimation Error': [learned_intercept - 65000.0] + [
        learned_coeffs[i] - true_coeffs_dict[feature_names[i]] for i in range(len(feature_names))
    ]
})

print("Linear Regression Parameter Recovery Audit:")
display(df_coef_comparison.round(2))
"""))

    # Chapter 7 Markdown: Loss Functions & Metrics
    cells.append(("markdown", r"""## 4. Loss Functions: Squared-Error vs. Absolute-Error
During training, OLS finds $\hat{\boldsymbol{\beta}}$ that minimizes the **Sum of Squared Residuals (RSS)**:

$$\text{RSS}(\boldsymbol{\beta}) = \sum_{i=1}^N (y_i - \hat{y}_i)^2 = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$$

Setting the gradient with respect to $\boldsymbol{\beta}$ to zero yields the closed-form **Normal Equation**:
$$\nabla_{\boldsymbol{\beta}} \text{RSS} = -2 \mathbf{X}^T (\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \mathbf{0} \implies \boldsymbol{\beta}^* = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

### Why Squaring Residuals Penalizes Outliers Heavily
The derivative of squared error with respect to the residual $e = y - \hat{y}$ is:
$$\frac{d}{de} (e^2) = 2e$$
* An error of \$10,000 incurs a loss of $10^8$.
* An error of \$50,000 (5x larger) incurs a loss of $25 \times 10^8$ (25x larger!).
This quadratic growth forces the model to aggressively accommodate extreme outliers, often shifting the regression line away from typical observations.

## 5. Evaluation Metrics for Regression

| Metric | Formula | Units | Strengths | Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **MAE** | $\frac{1}{N}\sum \|y_i - \hat{y}_i\|$ | Same as $y$ (\$) | Robust to outliers, directly interpretable average error | Derivative is discontinuous at 0, treats small and large errors linearly |
| **MSE** | $\frac{1}{N}\sum (y_i - \hat{y}_i)^2$ | Squared units (\$^2$) | Smooth, convex, heavily penalizes catastrophic misses | Units are uninterpretable (e.g., dollars squared) |
| **RMSE** | $\sqrt{\text{MSE}}$ | Same as $y$ (\$) | Same units as target, penalizes large mistakes | Highly sensitive to rare extreme outliers |
| **$R^2$** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Dimensionless ($\le 1$) | Normalized scale comparing against mean baseline | Can be negative on validation/test data; does not measure bias |

### Why $R^2$ Can Be Negative on Unseen Data
In training data with an intercept, $0 \le R^2 \le 1$ by construction. However, on validation or test data:
$$R^2_{\text{val}} = 1 - \frac{\text{SS}_{\text{res}}(\text{model on val})}{\text{SS}_{\text{tot}}(\text{val target around } \bar{y}_{\text{val}})}$$
If the model's predictions on validation data have a larger sum of squared errors than simply predicting the validation mean $\bar{y}_{\text{val}}$, then $\frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} > 1$, resulting in a **negative $R^2$**. A negative $R^2$ is an unambiguous signal of severe underfitting, model mis-specification, or extreme distribution shift!
"""))

    # Chapter 7 Code: Calculate Metrics on Validation Set
    cells.append(("code", r"""# Evaluate Linear Regression on Validation Data
y_val_house_pred = ols_model.predict(X_house_val)
metrics_reg_ols = compute_regression_metrics(y_house_val, y_val_house_pred)

print("Linear Regression (OLS) Validation Performance:")
for k, v in metrics_reg_ols.items():
    print(f"  {k:6s}: {v:12.2f}")

print("\nImprovement over Baseline Dummy:")
print(f"  RMSE Reduction: {metrics_reg_dummy['RMSE'] - metrics_reg_ols['RMSE']:,.2f} USD")
print(f"  R2 Lift       : {metrics_reg_ols['R2'] - metrics_reg_dummy['R2']:.4f}")
"""))

    # Chapter 7 Visualizations: Diagnostics (One figure per chart, default styles!)
    cells.append(("markdown", r"""### 7.1 Visual Diagnostic Analysis
Residual plots allow practitioners to audit the structural health of a regression model. We generate three separate figures:
1. **Actual vs. Predicted Plot:** Evaluates calibration and linearity along the ideal 45-degree identity diagonal.
2. **Residuals vs. Predicted Plot:** Checks for heteroscedasticity (funneling) and non-linear curvature.
3. **Residual Distribution Histogram:** Assesses symmetry, kurtosis, and normality of prediction errors.
"""))

    cells.append(("code", r"""# Figure 1: Actual vs Predicted Prices
min_val = min(float(y_house_val.min()), float(y_val_house_pred.min()))
max_val = max(float(y_house_val.max()), float(y_val_house_pred.max()))

plt.figure()
plt.scatter(y_house_val, y_val_house_pred, alpha=0.5)
plt.plot([min_val, max_val], [min_val, max_val], linestyle='--')
plt.title("Actual vs. Predicted House Prices (Validation Set)")
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", r"""# Figure 2: Residuals vs Predicted Values
residuals_val = y_house_val - y_val_house_pred

plt.figure()
plt.scatter(y_val_house_pred, residuals_val, alpha=0.5)
plt.axhline(0, linestyle='--')
plt.title("Residuals vs. Predicted Values (Homoscedasticity Check)")
plt.xlabel("Predicted Price ($)")
plt.ylabel("Residual Error ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", r"""# Figure 3: Residual Error Distribution Histogram
plt.figure()
plt.hist(residuals_val, bins=25)
plt.axvline(0, linestyle='--')
plt.title("Distribution of Residual Errors (Normality Check)")
plt.xlabel("Residual ($)")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()
"""))

    cells.append(("markdown", r"""### 7.2 What Diagnostic Plots Can and Cannot Prove
* **What they prove:** They prove that the residuals are centered near zero without severe variance funneling (homoscedasticity holds) and that no obvious polynomial curvature was missed.
* **What they CANNOT prove:** They cannot prove that the model's coefficients represent true causal effects, nor can they prove that unobserved confounding variables (e.g., school district quality, renovation status) are absent.
"""))

    return cells
