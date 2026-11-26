"""
part03_diagnostics_and_heteroscedasticity.py
Chapters 5 & 6 for Week 9 Day 63:
- Chapter 5: Outliers, Leverage, and Influential Observations
- Chapter 6: Heteroscedasticity and Nonlinear Error Patterns
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 5: OUTLIERS, LEVERAGE, AND INFLUENCE
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 5: Outliers, Leverage, and Influential Observations

In regression analysis, not all unusual data points exert the same effect on model estimation. Conflating outliers, leverage points, and influential points leads to misguided data cleaning and flawed modeling decisions.

### 5.1 Defining the Taxonomy of Anomalies

Let us rigorously define the four distinct categories of unusual points:

1. **Target Outlier ($y$-outlier)**: An observation whose target value $y_i$ diverges significantly from the regression plane, producing a **large residual** ($|e_i| \gg 0$), but whose feature vector $\mathbf{x}_i$ is typical. In Ordinary Least Squares, a target outlier with low leverage shifts the intercept slightly upward or downward but does not tilt the slope.
2. **High-Leverage Observation ($x$-unusual)**: An observation whose predictor vector $\mathbf{x}_i$ lies far from the center (centroid) of the feature space. Leverage is determined **purely by the features $\mathbf{X}$**, completely independent of the outcome $y_i$. High leverage represents the *potential* to influence the regression line.
3. **Influential Observation**: A high-leverage observation whose target value does *not* follow the trend established by the rest of the data. Because it sits far in feature space and deviates from the trend, it acts like a lever arm, pulling the regression plane toward itself. Removing an influential point drastically alters parameter estimates ($\hat{\mathbf{w}}$).
4. **Good Leverage Point (Non-Influential)**: An observation with unusual features whose target value aligns perfectly with the regression trend. Rather than distorting the slope, a good leverage point actually *stabilizes* parameter estimation and reduces standard errors.

```
       Target (y)
          ^
          |          [Point C: Influential Point]
          |          (High leverage + Off-trend -> Tilted slope!)
          |
          |       *  *  *  *  [Point B: Good Leverage Point]
          |    *  *  *  *     (High leverage + On-trend -> Reduces SE)
          | *  *  *  *
          | *  [Point A: Target Outlier]
          |    (Low leverage + Large residual -> Shift intercept only)
          +----------------------------------------------> Features (X)
```

---

### 5.2 Mathematical Diagnostics: Leverage and Cook's Distance

#### 1. Leverage ($h_{ii}$)
In OLS, the vector of fitted values is given by $\hat{\mathbf{y}} = \mathbf{H} \mathbf{y}$, where $\mathbf{H} = \mathbf{X} (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T$ is the **hat matrix**.
The $i$-th diagonal element $h_{ii}$ represents the **leverage** of observation $i$:
$$h_{ii} = \mathbf{x}_i^T (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{x}_i$$
- **Bounds**: $\frac{1}{n} \le h_{ii} \le 1.0$.
- **Average Leverage**: $\bar{h} = \frac{p + 1}{n}$, where $p$ is the number of predictors.
- **Rule of Thumb**: An observation has high leverage if $h_{ii} > \frac{2(p+1)}{n}$ or $h_{ii} > \frac{3(p+1)}{n}$.

#### 2. Cook's Distance ($D_i$)
Cook's Distance measures the aggregate change in all fitted values when observation $i$ is deleted from the training set:
$$D_i = \frac{\sum_{j=1}^n (\hat{y}_j - \hat{y}_{j(-i)})^2}{(p + 1) \, s^2} = \frac{r_i^2}{p + 1} \left( \frac{h_{ii}}{1 - h_{ii}} \right)$$
where $r_i = \frac{e_i}{s \sqrt{1 - h_{ii}}}$ is the internally studentized residual, and $s^2$ is the mean squared error.

Notice the formulation:
$$\text{Cook's Distance} \propto (\text{Residual Magnitude})^2 \times (\text{Leverage Factor})$$
An observation only achieves high Cook's Distance if it combines **substantial residual magnitude** with **high leverage**.

**Thresholds:**
- $D_i > 1.0$: Strong evidence of an influential point distorting parameter estimates.
- $D_i > \frac{4}{n}$: Common exploratory threshold for identifying points warranting investigation.

---

### 5.3 Controlled Demonstration: Outlier vs. Good Leverage vs. Influential Point

Let us construct a small, controlled 25-point dataset to demonstrate the mathematical impact of Point A (Target Outlier), Point B (Good Leverage), and Point C (Influential Point) on fitted OLS parameters."""))

    # -------------------------------------------------------------------------
    # CODE CELL: CONTROLLED OUTLIER & LEVERAGE EXPERIMENT
    # -------------------------------------------------------------------------
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence

# Fix random seed
rng = np.random.default_rng(42)

# Generate 22 clean baseline observations: y = 50 + 10 * x + noise
x_clean = rng.uniform(5.0, 20.0, size=22)
y_clean = 50.0 + 10.0 * x_clean + rng.normal(0.0, 8.0, size=22)

# Define 3 specific synthetic anomaly points
# Point A: Target Outlier (x near mean ~12, but y is 250 instead of ~170)
x_A, y_A = 12.0, 260.0

# Point B: Good Leverage Point (x far out at 40, y follows true trend: 50 + 10*40 = 450)
x_B, y_B = 40.0, 445.0

# Point C: Influential Point (x far out at 38, but y is only 110 -> contradicts trend!)
x_C, y_C = 38.0, 110.0

# Combine datasets for comparison
x_all = np.append(x_clean, [x_A, x_B, x_C])
y_all = np.append(y_clean, [y_A, y_B, y_C])
labels = ['Clean'] * 22 + ['Point A (y-Outlier)', 'Point B (Good Leverage)', 'Point C (Influential)']

df_points = pd.DataFrame({'x': x_all, 'y': y_all, 'type': labels})

# Fit Statsmodels OLS on the full 25 points
X_sm = sm.add_constant(df_points['x'])
ols_model = sm.OLS(df_points['y'], X_sm).fit()

# Extract influence metrics
influence = ols_model.get_influence()
leverage = influence.hat_matrix_diag
cooks_d = influence.cooks_distance[0]
studentized_res = influence.resid_studentized_internal

df_points['leverage'] = leverage
df_points['cooks_d'] = cooks_d
df_points['studentized_res'] = studentized_res

# Display anomaly summary
print("Diagnostic Comparison of Anomaly Types:")
print("=" * 80)
display(df_points.tail(5)[['type', 'x', 'y', 'studentized_res', 'leverage', 'cooks_d']].style.format({
    'x': '{:.1f}', 'y': '{:.1f}', 'studentized_res': '{:.2f}', 'leverage': '{:.4f}', 'cooks_d': '{:.4f}'
}))

# Plot: Data and Fitted Slopes with/without Point C
plt.figure()
plt.scatter(df_points[df_points['type']=='Clean']['x'], df_points[df_points['type']=='Clean']['y'], label='Clean Data')
plt.scatter([x_A], [y_A], marker='^', s=120, label='Point A (Target Outlier)')
plt.scatter([x_B], [y_B], marker='s', s=120, label='Point B (Good Leverage)')
plt.scatter([x_C], [y_C], marker='X', s=150, color='red', label='Point C (Influential Point)')

# Slope without Point C
mask_no_C = df_points['type'] != 'Point C (Influential)'
fit_no_C = np.poly1d(np.polyfit(df_points.loc[mask_no_C, 'x'], df_points.loc[mask_no_C, 'y'], 1))
# Slope with all points
fit_all = np.poly1d(np.polyfit(df_points['x'], df_points['y'], 1))

x_grid = np.linspace(5, 42, 100)
plt.plot(x_grid, fit_no_C(x_grid), 'g--', label=f'Fit WITHOUT Point C (Slope: {fit_no_C.c[0]:.2f})')
plt.plot(x_grid, fit_all(x_grid), 'r-', label=f'Fit WITH Point C (Slope: {fit_all.c[0]:.2f})')

plt.xlabel('Predictor Feature (x)')
plt.ylabel('Target (y)')
plt.title('Impact of Influential Point C vs. Outliers & Good Leverage')
plt.legend()
plt.show()

# Plot Cook's Distance
plt.figure()
plt.stem(np.arange(len(cooks_d)), cooks_d, markerfmt='o')
plt.axhline(4.0 / len(x_all), color='red', linestyle='--', label=f'Threshold 4/n = {4/len(x_all):.3f}')
plt.xlabel('Observation Index')
plt.ylabel("Cook's Distance")
plt.title("Cook's Distance by Observation Index")
plt.legend()
plt.show()"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: RESPONSIBLE DECISION WORKFLOW
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 5.4 Responsible Decision Workflow for Outliers and Leverage Points

A major hazard in data science is **unethical or improper outlier deletion**: pruning records simply because their deletion increases $R^2$ or lowers RMSE. Doing so creates an artificially optimistic evaluation that fails catastrophically when similar records appear in production.

Follow this 6-step engineering decision workflow:

1. **Verify the Data Integrity**: Inspect whether the record is a verified typo or sensor malfunction (e.g., a 10-bedroom house listed as 120 square feet, or a home price of \$0). If it is a confirmed data-entry error and cannot be corrected from primary sources, document and remove it.
2. **Understand the Underlying Phenomenon**: Determine whether the observation represents a genuine, legitimate rare event (e.g., a \$10M historic mansion on the waterfront). Genuine rare events belong to the real-world distribution and **must not be deleted**.
3. **Define Target Population & Operational Scope**: If your platform is explicitly scoped to value mass-market residential housing (\$100k to \$1.5M), then luxury estates above \$5M fall outside the operational domain. The proper response is to define an explicit scope filter at prediction time: *“This model only serves properties up to \$2M; higher-value properties are routed to manual appraisal.”*
4. **Evaluate Model Architecture Sensitivity**: If high-leverage points distort linear models, do not delete the data; switch to **robust regression architectures** (e.g., Huber Regressor, RANSAC, or Tree Ensembles like Random Forests) that naturally resist extreme leverage.
5. **Fit With and Without for Sensitivity Analysis**: Report performance with and without the points to understand their impact, but keep them in the holdout evaluation set.
6. **Thoroughly Document Any Transformation or Filtering**: Never perform silent filtering. Every data removal must be logged in data pipeline audits with exact rationale.

---

# Chapter 6: Heteroscedasticity and Nonlinear Error Patterns

### 6.1 Homoscedasticity vs. Heteroscedasticity

In classical linear regression, the Gauss-Markov theorem relies on the assumption of **homoscedasticity** (constant error variance):
$$\text{Var}(\epsilon_i \mid \mathbf{X}) = \sigma^2 \quad \forall i \in \{1, \dots, n\}$$
Under homoscedasticity, the uncertainty of our prediction is identical whether we are predicting a \$150,000 condominium or a \$900,000 suburban villa.

**Heteroscedasticity** occurs when error variance varies as a function of the predictors or the fitted value:
$$\text{Var}(\epsilon_i \mid \mathbf{X}) = \sigma_i^2 = \sigma^2 \cdot g(\mathbf{x}_i)$$
In real estate, heteroscedasticity is virtually universal: expensive luxury homes have much wider percentage and dollar dispersions than starter homes.

#### Statistical Consequences of Heteroscedasticity
1. **OLS Estimates Remain Unbiased**: Heteroscedasticity does *not* cause systematic bias in OLS coefficient estimates ($\mathbb{E}[\hat{\mathbf{w}}] = \mathbf{w}$).
2. **OLS Standard Errors Are Invalid**: The standard OLS covariance formula $\text{Var}(\hat{\mathbf{w}}) = s^2 (\mathbf{X}^T \mathbf{X})^{-1}$ is mathematically wrong. Standard errors are underestimated, yielding artificially narrow confidence intervals and falsely significant $p$-values.
3. **Loss of Efficiency**: OLS is no longer the Best Linear Unbiased Estimator (BLUE). Weighted Least Squares (WLS) achieves lower variance.
4. **Uncertainty Estimates Distorted**: A single global RMSE or confidence interval misrepresents risk across price tiers.

---

### 6.2 Statistical Hypothesis Testing: The Breusch–Pagan Test

The **Breusch–Pagan Test** formally tests whether error variance depends on the independent variables:
- **Null Hypothesis ($H_0$)**: Homoscedasticity ($\sigma_i^2 = \sigma^2$ is constant).
- **Alternative Hypothesis ($H_1$)**: Heteroscedasticity ($\sigma_i^2 = f(\mathbf{x}_i)$).

The test regresses squared residuals $e_i^2$ on the predictors $\mathbf{X}$ and tests the joint significance via Lagrange Multiplier (LM) or $F$-statistic.

> [!WARNING]
> **Practical vs. Statistical Significance**:
> In large datasets ($n > 2,000$), the Breusch–Pagan test will almost **always** return $p < 0.001$, rejecting homoscedasticity even when the variance shift is trivial. Conversely, in tiny datasets ($n = 25$), it may fail to reject $H_0$ despite severe heteroscedasticity. Always pair statistical tests with visual inspection of Residual-vs-Fitted plots!

Let us run the Breusch–Pagan test on our housing dataset and evaluate five distinct remediation strategies."""))

    # -------------------------------------------------------------------------
    # CODE CELL: BREUSCH-PAGAN TEST & REMEDIATION COMPARISON
    # -------------------------------------------------------------------------
    cells.append(("code", r"""import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

# Fit OLS model on training set using Statsmodels
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Add constant intercept for Statsmodels
X_train_sm = sm.add_constant(X_train_processed)
X_test_sm = sm.add_constant(X_test_processed)

ols_sm = sm.OLS(y_train, X_train_sm).fit()

# Compute Breusch-Pagan Test
bp_test = het_breuschpagan(ols_sm.resid, ols_sm.model.exog)
labels = ['LM Statistic', 'LM p-value', 'F-Statistic', 'F p-value']
bp_results = dict(zip(labels, bp_test))

print("Breusch-Pagan Test for Heteroscedasticity:")
print("=" * 60)
for k, v in bp_results.items():
    if 'p-value' in k:
        print(f"  {k:<15}: {v:.4e} {'(REJECT H0: Severe Heteroscedasticity)' if v < 0.01 else ''}")
    else:
        print(f"  {k:<15}: {v:,.2f}")
print("=" * 60)

# -------------------------------------------------------------------------
# Comparing Remediation Strategies
# -------------------------------------------------------------------------
# Strategy 1: Standard OLS (Point Predictions)
y_pred_ols = ols_sm.predict(X_test_sm)

# Strategy 2: OLS with Robust Standard Errors (HC3 - MacKinnon & White)
# Note: HC3 changes standard errors and p-values for inference, NOT point predictions!
ols_hc3 = sm.OLS(y_train, X_train_sm).fit(cov_type='HC3')
y_pred_hc3 = ols_hc3.predict(X_test_sm)

# Strategy 3: Target Transformation: Log(Price)
log_y_train = np.log(y_train)
ols_log = sm.OLS(log_y_train, X_train_sm).fit()
# Back-transform with simple exp (or Duan's smearing in advanced modeling)
y_pred_log = np.exp(ols_log.predict(X_test_sm))

# Strategy 4: Non-linear Tree Ensemble (Random Forest)
rf_bench = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf_bench.fit(X_train_processed, y_train)
y_pred_rf = rf_bench.predict(X_test_processed)

# Evaluate all 4 on holdout test set
remediation_metrics = [
    {
        'Strategy': '1. Standard OLS',
        'Test MAE': manual_mae(y_test, y_pred_ols),
        'Test RMSE': manual_rmse(y_test, y_pred_ols),
        'Test R^2': manual_r2(y_test, y_pred_ols),
        'Inference Validity': 'Invalid (SEs underestimated)'
    },
    {
        'Strategy': '2. OLS + HC3 Robust SEs',
        'Test MAE': manual_mae(y_test, y_pred_hc3),
        'Test RMSE': manual_rmse(y_test, y_pred_hc3),
        'Test R^2': manual_r2(y_test, y_pred_hc3),
        'Inference Validity': 'Valid asymptotic p-values & CIs'
    },
    {
        'Strategy': '3. Log-Transformed OLS',
        'Test MAE': manual_mae(y_test, y_pred_log),
        'Test RMSE': manual_rmse(y_test, y_pred_log),
        'Test R^2': manual_r2(y_test, y_pred_log),
        'Inference Validity': 'Stabilizes variance on log scale'
    },
    {
        'Strategy': '4. Random Forest Regressor',
        'Test MAE': manual_mae(y_test, y_pred_rf),
        'Test RMSE': manual_rmse(y_test, y_pred_rf),
        'Test R^2': manual_r2(y_test, y_pred_rf),
        'Inference Validity': 'Non-parametric; captures non-linearities'
    }
]

df_remediation = pd.DataFrame(remediation_metrics)
print("\nHoldout Test Performance Across Remediation Strategies:")
print("=" * 85)
display(df_remediation.style.format({
    'Test MAE': '${:,.2f}',
    'Test RMSE': '${:,.2f}',
    'Test R^2': '{:.4f}'
}))"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: INFERENCE VS PREDICTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 6.3 Crucial Principle: Statistical Inference vs. Point Predictive Accuracy

Examine the results of Strategy 1 (Standard OLS) and Strategy 2 (OLS + HC3 Robust Standard Errors) above:
- Notice that their **Test MAE**, **Test RMSE**, and **Test $R^2$** are **100% mathematically identical!**

Why?
> **Robust Standard Errors (HC0, HC1, HC2, HC3) do NOT alter the fitted coefficients $\hat{\mathbf{w}}$ or point predictions $\hat{y}$ by a single penny.**
>
> They modify only the estimated covariance matrix of the coefficients:
> $$\text{Var}_{\text{HC3}}(\hat{\mathbf{w}}) = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \text{diag}\left( \frac{e_i^2}{(1 - h_{ii})^2} \right) \mathbf{X} (\mathbf{X}^T \mathbf{X})^{-1}$$
>
> This corrects $p$-values and confidence intervals for econometric hypothesis testing, but provides zero improvement to point prediction accuracy.

If your objective is to improve point predictions under heteroscedasticity:
- Use **target transformations** (e.g., $\log(y)$),
- Use **Weighted Least Squares (WLS)**, or
- Use non-linear algorithms (**Random Forests, Gradient Boosting**) that adapt to local variance."""))

    return cells
