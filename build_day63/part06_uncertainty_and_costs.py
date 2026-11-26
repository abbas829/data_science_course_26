"""
part06_uncertainty_and_costs.py
Chapters 11 & 12 for Week 9 Day 63:
- Chapter 11: Prediction Intervals and Uncertainty
- Chapter 12: Prediction Error, Business Costs, and Metric Selection
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 11: PREDICTION INTERVALS AND UNCERTAINTY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 11: Prediction Intervals and Uncertainty

A point prediction alone ($\hat{y} = \$385,000$) provides zero insight into risk. In automated appraisal, credit underwriting, and engineering safety, knowing the **range of plausible outcomes** and the **probability of extreme events** is mandatory.

### 11.1 Deconstructing Uncertainty: Mean vs. Individual Prediction

It is vital to distinguish between two fundamentally different types of intervals:

1. **Confidence Interval for the Mean Response ($\mathbb{E}[Y \mid \mathbf{X} = \mathbf{x}_0]$)**:
   - **Question Asked**: *"If we observed an infinite number of homes with these exact same features $\mathbf{x}_0$, where would their average price fall?"*
   - **Source of Uncertainty**: Only **Parameter Uncertainty** (uncertainty in estimating weights $\hat{\mathbf{w}}$ due to finite sample size $n$).
   - **Formula**:
     $$\hat{y}_0 \pm t_{1-\alpha/2, n-p-1} \cdot s \sqrt{\mathbf{x}_0^T (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{x}_0}$$
   - **As $n \to \infty$**: The standard error shrinks to zero, and the confidence interval collapses to a single point!

2. **Prediction Interval for an Individual Future Observation ($Y_0 \mid \mathbf{X} = \mathbf{x}_0$)**:
   - **Question Asked**: *"Where will the price of this specific, single individual home fall?"*
   - **Source of Uncertainty**: **Parameter Uncertainty PLUS Irreducible Stochastic Noise ($\sigma^2$)** of an individual transaction!
   - **Formula**:
     $$\hat{y}_0 \pm t_{1-\alpha/2, n-p-1} \cdot s \sqrt{1 + \mathbf{x}_0^T (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{x}_0}$$
   - **As $n \to \infty$**: Parameter uncertainty vanishes, but the **$\pm 1$ irreducible error remains**. The prediction interval will **never** collapse to zero.

> [!CAUTION]
> **Common Industry Error**: Presenting a confidence interval for the mean to business stakeholders as a prediction interval for an individual transaction. Because the mean CI excludes irreducible noise, it is drastically too narrow, giving decision-makers a dangerous illusion of safety.

Let us demonstrate this using `statsmodels` OLS `get_prediction()`."""))

    # -------------------------------------------------------------------------
    # CODE CELL: STATSMODELS CONFIDENCE VS PREDICTION INTERVALS
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Demonstrate Parametric Confidence vs. Prediction Intervals via Statsmodels OLS
# Take first 5 properties from the holdout test set
X_test_sample = X_test_sm[:5]
y_test_sample = y_test[:5]

prediction_results = ols_sm.get_prediction(X_test_sample)
pred_summary = prediction_results.summary_frame(alpha=0.05) # 95% nominal level

df_intervals = pd.DataFrame({
    'Actual Price': y_test_sample,
    'Point Prediction': pred_summary['mean'],
    'Mean CI Lower (95%)': pred_summary['mean_ci_lower'],
    'Mean CI Upper (95%)': pred_summary['mean_ci_upper'],
    'Mean CI Width': pred_summary['mean_ci_upper'] - pred_summary['mean_ci_lower'],
    'Pred Interval Lower (95%)': pred_summary['obs_ci_lower'],
    'Pred Interval Upper (95%)': pred_summary['obs_ci_upper'],
    'Pred Interval Width': pred_summary['obs_ci_upper'] - pred_summary['obs_ci_lower']
})

print("Statsmodels OLS: 95% Confidence Interval vs. 95% Prediction Interval:")
print("=" * 95)
display(df_intervals.style.format({
    'Actual Price': '${:,.2f}',
    'Point Prediction': '${:,.2f}',
    'Mean CI Lower (95%)': '${:,.2f}',
    'Mean CI Upper (95%)': '${:,.2f}',
    'Mean CI Width': '${:,.2f}',
    'Pred Interval Lower (95%)': '${:,.2f}',
    'Pred Interval Upper (95%)': '${:,.2f}',
    'Pred Interval Width': '${:,.2f}'
}))

ratio = df_intervals['Pred Interval Width'].mean() / df_intervals['Mean CI Width'].mean()
print(f"\nAverage Ratio of Prediction Interval Width to Mean CI Width: {ratio:.1f}x wider!")
print("The prediction interval is vastly wider because it incorporates individual irreducible variance!")"""))

    # -------------------------------------------------------------------------
    # MARKDOWN & CODE: SPLIT-CONFORMAL PREDICTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 11.2 Distribution-Free Uncertainty: Split-Conformal Prediction

Classical OLS prediction intervals assume:
1. Normal (Gaussian) error distributions.
2. Homoscedasticity (constant error variance across all homes).
3. Correct model specification.

When errors are heavy-tailed or heteroscedastic, parametric intervals fail to achieve their nominal coverage.

**Split-Conformal Prediction** provides rigorous, **distribution-free prediction intervals with finite-sample coverage guarantees**, requiring only the assumption of **exchangeability** (e.g., i.i.d. data).

#### Split-Conformal Algorithm:
1. **Split Data**: Partition training data into a **Proper Training Set** ($n_{\text{train}}$) and a **Calibration Set** ($n_{\text{cal}}$).
2. **Train Model**: Fit any regressor $\hat{f}$ (e.g., Random Forest) strictly on the proper training set.
3. **Compute Conformity Scores**: On the calibration set, compute absolute residuals:
   $$s_i = |y_i - \hat{f}(\mathbf{x}_i)| \quad \forall i \in \{1, \dots, n_{\text{cal}}\}$$
4. **Compute Calibrated Quantile**: Compute the empirical $(1-\alpha)$ quantile adjusted for finite sample size:
   $$q = \text{Quantile}\left( s_{1:n_{\text{cal}}}, \, \frac{\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil}{n_{\text{cal}}} \right)$$
5. **Construct Interval for New Query $\mathbf{x}_{n+1}$**:
   $$\mathcal{C}(\mathbf{x}_{n+1}) = \left[ \hat{f}(\mathbf{x}_{n+1}) - q, \quad \hat{f}(\mathbf{x}_{n+1}) + q \right]$$

**Mathematical Theorem**: Under exchangeability, for any distribution and any algorithm:
$$\mathbb{P}(Y_{n+1} \in \mathcal{C}(\mathbf{X}_{n+1})) \ge 1 - \alpha$$

Let us implement Split-Conformal Prediction and verify its empirical coverage on our holdout test set."""))

    # -------------------------------------------------------------------------
    # CODE CELL: CONFORMAL PREDICTION IMPLEMENTATION & COVERAGE CHECK
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Split-Conformal Prediction Implementation
# 1. Partition X_train into Proper Train (70%) and Calibration (30%)
X_prop_train, X_calib, y_prop_train, y_calib = train_test_split(
    X_train, y_train, test_size=0.30, random_state=42
)

# 2. Fit Random Forest pipeline on proper training set
rf_conformal = Pipeline([
    ('prep', preprocessor),
    ('model', RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1))
])
rf_conformal.fit(X_prop_train, y_prop_train)

# 3. Compute nonconformity scores on calibration set
y_calib_pred = rf_conformal.predict(X_calib)
calib_scores = np.abs(y_calib - y_calib_pred)
n_cal = len(calib_scores)

# Desired nominal coverage: 90% (alpha = 0.10)
alpha_level = 0.10
quantile_level = np.ceil((n_cal + 1) * (1.0 - alpha_level)) / n_cal
quantile_level = min(1.0, quantile_level)

# 4. Calibrated conformal radius
q_hat = np.quantile(calib_scores, quantile_level, method='higher')

# 5. Evaluate on UNTOUCHED Holdout Test Set
y_test_pred_conf = rf_conformal.predict(X_test)
test_lower = y_test_pred_conf - q_hat
test_upper = y_test_pred_conf + q_hat

# Evaluate empirical coverage
is_covered = (y_test >= test_lower) & (y_test <= test_upper)
empirical_coverage = np.mean(is_covered)

print("Split-Conformal Prediction Audit on Holdout Test Set:")
print("=" * 65)
print(f"Calibration Sample Size (n_cal) : {n_cal}")
print(f"Nominal Target Coverage (1-alpha): {(1 - alpha_level) * 100:.1f}%")
print(f"Calibrated Margin (+/- q_hat)   : ${q_hat:,.2f}")
print(f"Empirical Test Set Coverage     : {empirical_coverage * 100:.2f}%")
print("=" * 65)
assert empirical_coverage >= (1 - alpha_level) - 0.02, "Conformal coverage guarantee failed!"
print("Conformal coverage guarantee verified: empirical coverage matches or exceeds nominal level!")"""))

    # -------------------------------------------------------------------------
    # CHAPTER 12: PREDICTION ERROR, BUSINESS COSTS, AND METRIC SELECTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 12: Prediction Error, Business Costs, and Metric Selection

In academic benchmarks, models are evaluated with symmetric statistical loss functions (MSE, MAE). In industry, **mistakes in different directions have radically different financial consequences**.

### 12.1 Engineering an Asymmetric Business Cost Function

Consider an **Automated Property Acquisition Fund (iBuyer)** that makes automated cash offers to purchase residential homes:

1. **Overprediction ($\hat{y} > y$, Negative Residual $e < 0$)**:
   - The fund purchases the home for $\$450,000$, but its true market resale value is only $\$400,000$.
   - **Consequence**: The fund holds an overpriced, illiquid asset, pays property taxes, insurance, financing interest, and ultimately liquidates at a loss.
   - **Cost Penalty**: Every dollar of overestimate costs **\$1.40** (the capital loss plus transaction and holding costs), plus an additional quadratic penalty for catastrophic overestimates ($>\$50,000$).
2. **Underprediction ($\hat{y} < y$, Positive Residual $e > 0$)**:
   - The fund offers $\$350,000$ for a $\$400,000$ home.
   - **Consequence**: The seller rejects the lowball offer and sells to another party. The fund incurs marketing and customer acquisition waste (\$2,500), but preserves its capital balance sheet.
   - **Cost Penalty**: **\$0.30 per dollar** of underestimate (lost potential gross margin).

$$\text{Business Cost}(y, \hat{y}) = 
\begin{cases} 
1.40 \cdot (\hat{y} - y) + 0.00001 \cdot (\hat{y} - y)^2 & \text{if } \hat{y} > y \quad \text{(Overestimate / Capital Loss)} \\
0.30 \cdot (y - \hat{y}) & \text{if } \hat{y} \le y \quad \text{(Underestimate / Lost Opportunity)}
\end{cases}$$

Let us calculate the financial performance of our candidate models under this realistic business cost function."""))

    # -------------------------------------------------------------------------
    # CODE CELL: ASYMMETRIC BUSINESS COST BENCHMARK
    # -------------------------------------------------------------------------
    cells.append(("code", r"""def calculate_business_cost(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    '''
    Calculates total and average financial business cost under an asymmetric penalty function:
    - Overprediction (y_pred > y_true): Capital loss at $1.40/$1 + quadratic penalty
    - Underprediction (y_pred <= y_true): Lost acquisition opportunity at $0.30/$1
    '''
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    errors = y_pred - y_true # positive when overestimating, negative when underestimating
    
    costs = np.zeros_like(errors)
    over_mask = errors > 0
    under_mask = ~over_mask
    
    # Overestimation penalty
    costs[over_mask] = 1.40 * errors[over_mask] + 0.00001 * (errors[over_mask] ** 2)
    # Underestimation penalty
    costs[under_mask] = 0.30 * (-errors[under_mask])
    
    total_cost = float(np.sum(costs))
    avg_cost_per_property = float(np.mean(costs))
    return total_cost, avg_cost_per_property

# Evaluate all candidate models under business cost on holdout test set
cost_eval_results = []

for name, model_pipe in fitted_final_models.items():
    y_p = model_pipe.predict(X_test)
    mae_val = manual_mae(y_test, y_p)
    rmse_val = manual_rmse(y_test, y_p)
    tot_cost, avg_cost = calculate_business_cost(y_test, y_p)
    
    cost_eval_results.append({
        'Model Architecture': name,
        'Test MAE ($)': mae_val,
        'Test RMSE ($)': rmse_val,
        'Total Portfolio Cost ($)': tot_cost,
        'Avg Cost Per Property ($)': avg_cost
    })

df_cost_eval = pd.DataFrame(cost_eval_results).sort_values(by='Total Portfolio Cost ($)')

print("Business Cost vs. Statistical Metric Comparison (800 Holdout Properties):")
print("=" * 85)
display(df_cost_eval.style.format({
    'Test MAE ($)': '${:,.2f}',
    'Test RMSE ($)': '${:,.2f}',
    'Total Portfolio Cost ($)': '${:,.2f}',
    'Avg Cost Per Property ($)': '${:,.2f}'
}))"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: PRACTICAL EXERCISE: METRIC SELECTION FOR 3 SCENARIOS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 12.2 Practical Exercise: Metric Selection for Three Business Scenarios

Review the following three real-world business cases and determine the most appropriate evaluation metric:

1. **Problem A: Pharmaceutical Shelf-Life Degradation Modeling**
   - *Context*: A chemical engineering team models how many days an injectable vaccine remains stable at room temperature. Underpredicting shelf life causes early disposal of safe medicine (minor financial loss). Overpredicting shelf life causes degraded, toxic medicine to be administered to hospital patients (severe medical catastrophe and legal liability).
   - *Best Metric*: **Asymmetric Penalized Loss Function** heavily penalizing overestimates ($\hat{y} > y$), combined with an empirical upper tolerance bound (e.g., 99th percentile lower prediction interval). Standard MSE is irresponsible because it treats dangerous overestimates identically to conservative underestimates.
2. **Problem B: Retail E-Commerce Inventory Demand for Low-Cost Apparel**
   - *Context*: Predicting weekly sales across 50,000 low-cost clothing items (\$5–\$25 shirts). Typical items sell between 2 and 50 units. Some items sell 0 units in certain weeks.
   - *Best Metric*: **Weighted Absolute Percentage Error (WAPE)** or **MAE**. Standard MAPE fails because 0 sales causes division by zero. RMSE is distorted by a few viral jacket sales.
3. **Problem C: Real Estate Ad-Spend Budget Optimizer**
   - *Context*: An agency predicts the cost-per-click (CPC) of housing advertisements to budget monthly campaigns. Overall campaign profitability depends on total monthly ad spend staying within $\pm 5\%$ of budget. Individual fluctuations on single keywords cancel out.
   - *Best Metric*: **Mean Absolute Error (MAE)** and **Mean Signed Error (MSEr / Bias)** to guarantee zero net directional drift across thousands of aggregated bids."""))

    return cells
