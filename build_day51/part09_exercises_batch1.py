"""
part09_exercises_batch1.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Section 48: 50 Original Practice Exercises (Batch 1: Exercises 1 to 25)
- Category 1: Ratios & Relative Features (Ex 1 to 8)
- Category 2: Mathematical Transformations (Ex 9 to 18)
- Category 3: Nonlinear Features (Ex 19 to 25)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 62: Batch 1 Header
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 48. 50 Original Practice Exercises (Batch 1: Exercises 1 to 25)

Every exercise follows the 9-part pedagogical architecture:
1. **Objective** | 2. **Problem** | 3. **Starter Code** | 4. **Hint** | 5. **Expected Output** | 6. **Complete Solution** | 7. **Explanation** | 8. **Common Mistake** | 9. **Professional Insight**
"""))

    # -------------------------------------------------------------------------
    # CELL 63: Exercises 1 to 8 (Ratios & Relative Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Category 1: Ratios & Relative Features (Exercises 1 to 8)

#### Exercise 1: Debt-to-Assets Solvency Ratio
* **Objective**: Compute debt-to-assets ratio bounded by an upper limit.
* **Problem**: Using columns `debt` and `account_balance`, compute $\text{debt\_to\_assets} = \frac{\text{debt}}{\text{account\_balance} + 500.0}$, clipped between 0 and 15.0.
* **Starter Code**:
  ```python
  # ex1_ratio = ...
  ```
* **Hint**: Use `safe_divide` with clipping bounds `(0.0, 15.0)`.
* **Expected Output**: A Series with no infinities, maximum value $\le 15.0$.
* **Common Mistake**: Forgetting the cash offset, leading to division by zero for unbanked clients.
* **Professional Insight**: Adding a liquid floor ($+500$) models baseline liquidation value in secured lending.

#### Exercise 2: Spend-to-Income Utilization Percentage
* **Objective**: Compute annualized spending percentage of income.
* **Problem**: Calculate what percentage of `annual_income` is consumed by `monthly_spend * 12.0`.
* **Expected Output**: A non-negative percentage bounded $[0, 300]\%$.
* **Common Mistake**: Multiplying monthly income by 12 instead of spend, corrupting the numerator.
* **Professional Insight**: Ratios exceeding 100% indicate active principal liquidation or debt expansion.

#### Exercise 3: Net Liquid Runway (Months of Solvency)
* **Objective**: Calculate how many months a customer can survive on liquid savings.
* **Problem**: Compute $\frac{\text{account\_balance}}{\max(\text{monthly\_spend}, 100.0)}$.
* **Expected Output**: Positive float representing months of liquid reserve.
* **Common Mistake**: Not enforcing a minimum spend floor, creating infinite runways for zero-spend months.
* **Professional Insight**: Central banks use a 3-month liquid buffer as the threshold for household vulnerability.

#### Exercise 4: Revolving-to-Installment Debt Composition
* **Objective**: Calculate the ratio of revolving debt to total debt exposure.
* **Problem**: Compute $\frac{\text{debt}}{\text{debt} + \text{loan\_amount} + 1.0}$.
* **Expected Output**: Ratio strictly bounded between 0.0 and 1.0.
* **Common Mistake**: Omitting the $+1.0$ smoothing factor when total debt is zero.
* **Professional Insight**: Revolving debt carries higher interest rates and indicates acute liquidity distress.

#### Exercise 5: Relative Income Gap Against State Benchmark
* **Objective**: Calculate percentage deviation from a regional median income benchmark ($55,000).
* **Problem**: Compute $\frac{\text{annual\_income} - 55000.0}{55000.0}$.
* **Expected Output**: Signed float centered around 0.0.
* **Common Mistake**: Dividing by the customer's income rather than the benchmark baseline.
* **Professional Insight**: Fixed benchmark normalizations preserve macroeconomic comparability.

#### Exercise 6: Support Call Frequency Rate
* **Objective**: Normalize support calls by account tenure.
* **Problem**: Compute annual support call frequency: $\frac{\text{support\_calls}}{\text{account\_age\_months} / 12.0}$.
* **Expected Output**: Annualized support call velocity.
* **Common Mistake**: Dividing directly by months without converting to annual scale, shrinking numbers by $12\times$.
* **Professional Insight**: Rate normalization removes the tenure accumulation bias.

#### Exercise 7: Average Transaction Value Proportion
* **Objective**: Measure what fraction of monthly spend a single transaction represents.
* **Problem**: Compute $\frac{\text{avg\_transaction\_value}}{\text{monthly\_spend} + 1.0}$.
* **Expected Output**: Ratio between 0.0 and 1.0.
* **Common Mistake**: Inverting the ratio, producing numbers $> 1.0$.
* **Professional Insight**: High ratios indicate lumpy, high-risk single-ticket transactions.

#### Exercise 8: Relative Credit Score Headroom
* **Objective**: Measure distance from minimum credit score (300) as a fraction of total range (550).
* **Problem**: Compute $\frac{\text{credit\_score} - 300.0}{550.0}$.
* **Expected Output**: Float bounded in $[0.0, 1.0]$.
* **Common Mistake**: Dividing by 850 instead of the range span (550).
* **Professional Insight**: Min-max normalization anchored to regulatory bounds ensures fixed interpretation.
"""))

    # -------------------------------------------------------------------------
    # CELL 64: Solutions for Exercises 1 to 8
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Solutions for Practice Exercises 1 to 8 (Ratios & Relative Features)
print("Executing Solutions for Exercises 1 to 8...")

# Ex 1: Debt to Assets
ex1_sol = safe_divide(df_master['debt'], df_master['account_balance'] + 500.0, clip_bounds=(0.0, 15.0))

# Ex 2: Spend to Income Percentage
ex2_sol = safe_divide(df_master['monthly_spend'] * 12.0, df_master['annual_income'], clip_bounds=(0.0, 3.0)) * 100.0

# Ex 3: Net Liquid Runway (Months)
ex3_sol = safe_divide(df_master['account_balance'], np.maximum(df_master['monthly_spend'], 100.0), clip_bounds=(0.0, 60.0))

# Ex 4: Revolving Debt Share
ex4_sol = safe_divide(df_master['debt'], df_master['debt'] + df_master['loan_amount'] + 1.0, clip_bounds=(0.0, 1.0))

# Ex 5: Relative Income Gap
ex5_sol = (df_master['annual_income'] - 55000.0) / 55000.0

# Ex 6: Annual Support Call Velocity
ex6_sol = safe_divide(df_master['support_calls'], df_master['account_age_months'] / 12.0, clip_bounds=(0.0, 50.0))

# Ex 7: Transaction Basket Share
ex7_sol = safe_divide(df_master['avg_transaction_value'], df_master['monthly_spend'] + 1.0, clip_bounds=(0.0, 1.0))

# Ex 8: Credit Score Headroom
ex8_sol = np.clip((df_master['credit_score'] - 300.0) / 550.0, 0.0, 1.0)

print(f"Ex 1-8 Complete. Ex 1 Mean: {ex1_sol.mean():.3f}, Ex 2 Mean: {ex2_sol.mean():.1f}%, Ex 8 Mean: {ex8_sol.mean():.3f}")
"""))

    # -------------------------------------------------------------------------
    # CELL 65: Exercises 9 to 18 (Mathematical Transformations)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Category 2: Mathematical Transformations (Exercises 9 to 18)

#### Exercise 9: Log1p Transformation on Annual Income
* **Objective**: Compress income using natural log with zero safeguard.
* **Problem**: Apply `np.log1p` to `annual_income`.
* **Common Mistake**: Using `np.log` directly which crashes on zeros or negatives.
* **Professional Insight**: Linearizes multiplicative returns in wage bargaining.

#### Exercise 10: Square Root Transformation on Transaction Volume
* **Objective**: Stabilize Poisson count variance.
* **Problem**: Apply `np.sqrt` to `num_transactions`.
* **Common Mistake**: Applying square root without non-negative clipping.
* **Professional Insight**: Known as the Anscombe transform for Poisson counts.

#### Exercise 11: Inverse Log Transformation (Exponential Recovery)
* **Objective**: Recover original scale from log scale.
* **Problem**: Invert $\ln(1+x)$ using `np.expm1`.
* **Common Mistake**: Using `np.exp` instead of `expm1`, introducing a systematic $+1$ bias.

#### Exercise 12: Reciprocal Transformation of Tenure
* **Objective**: Create new-customer hazard factor: $\frac{1}{\text{account\_age\_months} + 1.0}$.
* **Common Mistake**: Forgetting $+1.0$ causing division by zero for new accounts.
* **Professional Insight**: Captures the reality that account churn spikes in the first 90 days.

#### Exercise 13: Cube Root Transformation on Account Balance
* **Objective**: Compress balances symmetrically without dropping zeros.
* **Problem**: Apply `np.cbrt` to `account_balance`.
* **Professional Insight**: Unlike square roots, cube root naturally handles zero and negative numbers.

#### Exercise 14: Log-Odds / Logit Transformation on Discount Rate
* **Objective**: Map probability/rate bounded in $(0, 1)$ to $(-\infty, \infty)$.
* **Problem**: Compute $\ln(\frac{p + 0.01}{1 - p + 0.01})$ where $p = \text{discount\_rate}$.
* **Common Mistake**: Not clipping $p$ away from 0 and 1, producing infinities.

#### Exercise 15: Softplus Transformation on Cash Buffer
* **Objective**: Compute smooth non-negative rectification $\ln(1 + e^x)$ on cash flow.
* **Problem**: Apply softplus to `(annual_income / 12) - monthly_spend`.
* **Professional Insight**: Softplus provides smooth derivatives for neural networks without hard ReLU kinks.

#### Exercise 16: Quadratic Centered Transformation on Age
* **Objective**: Measure squared distance from peak career earning age (45).
* **Problem**: Compute $\left(\frac{\text{age} - 45.0}{10.0}\right)^2$.
* **Professional Insight**: Creates a symmetric U-shaped risk curve centered at career peak.

#### Exercise 17: Hyperbolic Tangent S-Curve on Debt Ratio
* **Objective**: Compress an unbounded ratio into $[-1, 1]$.
* **Problem**: Apply `np.tanh(dti - 1.0)`.
* **Professional Insight**: Caps the influence of extreme multi-million dollar corporate debt outliers.

#### Exercise 18: Sigmoid Logistic Mapping of Credit Stress
* **Objective**: Transform linear credit gap into default probability prior: $\frac{1}{1 + e^{-(650 - S)/50}}$.
* **Professional Insight**: Directly models credit bureau hazard curves.
"""))

    # -------------------------------------------------------------------------
    # CELL 66: Solutions for Exercises 9 to 18
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Solutions for Practice Exercises 9 to 18 (Mathematical Transformations)
print("Executing Solutions for Exercises 9 to 18...")

# Ex 9: Log1p Income
ex9_sol = np.log1p(np.maximum(df_master['annual_income'], 0.0))

# Ex 10: Sqrt Transactions
ex10_sol = np.sqrt(np.maximum(df_master['num_transactions'], 0.0))

# Ex 11: Expm1 Recovery
ex11_sol = np.expm1(ex9_sol)

# Ex 12: Reciprocal Tenure Hazard
ex12_sol = 1.0 / (df_master['account_age_months'] + 1.0)

# Ex 13: Cube Root Balance
ex13_sol = np.cbrt(df_master['account_balance'])

# Ex 14: Logit of Discount Rate
disc_p = np.clip(df_master['discount_rate'], 0.001, 0.999)
ex14_sol = np.log(disc_p / (1.0 - disc_p))

# Ex 15: Softplus on Net Monthly Flow
net_monthly = (df_master['annual_income'] / 12.0) - df_master['monthly_spend']
ex15_sol = np.log1p(np.exp(np.clip(net_monthly / 1000.0, -20.0, 20.0)))

# Ex 16: Centered Age Parabola
ex16_sol = ((df_master['age'] - 45.0) / 10.0) ** 2

# Ex 17: Tanh Debt Ratio S-Curve
dti_temp = safe_divide(df_master['debt'], df_master['annual_income'], clip_bounds=(0.0, 10.0))
ex17_sol = np.tanh(dti_temp - 1.0)

# Ex 18: Sigmoid Credit Stress
ex18_sol = 1.0 / (1.0 + np.exp(-np.clip((650.0 - df_master['credit_score']) / 50.0, -15.0, 15.0)))

print(f"Ex 9-18 Complete. Ex 9 Mean: {ex9_sol.mean():.2f}, Ex 16 Mean: {ex16_sol.mean():.2f}, Ex 18 Mean: {ex18_sol.mean():.3f}")
"""))

    # -------------------------------------------------------------------------
    # CELL 67: Exercises 19 to 25 (Nonlinear Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Category 3: Nonlinear Features (Exercises 19 to 25)

#### Exercise 19: Exponential Delinquency Hazard Multiplier
* **Objective**: Compute compounding default hazard from late payments: $2^{\text{late\_payments}} - 1$.
* **Professional Insight**: Delinquencies compound geometrically, not additively.

#### Exercise 20: Piecewise Linear Credit Risk Knot (Spline)
* **Objective**: Create a hinged hinge feature activating only for subprime scores: $\max(0, 620 - \text{credit\_score})$.
* **Professional Insight**: Allows linear models to fit a change-in-slope at $FICO = 620$.

#### Exercise 21: High-Spend Threshold Exceedance (Excess Spend)
* **Objective**: Compute dollar amount exceeding 80% of monthly income: $\max(0, \text{monthly\_spend} - 0.8 \times \text{monthly\_income})$.
* **Professional Insight**: Captures acute over-extension as a non-negative rectifying feature.

#### Exercise 22: Log-Ratio Interaction (Elasticity)
* **Objective**: Compute $\ln(1 + \text{debt}) - \ln(1 + \text{income})$.
* **Professional Insight**: Mathematically equivalent to $\ln\left(\frac{1+\text{debt}}{1+\text{income}}\right)$, linearizing scale differences.

#### Exercise 23: Harmonic Mean of Normal Scores
* **Objective**: Compute harmonic mean between credit score rank and income rank.
* **Professional Insight**: Harmonic means heavily penalize if either score is low.

#### Exercise 24: Radial Basis Function (RBF) Kernel Distance to Prime
* **Objective**: Compute Gaussian similarity to prime credit: $\exp\left(-\frac{(\text{credit\_score} - 750)^2}{2 \times 50^2}\right)$.
* **Professional Insight**: Projects credit score into local radial neighborhood similarity.

#### Exercise 25: Power-Law Friction Factor
* **Objective**: Compute $\text{support\_calls}^{1.5} \times \text{complaints}^2$.
* **Professional Insight**: Nonlinear friction index capturing disproportionate dissatisfaction.
"""))

    # -------------------------------------------------------------------------
    # CELL 68: Solutions for Exercises 19 to 25
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Solutions for Practice Exercises 19 to 25 (Nonlinear Features)
print("Executing Solutions for Exercises 19 to 25...")

# Ex 19: Exponential Delinquency Multiplier
ex19_sol = (2.0 ** np.clip(df_master['late_payments'], 0, 10)) - 1.0

# Ex 20: Hinge Knot at FICO 620
ex20_sol = np.maximum(0.0, 620.0 - df_master['credit_score'])

# Ex 21: Excess Spend Hinge
ex21_sol = np.maximum(0.0, df_master['monthly_spend'] - (0.80 * df_master['monthly_income']))

# Ex 22: Log-Ratio Difference
ex22_sol = np.log1p(df_master['debt']) - np.log1p(df_master['annual_income'])

# Ex 23: Harmonic Mean of Percentile Ranks
r_inc = df_master['annual_income'].rank(pct=True).clip(0.01, 1.0)
r_cs = df_master['credit_score'].rank(pct=True).clip(0.01, 1.0)
ex23_sol = 2.0 / ((1.0 / r_inc) + (1.0 / r_cs))

# Ex 24: Gaussian RBF Proximity to 750
ex24_sol = np.exp(-((df_master['credit_score'] - 750.0) ** 2) / (2.0 * (50.0 ** 2)))

# Ex 25: Power Law Friction Index
ex25_sol = (df_master['support_calls'] ** 1.5) * (df_master['complaints'] ** 2.0)

print(f"Ex 19-25 Complete. Ex 19 Mean: {ex19_sol.mean():.2f}, Ex 20 Mean: {ex20_sol.mean():.2f}, Ex 24 Mean: {ex24_sol.mean():.3f}")
"""))

    return cells
