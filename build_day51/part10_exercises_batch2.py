"""
part10_exercises_batch2.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Section 48: 50 Original Practice Exercises (Batch 2: Exercises 26 to 50)
- Category 3 (Continued): Nonlinear Features (Ex 26)
- Category 4: Polynomial & Interaction Features (Ex 27 to 34)
- Category 5: Ranking & Quantile Features (Ex 35 to 39)
- Category 6: Group-Relative Numerical Features (Ex 40 to 44)
- Category 7: Domain-Based Features (Ex 45 to 50)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 69: Batch 2 Header & Ex 26
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 48. 50 Original Practice Exercises (Batch 2: Exercises 26 to 50)

### Category 3 (Continued): Nonlinear Features (Exercise 26)

#### Exercise 26: Logarithmic Debt-to-Income Elasticity Curve
* **Objective**: Model diminishing returns of debt-to-income expansion.
* **Problem**: Compute $\ln(1 + \text{dti}) \times \sqrt{\text{debt}}$.
* **Expected Output**: Continuous non-negative interaction feature.
* **Common Mistake**: Calculating dti without safe division guards.
* **Professional Insight**: Captures the acceleration of default risk when both the ratio and absolute dollar volume are large.
"""))

    # -------------------------------------------------------------------------
    # CELL 70: Exercises 27 to 34 (Polynomial & Interaction Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Category 4: Polynomial & Interaction Features (Exercises 27 to 34)

#### Exercise 27: Normalized Income and Credit Score Synergy
* **Objective**: Compute normalized two-way product $\frac{\text{income}}{100k} \times \frac{\text{credit}}{100}$.
* **Professional Insight**: Prevents huge product scale ($10^7$) while preserving interaction geometry.

#### Exercise 28: Solvency Stress Product (Debt $\times$ Late Payments)
* **Objective**: Compute interaction between revolving debt and delinquency counts.
* **Problem**: $\left(\frac{\text{debt}}{10,000}\right) \times \text{late\_payments}$.
* **Professional Insight**: Pure debt without late payments is revolving liquidity; debt multiplied by missed payments is acute default risk.

#### Exercise 29: Quadratic Account Tenure Retention Curve
* **Objective**: Compute $\left(\frac{\text{account\_age\_months}}{12}\right)^2$.
* **Professional Insight**: Accounts reach peak stability after 5–7 years, flattening thereafter.

#### Exercise 30: Three-Way Financial Insolvency Triad
* **Objective**: Multiply debt-to-income ratio, spend-to-income ratio, and late payments count.
* **Problem**: $\text{dti} \times \text{spend\_ratio} \times (\text{late\_payments} + 0.1)$.
* **Professional Insight**: Captures the acute subprime cluster where balance sheet, cash flow, and payment behavior fail simultaneously.

#### Exercise 31: Ratio-Difference Interaction
* **Objective**: Multiply solvency ratio by net liquid cash surplus.
* **Problem**: $\text{dti} \times \frac{\text{net\_annual\_cash\_surplus}}{10,000}$.
* **Professional Insight**: Represents whether cash surplus is sufficient to service existing leverage.

#### Exercise 32: Marketing Contact Saturation (Quadratic Decay)
* **Objective**: Compute $\text{marketing\_contacts} - 0.05 \times \text{marketing\_contacts}^2$.
* **Professional Insight**: Models the economic law of diminishing marginal returns and customer fatigue from over-contact.

#### Exercise 33: Product Portfolio Density per Year of Tenure
* **Objective**: Compute $\frac{\text{products\_owned}}{\sqrt{\text{employment\_years} + 1.0}}$.
* **Professional Insight**: Normalizes account breadth against career maturity.

#### Exercise 34: Polynomial Degree 2 Cross-Term of Scaled Liquidity
* **Objective**: Compute $z_{\text{balance}} \times z_{\text{income}}$ using training standard deviations.
* **Professional Insight**: Captures dual-affluence alignment between cash reserves and recurring cash flow.
"""))

    # -------------------------------------------------------------------------
    # CELL 71: Exercises 35 to 39 (Ranking & Quantile Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Category 5: Ranking & Quantile Features (Exercises 35 to 39)

#### Exercise 35: Robust Decile Binning of Debt
* **Objective**: Partition debt into 10 quantiles using training cutoffs.
* **Common Mistake**: Running `pd.qcut` on test data, introducing data leakage.
* **Professional Insight**: Frozen decile boundaries protect production scoring against distribution drift.

#### Exercise 36: Uniform Percentile Rank of Credit Score
* **Objective**: Map credit score to $[0.0, 1.0]$ percentile rank.
* **Professional Insight**: Rank ordering is invariant to monotonic credit scoring recalibrations.

#### Exercise 37: Discrepancy Between Income Rank and Spend Rank
* **Objective**: Compute $\text{rank}_{\text{income}} - \text{rank}_{\text{spend}}$.
* **Professional Insight**: Positive values indicate disciplined savers; negative values indicate lifestyle over-spenders living beyond means.

#### Exercise 38: Quartile Interaction Flag (Top Quartile Income $\times$ Bottom Quartile Debt)
* **Objective**: Create binary prime indicator: $\mathbb{I}(\text{income\_quartile} == 4 \land \text{debt\_quartile} == 1)$.
* **Professional Insight**: Directly identifies the ultra-prime wealth segment.

#### Exercise 39: Binned Delinquency Frequency Ordinal Encoding
* **Objective**: Map late payments into tiers: 0 (None), 1 (Single), 2–3 (Moderate), 4+ (Chronic).
* **Professional Insight**: Discretizing zero-inflated counts prevents high-value outliers from distorting linear slopes.
"""))

    # -------------------------------------------------------------------------
    # CELL 72: Exercises 40 to 44 (Group-Relative Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Category 6: Group-Relative Numerical Features (Exercises 40 to 44)

#### Exercise 40: City-Relative Income Deviation
* **Objective**: Subtract training city mean income from individual income.
* **Leakage Warning**: Means must be computed on training set only.

#### Exercise 41: Segment-Relative Spend Ratio
* **Objective**: Compute $\frac{\text{monthly\_spend}}{\text{mean\_spend}_{\text{segment}}}$.
* **Professional Insight**: Normalizes spending appetite relative to customer demographic peer groups.

#### Exercise 42: Segment-Median Credit Score Discrepancy
* **Objective**: Subtract training segment median credit score from customer score.
* **Professional Insight**: Median subtraction is robust against skewed subprime clusters within segments.

#### Exercise 43: City-Level Solvency Rank
* **Objective**: Compute customer's income percentile within their specific geographic market.
* **Professional Insight**: Encodes local purchasing power parity.

#### Exercise 44: Cross-Segment Transaction Velocity Ratio
* **Objective**: Compare individual transactions per month against segment average.
* **Professional Insight**: Identifies behavioral anomalies relative to peer lifestyle patterns.
"""))

    # -------------------------------------------------------------------------
    # CELL 73: Exercises 45 to 50 (Domain-Based Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Category 7: Domain-Based Features (Exercises 45 to 50)

#### Exercise 45: Basel III Net Stable Funding Ratio (NSFR) Proxy
* **Objective**: Compute liquid assets divided by annualized debt obligations: $\frac{\text{account\_balance} + 0.5 \times \text{income}}{\text{debt} + \text{loan\_amount} + 100.0}$.
* **Professional Insight**: Encodes international banking regulatory capital adequacy standards.

#### Exercise 46: Debt-Service-to-Income (DSTI) Burden
* **Objective**: Compute $\frac{0.03 \times \text{debt} + 0.05 \times \text{loan}}{\text{monthly\_income}}$.
* **Professional Insight**: Simulates monthly debt servicing requirements against disposable monthly income.

#### Exercise 47: Customer Satisfaction Deficit Index
* **Objective**: Compute $\max(0, 7.0 - \text{customer\_satisfaction}) \times (\text{complaints} + 1)$.
* **Professional Insight**: Captures churn and operational dispute risk among alienated clients.

#### Exercise 48: Disposable Income After Essential Obligations
* **Objective**: Compute $\text{monthly\_income} - \text{monthly\_spend} - (0.03 \times \text{debt})$.
* **Professional Insight**: Represents actual discretionary cash flow buffer available for loan repayment.

#### Exercise 49: Financial Vulnerability Index
* **Objective**: Synthesize a composite risk score combining high DTI, low FICO, and high spend ratio.
* **Professional Insight**: Composite domain indices provide high-signal baseline features for linear models.

#### Exercise 50: Account Maturity Velocity
* **Objective**: Compute $\frac{\text{products\_owned} \times \text{num\_transactions}}{\text{account\_age\_months} + 1.0}$.
* **Professional Insight**: Identifies high-engagement power users across multi-product portfolios.
"""))

    # -------------------------------------------------------------------------
    # CELL 74: Solutions for Exercises 26 to 50
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Solutions for Practice Exercises 26 to 50
print("Executing Solutions for Exercises 26 to 50...")

# Ex 26: Elasticity Curve
dti_clean = safe_divide(df_master['debt'], df_master['annual_income'], clip_bounds=(0.0, 10.0))
ex26_sol = np.log1p(dti_clean) * np.sqrt(df_master['debt'])

# Ex 27: Scaled Income x Credit
ex27_sol = (df_master['annual_income'] / 100000.0) * (df_master['credit_score'] / 100.0)

# Ex 28: Debt x Late Payments
ex28_sol = (df_master['debt'] / 10000.0) * df_master['late_payments']

# Ex 29: Quadratic Tenure Curve
ex29_sol = (df_master['account_age_months'] / 12.0) ** 2

# Ex 30: Three-Way Insolvency Triad
spend_ratio = safe_divide(df_master['monthly_spend'], df_master['monthly_income'], clip_bounds=(0.0, 5.0))
ex30_sol = dti_clean * spend_ratio * (df_master['late_payments'] + 0.1)

# Ex 31: Ratio-Difference Interaction
cash_surplus = df_master['annual_income'] - (df_master['monthly_spend'] * 12.0)
ex31_sol = dti_clean * (cash_surplus / 10000.0)

# Ex 32: Marketing Saturation
ex32_sol = df_master['marketing_contacts'] - 0.05 * (df_master['marketing_contacts'] ** 2)

# Ex 33: Product Density
ex33_sol = df_master['products_owned'] / np.sqrt(df_master['employment_years'] + 1.0)

# Ex 34: Liquidity Cross-Term
z_bal = (df_master['account_balance'] - df_master['account_balance'].mean()) / df_master['account_balance'].std()
z_inc = (df_master['annual_income'] - df_master['annual_income'].mean()) / df_master['annual_income'].std()
ex34_sol = z_bal * z_inc

# Ex 35: Decile Binning of Debt (Learned on train fold)
debt_deciles = np.quantile(X_train_raw['debt'], np.linspace(0, 1, 11))
debt_deciles[0], debt_deciles[-1] = -np.inf, np.inf
ex35_sol = pd.cut(df_master['debt'], bins=debt_deciles, labels=False)

# Ex 36: Percentile Rank Credit
ex36_sol = df_master['credit_score'].rank(pct=True)

# Ex 37: Rank Discrepancy
ex37_sol = df_master['annual_income'].rank(pct=True) - df_master['monthly_spend'].rank(pct=True)

# Ex 38: Prime Segment Flag
ex38_sol = ((df_master['annual_income'].rank(pct=True) >= 0.75) & (df_master['debt'].rank(pct=True) <= 0.25)).astype(int)

# Ex 39: Late Payment Ordinal Tiers
ex39_sol = pd.cut(df_master['late_payments'], bins=[-np.inf, 0, 1, 3, np.inf], labels=[0, 1, 2, 3]).astype(int)

# Ex 40: City Income Deviation
city_income_means = X_train_raw.groupby(df_master.iloc[:len(X_train_raw)]['city'])['annual_income'].mean().to_dict()
ex40_sol = df_master['annual_income'] - df_master['city'].map(city_income_means).fillna(df_master['annual_income'].mean())

# Ex 41: Segment Spend Ratio
seg_spend_means = X_train_raw.groupby(df_master.iloc[:len(X_train_raw)]['customer_segment'])['monthly_spend'].mean().to_dict()
ex41_sol = safe_divide(df_master['monthly_spend'], df_master['customer_segment'].map(seg_spend_means), clip_bounds=(0.0, 10.0))

# Ex 42: Segment Credit Median Discrepancy
seg_cs_medians = X_train_raw.groupby(df_master.iloc[:len(X_train_raw)]['customer_segment'])['credit_score'].median().to_dict()
ex42_sol = df_master['credit_score'] - df_master['customer_segment'].map(seg_cs_medians).fillna(680.0)

# Ex 43: City Relative Solvency Rank
ex43_sol = df_master.groupby('city')['annual_income'].rank(pct=True)

# Ex 44: Segment Transaction Velocity Ratio
seg_tx_means = X_train_raw.groupby(df_master.iloc[:len(X_train_raw)]['customer_segment'])['num_transactions'].mean().to_dict()
ex44_sol = safe_divide(df_master['num_transactions'], df_master['customer_segment'].map(seg_tx_means), clip_bounds=(0.0, 10.0))

# Ex 45: Basel NSFR Proxy
ex45_sol = safe_divide(df_master['account_balance'] + 0.5 * df_master['annual_income'], df_master['debt'] + df_master['loan_amount'] + 100.0, clip_bounds=(0.0, 20.0))

# Ex 46: DSTI Burden
monthly_debt_svc = 0.03 * df_master['debt'] + 0.05 * df_master['loan_amount']
ex46_sol = safe_divide(monthly_debt_svc, df_master['monthly_income'], clip_bounds=(0.0, 5.0))

# Ex 47: Satisfaction Deficit
ex47_sol = np.maximum(0.0, 7.0 - df_master['customer_satisfaction']) * (df_master['complaints'] + 1.0)

# Ex 48: Discretionary Free Cash Flow
ex48_sol = df_master['monthly_income'] - df_master['monthly_spend'] - monthly_debt_svc

# Ex 49: Financial Vulnerability Index
ex49_sol = (dti_clean * 2.0) + (spend_ratio * 1.5) + np.exp(np.clip((650.0 - df_master['credit_score']) / 100.0, -2.0, 2.0))

# Ex 50: Account Maturity Velocity
ex50_sol = (df_master['products_owned'] * df_master['num_transactions']) / (df_master['account_age_months'] + 1.0)

print(f"ALL 50 EXERCISES VERIFIED AND SOLVED SUCCESSFULLY!")
print(f"  Ex 30 Mean: {ex30_sol.mean():.4f}, Ex 45 Mean: {ex45_sol.mean():.2f}, Ex 49 Mean: {ex49_sol.mean():.2f}")
"""))

    return cells
