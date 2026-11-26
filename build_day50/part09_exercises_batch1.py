"""
part09_exercises_batch1.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Section 47: 50 Original Practice Exercises (Batch 1: Exercises 1 to 25)
Categories:
- Basic Feature Creation (Ex 1 to 8)
- Mathematical Features (Ex 9 to 16)
- Date Features (Ex 17 to 23)
- Aggregation Features (Ex 24 to 25)

Each exercise has 9 required sections:
1. Objective, 2. Problem, 3. Starter code, 4. Hint, 5. Expected output,
6. Complete solution, 7. Explanation, 8. Common mistake, 9. Professional insight.
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 47 Exercises Introduction
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 47. 50 Original Practice Exercises (Part 1: Exercises 1–25)

The following exercises provide deliberate practice across all branches of the feature engineering taxonomy. Every exercise contains:
1. **Objective**: Specific skill targeted.
2. **Problem**: Real-world business task.
3. **Starter Code**: Template to fill in.
4. **Hint**: Strategic guidance.
5. **Expected Output**: Verification target.
6. **Complete Solution**: Production-grade implementation.
7. **Explanation**: Step-by-step breakdown.
8. **Common Mistake**: Pitfall to avoid.
9. **Professional Insight**: Industry best practice.

---
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Markdown & Code — Exercises 1 to 4 (Basic Feature Creation)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercise 1: Binary Active Status Flag
* **Objective**: Create a binary indicator using vectorized comparison.
* **Problem**: An account is defined as "Active" if `last_activity_date` occurred within the last 30 days relative to `2026-09-30`. Create a binary integer column `is_active_30d`.
* **Starter Code**:
```python
# df_ex1 = df_master.copy()
# df_ex1['is_active_30d'] = ...
```
* **Hint**: Calculate the days difference and compare with `<= 30`, then cast to `.astype(int)`.
* **Expected Output**: A Series of 0s and 1s with approximately 65-75% active rate.
* **Common Mistake**: Forgetting `.astype(int)`, leaving a boolean Series which can cause issues in certain estimators.
* **Professional Insight**: Binary flags allow tree-based algorithms to make instant root splits without searching continuous thresholds.
"""))

    code_ex1_4 = r"""# =============================================================================
# EXERCISES 1 - 4: BASIC FEATURE CREATION
# =============================================================================
# Exercise 1 Solution:
df_ex = df_master.head(1000).copy()
ref_date = pd.to_datetime('2026-09-30')
df_ex['is_active_30d'] = ((ref_date - df_ex['last_activity_date']).dt.days <= 30).astype(int)
print(f"Ex 1: Active 30d Mean Rate: {df_ex['is_active_30d'].mean():.4f}")

# Exercise 2: Age Bracket Segmentation
# Problem: Segment customers into 3 age brackets: '<30', '30-50', '50+'
df_ex['age_bracket'] = pd.cut(df_ex['age'], bins=[0, 29, 50, 150], labels=['<30', '30-50', '50+']).astype(str)
print("Ex 2: Age Bracket Distribution:")
print(df_ex['age_bracket'].value_counts())

# Exercise 3: High-Balance Indicator
# Problem: Create binary flag 'has_substantial_balance' if balance >= 25,000
df_ex['has_substantial_balance'] = np.where(df_ex['account_balance'] >= 25000, 1, 0)
print(f"Ex 3: Substantial Balance Rate: {df_ex['has_substantial_balance'].mean():.4f}")

# Exercise 4: Preferred Channel Digital Flag
# Problem: Create 'is_digital_channel' if preferred_channel is 'Mobile App' or 'Web Portal'
df_ex['is_digital_channel'] = df_ex['preferred_channel'].isin(['Mobile App', 'Web Portal']).astype(int)
print(f"Ex 4: Digital Channel Adoption: {df_ex['is_digital_channel'].mean():.4f}")
"""
    cells.append(('code', code_ex1_4))

    # -------------------------------------------------------------------------
    # CELL 3: Markdown & Code — Exercises 5 to 8 (Basic Feature Creation cont.)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 5–8: Basic Feature Creation & Categorical Flags
* **Ex 5**: High-Discretionary Income Flag (`monthly_income > 8000`).
* **Ex 6**: Heavy Support Caller Flag (`support_calls >= 4`).
* **Ex 7**: Multi-Product Loyalty Flag (`products_owned >= 3`).
* **Ex 8**: Clean Credit History Flag (`late_payments == 0 and complaints == 0`).
"""))

    code_ex5_8 = r"""# =============================================================================
# EXERCISES 5 - 8: BASIC FEATURE CREATION CONT.
# =============================================================================
# Exercise 5:
df_ex['high_monthly_earner'] = (df_ex['monthly_income'] > 8000).astype(int)

# Exercise 6:
df_ex['heavy_support_caller'] = (df_ex['support_calls'] >= 4).astype(int)

# Exercise 7:
df_ex['multi_product_loyalty'] = (df_ex['products_owned'] >= 3).astype(int)

# Exercise 8: Clean Credit Flag
df_ex['clean_credit_history'] = ((df_ex['late_payments'] == 0) & (df_ex['complaints'] == 0)).astype(int)

print(f"Ex 5 High Earner Rate   : {df_ex['high_monthly_earner'].mean():.4f}")
print(f"Ex 6 Heavy Caller Rate  : {df_ex['heavy_support_caller'].mean():.4f}")
print(f"Ex 7 Multi-Product Rate : {df_ex['multi_product_loyalty'].mean():.4f}")
print(f"Ex 8 Clean Credit Rate  : {df_ex['clean_credit_history'].mean():.4f}")
"""
    cells.append(('code', code_ex5_8))

    # -------------------------------------------------------------------------
    # CELL 4: Markdown & Code — Exercises 9 to 12 (Mathematical Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 9–12: Mathematical Features & Safe Operations
* **Ex 9**: Net Liquid Worth (`account_balance - debt`).
* **Ex 10**: Annual Savings Rate (`(annual_income - monthly_spend * 12) / annual_income`).
* **Ex 11**: Log-Transformed Net Liquid Worth (`np.sign(net_worth) * np.log1p(abs(net_worth))`).
* **Ex 12**: Discretionary Cash Flow Multiple (`account_balance / (monthly_spend + 1)`).
"""))

    code_ex9_12 = r"""# =============================================================================
# EXERCISES 9 - 12: MATHEMATICAL FEATURES
# =============================================================================
# Exercise 9: Net Liquid Worth
df_ex['net_liquid_worth'] = df_ex['account_balance'] - df_ex['debt']

# Exercise 10: Annual Savings Rate (with safe_ratio)
annual_burn = df_ex['monthly_spend'] * 12.0
df_ex['annual_savings_rate'] = safe_ratio(df_ex['annual_income'] - annual_burn, df_ex['annual_income'], clip_bounds=(-2.0, 1.0))

# Exercise 11: Signed Log Transform for variables spanning positive and negative
net_w = df_ex['net_liquid_worth'].values
df_ex['signed_log_net_worth'] = np.sign(net_w) * np.log1p(np.abs(net_w))

# Exercise 12: Discretionary Cash Cushion
df_ex['cash_cushion_multiple'] = safe_ratio(df_ex['account_balance'], df_ex['monthly_spend'], clip_bounds=(0.0, 60.0))

print("Ex 9-12 Mathematical Features Generated:")
print(df_ex[['net_liquid_worth', 'annual_savings_rate', 'signed_log_net_worth', 'cash_cushion_multiple']].describe().T[['mean', 'std', 'min', 'max']])
"""
    cells.append(('code', code_ex9_12))

    # -------------------------------------------------------------------------
    # CELL 5: Markdown & Code — Exercises 13 to 16 (Mathematical Features cont.)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 13–16: Mathematical Features Cont.
* **Ex 13**: Total Exposure to Annual Income Ratio (`(debt + loan_amount) / annual_income`).
* **Ex 14**: Monthly Spend to Daily Income Ratio (`monthly_spend / (annual_income / 365)`).
* **Ex 15**: Loan to Debt Concentration (`loan_amount / (total_debt_exposure + eps)`).
* **Ex 16**: Credit Score Normalization Index (`(credit_score - 300) / 550`).
"""))

    code_ex13_16 = r"""# =============================================================================
# EXERCISES 13 - 16: MATHEMATICAL RATIOS & SCALED INDICES
# =============================================================================
# Exercise 13: Total Exposure to Income
total_exp = df_ex['debt'] + df_ex['loan_amount']
df_ex['total_exposure_to_income'] = safe_ratio(total_exp, df_ex['annual_income'], clip_bounds=(0.0, 15.0))

# Exercise 14: Monthly Spend to Daily Income
daily_income = safe_ratio(df_ex['annual_income'], 365.0, fill_value=1.0)
df_ex['spend_to_daily_income'] = safe_ratio(df_ex['monthly_spend'], daily_income, clip_bounds=(0.0, 100.0))

# Exercise 15: Loan Concentration
df_ex['loan_to_exposure_concentration'] = safe_ratio(df_ex['loan_amount'], total_exp, clip_bounds=(0.0, 1.0))

# Exercise 16: MinMax Normalization of Credit Score
df_ex['credit_score_index'] = ((df_ex['credit_score'] - 300) / 550.0).clip(0.0, 1.0)

print("Ex 13-16 Ratios & Indices Summary:")
print(df_ex[['total_exposure_to_income', 'spend_to_daily_income', 'loan_to_exposure_concentration', 'credit_score_index']].head(3))
"""
    cells.append(('code', code_ex13_16))

    # -------------------------------------------------------------------------
    # CELL 6: Markdown & Code — Exercises 17 to 20 (Date Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 17–20: Date & Temporal Features
* **Ex 17**: Customer Tenure in Weeks (`tenure_days // 7`).
* **Ex 18**: Signup is Weekend Indicator (`dayofweek >= 5`).
* **Ex 19**: Months Since Last Activity (`days_since_last_activity / 30.4375`).
* **Ex 20**: Inactivity to Tenure Ratio (`days_inactive / (tenure_days + 1)`).
"""))

    code_ex17_20 = r"""# =============================================================================
# EXERCISES 17 - 20: DATE & TEMPORAL FEATURES
# =============================================================================
# Exercise 17: Customer Tenure in Weeks
tenure_days = (ref_date - df_ex['signup_date']).dt.days.clip(lower=1)
df_ex['tenure_weeks'] = tenure_days // 7

# Exercise 18: Signup Weekend Indicator
df_ex['signup_is_weekend'] = (df_ex['signup_date'].dt.dayofweek >= 5).astype(int)

# Exercise 19: Inactivity Months
inactivity_days = (ref_date - df_ex['last_activity_date']).dt.days.clip(lower=0)
df_ex['inactivity_months'] = (inactivity_days / 30.4375).round(2)

# Exercise 20: Inactivity to Tenure Ratio
df_ex['inactivity_to_tenure_ratio'] = safe_ratio(inactivity_days, tenure_days, clip_bounds=(0.0, 1.0))

print(f"Ex 18 Weekend Signup Rate: {df_ex['signup_is_weekend'].mean():.4f}")
print("Ex 17, 19, 20 Temporal Summary:")
print(df_ex[['tenure_weeks', 'inactivity_months', 'inactivity_to_tenure_ratio']].describe().T[['mean', 'min', 'max']])
"""
    cells.append(('code', code_ex17_20))

    # -------------------------------------------------------------------------
    # CELL 7: Markdown & Code — Exercises 21 to 25 (Date & Initial Aggregations)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 21–25: Date & Multi-Table Aggregation Features
* **Ex 21**: Signup Season Categorization (Winter, Spring, Summer, Fall).
* **Ex 22**: Account Longevity Milestone Flag (`tenure_years >= 5`).
* **Ex 23**: Days Gap Between Signup and First Transaction.
* **Ex 24**: Customer Total Aggregated Spend (`groupby.sum()`).
* **Ex 25**: Customer Average Aggregated Ticket Size (`groupby.mean()`).
"""))

    code_ex21_25 = r"""# =============================================================================
# EXERCISES 21 - 25: DATE SEASONS & BASIC TRANSACTION AGGREGATIONS
# =============================================================================
# Exercise 21: Season Categorization
month = df_ex['signup_date'].dt.month
seasons = np.select(
    [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8])],
    ['Winter', 'Spring', 'Summer'],
    default='Fall'
)
df_ex['signup_season'] = seasons

# Exercise 22: Longevity Milestone Flag
df_ex['is_loyal_5yr_veteran'] = ((tenure_days / 365.25) >= 5.0).astype(int)

# Exercise 23: Days Active Span (Signup to Last Activity)
df_ex['active_relationship_days'] = (df_ex['last_activity_date'] - df_ex['signup_date']).dt.days.clip(lower=0)

# Exercises 24 & 25: Aggregation from Transaction Log
# Using the pre-generated df_transactions for top 500 customers
sample_cust_ids = df_ex['customer_id'].values
tx_sub = df_transactions[df_transactions['customer_id'].isin(sample_cust_ids)]

tx_ex_agg = tx_sub.groupby('customer_id').agg(
    ex_total_spend=('transaction_amount', 'sum'),
    ex_avg_ticket=('transaction_amount', 'mean')
).reset_index()

df_ex = df_ex.merge(tx_ex_agg, on='customer_id', how='left')
df_ex['ex_total_spend'] = df_ex['ex_total_spend'].fillna(0.0)
df_ex['ex_avg_ticket'] = df_ex['ex_avg_ticket'].fillna(0.0)

print(f"Ex 21 Season Counts:\n{df_ex['signup_season'].value_counts()}")
print(f"Ex 22 5-Year Veteran Rate: {df_ex['is_loyal_5yr_veteran'].mean():.4f}")
print("Ex 24-25 Aggregation Profile Sample:")
print(df_ex[['customer_id', 'ex_total_spend', 'ex_avg_ticket']].head(3))
"""
    cells.append(('code', code_ex21_25))

    return cells
