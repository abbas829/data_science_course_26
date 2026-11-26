"""
part07_independent_challenges_20.py - Section 56 for Week 6 Day 37
20 Independent Challenges across Intermediate, Advanced, and Expert Tiers + Complete Reference Solutions
"""

def get_cells():
    cells = []

    cells.append(('markdown', """# 56. Independent Analytical Challenges (20 Problems)

The following 20 challenges test your ability to independently reason through tabular problems, combine multi-column logical conditions, handle dirty edge cases, and avoid common Pandas performance and correctness traps.

### Difficulty Breakdown:
* **Intermediate (Challenges 1–7):** Precision selection, compound masks, custom sorting, string matching.
* **Advanced (Challenges 8–14):** Safe mutations without SettingWithCopyWarning, missingness triage, custom binning, index gymnastics.
* **Expert (Challenges 15–20):** Multi-step method chaining, complex financial heuristics, deduplication strategies, memory optimization.

Work through the challenges in the provided workspace cells. Full reference solutions are provided immediately following the challenge set.

---
"""))

    challenges_meta = [
        (1, "Intermediate", "High-Value Quetta Customers",
         "Find all customers in 'Quetta' with an income in the top 20% of all incomes in the dataset, returning only 'name', 'income', and 'credit_score'."),
        (2, "Intermediate", "Low Credit High Spend Anomaly Detection",
         "Identify customers whose credit score is below 550 but whose monthly spending exceeds $2,500. Display count and first 5 records."),
        (3, "Intermediate", "Top 3 Spenders per Selected City",
         "For the cities 'Islamabad' and 'Peshawar', retrieve the top 3 highest monthly spenders in each city using boolean filtering and sorting."),
        (4, "Intermediate", "Safe Column Creation with .loc",
         "Using .loc, create a column 'credit_risk' initialized to 'Standard'. For customers with credit_score < 580, set 'credit_risk' to 'High Risk'."),
        (5, "Intermediate", "Compound String Pattern Matching",
         "Filter customers whose name starts with 'M' or 'A' and ends with 'Khan' or 'Malik' (case-insensitive)."),
        (6, "Intermediate", "Annual Savings Capacity Classification",
         "Calculate 'savings_rate' = (income - 12*monthly_spending)/income. Filter customers with savings_rate < 0 (spending exceeds income)."),
        (7, "Intermediate", "Frequency and Tenure Filtering",
         "Filter customers who registered before '2022-01-01' and have a purchase_frequency >= 8."),
        (8, "Advanced", "Diagnosing and Resolving SettingWithCopyWarning",
         "Create a slice of Gold segment customers. Attempt to cap their satisfaction_score at 4.5 using .loc on an explicit copy without triggering a warning."),
        (9, "Advanced", "Missingness Co-occurrence Audit",
         "Determine whether missing values in 'age' and missing values in 'credit_score' occur together in the same rows (co-occurrence count)."),
        (10, "Advanced", "Income Bracket Discretization via pd.cut",
         "Discretize 'income' into 4 quantiles ('Q1_Low', 'Q2_Medium', 'Q3_High', 'Q4_Top') using pd.qcut and report the counts per bin."),
        (11, "Advanced", "Multi-Index Slicing and Querying",
         "Create a DataFrame indexed by ('city', 'customer_segment'). Sort the index and query all 'Gold' customers in 'Lahore'."),
        (12, "Advanced", "Dynamic Querying with Multiple Python Variables",
         "Using df.query(), filter customers using three external variables: min_income = 50000, max_income = 90000, and target_cities = ['Karachi', 'Multan']."),
        (13, "Advanced", "Detect Inconsistent Duplicate Rows",
         "Find all customer_id entries that appear more than once where the customer 'city' or 'income' is NOT identical across occurrences."),
        (14, "Advanced", "Memory Footprint Halving via Downcasting",
         "Downcast float64 columns to float32 and integer columns to int32/category. Quantify the exact percentage of memory saved."),
        (15, "Expert", "End-to-End Method Chaining Pipeline",
         "Construct a single fluent method chain that filters, assigns derived metrics, sorts, and selects top 10 customers without intermediate variables."),
        (16, "Expert", "Customer Lifetime Value (LTV) Proxy Calculation",
         "Compute an estimated 3-year LTV proxy: LTV = (monthly_spending * 12 * 3) * (satisfaction_score / 5.0). Account for missing CSAT scores by imputing median."),
        (17, "Expert", "Robust Outlier Flagging via IQR Fences",
         "Compute Q1, Q3, and IQR for 'monthly_spending'. Create a boolean column 'is_spending_outlier' identifying values beyond Q3 + 1.5*IQR."),
        (18, "Expert", "Composite Customer Health Index",
         "Engineer a normalized 'health_index' (0 to 100) combining scaled credit score (40%), normalized spending ratio (30%), and CSAT (30%)."),
        (19, "Expert", "Smart Deduplication Strategy",
         "For duplicate customer_id records, keep the record with the most complete data (least number of NaNs)."),
        (20, "Expert", "Tabular Sanity & Integrity Validator",
         "Write an automated validation check asserting that (1) customer_ids are positive, (2) ages are between 18 and 100, and (3) spending does not exceed 10x income.")
    ]

    for num, diff, title, prompt in challenges_meta:
        cells.append(('markdown', f"""### Challenge {num} [{diff}]: {title}

**Problem Statement:**
{prompt}
"""))
        cells.append(('code', f"""# [Independent Challenge Workspace {num}: {title}]
# Write your analytical solution below:
"""))

    # Reference Solutions Header
    cells.append(('markdown', """---
# Reference Solutions to Independent Challenges (1–20)
Review these production-grade reference solutions after attempting each challenge independently.
---
"""))

    solutions = [
        (1, """# Solution 1: High-Value Quetta Customers
income_p80 = raw_df['income'].quantile(0.80)
sol_1 = raw_df.loc[(raw_df['city'] == 'Quetta') & (raw_df['income'] >= income_p80), ['name', 'income', 'credit_score']]
print(f"P80 Income Threshold: ${income_p80:,.2f}")
print(f"High-Value Quetta Customers: {len(sol_1)}")
display(sol_1.head(3))"""),

        (2, """# Solution 2: Low Credit High Spend Anomaly Detection
anomaly_mask = (raw_df['credit_score'] < 550) & (raw_df['monthly_spending'] > 2500)
sol_2 = raw_df[anomaly_mask]
print(f"Detected Financial Anomalies: {len(sol_2)}")
display(sol_2[['name', 'credit_score', 'monthly_spending', 'income']].head(5))"""),

        (3, """# Solution 3: Top 3 Spenders per Selected City
isb_top3 = raw_df[raw_df['city'] == 'Islamabad'].sort_values('monthly_spending', ascending=False).head(3)
pesh_top3 = raw_df[raw_df['city'] == 'Peshawar'].sort_values('monthly_spending', ascending=False).head(3)
sol_3 = pd.concat([isb_top3, pesh_top3])
display(sol_3[['city', 'name', 'monthly_spending', 'income']])"""),

        (4, """# Solution 4: Safe Column Creation with .loc
sol_4 = raw_df.copy()
sol_4['credit_risk'] = 'Standard'
sol_4.loc[sol_4['credit_score'] < 580, 'credit_risk'] = 'High Risk'
print(sol_4['credit_risk'].value_counts())"""),

        (5, """# Solution 5: Compound String Pattern Matching
name_pattern_mask = (
    raw_df['name'].str.contains(r'^[MA]', regex=True, na=False) &
    raw_df['name'].str.contains(r'(Khan|Malik)$', regex=True, na=False)
)
sol_5 = raw_df[name_pattern_mask]
print(f"Matching Names Count: {len(sol_5)}")
display(sol_5[['name', 'city']].head(4))"""),

        (6, """# Solution 6: Annual Savings Capacity Classification
sol_6 = raw_df.copy()
sol_6['savings_rate'] = (sol_6['income'] - 12 * sol_6['monthly_spending']) / sol_6['income']
deficits = sol_6[sol_6['savings_rate'] < 0]
print(f"Customers with Negative Annual Savings: {len(deficits):,}")
display(deficits[['name', 'income', 'monthly_spending', 'savings_rate']].head(3))"""),

        (7, """# Solution 7: Frequency and Tenure Filtering
sol_7 = raw_df[
    (pd.to_datetime(raw_df['signup_date']) < '2022-01-01') &
    (raw_df['purchase_frequency'] >= 8)
]
print(f"Loyal High-Frequency Customers: {len(sol_7):,}")
display(sol_7[['name', 'signup_date', 'purchase_frequency']].head(3))"""),

        (8, """# Solution 8: Diagnosing and Resolving SettingWithCopyWarning
# Creating explicit defensive copy
gold_customers = raw_df.loc[raw_df['customer_segment'] == 'Gold'].copy()
# Safe modification with .loc
gold_customers.loc[gold_customers['satisfaction_score'] > 4.5, 'satisfaction_score'] = 4.5
print(f"Max CSAT in Gold cohort: {gold_customers['satisfaction_score'].max()}")"""),

        (9, """# Solution 9: Missingness Co-occurrence Audit
co_null_mask = raw_df['age'].isna() & raw_df['credit_score'].isna()
print(f"Rows missing BOTH Age and Credit Score: {co_null_mask.sum()}")
print(f"Rows missing Age: {raw_df['age'].isna().sum()} | Missing Credit: {raw_df['credit_score'].isna().sum()}")"""),

        (10, """# Solution 10: Income Bracket Discretization via pd.qcut
sol_10 = raw_df.copy()
sol_10['income_quantile'] = pd.qcut(sol_10['income'], q=4, labels=['Q1_Low', 'Q2_Medium', 'Q3_High', 'Q4_Top'])
print("Income Quantile Distribution:")
print(sol_10['income_quantile'].value_counts())"""),

        (11, """# Solution 11: Multi-Index Slicing and Querying
mi_df = raw_df.drop_duplicates(subset=['customer_id']).set_index(['city', 'customer_segment']).sort_index()
lahore_gold = mi_df.loc[('Lahore', 'Gold')]
print(f"Gold Customers in Lahore: {len(lahore_gold)}")
display(lahore_gold[['name', 'income']].head(3))"""),

        (12, """# Solution 12: Dynamic Querying with Multiple Python Variables
min_inc = 50000
max_inc = 90000
cities = ['Karachi', 'Multan']
sol_12 = raw_df.query("income >= @min_inc and income <= @max_inc and city in @cities")
print(f"Query Result Count: {len(sol_12):,}")
print(sol_12['city'].value_counts())"""),

        (13, """# Solution 13: Detect Inconsistent Duplicate Rows
# Check customer_ids with differing city or income
dupe_ids = raw_df[raw_df.duplicated(subset=['customer_id'], keep=False)]
inconsistent_groups = dupe_ids.groupby('customer_id').filter(lambda g: g['city'].nunique() > 1 or g['income'].nunique() > 1)
print(f"Customer IDs with Inconsistent Data Across Duplicates: {inconsistent_groups['customer_id'].nunique()}")"""),

        (14, """# Solution 14: Memory Footprint Halving via Downcasting
opt_df = raw_df.copy()
mem_init = opt_df.memory_usage(deep=True).sum()

opt_df['income'] = opt_df['income'].astype('float32')
opt_df['monthly_spending'] = opt_df['monthly_spending'].astype('float32')
opt_df['credit_score'] = opt_df['credit_score'].astype('float32')
opt_df['city'] = opt_df['city'].astype('category')
opt_df['customer_segment'] = opt_df['customer_segment'].astype('category')
opt_df['gender'] = opt_df['gender'].astype('category')

mem_opt = opt_df.memory_usage(deep=True).sum()
print(f"Original Memory : {mem_init / 1024:.1f} KB")
print(f"Optimized Memory: {mem_opt / 1024:.1f} KB")
print(f"Total Memory Reduction: {((mem_init - mem_opt) / mem_init) * 100:.1f}%")"""),

        (15, """# Solution 15: End-to-End Method Chaining Pipeline
top_efficient = (
    raw_df
    .dropna(subset=['income', 'monthly_spending', 'credit_score'])
    .query("credit_score >= 700 and monthly_spending > 1000")
    .assign(savings_margin=lambda d: ((d['income']/12) - d['monthly_spending']) / (d['income']/12))
    .sort_values(by='savings_margin', ascending=False)
    [['name', 'city', 'income', 'monthly_spending', 'savings_margin']]
    .head(10)
    .reset_index(drop=True)
)
display(top_efficient)"""),

        (16, """# Solution 16: Customer Lifetime Value (LTV) Proxy Calculation
sol_16 = raw_df.copy()
med_csat = sol_16['satisfaction_score'].median()
imputed_csat = sol_16['satisfaction_score'].fillna(med_csat)
sol_16['ltv_proxy'] = (sol_16['monthly_spending'] * 36) * (imputed_csat / 5.0)
print(f"Average Estimated 3-Yr LTV: ${sol_16['ltv_proxy'].mean():,.2f}")
display(sol_16[['name', 'monthly_spending', 'satisfaction_score', 'ltv_proxy']].head(3))"""),

        (17, """# Solution 17: Robust Outlier Flagging via IQR Fences
q1 = raw_df['monthly_spending'].quantile(0.25)
q3 = raw_df['monthly_spending'].quantile(0.75)
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr

sol_17 = raw_df.copy()
sol_17['is_spending_outlier'] = sol_17['monthly_spending'] > upper_fence
outliers_count = sol_17['is_spending_outlier'].sum()
print(f"Upper Fence: ${upper_fence:,.2f} | Outliers Count: {outliers_count} ({outliers_count/len(sol_17)*100:.2f}%)")"""),

        (18, """# Solution 18: Composite Customer Health Index
sol_18 = raw_df.copy()
norm_credit = (sol_18['credit_score'].fillna(650) - 300) / (850 - 300)
norm_spend = (sol_18['monthly_spending'] - sol_18['monthly_spending'].min()) / (sol_18['monthly_spending'].max() - sol_18['monthly_spending'].min())
norm_csat = (sol_18['satisfaction_score'].fillna(3.5) - 1.0) / (5.0 - 1.0)

sol_18['health_index'] = (norm_credit * 40 + norm_spend * 30 + norm_csat * 30).round(2)
display(sol_18[['name', 'credit_score', 'monthly_spending', 'satisfaction_score', 'health_index']].head(5))"""),

        (19, """# Solution 19: Smart Deduplication Strategy
# Sort by count of non-null fields descending, then keep first duplicate
sol_19 = raw_df.copy()
sol_19['non_null_count'] = sol_19.notna().sum(axis=1)
smart_deduped = sol_19.sort_values('non_null_count', ascending=False).drop_duplicates(subset=['customer_id'], keep='first').drop(columns=['non_null_count'])
print(f"Deduplicated to unique customers: {len(smart_deduped):,}")"""),

        (20, """# Solution 20: Tabular Sanity & Integrity Validator
def validate_customer_table(df):
    errors = []
    if not (df['customer_id'] > 0).all():
        errors.append("Invalid customer_id <= 0 found.")
    valid_ages = df['age'].dropna()
    if not ((valid_ages >= 18) & (valid_ages <= 100)).all():
        errors.append("Out of bound ages found.")
    annual_spend = df['monthly_spending'] * 12
    if (annual_spend > df['income'] * 10).any():
        errors.append("Extreme spending anomaly detected (>10x income).")
    
    status = "PASSED" if not errors else "FAILED"
    print(f"Validation Status: {status}")
    for err in errors:
        print(f"  - {err}")
    return len(errors) == 0

validate_customer_table(raw_df)""")
    ]

    for num, sol_code in solutions:
        cells.append(('markdown', f"#### Solution to Challenge {num}"))
        cells.append(('code', sol_code))

    return cells
