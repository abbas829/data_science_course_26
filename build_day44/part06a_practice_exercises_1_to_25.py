"""
part06a_practice_exercises_1_to_25.py - Section 58 (Exercises 1 to 25)
Covers:
- EDA Fundamentals: Exercises 1 to 8
- Univariate Analysis: Exercises 9 to 16
- Bivariate Analysis: Exercises 17 to 25
Every exercise includes:
1. Objective, 2. Problem, 3. Context, 4. Starter code, 5. Hint,
6. Expected result, 7. Complete solution, 8. Interpretation, 9. Common mistake, 10. Professional insight.
"""

def get_cells():
    cells = []

    cells.append(('markdown', """# Part 6A: Original Practice Exercises (1 to 25 of 50)

---

### Category A: EDA Fundamentals (Exercises 1 to 8)
"""))

    # Exercises 1 to 8
    ex_fundamentals = [
        (1, "Decomposing Business Inquiries into Analytical Features",
         "Convert the question 'Why is customer retention dropping in Region South?' into 4 analytical sub-questions.",
         "Operational retail CRM data.",
         "# Starter code\nsub_questions = []\n# Define your 4 sub-questions\n",
         "Consider order frequency, return rates, delivery delays, and discount depth.",
         "A list of 4 structured analytical questions.",
         """sub_questions = [
    "Did order frequency per customer decline over the last 3 quarters in South?",
    "Did return rates in South increase relative to other regions?",
    "Did average shipping duration and delivery delays increase in South?",
    "Did competitor price promotions lead to lower discount utilization?"
]
for i, q in enumerate(sub_questions, 1):
    print(f"Q{i}: {q}")
assert len(sub_questions) == 4""",
         "Transforms a vague executive anxiety into concrete columns to inspect (`customer_id`, `date`, `returned`, `shipping_cost`).",
         "Attempting to answer the question immediately by running a complex machine learning churn model before understanding historical trends.",
         "Always separate the business symptom from the underlying operational mechanisms before touching code."),

        (2, "Data Completeness & Zero-Variance Audit",
         "Identify all constant columns (variance = 0) and features with missingness exceeding 2.0%.",
         "`df` master retail dataset.",
         "# Starter code\nconstant_cols = []\nhigh_missing_cols = []\n",
         "Check s.nunique() == 1 and s.isna().mean() > 0.02.",
         "Identified constant columns and high missingness columns.",
         """constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
high_missing_cols = [c for c in df.columns if (df[c].isna().mean() * 100) > 2.0]
print(f"Constant Columns: {constant_cols}")
print(f"Features with >2% Missingness: {high_missing_cols}")
assert len(constant_cols) == 0
assert 'customer_rating' in high_missing_cols""",
         "Identifies low-information columns that provide zero predictive variance and flags imputation requirements.",
         "Dropping columns with >2% missingness when 98% of data is intact and missingness contains domain information.",
         "In production pipelines, zero-variance columns silently break matrix inversions in regression models."),

        (3, "Memory Footprint Optimization via Categorical Casting",
         "Measure the deep memory usage of `category` and `region`, cast to 'category' dtype, and report memory savings.",
         "`df` master retail dataset.",
         "# Starter code\nmem_before = 0\nmem_after = 0\n",
         "Use s.memory_usage(deep=True) before and after .astype('category').",
         "A memory reduction exceeding 70% for these text columns.",
         """mem_before = df[['category', 'region']].memory_usage(deep=True).sum()
cat_converted = df[['category', 'region']].astype('category')
mem_after = cat_converted.memory_usage(deep=True).sum()
pct_reduction = ((mem_before - mem_after) / mem_before) * 100
print(f"Memory Before: {mem_before:,} bytes | After: {mem_after:,} bytes | Reduction: {pct_reduction:.1f}%")
assert pct_reduction > 70.0""",
         "Categorical encoding stores strings as compact integer lookup arrays, saving massive RAM on high-volume datasets.",
         "Converting high-cardinality columns (e.g. `transaction_id`) to categorical, which actually increases memory overhead.",
         "Categorical conversion is one of the most effective EDA scaling tactics in Python for large datasets."),

        (4, "Entity Resolution: Customer Transaction Multiplicity",
         "Calculate the distribution of order counts per customer (frequency) and find the percentage of single-purchase customers (one-and-done buyers).",
         "`df` master retail dataset.",
         "# Starter code\ncust_txn_counts = None\none_and_done_pct = 0.0\n",
         "Group by 'customer_id' and count 'transaction_id'.",
         "Frequency series and one-and-done percentage (~0-5%).",
         """cust_freq = df.groupby('customer_id')['transaction_id'].count()
one_done = (cust_freq == 1).sum()
one_and_done_pct = (one_done / len(cust_freq)) * 100
print(f"Total Unique Customers: {len(cust_freq):,}")
print(f"One-and-done Customers: {one_done} ({one_and_done_pct:.2f}%)")
print(f"Average Orders per Customer: {cust_freq.mean():.2f}")
assert cust_freq.mean() > 5.0""",
         "Reveals the depth of customer loyalty and indicates that the business has a strong repeat-buyer base.",
         "Calculating mean transaction amount across all rows without accounting for repeated customers.",
         "Customer multiplicity determines whether you need customer-level random effects or hierarchical modeling."),

        (5, "Timestamp Boundary & Cadence Validation",
         "Verify that dates fall strictly within 2024-2025 and find the date with the highest total sales volume.",
         "`df` master retail dataset.",
         "# Starter code\nis_valid_date_range = False\npeak_sales_date = None\n",
         "Check df['date'].min() >= '2024-01-01' and df['date'].max() <= '2025-12-31 23:59:59'. Resample by day.",
         "Date range validated and peak day identified.",
         """min_d, max_d = df['date'].min(), df['date'].max()
is_valid_date_range = (min_d >= pd.Timestamp('2024-01-01')) and (max_d <= pd.Timestamp('2025-12-31 23:59:59'))
daily_sales = df.set_index('date').resample('D')['sales'].sum()
peak_sales_date = daily_sales.idxmax().strftime('%Y-%m-%d')
print(f"Date Range Valid: {is_valid_date_range} ({min_d} to {max_d})")
print(f"Peak Sales Date: {peak_sales_date} (${daily_sales.max():,.2f})")
assert is_valid_date_range is True""",
         "Guarantees that no corrupted dates (e.g. year 1970 or future year 2099) polluted the dataset.",
         "Assuming the date column is already a proper datetime without checking `df['date'].dtype`.",
         "Always check temporal continuity to ensure there are no unrecorded business days or data extraction outages."),

        (6, "Physical Boundary & Sanity Checks",
         "Validate physical boundary constraints: no negative prices, no negative shipping costs, and discount between 0.0 and 1.0.",
         "`df` master retail dataset.",
         "# Starter code\nboundary_violations = {}\n",
         "Use boolean indexing: df['sales'] < 0, df['shipping_cost'] < 0, etc.",
         "Dictionary showing zero violations for physical constants.",
         """boundary_violations = {
    'neg_sales': (df['sales'] < 0).sum(),
    'neg_shipping': (df['shipping_cost'] < 0).sum(),
    'invalid_discount': ((df['discount'] < 0) | (df['discount'] > 1.0)).sum()
}
print("Boundary Violations:", boundary_violations)
assert sum(boundary_violations.values()) == 0""",
         "Confirms that fundamental transactional invariants hold across all 100,000 records.",
         "Assuming numeric columns are physically valid without testing domain minimums.",
         "Negative prices often enter systems as returns or credit memos; distinguishing them is crucial."),

        (7, "Missingness Mechanism Hypothesis Testing",
         "Test whether `customer_rating` missingness is significantly higher for unreturned orders vs. returned orders.",
         "`df` master retail dataset.",
         "# Starter code\nmissing_rate_returned = 0.0\nmissing_rate_retained = 0.0\n",
         "Compare df[df['returned']==1]['customer_rating'].isna().mean() against returned==0.",
         "Two rates showing whether missingness is conditioned on return status.",
         """m_ret = df[df['returned'] == 1]['customer_rating'].isna().mean() * 100
m_not_ret = df[df['returned'] == 0]['customer_rating'].isna().mean() * 100
print(f"Rating Missingness in Returned Orders : {m_ret:.2f}%")
print(f"Rating Missingness in Retained Orders : {m_not_ret:.2f}%")
assert abs(m_ret - m_not_ret) < 2.0""",
         "Demonstrates that rating missingness is Missing Completely at Random (MCAR) with respect to return status.",
         "Assuming missing ratings mean the customer was dissatisfied.",
         "Always test whether missingness correlates with key business outcomes before choosing an imputation strategy."),

        (8, "Automated Feature Inventory & Type Separation",
         "Separate all columns in `df` into numerical, categorical, and temporal subsets without hardcoding column names.",
         "`df` master retail dataset.",
         "# Starter code\nauto_num, auto_cat, auto_dt = [], [], []\n",
         "Use df.select_dtypes(include=[...]).columns.tolist().",
         "Three distinct lists of feature names.",
         """auto_num = df.select_dtypes(include=[np.number]).columns.tolist()
auto_cat = df.select_dtypes(include=['object', 'category']).columns.tolist()
auto_dt = df.select_dtypes(include=['datetime64']).columns.tolist()
print(f"Numeric ({len(auto_num)}): {auto_num}")
print(f"Categorical ({len(auto_cat)}): {auto_cat}")
print(f"Datetime ({len(auto_dt)}): {auto_dt}")
assert len(auto_num) + len(auto_cat) + len(auto_dt) == len(df.columns)""",
         "Programmatically inventories feature dtypes for downstream preprocessing pipelines.",
         "Relying on manual lists of columns that break when new features are added upstream.",
         "Building robust automated type separation prevents accidental numerical treatment of string codes.")
    ]

    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_fundamentals:
        cells.append(('markdown', f"""### Exercise {qid}: {title}
**Objective**: Master foundational EDA data audits and scoping.  
**Problem**: {prob}  
**Context**: {ctx}  
**Starter Code**:
```python
{starter}
```
**Hint**: {hint}  
**Expected Result**: {exp}
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Statistical Interpretation**: {interp}  
**Common Mistake**: {mist}  
**Professional Insight**: {ins}
"""))

    # Exercises 9 to 16: Univariate Analysis
    cells.append(('markdown', """---
### Category B: Univariate Analysis (Exercises 9 to 16)
"""))

    ex_univariate = [
        (9, "Quantile Ratio & Heavy-Tail Diagnostic",
         "Compute the 99th-to-50th and 90th-to-10th quantile ratios for `sales` to quantify distribution skewness.",
         "`df['sales']`",
         "# Starter code\nq99_q50_ratio = 0.0\nq90_q10_ratio = 0.0\n",
         "Use s.quantile([0.1, 0.5, 0.9, 0.99]).",
         "Quantile ratios illustrating severe tail stretch.",
         """q = df['sales'].quantile([0.10, 0.50, 0.90, 0.99])
q99_q50 = q[0.99] / q[0.50]
q90_q10 = q[0.90] / q[0.10]
print(f"P99 / P50 Ratio: {q99_q50:.2f}x")
print(f"P90 / P10 Ratio: {q90_q10:.2f}x")
assert q99_q50 > 5.0""",
         "In normal distributions, P99/P50 is ~1.5–2x. Here, P99 is >5x the median, proving massive positive skew.",
         "Using standard deviation to measure spread on heavy-tailed distributions where standard deviation is unstable.",
         "Quantile ratios provide an outlier-resistant metric for comparing skew across business units."),

        (10, "Empirical Rule vs. Chebyshev Bound Validation",
         "Calculate the percentage of `sales` observations within 1, 2, and 3 standard deviations of the mean.",
         "`df['sales']`",
         "# Starter code\npct_1sd, pct_2sd, pct_3sd = 0, 0, 0\n",
         "Calculate bounds: mean +/- k * std, and compute boolean series mean.",
         "Observed coverage vs. 68-95-99.7% Gaussian empirical rule.",
         """mu, sigma = df['sales'].mean(), df['sales'].std()
pct_1sd = ((df['sales'] >= mu - sigma) & (df['sales'] <= mu + sigma)).mean() * 100
pct_2sd = ((df['sales'] >= mu - 2*sigma) & (df['sales'] <= mu + 2*sigma)).mean() * 100
pct_3sd = ((df['sales'] >= mu - 3*sigma) & (df['sales'] <= mu + 3*sigma)).mean() * 100
print(f"Within 1 Std Dev: {pct_1sd:.2f}% (Normal: 68.3%)")
print(f"Within 2 Std Dev: {pct_2sd:.2f}% (Normal: 95.4%)")
print(f"Within 3 Std Dev: {pct_3sd:.2f}% (Normal: 99.7%)")
assert pct_1sd > 85.0  # Heavy concentration near zero causes >85% in 1SD!""",
         "Because sales has extreme right skew, >85% of data clusters within 1 standard deviation, defying the Gaussian 68% rule.",
         "Assuming the 68-95-99.7% empirical rule applies to all numeric datasets.",
         "Always check skewness before using 3-sigma rules for anomaly detection; use Chebyshev bounds or IQR instead."),

        (11, "Shannon Entropy as a Categorical Diversity Diagnostic",
         "Calculate the normalized Shannon Entropy of `category` and `sub_category` to quantify category diversity.",
         "`df` categorical columns.",
         "# Starter code\nentropy_cat = 0.0\n",
         "H = -sum(p * log2(p)). Normalized = H / log2(k).",
         "Normalized entropy scores between 0 (single dominant class) and 1 (perfect uniformity).",
         """def normalized_entropy(series):
    p = series.value_counts(normalize=True)
    h = -np.sum(p * np.log2(p))
    max_h = np.log2(len(p))
    return h / max_h

h_cat = normalized_entropy(df['category'])
h_subcat = normalized_entropy(df['sub_category'])
print(f"Normalized Entropy - Category    : {h_cat:.4f}")
print(f"Normalized Entropy - Sub-Category: {h_subcat:.4f}")
assert 0.90 < h_cat <= 1.0""",
         "High normalized entropy (~0.98) indicates well-balanced category distribution without complete mono-category dominance.",
         "Relying solely on category count (cardinality) without measuring the distribution of frequencies.",
         "Entropy is a standard information-theoretic metric used in feature selection and drift detection."),

        (12, "Discrete Discrete Distribution: Zero-Inflation Diagnostic",
         "Determine the exact zero-inflation percentage in `discount` and the top 3 most common non-zero discount values.",
         "`df['discount']`",
         "# Starter code\nzero_discount_pct = 0.0\ntop_nonzero_discounts = []\n",
         "Filter s == 0 for zero rate; filter s > 0 and use value_counts().head(3).",
         "Zero rate (~42%) and top promo discount levels.",
         """zero_pct = (df['discount'] == 0.0).mean() * 100
top3_nonzero = df[df['discount'] > 0.0]['discount'].value_counts(normalize=True).head(3) * 100
print(f"Zero-Discount Transactions: {zero_pct:.2f}%")
print("Top 3 Non-Zero Discounts (% of discounted orders):")
for val, pct in top3_nonzero.items():
    print(f"  Discount {val*100:.0f}%: {pct:.2f}%")
assert 40.0 < zero_pct < 45.0""",
         "The distribution is zero-inflated: over 40% of orders sell at full retail price. Non-zero discounts cluster at round numbers.",
         "Treating discount as a smooth Gaussian variable in linear regression without modeling the zero-inflation hurdle.",
         "Zero-inflated continuous variables frequently require two-stage hurdle or Tobit models in econometrics."),

        (13, "Empirical Cumulative Probability Lookup Function",
         "Write a function `lookup_sales_percentile(target_val)` that returns what percentage of transactions have sales <= target_val.",
         "`df['sales']`",
         "# Starter code\ndef lookup_sales_percentile(val):\n    pass\n",
         "Compute (df['sales'] <= val).mean() * 100.",
         "Cumulative probability percentile for $100 and $500.",
         """def lookup_sales_percentile(val):
    return (df['sales'] <= val).mean() * 100

p_100 = lookup_sales_percentile(100.0)
p_500 = lookup_sales_percentile(500.0)
print(f"Sales <= $100 : {p_100:.2f}%")
print(f"Sales <= $500 : {p_500:.2f}%")
assert p_100 < p_500""",
         "Allows instant translation of operational thresholds into portfolio coverage percentiles.",
         "Interpolating from parametric normal CDF instead of computing true empirical CDF on skewed data.",
         "Business leaders understand 'X% of orders are under $Y' far better than abstract standard deviation values."),

        (14, "Discrete Rating Distribution & Net Promoter Score (NPS) Proxy",
         "Compute a Customer Satisfaction Index: Promoters (rating 5), Passives (rating 4), and Detractors (ratings 1-3).",
         "`df['customer_rating']`",
         "# Starter code\nnps_proxy = 0.0\n",
         "Filter dropna(). Calculate % rating 5 minus % rating 1-3.",
         "NPS score between -100 and +100.",
         """valid_ratings = df['customer_rating'].dropna()
promoters = (valid_ratings == 5).mean() * 100
passives = (valid_ratings == 4).mean() * 100
detractors = (valid_ratings <= 3).mean() * 100
nps_proxy = promoters - detractors
print(f"Promoters (5*): {promoters:.2f}% | Passives (4*): {passives:.2f}% | Detractors (1-3*): {detractors:.2f}%")
print(f"Net Satisfaction Score (NPS Proxy): {nps_proxy:+.2f}")
assert -10 < nps_proxy < 10""",
         "Discretizing ordinal star ratings into standardized executive customer satisfaction tiers.",
         "Calculating the arithmetic mean of 1-5 ratings and assuming 4.1 means everything is fine when detractors are high.",
         "Bimodal satisfaction (many 5s and many 1s) has the same mean as all 3s, but radically different customer retention risks."),

        (15, "Boxplot Whisker Fences Extraction",
         "Calculate the exact upper and lower Tukey fences for `profit` and determine what percentage of orders lie beyond them.",
         "`df['profit']`",
         "# Starter code\nlower_fence, upper_fence = 0, 0\n",
         "q1, q3 = profit.quantile([0.25, 0.75]); iqr = q3 - q1; fences = q1 - 1.5*iqr, q3 + 1.5*iqr.",
         "Exact fence bounds and outlier percentage.",
         """q1 = df['profit'].quantile(0.25)
q3 = df['profit'].quantile(0.75)
iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
outlier_mask = (df['profit'] < lower_fence) | (df['profit'] > upper_fence)
outlier_pct = outlier_mask.mean() * 100
print(f"Tukey Fences: Lower = ${lower_fence:.2f} | Upper = ${upper_fence:.2f}")
print(f"Transactions Outside Fences: {outlier_mask.sum():,} ({outlier_pct:.2f}%)")
assert outlier_pct > 5.0""",
         "Quantifies the volume of transactions that box plot graphics will render as outlier dots.",
         "Treating Tukey fences as truncation thresholds to delete rows.",
         "Tukey fences assume symmetric tails; for heavily skewed data, consider adjusted box plot fences (Hubert & Vandervieren)."),

        (16, "Bimodal Peak Location Identifier",
         "Programmatically find the approximate locations of the two age peaks using histogram bin center argmax.",
         "`df['customer_age']`",
         "# Starter code\npeak1_age, peak2_age = 0, 0\n",
         "Divide into two age segments: <42 and >=42, and find mode in each.",
         "Identified dual peaks near ~30 and ~52 years.",
         """age_s = df['customer_age'].dropna()
peak1_age = age_s[age_s < 42].mode().iloc[0]
peak2_age = age_s[age_s >= 42].mode().iloc[0]
print(f"Detected Age Mode 1: {peak1_age:.0f} years")
print(f"Detected Age Mode 2: {peak2_age:.0f} years")
assert 27 <= peak1_age <= 33
assert 50 <= peak2_age <= 55""",
         "Mathematically locates the demographic centroids of the two buyer populations.",
         "Reporting a single dataset-wide mean age (42 years) which actually sits in the valley between the two true modes!",
         "The average customer does not exist in multimodal distributions. You must segment by mode.")
    ]

    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_univariate:
        cells.append(('markdown', f"""### Exercise {qid}: {title}
**Objective**: Master univariate distribution inspection and statistical diagnostics.  
**Problem**: {prob}  
**Context**: {ctx}  
**Starter Code**:
```python
{starter}
```
**Hint**: {hint}  
**Expected Result**: {exp}
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Statistical Interpretation**: {interp}  
**Common Mistake**: {mist}  
**Professional Insight**: {ins}
"""))

    # Exercises 17 to 25: Bivariate Analysis
    cells.append(('markdown', """---
### Category C: Bivariate Analysis (Exercises 17 to 25)
"""))

    ex_bivariate = [
        (17, "Operating Margin Disparity Across Geographies",
         "Calculate the aggregate operating margin percentage (Total Profit / Total Sales * 100) for each of the 5 regions.",
         "`df` master retail dataset.",
         "# Starter code\nregional_margin = None\n",
         "Group by 'region' and compute sum(profit) / sum(sales) * 100.",
         "Series of operating margins by region.",
         """reg_perf = df.groupby('region').agg({'sales': 'sum', 'profit': 'sum'})
regional_margin = (reg_perf['profit'] / reg_perf['sales']) * 100
regional_margin = regional_margin.sort_values(ascending=False)
print("=== REGIONAL OPERATING MARGINS (%) ===")
for r, m in regional_margin.items():
    print(f"  Region {r:8s}: {m:.2f}%")
assert len(regional_margin) == 5""",
         "Compares regional performance using aggregate margin ratios rather than unweighted row averages.",
         "Computing the mean of `profit/sales` across rows, which heavily biases toward small orders.",
         "Ratio of sums is economically meaningful; mean of ratios is statistically biased."),

        (18, "Discount Elasticity of Profitability",
         "Calculate the mean profit and unprofitability rate across 5 discrete discount tiers: [0%, 10%], (10%, 20%], (20%, 35%], (35%, 50%], (50%, 70%].",
         "`df[['discount', 'profit']]`",
         "# Starter code\ndisc_tier_stats = None\n",
         "Use pd.cut on df['discount']. Group by tier and compute mean profit and (profit < 0) rate.",
         "Table showing steep profit collapse as discount expands.",
         """bins = [-0.01, 0.10, 0.20, 0.35, 0.50, 0.75]
labels = ['0-10%', '10-20%', '20-35%', '35-50%', '>50%']
df_tier = df[['discount', 'profit']].copy()
df_tier['tier'] = pd.cut(df_tier['discount'].fillna(0), bins=bins, labels=labels)
disc_tier_stats = df_tier.groupby('tier').agg(
    Avg_Profit=('profit', 'mean'),
    Loss_Rate=('profit', lambda p: (p < 0).mean() * 100)
)
print("=== PROFITABILITY ACROSS DISCOUNT TIERS ===")
display(round(disc_tier_stats, 2))
assert disc_tier_stats.loc['>50%', 'Avg_Profit'] < 0""",
         "Empirically proves that discounting past 35% converts a profitable business model into an unsustainable loss-making operation.",
         "Assuming higher sales volume from discounting will automatically compensate for negative per-unit margins.",
         "Volume cannot fix negative unit economics. This table provides executive justification for discount guardrails."),

        (19, "Customer Return Propensity by Channel and Category",
         "Construct a heatmap pivot table displaying the return percentage for each combination of `sales_channel` and `category`.",
         "`df` master retail dataset.",
         "# Starter code\nret_pivot = None\n",
         "Use df.pivot_table(index='sales_channel', columns='category', values='returned', aggfunc='mean') * 100.",
         "Pivot table displaying return rates across all channel-category pairs.",
         """ret_pivot = df.pivot_table(index='sales_channel', columns='category', 
                               values='returned', aggfunc='mean') * 100
print("=== RETURN RATE (%) BY CHANNEL & CATEGORY ===")
display(round(ret_pivot, 2))
assert ret_pivot.loc['Online', 'Apparel'] > 15.0""",
         "Isolates the specific intersection of highest reverse logistics friction: Online Apparel orders.",
         "Looking at channel returns in aggregate without cross-referencing product category mix.",
         "Online return rates in apparel are universally elevated due to customers ordering multiple sizes for home try-on."),

        (20, "Detecting Non-Linearity: Pearson vs. Spearman Divergence",
         "Create a simulated monotonic non-linear feature $Y = X^3$ and compare Pearson and Spearman correlations.",
         "Synthetic demonstration array.",
         "# Starter code\nx_arr = np.linspace(1, 100, 1000)\n",
         "Compute np.corrcoef and scipy/pandas spearman correlation.",
         "Spearman rho = 1.0 while Pearson r < 0.85.",
         """x_sim = np.linspace(1, 50, 500)
y_sim = x_sim ** 3
df_sim = pd.DataFrame({'x': x_sim, 'y': y_sim})
r_p = df_sim['x'].corr(df_sim['y'], method='pearson')
r_s = df_sim['x'].corr(df_sim['y'], method='spearman')
print(f"Pearson r : {r_p:.4f} (Underestimates perfect monotonic relationship)")
print(f"Spearman r: {r_s:.4f} (Correctly captures perfect monotonicity)")
assert r_s > 0.999
assert r_p < 0.95
assert r_s > r_p""",
         "Spearman rank correlation evaluates whether ranks move together, making it invariant to monotonic transformations.",
         "Assuming a low Pearson correlation implies no relationship when a strong non-linear monotonic relationship exists.",
         "Always calculate both Pearson and Spearman. When Spearman >> Pearson, investigate power-law or log-linear forms."),

        (21, "Shipping Surcharge Burden on Low-Value Orders",
         "Compute the Freight Burden Ratio (shipping_cost / sales * 100) across sales quartiles.",
         "`df[['sales', 'shipping_cost']]`",
         "# Starter code\nfreight_burden = None\n",
         "Create sales quartiles with pd.qcut. Group and compute mean of shipping_cost / sales * 100.",
         "Table showing massive freight burden on bottom quartile sales.",
         """df_ship = df[['sales', 'shipping_cost']].dropna().copy()
df_ship['sales_quartile'] = pd.qcut(df_ship['sales'], q=4, labels=['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)'])
df_ship['freight_ratio'] = (df_ship['shipping_cost'] / df_ship['sales']) * 100
freight_burden = df_ship.groupby('sales_quartile')['freight_ratio'].agg(['mean', 'median'])
print("=== FREIGHT BURDEN RATIO (%) BY SALES QUARTILE ===")
display(round(freight_burden, 2))
assert freight_burden.loc['Q1 (Lowest)', 'mean'] > 15.0""",
         "Reveals that on small orders (Q1), shipping eats over 15% of gross revenue, explaining negative operating profits.",
         "Evaluating shipping cost in raw dollar terms without dividing by order value.",
         "E-commerce businesses enforce minimum order thresholds precisely to mitigate this freight burden on low-margin orders."),

        (22, "Rating Disparity Between Retained and Returned Orders",
         "Calculate the median and mean customer rating for orders that were retained vs. orders that were returned.",
         "`df[['returned', 'customer_rating']]`",
         "# Starter code\nrating_by_return = None\n",
         "Group by 'returned' and compute mean and median of customer_rating.",
         "Summary table showing lower ratings for returned orders.",
         """rating_by_return = df.groupby('returned')['customer_rating'].agg(
    Mean_Rating='mean',
    Median_Rating='median',
    Count='count'
)
rating_by_return.index = ['Retained (0)', 'Returned (1)']
print("=== CUSTOMER RATING BY RETURN OUTCOME ===")
display(round(rating_by_return, 2))
assert rating_by_return.loc['Returned (1)', 'Mean_Rating'] < rating_by_return.loc['Retained (0)', 'Mean_Rating']""",
         "Confirms a statistically significant drop in customer satisfaction when products require return processing.",
         "Assuming the rating caused the return, rather than dissatisfaction with the product driving both.",
         "Negative customer reviews are a leading indicator of emerging product defects and return spikes."),

        (23, "Average Order Value (AOV) by Customer Segment",
         "Determine which customer segment generates the highest Average Order Value (AOV) and highest total order volume.",
         "`df` master retail dataset.",
         "# Starter code\nseg_summary = None\n",
         "Group by 'customer_segment' and aggregate sales mean and count.",
         "Segment profile table.",
         """seg_summary = df.groupby('customer_segment').agg(
    Order_Count=('transaction_id', 'count'),
    AOV=('sales', 'mean'),
    Total_Sales=('sales', 'sum')
)
seg_summary['Order_Share_%'] = (seg_summary['Order_Count'] / len(df)) * 100
seg_summary = seg_summary.sort_values(by='Total_Sales', ascending=False)
print("=== CUSTOMER SEGMENT COMMERCIAL SUMMARY ===")
display(round(seg_summary, 2))
assert seg_summary.loc['Consumer', 'Order_Count'] > 50000""",
         "Consumer represents the highest aggregate volume (~52%), but Corporate and Home Office maintain comparable AOVs.",
         "Focusing exclusively on high-AOV segments while neglecting the total revenue volume of mid-AOV tiers.",
         "A balanced commercial strategy nurtures high-volume retail consumer bases while servicing high-margin enterprise accounts."),

        (24, "Cross-Tabulation Proportions: Channel by Payment Method",
         "Compute the row-normalized crosstab of `sales_channel` vs. `payment_method` to evaluate checkout method preferences.",
         "`df[['sales_channel', 'payment_method']]`",
         "# Starter code\nchan_pay_cross = None\n",
         "pd.crosstab(df['sales_channel'], df['payment_method'], normalize='index') * 100.",
         "Normalized percentage matrix.",
         """chan_pay_cross = pd.crosstab(df['sales_channel'], df['payment_method'], normalize='index') * 100
print("=== PAYMENT METHOD SHARE BY SALES CHANNEL (%) ===")
display(round(chan_pay_cross, 2))
assert chan_pay_cross.loc['In-Store', 'Cash'] > chan_pay_cross.loc['Online', 'Cash']""",
         "Illustrates channel-specific payment constraints: Cash represents a larger share In-Store, while Digital Wallets dominate Online.",
         "Reviewing raw count tables where high Online volumes mask checkout friction in physical stores.",
         "Payment gateway costs vary by method (credit cards fee ~2.5%, cash handling costs ~5-8%); channel mix impacts net margin."),

        (25, "Heteroscedasticity Quantification across Sales Deciles",
         "Calculate the standard deviation of `profit` within each decile of `sales` to prove variance expansion.",
         "`df[['sales', 'profit']]`",
         "# Starter code\nprofit_variance_by_sales = None\n",
         "Use pd.qcut on sales with q=10. Group and compute std() of profit.",
         "Monotonically expanding profit standard deviation across sales deciles.",
         """df_dec = df[['sales', 'profit']].copy()
df_dec['sales_decile'] = pd.qcut(df_dec['sales'], q=10, labels=[f"D{i}" for i in range(1, 11)])
profit_variance_by_sales = df_dec.groupby('sales_decile')['profit'].agg(['mean', 'std'])
print("=== PROFIT VARIABILITY ACROSS SALES DECILES ===")
display(round(profit_variance_by_sales, 2))
assert profit_variance_by_sales.loc['D10', 'std'] > 5 * profit_variance_by_sales.loc['D1', 'std']""",
         "Empirically proves severe heteroscedasticity: profit standard deviation expands over 5x from Decile 1 to Decile 10.",
         "Fitting ordinary least squares (OLS) linear regression without weighted least squares or log transformations.",
         "Heteroscedasticity violates the Gauss-Markov theorem, producing inefficient standard errors and invalid p-values.")
    ]

    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_bivariate:
        cells.append(('markdown', f"""### Exercise {qid}: {title}
**Objective**: Master bivariate relationship analysis and group disparities.  
**Problem**: {prob}  
**Context**: {ctx}  
**Starter Code**:
```python
{starter}
```
**Hint**: {hint}  
**Expected Result**: {exp}
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Statistical Interpretation**: {interp}  
**Common Mistake**: {mist}  
**Professional Insight**: {ins}
"""))

    return cells
