"""
part07_debugging_and_challenges.py - Week 7 Day 43
Sections 65-66: 30 Debugging Exercises and 20 Independent Challenges
Covering subtle pandas bugs, indexing traps, transform errors,
filter vs boolean indexing, and 20 multi-step unguided business challenges.
"""

def get_cells():
    cells = []

    # Section 65 Header
    cells.append(('markdown', """---

## 🪲 65. 30 Industrial Debugging Lab Exercises

In professional production environments, subtle statistical errors, index misalignment, and aggregation traps can silently corrupt reporting dashboards and machine learning features without raising runtime exceptions.

Below are **30 real-world broken code scenarios**. Each case follows our strict debugging diagnostic architecture:

```text
Broken Code ──► Problem Observed ──► Senior Diagnosis ──► Correct Code ──► Architectural Explanation
```"""))

    # Debugging 1-10
    debug_cases_1_10 = [
        (1, "Assigning `agg()` result directly back as a DataFrame column (Shape Mismatch)",
         """# BROKEN CODE:
df = pd.DataFrame({'dept': ['A', 'A', 'B'], 'val': [10, 20, 30]})
try:
    df['dept_mean'] = df.groupby('dept')['val'].agg('mean')
except Exception as e:
    print(f"Error: {e}")""",
         "Length mismatch or NaNs assigned due to index misalignment between 2 group rows and 3 DataFrame rows.",
         "`.agg()` reduces the dataset to 2 rows (one per department). Assigning a 2-element Series to a 3-row DataFrame fails or introduces NaNs.",
         """df = pd.DataFrame({'dept': ['A', 'A', 'B'], 'val': [10, 20, 30]})
# CORRECT CODE: Use transform() instead of agg()
df['dept_mean'] = df.groupby('dept')['val'].transform('mean')
display(df)""",
         "`.transform()` broadcasts the group mean back to the original row cardinality, preserving the parent DataFrame index."),

        (2, "Default Sample Variance vs Population Variance in Feature Scaling",
         """# BROKEN CODE:
sales = pd.Series([100.0, 200.0])
# Junior engineer expects population variance matching manual textbook formula (1 / N) * sum((x - mu)^2) = 2500
var_result = sales.var()
print(f"Result: {var_result}")""",
         "Result is 5,000.0 instead of the expected 2,500.0.",
         "Pandas defaults to `ddof=1` (sample variance, dividing by $N - 1 = 1$), whereas population variance divides by $N = 2$.",
         """sales = pd.Series([100.0, 200.0])
# CORRECT CODE: Explicitly set ddof=0 for population variance
var_result = sales.var(ddof=0)
print(f"Correct Population Variance: {var_result}")
assert var_result == 2500.0""",
         "Always explicitly specify `ddof=0` when matching population formulas or standardized ML scalers."),

        (3, "Using `.filter()` to filter rows instead of groups",
         """# BROKEN CODE:
df = pd.DataFrame({'region': ['East', 'East', 'West'], 'sales': [500, 1500, 300]})
# Goal: Keep transactions with sales > 400
try:
    filtered = df.groupby('region').filter(lambda g: g['sales'] > 400)
except Exception as e:
    print(f"Error: {e}")""",
         "TypeError: filter function returned a Series of booleans instead of a single scalar boolean.",
         "The predicate passed to `.filter()` on a GroupBy object must evaluate the ENTIRE group and return a single `True` or `False`.",
         """df = pd.DataFrame({'region': ['East', 'East', 'West'], 'sales': [500, 1500, 300]})
# CORRECT CODE: Row-level filtering requires boolean indexing, not groupby.filter()
filtered = df[df['sales'] > 400]
display(filtered)""",
         "Use boolean masking `df[df['col'] > threshold]` for row-level filtering. Reserve `.filter()` for group-level retention decisions."),

        (4, "Division by Zero in Coefficient of Variation",
         """# BROKEN CODE:
balances = pd.Series([-50.0, 50.0, -20.0, 20.0]) # Mean is exactly 0.0
cv = balances.std() / balances.mean()
print(f"CV: {cv}")""",
         "CV evaluates to `inf` or `-inf`, corrupting downstream analytical pipelines.",
         "When the sample mean is zero or near zero, dividing by the mean creates a catastrophic asymptotic explosion.",
         """balances = pd.Series([-50.0, 50.0, -20.0, 20.0])
# CORRECT CODE: Guard against zero mean
m = balances.mean()
cv = (balances.std() / m) if abs(m) > 1e-6 else np.nan
print(f"Safe CV: {cv}")
assert np.isnan(cv)""",
         "Always wrap Coefficient of Variation calculations in a defensive guard that returns `NaN` when $|\\bar{x}| < \\epsilon$."),

        (5, "Ties in Ranking Causing Unexpected Integer Skips",
         """# BROKEN CODE:
scores = pd.Series([100, 90, 90, 80])
# Developer wants rank tiers 1, 2, 3 without skipping numbers
ranks = scores.rank(ascending=False, method='min')
print(ranks.tolist())""",
         "Ranks produced are `[1.0, 2.0, 2.0, 4.0]`. Rank 3 is completely skipped!",
         "`method='min'` assigns the minimum rank of the tie group, but increments subsequent ranks by the tie cardinality.",
         """scores = pd.Series([100, 90, 90, 80])
# CORRECT CODE: Use method='dense' to ensure sequential, unbroken rank tiers
ranks = scores.rank(ascending=False, method='dense').astype(int)
print(f"Dense Ranks: {ranks.tolist()}")
assert ranks.tolist() == [1, 2, 2, 3]""",
         "`method='dense'` mirrors SQL `DENSE_RANK()`, guaranteeing continuous sequential integers without skipping."),

        (6, "Duplicate Bin Edges in `pd.qcut()` with Zero-Inflated Data",
         """# BROKEN CODE:
data = pd.Series([0, 0, 0, 0, 0, 10, 20, 50])
try:
    binned = pd.qcut(data, q=4)
except Exception as e:
    print(f"Error: {e}")""",
         "ValueError: Bin edges must be unique.",
         "When identical values span multiple quantile boundaries, the calculated bin edges collide (e.g., $Q_{0.25} = 0$ and $Q_{0.50} = 0$).",
         """data = pd.Series([0, 0, 0, 0, 0, 10, 20, 50])
# CORRECT CODE: Pass duplicates='drop'
binned = pd.qcut(data, q=4, duplicates='drop')
print("Successfully Binned:")
display(binned.value_counts())""",
         "Always pass `duplicates='drop'` to `pd.qcut` when processing zero-inflated or heavily tied transactional data."),

        (7, "Unweighted Average of Conversion Rates (Aggregation Bias)",
         """# BROKEN CODE:
df = pd.DataFrame({
    'channel': ['Direct', 'Affiliate'],
    'visitors': [1_000_000, 100],
    'conversions': [20_000, 50] # Direct rate: 2%, Affiliate rate: 50%
})
df['rate'] = df['conversions'] / df['visitors']
grand_rate = df['rate'].mean()
print(f"Reported Rate: {grand_rate * 100:.2f}%")""",
         "Reported rate is 26.00%, massively overstating overall company conversion performance.",
         "Taking the arithmetic mean of rates gives equal weight to Affiliate (100 visitors) and Direct (1,000,000 visitors).",
         """df = pd.DataFrame({
    'channel': ['Direct', 'Affiliate'],
    'visitors': [1_000_000, 100],
    'conversions': [20_000, 50]
})
# CORRECT CODE: Weighted grand rate = sum(conversions) / sum(visitors)
grand_rate = df['conversions'].sum() / df['visitors'].sum()
print(f"True Grand Conversion Rate: {grand_rate * 100:.4f}%")
assert grand_rate < 0.025""",
         "Rates and ratios must never be averaged directly; always aggregate the numerators and denominators independently."),

        (8, "MultiIndex Column Access Failure After Dictionary Aggregation",
         """# BROKEN CODE:
df = pd.DataFrame({'grp': ['A', 'B'], 'sales': [10, 20], 'profit': [2, 4]})
agg_df = df.groupby('grp').agg({'sales': ['sum', 'mean']})
try:
    print(agg_df['sales_sum'])
except Exception as e:
    print(f"Error: {e}")""",
         "KeyError: 'sales_sum' not found in columns.",
         "Dictionary aggregation generates a MultiIndex column structure: `('sales', 'sum')`.",
         """df = pd.DataFrame({'grp': ['A', 'B'], 'sales': [10, 20], 'profit': [2, 4]})
agg_df = df.groupby('grp').agg({'sales': ['sum', 'mean']})
# CORRECT CODE: Flatten MultiIndex columns or use named aggregation
agg_df.columns = [f"{c}_{f}" for c, f in agg_df.columns]
display(agg_df[['sales_sum', 'sales_mean']])""",
         "Flatten MultiIndex columns immediately after dictionary aggregation to avoid breaking downstream column selectors."),

        (9, "Small Group Standard Deviation Producing NaNs in Features",
         """# BROKEN CODE:
df = pd.DataFrame({'user': ['U1', 'U2', 'U2'], 'amt': [500.0, 100.0, 200.0]})
df['user_std'] = df.groupby('user')['amt'].transform('std')
print(df)""",
         "User U1 has `user_std = NaN`, causing downstream machine learning model pipelines to fail.",
         "Sample standard deviation requires $N \\ge 2$ ($N - 1$ degrees of freedom). Single-row groups produce $0 / 0 = \\text{NaN}$.",
         """df = pd.DataFrame({'user': ['U1', 'U2', 'U2'], 'amt': [500.0, 100.0, 200.0]})
# CORRECT CODE: Chain .fillna(0.0)
df['user_std'] = df.groupby('user')['amt'].transform('std').fillna(0.0)
display(df)
assert df.isna().sum().sum() == 0""",
         "Always impute single-observation standard deviation features with 0.0 or a population baseline."),

        (10, "Chained Assignment Warning when Creating Statistical Outlier Flags",
         """# BROKEN CODE:
df = pd.DataFrame({'sales': [10, 20, 1000]})
subset = df[df['sales'] > 100]
# Warning: SettingWithCopyWarning
subset['is_outlier'] = True""",
         "`SettingWithCopyWarning` triggered; assignment may not modify the original DataFrame.",
         "Modifying a slice obtained from boolean indexing can mutate a temporary view rather than the source DataFrame.",
         """df = pd.DataFrame({'sales': [10, 20, 1000]})
# CORRECT CODE: Use .loc on the primary DataFrame or explicitly .copy() the slice
df.loc[df['sales'] > 100, 'is_outlier'] = True
df['is_outlier'] = df['is_outlier'].fillna(False)
display(df)""",
         "Use `.loc[mask, column]` directly on the primary DataFrame to guarantee safe, deterministic mutations.")
    ]

    for idx, (num, title, broken, prob, diag, correct, expl) in enumerate(debug_cases_1_10):
        cells.append(('markdown', f"""### 🛠️ Debug Case {num}: {title}
* **Problem**: {prob}
* **Diagnosis**: {diag}"""))
        cells.append(('code', f"# Debug Case {num}\n" + broken))
        cells.append(('markdown', f"* **Fix & Verified Code**:"))
        cells.append(('code', correct))
        cells.append(('markdown', f"* **Architectural Explanation**: {expl}"))

    # Debugging 11-20
    debug_cases_11_20 = [
        (11, "Global Z-Score Mistaken for Group Z-Score",
         """# BROKEN CODE:
df = pd.DataFrame({
    'category': ['Software', 'Software', 'Consulting', 'Consulting'],
    'deal_size': [10000, 12000, 500, 600]
})
# Developer calculates global zscore thinking it shows category outperformance
df['zscore'] = (df['deal_size'] - df['deal_size'].mean()) / df['deal_size'].std()
print(df[['category', 'deal_size', 'zscore']])""",
         "Consulting deals receive negative z-scores despite being normal within Consulting.",
         "A global z-score measures distance from the grand mean, ignoring category context.",
         """df = pd.DataFrame({
    'category': ['Software', 'Software', 'Consulting', 'Consulting'],
    'deal_size': [10000, 12000, 500, 600]
})
# CORRECT CODE: Group-wise z-score via transform
c_m = df.groupby('category')['deal_size'].transform('mean')
c_s = df.groupby('category')['deal_size'].transform('std')
df['category_zscore'] = (df['deal_size'] - c_m) / c_s
display(df)""",
         "Group z-scores standardize observations within each sub-population independently."),

        (12, "Index Misalignment in Custom Aggregation Lambda",
         """# BROKEN CODE:
df = pd.DataFrame({'grp': ['A', 'A', 'B'], 'x': [10, 20, 30], 'y': [1, 2, 3]})
try:
    res = df.groupby('grp')['x'].agg(lambda s: (s * df['y']).sum())
except Exception as e:
    print(f"Error: {e}")""",
         "Calculates incorrect cross-product or misaligns when index is shuffled.",
         "Referencing `df['y']` directly inside a lambda on `df.groupby('grp')['x']` can cause index mismatch.",
         """df = pd.DataFrame({'grp': ['A', 'A', 'B'], 'x': [10, 20, 30], 'y': [1, 2, 3]})
# CORRECT CODE: Apply to DataFrame or pass indices explicitly
res = df.groupby('grp').apply(lambda g: (g['x'] * g['y']).sum(), include_groups=False)
display(res)""",
         "When cross-column calculation is required, apply the custom function to the whole DataFrame group."),

        (13, "Misunderstanding Bowley's Skewness Boundaries",
         """# BROKEN CODE:
q1, q2, q3 = 10, 20, 30
# Formula typo: denominator q3 + q1 instead of q3 - q1
bowley_skew = (q3 + q1 - 2 * q2) / (q3 + q1)
print(f"Skew: {bowley_skew}")""",
         "Denominator is incorrect, yielding invalid skewness bounds.",
         "Bowley's skewness denominator is the Interquartile Range ($Q_3 - Q_1$), normalizing to $[-1, 1]$.",
         """q1, q2, q3 = 10, 20, 30
# CORRECT CODE: Denominator is Q3 - Q1
bowley_skew = (q3 + q1 - 2 * q2) / (q3 - q1)
print(f"Correct Bowley Skewness: {bowley_skew}")
assert bowley_skew == 0.0""",
         "Bowley's skewness measures relative quartile asymmetry normalized by IQR."),

        (14, "Calculating Tukey Fences on Negative Scales Without Physical Clamping",
         """# BROKEN CODE:
prices = pd.Series([2.0, 5.0, 8.0, 15.0, 30.0])
q1, q3 = prices.quantile(0.25), prices.quantile(0.75)
iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
print(f"Lower Fence: {lower_fence}") # Evaluates to negative price!""",
         "Lower fence is negative (-10.0), which is physically impossible for retail product prices.",
         "Tukey's formula does not inherently know physical variable boundaries.",
         """prices = pd.Series([2.0, 5.0, 8.0, 15.0, 30.0])
q1, q3 = prices.quantile(0.25), prices.quantile(0.75)
iqr = q3 - q1
# CORRECT CODE: Clamp lower fence by domain minimum
lower_fence = max(0.0, q1 - 1.5 * iqr)
print(f"Physical Lower Fence: {lower_fence}")
assert lower_fence == 0.0""",
         "Always clamp Tukey outlier fences to physical domain limits (e.g. 0 for prices, 0% for rates)."),

        (15, "Inverting Percentile Direction for Latency KPIs",
         """# BROKEN CODE:
latencies = pd.Series([12, 15, 20, 100])
# Goal: Best servers should have highest percentile rank
ranks = latencies.rank(pct=True, ascending=True)
print(ranks.tolist())""",
         "Fastest server (12ms) receives rank 0.25; slowest server (100ms) receives rank 1.0.",
         "When lower is better, `ascending=True` gives worst performers the highest percentile.",
         """latencies = pd.Series([12, 15, 20, 100])
# CORRECT CODE: Use ascending=False so fastest server gets 1.0 (Top 100%)
ranks = latencies.rank(pct=True, ascending=False)
print(f"Server Percentile Standings: {ranks.tolist()}")
assert ranks.iloc[0] == 1.0""",
         "Carefully audit ranking direction for operational KPIs where lower values represent superior performance."),

        (16, "Averaging Medians Across Groups",
         """# BROKEN CODE:
df = pd.DataFrame({
    'dept': ['A', 'A', 'A', 'B', 'B'],
    'salary': [50000, 52000, 54000, 100000, 110000]
})
med_a = df[df['dept']=='A']['salary'].median()
med_b = df[df['dept']=='B']['salary'].median()
grand_median_estimate = (med_a + med_b) / 2
print(f"Estimate: {grand_median_estimate}")""",
         "Estimate ($78,500) diverges wildly from true overall sample median ($54,000).",
         "The median of medians is not the median of the pooled sample; medians cannot be linearly combined.",
         """df = pd.DataFrame({
    'dept': ['A', 'A', 'A', 'B', 'B'],
    'salary': [50000, 52000, 54000, 100000, 110000]
})
# CORRECT CODE: Calculate true median on the pooled Series
true_median = df['salary'].median()
print(f"True Grand Median: {true_median}")
assert true_median == 54000""",
         "Never average medians or quantiles across groups; always compute order statistics from the pooled data."),

        (17, "Confusing Group Counts: `count()` vs `size()` on Null Keys",
         """# BROKEN CODE:
df = pd.DataFrame({'store': ['S1', 'S1', 'S2'], 'promo': ['A', np.nan, 'B']})
# Developer wants total orders per store, uses count()
order_counts = df.groupby('store')['promo'].count()
print(order_counts.tolist())""",
         "Store S1 reports 1 order instead of 2.",
         "`.count()` ignores `NaN` values, undercounting total rows in groups with missing attributes.",
         """df = pd.DataFrame({'store': ['S1', 'S1', 'S2'], 'promo': ['A', np.nan, 'B']})
# CORRECT CODE: Use size() for total row cardinality
order_counts = df.groupby('store').size()
print(f"True Store Row Counts: {order_counts.tolist()}")
assert order_counts.loc['S1'] == 2""",
         "Use `.size()` for group volume and reserve `.count()` strictly for non-null audits."),

        (18, "Sorting Before Group Rank Unnecessarily",
         """# BROKEN CODE:
df = pd.DataFrame({'cat': ['A', 'B', 'A', 'B'], 'val': [10, 40, 20, 30]})
# Developer manually sorts and uses cumcount() thinking rank() requires sorted inputs
df = df.sort_values(by=['cat', 'val'], ascending=[True, False])
df['rank'] = df.groupby('cat').cumcount() + 1""",
         "Breaks when values have ties; does not support standard ranking tie strategies.",
         "`Series.rank()` does not require pre-sorted DataFrames and handles ties natively.",
         """df = pd.DataFrame({'cat': ['A', 'B', 'A', 'B'], 'val': [10, 40, 20, 30]})
# CORRECT CODE: Directly use groupby().rank()
df['rank'] = df.groupby('cat')['val'].rank(ascending=False, method='dense').astype(int)
display(df)""",
         "Never use `cumcount()` for ranking; `rank()` is fully vectorized and tie-aware."),

        (19, "Infinite Values Produced by Min-Max Scaling on Zero-Variance Groups",
         """# BROKEN CODE:
df = pd.DataFrame({'batch': ['B1', 'B1', 'B2', 'B2'], 'val': [5.0, 5.0, 10.0, 20.0]})
# Batch B1 has zero variance (min == max)
g_min = df.groupby('batch')['val'].transform('min')
g_max = df.groupby('batch')['val'].transform('max')
scaled = (df['val'] - g_min) / (g_max - g_min)
print(scaled.tolist())""",
         "Batch B1 produces `NaN` because of division by zero ($0.0 / 0.0$).",
         "When all values in a group are identical, `max - min = 0`, causing zero division.",
         """df = pd.DataFrame({'batch': ['B1', 'B1', 'B2', 'B2'], 'val': [5.0, 5.0, 10.0, 20.0]})
g_min = df.groupby('batch')['val'].transform('min')
g_max = df.groupby('batch')['val'].transform('max')
diff = g_max - g_min
# CORRECT CODE: Use np.where to assign 0.5 (neutral midpoint) when variance is 0
scaled = np.where(diff > 1e-6, (df['val'] - g_min) / diff, 0.5)
print(f"Safe Scaled Values: {scaled.tolist()}")
assert not np.isnan(scaled).any()""",
         "Always guard group min-max scaling against zero-variance partitions."),

        (20, "Misunderstanding Kurtosis Benchmark (Normal = 0 vs Normal = 3)",
         """# BROKEN CODE:
s = pd.Series(rng.normal(0, 1, size=10000))
k = s.kurt()
# Junior analyst asserts kurtosis is 3.0 because textbook says normal kurtosis = 3
print(f"Calculated Kurtosis: {k:.2f}")""",
         "Asserting `k == 3.0` fails catastrophically; output is ~0.0.",
         "Pandas implements Fisher's Excess Kurtosis, subtracting 3.0 so standard normal kurtosis $= 0.0$.",
         """s = pd.Series(rng.normal(0, 1, size=10000))
k = s.kurt()
# CORRECT CODE: Test against 0.0 for excess kurtosis
print(f"Excess Kurtosis (Gaussian Benchmark ~ 0): {k:.4f}")
assert abs(k) < 0.2""",
         "Recognize that Pandas, SciPy, and modern software compute Excess Kurtosis ($K_{\\text{excess}} = K - 3$).")
    ]

    for idx, (num, title, broken, prob, diag, correct, expl) in enumerate(debug_cases_11_20):
        cells.append(('markdown', f"""### 🛠️ Debug Case {num}: {title}
* **Problem**: {prob}
* **Diagnosis**: {diag}"""))
        cells.append(('code', f"# Debug Case {num}\n" + broken))
        cells.append(('markdown', f"* **Fix & Verified Code**:"))
        cells.append(('code', correct))
        cells.append(('markdown', f"* **Architectural Explanation**: {expl}"))

    # Debugging 21-30
    debug_cases_21_30 = [
        (21, "Loss of Group Cardinality Metadata when Using `.apply()` Unnecessarily",
         "Slow execution and index destruction when using `apply()` instead of `transform()`.",
         "`apply()` forces Python bytecode interpretation; `transform()` executes in C.",
         """df = pd.DataFrame({'g': ['A', 'A', 'B'], 'v': [1, 2, 3]})
# Fast and vectorized
df['mean_v'] = df.groupby('g')['v'].transform('mean')
display(df)""",
         "Never use `.apply()` for simple column aggregations or broadcasting; use `.transform()`."),

        (22, "Ignoring Observed=False in Categorical Grouping in Modern Pandas",
         "Unexpected empty category rows appearing in groupby outputs.",
         "Categorical keys in Pandas include unobserved levels by default in some methods.",
         """df = pd.DataFrame({'cat': pd.Categorical(['A', 'B'], categories=['A', 'B', 'C']), 'v': [1, 2]})
res = df.groupby('cat', observed=True)['v'].sum()
display(res)""",
         "Always explicitly set `observed=True` or `observed=False` on categorical groupby operations."),

        (23, "Mean of Ratios vs Ratio of Means in Inventory Turnover",
         "Averaging order turnover ratios distorts company-wide inventory velocity.",
         "Order velocity must be computed as aggregate COGS / aggregate Inventory.",
         """df = pd.DataFrame({'cogs': [1000, 50000], 'inv': [500, 10000]})
true_turnover = df['cogs'].sum() / df['inv'].sum()
print(f"True Turnover: {true_turnover:.2f}x")""",
         "Financial turnover ratios must be aggregated from component sums."),

        (24, "Applying Quantiles to Empty or All-NaN Groups",
         "Pipeline crashes with ValueError or emits silent all-NaN DataFrame.",
         "Groups with zero valid rows cannot compute quantiles.",
         """df = pd.DataFrame({'g': ['A', 'B'], 'v': [np.nan, 10.0]})
res = df.groupby('g')['v'].agg(lambda s: s.dropna().quantile(0.5) if len(s.dropna()) > 0 else np.nan)
display(res)""",
         "Defensive custom quantiles must verify `len(s.dropna()) > 0`."),

        (25, "Mutating Group Objects Inside Custom Transforms",
         "Side-effect bugs where source data is modified during grouped operations.",
         "Custom functions passed to groupby must be pure, non-mutating functions.",
         """df = pd.DataFrame({'g': ['A', 'A'], 'v': [1, 2]})
res = df.groupby('g')['v'].transform(lambda s: s * 2)
display(res)""",
         "Ensure groupby functions are strictly pure functions."),

        (26, "Using `qcut` on Data with Fewer Unique Values than Requested Bins",
         "ValueError when requesting 10 deciles on data with only 4 unique values.",
         "Quantile binning requires at least $q$ distinct quantiles.",
         """data = pd.Series([1, 2, 3, 4])
binned = pd.qcut(data, q=min(len(data.unique()), 4), duplicates='drop')
display(binned.value_counts())""",
         "Bound requested bins by `len(series.unique())`."),

        (27, "Percentile Rank Boundary Artifacts: 0.0 vs 1.0",
         "Developer assumes minimum rank is 0.0, but `rank(pct=True)` minimum is $1/N$.",
         "Pandas `rank(pct=True)` returns values in $(0, 1]$.",
         """s = pd.Series([10, 20, 30])
pct = s.rank(pct=True)
print(f"Min pct: {pct.min()} (Not 0.0!)")""",
         "Remember that empirical percentile ranks start at $1/N$."),

        (28, "Incorrectly Computing Group IQR via Vectorized Subtraction",
         "Computing `q75 - q25` incorrectly across groups.",
         "Compute quantiles inside `.agg()` or `.transform()`.",
         """df = pd.DataFrame({'g': ['A', 'A', 'B', 'B'], 'v': [1, 5, 10, 20]})
iqr_res = df.groupby('g')['v'].agg(lambda s: s.quantile(0.75) - s.quantile(0.25))
display(iqr_res)""",
         "Compute IQR as a single composite aggregator per group."),

        (29, "Zero Degrees of Freedom Warning in Variance of Size-1 Groups",
         "Runtime warning and `NaN` produced for single-item groups.",
         "Bessel's correction fails on $N=1$.",
         """s = pd.Series([42.0])
v = s.var(ddof=0) # Set ddof=0 if single item variance must evaluate to 0.0
print(f"Single Item Variance: {v}")""",
         "Set `ddof=0` or catch `NaN` when group size can be 1."),

        (30, "Chaining Rank Operations Inefficiently",
         "Sorting DataFrame three times to compute multiple rank metrics.",
         "Compute all ranks directly from the source Series in parallel.",
         """df = pd.DataFrame({'sales': [100, 200, 300]})
df['rank_min'] = df['sales'].rank(method='min')
df['rank_dense'] = df['sales'].rank(method='dense')
display(df)""",
         "Pandas `rank()` executes in parallel C loops without sorting the parent DataFrame.")
    ]

    for idx, (num, title, prob, diag, correct, expl) in enumerate(debug_cases_21_30):
        cells.append(('markdown', f"""### 🛠️ Debug Case {num}: {title}
* **Problem**: {prob}
* **Diagnosis**: {diag}"""))
        cells.append(('code', correct))
        cells.append(('markdown', f"* **Architectural Explanation**: {expl}"))

    # Section 66: 20 Independent Challenges
    cells.append(('markdown', """---

## 🏆 66. 20 Independent Analytical Challenges

In this section, **you must choose the right Pandas tool yourself**. No specific operation (`agg`, `transform`, `filter`, `rank`, `qcut`) is prescribed.

Difficulty levels:
* **Intermediate**: Challenges 1–5
* **Advanced**: Challenges 6–12
* **Expert**: Challenges 13–20"""))

    # Challenges 1-5 (Intermediate)
    challenges_1_5 = [
        (1, "Customer Revenue Outperformance Flag",
         "Flag all orders that exceeded the customer's personal average order value by at least 50%.",
         """df_c1 = pd.DataFrame({
    'cust': ['C1', 'C1', 'C1', 'C2', 'C2'],
    'order_val': [100, 120, 250, 500, 520]
})
# Complete solution:
cust_mean = df_c1.groupby('cust')['order_val'].transform('mean')
df_c1['is_50pct_outperformer'] = df_c1['order_val'] >= 1.5 * cust_mean
display(df_c1)
assert df_c1.loc[2, 'is_50pct_outperformer'] == True
assert df_c1.loc[0, 'is_50pct_outperformer'] == False"""),

        (2, "Territory Market Share Matrix",
         "Calculate each rep's percentage contribution to their territory's total sales.",
         """df_c2 = pd.DataFrame({
    'territory': ['T1', 'T1', 'T2', 'T2'],
    'rep': ['Alice', 'Bob', 'Charlie', 'Dana'],
    'sales': [300, 700, 200, 800]
})
# Complete solution:
t_totals = df_c2.groupby('territory')['sales'].transform('sum')
df_c2['market_share_pct'] = (df_c2['sales'] / t_totals) * 100
display(df_c2)
assert df_c2.loc[1, 'market_share_pct'] == 70.0"""),

        (3, "Top 1 Deal per Industry",
         "Identify the single largest deal in each industry sector without loops.",
         """df_c3 = pd.DataFrame({
    'sector': ['Finance', 'Finance', 'Healthcare', 'Healthcare'],
    'deal_id': ['D1', 'D2', 'D3', 'D4'],
    'amount': [5000, 8000, 3000, 4500]
})
# Complete solution:
top1 = df_c3[df_c3.groupby('sector')['amount'].rank(ascending=False, method='first') == 1]
display(top1)
assert set(top1['deal_id']) == {'D2', 'D4'}"""),

        (4, "High-Capacity Warehouse Filter",
         "Keep only warehouses that handled at least 3 shipments and whose total shipped units exceed 1,000.",
         """df_c4 = pd.DataFrame({
    'wh': ['W1', 'W1', 'W1', 'W2', 'W2'],
    'units': [400, 400, 300, 600, 500]
})
# Complete solution:
filtered_wh = df_c4.groupby('wh').filter(lambda g: len(g) >= 3 and g['units'].sum() > 1000)
display(filtered_wh)
assert set(filtered_wh['wh']) == {'W1'}"""),

        (5, "Quartile Performance Score",
         "Assign each product a quartile score Q1 to Q4 based on sales velocity.",
         """df_c5 = pd.DataFrame({
    'sku': [f"SKU-{i}" for i in range(8)],
    'velocity': [12, 18, 25, 30, 42, 55, 70, 95]
})
# Complete solution:
df_c5['velocity_quartile'] = pd.qcut(df_c5['velocity'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
display(df_c5)
assert df_c5.loc[7, 'velocity_quartile'] == 'Q4'""")
    ]

    for num, title, desc, code in challenges_1_5:
        cells.append(('markdown', f"""### 🏆 Challenge {num} (Intermediate): {title}
* **Requirement**: {desc}"""))
        cells.append(('code', code))

    # Challenges 6-12 (Advanced)
    challenges_6_12 = [
        (6, "Local Standardized Score with Anomaly Flags",
         "Compute local z-score within device model and flag records where $|z| > 1.7$.",
         """df_c6 = pd.DataFrame({
    'model': ['M1']*5 + ['M2']*5,
    'temp': [20, 21, 20, 22, 50, 40, 41, 39, 42, 90]
})
# Complete solution:
m_mean = df_c6.groupby('model')['temp'].transform('mean')
m_std = df_c6.groupby('model')['temp'].transform('std')
df_c6['local_z'] = (df_c6['temp'] - m_mean) / m_std
df_c6['is_anomaly'] = df_c6['local_z'].abs() > 1.7
display(df_c6[df_c6['is_anomaly']])
assert df_c6['is_anomaly'].sum() == 2"""),

        (7, "Relative Decile Cohort Index",
         "Rank customer spend within acquisition cohort as a decile (1 to 10).",
         """df_c7 = pd.DataFrame({
    'cohort': ['2026-Q1']*10 + ['2026-Q2']*10,
    'spend': list(range(10, 110, 10)) + list(range(100, 1100, 100))
})
# Complete solution:
df_c7['cohort_decile'] = (
    df_c7.groupby('cohort')['spend']
         .rank(pct=True)
         .apply(lambda p: math.ceil(p * 10))
)
display(df_c7.head(5))
assert df_c7['cohort_decile'].max() == 10"""),

        (8, "Simpson's Paradox Automated Audit",
         "Write a function that detects whether subgroup conversion rank contradicts aggregate conversion rank.",
         """df_c8 = pd.DataFrame({
    'group': ['A', 'A', 'B', 'B'],
    'stratum': ['S1', 'S2', 'S1', 'S2'],
    'conv': [20, 80, 5, 90],
    'total': [100, 100, 50, 100]
})
# Complete solution:
df_c8['rate'] = df_c8['conv'] / df_c8['total']
sub_ranks = df_c8.groupby('stratum')['rate'].rank(ascending=False)
agg = df_c8.groupby('group')[['conv', 'total']].sum()
agg['agg_rate'] = agg['conv'] / agg['total']
display(agg)"""),

        (9, "Volume-Weighted Standard Deviation",
         "Compute volume-weighted standard deviation across production facilities.",
         """df_c9 = pd.DataFrame({
    'facility': ['F1', 'F1', 'F2', 'F2'],
    'price': [10.0, 12.0, 20.0, 25.0],
    'vol': [100, 200, 50, 150]
})
# Complete solution:
def weighted_std(df, val_col, wt_col):
    v, w = df[val_col], df[wt_col]
    w_avg = np.average(v, weights=w)
    variance = np.average((v - w_avg)**2, weights=w)
    return np.sqrt(variance)

res_c9 = df_c9.groupby('facility').apply(lambda g: weighted_std(g, 'price', 'vol'), include_groups=False)
display(res_c9.to_frame(name='weighted_std'))"""),

        (10, "Adaptive Percentile Dynamic Pricing Floor",
         "Calculate dynamic pricing floors set to the 25th percentile of sales in each category.",
         """df_c10 = pd.DataFrame({
    'category': ['CatA']*4 + ['CatB']*4,
    'price': [50, 60, 70, 80, 200, 220, 240, 300]
})
# Complete solution:
df_c10['dynamic_floor'] = df_c10.groupby('category')['price'].transform(lambda s: s.quantile(0.25))
display(df_c10)
assert df_c10.loc[0, 'dynamic_floor'] == 57.5"""),

        (11, "Multi-Key Cross-Entropy Segment Ranking",
         "Rank store performance across Region x Store Format cross-sections.",
         """df_c11 = pd.DataFrame({
    'region': ['East', 'East', 'East', 'West', 'West'],
    'format': ['Express', 'Express', 'Super', 'Express', 'Super'],
    'rev': [100, 150, 500, 200, 600]
})
# Complete solution:
df_c11['format_rank'] = (
    df_c11.groupby(['region', 'format'])['rev']
          .rank(ascending=False, method='dense')
)
display(df_c11)"""),

        (12, "Outlier-Filtered Group Aggregation",
         "Compute group mean after strictly removing Tukey outliers within each group.",
         """df_c12 = pd.DataFrame({
    'grp': ['G1']*5 + ['G2']*5,
    'val': [10, 11, 12, 13, 100, 20, 21, 22, 23, 200]
})
# Complete solution:
def clean_group_mean(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    valid = s[(s >= q1 - 1.5 * iqr) & (s <= q3 + 1.5 * iqr)]
    return valid.mean()

res_c12 = df_c12.groupby('grp')['val'].agg(clean_group_mean)
display(res_c12.to_frame(name='outlier_pruned_mean'))
assert res_c12.loc['G1'] == 11.5""")
    ]

    for num, title, desc, code in challenges_6_12:
        cells.append(('markdown', f"""### 🏆 Challenge {num} (Advanced): {title}
* **Requirement**: {desc}"""))
        cells.append(('code', code))

    # Challenges 13-20 (Expert)
    challenges_13_20 = [
        (13, "Pareto 80/20 Account Identification Engine",
         "Identify the top 20% of customers that generate 80% of company revenue.",
         """df_c13 = pd.DataFrame({
    'cust': [f"C{i}" for i in range(10)],
    'rev': [1000, 800, 600, 400, 200, 100, 50, 30, 15, 5]
})
# Complete solution:
df_c13 = df_c13.sort_values(by='rev', ascending=False).reset_index(drop=True)
df_c13['cum_rev_pct'] = (df_c13['rev'].cumsum() / df_c13['rev'].sum()) * 100
df_c13['is_top_80pct_rev'] = df_c13['cum_rev_pct'] <= 80.0
display(df_c13)"""),

        (14, "Multi-Level Hierarchical Normalization Store",
         "Normalize sales first against regional mean, then against category mean.",
         """df_c14 = pd.DataFrame({
    'reg': ['R1', 'R1', 'R2', 'R2'],
    'cat': ['C1', 'C2', 'C1', 'C2'],
    'sales': [100, 200, 300, 400]
})
# Complete solution:
df_c14['reg_norm'] = df_c14['sales'] / df_c14.groupby('reg')['sales'].transform('mean')
df_c14['cat_norm'] = df_c14['sales'] / df_c14.groupby('cat')['sales'].transform('mean')
display(df_c14)"""),

        (15, "Rolling Group Percentile Tracker",
         "Compute expanding rank percentile within customer order history.",
         """df_c15 = pd.DataFrame({
    'cust': ['C1', 'C1', 'C1', 'C1'],
    'order': [1, 2, 3, 4],
    'spend': [100, 50, 200, 150]
})
# Complete solution:
df_c15['expanding_rank_pct'] = (
    df_c15.groupby('cust')['spend']
          .expanding()
          .apply(lambda s: pd.Series(s).rank(pct=True).iloc[-1], raw=False)
          .values
)
display(df_c15)"""),

        (16, "Statistical Quality Assurance Gate for Data Pipelines",
         "Build a pipeline gate that raises an assertion error if any group has CV > 2.0.",
         """df_c16 = pd.DataFrame({
    'group': ['A', 'A', 'B', 'B'],
    'val': [10, 12, 1, 100]
})
# Complete solution:
cv_check = df_c16.groupby('group')['val'].agg(lambda s: s.std() / s.mean())
display(cv_check.to_frame(name='cv'))
has_extreme_volatility = (cv_check > 2.0).any()
print("Pipeline Quality Flag (Extreme Volatility Detected):", has_extreme_volatility)"""),

        (17, "Cohort Survival Retention Rate",
         "Compute transaction retention rate by month for user cohorts.",
         """df_c17 = pd.DataFrame({
    'user': ['U1', 'U1', 'U2', 'U3', 'U3'],
    'cohort': ['M1', 'M1', 'M1', 'M2', 'M2'],
    'order_month': ['M1', 'M2', 'M1', 'M2', 'M3']
})
# Complete solution:
cohort_size = df_c17.groupby('cohort')['user'].transform('nunique')
cohort_retained = df_c17.groupby(['cohort', 'order_month'])['user'].nunique().reset_index()
display(cohort_retained)"""),

        (18, "Decile Concentration Ratio (Top 10% vs Bottom 10%)",
         "Compute the Palma-style ratio: total spend of top 10% divided by bottom 10%.",
         """df_c18 = pd.DataFrame({'spend': list(range(1, 101))})
# Complete solution:
top10_sum = df_c18[df_c18['spend'] >= df_c18['spend'].quantile(0.90)]['spend'].sum()
bot10_sum = df_c18[df_c18['spend'] <= df_c18['spend'].quantile(0.10)]['spend'].sum()
palma_ratio = top10_sum / bot10_sum
print(f"Concentration Ratio (Top 10% / Bottom 10%): {palma_ratio:.2f}x")
assert palma_ratio > 1.0"""),

        (19, "Vectorized Multi-Metric Z-Score Distance",
         "Compute Euclidean distance of each row from its group multivariate centroid (mean sales, mean profit).",
         """df_c19 = pd.DataFrame({
    'grp': ['G1', 'G1', 'G2', 'G2'],
    'sales': [100, 120, 200, 220],
    'profit': [20, 30, 40, 50]
})
# Complete solution:
m_s = df_c19.groupby('grp')['sales'].transform('mean')
m_p = df_c19.groupby('grp')['profit'].transform('mean')
df_c19['centroid_dist'] = np.sqrt((df_c19['sales'] - m_s)**2 + (df_c19['profit'] - m_p)**2)
display(df_c19)"""),

        (20, "End-to-End Leak-Free Multi-Tenant Standardization Engine",
         "Build a production multi-tenant standardizer that scales values by group median and IQR.",
         """df_c20 = pd.DataFrame({
    'tenant': ['T1', 'T1', 'T1', 'T2', 'T2', 'T2'],
    'metric': [10, 15, 20, 100, 150, 200]
})
# Complete solution:
def robust_scale_tenant(df, tenant_col, val_col):
    grp = df.groupby(tenant_col)[val_col]
    med = grp.transform('median')
    iqr = grp.transform(lambda s: s.quantile(0.75) - s.quantile(0.25))
    safe_iqr = np.where(iqr > 1e-6, iqr, 1.0)
    return (df[val_col] - med) / safe_iqr

df_c20['tenant_robust_scaled'] = robust_scale_tenant(df_c20, 'tenant', 'metric')
display(df_c20)
assert len(df_c20['tenant_robust_scaled']) == 6
assert not df_c20['tenant_robust_scaled'].isna().any()""")
    ]

    for num, title, desc, code in challenges_13_20:
        cells.append(('markdown', f"""### 🏆 Challenge {num} (Expert): {title}
* **Requirement**: {desc}"""))
        cells.append(('code', code))

    return cells
