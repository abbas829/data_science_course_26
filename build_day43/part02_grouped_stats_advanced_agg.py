"""
part02_grouped_stats_advanced_agg.py - Week 7 Day 43
Sections 18-22, 39, 46, 48-50: Grouped Statistics, Multiple Aggregations,
Named Aggregation, Dictionary Aggregation, Custom Aggregations (CV, Percentiles),
Group Size & Count, Statistical Comparisons (Identical Mean, Different Variance),
Weighted vs Unweighted Averages, Rate Calculations & Aggregation Bias,
and Conditional Statistics.
"""

def get_cells():
    cells = []

    # Section 18: Grouped Statistics
    cells.append(('markdown', """---

## 👥 18. Grouped Statistics: Conditioning Across Business Segments

Real-world datasets are heterogeneous mixtures of sub-populations. Looking only at global statistics obscures structural differences between customer segments, regional territories, and product portfolios.

Let us build an enterprise transactions dataset with explicit grouping keys (`region`, `category`, `customer_id`, `sales`, `profit`, `quantity`) and compute layered segment statistics."""))

    # Code cell: Grouped dataset setup
    cells.append(('code', r"""# Build realistic multi-segment business DataFrame
n_grp = 10000

cust_pool = [f"CUST-{100 + i}" for i in range(500)] # 500 repeat customers
region_list = ['North America', 'EMEA', 'APAC', 'LATAM']
category_list = ['Software Licenses', 'Hardware Appliances', 'Cloud Compute', 'Consulting']

df_corp = pd.DataFrame({
    'transaction_id': [f"TXN-{10000 + i}" for i in range(n_grp)],
    'customer_id': rng.choice(cust_pool, size=n_grp),
    'region': rng.choice(region_list, size=n_grp, p=[0.38, 0.32, 0.20, 0.10]),
    'category': rng.choice(category_list, size=n_grp, p=[0.40, 0.25, 0.20, 0.15]),
    'sales': np.round(rng.lognormal(mean=6.0, sigma=0.9, size=n_grp) + 50.0, 2),
    'quantity': rng.integers(1, 30, size=n_grp),
    'discount_rate': rng.choice([0.0, 0.05, 0.10, 0.15, 0.25], size=n_grp, p=[0.45, 0.25, 0.15, 0.10, 0.05])
})

# Realistic profit function with category margin variability
margin_map = {
    'Software Licenses': 0.75,
    'Hardware Appliances': 0.28,
    'Cloud Compute': 0.60,
    'Consulting': 0.45
}
base_margin = df_corp['category'].map(margin_map)
df_corp['profit'] = np.round(df_corp['sales'] * (base_margin - df_corp['discount_rate'] * 0.8) + rng.normal(0, 15, size=n_grp), 2)

print("Enterprise Business DataFrame (Sample):")
display(df_corp.head())"""))

    cells.append(('markdown', """### Single-Tier and Multi-Tier Grouped Statistics
We can partition data across one dimension (`region`), another dimension (`category`), or hierarchical cross-sections (`region` $\\times$ `category`):"""))

    # Code cell: Single-tier and hierarchical grouping
    cells.append(('code', r"""print("Sales Mean & Median by Region:")
display(df_corp.groupby('region')['sales'].agg(['count', 'mean', 'median', 'std']))

print("\nProfit Mean & Median by Category:")
display(df_corp.groupby('category')['profit'].agg(['count', 'mean', 'median', 'std']))

print("\nHierarchical Summary: Region x Category Sales Performance:")
hierarchical_summary = df_corp.groupby(['region', 'category'])['sales'].agg(['count', 'mean', 'median'])
display(hierarchical_summary.head(8))"""))

    # Section 19: Multiple Aggregations
    cells.append(('markdown', """---

## 📊 19. Multiple Aggregations: Moving Beyond Single-Metric Averages

A single metric like `mean` tells you nothing about variance, skewness, or boundary limits. Passing a list of aggregation strings to `.agg()` constructs a multi-metric diagnostic panel:"""))

    # Code cell: Multiple aggregations list
    cells.append(('code', r"""region_multi_agg = df_corp.groupby('region')['sales'].agg([
    'count', 'sum', 'mean', 'median', 'std', 'min', 'max'
])
# Add computed spread metrics
region_multi_agg['range'] = region_multi_agg['max'] - region_multi_agg['min']
region_multi_agg['cv'] = region_multi_agg['std'] / region_multi_agg['mean']

print("Comprehensive Regional Sales Panel:")
display(region_multi_agg)"""))

    # Section 20: Named Aggregation
    cells.append(('markdown', """---

## 🏷️ 20. Named Aggregation: Professional Flat Column Production

Historically, `.agg()` on multiple columns produced awkward MultiIndex column tuples like `('sales', 'mean')` that required post-processing string joins.

Introduced in Pandas 0.25+, **Named Aggregation** allows you to assign clean, unambiguous column names and distinct functions directly in the `agg()` call:

```python
df.groupby('region').agg(
    custom_col_name=('source_column', 'aggregation_function')
)
```

This guarantees a flat, single-level column Index ready for database ingestion, reporting tables, or machine learning pipelines."""))

    # Code cell: Named aggregation
    cells.append(('code', r"""named_agg_summary = df_corp.groupby('region').agg(
    transaction_count=('sales', 'count'),
    total_revenue=('sales', 'sum'),
    average_ticket=('sales', 'mean'),
    median_ticket=('sales', 'median'),
    ticket_dispersion=('sales', 'std'),
    total_units=('quantity', 'sum'),
    average_units=('quantity', 'mean'),
    total_net_profit=('profit', 'sum'),
    average_net_profit=('profit', 'mean')
).reset_index()

print("Named Aggregation Output (Clean Flat Index):")
display(named_agg_summary)"""))

    # Section 21: Multiple Columns + Multiple Functions
    cells.append(('markdown', """---

## 🗂️ 21. Multiple Columns + Multiple Functions: Dictionary vs. Named Aggregation

When aggregating many columns, data scientists traditionally passed a dictionary mapping column names to lists of functions:

```python
df.groupby('region').agg({
    'sales': ['sum', 'mean'],
    'profit': ['sum', 'mean'],
    'quantity': ['sum', 'mean']
})
```

While concise to write, dictionary mapping creates a hierarchical MultiIndex column structure. Let us compare both paradigms and observe how to flatten MultiIndex columns when dictionary aggregation is used."""))

    # Code cell: Dict agg vs Named agg comparison
    cells.append(('code', r"""# Dictionary Aggregation Approach
dict_agg = df_corp.groupby('region').agg({
    'sales': ['sum', 'mean', 'std'],
    'profit': ['sum', 'mean'],
    'quantity': ['sum', 'mean']
})

print("Raw MultiIndex Column Output from Dictionary Aggregation:")
display(dict_agg)

# Professional Column Flattening Technique
flat_dict_agg = dict_agg.copy()
flat_dict_agg.columns = [f"{col}_{func}" for col, func in flat_dict_agg.columns]
flat_dict_agg = flat_dict_agg.reset_index()

print("\nFlattened Dictionary Output (Ready for SQL / Parquet):")
display(flat_dict_agg)"""))

    # Section 22: Custom Aggregation Functions
    cells.append(('markdown', """---

## ⚙️ 22. Custom Aggregation Functions: Expanding Beyond Built-Ins

Pandas built-in aggregations (`'mean'`, `'sum'`, `'std'`) are heavily optimized in Cython and C. However, analytical problems often demand domain-specific statistical metrics, such as:
* Coefficient of Variation (CV)
* 90th or 95th Percentile ($P_{90}$, $P_{95}$)
* Interquartile Range (IQR)

### The Performance Golden Rule:
> ⚡ **Performance Warning**: Custom Python functions executed inside `.agg()` incur Python interpreter overhead on each group. Use built-in vectorized strings whenever available. When custom aggregations are required, ensure the inner function is vectorized with NumPy!"""))

    # Code cell: Custom aggregation functions
    cells.append(('code', r"""def agg_cv(x):
    '''Vectorized Coefficient of Variation for GroupBy.'''
    m = np.mean(x)
    if abs(m) < 1e-6:
        return np.nan
    return np.std(x, ddof=1) / m

def p90(x):
    '''90th percentile calculation.'''
    return np.percentile(x, 90)

def agg_iqr(x):
    '''Interquartile range calculation.'''
    return np.percentile(x, 75) - np.percentile(x, 25)

custom_agg_results = df_corp.groupby('category').agg(
    txn_count=('sales', 'count'),
    mean_sales=('sales', 'mean'),
    median_sales=('sales', 'median'),
    sales_p90=('sales', p90),
    sales_iqr=('sales', agg_iqr),
    sales_cv=('sales', agg_cv)
).reset_index()

print("Custom Statistical Aggregation Panel:")
display(custom_agg_results)"""))

    # Section 39: Group Size vs Count
    cells.append(('markdown', """---

## 🔢 39. Group Size vs. Group Count: Statistical Relevance of Sample Cardinality

In Pandas, two functions appear to count rows within groups, but they behave fundamentally differently with respect to missing data:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        SIZE vs COUNT MECHANICS                         │
├───────────────────────────────────┬────────────────────────────────────┤
│ `df.groupby('col').size()`        │ Counts total rows (including NaNs) │
│ `df.groupby('col')['val'].count()`│ Counts non-null observations only  │
└───────────────────────────────────┴────────────────────────────────────┘
```

Let us inject missing values into a test feature to observe this critical difference:"""))

    # Code cell: size vs count
    cells.append(('code', r"""df_test_nulls = df_corp.copy()
# Inject nulls into 20% of sales in APAC
apac_mask = df_test_nulls['region'] == 'APAC'
null_indices = df_test_nulls[apac_mask].sample(frac=0.20, random_state=42).index
df_test_nulls.loc[null_indices, 'sales'] = np.nan

size_vs_count = pd.DataFrame({
    'Group Size (All Rows)': df_test_nulls.groupby('region').size(),
    'Group Count (Non-Null Sales)': df_test_nulls.groupby('region')['sales'].count(),
    'Null Sales Count': df_test_nulls.groupby('region')['sales'].apply(lambda s: s.isna().sum())
}).reset_index()

display(size_vs_count)"""))

    # Section 46: Statistical Comparison Scenario
    cells.append(('markdown', """---

## ⚖️ 46. Statistical Comparison: Two Segments with Identical Means but Divergent Dispersion

Consider an executive briefed that Territory Alpha and Territory Beta both generated an identical **\\$1,000 average deal size**. Relying solely on the mean, leadership assumes identical sales dynamics.

Let us simulate this exact scenario and prove why dispersion and quantiles are indispensable:"""))

    # Code cell: Identical mean, divergent variance
    cells.append(('code', r"""# Territory Alpha: Highly consistent SMB subscriptions ($1,000 ± small variance)
alpha_sales = rng.normal(loc=1000, scale=80, size=2000)

# Territory Beta: Highly volatile enterprise deals (lots of tiny $150 deals, few massive $8,000 deals)
beta_sub = rng.exponential(scale=600, size=1950) + 100
beta_whales = rng.uniform(8000, 15000, size=50)
beta_sales = np.concatenate([beta_sub, beta_whales])
# Fine-tune beta to exact identical mean
beta_sales = beta_sales * (np.mean(alpha_sales) / np.mean(beta_sales))

df_comp = pd.DataFrame({
    'territory': ['Alpha (Stable)'] * len(alpha_sales) + ['Beta (Volatile)'] * len(beta_sales),
    'deal_size': np.concatenate([alpha_sales, beta_sales])
})

scenario_summary = df_comp.groupby('territory')['deal_size'].agg(
    obs_count='count',
    mean_val='mean',
    median_val='median',
    std_val='std',
    q25=lambda x: np.percentile(x, 25),
    q75=lambda x: np.percentile(x, 75),
    iqr_val=lambda x: np.percentile(x, 75) - np.percentile(x, 25),
    cv_val=lambda x: np.std(x, ddof=1) / np.mean(x)
).reset_index()

print("Territory Performance Comparison (Identical Mean):")
display(scenario_summary)"""))

    cells.append(('markdown', """### Senior Business Interpretation:
* **Territory Alpha** has a mean of ~\\$1,000 and a median of ~\\$1,000. Its CV is $0.08$ (8% relative volatility), and the middle 50% of deals fall in a tight \\$100 window. Forecasting revenue here is highly predictable.
* **Territory Beta** has an identical mean (~\\$1,000), but its median is **much lower** (~\\$500), its standard deviation is massive, and its CV is $> 1.0$ ($>100\\%$ volatility). The territory is sustained by rare whale deals while most reps close small transactions.
* **Takeaway**: An analyst who reports only the \\$1,000 mean commits gross analytical malpractice."""))

    # Section 48: Weighted vs Unweighted Averages
    cells.append(('markdown', """---

## ⚖️ 48. Weighted vs. Unweighted Averages: Avoiding Aggregation Fallacies

A common error in data science is calculating the average of averages:
$$\\text{Unweighted Average} = \\frac{1}{K} \\sum_{j=1}^K \\bar{x}_j$$

If group sizes $N_j$ differ, this treats a tiny group of 5 transactions with equal weight as a major group of 50,000 transactions! The true grand mean is the **weighted average**:

$$\\text{Weighted Average} = \\frac{\\sum_{j=1}^K N_j \\bar{x}_j}{\\sum_{j=1}^K N_j} = \\frac{\\sum_{\\text{all } i} x_i}{N_{\\text{total}}}$$

Let us demonstrate this with a concrete enterprise procurement example:"""))

    # Code cell: Weighted vs Unweighted average
    cells.append(('code', r"""branch_data = pd.DataFrame({
    'branch': ['Branch NYC', 'Branch London', 'Branch Tokyo', 'Branch Zurich'],
    'avg_order_value': [150.00, 220.00, 180.00, 950.00],  # Zurich has high AOV but tiny volume
    'order_count': [50000, 35000, 20000, 500]             # Total orders
})

# Naive unweighted average of branch AOVs
naive_unweighted_aov = branch_data['avg_order_value'].mean()

# True weighted average AOV
total_revenue = (branch_data['avg_order_value'] * branch_data['order_count']).sum()
total_orders = branch_data['order_count'].sum()
true_weighted_aov = total_revenue / total_orders

print("Branch Operational Summary:")
display(branch_data)

print(f"Naive Unweighted Mean AOV : ${naive_unweighted_aov:,.2f}")
print(f"True Weighted Grand AOV   : ${true_weighted_aov:,.2f}")
print(f"Distortion / Overstatement: ${naive_unweighted_aov - true_weighted_aov:,.2f} (+{((naive_unweighted_aov/true_weighted_aov)-1)*100:.1f}%)")"""))

    # Section 49: Rate Calculations & Aggregation Bias
    cells.append(('markdown', """---

## 📈 49. Rate Calculations & Aggregation Bias: The Conversion Rate Trap

Similar to averages of averages, averaging conversion rates across marketing channels produces **aggregation bias** when traffic volumes vary:

$$\\text{Mean of Channel Conversion Rates} \\neq \\frac{\\sum \\text{Total Conversions}}{\\sum \\text{Total Visitors}}$$"""))

    # Code cell: Rate calculation bias
    cells.append(('code', r"""campaigns = pd.DataFrame({
    'channel': ['Paid Search', 'Organic Search', 'Affiliate Partners', 'Direct VIP'],
    'visitors': [500_000, 300_000, 80_000, 2_000],
    'conversions': [10_000, 9_000, 1_200, 400]
})

campaigns['channel_conversion_rate'] = campaigns['conversions'] / campaigns['visitors']

naive_avg_rate = campaigns['channel_conversion_rate'].mean()
true_blended_rate = campaigns['conversions'].sum() / campaigns['visitors'].sum()

print("Campaign Channel Performance:")
display(campaigns.assign(conv_rate_pct=lambda df: df['channel_conversion_rate'] * 100))

print(f"Naive Average of Conversion Rates : {naive_avg_rate * 100:.2f}%")
print(f"True Blended Conversion Rate      : {true_blended_rate * 100:.2f}%")
print("Explanation: Direct VIP has a 20% conversion rate on tiny traffic, heavily inflating the unweighted mean.")"""))

    # Section 50: Conditional Statistics
    cells.append(('markdown', """---

## 🔀 50. Conditional Statistics: Targeted Segment Probes

In business analysis, you frequently need statistics conditioned on logical criteria (e.g., *"average profit for discounted transactions only"* vs *"average profit for full-price transactions"*).

We can compute conditional statistics inside aggregations using lambda expressions or boolean masked series:"""))

    # Code cell: Conditional statistics
    cells.append(('code', r"""cond_summary = df_corp.groupby('region').agg(
    total_txns=('sales', 'count'),
    discounted_txns=('discount_rate', lambda x: (x > 0).sum()),
    full_price_txns=('discount_rate', lambda x: (x == 0).sum()),
    mean_full_price_sales=('sales', lambda s: s[df_corp.loc[s.index, 'discount_rate'] == 0].mean()),
    mean_discounted_sales=('sales', lambda s: s[df_corp.loc[s.index, 'discount_rate'] > 0].mean()),
    high_margin_deal_count=('profit', lambda p: (p > 500).sum())
).reset_index()

print("Conditional Grouped Statistics:")
display(cond_summary)"""))

    return cells
