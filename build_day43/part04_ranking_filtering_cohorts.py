"""
part04_ranking_filtering_cohorts.py - Week 7 Day 43
Sections 31-38, 47, 51-54, 56, 58-59: Ranking Dynamics & Tie-Breaking,
Group-Wise Ranking, Top-N / Bottom-N Queries, Group Filtering with filter(),
Filter vs Boolean Filtering, Simpson's Paradox, Quantile Binning (qcut vs cut),
Percentile Segmentation, Cohort Analysis, Statistical Data Quality Auditing,
and Reusable Multi-Group Summary Tables.
"""

def get_cells():
    cells = []

    # Section 31: Ranking Fundamentals
    cells.append(('markdown', """---

## 🏆 31. Ranking Fundamentals: Quantifying Relative Position

Ranking converts continuous or discrete numeric magnitudes into ordered integer or fractional standings. While values convey *how much*, ranks convey *who came first, second, or last*.

```python
Series.rank(
    axis=0, 
    method='average', 
    numeric_only=False, 
    na_option='keep', 
    ascending=True, 
    pct=False
)
```

* `ascending=True`: Smallest value receives rank 1 (e.g., golf score, execution latency).
* `ascending=False`: Largest value receives rank 1 (e.g., revenue, net profit, test scores).
* `pct=True`: Returns fractional percentile rank in the interval $(0, 1]$."""))

    # Section 32: Ranking Methods (Tie-Breaking)
    cells.append(('markdown', """---

## 🤼 32. Ranking Methods: Handling Ties Under the 5 Formal Strategies

When multiple observations share the exact same value, how should rank numbers be assigned? Pandas supports five distinct strategies via the `method` argument:

```text
========================================================================================
                                RANKING TIE STRATEGIES
========================================================================================
1. 'average' (Default) : Assigns the average of the ranks that would have been assigned.
2. 'min' (Competition) : Assigns the minimum of the tied ranks (e.g., Olympic 1st, 2nd, 2nd, 4th).
3. 'max'               : Assigns the maximum of the tied ranks.
4. 'first'             : Assigns ranks in the chronological order values appear in the dataset.
5. 'dense'             : Like 'min', but rank integers always increase by exactly 1 (no gaps!).
========================================================================================
```

Let us prove how each method operates on a controlled dataset with repeated values:"""))

    # Code cell: Ranking methods comparison
    cells.append(('code', r"""# Controlled score table with explicit ties
tie_demo = pd.DataFrame({
    'candidate': ['Devin', 'Elena', 'Fiona', 'George', 'Hannah', 'Isaac', 'Julia'],
    'score':     [95,      90,      90,      90,       85,       80,      80]
})

tie_demo['rank_average'] = tie_demo['score'].rank(ascending=False, method='average')
tie_demo['rank_min']     = tie_demo['score'].rank(ascending=False, method='min')
tie_demo['rank_max']     = tie_demo['score'].rank(ascending=False, method='max')
tie_demo['rank_first']   = tie_demo['score'].rank(ascending=False, method='first')
tie_demo['rank_dense']   = tie_demo['score'].rank(ascending=False, method='dense')

print("Exhaustive Comparison of Tie-Breaking Methods (Descending):")
display(tie_demo)"""))

    cells.append(('markdown', """#### Key Insights on Tie-Breaking:
* **`average`**: Candidates Elena, Fiona, and George occupy positions 2, 3, and 4. The average is $(2 + 3 + 4) / 3 = 3.0$.
* **`min`** (Sports/Competition): Tied candidates all get rank 2. The next candidate skips to rank 5!
* **`dense`** (Leaderboards/SQL `DENSE_RANK`): Tied candidates all get rank 2, but the next candidate receives rank 3 (no gaps). Essential when calculating "Top-N distinct tiers"."""))

    # Section 33: Group-Wise Ranking
    cells.append(('markdown', """---

## 🌍 33. Group-Wise Ranking: Global Rank vs. Within-Cohort Rank

A salesperson with \\$50,000 in sales might rank 85th globally across the company, but rank **#1** inside the Latin America emerging market cohort.

By chaining `.groupby()` with `.rank()`, rankings are computed independently within each partition:"""))

    # Code cell: Group-wise ranking
    cells.append(('code', r"""# Global vs Regional Rank
df_corp['global_sales_rank'] = df_corp['sales'].rank(ascending=False, method='dense')
df_corp['regional_sales_rank'] = df_corp.groupby('region')['sales'].rank(ascending=False, method='dense')

print("Comparison of Global vs. Local Regional Rank (Sample):")
display(df_corp[['region', 'category', 'sales', 'global_sales_rank', 'regional_sales_rank']].sort_values(by=['region', 'regional_sales_rank']).head(8))"""))

    # Section 34: Top-N Within Groups
    cells.append(('markdown', """---

## 🥇 34. Top-N Within Groups: Vectorized Selection Without Loops

Junior analysts frequently write Python `for` loops to extract the top performers for each region or category. In production, this is an anti-pattern.

The professional, vectorized approach uses **Grouped Dense Ranking** combined with boolean filtering:"""))

    # Code cell: Top-N within groups
    cells.append(('code', r"""# Question: Find the Top 3 highest-revenue transactions within every region
top3_per_region = (
    df_corp
    .assign(region_rank=df_corp.groupby('region')['sales'].rank(ascending=False, method='dense'))
    .query('region_rank <= 3')
    .sort_values(by=['region', 'region_rank'])
    [['region', 'region_rank', 'transaction_id', 'customer_id', 'category', 'sales', 'profit']]
)

print("Top 3 Transactions by Sales Within Every Region:")
display(top3_per_region)"""))

    # Section 35: Bottom-N Within Groups
    cells.append(('markdown', """---

## 📉 35. Bottom-N Within Groups: Identifying Underperforming Assets

Similarly, operational leadership needs to identify the bottom performers in each product category (e.g., bottom 3 lowest-profit transactions):"""))

    # Code cell: Bottom-N within groups
    cells.append(('code', r"""# Question: Find the Bottom 3 lowest-profit transactions within each product category
bottom3_profit_per_cat = (
    df_corp
    .assign(profit_rank=df_corp.groupby('category')['profit'].rank(ascending=True, method='dense'))
    .query('profit_rank <= 3')
    .sort_values(by=['category', 'profit_rank'])
    [['category', 'profit_rank', 'transaction_id', 'customer_id', 'sales', 'profit', 'discount_rate']]
)

print("Bottom 3 Margin Drag Transactions by Category:")
display(bottom3_profit_per_cat)"""))

    # Section 36: Group Filtering with filter()
    cells.append(('markdown', """---

## 🧹 36. Group Filtering: The `filter()` Method

In Pandas, `.filter()` applied to a `groupby` object is distinct from row-level boolean indexing:

```text
========================================================================================
                          agg() vs transform() vs filter()
========================================================================================
  • agg()       ──► Reduces rows: returns 1 summary row per group.
  • transform() ──► Preserves rows: returns 1 value per original row.
  • filter()    ──► Prunes groups: evaluates a group-level boolean predicate;
                    keeps or discards ENTIRE groups based on the result.
========================================================================================
```

Let us use `.filter()` to prune any customer who has fewer than 20 recorded transactions:"""))

    # Code cell: Group filter by size
    cells.append(('code', r"""# Filter condition: Keep only high-volume customers with at least 25 transactions
df_high_volume_custs = df_corp.groupby('customer_id').filter(lambda grp: len(grp) >= 25)

print(f"Original Row Count              : {len(df_corp):,}")
print(f"Filtered High-Volume Row Count  : {len(df_high_volume_custs):,}")
print(f"Retained Customer Count         : {df_high_volume_custs['customer_id'].nunique():,}")
print(f"Minimum Transaction Count in DF : {df_high_volume_custs.groupby('customer_id').size().min()}")"""))

    # Section 37: Filter Based on Group Performance
    cells.append(('markdown', """---

## 🎯 37. Filter Based on Group Performance: Relative Group Retention

Suppose leadership asks: *"Filter the transaction log to keep only product categories whose average net profit exceeds the overall benchmark median of category averages."*

This requires evaluating a macro-statistical condition across all group means:"""))

    # Code cell: Filter based on group performance
    cells.append(('code', r"""# Calculate category average profits
cat_avg_profits = df_corp.groupby('category')['profit'].mean()
overall_median_cat_profit = cat_avg_profits.median()

print("Category Average Profits:")
display(cat_avg_profits.to_frame(name='avg_profit'))
print(f"Benchmark Median of Category Averages: ${overall_median_cat_profit:,.2f}")

# Filter entire DataFrame using group predicate
df_profitable_cats = df_corp.groupby('category').filter(
    lambda grp: grp['profit'].mean() > overall_median_cat_profit
)

print(f"\nRemaining Categories: {df_profitable_cats['category'].unique().tolist()}")
print(f"Rows Retained       : {len(df_profitable_cats):,} / {len(df_corp):,}")"""))

    # Section 38: Filter vs. Boolean Filtering
    cells.append(('markdown', """---

## ⚖️ 38. Group Filter vs. Row-Level Boolean Filtering

It is vital to distinguish between filtering individual rows and filtering entire groups:

```python
# ROW-LEVEL FILTER: Evaluates each individual row in isolation
# Can keep 3 rows from Region A, 0 rows from Region B, 10 rows from Region C
df[df['sales'] > 1000]

# GROUP-LEVEL FILTER: Evaluates the group as an aggregate unit
# Keeps ALL rows from Region A, or DROPS ALL rows from Region A
df.groupby('region').filter(lambda g: g['sales'].mean() > 1000)
```"""))

    # Code cell: Row vs Group filter comparison
    cells.append(('code', r"""# Row Filter: Individual sales > $1,500
row_filtered = df_corp[df_corp['sales'] > 1500]

# Group Filter: Regions whose average sales > $600
group_filtered = df_corp.groupby('region').filter(lambda g: g['sales'].mean() > 600)

print(f"Row-Filtered Rows   : {len(row_filtered):,} (Selected rows across all regions)")
print(f"Group-Filtered Rows : {len(group_filtered):,} (All transactions for qualifying regions)")
print(f"Regions in Group-Filtered DF: {group_filtered['region'].unique().tolist()}")"""))

    # Section 47: Simpson's Paradox
    cells.append(('markdown', """---

## 🎭 47. Simpson's Paradox: Why Subgroups Must Always Be Audited

**Simpson's Paradox** occurs when an aggregate statistical trend reverses or vanishes when data is separated into subgroups. It is the definitive warning against relying exclusively on top-level corporate aggregations.

Let us construct a clean, classic corporate case: Conversion rates across two marketing teams (Team Blue vs. Team Gold) pitching two distinct market tiers (Enterprise vs. SMB):"""))

    # Code cell: Simpson's Paradox demonstration
    cells.append(('code', r"""simpson_data = pd.DataFrame({
    'team':        ['Team Blue', 'Team Blue', 'Team Gold', 'Team Gold'],
    'market_tier': ['Enterprise (Hard)', 'SMB (Easy)', 'Enterprise (Hard)', 'SMB (Easy)'],
    'leads':       [900,                 100,          100,                 900],
    'conversions': [180,                 80,           25,                  765]
})

simpson_data['conversion_rate'] = simpson_data['conversions'] / simpson_data['leads']

print("Subgroup Performance (Disaggregated by Market Tier):")
display(simpson_data[['team', 'market_tier', 'leads', 'conversions', 'conversion_rate']])

# Aggregate Performance
agg_simpson = simpson_data.groupby('team').agg(
    total_leads=('leads', 'sum'),
    total_conversions=('conversions', 'sum')
)
agg_simpson['aggregate_conversion_rate'] = agg_simpson['total_conversions'] / agg_simpson['total_leads']

print("\nAggregate Company-Level Performance (Aggregated Across Tiers):")
display(agg_simpson)"""))

    cells.append(('markdown', """### The Paradox Revealed:
1. **Within Enterprise**: Team Blue converts at **20.0%** vs. Team Gold at **25.0%** (Team Gold wins!).
2. **Within SMB**: Team Blue converts at **80.0%** vs. Team Gold at **85.0%** (Team Gold wins!).
3. **Yet at the Aggregate Level**: Team Blue appears to convert at **26.0%** while Team Gold converts at **79.0%**!
* **Statistical Reason**: Confounding allocation. Team Blue handled 90% difficult Enterprise leads, while Team Gold handled 90% easy SMB leads.
* **Golden Rule**: *Never accept an aggregate average without auditing subgroup allocations!*"""))

    # Section 51: Quantile Binning (qcut)
    cells.append(('markdown', """---

## 📊 51. Quantile Binning: `pd.qcut()` for Equal-Frequency Partitions

While `cut()` creates bins with equal *width* (which can leave some bins empty in skewed distributions), `pd.qcut()` creates bins based on empirical sample quantiles, ensuring each bin contains approximately the **same number of observations**:

```python
pd.qcut(x, q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
```"""))

    # Code cell: pd.qcut demonstration
    cells.append(('code', r"""df_corp['sales_quartile'] = pd.qcut(
    df_corp['sales'],
    q=4,
    labels=['Q1_Low', 'Q2_Medium_Low', 'Q3_Medium_High', 'Q4_High']
)

quartile_dist = df_corp['sales_quartile'].value_counts().to_frame(name='row_count')
quartile_dist['share_pct'] = (quartile_dist['row_count'] / len(df_corp)) * 100

print("Distribution Across Quartile Bins (Equal Frequency):")
display(quartile_dist)"""))

    # Section 52: cut vs qcut
    cells.append(('markdown', """---

## ⚔️ 52. `pd.cut()` vs. `pd.qcut()`: Equal-Width vs. Equal-Frequency

Understanding the structural distinction between `cut()` and `qcut()` is vital for feature engineering:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                          cut() vs qcut()                               │
├───────────────────────────────────┬────────────────────────────────────┤
│ `pd.cut(s, bins=4)`               │ Equal interval width               │
│                                   │ Bins: [min, min+w], [min+w, min+2w]│
│                                   │ Count per bin varies dramatically  │
├───────────────────────────────────┼────────────────────────────────────┤
│ `pd.qcut(s, q=4)`                 │ Equal observation count (Quantile) │
│                                   │ Bins: [0, p25], [p25, p50], etc.   │
│                                   │ Count per bin is identical (~25%)  │
└───────────────────────────────────┴────────────────────────────────────┘
```"""))

    # Code cell: cut vs qcut comparison
    cells.append(('code', r"""# Side-by-side comparison on skewed sales data
cut_bins = pd.cut(df_corp['sales'], bins=4)
qcut_bins = pd.qcut(df_corp['sales'], q=4)

print("pd.cut() Frequency Distribution (Skewed Bin Counts):")
display(cut_bins.value_counts().to_frame(name='cut_count'))

print("\npd.qcut() Frequency Distribution (Balanced Bin Counts):")
display(qcut_bins.value_counts().to_frame(name='qcut_count'))"""))

    # Section 53: Percentile-Based Segmentation
    cells.append(('markdown', """---

## 🎯 53. Percentile-Based Segmentation: Quintile Customer Tiers

Let us partition customers into five balanced analytical quintiles (Top 20%, 60-80%, 40-60%, 20-40%, Bottom 20%):"""))

    # Code cell: Quintile segmentation
    cells.append(('code', r"""df_corp['spend_quintile'] = pd.qcut(
    df_corp['sales'],
    q=5,
    labels=['Tier_5_Bottom_20', 'Tier_4_Lower_Mid', 'Tier_3_Mid', 'Tier_2_Upper_Mid', 'Tier_1_Top_20']
)

quintile_summary = df_corp.groupby('spend_quintile', observed=False).agg(
    txn_count=('sales', 'count'),
    min_sales=('sales', 'min'),
    max_sales=('sales', 'max'),
    avg_sales=('sales', 'mean'),
    total_sales=('sales', 'sum')
).reset_index()

print("Quintile Tier Analytical Profile:")
display(quintile_summary)"""))

    # Section 54: Cohort-Style Analysis
    cells.append(('markdown', """---

## 👥 54. Cohort-Style Analysis: Customer Acquisition Vintage Tracking

A cohort is a group of subjects who share a defining demographic or temporal characteristic within a selected window. In customer analytics, tracking revenue by **Acquisition Vintage** (first purchase month) illuminates customer retention and lifetime value:"""))

    # Code cell: Cohort-Style Analysis
    cells.append(('code', r"""# Build synthetic longitudinal transaction dates over 12 months
dates = pd.date_range(start='2026-01-01', end='2026-12-31', periods=len(df_corp))
df_cohort_demo = df_corp.copy()
df_cohort_demo['order_date'] = dates
df_cohort_demo['order_month'] = df_cohort_demo['order_date'].dt.to_period('M')

# Identify Customer Acquisition Vintage (First Order Month) via transform
df_cohort_demo['acquisition_vintage'] = (
    df_cohort_demo.groupby('customer_id')['order_month']
                  .transform('min')
)

cohort_rollup = df_cohort_demo.groupby('acquisition_vintage').agg(
    acquired_customers=('customer_id', 'nunique'),
    lifetime_orders=('transaction_id', 'count'),
    total_cohort_revenue=('sales', 'sum'),
    avg_order_value=('sales', 'mean')
).reset_index()

print("Customer Acquisition Cohort Rollup (Top 6 Vintages):")
display(cohort_rollup.head(6))"""))

    # Section 56: Data Quality Auditing Through Statistics
    cells.append(('markdown', """---

## 🩺 56. Data Quality Auditing Through Statistical Signals

Data corruption often escapes simple schema checks. Statistical profiling detects:
1. **Impossible Out-of-Bounds Values** (negative revenue, discounts $> 100\\%$)
2. **Zero-Variance Columns / Subgroups** (constant values indicating dead sensors)
3. **Suspiciously Repeated Identical Values** (imputation artifacts or test fixtures)
4. **Catastrophic Outliers** ($100\\times$ the IQR fence)"""))

    # Code cell: Statistical Data Quality Audit
    cells.append(('code', r"""def audit_data_quality_statistically(df, numeric_cols):
    '''
    Performs an automated data hygiene audit using statistical anomaly signals.
    '''
    findings = []
    
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
            
        col_std = s.std()
        q25, q75 = s.quantile(0.25), s.quantile(0.75)
        iqr = q75 - q25
        upper_limit = q75 + 5.0 * iqr
        
        # Check 1: Zero Variance
        if col_std < 1e-9:
            findings.append({'column': col, 'issue_type': 'ZERO_VARIANCE', 'severity': 'HIGH', 'detail': 'Column has identical constant values'})
            
        # Check 2: Massive Extreme Outliers (> 5x IQR)
        extreme_outliers = (s > upper_limit).sum()
        if extreme_outliers > 0:
            findings.append({'column': col, 'issue_type': 'EXTREME_OUTLIERS', 'severity': 'MEDIUM', 'detail': f'{extreme_outliers} rows exceed Q3 + 5*IQR'})
            
        # Check 3: Mode Domination (> 50% identical values)
        mode_freq = s.value_counts(normalize=True).iloc[0]
        if mode_freq > 0.50:
            findings.append({'column': col, 'issue_type': 'MODE_DOMINATION', 'severity': 'LOW', 'detail': f'Single value accounts for {mode_freq*100:.1f}% of data'})
            
    return pd.DataFrame(findings) if findings else pd.DataFrame(columns=['column', 'issue_type', 'severity', 'detail'])

audit_report = audit_data_quality_statistically(df_corp, ['sales', 'profit', 'quantity', 'discount_rate'])
print("Statistical Data Quality Audit Results:")
display(audit_report)"""))

    # Section 58 & 59: Reusable Multi-Group Summary Tables
    cells.append(('markdown', """---

## 🛠️ 58 & 59. Professional Reusable Multi-Group Summary Functions

To standardize enterprise reporting, senior data scientists encapsulate statistical profiling into modular, multi-group functions capable of accepting any number of grouping keys:"""))

    # Code cell: Reusable Multi-Group Summary Table
    cells.append(('code', r"""def grouped_statistical_summary(df, group_col, value_col):
    '''Produces an exhaustive 12-metric statistical summary for a single grouping key.'''
    return statistical_summary_by_groups(df, [group_col], value_col)

def statistical_summary_by_groups(df, group_cols, value_col):
    '''
    Produces an exhaustive statistical summary across one or multiple grouping columns.
    Computes count, mean, median, std, min, q25, q75, iqr, max, skewness, cv, and outliers.
    '''
    def calc_iqr(x):
        return np.percentile(x.dropna(), 75) - np.percentile(x.dropna(), 25) if len(x.dropna()) >= 2 else 0.0
    
    def calc_cv(x):
        m = np.mean(x.dropna())
        return (np.std(x.dropna(), ddof=1) / m) if abs(m) > 1e-6 else np.nan

    summary = df.groupby(group_cols, observed=False).agg(
        record_count=(value_col, 'count'),
        mean_val=(value_col, 'mean'),
        median_val=(value_col, 'median'),
        std_val=(value_col, 'std'),
        min_val=(value_col, 'min'),
        q25=(value_col, lambda x: np.percentile(x.dropna(), 25) if len(x.dropna()) >= 2 else np.nan),
        q75=(value_col, lambda x: np.percentile(x.dropna(), 75) if len(x.dropna()) >= 2 else np.nan),
        iqr_val=(value_col, calc_iqr),
        max_val=(value_col, 'max'),
        skew_val=(value_col, lambda x: x.skew() if len(x.dropna()) >= 3 else np.nan),
        cv_val=(value_col, calc_cv)
    ).reset_index()
    
    return summary

print("Multi-Group Summary (Region x Category on Sales):")
display(statistical_summary_by_groups(df_corp, ['region', 'category'], 'sales').head(8))"""))

    return cells
