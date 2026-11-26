"""
part03_transform_engine_features.py - Week 7 Day 43
Sections 23-30, 40-45, 55, 57: The Transform Engine, Group Mean & Median,
Deviations from Mean, Percent Difference, Group-Wise Z-Scores,
Within-Group Normalization, Group Percentiles, Group Counts with transform(),
Statistical Feature Engineering, Customer/Product/Regional Behavior Analysis,
Group-Wise Normalization Case Study (Salary), and Small Group Warnings.
"""

def get_cells():
    cells = []

    # Section 23: Aggregation vs Transformation
    cells.append(('markdown', """---

## ⚡ 23. The Core Paradigm: Aggregation vs. Transformation

Mastering `.agg()` vs `.transform()` is the single most critical breakthrough in intermediate-to-advanced Pandas data science.

```text
========================================================================================
                          AGGREGATION vs TRANSFORMATION
========================================================================================

1. AGGREGATION: df.groupby('group')['val'].agg('mean')
   • Cardinality REDUCTION: Collapses rows into a single summary per group.
   • Output Shape: (Number of Unique Groups, 1)

       Input (100 Rows, 4 Groups)           Output (4 Rows)
       ┌────────────────────────┐           ┌────────────────┐
       │ Group A (30 rows)      │           │ Group A: 142.5 │
       │ Group B (25 rows)      │  ──────►  │ Group B: 210.8 │
       │ Group C (25 rows)      │   agg()   │ Group C:  98.2 │
       │ Group D (20 rows)      │           │ Group D: 305.4 │
       └────────────────────────┘           └────────────────┘

2. TRANSFORMATION: df.groupby('group')['val'].transform('mean')
   • Cardinality PRESERVATION: Calculates group metric and broadcasts back to every row.
   • Output Shape: (Original Number of Rows, 1) with IDENTICAL index alignment!

       Input (100 Rows, 4 Groups)           Output (100 Rows, Aligned)
       ┌────────────────────────┐           ┌────────────────┐
       │ Row 0 (Group A): 120   │           │ Row 0: 142.5   │ (Group A Mean)
       │ Row 1 (Group B): 250   │  ──────►  │ Row 1: 210.8   │ (Group B Mean)
       │ Row 2 (Group A): 165   │ transform │ Row 2: 142.5   │ (Group A Mean)
       │ ...                    │           │ ...            │
       │ Row 99 (Group D): 290  │           │ Row 99: 305.4  │ (Group D Mean)
       └────────────────────────┘           └────────────────┘
========================================================================================
```

Because `transform()` produces a Series with the **exact same index and row count** as the parent DataFrame, it can be assigned directly as a new feature column without explicit relational joins!"""))

    # Section 24: Transform Group Mean
    cells.append(('markdown', """---

## 🎯 24. Transform: Broadcasting Group Mean

Let us demonstrate how `.transform('mean')` broadcasts the regional average back to each individual transaction:"""))

    # Code cell: Transform group mean
    cells.append(('code', r"""# Compute regional mean and broadcast to row level
df_corp['region_mean_sales'] = df_corp.groupby('region')['sales'].transform('mean')

print("Row-Level DataFrame with Broadcast Regional Mean:")
display(df_corp[['transaction_id', 'customer_id', 'region', 'sales', 'region_mean_sales']].head(8))

# Verify index alignment and shape preservation
assert len(df_corp['region_mean_sales']) == len(df_corp), "Transform must preserve row cardinality!"
print("\n[SUCCESS] Transform row count strictly matches parent DataFrame.")"""))

    # Section 25: Transform Group Median
    cells.append(('markdown', """---

## 🛡️ 25. Transform: Broadcasting Group Median

When sub-populations contain heavy tails or extreme transactions, broadcasting the group mean injects outlier contamination into baseline features. Broadcasting the **group median** provides a resistant baseline:"""))

    # Code cell: Transform group median
    cells.append(('code', r"""df_corp['region_median_sales'] = df_corp.groupby('region')['sales'].transform('median')
df_corp['category_median_profit'] = df_corp.groupby('category')['profit'].transform('median')

display(df_corp[['region', 'sales', 'region_mean_sales', 'region_median_sales', 'category', 'profit', 'category_median_profit']].head(6))"""))

    # Section 26: Deviation from Group Mean
    cells.append(('markdown', """---

## 📏 26. Deviation from Group Mean: Capturing Local Contrast

Once a group baseline is broadcast, computing row-level residual deviation reveals whether a specific transaction underperformed or overperformed its immediate peers:

$$\\Delta_i = x_i - \\bar{x}_{\\text{group}(i)}$$

* $\\Delta_i > 0$: The transaction exceeded its peer group average.
* $\\Delta_i = 0$: The transaction matched its peer group average.
* $\\Delta_i < 0$: The transaction lagged behind its peer group average."""))

    # Code cell: Deviation from mean
    cells.append(('code', r"""df_corp['sales_vs_region_mean'] = df_corp['sales'] - df_corp['region_mean_sales']
df_corp['sales_vs_region_median'] = df_corp['sales'] - df_corp['region_median_sales']

print("Residual Deviations from Peer Benchmarks:")
display(df_corp[['region', 'sales', 'region_mean_sales', 'sales_vs_region_mean', 'sales_vs_region_median']].head(6))"""))

    # Section 27: Percent Difference from Group Mean
    cells.append(('markdown', """---

## 📈 27. Relative Percentage Deviation: Scale-Independent Comparison

Raw dollar deviations ($\\\\Delta_i = \\$200$) mean vastly different things in a \\$500 category vs. a \\$50,000 category. The **percentage difference** standardizes the deviation:

$$\\text{PctDiff}_i = \\frac{x_i - \\bar{x}_{\\text{group}(i)}}{\\bar{x}_{\\text{group}(i)}} \\times 100$$"""))

    # Code cell: Percent difference
    cells.append(('code', r"""# Safe calculation preventing division by zero
def safe_pct_diff(val, baseline):
    return np.where(np.abs(baseline) > 1e-6, ((val - baseline) / baseline) * 100, np.nan)

df_corp['sales_pct_diff_region_mean'] = safe_pct_diff(df_corp['sales'], df_corp['region_mean_sales'])

print("Transactions with Largest Positive Regional Outperformance:")
display(df_corp.sort_values(by='sales_pct_diff_region_mean', ascending=False)[
    ['region', 'category', 'sales', 'region_mean_sales', 'sales_pct_diff_region_mean']
].head(5))"""))

    # Section 28: Group-Wise Z-Score
    cells.append(('markdown', """---

## 🧪 28. Group-Wise Z-Score: Localized Statistical Anomaly Detection

A global z-score ($z = \\frac{x - \\mu}{\\sigma}$) calculates distance from the entire company's mean. However, an order of \\$2,500 might be routine for Enterprise Infrastructure but an extreme anomaly in Consulting.

The **Group-Wise Z-Score** measures how many local standard deviations an observation lies from its own group mean:

$$z_{i, \\text{group}} = \\frac{x_i - \\bar{x}_{\\text{group}(i)}}{s_{\\text{group}(i)}}$$

### Why Local Z-Scores Matter in Fraud & ML:
1. **Unmasks Hidden Local Anomalies**: A value normal on a global scale can be 4 standard deviations above its local group mean.
2. **Eliminates False Global Alarms**: A high value in an intrinsically expensive category is not mistakenly flagged as fraud."""))

    # Code cell: Group-wise z-score
    cells.append(('code', r"""# Calculate group-wise standard deviation and mean
region_std = df_corp.groupby('region')['sales'].transform('std')

# Global vs Group Z-Score
df_corp['global_sales_zscore'] = (df_corp['sales'] - df_corp['sales'].mean()) / df_corp['sales'].std()
df_corp['regional_sales_zscore'] = (df_corp['sales'] - df_corp['region_mean_sales']) / region_std

# Find cases where global and local perspectives diverge
zscore_comparison = df_corp[['region', 'sales', 'global_sales_zscore', 'regional_sales_zscore']].copy()
zscore_comparison['zscore_delta'] = (zscore_comparison['regional_sales_zscore'] - zscore_comparison['global_sales_zscore']).abs()

print("Cases with Largest Discrepancy Between Global and Local Z-Scores:")
display(zscore_comparison.sort_values(by='zscore_delta', ascending=False).head(6))"""))

    # Section 29: Normalization Within Groups
    cells.append(('markdown', """---

## 🎚️ 29. Normalization Within Groups: Min-Max Scaling per Cohort

Min-max normalization maps values to the $[0, 1]$ interval. When performed globally, categories with smaller scales are crushed into a narrow sub-range near $0.0$.

**Within-Group Normalization** scales each observation relative to the empirical boundaries of its own cohort:

$$x_{\\text{norm}, i} = \\frac{x_i - \\min(\\text{group})}{\\max(\\text{group}) - \\min(\\text{group})}$$"""))

    # Code cell: Group-relative normalization
    cells.append(('code', r"""def group_min_max(s):
    min_v = s.min()
    max_v = s.max()
    if max_v - min_v < 1e-6:
        return 0.5 # Default when group has zero variance
    return (s - min_v) / (max_v - min_v)

df_corp['sales_group_minmax'] = df_corp.groupby('region')['sales'].transform(group_min_max)
df_corp['sales_global_minmax'] = (df_corp['sales'] - df_corp['sales'].min()) / (df_corp['sales'].max() - df_corp['sales'].min())

display(df_corp[['region', 'sales', 'sales_global_minmax', 'sales_group_minmax']].head(6))"""))

    # Section 30: Group Percentile Rank
    cells.append(('markdown', """---

## 🥇 30. Group Percentile: Cumulative Relative Standing

Percentile rank indicates the proportion of peer observations that scored less than or equal to the current observation:
$$P_{i, \\text{group}} = \\frac{\\text{Rank}_i - 1}{N_{\\text{group}} - 1} \\in [0, 1]$$

Pandas makes this effortless with `.rank(pct=True)` inside a grouped transform:"""))

    # Code cell: Group percentile
    cells.append(('code', r"""df_corp['regional_sales_percentile'] = (
    df_corp.groupby('region')['sales']
           .rank(pct=True)
)

print("Regional Percentile Ranking (Top 5 rows):")
display(df_corp[['region', 'sales', 'regional_sales_percentile']].head(6))"""))

    # Section 40: Group Counts with transform
    cells.append(('markdown', """---

## 🔢 40. Group Counts with `transform()`: Analytical Frequency Features

Knowing the total number of transactions in an observation's cohort is a powerful predictive feature in machine learning. It provides an immediate proxy for entity popularity, cohort sample reliability, or customer engagement level:"""))

    # Code cell: Group counts with transform
    cells.append(('code', r"""df_corp['region_txn_count'] = df_corp.groupby('region')['sales'].transform('size')
df_corp['cust_txn_count'] = df_corp.groupby('customer_id')['sales'].transform('size')

print("Row-Level Group Size Features:")
display(df_corp[['transaction_id', 'customer_id', 'cust_txn_count', 'region', 'region_txn_count']].head(6))"""))

    # Section 41: Statistical Feature Engineering Suite
    cells.append(('markdown', """---

## 🛠️ 41. Statistical Feature Engineering: The Complete Production Suite

Let us synthesize these concepts into a cohesive statistical feature engineering pipeline. Given an entity and value column, we construct 11 distinct statistical features simultaneously:"""))

    # Code cell: Complete Feature Engineering Suite
    cells.append(('code', r"""def build_grouped_statistical_features(df, group_col, value_col, prefix=None):
    '''
    Engineers 11 leak-free statistical features for a specified group-value pair.
    '''
    pfx = prefix or f"{group_col}_{value_col}"
    res = pd.DataFrame(index=df.index)
    
    # 1-5: Moments & Extremes
    res[f"{pfx}_mean"] = df.groupby(group_col)[value_col].transform('mean')
    res[f"{pfx}_median"] = df.groupby(group_col)[value_col].transform('median')
    res[f"{pfx}_std"] = df.groupby(group_col)[value_col].transform('std')
    res[f"{pfx}_min"] = df.groupby(group_col)[value_col].transform('min')
    res[f"{pfx}_max"] = df.groupby(group_col)[value_col].transform('max')
    
    # 6: Group Cardinality
    res[f"{pfx}_count"] = df.groupby(group_col)[value_col].transform('size')
    
    # 7-8: Deviations
    res[f"{pfx}_diff_mean"] = df[value_col] - res[f"{pfx}_mean"]
    res[f"{pfx}_ratio_median"] = np.where(res[f"{pfx}_median"] > 1e-6, df[value_col] / res[f"{pfx}_median"], 1.0)
    
    # 9: Local Z-Score (handle zero std)
    safe_std = np.where(res[f"{pfx}_std"] > 1e-6, res[f"{pfx}_std"], np.nan)
    res[f"{pfx}_zscore"] = (df[value_col] - res[f"{pfx}_mean"]) / safe_std
    res[f"{pfx}_zscore"] = res[f"{pfx}_zscore"].fillna(0.0)
    
    # 10: Percentile Rank
    res[f"{pfx}_pct_rank"] = df.groupby(group_col)[value_col].rank(pct=True)
    
    # 11: Dense Rank
    res[f"{pfx}_dense_rank"] = df.groupby(group_col)[value_col].rank(ascending=False, method='dense')
    
    return res

features_region_sales = build_grouped_statistical_features(df_corp, 'region', 'sales')
print("Constructed 11 Group-Relative Statistical Features:")
display(features_region_sales.head(5))"""))

    # Section 42: Business Feature Example (Customer Level)
    cells.append(('markdown', """---

## 💼 42. Business Application: Customer-Centric Statistical Profiling

In fraud detection, churn prediction, and lifetime value modeling, individual transactions must be evaluated against the customer's historical behavioral baseline:"""))

    # Code cell: Customer feature profiling
    cells.append(('code', r"""cust_features = build_grouped_statistical_features(df_corp, 'customer_id', 'sales', prefix='cust')
df_cust_augmented = pd.concat([df_corp[['transaction_id', 'customer_id', 'sales']], cust_features], axis=1)

print("Customer-Relative Transaction Features (Sample):")
display(df_cust_augmented.head(6))"""))

    # Section 43: Customer Behavior Analysis
    cells.append(('markdown', """---

## 👥 43. Customer Behavior Analysis: Aggregate Portfolio Profiling

In addition to row-level features, marketing and finance teams require customer-level summary rollups:"""))

    # Code cell: Customer Behavior Rollup
    cells.append(('code', r"""customer_portfolio = df_corp.groupby('customer_id').agg(
    total_spend=('sales', 'sum'),
    avg_ticket=('sales', 'mean'),
    median_ticket=('sales', 'median'),
    order_count=('sales', 'count'),
    spend_std=('sales', 'std'),
    max_order=('sales', 'max'),
    min_order=('sales', 'min')
).reset_index()

customer_portfolio['spend_cv'] = np.where(
    customer_portfolio['avg_ticket'] > 0,
    customer_portfolio['spend_std'].fillna(0) / customer_portfolio['avg_ticket'],
    0.0
)
customer_portfolio['customer_spend_percentile'] = customer_portfolio['total_spend'].rank(pct=True)

print("Customer Behavioral Profile (Top 5 Customers by Spend):")
display(customer_portfolio.sort_values(by='total_spend', ascending=False).head(5))"""))

    # Section 44: Product Category Analysis
    cells.append(('markdown', """---

## 📦 44. Product Performance & Margin Analysis

Let us analyze product category performance across gross sales, net profit, and realized profit margins:"""))

    # Code cell: Product Category Performance
    cells.append(('code', r"""category_perf = df_corp.groupby('category').agg(
    total_sales=('sales', 'sum'),
    avg_sales=('sales', 'mean'),
    median_sales=('sales', 'median'),
    total_profit=('profit', 'sum'),
    avg_profit=('profit', 'mean'),
    total_units=('quantity', 'sum'),
    order_count=('sales', 'count')
).reset_index()

category_perf['profit_margin_pct'] = (category_perf['total_profit'] / category_perf['total_sales']) * 100
category_perf['sales_share_pct'] = (category_perf['total_sales'] / category_perf['total_sales'].sum()) * 100
category_perf['category_rank'] = category_perf['total_sales'].rank(ascending=False)

print("Product Category Performance Analysis:")
display(category_perf.sort_values(by='total_sales', ascending=False))"""))

    # Section 45: Regional Performance Summary
    cells.append(('markdown', """---

## 🌍 45. Regional Performance Analysis

Let us synthesize regional metrics into an executive-ready table:"""))

    # Code cell: Regional Summary
    cells.append(('code', r"""regional_perf = df_corp.groupby('region').agg(
    total_revenue=('sales', 'sum'),
    aov=('sales', 'mean'),
    median_order_value=('sales', 'median'),
    sales_std=('sales', 'std'),
    transaction_count=('sales', 'count'),
    max_ticket=('sales', 'max'),
    min_ticket=('sales', 'min')
).reset_index()

regional_perf['revenue_cv'] = regional_perf['sales_std'] / regional_perf['aov']
regional_perf['revenue_share_pct'] = (regional_perf['total_revenue'] / regional_perf['total_revenue'].sum()) * 100

print("Executive Regional Performance Summary:")
display(regional_perf.sort_values(by='total_revenue', ascending=False))"""))

    # Section 55: Case Study: Salary Normalization
    cells.append(('markdown', """---

## 💼 55. Case Study: Within-Group Salary Equity & Normalization

Comparing salaries across an enterprise without conditioning on department and experience produces invalid conclusions. An entry-level software engineer earning \\$95,000 may be at the 20th percentile in Engineering, while a senior community manager earning \\$85,000 may be at the 95th percentile in Support."""))

    # Code cell: Salary Case Study
    cells.append(('code', r"""# Build synthetic corporate compensation dataset
n_emp = 1200
depts = ['Engineering', 'Product', 'Data Science', 'Sales', 'Customer Support', 'Human Resources']

comp_records = []
for i in range(n_emp):
    dept = rng.choice(depts, p=[0.30, 0.15, 0.15, 0.20, 0.10, 0.10])
    exp = rng.integers(1, 21)
    
    # Department base salary distributions
    base_salaries = {
        'Engineering': (110000, 22000),
        'Product': (105000, 20000),
        'Data Science': (115000, 25000),
        'Sales': (80000, 35000),
        'Customer Support': (55000, 12000),
        'Human Resources': (65000, 14000)
    }
    mu, sigma = base_salaries[dept]
    salary = np.round(rng.normal(mu, sigma) + (exp * 3200), -2)
    salary = max(salary, 35000) # Minimum threshold
    
    comp_records.append({
        'employee_id': f"EMP-{2000 + i}",
        'department': dept,
        'experience_years': exp,
        'salary': salary
    })

df_comp_audit = pd.DataFrame(comp_records)

# Compute within-department metrics
df_comp_audit['dept_mean_salary'] = df_comp_audit.groupby('department')['salary'].transform('mean')
df_comp_audit['dept_median_salary'] = df_comp_audit.groupby('department')['salary'].transform('median')
df_comp_audit['dept_std_salary'] = df_comp_audit.groupby('department')['salary'].transform('std')
df_comp_audit['dept_salary_percentile'] = df_comp_audit.groupby('department')['salary'].rank(pct=True)
df_comp_audit['dept_zscore'] = (df_comp_audit['salary'] - df_comp_audit['dept_mean_salary']) / df_comp_audit['dept_std_salary']
df_comp_audit['diff_from_dept_median'] = df_comp_audit['salary'] - df_comp_audit['dept_median_salary']

print("Compensation Audit Sample (Department-Relative Standing):")
display(df_comp_audit[['employee_id', 'department', 'experience_years', 'salary', 
                       'dept_median_salary', 'diff_from_dept_median', 'dept_salary_percentile', 'dept_zscore']].head(8))"""))

    # Section 57: Small Group Warnings
    cells.append(('markdown', """---

## ⚠️ 57. The Small-Group Hazard: Why Underpowered Cohorts Distort Statistics

Statistical estimators depend directly on degrees of freedom:
* Group Size $N = 1$: Standard deviation is strictly undefined ($0/0$ or $\\text{NaN}$ due to $N - 1 = 0$ in Bessel's correction). Variance cannot be computed.
* Group Size $N = 2$: Degrees of freedom $= 1$. A single noisy observation swings the group mean by $50\\%$ and standard deviation estimate has catastrophic error bounds.
* Group Size $N < 10$: Quantiles and percentiles are highly unstable step-functions.

Let us build an automated defensive feature that flags underpowered cohorts:"""))

    # Code cell: Small Group Warning
    cells.append(('code', r"""def create_sample_size_flag(df, group_col, min_threshold=15):
    '''
    Computes group size via transform and generates statistical reliability flags.
    '''
    group_sizes = df.groupby(group_col)[df.columns[0]].transform('size')
    
    is_fragile = group_sizes < min_threshold
    status = np.where(group_sizes < 5, 'CRITICAL_SMALL_SAMPLE',
             np.where(group_sizes < min_threshold, 'WARNING_UNDERPOWERED', 'STATISTICALLY_STABLE'))
    
    return pd.DataFrame({
        f"{group_col}_sample_size": group_sizes,
        f"{group_col}_is_fragile": is_fragile,
        f"{group_col}_sample_status": status
    }, index=df.index)

sample_audit = create_sample_size_flag(df_corp, 'customer_id', min_threshold=10)
print("Sample Size Audit on Customers (Sample):")
display(sample_audit['customer_id_sample_status'].value_counts().to_frame())"""))

    return cells
