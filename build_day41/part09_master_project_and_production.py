"""
part09_master_project_and_production.py - Week 6 Day 41
Sections 49-56: Master Project (Retail Analytics Reshaping & Data Pipeline System),
6 Required CSV Outputs, Advanced Reusable Pipeline, Pipeline Testing & Asserts,
Performance & Vectorization, Memory Optimization Mini Lab,
Pandas + Visualization Prep, and ML-Ready Feature Store Construction.
"""

def get_cells():
    cells = []

    # Section 49: Master Project Header
    cells.append(('markdown', """---

# 👑 49. Master Project: Retail Analytics Reshaping & Data Pipeline System

Welcome to the **Capstone Production Project** for Day 41.
You will engineer an end-to-end data pipeline that models, cleans, reshapes, validates, and exports a comprehensive multi-table retail analytics system.

```text
========================================================================================
                          CAPSTONE PROJECT ARCHITECTURE
========================================================================================
   [customers]   [products]   [stores]   [calendar]   [sales_transactions]
        │             │           │           │               │
        └─────────────┴─────┬─────┴───────────┴───────────────┘
                            │
                            ▼ (Relational Merge & Line-Item Enrichment)
                  [Merged Operational Core]
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
  1. Wide Reshaping   2. MultiIndex Cube   3. Exploded Tags
  (Monthly Pivots)    (Region-Category)    (Baskets & Channels)
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                            ▼ (Method-Chained Cleaning & Pipeline Testing)
                  [Validated Data Engine]
                            │
        ┌───────────────────┴───────────────────┐
        ▼                                       ▼
  6 Production CSV Outputs              ML-Ready Feature Store
  (Reporting, BI, Dashboards)           (Customer 360 Vectors)
========================================================================================
```"""))

    # Generate Project Relational Tables
    cells.append(('code', """# Synthesize Enterprise Relational Tables for Capstone Project
rng_cap = np.random.default_rng(2026)

# 1. Customers Table (500 entities)
n_cust = 500
df_proj_customers = pd.DataFrame({
    'customer_id': [f'CUST_{i:04d}' for i in range(1, n_cust + 1)],
    'segment': rng_cap.choice(['Enterprise', 'SMB', 'Consumer'], size=n_cust, p=[0.2, 0.4, 0.4]),
    'loyalty_tier': rng_cap.choice(['Gold', 'Silver', 'Bronze'], size=n_cust, p=[0.15, 0.35, 0.50]),
    'tags': [rng_cap.choice(['Tech, Frequent', 'Budget, Bargain', 'VIP, Priority', 'New, Retail']) for _ in range(n_cust)]
})

# 2. Stores Table (10 locations)
df_proj_stores = pd.DataFrame({
    'store_id': [f'STR_{i:02d}' for i in range(1, 11)],
    'region': ['North', 'North', 'South', 'South', 'East', 'East', 'West', 'West', 'Central', 'Central'],
    'store_format': ['Flagship', 'Outlet'] * 5
})

# 3. Products Table (30 SKUs)
n_prod = 30
df_proj_products = pd.DataFrame({
    'product_id': [f'SKU_{i:03d}' for i in range(1, n_prod + 1)],
    'category': rng_cap.choice(['Electronics', 'Apparel', 'Home', 'Office'], size=n_prod),
    'unit_cost': rng_cap.uniform(15.0, 120.0, size=n_prod).round(2),
    'unit_price': rng_cap.uniform(130.0, 350.0, size=n_prod).round(2)
})

# 4. Calendar Dimension (12 Months FY2025)
df_proj_calendar = pd.DataFrame({
    'date': pd.date_range('2025-01-01', '2025-12-31', freq='D')
}).assign(
    month=lambda x: x['date'].dt.strftime('%b'),
    month_num=lambda x: x['date'].dt.month,
    quarter=lambda x: 'Q' + x['date'].dt.quarter.astype(str)
)

# 5. Sales Transactions Fact Table (15,000 orders)
n_sales = 15_000
df_proj_sales = pd.DataFrame({
    'tx_id': [f'TX_{i:06d}' for i in range(1, n_sales + 1)],
    'date': rng_cap.choice(df_proj_calendar['date'], size=n_sales),
    'customer_id': rng_cap.choice(df_proj_customers['customer_id'], size=n_sales),
    'store_id': rng_cap.choice(df_proj_stores['store_id'], size=n_sales),
    'product_id': rng_cap.choice(df_proj_products['product_id'], size=n_sales),
    'units': rng_cap.integers(1, 12, size=n_sales),
    'returns': rng_cap.choice([0, 1], size=n_sales, p=[0.95, 0.05])
})

print(f"Generated Project Tables: Sales={len(df_proj_sales):,} | Customers={len(df_proj_customers)} | Products={len(df_proj_products)}")
"""))

    # Execute Capstone 20 Required Steps
    cells.append(('markdown', """### 🚀 Execution of the 20 Capstone Steps
We execute the 20 analytical transformation steps across a modular, validated workflow."""))

    cells.append(('code', """# STEPS 1-5: Relational Merge, Grain Definition & Line-Item Financials
# Grain: 1 Row = 1 Transaction Line Item
df_merged = (
    df_proj_sales
    .merge(df_proj_customers, on='customer_id', how='inner')
    .merge(df_proj_stores, on='store_id', how='inner')
    .merge(df_proj_products, on='product_id', how='inner')
    .merge(df_proj_calendar, on='date', how='inner')
    .assign(
        revenue=lambda x: (x['units'] * x['unit_price']).round(2),
        cost=lambda x: (x['units'] * x['unit_cost']).round(2),
        profit=lambda x: (x['revenue'] - x['cost']).round(2)
    )
)

# STEP 6: Monthly Metrics
monthly_metrics = df_merged.groupby(['month_num', 'month']).agg(
    total_revenue=('revenue', 'sum'),
    total_profit=('profit', 'sum'),
    total_orders=('tx_id', 'count')
).reset_index().sort_values('month_num')

# STEP 7: Regional Metrics
regional_metrics = df_merged.groupby('region').agg(
    total_revenue=('revenue', 'sum'),
    total_profit=('profit', 'sum')
).reset_index()

# STEP 8: Category Metrics
category_metrics = df_merged.groupby('category').agg(
    total_revenue=('revenue', 'sum'),
    total_units=('units', 'sum')
).reset_index()

# STEP 9: MultiIndex Summaries (Region -> Segment -> Category)
multi_summary = df_merged.groupby(['region', 'segment', 'category']).agg(
    revenue=('revenue', 'sum'),
    profit=('profit', 'sum')
)

# STEP 10-13: Reshape Wide/Long, Melt, Pivot & Pivot Table
wide_monthly = (
    df_merged
    .groupby(['store_id', 'month_num', 'month'])['revenue']
    .sum()
    .reset_index()
    .sort_values('month_num')
    .pivot(index='store_id', columns='month', values='revenue')
)

melted_monthly = wide_monthly.reset_index().melt(
    id_vars='store_id', var_name='month', value_name='revenue'
)

reg_cat_pivot = pd.pivot_table(
    df_merged,
    index='region',
    columns='category',
    values='profit',
    aggfunc='sum',
    fill_value=0.0
)

# STEP 14-15: Stack & Unstack Operations
unstacked_summary = multi_summary.unstack(level='category')
restacked_summary = unstacked_summary.stack(level='category')

# STEP 16: Explode Customer Marketing Tags
exploded_cust_tags = (
    df_merged[['customer_id', 'tags', 'revenue']]
    .assign(tag=lambda x: x['tags'].str.split(','))
    .explode('tag')
    .assign(tag=lambda x: x['tag'].str.strip())
)

# STEP 17: Flatten MultiIndex Columns
flattened_unstacked = unstacked_summary.copy()
flattened_unstacked.columns = [f"{c[0]}_{c[1]}" for c in flattened_unstacked.columns]
flattened_unstacked = flattened_unstacked.reset_index()

print("✅ Steps 1-17 Executed Successfully.")
display(flattened_unstacked.head(4))
"""))

    # Section 50: Final Project Outputs
    cells.append(('markdown', """---

## 💾 50. Final Project Outputs: 6 Production Data Artifacts

Every enterprise analytics pipeline generates standardized artifacts tailored to specific consumers:

| File Name | Primary Consumer | Analytical Purpose |
| :--- | :--- | :--- |
| `retail_cleaned.csv` | Data Lake / Fact Tables | Enriched line-item transactions with verified types and profit margins |
| `retail_long_format.csv` | Tableau / PowerBI / Plotly | Tidy melted records optimized for dynamic timeseries slicing |
| `retail_monthly_summary.csv` | Executive Dashboards | Consolidated monthly financial trajectory and volume metrics |
| `retail_region_category_pivot.csv` | Category Managers | Region $\\times$ Category matrix showing profit distribution |
| `retail_multilevel_summary.csv` | Financial Planning & Analysis | MultiIndex hierarchical cube flattened into clean snake_case |
| `retail_ml_ready.csv` | Scikit-Learn / XGBoost | Customer 360 feature matrix with lifetime metrics & spend trajectory |"""))

    cells.append(('code', """# STEP 18-20: Build ML Store, Validate & Export Artifacts
# Build ML-Ready Customer Feature Matrix
cust_agg_base = df_merged.groupby('customer_id').agg(
    lifetime_orders=('tx_id', 'count'),
    lifetime_revenue=('revenue', 'sum'),
    lifetime_profit=('profit', 'sum'),
    total_returns=('returns', 'sum'),
    avg_order_value=('revenue', 'mean'),
    primary_segment=('segment', 'first'),
    loyalty_tier=('loyalty_tier', 'first')
).assign(
    return_rate=lambda x: (x['total_returns'] / x['lifetime_orders']).round(4)
)

# Pivot Customer Monthly Spend
cust_monthly_spend = (
    df_merged
    .pivot_table(index='customer_id', columns='month', values='revenue', aggfunc='sum', fill_value=0.0)
    .add_prefix('spend_')
)

ml_ready_table = cust_agg_base.join(cust_monthly_spend).reset_index()

# Export all 6 production artifacts
df_merged.head(1000).to_csv('retail_cleaned.csv', index=False)
melted_monthly.to_csv('retail_long_format.csv', index=False)
monthly_metrics.to_csv('retail_monthly_summary.csv', index=False)
reg_cat_pivot.to_csv('retail_region_category_pivot.csv')
flattened_unstacked.to_csv('retail_multilevel_summary.csv', index=False)
ml_ready_table.to_csv('retail_ml_ready.csv', index=False)

print("✅ Successfully generated all 6 Capstone CSV artifacts:")
for fname in ['retail_cleaned.csv', 'retail_long_format.csv', 'retail_monthly_summary.csv',
              'retail_region_category_pivot.csv', 'retail_multilevel_summary.csv', 'retail_ml_ready.csv']:
    print(f"  * {fname:<35} : {os.path.getsize(fname):,} bytes")
"""))

    # Section 51: Advanced Data Pipeline
    cells.append(('markdown', """---

## 🏗️ 51. Advanced Reusable Pipeline: The Production Engine

We encapsulate the entire enterprise transformation pipeline into a production-grade functional pipeline function: `build_analysis_pipeline()`."""))

    cells.append(('code', """def build_analysis_pipeline(df_raw: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Production Analytical Ingestion and Transformation Pipeline.
    Encapsulates schema validation, cleaning, feature derivation, and boundary checks.
    \"\"\"
    required = ['units', 'unit_price', 'unit_cost', 'date']
    for req in required:
        if req not in df_raw.columns:
            raise KeyError(f"Pipeline error: missing required column '{req}'")

    return (
        df_raw
        .assign(
            date=pd.to_datetime(df_raw['date']),
            revenue=lambda x: (x['units'] * x['unit_price']).round(2),
            cost=lambda x: (x['units'] * x['unit_cost']).round(2),
            profit=lambda x: (x['revenue'] - x['cost']).round(2),
            month=lambda x: x['date'].dt.strftime('%b')
        )
        .query("units > 0 and revenue >= 0")
        .sort_values('date')
        .reset_index(drop=True)
    )

# Test the pipeline
pipeline_test_res = df_merged[['units', 'unit_price', 'unit_cost', 'date', 'customer_id']].pipe(build_analysis_pipeline)
print("--- Verified Output of build_analysis_pipeline ---")
display(pipeline_test_res.head(5))
"""))

    # Section 52: Pipeline Testing
    cells.append(('markdown', """---

## 🧪 52. Pipeline Testing & Data Integrity Assertions

Data pipelines must never run blind. Production ETL systems embed automated schema and statistical invariant assertions to halt execution before corrupt data reaches warehouses or models."""))

    cells.append(('code', """# Data Quality & Integrity Validation Test Suite
print("Running Production Pipeline Invariant Assertions...")

# Test 1: Required Columns Existence
required_cols = ['customer_id', 'revenue', 'profit', 'month']
assert all(col in pipeline_test_res.columns for col in required_cols), "Schema test failed!"

# Test 2: Non-Negative Financials
assert (pipeline_test_res['revenue'] >= 0).all(), "Negative revenue detected!"
assert (pipeline_test_res['units'] > 0).all(), "Zero or negative units detected!"

# Test 3: Valid Temporal Range
assert pipeline_test_res['date'].min() >= pd.Timestamp('2025-01-01'), "Date out of range!"
assert pipeline_test_res['date'].max() <= pd.Timestamp('2025-12-31'), "Future date detected!"

# Test 4: Primary Key Integrity in Customer Feature Store
assert ml_ready_table['customer_id'].is_unique, "Customer 360 primary key collision!"

# Test 5: Expected Row Count Boundaries
assert 400 <= len(ml_ready_table) <= 600, f"Unexpected customer count: {len(ml_ready_table)}"

print("✅ ALL 5 PIPELINE INTEGRITY TESTS PASSED WITH ZERO VIOLATIONS!")
"""))

    # Section 53: Performance Section
    cells.append(('markdown', """---

## 🏎️ 53. High-Performance Pandas: Vectorization, Memory & Chunking

To scale Pandas to gigabyte-scale datasets:
1. **Vectorization Over Loops**: Never use Python `for` loops or `.apply(axis=1)` for mathematical calculations; always use vectorized array operations.
2. **Deep Memory Profiling**: Standard `df.info()` underestimates memory usage because string objects store pointers; use `df.memory_usage(deep=True)`.
3. **Categorical Dtypes**: Low-cardinality string columns (`region`, `segment`, `status`) should be converted to `'category'` to replace string pointers with 1-byte integers."""))

    cells.append(('code', """# Inspecting True Deep Memory Footprint
print("--- Deep Memory Footprint Analysis ---")
mem_breakdown = df_merged.memory_usage(deep=True)
print(mem_breakdown / (1024 * 1024))
print(f"\\nTotal Deep Memory: {mem_breakdown.sum() / (1024 * 1024):.2f} MB")
"""))

    # Section 54: Memory Optimization Mini Lab
    cells.append(('markdown', """---

## 🔬 54. Memory Optimization Mini Lab: Up to 80% RAM Reduction

Let's optimize `df_merged` by downcasting integers, converting floats to 32-bit, and casting low-cardinality strings to categorical dtypes."""))

    cells.append(('code', """# Before Optimization
mem_before = df_merged.memory_usage(deep=True).sum() / (1024 * 1024)

# Memory Optimization Transformation
df_optimized = df_merged.astype({
    'region': 'category',
    'segment': 'category',
    'store_format': 'category',
    'category': 'category',
    'loyalty_tier': 'category',
    'units': 'int16',
    'returns': 'int8',
    'unit_price': 'float32',
    'unit_cost': 'float32',
    'revenue': 'float32',
    'profit': 'float32'
})

# After Optimization
mem_after = df_optimized.memory_usage(deep=True).sum() / (1024 * 1024)
savings_pct = ((mem_before - mem_after) / mem_before) * 100

print(f"Memory Before : {mem_before:.2f} MB")
print(f"Memory After  : {mem_after:.2f} MB")
print(f"RAM Reduction : {savings_pct:.1f}% SAVED!")
"""))

    # Section 55: Visualization Preparation
    cells.append(('markdown', """---

## 📈 55. Reshaping for Visualization: Long Format Power

Seaborn and modern visualization packages expect long-format datasets where aesthetic mappings (`x`, `y`, `hue`, `col`) correspond directly to column names.
Let's see how `melted_monthly` powers a multi-store trajectory chart."""))

    cells.append(('code', """# Visualization Preparation Sample
plt.figure(figsize=(10, 4))
sample_stores = melted_monthly[melted_monthly['store_id'].isin(['STR_01', 'STR_02', 'STR_03'])]

for store_id, group in sample_stores.groupby('store_id'):
    plt.plot(group['month'], group['revenue'], marker='o', label=store_id)

plt.title('Monthly Store Revenue Trajectory (Long-Format Ingestion)', fontsize=12, fontweight='bold')
plt.xlabel('Calendar Month')
plt.ylabel('Gross Revenue ($)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()
"""))

    # Section 56: ML Preparation
    cells.append(('markdown', """---

## 🤖 56. Machine Learning Preparation: The Customer 360 Feature Store

Supervised machine learning algorithms (XGBoost, LightGBM, Random Forest) require tabular matrices conforming strictly to:
$$\\text{Row} = \\text{Individual Analytical Entity (Customer)}$$
$$\\text{Columns} = \\text{Engineered Predictive Features}$$

Our Capstone `ml_ready_table` satisfies every requirement:
* Zero multi-level headers.
* Missing values properly imputed ($0.0$).
* Both static lifetime aggregations and dynamic monthly behavioral vectors present."""))

    cells.append(('code', """# Inspect Final Machine Learning Feature Store
print("--- Final ML-Ready Feature Store Architecture ---")
display(ml_ready_table.head(6))
print(f"Feature Vector Dimensions: {ml_ready_table.shape[1]} features for {len(ml_ready_table)} entities.")
"""))

    return cells
