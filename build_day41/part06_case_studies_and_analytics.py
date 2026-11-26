"""
part06_case_studies_and_analytics.py - Week 6 Day 41
Sections 42-45: Advanced 35,000-Row Business Dataset,
Business Reshaping Case Study (10 Tasks),
Advanced E-Commerce Relational Case Study (10 Steps),
and MultiIndex Multi-Dimensional Analytics Project.
"""

def get_cells():
    cells = []

    # Section 42: Advanced Business Dataset
    cells.append(('markdown', """---

## 🏢 42. Advanced Enterprise Business Dataset (35,000 Transactions)

To simulate enterprise-grade data science environments, we generate a synthetic transaction log with **35,000 records** spanning 12 months, 4 geographical regions, 12 stores, 5 retail departments, and 4 customer tiers.

### Data Schema:
* `date`: Daily timestamps across FY2025 (`2025-01-01` to `2025-12-31`)
* `region`: Geographic theater (`North`, `South`, `East`, `West`)
* `store`: Store identifier (`Store_01` to `Store_12`)
* `department`: Operational division (`Electronics`, `Apparel`, `Home`, `Beauty`, `Sports`)
* `product`: SKU classification
* `category`: Merchandising category
* `customer_segment`: Buyer classification (`Enterprise`, `SMB`, `Consumer`, `VIP`)
* `sales`: Gross transaction amount ($)
* `cost`: Cost of Goods Sold ($)
* `units`: Quantity sold
* `returns`: Units returned"""))

    cells.append(('code', """# Synthesize 35,000 enterprise transaction records
rng = np.random.default_rng(42)
N_ROWS = 35_000

dates = pd.date_range('2025-01-01', '2025-12-31', freq='D')
regions = ['North', 'South', 'East', 'West']
stores = [f'Store_{i:02d}' for i in range(1, 13)]
departments = {
    'Electronics': ['Laptops', 'Audio', 'Smartphones', 'Accessories'],
    'Apparel': ['Menswear', 'Womenswear', 'Footwear', 'Outerwear'],
    'Home': ['Furniture', 'Kitchen', 'Bedding', 'Decor'],
    'Beauty': ['Skincare', 'Fragrance', 'Haircare', 'Cosmetics'],
    'Sports': ['Fitness', 'Outdoor', 'Athletic_Wear', 'Footwear']
}
segments = ['Enterprise', 'SMB', 'Consumer', 'VIP']

# Generate random choices
chosen_dates = rng.choice(dates, size=N_ROWS)
chosen_regions = rng.choice(regions, size=N_ROWS, p=[0.30, 0.25, 0.25, 0.20])
chosen_stores = rng.choice(stores, size=N_ROWS)
dept_keys = list(departments.keys())
chosen_depts = rng.choice(dept_keys, size=N_ROWS, p=[0.25, 0.25, 0.20, 0.15, 0.15])
chosen_cats = [rng.choice(departments[d]) for d in chosen_depts]
chosen_products = [f'SKU_{d[:3].upper()}_{rng.integers(100, 999)}' for d in chosen_depts]
chosen_segments = rng.choice(segments, size=N_ROWS, p=[0.20, 0.35, 0.35, 0.10])

# Quantities and financials
units = rng.integers(1, 25, size=N_ROWS)
base_prices = {'Electronics': 280.0, 'Apparel': 65.0, 'Home': 140.0, 'Beauty': 45.0, 'Sports': 85.0}
unit_prices = np.array([base_prices[d] * rng.uniform(0.75, 1.35) for d in chosen_depts])
unit_costs = unit_prices * rng.uniform(0.45, 0.70, size=N_ROWS)

sales = np.round(units * unit_prices, 2)
cost = np.round(units * unit_costs, 2)
returns = rng.choice([0, 1, 2], size=N_ROWS, p=[0.92, 0.06, 0.02])

df_enterprise = pd.DataFrame({
    'date': chosen_dates,
    'region': chosen_regions,
    'store': chosen_stores,
    'department': chosen_depts,
    'category': chosen_cats,
    'product': chosen_products,
    'customer_segment': chosen_segments,
    'units': units,
    'sales': sales,
    'cost': cost,
    'returns': returns
}).sort_values('date').reset_index(drop=True)

print(f"✅ Generated Enterprise Dataset: {len(df_enterprise):,} rows | {df_enterprise.shape[1]} columns")
print(f"Memory Usage: {df_enterprise.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
display(df_enterprise.head())
"""))

    # Section 43: Business Reshaping Case Study
    cells.append(('markdown', """---

## 📊 43. Business Reshaping Case Study: 10 Executive Tasks

Using `df_enterprise`, we execute a comprehensive 10-task reshaping workflow simulating an enterprise retail performance audit."""))

    cells.append(('code', """# Enrich with Month for Timeseries Reshaping
df_biz = df_enterprise.assign(
    month=df_enterprise['date'].dt.strftime('%b'),
    month_num=df_enterprise['date'].dt.month,
    profit=lambda x: (x['sales'] - x['cost']).round(2)
)

print("--- TASK 1: Monthly Sales Wide Table (Store x Month) ---")
# Pivot aggregated sales by store across months
task1_wide = (
    df_biz
    .groupby(['store', 'month_num', 'month'])['sales']
    .sum()
    .reset_index()
    .sort_values('month_num')
    .pivot(index='store', columns='month', values='sales')
)
display(task1_wide.iloc[:5, :6])

print("\\n--- TASK 2: Unpivot (Melt) Back to Long Format ---")
task2_long = (
    task1_wide
    .reset_index()
    .melt(id_vars='store', var_name='month', value_name='monthly_sales')
)
display(task2_long.head(6))

print("\\n--- TASK 3: Region x Department Pivot Table with Profit & Margins ---")
task3_pivot = pd.pivot_table(
    df_biz,
    index='region',
    columns='department',
    values='profit',
    aggfunc=['sum', 'mean'],
    fill_value=0.0
)
display(task3_pivot)

print("\\n--- TASK 4: MultiIndex Summary (Region -> Segment -> Department) ---")
task4_multi = (
    df_biz
    .groupby(['region', 'customer_segment', 'department'])
    .agg(
        total_sales=('sales', 'sum'),
        total_profit=('profit', 'sum'),
        total_units=('units', 'sum')
    )
)
display(task4_multi.head(8))

print("\\n--- TASK 5: Unstack 'region' from the MultiIndex ---")
task5_unstack = task4_multi.unstack(level='region')
display(task5_unstack.head(5))

print("\\n--- TASK 6: Stack 'department' into the Row Index ---")
task6_stack = task5_unstack.stack(level='region')
display(task6_stack.head(6))

print("\\n--- TASK 7: Structural Comparison of Representations ---")
print(f"Task 4 (MultiIndex Rows) Shape : {task4_multi.shape}")
print(f"Task 5 (Unstacked Region) Shape: {task5_unstack.shape}")
print(f"Task 6 (Restacked) Shape       : {task6_stack.shape}")

print("\\n--- TASK 8: Month-over-Month Revenue Growth Across Reshaped Months ---")
monthly_trend = (
    df_biz
    .groupby(['month_num', 'month'])['sales']
    .sum()
    .reset_index()
    .sort_values('month_num')
    .set_index('month')
    .assign(
        mom_growth_pct=lambda x: (x['sales'].pct_change() * 100).round(2)
    )
)
display(monthly_trend)

print("\\n--- TASK 9: Visualization-Ready Long Dataset for Seaborn/Plotly ---")
viz_ready_long = (
    df_biz
    .groupby(['region', 'department', 'month_num', 'month'])
    .agg(revenue=('sales', 'sum'), profit=('profit', 'sum'))
    .reset_index()
    .sort_values(['region', 'department', 'month_num'])
)
display(viz_ready_long.head(6))

print("\\n--- TASK 10: Export Final Clean Analytical Artifacts ---")
viz_ready_long.to_csv('retail_long_format.csv', index=False)
print("✅ Saved 'retail_long_format.csv' successfully.")
"""))

    # Section 44: Advanced E-Commerce Case Study
    cells.append(('markdown', """---

## 🛒 44. Advanced E-Commerce Relational Case Study: 10-Step Feature Engine

Connecting directly to Day 40 relational merges, we take 4 relational tables, join them, reshape customer behaviors across calendar months, and build an **ML-Ready Customer Feature Store**."""))

    cells.append(('code', """# Build 4 Relational E-Commerce Tables
rng_ec = np.random.default_rng(101)

# 1. Customers Dimension
customers = pd.DataFrame({
    'customer_id': [f'CUST_{i:04d}' for i in range(1, 101)],
    'segment': rng_ec.choice(['VIP', 'Standard', 'Budget'], size=100, p=[0.2, 0.5, 0.3]),
    'region': rng_ec.choice(['North', 'South', 'East', 'West'], size=100)
})

# 2. Products Dimension
products = pd.DataFrame({
    'product_id': [f'PROD_{i:03d}' for i in range(1, 21)],
    'category': rng_ec.choice(['Hardware', 'Software', 'Services'], size=20),
    'unit_cost': rng_ec.uniform(20.0, 150.0, size=20).round(2),
    'unit_price': rng_ec.uniform(160.0, 450.0, size=20).round(2)
})

# 3. Orders Fact
orders = pd.DataFrame({
    'order_id': [f'ORD_{i:05d}' for i in range(1, 401)],
    'customer_id': rng_ec.choice(customers['customer_id'], size=400),
    'order_date': rng_ec.choice(pd.date_range('2025-01-01', '2025-06-30', freq='D'), size=400),
    'channel': rng_ec.choice(['Web', 'Mobile', 'InStore'], size=400)
})

# 4. Order Items Fact
order_items = pd.DataFrame({
    'order_id': rng_ec.choice(orders['order_id'], size=850),
    'product_id': rng_ec.choice(products['product_id'], size=850),
    'qty': rng_ec.integers(1, 6, size=850)
})

print("--- 10-STEP E-COMMERCE ANALYTICAL SEQUENCE ---")

# Step 1: Relational Merge
merged_ec = (
    order_items
    .merge(orders, on='order_id', how='inner')
    .merge(products, on='product_id', how='inner')
    .merge(customers, on='customer_id', how='inner')
)

# Step 2: Line-Item Financials
enriched_ec = merged_ec.assign(
    revenue=lambda x: (x['qty'] * x['unit_price']).round(2),
    profit=lambda x: (x['revenue'] - (x['qty'] * x['unit_cost'])).round(2),
    month=lambda x: x['order_date'].dt.strftime('%b')
)

# Step 3 & 4: Customer-Month Aggregations
cust_month_agg = (
    enriched_ec
    .groupby(['customer_id', 'segment', 'month'])
    .agg(
        monthly_spend=('revenue', 'sum'),
        monthly_orders=('order_id', 'nunique')
    )
    .reset_index()
)

# Step 5: Reshape into Wide Matrix (Customer Monthly Spend)
cust_wide = cust_month_agg.pivot(
    index=['customer_id', 'segment'],
    columns='month',
    values='monthly_spend'
).fillna(0.0)

# Step 6: Melt Back to Long Format for Validation
cust_melted = cust_wide.reset_index().melt(
    id_vars=['customer_id', 'segment'],
    var_name='month',
    value_name='monthly_spend'
)

# Step 7: Create MultiIndex Summary
cust_multi = enriched_ec.groupby(['segment', 'category', 'channel']).agg(
    total_rev=('revenue', 'sum'),
    avg_order_val=('revenue', 'mean')
)

# Step 8: Unstack Metrics
unstacked_channel = cust_multi.unstack(level='channel')

# Step 9: Flatten MultiIndex Columns
unstacked_channel.columns = [
    f"{col[0]}_{col[1]}" for col in unstacked_channel.columns
]
flat_channel_summary = unstacked_channel.reset_index()

# Step 10: Final ML-Ready Feature Matrix (1 Row Per Customer)
ml_ready_customers = (
    enriched_ec
    .groupby('customer_id')
    .agg(
        lifetime_revenue=('revenue', 'sum'),
        lifetime_profit=('profit', 'sum'),
        total_orders=('order_id', 'nunique'),
        avg_units_per_order=('qty', 'mean'),
        primary_segment=('segment', 'first'),
        primary_region=('region', 'first')
    )
    .join(cust_wide.add_prefix('spend_'), how='left')
    .fillna(0.0)
    .reset_index()
)

print("--- Step 10: Final ML-Ready Customer Feature Matrix (Shape: {ml_ready_customers.shape}) ---")
display(ml_ready_customers.head(6))
"""))

    # Section 45: MultiIndex Analytics Project
    cells.append(('markdown', """---

## 🧩 45. MultiIndex Multi-Dimensional Analytics Project

Build a deep hierarchical structure: `Region` $\rightarrow$ `Category` $\rightarrow$ `Month`, and master surgical cross-sectional extraction."""))

    cells.append(('code', """# Build 3-level analytical hierarchy
cube_df = (
    df_biz
    .groupby(['region', 'category', 'month'])
    .agg(
        revenue=('sales', 'sum'),
        profit=('profit', 'sum'),
        units=('units', 'sum')
    )
    .sort_index()
)

print("--- 3-Level MultiIndex Analytics Cube ---")
display(cube_df.head(10))

print("\\n1. Select Single Region ('North'):")
display(cube_df.loc['North'].head(4))

print("\\n2. Select Specific Region & Category ('North', 'Accessories'):")
display(cube_df.loc[('North', 'Accessories')].head(4))

print("\\n3. Cross-Section with xs(): Select Month == 'Jan' across ALL Regions and Categories:")
jan_cross_section = cube_df.xs('Jan', level='month')
display(jan_cross_section.head(6))

print("\\n4. Unstack 'month' to compare revenue progression side-by-side:")
unstacked_months = cube_df['revenue'].unstack(level='month')
display(unstacked_months.head(6))
"""))

    return cells
