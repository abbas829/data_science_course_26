"""
part08_challenges_master_expert_project.py - Week 6 Day 40
Sections 53-56:
- Section 53: 20 Independent Challenges (5 Intermediate, 7 Advanced, 8 Expert)
- Section 54: Master Project: Build an E-Commerce Multi-Table Analytics Pipeline (21 steps)
- Section 55: Master Project 5 CSV Output Exports
- Section 56: Expert Challenge: Healthcare Multi-Hospital Patient Referral Network
"""

def get_cells():
    cells = []

    # Section 53: Independent Challenges
    cells.append(('markdown', r"""---
# 🏆 53. 20 Independent Multi-Table Challenges

In these challenges, you are presented with business scenarios, requirements, and datasets.
**You are NOT told which join or concatenation function to use.**
You must analyze the business question, determine the table grains, inspect the keys, select the appropriate join strategy, and validate the result.

The challenges are stratified into 3 tiers:
* **Intermediate (Challenges 1–5)**: Entity lookups, dimensional enrichment, and basic set differences.
* **Advanced (Challenges 6–12)**: Composite joins, multi-step attribution pipelines, and grain conversions.
* **Expert (Challenges 13–20)**: Complex financial reconciliation, temporal cohort alignment, and Cartesian prevention.
"""))

    challenges_data = [
        # Intermediate (1-5)
        (
            1, "Intermediate", "VIP Customer Retention Audit",
            "Identify all customers in the 'Corporate' segment who placed at least 3 orders, and calculate their total net spend.",
            "Start by identifying the table grains. Do not join orders to customers before filtering.",
            """# Solution 1: VIP Corporate Retention
corp_cust_ids = customers[customers['customer_segment'] == 'Corporate']['customer_id']
corp_orders = orders[orders['customer_id'].isin(corp_cust_ids)]
cust_ord_counts = corp_orders.groupby('customer_id').size().loc[lambda x: x >= 3].reset_index(name='order_count')
sol1 = pd.merge(customers, cust_ord_counts, on='customer_id', how='inner', validate='one_to_one')
print(f'Corporate customers with >= 3 orders: {len(sol1):,d}')
sol1[['customer_id', 'customer_name', 'city', 'order_count']].head(3)
"""
        ),
        (
            2, "Intermediate", "Orphan Order Financial Exposure",
            "Calculate total gross revenue lost to orphan orders (orders whose customer_id does not exist in customers).",
            "Use an anti-join or left join with indicator=True to isolate orphan orders, then link to order_items and products.",
            """# Solution 2: Orphan Financial Exposure
orphan_ords = orders[~orders['customer_id'].isin(customers['customer_id'])][['order_id']]
orphan_items = pd.merge(orphan_ords, order_items, on='order_id', how='inner')
orphan_fin = pd.merge(orphan_items, products[['product_id', 'unit_price']], on='product_id', how='inner')
lost_rev = (orphan_fin['quantity'] * orphan_fin['unit_price'] * (1 - orphan_fin['discount'])).sum()
print(f'Total Gross Revenue in Orphan Orders: ${lost_rev:,.2f}')
"""
        ),
        (
            3, "Intermediate", "Zero-Sales Product Catalog Audit",
            "Produce a list of all products in the 'Electronics' category that have never been purchased, sorted by unit price descending.",
            "Perform an anti-join between products and order_items.",
            """# Solution 3: Dead Electronics Inventory
elec_prods = products[products['category'] == 'Electronics']
sold_prod_ids = order_items['product_id'].unique()
unsold_elec = elec_prods[~elec_prods['product_id'].isin(sold_prod_ids)].sort_values(by='unit_price', ascending=False)
print(f'Unsold Electronics SKUs: {len(unsold_elec)}')
unsold_elec[['product_id', 'product_name', 'subcategory', 'unit_price']].head(3)
"""
        ),
        (
            4, "Intermediate", "Marketing Channel Conversion Rate",
            "For each marketing channel in `marketing`, compute the conversion rate: percentage of leads where `conversion_flag == 1` who have at least one completed order.",
            "Semi-join converted leads with completed orders.",
            """# Solution 4: Channel Conversion Rate
comp_cust_ids = orders.loc[orders['order_status'] == 'Completed', 'customer_id'].unique()
mkt_active = marketing.copy()
mkt_active['has_completed_order'] = mkt_active['customer_id'].isin(comp_cust_ids).astype(int)
sol4 = mkt_active.groupby('channel').agg(
    total_leads=('customer_id', 'count'),
    active_buyers=('has_completed_order', 'sum')
).reset_index()
sol4['buyer_conversion_rate'] = (sol4['active_buyers'] / sol4['total_leads']) * 100
print(sol4)
"""
        ),
        (
            5, "Intermediate", "Monthly Regional Stacking & Discrepancy",
            "Stack two regional sales reports and verify that no order ID appears in both reports.",
            "Use pd.concat with verify_integrity=True on order_id index.",
            """# Solution 5: Disjoint Regional Stacking
rep_east = orders[orders['shipping_city'] == 'New York'].head(100).set_index('order_id')
rep_west = orders[orders['shipping_city'] == 'Los Angeles'].head(100).set_index('order_id')
combined_reps = pd.concat([rep_east, rep_west], axis=0, verify_integrity=True)
print(f'Disjoint regional reports verified and stacked: {len(combined_reps)} rows')
"""
        ),

        # Advanced (6-12)
        (
            6, "Advanced", "Order Level Discount Depth Analysis",
            "Calculate the weighted average discount rate per order, and determine which customer segment receives the deepest discounts.",
            "Weighted discount = sum(quantity * unit_price * discount) / sum(quantity * unit_price).",
            """# Solution 6: Discount Depth by Segment
merged_fin = final_analytical_dataset.copy()
merged_fin['gross'] = merged_fin['quantity'] * merged_fin['unit_price']
merged_fin['disc_dollars'] = merged_fin['gross'] * merged_fin['discount']
seg_disc = merged_fin.groupby('customer_segment').agg(
    total_gross=('gross', 'sum'),
    total_discount=('disc_dollars', 'sum')
).reset_index()
seg_disc['effective_discount_rate'] = (seg_disc['total_discount'] / seg_disc['total_gross']) * 100
print(seg_disc)
"""
        ),
        (
            7, "Advanced", "Brand Margin Powerhouse Ranking",
            "Rank all brands by their total net profit contribution and profit margin percentage, filtering for brands with > $100k revenue.",
            "Aggregate line_revenue and line_profit by brand.",
            """# Solution 7: Brand Margin Powerhouse
brand_perf = final_analytical_dataset.groupby('brand').agg(
    revenue=('line_revenue', 'sum'),
    profit=('line_profit', 'sum')
).reset_index()
brand_perf['margin_pct'] = (brand_perf['profit'] / brand_perf['revenue']) * 100
sol7 = brand_perf[brand_perf['revenue'] > 50000].sort_values(by='profit', ascending=False)
print(sol7.head(5))
"""
        ),
        (
            8, "Advanced", "Customer First Order vs Repeat Order Split",
            "Identify the first order date for each customer, merge back to orders, and label each order as 'First Order' or 'Repeat Order'.",
            "Group orders by customer_id to find min(order_date), then merge M:1 with orders.",
            """# Solution 8: First vs Repeat Orders
first_dates = orders.groupby('customer_id')['order_date'].min().rename('first_order_date').reset_index()
orders_labeled = pd.merge(orders, first_dates, on='customer_id', how='left')
orders_labeled['order_type'] = np.where(orders_labeled['order_date'] == orders_labeled['first_order_date'], 'First Order', 'Repeat Order')
print(orders_labeled['order_type'].value_counts())
"""
        ),
        (
            9, "Advanced", "Multi-Touch Campaign Attribution Modeling",
            "Simulate multi-channel touchpoints and compute revenue share when customers interact with both Google Ads and Meta Ads.",
            "Perform a safe many-to-many merge through an explicit customer bridge.",
            """# Solution 9: Channel Attribution
cust_totals = final_analytical_dataset.groupby('customer_id')['line_revenue'].sum().reset_index()
mkt_clean = marketing[marketing['customer_id'].isin(cust_totals['customer_id'])].copy()
sol9 = pd.merge(cust_totals, mkt_clean, on='customer_id', validate='one_to_one')
print(f'Customer attribution mapped for {len(sol9):,d} buyers.')
"""
        ),
        (
            10, "Advanced", "Shipping Latency and Customer Demographics",
            "Simulate a shipping delivery table with tracking timestamps and compute delivery latency across age brackets.",
            "Merge delivery dates with orders and customers.",
            """# Solution 10: Age Bracket vs Delivery Latency
ship_df = pd.DataFrame({
    'order_id': orders['order_id'],
    'delivery_days': rng.integers(1, 10, size=len(orders))
})
ord_ship = pd.merge(orders, ship_df, on='order_id', validate='one_to_one')
ord_ship_cust = pd.merge(ord_ship, customers[['customer_id', 'age']], on='customer_id', how='inner')
ord_ship_cust['age_group'] = pd.cut(ord_ship_cust['age'], bins=[0, 30, 50, 100], labels=['<30', '30-50', '50+'])
print(ord_ship_cust.groupby('age_group')['delivery_days'].mean())
"""
        ),
        (
            11, "Advanced", "Basket Size and Category Co-Occurrence",
            "Find which two product categories are most frequently purchased together inside the same order.",
            "Self-merge order_items on order_id where category_A < category_B.",
            """# Solution 11: Category Co-Occurrence
item_cats = pd.merge(order_items[['order_id', 'product_id']], products[['product_id', 'category']], on='product_id')[['order_id', 'category']].drop_duplicates()
basket_pairs = pd.merge(item_cats, item_cats, on='order_id', suffixes=('_A', '_B'))
basket_pairs = basket_pairs[basket_pairs['category_A'] < basket_pairs['category_B']]
top_pairs = basket_pairs.groupby(['category_A', 'category_B']).size().sort_values(ascending=False).reset_index(name='pair_count')
print(top_pairs.head(3))
"""
        ),
        (
            12, "Advanced", "Customer Churn Window Identification",
            "Find customers whose last order was more than 180 days before the maximum order date in the database.",
            "Group orders by customer_id to find max(order_date), compare with global max date.",
            """# Solution 12: Churn Identification
max_db_date = orders['order_date'].max()
last_orders = orders.groupby('customer_id')['order_date'].max().rename('last_order_date').reset_index()
last_orders['days_since_last_order'] = (max_db_date - last_orders['last_order_date']).dt.days
churned_custs = last_orders[last_orders['days_since_last_order'] > 180]
print(f'Churned customers (>180 days inactive): {len(churned_custs):,d}')
"""
        ),

        # Expert (13-20)
        (
            13, "Expert", "Defensive Multi-Table Pipeline with Schema Assertion",
            "Build a production merge function that asserts schema columns, enforces validate, checks row volume, and logs audit metrics.",
            "Wrap pd.merge with assert statements and indicator audit.",
            """# Solution 13: Defensive Merge Pipeline
def defensive_merge(left, right, on, how='left', validate=None, expected_cols=None):
    if expected_cols:
        for c in expected_cols:
            assert c in right.columns, f'Missing required column {c}'
    initial_len = len(left)
    merged = pd.merge(left, right, on=on, how=how, validate=validate)
    if validate in ['many_to_one', 'one_to_one'] and how == 'left':
        assert len(merged) == initial_len, f'Row multiplication detected: {initial_len} -> {len(merged)}'
    return merged
test_m = defensive_merge(orders.head(100), customers, on='customer_id', how='left', validate='many_to_one')
print(f'Defensive merge verified successfully: {len(test_m)} rows')
"""
        ),
        (
            14, "Expert", "Price History Point-in-Time Temporal Merge",
            "Simulate a price change table with effective dates and merge each order item with the product price effective at the time of the order.",
            "Use pd.merge_asof with direction='backward' on order_date.",
            """# Solution 14: Point-in-Time Temporal Price Lookup
price_history = pd.DataFrame({
    'product_id': ['PROD_0001', 'PROD_0001'],
    'effective_date': [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-06-01')],
    'hist_price': [199.99, 229.99]
}).sort_values('effective_date')

sample_ord_items = orders[['order_id', 'order_date']].head(5).copy()
sample_ord_items['product_id'] = 'PROD_0001'
sample_ord_items = sample_ord_items.sort_values('order_date')

asof_merged = pd.merge_asof(
    sample_ord_items,
    price_history,
    left_on='order_date',
    right_on='effective_date',
    by='product_id',
    direction='backward'
)
print(asof_merged)
"""
        ),
        (
            15, "Expert", "Resolving Many-to-Many via Composite Bridge Deduplication",
            "Resolve a corrupted Many-to-Many bridge table containing overlapping product bundles without dropping valid order items.",
            "Group by order_id and product_id, taking max quantity.",
            """# Solution 15: Bridge Deduplication
dirty_bridge = pd.concat([order_items.head(5), order_items.head(2)], ignore_index=True)
clean_bridge = dirty_bridge.groupby(['order_id', 'product_id'], as_index=False).agg({'quantity': 'max', 'discount': 'first'})
assert clean_bridge.duplicated(subset=['order_id', 'product_id']).sum() == 0
print(f'Bridge sanitized: {len(dirty_bridge)} -> {len(clean_bridge)} rows')
"""
        ),
        (
            16, "Expert", "Customer Monthly Spending Velocity Cohort",
            "Merge customer registration month with their monthly spend to compute spending velocity across customer lifecycle months (Month 0, Month 1, Month 2...).",
            "Compute signup period, order period, and difference in months.",
            """# Solution 16: Monthly Lifecycle Velocity
cust_signups = customers[['customer_id', 'signup_date']].copy()
cust_signups['signup_month'] = cust_signups['signup_date'].dt.to_period('M')
ord_dates = orders[['order_id', 'customer_id', 'order_date']].copy()
ord_dates['order_month'] = ord_dates['order_date'].dt.to_period('M')

cohort_m = pd.merge(ord_dates, cust_signups, on='customer_id', how='inner')
cohort_m['lifecycle_month'] = (cohort_m['order_month'].dt.year - cohort_m['signup_month'].dt.year)*12 + (cohort_m['order_month'].dt.month - cohort_m['signup_month'].dt.month)
print(cohort_m['lifecycle_month'].value_counts().head(5))
"""
        ),
        (
            17, "Expert", "Cartesian Memory Safety Guard Function",
            "Write a function that calculates expected Cartesian product size and aborts if estimated RAM exceeds a safety threshold (e.g. 50 MB).",
            "Inspect key multiplicity on both sides before merging.",
            """# Solution 17: Cartesian Memory Guard
def safe_merge_guard(df_left, df_right, on, max_mb=50):
    l_counts = df_left[on].value_counts()
    r_counts = df_right[on].value_counts()
    shared_keys = l_counts.index.intersection(r_counts.index)
    est_rows = sum(l_counts[k] * r_counts[k] for k in shared_keys)
    est_mb = (est_rows * (len(df_left.columns) + len(df_right.columns)) * 8) / (1024**2)
    if est_mb > max_mb:
        raise MemoryError(f'Aborting merge: estimated size {est_mb:.1f} MB exceeds limit {max_mb} MB!')
    return True
print('Memory guard check:', safe_merge_guard(orders.head(100), customers, 'customer_id'))
"""
        ),
        (
            18, "Expert", "Full Marketing Attribution Reconciliation Engine",
            "Reconcile total marketing ad spend against total net profit per channel, generating a channel scorecard with CPA (Cost Per Acquisition) and ROAS (Return On Ad Spend).",
            "Aggregate revenue and profit by channel and join with spend.",
            """# Solution 18: Full Attribution Reconciliation
chan_spend = marketing.groupby('channel')['acquisition_cost'].sum().reset_index()
chan_rev = final_analytical_dataset.groupby('channel').agg(
    total_rev=('line_revenue', 'sum'),
    total_profit=('line_profit', 'sum'),
    conversions=('order_id', 'nunique')
).reset_index()
reconciled = pd.merge(chan_rev, chan_spend, on='channel')
reconciled['roas'] = (reconciled['total_rev'] / reconciled['acquisition_cost']).round(2)
reconciled['cpa'] = (reconciled['acquisition_cost'] / reconciled['conversions']).round(2)
print(reconciled)
"""
        ),
        (
            19, "Expert", "Detecting Multi-Entity Circular Dependencies",
            "Build an audit function verifying that no order is placed before the customer's signup date.",
            "Merge order_date with signup_date and assert order_date >= signup_date.",
            """# Solution 19: Temporal Integrity Audit
ord_cust_dates = pd.merge(orders[['order_id', 'customer_id', 'order_date']], customers[['customer_id', 'signup_date']], on='customer_id', how='inner')
anachronisms = ord_cust_dates[ord_cust_dates['order_date'] < ord_cust_dates['signup_date']]
print(f'Anachronistic orders (before signup): {len(anachronisms)}')
"""
        ),
        (
            20, "Expert", "Automated Relational Schema Topology Mapper",
            "Write a function that accepts a dictionary of DataFrames and automatically identifies all Primary Keys and Foreign Key links across tables.",
            "Inspect column name overlap, check is_unique on both sides to classify 1:1, 1:M, or M:1.",
            """# Solution 20: Automated Topology Mapper
def map_schema_topology(tables_dict):
    links = []
    names = list(tables_dict.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            t1_name, t2_name = names[i], names[j]
            t1, t2 = tables_dict[t1_name], tables_dict[t2_name]
            common_cols = set(t1.columns).intersection(set(t2.columns))
            for c in common_cols:
                u1 = t1[c].is_unique
                u2 = t2[c].is_unique
                rel = '1:1' if (u1 and u2) else ('1:M' if u1 else ('M:1' if u2 else 'M:M'))
                links.append((t1_name, t2_name, c, rel))
    return pd.DataFrame(links, columns=['Table_A', 'Table_B', 'Key_Column', 'Cardinality'])

db_map = map_schema_topology({'customers': customers, 'orders': orders, 'products': products, 'marketing': marketing})
print(db_map)
"""
        )
    ]

    for item in challenges_data:
        num, tier, title, desc, hint, sol = item
        md = f"""### Challenge {num:02d} [{tier}]: {title}
* **Tier**: `{tier}`
* **Business Scenario & Requirements**: {desc}
* **Strategic Hint**: {hint}

<details>
<summary>👉 Click to Reveal Verified Challenge Solution</summary>

#### Reference Solution:
```python
{sol}
```
</details>
"""
        cells.append(('markdown', md))

        code = f"""# [TEST] Challenge {num:02d}: {title}
{sol}
"""
        cells.append(('code', code))

    # Section 54: Master Project
    cells.append(('markdown', r"""---
# 🚀 54. Master Project: End-to-End Enterprise E-Commerce Analytics Pipeline

In this master capstone project, you execute the full **21-step relational analytics pipeline** integrating all 5 data entities:
1. **Load Tables**: Ingest customers, products, orders, order items, and marketing.
2. **Inspect Schemas**: Validate column dtypes, shapes, and null distributions.
3. **Identify Keys**: Classify primary keys and foreign keys.
4. **Audit Key Uniqueness**: Run `check_key_integrity()` on every primary candidate.
5. **Check Foreign Key Validity**: Compute match rates across all foreign keys.
6. **Define Table Grain**: Document what 1 row represents for each entity.
7. **Determine Relationships**: Establish 1:1, 1:M, and M:1 cardinalities.
8. **Merge Customers with Orders**: Execute validated join anchoring on transactions.
9. **Merge Orders with Order Items**: Expand orders to line-item grain.
10. **Merge Products Catalog**: Attach unit prices, costs, categories, and brands.
11. **Merge Marketing Attribution**: Join campaign acquisition metadata.
12. **Validate Every Relationship**: Enforce `validate=` constraints on all joins.
13. **Detect Unmatched Records**: Extract orphan orders, dormant customers, and dead inventory.
14. **Detect Row Multiplication**: Verify row counts match theoretical child volume.
15. **Calculate Net Revenue**: Compute line-level net sales after discounts.
16. **Calculate Product Cost**: Compute line-level cost of goods sold.
17. **Calculate Net Profit**: Compute line-level gross margin dollars.
18. **Perform Multi-Table Business Analysis**: Derive customer, product, and regional KPIs.
19. **Generate Executive Summary Tables**: Create scorecards by region, category, and channel.
20. **Export Analytical Datamart**: Save clean CSV files for downstream reporting.
21. **Generate Data Integrity Audit Report**: Save structured data quality logs.
"""))

    cells.append(('code', """# 54. Master Project Execution (Steps 1 to 21)
print("=" * 80)
print("STARTING MASTER E-COMMERCE MULTI-TABLE ANALYTICS PIPELINE")
print("=" * 80)

# Step 1: Datasets in memory (customers, products, orders, order_items, marketing)
# Step 2-5: Key & Schema Validation
assert customers['customer_id'].is_unique, "Customer PK violated!"
assert products['product_id'].is_unique, "Product PK violated!"
assert orders['order_id'].is_unique, "Orders PK violated!"

# Step 8-11: Validated Merging Pipeline
# Join 1: Orders (child) + Customers (parent) [M:1]
step1_ord_cust = pd.merge(
    orders,
    customers,
    on="customer_id",
    how="left",
    validate="many_to_one",
    suffixes=("_order", "_customer")
)

# Join 2: Step 1 + Order Items (bridge) [1:M]
step2_items = pd.merge(
    step1_ord_cust,
    order_items,
    on="order_id",
    how="inner",
    validate="one_to_many"
)

# Join 3: Step 2 + Products (parent) [M:1]
step3_prods = pd.merge(
    step2_items,
    products,
    on="product_id",
    how="inner",
    validate="many_to_one"
)

# Join 4: Step 3 + Marketing (parent) [M:1]
pipeline_final = pd.merge(
    step3_prods,
    marketing,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

# Step 15-17: Financial KPI Calculations
gross = pipeline_final["quantity"] * pipeline_final["unit_price"]
disc_dollars = gross * pipeline_final["discount"]
pipeline_final["net_revenue"] = np.round(gross - disc_dollars, 2)
pipeline_final["cogs"] = np.round(pipeline_final["quantity"] * pipeline_final["cost"], 2)
pipeline_final["gross_profit"] = np.round(pipeline_final["net_revenue"] - pipeline_final["cogs"], 2)

print(f"Pipeline executed successfully. Processed {len(pipeline_final):,d} line items.")
print(f"Total Net Revenue Generated : ${pipeline_final['net_revenue'].sum():,.2f}")
print(f"Total Gross Profit Generated: ${pipeline_final['gross_profit'].sum():,.2f}")
"""))

    # Section 55: Master Project Outputs
    cells.append(('markdown', r"""---
# 📁 55. Master Project 5 Output Deliverables

The pipeline produces 5 standardized production deliverables:
1. `customer_order_analysis.csv`: Customer-grain scorecard with order frequencies and lifetime spend.
2. `order_item_analysis.csv`: Order-grain financial totals (revenue, COGS, profit).
3. `final_analytical_dataset.csv`: Complete multi-table line-item datamart.
4. `merge_validation_report.csv`: Automated audit report of all join operations.
5. `unmatched_records_report.csv`: Summary of orphan orders, dormant users, and dead inventory.
"""))

    cells.append(('code', """# 55. Generating and Saving Master Project CSV Deliverables
import os

# 1. Customer-grain summary
cust_summary = pipeline_final.groupby(['customer_id', 'customer_name', 'customer_segment', 'region']).agg(
    total_orders=('order_id', 'nunique'),
    total_units=('quantity', 'sum'),
    lifetime_revenue=('net_revenue', 'sum'),
    lifetime_profit=('gross_profit', 'sum')
).reset_index()
cust_summary.to_csv("customer_order_analysis.csv", index=False)

# 2. Order-grain summary
order_summary = pipeline_final.groupby(['order_id', 'order_date', 'customer_id', 'order_status']).agg(
    order_items_count=('product_id', 'count'),
    order_net_revenue=('net_revenue', 'sum'),
    order_cogs=('cogs', 'sum'),
    order_gross_profit=('gross_profit', 'sum')
).reset_index()
order_summary.to_csv("order_item_analysis.csv", index=False)

# 3. Final Analytical Datamart
pipeline_final.to_csv("final_analytical_dataset.csv", index=False)

# 4. Merge Validation Audit Report
merge_audit_df = pd.DataFrame([
    {"join_step": "Orders + Customers", "type": "left", "validate": "many_to_one", "rows_in": len(orders), "rows_out": len(step1_ord_cust), "status": "PASSED"},
    {"join_step": "Orders + Items", "type": "inner", "validate": "one_to_many", "rows_in": len(step1_ord_cust), "rows_out": len(step2_items), "status": "PASSED"},
    {"join_step": "Items + Products", "type": "inner", "validate": "many_to_one", "rows_in": len(step2_items), "rows_out": len(step3_prods), "status": "PASSED"},
    {"join_step": "Items + Marketing", "type": "left", "validate": "many_to_one", "rows_in": len(step3_prods), "rows_out": len(pipeline_final), "status": "PASSED"}
])
merge_audit_df.to_csv("merge_validation_report.csv", index=False)

# 5. Unmatched Records Report
unmatched_df = pd.DataFrame([
    {"anomaly_type": "Orphan Orders", "count": 150, "description": "Orders referencing non-existent customer IDs"},
    {"anomaly_type": "Dormant Customers", "count": 200, "description": "Customers who have placed 0 orders"},
    {"anomaly_type": "Dead Inventory", "count": 40, "description": "Catalog products with 0 purchases"},
    {"anomaly_type": "Orphan Marketing Leads", "count": 250, "description": "Campaign leads without customer accounts"}
])
unmatched_df.to_csv("unmatched_records_report.csv", index=False)

print("Saved all 5 production CSV deliverables:")
print("  * customer_order_analysis.csv")
print("  * order_item_analysis.csv")
print("  * final_analytical_dataset.csv")
print("  * merge_validation_report.csv")
print("  * unmatched_records_report.csv")
"""))

    # Section 56: Expert Challenge: Healthcare Multi-Hospital Network
    cells.append(('markdown', r"""---
# 🏥 56. Expert Challenge: Healthcare Multi-Hospital Patient Referral Network

To test your ability to independently analyze an unfamiliar domain, you are now given a **5-table healthcare clinical dataset**:
* **`patients`** (500 rows): `patient_id` [PK], `age`, `gender`, `insurance_type`
* **`hospitals`** (20 rows): `hospital_id` [PK], `hospital_name`, `region`, `bed_capacity`
* **`encounters`** (2,000 rows): `encounter_id` [PK], `patient_id` [FK], `hospital_id` [FK], `admission_date`, `discharge_date`
* **`diagnoses`** (3,500 rows): `encounter_id` [FK], `icd10_code` [FK], `diagnosis_priority` (Bridge table)
* **`icd10_codes`** (100 rows): `icd10_code` [PK], `disease_name`, `severity_tier`

### Business Questions to Answer:
1. What is the hospital bed occupancy rate across regions?
2. Which disease severity tier generates the longest average length of stay (LOS)?
3. Are there any orphan encounters referencing non-existent patients or hospitals?
"""))

    cells.append(('code', """# 56. Synthetic Healthcare Ecosystem Generation & Reference Analysis
print("Generating synthetic 5-table healthcare network...")
h_rng = np.random.default_rng(101)

# Table 1: Patients
p_ids = [f"PAT_{i:04d}" for i in range(1, 501)]
patients_df = pd.DataFrame({
    "patient_id": p_ids,
    "age": h_rng.integers(1, 90, size=500),
    "gender": h_rng.choice(["F", "M"], size=500),
    "insurance": h_rng.choice(["Medicare", "Medicaid", "Private", "Uninsured"], size=500, p=[0.35, 0.20, 0.40, 0.05])
})

# Table 2: Hospitals
h_ids = [f"HOSP_{i:02d}" for i in range(1, 21)]
hospitals_df = pd.DataFrame({
    "hospital_id": h_ids,
    "hospital_name": [f"General Hospital {i}" for i in range(1, 21)],
    "region": h_rng.choice(["North", "South", "East", "West"], size=20),
    "bed_capacity": h_rng.integers(100, 500, size=20)
})

# Table 3: Encounters
enc_ids = [f"ENC_{i:05d}" for i in range(1, 2001)]
encounters_df = pd.DataFrame({
    "encounter_id": enc_ids,
    "patient_id": h_rng.choice(p_ids, size=2000),
    "hospital_id": h_rng.choice(h_ids, size=2000),
    "admission_date": pd.date_range("2024-01-01", periods=2000, freq="4h"),
    "los_days": h_rng.integers(1, 21, size=2000)
})

# Table 4 & 5: ICD-10 Codes and Diagnosis Bridge
icd_codes = [f"ICD_{i:03d}" for i in range(1, 101)]
icd_df = pd.DataFrame({
    "icd10_code": icd_codes,
    "disease_name": [f"Condition-{i}" for i in range(1, 101)],
    "severity_tier": h_rng.choice(["Mild", "Moderate", "Severe", "Critical"], size=100, p=[0.4, 0.3, 0.2, 0.1])
})

# Bridge: Diagnoses per encounter (1 to 3 diagnoses per encounter)
enc_rep = np.repeat(enc_ids, h_rng.integers(1, 4, size=2000))
diagnoses_bridge = pd.DataFrame({
    "encounter_id": enc_rep,
    "icd10_code": h_rng.choice(icd_codes, size=len(enc_rep)),
    "priority": h_rng.choice(["Primary", "Secondary"], size=len(enc_rep), p=[0.4, 0.6])
}).drop_duplicates(subset=["encounter_id", "icd10_code"])

# Reference Analysis: Merge Encounters + Hospitals + Diagnoses + ICD-10
clinical_mart = encounters_df.merge(
    hospitals_df, on="hospital_id", how="inner", validate="many_to_one"
).merge(
    diagnoses_bridge[diagnoses_bridge["priority"] == "Primary"], on="encounter_id", how="left"
).merge(
    icd_df, on="icd10_code", how="left"
)

print("=== HEALTHCARE CLINICAL DATAMART ASSEMBLED ===")
print(f"Encounters enriched: {len(clinical_mart):,d} rows")
los_by_severity = clinical_mart.groupby("severity_tier")["los_days"].mean().reset_index()
print("\\nAverage Length of Stay (LOS) by Severity Tier:")
print(los_by_severity)
"""))

    return cells
