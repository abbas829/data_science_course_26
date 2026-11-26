"""
part05_pipeline_grain_and_multitable_analytics.py - Week 6 Day 40
Sections 43-50: Multi-Table Merge Pipeline, Financial Line Metrics,
Unified Analytical Dataset, Data Grain Deep Dive, Repeated vs Duplicate Data,
Multi-Table Business Aggregations, Merge + GroupBy Workflow, and SQL Connection.
"""

def get_cells():
    cells = []

    # Section 43: Merge with Order Items and Products
    cells.append(('markdown', r"""---
## 🛒 43. Multi-Table Pipeline: Connecting Orders, Items, and Products

In e-commerce, financial metrics (revenue, cost, profit) are calculated at the **line-item grain**.
Neither the `orders` table nor the `products` table alone has enough information:
* `order_items` has `quantity` and `discount`.
* `products` has `unit_price` and `cost`.

To calculate the true financial performance of each transaction, we must merge `orders` ──► `order_items` ──► `products`.

### Financial Formulas at the Line-Item Grain:
$$\text{Gross Revenue} = \text{quantity} \times \text{unit\_price}$$
$$\text{Discount Amount} = \text{Gross Revenue} \times \text{discount}$$
$$\text{Line Revenue (Net)} = \text{Gross Revenue} - \text{Discount Amount}$$
$$\text{Line Cost} = \text{quantity} \times \text{cost}$$
$$\text{Line Profit} = \text{Line Revenue} - \text{Line Cost}$$
$$\text{Profit Margin} = \frac{\text{Line Profit}}{\text{Line Revenue}}$$
"""))

    cells.append(('code', """# 43. Merging Orders + Order Items + Products
# Step 1: Merge orders with order_items (1:M relationship)
orders_items = pd.merge(
    orders,
    order_items,
    on="order_id",
    how="inner",
    validate="one_to_many"
)

# Step 2: Merge with products to bring in prices and costs (M:1 relationship)
items_detailed = pd.merge(
    orders_items,
    products[["product_id", "product_name", "category", "subcategory", "unit_price", "cost", "brand"]],
    on="product_id",
    how="inner",
    validate="many_to_one"
)

# Step 3: Compute line-item financial metrics
gross_rev = items_detailed["quantity"] * items_detailed["unit_price"]
disc_amt = gross_rev * items_detailed["discount"]
items_detailed["line_revenue"] = np.round(gross_rev - disc_amt, 2)
items_detailed["line_cost"] = np.round(items_detailed["quantity"] * items_detailed["cost"], 2)
items_detailed["line_profit"] = np.round(items_detailed["line_revenue"] - items_detailed["line_cost"], 2)

print("=== LINE-ITEM FINANCIAL DATASET ===")
print(f"Total Line Items Processed: {len(items_detailed):,d}")
items_detailed[["order_id", "product_name", "category", "quantity", "unit_price", "discount", "line_revenue", "line_cost", "line_profit"]].head(5)
"""))

    # Section 44: Multi-Table Analytical Dataset
    cells.append(('markdown', r"""---
## 🏗️ 44. Constructing the Unified Multi-Table Analytical Dataset

Now we assemble the complete 5-table enterprise analytical datamart. We join:
1. `items_detailed` (Orders + Items + Products)
2. `customers` (Customer demographics, segment, region)
3. `marketing` (Attribution campaign, channel, acquisition cost)

We use explicit suffixes to prevent column collision between customer home city and order shipping destination:
"""))

    cells.append(('code', """# 44. Complete 5-table relational merge
# Step 4: Merge with customers (explicitly clarifying shipping destination vs customer home city)
pipeline_with_cust = pd.merge(
    items_detailed.rename(columns={"shipping_city": "city_shipping"}),
    customers.rename(columns={"city": "city_customer"}),
    on="customer_id",
    how="left",
    validate="many_to_one"
)

# Step 5: Merge with marketing attribution
final_analytical_dataset = pd.merge(
    pipeline_with_cust,
    marketing,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

# Fill unmapped marketing channels with 'Direct / Organic'
final_analytical_dataset["channel"] = final_analytical_dataset["channel"].fillna("Direct / None")
final_analytical_dataset["campaign"] = final_analytical_dataset["campaign"].fillna("None")

print("=== FINAL MULTI-TABLE ANALYTICAL DATASET CREATED ===")
print(f"Shape : {final_analytical_dataset.shape[0]:,d} rows x {final_analytical_dataset.shape[1]} columns")
print(f"Columns in Datamart:\\n{list(final_analytical_dataset.columns)}")
final_analytical_dataset[["order_id", "customer_name", "city_customer", "region", "product_name", "category", "line_revenue", "line_profit", "channel"]].head(4)
"""))

    # Section 45: Prevent Duplicate Information & Define Final Grain
    cells.append(('markdown', r"""---
## 🎯 45. The Golden Question: "What Does One Row Represent?"

In data architecture, the level of detail of a table is called its **Grain**.

Before performing any calculation or aggregation, you must state aloud:
> **"In this DataFrame, what real-world entity does exactly one row represent?"**

In `final_analytical_dataset`:
* Does 1 row represent a customer? **No.**
* Does 1 row represent an order? **No.**
* **1 row represents a single product line item inside an order.**

### Danger: Misunderstanding Grain Leads to Fatal Aggregation Errors:
If an order had 4 items, the order ID, order date, customer name, and marketing channel appear **4 times**.
* If you run `final_analytical_dataset['customer_id'].count()`, you get the count of line items, **not** the count of customers!
* To count unique customers, you must use `.nunique()`!
"""))

    # Section 46: Understanding Data Grain
    cells.append(('markdown', r"""---
## 🌾 46. Data Grain: The Classic "Double-Counting" Disaster

Let's witness the classic analytical disaster that occurs when an analyst mixes data grains.

Suppose an order has a flat shipping charge of **\$15.00** recorded at the order level.
If that order has 4 line items, and you merge order details with line items:
* The \$15.00 shipping fee is repeated across all 4 rows.
* If a junior analyst writes: `merged['shipping_fee'].sum()`, the shipping fee is summed 4 times (\$60.00 instead of \$15.00)!

```text
========================================================================================
                          DATA GRAIN MISMATCH VISUALIZATION
========================================================================================
  Order Grain (Correct):
    ORD_101  -->  Total Shipping Fee = $15.00
    
  Merged Line-Item Grain:
    ORD_101, Item 1  -->  Shipping Fee = $15.00
    ORD_101, Item 2  -->  Shipping Fee = $15.00
    ORD_101, Item 3  -->  Shipping Fee = $15.00
    ORD_101, Item 4  -->  Shipping Fee = $15.00
    -------------------------------------------
    Sum at Line-Item Grain = $60.00  (4x ERROR!)
========================================================================================
```
"""))

    cells.append(('code', """# 46. Demonstrating Grain-Mixing Error
order_sample = pd.DataFrame({
    "order_id": ["ORD_101", "ORD_102"],
    "order_shipping_fee": [15.00, 20.00]
})

item_sample = pd.DataFrame({
    "order_id": ["ORD_101", "ORD_101", "ORD_101", "ORD_102"],
    "item_id": ["ITM_1", "ITM_2", "ITM_3", "ITM_4"],
    "item_price": [25.0, 50.0, 10.0, 80.0]
})

merged_grain = pd.merge(order_sample, item_sample, on="order_id")

print("=== GRAIN MISMATCH DEMO ===")
print(merged_grain)
print(f"\\nActual Total Shipping Fees (Order Grain)     : ${order_sample['order_shipping_fee'].sum():.2f}")
print(f"FLAWED Sum on Merged Table (Item Grain)     : ${merged_grain['order_shipping_fee'].sum():.2f}")
print("Professional Takeaway: Aggregate attributes at their native grain!")
"""))

    # Section 47: Duplication After Merge
    cells.append(('markdown', r"""---
## ♊ 47. Repeated Attribute vs. Corrupt Duplicate Record

It is critical to distinguish between:
1. **Repeated Attribute (Normal & Intended)**:
   In a One-to-Many merge, parent attributes (e.g. `customer_name`, `region`) naturally repeat across child rows. This is mathematically necessary to provide context to the line items.
2. **Duplicate Record (Corrupt & Defective)**:
   When the exact same physical record (identical composite primary key) appears multiple times in the dataset.

### Verification Test:
Check that the primary key of the child table remains unique:
```python
final_analytical_dataset.duplicated(subset=['order_id', 'product_id']).sum()
```
"""))

    cells.append(('code', """# 47. Verifying Absence of Corrupted Duplicate Rows
dup_line_items = final_analytical_dataset.duplicated(subset=["order_id", "product_id"]).sum()
print("=== DUPLICATE KEY AUDIT ===")
print(f"Duplicate (order_id, product_id) instances: {dup_line_items}")
assert dup_line_items == 0, "No duplicate line items allowed in clean datamart!"
print("✅ Verified: All repeated customer attributes represent valid 1:M parent context.")
"""))

    # Section 48: Multi-Table Business Aggregations
    cells.append(('markdown', r"""---
## 📈 48. Multi-Table Business Aggregations

Now that our multi-table dataset is validated and its grain is respected, we execute executive-level business analytics combining attributes across customers, orders, products, and marketing.
"""))

    cells.append(('code', """# 48. Executive Analytics on Multi-Table Datamart
# Analysis 1: Financial Performance by Product Category
cat_summary = final_analytical_dataset.groupby("category").agg(
    total_orders=("order_id", "nunique"),
    total_units_sold=("quantity", "sum"),
    total_net_revenue=("line_revenue", "sum"),
    total_profit=("line_profit", "sum")
).reset_index()

cat_summary["profit_margin_pct"] = np.round((cat_summary["total_profit"] / cat_summary["total_net_revenue"]) * 100, 2)
cat_summary = cat_summary.sort_values(by="total_net_revenue", ascending=False)

print("=== FINANCIAL PERFORMANCE BY PRODUCT CATEGORY ===")
cat_summary
"""))

    cells.append(('code', """# 48b. Regional and Segment Performance
region_segment = final_analytical_dataset.groupby(["region", "customer_segment"]).agg(
    unique_customers=("customer_id", "nunique"),
    total_revenue=("line_revenue", "sum"),
    total_profit=("line_profit", "sum")
).reset_index()

region_segment["profit_margin_pct"] = np.round((region_segment["total_profit"] / region_segment["total_revenue"]) * 100, 2)
print("=== PERFORMANCE BY REGION & CUSTOMER SEGMENT ===")
region_segment.head(8)
"""))

    cells.append(('code', """# 48c. Marketing Attribution ROI by Channel
mkt_roi = final_analytical_dataset.groupby("channel").agg(
    total_revenue_generated=("line_revenue", "sum"),
    total_profit_generated=("line_profit", "sum"),
    unique_customers_acquired=("customer_id", "nunique")
).reset_index().sort_values(by="total_revenue_generated", ascending=False)

print("=== MARKETING CHANNEL PERFORMANCE ===")
mkt_roi
"""))

    # Section 49: Merge + GroupBy Workflow
    cells.append(('markdown', r"""---
## 🔄 49. The Master Merge + GroupBy Analytical Workflow

This workflow represents the professional bridge connecting Day 39 (GroupBy) with Day 40 (Relational Merging):

```text
========================================================================================
                      ENTERPRISE MULTI-TABLE ANALYTICAL LIFECYCLE
========================================================================================
   [Multiple Tables]
          │
          ▼
   1. AUDIT KEYS          ──► check_key_integrity() on all candidate keys
          │
          ▼
   2. RELATIONAL MERGE    ──► pd.merge(..., validate='...', suffixes=(...))
          │
          ▼
   3. INTEGRITY CHECK     ──► Verify len(merged), audit indicator=True for dropped rows
          │
          ▼
   4. DEFINE GRAIN        ──► Explicitly state what 1 row represents (e.g. order item)
          │
          ▼
   5. AGGREGATE (GROUPBY) ──► Compute ratio-of-totals KPIs at the desired business grain
          │
          ▼
   6. BUSINESS INSIGHT    ──► Deliver executive decisions, ROI, and performance scorecards
========================================================================================
```
"""))

    # Section 50: SQL Connection
    cells.append(('markdown', r"""---
## 🏛️ 50. The Pandas to SQL Rosetta Stone

Modern data scientists must be bilingual in Pandas and SQL. Here is the definitive cross-language mapping:

| Relational Concept | Pandas Implementation | SQL Equivalent |
| :--- | :--- | :--- |
| **Inner Join** | `pd.merge(A, B, on='key', how='inner')` | `SELECT * FROM A INNER JOIN B ON A.key = B.key` |
| **Left Outer Join** | `pd.merge(A, B, on='key', how='left')` | `SELECT * FROM A LEFT JOIN B ON A.key = B.key` |
| **Right Outer Join** | `pd.merge(A, B, on='key', how='right')` | `SELECT * FROM A RIGHT JOIN B ON A.key = B.key` |
| **Full Outer Join** | `pd.merge(A, B, on='key', how='outer')` | `SELECT * FROM A FULL OUTER JOIN B ON A.key = B.key` |
| **Cross Join (Cartesian)** | `pd.merge(A, B, how='cross')` | `SELECT * FROM A CROSS JOIN B` |
| **Semi-Join (Exists)** | `A[A['key'].isin(B['key'])]` | `SELECT * FROM A WHERE EXISTS (SELECT 1 FROM B WHERE B.key = A.key)` |
| **Anti-Join (Not Exists)** | `A[~A['key'].isin(B['key'])]` | `SELECT * FROM A WHERE NOT EXISTS (SELECT 1 FROM B WHERE B.key = A.key)` |
| **Union All** | `pd.concat([A, B], axis=0, ignore_index=True)` | `SELECT * FROM A UNION ALL SELECT * FROM B` |
| **Join Condition on Different Columns** | `pd.merge(A, B, left_on='k1', right_on='k2')` | `SELECT * FROM A JOIN B ON A.k1 = B.k2` |
| **Composite Join** | `pd.merge(A, B, on=['k1', 'k2'])` | `SELECT * FROM A JOIN B ON A.k1 = B.k1 AND A.k2 = B.k2` |
| **Row Count Multiplicity Guard** | `validate='one_to_many'` | *Enforced by Primary Key / Foreign Key constraints in SQL DDL* |
"""))

    return cells
