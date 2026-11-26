"""
part02_merge_core_joins_and_mechanics.py - Week 6 Day 40
Sections 12-22: First Merge, Inner Join, Left Join, Right Join, Outer Join,
Join Visualizations, Merging with Different Column Names, Composite Keys,
Index Merging, DataFrame.join(), and Merge vs Join Comparison Table.
"""

def get_cells():
    cells = []

    # Section 12: First Merge
    cells.append(('markdown', """---
## 🤝 12. Your First Relational Merge in Pandas

In Pandas, relational joins are performed primarily using the top-level function `pd.merge()` or the DataFrame method `df.merge()`.

### The Anatomy of `pd.merge()`
```python
merged_df = pd.merge(
    left=orders,          # Left DataFrame
    right=customers,      # Right DataFrame
    on="customer_id",     # Shared key column existing in both tables
    how="inner"           # Type of join: 'inner', 'left', 'right', 'outer', 'cross'
)
```

```text
+---------------------------------------------------------------------------------------+
|                                    MERGE ANATOMY                                      |
+---------------------------------------------------------------------------------------+
|  LEFT TABLE (orders)           RIGHT TABLE (customers)         RESULT TABLE           |
|  order_id  customer_id         customer_id  customer_name      order_id  customer_name|
|  ORD_01    CUST_10 ─────────►  CUST_10      Alice Smith  ────► ORD_01    Alice Smith  |
|  ORD_02    CUST_20 ─────────►  CUST_20      Bob Jones    ────► ORD_02    Bob Jones    |
+---------------------------------------------------------------------------------------+
```

Let's execute our first merge connecting `orders` to `customers` using `customer_id`.
"""))

    cells.append(('code', """# 12. Executing your first relational merge
orders_with_customers = pd.merge(
    orders,
    customers,
    on="customer_id",
    how="inner"
)

print("First Merge Complete:")
print(f"  * Orders shape    : {orders.shape}")
print(f"  * Customers shape : {customers.shape}")
print(f"  * Merged shape    : {orders_with_customers.shape}")
print("\\nSample Merged Records:")
orders_with_customers[["order_id", "customer_id", "order_date", "customer_name", "city", "customer_segment"]].head(5)
"""))

    # Section 13: Inner Join
    cells.append(('markdown', """---
## 🎯 13. Inner Join: Intersection of Keys ($A \\cap B$)

An **Inner Join** is the default join behavior in `pd.merge()`.

### Mental Model:
> **Keep only records where the key exists in BOTH tables.**
> If an order references a customer that does not exist in `customers`, that order is dropped.
> If a customer exists in `customers` but has placed zero orders, that customer is dropped.

```text
Table A (Orders)          Table B (Customers)
   [ ORD_01: CUST_1 ]       [ CUST_1: Alice ]   <-- MATCH! Kept in result
   [ ORD_02: CUST_9 ]                           <-- NO MATCH (Orphan order dropped)
                            [ CUST_2: Bob   ]   <-- NO MATCH (Inactive customer dropped)
```

Let's inspect a small 3-row pedagogical example before analyzing the enterprise impact:
"""))

    cells.append(('code', """# 13. Small pedagogical demonstration of Inner Join
toy_orders = pd.DataFrame({
    "order_id": ["ORD_01", "ORD_02", "ORD_03"],
    "customer_id": ["CUST_A", "CUST_B", "CUST_X"],  # CUST_X is orphan
    "amount": [150.0, 220.0, 95.0]
})

toy_customers = pd.DataFrame({
    "customer_id": ["CUST_A", "CUST_B", "CUST_C"],  # CUST_C has no orders
    "customer_name": ["Alice", "Bob", "Charlie"]
})

toy_inner = pd.merge(toy_orders, toy_customers, on="customer_id", how="inner")
print("=== TOY INNER JOIN (A ∩ B) ===")
print("Notice ORD_03 (CUST_X) and Charlie (CUST_C) are completely excluded:")
toy_inner
"""))

    cells.append(('code', """# 13b. Enterprise Inner Join Analysis
# Recall: We intentionally injected 150 orphan orders (CUST_99001 to CUST_99150)
inner_result = pd.merge(orders, customers, on="customer_id", how="inner")

print("=== ENTERPRISE INNER JOIN IMPACT ===")
print(f"Total Orders in DB        : {len(orders):,d}")
print(f"Orders in Inner Join      : {len(inner_result):,d}")
print(f"Orphan Orders Dropped     : {len(orders) - len(inner_result):,d}")
assert len(orders) - len(inner_result) == 150, "Expected exactly 150 orphan orders dropped!"
print("Verified: Exactly 150 orphan orders excluded by Inner Join.")
"""))

    # Section 14: Left Join
    cells.append(('markdown', """---
## ⬅️ 14. Left Join: Preserving Left Integrity ($A + \\text{matching } B$)

A **Left Join** (`how="left"`) preserves **every single row** from the left table regardless of whether a matching record exists in the right table.

### Mental Model:
> **Never drop a row from the primary table of interest.**
> If a match exists in the right table, attach its columns.
> If no match exists, fill the right table's columns with `NaN` (null).

```text
Table A (Orders - Left)      Table B (Customers - Right)     Result (how="left")
   [ ORD_01: CUST_1 ]       [ CUST_1: Alice ]   ──►   [ ORD_01: CUST_1, Alice ]
   [ ORD_02: CUST_9 ]                           ──►   [ ORD_02: CUST_9, NaN   ] (Preserved!)
```

### Why Left Join is the Workhorse of Analytical Reporting:
If finance asks: *"What was our total revenue last month across all orders?"*, an Inner Join could silently drop orphan orders and underreport revenue! A Left Join guarantees all transactions are retained.
"""))

    cells.append(('code', """# 14. Left Join retaining all orders
orders_left = pd.merge(orders, customers, on="customer_id", how="left")

print("=== ENTERPRISE LEFT JOIN ===")
print(f"Left Table (Orders) Count  : {len(orders):,d}")
print(f"Result Table Count         : {len(orders_left):,d}")
print(f"Unmatched Right Rows (NaN) : {orders_left['customer_name'].isna().sum():,d}")

# Display sample of orphan orders where right table attributes are NaN
print("\\nSample of Orphan Orders Retained with NaN Customer Attributes:")
orders_left[orders_left["customer_name"].isna()][["order_id", "customer_id", "order_status", "customer_name", "city"]].head(5)
"""))

    # Section 15: Right Join
    cells.append(('markdown', """---
## ➡️ 15. Right Join ($B + \\text{matching } A$) & The Professional Swap Rule

A **Right Join** (`how="right"`) preserves **every single row from the right table**, attaching left-table attributes where matches exist, and inserting `NaN` where no match occurs.

### Example: Customers Right-Joined to Orders
If `orders` is on the left and `customers` is on the right, a Right Join keeps **all customers**, including dormant customers who never placed an order.
"""))

    cells.append(('code', """# 15. Right Join keeping all customers
orders_right = pd.merge(orders, customers, on="customer_id", how="right")

print("=== RIGHT JOIN (orders -> customers) ===")
print(f"Result Rows                : {len(orders_right):,d}")
print(f"Customers with 0 Orders    : {orders_right['order_id'].isna().sum():,d}")
print(f"Sample Inactive Customers (Order ID is NaN):")
orders_right[orders_right["order_id"].isna()][["customer_id", "customer_name", "city", "order_id"]].head(4)
"""))

    cells.append(('markdown', """### 💡 The Professional Swap Rule for Right Joins
> **Industry Best Practice**:
> Senior data engineers and analysts **rarely write right joins in production**.
>
> Why? Human beings in Western languages read left-to-right. A right join forces the reader to look at the second table first to identify the anchor entity.
>
> **Always rewrite a Right Join as a Left Join by swapping the table order:**
> ```python
> # AVOID (Harder to read mentally):
> pd.merge(orders, customers, on="customer_id", how="right")
>
> # PREFERRED (Clean, natural left-to-right reading):
> pd.merge(customers, orders, on="customer_id", how="left")
> ```
Both produce the exact same records, but the left join clearly establishes `customers` as the anchor entity.
"""))

    # Section 16: Outer Join
    cells.append(('markdown', """---
## 🌐 16. Outer Join: Complete Union ($A \\cup B$) & `indicator=True`

A **Full Outer Join** (`how="outer"`) retains **all rows from both tables**.
* Rows that match have complete columns from both sides.
* Rows existing only in the left table receive `NaN` for right-table columns.
* Rows existing only in the right table receive `NaN` for left-table columns.

### The Power of `indicator=True`
When you specify `indicator=True`, Pandas automatically appends a special categorical column named `_merge`:
* `'both'`: Key existed in both tables.
* `'left_only'`: Key existed only in the left table.
* `'right_only'`: Key existed only in the right table.
"""))

    cells.append(('code', """# 16. Full Outer Join with indicator=True
outer_merged = pd.merge(
    orders,
    customers,
    on="customer_id",
    how="outer",
    indicator=True
)

print("=== FULL OUTER JOIN WITH INDICATOR ===")
print(f"Total Outer Rows: {len(outer_merged):,d}")
print("\\n_merge Distribution:")
print(outer_merged["_merge"].value_counts())
"""))

    # Section 17: Visualizing Join Types
    cells.append(('markdown', r"""---
## 📊 17. Visual Comparison Matrix of Join Types

Here is the master visual reference comparing all four join types on the exact same dataset:

```text
========================================================================================
                               JOIN TYPES CHEAT SHEET
========================================================================================
   INNER JOIN (how='inner')          LEFT JOIN (how='left')
   Only keys in BOTH A and B         ALL keys in A; matched in B; else NaN
        ┌───────┐                        ┌───────┐
        │   A   │                        │███A███│
        │   ┌───┼───┐                    │███┌───┼───┐
        │   │███│   │                    │███│███│   │
        └───┼───┘   │                    └───┼───┘   │
            │   B   │                        │   B   │
            └───────┘                        └───────┘
   
   RIGHT JOIN (how='right')          FULL OUTER JOIN (how='outer')
   ALL keys in B; matched in A; else NaN  ALL keys from BOTH A and B
            ┌───────┐                    ┌───────┐
            │   A   │                    │███A███│
        ┌───┼───┐   │                    │███┌───┼───┐
        │   │███│███│                    │███│███│███│
        │   └───┼───┘                    └───┼───┘███│
        │   B   │                            │███B███│
        └───────┘                            └───────┘
========================================================================================
```

| Join Type | Pandas Syntax | Mathematical Set | Kept from Left | Kept from Right | Unmatched Left Columns | Unmatched Right Columns |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Inner** | `how='inner'` | $A \cap B$ | Only matching | Only matching | Dropped | Dropped |
| **Left** | `how='left'` | $A + (A \cap B)$ | **All** | Only matching | Retained | Filled with `NaN` |
| **Right** | `how='right'` | $B + (A \cap B)$ | Only matching | **All** | Filled with `NaN` | Retained |
| **Outer** | `how='outer'` | $A \cup B$ | **All** | **All** | Filled with `NaN` | Filled with `NaN` |
| **Cross** | `how='cross'` | $A \times B$ | **All** Cartesian | **All** Cartesian | None (Every row paired) | None (Every row paired) |
"""))

    # Section 18: Merge with Different Column Names
    cells.append(('markdown', """---
## 🏷️ 18. Merging with Different Column Names (`left_on` & `right_on`)

In legacy databases or API integrations, identical entities often have different column names.
For instance:
* `orders` calls the customer key `customer_id`.
* A legacy CRM export calls the customer key `client_code` or `id`.

When column names do not match, using `on="customer_id"` raises a `KeyError`.
Instead, use `left_on` and `right_on`:
```python
merged = pd.merge(
    orders,
    crm_df,
    left_on="customer_id",
    right_on="client_code"
)
```

### Critical Detail: Redundant Key Columns
When `left_on` and `right_on` are different names, **Pandas retains BOTH columns** in the merged output. You should immediately drop the redundant right key to keep your schema clean.
"""))

    cells.append(('code', """# 18. Merging with different key names
# Create legacy client table with different key name
legacy_crm = customers[["customer_id", "customer_name", "customer_segment"]].rename(
    columns={"customer_id": "client_code"}
)

merged_diff_keys = pd.merge(
    orders[["order_id", "customer_id", "order_date"]],
    legacy_crm,
    left_on="customer_id",
    right_on="client_code",
    how="inner"
)

print("Columns in result immediately after merge with left_on & right_on:")
print(list(merged_diff_keys.columns))

# Best Practice: Drop the redundant right-hand key column
merged_clean = merged_diff_keys.drop(columns=["client_code"])
print("\\nColumns after dropping redundant 'client_code':")
print(list(merged_clean.columns))
merged_clean.head(3)
"""))

    # Section 19: Merge on Multiple Keys (Composite Keys)
    cells.append(('markdown', """---
## 🧩 19. Merging on Multiple Keys (Composite Keys)

A **Composite Key** is a primary or foreign key composed of **two or more columns** that together uniquely define a record.

### When are Composite Keys Required?
1. **Multi-Store Inventories**: Product SKU alone is not unique; SKU + `store_id` is unique.
2. **Time-Series Snapshots**: Customer ID alone is not unique; `customer_id` + `month_year` is unique.
3. **Bridge Tables**: In `order_items`, `order_id` + `product_id` uniquely identifies the line item.

### Syntax:
Pass a list of column names to `on=`:
```python
pd.merge(sales_daily, targets_daily, on=["store_id", "date"], how="left")
```
"""))

    cells.append(('code', """# 19. Composite Key Merge Example
# Create daily regional revenue and regional targets
daily_sales = pd.DataFrame({
    "date": ["2024-06-01", "2024-06-01", "2024-06-02", "2024-06-02"],
    "region": ["East", "West", "East", "West"],
    "revenue": [14200.0, 18500.0, 15100.0, 19200.0]
})

daily_targets = pd.DataFrame({
    "date": ["2024-06-01", "2024-06-01", "2024-06-02", "2024-06-02"],
    "region": ["East", "West", "East", "West"],
    "target": [13000.0, 19000.0, 14000.0, 18000.0]
})

composite_merged = pd.merge(
    daily_sales,
    daily_targets,
    on=["date", "region"],
    how="inner"
)
composite_merged["target_variance"] = composite_merged["revenue"] - composite_merged["target"]
print("=== COMPOSITE KEY MERGE ON [date, region] ===")
composite_merged
"""))

    # Section 20: Merge Using Indexes
    cells.append(('markdown', """---
## 📇 20. Merging Using Indexes (`left_index` & `right_index`)

Often, reference lookup tables have their entity identifier set as the **DataFrame Index** rather than a regular column.

### Parameters:
* `left_index=True`: Use the index of the left DataFrame as its merge key.
* `right_index=True`: Use the index of the right DataFrame as its merge key.
* `left_on="customer_id", right_index=True`: Match a regular column from the left to the index of the right.
"""))

    cells.append(('code', """# 20. Merging column to index
# Set product_id as the Index of products
products_indexed = products.set_index("product_id")

# Merge order_items column 'product_id' directly to products_indexed index
items_with_prod_index = pd.merge(
    order_items.head(10),
    products_indexed[["product_name", "category", "unit_price"]],
    left_on="product_id",
    right_index=True,
    how="left"
)

print("=== MERGING COLUMN TO RIGHT INDEX ===")
items_with_prod_index.head(5)
"""))

    # Section 21: DataFrame.join()
    cells.append(('markdown', """---
## ⚡ 21. Index-Based Joining with `DataFrame.join()`

Pandas provides a dedicated method called `DataFrame.join()` designed specifically for **index-based** joins.

### Key Characteristics of `.join()`:
1. **Default Join Type**: Defaults to `how='left'` (unlike `pd.merge()` which defaults to `how='inner'`).
2. **Index Oriented**: By default, it joins the left DataFrame's index to the right DataFrame's index.
3. **Column to Index**: Can join a left column to the right index using `on="column_name"`.
4. **Multiple Tables**: Can join a list of DataFrames simultaneously if they all share identical indices!
"""))

    cells.append(('code', """# 21. DataFrame.join() demonstration
# Left table with order_id index
sample_orders = orders.set_index("order_id").head(5)

# Two separate attribute tables indexed by order_id
shipping_info = pd.DataFrame({
    "carrier": ["FedEx", "UPS", "USPS", "DHL", "FedEx"],
    "tracking_code": ["TRK_001", "TRK_002", "TRK_003", "TRK_004", "TRK_005"]
}, index=sample_orders.index)

audit_info = pd.DataFrame({
    "risk_score": [0.02, 0.15, 0.01, 0.45, 0.03]
}, index=sample_orders.index)

# Join multiple index-aligned DataFrames in a single call
joined_df = sample_orders[["customer_id", "order_status"]].join([shipping_info, audit_info])
print("=== MULTI-TABLE DATAFRAME.JOIN() ===")
joined_df
"""))

    # Section 22: Merge vs Join Comparison Table
    cells.append(('markdown', """---
## 🥊 22. Definitive Comparison: `pd.merge()` vs. `DataFrame.join()`

| Feature | `pd.merge()` / `df.merge()` | `df.join()` |
| :--- | :--- | :--- |
| **Primary Design Intent** | Full-featured relational database joins | Convenient index-based joins |
| **Default Join Mode** | `how='inner'` | `how='left'` |
| **Default Keys** | Columns with identical names | DataFrame Index |
| **Column-to-Column Join**| Yes, highly intuitive (`on="key"`) | Requires setting right index first |
| **Index-to-Index Join** | Supported (`left_index=True, right_index=True`) | Native and default behavior |
| **Multi-Table Join** | Two tables only per call | Can join multiple DataFrames at once (on index) |
| **Key Validation** | Built-in `validate=` parameter | No built-in `validate=` parameter |
| **Merge Indicator** | Built-in `indicator=True` | Not available |
| **When to Use** | **95% of data science pipelines** | Quick lookups when tables already indexed by key |
"""))

    return cells
