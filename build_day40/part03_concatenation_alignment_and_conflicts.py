"""
part03_concatenation_alignment_and_conflicts.py - Week 6 Day 40
Sections 23-30: Concatenation Foundations, Row-Wise Stacking (axis=0),
ignore_index, Column-Wise Alignment (axis=1), Different Columns Alignment,
Hierarchical Keys MultiIndex, verify_integrity, and Column Conflicts with Suffixes.
"""

def get_cells():
    cells = []

    # Section 23: Concatenation Foundations
    cells.append(('markdown', r"""---
## 🧱 23. Concatenation Foundations: `pd.concat()` vs. `pd.merge()`

A frequent beginner confusion is conflating `pd.merge()` and `pd.concat()`. While both combine DataFrames, their underlying mathematical mechanics are fundamentally different.

```text
========================================================================================
                          MERGE VS. CONCATENATION MECHANICS
========================================================================================
  pd.merge() ──► RELATIONAL KEY MATCHING
                 Matches records based on shared KEY VALUES (e.g., customer_id == 'CUST_01').
                 Row positions and DataFrame indices are secondary.
                 
  pd.concat() ──► PHYSICAL STACKING & INDEX ALIGNMENT
                  Glues DataFrames together along a physical dimension:
                  * axis=0 (Vertical): Stacks rows on top of each other.
                  * axis=1 (Horizontal): Pastes columns side-by-side ALIGNED BY INDEX.
========================================================================================
```

```text
       VERTICAL CONCAT (axis=0)                   HORIZONTAL CONCAT (axis=1)
        +-------------------+                      +---------+   +---------+
        |   Batch 1 Rows    |                      | Table A | + | Table B |
        +-------------------+                      +---------+   +---------+
                  ▼                                             ▼
        +-------------------+                      +-----------------------+
        |   Batch 2 Rows    |                      | Table A   │   Table B |
        +-------------------+                      +-----------------------+
```
"""))

    # Section 24: Concat Row-Wise
    cells.append(('markdown', r"""---
## 🥞 24. Concat Row-Wise (`axis=0`): Stacking Time-Series Batches

In data engineering, transactional data frequently arrives in periodic partitions (e.g., daily CSVs, monthly exports, regional shards).

To combine them into a single continuous dataset, we perform **row-wise vertical concatenation** (`axis=0`).
"""))

    cells.append(('code', """# 24. Row-wise concatenation of monthly transaction shards
# Partition our orders table into Q1, Q2, and Q3 2024 batches
q1_orders = orders[(orders["order_date"] >= "2024-01-01") & (orders["order_date"] <= "2024-03-31")].head(1000).copy()
q2_orders = orders[(orders["order_date"] >= "2024-04-01") & (orders["order_date"] <= "2024-06-30")].head(1000).copy()
q3_orders = orders[(orders["order_date"] >= "2024-07-01") & (orders["order_date"] <= "2024-09-30")].head(1000).copy()

print(f"Q1 Batch Rows: {len(q1_orders)}")
print(f"Q2 Batch Rows: {len(q2_orders)}")
print(f"Q3 Batch Rows: {len(q3_orders)}")

# Stack them vertically using pd.concat(axis=0)
stacked_orders = pd.concat([q1_orders, q2_orders, q3_orders], axis=0)

print(f"Stacked Result Rows: {len(stacked_orders):,d}")
assert len(stacked_orders) == len(q1_orders) + len(q2_orders) + len(q3_orders)
print("Verified: Row-wise concatenation accurately preserved total row volume.")
"""))

    # Section 25: ignore_index
    cells.append(('markdown', r"""---
## 🔄 25. The Critical Role of `ignore_index=True`

When DataFrames are concatenated along `axis=0`, Pandas **preserves the original index labels** of each DataFrame by default.

### The Pitfall: Index Collisions
If `df1` has index `[0, 1, 2]` and `df2` has index `[0, 1, 2]`, the concatenated DataFrame will have index `[0, 1, 2, 0, 1, 2]`.
Calling `.loc[0]` will return **two rows instead of one**, breaking index-based lookups and joins!

### The Solution:
Always pass `ignore_index=True` when stacking row partitions unless the original index carries unique business meaning.
"""))

    cells.append(('code', """# 25. Demonstrating index collision vs ignore_index=True
batch_a = pd.DataFrame({"val": [10, 20]}, index=[0, 1])
batch_b = pd.DataFrame({"val": [30, 40]}, index=[0, 1])

# Bad: Preserving original index creates duplicate index labels
bad_concat = pd.concat([batch_a, batch_b], axis=0)
print("=== BAD CONCAT (Duplicate Index Labels) ===")
print("Index array:", bad_concat.index.tolist())
print("Calling .loc[0] returns MULTIPLE rows:")
print(bad_concat.loc[0])

# Good: Resetting index monotonically
clean_concat = pd.concat([batch_a, batch_b], axis=0, ignore_index=True)
print("\\n=== CLEAN CONCAT (ignore_index=True) ===")
print("Index array:", clean_concat.index.tolist())
print("Calling .loc[0] returns exactly one row:")
print(clean_concat.loc[0])
"""))

    # Section 26: Concat Column-Wise
    cells.append(('markdown', r"""---
## 📐 26. Concat Column-Wise (`axis=1`) & Strict Index Alignment

Passing `axis=1` pastes columns side-by-side.

> ⚠️ **CRITICAL WARNING**:
> In `pd.concat(..., axis=1)`, rows are matched **STRICTLY BY DATAFRAME INDEX**, NOT BY PHYSICAL ROW ORDER!
>
> If `df1` has index `['A', 'B', 'C']` and `df2` has index `['B', 'C', 'D']`, row `'A'` will **not** pair with row `'B'`. Pandas aligns on `'B'` and fills the rest with `NaN`!
"""))

    cells.append(('code', """# 26. Demonstrating Index Alignment in Column-Wise Concat
df_metrics_1 = pd.DataFrame({
    "metric_a": [100, 200, 300]
}, index=["store_1", "store_2", "store_3"])

df_metrics_2 = pd.DataFrame({
    "metric_b": [45.5, 60.2, 85.0]
}, index=["store_2", "store_3", "store_4"])  # Offset index!

col_concat = pd.concat([df_metrics_1, df_metrics_2], axis=1)
print("=== COLUMN-WISE CONCAT (ALIGNED STRICTLY BY INDEX) ===")
print("Notice store_1 and store_4 receive NaNs where indices did not match:")
col_concat
"""))

    # Section 27: Concat with Different Columns
    cells.append(('markdown', r"""---
## 🗂️ 27. Concatenating DataFrames with Different Schemas

In evolving data systems, schema drift occurs: newer partitions might introduce new tracking columns or deprecate old ones.

* `join='outer'` (default): Performs union of columns, filling missing columns in older batches with `NaN`.
* `join='inner'`: Performs intersection of columns, retaining **only** columns present in all DataFrames.
"""))

    cells.append(('code', """# 27. Handling Schema Drift during Row Stacking
legacy_batch = pd.DataFrame({
    "order_id": ["ORD_001", "ORD_002"],
    "amount": [120.0, 85.0],
    "region": ["East", "West"]
})

modern_batch = pd.DataFrame({
    "order_id": ["ORD_003", "ORD_004"],
    "amount": [210.0, 95.0],
    "promo_code": ["PROMO20", "FREESHIP"],  # New column!
    "device_type": ["Mobile", "Desktop"]   # New column!
})

# Outer join: schema union
schema_union = pd.concat([legacy_batch, modern_batch], axis=0, join="outer", ignore_index=True)
print("=== SCHEMA DRIFT: OUTER CONCAT (UNION OF COLUMNS) ===")
print(schema_union)

# Inner join: schema intersection (only shared columns preserved)
schema_intersect = pd.concat([legacy_batch, modern_batch], axis=0, join="inner", ignore_index=True)
print("\\n=== SCHEMA DRIFT: INNER CONCAT (INTERSECTION OF COLUMNS) ===")
print(schema_intersect)
"""))

    # Section 28: Concat with Keys (Hierarchical MultiIndex)
    cells.append(('markdown', r"""---
## 🏷️ 28. Creating Hierarchical Partitions with `keys`

When stacking data, you often need to remember **which partition or source file each row originated from** without manually creating a new column beforehand.

Passing `keys=[...]` constructs an elegant hierarchical **MultiIndex**:
"""))

    cells.append(('code', """# 28. Hierarchical MultiIndex using keys parameter
year_2023 = pd.DataFrame({"revenue": [45000, 52000], "units": [310, 380]}, index=["Q1", "Q2"])
year_2024 = pd.DataFrame({"revenue": [58000, 64000], "units": [400, 450]}, index=["Q1", "Q2"])

hierarchical_df = pd.concat([year_2023, year_2024], keys=["2023", "2024"])
print("=== HIERARCHICAL CONCATENATION ===")
print(hierarchical_df)

print("\\nEasily slice out an entire partition using .loc:")
print(hierarchical_df.loc["2024"])
"""))

    # Section 29: verify_integrity
    cells.append(('markdown', r"""---
## 🛡️ 29. Guarding Against Duplicate Indices with `verify_integrity=True`

If you are combining data partitions where the index represents a unique business key (e.g. `order_id` or `sensor_uuid`), duplicate indices represent data corruption.

Setting `verify_integrity=True` tells Pandas to inspect the resulting index and immediately raise a `ValueError` if any duplicate index labels are detected!
"""))

    cells.append(('code', """# 29. Catching index collisions with verify_integrity
slice_1 = pd.DataFrame({"status": ["Active"]}, index=["ID_101"])
slice_2 = pd.DataFrame({"status": ["Pending"]}, index=["ID_102"])
slice_collision = pd.DataFrame({"status": ["Failed"]}, index=["ID_101"])  # Duplicate!

# 1. Clean concatenation succeeds
valid_stack = pd.concat([slice_1, slice_2], verify_integrity=True)
print("✅ Clean concatenation passed verify_integrity check.")

# 2. Corrupt concatenation raises ValueError
try:
    bad_stack = pd.concat([slice_1, slice_collision], verify_integrity=True)
except ValueError as e:
    print(f"❌ CAUGHT CORRUPTION: {e}")
"""))

    # Section 30: Column Conflicts & Suffixes
    cells.append(('markdown', r"""---
## ⚠️ 30. Column Conflicts & Suffix Control: Preventing Ambiguity

When merging two tables that contain columns with identical names that are **not** part of the merge key, Pandas cannot store duplicate column names without disambiguating them.

### Default Behavior:
Pandas silently appends `_x` to the left table's column and `_y` to the right table's column.

### Why Default Suffixes (`_x`, `_y`) are an Anti-Pattern:
* What does `city_x` mean? Was it customer city or shipping city?
* Downstream queries become fragile and difficult to decipher.

### Professional Standard:
**Always provide explicit, descriptive suffixes via `suffixes=('_cust', '_ord')`**:
"""))

    cells.append(('code', """# 30. Demonstrating Suffix Control
# Both customers and orders have city attributes (customer city vs shipping city)
# Let's inspect column names in both tables
print(f"Customer columns : {customers.columns.tolist()[:5]}")
print(f"Orders columns   : {orders.columns.tolist()[:6]}")

# If we merge on customer_id, what happens if both tables contain a column named 'city'?
# Let's create an explicit collision scenario
cust_sample = customers[["customer_id", "city", "region"]].head(5)
ord_sample = orders[["order_id", "customer_id", "shipping_city"]].rename(columns={"shipping_city": "city"}).head(5)

# Bad: Default suffixes
bad_merged = pd.merge(cust_sample, ord_sample, on="customer_id", how="inner")
print("\\nDefault suffixes (_x, _y) cause ambiguity:")
print(bad_merged.columns.tolist())

# Professional: Explicit suffixes
clean_merged = pd.merge(
    cust_sample,
    ord_sample,
    on="customer_id",
    how="inner",
    suffixes=("_customer", "_order_shipment")
)
print("\\nExplicit, production-grade suffixes:")
print(clean_merged.columns.tolist())
clean_merged
"""))

    return cells
