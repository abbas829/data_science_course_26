"""
part01_foundations_indexing_alignment.py - Week 6 Day 41
Sections 1-9: Learning Objectives, Teaching Philosophy, Advanced Mental Model,
Index Fundamentals, .loc vs .iloc, Setting an Index, Resetting an Index,
Sorting Indexes, Index Alignment Mechanics & Traps.
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(('markdown', """# 🧭 Week 6 — Day 41: Advanced Pandas: Indexing, MultiIndex, Reshaping, Melt, Pivot, Stack, Unstack, Explode & Method Chaining
### Phase 4: Data Analysis with Python | 26-Week Data Science & AI Roadmap

---

## 🎯 1. Day 41 Learning Objectives

Welcome to **Day 41**! Over Days 34–40, you developed mastery over array computing in NumPy, foundational DataFrame mechanics, data cleaning, GroupBy aggregations, and relational merging. Today, you enter the upper tier of professional Pandas data engineering and analytical transformation.

Today's central progression moves you from viewing a DataFrame as a static table to mastering dynamic multi-dimensional reshaping and robust method-chained pipelines:

```text
========================================================================================
                              DAY 41 ARCHITECTURAL PROGRESSION
========================================================================================
  1. INDEX FUNDAMENTALS     ──► Immutable coordinate system, label vs position, alignment
             │
             ▼
  2. MULTIINDEX (HIERARCHY) ──► N-dimensional representation in 2D tabular memory
             │
             ▼
  3. WIDE VS LONG RESHAPING ──► The two fundamental states of analytical tabular data
             │
             ▼
  4. MELT & PIVOT ENGINE    ──► Normalizing wide to long (melt) & long to wide (pivot)
             │
             ▼
  5. STACK & UNSTACK DUAL   ──► Axis migration between index hierarchy and column hierarchy
             │
             ▼
  6. EXPLODE & NESTED JSON  ──► Unpacking 1:N scalar-embedded arrays and semi-structured payloads
             │
             ▼
  7. METHOD CHAINING & PIPE ──► Composable, functional, reproducible transformation pipelines
             │
             ▼
  8. GRAIN INTEGRITY & PROD ──► Preserving business truth across enterprise transformations
========================================================================================
```

### Specific Capabilities You Will Acquire:
* Master label-based (`.loc`) and positional (`.iloc`) selection mechanics, slicing nuances, and boolean projections.
* Engineer single and multi-level hierarchical indexes (`set_index`, `reset_index`, `sort_index`).
* Navigate and slice MultiIndex structures using tuple indexing, `.xs()` cross-sections, and `pd.IndexSlice`.
* Build, inspect, and safely flatten MultiIndex columns resulting from complex aggregations.
* Translate data seamlessly between **Wide format** (human-readable reporting) and **Long format** (machine learning, tidy analysis, Seaborn/Plotly visualizations).
* Master `pd.melt()` and `df.pivot()` / `pd.pivot_table()`, diagnosing duplicate key collisions with precision.
* Command `df.stack()` and `df.unstack()` to migrate dimensions fluidly between rows and columns.
* Unnest list-like and comma-separated embedded fields using `df.explode()` and parse semi-structured records with `pd.json_normalize()`.
* Build scalable, functional transformation pipelines using `assign()`, `query()`, `eval()`, and `pipe()`.
* Prevent row multiplication and silent data grain corruption across multi-step enterprise workflows.
* Optimize Pandas memory footprints by up to 80% through categorical casting and numeric downcasting.

---

## 🧠 2. Teaching Philosophy & Learning Framework

Every core concept in this notebook adheres to a battle-tested technical progression:

```text
Concept Definition
       ↓
Why It Matters in Production
       ↓
Visual Mental Model
       ↓
Micro-Example
       ↓
Production Syntax & Real-World Dataset
       ↓
Hands-On Practice & Verification
       ↓
Debugging Pitfalls & Edge Cases
       ↓
Senior Data Scientist / ML Engineer Takeaway
```

No syntax is presented in isolation. Every operation is anchored in a concrete data science scenario: retail performance tracking, customer journey analytics, transactional financial logs, and machine learning feature stores."""))

    # Section 3: Advanced Mental Model
    cells.append(('markdown', """---

## ⚙️ 3. Advanced Pandas Mental Model: The Data Shaping System

> **Key Takeaway**: Pandas is not merely a tabular CSV viewer or simple SQL emulator. It is a high-performance, in-memory data-shaping and analytical transformation engine.

In enterprise data architectures, raw data rarely enters your notebook in the exact shape required for statistical modeling or visualization:

```text
 Raw Ingestion (Files / S3 / SQL DB / Kafka Events)
                       │
                       ▼
 1. Selection & Filtering   ──► Slice relevant cohorts, time windows, and attributes
                       │
                       ▼
 2. Clean & Normalize       ──► Deduplicate, impute, parse dates, cast categorical types
                       │
                       ▼
 3. Reshape (Melt / Pivot)  ──► Convert between wide reporting matrices and long tidy records
                       │
                       ▼
 4. Hierarchical Structuring──► MultiIndex grouping, cross-sectional slices, unstacking
                       │
                       ▼
 5. Pipeline Chaining       ──► Functional, reproducible feature engineering with .pipe()
                       │
                       ▼
 6. Grain Validation        ──► Verify primary key uniqueness, row counts, and no double-counting
                       │
                       ▼
 Model Training (Scikit-Learn/XGBoost) OR Executive Dashboard (Tableau/PowerBI/Plotly)
```

Day 41 equips you with the tools for **Stages 3 through 6**: reshaping the dimensional structure of your datasets while maintaining total data integrity."""))

    # Section 4: Index Fundamentals
    cells.append(('markdown', """---

## 🏷️ 4. Index Fundamentals — Advanced Review

Many beginners mistake the Pandas `Index` for a simple row number or an aesthetic row counter. In truth:

> **The Pandas Index is an immutable, hashable, label-based coordinate system that provides identity, alignment, and $O(1)$ constant-time lookup to rows.**

### The Anatomy of an Index
1. **Label Identification**: Enables querying rows by meaningful business keys (e.g., `customer_id`, `order_date`, `sku_code`).
2. **Axis Alignment**: Ensures that operations between Series and DataFrames align on keys rather than raw positional order.
3. **Data Integrity**: Enforces uniqueness constraints (when specified) and forms the backbone of joins and aggregations.

Let's inspect how an index functions under the hood."""))

    cells.append(('code', """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Generate a sample enterprise customer transaction sample
seed_data = {
    'customer_id': ['CUST_101', 'CUST_102', 'CUST_103', 'CUST_104', 'CUST_105'],
    'region': ['North', 'South', 'North', 'West', 'East'],
    'tenure_months': [24, 12, 48, 6, 36],
    'mrr_usd': [1250.0, 850.5, 3400.0, 420.0, 2100.75],
    'churn_risk': ['Low', 'High', 'Low', 'High', 'Medium']
}

df_cust = pd.DataFrame(seed_data)
print("--- Standard RangeIndex DataFrame ---")
display(df_cust)

print(f"Index Object : {type(df_cust.index)}")
print(f"Index Values : {df_cust.index.values}")
print(f"Index Name   : {df_cust.index.name}")
print(f"Shape        : {df_cust.shape}")
print(f"Columns      : {list(df_cust.columns)}")
"""))

    # Section 5: .loc vs .iloc
    cells.append(('markdown', """---

## 🎯 5. `.loc` vs `.iloc`: Advanced Mechanics and Slicing Nuances

The two fundamental indexers in Pandas are `.loc` and `.iloc`. Understanding their exact execution semantics is essential for avoiding insidious off-by-one errors and broken ETL jobs:

| Dimension | `.loc` (Label-Based) | `.iloc` (Integer / Positional) |
| :--- | :--- | :--- |
| **Addressing Mechanism** | References explicit row and column **labels** | References integer offset positions ($0, 1, \dots, N-1$) |
| **Endpoint Slicing** | **Inclusive** of both start and stop (`'A':'C'` includes `'C'`) | **Exclusive** of stop (`0:3` includes 0, 1, 2 only) |
| **Boolean Indexing** | Fully supported (`df.loc[df['mrr'] > 1000]`) | Requires boolean array or `.values` |
| **Production Risk** | Resilient to column reordering and row filtering | **High risk**: hardcoding integer column offsets breaks if schema changes |

Let's test both indexers on labeled data."""))

    cells.append(('code', """# Set customer_id as index to observe explicit label indexing
df_indexed = df_cust.set_index('customer_id')
print("--- DataFrame with Labeled Index (customer_id) ---")
display(df_indexed)

# 1. Label selection via .loc (single row, row list, row slice)
print("1. Single row label with .loc:")
display(df_indexed.loc['CUST_103'])

print("2. Slice of row labels (NOTE: Endpoint 'CUST_104' is INCLUDED!):")
display(df_indexed.loc['CUST_102':'CUST_104', ['region', 'mrr_usd']])

# 3. Position selection via .iloc (0-indexed offsets)
print("3. Position slice with .iloc (Rows 1 to 3 exclusive, Cols 0 to 2 exclusive):")
display(df_indexed.iloc[1:4, 0:2])

# 4. Advanced .loc with Boolean filtering AND column projection (Production Best Practice)
high_value_north = df_indexed.loc[
    (df_indexed['mrr_usd'] > 1000) & (df_indexed['region'] == 'North'),
    ['region', 'mrr_usd', 'churn_risk']
]
print("4. Production .loc query (Boolean condition + explicit column projection):")
display(high_value_north)
"""))

    # Section 6: Setting an Index
    cells.append(('markdown', """---

## 📌 6. Setting an Index: Parameters, Best Practices & Hierarchies

Setting an index transforms a regular column into the row-coordinate axis using `df.set_index()`:

```python
df.set_index(keys, drop=True, append=False, verify_integrity=False)
```

### Critical Parameters:
* `keys`: Column name, list of column names, or external Series.
* `drop=True` (default): Removes the key column from the DataFrame body. Set `drop=False` if you want to keep the column in the tabular matrix.
* `verify_integrity=True`: Raises `ValueError` if the designated index contains duplicates. Always set this to `True` when creating primary key indexes in production pipelines!
* `append=True`: Appends the new column as an inner level rather than overwriting existing index levels.

### The Gateway to MultiIndex:
When you pass a list of two or more columns to `df.set_index()`, Pandas constructs a **Hierarchical Index (MultiIndex)**!"""))

    cells.append(('code', """# Setting single index with verify_integrity
df_single_idx = df_cust.set_index('customer_id', verify_integrity=True)
print("Single Index set successfully with verify_integrity=True.")

# Setting MultiIndex: Region + Customer ID
df_multi_idx = df_cust.set_index(['region', 'customer_id']).sort_index()
print("--- Gateway to MultiIndex: Multi-Column Index ---")
display(df_multi_idx)

print(f"Index levels: {df_multi_idx.index.names}")
print(f"Index type  : {type(df_multi_idx.index)}")
"""))

    # Section 7: Resetting an Index
    cells.append(('markdown', """---

## 🔄 7. Resetting an Index: Restoring Levels and Aggregation Bridges

`df.reset_index()` reverses the indexing operation, converting the index labels back into ordinary DataFrame columns:

```python
df.reset_index(level=None, drop=False, inplace=False, col_level=0, col_fill='')
```

### Why Data Scientists Frequently Reset Indexes:
1. **Post-Aggregation Normalization**: As seen in Day 39, `df.groupby(['region', 'tier']).mean()` yields a hierarchical index. Resetting the index flattens the result back into standard tabular format for CSV/Parquet export.
2. **Visualization Compatibility**: Libraries like Seaborn, Plotly, and Altair require dimension columns to be regular DataFrame columns, not index levels.
3. **Machine Learning Feature Matrices**: Scikit-Learn estimators require pure 2D numerical arrays ($X$) where row identifiers are stripped or retained as feature columns.

### `drop=True` vs `drop=False`:
* `drop=False` (default): Moves index levels back into the DataFrame as new columns.
* `drop=True`: Completely discards the index, replacing it with a clean `RangeIndex(0, 1, 2, ...)`. Use this after filtering or sorting when old row indices are meaningless."""))

    cells.append(('code', """# Simulating a grouped aggregation with hierarchical index
agg_summary = df_cust.groupby(['region', 'churn_risk'])[['mrr_usd']].sum()
print("--- Grouped Summary (Hierarchical Index) ---")
display(agg_summary)

# Resetting index to restore flat columnar structure
flat_summary = agg_summary.reset_index()
print("--- Flat Summary after reset_index() ---")
display(flat_summary)

# Using drop=True after sorting
sorted_df = df_cust.sort_values(by='mrr_usd', ascending=False)
sorted_clean_idx = sorted_df.reset_index(drop=True)
print("--- Sorted DataFrame with reset_index(drop=True) ---")
display(sorted_clean_idx)
"""))

    # Section 8: Sorting Indexes
    cells.append(('markdown', """---

## 🗂️ 8. Sorting Indexes: Why Lexicographical Order is Critical

Sorting your index via `df.sort_index()` is not merely cosmetic. It is a **computational prerequisite** for advanced indexing and slicing:

```python
df.sort_index(axis=0, level=None, ascending=True, inplace=False)
```

### The Lexsort Depth Rule:
When slicing a MultiIndex using ranges (e.g., `'A':'M'`), Pandas requires the index to be **lexicographically sorted**. If an index is unsorted:
1. Pandas will emit a `PerformanceWarning: indexing past lexsort depth may impact performance`.
2. In extreme cases or partial slices, Pandas will raise a `KeyError` or fail to slice accurately because it cannot use $O(\log N)$ binary search.

Let's demonstrate sorting across single and multi-level indexes."""))

    cells.append(('code', """# Create unsorted MultiIndex DataFrame
sales_records = pd.DataFrame({
    'quarter': ['Q3', 'Q1', 'Q2', 'Q1', 'Q3', 'Q2'],
    'store_id': ['S10', 'S20', 'S10', 'S10', 'S20', 'S20'],
    'revenue_k': [150, 210, 180, 195, 160, 220]
}).set_index(['quarter', 'store_id'])

print("--- Unsorted MultiIndex DataFrame ---")
display(sales_records)
print(f"Is index monotonically increasing? {sales_records.index.is_monotonic_increasing}")

# Sort the index across all levels
sorted_sales = sales_records.sort_index()
print("--- Fully Sorted MultiIndex DataFrame ---")
display(sorted_sales)
print(f"Is sorted index monotonic? {sorted_sales.index.is_monotonic_increasing}")

# Sorting specifically by level 'store_id'
store_sorted = sales_records.sort_index(level='store_id')
print("--- Sorted by Level 'store_id' ---")
display(store_sorted)
"""))

    # Section 9: Index Alignment
    cells.append(('markdown', """---

## ⚡ 9. Index Alignment: The Superpower and the Silent Trap

> **Core Principle**: In Pandas, mathematical and relational operations align **strictly by index label**, NOT by physical array position!

When you add, subtract, or combine two Series or DataFrames:
1. Pandas performs an outer join of their index labels.
2. For labels present in both objects, the values are computed.
3. For labels present in one object but missing in the other, Pandas silently fills the result with `NaN`!

While this prevents accidental row-order misalignment, it can introduce devastating silent errors if you calculate across Series with differing indices."""))

    cells.append(('code', """# Series 1: Q1 Product Sales
q1_sales = pd.Series(
    [100, 250, 300, 450],
    index=['Laptop', 'Keyboard', 'Monitor', 'Mouse'],
    name='Q1'
)

# Series 2: Q2 Product Sales (Different order, 'Webcam' added, 'Laptop' missing)
q2_sales = pd.Series(
    [400, 310, 120, 200],
    index=['Monitor', 'Keyboard', 'Webcam', 'Mouse'],
    name='Q2'
)

print("--- Q1 Sales Series ---")
print(q1_sales)
print("\\n--- Q2 Sales Series ---")
print(q2_sales)

# Direct Addition: Automatic Label Alignment
total_h1 = q1_sales + q2_sales
print("\\n--- Direct Addition (q1_sales + q2_sales) ---")
print(total_h1)

print("\\n🚨 Notice: 'Laptop' and 'Webcam' became NaN because they only existed in one Series!")
print("This is a silent trap: total sales for Laptops are NOT missing; Q2 simply had zero sales.")

# Professional Remedy: Use .add() with fill_value=0
robust_total = q1_sales.add(q2_sales, fill_value=0.0)
print("\\n--- Robust Addition using .add(fill_value=0.0) ---")
print(robust_total)
"""))

    return cells
