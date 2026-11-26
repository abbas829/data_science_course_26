"""
part02_multiindex_deep_dive.py - Week 6 Day 41
Sections 10-15: MultiIndex Fundamentals, Explicit MultiIndex Creation,
MultiIndex Selection & IndexSlice, Cross-Sections with xs(), MultiIndex Columns,
and Flattening MultiIndex Columns.
"""

def get_cells():
    cells = []

    # Section 10: MultiIndex Fundamentals
    cells.append(('markdown', """---

## 🏛️ 10. MultiIndex Fundamentals: N-Dimensional Data in 2D Memory

A standard DataFrame is a 2-dimensional grid (rows $\times$ columns). But real-world business data frequently involves higher-dimensional hierarchies:
* **Region** $\rightarrow$ **State** $\rightarrow$ **Store** $\rightarrow$ **Department**
* **Year** $\rightarrow$ **Quarter** $\rightarrow$ **Month** $\rightarrow$ **Day**

> **What is a MultiIndex?**
> A MultiIndex (hierarchical index) allows **multiple levels of labels** along an axis. It allows you to model $N$-dimensional data cubes directly within standard 2D Pandas DataFrames without needing third-party libraries.

### Anatomy of a MultiIndex:
1. `names`: The semantic labels assigned to each level (e.g., `['region', 'category']`).
2. `levels`: Frozen lists of unique categories present at each hierarchy depth.
3. `codes`: Low-memory integer arrays indicating which unique label corresponds to each row. This compact representation makes MultiIndex operations lightning fast."""))

    cells.append(('code', """# Build a multi-level enterprise operational dataset
dept_data = pd.DataFrame({
    'region': ['North', 'North', 'North', 'South', 'South', 'South'],
    'category': ['Electronics', 'Furniture', 'Apparel', 'Electronics', 'Furniture', 'Apparel'],
    'sales_usd': [120000, 85000, 45000, 95000, 110000, 52000],
    'headcount': [14, 8, 5, 11, 10, 6],
    'margin_pct': [0.28, 0.35, 0.42, 0.26, 0.38, 0.40]
})

# Construct hierarchical index: Level 0 = region, Level 1 = category
df_hierarchy = dept_data.set_index(['region', 'category']).sort_index()

print("--- Hierarchical MultiIndex DataFrame ---")
display(df_hierarchy)

print("\\n--- MultiIndex Internal Architecture ---")
print(f"Index Names  : {df_hierarchy.index.names}")
print(f"Index Levels : {df_hierarchy.index.levels}")
print(f"Index Codes  : {df_hierarchy.index.codes}")
"""))

    # Section 11: Create MultiIndex Explicitly
    cells.append(('markdown', """---

## 🏗️ 11. Creating MultiIndex Objects Explicitly

While `df.set_index([col1, col2])` is the most common way to form a MultiIndex from existing data, advanced workflows often require constructing MultiIndexes programmatically from external data structures.

Pandas provides four explicit factory methods:

```text
1. pd.MultiIndex.from_arrays()  ──► From lists/arrays of equal length
2. pd.MultiIndex.from_tuples()  ──► From a list of (level0, level1, ...) tuples
3. pd.MultiIndex.from_product() ──► Cartesian product of all category levels (complete grid)
4. pd.MultiIndex.from_frame()   ──► Direct conversion from another DataFrame
```

Let's examine how and when to use each constructor."""))

    cells.append(('code', """# 1. from_arrays: Useful when reading parallel columnar vectors
arrays = [
    ['FY2025', 'FY2025', 'FY2026', 'FY2026'],
    ['Q1', 'Q2', 'Q1', 'Q2']
]
idx_arrays = pd.MultiIndex.from_arrays(arrays, names=['fiscal_year', 'quarter'])
print("1. MultiIndex.from_arrays:")
print(idx_arrays)

# 2. from_tuples: Useful when parsing logged coordinate tuples or API responses
tuples = [
    ('EMEA', 'London'),
    ('EMEA', 'Frankfurt'),
    ('APAC', 'Tokyo'),
    ('APAC', 'Singapore')
]
idx_tuples = pd.MultiIndex.from_tuples(tuples, names=['market', 'hub'])
print("\\n2. MultiIndex.from_tuples:")
print(idx_tuples)

# 3. from_product: Critical for generating complete balanced grids (e.g. experimental designs)
regions = ['North', 'South']
channels = ['Online', 'Retail']
tiers = ['Premium', 'Standard']
idx_product = pd.MultiIndex.from_product([regions, channels, tiers], names=['region', 'channel', 'tier'])
print("\\n3. MultiIndex.from_product (Balanced Cartesian Grid):")
print(f"Total combinations: {len(idx_product)}")

# Create a DataFrame using the Cartesian product index
grid_df = pd.DataFrame(
    np.random.default_rng(42).integers(100, 1000, size=(len(idx_product), 2)),
    index=idx_product,
    columns=['target_units', 'actual_units']
)
display(grid_df)
"""))

    # Section 12: MultiIndex Selection
    cells.append(('markdown', """---

## 🔍 12. MultiIndex Selection: Tuples and `pd.IndexSlice`

Selecting rows from a hierarchical DataFrame requires mastering tuple indexing and `pd.IndexSlice`.

### 1. Outer Level Selection
Passing a single key selects all rows belonging to that outer level:
```python
df.loc['North']  # Returns all rows where Level 0 == 'North'
```

### 2. Multi-Level Tuple Selection
To pinpoint an exact row, pass a tuple matching the hierarchy:
```python
df.loc[('North', 'Electronics')]
```

### 3. Slicing with `pd.IndexSlice`
When you need to slice across non-consecutive levels, or select all items in Level 0 while filtering Level 1 (e.g., all regions for `'Electronics'`), standard Python slice syntax fails inside brackets.
**`pd.IndexSlice` provides clean slicing across any level of the index:**

```python
idx = pd.IndexSlice
# Select all regions, but only 'Electronics' category:
df.loc[idx[:, 'Electronics'], :]
```"""))

    cells.append(('code', """# Demonstrate MultiIndex Selection Mechanics
idx = pd.IndexSlice

print("--- 1. Select Outer Level ('North') ---")
display(df_hierarchy.loc['North'])

print("--- 2. Select Exact Multi-Level Tuple ('North', 'Electronics') ---")
display(df_hierarchy.loc[[('North', 'Electronics')]])

print("--- 3. Advanced Slicing with pd.IndexSlice: All regions for 'Furniture' ---")
# Syntax: df.loc[idx[level_0_slice, level_1_slice], column_slice]
furniture_across_regions = df_hierarchy.loc[idx[:, 'Furniture'], ['sales_usd', 'margin_pct']]
display(furniture_across_regions)

print("--- 4. Range Slicing with pd.IndexSlice: 'North' to 'South' ---")
range_slice = df_hierarchy.loc[idx['North':'South', ['Apparel', 'Electronics']], :]
display(range_slice)
"""))

    # Section 13: Cross-Sections with xs()
    cells.append(('markdown', """---

## ✂️ 13. Cross-Sections with `xs()`: The Cleanest MultiIndex Slicer

While `pd.IndexSlice` is powerful, extracting a specific slice from an inner level can feel verbose. The `.xs()` (cross-section) method provides an elegant, expressive alternative:

```python
df.xs(key, level=None, drop_level=True, axis=0)
```

### Key Advantages of `.xs()`:
1. **Targeting Inner Levels Directly**: You can select `'Electronics'` without worrying about what Level 0 contains:
   ```python
   df.xs('Electronics', level='category')
   ```
2. **`drop_level` Control**: By default (`drop_level=True`), `.xs()` drops the selected level from the resulting index. Setting `drop_level=False` preserves the full MultiIndex hierarchy.
3. **Multi-Axis Slicing**: `.xs()` works seamlessly on columns (`axis=1`) when column headers are multi-level."""))

    cells.append(('code', """# 1. Extract outer level with xs
print("--- 1. xs on Outer Level ('North', level='region') ---")
display(df_hierarchy.xs('North', level='region'))

# 2. Extract inner level with xs (Category == 'Apparel')
print("--- 2. xs on Inner Level ('Apparel', level='category', drop_level=True) ---")
display(df_hierarchy.xs('Apparel', level='category', drop_level=True))

# 3. Preserve level hierarchy with drop_level=False
print("--- 3. xs on Inner Level with drop_level=False ---")
display(df_hierarchy.xs('Apparel', level='category', drop_level=False))
"""))

    # Section 14: MultiIndex Columns
    cells.append(('markdown', """---

## 📊 14. MultiIndex Columns: Hierarchical Column Headers

Hierarchies don't just exist on rows (`axis=0`). They frequently arise on columns (`axis=1`), especially when applying multiple aggregation functions across multiple metrics:

```python
df.groupby('region').agg({
    'revenue': ['sum', 'mean'],
    'profit': ['sum', 'mean'],
    'orders': ['count']
})
```

This generates a 2-level column index:
* **Level 0 (Metric)**: `'revenue'`, `'profit'`, `'orders'`
* **Level 1 (Stat)**: `'sum'`, `'mean'`, `'count'`

Let's generate and inspect a real-world multi-level column DataFrame."""))

    cells.append(('code', """# Simulating multi-metric regional sales data
store_ops = pd.DataFrame({
    'region': ['East', 'East', 'East', 'West', 'West', 'West', 'Central', 'Central'],
    'store_type': ['Flagship', 'Outlet', 'Mall', 'Flagship', 'Outlet', 'Mall', 'Flagship', 'Outlet'],
    'revenue': [45000, 28000, 31000, 52000, 34000, 39000, 41000, 25000],
    'profit': [12000, 6200, 7100, 16000, 8500, 9200, 11000, 5100],
    'transactions': [1400, 950, 1100, 1650, 1200, 1300, 1350, 880]
})

# Multi-metric aggregation
multi_col_df = store_ops.groupby('region').agg({
    'revenue': ['sum', 'mean'],
    'profit': ['sum', 'mean'],
    'transactions': ['sum', 'count']
})

print("--- DataFrame with MultiIndex Columns ---")
display(multi_col_df)

print("\\nColumn Index Type :", type(multi_col_df.columns))
print("Column Levels     :", multi_col_df.columns.levels)
print("Column Tuples     :", list(multi_col_df.columns))

# Selecting from MultiIndex Columns
print("\\n--- Selecting Outer Column 'revenue' ---")
display(multi_col_df['revenue'])

print("\\n--- Selecting Exact Column ('revenue', 'mean') ---")
display(multi_col_df[('revenue', 'mean')])
"""))

    # Section 15: Flatten MultiIndex Columns
    cells.append(('markdown', """---

## 🧹 15. Flattening MultiIndex Columns: Preparing for Production and ML

While MultiIndex columns look tidy inside Jupyter, they pose severe operational challenges in production:
1. **CSV & Parquet Export**: Flattened schemas are universally supported by SQL databases, Snowflake, BigQuery, and Parquet serializers. Multi-level headers create messy double-header rows in CSVs.
2. **Machine Learning Feature Stores**: Scikit-Learn, XGBoost, and PyTorch require simple string feature names ($X$).
3. **Data Quality Tests**: Pydantic models and Great Expectations validate flat column strings.

### Professional Flattening Pattern:
We join the tuple levels using an underscore separator (`_`), safely handling non-tuple labels and stripping unwanted whitespace."""))

    cells.append(('code', """# Copy multi_col_df for demonstration
df_to_flatten = multi_col_df.copy()

# Professional flattening list comprehension
# Safe against non-tuple column labels and trailing empty level strings
df_to_flatten.columns = [
    '_'.join(str(c) for c in col if str(c).strip()).strip()
    if isinstance(col, tuple) else str(col)
    for col in df_to_flatten.columns
]

# Reset index to create a 100% production-ready flat table
flat_production_df = df_to_flatten.reset_index()

print("--- Production-Ready Flat Column DataFrame ---")
display(flat_production_df)

print(f"Flattened Column Names: {list(flat_production_df.columns)}")
print(f"Column Index Type     : {type(flat_production_df.columns)}")
"""))

    return cells
