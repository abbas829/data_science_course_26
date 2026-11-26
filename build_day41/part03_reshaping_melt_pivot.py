"""
part03_reshaping_melt_pivot.py - Week 6 Day 41
Sections 16-22: Wide vs Long Data, pd.melt(), Multiple Melt Examples,
df.pivot(), pivot() Error Lab, pd.pivot_table(), and Pivot vs Pivot_Table Decision Guide.
"""

def get_cells():
    cells = []

    # Section 16: Wide vs Long Data
    cells.append(('markdown', """---

## ↔️ 16. Wide vs Long Data: The Two Fundamental States of Tabular Data

In data science, the terms **Wide Format** and **Long Format (Tidy Data)** describe how dimensions and measurements are laid out in rows and columns:

```text
========================================================================================
                          WIDE FORMAT VS LONG (TIDY) FORMAT
========================================================================================

  WIDE FORMAT (Human-friendly, Reporting Matrices, Spreadsheets)
  ┌──────────────┬────────┬────────┬────────┬────────┐
  │ Customer     │ Jan    │ Feb    │ Mar    │ Apr    │
  ├──────────────┼────────┼────────┼────────┼────────┤
  │ Acme Corp    │ 1200   │ 1450   │ 1300   │ 1600   │
  │ Beta LLC     │ 850    │ 920    │ 1100   │ 1050   │
  └──────────────┴────────┴────────┴────────┴────────┘
  Characteristics: Measurement variable names ('Jan', 'Feb') are spread across column headers.

                               │              ▲
                       pd.melt()              │  df.pivot() / pivot_table()
                               ▼              │

  LONG FORMAT (Machine-friendly, Tidy Data, Visualization & ML Ready)
  ┌──────────────┬────────┬────────┐
  │ Customer     │ Month  │ Sales  │
  ├──────────────┼────────┼────────┤
  │ Acme Corp    │ Jan    │ 1200   │
  │ Acme Corp    │ Feb    │ 1450   │
  │ Acme Corp    │ Mar    │ 1300   │
  │ Acme Corp    │ Apr    │ 1600   │
  │ Beta LLC     │ Jan    │ 850    │
  │ Beta LLC     │ Feb    │ 920    │
  │ Beta LLC     │ Mar    │ 1100   │
  │ Beta LLC     │ Apr    │ 1050   │
  └──────────────┴────────┴────────┘
  Characteristics: Each variable forms a column; each observation forms an individual row.
========================================================================================
```

### Strategic Trade-Offs:
| Attribute | Wide Format | Long (Tidy) Format |
| :--- | :--- | :--- |
| **Best For** | Executive summaries, financial tables, correlation matrices | Tidy data modeling, database tables, feature pipelines |
| **Visualization** | Awkward: requires plotting each column individually | **Optimal**: map `x='Month'`, `y='Sales'`, `hue='Customer'` in 1 line |
| **Machine Learning** | Mixed: some features need flattening | **Optimal**: scalable record-level feature extraction |
| **Extensibility** | Poor: adding a new month adds a column (schema change) | **Excellent**: adding a new month adds rows (no schema change) |"""))

    # Section 17: melt()
    cells.append(('markdown', """---

## 🧈 17. `pd.melt()`: Unpivoting Wide Tables into Long Records

`pd.melt()` unpivots a DataFrame from wide format to long format:

```python
pd.melt(
    df,
    id_vars=None,      # Columns to use as identifier variables (kept as columns)
    value_vars=None,   # Columns to unpivot (if None, uses all columns not in id_vars)
    var_name=None,     # Name for the new variable column
    value_name='value' # Name for the new measurement value column
)
```

### Mental Model:
Think of `melt()` as taking the column headers listed in `value_vars`, turning them into row values in a new column called `var_name`, and moving their cell contents into `value_name`."""))

    cells.append(('code', """# Build a wide corporate quarterly sales table
wide_sales = pd.DataFrame({
    'account_id': ['ACC_01', 'ACC_02', 'ACC_03'],
    'rep_name': ['Sarah', 'David', 'Elena'],
    'region': ['North', 'South', 'West'],
    'Q1_2025': [45000, 32000, 61000],
    'Q2_2025': [48000, 35000, 64000],
    'Q3_2025': [52000, 39000, 71000],
    'Q4_2025': [58000, 44000, 79000]
})

print("--- Original Wide Sales Table ---")
display(wide_sales)

# Unpivot into Long Tidy Format
long_sales = pd.melt(
    wide_sales,
    id_vars=['account_id', 'rep_name', 'region'],
    value_vars=['Q1_2025', 'Q2_2025', 'Q3_2025', 'Q4_2025'],
    var_name='quarter',
    value_name='revenue_usd'
)

print("--- Reshaped Long Tidy Sales Table ---")
display(long_sales.head(8))
print(f"Wide Shape: {wide_sales.shape} -> Long Shape: {long_sales.shape}")
"""))

    # Section 18: Melt — Multiple Examples
    cells.append(('markdown', """---

## 🧪 18. `melt()` in Action: 4 Real-World Domain Examples

Let's examine how `melt()` solves diverse data engineering challenges across multiple business sectors:
1. **Environmental IoT**: Sensor temperatures recorded across times of day.
2. **HR Analytics**: Quarterly employee performance scores.
3. **Product Inventory**: Stock levels across regional distribution hubs.
4. **Healthcare Clinical Trials**: Blood pressure readings at 0h, 2h, 4h, 8h post-dose."""))

    cells.append(('code', """# Example 1: Environmental IoT Sensor Temperatures
sensors_wide = pd.DataFrame({
    'sensor_id': ['SN_A1', 'SN_A2'],
    'station': ['Alpine_North', 'Valley_South'],
    'temp_morning': [12.4, 18.2],
    'temp_afternoon': [24.1, 31.5],
    'temp_evening': [16.8, 22.0]
})
sensors_long = pd.melt(
    sensors_wide,
    id_vars=['sensor_id', 'station'],
    var_name='time_of_day',
    value_name='temperature_c'
)
print("1. IoT Sensors: Wide -> Long")
display(sensors_long)

# Example 2: HR Analytics - Quarterly KPIs
hr_wide = pd.DataFrame({
    'emp_id': ['EMP_10', 'EMP_11'],
    'dept': ['Engineering', 'Marketing'],
    'kpi_q1': [94, 88],
    'kpi_q2': [96, 91],
    'kpi_q3': [92, 89],
    'kpi_q4': [98, 95]
})
hr_long = pd.melt(
    hr_wide,
    id_vars=['emp_id', 'dept'],
    var_name='review_cycle',
    value_name='kpi_score'
)
print("\\n2. HR Quarterly Reviews: Wide -> Long")
display(hr_long)

# Example 3: Warehouse Inventory Distribution
wh_wide = pd.DataFrame({
    'sku_code': ['SKU_100', 'SKU_200'],
    'category': ['Audio', 'Video'],
    'stock_chicago': [450, 120],
    'stock_dallas': [310, 85],
    'stock_seattle': [520, 210]
})
wh_long = pd.melt(
    wh_wide,
    id_vars=['sku_code', 'category'],
    var_name='warehouse_hub',
    value_name='units_in_stock'
)
print("\\n3. Warehouse Logistics: Wide -> Long")
display(wh_long)

# Example 4: Clinical Trial Timepoints
pharma_wide = pd.DataFrame({
    'patient_id': ['PT_01', 'PT_02'],
    'cohort': ['Treatment_A', 'Placebo'],
    'systolic_0h': [142, 138],
    'systolic_2h': [128, 137],
    'systolic_4h': [124, 139]
})
pharma_long = pd.melt(
    pharma_wide,
    id_vars=['patient_id', 'cohort'],
    var_name='timepoint',
    value_name='systolic_bp'
)
print("\\n4. Clinical Trial Timepoints: Wide -> Long")
display(pharma_long)
"""))

    # Section 19: pivot()
    cells.append(('markdown', """---

## 🔲 19. `df.pivot()`: Reshaping Long Records into Wide Matrices

`df.pivot()` is the analytical inverse of `pd.melt()`. It transforms long records back into a structured wide matrix:

```python
df.pivot(index='row_key', columns='col_key', values='metric_col')
```

### The Strict Contract of `pivot()`:
`df.pivot()` requires that every combination of `(index, columns)` must be **strictly unique**!
* If a customer has exactly one value for each month, `pivot()` will succeed smoothly.
* If a customer has two or more records for the same month, `pivot()` will raise a fatal `ValueError`!"""))

    cells.append(('code', """# Clean long-format customer monthly sales table (strictly unique keys)
monthly_revenue = pd.DataFrame({
    'customer': ['Acme Corp', 'Acme Corp', 'Acme Corp', 'Beta LLC', 'Beta LLC', 'Beta LLC'],
    'month': ['Jan', 'Feb', 'Mar', 'Jan', 'Feb', 'Mar'],
    'mrr': [5000, 5200, 5600, 3100, 3100, 3400]
})

print("--- Long Format Data (Input) ---")
display(monthly_revenue)

# Reshape into wide matrix using df.pivot()
wide_matrix = monthly_revenue.pivot(
    index='customer',
    columns='month',
    values='mrr'
)

print("--- Wide Matrix from df.pivot() ---")
display(wide_matrix)
print("Index   :", wide_matrix.index.name)
print("Columns :", wide_matrix.columns.name)
"""))

    # Section 20: pivot() Error Lab
    cells.append(('markdown', """---

## 💥 20. `pivot()` Error Lab: Duplicate Key Collisions

What happens when your dataset contains duplicate `(index, columns)` combinations?
Let's deliberately provoke the infamous `ValueError: Index contains duplicate entries, cannot reshape`, diagnose the root cause, and resolve it."""))

    cells.append(('code', """# Dataset with an accidental duplicate: 'Acme Corp' has TWO entries for 'Jan'
flawed_monthly_data = pd.DataFrame({
    'customer': ['Acme Corp', 'Acme Corp', 'Acme Corp', 'Beta LLC'],
    'month': ['Jan', 'Jan', 'Feb', 'Jan'],  # DUPLICATE: ('Acme Corp', 'Jan')
    'mrr': [5000, 1200, 5200, 3100]
})

print("--- Flawed Dataset with Duplicate Keys ---")
display(flawed_monthly_data)

# Provoke ValueError safely inside a try-except block
try:
    bad_pivot = flawed_monthly_data.pivot(index='customer', columns='month', values='mrr')
except ValueError as e:
    print(f"\\n❌ Caught Expected ValueError: {e}")

# Diagnostic Lab: How a Senior Data Scientist identifies the duplicates
duplicate_mask = flawed_monthly_data.duplicated(subset=['customer', 'month'], keep=False)
duplicates_found = flawed_monthly_data[duplicate_mask]

print("\\n🔍 Root Cause Diagnosis - Conflicting Duplicate Rows:")
display(duplicates_found)
"""))

    # Section 21: pivot_table()
    cells.append(('markdown', """---

## 📈 21. `pd.pivot_table()`: Reshaping with Built-In Aggregation

When duplicate index/column combinations exist—or when you want to compute statistical aggregations—`pd.pivot_table()` is the professional tool of choice:

```python
pd.pivot_table(
    data,
    values=None,
    index=None,
    columns=None,
    aggfunc='mean',   # Aggregation function ('sum', 'mean', 'count', list, dict)
    fill_value=None,  # Value to replace missing combinations
    margins=False,    # Add All (total) row/column margins
    margins_name='All'
)
```

### Key Capabilities of `pivot_table`:
1. **Aggregates Duplicates**: Automatically resolves duplicate keys using `aggfunc` (defaulting to `'mean'`).
2. **Missing Combination Handling**: Replaces empty cells with `fill_value=0.0`.
3. **Executive Subtotals**: Generates row and column subtotals using `margins=True`."""))

    cells.append(('code', """# Resolve duplicate data from Section 20 using pivot_table with sum aggregation
resolved_table = pd.pivot_table(
    flawed_monthly_data,
    index='customer',
    columns='month',
    values='mrr',
    aggfunc='sum',
    fill_value=0.0
)

print("--- Resolved Wide Table with pivot_table(aggfunc='sum') ---")
display(resolved_table)

# Advanced pivot_table with multiple metrics, custom aggfuncs, and margins
retail_transactions = pd.DataFrame({
    'store': ['S1', 'S1', 'S2', 'S2', 'S1', 'S2'],
    'dept': ['Food', 'Tech', 'Food', 'Tech', 'Food', 'Tech'],
    'sales': [450, 890, 610, 1100, 520, 950],
    'units': [45, 12, 58, 15, 50, 14]
})

advanced_pivot = pd.pivot_table(
    retail_transactions,
    index='store',
    columns='dept',
    values='sales',
    aggfunc=['sum', 'mean'],
    fill_value=0.0,
    margins=True,
    margins_name='Total'
)

print("\\n--- Multi-Metric pivot_table with Margins (Totals) ---")
display(advanced_pivot)
"""))

    # Section 22: Pivot vs Pivot_Table Decision Guide
    cells.append(('markdown', """---

## 🧭 22. Pivot vs Pivot_Table Decision Guide

When should you use `df.pivot()` versus `pd.pivot_table()`? Bookmark this decision matrix:

| Requirement / Scenario | Recommended Method | Rationale |
| :--- | :--- | :--- |
| **Strict 1:1 Unique Key Mapping** | `df.pivot()` | Fastest, fails fast if unexpected duplicates violate assumptions |
| **Duplicates Allowed / Present** | `pd.pivot_table()` | Automatically resolves duplicate entries via aggregation |
| **Statistical Aggregation Needed** | `pd.pivot_table()` | Supports `'sum'`, `'mean'`, `'median'`, `np.std`, etc. |
| **Multiple Aggregation Metrics** | `pd.pivot_table()` | Pass list `aggfunc=['sum', 'mean']` or dict of column functions |
| **Subtotals / Grand Totals** | `pd.pivot_table()` | Enable `margins=True` for executive row/column sums |
| **Pure Re-indexing / Pivot** | `df.pivot()` | Lightweight reshaping when data grain is already verified |"""))

    return cells
