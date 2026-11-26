"""
part05_types_stats_io_workflow.py - Sections 36 to 54 for Week 6 Day 37
Data Types, Casting, Aggregations, Missing/Duplicates, Copy vs View, Chained Indexing, File I/O & first_look()
"""

def get_cells():
    cells = []

    # Section 36: Data Types
    cells.append(('markdown', """## 36. Pandas Data Types: Memory, Semantics, and Computation

Pandas relies on data types (`dtypes`) to determine how data is stored in memory and what operations are valid:

* `int64` / `int32`: Whole numbers (cannot contain `np.nan` in standard numpy integer types, requires `Int64` nullable integer).
* `float64` / `float32`: Floating-point numbers (native support for `np.nan`).
* `bool`: Boolean flags (`True` / `False`).
* `object`: Python pointers (typically strings or mixed types; highest memory overhead and slowest performance).
* `string` / `string[pyarrow]`: Dedicated string type introduced in modern Pandas.
* `datetime64[ns]`: High-precision calendar timestamps.
* `category`: Categorical data with fixed levels (dramatically reduces RAM for repetitive string columns).
"""))

    cells.append(('code', """print("Current Column Data Types & Memory Usage:")
for col in raw_df.columns:
    mem_kb = raw_df[col].memory_usage(deep=True) / 1024
    print(f"  {col:<22} : {str(raw_df[col].dtype):<15} ({mem_kb:>6.1f} KB)")
"""))

    # Section 37: Type Conversion
    cells.append(('markdown', """## 37. Type Conversion: `.astype()` and `pd.to_numeric()`

Converting data types is one of the most critical steps in cleaning incoming raw files:

1. **`df["col"].astype(...)`:** Direct type casting.
   * Great for converting numbers to floats, or objects to `'category'`.
2. **`pd.to_numeric(series, errors='coerce')`:**
   * In dirty real-world datasets, numerical columns frequently contain corrupted strings like `"$1,200"` or `"N/A"`.
   * Setting `errors='coerce'` converts unparseable strings into `np.nan` instead of crashing the program!
3. **`pd.to_datetime(series)`:**
   * Converts ISO strings into true `datetime64` objects.
"""))

    cells.append(('code', """# Convert signup_date string to datetime
date_converted = pd.to_datetime(raw_df["signup_date"])
print(f"signup_date original dtype: {raw_df['signup_date'].dtype} -> converted: {date_converted.dtype}")

# Convert customer_segment to category (massive memory optimization!)
cat_segment = raw_df["customer_segment"].astype("category")
orig_mem = raw_df["customer_segment"].memory_usage(deep=True)
cat_mem = cat_segment.memory_usage(deep=True)
print(f"customer_segment Memory: {orig_mem/1024:.1f} KB -> {cat_mem/1024:.1f} KB ({(1 - cat_mem/orig_mem)*100:.1f}% reduction!)")

# Demonstrate pd.to_numeric with dirty string inputs
dirty_numbers = pd.Series(["100", "250.5", "MISSING", "450", "corrupted"])
clean_numbers = pd.to_numeric(dirty_numbers, errors="coerce")
print("\\nDirty Numbers Conversion with errors='coerce':")
display(pd.DataFrame({"Raw": dirty_numbers, "Cleaned_Numeric": clean_numbers}))
"""))

    # Section 38: Unique Values
    cells.append(('markdown', """## 38. Unique Values: `unique()`, `nunique()`, and `value_counts()`

Understanding cardinality is vital for feature engineering:
* `df["col"].unique()`: Returns a NumPy array of all distinct values (including `NaN`).
* `df["col"].nunique()`: Returns the integer count of distinct values (excludes `NaN` by default).
* `df["col"].value_counts()`: Computes the frequency of each unique value.
"""))

    cells.append(('code', """print("Unique Cities in raw_df:")
print(raw_df["city"].unique())

print(f"\\nNumber of Unique Cities (nunique)        : {raw_df['city'].nunique()}")
print(f"Number of Unique Customers (customer_id) : {raw_df['customer_id'].nunique():,} (out of {len(raw_df):,} rows)")
"""))

    # Section 39: Value Counts
    cells.append(('markdown', """## 39. Frequency Analysis: `value_counts()` and Proportions

`df["col"].value_counts()` is the data analyst's workhorse for categorical inspection:
* `value_counts()`: Raw counts.
* `value_counts(normalize=True)`: Proportion / relative frequency (sums to 1.0).
* `value_counts(dropna=False)`: Explicitly counts `NaN` occurrences.
"""))

    cells.append(('code', """print("--- Customer Segment Distribution (Raw Counts) ---")
print(raw_df["customer_segment"].value_counts())

print("\\n--- Customer Segment Distribution (Percentages) ---")
print((raw_df["customer_segment"].value_counts(normalize=True) * 100).round(2).astype(str) + "%")
"""))

    # Section 40: Descriptive Statistics
    cells.append(('markdown', """## 40. Descriptive Statistics in Pandas

In Day 36, you implemented descriptive statistics from scratch using NumPy. In Pandas, these metrics are computed across entire tables or individual columns with automatic handling of missing values:

* `df["col"].mean()`
* `df["col"].median()`
* `df["col"].std()`
* `df["col"].quantile([0.25, 0.50, 0.75])`
* `df["col"].min()` / `df["col"].max()`
"""))

    cells.append(('code', """print("Key Financial Statistics (Income):")
print(f"  Mean     : ${raw_df['income'].mean():,.2f}")
print(f"  Median   : ${raw_df['income'].median():,.2f}")
print(f"  Std Dev  : ${raw_df['income'].std():,.2f}")
print(f"  IQR (Q3-Q1): ${raw_df['income'].quantile(0.75) - raw_df['income'].quantile(0.25):,.2f}")
"""))

    # Section 41: Column Aggregation
    cells.append(('markdown', """## 41. Vectorized Column Aggregations: `df.agg()`

You can compute multiple statistical summaries simultaneously across columns using `.agg()`:
"""))

    cells.append(('code', """# Aggregate multiple metrics across financial columns
fin_summary = raw_df[["income", "monthly_spending", "credit_score"]].agg(["count", "mean", "median", "std", "min", "max"])
display(fin_summary.round(2))
"""))

    # Section 42: Missing Values Introduction
    cells.append(('markdown', """## 42. Missing Values: `isna()`, `notna()`, and Missing Value Auditing

In tabular datasets, missing values represent missing information, failed sensors, or unrecorded events:
* In floating-point columns: `NaN` (`np.nan`).
* In object/string columns: `None` or `NaN`.
* In datetime columns: `NaT` (Not a Time).

### Core Diagnostic Methods:
* `df.isna()`: Returns a boolean DataFrame where `True` indicates a missing cell.
* `df.isna().sum()`: Sums missing cells per column (because `True == 1`).
* `df.notna()`: Inverted mask indicating valid, present cells.
"""))

    cells.append(('code', """# Audit missingness across all columns
missing_counts = raw_df.isna().sum()
missing_proportions = (raw_df.isna().mean() * 100).round(2)

missing_df = pd.DataFrame({
    "Null_Count": missing_counts,
    "Null_Percentage": missing_proportions.astype(str) + "%"
})
print("Columns with Missing Data:")
display(missing_df[missing_df["Null_Count"] > 0])
"""))

    # Section 43: Duplicate Detection Introduction
    cells.append(('markdown', """## 43. Duplicate Detection: `duplicated()` and `drop_duplicates()`

Duplicates occur due to web-hook retries, multiple database merges, or customer re-registrations:
* `df.duplicated()`: Identifies exact identical duplicate rows across all columns.
* `df.duplicated(subset=["customer_id"])`: Identifies duplicate business keys.
* `df.drop_duplicates(subset=[...], keep="first")`: Drops duplicates, retaining the first occurrence.

> [!WARNING]
> Never blindly call `df.drop_duplicates()` without auditing what constitutes a duplicate. If customer IDs match but transaction dates differ, dropping rows deletes real customer history!
"""))

    cells.append(('code', """# Identify duplicate customer IDs
id_dupes_mask = raw_df.duplicated(subset=["customer_id"], keep=False)
print(f"Total Rows with Non-Unique customer_id: {id_dupes_mask.sum()}")

print("\\nSample of Duplicate Records (Notice identical customer_ids):")
display(raw_df[id_dupes_mask].sort_values("customer_id").head(4))
"""))

    # Section 44: Copy vs. View
    cells.append(('markdown', """## 44. The Memory Trap: Copy vs. View

In Python and Pandas:
* `df2 = df` does **NOT** copy data! It creates a second variable pointing to the **exact same memory object**. Mutating `df2` mutates `df`!
* `df2 = df.copy()` creates an independent clone with its own memory buffer.

Let us prove this behavior:
"""))

    cells.append(('code', """# Shallow reference
orig = pd.DataFrame({"A": [1, 2, 3], "B": [10, 20, 30]})
ref = orig
ref.loc[0, "A"] = 999
print(f"Did mutating 'ref' mutate 'orig'? {orig.loc[0, 'A'] == 999} (orig['A'][0] = {orig.loc[0, 'A']})")

# Deep copy
safe_copy = orig.copy()
safe_copy.loc[0, "A"] = -1
print(f"Did mutating 'safe_copy' mutate 'orig'? {orig.loc[0, 'A'] == -1} (orig is safely preserved!)")
"""))

    # Section 45: Chained Indexing
    cells.append(('markdown', """## 45. Chained Indexing & `SettingWithCopyWarning`

One of the most infamous warnings in Pandas is the `SettingWithCopyWarning`:
```python
df[df["age"] > 30]["income"] = 0  # WRONG! Chained Indexing!
```

### Why Chained Indexing Is Dangerous:
1. `df[df["age"] > 30]` evaluates first, returning either a **view** or a **copy** of the filtered rows.
2. `["income"] = 0` attempts to assign to that returned object.
3. If Pandas returned a temporary copy, the assignment modifies the temporary copy and is immediately discarded! Your original DataFrame `df` remains unchanged.

### The Correct, Professional Pattern:
**Always use `.loc[]` to perform single-step row and column indexing:**
```python
df.loc[df["age"] > 30, "income"] = 0  # SAFE & EXPLICIT!
```
"""))

    cells.append(('code', """test_df = pd.DataFrame({
    "age": [25, 35, 45],
    "income": [50000, 60000, 70000]
})

# Safe assignment using .loc
test_df.loc[test_df["age"] > 30, "income"] = 99999
print("Safe assignment with .loc:")
display(test_df)
"""))

    # Section 46: Conditional Column Creation
    cells.append(('markdown', """## 46. Conditional Column Creation: `np.where()` and `pd.cut()`

Real-world feature engineering often requires bucketing continuous numerical values into ordinal categories:

1. **Binary Conditions (`np.where`):**
   `df["is_high_earner"] = np.where(df["income"] > 75000, "High", "Standard")`
2. **Multi-Bin Discretization (`pd.cut`):**
   Discretizes continuous metrics (like Credit Score) into standardized tiers: Poor, Fair, Good, Excellent.
"""))

    cells.append(('code', """# 1. Binary flag using np.where
df_work["high_earner_flag"] = np.where(df_work["income"] > 75000, "High", "Standard")

# 2. Multi-tier binning using pd.cut
credit_bins = [300, 580, 670, 740, 850]
credit_labels = ["Poor", "Fair", "Good", "Excellent"]
df_work["credit_tier"] = pd.cut(df_work["credit_score"], bins=credit_bins, labels=credit_labels)

print("Conditional Features Successfully Generated:")
display(df_work[["name", "income", "high_earner_flag", "credit_score", "credit_tier"]].head(4))
"""))

    # Section 47: assign()
    cells.append(('markdown', """## 47. Method Chaining with `df.assign()`

The `.assign()` method returns a new DataFrame with added or modified columns, enabling clean functional pipelines without intermediate variables.
"""))

    cells.append(('code', """# Pipeline creation using assign
pipeline_df = (
    raw_df.head(5)
    .assign(
        annual_spend=lambda d: d["monthly_spending"] * 12,
        spend_to_income=lambda d: (d["annual_spend"] / d["income"]).round(3)
    )
)
display(pipeline_df[["name", "income", "annual_spend", "spend_to_income"]])
"""))

    # Section 48: Method Chaining
    cells.append(('markdown', """## 48. Professional Method Chaining

Modern production Pandas emphasizes readable, self-documenting method chains enclosed in parentheses:
"""))

    cells.append(('code', """# Multi-step analytical chain
analysis_result = (
    raw_df
    .query("income > 60000 and city in ['Lahore', 'Karachi']")
    .assign(monthly_savings=lambda d: (d["income"] / 12) - d["monthly_spending"])
    .loc[:, ["name", "city", "income", "monthly_spending", "monthly_savings"]]
    .sort_values(by="monthly_savings", ascending=False)
    .head(5)
    .reset_index(drop=True)
)

print("Top 5 Monthly Savers in Lahore & Karachi:")
display(analysis_result)
"""))

    # Sections 49 to 52: File I/O and Pathlib
    cells.append(('markdown', """## 49–52. File I/O & Pathlib: Reading and Writing CSV & Excel

In production, data lives in file systems and cloud storage:

### 1. Reading CSV: `pd.read_csv()`
* `filepath_or_buffer`: Path or URL.
* `usecols`: List of specific columns to load (drastically reduces RAM for huge files).
* `dtype`: Explicitly specify types during load.
* `parse_dates`: Automatically convert date columns.
* `na_values`: Custom strings to interpret as `NaN` (e.g., `["MISSING", "N/A", "null"]`).

### 2. Saving CSV: `df.to_csv()`
* **`index=False`:** Crucial! Prevents Pandas from writing the integer index as an unnamed column `Unnamed: 0`.

### 3. Path Management: `pathlib.Path`
* Use Python's built-in `pathlib.Path` for cross-platform file paths that work seamlessly on Windows, Linux, and macOS.
"""))

    cells.append(('code', """from pathlib import Path

# Create a data directory for testing I/O
data_dir = Path("./sample_data")
data_dir.mkdir(exist_ok=True)
csv_path = data_dir / "sample_customers.csv"
excel_path = data_dir / "sample_customers.xlsx"

# Export to CSV (always set index=False!)
sample_export = raw_df.head(100).copy()
sample_export.to_csv(csv_path, index=False)
print(f"Exported CSV: {csv_path} ({csv_path.stat().st_size:,} bytes)")

# Export to Excel
sample_export.to_excel(excel_path, sheet_name="Customers_Q1", index=False)
print(f"Exported Excel: {excel_path} ({excel_path.stat().st_size:,} bytes)")

# Ingest CSV with custom parameters
loaded_df = pd.read_csv(
    csv_path,
    usecols=["customer_id", "name", "city", "income", "signup_date"],
    parse_dates=["signup_date"]
)
print("\\nSuccessfully Reloaded CSV with parse_dates & usecols:")
display(loaded_df.head(3))
"""))

    # Section 54: The first_look() Reusable Explorer Function
    cells.append(('markdown', """## 53–54. The Reusable `first_look(df)` Diagnostic Tool

We encapsulate our 10-step exploration workflow into a production-grade diagnostic function:
"""))

    cells.append(('code', """def first_look(df, name="Dataset"):
    \"\"\"
    Performs a comprehensive first-look audit on an unfamiliar DataFrame.
    Reports shape, dtypes, nulls, duplicates, and key statistical characteristics.
    \"\"\"
    print("=" * 75)
    print(f"               FIRST-LOOK AUDIT: {name.upper()}")
    print("=" * 75)
    print(f"Dimensions       : {df.shape[0]:,} Rows × {df.shape[1]} Columns")
    print(f"Memory Footprint : {df.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
    print(f"Duplicate Rows   : {df.duplicated().sum():,}")
    print("-" * 75)
    
    # Column health table
    health_records = []
    for col in df.columns:
        n_null = df[col].isna().sum()
        pct_null = (n_null / len(df)) * 100
        n_unique = df[col].nunique()
        dtype = str(df[col].dtype)
        health_records.append({
            "Column": col,
            "Dtype": dtype,
            "Nulls": n_null,
            "Null %": f"{pct_null:.1f}%",
            "Unique": n_unique,
            "Sample Value": df[col].dropna().iloc[0] if not df[col].dropna().empty else None
        })
    health_df = pd.DataFrame(health_records)
    display(health_df)
    print("=" * 75)

# Execute first_look on our raw_df
first_look(raw_df, name="Customer Demographics & Financials")
"""))

    return cells
