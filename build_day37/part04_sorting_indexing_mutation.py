"""
part04_sorting_indexing_mutation.py - Sections 27 to 35 for Week 6 Day 37
Sorting, Index Management (sort_index, reset_index, set_index), Column Creation, Modification, Renaming & Dropping
"""

def get_cells():
    cells = []

    # Section 27: Sorting
    cells.append(('markdown', """## 27. Sorting DataFrames: Single and Multi-Column Ordering

Sorting is essential for identifying top performers, analyzing ranked metrics, and organizing data for reporting:

1. **Single Column Ascending:** `df.sort_values("income")`
2. **Single Column Descending:** `df.sort_values("income", ascending=False)`
3. **Multi-Column Sorting:** Sort by city alphabetically, then by income descending within each city:
   `df.sort_values(by=["city", "income"], ascending=[True, False])`
"""))

    cells.append(('code', """# Top 5 highest-earning customers
top_earners = raw_df.sort_values(by="income", ascending=False)
print("Top 3 Earners:")
display(top_earners[["name", "city", "income", "customer_segment"]].head(3))

# Multi-column sort: City alphabetically (A-Z), Income descending (highest first)
sorted_multi = raw_df.sort_values(by=["city", "income"], ascending=[True, False])
print("\\nMulti-Column Sort Sample (First 4 rows):")
display(sorted_multi[["city", "name", "income", "monthly_spending"]].head(4))
"""))

    # Section 28: Sort Index
    cells.append(('markdown', """## 28. Sorting by Index: `df.sort_index()`

When you sort a DataFrame by column values, its row labels (index) become scrambled:
$4291, 102, 5304, \\dots$

`df.sort_index()` restores the DataFrame to its original row label order. Sorting by index is also crucial when working with time-series or hierarchical MultiIndexes.
"""))

    cells.append(('code', """# Scrambled after sorting values
scrambled_df = raw_df.sort_values(by="income", ascending=False)
print(f"Scrambled Index head: {list(scrambled_df.index[:5])}")

# Restored by sorting index
restored_df = scrambled_df.sort_index()
print(f"Restored Index head: {list(restored_df.index[:5])}")
"""))

    # Section 29: Reset Index
    cells.append(('markdown', """## 29. Resetting the Index: `reset_index()`

When you filter rows (e.g., `df[df["income"] > 100000]`), the surviving rows **retain their original index labels**. You end up with non-consecutive indices:
`0, 4, 7, 12, 19, ...`

This can cause unexpected behavior when iterating, merging, or indexing positionally.

* `df.reset_index()`: Converts the existing index into a regular column named `index` and creates a fresh $0, 1, 2, \\dots, N-1$ index.
* `df.reset_index(drop=True)`: Discards the old index entirely without inserting it as a new column.
"""))

    cells.append(('code', """# Create a filtered subset
high_spenders = raw_df[raw_df["monthly_spending"] > 3500]
print("Index before reset (gaps present):")
print(high_spenders.index[:6].tolist())

# Reset index with drop=True
clean_index_df = high_spenders.reset_index(drop=True)
print("\\nIndex after reset_index(drop=True):")
print(clean_index_df.index[:6].tolist())
display(clean_index_df[["name", "city", "monthly_spending"]].head(3))
"""))

    # Section 30: Set Index
    cells.append(('markdown', """## 30. Setting Custom Indexes: `df.set_index()`

By default, Pandas assigns an arbitrary integer `RangeIndex` ($0, 1, \\dots, N-1$).

In many domains, rows have a natural unique business identifier—such as `customer_id`, `ssn`, `ticker_symbol`, or `timestamp`. Setting this column as the index unlocks $O(1)$ fast dictionary-like lookups via `.loc[]`.

> [!NOTE]
> Not every column should be an index! Only set an index when:
> 1. You frequently query specific entities by that ID via `.loc[]`.
> 2. The column represents a natural primary key or time dimension.
"""))

    cells.append(('code', """# Deduplicate IDs for demonstrative clean index setting
unique_customers = raw_df.drop_duplicates(subset=["customer_id"]).copy()

# Set customer_id as the primary index
indexed_df = unique_customers.set_index("customer_id")
print("DataFrame with customer_id as index:")
display(indexed_df[["name", "city", "income", "customer_segment"]].head(3))

# Instant label-based lookup by customer_id!
sample_cust_id = indexed_df.index[0]
print(f"\\nInstant Lookup for Customer ID {sample_cust_id}:")
print(indexed_df.loc[sample_cust_id][["name", "city", "income"]])
"""))

    # Section 31: Indexing Mental Model
    cells.append(('markdown', """## 31. The Complete Indexing Mental Model

Review this architectural visualization whenever you design selection or slicing operations:

```text
                                       DATAFRAME
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    │                                             │
               ROW AXIS (axis=0)                             COLUMN AXIS (axis=1)
                    │                                             │
             Row Index Labels                              Column Names Index
                    │                                             │
        ┌───────────┴───────────┐                     ┌───────────┴───────────┐
        │                       │                     │                       │
      .loc[]                  .iloc[]               .loc[]                  .iloc[]
  (Label lookup)         (0-based offset)       (Column name string)    (0-based column offset)
  df.loc['row_id']       df.iloc[0]             df.loc[:, 'income']     df.iloc[:, 5]
```
"""))

    # Section 32: Column Creation
    cells.append(('markdown', """## 32. Column Creation: Vectorized Derived Features

Creating new columns in Pandas is straightforward and follows dictionary assignment syntax:
`df["new_col"] = expression`

Because Pandas operates vectorially, computations execute across all rows simultaneously:
* **Annual Spending:** `monthly_spending * 12`
* **Savings Capacity:** `income - (monthly_spending * 12)`
* **Spending-to-Income Ratio:** `(monthly_spending * 12) / income`
"""))

    cells.append(('code', """# Work on an explicit copy to prevent mutating raw_df
df_work = raw_df.copy()

# 1. Annual Spending
df_work["annual_spending"] = df_work["monthly_spending"] * 12

# 2. Estimated Annual Savings
df_work["annual_savings"] = df_work["income"] - df_work["annual_spending"]

# 3. Spending-to-Income Ratio (Financial Burden Metric)
df_work["spending_ratio"] = (df_work["annual_spending"] / df_work["income"]).round(4)

print("Derived Features Successfully Created:")
display(df_work[["name", "income", "monthly_spending", "annual_spending", "annual_savings", "spending_ratio"]].head(3))
"""))

    # Section 33: Column Modification
    cells.append(('markdown', """## 33. Column Modification & Defensive Copying

You can modify an existing column by assigning back to it:
`df["income"] = df["income"] * 1.05`

> [!WARNING]
> **Modifying in-place permanently mutates the DataFrame!**
> If you execute a notebook cell containing `df["income"] = df["income"] * 1.05` three times, your income values will increase by 5% three consecutive times ($1.05^3 \\approx 1.1576$).
> **Best Practice:** Work on defensive copies (`df.copy()`) or use `.assign()` when performing experimental feature transformations.
"""))

    cells.append(('code', """# Demonstrate defensive copying before modification
df_mod = df_work.copy()

print(f"Average Income Before Inflation Adjustment: ${df_mod['income'].mean():,.2f}")

# Apply 5% cost-of-living increase
df_mod["income"] = df_mod["income"] * 1.05

print(f"Average Income After 5% Inflation Adjustment : ${df_mod['income'].mean():,.2f}")
"""))

    # Section 34: Column Renaming
    cells.append(('markdown', """## 34. Column Renaming: `rename(columns={...})`

Columns often arrive from raw databases with cryptic abbreviations, improper capitalization, or spaces.

Use `.rename(columns={old_name: new_name})` to rename one or more columns:
* **Safer Pattern:** `df = df.rename(columns={...})` (`inplace=False` by default).
* Returning a new DataFrame allows method chaining and avoids unpredictable mutation bugs.
"""))

    cells.append(('code', """# Rename columns for cleaner presentation
renamed_df = df_work.rename(columns={
    "monthly_spending": "monthly_spend_usd",
    "customer_segment": "tier",
    "satisfaction_score": "csat_rating"
})

print("Renamed Columns:")
print([c for c in renamed_df.columns if c in ["monthly_spend_usd", "tier", "csat_rating"]])
"""))

    # Section 35: Dropping Columns and Rows
    cells.append(('markdown', """## 35. Dropping Columns and Rows: `df.drop()`

Use `.drop()` to remove unneeded features or filtered anomalies:
* **Drop Columns:** `df.drop(columns=["col1", "col2"])` or `df.drop(["col1", "col2"], axis=1)`
* **Drop Rows by Index:** `df.drop(index=[0, 1, 2])` or `df.drop([0, 1, 2], axis=0)`

> [!TIP]
> Prefer the explicit `columns=[...]` and `index=[...]` keyword arguments over `axis=0` / `axis=1` because they make code immediately self-documenting.
"""))

    cells.append(('code', """# Dropping columns
slim_df = df_work.drop(columns=["annual_spending", "annual_savings", "spending_ratio"])
print(f"Columns before drop: {df_work.shape[1]} | Columns after drop: {slim_df.shape[1]}")

# Dropping specific rows by index label
dropped_rows_df = slim_df.drop(index=[0, 1, 2])
print(f"Rows before drop: {slim_df.shape[0]} | Rows after drop: {dropped_rows_df.shape[0]}")
"""))

    return cells
