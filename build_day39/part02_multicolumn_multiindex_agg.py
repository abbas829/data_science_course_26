"""
part02_multicolumn_multiindex_agg.py - Week 6 Day 39
Sections 12-22: GroupBy Multiple Columns, Multi-Column Grouping, as_index=False,
Reset Index, MultiIndex Demystified, Sorting Grouped Results, Multi-Metric Selection,
agg() List Syntax, Dict Syntax, Named Aggregation, and Custom Aggregation Functions.
"""

def get_cells():
    cells = []

    # Section 12: GroupBy Multiple Columns
    cells.append(('markdown', """---
## 🏢 12. GroupBy Multiple Columns: Multi-Dimensional Slicing

In real-world enterprise analysis, business questions rarely isolate a single dimension. Executive leadership asks:
- *"What is our revenue distribution across each product category within every individual region?"*
- *"Are Corporate clients equally profitable in Central versus South?"*

Grouping by a **list of column names** splits the dataset on the cartesian product of unique values from those columns:

```python
df.groupby(["region", "product_category"])["revenue"].sum()
```
"""))

    cells.append(('code', """# Grouping by Multiple Columns
multi_grp = df.groupby(["region", "product_category"])["revenue"].sum()
print("Series with 2-Level MultiIndex:")
display(multi_grp.head(10))
"""))

    # Section 13: Multi-Column Grouping Business Questions
    cells.append(('markdown', """---
## 💼 13. Deep Dive: Answering Multi-Dimensional Business Questions

Let us investigate **Average Profit** partitioned by `region` and `customer_segment`.
Which customer tier yields the strongest per-transaction profitability in each geographic territory?
"""))

    cells.append(('code', """# Average Profit by Region and Customer Segment
reg_seg_profit = df.groupby(["region", "customer_segment"])["profit"].mean().round(2)
display(reg_seg_profit)

# Visualizing which segment leads in each region
print("\\nTop Customer Segment by Profitability in each Region:")
for reg in df["region"].unique():
    best_seg = reg_seg_profit[reg].idxmax()
    max_p = reg_seg_profit[reg].max()
    print(f"  {reg:<8} -> Highest Avg Profit Segment: {best_seg:<14} (${max_p:,.2f}/order)")
"""))

    # Section 14: as_index=False
    cells.append(('markdown', """---
## 🏷️ 14. `as_index=False`: Analytical Convenience for Flat Tables

By default, Pandas converts your grouping column(s) into the **index** of the resulting DataFrame or Series.
Setting `as_index=False` prevents this behavior, treating the grouping keys as regular data columns (similar to `GROUP BY` in SQL).

```python
# Default: 'region' becomes the DataFrame index
df.groupby("region")["revenue"].sum()

# as_index=False: 'region' remains a standard column with default RangeIndex
df.groupby("region", as_index=False)["revenue"].sum()
```

### Why `as_index=False` Matters:
1. **Direct plotting**: Visualization libraries (Seaborn, Plotly) expect feature columns, not row indices.
2. **Database export**: Flat tables map directly to SQL tables or CSV exports without needing `reset_index()`.
3. **Pipelining**: Facilitates clean chaining with `.merge()` and `.query()`.
"""))

    cells.append(('code', """# Comparison: Default GroupBy vs. as_index=False
default_res = df.groupby("region")["revenue"].sum()
flat_res = df.groupby("region", as_index=False)["revenue"].sum()

print("1. Default Index Result (Index name is 'region'):")
print("   Index:", default_res.index)
display(default_res.to_frame())

print("\\n2. as_index=False Result (Index is RangeIndex, 'region' is a column):")
print("   Index:", flat_res.index)
print("   Columns:", flat_res.columns.tolist())
display(flat_res)
"""))

    # Section 15: Reset Index
    cells.append(('markdown', """---
## 🔄 15. Resetting the Index: Transitioning from Hierarchies to Flat Tables

If an analysis was performed without `as_index=False` (or produced a hierarchical MultiIndex), `.reset_index()` flattens the index levels back into standard columns.
"""))

    cells.append(('code', """# Resetting a Multi-Column GroupBy Index
reg_cat_series = df.groupby(["region", "product_category"])["revenue"].sum()

# Flatten to a clean 3-column DataFrame
reg_cat_df = reg_cat_series.reset_index()
print(f"Flattened DataFrame Shape: {reg_cat_df.shape}")
display(reg_cat_df.head(6))
"""))

    # Section 16: MultiIndex Demystified
    cells.append(('markdown', """---
## 🌲 16. MultiIndex Demystified: Reading, Slicing & Flattening

When you group by two or more columns, Pandas produces a **MultiIndex** (hierarchical index).

```text
MultiIndex([('Central',      'Electronics'),
            ('Central',        'Furniture'),
            ('Central',  'Office Supplies'),
            ('Central', 'Software & Cloud'),
            ('North',        'Electronics'),
            ...],
           names=['region', 'product_category'])
```

### Why Beginners Find MultiIndex Confusing:
1. Standard column selection syntax (`df['col']`) behaves differently when columns are multi-level tuples.
2. Filtering requires `.xs()` (cross-section) or tuple lookups (`df.loc[('Central', 'Electronics')]`).
3. Exporting to Excel or CSV can result in merged or blank visual cells.

### How to Master MultiIndex:
- **Inspect**: Use `.index.names` and `.index.levels`.
- **Select**: Use `.loc[('Central', 'Electronics')]` or `.xs('Central', level='region')`.
- **Flatten**: Always call `.reset_index()` when done summarizing.
"""))

    cells.append(('code', """# MultiIndex Inspection and Slicing
grouped_multi = df.groupby(["region", "city"])["revenue"].sum()

print("Index Levels:", grouped_multi.index.levels)
print("Index Names :", grouped_multi.index.names)

print("\\nSlicing 'Central' Region via .loc:")
display(grouped_multi.loc["Central"])

print("\\nSlicing specific tuple ('Central', 'Lahore'):")
print(f"Lahore Revenue: ${grouped_multi.loc[('Central', 'Lahore')]:,.2f}")

print("\\nCross-Section (.xs) for specific city across any region where it exists:")
display(grouped_multi.xs("Karachi", level="city"))
"""))

    # Section 17: Sorting Grouped Results
    cells.append(('markdown', """---
## 🏆 17. Sorting Grouped Results: Constructing Actionable Rankings

Grouped metrics become truly actionable when sorted. Use `.sort_values()` to construct performance leaderboards:
"""))

    cells.append(('code', """# Ranking Product Categories by Total Revenue
cat_ranking = (
    df.groupby("product_category", as_index=False)["revenue"]
      .sum()
      .sort_values(by="revenue", ascending=False)
      .reset_index(drop=True)
)

cat_ranking["Revenue ($)"] = cat_ranking["revenue"].map("${:,.2f}".format)
cat_ranking["Share (%)"] = ((cat_ranking["revenue"] / cat_ranking["revenue"].sum()) * 100).map("{:.2f}%".format)

print("Product Category Revenue Leaderboard:")
display(cat_ranking[["product_category", "Revenue ($)", "Share (%)"]])
"""))

    # Section 18: GroupBy + Multiple Columns
    cells.append(('markdown', """---
## 📊 18. Multi-Metric Aggregation: Selecting Multiple Fact Columns

Passing a list of column names inside brackets `[["revenue", "profit", "quantity"]]` computes aggregates across all specified metrics simultaneously in a single, vector-optimized pass:
"""))

    cells.append(('code', """# Multi-Metric Aggregation by Region
reg_metrics = df.groupby("region")[["revenue", "profit", "quantity"]].sum()
print("Regional Totals across Multiple Measures:")
display(reg_metrics)
"""))

    # Section 19: Aggregation with agg()
    cells.append(('markdown', """---
## 🛠️ 19. Aggregation with `agg()`: List Syntax for Comprehensive Summaries

The `.agg()` (or `.aggregate()`) method enables you to pass a list of multiple reduction functions to a single column.
Instead of running separate operations for sum, mean, min, and max, `.agg()` executes all of them together:

```python
df.groupby("region")["revenue"].agg(["sum", "mean", "median", "min", "max"])
```
"""))

    cells.append(('code', """# Applying Multiple Aggregations to Revenue
rev_stats = df.groupby("region")["revenue"].agg(
    ["count", "sum", "mean", "median", "std", "min", "max"]
).round(2)

print("Comprehensive Revenue Distribution by Region:")
display(rev_stats)
"""))

    # Section 20: Multiple Aggregations on Multiple Columns
    cells.append(('markdown', """---
## 🗂️ 20. Dictionary Syntax: Different Aggregations for Different Columns

Different metrics demand different statistical treatments. For example:
- You want the **sum** and **mean** of `revenue`.
- You want the **sum** and **median** of `profit`.
- You want the **sum** and **max** of `quantity`.
- You want the **nunique** of `customer_id`.

Using a dictionary inside `.agg()` maps each column precisely to its required operations:
"""))

    cells.append(('code', """# Dictionary Aggregation Syntax
agg_dict = {
    "revenue": ["sum", "mean"],
    "profit": ["sum", "mean"],
    "quantity": ["sum", "max"],
    "customer_id": "nunique"
}

multi_agg_df = df.groupby("region").agg(agg_dict).round(2)
print("Multi-Column, Multi-Function Summary (Produces MultiIndex Columns):")
display(multi_agg_df)
"""))

    # Section 21: Named Aggregation
    cells.append(('markdown', """---
## ✨ 21. Named Aggregation: The Professional Gold Standard

Notice the hierarchical MultiIndex columns generated in Section 20 (`('revenue', 'sum')`, `('customer_id', 'nunique')`).
In production scripts, MultiIndex columns require awkward tuple lookups (`df[('revenue', 'sum')]`).

Pandas provides **Named Aggregation** (`pd.NamedAgg` or tuple keyword syntax) to compute multiple aggregations while simultaneously assigning clean, single-level, snake_case column names!

```python
df.groupby("region").agg(
    total_revenue=("revenue", "sum"),
    average_revenue=("revenue", "mean"),
    total_profit=("profit", "sum"),
    unique_customers=("customer_id", "nunique")
)
```
"""))

    cells.append(('code', """# Named Aggregation in Production
clean_summary = df.groupby("region").agg(
    total_revenue=("revenue", "sum"),
    avg_order_value=("revenue", "mean"),
    total_profit=("profit", "sum"),
    avg_profit_per_order=("profit", "mean"),
    total_units_sold=("quantity", "sum"),
    unique_buyers=("customer_id", "nunique"),
    total_transactions=("transaction_id", "count")
).round(2).reset_index()

print("Production-Ready Flat Analytical Table (No MultiIndex Columns!):")
display(clean_summary)
"""))

    # Section 22: Custom Aggregation Functions
    cells.append(('markdown', """---
## 🧪 22. Custom Aggregation Functions: Range, IQR & Outlier Spreads

When built-in functions do not satisfy domain-specific business requirements, you can pass custom Python functions into `.agg()`.

```python
def revenue_range(series):
    return series.max() - series.min()

def interquartile_range(series):
    return series.quantile(0.75) - series.quantile(0.25)
```

> [!TIP]
> **Performance Note**: Custom functions cannot exploit Cython vectorized fast paths. For large datasets, prefer built-in strings (`"sum"`, `"mean"`, `"std"`) or NumPy vector functions (`np.sum`, `np.ptp`).
"""))

    cells.append(('code', """# Custom Aggregation Functions in Action
def revenue_range(series):
    \"\"\"Calculates spread between largest and smallest transaction.\"\"\"
    return series.max() - series.min()

def interquartile_range(series):
    \"\"\"Calculates robust IQR (75th percentile - 25th percentile).\"\"\"
    return series.quantile(0.75) - series.quantile(0.25)

def high_value_order_ratio(series, threshold=1000.0):
    \"\"\"Percentage of transactions exceeding $1,000.\"\"\"
    return np.mean(series > threshold) * 100.0

custom_summary = df.groupby("product_category")["revenue"].agg(
    median_deal="median",
    deal_range=revenue_range,
    deal_iqr=interquartile_range,
    pct_over_1k=lambda s: high_value_order_ratio(s, 1000.0)
).round(2).reset_index()

print("Custom Spread & Distribution Metrics by Product Category:")
display(custom_summary)
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 02 loaded successfully with {len(get_cells())} cells.")
