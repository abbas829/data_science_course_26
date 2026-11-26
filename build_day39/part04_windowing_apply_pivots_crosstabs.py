"""
part04_windowing_apply_pivots_crosstabs.py - Week 6 Day 39
Sections 35-50: Group Windowing (shift, cumsum, cumcount, diff), GroupBy apply(),
Apply vs Agg vs Transform vs Filter Matrix, Pivot Tables (Parameters, Multi-Agg, Margins),
Pivot Table vs GroupBy, pd.crosstab() (Frequencies & Normalization),
Grouped Percentages, Top-N Within Group, and the 8-Stage Analytical Workflow.
"""

def get_cells():
    cells = []

    # Section 35: GroupBy + Shift
    cells.append(('markdown', """---
## ⏳ 35. Group Windowing: Sequential Lag Analysis with `groupby().shift()`

In customer analytics, understanding **order intervals** and **repurchase velocity** is essential.
A global `.shift()` simply shifts the entire column across unrelated customers.
A **`df.groupby("customer_id")["date"].shift(1)`** shifts rows *strictly within each customer's chronological transaction history*!
"""))

    cells.append(('code', """# Sorting chronologically before sequential operations
df_sorted = df.sort_values(by=["customer_id", "date"]).reset_index(drop=True)

# 1. Previous purchase date for the SAME customer
df_sorted["prev_purchase_date"] = df_sorted.groupby("customer_id")["date"].shift(1)

# 2. Days elapsed since previous order
df_sorted["days_since_last_order"] = (df_sorted["date"] - df_sorted["prev_purchase_date"]).dt.days

# Inspect repeat customers who purchased multiple times
repeat_cust = df_sorted[df_sorted["days_since_last_order"].notna()]
print(f"Repeat Customer Purchases Tracked: {len(repeat_cust):,}")
display(
    repeat_cust[["customer_id", "date", "prev_purchase_date", "days_since_last_order", "product", "revenue"]]
    .head(5)
)
"""))

    # Section 36: GroupBy + Cumsum
    cells.append(('markdown', """---
## 📈 36. Cumulative Metrics: `groupby().cumsum()`

How does an account or sales representative accumulate volume over the fiscal year?
Using `groupby().cumsum()`, we compute the **running lifetime value (LTV)** of each customer and running sales by salesperson:
"""))

    cells.append(('code', """# Cumulative Lifetime Revenue per Customer
df_sorted["customer_running_ltv"] = df_sorted.groupby("customer_id")["revenue"].cumsum().round(2)

print("Customer Transaction Timeline with Running Lifetime Spend:")
display(
    df_sorted[["customer_id", "date", "product", "revenue", "customer_running_ltv"]]
    .head(6)
)
"""))

    # Section 37: GroupBy + Cumcount
    cells.append(('markdown', """---
## 🔢 37. Transaction Sequence Numbering with `groupby().cumcount()`

How do we classify whether a transaction represents an initial acquisition or a mature repeat order?
`groupby().cumcount()` numbers occurrences within each group starting at 0:
- `0`: 1st purchase (Acquisition).
- `1`: 2nd purchase (1st Retention order).
- `2+`: Mature Loyal buyer.
"""))

    cells.append(('code', """# Number purchases per customer (1-indexed for business reporting)
df_sorted["purchase_sequence_num"] = df_sorted.groupby("customer_id").cumcount() + 1

# Segment orders by customer lifecycle stage
def label_lifecycle(seq):
    if seq == 1:
        return "1. First Purchase (Acquisition)"
    elif seq == 2:
        return "2. Second Purchase (Repeat)"
    else:
        return "3. Loyal Multi-Buyer (3+ Orders)"

df_sorted["lifecycle_stage"] = df_sorted["purchase_sequence_num"].map(label_lifecycle)

print("Breakdown of Total Transactions by Customer Lifecycle Stage:")
lifecycle_summary = df_sorted.groupby("lifecycle_stage").agg(
    order_count=("transaction_id", "count"),
    total_revenue=("revenue", "sum"),
    aov=("revenue", "mean")
).round(2)
lifecycle_summary["total_revenue"] = lifecycle_summary["total_revenue"].map("${:,.2f}".format)
lifecycle_summary["aov"] = lifecycle_summary["aov"].map("${:,.2f}".format)
display(lifecycle_summary)
"""))

    # Section 38: GroupBy + Diff
    cells.append(('markdown', """---
## 📉 38. Sequential Deltas: `groupby().diff()`

Did the customer upgrade or downgrade their spending relative to their immediately preceding transaction?
`groupby().diff()` computes the mathematical difference between consecutive rows within the group:
"""))

    cells.append(('code', """# Difference in spend vs previous purchase
df_sorted["spend_diff_vs_prior"] = df_sorted.groupby("customer_id")["revenue"].diff().round(2)

print("Consecutive Spend Changes for Repeat Buyers:")
display(
    df_sorted[df_sorted["purchase_sequence_num"] > 1][
        ["customer_id", "purchase_sequence_num", "revenue", "spend_diff_vs_prior"]
    ].head(6)
)
"""))

    # Section 39: GroupBy Apply
    cells.append(('markdown', """---
## ⚠️ 39. GroupBy `apply()`: The Swiss Army Knife (and When to Avoid It)

The `.apply()` method is the most flexible tool in GroupBy. It passes each group as a full `DataFrame` to your custom Python function.

```python
# Flexible custom function returning a tailored sub-table or calculation
df.groupby("region").apply(lambda g: g.nlargest(2, "revenue"))
```

### Why You Should NOT Reach for `apply()` First:
1. **Performance**: Unlike `.agg()` and `.transform()`, `.apply()` drops out of optimized Cython/C kernels into interpreted Python loops.
2. **Memory Overhead**: Pandas must instantiate a full DataFrame slice for every single group.
3. **Unpredictable Output Shapes**: Depending on what your function returns (scalar, Series, or DataFrame), Pandas guesses how to combine it, which frequently introduces unexpected MultiIndexes.

> **Rule of Thumb**:
> Always try **Built-in aggregations** $\to$ **`agg()`** $\to$ **`transform()`** first. Only use `apply()` when your calculation inherently couples multiple columns or requires complex sub-DataFrame logic.
"""))

    cells.append(('code', """# Using apply() for complex logic: Weighted Average Unit Price by Region
def weighted_avg_price(grp):
    # Sum of (price * quantity) / Sum of quantity
    return round((grp["unit_price"] * grp["quantity"]).sum() / grp["quantity"].sum(), 2)

weighted_prices = df.groupby("region").apply(weighted_avg_price, include_groups=False)
print("Weighted Average Unit Price Paid per Region:")
display(weighted_prices)
"""))

    # Section 40: Apply vs Agg vs Transform vs Filter
    cells.append(('markdown', """---
## ⚖️ 40. The Master Decision Matrix: `agg` vs. `transform` vs. `filter` vs. `apply`

| Method | Core Purpose | Typical Input | Output Dimensions | Primary Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **`agg()`** | Summarization / Reduction | Column(s) or Group | Reduced: 1 row per group | Computing KPIs, means, totals, medians |
| **`transform()`** | Broadcasting / Alignment | Single Column / Group | Unchanged: Same length as input ($N$) | Computing group baselines, Z-scores, % of total |
| **`filter()`** | Group-level Selection | Group DataFrame | Subset of rows: Keeps/drops whole groups | Isolating high-performing branches or large accounts |
| **`apply()`** | Arbitrary Custom Logic | Full Group DataFrame | Highly Flexible (scalar, Series, or DataFrame) | Multi-column weights, custom regressions, complex modeling |
"""))

    # Section 41: Pivot Tables
    cells.append(('markdown', """---
## 🧊 41. Pivot Tables: Multi-Dimensional Cross-Tabular Analysis

A **Pivot Table** reshapes data into a two-dimensional grid where:
- One dimension defines the **row index**.
- Another dimension defines the **column headers**.
- The cells represent **aggregated numerical values**.

```python
pd.pivot_table(
    df,
    values="revenue",
    index="region",
    columns="product_category",
    aggfunc="sum"
)
```
"""))

    cells.append(('code', """# Basic Pivot Table: Total Revenue by Region (Rows) and Category (Columns)
pivot_basic = pd.pivot_table(
    df,
    values="revenue",
    index="region",
    columns="product_category",
    aggfunc="sum"
)

print("Total Revenue Pivot Table ($):")
display(pivot_basic.map("${:,.2f}".format))
"""))

    # Section 42: Pivot Table Parameters
    cells.append(('markdown', """---
## ⚙️ 42. Deep Dive: Pivot Table Parameters

The `pd.pivot_table()` function accepts several powerful parameters:
1. `values`: Column(s) to aggregate.
2. `index`: Column(s) to partition along rows.
3. `columns`: Column(s) to partition across column headers.
4. `aggfunc`: Aggregation function (`"sum"`, `"mean"`, `np.median`, list, or dict).
5. `fill_value`: Value replacing empty coordinate cells (e.g., `0.0` if no sales occurred).
6. `margins`: Boolean (`True`/`False`) to compute row and column marginal totals (grand totals).
7. `margins_name`: Custom label for the marginal totals (defaults to `"All"`).
"""))

    cells.append(('code', """# Pivot Table with Custom Aggregation, Fill Values, and Margins
pivot_detailed = pd.pivot_table(
    df,
    values="profit",
    index="customer_segment",
    columns="product_category",
    aggfunc="mean",
    fill_value=0.0,
    margins=True,
    margins_name="Overall Average"
).round(2)

print("Average Profit per Order ($) by Segment and Category (with Margins):")
display(pivot_detailed.map("${:,.2f}".format))
"""))

    # Section 43: Multiple Aggregations in Pivot Table
    cells.append(('markdown', """---
## 📊 43. Multi-Metric & Multi-Function Pivot Tables

We can pass lists to both `values` and `aggfunc` to generate dense, multi-level analytical reports:
"""))

    cells.append(('code', """# Multi-Metric Pivot Table: Sum & Mean for Revenue & Profit
pivot_multi = pd.pivot_table(
    df,
    values=["revenue", "profit"],
    index="region",
    columns="customer_segment",
    aggfunc={"revenue": "sum", "profit": "mean"}
).round(2)

print("Multi-Metric Cross-Tabulation (Revenue Sum & Profit Mean):")
display(pivot_multi)
"""))

    # Section 44: Margins
    cells.append(('markdown', """---
## 🏁 44. Margins: Subtotals & Grand Totals in Executive Reporting

When presenting tabular summaries to executive management, omitting row and column totals forces readers to manually calculate sums. Setting `margins=True` automatically injects valid aggregate totals:
"""))

    cells.append(('code', """# Executive Sales Volume Matrix with Grand Totals
vol_pivot = pd.pivot_table(
    df,
    values="quantity",
    index="region",
    columns="product_category",
    aggfunc="sum",
    margins=True,
    margins_name="Total Units Sold"
)

display(vol_pivot.map("{:,}".format))
"""))

    # Section 45: Pivot Table vs GroupBy
    cells.append(('markdown', """---
## 🥊 45. GroupBy vs. Pivot Table: When to Use Which?

```text
┌──────────────────────────────────────────────────────────────┐
│ GROUPBY                                                      │
│ - Long / Narrow layout (tidy data).                         │
│ - Ideal for programmatic data pipelines and transformations. │
│ - Powers Seaborn, Plotly, machine learning features.         │
├──────────────────────────────────────────────────────────────┤
│ PIVOT TABLE                                                  │
│ - Wide / 2D Matrix layout.                                   │
│ - Ideal for human executive reporting and dashboards.        │
│ - Naturally displays relationships between two categories.   │
└──────────────────────────────────────────────────────────────┘
```
"""))

    cells.append(('code', """# Demonstrating Equivalence between GroupBy + unstack() and Pivot Table
# 1. GroupBy + unstack
grp_unstack = df.groupby(["region", "product_category"])["revenue"].sum().unstack()

# 2. Pivot Table
piv_table = pd.pivot_table(df, values="revenue", index="region", columns="product_category", aggfunc="sum")

print("Are GroupBy.unstack() and pd.pivot_table() mathematically identical?")
print("Result Match:", grp_unstack.round(2).equals(piv_table.round(2)))
"""))

    # Section 46: Crosstab
    cells.append(('markdown', """---
## 📊 46. Cross-Tabulation with `pd.crosstab()`

While `pd.pivot_table()` aggregates continuous numerical metrics, **`pd.crosstab()`** is specifically tailored for **contingency tables (frequency distributions of categorical pairs)**:

```python
pd.crosstab(df["region"], df["customer_segment"])
```
"""))

    cells.append(('code', """# Frequency Distribution of Orders: Region x Customer Segment
ct_freq = pd.crosstab(
    df["region"],
    df["customer_segment"],
    margins=True,
    margins_name="Total Orders"
)

print("Order Frequency Matrix (Count of Transactions):")
display(ct_freq)
"""))

    # Section 47: Crosstab Normalization
    cells.append(('markdown', """---
## 🌐 47. Crosstab Normalization: Percentages by Row, Column, or Table

Raw frequency counts can be misleading when sample sizes vary widely across categories. Normalization reveals true structural distributions:

- **`normalize="index"`** (Row Percentages): What is the customer segment mix *inside each individual region*? (Rows sum to 100%).
- **`normalize="columns"`** (Column Percentages): Where do Corporate customers live geographically? (Columns sum to 100%).
- **`normalize="all"`** (Table Percentages): What percentage of the global enterprise volume does each cell represent? (Entire grid sums to 100%).
"""))

    cells.append(('code', """# 1. Row Normalization: Segment composition per region
ct_row_pct = pd.crosstab(
    df["region"],
    df["customer_segment"],
    normalize="index"
) * 100

print("1. Regional Customer Composition (Rows sum to 100%):")
display(ct_row_pct.map("{:.2f}%".format))

# 2. Column Normalization: Geographic distribution of each segment
ct_col_pct = pd.crosstab(
    df["region"],
    df["customer_segment"],
    normalize="columns"
) * 100

print("\\n2. Geographic Distribution of Each Segment (Columns sum to 100%):")
display(ct_col_pct.map("{:.2f}%".format))
"""))

    # Section 48: Grouped Percentages
    cells.append(('markdown', """---
## 🍰 48. Grouped Percentages & Denominator Selection

> [!IMPORTANT]
> **The Denominator Principle**:
> Before stating *"Category X represents 35%"*, ask:
> - *35% of what?*
> - Regional revenue? Global revenue? Quarterly sales?
>
> Choosing the wrong denominator is one of the most common executive reporting errors!
"""))

    cells.append(('code', """# Regional Market Share by Product Category
reg_cat_rev = df.groupby(["region", "product_category"])["revenue"].sum().reset_index()

# Attach Regional Total Revenue using transform
reg_cat_rev["region_total"] = reg_cat_rev.groupby("region")["revenue"].transform("sum")

# Calculate Share of Regional Market
reg_cat_rev["regional_share_pct"] = (
    (reg_cat_rev["revenue"] / reg_cat_rev["region_total"]) * 100
).round(2)

print("Category Contribution to Regional Revenue:")
display(reg_cat_rev.head(8))
"""))

    # Section 49: Top-N Within Group
    cells.append(('markdown', """---
## 🥇 49. The Production Top-N Pattern: Top 3 Products in Every Region

How do you find the **Top 3 revenue-generating products within each individual region**?

### The Step-by-Step Production Pattern:
1. Aggregate revenue at the `["region", "product"]` level.
2. Sort the aggregated results by `["region", "revenue"]` with region ascending and revenue descending.
3. Group by `region` and apply `.head(3)` or `.rank()` to pick the top 3 items per group.
"""))

    cells.append(('code', """# Step-by-step Top-N Implementation
# 1. Aggregate
prod_reg_rev = (
    df.groupby(["region", "product"], as_index=False)["revenue"]
      .sum()
)

# 2. Sort descending within each region
prod_reg_sorted = prod_reg_rev.sort_values(by=["region", "revenue"], ascending=[True, False])

# 3. Pick top 3 products per region
top3_per_region = prod_reg_sorted.groupby("region").head(3).reset_index(drop=True)

# Format
top3_per_region["Revenue ($)"] = top3_per_region["revenue"].map("${:,.2f}".format)

print("Top 3 Revenue Products in Each Geographic Region:")
display(top3_per_region[["region", "product", "Revenue ($)"]])
"""))

    # Section 50: Grouped Business Analysis Workflow
    cells.append(('markdown', """---
## 🧭 50. The 8-Stage Grouped Business Analysis Workflow

To guarantee rigorous analytical rigor, follow this standardized workflow:

```text
1. BUSINESS QUESTION       ──► Define the commercial objective and strategic decision.
            │
            ▼
2. METRIC FORMULATION      ──► Specify exact numerator, denominator, and units.
            │
            ▼
3. POPULATION FILTERING    ──► Remove out-of-scope records (e.g., cancelled orders).
            │
            ▼
4. DIMENSION SELECTION     ──► Choose grouping keys (primary, secondary hierarchies).
            │
            ▼
5. AGGREGATION METHOD      ──► Choose agg(), transform(), pivot_table(), or crosstab().
            │
            ▼
6. SANITY VALIDATION       ──► Check boundary conditions, row counts, and null handling.
            │
            ▼
7. SORTING & RANKING       ──► Order by impact and highlight leaders/laggards.
            │
            ▼
8. EXECUTIVE INTERPRETATION ──► Translate statistical deltas into commercial strategy.
```
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 04 loaded successfully with {len(get_cells())} cells.")
