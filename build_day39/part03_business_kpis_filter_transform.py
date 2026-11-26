"""
part03_business_kpis_filter_transform.py - Week 6 Day 39
Sections 23-34: Business KPIs, Profit Margin (Weighted vs Unweighted), 8 Business Questions,
Row Filtering vs Group Filtering, filter() Method, Group Filtering Case Study,
transform() Mechanics, Transform Mean, Group Deviation, Group Percentage,
Within-Group Standardization (Z-score), and Within-Group Ranking.
"""

def get_cells():
    cells = []

    # Section 23: Business KPIs with GroupBy
    cells.append(('markdown', """---
## 🎯 23. Engineering Business KPIs with GroupBy

In commercial analytics, executive decisions are guided by **Key Performance Indicators (KPIs)**.
Let us construct a comprehensive KPI scorecard across customer segments:

1. **Total Revenue (\$)**: Gross top-line sales volume.
2. **Total Profit (\$)**: Gross bottom-line earnings after product costs.
3. **Average Order Value (AOV) (\$)**: Typical spending per transaction ($\text{Total Revenue} / \text{Order Count}$).
4. **Order Volume**: Total transactions processed.
5. **Unique Customer Count**: Number of distinct buyers reached.
6. **Average Order Volume per Customer**: Purchasing frequency ($\text{Order Volume} / \text{Unique Customers}$).
7. **Average Discount Given (%)**: Promotional discount level applied.
8. **Average Customer Satisfaction (CSAT)**: Mean of non-null ratings.
"""))

    cells.append(('code', """# Calculating Comprehensive Customer Segment KPIs
seg_kpis = df.groupby("customer_segment").agg(
    total_revenue=("revenue", "sum"),
    total_profit=("profit", "sum"),
    total_orders=("transaction_id", "count"),
    unique_customers=("customer_id", "nunique"),
    avg_discount=("discount", "mean"),
    avg_satisfaction=("customer_rating", "mean")
).reset_index()

# Derive compound business metrics
seg_kpis["aov"] = seg_kpis["total_revenue"] / seg_kpis["total_orders"]
seg_kpis["orders_per_customer"] = seg_kpis["total_orders"] / seg_kpis["unique_customers"]
seg_kpis["profit_margin_pct"] = (seg_kpis["total_profit"] / seg_kpis["total_revenue"]) * 100

# Format for Presentation
display_kpis = seg_kpis.copy()
display_kpis["total_revenue"] = display_kpis["total_revenue"].map("${:,.2f}".format)
display_kpis["total_profit"] = display_kpis["total_profit"].map("${:,.2f}".format)
display_kpis["aov"] = display_kpis["aov"].map("${:,.2f}".format)
display_kpis["avg_discount"] = (display_kpis["avg_discount"] * 100).map("{:.2f}%".format)
display_kpis["profit_margin_pct"] = display_kpis["profit_margin_pct"].map("{:.2f}%".format)
display_kpis["avg_satisfaction"] = display_kpis["avg_satisfaction"].map("{:.2f} / 5.0".format)
display_kpis["orders_per_customer"] = display_kpis["orders_per_customer"].map("{:.2f}".format)

print("Executive KPI Scorecard by Customer Segment:")
display(display_kpis[[
    "customer_segment", "total_revenue", "total_profit", "profit_margin_pct",
    "total_orders", "aov", "unique_customers", "orders_per_customer", "avg_satisfaction"
]])
"""))

    # Section 24: Profit Margin
    cells.append(('markdown', """---
## 🚨 24. Profit Margin: The Danger of the "Average of Ratios"

> [!CAUTION]
> **Severe Statistical Trap**: Never calculate group profit margin as `df.groupby("category")["margin"].mean()`.
>
> An unweighted arithmetic mean of ratios assigns equal weight to a \$10 transaction with an 80% margin and a \$1,000,000 transaction with a 5% margin!
>
> **The Mathematically Correct Formula**:
> $$\text{Group Profit Margin} = \frac{\sum \text{Profit}}{\sum \text{Revenue}}$$
"""))

    cells.append(('code', """# Demonstrating the Statistical Discrepancy
df_calc = df.copy()
df_calc["row_margin"] = df_calc["profit"] / df_calc["revenue"]

# 1. Unweighted Arithmetic Average (WRONG)
naive_margin = df_calc.groupby("product_category")["row_margin"].mean() * 100

# 2. Weighted True Ratio of Sums (CORRECT)
cat_grouped = df_calc.groupby("product_category")
true_margin = (cat_grouped["profit"].sum() / cat_grouped["revenue"].sum()) * 100

margin_comparison = pd.DataFrame({
    "Naive Avg Margin (%)": naive_margin.round(2),
    "True Weighted Margin (%)": true_margin.round(2),
    "Percentage Point Bias": (naive_margin - true_margin).round(2)
})

print("The Cost of Calculating Average of Ratios:")
display(margin_comparison)
"""))

    # Section 25: GroupBy Business Questions
    cells.append(('markdown', """---
## ❓ 25. Answering 8 Core Business Questions with Measured Metrics

We now resolve 8 specific commercial inquiries using structured aggregations and explicit business definitions:
"""))

    cells.append(('code', """# Answering 8 Core Inquiries

print("=" * 80)
print("1. Which region generates the most revenue?")
q1 = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
print(f"   Leader: {q1.index[0]} with ${q1.iloc[0]:,.2f} ({q1.iloc[0]/q1.sum()*100:.1f}% share)")

print("\\n2. Which region generates the most profit?")
q2 = df.groupby("region")["profit"].sum().sort_values(ascending=False)
print(f"   Leader: {q2.index[0]} with ${q2.iloc[0]:,.2f} ({q2.iloc[0]/q2.sum()*100:.1f}% share)")

print("\\n3. Which category has the highest Average Order Value (AOV)?")
q3 = df.groupby("product_category")["revenue"].mean().sort_values(ascending=False)
print(f"   Leader: {q3.index[0]} with ${q3.iloc[0]:,.2f} per transaction")

print("\\n4. Which customer segment generates the highest revenue?")
q4 = df.groupby("customer_segment")["revenue"].sum().sort_values(ascending=False)
print(f"   Leader: {q4.index[0]} with ${q4.iloc[0]:,.2f}")

print("\\n5. Which city has the largest number of unique customers?")
q5 = df.groupby("city")["customer_id"].nunique().sort_values(ascending=False)
print(f"   Leader: {q5.index[0]} with {q5.iloc[0]:,} unique buyers")

print("\\n6. Which salesperson has the highest total sales volume?")
q6 = df.groupby("salesperson")["revenue"].sum().sort_values(ascending=False)
print(f"   Top Performer: {q6.index[0]} with ${q6.iloc[0]:,.2f}")

print("\\n7. Which category has the best true profit margin?")
q7_p = df.groupby("product_category")["profit"].sum()
q7_r = df.groupby("product_category")["revenue"].sum()
q7_margin = (q7_p / q7_r * 100).sort_values(ascending=False)
print(f"   Highest Margin: {q7_margin.index[0]} at {q7_margin.iloc[0]:.2f}%")

print("\\n8. Which payment method is most commonly utilized?")
q8 = df["payment_method"].value_counts()
print(f"   Most Frequent: {q8.index[0]} with {q8.iloc[0]:,} transactions ({q8.iloc[0]/len(df)*100:.1f}%)")
print("=" * 80)
"""))

    # Section 26: GroupBy with Filtering
    cells.append(('markdown', """---
## 🔍 26. GroupBy with Filtering: Row Filtering vs. Group Filtering

There is a fundamental difference between:
1. **Filtering Rows Before Grouping** (`df[condition].groupby()`): Removes individual transactions that fail a row-level test (e.g., exclude `Cancelled` orders before totaling sales).
2. **Filtering Groups After Grouping** (`groupby().filter()`): Keeps or drops **entire groups** based on an aggregate condition evaluated across all rows in the group (e.g., retain only sales reps whose combined sales exceed \$500k).

```text
┌────────────────────────────────────────────────────────┐
│ Filter Rows ──► df[df["status"] == "Completed"]       │
│                  ↓                                     │
│                 .groupby("region")["revenue"].sum()    │
│ (Row-level: only completed orders contribute to sum)   │
├────────────────────────────────────────────────────────┤
│ Filter Groups ──► df.groupby("region")                 │
│                   .filter(lambda g: g["revenue"].sum() │
│                                     > 2_000_000)       │
│ (Group-level: retains all rows of qualifying regions)  │
└────────────────────────────────────────────────────────┘
```
"""))

    cells.append(('code', """# 1. Row Filtering Before Grouping (Only Completed Transactions)
completed_rev = (
    df[df["order_status"] == "Completed"]
    .groupby("region")["revenue"]
    .sum()
    .sort_values(ascending=False)
)
print("Revenue from Completed Orders Only:")
display(completed_rev.map("${:,.2f}".format))
"""))

    # Section 27: Filter Groups with filter()
    cells.append(('markdown', """---
## 🎯 27. Filtering Groups with `filter()`

The `.filter()` method on a GroupBy object takes a function that returns a single boolean scalar for each group.
If `True`, **all rows** belonging to that group are retained in the returned DataFrame. If `False`, the entire group is dropped.
"""))

    cells.append(('code', """# Filter Groups: Retain only salespeople who closed more than $1,800,000 in total revenue
high_volume_df = df.groupby("salesperson").filter(
    lambda grp: grp["revenue"].sum() > 1_800_000
)

print(f"Original Row Count  : {len(df):,}")
print(f"Filtered Row Count  : {len(high_volume_df):,}")
print("Salespeople Qualifying for High-Volume Tier:")
qualifying_reps = high_volume_df["salesperson"].unique()
for rep in qualifying_reps:
    total_sales = df[df["salesperson"] == rep]["revenue"].sum()
    print(f"  * {rep:<16}: ${total_sales:,.2f}")
"""))

    # Section 28: Group Filtering Case Study
    cells.append(('markdown', """---
## 🧪 28. Group Filtering Case Study: High-Quality Metropolitan Hubs

**Business Goal**: Identify and isolate cities that satisfy three strict operational standards:
1. Transaction Volume $\ge 1,500$ orders.
2. Net City Revenue $\ge \$1,000,000$.
3. Average Customer Satisfaction Rating $\ge 3.80 / 5.0$.
"""))

    cells.append(('code', """# Multi-Condition Group Filtering
def meets_metropolitan_hub_criteria(city_grp):
    vol = len(city_grp)
    rev = city_grp["revenue"].sum()
    rating = city_grp["customer_rating"].mean()
    return (vol >= 1500) and (rev >= 1_000_000) and (rating >= 3.80)

hub_df = df.groupby("city").filter(meets_metropolitan_hub_criteria)

qualified_cities = hub_df["city"].unique()
print(f"Cities Meeting High-Quality Hub Criteria ({len(qualified_cities)} of {df['city'].nunique()}):")

hub_scorecard = (
    hub_df.groupby("city").agg(
        volume=("transaction_id", "count"),
        total_revenue=("revenue", "sum"),
        avg_rating=("customer_rating", "mean")
    ).round(2)
)
hub_scorecard["total_revenue"] = hub_scorecard["total_revenue"].map("${:,.2f}".format)
display(hub_scorecard)
"""))

    # Section 29: Transform
    cells.append(('markdown', """---
## ⚡ 29. The `transform()` Method: Row-Aligned Group Operations

This is one of the most powerful and frequently misunderstood methods in Pandas.

```text
┌─────────────────────────────────────────────────────────────┐
│ .agg()       ──► Collapses each group to 1 row.             │
│                  Shape changes: (N, D) -> (K, D)            │
├─────────────────────────────────────────────────────────────┤
│ .transform() ──► Computes group statistic, but BROADCASTS   │
│                  the result back to EVERY ORIGINAL ROW.     │
│                  Shape is PRESERVED: (N, D) -> (N, D)       │
└─────────────────────────────────────────────────────────────┘
```

When you need to compare an individual record against its group baseline (e.g., *"How much did this order deviate from its regional average?"*), `transform()` is the proper tool.
"""))

    cells.append(('code', """# Comparing Shape: agg() vs transform()
agg_result = df.groupby("region")["revenue"].mean()
transform_result = df.groupby("region")["revenue"].transform("mean")

print("Original DataFrame length   :", len(df))
print("agg('mean') output length   :", len(agg_result), "  <- Collapsed (1 per region)")
print("transform('mean') length    :", len(transform_result), "<- Matches original DataFrame!")
"""))

    # Section 30: Transform with Mean
    cells.append(('markdown', """---
## 📏 30. Computing Group Baselines with `transform("mean")`

Let us attach the regional average revenue and category average revenue directly onto each transaction row:
"""))

    cells.append(('code', """# Adding Group Baselines to DataFrame
df["region_avg_revenue"] = df.groupby("region")["revenue"].transform("mean").round(2)
df["category_avg_revenue"] = df.groupby("product_category")["revenue"].transform("mean").round(2)

df[["transaction_id", "region", "product_category", "revenue", "region_avg_revenue", "category_avg_revenue"]].head(5)
"""))

    # Section 31: Group Deviation
    cells.append(('markdown', """---
## 📐 31. Group Deviation: Measuring Performance Relative to Peers

Now that the baseline is attached to every row, calculating transaction deviation is a simple vectorized subtraction:

$$\text{Regional Deviation} = \text{Revenue}_i - \overline{\text{Revenue}}_{\text{Region}}$$
"""))

    cells.append(('code', """# Calculate Group Deviation
df["revenue_deviation_from_region"] = (df["revenue"] - df["region_avg_revenue"]).round(2)

print("Orders with highest positive deviation (massive outperformers in their region):")
display(
    df[["transaction_id", "region", "product", "revenue", "region_avg_revenue", "revenue_deviation_from_region"]]
    .sort_values(by="revenue_deviation_from_region", ascending=False)
    .head(5)
)
"""))

    # Section 32: Group Percentage
    cells.append(('markdown', """---
## 🍰 32. Group Percentage: Transaction Share of Regional Revenue

What proportion of total regional revenue does this single order represent?
Using `transform("sum")`, each row receives its region's total revenue as a denominator:
"""))

    cells.append(('code', """# Calculate Transaction Share of Regional Total
df["region_total_revenue"] = df.groupby("region")["revenue"].transform("sum")
df["pct_of_regional_revenue"] = ((df["revenue"] / df["region_total_revenue"]) * 100).round(4)

print("Transaction Share of Regional Revenue:")
display(df[["transaction_id", "region", "revenue", "region_total_revenue", "pct_of_regional_revenue"]].head(5))
"""))

    # Section 33: Within-Group Standardization (Z-score)
    cells.append(('markdown', """---
## 📊 33. Within-Group Standardization: Regional Z-Scores

A \$500 order might be ordinary in an Enterprise-heavy region, but a huge outlier in a Consumer-dominated territory.
Group-relative standardization computes the **Z-score within each region**:

$$Z_i = \frac{x_i - \mu_{\text{group}}}{\sigma_{\text{group}}}$$
"""))

    cells.append(('code', """# Within-Group Z-score Standardization using transform()
def compute_zscore(s):
    return (s - s.mean()) / s.std()

df["regional_revenue_zscore"] = df.groupby("region")["revenue"].transform(compute_zscore).round(3)

print("Extreme Regional Outliers (|Z| > 3):")
regional_outliers = df[df["regional_revenue_zscore"] > 3.0]
print(f"Found {len(regional_outliers)} orders with Z > 3 relative to their regional baseline.")
display(regional_outliers[["transaction_id", "region", "product", "revenue", "regional_revenue_zscore"]].head(5))
"""))

    # Section 34: Within-Group Ranking
    cells.append(('markdown', """---
## 🏅 34. Within-Group Ranking: Leaderboards Inside Each Territory

Using `groupby().rank()`, we rank transactions or salespeople strictly **within their own region**:
- `ascending=False`: Rank 1 is the highest revenue.
- `method='dense'`: Ties receive the same rank without skipping subsequent ranks.
"""))

    cells.append(('code', """# Within-Region Transaction Ranking
df["regional_deal_rank"] = df.groupby("region")["revenue"].rank(ascending=False, method="min").astype(int)

print("Top 2 Largest Deals in Each Region:")
top_regional_deals = df[df["regional_deal_rank"] <= 2].sort_values(by=["region", "regional_deal_rank"])
display(top_regional_deals[["region", "regional_deal_rank", "transaction_id", "product", "revenue"]])
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 03 loaded successfully with {len(get_cells())} cells.")
