"""
part01_foundations_dataset_basic_groupby.py - Week 6 Day 39
Sections 1-11: Objectives, Philosophy, Big Picture, Split-Apply-Combine, 32k Dataset,
Data Dictionary, First GroupBy, Sum, Mean, Basic Aggregations, Count vs Size.
"""

def get_cells():
    cells = []

    # Title and Metadata
    cells.append(('markdown', """# 📊 Week 6 — Day 39: Pandas GroupBy, Aggregation, Split-Apply-Combine, Transform, Filter, Pivot Tables & Crosstab
### Phase 4: Data Analysis with Python | 26-Week Data Science & AI Roadmap

---

## 🧭 Day 39 Learning Roadmap & Prerequisites
Welcome to **Day 39**! In Days 34–36, you mastered high-performance NumPy array computation. In Day 37, you learned Pandas foundations (Series, DataFrames, indexing, filtering, file I/O). In Day 38, you mastered data cleaning, imputation, anomaly handling, and data quality validation.

Now that our data is clean, consistent, and structured, we unlock the core superpower of modern data science: **Group-Based Analysis**.

```text
========================================================================================
                                DAY 39 LEARNING JOURNEY
========================================================================================
  [Day 38: Clean Data]
           │
           ▼
  1. SPLIT-APPLY-COMBINE ──► GroupBy objects, lazy evaluation, group keys
           │
           ▼
  2. AGGREGATE METRICS   ──► sum, mean, median, min, max, count vs size, nunique, agg()
           │
           ▼
  3. MULTI-LEVEL SLICING ──► Multi-column groups, MultiIndex hierarchy, as_index, sorting
           │
           ▼
  4. BUSINESS KPIS       ──► Named aggregation, custom functions, weighted profit margins
           │
           ▼
  5. FILTER & TRANSFORM  ──► Group-level filters, transform() row alignment, deviations, Z-scores
           │
           ▼
  6. GROUP WINDOWING     ──► shift, cumsum, cumcount, diff within business entities
           │
           ▼
  7. CROSS-TABULATION    ──► Pivot tables, Multi-aggregations, margins, pd.crosstab, normalize
           │
           ▼
  8. MASTER ANALYTICS    ──► Reusable business engine, 60 exercises, 30 debugging cases, exam
========================================================================================
```

---

## 🎯 1. Day 39 Learning Objectives

By completing this hands-on laboratory, you will master:
1. **The Split-Apply-Combine Paradigm**: Internalize the conceptual architecture driving analytical grouping across Pandas, SQL, Spark, and R.
2. **GroupBy Object Mechanics**: Understand lazy evaluation, dictionary group mapping, memory footprint, and how `.groupby()` differs from immediate execution.
3. **Basic & Advanced Aggregations**: Compute summary statistics (`sum`, `mean`, `median`, `min`, `max`, `std`, `var`, `nunique`) and deeply master the critical difference between `count()` (non-null entries) and `size()` (total row count).
4. **Hierarchical Indexing (MultiIndex)**: Manipulate, slice, sort, and flatten multi-level row and column indices; master `as_index=False` and `reset_index()`.
5. **Flexible Aggregation with `agg()` & Named Aggregations**: Apply multiple functions across multiple columns simultaneously while generating clean, professional column headers.
6. **Weighted Business KPIs**: Correctly compute ratio-of-totals metrics (e.g., weighted profit margins, average order values) rather than falling into the statistical trap of taking an unweighted average of ratios.
7. **Group-Level Filtering (`filter()`)**: Prune entire partitions of data based on aggregate criteria (e.g., regions exceeding \$1M revenue) rather than filtering row-by-row.
8. **Row-Preserving Transformations (`transform()`)**: Project group-level statistics back to individual rows without altering the DataFrame shape; compute regional deviations, percentage contribution to group totals, and group-level Z-score standardizations.
9. **Sequential & Windowed Group Operations**: Compute `shift()`, `diff()`, `cumsum()`, and `cumcount()` partitioned by customer, salesperson, and region for customer lifecycle analysis.
10. **Pivot Tables & Cross-Tabulations**: Construct multi-dimensional business scorecards with `pd.pivot_table()` and frequency heatmaps with `pd.crosstab()`, leveraging normalization modes (`index`, `columns`, `all`) and marginal subtotals.
11. **Top-N Within-Group Analysis**: Implement robust, production-grade patterns to extract the top-N performing items within each group without fragile hacks.
12. **End-to-End Enterprise Analytics**: Build a reusable Python Analytics Engine and solve comprehensive real-world e-commerce case studies.
"""))

    cells.append(('markdown', """---
## 💡 2. The Universal Teaching Philosophy

Every analytical technique in this master laboratory is structured around this 10-step pedagogical framework:

```text
Concept ──► Why It Matters ──► Mental Model ──► Syntax ──► Small Example ──► Real-World Case ──► Practice ──► Solution ──► Common Pitfalls ──► Professional Insight
```

> **Analytical North Star**: Avoid memorizing syntax in isolation. Always ask:
> *What analytical or business question does this operation answer, what is the appropriate population and denominator, and what would go wrong if calculated naively?*
"""))

    cells.append(('markdown', """---
## 🗺️ 3. Start with the Big Picture: The Analytical Progression

In data science, your data flows through distinct analytical stages:

```text
  Raw Data
     │
     ▼  [Day 38]
  Clean DataFrame
     │
     ▼  [Day 37]
  Filtering & Subsetting (e.g., active orders only)
     │
     ▼  [Day 39]
  Grouping (Split along business dimensions: Region, Category, Customer Segment)
     │
     ▼
  Aggregation & Transformation (Apply mathematical summaries or broadcast stats)
     │
     ▼
  Comparison & Multi-Dimensional Cross-Tabulation (Pivot, Crosstab, Top-N)
     │
     ▼
  Actionable Business Insights & Strategic Decision Making
```

Without grouping, you are limited to global summaries (e.g., "Company revenue is \$10M"). Grouping unlocks **comparative business intelligence**:
- Which customer segment has the highest retention and margin?
- Which salesperson drives volume versus which drives profitability?
- Are return rates concentrated in specific product categories?
"""))

    cells.append(('markdown', """---
## 🧩 4. The Split-Apply-Combine Mental Model

The **Split-Apply-Combine** strategy, formalized by Hadley Wickham, is the foundational pattern of all group-based data processing.

```text
┌─────────────────────────────────────────────────────────────┐
│                    ORIGINAL DATAFRAME                       │
│  City       Revenue                                         │
│  Lahore     100                                             │
│  Lahore     150                                             │
│  Karachi    200                                             │
│  Karachi    120                                             │
│  Islamabad  180                                             │
└─────────────────────────────────────────────────────────────┘
                               │
                       1. SPLIT (by City)
                               ▼
  ┌─────────────────┐  ┌──────────────────┐  ┌────────────────┐
  │ Lahore: [100,150]│  │ Karachi: [200,120]│  │ Islamabad: [180]│
  └─────────────────┘  └──────────────────┘  └────────────────┘
                               │
                      2. APPLY (e.g., sum())
                               ▼
  ┌─────────────────┐  ┌──────────────────┐  ┌────────────────┐
  │ Lahore: 250     │  │ Karachi: 320     │  │ Islamabad: 180 │
  └─────────────────┘  └──────────────────┘  └────────────────┘
                               │
                      3. COMBINE (to DataFrame/Series)
                               ▼
  ┌───────────────────────────────────────────────────────────┐
  │ City       Revenue (sum)                                  │
  │ Islamabad  180                                            │
  │ Karachi    320                                            │
  │ Lahore     250                                            │
  └───────────────────────────────────────────────────────────┘
```

1. **SPLIT**: The dataset is divided into distinct subsets based on the unique values of one or more grouping keys.
2. **APPLY**: A function is applied independently to each subset. This can be:
   - **Aggregation**: Computes a single scalar summary per group (e.g., `sum()`, `mean()`, `count()`).
   - **Transformation**: Computes group-dependent values broadcast back to the original row shape (e.g., `z-score`, `% of group total`).
   - **Filtration**: Evaluates a group boolean condition, retaining or discarding entire groups.
3. **COMBINE**: The intermediate outputs are assembled into a new unified Pandas data structure.
"""))

    # Section 5: Generate 32,000+ Row Dataset
    cells.append(('markdown', """---
## 🏢 5. Generating a Realistic Enterprise Business Dataset (32,000+ Transactions)

To ensure production relevance, we generate an enterprise retail transaction dataset with **32,500 records** spanning 20 columns. It incorporates realistic real-world dynamics:
- Multiple geographical hierarchies (`region` $\to$ `city`).
- Product taxonomy (`product_category` $\to$ `product`).
- Customer segments (`Corporate`, `Small Business`, `Consumer`, `VIP`).
- Repeated customers and salespeople.
- Temporal patterns across a full fiscal year.
- Non-trivial pricing, volume, discounting, cost structures, and margins.
- Order statuses (`Completed`, `Pending`, `Shipped`, `Cancelled`, `Refunded`).
- Realistic missingness in `customer_rating` (~12% nulls, representing unrated transactions).
"""))

    cells.append(('code', """# Setup Environment & Generate Enterprise Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime

# Fix random seed for exact reproducibility
SEED = 42
rng = np.random.default_rng(SEED)

N_ROWS = 32_500

# Geographic Hierarchy
regions_cities = {
    "North": ["Islamabad", "Rawalpindi", "Peshawar", "Abbottabad"],
    "South": ["Karachi", "Hyderabad", "Sukkur", "Gwadar"],
    "Central": ["Lahore", "Faisalabad", "Multan", "Sialkot"],
    "West": ["Quetta", "Turbat", "Khuzdar", "Chaman"]
}

# Product Hierarchy & Unit Economics (Base Price, Base Cost)
catalog = {
    "Electronics": {
        "Pro Laptop 15in": (1200.0, 850.0),
        "Wireless Earbuds": (95.0, 45.0),
        "Smart Watch Gen 4": (250.0, 160.0),
        "4K Monitor 27in": (380.0, 260.0),
        "Mechanical Keyboard": (110.0, 65.0)
    },
    "Office Supplies": {
        "Ergonomic Chair": (320.0, 200.0),
        "Standing Desk Converter": (210.0, 130.0),
        "Laser Printer Toner": (75.0, 35.0),
        "Heavy Duty Shredder": (140.0, 90.0),
        "Executive Notebook Set": (35.0, 15.0)
    },
    "Furniture": {
        "Executive Oak Desk": (850.0, 520.0),
        "Conference Table": (1150.0, 750.0),
        "Bookshelf Unit": (280.0, 170.0),
        "Filing Cabinet 3-Tier": (190.0, 120.0),
        "Task Stool": (130.0, 80.0)
    },
    "Software & Cloud": {
        "Annual CRM License": (600.0, 120.0),
        "Cloud Storage 2TB": (120.0, 25.0),
        "Security Suite Pro": (180.0, 40.0),
        "BI Analytics Seat": (450.0, 90.0),
        "DevOps Cloud Runner": (300.0, 60.0)
    }
}

# Sales Team & Customer Segments
salespeople = [
    "Amina Khan", "Bilal Tariq", "Danish Ali", "Fatima Noor",
    "Hamza Shah", "Iqra Rasheed", "Kashif Mehmood", "Mariam Zafar",
    "Nabeel Javed", "Sana Yousaf"
]

customer_segments = ["Consumer", "Corporate", "Small Business", "VIP"]
segment_weights = [0.40, 0.30, 0.22, 0.08]

payment_methods = ["Credit Card", "Bank Transfer", "Corporate Invoice", "Debit Card", "Cash on Delivery"]
order_statuses = ["Completed", "Shipped", "Pending", "Cancelled", "Refunded"]
status_weights = [0.72, 0.12, 0.06, 0.06, 0.04]

# Generate transactions
regions_list = list(regions_cities.keys())
sampled_regions = rng.choice(regions_list, size=N_ROWS, p=[0.28, 0.35, 0.27, 0.10])

cities = [rng.choice(regions_cities[r]) for r in sampled_regions]

# Dates over 365 days
base_date = datetime.date(2025, 1, 1)
day_offsets = rng.integers(0, 365, size=N_ROWS)
dates = [base_date + datetime.timedelta(days=int(d)) for d in day_offsets]

# Customer IDs (repeated pool of 3,500 distinct customers)
n_customers = 3500
customer_pool = [f"CUST-{i:05d}" for i in range(1, n_customers + 1)]
sampled_customers = rng.choice(customer_pool, size=N_ROWS)

# Customer Segments
sampled_segments = rng.choice(customer_segments, size=N_ROWS, p=segment_weights)

# Demographic simulation
genders = rng.choice(["Female", "Male"], size=N_ROWS, p=[0.48, 0.52])
ages = rng.integers(21, 68, size=N_ROWS)

# Salespeople
sampled_sales = rng.choice(salespeople, size=N_ROWS)

# Product & Economics
categories_list = list(catalog.keys())
sampled_cats = rng.choice(categories_list, size=N_ROWS, p=[0.35, 0.25, 0.18, 0.22])

sampled_products = []
unit_prices = []
unit_costs = []

for cat in sampled_cats:
    prod_name = rng.choice(list(catalog[cat].keys()))
    price, cost = catalog[cat][prod_name]
    # Add slight random price fluctuation (+/- 5%)
    fluctuation = rng.uniform(0.95, 1.05)
    unit_prices.append(round(price * fluctuation, 2))
    unit_costs.append(round(cost * fluctuation, 2))
    sampled_products.append(prod_name)

# Quantities & Discounts
# Corporate/VIP buy larger volumes; Consumers buy 1-3
quantities = []
for seg in sampled_segments:
    if seg in ["Corporate", "VIP"]:
        quantities.append(int(rng.integers(2, 12)))
    elif seg == "Small Business":
        quantities.append(int(rng.integers(1, 6)))
    else:
        quantities.append(int(rng.integers(1, 4)))

discounts = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], size=N_ROWS, p=[0.45, 0.20, 0.15, 0.10, 0.06, 0.04])

# Financials
quantities = np.array(quantities)
unit_prices = np.array(unit_prices)
unit_costs = np.array(unit_costs)
discounts = np.array(discounts)

gross_revenue = quantities * unit_prices
revenue = np.round(gross_revenue * (1.0 - discounts), 2)
cost = np.round(quantities * unit_costs, 2)
profit = np.round(revenue - cost, 2)

# Operational
sampled_payments = rng.choice(payment_methods, size=N_ROWS, p=[0.35, 0.22, 0.20, 0.15, 0.08])
sampled_status = rng.choice(order_statuses, size=N_ROWS, p=status_weights)

# Customer rating: 1 to 5, with ~12% nulls (representing customers who didn't submit a review)
ratings_raw = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0, np.nan], size=N_ROWS, p=[0.05, 0.07, 0.18, 0.32, 0.26, 0.12])

# Build DataFrame
df = pd.DataFrame({
    "transaction_id": [f"TXN-{100000 + i}" for i in range(N_ROWS)],
    "customer_id": sampled_customers,
    "date": pd.to_datetime(dates),
    "region": sampled_regions,
    "city": cities,
    "salesperson": sampled_sales,
    "product_category": sampled_cats,
    "product": sampled_products,
    "customer_segment": sampled_segments,
    "gender": genders,
    "age": ages,
    "unit_price": unit_prices,
    "quantity": quantities,
    "discount": discounts,
    "revenue": revenue,
    "cost": cost,
    "profit": profit,
    "payment_method": sampled_payments,
    "order_status": sampled_status,
    "customer_rating": ratings_raw
})

print(f"Generated Enterprise Dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Total Revenue Generated : ${df['revenue'].sum():,.2f}")
print(f"Total Profit Generated  : ${df['profit'].sum():,.2f}")
df.head(5)
"""))

    # Section 6: Dataset Documentation & Data Dictionary
    cells.append(('markdown', """---
## 📖 6. Dataset Documentation & Data Dictionary

Before performing any grouping or aggregation, an analyst must classify the columns into their structural roles:

| Column Name | Analytical Role | Data Type | Description |
| :--- | :--- | :--- | :--- |
| `transaction_id` | **Identifier** | `object` | Unique alphanumeric key per transaction record |
| `customer_id` | **Identifier** | `object` | Customer business key (enables repeat purchase analysis) |
| `date` | **Temporal Dimension** | `datetime64[ns]` | Transaction timestamp (enables trend and lag analysis) |
| `region` | **Categorical Dimension** | `object` | Geographic territory (`North`, `South`, `Central`, `West`) |
| `city` | **Categorical Dimension** | `object` | Specific metropolitan area nested within region |
| `salesperson` | **Categorical Dimension** | `object` | Assigned account manager / representative |
| `product_category` | **Categorical Dimension** | `object` | Product department (`Electronics`, `Office Supplies`, etc.) |
| `product` | **Categorical Dimension** | `object` | Specific SKU name nested within category |
| `customer_segment` | **Categorical Dimension** | `object` | Customer tier (`Consumer`, `Corporate`, `Small Business`, `VIP`) |
| `gender` | **Demographic Dimension** | `object` | Customer gender (`Female`, `Male`) |
| `age` | **Demographic Measure** | `int64` | Customer age in years |
| `unit_price` | **Financial Measure** | `float64` | List price per unit before discounts (\$) |
| `quantity` | **Volume Measure** | `int64` | Number of units purchased in transaction |
| `discount` | **Financial Measure** | `float64` | Promotional discount percentage (e.g., 0.10 for 10%) |
| `revenue` | **Financial Measure** | `float64` | Net billed revenue after discount: $P \times Q \times (1 - D)$ |
| `cost` | **Financial Measure** | `float64` | Total cost of goods sold (COGS): $C \times Q$ |
| `profit` | **Financial Measure** | `float64` | Net transaction profit: $\text{revenue} - \text{cost}$ |
| `payment_method` | **Operational Dimension** | `object` | Settlement channel (`Credit Card`, `Corporate Invoice`, etc.) |
| `order_status` | **Operational Dimension** | `object` | Fulfillment state (`Completed`, `Pending`, `Cancelled`, etc.) |
| `customer_rating` | **Quality Measure** | `float64` | Customer satisfaction rating (1.0 to 5.0, contains nulls) |

### Dimensions vs. Measures
- **Dimensions**: Attributes that partition data into business categories (e.g., `region`, `product_category`, `customer_segment`). Dimensions appear in the `.groupby(...)` call or the `index`/`columns` parameters of a pivot table.
- **Measures (Facts)**: Numerical quantities that can be mathematically aggregated (e.g., `revenue`, `profit`, `quantity`). Measures are passed to aggregation functions like `.sum()`, `.mean()`, or `.agg()`.
"""))

    # Section 7: First GroupBy
    cells.append(('markdown', """---
## 🔍 7. Your First GroupBy: Inspection & Lazy Evaluation

When you call `df.groupby("region")`, Pandas does **not** immediately compute anything or return a new DataFrame. Instead, it constructs a **`DataFrameGroupBy` object**.

### Why is GroupBy Lazy?
Grouping is computationally lazy because Pandas decouples the **partitioning recipe** from the **execution function**. You might want to compute a sum, an average, a custom transformation, or a filter. GroupBy simply builds the internal group index mappings and waits for your instruction.
"""))

    cells.append(('code', """# Inspecting the GroupBy Object
grouped = df.groupby("region")

print("Object Type :", type(grouped))
print("Number of Groups:", grouped.ngroups)
print("\\nGroup Names & Sizes:")
print(grouped.size())

# Inspect the internal index mappings (row indices belonging to each group)
print("\\nFirst 3 row indices for each group:")
for name, indices in grouped.groups.items():
    print(f"  Region '{name}': {indices[:3].tolist()} ... ({len(indices):,} total rows)")
"""))

    cells.append(('code', """# Extracting a single group as a concrete DataFrame with .get_group()
west_df = grouped.get_group("West")
print(f"Subset for 'West' Region: {west_df.shape}")
west_df[["transaction_id", "city", "product", "revenue", "profit"]].head(4)
"""))

    # Section 8: GroupBy + Sum
    cells.append(('markdown', """---
## ➕ 8. GroupBy + Sum: Step-by-Step Execution

When we combine the GroupBy object with column selection and `.sum()`, the full Split-Apply-Combine cycle executes:

```python
df.groupby("region")["revenue"].sum()
```

1. **Split**: Rows are partitioned by `region` (`Central`, `North`, `South`, `West`).
2. **Select Column**: For each partition, only the `revenue` Series is targeted.
3. **Apply**: The vector `.sum()` reduction is executed independently on each partition.
4. **Combine**: The scalar sum from each region is compiled into a single Pandas Series where the group keys become the index.
"""))

    cells.append(('code', """# Total Revenue by Region
regional_revenue = df.groupby("region")["revenue"].sum()
print("Series Result (Region is Index):")
display(regional_revenue)

# Format nicely for reporting
print("\\nFormatted Business Summary:")
for reg, rev in regional_revenue.items():
    print(f"  Region {reg:<8}: ${rev:>12,.2f}")
"""))

    # Section 9: GroupBy + Mean (Total vs Average Transaction)
    cells.append(('markdown', """---
## ⚖️ 9. GroupBy + Mean: Total Volume vs. Average Transaction Size

> [!IMPORTANT]
> **Total Revenue vs. Average Order Value (AOV)**:
> - **Total Revenue (`.sum()`)** answers: *"Which region brought in the most gross dollars?"* (Driven by both transaction volume and deal size).
> - **Average Revenue (`.mean()`)** answers: *"What is the typical basket size per transaction?"* (Driven by pricing and purchasing power).
>
> A region with high transaction count can easily generate the largest total revenue even if its average transaction value is the lowest!
"""))

    cells.append(('code', """# Comparing Total Revenue vs. Average Transaction Revenue
comp_df = pd.DataFrame({
    "Total Revenue ($)": df.groupby("region")["revenue"].sum(),
    "Average Transaction ($)": df.groupby("region")["revenue"].mean(),
    "Transaction Count": df.groupby("region")["revenue"].size()
})

comp_df["Total Revenue ($)"] = comp_df["Total Revenue ($)"].map("${:,.2f}".format)
comp_df["Average Transaction ($)"] = comp_df["Average Transaction ($)"].map("${:,.2f}".format)
comp_df["Transaction Count"] = comp_df["Transaction Count"].map("{:,}".format)

display(comp_df)
"""))

    # Section 10: Basic Aggregations
    cells.append(('markdown', """---
## 🧮 10. The Essential Suite of Basic Aggregations

Pandas provides built-in, highly optimized C/Cython aggregation methods. Each answers a distinct business question:

| Aggregation | Statistical Meaning | Practical Business Question |
| :--- | :--- | :--- |
| `sum()` | Sum of elements | What was the total gross revenue earned? |
| `mean()` | Arithmetic average | What is the average order basket size? |
| `median()` | 50th percentile (robust to outliers) | What is the typical customer age or order value? |
| `min()` | Minimum value | What was the smallest discounted order? |
| `max()` | Maximum value | What was our single largest enterprise deal? |
| `count()` | Number of **non-null** values | How many valid customer satisfaction reviews were submitted? |
| `size()` | Total number of **rows** | How many total transactions were processed (nulls included)? |
| `std()` | Standard deviation | How volatile/variable are transaction sizes across categories? |
| `var()` | Variance | What is the dispersion of profit across sales reps? |
| `nunique()` | Distinct non-null count | How many unique customers transacted in each region? |
"""))

    cells.append(('code', """# Practical Demonstrations of Each Basic Aggregation

print("1. sum() -> Total Units Sold by Category:")
display(df.groupby("product_category")["quantity"].sum())

print("\\n2. median() -> Median Customer Age by Segment (resilient to skew):")
display(df.groupby("customer_segment")["age"].median())

print("\\n3. min() & max() -> Smallest and Largest Single Transaction Revenue:")
display(df.groupby("region")["revenue"].agg([("Min Deal ($)", "min"), ("Max Deal ($)", "max")]))

print("\\n4. std() -> Standard Deviation of Revenue (Volatility):")
display(df.groupby("product_category")["revenue"].std().round(2))

print("\\n5. nunique() -> Unique Active Customers by Region:")
display(df.groupby("region")["customer_id"].nunique())
"""))

    # Section 11: Count vs Size
    cells.append(('markdown', """---
## ⚠️ 11. The Critical Distinction: `count()` vs. `size()`

One of the most frequent sources of data analysis bugs in industry is confusing `.count()` with `.size()`:

```text
┌────────────────────────────────────────────────────────────────────────┐
│ .size()  ──► Returns TOTAL ROW COUNT in the group, including nulls.   │
│ .count() ──► Returns COUNT OF NON-NULL VALUES in the specified column.│
└────────────────────────────────────────────────────────────────────────┘
```

If a column contains missing values (such as `customer_rating`), `.count()` reflects the number of submitted ratings, while `.size()` reflects total transactions.
"""))

    cells.append(('code', """# Count vs. Size in Action with customer_rating
rating_comp = pd.DataFrame({
    "Total Orders (size)": df.groupby("region").size(),
    "Rated Orders (count)": df.groupby("region")["customer_rating"].count(),
    "Missing Reviews": df.groupby("region").size() - df.groupby("region")["customer_rating"].count()
})

rating_comp["Review Submission Rate"] = (
    (rating_comp["Rated Orders (count)"] / rating_comp["Total Orders (size)"]) * 100
).map("{:.2f}%".format)

display(rating_comp)

print("Key Takeaway: If you need transaction volume, use .size() or count a non-nullable primary key!")
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 01 loaded successfully with {len(get_cells())} cells.")
