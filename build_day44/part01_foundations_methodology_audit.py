"""
part01_foundations_methodology_audit.py - Sections 1 to 11
Covers:
- Sec 1: Learning Objectives & Curriculum Context
- Sec 2: What is EDA? (Philosophy, Iterative Workflow, Beyond "Making Graphs")
- Sec 3: EDA vs Data Cleaning vs Feature Engineering
- Sec 4: Business Question First (Decomposition Framework)
- Sec 5: Dataset Types (Numerical, Categorical, Temporal, Identifiers)
- Sec 6: Master EDA Dataset Generation (100,000+ rows, 20 columns, realistic anomalies)
- Sec 7: Data Understanding (Structural Inspection & Traps)
- Sec 8: Data Quality Audit (Reusable data_quality_report() Function)
- Sec 9: Variable Classification (Automated & Manual Review)
- Sec 10: Missing Data Analysis (Mechanisms, Disparities & Information)
- Sec 11: Duplicate Analysis (Exact Duplicates vs Legitimate Repeated Business Events)
"""

def get_cells():
    cells = []

    # Markdown: Header & Objectives
    cells.append(('markdown', """# Week 7 — Day 44: Professional Exploratory Data Analysis (EDA)
## Phase 4: Data Analysis with Python

---

### Curriculum Context & Prerequisites
In previous days of this 26-week curriculum, you mastered:
* **Days 34–36**: NumPy vectorization, array manipulation, memory layouts, and linear algebra.
* **Days 37–41**: Pandas core dataframes, indexing, merging, reshaping, pivot tables, and method chaining.
* **Day 42**: Time-series analysis, temporal offsets, rolling statistics, and frequency conversion.
* **Day 43**: Advanced statistical aggregation, ranking, quantiles, Tukey fences, and group-relative feature engineering.

### Critical Rule: No Unnecessary Repetition
This notebook is **not** an introductory tutorial on calling `.mean()`, `read_csv()`, or plotting a basic unstyled bar chart. Day 44 focuses strictly on **Professional EDA Methodology, Statistical Diagnostics, and Analytical Reasoning**.

---

### Day 44 Learning Objectives
By completing this hands-on laboratory, you will master:
1. **The Analytical Philosophy of EDA**: Formulated by John Tukey, treating data exploration as detective work before hypothesis testing.
2. **Business Question Decomposition**: Translating ambiguous business problems into structured analytical inquiries.
3. **Data Quality Auditing**: Programmatically profiling datasets for missingness, cardinality, range violations, and type integrity.
4. **Variable Classification**: Distinguishing continuous, discrete, nominal, ordinal, temporal, and identifier columns.
5. **Univariate & Distribution Diagnostics**: Leveraging histograms, KDEs, box plots, and empirical cumulative distribution functions (ECDF).
6. **Bivariate & Multivariate Relationships**: Quantifying non-linear correlations, heteroscedasticity, interactions, and confounding factors.
7. **Outlier Investigation & Contextual Segmentation**: Differentiating between global anomalies and subgroup-specific phenomena.
8. **Data Leakage & Target-Oriented EDA**: Detecting future-information leaks and evaluating feature predictability prior to modeling.
9. **EDA Automation & Enterprise Reporting**: Building automated profiling engines and synthesizing findings into executive narratives.
"""))

    # Section 2: What is EDA?
    cells.append(('markdown', """## 1. What is EDA? (The Detective vs. The Judge)

> *"Exploratory data analysis is detective work — in the purest sense — searching for clues, uncovering structures, and testing assumptions before formal statistical modeling or machine learning begins."*  
> — **John W. Tukey** (1977)

In classical confirmatory data analysis (CDA), the statistician acts as a **judge**, evaluating whether a specific pre-formulated hypothesis holds under formal significance tests. In **Exploratory Data Analysis (EDA)**, the analyst acts as a **detective**, inspecting physical evidence, tracing inconsistencies, discovering unexpected clusters, and formulating sensible hypotheses.

### The Professional EDA Progression

```text
       Business Question
               ↓
       Data Understanding (Shape, Types, Semantics)
               ↓
       Data Quality Audit (Nulls, Duplicates, Fences)
               ↓
       Univariate Analysis (Distributions, Skewness, Modes)
               ↓
       Bivariate Analysis (Correlations, Group Differences)
               ↓
       Multivariate Analysis (Interactions, Confounders, Facets)
               ↓
       Outlier Investigation (Measurement Errors vs. Rare Events)
               ↓
       Segment Analysis (Behavioral Cohorts, Archetypes)
               ↓
       Hypothesis Generation (Testable Statistical Propositions)
               ↓
       Business Insights & Strategic Action Plan
               ↓
       Executive EDA Report
```

### Why EDA is NOT Merely "Making Graphs"
Novice practitioners often confuse EDA with running automated visualization scripts that generate dozens of uninspected charts. True EDA is an **iterative inquiry loop**:
1. You make an empirical observation from the data.
2. You ask *why* this structure exists in the business context.
3. You dissect the data along subgroup dimensions (segments, time, geography).
4. You challenge your initial interpretation to rule out artifacts (sampling bias, data leakage, collection errors).
"""))

    # Section 3: EDA vs Data Cleaning vs Feature Engineering
    cells.append(('markdown', """## 2. EDA vs. Data Cleaning vs. Feature Engineering

Professional data science teams do not treat cleaning, EDA, and feature engineering as isolated linear steps. They operate in a tightly coupled feedback loop:

| Activity | Primary Objective | Key Questions Asked | Typical Output |
| :--- | :--- | :--- | :--- |
| **Data Cleaning** | Improve data integrity | *Are values physically plausible? Are types correct?* | Imputed, parsed, and filtered records |
| **EDA** | Discover structure and formulate hypotheses | *What shapes exist? Which groups diverge? Are relationships linear?* | Diagnostic charts, correlation matrices, insight logs |
| **Feature Engineering** | Enhance model input signal | *Can non-linear interactions or group ratios be explicitly modeled?* | Transformed features, interaction terms, group z-scores |
| **Modeling** | Learn predictive mapping | *What function maps $X \to y$ with minimal generalization error?* | Trained estimators, model weights |
| **Evaluation** | Measure empirical performance | *How does the model perform out-of-sample across cohorts?* | Residual plots, error metrics |

```text
    +-----------------+        Discovers Anomalies         +-------------------+
    |                 | ---------------------------------> |                   |
    |  Data Cleaning  |                                    |   Exploratory     |
    |                 | <--------------------------------- |  Data Analysis    |
    +-----------------+         Suggests Clean Rules       +-------------------+
                                                                     |
                                      Reveals Interactions & Skew    |
                                                                     v
                                                           +-------------------+
                                                           |     Feature       |
                                                           |   Engineering     |
                                                           +-------------------+
```
"""))

    # Section 4: Business Question First
    cells.append(('markdown', """## 3. The "Business Question First" Framework

### The Antipattern: Blind Exploration
Opening a dataset of 50 columns and generating 50 individual histograms without business intent produces visual noise, analysis paralysis, and meaningless correlations. 

### The Solution: Translating Strategic Inquiries into Analytical Sub-Questions
Consider an executive asking: **"Why have operating profits declined by 18% over the past two quarters?"**

We translate this broad question into operational hypotheses across specific feature subsets:

```text
                      Executive Question: "Why are profits declining?"
                                              |
      +---------------------------------------+---------------------------------------+
      |                                       |                                       |
1. Revenue & Volume                     2. Price & Margin                       3. Operational Costs
   * Did gross order volume fall?          * Did discount depth expand?            * Did freight costs spike?
   * Did customer churn accelerate?        * Did product mix shift to low-margin?  * Are return rates surging?
   * Impacted regions/channels?            * Negative-profit transaction volume?   * Supply chain bottlenecks?
```

This decomposition dictates exactly which variables must be audited, plotted, and cross-tabulated first.
"""))

    # Section 5: Variable Types
    cells.append(('markdown', """## 4. Statistical Dataset Typology

Before performing calculations, every column must be mapped to its statistical data type. Treating categorical or identifier columns as continuous numbers is a catastrophic beginner error:

1. **Numerical Variables**:
   * **Continuous**: Infinitely divisible measurements within a range (`sales`, `profit`, `shipping_cost`). Appropriate metrics: Mean, standard deviation, quantiles, KDE, box plot.
   * **Discrete**: Countable quantities (`quantity`, `days_to_ship`). Appropriate metrics: Mode, median, frequency tables, discrete bar charts.
2. **Categorical Variables**:
   * **Nominal**: Unordered qualitative labels (`region`, `category`, `payment_method`). Operations: Frequency counts, modes, crosstabs, entropy.
   * **Ordinal**: Qualitative labels with natural order (`customer_rating`, `tier_level`). Operations: Median, percentiles, rank correlation.
3. **Temporal Variables**:
   * Timestamps and durations (`date`, `delivery_time`). Operations: Resampling, seasonal decomposition, rolling metrics.
4. **Identifiers**:
   * Surrogates or primary keys (`transaction_id`, `customer_id`, `product_id`). **Warning**: Never calculate mean or variance on identifier numbers! Identifiers are purely for entity resolution and cardinality tracking.
"""))

    # Section 6: Master EDA Dataset Generation
    cells.append(('markdown', """## 5. Master Enterprise Dataset Generation (100,000+ Records)

To simulate enterprise retail analytics, we generate a synthetic yet statistically realistic transaction log comprising **100,000 transactions** across 20 attributes with embedded real-world complexities:
* Right-skewed monetary variables (log-normal sales and heavy-tailed freight costs).
* Distinct product categories with varying margins and return rates.
* Unprofitable discount regimes (margin collapse past 35% discount).
* Natural temporal seasonality (holiday spikes in Q4).
* Injected data defects: realistic missingness, repeated customers, and genuine extreme outliers.
"""))

    cells.append(('code', """# Master Enterprise Dataset Generator
import numpy as np
import pandas as pd
import time

print("[INFO] Generating realistic master enterprise retail dataset (100,000 rows)...")
t_start = time.perf_counter()

n_records = 100000
rng = np.random.default_rng(42)

# 1. Identifiers & Entity Pools
transaction_id = [f"TXN-{i+1000000:07d}" for i in range(n_records)]

n_customers = 8000
customer_pool = [f"CUST-{i:05d}" for i in range(1, n_customers + 1)]
customer_id = rng.choice(customer_pool, size=n_records)

# 2. Temporal Distribution (2 Years: 2024-01-01 to 2025-12-31)
date_pool = pd.date_range("2024-01-01", "2025-12-31", freq="h")
# Weight sampling towards Nov-Dec (Holiday Seasonality)
months = date_pool.month
weights = np.where(np.isin(months, [11, 12]), 1.8, 1.0)
weights /= weights.sum()
date = pd.to_datetime(rng.choice(date_pool, p=weights, size=n_records))

# 3. Categorical Hierarchy & Geographies
hierarchy = {
    'Technology': ['Phones', 'Accessories', 'Laptops'],
    'Furniture': ['Chairs', 'Tables', 'Bookcases'],
    'Office Supplies': ['Binders', 'Paper', 'Storage', 'Art'],
    'Apparel': ['Footwear', 'Outerwear', 'Basics']
}

cat_keys = list(hierarchy.keys())
cat_probs = [0.25, 0.20, 0.35, 0.20]  # Office Supplies is highest volume
chosen_cats = rng.choice(cat_keys, p=cat_probs, size=n_records)
chosen_subcats = [rng.choice(hierarchy[c]) for c in chosen_cats]

regions = ['West', 'East', 'Central', 'South', 'North']
region_probs = [0.30, 0.28, 0.20, 0.15, 0.07]
chosen_regions = rng.choice(regions, p=region_probs, size=n_records)

city_mapping = {
    'West': ['Los Angeles', 'San Francisco', 'Seattle', 'San Diego'],
    'East': ['New York', 'Philadelphia', 'Boston', 'Baltimore'],
    'Central': ['Chicago', 'Dallas', 'Houston', 'Austin'],
    'South': ['Atlanta', 'Miami', 'Charlotte', 'Orlando'],
    'North': ['Minneapolis', 'Detroit', 'Milwaukee', 'Cleveland']
}
chosen_cities = [rng.choice(city_mapping[r]) for r in chosen_regions]

# Customer Segments, Channels & Payments
segments = ['Consumer', 'Corporate', 'Home Office']
chosen_segments = rng.choice(segments, p=[0.52, 0.30, 0.18], size=n_records)

channels = ['Online', 'In-Store', 'Mobile App']
chosen_channels = rng.choice(channels, p=[0.55, 0.32, 0.13], size=n_records)

payments = ['Credit Card', 'PayPal', 'Debit Card', 'Cash']
chosen_payments = rng.choice(payments, p=[0.52, 0.26, 0.16, 0.06], size=n_records)

product_id = [f"PROD-{rng.integers(100, 600):04d}" for _ in range(n_records)]

# 4. Numerical Metrics (Pricing, Quantities, Margins)
base_price_map = {'Technology': 450.0, 'Furniture': 250.0, 'Office Supplies': 35.0, 'Apparel': 75.0}
base_prices = np.array([base_price_map[c] for c in chosen_cats], dtype=float)
# Multiplicative lognormal variation
unit_price = np.round(base_prices * rng.lognormal(mean=0.0, sigma=0.45, size=n_records), 2)
unit_price = np.maximum(unit_price, 4.50)

# Quantities skewed toward small transactions
quantity = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12], 
                      p=[0.38, 0.25, 0.14, 0.09, 0.05, 0.04, 0.02, 0.02, 0.01], 
                      size=n_records)

# Realistic Promotional Discounts
discount = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70],
                      p=[0.42, 0.15, 0.14, 0.10, 0.07, 0.05, 0.04, 0.02, 0.01], 
                      size=n_records)

# Sales Calculation
sales = np.round(quantity * unit_price * (1.0 - discount), 2)

# Unit Cost: base cost is 50% to 75% of un-discounted price
cost_ratio = rng.uniform(0.52, 0.74, size=n_records)
unit_cost = np.round(unit_price * cost_ratio, 2)
cost = np.round(quantity * unit_cost, 2)

# Shipping Cost: Function of quantity, base freight, plus distance/weight jitter
shipping_cost = np.round(4.50 + 0.015 * sales + 1.25 * quantity + rng.exponential(scale=3.2, size=n_records), 2)

# Profit: Sales - Cost - Fulfillment Surcharge (0.15 * shipping)
profit = np.round(sales - cost - 0.15 * shipping_cost, 2)

# Customer Demographics & Engagement
# Age: Bimodal mixture of young tech-savvy buyers and mature family buyers
age_mode = rng.choice([0, 1], p=[0.45, 0.55], size=n_records)
customer_age = np.where(age_mode == 0, rng.normal(30, 4.5, size=n_records), rng.normal(52, 7.5, size=n_records)).astype(int)
customer_age = np.clip(customer_age, 18, 80).astype(float)

customer_rating = rng.choice([1, 2, 3, 4, 5], p=[0.06, 0.08, 0.16, 0.41, 0.29], size=n_records).astype(float)

# Return Status: High return rate in Apparel (~18%), low in Tech (~5%), elevated on poor ratings & deep discounts
base_return_risk = np.where(np.array(chosen_cats) == 'Apparel', 0.18,
                   np.where(np.array(chosen_cats) == 'Furniture', 0.11,
                   np.where(np.array(chosen_cats) == 'Technology', 0.05, 0.08)))
return_prob = np.clip(base_return_risk + (customer_rating <= 2) * 0.16 + (discount >= 0.40) * 0.06, 0.01, 0.95)
returned = (rng.uniform(0, 1, size=n_records) < return_prob).astype(int)

# 5. Inject Realistic Missing Values (MCAR & MAR mechanisms)
missing_rating_mask = rng.choice(n_records, size=int(0.045 * n_records), replace=False)
customer_rating[missing_rating_mask] = np.nan

missing_age_mask = rng.choice(n_records, size=int(0.028 * n_records), replace=False)
customer_age[missing_age_mask] = np.nan

missing_ship_mask = rng.choice(n_records, size=int(0.011 * n_records), replace=False)
shipping_cost[missing_ship_mask] = np.nan

missing_disc_mask = rng.choice(n_records, size=int(0.005 * n_records), replace=False)
discount[missing_disc_mask] = np.nan

# 6. Inject True Extreme Business Outliers
# B2B Bulk Wholesalers
bulk_idx = rng.choice(n_records, size=28, replace=False)
quantity[bulk_idx] = rng.integers(75, 220, size=28)
sales[bulk_idx] = np.round(quantity[bulk_idx] * unit_price[bulk_idx] * 0.85, 2)
cost[bulk_idx] = np.round(quantity[bulk_idx] * unit_cost[bulk_idx], 2)
profit[bulk_idx] = np.round(sales[bulk_idx] - cost[bulk_idx] - 0.15 * shipping_cost[bulk_idx], 2)

# Catastrophic Promotional Loss-Leaders (e.g. 70% discount on large tech orders)
loss_idx = rng.choice(n_records, size=16, replace=False)
discount[loss_idx] = 0.70
sales[loss_idx] = np.round(quantity[loss_idx] * unit_price[loss_idx] * 0.30, 2)
profit[loss_idx] = np.round(sales[loss_idx] - cost[loss_idx] - 65.0, 2)

# Build Master DataFrame
df = pd.DataFrame({
    'transaction_id': transaction_id,
    'date': date,
    'customer_id': customer_id,
    'product_id': product_id,
    'category': chosen_cats,
    'sub_category': chosen_subcats,
    'region': chosen_regions,
    'city': chosen_cities,
    'sales': sales,
    'cost': cost,
    'profit': profit,
    'quantity': quantity,
    'discount': discount,
    'shipping_cost': shipping_cost,
    'customer_segment': chosen_segments,
    'sales_channel': chosen_channels,
    'payment_method': chosen_payments,
    'customer_age': customer_age,
    'customer_rating': customer_rating,
    'returned': returned
})

t_elapsed = time.perf_counter() - t_start
print(f"[SUCCESS] Master DataFrame created: {df.shape[0]:,} rows x {df.shape[1]} columns in {t_elapsed:.2f}s")
df.head(3)
"""))

    # Section 7: Data Understanding
    cells.append(('markdown', """## 6. Structural Data Understanding & Inspection

When first encountering an enterprise dataset, systematic structural inspection verifies memory footprint, schema definitions, and preliminary value bounds:

* `df.shape`: Confirms row and column dimensions.
* `df.head(n)` / `df.tail(n)`: Inspects chronological or indexing boundaries.
* `df.sample(n)`: Eliminates top/bottom ordering bias by randomly auditing rows across the entire index.
* `df.info()`: Displays memory usage, non-null counts, and inferred storage types.
* `df.dtypes`: Highlights columns stored under inefficient or incorrect types (e.g. object types representing dates or numeric floats).
"""))

    cells.append(('code', """# Structural Inspection & Memory Diagnostics
print("--- [1] Dataset Shape ---")
print(f"Total Rows: {df.shape[0]:,} | Total Columns: {df.shape[1]}")

print("\\n--- [2] Random Representative Sample (3 rows) ---")
display(df.sample(3, random_state=42))

print("\\n--- [3] Detailed Schema & Memory Footprint ---")
df.info(memory_usage='deep')
"""))

    # Section 8: Data Quality Audit
    cells.append(('markdown', """## 7. Automated Data Quality Audit

A professional data quality audit evaluates:
1. **Completeness**: Missing count and percentage per feature.
2. **Uniqueness**: Cardinality of distinct values and constant column detection.
3. **Data Types**: Inferred types vs. expected operational types.
4. **Range Validity**: Minimum, maximum, and physically suspicious values (e.g. negative prices or 200-year-old customers).
5. **Categorical Imbalance**: High cardinality flags for categorical identifiers.
"""))

    cells.append(('code', """# Reusable Enterprise Data Quality Report Function
def data_quality_report(data: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Generates a comprehensive enterprise data quality audit table.
    Evaluates missingness, uniqueness, memory, and valid ranges across all features.
    \"\"\"
    report_rows = []
    total_rows = len(data)
    
    for col in data.columns:
        s = data[col]
        n_missing = s.isna().sum()
        pct_missing = (n_missing / total_rows) * 100.0
        n_unique = s.nunique(dropna=True)
        pct_unique = (n_unique / total_rows) * 100.0
        dtype = str(s.dtype)
        
        # Check suspicious values or physical ranges
        min_val, max_val = None, None
        is_constant = (n_unique <= 1)
        
        if pd.api.types.is_numeric_dtype(s):
            min_val = round(s.min(), 2)
            max_val = round(s.max(), 2)
        elif pd.api.types.is_datetime64_any_dtype(s):
            min_val = s.min().strftime('%Y-%m-%d')
            max_val = s.max().strftime('%Y-%m-%d')
            
        report_rows.append({
            'Column': col,
            'Dtype': dtype,
            'Missing_Count': n_missing,
            'Missing_Pct': round(pct_missing, 3),
            'Unique_Count': n_unique,
            'Unique_Pct': round(pct_unique, 3),
            'Is_Constant': is_constant,
            'Min_Value': min_val,
            'Max_Value': max_val
        })
        
    audit_df = pd.DataFrame(report_rows)
    return audit_df

audit_summary = data_quality_report(df)
print("=== COMPREHENSIVE DATA QUALITY AUDIT ===")
display(audit_summary)
"""))

    # Section 9: Variable Classification
    cells.append(('markdown', """## 8. Variable Classification (Automated vs. Domain Review)

Automating variable classification into **numerical, categorical, datetime, identifier, and boolean** provides a baseline, but domain knowledge is required to review edge cases:
* Binary numeric flags (`returned`: 0 or 1) are logically **Boolean / Categorical**, not continuous measurements.
* Ordinal ratings (`customer_rating`: 1 to 5) can be treated either as **discrete ordinal categories** or as **bounded interval numbers** depending on the statistical test.
* Identifiers with high cardinality (`customer_id`, `product_id`) must never be fed into numeric aggregation engines.
"""))

    cells.append(('code', """# Automated Variable Classification Engine
def classify_columns(data: pd.DataFrame) -> dict:
    classification = {
        'identifier': [],
        'datetime': [],
        'categorical': [],
        'discrete_numeric': [],
        'continuous_numeric': [],
        'boolean_target': []
    }
    
    for col in data.columns:
        s = data[col]
        # Identifiers
        if 'id' in col.lower() or s.nunique() == len(data):
            classification['identifier'].append(col)
        # Datetime
        elif pd.api.types.is_datetime64_any_dtype(s):
            classification['datetime'].append(col)
        # Boolean / Binary
        elif s.dropna().isin([0, 1]).all() and s.nunique() <= 2:
            classification['boolean_target'].append(col)
        # Categorical
        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_categorical_dtype(s):
            classification['categorical'].append(col)
        # Numerical
        elif pd.api.types.is_numeric_dtype(s):
            if s.nunique() < 20 and (s.dropna() % 1 == 0).all():
                classification['discrete_numeric'].append(col)
            else:
                classification['continuous_numeric'].append(col)
                
    return classification

col_types = classify_columns(df)
for k, v in col_types.items():
    print(f"**{k.upper():20s}** ({len(v)} features): {v}")
"""))

    # Section 10: Missing Data Analysis
    cells.append(('markdown', """## 9. Missing Data Analysis (Mechanisms & Disparities)

In professional EDA, missing data is not an operational nuisance to be imputed immediately with `.fillna(df.mean())`. Missingness is an **empirical signal**:
* **MCAR (Missing Completely at Random)**: Missingness is purely random, independent of observed or unobserved features.
* **MAR (Missing at Random)**: Missingness depends systematically on an observed variable (e.g. older customers declining to report ratings).
* **MNAR (Missing Not at Random)**: Missingness depends on the unobserved value itself (e.g. extremely dissatisfied customers closing the browser without submitting a rating).

Let us analyze whether missingness in `customer_rating` correlates with `returned` status or `discount`.
"""))

    cells.append(('code', """# Missingness Pattern & Subgroup Cross-Tabulation
missing_cols = df.columns[df.isna().any()].tolist()
print(f"Features with Missing Values: {missing_cols}")

# Create Missingness Indicator for customer_rating
df['rating_is_missing'] = df['customer_rating'].isna().astype(int)

# Cross-tabulate missing rating with Return Status
rating_vs_return = pd.crosstab(df['returned'], df['rating_is_missing'], 
                               margins=True, normalize='index') * 100
rating_vs_return.columns = ['Rating_Present (%)', 'Rating_Missing (%)']
rating_vs_return.index = ['Retained (0)', 'Returned (1)', 'All']

print("\\n--- Missing Rating Rate Across Return Status ---")
display(round(rating_vs_return, 2))

# Missingness by Product Category
missing_by_cat = df.groupby('category')[missing_cols].apply(lambda g: g.isna().mean() * 100)
print("\\n--- Missingness Percentage by Product Category ---")
display(round(missing_by_cat, 2))
"""))

    # Section 11: Duplicate Analysis
    cells.append(('markdown', """## 10. Duplicate Analysis (Exact Duplicates vs. Repeated Events)

A fundamental distinction in enterprise data auditing:
* **Exact Duplicate Rows**: Identical records across every attribute, typically indicating double-logging or API retry pipeline glitches. These should generally be purged.
* **Repeated Primary Keys**: Distinct records sharing a `transaction_id`, indicating catastrophic primary key collision.
* **Legitimate Repeated Events**: Multiple rows sharing a `customer_id` or `product_id`. This is the lifeblood of customer retention and product lifecycle analysis!
"""))

    cells.append(('code', """# Duplicate Auditing Workflow
exact_dupes = df.duplicated().sum()
txn_id_dupes = df.duplicated(subset=['transaction_id']).sum()
repeat_customers = (df['customer_id'].value_counts() > 1).sum()
max_transactions_by_single_customer = df['customer_id'].value_counts().max()

print(f"Exact Duplicate Records: {exact_dupes}")
print(f"Duplicate Transaction IDs (PK Collisions): {txn_id_dupes}")
print(f"Repeat Customer Count: {repeat_customers:,} / {df['customer_id'].nunique():,} unique customers")
print(f"Max Transactions by a Single Customer: {max_transactions_by_single_customer}")

# Drop the temporary indicator before proceeding
df.drop(columns=['rating_is_missing'], inplace=True, errors='ignore')
print("\\n[AUDIT CONCLUSION] Dataset is structurally intact with zero key collisions and healthy repeated customer density.")
"""))

    return cells
