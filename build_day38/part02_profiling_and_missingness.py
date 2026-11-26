"""
part02_profiling_and_missingness.py - Week 6 Day 38
Sections 6-15: Profiling, Missing Values, Counts, Visualization, MCAR/MAR/MNAR, Imputation, Fill Methods, Dropping, Decision Framework
"""

def get_cells():
    cells = []

    # Section 6: Profiling
    cells.append(('markdown', """---
## 🔍 6. Data Profiling: Diagnosing Before Altering

> **Master Mental Model 1**: *Never clean data blindly. First understand why the problem exists.*

Before modifying a single byte, a professional data scientist conducts **rigorous diagnostic profiling**. Profiling establishes the empirical baseline: row/column counts, memory utilization, data types, distinct value counts, statistical distributions, and missingness severity.

```text
PROFILING ARSENAL:
  df.shape           --> Row and column count (physical dimensions)
  df.info()          --> Column types, non-null counts, exact memory usage
  df.dtypes          --> Data types per column (identify strings masquerading as objects)
  df.isna().sum()    --> Absolute count of missing records per feature
  df.isna().mean()   --> Percentage of missing records (severity ratio)
  df.nunique()       --> Cardinality (detect constant columns or ID collisions)
  df.describe()      --> 5-number summary + mean/std for numerical; top/freq for objects
```
"""))

    cells.append(('code', """# Diagnostic baseline inspection of the raw enterprise dataset
print(f"--- 1. PHYSICAL DIMENSIONS ---")
print(f"Shape: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns\\n")

print(f"--- 2. SCHEMA AND STORAGE INSPECTION ---")
raw_df.info(memory_usage='deep')
"""))

    cells.append(('code', """# Reusable Production-Grade Profiling Engine
def profile_dataset(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Produces an exhaustive diagnostic summary table for any DataFrame:
    - Data Type
    - Total Rows & Non-Null Rows
    - Missing Values Count & Percentage
    - Unique Values Count (Cardinality)
    - Cardinality Ratio (nunique / total_rows)
    - Most Frequent Value (Top Mode)
    - Mode Frequency Count
    - Sample First Valid Entry
    \"\"\"
    n_rows = len(df)
    profile_data = []
    
    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        pct_missing = (n_missing / n_rows) * 100
        n_unique = int(s.nunique(dropna=True))
        cardinality_ratio = (n_unique / n_rows) * 100
        
        # Determine mode safely
        mode_val = s.mode(dropna=True)
        top_val = mode_val.iloc[0] if not mode_val.empty else np.nan
        top_freq = int((s == top_val).sum()) if not mode_val.empty else 0
        
        # Sample non-null entry
        first_valid = s.dropna().iloc[0] if n_missing < n_rows else np.nan
        
        profile_data.append({
            "column": col,
            "dtype": str(s.dtype),
            "non_null_count": n_rows - n_missing,
            "missing_count": n_missing,
            "missing_pct": round(pct_missing, 2),
            "nunique": n_unique,
            "cardinality_pct": round(cardinality_ratio, 2),
            "top_value": str(top_val)[:20],
            "top_freq": top_freq,
            "sample_entry": str(first_valid)[:25]
        })
        
    summary_df = pd.DataFrame(profile_data)
    return summary_df.sort_values(by="missing_pct", ascending=False).reset_index(drop=True)

# Run profiling engine on our messy dataset
initial_profile = profile_dataset(raw_df)
print("=== INITIAL REPRODUCIBLE DATASET PROFILE ===")
display(initial_profile)
"""))

    # Section 7 & 8: Missing Values & Counts
    cells.append(('markdown', """---
## ❓ 7. Missing Value Identification: `isna()` vs `isnull()`

In Pandas, learners frequently ask: *What is the difference between `isna()` and `isnull()`?*

### The Equivalence Truth
In Pandas source code:
```python
# pandas/core/generic.py
isna = isnull
notna = notnull
```
They are **100% identical aliases**. 
* In R, `NA` (Not Available) and `NULL` (empty object) are mathematically distinct concepts.
* When Pandas was created to bridge R data frames into Python, Wes McKinney included both `isnull()` (Pythonic terminology) and `isna()` (R/S statistical terminology) so users from both ecosystems felt at home.
* **Modern Best Practice**: Standardize on `isna()` and `notna()` because they match NumPy's `np.nan` and Pandas' modern `pd.NA` missingness abstractions.

```python
# Syntax & Truth Check
assert (raw_df.isna() == raw_df.isnull()).all().all(), "isna and isnull are identical!"
print("Verified: isna() and isnull() yield the exact same boolean mask across all cells.")
```
"""))

    cells.append(('code', """# Diagnostic proof of isna() and isnull() equivalence
print(f"Total isna() detections   : {raw_df.isna().sum().sum():,}")
print(f"Total isnull() detections : {raw_df.isnull().sum().sum():,}")
print(f"Identical boolean output  : {(raw_df.isna() == raw_df.isnull()).all().all()}")
"""))

    # Section 8: Missing Value Counts Table
    cells.append(('markdown', """---
## 📊 8. Measuring Missingness Severity

Missingness must always be measured in **both absolute counts and relative percentages**:
* An absolute count ($n=50$) tells you the sample size cost if dropped.
* A percentage ($p=3.4\%$) tells you the statistical impact on population inference.

Let's generate the formal missingness audit report required for enterprise governance:
"""))

    cells.append(('code', """# Formal Missing-Value Summary Table
def generate_missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Builds a dedicated missing-value reporting table:
    [column, missing_count, missing_percentage, dtype]
    \"\"\"
    missing_count = df.isna().sum()
    missing_pct = (df.isna().mean() * 100).round(2)
    dtypes = df.dtypes
    
    missing_report = pd.DataFrame({
        "column": df.columns,
        "missing_count": missing_count,
        "missing_percentage": missing_pct,
        "dtype": dtypes.astype(str)
    }).reset_index(drop=True)
    
    # Filter for columns that actually possess missing values, ordered descending
    missing_report = (
        missing_report[missing_report["missing_count"] > 0]
        .sort_values(by="missing_count", ascending=False)
        .reset_index(drop=True)
    )
    return missing_report

missing_audit = generate_missingness_table(raw_df)
print("=== MISSING VALUE AUDIT TABLE ===")
display(missing_audit)
"""))

    # Section 9: Missingness Visualization
    cells.append(('markdown', """---
## 📉 9. Missingness Visualization: Spotting Spatial Patterns

Missingness is rarely uniform. Visualizing missingness reveals **spatial patterns**:
1. **Random Missingness (Scattered)**: Nulls are uniformly sprinkled across rows without clustering.
2. **Concentrated Missingness (Row Stripes)**: Certain rows have almost all columns missing (e.g. failed scraping attempts, aborted user signups).
3. **Column-Specific Missingness (Vertical Bands)**: Specific optional fields (e.g. `phone`, `last_purchase_date`) have consistent gaps.

Let's visualize both the missingness magnitude and a sample nullity matrix.
"""))

    cells.append(('code', """# Visualizing Missingness Patterns via Bar Chart and Heatmap Matrix
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# 1. Bar Chart: Missingness Percentage by Column
sorted_missing = missing_audit.sort_values(by="missing_percentage", ascending=True)
bars = ax1.barh(sorted_missing["column"], sorted_missing["missing_percentage"], color="#e74c3c", alpha=0.85, edgecolor="black")
ax1.set_xlabel("Missing Percentage (%)", fontweight="bold")
ax1.set_title("Missing Data Percentage by Attribute", fontweight="bold", pad=12)
ax1.set_xlim(0, max(sorted_missing["missing_percentage"]) + 3)

for bar in bars:
    w = bar.get_width()
    ax1.text(w + 0.2, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va="center", ha="left", fontsize=9, fontweight="bold")

# 2. Nullity Heatmap Matrix (Sample of first 250 rows)
sample_nullity = raw_df.head(250).isna()
im = ax2.imshow(sample_nullity.T, aspect="auto", cmap="Blues", interpolation="nearest")
ax2.set_yticks(range(len(raw_df.columns)))
ax2.set_yticklabels(raw_df.columns, fontsize=8)
ax2.set_xlabel("Row Index (First 250 Rows)", fontweight="bold")
ax2.set_title("Missingness Matrix (Dark = Missing)", fontweight="bold", pad=12)
plt.colorbar(im, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04, label="Is Missing (1=True, 0=False)")

plt.tight_layout()
plt.show()
"""))

    # Section 10: Why Values Are Missing (MCAR, MAR, MNAR)
    cells.append(('markdown', """---
## 🧠 10. Missing Data Mechanisms: MCAR, MAR, and MNAR

> **Master Mental Model 4**: *Missing does not automatically mean zero.*

In 1976, statistician Donald Rubin established the foundational taxonomy for missing data. Understanding this classification dictates whether you can safely impute, whether you must drop rows, or whether the missingness itself contains predictive business signal.

```text
+-----------------------------------------------------------------------------------------------+
|                             DONALD RUBIN'S MISSINGNESS TAXONOMY                               |
+-----------------------------------------------------------------------------------------------+
|  MECHANISM | FORMAL DEFINITION                | ENTERPRISE REAL-WORLD EXAMPLE                 |
+------------+----------------------------------+-----------------------------------------------+
|   MCAR     | Missing Completely At Random     | An IoT temperature sensor battery dies        |
|            | P(Missing) is independent of any | randomly during a lightning storm.            |
|            | observed or unobserved data.     | Network packet drops during form submission.  |
|            | Implication: Safe to drop/impute.| No bias introduced to the sample.             |
+------------+----------------------------------+-----------------------------------------------+
|   MAR      | Missing At Random                | Young male users (< 25) are statistically far |
|            | P(Missing) depends on observed   | less likely to report their annual income     |
|            | features, but not on the value   | on web forms than retired executives.         |
|            | of the missing variable itself.  | Implication: Conditioning on age allows valid |
|            |                                  | group-level imputation (e.g. median by age).  |
+------------+----------------------------------+-----------------------------------------------+
|   MNAR     | Missing Not At Random            | Customers who had a horrific, angry customer  |
|            | P(Missing) depends directly on   | service experience hang up the survey phone   |
|            | the unobserved value itself!     | call before giving a satisfaction score.      |
|            |                                  | Ultra-high net worth individuals refuse to    |
|            |                                  | state their income. Missingness IS a signal!  |
+------------+----------------------------------+-----------------------------------------------+
```

### The Analytical Trap of Treating Missing as Zero
* If an income is missing, filling it with `0` will catastrophically pull the mean down from \\$75,000 to \\$30,000.
* In customer transactions, \\$0 represents a customer who bought nothing; `NaN` represents a customer whose record was not reported. Conflating the two creates false churn alarms!
"""))

    # Section 11: Numerical Imputation
    cells.append(('markdown', """---
## 🔢 11. Numerical Imputation: Mean vs. Median vs. Constant

When a numeric feature has missing values and cannot be discarded, we must select an imputation strategy:

```text
IMPUTATION STRATEGIES:
1. Mean Imputation     --> Sum(x) / N
   * Use When: Distribution is symmetric, perfectly bell-shaped, no outliers.
   * Danger: Highly vulnerable to extreme values; shrinks feature variance.

2. Median Imputation   --> 50th percentile (middle value)
   * Use When: Distribution is skewed (income, wealth, transaction amounts, delays).
   * Advantage: Robust to extreme outliers; preserves central tendency.

3. Constant Imputation --> Fixed sentinel value (-1, 9999, 0)
   * Use When: Missingness represents a distinct state (e.g. 0 purchases for new user).
```

Let's empirically prove why **median is superior to mean** when data is skewed by extreme outliers.
"""))

    cells.append(('code', """# Demonstration: Skewness and the Mean vs Median Imputation Experiment
sample_income = pd.Series([35000, 42000, 48000, 50000, 52000, 55000, 60000, 65000, np.nan, 2_500_000])

print("Sample Income with Outlier (CEO salary = $2,500,000):")
print(f"  * Non-null Mean   : ${sample_income.mean():,.2f}")
print(f"  * Non-null Median : ${sample_income.median():,.2f}")

imputed_with_mean = sample_income.fillna(sample_income.mean())
imputed_with_median = sample_income.fillna(sample_income.median())

print(f"\\nIf we impute the missing entry:")
print(f"  * Using Mean   -> Imputed value = ${imputed_with_mean.iloc[8]:,.2f} (Distorts normal customer!)")
print(f"  * Using Median -> Imputed value = ${imputed_with_median.iloc[8]:,.2f} (Reflects typical customer!)")
"""))

    # Section 12: Categorical Imputation
    cells.append(('markdown', """---
## 🏷️ 12. Categorical Imputation: Mode vs. Explicit "Unknown"

Imputing categorical variables requires careful thought about whether missingness is random or informative:

```text
CATEGORICAL IMPUTATION DECISION:
  ├── Is missingness < 2% and clearly MCAR?
  │     └── Mode Imputation: df["gender"].fillna(df["gender"].mode()[0])
  │
  └── Is missingness >= 5% or potentially MNAR / Informative?
        └── Explicit Category: df["city"].fillna("Unknown")
        └── Preserves the statistical reality that the customer withheld the information!
```

### Why Mode Imputation Can Be Dangerous
If a categorical feature is 60% Category A and 40% missing, imputing with mode artificially concentrates Category A to 100%, destroying all entropy and misleading classification trees.
"""))

    cells.append(('code', """# Demonstration of Explicit "Unknown" vs Mode Imputation
demo_cities = pd.Series(["Lahore", "Karachi", "Lahore", np.nan, "Islamabad", np.nan, "Lahore"])

print("Original City Series:")
print(demo_cities.value_counts(dropna=False))

# Mode Imputation
city_mode = demo_cities.mode()[0]
mode_imputed = demo_cities.fillna(city_mode)
print(f"\\nMode Imputed (Mode = '{city_mode}'):")
print(mode_imputed.value_counts())

# Explicit "Unknown" Imputation (Recommended for high/informative missingness)
unknown_imputed = demo_cities.fillna("Unknown")
print("\\nExplicit 'Unknown' Imputed:")
print(unknown_imputed.value_counts())
"""))

    # Section 13: Forward Fill & Backward Fill
    cells.append(('markdown', """---
## ⏩ 13. Forward Fill (`ffill`) and Backward Fill (`bfill`)

Pandas provides directional propagation methods:
* `ffill()` / `bfill()`: Propagates the last valid observation forward or next valid backward.

> [!WARNING]
> **CRITICAL PRODUCTION WARNING**: 
> **NEVER blindly use `ffill()` or `bfill()` on independent customer tables or tabular survey data!**
> 
> Forward filling row-by-row assumes that Row $i$ and Row $i+1$ belong to the same evolving entity over time. In a customer table, Row $i$ is John Doe and Row $i+1$ is Jane Smith! Forward filling propagates John's phone number, city, or salary to Jane, corrupting data integrity.
> 
> **When to use `ffill` / `bfill`:**
> 1. Chronologically sorted financial tick data (stock market prices during holiday halts).
> 2. Continuous IoT sensor telemetry sampled every 10 milliseconds.
> 3. Daily weather logs where temperature at 2:00 PM approximates 2:01 PM.
"""))

    cells.append(('code', """# Where ffill makes sense: Time Series Price Feed vs Customer Table Disaster
# 1. Valid Use Case: Ordered Time-Series Stock Price
ts_dates = pd.date_range("2024-01-01", periods=6, freq="D")
stock_prices = pd.Series([100.5, 101.2, np.nan, np.nan, 104.0, 103.8], index=ts_dates)

print("Valid Use Case: Time Series Stock Price:")
print(pd.DataFrame({"Raw Price": stock_prices, "ffill()": stock_prices.ffill()}))

# 2. Corrupt Use Case: Independent Customer Records
cust_demo = pd.DataFrame({
    "customer_id": ["CUST-001", "CUST-002", "CUST-003"],
    "customer_name": ["Alice Johnson", "Bob Smith", "Charlie Brown"],
    "city": ["Lahore", np.nan, "Karachi"]
})
print("\\nDANGER: What happens if you ffill independent customers:")
cust_corrupted = cust_demo.copy()
cust_corrupted["city"] = cust_corrupted["city"].ffill()
display(cust_corrupted)
print("Notice Bob Smith was erroneously assigned Alice's city ('Lahore') without any evidence!")
"""))

    # Section 14: Dropping Missing Values
    cells.append(('markdown', """---
## 🗑️ 14. Dropping Missing Values: The Perils of Blind `dropna()`

Pandas offers `dropna()` with powerful parameters:
* `axis=0` (default): Drop rows containing missing values.
* `axis=1`: Drop entire columns containing missing values.
* `how='any'` (default): Drop if *at least one* null is present.
* `how='all'`: Drop only if *all* values in the row/column are null.
* `subset=['colA', 'colB']`: Only consider missingness within specific critical columns.
* `thresh=N`: Keep only rows/columns with at least $N$ non-null observations.

### The Nuclear Option: Why Blind `df.dropna()` Destroys Datasets
If a dataset has 20 columns, each with only 5% randomly scattered missing values:
The probability of a row having **no missing values** is $(1 - 0.05)^{20} \approx 0.358$.
**A blind `df.dropna()` will destroy 64% of your entire dataset!**
"""))

    cells.append(('code', """# Demonstration of the Destructive Power of Blind df.dropna()
raw_row_count = len(raw_df)
nuclear_drop = raw_df.dropna()
surviving_rows = len(nuclear_drop)
dropped_rows = raw_row_count - surviving_rows
pct_destroyed = (dropped_rows / raw_row_count) * 100

print(f"=== BLIND DROPNA AUDIT ===")
print(f"  * Original Rows   : {raw_row_count:,}")
print(f"  * Surviving Rows  : {surviving_rows:,}")
print(f"  * Obliterated Rows: {dropped_rows:,} ({pct_destroyed:.1f}% OF THE DATASET LOST!)")

print("\\nTargeted dropna using subset=['customer_id']:")
safe_drop = raw_df.dropna(subset=["customer_id"])
print(f"  * Surviving Rows when dropping only if primary ID is missing: {len(safe_drop):,} rows")
"""))

    # Section 15: Missing Value Decision Framework
    cells.append(('markdown', """---
## 🗺️ 15. The Missing Value Decision Framework

Before touching missing values in production, walk through this systematic decision flowchart:

```text
========================================================================================
                          MISSING VALUE DECISION FLOWCHART
========================================================================================
                               Is the column critical 
                               for the business task?
                                     │
                    ┌────────────────┴────────────────┐
                   YES                                NO
                    │                                 │
         What % is missing?                  Is missingness > 70%?
         ┌──────────┴──────────┐                      │
       < 5%                  > 30%            ┌───────┴───────┐
         │                     │             YES              NO
    Is it MCAR?         Can it be reliably    │               │
    ┌────┴────┐          imputed or modeled? Drop Column   Keep or flag
   YES        NO               │             (axis=1)      with sentinel
    │         │          ┌─────┴─────┐
 Impute     Impute      YES          NO
 (Median/   conditional  │           │
  Mode)     on features Impute    Retain as separate
                        group     category or drop
                        median    if unrecoverable
========================================================================================
```

| Scenario | Column Characteristics | Recommended Action | Pandas Implementation |
| :--- | :--- | :--- | :--- |
| **Primary Key Missing** | `customer_id` is null | Cannot identify entity $\to$ Drop row | `df.dropna(subset=['customer_id'])` |
| **Slight Skewed Numeric Gap** | `income` missing 6%, skewed | Impute with column median | `df['income'].fillna(df['income'].median())` |
| **Categorical with Meaning** | `payment_method` missing 5% | Missing means unselected $\to$ "Unknown" | `df['payment_method'].fillna('Unknown')` |
| **Severe Non-Critical Column** | `fax_number` missing 88% | Unsalvageable feature $\to$ Drop column | `df.drop(columns=['fax_number'])` |
| **Time Series Continuous** | Daily temperature sensor | Valid temporal continuity $\to$ Forward fill | `df['temperature'].ffill()` |
"""))

    return cells
