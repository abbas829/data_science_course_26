"""
part05_pipeline_transformation_and_case_study.py - Week 6 Day 38
Sections 35-43: Pipeline Function, Column Standardization, Transformation vs Cleaning, Feature Engineering, Vectorization, Method Chaining, Cleaning Log, Case Study
"""

def get_cells():
    cells = []

    # Section 35 & 36: Reusable Cleaning Function & Column Standardization
    cells.append(('markdown', """---
## ⚙️ 35 & 36. Column Name Standardization & The Production Cleaning Pipeline

Clean column names are non-negotiable for reproducible data engineering:
* Column names with spaces (`"Monthly Spending"`) break dot-notation (`df.monthly_spending`) and require cumbersome bracket syntax.
* Hidden trailing spaces (`"income "`) cause mysterious `KeyError` crashes.
* Inconsistent casing (`"CustomerID"` vs `"customer_id"`) invites typing errors.

### The Canonical Column Standard:
1. All lowercase (`.lower()`).
2. Outer whitespace stripped (`.strip()`).
3. Internal spaces, hyphens, and slashes replaced with underscores (`_`).
4. Non-alphanumeric characters stripped.
"""))

    cells.append(('code', """# Reusable Column Standardization Engine
def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Renames all columns to snake_case standard:
    lowercase, stripped, special characters replaced with underscores.
    \"\"\"
    cleaned_df = df.copy()
    cleaned_df.columns = (
        cleaned_df.columns
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[\\s\\-\\.\\/]+", "_", regex=True)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )
    return cleaned_df
"""))

    # Section 37 & 38: Cleaning vs Transformation & Feature Engineering
    cells.append(('markdown', """---
## 🔄 37 & 38. Data Cleaning vs. Data Transformation & Feature Creation

Before engineering features, distinguish between **Cleaning** and **Transformation**:

```text
+-----------------------------------------------------------------------------------------------+
|                       DATA CLEANING vs. DATA TRANSFORMATION                                   |
+-----------------------------------------------------------------------------------------------+
|  DIMENSION         | DATA CLEANING                     | DATA TRANSFORMATION                  |
+--------------------+-----------------------------------+--------------------------------------+
|  Objective         | Fix defects, corruptions, and     | Create new representations and       |
|                    | inconsistencies in the raw data.  | mathematical features for modeling.  |
|  Examples          | Stripping spaces, parsing dates,  | Binning age into generational cohorts|
|                    | fixing invalid ages, imputing NaN | Log-scaling income, ratio features   |
|  Baseline Truth    | Restoring true real-world state.  | Enhancing predictive signal for ML.  |
+-----------------------------------------------------------------------------------------------+
```

### Essential Business Features Engineered for Day 38:
1. `annual_income`: Standardized numeric income representation.
2. `average_purchase_value`: Calculated as $\\text{monthly\\_spending} / \\max(\\text{purchase\\_count}, 1)$.
3. `customer_age_group`: Categorical bins (`"18-25"`, `"26-35"`, `"36-50"`, `"51-65"`, `"65+"`).
4. `days_since_last_purchase`: Calculated as $(\\text{analysis\\_date} - \\text{last\\_purchase\\_date})$.
5. `is_active_customer`: Boolean flag (`status == 'Active'` and purchase in last 90 days).
6. `high_value_customer`: Boolean flag (`monthly_spending > 80th percentile`).
"""))

    # Section 39: Vectorization Benchmark
    cells.append(('markdown', """---
## 🚀 39. Vectorize Where Possible: Loop vs. `apply()` vs. Vectorized

To engineer features, never iterate rows with Python `for` loops. The difference in execution speed on large datasets is astronomical:
"""))

    cells.append(('code', """# Benchmark: Vectorized Calculation vs apply() vs Python For-Loop
benchmark_spending = np.random.uniform(50, 1500, size=50000)
benchmark_purchases = np.random.randint(1, 30, size=50000)
bench_df = pd.DataFrame({"spending": benchmark_spending, "purchases": benchmark_purchases})

# 1. Pure Vectorized Pandas Operation
t0 = time.perf_counter()
bench_df["avg_val_vec"] = bench_df["spending"] / bench_df["purchases"]
t_vec = time.perf_counter() - t0

# 2. apply() with lambda
t0 = time.perf_counter()
bench_df["avg_val_apply"] = bench_df.apply(lambda r: r["spending"] / r["purchases"], axis=1)
t_apply = time.perf_counter() - t0

# 3. Python for-loop with iterrows()
t0 = time.perf_counter()
loop_res = []
for idx, r in bench_df.iterrows():
    loop_res.append(r["spending"] / r["purchases"])
bench_df["avg_val_loop"] = loop_res
t_loop = time.perf_counter() - t0

print(f"=== VECTORIZATION BENCHMARK (50,000 Rows) ===")
print(f"  * Vectorized Pandas : {t_vec*1000:8.2f} ms  (Baseline 1.0x)")
print(f"  * DataFrame apply() : {t_apply*1000:8.2f} ms  ({t_apply/t_vec:6.1f}x SLOWER)")
print(f"  * iterrows() Loop   : {t_loop*1000:8.2f} ms  ({t_loop/t_vec:6.1f}x SLOWER)")
"""))

    # Section 40: Method Chaining
    cells.append(('markdown', """---
## 🔗 40. Method Chaining for Clean, Readable Workflows

Method chaining using `.assign()`, `.pipe()`, and `.query()` transforms fragmented code into an elegant, functional pipeline:
```python
clean_df = (
    raw_df.copy()
          .pipe(standardize_column_names)
          .assign(clean_income=lambda d: clean_numeric_series(d['income']))
          .drop_duplicates(subset=['customer_id'])
)
```
"""))

    # Section 41 & 42: Data Cleaning Log & Audit Trail
    cells.append(('markdown', """---
## 📝 41 & 42. Structured Cleaning Log & Immutable Raw Baseline

> **Master Mental Model 2**: *Keep the raw dataset untouched.*
> **Master Mental Model 3**: *Every cleaning decision should have a reason.*

Professional data teams maintain an immutable **Audit Trail**. The raw data is never overwritten in place. Every modification is logged to an explicit `cleaning_log` table tracking:
* Step Number
* Target Column
* Problem Diagnosed
* Action Taken
* Business Rationale
* Row Count Affected
"""))

    cells.append(('code', """# Production Data Cleaning Log Table Initializer
cleaning_audit_log = []

def log_cleaning_action(step: int, column: str, problem: str, action: str, reason: str, rows_affected: int):
    \"\"\"Appends a standardized entry to the persistent cleaning audit log.\"\"\"
    cleaning_audit_log.append({
        "step": step,
        "column": column,
        "problem": problem,
        "action": action,
        "reason": reason,
        "rows_affected": rows_affected
    })
"""))

    # Section 35 & 43: Master 10-Step Customer Data Cleaning Pipeline Function
    cells.append(('markdown', """---
## 🏭 35 & 43. Real-World Case Study: Complete 10-Stage Customer Cleaning Pipeline

We now assemble the entire cleaning and feature engineering system into a production-ready, reusable function: `clean_customer_data(df)`.

The pipeline executes 10 systematic stages:
1. **Defensive Copying**: Isolate `raw_df` to maintain immutability.
2. **Column Standardization**: Snake_case transformation.
3. **Exact & Key Deduplication**: Eliminate byte duplicates, retain latest valid business key.
4. **Text Normalization**: Strip padding, title-case names, clean email formatting.
5. **Categorical Standardization**: Re-map gender, membership, payment method, and status.
6. **Numeric String Coercion**: Strip currency, commas, convert 'k', enforce boundaries.
7. **Datetime Parsing & Component Extraction**: Parse mixed formats, extract calendar features.
8. **Temporal Logic Invariance Enforcement**: Flag and resolve paradoxes.
9. **Missing Value Imputation**: Median for skewed numerics, explicit 'Unknown' for categories.
10. **Vectorized Feature Creation**: Build analytical metrics (`annual_income`, `customer_age_group`, etc.).
"""))

    cells.append(('code', """# Comprehensive 10-Stage Production Cleaning Pipeline
def clean_customer_data(df: pd.DataFrame, reference_date=datetime(2025, 1, 1)) -> pd.DataFrame:
    \"\"\"
    Comprehensive, production-grade cleaning and transformation pipeline.
    Preserves raw data, applies vectorized operations, and logs every transformation.
    \"\"\"
    # Stage 1: Defensive Copying
    clean_df = df.copy()
    initial_rows = len(clean_df)
    
    # Stage 2: Standardize Column Names
    clean_df = standardize_column_names(clean_df)
    log_cleaning_action(1, "all_columns", "Inconsistent casing & spaces", 
                        "standardize_column_names", "Ensure snake_case consistency", len(clean_df.columns))
    
    # Stage 3: Deduplication (Exact Duplicates first)
    exact_dups = clean_df.duplicated().sum()
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    log_cleaning_action(2, "all_columns", "Exact duplicate rows", 
                        "drop_duplicates()", "Eliminate redundant network double-writes", exact_dups)
    
    # Deduplication (Business Key: customer_id)
    key_dups = clean_df.duplicated(subset=["customer_id"]).sum()
    clean_df = clean_df.drop_duplicates(subset=["customer_id"], keep="last").reset_index(drop=True)
    log_cleaning_action(3, "customer_id", "Duplicate customer IDs", 
                        "drop_duplicates(subset=['customer_id'], keep='last')", "Retain latest customer profile", key_dups)
    
    # Stage 4: Text Normalization (Names & Emails)
    clean_df["full_name"] = clean_df["full_name"].astype(str).str.strip().str.title()
    clean_df["email"] = clean_df["email"].astype(str).str.strip().str.lower()
    clean_df.loc[~clean_df["email"].str.contains(r"^.+@.+\\..+$", regex=True, na=False), "email"] = np.nan
    log_cleaning_action(4, "full_name, email", "Whitespace, irregular case, invalid email syntax",
                        "strip, title, lower, regex validation", "Standardize contact records", initial_rows)
    
    # Stage 5: Categorical Standardization
    # Gender
    clean_df["gender"] = standardize_gender_series(clean_df["gender"])
    
    # Membership
    mem_map = {
        "gold": "Gold", "gold member": "Gold", "gold-member": "Gold",
        "silver": "Silver", "silver member": "Silver",
        "platinum": "Platinum", "vip": "Platinum",
        "bronze": "Bronze", "standard": "Bronze"
    }
    raw_mem_clean = clean_df["membership"].astype(str).str.strip().str.lower()
    clean_df["membership"] = raw_mem_clean.map(mem_map).fillna("Unknown")
    
    # City
    clean_df["city"] = clean_df["city"].astype(str).str.strip().str.title()
    clean_df["city"] = clean_df["city"].replace({"Nan": "Unknown", "None": "Unknown", "": "Unknown"})
    
    # Payment Method
    pay_map = {
        "credit card": "Credit Card", "cc": "Credit Card", "card": "Credit Card",
        "cash on delivery": "Cash on Delivery", "cod": "Cash on Delivery", "cash": "Cash on Delivery",
        "bank transfer": "Bank Transfer", "wire": "Bank Transfer", "bank": "Bank Transfer",
        "jazzcash": "Mobile Wallet", "easypaisa": "Mobile Wallet"
    }
    raw_pay_clean = clean_df["payment_method"].astype(str).str.strip().str.lower()
    clean_df["payment_method"] = raw_pay_clean.map(pay_map).fillna("Unknown")
    
    # Customer Status
    status_map = {"active": "Active", "churned": "Churned", "suspended": "Suspended", "pending": "Pending"}
    raw_stat_clean = clean_df["customer_status"].astype(str).str.strip().str.lower()
    clean_df["customer_status"] = raw_stat_clean.map(status_map).fillna("Unknown")
    
    log_cleaning_action(5, "gender, membership, city, payment, status", "Fragmented category representations",
                        "map() and replace() with normalized taxonomy", "Standardize categorical cardinality", initial_rows)
    
    # Stage 6: Numeric Cleaning & Boundaries
    clean_df["income"] = clean_numeric_series(clean_df["income"], allow_negative=False)
    clean_df["monthly_spending"] = clean_numeric_series(clean_df["monthly_spending"], allow_negative=False)
    clean_df["purchase_count"] = pd.to_numeric(clean_df["purchase_count"], errors="coerce")
    clean_df.loc[clean_df["purchase_count"] < 0, "purchase_count"] = np.nan
    
    clean_df["age"] = pd.to_numeric(clean_df["age"], errors="coerce")
    clean_df.loc[(clean_df["age"] < 0) | (clean_df["age"] > 120), "age"] = np.nan
    
    clean_df["satisfaction_score"] = pd.to_numeric(clean_df["satisfaction_score"], errors="coerce")
    clean_df.loc[(clean_df["satisfaction_score"] < 1) | (clean_df["satisfaction_score"] > 5), "satisfaction_score"] = np.nan
    
    log_cleaning_action(6, "income, spending, purchases, age, satisfaction", "String contamination and negative/out-of-bounds",
                        "clean_numeric_series and .loc boundary bounding", "Enforce domain validity", initial_rows)
    
    # Stage 7: Datetime Parsing & Features
    clean_df["signup_date"] = pd.to_datetime(clean_df["signup_date"], format="mixed", errors="coerce")
    clean_df["last_purchase_date"] = pd.to_datetime(clean_df["last_purchase_date"], format="mixed", errors="coerce")
    
    # Stage 8: Temporal Logic Invariance
    temporal_paradox = (clean_df["signup_date"] > clean_df["last_purchase_date"])
    paradox_rows = temporal_paradox.sum()
    clean_df.loc[temporal_paradox, "last_purchase_date"] = np.nan # Invalidate uncausal purchase
    log_cleaning_action(8, "signup_date, last_purchase_date", "Temporal paradox (signup > last_purchase)",
                        "Quarantine last_purchase_date to NaT", "Maintain causal timeline", paradox_rows)
    
    # Stage 9: Missing Value Imputation
    # Numeric: Median imputation
    clean_df["income"] = clean_df["income"].fillna(clean_df["income"].median())
    clean_df["monthly_spending"] = clean_df["monthly_spending"].fillna(clean_df["monthly_spending"].median())
    clean_df["purchase_count"] = clean_df["purchase_count"].fillna(clean_df["purchase_count"].median())
    clean_df["age"] = clean_df["age"].fillna(clean_df["age"].median())
    clean_df["satisfaction_score"] = clean_df["satisfaction_score"].fillna(clean_df["satisfaction_score"].median())
    
    # Categorical: Handled via 'Unknown' during mapping
    log_cleaning_action(9, "income, spending, purchases, age, satisfaction", "Missing numeric fields",
                        "Median imputation", "Robust to skewness without distorting distribution", initial_rows)
    
    # Stage 10: Vectorized Feature Transformation
    clean_df["annual_income"] = clean_df["income"]
    clean_df["average_purchase_value"] = (clean_df["monthly_spending"] / clean_df["purchase_count"].clip(lower=1)).round(2)
    
    # Age cohorts
    bins = [0, 25, 35, 50, 65, 150]
    labels = ["18-25", "26-35", "36-50", "51-65", "65+"]
    clean_df["customer_age_group"] = pd.cut(clean_df["age"], bins=bins, labels=labels, right=False)
    
    # Days since last purchase relative to reference date
    clean_df["days_since_last_purchase"] = (reference_date - clean_df["last_purchase_date"]).dt.days
    clean_df["is_active_customer"] = (clean_df["customer_status"] == "Active") & (clean_df["days_since_last_purchase"] <= 90)
    clean_df["high_value_customer"] = clean_df["monthly_spending"] >= clean_df["monthly_spending"].quantile(0.80)
    
    log_cleaning_action(10, "derived_features", "Need high-level business indicators for EDA/ML",
                        "pd.cut, date subtraction, vectorized boolean masks", "Analytical enrichment", len(clean_df))
    
    return clean_df

# Execute the complete production cleaning pipeline
print("Executing clean_customer_data()...")
cleaned_df = clean_customer_data(raw_df)
print(f"Pipeline Execution Complete:")
print(f"  * Final Cleaned Rows    : {cleaned_df.shape[0]:,}")
print(f"  * Final Cleaned Columns : {cleaned_df.shape[1]}")
display(cleaned_df.head(6))
"""))

    cells.append(('code', """# Display the Complete Data Cleaning Audit Log
audit_log_df = pd.DataFrame(cleaning_audit_log)
print("=== PERSISTENT REPRODUCIBLE DATA CLEANING AUDIT TRAIL ===")
display(audit_log_df)
"""))

    cells.append(('code', """# Before vs After Formal Quality Scorecard Verification
scorecard_before = generate_quality_scorecard(raw_df)
scorecard_after = generate_quality_scorecard(cleaned_df)

comparison_summary = pd.DataFrame({
    "Quality Check": scorecard_before["Check Name"],
    "Before Violations": scorecard_before["Violations Found"],
    "Before Status": scorecard_before["Status"],
    "After Violations": scorecard_after["Violations Found"],
    "After Status": scorecard_after["Status"]
})
print("=== FORMAL BEFORE vs. AFTER QUALITY AUDIT ===")
display(comparison_summary)
"""))

    return cells
