"""
part04_numeric_date_and_validation.py - Week 6 Day 38
Sections 25-34: Numeric Cleaning, Date Parsing, Date Features, Logical Validation, Range Validation, Conditional Cleaning, Quality Scorecard, Before vs After
"""

def get_cells():
    cells = []

    # Section 25 & 26: Numeric Cleaning & Reusable Function
    cells.append(('markdown', """---
## 💲 25 & 26. Numeric Cleaning and Auditing `errors="coerce"`

> **Master Mental Model 6**: *`errors="coerce"` creates missing values; it does not magically fix bad data.*

In raw enterprise data, numerical values are frequently contaminated with formatting artifacts:
* Commas: `"50,000"`
* Currency indicators: `"$50,000"` or `"EUR 450"`
* Metric shorthands: `"50k"` or `"1.2M"`
* Extraneous padding: `"  50000  "`

Pandas provides `pd.to_numeric(s, errors="coerce")`:
* `errors="raise"` (default): Crashes immediately upon encountering any unparseable string.
* `errors="coerce"`: Converts unparseable strings into `np.nan`.
* `errors="ignore"`: Deprecated in Pandas 2.2+ (silently returns input).

### The Critical Coercion Audit
Whenever you use `errors="coerce"`, **you must immediately audit which records failed conversion**. Failing to do so causes unparseable real numbers to silently disappear into nulls!
"""))

    cells.append(('code', """# Diagnostic: Inspecting the contaminated Income column
print("Sample Dirty Income Entries in Raw Data:")
print(raw_df["income"].dropna().head(12).tolist())
"""))

    cells.append(('code', """# Reusable Production-Grade Numeric Cleaning Function
def clean_numeric_series(series: pd.Series, allow_negative: bool = False) -> pd.Series:
    \"\"\"
    Converts messy numeric string series containing currency symbols,
    commas, metric abbreviations ('k', 'm'), and spaces into clean floats.
    \"\"\"
    # 1. Convert to string and strip outer whitespace
    s = series.astype(str).str.strip()
    
    # 2. Handle missing string representations
    s = s.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    
    # 3. Detect and handle metric 'k' or 'K' multiplier
    k_mask = s.str.lower().str.endswith("k", na=False)
    m_mask = s.str.lower().str.endswith("m", na=False)
    
    # Remove currency symbols, commas, spaces, and metric letters
    clean_str = (
        s.str.replace(r"[\\$,\\s]", "", regex=True)
         .str.replace(r"[kKmM]", "", regex=True)
    )
    
    # 4. Parse to numeric with coercion
    numeric_s = pd.to_numeric(clean_str, errors="coerce")
    
    # Apply metric multipliers
    numeric_s[k_mask] = numeric_s[k_mask] * 1_000
    numeric_s[m_mask] = numeric_s[m_mask] * 1_000_000
    
    # 5. Enforce non-negative rule if specified
    if not allow_negative:
        numeric_s[numeric_s < 0] = np.nan
        
    return numeric_s

# Test the numeric cleaning function on our income column
cleaned_income = clean_numeric_series(raw_df["income"], allow_negative=False)

print("=== NUMERIC CLEANING AUDIT: INCOME ===")
print(f"  * Original dtype       : {raw_df['income'].dtype}")
print(f"  * Cleaned dtype        : {cleaned_income.dtype}")
print(f"  * Cleaned Min Value    : ${cleaned_income.min():,.2f}")
print(f"  * Cleaned Median Value : ${cleaned_income.median():,.2f}")
print(f"  * Cleaned Max Value    : ${cleaned_income.max():,.2f}")
print(f"  * Non-Null Count       : {cleaned_income.notna().sum():,} / {len(cleaned_income):,}")
"""))

    # Section 27: Date Cleaning
    cells.append(('markdown', """---
## 📅 27. Date Cleaning: Parsing Mixed Temporal Formats

Dates in enterprise systems arrive in heterogeneous, regional formats:
* ISO-8601: `"2024-03-15"`
* European: `"15/03/2024"` or `"15-03-2024"`
* Dotted: `"2024.03.15"`
* Verbose text: `"March 15, 2024"`
* Corrupted entries: `"invalid_date_entry"`

In modern Pandas (2.0+), `pd.to_datetime(format="mixed", errors="coerce")` provides robust multi-format parsing, converting bad entries into `pd.NaT` (Not a Time).
"""))

    cells.append(('code', """# Diagnostic: Inspecting Mixed Date Formats in Signup and Last Purchase
print("Sample Raw Signup Dates:")
print(raw_df["signup_date"].head(8).tolist())

# Parse dates robustly
cleaned_signup_dates = pd.to_datetime(raw_df["signup_date"], format="mixed", errors="coerce")
cleaned_last_purchases = pd.to_datetime(raw_df["last_purchase_date"], format="mixed", errors="coerce")

print("\\n=== DATE PARSING AUDIT ===")
print(f"  * Raw Signup Valid Count     : {raw_df['signup_date'].notna().sum():,}")
print(f"  * Successfully Parsed Dates  : {cleaned_signup_dates.notna().sum():,}")
print(f"  * Coerced NaT (Corrupt Dates): {cleaned_signup_dates.isna().sum():,}")
print(f"  * Parsed Date Range          : {cleaned_signup_dates.min().strftime('%Y-%m-%d')} to {cleaned_signup_dates.max().strftime('%Y-%m-%d')}")
"""))

    # Section 28: Date Features
    cells.append(('markdown', """---
## 🗓️ 28. Date Feature Engineering (`.dt` Accessor)

Once a column is cast to `datetime64[ns]`, the `.dt` accessor unlocks rich calendar and temporal decomposition for analytical feature engineering:
* `.dt.year`: Ingestion / cohort year
* `.dt.month`: Seasonal month (1–12)
* `.dt.day`: Day of month (1–31)
* `.dt.day_name()`: Day of week (Monday, Tuesday...)
* `.dt.quarter`: Fiscal / calendar quarter (Q1–Q4)
* `.dt.is_weekend`: Boolean weekend indicator
"""))

    cells.append(('code', """# Extracting Calendar Features from Standardized Datetimes
date_features_df = pd.DataFrame({
    "parsed_date": cleaned_signup_dates.dropna().head(5),
    "year": cleaned_signup_dates.dropna().head(5).dt.year,
    "month": cleaned_signup_dates.dropna().head(5).dt.month,
    "day_name": cleaned_signup_dates.dropna().head(5).dt.day_name(),
    "quarter": cleaned_signup_dates.dropna().head(5).dt.quarter
})
print("Calendar Decompositions via .dt Accessor:")
display(date_features_df)
"""))

    # Section 29: Date Validation & Temporal Paradoxes
    cells.append(('markdown', """---
## ⏳ 29. Date Validation: Catching Temporal Paradoxes

Business logic dictates invariant causal rules:
$$\\text{signup\\_date} \\le \\text{last\\_purchase\\_date}$$
A customer **cannot make a purchase before they created their account**! In our messy enterprise dataset, pipeline errors injected temporal paradoxes where `signup_date > last_purchase_date`.

### Professional Strategy for Invariant Violations
1. **Never silently delete**: Temporal paradoxes often indicate time-zone offset bugs (UTC vs local) or transposed date fields.
2. **Flag with boolean column**: Create `is_temporal_paradox`.
3. **Resolve**: If unrecoverable, set `last_purchase_date = np.nan` or quarantine for business review.
"""))

    cells.append(('code', """# Detecting and Quantifying Temporal Paradoxes
temporal_mask = (cleaned_signup_dates > cleaned_last_purchases) & cleaned_signup_dates.notna() & cleaned_last_purchases.notna()
paradox_count = temporal_mask.sum()

print(f"=== TEMPORAL PARADOX AUDIT ===")
print(f"  * Invariant Rule              : signup_date <= last_purchase_date")
print(f"  * Total Paradox Violations    : {paradox_count:,} records")

# Inspect sample paradox records
paradox_sample = pd.DataFrame({
    "customer_id": raw_df.loc[temporal_mask, "customer_id"],
    "signup_date": cleaned_signup_dates[temporal_mask],
    "last_purchase_date": cleaned_last_purchases[temporal_mask]
}).head(5)
print("\\nSample Records with Temporal Paradoxes:")
display(paradox_sample)
"""))

    # Section 30 & 31: Range Validation and Conditional Cleaning with .loc
    cells.append(('markdown', """---
## 🎯 30 & 31. Domain Validation and Conditional Cleaning with `.loc`

Every business domain has rigid physical boundaries:
* `age`: $0 \\le \\text{age} \\le 120$ (values like `-5` or `250` are sensor noise or entry errors).
* `satisfaction_score`: $1 \\le \\text{score} \\le 5$ on Likert scale (`15`, `0`, or `-1` are invalid).
* `purchase_count`: Must be $\\ge 0$.
* `monthly_spending`: Must be $\\ge 0$.

### Why `.loc` is the Professional Standard for Targeted Corrections
Chained indexing (`df[df['age'] < 0]['age'] = np.nan`) triggers the infamous `SettingWithCopyWarning` and may fail to update the underlying memory!
Always use targeted label indexing:
```python
df.loc[row_condition, 'target_column'] = corrected_value
```
"""))

    cells.append(('code', """# Targeted Domain Boundary Rehabilitation with .loc
temp_df = raw_df.copy()

# Cast age to numeric first
temp_df["age"] = pd.to_numeric(temp_df["age"], errors="coerce")
temp_df["satisfaction_score"] = pd.to_numeric(temp_df["satisfaction_score"], errors="coerce")
temp_df["purchase_count"] = pd.to_numeric(temp_df["purchase_count"], errors="coerce")

# Audit invalid records BEFORE correction
invalid_ages_before = ((temp_df["age"] < 0) | (temp_df["age"] > 120)).sum()
invalid_sat_before = ((temp_df["satisfaction_score"] < 1) | (temp_df["satisfaction_score"] > 5)).sum()
invalid_purch_before = (temp_df["purchase_count"] < 0).sum()

print("=== OUT-OF-BOUNDS INVENTORY (BEFORE) ===")
print(f"  * Invalid Ages (<0 or >120)        : {invalid_ages_before:,}")
print(f"  * Invalid Satisfaction (<1 or >5)  : {invalid_sat_before:,}")
print(f"  * Negative Purchase Counts (<0)    : {invalid_purch_before:,}")

# Targeted correction with .loc: Quarantine invalid values to NaN for statistical imputation
temp_df.loc[(temp_df["age"] < 0) | (temp_df["age"] > 120), "age"] = np.nan
temp_df.loc[(temp_df["satisfaction_score"] < 1) | (temp_df["satisfaction_score"] > 5), "satisfaction_score"] = np.nan
temp_df.loc[temp_df["purchase_count"] < 0, "purchase_count"] = np.nan

# Audit invalid records AFTER correction
invalid_ages_after = ((temp_df["age"] < 0) | (temp_df["age"] > 120)).sum()
invalid_sat_after = ((temp_df["satisfaction_score"] < 1) | (temp_df["satisfaction_score"] > 5)).sum()
invalid_purch_after = (temp_df["purchase_count"] < 0).sum()

print("\\n=== OUT-OF-BOUNDS INVENTORY (AFTER .loc CORRECTION) ===")
print(f"  * Invalid Ages remaining        : {invalid_ages_after}")
print(f"  * Invalid Satisfaction remaining: {invalid_sat_after}")
print(f"  * Negative Purchases remaining  : {invalid_purch_after}")
"""))

    # Section 32 & 33: Data Quality Scorecard
    cells.append(('markdown', """---
## 📋 32 & 33. Automated Data Validation & Quality Scorecard

> **Master Mental Model 7**: *Cleaning is incomplete until the cleaned data is validated.*

A production data cleaning pipeline must conclude with an automated **Quality Scorecard** evaluating explicit PASS/FAIL test assertions:
"""))

    cells.append(('code', """# Automated Enterprise Data Quality Scorecard Engine
def generate_quality_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Runs automated validation assertions across the dataset and returns a formal
    governance scorecard with PASS/FAIL determinations.
    \"\"\"
    checks = []
    
    # 1. Uniqueness check on Primary Key
    pk_dupes = df.duplicated(subset=["customer_id"]).sum()
    checks.append({
        "Check Name": "Primary Key Uniqueness",
        "Target Column": "customer_id",
        "Criterion": "0 duplicate IDs",
        "Violations Found": pk_dupes,
        "Status": "PASS" if pk_dupes == 0 else "FAIL"
    })
    
    # 2. Exact row duplicates
    exact_dupes = df.duplicated().sum()
    checks.append({
        "Check Name": "Exact Row Duplication",
        "Target Column": "All columns",
        "Criterion": "0 duplicate rows",
        "Violations Found": exact_dupes,
        "Status": "PASS" if exact_dupes == 0 else "FAIL"
    })
    
    # 3. Age Range Validity
    if pd.api.types.is_numeric_dtype(df["age"]):
        age_viol = ((df["age"] < 0) | (df["age"] > 120)).sum()
        checks.append({
            "Check Name": "Age Domain Validity",
            "Target Column": "age",
            "Criterion": "0 <= age <= 120",
            "Violations Found": age_viol,
            "Status": "PASS" if age_viol == 0 else "FAIL"
        })
    else:
        checks.append({
            "Check Name": "Age Domain Validity",
            "Target Column": "age",
            "Criterion": "Numeric dtype required",
            "Violations Found": 1,
            "Status": "FAIL (Wrong Dtype)"
        })
        
    # 4. Satisfaction Score Domain Validity
    if pd.api.types.is_numeric_dtype(df["satisfaction_score"]):
        sat_viol = ((df["satisfaction_score"] < 1) | (df["satisfaction_score"] > 5)).sum()
        checks.append({
            "Check Name": "Satisfaction Range Validity",
            "Target Column": "satisfaction_score",
            "Criterion": "1 <= score <= 5",
            "Violations Found": sat_viol,
            "Status": "PASS" if sat_viol == 0 else "FAIL"
        })
    else:
        checks.append({
            "Check Name": "Satisfaction Range Validity",
            "Target Column": "satisfaction_score",
            "Criterion": "Numeric dtype required",
            "Violations Found": 1,
            "Status": "FAIL (Wrong Dtype)"
        })
        
    # 5. Non-negative Income
    if pd.api.types.is_numeric_dtype(df["income"]):
        inc_viol = (df["income"] < 0).sum()
        checks.append({
            "Check Name": "Income Non-Negativity",
            "Target Column": "income",
            "Criterion": "income >= 0",
            "Violations Found": inc_viol,
            "Status": "PASS" if inc_viol == 0 else "FAIL"
        })
    else:
        checks.append({
            "Check Name": "Income Non-Negativity",
            "Target Column": "income",
            "Criterion": "Numeric dtype required",
            "Violations Found": 1,
            "Status": "FAIL (Wrong Dtype)"
        })
        
    # 6. Temporal Logic Invariance
    if pd.api.types.is_datetime64_any_dtype(df["signup_date"]) and pd.api.types.is_datetime64_any_dtype(df["last_purchase_date"]):
        temp_viol = (df["signup_date"] > df["last_purchase_date"]).sum()
        checks.append({
            "Check Name": "Temporal Logic Invariance",
            "Target Column": "signup_date, last_purchase_date",
            "Criterion": "signup <= last_purchase",
            "Violations Found": temp_viol,
            "Status": "PASS" if temp_viol == 0 else "FAIL"
        })
    else:
        checks.append({
            "Check Name": "Temporal Logic Invariance",
            "Target Column": "signup_date, last_purchase_date",
            "Criterion": "Datetime dtype required",
            "Violations Found": 1,
            "Status": "FAIL (Wrong Dtype)"
        })

    return pd.DataFrame(checks)

print("=== RAW DATA QUALITY SCORECARD (UNVALIDATED BASELINE) ===")
display(generate_quality_scorecard(raw_df))
"""))

    # Section 34: Before vs After
    cells.append(('markdown', """---
## 📊 34. The Before-vs-After Verification Matrix

A data scientist must be able to **empirically demonstrate the quantitative return on data cleaning**. The Before-vs-After scorecard compares metrics across physical, statistical, and domain dimensions:

```text
+---------------------------------------------------------------------------------------+
|                       BEFORE vs. AFTER VERIFICATION FRAMEWORK                         |
+---------------------------------------------------------------------------------------+
|  METRIC                     | BEFORE CLEANING         | AFTER CLEANING                |
+-----------------------------+-------------------------+-------------------------------+
|  Total Rows                 | 15,350 (w/ duplicates)  | 14,500 (unique business keys) |
|  Exact Duplicates           | 150 rows                | 0 rows (100% resolved)        |
|  Customer ID Duplicates     | 850 rows                | 0 rows (deduplicated)         |
|  Income Data Type           | object (string/chars)   | float64 (clean numeric)       |
|  Negative Incomes           | 218 records             | 0 (quarantined/imputed)       |
|  Out-of-Bounds Ages         | 412 records             | 0 (bounded [0, 120])          |
|  Invalid Likert Scores      | 384 records             | 0 (bounded [1, 5])            |
|  Temporal Paradoxes         | 440 records             | 0 (causally valid)            |
|  Standardized Categories    | 12+ variants per col    | Strict 3-4 distinct levels    |
+---------------------------------------------------------------------------------------+
```
"""))

    return cells
