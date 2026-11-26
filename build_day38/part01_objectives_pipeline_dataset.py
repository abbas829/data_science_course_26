"""
part01_objectives_pipeline_dataset.py - Week 6 Day 38
Sections 1-5: Objectives, Teaching Format, Cleaning Pipeline, 15,000+ Row Dataset, Data Quality Dimensions
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(('markdown', """# 🧹 Week 6 — Day 38: Pandas Data Cleaning, Transformation & Data Quality
### Phase 4: Data Analysis with Python | 26-Week Data Science & AI Roadmap

---

## 🧭 Day 38 Learning Roadmap & Prerequisites
Welcome to **Day 38** of your 26-week journey! In previous days, you mastered NumPy array computation (Days 34–36) and Pandas fundamentals including Series, DataFrames, indexing, selection, filtering, sorting, and file I/O (Day 37).

Now, we make the quantum leap from **inspecting clean DataFrames** to **diagnosing, rehabilitating, and transforming raw, messy real-world datasets** into robust, production-ready assets for Exploratory Data Analysis (EDA) and Machine Learning (ML).

```text
========================================================================================
                               DAY 38 LEARNING JOURNEY
========================================================================================
  [Day 37: Inspect DataFrame]
             │
             ▼
  1. DIAGNOSE QUALITY PROBLEMS   ──► Identify missingness, duplicates, anomalies & drift
             │
             ▼
  2. PROFILE DATASET SYSTEMATICALLY ──► Assess volume, schema, completeness, cardinality
             │
             ▼
  3. CLEAN DEFECTIVE DATA        ──► Standardize text/categories, coerce numbers, parse dates
             │
             ▼
  4. HANDLE MISSING & DUPLICATES ──► Impute (mean/median/mode), subset deduplication
             │
             ▼
  5. TRANSFORM & ENGINEER        ──► Vectorized feature creation, scaling, binning
             │
             ▼
  6. VALIDATE & AUDIT            ──► Quality scorecards, before-vs-after delta, audit log
             │
             ▼
  [Ready for Day 39: GroupBy, Aggregations & Advanced Analytics]
========================================================================================
```

---

## 🎯 1. Day 38 Learning Objectives

By the end of this self-contained master laboratory, you will independently be able to:
1. **Define Data Cleaning & Quality**: Understand the exact boundaries distinguishing data cleaning (defect correction) from data transformation (analytical preparation).
2. **Build a Production Cleaning Pipeline**: Execute a professional 9-stage pipeline from raw ingest to validated, documented analytical datasets.
3. **Understand Missing Data Mechanisms**: Measure missingness and distinguish **MCAR** (Missing Completely at Random), **MAR** (Missing at Random), and **MNAR** (Missing Not at Random) conceptually and practically.
4. **Execute Statistical Imputation**: Safely apply median, mean, constant, mode, and explicit "Unknown" imputation without introducing data leakage or distortion.
5. **Differentiate & Resolve Duplicates**: Distinguish exact byte-for-byte duplicates, business-key duplicates, and valid repeated transactions using `duplicated()` and `drop_duplicates()`.
6. **Standardize Dirty Text & Categorical Features**: Clean whitespace, normalize casing, resolve spelling inconsistencies using `.str` vector methods, `replace()`, and `map()`.
7. **Clean Complex Numeric Strings**: Strip currency symbols, parse commas, convert metric suffixes ("50k" $\to$ 50,000), and safely handle `pd.to_numeric(errors="coerce")` with full NaN auditing.
8. **Parse & Validate Temporal Data**: Ingest heterogeneous date formats into timezone-aware datetimes, extract rich calendar features (`.dt`), and catch temporal logic paradoxes (`signup_date > last_purchase_date`).
9. **Enforce Boundary & Domain Validation**: Apply vectorized range checks, isolate out-of-bounds violations using `.loc`, and generate automated Data Quality Scorecards.
10. **Implement Vectorized Feature Engineering**: Compute business metrics (`annual_income`, `customer_age_group`, `is_active_customer`) using vectorized pandas expressions rather than slow Python loops.
11. **Maintain Full Audit Trails**: Preserve immutable raw sources, maintain a detailed `cleaning_log`, and measure quantified before-vs-after improvement metrics.
"""))

    cells.append(('markdown', """---
## 💡 2. The Universal Teaching Format & Mental Models

Every major concept in this laboratory follows a proven, 10-step pedagogical structure engineered for complete self-study:
1. **Concept**: The formal definition and mathematical/logical foundation.
2. **Why It Matters**: The business, engineering, and ML consequences of ignoring it.
3. **Real-World Problem**: A concrete production scenario where this defect wrecks models.
4. **Mental Model**: An intuitive visualization or rule of thumb to remember forever.
5. **Syntax & API**: The exact method signature, parameters, and flags.
6. **Simple Example**: A minimal, isolated 3-row demo showing mechanism behavior.
7. **Messy-Data Example**: Application on our 15,000+ row realistic dirty enterprise dataset.
8. **Practice**: Hands-on challenge to apply the concept.
9. **Solution & Verification**: Tested, verified code with diagnostic output.
10. **Common Mistakes & Best Practices**: Pitfalls to avoid in production code reviews.
"""))

    cells.append(('markdown', """---
## 🏗️ 3. The Professional 9-Stage Data Cleaning Pipeline

In high-performing data science teams, data cleaning is **not** an ad-hoc series of random fixes. It is a systematic, reproducible engineering discipline executed *prior* to any statistical modeling or exploratory visualization.

```text
+---------------------------------------------------------------------------------------+
|                       THE 9-STAGE REPRODUCIBLE DATA CLEANING PIPELINE                 |
+---------------------------------------------------------------------------------------+
|  [STAGE 1] RAW DATA INGESTION       --> Load immutable source, preserve raw baseline  |
|  [STAGE 2] INITIAL UNDERSTANDING    --> Inspect shape, columns, sample rows, dictionary|
|  [STAGE 3] COMPREHENSIVE PROFILING  --> Measure types, missingness, cardinality, stats|
|  [STAGE 4] DEFECT DIAGNOSIS         --> Identify duplicate keys, invalid ranges, drift|
|  [STAGE 5] CLEANING SPECIFICATION   --> Formulate formal rules and audit log framework|
|  [STAGE 6] STANDARDIZATION & CLEAN  --> Normalize text, parse dates, coerce numerics  |
|  [STAGE 7] TRANSFORMATION & ENRICH  --> Impute gaps, deduplicate keys, derive features|
|  [STAGE 8] VALIDATION & SCORECARD   --> Automated assertions, PASS/FAIL scorecard     |
|  [STAGE 9] ARTIFACT EXPORT & AUDIT  --> Write clean CSV, quality metrics, audit report|
+---------------------------------------------------------------------------------------+
```

### Why Clean Before EDA and Machine Learning?
* **Garbage In, Garbage Out (GIGO)**: If a column contains `"50,000"`, `"50k"`, and `50000`, Pandas treats the column as `object`. Summary statistics (`mean()`, `std()`) fail or silently yield erroneous string concatenations.
* **Corrupted Loss Functions**: An extreme outlier or invalid entry (e.g. `age = -5` or `income = -10000`) will distort mean squared error (MSE) gradients in linear regression or neural networks.
* **Silent Information Leakage**: Blindly dropping missing rows (`df.dropna()`) can eliminate 80% of specific sub-populations (e.g. high-churn users who refuse to fill surveys), biasing your ML training set and causing model collapse in production.
"""))

    cells.append(('markdown', """---
## 🎲 4. Synthetic Enterprise Dataset Generation (15,000+ Rows)

To simulate the reality of enterprise data engineering, we will generate a realistic, multi-departmental customer dataset containing **15,000+ records** across **17 attributes**. 

We will deliberately and systematically inject real-world defects:
* **Missing values** across numerical, categorical, string, and timestamp dimensions.
* **Exact duplicate rows** and **business-key collisions** (re-registered customer IDs with updated profiles).
* **Text inconsistencies**: Leading/trailing whitespace, erratic capitalization (`"Lahore"`, `"lahore"`, `" LAHORE "`).
* **Categorical chaos**: Mixed gender entries (`"M"`, `"Male"`, `"m"`, `"MALE"`, `"Female"`, `"F"`), membership tiers (`"Gold Member"`, `"gold-member"`, `"GOLD"`).
* **Numeric string pollutions**: Commas (`"75,000"`), currency symbols (`"$120,000"`), metric shorthand (`"85k"`).
* **Date inconsistencies**: Mixed formats (`"2024-03-15"`, `"15/03/2024"`, `"March 15, 2024"`, `"2024.03.15"`).
* **Logical & domain violations**: Impossible ages (`-8`, `240`), negative incomes, satisfaction scores outside the 1–5 Likert scale (`15`), and temporal paradoxes (`signup_date > last_purchase_date`).

Let's initialize our core scientific computing environment and generate this enterprise dataset.
"""))

    cells.append(('code', """# Standard Library Imports
import os
import sys
import time
import math
import warnings
from datetime import datetime, timedelta

# Core Data Science & Scientific Computing
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Configure execution environment
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Pandas display settings for high-density analysis
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 30)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', lambda x: f'{x:.2f}' if abs(x) >= 0.01 else f'{x:.4f}')

# Matplotlib high-resolution configuration
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

print(f"Environment Initialized Successfully:")
print(f"  * Python Version : {sys.version.split()[0]}")
print(f"  * Pandas Version : {pd.__version__}")
print(f"  * NumPy Version  : {np.__version__}")
"""))

    cells.append(('code', """# Generator for 15,000+ Row Enterprise Messy Customer Dataset
def generate_messy_customer_dataset(n_rows=15200, seed=42):
    \"\"\"
    Generates a realistic enterprise customer dataset with intentional defects:
    - Missing values (MCAR, MAR, MNAR)
    - Duplicate rows and duplicate customer_id business keys
    - Dirty string formats (whitespace, casing, irregular separators)
    - Numeric string contamination ('$50,000', '45k', ' 60000 ')
    - Mixed date string formats and unparseable date garbage
    - Out-of-bounds domain violations (age < 0, age > 150, satisfaction > 5)
    - Logical date contradictions (signup_date > last_purchase_date)
    \"\"\"
    rng = np.random.default_rng(seed)
    
    # 1. Base unique IDs (14,500 unique IDs to allow intentional duplicate key injection)
    n_unique_ids = n_rows - 700
    base_ids = [f"CUST-{i:06d}" for i in range(1001, 1001 + n_unique_ids)]
    
    # Inject duplicated customer_ids (repeated business records)
    duplicated_ids = rng.choice(base_ids[:2000], size=700, replace=True)
    all_ids = np.concatenate([base_ids, duplicated_ids])
    rng.shuffle(all_ids)
    
    # 2. Names & Dirty Whitespace / Casing
    first_names = ["Muhammad", "Fatima", "Aaliyah", "Zayd", "Amina", "Omar", "Sara", "Bilal", 
                   "Zainab", "Hamza", "Khadija", "Tariq", "Hina", "Usman", "Maryam", "Ali",
                   "John", "Emma", "Liam", "Olivia", "Noah", "Sophia", "James", "Isabella"]
    last_names = ["Khan", "Ahmed", "Malik", "Sheikh", "Chaudhry", "Qureshi", "Mirza", "Shah",
                  "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis"]
    
    raw_names = []
    for _ in range(n_rows):
        fn = rng.choice(first_names)
        ln = rng.choice(last_names)
        style = rng.choice(["clean", "spaces_lead", "spaces_trail", "lower", "upper", "both_spaces"])
        if style == "clean":
            raw_names.append(f"{fn} {ln}")
        elif style == "spaces_lead":
            raw_names.append(f"   {fn} {ln}")
        elif style == "spaces_trail":
            raw_names.append(f"{fn} {ln}   ")
        elif style == "both_spaces":
            raw_names.append(f"  {fn} {ln}  ")
        elif style == "lower":
            raw_names.append(f"{fn.lower()} {ln.lower()}")
        else:
            raw_names.append(f"{fn.upper()} {ln.upper()}")
            
    # 3. Gender with Inconsistent Categories and Missingness
    gender_choices = [
        "Male", "Female", "male", "female", "MALE", "FEMALE", 
        "M", "F", "m", "f", "  Male ", " Female  ", None
    ]
    gender_probs = [0.28, 0.28, 0.08, 0.08, 0.04, 0.04, 0.05, 0.05, 0.02, 0.02, 0.01, 0.01, 0.04]
    raw_genders = rng.choice(gender_choices, size=n_rows, p=gender_probs)
    
    # 4. Age with Out-of-Bounds Invalid Values and Missingness
    raw_ages = rng.normal(loc=38, scale=12, size=n_rows).round().astype(object)
    # Inject impossible values (-5, 250) and missing values
    invalid_age_mask_neg = rng.random(n_rows) < 0.015
    invalid_age_mask_high = rng.random(n_rows) < 0.012
    missing_age_mask = rng.random(n_rows) < 0.05
    raw_ages[invalid_age_mask_neg] = rng.integers(-15, 0, size=np.sum(invalid_age_mask_neg))
    raw_ages[invalid_age_mask_high] = rng.integers(130, 260, size=np.sum(invalid_age_mask_high))
    raw_ages[missing_age_mask] = np.nan
    
    # 5. Cities with Inconsistent Spellings, Whitespace & Casing
    city_variants = [
        "Lahore", "lahore", "LAHORE", " Lahore ", "Lahore  ",
        "Karachi", "karachi", "KARACHI", " Karachi",
        "Islamabad", "islamabad", "ISLAMABAD", " Islamabad ",
        "Peshawar", "peshawar", "Quetta", "Faisalabad",
        "London", "New York", "Dubai", "Toronto", None
    ]
    city_weights = np.array([
        0.18, 0.05, 0.03, 0.02, 0.02,
        0.16, 0.05, 0.03, 0.02,
        0.12, 0.04, 0.02, 0.02,
        0.05, 0.02, 0.03, 0.04,
        0.03, 0.03, 0.02, 0.01, 0.03
    ])
    city_weights /= city_weights.sum()
    raw_cities = rng.choice(city_variants, size=n_rows, p=city_weights)
    
    # 6. Country mapping
    country_choices = ["Pakistan", "United Kingdom", "United States", "UAE", "Canada", None]
    country_probs = [0.82, 0.05, 0.04, 0.04, 0.02, 0.03]
    raw_countries = rng.choice(country_choices, size=n_rows, p=country_probs)
    
    # 7. Email and Phone with Formatting Defects
    raw_emails = []
    raw_phones = []
    for i in range(n_rows):
        if rng.random() < 0.06:
            raw_emails.append(np.nan)
        else:
            base_mail = f"user_{i}@example.com"
            mail_type = rng.choice(["clean", "spaces", "upper", "bad_syntax"])
            if mail_type == "clean":
                raw_emails.append(base_mail)
            elif mail_type == "spaces":
                raw_emails.append(f"  {base_mail} ")
            elif mail_type == "upper":
                raw_emails.append(base_mail.upper())
            else:
                raw_emails.append(f"user_{i}at_example_dot_com") # invalid email
                
        if rng.random() < 0.08:
            raw_phones.append(np.nan)
        else:
            p_style = rng.choice(["standard", "dashes", "dots", "parens", "messy"])
            num = rng.integers(1000000, 9999999)
            if p_style == "standard":
                raw_phones.append(f"+92300{num}")
            elif p_style == "dashes":
                raw_phones.append(f"+92-300-{str(num)[:3]}-{str(num)[3:]}")
            elif p_style == "dots":
                raw_phones.append(f"0300.{str(num)[:3]}.{str(num)[3:]}")
            elif p_style == "parens":
                raw_phones.append(f"(+92) 300 {num}")
            else:
                raw_phones.append(f"  0300 {num}  ")

    # 8. Income: Numeric Inconsistencies ('50,000', '$50,000', '50k', negatives, NaNs)
    numeric_incomes = rng.lognormal(mean=10.8, sigma=0.65, size=n_rows) # Skewed distribution
    raw_incomes = []
    for inc in numeric_incomes:
        val = int(inc)
        r = rng.random()
        if r < 0.07:
            raw_incomes.append(np.nan)
        elif r < 0.085:
            raw_incomes.append(-abs(val)) # Impossible negative income
        elif r < 0.30:
            raw_incomes.append(f"{val:,}") # '50,000'
        elif r < 0.45:
            raw_incomes.append(f"${val:,}") # '$50,000'
        elif r < 0.60:
            k_val = round(val / 1000, 1)
            raw_incomes.append(f"{k_val}k") # '50.5k'
        elif r < 0.70:
            raw_incomes.append(f"  {val}  ") # spaces
        else:
            raw_incomes.append(val) # numeric int
            
    # 9. Monthly Spending: Contaminated with strings, negative values, and NaNs
    spending_num = rng.exponential(scale=650, size=n_rows) + 50
    raw_spending = []
    for sp in spending_num:
        r = rng.random()
        if r < 0.06:
            raw_spending.append(np.nan)
        elif r < 0.08:
            raw_spending.append(-round(sp, 2)) # Negative spending
        elif r < 0.25:
            raw_spending.append(f"${sp:.2f}")
        elif r < 0.35:
            raw_spending.append(f" {sp:.2f} ")
        else:
            raw_spending.append(round(sp, 2))

    # 10. Purchase Count: Contaminated with impossible negatives and NaNs
    raw_purchases = rng.poisson(lam=12, size=n_rows).astype(object)
    p_neg_mask = rng.random(n_rows) < 0.02
    p_nan_mask = rng.random(n_rows) < 0.04
    raw_purchases[p_neg_mask] = -rng.integers(1, 10, size=np.sum(p_neg_mask))
    raw_purchases[p_nan_mask] = np.nan

    # 11. Membership: Inconsistent naming and missingness
    membership_options = [
        "Gold", "gold", "GOLD", "Gold Member", "gold-member",
        "Silver", "silver", "SILVER", "Silver Member",
        "Platinum", "platinum", "PLATINUM", "VIP",
        "Bronze", "Standard", None
    ]
    mem_probs = [0.12, 0.04, 0.03, 0.02, 0.01, 
                 0.22, 0.06, 0.04, 0.03,
                 0.08, 0.03, 0.02, 0.02,
                 0.18, 0.05, 0.05]
    raw_membership = rng.choice(membership_options, size=n_rows, p=mem_probs)

    # 12. Signup Dates & Last Purchase Dates: Mixed formats and Temporal Paradoxes
    base_date = datetime(2021, 1, 1)
    signup_datetimes = [base_date + timedelta(days=int(rng.integers(0, 1200))) for _ in range(n_rows)]
    
    raw_signups = []
    raw_last_purchases = []
    
    for s_dt in signup_datetimes:
        # Format variation
        fmt = rng.choice(["iso", "slash_dmy", "dash_dmy", "verbose", "dotted", "corrupt"])
        if fmt == "iso":
            raw_signups.append(s_dt.strftime("%Y-%m-%d"))
        elif fmt == "slash_dmy":
            raw_signups.append(s_dt.strftime("%d/%m/%Y"))
        elif fmt == "dash_dmy":
            raw_signups.append(s_dt.strftime("%d-%m-%Y"))
        elif fmt == "verbose":
            raw_signups.append(s_dt.strftime("%B %d, %Y"))
        elif fmt == "dotted":
            raw_signups.append(s_dt.strftime("%Y.%m.%d"))
        else:
            raw_signups.append("invalid_date_entry")

        # Last purchase date: either after signup, missing, or TEMPORAL PARADOX (before signup!)
        r_last = rng.random()
        if r_last < 0.07:
            raw_last_purchases.append(np.nan)
        elif r_last < 0.10:
            # Temporal Paradox: last purchase is BEFORE signup date!
            paradox_dt = s_dt - timedelta(days=int(rng.integers(10, 200)))
            raw_last_purchases.append(paradox_dt.strftime("%Y-%m-%d"))
        else:
            valid_dt = s_dt + timedelta(days=int(rng.integers(1, 300)))
            # Mix format as well
            if rng.random() < 0.5:
                raw_last_purchases.append(valid_dt.strftime("%Y-%m-%d"))
            else:
                raw_last_purchases.append(valid_dt.strftime("%d/%m/%Y"))

    # 13. Satisfaction Score: 1-5 Scale with out-of-bounds (15, 0, -1) and missing
    raw_satisfaction = rng.choice([1, 2, 3, 4, 5, 0, 10, 15, -1, np.nan], 
                                  size=n_rows, 
                                  p=[0.08, 0.12, 0.28, 0.28, 0.12, 0.015, 0.01, 0.015, 0.01, 0.07])

    # 14. Payment Method: Inconsistent casing and abbreviations
    payment_choices = [
        "Credit Card", "credit card", "CC", "CREDIT CARD", "Card",
        "Cash on Delivery", "COD", "cod", "Cash",
        "Bank Transfer", "wire", "Bank",
        "JazzCash", "EasyPaisa", None
    ]
    pay_probs = [0.24, 0.05, 0.04, 0.02, 0.02,
                 0.22, 0.08, 0.04, 0.02,
                 0.10, 0.02, 0.02,
                 0.06, 0.04, 0.03]
    raw_payment = rng.choice(payment_choices, size=n_rows, p=pay_probs)

    # 15. Customer Status: Inconsistent categories
    status_choices = ["Active", "active", "ACTIVE", "Churned", "churned", "Suspended", "Pending", None]
    status_probs = [0.55, 0.08, 0.04, 0.18, 0.05, 0.04, 0.03, 0.03]
    raw_status = rng.choice(status_choices, size=n_rows, p=status_probs)

    # Construct DataFrame
    df = pd.DataFrame({
        "customer_id": all_ids,
        "full_name": raw_names,
        "gender": raw_genders,
        "age": raw_ages,
        "city": raw_cities,
        "country": raw_countries,
        "email": raw_emails,
        "phone": raw_phones,
        "income": raw_incomes,
        "monthly_spending": raw_spending,
        "purchase_count": raw_purchases,
        "membership": raw_membership,
        "signup_date": raw_signups,
        "last_purchase_date": raw_last_purchases,
        "satisfaction_score": raw_satisfaction,
        "payment_method": raw_payment,
        "customer_status": raw_status
    })
    
    # 16. Inject EXACT Duplicate Rows (e.g. 150 rows copied verbatim)
    exact_duplicate_indices = rng.choice(df.index, size=150, replace=False)
    exact_duplicates = df.loc[exact_duplicate_indices].copy()
    df = pd.concat([df, exact_duplicates], ignore_index=True)
    
    # Final shuffle to intersperse duplicates naturally
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df

# Generate our raw enterprise dataset
raw_df = generate_messy_customer_dataset(n_rows=15200, seed=42)
print(f"Generated Raw Messy Enterprise Dataset:")
print(f"  * Total Rows Generated    : {raw_df.shape[0]:,}")
print(f"  * Total Columns Generated : {raw_df.shape[1]}")
print(f"  * Memory Footprint        : {raw_df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
display(raw_df.head(8))
"""))

    cells.append(('markdown', """---
## 📏 5. The Six Core Dimensions of Data Quality

Data quality is not an abstract feeling; it is assessed across **six internationally recognized engineering dimensions**. In professional analytics and ML engineering, every cleaning operation targets one or more of these specific dimensions:

| Dimension | Formal Engineering Definition | Enterprise Consequence if Violated | Real-World Example in Our Dataset |
| :--- | :--- | :--- | :--- |
| **Accuracy** | The degree to which data correctly reflects the real-world entity or event. | Skewed analytical aggregates, invalid model coefficients. | `age = -5` or `income = -10000` |
| **Completeness** | The proportion of required data that is present and non-null. | Missing observations force row dropping or introduce selection bias. | Missing `income`, missing `city`, missing `email` |
| **Consistency** | The absence of contradictions across records, systems, or columns. | Queries fail to group identical entities; regex breakdowns. | `"Lahore"` vs `"lahore"` vs `" LAHORE "`; `"M"` vs `"Male"` |
| **Validity** | Conformity of data values to defined business rules, ranges, formats, and schemas. | Date parsing crashes; numerical coercion yields unwanted `NaN`s. | `"50k"` in numeric column; `satisfaction_score = 15` (1–5 scale) |
| **Uniqueness** | The absence of duplicated entities or conflicting business keys. | Artificially inflated customer counts, double-counted revenues. | Exact duplicate rows; multiple records sharing `customer_id` |
| **Timeliness** | Chronological plausibility and availability within the decision window. | Causality leakage in ML models; temporal paradoxes. | `signup_date` occurring **after** `last_purchase_date` |

```text
+----------------------------------------------------------------------------------------+
|                                DATA QUALITY MATRICES                                   |
+----------------------------------------------------------------------------------------+
|   COMPLETENESS       ACCURACY            CONSISTENCY         VALIDITY                  |
|   [ X ] Nulls        [ X ] Negative Age  [ X ] Casing        [ X ] "50k" Currency      |
|   [ X ] NaNs         [ X ] Impossible    [ X ] Spaces        [ X ] Mixed Dates         |
|                                                                                        |
|   UNIQUENESS         TIMELINESS          BUSINESS INTEGRITY                            |
|   [ X ] Exact Dups   [ X ] Date Paradox  [ X ] Active customers without purchase       |
|   [ X ] Key Clashes  [ X ] Future Logs   [ X ] VIP Tier with zero lifetime spend       |
+----------------------------------------------------------------------------------------+
```
"""))

    return cells
