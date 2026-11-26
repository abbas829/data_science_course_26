"""
part02_dataframe_structure_dataset.py - Sections 10 to 14 for Week 6 Day 37
DataFrame Creation, Structural Attributes, Realistic 5,000+ Row Dataset & Exploration Workflow
"""

def get_cells():
    cells = []

    # Section 10: DataFrame Creation
    cells.append(('markdown', """## 10. DataFrame Creation: 5 Common Construction Patterns

In production data engineering and analysis, DataFrames rarely appear from a single source. You will construct DataFrames from dictionaries, lists of objects, API payloads, raw NumPy feature matrices, and aligned Series.

Let us explore the 5 primary construction methods:
1. **Dictionary of Lists / Arrays:** Keys become column names; lists become column data (lengths must match).
2. **List of Dictionaries (JSON-like / REST API response):** Each dictionary represents a row; keys become column names.
3. **2D NumPy ndarray:** Pure numerical matrix wrapped with custom column and row index names.
4. **Dictionary of Series:** Leverages Pandas automatic index alignment across individual Series.
5. **CSV-like Records / Tuples:** List of tuples with explicit column specification.
"""))

    cells.append(('code', """# 1. Dictionary of Lists
data_dict = {
    "emp_id": [101, 102, 103, 104],
    "name": ["Zainab", "Bilal", "Fatima", "Usman"],
    "department": ["Engineering", "Data Science", "Product", "Engineering"],
    "base_salary": [95000, 105000, 88000, 92000]
}
df_from_dict = pd.DataFrame(data_dict)

# 2. List of Dictionaries (Typical REST API JSON payload)
api_payload = [
    {"product": "Laptop Pro", "price": 1200, "in_stock": True},
    {"product": "Wireless Mouse", "price": 25, "in_stock": True},
    {"product": "4K Monitor", "price": 400, "in_stock": False, "discount": 0.10}  # Missing keys become NaN
]
df_from_json = pd.DataFrame(api_payload)

# 3. From 2D NumPy ndarray
rng = np.random.default_rng(42)
mat = rng.integers(50, 100, size=(4, 3))
df_from_numpy = pd.DataFrame(mat, columns=["Math", "Physics", "Chemistry"], index=["Student_A", "Student_B", "Student_C", "Student_D"])

# 4. Dictionary of Series (Label alignment in action!)
s_city = pd.Series(["Lahore", "Karachi", "Islamabad"], index=["A", "B", "C"])
s_pop = pd.Series([13.0, 16.0, 1.2, 3.5], index=["A", "B", "C", "D"])  # D has no city!
df_from_series = pd.DataFrame({"City": s_city, "Population_M": s_pop})

print("--- 1. From Dict of Lists ---")
print(df_from_dict)
print("\\n--- 2. From List of Dicts (Notice NaN for missing discount) ---")
print(df_from_json)
print("\\n--- 3. From 2D NumPy Array ---")
print(df_from_numpy)
print("\\n--- 4. From Dict of Series (Aligned on index) ---")
print(df_from_series)
"""))

    # Section 11: DataFrame Structure
    cells.append(('markdown', """## 11. DataFrame Structural Attributes: Inspecting the Engine

Before performing any data transformations, you must inspect the core structural metadata of the DataFrame:

* `df.shape`: Tuple representing `(rows, columns)`.
* `df.ndim`: Always $2$ for a DataFrame (2-dimensional).
* `df.size`: Total number of elements ($rows \\times columns$).
* `df.index`: The row index object (e.g., `RangeIndex`, `Index`).
* `df.columns`: The column labels index object (`Index`).
* `df.dtypes`: Series listing the data type of each column.
* `df.values` / `df.to_numpy()`: The underlying 2D NumPy memory buffer.
"""))

    cells.append(('code', """print("--- DataFrame Structural Diagnostics (df_from_dict) ---")
print(f"Shape (Rows, Cols) : {df_from_dict.shape}")
print(f"Dimensions (ndim)  : {df_from_dict.ndim}")
print(f"Total Elements     : {df_from_dict.size}")
print(f"Row Index          : {df_from_dict.index} (Length: {len(df_from_dict.index)})")
print(f"Column Labels      : {list(df_from_dict.columns)}")
print("\\nColumn Data Types:")
print(df_from_dict.dtypes)

print("\\nUnderlying NumPy Buffer (to_numpy()):")
print(df_from_dict.to_numpy())
"""))

    # Section 12: Create a Realistic Dataset
    cells.append(('markdown', """## 12. Synthetic Generation of a Realistic 5,000+ Row Dataset

To practice real-world exploratory data analysis, we need a realistic business dataset that reflects actual operational characteristics:
* Target size: **5,500 records** (exceeding the 5,000 requirement).
* **12 Business Features:**
  1. `customer_id`: Unique identifier (with a controlled number of duplicate rows to simulate multi-system sync glitches).
  2. `name`: Customer full name.
  3. `age`: Customer age (with realistic demographics and missing values).
  4. `gender`: Customer gender (`Male`, `Female`, `Non-Binary`, and `Unknown`).
  5. `city`: City location (`Lahore`, `Karachi`, `Islamabad`, `Peshawar`, `Quetta`, `Faisalabad`, `Multan`).
  6. `income`: Annual income in USD (positively skewed log-normal distribution).
  7. `monthly_spending`: Average monthly expenditure (strongly correlated with income).
  8. `purchase_frequency`: Number of purchases made per quarter.
  9. `credit_score`: Standard FICO-like credit score ($300 - 850$).
  10. `signup_date`: ISO registration date string (`YYYY-MM-DD`).
  11. `customer_segment`: Marketing classification (`Bronze`, `Silver`, `Gold`, `Platinum`).
  12. `satisfaction_score`: CSAT score from $1.0$ to $5.0$ (with injected missing ratings).

Let us generate this dataset deterministically using NumPy seed 42.
"""))

    cells.append(('code', """# Deterministic Generation of Realistic 5,500 Customer Records
rng = np.random.default_rng(42)
n_samples = 5500

# 1. Names and Customer IDs
first_names = ["Ali", "Sara", "Ahmed", "Fatima", "Bilal", "Zainab", "Hamza", "Ayesha", "Omar", "Mariam", 
               "Tariq", "Hina", "Usman", "Sana", "Kashif", "Nida", "Rehan", "Sadia", "Adnan", "Mehwish"]
last_names = ["Khan", "Malik", "Sheikh", "Chaudhry", "Raza", "Qureshi", "Bhatti", "Syed", "Javed", "Mirza", 
              "Abbasi", "Farooq", "Akhtar", "Gill", "Iqbal", "Shah", "Gondal", "Dar", "Butt", "Lodhi"]

chosen_first = rng.choice(first_names, size=n_samples)
chosen_last = rng.choice(last_names, size=n_samples)
customer_names = [f"{f} {l}" for f, l in zip(chosen_first, chosen_last)]

# Incur ~50 duplicate customer IDs to simulate real-world ETL issues
base_ids = np.arange(10001, 10001 + n_samples - 50)
duplicate_ids = rng.choice(base_ids[:500], size=50, replace=False)
customer_ids = np.concatenate([base_ids, duplicate_ids])
rng.shuffle(customer_ids)

# 2. Demographic features
ages = rng.integers(18, 72, size=n_samples).astype(float)
# Inject ~120 missing ages (NaN)
age_nan_idx = rng.choice(n_samples, size=120, replace=False)
ages[age_nan_idx] = np.nan

genders = rng.choice(["Male", "Female", "Non-Binary", "Other"], size=n_samples, p=[0.48, 0.47, 0.03, 0.02])

cities = rng.choice(["Lahore", "Karachi", "Islamabad", "Peshawar", "Faisalabad", "Multan", "Quetta"],
                    size=n_samples, p=[0.28, 0.32, 0.15, 0.08, 0.07, 0.06, 0.04])

# 3. Financial features (Log-normal distribution for income, correlated spending)
log_income = rng.normal(10.8, 0.65, size=n_samples)
income = np.round(np.exp(log_income), -2)  # Rounded to nearest 100

# Monthly spending is correlated with income + noise
monthly_spending = np.round((income / 12) * rng.uniform(0.12, 0.45, size=n_samples) + rng.normal(100, 50, size=n_samples), 2)
# Ensure non-negative
monthly_spending = np.clip(monthly_spending, 15.0, None)

purchase_freq = rng.poisson(lam=6, size=n_samples) + 1

credit_scores = np.clip(np.round(rng.normal(680, 75, size=n_samples)).astype(float), 300, 850)
# Inject ~80 missing credit scores
credit_nan_idx = rng.choice(n_samples, size=80, replace=False)
credit_scores[credit_nan_idx] = np.nan

# 4. Dates and Segments
date_pool = pd.date_range('2020-01-01', '2024-12-31').strftime('%Y-%m-%d').values
signup_dates = rng.choice(date_pool, size=n_samples).tolist()

segments = rng.choice(["Bronze", "Silver", "Gold", "Platinum"], size=n_samples, p=[0.45, 0.30, 0.18, 0.07])

# Satisfaction CSAT (1.0 to 5.0) with some missing entries
csat = np.clip(np.round(rng.normal(3.8, 0.9, size=n_samples), 1), 1.0, 5.0)
csat_nan_idx = rng.choice(n_samples, size=210, replace=False)
csat[csat_nan_idx] = np.nan

# Construct the Master DataFrame
raw_df = pd.DataFrame({
    "customer_id": customer_ids,
    "name": customer_names,
    "age": ages,
    "gender": genders,
    "city": cities,
    "income": income,
    "monthly_spending": monthly_spending,
    "purchase_frequency": purchase_freq,
    "credit_score": credit_scores,
    "signup_date": signup_dates,
    "customer_segment": segments,
    "satisfaction_score": csat
})

print("Master DataFrame Successfully Generated!")
print(f"Total Rows    : {raw_df.shape[0]:,}")
print(f"Total Columns : {raw_df.shape[1]}")
print(f"Memory Usage  : {raw_df.memory_usage(deep=True).sum() / 1024:.2f} KB")
"""))

    # Section 13: DataFrame Inspection
    cells.append(('markdown', """## 13. DataFrame Inspection: Why `head()` Alone Is Not Enough

Beginners often make the fatal mistake of running `df.head()` and assuming they understand their dataset.

`df.head()` shows you only the top 5 rows. It cannot tell you:
* What data types were inferred by Pandas (e.g., did an ID column parse as a float? Did dates parse as strings?).
* Whether missing values lurk in the middle or bottom rows.
* Whether extreme outliers or invalid negative numbers exist in row 3,000.
* How much RAM the DataFrame occupies.

### The Professional Inspection Arsenal:
* `df.head(n)`: First $n$ rows.
* `df.tail(n)`: Last $n$ rows (reveals EOF anomalies, trailing summaries).
* `df.sample(n)`: $n$ randomly drawn rows (unbiased cross-section of data).
* `df.info()`: Critical diagnostic summary of column names, non-null counts, dtypes, and memory usage.
* `df.describe()`: Summary statistics for numerical (and optionally categorical) columns.
"""))

    cells.append(('code', """print("--- 1. First 3 Rows (df.head(3)) ---")
display(raw_df.head(3))

print("\\n--- 2. Last 3 Rows (df.tail(3)) ---")
display(raw_df.tail(3))

print("\\n--- 3. Random Sample of 3 Rows (df.sample(3, random_state=42)) ---")
display(raw_df.sample(3, random_state=42))

print("\\n--- 4. Comprehensive Schema & Null Diagnostic (df.info()) ---")
raw_df.info()

print("\\n--- 5. Numerical Descriptive Statistics (df.describe()) ---")
display(raw_df.describe().round(2))

print("\\n--- 6. Categorical Descriptive Statistics (df.describe(include=['object'])) ---")
display(raw_df.describe(include=['object']))
"""))

    # Section 14: Dataset Exploration Workflow
    cells.append(('markdown', """## 14. The Professional 10-Step Dataset Exploration Workflow

Whenever you open an unfamiliar dataset in your career—whether on Kaggle, in production ETL, or in a client audit—execute this standard 10-step exploratory protocol:

```text
  ┌────────────────────────────────────────────────────────────────┐
  │         10-STEP PROFESSIONAL DATASET EXPLORATION WORKFLOW      │
  ├────────────────────────────────────────────────────────────────┤
  │  1. Shape Verification     : Exact row and column count        │
  │  2. Column Inventory       : Examine all column names & spacing │
  │  3. Data Types Audit       : Compare physical vs semantic types │
  │  4. Head & Tail Inspection : Visual check of boundary rows     │
  │  5. Random Sampling        : Unbiased sample cross-section      │
  │  6. Missing Value Audit    : Count & percentage nulls per col  │
  │  7. Duplicate Detection    : Duplicate rows & duplicate IDs     │
  │  8. Cardinality & Uniques  : Number of unique values per column │
  │  9. Numerical Summary      : Min, max, quartiles, mean, median  │
  │ 10. Categorical Frequency  : Mode, categories, distributions    │
  └────────────────────────────────────────────────────────────────┘
```

Let us execute this complete checklist in code:
"""))

    cells.append(('code', """print("=== 10-STEP EXPLORATORY AUDIT OF raw_df ===\\n")

# Step 1: Shape
print(f"Step 1: Shape -> Rows: {raw_df.shape[0]:,}, Columns: {raw_df.shape[1]}")

# Step 2: Columns
print(f"Step 2: Columns -> {list(raw_df.columns)}")

# Step 3: Data Types
print(f"Step 3: Data Types ->\\n{raw_df.dtypes}\\n")

# Step 4: Missing Values Count & Percentage
missing_count = raw_df.isna().sum()
missing_pct = (raw_df.isna().mean() * 100).round(2)
missing_summary = pd.DataFrame({"Missing_Count": missing_count, "Missing_Percent": missing_pct})
print("Step 6: Missing Values Audit (Filtered to columns with nulls):")
print(missing_summary[missing_summary["Missing_Count"] > 0])

# Step 7: Duplicates
exact_dupes = raw_df.duplicated().sum()
id_dupes = raw_df.duplicated(subset=["customer_id"]).sum()
print(f"\\nStep 7: Duplicates -> Exact Duplicate Rows: {exact_dupes} | Duplicate Customer IDs: {id_dupes}")

# Step 8: Cardinality
print("\\nStep 8: Cardinality (Unique values per column):")
print(raw_df.nunique())
"""))

    return cells
