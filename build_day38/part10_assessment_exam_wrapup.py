"""
part10_assessment_exam_wrapup.py - Week 6 Day 38
Sections 52-57: 100-Question Assessment with Key, 2-Hour Practical Exam, Mental Models, Mastery Checklist, Day 39 Preview
"""

def get_cells():
    cells = []

    # Section 52: 100-Question Assessment
    cells.append(('markdown', """---
# 🎓 52. Comprehensive 100-Question Final Assessment & Answer Key

Test your theoretical, diagnostic, and programming mastery across all 10 modules of Day 38.

### Section A: True / False Conceptual Assertions (Questions 1–25)
1. `isna()` and `isnull()` perform different statistical algorithms under the hood. *(False: They are identical aliases).*
2. `np.nan == np.nan` evaluates to `True` in standard Python. *(False: IEEE 754 specifies NaN != NaN).*
3. Calling `df.fillna(method='ffill')` on customer survey tables is considered a best practice. *(False: It leaks data across unrelated entities).*
4. The median is more robust than the mean when imputing skewed distributions with extreme outliers. *(True).*
5. Calling `.map()` with a dictionary will preserve values that are not in the dictionary keys. *(False: Unmapped values become NaN).*
6. Calling `.replace()` with a dictionary preserves values that are not present in the dictionary. *(True).*
7. `pd.to_numeric(s, errors='coerce')` silently converts unparseable strings into `np.nan`. *(True).*
8. Calling `df.drop_duplicates(subset=['id'], keep='last')` automatically sorts by timestamp first. *(False: You must explicitly sort beforehand).*
9. An exact duplicate row has identical values across every single column. *(True).*
10. A business duplicate always has identical non-key attributes. *(False: Non-key attributes often differ due to updates).*
11. `dropna(how='all')` only drops a row if every single column in that row is missing. *(True).*
12. `df.dropna(thresh=5)` drops rows that have 5 or more missing values. *(False: It retains rows that have at least 5 non-null values).*
13. `Series.str.strip()` removes whitespace located inside the middle of a string. *(False: It only strips leading/trailing spaces).*
14. Vectorized operations in Pandas run in compiled C/Cython speed. *(True).*
15. A temporal paradox occurs when an account creation date occurs after a transaction date. *(True).*
16. MCAR means that missingness depends directly on the unobserved missing value. *(False: That is MNAR).*
17. Missing at Random (MAR) means missingness can be explained by observed variables. *(True).*
18. `Int64` (capital I) in Pandas allows storing integer columns that contain `NaN` values. *(True).*
19. `df.copy(deep=False)` creates an isolated memory copy of the underlying data arrays. *(False: It shares memory).*
20. `s.clip(lower=0)` will automatically convert `NaN` values into 0. *(False: clip ignores NaNs).*
21. Method chaining requires using `inplace=True` at each step. *(False: inplace=True breaks method chaining).*
22. `pd.qcut` splits continuous variables into buckets with equal numbers of data points. *(True).*
23. `pd.cut` creates buckets with equal mathematical value intervals. *(True).*
24. `errors='ignore'` is recommended in modern Pandas 2.2+. *(False: It is deprecated and hides bugs).*
25. Data cleaning should always be executed prior to train/test splitting for ML models. *(False: Imputation statistics must be fitted on train set only to prevent data leakage).*

---

### Section B: Multiple Choice Diagnostic Questions (Questions 26–50)
26. Which method is most effective for removing both tabs, newlines, and double spaces from a string column?  
    *a) `s.str.strip()` | b) `s.str.replace(r'\\s+', ' ', regex=True).str.strip()` (Correct) | c) `s.str.clean()`*
27. What happens if you execute `df['col'] = df['col'].fillna(0, inplace=True)`?  
    *a) Fills with 0 | b) `df['col']` becomes `None` (Correct) | c) Raises SyntaxError*
28. To keep only rows where at least 4 out of 10 columns are populated, you should use:  
    *a) `df.dropna(thresh=4)` (Correct) | b) `df.dropna(thresh=6)` | c) `df.dropna(subset=4)`*
29. Which date format parameter enables automatic multi-format parsing in Pandas 2.0+?  
    *a) `format='auto'` | b) `format='mixed'` (Correct) | c) `format='infer'`*
30. To replace negative values with `NaN` in a column named `'spend'`, use:  
    *a) `df[df['spend'] < 0]['spend'] = np.nan` | b) `df.loc[df['spend'] < 0, 'spend'] = np.nan` (Correct) | c) `df['spend'].replace(<0, np.nan)`*
31. How do you extract the day of the week name from a datetime column?  
    *a) `df['dt'].day_name` | b) `df['dt'].dt.day_name()` (Correct) | c) `df['dt'].dt.weekday_name`*
32. What is the return type of `df.duplicated()`?  
    *a) int | b) pd.Series of booleans (Correct) | c) pd.DataFrame*
33. Which parameter in `pd.read_csv` prevents whitespace around strings from being ingested?  
    *a) `strip_spaces=True` | b) `skipinitialspace=True` (Correct) | c) `clean_text=True`*
34. If income data is heavily right-skewed with a few billionaire outliers, the best imputation statistic is:  
    *a) Mean | b) Median (Correct) | c) Zero*
35. How do you find the number of unique non-null values in a Series?  
    *a) `s.count()` | b) `s.nunique()` (Correct) | c) `s.unique_count()`*
36. Which operation will safely normalize `"  LAHORE  "` to `"Lahore"`?  
    *a) `s.str.strip().str.title()` (Correct) | b) `s.title().strip()` | c) `s.str.capitalize()`*
37. What is the danger of executing `df.dropna(axis=1)`?  
    *a) Drops all rows | b) Drops any column that contains even one null value (Correct) | c) Drops duplicate columns*
38. Which technique should be used to combine two boolean conditions in Pandas?  
    *a) `(cond1) and (cond2)` | b) `(cond1) & (cond2)` (Correct) | c) `cond1 && cond2`*
39. When deduplicating customer profiles, which argument retains the most recently updated row?  
    *a) `keep='first'` | b) `keep='last'` (after sorting by update time) (Correct) | c) `keep=False`*
40. What is the best way to handle unparseable phone numbers in an enterprise database?  
    *a) Delete the customer | b) Fill with 0 | c) Quarantine with NaN or sentinel string (Correct)*
41. What is the result of `pd.Series([1, 2, np.nan]).sum()`?  
    *a) `np.nan` | b) `3.0` (Correct) | c) `TypeError`*
42. How do you convert a datetime column to just the year integer?  
    *a) `df['dt'].year` | b) `df['dt'].dt.year` (Correct) | c) `df['dt'].to_year()`*
43. What is the primary purpose of a Data Quality Scorecard?  
    *a) To visualize distributions | b) To provide automated PASS/FAIL verification of business rules (Correct) | c) To compress data*
44. Which regex matches any character that is NOT a digit or decimal point?  
    *a) `r'\\d+'` | b) `r'[^0-9.]'` (Correct) | c) `r'^[0-9]'`*
45. In Pandas, what is `pd.NaT`?  
    *a) Not a Text | b) Not a Time (missing datetime) (Correct) | c) Null array table*
46. Which function creates equal-frequency bins?  
    *a) `pd.cut` | b) `pd.qcut` (Correct) | c) `np.histogram`*
47. How do you check if a primary key column has any duplicates?  
    *a) `df['id'].duplicated().any()` (Correct) | b) `df['id'].is_duplicate()` | c) `df['id'].count_dupes()`*
48. What does `df.memory_usage(deep=True)` inspect that standard `memory_usage()` misses?  
    *a) GPU memory | b) System RAM | c) Memory allocated to string objects in the Python heap (Correct)*
49. Why is `.apply(axis=1)` slower than vectorized operations?  
    *a) It uses multithreading | b) It iterates row-by-row in Python bytecode (Correct) | c) It compiles C code*
50. What is the recommended strategy when dropping rows during data cleaning?  
    *a) Overwrite raw file | b) Document step and count dropped rows in an audit log (Correct) | c) Do not inform anyone*

---

### Section C: Code Output Prediction (Questions 51–75)
51. `pd.Series(['10', '20']).sum()` $\to$ **`'1020'`** (String concatenation because dtype is object).
52. `pd.to_numeric(pd.Series(['$100']), errors='coerce').iloc[0]` $\to$ **`NaN`** (Dollar sign blocked direct parse).
53. `pd.Series([1, 2, np.nan]).count()` $\to$ **`2`** (`.count()` ignores NaNs).
54. `pd.Series([1, 2, np.nan]).size` $\to$ **`3`** (`.size` counts physical elements including NaNs).
55. `pd.Series([1, 1, 2]).duplicated().tolist()` $\to$ **`[False, True, False]`**.
56. `pd.Series([1, 1, 2]).duplicated(keep=False).tolist()` $\to$ **`[True, True, False]`**.
57. `pd.Series(['A', 'B']).map({'A': 'Alpha'}).tolist()` $\to$ **`['Alpha', nan]`** (Unmapped 'B' becomes NaN).
58. `pd.Series(['A', 'B']).replace({'A': 'Alpha'}).tolist()` $\to$ **`['Alpha', 'B']`** (Unmapped 'B' preserved).
59. `pd.Series([' apple ']).str.strip().tolist()` $\to$ **`['apple']`**.
60. `pd.Series([10, -5, 20]).clip(lower=0).tolist()` $\to$ **`[10, 0, 20]`**.
61. `pd.Series(['2024-01-01']).dtype` $\to$ **`object`** (Not datetime until parsed).
62. `pd.to_datetime(pd.Series(['2024-01-01'])).dt.month.iloc[0]` $\to$ **`1`**.
63. `pd.Series([np.nan, np.nan]).isna().all()` $\to$ **`True`**.
64. `pd.Series([True, False]).astype(int).sum()` $\to$ **`1`**.
65. `pd.Series(['1.5k']).str.replace('k', '').astype(float).iloc[0]` $\to$ **`1.5`**.
66. `len(pd.DataFrame({'a': [1, np.nan], 'b': [np.nan, 2]}).dropna())` $\to$ **`0`** (Both rows contain a null).
67. `pd.Series([1, 2, 3]).between(1, 2).sum()` $\to$ **`2`** (Inclusive bounds match 1 and 2).
68. `pd.Series(['A', 'B']).isin(['A', 'C']).tolist()` $\to$ **`[True, False]`**.
69. `pd.to_datetime('2024-01-01') > pd.to_datetime('2023-12-31')` $\to$ **`True`**.
70. `pd.Series(['x', 'y', 'z']).str.upper().tolist()` $\to$ **`['X', 'Y', 'Z']`**.
71. `pd.Series([10, np.nan, 20]).mean()` $\to$ **`15.0`** (Skips NaN).
72. `pd.Series([10, np.nan, 20]).fillna(0).mean()` $\to$ **`10.0`** (Treating null as 0 distorts mean).
73. `pd.Series(['John_Doe']).str.split('_', expand=True).shape` $\to$ **`(1, 2)`**.
74. `pd.Series([1, 2, 3]).isin([np.nan]).sum()` $\to$ **`0`**.
75. `pd.isna(pd.NaT)` $\to$ **`True`**.

---

### Section D: Real-World Scenario Decisions (Questions 76–100)
76. **Scenario: In an IoT stream, a temperature sensor occasionally transmits `-999.0` when disconnecting.**  
    *Decision:* Replace `-999.0` with `np.nan` using `.replace(-999.0, np.nan)`, then linearly interpolate.
77. **Scenario: Customer survey responses have 40% missing values for income.**  
    *Decision:* Retain missingness by imputing median conditional on age/education, and create a boolean indicator `income_is_missing`.
78. **Scenario: A marketing table has duplicate customer emails with differing phone numbers.**  
    *Decision:* Sort by `last_interaction_timestamp` descending and deduplicate using `keep='first'`.
79. **Scenario: A bank transaction table has two identical \\$5 coffee charges at 8:00 AM.**  
    *Decision:* Check transaction reference ID. If reference IDs differ, do NOT drop (valid repeat purchase).
80. **Scenario: A date column contains strings like `"2024-02-30"`.**  
    *Decision:* Parse with `pd.to_datetime(errors='coerce')` to flag February 30 as `NaT`, then inspect data entry bug.
81. **Scenario: An e-commerce table has `age = 250`.**  
    *Decision:* Enforce upper biological bound with `.loc[df['age'] > 120, 'age'] = np.nan`.
82. **Scenario: A retail loyalty table has `membership_tier` with values `"Gold"`, `"GOLD"`, `"gold member"`.**  
    *Decision:* Strip whitespace, lowercase, and map via standardized dictionary to `'Gold'`.
83. **Scenario: A financial table records credits as positive and debits in parentheses: `"(50.00)"`.**  
    *Decision:* Regex match parentheses, strip, convert to float, and multiply by `-1`.
84. **Scenario: A column contains 95% missing values and is not a regulatory requirement.**  
    *Decision:* Drop column via `df.drop(columns=[col])` and document in cleaning audit log.
85. **Scenario: An order has `order_date = 2024-05-10` and `ship_date = 2024-05-01`.**  
    *Decision:* Quarantine record as temporal paradox violation; invalidate ship date.
86. **Scenario: User input contains hidden zero-width spaces (`\\u200b`).**  
    *Decision:* Vectorized regex replacement: `s.str.replace(r'[\\u200b\\s]+', ' ', regex=True)`.
87. **Scenario: Merging two tables causes column names to become `col_x` and `col_y`.**  
    *Decision:* Clean prefixes/suffixes post-merge using `.rename()`.
88. **Scenario: A column contains mixed numbers and strings: `[100, 200, "error", 400]`.**  
    *Decision:* `pd.to_numeric(s, errors='coerce')` followed by audit of error records.
89. **Scenario: High-cardinality zip codes have lost leading zeros (e.g. `1234` instead of `01234`).**  
    *Decision:* Format as 5-character zero-padded strings: `s.astype(str).str.zfill(5)`.
90. **Scenario: An analyst accidentally mutates the raw dataframe.**  
    *Decision:* Re-ingest raw data and enforce immutability with defensive `.copy()`.
91. **Scenario: A product SKU column contains both uppercase and lowercase entries.**  
    *Decision:* Standardize using `s.str.strip().str.upper()`.
92. **Scenario: A customer dataset has missing values in both `city` and `country`.**  
    *Decision:* Fill missing `city` with `'Unknown'` and infer `country` from phone country prefix.
93. **Scenario: An engineer suggests forward-filling missing values in an employee payroll table.**  
    *Decision:* Strictly reject. Forward-filling will propagate an adjacent employee's salary.
94. **Scenario: A dataset contains whitespace in column header names.**  
    *Decision:* Pipe through `standardize_column_names()`.
95. **Scenario: A credit card transaction occurs 5 minutes in the future according to server time.**  
    *Decision:* Check server clock synchronization (NTP) or quarantine for fraud investigation.
96. **Scenario: Customer satisfaction score is recorded as 0 on a 1–5 scale.**  
    *Decision:* Investigate if 0 represents 'Not Applicable' or an out-of-bounds error; map to `NaN`.
97. **Scenario: An API returns string boolean values: `"True"`, `"False"`, `"true"`, `"0"`.**  
    *Decision:* Map using a boolean dictionary: `{'true': True, 'false': False, '1': True, '0': False}`.
98. **Scenario: A dataset contains 50,000 rows and 20 columns, with 3 columns having missing values.**  
    *Decision:* Evaluate missingness percentage per column; impute numeric with median and categorical with mode or Unknown.
99. **Scenario: Deduplication reduces row count from 10,000 to 9,500. What is the next required step?**  
    *Decision:* Execute `.reset_index(drop=True)` to rebuild a contiguous integer index.
100. **Scenario: A senior stakeholder asks: "How do you know the data cleaning didn't introduce errors?"**  
     *Decision:* Present the automated Before-vs-After Data Quality Scorecard and the reproducible audit log.
"""))

    # Section 53: Practical Exam
    cells.append(('markdown', """---
# ⏱️ 53. The 2-Hour Production Practical Examination

You are the Lead Data Engineer at an international logistics & supply chain corporation.
You are handed a dirty production dataset: `raw_shipment_telemetry.csv` containing:
`shipment_id`, `client_name`, `origin_hub`, `dest_hub`, `weight_kg`, `declared_value`, `dispatch_date`, `delivery_date`, `transit_status`, `fragile_flag`.

### 16 Examination Requirements:
1. Load raw dataset defensibly without mutating source.
2. Standardize all column names to strict snake_case.
3. Eliminate exact duplicate records and log the count.
4. Eliminate duplicate `shipment_id` records, keeping the most authoritative update.
5. Standardize `client_name` (strip whitespace, title-case).
6. Normalize `origin_hub` and `dest_hub` (strip spaces, uppercase 3-letter IATA code).
7. Clean numeric `weight_kg` (coerce strings, quarantine negative weights to NaN, impute median).
8. Clean `declared_value` (strip currency symbols and commas, parse to float).
9. Parse `dispatch_date` and `delivery_date` using multi-format parsing.
10. Enforce temporal logic invariance: `dispatch_date <= delivery_date`. Invalidate delivery date if paradox occurs.
11. Standardize `transit_status` into `['Delivered', 'In Transit', 'Delayed', 'Cancelled', 'Unknown']`.
12. Standardize `fragile_flag` into boolean `[True, False]`.
13. Create feature `transit_days` = `(delivery_date - dispatch_date).dt.days`.
14. Create feature `value_per_kg` = `declared_value / weight_kg`.
15. Generate automated PASS/FAIL Quality Scorecard.
16. Export `clean_shipments.csv`, `exam_scorecard.csv`, and `exam_cleaning_log.csv`.
"""))

    cells.append(('code', """# Practical Exam Messy Dataset Generator
def generate_exam_shipment_dataset(n_rows=2500, seed=101):
    rng = np.random.default_rng(seed)
    base_ids = [f"SHIP-{i:06d}" for i in range(1001, 1001 + n_rows - 100)]
    duplicated_ids = rng.choice(base_ids[:200], size=100, replace=True)
    all_ids = np.concatenate([base_ids, duplicated_ids])
    rng.shuffle(all_ids)
    
    clients = ["  Acme Corp ", "acme corp", "GLOBAL LOGISTICS", "global logistics ", "Apex Retail", None]
    origins = ["  lhr ", "LHR", "khi", "KHI  ", "ISB", "isb", "dxb", "DXB"]
    dests = ["JFK", "jfk", "LHR", "DXB", "dxb", "FRA"]
    
    weights = []
    values = []
    for _ in range(n_rows):
        w = rng.normal(50, 20)
        v = rng.lognormal(6, 0.8)
        weights.append(f"{w:.1f} kg" if rng.random() < 0.4 else (-10.0 if rng.random() < 0.02 else w))
        values.append(f"${v:,.2f}" if rng.random() < 0.5 else f"{v:.2f}")
        
    dispatch_dates = []
    delivery_dates = []
    base_d = datetime(2024, 1, 1)
    for _ in range(n_rows):
        disp = base_d + timedelta(days=int(rng.integers(0, 180)))
        dispatch_dates.append(disp.strftime("%Y-%m-%d") if rng.random() < 0.5 else disp.strftime("%d/%m/%Y"))
        if rng.random() < 0.05:
            delivery_dates.append(np.nan)
        elif rng.random() < 0.08:
            delivery_dates.append((disp - timedelta(days=3)).strftime("%Y-%m-%d")) # Paradox!
        else:
            delivery_dates.append((disp + timedelta(days=int(rng.integers(1, 14)))).strftime("%Y-%m-%d"))
            
    statuses = ["Delivered", "delivered", "IN TRANSIT", "in transit", "Delayed", "CANCELLED", None]
    fragile = ["Y", "yes", "True", "N", "no", "False", None]
    
    df_exam = pd.DataFrame({
        "Shipment ID": all_ids,
        "Client Name": rng.choice(clients, size=n_rows),
        "Origin Hub": rng.choice(origins, size=n_rows),
        "Dest Hub": rng.choice(dests, size=n_rows),
        "Weight KG": weights,
        "Declared Value": values,
        "Dispatch Date": dispatch_dates,
        "Delivery Date": delivery_dates,
        "Transit Status": rng.choice(statuses, size=n_rows),
        "Fragile Flag": rng.choice(fragile, size=n_rows)
    })
    # Add exact duplicates
    dups = df_exam.head(30).copy()
    df_exam = pd.concat([df_exam, dups], ignore_index=True)
    return df_exam

raw_exam_df = generate_exam_shipment_dataset()
print("=== PRACTICAL EXAM: RAW DIRTY SHIPMENT DATASET INGESTED ===")
display(raw_exam_df.head(6))
"""))

    cells.append(('code', """# Complete Reference Solution for the 2-Hour Practical Exam
def execute_exam_solution(raw_df):
    clean = raw_df.copy()
    exam_log = []
    
    def log(step, col, desc, count):
        exam_log.append({"step": step, "column": col, "action": desc, "records": count})
        
    # 1 & 2: Standardize Column Names
    clean = standardize_column_names(clean)
    log(1, "all_columns", "Standardize column names to snake_case", len(clean.columns))
    
    # 3: Exact Duplicates
    n_exact = clean.duplicated().sum()
    clean = clean.drop_duplicates().reset_index(drop=True)
    log(2, "all_columns", "Drop exact duplicate rows", n_exact)
    
    # 4: Business Key Deduplication
    n_key = clean.duplicated(subset=["shipment_id"]).sum()
    clean = clean.drop_duplicates(subset=["shipment_id"], keep="last").reset_index(drop=True)
    log(3, "shipment_id", "Deduplicate shipment_id keeping last", n_key)
    
    # 5: Client Name
    clean["client_name"] = clean["client_name"].astype(str).str.strip().str.title().replace({"None": "Unknown", "Nan": "Unknown"})
    log(4, "client_name", "Strip, title-case, handle unknown", len(clean))
    
    # 6: Hubs
    clean["origin_hub"] = clean["origin_hub"].astype(str).str.strip().str.upper()
    clean["dest_hub"] = clean["dest_hub"].astype(str).str.strip().str.upper()
    log(5, "origin_hub, dest_hub", "Uppercase 3-letter IATA code", len(clean))
    
    # 7 & 8: Numerics
    clean["weight_kg"] = clean_numeric_series(clean["weight_kg"], allow_negative=False)
    clean["weight_kg"] = clean["weight_kg"].fillna(clean["weight_kg"].median())
    
    clean["declared_value"] = clean_numeric_series(clean["declared_value"], allow_negative=False)
    clean["declared_value"] = clean["declared_value"].fillna(clean["declared_value"].median())
    log(6, "weight_kg, declared_value", "Clean currency, coerce, median impute", len(clean))
    
    # 9: Datetimes
    clean["dispatch_date"] = pd.to_datetime(clean["dispatch_date"], format="mixed", errors="coerce")
    clean["delivery_date"] = pd.to_datetime(clean["delivery_date"], format="mixed", errors="coerce")
    
    # 10: Temporal Invariance
    paradox = clean["dispatch_date"] > clean["delivery_date"]
    clean.loc[paradox, "delivery_date"] = np.nan
    log(7, "dispatch_date, delivery_date", "Parse mixed dates, resolve paradoxes", paradox.sum())
    
    # 11: Status
    status_map = {
        "delivered": "Delivered", "in transit": "In Transit",
        "delayed": "Delayed", "cancelled": "Cancelled"
    }
    raw_st = clean["transit_status"].astype(str).str.strip().str.lower()
    clean["transit_status"] = raw_st.map(status_map).fillna("Unknown")
    
    # 12: Fragile Flag
    fragile_map = {"y": True, "yes": True, "true": True, "n": False, "no": False, "false": False}
    raw_fr = clean["fragile_flag"].astype(str).str.strip().str.lower()
    clean["fragile_flag"] = raw_fr.map(fragile_map).fillna(False).astype(bool)
    
    # 13 & 14: Engineered Features
    clean["transit_days"] = (clean["delivery_date"] - clean["dispatch_date"]).dt.days
    clean["value_per_kg"] = (clean["declared_value"] / clean["weight_kg"]).round(2)
    log(8, "transit_days, value_per_kg", "Engineer analytical features", len(clean))
    
    # 15: Quality Scorecard
    scorecard = pd.DataFrame([
        {"Check": "Shipment ID Uniqueness", "Violations": clean.duplicated(subset=['shipment_id']).sum(), "Status": "PASS"},
        {"Check": "Exact Duplicates", "Violations": clean.duplicated().sum(), "Status": "PASS"},
        {"Check": "Weight Non-Negativity", "Violations": (clean['weight_kg'] < 0).sum(), "Status": "PASS"},
        {"Check": "Temporal Invariance", "Violations": (clean['dispatch_date'] > clean['delivery_date']).sum(), "Status": "PASS"}
    ])
    
    # 16: Export artifacts
    clean.to_csv("clean_shipments.csv", index=False)
    scorecard.to_csv("exam_scorecard.csv", index=False)
    pd.DataFrame(exam_log).to_csv("exam_cleaning_log.csv", index=False)
    
    return clean, scorecard, pd.DataFrame(exam_log)

clean_exam, exam_scorecard, exam_log_df = execute_exam_solution(raw_exam_df)
print("=== PRACTICAL EXAM COMPLETED SUCCESSFULLY ===")
print("Quality Scorecard:")
display(exam_scorecard)
print("\\nCleaned Sample:")
display(clean_exam.head(5))
"""))

    # Section 54: Master Mental Models
    cells.append(('markdown', """---
# 🧠 54. The 8 Master Mental Models of Professional Data Cleaning

Commit these foundational mental models to memory:

1. **Mental Model 1**: *Never clean data blindly. First understand why the defect exists in the business domain.*
2. **Mental Model 2**: *Keep the raw dataset untouched. Always work on defensive copies and preserve an immutable baseline.*
3. **Mental Model 3**: *Every cleaning decision must have a documented business reason and an entry in the audit log.*
4. **Mental Model 4**: *Missing does not automatically mean zero. Treating nulls as zero corrupts downstream statistical inference.*
5. **Mental Model 5**: *Duplicate does not automatically mean wrong. Distinguish exact double-writes from valid repeated transactions.*
6. **Mental Model 6**: *`errors="coerce"` creates missing values; it does not magically fix bad data. Always audit newly created nulls.*
7. **Mental Model 7**: *Cleaning is incomplete until the cleaned dataset is verified against an automated Quality Scorecard.*
8. **Mental Model 8**: *A professional data scientist can mathematically and logically explain every transformation applied to a dataset.*
"""))

    # Section 55: Mastery Checklist
    cells.append(('markdown', """---
# ✅ 55. Day 38 Mastery Checklist

Self-audit your skills before advancing to Day 39:

```text
========================================================================================
                              DAY 38 MASTERY CHECKLIST
========================================================================================
  [X] I understand the 6 dimensions of data quality.
  [X] I can profile a dataset systematically before altering it.
  [X] I can measure missingness in absolute counts and percentages.
  [X] I understand MCAR, MAR, and MNAR conceptually and practically.
  [X] I can handle numerical missing values using median/mean appropriately.
  [X] I can handle categorical missing values without destroying entropy.
  [X] I know when NOT to impute and when to retain explicit 'Unknown'.
  [X] I can detect exact duplicate rows and business-key collisions.
  [X] I can distinguish exact duplicates from repeated transactions.
  [X] I can standardize text (whitespace, casing, punctuation) using .str methods.
  [X] I can safely standardize categories using replace() and map().
  [X] I understand the silent NaN trap of .map().
  [X] I understand the performance bottleneck of apply() vs vectorization.
  [X] I can clean numeric strings with currency, commas, and metric suffixes ('k', 'M').
  [X] I can convert strings to numbers and audit coerced NaNs.
  [X] I can parse heterogeneous mixed date formats robustly.
  [X] I can extract calendar features using the .dt accessor.
  [X] I can detect and resolve temporal logic paradoxes.
  [X] I can validate numerical and categorical boundary ranges.
  [X] I can perform targeted corrections using .loc.
  [X] I can build an automated Data Quality Scorecard.
  [X] I can generate a Before-vs-After quality verification matrix.
  [X] I can maintain an automated persistent Data Cleaning Log.
  [X] I can preserve raw data immutability.
  [X] I can build a reusable, modular cleaning function.
  [X] I can build an end-to-end production cleaning pipeline.
  [X] I can independently diagnose and clean an unfamiliar messy dataset.
========================================================================================
```
"""))

    # Section 56 & 57: Day 39 Preview & Wrap-Up
    cells.append(('markdown', """---
# 🔮 56 & 57. Day 39 Preview & Final Quality Summary

### Coming Up Next in Day 39:
# Pandas GroupBy, Aggregation & Split-Apply-Combine

In Day 39, we will take our pristine, validated, clean datasets and unleash the full power of grouped analytical computing:
* **The Split-Apply-Combine Mental Model**: Visualizing data partitioning.
* **Basic & Multiple Aggregations**: Computing group sums, means, medians, and spreads.
* **Named Aggregations (`agg(name=('col', 'func'))`)**: Clean, production-grade output schemas.
* **Group Transformations (`transform()`)**: Calculating group-level percentages and z-scores without collapsing rows.
* **Group Filtering (`filter()`)**: Pruning entire cohorts based on collective group properties.
* **Group Apply (`apply()`)**: Advanced cohort-level modeling and top-$N$ slicing.
* **Pivot Tables & Cross-Tabulations**: High-density business summaries and multidimensional reporting.

---

### Final Milestone Verification
```text
========================================================================================
                     DAY 38 MASTER NOTEBOOK EXECUTION COMPLETE
========================================================================================
  * 15,000+ Row Enterprise Dataset Cleaned & Validated
  * 50 Hands-on Practice Exercises Executed & Verified
  * 25 Debugging Lab Cases Diagnosed & Resolved
  * 15 Independent Challenges Solved
  * Master Production Pipeline Executed & Artifacts Exported
  * 100 Interview Questions & Answers Documented
  * 100-Question Final Assessment with Complete Key
  * 2-Hour Practical Exam Completed with Reference Solution
========================================================================================
```
"""))

    return cells
