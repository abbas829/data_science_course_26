"""
part09_interview_mistakes_cheatsheet.py - Week 6 Day 38
Sections 49-51: 100 Interview Questions with Answers, 40 Common Mistakes, Complete Day 38 Cheat Sheet
"""

def get_cells():
    cells = []

    # Section 49: 100 Interview Questions
    cells.append(('markdown', """---
# 💼 49. 100 Comprehensive Pandas Data Cleaning Interview Questions & Answers

This encyclopedia contains **100 high-frequency technical interview questions** across 9 enterprise domains:
1. **Fundamentals (1–15)**
2. **Missing Values & Imputation (16–35)**
3. **Duplicates & Keys (36–45)**
4. **Text Normalization & Regex (46–55)**
5. **Numeric Sanitization & Coercion (56–65)**
6. **Temporal & Datetime Invariance (66–75)**
7. **Domain Validation & Integrity (76–85)**
8. **Feature Transformation & Vectorization (86–90)**
9. **Real-World Production Scenarios (91–100)**

---

### Category 1: Fundamentals (Questions 1–15)
1. **Q: What is the fundamental difference between data cleaning and data transformation?**  
   *A:* Data cleaning focuses on identifying and correcting errors, missingness, duplicates, and inconsistencies to restore baseline ground truth. Data transformation alters the structure, scale, or representation (e.g. log scaling, one-hot encoding, binning) to optimize the data for machine learning or reporting.
2. **Q: Why does Pandas assign the `object` dtype to a column containing both integers and the string `"50k"`?**  
   *A:* Pandas columns require homogeneous NumPy array types. Since strings cannot be stored in standard numeric C-types, Pandas falls back to an array of pointers to arbitrary Python objects (`object`), which destroys SIMD vectorization and increases memory usage.
3. **Q: What is the difference between shallow copy and deep copy in Pandas (`df.copy(deep=True)`)?**  
   *A:* A shallow copy (`deep=False`) creates a new DataFrame object but shares the underlying NumPy data arrays. Modifying values in a shallow copy alters the original DataFrame. A deep copy copies both the index and underlying data buffers, ensuring total immutability.
4. **Q: What is the difference between `inplace=True` and re-assigning `df = df.method()`?**  
   *A:* `inplace=True` attempts to modify the object in place, but in modern Pandas (2.0+) it is discouraged and largely deprecated because it often creates internal defensive copies anyway, prevents method chaining, and can trigger subtle `SettingWithCopy` bugs.
5. **Q: Explain the `SettingWithCopyWarning` and how to avoid it.**  
   *A:* It occurs during chained assignment (`df[mask]['col'] = val`), where Pandas cannot guarantee whether the sliced object is a view or a copy. If it is a copy, the assignment is lost. Avoid it by using `.loc[mask, 'col'] = val`.
6. **Q: How does Pandas 2.0+ PyArrow integration improve data cleaning?**  
   *A:* PyArrow backends provide native support for missing data across all primitive types (without casting integers to float), zero-copy string operations, and 5x to 10x faster parsing speeds.
7. **Q: How do you identify the total memory consumed by each column in a DataFrame?**  
   *A:* Use `df.memory_usage(deep=True)`. The `deep=True` flag inspects the actual Python heap memory used by strings rather than just pointer addresses.
8. **Q: Why should categorical columns with low cardinality be converted to `category` dtype?**  
   *A:* The `category` dtype replaces repeated strings with integer lookup keys, reducing memory footprint by up to 90% and accelerating grouping/sorting operations.
9. **Q: Can you perform arithmetic on a Series containing `NaN` values? What is the result?**  
   *A:* By default, arithmetic operators (`+`, `-`, `*`) propagate `NaN` (e.g. `5 + np.nan = np.nan`). However, Pandas methods like `.sum()` and `.mean()` skip missing values by default (`skipna=True`).
10. **Q: What is the difference between `None`, `np.nan`, and `pd.NA`?**  
    *A:* `None` is Python's singleton null. `np.nan` is an IEEE 754 floating-point standard representation (forces integer columns to float). `pd.NA` is Pandas' unified missing value indicator across integer, boolean, and string dtypes.
11. **Q: What happens when you sort a DataFrame containing `NaN` values?**  
    *A:* By default, `NaN` values are placed at the very end of the sorted output (`na_position='last'`). This can be modified to `na_position='first'`.
12. **Q: How do you check if two DataFrames are identical in both schema and data?**  
    *A:* Use `df1.equals(df2)`. This handles `NaN` equality correctly (`np.nan == np.nan` evaluates to False in standard Python, but `equals()` considers two NaNs in the same position equal).
13. **Q: How do you standardize column names containing special characters and spaces across 50 DataFrames?**  
    *A:* Pass a cleaning function through `.pipe()` or assign `df.columns = df.columns.str.strip().str.lower().str.replace(r'[^a-zA-Z0-9_]', '_', regex=True)`.
14. **Q: What is the risk of calling `df.dropna(how='any')` as your first cleaning step?**  
    *A:* If multiple columns have independent 2-5% missingness, `how='any'` drops every row with even one missing attribute, easily destroying 50% to 80% of a dataset.
15. **Q: Why is vectorization faster than Python loops in Pandas?**  
    *A:* Vectorized operations run pre-compiled C/Cython loops over contiguous memory blocks using SIMD CPU instructions, avoiding Python interpreter overhead, type-checking, and boxing.

---

### Category 2: Missing Values & Imputation (Questions 16–35)
16. **Q: Are `df.isna()` and `df.isnull()` functionally different?**  
    *A:* No. In Pandas source code, `isnull = isna`. They are 100% equivalent aliases.
17. **Q: What is the mathematical definition of MCAR (Missing Completely At Random)?**  
    *A:* The probability of an observation being missing is completely independent of both observed and unobserved variables: $P(M | Y_{obs}, Y_{mis}) = P(M)$.
18. **Q: What is MAR (Missing At Random)? Give a business example.**  
    *A:* The probability of missingness depends on observed features, but not on the missing value itself. Example: Younger customers (<25) report income less often than older customers, but within the <25 group, missingness is random.
19. **Q: What is MNAR (Missing Not At Random)? Why is it dangerous?**  
    *A:* Missingness depends directly on the unobserved missing value itself. Example: Ultra-wealthy individuals refuse to state their income on credit applications. Imputing with the overall median severely understates high-end wealth.
20. **Q: When should you impute with median rather than mean?**  
    *A:* When the feature distribution is skewed or contains extreme outliers (e.g. income, property prices, transaction amounts), because the median is resistant to extreme values.
21. **Q: When is mode imputation appropriate for categorical features?**  
    *A:* Only when missingness is tiny (<1-2%), MCAR, and one dominant category represents the overwhelming majority of records.
22. **Q: Why is creating a missingness indicator column (`df['col_is_na'] = df['col'].isna()`) beneficial for ML?**  
    *A:* It preserves the predictive signal of missingness (MNAR), allowing tree models or regressions to learn different patterns for entities that withhold information.
23. **Q: How does `df.fillna(method='ffill')` behave on non-time-series data?**  
    *A:* It corrupts data integrity by propagating an unrelated preceding customer's data into the current customer's record.
24. **Q: What does the `thresh` parameter in `df.dropna(thresh=k)` do?**  
    *A:* It specifies the minimum number of non-null values required for a row (or column) to be retained.
25. **Q: How do you forward-fill missing values within customer groups without bleeding across customers?**  
    *A:* Use `df.groupby('customer_id')['col'].ffill()`.
26. **Q: What does `df['col'].interpolate(method='linear')` do?**  
    *A:* It estimates missing values by computing a straight-line mathematical interpolation between the previous and subsequent valid numeric observations.
27. **Q: When should missing values be retained as an explicit `"Unknown"` category?**  
    *A:* When missingness is significant (>=5%) and represents an intentional user refusal or missing business state.
28. **Q: How can you visualize the correlation between missingness in column A and column B?**  
    *A:* Compute a nullity correlation matrix using `df.isna().corr()`.
29. **Q: What is data leakage during imputation? How do you prevent it?**  
    *A:* Computing the imputation statistic (e.g. mean or median) across the entire dataset prior to splitting into train/test sets leaks test distribution information. Always compute statistics exclusively on the training set.
30. **Q: How do you impute missing values using a group median in a single line?**  
    *A:* `df['val'] = df.groupby('group')['val'].transform(lambda g: g.fillna(g.median()))`.
31. **Q: What happens if an entire group consists solely of `NaN`s during group-level imputation?**  
    *A:* The group median evaluates to `NaN`. You must chain a fallback global imputation: `.fillna(global_median)`.
32. **Q: How do you identify the percentage of missing values across all columns simultaneously?**  
    *A:* `df.isna().mean() * 100`.
33. **Q: Why should financial accounts never be imputed with zero without explicit domain approval?**  
    *A:* In banking, a \\$0 balance represents an active account with zero funds; a `NaN` represents an unlinked or closed account. Imputing zero creates false liquidity assessments.
34. **Q: What is MICE (Multivariate Imputation by Chained Equations)?**  
    *A:* An advanced statistical algorithm that models each missing feature as a function of all other features in an iterative series of regression models.
35. **Q: How do you drop columns where more than 60% of data is missing?**  
    *A:* `df.dropna(thresh=len(df) * 0.40, axis=1)`.

---

### Category 3: Duplicates & Business Keys (Questions 36–45)
36. **Q: What is the default behavior of `df.drop_duplicates()`?**  
    *A:* It evaluates all columns across the row, retains the first occurrence (`keep='first'`), and removes exact subsequent matches.
37. **Q: What does `keep=False` do in `df.duplicated()`?**  
    *A:* It flags ALL occurrences of duplicated rows as `True`, enabling complete isolation of conflicting records.
38. **Q: What is the difference between an exact duplicate and a business duplicate?**  
    *A:* An exact duplicate is identical across 100% of columns. A business duplicate shares the same primary key (`customer_id`) but has differing non-key attributes due to system updates.
39. **Q: How do you ensure you keep the latest customer record when deduplicating on `customer_id`?**  
    *A:* Sort chronologically by timestamp (`df.sort_values('updated_at')`), then execute `df.drop_duplicates(subset=['customer_id'], keep='last')`.
40. **Q: In an e-commerce transaction table, why is two identical purchases 10 minutes apart NOT necessarily a duplicate?**  
    *A:* A customer may legitimately buy two identical units in separate checkout transactions. Deleting them undercounts revenue.
41. **Q: How do you detect duplicate records across multiple composite keys (e.g. `order_id` + `line_item_id`)?**  
    *A:* `df.duplicated(subset=['order_id', 'line_item_id'])`.
42. **Q: How do you identify whether any primary keys are duplicated without viewing the rows?**  
    *A:* `assert df['id'].is_unique` or `df['id'].duplicated().any()`.
43. **Q: What is the computational complexity of `drop_duplicates()` in Pandas?**  
    *A:* $O(N)$ average time complexity using internal hash tables.
44. **Q: How do you deduplicate a text column case-insensitively?**  
    *A:* Deduplicate against a normalized helper column: `df[~df['email'].str.lower().duplicated()]`.
45. **Q: Can `drop_duplicates()` modify the original DataFrame index?**  
    *A:* It preserves the original index values of the surviving rows. You should follow with `.reset_index(drop=True)` to maintain a contiguous integer index.

---

### Category 4: Text Normalization & Regex (Questions 46–55)
46. **Q: What is the difference between `.strip()`, `.lstrip()`, and `.rstrip()`?**  
    *A:* `.strip()` removes leading and trailing whitespace; `.lstrip()` removes leading (left) only; `.rstrip()` removes trailing (right) only.
47. **Q: How do you collapse multiple internal spaces into a single space in a text column?**  
    *A:* `df['col'].str.replace(r'\\s+', ' ', regex=True)`.
48. **Q: What is the difference between `.str.replace(regex=True)` and `.str.replace(regex=False)`?**  
    *A:* `regex=True` parses the pattern as a regular expression; `regex=False` performs exact literal character matching (faster for fixed characters like `$` or `,`).
49. **Q: How do you extract postal codes matching 5 digits from an address string?**  
    *A:* `df['address'].str.extract(r'\\b(\\d{5})\\b', expand=False)`.
50. **Q: Why does `.str` fail if the column dtype is `float64`?**  
    *A:* The `.str` accessor requires string/object dtypes. Cast first with `.astype(str)`.
51. **Q: How do you title-case names while preserving hyphenated surnames like "Smith-Jones"?**  
    *A:* Python's `.str.title()` handles hyphens correctly by capitalizing following word boundaries.
52. **Q: How do you test whether an email column matches standard RFC-compliant email structure?**  
    *A:* `df['email'].str.contains(r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\\.[a-zA-Z0-9-.]+$', regex=True)`.
53. **Q: What is the advantage of using regex capture groups in `.str.extract()`?**  
    *A:* It extracts isolated sub-components into separate DataFrame columns in a single vectorized pass.
54. **Q: How do you strip all non-ASCII characters from a dirty user-input field?**  
    *A:* `df['col'].str.replace(r'[^\\x00-\\x7F]+', '', regex=True)`.
55. **Q: What does `.str.pad(width=6, side='left', fillchar='0')` do?**  
    *A:* It zero-pads string representations of integers (e.g. converting `'42'` to `'000042'`).

---

### Category 5: Numeric Sanitization & Coercion (Questions 56–65)
56. **Q: What happens if `pd.to_numeric(s)` encounters a value like `"$100"`?**  
    *A:* It raises a `ValueError` unless `errors='coerce'` is specified, which converts it to `NaN`.
57. **Q: Why should you audit newly coerced `NaN`s immediately after `pd.to_numeric(errors='coerce')`?**  
    *A:* To confirm whether values were true missingness or valid numbers blocked by formatting bugs (e.g. European commas `12,50`).
58. **Q: How do you convert `"50k"` and `"1.2M"` to numeric in a vectorized manner?**  
    *A:* Multiply values matching the suffix by $1,000$ or $1,000,000$ respectively after stripping letters.
59. **Q: What is Winsorization, and how is it implemented in Pandas?**  
    *A:* Capping extreme values at fixed statistical percentiles (e.g. 1st and 99th): `df['col'].clip(lower=df['col'].quantile(0.01), upper=df['col'].quantile(0.99))`.
60. **Q: Why can an integer column not hold standard `np.nan` in legacy Pandas?**  
    *A:* `np.nan` is a float. Adding it to an int array forces type promotion to `float64`.
61. **Q: How does Pandas' `Int64` (capital I) differ from `int64`?**  
    *A:* `Int64` is an extension array that uses a separate boolean bitmask to store missing values without casting to float.
62. **Q: How do you identify negative values in columns where negative values are physically impossible?**  
    *A:* `invalid_mask = df['income'] < 0`.
63. **Q: How do you parse European decimal notation (`"1.250,50"`) into standard Python floats?**  
    *A:* `df['col'].str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)`.
64. **Q: How do you check for infinite values (`np.inf`) in numeric columns?**  
    *A:* `np.isinf(df['col']).sum()`.
65. **Q: What is the danger of using `.astype(int)` directly on a float column containing `NaN`s?**  
    *A:* It crashes with `ValueError: cannot convert float NaN to integer`.

---

### Category 6: Temporal & Datetime Invariance (Questions 66–75)
66. **Q: What does `format='mixed'` do in `pd.to_datetime()` (Pandas 2.0+)?**  
    *A:* It dynamically infers the datetime format on a row-by-row basis, enabling single-pass parsing of heterogeneous date strings.
67. **Q: What is `pd.NaT`?**  
    *A:* "Not a Time" — Pandas' missingness sentinel for datetime and timedelta dtypes.
68. **Q: What is the dayfirst trap in date parsing?**  
    *A:* `"01/05/2024"` is parsed as Jan 5 in the US but May 1 in the UK/Pakistan. Specify `dayfirst=True` to resolve ambiguity.
69. **Q: What is a temporal paradox, and how do you detect it?**  
    *A:* When a causally dependent event occurs before its prerequisite: `(df['signup_date'] > df['first_purchase_date']).sum() > 0`.
70. **Q: How do you extract the fiscal quarter from a datetime Series?**  
    *A:* `df['date'].dt.quarter`.
71. **Q: How do you calculate the difference between two timestamps in hours?**  
    *A:* `(df['end'] - df['start']).dt.total_seconds() / 3600.0`.
72. **Q: What is the difference between timezone-naive and timezone-aware datetimes?**  
    *A:* Timezone-naive datetimes have no designated geographic offset. Comparing naive with aware timestamps raises a `TypeError`.
73. **Q: How do you remove timezone information to make a Series timezone-naive?**  
    *A:* `df['date'].dt.tz_localize(None)`.
74. **Q: How do you filter records occurring strictly on weekends?**  
    *A:* `df[df['date'].dt.dayofweek >= 5]`.
75. **Q: How do you convert a Unix epoch integer timestamp in seconds to datetime?**  
    *A:* `pd.to_datetime(df['epoch'], unit='s')`.

---

### Category 7: Domain Validation & Integrity (Questions 76–85)
76. **Q: What is a data validation rule?**  
    *A:* An invariant domain assertion that must evaluate to True for every valid record (e.g. $0 \\le \\text{age} \\le 120$).
77. **Q: How do you validate that all categories in a column belong to a permitted whitelist?**  
    *A:* `assert df['tier'].isin(allowed_set).all()`.
78. **Q: What does `df['col'].between(a, b)` evaluate?**  
    *A:* A vectorized boolean check for $a \\le x \\le b$ (inclusive by default).
79. **Q: How do you validate foreign key integrity between an orders table and customers table?**  
    *A:* `orphans = df_orders[~df_orders['cust_id'].isin(df_customers['cust_id'])]`.
80. **Q: What is the purpose of an automated Data Quality Scorecard?**  
    *A:* To provide an automated, reproducible audit determining whether a dataset meets production acceptance criteria before triggering downstream ETL or training.
81. **Q: How do you verify that column percentages sum to 100 within floating-point tolerance?**  
    *A:* `np.isclose(df['share'].sum(), 100.0, atol=1e-3)`.
82. **Q: What is the difference between hard assertions (`assert`) and validation flags?**  
    *A:* Hard assertions halt the pipeline immediately. Validation flags tag suspicious rows with boolean columns so downstream business analysts can review them without crashing pipelines.
83. **Q: How do you check if a DataFrame contains any duplicate columns?**  
    *A:* `df.columns.duplicated().any()`.
84. **Q: Why should validation checks run on raw data before cleaning AND on cleaned data after cleaning?**  
    *A:* Pre-cleaning checks diagnose initial defect severity; post-cleaning checks verify that cleaning repaired defects without introducing side effects.
85. **Q: How do you detect data drift between training data and new incoming production data?**  
    *A:* Compare summary statistics (`mean`, `std`, `quantiles`) and run two-sample Kolmogorov-Smirnov tests across continuous features.

---

### Category 8: Feature Transformation & Vectorization (Questions 86–90)
86. **Q: What is the difference between `pd.cut()` and `pd.qcut()`?**  
    *A:* `pd.cut()` bins data into equal-width value intervals. `pd.qcut()` bins data into equal-frequency quantiles (equal number of samples per bucket).
87. **Q: Why is log-transformation (`np.log1p`) applied to financial data?**  
    *A:* To compress right-skewed distributions, stabilize variance, and normalize residuals for linear modeling (`log1p` handles zeros safely).
88. **Q: How does `np.select()` improve complex multi-condition branching?**  
    *A:* It evaluates condition-choice pairs in compiled C-speed, avoiding slow nested `apply()` or `if/else` statements.
89. **Q: What is Min-Max normalization formula, and how is it vectorized?**  
    *A:* $X_{norm} = (X - X_{min}) / (X_{max} - X_{min})$. In Pandas: `(s - s.min()) / (s.max() - s.min())`.
90. **Q: How do you implement method chaining with `.assign()` without referencing external variables?**  
    *A:* Use lambda functions inside `.assign()`: `df.assign(new_col=lambda d: d['a'] + d['b'])`.

---

### Category 9: Real-World Production Scenarios (Questions 91–100)
91. **Q: You ingest a 10M-row CSV that crashes your RAM. How do you clean it?**  
    *A:* Use chunked processing: `pd.read_csv('file.csv', chunksize=100000)`, clean each chunk, and stream to parquet.
92. **Q: A third-party API changes a category name without notifying your team. How does your pipeline catch it?**  
    *A:* A validation schema assertion raises an alert if unmapped categories appear: `if not df['category'].isin(known_categories).all(): send_alert()`.
93. **Q: An engineer suggests using `df.fillna(0)` across the entire table. How do you respond?**  
    *A:* Reject it. Filling missing values with zero distorts averages, creates false business records, and corrupts categorical fields.
94. **Q: Why should raw data files NEVER be modified in place?**  
    *A:* Mutating raw data destroys reproducibility, prevents debugging upstream pipeline errors, and violates regulatory compliance.
95. **Q: How do you handle a customer who has two different birthdates in two different system extracts?**  
    *A:* Establish a hierarchy of authoritative systems (e.g. government KYC identity extract overrides mobile app registration).
96. **Q: How do you maintain an audit log of row drops in production?**  
    *A:* Record the step, dropping criteria, timestamp, and row delta in a dedicated metadata database table.
97. **Q: A client dataset has numbers entered as `"one"`, `"two"`, `"three"`. How do you clean it?**  
    *A:* Use the `word2number` library or map against an explicit word-to-digit dictionary.
98. **Q: How do you handle high cardinality text columns with thousands of minor typos?**  
    *A:* Use fuzzy string matching (`thefuzz` library) or phonetic clustering (Soundex/Metaphone) against an authoritative taxonomy.
99. **Q: When should a column be completely dropped rather than imputed?**  
    *A:* When missingness exceeds 70-80% and the feature is neither a legal requirement nor critical for model predictive power.
100. **Q: What is the golden rule of production data cleaning?**  
     *A:* "Never clean data blindly. Document every decision, preserve the raw baseline, and validate every transformation."
"""))

    # Section 50: 40 Common Mistakes
    cells.append(('markdown', """---
# ⚠️ 50. 40 Common Pandas Data Cleaning Mistakes to Avoid in Production

```text
+-----------------------------------------------------------------------------------------------+
|                       THE 40 FATAL DATA CLEANING MISTAKES CHECKLIST                           |
+-----------------------------------------------------------------------------------------------+
| 1.  Blindly executing df.dropna() and wiping out 70% of sample volume.                       |
| 2.  Using inplace=True and assuming it improves memory or execution speed.                   |
| 3.  Treating missing values as zero (causing catastrophic distortion of means).              |
| 4.  Overwriting the raw input CSV file on disk.                                               |
| 5.  Using .map() without realizing unmapped values become NaN.                                |
| 6.  Using Python for-loops (iterrows) to clean strings instead of .str vector methods.       |
| 7.  Coercing numeric columns with errors='coerce' and never auditing the resulting NaNs.     |
| 8.  Failing to strip leading and trailing whitespace before category group-by operations.     |
| 9.  Deduplicating without sorting by chronological timestamp first.                           |
| 10. Forward-filling (ffill) across independent customer records.                              |
| 11. Imputing skewed financial columns (income/spending) with the arithmetic mean.             |
| 12. Mode imputing high-missingness categorical columns and eliminating category entropy.      |
| 13. Ignoring temporal paradoxes (signup_date > last_purchase_date).                           |
| 14. Forgetting parentheses when combining boolean filters: df[df['a'] > 1 & df['b'] < 2].    |
| 15. Using chained indexing for assignment: df[df['a'] < 0]['a'] = 0.                          |
| 16. Comparing np.nan == np.nan expecting True.                                                |
| 17. Assuming pd.to_datetime parses European DD/MM/YYYY without specifying dayfirst=True.     |
| 18. Performing test/train split AFTER computing imputation statistics (data leakage).         |
| 19. Not checking for extreme outliers before computing z-scores.                              |
| 20. Storing integer IDs with missing values as float64 instead of nullable Int64.             |
| 21. Forgetting regex=True when using regex patterns in .str.replace().                        |
| 22. Forgetting regex=False when replacing literal '$' or '.' characters.                      |
| 23. Sorting without reset_index(drop=True), causing misaligned index assignments later.      |
| 24. Dropping duplicates without verifying whether repeated events are legitimate transactions.|
| 25. Relying on df.describe() alone without checking df.isna().sum().                         |
| 26. Hardcoding absolute local file paths in production cleaning scripts.                      |
| 27. Leaving mixed casing in categorical features ('Active', 'active', 'ACTIVE').              |
| 28. Assuming unique IDs cannot contain leading zeros (which get truncated when cast to int).  |
| 29. Casting columns to category dtype when cardinality is very high (causing memory bloat).   |
| 30. Using apply(lambda x: ...) for basic arithmetic.                                         |
| 31. Not handling timezone offsets when merging datetime streams from different regions.       |
| 32. Silently ignoring unparseable dates that become pd.NaT.                                   |
| 33. Masking PII data incorrectly and leaving identifiable tokens in query logs.              |
| 34. Forgetting to log cleaning operations in an automated audit trail.                        |
| 35. Over-imputing columns that should have been pruned due to >80% missingness.              |
| 36. Not validating domain ranges (allowing age = -5 or satisfaction = 15).                    |
| 37. Failing to check for duplicate column names in imported spreadsheets.                     |
| 38. Assuming empty strings ('') are automatically recognized as NaN by Pandas.                |
| 39. Using str.replace() on columns containing real NaN values without na=False handling.      |
| 40. Shipping a cleaned dataset without executing an automated PASS/FAIL Quality Scorecard.    |
+-----------------------------------------------------------------------------------------------+
```
"""))

    # Section 51: Cheat Sheet
    cells.append(('markdown', """---
# 📑 51. The Master Day 38 Pandas Data Cleaning Cheat Sheet

A comprehensive, production-grade quick reference for all 28 critical cleaning methods:

| Method / Property | Formal Purpose | Syntax Pattern | Concrete Production Example | Critical Engineering Warning |
| :--- | :--- | :--- | :--- | :--- |
| `isna()` | Detect missingness | `df.isna()` | `df['income'].isna().sum()` | Equivalent to `isnull()`; prefer `isna()`. |
| `notna()` | Detect present values | `df.notna()` | `df[df['phone'].notna()]` | Negation of `isna()`. |
| `fillna()` | Impute missing values | `s.fillna(val)` | `df['age'].fillna(df['age'].median())` | Avoid global `df.fillna(0)`. |
| `dropna()` | Drop missing rows/cols| `df.dropna(subset=[...])` | `df.dropna(subset=['id'], how='any')` | Blind `df.dropna()` destroys data. |
| `ffill()` | Forward-fill values | `s.ffill()` | `stock_prices.ffill()` | NEVER use on customer master tables! |
| `bfill()` | Backward-fill values | `s.bfill()` | `sensor_stream.bfill()` | Introduces future lookahead bias in ML! |
| `duplicated()`| Detect duplicate rows | `df.duplicated(subset)` | `df.duplicated(subset=['id']).sum()` | Use `keep=False` to isolate all conflicts. |
| `drop_duplicates()`| Drop duplicate rows | `df.drop_duplicates()` | `df.drop_duplicates(subset=['id'], keep='last')` | Sort chronologically before `keep='last'`. |
| `str.strip()`| Remove outer spaces | `s.str.strip()` | `df['name'].str.strip()` | Does not remove internal double spaces. |
| `str.lower()`| Normalize to lowercase| `s.str.lower()` | `df['email'].str.lower()` | Essential before joining on text keys. |
| `str.upper()`| Normalize to uppercase| `s.str.upper()` | `df['country'].str.upper()` | Use for ISO country codes. |
| `str.title()`| Capitalize words | `s.str.title()` | `df['city'].str.title()` | Ideal for human names and cities. |
| `str.replace()`| Pattern replacement | `s.str.replace(pat, rep)`| `s.str.replace(r'\\s+', ' ', regex=True)` | Explicitly declare `regex=True` or `False`. |
| `replace()` | Scalar value mapping | `s.replace(dict)` | `df['tier'].replace({'G': 'Gold'})` | Leaves unmapped values untouched! |
| `map()` | Hash dictionary map | `s.map(dict)` | `df['gender'].map({'M': 'Male'})` | **DANGER**: Unmapped values become `NaN`! |
| `apply()` | Custom row/col func | `df.apply(func, axis=1)` | `df.apply(custom_logic, axis=1)` | Slowest option; avoid if vectorized exists. |
| `to_numeric()`| Safe numeric cast | `pd.to_numeric(s, errors)`| `pd.to_numeric(s, errors='coerce')` | Always audit coerced `NaN`s immediately! |
| `to_datetime()`| Robust date parsing | `pd.to_datetime(s, format)`| `pd.to_datetime(s, format='mixed')` | Ambiguous days require `dayfirst=True`. |
| `dt.year` | Extract year | `s.dt.year` | `df['signup_date'].dt.year` | Requires `datetime64` dtype. |
| `dt.month` | Extract month (1-12) | `s.dt.month` | `df['signup_date'].dt.month` | Useful for seasonal feature engineering. |
| `dt.day` | Extract day (1-31) | `s.dt.day` | `df['signup_date'].dt.day` | Day of month. |
| `dt.day_name()`| Day of week string | `s.dt.day_name()` | `df['signup_date'].dt.day_name()` | Returns 'Monday', 'Tuesday', etc. |
| `loc` | Label-based indexing | `df.loc[mask, col] = val` | `df.loc[df['age'] < 0, 'age'] = np.nan`| Always use `.loc` to avoid copy warnings. |
| `between()` | Range boundary check | `s.between(min, max)` | `df[df['age'].between(0, 120)]` | Inclusive of bounds by default. |
| `isin()` | Whitelist membership | `s.isin(iterable)` | `df[df['city'].isin(['Lahore', 'Karachi'])]`| High-speed hash-set membership test. |
| `assign()` | Assign new features | `df.assign(new=...)` | `df.assign(annual=lambda d: d.inc * 12)`| Functional method chaining primitive. |
| `rename()` | Rename columns/index | `df.rename(columns=dict)`| `df.rename(columns={'A': 'alpha'})` | Always assign back or use in chain. |
| `copy()` | Deep copy object | `df.copy(deep=True)` | `clean_df = raw_df.copy()` | Preserves immutable raw dataset baseline. |
"""))

    return cells
