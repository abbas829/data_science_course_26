"""
part03_duplicates_and_text_cleaning.py - Week 6 Day 38
Sections 16-24: Duplicates, Subset Deduplication, Business Duplicates, Text Cleaning, String Replace, Standardizing Categories, replace vs map vs apply
"""

def get_cells():
    cells = []

    # Section 16 & 17: Duplicates & Subset
    cells.append(('markdown', """---
## 👥 16. Duplicate Records: Identification and Elimination

> **Master Mental Model 5**: *Duplicate does not automatically mean wrong.*

Duplicate records distort counting statistics, inflate totals, and cause severe **data leakage** in machine learning if identical rows appear in both train and validation splits.

In Pandas:
* `df.duplicated()`: Returns a boolean Series indicating whether each row is a duplicate.
* `df.duplicated().sum()`: Total count of duplicate rows.
* `df.drop_duplicates()`: Drops duplicate rows, preserving order.

```python
# Syntax
df.duplicated(subset=None, keep='first')
df.drop_duplicates(subset=None, keep='first', inplace=False, ignore_index=False)
```
"""))

    cells.append(('code', """# Diagnostic audit of exact duplicate rows in our dataset
exact_dupes_count = raw_df.duplicated().sum()
print(f"=== EXACT DUPLICATE AUDIT ===")
print(f"  * Total Exact Duplicate Rows Found: {exact_dupes_count:,}")

# Inspect a pair of exact duplicates
if exact_dupes_count > 0:
    first_dupe_mask = raw_df.duplicated(keep=False)
    sample_dupes = raw_df[first_dupe_mask].sort_values(by="customer_id").head(4)
    print("\\nSample of exact duplicate rows identified:")
    display(sample_dupes[["customer_id", "full_name", "city", "income", "signup_date"]])
"""))

    # Section 17 & 18: Subset Deduplication & Exact vs Business Duplicate
    cells.append(('markdown', """---
## 🔑 17. Deduplication by Business Keys: The `subset` Parameter

In enterprise databases, two rows may differ slightly (e.g. an updated phone number or a new timestamp), but represent the **exact same customer**. 

The `subset` parameter instructs Pandas to evaluate uniqueness solely on specified identity columns:
* `subset=['customer_id']`: Two rows are duplicates if their `customer_id` is identical, regardless of other columns.

### The Behavior of the `keep` Parameter
* `keep='first'` (default): Keeps the first occurrence and marks subsequent duplicates as True.
* `keep='last'`: Keeps the most recent or final occurrence in the DataFrame.
* `keep=False`: Marks **all** occurrences of the duplicate as True (ideal for isolating conflicts for inspection).

```text
DEDUPLICATION KEEP STRATEGIES:
Row 1: [ID: 101, Name: John, City: Lahore]   <-- keep='first' keeps this
Row 2: [ID: 101, Name: John, City: Karachi]  <-- keep='last' keeps this
If keep=False, BOTH rows are marked as duplicates and can be inspected or dropped!
```
"""))

    cells.append(('code', """# Investigating Business-Key Duplicates (Same customer_id, potentially updated data)
id_dupes_first = raw_df.duplicated(subset=["customer_id"], keep='first').sum()
id_dupes_all = raw_df.duplicated(subset=["customer_id"], keep=False).sum()

print(f"=== BUSINESS KEY (customer_id) DUPLICATE AUDIT ===")
print(f"  * Duplicate IDs (keep='first' count) : {id_dupes_first:,}")
print(f"  * Total Rows Involved (keep=False)   : {id_dupes_all:,}")

# Isolate instances where customer_id is repeated
clashing_records = raw_df[raw_df.duplicated(subset=["customer_id"], keep=False)].sort_values(by="customer_id")
print("\\nSample Clashing Business Records (Same customer_id):")
display(clashing_records.head(6)[["customer_id", "full_name", "city", "phone", "income", "signup_date"]])
"""))

    # Section 18: Exact Duplicate vs Business Duplicate vs Legitimate Transaction
    cells.append(('markdown', """---
## ⚖️ 18. Exact Duplicate vs. Business Duplicate vs. Legitimate Transaction

A junior analyst deletes duplicates instantly; a senior analyst asks what real-world business event created the repetition:

```text
+-----------------------------------------------------------------------------------------------+
|                             THREE TYPES OF REPEATED RECORDS                                   |
+-----------------------------------------------------------------------------------------------+
|  RECORD TYPE          | CHARACTERISTIC                   | CORRECT ACTION                     |
+-----------------------+----------------------------------+------------------------------------+
|  1. Exact Duplicate   | Every single column is byte-     | Safe to drop. Redundant system     |
|                       | for-byte identical.              | double-write or replay log.        |
+-----------------------+----------------------------------+------------------------------------+
|  2. Duplicate Business| Primary key (`customer_id`) is   | DO NOT blindly drop! Determine     |
|     Entity            | identical, but attributes differ | which record is authoritative.     |
|                       | (e.g. updated phone/address).    | Sort by `last_update` -> keep='last'|
+-----------------------+----------------------------------+------------------------------------+
|  3. Legitimate        | Same customer buys two \$3 coffees| DO NOT drop! Customers legitimately|
|     Repeated Action   | at 8:02 AM and 8:15 AM at the    | perform repeated purchases on the  |
|                       | same POS terminal.               | same day. Dropping undercounts rev!|
+-----------------------+----------------------------------+------------------------------------+
```
"""))

    # Section 19: Text Cleaning
    cells.append(('markdown', """---
## 🔤 19. Text Cleaning: Stripping Whitespace and Normalizing Casing

Dirty text is the primary cause of failed table joins and fragmented category grouping:
* Leading and trailing spaces (`" Lahore "`) make Pandas treat `"Lahore"` and `" Lahore "` as two completely unrelated entities!
* Inconsistent casing (`"male"`, `"MALE"`, `"Male"`) fragments group-by aggregations.

Pandas provides the `.str` accessor for **vectorized string operations**:
* `.str.strip()`: Removes leading and trailing whitespace.
* `.str.lstrip()` / `.str.rstrip()`: Removes left-only or right-only whitespace.
* `.str.lower()`: Converts all characters to lowercase.
* `.str.upper()`: Converts all characters to uppercase.
* `.str.title()`: Capitalizes the first letter of each word (ideal for human names).
"""))

    cells.append(('code', """# Demonstration of Vectorized Text Standardization on Names
print("Raw Dirty Names Sample:")
print(raw_df["full_name"].head(6).tolist())

# Clean with .str.strip() and .str.title()
cleaned_names_sample = raw_df["full_name"].str.strip().str.title()
print("\\nStandardized Names Sample (.str.strip().str.title()):")
print(cleaned_names_sample.head(6).tolist())
"""))

    # Section 20: String Replacement
    cells.append(('markdown', """---
## 🪚 20. String Replacement: `.str.replace()` and Regular Expressions

The `.str.replace()` method replaces substrings or regular expression matches across entire Series.

```python
# Syntax
Series.str.replace(pat, repl, regex=True)
```
* `regex=True` (default in modern Pandas): Treats `pat` as a regular expression pattern.
* `regex=False`: Performs literal substring replacement (faster for simple characters like commas or dollar signs).

### Key Regular Expressions for Data Cleaning
* `r'\\s+'`: Matches one or more whitespace characters (collapses multiple internal spaces into a single space).
* `r'[^0-9.]'`: Matches any character that is NOT a digit or decimal point.
* `r'^\\+92'`: Matches country code prefix.
"""))

    cells.append(('code', """# Cleaning Phone Numbers using Vectorized String Replacement
print("Raw Dirty Phone Entries:")
print(raw_df["phone"].dropna().head(6).tolist())

# Standardize: strip spaces, remove dashes, dots, parens, and standardise country prefix
cleaned_phone_demo = (
    raw_df["phone"]
    .str.strip()
    .str.replace(r"[\\s\\.\\-\\(\\)]", "", regex=True)
    .str.replace(r"^0300", "+92300", regex=True)
)
print("\\nCleaned Standardized Phone Format (+92300XXXXXXX):")
print(cleaned_phone_demo.dropna().head(6).tolist())
"""))

    # Section 21: Standardizing Categories
    cells.append(('markdown', """---
## 🗂️ 21. Standardizing Categorical Attributes

Let's inspect the categorical chaos in `gender`, `city`, and `membership` in our raw dataset:
"""))

    cells.append(('code', """# Inspecting raw category fragmentation
print("--- RAW GENDER VALUE COUNTS ---")
print(raw_df["gender"].value_counts(dropna=False))

print("\\n--- RAW MEMBERSHIP VALUE COUNTS ---")
print(raw_df["membership"].value_counts(dropna=False).head(10))
"""))

    # Section 22 & 23: replace vs map vs apply
    cells.append(('markdown', """---
## 🥊 22 & 23. Standardizing Categories: `replace()` vs `map()` vs `apply()`

Pandas offers three primary tools for re-mapping categorical values. Understanding their operational differences is vital:

```text
+-----------------------------------------------------------------------------------------------+
|                             REPLACE vs MAP vs APPLY COMPARISON                                |
+-----------------------------------------------------------------------------------------------+
|  METHOD      | UNMAPPED VALUES BEHAVIOR     | SPEED       | BEST USE CASE                     |
+--------------+------------------------------+-------------+-----------------------------------+
|  .replace()  | Preserves unmapped values    | Fast        | Fixing known typos while leaving   |
|              | as they are!                 | (C-optim.)  | valid categories untouched.       |
+--------------+------------------------------+-------------+-----------------------------------+
|  .map()      | TURNS UNMAPPED VALUES INTO   | Very Fast   | Strict exhaustive category mapping|
|              | NaN! (Critical Trap!)        | (Hash-map)  | where unlisted values ARE invalid.|
+--------------+------------------------------+-------------+-----------------------------------+
|  .apply()    | Executes custom Python code  | SLOW        | Complex row-level logic involving |
|              | on every single element.     | (Python loop| multi-column interactions. Avoid! |
+-----------------------------------------------------------------------------------------------+
```

### The Fatal `map()` Trap: Unmapped Values Become `NaN`!
If your dictionary has `{"M": "Male", "m": "Male"}` and your column has `"Female"`, **`map()` will silently turn `"Female"` into `NaN`!**
To prevent this, either provide an exhaustive dictionary or chain with `.fillna()`:
```python
# Safe map pattern
s.map(mapping_dict).fillna(s)
# Or use replace directly
s.replace(mapping_dict)
```
"""))

    cells.append(('code', """# Empirical Demonstration: The Danger of .map() vs .replace()
test_series = pd.Series(["M", "Female", "m", "Male", "Alien"])
mapping = {"M": "Male", "m": "Male"}

print("Original Test Series:")
print(test_series.tolist())

print("\\n1. Using test_series.replace(mapping):")
print(test_series.replace(mapping).tolist())
print("--> 'Female' and 'Alien' were preserved safely!")

print("\\n2. Using test_series.map(mapping):")
print(test_series.map(mapping).tolist())
print("--> DANGER: 'Female' and 'Alien' were silently obliterated into NaN!")
"""))

    # Section 23: Applying Categorical Standardization
    cells.append(('code', """# Standardizing Gender in our Dataset Safely
def standardize_gender_series(s: pd.Series) -> pd.Series:
    \"\"\"
    Normalizes gender entries to ['Male', 'Female', 'Unknown'].
    \"\"\"
    # First: normalize whitespace and lowercase
    cleaned = s.astype(str).str.strip().str.lower()
    
    gender_dict = {
        "male": "Male",
        "m": "Male",
        "female": "Female",
        "f": "Female",
        "nan": "Unknown",
        "none": "Unknown"
    }
    
    standardized = cleaned.map(gender_dict).fillna("Unknown")
    return standardized

standardized_gender = standardize_gender_series(raw_df["gender"])
print("=== STANDARDIZED GENDER FREQUENCIES ===")
print(standardized_gender.value_counts(dropna=False))
"""))

    # Section 24: apply() and its performance cost
    cells.append(('markdown', """---
## 🐢 24. `apply()`: Appropriate Use Cases vs. Performance Bottleneck

> **Master Mental Model 8**: *Vectorized Pandas methods run in compiled C/Cython. Python loops and `apply()` run in the slow Python interpreter.*

`apply()` is an essential Swiss Army knife when no vectorized Pandas or NumPy equivalent exists (e.g. executing complex third-party library calls, parsing dynamic nested JSON objects, or multi-field mathematical constraints). 

However, using `apply()` for basic string manipulation or arithmetic is an **anti-pattern** that runs 50x to 100x slower on enterprise datasets!
"""))

    cells.append(('code', """# Empirical Benchmark: Vectorized String Operation vs. apply()
test_strings = raw_df["city"].dropna().astype(str)

# 1. Vectorized .str.strip().str.title()
t0 = time.perf_counter()
res_vectorized = test_strings.str.strip().str.title()
t_vectorized = time.perf_counter() - t0

# 2. Python function via apply()
t0 = time.perf_counter()
res_apply = test_strings.apply(lambda x: str(x).strip().title())
t_apply = time.perf_counter() - t0

print(f"=== PERFORMANCE BENCHMARK (15,000+ Rows) ===")
print(f"  * Vectorized .str time : {t_vectorized*1000:.2f} ms")
print(f"  * Python apply() time  : {t_apply*1000:.2f} ms")
print(f"  * Speedup Factor       : {t_apply / t_vectorized:.1f}x FASTER WITH VECTORIZATION!")
"""))

    return cells
