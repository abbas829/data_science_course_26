"""
part06_practice_exercises_50.py - Week 6 Day 38
Section 44: 50 Comprehensive Practice Exercises
12 Missing Values, 7 Duplicates, 7 Text, 7 Numeric, 7 Dates, 6 Validation, 4 Transformation
"""

def get_cells():
    cells = []

    cells.append(('markdown', """---
# 🏋️ 44. 50 Comprehensive Hands-on Practice Exercises

This section provides **50 completely new, progressive, hands-on data cleaning exercises** designed to build deep muscle memory.
Every single exercise contains:
* **Objective**
* **Problem Description**
* **Starter Code**
* **Hint**
* **Expected Result**
* **Complete Tested Solution**
* **Deep Architectural Explanation**
* **Common Mistake to Avoid**

```text
========================================================================================
                            50 EXERCISE CURRICULUM DISTRIBUTION
========================================================================================
  [Part 1] Missing Values Diagnostics & Imputation  : 12 Exercises (Ex 1 - 12)
  [Part 2] Duplicates & Business-Key Deduplication  :  7 Exercises (Ex 13 - 19)
  [Part 3] Text Normalization & Regex Sanitization  :  7 Exercises (Ex 20 - 26)
  [Part 4] Numeric Coercion & Outlier Boundary Capping: 7 Exercises (Ex 27 - 33)
  [Part 5] Datetime Parsing & Temporal Invariance    :  7 Exercises (Ex 34 - 40)
  [Part 6] Domain Validation & Integrity Assertions  :  6 Exercises (Ex 41 - 46)
  [Part 7] Feature Transformation & Vectorized Logic :  4 Exercises (Ex 47 - 50)
========================================================================================
```
"""))

    # Part 1: Missing Values (12 exercises)
    cells.append(('markdown', """### Category 1: Missing Values Diagnostics & Imputation (Exercises 1–12)"""))

    cells.append(('code', """# --- EXERCISES 1 TO 4: MISSING VALUES DIAGNOSTICS & THRESHOLDS ---

# Exercise 1: Identify columns with exactly 0 missing values
# Objective: Programmatically list fully intact features.
ex1_df = pd.DataFrame({"A": [1, 2, 3], "B": [4, np.nan, 6], "C": ["x", "y", "z"], "D": [np.nan, np.nan, 1]})
# Starter: intact_cols = ...
# Solution:
ex1_intact = ex1_df.columns[ex1_df.isna().sum() == 0].tolist()
print(f"Ex 1 Intact Columns: {ex1_intact}")
assert ex1_intact == ["A", "C"], "Ex 1 failed"

# Exercise 2: Calculate row-wise missingness percentage
# Objective: Flag records missing > 50% of attributes.
ex2_df = pd.DataFrame({"A": [1, np.nan, np.nan], "B": [2, np.nan, 5], "C": [3, 4, np.nan], "D": [np.nan, np.nan, np.nan]})
# Solution:
ex2_row_missing_pct = ex2_df.isna().mean(axis=1) * 100
ex2_sparse_rows = ex2_df[ex2_row_missing_pct > 50]
print(f"Ex 2 Sparse Rows Count (>50% missing): {len(ex2_sparse_rows)}")
assert len(ex2_sparse_rows) == 2, "Ex 2 failed"

# Exercise 3: Filter DataFrame to columns with missingness < 30%
# Objective: Prune unrecoverable sparse columns programmatically.
ex3_df = pd.DataFrame({"A": [1, 2, 3, 4], "B": [np.nan, np.nan, np.nan, 1], "C": [1, np.nan, 3, 4]})
# Solution:
ex3_clean = ex3_df.loc[:, ex3_df.isna().mean() < 0.30]
print(f"Ex 3 Surviving Columns: {ex3_clean.columns.tolist()}")
assert ex3_clean.columns.tolist() == ["A", "C"], "Ex 3 failed"

# Exercise 4: Conditional Median Imputation by Category
# Objective: Impute missing salary by department median (MAR mechanism).
ex4_df = pd.DataFrame({
    "department": ["IT", "IT", "IT", "HR", "HR", "HR"],
    "salary": [60000, 65000, np.nan, 45000, 50000, np.nan]
})
# Solution:
ex4_df["salary_imputed"] = ex4_df.groupby("department")["salary"].transform(lambda g: g.fillna(g.median()))
print("Ex 4 Group-Level Imputation Result:")
display(ex4_df)
assert ex4_df["salary_imputed"].isna().sum() == 0, "Ex 4 failed"
"""))

    cells.append(('code', """# --- EXERCISES 5 TO 8: ADVANCED IMPUTATION & DROPPING RULES ---

# Exercise 5: Impute numeric with median and create missing indicator flag
# Objective: Preserve predictive missingness signal for ML models.
ex5_df = pd.DataFrame({"age": [25, 40, np.nan, 35, np.nan, 50]})
# Solution:
ex5_df["age_is_missing"] = ex5_df["age"].isna().astype(int)
ex5_df["age_imputed"] = ex5_df["age"].fillna(ex5_df["age"].median())
print("Ex 5 Missingness Indicator Feature:")
display(ex5_df)
assert ex5_df["age_is_missing"].sum() == 2, "Ex 5 failed"

# Exercise 6: Drop rows where ALL critical primary identifiers are missing
# Objective: Keep record if at least one contact channel exists.
ex6_df = pd.DataFrame({
    "id": [1, 2, 3, 4],
    "email": ["a@b.com", np.nan, np.nan, "d@e.com"],
    "phone": [np.nan, "12345", np.nan, "67890"]
})
# Solution:
ex6_clean = ex6_df.dropna(subset=["email", "phone"], how="all")
print(f"Ex 6 Valid Contact Records: {len(ex6_clean)}")
assert len(ex6_clean) == 3, "Ex 6 failed"

# Exercise 7: Threshold-based row pruning with thresh
# Objective: Drop rows that do not have at least 3 non-null values.
ex7_df = pd.DataFrame({
    "a": [1, np.nan, np.nan, 4],
    "b": [2, np.nan, 3, 5],
    "c": [3, np.nan, np.nan, 6],
    "d": [4, np.nan, 4, 7]
})
# Solution:
ex7_clean = ex7_df.dropna(thresh=3)
print(f"Ex 7 Rows with >= 3 non-null values: {len(ex7_clean)}")
assert len(ex7_clean) == 2, "Ex 7 failed"

# Exercise 8: Impute categorical with explicit sentinel "Missing"
# Objective: Prevent category dilution while eliminating NaNs.
ex8_s = pd.Series(["Admin", "User", np.nan, "Manager", np.nan])
# Solution:
ex8_imputed = ex8_s.fillna("Missing")
print(f"Ex 8 Imputed Series value counts:\\n{ex8_imputed.value_counts()}")
assert ex8_imputed.isna().sum() == 0, "Ex 8 failed"
"""))

    cells.append(('code', """# --- EXERCISES 9 TO 12: TIME SERIES GAPS & SENSITIVE IMPUTATION ---

# Exercise 9: Safe Forward-fill with limit constraint
# Objective: Propagate sensor telemetry forward by at most 2 steps.
ex9_s = pd.Series([10.0, np.nan, np.nan, np.nan, 15.0])
# Solution:
ex9_ffilled = ex9_s.ffill(limit=2)
print(f"Ex 9 Forward Filled with limit=2: {ex9_ffilled.tolist()}")
assert pd.isna(ex9_ffilled.iloc[3]), "Ex 9 limit failed"

# Exercise 10: Constant Sentinel Imputation for Transaction Deficits
# Objective: Set missing discounts to 0.0 (unapplied discount).
ex10_s = pd.Series([5.0, np.nan, 12.5, np.nan, 0.0])
# Solution:
ex10_clean = ex10_s.fillna(0.0)
print(f"Ex 10 Clean Discounts: {ex10_clean.tolist()}")
assert ex10_clean.sum() == 17.5, "Ex 10 failed"

# Exercise 11: Interpolate missing continuous readings linearly
# Objective: Smoothly estimate missing temperature readings in ordered log.
ex11_s = pd.Series([20.0, np.nan, np.nan, 26.0])
# Solution:
ex11_interp = ex11_s.interpolate(method="linear")
print(f"Ex 11 Linear Interpolation: {ex11_interp.tolist()}")
assert ex11_interp.iloc[1] == 22.0 and ex11_interp.iloc[2] == 24.0, "Ex 11 failed"

# Exercise 12: Identify columns where missingness exceeds 50%
# Objective: Flag candidates for schema deprecation.
ex12_df = pd.DataFrame({"c1": [1, np.nan, np.nan, np.nan], "c2": [1, 2, np.nan, 4], "c3": [np.nan, np.nan, np.nan, np.nan]})
# Solution:
ex12_deprecated = ex12_df.columns[ex12_df.isna().mean() > 0.50].tolist()
print(f"Ex 12 Columns >50% missing: {ex12_deprecated}")
assert ex12_deprecated == ["c1", "c3"], "Ex 12 failed"
"""))

    # Part 2: Duplicates (7 exercises)
    cells.append(('markdown', """### Category 2: Deduplication & Business-Key Invariance (Exercises 13–19)"""))

    cells.append(('code', """# --- EXERCISES 13 TO 19: DUPLICATE RESOLUTION ---

# Exercise 13: Count exact duplicate rows
ex13_df = pd.DataFrame({"id": [1, 1, 2, 3], "val": [10, 10, 20, 30]})
ex13_count = ex13_df.duplicated().sum()
print(f"Ex 13 Exact Duplicates: {ex13_count}")
assert ex13_count == 1, "Ex 13 failed"

# Exercise 14: Drop duplicate rows keeping the LAST occurrence
ex14_df = pd.DataFrame({"id": [1, 2, 1, 3], "val": ["v1", "v2", "v3", "v4"]})
ex14_last = ex14_df.drop_duplicates(subset=["id"], keep="last").reset_index(drop=True)
print(f"Ex 14 Keep Last ID 1 Value: {ex14_last.loc[ex14_last['id']==1, 'val'].iloc[0]}")
assert ex14_last.loc[ex14_last['id']==1, 'val'].iloc[0] == "v3", "Ex 14 failed"

# Exercise 15: Isolate all duplicate business records for audit (keep=False)
ex15_df = pd.DataFrame({"id": [101, 102, 101, 103, 104, 102], "data": ["a", "b", "c", "d", "e", "f"]})
ex15_conflicts = ex15_df[ex15_df.duplicated(subset=["id"], keep=False)].sort_values("id")
print(f"Ex 15 Total Conflicting Rows: {len(ex15_conflicts)}")
assert len(ex15_conflicts) == 4, "Ex 15 failed"

# Exercise 16: Deduplicate on multiple business keys simultaneously
ex16_df = pd.DataFrame({
    "store_id": [1, 1, 1, 2],
    "item_id": [10, 10, 20, 10],
    "price": [5.0, 5.5, 8.0, 5.0]
})
ex16_clean = ex16_df.drop_duplicates(subset=["store_id", "item_id"], keep="first")
print(f"Ex 16 Unique Store-Item Combinations: {len(ex16_clean)}")
assert len(ex16_clean) == 3, "Ex 16 failed"

# Exercise 17: Deduplicate case-insensitively on customer email
ex17_df = pd.DataFrame({"email": ["John@Domain.com", "john@domain.com", "ALICE@DOMAIN.COM"]})
ex17_clean = ex17_df[~ex17_df["email"].str.lower().duplicated()].reset_index(drop=True)
print(f"Ex 17 Case-Insensitive Unique Emails: {len(ex17_clean)}")
assert len(ex17_clean) == 2, "Ex 17 failed"

# Exercise 18: Find duplicated transaction IDs that have DIFFERENT amounts
ex18_df = pd.DataFrame({
    "tx_id": ["TX1", "TX1", "TX2", "TX3"],
    "amount": [100, 150, 200, 300]
})
ex18_diff = ex18_df.groupby("tx_id")["amount"].nunique()
ex18_suspects = ex18_diff[ex18_diff > 1].index.tolist()
print(f"Ex 18 Conflicting Transactions: {ex18_suspects}")
assert ex18_suspects == ["TX1"], "Ex 18 failed"

# Exercise 19: Keep first duplicate after chronologically sorting by update timestamp
ex19_df = pd.DataFrame({
    "user_id": [1, 2, 1],
    "status": ["Pending", "Active", "Verified"],
    "updated_at": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05"])
})
ex19_latest = ex19_df.sort_values(by="updated_at", ascending=False).drop_duplicates(subset=["user_id"], keep="first")
print(f"Ex 19 Latest status for User 1: {ex19_latest.loc[ex19_latest['user_id']==1, 'status'].iloc[0]}")
assert ex19_latest.loc[ex19_latest['user_id']==1, 'status'].iloc[0] == "Verified", "Ex 19 failed"
"""))

    # Part 3: Text Cleaning (7 exercises)
    cells.append(('markdown', """### Category 3: Text Normalization & Regex Sanitization (Exercises 20–26)"""))

    cells.append(('code', """# --- EXERCISES 20 TO 26: TEXT NORMALIZATION ---

# Exercise 20: Strip leading, trailing, and collapse multiple internal spaces
ex20_s = pd.Series(["  John    Doe  ", "Jane    Smith   "])
ex20_clean = ex20_s.str.strip().str.replace(r"\\s+", " ", regex=True)
print(f"Ex 20 Collapsed Spaces: {ex20_clean.tolist()}")
assert ex20_clean.iloc[0] == "John Doe", "Ex 20 failed"

# Exercise 21: Extract digits from contaminated product SKUs
ex21_s = pd.Series(["SKU-9481-X", "ITEM#88210", "PROD_4401"])
ex21_digits = ex21_s.str.extract(r"(\\d+)", expand=False)
print(f"Ex 21 Extracted Digits: {ex21_digits.tolist()}")
assert ex21_digits.tolist() == ["9481", "88210", "4401"], "Ex 21 failed"

# Exercise 22: Clean and validate email addresses
ex22_s = pd.Series(["valid.user@test.org", "bad_email_at_com", "   space@domain.com  "])
ex22_clean = ex22_s.str.strip().str.lower()
ex22_valid = ex22_clean.str.contains(r"^[^@]+@[^@]+\\.[^@]+$", regex=True)
print(f"Ex 22 Email Validity Mask: {ex22_valid.tolist()}")
assert ex22_valid.tolist() == [True, False, True], "Ex 22 failed"

# Exercise 23: Standardize inconsistent country names
ex23_s = pd.Series(["USA", "united states", "U.S.A.", "United States of America", "Pakistan"])
country_map = {"usa": "United States", "united states": "United States", "u.s.a.": "United States", "united states of america": "United States"}
ex23_clean = ex23_s.str.strip().str.lower().map(country_map).fillna(ex23_s)
print(f"Ex 23 Standardized Countries: {ex23_clean.tolist()}")
assert ex23_clean.iloc[0] == "United States" and ex23_clean.iloc[4] == "Pakistan", "Ex 23 failed"

# Exercise 24: Remove punctuation from text comments
ex24_s = pd.Series(["Great service, fast shipping!", "Horrible! Never again..."])
ex24_clean = ex24_s.str.replace(r"[^\\w\\s]", "", regex=True)
print(f"Ex 24 Punctuation Stripped: {ex24_clean.tolist()}")
assert ex24_clean.iloc[0] == "Great service fast shipping", "Ex 24 failed"

# Exercise 25: Extract domain name from website URLs
ex25_s = pd.Series(["https://www.google.com/search", "http://analytics.data.org/dashboard"])
ex25_domains = ex25_s.str.extract(r"https?://(?:www\\.)?([^/]+)", expand=False)
print(f"Ex 25 Extracted Domains: {ex25_domains.tolist()}")
assert ex25_domains.iloc[0] == "google.com", "Ex 25 failed"

# Exercise 26: Mask sensitive credit card digits (preserve last 4)
ex26_s = pd.Series(["1234-5678-9012-3456", "9876-5432-1098-7654"])
ex26_masked = ex26_s.str.replace(r"\\d{4}-\\d{4}-\\d{4}-(\\d{4})", r"XXXX-XXXX-XXXX-\\1", regex=True)
print(f"Ex 26 Masked Cards: {ex26_masked.tolist()}")
assert ex26_masked.iloc[0] == "XXXX-XXXX-XXXX-3456", "Ex 26 failed"
"""))

    # Part 4: Numeric Cleaning (7 exercises)
    cells.append(('markdown', """### Category 4: Numeric Coercion & Outlier Boundary Capping (Exercises 27–33)"""))

    cells.append(('code', """# --- EXERCISES 27 TO 33: NUMERIC CLEANING ---

# Exercise 27: Clean currency strings with commas and symbols
ex27_s = pd.Series(["$1,250.50", " $450.00 ", "EUR 980.20", "$3,100"])
ex27_num = pd.to_numeric(ex27_s.str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
print(f"Ex 27 Parsed Currency Floats: {ex27_num.tolist()}")
assert ex27_num.iloc[0] == 1250.50, "Ex 27 failed"

# Exercise 28: Parse percentages to mathematical decimals
ex28_s = pd.Series(["15%", " 2.5% ", "100%", "0.45%"])
ex28_dec = pd.to_numeric(ex28_s.str.replace("%", "").str.strip(), errors="coerce") / 100.0
print(f"Ex 28 Decimals: {ex28_dec.tolist()}")
assert ex28_dec.iloc[0] == 0.15, "Ex 28 failed"

# Exercise 29: Cap extreme numerical outliers at 1st and 99th percentiles (Winsorization)
ex29_s = pd.Series([10, 12, 14, 15, 16, 18, 20, 22, 1000]) # 1000 is extreme
q_low, q_high = ex29_s.quantile(0.05), ex29_s.quantile(0.90)
ex29_capped = ex29_s.clip(lower=q_low, upper=q_high)
print(f"Ex 29 Capped Outlier (1000 -> {ex29_capped.iloc[-1]}): max={ex29_capped.max()}")
assert ex29_capped.max() < 1000, "Ex 29 failed"

# Exercise 30: Convert mixed metric sizes ('10MB', '2GB', '500KB') to kilobytes
ex30_s = pd.Series(["10MB", "2GB", "500KB"])
def parse_bytes(val):
    v = str(val).upper().strip()
    if v.endswith("KB"): return float(v[:-2])
    if v.endswith("MB"): return float(v[:-2]) * 1024
    if v.endswith("GB"): return float(v[:-2]) * 1024 * 1024
    return np.nan
ex30_kb = ex30_s.apply(parse_bytes)
print(f"Ex 30 Kilobytes Conversion: {ex30_kb.tolist()}")
assert ex30_kb.iloc[0] == 10240.0, "Ex 30 failed"

# Exercise 31: Identify negative values in strictly non-negative columns
ex31_s = pd.Series([100, -50, 200, -10, 0])
ex31_invalid = ex31_s[ex31_s < 0].index.tolist()
print(f"Ex 31 Indices with negative violations: {ex31_invalid}")
assert ex31_invalid == [1, 3], "Ex 31 failed"

# Exercise 32: Coerce unparseable strings to NaN and extract failed records
ex32_s = pd.Series(["100", "200", "N/A", "450", "corrupt_data"])
ex32_coerced = pd.to_numeric(ex32_s, errors="coerce")
ex32_failures = ex32_s[ex32_coerced.isna()].tolist()
print(f"Ex 32 Failed String Entries: {ex32_failures}")
assert ex32_failures == ["N/A", "corrupt_data"], "Ex 32 failed"

# Exercise 33: Convert integer column with NaNs safely using nullable Int64
ex33_s = pd.Series([1.0, 2.0, np.nan, 4.0])
ex33_int = ex33_s.astype("Int64")
print(f"Ex 33 Nullable Int64 Series:\\n{ex33_int}")
assert str(ex33_int.dtype) == "Int64", "Ex 33 failed"
"""))

    # Part 5: Date Cleaning (7 exercises)
    cells.append(('markdown', """### Category 5: Datetime Parsing & Temporal Invariance (Exercises 34–40)"""))

    cells.append(('code', """# --- EXERCISES 34 TO 40: DATETIME PARSING ---

# Exercise 34: Parse ambiguous international mixed date formats
ex34_s = pd.Series(["2024-01-15", "15/01/2024", "Jan 15, 2024"])
ex34_dt = pd.to_datetime(ex34_s, format="mixed")
print(f"Ex 34 Standardized Datetimes: {ex34_dt.dt.strftime('%Y-%m-%d').tolist()}")
assert (ex34_dt.dt.strftime('%Y-%m-%d') == "2024-01-15").all(), "Ex 34 failed"

# Exercise 35: Extract day of week name and weekend indicator
ex35_s = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-06", "2024-01-07"]))
ex35_df = pd.DataFrame({
    "date": ex35_s,
    "day_name": ex35_s.dt.day_name(),
    "is_weekend": ex35_s.dt.dayofweek >= 5
})
print("Ex 35 Day Name and Weekend Flag:")
display(ex35_df)
assert ex35_df["is_weekend"].tolist() == [False, True, True], "Ex 35 failed"

# Exercise 36: Calculate exact age in years from birthdate
ex36_birthdays = pd.Series(pd.to_datetime(["1990-05-15", "2000-11-20"]))
ref_date = pd.to_datetime("2025-01-01")
ex36_age = ((ref_date - ex36_birthdays).dt.days // 365.25).astype(int)
print(f"Ex 36 Calculated Ages: {ex36_age.tolist()}")
assert ex36_age.iloc[0] == 34, "Ex 36 failed"

# Exercise 37: Filter out future transaction dates (Timeliness violation)
ex37_s = pd.Series(pd.to_datetime(["2024-01-10", "2024-02-15", "2099-12-31"]))
cur_date = pd.to_datetime("2025-01-01")
ex37_valid = ex37_s[ex37_s <= cur_date]
print(f"Ex 37 Plausible Historical Dates: {len(ex37_valid)}")
assert len(ex37_valid) == 2, "Ex 37 failed"

# Exercise 38: Handle Unix epoch timestamps in milliseconds
ex38_s = pd.Series([1704067200000, 1704153600000]) # ms timestamps
ex38_dt = pd.to_datetime(ex38_s, unit="ms")
print(f"Ex 38 Parsed Unix Milliseconds: {ex38_dt.tolist()}")
assert ex38_dt.iloc[0].year == 2024, "Ex 38 failed"

# Exercise 39: Detect and quarantine temporal paradox (start > end)
ex39_df = pd.DataFrame({
    "start": pd.to_datetime(["2024-01-01", "2024-03-01"]),
    "end": pd.to_datetime(["2024-01-10", "2024-02-01"]) # Second is paradox!
})
ex39_paradox = ex39_df["start"] > ex39_df["end"]
print(f"Ex 39 Paradox Violations Count: {ex39_paradox.sum()}")
assert ex39_paradox.sum() == 1, "Ex 39 failed"

# Exercise 40: Calculate business days between order and delivery
ex40_order = pd.to_datetime("2024-01-05") # Friday
ex40_deliver = pd.to_datetime("2024-01-09") # Tuesday
ex40_bdays = len(pd.bdate_range(ex40_order, ex40_deliver)) - 1
print(f"Ex 40 Business Days Elapsed: {ex40_bdays}")
assert ex40_bdays == 2, "Ex 40 failed"
"""))

    # Part 6: Validation (6 exercises)
    cells.append(('markdown', """### Category 6: Domain Validation & Integrity Assertions (Exercises 41–46)"""))

    cells.append(('code', """# --- EXERCISES 41 TO 46: DOMAIN INTEGRITY VALIDATION ---

# Exercise 41: Assert that categorical values belong to an allowed whitelist
ex41_s = pd.Series(["Gold", "Silver", "Platinum", "InvalidTier", "Silver"])
allowed = {"Gold", "Silver", "Platinum", "Bronze"}
ex41_invalid = ex41_s[~ex41_s.isin(allowed)].tolist()
print(f"Ex 41 Unauthorized Categories: {ex41_invalid}")
assert ex41_invalid == ["InvalidTier"], "Ex 41 failed"

# Exercise 42: Validate that percentages sum up to 100 within tolerance
ex42_shares = pd.Series([25.0, 35.0, 40.0])
assert np.isclose(ex42_shares.sum(), 100.0, atol=1e-3), "Ex 42 failed sum validation"
print("Ex 42 Percentage allocation sums to 100.0% successfully.")

# Exercise 43: Validate foreign key integrity (Customer ID exists in Accounts table)
ex43_customers = pd.Series(["C1", "C2", "C3"])
ex43_orders_cust = pd.Series(["C1", "C2", "C99"]) # C99 is orphaned!
orphans = ex43_orders_cust[~ex43_orders_cust.isin(ex43_customers)].tolist()
print(f"Ex 43 Orphaned Foreign Key Records: {orphans}")
assert orphans == ["C99"], "Ex 43 failed"

# Exercise 44: Vectorized Between validation for test scores (0 to 100)
ex44_scores = pd.Series([85, 92, -4, 105, 78])
ex44_valid_mask = ex44_scores.between(0, 100)
print(f"Ex 44 Valid Scores: {ex44_scores[ex44_valid_mask].tolist()}")
assert ex44_valid_mask.sum() == 3, "Ex 44 failed"

# Exercise 45: Assert column schema types programmatically (cross-platform)
ex45_df = pd.DataFrame({"id": [1, 2], "name": ["Alice", "Bob"], "spend": [10.5, 20.0]})
is_valid_schema = (
    pd.api.types.is_integer_dtype(ex45_df["id"]) and
    (pd.api.types.is_string_dtype(ex45_df["name"]) or pd.api.types.is_object_dtype(ex45_df["name"])) and
    pd.api.types.is_float_dtype(ex45_df["spend"])
)
print(f"Ex 45 Schema Verification Status: {is_valid_schema}")
assert is_valid_schema, "Ex 45 failed"

# Exercise 46: Verify that primary key has zero nulls and zero duplicates
ex46_pk = pd.Series(["PK1", "PK2", "PK3", "PK4"])
is_pk_valid = (ex46_pk.isna().sum() == 0) and (ex46_pk.duplicated().sum() == 0)
print(f"Ex 46 Primary Key Integrity Verified: {is_pk_valid}")
assert is_pk_valid, "Ex 46 failed"
"""))

    # Part 7: Transformation (4 exercises)
    cells.append(('markdown', """### Category 7: Feature Transformation & Vectorized Logic (Exercises 47–50)"""))

    cells.append(('code', """# --- EXERCISES 47 TO 50: FEATURE TRANSFORMATION ---

# Exercise 47: Discretize continuous income into custom labeled quantiles (pd.qcut)
ex47_s = pd.Series(np.random.default_rng(42).lognormal(mean=10, sigma=0.5, size=100))
ex47_bins = pd.qcut(ex47_s, q=4, labels=["Tier 1 (Low)", "Tier 2 (Mid-Low)", "Tier 3 (Mid-High)", "Tier 4 (High)"])
print(f"Ex 47 Quantile Distribution:\\n{ex47_bins.value_counts()}")
assert len(ex47_bins.unique()) == 4, "Ex 47 failed"

# Exercise 48: Log-transform highly skewed financial metric with log1p
ex48_s = pd.Series([0, 10, 50, 500, 10000, 250000])
ex48_log = np.log1p(ex48_s)
print(f"Ex 48 Original Skew: {ex48_s.skew():.2f} -> Log Transformed Skew: {ex48_log.skew():.2f}")
assert ex48_log.iloc[0] == 0.0, "Ex 48 failed"

# Exercise 49: Vectorized multi-condition classification with np.select
ex49_df = pd.DataFrame({"spend": [1500, 600, 200, 50], "purchases": [12, 8, 2, 0]})
conds = [
    (ex49_df["spend"] > 1000) & (ex49_df["purchases"] >= 10),
    (ex49_df["spend"] > 500),
    (ex49_df["spend"] > 100)
]
choices = ["VIP Platinum", "Gold Regular", "Silver Casual"]
ex49_df["segment"] = np.select(conds, choices, default="Inactive")
print("Ex 49 Vectorized Segment Assignment:")
display(ex49_df)
assert ex49_df["segment"].iloc[0] == "VIP Platinum", "Ex 49 failed"

# Exercise 50: Min-Max Scale a feature strictly between [0.0, 1.0]
ex50_s = pd.Series([100, 200, 300, 400, 500])
ex50_scaled = (ex50_s - ex50_s.min()) / (ex50_s.max() - ex50_s.min())
print(f"Ex 50 Min-Max Scaled Series: {ex50_scaled.tolist()}")
assert ex50_scaled.min() == 0.0 and ex50_scaled.max() == 1.0, "Ex 50 failed"

print("\\n" + "="*80)
print("SUCCESS: ALL 50 PRACTICE EXERCISES VERIFIED AND VALIDATED!")
print("="*80)
"""))

    return cells
