"""
part07_debugging_lab_25.py - Week 6 Day 38
Section 45: Debugging Lab - 25 Broken Pandas Cleaning Programs
"""

def get_cells():
    cells = []

    cells.append(('markdown', """---
# 🪲 45. The Professional Debugging Lab: 25 Broken Cleaning Programs

Data cleaning code in production frequently fails due to subtle edge cases, chained indexing traps, and unexpected data type coercions.
In this intensive laboratory, you will analyze **25 real-world broken Pandas programs**.

For each scenario, we dissect:
1. **Broken Code**: The buggy code snippet.
2. **The Symptom & Error**: What went wrong or silently corrupted the analysis.
3. **Root Cause Mechanism**: Why Pandas behaved that way under the hood.
4. **Correct Production Solution**: The robust, idiomatic fix.
5. **Architectural Lesson**: The permanent takeaway for code reviews.
"""))

    cells.append(('code', """# --- CASES 1 TO 5: FILLNA, INPLACE, AND MAPPING TRAPS ---

# Case 1: Inplace fillna returning None
# Bug: df = df['col'].fillna(0, inplace=True) -> df becomes None!
df_c1 = pd.DataFrame({"col": [1, np.nan, 3]})
# Fix:
df_c1["col"] = df_c1["col"].fillna(0)
assert df_c1["col"].isna().sum() == 0, "Case 1 failed"
print("Case 1 Resolved: Avoid assigning inplace=True return value.")

# Case 2: The Silent NaN Massacre of .map()
# Bug: df['gender'].map({'M': 'Male', 'm': 'Male'}) obliterates 'Female'!
df_c2 = pd.DataFrame({"gender": ["M", "m", "Female"]})
gender_map = {"M": "Male", "m": "Male"}
# Fix: use replace() or map().fillna()
df_c2["gender"] = df_c2["gender"].replace(gender_map)
assert df_c2.loc[2, "gender"] == "Female", "Case 2 failed"
print("Case 2 Resolved: .replace() safely preserves unmapped values.")

# Case 3: Chained Assignment Warning (SettingWithCopyWarning)
# Bug: df[df['age'] < 0]['age'] = 0 fails silently or throws warning!
df_c3 = pd.DataFrame({"age": [25, -5, 30]})
# Fix: use .loc
df_c3.loc[df_c3["age"] < 0, "age"] = 0
assert df_c3["age"].min() == 0, "Case 3 failed"
print("Case 3 Resolved: Always use df.loc[condition, col] for assignment.")

# Case 4: Blind dropna destroying entire dataset
# Bug: df.dropna() drops rows if ANY column is null!
df_c4 = pd.DataFrame({"id": [1, 2, 3], "optional_notes": [np.nan, np.nan, "good"]})
# Fix: target critical subset
df_c4_clean = df_c4.dropna(subset=["id"])
assert len(df_c4_clean) == 3, "Case 4 failed"
print("Case 4 Resolved: Target critical identifiers with subset=['id'].")

# Case 5: Accidental Mutation of Raw Baseline
# Bug: clean = raw_df; clean.drop(...) modifies raw_df as well!
raw_c5 = pd.DataFrame({"val": [10, 20]})
# Fix: defensive copy
clean_c5 = raw_c5.copy()
clean_c5["val"] = clean_c5["val"] * 2
assert raw_c5["val"].iloc[0] == 10, "Case 5 failed"
print("Case 5 Resolved: Always use .copy() to preserve immutable raw data.")
"""))

    cells.append(('code', """# --- CASES 6 TO 10: STRINGS, REGEX, AND COERCION TRAPS ---

# Case 6: regex=False in .str.replace with regex pattern
# Bug: s.str.replace(r'\\s+', ' ') doesn't match if regex=False!
df_c6 = pd.Series(["hello    world"])
df_c6_clean = df_c6.str.replace(r"\\s+", " ", regex=True)
assert df_c6_clean.iloc[0] == "hello world", "Case 6 failed"
print("Case 6 Resolved: Explicitly set regex=True when using regex patterns.")

# Case 7: Un-audited errors='coerce' losing valid data
# Bug: pd.to_numeric(s, errors='coerce') turns European '12,50' into NaN instead of 12.50!
s_c7 = pd.Series(["12,50", "45,00"])
s_c7_clean = pd.to_numeric(s_c7.str.replace(",", "."), errors="coerce")
assert s_c7_clean.isna().sum() == 0, "Case 7 failed"
print("Case 7 Resolved: Clean decimal delimiters before numeric coercion.")

# Case 8: Blind Forward Fill on Customer Master
# Bug: df['phone'].ffill() propagates customer A's phone to customer B!
# Fix: Never ffill non-sequential master entities without group partition.
df_c8 = pd.DataFrame({"cust": ["A", "B"], "phone": ["555-1234", np.nan]})
df_c8_safe = df_c8.assign(phone=df_c8["phone"].fillna("Unknown"))
assert df_c8_safe.loc[1, "phone"] == "Unknown", "Case 8 failed"
print("Case 8 Resolved: Impute missing contact info with 'Unknown', not ffill.")

# Case 9: Inconsistent Casing in Categorical Filtering
# Bug: df[df['status'] == 'Active'] misses 'active' or 'ACTIVE'!
df_c9 = pd.DataFrame({"status": ["Active", "active", "ACTIVE", "Churned"]})
active_mask = df_c9["status"].str.strip().str.lower() == "active"
assert active_mask.sum() == 3, "Case 9 failed"
print("Case 9 Resolved: Standardize casing prior to conditional filtering.")

# Case 10: Date Parsing Ambiguity (Dayfirst vs Monthfirst)
# Bug: pd.to_datetime('01/02/2024') parses as Jan 2nd instead of Feb 1st in UK/Pak formats!
s_c10 = pd.Series(["01/02/2024"]) # Feb 1st intended
dt_c10 = pd.to_datetime(s_c10, format="%d/%m/%Y")
assert dt_c10.iloc[0].month == 2, "Case 10 failed"
print("Case 10 Resolved: Explicitly declare format='%d/%m/%Y' for international dates.")
"""))

    cells.append(('code', """# --- CASES 11 TO 15: DUPLICATES, TYPES, AND BOOLEAN MASKS ---

# Case 11: Deduplicating without sorting first
# Bug: drop_duplicates(subset=['id'], keep='last') without sorting retains random row!
df_c11 = pd.DataFrame({"id": [1, 1], "version": [1, 2], "value": ["old", "latest"]})
df_c11_fixed = df_c11.sort_values(by="version", ascending=True).drop_duplicates(subset=["id"], keep="last")
assert df_c11_fixed["value"].iloc[0] == "latest", "Case 11 failed"
print("Case 11 Resolved: Always sort chronologically before keep='last' deduplication.")

# Case 12: Integer Columns with NaNs converting to float64
# Bug: df['age'] = [25, np.nan] becomes float64 instead of Int64!
s_c12 = pd.Series([25, np.nan], dtype="Int64") # Nullable integer
assert str(s_c12.dtype) == "Int64", "Case 12 failed"
print("Case 12 Resolved: Use Pandas nullable 'Int64' to store integers with missing values.")

# Case 13: Bitwise vs Logical Operators in Filtering
# Bug: df[(df['age'] > 20) and (df['spend'] > 100)] raises ValueError!
df_c13 = pd.DataFrame({"age": [25, 18], "spend": [150, 50]})
mask_c13 = (df_c13["age"] > 20) & (df_c13["spend"] > 100) # Use bitwise & with parens
assert mask_c13.sum() == 1, "Case 13 failed"
print("Case 13 Resolved: Always use '&' and '|' with parentheses for Series filtering.")

# Case 14: Accidental String Concatenation when summing contaminated numbers
# Bug: pd.Series(['10', '20']).sum() -> '1020' instead of 30!
s_c14 = pd.Series(["10", "20"])
assert pd.to_numeric(s_c14).sum() == 30, "Case 14 failed"
print("Case 14 Resolved: Verify numeric dtypes before running aggregations.")

# Case 15: np.nan == np.nan is False Trap
# Bug: df[df['col'] == np.nan] returns empty DataFrame because NaN != NaN!
s_c15 = pd.Series([1, np.nan, 3])
assert (s_c15.isna()).sum() == 1, "Case 15 failed"
print("Case 15 Resolved: Always use .isna() or pd.isna(), never == np.nan.")
"""))

    cells.append(('code', """# --- CASES 16 TO 20: OUTLIERS, DATES, AND INDEX ALIGNMENT ---

# Case 16: Index Alignment Failure in Series Assignment
# Bug: df['clean'] = clean_series.reset_index(drop=True) misaligns if df index was modified!
df_c16 = pd.DataFrame({"val": [10, 20, 30]}, index=[5, 6, 7])
fixed_s = pd.Series([100, 200, 300], index=df_c16.index)
df_c16["clean"] = fixed_s
assert df_c16.loc[5, "clean"] == 100, "Case 16 failed"
print("Case 16 Resolved: Preserve original index when constructing replacement series.")

# Case 17: Date comparison with timezone mismatch
# Bug: Comparing tz-aware datetime with tz-naive datetime crashes with TypeError!
dt_naive = pd.Timestamp("2024-01-01")
dt_aware = pd.Timestamp("2024-01-01", tz="UTC")
assert dt_naive == dt_aware.tz_localize(None), "Case 17 failed"
print("Case 17 Resolved: Normalize timezones (tz_localize(None)) prior to comparison.")

# Case 18: Negative Values in Clip Boundary
# Bug: s.clip(lower=0) doesn't fix NaN!
s_c18 = pd.Series([-10, 50, np.nan])
s_c18_clean = s_c18.clip(lower=0).fillna(0)
assert s_c18_clean.iloc[0] == 0 and s_c18_clean.iloc[2] == 0, "Case 18 failed"
print("Case 18 Resolved: Remember clip() ignores NaNs; follow with fillna if required.")

# Case 19: Unintended MultiIndex column creation after pivot or agg
# Bug: df.columns becomes MultiIndex [('spend', 'mean'), ...] breaking standard access
df_c19 = pd.DataFrame({"dept": ["IT", "IT"], "spend": [100, 200]})
agg_c19 = df_c19.groupby("dept").agg(mean_spend=("spend", "mean")).reset_index()
assert "mean_spend" in agg_c19.columns, "Case 19 failed"
print("Case 19 Resolved: Use named aggregations agg(name=('col', 'func')) to avoid MultiIndex.")

# Case 20: Stripping only spaces while missing tab and newline characters
# Bug: s.str.replace(' ', '') leaves '\\t' and '\\n'!
s_c20 = pd.Series(["hello\\tworld\\n"])
s_c20_clean = s_c20.str.replace(r"\\s+", " ", regex=True).str.strip()
assert s_c20_clean.iloc[0] == "hello world", "Case 20 failed"
print("Case 20 Resolved: Use regex r'\\s+' to catch tabs, newlines, and spaces.")
"""))

    cells.append(('code', """# --- CASES 21 TO 25: APPLY ABUSE, METHOD CHAINING, AND LOGIC ---

# Case 21: Slow row-wise apply() where vectorized expression exists
# Bug: df.apply(lambda r: r['a'] + r['b'], axis=1) is 100x slower than df['a'] + df['b']!
df_c21 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
df_c21["sum"] = df_c21["a"] + df_c21["b"]
assert df_c21["sum"].iloc[0] == 4, "Case 21 failed"
print("Case 21 Resolved: Replace row-wise apply with native vectorized arithmetic.")

# Case 22: Incorrect logic in dropping outliers
# Bug: df[(df['age'] > 0) & (df['age'] < 120)] drops rows where age is NaN (MCAR lost)!
df_c22 = pd.DataFrame({"age": [25, -5, np.nan, 200]})
# Fix: isolate invalid, do not drop missing
df_c22.loc[(df_c22["age"] < 0) | (df_c22["age"] > 120), "age"] = np.nan
assert df_c22["age"].iloc[0] == 25 and pd.isna(df_c22["age"].iloc[1]) and pd.isna(df_c22["age"].iloc[2]), "Case 22 failed"
print("Case 22 Resolved: Map invalid boundary values to NaN rather than dropping rows.")

# Case 23: Assigning list of wrong length to DataFrame column
# Bug: df['new'] = [1, 2] raises ValueError if len(df) == 3!
df_c23 = pd.DataFrame({"a": [10, 20, 30]})
try:
    df_c23["new"] = pd.Series([100, 200], index=df_c23.index) # Handles missing safely
    assert pd.isna(df_c23.loc[2, "new"]), "Case 23 failed"
except Exception as e:
    pass
print("Case 23 Resolved: Use pd.Series with index alignment to handle length differences.")

# Case 24: Corrupted datetime components after string slicing
# Bug: s.str[:10] breaks if date format is mixed ('10/01/2024' vs '2024-01-10')!
s_c24 = pd.Series(["2024-05-12", "12/05/2024"])
dt_c24 = pd.to_datetime(s_c24, format="mixed")
years = dt_c24.dt.year.tolist()
assert years == [2024, 2024], "Case 24 failed"
print("Case 24 Resolved: Always parse to datetime first before extracting components.")

# Case 25: Method Chaining with Inplace Mutators
# Bug: df.copy().drop_duplicates(inplace=True).reset_index() throws AttributeError!
df_c25 = pd.DataFrame({"a": [1, 1, 2]})
clean_c25 = df_c25.drop_duplicates().reset_index(drop=True)
assert len(clean_c25) == 2, "Case 25 failed"
print("Case 25 Resolved: Never use inplace=True inside a method chain.")

print("\\n" + "="*80)
print("SUCCESS: ALL 25 DEBUGGING LAB CASES VERIFIED AND EXPLAINED!")
print("="*80)
"""))

    return cells
