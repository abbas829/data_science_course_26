"""
part08_debugging_lab_25.py - Section 57 for Week 6 Day 37
Debugging Lab: 25 Real-World Broken Pandas Programs with Systematic Root-Cause Diagnoses and Fixes
"""

def get_cells():
    cells = []

    cells.append(('markdown', """# 57. Pandas Debugging Lab: 25 Real-World Broken Programs

Debugging Pandas errors is an essential daily skill for any Data Scientist or ML Engineer. Because Pandas combines Python language features, C-level NumPy memory layouts, and SQL-like tabular semantics, runtime errors and silent logic bugs can be subtle and misleading.

Each of the following 25 debugging scenarios presents:
1. **Broken Code**
2. **Expected Behavior**
3. **Error / Symptom**
4. **Root-Cause Diagnosis**
5. **Correct Code (Executable)**
6. **Explanation & Takeaway**

---
"""))

    debug_cases = [
        (1, "Incorrect Column Selection: Multiple Columns with Single Brackets",
         "df['name', 'city']",
         "Select a 2D DataFrame containing both 'name' and 'city'.",
         "KeyError: ('name', 'city')",
         "Single brackets expect a single column label or a tuple representing a MultiIndex level. To select multiple columns, you must pass a Python list inside double brackets `df[['name', 'city']]`.",
         """# Correct Code:
fix_1 = raw_df[['name', 'city']]
display(fix_1.head(2))""",
         "Passing a list of strings requires the outer indexing brackets plus the inner list brackets."),

        (2, "Using 'and' Instead of Bitwise '&' in Filter",
         "raw_df[raw_df['age'] > 30 and raw_df['income'] > 50000]",
         "Filter rows matching both age and income criteria.",
         "ValueError: The truth value of a Series is ambiguous. Use a.empty, a.bool(), a.item(), a.any() or a.all().",
         "Python's logical `and` evaluates the boolean truthiness of the entire container as a single scalar. Pandas operates on element-wise arrays, which requires the bitwise `&` operator.",
         """# Correct Code:
fix_2 = raw_df[(raw_df['age'] > 30) & (raw_df['income'] > 50000)]
print(f"Matches found: {len(fix_2):,}")""",
         "Always use `&`, `|`, and `~` for element-wise boolean operations on Series."),

        (3, "Missing Parentheses in Compound Boolean Mask",
         "raw_df[raw_df['age'] > 30 & raw_df['income'] > 50000]",
         "Filter rows matching both conditions.",
         "TypeError: cannot compare a dtyped [float64] array with a scalar of type [bool]",
         "In Python operator precedence, bitwise `&` binds tighter than comparison operators `>`. Python evaluates `30 & raw_df['income']` first, crashing with a TypeError.",
         """# Correct Code:
fix_3 = raw_df[(raw_df['age'] > 30) & (raw_df['income'] > 50000)]
print(f"Parentheses fix successful: {len(fix_3):,}")""",
         "Every individual condition in a Pandas compound filter MUST be enclosed in parentheses."),

        (4, "Passing Column Names to .iloc",
         "raw_df.iloc[0:5, 'income']",
         "Select the first 5 rows of the 'income' column.",
         "TypeError: cannot do positional indexing with these indexers ['income'] of type str",
         "`.iloc` is strictly for integer positional indexing. String column names must be accessed via `.loc` or by finding the integer column index.",
         """# Correct Code:
fix_4 = raw_df.loc[0:4, 'income'] # or raw_df.iloc[0:5, 5]
print(fix_4.head(3))""",
         "Use `.loc` for column names and `.iloc` for column integer coordinates."),

        (5, "Endpoint Exclusion Confusion in .loc vs .iloc",
         "# Developer wants first 5 rows (indices 0 to 4)\nraw_df.loc[0:5]",
         "Return exactly 5 rows (0 through 4).",
         "Silent Logic Bug: Returns 6 rows (0, 1, 2, 3, 4, 5)!",
         "`.loc` label slicing is endpoint INCLUSIVE. Writing `.loc[0:5]` includes row label 5.",
         """# Correct Code:
fix_5 = raw_df.loc[0:4] # Exactly 5 rows
print(f"Row count: {len(fix_5)}")""",
         "Remember: `.loc` is inclusive of both ends; `.iloc` is half-open [start, stop)."),

        (6, "The Infamous SettingWithCopyWarning (Chained Indexing)",
         "high_inc = raw_df[raw_df['income'] > 80000]\nhigh_inc['annual_bonus'] = 5000",
         "Safely add a bonus column to a filtered subset.",
         "SettingWithCopyWarning: A value is trying to be set on a copy of a slice from a DataFrame.",
         "Chained indexing creates ambiguity over whether `high_inc` is an in-memory view or a copy. Mutating it directly risks failing or corrupting data.",
         """# Correct Code:
high_inc_safe = raw_df[raw_df['income'] > 80000].copy()
high_inc_safe['annual_bonus'] = 5000
print(high_inc_safe[['name', 'annual_bonus']].head(2))""",
         "Always append `.copy()` when saving a filtered DataFrame that you intend to mutate."),

        (7, "Accidental In-Place DataFrame Mutation",
         "df_backup = raw_df\ndf_backup['test_flag'] = 1",
         "Create a copy for temporary experiments without modifying raw_df.",
         "Silent Bug: raw_df was permanently modified!",
         "Variable assignment `df_backup = raw_df` binds a new variable name to the identical memory pointer. It does NOT copy the table.",
         """# Correct Code:
df_backup_safe = raw_df.copy()
df_backup_safe['test_flag'] = 1
print(f"Did raw_df get modified? {'test_flag' in raw_df.columns}")""",
         "Always use `.copy()` for deep independent memory duplication."),

        (8, "Wrong Axis Specified in .drop()",
         "raw_df.drop('monthly_spending', axis=0)",
         "Drop the 'monthly_spending' column from the table.",
         "KeyError: \"['monthly_spending'] not found in axis\"",
         "`axis=0` refers to the row index. 'monthly_spending' is a column label, which resides on `axis=1`.",
         """# Correct Code:
fix_8 = raw_df.drop(columns=['monthly_spending'])
print(f"Column dropped successfully: {'monthly_spending' not in fix_8.columns}")""",
         "Use `columns=['col_name']` instead of raw `axis=1` for unambiguous code readability."),

        (9, "String Filter Failure on Missing Values",
         "raw_df[raw_df['name'].str.contains('Ali')]",
         "Filter customers whose name contains 'Ali' even if some names are null.",
         "Cannot mask with non-boolean array containing NA / NaN values.",
         "If any cell in the text column is `NaN`, `.str.contains()` produces `NaN` in the boolean mask, causing indexing failure.",
         """# Correct Code:
fix_9 = raw_df[raw_df['name'].str.contains('Ali', na=False)]
print(f"Safely filtered: {len(fix_9):,} records")""",
         "Always pass `na=False` or `na=True` to `.str.contains()` when column nullability is possible."),

        (10, "Casting Column with NaNs to Native int64",
         "raw_df['age'].astype(np.int64)",
         "Convert customer age to an integer.",
         "ValueError: Cannot convert non-finite values (NA or inf) to integer",
         "NumPy native `int64` has no bit representation for `NaN`. Any column with missing values will crash when cast to native int.",
         """# Correct Code:
fix_10 = raw_df['age'].astype('Int64') # Capital 'Int64' nullable type
print(f"Converted successfully to: {fix_10.dtype}")""",
         "Use Pandas nullable integer types (`'Int64'`, `'Int32'`) when NaNs are present."),

        (11, "Missing Column Renaming Assignment",
         "raw_df.rename(columns={'income': 'salary'})\nprint(raw_df.columns) # Still shows 'income'!",
         "Rename 'income' to 'salary'.",
         "Silent Logic Bug: Column remains unchanged.",
         "`.rename()` returns a NEW DataFrame by default (`inplace=False`). If not assigned back, the result is discarded.",
         """# Correct Code:
renamed_temp = raw_df.rename(columns={'income': 'salary'})
print(f"New column name exists: {'salary' in renamed_temp.columns}")""",
         "Assign the return value: `df = df.rename(...)`."),

        (12, "Resetting Index without drop=True",
         "filtered = raw_df[raw_df['income'] > 90000]\nfiltered.reset_index()",
         "Create a clean sequential 0..N-1 index.",
         "Symptom: An unwanted extra column named 'index' was added to the table.",
         "By default, `reset_index()` moves the old index into the DataFrame columns. To discard it, you must pass `drop=True`.",
         """# Correct Code:
fix_12 = raw_df[raw_df['income'] > 90000].reset_index(drop=True)
print(f"Index column avoided: {'index' not in fix_12.columns}")""",
         "Always specify `drop=True` unless you intentionally want to keep the old index values as a feature."),

        (13, "Label Alignment NaN Bug in Column Math",
         "s1 = raw_df['income'].head(5)\ns2 = pd.Series([100, 200, 300], index=[10, 20, 30])\nres = s1 + s2",
         "Add supplementary income to the first rows.",
         "Symptom: All resulting values are NaN!",
         "Series addition aligns on index labels. `s1` has labels 0..4; `s2` has labels 10..30. No labels match, so every sum evaluates to NaN.",
         """# Correct Code:
s1 = raw_df['income'].head(5)
s2 = pd.Series([100, 200, 300], index=[10, 20, 30])
fix_13 = s1.add(s2, fill_value=0.0)
print(fix_13)""",
         "Use `.add(..., fill_value=0)` or align indices explicitly with `.reset_index(drop=True)`."),

        (14, "Reading CSV Writing Default Index into File",
         "raw_df.head(10).to_csv('test.csv')\nloaded = pd.read_csv('test.csv')\nprint(loaded.columns) # Contains 'Unnamed: 0'!",
         "Save and reload clean CSV.",
         "Symptom: Extra unwanted 'Unnamed: 0' column appears upon reloading.",
         "`to_csv()` saves the integer index by default unless told not to.",
         """# Correct Code:
raw_df.head(5).to_csv('./sample_data/clean_test.csv', index=False)
loaded_clean = pd.read_csv('./sample_data/clean_test.csv')
print(f"Clean columns: {list(loaded_clean.columns)}")""",
         "Always pass `index=False` to `to_csv()` unless your index is a named primary key."),

        (15, "Calling .mean() on Object Columns",
         "df_mixed = pd.DataFrame({'val': ['10', '20', '30']})\ndf_mixed['val'].mean()",
         "Compute the average value.",
         "TypeError: Could not convert string '102030' to numeric",
         "Values were stored as string objects. Python string concatenation occurred instead of numerical addition.",
         """# Correct Code:
df_mixed = pd.DataFrame({'val': ['10', '20', '30']})
fix_15 = pd.to_numeric(df_mixed['val']).mean()
print(f"Correct Mean: {fix_15}")""",
         "Always verify `dtypes` and convert string numbers with `pd.to_numeric` before aggregations."),

        (16, "Sorting Inconsistent Multiple Columns",
         "raw_df.sort_values(by=['city', 'income'], ascending=False)",
         "Sort city ascending (A-Z) and income descending.",
         "Silent Logic Bug: Both columns were sorted descending (Z-A and High-Low).",
         "Passing a single boolean to `ascending` applies that direction to ALL columns in the list.",
         """# Correct Code:
fix_16 = raw_df.sort_values(by=['city', 'income'], ascending=[True, False])
display(fix_16[['city', 'income']].head(2))""",
         "Pass a list of booleans matching the length of the `by` list for mixed sorting."),

        (17, "Filtering with df['col'] == np.nan",
         "raw_df[raw_df['satisfaction_score'] == np.nan]",
         "Find customers with missing satisfaction scores.",
         "Symptom: Returns an empty DataFrame with 0 rows!",
         "By IEEE 754 floating point standard, `np.nan == np.nan` evaluates to `False`. You cannot compare NaNs using equality operators.",
         """# Correct Code:
fix_17 = raw_df[raw_df['satisfaction_score'].isna()]
print(f"Correct missing count: {len(fix_17)}")""",
         "Always use `.isna()` or `.notna()` to detect missing values."),

        (18, "Unintended Cartesian Join / Chained Filtering",
         "res = raw_df[raw_df['city'] == 'Lahore']\nres2 = res[raw_df['income'] > 50000]",
         "Filter Lahore residents earning > 50k.",
         "IndexingError: Unalignable boolean Series key provided",
         "Filtering `res` with a boolean mask derived from `raw_df` fails if index alignment breaks or indices were altered.",
         """# Correct Code:
fix_18 = raw_df[(raw_df['city'] == 'Lahore') & (raw_df['income'] > 50000)]
print(f"Safe compound filter: {len(fix_18)}")""",
         "Filter in a single compound statement or derive masks from the same DataFrame slice."),

        (19, "Modifying Column in df.query()",
         "raw_df.query('income = income * 1.1')",
         "Apply pay raise inside query.",
         "ValueError: cannot assign to expression inside query",
         "`query()` is strictly for evaluating boolean selection expressions, not variable assignments.",
         """# Correct Code:
fix_19 = raw_df.assign(income=raw_df['income'] * 1.1)
print(f"Mean raised income: ${fix_19['income'].mean():,.2f}")""",
         "Use `.assign()` or standard assignment for column mutations."),

        (20, "Forgetting to Set na_position in sort_values",
         "raw_df.sort_values(by='satisfaction_score', ascending=True)",
         "Find customers with the lowest satisfaction ratings.",
         "Symptom: Bottom rows are all NaNs instead of actual low scores.",
         "`na_position='last'` (default) places NaNs at the end, but in some workflows NaNs hide wanted values.",
         """# Correct Code:
fix_20 = raw_df.dropna(subset=['satisfaction_score']).sort_values(by='satisfaction_score', ascending=True)
print(f"Lowest valid CSAT: {fix_20['satisfaction_score'].iloc[0]}")""",
         "Explicitly handle or drop NaNs before sorting critical ranking metrics."),

        (21, "Duplicate Index Causing Unexpected Fan-Out",
         "dup_df = pd.DataFrame({'v': [1, 2]}, index=['A', 'A'])\nval = dup_df.loc['A']",
         "Extract single row for 'A'.",
         "Symptom: Returns a 2-row DataFrame instead of a Series or scalar.",
         "When index labels are non-unique, `.loc[label]` returns all matching rows as a DataFrame instead of a single Series.",
         """# Correct Code:
dup_df = pd.DataFrame({'v': [1, 2]}, index=['A', 'A'])
fix_21 = dup_df.reset_index(drop=True).loc[0]
print(f"Single scalar row extracted: {fix_21['v']}")""",
         "Ensure indexes are unique if you expect single-element lookups."),

        (22, "String Split Returning List Instead of Expanded Columns",
         "raw_df['name'].str.split(' ')",
         "Split name into 'first_name' and 'last_name' columns.",
         "Symptom: Returns a Series of Python lists rather than two columns.",
         "`.str.split()` returns a Series of lists unless `expand=True` is explicitly specified.",
         """# Correct Code:
split_names = raw_df['name'].str.split(' ', expand=True)
split_names.columns = ['first_name', 'last_name']
display(split_names.head(2))""",
         "Pass `expand=True` to unpack string splits directly into a multi-column DataFrame."),

        (23, "Memory Leak through Repeated DataFrame Copies",
         "# In a loop:\n# df = df.copy()",
         "Iteratively build features.",
         "Symptom: Python process exhausts RAM and triggers OS out-of-memory crash.",
         "Creating repeated deep copies inside loops fragments memory and overwhelms garbage collection.",
         """# Correct Code:
# Accumulate dictionary records, then instantiate DataFrame once
records = [{'iteration': i, 'metric': i*2.5} for i in range(5)]
fix_23 = pd.DataFrame(records)
print(fix_23.head(2))""",
         "Build data in native Python lists/dicts and call `pd.DataFrame()` once at the end."),

        (24, "Incorrect Date Formatting Specification",
         "pd.to_datetime('2024-05-12', format='%d-%m-%Y')",
         "Parse '2024-05-12' as year-month-day.",
         "ValueError: time data '2024-05-12' does not match format '%d-%m-%Y'",
         "The format string did not match the ISO structure `%Y-%m-%d`.",
         """# Correct Code:
fix_24 = pd.to_datetime('2024-05-12', format='%Y-%m-%d')
print(f"Parsed Date: {fix_24}")""",
         "Always verify strftime/strptime directives when providing explicit date format strings."),

        (25, "Chained Filtering with Direct Assignment",
         "raw_df[raw_df['city'] == 'Lahore']['income'] = 99999",
         "Update income for Lahore residents.",
         "SettingWithCopyWarning and income is NOT updated in raw_df!",
         "Chained indexing creates a temporary slice that gets modified and immediately garbage collected.",
         """# Correct Code:
fix_25 = raw_df.copy()
fix_25.loc[fix_25['city'] == 'Lahore', 'income'] = 99999
print(f"Updated Lahore count: {(fix_25['income'] == 99999).sum()}")""",
         "Use `.loc[row_mask, col_name] = value` for all conditional column assignments.")
    ]

    for num, title, broken, exp, err, diag, correct, expl in debug_cases:
        cells.append(('markdown', f"""### Case {num}: {title}

**Broken Code:**
```python
{broken}
```

* **Expected Behavior:** {exp}
* **Error / Symptom:** `{err}`
* **Diagnosis:** {diag}

**Correct Code:**
"""))
        cells.append(('code', correct))
        cells.append(('markdown', f"""**Explanation & Key Takeaway:**
{expl}
"""))

    return cells
