"""
part08_debugging_and_challenges.py - Week 6 Day 41
Sections 47-48: 30 Deliberately Broken Debugging Cases & 20 Independent Challenges
"""

def get_cells():
    cells = []

    # Section 47 Header
    cells.append(('markdown', """---

# 🩺 47. Debugging Lab: 30 Deliberately Broken Real-World Cases

In enterprise engineering, you will spend as much time diagnosing broken pipelines as writing new ones.
Here are **30 realistic, high-impact bugs** spanning indexing, MultiIndex slicing, reshaping collisions, unnesting errors, and broken method chains.

Each case follows the forensic standard:
```text
Broken Code ──► Error / Bug Behavior ──► Root Cause Diagnosis ──► Correct Code ──► Senior Lesson
```"""))

    # Cases 1 to 30
    debugging_cases = [
        # 1
        ("Case 01: Slicing with .loc using Integer Offsets",
         """df_test = pd.DataFrame({'val': [10, 20, 30]}, index=['a', 'b', 'c'])
# BROKEN:
try:
    res = df_test.loc[0:2]
except TypeError as e:
    print('Caught TypeError:', e)""",
         "Passing integer offsets to `.loc` when the index contains string labels raises `TypeError`.",
         "`.loc` strictly requires label keys. Use `.iloc[0:2]` for integer offsets, or `.loc['a':'b']` for labels.",
         """# CORRECT:
res = df_test.iloc[0:2]
display(res)""",
         "Never assume `.loc` will fall back to positional offsets on non-integer indices."),

        # 2
        ("Case 02: Chained Indexing Assignment (SettingWithCopyWarning)",
         """df_test = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
# BROKEN:
# df_test[df_test['a'] > 1]['b'] = 99  # Triggers SettingWithCopyWarning or silent failure""",
         "Chained indexing creates a temporary slice; assigning to it modifies an ephemeral copy, not the original DataFrame.",
         "Use `.loc[row_mask, col_name] = value` to execute atomic, in-place assignment.",
         """# CORRECT:
df_test.loc[df_test['a'] > 1, 'b'] = 99
display(df_test)""",
         "Chained indexing is a primary source of silent data corruption in Pandas."),

        # 3
        ("Case 03: Slicing Unsorted MultiIndex Raising KeyError / Warning",
         """idx = pd.MultiIndex.from_tuples([('B', 2), ('A', 1), ('B', 1)], names=['x', 'y'])
df_unsorted = pd.DataFrame({'val': [10, 20, 30]}, index=idx)
# BROKEN:
try:
    res = df_unsorted.loc['A':'B']
except Exception as e:
    print('Caught Exception:', type(e), e)""",
         "MultiIndex slicing across levels requires the index to be sorted lexicographically.",
         "Call `.sort_index()` on the MultiIndex DataFrame before executing range slices.",
         """# CORRECT:
df_sorted = df_unsorted.sort_index()
res = df_sorted.loc['A':'B']
display(res)""",
         "Always sort a MultiIndex immediately after creation."),

        # 4
        ("Case 04: Duplicate Entries Collision in df.pivot()",
         """df_dup = pd.DataFrame({
    'cust': ['C1', 'C1', 'C2'],
    'month': ['Jan', 'Jan', 'Jan'],
    'sales': [100, 150, 200]
})
# BROKEN:
try:
    res = df_dup.pivot(index='cust', columns='month', values='sales')
except ValueError as e:
    print('Caught ValueError:', e)""",
         "`pivot()` requires strictly unique index/column pairs. Duplicate `('C1', 'Jan')` causes `ValueError`.",
         "Use `pivot_table(aggfunc='sum')` to aggregate duplicates, or deduplicate upstream.",
         """# CORRECT:
res = pd.pivot_table(df_dup, index='cust', columns='month', values='sales', aggfunc='sum')
display(res)""",
         "Default to `pivot_table` unless you have explicitly asserted key uniqueness."),

        # 5
        ("Case 05: Default aggfunc='mean' in pivot_table for Financial Values",
         """df_fin = pd.DataFrame({
    'store': ['S1', 'S1'],
    'item': ['A', 'A'],
    'revenue': [100.0, 200.0]
})
# BROKEN: Default aggfunc is mean!
res_bad = pd.pivot_table(df_fin, index='store', columns='item', values='revenue')""",
         "`pivot_table` defaults to `aggfunc='mean'`, turning $300 total revenue into $150 average revenue!",
         "Always explicitly declare `aggfunc='sum'` when aggregating additive financial metrics.",
         """# CORRECT:
res_good = pd.pivot_table(df_fin, index='store', columns='item', values='revenue', aggfunc='sum')
display(res_good)""",
         "A silent average calculation is far more dangerous than an error because it executes without warnings."),

        # 6
        ("Case 06: Mismatched Lengths in Multi-Column explode()",
         """df_exp = pd.DataFrame({
    'order': ['O1'],
    'items': [['A', 'B', 'C']],
    'qty': [[1, 2]]  # Mismatched: 2 elements vs 3!
})
# BROKEN:
try:
    df_exp.explode(['items', 'qty'])
except ValueError as e:
    print('Caught ValueError:', e)""",
         "Parallel multi-column `explode()` requires identical list lengths in every row.",
         "Validate array lengths before exploding, or explode sequentially after padding/alignment.",
         """# CORRECT (Pad to equal length):
df_exp['qty'] = df_exp.apply(lambda r: r['qty'] + [np.nan]*(len(r['items']) - len(r['qty'])), axis=1)
res = df_exp.explode(['items', 'qty'])
display(res)""",
         "Never assume parallel arrays from external APIs have identical lengths."),

        # 7
        ("Case 07: Wrong xs() Level Name or Depth",
         """idx = pd.MultiIndex.from_tuples([('North', 'Tech')], names=['region', 'cat'])
df_xs = pd.DataFrame({'rev': [100]}, index=idx)
# BROKEN:
try:
    df_xs.xs('Tech', level='category')
except KeyError as e:
    print('Caught KeyError:', e)""",
         "Level name was misspelled as `'category'` instead of `'cat'`.",
         "Verify index level names via `df.index.names` before calling `.xs()`.",
         """# CORRECT:
res = df_xs.xs('Tech', level='cat')
display(res)""",
         "Hardcoded string level names break easily; use programmatic level references or constants."),

        # 8
        ("Case 08: Missing Index Reset After Groupby Breaking Downstream Filters",
         """df_sales = pd.DataFrame({'dept': ['A', 'B'], 'rev': [10, 20]})
grouped = df_sales.groupby('dept')['rev'].sum()
# BROKEN: grouped['dept'] fails because 'dept' is now the index!
try:
    res = grouped[grouped['dept'] == 'A']
except (KeyError, TypeError) as e:
    print('Caught Error:', type(e), e)""",
         "Grouping creates a Series where `'dept'` is the index, not a column.",
         "Call `.reset_index()` after GroupBy to restore standard columnar format.",
         """# CORRECT:
grouped_flat = df_sales.groupby('dept')['rev'].sum().reset_index()
res = grouped_flat[grouped_flat['dept'] == 'A']
display(res)""",
         "Always `.reset_index()` if the resulting DataFrame is consumed by downstream feature pipelines."),

        # 9
        ("Case 09: Silent NaN from Series Arithmetic Alignment",
         """s1 = pd.Series([10, 20], index=['A', 'B'])
s2 = pd.Series([5, 15], index=['B', 'C'])
# BROKEN:
s_diff = s1 - s2""",
         "Index labels 'A' and 'C' don't match, producing `NaN` for both.",
         "Use `.sub(fill_value=0)` to treat missing components as zero.",
         """# CORRECT:
s_diff_clean = s1.sub(s2, fill_value=0)
print(s_diff_clean)""",
         "Direct operators (+, -, *, /) silently drop non-overlapping index labels into `NaN`."),

        # 10
        ("Case 10: Inadvertent Outer Join Memory Explosion in pd.concat(axis=1)",
         """df_a = pd.DataFrame({'x': [1, 2, 3]}, index=[1, 2, 3])
df_b = pd.DataFrame({'y': [4, 5, 6]}, index=[4, 5, 6])
# BROKEN: Concatenating axis=1 with completely disjoint indices
res = pd.concat([df_a, df_b], axis=1)""",
         "Disjoint indexes cause `concat(axis=1)` to perform an outer join, doubling row count with all `NaN`s.",
         "Align indexes or use `.reset_index(drop=True)` if positional alignment is intended.",
         """# CORRECT (Positional alignment):
res = pd.concat([df_a.reset_index(drop=True), df_b.reset_index(drop=True)], axis=1)
display(res)""",
         "Always inspect index alignment before horizontal concatenation."),

        # 11
        ("Case 11: Lambda Referencing Outer Scope in df.assign()",
         """df_orig = pd.DataFrame({'a': [1, 2, 3]})
# BROKEN: Lambda references df_orig instead of intermediate chained df
res = (
    df_orig
    .query("a > 1")
    .assign(b=lambda _: df_orig['a'] * 2)  # Bug: df_orig has 3 rows, but query has 2 rows!
)""",
         "Referencing the outer `df_orig` bypasses the `.query('a > 1')` filter, creating shape mismatches or corrupt logic.",
         "Always reference the lambda argument (`lambda x: x['a'] * 2`) to operate on intermediate state.",
         """# CORRECT:
res = (
    df_orig
    .query("a > 1")
    .assign(b=lambda x: x['a'] * 2)
)
display(res)""",
         "Lambdas in method chains must always compute off their passed argument."),

        # 12
        ("Case 12: Broken Pipe Function Not Returning a DataFrame",
         """def bad_pipe(df):
    df['new_col'] = 100
    # BROKEN: Missing return df!
df_test = pd.DataFrame({'val': [1, 2]})
try:
    res = df_test.pipe(bad_pipe).query("val > 0")
except AttributeError as e:
    print('Caught AttributeError:', e)""",
         "A function passed to `.pipe()` must return a DataFrame. Returning `None` halts the chain.",
         "Always ensure pipe functions return the transformed DataFrame.",
         """# CORRECT:
def good_pipe(df):
    return df.assign(new_col=100)
res = df_test.pipe(good_pipe).query("val > 0")
display(res)""",
         "Pipeable functions must adhere strictly to functional I/O contracts."),

        # 13
        ("Case 13: Overwriting id_vars during pd.melt()",
         """df_melt = pd.DataFrame({'id': [1, 2], 'name': ['A', 'B'], 'm1': [10, 20]})
# BROKEN: Forgetting 'name' in id_vars unpivots it into the value column!
res_bad = pd.melt(df_melt, id_vars=['id'])""",
         "Any column omitted from `id_vars` is automatically treated as a measurement to be melted.",
         "Explicitly include all dimension attributes in `id_vars`, or specify `value_vars`.",
         """# CORRECT:
res_good = pd.melt(df_melt, id_vars=['id', 'name'], value_vars=['m1'])
display(res_good)""",
         "Never rely on implicit `value_vars` defaults in production ETL scripts."),

        # 14
        ("Case 14: Accidental Double Counting After Explode",
         """df_cust_orders = pd.DataFrame({
    'cust_id': ['C1'],
    'lifetime_spend': [5000.0],
    'items': [['Laptop', 'Mouse']]
})
# BROKEN: Exploding items then summing lifetime_spend
exploded = df_cust_orders.explode('items')
bad_spend = exploded['lifetime_spend'].sum()""",
         "Exploding row replicated `lifetime_spend`, turning $5,000 into $10,000 double-counted spend.",
         "Aggregate at the customer grain before exploding, or calculate spend from line items.",
         """# CORRECT:
correct_spend = df_cust_orders['lifetime_spend'].sum()
print(f"Bad Sum: ${bad_spend} | Correct Sum: ${correct_spend}")""",
         "Every `explode()` alters the dataset grain. Never sum parent-grain metrics after exploding."),

        # 15
        ("Case 15: Flattening MultiIndex Columns by Naive String Cast",
         """cols = pd.MultiIndex.from_tuples([('revenue', 'sum'), ('revenue', 'mean')])
df_mc = pd.DataFrame([[100, 50]], columns=cols)
# BROKEN: str(c) produces \"('revenue', 'sum')\" as column header!
df_bad = df_mc.copy()
df_bad.columns = [str(c) for c in df_bad.columns]""",
         "Casting tuple directly to string leaves parentheses and commas in column headers.",
         "Use `'_'.join(col).strip()` to produce clean snake_case names.",
         """# CORRECT:
df_good = df_mc.copy()
df_good.columns = ['_'.join(c).strip() for c in df_good.columns]
display(df_good)""",
         "Clean snake_case column names are mandatory for SQL and Parquet compatibility."),

        # 16
        ("Case 16: Attempting to Unstack a Column That Does Not Exist in Index",
         """df_data = pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'val': [5, 6]})
# BROKEN: df_data has RangeIndex, so unstack('a') raises KeyError!
try:
    df_data.unstack(level='a')
except (KeyError, ValueError) as e:
    print('Caught Error:', type(e), e)""",
         "`unstack()` operates exclusively on index levels, not on DataFrame columns.",
         "Set the column as an index level first, or use `pivot()`.",
         """# CORRECT:
res = df_data.set_index(['a', 'b']).unstack(level='a')
display(res)""",
         "Remember: `pivot` operates on columns; `unstack` operates on index levels."),

        # 17
        ("Case 17: Attempting to Stack When Columns Are Not MultiIndex",
         """df_simple = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
# Stacking simple columns produces a Series, not a DataFrame
res = df_simple.stack()""",
         "Stacking a 1-level column DataFrame yields a Series. Attempting DataFrame methods without `.to_frame()` causes errors.",
         "Convert to DataFrame using `.to_frame(name='val').reset_index()`.",
         """# CORRECT:
res_df = df_simple.stack().to_frame(name='val').reset_index()
display(res_df)""",
         "Always check the return type of `stack()`: single-level columns yield a Series."),

        # 18
        ("Case 18: String Strip Omitted Before Splitting and Exploding",
         """df_tags = pd.DataFrame({'id': [1], 'tags': ['Python, SQL, ML']})
# BROKEN: Splitting by ',' leaves leading whitespace on ' SQL' and ' ML'
exploded_raw = df_tags.assign(tags=df_tags['tags'].str.split(',')).explode('tags')""",
         "String split by comma leaves leading whitespace, causing `' SQL'` to not match `'SQL'`.",
         "Strip whitespace using `.str.strip()` after unnesting.",
         """# CORRECT:
exploded_clean = exploded_raw.assign(tags=lambda x: x['tags'].str.strip())
print("Tags:", list(exploded_clean['tags']))""",
         "Delimiter whitespace is a frequent cause of failed categorical joins."),

        # 19
        ("Case 19: Mutating Global State Inside a Pipe Function",
         """multiplier = 2
def impure_pipe(df):
    global multiplier
    multiplier += 1  # Side effect!
    return df * multiplier
# Running twice produces non-deterministic results!""",
         "Impure functions with external side effects violate reproducibility.",
         "Keep pipeline functions purely functional: pass parameters explicitly as arguments.",
         """# CORRECT:
def pure_pipe(df, mult):
    return df * mult
res1 = pd.DataFrame({'a': [1]}).pipe(pure_pipe, mult=2)
display(res1)""",
         "Transformation pipelines must be deterministic and side-effect free."),

        # 20
        ("Case 20: Missing IndexSort Before pd.IndexSlice Range Queries",
         """idx = pd.MultiIndex.from_tuples([('Z', 1), ('A', 2), ('M', 3)])
df_slice = pd.DataFrame({'v': [1, 2, 3]}, index=idx)
# BROKEN: Slicing range on unsorted index
try:
    df_slice.loc[pd.IndexSlice['A':'M', :], :]
except Exception as e:
    print('Caught Exception:', type(e), e)""",
         "Range slicing on unsorted MultiIndex triggers KeyError or PerformanceWarning.",
         "Sort the index with `.sort_index()` prior to multi-level range slicing.",
         """# CORRECT:
df_slice_sorted = df_slice.sort_index()
res = df_slice_sorted.loc[pd.IndexSlice['A':'M', :], :]
display(res)""",
         "Sorting is mandatory for binary search range queries across MultiIndexes."),

        # 21
        ("Case 21: Misunderstanding col_level in df.reset_index()",
         """cols = pd.MultiIndex.from_tuples([('metric', 'sales'), ('metric', 'profit')])
df_mcol = pd.DataFrame([[100, 40]], columns=cols, index=pd.Index(['Store1'], name='store'))
# BROKEN: reset_index() on MultiIndex columns pushes 'store' to top level with empty bottom!
res = df_mcol.reset_index()""",
         "Resetting index on MultiIndex columns places the index name at `col_level=0` with empty child levels.",
         "Flatten multi-level columns before resetting the index.",
         """# CORRECT:
df_mcol_flat = df_mcol.copy()
df_mcol_flat.columns = ['_'.join(c) for c in df_mcol_flat.columns]
res = df_mcol_flat.reset_index()
display(res)""",
         "Always flatten columns BEFORE resetting row index on aggregated tables."),

        # 22
        ("Case 22: Accidental Cartesian Product During Merge Before Reshaping",
         """df_left = pd.DataFrame({'k': ['A', 'A'], 'val1': [1, 2]})
df_right = pd.DataFrame({'k': ['A', 'A'], 'val2': [10, 20]})
# BROKEN: M:M merge doubles rows from 2 to 4!
bad_m = df_left.merge(df_right, on='k')""",
         "Merging without validating key uniqueness produces a 4-row Cartesian explosion.",
         "Pass `validate='1:m'` or deduplicate keys before merging.",
         """# CORRECT:
clean_right = df_right.groupby('k').agg({'val2': 'sum'}).reset_index()
safe_m = df_left.merge(clean_right, on='k', validate='m:1')
display(safe_m)""",
         "Always specify `validate=` in merge operations to prevent silent row multiplications."),

        # 23
        ("Case 23: Inadvertent Upcasting to Float Due to NaN in Unstack",
         """s_int = pd.Series([1, 2, 3], index=pd.MultiIndex.from_tuples([('A', 1), ('A', 2), ('B', 1)]))
# BROKEN: unstack introduces NaN, silently converting integer to float64!
res = s_int.unstack()""",
         "Standard numpy floats are required to represent `np.nan`, silently upcasting integer columns.",
         "Use `fill_value=0` or cast to nullable integer type `Int64`.",
         """# CORRECT:
res_int = s_int.unstack(fill_value=0)
display(res_int)""",
         "Check data types after reshaping: missing combinations silently upcast integer IDs to floats."),

        # 24
        ("Case 24: Calling .query() with Column Names Containing Spaces",
         """df_space = pd.DataFrame({'Total Revenue': [100, 200]})
# BROKEN:
try:
    df_space.query("Total Revenue > 150")
except Exception as e:
    print('Caught Exception:', type(e), e)""",
         "Column names with spaces break expression parsing in `query()`.",
         "Wrap spaced column names in backticks: `` `Total Revenue` ``.",
         """# CORRECT:
res = df_space.query("`Total Revenue` > 150")
display(res)""",
         "Standardize column headers to snake_case early to avoid backtick syntax."),

        # 25
        ("Case 25: Applying eval() on Unsupported Complex Python Objects",
         """df_obj = pd.DataFrame({'data': [{'a': 1}, {'a': 2}]})
# BROKEN: eval() does not support dictionary key lookups!
try:
    df_obj.eval("val = data['a']")
except Exception as e:
    print('Caught Exception:', type(e), e)""",
         "`eval()` only supports mathematical operations on scalar numerical and boolean arrays.",
         "Use `.assign()` or vector transformations for complex Python objects.",
         """# CORRECT:
res = df_obj.assign(val=lambda x: [d['a'] for d in x['data']])
display(res)""",
         "Reserve `eval()` strictly for compound vectorized numerical arithmetic."),

        # 26
        ("Case 26: Stacking Sparse Data and Explicit NaN Cleanup",
         """df_nan = pd.DataFrame({'A': [10, np.nan], 'B': [np.nan, 20]}, index=['R1', 'R2'])
# In modern Pandas, stack() preserves NaNs. If you need clean non-null pairs:
stacked_raw = df_nan.stack()""",
         "Modern Pandas stack retains structural NaNs. Assuming all output coordinates contain values leads to unexpected nulls.",
         "Explicitly chain `.dropna()` after `.stack()` when null combinations must be excluded.",
         """# CORRECT:
stacked_clean = df_nan.stack().dropna()
print(stacked_clean)""",
         "Always explicitly verify null counts when stacking sparse matrices."),

        # 27
        ("Case 27: Applying json_normalize() on Already Flattened Series",
         """nested_series = pd.Series([{'a': 1}, {'a': 2}])
# BROKEN: Passing Series directly to json_normalize produces index column
res = pd.json_normalize(nested_series)""",
         "Passing a Series to `json_normalize` can treat the Series as a list of dicts, but passing a column name directly fails.",
         "Convert the column to a Python list: `pd.json_normalize(df['col'].tolist())`.",
         """# CORRECT:
res = pd.json_normalize(nested_series.tolist())
display(res)""",
         "Always pass a list of dictionaries to `json_normalize`."),

        # 28
        ("Case 28: Using Inplace=True Inside Method Chains",
         """df_chain = pd.DataFrame({'a': [3, 1, 2]})
# BROKEN: sort_values(inplace=True) returns None, breaking the chain!
try:
    df_chain.sort_values('a', inplace=True).reset_index()
except AttributeError as e:
    print('Caught AttributeError:', e)""",
         "`inplace=True` returns `None`, terminating any method chain immediately.",
         "Never use `inplace=True` inside method chains; let methods return new objects.",
         """# CORRECT:
res = df_chain.sort_values('a').reset_index(drop=True)
display(res)""",
         "`inplace=True` is officially discouraged in modern Pandas and breaks functional patterns."),

        # 29
        ("Case 29: Forgetting to Convert Date Strings Before Reshaping",
         """df_dt = pd.DataFrame({'date': ['2025-01-01', '2025-02-01'], 'sales': [100, 200]})
# BROKEN: String dates sort alphabetically, not chronologically!""",
         "String representations of dates can sort out of chronological order if formatted non-ISO.",
         "Cast to `pd.to_datetime()` before any sorting or pivoting.",
         """# CORRECT:
df_dt_clean = df_dt.assign(date=pd.to_datetime(df_dt['date'])).sort_values('date')
display(df_dt_clean)""",
         "Always validate datetime dtypes before performing timeseries pivots."),

        # 30
        ("Case 30: Accidental Modification of Slice (SettingWithCopy on View)",
         """df_big = pd.DataFrame({'val': [1, 2, 3, 4]})
sub_view = df_big[df_big['val'] > 2]
# BROKEN: sub_view['new'] = 10 triggers SettingWithCopyWarning!""",
         "Filtering with `df[...]` returns a view or copy with unknown lineage.",
         "Explicitly call `.copy()` when carving out a working subset.",
         """# CORRECT:
sub_copy = df_big[df_big['val'] > 2].copy()
sub_copy['new'] = 10
display(sub_copy)""",
         "Always append `.copy()` when creating independent working slices from filtered DataFrames.")
    ]

    for title, broken_code, err_desc, diag, corr_code, lesson in debugging_cases:
        cells.append(('markdown', f"""### 🛠️ {title}
* **Symptom / Error**: {err_desc}
* **Diagnosis**: {diag}
* **Professional Lesson**: {lesson}"""))

        safe_title = title.replace("'", "")
        full_code = f"# {safe_title}\nprint('--- Running Diagnostic for {safe_title} ---')\n" + broken_code + "\n\n" + corr_code
        cells.append(('code', full_code))

    # Section 48: 20 Independent Challenges
    cells.append(('markdown', """---

# 🏆 48. 20 Independent Real-World Challenges

In this section, **you are not told which Pandas methods to use**.
Analyze each business problem, inspect the data structure, define the target grain, and construct the optimal solution using:
`set_index`, `reset_index`, `MultiIndex`, `melt`, `pivot`, `pivot_table`, `stack`, `unstack`, `explode`, `assign`, `pipe`, or `query`.

### Difficulty Distribution:
* **Intermediate**: Challenges 1–5
* **Advanced**: Challenges 6–12
* **Expert**: Challenges 13–20"""))

    challenges_def = [
        # Intermediate 1-5
        ("Challenge 01: Employee Skill Profiling (Intermediate)",
         "Given employee records with a comma-delimited string of certifications, produce a frequency table of certifications per department.",
         """emp_certs = pd.DataFrame({
    'dept': ['Engineering', 'Engineering', 'Marketing'],
    'emp_id': ['E1', 'E2', 'E3'],
    'certs': ['AWS, Kubernetes, Terraform', 'AWS, Python', 'SEO, Google Analytics, Python']
})""",
         """# Challenge 01 Solution
ch1_res = (
    emp_certs
    .assign(cert=emp_certs['certs'].str.split(','))
    .explode('cert')
    .assign(cert=lambda x: x['cert'].str.strip())
    .groupby(['dept', 'cert'])
    .size()
    .unstack(fill_value=0)
)
print("Challenge 01 Result:")
display(ch1_res)"""),

        ("Challenge 02: Reshaping Sensor Outliers (Intermediate)",
         "Given wide hourly sensor readings (H1..H4), unpivot to long format, flag readings exceeding 90.0, and count outliers per sensor.",
         """sensors = pd.DataFrame({
    'sensor_id': ['S1', 'S2', 'S3'],
    'H1': [72.1, 91.4, 68.0],
    'H2': [74.5, 94.2, 70.1],
    'H3': [89.9, 93.0, 92.5],
    'H4': [91.0, 88.5, 89.0]
})""",
         """# Challenge 02 Solution
ch2_res = (
    sensors
    .melt(id_vars='sensor_id', var_name='hour', value_name='reading')
    .assign(is_outlier=lambda x: x['reading'] > 90.0)
    .groupby('sensor_id')['is_outlier']
    .sum()
    .reset_index(name='outlier_count')
)
print("Challenge 02 Result:")
display(ch2_res)"""),

        ("Challenge 03: Executive Matrix with Margins (Intermediate)",
         "Create a region-by-channel sales matrix that includes grand totals for both rows and columns, handling duplicate transactions automatically.",
         """sales_log = pd.DataFrame({
    'region': ['East', 'East', 'West', 'West', 'East'],
    'channel': ['Online', 'Retail', 'Online', 'Retail', 'Online'],
    'amount': [1200, 800, 1500, 950, 400]
})""",
         """# Challenge 03 Solution
ch3_res = pd.pivot_table(
    sales_log,
    index='region',
    columns='channel',
    values='amount',
    aggfunc='sum',
    margins=True,
    margins_name='Total',
    fill_value=0
)
print("Challenge 03 Result:")
display(ch3_res)"""),

        ("Challenge 04: Product Attribute Flattening (Intermediate)",
         "Given products with nested dictionary specifications, flatten the specifications into separate columns with clean prefixes.",
         """raw_products = pd.DataFrame({
    'sku': ['SKU_1', 'SKU_2'],
    'specs': [{'ram': '16GB', 'cpu': 'i7'}, {'ram': '32GB', 'cpu': 'M3'}]
})""",
         """# Challenge 04 Solution
specs_flat = pd.json_normalize(raw_products['specs']).add_prefix('spec_')
ch4_res = pd.concat([raw_products.drop(columns='specs'), specs_flat], axis=1)
print("Challenge 04 Result:")
display(ch4_res)"""),

        ("Challenge 05: Safe Currency Alignment (Intermediate)",
         "Calculate net profit across two stores with non-identical expense categories, ensuring categories without expenses don't become NaN.",
         """rev = pd.Series([10000, 8000, 5000], index=['A', 'B', 'C'])
exp = pd.Series([6000, 3000], index=['A', 'C'])""",
         """# Challenge 05 Solution
ch5_res = rev.sub(exp, fill_value=0).rename('net_profit')
print("Challenge 05 Result:")
print(ch5_res)"""),

        # Advanced 6-12
        ("Challenge 06: Multi-Level Slicing and Imputation (Advanced)",
         "Construct a MultiIndex table of store performance by Year and Quarter, slice FY24 Q3 to FY25 Q2, and fill missing revenue with median.",
         """idx_ch6 = pd.MultiIndex.from_product([['FY24', 'FY25'], ['Q1', 'Q2', 'Q3', 'Q4']], names=['year', 'quarter'])
df_ch6 = pd.DataFrame({'rev': [100, 120, np.nan, 140, 150, 160, 170, 180]}, index=idx_ch6)""",
         """# Challenge 06 Solution
ch6_res = (
    df_ch6
    .sort_index()
    .loc[pd.IndexSlice['FY24':'FY25', ['Q3', 'Q4', 'Q1', 'Q2']], :]
    .assign(rev_imputed=lambda x: x['rev'].fillna(x['rev'].median()))
)
print("Challenge 06 Result:")
display(ch6_res)"""),

        ("Challenge 07: Cohort Retention Matrix (Advanced)",
         "Given customer transactions with signup cohort and activity month, build an active customer retention matrix.",
         """cohort_df = pd.DataFrame({
    'cohort': ['Jan25', 'Jan25', 'Jan25', 'Feb25', 'Feb25'],
    'active_month': ['M0', 'M1', 'M2', 'M0', 'M1'],
    'active_users': [1000, 650, 480, 800, 520]
})""",
         """# Challenge 07 Solution
ch7_res = cohort_df.pivot(index='cohort', columns='active_month', values='active_users').fillna(0).astype(int)
print("Challenge 07 Result:")
display(ch7_res)"""),

        ("Challenge 08: Delimited Basket Explode & Market Share (Advanced)",
         "From order records with semicolon-separated items, determine the overall volume market share of each item.",
         """baskets = pd.DataFrame({
    'order_id': [101, 102, 103],
    'items_str': ['Apples;Oranges;Bananas', 'Apples;Bananas', 'Bananas;Milk']
})""",
         """# Challenge 08 Solution
ch8_res = (
    baskets
    .assign(item=baskets['items_str'].str.split(';'))
    .explode('item')
    .groupby('item')
    .size()
    .reset_index(name='count')
    .assign(share_pct=lambda x: (x['count'] / x['count'].sum() * 100).round(1))
    .sort_values(by='share_pct', ascending=False)
)
print("Challenge 08 Result:")
display(ch8_res)"""),

        ("Challenge 09: Dynamic Reshaping Pipeline (Advanced)",
         "Write a reusable pipe function that takes any wide quarterly DataFrame, melts it, standardizes quarter names, and adds a fiscal year column.",
         """q_data = pd.DataFrame({'entity': ['E1'], '2024_Q1': [100], '2024_Q2': [150]})""",
         """# Challenge 09 Solution
def reshape_quarterly(df, id_col='entity'):
    return (
        df.melt(id_vars=id_col, var_name='q_str', value_name='val')
        .assign(
            year=lambda x: x['q_str'].str.split('_').str[0].astype(int),
            quarter=lambda x: x['q_str'].str.split('_').str[1]
        )
        .drop(columns='q_str')
    )
ch9_res = q_data.pipe(reshape_quarterly)
print("Challenge 09 Result:")
display(ch9_res)"""),

        ("Challenge 10: Multi-Metric Aggregation and Safe Flattening (Advanced)",
         "Compute sum, mean, and std of sales by store and region, and produce a database-ready flat table with snake_case names.",
         """sales_feed = pd.DataFrame({
    'region': ['East', 'East', 'West', 'West'],
    'store': ['S1', 'S2', 'S3', 'S4'],
    'sales': [120, 180, 210, 250]
})""",
         """# Challenge 10 Solution
ch10_agg = sales_feed.groupby(['region', 'store']).agg({'sales': ['sum', 'mean', 'count']})
ch10_agg.columns = [f"{c[0]}_{c[1]}" for c in ch10_agg.columns]
ch10_res = ch10_agg.reset_index()
print("Challenge 10 Result:")
display(ch10_res)"""),

        ("Challenge 11: Cross-Sectional Operational Audit (Advanced)",
         "Extract an inner level cross-section for a critical SKU across all distribution centers without dropping the SKU identifier.",
         """idx_inv = pd.MultiIndex.from_tuples([('DC_North', 'SKU_99'), ('DC_South', 'SKU_99'), ('DC_South', 'SKU_01')], names=['dc', 'sku'])
df_inv = pd.DataFrame({'qty': [500, 320, 110]}, index=idx_inv)""",
         """# Challenge 11 Solution
ch11_res = df_inv.xs('SKU_99', level='sku', drop_level=False)
print("Challenge 11 Result:")
display(ch11_res)"""),

        ("Challenge 12: Inverting Hierarchical Matrix using Swaplevel and Unstack (Advanced)",
         "Given a multi-index summary of (Year, Dept, Metric), invert the table so Dept is columns and Year is rows.",
         """idx_inv2 = pd.MultiIndex.from_tuples([(2024, 'IT'), (2024, 'HR'), (2025, 'IT'), (2025, 'HR')], names=['year', 'dept'])
df_inv2 = pd.DataFrame({'cost': [500, 300, 600, 350]}, index=idx_inv2)""",
         """# Challenge 12 Solution
ch12_res = df_inv2.unstack(level='dept')
print("Challenge 12 Result:")
display(ch12_res)"""),

        # Expert 13-20
        ("Challenge 13: Customer 360 Feature Store Generation (Expert)",
         "From raw transaction logs, build an ML-ready Customer 360 table containing total spend, average order value, preferred category, and monthly spending trajectory.",
         """ch13_raw = pd.DataFrame({
    'cust_id': ['C1', 'C1', 'C2', 'C2', 'C1'],
    'cat': ['Tech', 'Tech', 'Home', 'Home', 'Tech'],
    'month': ['Jan', 'Feb', 'Jan', 'Feb', 'Mar'],
    'amount': [200, 300, 150, 180, 400]
})""",
         """# Challenge 13 Solution
# 1. Total & AOV
cust_base = ch13_raw.groupby('cust_id').agg(
    total_spend=('amount', 'sum'),
    avg_order_val=('amount', 'mean'),
    order_count=('amount', 'count')
)
# 2. Monthly trajectory wide
cust_monthly = ch13_raw.pivot_table(index='cust_id', columns='month', values='amount', aggfunc='sum', fill_value=0).add_prefix('spend_')
# Combine
ch13_res = cust_base.join(cust_monthly).reset_index()
print("Challenge 13 Result:")
display(ch13_res)"""),

        ("Challenge 14: Dynamic Currency Conversion & Tax Normalization Pipeline (Expert)",
         "Build an enterprise pipe function that ingests multi-currency sales, joins exchange rates, converts to USD, computes regional VAT, and asserts reconciliation.",
         """tx_curr = pd.DataFrame({
    'order': [1, 2],
    'curr': ['EUR', 'GBP'],
    'amt': [100.0, 100.0]
})
rates = {'EUR': 1.08, 'GBP': 1.28}""",
         """# Challenge 14 Solution
def currency_normalizer(df, rate_dict):
    return (
        df.assign(
            fx_rate=lambda x: x['curr'].map(rate_dict),
            amt_usd=lambda x: (x['amt'] * x['fx_rate']).round(2),
            vat_usd=lambda x: (x['amt_usd'] * 0.20).round(2),
            total_usd=lambda x: (x['amt_usd'] + x['vat_usd']).round(2)
        )
    )
ch14_res = tx_curr.pipe(currency_normalizer, rate_dict=rates)
assert np.isclose(ch14_res['total_usd'].sum(), (108*1.2 + 128*1.2))
print("Challenge 14 Result:")
display(ch14_res)"""),

        ("Challenge 15: Parallel Unnesting of Variable-Length JSON API Logs (Expert)",
         "Given raw API response logs with irregular nested line items, flatten headers and line items into a relational fact table without losing root request metadata.",
         """api_logs = [
    {'req_id': 'R1', 'status': 200, 'payload': {'items': [{'sku': 'A', 'qty': 1}, {'sku': 'B', 'qty': 2}]}},
    {'req_id': 'R2', 'status': 500, 'payload': {'items': []}}
]""",
         """# Challenge 15 Solution
norm_root = pd.json_normalize(api_logs)
exploded_items = norm_root.explode('payload.items').reset_index(drop=True)
items_norm = pd.json_normalize(exploded_items['payload.items'].dropna().tolist())

ch15_res = pd.concat([
    exploded_items.drop(columns='payload.items'),
    items_norm
], axis=1)
print("Challenge 15 Result:")
display(ch15_res)"""),

        ("Challenge 16: Automated Lexsort MultiIndex Repair Utility (Expert)",
         "Create a function `repair_multiindex(df)` that checks whether a DataFrame's index is properly sorted, logs a warning if unsorted, sorts it, and returns the optimized DataFrame.",
         """df_unrepaired = pd.DataFrame({'x': [1, 2, 3]}, index=pd.MultiIndex.from_tuples([(3, 'B'), (1, 'A'), (2, 'C')]))""",
         """# Challenge 16 Solution
def repair_multiindex(df: pd.DataFrame) -> pd.DataFrame:
    if not df.index.is_monotonic_increasing:
        print("[WARNING] Index unsorted! Lexsort repair initiated...")
        return df.sort_index()
    return df

ch16_res = repair_multiindex(df_unrepaired)
assert ch16_res.index.is_monotonic_increasing
print("Challenge 16 Result:")
display(ch16_res)"""),

        ("Challenge 17: Market Basket Pairwise Jaccard Similarity (Expert)",
         "Compute pairwise Jaccard similarity between all products based on order baskets.",
         """basket_pairs = pd.DataFrame({
    'order': [1, 1, 2, 2, 3],
    'product': ['P1', 'P2', 'P1', 'P3', 'P2']
})""",
         """# Challenge 17 Solution
# Create binary indicator matrix
basket_matrix = pd.crosstab(basket_pairs['order'], basket_pairs['product'])
# Compute intersection and union
intersection = basket_matrix.T.dot(basket_matrix)
item_counts = basket_matrix.sum(axis=0)
union = np.add.outer(item_counts.values, item_counts.values) - intersection.values
jaccard = (intersection / union).round(3)
print("Challenge 17 Jaccard Similarity Matrix:")
display(jaccard)"""),

        ("Challenge 18: Zero-Imputed Multi-Dimensional Cross-Tabulation (Expert)",
         "Build a 3-dimensional multi-level pivot table of store $\\times$ dept $\\times$ quarter sales, ensuring complete grid coverage with zero imputation.",
         """raw_3d = pd.DataFrame({
    'store': ['S1', 'S2'],
    'dept': ['Food', 'Tech'],
    'quarter': ['Q1', 'Q2'],
    'sales': [1000, 2000]
})""",
         """# Challenge 18 Solution
all_stores = ['S1', 'S2']
all_depts = ['Food', 'Tech']
all_qtrs = ['Q1', 'Q2']
full_idx = pd.MultiIndex.from_product([all_stores, all_depts], names=['store', 'dept'])

ch18_res = (
    pd.pivot_table(raw_3d, index=['store', 'dept'], columns='quarter', values='sales', aggfunc='sum', fill_value=0)
    .reindex(full_idx, fill_value=0)
)
print("Challenge 18 Complete Balanced Grid:")
display(ch18_res)"""),

        ("Challenge 19: High-Performance Memory Footprint Reducer (Expert)",
         "Build a pipe function `optimize_memory(df)` that converts object columns to categories if cardinality < 50%, downcasts integers, and prints MB saved.",
         """big_df = pd.DataFrame({
    'cat_col': ['TypeA', 'TypeB', 'TypeA'] * 1000,
    'int_col': [10, 20, 30] * 1000
})""",
         """# Challenge 19 Solution
def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    mem_before = df.memory_usage(deep=True).sum() / 1024
    df_opt = df.copy()
    for col in df_opt.columns:
        if (df_opt[col].dtype == 'object' or str(df_opt[col].dtype).startswith('string')) and df_opt[col].nunique() / len(df_opt) < 0.5:
            df_opt[col] = df_opt[col].astype('category')
        elif pd.api.types.is_integer_dtype(df_opt[col]):
            df_opt[col] = pd.to_numeric(df_opt[col], downcast='integer')
    mem_after = df_opt.memory_usage(deep=True).sum() / 1024
    print(f"Memory: {mem_before:.1f} KB -> {mem_after:.1f} KB ({((mem_before-mem_after)/mem_before)*100:.1f}% reduction)")
    return df_opt

ch19_res = big_df.pipe(optimize_memory)
display(ch19_res.head(3))"""),

        ("Challenge 20: Full-Cycle Analytical Reshaping Pipeline (Expert)",
         "Synthesize ingestion, snake_case conversion, validation, feature calculation, wide pivoting, stacking, unstacking, and export validation in a single 25-line chained pipeline.",
         """raw_enterprise_log = pd.DataFrame({
    ' Store ': [' S1 ', ' S2 ', ' S1 '],
    ' Category ': [' Tech ', ' Tech ', ' Home '],
    ' Q1 Revenue ': [1000, 1500, 800],
    ' Q2 Revenue ': [1200, 1400, 900]
})""",
         """# Challenge 20 Solution
ch20_res = (
    raw_enterprise_log
    .rename(columns=lambda c: c.strip().lower().replace(' ', '_'))
    .assign(
        store=lambda x: x['store'].str.strip(),
        category=lambda x: x['category'].str.strip()
    )
    .melt(id_vars=['store', 'category'], var_name='quarter', value_name='revenue')
    .assign(quarter=lambda x: x['quarter'].str.split('_').str[0].str.upper())
    .pivot_table(index=['store', 'category'], columns='quarter', values='revenue', aggfunc='sum', fill_value=0)
    .stack()
    .unstack(level='category')
    .reset_index()
)
print("Challenge 20 Master Pipeline Result:")
display(ch20_res)""")
    ]

    for title, desc, starter, sol in challenges_def:
        cells.append(('markdown', f"""### 🎯 {title}
* **Problem**: {desc}
```python
{starter}
```"""))
        cells.append(('code', f"{starter}\n\n{sol}"))

    return cells
