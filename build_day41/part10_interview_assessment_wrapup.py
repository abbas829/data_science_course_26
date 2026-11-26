"""
part10_interview_assessment_wrapup.py - Week 6 Day 41
Sections 57-66: 100 Interview Questions & Answers, 50 Common Mistakes & Fixes,
100-Question Final Assessment & Answer Key, 3-Hour Practical Exam & Solution,
Expert Decision Guide, Professional Workflow, 12 Master Mental Models,
Master Cheat Sheet, Mastery Checklist, and Day 42 Preview.
"""

def get_cells():
    cells = []

    # Section 57: 100 Interview Questions
    cells.append(('markdown', """---

# 💼 57. Senior Data Science Interview Preparation: 100 Questions & Answers

### 🏷️ Category 1: Indexing & Alignment (15 Questions)
1. **Q: What is the fundamental difference between an index and an ordinary DataFrame column?**
   * **A**: An index is an immutable, hashable coordinate axis that provides $O(1)$ constant-time row lookup, relational alignment during arithmetic/merges, and hierarchical representation. Ordinary columns are 1D data vectors.
2. **Q: How does `.loc` differ from `.iloc` in terms of slicing endpoints?**
   * **A**: `.loc` label-based slicing is **inclusive** of both start and stop (`'A':'C'` includes `'C'`). `.iloc` integer-based slicing is **exclusive** of the stop endpoint (`0:3` includes offsets 0, 1, 2).
3. **Q: Why is hardcoding integer offsets with `.iloc` risky in production ETL?**
   * **A**: If upstream schemas change (columns added, reordered, or deleted), integer offsets will silently select the wrong data types or columns without throwing errors.
4. **Q: What does `verify_integrity=True` do in `df.set_index()`?**
   * **A**: It scans the designated key and raises a `ValueError` if duplicate values are detected, guaranteeing primary key uniqueness.
5. **Q: Why does adding two Series with different indexes result in `NaN`?**
   * **A**: Pandas aligns operations by label. If a label exists in Series A but not in Series B, Pandas takes the outer join and inserts `NaN` for missing coordinates.
6. **Q: How do you prevent silent `NaN`s during Series subtraction?**
   * **A**: Use the method form `.sub(other, fill_value=0.0)`.
7. **Q: What happens when you call `df.reset_index(drop=True)`?**
   * **A**: The current index is completely discarded and replaced with a clean `RangeIndex(0, 1, 2, ...)`.
8. **Q: Can an index contain duplicate values in Pandas?**
   * **A**: Yes, by default Pandas indexes do not enforce uniqueness. However, duplicate indices degrade lookups from $O(1)$ to $O(N)$ and cause Cartesian row explosion during joins.
9. **Q: What is an index level name and how do you access it?**
   * **A**: An index level name is the string identifier of the index axis, accessed via `df.index.name` (or `df.index.names` for MultiIndex).
10. **Q: How do you rename an index without resetting it?**
    * **A**: `df.rename_axis('new_index_name')` or `df.index.rename('new_name')`.
11. **Q: Why is sorting the index via `df.sort_index()` recommended before slicing?**
    * **A**: Sorted indexes allow binary search $O(\\log N)$ lookups and prevent `PerformanceWarning: indexing past lexsort depth`.
12. **Q: What is `RangeIndex` and why is it memory efficient?**
    * **A**: `RangeIndex` is a lazy, generated sequence defined solely by start, stop, and step, consuming virtually $0$ bytes of memory.
13. **Q: How do you convert an index into a regular column without `reset_index()`?**
    * **A**: `df.assign(col_name=df.index)`.
14. **Q: What is monotonic index ordering?**
    * **A**: An index where labels are strictly non-decreasing (`.is_monotonic_increasing`) or non-increasing (`.is_monotonic_decreasing`).
15. **Q: How does Pandas handle boolean indexing inside `.loc`?**
    * **A**: It evaluates the boolean mask array, aligns it to the index, and returns rows where the mask is `True`.

---

### 🏛️ Category 2: MultiIndex Mechanics (15 Questions)
16. **Q: What is a MultiIndex?**
    * **A**: A multi-level hierarchical index allowing $N$-dimensional data cubes to be represented in 2D tabular memory.
17. **Q: What are MultiIndex `levels` and `codes`?**
    * **A**: `levels` stores the unique category labels for each level. `codes` stores compact integer arrays mapping each row to its level label index.
18. **Q: What factory method generates a complete Cartesian grid MultiIndex?**
    * **A**: `pd.MultiIndex.from_product([list1, list2, ...], names=[...])`.
19. **Q: How do you select an exact row from a 2-level MultiIndex using `.loc`?**
    * **A**: Pass a tuple representing the coordinates: `df.loc[('Level0_Key', 'Level1_Key')]`.
20. **Q: What is `pd.IndexSlice` and why is it needed?**
    * **A**: An indexing helper that enables slicing syntax (`:`) inside multi-level index brackets: `df.loc[idx[:, 'Target_Level1'], :]`.
21. **Q: What is the advantage of `df.xs()` over `.loc`?**
    * **A**: `.xs()` allows direct cross-sectional selection on any level by name (`level='category'`) without specifying wildcards for preceding levels.
22. **Q: What does `drop_level=False` do in `.xs()`?**
    * **A**: It retains the filtered level in the resulting MultiIndex rather than dropping it.
23. **Q: How do MultiIndex columns arise naturally?**
    * **A**: When calling `groupby().agg()` with multiple aggregation functions across multiple columns.
24. **Q: Why should MultiIndex columns be flattened before writing to Parquet or SQL?**
    * **A**: Parquet and SQL tables require flat, 1D string column schemas. Multi-level headers create broken double headers or fail schema validation.
25. **Q: How do you flatten MultiIndex columns into snake_case strings?**
    * **A**: `df.columns = ['_'.join(c).strip() for c in df.columns]`.
26. **Q: How do you swap two index levels in a MultiIndex?**
    * **A**: `df.swaplevel(0, 1)` or `df.swaplevel('level_a', 'level_b')`.
27. **Q: How do you sort only the inner level of a MultiIndex?**
    * **A**: `df.sort_index(level='inner_level_name')`.
28. **Q: What is the output of `df.index.get_level_values(0)`?**
    * **A**: An Index containing the labels of Level 0 replicated for all rows.
29. **Q: Can you aggregate directly on a MultiIndex level without resetting the index?**
    * **A**: Yes, using `df.groupby(level='region').sum()`.
30. **Q: How do you convert a MultiIndex into ordinary DataFrame columns?**
    * **A**: Call `df.reset_index()`.

---

### 🔲 Category 3: Melt, Pivot & Reshaping (20 Questions)
31. **Q: Define Wide vs Long data.**
    * **A**: Wide data spreads repeated measurement variables across column headers. Long (tidy) data has one column per variable and one row per observation.
32. **Q: What does `pd.melt()` do?**
    * **A**: Unpivots a DataFrame from wide format to long format, collapsing column headers into row values.
33. **Q: What are `id_vars` in `pd.melt()`?**
    * **A**: Columns retained as identifier coordinates (not unpivoted).
34. **Q: What happens if `value_vars` is omitted in `pd.melt()`?**
    * **A**: Pandas unpivots all columns not included in `id_vars`.
35. **Q: What is the strict requirement of `df.pivot()`?**
    * **A**: Every combination of `(index, columns)` must be strictly unique.
36. **Q: What error does `df.pivot()` raise when duplicate keys exist?**
    * **A**: `ValueError: Index contains duplicate entries, cannot reshape`.
37. **Q: How does `pd.pivot_table()` resolve duplicate keys?**
    * **A**: By applying an aggregation function (`aggfunc`, defaulting to `'mean'`).
38. **Q: When should you choose `pivot()` over `pivot_table()`?**
    * **A**: When you want strict 1:1 reshaping and want the operation to fail fast if accidental duplicates exist.
39. **Q: What does `margins=True` do in `pivot_table()`?**
    * **A**: Adds row and column subtotals/grand totals.
40. **Q: How do you name the margin row/column in `pivot_table()`?**
    * **A**: `margins_name='Total'`.
41. **Q: Can `pivot_table()` accept multiple values columns?**
    * **A**: Yes, pass a list `values=['sales', 'profit']` to generate MultiIndex columns grouped by metric.
42. **Q: What does `fill_value=0.0` do in `pivot_table()`?**
    * **A**: Replaces structural `NaN` values resulting from absent coordinate combinations with 0.0.
43. **Q: Why does `pivot_table()` default to `'mean'` instead of `'sum'`?**
    * **A**: Historically modeled after spreadsheet pivot tables, but dangerous for financial metrics unless explicitly changed.
44. **Q: How do you pass different aggregation functions to different columns in `pivot_table()`?**
    * **A**: Pass a dictionary: `aggfunc={'sales': 'sum', 'units': 'mean'}`.
45. **Q: What is the difference between `crosstab()` and `pivot_table()`?**
    * **A**: `crosstab()` computes frequency counts by default from raw arrays, whereas `pivot_table()` aggregates an existing DataFrame.
46. **Q: How does melting impact the dataset row count?**
    * **A**: Row count multiplies by the number of unpivoted columns ($N_{\\text{new}} = N_{\\text{old}} \\times |\\text{value\\_vars}|$).
47. **Q: Can you pass a list of column names to `index` in `df.pivot()`?**
    * **A**: Yes, in Pandas 1.1+, multi-column index pivoting is fully supported.
48. **Q: What happens if an `id_vars` column is accidentally placed in `value_vars`?**
    * **A**: It gets unpivoted as a measurement, corrupting data integrity.
49. **Q: How do you preserve categorical column sorting across a pivot?**
    * **A**: Set the column dtype to `pd.Categorical` with `ordered=True` before pivoting.
50. **Q: How do you compute row percentage distributions across pivoted columns?**
    * **A**: `df.div(df.sum(axis=1), axis=0) * 100`.

---

### 🥞 Category 4: Stack & Unstack (15 Questions)
51. **Q: What does `df.stack()` do?**
    * **A**: Rotates column headers down into the innermost row index level, making the DataFrame taller.
52. **Q: What does `df.unstack()` do?**
    * **A**: Rotates an index level up into column headers, making the DataFrame wider.
53. **Q: What is the default level operated on by `stack()` and `unstack()`?**
    * **A**: The innermost level (`level=-1`).
54. **Q: What is the return type of `df.stack()` on a DataFrame with 1-level columns?**
    * **A**: A Series with a 2-level MultiIndex.
55. **Q: What does `dropna=False` do in `df.stack()`?**
    * **A**: Preserves rows with `NaN` values rather than silently dropping them.
56. **Q: How do you unstack the outer level of an index?**
    * **A**: `df.unstack(level=0)` or `df.unstack(level='outer_name')`.
57. **Q: When is `unstack()` preferred over `pivot()`?**
    * **A**: When data is already aggregated in a MultiIndex Series/DataFrame.
58. **Q: Can `stack()` and `unstack()` handle multiple levels simultaneously?**
    * **A**: Yes, pass a list of levels: `df.unstack(level=['region', 'quarter'])`.
59. **Q: Why does `unstack()` sometimes convert integers to floats?**
    * **A**: If missing combinations occur, Pandas inserts `np.nan`, which requires float representation in standard NumPy dtypes.
60. **Q: How do you prevent integer upcasting during `unstack()`?**
    * **A**: Pass `fill_value=0` or use Pandas nullable integer type `Int64`.
61. **Q: What is the algebraic relationship between `stack()` and `unstack()`?**
    * **A**: They are analytical inverses: `df.stack().unstack().equals(df)` is `True`.
62. **Q: How do you use `stack()` to rank correlations from a correlation matrix?**
    * **A**: Stack the square matrix, filter out self-correlations, and sort descending.
63. **Q: Does `stack()` sort the resulting index?**
    * **A**: It preserves the original ordering but places the stacked column level at the innermost index depth.
64. **Q: What error occurs if you try to `unstack()` a level name that does not exist?**
    * **A**: `KeyError` or `IndexError`.
65. **Q: How do you convert a stacked MultiIndex Series directly into a DataFrame with named columns?**
    * **A**: `s.unstack().reset_index()`.

---

### 💥 Category 5: Explode & Semi-Structured Data (10 Questions)
66. **Q: What does `df.explode()` do?**
    * **A**: Converts each element of a list-like cell into an individual row, replicating all other row values.
67. **Q: What happens if you explode an empty list `[]`?**
    * **A**: The row is preserved, and the exploded column receives `NaN`.
68. **Q: Can `df.explode()` unpack multiple columns at once?**
    * **A**: Yes (Pandas 1.3+), provided that all exploded columns have identical list lengths in each row.
69. **Q: What happens if multi-column explode encounters mismatched list lengths?**
    * **A**: Raises `ValueError: columns must have matching element counts`.
70. **Q: How do you explode a comma-separated string column?**
    * **A**: `df.assign(col=df['col'].str.split(',')).explode('col').assign(col=lambda x: x['col'].str.strip())`.
71. **Q: What happens to the DataFrame index during `explode()`?**
    * **A**: Original row index labels are replicated across all unnested rows. Always call `.reset_index(drop=True)` after exploding.
72. **Q: What is the primary analytical risk of `explode()`?**
    * **A**: Silent double-counting: parent-level metrics (e.g., total order amount) are replicated across exploded rows.
73. **Q: What does `pd.json_normalize()` do?**
    * **A**: Flattens semi-structured nested JSON dictionaries into 2D tabular DataFrames with dotted column names.
74. **Q: When would you combine `json_normalize()` and `explode()`?**
    * **A**: When handling API responses containing nested arrays of dictionaries (normalize root, explode array, normalize child dicts).
75. **Q: Does `df.explode()` work on sets or tuples?**
    * **A**: Yes, it supports lists, tuples, sets, and Series.

---

### 🔗 Category 6: Pipelines & Method Chaining (10 Questions)
76. **Q: Why is `df.assign()` preferred over direct assignment in method chains?**
    * **A**: `assign()` returns a new DataFrame, avoids `SettingWithCopyWarning`, and accepts lambdas that dynamically evaluate intermediate state.
77. **Q: How do you access intermediate DataFrame state in `assign()`?**
    * **A**: Use a callable: `assign(profit=lambda df_: df_['rev'] - df_['cost'])`.
78. **Q: What does `df.pipe()` do?**
    * **A**: Applies a custom callable to the DataFrame, passing the DataFrame as the first argument, enabling custom functions inside chains.
79. **Q: What is the contract of a function designed for `.pipe()`?**
    * **A**: It must accept a DataFrame as its first argument and return a DataFrame.
80. **Q: Why should method chains be enclosed in parentheses `(...)`?**
    * **A**: Parentheses allow Python expressions to span multiple lines cleanly without ugly backslash `\\` line continuations.
81. **Q: How do you reference local Python variables in `df.query()`?**
    * **A**: Prefix the variable with `@`: `df.query("sales >= @min_threshold")`.
82. **Q: What is the maximum recommended length for a method chain in production?**
    * **A**: 8 to 10 operations. Longer chains should be partitioned into logical pipeline functions using `.pipe()`.
83. **Q: How do you debug an intermediate step in a long method chain?**
    * **A**: Comment out downstream lines, or insert a custom logging pipe: `.pipe(lambda d: print(d.shape) or d)`.
84. **Q: What is the primary risk of using `inplace=True` in method chains?**
    * **A**: `inplace=True` returns `None`, terminating the chain immediately with an `AttributeError`.
85. **Q: Does method chaining improve performance?**
    * **A**: No, it improves readability and maintainability. Vectorization and proper dtypes improve performance.

---

### 🏎️ Category 7: Performance & Memory (5 Questions)
86. **Q: Why does `df.info()` underestimate memory usage for object columns?**
    * **A**: Standard `info()` only measures pointer array memory, ignoring the Python string objects on the heap. Use `memory_usage(deep=True)`.
87. **Q: What dtype conversion delivers the greatest memory savings for low-cardinality strings?**
    * **A**: Converting to `category`, which replaces string heap pointers with 1-byte integer category codes.
88. **Q: What does integer downcasting do?**
    * **A**: Converts 64-bit integers (`int64`, 8 bytes) to smaller integer widths (`int32`, `int16`, or `int8`) based on minimum and maximum values.
89. **Q: How does `df.eval()` reduce memory consumption?**
    * **A**: It uses NumExpr to compute compound mathematical expressions in CPU cache without allocating intermediate temporary array buffers.
90. **Q: When should you avoid `df.eval()`?**
    * **A**: For small DataFrames ($< 10,000$ rows) where string parsing overhead dominates, or when using custom Python functions.

---

### 🌐 Category 8: Real-World Scenarios (10 Questions)
91. **Q: An executive requests a monthly regional sales table in Excel. What methods do you chain?**
    * **A**: `groupby(['region', 'month'])['sales'].sum().unstack().to_excel()`.
92. **Q: A machine learning model requires customer feature vectors. How do you handle monthly spend columns?**
    * **A**: `pivot_table(index='cust_id', columns='month', values='spend', fill_value=0).add_prefix('spend_')`.
93. **Q: A marketing table has tags `"Promo, Fall25, Discount"`. How do you calculate conversion rate per tag?**
    * **A**: Split string by comma, explode tags, strip whitespace, group by tag, and compute mean conversion.
94. **Q: Merging two tables causes row count to balloon from 1,000 to 2,500. What happened?**
    * **A**: Cartesian multiplication due to duplicate join keys. Pass `validate='1:m'` to catch it.
95. **Q: You need to plot multi-store timeseries in Seaborn. What format is required?**
    * **A**: Long tidy format with columns `['date', 'store_id', 'metric']`.
96. **Q: How do you verify that reshaping did not lose or duplicate financial revenue?**
    * **A**: Assert that `np.isclose(df_wide['sales'].sum(), df_long['sales'].sum())`.
97. **Q: You need to extract Q1 metrics across 50 international subsidiaries. Which MultiIndex method is cleanest?**
    * **A**: `df.xs('Q1', level='quarter')`.
98. **Q: How do you prevent SettingWithCopyWarning when updating a filtered slice?**
    * **A**: Use `.loc[mask, 'col'] = value`, or append `.copy()` if an independent DataFrame is intended.
99. **Q: What is the proper pipeline sequence for raw data ingestion?**
    * **A**: Validate Schema $\\rightarrow$ Clean Headers $\\rightarrow$ Cast Types $\\rightarrow$ Impute/Filter $\\rightarrow$ Feature Engineer $\\rightarrow$ Reshape $\\rightarrow$ Validate Grain.
100. **Q: What is the most critical rule of data reshaping in data science?**
     * **A**: **Always know your grain.** Reshaping changes what one row represents. Misunderstanding grain causes invalid double counting and corrupt ML features."""))

    # Section 58: 50 Common Mistakes
    cells.append(('markdown', """---

# ⚠️ 58. 50 Common Reshaping & Indexing Mistakes and Fixes

```text
========================================================================================
                                 THE 50 RESHAPING SINS
========================================================================================
 1. Confusing Index with Column           ──► Trying to filter index with df['name']
 2. Overusing inplace=True                ──► Breaks method chains, returns None
 3. Unsorted MultiIndex Slicing           ──► Causes PerformanceWarning or KeyError
 4. Confusing .loc with .iloc             ──► Off-by-one errors from endpoint semantics
 5. Duplicate Pivot Collisions            ──► ValueError in df.pivot()
 6. Silent Mean Aggregation               ──► pivot_table defaulting to mean for revenue
 7. Missing id_vars in Melt               ──► Unpivots dimension attributes accidentally
 8. Incompatible Explode Lengths          ──► ValueError when arrays have different sizes
 9. Accidental Double Counting            ──► Summing parent spend after exploding line items
10. Unstacked Integer Upcasting           ──► Missing combinations cast int to float64
11. MultiIndex Column Flattening Fails    ──► Naive str() leaves parentheses in headers
12. Delimiter Whitespace Mismatch         ──► ' Python' != 'Python' after string split
13. Mutating Lambdas in assign()          ──► Referencing outer df instead of argument
14. Missing return in pipe()              ──► Pipe returns None, halting pipeline
15. Spaced Column Query Failures          ──► Forgetting backticks in df.query()
16. Unchecked Cartesian Merges            ──► Silent row explosion before reshaping
17. Arithmetic Alignment Silent NaN       ──► s1 + s2 silently replaces data with NaN
18. Confusing stack() with unstack()      ──► Inverting table dimensions accidentally
19. Blind Imputation with Zero            ──► Confusing structural absence with 0
20. Hardcoding iloc Column Offsets        ──► Fragile ETL breaking on schema changes
21. RangeIndex Replaced Silently          ──► reset_index() without drop=True creating index col
22. Passing Series to json_normalize      ──► Misinterpreting list-of-dicts input
23. Relying on Lexsort Depth              ──► Partial slicing fails on unsorted MultiIndex
24. Modifying Filtered Views              ──► SettingWithCopyWarning
25. String Dates in Timeseries Reshaping  ──► Alphabetical month sorting ('Apr' before 'Jan')
26. Dropping Needed Index Levels in xs()  ──► Forgetting drop_level=False
27. Slicing with [:] Inside Tuple Index   ──► SyntaxError; use pd.IndexSlice instead
28. Forgetting to Rename MultiIndex Axis  ──► Blank headers in exported CSVs
29. Non-Unique Primary Key set_index      ──► Degrades lookups from O(1) to O(N)
30. Missing Column Names after Stack      ──► Unnamed Series in downstream pipeline
31. Excessively Long Method Chains        ──► 20-line chains impossible to test or debug
32. Premature Optimization with eval()    ──► Slower runtime on small datasets
33. Using Python Loops to Reshape         ──► 100x performance penalty over vector melt
34. Shallow Memory Profiling              ──► info() missing heap string allocations
35. Forgetting Categorical Casts          ──► Wasting 80% RAM on repeated strings
36. Melting Aggregated Margins            ──► Unpivoting 'Total' row into observations
37. Accidental Index Level Destruction    ──► reset_index() on wrong level
38. Overwriting Existing Columns in assign──► Accidental loss of raw feature data
39. Applying Math on Object Dtypes        ──► String concatenation instead of numeric sum
40. Ignoring Cardinality in Pivots        ──► Creating million-column sparse matrices
41. Chained Query vs Boolean Logic        ──► df.query().query() instead of and
42. Modifying Index In-Place              ──► Index objects are immutable; reassignment required
43. Exploding Scalar Values               ──► TypeError when cell is not list-like
44. Naive Subtraction on Sparse Pivots    ──► NaN propagating across calculations
45. Forgetting col_level in reset_index   ──► Broken multi-level headers
46. Unvalidated Upstream Schemas          ──► Pipeline fails silently when columns missing
47. Dropping Duplicates Before Diagnostics──► Masking underlying data collection bugs
48. Inconsistent Casing in Categoricals   ──► 'North' vs 'north' creating duplicate pivot cols
49. Failing to Validate Row Invariants    ──► Row counts changing without detection
50. Confusing Reshaping with Aggregation  ──► Reshaping reorganizes; aggregation compresses
========================================================================================
```"""))

    # Section 59: 100-Question Final Assessment
    cells.append(('markdown', """---

# 📝 59. 100-Question Final Assessment & Answer Key

Test your comprehensive mastery. Complete all 100 questions before checking the answer key at the end.

### Indexing & .loc/.iloc (Q1–Q15)
1. What index type is automatically generated when creating a DataFrame from a dictionary? (A) MultiIndex (B) RangeIndex (C) CategoricalIndex (D) Int64Index
2. Which indexer includes the slice endpoint? (A) `.iloc` (B) `.loc` (C) Both (D) Neither
3. What is the complexity of index label lookup in a unique Index? (A) $O(N)$ (B) $O(\\log N)$ (C) $O(1)$ (D) $O(N^2)$
4. How do you prevent duplicate index creation? (A) `unique=True` (B) `verify_integrity=True` (C) `dedup=True` (D) `check=True`
5. What does `df.reset_index(drop=True)` do? (A) Moves index to column (B) Discards index (C) Sorts index (D) Renames index
6. What is the result of adding two Series with non-overlapping index labels? (A) 0 (B) Error (C) NaN (D) Empty Series
7. What method replaces missing values during Series addition? (A) `.add(fill_value=0)` (B) `fillna()` (C) `impute()` (D) `replace()`
8. How do you check if an index is sorted? (A) `.is_sorted` (B) `.is_monotonic_increasing` (C) `.check_sort()` (D) `.sorted()`
9. Which property returns the number of index levels? (A) `.nlevels` (B) `.depth` (C) `.levels_count` (D) `.size`
10. How do you rename an index axis? (A) `rename_axis()` (B) `set_name()` (C) `axis_name()` (D) `name()`
11. What happens if you slice `.loc[0:2]` on a string index? (A) Slices first 2 rows (B) Raises TypeError (C) Returns empty (D) Slices all
12. Why is `.iloc` unsafe in long-term ETL pipelines? (A) Slow (B) Schema changes break positional offsets (C) Deprecated (D) Uses too much RAM
13. What is the default name of an index reset to a column if it had no name? (A) `col_0` (B) `index` (C) `level_0` (D) `id`
14. Can an Index contain missing values (`NaN`)? (A) No (B) Yes (C) Only in DatetimeIndex (D) Only in MultiIndex
15. How do you test if two DataFrames have identical indices and values? (A) `==` (B) `.equals()` (C) `.match()` (D) `.same()`

### MultiIndex Mechanics (Q16–Q30)
16. What internal attributes define a MultiIndex? (A) keys and vals (B) levels and codes (C) names and rows (D) arrays and lists
17. What helper allows slice `:` syntax in MultiIndex `.loc`? (A) `pd.Slice` (B) `pd.IndexSlice` (C) `pd.MultiSlice` (D) `pd.RangeSlice`
18. What does `.xs('East', level='region')` do? (A) Drops East (B) Selects East cross-section (C) Deletes region (D) Sorts East
19. What is default `drop_level` in `.xs()`? (A) False (B) True (C) None (D) 0
20. How do you swap MultiIndex levels? (A) `swaplevel()` (B) `reorder()` (C) `invert()` (D) `flip()`
21. What happens when you aggregate multiple columns with multiple stats? (A) 1D Series (B) MultiIndex columns (C) Error (D) Wide matrix
22. How do you flatten MultiIndex columns into strings? (A) `flatten()` (B) List comprehension with `join` (C) `to_flat()` (D) `squeeze()`
23. What method builds a complete Cartesian grid index? (A) `from_arrays` (B) `from_product` (C) `from_tuples` (D) `from_grid`
24. What does `df.index.get_level_values(1)` return? (A) Level 1 values (B) Level 1 count (C) Level 1 codes (D) Level 1 name
25. Why must MultiIndexes be lexicographically sorted? (A) Required for binary search slicing (B) Looks better (C) Saves disk (D) Required for CSV
26. How do you sort a MultiIndex by level 0 descending? (A) `sort_index(level=0, ascending=False)` (B) `sort(0)` (C) `descend(0)` (D) `reverse(0)`
27. What does `df.groupby(level=0).sum()` do? (A) Aggregates by outer index level (B) Groups by column 0 (C) Error (D) Sums index numbers
28. Can MultiIndexes exist on columns? (A) No (B) Yes (axis=1) (C) Only in Series (D) Only in Panels
29. How do you remove an inner level from a MultiIndex? (A) `droplevel()` (B) `pop()` (C) `remove()` (D) `del`
30. What is the return type of `df.index.names`? (A) list (B) FrozenList (C) tuple (D) dict

### Reshaping: Wide, Long & Melt (Q31–Q50)
31. What is tidy data? (A) Clean strings (B) 1 row per observation, 1 column per variable (C) No nulls (D) Sorted index
32. What method unpivots wide columns into rows? (A) `pivot()` (B) `melt()` (C) `unstack()` (D) `explode()`
33. In `pd.melt()`, what are `id_vars`? (A) Columns to unpivot (B) Columns kept as identifiers (C) Primary keys (D) Value columns
34. In `pd.melt()`, what is `var_name`? (A) Name of new metric column (B) Name of new measurement column (C) Table name (D) Filter name
35. How does melting affect row count? (A) Unchanged (B) Decreases (C) Multiplies by unpivoted columns (D) Divides
36. What happens if `id_vars` is empty in `pd.melt()`? (A) Error (B) All columns unpivoted (C) Nothing (D) First col kept
37. What format is required by Seaborn `hue` parameter? (A) Wide matrix (B) Long tidy format (C) MultiIndex columns (D) JSON
38. Which is better for adding new time periods without schema migrations? (A) Wide format (B) Long format (C) Square matrix (D) Tuple format
39. What method converts tidy stock prices to a correlation matrix? (A) `melt()` (B) `pivot()` then `.corr()` (C) `explode()` (D) `stack()`
40. How do you select only specific columns to melt? (A) `value_vars=[...]` (B) `cols=[...]` (C) `keep=[...]` (D) `select=[...]`
41. What is the reverse of `pd.melt()`? (A) `df.explode()` (B) `df.pivot()` (C) `df.stack()` (D) `df.squeeze()`
42. Can `melt()` operate on a MultiIndex DataFrame? (A) Must reset index first (B) Yes directly (C) No never (D) Only on Series
43. What happens if `var_name` is omitted in `melt()`? (A) Named `'variable'` (B) Named `'metric'` (C) Error (D) Left blank
44. What happens if `value_name` is omitted in `melt()`? (A) Named `'value'` (B) Named `'amount'` (C) Error (D) Left blank
45. Why is long format preferred for database storage? (A) Normalized 3NF compliance (B) Uses more storage (C) Faster CSV read (D) No types
46. Can you melt multiple metric types simultaneously with wide_to_long? (A) No (B) Yes (C) Only in NumPy (D) Only in SQL
47. How do you sort a melted table by multiple columns? (A) `sort_values(['col1', 'col2'])` (B) `sort()` (C) `order_by()` (D) `arrange()`
48. What parameter in `melt` ignores the original index? (A) `ignore_index=True` (B) `drop=True` (C) `reset=True` (D) `no_index=True`
49. What is wide format most commonly used for? (A) Human reporting & spreadsheets (B) Machine learning training (C) Database storage (D) Kafka streaming
50. What is long format most commonly used for? (A) Visualization & modeling (B) Executive slide decks (C) Excel printouts (D) Manual entry

### Melt vs Pivot & Pivot Tables (Q51–Q65)
51. What error does `df.pivot()` raise on duplicate keys? (A) KeyError (B) ValueError (C) ReshapeError (D) IndexError
52. How does `pivot_table` handle duplicates? (A) Raises error (B) Aggregates them (C) Drops them (D) Keeps first
53. What is the default `aggfunc` in `pivot_table`? (A) sum (B) mean (C) count (D) median
54. How do you specify sum aggregation in `pivot_table`? (A) `aggfunc='sum'` (B) `func=sum` (C) `how='sum'` (D) `mode='sum'`
55. What does `margins=True` do in `pivot_table`? (A) Adds borders (B) Adds grand totals (C) Clips outliers (D) Re-indexes
56. How do you replace NaN with 0 in `pivot_table`? (A) `fillna=0` (B) `fill_value=0` (C) `na=0` (D) `zero=True`
57. What parameter renames the margin row/column? (A) `margins_name` (B) `total_name` (C) `margin_label` (D) `grand_name`
58. Can `pivot_table` apply different functions to different columns? (A) No (B) Yes via dict (C) Only with lambda (D) Only via SQL
59. What does `crosstab` compute by default? (A) Mean (B) Frequency count (C) Sum (D) Median
60. Can `df.pivot()` accept multiple columns for `index`? (A) Yes (B) No (C) Only in Python 2 (D) Only with MultiIndex
61. What happens if you pivot without specifying `values`? (A) Error (B) Pivots all remaining columns into MultiIndex (C) Pivots first col (D) Drops values
62. How do you diagnose duplicates before calling `pivot()`? (A) `df.duplicated(subset=[...])` (B) `df.has_dups()` (C) `df.unique()` (D) `df.check()`
63. Which is faster: `pivot()` or `pivot_table()`? (A) `pivot()` (B) `pivot_table()` (C) Identical (D) Depends on RAM
64. Can `pivot_table` take custom lambda functions? (A) Yes (B) No (C) Only built-ins (D) Only NumPy ufuncs
65. How do you remove the column index name after pivoting? (A) `df.columns.name = None` (B) `df.drop_name()` (C) `del df.col_name` (D) `reset_name()`

### Stack & Unstack (Q66–Q75)
66. Which operation moves columns into the index? (A) `unstack()` (B) `stack()` (C) `melt()` (D) `pivot()`
67. Which operation moves an index level into columns? (A) `unstack()` (B) `stack()` (C) `melt()` (D) `pivot()`
68. What level does `df.stack()` operate on by default? (A) 0 (outer) (B) -1 (innermost) (C) All (D) 1
69. What is the return type of `df.stack()` on single-level columns? (A) DataFrame (B) Series (C) ndarray (D) Index
70. What does `dropna=False` do in `df.stack()`? (A) Drops NaN (B) Keeps NaN combinations (C) Replaces with 0 (D) Errors on NaN
71. What parameter in `unstack()` replaces missing combinations? (A) `fill_value` (B) `impute` (C) `default` (D) `replace`
72. Can `unstack()` operate on regular columns? (A) Yes (B) No, only index levels (C) Only with MultiIndex (D) Only if numeric
73. How do you unstack level 0? (A) `df.unstack(level=0)` (B) `df.unstack(0)` (C) Both A and B (D) `df.unstack_outer()`
74. Why are `stack()` and `unstack()` called duals? (A) Require 2 inputs (B) Inverse operations of each other (C) Written by 2 authors (D) Fast
75. What happens to index names when you unstack? (A) Transferred to column index names (B) Deleted (C) Error (D) Lowercased

### Explode & Nested Data (Q76–Q85)
76. What does `df.explode('col')` do? (A) Deletes column (B) Unnests list elements into rows (C) Splits strings (D) Resets index
77. What happens if you explode an empty list `[]`? (A) Row deleted (B) Row kept with NaN (C) Error raised (D) Replaced with 0
78. What is the requirement for exploding multiple columns in parallel? (A) Same names (B) Identical list lengths in each row (C) Same dtypes (D) Sorted
79. How do you split a delimited string column before exploding? (A) `df['col'].str.split(',')` (B) `split()` (C) `parse()` (D) `tokenize()`
80. What happens to the DataFrame index during `explode()`? (A) Reset to 0..N (B) Replicated for each unnested item (C) Deleted (D) Inverted
81. What function flattens semi-structured JSON objects? (A) `pd.json_normalize()` (B) `pd.flatten_json()` (C) `pd.parse_dict()` (D) `pd.dict_to_df()`
82. What is the separator used for nested dictionary keys in `json_normalize`? (A) `_` (B) `.` (dot) (C) `/` (D) `:`
83. What is the main data integrity hazard of `explode()`? (A) Memory leak (B) Silent double counting of parent metrics (C) Type casting (D) Index loss
84. Can `explode()` unnest tuples? (A) Yes (B) No, only lists (C) Only dicts (D) Only sets
85. How do you remove leading whitespace from exploded string items? (A) `.str.strip()` (B) `.clean()` (C) `.trim()` (D) `.strip_all()`

### Pipelines & Method Chaining (Q86–Q95)
86. What method assigns new columns while returning a new DataFrame? (A) `mutate()` (B) `assign()` (C) `add_col()` (D) `create()`
87. Why use lambdas inside `assign()`? (A) Faster (B) Accesses intermediate DataFrame state in chain (C) Required (D) Saves memory
88. What method applies custom functions within a chain? (A) `apply()` (B) `pipe()` (C) `map()` (D) `transform()`
89. What must a function passed to `.pipe()` accept as its first argument? (A) None (B) DataFrame (C) Series (D) Column list
90. How do you wrap multi-line method chains cleanly in Python? (A) Enclosing in `(...)` (B) Trailing `\\` (C) Trailing commas (D) Semicolons
91. What symbol injects local Python variables into `df.query()`? (A) `$` (B) `@` (C) `%` (D) `&`
92. What engine powers `df.eval()`? (A) CPython (B) Cython (C) NumExpr (D) Numba
93. Why is `inplace=True` forbidden in method chains? (A) Deprecated (B) Returns `None`, breaking the chain (C) Slow (D) Memory heavy
94. When is `query()` better than boolean masking? (A) Long method chains (B) Regex (C) Spaces in headers (D) Categoricals
95. What does `.pipe(lambda d: print(d.shape) or d)` do? (A) Crashes (B) Prints shape and passes DataFrame along (C) Filters (D) Deletes

### Data Grain & Integrity (Q96–Q100)
96. What is data grain? (A) Table size (B) What 1 row represents in the real world (C) File format (D) Column count
97. What happens if you sum customer spend after exploding order line items? (A) Correct total (B) Double counting spend per line item (C) Error (D) Zero
98. What method checks for primary key uniqueness in a column? (A) `.is_unique` (B) `.check_pk()` (C) `.unique_keys()` (D) `.distinct()`
99. When is downcasting integers to `int16` safe? (A) Always (B) When values stay within $[-32,768, 32,767]$ (C) Only positive (D) Never
100. What comes first in professional data science engineering? (A) Premature speed optimization (B) Correctness and grain integrity (C) Clever one-liners (D) Complex pipelines

---

### 🔑 Final Assessment Answer Key
| Q | Ans | Q | Ans | Q | Ans | Q | Ans | Q | Ans | Q | Ans | Q | Ans | Q | Ans | Q | Ans | Q | Ans |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | B | **11** | B | **21** | B | **31** | B | **41** | B | **51** | B | **61** | B | **71** | A | **81** | A | **91** | B |
| **2** | B | **12** | B | **22** | B | **32** | B | **42** | A | **52** | B | **62** | A | **72** | B | **82** | B | **92** | C |
| **3** | C | **13** | B | **23** | B | **33** | B | **43** | A | **53** | B | **63** | A | **73** | C | **83** | B | **93** | B |
| **4** | B | **14** | B | **24** | A | **34** | A | **44** | A | **54** | A | **64** | A | **74** | B | **84** | A | **94** | A |
| **5** | B | **15** | B | **25** | A | **35** | C | **45** | A | **55** | B | **65** | A | **75** | A | **85** | A | **95** | B |
| **6** | C | **16** | B | **26** | A | **36** | B | **46** | B | **56** | B | **66** | B | **76** | B | **86** | B | **96** | B |
| **7** | A | **17** | B | **27** | A | **37** | B | **47** | A | **57** | A | **67** | B | **77** | B | **87** | B | **97** | B |
| **8** | B | **18** | B | **28** | B | **38** | B | **48** | A | **58** | B | **68** | B | **78** | B | **88** | B | **98** | A |
| **9** | A | **19** | B | **29** | A | **39** | B | **49** | A | **59** | B | **69** | B | **79** | A | **89** | B | **99** | B |
| **10**| A | **20** | A | **30** | B | **40** | A | **50** | A | **60** | A | **70** | B | **80** | B | **90** | A | **100**| B |"""))

    # Section 60: 3-Hour Practical Exam
    cells.append(('markdown', """---

# ⏱️ 60. 3-Hour Practical Examination: Global Logistics Data Engine

### The Unfamiliar Scenario:
You are hired by a global container shipping consortium. You receive raw logistics logs containing container shipments, transit checkpoints, and customs inspection tags across international maritime corridors.
**You are not told which Pandas methods to use.**

### 16 Examination Requirements:
1. Ingest raw logistics telemetry and define primary grain.
2. Clean column headers to standard snake_case.
3. Assert primary shipment ID uniqueness with `verify_integrity`.
4. Parse comma-delimited customs tags using string split and explode.
5. Filter out cancelled shipments.
6. Calculate transit duration and fuel efficiency metrics using `assign()`.
7. Build a hierarchical MultiIndex by Corridor $\\rightarrow$ Port $\\rightarrow$ Month.
8. Lexicographically sort the MultiIndex to guarantee $O(\\log N)$ slicing.
9. Extract a cross-section of Singapore hub performance with `xs()`.
10. Reshape monthly shipping volume into wide matrix format.
11. Handle structural port route absences with zero imputation.
12. Unpivot the wide matrix back to tidy format and assert checksum invariance.
13. Unstack port dimensions to create an executive regional balance sheet.
14. Flatten multi-level column headers safely into clean identifiers.
15. Downcast integer IDs and convert port categories to save $>50\\%$ memory.
16. Construct an ML-ready container risk feature store (1 row per container)."""))

    cells.append(('code', """# 3-Hour Practical Exam Reference Solution Execution
print("--- EXECUTING 3-HOUR PRACTICAL EXAMINATION REFERENCE PIPELINE ---")

# Synthesize Unfamiliar Logistics Telemetry
rng_exam = np.random.default_rng(777)
n_ship = 1200

raw_logistics = pd.DataFrame({
    ' Shipment ID ': [f'CONT_{i:05d}' for i in range(1, n_ship + 1)],
    'Corridor ': rng_exam.choice(['Trans-Pacific', 'Asia-Europe', 'Trans-Atlantic'], size=n_ship),
    'Port': rng_exam.choice(['Singapore', 'Rotterdam', 'Los Angeles', 'Shanghai'], size=n_ship),
    'Month': rng_exam.choice(['Jan', 'Feb', 'Mar', 'Apr'], size=n_ship),
    'TEU_Capacity': rng_exam.integers(100, 1500, size=n_ship),
    'Fuel_MT': rng_exam.uniform(50.0, 350.0, size=n_ship).round(1),
    'Customs_Tags': [rng_exam.choice(['Hazardous, Priority', 'Clear, Standard', 'Inspection, Delayed', 'Clear, Express']) for _ in range(n_ship)],
    'Status': rng_exam.choice(['Completed', 'Completed', 'Completed', 'Cancelled'], size=n_ship, p=[0.90, 0.05, 0.03, 0.02])
})

# Reference Solution: Requirements 1-16
exam_pipeline = (
    raw_logistics
    # 2. Clean snake_case headers
    .rename(columns=lambda c: c.strip().lower().replace(' ', '_'))
    # 5. Filter cancelled shipments
    .query("status != 'Cancelled'")
    # 6. Fuel efficiency feature
    .assign(
        fuel_per_teu=lambda x: (x['fuel_mt'] / x['teu_capacity']).round(4),
        container_id=lambda x: x['shipment_id'].str.strip()
    )
)

# 3. Assert Primary Key Uniqueness
assert exam_pipeline['container_id'].is_unique, "Container ID collision!"

# 4. Explode Customs Tags
exploded_customs = (
    exam_pipeline[['container_id', 'customs_tags', 'fuel_per_teu']]
    .assign(tag=lambda x: x['customs_tags'].str.split(','))
    .explode('tag')
    .assign(tag=lambda x: x['tag'].str.strip())
)

# 7-8. Hierarchical MultiIndex & Lexsort
multi_logistics = (
    exam_pipeline
    .groupby(['corridor', 'port', 'month'])
    .agg(total_teu=('teu_capacity', 'sum'), avg_efficiency=('fuel_per_teu', 'mean'))
    .sort_index()
)

# 9. Cross-Section Singapore
singapore_xs = multi_logistics.xs('Singapore', level='port')

# 10-11. Reshape Wide with Zero Imputation
wide_shipping = (
    exam_pipeline
    .pivot_table(index='port', columns='month', values='teu_capacity', aggfunc='sum', fill_value=0)
)

# 12. Unpivot & Invariant Checksum
tidy_shipping = wide_shipping.reset_index().melt(id_vars='port', var_name='month', value_name='teu_capacity')
assert np.isclose(wide_shipping.sum().sum(), tidy_shipping['teu_capacity'].sum()), "Reshaping volume lost!"

# 13-14. Unstack & Flatten MultiIndex Columns
unstacked_corridor = multi_logistics.unstack(level='corridor')
unstacked_corridor.columns = [f"{c[0]}_{c[1]}" for c in unstacked_corridor.columns]
flattened_corridor = unstacked_corridor.reset_index()

# 15. Memory Optimization
mem_pre = exam_pipeline.memory_usage(deep=True).sum() / 1024
opt_pipeline = exam_pipeline.astype({'corridor': 'category', 'port': 'category', 'status': 'category'})
mem_post = opt_pipeline.memory_usage(deep=True).sum() / 1024
print(f"Exam Memory Optimization: {mem_pre:.1f} KB -> {mem_post:.1f} KB ({(mem_pre-mem_post)/mem_pre*100:.1f}% saved)")

# 16. Container Risk Feature Store
container_feature_store = (
    opt_pipeline[['container_id', 'corridor', 'port', 'teu_capacity', 'fuel_mt', 'fuel_per_teu']]
    .set_index('container_id')
    .reset_index()
)

print("\\n✅ 3-HOUR PRACTICAL EXAMINATION REFERENCE PIPELINE EXECUTED SUCCESSFULLY!")
display(container_feature_store.head(5))
"""))

    # Section 61: Expert Decision Guide
    cells.append(('markdown', """---

## 🧭 61. Expert Decision Guide: Tabular Transformation Matrix

Bookmark this reference matrix for all architectural reshaping decisions:

| Problem / Operational Need | Recommended Tool | Critical Parameter / Pattern |
| :--- | :--- | :--- |
| **Label-based row / column selection** | `.loc` | Endpoint inclusive; boolean masks supported |
| **Position-based offset selection** | `.iloc` | Endpoint exclusive; fragile in ETL |
| **Create hierarchical index** | `set_index([c1, c2])` | Pass `verify_integrity=True` to trap dups |
| **Restore index back to columns** | `reset_index()` | Use `drop=True` after sorting / filtering |
| **Convert wide table to long tidy records** | `pd.melt()` | Specify `id_vars` and explicit `value_vars` |
| **Long to wide with strictly unique keys** | `df.pivot()` | Fastest; raises ValueError on duplicate keys |
| **Long to wide with duplicate keys or stats** | `pd.pivot_table()` | Pass `aggfunc='sum'`, `fill_value=0.0` |
| **Rotate column headers down into row index** | `df.stack()` | Collapses columns; makes DataFrame taller |
| **Rotate index level up into column headers** | `df.unstack()` | Spreads index; makes DataFrame wider |
| **Unnest array or list-like cell values** | `df.explode()` | Warning: alters grain, watch double counting |
| **Flatten nested JSON API response** | `pd.json_normalize()` | Combines with `explode()` for nested objects |
| **Add calculated columns in method chains** | `df.assign()` | Use `lambda x:` to read intermediate state |
| **Insert custom Python domain functions** | `df.pipe()` | Function must accept `df` and return `df` |
| **High-performance vectorized math** | `df.eval()` | NumExpr CPU cache; avoid copies on >1M rows |
| **Clean multi-level aggregated headers** | Column comprehension | `['_'.join(c).strip() for c in df.columns]` |
| **Safe Series arithmetic with mismatched keys**| `.add() / .sub()` | Always pass `fill_value=0.0` |"""))

    # Section 62: Professional Workflow
    cells.append(('markdown', """---

## 🗺️ 62. Professional Enterprise Data Shaping Workflow

```text
========================================================================================
                          ENTERPRISE DATA SHAPING WORKFLOW
========================================================================================
 1. UNDERSTAND DATA   ──► Inspect schema, types, missing values, and physical row counts
           │
           ▼
 2. DEFINE GRAIN      ──► Explicitly state: "What does 1 row represent in reality?"
           │
           ▼
 3. INSPECT INDEX     ──► Check uniqueness, verify monotonic sorting, check alignment
           │
           ▼
 4. VALIDATE KEYS     ──► verify_integrity=True on primary keys before setting index
           │
           ▼
 5. CHOOSE FORM       ──► Wide (Reporting/Executive) vs Long (Tidy/ML/Visualization)
           │
           ▼
 6. RESHAPE           ──► Execute melt(), pivot(), pivot_table(), stack(), or unstack()
           │
           ▼
 7. UNNEST LISTS      ──► Explode arrays; immediately re-verify grain to prevent double counting
           │
           ▼
 8. PIPE & TRANSFORM  ──► Method-chained feature engineering with assign() and pipe()
           │
           ▼
 9. INVARIANT TESTS   ──► Assert checksums: np.isclose(sum_before, sum_after)
           │
           ▼
10. OPTIMIZE MEMORY   ──► Cast low-cardinality strings to category; downcast integers
           │
           ▼
11. EXPORT ARTIFACTS  ──► Flatten column tuples; write clean Parquet / CSV datasets
========================================================================================
```"""))

    # Section 63: Master Mental Models
    cells.append(('markdown', """---

## 💎 63. The 12 Master Mental Models of Advanced Pandas

1. **The Index is an Identity Axis**: The index is an immutable hashable coordinate system for row identification and alignment, not just a row number.
2. **MultiIndex Represents N-Dimensional Cubes**: Hierarchical indexing packs multi-dimensional hypercubes into standard 2D memory arrays.
3. **Wide and Long are Invertible Views**: Wide and long formats are merely different geometric representations of the exact same underlying facts.
4. **Melt Moves Columns to Rows**: `melt()` collapses horizontal variable headers into vertical rows, multiplying row counts.
5. **Pivot Moves Rows to Columns**: `pivot()` lifts distinct row values into column headers, compressing row counts.
6. **Stack Moves Axis 1 to Axis 0**: `stack()` rotates column levels down into the row index hierarchy.
7. **Unstack Moves Axis 0 to Axis 1**: `unstack()` rotates row index levels up into column headers.
8. **Explode Unpacks 1:N Relationships**: `explode()` expands array cells into multiple rows, altering the grain from parent to child.
9. **Reshaping Alters Data Grain**: Every pivot, melt, and explode shifts what one row represents; unvalidated sums after grain shifts cause double counting.
10. **Alignment Precedes Arithmetic**: In Pandas, every mathematical operator aligns by index label first. Missing labels silently produce `NaN`.
11. **Method Chaining Enforces Linear Logic**: Parenthesized method chains read like functional recipes, eliminating error-prone intermediate variables.
12. **Correctness Precedes Optimization**: A lightning-fast pipeline that double-counts revenue or computes silent `NaN`s is worse than useless."""))

    # Section 64: Master Cheat Sheet
    cells.append(('markdown', """---

## 📑 64. Day 41 Master Reference Cheat Sheet

```python
# 1. Selection & Indexing
df.loc['row_label', ['col_a', 'col_b']]           # Label-based slice (inclusive endpoints)
df.iloc[0:10, 0:3]                                # Positional offset slice (exclusive endpoint)
df.set_index('cust_id', verify_integrity=True)    # Trap duplicate primary keys
df.reset_index(drop=True)                         # Clean RangeIndex replacement
df.sort_index(level='region')                     # Lexsort index for fast slicing

# 2. MultiIndex Operations
pd.MultiIndex.from_product([[2024, 2025], ['Q1', 'Q2']], names=['year', 'qtr'])
df.loc[pd.IndexSlice[:, 'Tech'], :]               # Wildcard slice across inner level
df.xs('Tech', level='category', drop_level=True)  # Cross-sectional slice
df.swaplevel(0, 1).sort_index()                   # Reorder index hierarchy

# 3. Reshaping Engine
pd.melt(df, id_vars=['id'], value_vars=['Q1', 'Q2'], var_name='qtr', value_name='rev')
df.pivot(index='cust', columns='month', values='sales')       # Unique keys required!
pd.pivot_table(df, index='store', columns='dept', values='sales', aggfunc='sum', fill_value=0)

# 4. Stack & Unstack Duality
df.stack(level=-1, dropna=True)                   # Columns -> Index
df.unstack(level='dept', fill_value=0)            # Index -> Columns

# 5. Explode & Unnesting
df.assign(tags=df['tags'].str.split(',')).explode('tags')      # Delimited string explode
df.explode(['items', 'qtys'])                                  # Multi-column parallel explode
pd.json_normalize(df['payload'].tolist())                      # Flatten nested JSON dicts

# 6. Method Chaining & Pipelines
(
    df
    .rename(columns=str.lower)
    .query("status == 'ACTIVE' and rev >= @min_rev")
    .assign(margin=lambda x: x['rev'] - x['cogs'])
    .pipe(custom_pipeline_func)
    .reset_index(drop=True)
)

# 7. Safe Column Flattening
df.columns = ['_'.join(c).strip() for c in df.columns]

# 8. Memory Optimization
df.astype({'region': 'category', 'units': 'int16', 'rev': 'float32'})
```"""))

    # Section 65: Mastery Checklist
    cells.append(('markdown', """---

## ✅ 65. Day 41 Mastery Checklist

Before concluding Day 41, verify that you have attained total fluency across each core capability:

```text
[X] I understand that the Index provides identity, alignment, and O(1) hash lookups.
[X] I can explain why .loc endpoint is inclusive while .iloc is exclusive.
[X] I set indexes safely using verify_integrity=True to prevent duplicate primary keys.
[X] I understand how index alignment silently introduces NaNs in direct Series arithmetic.
[X] I can create MultiIndexes explicitly via from_product, from_tuples, and from_arrays.
[X] I can slice complex MultiIndexes using pd.IndexSlice and extract cross-sections via .xs().
[X] I can safely flatten multi-level aggregated column tuples into production snake_case.
[X] I distinguish Wide format from Long (tidy) format and know when to use each.
[X] I can unpivot wide tables using pd.melt() with explicit id_vars and value_vars.
[X] I know the strict uniqueness contract of df.pivot() and can diagnose duplicate collisions.
[X] I command pd.pivot_table() with custom aggfuncs, fill_value, and margins.
[X] I understand the dual relationship between df.stack() and df.unstack().
[X] I distinguish between truly missing data, structural absences, zero, and NaN.
[X] I unnest list-like and comma-delimited columns using df.explode().
[X] I can unpack semi-structured JSON payloads combining json_normalize() and explode().
[X] I build clean, parenthesized method chains using df.assign() with dynamic lambdas.
[X] I integrate custom modular transformation functions into pipelines via df.pipe().
[X] I filter cleanly using df.query() and inject local Python variables with @ syntax.
[X] I evaluate compound arithmetic expressions using high-performance df.eval().
[X] I understand how reshaping shifts the data grain and prevent double-counting errors.
[X] I write automated pipeline validation assertions to guarantee data integrity.
[X] I can optimize DataFrame memory footprints by up to 80% through categorical dtypes.
[X] I can engineer ML-ready feature matrices conforming to the 1-row-per-entity standard.
```"""))

    # Section 66: Day 42 Preview
    cells.append(('markdown', """---

## 🔮 66. Looking Ahead: Day 42 Preview

Congratulations on conquering **Day 41: Advanced Pandas Reshaping, MultiIndex & Pipelines**!
You now possess the data manipulation superpowers used by elite quantitative analysts, data architects, and machine learning engineers.

### Tomorrow, in Day 42:
* **Advanced Datetime & Timeseries Analysis**: Mastering `DatetimeIndex`, business day calendars, and timezone conversions.
* **Rolling & Expanding Windows**: Moving averages, exponential smoothing, and rolling volatility metrics.
* **Resampling & Frequency Conversion**: Downsampling high-frequency ticks and upsampling financial time series.
* **Lag & Lead Feature Engineering**: Shifting sequences to build predictive autoregressive features for ML forecasting models.
* **End-to-End Financial Timeseries Case Study**: Modeling real-world algorithmic trading signals and business metrics over time.

*Keep your pipelines clean, your data grains verified, and your code functional. See you in Day 42!*"""))

    return cells
