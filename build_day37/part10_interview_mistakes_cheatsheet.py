"""
part10_interview_mistakes_cheatsheet.py - Sections 61, 62, 63 for Week 6 Day 37
100 Interview Questions & Answers, 40 Common Pandas Pitfalls, and Comprehensive Reference Cheat Sheet
"""

def get_cells():
    cells = []

    # Section 61: 100 Pandas Interview Questions
    cells.append(('markdown', """# 61. 100 Pandas Interview Questions & Comprehensive Answers

This section serves as your definitive interview preparation manual for Data Scientist, Data Analyst, and ML Engineering technical rounds. The 100 questions span 9 distinct competencies:

1. **Pandas Fundamentals (Q1–Q20)**
2. **Series Mechanics (Q21–Q30)**
3. **DataFrame Architecture (Q31–Q45)**
4. **Indexing & Selection (Q46–Q60)**
5. **Filtering & Logical Operations (Q61–Q75)**
6. **Data Types & Memory Optimization (Q76–Q85)**
7. **Missing Data & Duplicates (Q86–Q90)**
8. **File I/O & Serialization (Q91–Q95)**
9. **Practical Production Scenarios (Q96–Q100)**

---

### Category 1: Pandas Fundamentals (Questions 1–20)

**Q1: What is Pandas and why is it essential in Data Science?**  
*Answer:* Pandas is an open-source Python library built on top of NumPy designed specifically for practical, labeled, heterogeneous tabular data manipulation and exploratory data analysis. It provides high-level data structures (`Series`, `DataFrame`, `Index`), automatic data alignment, built-in handling of missing values, expressive indexing (`.loc`, `.iloc`), SQL-like merging/joining, and high-performance file I/O engines.

**Q2: What is the underlying architecture of Pandas?**  
*Answer:* A Pandas DataFrame consists of an index (row labels), columns (column labels), and block managers that store contiguous 1D or 2D NumPy arrays (or PyArrow chunks in modern Pandas) partitioned by data type.

**Q3: How does Pandas differ from NumPy?**  
*Answer:* NumPy operates on homogeneous $N$-dimensional arrays indexed strictly by integer coordinates without explicit axis labels. Pandas operates on 1D (`Series`) and 2D (`DataFrame`) structures that support heterogeneous column types, explicit semantic row/column labels, and automatic label-based data alignment.

**Q4: What is the relationship between NumPy ndarrays and Pandas Series?**  
*Answer:* A Pandas Series wraps a 1D NumPy `ndarray` (or ExtensionArray), adding an explicit labeled `Index`, an optional `name` attribute, and null-handling functionality. Calling `s.to_numpy()` or `s.values` extracts the underlying NumPy array.

**Q5: Can Pandas replace SQL databases?**  
*Answer:* No. SQL databases are persistent, transactional, ACID-compliant data storage engines with disk-based indexing and multi-user concurrency. Pandas is an in-memory data transformation and analytical tool intended for single-machine data analysis.

**Q6: What is Copy-on-Write (CoW) in modern Pandas?**  
*Answer:* Copy-on-Write (standardized in Pandas 2.0+ and default in Pandas 3.0) guarantees that any DataFrame or Series derived from another object will delay copying memory until an actual write/mutation occurs. It eliminates unintentional view mutation bugs and dramatically clarifies memory semantics.

**Q7: What does the conventional import statement look like and why?**  
*Answer:* `import pandas as pd`. The alias `pd` is a universally adopted PEP 8 community standard across documentation, textbooks, and production repositories.

**Q8: How do you verify the installed Pandas version programmatically?**  
*Answer:* `pd.__version__` or `pd.show_versions()` (which also displays dependency compiler versions).

**Q9: What are ExtensionArrays in Pandas?**  
*Answer:* ExtensionArrays are internal interfaces allowing custom array backends beyond standard NumPy types, enabling first-class support for nullable integers (`Int64`), booleans (`boolean`), strings (`string`), and PyArrow vectors.

**Q10: What is the performance penalty of iterating over a DataFrame with `for` loops?**  
*Answer:* Native Python `for` loops (e.g., using `df.iterrows()` or range indices) incur massive overhead because each iteration creates a new Series object and incurs Python bytecode execution. Vectorized Pandas operations execute compiled C/Fortran/SIMD instructions 100x to 1,000x faster.

**Q11: What is the difference between `df.shape` and `len(df)`?**  
*Answer:* `df.shape` returns a tuple `(rows, columns)`. `len(df)` returns an integer representing only the number of rows.

**Q12: What does `df.ndim` return for a DataFrame vs a Series?**  
*Answer:* `df.ndim` returns `2` for a DataFrame (2-dimensional) and `1` for a Series (1-dimensional).

**Q13: How is `df.size` calculated?**  
*Answer:* `df.size` equals `rows * columns` (the total number of cells in the table).

**Q14: What is the difference between `df.empty` and checking for missing values?**  
*Answer:* `df.empty` returns `True` only if the DataFrame has 0 rows or 0 columns. A DataFrame containing 1,000 rows of pure `NaN` is NOT empty (`df.empty` is `False`).

**Q15: What is the difference between `df.values` and `df.to_numpy()`?**  
*Answer:* `df.values` is a legacy attribute that returns the internal NumPy buffer without guarantees on dtypes. `df.to_numpy()` is the modern official method that accepts parameters like `dtype` and `copy` for explicit memory control.

**Q16: How does Pandas handle non-numerical data types by default?**  
*Answer:* Non-numerical data (like text strings or arbitrary Python objects) are stored with the `object` dtype, which stores pointers to Python heap objects.

**Q17: What is the memory impact of the `object` dtype?**  
*Answer:* `object` columns consume significantly more memory than native numeric types because each cell incurs 8 bytes for a pointer plus 40–80 bytes for the Python object itself, completely defeating CPU cache locality.

**Q18: What is the difference between a shallow copy and a deep copy in Pandas?**  
*Answer:* A shallow copy (`df.copy(deep=False)`) creates a new DataFrame wrapper that shares the identical underlying data buffers. A deep copy (`df.copy(deep=True)`) duplicates both the indices and the underlying data memory buffers.

**Q19: What does `pd.set_option('display.max_columns', None)` accomplish?**  
*Answer:* It instructs Pandas not to truncate wide DataFrames with ellipses (`...`), rendering all columns in console or Jupyter display.

**Q20: Why is `inplace=True` discouraged in modern Pandas?**  
*Answer:* `inplace=True` rarely provides memory savings (it often makes an internal copy regardless), prevents method chaining, and can lead to confusing silent mutations. It is formally marked for deprecation in future Pandas versions.

---

### Category 2: Series Mechanics (Questions 21–30)

**Q21: What are the 4 fundamental attributes of a Pandas Series?**  
*Answer:* `s.values` (underlying array), `s.index` (index labels), `s.dtype` (data type), and `s.name` (optional name string).

**Q22: What happens when you create a Series from a dictionary?**  
*Answer:* Dictionary keys automatically become the Series `index`, and dictionary values become the Series data elements.

**Q23: How does Pandas Series addition differ from Python list addition?**  
*Answer:* Python list addition (`[1, 2] + [3, 4]`) concatenates elements into `[1, 2, 3, 4]`. Series addition (`s1 + s2`) performs element-wise mathematical addition based on index label alignment.

**Q24: What happens when you add two Series with non-identical indexes?**  
*Answer:* Pandas aligns on the union of both index labels. Any label present in only one Series receives `NaN` because arithmetic with undefined values yields undefined.

**Q25: How can you perform Series addition without introducing `NaN` for mismatched labels?**  
*Answer:* Use the method `s1.add(s2, fill_value=0.0)`.

**Q26: How do you extract the maximum value's index label from a Series?**  
*Answer:* Use `s.idxmax()` (formerly `argmax()`).

**Q27: What is the difference between `s.count()` and `len(s)`?**  
*Answer:* `s.count()` returns the number of non-null (valid) values. `len(s)` returns the total number of elements including `NaN`.

**Q28: How does `.map()` work on a Series?**  
*Answer:* `.map(arg)` maps each value in the Series according to an input dictionary, a mapping function, or another Series. Unmapped values become `NaN`.

**Q29: How do you check if a scalar exists in a Series index vs in a Series values?**  
*Answer:* Check index: `'label' in s` or `'label' in s.index`. Check values: `val in s.values`.

**Q30: Can a Series have duplicate index labels?**  
*Answer:* Yes. Unlike Python dictionary keys, Pandas indices can contain duplicate labels. However, querying a duplicate label returns another Series instead of a scalar.

---

### Category 3: DataFrame Architecture (Questions 31–45)

**Q31: What are the two axes of a DataFrame?**  
*Answer:* `axis=0` is the row axis (running vertically down rows). `axis=1` is the column axis (running horizontally across columns).

**Q32: What does `df.mean(axis=0)` vs `df.mean(axis=1)` compute?**  
*Answer:* `axis=0` (default) collapses rows and computes the mean of each column. `axis=1` collapses columns and computes the mean across features for each individual row.

**Q33: How does `df.info()` differ from `df.describe()`?**  
*Answer:* `df.info()` is a structural schema diagnostic reporting row counts, column names, non-null counts, dtypes, and memory consumption. `df.describe()` is a statistical summary reporting counts, means, std, quartiles, mins, and maxes.

**Q34: How do you get descriptive statistics for text/categorical columns using `df.describe()`?**  
*Answer:* `df.describe(include=['object', 'category'])` (reports count, unique, top mode, and frequency of mode).

**Q35: What happens when creating a DataFrame from a list of dictionaries with inconsistent keys?**  
*Answer:* Pandas takes the union of all keys across all dictionaries to form the columns, inserting `NaN` for any dictionary missing a particular key.

**Q36: How do you create an empty DataFrame with predefined column names and dtypes?**  
*Answer:* `pd.DataFrame(columns=['id', 'name', 'score']).astype({'id': 'int64', 'name': 'object', 'score': 'float64'})`.

**Q37: What is a `RangeIndex`?**  
*Answer:* An immutable, memory-efficient index representing a monotonic sequence of integers (like `range(0, 1000)`), requiring $O(1)$ memory regardless of row count.

**Q38: How do you access the list of column names as a pure Python list?**  
*Answer:* `df.columns.tolist()` or `list(df.columns)`.

**Q39: How do you check if a specific column exists in a DataFrame?**  
*Answer:* `'col_name' in df.columns` or `'col_name' in df`.

**Q40: How do you add a new column at a specific index position instead of at the end?**  
*Answer:* `df.insert(loc=1, column='new_col', value=[...])`.

**Q41: What is the difference between `df.drop(columns=['A'])` and `del df['A']`?**  
*Answer:* `df.drop()` returns a new DataFrame (by default) leaving `df` unchanged. `del df['A']` immediately and permanently mutates `df` in-place.

**Q42: What does `df.select_dtypes(include='number')` do?**  
*Answer:* It filters the DataFrame to return only numerical columns (both integers and floating-point types).

**Q43: What is the difference between `df.head()` and `df.sample()`?**  
*Answer:* `df.head(n)` returns the first $n$ rows deterministically. `df.sample(n)` draws $n$ randomly selected rows from across the entire distribution.

**Q44: How can you rename columns to lowercase with underscores in a single line?**  
*Answer:* `df.columns = df.columns.str.lower().str.replace(' ', '_')`.

**Q45: What does `df.T` do?**  
*Answer:* It transposes the DataFrame, swapping row index and column labels. (Warning: transposing mixed-dtype tables can force all types into `object`).

---

### Category 4: Indexing & Selection (Questions 46–60)

**Q46: Explain the difference between `df['A']` and `df[['A']]`.**  
*Answer:* `df['A']` selects column 'A' as a 1D Pandas Series. `df[['A']]` selects column 'A' wrapped as a 2D Pandas DataFrame.

**Q47: What is the fundamental difference between `.loc` and `.iloc`?**  
*Answer:* `.loc` is strictly label-based (queries row index labels and column name strings). `.iloc` is strictly integer position-based (queries 0-based array coordinates).

**Q48: What is the difference in slice endpoint inclusion between `.loc` and `.iloc`?**  
*Answer:* In `.loc[a:b]`, BOTH `a` and `b` are INCLUDED. In `.iloc[a:b]`, `a` is INCLUDED but `b` is EXCLUDED (standard Python half-open slice).

**Q49: If a DataFrame has an integer index `[10, 20, 30]`, what does `df.loc[10]` return vs `df.iloc[0]`?**  
*Answer:* Both return the first row. `df.loc[10]` queries the label `10`. `df.iloc[0]` queries the 0-th physical position.

**Q50: What happens if you execute `df.iloc[0:5, 'income']`?**  
*Answer:* Raises a `TypeError` because `.iloc` only accepts integer indexers, not string labels.

**Q51: How do you select all rows for columns 2 through 5 using `.iloc`?**  
*Answer:* `df.iloc[:, 2:6]`.

**Q52: What are `.at` and `.iat`, and when should you use them?**  
*Answer:* Fast scalar accessors. `.at['row_label', 'col_label']` and `.iat[0, 1]` are optimized for retrieving or setting single cell values up to 5x faster than `.loc`/`.iloc`.

**Q53: What does `df.loc[:, 'A':'C']` do?**  
*Answer:* Selects all rows and all columns from column label 'A' to column label 'C' inclusive.

**Q54: Can you pass a boolean Series to `.loc`?**  
*Answer:* Yes. `df.loc[df['age'] > 30, ['name', 'salary']]` filters rows by boolean condition and selects columns by label simultaneously.

**Q55: Can you pass a boolean Series to `.iloc`?**  
*Answer:* Only if converted to a raw boolean array/list matching the row length: `df.iloc[(df['age'] > 30).values, [0, 2]]`.

**Q56: What does negative indexing mean in `.iloc[-1]`?**  
*Answer:* It selects the very last physical row of the DataFrame.

**Q57: Does `.loc[-1]` work by default?**  
*Answer:* No, unless the index explicitly contains a literal label `-1`.

**Q58: What is the hazard of `df[0:3]` without an explicit indexer?**  
*Answer:* Direct slicing `df[0:3]` slices rows positionally, but direct single-element indexing `df['col']` selects columns. This semantic overload confuses developers; always use explicit `.iloc` or `.loc`.

**Q59: How do you select rows where an index label matches a list of values?**  
*Answer:* `df.loc[df.index.isin(['ID1', 'ID2', 'ID3'])]`.

**Q60: How do you lookup a value when both row and column indices are MultiIndexes?**  
*Answer:* Pass tuples: `df.loc[('OuterRow', 'InnerRow'), ('OuterCol', 'InnerCol')]`.

---

### Category 5: Filtering & Logical Operations (Questions 61–75)

**Q61: Why does `df[df['age'] > 30 and df['income'] > 50000]` fail?**  
*Answer:* `and` evaluates the boolean truthiness of the entire Series, raising an ambiguous truth value ValueError. Pandas requires the element-wise bitwise operator `&`.

**Q62: Why must conditions in compound filters be wrapped in parentheses?**  
*Answer:* Bitwise operators (`&`, `|`) have higher operator precedence than comparison operators (`>`, `<`, `==`). Parentheses enforce correct evaluation order.

**Q63: What does the tilde `~` operator do in filtering?**  
*Answer:* It negates (inverts) boolean arrays, changing `True` to `False` and `False` to `True`.

**Q64: How does `.isin()` improve filtering compared to chained OR statements?**  
*Answer:* `df['city'].isin(['A', 'B', 'C'])` is significantly cleaner, faster (utilizes hash lookups), and scales to lists of hundreds of candidate categories.

**Q65: What does `.between(left, right)` do?**  
*Answer:* Evaluates `(df['col'] >= left) & (df['col'] <= right)` vectorially with customizable boundary inclusivity.

**Q66: How do you filter strings containing a substring case-insensitively?**  
*Answer:* `df[df['name'].str.contains('khan', case=False, na=False)]`.

**Q67: Why is `na=False` critical when filtering with string accessors?**  
*Answer:* Without `na=False`, missing values produce `NaN` in the boolean mask, which causes indexing errors when applied to the DataFrame.

**Q68: What is the `df.query()` method?**  
*Answer:* A method that evaluates boolean filter expressions written as strings, offering concise syntax and support for `@variable` scoping.

**Q69: How do you reference a local Python variable inside `df.query()`?**  
*Answer:* Prefix the variable name with `@`, e.g., `df.query('income > @target_income')`.

**Q70: How do you query column names that contain spaces inside `df.query()`?**  
*Answer:* Wrap the column name in backticks, e.g., ``df.query('`Customer Age` > 30')``.

**Q71: When is `df.query()` faster than standard boolean masking?**  
*Answer:* On large DataFrames (> 100k rows) with complex expressions, because `query()` utilizes `numexpr` to evaluate expressions without creating large temporary intermediate memory arrays.

**Q72: How do you filter rows where a column value is NOT null?**  
*Answer:* `df[df['col'].notna()]`.

**Q73: How do you filter rows based on the length of a string column?**  
*Answer:* `df[df['name'].str.len() > 15]`.

**Q74: How do you filter records where a date column is in Q1?**  
*Answer:* `df[df['date'].dt.quarter == 1]`.

**Q75: Can you filter a DataFrame using a callable function?**  
*Answer:* Yes. `df.loc[lambda d: d['age'] > d['age'].median()]`.

---

### Category 6: Data Types & Memory Optimization (Questions 76–85)

**Q76: What is the `category` dtype in Pandas?**  
*Answer:* An optimized data type for categorical variables with fixed levels. It encodes strings as small integers mapped to a dictionary of unique categories, reducing memory by up to 90%.

**Q77: What happens when an unknown string is added to a categorical column?**  
*Answer:* Raises a `TypeError` unless the new category is first registered using `s.cat.add_categories()`.

**Q78: What does `pd.to_numeric(s, errors='coerce')` do?**  
*Answer:* Converts a Series to numeric types, converting unparseable dirty strings into `np.nan` rather than raising an exception.

**Q79: What is the difference between `float64` and `float32`?**  
*Answer:* `float64` uses 8 bytes per cell with 15–17 decimal digits of precision. `float32` uses 4 bytes per cell with 6–9 decimal digits of precision, cutting memory consumption in half.

**Q80: What is the nullable integer type in Pandas?**  
*Answer:* Types like `'Int64'`, `'Int32'` (capitalized). Unlike standard NumPy integers, they support missing values represented as `<NA>`.

**Q81: How do you convert an entire DataFrame's memory footprint to the smallest possible representations?**  
*Answer:* Downcast numeric types via `pd.to_numeric(..., downcast='integer')` and cast low-cardinality string columns to `'category'`.

**Q82: What is the difference between `df.dtypes` and `df.ftypes`?**  
*Answer:* `df.dtypes` reports column data types. `df.ftypes` was a deprecated legacy attribute that indicated whether arrays were sparse or dense.

**Q83: Why can't a native NumPy `int64` column contain `np.nan`?**  
*Answer:* Because in standard IEEE binary representations, `NaN` is a special floating-point bit pattern that has no representation in standard two's-complement integer types.

**Q84: How do you check memory usage broken down by column?**  
*Answer:* `df.memory_usage(deep=True)`.

**Q85: What is the PyArrow backend in Pandas 2.0+?**  
*Answer:* A modern memory architecture using Apache Arrow columnar memory layouts, offering faster string operations, standardized null handling, and zero-copy data interchange with PySpark and DuckDB.

---

### Category 7: Missing Data & Duplicates (Questions 86–90)

**Q86: What are the three representations of missingness in Pandas?**  
*Answer:* `np.nan` (floating point), `None` (Python object), and `pd.NaT` (Not a Time for timestamps), plus `pd.NA` for modern nullable types.

**Q87: Why does `df['col'] == np.nan` fail to detect missing values?**  
*Answer:* Per IEEE floating-point standards, `NaN` is not equal to anything, including itself (`np.nan == np.nan` evaluates to `False`). Always use `isna()`.

**Q88: How do you calculate the total missing cells across an entire DataFrame?**  
*Answer:* `df.isna().sum().sum()`.

**Q89: How does `df.duplicated()` determine if a row is duplicate?**  
*Answer:* It evaluates rows top-to-bottom. If a row's values match an earlier row across all specified subset columns, it is marked `True`.

**Q90: What is the difference between `keep='first'`, `keep='last'`, and `keep=False` in `drop_duplicates()`?**  
*Answer:* `keep='first'` retains the first occurrence; `keep='last'` retains the final occurrence; `keep=False` drops ALL occurrences of duplicates.

---

### Category 8: File I/O & Serialization (Questions 91–95)

**Q91: Why should you almost always set `index=False` when calling `to_csv()`?**  
*Answer:* Otherwise, Pandas writes the row index labels as an unnamed column (`Unnamed: 0`), cluttering future loads and corrupting schemas.

**Q92: How do you load only 5 specific columns from a 100-column CSV file?**  
*Answer:* `pd.read_csv('file.csv', usecols=['c1', 'c2', 'c3', 'c4', 'c5'])`.

**Q93: How do you automatically parse dates during `read_csv()`?**  
*Answer:* `pd.read_csv('file.csv', parse_dates=['transaction_date'])`.

**Q94: What parameter allows chunked reading of massive multi-gigabyte CSVs?**  
*Answer:* `chunksize=N` returns an iterator yielding DataFrames of $N$ rows at a time.

**Q95: What is the advantage of Parquet over CSV for storing Pandas DataFrames?**  
*Answer:* Parquet is a binary columnar format with embedded schemas, snappy compression (typically 5x to 10x smaller than CSV), and dramatically faster read/write speeds.

---

### Category 9: Practical Production Scenarios (Questions 96–100)

**Q96: What is `SettingWithCopyWarning`, and how do you resolve it?**  
*Answer:* It warns that an assignment was made to an object that might be an ephemeral temporary slice copy. Resolve by avoiding chained brackets and using `.loc[mask, 'col'] = val`, or calling `.copy()` on slices before mutating.

**Q97: How do you calculate the percentage distribution of categories including missing values?**  
*Answer:* `df['category'].value_counts(normalize=True, dropna=False) * 100`.

**Q98: How do you conditionally replace outliers above the 99th percentile with the 99th percentile value (capping/winsorizing)?**  
*Answer:* `cap = df['col'].quantile(0.99); df['col'] = df['col'].clip(upper=cap)`.

**Q99: How do you safely merge two DataFrames without silently duplicating rows on non-unique keys?**  
*Answer:* Use `validate='one_to_one'` (or `'one_to_many'`) inside `pd.merge()`, which raises an exception if keys are non-unique.

**Q100: What is method chaining and why is it preferred in production analytical code?**  
*Answer:* A functional programming style where operations are linked sequentially via dots inside parentheses. It eliminates temporary throwaway variables, enhances readability, and reduces side-effect state bugs.
"""))

    # Section 62: 40 Common Pandas Mistakes
    cells.append(('markdown', """# 62. 40 Common Pandas Pitfalls, Anti-Patterns & Mistakes

Review these 40 fatal traps before writing production code:

1. **Confusing Series and DataFrame:** Treating `df['col']` (1D) as if it has columns or passing it to 2D estimators.
2. **Using Wrong Brackets:** Writing `df['a', 'b']` instead of `df[['a', 'b']]`.
3. **Confusing `.loc` and `.iloc`:** Passing row numbers to `.loc` when the index has non-numeric labels.
4. **Using `and` instead of `&`:** Writing `df[cond1 and cond2]` instead of `df[cond1 & cond2]`.
5. **Using `or` instead of `|`:** Writing `df[cond1 or cond2]` instead of `df[cond1 | cond2]`.
6. **Forgetting Parentheses in Boolean Filters:** `df[df['a'] > 1 & df['b'] < 2]` crashes due to operator precedence.
7. **Chained Indexing Assignment:** `df[df['a'] > 0]['b'] = 1` silently fails or raises `SettingWithCopyWarning`.
8. **Modifying a View Unintentionally:** Assigning to a slice without `.copy()` mutates the parent DataFrame.
9. **Ignoring Index Alignment:** Adding two Series with mismatched indices results in unexpected `NaN` values.
10. **Assuming the Index is Always $0, 1, \\dots, N-1$:** Filtering rows leaves index gaps that break positional assumptions.
11. **Overusing `inplace=True`:** Impedes method chaining and provides zero performance benefit.
12. **Blindly Dropping Duplicates:** Calling `df.drop_duplicates()` without checking if duplicates have business meaning.
13. **Blindly Imputing Missing Values:** Imputing mean into skewed distributions distorts variance.
14. **Incorrect Data Type Casting:** Forcing string columns with missing values into native `int64` crashes.
15. **Incorrect File Paths on Windows:** Using unescaped backslashes `C:\\users` instead of raw strings `r'C:\\users'` or `Path`.
16. **Forgetting `index=False` in `to_csv()`:** Produces redundant `Unnamed: 0` columns upon reload.
17. **Treating Object Columns as Numbers:** Calling mathematical aggregations on numbers stored as text strings.
18. **Ignoring Categorical Cardinality:** Converting high-cardinality text (like unique IDs) to `category` bloats memory.
19. **Unnecessary DataFrame Copies:** Calling `.copy()` repeatedly inside loops causes memory leaks.
20. **Iterating with `for` Loops:** Using `iterrows()` instead of vectorized array operations.
21. **Comparing `NaN` with Equality:** Writing `df['col'] == np.nan` always returns `False`.
22. **Misunderstanding `.loc` Slice Inclusivity:** Assuming `.loc[0:5]` returns 5 rows instead of 6.
23. **Misunderstanding `.iloc` Slice Exclusivity:** Expecting `.iloc[0:5]` to include row 5.
24. **Passing Strings to `.iloc`:** Writing `df.iloc[:, 'col']` crashes with `TypeError`.
25. **Forgetting `na=False` in String Filtering:** Missing values in text columns crash boolean filters.
26. **Assuming `df.describe()` Includes All Columns:** By default, it ignores text and categorical columns.
27. **Relying Solely on `df.head()`:** Top 5 rows fail to reveal data types, bottom nulls, or extreme outliers.
28. **Modifying Columns During Iteration:** Mutating rows while looping over `itertuples()` has no effect.
29. **Reassigning Renamed Columns In-Place:** Forgetting to assign `df = df.rename(...)`.
30. **Resetting Index without `drop=True`:** Spawns unwanted `index` feature column.
31. **Using Default `sort_values` with Mixed Direction:** Passing single boolean to multiple sort columns.
32. **Failing to Parse Dates at Ingestion:** Leaving dates as `object` strings disables chronological features.
33. **Ignoring Index Uniqueness:** Non-unique index labels return multi-row tables during single lookups.
34. **Splitting Strings without `expand=True`:** Leaves lists of strings inside a single column.
35. **Using `axis=0` When You Mean `axis=1` in `drop`:** Raises `KeyError` looking for columns on row axis.
36. **Dividing by Zero without Handling Infs:** Yields `inf` that corrupts downstream Scikit-Learn pipelines.
37. **Assuming `nunique()` Counts Nulls:** `nunique()` excludes `NaN` by default unless `dropna=False`.
38. **Neglecting Memory Usage on Load:** Loading all 200 columns when analysis requires only 5.
39. **Writing Massive Monolithic Code Cells:** Lacking intermediate shape checks and assertions.
40. **Treating Data Cleaning as an Afterthought:** Rushing into models before verifying schemas and distributions.
"""))

    # Section 63: Comprehensive Cheat Sheet
    cells.append(('markdown', """# 63. Comprehensive Day 37 Reference Cheat Sheet

| Category | Operation | Syntax | Example | Critical Warning |
| :--- | :--- | :--- | :--- | :--- |
| **Import** | Import Library | `import pandas as pd` | `import pandas as pd` | Always use standard `pd` alias |
| **Series** | Create Series | `pd.Series(data, index=...)` | `pd.Series([1, 2], index=['a', 'b'])` | Index length must match data |
| **DataFrame** | Create DataFrame | `pd.DataFrame(data)` | `pd.DataFrame({'a': [1], 'b': [2]})` | Dictionary keys become columns |
| **Inspection** | Dimensions | `df.shape` | `rows, cols = df.shape` | Returns tuple `(rows, cols)` |
| **Inspection** | Schema & Nulls | `df.info()` | `df.info()` | Prints to stdout directly |
| **Inspection** | Summary Stats | `df.describe()` | `df.describe(include='all')` | Defaults to numeric only |
| **Selection** | Column (Series) | `df['col']` | `df['income']` | Returns 1D Series |
| **Selection** | Column (DataFrame) | `df[['col']]` | `df[['income', 'age']]` | Requires double brackets |
| **Selection** | Label-Based Row | `df.loc[label]` | `df.loc[0:4, ['name', 'age']]` | **Endpoint IS INCLUDED** |
| **Selection** | Positional Row | `df.iloc[pos]` | `df.iloc[0:5, 0:2]` | **Endpoint IS EXCLUDED** |
| **Filtering** | Single Condition | `df[condition]` | `df[df['age'] > 30]` | Creates intermediate boolean mask |
| **Filtering** | Compound Logic | `df[(c1) & (c2)]` | `df[(df['a'] > 1) & (df['b'] < 5)]` | **Parentheses mandatory** |
| **Filtering** | Set Membership | `df[df['c'].isin(list)]`| `df[df['city'].isin(['A', 'B'])]` | Much faster than multiple ORs |
| **Filtering** | Range Check | `df[df['c'].between(a,b)]`| `df[df['age'].between(20, 30)]` | Default `inclusive='both'` |
| **Filtering** | String Search | `df[df['c'].str.contains()]`| `df[df['name'].str.contains('x', na=False)]` | Must pass `na=False` |
| **Filtering** | String Query | `df.query('expr')` | `df.query('age > 30 and city == @c')`| Prefix local variables with `@` |
| **Sorting** | Sort Values | `df.sort_values(by=...)` | `df.sort_values(['city', 'age'], ascending=[True, False])`| Scrambles index labels |
| **Sorting** | Sort Index | `df.sort_index()` | `df.sort_index()` | Restores row label order |
| **Index** | Reset Index | `df.reset_index(drop=True)`| `df.reset_index(drop=True)` | Pass `drop=True` to discard old |
| **Index** | Set Primary Index | `df.set_index('col')` | `df.set_index('customer_id')` | Column becomes row index |
| **Mutation** | Create Column | `df['new'] = expr` | `df['rev_annual'] = df['rev'] * 12` | Vectorized row-wise math |
| **Mutation** | Rename Columns | `df.rename(columns=dict)`| `df.rename(columns={'old': 'new'})` | Non-destructive; returns new df |
| **Mutation** | Drop Columns | `df.drop(columns=[...])` | `df.drop(columns=['col_a'])` | Avoid `inplace=True` |
| **Types** | Cast Type | `df['c'].astype(dtype)` | `df['tier'].astype('category')` | Category drastically saves RAM |
| **Types** | Robust Numeric | `pd.to_numeric(s, errors='coerce')`| `pd.to_numeric(df['price'], errors='coerce')`| Unparseable strings become NaN |
| **Missing** | Detect Nulls | `df.isna().sum()` | `df.isna().sum()` | Returns null count per column |
| **Duplicates** | Find Duplicates | `df.duplicated(subset=[...])`| `df.duplicated(subset=['id']).sum()` | Flags secondary occurrences |
| **File I/O** | Read CSV | `pd.read_csv(path)` | `pd.read_csv('f.csv', usecols=['a'])` | Specify `usecols` to save RAM |
| **File I/O** | Write CSV | `df.to_csv(path, index=False)`| `df.to_csv('out.csv', index=False)` | **Always use index=False** |
"""))

    return cells
