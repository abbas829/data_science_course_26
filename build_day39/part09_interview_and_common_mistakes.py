"""
part09_interview_and_common_mistakes.py - Week 6 Day 39
Sections 57-59: 120 Interview Questions & Answers across 10 categories,
50+ Common GroupBy & Aggregation Mistakes, and Comprehensive Master Cheat Sheet.
"""

def get_cells():
    cells = []

    # Section 57: 120 Interview Questions & Answers
    cells.append(('markdown', """---
# 💼 57. 120 Pandas GroupBy & Data Analysis Interview Questions & Answers

This section provides **120 production-tested interview questions** designed by technical hiring managers at FAANG, top hedge funds, and leading tech companies.

The questions are organized across 10 core categories:
1. **GroupBy Fundamentals** (Questions 1–20)
2. **Aggregation Deep Dive** (Questions 21–40)
3. **MultiIndex & Hierarchical Indexing** (Questions 41–50)
4. **The `agg()` Method & Named Aggregations** (Questions 51–65)
5. **The `transform()` Method & Row Alignment** (Questions 66–80)
6. **The `filter()` Method & Group-Level Filtering** (Questions 81–90)
7. **The `apply()` Method & Performance** (Questions 91–100)
8. **Pivot Tables & Multi-Dimensional Analysis** (Questions 101–110)
9. **Cross-Tabulations (`pd.crosstab`)** (Questions 111–115)
10. **Enterprise Business Scenarios & KPI Modeling** (Questions 116–120)
"""))

    interview_qa = [
        # --- Category 1: GroupBy Fundamentals (1-20) ---
        (1, "GroupBy Fundamentals", "What does the Split-Apply-Combine paradigm represent in Pandas?",
         "It represents an analytical pipeline: 1. Split partitions data into subsets based on unique keys; 2. Apply executes an independent function (aggregation, transformation, or filtration) per group; 3. Combine stitches results back into a unified Series or DataFrame."),
        (2, "GroupBy Fundamentals", "Why is df.groupby('col') computationally lazy?",
         "Because it does not execute computations immediately upon creation. It constructs a DataFrameGroupBy mapping of group keys to row indices, deferring data movement until an operation (sum, mean, transform) is called."),
        (3, "GroupBy Fundamentals", "What Python object is returned by df.groupby('col')?",
         "A pandas.core.groupby.generic.DataFrameGroupBy object (or SeriesGroupBy if called on a single Series)."),
        (4, "GroupBy Fundamentals", "How do you inspect the unique group keys without executing an aggregation?",
         "Use `grouped.groups.keys()` or `grouped.indices.keys()`. You can also check `grouped.ngroups`."),
        (5, "GroupBy Fundamentals", "How do you extract a single group partition as a concrete DataFrame?",
         "Call `grouped.get_group('group_name')`."),
        (6, "GroupBy Fundamentals", "What does grouped.groups return?",
         "A dictionary where keys are the unique group values and values are Int64Index arrays containing the row labels belonging to each group."),
        (7, "GroupBy Fundamentals", "What is the computational complexity of the GroupBy split phase?",
         "Typically O(N) using hash tables or counting sort (if categorical), where N is the number of rows in the DataFrame."),
        (8, "GroupBy Fundamentals", "What happens to rows with NaN values in the grouping column by default?",
         "In Pandas, rows with NaN in the grouping column are dropped by default (`dropna=True`). To include nulls as a distinct group, set `dropna=False`."),
        (9, "GroupBy Fundamentals", "How does as_index=False change the GroupBy return structure?",
         "It prevents the grouping column from becoming the row index, returning the group keys as standard data columns with a default integer RangeIndex."),
        (10, "GroupBy Fundamentals", "Can you group by a Python dictionary or mapping?",
         "Yes. If you pass a dictionary whose keys match the index labels, Pandas groups rows by the mapped dictionary values."),
        (11, "GroupBy Fundamentals", "Can you group by a Python function?",
         "Yes. If a function is passed to `.groupby()`, it is executed on every index label, and rows with identical function outputs are grouped together."),
        (12, "GroupBy Fundamentals", "How do you group by multiple columns simultaneously?",
         "Pass a list of column names: `df.groupby(['region', 'customer_segment'])`."),
        (13, "GroupBy Fundamentals", "What is the difference between df.groupby('region')['revenue'] and df.groupby('region')[['revenue']]?",
         "The single bracket returns a `SeriesGroupBy` object yielding a Series; the double bracket returns a `DataFrameGroupBy` object yielding a DataFrame."),
        (14, "GroupBy Fundamentals", "How does sort=False in groupby() affect execution speed?",
         "By default, `sort=True` sorts group keys alphabetically/numerically. Passing `sort=False` can provide a significant performance speedup on large datasets."),
        (15, "GroupBy Fundamentals", "What is the ngroups attribute?",
         "An integer representing the total number of distinct groups formed by the grouping operation."),
        (16, "GroupBy Fundamentals", "How do you iterate through all groups in a GroupBy object?",
         "Using a for loop: `for name, group_df in df.groupby('region'): ...` where `name` is the group scalar/tuple and `group_df` is the group DataFrame slice."),
        (17, "GroupBy Fundamentals", "Can you group along axis=1 (columns)?",
         "Historically yes, though column-wise grouping is deprecated in modern Pandas in favor of transposing `.T` or explicit columnar operations."),
        (18, "GroupBy Fundamentals", "What does observed=True do when grouping categorical columns?",
         "It forces GroupBy to only evaluate categorical combinations that actually exist in the data, skipping unused categories in the categorical dtype categories list."),
        (19, "GroupBy Fundamentals", "How do you group by a continuous variable binned into intervals?",
         "Combine `pd.cut()` or `pd.qcut()` with `.groupby()`, e.g., `df.groupby(pd.cut(df['age'], bins=5))['revenue'].mean()`."),
        (20, "GroupBy Fundamentals", "What is group_keys parameter in groupby()?",
         "A boolean controlling whether group keys are added to the index when calling `.apply()`."),

        # --- Category 2: Aggregation Deep Dive (21-40) ---
        (21, "Aggregation", "What is an aggregation operation in GroupBy?",
         "A mathematical reduction that accepts a group of values and returns a single scalar summary per group."),
        (22, "Aggregation", "What is the critical difference between .count() and .size()?",
         "`.size()` returns the total row count of the group including nulls; `.count()` returns only the count of non-null (valid) values in the specified column."),
        (23, "Aggregation", "Why does df.groupby('region')['rating'].count() differ from df.groupby('region').size()?",
         "Because `rating` contains missing (NaN) values. Rows with NaN are excluded by `.count()` but counted by `.size()`."),
        (24, "Aggregation", "What does nunique() compute?",
         "The cardinality (count of distinct non-null values) within each group partition."),
        (25, "Aggregation", "How does .mean() handle missing values inside a group?",
         "Pandas automatically excludes NaN values from both the numerator and denominator when calculating the arithmetic mean (`skipna=True` by default)."),
        (26, "Aggregation", "What is the statistical risk of the 'average of ratios'?",
         "Averaging individual ratios weights small and large transactions equally, leading to Simpson's paradox or severe statistical bias. Ratios must be calculated as ratio of totals: sum(numerator) / sum(denominator)."),
        (27, "Aggregation", "How do you calculate the median within groups?",
         "Call `.median()` on the grouped numeric column. It represents the 50th percentile and is robust to outliers."),
        (28, "Aggregation", "What does .std(ddof=1) calculate?",
         "Sample standard deviation with Bessel's correction ($N-1$ in denominator), which is the Pandas default."),
        (29, "Aggregation", "What does .var() calculate in GroupBy?",
         "The sample variance of the numerical measure within each group."),
        (30, "Aggregation", "What is the difference between .first() and .head(1)?",
         "`.first()` is an aggregation that returns the first non-null value per column per group; `.head(1)` returns the actual first row of each group partition."),
        (31, "Aggregation", "What does .last() return in GroupBy?",
         "The last non-null entry in each column for each group according to physical DataFrame order."),
        (32, "Aggregation", "What does .min() and .max() return for datetime columns?",
         "The earliest and latest timestamp in each group partition."),
        (33, "Aggregation", "Can you calculate percentiles/quantiles in GroupBy?",
         "Yes, using `.quantile(q)` or by passing quantile lambdas into `.agg()`."),
        (34, "Aggregation", "What is the difference between .sum() and np.sum when used in .agg()?",
         "Pandas built-in `'sum'` leverages internal Cython routines and handles NaNs by default (`min_count=0`); `np.sum` executes NumPy compiled loops which may propagate NaNs if not careful."),
        (35, "Aggregation", "What is the difference between sum(min_count=1) and default sum() in Pandas?",
         "With default `min_count=0`, summing an all-NaN group returns `0.0`. With `min_count=1`, summing an all-NaN group correctly returns `NaN`."),
        (36, "Aggregation", "How do you calculate skewness per group?",
         "Call `.skew()` on the numeric SeriesGroupBy object."),
        (37, "Aggregation", "How do you calculate kurtosis per group?",
         "Call `.apply(lambda s: s.kurtosis())` or use SciPy's kurtosis function inside `.agg()`."),
        (38, "Aggregation", "What does .sem() compute in GroupBy?",
         "The Standard Error of the Mean ($\sigma / \sqrt{N}$) for each group."),
        (39, "Aggregation", "How do you calculate the mode of a categorical column within groups?",
         "Call `.agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)`."),
        (40, "Aggregation", "Can you aggregate strings using GroupBy?",
         "Yes, by passing `lambda s: ', '.join(s.dropna())` or `''.join` to concatenate string entries."),

        # --- Category 3: MultiIndex & Hierarchical Indexing (41-50) ---
        (41, "MultiIndex", "What is a MultiIndex?",
         "A hierarchical index object in Pandas that allows a Series or DataFrame to have multiple index levels along rows or columns."),
        (42, "MultiIndex", "How is a MultiIndex created during GroupBy?",
         "By passing a list of two or more grouping keys, e.g., `df.groupby(['region', 'city'])`."),
        (43, "MultiIndex", "How do you access a specific row in a 2-level MultiIndex?",
         "Using tuple indexing in `.loc`, e.g., `df.loc[('North', 'Islamabad')]`."),
        (44, "MultiIndex", "What is the cross-section method (.xs)?",
         "A method for selecting data at a specific level of a MultiIndex, e.g., `df.xs('Islamabad', level='city')`."),
        (45, "MultiIndex", "How do you flatten a MultiIndex column structure into single-level column names?",
         "Using a list comprehension: `df.columns = ['_'.join(c).strip('_') for c in df.columns]`."),
        (46, "MultiIndex", "What does unstack() do to a grouped Series?",
         "It moves an inner index level to become column headers, converting a hierarchical Series into a 2D DataFrame."),
        (47, "MultiIndex", "What does stack() do to a DataFrame?",
         "It moves column headers into an inner row index level, converting a wide table into a taller, multi-indexed Series/DataFrame."),
        (48, "MultiIndex", "What does reset_index() do to a MultiIndex DataFrame?",
         "It converts all hierarchical index levels back into standard data columns and assigns a default integer RangeIndex."),
        (49, "MultiIndex", "What is pd.IndexSlice used for?",
         "It constructs slicing syntax for MultiIndex lookups, e.g., `df.loc[pd.IndexSlice[:, 'Electronics'], :]`."),
        (50, "MultiIndex", "How do you sort a MultiIndex DataFrame by its index levels?",
         "Call `.sort_index(level=['level1', 'level2'], ascending=[True, False])`."),

        # --- Category 4: The agg() Method & Named Aggregations (51-65) ---
        (51, "agg()", "What is the primary benefit of the .agg() method?",
         "It allows applying multiple aggregation functions simultaneously across one or more columns in a single, vector-optimized pass."),
        (52, "agg()", "What is the syntax for Named Aggregation introduced in Pandas 0.25+?",
         "`df.groupby('col').agg(new_col_name=('target_col', 'aggfunc'))`."),
        (53, "agg()", "Why is Named Aggregation preferred over dictionary aggregation in production?",
         "Because it directly outputs clean, single-level, snake_case column names, avoiding nested MultiIndex column tuples that require manual flattening."),
        (54, "agg()", "Can you use custom Python functions inside .agg()?",
         "Yes, you can pass custom function names or lambdas to `.agg()`."),
        (55, "agg()", "What is the performance drawback of custom Python functions in .agg()?",
         "They cannot execute compiled C/Cython vector paths, resulting in interpreted Python loops that are significantly slower on millions of rows."),
        (56, "agg()", "How do you pass arguments to a custom aggregation function?",
         "Wrap it in a lambda: `.agg(pct=lambda s: my_func(s, threshold=500))`."),
        (57, "agg()", "What happens if you pass a dictionary to .agg()?",
         "It maps specific columns to specific aggregation functions: `{'rev': 'sum', 'rating': 'mean'}`."),
        (58, "agg()", "Can a dictionary in .agg() map a single column to a list of functions?",
         "Yes: `{'revenue': ['sum', 'mean', 'std']}`."),
        (59, "agg()", "What does pd.NamedAgg do?",
         "It is an explicit named tuple class `pd.NamedAgg(column='revenue', aggfunc='sum')` functionally identical to tuple keyword arguments."),
        (60, "agg()", "How do you rename aggregation outputs when using list syntax in .agg()?",
         "Pass tuples inside the list: `df.groupby('region')['revenue'].agg([('total_rev', 'sum'), ('avg_rev', 'mean')])`."),
        (61, "agg()", "Can you mix string function names and Python callables in .agg()?",
         "Yes, e.g., `.agg(['mean', np.median, lambda s: s.max() - s.min()])`."),
        (62, "agg()", "How does .aggregate() differ from .agg()?",
         "They are exact aliases; `.agg` is simply the concise shorthand."),
        (63, "agg()", "What is the result shape of calling .agg() on an empty group?",
         "An empty DataFrame or Series with the appropriate index and column dtypes."),
        (64, "agg()", "How do you calculate distinct customer counts and order totals in one .agg() call?",
         "`df.groupby('region').agg(total_orders=('id', 'count'), unique_buyers=('customer_id', 'nunique'))`."),
        (65, "agg()", "Can you calculate percentiles using string names in .agg()?",
         "Not natively as `'p90'`; you must pass a lambda like `lambda s: s.quantile(0.90)` or a custom function."),

        # --- Category 5: The transform() Method & Row Alignment (66-80) ---
        (66, "transform()", "What is the core difference between .agg() and .transform()?",
         "`.agg()` collapses rows, returning 1 row per group. `.transform()` computes group statistics but broadcasts the output back to match the exact row count of the original DataFrame."),
        (67, "transform()", "What must the return shape of a transform function be?",
         "It must return either a scalar (which Pandas broadcasts across the group) or an array/Series of the identical length as the input group."),
        (68, "transform()", "How do you calculate an individual order's deviation from its regional average?",
         "`df['rev'] - df.groupby('region')['rev'].transform('mean')`."),
        (69, "transform()", "How do you compute each transaction's percentage share of regional revenue?",
         "`(df['rev'] / df.groupby('region')['rev'].transform('sum')) * 100`."),
        (70, "transform()", "How do you calculate a within-group Z-score using transform?",
         "`df.groupby('region')['rev'].transform(lambda s: (s - s.mean()) / s.std())`."),
        (71, "transform()", "Can transform be used to impute missing values by group mean?",
         "Yes: `df['rating_imputed'] = df.groupby('category')['rating'].transform(lambda s: s.fillna(s.mean()))`."),
        (72, "transform()", "Does transform modify the index of the original DataFrame?",
         "No. The returned Series shares the exact same index and length as the input DataFrame."),
        (73, "transform()", "Why is transform faster than looping through groups manually?",
         "Because Pandas uses optimized C kernels to broadcast group results across pre-computed index slices."),
        (74, "transform()", "Can you pass multiple functions to .transform() at once?",
         "No. Unlike `.agg()`, `.transform()` does not accept lists or dictionaries of functions; it operates on one transformation per call."),
        (75, "transform()", "What happens if a custom transform function returns a DataFrame with different row count?",
         "Pandas raises a `ValueError: transform function must return a 1D array of length equal to group`."),
        (76, "transform()", "How do you flag rows that represent the maximum value in their group?",
         "`df['is_group_max'] = df['revenue'] == df.groupby('region')['revenue'].transform('max')`."),
        (77, "transform()", "Can transform be used on multiple columns simultaneously?",
         "Yes, calling `df.groupby('region')[['col1', 'col2']].transform('mean')` returns a DataFrame with both transformed columns."),
        (78, "transform()", "How do you calculate within-group Min-Max scaling with transform?",
         "`df.groupby('region')['val'].transform(lambda s: (s - s.min()) / (s.max() - s.min()))`."),
        (79, "transform()", "What is the difference between df['col'] = df.groupby('g')['col'].transform('mean') and df['col'] = df.groupby('g')['col'].mean()?",
         "The second raises an index alignment issue where values become NaN on all non-matching index labels; transform aligns correctly by broadcasting."),
        (80, "transform()", "Can transform perform cumulative calculations?",
         "Yes, built-in string transformations like `'cumsum'`, `'cumcount'`, and `'cummax'` operate seamlessly."),

        # --- Category 6: The filter() Method & Group-Level Filtering (81-90) ---
        (81, "filter()", "What is the purpose of the .filter() method on a GroupBy object?",
         "To retain or discard entire groups based on a boolean condition evaluated across the entire group."),
        (82, "filter()", "What type of value must the function passed to .filter() return?",
         "A single boolean scalar: `True` (keep all rows in this group) or `False` (drop all rows in this group)."),
        (83, "filter()", "How does groupby().filter() differ from df[df['col'] > val]?",
         "`df[condition]` filters individual rows. `groupby().filter()` evaluates an aggregate metric across the group and keeps/drops the entire group."),
        (84, "filter()", "How do you retain only groups with at least 500 transactions?",
         "`df.groupby('region').filter(lambda g: len(g) >= 500)`."),
        (85, "filter()", "How do you filter for regions where total revenue exceeds $1,000,000?",
         "`df.groupby('region').filter(lambda g: g['revenue'].sum() > 1_000_000)`."),
        (86, "filter()", "What index does the DataFrame returned by .filter() have?",
         "It preserves the original row index labels of the retained records."),
        (87, "filter()", "What happens if no groups satisfy the filter condition?",
         "An empty DataFrame with 0 rows and the original columns is returned."),
        (88, "filter()", "Can .filter() evaluate conditions across multiple columns?",
         "Yes, because the lambda receives the full group DataFrame `g`, allowing conditions like `(g['rev'].sum() > 1e6) and (g['rating'].mean() > 4.0)`."),
        (89, "filter()", "What is dropna parameter in groupby().filter()?",
         "It determines whether groups containing NaN keys should be dropped prior to filtering."),
        (90, "filter()", "Why is .filter() more memory efficient than calculating group sums and joining back?",
         "Because it avoids building intermediate summary tables and index joins, streaming group indices directly."),

        # --- Category 7: The apply() Method & Performance (91-100) ---
        (91, "apply()", "What does the .apply() method do on a GroupBy object?",
         "It passes each group partition as a full DataFrame (or Series) to an arbitrary user-defined Python function and attempts to combine the results."),
        (92, "apply()", "Why should apply() be your last resort?",
         "Because it drops out of Cython into pure Python interpretation, creating high overhead, slower execution, and potential memory churn."),
        (93, "apply()", "What is the include_groups=False parameter in Pandas 2.2+?",
         "It silences deprecation warnings by explicitly excluding the grouping columns from being passed inside the group DataFrame to the function."),
        (94, "apply()", "Can apply() return a scalar, a Series, or a DataFrame?",
         "Yes. Depending on what the custom function returns, Pandas dynamically combines results into a Series, a DataFrame, or a MultiIndex structure."),
        (95, "apply()", "How do you extract the top 2 rows per group using apply?",
         "`df.groupby('region').apply(lambda g: g.nlargest(2, 'revenue'), include_groups=False)`."),
        (96, "apply()", "What parameter controls whether group keys become part of the index in apply()?",
         "`group_keys=True` (default in modern Pandas) or `group_keys=False`."),
        (97, "apply()", "How does apply() handle multiple return values?",
         "If the function returns a `pd.Series`, Pandas combines them into columns of a resulting DataFrame."),
        (98, "apply()", "Can apply be parallelized across CPU cores?",
         "Not natively in Pandas, but libraries like Swifter, Modin, or Dask can parallelize `.apply()` calls."),
        (99, "apply()", "When is apply() genuinely necessary instead of agg or transform?",
         "When an operation requires complex interactions between multiple columns that cannot be expressed as independent column reductions (e.g. fitting a regression line per group)."),
        (100, "apply()", "What is the difference between DataFrame.apply() and GroupBy.apply()?",
         "`DataFrame.apply()` applies a function along rows or columns of a table; `GroupBy.apply()` applies a function independently to each sliced group partition."),

        # --- Category 8: Pivot Tables & Multi-Dimensional Analysis (101-110) ---
        (101, "Pivot Tables", "What is the purpose of pd.pivot_table()?",
         "To aggregate numerical data and reshape it into a 2D cross-tabular matrix defined by row index and column dimensions."),
        (102, "Pivot Tables", "What are the primary arguments of pd.pivot_table()?",
         "`data`, `values`, `index`, `columns`, `aggfunc`, `fill_value`, and `margins`."),
        (103, "Pivot Tables", "What is the default aggfunc in pd.pivot_table()?",
         "`'mean'` (arithmetic average)."),
        (104, "Pivot Tables", "What does fill_value do in a pivot table?",
         "Replaces NaN values in empty coordinate cells with a specified scalar (e.g., `0.0`)."),
        (105, "Pivot Tables", "What does margins=True produce?",
         "It adds grand total / subtotal rows and columns labeled `'All'`."),
        (106, "Pivot Tables", "How do you apply different aggregation functions to different metrics in a pivot table?",
         "Pass a dictionary to `aggfunc`, e.g., `aggfunc={'revenue': 'sum', 'profit': 'mean'}`."),
        (107, "Pivot Tables", "How does pd.pivot() differ from pd.pivot_table()?",
         "`pd.pivot()` is for reshaping data without aggregation (raises ValueError on duplicates); `pd.pivot_table()` handles duplicate index/column pairs by aggregating them."),
        (108, "Pivot Tables", "How do you flatten the columns of a pivot table with multiple metrics?",
         "`pt.columns = ['_'.join(c).strip('_') for c in pt.columns]`."),
        (109, "Pivot Tables", "Can index or columns in a pivot table take a list of multiple features?",
         "Yes, passing lists creates hierarchical row indices or hierarchical column headers."),
        (110, "Pivot Tables", "How do you convert a pivot table back into tidy long format?",
         "Call `.reset_index()` followed by `.melt()`."),

        # --- Category 9: Cross-Tabulations (pd.crosstab) (111-115) ---
        (111, "Crosstab", "What is the primary purpose of pd.crosstab()?",
         "To compute frequency contingency tables of categorical factors (counts of occurrences across two or more dimensions)."),
        (112, "Crosstab", "What does normalize='index' do in pd.crosstab()?",
         "It divides cell counts by the row total so that each row sums to 1.0 (or 100%)."),
        (113, "Crosstab", "What does normalize='columns' do in pd.crosstab()?",
         "It divides cell counts by column totals so that each column sums to 1.0 (or 100%)."),
        (114, "Crosstab", "What does normalize='all' do in pd.crosstab()?",
         "It divides cell counts by the grand total so the entire matrix sums to 1.0 (or 100%)."),
        (115, "Crosstab", "Can pd.crosstab aggregate numerical measures like revenue?",
         "Yes, by supplying `values=df['revenue']` and `aggfunc='sum'`."),

        # --- Category 10: Enterprise Business Scenarios & KPI Modeling (116-120) ---
        (116, "Business Scenarios", "How do you detect customer churn using GroupBy?",
         "Group by `customer_id`, find `date.max()`, and compute days elapsed between each customer's last order and the snapshot reference date."),
        (117, "Business Scenarios", "How do you compute Net Promoter Score (NPS) using GroupBy?",
         "Group by entity, calculate `% Promoters (rating 9-10) - % Detractors (rating 1-6)` * 100."),
        (118, "Business Scenarios", "How do you compute Customer Lifetime Value (CLV) with GroupBy?",
         "`df.groupby('customer_id')['revenue'].sum()`, then analyze the distribution across acquisition cohorts."),
        (119, "Business Scenarios", "How do you calculate salesperson quota attainment?",
         "Group by salesperson, compute `sum(revenue) / quota * 100`."),
        (120, "Business Scenarios", "Why is GroupBy preferred over SQL for complex windowing and custom stats?",
         "Pandas supports arbitrary custom Python functions, scientific libraries (SciPy, NumPy), interactive visualization integration, and flexible machine learning feature pipelines that SQL cannot natively provide.")
    ]

    for num, cat, q, a in interview_qa:
        cells.append(('markdown', f"""**Q{num} [{cat}]**: {q}
> **Answer**: {a}
"""))

    # Section 58: 50+ Common Mistakes
    cells.append(('markdown', """---
# ⚠️ 58. 50+ Common GroupBy & Aggregation Pitfalls

Below are **50 critical mistakes** commonly made by analysts and data scientists, complete with root causes and corrective code patterns:

1. **Confusing Row Count with Customer Reach**: Using `.count()` on orders instead of `.nunique()` on `customer_id`. *(Fix: Use `.nunique()` for distinct buyers)*.
2. **The Average of Ratios**: Averaging individual profit margins `(p/r).mean()` instead of calculating the ratio of totals `p.sum()/r.sum()`.
3. **Count vs Size on Nullable Columns**: Using `.count()` to gauge transaction volume on columns containing NaNs. *(Fix: Use `.size()`)*.
4. **Forgetting as_index=False**: Pushing dimensions into index and struggling with downstream plotting. *(Fix: Set `as_index=False`)*.
5. **MultiIndex Column Selection Errors**: Trying `df['sum']` on multi-level columns. *(Fix: Use `df[('revenue', 'sum')]` or flatten headers)*.
6. **Assigning Aggregation to Original DataFrame**: `df['avg'] = df.groupby('g')['v'].mean()` fills DataFrame with NaNs. *(Fix: Use `.transform('mean')`)*.
7. **Sorting Global DataFrame Instead of Within-Group**: Calling `.head(3)` after global sort extracts 3 global rows, not top 3 per group. *(Fix: Sort, then `.groupby().head(3)`)*.
8. **Filter Lambda Returning Non-Boolean**: Returning numeric values or boolean Series inside `.filter()`. *(Fix: Ensure lambda returns a single boolean scalar)*.
9. **Misusing apply() for Simple Reductions**: Running slow interpreted loops instead of Cython vector methods like `.sum()`.
10. **Omitting fill_value in Pivot Tables**: Leaving sparse matrix cells as NaNs. *(Fix: Set `fill_value=0.0`)*.
11. **Misinterpreting Crosstab Normalization**: Confusing `normalize='index'` (row %) with `normalize='columns'` (col %).
12. **Wrong Denominator in Percentage of Total**: Dividing by global sum instead of regional sum. *(Fix: Use `transform('sum')`)*.
13. **Sequential Shift Across Entities**: Shifting without grouping, leaking previous customer dates to new customers. *(Fix: `groupby('cust_id')['date'].shift()`)*.
14. **Cumulative Operations on Unsorted Timestamps**: Running `.cumsum()` without sorting by date first.
15. **Modifying get_group Slices In-Place**: Triggers `SettingWithCopyWarning`. *(Fix: Append `.copy()`)*.
16. **String Accessors on Numeric Dtypes**: Calling `.str` inside groupby agg on numeric measures.
17. **Ignoring Unobserved Categories**: Forgetting `observed=False` or `observed=True` on categorical dtypes.
18. **Tied Value Rank Skew**: Leaving rank method as `'average'` when discrete integer ranks are needed. *(Fix: Use `method='min'` or `'dense'`)*.
19. **Row Filter vs Group Filter Confusion**: Dropping entire groups with `.filter()` when only specific rows should be pruned with `df.query()`.
20. **Forgetting Margins in Executive Tables**: Forcing executive readers to manually sum rows/columns. *(Fix: Set `margins=True`)*.
21. **Summing ID Columns**: Running `.sum()` on `customer_id` or `transaction_id`.
22. **Resetting Index on Lazy GroupBy**: Calling `.reset_index()` on `df.groupby('col')` before applying an aggregation.
23. **Double Counting During Repeated Merges**: Merging group aggregates back without checking key cardinality.
24. **Pandas 2.2+ apply Deprecation**: Forgetting `include_groups=False` inside `.apply()`.
25. **Mean on Categorical String Columns**: Calling `.mean()` directly on status text. *(Fix: Use boolean condition mean `(s == 'Completed').mean()`)*.
26. **Diff Without Chronological Sorting**: Running `.diff()` on unordered transaction records.
27. **Pivot Table Column Name Artifacts**: Leaving `columns.name` on table after resetting index. *(Fix: `pt.columns.name = None`)*.
28. **Inconsistent Named Aggregation Syntax**: Passing dictionaries to named agg kwargs.
29. **Dropping NaN Groups Unintentionally**: Ingesting null grouping keys with default `dropna=True`. *(Fix: Set `dropna=False` if null keys are valid groups)*.
30. **Comparing Means Without Checking Sample Size**: Declaring a city 'top performing' based on 2 orders. *(Fix: Minimum volume threshold check)*.
31. **Using GroupBy apply to Return Scalar**: Unnecessarily using apply where `agg()` is cleaner and faster.
32. **Transform with Non-Preserving Shape**: Returning reduced arrays inside transform.
33. **MultiIndex Slicing Syntax Errors**: Missing `pd.IndexSlice` or using wrong comma positioning.
34. **Unweighted Average Customer Rating**: Ignoring transaction quantity when measuring product satisfaction.
35. **Assuming GroupBy Preserves Original Row Order**: Grouping can alter internal row sequences; always sort explicitly when order matters.
36. **Failing to Verify Aggregation Dtypes**: Int64 overflowing during massive integer sums. *(Fix: Cast to float64)*.
37. **Misunderstanding ngroups**: Confusing number of groups with total row count.
38. **Using Loop Over Groups to Calculate Averages**: Manually writing `for name, g in df.groupby():` instead of vectorized `.mean()`.
39. **Inadvertent Type Coercion in agg()**: Mixing incompatible data types across columns.
40. **Overlooking Extreme Skew**: Reporting mean without median on heavy-tailed revenue data.
41. **Using qcut Inside Transform Without Duplicates Handling**: Raising bin boundary errors. *(Fix: `duplicates='drop'`)*.
42. **Forgetting That cumcount is Zero-Indexed**: Reporting 0 as first purchase instead of 1. *(Fix: `+ 1`)*.
43. **Rolling Window on GroupBy Without Setting Date as Index**: Rolling time windows require DatetimeIndex.
44. **Overwriting Existing Column Names During Named Agg**: Clashing variable names.
45. **Applying Custom Function That Mutates Group In-Place**: Side effects corrupting subsequent iterations.
46. **Neglecting Multi-Currency Conversion Before Summing**: Summing raw revenues without standardizing currency rates.
47. **Misinterpreting Cross-Section Level Parameter**: Specifying column name instead of index level name in `.xs()`.
48. **Assuming Pivot Table Maintains GroupBy Sorting**: Pivot table re-indexes alphabetically; sort explicitly.
49. **Unnecessary Reset Index Chains**: Calling `.reset_index()` multiple times redundantly.
50. **Ignoring Business Domain Boundaries**: Reporting negative order quantities or >100% discount averages.
"""))

    # Section 59: Cheat Sheet
    cells.append(('markdown', """---
# 📋 59. Day 39 Comprehensive Master Cheat Sheet

| Operation | Syntax | Practical Example | Warning / Best Practice |
| :--- | :--- | :--- | :--- |
| **Basic GroupBy** | `df.groupby(col)` | `df.groupby("region")` | Lazy evaluation; returns GroupBy object. |
| **Multiple Keys** | `df.groupby([col1, col2])` | `df.groupby(["region", "category"])` | Always pass column names in a list. |
| **Flat Table Output** | `df.groupby(col, as_index=False)` | `df.groupby("region", as_index=False).sum()` | Prevents grouping keys from becoming index. |
| **Row Count** | `grouped.size()` | `df.groupby("region").size()` | Includes nulls; faster than count(). |
| **Non-Null Count** | `grouped[col].count()` | `df.groupby("region")["rating"].count()` | Omits missing values. |
| **Distinct Count** | `grouped[col].nunique()` | `df.groupby("region")["customer_id"].nunique()` | Measures unique entity reach. |
| **Multiple Metrics** | `grouped[[c1, c2]].sum()` | `df.groupby("region")[["rev", "profit"]].sum()` | Use double square brackets `[[]]`. |
| **agg() List** | `grouped[col].agg([f1, f2])` | `df.groupby("region")["rev"].agg(["min", "max"])` | Generates 2-level column MultiIndex. |
| **agg() Dict** | `grouped.agg({c1: f1, c2: f2})` | `df.groupby("region").agg({"rev": "sum", "qty": "mean"})` | Maps distinct functions to distinct columns. |
| **Named Aggregation**| `grouped.agg(new_col=(col, func))` | `df.groupby("reg").agg(tot_rev=("rev", "sum"))` | Recommended: Outputs clean snake_case columns. |
| **Transform (Mean)** | `grouped[col].transform("mean")` | `df["reg_avg"] = df.groupby("reg")["rev"].transform("mean")` | Preserves original DataFrame shape and row alignment. |
| **Transform (Z-Score)**| `grouped[col].transform(z_func)` | `df.groupby("reg")["rev"].transform(lambda s: (s-s.mean())/s.std())` | Standardizes metrics within cohorts. |
| **Filter Groups** | `grouped.filter(func)` | `df.groupby("reg").filter(lambda g: g["rev"].sum() > 1e6)` | Function must return single boolean scalar. |
| **Sequential Lag** | `grouped[col].shift(1)` | `df.groupby("cust")["date"].shift(1)` | Sort chronologically before shifting! |
| **Cumulative Sum** | `grouped[col].cumsum()` | `df.groupby("rep")["rev"].cumsum()` | Computes running total within entity. |
| **Order Numbering**| `grouped.cumcount() + 1` | `df.groupby("cust").cumcount() + 1` | 1-indexed transaction sequence number. |
| **Within-Group Rank**| `grouped[col].rank()` | `df.groupby("reg")["rev"].rank(ascending=False)` | Use `method='min'` or `'dense'` for integer ranks. |
| **Pivot Table** | `pd.pivot_table(df, ...)` | `pd.pivot_table(df, values="rev", index="reg", columns="cat")` | Reshapes data into wide 2D reporting grid. |
| **Pivot Margins** | `margins=True` | `pd.pivot_table(df, ..., margins=True)` | Injects grand total rows and columns. |
| **Cross-Tabulation** | `pd.crosstab(s1, s2)` | `pd.crosstab(df["reg"], df["segment"])` | Computes frequency contingency tables. |
| **Crosstab Normalize**| `normalize="index"` | `pd.crosstab(df["reg"], df["segment"], normalize="index")` | Row percentages sum horizontally to 100%. |
| **Top-N per Group** | `sort_values + head(N)` | `df.sort_values(["reg", "rev"], ascending=[True, False]).groupby("reg").head(3)` | Robust production pattern for top items. |
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 09 loaded successfully with {len(get_cells())} cells.")
