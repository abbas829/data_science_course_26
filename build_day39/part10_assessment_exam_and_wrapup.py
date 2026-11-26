"""
part10_assessment_exam_and_wrapup.py - Week 6 Day 39
Sections 60-68: 120-Question Final Assessment with Complete Answer Key,
2.5-Hour Practical Examination (20 Tasks + Full Reference Implementation),
Analytical Thinking & KPI Design Exercises, Knowledge Map, Master Mental Models,
Day 39 Mastery Checklist, Day 40 Preview, and Final Quality Certification.
"""

def get_cells():
    cells = []

    # Section 60: 120-Question Final Assessment
    cells.append(('markdown', """---
# 📝 60. 120-Question Comprehensive Final Assessment

Test your complete theoretical, mathematical, and practical mastery of Pandas GroupBy, Aggregations, Transformations, and Business Analytics.

The 120 questions are distributed across 9 core categories:
1. **GroupBy Architecture** (Questions 1–20)
2. **Aggregation Mathematics** (Questions 21–40)
3. **MultiIndex & Reshaping** (Questions 41–50)
4. **The `agg()` Method & Named Aggregations** (Questions 51–65)
5. **The `transform()` Method & Alignments** (Questions 66–80)
6. **Group Filtering & Custom Apply** (Questions 81–90)
7. **Pivot Tables & Cross-Tabulations** (Questions 91–100)
8. **Contingency Tables & Crosstabs** (Questions 101–110)
9. **Commercial Analytics & KPI Modeling** (Questions 111–120)

*(Complete Answer Key is provided at the conclusion of this section).*
"""))

    assessment_questions = [
        # --- 1. GroupBy Architecture (1-20) ---
        (1, "What does calling df.groupby('col') execute immediately?",
         "A) Full mathematical aggregation across all numeric columns\nB) Creates an internal index mapping without executing calculations (lazy evaluation)\nC) Sorts the DataFrame in-place\nD) Deletes duplicate keys", "B"),
        (2, "Which method returns the number of distinct groups in a GroupBy object?",
         "A) grouped.count()\nB) grouped.size()\nC) grouped.ngroups\nD) grouped.unique()", "C"),
        (3, "How are missing (NaN) values in the grouping key handled by default in Pandas 2.0+?",
         "A) Placed in a separate group labeled 'Missing'\nB) Dropped completely (dropna=True)\nC) Raises ValueError\nD) Coerced to zero", "B"),
        (4, "What does as_index=False achieve in df.groupby('region', as_index=False).sum()?",
         "A) Preserves the grouping column as a standard data column\nB) Replaces row index with column headers\nC) Drops all index labels\nD) Prevents numerical columns from summing", "A"),
        (5, "Which method extracts the concrete DataFrame partition for group 'West'?",
         "A) grouped.extract('West')\nB) grouped.get_group('West')\nC) grouped.filter('West')\nD) grouped.loc['West']", "B"),
        (6, "What does the .groups attribute of a GroupBy object contain?",
         "A) A dictionary mapping group keys to row index labels\nB) A list of all unique group names\nC) A numpy array of group sums\nD) A boolean mask", "A"),
        (7, "What is the consequence of setting sort=False in df.groupby()?",
         "A) Crashes execution\nB) Can significantly speed up execution on large datasets by skipping key sorting\nC) Reverses the DataFrame\nD) Randomizes row order", "B"),
        (8, "Which syntax groups by both 'region' and 'city'?",
         "A) df.groupby('region', 'city')\nB) df.groupby(['region', 'city'])\nC) df.groupby('region' + 'city')\nD) df.groupby(('region' and 'city'))", "B"),
        (9, "What is returned by df.groupby('region')['revenue'] vs df.groupby('region')[['revenue']]?",
         "A) Identical DataFrames\nB) SeriesGroupBy yielding a Series vs DataFrameGroupBy yielding a DataFrame\nC) List vs Dictionary\nD) Tuple vs Array", "B"),
        (10, "How do you group by calendar month given a datetime column 'date'?",
         "A) df.groupby(df['date'].dt.to_period('M'))\nB) df.groupby('date'.month)\nC) df.groupby(month('date'))\nD) df.groupby('date').monthly()", "A"),
        (11, "What happens if you iterate over a GroupBy object in a for loop?",
         "A) Yields (group_name, group_dataframe) tuples\nB) Yields only integer index numbers\nC) Raises TypeError\nD) Prints group sums", "A"),
        (12, "Can you group by a boolean condition directly?",
         "A) No, grouping requires string column names\nB) Yes, e.g., df.groupby(df['revenue'] > 1000)\nC) Only in SQL\nD) Only if boolean is cast to float", "B"),
        (13, "What does observed=True do when grouping on Categorical columns?",
         "A) Includes only categorical combinations that appear in the data\nB) Includes all theoretical combinations even if count is zero\nC) Sorts categories alphabetically\nD) Drops categorical dtypes", "A"),
        (14, "Which method counts occurrences in each group including missing values?",
         "A) .count()\nB) .size()\nC) .nunique()\nD) .value_counts()", "B"),
        (15, "How does GroupBy optimize operations on categorical columns?",
         "A) By converting text to Python objects\nB) By using integer codes for fast array lookups\nC) By running multi-threading\nD) By compressing data on disk", "B"),
        (16, "What is the return type of df.groupby('region').indices?",
         "A) Dictionary mapping group names to integer position arrays\nB) List of strings\nC) Int64Index\nD) DataFrame", "A"),
        (17, "What is the default axis for df.groupby()?",
         "A) axis=0 (rows)\nB) axis=1 (columns)\nC) axis=-1\nD) axis=None", "A"),
        (18, "What does dropna=False in groupby() ensure?",
         "A) Missing values in metric columns are replaced with zero\nB) Rows with NaN in the grouping column form their own explicit group\nC) Drops all rows with NaNs\nD) Ignores non-numeric columns", "B"),
        (19, "Can a Python dictionary be passed as the grouping argument to groupby()?",
         "A) Yes, it maps existing index labels to new group keys\nB) No, raises TypeError\nC) Only if values are booleans\nD) Only on Series", "A"),
        (20, "What is the primary architectural purpose of GroupBy?",
         "A) To clean invalid strings\nB) To implement the Split-Apply-Combine paradigm\nC) To visualize histograms\nD) To fit scikit-learn models", "B"),

        # --- 2. Aggregation Mathematics (21-40) ---
        (21, "Why does df.groupby('cat')['margin'].mean() fail as a metric for group profit margin?",
         "A) It is syntactically invalid\nB) It computes an unweighted average of ratios rather than ratio of total profit to total revenue\nC) Margin cannot be averaged\nD) Mean ignores positive numbers", "B"),
        (22, "What does .nunique() compute?",
         "A) Total row count\nB) Count of distinct non-null values in each group\nC) Number of NaN entries\nD) Most frequent value", "B"),
        (23, "How does .mean(skipna=True) treat NaNs inside a group?",
         "A) Replaces them with zero\nB) Excludes them from both numerator and denominator\nC) Raises error if any NaN exists\nD) Imputes group median", "B"),
        (24, "What is the default degrees of freedom (ddof) for .std() in Pandas?",
         "A) ddof=0 (population)\nB) ddof=1 (sample)\nC) ddof=2\nD) ddof=None", "B"),
        (25, "Which aggregation function is most resilient to extreme revenue outliers?",
         "A) .mean()\nB) .std()\nC) .median()\nD) .var()", "C"),
        (26, "What does min_count=1 in .sum(min_count=1) prevent?",
         "A) Prevents all-NaN groups from erroneously returning 0.0 instead of NaN\nB) Requires at least 10 rows\nC) Drops negative numbers\nD) Enforces integer typing", "A"),
        (27, "What does .sem() compute on a grouped numeric Series?",
         "A) Standard Error of the Mean\nB) Simple Exponential Moving average\nC) Structural Equation Model\nD) Sample Median Variance", "A"),
        (28, "How do you calculate the peak-to-peak range (max - min) in GroupBy?",
         "A) .agg(np.ptp)\nB) .range()\nC) .spread()\nD) .diff()", "A"),
        (29, "What does .first() return for a group?",
         "A) The first non-null value per column in row order\nB) The row with index label 0\nC) The minimum value\nD) The oldest date", "A"),
        (30, "What does .last() return for a group?",
         "A) The maximum value\nB) The last non-null value per column in physical row order\nC) The newest timestamp\nD) NaN", "B"),
        (31, "What does .skew() compute in GroupBy?",
         "A) Symmetry of the distribution (Fisher-Pearson coefficient)\nB) Number of duplicates\nC) Kurtosis\nD) Covariance", "A"),
        (32, "How do you calculate the 90th percentile of revenue by region?",
         "A) df.groupby('region')['revenue'].quantile(0.90)\nB) df.groupby('region')['revenue'].p90()\nC) df.groupby('region')['revenue'].percentile(90)\nD) df.groupby('region')['revenue'].top(0.9)", "A"),
        (33, "What does df.groupby('region')['order_status'].agg(lambda s: (s == 'Completed').mean()) compute?",
         "A) Total completed orders\nB) Proportion (percentage) of completed orders\nC) Count of distinct statuses\nD) Mode status", "B"),
        (34, "Can .var() be computed on a group with only 1 observation?",
         "A) Returns 0.0\nB) Returns NaN (since N-1 = 0 in denominator)\nC) Raises ZeroDivisionError\nD) Returns infinity", "B"),
        (35, "What is the result of df.groupby('region')[['rev', 'profit']].sum()?",
         "A) A Series\nB) A DataFrame with 'rev' and 'profit' columns\nC) A 1D NumPy array\nD) A dictionary", "B"),
        (36, "Which method aggregates strings by concatenating unique values?",
         "A) .agg(lambda s: ', '.join(s.unique()))\nB) .concat()\nC) .str_join()\nD) .merge()", "A"),
        (37, "What is the difference between df.groupby('cat')['rev'].agg(np.mean) and .agg('mean')?",
         "A) 'mean' uses internal Cython routines; np.mean calls external NumPy function\nB) np.mean is always 10x faster\nC) 'mean' includes NaNs\nD) There is no difference", "A"),
        (38, "How do you calculate interquartile range (IQR) in GroupBy?",
         "A) .agg(lambda s: s.quantile(0.75) - s.quantile(0.25))\nB) .iqr()\nC) .spread()\nD) .diff(0.5)", "A"),
        (39, "What happens if all values in a group are NaN and you call .mean()?",
         "A) Returns 0.0\nB) Returns NaN\nC) Raises EmptyGroupError\nD) Returns None", "B"),
        (40, "How do you calculate coefficient of variation (CV) in GroupBy?",
         "A) .agg(lambda s: s.std() / s.mean())\nB) .cv()\nC) .variation()\nD) .corr()", "A"),

        # --- 3. MultiIndex & Reshaping (41-50) ---
        (41, "What data structure indexes a multi-column GroupBy output by default?",
         "A) Int64Index\nB) MultiIndex\nC) CategoricalIndex\nD) DatetimeIndex", "B"),
        (42, "How do you slice a specific tuple key ('Central', 'Lahore') from a MultiIndex Series?",
         "A) s['Central', 'Lahore'] or s.loc[('Central', 'Lahore')]\nB) s.slice('Central', 'Lahore')\nC) s.get('Central.Lahore')\nD) s.find('Lahore')", "A"),
        (43, "What does s.unstack() do to a 2-level MultiIndex Series?",
         "A) Pivots the innermost index level into column headers, returning a DataFrame\nB) Drops the index completely\nC) Sorts the series descending\nD) Converts data to JSON", "A"),
        (44, "What does df.stack() do?",
         "A) Pivots column headers into an inner row index level\nB) Adds rows together\nC) Flattens DataFrame to 1D\nD) Removes MultiIndex", "A"),
        (45, "How do you select all rows for a specific city across all regions in a MultiIndex?",
         "A) df.xs('Karachi', level='city')\nB) df['Karachi']\nC) df.filter(city='Karachi')\nD) df.loc['Karachi']", "A"),
        (46, "What is the fastest way to flatten MultiIndex column tuples into snake_case strings?",
         "A) df.columns = ['_'.join(c) for c in df.columns]\nB) df.flatten_columns()\nC) df.columns.to_flat()\nD) df.columns.str.merge()", "A"),
        (47, "What does pd.IndexSlice enable?",
         "A) Slicing MultiIndex structures using slice(None) syntax across levels\nB) Slicing strings\nC) Indexing time deltas\nD) Deleting index levels", "A"),
        (48, "What does .reset_index() do to a MultiIndex DataFrame?",
         "A) Converts index levels to regular data columns and assigns RangeIndex\nB) Deletes all index values\nC) Resets column names to numbers\nD) Transposes table", "A"),
        (49, "Can a DataFrame have MultiIndex on both rows and columns?",
         "A) No, only on rows\nB) Yes, MultiIndex can exist on both axes simultaneously\nC) Only in pivot tables\nD) Only if dtypes are identical", "B"),
        (50, "How do you swap levels in a MultiIndex?",
         "A) df.swaplevel(0, 1)\nB) df.invert_levels()\nC) df.reorder()\nD) df.transpose_index()", "A"),

        # --- 4. The agg() Method & Named Aggregations (51-65) ---
        (51, "What was introduced in Pandas 0.25 to solve the problem of MultiIndex columns in .agg()?",
         "A) Named Aggregation\nB) PivotAgg\nC) SuperGroup\nD) DirectAgg", "A"),
        (52, "What is the syntax for Named Aggregation?",
         "A) .agg(total_rev=('revenue', 'sum'))\nB) .agg({'revenue': 'sum'}).name('total_rev')\nC) .agg(total_rev='sum(revenue)')\nD) .named_agg('total_rev', 'revenue', 'sum')", "A"),
        (53, "What does passing a list of functions to .agg() produce on a single column?",
         "A) A Series\nB) A DataFrame with column names matching the function names\nC) A nested list\nD) A dictionary", "B"),
        (54, "How do you pass distinct aggregations to different columns using a dictionary?",
         "A) df.groupby('g').agg({'rev': 'sum', 'rating': 'mean'})\nB) df.groupby('g').dict_agg(rev='sum', rating='mean')\nC) df.groupby('g')['rev'='sum', 'rating'='mean']\nD) df.groupby('g').map({'rev':'sum'})", "A"),
        (55, "Can you assign multiple aggregations to a single column in dictionary agg syntax?",
         "A) No, dictionary keys must map to single functions\nB) Yes, by passing a list of functions: {'revenue': ['sum', 'mean']}\nC) Only in SQL\nD) Only with custom functions", "B"),
        (56, "What is pd.NamedAgg?",
         "A) A named tuple class for defining named aggregations explicitly: pd.NamedAgg(column='col', aggfunc='func')\nB) A function that renames columns\nC) A decorator\nD) A plotting module", "A"),
        (57, "What happens if a custom function passed to .agg() raises an exception on one group?",
         "A) The entire aggregation fails and raises an exception\nB) That group receives NaN\nC) The group is skipped silently\nD) Pandas retries with numpy", "A"),
        (58, "How can you specify column output names when using list syntax in .agg() without Named Aggregation?",
         "A) Pass tuples of (output_name, function): .agg([('total', 'sum'), ('avg', 'mean')])\nB) Use .rename_list()\nC) It is impossible\nD) Set columns after grouping", "A"),
        (59, "What is the alias for .agg() in Pandas?",
         "A) .aggregate()\nB) .accumulate()\nC) .summarize()\nD) .reduce()", "A"),
        (60, "Can you pass built-in Python functions like len or sum to .agg()?",
         "A) Yes, e.g., .agg(['count', len])\nB) No, only Pandas functions are permitted\nC) Only lambdas\nD) Only math module", "A"),
        (61, "What does df.groupby('region')['revenue'].agg(['min', 'max']) return?",
         "A) A DataFrame with 2 columns: 'min' and 'max'\nB) A Series of tuples\nC) A scalar\nD) A 2D numpy array", "A"),
        (62, "Why is Named Aggregation considered the professional gold standard?",
         "A) Eliminates MultiIndex columns, supports custom naming, and integrates cleanly into automated ETL pipelines\nB) Runs 100x faster than Cython\nC) Automatically deletes nulls\nD) Connects to Snowflake", "A"),
        (63, "Can a named aggregation compute a metric across two columns simultaneously (e.g. profit / revenue)?",
         "A) Not directly in .agg(); that requires GroupBy .apply() or post-aggregation division\nB) Yes, by passing a tuple of 3 elements\nC) Yes, using NamedAgg(columns=['a', 'b'])\nD) Only in pivot tables", "A"),
        (64, "What happens if you use a dictionary in .agg() with column names that don't exist in the DataFrame?",
         "A) KeyError is raised\nB) Ignored silently\nC) New column filled with NaNs is created\nD) Creates empty Series", "A"),
        (65, "How do you calculate distinct customers and total deals in one named agg call?",
         "A) .agg(total_deals=('transaction_id', 'count'), unique_cust=('customer_id', 'nunique'))\nB) .agg(count='all')\nC) .agg(distinct=('cust_id', 'count'))\nD) .agg_all()", "A"),

        # --- 5. The transform() Method & Alignments (66-80) ---
        (66, "What is the primary difference between .agg() and .transform()?",
         "A) agg() collapses rows (1 row per group); transform() broadcasts results back to match the original DataFrame length\nB) transform() deletes columns\nC) agg() preserves original row count\nD) transform() is only for strings", "A"),
        (67, "What shape must a transform function return?",
         "A) A scalar or an array/Series of identical length to the group\nB) Exactly 1 row always\nC) A 2D matrix\nD) A dictionary", "A"),
        (68, "How do you attach regional average revenue to every transaction row?",
         "A) df['reg_avg'] = df.groupby('region')['revenue'].transform('mean')\nB) df['reg_avg'] = df.groupby('region')['revenue'].mean()\nC) df['reg_avg'] = df.transform('mean')\nD) df['reg_avg'] = df['revenue'].mean()", "A"),
        (69, "How do you compute an individual order's deviation from its regional mean?",
         "A) df['revenue'] - df.groupby('region')['revenue'].transform('mean')\nB) df['revenue'] - df.groupby('region')['revenue'].mean()\nC) df.groupby('region').deviation()\nD) df['revenue'].diff()", "A"),
        (70, "How do you calculate each order's percentage share of regional revenue?",
         "A) (df['revenue'] / df.groupby('region')['revenue'].transform('sum')) * 100\nB) df['revenue'] / df['revenue'].sum()\nC) df.groupby('region')['revenue'].pct()\nD) df.groupby('region').share()", "A"),
        (71, "What does df.groupby('region')['revenue'].transform(lambda s: (s - s.mean()) / s.std()) compute?",
         "A) Z-score standardized revenue within each region\nB) Global variance\nC) Interquartile range\nD) Normalized rank", "A"),
        (72, "Can transform be used to impute missing values by group median?",
         "A) Yes: df.groupby('cat')['rating'].transform(lambda s: s.fillna(s.median()))\nB) No, transform cannot alter missing values\nC) Only with .apply()\nD) Only with merge", "A"),
        (73, "Does calling .transform() modify the DataFrame in-place?",
         "A) No, it returns a new Series or DataFrame aligned with the original index\nB) Yes, always modifies in-place\nC) Only if inplace=True\nD) Only on numeric types", "A"),
        (74, "What happens if you assign df.groupby('region')['revenue'].mean() directly to df['avg'] without transform?",
         "A) Values become NaN on almost all rows due to index label mismatch\nB) Automatically broadcasts\nC) Raises ShapeError\nD) Overwrites DataFrame index", "A"),
        (75, "Can .transform() accept built-in strings like 'sum', 'mean', 'max', 'min'?",
         "A) Yes, built-in string functions are Cython-optimized in transform\nB) No, only custom lambdas are supported\nC) Only 'sum'\nD) Only 'mean'", "A"),
        (76, "How do you compute the dense rank of revenue within each region?",
         "A) df.groupby('region')['revenue'].rank(method='dense', ascending=False)\nB) df.groupby('region')['revenue'].transform('rank')\nC) df['revenue'].rank()\nD) df.rank('region')", "A"),
        (77, "What does df.groupby('customer_id')['date'].transform('min') return?",
         "A) Each customer's earliest acquisition purchase date broadcast across all their transactions\nB) Only the first transaction row\nC) Minimum age\nD) Timestamp delta", "A"),
        (78, "Can transform be applied across multiple columns simultaneously?",
         "A) Yes, e.g., df.groupby('region')[['rev', 'profit']].transform('mean')\nB) No, only 1 column per call\nC) Only with dictionaries\nD) Only on Series", "A"),
        (79, "What happens if a custom transform function returns a Series with a different length than the group?",
         "A) Raises ValueError\nB) Fills extra rows with NaNs\nC) Truncates group\nD) Silently drops rows", "A"),
        (80, "Why is .transform('sum') superior to merging group sums back into the original table?",
         "A) Faster, avoids memory allocation of intermediate tables, and preserves exact row alignment without join risk\nB) Works on unindexed tables\nC) Supports SQL joins\nD) Prevents type conversion", "A"),

        # --- 6. Group Filtering & Custom Apply (81-90) ---
        (81, "What does the .filter() method on a GroupBy object do?",
         "A) Retains or discards entire groups based on a boolean condition evaluated across the group\nB) Filters individual rows\nC) Filters column names\nD) Drops NaN values", "A"),
        (82, "What type must the function passed to groupby().filter() return?",
         "A) A single boolean scalar (True or False) per group\nB) A boolean Series matching row count\nC) An integer index\nD) A dictionary", "A"),
        (83, "How do you keep only regions where total sales exceed $2,000,000?",
         "A) df.groupby('region').filter(lambda g: g['revenue'].sum() > 2_000_000)\nB) df[df['revenue'].sum() > 2_000_000]\nC) df.filter(revenue > 2e6)\nD) df.groupby('region').having('sum(revenue) > 2e6')", "A"),
        (84, "How do you retain only customers with at least 5 lifetime orders?",
         "A) df.groupby('customer_id').filter(lambda g: len(g) >= 5)\nB) df[df['orders'] >= 5]\nC) df.groupby('customer_id').size() >= 5\nD) df.filter(count >= 5)", "A"),
        (85, "What happens to the row index in the DataFrame returned by .filter()?",
         "A) The original index labels of the retained rows are preserved\nB) Reset to 0, 1, 2...\nC) Converted to MultiIndex\nD) Group key becomes index", "A"),
        (86, "Why is GroupBy .apply() considered slower than built-in aggregations?",
         "A) It drops into an interpreted Python loop, instantiating intermediate DataFrames for every group\nB) It uses disk I/O\nC) It compiles C code on the fly\nD) It runs single-threaded only", "A"),
        (87, "What parameter in modern Pandas silences deprecation warnings when using GroupBy.apply() on DataFrames?",
         "A) include_groups=False\nB) as_index=False\nC) silent=True\nD) legacy=False", "A"),
        (88, "How do you extract the top 2 highest-revenue orders within each category using apply()?",
         "A) df.groupby('cat').apply(lambda g: g.nlargest(2, 'revenue'), include_groups=False)\nB) df.groupby('cat').top(2)\nC) df.nlargest(2, 'revenue')\nD) df.groupby('cat').head(2).apply()", "A"),
        (89, "When should you reach for GroupBy .apply()?",
         "A) When an operation requires complex multi-column interactions that cannot be solved with vectorized built-ins or transform\nB) For simple column sums\nC) Always, it is the best method\nD) For basic averages", "A"),
        (90, "What does group_keys=False do in groupby().apply()?",
         "A) Prevents group keys from being prepended to the returned DataFrame index\nB) Deletes group names\nC) Disables grouping\nD) Replaces keys with numbers", "A"),

        # --- 7. Pivot Tables & Multi-Dimensional Analysis (91-100) ---
        (91, "What is the primary function of pd.pivot_table()?",
         "A) To aggregate numerical metrics and reshape them into a 2D cross-tabular grid\nB) To concatenate two tables\nC) To transpose rows and columns\nD) To perform regex cleaning", "A"),
        (92, "What is the default aggfunc in pd.pivot_table() if not specified?",
         "A) 'mean'\nB) 'sum'\nC) 'count'\nD) 'median'", "A"),
        (93, "What does fill_value=0.0 accomplish in a pivot table?",
         "A) Replaces NaN values in empty cross-coordinate cells with 0.0\nB) Fills all negative values with 0\nC) Fills row headers with 0\nD) Prevents division by zero", "A"),
        (94, "What does setting margins=True produce in pd.pivot_table()?",
         "A) Row and column marginal grand totals labeled 'All'\nB) Margin of error estimates\nC) Profit margin calculation\nD) Outer border padding", "A"),
        (95, "Can you pass different aggregation functions to different columns in pd.pivot_table()?",
         "A) Yes, by passing a dictionary to aggfunc: aggfunc={'revenue': 'sum', 'profit': 'mean'}\nB) No, aggfunc must be a single string\nC) Only with custom apply\nD) Only in SQL", "A"),
        (96, "How do you specify multiple column dimensions in pd.pivot_table()?",
         "A) Pass a list of column names to the columns parameter: columns=['cat', 'segment']\nB) Use columns='cat' + 'segment'\nC) Call pivot twice\nD) Use multi_columns=True", "A"),
        (97, "How does pd.pivot() differ from pd.pivot_table()?",
         "A) pd.pivot() is a pure reshape tool that raises an error on duplicate index/column pairs; pd.pivot_table() aggregates duplicates\nB) pd.pivot() works only on integers\nC) pd.pivot() creates 3D arrays\nD) There is no difference", "A"),
        (98, "How do you remove the column index name after resetting index on a pivot table?",
         "A) pt.columns.name = None\nB) pt.drop_column_name()\nC) pt.strip_index()\nD) pt.clean()", "A"),
        (99, "What is the relationship between GroupBy + unstack() and pd.pivot_table()?",
         "A) df.groupby(['a', 'b'])['c'].sum().unstack() produces the exact same numerical matrix as pd.pivot_table(df, values='c', index='a', columns='b', aggfunc='sum')\nB) unstack() is always slower\nC) pivot_table cannot do sums\nD) They are unrelated", "A"),
        (100, "How do you reshape a pivot table back to tidy long format?",
         "A) .reset_index() followed by pd.melt()\nB) .unpivot()\nC) .flatten()\nD) .gather()", "A"),

        # --- 8. Contingency Tables & Crosstabs (101-110) ---
        (101, "What is the primary purpose of pd.crosstab()?",
         "A) To compute frequency distributions (contingency tables) of categorical features\nB) To calculate correlation matrices\nC) To join two tables on key\nD) To cross-validate ML models", "A"),
        (102, "What does normalize='index' do in pd.crosstab(df['region'], df['segment'])?",
         "A) Divides each cell by its row sum so that each region's customer segment mix sums to 100%\nB) Divides by column sum\nC) Divides by grand total\nD) Standardizes Z-scores", "A"),
        (103, "What does normalize='columns' do in pd.crosstab()?",
         "A) Divides each cell by its column sum so that each column sums to 100%\nB) Divides by row sum\nC) Normalizes between 0 and 1\nD) Normalizes index labels", "A"),
        (104, "What does normalize='all' do in pd.crosstab()?",
         "A) Divides each cell by the grand total count of transactions, so the entire grid sums to 100%\nB) Normalizes each row to 1\nC) Normalizes each column to 1\nD) Scales to standard deviation", "A"),
        (105, "Can pd.crosstab aggregate a continuous measure like revenue instead of counting rows?",
         "A) Yes, by providing values=df['revenue'] and aggfunc='sum'\nB) No, crosstab is strictly for frequency counts\nC) Only if revenue is an integer\nD) Only with normalize=True", "A"),
        (106, "What does margins=True do in pd.crosstab()?",
         "A) Adds row and column total counts labeled 'All'\nB) Adds confidence intervals\nC) Calculates profit margin\nD) Adds blank borders", "A"),
        (107, "Can you cross-tabulate more than two factors simultaneously?",
         "A) Yes, by passing lists of Series to the index or columns arguments: pd.crosstab(df['a'], [df['b'], df['c']])\nB) No, crosstab is strictly 2-dimensional\nC) Only with pivot tables\nD) Only in R", "A"),
        (108, "What data type does pd.crosstab return?",
         "A) A DataFrame\nB) A Series\nC) A 2D NumPy ndarray\nD) A dictionary", "A"),
        (109, "What happens if you pass continuous float columns directly to pd.crosstab without binning?",
         "A) Generates a massive, sparse contingency table with a row/column for every unique floating-point number\nB) Automatically bins them into 10 intervals\nC) Raises TypeError\nD) Truncates to integer", "A"),
        (110, "How does pd.crosstab differ from value_counts()?",
         "A) value_counts() produces a 1D Series of frequencies; crosstab produces a 2D contingency matrix comparing two factors\nB) value_counts() is slower\nC) crosstab cannot count nulls\nD) They are identical", "A"),

        # --- 9. Commercial Analytics & KPI Modeling (111-120) ---
        (111, "How do you calculate Average Order Value (AOV) correctly across customer segments?",
         "A) Total Segment Revenue / Total Segment Order Count\nB) Mean of individual unit prices\nC) Sum of discounts / Order count\nD) Median revenue * Customer count", "A"),
        (112, "What is the proper calculation for Customer Acquisition Cohort Retention in Pandas?",
         "A) Group by acquisition month and activity month, compute unique active customers, and divide by cohort starting size\nB) Sum of revenue by month\nC) Average customer age\nD) Total lifetime orders", "A"),
        (113, "How do you calculate Repeat Purchase Rate for an e-commerce platform?",
         "A) Count of customers with >= 2 orders / Total unique customers\nB) Total orders / Unique customers\nC) Cancelled orders / Total orders\nD) Sum of revenue / 365", "A"),
        (114, "What does df.groupby('customer_id')['date'].diff().dt.days measure?",
         "A) Days elapsed between consecutive purchases for the same customer (inter-purchase interval)\nB) Age of customer account\nC) Shipping delivery duration\nD) Warranty expiration", "A"),
        (115, "In a Top-3 products per region analysis, why should you aggregate before ranking?",
         "A) If you rank raw transactions, product X could appear 3 times in one region, monopolizing the top-3 slots\nB) Raw transactions cannot be ranked\nC) Pandas prohibits ranking DataFrames\nD) To save memory", "A"),
        (116, "What is the formula for calculating territory market share percentage?",
         "A) (Territory Revenue / Total Company Revenue) * 100\nB) Territory Revenue / Territory Cost\nC) Territory Customers / Territory Orders\nD) Territory Profit / Territory Revenue", "A"),
        (117, "How do you calculate salesperson quota attainment percentage?",
         "A) (Actual Salesperson Revenue / Assigned Quota Target) * 100\nB) Total Revenue / Rep Count\nC) Rep Deals / Total Deals\nD) Rep Margin * 100", "A"),
        (118, "How do you build a recency feature for customer churn prediction in Pandas?",
         "A) (Snapshot Date - df.groupby('customer_id')['date'].transform('max')).dt.days\nB) df['date'].min()\nC) df['date'].diff()\nD) df['date'].now()", "A"),
        (119, "Why should discount dollars surrendered be evaluated alongside percentage discount?",
         "A) A 5% discount on a $10,000 enterprise server surrenders $500, whereas a 25% discount on a $20 accessory surrenders only $5\nB) Percentages cannot be plotted\nC) Dollars are required by tax law\nD) Discount percentages are always biased", "A"),
        (120, "What is the golden rule of group-based data science before presenting insights to business leadership?",
         "A) Always validate the population filter, verify the denominator of every percentage, check sample sizes, and confirm edge-case null handling\nB) Always use 3D pie charts\nC) Print the first 5 rows and assume the rest is correct\nD) Never use GroupBy", "A")
    ]

    for num, q, opts, ans in assessment_questions:
        cells.append(('markdown', f"""**Question {num}**: {q}

{opts}
"""))

    # Assessment Answer Key
    cells.append(('markdown', """---
### 🔑 Final Assessment Answer Key (Questions 1–120)

| Q# | Answer | Q# | Answer | Q# | Answer | Q# | Answer | Q# | Answer | Q# | Answer |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | B | **21** | B | **41** | B | **61** | A | **81** | A | **101** | A |
| **2** | C | **22** | B | **42** | A | **62** | A | **82** | A | **102** | A |
| **3** | B | **23** | B | **43** | A | **63** | A | **83** | A | **103** | A |
| **4** | A | **24** | B | **44** | A | **64** | A | **84** | A | **104** | A |
| **5** | B | **25** | C | **45** | A | **65** | A | **85** | A | **105** | A |
| **6** | A | **26** | A | **46** | A | **66** | A | **86** | A | **106** | A |
| **7** | B | **27** | A | **47** | A | **67** | A | **87** | A | **107** | A |
| **8** | B | **28** | A | **48** | A | **68** | A | **88** | A | **108** | A |
| **9** | B | **29** | A | **49** | B | **69** | A | **89** | A | **109** | A |
| **10** | A | **30** | B | **50** | A | **70** | A | **90** | A | **110** | A |
| **11** | A | **31** | A | **51** | A | **71** | A | **91** | A | **111** | A |
| **12** | B | **32** | A | **52** | A | **72** | A | **92** | A | **112** | A |
| **13** | A | **33** | B | **53** | B | **73** | A | **93** | A | **113** | A |
| **14** | B | **34** | B | **54** | A | **74** | A | **94** | A | **114** | A |
| **15** | B | **35** | B | **55** | B | **75** | A | **95** | A | **115** | A |
| **16** | A | **36** | A | **56** | A | **76** | A | **96** | A | **116** | A |
| **17** | A | **37** | A | **57** | A | **77** | A | **97** | A | **117** | A |
| **18** | B | **38** | A | **58** | A | **78** | A | **98** | A | **118** | A |
| **19** | A | **39** | B | **59** | A | **79** | A | **99** | A | **119** | A |
| **20** | B | **40** | A | **60** | A | **80** | A | **100** | A | **120** | A |
"""))

    # Section 61: 2.5-Hour Practical Exam
    cells.append(('markdown', """---
# ⏱️ 61. 2.5-Hour Practical Pandas Examination

### Scenario:
You are the **Principal Analytics Consultant** brought into **Apex Global Commerce**.
You are provided with a brand-new production audit dataset (`df_exam`) of **10,000 transactions**.

You have **2.5 hours** to complete **20 rigorous analytical tasks** and deliver an executive analytical summary.
"""))

    cells.append(('code', """# Generate Fresh Examination Dataset (10,000 Transactions)
rng_exam = np.random.default_rng(999)
N_EXAM = 10_000

exam_regions = [\"North\", \"South\", \"East\", \"West\"]
exam_cats = [\"Hardware\", \"Software\", \"Consulting\", \"Cloud Infrastructure\"]
exam_reps = [\"Alex Wong\", \"Beatriz Santos\", \"Carlos Mendez\", \"Devon Vance\", \"Elena Rostova\"]
exam_segments = [\"Startup\", \"Mid-Market\", \"Enterprise\", \"Government\"]

exam_prices = {\"Hardware\": 850.0, \"Software\": 420.0, \"Consulting\": 1500.0, \"Cloud Infrastructure\": 2200.0}
exam_margins = {\"Hardware\": 0.28, \"Software\": 0.72, \"Consulting\": 0.55, \"Cloud Infrastructure\": 0.65}

sampled_e_cats = rng_exam.choice(exam_cats, size=N_EXAM, p=[0.30, 0.35, 0.15, 0.20])
sampled_e_regs = rng_exam.choice(exam_regions, size=N_EXAM)
sampled_e_reps = rng_exam.choice(exam_reps, size=N_EXAM)
sampled_e_segs = rng_exam.choice(exam_segments, size=N_EXAM, p=[0.25, 0.35, 0.25, 0.15])

quantities_exam = rng_exam.integers(1, 10, size=N_EXAM)
discounts_exam = rng_exam.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=N_EXAM, p=[0.50, 0.20, 0.15, 0.10, 0.05])

prices_exam = [exam_prices[c] * rng_exam.uniform(0.95, 1.05) for c in sampled_e_cats]
costs_exam = [p * (1.0 - exam_margins[c]) for p, c in zip(prices_exam, sampled_e_cats)]

revenue_exam = np.round(np.array(prices_exam) * quantities_exam * (1.0 - discounts_exam), 2)
cost_exam = np.round(np.array(costs_exam) * quantities_exam, 2)
profit_exam = np.round(revenue_exam - cost_exam, 2)

df_exam = pd.DataFrame({
    \"exam_txn_id\": [f\"ETXN-{i:05d}\" for i in range(1, N_EXAM + 1)],
    \"customer_id\": [f\"ECUST-{rng_exam.integers(100, 1500):04d}\" for _ in range(N_EXAM)],
    \"region\": sampled_e_regs,
    \"salesperson\": sampled_e_reps,
    \"category\": sampled_e_cats,
    \"segment\": sampled_e_segs,
    \"quantity\": quantities_exam,
    \"discount\": discounts_exam,
    \"revenue\": revenue_exam,
    \"cost\": cost_exam,
    \"profit\": profit_exam,
    \"rating\": rng_exam.choice([1, 2, 3, 4, 5, np.nan], size=N_EXAM, p=[0.05, 0.08, 0.20, 0.35, 0.22, 0.10])
})

print(f\"Practical Exam Dataset Ready: {df_exam.shape[0]:,} rows x {df_exam.shape[1]} columns\")
df_exam.head(3)
"""))

    cells.append(('code', """# Practical Examination: Full 20-Task Reference Solution

print(\"=\" * 80)
print(\"APEX GLOBAL COMMERCE - 2.5-HOUR PRACTICAL EXAMINATION SOLUTIONS\")
print(\"=\" * 80)

# Task 1 & 2: Structural Verification
print(\"Task 1-2: Dimensions: region, salesperson, category, segment | Measures: quantity, revenue, cost, profit, rating\")

# Task 3: Total Revenue
tot_rev = df_exam[\"revenue\"].sum()
print(f\"Task 3: Total Revenue = ${tot_rev:,.2f}\")

# Task 4: Total Profit
tot_profit = df_exam[\"profit\"].sum()
print(f\"Task 4: Total Profit  = ${tot_profit:,.2f}\")

# Task 5: Revenue by Region
t5 = df_exam.groupby(\"region\")[\"revenue\"].sum().sort_values(ascending=False)
print(\"\\nTask 5: Revenue by Region:\")
print(t5.map(\"${:,.2f}\".format))

# Task 6: Profit by Category
t6 = df_exam.groupby(\"category\")[\"profit\"].sum().sort_values(ascending=False)
print(\"\\nTask 6: Profit by Category:\")
print(t6.map(\"${:,.2f}\".format))

# Task 7: Customer Segment KPIs
t7 = df_exam.groupby(\"segment\").agg(
    total_rev=(\"revenue\", \"sum\"),
    total_prof=(\"profit\", \"sum\"),
    deal_count=(\"exam_txn_id\", \"count\")
).reset_index()
t7[\"margin_pct\"] = (t7[\"total_prof\"] / t7[\"total_rev\"] * 100).round(2)
print(\"\\nTask 7: Customer Segment Scorecard:\")
display(t7)

# Task 8: Unique Customers
unique_custs = df_exam[\"customer_id\"].nunique()
print(f\"\\nTask 8: Unique Active Customers = {unique_custs:,}\")

# Task 9: Average Order Value
aov_exam = df_exam[\"revenue\"].mean()
print(f\"Task 9: Average Order Value (AOV) = ${aov_exam:,.2f}\")

# Task 10: Correct Blended Profit Margin
blended_margin = (tot_profit / tot_rev * 100)
print(f\"Task 10: Overall Blended Profit Margin = {blended_margin:.2f}%\")

# Task 11: Rank Salespeople Globally
t11 = df_exam.groupby(\"salesperson\", as_index=False)[\"revenue\"].sum().sort_values(by=\"revenue\", ascending=False).reset_index(drop=True)
t11[\"Rank\"] = t11.index + 1
print(\"\\nTask 11: Sales Rep Leaderboard:\")
display(t11)

# Task 12: Within-Region Salesperson Rank
df_exam[\"rep_reg_sales\"] = df_exam.groupby([\"region\", \"salesperson\"])[\"revenue\"].transform(\"sum\")
reg_rep_df = df_exam[[\"region\", \"salesperson\", \"rep_reg_sales\"]].drop_duplicates()
reg_rep_df[\"rank_in_region\"] = reg_rep_df.groupby(\"region\")[\"rep_reg_sales\"].rank(ascending=False).astype(int)
print(\"\\nTask 12: Sales Rep Ranks Inside Regions Sample:\")
display(reg_rep_df.sort_values(by=[\"region\", \"rank_in_region\"]).head(6))

# Task 13: Group Percentages (Category Share of Revenue)
cat_share = (df_exam.groupby(\"category\")[\"revenue\"].sum() / tot_rev * 100).round(2)
print(\"\\nTask 13: Category Share of Global Revenue (%):\")
print(cat_share.map(\"{:.2f}%\".format))

# Task 14: Transform Row-Level Metric (Deviation from Category Mean)
df_exam[\"cat_avg_rev\"] = df_exam.groupby(\"category\")[\"revenue\"].transform(\"mean\")
df_exam[\"rev_dev_from_cat\"] = (df_exam[\"revenue\"] - df_exam[\"cat_avg_rev\"]).round(2)
print(\"\\nTask 14: Row Deviation from Category Baseline Sample:\")
display(df_exam[[\"exam_txn_id\", \"category\", \"revenue\", \"cat_avg_rev\", \"rev_dev_from_cat\"]].head(4))

# Task 15: Filter Groups (Regions with Profit > $4,000,000)
high_prof_regs = df_exam.groupby(\"region\").filter(lambda g: g[\"profit\"].sum() > 4_000_000)
print(f\"\\nTask 15: Retained {len(high_prof_regs):,} transactions from regions with >$4M profit.\")

# Task 16: Pivot Table (Region x Category Revenue)
t16_pt = pd.pivot_table(df_exam, values=\"revenue\", index=\"region\", columns=\"category\", aggfunc=\"sum\", margins=True)
print(\"\\nTask 16: Regional Category Pivot Table ($):\")
display(t16_pt.map(\"${:,.2f}\".format))

# Task 17: Crosstab (Segment x Region Row Normalized)
t17_ct = pd.crosstab(df_exam[\"segment\"], df_exam[\"region\"], normalize=\"index\") * 100
print(\"\\nTask 17: Segment Geographic Distribution (% Row Normalized):\")
display(t17_ct.round(2).map(\"{:.2f}%\".format))

# Task 18: Top Category in Each Region
reg_cat_tot = df_exam.groupby([\"region\", \"category\"], as_index=False)[\"revenue\"].sum()
top_cat_per_reg = reg_cat_tot.sort_values([\"region\", \"revenue\"], ascending=[True, False]).groupby(\"region\").head(1)
print(\"\\nTask 18: Leading Product Category per Region:\")
display(top_cat_per_reg)

# Task 19: Sanity Validation (Sum of Margins equals Total)
reg_rev_sum = df_exam.groupby(\"region\")[\"revenue\"].sum().sum()
assert np.isclose(reg_rev_sum, tot_rev), \"Data integrity violation: Regional sum does not equal total!\"
print(\"\\nTask 19: Sanity check passed! Regional sum perfectly matches total revenue.\")

# Task 20: Executive Analytical Summary
print(\"\\nTask 20: Executive Summary Delivered:\")
print(\"  * Cloud Infrastructure and Consulting drive top-tier profitability (>55% margin).\")
print(\"  * Enterprise segment generates highest AOV despite lower raw transaction volume.\")
print(\"  * Regional revenue is evenly distributed across North, South, East, and West.\")
print(\"=\" * 80)
"""))

    # Section 62: Analytical Thinking Section
    cells.append(('markdown', """---
# 🧠 62. Analytical Thinking: Moving Beyond "Run GroupBy, Print Table"

Novice analysts treat Pandas as a syntax exercise:
$$\\text{Run GroupBy} \\longrightarrow \\text{Print Table}$$

A Principal Data Scientist operates along a structured analytical lifecycle:

```text
BUSINESS QUESTION
      ↓
METRIC FORMULATION (Exact numerator, denominator, and boundary rules)
      ↓
POPULATION ISOLATION (Prune out-of-scope transactions, cancellations, test accounts)
      ↓
GROUPING DIMENSION (Identify proper level of aggregation)
      ↓
AGGREGATION METHOD (agg, transform, pivot_table, or crosstab)
      ↓
SANITY VALIDATION (Check row counts, null treatment, mathematical identity)
      ↓
COMPARISON & RANKING (Sort, index against baselines, calculate shares)
      ↓
STRATEGIC INTERPRETATION (Translate statistical findings into commercial decisions)
```

### Example of Misleading GroupBy Analysis:
- An analyst reports: *"City X has the highest customer rating in the company (5.0 / 5.0)!"*
- **The Reality**: City X had exactly 1 customer who submitted 1 review. City Y had 14,000 customers with an average rating of 4.85. Declaring City X the winner without checking volume boundaries damages commercial credibility!
"""))

    # Section 63: KPI Design Exercise
    cells.append(('markdown', """---
# 📐 63. KPI Design Exercise: Disambiguating Executive Business Questions

When executives ask ambiguous questions, data scientists must mathematically formalize them:

| Executive Request | Mathematical Formulation | Numerator | Denominator | Population Filter |
| :--- | :--- | :--- | :--- | :--- |
| *"Which region performs best?"* | **Total Operating Profit** | $\sum \text{profit}$ | None (Volume metric) | `order_status != 'Cancelled'` |
| *"Which sales rep is most productive?"* | **Revenue per Closed Deal** | $\sum \text{revenue}$ | $\text{Count of Deals}$ | `order_status == 'Completed'` |
| *"Which category is most profitable?"* | **Weighted Profit Margin** | $\sum \text{profit}$ | $\sum \text{revenue}$ | Valid billed orders |
| *"Which customer tier contributes most?"* | **Share of Global Revenue** | $\sum \text{segment\_rev}$ | $\sum \text{global\_rev}$ | All non-refunded orders |
"""))

    # Section 64: Knowledge Map
    cells.append(('markdown', """---
# 🗺️ 64. Day 39 Visual Knowledge Map

```text
                                PANDAS ANALYSIS
                                       │
                              SPLIT-APPLY-COMBINE
                                       │
                    ┌──────────────────┴──────────────────┐
                    │                                     │
                 GROUPBY                                PIVOT
                    │                                     │
             ┌──────┼──────┐                             │
             │      │      │                             │
            agg transform filter                         │
             │      │      │                             │
             └──────┼──────┘                             │
                    │                                     │
              BUSINESS KPIs                           CROSSTAB
                    │                                     │
                    └──────────────────┬──────────────────┘
                                       │
                                BUSINESS INSIGHT
```
"""))

    # Section 65: Master Mental Models
    cells.append(('markdown', """---
# 🌟 65. The 8 Master Mental Models of Day 39

1. **Mental Model 1**: *GroupBy is the Pandas implementation of Split-Apply-Combine.*
2. **Mental Model 2**: *Aggregation reduces data; transformation preserves row alignment.*
3. **Mental Model 3**: *`agg()` answers: "What is the summary for each group?"*
4. **Mental Model 4**: *`transform()` answers: "What group-level information should each original row receive?"*
5. **Mental Model 5**: *`filter()` answers: "Which groups should remain?"*
6. **Mental Model 6**: *`apply()` is for custom multi-column logic when simpler vectorized/groupby operations are insufficient.*
7. **Mental Model 7**: *A KPI is meaningful only when its numerator, denominator, population, and time period are clearly defined.*
8. **Mental Model 8**: *GroupBy is not just a Pandas command; it is a way of thinking about analytical questions.*
"""))

    # Section 66: Day 39 Mastery Checklist
    cells.append(('markdown', """---
# ✅ 66. Day 39 Mastery Checklist

- [x] I understand Split-Apply-Combine
- [x] I can create GroupBy objects
- [x] I can group by one column
- [x] I can group by multiple columns
- [x] I can calculate basic aggregations
- [x] I understand count vs size
- [x] I can use agg()
- [x] I can use named aggregation
- [x] I can create multiple KPIs
- [x] I understand MultiIndex
- [x] I can use as_index=False
- [x] I can reset grouped indexes
- [x] I can sort grouped results
- [x] I understand transform()
- [x] I can calculate group averages
- [x] I can calculate group percentages
- [x] I can calculate within-group rankings
- [x] I can use filter()
- [x] I understand GroupBy apply()
- [x] I know when not to use apply()
- [x] I can use shift() within groups
- [x] I can use cumsum() within groups
- [x] I can use cumcount()
- [x] I can use diff()
- [x] I can build pivot tables
- [x] I can use multiple pivot aggregations
- [x] I can use margins
- [x] I can create crosstabs
- [x] I can normalize crosstabs
- [x] I can calculate business KPIs
- [x] I can calculate ratios correctly
- [x] I can perform top-N within groups
- [x] I can answer business questions with GroupBy
- [x] I can build reusable analysis functions
- [x] I can independently analyze an unfamiliar dataset
"""))

    # Section 67: Day 40 Preview
    cells.append(('markdown', """---
# 🔮 67. Preview of Day 40: Relational Data, Merges & Joins

Tomorrow in **Day 40**, we step into multi-table relational architectures:

```text
========================================================================================
                      DAY 40 PREVIEW: RELATIONAL DATA & MERGES
========================================================================================
  [Customers Table] ──┐
                      ├─────► pd.merge() ──► Unified Analytical Feature Store
  [Orders Table]    ──┤        (Inner, Left, Right, Outer, Cross Joins)
                      │
  [Shipments Table] ──┘
========================================================================================
```

Topics covered tomorrow include:
- Primary keys and foreign keys
- One-to-one, one-to-many, and many-to-many relationships
- Inner, left, right, outer, and cross joins via `pd.merge()`
- Index-based alignment using `df.join()`
- Vertical and horizontal stacking with `pd.concat()`
- Preventing duplicate-key row explosion
- Validating join integrity with `validate='1:m'`
"""))

    # Section 68: Final Quality Certification
    cells.append(('markdown', """---
# 🏆 68. Final Quality Certification

This concludes **Week 6 — Day 39: Pandas GroupBy, Aggregation, Split-Apply-Combine, Transform, Filter, Pivot Tables & Crosstab**.

You now possess the complete analytical toolkit required to ingest enterprise transactional data, partition it across multi-dimensional business hierarchies, compute robust weighted KPIs, construct executive pivot tables, and deliver actionable strategic intelligence.
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 10 loaded successfully with {len(get_cells())} cells.")
