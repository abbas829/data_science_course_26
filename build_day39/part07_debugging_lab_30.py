"""
part07_debugging_lab_30.py - Week 6 Day 39
Section 53: Debugging Lab with 30 broken GroupBy, Aggregation, Transform, Filter,
Pivot Table & Crosstab programs. Each case includes Broken Code, Expected Behavior,
Root Cause Diagnosis, Correct Production Solution, and Pedagogical Takeaway.
"""

def get_cells():
    cells = []

    cells.append(('markdown', """---
# 🪲 53. GroupBy & Aggregation Debugging Lab (30 Broken Programs)

In production data engineering and commercial analytics, subtle GroupBy errors produce either hard runtime crashes or—far worse—silent statistical corruption that misleads executive decisions.

Below are **30 real-world broken programs** representing the most prevalent bugs encountered in industry.
Each case study is structured into:
1. **Broken Code**
2. **Expected Behavior**
3. **Root Cause Analysis**
4. **Correct Production Solution**
5. **Pedagogical Takeaway**
"""))

    debugging_cases = [
        (
            1, "Forgetting List Brackets for Multi-Column Grouping",
            "# Broken: df.groupby('region', 'customer_segment')['revenue'].sum()\n# Crashes with: TypeError or ValueError",
            "Group by both region and customer segment and sum revenue.",
            "df.groupby() interprets the second positional argument as `axis` (or `level`), not a second column name.",
            "correct_1 = df.groupby(['region', 'customer_segment'])['revenue'].sum()\nprint('Case 1 Fixed: Grouped by list of columns successfully.')",
            "Always pass multiple grouping dimensions inside a Python list `['col1', 'col2']`."
        ),
        (
            2, "Passing Single Brackets When Selecting Multiple Metrics",
            "# Broken: df.groupby('region')['revenue', 'profit'].sum()\n# In modern Pandas, raises KeyError or FutureWarnings",
            "Select and aggregate both revenue and profit across regions.",
            "Single brackets indexing with multiple comma-separated keys attempts tuple selection instead of a list of columns.",
            "correct_2 = df.groupby('region')[['revenue', 'profit']].sum()\nprint('Case 2 Fixed: Selected multiple metrics with double brackets [[]].')",
            "Always wrap multiple metric selections in double brackets `[['revenue', 'profit']]`."
        ),
        (
            3, "Confusing count() with size() on Nullable Columns",
            "# Broken: order_volume = df.groupby('region')['customer_rating'].count()\n# Silent bug: Under-reports total orders by omitting null reviews!",
            "Count total transactions processed in each region.",
            "customer_rating contains missing values (~12% nulls). .count() ignores NaNs, undercounting order volume.",
            "correct_3 = df.groupby('region').size()\nprint('Case 3 Fixed: Used .size() to capture all transactions regardless of nulls.')",
            "Use `.size()` for total row counts; reserve `.count()` strictly for non-null feature audits."
        ),
        (
            4, "The 'Average of Ratios' Statistical Flaw",
            "# Broken: bad_margin = df.assign(m=df['profit']/df['revenue']).groupby('region')['m'].mean() * 100\n# Unweighted average of margins distorts true financial performance!",
            "Calculate true blended regional profit margin.",
            "Averaging individual ratios weights a $10 transaction identically to a $100,000 enterprise transaction.",
            "g4 = df.groupby('region')\ncorrect_4 = (g4['profit'].sum() / g4['revenue'].sum() * 100).round(2)\nprint('Case 4 Fixed: True weighted ratio of sums computed.')",
            "Always compute the ratio of totals: sum(numerator) / sum(denominator)."
        ),
        (
            5, "Forgetting as_index=False when Pipelining to Plotting",
            "# Broken: res = df.groupby('region')['revenue'].sum()\n# res['region'] raises KeyError because 'region' is now the index, not a column!",
            "Export a flat DataFrame with 'region' and 'revenue' columns for Seaborn/Plotly plotting.",
            "Default GroupBy pushes the grouping keys into the DataFrame index.",
            "correct_5 = df.groupby('region', as_index=False)['revenue'].sum()\nprint('Case 5 Fixed: Columns are:', correct_5.columns.tolist())",
            "Use `as_index=False` or chain `.reset_index()` when building flat analytical tables."
        ),
        (
            6, "MultiIndex Column Flattening Failure",
            "# Broken: res = df.groupby('region').agg({'revenue': ['sum', 'mean']})\n# res['revenue_sum'] fails with KeyError because columns are tuples ('revenue', 'sum')!",
            "Access aggregated metrics directly using simple string names.",
            "Passing lists inside `.agg()` creates hierarchical 2-level MultiIndex column headers.",
            "res = df.groupby('region').agg({'revenue': ['sum', 'mean']})\nres.columns = ['_'.join(c) for c in res.columns]\ncorrect_6 = res.reset_index()\nprint('Case 6 Fixed: Flattened columns:', correct_6.columns.tolist())",
            "Either use Named Aggregation or flatten MultiIndex column tuples using `['_'.join(c) for c in df.columns]`."
        ),
        (
            7, "Transform Used with Function that Changes Shape",
            "# Broken: df.groupby('region')['revenue'].transform(lambda s: s.describe())\n# Raises ValueError: transform function must return a 1D array of length equal to group!",
            "Attach group-level mean back to each row.",
            "`.transform()` requires that the returned object matches the exact row count of the input group (or is a broadcastable scalar).",
            "correct_7 = df.groupby('region')['revenue'].transform('mean')\nprint('Case 7 Fixed: transform received scalar/compatible reduction.')",
            "Functions passed to `transform()` must return either a scalar or a Series of identical length."
        ),
        (
            8, "Using Aggregation Where Transform is Required",
            "# Broken: df['region_avg'] = df.groupby('region')['revenue'].mean()\n# Produces NaN values across the entire DataFrame due to index mismatch!",
            "Add a column to df showing each row's regional average revenue.",
            "`.mean()` produces 4 rows indexed by region. Assigning it directly to df (32,500 rows with integer index) causes unaligned index NaN filling.",
            "df['region_avg'] = df.groupby('region')['revenue'].transform('mean')\nprint('Case 8 Fixed: Correctly broadcasted using transform().')",
            "Never assign the output of an aggregation directly to the original DataFrame without `transform()`."
        ),
        (
            9, "Filter Lambda Returning a Series Instead of a Boolean Scalar",
            "# Broken: df.groupby('region').filter(lambda g: g['revenue'] > 1000)\n# Raises TypeError: filter function must return a single boolean True/False for the entire group!",
            "Retain only regions where total revenue exceeds $2,000,000.",
            "`g['revenue'] > 1000` returns a Series of booleans, not a single scalar truth value for the group.",
            "correct_9 = df.groupby('region').filter(lambda g: g['revenue'].sum() > 2_000_000)\nprint(f'Case 9 Fixed: Retained {len(correct_9):,} rows across qualifying regions.')",
            "The function passed to `.filter()` must return a single boolean `True` or `False` per group."
        ),
        (
            10, "Misusing apply() for a Simple Column Sum",
            "# Broken: df.groupby('region').apply(lambda g: g['revenue'].sum())\n# Inefficient Python loop and introduces deprecation warnings in Pandas 2.0+",
            "Sum revenue by region with optimal performance.",
            "Using `.apply()` for standard aggregations bypasses optimized Cython kernels, running 10x-50x slower.",
            "correct_10 = df.groupby('region')['revenue'].sum()\nprint('Case 10 Fixed: Vectorized C-level aggregation.')",
            "Always use built-in vector methods (`.sum()`, `.mean()`, `.agg()`) over generic `.apply()`."
        ),
        (
            11, "Named Aggregation Syntax Error (Dictionary Instead of Kwargs)",
            "# Broken: df.groupby('region').agg({'tot_rev': ('revenue', 'sum')})\n# Raises SpecificationError in Pandas",
            "Define clean output column names in .agg().",
            "Named aggregation uses keyword arguments (`tot_rev=('revenue', 'sum')`), not dictionary keys.",
            "correct_11 = df.groupby('region').agg(tot_rev=('revenue', 'sum'))\nprint('Case 11 Fixed: Named agg passed via keyword arguments.')",
            "In named aggregation, pass column names as keyword arguments: `new_col=('source_col', 'aggfunc')`."
        ),
        (
            12, "Sorting Multi-Column GroupBy on the Wrong Level",
            "# Broken: df.groupby(['region', 'city'])['revenue'].sum().sort_values()\n# Sorts globally across all cities, scrambling the regional hierarchy!",
            "Sort cities by revenue descending *within each individual region*.",
            "Calling `.sort_values()` on a MultiIndex Series sorts across the entire flattened series.",
            "res = df.groupby(['region', 'city'])['revenue'].sum().reset_index()\ncorrect_12 = res.sort_values(by=['region', 'revenue'], ascending=[True, False])\nprint('Case 12 Fixed: Cities sorted hierarchically within region.')",
            "Reset index before sorting or use multi-column sort keys `['region', 'revenue']`."
        ),
        (
            13, "Top-N Logic Bug: Using head() on Ungrouped Data",
            "# Broken: df.sort_values('revenue', ascending=False).head(3)\n# Extracts top 3 global transactions, NOT the top 3 within each region!",
            "Extract the top 3 highest revenue deals inside every region.",
            "A global `.head(3)` ignores regional partitions entirely.",
            "correct_13 = df.sort_values('revenue', ascending=False).groupby('region').head(3)\nprint(f'Case 13 Fixed: Extracted {len(correct_13)} rows (3 per region).')",
            "Always sort first, then call `.groupby('region').head(N)` to isolate top-N within each partition."
        ),
        (
            14, "Crosstab Normalization Confusion ('index' vs 'columns')",
            "# Broken: pd.crosstab(df['region'], df['customer_segment'], normalize='columns')\n# Analyst wanted regional customer mix, but columns sum to 100% instead of rows!",
            "Determine the breakdown of customer segments inside each region (rows sum to 100%).",
            "`normalize='columns'` calculates the geographic distribution of each segment, not the regional composition.",
            "correct_14 = pd.crosstab(df['region'], df['customer_segment'], normalize='index') * 100\nprint('Case 14 Fixed: Rows now sum to 100%:\\n', correct_14.round(1).head(2))",
            "Use `normalize='index'` when you want horizontal row totals to equal 100%."
        ),
        (
            15, "Pivot Table Missing fill_value Resulting in Unusable NaNs",
            "# Broken: pd.pivot_table(df, values='revenue', index='city', columns='product_category', aggfunc='sum')\n# Produces sparse table with NaN entries wherever no sales occurred",
            "Produce a clean numerical matrix suitable for reporting and financial math.",
            "By default, `pd.pivot_table` leaves combinations with zero transactions as NaN.",
            "correct_15 = pd.pivot_table(df, values='revenue', index='city', columns='product_category', aggfunc='sum', fill_value=0.0)\nprint('Case 15 Fixed: Zero-filled sparse pivot table.')",
            "Always set `fill_value=0.0` when aggregating additive volumes like revenue, units, or profit."
        ),
        (
            16, "Calculating Group Percentage with Global Sum Instead of Group Sum",
            "# Broken: df['share'] = df['revenue'] / df['revenue'].sum()\n# Calculates share of GLOBAL company revenue, not share of regional revenue!",
            "Calculate each transaction's percentage share of its own region's revenue.",
            "Dividing by `df['revenue'].sum()` uses the global scalar denominator.",
            "correct_16 = (df['revenue'] / df.groupby('region')['revenue'].transform('sum')) * 100\nprint('Case 16 Fixed: Share of regional revenue calculated.')",
            "Use `transform('sum')` on the grouping column to supply group-specific denominators."
        ),
        (
            17, "Sequential Shift Across Group Boundaries",
            "# Broken: df['prev_date'] = df.sort_values('date')['date'].shift(1)\n# Shifts dates globally across unrelated customers!",
            "Calculate days elapsed between orders for the same individual customer.",
            "Global `.shift()` leaks transactions from Customer A into Customer B's row.",
            "df_s = df.sort_values(['customer_id', 'date'])\ncorrect_17 = df_s.groupby('customer_id')['date'].shift(1)\nprint('Case 17 Fixed: Shift strictly contained within customer history.')",
            "Always partition sequential operations using `df.groupby('entity_id')['col'].shift()`."
        ),
        (
            18, "Cumulative Sum Across Unsorted Dates",
            "# Broken: df['running_sales'] = df.groupby('salesperson')['revenue'].cumsum()\n# Adds transactions in arbitrary physical order rather than chronological sequence!",
            "Compute chronological running sales for each sales rep.",
            "`.cumsum()` accumulates in DataFrame index order. If the table is not chronologically sorted, the running total is invalid.",
            "df_sorted = df.sort_values(['salesperson', 'date'])\ncorrect_18 = df_sorted.groupby('salesperson')['revenue'].cumsum()\nprint('Case 18 Fixed: Running total accumulated chronologically.')",
            "Always sort by the temporal column prior to calculating running window statistics."
        ),
        (
            19, "Modifying Slices from get_group Without Copying",
            "# Broken: sub = df.groupby('region').get_group('North'); sub['flag'] = True\n# Triggers SettingWithCopyWarning!",
            "Extract a regional subset and engineer new features on it safely.",
            "`.get_group()` returns a view of the underlying DataFrame slice.",
            "sub = df.groupby('region').get_group('North').copy()\nsub['flag'] = True\nprint('Case 19 Fixed: Created independent copy before mutating.')",
            "Always append `.copy()` when extracting a group view for subsequent column modifications."
        ),
        (
            20, "String Function in GroupBy Aggregation Failing on Non-String Dtypes",
            "# Broken: df.groupby('region')['revenue'].agg(lambda s: s.str.upper())\n# Raises AttributeError: Can only use .str accessor with string values!",
            "Aggregate categorical text attributes across groups.",
            "Applying string accessors `.str` to numeric measures (`revenue` is float64) causes immediate failure.",
            "correct_20 = df.groupby('region')['product_category'].agg(lambda s: ', '.join(s.unique()[:2]))\nprint('Case 20 Fixed: String aggregation applied to text column.')",
            "Ensure targeted columns have appropriate data types before applying specialized accessors."
        ),
        (
            21, "Loss of Categorical Categories in GroupBy Output",
            "# Broken: df.groupby('category', observed=False).sum()\n# In older Pandas, included unobserved empty categories unexpectedly; in Pandas 2.1+, defaults changed",
            "Explicitly control whether empty categorical levels appear in grouped results.",
            "When grouping on categorical data types with unused categories, omitting `observed=True/False` can introduce silent unexpected rows.",
            "correct_21 = df.groupby('region', observed=True)['revenue'].sum()\nprint('Case 21 Fixed: Explicit observed=True passed.')",
            "Always explicitly set `observed=True` or `observed=False` when grouping on `CategoricalDtype` columns."
        ),
        (
            22, "Rank Method Collision with Tied Values",
            "# Broken: df.groupby('region')['revenue'].rank()\n# Defaults to method='average', producing floating-point ranks like 1.5, 2.5!",
            "Produce strict discrete integer leaderboards.",
            "The default ranking method averages ranks of tied values.",
            "correct_22 = df.groupby('region')['revenue'].rank(method='min', ascending=False).astype(int)\nprint('Case 22 Fixed: Integer ranks generated using method=\"min\".')",
            "Specify `method='min'`, `'dense'`, or `'first'` to control how tied values are assigned integer ranks."
        ),
        (
            23, "Filtering Groups on Row Level Condition (Using filter() Instead of Query)",
            "# Broken: df.groupby('region').filter(lambda g: (g['order_status'] == 'Completed').all())\n# Drops every region completely because every region has at least one cancelled order!",
            "Exclude cancelled orders and then analyze regional completed sales.",
            "Analyst used group-level `.filter()` when they needed row-level boolean filtering.",
            "correct_23 = df[df['order_status'] == 'Completed'].groupby('region')['revenue'].sum()\nprint('Case 23 Fixed: Row filtering applied before grouping.')",
            "Filter rows before grouping when removing individual defects; filter groups when evaluating aggregate criteria."
        ),
        (
            24, "Pivot Table Index Name Overwrite Conflict",
            "# Broken: pt = pd.pivot_table(df, values='revenue', index='region', columns='product_category')\n# pt.reset_index().rename(columns={'region': 'region_name'})\n# Confusing column hierarchy due to index name persistence",
            "Flatten pivot table into standard relational table with clean column names.",
            "Pivot tables retain dimension names in `pt.columns.name` and `pt.index.name`.",
            "pt = pd.pivot_table(df, values='revenue', index='region', columns='product_category', aggfunc='sum')\npt.columns.name = None\ncorrect_24 = pt.reset_index()\nprint('Case 24 Fixed: Reset index with columns.name removed.')",
            "Set `pt.columns.name = None` before calling `.reset_index()` to strip pivot metadata."
        ),
        (
            25, "GroupBy apply() Deprecation: include_groups=False Warning",
            "# Broken in Pandas 2.2+: df.groupby('region').apply(lambda g: g['revenue'].sum())\n# Emits DeprecationWarning regarding grouping columns being included in apply",
            "Write forward-compatible GroupBy apply functions in modern Pandas 2.2+.",
            "Pandas 2.2+ deprecates automatically including grouping columns in `.apply()` when operating on DataFrames.",
            "correct_25 = df.groupby('region').apply(lambda g: g['revenue'].sum(), include_groups=False)\nprint('Case 25 Fixed: include_groups=False explicitly specified.')",
            "Always include `include_groups=False` when calling `.apply()` on DataFrameGroupBy in modern Pandas."
        ),
        (
            26, "Aggregating Boolean Columns without Explicit Conversion",
            "# Broken: df.groupby('region')['order_status'].mean()\n# Raises DataError: No numeric types to aggregate on string column!",
            "Calculate the completion rate of orders per region.",
            "order_status is a text column; calling `.mean()` directly on strings fails.",
            "correct_26 = df.groupby('region')['order_status'].agg(lambda s: (s == 'Completed').mean() * 100)\nprint('Case 26 Fixed: Boolean condition converted to completion percentage.')",
            "Convert categorical text to boolean expressions `(s == 'Target')` before calculating means."
        ),
        (
            27, "Diff() on Grouped Data Without Timestamp Ordering",
            "# Broken: df.groupby('customer_id')['revenue'].diff()\n# Compares transactions in arbitrary table order rather than chronological sequence!",
            "Calculate spending change between consecutive purchases.",
            "`.diff()` operates sequentially on the current physical row ordering.",
            "df_s27 = df.sort_values(['customer_id', 'date'])\ncorrect_27 = df_s27.groupby('customer_id')['revenue'].diff()\nprint('Case 27 Fixed: Temporal ordering established prior to diff().')",
            "Always enforce chronological sort order prior to sequential lag/lead/difference calculations."
        ),
        (
            28, "Forgetting Margins in Pivot Tables Leading to Manual Summation",
            "# Broken: pt = pd.pivot_table(df, values='revenue', index='region', columns='product_category', aggfunc='sum')\n# pt['Total'] = pt.sum(axis=1) # Manual error-prone marginal math!",
            "Include row and column grand totals in pivot tables.",
            "Manually appending row/column totals risks incorrect weighting or double-counting.",
            "correct_28 = pd.pivot_table(df, values='revenue', index='region', columns='product_category', aggfunc='sum', margins=True, margins_name='Grand Total')\nprint('Case 28 Fixed: Native margins parameter utilized.')",
            "Use `margins=True` and `margins_name='Grand Total'` for native, error-free subtotals."
        ),
        (
            29, "Using sum() on ID Columns Producing Nonsensical Numbers",
            "# Broken: df.groupby('region')['customer_id'].sum()\n# In older Pandas, concatenates strings into giant unreadable text; in modern Pandas, raises TypeError",
            "Count customer volume per region.",
            "customer_id is an identifier, not an additive financial measure.",
            "correct_29 = df.groupby('region')['customer_id'].nunique()\nprint('Case 29 Fixed: Counted unique customer IDs with nunique().')",
            "Always match aggregation functions to column roles: sum numerical measures, nunique identifiers."
        ),
        (
            30, "Resetting Index on a GroupBy Object Without Calling an Aggregation",
            "# Broken: df.groupby('region').reset_index()\n# Raises AttributeError: 'DataFrameGroupBy' object has no attribute 'reset_index'!",
            "Obtain a flat grouped table.",
            "A GroupBy object is lazy; you must apply an aggregation or transformation before calling `.reset_index()`.",
            "correct_30 = df.groupby('region')['revenue'].sum().reset_index()\nprint('Case 30 Fixed: Aggregation applied before resetting index.')",
            "Remember the pipeline sequence: `Split (groupby) -> Apply (sum/agg) -> Combine/Format (reset_index)`."
        )
    ]

    for num, title, broken, exp, cause, fix, takeaway in debugging_cases:
        cells.append(('markdown', f"""---
### 🐞 Debugging Case {num}: {title}

**1. Broken Code**:
```python
{broken}
```
**2. Expected Behavior**: {exp}
**3. Root Cause Analysis**: {cause}
"""))
        cells.append(('code', f"# Debugging Case {num} Production Fix\n{fix}"))
        cells.append(('markdown', f"""**4. Pedagogical Takeaway**: {takeaway}
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 07 loaded successfully with {len(get_cells())} cells.")
