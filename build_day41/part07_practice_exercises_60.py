"""
part07_practice_exercises_60.py - Week 6 Day 41
Section 46: 60 Original Practice Exercises
Categories:
- Advanced Indexing: 8 Exercises (1-8)
- MultiIndex: 12 Exercises (9-20)
- Wide/Long Reshaping: 12 Exercises (21-32)
- Melt/Pivot: 10 Exercises (33-42)
- Stack/Unstack: 8 Exercises (43-50)
- Explode: 5 Exercises (51-55)
- Method Chaining/Pipe: 5 Exercises (56-60)
"""

def get_cells():
    cells = []

    # Section Header
    cells.append(('markdown', """---

# 🏋️ 46. 60 New Practice Exercises

This section delivers **60 original, rigorous exercises** designed to cement your mastery across every dimension of Day 41.
Every exercise includes:
* **Objective & Problem Statement**
* **Starter Code & Dataset**
* **Strategic Hint**
* **Expected Output**
* **Complete Tested Solution**
* **Deep Architectural Explanation & Professional Insight**

Difficulty systematically progresses from **Beginner Advanced** $\\rightarrow$ **Intermediate** $\\rightarrow$ **Advanced** $\\rightarrow$ **Expert**."""))

    # ADVANCED INDEXING (Exercises 1-8)
    cells.append(('markdown', """## 🏷️ Category 1: Advanced Indexing (Exercises 1–8)"""))

    # Ex 1
    cells.append(('markdown', """### Exercise 1: Preserving vs Discarding Index on Reset
* **Difficulty**: Beginner Advanced
* **Objective**: Understand `drop=False` vs `drop=True` in `reset_index()`.
* **Problem**: Given a DataFrame of server latency logs indexed by `server_id`, produce two versions: (A) restore `server_id` as an ordinary column, and (B) discard `server_id` entirely, resetting to a clean RangeIndex.
* **Hint**: Use `df.reset_index()` with and without `drop=True`.
* **Expected Output**: Two DataFrames, one with 2 columns, one with 1 column."""))

    cells.append(('code', """# Exercise 1 Solution
server_logs = pd.DataFrame(
    {'latency_ms': [42.1, 88.5, 23.4]},
    index=pd.Index(['SRV_A', 'SRV_B', 'SRV_C'], name='server_id')
)

# Solution A: Restored
df_restored = server_logs.reset_index(drop=False)
# Solution B: Dropped
df_dropped = server_logs.reset_index(drop=True)

print("Ex 1 - Restored Index to Column:")
display(df_restored)
print("\\nEx 1 - Discarded Index:")
display(df_dropped)
"""))

    cells.append(('markdown', """* **Explanation**: `drop=False` moves the index labels into the table body, preserving the identifier. `drop=True` deletes the index coordinate completely.
* **Professional Insight**: In automated ETL pipelines, failing to pass `drop=True` after filtering often creates unwanted residual columns named `index` or `level_0`."""))

    # Ex 2
    cells.append(('markdown', """### Exercise 2: Enforcing Primary Key Uniqueness with `verify_integrity`
* **Difficulty**: Beginner Advanced
* **Objective**: Trap duplicate primary keys during `set_index`.
* **Problem**: Attempt to set `user_id` as index on a dataset containing an accidental duplicate, using `verify_integrity=True`. Catch the error, log it, and dedup the data to succeed.
* **Hint**: Wrap `set_index` in `try/except ValueError`, then use `drop_duplicates(subset=['user_id'])`.
* **Expected Output**: Caught ValueError message, followed by successful DataFrame with unique index."""))

    cells.append(('code', """# Exercise 2 Solution
user_events = pd.DataFrame({
    'user_id': ['U101', 'U102', 'U101', 'U103'],
    'event': ['login', 'click', 'logout', 'view']
})

try:
    bad_idx = user_events.set_index('user_id', verify_integrity=True)
except ValueError as err:
    print(f"Ex 2 - Successfully Trapped Duplicate Key: {err}")

# Remediation
clean_users = user_events.drop_duplicates(subset=['user_id'], keep='last').set_index('user_id', verify_integrity=True)
print("\\nEx 2 - Remediated Unique Index:")
display(clean_users)
"""))

    cells.append(('markdown', """* **Explanation**: `verify_integrity=True` validates that the proposed index has no duplicates, running an $O(N)$ hash-check.
* **Professional Insight**: Never assume upstream data contains unique IDs. Setting `verify_integrity=True` prevents silent downstream join corruption."""))

    # Ex 3
    cells.append(('markdown', """### Exercise 3: Label Slicing vs Positional Slicing Endpoints
* **Difficulty**: Intermediate
* **Objective**: Demonstrate that `.loc` slice endpoint is inclusive while `.iloc` is exclusive.
* **Problem**: Slice rows from `'gamma'` to `'epsilon'` using `.loc`, and slice the equivalent rows using integer offsets via `.iloc`.
* **Hint**: `.loc['gamma':'epsilon']` includes `'epsilon'`. Check integer positions for `.iloc`.
* **Expected Output**: Both slices return identical rows."""))

    cells.append(('code', """# Exercise 3 Solution
greek_df = pd.DataFrame(
    {'value': [10, 20, 30, 40, 50]},
    index=['alpha', 'beta', 'gamma', 'delta', 'epsilon']
)

slice_loc = greek_df.loc['gamma':'epsilon']
slice_iloc = greek_df.iloc[2:5]  # Index 2, 3, 4 (5 is excluded)

assert slice_loc.equals(slice_iloc)
print("Ex 3 - Slices Match Exactly:")
display(slice_loc)
"""))

    cells.append(('markdown', """* **Explanation**: Label-based slices include the endpoint because string ranges have no inherent "next value". Positional offsets follow standard Python zero-indexed half-open intervals $[start, stop)$.
* **Professional Insight**: Off-by-one errors in data pipelines frequently trace back to confusing `.loc` and `.iloc` endpoint behavior."""))

    # Ex 4
    cells.append(('markdown', """### Exercise 4: Boolean Masking with Column Projection in `.loc`
* **Difficulty**: Intermediate
* **Objective**: Execute single-pass boolean filtering and column projection.
* **Problem**: From a transaction table, select only rows where `amount > 500` and `status == 'settled'`, returning only `merchant` and `amount`.
* **Hint**: Use `df.loc[mask, ['col1', 'col2']]`.
* **Expected Output**: Filtered DataFrame with 2 columns."""))

    cells.append(('code', """# Exercise 4 Solution
tx_df = pd.DataFrame({
    'merchant': ['Amazon', 'Uber', 'Apple', 'Walmart', 'Stripe'],
    'amount': [650.0, 45.0, 1200.0, 320.0, 780.0],
    'status': ['settled', 'pending', 'settled', 'settled', 'settled']
})

filtered_tx = tx_df.loc[
    (tx_df['amount'] > 500) & (tx_df['status'] == 'settled'),
    ['merchant', 'amount']
]
print("Ex 4 - Filtered Transactions:")
display(filtered_tx)
"""))

    cells.append(('markdown', """* **Explanation**: `.loc[mask, cols]` performs row selection and column projection in a single step without creating intermediate copies or triggering `SettingWithCopyWarning`.
* **Professional Insight**: Avoid chained indexing like `df[df['amount'] > 500]['merchant']`; always use `.loc`."""))

    # Ex 5
    cells.append(('markdown', """### Exercise 5: Re-Indexing Against a Master Calendar with Imputation
* **Difficulty**: Intermediate
* **Objective**: Use `.reindex()` to align timeseries data to a complete date range.
* **Problem**: Given daily store sales missing some weekdays, reindex against a 7-day calendar and fill missing days with `0.0`.
* **Hint**: `df.reindex(full_date_range, fill_value=0.0)`.
* **Expected Output**: DataFrame with exactly 7 rows."""))

    cells.append(('code', """# Exercise 5 Solution
dates = pd.to_datetime(['2025-03-01', '2025-03-02', '2025-03-05', '2025-03-07'])
sales_series = pd.Series([1200.0, 950.0, 1100.0, 1400.0], index=dates, name='daily_sales')

master_calendar = pd.date_range('2025-03-01', '2025-03-07', freq='D')
complete_sales = sales_series.reindex(master_calendar, fill_value=0.0)

print("Ex 5 - Master Calendar Re-Indexed Sales:")
print(complete_sales)
"""))

    cells.append(('markdown', """* **Explanation**: `reindex()` conforms a Series or DataFrame to a new target index. Missing keys receive `fill_value`.
* **Professional Insight**: Reindexing is essential when training ARIMA or LSTM timeseries models that require strictly regular temporal intervals."""))

    # Ex 6
    cells.append(('markdown', """### Exercise 6: Safe Series Arithmetic Alignment
* **Difficulty**: Advanced
* **Objective**: Guard against accidental `NaN` creation when subtracting Series with mismatched indexes.
* **Problem**: Subtract monthly return units from sales units, ensuring items with zero returns don't become `NaN`.
* **Hint**: Use `sales.sub(returns, fill_value=0)`.
* **Expected Output**: Net units for all 4 items."""))

    cells.append(('code', """# Exercise 6 Solution
sold = pd.Series([100, 200, 150, 80], index=['P1', 'P2', 'P3', 'P4'])
returned = pd.Series([5, 12], index=['P1', 'P3'])  # P2 and P4 had zero returns

# Bad way: sold - returned -> P2 and P4 become NaN
# Safe way:
net_units = sold.sub(returned, fill_value=0).astype(int)
print("Ex 6 - Net Units Sold:")
print(net_units)
"""))

    cells.append(('markdown', """* **Explanation**: Direct operator `-` yields `NaN` when a label is missing in one operand. The method `.sub(fill_value=0)` substitutes 0 before subtraction.
* **Professional Insight**: Arithmetic alignment is one of Pandas' greatest strengths, but unhandled missing labels can silently poison your revenue calculations."""))

    # Ex 7
    cells.append(('markdown', """### Exercise 7: In-Place Conditional Mutation with `.loc`
* **Difficulty**: Advanced
* **Objective**: Modify specific cells in-place based on a boolean mask.
* **Problem**: Apply a 10% loyalty discount to customers with `vip == True` in the `price` column.
* **Hint**: `df.loc[df['vip'], 'price'] *= 0.90`.
* **Expected Output**: Modified DataFrame with discounted VIP prices."""))

    cells.append(('code', """# Exercise 7 Solution
pricing_df = pd.DataFrame({
    'customer': ['Alice', 'Bob', 'Charlie', 'Dana'],
    'vip': [True, False, True, False],
    'price': [100.0, 50.0, 200.0, 80.0]
})

pricing_df.loc[pricing_df['vip'], 'price'] = (pricing_df.loc[pricing_df['vip'], 'price'] * 0.90).round(2)
print("Ex 7 - Loyalty Discount Applied:")
display(pricing_df)
"""))

    cells.append(('markdown', """* **Explanation**: `.loc[mask, 'col'] = val` mutates only the targeted slice in place without generating copies or warnings.
* **Professional Insight**: This is the idiomatic Pandas equivalent of SQL's `UPDATE tbl SET price = price * 0.9 WHERE vip = TRUE`."""))

    # Ex 8
    cells.append(('markdown', """### Exercise 8: Multi-Column Indexing with Preservation
* **Difficulty**: Advanced
* **Objective**: Set a multi-column index while preserving one of the columns in the DataFrame body.
* **Problem**: Set `['region', 'city']` as index, but keep `city` available as an ordinary column.
* **Hint**: `df.set_index(['region', 'city'], drop=False)`.
* **Expected Output**: DataFrame with MultiIndex where `city` is also a column."""))

    cells.append(('code', """# Exercise 8 Solution
geo_df = pd.DataFrame({
    'region': ['East', 'East', 'West'],
    'city': ['Boston', 'New York', 'Seattle'],
    'headcount': [45, 120, 80]
})

indexed_geo = geo_df.set_index(['region', 'city'], drop=False)
print("Ex 8 - MultiIndex with Preserved Column:")
display(indexed_geo)
print("Columns present:", list(indexed_geo.columns))
"""))

    cells.append(('markdown', """* **Explanation**: Passing `drop=False` prevents `set_index` from removing the key columns from the table body.
* **Professional Insight**: Useful when downstream code expects a column to be present in `.columns` for plotting while upstream code relies on fast index lookups."""))

    # MULTIINDEX (Exercises 9-20)
    cells.append(('markdown', """## 🏛️ Category 2: MultiIndex (Exercises 9–20)"""))

    # Ex 9
    cells.append(('markdown', """### Exercise 9: Constructing MultiIndex via `from_tuples`
* **Difficulty**: Beginner Advanced
* **Objective**: Programmatically build a MultiIndex from tuple pairs.
* **Problem**: Build a 2-level index from pairs of `(fiscal_year, quarter)` and create a Series of corporate revenue.
* **Hint**: `pd.MultiIndex.from_tuples(tuples, names=['year', 'quarter'])`.
* **Expected Output**: MultiIndex Series with 4 quarters."""))

    cells.append(('code', """# Exercise 9 Solution
fy_tuples = [('FY24', 'Q3'), ('FY24', 'Q4'), ('FY25', 'Q1'), ('FY25', 'Q2')]
multi_idx = pd.MultiIndex.from_tuples(fy_tuples, names=['fiscal_year', 'quarter'])
rev_series = pd.Series([4.5, 5.2, 4.8, 5.5], index=multi_idx, name='revenue_m')

print("Ex 9 - MultiIndex from Tuples:")
print(rev_series)
"""))

    cells.append(('markdown', """* **Explanation**: `from_tuples` translates Python tuple pairs into multi-level index structures.
* **Professional Insight**: Ideal for parsing logged data where composite coordinate keys are stored as tuples."""))

    # Ex 10
    cells.append(('markdown', """### Exercise 10: Cartesian MultiIndex via `from_product`
* **Difficulty**: Beginner Advanced
* **Objective**: Generate a complete balanced grid of experimental parameters.
* **Problem**: Construct a MultiIndex crossing 3 learning rates (`[0.01, 0.05, 0.1]`) with 2 batch sizes (`[32, 64]`).
* **Hint**: `pd.MultiIndex.from_product([lrs, batch_sizes], names=['lr', 'batch_size'])`.
* **Expected Output**: MultiIndex of length 6."""))

    cells.append(('code', """# Exercise 10 Solution
lrs = [0.01, 0.05, 0.1]
batch_sizes = [32, 64]
grid_idx = pd.MultiIndex.from_product([lrs, batch_sizes], names=['learning_rate', 'batch_size'])

experiment_df = pd.DataFrame(
    {'val_accuracy': [0.85, 0.88, 0.91, 0.89, 0.87, 0.90]},
    index=grid_idx
)
print("Ex 10 - Cartesian Product Experiment Grid:")
display(experiment_df)
"""))

    cells.append(('markdown', """* **Explanation**: `from_product` computes the Cartesian product across multiple lists.
* **Professional Insight**: Essential for hyperparameter tuning grids, pricing elasticity matrices, and balanced simulations."""))

    # Ex 11
    cells.append(('markdown', """### Exercise 11: Inspecting Levels, Names, and Codes
* **Difficulty**: Intermediate
* **Objective**: Understand MultiIndex internal representation.
* **Problem**: Extract and print the `.names`, `.levels`, and `.codes` of `experiment_df.index`.
* **Hint**: Access `df.index.names`, `df.index.levels`, `df.index.codes`.
* **Expected Output**: Names list, frozen level values, and integer code arrays."""))

    cells.append(('code', """# Exercise 11 Solution
idx = experiment_df.index
print(f"Ex 11 - Index Names : {idx.names}")
print(f"Ex 11 - Index Levels: {idx.levels}")
print(f"Ex 11 - Index Codes : {idx.codes}")
"""))

    cells.append(('markdown', """* **Explanation**: `levels` stores the unique category values once; `codes` maps each row position to the corresponding level index using compact integer arrays.
* **Professional Insight**: This integer code architecture allows Pandas MultiIndexes to consume up to 80% less memory than storing duplicate string objects."""))

    # Ex 12
    cells.append(('markdown', """### Exercise 12: Slicing Outer Level with `.loc`
* **Difficulty**: Intermediate
* **Objective**: Select rows matching an outer index key.
* **Problem**: From `experiment_df`, select all records where `learning_rate == 0.05`.
* **Hint**: `df.loc[0.05]`.
* **Expected Output**: DataFrame with 2 rows indexed by `batch_size`."""))

    cells.append(('code', """# Exercise 12 Solution
sub_df = experiment_df.loc[0.05]
print("Ex 12 - Outer Level Slice (lr=0.05):")
display(sub_df)
"""))

    cells.append(('markdown', """* **Explanation**: Indexing with a scalar on Level 0 drops Level 0 and returns rows indexed by remaining levels.
* **Professional Insight**: Quick way to drill down into a specific regional or temporal cohort."""))

    # Ex 13
    cells.append(('markdown', """### Exercise 13: Slicing Inner Levels with `pd.IndexSlice`
* **Difficulty**: Intermediate
* **Objective**: Slice an inner index level across all outer levels.
* **Problem**: From `experiment_df`, select all records where `batch_size == 64` across all learning rates.
* **Hint**: `idx = pd.IndexSlice; df.loc[idx[:, 64], :]`.
* **Expected Output**: 3 rows with batch_size 64."""))

    cells.append(('code', """# Exercise 13 Solution
idx = pd.IndexSlice
batch_64_records = experiment_df.loc[idx[:, 64], :]

print("Ex 13 - Inner Level Slice (batch_size=64):")
display(batch_64_records)
"""))

    cells.append(('markdown', """* **Explanation**: `pd.IndexSlice` allows `:` wildcards for outer levels while filtering inner levels.
* **Professional Insight**: `IndexSlice` is the standard way to perform multi-dimensional coordinate slicing in Pandas."""))

    # Ex 14
    cells.append(('markdown', """### Exercise 14: Cross-Section Selection with `xs()`
* **Difficulty**: Intermediate
* **Objective**: Extract an inner level slice using `.xs()` with `drop_level=True`.
* **Problem**: Extract `batch_size == 32` from `experiment_df` using `.xs()`.
* **Hint**: `df.xs(32, level='batch_size', drop_level=True)`.
* **Expected Output**: DataFrame indexed only by `learning_rate`."""))

    cells.append(('code', """# Exercise 14 Solution
xs_result = experiment_df.xs(32, level='batch_size', drop_level=True)
print("Ex 14 - Cross-Section with drop_level=True:")
display(xs_result)
"""))

    cells.append(('markdown', """* **Explanation**: `.xs()` cleanly extracts values from an arbitrary level without needing explicit wildcards.
* **Professional Insight**: `.xs()` is significantly more readable than `pd.IndexSlice` for single-level filtering."""))

    # Ex 15
    cells.append(('markdown', """### Exercise 15: Cross-Section Preserving Hierarchy
* **Difficulty**: Advanced
* **Objective**: Use `.xs()` with `drop_level=False`.
* **Problem**: Extract `batch_size == 32` while retaining the full 2-level MultiIndex.
* **Hint**: `drop_level=False`.
* **Expected Output**: DataFrame with both `learning_rate` and `batch_size` in the index."""))

    cells.append(('code', """# Exercise 15 Solution
xs_retained = experiment_df.xs(32, level='batch_size', drop_level=False)
print("Ex 15 - Cross-Section with drop_level=False:")
display(xs_retained)
print(f"Index names retained: {xs_retained.index.names}")
"""))

    cells.append(('markdown', """* **Explanation**: `drop_level=False` preserves the dimensional schema for downstream joins.
* **Professional Insight**: Crucial when concatenating cross-sections back together."""))

    # Ex 16
    cells.append(('markdown', """### Exercise 16: Sorting Specific Index Level to Enable Slicing
* **Difficulty**: Advanced
* **Objective**: Lexicographically sort a MultiIndex to prevent slice warnings.
* **Problem**: Create an unsorted MultiIndex DataFrame, verify sorting is false, and sort it by level 0 and 1.
* **Hint**: `df.sort_index(level=['dept', 'emp'])`.
* **Expected Output**: Sorted monotonic index."""))

    cells.append(('code', """# Exercise 16 Solution
unsorted_df = pd.DataFrame(
    {'salary': [90, 110, 80, 95]},
    index=pd.MultiIndex.from_tuples([('Sales', 'Zara'), ('IT', 'Bob'), ('Sales', 'Adam'), ('IT', 'Alice')],
                                   names=['dept', 'emp'])
)
print("Before sort monotonic:", unsorted_df.index.is_monotonic_increasing)

sorted_emp = unsorted_df.sort_index()
print("After sort monotonic :", sorted_emp.index.is_monotonic_increasing)
display(sorted_emp)
"""))

    cells.append(('markdown', """* **Explanation**: `sort_index()` sorts lexicographically across levels.
* **Professional Insight**: Unsorted MultiIndexes trigger performance penalties or failure during range slices."""))

    # Ex 17
    cells.append(('markdown', """### Exercise 17: Swapping Index Levels with `swaplevel()`
* **Difficulty**: Advanced
* **Objective**: Reorder hierarchy levels.
* **Problem**: Swap the levels of `sorted_emp` so that `emp` is Level 0 and `dept` is Level 1.
* **Hint**: `df.swaplevel(0, 1).sort_index()`.
* **Expected Output**: MultiIndex with `emp` as outer level."""))

    cells.append(('code', """# Exercise 17 Solution
swapped_df = sorted_emp.swaplevel('dept', 'emp').sort_index()
print("Ex 17 - Swapped Index Levels:")
display(swapped_df)
"""))

    cells.append(('markdown', """* **Explanation**: `swaplevel()` exchanges two levels without changing row data.
* **Professional Insight**: Helpful when you need to group or slice by a dimension that was originally placed at an inner depth."""))

    # Ex 18
    cells.append(('markdown', """### Exercise 18: Aggregating Across an Index Level
* **Difficulty**: Advanced
* **Objective**: Aggregate directly on a MultiIndex level.
* **Problem**: Compute the total salary per department from `sorted_emp` using `groupby(level='dept')`.
* **Hint**: `df.groupby(level='dept').sum()`.
* **Expected Output**: Single-level DataFrame aggregated by department."""))

    cells.append(('code', """# Exercise 18 Solution
dept_totals = sorted_emp.groupby(level='dept').sum()
print("Ex 18 - Aggregated by Index Level 'dept':")
display(dept_totals)
"""))

    cells.append(('markdown', """* **Explanation**: `groupby(level='...')` operates directly on index levels without needing `reset_index`.
* **Professional Insight**: Clean and fast way to collapse hierarchy levels."""))

    # Ex 19
    cells.append(('markdown', """### Exercise 19: Generating MultiIndex Columns
* **Difficulty**: Expert
* **Objective**: Produce and navigate a multi-level column DataFrame.
* **Problem**: Given a sales table, compute sum and mean of revenue, and count of transactions, grouped by store.
* **Hint**: `df.groupby('store').agg({'revenue': ['sum', 'mean'], 'tx_id': 'count'})`.
* **Expected Output**: DataFrame with MultiIndex columns."""))

    cells.append(('code', """# Exercise 19 Solution
store_tx = pd.DataFrame({
    'store': ['S1', 'S1', 'S2', 'S2', 'S1'],
    'revenue': [100.0, 150.0, 200.0, 300.0, 50.0],
    'tx_id': [1, 2, 3, 4, 5]
})

multi_col = store_tx.groupby('store').agg({
    'revenue': ['sum', 'mean'],
    'tx_id': 'count'
})
print("Ex 19 - MultiIndex Columns:")
display(multi_col)
print("Column tuples:", list(multi_col.columns))
"""))

    cells.append(('markdown', """* **Explanation**: Multi-metric aggregations create tuples for column names.
* **Professional Insight**: MultiIndex columns are great for interactive display, but problematic for file export."""))

    # Ex 20
    cells.append(('markdown', """### Exercise 20: Safe MultiIndex Column Flattening
* **Difficulty**: Expert
* **Objective**: Flatten MultiIndex columns into snake_case strings.
* **Problem**: Flatten `multi_col.columns` into clean names like `revenue_sum`, `revenue_mean`, `tx_id_count`.
* **Hint**: `['_'.join(c).strip() for c in df.columns]`.
* **Expected Output**: Flat columns DataFrame."""))

    cells.append(('code', """# Exercise 20 Solution
flat_col_df = multi_col.copy()
flat_col_df.columns = ['_'.join(col).strip() for col in flat_col_df.columns]
flat_col_df = flat_col_df.reset_index()

print("Ex 20 - Safely Flattened Columns:")
display(flat_col_df)
print("New columns:", list(flat_col_df.columns))
"""))

    cells.append(('markdown', """* **Explanation**: Joining tuple elements with `_` creates single-level string identifiers compatible with SQL and Parquet.
* **Professional Insight**: Standard step before writing aggregated datasets to Snowflake or feature stores."""))

    # WIDE/LONG RESHAPING (Exercises 21-32)
    cells.append(('markdown', """## ↔️ Category 3: Wide/Long Reshaping (Exercises 21–32)"""))

    # Ex 21
    cells.append(('markdown', """### Exercise 21: Classifying Wide vs Long Data
* **Difficulty**: Beginner Advanced
* **Objective**: Distinguish wide from long structure programmatically.
* **Problem**: Given a wide table of product sales across Q1-Q4, verify its dimensions, then melt it and compare shapes.
* **Hint**: Wide has quarters as columns; long has a `quarter` column.
* **Expected Output**: Comparison of row and column counts."""))

    cells.append(('code', """# Exercise 21 Solution
wide_p = pd.DataFrame({
    'product': ['A', 'B'],
    'Q1': [100, 200],
    'Q2': [120, 210],
    'Q3': [130, 220],
    'Q4': [150, 250]
})

long_p = pd.melt(wide_p, id_vars='product', var_name='quarter', value_name='units')
print(f"Ex 21 - Wide Shape: {wide_p.shape} | Long Shape: {long_p.shape}")
display(long_p.head(4))
"""))

    cells.append(('markdown', """* **Explanation**: Melting trades horizontal column width for vertical row length.
* **Professional Insight**: Long tables scale easily: new time periods simply append rows without schema migrations."""))

    # Ex 22
    cells.append(('markdown', """### Exercise 22: Melting with Explicit `value_vars`
* **Difficulty**: Beginner Advanced
* **Objective**: Melt only a subset of measurement columns.
* **Problem**: Melt only `['Jan', 'Feb']` from a table that also has `['Mar', 'budget']`, ignoring the rest.
* **Hint**: Explicitly specify `value_vars=['Jan', 'Feb']`.
* **Expected Output**: Melted DataFrame containing only Jan and Feb observations."""))

    cells.append(('code', """# Exercise 22 Solution
monthly_w = pd.DataFrame({
    'dept': ['HR', 'IT'],
    'Jan': [10, 20],
    'Feb': [12, 22],
    'Mar': [15, 25],
    'budget': [50, 80]
})

melted_sub = pd.melt(monthly_w, id_vars='dept', value_vars=['Jan', 'Feb'], var_name='month', value_name='spend')
print("Ex 22 - Melt with Selective value_vars:")
display(melted_sub)
"""))

    cells.append(('markdown', """* **Explanation**: Providing `value_vars` restricts unpivoting to the designated columns.
* **Professional Insight**: Prevents accidentally unpivoting metadata or static budget fields."""))

    # Ex 23
    cells.append(('markdown', """### Exercise 23: Melting Multiple Identifier Columns
* **Difficulty**: Intermediate
* **Objective**: Maintain composite identifiers across a melt.
* **Problem**: Unpivot monthly metrics while keeping `['country', 'store_id', 'currency']` as IDs.
* **Hint**: `id_vars=['country', 'store_id', 'currency']`.
* **Expected Output**: Long table preserving all 3 ID columns."""))

    cells.append(('code', """# Exercise 23 Solution
store_metrics = pd.DataFrame({
    'country': ['US', 'DE'],
    'store_id': ['S01', 'S02'],
    'currency': ['USD', 'EUR'],
    'M1': [5000, 4200],
    'M2': [5300, 4500]
})

melted_store = pd.melt(
    store_metrics,
    id_vars=['country', 'store_id', 'currency'],
    var_name='month',
    value_name='sales'
)
print("Ex 23 - Melt with Composite Identifiers:")
display(melted_store)
"""))

    cells.append(('markdown', """* **Explanation**: All `id_vars` are repeated for each unpivoted metric.
* **Professional Insight**: Always include the full primary key in `id_vars` to avoid losing row provenance."""))

    # Ex 24
    cells.append(('markdown', """### Exercise 24: Filtering Long Format Data Before Pivoting
* **Difficulty**: Intermediate
* **Objective**: Filter in long format before reshaping to wide.
* **Problem**: From `melted_store`, filter for `sales > 4300` and pivot back to wide.
* **Hint**: `df.query(...).pivot(...)`.
* **Expected Output**: Wide table with NaN for filtered-out cells."""))

    cells.append(('code', """# Exercise 24 Solution
filtered_wide = (
    melted_store
    .query("sales > 4300")
    .pivot(index='store_id', columns='month', values='sales')
)
print("Ex 24 - Filtered Long -> Wide Pivot:")
display(filtered_wide)
"""))

    cells.append(('markdown', """* **Explanation**: Filtering long format drops rows; pivoting afterwards naturally surfaces absent records as `NaN`.
* **Professional Insight**: Filtering before reshaping is dramatically faster than reshaping everything and filtering columns afterwards."""))

    # Ex 25
    cells.append(('markdown', """### Exercise 25: Reshaping Timeseries for Visualizations
* **Difficulty**: Intermediate
* **Objective**: Melt wide stock prices to plot with Seaborn or Matplotlib.
* **Problem**: Melt a DataFrame of daily ticker closing prices (`AAPL`, `MSFT`, `GOOG`) into tidy format.
* **Hint**: `id_vars='Date'`.
* **Expected Output**: Tidy DataFrame with `['Date', 'Ticker', 'Close']`."""))

    cells.append(('code', """# Exercise 25 Solution
stocks_wide = pd.DataFrame({
    'Date': pd.date_range('2025-01-01', periods=3),
    'AAPL': [180.5, 182.0, 181.2],
    'MSFT': [370.0, 372.5, 371.8],
    'GOOG': [140.2, 141.0, 142.5]
})

stocks_tidy = pd.melt(stocks_wide, id_vars='Date', var_name='Ticker', value_name='Close')
print("Ex 25 - Tidy Stocks Dataset:")
display(stocks_tidy)
"""))

    cells.append(('markdown', """* **Explanation**: Seaborn's `sns.lineplot(data=stocks_tidy, x='Date', y='Close', hue='Ticker')` requires tidy format.
* **Professional Insight**: Never try to plot multiple wide columns with manual loops; melt to tidy format first."""))

    # Ex 26
    cells.append(('markdown', """### Exercise 26: Wide Survey Responses to Long Question Format
* **Difficulty**: Intermediate
* **Objective**: Reshape survey Likert responses.
* **Problem**: Melt survey responses where columns are `['q1_satisfaction', 'q2_speed', 'q3_price']`.
* **Hint**: `id_vars='respondent_id'`.
* **Expected Output**: 1 row per respondent per question."""))

    cells.append(('code', """# Exercise 26 Solution
survey = pd.DataFrame({
    'respondent_id': [101, 102],
    'q1_satisfaction': [5, 4],
    'q2_speed': [3, 4],
    'q3_price': [4, 2]
})

survey_long = pd.melt(
    survey,
    id_vars='respondent_id',
    var_name='question',
    value_name='score'
)
print("Ex 26 - Long Survey Format:")
display(survey_long)
"""))

    cells.append(('markdown', """* **Explanation**: Standardizes varied questionnaire columns into a single dimension.
* **Professional Insight**: Allows computing aggregate statistics across all questions with a single `groupby('question')['score'].mean()`."""))

    # Ex 27
    cells.append(('markdown', """### Exercise 27: Reversing a Melt Back to Exact Original Wide Format
* **Difficulty**: Advanced
* **Objective**: Round-trip from wide to long and back to wide.
* **Problem**: Take `wide_p` from Exercise 21, melt it, then pivot it back and verify it matches `wide_p` exactly.
* **Hint**: `long_df.pivot(...)`, `reset_index()`, restore column names.
* **Expected Output**: Exact match assertion passes."""))

    cells.append(('code', """# Exercise 27 Solution
restored_wide = (
    long_p
    .pivot(index='product', columns='quarter', values='units')
    [['Q1', 'Q2', 'Q3', 'Q4']]
    .reset_index()
)
restored_wide.columns.name = None

assert restored_wide.equals(wide_p)
print("Ex 27 - Round-Trip Verification Succeeded!")
display(restored_wide)
"""))

    cells.append(('markdown', """* **Explanation**: Pivoting reverses melt, but leaves index and column metadata that must be cleaned for exact equality.
* **Professional Insight**: Testing round-trip invariants is a key data validation technique in production ETL."""))

    # Ex 28
    cells.append(('markdown', """### Exercise 28: Wide Balance Sheet to Tidy Ledger
* **Difficulty**: Advanced
* **Objective**: Transform accounting data into standard journal records.
* **Problem**: Melt asset accounts across years `[2023, 2024, 2025]` into a financial ledger.
* **Hint**: Cast year variable to integer.
* **Expected Output**: Ledger table with integer `year` and float `balance`."""))

    cells.append(('code', """# Exercise 28 Solution
balance_sheet = pd.DataFrame({
    'account': ['Cash', 'Receivables', 'Inventory'],
    '2023': [100000.0, 45000.0, 30000.0],
    '2024': [120000.0, 52000.0, 35000.0],
    '2025': [150000.0, 61000.0, 40000.0]
})

ledger = (
    pd.melt(balance_sheet, id_vars='account', var_name='year', value_name='balance')
    .assign(year=lambda x: x['year'].astype(int))
    .sort_values(['account', 'year'])
    .reset_index(drop=True)
)
print("Ex 28 - Tidy Financial Ledger:")
display(ledger)
"""))

    cells.append(('markdown', """* **Explanation**: Unpivots year columns and converts string year labels to numeric type.
* **Professional Insight**: Crucial for building cumulative cash flow models and financial forecasts."""))

    # Ex 29
    cells.append(('markdown', """### Exercise 29: Melting with Complex Column Prefixes
* **Difficulty**: Advanced
* **Objective**: Extract metadata from unpivoted column names.
* **Problem**: Melt columns named `revenue_2024`, `revenue_2025`, `cost_2024`, `cost_2025` and split metric and year into distinct columns.
* **Hint**: Melt first, then use `.str.split('_', expand=True)`.
* **Expected Output**: Long table with separate `metric` and `year` columns."""))

    cells.append(('code', """# Exercise 29 Solution
complex_wide = pd.DataFrame({
    'entity': ['CorpA', 'CorpB'],
    'revenue_2024': [1000, 2000],
    'revenue_2025': [1200, 2400],
    'cost_2024': [600, 1100],
    'cost_2025': [700, 1300]
})

long_split = (
    pd.melt(complex_wide, id_vars='entity', var_name='metric_year', value_name='amount')
    .assign(
        metric=lambda x: x['metric_year'].str.split('_').str[0],
        year=lambda x: x['metric_year'].str.split('_').str[1].astype(int)
    )
    .drop(columns='metric_year')
)
print("Ex 29 - Melt with Split Column Metadata:")
display(long_split.head(6))
"""))

    cells.append(('markdown', """* **Explanation**: Many legacy spreadsheets encode two dimensions into a single header string. Melting followed by `.str.split()` parses both cleanly.
* **Professional Insight**: This is a classic "untidy header" remediation pattern."""))

    # Ex 30
    cells.append(('markdown', """### Exercise 30: Pivot Wide-Format Correlation Matrix to Ranked Pairs
* **Difficulty**: Advanced
* **Objective**: Melt a square correlation matrix to find the top correlated feature pairs.
* **Problem**: Melt a $3 \\times 3$ correlation matrix, drop self-correlations, and sort descending.
* **Hint**: Reset index, melt, and filter where `feature_1 != feature_2`.
* **Expected Output**: Top feature pairs sorted by correlation."""))

    cells.append(('code', """# Exercise 30 Solution
corr_matrix = pd.DataFrame(
    [[1.0, 0.85, -0.4], [0.85, 1.0, 0.12], [-0.4, 0.12, 1.0]],
    index=['feat_A', 'feat_B', 'feat_C'],
    columns=['feat_A', 'feat_B', 'feat_C']
)

ranked_corr = (
    corr_matrix
    .reset_index()
    .rename(columns={'index': 'feature_1'})
    .melt(id_vars='feature_1', var_name='feature_2', value_name='correlation')
    .query("feature_1 < feature_2")  # Deduplicate symmetric pairs and self-correlations
    .sort_values(by='correlation', ascending=False)
    .reset_index(drop=True)
)
print("Ex 30 - Top Ranked Feature Correlation Pairs:")
display(ranked_corr)
"""))

    cells.append(('markdown', """* **Explanation**: Reshapes a 2D matrix into a 1D pairwise ranking list.
* **Professional Insight**: Standard feature selection step to detect multicollinearity before training linear models."""))

    # Ex 31
    cells.append(('markdown', """### Exercise 31: Pivot with Multiple Value Columns
* **Difficulty**: Expert
* **Objective**: Pivot a table containing both `revenue` and `units`.
* **Problem**: Pivot long sales data by `quarter` for both `sales` and `profit`.
* **Hint**: Pass a list of column names to `values=['sales', 'profit']`.
* **Expected Output**: MultiIndex column DataFrame."""))

    cells.append(('code', """# Exercise 31 Solution
multi_val_long = pd.DataFrame({
    'rep': ['Alice', 'Alice', 'Bob', 'Bob'],
    'quarter': ['Q1', 'Q2', 'Q1', 'Q2'],
    'sales': [100, 150, 200, 250],
    'profit': [30, 45, 60, 75]
})

pivoted_multi = multi_val_long.pivot(index='rep', columns='quarter', values=['sales', 'profit'])
print("Ex 31 - Pivot with Multiple Value Columns:")
display(pivoted_multi)
"""))

    cells.append(('markdown', """* **Explanation**: Passing a list to `values` generates MultiIndex columns grouped by metric.
* **Professional Insight**: Allows side-by-side comparison of multiple KPIs across the pivoted dimension."""))

    # Ex 32
    cells.append(('markdown', """### Exercise 32: Preserving Composite Grain Across Reshaping
* **Difficulty**: Expert
* **Objective**: Verify that total business metrics remain invariant before and after reshaping.
* **Problem**: Verify that `sales.sum()` in the long table matches `sales.sum()` in the wide table.
* **Hint**: Assert sum equality within floating point tolerance.
* **Expected Output**: Assertion passes."""))

    cells.append(('code', """# Exercise 32 Solution
wide_sum = wide_sales[['Q1_2025', 'Q2_2025', 'Q3_2025', 'Q4_2025']].sum().sum()
long_sum = long_sales['revenue_usd'].sum()

assert np.isclose(wide_sum, long_sum)
print(f"Ex 32 - Reshaping Invariant Verified: Wide ${wide_sum:,.2f} == Long ${long_sum:,.2f}")
"""))

    cells.append(('markdown', """* **Explanation**: Reshaping is an information-preserving transformation. The total volume of measurements must remain identical.
* **Professional Insight**: Always add metric checksum assertions to your automated data pipeline tests."""))

    # MELT / PIVOT (Exercises 33-42)
    cells.append(('markdown', """## 🔲 Category 4: Melt & Pivot (Exercises 33–42)"""))

    # Ex 33
    cells.append(('markdown', """### Exercise 33: Basic `df.pivot()` with Clean Keys
* **Difficulty**: Beginner Advanced
* **Objective**: Execute basic `df.pivot()`.
* **Problem**: Pivot store sales across product categories.
* **Hint**: `index='store', columns='category', values='revenue'`.
* **Expected Output**: Wide matrix of stores $\\times$ categories."""))

    cells.append(('code', """# Exercise 33 Solution
df_store_cat = pd.DataFrame({
    'store': ['S1', 'S1', 'S2', 'S2'],
    'category': ['Food', 'NonFood', 'Food', 'NonFood'],
    'revenue': [400, 250, 600, 310]
})

pivoted_sc = df_store_cat.pivot(index='store', columns='category', values='revenue')
print("Ex 33 - Basic Clean Pivot:")
display(pivoted_sc)
"""))

    cells.append(('markdown', """* **Explanation**: Reshapes unique `(store, category)` pairs into rows and columns.
* **Professional Insight**: Use `pivot()` when you know the input data is pre-aggregated and duplicate-free."""))

    # Ex 34
    cells.append(('markdown', """### Exercise 34: Diagnosing Duplicate Key Collisions
* **Difficulty**: Intermediate
* **Objective**: Detect duplicate entries causing `ValueError` in `pivot()`.
* **Problem**: Identify which row in `flawed_monthly_data` caused the duplicate collision.
* **Hint**: Use `df.duplicated(subset=['customer', 'month'], keep=False)`.
* **Expected Output**: Conflicting duplicate rows."""))

    cells.append(('code', """# Exercise 34 Solution
dups = flawed_monthly_data[flawed_monthly_data.duplicated(subset=['customer', 'month'], keep=False)]
print("Ex 34 - Duplicated Rows Diagnosed:")
display(dups)
"""))

    cells.append(('markdown', """* **Explanation**: `duplicated(subset=..., keep=False)` marks all occurrences of conflicting keys.
* **Professional Insight**: Run this check in your data validation layer before calling `pivot()` to provide informative error messages."""))

    # Ex 35
    cells.append(('markdown', """### Exercise 35: Resolving Duplicates with `pivot_table(aggfunc='sum')`
* **Difficulty**: Intermediate
* **Objective**: Aggregate duplicates automatically.
* **Problem**: Pivot `flawed_monthly_data` by aggregating duplicates with `'sum'`.
* **Hint**: `pd.pivot_table(..., aggfunc='sum')`.
* **Expected Output**: Clean wide table without error."""))

    cells.append(('code', """# Exercise 35 Solution
pt_resolved = pd.pivot_table(
    flawed_monthly_data,
    index='customer',
    columns='month',
    values='mrr',
    aggfunc='sum'
)
print("Ex 35 - Duplicates Resolved with pivot_table:")
display(pt_resolved)
"""))

    cells.append(('markdown', """* **Explanation**: `pivot_table` applies the aggregation function to all values sharing the same cell coordinate.
* **Professional Insight**: Default `aggfunc` is `'mean'`. Always specify `'sum'` explicitly for financial amounts!"""))

    # Ex 36
    cells.append(('markdown', """### Exercise 36: Multiple Aggregation Functions in `pivot_table`
* **Difficulty**: Intermediate
* **Objective**: Calculate multiple metrics simultaneously.
* **Problem**: Compute both `'sum'` and `'count'` of transactions by store and dept.
* **Hint**: `aggfunc=['sum', 'count']`.
* **Expected Output**: MultiIndex column pivot table."""))

    cells.append(('code', """# Exercise 36 Solution
pt_multi_agg = pd.pivot_table(
    retail_transactions,
    index='store',
    columns='dept',
    values='sales',
    aggfunc=['sum', 'count']
)
print("Ex 36 - Multi-Aggregation Pivot Table:")
display(pt_multi_agg)
"""))

    cells.append(('markdown', """* **Explanation**: Generates hierarchical columns for each requested statistic.
* **Professional Insight**: Allows viewing volume and value metrics in a single consolidated report."""))

    # Ex 37
    cells.append(('markdown', """### Exercise 37: Adding Subtotals with `margins=True`
* **Difficulty**: Intermediate
* **Objective**: Add grand totals to rows and columns.
* **Problem**: Generate a pivot table of sales with row and column totals named `'Grand Total'`.
* **Hint**: `margins=True, margins_name='Grand Total'`.
* **Expected Output**: Table with additional row and column labeled 'Grand Total'."""))

    cells.append(('code', """# Exercise 37 Solution
pt_margins = pd.pivot_table(
    retail_transactions,
    index='store',
    columns='dept',
    values='sales',
    aggfunc='sum',
    margins=True,
    margins_name='Grand Total'
)
print("Ex 37 - Pivot Table with Grand Totals:")
display(pt_margins)
"""))

    cells.append(('markdown', """* **Explanation**: `margins=True` calculates marginal totals across both axes.
* **Professional Insight**: Standard requirement for executive financial and operational reporting."""))

    # Ex 38
    cells.append(('markdown', """### Exercise 38: Custom Lambda Aggregation in `pivot_table`
* **Difficulty**: Advanced
* **Objective**: Pass a custom function to `aggfunc`.
* **Problem**: Compute the range (Max - Min) of sales per cell.
* **Hint**: `aggfunc=lambda x: x.max() - x.min()`.
* **Expected Output**: Range of sales per store and department."""))

    cells.append(('code', """# Exercise 38 Solution
pt_custom = pd.pivot_table(
    retail_transactions,
    index='store',
    columns='dept',
    values='sales',
    aggfunc=lambda x: x.max() - x.min()
)
print("Ex 38 - Custom Lambda Pivot Table (Max - Min Range):")
display(pt_custom)
"""))

    cells.append(('markdown', """* **Explanation**: Any callable accepting a Series can serve as `aggfunc`.
* **Professional Insight**: Great for custom risk metrics, interquartile ranges, or 95th percentile calculations."""))

    # Ex 39
    cells.append(('markdown', """### Exercise 39: Pivot Table with Custom Column Sorting
* **Difficulty**: Advanced
* **Objective**: Reorder pivoted columns chronologically.
* **Problem**: Given a pivot table with columns `['Jan', 'Mar', 'Feb']`, reorder them chronologically.
* **Hint**: Reindex columns with `['Jan', 'Feb', 'Mar']`.
* **Expected Output**: Columns ordered Jan, Feb, Mar."""))

    cells.append(('code', """# Exercise 39 Solution
raw_pt = pd.DataFrame(
    [[10, 30, 20]],
    index=['StoreA'],
    columns=['Jan', 'Mar', 'Feb']
)
ordered_pt = raw_pt[['Jan', 'Feb', 'Mar']]
print("Ex 39 - Chronologically Reordered Pivot:")
display(ordered_pt)
"""))

    cells.append(('markdown', """* **Explanation**: Alphabetical sorting places 'Feb' before 'Jan' or 'Mar' before 'Feb'. Explicit column reordering restores logical sequence.
* **Professional Insight**: Use `pd.Categorical` on the column before pivoting to maintain automatic chronological sorting."""))

    # Ex 40
    cells.append(('markdown', """### Exercise 40: Pivot Table with Dictionary Aggregations
* **Difficulty**: Advanced
* **Objective**: Apply different aggregations to different columns.
* **Problem**: Aggregate `sales` using `'sum'` and `units` using `'mean'` in a single `pivot_table`.
* **Hint**: `aggfunc={'sales': 'sum', 'units': 'mean'}`.
* **Expected Output**: Clean pivot table with tailored aggregations."""))

    cells.append(('code', """# Exercise 40 Solution
pt_dict = pd.pivot_table(
    retail_transactions,
    index='store',
    columns='dept',
    aggfunc={'sales': 'sum', 'units': 'mean'}
)
print("Ex 40 - Dictionary Aggregations:")
display(pt_dict)
"""))

    cells.append(('markdown', """* **Explanation**: Dictionary mapping allows different metrics to receive appropriate aggregation functions.
* **Professional Insight**: Matches SQL aggregation semantics (`SUM(sales), AVG(units)`)."""))

    # Ex 41
    cells.append(('markdown', """### Exercise 41: Flattening a Complex Pivot Table
* **Difficulty**: Expert
* **Objective**: Flatten MultiIndex columns from `pivot_table` for database storage.
* **Problem**: Flatten `pt_dict` into snake_case column names and reset index.
* **Hint**: `['_'.join(col).strip() for col in df.columns]`.
* **Expected Output**: Flat 1-level DataFrame."""))

    cells.append(('code', """# Exercise 41 Solution
flat_pt = pt_dict.copy()
flat_pt.columns = [f"{col[0]}_{col[1]}" for col in flat_pt.columns]
flat_pt = flat_pt.reset_index()
print("Ex 41 - Flattened Pivot Table:")
display(flat_pt)
"""))

    cells.append(('markdown', """* **Explanation**: Converts 2-level column tuples into readable database-friendly strings.
* **Professional Insight**: Standard practice before pushing summary tables to PostgreSQL or BigQuery."""))

    # Ex 42
    cells.append(('markdown', """### Exercise 42: Percentage Distribution Pivot Table
* **Difficulty**: Expert
* **Objective**: Compute percentage contributions within rows.
* **Problem**: Convert store department sales into percentage of store total sales.
* **Hint**: `df.div(df.sum(axis=1), axis=0) * 100`.
* **Expected Output**: Table of percentages summing to 100% per row."""))

    cells.append(('code', """# Exercise 42 Solution
base_sales = pd.pivot_table(
    retail_transactions,
    index='store',
    columns='dept',
    values='sales',
    aggfunc='sum',
    fill_value=0
)
pct_distribution = (base_sales.div(base_sales.sum(axis=1), axis=0) * 100).round(1)
print("Ex 42 - Percentage Distribution Pivot Table (%):")
display(pct_distribution)
"""))

    cells.append(('markdown', """* **Explanation**: `.div(..., axis=0)` broadcasts row totals across columns to compute relative shares.
* **Professional Insight**: Essential for category mix and merchandising share-of-wallet analysis."""))

    # STACK / UNSTACK (Exercises 43-50)
    cells.append(('markdown', """## 🥞 Category 5: Stack & Unstack (Exercises 43–50)"""))

    # Ex 43
    cells.append(('markdown', """### Exercise 43: Basic Single-Column `stack()`
* **Difficulty**: Beginner Advanced
* **Objective**: Move columns into the index.
* **Problem**: Stack a 2-column DataFrame into a Series.
* **Hint**: `df.stack()`.
* **Expected Output**: MultiIndex Series."""))

    cells.append(('code', """# Exercise 43 Solution
simple_w = pd.DataFrame({'Q1': [10, 20], 'Q2': [15, 25]}, index=['A', 'B'])
stacked_s = simple_w.stack()
print("Ex 43 - Stacked Series:")
print(stacked_s)
"""))

    cells.append(('markdown', """* **Explanation**: `stack()` collapses columns into an inner index level.
* **Professional Insight**: Fast way to normalize wide matrices without specifying column names."""))

    # Ex 44
    cells.append(('markdown', """### Exercise 44: Basic `unstack()` on Grouped Series
* **Difficulty**: Beginner Advanced
* **Objective**: Move an index level into columns.
* **Problem**: Unstack `stacked_s` back into wide format.
* **Hint**: `series.unstack()`.
* **Expected Output**: Original wide DataFrame."""))

    cells.append(('code', """# Exercise 44 Solution
unstacked_df = stacked_s.unstack()
print("Ex 44 - Unstacked DataFrame:")
display(unstacked_df)
"""))

    cells.append(('markdown', """* **Explanation**: `unstack()` rotates an index level up into column headers.
* **Professional Insight**: The primary way to turn grouped aggregate Series into tabular comparison matrices."""))

    # Ex 45
    cells.append(('markdown', """### Exercise 45: Unstacking a Specific Level by Name
* **Difficulty**: Intermediate
* **Objective**: Unstack outer vs inner index levels.
* **Problem**: Given a Series with index names `['region', 'category']`, unstack `region` into columns.
* **Hint**: `series.unstack(level='region')`.
* **Expected Output**: DataFrame with regions as columns and categories as rows."""))

    cells.append(('code', """# Exercise 45 Solution
reg_cat_idx = pd.MultiIndex.from_tuples(
    [('North', 'Tech'), ('North', 'Apparel'), ('South', 'Tech'), ('South', 'Apparel')],
    names=['region', 'category']
)
s_reg = pd.Series([500, 300, 450, 280], index=reg_cat_idx)
unstacked_reg = s_reg.unstack(level='region')

print("Ex 45 - Unstacked Level 'region':")
display(unstacked_reg)
"""))

    cells.append(('markdown', """* **Explanation**: Specifying `level='region'` moves the outer level to columns instead of the default innermost level.
* **Professional Insight**: Gives you total control over table orientation for reporting."""))

    # Ex 46
    cells.append(('markdown', """### Exercise 46: Stacking Multi-Level Columns
* **Difficulty**: Intermediate
* **Objective**: Stack multi-level columns selectively.
* **Problem**: Stack level 0 of `cols_multi` from `grid_complex` (Section 26).
* **Hint**: `df.stack(level=0)`.
* **Expected Output**: MultiIndex row DataFrame."""))

    cells.append(('code', """# Exercise 46 Solution
stacked_lvl0 = grid_complex.stack(level=0)
print("Ex 46 - Stack Level 0 of MultiIndex Columns:")
display(stacked_lvl0.head(4))
"""))

    cells.append(('markdown', """* **Explanation**: Stacking level 0 moves the outer column level to the inner index level.
* **Professional Insight**: Used to reshape complex multi-metric reports into tidy format."""))

    # Ex 47
    cells.append(('markdown', """### Exercise 47: Imputing Structural Missing Combinations with `fill_value`
* **Difficulty**: Advanced
* **Objective**: Prevent `NaN` when unstacking sparse combinations.
* **Problem**: Unstack a sparse Series containing only 3 of 4 possible combinations, filling missing with `0`.
* **Hint**: `series.unstack(fill_value=0)`.
* **Expected Output**: Clean matrix with 0 instead of NaN."""))

    cells.append(('code', """# Exercise 47 Solution
sparse_s = pd.Series([100, 200, 300], index=pd.MultiIndex.from_tuples([('A', 'X'), ('A', 'Y'), ('B', 'X')]))
dense_unstack = sparse_s.unstack(fill_value=0)
print("Ex 47 - Dense Unstack with fill_value=0:")
display(dense_unstack)
"""))

    cells.append(('markdown', """* **Explanation**: `fill_value` replaces absent coordinate pairs with a specified scalar.
* **Professional Insight**: Prevents downstream calculation errors caused by propagating `NaN`."""))

    # Ex 48
    cells.append(('markdown', """### Exercise 48: Unstacking Multiple Levels Simultaneously
* **Difficulty**: Advanced
* **Objective**: Unstack multiple index levels into nested columns.
* **Problem**: From a 3-level index `(year, region, channel)`, unstack `['region', 'channel']` to columns.
* **Hint**: `df.unstack(level=['region', 'channel'])`.
* **Expected Output**: DataFrame indexed only by `year`, with 2-level column headers."""))

    cells.append(('code', """# Exercise 48 Solution
idx_3 = pd.MultiIndex.from_tuples([
    (2024, 'North', 'Web'), (2024, 'South', 'Retail'),
    (2025, 'North', 'Web'), (2025, 'South', 'Retail')
], names=['year', 'region', 'channel'])
df_3 = pd.DataFrame({'rev': [10, 20, 15, 25]}, index=idx_3)

unstacked_multi = df_3.unstack(level=['region', 'channel'])
print("Ex 48 - Unstacked Multiple Levels:")
display(unstacked_multi)
"""))

    cells.append(('markdown', """* **Explanation**: Passing a list of levels moves all specified index levels into hierarchical columns.
* **Professional Insight**: Transforms deep hierarchical data cubes into broad multi-dimensional matrices."""))

    # Ex 49
    cells.append(('markdown', """### Exercise 49: Round-Trip Stack-Unstack Verification
* **Difficulty**: Advanced
* **Objective**: Prove algebraic symmetry between `stack` and `unstack`.
* **Problem**: Stack a DataFrame, then unstack it and assert exact equality with the original.
* **Hint**: `df.stack().unstack()`.
* **Expected Output**: Assertion passes."""))

    cells.append(('code', """# Exercise 49 Solution
orig_df = pd.DataFrame({'M1': [100, 200], 'M2': [300, 400]}, index=['R1', 'R2'])
round_trip = orig_df.stack().unstack()
assert orig_df.equals(round_trip)
print("Ex 49 - Stack-Unstack Symmetry Verified!")
"""))

    cells.append(('markdown', """* **Explanation**: `stack` and `unstack` are exact analytical inverses when no duplicates exist.
* **Professional Insight**: Understanding this duality allows fluid movement between tabular shapes."""))

    # Ex 50
    cells.append(('markdown', """### Exercise 50: Pairwise Correlation Ranking via `stack()`
* **Difficulty**: Expert
* **Objective**: Convert a correlation matrix into a sorted series of pairs.
* **Problem**: Stack `corr_matrix` from Exercise 30, remove self-correlations, and find the strongest correlation.
* **Hint**: `corr_matrix.stack()`, filter out index matching, sort descending.
* **Expected Output**: Top correlated pair."""))

    cells.append(('code', """# Exercise 50 Solution
stacked_corr = corr_matrix.stack()
filtered_corr = stacked_corr[stacked_corr.index.get_level_values(0) < stacked_corr.index.get_level_values(1)]
top_pair = filtered_corr.sort_values(ascending=False).head(1)

print("Ex 50 - Top Correlated Pair via Stacking:")
print(top_pair)
"""))

    cells.append(('markdown', """* **Explanation**: Stacking a square matrix generates a MultiIndex Series of all cell coordinates, making pairwise filtering trivial.
* **Professional Insight**: Fast, idiomatic way to scan large covariance or correlation matrices."""))

    # EXPLODE (Exercises 51-55)
    cells.append(('markdown', """## 💥 Category 6: Explode (Exercises 51–55)"""))

    # Ex 51
    cells.append(('markdown', """### Exercise 51: Basic Single-Column `explode()`
* **Difficulty**: Beginner Advanced
* **Objective**: Unnest a column containing Python lists.
* **Problem**: Explode customer purchase tags into individual rows.
* **Hint**: `df.explode('tags')`.
* **Expected Output**: 1 row per tag."""))

    cells.append(('code', """# Exercise 51 Solution
tag_df = pd.DataFrame({
    'customer': ['C1', 'C2'],
    'tags': [['promo', 'electronics'], ['loyalty']]
})
exploded_tags = tag_df.explode('tags').reset_index(drop=True)
print("Ex 51 - Exploded Tags:")
display(exploded_tags)
"""))

    cells.append(('markdown', """* **Explanation**: Replicates row values for every item in the list-like cell.
* **Professional Insight**: Essential for analyzing multi-tag marketing attributes."""))

    # Ex 52
    cells.append(('markdown', """### Exercise 52: Multi-Column Parallel Explode
* **Difficulty**: Intermediate
* **Objective**: Explode two compatible list columns simultaneously.
* **Problem**: Explode `['items', 'quantities']` in parallel.
* **Hint**: `df.explode(['items', 'quantities'])`.
* **Expected Output**: Aligned item-quantity rows."""))

    cells.append(('code', """# Exercise 52 Solution
basket_df = pd.DataFrame({
    'order': ['ORD1'],
    'items': [['Pen', 'Notebook', 'Eraser']],
    'quantities': [[5, 2, 1]]
})
exploded_multi = basket_df.explode(['items', 'quantities']).reset_index(drop=True)
print("Ex 52 - Multi-Column Parallel Explode:")
display(exploded_multi)
"""))

    cells.append(('markdown', """* **Explanation**: Both lists must have identical lengths in each row.
* **Professional Insight**: Unpacks parallel arrays commonly found in NoSQL database exports."""))

    # Ex 53
    cells.append(('markdown', """### Exercise 53: String Split + Explode Pipeline
* **Difficulty**: Intermediate
* **Objective**: Split delimited strings and explode.
* **Problem**: Explode comma-separated genre strings into individual genre rows.
* **Hint**: `.str.split(',').explode()`, strip whitespace.
* **Expected Output**: Cleaned individual genres."""))

    cells.append(('code', """# Exercise 53 Solution
movies = pd.DataFrame({
    'title': ['Movie_A', 'Movie_B'],
    'genres': ['Action, Sci-Fi, Thriller', 'Drama, Romance']
})

tidy_genres = (
    movies
    .assign(genre=movies['genres'].str.split(','))
    .explode('genre')
    .assign(genre=lambda x: x['genre'].str.strip())
    .drop(columns='genres')
    .reset_index(drop=True)
)
print("Ex 53 - Delimited String Split + Explode:")
display(tidy_genres)
"""))

    cells.append(('markdown', """* **Explanation**: `.str.split()` creates the list required by `.explode()`.
* **Professional Insight**: The definitive pattern for parsing semi-structured CSV text fields."""))

    # Ex 54
    cells.append(('markdown', """### Exercise 54: Exploding Empty Lists and Missing Values
* **Difficulty**: Advanced
* **Objective**: Understand `explode()` behavior with empty lists and `NaN`.
* **Problem**: Explode a DataFrame containing an empty list `[]` and a `NaN` value.
* **Hint**: Empty lists explode to `NaN`, retaining the row.
* **Expected Output**: Rows with empty lists become `NaN`."""))

    cells.append(('code', """# Exercise 54 Solution
edge_cases = pd.DataFrame({
    'id': ['A', 'B', 'C'],
    'tags': [['tech'], [], np.nan]
})
exploded_edge = edge_cases.explode('tags')
print("Ex 54 - Empty Lists and NaN Explode:")
display(exploded_edge)
"""))

    cells.append(('markdown', """* **Explanation**: `explode()` preserves the row even if the list is empty, inserting `NaN`.
* **Professional Insight**: Use `.dropna(subset=['tags'])` after exploding if you only want rows with valid items."""))

    # Ex 55
    cells.append(('markdown', """### Exercise 55: Market Basket Item Co-Occurrence Matrix
* **Difficulty**: Expert
* **Objective**: Compute product co-occurrence from transaction baskets.
* **Problem**: From order baskets, explode items and merge against itself to compute pairwise co-occurrence.
* **Hint**: Explode items, self-merge on `order_id` where `item_A < item_B`, and count.
* **Expected Output**: Co-occurrence counts between item pairs."""))

    cells.append(('code', """# Exercise 55 Solution
orders_b = pd.DataFrame({
    'order_id': [1, 2, 3],
    'items': [['Milk', 'Bread', 'Eggs'], ['Milk', 'Bread'], ['Eggs', 'Bread']]
})

# Explode to long order-item grain
long_b = orders_b.explode('items').rename(columns={'items': 'item_a'})
# Self-merge to find co-occurring pairs
co_occur = (
    long_b
    .merge(long_b.rename(columns={'item_a': 'item_b'}), on='order_id')
    .query("item_a < item_b")
    .groupby(['item_a', 'item_b'])
    .size()
    .reset_index(name='pair_count')
    .sort_values(by='pair_count', ascending=False)
)
print("Ex 55 - Market Basket Co-Occurrence:")
display(co_occur)
"""))

    cells.append(('markdown', """* **Explanation**: Exploding unrolls baskets; self-merging on order ID detects co-occurring pairs.
* **Professional Insight**: Foundational algorithm for Association Rule Mining (Apriori) and retail recommendation engines."""))

    # METHOD CHAINING / PIPE (Exercises 56-60)
    cells.append(('markdown', """## 🔗 Category 7: Method Chaining & Pipe (Exercises 56–60)"""))

    # Ex 56
    cells.append(('markdown', """### Exercise 56: Simple 3-Step Functional Chain
* **Difficulty**: Beginner Advanced
* **Objective**: Write a clean method chain using `assign` and `sort_values`.
* **Problem**: Calculate revenue and sort descending without temporary variables.
* **Hint**: Wrap chain in parentheses `(...)`.
* **Expected Output**: Sorted DataFrame with new `revenue` column."""))

    cells.append(('code', """# Exercise 56 Solution
raw_tx = pd.DataFrame({'qty': [10, 5, 20], 'price': [12.0, 40.0, 8.0]})

clean_tx = (
    raw_tx
    .assign(revenue=lambda x: x['qty'] * x['price'])
    .sort_values(by='revenue', ascending=False)
    .reset_index(drop=True)
)
print("Ex 56 - Functional Chain:")
display(clean_tx)
"""))

    cells.append(('markdown', """* **Explanation**: Avoids temporary variables like `df1` and `df2`.
* **Professional Insight**: Production standard for clean, maintainable feature engineering."""))

    # Ex 57
    cells.append(('markdown', """### Exercise 57: Dynamic Variable Injection in `query()`
* **Difficulty**: Intermediate
* **Objective**: Reference local Python variables inside `.query()`.
* **Problem**: Filter transactions where `revenue >= min_rev` and `qty <= max_qty` using `@` syntax.
* **Hint**: `df.query("revenue >= @min_rev and qty <= @max_qty")`.
* **Expected Output**: Filtered DataFrame."""))

    cells.append(('code', """# Exercise 57 Solution
min_rev = 150.0
max_qty = 15

dynamic_filtered = clean_tx.query("revenue >= @min_rev and qty <= @max_qty")
print("Ex 57 - Query with Dynamic Variables:")
display(dynamic_filtered)
"""))

    cells.append(('markdown', """* **Explanation**: The `@` symbol binds Python variables from the local scope.
* **Professional Insight**: Essential for parameterized analytical pipelines and REST API endpoints."""))

    # Ex 58
    cells.append(('markdown', """### Exercise 58: Custom Pipe Function for Currency Conversion
* **Difficulty**: Intermediate
* **Objective**: Build a reusable currency conversion function using `.pipe()`.
* **Problem**: Create `convert_usd_to_eur(df, rate=0.92)` and insert it into a method chain.
* **Hint**: Function accepts `df`, returns modified `df`.
* **Expected Output**: DataFrame with `revenue_eur` column."""))

    cells.append(('code', """# Exercise 58 Solution
def convert_usd_to_eur(df: pd.DataFrame, col: str = 'revenue', rate: float = 0.92) -> pd.DataFrame:
    return df.assign(**{f"{col}_eur": (df[col] * rate).round(2)})

eur_pipeline = (
    clean_tx
    .pipe(convert_usd_to_eur, col='revenue', rate=0.92)
)
print("Ex 58 - Piped Currency Conversion:")
display(eur_pipeline)
"""))

    cells.append(('markdown', """* **Explanation**: `.pipe()` passes the DataFrame as the first argument to any custom function.
* **Professional Insight**: Allows creating domain-specific libraries of transformation functions."""))

    # Ex 59
    cells.append(('markdown', """### Exercise 59: Multi-Step Pipeline with In-Line Validation
* **Difficulty**: Advanced
* **Objective**: Embed data quality assertions inside a pipeline.
* **Problem**: Create a validation pipe function that asserts no negative values exist.
* **Hint**: `assert (df['revenue'] >= 0).all()`.
* **Expected Output**: Pipeline executes successfully when assertion passes."""))

    cells.append(('code', """# Exercise 59 Solution
def validate_non_negative_revenue(df: pd.DataFrame) -> pd.DataFrame:
    assert (df['revenue'] >= 0).all(), "Negative revenue detected!"
    return df

validated_pipeline = (
    clean_tx
    .pipe(validate_non_negative_revenue)
    .assign(margin=lambda x: x['revenue'] * 0.25)
)
print("Ex 59 - In-Line Validation Pipeline Passed Successfully!")
display(validated_pipeline)
"""))

    cells.append(('markdown', """* **Explanation**: Embedding assertions inside pipe functions halts execution immediately if data anomalies occur.
* **Professional Insight**: Critical for preventing corrupt data from reaching production machine learning models."""))

    # Ex 60
    cells.append(('markdown', """### Exercise 60: Enterprise Feature Engineering Pipeline
* **Difficulty**: Expert
* **Objective**: Synthesize `assign`, `pipe`, `groupby`, and `melt` into a master feature pipeline.
* **Problem**: Build a comprehensive customer feature engineering pipeline that cleans names, computes spend, aggregates by segment, and reshapes into long format.
* **Hint**: Combine all Day 41 core methods.
* **Expected Output**: Clean, reshaped customer feature dataset."""))

    cells.append(('code', """# Exercise 60 Solution
def standardize_headers(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=str.lower)

enterprise_feature_pipeline = (
    orders_enriched
    .pipe(standardize_headers)
    .groupby(['order_id', 'item'])
    .agg(total_rev=('gross_revenue', 'sum'), total_profit=('net_profit', 'sum'))
    .reset_index()
    .melt(id_vars=['order_id', 'item'], var_name='metric', value_name='amount')
    .sort_values(by=['order_id', 'metric'])
    .reset_index(drop=True)
)

print("Ex 60 - Master Enterprise Feature Pipeline Output:")
display(enterprise_feature_pipeline)
"""))

    cells.append(('markdown', """* **Explanation**: Seamlessly blends custom validation, schema standardization, aggregation, and dimensional reshaping.
* **Professional Insight**: This is the pinnacle of modern, professional Pandas development."""))

    return cells
