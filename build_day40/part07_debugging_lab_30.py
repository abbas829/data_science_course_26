"""
part07_debugging_lab_30.py - Week 6 Day 40
Section 52: Debugging Lab with 30 Broken Multi-Table Pandas Programs.
Each case includes:
- Broken Code
- Expected Behavior
- Problem
- Diagnosis
- Correct Code
- Explanation
- Professional Lesson
"""

def get_cells():
    cells = []

    cells.append(('markdown', r"""---
# 🔬 52. Relational Debugging Lab: 30 Broken Programs

In production data engineering and multi-table analytics, join bugs rarely throw loud errors. Instead, they **silently drop transactions, corrupt metrics, and multiply row counts**.

Below are **30 real-world broken multi-table programs**. Every case provides the broken code, the clinical diagnosis, the verified bug fix, and the engineering lesson.
"""))

    debugging_cases = [
        (
            1, "Missing left_on/right_on for Mismatched Key Names",
            """# Broken: Key name mismatch causes KeyError
df_orders = pd.DataFrame({'ord_id': [1, 2], 'cust_num': [10, 20]})
df_cust = pd.DataFrame({'cust_id': [10, 20], 'name': ['Alice', 'Bob']})
try:
    bad_res = pd.merge(df_orders, df_cust, on='cust_id')
except KeyError as e:
    print('Caught error:', e)
""",
            "Merge orders and customers on customer identifier.",
            "Raises `KeyError: 'cust_id'` because `'cust_id'` does not exist in `df_orders`.",
            "Passing `on='key'` requires the exact column name to exist in BOTH DataFrames.",
            """# Fixed: Use left_on and right_on, then drop redundant key
df_orders = pd.DataFrame({'ord_id': [1, 2], 'cust_num': [10, 20]})
df_cust = pd.DataFrame({'cust_id': [10, 20], 'name': ['Alice', 'Bob']})
fixed_res = pd.merge(df_orders, df_cust, left_on='cust_num', right_on='cust_id').drop(columns=['cust_id'])
print(fixed_res)
""",
            "Use left_on and right_on when key names diverge between systems.",
            "Always drop the redundant right key column immediately after merging."
        ),
        (
            2, "Silent Merge Failure from Key Data Type Mismatch",
            """# Broken: Integer vs String keys silently produce 0 rows
df_a = pd.DataFrame({'id': [101, 102], 'val': [10, 20]})
df_b = pd.DataFrame({'id': ['101', '102'], 'desc': ['Alpha', 'Beta']})
bad_res = pd.merge(df_a, df_b, on='id', how='inner')
print(f'Rows produced: {len(bad_res)}')
""",
            "Match rows by common identifier.",
            "Produces 0 rows without any error message or warning.",
            "Python integer `101` does not equal string `'101'`. The hash comparison fails for every row.",
            """# Fixed: Cast keys to identical data types before merge
df_a = pd.DataFrame({'id': [101, 102], 'val': [10, 20]})
df_b = pd.DataFrame({'id': ['101', '102'], 'desc': ['Alpha', 'Beta']})
df_b['id'] = df_b['id'].astype(int)
fixed_res = pd.merge(df_a, df_b, on='id', how='inner')
print(f'Rows produced after type casting: {len(fixed_res)}')
""",
            "Cast both key columns to the same dtype (e.g., int64 or string) before merging.",
            "CSV loaders often infer numeric IDs as strings if quotes or leading zeros exist. Always audit key dtypes."
        ),
        (
            3, "String Casing Mismatch Dropping Records",
            """# Broken: 'NY' vs 'ny' drops rows in inner join
stores = pd.DataFrame({'store_code': ['NY', 'LA'], 'rev': [1000, 2000]})
regions = pd.DataFrame({'store_code': ['ny', 'la'], 'reg': ['East', 'West']})
bad_res = pd.merge(stores, regions, on='store_code', how='inner')
print(f'Matched rows: {len(bad_res)}')
""",
            "Match stores to their regional territory.",
            "Produces 0 rows due to case sensitivity.",
            "String hashing in Pandas is case-sensitive. `'NY' != 'ny'`.",
            """# Fixed: Standardize casing with .str.upper()
stores = pd.DataFrame({'store_code': ['NY', 'LA'], 'rev': [1000, 2000]})
regions = pd.DataFrame({'store_code': ['ny', 'la'], 'reg': ['East', 'West']})
regions['store_code'] = regions['store_code'].str.upper()
fixed_res = pd.merge(stores, regions, on='store_code', how='inner')
print(f'Matched rows after uppercase normalization: {len(fixed_res)}')
""",
            "Normalize string keys using `.str.upper()` or `.str.lower()` prior to join execution.",
            "Establish automated schema linting that forces all business codes to uppercase at ingestion."
        ),
        (
            4, "Trailing Whitespace Breaking String Key Matches",
            """# Broken: Hidden space 'SKU_1 ' fails to match 'SKU_1'
catalog = pd.DataFrame({'sku': ['SKU_1', 'SKU_2'], 'price': [29.99, 49.99]})
inventory = pd.DataFrame({'sku': ['SKU_1 ', 'SKU_2'], 'stock': [15, 20]})
bad_res = pd.merge(catalog, inventory, on='sku', how='inner')
print(f'Expected 2 rows, got {len(bad_res)}')
""",
            "Join catalog with inventory counts.",
            "Only 1 row matches; 'SKU_1' is silently dropped.",
            "Trailing whitespace causes string inequality: `'SKU_1 ' != 'SKU_1'`.",
            """# Fixed: Strip whitespace with .str.strip()
catalog = pd.DataFrame({'sku': ['SKU_1', 'SKU_2'], 'price': [29.99, 49.99]})
inventory = pd.DataFrame({'sku': ['SKU_1 ', 'SKU_2'], 'stock': [15, 20]})
inventory['sku'] = inventory['sku'].str.strip()
fixed_res = pd.merge(catalog, inventory, on='sku', how='inner')
print(f'Matched rows after stripping: {len(fixed_res)}')
""",
            "Apply `.str.strip()` to eliminate leading and trailing whitespace on all join keys.",
            "Database text fields exported from legacy mainframes frequently include fixed-width space padding."
        ),
        (
            5, "Unintended Many-to-Many Cartesian Multiplication",
            """# Broken: Duplicate keys on both sides explode row count
leads = pd.DataFrame({'email': ['a@x.com', 'a@x.com'], 'campaign': ['C1', 'C2']})
deals = pd.DataFrame({'email': ['a@x.com', 'a@x.com'], 'deal_id': ['D1', 'D2']})
bad_res = pd.merge(leads, deals, on='email')
print(f'2 leads x 2 deals produced {len(bad_res)} rows!')
""",
            "Connect marketing leads to resulting sales deals.",
            "Row count explodes to 4 rows ($2 \\times 2$), duplicating deals.",
            "Neither table had unique keys, triggering an unintended Cartesian product.",
            """# Fixed: Deduplicate or aggregate dimension before joining
leads = pd.DataFrame({'email': ['a@x.com', 'a@x.com'], 'campaign': ['C1', 'C2']})
deals = pd.DataFrame({'email': ['a@x.com', 'a@x.com'], 'deal_id': ['D1', 'D2']})
# Aggregate campaigns to list per email
leads_agg = leads.groupby('email')['campaign'].apply(list).reset_index()
fixed_res = pd.merge(deals, leads_agg, on='email', validate='many_to_one')
print(f'Safe M:1 join rows: {len(fixed_res)}')
print(fixed_res)
""",
            "Aggregate the secondary table to unique keys per entity before merging.",
            "Use validate='many_to_one' to catch duplicate dimension keys during development."
        ),
        (
            6, "Column-Wise Concat with Mismatched Indices",
            """# Broken: Concat axis=1 pairs rows by index, not position
df1 = pd.DataFrame({'name': ['Alice', 'Bob']}, index=[0, 1])
df2 = pd.DataFrame({'salary': [85000, 95000]}, index=[1, 2])
bad_res = pd.concat([df1, df2], axis=1)
print(bad_res)
""",
            "Combine employee names and salaries side by side.",
            "Creates 3 rows with NaNs because indices did not match.",
            "pd.concat(axis=1) matches strictly on DataFrame index, not row position.",
            """# Fixed: Reset index before column concat if positional pairing is intended
df1 = pd.DataFrame({'name': ['Alice', 'Bob']}, index=[0, 1])
df2 = pd.DataFrame({'salary': [85000, 95000]}, index=[1, 2])
fixed_res = pd.concat([df1.reset_index(drop=True), df2.reset_index(drop=True)], axis=1)
print(fixed_res)
""",
            "Reset indices using `.reset_index(drop=True)` before horizontal concatenation.",
            "Positional concatenation is fragile; prefer merging on an explicit employee_id whenever possible."
        ),
        (
            7, "Duplicate Index Collision in Row-Wise Concat",
            """# Broken: Row concat without ignore_index creates duplicate index labels
batch1 = pd.DataFrame({'val': [1, 2]}, index=['a', 'b'])
batch2 = pd.DataFrame({'val': [3, 4]}, index=['a', 'b'])
bad_res = pd.concat([batch1, batch2], axis=0)
print(f'Index labels: {bad_res.index.tolist()}')
print('Calling .loc[\"a\"] returns multiple rows:\\n', bad_res.loc['a'])
""",
            "Stack two transactional batches.",
            "Duplicate index labels break downstream `.loc` indexing.",
            "pd.concat preserves original index labels by default.",
            """# Fixed: Use ignore_index=True to reset the index
batch1 = pd.DataFrame({'val': [1, 2]}, index=['a', 'b'])
batch2 = pd.DataFrame({'val': [3, 4]}, index=['a', 'b'])
fixed_res = pd.concat([batch1, batch2], axis=0, ignore_index=True)
print(f'Clean index: {fixed_res.index.tolist()}')
""",
            "Always pass `ignore_index=True` when stacking partitions vertically.",
            "Duplicate index labels cause subtle vectorization and lookup errors in production."
        ),
        (
            8, "validate='one_to_one' Crashing on Dirty Profile Table",
            """# Broken: Duplicate ID in customer profile table crashes merge
cust = pd.DataFrame({'id': [1, 2], 'name': ['Alice', 'Bob']})
prof = pd.DataFrame({'id': [1, 1], 'tier': ['Gold', 'Silver']})
try:
    pd.merge(cust, prof, on='id', validate='one_to_one')
except pd.errors.MergeError as e:
    print('Caught expected validation error:', e)
""",
            "Attach loyalty profile to customer record.",
            "Raises `MergeError: Merge keys are not unique in right dataset`.",
            "`prof` has duplicate keys for `id=1`, violating 1:1 constraint.",
            """# Fixed: Deduplicate profile table keeping latest record
cust = pd.DataFrame({'id': [1, 2], 'name': ['Alice', 'Bob']})
prof = pd.DataFrame({'id': [1, 1], 'tier': ['Gold', 'Silver']})
prof_clean = prof.drop_duplicates(subset=['id'], keep='last')
fixed_res = pd.merge(cust, prof_clean, on='id', validate='one_to_one')
print(fixed_res)
""",
            "Deduplicate the profile table using `.drop_duplicates(subset=['id'])` before merging.",
            "Deduplication policy (keep='first' vs keep='last') must be dictated by business rules."
        ),
        (
            9, "Ambiguous Column Suffix Collision",
            """# Broken: Default _x and _y suffixes create confusing column headers
t1 = pd.DataFrame({'id': [1], 'status': ['Open']})
t2 = pd.DataFrame({'id': [1], 'status': ['Approved']})
bad_res = pd.merge(t1, t2, on='id')
print(bad_res.columns.tolist())
""",
            "Merge order status with payment approval status.",
            "Produces uninformative `status_x` and `status_y` headers.",
            "Pandas automatically disambiguates colliding non-key columns with generic `_x` and `_y`.",
            """# Fixed: Specify explicit, business-meaningful suffixes
t1 = pd.DataFrame({'id': [1], 'status': ['Open']})
t2 = pd.DataFrame({'id': [1], 'status': ['Approved']})
fixed_res = pd.merge(t1, t2, on='id', suffixes=('_order', '_payment'))
print(fixed_res.columns.tolist())
""",
            "Pass explicit descriptive suffixes via `suffixes=('_order', '_payment')`.",
            "Self-documenting column names prevent junior analysts from mixing up order status and payment status."
        ),
        (
            10, "Semi-Join Accidental Column Ingestion",
            """# Broken: Using inner merge for semi-join pollutes table with right columns
orders_sub = pd.DataFrame({'ord_id': [1, 2], 'cust_id': [10, 20], 'amt': [100, 200]})
vip_custs = pd.DataFrame({'cust_id': [10], 'vip_level': ['Tier1'], 'credit_score': [780]})
# Attempting semi-join with inner merge adds unwanted columns
bad_res = pd.merge(orders_sub, vip_custs, on='cust_id', how='inner')
print('Unwanted columns added:', list(bad_res.columns))
""",
            "Filter orders placed by VIP customers without adding VIP columns.",
            "Adds `vip_level` and `credit_score` to orders schema.",
            "An inner merge combines columns from both tables, whereas a semi-join is strictly an existential filter.",
            """# Fixed: Use .isin() to implement pure Semi-Join
orders_sub = pd.DataFrame({'ord_id': [1, 2], 'cust_id': [10, 20], 'amt': [100, 200]})
vip_custs = pd.DataFrame({'cust_id': [10], 'vip_level': ['Tier1'], 'credit_score': [780]})
fixed_res = orders_sub[orders_sub['cust_id'].isin(vip_custs['cust_id'])].copy()
print('Pure semi-join columns preserved:', list(fixed_res.columns))
""",
            "Use `df_a[df_a['key'].isin(df_b['key'])]` for true semi-joins.",
            "Semi-joins preserve table grain and schema while filtering on related entities."
        ),
        (
            11, "Anti-Join Checking Merge Key Instead of indicator",
            """# Broken: Checking key for null after left join when key existed in left
users = pd.DataFrame({'uid': [1, 2, 3]})
active = pd.DataFrame({'uid': [1, 2]})
merged = pd.merge(users, active, on='uid', how='left')
# Broken anti-join: uid is never NaN because it came from users!
bad_anti = merged[merged['uid'].isna()]
print(f'Anti-join found {len(bad_anti)} inactive users (WRONG!)')
""",
            "Find inactive users not present in active table.",
            "Returns 0 rows because `uid` is preserved from the left table.",
            "Left join never produces NaN for columns present in the left table.",
            """# Fixed: Use indicator=True and check for 'left_only'
users = pd.DataFrame({'uid': [1, 2, 3]})
active = pd.DataFrame({'uid': [1, 2]})
fixed_anti = pd.merge(users, active, on='uid', how='left', indicator=True)
inactive_users = fixed_anti[fixed_anti['_merge'] == 'left_only'].drop(columns=['_merge'])
print(f'Correct inactive users found: {len(inactive_users)}')
""",
            "Use `indicator=True` and filter `_merge == 'left_only'`, or use `~users['uid'].isin(active['uid'])`.",
            "Always inspect the right table's non-key columns or `_merge` when auditing missingness in left joins."
        ),
        (
            12, "Right Join Inadvertently Dropping Primary Transactions",
            """# Broken: Right join loses left records when right table is incomplete
transactions = pd.DataFrame({'tx_id': [1, 2, 3], 'cust_id': [10, 20, 30], 'amt': [50, 60, 70]})
loyalty = pd.DataFrame({'cust_id': [10, 20], 'tier': ['Gold', 'Silver']})
# Right join drops transaction 3 because customer 30 is not in loyalty!
bad_res = pd.merge(transactions, loyalty, on='cust_id', how='right')
print(f'Lost transactions! Expected 3, got {len(bad_res)}')
""",
            "Enrich transactions with loyalty tier while keeping all transactions.",
            "Transaction 3 is dropped because customer 30 was not enrolled in loyalty.",
            "`how='right'` keeps all rows from `loyalty`, dropping unmatched rows in `transactions`.",
            """# Fixed: Use Left Join to anchor on transactions
transactions = pd.DataFrame({'tx_id': [1, 2, 3], 'cust_id': [10, 20, 30], 'amt': [50, 60, 70]})
loyalty = pd.DataFrame({'cust_id': [10, 20], 'tier': ['Gold', 'Silver']})
fixed_res = pd.merge(transactions, loyalty, on='cust_id', how='left')
print(f'All transactions preserved: {len(fixed_res)}')
""",
            "Use `how='left'` whenever the left table represents the primary transactional population.",
            "Financial reporting pipelines should almost exclusively anchor on left joins."
        ),
        (
            13, "Index-to-Column Merge Missing right_index=True",
            """# Broken: Merging column to index without right_index raises KeyError
ords = pd.DataFrame({'order_id': [1], 'prod_id': ['P1']})
prods = pd.DataFrame({'price': [19.99]}, index=['P1'])
try:
    pd.merge(ords, prods, left_on='prod_id', right_on='prod_id')
except KeyError as e:
    print('Caught error:', e)
""",
            "Merge order with product catalog indexed by product SKU.",
            "Raises `KeyError: 'prod_id'` because `prod_id` is the index of `prods`, not a column.",
            "When matching against a DataFrame index, `right_index=True` must be specified.",
            """# Fixed: Specify right_index=True
ords = pd.DataFrame({'order_id': [1], 'prod_id': ['P1']})
prods = pd.DataFrame({'price': [19.99]}, index=['P1'])
fixed_res = pd.merge(ords, prods, left_on='prod_id', right_index=True, how='left')
print(fixed_res)
""",
            "Use `left_on='col', right_index=True` to merge a column directly to an index.",
            "Alternatively, call `.reset_index()` on the right DataFrame prior to merging."
        ),
        (
            14, "Accidental Cross Join via None Key",
            """# Broken: Merging without on key when how='cross' was not intended
t_a = pd.DataFrame({'id': [1, 2], 'val': [10, 20]})
t_b = pd.DataFrame({'code': ['X', 'Y'], 'desc': ['Item 1', 'Item 2']})
# In older pandas or without common columns, cross join occurs
bad_res = pd.merge(t_a, t_b, how='cross')
print(f'Accidental cross join produced {len(bad_res)} rows!')
""",
            "Attempt to merge tables without shared column names.",
            "Generates 4 rows ($2 \\times 2$) Cartesian product.",
            "Cross join pairs every row in A with every row in B.",
            """# Fixed: Identify business key and merge with left_on and right_on
t_a = pd.DataFrame({'id': [1, 2], 'val': [10, 20]})
t_b = pd.DataFrame({'item_id': [1, 2], 'desc': ['Item 1', 'Item 2']})
fixed_res = pd.merge(t_a, t_b, left_on='id', right_on='item_id', how='inner')
print(f'Correct relational merge rows: {len(fixed_res)}')
""",
            "Always explicitly specify `on` or `left_on`/`right_on`.",
            "Cross joins should only ever be used intentionally for grid generation or scenario simulation."
        ),
        (
            15, "Mixing Data Grain in Financial KPI Calculations",
            """# Broken: Summing order shipping fee at the line-item grain
ords = pd.DataFrame({'ord_id': [1], 'shipping_fee': [15.00]})
items = pd.DataFrame({'ord_id': [1, 1, 1], 'item': ['A', 'B', 'C']})
m = pd.merge(ords, items, on='ord_id')
print(f'Flawed shipping total: ${m[\"shipping_fee\"].sum():.2f}')
""",
            "Compute total shipping fees collected across all orders.",
            "Calculates \\$45.00 instead of \\$15.00 because shipping fee repeated across 3 line items.",
            "Summing an order-level attribute at the line-item grain multiplies the value by the line count.",
            """# Fixed: Sum shipping fees on the orders table directly
ords = pd.DataFrame({'ord_id': [1], 'shipping_fee': [15.00]})
items = pd.DataFrame({'ord_id': [1, 1, 1], 'item': ['A', 'B', 'C']})
print(f'Correct shipping total: ${ords[\"shipping_fee\"].sum():.2f}')
""",
            "Always aggregate entity attributes at their native table grain.",
            "Never aggregate parent attributes on a child-grain merged table without deduplicating first."
        ),
        (
            16, "Silent Drop of Null Keys in Inner Join",
            """# Broken: Inner join silently drops transactions with null customer_id
tx = pd.DataFrame({'tx_id': [1, 2], 'cust_id': [10, None], 'amt': [100, 200]})
cu = pd.DataFrame({'cust_id': [10, 20], 'name': ['Alice', 'Bob']})
bad_res = pd.merge(tx, cu, on='cust_id', how='inner')
print(f'Lost transactions: {len(bad_res)} of {len(tx)}')
""",
            "Report total transaction revenue.",
            "Transaction 2 (guest checkout with null customer_id) is silently dropped.",
            "In relational joins, `NaN` never equals `NaN`. Inner joins drop all null key rows.",
            """# Fixed: Use Left Join to retain guest checkouts
tx = pd.DataFrame({'tx_id': [1, 2], 'cust_id': [10, None], 'amt': [100, 200]})
cu = pd.DataFrame({'cust_id': [10, 20], 'name': ['Alice', 'Bob']})
fixed_res = pd.merge(tx, cu, on='cust_id', how='left')
print(f'All transactions preserved: {len(fixed_res)}')
print(fixed_res)
""",
            "Use `how='left'` so null-keyed parent transactions are retained.",
            "Fill missing customer attributes with `'Guest Checkout'` or `'Unregistered'`."
        ),
        (
            17, "Overwriting Input DataFrame in In-Place Iterative Merge Loop",
            """# Broken: Re-assigning orders inside loop mutates the original reference
def bad_enrichment(df_base):
    for i in range(2):
        meta = pd.DataFrame({'ord_id': [1], f'feat_{i}': [i*10]})
        df_base = df_base.merge(meta, on='ord_id')
    return df_base
base = pd.DataFrame({'ord_id': [1], 'amt': [50]})
bad_enrichment(base)
""",
            "Enrich DataFrame across multiple iterations without corrupting base state.",
            "Risk of accumulating unwanted columns and side effects across pipeline runs.",
            "Iterative re-assignment can lead to schema drift and difficult debugging.",
            """# Fixed: Explicitly copy DataFrame and chain merges
def clean_enrichment(df_base):
    result = df_base.copy()
    for i in range(2):
        meta = pd.DataFrame({'ord_id': [1], f'feat_{i}': [i*10]})
        result = result.merge(meta, on='ord_id', how='left')
    return result
base = pd.DataFrame({'ord_id': [1], 'amt': [50]})
print(clean_enrichment(base))
""",
            "Always work on an explicit `.copy()` inside data transformation functions.",
            "Keep functions pure: take input DataFrames and return new DataFrames without mutating inputs."
        ),
        (
            18, "Misinterpreting _merge indicator in Outer Joins",
            """# Broken: Checking _merge == 'left_only' on left join without indicator
t1 = pd.DataFrame({'id': [1]})
t2 = pd.DataFrame({'id': [2]})
m = pd.merge(t1, t2, on='id', how='left')
try:
    print(m['_merge'])
except KeyError as e:
    print('KeyError: _merge column only exists when indicator=True is passed!')
""",
            "Audit unmatched rows using `_merge` column.",
            "Raises `KeyError: '_merge'`.",
            "The `_merge` diagnostic column is NOT created unless `indicator=True` is explicitly passed.",
            """# Fixed: Pass indicator=True
t1 = pd.DataFrame({'id': [1]})
t2 = pd.DataFrame({'id': [2]})
fixed_m = pd.merge(t1, t2, on='id', how='left', indicator=True)
print(fixed_m['_merge'].value_counts())
""",
            "Always pass `indicator=True` when debugging join coverage.",
            "Drop the `_merge` column before passing the DataFrame to downstream production systems."
        ),
        (
            19, "Concat axis=0 with Inconsistent Column Casing",
            """# Broken: 'Amount' vs 'amount' creates two separate columns in concat
b1 = pd.DataFrame({'id': [1], 'Amount': [100]})
b2 = pd.DataFrame({'id': [2], 'amount': [200]})
bad_concat = pd.concat([b1, b2], axis=0, ignore_index=True)
print(bad_concat)
""",
            "Stack monthly sales batches into a single DataFrame.",
            "Creates two separate columns `Amount` and `amount` with interleaved NaNs.",
            "Pandas column matching in `pd.concat(axis=0)` is strictly case-sensitive.",
            """# Fixed: Standardize column names to lowercase before concat
b1 = pd.DataFrame({'id': [1], 'Amount': [100]})
b2 = pd.DataFrame({'id': [2], 'amount': [200]})
b1.columns = b1.columns.str.lower()
b2.columns = b2.columns.str.lower()
fixed_concat = pd.concat([b1, b2], axis=0, ignore_index=True)
print(fixed_concat)
""",
            "Normalize all column headers using `.columns.str.lower()` prior to concatenation.",
            "Automated schema validation prevents subtle casing divergence across data batches."
        ),
        (
            20, "Reversed validate Direction Parameter",
            """# Broken: Passing validate='one_to_many' when merging child to parent
orders_mini = pd.DataFrame({'ord': [1, 2], 'cust': [10, 10]})  # Many orders per cust
cust_mini = pd.DataFrame({'cust': [10], 'name': ['Acme']})      # 1 cust
try:
    pd.merge(orders_mini, cust_mini, on='cust', validate='one_to_many')
except pd.errors.MergeError as e:
    print('Caught validation error:', e)
""",
            "Merge orders (Many) with customer profile (One).",
            "Raises `MergeError: Merge keys are not unique in left dataset`.",
            "`orders_mini` is on the left and contains duplicate `cust` values, so `one_to_many` fails.",
            """# Fixed: Use validate='many_to_one' for child-to-parent merge
orders_mini = pd.DataFrame({'ord': [1, 2], 'cust': [10, 10]})
cust_mini = pd.DataFrame({'cust': [10], 'name': ['Acme']})
fixed_m = pd.merge(orders_mini, cust_mini, on='cust', validate='many_to_one')
print('Validation succeeded! Merged rows:', len(fixed_m))
""",
            "Remember: the first word in `validate` refers to the LEFT table, and the second word refers to the RIGHT table.",
            "Left child to right parent is `many_to_one`; left parent to right child is `one_to_many`."
        ),
        (
            21, "Merging Floating Point Keys with Precision Rounding Errors",
            """# Broken: Float rounding errors break equality in merge
df1 = pd.DataFrame({'rate': [0.1 + 0.2], 'val': ['A']})
df2 = pd.DataFrame({'rate': [0.3], 'desc': ['Target']})
bad_m = pd.merge(df1, df2, on='rate')
print(f'Matched rows: {len(bad_m)} (Float 0.3 != 0.30000000000000004)')
""",
            "Merge financial tax brackets based on interest rate.",
            "Produces 0 rows due to IEEE 754 floating point arithmetic imprecision.",
            "`0.1 + 0.2` equals `0.30000000000000004`, which fails exact binary equality comparison with `0.3`.",
            """# Fixed: Round floats or convert to integer basis points before merge
df1 = pd.DataFrame({'rate': [np.round(0.1 + 0.2, 4)], 'val': ['A']})
df2 = pd.DataFrame({'rate': [np.round(0.3, 4)], 'desc': ['Target']})
fixed_m = pd.merge(df1, df2, on='rate')
print(f'Matched rows after rounding: {len(fixed_m)}')
""",
            "Never merge directly on raw floating-point numbers without explicit rounding or integer scaling.",
            "In finance, store currency in integer cents and rates in integer basis points."
        ),
        (
            22, "Multi-Column Merge Key Tuple Mismatch",
            """# Broken: Passing single string instead of list for composite merge
df_a = pd.DataFrame({'dept': [1], 'yr': [2024], 'budget': [1000]})
df_b = pd.DataFrame({'dept': [1], 'yr': [2024], 'spent': [900]})
try:
    # Intending to merge on both columns but passing comma separated string
    pd.merge(df_a, df_b, on='dept, yr')
except KeyError as e:
    print('Caught error:', e)
""",
            "Merge on composite key `['dept', 'yr']`.",
            "Raises `KeyError: 'dept, yr'`.",
            "Composite keys must be passed as a Python list of strings `['dept', 'yr']`, not a single string.",
            """# Fixed: Pass a list of column names
df_a = pd.DataFrame({'dept': [1], 'yr': [2024], 'budget': [1000]})
df_b = pd.DataFrame({'dept': [1], 'yr': [2024], 'spent': [900]})
fixed_m = pd.merge(df_a, df_b, on=['dept', 'yr'])
print(fixed_m)
""",
            "Pass composite keys as a list: `on=['col1', 'col2']`.",
            "Verify all composite key columns exist with identical spelling in both tables."
        ),
        (
            23, "Suffixes Parameter Length Error",
            """# Broken: Passing a single string to suffixes raises ValueError
d1 = pd.DataFrame({'k': [1], 'v': [10]})
d2 = pd.DataFrame({'k': [1], 'v': [20]})
try:
    pd.merge(d1, d2, on='k', suffixes='_left')
except ValueError as e:
    print('Caught error:', e)
""",
            "Disambiguate overlapping column `v`.",
            "Raises `ValueError: suffixes must be a tuple of 2 strings`.",
            "`suffixes` requires a tuple or list of exactly two strings `('_left', '_right')`.",
            """# Fixed: Pass a 2-tuple of strings
d1 = pd.DataFrame({'k': [1], 'v': [10]})
d2 = pd.DataFrame({'k': [1], 'v': [20]})
fixed_m = pd.merge(d1, d2, on='k', suffixes=('_left', '_right'))
print(fixed_m.columns.tolist())
""",
            "Always pass a tuple of two strings to `suffixes`: `suffixes=('_left', '_right')`.",
            "If only one table needs a suffix, pass an empty string for the other: `suffixes=('', '_audit')`."
        ),
        (
            24, "Premature reset_index Destroying Alignment in Concat axis=1",
            """# Broken: Resetting index on one table breaks horizontal alignment
idx = ['Store_A', 'Store_B']
t1 = pd.DataFrame({'rev': [100, 200]}, index=idx)
t2 = pd.DataFrame({'cost': [60, 140]}, index=idx)
# Resetting index on t1 alone creates RangeIndex(0,2) while t2 has Store_A, Store_B
bad_concat = pd.concat([t1.reset_index(drop=True), t2], axis=1)
print(bad_concat)
""",
            "Combine revenue and cost for stores side by side.",
            "Creates 4 rows with NaNs because one table had integer index and the other had string index.",
            "Concat axis=1 requires identical index types and values to pair rows horizontally.",
            """# Fixed: Preserve store index on both tables
idx = ['Store_A', 'Store_B']
t1 = pd.DataFrame({'rev': [100, 200]}, index=idx)
t2 = pd.DataFrame({'cost': [60, 140]}, index=idx)
fixed_concat = pd.concat([t1, t2], axis=1)
print(fixed_concat)
""",
            "Ensure both DataFrames share the exact same index before concatenating along `axis=1`.",
            "Never reset the index of only one DataFrame prior to column concatenation."
        ),
        (
            25, "Duplicate Column Names After left_on/right_on Merge",
            """# Broken: Both key columns retained in result
orders_ex = pd.DataFrame({'ord': [1], 'cust_id': [10]})
cust_ex = pd.DataFrame({'client_id': [10], 'name': ['Acme']})
m = pd.merge(orders_ex, cust_ex, left_on='cust_id', right_on='client_id')
print('Redundant key present:', 'client_id' in m.columns)
""",
            "Cleanly merge orders and clients.",
            "Output contains both `cust_id` and `client_id`, cluttering schema.",
            "Pandas retains both keys when `left_on` and `right_on` are different names.",
            """# Fixed: Explicitly drop redundant right key column
orders_ex = pd.DataFrame({'ord': [1], 'cust_id': [10]})
cust_ex = pd.DataFrame({'client_id': [10], 'name': ['Acme']})
clean_m = pd.merge(orders_ex, cust_ex, left_on='cust_id', right_on='client_id').drop(columns=['client_id'])
print(clean_m.columns.tolist())
""",
            "Always chain `.drop(columns=['right_key'])` after merging on different key names.",
            "Keeping redundant keys confuses downstream models and wastes memory."
        ),
        (
            26, "Date-Only Merge on Multi-Customer Transaction Log",
            """# Broken: Merging on date alone matches every customer with every other customer
t1 = pd.DataFrame({'date': ['2024-01-01', '2024-01-01'], 'cust': ['C1', 'C2'], 'sales': [100, 200]})
t2 = pd.DataFrame({'date': ['2024-01-01', '2024-01-01'], 'cust': ['C1', 'C2'], 'returns': [10, 20]})
# Intending to merge customer transactions, but merging on date only
bad_m = pd.merge(t1, t2, on='date')
print(f'Unintended cross-customer match produced {len(bad_m)} rows!')
""",
            "Match customer sales with customer returns on each date.",
            "Produces 4 rows ($2 \\times 2$), matching Customer 1's sales with Customer 2's returns!",
            "Merging on date alone ignores the customer dimension, cross-joining all events on that day.",
            """# Fixed: Merge on composite key ['date', 'cust']
t1 = pd.DataFrame({'date': ['2024-01-01', '2024-01-01'], 'cust': ['C1', 'C2'], 'sales': [100, 200]})
t2 = pd.DataFrame({'date': ['2024-01-01', '2024-01-01'], 'cust': ['C1', 'C2'], 'returns': [10, 20]})
fixed_m = pd.merge(t1, t2, on=['date', 'cust'], how='inner')
print(fixed_m)
""",
            "Merge on composite keys `['date', 'cust']` to constrain matching to the correct entity on that date.",
            "Verify entity boundaries when merging transactional event logs."
        ),
        (
            27, "Averaging Pre-Calculated Customer Averages on Line-Item Grain",
            """# Broken: Flawed unweighted average across line items
# Suppose customer A buys 1 item at $10. Customer B buys 3 items at $90 each.
m_df = pd.DataFrame({'cust': ['A', 'B', 'B', 'B'], 'cust_score': [10, 90, 90, 90]})
# Naive mean on line items over-weights customer B by 3x!
flawed_mean = m_df['cust_score'].mean()
print(f'Flawed line-item mean: {flawed_mean:.1f}')
""",
            "Calculate average customer score.",
            "Calculates 70.0 instead of $(10 + 90)/2 = 50.0$.",
            "Customer B has 3 rows in the merged dataset, so their score is counted 3 times in the average.",
            """# Fixed: Deduplicate to customer grain before computing mean
m_df = pd.DataFrame({'cust': ['A', 'B', 'B', 'B'], 'cust_score': [10, 90, 90, 90]})
correct_mean = m_df[['cust', 'cust_score']].drop_duplicates()['cust_score'].mean()
print(f'Correct customer-level mean: {correct_mean:.1f}')
""",
            "Deduplicate to the entity's native grain before calculating summary statistics.",
            "Never average customer-level attributes across transaction line items."
        ),
        (
            28, "Failing verify_integrity on Disjoint Shards",
            """# Broken: Overlapping record ID in regional shards crashes pipeline
shard_east = pd.DataFrame({'amt': [100]}, index=['TX_1001'])
shard_west = pd.DataFrame({'amt': [200]}, index=['TX_1001'])  # Collision!
try:
    pd.concat([shard_east, shard_west], verify_integrity=True)
except ValueError as e:
    print('Caught shard collision:', e)
""",
            "Combine regional transaction shards expecting disjoint transaction IDs.",
            "Raises `ValueError: Indexes have overlapping values`.",
            "A duplicate transaction ID exists across regional databases.",
            """# Fixed: Log collision, prefix shard ID, or investigate duplicate
shard_east = pd.DataFrame({'amt': [100]}, index=['EAST_TX_1001'])
shard_west = pd.DataFrame({'amt': [200]}, index=['WEST_TX_1001'])
fixed_stack = pd.concat([shard_east, shard_west], verify_integrity=True)
print('Shards combined cleanly with prefixed IDs:', fixed_stack.index.tolist())
""",
            "Use namespacing or composite keys to prevent key collisions across distributed shards.",
            "verify_integrity=True is your safety net against silent key collisions across partitions."
        ),
        (
            29, "Ignoring Index when Row Sequence Represented Time Order",
            """# Broken: ignore_index=True erases chronological datetime index
dates = pd.date_range('2024-01-01', periods=2)
ts1 = pd.DataFrame({'price': [10, 11]}, index=dates)
ts2 = pd.DataFrame({'price': [12, 13]}, index=dates + pd.Timedelta(days=2))
# Using ignore_index=True destroys the time index!
bad_ts = pd.concat([ts1, ts2], ignore_index=True)
print('Lost datetime index:\\n', bad_ts)
""",
            "Combine time-series partitions while preserving chronological datetime index.",
            "Datetime index is replaced by meaningless RangeIndex integers 0, 1, 2, 3.",
            "`ignore_index=True` explicitly discards the original index.",
            """# Fixed: Preserve datetime index and sort by index
dates = pd.date_range('2024-01-01', periods=2)
ts1 = pd.DataFrame({'price': [10, 11]}, index=dates)
ts2 = pd.DataFrame({'price': [12, 13]}, index=dates + pd.Timedelta(days=2))
fixed_ts = pd.concat([ts1, ts2], axis=0, ignore_index=False).sort_index()
print('Preserved DatetimeIndex:\\n', fixed_ts)
""",
            "Do NOT use `ignore_index=True` when the index contains meaningful domain data like DatetimeIndex.",
            "Always call `.sort_index()` after concatenating time-series slices to restore monotonic order."
        ),
        (
            30, "Unvalidated Join on Corrupted Bridge Table",
            """# Broken: Merging on dirty bridge table with duplicate relationships
orders_b = pd.DataFrame({'order_id': [1, 2]})
bridge_corrupt = pd.DataFrame({'order_id': [1, 1, 2], 'prod_id': ['P1', 'P1', 'P2']})  # Duplicate row 1!
# Bridge table has redundant duplicate line items
bad_m = pd.merge(orders_b, bridge_corrupt, on='order_id')
print(f'Corrupted bridge produced duplicate line items: {len(bad_m)} rows')
""",
            "Connect orders to products via junction bridge table.",
            "Order 1 is linked to Product P1 twice, duplicating line revenue.",
            "Bridge table contained duplicate `(order_id, prod_id)` composite keys.",
            """# Fixed: Deduplicate bridge table before joining
orders_b = pd.DataFrame({'order_id': [1, 2]})
bridge_corrupt = pd.DataFrame({'order_id': [1, 1, 2], 'prod_id': ['P1', 'P1', 'P2']})
bridge_clean = bridge_corrupt.drop_duplicates(subset=['order_id', 'prod_id'])
fixed_m = pd.merge(orders_b, bridge_clean, on='order_id', validate='one_to_many')
print(f'Clean bridge merge: {len(fixed_m)} rows')
print(fixed_m)
""",
            "Always audit bridge tables for composite key uniqueness (`df.duplicated(subset=[...]).sum() == 0`).",
            "Bridge tables are the structural glue of relational databases; corrupted bridges corrupt all downstream joins."
        )
    ]

    for item in debugging_cases:
        num, title, broken, expected, problem, diag, fixed, expl, lesson = item
        md = f"""### Case {num:02d}: {title}
* **Expected Behavior**: {expected}
* **The Problem**: {problem}
* **Clinical Diagnosis**: {diag}

#### Broken Code:
```python
{broken}
```

<details>
<summary>👉 Click to Reveal Verified Bug Fix & Engineering Lesson</summary>

#### Correct Code:
```python
{fixed}
```

#### Explanation:
{expl}

#### 💡 Professional Lesson:
> {lesson}
</details>
"""
        cells.append(('markdown', md))

        code = f"""# [TEST] Debugging Case {num:02d}: {title}
{fixed}
"""
        cells.append(('code', code))

    return cells
