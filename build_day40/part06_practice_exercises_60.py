"""
part06_practice_exercises_60.py - Week 6 Day 40
Section 51: 60 Comprehensive Practice Exercises across 8 distinct categories:
- Keys & Relationships (8)
- Merge Operations & Join Types (15)
- Join Mechanics & Indexes (7)
- Concatenation & Alignment (8)
- Validation & Integrity (8)
- Unmatched Records & Set Operations (5)
- Row Multiplication & Cartesian Prevention (5)
- Multi-Table Analytical Workflows (4)
Each contains Objective, Business Problem, Starter Code, Hint, Expected Result,
Complete Solution, Explanation, and Professional Insight.
"""

def get_cells():
    cells = []

    cells.append(('markdown', r"""---
# 🏋️ 51. 60 In-Depth Practice Exercises

Mastery of relational data integration requires rigorous practice across edge cases, dirty keys, schema mismatches, and multi-table business questions.

Below are **60 comprehensive practice problems** strictly organized across the 8 core relational categories:
1. **Keys & Relationships** (Ex 1–8)
2. **Merge Operations & Join Types** (Ex 9–23)
3. **Join Mechanics & Indexes** (Ex 24–30)
4. **Concatenation & Alignment** (Ex 31–38)
5. **Validation & Integrity** (Ex 39–46)
6. **Unmatched Records & Set Operations** (Ex 47–51)
7. **Row Multiplication & Cartesian Prevention** (Ex 52–56)
8. **Multi-Table Analytical Workflows** (Ex 57–60)

Every exercise follows our strict 8-point professional format.
"""))

    exercises_data = [
        # ======================================================================
        # Category 1: Keys & Relationships (8 exercises)
        # ======================================================================
        (
            1, "Keys & Relationships", "Primary Key Uniqueness Check",
            "Verify whether `customer_id` in the `customers` table is a mathematically valid Primary Key.",
            "is_unique = customers['customer_id']...",
            "Use .is_unique and check if .duplicated().sum() == 0 and .isna().sum() == 0.",
            "Boolean True confirming 0 duplicates and 0 nulls across 5,000 customers.",
            "is_uniq = customers['customer_id'].is_unique\nnull_cnt = customers['customer_id'].isna().sum()\nprint(f'Customer PK Valid: {is_uniq} (Nulls: {null_cnt})')",
            "A column can only serve as a Primary Key if it is 100% unique and strictly non-null.",
            "Always assert is_unique in production ingestion scripts to fail fast on corrupted primary keys."
        ),
        (
            2, "Keys & Relationships", "Foreign Key Referential Match Rate",
            "Calculate what percentage of foreign keys in `orders['customer_id']` successfully match an existing customer in `customers`.",
            "match_rate = orders['customer_id'].isin(...).mean() * 100",
            "Use .isin(customers['customer_id']) and compute the mean multiplied by 100.",
            "Match rate of approximately 99.40% (since 150 out of 25,000 orders are orphans).",
            "match_pct = orders['customer_id'].isin(customers['customer_id']).mean() * 100\nprint(f'Order FK Match Rate: {match_pct:.2f}%')",
            ".isin() returns a boolean Series. Taking the mean gives the proportion of matching records.",
            "In financial systems, a match rate below 100% indicates referential integrity violation requiring investigation."
        ),
        (
            3, "Keys & Relationships", "Detecting Orphan Child Records",
            "Extract all order records from `orders` that have an orphan `customer_id` (not present in `customers`).",
            "orphan_orders = orders[~orders['customer_id'].isin(...)]",
            "Use boolean negation ~ with .isin(customers['customer_id']).",
            "DataFrame with exactly 150 orphan order rows.",
            "orphan_ords = orders[~orders['customer_id'].isin(customers['customer_id'])]\nprint(f'Orphan Orders Found: {len(orphan_ords)}')\nprint(orphan_ords.head(3))",
            "The tilde ~ operator inverts the boolean mask, selecting only rows where the customer ID is absent from the parent table.",
            "Orphan records must be routed to a dead-letter queue (DLQ) rather than silently dropped in production."
        ),
        (
            4, "Keys & Relationships", "Composite Key Uniqueness",
            "Check if `(order_id, product_id)` forms a valid composite primary key in `order_items`.",
            "dup_composite = order_items.duplicated(subset=['order_id', 'product_id']).sum()",
            "Pass the list of key columns to .duplicated(subset=[...]) and sum.",
            "0 duplicates, confirming (order_id, product_id) is a unique composite key.",
            "dup_comp = order_items.duplicated(subset=['order_id', 'product_id']).sum()\nprint(f'Composite Key Duplicates: {dup_comp}')",
            "When no single column is unique, a combination of columns can form a composite primary key.",
            "If an order could contain the same product on multiple lines, a surrogate line_item_id is required."
        ),
        (
            5, "Keys & Relationships", "Detecting Duplicate Business Keys",
            "Identify if any product names in `products` are shared across different brands or categories.",
            "dup_names = products[products['product_name'].duplicated(keep=False)]",
            "Use .duplicated(subset=['product_name'], keep=False) to flag all duplicate occurrences.",
            "Count and sample of products sharing the exact same product name.",
            "dup_names = products[products['product_name'].duplicated(keep=False)]\nprint(f'Products with duplicate names: {len(dup_names)}')",
            "keep=False marks all occurrences of duplicate values, enabling inspection of both originals and copies.",
            "Natural business keys like product names often collide; always use synthetic SKUs (e.g. PROD_0001) as PKs."
        ),
        (
            6, "Keys & Relationships", "Natural to Surrogate Key Transformation",
            "Create a synthetic integer surrogate key `cust_surrogate_id` for `customers` using `range(1, len(customers) + 1)`.",
            "customers['cust_surrogate_id'] = range(1, len(customers) + 1)",
            "Assign range(1, len(df) + 1) to a new column.",
            "customers DataFrame with a new integer primary key from 1 to 5,000.",
            "customers['cust_surrogate_id'] = np.arange(1, len(customers) + 1)\nprint(f'Surrogate key created. Max: {customers[\"cust_surrogate_id\"].max()}')",
            "Surrogate keys decouple the internal database identity from external business or natural identifiers.",
            "Integer surrogate keys drastically improve join performance in relational database engines."
        ),
        (
            7, "Keys & Relationships", "Parent-Child Cardinality Ratio",
            "Calculate the average number of orders placed per active customer in `orders`.",
            "orders_per_cust = orders.groupby('customer_id').size().mean()",
            "Group orders by customer_id, get .size(), and compute .mean().",
            "Average of approximately 5.2 orders per active customer.",
            "avg_ords = orders.groupby('customer_id').size().mean()\nprint(f'Average Orders per Customer: {avg_ords:.2f}')",
            "Measures the empirical multiplicity of the 1:M relationship between customers and orders.",
            "A high ratio indicates repeat purchase behavior and strong customer retention."
        ),
        (
            8, "Keys & Relationships", "Null Foreign Key Audit",
            "Audit `orders` to verify that no orders have a null `customer_id`.",
            "null_cust_orders = orders['customer_id'].isna().sum()",
            "Use .isna().sum() on orders['customer_id'].",
            "0 null customer_ids in the orders table.",
            "null_fks = orders['customer_id'].isna().sum()\nprint(f'Null Foreign Keys in Orders: {null_fks}')\nassert null_fks == 0",
            "A non-nullable foreign key constraint ensures that every order is tied to an identity.",
            "Null foreign keys can represent guest checkouts or corrupted ingestion payloads."
        ),

        # ======================================================================
        # Category 2: Merge Operations & Join Types (15 exercises)
        # ======================================================================
        (
            9, "Merge Operations", "Basic Inner Join",
            "Merge `orders` and `customers` on `customer_id` using an inner join and extract `order_id` and `customer_name`.",
            "pd.merge(orders[['order_id', 'customer_id']], customers[['customer_id', 'customer_name']], on='customer_id', how='inner')",
            "Specify how='inner' and select the target columns.",
            "DataFrame with 24,850 rows containing order_id, customer_id, and customer_name.",
            "ex9 = pd.merge(orders[['order_id', 'customer_id']], customers[['customer_id', 'customer_name']], on='customer_id', how='inner')\nprint(f'Inner Join Rows: {len(ex9):,d}')\nprint(ex9.head(2))",
            "Inner join keeps only records where customer_id exists in both tables, dropping orphan orders.",
            "Inner join is ideal when analysis requires complete attribute data from both entities."
        ),
        (
            10, "Merge Operations", "Left Join Preserving All Orders",
            "Left join `orders` with `marketing` on `customer_id` to attach campaign attribution to each order.",
            "pd.merge(orders, marketing[['customer_id', 'campaign', 'channel']], on='customer_id', how='left')",
            "Use how='left' so all 25,000 orders are preserved.",
            "DataFrame with exactly 25,000 rows; orders without marketing have NaN for campaign.",
            "ex10 = pd.merge(orders, marketing[['customer_id', 'campaign', 'channel']], on='customer_id', how='left')\nprint(f'Left Join Rows: {len(ex10):,d}')\nassert len(ex10) == len(orders)",
            "A left join guarantees that the left DataFrame's row count and transactions are preserved.",
            "Always use left join when calculating total transactional volume or revenue."
        ),
        (
            11, "Merge Operations", "Full Outer Join for Audience Reach",
            "Perform a full outer join between `customers` and `marketing` on `customer_id` with `indicator=True`.",
            "pd.merge(customers[['customer_id', 'customer_name']], marketing[['customer_id', 'campaign']], on='customer_id', how='outer', indicator=True)",
            "Specify how='outer' and indicator=True.",
            "DataFrame containing both registered customers and unconverted marketing leads.",
            "ex11 = pd.merge(customers[['customer_id', 'customer_name']], marketing[['customer_id', 'campaign']], on='customer_id', how='outer', indicator=True)\nprint(ex11['_merge'].value_counts())",
            "Full outer join preserves records from both tables, populating missing sides with NaNs.",
            "Outer joins are essential for identifying gaps between CRM databases and marketing lead pools."
        ),
        (
            12, "Merge Operations", "Right Join Reversal via Left Join",
            "Rewrite `pd.merge(orders, customers, on='customer_id', how='right')` as a clean Left Join.",
            "pd.merge(customers, orders, on='customer_id', how='left')",
            "Swap table order and change how='right' to how='left'.",
            "DataFrame starting with customers as anchor, preserving all customers.",
            "ex12 = pd.merge(customers, orders, on='customer_id', how='left')\nprint(f'Reversed Left Join Rows: {len(ex12):,d}')\nprint(f'Inactive Customers (Order is NaN): {ex12[\"order_id\"].isna().sum()}')",
            "Swapping table arguments turns a right join into an identical left join that reads naturally left-to-right.",
            "Standardizing on left joins makes code reviews significantly easier for engineering teams."
        ),
        (
            13, "Merge Operations", "Merge with Different Key Names",
            "Merge `orders` with a customer subset where `customer_id` has been renamed to `client_code`.",
            "pd.merge(orders, cust_renamed, left_on='customer_id', right_on='client_code', how='inner')",
            "Use left_on='customer_id' and right_on='client_code'.",
            "DataFrame with both key columns present.",
            "cust_renamed = customers[['customer_id', 'customer_name']].rename(columns={'customer_id': 'client_code'})\nex13 = pd.merge(orders[['order_id', 'customer_id']], cust_renamed, left_on='customer_id', right_on='client_code', how='inner')\nprint(f'Merged cols: {list(ex13.columns)}')",
            "When key names differ, left_on and right_on allow matching while retaining both column names in the output.",
            "Always drop the redundant right key column immediately after merging to prevent confusion."
        ),
        (
            14, "Merge Operations", "Dropping Redundant Right Key",
            "Drop the redundant `client_code` column from the previous exercise output.",
            "ex13_clean = ex13.drop(columns=['client_code'])",
            "Use .drop(columns=['client_code']).",
            "DataFrame without the redundant client_code column.",
            "ex14 = ex13.drop(columns=['client_code'])\nprint(f'Cleaned cols: {list(ex14.columns)}')",
            ".drop(columns=[...]) cleanly removes unnecessary columns without affecting the remaining data.",
            "Failing to drop redundant keys clutters memory and can cause collision errors in subsequent joins."
        ),
        (
            15, "Merge Operations", "Composite Key Merge",
            "Merge two DataFrames containing daily regional sales and daily regional marketing spend on `['date', 'region']`.",
            "pd.merge(sales_df, spend_df, on=['date', 'region'], how='inner')",
            "Pass a list of both columns to the on parameter.",
            "DataFrame aligned by both date and geographic region.",
            "d_sales = pd.DataFrame({'date': ['2024-05-01', '2024-05-01'], 'region': ['East', 'West'], 'sales': [12000, 15000]})\nd_spend = pd.DataFrame({'date': ['2024-05-01', '2024-05-01'], 'region': ['East', 'West'], 'spend': [2000, 2500]})\nex15 = pd.merge(d_sales, d_spend, on=['date', 'region'])\nprint(ex15)",
            "Composite keys match rows only when ALL specified key columns have identical values.",
            "Composite merges prevent accidental Cartesian blowups when data is partitioned across multiple dimensions."
        ),
        (
            16, "Merge Operations", "Merging Dirty String Keys with Whitespace",
            "Fix a merge failure caused by leading/trailing whitespaces in one table's key column.",
            "df_dirty['key'] = df_dirty['key'].str.strip()",
            "Call .str.strip() on the string key before calling pd.merge().",
            "Clean inner join matching 100% of rows.",
            "df_clean_key = pd.DataFrame({'code': ['A101', 'B202'], 'val': [10, 20]})\ndf_dirty_key = pd.DataFrame({'code': ['A101 ', ' B202'], 'desc': ['Item 1', 'Item 2']})\ndf_dirty_key['code'] = df_dirty_key['code'].str.strip()\nex16 = pd.merge(df_clean_key, df_dirty_key, on='code')\nprint(f'Matched rows: {len(ex16)}')",
            "Whitespace discrepancies like 'A101 ' vs 'A101' cause silent inner join drops in string matching.",
            "Always strip and uppercase string keys during the data cleaning stage before merging."
        ),
        (
            17, "Merge Operations", "Case-Insensitive String Key Merge",
            "Perform a successful merge between tables where one key is lowercase and the other is uppercase.",
            "table_b['code'] = table_b['code'].str.upper()",
            "Normalize both key columns to uppercase using .str.upper().",
            "Merged DataFrame with matching codes.",
            "t_a = pd.DataFrame({'code': ['PROD_01', 'PROD_02'], 'stock': [100, 200]})\nt_b = pd.DataFrame({'code': ['prod_01', 'prod_02'], 'tag': ['tech', 'home']})\nt_b['code'] = t_b['code'].str.upper()\nex17 = pd.merge(t_a, t_b, on='code')\nprint(ex17)",
            "Python string equality is strictly case-sensitive. 'abc' != 'ABC'.",
            "Standardizing string casing is a mandatory pre-merge normalization rule."
        ),
        (
            18, "Merge Operations", "Cross Join for Scenario Simulation",
            "Generate an exhaustive Cartesian product of 3 discount levels `[0.05, 0.10, 0.20]` and 4 product categories using `how='cross'`.",
            "pd.merge(categories_df, discounts_df, how='cross')",
            "Specify how='cross' with no 'on' key.",
            "DataFrame with exactly 4 x 3 = 12 simulation rows.",
            "cats_df = pd.DataFrame({'category': ['Electronics', 'Apparel', 'Home', 'Books']})\ndiscs_df = pd.DataFrame({'discount_rate': [0.05, 0.10, 0.20]})\nex18 = pd.merge(cats_df, discs_df, how='cross')\nprint(f'Cross Join Rows: {len(ex18)}')\nprint(ex18.head(4))",
            "A cross join produces the Cartesian product of two tables, matching every row in A with every row in B.",
            "Use cross joins for grid searches, rate cards, and pricing simulations, but beware of memory explosion on large tables."
        ),
        (
            19, "Merge Operations", "Inner Join on Filtered Subsets",
            "Merge only 'Completed' orders with 'Corporate' customer segment.",
            "pd.merge(orders[orders['order_status'] == 'Completed'], customers[customers['customer_segment'] == 'Corporate'], on='customer_id', how='inner')",
            "Filter both DataFrames inside pd.merge() or beforehand.",
            "Filtered merged DataFrame containing only completed corporate orders.",
            "comp_ords = orders[orders['order_status'] == 'Completed']\ncorp_custs = customers[customers['customer_segment'] == 'Corporate']\nex19 = pd.merge(comp_ords, corp_custs, on='customer_id', how='inner')\nprint(f'Completed Corporate Orders: {len(ex19):,d}')",
            "Filtering DataFrames before merging reduces memory usage and execution time drastically.",
            "In SQL, pushdown predicates filter tables before the join execution."
        ),
        (
            20, "Merge Operations", "Controlling Suffixes on Duplicate Columns",
            "Merge `orders` with `customers` on `customer_id` where both tables have a `city` column, using suffixes `('_order', '_customer')`.",
            "pd.merge(orders[['order_id', 'customer_id', 'shipping_city']].rename(columns={'shipping_city': 'city'}), customers[['customer_id', 'city']], on='customer_id', suffixes=('_order', '_customer'))",
            "Pass a tuple of two strings to suffixes=.",
            "DataFrame with city_order and city_customer columns.",
            "ord_city = orders[['order_id', 'customer_id', 'shipping_city']].rename(columns={'shipping_city': 'city'}).head(5)\ncust_city = customers[['customer_id', 'city']].head(5)\nex20 = pd.merge(ord_city, cust_city, on='customer_id', suffixes=('_order', '_customer'))\nprint(f'Disambiguated columns: {list(ex20.columns)}')",
            "Providing explicit suffixes eliminates ambiguous _x and _y column names.",
            "Explicit suffixes document the lineage of every attribute directly in the column header."
        ),
        (
            21, "Merge Operations", "Chained Sequential Multi-Table Merge",
            "Chain a 3-table merge using method chaining: `orders` -> `customers` -> `marketing`.",
            "orders.head(100).merge(customers, on='customer_id', how='left').merge(marketing, on='customer_id', how='left')",
            "Call .merge() sequentially on the resulting DataFrame.",
            "DataFrame with columns from all three tables.",
            "ex21 = orders.head(100).merge(customers[['customer_id', 'customer_name', 'region']], on='customer_id', how='left').merge(marketing[['customer_id', 'channel']], on='customer_id', how='left')\nprint(f'Chained Merge Rows: {len(ex21)}, Cols: {len(ex21.columns)}')",
            "Method chaining with .merge() enables clean, fluent data transformation pipelines.",
            "Keep intermediate selections tight to avoid accumulating hundreds of unwanted columns."
        ),
        (
            22, "Merge Operations", "Monthly Cohort Date Truncation Merge",
            "Merge monthly order counts with monthly marketing spend on year-month periods.",
            "pd.merge(monthly_orders, monthly_spend, on='year_month', how='inner')",
            "Convert dates to period 'M' using .dt.to_period('M') before merging.",
            "Merged DataFrame showing monthly orders alongside monthly marketing budget.",
            "ord_m = orders.assign(year_month=orders['order_date'].dt.to_period('M')).groupby('year_month').size().rename('order_count').reset_index()\nmkt_m = pd.DataFrame({'year_month': pd.period_range('2024-01', periods=12, freq='M'), 'budget': rng.integers(20000, 50000, size=12)})\nex22 = pd.merge(ord_m, mkt_m, on='year_month', how='inner')\nprint(ex22.head(3))",
            "dt.to_period('M') creates a standardized monthly period key that cleanly aligns time-series tables.",
            "Period-based merges are fundamental to financial cohort and marketing attribution analysis."
        ),
        (
            23, "Merge Operations", "Merging on Binned Numeric Ranges",
            "Merge customer demographic generations (Gen Z, Millennial, Gen X, Boomer) based on customer age using `pd.cut()` and merge.",
            "pd.merge(customers, age_brackets, on='age_group', how='left')",
            "Use pd.cut() to assign age categories, then merge with generation metadata.",
            "Customers DataFrame enriched with generation marketing personas.",
            "age_bins = [0, 27, 43, 59, 100]\nage_labels = ['Gen Z', 'Millennial', 'Gen X', 'Boomer']\ncust_gen = customers.assign(generation=pd.cut(customers['age'], bins=age_bins, labels=age_labels))\nprint(cust_gen['generation'].value_counts())",
            "pd.cut() discretizes continuous numeric variables into categorical buckets for demographic joins.",
            "Always set right=True or right=False explicitly to document interval boundary behavior."
        ),

        # ======================================================================
        # Category 3: Join Mechanics & Indexes (7 exercises)
        # ======================================================================
        (
            24, "Join Mechanics", "Index-to-Index Join with DataFrame.join()",
            "Join two DataFrames indexed by `customer_id` using `.join()`.",
            "df1.join(df2, how='inner')",
            "Ensure both DataFrames have customer_id as their index, then call .join().",
            "Joined DataFrame with index customer_id.",
            "df_a = customers.set_index('customer_id')[['customer_name', 'city']].head(5)\ndf_b = marketing.set_index('customer_id')[['channel', 'acquisition_cost']].head(5)\nex24 = df_a.join(df_b, how='left')\nprint(ex24)",
            "DataFrame.join() defaults to left join and matches directly on indices.",
            ".join() is concise and fast when DataFrames are already indexed by entity ID."
        ),
        (
            25, "Join Mechanics", "Column-to-Index Join with DataFrame.join(on=...)",
            "Join `orders` (with `customer_id` column) to `customers` (indexed by `customer_id`) using `orders.join(customers_indexed, on='customer_id')`.",
            "orders.head(10).join(customers.set_index('customer_id'), on='customer_id', how='left')",
            "Use on='customer_id' with .join() when the left table has a column and the right table is indexed.",
            "DataFrame with orders enriched with customer attributes.",
            "cust_idx = customers.set_index('customer_id')[['customer_name', 'customer_segment']]\nex25 = orders.head(5).join(cust_idx, on='customer_id', how='left')\nprint(ex25[['order_id', 'customer_id', 'customer_name', 'customer_segment']])",
            "The on parameter in .join() specifies a column in the left DataFrame to match against the index of the right.",
            "This pattern avoids setting and resetting indices on large transactional tables."
        ),
        (
            26, "Join Mechanics", "Multi-Table Join on Shared Index",
            "Join three separate DataFrames sharing the same index in a single `.join()` call.",
            "df_main.join([df_sub1, df_sub2])",
            "Pass a list of DataFrames to .join().",
            "Single consolidated DataFrame containing columns from all three tables.",
            "base_idx = customers.set_index('customer_id').head(5)\nt1 = pd.DataFrame({'score_a': [85, 90, 78, 92, 88]}, index=base_idx.index)\nt2 = pd.DataFrame({'score_b': [1.2, 3.4, 2.1, 4.0, 3.1]}, index=base_idx.index)\nex26 = base_idx[['customer_name']].join([t1, t2])\nprint(ex26)",
            "DataFrame.join() can accept a list of DataFrames for fast multi-table index merging.",
            "All DataFrames in the list must share compatible indices and non-overlapping column names."
        ),
        (
            27, "Join Mechanics", "Resolving Column Collisions in .join()",
            "Use `lsuffix` and `rsuffix` in `DataFrame.join()` to resolve overlapping column `status`.",
            "df1.join(df2, lsuffix='_left', rsuffix='_right')",
            "Specify lsuffix and rsuffix arguments.",
            "DataFrame with disambiguated columns status_left and status_right.",
            "d1 = pd.DataFrame({'status': ['Active', 'Pending']}, index=['C1', 'C2'])\nd2 = pd.DataFrame({'status': ['Verified', 'Unverified']}, index=['C1', 'C2'])\nex27 = d1.join(d2, lsuffix='_account', rsuffix='_kyc')\nprint(ex27)",
            "Without suffixes, .join() raises a ValueError when column names collide.",
            "Always provide meaningful suffixes reflecting the business domain of each table."
        ),
        (
            28, "Join Mechanics", "Column to Right Index Merge with pd.merge()",
            "Merge `order_items` column `product_id` to `products` index using `left_on='product_id'` and `right_index=True` in `pd.merge()`.",
            "pd.merge(order_items.head(5), products.set_index('product_id'), left_on='product_id', right_index=True)",
            "Use left_on='product_id' and right_index=True.",
            "Order items enriched with product catalog attributes.",
            "prod_idx = products.set_index('product_id')[['product_name', 'unit_price']]\nex28 = pd.merge(order_items.head(5), prod_idx, left_on='product_id', right_index=True, how='left')\nprint(ex28[['order_id', 'product_id', 'product_name', 'unit_price']])",
            "pd.merge() allows mixing regular columns on the left with an index on the right.",
            "This gives the flexibility of merge while leveraging the speed of an indexed lookup table."
        ),
        (
            29, "Join Mechanics", "Joining on MultiIndex Levels",
            "Join a regional sales DataFrame to a regional target DataFrame indexed by `(region, year)`.",
            "pd.merge(sales_multi, target_multi, left_index=True, right_index=True)",
            "Set left_index=True and right_index=True on DataFrames sharing a MultiIndex.",
            "DataFrame joined along hierarchical MultiIndex levels.",
            "midx = pd.MultiIndex.from_tuples([('East', 2024), ('West', 2024)], names=['region', 'year'])\ns_df = pd.DataFrame({'actual': [100000, 120000]}, index=midx)\nt_df = pd.DataFrame({'target': [95000, 125000]}, index=midx)\nex29 = s_df.join(t_df)\nprint(ex29)",
            "MultiIndex joins automatically align across all hierarchical levels.",
            "MultiIndex joins are common when aligning aggregated dimensional reporting cubes."
        ),
        (
            30, "Join Mechanics", "Join vs Merge Performance Benchmark",
            "Measure execution time of 10,000 index lookups using `.join()` versus `pd.merge()`.",
            "Compare time.perf_counter() for .join() and .merge().",
            "Use time.perf_counter() around each operation.",
            "Both operations timed, with .join() demonstrating equal or faster index lookup speeds.",
            "import time\nsample_items = order_items.head(10000)[['order_id', 'product_id']].copy()\nprod_indexed = products.set_index('product_id')[['product_name']]\n\nt0 = time.perf_counter()\nres_join = sample_items.join(prod_indexed, on='product_id')\nt_join = time.perf_counter() - t0\n\nt0 = time.perf_counter()\nres_merge = pd.merge(sample_items, products[['product_id', 'product_name']], on='product_id', how='left')\nt_merge = time.perf_counter() - t0\nprint(f'Join Time: {t_join*1000:.2f} ms | Merge Time: {t_merge*1000:.2f} ms')",
            "Index-based joins bypass hash-table rebuilding when the right table is already indexed.",
            "In hot production loops, indexing reference dimension tables yields substantial latency savings."
        ),

        # ======================================================================
        # Category 4: Concatenation & Alignment (8 exercises)
        # ======================================================================
        (
            31, "Concatenation", "Basic Row Stacking",
            "Concatenate two 500-row order batches along `axis=0`.",
            "pd.concat([batch1, batch2], axis=0)",
            "Pass the list of DataFrames to pd.concat with axis=0.",
            "Consolidated DataFrame with exactly 1,000 rows.",
            "b1 = orders.iloc[:500].copy()\nb2 = orders.iloc[500:1000].copy()\nex31 = pd.concat([b1, b2], axis=0)\nprint(f'Stacked Batch Rows: {len(ex31):,d}')\nassert len(ex31) == 1000",
            "pd.concat(axis=0) glues rows vertically, matching columns by column name.",
            "Verify that column names are identically spelled across batches to prevent unwanted new columns."
        ),
        (
            32, "Concatenation", "Index Resetting with ignore_index=True",
            "Stack two DataFrames with overlapping indices and use `ignore_index=True` to create a monotonic 0 to N-1 index.",
            "pd.concat([df1, df2], axis=0, ignore_index=True)",
            "Specify ignore_index=True.",
            "DataFrame with unique sequential index from 0 to N-1.",
            "d1 = pd.DataFrame({'x': [1, 2]}, index=['a', 'b'])\nd2 = pd.DataFrame({'x': [3, 4]}, index=['a', 'b'])\nex32 = pd.concat([d1, d2], ignore_index=True)\nprint(f'Clean monotonic index: {list(ex32.index)}')",
            "ignore_index=True discards existing index labels and generates a clean RangeIndex(0, N).",
            "Always use ignore_index=True when combining transactional slices unless the index is a meaningful business key."
        ),
        (
            33, "Concatenation", "Column-Wise Concat with Strict Index Alignment",
            "Horizontally concatenate two metric DataFrames along `axis=1` and observe index alignment.",
            "pd.concat([metrics_a, metrics_b], axis=1)",
            "Specify axis=1.",
            "Combined DataFrame with columns side-by-side aligned strictly by index.",
            "m_a = pd.DataFrame({'rev': [100, 200]}, index=['store_1', 'store_2'])\nm_b = pd.DataFrame({'margin': [0.25, 0.30]}, index=['store_1', 'store_2'])\nex33 = pd.concat([m_a, m_b], axis=1)\nprint(ex33)",
            "pd.concat(axis=1) matches rows by index label, NOT by physical row sequence.",
            "If indices are mismatched or unaligned, concat axis=1 will introduce NaNs and duplicate rows."
        ),
        (
            34, "Concatenation", "Schema Drift with join='outer'",
            "Concatenate two batches where batch 2 contains an additional tracking column `coupon_code` using `join='outer'`.",
            "pd.concat([batch_old, batch_new], axis=0, join='outer', ignore_index=True)",
            "Use default join='outer'.",
            "Consolidated DataFrame containing all columns, with NaNs in batch 1 for the new column.",
            "o_batch = pd.DataFrame({'id': [1, 2], 'amt': [50, 60]})\nn_batch = pd.DataFrame({'id': [3, 4], 'amt': [70, 80], 'coupon': ['SAVE10', 'SAVE20']})\nex34 = pd.concat([o_batch, n_batch], axis=0, join='outer', ignore_index=True)\nprint(ex34)",
            "join='outer' takes the union of all columns across all input DataFrames.",
            "This handles schema evolution gracefully by filling missing historical columns with nulls."
        ),
        (
            35, "Concatenation", "Schema Pruning with join='inner'",
            "Concatenate the same two batches using `join='inner'` to discard columns not present in both.",
            "pd.concat([o_batch, n_batch], axis=0, join='inner', ignore_index=True)",
            "Specify join='inner'.",
            "DataFrame retaining only mutually present columns ('id' and 'amt').",
            "ex35 = pd.concat([o_batch, n_batch], axis=0, join='inner', ignore_index=True)\nprint(ex35)",
            "join='inner' computes the intersection of columns, silently dropping columns unique to individual batches.",
            "Use inner concat when downstream models require a strictly homogeneous feature schema."
        ),
        (
            36, "Concatenation", "Hierarchical Partitioning with keys=[...]",
            "Stack two regional datasets using `keys=['North', 'South']` to track origin partition.",
            "pd.concat([north_df, south_df], keys=['North', 'South'])",
            "Pass partition names to the keys parameter.",
            "MultiIndex DataFrame with region as the outer index level.",
            "north_df = pd.DataFrame({'sales': [1000, 1500]}, index=['Store_A', 'Store_B'])\nsouth_df = pd.DataFrame({'sales': [2000, 2500]}, index=['Store_C', 'Store_D'])\nex36 = pd.concat([north_df, south_df], keys=['North', 'South'])\nprint(ex36)\nprint('Slice North region:\\n', ex36.loc['North'])",
            "The keys parameter prepends an outer hierarchical index level corresponding to each source DataFrame.",
            "This allows preserving source metadata without modifying individual DataFrames before concatenation."
        ),
        (
            37, "Concatenation", "Catching Index Collisions with verify_integrity=True",
            "Demonstrate how `verify_integrity=True` prevents concatenating DataFrames with colliding index values.",
            "pd.concat([df1, df2], verify_integrity=True)",
            "Wrap pd.concat(..., verify_integrity=True) in a try/except ValueError block.",
            "Caught ValueError indicating overlapping index values.",
            "p1 = pd.DataFrame({'val': [1]}, index=['ID_99'])\np2 = pd.DataFrame({'val': [2]}, index=['ID_99'])\ntry:\n    pd.concat([p1, p2], verify_integrity=True)\nexcept ValueError as e:\n    print(f'Caught Integrity Violation: {e}')",
            "verify_integrity=True checks that the concatenated index contains zero duplicate labels.",
            "Crucial when assembling datasets where the index represents a non-repeatable transaction ID."
        ),
        (
            38, "Concatenation", "Dynamic Batch Assembly from List",
            "Assemble 12 monthly revenue DataFrames dynamically generated in a list comprehension using `pd.concat()`.",
            "pd.concat(monthly_dfs_list, ignore_index=True)",
            "Pass the list of DataFrames to pd.concat in a single call.",
            "Full-year consolidated DataFrame.",
            "monthly_list = [pd.DataFrame({'month': [m], 'revenue': [rng.integers(50000, 80000)]}) for m in range(1, 13)]\nex38 = pd.concat(monthly_list, ignore_index=True)\nprint(f'Assembled 12 months. Total Rows: {len(ex38)}')\nprint(ex38.head(3))",
            "Appending DataFrames to a list and calling pd.concat once is $O(N)$ and highly efficient.",
            "NEVER call pd.concat inside a loop ($O(N^2)$ memory copying anti-pattern)."
        ),

        # ======================================================================
        # Category 5: Validation & Integrity (8 exercises)
        # ======================================================================
        (
            39, "Validation & Integrity", "Enforcing One-to-One with validate='one_to_one'",
            "Validate a clean One-to-One merge between `customers` and a customer tax ID table.",
            "pd.merge(customers.head(100), tax_table, on='customer_id', validate='one_to_one')",
            "Specify validate='one_to_one' in pd.merge().",
            "Successful merge confirming 1:1 relationship.",
            "tax_df = pd.DataFrame({'customer_id': customers['customer_id'].head(100), 'tax_id': [f'TAX_{i:04d}' for i in range(100)]})\nex39 = pd.merge(customers.head(100), tax_df, on='customer_id', validate='one_to_one')\nprint(f'1:1 Validation Passed. Rows: {len(ex39)}')",
            "validate='one_to_one' ensures merge keys are strictly unique in BOTH left and right DataFrames.",
            "Prevents silent row multiplication when joining demographic or KYC records."
        ),
        (
            40, "Validation & Integrity", "Enforcing One-to-Many with validate='one_to_many'",
            "Validate a One-to-Many merge from `customers` (parent) to `orders` (child).",
            "pd.merge(customers, orders, on='customer_id', validate='one_to_many')",
            "Specify validate='one_to_many'.",
            "Successful merge confirming customer_id is unique on the left.",
            "ex40 = pd.merge(customers, orders, on='customer_id', how='inner', validate='one_to_many')\nprint(f'1:M Validation Passed. Rows: {len(ex40):,d}')",
            "validate='one_to_many' asserts that the left table's key has 0 duplicates.",
            "Guarantees that each order row is linked to at most one parent customer record."
        ),
        (
            41, "Validation & Integrity", "Enforcing Many-to-One with validate='many_to_one'",
            "Validate a Many-to-One merge from `orders` (child) to `customers` (parent).",
            "pd.merge(orders, customers, on='customer_id', validate='many_to_one')",
            "Specify validate='many_to_one'.",
            "Successful merge confirming customer_id is unique on the right.",
            "ex41 = pd.merge(orders, customers, on='customer_id', how='inner', validate='many_to_one')\nprint(f'M:1 Validation Passed. Rows: {len(ex41):,d}')",
            "validate='many_to_one' asserts that the right table's key has 0 duplicates.",
            "Direction matters: swapping table positions requires swapping 1:m and m:1."
        ),
        (
            42, "Validation & Integrity", "Catching MergeError Violations Gracefully",
            "Inject duplicate keys into a right table and catch the resulting `pd.errors.MergeError` with a try/except block.",
            "try:\n    pd.merge(..., validate='many_to_one')\nexcept pd.errors.MergeError: ...",
            "Import pd.errors.MergeError and catch it explicitly.",
            "Caught MergeError notification without crashing the program.",
            "dirty_dim = pd.DataFrame({'id': [1, 1], 'name': ['Alpha', 'Beta']})\ntrans = pd.DataFrame({'id': [1, 2], 'amt': [100, 200]})\ntry:\n    pd.merge(trans, dirty_dim, on='id', validate='many_to_one')\nexcept pd.errors.MergeError as err:\n    print(f'Caught Validation Error: {err}')",
            "Pandas raises pd.errors.MergeError when the structural cardinality constraint is violated.",
            "Enclosing merges in validation blocks prevents bad data from corrupting downstream production pipelines."
        ),
        (
            43, "Validation & Integrity", "Defensive Pre-Merge Row Count Assertion",
            "Write a defensive assertion checking that a Left Many-to-One merge preserves the exact row count of the left table.",
            "assert len(merged) == len(left_df), 'Row count mismatch!'",
            "Compare len(merged) with len(left_table).",
            "Assertion passes confirming 0 row multiplication.",
            "m_res = pd.merge(orders, customers, on='customer_id', how='left', validate='many_to_one')\nassert len(m_res) == len(orders), 'Left join altered row count!'\nprint('✅ Row count assertion verified: exact match with left table volume.')",
            "In a valid left M:1 join, every left row matches at most one right row, so row count cannot increase.",
            "If len(merged) > len(left), duplicate keys exist in the right table."
        ),
        (
            44, "Validation & Integrity", "Auditing Key Dtype Compatibility",
            "Write a function that checks if two tables' merge keys share the exact same data type before merging.",
            "assert df1[k].dtype == df2[k].dtype, 'Dtype mismatch!'",
            "Compare str(df1[k].dtype) with str(df2[k].dtype).",
            "Function prints validation status or raises TypeError.",
            "def check_dtypes_match(d1, d2, k1, k2):\n    dt1, dt2 = d1[k1].dtype, d2[k2].dtype\n    if dt1 != dt2:\n        raise TypeError(f'Key dtype mismatch: {k1} ({dt1}) vs {k2} ({dt2})')\n    return True\nprint('Dtype check status:', check_dtypes_match(orders, customers, 'customer_id', 'customer_id'))",
            "Merging integer 101 with string '101' will silently produce 0 matched rows in an inner join.",
            "Always enforce identical key datatypes during pre-flight data quality checks."
        ),
        (
            45, "Validation & Integrity", "Composite Key Uniqueness Pre-Flight",
            "Check that composite key `['order_id', 'product_id']` has 0 nulls and 0 duplicates in `order_items`.",
            "order_items[['order_id', 'product_id']].duplicated().sum() == 0",
            "Check both nulls and duplicated().sum().",
            "Confirmation that composite key is 100% valid.",
            "comp_nulls = order_items[['order_id', 'product_id']].isna().any(axis=1).sum()\ncomp_dups = order_items.duplicated(subset=['order_id', 'product_id']).sum()\nprint(f'Composite Key Nulls: {comp_nulls}, Duplicates: {comp_dups}')\nassert comp_nulls == 0 and comp_dups == 0",
            "Composite keys require all constituent columns to be non-null and the tuple combination to be unique.",
            "In a junction table, duplicate composite keys represent redundant line items."
        ),
        (
            46, "Validation & Integrity", "Automated Pre-Flight Merge Validator",
            "Build a modular function `preflight_merge_check(left, right, on)` that reports key uniqueness, nulls, and expected cardinality.",
            "def preflight_merge_check(left, right, on): ...",
            "Inspect .is_unique and .isna().sum() on both DataFrames.",
            "Structured pre-flight report dictionary.",
            "def preflight_merge_check(left, right, on):\n    l_uniq = left[on].is_unique\n    r_uniq = right[on].is_unique\n    card = '1:1' if (l_uniq and r_uniq) else ('1:m' if l_uniq else ('m:1' if r_uniq else 'm:m'))\n    return {'left_unique': l_uniq, 'right_unique': r_uniq, 'cardinality': card}\nprint('Preflight result:', preflight_merge_check(customers, orders, 'customer_id'))",
            "Pre-flight inspection automates relational discovery and guarantees safe parameter selection.",
            "Integrate preflight checks into automated data ingestion DAGs."
        ),

        # ======================================================================
        # Category 6: Unmatched Records & Set Operations (5 exercises)
        # ======================================================================
        (
            47, "Unmatched Records", "Auditing Orphan Orders with indicator=True",
            "Use `indicator=True` in a left join of `orders` to `customers` to isolate orphan orders.",
            "pd.merge(orders, customers, on='customer_id', how='left', indicator=True).query(\"_merge == 'left_only'\")",
            "Query for _merge == 'left_only'.",
            "DataFrame with exactly 150 orphan order records.",
            "ex47 = pd.merge(orders, customers, on='customer_id', how='left', indicator=True)\norphans = ex47[ex47['_merge'] == 'left_only']\nprint(f'Orphan Orders Isolated: {len(orphans)}')\nassert len(orphans) == 150",
            "indicator=True marks records without right matches as 'left_only'.",
            "Export orphan records for database administrators to investigate broken referential integrity."
        ),
        (
            48, "Unmatched Records", "Identifying Dormant Customers via Anti-Join",
            "Extract all customers who have never placed an order using an anti-join with `~isin()`.",
            "customers[~customers['customer_id'].isin(orders['customer_id'])]",
            "Negate .isin(orders['customer_id']) with ~.",
            "DataFrame containing dormant customers who have never placed an order.",
            "dormant = customers[~customers['customer_id'].isin(orders['customer_id'])]\nprint(f'Dormant Customers: {len(dormant):,d}')\nassert len(dormant) > 0",
            "Anti-joins identify non-participating records across related entities.",
            "Dormant customers represent prime targets for re-activation email marketing campaigns."
        ),
        (
            49, "Unmatched Records", "Finding Dead Inventory Products",
            "Identify products in `products` that have never appeared in `order_items`.",
            "products[~products['product_id'].isin(order_items['product_id'])]",
            "Use ~products['product_id'].isin(order_items['product_id']).",
            "DataFrame of dead inventory products.",
            "dead_skus = products[~products['product_id'].isin(order_items['product_id'])]\nprint(f'Dead Inventory SKUs: {len(dead_skus)}')\nprint(dead_skus[['product_id', 'product_name', 'category', 'unit_price']].head(3))",
            "Identifies catalog items with zero demand without altering inventory tables.",
            "Merchandising teams use dead inventory reports to discount or discontinue obsolete SKUs."
        ),
        (
            50, "Unmatched Records", "Extracting High-Value Customers via Semi-Join",
            "Extract customer records who placed at least one order with status 'Completed' without altering the customer table's columns or rows.",
            "customers[customers['customer_id'].isin(orders.loc[orders['order_status'] == 'Completed', 'customer_id'])]",
            "Use .isin() with filtered orders.",
            "Customer DataFrame filtered to active buyers.",
            "completed_cust_ids = orders.loc[orders['order_status'] == 'Completed', 'customer_id']\nactive_buyers = customers[customers['customer_id'].isin(completed_cust_ids)]\nprint(f'Active Verified Buyers: {len(active_buyers):,d}')\nassert len(active_buyers.columns) == len(customers.columns)",
            "Semi-joins filter Table A based on criteria in Table B while strictly preserving Table A's schema and grain.",
            "Semi-joins avoid the overhead and deduplication steps required after an inner join."
        ),
        (
            51, "Unmatched Records", "Auditing Marketing Lead Leakage",
            "Find all marketing records in `marketing` that have no matching registered user in `customers`.",
            "marketing[~marketing['customer_id'].isin(customers['customer_id'])]",
            "Use ~marketing['customer_id'].isin(customers['customer_id']).",
            "DataFrame with exactly 250 unconverted marketing leads.",
            "leaked_leads = marketing[~marketing['customer_id'].isin(customers['customer_id'])]\nprint(f'Unconverted Leads: {len(leaked_leads)}')\nassert len(leaked_leads) == 250",
            "Identifies top-of-funnel prospects who clicked on campaigns but abandoned registration.",
            "Calculating the wasted acquisition spend on leaked leads helps optimize ad spend efficiency."
        ),

        # ======================================================================
        # Category 7: Row Multiplication & Cartesian Prevention (5 exercises)
        # ======================================================================
        (
            52, "Row Multiplication", "Diagnosing Cartesian Multiplication",
            "Calculate how many rows will be produced when Table A (5 rows with key 'K') is merged with Table B (6 rows with key 'K').",
            "5 * 6 = 30 rows",
            "Multiply the duplicate key count of Table A by Table B.",
            "30 rows produced from 5 and 6 rows.",
            "t1 = pd.DataFrame({'k': ['K']*5, 'v1': range(5)})\nt2 = pd.DataFrame({'k': ['K']*6, 'v2': range(6)})\nres = pd.merge(t1, t2, on='k')\nprint(f'Input rows: {len(t1)} and {len(t2)} -> Merged rows: {len(res)}')\nassert len(res) == 30",
            "When non-unique keys meet on both sides of a merge, row count equals the product of their multiplicities.",
            "This exponential explosion is the primary cause of out-of-memory errors during merges."
        ),
        (
            53, "Row Multiplication", "Calculating Financial Inflation from Cartesian Merges",
            "Compute the percentage inflation of total sales when Table B's purchases are merged with Table A containing 3 duplicate customer tags.",
            "inflated_total / actual_total",
            "Compare sum before and after merge.",
            "300% inflation (3x original amount).",
            "tags = pd.DataFrame({'cid': [1, 1, 1], 'tag': ['A', 'B', 'C']})\ntrans = pd.DataFrame({'cid': [1, 1], 'amt': [100.0, 200.0]})\nmerged_bad = pd.merge(tags, trans, on='cid')\nprint(f'Actual Sum: ${trans[\"amt\"].sum():.2f} | Corrupted Sum: ${merged_bad[\"amt\"].sum():.2f}')",
            "Merging a dimension table with multiple tags per entity duplicates every transaction for each tag.",
            "Always aggregate or pivot tags into a single comma-separated string or list before joining."
        ),
        (
            54, "Row Multiplication", "Fixing Many-to-Many by Deduplication",
            "Fix a Many-to-Many merge by deduplicating the dimension table prior to joining.",
            "dim_clean = dim.drop_duplicates(subset=['id'], keep='first')",
            "Call .drop_duplicates(subset=['id']) on the dimension table before pd.merge().",
            "Clean merge with zero row multiplication.",
            "dirty_dim = pd.DataFrame({'id': [10, 10, 20], 'name': ['Acme Corp', 'Acme Inc', 'Beta LLC']})\nsales_df = pd.DataFrame({'id': [10, 20], 'revenue': [5000, 3000]})\nclean_dim = dirty_dim.drop_duplicates(subset=['id'], keep='first')\nfixed_merge = pd.merge(sales_df, clean_dim, on='id', validate='many_to_one')\nprint(fixed_merge)",
            "Deduplicating the dimension table restores key uniqueness, allowing a safe M:1 join.",
            "Coordinate with engineering to understand why duplicate records entered the dimension table."
        ),
        (
            55, "Row Multiplication", "Fixing Many-to-Many by Child Aggregation",
            "Safely merge customer details with total spend by aggregating order totals to customer level FIRST.",
            "cust_totals = orders.groupby('customer_id')['amount'].sum().reset_index()",
            "Group orders by customer_id and sum before joining with customers.",
            "1:1 or 1:0 merge with exact customer row count preserved.",
            "ord_agg = orders.groupby('customer_id').size().rename('total_orders').reset_index()\nsafe_cust_orders = pd.merge(customers, ord_agg, on='customer_id', how='left', validate='one_to_one')\nsafe_cust_orders['total_orders'] = safe_cust_orders['total_orders'].fillna(0).astype(int)\nprint(f'Preserved exact customer rows: {len(safe_cust_orders):,d}')\nprint(safe_cust_orders[['customer_id', 'customer_name', 'total_orders']].head(3))",
            "Aggregating child transactions to the parent grain before merging prevents grain mixing and row duplication.",
            "This is the golden rule for building customer-level analytical feature stores."
        ),
        (
            56, "Row Multiplication", "Memory Estimation for Cross Joins",
            "Write a function estimating the memory footprint in megabytes of performing a cross join between two tables of sizes N and M.",
            "estimated_mb = (N * M * num_cols * 8) / (1024**2)",
            "Compute N * M * bytes_per_row.",
            "Function printing estimated RAM requirement.",
            "def estimate_cross_join_mb(n_rows_a, n_rows_b, n_cols, bytes_per_elem=8):\n    total_elements = n_rows_a * n_rows_b * n_cols\n    return (total_elements * bytes_per_elem) / (1024 ** 2)\nprint(f'Cross join 5,000 x 25,000 (10 cols): {estimate_cross_join_mb(5000, 25000, 10):,.1f} MB')",
            "Cross joins scale with $O(N \\times M)$ complexity. 5,000 x 25,000 rows creates 125,000,000 rows (~9.5 GB).",
            "Always estimate memory requirements before running cross joins on production clusters."
        ),

        # ======================================================================
        # Category 8: Multi-Table Analytical Workflows (4 exercises)
        # ======================================================================
        (
            57, "Multi-Table Analysis", "Order-Level Profitability Rollup",
            "Calculate total revenue, total cost, and net profit for each order by aggregating line items in `final_analytical_dataset`.",
            "final_analytical_dataset.groupby('order_id')[['line_revenue', 'line_cost', 'line_profit']].sum().reset_index()",
            "Group by order_id and sum the financial metrics.",
            "DataFrame at the order grain with order-level profit totals.",
            "order_financials = final_analytical_dataset.groupby('order_id').agg(total_revenue=('line_revenue', 'sum'), total_cost=('line_cost', 'sum'), total_profit=('line_profit', 'sum')).reset_index()\nprint(f'Order financials computed for {len(order_financials):,d} orders.')\nprint(order_financials.head(3))",
            "Rolls up line-item metrics to the order grain, establishing correct order-level financial totals.",
            "Always roll up line items to orders before computing order-level metrics like shipping charges."
        ),
        (
            58, "Multi-Table Analysis", "Customer Lifetime Value (LTV) Calculation",
            "Compute Customer Lifetime Value (total profit generated across all lifetime orders) for each customer.",
            "final_analytical_dataset.groupby('customer_id')['line_profit'].sum().reset_index()",
            "Group final dataset by customer_id and sum line_profit.",
            "Customer LTV scorecard sorted by highest profit.",
            "cust_ltv = final_analytical_dataset.groupby(['customer_id', 'customer_name']).agg(lifetime_revenue=('line_revenue', 'sum'), lifetime_profit=('line_profit', 'sum'), total_orders=('order_id', 'nunique')).reset_index().sort_values(by='lifetime_profit', ascending=False)\nprint('Top 3 Customers by Lifetime Profit:')\nprint(cust_ltv.head(3))",
            "LTV aggregates multi-table transactions to measure the total financial value created per account.",
            "LTV is the core benchmark used to calibrate maximum allowable marketing acquisition spend."
        ),
        (
            59, "Multi-Table Analysis", "Marketing Channel Acquisition ROI",
            "Calculate marketing ROI for each acquisition channel: `(Total Profit Generated - Total Acquisition Cost) / Total Acquisition Cost`.",
            "Group by channel, compute profit and CAC, and compute ROI.",
            "Merge channel profit with total marketing cost and calculate ROI.",
            "Ranked table of channels by marketing return on investment.",
            "chan_profit = final_analytical_dataset.groupby('channel')['line_profit'].sum().reset_index()\nchan_cac = marketing.groupby('channel')['acquisition_cost'].sum().reset_index()\nroi_df = pd.merge(chan_profit, chan_cac, on='channel')\nroi_df['roi_ratio'] = np.round((roi_df['line_profit'] - roi_df['acquisition_cost']) / roi_df['acquisition_cost'], 2)\nprint('=== MARKETING CHANNEL ROI ===')\nprint(roi_df.sort_values(by='roi_ratio', ascending=False))",
            "Combines customer acquisition spend with lifetime transaction profitability across multiple tables.",
            "Channels with negative ROI require immediate bid adjustments or creative overhaul."
        ),
        (
            60, "Multi-Table Analysis", "Regional Delivery Discrepancy Analysis",
            "Identify what percentage of orders are shipped to a city different from the customer's registered home city.",
            "(final_analytical_dataset['city_customer'] != final_analytical_dataset['city_shipping']).mean() * 100",
            "Compare city_customer with city_shipping on deduplicated order rows.",
            "Percentage of orders with disparate shipping destinations (~90%).",
            "order_geo = final_analytical_dataset[['order_id', 'city_customer', 'city_shipping']].drop_duplicates()\ndiscrepancy_pct = (order_geo['city_customer'] != order_geo['city_shipping']).mean() * 100\nprint(f'Cross-City Shipping Discrepancy: {discrepancy_pct:.2f}%')",
            "Multi-table merges allow comparing entity attributes (home address) with transactional attributes (destination).",
            "High discrepancy rates often correlate with gift purchases, travel orders, or potential fraud."
        )
    ]

    # Generate cells for all 60 exercises
    for ex in exercises_data:
        num, category, title, problem, starter, hint, expected, solution, explanation, insight = ex
        md_text = f"""### Exercise {num:02d}: {title}
* **Category**: `{category}`
* **Objective**: Master production implementation of {title.lower()}.
* **Business Problem**: {problem}
* **Starter Code**:
```python
{starter}
```
* **Hint**: {hint}
* **Expected Result**: {expected}

<details>
<summary>👉 Click to Reveal Complete Solution & Explanation</summary>

#### Complete Solution:
```python
{solution}
```

#### Explanation:
{explanation}

#### 💡 Professional Insight:
> {insight}
</details>
"""
        cells.append(('markdown', md_text))

        code_text = f"""# [TEST] Exercise {num:02d}: {title}
{solution}
"""
        cells.append(('code', code_text))

    return cells
