"""
part09_interview_and_common_mistakes.py - Week 6 Day 40
Sections 57-60:
- Section 57: 120 Interview Questions with Detailed Answers across 7 categories
- Section 58: 50 Common Relational & Merge Mistakes with Remedies
- Section 59: Production Reusable Function: validate_relationship()
- Section 60: Merge Audit Report Generator
"""

def get_cells():
    cells = []

    # Section 57: 120 Interview Questions
    cells.append(('markdown', r"""---
# 💼 57. 120 Technical Interview Questions & Answers

This section provides **120 production-grade interview questions and detailed architectural answers** categorized across the 7 essential dimensions of relational data analysis.
"""))

    interview_sections = [
        ("Relational Concepts", 20, [
            ("What is database normalization, and why is it preferred over storing everything in one flat table?",
             "Normalization is the process of structuring relational data into distinct entity tables (e.g. Customers, Orders, Products) to eliminate redundant data, prevent update/deletion anomalies, and enforce data integrity. A single flat table duplicates repeating entity strings millions of times and risks contradictory states."),
            ("What is table grain, and why must it be defined before executing a join?",
             "Grain represents what a single physical row in a table represents in reality (e.g. 1 customer, 1 order, 1 line item). Mixing grains during joins without aggregation causes severe double-counting errors (e.g. summing order shipping fees across 5 line items)."),
            ("Explain the difference between a natural key and a surrogate key.",
             "A natural key is a business attribute that already uniquely identifies an entity (like an SSN or VIN). A surrogate key is an artificial, system-generated identifier (like an auto-incrementing integer or UUID) with no intrinsic business meaning, used for fast indexing and stability."),
            ("What is an entity in relational modeling?",
             "An entity is a distinct real-world object, person, event, or concept about which data is captured (e.g., Customer, Product, Transaction, Shipment)."),
            ("What constitutes referential integrity in a database?",
             "Referential integrity requires that every foreign key value in a child table must match an existing primary key in the referenced parent table, or be explicitly null."),
            ("What is an orphan record?",
             "An orphan record is a child row whose foreign key references a non-existent parent primary key (e.g., an order referencing customer_id 'CUST_999' when no such customer exists)."),
            ("What is a junction (bridge) table, and when is it required?",
             "A junction table decomposes a Many-to-Many relationship into two One-to-Many relationships. For example, Orders and Products have a M:M relationship resolved via the Order_Items junction table."),
            ("What is an insertion anomaly?",
             "An insertion anomaly occurs when certain facts cannot be recorded without the presence of unrelated attributes (e.g. unable to add a new product unless an order has been placed for it in a denormalized table)."),
            ("What is a deletion anomaly?",
             "A deletion anomaly occurs when deleting one piece of data accidentally erases other unrelated critical information (e.g. deleting an order erases the only record of a customer's address)."),
            ("What is an update anomaly?",
             "An update anomaly occurs when data redundancy forces an attribute to be updated in thousands of rows, and failure to update every row leads to data inconsistency."),
            ("Explain the concept of First Normal Form (1NF).",
             "1NF requires that table cells contain only atomic (indivisible) values, each column contains values of a single type, and all rows are uniquely identifiable."),
            ("Explain Second Normal Form (2NF).",
             "2NF requires that the table is in 1NF and all non-key attributes are fully functionally dependent on the entire primary key, not a proper subset of a composite key."),
            ("Explain Third Normal Form (3NF).",
             "3NF requires that the table is in 2NF and no non-key attribute is transitively dependent on the primary key ('nothing depends on anything except the key, the whole key, and nothing but the key')."),
            ("What is OLTP vs OLAP, and how do their relational structures differ?",
             "OLTP (Online Transaction Processing) systems prioritize high-speed writes and use highly normalized 3NF schemas. OLAP (Online Analytical Processing) systems prioritize fast read aggregations and use denormalized star/snowflake schemas."),
            ("What is a Star Schema?",
             "A dimensional modeling architecture consisting of a central Fact table (numerical measurements) surrounded by denormalized Dimension tables (descriptive context)."),
            ("What is a Snowflake Schema?",
             "A variation of the star schema where dimension tables are normalized into hierarchies (e.g., Product -> Subcategory -> Category)."),
            ("What is a composite primary key?",
             "A primary key composed of two or more columns that together guarantee unique record identification (e.g. order_id and product_id in order_items)."),
            ("Can a primary key contain null values in relational theory?",
             "No. By definition, an entity identifier cannot be null (Entity Integrity Constraint). A null key cannot uniquely identify a row."),
            ("What is an associative entity?",
             "Another formal name for a junction/bridge table that not only links two entities but also carries its own attributes (e.g., order_items has quantity and discount)."),
            ("Why is denormalization practiced in modern cloud data warehouses like BigQuery or Snowflake?",
             "Columnar storage engines compress repeating text attributes efficiently, and eliminating join operations at query time dramatically reduces disk I/O and query latency.")
        ]),

        ("Merge Operations", 25, [
            ("What is the default join type in `pd.merge()`?",
             "`how='inner'`, which keeps only records with matching keys in both DataFrames."),
            ("What is the default join type in `DataFrame.join()`?",
             "`how='left'`, which preserves all rows from the calling (left) DataFrame."),
            ("What is the difference between `on` and `left_on`/`right_on` in `pd.merge()`?",
             "`on` is used when the key column shares the exact same name in both tables. `left_on` and `right_on` are used when key column names diverge."),
            ("What happens to column names when both tables contain an identical non-key column in `pd.merge()`?",
             "Pandas appends `_x` to the left table's column and `_y` to the right table's column unless explicit `suffixes=('_left', '_right')` are specified."),
            ("How does `how='left'` differ from `how='right'`?",
             "`how='left'` keeps all rows from the first (left) table; `how='right'` keeps all rows from the second (right) table."),
            ("Why is `how='right'` considered an anti-pattern in professional Pandas code?",
             "Code is read left-to-right. Right joins force the reader to mentally parse the second table as the anchor entity. Swapping table order and writing a left join improves clarity."),
            ("What does `how='outer'` do in `pd.merge()`?",
             "It performs a full outer join, retaining all rows from both tables and filling missing values with NaNs."),
            ("What is a cross join, and how is it executed in modern Pandas?",
             "A cross join produces the Cartesian product of two tables ($N \\times M$ rows). In modern Pandas, specify `pd.merge(df1, df2, how='cross')`."),
            ("How does `indicator=True` assist in merge diagnostics?",
             "It appends a `_merge` categorical column with values `'left_only'`, `'right_only'`, and `'both'`, allowing instant coverage auditing."),
            ("How do you drop the redundant key column after merging on `left_on` and `right_on`?",
             "Call `.drop(columns=[right_key_name])` immediately following the merge."),
            ("Can you merge DataFrames using their indices rather than columns?",
             "Yes, pass `left_index=True` and `right_index=True` (or mix column to index using `left_on='col', right_index=True`)."),
            ("What exception does Pandas raise when a merge fails due to missing key columns?",
             "`KeyError`."),
            ("What happens when merge keys have mismatched data types (e.g., int64 vs str)?",
             "Pandas will not match the keys. An inner join silently returns 0 rows, and a left join populates all right columns with NaNs."),
            ("How do you perform a merge on multiple keys?",
             "Pass a list of column names: `pd.merge(df1, df2, on=['key1', 'key2'])`."),
            ("How does Pandas handle null (`NaN`) keys during an inner merge?",
             "In relational logic, `NaN != NaN`. Rows with null keys in either table are dropped in an inner join."),
            ("Can you merge more than two DataFrames in a single `pd.merge()` call?",
             "No. `pd.merge()` strictly accepts two DataFrames. Multi-table merges must be chained or executed with `functools.reduce`."),
            ("What is `pd.merge_asof()`, and what is its primary use case?",
             "An as-of merge aligns records by approximate, nearest, or backward time match. It is the gold standard for matching financial quotes or sensor telemetry to transactions without exact timestamp equality."),
            ("What direction options exist in `pd.merge_asof()`?",
             "`'backward'` (default: nearest past timestamp), `'forward'` (nearest future timestamp), and `'nearest'` (closest timestamp in either direction)."),
            ("What is the `by` parameter in `pd.merge_asof()`?",
             "It specifies exact match group keys (e.g. `by='ticker_symbol'`) prior to performing the inexact time alignment."),
            ("Does `pd.merge()` sort the resulting DataFrame by the merge key?",
             "By default, `sort=False` preserves the lexicographical order of the left table's keys. Setting `sort=True` sorts by the join keys."),
            ("How does memory usage scale during an unvalidated Many-to-Many merge?",
             "Memory scales as $O(N \\times M)$, which can cause memory exhaustion (OOM) if duplicate keys exist on both sides."),
            ("How can you verify that a merge did not drop any rows from the left table?",
             "Assert `len(merged) == len(left_df)` (valid for left joins where the right key is unique)."),
            ("What is the difference between `df1.merge(df2)` and `pd.merge(df1, df2)`?",
             "They are functionally identical. `df1.merge(df2)` is a DataFrame method, while `pd.merge()` is the top-level module function."),
            ("What happens if you merge on a column that contains mixed types (e.g. ints and strings)?",
             "Pandas may throw an error or fail to match rows where types diverge. Keys must be cleaned and homogenized prior to merging."),
            ("How do you perform a case-insensitive merge on string keys?",
             "Convert both key columns to uppercase using `.str.upper()` before calling `pd.merge()`.")
        ]),

        ("Join Mechanics", 15, [
            ("When is `DataFrame.join()` preferred over `pd.merge()`?",
             "When the lookup table is already indexed by the primary key, or when joining 3 or more DataFrames sharing identical indices in a single call."),
            ("Can `DataFrame.join()` accept a list of DataFrames?",
             "Yes, `df.join([df1, df2, df3])` joins multiple DataFrames simultaneously, provided they share the same index and have disjoint columns."),
            ("What happens if column names overlap in `df1.join(df2)` without specifying suffixes?",
             "Pandas raises a `ValueError: columns overlap but no suffix specified`."),
            ("How do you specify suffixes in `DataFrame.join()`?",
             "Using `lsuffix='_left'` and `rsuffix='_right'`."),
            ("Can `DataFrame.join()` join a column to an index?",
             "Yes, by specifying `df1.join(df2_indexed, on='col_name')`."),
            ("Why does `.join()` default to `how='left'` while `.merge()` defaults to `how='inner'`?",
             "`.join()` was designed for lookup tables where you want to enrich existing rows without dropping any records."),
            ("How does `.join()` handle duplicate index labels?",
             "It performs Cartesian expansion across all matching index label pairs."),
            ("Can you use `.join()` with MultiIndex DataFrames?",
             "Yes, `.join()` aligns automatically across all hierarchical MultiIndex levels."),
            ("What is the time complexity of an index-based join in Pandas?",
             "Approximately $O(N)$ because the right DataFrame's index hash table is already built and reused."),
            ("Is `DataFrame.join()` faster than `pd.merge()`?",
             "Yes, when the right table is already indexed, `.join()` avoids the overhead of hashing column values."),
            ("What parameter in `.join()` controls sorting?",
             "`sort=True` sorts the resulting DataFrame lexicographically by the join key."),
            ("Can you validate relationship cardinalities in `DataFrame.join()`?",
             "No, `.join()` does not have a `validate` argument. Relationship validation requires `pd.merge()`."),
            ("Can you use `indicator=True` with `DataFrame.join()`?",
             "No, `indicator` is only available in `pd.merge()`."),
            ("How do you join two DataFrames on different index names?",
             "Indices do not need to share the same name; `.join()` matches purely by index values and positions."),
            ("What happens if you call `df1.join(df2)` when both DataFrames have RangeIndex(0, N)?",
             "Rows are paired strictly by integer row position 0, 1, 2... N-1.")
        ]),

        ("Concat & Reshaping", 15, [
            ("What is the fundamental difference between `pd.concat()` and `pd.merge()`?",
             "`pd.merge()` matches rows based on shared key values. `pd.concat()` stacks DataFrames physically along an axis (0=rows, 1=columns) aligning by index."),
            ("Why should you avoid calling `pd.concat()` inside a Python loop?",
             "Calling concat inside a loop creates an $O(N^2)$ memory-copying bottleneck. Always collect DataFrames in a Python list and call `pd.concat(df_list)` once ($O(N)$)."),
            ("What does `ignore_index=True` do in `pd.concat(..., axis=0)`?",
             "It discards original index labels and generates a fresh, contiguous `RangeIndex(0, N-1)`."),
            ("What happens if you concatenate along `axis=0` without `ignore_index=True`?",
             "Original index labels are retained, resulting in duplicate index labels that break `.loc` lookups."),
            ("What does `pd.concat(..., axis=1)` do, and what is its primary danger?",
             "It binds columns horizontally. Its danger is that rows are aligned strictly by **Index label**, NOT physical row sequence."),
            ("What does `join='inner'` do in `pd.concat()`?",
             "It retains only columns (or indices) present across all input DataFrames, discarding non-overlapping attributes."),
            ("What does `join='outer'` do in `pd.concat()`?",
             "It performs a schema union, preserving all columns across all DataFrames and filling missing entries with NaNs."),
            ("What is the purpose of the `keys` parameter in `pd.concat()`?",
             "It constructs a hierarchical MultiIndex tracking which source DataFrame each row originated from."),
            ("What does `verify_integrity=True` do in `pd.concat()`?",
             "It raises a `ValueError` if the resulting concatenated axis contains duplicate index labels."),
            ("How do you concatenate a dictionary of DataFrames?",
             "Passing a dictionary `pd.concat({'2023': df23, '2024': df24})` automatically uses dictionary keys as the outer MultiIndex level."),
            ("Can you concatenate a Series and a DataFrame along `axis=1`?",
             "Yes, Pandas converts the Series into a DataFrame column aligned by index."),
            ("What happens when concatenating DataFrames with categorical dtypes?",
             "If category sets differ, Pandas unifies the categories or converts the column to object dtype depending on Pandas version."),
            ("How do you stack columns into a single column using concat?",
             "Convert columns to Series and concatenate along `axis=0` with `ignore_index=True`."),
            ("What is the default axis in `pd.concat()`?",
             "`axis=0` (vertical row stacking)."),
            ("How does `copy=False` in `pd.concat()` impact memory?",
             "In older Pandas it attempted zero-copy views; in modern Copy-on-Write (CoW) Pandas 3.x, memory management is handled lazily and safely by default.")
        ]),

        ("Keys & Relationships", 15, [
            ("How do you programmatically check if a column is a valid primary key?",
             "Check `df['key'].is_unique` and `df['key'].isna().sum() == 0`."),
            ("What is the difference between `.nunique()` and `len(df)` when inspecting a key?",
             "If `.nunique() == len(df)` and nulls are zero, the key is strictly unique."),
            ("How do you detect duplicate keys in Pandas?",
             "Use `df[df['key'].duplicated(keep=False)]` to inspect all rows with colliding keys."),
            ("What does `keep=False` mean in `.duplicated()`?",
             "It flags all occurrences of duplicate values as `True`, rather than marking only subsequent occurrences."),
            ("How do you inspect the referential integrity match rate between a child and parent table?",
             "Compute `child['foreign_key'].isin(parent['primary_key']).mean() * 100`."),
            ("What is a One-to-One relationship, and how is it verified?",
             "1 row in Table A matches at most 1 row in Table B. Both key columns must have 0 duplicates (`is_unique == True`)."),
            ("What is a One-to-Many relationship, and how is it verified?",
             "1 row in Table A matches N rows in Table B. Table A's key must be unique; Table B's key can repeat."),
            ("Why can't Many-to-Many relationships be linked directly with a foreign key?",
             "A scalar foreign key column can only hold one value per row. A bridge table is required to represent the combinations."),
            ("What is a compound/composite key, and how is its uniqueness verified?",
             "A key made of multiple columns. Verified with `df.duplicated(subset=['col1', 'col2']).sum() == 0`."),
            ("What is a candidate key?",
             "Any column or set of columns in a table that qualifies to be the primary key by virtue of uniqueness and non-nullness."),
            ("What is a surrogate key, and when should you generate one in Pandas?",
             "A synthetic identifier. Generate one via `np.arange(len(df))` when natural keys are complex strings or prone to updates."),
            ("How does nullability affect foreign keys?",
             "Foreign keys can be nullable (e.g. an order placed by an unregistered guest checkout). Null foreign keys do not violate referential integrity."),
            ("How do you find parent records that have no child records?",
             "Use an anti-join: `parent[~parent['pk'].isin(child['fk'])]`."),
            ("How do you find child records that have no parent records (orphans)?",
             "Use an anti-join: `child[~child['fk'].isin(parent['pk'])]`."),
            ("Why should foreign keys ideally be integer dtypes?",
             "Integer hashing and comparisons are orders of magnitude faster and consume less RAM than string comparisons.")
        ]),

        ("Validation & Data Quality", 15, [
            ("What are the 4 valid arguments for `validate` in `pd.merge()`?",
             "`'one_to_one'`, `'one_to_many'`, `'many_to_one'`, `'many_to_many'`."),
            ("What happens when a `validate` check fails?",
             "Pandas raises a `pd.errors.MergeError` and immediately halts execution."),
            ("What does `validate='one_to_many'` check?",
             "It asserts that merge keys are strictly unique in the **left** DataFrame."),
            ("What does `validate='many_to_one'` check?",
             "It asserts that merge keys are strictly unique in the **right** DataFrame."),
            ("What does `validate='one_to_one'` check?",
             "It asserts that merge keys are strictly unique in **both** left and right DataFrames."),
            ("Why is `validate='many_to_many'` the default in `pd.merge()`?",
             "For backwards compatibility and flexibility, but it leaves pipelines vulnerable to silent Cartesian explosions."),
            ("Why should production pipelines always specify `validate` explicitly?",
             "To catch data corruption, schema changes, and upstream duplicate injections before they corrupt downstream metrics."),
            ("How do you verify that a Left Join did not multiply rows?",
             "Assert `len(merged) == len(left_df)`."),
            ("How do you detect silent row drops after an inner merge?",
             "Compare `len(merged)` to `len(left_df)`. If fewer, unmatched keys were dropped."),
            ("What is a semi-join, and how do you write one in Pandas?",
             "A filter returning rows in Table A matching Table B without adding Table B's columns: `df_a[df_a['key'].isin(df_b['key'])]`."),
            ("What is an anti-join, and how do you write one in Pandas?",
             "A filter returning rows in Table A that have no match in Table B: `df_a[~df_a['key'].isin(df_b['key'])]`."),
            ("Why is `isin()` preferred over `merge()` for semi-joins?",
             "`isin()` avoids creating duplicate rows if the right table has multiple matches, and avoids adding right-table columns."),
            ("How can `indicator=True` be used to audit pipeline coverage?",
             "By calculating `audit['_merge'].value_counts(normalize=True) * 100` to measure match percentage."),
            ("What is the 'Golden Rule of Relational Data'?",
             "Never merge two tables without first inspecting the grain of both tables, proving key uniqueness, and verifying the expected row count."),
            ("How do you test merge logic in automated CI/CD unit tests?",
             "Create minimal synthetic DataFrames with known edge cases (nulls, duplicates, orphans) and assert expected output shape and values.")
        ]),

        ("Real-World Scenarios & SQL", 15, [
            ("How does `pd.merge(A, B, on='k', how='inner')` map to SQL?",
             "`SELECT * FROM A INNER JOIN B ON A.k = B.k`."),
            ("How does `pd.merge(A, B, on='k', how='left')` map to SQL?",
             "`SELECT * FROM A LEFT JOIN B ON A.k = B.k`."),
            ("How does `pd.concat([A, B], axis=0, ignore_index=True)` map to SQL?",
             "`SELECT * FROM A UNION ALL SELECT * FROM B`."),
            ("How does an anti-join map to SQL?",
             "`SELECT * FROM A WHERE NOT EXISTS (SELECT 1 FROM B WHERE B.k = A.k)` or `LEFT JOIN ... WHERE B.k IS NULL`."),
            ("How does a semi-join map to SQL?",
             "`SELECT * FROM A WHERE EXISTS (SELECT 1 FROM B WHERE B.k = A.k)` or `WHERE A.k IN (SELECT k FROM B)`."),
            ("Why does SQL `UNION` differ from Pandas `concat(axis=0)`?",
             "SQL `UNION` automatically deduplicates identical rows. Pandas `pd.concat(axis=0)` performs `UNION ALL` (retaining all rows)."),
            ("How do you handle point-in-time joins when pricing changes over time?",
             "Use `pd.merge_asof(orders, prices, on='date', by='product_id', direction='backward')`."),
            ("What causes revenue double-counting when joining orders to payments?",
             "If an order was paid in two installments, joining payments to orders duplicates the order total across both payment rows."),
            ("How do you fix payment double-counting?",
             "Aggregate payments to the order grain (`payments.groupby('order_id')['paid_amt'].sum()`) before merging with orders."),
            ("What is the difference between repeated attributes and duplicate records?",
             "A repeated attribute is expected parent context in a 1:M merge. A duplicate record is an exact duplicate row at the child grain."),
            ("How do you calculate Customer Lifetime Value (LTV) across multiple tables?",
             "Merge orders with items and products to get line profit, then group by customer_id and sum profit across all lifetime orders."),
            ("How do you compute Marketing ROAS across multiple tables?",
             "Sum revenue generated by marketing channel, merge with total ad spend by channel, and compute `revenue / spend`."),
            ("Why can joining two high-cardinality tables cause out-of-memory errors?",
             "If keys are non-unique, memory consumption explodes quadratically ($O(N \\times M)$), exhausting cluster RAM."),
            ("How do you optimize a multi-table merge on a 50GB dataset?",
             "Filter unnecessary columns and rows early, cast strings to categories or integer codes, validate keys, or use PySpark/Polars."),
            ("What is the role of method chaining in multi-table pipelines?",
             "It enables clean, declarative, reproducible transformation flows: `orders.merge(...).merge(...).assign(...).groupby(...)`.")
        ])
    ]

    q_count = 1
    for sec_title, count, qas in interview_sections:
        cells.append(('markdown', f"### 📂 Section 57.{q_count//20 + 1}: {sec_title} ({count} Questions)"))
        for q, a in qas:
            md = f"""**Q{q_count:03d}: {q}**
> **Answer**: {a}
"""
            cells.append(('markdown', md))
            q_count += 1

    # Section 58: 50 Common Mistakes
    cells.append(('markdown', r"""---
# ⚠️ 58. 50 Common Relational & Merge Mistakes

Below are **50 critical mistakes** that lead to silent data corruption, memory crashes, and executive misreporting.

| # | Anti-Pattern / Mistake | Root Cause & Consequence | Professional Remedy |
| :--- | :--- | :--- | :--- |
| **01** | Merging without checking key uniqueness | Left dimension table has duplicates; causes silent Cartesian explosion | Always check `df[key].is_unique` before merging |
| **02** | Relying on default `how='inner'` | Inner join silently drops unmatched transactions and underreports revenue | Use `how='left'` for transactional reporting |
| **03** | Merging integer key with string key | Key dtypes mismatch; inner join silently returns 0 rows | Cast keys: `df['id'] = df['id'].astype(int)` |
| **04** | Ignoring trailing whitespace in keys | `'PROD_1 ' != 'PROD_1'`; rows silently dropped | Clean keys with `.str.strip()` |
| **05** | Case sensitivity in code merges | `'ny' != 'NY'`; geographical matches dropped | Normalize with `.str.upper()` |
| **06** | Accidental Many-to-Many merge | Non-unique keys on both sides; 100 rows become 2,400 rows | Enforce `validate='many_to_one'` |
| **07** | Summing parent metrics on child grain | Summing order shipping fee on line-item grain multiplies fee | Aggregate parent attributes at parent grain |
| **08** | Concat `axis=1` with mismatched index | Rows paired by index, not position; creates rows with NaNs | Use `.reset_index(drop=True)` or merge on explicit key |
| **09** | Concat `axis=0` without `ignore_index` | Duplicate index labels collide, breaking `.loc` lookups | Pass `ignore_index=True` |
| **10** | Accepting default `_x` and `_y` suffixes | Ambiguous column names (`status_x`, `status_y`) create confusion | Explicitly provide `suffixes=('_order', '_cust')` |
| **11** | Forgetting to drop redundant key | `left_on='c_id', right_on='id'` retains both columns | Chain `.drop(columns=['id'])` immediately |
| **12** | Writing Right Joins | Right joins reduce code readability | Swap table order and write a Left Join |
| **13** | Using Inner Merge for Semi-Join | Pollutes schema with right-table columns | Use `df_a[df_a['key'].isin(df_b['key'])]` |
| **14** | Anti-Join checking wrong column | Checking left key for NaN (left key is never NaN in left join) | Check `_merge == 'left_only'` or right table column |
| **15** | Calling `pd.concat()` in a loop | $O(N^2)$ memory copying; extreme latency | Collect in a list and call `pd.concat(list)` once |
| **16** | Merging on floating point numbers | IEEE 754 precision errors cause float inequality (`0.1+0.2 != 0.3`) | Round floats or use integer basis points |
| **17** | Passing comma-string for composite key | `on='k1, k2'` raises KeyError | Pass a list: `on=['k1', 'k2']` |
| **18** | Passing 1-string to `suffixes` | Raises ValueError (requires 2-tuple) | Pass 2-tuple: `suffixes=('_a', '_b')` |
| **19** | Assuming `merge()` sorts output | Keys are not sorted by default; assumptions fail | Set `sort=True` or call `.sort_values()` |
| **20** | Modifying input DataFrame in-place | Causes side effects in data pipelines | Use `df.copy()` inside transformation functions |
| **21** | Forgetting `indicator=True` in audit | `_merge` column does not exist by default | Pass `indicator=True` explicitly |
| **22** | Concat `axis=0` with casing divergence | `'Revenue'` vs `'revenue'` creates two columns | Lowercase headers with `.columns.str.lower()` |
| **23** | Reversing `validate` argument | Passing `1:m` instead of `m:1` causes MergeError | Left is first word, Right is second word |
| **24** | Dropping null foreign keys naively | Drops guest checkout transactions | Retain with Left Join and impute `'Guest'` |
| **25** | Averaging averages after merge | Unweighted mean overweights high-frequency entities | Calculate ratio of totals: `sum(A) / sum(B)` |
| **26** | Ignoring table grain before GroupBy | Grouping on child table using parent count | State aloud what 1 row represents before grouping |
| **27** | Index merge missing `right_index=True`| Key column not found in right columns | Pass `left_on='key', right_index=True` |
| **28** | Cross join without memory check | $100k \times 100k$ blows 80GB RAM | Estimate size with $N \times M \times \text{cols} \times 8$ |
| **29** | Merging on date without entity key | Cross-joins all customers active on that date | Merge on composite key `['date', 'cust_id']` |
| **30** | Assuming `.join()` defaults to inner | `.join()` defaults to `left`, preserving unmatched rows | Specify `how='inner'` if intersection is intended |
| **31** | Concatenating without `verify_integrity`| Silently allows colliding transaction IDs | Use `verify_integrity=True` on disjoint shards |
| **32** | Premature `reset_index` before concat | Erases DatetimeIndex on time series | Preserve index: `ignore_index=False` |
| **33** | Joining dirty bridge table | Duplicate lines in junction table multiply all items | Deduplicate bridge: `drop_duplicates(subset=[k1, k2])` |
| **34** | Unvalidated temporal merge | Order joined to price effective in future | Use `pd.merge_asof(direction='backward')` |
| **35** | Confusing `count()` with `nunique()` | Counting customer_id on item grain counts line items | Use `df['customer_id'].nunique()` |
| **36** | Missing parent rows in 1:1 merge | Profile missing for customer creates unexpected NaNs | Use `indicator=True` to audit profile coverage |
| **37** | Merging on dirty categorical codes | Unused categories cause merge mismatches | Align categories with `CategoricalDtype` |
| **38** | Double counting in order-to-payment join| Split payments duplicate order totals | Aggregate payments to order grain before merge |
| **39** | Assuming `.isin()` alters schema | It is a filter, not a join | Use `.merge()` if right columns are needed |
| **40** | Ignoring temporal order before merge_asof | `merge_asof` requires strictly sorted time keys | Sort both tables by timestamp before merging |
| **41** | Relying on CSV column order in concat | Relies on position instead of name | Standardize column names across all files |
| **42** | Neglecting orphan foreign keys | Silent financial leakages | Route orphans to dead-letter queue table |
| **43** | Merging on high-cardinality strings | High RAM consumption and slow hash joins | Map strings to integer categorical codes |
| **44** | Not asserting row count post-merge | Silent row multiplication slips into production | Assert `len(merged) == len(left)` |
| **45** | Chaining merges without column pruning | Accumulates 100+ unwanted columns | Prune: `df[['col1', 'col2']]` before merging |
| **46** | Overwriting original index in concat | Loss of original entity lineage | Use `keys=[...]` to preserve partition metadata |
| **47** | Treating repeated attributes as bugs | Junior analyst deletes valid 1:M rows | Recognize repeated attributes as valid context |
| **48** | Unhandled `MergeError` crashes pipeline | Pipeline terminates on minor data glitch | Catch `MergeError` and log to quarantine |
| **49** | Joining on non-standardized country names| `'USA'` vs `'United States'` drops records | Standardize with lookup map before join |
| **50** | Merging without business context | Technically correct code, analytically wrong result | Review ERD and business logic with stakeholders |
"""))

    # Section 59: Reusable validate_relationship Function
    cells.append(('markdown', r"""---
# 🛠️ 59. Production Reusable Function: `validate_relationship()`

Here is a modular, production-grade diagnostic engine that validates relationships, tests keys, enforces cardinality, and returns a comprehensive integrity audit report.
"""))

    cells.append(('code', """# 59. Production Reusable Relationship Validator
def validate_relationship(left, right, left_key, right_key, relationship="many_to_one"):
    \"\"\"
    Audits and validates the relational integrity between two DataFrames.
    relationship options: 'one_to_one', 'one_to_many', 'many_to_one', 'many_to_many'
    \"\"\"
    # 1. Uniqueness Checks
    l_uniq = left[left_key].is_unique
    r_uniq = right[right_key].is_unique
    l_nulls = int(left[left_key].isna().sum())
    r_nulls = int(right[right_key].isna().sum())
    
    # 2. Referential Match Rates
    l_keys_set = set(left[left_key].dropna())
    r_keys_set = set(right[right_key].dropna())
    shared_keys = l_keys_set.intersection(r_keys_set)
    unmatched_left = len(l_keys_set - shared_keys)
    unmatched_right = len(r_keys_set - shared_keys)
    
    # 3. Empirically Observed Relationship
    actual_rel = "one_to_one" if (l_uniq and r_uniq) else ("one_to_many" if l_uniq else ("many_to_one" if r_uniq else "many_to_many"))
    
    # 4. Perform validated merge
    val_status = "PASSED"
    err_msg = None
    try:
        merged = pd.merge(
            left, right,
            left_on=left_key, right_on=right_key,
            how="inner",
            validate=relationship
        )
        res_rows = len(merged)
    except pd.errors.MergeError as e:
        val_status = "FAILED"
        err_msg = str(e)
        res_rows = 0
        merged = pd.DataFrame()
        
    report = {
        "left_rows": len(left),
        "right_rows": len(right),
        "left_key": left_key,
        "right_key": right_key,
        "left_key_unique": l_uniq,
        "right_key_unique": r_uniq,
        "left_nulls": l_nulls,
        "right_nulls": r_nulls,
        "expected_relationship": relationship,
        "actual_relationship": actual_rel,
        "unmatched_left_keys": unmatched_left,
        "unmatched_right_keys": unmatched_right,
        "validation_status": val_status,
        "error_message": err_msg,
        "result_rows": res_rows
    }
    
    print("=== RELATIONSHIP VALIDATION REPORT ===")
    for k, v in report.items():
        print(f"  * {k:<25}: {v}")
    print("-" * 55)
    return report, merged

# Test on Orders (Many) -> Customers (One)
rep, m_out = validate_relationship(orders, customers, "customer_id", "customer_id", "many_to_one")
"""))

    # Section 60: Merge Audit Report Generator
    cells.append(('markdown', r"""---
# 📊 60. Enterprise Merge Audit Report Engine

In enterprise analytics, every table materialized in the data warehouse must have an accompanying **Merge Audit Manifest**.
"""))

    cells.append(('code', """# 60. Enterprise Merge Audit Manifest Generator
def generate_merge_audit_manifest(audit_steps):
    \"\"\"
    Consolidates multiple join validation steps into an executive audit DataFrame.
    \"\"\"
    audit_records = []
    for step in audit_steps:
        rec = {
            "left_table": step["left_name"],
            "right_table": step["right_name"],
            "left_rows": step["report"]["left_rows"],
            "right_rows": step["report"]["right_rows"],
            "result_rows": step["report"]["result_rows"],
            "relationship": step["report"]["expected_relationship"],
            "actual_rel": step["report"]["actual_relationship"],
            "unmatched_left": step["report"]["unmatched_left_keys"],
            "unmatched_right": step["report"]["unmatched_right_keys"],
            "status": step["report"]["validation_status"]
        }
        audit_records.append(rec)
    df_manifest = pd.DataFrame(audit_records)
    return df_manifest

# Execute multi-step audit run
step1_rep, _ = validate_relationship(orders, customers, "customer_id", "customer_id", "many_to_one")
step2_rep, _ = validate_relationship(order_items, products, "product_id", "product_id", "many_to_one")

audit_manifest = generate_merge_audit_manifest([
    {"left_name": "orders", "right_name": "customers", "report": step1_rep},
    {"left_name": "order_items", "right_name": "products", "report": step2_rep}
])

print("=== EXECUTIVE MERGE AUDIT MANIFEST ===")
audit_manifest
"""))

    return cells
