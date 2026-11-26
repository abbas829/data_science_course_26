"""
part10_workflows_interview.py
Sections 48 to 51:
48. Query Review Checklist
49. SQL + Pandas Professional Workflow
50. Professional SQL Style Guide
51. 125 Advanced SQL Interview Questions & Answers
"""

def get_cells():
    cells = []

    # Section 48: Query Review Checklist
    cells.append(('markdown', """---

## 48. The Senior SQL Query Review Checklist

Before opening a pull request or deploying an analytical model to dbt or production pipelines, run through the **15-Point Query Review Checklist**:

```text
┌────┬────────────────────────────────────┬────────────────────────────────────────────────────────────────────────┐
│ #  │ AUDIT QUESTION                     │ VERIFICATION CRITERIA & FAILURE SYMPTOM                                │
├────┼────────────────────────────────────┼────────────────────────────────────────────────────────────────────────┤
│ 1  │ What is the business question?     │ Can you state in 1 sentence what decision this query informs?          │
│ 2  │ What is the intended grain?        │ Does 1 row represent 1 customer, 1 order, or 1 item? Is it documented?│
│ 3  │ Are required tables minimal?       │ Can unneeded tables in the JOIN graph be safely pruned?                │
│ 4  │ Can JOINs multiply rows?           │ Are one-to-many relationships pre-aggregated before joining?           │
│ 5  │ Are NULLs handled defensively?     │ Are columns wrapped with COALESCE or checked with IS NULL?             │
│ 6  │ Are duplicates possible?           │ Does GROUP BY enforce natural business keys? (Avoid bandage DISTINCT). │
│ 7  │ Are filters SARGable?              │ Are indexed columns free of function wrapping in the WHERE clause?     │
│ 8  │ Is aggregation at correct level?   │ Do non-aggregated SELECT columns strictly match GROUP BY expressions?  │
│ 9  │ Are window partitions correct?     │ Does OVER() contain PARTITION BY unless a global running total is meant?│
│ 10 │ Are date calculations deterministic│ Are ISO formats (YYYY-MM-DD) used? Are timezone offsets accounted for?│
│ 11 │ Is division by zero mitigated?     │ Are variable denominators wrapped with NULLIF(denominator, 0)?         │
│ 12 │ Is the query readable & modular?   │ Are CTEs structured linearly with clear, noun-based identifiers?       │
│ 13 │ Is SELECT * eradicated?            │ Are all projected columns explicitly named and aliased?                │
│ 14 │ Has the query plan been inspected? │ Does EXPLAIN QUERY PLAN show indexed searches rather than full scans?  │
│ 15 │ Has the result been validated?     │ Are row counts, boundary extremes, and reconciliation checksums verified│
└────┴────────────────────────────────────┴────────────────────────────────────────────────────────────────────────┘
```"""))

    # Section 49: SQL + Pandas Workflow
    cells.append(('markdown', """---

## 49. SQL + Pandas: The Professional Workflow & Architecture Boundary

In enterprise data science, SQL and Python are complementary:

```text
┌───────────────────────────────────────┐
│                 SQL                   │
│ • Filter terabytes to megabytes       │
│ • Enforce entity relationships        │
│ • Pre-aggregate to analytical grain   │
│ • Perform deterministic windowing     │
└──────────────────┬────────────────────┘
                   │ Data Handoff (pd.read_sql_query)
                   ▼
┌───────────────────────────────────────┐
│               PANDAS                  │
│ • Exploratory Data Analysis (EDA)     │
│ • Continuous statistical distributions│
│ • Complex non-relational reshaping    │
│ • Feature engineering & transformations│
└──────────────────┬────────────────────┘
                   │ Array Input
                   ▼
┌───────────────────────────────────────┐
│        SCIKIT-LEARN / PYTORCH         │
│ • Predictive Machine Learning         │
│ • Clustering & Anomaly Detection      │
│ • Deep Learning Neural Networks       │
└───────────────────────────────────────┘
```

Let us demonstrate the seamless end-to-end handoff from an optimized SQL query into a pandas analytical workflow:"""))

    cells.append(('code', """# Professional SQL to Pandas Integration Pattern
sql_pipeline = \"\"\"
WITH customer_mart AS (
    SELECT 
        c.customer_id,
        c.customer_segment,
        c.income,
        COUNT(DISTINCT o.order_id) AS completed_orders,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS lifetime_spend
    FROM customers c
    JOIN orders o ON c.customer_id = o.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
      AND c.income IS NOT NULL
      AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY c.customer_id, c.customer_segment, c.income
)
SELECT *
FROM customer_mart
WHERE completed_orders > 0;
\"\"\"

# Ingest directly into Pandas DataFrame
df_mart = pd.read_sql_query(sql_pipeline, conn)

print("Pandas DataFrame successfully materialized from SQL data mart:")
print(f"Shape: {df_mart.shape[0]} rows, {df_mart.shape[1]} columns")
display(df_mart.head())

# Perform downstream statistical exploration in Python
summary_stats = df_mart.groupby('customer_segment')[['income', 'completed_orders', 'lifetime_spend']].agg(['mean', 'median', 'std'])
display(summary_stats)
"""))

    # Section 50: Style Guide
    cells.append(('markdown', """---

## 50. The Professional SQL Style Guide

Adopt the following standard conventions across all production SQL repositories:

### 1. Keyword Casing
Capitalize all SQL keywords (`SELECT`, `FROM`, `WHERE`, `GROUP BY`, `WITH RECURSIVE`, `OVER`, `PARTITION BY`).

### 2. Table & Column Identifiers
Use lower snake_case for all table and column names (`customer_id`, `order_items`, `gross_revenue`).

### 3. CTE Naming
Name CTEs as clear, noun-based entities reflecting their transformation stage:
* `base_orders`: Raw pruned records
* `clean_customers`: Validated, cleansed records
* `customer_aggregations`: Summary metrics grouped to target grain
* `ranked_products`: Window functions and analytical ordering applied
* `final_mart`: Clean outer projection ready for ingestion

### 4. Code Formatting & Indentation
Indent clauses by 4 spaces. Place commas at the end of lines or aligned cleanly at the start. Align `JOIN` and `ON` conditions vertically:
```sql
WITH base_orders AS (
    SELECT 
        o.order_id,
        o.customer_id,
        o.order_date
    FROM orders o
    WHERE o.status = 'Completed'
)
```

### 5. Comments
Comment **why** business logic exists, not **what** SQL keywords do:
* **Bad**: `-- Filter for status Completed`
* **Good**: `-- Exclude cancelled/pending orders to conform with GAAP revenue recognition rules`

### 6. Anti-Patterns to Ban
* Avoid `SELECT *` in production queries.
* Ban magic numbers (e.g. `WHERE spend > 452.12`); define thresholds in self-documenting CTEs.
* Prohibit Band-Aid `DISTINCT` calls that mask unaddressed join explosions."""))

    # Section 51: 125 Interview Questions
    cells.append(('markdown', """---

## 51. Advanced SQL Senior Interview Vault (125 Questions & Answers)

This comprehensive repository prepares you for technical interviews at top technology companies, hedge funds, and enterprise data platforms.

The questions are organized across 8 strategic domains:
1. **Recursive CTEs & Hierarchies** (Questions 1–20)
2. **Data Quality & Schema Integrity** (Questions 21–40)
3. **Window Functions & Analytics** (Questions 41–60)
4. **CTEs, Subqueries & Relational Logic** (Questions 61–75)
5. **Query Optimization & Plan Internals** (Questions 76–95)
6. **SQL Debugging & Anti-Patterns** (Questions 96–105)
7. **Data Scientist & ML SQL Engineering** (Questions 106–115)
8. **Executive Case & Architecture Scenarios** (Questions 116–125)

---

### Part 1: Recursive CTEs & Hierarchies (Questions 1–20)

1. **What is a Recursive CTE and when is it required?**  
   *Answer*: A Common Table Expression that references its own name. It is required for graph traversal, hierarchical tree decomposition (org charts, taxonomies), transitive closures, and sequence generation without procedural `WHILE` loops.

2. **What are the structural components of a Recursive CTE?**  
   *Answer*: (1) The `WITH RECURSIVE` declaration; (2) The Anchor Member (seed query executed once); (3) The `UNION ALL` operator; (4) The Recursive Member (referencing the CTE); (5) The Termination Condition (a `WHERE` clause halting expansion).

3. **Why is UNION ALL required instead of UNION in recursive queries?**  
   *Answer*: `UNION` requires sorting and de-duplicating rows at every recursive iteration, creating severe performance bottlenecks. `UNION ALL` simply appends rows directly to the accumulator. Most engines enforce `UNION ALL`.

4. **How does the relational engine execute a recursive CTE under the hood?**  
   *Answer*: The engine initializes two internal structures: an *Accumulator Table* and a *Working Table*. It runs the anchor query, populating both. It then repeatedly evaluates the recursive query using the working table as input, replacing the working table with the new output and appending to the accumulator, until the working table is empty.

5. **How do you prevent infinite recursion in a cyclic graph?**  
   *Answer*: (1) Implement a hard depth ceiling (`WHERE depth < max_depth`); (2) Maintain a path string tracking visited IDs (e.g., `,1,4,12,`) and check `WHERE INSTR(path, ',' || next_id || ',') = 0`.

6. **How do you perform top-down vs. bottom-up hierarchy traversal?**  
   *Answer*: Top-down anchors at the root (`manager_id IS NULL`) and joins `emp.manager_id = cte.emp_id`. Bottom-up anchors at a leaf node (`emp_id = target`) and joins `mgr.emp_id = cte.manager_id`.

7. **How do you calculate the depth or level of each node in a tree?**  
   *Answer*: Set `0 AS depth` in the anchor member, and project `cte.depth + 1` in the recursive member.

8. **How do you construct a full breadcrumb path string (e.g. Category > Subcat > Leaf)?**  
   *Answer*: Cast the root name to text in the anchor (`CAST(name AS TEXT) AS path`), and concatenate in the recursive member (`cte.path || ' > ' || child.name`).

9. **How can you generate an arbitrary calendar sequence using recursive SQL?**  
   *Answer*: Anchor on the start date (`SELECT DATE('2024-01-01') AS dt`), and recurse using date modifiers (`SELECT DATE(dt, '+1 day') WHERE dt < end_date`).

10. **How do you calculate the total transitive descendant count for every manager?**  
    *Answer*: Use a recursive CTE to generate all transitive `(ancestor_id, descendant_id)` pairs by starting with direct reports and recursively following employee manager relationships, then group by `ancestor_id` and compute `COUNT(descendant_id)`.

11. **Can a recursive CTE reference multiple other CTEs?**  
    *Answer*: Yes. A recursive statement can begin with non-recursive base CTEs, followed by the recursive CTE, followed by downstream analytical CTEs.

12. **Can a recursive CTE have multiple anchor members?**  
    *Answer*: Yes, multiple anchor queries can be combined with `UNION ALL` before the recursive member.

13. **What is the maximum recursion depth limit in major database engines?**  
    *Answer*: SQLite defaults to 1,000 (configurable via `max_recursion_depth`). SQL Server defaults to 100 (`OPTION (MAXRECURSION N)`). PostgreSQL has no hardcoded limit but is bounded by available RAM/stack space.

14. **How do you identify leaf nodes in a hierarchical table?**  
    *Answer*: Using `WHERE NOT EXISTS (SELECT 1 FROM table child WHERE child.parent_id = parent.id)`.

15. **How do you find the root ancestor for any given node?**  
    *Answer*: Propagate the root identifier downward from the anchor member (`root_id = id`) unchanged across all recursive iterations.

16. **How do you roll up financial budgets across a corporate hierarchy?**  
    *Answer*: Generate all transitive supervisor-subordinate relationships via a recursive CTE, join to employee compensation, and `SUM(salary)` grouped by supervisor ID.

17. **What is an Adjacency List model vs. Nested Set model?**  
    *Answer*: Adjacency List stores parent pointers (`parent_id`) on each row (simple writes, requires recursive queries to read). Nested Set stores left and right integer bounds (fast subtree reads without recursion, very expensive tree updates).

18. **How do you detect orphaned nodes in a hierarchy?**  
    *Answer*: `SELECT * FROM tree WHERE parent_id IS NOT NULL AND parent_id NOT IN (SELECT id FROM tree)`.

19. **How do you traverse a Directed Acyclic Graph (DAG) with multiple parents (e.g. BOM)?**  
    *Answer*: Same recursive CTE structure, but tracking composite visited paths to handle nodes reachable via multiple converging branches.

20. **Why are recursive CTEs preferred over procedural cursors or UDF loops?**  
    *Answer*: Recursive CTEs are declarative, fully managed by the query planner, execute within engine memory buffers, and avoid network context switching.

---

### Part 2: Data Quality & Schema Integrity (Questions 21–40)

21. **What are the 7 core dimensions of data quality?**  
    *Answer*: Completeness, Uniqueness, Validity, Consistency, Accuracy, Referential Integrity, and Timeliness.

22. **What is the difference between COUNT(*) and COUNT(column)?**  
    *Answer*: `COUNT(*)` counts all physical rows meeting predicate criteria. `COUNT(col)` counts only rows where `col IS NOT NULL`.

23. **How do you construct a reusable missing value report across multiple columns?**  
    *Answer*: Use conditional aggregation: `SUM(CASE WHEN col IS NULL THEN 1 ELSE 0 END)` and divide by `COUNT(*)` to obtain percentage completeness.

24. **What is a Natural Key vs. a Surrogate Key vs. a Business Key?**  
    *Answer*: Natural key: exists in physical world (SSN). Surrogate key: synthetic DB identifier (auto-incrementing integer). Business key: logical combination of attributes defining uniqueness from a business standpoint.

25. **Why can duplicate detection fail if based solely on primary keys?**  
    *Answer*: Upstream systems may assign new primary keys to duplicate real-world transactions or customer registrations. Audits must evaluate the underlying business key.

26. **How do you identify duplicate business keys in SQL?**  
    *Answer*: `SELECT key_cols, COUNT(*) FROM tbl GROUP BY key_cols HAVING COUNT(*) > 1`.

27. **What is an orphan record and how is it detected?**  
    *Answer*: A child record whose foreign key references a non-existent parent primary key. Detected using: `SELECT c.* FROM child c LEFT JOIN parent p ON c.fk = p.pk WHERE p.pk IS NULL`.

28. **How do you validate categorical consistency across inconsistent casings?**  
    *Answer*: Normalize strings with `LOWER(TRIM(col))` and compare against an approved white-list table or `IN (...)` domain.

29. **What is referential integrity and how does SQL enforce it?**  
    *Answer*: The relational guarantee that foreign keys point to existing primary keys. Enforced declaratively via `FOREIGN KEY ... REFERENCES` DDL constraints.

30. **How do you audit out-of-bounds numeric data?**  
    *Answer*: Enforce business range boundaries using `WHERE val < min_bound OR val > max_bound`.

31. **What is the danger of NULLs in Boolean arithmetic?**  
    *Answer*: SQL uses three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`). Expressions involving NULL evaluate to `UNKNOWN`. In `WHERE` clauses, `UNKNOWN` is treated as false, silently filtering rows.

32. **How does COALESCE differ from IFNULL?**  
    *Answer*: `COALESCE` is ANSI SQL standard and accepts arbitrary arguments, returning the first non-NULL value. `IFNULL` is dialect-specific and strictly takes two arguments.

33. **How do you check that an order date does not precede a user's creation date?**  
    *Answer*: `SELECT * FROM orders o JOIN users u ON o.user_id = u.user_id WHERE o.order_date < u.created_at`.

34. **How do you design an automated Data Quality Scorecard in SQL?**  
    *Answer*: Write a series of validation queries combined with `UNION ALL`, projecting `check_name`, `table_name`, `failed_rows`, `total_rows`, `failure_rate`, and assign `PASS/WARNING/FAIL` statuses.

35. **What is cross-column consistency?**  
    *Answer*: Verifying that correlated columns make sense together (e.g., if `status = 'Shipped'`, then `shipping_tracking_number IS NOT NULL`).

36. **How do you identify ghost records (completed parents with zero children)?**  
    *Answer*: `SELECT p.* FROM parent p LEFT JOIN child c ON p.id = c.parent_id WHERE c.id IS NULL AND p.status = 'Completed'`.

37. **Why should financial balances be validated with checksum differences?**  
    *Answer*: To ensure double-entry accounting holds: `ABS(SUM(debits) - SUM(credits)) < 0.01`.

38. **How do you handle timestamps with mixed time zones?**  
    *Answer*: Convert all incoming operational timestamps to UTC at ingestion before persisting to analytical tables.

39. **How do you write a query that isolates un-trimmed trailing whitespace?**  
    *Answer*: `SELECT * FROM tbl WHERE col != TRIM(col)`.

40. **How do you integrate SQL data quality audits into an MLOps pipeline?**  
    *Answer*: Execute audit checks prior to model training; if any check produces `FAIL`, trigger a non-zero exit code to halt the pipeline.

---

### Part 3: Window Functions & Analytics (Questions 41–60)

41. **What is the fundamental difference between GROUP BY and Window Functions?**  
    *Answer*: `GROUP BY` collapses rows to unique group combinations; Window functions evaluate metrics across row sets while preserving every individual row of detail.

42. **What does the OVER() clause signify?**  
    *Answer*: It signals that the preceding function is an analytical window function and defines the partition, order, and framing boundaries.

43. **What is the default window frame when ORDER BY is specified inside OVER()?**  
    *Answer*: `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`.

44. **What is the difference between ROW_NUMBER(), RANK(), and DENSE_RANK()?**  
    *Answer*: `ROW_NUMBER()` assigns strictly sequential integers (1, 2, 3, 4). `RANK()` assigns identical ranks to ties and skips subsequent numbers (1, 2, 2, 4). `DENSE_RANK()` assigns identical ranks to ties without skipping (1, 2, 2, 3).

45. **How does NTILE(K) distribute rows when the total count is not divisible by K?**  
    *Answer*: The extra rows are distributed one by one to the earliest buckets (e.g. 10 rows into 4 buckets: 3, 3, 2, 2).

46. **What is the difference between ROWS and RANGE in window frames?**  
    *Answer*: `ROWS` evaluates physical row offsets. `RANGE` evaluates logical value offsets (treating peer ties as a single collective boundary).

47. **How do you compute a trailing 7-day moving average in SQL?**  
    *Answer*: On a table pre-aggregated to daily grain: `AVG(daily_val) OVER (ORDER BY date_col ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)`.

48. **How do you compute Month-over-Month growth using LAG()?**  
    *Answer*: `ROUND(100.0 * (revenue - LAG(revenue, 1) OVER (ORDER BY month)) / NULLIF(LAG(revenue, 1) OVER (ORDER BY month), 0), 2)`.

49. **Can window functions be nested inside other window functions?**  
    *Answer*: No, ANSI SQL forbids direct nesting of window functions (`SUM(AVG(x) OVER ()) OVER ()`). You must use layered CTEs.

50. **Can window functions be used directly in the WHERE clause?**  
    *Answer*: No, because `WHERE` filters rows before window functions are evaluated in the SQL processing pipeline. You must wrap the window function in a CTE or subquery.

51. **What is the difference between LEAD() and LAG()?**  
    *Answer*: `LAG(col, K)` accesses values $K$ rows prior; `LEAD(col, K)` accesses values $K$ rows ahead.

52. **How do you retrieve the first and last value in a partition?**  
    *Answer*: Using `FIRST_VALUE(col) OVER (...)` and `LAST_VALUE(col) OVER (... ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)`.

53. **Why does LAST_VALUE() often return unexpected results?**  
    *Answer*: Because the default frame is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, so `LAST_VALUE()` evaluates to the current row. You must explicitly extend the frame to `UNBOUNDED FOLLOWING`.

54. **How do you compute a cumulative running total?**  
    *Answer*: `SUM(val) OVER (PARTITION BY group_col ORDER BY order_col)`.

55. **How do you find the median using window functions in SQLite?**  
    *Answer*: Sort rows with `ROW_NUMBER()`, compute `COUNT(*) OVER ()`, and average the middle 1 or 2 rows.

56. **What is the execution cost of multiple window functions with different PARTITION BY clauses?**  
    *Answer*: Each unique `PARTITION BY` / `ORDER BY` specification requires a separate sorting pass over the dataset.

57. **How do you calculate the difference between each order and the customer's maximum order?**  
    *Answer*: `val - MAX(val) OVER (PARTITION BY customer_id)`.

58. **How does CUME_DIST() differ from PERCENT_RANK()?**  
    *Answer*: `CUME_DIST()` calculates the fraction of rows with values $\\le$ current value ($np / N$). `PERCENT_RANK()` calculates the relative rank: $(rank - 1) / (N - 1)$.

59. **How do you retrieve the top 3 products per category?**  
    *Answer*: Use a CTE with `DENSE_RANK() OVER (PARTITION BY category ORDER BY sales DESC) AS rnk`, then filter `WHERE rnk <= 3`.

60. **Can window functions be used alongside GROUP BY in the same query block?**  
    *Answer*: Yes. In that case, the window function evaluates across the *aggregated group rows* after `GROUP BY` completes.

---

### Part 4: CTEs, Subqueries & Relational Logic (Questions 61–75)

61. **What is a Common Table Expression (CTE)?**  
    *Answer*: A named temporary result set defined using `WITH` that exists solely within the execution scope of a single SQL statement.

62. **What are the primary architectural advantages of CTEs over nested subqueries?**  
    *Answer*: Improved readability, linear top-to-bottom debugging, modular reusability within the same statement, and support for recursion.

63. **What is a Correlated Subquery?**  
    *Answer*: A subquery that references columns from the outer query, conceptually forcing row-by-row re-evaluation.

64. **How do you convert a correlated subquery into a join?**  
    *Answer*: Pre-aggregate the inner table in a CTE by the correlation key, then `LEFT JOIN` the CTE to the outer table.

65. **What is the difference between EXISTS and IN?**  
    *Answer*: `EXISTS` tests Boolean existence and short-circuits on the first match. `IN` evaluates equality against an explicit set or materialized list.

66. **What is CTE Materialization vs. Inlining?**  
    *Answer*: Inlining treats the CTE like a macro, pasting its definition into the main query. Materialization executes the CTE once, caches the result in temporary storage, and reads from the cache.

67. **Can a CTE reference a previously defined CTE in the same WITH block?**  
    *Answer*: Yes, CTEs can reference any previously defined CTE in the same statement.

68. **What is the difference between INNER JOIN, LEFT JOIN, and CROSS JOIN?**  
    *Answer*: `INNER JOIN` returns matching rows from both tables. `LEFT JOIN` returns all rows from the left table plus matching right rows (or NULLs). `CROSS JOIN` produces the Cartesian product of all rows.

69. **When is a CROSS JOIN legitimate in analytics engineering?**  
    *Answer*: When creating grid scaffolds (e.g. cross joining all customers with all calendar months to identify inactive periods).

70. **What is the difference between WHERE and HAVING?**  
    *Answer*: `WHERE` filters physical rows before aggregation; `HAVING` filters aggregated group results after `GROUP BY`.

71. **Can HAVING be used without a GROUP BY clause?**  
    *Answer*: Yes, in aggregate queries where the entire table forms an implicit single group (e.g., `SELECT AVG(price) FROM products HAVING AVG(price) > 50`).

72. **What is a Derived Table?**  
    *Answer*: An unnamed subquery placed in the `FROM` clause that requires an alias.

73. **How does standard SQL evaluate NULLs in GROUP BY?**  
    *Answer*: All `NULL` values are gathered into a single distinct group.

74. **What is the danger of self-joins on large transactional tables?**  
    *Answer*: They can create quadratic $O(N^2)$ row explosion if join predicates are not tightly indexed and restricted.

75. **How do you emulate FULL OUTER JOIN in SQLite?**  
    *Answer*: Combine a `LEFT JOIN` query with a `LEFT JOIN` reversing the tables where the right key is NULL using `UNION ALL`.

---

### Part 5: Query Optimization & Plan Internals (Questions 76–95)

76. **What is EXPLAIN QUERY PLAN and how do you read its output?**  
    *Answer*: A command displaying the high-level strategy chosen by the SQLite optimizer. Scan = table scan; Search = index seek; Temp B-Tree = temporary sorting storage.

77. **What is a B-Tree Index and how does it accelerate searches?**  
    *Answer*: A self-balancing search tree maintaining sorted keys, reducing lookup complexity from $O(N)$ full table scan to $O(\\log N)$ tree traversal.

78. **What is a Covering Index?**  
    *Answer*: An index containing all columns requested by a query, allowing the database to satisfy the query entirely from the index without reading the underlying table heap.

79. **Why does SELECT * harm performance in analytical databases?**  
    *Answer*: It increases disk I/O, saturates memory caches, prevents covering index usage, and inflates network payload sizes.

80. **What is SARGability?**  
    *Answer*: Search Argument Ability: formatting predicates so the optimizer can utilize an index seek rather than evaluating expressions row-by-row.

81. **Why does `WHERE YEAR(date) = 2024` prevent index seeks?**  
    *Answer*: Because the function call must be evaluated for every physical row; rewritten as `date >= '2024-01-01' AND date < '2025-01-01'`, the index can be sought directly.

82. **What are the performance trade-offs of adding secondary indexes?**  
    *Answer*: Faster reads vs. slower writes (`INSERT`/`UPDATE`/`DELETE` must update index B-Trees) and additional disk/RAM storage overhead.

83. **What is Predicate Pushdown?**  
    *Answer*: An optimizer optimization that pushes filter conditions down into the storage scan layer before joins or aggregations are computed.

84. **What causes JOIN Explosion and how is it resolved?**  
    *Answer*: Joining multiple 1-to-many tables concurrently. Resolved by pre-aggregating child tables to parent grain prior to joining.

85. **Why can leading wildcards (`LIKE '%smith'`) not use standard B-Tree indexes?**  
    *Answer*: B-Trees sort from left to right; a wildcard at the beginning eliminates the sorting advantage, forcing a full scan.

86. **What is a Table Scan and when is it acceptable?**  
    *Answer*: Reading every physical data page of a table. Acceptable for tiny reference tables or when selecting a large majority (>30%) of table rows.

87. **How does SQLite optimize IN clauses with large value lists?**  
    *Answer*: It creates an ephemeral in-memory index or hash table to perform rapid lookups.

88. **What is Cardinality in database indexing?**  
    *Answer*: The number of unique values in a column. High cardinality (e.g., UUID) makes excellent indexes; low cardinality (e.g., Boolean) often does not.

89. **What is Composite Index column ordering significance?**  
    *Answer*: Indexes are sorted by the first column, then the second. A composite index on `(A, B)` optimizes queries filtering on `A` or `(A, B)`, but cannot optimize queries filtering on `B` alone.

90. **What is the cost of temporary B-Trees (`USE TEMP B-TREE`)?**  
    *Answer*: Memory allocation and disk spills when intermediate sort operations exceed RAM working buffers.

91. **How do you force the SQLite optimizer to use a specific index?**  
    *Answer*: Using the `INDEXED BY index_name` clause (though generally discouraged unless testing).

92. **Why does `DISTINCT` often degrade analytical query speed?**  
    *Answer*: It forces an explicit sort or hash aggregation pass to de-duplicate rows after the query completes.

93. **How does columnar storage (e.g. BigQuery, Snowflake) differ from row-based SQLite?**  
    *Answer*: Columnar engines read only the specific columns requested across disk blocks, drastically accelerating wide-table aggregations.

94. **What is an Ephemeral Index in SQLite execution plans?**  
    *Answer*: An index constructed on the fly in temporary memory for the duration of a single query statement.

95. **How do you diagnose why an index is ignored?**  
    *Answer*: Run `EXPLAIN QUERY PLAN`, check for type mismatches (comparing string to int), non-SARGable functions, or low cardinality.

---

### Part 6: SQL Debugging & Anti-Patterns (Questions 96–105)

96. **How do you debug a query that produces duplicate rows?**  
    *Answer*: Inspect table row counts at each CTE stage; check join keys for one-to-many cardinality; test join conditions in isolation.

97. **What happens when you join on a column containing NULLs?**  
    *Answer*: In standard SQL, `NULL = NULL` is `UNKNOWN`, so rows with NULL keys never match in an inner join.

98. **Why does `COUNT(DISTINCT a, b)` fail in some dialects, and what is the fix?**  
    *Answer*: Some dialects do not support multi-column distinct counts. Fix: `COUNT(DISTINCT a || '-' || b)` or pre-aggregate `(a, b)` in a CTE.

99. **How do you debug an analytical discrepancy between two reporting dashboards?**  
    *Answer*: Align definitions; verify table grains; check timezone conversions; compare filter dates and order status inclusions.

100. **What is the risk of using `BETWEEN '2024-01-01' AND '2024-01-31'` on timestamps?**  
     *Answer*: `'2024-01-31'` evaluates to `'2024-01-31 00:00:00'`, excluding events occurring during the rest of that day. Fix: use `< '2024-02-01'`.

101. **Why should you never store monetary values as floating point numbers?**  
     *Answer*: Binary floating-point representation causes imprecise rounding errors (e.g., 0.1 + 0.2 != 0.3). Use `DECIMAL` or integer cents.

102. **What is the difference between UNION and UNION ALL performance-wise?**  
     *Answer*: `UNION ALL` simply appends; `UNION` executes an expensive de-duplication sort.

103. **How do you detect silent truncation in text columns?**  
     *Answer*: Check string lengths: `MAX(LENGTH(col))` against expected schema limits.

104. **What causes a `Cartesian Product` in a query?**  
     *Answer*: Omitting the `ON` condition in a join or accidentally using commas between table names in the `FROM` clause.

105. **How do you safely update records using values from another table?**  
     *Answer*: Wrap updates in a transaction, test with a `SELECT` first, and use correlated subqueries or `UPDATE ... FROM` syntax.

---

### Part 7: Data Scientist & ML SQL Engineering (Questions 106–115)

106. **What is Feature Store generation in SQL?**  
     *Answer*: Transforming raw operational event logs into normalized, entity-level feature vectors (e.g. 30-day spend, velocity, recency) for ML training.

107. **How do you prevent data leakage in time-series feature engineering?**  
     *Answer*: Enforce strict temporal cutoffs: all window frames and historical aggregations must evaluate `WHERE event_time < observation_time`.

108. **How do you compute One-Hot Encoding natively in SQL?**  
     *Answer*: Use conditional indicators: `CASE WHEN category = 'Electronics' THEN 1 ELSE 0 END AS is_electronics`.

109. **How do you calculate the Interquartile Range (IQR) for ML outlier pruning?**  
     *Answer*: Calculate Q1 and Q3 using percentiles or NTILEs, compute $IQR = Q3 - Q1$, and filter rows outside $[Q1 - 1.5 \\times IQR, Q3 + 1.5 \\times IQR]$.

110. **How do you generate reproducible random train/test splits in SQL?**  
     *Answer*: Hash the entity ID with a seed: `ABS(RANDOM()) % 100 < 80` (80% train / 20% test).

111. **How do you perform Min-Max normalization in SQL?**  
     *Answer*: `(val - MIN(val) OVER ()) / NULLIF(MAX(val) OVER () - MIN(val) OVER (), 0)`.

112. **How do you compute standard Z-scores natively in SQL?**  
     *Answer*: `(val - AVG(val) OVER ()) / NULLIF(STDEV(val) OVER (), 0)`.

113. **How do you calculate customer churn labels for supervised classification?**  
     *Answer*: Check if any order exists in the subsequent observation window: `CASE WHEN MAX(order_date) < cutoff THEN 1 ELSE 0 END`.

114. **How do you compute collaborative filtering user-item co-occurrence matrices?**  
     *Answer*: Self-join order items on `order_id` where `product_id_a < product_id_b` and count shared orders.

115. **Why should training features be materialized into physical tables rather than queried as live views?**  
     *Answer*: Materialization guarantees reproducibility across model training runs and eliminates redundant compute overhead.

---

### Part 8: Executive Case & Architecture Scenarios (Questions 116–125)

116. **How would you architect a scalable Customer 360 data mart?**  
     *Answer*: Layered CTE architecture: (1) Prune base events; (2) Clean dirty demographics; (3) Pre-aggregate transactional spend; (4) Calculate window rankings; (5) Categorize marketing tiers.

117. **How do you design a top-N-per-group analytical query?**  
     *Answer*: Use `ROW_NUMBER() OVER (PARTITION BY group_col ORDER BY metric DESC) AS rn`, then filter `WHERE rn <= N` in an outer query.

118. **How do you calculate customer cohort retention over 12 months?**  
     *Answer*: Assign each customer to their acquisition month; join subsequent activity; group by acquisition month and elapsed month offset.

119. **How do you detect anomalous transactions without machine learning?**  
     *Answer*: Combine statistical thresholds (Z-score $\\ge 3.0$, IQR fences) with rule-based velocity limits (e.g. $\\ge 3$ orders in 24 hours).

120. **How do you ensure financial reconciliation between orders and general ledger?**  
     *Answer*: Build automated balance audits verifying that sum of line items minus discounts matches total order header billing.

121. **How do you handle schema evolution (e.g. new column added upstream)?**  
     *Answer*: Explicitly list required columns in queries; use schema migration tools (dbt, Flyway) with automated regression tests.

122. **What strategy would you use to optimize an hourly ETL query that takes 4 hours?**  
     *Answer*: (1) Inspect execution plan; (2) Verify indexes on join and filter keys; (3) Pre-aggregate large child tables; (4) Convert full refreshes to incremental partitions.

123. **How do you design a database to track audit history (Slowly Changing Dimensions Type 2)?**  
     *Answer*: Include `valid_from`, `valid_to`, and `is_current` columns; close previous versions and insert new rows on change.

124. **How do you balance write throughput vs. read performance in operational analytics?**  
     *Answer*: Separate operational OLTP (minimal indexes for fast writes) from analytical OLAP/data marts (heavily indexed and pre-aggregated for fast reads) via asynchronous CDC replication.

125. **What is the golden rule of senior SQL engineering?**  
     *Answer*: **Know your grain, check your data quality, optimize with execution plans, and validate every mathematical output before sharing with stakeholders.**"""))

    return cells
