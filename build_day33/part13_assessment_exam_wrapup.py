"""
part13_assessment_exam_wrapup.py
Sections 57 to 61:
57. Final Mastery Assessment (75 Questions & Answers across 6 parts)
58. 90-Minute Practical SQL Exam (8 Core Scenarios + Executed Solutions)
59. Self-Assessment Competency Matrix & Scoring Rubric
60. Week 5 Final Review & SQL Skill Comparison Matrix
61. Day 34 Preview: Phase 4 — Data Analysis with Python & NumPy Fundamentals
"""

def get_cells():
    cells = []

    # Section 57: Final Mastery Assessment
    cells.append(('markdown', """---

## 57. Day 33 Final Mastery Assessment (75 Questions)

Test your end-to-end command of advanced SQL across 6 specialized testing domains:
* **Part A**: Recursive CTE Architecture & Tree Traversal (Questions 1–15)
* **Part B**: Data Quality Engineering & Validation Rules (Questions 16–30)
* **Part C**: Advanced Analytical Windows & CTE Reasoning (Questions 31–45)
* **Part D**: Query Execution Plans & Optimization Internals (Questions 46–55)
* **Part E**: Production Debugging & Anti-Pattern Diagnosis (Questions 56–65)
* **Part F**: Enterprise Business Reasoning & Metric Design (Questions 66–75)

---

### Questions 1–75

#### Part A: Recursive CTEs (1–15)
1. What error occurs if a recursive CTE lacks a WHERE clause in its recursive member?
2. Which SQL keyword connects the anchor member and recursive member?
3. How many times does the anchor member evaluate during execution?
4. In top-down org traversal, what column is joined to `cte.employee_id`?
5. How do you format a breadcrumb category trail string in recursive SQL?
6. What is the working table in a recursive CTE engine trace?
7. How does SQLite indicate that recursion has reached its hard termination limit?
8. How can a recursive CTE generate a continuous date sequence?
9. In bottom-up manager traversal, what is the anchor condition?
10. How do you track visited nodes to prevent cycles in graphs?
11. What is the output of `SELECT 1 UNION ALL SELECT n+1 FROM t WHERE n < 5`?
12. Why does `UNION` degrade recursive CTE performance compared to `UNION ALL`?
13. How do you find the depth of a specific node relative to the root?
14. Can an anchor member return multiple rows?
15. How do you identify leaf nodes that have zero child subcategories?

#### Part B: Data Quality (16–30)
16. What is the difference between data validity and data accuracy?
17. How does ANSI SQL evaluate `NULL = NULL`?
18. Write the expression to calculate missing percentage in a column `city`.
19. What is an orphan record in a relational database?
20. How do you detect duplicate records across natural business keys?
21. What happens if you execute `NOT IN (SELECT id FROM tbl)` when `tbl` has a NULL `id`?
22. How do you check if a customer order date violates chronological causality with signup date?
23. What status is assigned if a check has 0 failed rows?
24. How do you audit string columns for un-trimmed leading/trailing whitespace?
25. What is the primary difference between a natural key and a surrogate key?
26. How do you test whether foreign keys resolve to valid primary keys?
27. Why is `DISTINCT` an anti-pattern when used to mask join duplication?
28. How do you enforce numeric boundary checks for discount percentages?
29. What is referential integrity?
30. How do you structure a multi-check automated Data Quality Scorecard?

#### Part C: Analytical Windows & CTEs (31–45)
31. What is the default window frame when `ORDER BY` is present inside `OVER()`?
32. What is the difference between `RANK()` and `DENSE_RANK()`?
33. How does `ROW_NUMBER()` handle tied values in the `ORDER BY` clause?
34. Write the window expression to compute a 3-month trailing moving average.
35. What function accesses the value of a column 2 rows prior?
36. Why does `LAST_VALUE()` return the current row by default?
37. How do you partition a window function across multiple columns?
38. What does `NTILE(4)` calculate?
39. Can a window function be placed in a `HAVING` clause?
40. How do you calculate Month-over-Month percentage growth using `LAG()`?
41. What is the architectural purpose of a clean data layer in a multi-CTE query?
42. How does `CUME_DIST()` differ from `PERCENT_RANK()`?
43. How do you find the highest-paid employee in each department using window functions?
44. Why do window functions preserve table grain while `GROUP BY` collapses it?
45. How do you calculate a running cumulative percentage of total sales?

#### Part D: Optimization & Plans (46–55)
46. What does `SCAN TABLE` mean in an `EXPLAIN QUERY PLAN` output?
47. What does `SEARCH TABLE USING INDEX` indicate?
48. Why is `SELECT *` considered a dangerous production anti-pattern?
49. What is a SARGable query predicate?
50. What is a covering index?
51. What is JOIN Explosion?
52. How does pre-aggregation resolve JOIN explosion?
53. Why does wrapping a date column in `STRFTIME()` prevent index usage?
54. What is the write performance trade-off of secondary indexes?
55. What causes a temporary B-Tree (`USE TEMP B-TREE`) in query execution plans?

#### Part E: Debugging (56–65)
56. How do you fix a query where dividing by zero produces an engine crash?
57. Why does `WHERE col = NULL` always return zero records?
58. How do you fix a `CASE` statement that outputs unexpected NULL values?
59. Why does `LEFT JOIN ... WHERE right_table.col = 'Active'` behave like an `INNER JOIN`?
60. How do you fix integer division truncating decimals to zero?
61. What causes an infinite recursive loop in an employee hierarchy query?
62. How do you debug an analytical query returning 10x the expected revenue?
63. Why does `COUNT(col)` report fewer rows than `COUNT(*)`?
64. How do you fix a window function call placed inside a `WHERE` clause?
65. What causes lexicographical sorting errors on numeric IDs?

#### Part F: Business SQL & Metric Design (66–75)
66. How do you define Customer Lifetime Value (LTV) in SQL?
67. How do you calculate repeat customer conversion rate?
68. What is Average Order Value (AOV) and what grain must it be calculated at?
69. How do you design an RFM (Recency, Frequency, Monetary) segmentation model in SQL?
70. How do you calculate gross profit margin percentage at line-item grain?
71. What is a customer acquisition cohort?
72. How do you identify dormant customers who haven't ordered in 180 days?
73. How do you distinguish statistical anomalies from business fraud?
74. How do you calculate Year-over-Year (YoY) sales growth?
75. What is the golden rule of analytical query grain?

---

### Mastery Assessment Answer Key (1–75)

* **1**: Infinite recursion loop resulting in memory exhaustion or engine timeout.
* **2**: `UNION ALL`.
* **3**: Exactly once during initialization.
* **4**: `emp.manager_id = cte.employee_id`.
* **5**: `cte.path || ' > ' || child.category_name`.
* **6**: The intermediate table containing rows produced by iteration $k$ passed as input to iteration $k+1$.
* **7**: By hitting the max recursion depth limit (e.g. 1,000) or returning an empty working table.
* **8**: By seeding the start date and using `DATE(dt, '+1 day')` with a date ceiling termination predicate.
* **9**: `WHERE employee_id = target_id`.
* **10**: By tracking visited IDs in a delimited string and testing `INSTR(visited, ',' || id || ',') = 0`.
* **11**: Integers 1, 2, 3, 4, 5.
* **12**: `UNION` performs an expensive de-duplication sort at every iteration; `UNION ALL` simply appends.
* **13**: Start with `0 AS depth` in the anchor and add `1` on each recursive iteration.
* **14**: Yes, an anchor can return multiple root rows (e.g. multiple top-level categories).
* **15**: `WHERE NOT EXISTS (SELECT 1 FROM categories child WHERE child.parent_category_id = c.category_id)`.
* **16**: Validity verifies data respects format/range rules; accuracy verifies data matches real-world ground truth.
* **17**: Evaluates to `UNKNOWN`, which evaluates to false in `WHERE` predicates.
* **18**: `ROUND(100.0 * SUM(CASE WHEN city IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)`.
* **19**: A child record referencing a non-existent parent primary key.
* **20**: `GROUP BY business_key HAVING COUNT(*) > 1`.
* **21**: Returns zero rows because any comparison with NULL yields UNKNOWN.
* **22**: `WHERE order_date < signup_date`.
* **23**: `'PASS'`.
* **24**: `WHERE col != TRIM(col)`.
* **25**: Natural key exists in reality (email, SSN); surrogate key is an internal DB auto-increment or UUID.
* **26**: Using `LEFT JOIN parent p ON child.fk = p.pk WHERE p.pk IS NULL`.
* **27**: Because it masks accidental row multiplication caused by faulty joins rather than fixing the grain.
* **28**: `WHERE discount < 0.0 OR discount > 1.0`.
* **29**: The guarantee that relationships between foreign keys and primary keys remain unbroken and valid.
* **30**: Combine validation checks with `UNION ALL`, projecting failed rows, total rows, failure rate, and status.
* **31**: `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`.
* **32**: `RANK()` skips numbers after ties (1, 2, 2, 4); `DENSE_RANK()` numbers consecutively (1, 2, 2, 3).
* **33**: Assigns distinct, non-deterministic sequential integers to ties unless broken by secondary order keys.
* **34**: `AVG(rev) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)`.
* **35**: `LAG(col, 2) OVER (...)`.
* **36**: Because the default frame ends at `CURRENT ROW`; it must be extended to `UNBOUNDED FOLLOWING`.
* **37**: By listing multiple columns in `PARTITION BY col1, col2`.
* **38**: Divides an ordered dataset into 4 approximately equal quartiles.
* **39**: No, window functions cannot appear in `WHERE` or `HAVING` clauses.
* **40**: `ROUND(100.0 * (rev - LAG(rev, 1) OVER (ORDER BY m)) / NULLIF(LAG(rev, 1) OVER (ORDER BY m), 0), 2)`.
* **41**: To filter dirty rows, impute nulls, and normalize data before joins and aggregations.
* **42**: `CUME_DIST()` is $np/N$; `PERCENT_RANK()` is $(rank - 1)/(N - 1)$.
* **43**: `WITH r AS (SELECT *, DENSE_RANK() OVER (PARTITION BY dept ORDER BY sal DESC) AS rnk FROM emp) SELECT * FROM r WHERE rnk = 1`.
* **44**: Window functions append calculations across partitions while leaving the underlying physical rows intact.
* **45**: `ROUND(100.0 * SUM(sales) OVER (ORDER BY sales DESC) / SUM(sales) OVER (), 2)`.
* **46**: A full table scan where every page is read from disk.
* **47**: An efficient B-Tree index lookup.
* **48**: It increases I/O bandwidth, bloats memory caches, breaks covering indexes, and risks pipeline failure.
* **49**: A search argument that enables direct B-Tree index seeks (`col >= val`).
* **50**: An index containing all columns requested by a query, avoiding physical table reads entirely.
* **51**: Row multiplication caused by joining multiple 1-to-many tables concurrently.
* **52**: It collapses the child table to parent grain before joining, ensuring a 1:1 join.
* **53**: Function wrapping forces row-by-row execution, disabling B-Tree prefix traversal.
* **54**: Faster reads at the expense of slower inserts, updates, and deletes, plus added storage.
* **55**: Sorting or grouping operations that cannot be satisfied by an existing index order.
* **56**: Wrap the denominator with `NULLIF(denominator, 0)`.
* **57**: Because comparisons with NULL evaluate to UNKNOWN, which evaluates to false in WHERE.
* **58**: Add an explicit `ELSE` clause to handle unmatched conditions.
* **59**: Move the right-table condition into the `ON` clause.
* **60**: Cast at least one operand to float (e.g. `100.0 * a / b`).
* **61**: Missing termination clause, cyclic relationships, or joining inverted foreign keys.
* **62**: Check for JOIN explosion across 1:M tables and pre-aggregate child tables.
* **63**: `COUNT(col)` excludes NULL values in that specific column; `COUNT(*)` counts all rows.
* **64**: Wrap the window function in a CTE and filter in the outer query.
* **65**: Cast the text column to integer (`CAST(id AS INT)`) before sorting.
* **66**: Total cumulative revenue generated by a customer across all completed orders.
* **67**: Ratio of customers with $\\ge 2$ completed orders to total active customers.
* **68**: Total revenue divided by total completed orders; calculated at the order header grain.
* **69**: Pre-aggregate recency, frequency, monetary metrics, score with `NTILE(4)`, and segment via `CASE WHEN`.
* **70**: `ROUND(100.0 * (revenue - cogs) / NULLIF(revenue, 0), 2)`.
* **71**: A group of customers sharing the same initial acquisition month.
* **72**: Calculate `JULIANDAY(current_date) - JULIANDAY(latest_order_date) > 180`.
* **73**: Anomalies are statistical signals for investigation; fraud requires forensic intent and domain verification.
* **74**: Self-join monthly aggregations on `m24.month = m23.month AND m24.year = m23.year + 1`.
* **75**: **Always determine what one row represents before writing a single line of SQL.**"""))

    # Section 58: Practical SQL Exam
    cells.append(('markdown', """---

## 58. The 90-Minute Practical SQL Exam

Simulate a live enterprise technical assessment. Solve the 8 comprehensive business scenarios below using our database.

### Exam Instructions:
* **Time Allowed**: 90 Minutes
* **Passing Score**: 7 out of 8 scenarios completed correctly
* Write your queries in the blank exam workspace. Reference solutions are executed below.

### Exam Scenarios:
1. **Scenario 1 (Integrity Audit)**: Write a query identifying all orphan orders and orphan order items.
2. **Scenario 2 (Customer Spend Quartiles)**: Rank customers by total spend and assign them into 4 quartiles.
3. **Scenario 3 (Product Profit Leaderboard)**: Calculate profit margin % per product and rank within category.
4. **Scenario 4 (MoM Growth Rate)**: Compute monthly revenue and Month-over-Month percentage growth for 2024.
5. **Scenario 5 (Category Breadcrumb)**: Use a recursive CTE to output full category path strings.
6. **Scenario 6 (Anomalous Order Detection)**: Identify completed orders exceeding $\\$2,500$.
7. **Scenario 7 (Management Span)**: For every manager, compute their direct report count.
8. **Scenario 8 (Executive KPI Snapshot)**: Calculate enterprise total revenue, orders, active customers, and AOV in a single row."""))

    cells.append(('code', """-- Practical Exam: Blank Candidate Workspace
-- Write your 8 exam scenario queries here:
"""))

    cells.append(('markdown', """---

### Practical Exam Executed Reference Solutions"""))

    cells.append(('code', """# Exam Solution 1: Referential Integrity Audit
run_query(\"\"\"
SELECT 'orphan_orders' AS check_name, o.order_id AS entity_id FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id WHERE c.customer_id IS NULL
UNION ALL
SELECT 'orphan_order_items', oi.order_item_id FROM order_items oi LEFT JOIN orders o ON oi.order_id = o.order_id WHERE o.order_id IS NULL;
\"\"\")"""))

    cells.append(('code', """# Exam Solution 2: Customer Spend Quartiles
run_query(\"\"\"
WITH cust_spend AS (
    SELECT o.customer_id, ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS spend
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY o.customer_id
)
SELECT customer_id, spend, NTILE(4) OVER (ORDER BY spend DESC) AS spend_quartile FROM cust_spend LIMIT 10;
\"\"\")"""))

    cells.append(('code', """# Exam Solution 3: Product Profit Leaderboard
run_query(\"\"\"
SELECT product_id, product_name, category, price, cost,
       ROUND(100.0 * (price - cost) / NULLIF(price, 0), 2) AS margin_pct,
       DENSE_RANK() OVER (PARTITION BY category ORDER BY (price - cost) / NULLIF(price, 0) DESC) AS margin_rank
FROM products WHERE price > 0 AND category IS NOT NULL LIMIT 10;
\"\"\")"""))

    cells.append(('code', """# Exam Solution 4: MoM Growth Rate 2024
run_query(\"\"\"
WITH monthly AS (
    SELECT STRFTIME('%Y-%m', o.order_date) AS ym, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS rev
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND o.order_date LIKE '2024%' GROUP BY STRFTIME('%Y-%m', o.order_date)
)
SELECT ym, ROUND(rev, 2) AS revenue,
       ROUND(100.0 * (rev - LAG(rev, 1) OVER (ORDER BY ym)) / NULLIF(LAG(rev, 1) OVER (ORDER BY ym), 0), 2) AS mom_growth_pct
FROM monthly;
\"\"\")"""))

    cells.append(('code', """# Exam Solution 5: Recursive Category Breadcrumbs
run_query(\"\"\"
WITH RECURSIVE cat_tree AS (
    SELECT category_id, category_name, parent_category_id, CAST(category_name AS TEXT) AS path FROM categories WHERE parent_category_id IS NULL
    UNION ALL
    SELECT c.category_id, c.category_name, c.parent_category_id, ct.path || ' > ' || c.category_name FROM categories c JOIN cat_tree ct ON c.parent_category_id = ct.category_id
)
SELECT category_id, path FROM cat_tree LIMIT 10;
\"\"\")"""))

    cells.append(('code', """# Exam Solution 6: Anomalous Orders > $2,500
run_query(\"\"\"
SELECT o.order_id, o.customer_id, o.order_date, ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_total
FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.status = 'Completed' GROUP BY o.order_id, o.customer_id, o.order_date
HAVING order_total > 2500.0 ORDER BY order_total DESC;
\"\"\")"""))

    cells.append(('code', """# Exam Solution 7: Manager Direct Report Count
run_query(\"\"\"
SELECT m.employee_id, m.employee_name, m.department, COUNT(e.employee_id) AS direct_reports
FROM employees m JOIN employees e ON m.employee_id = e.manager_id
WHERE e.salary > 0 GROUP BY m.employee_id, m.employee_name, m.department
ORDER BY direct_reports DESC;
\"\"\")"""))

    cells.append(('code', """# Exam Solution 8: Executive Single-Row KPI Snapshot
run_query(\"\"\"
WITH order_totals AS (
    SELECT o.order_id, o.customer_id, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS rev
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY o.order_id, o.customer_id
)
SELECT 
    ROUND(SUM(rev), 2) AS total_revenue,
    COUNT(order_id) AS total_completed_orders,
    COUNT(DISTINCT customer_id) AS active_customers,
    ROUND(AVG(rev), 2) AS enterprise_aov
FROM order_totals;
\"\"\")"""))

    # Section 59: Self-Assessment
    cells.append(('markdown', """---

## 59. Day 33 Self-Assessment Competency Rubric

Evaluate your mastery against the **22 Senior Competencies**:

```text
[ ]  1. I understand the execution architecture of recursive CTEs.
[ ]  2. I can identify anchor and recursive members in complex queries.
[ ]  3. I can generate arbitrary sequential numbers and calendar dimensions in SQL.
[ ]  4. I can traverse multi-level hierarchies (org charts, product trees).
[ ]  5. I can detect duplicate records based on natural business keys.
[ ]  6. I can identify missing value patterns using conditional aggregation.
[ ]  7. I can write queries detecting orphan records across foreign key relationships.
[ ]  8. I can validate business keys and enforce domain range boundaries.
[ ]  9. I can construct an automated SQL Data Quality Scorecard.
[ ] 10. I understand the statistical principles of SQL anomaly detection.
[ ] 11. I can calculate IQR outlier fences and apply them in SQL queries.
[ ] 12. I can use LAG() to detect temporal velocity shifts and purchase bursts.
[ ] 13. I understand JOIN Explosion and its impact on analytical metrics.
[ ] 14. I can identify query grain and prevent row multiplication.
[ ] 15. I can pre-aggregate child tables before joining to parent tables.
[ ] 16. I understand B-Tree indexes and their performance trade-offs.
[ ] 17. I can read and interpret EXPLAIN QUERY PLAN output.
[ ] 18. I write SARGable filter predicates that leverage index seeks.
[ ] 19. I structure production queries using the layered CTE design pattern.
[ ] 20. I can design end-to-end data marts (Customer 360, Product Intelligence).
[ ] 21. I can validate complex analytical queries against financial ledgers.
[ ] 22. I can explain advanced SQL architecture confidently in senior interviews.
```

### Scoring Rubric:
* **20–22 Competencies (90–100%)**: **Mastery** — You possess the skills of a Senior Data Scientist / Analytics Engineer.
* **17–19 Competencies (80–89%)**: **Strong** — Production-ready; review specific edge cases.
* **15–16 Competencies (70–79%)**: **Good** — Solid foundation; practice query plan interpretation.
* **13–14 Competencies (60–69%)**: **Needs Practice** — Revisit recursive traversal and join explosion.
* **Below 13 Competencies (<60%)**: **Review Day 33** — Rerun the guided labs and debugging exercises."""))

    # Section 60: Week 5 Final Review
    cells.append(('markdown', """---

## 60. Week 5 Final Review: The Complete SQL Mastery Arc

Day 33 concludes **Week 5: Advanced SQL for Data Science & AI**. Let us review the complete progression:

```text
┌─────────┬───────────────────────────────────────────┬────────────────────────────────────────────────────────────┐
│ DAY     │ CURRICULUM FOCUS                          │ KEY SYNTACTIC & ARCHITECTURAL PATTERNS                     │
├─────────┼───────────────────────────────────────────┼────────────────────────────────────────────────────────────┤
│ Day 29  │ SQL Foundations                           │ SELECT, WHERE, ORDER BY, Relational Storage, Data Types    │
│ Day 30  │ Relational JOINs & Conditional Logic      │ INNER/LEFT/CROSS JOIN, GROUP BY, HAVING, CASE WHEN         │
│ Day 31  │ Subqueries, CTEs & Existence Logic        │ Correlated Subqueries, WITH CTEs, EXISTS vs NOT EXISTS     │
│ Day 32  │ Analytical Window Functions               │ OVER(), PARTITION BY, ROW_NUMBER(), DENSE_RANK(), LAG/LEAD │
│ Day 33  │ Recursive CTEs, Data Quality & Tuning     │ WITH RECURSIVE, DQ Scorecards, Anomaly Detection, EXPLAIN  │
└─────────┴───────────────────────────────────────────┴────────────────────────────────────────────────────────────┘
```

### Definitive SQL Capability Comparison Matrix:
```text
┌─────────────────┬───────────────────────────────────────────┬────────────────────────────────────────────────────────┐
│ SKILL           │ PRIMARY ARCHITECTURAL PURPOSE             │ CANONICAL EXAMPLE USE CASE                             │
├─────────────────┼───────────────────────────────────────────┼────────────────────────────────────────────────────────┤
│ JOIN            │ Combine tables horizontally on keys       │ Link customer demographics to order records            │
│ GROUP BY        │ Collapse rows to grouped summary grain    │ Compute total revenue per product category             │
│ Subquery        │ Intermediate query within statement       │ Filter for customers spending above population average │
│ EXISTS          │ Two-valued short-circuit existence check  │ Find customers with at least one completed order       │
│ CTE             │ Modularize complex multi-stage pipelines  │ Break monolithic query into linear, readable steps     │
│ Window Function │ Calculate across sets while keeping grain │ Compute running totals, rankings, moving averages      │
│ Recursive CTE   │ Traverse graphs, trees, and sequences     │ Navigate employee org charts, generate calendar tables │
│ CASE WHEN       │ Conditional branching and categorization  │ Classify customers into VIP, Warm, or Inactive tiers   │
│ LAG / LEAD      │ Access previous/subsequent row values     │ Calculate Month-over-Month velocity and purchase gaps  │
└─────────────────┴───────────────────────────────────────────┴────────────────────────────────────────────────────────┘
```"""))

    # Section 61: Day 34 Preview
    cells.append(('markdown', """---

## 61. Tomorrow's Horizon: Day 34 Preview

### Phase 4 — Data Analysis & Numerical Computing with Python
#### Day 34 — NumPy Fundamentals: The Bedrock of Scientific Computing & AI

Congratulations on completing **Week 5: Advanced SQL**! You now possess world-class skills in relational data modeling, query optimization, and database-layer analytics.

Tomorrow, we cross into **Phase 4: Numerical Computing with Python**:

```text
       SQL (Database Layer)                 NUMPY (In-Memory Numerical Engine)
┌────────────────────────────────┐         ┌────────────────────────────────┐
│ • Relational tables & rows     │         │ • N-dimensional arrays (ndarrays)
│ • Declarative transformations  │  -----> │ • Contiguous C-memory layouts  │
│ • Disk-backed persistent data  │         │ • Vectorized SIMD operations   │
│ • Filtering & pre-aggregation  │         │ • Matrix algebra & broadcasting│
└────────────────────────────────┘         └────────────────────────────────┘
```

### What Awaits You on Day 34:
* **The `ndarray` Architecture**: Strides, dtypes, contiguous memory vs. fragmented Python lists.
* **Vectorized Computation**: Eliminating slow Python `for` loops with compiled C-speed array operations.
* **Broadcasting Rules**: How NumPy performs arithmetic across mismatched array dimensions.
* **Indexing & Slicing**: View semantics vs. copy allocations.
* **Mathematical & Linear Algebra Engines**: Dot products, matrix decompositions, and high-performance aggregations.

*Rest well, celebrate your Week 5 SQL mastery, and prepare for high-performance Python computing on Day 34!*"""))

    return cells
