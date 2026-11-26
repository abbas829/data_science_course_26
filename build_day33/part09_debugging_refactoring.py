"""
part09_debugging_refactoring.py
Sections 46 and 47:
46. Debugging Lab (30 Broken SQL Problems with Complete 6-Step Breakdowns)
47. SQL Refactoring Lab (15 Complex Queries with Before vs After Architectural Transformations)
"""

def get_cells():
    cells = []

    # Section 46: Debugging Lab
    cells.append(('markdown', """---

## 46. The SQL Debugging Lab: 30 Broken Production Queries

Debugging broken, misleading, or crashing queries is an everyday responsibility of senior data practitioners.

Below are **30 real-world broken SQL queries**. For each problem, examine the 6-step root-cause post-mortem:
1. **Broken Query**: The erroneous SQL statement.
2. **Error / Logic Problem**: The exact error message or silent metric corruption.
3. **Why?**: The underlying relational or syntactic failure mechanism.
4. **Correct Query**: The production-grade corrected SQL.
5. **Validation**: Verifying mathematical correctness.
6. **Key Lesson**: The architectural principle to prevent recurrence.

---"""))

    # We will format the 30 debugging problems clearly.
    debug_problems = [
        ("Problem 1: Infinite Recursion Loop",
         "WITH RECURSIVE nums AS (\n    SELECT 1 AS n\n    UNION ALL\n    SELECT n + 1 FROM nums\n)\nSELECT * FROM nums;",
         "Query runs indefinitely until database process times out or crashes memory.",
         "Missing termination clause in the recursive member (`WHERE n < limit`).",
         "WITH RECURSIVE nums AS (\n    SELECT 1 AS n\n    UNION ALL\n    SELECT n + 1 FROM nums WHERE n < 10\n)\nSELECT * FROM nums;",
         "Limits recursion strictly to 10 iterations.",
         "Every recursive CTE must have a terminating predicate that guarantees an empty working set."),

        ("Problem 2: Accidental Cartesian Join Explosion",
         "SELECT c.customer_id, SUM(oi.quantity * oi.unit_price) AS total_spent\nFROM customers c\nJOIN orders o ON c.customer_id = o.customer_id\nJOIN order_items oi ON c.customer_id = oi.order_id\nGROUP BY c.customer_id;",
         "Join condition links customer_id to order_id, multiplying rows accidentally and producing garbage spend totals.",
         "`oi.order_id` was joined to `c.customer_id` instead of `o.order_id`.",
         "SELECT c.customer_id, ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS total_spent\nFROM customers c\nJOIN orders o ON c.customer_id = o.customer_id\nJOIN order_items oi ON o.order_id = oi.order_id\nWHERE o.status = 'Completed'\nGROUP BY c.customer_id;",
         "Validates that order_items join strictly to order header keys.",
         "Carefully audit foreign key column aliases when joining multiple tables in a chain."),

        ("Problem 3: Three-Valued Logic Trap with NOT IN and NULL",
         "SELECT customer_id, customer_name\nFROM customers\nWHERE customer_id NOT IN (SELECT customer_id FROM orders);",
         "Returns zero rows if even a single order has a NULL customer_id.",
         "`NOT IN (..., NULL)` evaluates to `UNKNOWN` for all rows, failing the `WHERE` filter.",
         "SELECT c.customer_id, c.customer_name\nFROM customers c\nWHERE NOT EXISTS (\n    SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id\n);",
         "Returns inactive customers correctly regardless of NULLs in the orders table.",
         "Never use NOT IN against subqueries that could return NULL values; use NOT EXISTS."),

        ("Problem 4: Division by Zero in Percentage Growth",
         "SELECT order_date, revenue, prev_revenue,\n       (revenue - prev_revenue) / prev_revenue AS pct_growth\nFROM monthly_sales;",
         "`ZeroDivisionError` or database crash when `prev_revenue = 0`.",
         "Directly dividing by a denominator that can be zero.",
         "SELECT order_date, revenue, prev_revenue,\n       ROUND(100.0 * (revenue - prev_revenue) / NULLIF(prev_revenue, 0), 2) AS pct_growth\nFROM (SELECT 1000 AS revenue, 0 AS prev_revenue, '2024-01-01' AS order_date);",
         "`NULLIF(prev_revenue, 0)` converts zero to NULL, safely returning NULL instead of crashing.",
         "Wrap all variable denominators with `NULLIF(col, 0)` to guarantee operational division safety."),

        ("Problem 5: Grain Inflation via Multi-Table Aggregation",
         "SELECT c.customer_id, c.income, SUM(oi.quantity) AS total_items\nFROM customers c\nJOIN orders o ON c.customer_id = o.customer_id\nJOIN order_items oi ON o.order_id = oi.order_id\nGROUP BY c.customer_id, c.income;",
         "Summing customer income alongside line items repeats income across every item row.",
         "Joining down to line items multiplies customer records before grouping.",
         "WITH customer_items AS (\n    SELECT o.customer_id, SUM(oi.quantity) AS total_items\n    FROM orders o\n    JOIN order_items oi ON o.order_id = oi.order_id\n    GROUP BY o.customer_id\n)\nSELECT c.customer_id, c.income, COALESCE(ci.total_items, 0) AS total_items\nFROM customers c\nLEFT JOIN customer_items ci ON c.customer_id = ci.customer_id;",
         "Pre-aggregating preserves the 1-row-per-customer grain.",
         "Pre-aggregate granular child tables before joining to parent dimension tables."),

        ("Problem 6: Window Partition Omission in Running Totals",
         "SELECT customer_id, order_date, order_amount,\n       SUM(order_amount) OVER (ORDER BY order_date) AS running_spend\nFROM customer_orders;",
         "Running spend accumulates globally across ALL customers instead of resetting per customer.",
         "Omitted `PARTITION BY customer_id` inside the `OVER()` clause.",
         "SELECT customer_id, order_date, order_id,\n       SUM(order_id) OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS cust_running_total\nFROM orders LIMIT 5;",
         "Running total resets cleanly for each distinct customer.",
         "Always explicitly partition window aggregates unless a global enterprise running total is specifically intended."),

        ("Problem 7: Non-SARGable Function Wrapping on Date Filter",
         "SELECT * FROM orders WHERE STRFTIME('%Y', order_date) = '2024';",
         "Full table scan occurs because wrapping `order_date` in `STRFTIME` prevents index usage.",
         "Function call prevents B-Tree index seek on `order_date`.",
         "SELECT order_id, customer_id, order_date FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01' LIMIT 5;",
         "Optimizer performs an indexed range seek.",
         "Write SARGable range predicates (`col >= start AND col < end`) to utilize indexes."),

        ("Problem 8: Recursive Step Joining Reverse Foreign Keys",
         "WITH RECURSIVE org AS (\n    SELECT employee_id, employee_name, manager_id FROM employees WHERE manager_id IS NULL\n    UNION ALL\n    SELECT e.employee_id, e.employee_name, e.manager_id FROM employees e JOIN org o ON e.employee_id = o.manager_id\n)\nSELECT * FROM org;",
         "Returns zero recursive rows after anchor member.",
         "Joined `e.employee_id = o.manager_id` instead of `e.manager_id = o.employee_id`.",
         "WITH RECURSIVE org AS (\n    SELECT employee_id, employee_name, manager_id FROM employees WHERE manager_id IS NULL\n    UNION ALL\n    SELECT e.employee_id, e.employee_name, e.manager_id FROM employees e JOIN org o ON e.manager_id = o.employee_id WHERE e.salary > 0\n)\nSELECT employee_id, employee_name FROM org LIMIT 5;",
         "Successfully descends the corporate hierarchy from CEO downward.",
         "Top-down hierarchy traversal joins child's foreign key to parent's primary key."),

        ("Problem 9: Misusing UNION Instead of UNION ALL in Recursive CTE",
         "WITH RECURSIVE seq AS (\n    SELECT 1 AS n\n    UNION\n    SELECT n + 1 FROM seq WHERE n < 5\n)\nSELECT * FROM seq;",
         "Syntax error or unexpected engine failure in SQLite recursive definitions.",
         "SQL standard and SQLite require `UNION ALL` for recursive CTEs; `UNION` forces de-duplication at each step.",
         "WITH RECURSIVE seq AS (\n    SELECT 1 AS n\n    UNION ALL\n    SELECT n + 1 FROM seq WHERE n < 5\n)\nSELECT * FROM seq;",
         "Generates sequence 1 to 5 cleanly.",
         "Recursive CTEs require `UNION ALL` to concatenate successive iterative working tables."),

        ("Problem 10: Slapping DISTINCT to Hide Unchecked Cartesian Duplication",
         "SELECT DISTINCT c.customer_id, c.customer_name, o.order_id\nFROM customers c\nJOIN orders o ON c.customer_id = o.customer_id\nJOIN order_items oi ON o.order_id = oi.order_id;",
         "Performance degrades severely due to an expensive post-join sorting step.",
         "`order_items` was joined without needing any line item attributes, multiplying order rows by line counts.",
         "SELECT c.customer_id, c.customer_name, o.order_id\nFROM customers c\nJOIN orders o ON c.customer_id = o.customer_id LIMIT 5;",
         "Eliminates unneeded table join and removes need for DISTINCT.",
         "Never use DISTINCT as a band-aid to mask accidental row multiplication from unnecessary joins."),

        ("Problem 11: LAG Without Explicit ORDER BY",
         "SELECT order_id, customer_id, LAG(order_date) OVER (PARTITION BY customer_id) FROM orders;",
         "Unpredictable results; previous order date reflects physical table page order, not chronological order.",
         "Window navigation functions (`LAG`/`LEAD`) require a deterministic `ORDER BY` clause.",
         "SELECT order_id, customer_id, order_date, LAG(order_date, 1) OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS prev_date FROM orders LIMIT 5;",
         "Guarantees strictly chronological predecessor retrieval.",
         "Always supply an explicit, deterministic `ORDER BY` inside `OVER()` when using LAG or LEAD."),

        ("Problem 12: Rank Ties Skipped Accidentally with RANK instead of DENSE_RANK",
         "SELECT product_id, category, price, RANK() OVER (PARTITION BY category ORDER BY price DESC) AS rnk FROM products;",
         "Ties in product price cause subsequent ranks to skip (e.g. 1, 1, 3).",
         "`RANK()` skips numbers after ties, whereas business requirement called for consecutive ranks.",
         "SELECT product_id, category, price, DENSE_RANK() OVER (PARTITION BY category ORDER BY price DESC) AS rnk FROM products WHERE price > 0 LIMIT 5;",
         "Consecutive rankings assigned without numeric gaps.",
         "Use DENSE_RANK() when business users require contiguous rank numbering without skipped integers."),

        ("Problem 13: WHERE Filtering Window Function Directly",
         "SELECT customer_id, order_id, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS rn FROM orders WHERE rn = 1;",
         "Query error: `no such column: rn` or `misuse of window function`.",
         "SQL logical execution evaluates `WHERE` before window functions (`OVER`).",
         "WITH ranked AS (\n    SELECT customer_id, order_id, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS rn FROM orders\n)\nSELECT customer_id, order_id FROM ranked WHERE rn = 1 LIMIT 5;",
         "CTE materializes window results prior to outer query filtering.",
         "Filter window function results inside an outer query or downstream CTE."),

        ("Problem 14: Confusing COUNT(column) with COUNT(*)",
         "SELECT customer_segment, COUNT(city) AS customer_count FROM customers GROUP BY customer_segment;",
         "Reported customer counts are understated because customers with NULL city are silently ignored.",
         "`COUNT(col)` ignores NULL values, whereas `COUNT(*)` counts total rows.",
         "SELECT customer_segment, COUNT(*) AS total_customers, COUNT(city) AS customers_with_city FROM customers GROUP BY customer_segment;",
         "Distinguishes total row count from non-null attribute count.",
         "Use COUNT(*) to count entities; use COUNT(column) only when explicitly measuring completeness."),

        ("Problem 15: Overwriting Group By Grain with Aggregate Function on Surrogate Key",
         "SELECT order_id, MAX(customer_id), SUM(quantity * unit_price) FROM order_items GROUP BY order_id;",
         "Misleading query structure implies customer_id is aggregated when it is functionally dependent.",
         "Mixing surrogate identifiers in aggregate expressions degrades query readability.",
         "SELECT oi.order_id, o.customer_id, SUM(oi.quantity * oi.unit_price) AS order_total FROM order_items oi JOIN orders o ON oi.order_id = o.order_id GROUP BY oi.order_id, o.customer_id LIMIT 5;",
         "Explicit grouping at true multi-table grain.",
         "Include functionally dependent business keys directly in GROUP BY."),

        ("Problem 16: Bad Date Comparison Using String Equality",
         "SELECT * FROM orders WHERE order_date = '2024-1-5';",
         "Zero records returned even though orders occurred on January 5, 2024.",
         "ISO 8601 requires two-digit padding (`'2024-01-05'`).",
         "SELECT order_id, order_date FROM orders WHERE order_date = '2024-01-05' LIMIT 5;",
         "Properly formatted ISO date returns exact matching records.",
         "Always format dates with zero-padded months and days (`YYYY-MM-DD`)."),

        ("Problem 17: Case Statement Missing ELSE Leading to Unintended NULLs",
         "SELECT product_id, CASE WHEN price > 500 THEN 'High' WHEN price > 100 THEN 'Medium' END AS price_tier FROM products;",
         "Products under $100 receive NULL instead of 'Budget' or 'Low'.",
         "Omitting `ELSE` in `CASE WHEN` causes unmatched rows to default to NULL.",
         "SELECT product_id, CASE WHEN price > 500 THEN 'High' WHEN price > 100 THEN 'Medium' ELSE 'Budget' END AS price_tier FROM products WHERE price > 0 LIMIT 5;",
         "Guarantees all products receive an explicit price tier.",
         "Always provide an explicit ELSE clause in CASE statements to handle edge cases."),

        ("Problem 18: Self-Referencing CTE Without RECURSIVE Keyword",
         "WITH countdown AS (SELECT 10 AS n UNION ALL SELECT n - 1 FROM countdown WHERE n > 1) SELECT * FROM countdown;",
         "Syntax error: `no such table: countdown`.",
         "The database engine does not allow self-reference without `WITH RECURSIVE`.",
         "WITH RECURSIVE countdown AS (SELECT 10 AS n UNION ALL SELECT n - 1 FROM countdown WHERE n > 1) SELECT * FROM countdown LIMIT 5;",
         "Enables iterative self-referencing query evaluation.",
         "Always use WITH RECURSIVE when defining Common Table Expressions that reference themselves."),

        ("Problem 19: Comparing NULL with Equality Operator",
         "SELECT * FROM customers WHERE city = NULL;",
         "Always returns 0 rows, even if hundreds of NULL cities exist.",
         "In ANSI SQL, `NULL = NULL` evaluates to `UNKNOWN`, which evaluates to false in `WHERE` predicates.",
         "SELECT customer_id, customer_name FROM customers WHERE city IS NULL LIMIT 5;",
         "Correctly isolates records with missing attributes.",
         "Always use IS NULL or IS NOT NULL to evaluate missingness."),

        ("Problem 20: Aggregating String Concatenation Without Separator",
         "SELECT department, GROUP_CONCAT(employee_name) FROM employees GROUP BY department;",
         "In some SQL dialects, default separator is empty or undefined, creating unreadable text blobs.",
         "Omitting explicit delimiter string.",
         "SELECT department, GROUP_CONCAT(employee_name, ', ') AS staff_list FROM employees WHERE salary > 0 GROUP BY department LIMIT 3;",
         "Clean comma-delimited output for human inspection.",
         "Explicitly specify the delimiter in GROUP_CONCAT(col, ', ')."),

        ("Problem 21: Wrong Aggregate in HAVING Clause",
         "SELECT customer_id, SUM(order_id) FROM orders GROUP BY customer_id HAVING COUNT(order_id) > 5;",
         "Syntactically executes, but summing surrogate order_id numbers is mathematically meaningless.",
         "Accidental aggregation of surrogate primary keys.",
         "SELECT customer_id, COUNT(order_id) AS total_orders FROM orders GROUP BY customer_id HAVING COUNT(order_id) > 5 LIMIT 5;",
         "Meaningful count metric of customer order frequency.",
         "Never perform arithmetic sums on surrogate keys or foreign identifiers."),

        ("Problem 22: Accidental Full Outer Join via Careless Left Join Filter",
         "SELECT c.customer_id, o.order_id FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'Completed';",
         "Converts the LEFT JOIN into an INNER JOIN, discarding non-purchasing customers.",
         "Filtering the right table's attribute in the `WHERE` clause eliminates rows where the right table is NULL.",
         "SELECT c.customer_id, o.order_id FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id AND o.status = 'Completed' LIMIT 5;",
         "Preserves all customers while filtering orders on the join condition.",
         "To preserve LEFT JOIN semantics, filter right-table attributes in the ON clause, not the WHERE clause."),

        ("Problem 23: Window Range Unbounded Preceding Without Ordering",
         "SELECT order_id, SUM(order_id) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM orders;",
         "Non-deterministic accumulation order depending on engine storage page traversal.",
         "Window framing requires `ORDER BY` to define what 'preceding' means.",
         "SELECT order_id, order_date, COUNT(*) OVER (ORDER BY order_date, order_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_cnt FROM orders LIMIT 5;",
         "Deterministic chronological running counter.",
         "Window physical frame clauses (`ROWS BETWEEN ...`) require an ORDER BY clause."),

        ("Problem 24: Unhandled Negative Values in Logarithmic / Sqrt Calculations",
         "SELECT employee_id, SQRT(salary) FROM employees;",
         "Query error or NaN when evaluating the intentional negative salary defect (`-$45,000`).",
         "Mathematical domain error when applying square root to negative numbers.",
         "SELECT employee_id, salary, SQRT(MAX(0, salary)) AS sqrt_salary FROM employees LIMIT 5;",
         "Safeguards against negative domain errors.",
         "Wrap inputs to SQRT, LOG, or POWER with sanity bounds or validation filters."),

        ("Problem 25: Sorting Text-Formatted Numbers Lexicographically",
         "SELECT * FROM products ORDER BY CAST(product_id AS TEXT);",
         "Ranks as 1, 10, 100, 2, 20, 3 instead of natural numeric sequence.",
         "Text columns sort character by character (lexicographically).",
         "SELECT product_id, product_name FROM products ORDER BY product_id ASC LIMIT 5;",
         "Sorts numerically in ascending order.",
         "Ensure numeric identifiers are cast to INTEGER or REAL before sorting."),

        ("Problem 26: Forgetting to Cast Floats in Integer Division",
         "SELECT 10 / 4 AS result;",
         "Returns integer `2` instead of `2.5` in engines performing integer division.",
         "Both operands are integers, forcing truncated integer arithmetic.",
         "SELECT 10.0 / 4.0 AS result;",
         "Returns exact floating-point decimal `2.5`.",
         "Ensure at least one operand is a float (e.g. 100.0 * x / y) to prevent truncated division."),

        ("Problem 27: Applying Rounding Before Final Summation",
         "SELECT SUM(ROUND(quantity * unit_price * 0.12345, 2)) FROM order_items;",
         "Cumulative rounding bias causes discrepancy against general ledger totals.",
         "Premature rounding introduces accumulated floating-point rounding errors.",
         "SELECT ROUND(SUM(quantity * unit_price * 0.12345), 2) AS exact_ledger_total FROM order_items;",
         "Preserves full precision throughout aggregation, rounding once at presentation.",
         "Aggregate at full precision and apply ROUND() only to the final outer result."),

        ("Problem 28: Subquery in FROM Without Mandatory Alias",
         "SELECT * FROM (SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id);",
         "Syntax error in standard SQL: `subquery in FROM must have an alias`.",
         "Derived tables require an explicit table alias identifier in standard SQL.",
         "SELECT dt.customer_id, dt.cnt FROM (SELECT customer_id, COUNT(*) AS cnt FROM orders GROUP BY customer_id) dt LIMIT 5;",
         "Cleanly aliased derived table.",
         "Always alias derived subqueries in FROM and JOIN clauses."),

        ("Problem 29: Inverted Date Subtraction Yielding Negative Elapsed Days",
         "SELECT JULIANDAY(first_order) - JULIANDAY(second_order) FROM cohort;",
         "Returns negative days elapsed between historical milestones.",
         "Subtracted newer date from older date instead of older from newer.",
         "SELECT CAST(ROUND(JULIANDAY('2024-06-01') - JULIANDAY('2024-01-01')) AS INT) AS elapsed_days;",
         "Returns positive interval (152 days).",
         "Always subtract earlier timestamp from later timestamp (`JULIANDAY(latest) - JULIANDAY(earliest)`)."),

        ("Problem 30: Unindexed Full Table Scan Inside Tight Loop CTE",
         "WITH RECURSIVE search_tree AS (\n    SELECT customer_id FROM customers WHERE customer_id = 1\n    UNION ALL\n    SELECT c.customer_id FROM customers c JOIN search_tree st ON c.customer_id = st.customer_id + 1\n    WHERE c.customer_id < 1000\n)\nSELECT * FROM search_tree;",
         "Slow execution if joined column is unindexed or scans full table each step.",
         "Recursive member scans table iteratively without primary key index seek.",
         "WITH RECURSIVE search_tree AS (\n    SELECT customer_id FROM customers WHERE customer_id = 1\n    UNION ALL\n    SELECT c.customer_id FROM customers c JOIN search_tree st ON c.customer_id = st.customer_id + 1\n    WHERE st.customer_id < 10\n)\nSELECT * FROM search_tree;",
         "Indexed seek on primary key ensures rapid single-row lookup per iteration.",
         "Ensure join keys in recursive queries utilize indexes to prevent compounding table scan penalties.")
    ]

    for title, broken, err, why, correct, val, lesson in debug_problems:
        cells.append(('markdown', f"""### {title}
* **Broken Query**:
```sql
{broken}
```
* **Error / Logic Problem**: {err}
* **Why?**: {why}
* **Key Lesson**: {lesson}"""))
        cells.append(('code', f"""# Executed Correct Query for: {title}
run_query(\"\"\"
{correct}
\"\"\")"""))

    # Section 47: Refactoring Lab
    cells.append(('markdown', """---

## 47. SQL Refactoring Lab: 15 Architecture Upgrades

Refactoring transforms messy, unmaintainable SQL queries into clean, modular, and optimized CTE architectures.

Study the 15 enterprise query refactorings below:

---

### Refactoring 1: Unraveling Deeply Nested Subqueries into Modular CTEs
* **Legacy Query**: 4 nested levels of subqueries inside `WHERE` and `FROM`.
* **Refactored Architecture**: Linear, top-to-bottom CTE flow (`base_orders` $\\rightarrow$ `customer_spend` $\\rightarrow$ `top_tier`)."""))

    cells.append(('code', """# Refactoring 1: Clean CTE Architecture
run_query(\"\"\"
WITH base_orders AS (
    SELECT order_id, customer_id, order_date
    FROM orders
    WHERE status = 'Completed'
),
customer_spend AS (
    SELECT 
        bo.customer_id,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS total_spend
    FROM base_orders bo
    JOIN order_items oi ON bo.order_id = oi.order_id
    GROUP BY bo.customer_id
),
top_tier AS (
    SELECT customer_id, total_spend
    FROM customer_spend
    WHERE total_spend > 2000.0
)
SELECT c.customer_id, c.customer_name, tt.total_spend
FROM top_tier tt
JOIN customers c ON tt.customer_id = c.customer_id
ORDER BY tt.total_spend DESC
LIMIT 10;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 2: Replacing Redundant Multiple Table Passes with Conditional Aggregation
* **Legacy Query**: 3 separate queries combined with `UNION` to count order statuses.
* **Refactored Architecture**: Single-pass `COUNT(CASE WHEN ...)` reducing table scans from 3 to 1."""))

    cells.append(('code', """# Refactoring 2: Single-Pass Aggregation
run_query(\"\"\"
SELECT 
    COUNT(CASE WHEN status = 'Completed' THEN 1 END) AS completed_count,
    COUNT(CASE WHEN status = 'Pending' THEN 1 END) AS pending_count,
    COUNT(CASE WHEN status = 'Cancelled' THEN 1 END) AS cancelled_count,
    COUNT(*) AS total_orders
FROM orders;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 3: Eliminating Correlated Subqueries via Window Functions
* **Legacy Query**: Self-referencing correlated subquery evaluating latest order date per row.
* **Refactored Architecture**: `ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC)` executed in one pass."""))

    cells.append(('code', """# Refactoring 3: Window Ranking
run_query(\"\"\"
WITH sequenced_orders AS (
    SELECT 
        order_id,
        customer_id,
        order_date,
        ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC, order_id DESC) AS rn
    FROM orders
    WHERE status = 'Completed'
)
SELECT customer_id, order_id, order_date
FROM sequenced_orders
WHERE rn = 1
LIMIT 10;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 4: Pre-Aggregating Order Line Items to Protect Customer Grain
* **Legacy Query**: Direct join between customers, orders, and order_items multiplying customer records.
* **Refactored Architecture**: Pre-aggregate order items first, keeping joins 1:1 at parent grain."""))

    cells.append(('code', """# Refactoring 4: Pre-Aggregated Join
run_query(\"\"\"
WITH order_totals AS (
    SELECT order_id, SUM(quantity * unit_price * (1 - discount)) AS order_rev
    FROM order_items
    GROUP BY order_id
),
customer_summary AS (
    SELECT o.customer_id, SUM(ot.order_rev) AS customer_total
    FROM orders o
    JOIN order_totals ot ON o.order_id = ot.order_id
    WHERE o.status = 'Completed'
    GROUP BY o.customer_id
)
SELECT c.customer_id, c.customer_name, COALESCE(cs.customer_total, 0.0) AS total_spend
FROM customers c
LEFT JOIN customer_summary cs ON c.customer_id = cs.customer_id
LIMIT 10;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 5: Replacing Non-SARGable Wildcards with Exact Match CTEs
* **Legacy Query**: `WHERE LOWER(city) = 'new york'` forcing full table scans on text columns.
* **Refactored Architecture**: Clean casing at ingestion or indexed search."""))

    cells.append(('code', """# Refactoring 5: SARGable Search
run_query(\"\"\"
SELECT customer_id, customer_name, city
FROM customers
WHERE city IN ('New York', 'NEW YORK', 'new york')
LIMIT 5;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 6: Eliminating Magic Numbers with Self-Documenting Threshold CTEs
* **Legacy Query**: Hardcoding `WHERE spend > 3421.50` without explanation.
* **Refactored Architecture**: Calculate statistical threshold dynamically in a CTE."""))

    cells.append(('code', """# Refactoring 6: Dynamic Threshold CTE
run_query(\"\"\"
WITH customer_spends AS (
    SELECT o.customer_id, SUM(oi.quantity * oi.unit_price) AS spend
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' GROUP BY o.customer_id
),
threshold AS (
    SELECT AVG(spend) + 2 * (AVG(spend*spend) - AVG(spend)*AVG(spend)) AS upper_limit
    FROM customer_spends
)
SELECT cs.customer_id, cs.spend, t.upper_limit
FROM customer_spends cs
CROSS JOIN threshold t
WHERE cs.spend > t.upper_limit
LIMIT 5;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 7: Converting Procedural Hierarchy Loops to Recursive CTE
* **Legacy Query**: Multiple self-joins limiting employee hierarchy to arbitrary 3 levels.
* **Refactored Architecture**: Dynamic recursive CTE handling arbitrary organizational depth."""))

    cells.append(('code', """# Refactoring 7: Dynamic Hierarchy
run_query(\"\"\"
WITH RECURSIVE dynamic_org AS (
    SELECT employee_id, employee_name, manager_id, 0 AS depth
    FROM employees WHERE manager_id IS NULL
    UNION ALL
    SELECT e.employee_id, e.employee_name, e.manager_id, d.depth + 1
    FROM employees e JOIN dynamic_org d ON e.manager_id = d.employee_id
    WHERE e.salary > 0
)
SELECT * FROM dynamic_org LIMIT 10;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 8: Consolidating Repeated Window Calculations
* **Legacy Query**: Writing `AVG(price) OVER (PARTITION BY category)` in 4 different `SELECT` columns.
* **Refactored Architecture**: Compute the window metric once in a windowed CTE, then derive columns."""))

    cells.append(('code', """# Refactoring 8: Consolidated Window
run_query(\"\"\"
WITH windowed_products AS (
    SELECT 
        product_id, product_name, category, price,
        AVG(price) OVER (PARTITION BY category) AS cat_avg_price
    FROM products WHERE price > 0 AND category IS NOT NULL
)
SELECT 
    product_id, product_name, category, price,
    ROUND(cat_avg_price, 2) AS cat_avg_price,
    ROUND(price - cat_avg_price, 2) AS delta_from_avg,
    ROUND(price / cat_avg_price, 2) AS ratio_to_avg
FROM windowed_products
LIMIT 10;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 9: Replacing Procedural Missing Date Loops with Calendar Scaffold
* **Legacy Query**: Client-side Python loop filling missing dates in daily sales reports.
* **Refactored Architecture**: Database-layer recursive calendar CTE with `LEFT JOIN` to transactional activity."""))

    cells.append(('code', """# Refactoring 9: Calendar Scaffold
run_query(\"\"\"
WITH RECURSIVE cal AS (
    SELECT DATE('2024-01-01') AS dt
    UNION ALL
    SELECT DATE(dt, '+1 day') FROM cal WHERE dt < DATE('2024-01-10')
),
daily_orders AS (
    SELECT order_date, COUNT(*) AS ord_count FROM orders WHERE status = 'Completed' GROUP BY order_date
)
SELECT cal.dt, COALESCE(do.ord_count, 0) AS completed_orders
FROM cal
LEFT JOIN daily_orders do ON cal.dt = do.order_date;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 10: Pruning Wide Tables from Aggregate Joins
* **Legacy Query**: Joining full `products`, `customers`, and `orders` tables when only `category` and revenue are needed.
* **Refactored Architecture**: Join only `order_items` and `products`."""))

    cells.append(('code', """# Refactoring 10: Pruned Join Graph
run_query(\"\"\"
SELECT 
    p.category,
    ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS category_revenue
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
WHERE p.price > 0 AND oi.quantity > 0
GROUP BY p.category;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 11: Replacing Subquery Anti-Joins with NOT EXISTS
* **Legacy Query**: `WHERE id NOT IN (SELECT id FROM ...)` vulnerable to NULL values.
* **Refactored Architecture**: Two-valued Boolean `NOT EXISTS`."""))

    cells.append(('code', """# Refactoring 11: NOT EXISTS Anti-Join
run_query(\"\"\"
SELECT p.product_id, p.product_name
FROM products p
WHERE NOT EXISTS (
    SELECT 1 FROM order_items oi WHERE oi.product_id = p.product_id
)
LIMIT 5;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 12: Safe String Cleansing Pipeline
* **Legacy Query**: Mixing un-cleansed city names with dirty casing and trailing spaces.
* **Refactored Architecture**: Dedicated `clean_data` CTE applying `TRIM()` and title-casing."""))

    cells.append(('code', """# Refactoring 12: Clean Data Layer
run_query(\"\"\"
WITH clean_customers AS (
    SELECT 
        customer_id,
        customer_name,
        COALESCE(UPPER(SUBSTR(TRIM(city), 1, 1)) || LOWER(SUBSTR(TRIM(city), 2)), 'Unknown') AS clean_city
    FROM customers
)
SELECT clean_city, COUNT(*) AS total_residents
FROM clean_customers
GROUP BY clean_city
ORDER BY total_residents DESC
LIMIT 5;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 13: Enforcing Division by Zero Safety via NULLIF
* **Legacy Query**: Direct division in discount margin checks crashing when price equals zero.
* **Refactored Architecture**: `NULLIF(col, 0)` applied to all denominators."""))

    cells.append(('code', """# Refactoring 13: Division Safety
run_query(\"\"\"
SELECT 
    order_item_id,
    unit_price,
    discount,
    ROUND(100.0 * (unit_price * discount) / NULLIF(unit_price, 0), 2) AS effective_disc_pct
FROM order_items
LIMIT 5;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 14: Moving Business Logic from Application Code into Declarative SQL
* **Legacy Query**: Fetching thousands of raw rows into Python to calculate customer status tiers.
* **Refactored Architecture**: In-engine declarative `CASE WHEN` evaluation."""))

    cells.append(('code', """# Refactoring 14: In-Engine Classification
run_query(\"\"\"
SELECT 
    customer_id,
    customer_segment,
    income,
    CASE 
        WHEN customer_segment = 'VIP' AND income > 100000 THEN 'Affluent Tier 1'
        WHEN customer_segment = 'VIP' THEN 'Tier 1 Standard'
        WHEN income > 75000 THEN 'Affluent Tier 2'
        ELSE 'Core Customer'
    END AS marketing_composite_tier
FROM customers
WHERE income IS NOT NULL
LIMIT 10;
\"\"\")"""))

    cells.append(('markdown', """---

### Refactoring 15: Converting Monolithic Analytical Query into a Multi-Stage Data Mart
* **Legacy Query**: 150-line single SELECT statement combining filters, joins, groupings, and window functions.
* **Refactored Architecture**: 5 distinct CTE stages following the standard enterprise pattern:
  `base_items` $\\rightarrow$ `clean_orders` $\\rightarrow$ `product_aggregates` $\\rightarrow$ `window_ranks` $\\rightarrow$ `executive_mart`."""))

    cells.append(('code', """# Refactoring 15: Full Multi-Stage Data Mart Pattern
run_query(\"\"\"
WITH base_items AS (
    -- Stage 1: Prune and join items to products
    SELECT 
        oi.order_id,
        oi.product_id,
        p.category,
        oi.quantity * oi.unit_price * (1 - oi.discount) AS net_revenue
    FROM order_items oi
    JOIN products p ON oi.product_id = p.product_id
    WHERE oi.quantity > 0 AND p.price > 0
),
clean_orders AS (
    -- Stage 2: Filter for completed orders
    SELECT 
        bi.*,
        o.order_date
    FROM base_items bi
    JOIN orders o ON bi.order_id = o.order_id
    WHERE o.status = 'Completed'
),
product_aggregates AS (
    -- Stage 3: Aggregate to product level
    SELECT 
        product_id,
        category,
        COUNT(DISTINCT order_id) AS order_frequency,
        ROUND(SUM(net_revenue), 2) AS total_revenue
    FROM clean_orders
    GROUP BY product_id, category
),
window_ranks AS (
    -- Stage 4: Window ranking within category
    SELECT 
        pa.*,
        DENSE_RANK() OVER (PARTITION BY category ORDER BY total_revenue DESC) AS cat_revenue_rank
    FROM product_aggregates pa
)
-- Stage 5: Final output presentation
SELECT *
FROM window_ranks
WHERE cat_revenue_rank <= 3
ORDER BY category, cat_revenue_rank
LIMIT 12;
\"\"\")"""))

    return cells
