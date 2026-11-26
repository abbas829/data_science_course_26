"""
part05_optimization.py
Sections 29 to 34:
29. Query Optimization Fundamentals
30. The SELECT * Anti-Pattern
31. Filtering Early & Predicate Pushdown
32. Index Fundamentals (B-Trees, Trade-offs, Index Creation)
33. Reading EXPLAIN QUERY PLAN
34. Optimization Lab (10 Query Pairs with Analysis & Plans)
"""

def get_cells():
    cells = []

    # Section 29: Optimization Fundamentals
    cells.append(('markdown', """---

## 29. Query Optimization Fundamentals

> *"Query optimization is about reducing unnecessary computational and I/O work while strictly preserving mathematical correctness."*

Before modifying a query for speed, internalize the **Senior Optimization Principles**:

```text
┌─────────────────────────┬────────────────────────────────────────────────────────────────────────┐
│ PRINCIPLE               │ OPERATIONAL IMPLICATION                                                │
├─────────────────────────┼────────────────────────────────────────────────────────────────────────┤
│ 1. Correctness First    │ An incorrect result delivered in 2 milliseconds is completely useless. │
│ 2. Column Pruning       │ Never query columns you do not display, filter, or group by.           │
│ 3. Row Filtering Early  │ Push WHERE predicates as close to physical storage scans as possible.  │
│ 4. Grain Preservation   │ Pre-aggregate before joining 1-to-many tables to prevent row bloat.   │
│ 5. Covering Indexes     │ Allow the engine to satisfy queries directly from the index tree.      │
│ 6. Measure, Don't Guess │ Always inspect the execution plan (EXPLAIN QUERY PLAN) before claiming.│
└─────────────────────────┴────────────────────────────────────────────────────────────────────────┘
```"""))

    # Section 30: SELECT * Problem
    cells.append(('markdown', """---

## 30. The `SELECT *` Anti-Pattern

In ad-hoc exploration, `SELECT *` is convenient. In production analytics, it is a severe anti-pattern:
1. **Unnecessary I/O Bandwidth**: Forces the database storage engine to fetch wide text or JSON blobs from disk into RAM.
2. **Breaks Covering Indexes**: If an index contains `(customer_id, order_date)`, a query selecting only those two columns never touches the physical table heap. Adding `SELECT *` forces expensive random row lookups.
3. **Pipeline Fragility**: If an upstream engineer alters or drops an unneeded column, downstream queries fail.
4. **Network Saturation**: Transmits millions of unneeded bytes across database connectors to pandas or BI dashboards.

### Demonstration:
Compare the column projection footprint:"""))

    cells.append(('code', """# ANTI-PATTERN: SELECT * retrieves all columns across joined tables
run_query(\"\"\"
-- Query A: Unbounded Projection
SELECT *
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
WHERE o.status = 'Completed'
LIMIT 5;
\"\"\")"""))

    cells.append(('code', """# PROFESSIONAL: Explicit Projection containing only required analytical attributes
run_query(\"\"\"
-- Query B: Pruned Column Projection
SELECT 
    c.customer_id,
    c.customer_name,
    c.city,
    o.order_id,
    o.order_date
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
WHERE o.status = 'Completed'
LIMIT 5;
\"\"\")"""))

    # Section 31: Filtering Early
    cells.append(('markdown', """---

## 31. Filtering Early & Predicate Pushdown

When writing multi-stage queries or CTEs, filtering records *before* expensive relational `JOIN` operations reduces the working dataset size:

* **Query A (Filter Late)**: Joins all 2,000 orders to order_items, aggregates all items, and filters for `'VIP'` customers at the very end.
* **Query B (Filter Early)**: Prunes customers to only `'VIP'` in a preliminary CTE, and restricts the subsequent join to only that filtered subset.

> **Optimization Reality Check**: Modern query optimizers often perform **Predicate Pushdown** automatically. However, in complex multi-CTE or windowed queries, explicit early pruning ensures the planner does not materialize intermediate full-table snapshots."""))

    cells.append(('code', """# Query A: Filter Late (Join everything, then filter in outer query)
run_query(\"\"\"
WITH all_customer_orders AS (
    SELECT 
        c.customer_id,
        c.customer_segment,
        o.order_id,
        oi.quantity * oi.unit_price * (1 - oi.discount) AS line_revenue
    FROM customers c
    JOIN orders o ON c.customer_id = o.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
)
SELECT 
    customer_id,
    customer_segment,
    ROUND(SUM(line_revenue), 2) AS total_spend
FROM all_customer_orders
WHERE customer_segment = 'VIP' -- Late Filter
GROUP BY customer_id, customer_segment
LIMIT 10;
\"\"\")"""))

    cells.append(('code', """# Query B: Filter Early (Filter customer cohort in base CTE before joining)
run_query(\"\"\"
WITH vip_customers AS (
    SELECT customer_id, customer_segment
    FROM customers
    WHERE customer_segment = 'VIP' -- Early Filter
),
vip_orders AS (
    SELECT 
        vc.customer_id,
        vc.customer_segment,
        o.order_id
    FROM vip_customers vc
    JOIN orders o ON vc.customer_id = o.customer_id
    WHERE o.status = 'Completed'
),
vip_spend AS (
    SELECT 
        vo.customer_id,
        vo.customer_segment,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS total_spend
    FROM vip_orders vo
    JOIN order_items oi ON vo.order_id = oi.order_id
    GROUP BY vo.customer_id, vo.customer_segment
)
SELECT *
FROM vip_spend
ORDER BY total_spend DESC
LIMIT 10;
\"\"\")"""))

    # Section 32: Indexes
    cells.append(('markdown', """---

## 32. Index Fundamentals & B-Tree Architecture

An **Index** is an auxiliary on-disk data structure (most commonly a balanced B-Tree) that maintains a sorted pointer list back to physical table rows:

```text
Without Index (Full Table Scan):
  Target customer_id = 42
  Database reads Row 1, Row 2, Row 3 ... Row 2,000 [O(N) Complexity]

With B-Tree Index on (customer_id):
  Target customer_id = 42
  Database traverses root -> branch -> leaf in 3 I/O operations [O(log N) Complexity]
```

### The Trade-Offs of Indexing:
* **Read Acceleration**: Fast lookups for equality (`WHERE col = 10`), ranges (`WHERE date BETWEEN ...`), and sorting (`ORDER BY`).
* **Write Penalty**: Every `INSERT`, `UPDATE`, and `DELETE` must re-balance the B-Tree and write to index pages.
* **Storage Footprint**: High index counts consume significant RAM cache and disk space.

Let us construct indexes on our in-memory SQLite tables to optimize analytical queries:"""))

    cells.append(('code', """cursor.executescript(\"\"\"
-- 1. Index on Foreign Keys to speed up relational joins
CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_order_items_order_id ON order_items(order_id);
CREATE INDEX IF NOT EXISTS idx_order_items_product_id ON order_items(product_id);

-- 2. Composite Index for filtered order searches
CREATE INDEX IF NOT EXISTS idx_orders_status_date ON orders(status, order_date);

-- 3. Composite Index on Employees hierarchy
CREATE INDEX IF NOT EXISTS idx_employees_manager ON employees(manager_id);
\"\"\")
print("Analytical indexes created successfully.")
"""))

    # Section 33: EXPLAIN QUERY PLAN
    cells.append(('markdown', """---

## 33. Demystifying `EXPLAIN QUERY PLAN`

`EXPLAIN QUERY PLAN` reveals the exact strategy the database optimizer selects to execute your query.

### Key Terminology in Query Plans:
* **`SCAN TABLE tablename`**: A full table scan. The engine reads every single page of the table from start to finish. (Acceptable for tiny reference tables, disastrous for 100M-row tables).
* **`SEARCH TABLE tablename USING INDEX indexname`**: An efficient B-Tree lookup. The engine jumps directly to target keys.
* **`USE TEMP B-TREE FOR GROUP BY / ORDER BY`**: The database allocates temporary in-memory or disk storage to sort rows because no pre-sorted index existed.

Let us inspect the execution plan of an unindexed vs. indexed lookup:"""))

    cells.append(('code', """# Query Plan 1: Searching orders using our new index on customer_id
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT order_id, order_date, status
FROM orders
WHERE customer_id = 42;
\"\"\")"""))

    cells.append(('code', """# Query Plan 2: Searching order_items using index on order_id
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT oi.order_item_id, oi.unit_price, oi.quantity
FROM order_items oi
WHERE oi.order_id = 500;
\"\"\")"""))

    # Section 34: Optimization Lab
    cells.append(('markdown', """---

## 34. Query Optimization Lab: 10 Architectural Patterns

Master query optimization by comparing 10 real-world pairs of queries. Each pair contrasts an inefficient implementation (**Query A**) with its professional alternative (**Query B**), explaining the underlying execution mechanics.

---

### Pair 1: Pre-Aggregation vs. JOIN Explosion
* **Query A**: Joins orders to order items first, then aggregates. Multiplies row volume before computing order sums.
* **Query B**: Pre-aggregates order items into a single row per order, then joins.
* **Why Preferable**: Dramatically reduces rows processed during subsequent joins and eliminates grain corruption risks."""))

    cells.append(('code', """# Pair 1 - Query A (Explosion Risk)
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT c.customer_name, SUM(oi.quantity * oi.unit_price) AS total_spend
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
JOIN order_items oi ON o.order_id = oi.order_id
GROUP BY c.customer_name;
\"\"\")"""))

    cells.append(('code', """# Pair 1 - Query B (Pre-Aggregated)
run_query(\"\"\"
EXPLAIN QUERY PLAN
WITH order_totals AS (
    SELECT order_id, SUM(quantity * unit_price) AS order_rev
    FROM order_items
    GROUP BY order_id
)
SELECT c.customer_name, SUM(ot.order_rev) AS total_spend
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
JOIN order_totals ot ON o.order_id = ot.order_id
GROUP BY c.customer_name;
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 2: `EXISTS` vs. `IN` with Potential NULLs
* **Query A**: `customer_id IN (SELECT customer_id FROM orders)`
* **Query B**: `WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)`
* **Why Preferable**: `EXISTS` short-circuits on the first match, avoiding full subquery list materialization and immune to three-valued NULL logic trap."""))

    cells.append(('code', """# Pair 2 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT customer_id, customer_name
FROM customers
WHERE customer_id IN (SELECT customer_id FROM orders WHERE status = 'Completed');
\"\"\")"""))

    cells.append(('code', """# Pair 2 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT c.customer_id, c.customer_name
FROM customers c
WHERE EXISTS (
    SELECT 1 FROM orders o 
    WHERE o.customer_id = c.customer_id AND o.status = 'Completed'
);
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 3: Window Ranking vs. Self-Join for Top-1 Record per Group
* **Query A**: Correlated subquery or self-join `WHERE order_date = (SELECT MAX(order_date)...)`
* **Query B**: `ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1`
* **Why Preferable**: Window ranking scans the table once in sorted order, avoiding $O(N^2)$ correlated subquery re-evaluations."""))

    cells.append(('code', """# Pair 3 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT o1.customer_id, o1.order_id, o1.order_date
FROM orders o1
WHERE o1.order_date = (
    SELECT MAX(o2.order_date)
    FROM orders o2
    WHERE o2.customer_id = o1.customer_id
);
\"\"\")"""))

    cells.append(('code', """# Pair 3 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
WITH ranked_orders AS (
    SELECT 
        customer_id, order_id, order_date,
        ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS rn
    FROM orders
)
SELECT customer_id, order_id, order_date
FROM ranked_orders
WHERE rn = 1;
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 4: Conditional Aggregation vs. Multiple Filtered UNIONs
* **Query A**: Running 4 separate queries with different `WHERE status = ...` and combining with `UNION ALL`.
* **Query B**: Single table pass using `SUM(CASE WHEN status = ...)`
* **Why Preferable**: Evaluates metrics across all categories in 1 table scan rather than 4 separate scans."""))

    cells.append(('code', """# Pair 4 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT 'Completed' AS stat, COUNT(*) FROM orders WHERE status = 'Completed'
UNION ALL
SELECT 'Pending' AS stat, COUNT(*) FROM orders WHERE status = 'Pending'
UNION ALL
SELECT 'Cancelled' AS stat, COUNT(*) FROM orders WHERE status = 'Cancelled';
\"\"\")"""))

    cells.append(('code', """# Pair 4 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT 
    COUNT(CASE WHEN status = 'Completed' THEN 1 END) AS completed_cnt,
    COUNT(CASE WHEN status = 'Pending' THEN 1 END) AS pending_cnt,
    COUNT(CASE WHEN status = 'Cancelled' THEN 1 END) AS cancelled_cnt
FROM orders;
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 5: SARGable Date Filtering vs. Function-Wrapped Column
* **Query A**: `WHERE STRFTIME('%Y', order_date) = '2024'` (Non-SARGable: function wrapping prevents index usage)
* **Query B**: `WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01'` (SARGable: allows direct B-Tree range scan)
* **Why Preferable**: SARGable expressions allow the engine to perform an index seek instead of evaluating `STRFTIME` on every row."""))

    cells.append(('code', """# Pair 5 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT order_id, order_date, status
FROM orders
WHERE STRFTIME('%Y', order_date) = '2024';
\"\"\")"""))

    cells.append(('code', """# Pair 5 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT order_id, order_date, status
FROM orders
WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01';
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 6: DISTINCT vs. GROUP BY for Aggregation Cleanliness
* **Query A**: Joining tables carelessly, getting duplicates, and slapping `DISTINCT` on the final output.
* **Query B**: Addressing the root cause by joining on unique keys or pre-aggregating.
* **Why Preferable**: `DISTINCT` triggers an expensive post-sort operation to de-duplicate rows that should never have duplicated in the first place."""))

    cells.append(('code', """# Pair 6 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT DISTINCT c.customer_id, c.customer_name
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id;
\"\"\")"""))

    cells.append(('code', """# Pair 6 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT c.customer_id, c.customer_name
FROM customers c
WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id);
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 7: Reusable CTE vs. Duplicated Monolithic Subquery
* **Query A**: Copy-pasting the exact same subquery 3 times across different clauses.
* **Query B**: Factoring the logic once into a CTE.
* **Why Preferable**: Cleaner syntax, easier to test, and enables query planners to cache or optimize intermediate results."""))

    cells.append(('code', """# Pair 7 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT product_id, price,
       price - (SELECT AVG(price) FROM products WHERE price > 0) AS diff_from_avg
FROM products
WHERE price > (SELECT AVG(price) FROM products WHERE price > 0);
\"\"\")"""))

    cells.append(('code', """# Pair 7 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
WITH benchmark AS (
    SELECT AVG(price) AS avg_p FROM products WHERE price > 0
)
SELECT p.product_id, p.price, p.price - b.avg_p AS diff_from_avg
FROM products p
CROSS JOIN benchmark b
WHERE p.price > b.avg_p;
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 8: `UNION ALL` vs. `UNION`
* **Query A**: `SELECT ... UNION SELECT ...` (Implicit de-duplication sort)
* **Query B**: `SELECT ... UNION ALL SELECT ...` (No sorting if sets are known to be disjoint)
* **Why Preferable**: If records between two queries are disjoint by definition, `UNION ALL` avoids creating a temporary sorting table."""))

    cells.append(('code', """# Pair 8 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT customer_id, 'VIP' AS type FROM customers WHERE customer_segment = 'VIP'
UNION
SELECT customer_id, 'Regular' AS type FROM customers WHERE customer_segment = 'Regular';
\"\"\")"""))

    cells.append(('code', """# Pair 8 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT customer_id, 'VIP' AS type FROM customers WHERE customer_segment = 'VIP'
UNION ALL
SELECT customer_id, 'Regular' AS type FROM customers WHERE customer_segment = 'Regular';
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 9: Avoiding Wildcard Prefix in String Search (`LIKE '%text'`)
* **Query A**: `WHERE customer_name LIKE '%Smith'` (Leading wildcard prevents B-Tree index traversal)
* **Query B**: `WHERE customer_name LIKE 'James%'` (Trailing wildcard allows B-Tree prefix seek)
* **Why Preferable**: A leading wildcard forces a full table scan of every string; a trailing wildcard can utilize B-Tree prefix index ranges."""))

    cells.append(('code', """# Pair 9 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT customer_id, customer_name
FROM customers
WHERE customer_name LIKE '%Smith';
\"\"\")"""))

    cells.append(('code', """# Pair 9 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT customer_id, customer_name
FROM customers
WHERE customer_name LIKE 'James%';
\"\"\")"""))

    cells.append(('markdown', """---

### Pair 10: Pruning Unneeded Tables from Analytical Joins
* **Query A**: Joining `products` solely to get `product_name`, but the final output only groups by `category`.
* **Query B**: Reading directly from `products` or omitting redundant intermediate tables.
* **Why Preferable**: Every unnecessary JOIN increases join graph complexity and memory buffers."""))

    cells.append(('code', """# Pair 10 - Query A
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT p.category, SUM(oi.quantity) AS units_sold
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
JOIN orders o ON oi.order_id = o.order_id
GROUP BY p.category;
\"\"\")"""))

    cells.append(('code', """# Pair 10 - Query B
run_query(\"\"\"
EXPLAIN QUERY PLAN
-- If we only need category units, we don't need the orders table unless filtering by order status!
SELECT p.category, SUM(oi.quantity) AS units_sold
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
GROUP BY p.category;
\"\"\")"""))

    return cells
