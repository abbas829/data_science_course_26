"""
part12_mental_models_mistakes.py
Sections 54 to 56:
54. Advanced SQL Mental Models (14 Core Principles)
55. 40 Common Advanced SQL Mistakes & Antidotes
56. Complete Day 33 Reference Cheat Sheet
"""

def get_cells():
    cells = []

    # Section 54: Mental Models
    cells.append(('markdown', """---

## 54. Advanced SQL Mental Models: The Senior Engineer's Playbook

Mastering advanced analytical SQL requires shifting from syntactic thinking to **architectural mental models**:

```text
┌────┬─────────────────────────────────────────────────┬────────────────────────────────────────────────────────────────────────┐
│ #  │ MENTAL MODEL                                    │ CORE IMPLICATION & PRACTICAL HEURISTIC                                 │
├────┼─────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────┤
│ 1  │ Every query begins with a business question.    │ Syntax serves decision-making; define the KPI before writing code.     │
│ 2  │ Always define the grain first.                  │ What does 1 row represent? If you cannot answer, you cannot write SQL.│
│ 3  │ Relational JOINs can expand or corrupt grain.   │ 1-to-many joins duplicate parent rows. Pre-aggregate child tables!     │
│ 4  │ Aggregations collapse rows to grouped keys.     │ Every column in SELECT must be in GROUP BY or aggregated.              │
│ 5  │ Window functions strictly preserve grain.       │ Add analytical depth (ranks, moving averages) without dropping rows.   │
│ 6  │ CTEs represent logical execution layers.        │ Build linear pipelines: base -> clean -> aggregate -> rank -> mart.   │
│ 7  │ Recursive CTEs solve graphs and sequences.      │ Anchor seeds the set; recursive member expands; termination halts it.  │
│ 8  │ Data quality must be verified before analysis.  │ Never trust upstream tables. Validate NULLs, duplicates, and ranges.  │
│ 9  │ Anomalies are signals, not automatic defects.   │ Statistical outliers prioritize human investigation; they aren't fraud.│
│ 10 │ Correctness precedes optimization.              │ An ultra-fast incorrect query delivers negative business value.        │
│ 11 │ Optimization must be measured, not assumed.     │ Always verify query plan changes with EXPLAIN QUERY PLAN.              │
│ 12 │ Readable SQL is verifiable SQL.                 │ Self-documenting CTEs and snake_case aliases prevent silent errors.    │
│ 13 │ Every critical metric requires validation.      │ Reconcile totals against financial ledgers and row-count bounds.       │
│ 14 │ SQL is a declarative analytical language.       │ Declare *what* transformation is desired, allowing the engine to plan. │
└────┴─────────────────────────────────────────────────┴────────────────────────────────────────────────────────────────────────┘
```"""))

    # Section 55: 40 Common Mistakes
    cells.append(('markdown', """---

## 55. 40 Dangerous Advanced SQL Mistakes & Antidotes

```text
┌────┬────────────────────────────────────────────┬────────────────────────────────────────────────────────────────────────┐
│ #  │ DANGEROUS MISTAKE                          │ ARCHITECTURAL ANTIDOTE                                                 │
├────┼────────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────┤
│ 1  │ Unaware of Row Grain                       │ Explicitly document intended grain in query comments.                  │
│ 2  │ JOIN Explosion                             │ Pre-aggregate child tables to parent grain before joining.             │
│ 3  │ Summing Dimension Attributes Post-Join     │ Never compute SUM() on parent attributes after a 1:M join.             │
│ 4  │ NOT IN with Potential NULLs                │ Always use NOT EXISTS instead of NOT IN for anti-joins.                │
│ 5  │ Comparing NULL using = NULL                │ Use IS NULL and IS NOT NULL to avoid three-valued UNKNOWN evaluation.  │
│ 6  │ Band-Aid DISTINCT Usage                    │ Fix the underlying Cartesian join rather than slapping DISTINCT.       │
│ 7  │ Omitted Recursive Termination Condition    │ Guarantee recursive member WHERE clause evaluates to false at boundary.│
│ 8  │ Recursive Cycle Traversal                  │ Enforce a depth ceiling (depth < 20) and track visited ID strings.     │
│ 9  │ Incorrect Recursive Join Direction         │ Top-down: child.mgr_id = parent.id; Bottom-up: parent.id = child.mgr_id│
│ 10 │ Misunderstanding Default Window Framing    │ Remember default frame is RANGE UNBOUNDED PRECEDING AND CURRENT ROW.   │
│ 11 │ Omitted PARTITION BY in Window             │ Explicitly partition window functions unless a global total is meant.  │
│ 12 │ Using RANK instead of DENSE_RANK for Gaps  │ Use DENSE_RANK() when consecutive rank numbering is required.          │
│ 13 │ Filtering Window Function in WHERE         │ Wrap window functions in a CTE before applying WHERE filters.          │
│ 14 │ Missing Deterministic Window ORDER BY      │ Ensure ORDER BY specifies unique keys to break ties deterministically. │
│ 15 │ Non-SARGable Function Wrapping             │ Use range boundaries (col >= start AND col < end) instead of STRFTIME. │
│ 16 │ SELECT * in Production Queries             │ Project only explicitly required columns to enable covering indexes.   │
│ 17 │ Unnecessary Table Joins                    │ Prune tables whose attributes are never filtered, grouped, or selected.│
│ 18 │ Division by Zero Crash                     │ Always wrap variable denominators with NULLIF(col, 0).                 │
│ 19 │ Inverted Date Subtraction                  │ Subtract older date from newer date: JULIANDAY(new) - JULIANDAY(old).  │
│ 20 │ Premature Rounding                         │ Aggregate at full floating precision and ROUND() only at final output. │
│ 21 │ Correlated Subquery Loops                  │ Replace row-by-row subqueries with window functions or pre-aggregates. │
│ 22 │ UNION Instead of UNION ALL                 │ Use UNION ALL unless de-duplication sorting is explicitly required.    │
│ 23 │ Hard-Coded Magic Thresholds                │ Derive statistical thresholds dynamically in self-documenting CTEs.    │
│ 24 │ Blindly Trusting String Casing             │ Normalize with LOWER(TRIM(col)) before evaluating distinct entities.   │
│ 25 │ Misunderstanding COUNT(col) vs COUNT(*)    │ COUNT(col) ignores NULLs; COUNT(*) counts all physical rows.           │
│ 26 │ Joining on Low Cardinality Columns         │ Avoid joins on non-unique columns that yield massive cross-products.   │
│ 27 │ Unindexed Foreign Key Columns              │ Ensure foreign keys used in frequent joins possess secondary indexes.  │
│ 28 │ Leading Wildcard String Search             │ Avoid LIKE '%text' on indexed columns; use full-text search engines.   │
│ 29 │ Misplacing Filters in LEFT JOIN            │ Put right-table conditions in ON clause; WHERE converts to INNER JOIN. │
│ 30 │ Incomplete CASE Statements                 │ Always provide an explicit ELSE clause in CASE WHEN statements.        │
│ 31 │ Sorting Text-Formatted Numbers             │ Cast numbers to INTEGER or REAL before sorting.                        │
│ 32 │ Integer Division Truncation                │ Cast at least one operand to float (100.0 * a / b) to prevent floor.  │
│ 33 │ Ignoring Timezone Offsets                  │ Normalize all incoming operational timestamps to UTC.                  │
│ 34 │ Un-aliased Subqueries in FROM              │ Provide clear, descriptive table aliases for derived tables.           │
│ 35 │ Re-inventing Calendar Tables Procedurally  │ Generate synthetic date scaffolds via recursive CTEs in the database. │
│ 36 │ Confusing Anomaly with Defect              │ Treat statistical anomalies as investigation leads, not fraud verdict. │
│ 37 │ Over-Indexing Small Tables                 │ Do not index small lookup tables; table scans are faster in memory.    │
│ 38 │ Materializing Monolithic Views             │ Break giant 300-line scripts into modular, unit-testable CTE stages.   │
│ 39 │ Forgetting Primary Key Constraints         │ Enforce PRIMARY KEY and UNIQUE constraints at DDL creation.            │
│ 40 │ Skipping Output Reconciliation             │ Always validate query sums against executive balance sheet ledgers.    │
└────┴────────────────────────────────────────────┴────────────────────────────────────────────────────────────────────────┘
```"""))

    # Section 56: Cheat Sheet
    cells.append(('markdown', """---

## 56. Advanced SQL Comprehensive Reference Cheat Sheet

Keep this reference guide open whenever designing enterprise analytical pipelines:

```sql
/* ============================================================================
   1. RECURSIVE CTE BLUEPRINT (Hierarchy / Tree Traversal)
   ============================================================================ */
WITH RECURSIVE org_tree AS (
    -- Anchor: Level 0 Root (CEO)
    SELECT employee_id, employee_name, manager_id, 0 AS depth, CAST(employee_name AS TEXT) AS path
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    -- Recursive: Downward expansion to subordinates
    SELECT e.employee_id, e.employee_name, e.manager_id, ot.depth + 1, ot.path || ' -> ' || e.employee_name
    FROM employees e
    JOIN org_tree ot ON e.manager_id = ot.employee_id
    WHERE ot.depth < 20 -- Depth safety guard
)
SELECT * FROM org_tree;

/* ============================================================================
   2. RECURSIVE DATE DIMENSION GENERATOR (Calendar Scaffold)
   ============================================================================ */
WITH RECURSIVE calendar AS (
    SELECT DATE('2024-01-01') AS cal_date
    UNION ALL
    SELECT DATE(cal_date, '+1 day')
    FROM calendar
    WHERE cal_date < DATE('2024-12-31')
)
SELECT cal_date, STRFTIME('%w', cal_date) AS day_of_week FROM calendar;

/* ============================================================================
   3. DATA QUALITY VALIDATION ENGINE
   ============================================================================ */
-- Completeness Check
SELECT COUNT(*) AS total_rows, SUM(CASE WHEN col IS NULL THEN 1 ELSE 0 END) AS missing_rows FROM table;

-- Uniqueness Check on Business Key
SELECT natural_key, COUNT(*) FROM table GROUP BY natural_key HAVING COUNT(*) > 1;

-- Orphan Record Check (Referential Integrity)
SELECT c.* FROM child c LEFT JOIN parent p ON c.foreign_key = p.primary_key WHERE p.primary_key IS NULL;

-- Range & Domain Validity
SELECT * FROM transactions WHERE amount <= 0 OR discount < 0.0 OR discount > 1.0;

/* ============================================================================
   4. STATISTICAL ANOMALY DETECTION (IQR & Window Deviations)
   ============================================================================ */
-- Contextual Window Deviation (> 2.5x Category Peer Average)
WITH peer_stats AS (
    SELECT product_id, category, price, AVG(price) OVER (PARTITION BY category) AS cat_avg FROM products
)
SELECT * FROM peer_stats WHERE price > 2.5 * cat_avg;

-- Day-over-Day Shift Detection via LAG
WITH daily AS (
    SELECT order_date, SUM(rev) AS daily_rev FROM sales GROUP BY order_date
)
SELECT order_date, daily_rev, LAG(daily_rev) OVER (ORDER BY order_date) AS prev_rev,
       ROUND(100.0 * (daily_rev - LAG(daily_rev) OVER (ORDER BY order_date)) / 
             NULLIF(LAG(daily_rev) OVER (ORDER BY order_date), 0), 2) AS dod_pct_change
FROM daily;

/* ============================================================================
   5. PRE-AGGREGATION PATTERN (Anti-JOIN Explosion)
   ============================================================================ */
WITH pre_agg_items AS (
    SELECT order_id, SUM(quantity * unit_price * (1 - discount)) AS order_total
    FROM order_items GROUP BY order_id
),
customer_orders AS (
    SELECT o.customer_id, COUNT(o.order_id) AS ord_cnt, SUM(pai.order_total) AS total_spend
    FROM orders o JOIN pre_agg_items pai ON o.order_id = pai.order_id
    WHERE o.status = 'Completed' GROUP BY o.customer_id
)
SELECT c.customer_id, c.customer_name, COALESCE(co.total_spend, 0.0) AS spend
FROM customers c LEFT JOIN customer_orders co ON c.customer_id = co.customer_id;

/* ============================================================================
   6. SARGABLE DATE FILTERING
   ============================================================================ */
-- Fast B-Tree Seek:
SELECT * FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01';
-- Slow Table Scan (Avoid):
SELECT * FROM orders WHERE STRFTIME('%Y', order_date) = '2024';
```"""))

    return cells
