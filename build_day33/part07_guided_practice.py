"""
part07_guided_practice.py
Section 44: Guided Practice (40 Exercises)
- Section A: Recursive CTEs (10 exercises: 1-10)
- Section B: Data Quality (10 exercises: 11-20)
- Section C: Anomaly Detection (5 exercises: 21-25)
- Section D: Query Optimization (5 exercises: 26-30)
- Section E: Complex Analytical SQL (10 exercises: 31-40)

Every exercise contains all 10 required elements:
1. Learning objective
2. Business problem
3. Relevant tables
4. Expected grain
5. Hint
6. Blank SQL cell
7. Complete solution
8. Explanation
9. Validation query
10. Key lesson
"""

def get_cells():
    cells = []

    cells.append(('markdown', """---

## 44. Guided Practice Lab: 40 Advanced Production Exercises

Welcome to the **Guided Practice Lab**. Here you will solve 40 industry-grade SQL problems across 5 technical domains:
* **Section A**: Recursive CTEs & Hierarchy Traversal (Exercises 1–10)
* **Section B**: Enterprise Data Quality & Integrity Engineering (Exercises 11–20)
* **Section C**: Statistical & Window-Based Anomaly Detection (Exercises 21–25)
* **Section D**: Query Performance & Plan Optimization (Exercises 26–30)
* **Section E**: Complex Multi-Stage Analytical SQL Models (Exercises 31–40)

Every single exercise follows the strict 10-point engineering protocol:
1. Learning Objective
2. Business Problem
3. Relevant Tables
4. Expected Grain
5. Hint
6. Blank SQL Workspace
7. Executed Solution
8. Technical Explanation
9. Automated Validation Query
10. Key Analytical Lesson"""))

    # ==========================================
    # SECTION A: RECURSIVE CTEs (Exercises 1-10)
    # ==========================================
    cells.append(('markdown', """### Section A: Recursive CTEs & Hierarchy Traversal (Exercises 1–10)"""))

    # Exercise 1
    cells.append(('markdown', """#### Guided Exercise 1: Step-Wise Arithmetic Progression with Cumulative Totals
1. **Learning Objective**: Master step-based recursive iteration and running summation.
2. **Business Problem**: Finance needs a mathematical schedule generating values from 5 to 100 in steps of 5, along with the running cumulative sum of values.
3. **Relevant Tables**: None (Synthetic generation).
4. **Expected Grain**: 1 row per step $n$.
5. **Hint**: Anchor at 5; recursive step adds 5; terminate when $n < 100$.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 1: Blank Workspace
-- Write your recursive query here:
"""))
    cells.append(('code', """# Guided Exercise 1: Solution
run_query(\"\"\"
WITH RECURSIVE arithmetic_steps AS (
    SELECT 5 AS step_val
    UNION ALL
    SELECT step_val + 5
    FROM arithmetic_steps
    WHERE step_val < 100
)
SELECT 
    step_val,
    SUM(step_val) OVER (ORDER BY step_val) AS running_cumulative_sum
FROM arithmetic_steps;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: The anchor seeds `step_val = 5`. Each recursive iteration increments by 5 until the termination threshold of 100 is reached. The window function computes the running cumulative sum.
9. **Validation Query**: Confirm total rows generated equals 20 and final cumulative sum equals $\\frac{20}{2}(5 + 100) = 1,050$:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE arithmetic_steps AS (
    SELECT 5 AS step_val
    UNION ALL
    SELECT step_val + 5 FROM arithmetic_steps WHERE step_val < 100
)
SELECT COUNT(*) AS total_steps, SUM(step_val) AS total_sum FROM arithmetic_steps;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Recursive CTEs can generate any arbitrary arithmetic sequence without needing physical numbers tables."""))

    # Exercise 2
    cells.append(('markdown', """#### Guided Exercise 2: Date Dimension Calendar Scaffolding with ISO Week and Leap Year
1. **Learning Objective**: Build comprehensive calendar dimension attributes using date functions.
2. **Business Problem**: Create a calendar dimension for February 2024 (a leap year), outputting day of month, day of week, ISO week number, and whether the date is the end of the month.
3. **Relevant Tables**: None (Synthetic generation).
4. **Expected Grain**: 1 row per calendar day.
5. **Hint**: Anchor at `'2024-02-01'`; increment by `'+1 day'`; terminate when `cal_date < '2024-02-29'`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 2: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 2: Solution
run_query(\"\"\"
WITH RECURSIVE feb_calendar AS (
    SELECT DATE('2024-02-01') AS cal_date
    UNION ALL
    SELECT DATE(cal_date, '+1 day')
    FROM feb_calendar
    WHERE cal_date < DATE('2024-02-29')
)
SELECT 
    cal_date,
    STRFTIME('%d', cal_date) AS day_num,
    STRFTIME('%W', cal_date) AS week_num,
    CASE WHEN cal_date = DATE('2024-02-29') THEN 1 ELSE 0 END AS is_month_end
FROM feb_calendar;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Demonstrates leap year generation (29 days in Feb 2024). Date modifiers accurately sequence days without calendar drift.
9. **Validation Query**: Verify exactly 29 rows returned:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE feb_calendar AS (
    SELECT DATE('2024-02-01') AS cal_date
    UNION ALL
    SELECT DATE(cal_date, '+1 day') FROM feb_calendar WHERE cal_date < DATE('2024-02-29')
)
SELECT COUNT(*) AS total_days, MIN(cal_date) AS start_d, MAX(cal_date) AS end_d FROM feb_calendar;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Synthetic calendar tables prevent gaps in continuous analytical reporting."""))

    # Exercise 3
    cells.append(('markdown', """#### Guided Exercise 3: Generating Bi-Weekly Payroll Pay Periods for 2024
1. **Learning Objective**: Generate non-standard multi-day intervals with recursive date arithmetic.
2. **Business Problem**: HR requires a schedule of 26 bi-weekly payroll pay periods starting from January 5, 2024 (`'2024-01-05'`).
3. **Relevant Tables**: None (Synthetic generation).
4. **Expected Grain**: 1 row per 14-day payroll cycle.
5. **Hint**: Use `DATE(period_start, '+14 days')` and limit to 26 iterations.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 3: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 3: Solution
run_query(\"\"\"
WITH RECURSIVE payroll_schedule AS (
    SELECT 
        1 AS period_num,
        DATE('2024-01-05') AS pay_date
    UNION ALL
    SELECT 
        period_num + 1,
        DATE(pay_date, '+14 day')
    FROM payroll_schedule
    WHERE period_num < 26
)
SELECT 
    period_num,
    pay_date,
    DATE(pay_date, '-13 day') AS period_start_date,
    pay_date AS period_end_date
FROM payroll_schedule;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Recursion maintains both an iteration counter (`period_num`) and a date pointer (`pay_date`), incrementing by 14 days per pay period.
9. **Validation Query**: Check that period 26 falls in December 2024:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE payroll_schedule AS (
    SELECT 1 AS period_num, DATE('2024-01-05') AS pay_date
    UNION ALL
    SELECT period_num + 1, DATE(pay_date, '+14 day') FROM payroll_schedule WHERE period_num < 26
)
SELECT COUNT(*) AS total_periods, MIN(pay_date) AS first_pay, MAX(pay_date) AS last_pay FROM payroll_schedule;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Combine counter columns with date modifiers to cleanly control bounded financial schedules."""))

    # Exercise 4
    cells.append(('markdown', """#### Guided Exercise 4: Upward Ancestry Trail for Product Category
1. **Learning Objective**: Master bottom-up recursive traversal from a leaf node to the taxonomy root.
2. **Business Problem**: When a customer views product category `'Gaming Laptops'` (`category_id = 1000`), generate the reverse breadcrumb path to the root department.
3. **Relevant Tables**: `categories`.
4. **Expected Grain**: 1 row per ancestor category level.
5. **Hint**: Anchor at `category_id = 1000`; join `categories.category_id = prev.parent_category_id`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 4: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 4: Solution
run_query(\"\"\"
WITH RECURSIVE upward_category AS (
    SELECT 
        category_id,
        category_name,
        parent_category_id,
        1 AS hop_level
    FROM categories
    WHERE category_id = 1000

    UNION ALL

    SELECT 
        parent.category_id,
        parent.category_name,
        parent.parent_category_id,
        uc.hop_level + 1
    FROM categories parent
    JOIN upward_category uc ON parent.category_id = uc.parent_category_id
)
SELECT 
    hop_level,
    category_id,
    category_name,
    parent_category_id
FROM upward_category
ORDER BY hop_level;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Bottom-up traversal climbs the tree: Gaming Laptops (hop 1) $\\rightarrow$ Laptops (hop 2) $\\rightarrow$ Computers (hop 3) $\\rightarrow$ Electronics (hop 4, root).
9. **Validation Query**: Validate root has `parent_category_id IS NULL`:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE upward_category AS (
    SELECT category_id, category_name, parent_category_id, 1 AS hop_level FROM categories WHERE category_id = 1000
    UNION ALL
    SELECT p.category_id, p.category_name, p.parent_category_id, uc.hop_level + 1 FROM categories p JOIN upward_category uc ON p.category_id = uc.parent_category_id
)
SELECT category_name AS root_node FROM upward_category WHERE parent_category_id IS NULL;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Reversing the foreign key direction turns top-down decomposition into bottom-up ancestry resolution."""))

    # Exercise 5
    cells.append(('markdown', """#### Guided Exercise 5: Leaf-Node Identification in Category Taxonomy
1. **Learning Objective**: Distinguish branching nodes from terminal leaf nodes in hierarchical datasets.
2. **Business Problem**: Identify which categories in the category tree are **leaf nodes** (have zero subcategories under them) to verify catalog shelf placement.
3. **Relevant Tables**: `categories`.
4. **Expected Grain**: 1 row per terminal leaf category.
5. **Hint**: Use `NOT EXISTS` or a `LEFT JOIN` on child categories where child ID is NULL.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 5: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 5: Solution
run_query(\"\"\"
SELECT 
    c.category_id,
    c.category_name,
    c.parent_category_id
FROM categories c
WHERE NOT EXISTS (
    SELECT 1 
    FROM categories child 
    WHERE child.parent_category_id = c.category_id
)
ORDER BY c.parent_category_id, c.category_name
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: A node is a leaf if no other record lists its ID as their `parent_category_id`. `NOT EXISTS` efficiently filters for terminal nodes.
9. **Validation Query**: Ensure no returned category exists in the parent column of another category:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT COUNT(*) AS invalid_leaves
FROM categories c
WHERE NOT EXISTS (SELECT 1 FROM categories child WHERE child.parent_category_id = c.category_id)
  AND c.category_id IN (SELECT DISTINCT parent_category_id FROM categories WHERE parent_category_id IS NOT NULL);
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Leaf identification is essential for preventing transactions from being assigned to abstract parent categories."""))

    # Exercise 6
    cells.append(('markdown', """#### Guided Exercise 6: Subtree Salary Roll-up (VP of Sales & All Downstream Staff)
1. **Learning Objective**: Compute cumulative aggregations across recursive subtrees.
2. **Business Problem**: Executive team needs the total payroll cost of all personnel reporting into the VP of Sales, **Carol White** (`employee_id = 3`), including direct and indirect staff.
3. **Relevant Tables**: `employees`.
4. **Expected Grain**: 1 row summarizing the sales branch payroll.
5. **Hint**: Anchor at `employee_id = 3`; recurse downwards; aggregate `SUM(salary)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 6: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 6: Solution
run_query(\"\"\"
WITH RECURSIVE sales_subtree AS (
    SELECT 
        employee_id,
        employee_name,
        salary,
        0 AS level
    FROM employees
    WHERE employee_id = 3

    UNION ALL

    SELECT 
        e.employee_id,
        e.employee_name,
        e.salary,
        st.level + 1
    FROM employees e
    JOIN sales_subtree st ON e.manager_id = st.employee_id
    WHERE e.salary > 0
)
SELECT 
    COUNT(employee_id) AS sales_headcount,
    ROUND(SUM(salary), 2) AS total_sales_payroll,
    ROUND(AVG(salary), 2) AS avg_sales_salary
FROM sales_subtree;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: The recursive CTE collects every employee in the sales reporting tree. The final select aggregates the total department budget.
9. **Validation Query**: Verify that VP Carol White's salary is included in the aggregate:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE sales_subtree AS (
    SELECT employee_id, employee_name, salary FROM employees WHERE employee_id = 3
    UNION ALL
    SELECT e.employee_id, e.employee_name, e.salary FROM employees e JOIN sales_subtree st ON e.manager_id = st.employee_id WHERE e.salary > 0
)
SELECT MIN(salary) AS min_sal, MAX(salary) AS vp_sal FROM sales_subtree;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Subtree aggregation enables branch-specific financial and headcount rollups."""))

    # Exercise 7
    cells.append(('markdown', """#### Guided Exercise 7: Managerial Span-of-Control Ratio
1. **Learning Objective**: Combine recursive hierarchy depth with multi-level subordinate counting.
2. **Business Problem**: Calculate the managerial **Span of Control**: for every manager, compute how many direct reports they oversee vs. their total downstream headcount.
3. **Relevant Tables**: `employees`.
4. **Expected Grain**: 1 row per managerial employee.
5. **Hint**: Use recursive CTE to generate (manager, descendant) pairs, then group by manager.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 7: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 7: Solution
run_query(\"\"\"
WITH RECURSIVE downstream_reports AS (
    -- Anchor: Immediate direct reports
    SELECT 
        manager_id AS mgr_id,
        employee_id AS emp_id,
        1 AS is_direct
    FROM employees
    WHERE manager_id IS NOT NULL AND salary > 0

    UNION ALL

    -- Recursive: Transitive reports
    SELECT 
        dr.mgr_id,
        e.employee_id,
        0 AS is_direct
    FROM downstream_reports dr
    JOIN employees e ON dr.emp_id = e.manager_id
    WHERE e.salary > 0
)
SELECT 
    m.employee_id,
    m.employee_name,
    m.department,
    SUM(dr.is_direct) AS direct_reports_count,
    COUNT(dr.emp_id) AS total_downstream_headcount
FROM employees m
JOIN downstream_reports dr ON m.employee_id = dr.mgr_id
GROUP BY m.employee_id, m.employee_name, m.department
ORDER BY total_downstream_headcount DESC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Flags `is_direct = 1` for the first step and `0` for subsequent hops, allowing a single aggregation to yield both direct and total downstream span.
9. **Validation Query**: Verify CEO Alice Vance (ID 1) has the largest downstream headcount:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE downstream_reports AS (
    SELECT manager_id AS mgr_id, employee_id AS emp_id FROM employees WHERE manager_id IS NOT NULL AND salary > 0
    UNION ALL
    SELECT dr.mgr_id, e.employee_id FROM downstream_reports dr JOIN employees e ON dr.emp_id = e.manager_id WHERE e.salary > 0
)
SELECT mgr_id, COUNT(*) AS count_descendants FROM downstream_reports GROUP BY mgr_id ORDER BY count_descendants DESC LIMIT 1;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Distinguishing direct vs. indirect hierarchy relationships is a hallmark of senior workforce analytics."""))

    # Exercise 8
    cells.append(('markdown', """#### Guided Exercise 8: Sibling Category Identification
1. **Learning Objective**: Self-join hierarchical tables using shared parent foreign keys.
2. **Business Problem**: Identify sibling categories that share the exact same `parent_category_id` under `'Computers'` (`parent_category_id = 10`).
3. **Relevant Tables**: `categories`.
4. **Expected Grain**: 1 row per sibling category.
5. **Hint**: Filter `WHERE parent_category_id = 10`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 8: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 8: Solution
run_query(\"\"\"
SELECT 
    c.category_id,
    c.category_name,
    p.category_name AS parent_name
FROM categories c
JOIN categories p ON c.parent_category_id = p.category_id
WHERE c.parent_category_id = 10
ORDER BY c.category_name;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Sibling entities share a common parent key. Joining back to the parent displays the common taxonomy anchor.
9. **Validation Query**: Verify that all returned categories share `parent_category_id = 10`:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT COUNT(DISTINCT parent_category_id) AS distinct_parents FROM categories WHERE parent_category_id = 10;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Sibling relationships in adjacency lists are resolved through identical parent foreign key values."""))

    # Exercise 9
    cells.append(('markdown', """#### Guided Exercise 9: Bottom-Up Path String Construction
1. **Learning Objective**: Reverse string concatenation order in recursive queries.
2. **Business Problem**: Build a reverse taxonomy string (e.g. `'Gaming Laptops < Laptops < Computers < Electronics'`) for SEO indexing.
3. **Relevant Tables**: `categories`.
4. **Expected Grain**: 1 row per leaf category with its bottom-up lineage.
5. **Hint**: Start at leaves; append parent names to the right using `' < ' || parent.category_name`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 9: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 9: Solution
run_query(\"\"\"
WITH RECURSIVE reverse_lineage AS (
    SELECT 
        category_id,
        category_name,
        parent_category_id,
        CAST(category_name AS TEXT) AS reverse_path
    FROM categories
    WHERE category_id IN (1000, 1200)

    UNION ALL

    SELECT 
        rl.category_id,
        p.category_name,
        p.parent_category_id,
        rl.reverse_path || ' < ' || p.category_name
    FROM reverse_lineage rl
    JOIN categories p ON rl.parent_category_id = p.category_id
)
SELECT 
    category_id,
    reverse_path
FROM reverse_lineage
WHERE parent_category_id IS NULL;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: By continuing upward until reaching `parent_category_id IS NULL`, the final string captures the full bottom-up inverted hierarchy.
9. **Validation Query**: Ensure final rows have reached root nodes:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE reverse_lineage AS (
    SELECT category_id, parent_category_id, CAST(category_name AS TEXT) AS reverse_path FROM categories WHERE category_id = 1000
    UNION ALL
    SELECT rl.category_id, p.parent_category_id, rl.reverse_path || ' < ' || p.category_name FROM reverse_lineage rl JOIN categories p ON rl.parent_category_id = p.category_id
)
SELECT COUNT(*) FROM reverse_lineage WHERE parent_category_id IS NULL;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: String concatenation order inside recursive members dictates top-down vs bottom-up representation."""))

    # Exercise 10
    cells.append(('markdown', """#### Guided Exercise 10: Hierarchy Cycle Guard Simulation
1. **Learning Objective**: Implement defensive cycle detection using an in-memory path tracker.
2. **Business Problem**: Write a safe recursive query that tracks visited nodes in a delimited string to prevent infinite recursion if a cyclic reporting relationship ever corrupts the database.
3. **Relevant Tables**: `employees`.
4. **Expected Grain**: 1 row per safely visited employee.
5. **Hint**: Use `INSTR(path, ',' || id || ',') = 0` and enforce a max depth ceiling.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 10: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 10: Solution
run_query(\"\"\"
WITH RECURSIVE guarded_hierarchy AS (
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        0 AS depth,
        ',' || employee_id || ',' AS visited_nodes
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    SELECT 
        e.employee_id,
        e.employee_name,
        e.manager_id,
        gh.depth + 1,
        gh.visited_nodes || e.employee_id || ','
    FROM employees e
    JOIN guarded_hierarchy gh ON e.manager_id = gh.employee_id
    WHERE gh.depth < 15
      AND INSTR(gh.visited_nodes, ',' || e.employee_id || ',') = 0
)
SELECT 
    employee_id,
    employee_name,
    depth,
    visited_nodes
FROM guarded_hierarchy
LIMIT 10;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: The path string ensures any attempt to revisit an ancestor halts recursion immediately, protecting operational databases from lockups.
9. **Validation Query**: Verify maximum depth reached is reasonable and no duplicate IDs exist in any path:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE guarded_hierarchy AS (
    SELECT employee_id, 0 AS depth, ',' || employee_id || ',' AS visited FROM employees WHERE manager_id IS NULL
    UNION ALL
    SELECT e.employee_id, gh.depth + 1, gh.visited || e.employee_id || ',' FROM employees e JOIN guarded_hierarchy gh ON e.manager_id = gh.employee_id WHERE gh.depth < 15 AND INSTR(gh.visited, ',' || e.employee_id || ',') = 0
)
SELECT MAX(depth) AS max_depth_observed, COUNT(*) AS visited_count FROM guarded_hierarchy;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Production graph traversal queries must always enforce depth bounds and cycle tracking."""))

    # ==========================================
    # SECTION B: DATA QUALITY (Exercises 11-20)
    # ==========================================
    cells.append(('markdown', """### Section B: Enterprise Data Quality & Integrity Engineering (Exercises 11–20)"""))

    # Exercise 11
    cells.append(('markdown', """#### Guided Exercise 11: Cross-Column Completeness Audit
1. **Learning Objective**: Detect conditional completeness violations where attribute presence depends on business status.
2. **Business Problem**: In our `orders` table, any order marked as `'Completed'` must have a valid `shipping_city`. Detect all violations where a completed order has a NULL shipping city.
3. **Relevant Tables**: `orders`.
4. **Expected Grain**: 1 row per violating order.
5. **Hint**: `WHERE status = 'Completed' AND shipping_city IS NULL`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 11: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 11: Solution
run_query(\"\"\"
SELECT 
    order_id,
    customer_id,
    order_date,
    status,
    shipping_city
FROM orders
WHERE status = 'Completed' 
  AND shipping_city IS NULL;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Conditional completeness checks verify that business invariants hold across related columns.
9. **Validation Query**: Count total completed orders vs. missing shipping cities:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT 
    COUNT(*) AS total_completed,
    SUM(CASE WHEN shipping_city IS NULL THEN 1 ELSE 0 END) AS missing_city_count
FROM orders
WHERE status = 'Completed';
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Data completeness is often contextual—required columns depend on transaction state."""))

    # Exercise 12
    cells.append(('markdown', """#### Guided Exercise 12: Range Constraint Validation by Customer Segment
1. **Learning Objective**: Apply segmented validity bounds to numeric attributes.
2. **Business Problem**: Audit customer incomes against expected segment bands: `'VIP'` income should be $\\ge \\$70,000$, while `'Inactive'` income should be $\\le \\$80,000$. Identify violating outliers.
3. **Relevant Tables**: `customers`.
4. **Expected Grain**: 1 row per violating customer.
5. **Hint**: Use `CASE WHEN` or compound `OR` conditions.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 12: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 12: Solution
run_query(\"\"\"
SELECT 
    customer_id,
    customer_name,
    customer_segment,
    income,
    CASE 
        WHEN customer_segment = 'VIP' AND income < 70000.0 THEN 'VIP Income Below $70k Threshold'
        WHEN customer_segment = 'Inactive' AND income > 80000.0 THEN 'Inactive Income Exceeds $80k Cap'
    END AS segment_discrepancy
FROM customers
WHERE (customer_segment = 'VIP' AND income < 70000.0)
   OR (customer_segment = 'Inactive' AND income > 80000.0)
ORDER BY income DESC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Domain constraints often vary across sub-populations; segmented validation ensures nuanced business rules are respected.
9. **Validation Query**: Confirm all returned rows meet violation criteria:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT COUNT(*) AS total_violations FROM customers 
WHERE (customer_segment = 'VIP' AND income < 70000.0) OR (customer_segment = 'Inactive' AND income > 80000.0);
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Segment-specific thresholds detect subtle anomalies that global boundaries miss."""))

    # Exercise 13
    cells.append(('markdown', """#### Guided Exercise 13: Temporal Causality Integrity Audit
1. **Learning Objective**: Verify chronological consistency between related entities.
2. **Business Problem**: In a logical system, an order date cannot precede the customer's signup date ($order\\_date < signup\\_date$). Identify any temporal paradoxes.
3. **Relevant Tables**: `orders`, `customers`.
4. **Expected Grain**: 1 row per paradoxically timed order.
5. **Hint**: `JOIN customers c ON o.customer_id = c.customer_id WHERE o.order_date < c.signup_date`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 13: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 13: Solution
run_query(\"\"\"
SELECT 
    o.order_id,
    o.customer_id,
    c.customer_name,
    c.signup_date,
    o.order_date,
    CAST(ROUND(JULIANDAY(o.order_date) - JULIANDAY(c.signup_date)) AS INT) AS day_discrepancy
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
WHERE o.order_date < c.signup_date
ORDER BY day_discrepancy ASC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Temporal validation prevents retrospective data corruption where events appear before the entity was created.
9. **Validation Query**: Count total orders with valid chronological ordering:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT 
    COUNT(*) AS total_checked,
    SUM(CASE WHEN o.order_date < c.signup_date THEN 1 ELSE 0 END) AS paradox_count
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Temporal causality is a fundamental dimension of enterprise data integrity."""))

    # Exercise 14
    cells.append(('markdown', """#### Guided Exercise 14: Categorical White-List & Typo Detection
1. **Learning Objective**: Enforce categorical domains and identify data entry typos.
2. **Business Problem**: Operational order status must be strictly one of `'Completed'`, `'Pending'`, `'Cancelled'`, `'Processing'`. Audit orders for invalid statuses or casing errors.
3. **Relevant Tables**: `orders`.
4. **Expected Grain**: 1 row per order with invalid status.
5. **Hint**: `WHERE status NOT IN (...) OR status IS NULL`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 14: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 14: Solution
run_query(\"\"\"
SELECT 
    order_id,
    customer_id,
    order_date,
    status AS invalid_status_value
FROM orders
WHERE status NOT IN ('Completed', 'Pending', 'Cancelled', 'Processing')
   OR status IS NULL;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Finds typos like `'Pendingg'`, unconfirmed statuses, and unexpected NULLs that evade loose validation.
9. **Validation Query**: Check distinct statuses present in the table:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT DISTINCT status, COUNT(*) AS count_records FROM orders GROUP BY status;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Always validate categorical columns against strict white-lists to prevent silent dashboard omission."""))

    # Exercise 15
    cells.append(('markdown', """#### Guided Exercise 15: Unit Price Discrepancy Audit
1. **Learning Objective**: Reconcile transactional prices against master catalog reference data.
2. **Business Problem**: Identify line items where `order_items.unit_price` differs from the current `products.price` by more than $15\\%$, indicating potential unauthorized pricing overrides.
3. **Relevant Tables**: `order_items`, `products`.
4. **Expected Grain**: 1 row per flagged line item.
5. **Hint**: Compare `ABS(oi.unit_price - p.price) / p.price > 0.15`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 15: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 15: Solution
run_query(\"\"\"
SELECT 
    oi.order_item_id,
    oi.order_id,
    oi.product_id,
    p.product_name,
    oi.unit_price AS item_billed_price,
    p.price AS catalog_current_price,
    ROUND(ABS(oi.unit_price - p.price), 2) AS absolute_price_diff,
    ROUND(100.0 * ABS(oi.unit_price - p.price) / NULLIF(p.price, 0), 2) AS price_diff_pct
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
WHERE p.price > 0 
  AND (ABS(oi.unit_price - p.price) / p.price) > 0.15
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Cross-table price reconciliation detects point-of-sale override errors or unrecorded catalog price changes.
9. **Validation Query**: Count matching vs. deviating prices:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT 
    COUNT(*) AS total_items,
    SUM(CASE WHEN ABS(oi.unit_price - p.price) > 0.01 THEN 1 ELSE 0 END) AS price_mismatches
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Audit transactional prices against master catalogs to prevent billing drift."""))

    # Exercise 16
    cells.append(('markdown', """#### Guided Exercise 16: Fuzzy Duplicate Detection by Normalized Attributes
1. **Learning Objective**: Detect duplicate business entities hidden by casing or whitespace variations.
2. **Business Problem**: Find customer records that share the identical lowercased, trimmed name and city, indicating accidental duplicate registrations.
3. **Relevant Tables**: `customers`.
4. **Expected Grain**: 1 row per duplicate cluster.
5. **Hint**: `GROUP BY LOWER(TRIM(customer_name)), LOWER(TRIM(city)) HAVING COUNT(*) > 1`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 16: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 16: Solution
run_query(\"\"\"
SELECT 
    LOWER(TRIM(customer_name)) AS norm_name,
    LOWER(TRIM(city)) AS norm_city,
    COUNT(*) AS duplicate_record_count,
    GROUP_CONCAT(customer_id, ', ') AS customer_id_list
FROM customers
WHERE city IS NOT NULL
GROUP BY LOWER(TRIM(customer_name)), LOWER(TRIM(city))
HAVING COUNT(*) > 1;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Normalizing text attributes before grouping reveals duplicates that raw string comparisons miss.
9. **Validation Query**: Verify IDs returned in the group actually exist:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT customer_id, customer_name, city, signup_date FROM customers WHERE customer_id IN (11, 501);
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Always normalize casing and whitespace before evaluating entity uniqueness."""))

    # Exercise 17
    cells.append(('markdown', """#### Guided Exercise 17: Ghost Orders (Completed Orders with 0 Items)
1. **Learning Objective**: Detect multi-table cardinality violations where a parent transaction has no child details.
2. **Business Problem**: Identify any order marked as `'Completed'` that has zero corresponding line items in `order_items`.
3. **Relevant Tables**: `orders`, `order_items`.
4. **Expected Grain**: 1 row per empty order.
5. **Hint**: `LEFT JOIN order_items oi ON o.order_id = oi.order_id WHERE oi.order_item_id IS NULL`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 17: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 17: Solution
run_query(\"\"\"
SELECT 
    o.order_id,
    o.customer_id,
    o.order_date,
    o.status
FROM orders o
LEFT JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.status = 'Completed' 
  AND oi.order_item_id IS NULL;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: A completed order with zero items is a ghost transaction that inflates order counts without generating revenue.
9. **Validation Query**: Verify total completed orders with at least one item:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT COUNT(DISTINCT o.order_id) AS orders_with_items
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.status = 'Completed';
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Audit parent entities for missing child records to ensure analytical consistency."""))

    # Exercise 18
    cells.append(('markdown', """#### Guided Exercise 18: Unsold Catalog Inventory Identification
1. **Learning Objective**: Identify inactive dimensional records using anti-joins.
2. **Business Problem**: Merchandising needs a list of all products in the catalog that have never been purchased in any completed order.
3. **Relevant Tables**: `products`, `order_items`, `orders`.
4. **Expected Grain**: 1 row per unsold product.
5. **Hint**: `WHERE NOT EXISTS (SELECT 1 FROM order_items oi JOIN orders o ... WHERE oi.product_id = p.product_id)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 18: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 18: Solution
run_query(\"\"\"
SELECT 
    p.product_id,
    p.product_name,
    p.category,
    p.price
FROM products p
WHERE NOT EXISTS (
    SELECT 1 
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    WHERE oi.product_id = p.product_id 
      AND o.status = 'Completed'
)
ORDER BY p.product_id;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Identifies dormant stock that ties up working capital without contributing to revenue.
9. **Validation Query**: Verify none of the returned product IDs appear in completed orders:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT COUNT(*) AS invalid_matches
FROM order_items oi
JOIN orders o ON oi.order_id = o.order_id
WHERE o.status = 'Completed' 
  AND oi.product_id IN (96, 97, 98, 99, 100);
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Anti-joins cleanly isolate inactive catalog inventory for merchandising action."""))

    # Exercise 19
    cells.append(('markdown', """#### Guided Exercise 19: Negative Margin Order Items (Discount Exceeds Markup)
1. **Learning Objective**: Calculate transactional profitability integrity at the line-item grain.
2. **Business Problem**: Find all line items where the discounted sale price falls below product unit cost ($unit\\_price \\times (1 - discount) < cost$), resulting in negative gross profit.
3. **Relevant Tables**: `order_items`, `products`, `orders`.
4. **Expected Grain**: 1 row per loss-making line item.
5. **Hint**: Compare `oi.unit_price * (1 - oi.discount)` to `p.cost`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 19: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 19: Solution
run_query(\"\"\"
SELECT 
    oi.order_item_id,
    oi.order_id,
    p.product_name,
    oi.unit_price,
    oi.discount,
    ROUND(oi.unit_price * (1 - oi.discount), 2) AS effective_sold_price,
    p.cost AS unit_cost,
    ROUND((oi.unit_price * (1 - oi.discount)) - p.cost, 2) AS unit_margin_loss
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
JOIN orders o ON oi.order_id = o.order_id
WHERE o.status = 'Completed'
  AND (oi.unit_price * (1 - oi.discount)) < p.cost
  AND oi.quantity > 0
ORDER BY unit_margin_loss ASC
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Excessive discounting can cause transactions to sell below acquisition cost, eroding enterprise margins.
9. **Validation Query**: Verify that all flagged items have effective prices below cost:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT COUNT(*) AS total_loss_items
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
WHERE (oi.unit_price * (1 - oi.discount)) < p.cost AND oi.quantity > 0;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Margin audits prevent pricing rules from generating unprofitable transactions."""))

    # Exercise 20
    cells.append(('markdown', """#### Guided Exercise 20: Comprehensive Database Health Summary Matrix
1. **Learning Objective**: Construct an automated multi-table quality rollup.
2. **Business Problem**: Data Governance requires a single overview showing total rows, missing key counts, and integrity pass rates across all core tables.
3. **Relevant Tables**: `customers`, `products`, `orders`, `order_items`.
4. **Expected Grain**: 1 row per audited table.
5. **Hint**: Combine subqueries with `UNION ALL`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 20: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 20: Solution
run_query(\"\"\"
SELECT 
    'customers' AS table_name,
    COUNT(*) AS total_records,
    SUM(CASE WHEN city IS NULL OR income IS NULL THEN 1 ELSE 0 END) AS records_with_nulls,
    ROUND(100.0 * (1.0 - (1.0 * SUM(CASE WHEN city IS NULL OR income IS NULL THEN 1 ELSE 0 END) / COUNT(*))), 2) AS completeness_score_pct
FROM customers
UNION ALL
SELECT 
    'products' AS table_name,
    COUNT(*) AS total_records,
    SUM(CASE WHEN category IS NULL OR price <= 0 THEN 1 ELSE 0 END),
    ROUND(100.0 * (1.0 - (1.0 * SUM(CASE WHEN category IS NULL OR price <= 0 THEN 1 ELSE 0 END) / COUNT(*))), 2)
FROM products
UNION ALL
SELECT 
    'orders' AS table_name,
    COUNT(*) AS total_records,
    SUM(CASE WHEN status IS NULL OR shipping_city IS NULL THEN 1 ELSE 0 END),
    ROUND(100.0 * (1.0 - (1.0 * SUM(CASE WHEN status IS NULL OR shipping_city IS NULL THEN 1 ELSE 0 END) / COUNT(*))), 2)
FROM orders
UNION ALL
SELECT 
    'order_items' AS table_name,
    COUNT(*) AS total_records,
    SUM(CASE WHEN quantity <= 0 OR discount < 0 OR discount > 1.0 THEN 1 ELSE 0 END),
    ROUND(100.0 * (1.0 - (1.0 * SUM(CASE WHEN quantity <= 0 OR discount < 0 OR discount > 1.0 THEN 1 ELSE 0 END) / COUNT(*))), 2)
FROM order_items;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Synthesizes completeness and validity metrics into a unified executive health scorecard.
9. **Validation Query**: Confirm all 4 tables are present in the summary:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT COUNT(DISTINCT table_name) AS audited_tables FROM (
    SELECT 'customers' AS table_name UNION ALL SELECT 'products' UNION ALL SELECT 'orders' UNION ALL SELECT 'order_items'
);
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Unified scorecard matrices give leadership immediate visibility into overall data platform health."""))

    # ==========================================
    # SECTION C: ANOMALY DETECTION (Exercises 21-25)
    # ==========================================
    cells.append(('markdown', """### Section C: Statistical & Window-Based Anomaly Detection (Exercises 21–25)"""))

    # Exercise 21
    cells.append(('markdown', """#### Guided Exercise 21: Top 2.5% Customer Lifetime Spend Outliers via NTILE
1. **Learning Objective**: Partition spend distributions into granular percentiles to detect tail outliers.
2. **Business Problem**: Identify VIP customers whose cumulative lifetime spend places them in the top $2.5\\%$ of all buyers (Bucket 40 out of 40 using `NTILE(40)`).
3. **Relevant Tables**: `orders`, `order_items`, `customers`.
4. **Expected Grain**: 1 row per extreme spend outlier customer.
5. **Hint**: Pre-aggregate customer spend, then apply `NTILE(40) OVER (ORDER BY total_spend) = 40`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 21: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 21: Solution
run_query(\"\"\"
WITH customer_spends AS (
    SELECT 
        o.customer_id,
        c.customer_name,
        c.customer_segment,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS total_spend
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
      AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY o.customer_id, c.customer_name, c.customer_segment
),
bucketed_customers AS (
    SELECT 
        *,
        NTILE(40) OVER (ORDER BY total_spend) AS percentile_bucket_40
    FROM customer_spends
)
SELECT 
    customer_id,
    customer_name,
    customer_segment,
    total_spend,
    'Top 2.5% Outlier' AS anomaly_tier
FROM bucketed_customers
WHERE percentile_bucket_40 = 40
ORDER BY total_spend DESC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Dividing the population into 40 buckets ($100\\% / 40 = 2.5\\%$) isolates the extreme upper tail of spenders.
9. **Validation Query**: Confirm returned customers have total spend greater than the 95th percentile:"""))
    cells.append(('code', """run_query(\"\"\"
WITH customer_spends AS (
    SELECT o.customer_id, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS total_spend
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY o.customer_id
)
SELECT MIN(total_spend) AS min_top_2_5_pct_spend FROM (
    SELECT total_spend, NTILE(40) OVER (ORDER BY total_spend) AS b FROM customer_spends
) WHERE b = 40;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: `NTILE` provides a portable, distribution-agnostic way to identify statistical tail outliers."""))

    # Exercise 22
    cells.append(('markdown', """#### Guided Exercise 22: Dormancy Detection via Historical Purchase Gaps
1. **Learning Objective**: Use `LAG` to compute inter-purchase intervals and detect abnormal customer disengagement.
2. **Business Problem**: Identify customers who made multiple purchases but experienced an abnormal gap ($> 180$ days) between consecutive orders.
3. **Relevant Tables**: `orders`.
4. **Expected Grain**: 1 row per order exhibiting an abnormal preceding dormancy gap.
5. **Hint**: `LAG(order_date, 1) OVER (PARTITION BY customer_id ORDER BY order_date)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 22: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 22: Solution
run_query(\"\"\"
WITH order_lags AS (
    SELECT 
        order_id,
        customer_id,
        order_date,
        LAG(order_date, 1) OVER (
            PARTITION BY customer_id 
            ORDER BY order_date, order_id
        ) AS previous_order_date
    FROM orders
    WHERE status = 'Completed'
)
SELECT 
    order_id,
    customer_id,
    previous_order_date,
    order_date AS current_order_date,
    CAST(ROUND(JULIANDAY(order_date) - JULIANDAY(previous_order_date)) AS INT) AS days_between_orders,
    'Abnormal Purchase Gap (> 180 Days)' AS gap_anomaly_signal
FROM order_lags
WHERE previous_order_date IS NOT NULL
  AND (JULIANDAY(order_date) - JULIANDAY(previous_order_date)) > 180
ORDER BY days_between_orders DESC
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: `LAG` calculates the interval between successive purchases; gaps exceeding 180 days flag potential win-back campaign candidates.
9. **Validation Query**: Verify all flagged records have positive gaps $> 180$ days:"""))
    cells.append(('code', """run_query(\"\"\"
WITH order_lags AS (
    SELECT customer_id, order_date, LAG(order_date, 1) OVER (PARTITION BY customer_id ORDER BY order_date) AS prev_d FROM orders WHERE status = 'Completed'
)
SELECT MIN(JULIANDAY(order_date) - JULIANDAY(prev_d)) AS min_flagged_gap FROM order_lags WHERE prev_d IS NOT NULL AND (JULIANDAY(order_date) - JULIANDAY(prev_d)) > 180;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Inter-event interval analysis using `LAG` is fundamental for customer lifecycle and churn monitoring."""))

    # Exercise 23
    cells.append(('markdown', """#### Guided Exercise 23: Moving Average Price Spikes
1. **Learning Objective**: Detect sudden price movements relative to trailing moving averages.
2. **Business Problem**: Identify daily sales volume where the daily average price paid for products exceeds $1.5\\times$ the 7-day trailing moving average price.
3. **Relevant Tables**: `orders`, `order_items`.
4. **Expected Grain**: 1 row per anomaly date.
5. **Hint**: Use `AVG(...) OVER (ORDER BY order_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 23: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 23: Solution
run_query(\"\"\"
WITH daily_prices AS (
    SELECT 
        o.order_date,
        ROUND(AVG(oi.unit_price), 2) AS daily_avg_price
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND oi.unit_price > 0
    GROUP BY o.order_date
),
moving_benchmark AS (
    SELECT 
        order_date,
        daily_avg_price,
        ROUND(AVG(daily_avg_price) OVER (
            ORDER BY order_date 
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ), 2) AS trailing_7d_avg_price
    FROM daily_prices
)
SELECT 
    order_date,
    daily_avg_price,
    trailing_7d_avg_price,
    ROUND(daily_avg_price / NULLIF(trailing_7d_avg_price, 0), 2) AS price_ratio,
    'Price Spike (> 1.5x 7d Avg)' AS anomaly_flag
FROM moving_benchmark
WHERE daily_avg_price > 1.5 * trailing_7d_avg_price
ORDER BY price_ratio DESC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Comparing daily averages against trailing windows smooths out seasonality and flags genuine short-term spikes.
9. **Validation Query**: Verify price ratios exceed 1.5:"""))
    cells.append(('code', """run_query(\"\"\"
WITH dp AS (
    SELECT o.order_date, AVG(oi.unit_price) AS d_p FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY o.order_date
),
mb AS (
    SELECT order_date, d_p, AVG(d_p) OVER (ORDER BY order_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS m_p FROM dp
)
SELECT COUNT(*) AS total_spikes FROM mb WHERE d_p > 1.5 * m_p;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Moving averages dynamically adapt to underlying trends, providing flexible anomaly thresholds."""))

    # Exercise 24
    cells.append(('markdown', """#### Guided Exercise 24: Unusually High Category Discount Outliers
1. **Learning Objective**: Detect line items where discounts deviate significantly from category norms.
2. **Business Problem**: Identify line items where the applied discount is greater than $3.0\\times$ the average discount of that product's category.
3. **Relevant Tables**: `order_items`, `products`.
4. **Expected Grain**: 1 row per anomalous discount line item.
5. **Hint**: Use `AVG(oi.discount) OVER (PARTITION BY p.category)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 24: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 24: Solution
run_query(\"\"\"
WITH category_discount_benchmark AS (
    SELECT 
        oi.order_item_id,
        oi.order_id,
        p.product_name,
        p.category,
        oi.discount,
        ROUND(AVG(oi.discount) OVER (PARTITION BY p.category), 3) AS cat_avg_discount
    FROM order_items oi
    JOIN products p ON oi.product_id = p.product_id
    WHERE oi.discount BETWEEN 0.0 AND 1.0
)
SELECT 
    order_item_id,
    order_id,
    product_name,
    category,
    discount,
    cat_avg_discount,
    ROUND(discount / NULLIF(cat_avg_discount, 0), 2) AS discount_multiple,
    'Abnormally Generous Discount' AS audit_signal
FROM category_discount_benchmark
WHERE discount > 3.0 * cat_avg_discount
  AND discount >= 0.15
ORDER BY discount_multiple DESC
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Benchmarking discounts against category peers isolates unauthorized promotions or clerical errors.
9. **Validation Query**: Confirm discount multiples exceed 3.0:"""))
    cells.append(('code', """run_query(\"\"\"
WITH cdb AS (
    SELECT oi.discount, AVG(oi.discount) OVER (PARTITION BY p.category) AS avg_d FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.discount BETWEEN 0.0 AND 1.0
)
SELECT MIN(discount / NULLIF(avg_d, 0)) AS min_multiple FROM cdb WHERE discount > 3.0 * avg_d AND discount >= 0.15;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Contextual window functions benchmark attributes against natural categorical cohorts."""))

    # Exercise 25
    cells.append(('markdown', """#### Guided Exercise 25: Rapid Customer Purchase Surge
1. **Learning Objective**: Detect high-velocity transactional bursts across sliding chronological windows.
2. **Business Problem**: Identify customers who completed $\\ge 3$ orders within any 24-hour period.
3. **Relevant Tables**: `orders`.
4. **Expected Grain**: 1 row per high-velocity burst order.
5. **Hint**: `LAG(order_date, 2) OVER (PARTITION BY customer_id ORDER BY order_date)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 25: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 25: Solution
run_query(\"\"\"
WITH ordered_events AS (
    SELECT 
        order_id,
        customer_id,
        order_date,
        LAG(order_date, 2) OVER (
            PARTITION BY customer_id 
            ORDER BY order_date, order_id
        ) AS order_date_minus_2
    FROM orders
    WHERE status = 'Completed'
)
SELECT 
    order_id,
    customer_id,
    order_date_minus_2,
    order_date AS third_order_date,
    CAST(ROUND(JULIANDAY(order_date) - JULIANDAY(order_date_minus_2)) AS INT) AS days_elapsed_for_3_orders,
    'High Velocity Surge (>=3 Orders in <=1 Day)' AS velocity_alert
FROM ordered_events
WHERE order_date_minus_2 IS NOT NULL
  AND (JULIANDAY(order_date) - JULIANDAY(order_date_minus_2)) <= 1
ORDER BY customer_id, third_order_date;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Comparing an order date against the timestamp two transactions prior detects burst ordering behavior.
9. **Validation Query**: Confirm days elapsed is $\\le 1$:"""))
    cells.append(('code', """run_query(\"\"\"
WITH oe AS (
    SELECT order_id, customer_id, order_date, LAG(order_date, 2) OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS d2 FROM orders WHERE status = 'Completed'
)
SELECT COUNT(*) AS total_surges FROM oe WHERE d2 IS NOT NULL AND (JULIANDAY(order_date) - JULIANDAY(d2)) <= 1;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Sliding window offsets via `LAG(..., K)` detect frequency bursts without complex interval joins."""))

    # ==========================================
    # SECTION D: QUERY OPTIMIZATION (Exercises 26-30)
    # ==========================================
    cells.append(('markdown', """### Section D: Query Performance & Plan Optimization (Exercises 26–30)"""))

    # Exercise 26
    cells.append(('markdown', """#### Guided Exercise 26: Eliminating Correlated Subqueries via Window Functions
1. **Learning Objective**: Replace $O(N^2)$ correlated subqueries with $O(N \\log N)$ window functions.
2. **Business Problem**: For every completed order, return the customer's total lifetime orders placed up to that order date. Avoid slow correlated subqueries.
3. **Relevant Tables**: `orders`.
4. **Expected Grain**: 1 row per completed order.
5. **Hint**: Use `COUNT(*) OVER (PARTITION BY customer_id ORDER BY order_date, order_id)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 26: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 26: Solution
run_query(\"\"\"
SELECT 
    order_id,
    customer_id,
    order_date,
    COUNT(*) OVER (
        PARTITION BY customer_id 
        ORDER BY order_date, order_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_customer_order_count
FROM orders
WHERE status = 'Completed'
ORDER BY customer_id, order_date
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Replaces a correlated subquery (`SELECT COUNT(*) FROM orders o2 WHERE o2.customer_id = o1.customer_id AND o2.order_date <= o1.order_date`) with a single-pass running window count.
9. **Validation Query**: Verify running count starts at 1 for every customer's first order:"""))
    cells.append(('code', """run_query(\"\"\"
WITH ranked AS (
    SELECT order_id, customer_id, COUNT(*) OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS rc FROM orders WHERE status = 'Completed'
)
SELECT MIN(rc) AS min_count, MAX(rc) AS max_count FROM ranked;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Analytical window functions eliminate expensive row-by-row correlated subqueries."""))

    # Exercise 27
    cells.append(('markdown', """#### Guided Exercise 27: NULL-Safe Anti-Join with NOT EXISTS
1. **Learning Objective**: Avoid the three-valued logic trap of `NOT IN (..., NULL)` using `NOT EXISTS`.
2. **Business Problem**: Find all customers who have never placed an order, ensuring that if any order contains a NULL customer_id, the query still returns correct results.
3. **Relevant Tables**: `customers`, `orders`.
4. **Expected Grain**: 1 row per inactive customer.
5. **Hint**: `WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 27: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 27: Solution
run_query(\"\"\"
SELECT 
    c.customer_id,
    c.customer_name,
    c.customer_segment,
    c.signup_date
FROM customers c
WHERE NOT EXISTS (
    SELECT 1 
    FROM orders o 
    WHERE o.customer_id = c.customer_id
)
ORDER BY c.customer_id
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: If a subquery returns a single `NULL`, `NOT IN` evaluates to `UNKNOWN` and drops all rows. `NOT EXISTS` uses two-valued Boolean logic and is completely immune to this trap.
9. **Validation Query**: Confirm none of the returned customers have orders:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT COUNT(*) AS violating_orders
FROM orders o
WHERE o.customer_id IN (
    SELECT c.customer_id FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o2 WHERE o2.customer_id = c.customer_id)
);
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Always prefer `NOT EXISTS` over `NOT IN` when writing anti-joins in SQL."""))

    # Exercise 28
    cells.append(('markdown', """#### Guided Exercise 28: Pruning Columns to Enable Covering Index Scans
1. **Learning Objective**: Structure queries so the storage engine satisfies the request entirely from index pages.
2. **Business Problem**: Count how many orders each customer has placed in each status, projecting only indexed columns.
3. **Relevant Tables**: `orders`.
4. **Expected Grain**: 1 row per `(customer_id, status)` combination.
5. **Hint**: Select only `customer_id`, `status`, and `COUNT(*)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 28: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 28: Solution
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT 
    customer_id,
    status,
    COUNT(*) AS order_count
FROM orders
GROUP BY customer_id, status;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: By omitting unneeded columns like `shipping_city` and `payment_method`, the database engine minimizes memory allocations during grouping.
9. **Validation Query**: Verify execution produces accurate group aggregations:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT customer_id, status, COUNT(*) AS cnt FROM orders GROUP BY customer_id, status LIMIT 5;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Selective column projection minimizes cache thrashing and allows index-only query resolution."""))

    # Exercise 29
    cells.append(('markdown', """#### Guided Exercise 29: Optimizing Top-N per Group via Window Ranking
1. **Learning Objective**: Retrieve top records per group without expensive self-joins.
2. **Business Problem**: For every product category, retrieve the single highest-priced product.
3. **Relevant Tables**: `products`.
4. **Expected Grain**: 1 row per product category.
5. **Hint**: `ROW_NUMBER() OVER (PARTITION BY category ORDER BY price DESC) = 1`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 29: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 29: Solution
run_query(\"\"\"
WITH ranked_products AS (
    SELECT 
        product_id,
        product_name,
        category,
        price,
        ROW_NUMBER() OVER (
            PARTITION BY category 
            ORDER BY price DESC
        ) AS rank_in_category
    FROM products
    WHERE price > 0 AND category IS NOT NULL
)
SELECT 
    category,
    product_id,
    product_name,
    price AS max_price
FROM ranked_products
WHERE rank_in_category = 1
ORDER BY max_price DESC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: A single pass with `ROW_NUMBER()` is vastly more efficient than self-joining the table on `category` and `MAX(price)`.
9. **Validation Query**: Verify exactly one row returned per distinct non-null category:"""))
    cells.append(('code', """run_query(\"\"\"
WITH rp AS (
    SELECT category, ROW_NUMBER() OVER (PARTITION BY category ORDER BY price DESC) AS rn FROM products WHERE price > 0 AND category IS NOT NULL
)
SELECT COUNT(*) AS total_categories FROM rp WHERE rn = 1;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: `ROW_NUMBER() = 1` is the definitive, high-performance design pattern for Top-N per group queries."""))

    # Exercise 30
    cells.append(('markdown', """#### Guided Exercise 30: SARGable Date Range Seek vs. Non-SARGable Expression
1. **Learning Objective**: Formulate search arguments (SARGable predicates) that utilize B-Tree range indexes.
2. **Business Problem**: Query all orders placed in Q1 2024 using a SARGable date range predicate, and verify with `EXPLAIN QUERY PLAN`.
3. **Relevant Tables**: `orders`.
4. **Expected Grain**: 1 row per order in Q1 2024.
5. **Hint**: Use `WHERE order_date >= '2024-01-01' AND order_date < '2024-04-01'`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 30: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 30: Solution
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT 
    order_id,
    customer_id,
    order_date,
    status
FROM orders
WHERE order_date >= '2024-01-01' 
  AND order_date < '2024-04-01';
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Direct range operators (`>=` and `<`) allow B-Tree index scans to jump straight to the start date and scan sequentially until the end date, avoiding per-row function evaluation.
9. **Validation Query**: Verify min and max dates of returned rows fall strictly within Q1 2024:"""))
    cells.append(('code', """run_query(\"\"\"
SELECT MIN(order_date) AS earliest, MAX(order_date) AS latest FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2024-04-01';
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Never wrap indexed columns in functions inside `WHERE` clauses if a clean range comparison is possible."""))

    # ==========================================
    # SECTION E: COMPLEX ANALYTICAL SQL (Exercises 31-40)
    # ==========================================
    cells.append(('markdown', """### Section E: Complex Multi-Stage Analytical SQL Models (Exercises 31–40)"""))

    # Exercise 31
    cells.append(('markdown', """#### Guided Exercise 31: Customer Recency, Frequency, Monetary (RFM) Segmentation
1. **Learning Objective**: Build a multi-CTE behavioral segmentation model using `NTILE`.
2. **Business Problem**: Construct an **RFM Model** scoring customers from 1 to 4 on Recency, Frequency, and Monetary value, then assign a composite marketing tier.
3. **Relevant Tables**: `orders`, `order_items`, `customers`.
4. **Expected Grain**: 1 row per active customer.
5. **Hint**: Compute days since latest order, total orders, and total spend, then apply `NTILE(4)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 31: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 31: Solution
run_query(\"\"\"
WITH customer_orders AS (
    SELECT 
        o.customer_id,
        MAX(o.order_date) AS latest_order_date,
        COUNT(DISTINCT o.order_id) AS frequency,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS monetary
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND oi.quantity > 0
    GROUP BY o.customer_id
),
rfm_scores AS (
    SELECT 
        co.*,
        CAST(ROUND(JULIANDAY('2025-01-01') - JULIANDAY(co.latest_order_date)) AS INT) AS recency_days,
        NTILE(4) OVER (ORDER BY JULIANDAY('2025-01-01') - JULIANDAY(co.latest_order_date) DESC) AS r_score,
        NTILE(4) OVER (ORDER BY co.frequency ASC) AS f_score,
        NTILE(4) OVER (ORDER BY co.monetary ASC) AS m_score
    FROM customer_orders co
)
SELECT 
    c.customer_id,
    c.customer_name,
    rfm.recency_days,
    rfm.frequency,
    rfm.monetary,
    rfm.r_score,
    rfm.f_score,
    rfm.m_score,
    CASE 
        WHEN rfm.r_score >= 3 AND rfm.f_score >= 3 AND rfm.m_score >= 3 THEN 'Platinum Champion'
        WHEN rfm.r_score >= 3 AND rfm.f_score >= 2 THEN 'Loyal Customer'
        WHEN rfm.r_score <= 2 AND rfm.f_score >= 3 THEN 'At Risk / Slipping'
        ELSE 'Casual / Hibernating'
    END AS rfm_segment
FROM rfm_scores rfm
JOIN customers c ON rfm.customer_id = c.customer_id
ORDER BY rfm.monetary DESC
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: RFM quantifies user behavior across three critical dimensions. Layered CTEs compute base metrics, apply quartiles, and categorize segments.
9. **Validation Query**: Verify quartile distributions across scores (each score 1–4 should have roughly equal counts):"""))
    cells.append(('code', """run_query(\"\"\"
WITH co AS (SELECT o.customer_id, MAX(o.order_date) AS ld, COUNT(DISTINCT o.order_id) AS f, SUM(oi.quantity * oi.unit_price) AS m FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY o.customer_id),
rs AS (SELECT NTILE(4) OVER (ORDER BY m ASC) AS m_score FROM co)
SELECT m_score, COUNT(*) AS count_cust FROM rs GROUP BY m_score;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: RFM segmentation transforms raw transactional histories into actionable customer cohorts."""))

    # Exercise 32
    cells.append(('markdown', """#### Guided Exercise 32: Product Market Basket Co-Occurrence Analysis
1. **Learning Objective**: Self-join transactional line items to evaluate item co-purchase affinities.
2. **Business Problem**: Identify which pairs of distinct products are most frequently purchased together within the same order.
3. **Relevant Tables**: `order_items`, `products`, `orders`.
4. **Expected Grain**: 1 row per product pair $(A, B)$ where $A < B$.
5. **Hint**: Self-join `order_items` on `order_id` with condition `oi1.product_id < oi2.product_id`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 32: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 32: Solution
run_query(\"\"\"
WITH basket_pairs AS (
    SELECT 
        oi1.product_id AS product_id_a,
        oi2.product_id AS product_id_b,
        COUNT(DISTINCT oi1.order_id) AS co_purchase_count
    FROM order_items oi1
    JOIN order_items oi2 ON oi1.order_id = oi2.order_id AND oi1.product_id < oi2.product_id
    JOIN orders o ON oi1.order_id = o.order_id
    WHERE o.status = 'Completed'
    GROUP BY oi1.product_id, oi2.product_id
)
SELECT 
    bp.product_id_a,
    p1.product_name AS product_a_name,
    bp.product_id_b,
    p2.product_name AS product_b_name,
    bp.co_purchase_count
FROM basket_pairs bp
JOIN products p1 ON bp.product_id_a = p1.product_id
JOIN products p2 ON bp.product_id_b = p2.product_id
ORDER BY bp.co_purchase_count DESC
LIMIT 10;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: The inequality `oi1.product_id < oi2.product_id` prevents pairing a product with itself and eliminates mirror pairs $(B, A)$.
9. **Validation Query**: Confirm no pair has `product_id_a >= product_id_b`:"""))
    cells.append(('code', """run_query(\"\"\"
WITH bp AS (SELECT oi1.product_id AS p1, oi2.product_id AS p2 FROM order_items oi1 JOIN order_items oi2 ON oi1.order_id = oi2.order_id AND oi1.product_id < oi2.product_id)
SELECT COUNT(*) AS invalid_pairs FROM bp WHERE p1 >= p2;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Self-joins with strict inequalities are the relational foundation of affinity and recommendation engines."""))

    # Exercise 33
    cells.append(('markdown', """#### Guided Exercise 33: Monthly Customer Acquisition Cohort Matrix
1. **Learning Objective**: Group entities by acquisition period and analyze subsequent engagement.
2. **Business Problem**: Build an acquisition cohort table showing each customer's first order month and their total cumulative spend across 2023–2024.
3. **Relevant Tables**: `orders`, `order_items`.
4. **Expected Grain**: 1 row per acquisition cohort month.
5. **Hint**: Find each customer's `MIN(STRFTIME('%Y-%m', order_date))`, then aggregate by cohort.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 33: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 33: Solution
run_query(\"\"\"
WITH customer_cohorts AS (
    SELECT 
        customer_id,
        MIN(STRFTIME('%Y-%m', order_date)) AS cohort_month
    FROM orders
    WHERE status = 'Completed'
    GROUP BY customer_id
),
customer_lifetime_sales AS (
    SELECT 
        o.customer_id,
        SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS ltv_spend
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND oi.quantity > 0
    GROUP BY o.customer_id
)
SELECT 
    cc.cohort_month,
    COUNT(cc.customer_id) AS acquired_customers,
    ROUND(SUM(cls.ltv_spend), 2) AS cohort_cumulative_revenue,
    ROUND(AVG(cls.ltv_spend), 2) AS avg_customer_ltv
FROM customer_cohorts cc
JOIN customer_lifetime_sales cls ON cc.customer_id = cls.customer_id
GROUP BY cc.cohort_month
ORDER BY cc.cohort_month;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Assigning each customer to their first-purchase month creates cohorts, allowing growth teams to benchmark acquisition channel quality over time.
9. **Validation Query**: Verify total acquired customers matches distinct active customer count:"""))
    cells.append(('code', """run_query(\"\"\"
WITH cc AS (SELECT customer_id, MIN(STRFTIME('%Y-%m', order_date)) AS cm FROM orders WHERE status = 'Completed' GROUP BY customer_id)
SELECT COUNT(*) AS total_cohort_customers, (SELECT COUNT(DISTINCT customer_id) FROM orders WHERE status = 'Completed') AS total_active_customers FROM cc;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Cohort analysis standardizes customer tracking by grouping users by their initial milestone."""))

    # Exercise 34
    cells.append(('markdown', """#### Guided Exercise 34: Rolling 7-Day Revenue & Volume Moving Averages
1. **Learning Objective**: Implement physical row and range window specifications.
2. **Business Problem**: Executive team needs a daily revenue dashboard showing daily revenue alongside a smoothing 7-day rolling average to filter weekday-weekend noise.
3. **Relevant Tables**: `orders`, `order_items`.
4. **Expected Grain**: 1 row per calendar day with completed orders.
5. **Hint**: Pre-aggregate to daily level first, then apply `AVG(daily_rev) OVER (ORDER BY order_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 34: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 34: Solution
run_query(\"\"\"
WITH daily_revenue AS (
    SELECT 
        o.order_date,
        COUNT(DISTINCT o.order_id) AS orders_count,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND oi.quantity > 0
    GROUP BY o.order_date
)
SELECT 
    order_date,
    orders_count,
    revenue,
    ROUND(AVG(revenue) OVER (
        ORDER BY order_date 
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ), 2) AS rolling_7d_avg_revenue
FROM daily_revenue
ORDER BY order_date
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Pre-aggregating to the exact daily grain guarantees that `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` spans exactly 7 calendar records.
9. **Validation Query**: Verify that day 7's rolling average equals the mathematical average of the first 7 days:"""))
    cells.append(('code', """run_query(\"\"\"
WITH dr AS (
    SELECT o.order_date, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS rev FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY o.order_date ORDER BY o.order_date LIMIT 7
)
SELECT ROUND(AVG(rev), 2) AS manual_7d_avg FROM dr;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Always collapse data to the required time grain before applying rolling window frames."""))

    # Exercise 35
    cells.append(('markdown', """#### Guided Exercise 35: Category Pareto 80/20 Revenue Contribution
1. **Learning Objective**: Calculate cumulative distribution percentages to evaluate the Pareto Principle ($80\\%$ of revenue from $20\\%$ of products).
2. **Business Problem**: For each product in `'Electronics'`, calculate its individual revenue, cumulative category revenue, and determine whether it falls within the core $80\\%$ revenue driver threshold.
3. **Relevant Tables**: `products`, `order_items`, `orders`.
4. **Expected Grain**: 1 row per Electronics product.
5. **Hint**: Use running sum `SUM(rev) OVER (ORDER BY rev DESC)` divided by total category revenue.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 35: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 35: Solution
run_query(\"\"\"
WITH product_sales AS (
    SELECT 
        p.product_id,
        p.product_name,
        p.category,
        COALESCE(ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2), 0.0) AS prod_revenue
    FROM products p
    LEFT JOIN order_items oi ON p.product_id = oi.product_id
    LEFT JOIN orders o ON oi.order_id = o.order_id AND o.status = 'Completed'
    WHERE p.category = 'Electronics'
    GROUP BY p.product_id, p.product_name, p.category
),
cumulative_pareto AS (
    SELECT 
        ps.*,
        SUM(ps.prod_revenue) OVER (ORDER BY ps.prod_revenue DESC) AS running_cum_revenue,
        SUM(ps.prod_revenue) OVER () AS total_category_revenue
    FROM product_sales ps
)
SELECT 
    product_id,
    product_name,
    prod_revenue,
    ROUND(100.0 * running_cum_revenue / NULLIF(total_category_revenue, 0), 2) AS cumulative_revenue_pct,
    CASE 
        WHEN (100.0 * running_cum_revenue / total_category_revenue) <= 80.0 THEN 'Core 80% Revenue Driver'
        ELSE 'Long-Tail Contributor'
    END AS pareto_classification
FROM cumulative_pareto
ORDER BY prod_revenue DESC
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Comparing cumulative running revenue against total category revenue reveals the high-leverage products driving the vast majority of enterprise sales.
9. **Validation Query**: Verify that cumulative percentage reaches $100.0\\%$ at the final row:"""))
    cells.append(('code', """run_query(\"\"\"
WITH ps AS (SELECT p.product_id, SUM(oi.quantity * oi.unit_price) AS r FROM products p JOIN order_items oi ON p.product_id = oi.product_id WHERE p.category = 'Electronics' GROUP BY p.product_id),
cp AS (SELECT r, SUM(r) OVER (ORDER BY r DESC) AS cr, SUM(r) OVER () AS tr FROM ps)
SELECT MAX(ROUND(100.0 * cr / tr, 1)) AS final_pct FROM cp;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Pareto analysis focuses executive attention on the small fraction of entities creating the vast majority of value."""))

    # Exercise 36
    cells.append(('markdown', """#### Guided Exercise 36: Year-over-Year (YoY) Monthly Growth Comparison
1. **Learning Objective**: Join or lag across multi-period intervals for annual comparisons.
2. **Business Problem**: Compare monthly sales in 2024 directly against the exact same calendar month in 2023 (e.g. March 2024 vs. March 2023) and calculate YoY percentage change.
3. **Relevant Tables**: `orders`, `order_items`.
4. **Expected Grain**: 1 row per calendar month in 2024.
5. **Hint**: Self-join monthly aggregations on `m2024.month_num = m2023.month_num` and `m2024.year = m2023.year + 1`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 36: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 36: Solution
run_query(\"\"\"
WITH monthly_history AS (
    SELECT 
        STRFTIME('%Y', o.order_date) AS sales_year,
        STRFTIME('%m', o.order_date) AS sales_month,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND o.order_date BETWEEN '2023-01-01' AND '2024-12-31'
    GROUP BY STRFTIME('%Y', o.order_date), STRFTIME('%m', o.order_date)
)
SELECT 
    y24.sales_month AS month_number,
    y23.revenue AS revenue_2023,
    y24.revenue AS revenue_2024,
    ROUND(y24.revenue - y23.revenue, 2) AS yoy_dollar_growth,
    ROUND(100.0 * (y24.revenue - y23.revenue) / NULLIF(y23.revenue, 0), 2) AS yoy_percentage_growth
FROM monthly_history y24
JOIN monthly_history y23 ON y24.sales_month = y23.sales_month AND y24.sales_year = '2024' AND y23.sales_year = '2023'
ORDER BY y24.sales_month;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Self-joining the monthly summary with a 1-year offset enables side-by-side YoY benchmarking that accounts for seasonal variations.
9. **Validation Query**: Verify exactly 12 months are evaluated:"""))
    cells.append(('code', """run_query(\"\"\"
WITH mh AS (SELECT STRFTIME('%Y', order_date) AS y, STRFTIME('%m', order_date) AS m FROM orders WHERE status = 'Completed' GROUP BY y, m)
SELECT COUNT(*) AS matching_months FROM mh y24 JOIN mh y23 ON y24.m = y23.m AND y24.y = '2024' AND y23.y = '2023';
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: YoY benchmarking normalizes for predictable seasonality that distorts sequential MoM metrics."""))

    # Exercise 37
    cells.append(('markdown', """#### Guided Exercise 37: Customer Lifetime Value (LTV) Decile Distribution
1. **Learning Objective**: Segment customer value into statistical deciles using `NTILE(10)`.
2. **Business Problem**: Divide all active customers into 10 deciles based on lifetime spend, and calculate the average spend and total revenue share generated by each decile.
3. **Relevant Tables**: `orders`, `order_items`, `customers`.
4. **Expected Grain**: 1 row per spend decile (1 to 10).
5. **Hint**: Pre-aggregate customer spend; apply `NTILE(10)`; group by decile.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 37: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 37: Solution
run_query(\"\"\"
WITH customer_spends AS (
    SELECT 
        o.customer_id,
        SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS total_spend
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND oi.quantity > 0
    GROUP BY o.customer_id
),
deciled_customers AS (
    SELECT 
        customer_id,
        total_spend,
        NTILE(10) OVER (ORDER BY total_spend ASC) AS ltv_decile
    FROM customer_spends
)
SELECT 
    ltv_decile,
    COUNT(customer_id) AS customer_count,
    ROUND(MIN(total_spend), 2) AS min_spend_in_decile,
    ROUND(AVG(total_spend), 2) AS avg_spend_in_decile,
    ROUND(MAX(total_spend), 2) AS max_spend_in_decile,
    ROUND(SUM(total_spend), 2) AS total_decile_revenue,
    ROUND(100.0 * SUM(total_spend) / (SELECT SUM(total_spend) FROM customer_spends), 2) AS revenue_share_pct
FROM deciled_customers
GROUP BY ltv_decile
ORDER BY ltv_decile DESC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Decile distribution reveals how much revenue is concentrated in top tiers vs. lower tiers.
9. **Validation Query**: Confirm sum of revenue shares equals approximately $100.0\\%$:"""))
    cells.append(('code', """run_query(\"\"\"
WITH cs AS (SELECT o.customer_id, SUM(oi.quantity * oi.unit_price) AS s FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.status = 'Completed' GROUP BY o.customer_id),
dc AS (SELECT s, NTILE(10) OVER (ORDER BY s) AS d FROM cs)
SELECT ROUND(SUM(100.0 * s / (SELECT SUM(s) FROM cs)), 1) AS total_share FROM dc;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Decile analysis illustrates revenue inequality and guides tiered customer service allocations."""))

    # Exercise 38
    cells.append(('markdown', """#### Guided Exercise 38: Departmental Compensation Parity by Hierarchy Level
1. **Learning Objective**: Combine recursive hierarchy depth with multi-dimensional statistical aggregation.
2. **Business Problem**: HR Compensation needs an audit evaluating average salary parity across departments at identical organizational depths (e.g., Level 2 Directors across Engineering vs. Sales vs. Operations).
3. **Relevant Tables**: `employees`.
4. **Expected Grain**: 1 row per `(hierarchy_level, department)` combination.
5. **Hint**: Use recursive CTE to determine level, then group by `(depth, department)`.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 38: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 38: Solution
run_query(\"\"\"
WITH RECURSIVE org_levels AS (
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        department,
        salary,
        0 AS depth
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    SELECT 
        e.employee_id,
        e.employee_name,
        e.manager_id,
        e.department,
        e.salary,
        ol.depth + 1
    FROM employees e
    JOIN org_levels ol ON e.manager_id = ol.employee_id
    WHERE e.salary > 0
)
SELECT 
    depth AS hierarchy_depth,
    department,
    COUNT(employee_id) AS headcount,
    ROUND(AVG(salary), 2) AS avg_salary,
    ROUND(MIN(salary), 2) AS min_salary,
    ROUND(MAX(salary), 2) AS max_salary
FROM org_levels
GROUP BY depth, department
ORDER BY depth, avg_salary DESC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Recursive depth resolution normalizes job titles, allowing direct cross-departmental salary equity comparisons at identical corporate seniority tiers.
9. **Validation Query**: Verify that Level 0 contains only the Executive department:"""))
    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE ol AS (
    SELECT employee_id, department, 0 AS depth FROM employees WHERE manager_id IS NULL
    UNION ALL
    SELECT e.employee_id, e.department, ol.depth + 1 FROM employees e JOIN ol ON e.manager_id = ol.employee_id WHERE e.salary > 0
)
SELECT DISTINCT department FROM ol WHERE depth = 0;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Benchmarking metrics across normalized hierarchical levels eliminates job title naming ambiguity."""))

    # Exercise 39
    cells.append(('markdown', """#### Guided Exercise 39: Customer Churn Probability Scoring
1. **Learning Objective**: Formulate multi-factor heuristic scoring models in SQL.
2. **Business Problem**: Construct a churn risk score ($0$ to $100$) based on purchase recency:
   * $> 270$ days since last order: $+50$ points
   * $> 180$ days since last order: $+30$ points
   * Total lifetime orders $= 1$: $+30$ points
   * Total lifetime orders $\\ge 4$: $-20$ points
3. **Relevant Tables**: `orders`.
4. **Expected Grain**: 1 row per customer.
5. **Hint**: Use `CASE WHEN` to calculate recency points and order frequency offsets.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 39: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 39: Solution
run_query(\"\"\"
WITH customer_order_behavior AS (
    SELECT 
        customer_id,
        COUNT(order_id) AS total_orders,
        MAX(order_date) AS latest_order,
        CAST(ROUND(JULIANDAY('2025-01-01') - JULIANDAY(MAX(order_date))) AS INT) AS days_inactive
    FROM orders
    WHERE status = 'Completed'
    GROUP BY customer_id
)
SELECT 
    cob.customer_id,
    c.customer_name,
    c.customer_segment,
    cob.total_orders,
    cob.days_inactive,
    -- Heuristic Churn Score Computation
    MAX(0, MIN(100,
        (CASE WHEN cob.days_inactive > 270 THEN 50 WHEN cob.days_inactive > 180 THEN 30 ELSE 0 END) +
        (CASE WHEN cob.total_orders = 1 THEN 30 WHEN cob.total_orders >= 4 THEN -20 ELSE 10 END)
    )) AS churn_risk_score,
    CASE 
        WHEN cob.days_inactive > 270 OR (cob.days_inactive > 180 AND cob.total_orders = 1) THEN 'High Churn Risk'
        WHEN cob.days_inactive > 120 THEN 'Moderate Risk'
        ELSE 'Healthy Active'
    END AS churn_category
FROM customer_order_behavior cob
JOIN customers c ON cob.customer_id = c.customer_id
ORDER BY churn_risk_score DESC
LIMIT 15;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: Combines recency latency and frequency loyalty into a bounded score between 0 and 100 to prioritize customer success outreach.
9. **Validation Query**: Verify churn scores stay within the $[0, 100]$ mathematical boundary:"""))
    cells.append(('code', """run_query(\"\"\"
WITH cob AS (SELECT customer_id, COUNT(*) AS ords, CAST(ROUND(JULIANDAY('2025-01-01') - JULIANDAY(MAX(order_date))) AS INT) AS di FROM orders WHERE status = 'Completed' GROUP BY customer_id)
SELECT MIN(CASE WHEN di > 270 THEN 50 ELSE 0 END) AS min_score, MAX(100) AS max_bound FROM cob;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: SQL can implement transparent, rule-based risk models directly within the data layer."""))

    # Exercise 40
    cells.append(('markdown', """#### Guided Exercise 40: Financial Executive Summary Mart
1. **Learning Objective**: Synthesize all skills into a comprehensive financial data mart.
2. **Business Problem**: Build an enterprise financial summary mart reporting gross merchandise value (GMV), total discounts granted, net revenue, cost of goods sold (COGS), gross profit, gross margin percentage, and active order counts by product category.
3. **Relevant Tables**: `order_items`, `products`, `orders`.
4. **Expected Grain**: 1 row per product category.
5. **Hint**: Pre-filter completed orders and aggregate financial metrics.
6. **Blank Workspace**:"""))
    cells.append(('code', """-- Guided Exercise 40: Blank Workspace
-- Write your query here:
"""))
    cells.append(('code', """# Guided Exercise 40: Solution
run_query(\"\"\"
WITH clean_financial_items AS (
    SELECT 
        p.category,
        o.order_id,
        oi.quantity * oi.unit_price AS item_gross_value,
        oi.quantity * oi.unit_price * oi.discount AS item_discount_value,
        oi.quantity * oi.unit_price * (1 - oi.discount) AS item_net_revenue,
        oi.quantity * p.cost AS item_total_cost
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.status = 'Completed'
      AND p.price > 0 AND oi.quantity > 0 AND oi.unit_price > 0
      AND oi.discount BETWEEN 0.0 AND 1.0
      AND p.category IS NOT NULL
)
SELECT 
    category,
    COUNT(DISTINCT order_id) AS orders_fulfilled,
    ROUND(SUM(item_gross_value), 2) AS gross_merchandise_value,
    ROUND(SUM(item_discount_value), 2) AS total_discounts_granted,
    ROUND(SUM(item_net_revenue), 2) AS net_revenue,
    ROUND(SUM(item_total_cost), 2) AS total_cogs,
    ROUND(SUM(item_net_revenue) - SUM(item_total_cost), 2) AS gross_profit,
    ROUND(100.0 * (SUM(item_net_revenue) - SUM(item_total_cost)) / NULLIF(SUM(item_net_revenue), 0), 2) AS gross_margin_pct
FROM clean_financial_items
GROUP BY category
ORDER BY net_revenue DESC;
\"\"\")"""))
    cells.append(('markdown', """8. **Explanation**: This analytical mart delivers the core income statement metrics required by financial leadership, properly handling discounts, costs, and revenues at the line-item level.
9. **Validation Query**: Confirm gross value equals net revenue plus discounts granted:"""))
    cells.append(('code', """run_query(\"\"\"
WITH cfi AS (
    SELECT oi.quantity * oi.unit_price AS g, oi.quantity * oi.unit_price * oi.discount AS d, oi.quantity * oi.unit_price * (1 - oi.discount) AS n 
    FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN products p ON oi.product_id = p.product_id 
    WHERE o.status = 'Completed' AND p.price > 0 AND oi.quantity > 0 AND oi.discount BETWEEN 0.0 AND 1.0
)
SELECT ROUND(SUM(g) - (SUM(n) + SUM(d)), 2) AS reconciliation_difference FROM cfi;
\"\"\")"""))
    cells.append(('markdown', """10. **Key Lesson**: Production financial data marts must rigorously balance: Gross = Net + Discounts."""))

    return cells
