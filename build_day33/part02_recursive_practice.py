"""
part02_recursive_practice.py
Section 15: Recursive CTE Practice (10 Exercises)
Each exercise includes:
- Problem Description
- Hint
- Blank SQL Cell
- Complete Solution (run_query)
- Explanation
"""

def get_cells():
    cells = []

    cells.append(('markdown', """---

## 15. Recursive CTE Practice Lab (10 Hands-On Exercises)

Reinforce your mental model of anchor members, recursive iteration, and termination conditions with these 10 exercises. Each problem challenges you to solve a distinct analytical pattern.

---

### Exercise 1: Number Sequence with Parity & Cumulative Sum
**Problem**: Using a recursive CTE, generate an integer sequence from 1 to 25. For each number, output its parity (`'Even'` or `'Odd'`), its square, and calculate the running cumulative sum of numbers up to that row ($S_n = \\frac{n(n+1)}{2}$).  
**Hint**: The anchor is 1. Calculate cumulative sum either using the arithmetic formula or a window function `SUM(n) OVER (ORDER BY n)`.  
**Expected Grain**: 1 row per integer $n$."""))

    cells.append(('code', """-- Exercise 1: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 1: Solution
run_query(\"\"\"
WITH RECURSIVE num_seq AS (
    SELECT 1 AS n
    UNION ALL
    SELECT n + 1
    FROM num_seq
    WHERE n < 25
)
SELECT 
    n,
    CASE WHEN n % 2 = 0 THEN 'Even' ELSE 'Odd' END AS parity,
    n * n AS square,
    SUM(n) OVER (ORDER BY n) AS running_cumulative_sum
FROM num_seq;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: The anchor initializes `n = 1`. The recursive member adds 1 to `n` on each iteration until `n = 25`. An analytical window function `SUM(n) OVER (ORDER BY n)` evaluates the running cumulative sum across the sequence.

---

### Exercise 2: Date Sequence for Month of January 2024
**Problem**: Generate all 31 calendar dates for January 2024 (`'2024-01-01'` through `'2024-01-31'`). Include the ISO day name, day of year integer, and whether the date falls on a weekend.  
**Hint**: Use `DATE(cal_date, '+1 day')` with termination condition `cal_date < DATE('2024-01-31')`.  
**Expected Grain**: 1 row per calendar day."""))

    cells.append(('code', """-- Exercise 2: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 2: Solution
run_query(\"\"\"
WITH RECURSIVE jan_calendar AS (
    SELECT DATE('2024-01-01') AS cal_date
    UNION ALL
    SELECT DATE(cal_date, '+1 day')
    FROM jan_calendar
    WHERE cal_date < DATE('2024-01-31')
)
SELECT 
    cal_date,
    STRFTIME('%d', cal_date) AS day_of_month,
    CASE STRFTIME('%w', cal_date)
        WHEN '0' THEN 'Sunday'
        WHEN '1' THEN 'Monday'
        WHEN '2' THEN 'Tuesday'
        WHEN '3' THEN 'Wednesday'
        WHEN '4' THEN 'Thursday'
        WHEN '5' THEN 'Friday'
        ELSE 'Saturday'
    END AS day_name,
    CASE WHEN STRFTIME('%w', cal_date) IN ('0', '6') THEN 1 ELSE 0 END AS is_weekend
FROM jan_calendar;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: The anchor seeds with New Year's Day. SQLite's `DATE(cal_date, '+1 day')` safely increments the calendar, and `STRFTIME('%w', ...)` maps days of the week (0=Sunday, 6=Saturday).

---

### Exercise 3: Generate Monthly Financial Reporting Periods
**Problem**: Using a recursive CTE, generate the first day of each of the 12 calendar months for the fiscal year 2024 (`'2024-01-01'` to `'2024-12-01'`). Output the month number, month abbreviation, and quarter (`'Q1'`, `'Q2'`, `'Q3'`, `'Q4'`).  
**Hint**: Use `DATE(month_start, '+1 month')` with `month_start < DATE('2024-12-01')`.  
**Expected Grain**: 1 row per calendar month."""))

    cells.append(('code', """-- Exercise 3: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 3: Solution
run_query(\"\"\"
WITH RECURSIVE monthly_periods AS (
    SELECT DATE('2024-01-01') AS month_start
    UNION ALL
    SELECT DATE(month_start, '+1 month')
    FROM monthly_periods
    WHERE month_start < DATE('2024-12-01')
)
SELECT 
    month_start,
    STRFTIME('%m', month_start) AS month_num,
    CASE STRFTIME('%m', month_start)
        WHEN '01' THEN 'Jan' WHEN '02' THEN 'Feb' WHEN '03' THEN 'Mar'
        WHEN '04' THEN 'Apr' WHEN '05' THEN 'May' WHEN '06' THEN 'Jun'
        WHEN '07' THEN 'Jul' WHEN '08' THEN 'Aug' WHEN '09' THEN 'Sep'
        WHEN '10' THEN 'Oct' WHEN '11' THEN 'Nov' ELSE 'Dec'
    END AS month_abbr,
    'Q' || (((CAST(STRFTIME('%m', month_start) AS INT) - 1) / 3) + 1) AS fiscal_quarter
FROM monthly_periods;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: SQLite's date modifier `'+1 month'` increments month by month. The formula `((month - 1) / 3) + 1` mathematically groups 12 months into four quarterly cohorts.

---

### Exercise 4: Filter Subtree Hierarchy (Engineering Org Under VP Bob Smith)
**Problem**: Write a recursive CTE that extracts the complete subtree of all employees reporting directly or indirectly into the VP of Engineering, **Bob Smith** (`employee_id = 2`). Exclude any employee with negative salary.  
**Hint**: The anchor member filters `employee_id = 2`. The recursive member joins `employees.manager_id = previous.employee_id`.  
**Expected Grain**: 1 row per engineering employee in Bob Smith's division."""))

    cells.append(('code', """-- Exercise 4: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 4: Solution
run_query(\"\"\"
WITH RECURSIVE eng_hierarchy AS (
    -- Anchor: Seed with VP Bob Smith
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        department,
        salary,
        0 AS sub_level,
        CAST(employee_name AS TEXT) AS chain
    FROM employees
    WHERE employee_id = 2

    UNION ALL

    -- Recursive: Find subordinates
    SELECT 
        e.employee_id,
        e.employee_name,
        e.manager_id,
        e.department,
        e.salary,
        eh.sub_level + 1,
        eh.chain || ' -> ' || e.employee_name
    FROM employees e
    JOIN eng_hierarchy eh ON e.manager_id = eh.employee_id
    WHERE e.salary > 0
)
SELECT 
    employee_id,
    employee_name,
    sub_level,
    chain,
    salary
FROM eng_hierarchy
ORDER BY sub_level, employee_name;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: Rather than anchoring at the CEO root, anchoring at `employee_id = 2` isolates the Engineering branch. All recursive steps naturally restrict themselves to Bob Smith's direct and indirect reports.

---

### Exercise 5: Calculate Direct Reports and Hierarchy Depth
**Problem**: For every employee in the company who has a valid salary and manager chain from the CEO, calculate their organizational depth from the CEO, and join an aggregate count showing how many **direct reports** report immediately to them.  
**Hint**: Use a recursive CTE to find depth from CEO, and a separate `LEFT JOIN` to an aggregated direct reports CTE.  
**Expected Grain**: 1 row per valid employee."""))

    cells.append(('code', """-- Exercise 5: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 5: Solution
run_query(\"\"\"
WITH RECURSIVE emp_depth AS (
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        department,
        0 AS depth
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    SELECT 
        e.employee_id,
        e.employee_name,
        e.manager_id,
        e.department,
        ed.depth + 1
    FROM employees e
    JOIN emp_depth ed ON e.manager_id = ed.employee_id
    WHERE e.salary > 0
),
direct_report_counts AS (
    SELECT 
        manager_id,
        COUNT(*) AS direct_reports
    FROM employees
    WHERE manager_id IS NOT NULL AND salary > 0
    GROUP BY manager_id
)
SELECT 
    ed.employee_id,
    ed.employee_name,
    ed.department,
    ed.depth,
    COALESCE(drc.direct_reports, 0) AS direct_reports
FROM emp_depth ed
LEFT JOIN direct_report_counts drc ON ed.employee_id = drc.manager_id
ORDER BY ed.depth, direct_reports DESC, ed.employee_name;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: The recursive CTE computes depth from top-down. Joining with a pre-aggregated subquery gives the exact number of direct subordinates without duplicating rows.

---

### Exercise 6: Bottom-Up Manager Chain (From IC to CEO)
**Problem**: Trace the management chain **bottom-up**, starting from an individual contributor, **Uma Thurman** (`employee_id = 21`), and traversing upward through her managers until reaching the CEO.  
**Hint**: The anchor selects `employee_id = 21`. The recursive member joins `employees.employee_id = previous.manager_id`!  
**Expected Grain**: 1 row per supervisor in Uma's reporting line."""))

    cells.append(('code', """-- Exercise 6: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 6: Solution
run_query(\"\"\"
WITH RECURSIVE upward_chain AS (
    -- Anchor: Individual Contributor Uma Thurman
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        department,
        salary,
        1 AS step_up
    FROM employees
    WHERE employee_id = 21

    UNION ALL

    -- Recursive: Hop upward to manager
    SELECT 
        mgr.employee_id,
        mgr.employee_name,
        mgr.manager_id,
        mgr.department,
        mgr.salary,
        uc.step_up + 1
    FROM employees mgr
    JOIN upward_chain uc ON mgr.employee_id = uc.manager_id
)
SELECT 
    step_up,
    employee_id,
    employee_name,
    department,
    salary
FROM upward_chain
ORDER BY step_up;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: Bottom-up traversal reverses the join key: `mgr.employee_id = uc.manager_id`. It walks upwards from worker to manager, to director, to VP, to CEO, stopping automatically when `manager_id IS NULL`.

---

### Exercise 7: Category Subtree for 'Electronics'
**Problem**: Retrieve all descendant product categories nested beneath the root category `'Electronics'` (`category_id = 1`). Include their category level relative to Electronics.  
**Hint**: Anchor at `category_id = 1`. Recursive step joins `categories.parent_category_id = cte.category_id`.  
**Expected Grain**: 1 row per category in the Electronics taxonomy."""))

    cells.append(('code', """-- Exercise 7: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 7: Solution
run_query(\"\"\"
WITH RECURSIVE electronics_subcategories AS (
    SELECT 
        category_id,
        category_name,
        parent_category_id,
        0 AS rel_level
    FROM categories
    WHERE category_id = 1

    UNION ALL

    SELECT 
        c.category_id,
        c.category_name,
        c.parent_category_id,
        es.rel_level + 1
    FROM categories c
    JOIN electronics_subcategories es ON c.parent_category_id = es.category_id
)
SELECT 
    category_id,
    category_name,
    parent_category_id,
    rel_level
FROM electronics_subcategories
ORDER BY rel_level, category_name;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: Anchoring at `category_id = 1` limits traversal to the Electronics subtree, retrieving Computers, Audio, Laptops, Earbuds, and all intermediate layers.

---

### Exercise 8: Formatted Tree Indentation for Category Taxonomy
**Problem**: Format the product category hierarchy as a visual tree structure, prepending indentation hashes/dashes (e.g. `'-- '` or `'|-- '`) corresponding to the depth of each category.  
**Hint**: In the recursive member, construct the visual label using string concatenation or `SUBSTR('                  ', 1, depth * 4)`.  
**Expected Grain**: 1 row per valid category."""))

    cells.append(('code', """-- Exercise 8: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 8: Solution
run_query(\"\"\"
WITH RECURSIVE visual_tree AS (
    SELECT 
        category_id,
        category_name,
        parent_category_id,
        0 AS depth,
        category_name AS visual_node
    FROM categories
    WHERE parent_category_id IS NULL

    UNION ALL

    SELECT 
        c.category_id,
        c.category_name,
        c.parent_category_id,
        vt.depth + 1,
        CASE vt.depth + 1
            WHEN 1 THEN '|-- ' || c.category_name
            WHEN 2 THEN '|   |-- ' || c.category_name
            WHEN 3 THEN '|   |   |-- ' || c.category_name
            ELSE '|   |   |   |-- ' || c.category_name
        END
    FROM categories c
    JOIN visual_tree vt ON c.parent_category_id = vt.category_id
)
SELECT 
    category_id,
    depth,
    visual_node
FROM visual_tree
ORDER BY category_id
LIMIT 20;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: By appending indentation symbols proportional to `depth + 1`, we transform relational records into a human-readable visual folder tree.

---

### Exercise 9: Map Leaf Categories to Top-Level Roots
**Problem**: For every subcategory in `categories` (any category that has a `parent_category_id`), identify the ultimate top-level root category name it belongs to. Exclude orphan categories whose lineage does not reach a true root.  
**Hint**: Run a top-down recursive CTE carrying `root_category_id` and `root_category_name` across all iterations.  
**Expected Grain**: 1 row per non-root category."""))

    cells.append(('code', """-- Exercise 9: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 9: Solution
run_query(\"\"\"
WITH RECURSIVE category_roots AS (
    -- Anchor: Root categories
    SELECT 
        category_id AS current_id,
        category_name AS current_name,
        category_id AS root_id,
        category_name AS root_name,
        0 AS depth
    FROM categories
    WHERE parent_category_id IS NULL

    UNION ALL

    -- Recursive: Propagate root identity down
    SELECT 
        child.category_id,
        child.category_name,
        cr.root_id,
        cr.root_name,
        cr.depth + 1
    FROM categories child
    JOIN category_roots cr ON child.parent_category_id = cr.current_id
)
SELECT 
    current_id AS category_id,
    current_name AS category_name,
    depth,
    root_id,
    root_name
FROM category_roots
WHERE depth > 0
ORDER BY root_name, depth, category_name
LIMIT 20;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: The anchor initializes `root_id` and `root_name`. The recursive step passes `cr.root_id` and `cr.root_name` downward unchanged while updating `current_id`. Filtering `depth > 0` returns all child categories mapped to their ancestor.

---

### Exercise 10: Hierarchy Depth Distribution & Max Depth
**Problem**: Calculate the maximum depth of the category taxonomy, and return a distribution table showing how many categories exist at each depth level along with a comma-separated preview of category names.  
**Hint**: Group the recursive category CTE by `depth` and use `GROUP_CONCAT(category_name, ', ')`.  
**Expected Grain**: 1 row per depth level."""))

    cells.append(('code', """-- Exercise 10: Blank Workspace
-- Write your recursive query here:
"""))

    cells.append(('code', """# Exercise 10: Solution
run_query(\"\"\"
WITH RECURSIVE category_levels AS (
    SELECT 
        category_id,
        category_name,
        0 AS depth
    FROM categories
    WHERE parent_category_id IS NULL

    UNION ALL

    SELECT 
        c.category_id,
        c.category_name,
        cl.depth + 1
    FROM categories c
    JOIN category_levels cl ON c.parent_category_id = cl.category_id
)
SELECT 
    depth,
    COUNT(category_id) AS category_count,
    GROUP_CONCAT(category_name, ', ') AS sample_categories
FROM category_levels
GROUP BY depth
ORDER BY depth;
\"\"\")"""))

    cells.append(('markdown', """**Explanation**: Aggregating the recursive CTE by `depth` summarizes tree geometry. `GROUP_CONCAT` samples the nodes present at each taxonomic tier."""))

    return cells
