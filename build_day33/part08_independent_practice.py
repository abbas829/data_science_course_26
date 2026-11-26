"""
part08_independent_practice.py
Section 45: Independent Practice (40 Problems + Solutions Later)
- Section A: Recursive SQL (10 problems: 1-10)
- Section B: Data Quality (10 problems: 11-20)
- Section C: Anomaly Detection (5 problems: 21-25)
- Section D: Query Optimization (5 problems: 26-30)
- Section E: Real-World SQL (10 problems: 31-40)

Followed by the Complete Solutions Section for all 40 problems.
"""

def get_cells():
    cells = []

    cells.append(('markdown', """---

## 45. Independent Practice Lab: 40 Advanced Analytical Challenges

Test your mastery independently. The 40 challenges below present real-world enterprise scenarios without immediate solutions. Write your SQL queries in the designated blank workspaces.

**Complete reference solutions and explanations are provided in the Solutions Appendix immediately following this section.**

### Section Breakdown:
* **Section A**: Recursive SQL & Graph Traversal (Problems 1–10)
* **Section B**: Data Quality Engineering & Validation (Problems 11–20)
* **Section C**: Statistical & Anomaly Detection (Problems 21–25)
* **Section D**: Performance Tuning & Optimization (Problems 26–30)
* **Section E**: Production Analytical Case Problems (Problems 31–40)"""))

    # Problems 1 to 10: Recursive SQL
    cells.append(('markdown', """### Section A: Recursive SQL & Graph Traversal (Problems 1–10)

1. **Problem 1 (Power of 2 Sequence)**: Generate powers of 2 from $2^0 = 1$ to $2^{16} = 65,536$ using a recursive CTE.
2. **Problem 2 (Business Days Calendar)**: Generate all dates in Q1 2024 (`'2024-01-01'` to `'2024-03-31'`) excluding weekends (`STRFTIME('%w') NOT IN ('0', '6')`).
3. **Problem 3 (Hierarchy Level 2 Subordinates)**: Retrieve only employees who are exactly 2 levels below the CEO (Level 2 Directors).
4. **Problem 4 (Manager Tree Depth Check)**: Calculate the maximum depth in the employee hierarchy and the employee at that level.
5. **Problem 5 (Full Category Breadcrumb for SmartPhone Prime X)**: Retrieve the full taxonomy path (`Electronics > Mobile Devices > Smartphones`) for product ID 2.
6. **Problem 6 (Subordinate Headcount Rollup)**: For every manager, compute how many total downstream employees exist under them.
7. **Problem 7 (Ancestry Path String for Employees)**: Generate a colon-separated path string (`Alice Vance:Bob Smith:Frank Miller`) for all staff.
8. **Problem 8 (Count Categories per Level)**: Find the number of categories at each depth in the category tree.
9. **Problem 9 (Top-Down Filtered Search)**: Find all categories under `'Home & Kitchen'` (`category_id = 2`) that contain the word `'Sets'` or `'Chairs'`.
10. **Problem 10 (Fibonacci Sequence)**: Generate the first 15 Fibonacci numbers ($0, 1, 1, 2, 3, 5, 8, 13, \\dots$) using a recursive CTE."""))

    cells.append(('code', """-- Independent Practice: Section A Blank Workspace
-- Test your queries for Problems 1-10 here:
"""))

    # Problems 11 to 20: Data Quality
    cells.append(('markdown', """### Section B: Data Quality Engineering & Validation (Problems 11–20)

11. **Problem 11 (Duplicate Order Items)**: Detect if any `(order_id, product_id)` pair appears more than once in `order_items`.
12. **Problem 12 (Invalid Discounts)**: Find all line items where `discount < 0` or `discount > 1.0`.
13. **Problem 13 (Missing Customer Cities)**: List all customers whose `city` is NULL, along with their registration date and segment.
14. **Problem 14 (Orphan Order Items to Orders)**: Find all order items where `order_id` does not exist in `orders`.
15. **Problem 15 (Orphan Order Items to Products)**: Find all order items where `product_id` does not exist in `products`.
16. **Problem 16 (Negative Prices & Costs)**: Identify products where `price < 0` or `cost < 0`.
17. **Problem 17 (Casing Inconsistencies)**: Identify customers registered in `'New York'` or `'new york'` or `'NEW YORK'`.
18. **Problem 18 (Future Order Dates)**: Detect orders with dates occurring after `'2025-01-01'`.
19. **Problem 19 (Unassigned Categories)**: Identify products where `category` is NULL.
20. **Problem 20 (Negative Salaries)**: Audit the `employees` table for any records with negative or zero salary."""))

    cells.append(('code', """-- Independent Practice: Section B Blank Workspace
-- Test your queries for Problems 11-20 here:
"""))

    # Problems 21 to 25: Anomaly Detection
    cells.append(('markdown', """### Section C: Statistical & Anomaly Detection (Problems 21–25)

21. **Problem 21 (Extreme Single-Order Spends)**: Find completed orders with total value $> \\$3,000$.
22. **Problem 22 (Abnormal Category Price Variance)**: Find products priced $> 3.0\\times$ the category median/average price.
23. **Problem 23 (Day-over-Day Sales Crash)**: Identify days where completed revenue dropped by $> 50\\%$ compared to the previous day.
24. **Problem 24 (Customer Purchase Surge)**: Find customers who made $\\ge 4$ completed orders within any 7-day period.
25. **Problem 25 (Zero-Item Completed Orders)**: Detect completed orders with zero associated line items."""))

    cells.append(('code', """-- Independent Practice: Section C Blank Workspace
-- Test your queries for Problems 21-25 here:
"""))

    # Problems 26 to 30: Query Optimization
    cells.append(('markdown', """### Section D: Performance Tuning & Optimization (Problems 26–30)

26. **Problem 26 (Filter Before Join)**: Refactor an order items query to filter for completed orders before joining.
27. **Problem 27 (Replace Subquery with Window Function)**: Find each customer's latest order using `ROW_NUMBER()` instead of a correlated subquery.
28. **Problem 28 (SARGable Date Filter)**: Query all orders from 2024 using range bounds instead of `STRFTIME()`.
29. **Problem 29 (Covering Index Verification)**: Use `EXPLAIN QUERY PLAN` to verify whether querying `customer_id` from `orders` utilizes an index.
30. **Problem 30 (De-duplicate with Group By)**: Refactor a query that uses `DISTINCT` into a query that enforces grain through aggregation."""))

    cells.append(('code', """-- Independent Practice: Section D Blank Workspace
-- Test your queries for Problems 26-30 here:
"""))

    # Problems 31 to 40: Real-World SQL
    cells.append(('markdown', """### Section E: Production Analytical Case Problems (Problems 31–40)

31. **Problem 31 (Top Product per Category by Revenue)**: Find the #1 revenue product for each category using `RANK()`.
32. **Problem 32 (Customer Reorder Rate)**: Calculate the percentage of customers who have placed 2 or more completed orders.
33. **Problem 33 (Monthly Rolling Revenue)**: Compute a 3-month rolling revenue sum for each calendar month.
34. **Problem 34 (Customer Spend Quartiles)**: Assign active customers into 4 spend tiers using `NTILE(4)`.
35. **Problem 35 (Product Profit Margin Leaderboard)**: Rank products by profit margin percentage within each category.
36. **Problem 36 (Days Between First and Second Order)**: Calculate the average days between a customer's 1st and 2nd completed order.
37. **Problem 37 (Category Revenue Contribution %)**: Calculate each category's share of total enterprise revenue.
38. **Problem 38 (Monthly Active Customers)**: Count distinct active customers who completed an order each month.
39. **Problem 39 (Payment Method Distribution)**: Calculate the revenue share and order count for each payment method.
40. **Problem 40 (Executive KPI Summary Row)**: Produce a single-row executive summary of total revenue, completed orders, active customers, and AOV."""))

    cells.append(('code', """-- Independent Practice: Section E Blank Workspace
-- Test your queries for Problems 31-40 here:
"""))

    # Solutions Section
    cells.append(('markdown', """---

## Solutions Appendix: Independent Practice (Problems 1–40)

Below are the complete, executed reference solutions for all 40 Independent Practice problems. Compare your workspace queries against these production implementations.

---

### Solutions: Section A (Recursive SQL)"""))

    # Solution A1-A10
    cells.append(('code', """# Solution 1: Power of 2 Sequence
run_query(\"\"\"
WITH RECURSIVE powers_of_two AS (
    SELECT 0 AS exponent, 1 AS value
    UNION ALL
    SELECT exponent + 1, value * 2
    FROM powers_of_two
    WHERE exponent < 16
)
SELECT exponent, value FROM powers_of_two;
\"\"\")"""))

    cells.append(('code', """# Solution 2: Business Days in Q1 2024
run_query(\"\"\"
WITH RECURSIVE q1_days AS (
    SELECT DATE('2024-01-01') AS dt
    UNION ALL
    SELECT DATE(dt, '+1 day')
    FROM q1_days
    WHERE dt < DATE('2024-03-31')
)
SELECT 
    dt,
    STRFTIME('%w', dt) AS day_of_week
FROM q1_days
WHERE STRFTIME('%w', dt) NOT IN ('0', '6')
LIMIT 10;
\"\"\")"""))

    cells.append(('code', """# Solution 3: Level 2 Directors
run_query(\"\"\"
WITH RECURSIVE org_levels AS (
    SELECT employee_id, employee_name, department, 0 AS depth
    FROM employees WHERE manager_id IS NULL
    UNION ALL
    SELECT e.employee_id, e.employee_name, e.department, ol.depth + 1
    FROM employees e JOIN org_levels ol ON e.manager_id = ol.employee_id
    WHERE e.salary > 0
)
SELECT employee_id, employee_name, department, depth
FROM org_levels WHERE depth = 2;
\"\"\")"""))

    cells.append(('code', """# Solution 4: Max Depth in Employee Hierarchy
run_query(\"\"\"
WITH RECURSIVE org_levels AS (
    SELECT employee_id, employee_name, 0 AS depth
    FROM employees WHERE manager_id IS NULL
    UNION ALL
    SELECT e.employee_id, e.employee_name, ol.depth + 1
    FROM employees e JOIN org_levels ol ON e.manager_id = ol.employee_id
    WHERE e.salary > 0
)
SELECT employee_id, employee_name, depth AS max_hierarchy_depth
FROM org_levels
ORDER BY depth DESC LIMIT 5;
\"\"\")"""))

    cells.append(('code', """# Solution 5: Full Category Breadcrumb for Product ID 2
run_query(\"\"\"
WITH RECURSIVE cat_path AS (
    SELECT c.category_id, c.category_name, c.parent_category_id, CAST(c.category_name AS TEXT) AS path
    FROM categories c WHERE c.parent_category_id IS NULL
    UNION ALL
    SELECT child.category_id, child.category_name, child.parent_category_id, cp.path || ' > ' || child.category_name
    FROM categories child JOIN cat_path cp ON child.parent_category_id = cp.category_id
)
SELECT p.product_id, p.product_name, cp.path
FROM products p
JOIN cat_path cp ON p.subcategory = cp.category_name
WHERE p.product_id = 2;
\"\"\")"""))

    cells.append(('code', """# Solution 6: Subordinate Headcount Rollup per Manager
run_query(\"\"\"
WITH RECURSIVE all_subordinates AS (
    SELECT manager_id AS mgr_id, employee_id AS sub_id
    FROM employees WHERE manager_id IS NOT NULL AND salary > 0
    UNION ALL
    SELECT asub.mgr_id, e.employee_id
    FROM all_subordinates asub
    JOIN employees e ON asub.sub_id = e.manager_id
    WHERE e.salary > 0
)
SELECT m.employee_id, m.employee_name, m.department, COUNT(asub.sub_id) AS total_downstream_reports
FROM employees m
JOIN all_subordinates asub ON m.employee_id = asub.mgr_id
GROUP BY m.employee_id, m.employee_name, m.department
ORDER BY total_downstream_reports DESC;
\"\"\")"""))

    cells.append(('code', """# Solution 7: Ancestry Path String
run_query(\"\"\"
WITH RECURSIVE staff_paths AS (
    SELECT employee_id, employee_name, CAST(employee_name AS TEXT) AS chain
    FROM employees WHERE manager_id IS NULL
    UNION ALL
    SELECT e.employee_id, e.employee_name, sp.chain || ':' || e.employee_name
    FROM employees e JOIN staff_paths sp ON e.manager_id = sp.employee_id
    WHERE e.salary > 0
)
SELECT employee_id, employee_name, chain FROM staff_paths LIMIT 10;
\"\"\")"""))

    cells.append(('code', """# Solution 8: Category Count per Depth
run_query(\"\"\"
WITH RECURSIVE cat_tree AS (
    SELECT category_id, 0 AS depth FROM categories WHERE parent_category_id IS NULL
    UNION ALL
    SELECT c.category_id, ct.depth + 1 FROM categories c JOIN cat_tree ct ON c.parent_category_id = ct.category_id
)
SELECT depth, COUNT(*) AS category_count FROM cat_tree GROUP BY depth ORDER BY depth;
\"\"\")"""))

    cells.append(('code', """# Solution 9: Search under Home & Kitchen
run_query(\"\"\"
WITH RECURSIVE hk_tree AS (
    SELECT category_id, category_name FROM categories WHERE category_id = 2
    UNION ALL
    SELECT c.category_id, c.category_name FROM categories c JOIN hk_tree hkt ON c.parent_category_id = hkt.category_id
)
SELECT * FROM hk_tree WHERE category_name LIKE '%Sets%' OR category_name LIKE '%Chairs%';
\"\"\")"""))

    cells.append(('code', """# Solution 10: Fibonacci Sequence (First 15 numbers)
run_query(\"\"\"
WITH RECURSIVE fib AS (
    SELECT 1 AS n, 0 AS a, 1 AS b
    UNION ALL
    SELECT n + 1, b, a + b
    FROM fib
    WHERE n < 15
)
SELECT n, a AS fibonacci_number FROM fib;
\"\"\")"""))

    # Solutions B11-B20
    cells.append(('markdown', """### Solutions: Section B (Data Quality)"""))

    cells.append(('code', """# Solution 11: Duplicate Order Items Check
run_query(\"\"\"
SELECT order_id, product_id, COUNT(*) AS count_dups
FROM order_items
GROUP BY order_id, product_id
HAVING COUNT(*) > 1;
\"\"\")"""))

    cells.append(('code', """# Solution 12: Invalid Discounts Check
run_query(\"\"\"
SELECT order_item_id, order_id, product_id, discount
FROM order_items
WHERE discount < 0.0 OR discount > 1.0;
\"\"\")"""))

    cells.append(('code', """# Solution 13: Missing Customer Cities
run_query(\"\"\"
SELECT customer_id, customer_name, signup_date, customer_segment
FROM customers
WHERE city IS NULL;
\"\"\")"""))

    cells.append(('code', """# Solution 14: Orphan Items to Orders
run_query(\"\"\"
SELECT oi.order_item_id, oi.order_id, oi.product_id
FROM order_items oi
LEFT JOIN orders o ON oi.order_id = o.order_id
WHERE o.order_id IS NULL;
\"\"\")"""))

    cells.append(('code', """# Solution 15: Orphan Items to Products
run_query(\"\"\"
SELECT oi.order_item_id, oi.order_id, oi.product_id
FROM order_items oi
LEFT JOIN products p ON oi.product_id = p.product_id
WHERE p.product_id IS NULL;
\"\"\")"""))

    cells.append(('code', """# Solution 16: Negative Prices and Costs
run_query(\"\"\"
SELECT product_id, product_name, price, cost
FROM products
WHERE price < 0 OR cost < 0;
\"\"\")"""))

    cells.append(('code', """# Solution 17: Casing Inconsistencies in City
run_query(\"\"\"
SELECT customer_id, customer_name, city
FROM customers
WHERE LOWER(city) = 'new york';
\"\"\")"""))

    cells.append(('code', """# Solution 18: Future Order Dates Check
run_query(\"\"\"
SELECT order_id, customer_id, order_date
FROM orders
WHERE order_date > '2025-01-01';
\"\"\")"""))

    cells.append(('code', """# Solution 19: Unassigned Categories
run_query(\"\"\"
SELECT product_id, product_name, price
FROM products
WHERE category IS NULL;
\"\"\")"""))

    cells.append(('code', """# Solution 20: Negative Salaries Audit
run_query(\"\"\"
SELECT employee_id, employee_name, department, salary
FROM employees
WHERE salary <= 0;
\"\"\")"""))

    # Solutions C21-C25
    cells.append(('markdown', """### Solutions: Section C (Anomaly Detection)"""))

    cells.append(('code', """# Solution 21: Orders > $3,000
run_query(\"\"\"
SELECT 
    o.order_id,
    o.customer_id,
    ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_total
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.status = 'Completed' AND oi.quantity > 0
GROUP BY o.order_id, o.customer_id
HAVING order_total > 3000.0
ORDER BY order_total DESC;
\"\"\")"""))

    cells.append(('code', """# Solution 22: Products > 3x Category Average
run_query(\"\"\"
WITH cat_bench AS (
    SELECT product_id, product_name, category, price,
           AVG(price) OVER (PARTITION BY category) AS cat_avg
    FROM products WHERE price > 0 AND category IS NOT NULL
)
SELECT product_id, product_name, category, price, ROUND(cat_avg, 2) AS cat_avg
FROM cat_bench
WHERE price > 3.0 * cat_avg;
\"\"\")"""))

    cells.append(('code', """# Solution 23: Day-over-Day Revenue Crash (> 50%)
run_query(\"\"\"
WITH daily_rev AS (
    SELECT o.order_date, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS rev
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' GROUP BY o.order_date
),
shifts AS (
    SELECT order_date, rev, LAG(rev, 1) OVER (ORDER BY order_date) AS prev_rev
    FROM daily_rev
)
SELECT order_date, ROUND(rev, 2) AS rev, ROUND(prev_rev, 2) AS prev_rev,
       ROUND(100.0 * (rev - prev_rev) / NULLIF(prev_rev, 0), 2) AS drop_pct
FROM shifts
WHERE (rev - prev_rev) / NULLIF(prev_rev, 0) < -0.50
ORDER BY drop_pct ASC LIMIT 5;
\"\"\")"""))

    cells.append(('code', """# Solution 24: Customer Purchase Surge (>=4 orders in 7 days)
run_query(\"\"\"
WITH cust_orders AS (
    SELECT order_id, customer_id, order_date,
           LAG(order_date, 3) OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS d3
    FROM orders WHERE status = 'Completed'
)
SELECT order_id, customer_id, d3, order_date,
       CAST(ROUND(JULIANDAY(order_date) - JULIANDAY(d3)) AS INT) AS days_elapsed
FROM cust_orders
WHERE d3 IS NOT NULL AND (JULIANDAY(order_date) - JULIANDAY(d3)) <= 7
ORDER BY customer_id, order_date;
\"\"\")"""))

    cells.append(('code', """# Solution 25: Zero-Item Completed Orders
run_query(\"\"\"
SELECT o.order_id, o.customer_id, o.order_date
FROM orders o
LEFT JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.status = 'Completed' AND oi.order_item_id IS NULL;
\"\"\")"""))

    # Solutions D26-D30
    cells.append(('markdown', """### Solutions: Section D (Query Optimization)"""))

    cells.append(('code', """# Solution 26: Filter Before Join
run_query(\"\"\"
EXPLAIN QUERY PLAN
WITH completed_orders AS (
    SELECT order_id, customer_id FROM orders WHERE status = 'Completed'
)
SELECT co.order_id, SUM(oi.quantity * oi.unit_price) AS rev
FROM completed_orders co
JOIN order_items oi ON co.order_id = oi.order_id
GROUP BY co.order_id;
\"\"\")"""))

    cells.append(('code', """# Solution 27: Latest Order via ROW_NUMBER()
run_query(\"\"\"
WITH ranked_orders AS (
    SELECT customer_id, order_id, order_date,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC, order_id DESC) AS rn
    FROM orders WHERE status = 'Completed'
)
SELECT customer_id, order_id, order_date FROM ranked_orders WHERE rn = 1 LIMIT 10;
\"\"\")"""))

    cells.append(('code', """# Solution 28: SARGable 2024 Date Range Filter
run_query(\"\"\"
SELECT COUNT(*) AS orders_in_2024
FROM orders
WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01';
\"\"\")"""))

    cells.append(('code', """# Solution 29: Covering Index Verification
run_query(\"\"\"
EXPLAIN QUERY PLAN
SELECT customer_id, COUNT(*) AS count_orders
FROM orders
GROUP BY customer_id;
\"\"\")"""))

    cells.append(('code', """# Solution 30: Enforce Grain with GROUP BY instead of DISTINCT
run_query(\"\"\"
SELECT c.customer_id, c.customer_name, COUNT(o.order_id) AS total_orders
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
GROUP BY c.customer_id, c.customer_name
LIMIT 10;
\"\"\")"""))

    # Solutions E31-E40
    cells.append(('markdown', """### Solutions: Section E (Real-World Analytical SQL)"""))

    cells.append(('code', """# Solution 31: Top Product per Category by Revenue
run_query(\"\"\"
WITH prod_rev AS (
    SELECT p.category, p.product_id, p.product_name,
           SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS rev,
           RANK() OVER (PARTITION BY p.category ORDER BY SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) DESC) AS rnk
    FROM products p
    JOIN order_items oi ON p.product_id = oi.product_id
    JOIN orders o ON oi.order_id = o.order_id
    WHERE o.status = 'Completed' AND p.category IS NOT NULL
    GROUP BY p.category, p.product_id, p.product_name
)
SELECT category, product_id, product_name, ROUND(rev, 2) AS top_revenue
FROM prod_rev WHERE rnk = 1;
\"\"\")"""))

    cells.append(('code', """# Solution 32: Customer Reorder Rate
run_query(\"\"\"
WITH cust_counts AS (
    SELECT customer_id, COUNT(order_id) AS orders_placed
    FROM orders WHERE status = 'Completed'
    GROUP BY customer_id
)
SELECT 
    COUNT(*) AS total_active_customers,
    SUM(CASE WHEN orders_placed >= 2 THEN 1 ELSE 0 END) AS repeat_customers,
    ROUND(100.0 * SUM(CASE WHEN orders_placed >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS reorder_rate_pct
FROM cust_counts;
\"\"\")"""))

    cells.append(('code', """# Solution 33: 3-Month Rolling Revenue Sum
run_query(\"\"\"
WITH monthly_rev AS (
    SELECT STRFTIME('%Y-%m', o.order_date) AS ym,
           SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS rev
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' GROUP BY STRFTIME('%Y-%m', o.order_date)
)
SELECT ym, ROUND(rev, 2) AS monthly_rev,
       ROUND(SUM(rev) OVER (ORDER BY ym ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS rolling_3m_sum
FROM monthly_rev;
\"\"\")"""))

    cells.append(('code', """# Solution 34: Customer Spend Quartiles
run_query(\"\"\"
WITH cust_spend AS (
    SELECT o.customer_id, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS spend
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' GROUP BY o.customer_id
)
SELECT customer_id, ROUND(spend, 2) AS spend,
       NTILE(4) OVER (ORDER BY spend DESC) AS spend_quartile
FROM cust_spend LIMIT 15;
\"\"\")"""))

    cells.append(('code', """# Solution 35: Product Profit Margin Leaderboard
run_query(\"\"\"
SELECT product_id, product_name, category, price, cost,
       ROUND(100.0 * (price - cost) / NULLIF(price, 0), 2) AS margin_pct,
       RANK() OVER (PARTITION BY category ORDER BY (price - cost) / NULLIF(price, 0) DESC) AS margin_rank
FROM products
WHERE price > 0 AND cost > 0 AND category IS NOT NULL
LIMIT 15;
\"\"\")"""))

    cells.append(('code', """# Solution 36: Average Days Between 1st and 2nd Order
run_query(\"\"\"
WITH ranked_orders AS (
    SELECT customer_id, order_date,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS rn
    FROM orders WHERE status = 'Completed'
),
first_two AS (
    SELECT customer_id,
           MAX(CASE WHEN rn = 1 THEN order_date END) AS d1,
           MAX(CASE WHEN rn = 2 THEN order_date END) AS d2
    FROM ranked_orders GROUP BY customer_id
)
SELECT ROUND(AVG(JULIANDAY(d2) - JULIANDAY(d1)), 1) AS avg_days_between_first_second_order
FROM first_two WHERE d2 IS NOT NULL;
\"\"\")"""))

    cells.append(('code', """# Solution 37: Category Revenue Contribution %
run_query(\"\"\"
WITH cat_rev AS (
    SELECT p.category, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS rev
    FROM products p JOIN order_items oi ON p.product_id = oi.product_id JOIN orders o ON oi.order_id = o.order_id
    WHERE o.status = 'Completed' AND p.category IS NOT NULL
    GROUP BY p.category
)
SELECT category, ROUND(rev, 2) AS revenue,
       ROUND(100.0 * rev / SUM(rev) OVER (), 2) AS revenue_contribution_pct
FROM cat_rev ORDER BY revenue DESC;
\"\"\")"""))

    cells.append(('code', """# Solution 38: Monthly Active Customers
run_query(\"\"\"
SELECT STRFTIME('%Y-%m', order_date) AS sales_month,
       COUNT(DISTINCT customer_id) AS active_customers,
       COUNT(order_id) AS completed_orders
FROM orders WHERE status = 'Completed'
GROUP BY STRFTIME('%Y-%m', order_date) ORDER BY sales_month;
\"\"\")"""))

    cells.append(('code', """# Solution 39: Payment Method Distribution
run_query(\"\"\"
SELECT 
    payment_method,
    COUNT(DISTINCT o.order_id) AS order_count,
    ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS total_revenue,
    ROUND(100.0 * SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) / 
          SUM(SUM(oi.quantity * oi.unit_price * (1 - oi.discount))) OVER (), 2) AS revenue_share_pct
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.status = 'Completed'
GROUP BY payment_method ORDER BY total_revenue DESC;
\"\"\")"""))

    cells.append(('code', """# Solution 40: Executive KPI Summary Row
run_query(\"\"\"
WITH completed_base AS (
    SELECT o.order_id, o.customer_id, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS order_val
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' GROUP BY o.order_id, o.customer_id
)
SELECT 
    ROUND(SUM(order_val), 2) AS total_enterprise_revenue,
    COUNT(order_id) AS total_orders,
    COUNT(DISTINCT customer_id) AS unique_purchasers,
    ROUND(AVG(order_val), 2) AS enterprise_aov
FROM completed_base;
\"\"\")"""))

    return cells
