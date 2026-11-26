"""
part11_master_project.py
Sections 52 and 53:
52. Final SQL Master Project: E-Commerce Analytics & Data Quality Intelligence Platform (7 Parts)
53. Final Real-World Challenge: E-Commerce Executive Analytics Problem
"""

def get_cells():
    cells = []

    # Section 52: Final Master Project
    cells.append(('markdown', """---

## 52. Final Master Project: Enterprise E-Commerce Analytics & Data Quality Platform

Welcome to the **Capstone Master Project** for Advanced SQL. You are tasked with architecting the end-to-end analytical data layer for our enterprise e-commerce platform.

### Project Architecture Roadmap:
* **Part 1**: Automated Data Quality Gate & Integrity Audit
* **Part 2**: Customer 360 & Lifetime Value Intelligence
* **Part 3**: Product Merchandising & Profitability Mart
* **Part 4**: Time-Series Sales Velocity & Rolling Momentum
* **Part 5**: Multi-Vector Statistical Anomaly Detection
* **Part 6**: Hierarchical Category & Workforce Rollups
* **Part 7**: Unified Enterprise Executive Data Mart

---

### Part 1: Automated Data Quality Gate
**Objective**: Build a unified quality validation query auditing completeness, validity, and referential integrity across all operational tables. If failures exceed thresholds, report an alert."""))

    cells.append(('code', """-- Master Project Part 1: Blank Workspace
-- Write your data quality gate query here:
"""))

    cells.append(('code', """# Master Project Part 1: Executed Solution
run_query(\"\"\"
WITH audit_metrics AS (
    SELECT 'customers' AS tbl, 'missing_city_or_income' AS check_id, COUNT(*) AS violations, (SELECT COUNT(*) FROM customers) AS total FROM customers WHERE city IS NULL OR income IS NULL
    UNION ALL
    SELECT 'customers', 'impossible_age', COUNT(*), (SELECT COUNT(*) FROM customers) FROM customers WHERE age < 18 OR age > 120
    UNION ALL
    SELECT 'orders', 'orphan_orders', COUNT(*), (SELECT COUNT(*) FROM orders) FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id WHERE c.customer_id IS NULL
    UNION ALL
    SELECT 'products', 'negative_price', COUNT(*), (SELECT COUNT(*) FROM products) FROM products WHERE price <= 0
    UNION ALL
    SELECT 'order_items', 'invalid_quantity_discount', COUNT(*), (SELECT COUNT(*) FROM order_items) FROM order_items WHERE quantity <= 0 OR discount < 0.0 OR discount > 1.0
)
SELECT 
    tbl,
    check_id,
    violations,
    total,
    ROUND(100.0 * violations / total, 3) AS violation_rate_pct,
    CASE WHEN violations = 0 THEN 'PASS' WHEN (100.0 * violations / total) <= 1.0 THEN 'WARNING' ELSE 'FAIL' END AS gate_status
FROM audit_metrics;
\"\"\")"""))

    cells.append(('markdown', """---

### Part 2: Customer 360 & Lifetime Value Intelligence
**Objective**: Construct a customer master view reporting completed orders, total revenue, average order value, recency in days, revenue rank, and value quartile."""))

    cells.append(('code', """-- Master Project Part 2: Blank Workspace
-- Write your customer intelligence query here:
"""))

    cells.append(('code', """# Master Project Part 2: Executed Solution
run_query(\"\"\"
WITH clean_orders AS (
    SELECT 
        o.order_id,
        o.customer_id,
        o.order_date,
        SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS order_rev
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY o.order_id, o.customer_id, o.order_date
),
customer_summary AS (
    SELECT 
        c.customer_id,
        c.customer_name,
        c.customer_segment,
        COUNT(co.order_id) AS completed_orders,
        COALESCE(ROUND(SUM(co.order_rev), 2), 0.0) AS total_revenue,
        COALESCE(ROUND(AVG(co.order_rev), 2), 0.0) AS aov,
        MAX(co.order_date) AS latest_order_date
    FROM customers c
    LEFT JOIN clean_orders co ON c.customer_id = co.customer_id
    WHERE c.age BETWEEN 18 AND 120
    GROUP BY c.customer_id, c.customer_name, c.customer_segment
)
SELECT 
    customer_id,
    customer_name,
    customer_segment,
    completed_orders,
    total_revenue,
    aov,
    latest_order_date,
    CAST(ROUND(JULIANDAY('2025-01-01') - JULIANDAY(latest_order_date)) AS INT) AS days_since_last_order,
    DENSE_RANK() OVER (ORDER BY total_revenue DESC) AS ltv_rank,
    NTILE(4) OVER (ORDER BY total_revenue DESC) AS ltv_quartile
FROM customer_summary
ORDER BY total_revenue DESC
LIMIT 12;
\"\"\")"""))

    cells.append(('markdown', """---

### Part 3: Product Merchandising & Profitability Mart
**Objective**: Build a product catalog intelligence view calculating units sold, gross revenue, net profit, gross margin %, and category sales rank."""))

    cells.append(('code', """-- Master Project Part 3: Blank Workspace
-- Write your product profitability query here:
"""))

    cells.append(('code', """# Master Project Part 3: Executed Solution
run_query(\"\"\"
WITH clean_items AS (
    SELECT 
        oi.product_id,
        oi.quantity,
        (oi.quantity * oi.unit_price * (1 - oi.discount)) AS rev,
        (oi.quantity * p.cost) AS cogs
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.status = 'Completed' AND p.price > 0 AND oi.quantity > 0
),
product_rollup AS (
    SELECT 
        p.product_id,
        p.product_name,
        p.category,
        COALESCE(SUM(ci.quantity), 0) AS units_sold,
        COALESCE(ROUND(SUM(ci.rev), 2), 0.0) AS total_revenue,
        COALESCE(ROUND(SUM(ci.rev) - SUM(ci.cogs), 2), 0.0) AS gross_profit
    FROM products p
    LEFT JOIN clean_items ci ON p.product_id = ci.product_id
    WHERE p.category IS NOT NULL
    GROUP BY p.product_id, p.product_name, p.category
)
SELECT 
    product_id,
    product_name,
    category,
    units_sold,
    total_revenue,
    gross_profit,
    ROUND(100.0 * gross_profit / NULLIF(total_revenue, 0), 2) AS gross_margin_pct,
    DENSE_RANK() OVER (PARTITION BY category ORDER BY total_revenue DESC) AS category_revenue_rank
FROM product_rollup
ORDER BY category, category_revenue_rank
LIMIT 12;
\"\"\")"""))

    cells.append(('markdown', """---

### Part 4: Time-Series Sales Velocity & Rolling Momentum
**Objective**: Compute monthly revenue, MoM growth %, cumulative annual revenue, and 3-month trailing moving averages."""))

    cells.append(('code', """-- Master Project Part 4: Blank Workspace
-- Write your time-series query here:
"""))

    cells.append(('code', """# Master Project Part 4: Executed Solution
run_query(\"\"\"
WITH monthly_sales AS (
    SELECT 
        STRFTIME('%Y-%m', o.order_date) AS ym,
        COUNT(DISTINCT o.order_id) AS orders_count,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND o.order_date BETWEEN '2023-01-01' AND '2024-12-31'
      AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY STRFTIME('%Y-%m', o.order_date)
)
SELECT 
    ym,
    orders_count,
    revenue,
    LAG(revenue, 1) OVER (ORDER BY ym) AS prev_month_rev,
    ROUND(100.0 * (revenue - LAG(revenue, 1) OVER (ORDER BY ym)) / NULLIF(LAG(revenue, 1) OVER (ORDER BY ym), 0), 2) AS mom_growth_pct,
    SUM(revenue) OVER (ORDER BY ym) AS cumulative_revenue,
    ROUND(AVG(revenue) OVER (ORDER BY ym ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS trailing_3m_moving_avg
FROM monthly_sales
ORDER BY ym;
\"\"\")"""))

    cells.append(('markdown', """---

### Part 5: Multi-Vector Statistical Anomaly Detection
**Objective**: Identify orders that exceed $3.0\\times$ the customer's average order value or represent single-day velocity bursts."""))

    cells.append(('code', """-- Master Project Part 5: Blank Workspace
-- Write your anomaly detection query here:
"""))

    cells.append(('code', """# Master Project Part 5: Executed Solution
run_query(\"\"\"
WITH customer_order_totals AS (
    SELECT 
        o.order_id,
        o.customer_id,
        o.order_date,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_total,
        AVG(SUM(oi.quantity * oi.unit_price * (1 - oi.discount))) OVER (PARTITION BY o.customer_id) AS cust_mean_order_val
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed' AND oi.quantity > 0
    GROUP BY o.order_id, o.customer_id, o.order_date
)
SELECT 
    order_id,
    customer_id,
    order_date,
    order_total,
    ROUND(cust_mean_order_val, 2) AS cust_historical_avg,
    ROUND(order_total / NULLIF(cust_mean_order_val, 0), 2) AS deviation_ratio,
    'High-Spend Deviation (> 3x Avg)' AS anomaly_flag
FROM customer_order_totals
WHERE order_total > 3.0 * cust_mean_order_val
  AND order_total > 400.0
ORDER BY deviation_ratio DESC
LIMIT 10;
\"\"\")"""))

    cells.append(('markdown', """---

### Part 6: Hierarchical Category & Workforce Rollups
**Objective**: Traverse the category taxonomy from roots down to depth 3 and compute full path strings."""))

    cells.append(('code', """-- Master Project Part 6: Blank Workspace
-- Write your recursive hierarchy query here:
"""))

    cells.append(('code', """# Master Project Part 6: Executed Solution
run_query(\"\"\"
WITH RECURSIVE cat_tree AS (
    SELECT category_id, category_name, parent_category_id, 0 AS depth, CAST(category_name AS TEXT) AS path
    FROM categories WHERE parent_category_id IS NULL
    UNION ALL
    SELECT c.category_id, c.category_name, c.parent_category_id, ct.depth + 1, ct.path || ' > ' || c.category_name
    FROM categories c JOIN cat_tree ct ON c.parent_category_id = ct.category_id
)
SELECT category_id, depth, path FROM cat_tree ORDER BY path LIMIT 15;
\"\"\")"""))

    cells.append(('markdown', """---

### Part 7: Unified Enterprise Executive Data Mart
**Objective**: Assemble the complete enterprise analytical data mart joining customer, product, category, and order intelligence into a single consolidated view."""))

    cells.append(('code', """-- Master Project Part 7: Blank Workspace
-- Write your final unified mart query here:
"""))

    cells.append(('code', """# Master Project Part 7: Executed Solution
run_query(\"\"\"
WITH item_facts AS (
    SELECT 
        oi.order_id,
        o.customer_id,
        o.order_date,
        STRFTIME('%Y-%m', o.order_date) AS order_month,
        p.category,
        oi.quantity * oi.unit_price * (1 - oi.discount) AS net_rev,
        oi.quantity * p.cost AS cost_rev
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.status = 'Completed' AND p.price > 0 AND oi.quantity > 0
)
SELECT 
    order_month,
    category,
    COUNT(DISTINCT order_id) AS total_orders,
    COUNT(DISTINCT customer_id) AS unique_buyers,
    ROUND(SUM(net_rev), 2) AS total_revenue,
    ROUND(SUM(net_rev) - SUM(cost_rev), 2) AS total_gross_profit,
    ROUND(100.0 * (SUM(net_rev) - SUM(cost_rev)) / NULLIF(SUM(net_rev), 0), 2) AS margin_pct
FROM item_facts
GROUP BY order_month, category
ORDER BY order_month DESC, total_revenue DESC
LIMIT 15;
\"\"\")"""))

    # Section 53: Executive Challenge
    cells.append(('markdown', """---

## 53. The Executive Real-World SQL Challenge

### Management Problem Statement:
The Chief Executive Officer and VP of Operations present you with an urgent diagnostic mandate:

> *"Which customer segments, product categories, and operational timeframes require immediate executive intervention based on revenue momentum, customer churn vulnerability, and data-quality anomalies?"*

### Challenge Instructions:
Design an advanced SQL query independently that:
1. Employs a multi-CTE architecture.
2. Identifies customer segments experiencing significant order drop-offs.
3. Evaluates category margins and isolates underperforming product lines.
4. Flags data quality anomalies that threaten executive reporting integrity.

**Write your query in the blank workspace below before reviewing the reference solution.**"""))

    cells.append(('code', """-- Executive Challenge: Blank Workspace
-- Design your independent multi-CTE solution here:
"""))

    cells.append(('code', """# Executive Challenge: Reference Solution
run_query(\"\"\"
WITH segment_metrics AS (
    -- Stage 1: Customer Segment Health & Churn Risk
    SELECT 
        c.customer_segment,
        COUNT(DISTINCT c.customer_id) AS segment_headcount,
        COUNT(DISTINCT o.order_id) AS completed_orders,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS segment_revenue,
        ROUND(AVG(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS segment_avg_item_rev
    FROM customers c
    LEFT JOIN orders o ON c.customer_id = o.customer_id AND o.status = 'Completed'
    LEFT JOIN order_items oi ON o.order_id = oi.order_id AND oi.quantity > 0
    GROUP BY c.customer_segment
),
category_margins AS (
    -- Stage 2: Category Profitability Benchmarks
    SELECT 
        p.category,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS cat_revenue,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount) - oi.quantity * p.cost), 2) AS cat_profit,
        ROUND(100.0 * SUM(oi.quantity * oi.unit_price * (1 - oi.discount) - oi.quantity * p.cost) / 
              NULLIF(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 0), 2) AS cat_margin_pct
    FROM products p
    JOIN order_items oi ON p.product_id = oi.product_id
    JOIN orders o ON oi.order_id = o.order_id
    WHERE o.status = 'Completed' AND p.price > 0
    GROUP BY p.category
),
executive_flags AS (
    -- Stage 3: Roll up executive findings
    SELECT 
        'Segment Alert' AS observation_type,
        customer_segment AS entity,
        'Revenue: $' || segment_revenue || ' (' || completed_orders || ' orders)' AS key_metric,
        CASE WHEN completed_orders < 100 THEN 'LOW VOLUME INTERVENTION' ELSE 'STABLE' END AS action_recommendation
    FROM segment_metrics
    UNION ALL
    SELECT 
        'Category Margin' AS observation_type,
        category AS entity,
        'Margin: ' || cat_margin_pct || '% ($' || cat_profit || ' profit)',
        CASE WHEN cat_margin_pct < 35.0 THEN 'PRICING/COGS REVIEW REQUIRED' ELSE 'HEALTHY MARGIN' END
    FROM category_margins
)
SELECT * FROM executive_flags ORDER BY observation_type, entity;
\"\"\")"""))

    return cells
