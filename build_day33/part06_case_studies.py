"""
part06_case_studies.py
Sections 35 to 43:
35. Complex SQL Design Pattern
36. Case Study 1: Customer 360 Intelligence Model
37. Case Study 2: Product Performance & Profitability Model
38. Case Study 3: Sales Performance & Moving Average Analytics
39. Case Study 4: Customer Retention & Repurchase Cohort Model
40. Case Study 5: Rule-Based Suspicious Activity Detection
41. Case Study 6: Comprehensive Organizational Hierarchy & Descendant Count
42. Case Study 7: Enterprise Data Quality Pipeline Monitor
43. Case Study 8: Executive Business KPI Dashboard Dataset
"""

def get_cells():
    cells = []

    # Section 35: Complex SQL Design Pattern
    cells.append(('markdown', """---

## 35. The Professional Complex SQL Design Pattern

Senior analytics engineers organize multi-hundred-line production queries into a standardized, modular **Layered CTE Architecture**:

```text
┌─────────────────────────┬────────────────────────────────────────────────────────────────────────┐
│ ARCHITECTURAL LAYER     │ RESPONSIBILITY & TRANSFORMATION SCOPE                                  │
├─────────────────────────┼────────────────────────────────────────────────────────────────────────┤
│ 1. base_data            │ Prune tables, select raw columns, apply early relational joins.        │
│ 2. clean_data           │ Filter corrupt rows, normalize strings, impute or handle NULLs.       │
│ 3. aggregated_data      │ Collapse to target grain (SUM, AVG, COUNT, GROUP BY).                  │
│ 4. windowed_data        │ Apply analytical rankings, running sums, LAG/LEAD without altering grain│
│ 5. classified_data      │ Business categorization via CASE WHEN (VIP tiers, audit flags, health) │
│ 6. final_output         │ Final projection, column aliasing, and sorting for consumption.        │
└─────────────────────────┴────────────────────────────────────────────────────────────────────────┘
```

This pattern makes SQL queries self-documenting, unit-testable at each layer, and easy to maintain by distributed engineering teams."""))

    # Section 36: Case Study 1 - Customer 360
    cells.append(('markdown', """---

## 36. Case Study 1: Customer 360 Analytical Model

**Business Question**: Executive leadership requires a unified **Customer 360 View** summarizing all customer lifetime engagement, spend tiers, recency, and value quartiles.

### Target Columns:
* `customer_id`, `customer_name`, `city`, `customer_segment`
* `order_count`, `completed_orders`, `total_revenue`, `avg_order_value`
* `first_order_date`, `latest_order_date`, `days_since_latest_order`
* `revenue_rank`, `revenue_quartile`, `customer_status`"""))

    cells.append(('code', """run_query(\"\"\"
WITH base_orders AS (
    -- Layer 1: Clean order-level spend (Grain: 1 row = 1 order)
    SELECT 
        o.order_id,
        o.customer_id,
        o.order_date,
        o.status,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_spend
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE oi.quantity > 0 AND oi.unit_price > 0 AND oi.discount BETWEEN 0.0 AND 1.0
    GROUP BY o.order_id, o.customer_id, o.order_date, o.status
),
customer_aggregations AS (
    -- Layer 2: Aggregate to customer grain (Grain: 1 row = 1 customer)
    SELECT 
        c.customer_id,
        c.customer_name,
        COALESCE(UPPER(SUBSTR(c.city, 1, 1)) || LOWER(SUBSTR(c.city, 2)), 'Unknown') AS clean_city,
        c.customer_segment,
        COUNT(bo.order_id) AS total_orders,
        COUNT(CASE WHEN bo.status = 'Completed' THEN 1 END) AS completed_orders,
        COALESCE(SUM(CASE WHEN bo.status = 'Completed' THEN bo.order_spend ELSE 0 END), 0.0) AS total_revenue,
        COALESCE(ROUND(AVG(CASE WHEN bo.status = 'Completed' THEN bo.order_spend END), 2), 0.0) AS avg_order_value,
        MIN(bo.order_date) AS first_order_date,
        MAX(bo.order_date) AS latest_order_date
    FROM customers c
    LEFT JOIN base_orders bo ON c.customer_id = bo.customer_id
    WHERE c.age BETWEEN 18 AND 120 -- Exclude dirty customer records
    GROUP BY c.customer_id, c.customer_name, c.city, c.customer_segment
),
customer_windowing AS (
    -- Layer 3: Analytical ranking & recency calculations
    SELECT 
        ca.*,
        CAST(ROUND(JULIANDAY('2025-01-01') - JULIANDAY(ca.latest_order_date)) AS INT) AS days_since_latest_order,
        DENSE_RANK() OVER (ORDER BY ca.total_revenue DESC) AS revenue_rank,
        NTILE(4) OVER (ORDER BY ca.total_revenue DESC) AS revenue_quartile
    FROM customer_aggregations ca
)
-- Layer 4: Business classification
SELECT 
    customer_id,
    customer_name,
    clean_city,
    customer_segment,
    total_orders,
    completed_orders,
    total_revenue,
    avg_order_value,
    first_order_date,
    latest_order_date,
    days_since_latest_order,
    revenue_rank,
    'Q' || revenue_quartile AS revenue_tier,
    CASE 
        WHEN completed_orders = 0 THEN 'Never Purchased'
        WHEN days_since_latest_order <= 90 THEN 'Active Champion'
        WHEN days_since_latest_order <= 180 THEN 'Warm Active'
        WHEN days_since_latest_order <= 365 THEN 'Cooling Off'
        ELSE 'Churned / Inactive'
    END AS customer_lifecycle_status
FROM customer_windowing
ORDER BY total_revenue DESC
LIMIT 15;
\"\"\")"""))

    # Section 37: Case Study 2 - Product Intelligence
    cells.append(('markdown', """---

## 37. Case Study 2: Product Performance & Profitability Intelligence

**Business Question**: Product Merchandising needs a comprehensive matrix showing revenue, total cost, net profit, gross margin percentage, unique customer penetration, and ranking within each category.

### Target Columns:
* `product_id`, `product_name`, `category`
* `quantity_sold`, `gross_revenue`, `total_cogs`, `net_profit`, `gross_margin_pct`
* `unique_buyers`, `category_sales_rank`, `performance_tier`"""))

    cells.append(('code', """run_query(\"\"\"
WITH item_financials AS (
    -- Layer 1: Compute revenue and cost per line item
    SELECT 
        oi.product_id,
        o.customer_id,
        oi.quantity,
        (oi.quantity * oi.unit_price * (1 - oi.discount)) AS item_revenue,
        (oi.quantity * p.cost) AS item_cost
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.status = 'Completed'
      AND oi.quantity > 0 AND oi.unit_price > 0 AND p.price > 0
),
product_performance AS (
    -- Layer 2: Aggregate at product grain
    SELECT 
        p.product_id,
        p.product_name,
        p.category,
        p.price,
        p.cost,
        COALESCE(SUM(inf.quantity), 0) AS total_units_sold,
        COALESCE(ROUND(SUM(inf.item_revenue), 2), 0.0) AS gross_revenue,
        COALESCE(ROUND(SUM(inf.item_cost), 2), 0.0) AS total_cogs,
        COALESCE(ROUND(SUM(inf.item_revenue) - SUM(inf.item_cost), 2), 0.0) AS net_profit,
        COUNT(DISTINCT inf.customer_id) AS unique_buyers
    FROM products p
    LEFT JOIN item_financials inf ON p.product_id = inf.product_id
    WHERE p.category IS NOT NULL
    GROUP BY p.product_id, p.product_name, p.category, p.price, p.cost
),
ranked_products AS (
    -- Layer 3: Category rank and profit margins
    SELECT 
        pp.*,
        CASE 
            WHEN gross_revenue > 0 THEN ROUND(100.0 * net_profit / gross_revenue, 2)
            ELSE 0.0
        END AS gross_margin_pct,
        RANK() OVER (PARTITION BY category ORDER BY gross_revenue DESC) AS category_revenue_rank,
        ROUND(AVG(gross_revenue) OVER (PARTITION BY category), 2) AS category_avg_revenue
    FROM product_performance pp
)
-- Layer 4: Final Classification
SELECT 
    product_id,
    product_name,
    category,
    total_units_sold,
    gross_revenue,
    net_profit,
    gross_margin_pct,
    unique_buyers,
    category_revenue_rank,
    category_avg_revenue,
    CASE 
        WHEN gross_revenue >= 1.5 * category_avg_revenue THEN 'Star Performer'
        WHEN gross_revenue >= category_avg_revenue THEN 'Solid Contributor'
        WHEN gross_revenue > 0 THEN 'Underperformer'
        ELSE 'Zero Sales'
    END AS performance_tier
FROM ranked_products
ORDER BY category, category_revenue_rank
LIMIT 20;
\"\"\")"""))

    # Section 38: Case Study 3 - Sales Performance
    cells.append(('markdown', """---

## 38. Case Study 3: Monthly Sales Analytics & 3-Month Moving Averages

**Business Question**: Finance requires a historical monthly pacing model detailing revenue, order count, Month-over-Month (MoM) dollar growth, MoM percentage growth, running cumulative annual revenue, and a 3-month trailing moving average."""))

    cells.append(('code', """run_query(\"\"\"
WITH monthly_sales AS (
    -- Layer 1: Aggregate sales by calendar month
    SELECT 
        STRFTIME('%Y-%m', o.order_date) AS sales_month,
        COUNT(DISTINCT o.order_id) AS total_orders,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS monthly_revenue
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
      AND o.order_date BETWEEN '2023-01-01' AND '2024-12-31'
      AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY STRFTIME('%Y-%m', o.order_date)
),
sales_analytics AS (
    -- Layer 2: Window calculations (LAG, Running SUM, Moving AVG)
    SELECT 
        sales_month,
        total_orders,
        monthly_revenue,
        LAG(monthly_revenue, 1) OVER (ORDER BY sales_month) AS prev_month_revenue,
        SUM(monthly_revenue) OVER (ORDER BY sales_month) AS cumulative_running_revenue,
        ROUND(AVG(monthly_revenue) OVER (
            ORDER BY sales_month 
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ), 2) AS trailing_3mo_moving_avg,
        DENSE_RANK() OVER (ORDER BY monthly_revenue DESC) AS month_rank
    FROM monthly_sales
)
-- Layer 3: Growth Metrics
SELECT 
    sales_month,
    total_orders,
    monthly_revenue,
    prev_month_revenue,
    ROUND(monthly_revenue - prev_month_revenue, 2) AS mom_dollar_growth,
    ROUND(100.0 * (monthly_revenue - prev_month_revenue) / NULLIF(prev_month_revenue, 0), 2) AS mom_pct_growth,
    cumulative_running_revenue,
    trailing_3mo_moving_avg,
    month_rank
FROM sales_analytics
ORDER BY sales_month;
\"\"\")"""))

    # Section 39: Case Study 4 - Customer Retention
    cells.append(('markdown', """---

## 39. Case Study 4: Customer Retention & Repurchase Velocity

**Business Question**: Growth Marketing needs to analyze the time elapsed between customer purchases:
* Identify First Order Date and Second Order Date
* Calculate days elapsed between 1st and 2nd purchase
* Categorize repeat customers vs. single-order drop-offs"""))

    cells.append(('code', """run_query(\"\"\"
WITH sequenced_orders AS (
    -- Layer 1: Sequence each customer's completed orders
    SELECT 
        customer_id,
        order_id,
        order_date,
        ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS order_sequence_num,
        LAG(order_date, 1) OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS prev_order_date
    FROM orders
    WHERE status = 'Completed'
),
repeat_order_gap AS (
    -- Layer 2: Isolate first and second orders
    SELECT 
        customer_id,
        MAX(CASE WHEN order_sequence_num = 1 THEN order_date END) AS first_order_date,
        MAX(CASE WHEN order_sequence_num = 2 THEN order_date END) AS second_order_date,
        MAX(order_sequence_num) AS total_orders_lifetime
    FROM sequenced_orders
    GROUP BY customer_id
)
SELECT 
    c.customer_id,
    c.customer_name,
    c.customer_segment,
    rog.total_orders_lifetime,
    rog.first_order_date,
    rog.second_order_date,
    CASE 
        WHEN rog.second_order_date IS NOT NULL THEN 
            CAST(ROUND(JULIANDAY(rog.second_order_date) - JULIANDAY(rog.first_order_date)) AS INT)
        ELSE NULL
    END AS days_between_first_and_second_order,
    CASE 
        WHEN rog.total_orders_lifetime >= 2 THEN 'Repeat Buyer'
        ELSE 'One-and-Done Buyer'
    END AS buyer_cohort
FROM customers c
JOIN repeat_order_gap rog ON c.customer_id = rog.customer_id
ORDER BY days_between_first_and_second_order ASC NULLS LAST
LIMIT 20;
\"\"\")"""))

    # Section 40: Case Study 5 - Suspicious Activity
    cells.append(('markdown', """---

## 40. Case Study 5: Rule-Based Suspicious Activity Detection

> **Mandatory Disclaimer**:  
> *SQL queries detect mathematical deviations and rule-based threshold breaches. They generate diagnostic investigation signals; they do not by themselves constitute a determination of fraud.*

**Business Question**: Risk & Fraud Operations needs an automated surveillance query identifying:
1. **Rapid Transaction Velocity**: Customers placing $\\ge 3$ distinct orders within any 48-hour period.
2. **Extreme Volume Spikes**: Individual transactions exceeding $4.0\\times$ the customer's trailing average."""))

    cells.append(('code', """run_query(\"\"\"
WITH order_values AS (
    SELECT 
        o.order_id,
        o.customer_id,
        o.order_date,
        o.status,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_total
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
      AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY o.order_id, o.customer_id, o.order_date, o.status
),
velocity_signals AS (
    SELECT 
        ov.*,
        -- Previous order date for velocity gap
        LAG(ov.order_date, 1) OVER (PARTITION BY ov.customer_id ORDER BY ov.order_date, ov.order_id) AS prev_date_1,
        LAG(ov.order_date, 2) OVER (PARTITION BY ov.customer_id ORDER BY ov.order_date, ov.order_id) AS prev_date_2,
        -- Historical customer benchmark
        ROUND(AVG(ov.order_total) OVER (PARTITION BY ov.customer_id), 2) AS customer_avg_spend
    FROM order_values ov
)
SELECT 
    vs.order_id,
    vs.customer_id,
    c.customer_name,
    vs.order_date,
    vs.order_total,
    vs.customer_avg_spend,
    ROUND(vs.order_total / NULLIF(vs.customer_avg_spend, 0), 2) AS spend_ratio,
    CAST(ROUND(JULIANDAY(vs.order_date) - JULIANDAY(vs.prev_date_2)) AS INT) AS days_for_last_3_orders,
    CASE 
        WHEN vs.prev_date_2 IS NOT NULL AND (JULIANDAY(vs.order_date) - JULIANDAY(vs.prev_date_2)) <= 2 THEN 'VELOCITY WARNING: >= 3 Orders in 48h'
        WHEN vs.order_total >= 4.0 * vs.customer_avg_spend AND vs.order_total > 1000.0 THEN 'SPEND WARNING: Order > 4x Customer Avg'
        ELSE 'Review Signal'
    END AS risk_flag
FROM velocity_signals vs
JOIN customers c ON vs.customer_id = c.customer_id
WHERE (vs.prev_date_2 IS NOT NULL AND (JULIANDAY(vs.order_date) - JULIANDAY(vs.prev_date_2)) <= 2)
   OR (vs.order_total >= 4.0 * vs.customer_avg_spend AND vs.order_total > 1000.0)
ORDER BY vs.order_total DESC;
\"\"\")"""))

    # Section 41: Case Study 6 - Employee Hierarchy
    cells.append(('markdown', """---

## 41. Case Study 6: Comprehensive Organizational Hierarchy & Descendant Rollup

**Business Question**: Human Resources requires a complete organizational mapping calculating:
* Hierarchy depth from CEO
* Full manager breadcrumb chain
* Direct reports count
* Total transitive descendant count (all subordinates in downstream reporting tree)"""))

    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE employee_tree AS (
    -- Anchor: CEO
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        department,
        salary,
        0 AS depth,
        CAST(employee_name AS TEXT) AS mgmt_chain
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    -- Recursive: Downward expansion
    SELECT 
        e.employee_id,
        e.employee_name,
        e.manager_id,
        e.department,
        e.salary,
        et.depth + 1,
        et.mgmt_chain || ' -> ' || e.employee_name
    FROM employees e
    JOIN employee_tree et ON e.manager_id = et.employee_id
    WHERE e.salary > 0
),
-- Downward descendant calculation using a second recursive CTE
recursive_descendants AS (
    -- Anchor: All valid manager-employee relationships
    SELECT 
        manager_id AS ancestor_id,
        employee_id AS descendant_id
    FROM employees
    WHERE manager_id IS NOT NULL AND salary > 0

    UNION ALL

    -- Recursive: Follow child's reports
    SELECT 
        rd.ancestor_id,
        e.employee_id AS descendant_id
    FROM recursive_descendants rd
    JOIN employees e ON rd.descendant_id = e.manager_id
    WHERE e.salary > 0
),
descendant_summary AS (
    SELECT 
        ancestor_id,
        COUNT(descendant_id) AS total_descendant_count
    FROM recursive_descendants
    GROUP BY ancestor_id
),
direct_reports_summary AS (
    SELECT 
        manager_id,
        COUNT(employee_id) AS direct_reports_count
    FROM employees
    WHERE manager_id IS NOT NULL AND salary > 0
    GROUP BY manager_id
)
SELECT 
    et.employee_id,
    et.employee_name,
    et.department,
    et.depth,
    COALESCE(drs.direct_reports_count, 0) AS direct_reports,
    COALESCE(ds.total_descendant_count, 0) AS total_downstream_reports,
    et.salary,
    et.mgmt_chain
FROM employee_tree et
LEFT JOIN direct_reports_summary drs ON et.employee_id = drs.manager_id
LEFT JOIN descendant_summary ds ON et.employee_id = ds.ancestor_id
ORDER BY et.depth, total_downstream_reports DESC, et.employee_name;
\"\"\")"""))

    # Section 42: Case Study 7 - Data Quality Monitoring
    cells.append(('markdown', """---

## 42. Case Study 7: Enterprise Data Quality Pipeline Monitor

**Business Question**: Construct a production-grade data quality monitor designed to execute inside an automated orchestration DAG (e.g., Apache Airflow, Prefect, or dbt tests).

If any check generates a `'FAIL'` status, the orchestrator halts downstream machine learning feature stores and alerts on-call data engineers."""))

    cells.append(('code', """run_query(\"\"\"
WITH audit_pipeline AS (
    SELECT 
        'customers' AS entity_table,
        'uniqueness_customer_id' AS test_name,
        COUNT(*) - COUNT(DISTINCT customer_id) AS violations,
        COUNT(*) AS row_count
    FROM customers

    UNION ALL

    SELECT 
        'orders' AS entity_table,
        'orphan_orders_check' AS test_name,
        COUNT(*) AS violations,
        (SELECT COUNT(*) FROM orders) AS row_count
    FROM orders o
    LEFT JOIN customers c ON o.customer_id = c.customer_id
    WHERE c.customer_id IS NULL

    UNION ALL

    SELECT 
        'order_items' AS entity_table,
        'orphan_items_order_check' AS test_name,
        COUNT(*) AS violations,
        (SELECT COUNT(*) FROM order_items) AS row_count
    FROM order_items oi
    LEFT JOIN orders o ON oi.order_id = o.order_id
    WHERE o.order_id IS NULL

    UNION ALL

    SELECT 
        'order_items' AS entity_table,
        'orphan_items_product_check' AS test_name,
        COUNT(*) AS violations,
        (SELECT COUNT(*) FROM order_items) AS row_count
    FROM order_items oi
    LEFT JOIN products p ON oi.product_id = p.product_id
    WHERE p.product_id IS NULL

    UNION ALL

    SELECT 
        'products' AS entity_table,
        'positive_price_check' AS test_name,
        COUNT(*) AS violations,
        (SELECT COUNT(*) FROM products) AS row_count
    FROM products
    WHERE price <= 0

    UNION ALL

    SELECT 
        'order_items' AS entity_table,
        'valid_quantity_and_discount' AS test_name,
        COUNT(*) AS violations,
        (SELECT COUNT(*) FROM order_items) AS row_count
    FROM order_items
    WHERE quantity <= 0 OR discount < 0.0 OR discount > 1.0
)
SELECT 
    entity_table,
    test_name,
    violations,
    row_count,
    ROUND(100.0 * violations / NULLIF(row_count, 0), 3) AS violation_rate_pct,
    CASE 
        WHEN violations = 0 THEN 'PASS'
        WHEN (100.0 * violations / row_count) <= 0.5 THEN 'WARNING'
        ELSE 'FAIL - BLOCK PIPELINE'
    END AS execution_gate
FROM audit_pipeline
ORDER BY violations DESC;
\"\"\")"""))

    # Section 43: Case Study 8 - KPI Dashboard Dataset
    cells.append(('markdown', """---

## 43. Case Study 8: Executive Business KPI Dashboard Dataset

**Business Question**: Prepare a unified, pre-aggregated KPI mart suitable for ingestion into Power BI, Tableau, or a downstream Python machine learning feature store.

### Executive Metrics Computed:
* Total Enterprise Revenue & Total Completed Orders
* Average Order Value (AOV)
* Active Customer Count & Repeat Customer Conversion Rate
* Top Revenue-Generating Product Category
* Month-over-Month Revenue Velocity Growth Rate"""))

    cells.append(('code', """run_query(\"\"\"
WITH financial_base AS (
    SELECT 
        o.order_id,
        o.customer_id,
        o.order_date,
        STRFTIME('%Y-%m', o.order_date) AS order_month,
        SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS order_revenue,
        SUM(oi.quantity) AS order_units
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
      AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY o.order_id, o.customer_id, o.order_date
),
monthly_metrics AS (
    SELECT 
        order_month,
        SUM(order_revenue) AS monthly_rev,
        LAG(SUM(order_revenue), 1) OVER (ORDER BY order_month) AS prev_month_rev
    FROM financial_base
    GROUP BY order_month
),
customer_repeat_rates AS (
    SELECT 
        COUNT(DISTINCT customer_id) AS total_active_customers,
        COUNT(DISTINCT CASE WHEN order_count >= 2 THEN customer_id END) AS repeat_customers
    FROM (
        SELECT customer_id, COUNT(order_id) AS order_count
        FROM financial_base
        GROUP BY customer_id
    )
),
top_category AS (
    SELECT 
        p.category,
        SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS cat_rev
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.status = 'Completed' AND p.price > 0
    GROUP BY p.category
    ORDER BY cat_rev DESC
    LIMIT 1
)
SELECT 
    ROUND((SELECT SUM(order_revenue) FROM financial_base), 2) AS total_enterprise_revenue,
    (SELECT COUNT(*) FROM financial_base) AS total_completed_orders,
    ROUND((SELECT AVG(order_revenue) FROM financial_base), 2) AS overall_avg_order_value,
    (SELECT total_active_customers FROM customer_repeat_rates) AS active_customer_base,
    (SELECT repeat_customers FROM customer_repeat_rates) AS repeat_customer_base,
    ROUND(100.0 * (SELECT repeat_customers FROM customer_repeat_rates) / 
          (SELECT total_active_customers FROM customer_repeat_rates), 2) AS repeat_customer_rate_pct,
    (SELECT category FROM top_category) AS top_performing_category,
    ROUND((SELECT cat_rev FROM top_category), 2) AS top_category_revenue,
    ROUND(AVG(100.0 * (mm.monthly_rev - mm.prev_month_rev) / NULLIF(mm.prev_month_rev, 0)), 2) AS avg_monthly_growth_rate_pct
FROM monthly_metrics mm;
\"\"\")"""))

    return cells
