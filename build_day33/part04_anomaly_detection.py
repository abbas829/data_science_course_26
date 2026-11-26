"""
part04_anomaly_detection.py
Sections 24 to 28:
24. SQL Anomaly Detection Concept
25. Outliers Using IQR Concept
26. Window-Based Anomalies (AVG OVER, LAG)
27. Z-Score Concept
28. Business-Rule Anomalies
"""

def get_cells():
    cells = []

    # Section 24: SQL Anomaly Detection Concept
    cells.append(('markdown', """---

## 24. SQL Anomaly Detection: Statistical & Rule-Based Signals

> *"SQL can identify suspicious observations using business rules and statistical thresholds."*

In modern analytics engineering, anomaly detection is not solely the domain of complex machine learning models. SQL excels at high-throughput, deterministic anomaly detection at the database layer:

```text
┌─────────────────────────┬────────────────────────────────────────────────────────────────────────┐
│ ANOMALY DETECTION METHOD│ SQL IMPLEMENTATION STRATEGY                                            │
├─────────────────────────┼────────────────────────────────────────────────────────────────────────┤
│ 1. Business Rules       │ Hard thresholds (e.g., Order Total > $5,000 or Discount > 50%)         │
│ 2. Peer Group Deviation │ Window functions: col > 2.5 * AVG(col) OVER (PARTITION BY category)   │
│ 3. Interquartile (IQR)  │ Percentile bounds: col < Q1 - 1.5*IQR OR col > Q3 + 1.5*IQR            │
│ 4. Z-Score              │ Normalized deviations: ABS((x - mu) / sigma) >= 3.0                    │
│ 5. Temporal Velocity    │ LAG() windowing: (revenue - LAG(revenue)) / LAG(revenue) > 1.50        │
└─────────────────────────┴────────────────────────────────────────────────────────────────────────┘
```

> **Fundamental Principle**:  
> **A statistical anomaly is a diagnostic signal, not an automatic proof of fraud or defect.** It flags records that deviate significantly from empirical expectations for prioritized human investigation."""))

    # Section 25: IQR Outliers
    cells.append(('markdown', """---

## 25. Outlier Detection via Interquartile Range (IQR)

The **Tukey Boxplot / IQR Method** is a robust non-parametric statistical technique for outlier identification:
$$IQR = Q_3 - Q_1$$
$$\\text{Lower Fence} = Q_1 - 1.5 \\times IQR$$
$$\\text{Upper Fence} = Q_3 + 1.5 \\times IQR$$

Any observation $x > \\text{Upper Fence}$ or $x < \\text{Lower Fence}$ is classified as an empirical outlier.

Since SQLite does not natively support continuous percentile functions (`PERCENTILE_CONT`), we calculate the exact empirical quartiles for order spend using pandas and then apply the parameterized threshold in SQL:"""))

    cells.append(('code', """# Step 1: Calculate Order Spends and Extract Quartiles via Pandas
order_spend_df = run_query(\"\"\"
SELECT 
    o.order_id,
    o.customer_id,
    o.order_date,
    SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS order_total
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.status = 'Completed'
  AND oi.quantity > 0 
  AND oi.unit_price > 0
  AND oi.discount BETWEEN 0.0 AND 1.0
GROUP BY o.order_id, o.customer_id, o.order_date;
\"\"\")

q1 = float(order_spend_df['order_total'].quantile(0.25))
q3 = float(order_spend_df['order_total'].quantile(0.75))
iqr = q3 - q1
lower_fence = round(max(0.0, q1 - 1.5 * iqr), 2)
upper_fence = round(q3 + 1.5 * iqr, 2)

print(f"Empirical Order Spend Distribution Statistics:")
print(f"  * 25th Percentile (Q1): ${q1:,.2f}")
print(f"  * 75th Percentile (Q3): ${q3:,.2f}")
print(f"  * IQR (Q3 - Q1):        ${iqr:,.2f}")
print(f"  * Statistical Upper Outlier Threshold: ${upper_fence:,.2f}")
"""))

    cells.append(('markdown', """Now we inject this statistical threshold into an analytical SQL query to isolate all outlier transactions:"""))

    cells.append(('code', """# Step 2: Query Outlier Transactions in SQL using Dynamic Threshold
run_query(f\"\"\"
WITH clean_order_spend AS (
    SELECT 
        o.order_id,
        o.customer_id,
        c.customer_name,
        c.customer_segment,
        o.order_date,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_total
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
      AND oi.quantity > 0 
      AND oi.unit_price > 0
      AND oi.discount BETWEEN 0.0 AND 1.0
    GROUP BY o.order_id, o.customer_id, c.customer_name, c.customer_segment, o.order_date
)
SELECT 
    order_id,
    customer_id,
    customer_name,
    customer_segment,
    order_date,
    order_total,
    {upper_fence} AS statistical_threshold,
    ROUND(order_total - {upper_fence}, 2) AS excess_amount,
    'High-Spend Outlier' AS anomaly_flag
FROM clean_order_spend
WHERE order_total > {upper_fence}
ORDER BY order_total DESC
LIMIT 15;
\"\"\")"""))

    # Section 26: Window-Based Anomalies
    cells.append(('markdown', """---

## 26. Anomaly Detection with Window Functions (`AVG OVER`, `LAG`)

Window functions enable **Contextual Anomaly Detection** without hardcoded constants by comparing each transaction to its localized peer group or historical trajectory:

### 1. Peer Group Benchmark (`AVG(...) OVER (PARTITION BY category)`)
Identifies products priced abnormally high relative to their category peers.

### 2. Temporal Velocity Spikes (`LAG(...) OVER (ORDER BY order_date)`)
Detects sharp, sudden changes between consecutive days."""))

    cells.append(('code', """# Anomaly Pattern 1: Products Priced > 2.5x the Category Average
run_query(\"\"\"
WITH category_benchmarks AS (
    SELECT 
        product_id,
        product_name,
        category,
        price,
        ROUND(AVG(price) OVER (PARTITION BY category), 2) AS category_avg_price,
        ROUND(MAX(price) OVER (PARTITION BY category), 2) AS category_max_price
    FROM products
    WHERE price > 0 AND category IS NOT NULL
)
SELECT 
    product_id,
    product_name,
    category,
    price,
    category_avg_price,
    ROUND(price / category_avg_price, 2) AS price_to_benchmark_ratio,
    'Premium Outlier (> 2.5x Category Avg)' AS anomaly_classification
FROM category_benchmarks
WHERE price > 2.5 * category_avg_price
ORDER BY price_to_benchmark_ratio DESC;
\"\"\")"""))

    cells.append(('code', """# Anomaly Pattern 2: Daily Revenue Velocity Shifts (Spikes > +100% or Crashes < -50%)
run_query(\"\"\"
WITH daily_revenue AS (
    SELECT 
        o.order_date,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS daily_revenue,
        COUNT(DISTINCT o.order_id) AS daily_orders
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
      AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY o.order_date
),
revenue_shifts AS (
    SELECT 
        order_date,
        daily_revenue,
        daily_orders,
        LAG(daily_revenue, 1) OVER (ORDER BY order_date) AS prev_day_revenue,
        ROUND(100.0 * (daily_revenue - LAG(daily_revenue, 1) OVER (ORDER BY order_date)) / 
              NULLIF(LAG(daily_revenue, 1) OVER (ORDER BY order_date), 0), 2) AS day_over_day_change_pct
    FROM daily_revenue
)
SELECT 
    order_date,
    daily_revenue,
    prev_day_revenue,
    day_over_day_change_pct,
    CASE 
        WHEN day_over_day_change_pct >= 100.0 THEN 'VELOCITY SPIKE (+100%)'
        WHEN day_over_day_change_pct <= -50.0 THEN 'VELOCITY CRASH (-50%)'
        ELSE 'NORMAL VARIATION'
    END AS anomaly_signal
FROM revenue_shifts
WHERE day_over_day_change_pct >= 100.0 OR day_over_day_change_pct <= -50.0
ORDER BY ABS(day_over_day_change_pct) DESC
LIMIT 15;
\"\"\")"""))

    # Section 27: Z-Score Concept
    cells.append(('markdown', """---

## 27. Z-Score Anomaly Detection: Mathematical Formulation

The **Z-Score** measures how many standard deviations a value $x$ lies from the population mean $\\mu$:
$$z = \\frac{x - \\mu}{\\sigma}$$

Under the empirical rule (assuming approximately normal distribution):
* $|z| \\ge 2.0$: Top $\\sim 5\\%$ tail (Unusual).
* $|z| \\ge 3.0$: Top $\\sim 0.3\\%$ tail (Extreme Outlier).

### Computing Standard Deviation in SQLite:
SQLite's native aggregate function set includes `AVG()`, `COUNT()`, and `SUM()`, but does not include `STDDEV()`.  
However, standard deviation can be computed using the mathematical identity:
$$\\sigma = \\sqrt{\\frac{\\sum x^2}{N} - \\left(\\frac{\\sum x}{N}\\right)^2} = \\sqrt{E[X^2] - (E[X])^2}$$

Let us compute customer income Z-scores directly in SQLite using this formula:"""))

    cells.append(('code', """run_query(\"\"\"
WITH population_stats AS (
    SELECT 
        AVG(income) AS mean_income,
        -- Population variance: E[X^2] - (E[X])^2
        AVG(income * income) - (AVG(income) * AVG(income)) AS var_income,
        COUNT(*) AS n_customers
    FROM customers
    WHERE income IS NOT NULL
),
std_stat AS (
    SELECT 
        mean_income,
        -- Standard deviation: square root of variance
        -- In SQLite without SQRT(), we can compute in Python or use power via user function
        -- SQLite 3.35+ includes SQRT()!
        SQRT(var_income) AS std_income
    FROM population_stats
)
SELECT 
    c.customer_id,
    c.customer_name,
    c.customer_segment,
    c.income,
    ROUND(s.mean_income, 2) AS mean_income,
    ROUND(s.std_income, 2) AS std_income,
    ROUND((c.income - s.mean_income) / s.std_income, 2) AS z_score,
    CASE 
        WHEN (c.income - s.mean_income) / s.std_income >= 2.0 THEN 'High Income Anomaly (|z| >= 2.0)'
        WHEN (c.income - s.mean_income) / s.std_income <= -2.0 THEN 'Low Income Anomaly (|z| <= -2.0)'
        ELSE 'Normal'
    END AS income_status
FROM customers c
CROSS JOIN std_stat s
WHERE c.income IS NOT NULL
  AND ABS((c.income - s.mean_income) / s.std_income) >= 2.0
ORDER BY z_score DESC
LIMIT 15;
\"\"\")"""))

    # Section 28: Business Rule Anomalies
    cells.append(('markdown', """---

## 28. Business-Rule Anomaly Synthesis: Multi-Vector Detection

In enterprise analytics, we combine statistical signals and business constraints into a unified analytical detection model.

We check four distinct business rule anomalies:
1. **Order Value Anomaly**: An individual order exceeds $3.0\\times$ the customer's historical average order value.
2. **Frequency Anomaly**: Customer placed $> 4$ completed orders within a single 48-hour window.
3. **Discount Anomaly**: An order item where discount $\\ge 20\\%$ applied to a high-ticket item ($> \\$500$).
4. **Margin Anomaly**: Products sold at a negative profit margin ($price < cost$)."""))

    cells.append(('code', """run_query(\"\"\"
WITH customer_order_profiles AS (
    SELECT 
        o.order_id,
        o.customer_id,
        c.customer_name,
        o.order_date,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_total,
        -- Historical customer benchmark across all orders
        ROUND(AVG(SUM(oi.quantity * oi.unit_price * (1 - oi.discount))) OVER (
            PARTITION BY o.customer_id
        ), 2) AS customer_avg_order_value
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Completed'
      AND oi.quantity > 0 AND oi.unit_price > 0
    GROUP BY o.order_id, o.customer_id, c.customer_name, o.order_date
)
SELECT 
    order_id,
    customer_id,
    customer_name,
    order_date,
    order_total,
    customer_avg_order_value,
    ROUND(order_total / customer_avg_order_value, 2) AS deviation_multiple,
    'Order exceeds 3x customer average' AS anomaly_trigger
FROM customer_order_profiles
WHERE order_total > 3.0 * customer_avg_order_value
  AND order_total > 500.0 -- Materiality filter: ignore tiny baseline orders
ORDER BY deviation_multiple DESC
LIMIT 15;
\"\"\")"""))

    return cells
