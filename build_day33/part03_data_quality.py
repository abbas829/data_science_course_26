"""
part03_data_quality.py
Sections 16 to 23:
16. Data Quality Framework
17. Missing Values
18. Duplicate Detection
19. Unique Business Keys
20. Referential Integrity
21. Invalid Values
22. Data Quality Scorecard
23. Data Quality Mini Project (E-Commerce Data Quality Audit)
"""

def get_cells():
    cells = []

    # Section 16: Data Quality Framework
    cells.append(('markdown', """---

## 16. The SQL Data Quality Engineering Framework

In enterprise analytics, **Garbage In = Garbage Out**. Machine learning models, executive dashboards, and financial forecasts are only as dependable as the underlying database records.

A senior analytics engineer never assumes an upstream table is clean. We enforce the **7 Dimensions of Data Quality**:

```text
┌─────────────────────────┬────────────────────────────────────────────────────────────────────────┐
│ DIMENSION               │ CORE QUESTION & SQL VERIFICATION PATTERN                               │
├─────────────────────────┼────────────────────────────────────────────────────────────────────────┤
│ 1. Completeness         │ Are required values populated? (SUM(CASE WHEN col IS NULL THEN 1...)) │
│ 2. Uniqueness           │ Are entities duplicated? (GROUP BY business_key HAVING COUNT(*) > 1)   │
│ 3. Validity             │ Do values respect domains & bounds? (WHERE price < 0 OR age > 120)     │
│ 4. Consistency          │ Do formats and encodings match? (WHERE city != TRIM(LOWER(city)))      │
│ 5. Accuracy             │ Do values reflect ground truth? (WHERE cost > price OR discount > 1.0) │
│ 6. Referential Integrity│ Do foreign keys resolve to parents? (LEFT JOIN parent WHERE p.id IS NULL)│
│ 7. Timeliness           │ Are timestamps logically valid? (WHERE order_date > CURRENT_DATE)      │
└─────────────────────────┴────────────────────────────────────────────────────────────────────────┘
```"""))

    # Section 17: Missing Values
    cells.append(('markdown', """---

## 17. Missing Value Audits (`NULL` Detection Engine)

In SQL, `NULL` represents unknown or missing information. Unlike zeroes or empty strings, `NULL` propagates through arithmetic and yields `UNKNOWN` in Boolean predicates.

To compute missingness rates across multiple attributes in a single pass without running separate queries, use conditional aggregation:
```sql
SUM(CASE WHEN column_name IS NULL THEN 1 ELSE 0 END) AS missing_count,
ROUND(100.0 * SUM(CASE WHEN column_name IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS missing_pct
```

Let us audit missing values across customers, orders, and products:"""))

    cells.append(('code', """run_query(\"\"\"
SELECT 
    'customers' AS table_name,
    'city' AS column_name,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN city IS NULL THEN 1 ELSE 0 END) AS missing_rows,
    ROUND(100.0 * SUM(CASE WHEN city IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS missing_pct
FROM customers
UNION ALL
SELECT 
    'customers' AS table_name,
    'income' AS column_name,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN income IS NULL THEN 1 ELSE 0 END) AS missing_rows,
    ROUND(100.0 * SUM(CASE WHEN income IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS missing_pct
FROM customers
UNION ALL
SELECT 
    'orders' AS table_name,
    'status' AS column_name,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN status IS NULL THEN 1 ELSE 0 END) AS missing_rows,
    ROUND(100.0 * SUM(CASE WHEN status IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS missing_pct
FROM orders
UNION ALL
SELECT 
    'orders' AS table_name,
    'shipping_city' AS column_name,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN shipping_city IS NULL THEN 1 ELSE 0 END) AS missing_rows,
    ROUND(100.0 * SUM(CASE WHEN shipping_city IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS missing_pct
FROM orders
UNION ALL
SELECT 
    'products' AS table_name,
    'category' AS column_name,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN category IS NULL THEN 1 ELSE 0 END) AS missing_rows,
    ROUND(100.0 * SUM(CASE WHEN category IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS missing_pct
FROM products;
\"\"\")"""))

    # Section 18: Duplicate Detection
    cells.append(('markdown', """---

## 18. Duplicate Detection & Key Granularity

> **Critical Principle**:  
> Duplicate detection must be evaluated against the **Business Key** (the natural attributes defining uniqueness), not blindly against every column or an auto-incrementing surrogate ID.

If an application generates a new surrogate `customer_id` for an existing user registering twice with the identical name, gender, and signup date, `COUNT(DISTINCT customer_id)` will fail to catch the duplicate!

Let us query our `customers` table to identify business-key duplicates:"""))

    cells.append(('code', """run_query(\"\"\"
SELECT 
    customer_name,
    gender,
    signup_date,
    COUNT(*) AS occurrences,
    GROUP_CONCAT(customer_id, ', ') AS duplicate_customer_ids
FROM customers
GROUP BY customer_name, gender, signup_date
HAVING COUNT(*) > 1;
\"\"\")"""))

    # Section 19: Unique Business Keys
    cells.append(('markdown', """---

## 19. Understanding Business Keys vs Surrogate Keys

```text
┌──────────────────┬───────────────────────────────────────────┬─────────────────────────────────┐
│ KEY TYPE         │ DEFINITION                                │ EXAMPLE IN OUR SCHEMA           │
├──────────────────┼───────────────────────────────────────────┼─────────────────────────────────┤
│ Primary Key      │ Column uniquely identifying row physically│ customers.customer_id           │
│ Surrogate Key    │ Synthetic auto-increment or UUID          │ order_items.order_item_id       │
│ Natural Key      │ Attribute existing in physical world      │ Tax ID, Passport, Email Address │
│ Composite Key    │ Multi-column combination defining unique  │ (order_id, product_id) in items │
└──────────────────┴───────────────────────────────────────────┴─────────────────────────────────┘
```

Let us verify whether `(order_id, product_id)` is strictly unique within `order_items`:"""))

    cells.append(('code', """run_query(\"\"\"
SELECT 
    order_id,
    product_id,
    COUNT(*) AS pair_frequency
FROM order_items
GROUP BY order_id, product_id
HAVING COUNT(*) > 1;
\"\"\")"""))

    # Section 20: Referential Integrity
    cells.append(('markdown', """---

## 20. Referential Integrity & Orphan Record Audits

**Referential Integrity** guarantees that relationships between tables remain consistent: any foreign key value must correspond to a valid primary key in the parent table.

When parent records are deleted or upstream syncs drop packets, **Orphan Records** emerge.
The universal SQL pattern for orphan detection is:
```sql
SELECT c.*
FROM child_table c
LEFT JOIN parent_table p ON c.foreign_key = p.primary_key
WHERE p.primary_key IS NULL;
```

Let us audit orphan records across our database:"""))

    cells.append(('code', """run_query(\"\"\"
-- 1. Orders without a valid Customer
SELECT 
    'orders -> customers' AS relationship,
    o.order_id,
    o.customer_id AS invalid_foreign_key,
    o.order_date
FROM orders o
LEFT JOIN customers c ON o.customer_id = c.customer_id
WHERE c.customer_id IS NULL;
\"\"\")"""))

    cells.append(('code', """run_query(\"\"\"
-- 2. Order Items without a valid Order Header
SELECT 
    'order_items -> orders' AS relationship,
    oi.order_item_id,
    oi.order_id AS invalid_order_id,
    oi.product_id
FROM order_items oi
LEFT JOIN orders o ON oi.order_id = o.order_id
WHERE o.order_id IS NULL;
\"\"\")"""))

    cells.append(('code', """run_query(\"\"\"
-- 3. Order Items without a valid Product
SELECT 
    'order_items -> products' AS relationship,
    oi.order_item_id,
    oi.order_id,
    oi.product_id AS invalid_product_id
FROM order_items oi
LEFT JOIN products p ON oi.product_id = p.product_id
WHERE p.product_id IS NULL;
\"\"\")"""))

    cells.append(('code', """run_query(\"\"\"
-- 4. Employees with non-existent Managers (excluding the CEO where manager_id IS NULL)
SELECT 
    'employees -> managers' AS relationship,
    e.employee_id,
    e.employee_name,
    e.manager_id AS invalid_manager_id
FROM employees e
LEFT JOIN employees mgr ON e.manager_id = mgr.employee_id
WHERE e.manager_id IS NOT NULL 
  AND mgr.employee_id IS NULL;
\"\"\")"""))

    # Section 21: Invalid Values
    cells.append(('markdown', """---

## 21. Value Validity: Boundary & Range Audits

Domain constraints enforce business reality:
* Prices, quantities, and salaries cannot be negative.
* Discount percentages must fall strictly between $0.00$ and $1.00$ ($0\\% - 100\\%$).
* Human customer ages must fall between $18$ and $120$.
* Order dates cannot be in the distant future.

Let us write queries detecting out-of-bounds records:"""))

    cells.append(('code', """run_query(\"\"\"
-- Invalid Product Prices (price <= 0)
SELECT 
    'Invalid Price' AS issue_type,
    product_id,
    product_name,
    price,
    cost
FROM products
WHERE price <= 0;
\"\"\")"""))

    cells.append(('code', """run_query(\"\"\"
-- Invalid Discounts (< 0 or > 1.0) and Negative Quantities
SELECT 
    'Invalid Item Parameters' AS issue_type,
    order_item_id,
    order_id,
    product_id,
    quantity,
    discount
FROM order_items
WHERE quantity <= 0 OR discount < 0.0 OR discount > 1.0;
\"\"\")"""))

    cells.append(('code', """run_query(\"\"\"
-- Impossible Customer Ages (< 18 or > 120)
SELECT 
    'Impossible Age' AS issue_type,
    customer_id,
    customer_name,
    age
FROM customers
WHERE age < 18 OR age > 120;
\"\"\")"""))

    cells.append(('code', """run_query(\"\"\"
-- Invalid Employee Salaries (salary <= 0)
SELECT 
    'Invalid Salary' AS issue_type,
    employee_id,
    employee_name,
    department,
    salary
FROM employees
WHERE salary <= 0;
\"\"\")"""))

    # Section 22: Data Quality Scorecard
    cells.append(('markdown', """---

## 22. Automated Data Quality Scorecard Engine

In professional analytics, ad-hoc exploratory queries are codified into an automated **Data Quality Scorecard**.

The scorecard produces a standardized schema:
$$\\text{Scorecard Schema} = [\\text{check\\_name}, \\text{table\\_name}, \\text{failed\\_rows}, \\text{total\\_rows}, \\text{failure\\_rate\\_pct}, \\text{status}]$$

Status thresholds are defined by Service Level Agreements (SLAs):
* **`PASS`**: $0.0\\%$ failure rate.
* **`WARNING`**: $> 0.0\\%$ but $\\le 1.0\\%$ failure rate.
* **`FAIL`**: $> 1.0\\%$ failure rate."""))

    cells.append(('code', """run_query(\"\"\"
WITH dq_checks AS (
    -- Check 1: Customer Null City
    SELECT 
        'Customer Missing City' AS check_name,
        'customers' AS table_name,
        SUM(CASE WHEN city IS NULL THEN 1 ELSE 0 END) AS failed_rows,
        COUNT(*) AS total_rows
    FROM customers

    UNION ALL

    -- Check 2: Customer Impossible Age
    SELECT 
        'Customer Impossible Age' AS check_name,
        'customers' AS table_name,
        SUM(CASE WHEN age < 18 OR age > 120 THEN 1 ELSE 0 END) AS failed_rows,
        COUNT(*) AS total_rows
    FROM customers

    UNION ALL

    -- Check 3: Product Negative Price
    SELECT 
        'Product Negative Price' AS check_name,
        'products' AS table_name,
        SUM(CASE WHEN price <= 0 THEN 1 ELSE 0 END) AS failed_rows,
        COUNT(*) AS total_rows
    FROM products

    UNION ALL

    -- Check 4: Product Missing Category
    SELECT 
        'Product Missing Category' AS check_name,
        'products' AS table_name,
        SUM(CASE WHEN category IS NULL THEN 1 ELSE 0 END) AS failed_rows,
        COUNT(*) AS total_rows
    FROM products

    UNION ALL

    -- Check 5: Order Items Negative Quantity
    SELECT 
        'Order Items Negative Quantity' AS check_name,
        'order_items' AS table_name,
        SUM(CASE WHEN quantity <= 0 THEN 1 ELSE 0 END) AS failed_rows,
        COUNT(*) AS total_rows
    FROM order_items

    UNION ALL

    -- Check 6: Order Items Invalid Discount
    SELECT 
        'Order Items Invalid Discount' AS check_name,
        'order_items' AS table_name,
        SUM(CASE WHEN discount < 0 OR discount > 1.0 THEN 1 ELSE 0 END) AS failed_rows,
        COUNT(*) AS total_rows
    FROM order_items

    UNION ALL

    -- Check 7: Orders Missing Status
    SELECT 
        'Orders Missing Status' AS check_name,
        'orders' AS table_name,
        SUM(CASE WHEN status IS NULL THEN 1 ELSE 0 END) AS failed_rows,
        COUNT(*) AS total_rows
    FROM orders

    UNION ALL

    -- Check 8: Employee Negative Salary
    SELECT 
        'Employee Negative Salary' AS check_name,
        'employees' AS table_name,
        SUM(CASE WHEN salary <= 0 THEN 1 ELSE 0 END) AS failed_rows,
        COUNT(*) AS total_rows
    FROM employees
)
SELECT 
    check_name,
    table_name,
    failed_rows,
    total_rows,
    ROUND(100.0 * failed_rows / total_rows, 3) AS failure_rate_pct,
    CASE 
        WHEN failed_rows = 0 THEN 'PASS'
        WHEN (100.0 * failed_rows / total_rows) <= 1.0 THEN 'WARNING'
        ELSE 'FAIL'
    END AS audit_status
FROM dq_checks
ORDER BY failure_rate_pct DESC;
\"\"\")"""))

    # Section 23: Data Quality Mini Project
    cells.append(('markdown', """---

## 23. Mini Project: Comprehensive E-Commerce Data Quality Audit

We now synthesize our validation logic into an enterprise **Data Quality Audit Engine** that monitors 10 distinct failure vectors across all 6 tables and compiles an executive summary scorecard."""))

    cells.append(('code', """run_query(\"\"\"
WITH audit_manifest AS (
    -- 1. Duplicate Customers by Natural Key
    SELECT 
        'Uniqueness' AS dimension,
        'customers' AS target_table,
        'Duplicate Customer Natural Keys' AS check_description,
        (SELECT COUNT(*) FROM (
            SELECT customer_name, gender, signup_date
            FROM customers
            GROUP BY customer_name, gender, signup_date
            HAVING COUNT(*) > 1
        )) AS failed_records,
        (SELECT COUNT(*) FROM customers) AS total_records

    UNION ALL

    -- 2. Null Customer Demographics
    SELECT 
        'Completeness' AS dimension,
        'customers' AS target_table,
        'NULL City or Income Values' AS check_description,
        (SELECT COUNT(*) FROM customers WHERE city IS NULL OR income IS NULL),
        (SELECT COUNT(*) FROM customers)

    UNION ALL

    -- 3. Customer Age Bounds
    SELECT 
        'Validity' AS dimension,
        'customers' AS target_table,
        'Age Outside Valid Range (18-120)' AS check_description,
        (SELECT COUNT(*) FROM customers WHERE age < 18 OR age > 120),
        (SELECT COUNT(*) FROM customers)

    UNION ALL

    -- 4. Orphan Orders (Missing Customer)
    SELECT 
        'Referential Integrity' AS dimension,
        'orders' AS target_table,
        'Orphan Orders with No Valid Customer' AS check_description,
        (SELECT COUNT(*) FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id WHERE c.customer_id IS NULL),
        (SELECT COUNT(*) FROM orders)

    UNION ALL

    -- 5. Invalid Order Statuses
    SELECT 
        'Validity' AS dimension,
        'orders' AS target_table,
        'Invalid or Malformed Order Status' AS check_description,
        (SELECT COUNT(*) FROM orders WHERE status NOT IN ('Completed', 'Pending', 'Cancelled', 'Processing') OR status IS NULL),
        (SELECT COUNT(*) FROM orders)

    UNION ALL

    -- 6. Orphan Order Items (Missing Order)
    SELECT 
        'Referential Integrity' AS dimension,
        'order_items' AS target_table,
        'Orphan Items with No Valid Order Header' AS check_description,
        (SELECT COUNT(*) FROM order_items oi LEFT JOIN orders o ON oi.order_id = o.order_id WHERE o.order_id IS NULL),
        (SELECT COUNT(*) FROM order_items)

    UNION ALL

    -- 7. Orphan Order Items (Missing Product)
    SELECT 
        'Referential Integrity' AS dimension,
        'order_items' AS target_table,
        'Orphan Items with No Valid Product' AS check_description,
        (SELECT COUNT(*) FROM order_items oi LEFT JOIN products p ON oi.product_id = p.product_id WHERE p.product_id IS NULL),
        (SELECT COUNT(*) FROM order_items)

    UNION ALL

    -- 8. Non-Positive Product Prices
    SELECT 
        'Validity' AS dimension,
        'products' AS target_table,
        'Product Price <= $0.00' AS check_description,
        (SELECT COUNT(*) FROM products WHERE price <= 0),
        (SELECT COUNT(*) FROM products)

    UNION ALL

    -- 9. Invalid Order Item Quantities or Discounts
    SELECT 
        'Validity' AS dimension,
        'order_items' AS target_table,
        'Quantity <= 0 OR Discount Outside [0, 1]' AS check_description,
        (SELECT COUNT(*) FROM order_items WHERE quantity <= 0 OR discount < 0.0 OR discount > 1.0),
        (SELECT COUNT(*) FROM order_items)

    UNION ALL

    -- 10. Orphan Category Hierarchy Nodes
    SELECT 
        'Referential Integrity' AS dimension,
        'categories' AS target_table,
        'Orphan Categories with Invalid Parent ID' AS check_description,
        (SELECT COUNT(*) FROM categories c LEFT JOIN categories p ON c.parent_category_id = p.category_id WHERE c.parent_category_id IS NOT NULL AND p.category_id IS NULL),
        (SELECT COUNT(*) FROM categories)
)
SELECT 
    dimension,
    target_table,
    check_description,
    failed_records,
    total_records,
    ROUND(100.0 * failed_records / total_records, 3) AS failure_pct,
    CASE 
        WHEN failed_records = 0 THEN 'PASS'
        WHEN (100.0 * failed_records / total_records) <= 1.0 THEN 'WARNING'
        ELSE 'FAIL'
    END AS status
FROM audit_manifest
ORDER BY failed_records DESC;
\"\"\")"""))

    cells.append(('markdown', """### Executive Data Quality Summary
Now we roll up the individual check statuses into a high-level operational health score:"""))

    cells.append(('code', """run_query(\"\"\"
WITH audit_manifest AS (
    SELECT 
        CASE 
            WHEN failed = 0 THEN 'PASS'
            WHEN (100.0 * failed / total) <= 1.0 THEN 'WARNING'
            ELSE 'FAIL'
        END AS status
    FROM (
        SELECT (SELECT COUNT(*) FROM customers WHERE city IS NULL OR income IS NULL) AS failed, (SELECT COUNT(*) FROM customers) AS total
        UNION ALL
        SELECT (SELECT COUNT(*) FROM customers WHERE age < 18 OR age > 120), (SELECT COUNT(*) FROM customers)
        UNION ALL
        SELECT (SELECT COUNT(*) FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id WHERE c.customer_id IS NULL), (SELECT COUNT(*) FROM orders)
        UNION ALL
        SELECT (SELECT COUNT(*) FROM orders WHERE status NOT IN ('Completed', 'Pending', 'Cancelled', 'Processing') OR status IS NULL), (SELECT COUNT(*) FROM orders)
        UNION ALL
        SELECT (SELECT COUNT(*) FROM order_items oi LEFT JOIN orders o ON oi.order_id = o.order_id WHERE o.order_id IS NULL), (SELECT COUNT(*) FROM order_items)
        UNION ALL
        SELECT (SELECT COUNT(*) FROM order_items oi LEFT JOIN products p ON oi.product_id = p.product_id WHERE p.product_id IS NULL), (SELECT COUNT(*) FROM order_items)
        UNION ALL
        SELECT (SELECT COUNT(*) FROM products WHERE price <= 0), (SELECT COUNT(*) FROM products)
        UNION ALL
        SELECT (SELECT COUNT(*) FROM order_items WHERE quantity <= 0 OR discount < 0.0 OR discount > 1.0), (SELECT COUNT(*) FROM order_items)
        UNION ALL
        SELECT (SELECT COUNT(*) FROM categories c LEFT JOIN categories p ON c.parent_category_id = p.category_id WHERE c.parent_category_id IS NOT NULL AND p.category_id IS NULL), (SELECT COUNT(*) FROM categories)
    )
)
SELECT 
    COUNT(*) AS total_checks_evaluated,
    SUM(CASE WHEN status = 'PASS' THEN 1 ELSE 0 END) AS passed_checks,
    SUM(CASE WHEN status = 'WARNING' THEN 1 ELSE 0 END) AS warning_checks,
    SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) AS failed_checks,
    ROUND(100.0 * SUM(CASE WHEN status = 'PASS' THEN 1 ELSE 0 END) / COUNT(*), 1) AS pass_rate_pct,
    CASE 
        WHEN SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) = 0 THEN 'HEALTHY PIPELINE'
        WHEN SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) <= 2 THEN 'DEGRADED - REMEDIATION REQUIRED'
        ELSE 'CRITICAL FAILURE - HALT DOWNSTREAM PIPELINES'
    END AS overall_pipeline_health
FROM audit_manifest;
\"\"\")"""))

    return cells
