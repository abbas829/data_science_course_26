"""
part01_foundations.py
Sections 1 to 14:
1. Title
2. Day 33 Learning Objectives
3. Environment Setup
4. Database Creation
5. Professional SQL Mindset
6. Query Grain
7. JOIN Explosion
8. Recursive CTE Introduction
9. Recursive Number Generation
10. Recursive Date Generation
11. Employee Hierarchy
12. Hierarchy Depth
13. Category Hierarchy
14. Recursion Safety
"""

def get_cells():
    cells = []

    # Section 1: Title
    cells.append(('markdown', """# Week 5 — Day 33: Advanced SQL
### Recursive CTEs, Data Quality Engineering, Anomaly Detection, Query Optimization & Real-World Case Studies

---

## 1. Day 33 Purpose & Industry Context

Welcome to **Day 33** of our 26-week Data Science & AI Roadmap. This is our **professional consolidation day** for SQL. Over the previous four days, you established core SQL fluency:
* **Day 29**: SQL Foundations (`SELECT`, `WHERE`, `ORDER BY`, Data Types, Filtering)
* **Day 30**: Relational JOINs, `GROUP BY`, Aggregations, and `CASE WHEN` Conditional Logic
* **Day 31**: Subqueries, `EXISTS` / `NOT EXISTS`, and Common Table Expressions (CTEs)
* **Day 32**: Window Functions, Analytical Ranking, Running Totals, and `LAG` / `LEAD`

Today, we transition from writing isolated SQL syntax to **professional SQL problem solving and analytics engineering**. In enterprise data platforms, raw data is rarely clean, relational models contain hierarchical graphs, metrics are easily corrupted by JOIN row explosion, and queries written without awareness of query execution plans can degrade database performance by orders of magnitude.

### The Analytical Workflow
Professional SQL follows a disciplined mental model:
```text
Business Problem
        ↓
Understand Data
        ↓
Determine Grain
        ↓
Check Data Quality
        ↓
Build Base Dataset
        ↓
Use CTEs
        ↓
Use JOINs / Aggregations
        ↓
Use Window Functions
        ↓
Use Recursive CTEs where appropriate
        ↓
Detect Anomalies
        ↓
Validate Results
        ↓
Optimize Query
        ↓
Communicate Findings
```

By the end of this intensive day, you will possess the mental models, architectural patterns, diagnostic tools, and technical mastery required of senior Data Analysts, Analytics Engineers, and Data Scientists."""))

    # Section 2: Learning Objectives
    cells.append(('markdown', """---

## 2. Day 33 Learning Objectives

By completing this notebook, you will master:

1. **Recursive CTE Architecture**: Master `WITH RECURSIVE`, understand anchor vs. recursive members, control `UNION ALL` iterative expansion, and enforce strict termination conditions.
2. **Hierarchical & Graph Traversal**: Navigate multi-level organizational charts and e-commerce product category taxonomies, calculating hierarchy depths, path strings, and root ancestors.
3. **Sequential Generation**: Generate synthetic sequence tables (integers, calendar dates, months) to solve missing-data gaps and build time-series scaffolding.
4. **SQL Data Quality Framework**: Build production-grade validation suites covering Completeness (NULL checks), Uniqueness (Duplicate keys), Validity (Range constraints), Consistency (Categorical normalization), and Referential Integrity (Orphan records).
5. **Data Quality Scorecards**: Construct reusable SQL audit engines that calculate failed row counts, total rows, failure percentages, and categorical audit statuses (`PASS`, `WARNING`, `FAIL`).
6. **SQL Statistical Anomaly Detection**: Detect outliers using business rules, moving averages, standard deviation / z-score concepts, IQR thresholds, and sudden velocity shifts using `LAG`.
7. **Query Grain & Anti-Patterns**: Understand row grain at each transformation stage, identify and resolve **JOIN Explosion** (Cartesian row multiplication), and utilize pre-aggregation to preserve metric accuracy.
8. **Query Optimization & Execution Plans**: Demystify SQLite query planning with `EXPLAIN QUERY PLAN`, avoid the `SELECT *` anti-pattern, apply early filtering, leverage indexes, and compare optimized query patterns.
9. **Enterprise Case Studies**: Solve 8 end-to-end analytical case studies, including Customer 360, Product Intelligence, Retention Cohorts, and Rule-Based Suspicious Activity Detection.
10. **Interview & Refactoring Fluency**: Confidently navigate 125 senior SQL interview questions and refactor messy, unoptimized legacy queries into elegant, maintainable CTE pipelines."""))

    # Section 3: Environment Setup
    cells.append(('markdown', """---

## 3. Environment Setup & Execution Harness

We initialize an in-memory SQLite database connection using Python's standard `sqlite3` library. We also import `pandas` and `numpy` for data manipulation, statistical benchmarking, and clean DataFrame rendering.

To guarantee complete reproducibility across all platforms, we fix NumPy's random number generator seed to `42` (`rng = np.random.default_rng(42)`)."""))

    cells.append(('code', """import sqlite3
import pandas as pd
import numpy as np
import time

# Configure pandas tabular display options
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 50)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', lambda x: f'{x:,.2f}')

# Initialize deterministic random number generator
rng = np.random.default_rng(42)

# Create an in-memory SQLite database
conn = sqlite3.connect(":memory:")

def run_query(query: str, limit: int = None) -> pd.DataFrame:
    \"\"\"
    Executes an SQL query against the in-memory SQLite database and returns
    the result as a formatted pandas DataFrame. Optionally limits output rows.
    \"\"\"
    start_time = time.perf_counter()
    try:
        df = pd.read_sql_query(query, conn)
        elapsed = (time.perf_counter() - start_time) * 1000
        if limit is not None:
            df = df.head(limit)
        return df
    except Exception as e:
        print(f"Query Execution Error: {e}")
        raise e

print("Environment successfully initialized.")
print(f"SQLite Version: {sqlite3.sqlite_version}")
print(f"Pandas Version: {pd.__version__}")
print(f"NumPy Version:  {np.__version__}")
"""))

    # Section 4: Database Creation
    cells.append(('markdown', """---

## 4. Database Creation: Realistic Enterprise Schema

We establish six interconnected tables representing an omni-channel e-commerce enterprise. Crucially, in order to test our **Data Quality** and **Anomaly Detection** modules later in the day, we deliberately inject realistic dirty data, referential integrity breaks, invalid ranges, and duplicate keys alongside clean operational transactions.

### Database Schema Overview:
1. `customers`: Customer demographics, registration dates, segments, and reported annual incomes (includes NULLs, invalid ages, and casing discrepancies).
2. `products`: Catalog items with pricing, costs, and categories (includes negative prices, price < cost, and NULL categories).
3. `orders`: Order headers with timestamps, statuses, and shipping destinations (includes orphan orders without valid customers, and typos in statuses).
4. `order_items`: Order line items with unit prices, quantities, and discounts (includes negative quantities, invalid discount ratios, and orphan line items).
5. `employees`: Corporate organizational structure with parent-child manager relationships (includes CEO root, multi-tier management, an orphan employee, and an invalid negative salary).
6. `categories`: Recursive product category taxonomy from broad departments down to granular subcategories (includes root departments and an orphan category)."""))

    cells.append(('code', """cursor = conn.cursor()

# 1. DDL: Create Tables
cursor.executescript(\"\"\"
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS employees;
DROP TABLE IF EXISTS categories;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    customer_name TEXT,
    gender TEXT,
    age INTEGER,
    city TEXT,
    signup_date TEXT,
    customer_segment TEXT,
    income REAL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT,
    category TEXT,
    subcategory TEXT,
    price REAL,
    cost REAL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    order_date TEXT,
    status TEXT,
    payment_method TEXT,
    shipping_city TEXT
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER,
    product_id INTEGER,
    quantity INTEGER,
    unit_price REAL,
    discount REAL
);

CREATE TABLE employees (
    employee_id INTEGER PRIMARY KEY,
    employee_name TEXT NOT NULL,
    manager_id INTEGER,
    department TEXT NOT NULL,
    salary REAL NOT NULL
);

CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT NOT NULL,
    parent_category_id INTEGER
);
\"\"\")

# 2. Populate Customers (500 records + intentional defects)
n_customers = 500
first_names = ['James', 'Mary', 'Robert', 'Patricia', 'John', 'Jennifer', 'Michael', 'Linda', 'David', 'Elizabeth',
               'William', 'Barbara', 'Richard', 'Susan', 'Joseph', 'Jessica', 'Thomas', 'Sarah', 'Charles', 'Karen',
               'Christopher', 'Nancy', 'Daniel', 'Lisa', 'Matthew', 'Betty', 'Anthony', 'Margaret', 'Mark', 'Sandra']
last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis', 'Rodriguez', 'Martinez',
              'Hernandez', 'Lopez', 'Gonzalez', 'Wilson', 'Anderson', 'Thomas', 'Taylor', 'Moore', 'Jackson', 'Martin']
cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'San Jose']
segments = ['VIP', 'Regular', 'Occasional', 'New', 'Inactive']

cust_names = [f"{rng.choice(first_names)} {rng.choice(last_names)}" for _ in range(n_customers)]
cust_genders = rng.choice(['Male', 'Female'], size=n_customers, p=[0.48, 0.52])
cust_ages = rng.integers(18, 72, size=n_customers)
cust_cities = rng.choice(cities, size=n_customers)
start_date = np.datetime64('2022-01-01')
end_date = np.datetime64('2024-12-31')
days_range = int((end_date - start_date) / np.timedelta64(1, 'D'))
cust_signup = [str(start_date + np.timedelta64(int(d), 'D')) for d in rng.integers(0, days_range, size=n_customers)]
cust_segments = rng.choice(segments, p=[0.12, 0.38, 0.25, 0.15, 0.10], size=n_customers)

base_incomes = {'VIP': 115000.0, 'Regular': 68000.0, 'Occasional': 49000.0, 'New': 53000.0, 'Inactive': 38000.0}
cust_incomes = [round(float(base_incomes[s] * rng.uniform(0.75, 1.35)), 2) for s in cust_segments]

cust_df = pd.DataFrame({
    'customer_id': np.arange(1, n_customers + 1),
    'customer_name': cust_names,
    'gender': cust_genders,
    'age': cust_ages,
    'city': cust_cities,
    'signup_date': cust_signup,
    'customer_segment': cust_segments,
    'income': cust_incomes
})

# Intentional Data Quality Defects:
cust_df.loc[rng.choice(n_customers, size=10, replace=False), 'city'] = None
cust_df.loc[rng.choice(n_customers, size=15, replace=False), 'income'] = None
cust_df.loc[12, 'age'] = -5
cust_df.loc[45, 'age'] = 145
cust_df.loc[88, 'age'] = 220
cust_df.loc[20, 'city'] = 'new york'
cust_df.loc[21, 'city'] = 'NEW YORK'
cust_df.loc[22, 'city'] = 'los angeles'
dup_row = cust_df.iloc[10:11].copy()
dup_row['customer_id'] = 501
cust_df = pd.concat([cust_df, dup_row], ignore_index=True)
cust_df.to_sql('customers', conn, if_exists='append', index=False)

# 3. Populate Categories (Hierarchical Taxonomy)
cat_data = [
    # Level 0 Roots
    (1, 'Electronics', None),
    (2, 'Home & Kitchen', None),
    (3, 'Apparel & Footwear', None),
    (4, 'Sports & Outdoors', None),
    # Level 1
    (10, 'Computers', 1),
    (11, 'Mobile Devices', 1),
    (12, 'Audio & Video', 1),
    (20, 'Kitchenware', 2),
    (21, 'Furniture', 2),
    (22, 'Bedding', 2),
    (30, 'Mens Clothing', 3),
    (31, 'Womens Clothing', 3),
    (32, 'Footwear', 3),
    (40, 'Fitness Equipment', 4),
    (41, 'Camping & Hiking', 4),
    # Level 2
    (100, 'Laptops', 10),
    (101, 'Desktops', 10),
    (102, 'Computer Components', 10),
    (110, 'Smartphones', 11),
    (111, 'Tablets', 11),
    (112, 'Mobile Accessories', 11),
    (120, 'Headphones', 12),
    (121, 'Speakers', 12),
    (200, 'Cookware Sets', 20),
    (201, 'Small Appliances', 20),
    (210, 'Office Desks', 21),
    (211, 'Ergonomic Chairs', 21),
    (300, 'Mens Shirts', 30),
    (301, 'Mens Trousers', 30),
    (310, 'Womens Dresses', 31),
    (311, 'Womens Tops', 31),
    (320, 'Running Shoes', 32),
    (321, 'Formal Shoes', 32),
    # Level 3
    (1000, 'Gaming Laptops', 100),
    (1001, 'Ultrabooks', 100),
    (1200, 'Wireless Earbuds', 120),
    (1201, 'Over-Ear Headphones', 120),
    # Intentional Defect: Orphan category
    (999, 'Experimental Quantum Gear', 8888)
]
categories_df = pd.DataFrame(cat_data, columns=['category_id', 'category_name', 'parent_category_id'])
categories_df.to_sql('categories', conn, if_exists='append', index=False)

# 4. Populate Employees (Hierarchical Org Chart)
emp_data = [
    (1, 'Alice Vance', None, 'Executive', 360000.0),
    (2, 'Bob Smith', 1, 'Engineering', 195000.0),
    (3, 'Carol White', 1, 'Sales', 185000.0),
    (4, 'David Green', 1, 'Operations', 170000.0),
    (5, 'Elena Rostova', 1, 'Product', 180000.0),
    (6, 'Frank Miller', 2, 'Engineering', 150000.0),
    (7, 'Grace Hopper', 2, 'Engineering', 155000.0),
    (8, 'Henry Ford', 3, 'Sales', 135000.0),
    (9, 'Isabel Diaz', 3, 'Sales', 130000.0),
    (10, 'Jack Ryan', 4, 'Operations', 125000.0),
    (11, 'Karen Page', 5, 'Product', 135000.0),
    (12, 'Leo Tolstoy', 6, 'Engineering', 115000.0),
    (13, 'Mona Lisa', 6, 'Engineering', 118000.0),
    (14, 'Neil Armstrong', 7, 'Engineering', 120000.0),
    (15, 'Olivia Wilde', 7, 'Engineering', 112000.0),
    (16, 'Peter Parker', 8, 'Sales', 98000.0),
    (17, 'Quinn Fabray', 8, 'Sales', 95000.0),
    (18, 'Rachel Green', 9, 'Sales', 92000.0),
    (19, 'Steve Rogers', 10, 'Operations', 90000.0),
    (20, 'Tony Stark', 11, 'Product', 115000.0),
    (21, 'Uma Thurman', 12, 'Engineering', 85000.0),
    (22, 'Victor Hugo', 12, 'Engineering', 82000.0),
    (23, 'Wendy Darling', 13, 'Engineering', 86000.0),
    (24, 'Xavier Charles', 14, 'Engineering', 88000.0),
    (25, 'Yara Greyjoy', 15, 'Engineering', 80000.0),
    (26, 'Zack Snyder', 16, 'Sales', 72000.0),
    (27, 'Arthur Dent', 17, 'Sales', 70000.0),
    (28, 'Bruce Wayne', 18, 'Sales', 74000.0),
    (29, 'Clark Kent', 19, 'Operations', 68000.0),
    (30, 'Diana Prince', 20, 'Product', 85000.0),
    # Intentional Defects:
    (31, 'Orphan Operative', 7777, 'Operations', 75000.0),
    (32, 'Glitch Worker', 6, 'Engineering', -45000.0)
]
employees_df = pd.DataFrame(emp_data, columns=['employee_id', 'employee_name', 'manager_id', 'department', 'salary'])
employees_df.to_sql('employees', conn, if_exists='append', index=False)

# 5. Populate Products
catalog = {
    'Electronics': {
        'subcategories': ['Laptops', 'Smartphones', 'Audio', 'Tablets', 'Accessories'],
        'items': ['UltraBook Pro 15', 'SmartPhone Prime X', 'NoiseCancel Wireless Headset', 'Tablet Pro 11',
                  'USB-C Fast Charging Hub', 'Mechanical Keyboard RGB', 'Gaming Mouse Ergonomic', 'Studio Monitor 27in'],
        'price_range': (25.0, 1200.0)
    },
    'Home & Kitchen': {
        'subcategories': ['Cookware Sets', 'Small Appliances', 'Furniture', 'Bedding', 'Home Decor'],
        'items': ['Cast Iron Skillet Set', 'Digital Espresso Maker', 'Ergonomic Desk Chair', 'Egyptian Cotton Sheets',
                  'Stainless Air Fryer XL', 'LED Ambient Desk Lamp', 'Ceramic Knife Set', 'Hardwood Coffee Table'],
        'price_range': (35.0, 480.0)
    },
    'Apparel & Footwear': {
        'subcategories': ['Mens Shirts', 'Womens Tops', 'Running Shoes', 'Formal Shoes', 'Outerwear'],
        'items': ['Merino Wool Sweater', 'Waterproof Trail Running Shoes', 'Classic Oxford Dress Shirt',
                  'Performance Athletic Leggings', 'Heavy Winter Down Parka', 'Leather Chelsea Boots'],
        'price_range': (30.0, 260.0)
    },
    'Sports & Outdoors': {
        'subcategories': ['Fitness Equipment', 'Camping & Hiking', 'Cycling', 'Team Sports'],
        'items': ['Adjustable Dumbbell Set', '4-Person Camping Tent', 'All-Terrain Mountain Bike Helmet',
                  'High-Density Yoga Mat', 'Trekking Poles Carbon Fiber', 'Insulated Thermal Bottle'],
        'price_range': (20.0, 350.0)
    }
}

prod_rows = []
p_id = 1
for cat, data in catalog.items():
    for subcat in data['subcategories']:
        for itm in data['items']:
            if p_id > 95:
                break
            p_min, p_max = data['price_range']
            price = round(float(rng.uniform(p_min, p_max)), 2)
            cost = round(float(price * rng.uniform(0.48, 0.72)), 2)
            prod_rows.append({
                'product_id': p_id,
                'product_name': f\"{itm} (v{rng.integers(1, 5)})\",
                'category': cat,
                'subcategory': subcat,
                'price': price,
                'cost': cost
            })
            p_id += 1

while len(prod_rows) < 95:
    p_price = round(float(rng.uniform(40.0, 300.0)), 2)
    prod_rows.append({
        'product_id': len(prod_rows) + 1,
        'product_name': f\"Specialized Accessory Model-{len(prod_rows)+1}\",
        'category': 'Electronics',
        'subcategory': 'Accessories',
        'price': p_price,
        'cost': round(p_price * 0.55, 2)
    })

products_df = pd.DataFrame(prod_rows)
# Intentional Defects:
products_df.loc[len(products_df)] = {'product_id': 96, 'product_name': 'Defective Pricing Widget A', 'category': 'Electronics', 'subcategory': 'Accessories', 'price': -19.99, 'cost': 12.00}
products_df.loc[len(products_df)] = {'product_id': 97, 'product_name': 'Defective Pricing Widget B', 'category': 'Home & Kitchen', 'subcategory': 'Small Appliances', 'price': -5.00, 'cost': 25.00}
products_df.loc[len(products_df)] = {'product_id': 98, 'product_name': 'Subsidized Hardware Starter', 'category': 'Electronics', 'subcategory': 'Laptops', 'price': 50.00, 'cost': 350.00}
products_df.loc[len(products_df)] = {'product_id': 99, 'product_name': 'Unclassified Clearance Item 1', 'category': None, 'subcategory': 'Unassigned', 'price': 29.99, 'cost': 15.00}
products_df.loc[len(products_df)] = {'product_id': 100, 'product_name': 'Unclassified Clearance Item 2', 'category': None, 'subcategory': 'Unassigned', 'price': 39.99, 'cost': 20.00}
products_df.loc[len(products_df)] = {'product_id': 101, 'product_name': products_df.loc[0, 'product_name'], 'category': 'Electronics', 'subcategory': 'Laptops', 'price': products_df.loc[0, 'price'], 'cost': products_df.loc[0, 'cost']}
products_df.to_sql('products', conn, if_exists='append', index=False)

# 6. Populate Orders (2,000 records + intentional defects)
n_orders = 2000
valid_customer_pool = np.arange(1, 451)
statuses = ['Completed', 'Pending', 'Cancelled', 'Processing']
payments = ['Credit Card', 'Debit Card', 'PayPal', 'Bank Transfer', 'Cash on Delivery']

order_cust_ids = rng.choice(valid_customer_pool, size=n_orders)
o_start = np.datetime64('2023-01-01')
o_end = np.datetime64('2024-12-31')
o_days = rng.integers(0, int((o_end - o_start) / np.timedelta64(1, 'D')), size=n_orders)
order_dates = [str(o_start + np.timedelta64(int(d), 'D')) for d in o_days]
order_statuses = rng.choice(statuses, p=[0.68, 0.12, 0.13, 0.07], size=n_orders)
order_payments = rng.choice(payments, p=[0.42, 0.25, 0.18, 0.09, 0.06], size=n_orders)

order_ship_cities = []
cust_city_map = dict(zip(cust_df['customer_id'], cust_df['city']))
for cid in order_cust_ids:
    c_city = cust_city_map.get(cid)
    if c_city and rng.random() < 0.85:
        order_ship_cities.append(c_city)
    else:
        order_ship_cities.append(rng.choice(cities))

orders_df = pd.DataFrame({
    'order_id': np.arange(1, n_orders + 1),
    'customer_id': order_cust_ids,
    'order_date': order_dates,
    'status': order_statuses,
    'payment_method': order_payments,
    'shipping_city': order_ship_cities
})

# Intentional Defects:
orphan_cust_orders = [2001, 2002, 2003, 2004, 2005, 2006]
for i, o_id in enumerate(orphan_cust_orders):
    orders_df.loc[len(orders_df)] = {
        'order_id': o_id,
        'customer_id': 9991 + i,
        'order_date': '2024-06-15',
        'status': 'Completed',
        'payment_method': 'Credit Card',
        'shipping_city': 'Dallas'
    }

orders_df.loc[15, 'status'] = 'Pendingg'
orders_df.loc[32, 'status'] = 'CANCELLED_UNCONFIRMED'
orders_df.loc[48, 'status'] = 'UNKNOWN'
orders_df.loc[72, 'status'] = None
orders_df.loc[100, 'order_date'] = '2029-12-31'
orders_df.loc[101, 'order_date'] = '2030-01-01'
orders_df.to_sql('orders', conn, if_exists='append', index=False)

# 7. Populate Order Items (5,000+ records + intentional defects)
order_item_rows = []
oi_id = 1
valid_products = products_df[products_df['price'] > 0]['product_id'].values
prod_price_map = dict(zip(products_df['product_id'], products_df['price']))

for o_id in range(1, n_orders + 1):
    n_items = rng.choice([1, 2, 3, 4, 5], p=[0.20, 0.35, 0.25, 0.12, 0.08])
    selected_prods = rng.choice(valid_products, size=n_items, replace=False)
    for pid in selected_prods:
        qty = int(rng.choice([1, 2, 3, 4, 5], p=[0.55, 0.25, 0.12, 0.05, 0.03]))
        disc = float(rng.choice([0.0, 0.0, 0.05, 0.10, 0.15, 0.20], p=[0.50, 0.20, 0.12, 0.08, 0.06, 0.04]))
        unit_p = prod_price_map[pid]
        order_item_rows.append({
            'order_item_id': oi_id,
            'order_id': o_id,
            'product_id': int(pid),
            'quantity': qty,
            'unit_price': unit_p,
            'discount': disc
        })
        oi_id += 1

oi_df = pd.DataFrame(order_item_rows)
# Intentional Defects:
oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 10, 'product_id': 5, 'quantity': -3, 'unit_price': 150.0, 'discount': 0.0}
oi_id += 1
oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 25, 'product_id': 12, 'quantity': -1, 'unit_price': 80.0, 'discount': 0.0}
oi_id += 1
oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 40, 'product_id': 18, 'quantity': -5, 'unit_price': 220.0, 'discount': 0.0}
oi_id += 1
oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 50, 'product_id': 8, 'quantity': 1, 'unit_price': 100.0, 'discount': 1.50}
oi_id += 1
oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 55, 'product_id': 14, 'quantity': 2, 'unit_price': 120.0, 'discount': -0.15}
oi_id += 1

for k in range(4):
    oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 99990 + k, 'product_id': 3, 'quantity': 1, 'unit_price': 90.0, 'discount': 0.0}
    oi_id += 1
for k in range(4):
    oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 100, 'product_id': 88880 + k, 'quantity': 1, 'unit_price': 50.0, 'discount': 0.0}
    oi_id += 1

oi_df.to_sql('order_items', conn, if_exists='append', index=False)

print("Database tables initialized and populated successfully:")
for tbl in ['customers', 'categories', 'employees', 'products', 'orders', 'order_items']:
    cnt = pd.read_sql_query(f"SELECT COUNT(*) as c FROM {tbl}", conn).iloc[0]['c']
    print(f"  * {tbl:12s}: {cnt:,} rows")
"""))

    # Section 5: Professional SQL Mindset
    cells.append(('markdown', """---

## 5. The Professional SQL Mindset

> *"Advanced SQL is not about writing the longest query. It is about solving the business problem correctly, clearly, efficiently, and verifiably."*

Early-career analysts often measure SQL skill by syntactic complexity—nesting subqueries five levels deep, chaining esoteric keywords, or writing 200-line monolithic scripts. Senior Analytics Engineers and Data Scientists operate under a fundamentally different paradigm:

$$\\text{Value} = \\text{Correctness} + \\text{Readability} + \\text{Maintainability} + \\text{Performance} + \\text{Validation}$$

```text
       ┌───────────────────────────────────────────────────────────┐
       │                 THE 5 PILLARS OF SENIOR SQL               │
       ├─────────────────┬─────────────────────────────────────────┤
       │ 1. Correctness   │ Accurate business logic & grain control │
       │ 2. Readability   │ Self-documenting CTEs & clear aliases   │
       │ 3. Maintainability│ Modular stages that peer engineers edit │
       │ 4. Performance   │ Pruned scans, proper indexes, no bloat  │
       │ 5. Validation    │ Built-in row-count & boundary checks    │
       └─────────────────┴─────────────────────────────────────────┘
```

### The 4 Levels of SQL Mastery:
1. **SQL Syntax Skill**: Knowing *how* to write a `LEFT JOIN` or `DENSE_RANK()`. (Junior)
2. **Analytical Reasoning**: Deciding *which* mathematical transformations match the business question. (Mid-Level)
3. **Database Understanding**: Knowing how the query optimizer, indexing engine, memory buffers, and relational storage operate under the hood. (Senior)
4. **Business & Grain Understanding**: Knowing *what each row represents* in physical reality, anticipating dirty edge cases, and delivering bulletproof datasets that executive stakeholders can trust. (Principal / Staff)"""))

    # Section 6: Query Grain
    cells.append(('markdown', """---

## 6. Query Grain: The Cardinal Rule of Data Modeling

> **The Cardinal Definition**:  
> **Grain means what one single row represents in a table, result set, or CTE.**

Before typing a single line of SQL, every senior data practitioner asks:  
**"What is the grain of my input tables, and what is the required grain of my output?"**

### Common Real-World Grain Examples:
* **`customers` table**: One row = *one registered customer* (`customer_id`).
* **`orders` table**: One row = *one unique checkout transaction* (`order_id`).
* **`order_items` table**: One row = *one line item inside an order* (`order_item_id` or `(order_id, product_id)`).
* **Monthly Sales Report**: One row = *one calendar month* (`sales_year`, `sales_month`).
* **Customer Retention Cohort**: One row = *one customer-month combination* (`customer_id`, `reporting_month`).

### How Operations Alter Grain:
* **`GROUP BY c.customer_id`**: Collapses the grain to *one row per customer*.
* **`JOIN` from `orders` (1) to `order_items` (M)**: Multiplies rows, shifting the grain from *one row per order* to *one row per order line item*.
* **Window Functions (`OVER (PARTITION BY ...)` )**: **Preserve the existing row grain completely** while appending analytical context.

Let us inspect the row counts and grains of our three transactional tables:"""))

    cells.append(('code', """run_query(\"\"\"
SELECT 
    'customers' AS table_name,
    '1 row = 1 customer' AS intended_grain,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT customer_id) AS distinct_keys
FROM customers
UNION ALL
SELECT 
    'orders' AS table_name,
    '1 row = 1 order' AS intended_grain,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT order_id) AS distinct_keys
FROM orders
UNION ALL
SELECT 
    'order_items' AS table_name,
    '1 row = 1 order line item' AS intended_grain,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT order_item_id) AS distinct_keys
FROM order_items;
\"\"\")"""))

    # Section 7: JOIN Explosion
    cells.append(('markdown', """---

## 7. JOIN Explosion: The Metric Killer

One of the most dangerous, silent bugs in analytical SQL is **JOIN Explosion** (Cartesian row multiplication). 

When you join a one-to-many relationship (e.g., `customers` $\\rightarrow$ `orders`), each customer row duplicates for each order. When you subsequently join another one-to-many relationship (e.g., `orders` $\\rightarrow$ `order_items`), each order row duplicates for each line item!

### The Disaster:
If you attempt to calculate `SUM(c.income)` or calculate customer-level metrics in the same query where you join `orders` and `order_items` without pre-aggregating, the customer's income is added multiple times for every single product they ever bought!

```text
Customers (1 row per customer)
     ↓ (1:N)
Orders (Average 4 orders per customer)
     ↓ (1:M)
Order Items (Average 3 items per order)
----------------------------------------
Result: Customer row repeated 12 times!
SUM(c.income) is multiplied by 12x!
```

Let us prove this failure concretely on Customer ID 10:"""))

    cells.append(('code', """# WRONG APPROACH: Joining down to order_items multiplies Customer 10's reported income!
run_query(\"\"\"
SELECT 
    c.customer_id,
    c.customer_name,
    c.income AS true_income,
    COUNT(oi.order_item_id) AS total_line_items_joined,
    -- DISASTER: SUM(c.income) sums the customer's income once FOR EVERY LINE ITEM!
    SUM(c.income) AS exploded_reported_income,
    SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS total_spend
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
JOIN order_items oi ON o.order_id = oi.order_id
WHERE c.customer_id = 10 AND o.status = 'Completed'
GROUP BY c.customer_id, c.customer_name, c.income;
\"\"\")"""))

    cells.append(('markdown', """### The Professional Solution: Pre-Aggregation
To guarantee grain integrity, **pre-aggregate the child table to the parent's grain BEFORE executing the JOIN**:

```text
Aggregate order_items to (order_id)
        ↓
Aggregate orders to (customer_id)
        ↓
Join aggregated result to customers
        ↓
Customer analysis (Grain remains exactly 1 row = 1 customer!)
```"""))

    cells.append(('code', """# CORRECT APPROACH: Pre-aggregate order_items to order level, then order level to customer level
run_query(\"\"\"
WITH order_level_spend AS (
    -- Grain: 1 row = 1 order
    SELECT 
        oi.order_id,
        SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS order_revenue,
        SUM(oi.quantity) AS order_units
    FROM order_items oi
    GROUP BY oi.order_id
),
customer_order_summary AS (
    -- Grain: 1 row = 1 customer
    SELECT 
        o.customer_id,
        COUNT(o.order_id) AS completed_orders,
        SUM(ols.order_revenue) AS total_spend,
        SUM(ols.order_units) AS total_units_bought
    FROM orders o
    JOIN order_level_spend ols ON o.order_id = ols.order_id
    WHERE o.status = 'Completed'
    GROUP BY o.customer_id
)
-- Final Select: Joining at exactly 1:1 grain
SELECT 
    c.customer_id,
    c.customer_name,
    c.income AS true_income,
    COALESCE(cos.completed_orders, 0) AS completed_orders,
    COALESCE(cos.total_spend, 0.0) AS total_spend,
    COALESCE(cos.total_units_bought, 0) AS total_units_bought
FROM customers c
LEFT JOIN customer_order_summary cos ON c.customer_id = cos.customer_id
WHERE c.customer_id = 10;
\"\"\")"""))

    # Section 8: Recursive CTE Introduction
    cells.append(('markdown', """---

## 8. Recursive CTE Introduction

A **Common Table Expression (CTE)** is a temporary result set defined within the scope of a single SQL statement.  
A **Recursive CTE** is an advanced CTE that *references its own name*, allowing SQL to perform iterative computation, graph navigation, tree traversal, and sequence generation without procedural `WHILE` loops.

### Recursive CTE Architecture:
```sql
WITH RECURSIVE cte_name AS (

    -- 1. ANCHOR MEMBER (Base Query)
    -- Generates the starting row(s) (Level 0 or Seed).
    -- Executed exactly once.
    SELECT initial_value AS col
    
    UNION ALL
    
    -- 2. RECURSIVE MEMBER (Iterative Step)
    -- References cte_name!
    -- Receives output of previous iteration as input.
    SELECT col + step
    FROM cte_name
    WHERE col < termination_condition -- 3. TERMINATION CLAUSE

)
-- 4. OUTER INVOCATION QUERY
SELECT *
FROM cte_name;
```

### Key Components:
1. **`WITH RECURSIVE`**: Signals to the database engine that recursive reference resolution is required.
2. **Anchor Member**: The initial `SELECT` statement that generates the seed data without referencing `cte_name`.
3. **`UNION ALL`**: Operator combining the anchor set with successive recursive iterations. (`UNION ALL` is required; `UNION` without `ALL` requires expensive de-duplication at each step and is rarely supported in recursive definitions).
4. **Recursive Member**: The `SELECT` statement that reads from `cte_name` to calculate iteration $k+1$ from iteration $k$.
5. **Termination Condition**: A `WHERE` clause in the recursive member. If the `WHERE` condition evaluates to false for all generated rows, the iteration yields an empty set, and recursion safely stops."""))

    # Section 9: Recursive Number Generation
    cells.append(('markdown', """---

## 9. Recursive Number Generation: Step-by-Step Engine Trace

Let us examine the canonical recursive query: generating an integer sequence from 1 to 10."""))

    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE number_generator AS (
    -- Anchor Member: Seed the sequence with 1
    SELECT 1 AS n

    UNION ALL

    -- Recursive Member: Increment previous n by 1
    SELECT n + 1
    FROM number_generator
    WHERE n < 10 -- Termination condition: stops when n reaches 10
)
SELECT 
    n,
    n * n AS square,
    n * n * n AS cube
FROM number_generator;
\"\"\")"""))

    cells.append(('markdown', """### How the Engine Executes this Step-by-Step:
```text
Iteration 0 (Anchor):
  Engine executes Anchor Member: SELECT 1 AS n
  Working Table = {1}
  Accumulator Table = {1}

Iteration 1:
  Engine executes Recursive Member on Working Table: SELECT 1 + 1 WHERE 1 < 10 -> {2}
  Working Table = {2}
  Accumulator Table = {1, 2}

Iteration 2:
  Engine executes Recursive Member on Working Table: SELECT 2 + 1 WHERE 2 < 10 -> {3}
  Working Table = {3}
  Accumulator Table = {1, 2, 3}

...

Iteration 9:
  Engine executes Recursive Member on Working Table: SELECT 9 + 1 WHERE 9 < 10 -> {10}
  Working Table = {10}
  Accumulator Table = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

Iteration 10:
  Engine executes Recursive Member on Working Table: SELECT 10 + 1 WHERE 10 < 10 -> WHERE is FALSE!
  Working Table = {} (Empty)
  Termination condition met! Engine halts recursion.
  
Output: Return Accumulator Table.
```"""))

    # Section 10: Recursive Date Generation
    cells.append(('markdown', """---

## 10. Recursive Date Generation: Calendar Scaffolding

In real-world analytical engineering, transactional tables have **missing dates** (days where zero orders were placed). If you run a query grouping by `order_date`, inactive days disappear entirely from the result set, breaking 7-day moving averages and time-series models.

The industry-standard solution is to generate a **Calendar Dimension Scaffold** using a recursive CTE, and then `LEFT JOIN` transactional activity against it.

### Date Arithmetic in SQLite:
SQLite uses `DATE(date_string, modifier)`. E.g., `DATE('2024-01-01', '+1 day')`."""))

    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE calendar_scaffold AS (
    -- Anchor Member: Start date
    SELECT DATE('2024-01-01') AS cal_date

    UNION ALL

    -- Recursive Member: Advance by 1 day until reaching target end date
    SELECT DATE(cal_date, '+1 day')
    FROM calendar_scaffold
    WHERE cal_date < DATE('2024-01-15')
)
SELECT 
    cal_date,
    STRFTIME('%w', cal_date) AS day_of_week_num,
    CASE STRFTIME('%w', cal_date)
        WHEN '0' THEN 'Sunday'
        WHEN '1' THEN 'Monday'
        WHEN '2' THEN 'Tuesday'
        WHEN '3' THEN 'Wednesday'
        WHEN '4' THEN 'Thursday'
        WHEN '5' THEN 'Friday'
        ELSE 'Saturday'
    END AS day_name,
    CASE 
        WHEN STRFTIME('%w', cal_date) IN ('0', '6') THEN 'Weekend'
        ELSE 'Weekday'
    END AS day_type
FROM calendar_scaffold;
\"\"\")"""))

    # Section 11: Employee Hierarchy
    cells.append(('markdown', """---

## 11. Organizational Hierarchy Traversal

Relational tables represent hierarchical networks through **Adjacency Lists**: a foreign key column (`manager_id`) points back to the primary key (`employee_id`) within the same table.

```text
Alice Vance (CEO, Level 0)
├── Bob Smith (VP Eng, Level 1)
│   ├── Frank Miller (Director, Level 2)
│   │   ├── Leo Tolstoy (Manager, Level 3)
│   │   │   ├── Uma Thurman (IC, Level 4)
│   │   │   └── Victor Hugo (IC, Level 4)
│   │   └── Mona Lisa (Manager, Level 3)
│   │       └── Wendy Darling (IC, Level 4)
│   └── Grace Hopper (Director, Level 2)
│       ├── Neil Armstrong (Manager, Level 3)
│       └── Olivia Wilde (Manager, Level 3)
└── Carol White (VP Sales, Level 1)
    └── ...
```

To reconstruct the entire management reporting chain for every employee, we write a recursive query starting from the CEO (Anchor: `manager_id IS NULL`), traversing downwards to direct and indirect reports."""))

    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE org_chart AS (
    -- 1. Anchor Member: Identify the Root (CEO) where manager_id IS NULL
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        department,
        salary,
        0 AS hierarchy_level,
        CAST(employee_name AS TEXT) AS management_chain
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    -- 2. Recursive Member: Join subordinates to their managers from previous iteration
    SELECT 
        e.employee_id,
        e.employee_name,
        e.manager_id,
        e.department,
        e.salary,
        oc.hierarchy_level + 1 AS hierarchy_level,
        oc.management_chain || ' -> ' || e.employee_name AS management_chain
    FROM employees e
    JOIN org_chart oc ON e.manager_id = oc.employee_id
    WHERE e.salary > 0 -- Filter out intentional negative salary glitch
)
SELECT 
    employee_id,
    employee_name,
    department,
    hierarchy_level,
    management_chain,
    salary
FROM org_chart
ORDER BY hierarchy_level, department, employee_name
LIMIT 15;
\"\"\")"""))

    # Section 12: Hierarchy Depth
    cells.append(('markdown', """---

## 12. Hierarchy Depth & Span of Control

Calculating the exact `hierarchy_level` (depth) allows analytics teams to:
1. **Analyze Compensation Equity by Level**: Benchmark salaries across departments at identical organizational depths.
2. **Audit Management Span of Control**: Count how many direct and indirect reports report into each leader.
3. **Configure Role-Based Access Control (RBAC)**: Grant permissions automatically based on hierarchy clearance.

Let us aggregate our recursive CTE to calculate average salary and employee headcount across each organizational depth level:"""))

    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE org_depth AS (
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        department,
        salary,
        0 AS level_depth
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    SELECT 
        e.employee_id,
        e.employee_name,
        e.manager_id,
        e.department,
        e.salary,
        od.level_depth + 1
    FROM employees e
    JOIN org_depth od ON e.manager_id = od.employee_id
    WHERE e.salary > 0
)
SELECT 
    level_depth,
    CASE level_depth
        WHEN 0 THEN 'Executive (C-Suite)'
        WHEN 1 THEN 'Vice President'
        WHEN 2 THEN 'Director'
        WHEN 3 THEN 'Manager / Team Lead'
        ELSE 'Individual Contributor'
    END AS tier_title,
    COUNT(employee_id) AS total_headcount,
    ROUND(MIN(salary), 2) AS min_salary,
    ROUND(AVG(salary), 2) AS avg_salary,
    ROUND(MAX(salary), 2) AS max_salary
FROM org_depth
GROUP BY level_depth
ORDER BY level_depth;
\"\"\")"""))

    # Section 13: Category Hierarchy
    cells.append(('markdown', """---

## 13. Category Hierarchy: Breadcrumb Path Generation

In e-commerce, product taxonomies are modeled as trees of arbitrary depth:
```text
Electronics (Root, Level 0)
└── Computers (Level 1)
    └── Laptops (Level 2)
        └── Gaming Laptops (Level 3)
```

Customers and search algorithms require **Breadcrumb Paths** (e.g., `Electronics > Computers > Laptops > Gaming Laptops`). A recursive CTE computes this dynamically by starting at root categories (`parent_category_id IS NULL`) and appending subcategory names with each recursive hop."""))

    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE category_tree AS (
    -- Anchor Member: Top-level root categories
    SELECT 
        category_id,
        category_name,
        parent_category_id,
        category_name AS root_category,
        0 AS depth,
        CAST(category_name AS TEXT) AS category_path
    FROM categories
    WHERE parent_category_id IS NULL

    UNION ALL

    -- Recursive Member: Traverse downwards to child categories
    SELECT 
        c.category_id,
        c.category_name,
        c.parent_category_id,
        ct.root_category,
        ct.depth + 1 AS depth,
        ct.category_path || ' > ' || c.category_name AS category_path
    FROM categories c
    JOIN category_tree ct ON c.parent_category_id = ct.category_id
)
SELECT 
    category_id,
    category_name,
    root_category,
    depth,
    category_path
FROM category_tree
ORDER BY root_category, depth, category_name
LIMIT 20;
\"\"\")"""))

    # Section 14: Recursion Safety
    cells.append(('markdown', """---

## 14. Recursion Safety & Infinite Loop Mitigation

Recursive CTEs carry severe operational risks if not engineered defensively:

### Critical Failure Modes:
1. **Missing or Faulty Termination Condition**: If the `WHERE` clause never evaluates to false, the engine loops until memory exhaustion or execution timeout.
2. **Cyclic Hierarchies (Graphs with Loops)**: If Employee A manages Employee B, and Employee B is mistakenly assigned as Employee A's manager, an infinite circular reference is born:
   $$A \\rightarrow B \\rightarrow A \\rightarrow B \\rightarrow \\dots$$
3. **Orphan Nodes**: Records whose `parent_id` points to a non-existent entity never join to the anchor set and are silently omitted from the hierarchy.

### Defensive Engineering Patterns:
* **Depth Guards**: Always include a hard depth ceiling (`WHERE depth < 20`) to prevent runaway recursion.
* **Cycle Tracking**: Concatenate visited IDs into a delimited string (e.g., `',1,2,5,'`) and ensure the next ID does not already exist in the path string.

Let us inspect a defensive query with an explicit safety depth guard:"""))

    cells.append(('code', """run_query(\"\"\"
WITH RECURSIVE safe_org_traversal AS (
    SELECT 
        employee_id,
        employee_name,
        manager_id,
        0 AS depth,
        ',' || employee_id || ',' AS visited_path
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    SELECT 
        e.employee_id,
        e.employee_name,
        e.manager_id,
        sot.depth + 1,
        sot.visited_path || e.employee_id || ','
    FROM employees e
    JOIN safe_org_traversal sot ON e.manager_id = sot.employee_id
    -- DEFENSIVE GUARDS:
    -- 1. Depth ceiling prevents runaway recursion:
    WHERE sot.depth < 10
    -- 2. Cycle prevention: ensures current employee_id has NOT already been visited:
      AND INSTR(sot.visited_path, ',' || e.employee_id || ',') = 0
)
SELECT 
    employee_id,
    employee_name,
    depth,
    visited_path
FROM safe_org_traversal
ORDER BY depth, employee_id
LIMIT 10;
\"\"\")"""))

    return cells
