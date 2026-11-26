"""
generate_data.py
Creates SQLite in-memory database with tables:
- customers (500 + intentional defects)
- products (100 + intentional defects)
- orders (2000 + intentional defects)
- order_items (5000+ + intentional defects)
- employees (hierarchical + intentional defects)
- categories (hierarchical + intentional defects)
"""
import sqlite3
import pandas as pd
import numpy as np

def init_database():
    rng = np.random.default_rng(42)
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()

    # DDL
    cursor.executescript("""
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
    """)

    # 1. Customers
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

    # Intentional Data Quality defects in Customers:
    # 10 NULL cities
    cust_df.loc[rng.choice(n_customers, size=10, replace=False), 'city'] = None
    # 15 NULL incomes
    cust_df.loc[rng.choice(n_customers, size=15, replace=False), 'income'] = None
    # 3 impossible ages
    cust_df.loc[12, 'age'] = -5
    cust_df.loc[45, 'age'] = 145
    cust_df.loc[88, 'age'] = 220
    # Inconsistent city casing
    cust_df.loc[20, 'city'] = 'new york'
    cust_df.loc[21, 'city'] = 'NEW YORK'
    cust_df.loc[22, 'city'] = 'los angeles'
    # Intentional duplicate customer entries (rows with identical name, gender, signup)
    dup_row = cust_df.iloc[10:11].copy()
    dup_row['customer_id'] = 501
    cust_df = pd.concat([cust_df, dup_row], ignore_index=True)

    cust_df.to_sql('customers', conn, if_exists='append', index=False)

    # 2. Categories (Hierarchical Table)
    # Root: Electronics (1), Home & Kitchen (2), Apparel & Footwear (3), Sports & Outdoors (4)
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
        # Intentional Defect: Orphan category with non-existent parent
        (999, 'Experimental Quantum Gear', 8888)
    ]
    categories_df = pd.DataFrame(cat_data, columns=['category_id', 'category_name', 'parent_category_id'])
    categories_df.to_sql('categories', conn, if_exists='append', index=False)

    # 3. Employees (Hierarchical Table)
    emp_data = [
        # CEO (Level 0)
        (1, 'Alice Vance', None, 'Executive', 360000.0),
        # VPs (Level 1)
        (2, 'Bob Smith', 1, 'Engineering', 195000.0),
        (3, 'Carol White', 1, 'Sales', 185000.0),
        (4, 'David Green', 1, 'Operations', 170000.0),
        (5, 'Elena Rostova', 1, 'Product', 180000.0),
        # Directors (Level 2)
        (6, 'Frank Miller', 2, 'Engineering', 150000.0),
        (7, 'Grace Hopper', 2, 'Engineering', 155000.0),
        (8, 'Henry Ford', 3, 'Sales', 135000.0),
        (9, 'Isabel Diaz', 3, 'Sales', 130000.0),
        (10, 'Jack Ryan', 4, 'Operations', 125000.0),
        (11, 'Karen Page', 5, 'Product', 135000.0),
        # Managers & Senior Staff (Level 3)
        (12, 'Leo Tolstoy', 6, 'Engineering', 115000.0),
        (13, 'Mona Lisa', 6, 'Engineering', 118000.0),
        (14, 'Neil Armstrong', 7, 'Engineering', 120000.0),
        (15, 'Olivia Wilde', 7, 'Engineering', 112000.0),
        (16, 'Peter Parker', 8, 'Sales', 98000.0),
        (17, 'Quinn Fabray', 8, 'Sales', 95000.0),
        (18, 'Rachel Green', 9, 'Sales', 92000.0),
        (19, 'Steve Rogers', 10, 'Operations', 90000.0),
        (20, 'Tony Stark', 11, 'Product', 115000.0),
        # Staff ICs (Level 4)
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
        # Intentional Data Quality Defects:
        # Orphan employee pointing to non-existent manager
        (31, 'Orphan Operative', 7777, 'Operations', 75000.0),
        # Negative salary
        (32, 'Glitch Worker', 6, 'Engineering', -45000.0)
    ]
    employees_df = pd.DataFrame(emp_data, columns=['employee_id', 'employee_name', 'manager_id', 'department', 'salary'])
    employees_df.to_sql('employees', conn, if_exists='append', index=False)

    # 4. Products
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
                    'product_name': f"{itm} (v{rng.integers(1, 5)})",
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
            'product_name': f"Specialized Accessory Model-{len(prod_rows)+1}",
            'category': 'Electronics',
            'subcategory': 'Accessories',
            'price': p_price,
            'cost': round(p_price * 0.55, 2)
        })

    products_df = pd.DataFrame(prod_rows)
    # Intentional Data Quality defects in Products:
    # 2 rows with negative price
    products_df.loc[len(products_df)] = {
        'product_id': 96, 'product_name': 'Defective Pricing Widget A', 'category': 'Electronics',
        'subcategory': 'Accessories', 'price': -19.99, 'cost': 12.00
    }
    products_df.loc[len(products_df)] = {
        'product_id': 97, 'product_name': 'Defective Pricing Widget B', 'category': 'Home & Kitchen',
        'subcategory': 'Small Appliances', 'price': -5.00, 'cost': 25.00
    }
    # 1 row with price < cost (loss making)
    products_df.loc[len(products_df)] = {
        'product_id': 98, 'product_name': 'Subsidized Hardware Starter', 'category': 'Electronics',
        'subcategory': 'Laptops', 'price': 50.00, 'cost': 350.00
    }
    # 2 rows with NULL category
    products_df.loc[len(products_df)] = {
        'product_id': 99, 'product_name': 'Unclassified Clearance Item 1', 'category': None,
        'subcategory': 'Unassigned', 'price': 29.99, 'cost': 15.00
    }
    products_df.loc[len(products_df)] = {
        'product_id': 100, 'product_name': 'Unclassified Clearance Item 2', 'category': None,
        'subcategory': 'Unassigned', 'price': 39.99, 'cost': 20.00
    }
    # Intentional duplicate product name
    products_df.loc[len(products_df)] = {
        'product_id': 101, 'product_name': products_df.loc[0, 'product_name'], 'category': 'Electronics',
        'subcategory': 'Laptops', 'price': products_df.loc[0, 'price'], 'cost': products_df.loc[0, 'cost']
    }

    products_df.to_sql('products', conn, if_exists='append', index=False)

    # 5. Orders
    n_orders = 2000
    # Customer IDs 1 to 450 make normal orders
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

    # Intentional defects in Orders:
    # 6 orphan orders pointing to non-existent customers
    orphan_cust_orders = [2001, 2002, 2003, 2004, 2005, 2006]
    for i, o_id in enumerate(orphan_cust_orders):
        orders_df.loc[len(orders_df)] = {
            'order_id': o_id,
            'customer_id': 9991 + i,  # non-existent customer
            'order_date': '2024-06-15',
            'status': 'Completed',
            'payment_method': 'Credit Card',
            'shipping_city': 'Dallas'
        }

    # 4 orders with invalid / typo statuses
    orders_df.loc[15, 'status'] = 'Pendingg'
    orders_df.loc[32, 'status'] = 'CANCELLED_UNCONFIRMED'
    orders_df.loc[48, 'status'] = 'UNKNOWN'
    orders_df.loc[72, 'status'] = None

    # 2 future order dates
    orders_df.loc[100, 'order_date'] = '2029-12-31'
    orders_df.loc[101, 'order_date'] = '2030-01-01'

    orders_df.to_sql('orders', conn, if_exists='append', index=False)

    # 6. Order Items
    order_item_rows = []
    oi_id = 1
    valid_products = products_df[products_df['price'] > 0]['product_id'].values
    prod_price_map = dict(zip(products_df['product_id'], products_df['price']))

    # Loop through normal orders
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

    # Intentional defects in Order Items:
    # 3 rows with negative quantity
    oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 10, 'product_id': 5, 'quantity': -3, 'unit_price': 150.0, 'discount': 0.0}
    oi_id += 1
    oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 25, 'product_id': 12, 'quantity': -1, 'unit_price': 80.0, 'discount': 0.0}
    oi_id += 1
    oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 40, 'product_id': 18, 'quantity': -5, 'unit_price': 220.0, 'discount': 0.0}
    oi_id += 1

    # 2 rows with invalid discount (> 1.0 or < 0.0)
    oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 50, 'product_id': 8, 'quantity': 1, 'unit_price': 100.0, 'discount': 1.50}
    oi_id += 1
    oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 55, 'product_id': 14, 'quantity': 2, 'unit_price': 120.0, 'discount': -0.15}
    oi_id += 1

    # 4 orphan order_items referencing non-existent order_id
    for k in range(4):
        oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 99990 + k, 'product_id': 3, 'quantity': 1, 'unit_price': 90.0, 'discount': 0.0}
        oi_id += 1

    # 4 orphan order_items referencing non-existent product_id
    for k in range(4):
        oi_df.loc[len(oi_df)] = {'order_item_id': oi_id, 'order_id': 100, 'product_id': 88880 + k, 'quantity': 1, 'unit_price': 50.0, 'discount': 0.0}
        oi_id += 1

    oi_df.to_sql('order_items', conn, if_exists='append', index=False)

    return conn

if __name__ == "__main__":
    c = init_database()
    print("Database successfully generated and populated:")
    for tbl in ['customers', 'categories', 'employees', 'products', 'orders', 'order_items']:
        cnt = pd.read_sql_query(f"SELECT COUNT(*) as c FROM {tbl}", c).iloc[0]['c']
        print(f"  * {tbl:12s}: {cnt:,} rows")
