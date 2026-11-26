"""
part01_relational_foundations_and_datasets.py - Week 6 Day 40
Sections 1-11: Objectives, Philosophy, Relational Data Foundations,
Primary & Foreign Keys, Relationship Types, 5 Multi-Table E-Commerce Datasets,
Data Dictionary, Relationship Diagram, Reusable Key Integrity Checker.
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(('markdown', """# 🔗 Week 6 — Day 40: Pandas Merge, Join, Concatenation, Relational Data & Multi-Table Analysis
### Phase 4: Data Analysis with Python | 26-Week Data Science & AI Roadmap

---

## 🧭 Day 40 Learning Roadmap & Progression

Welcome to **Day 40**! Over the previous days of Phase 4, you established ironclad competencies:
* **Days 34–36**: High-performance array operations and vectorized broadcasting with **NumPy**.
* **Day 37**: Essential tabular operations with **Pandas Foundations** (Series, DataFrames, indexing, filtering, I/O).
* **Day 38**: Anomaly remediation, deduplication, imputation, and structural repair with **Pandas Data Cleaning**.
* **Day 39**: Multi-dimensional aggregation, transformations, window functions, and cross-tabulation with **Pandas GroupBy**.

Up to this point, almost all analyses assumed a single, self-contained table. In modern enterprise data science, however, **clean single tables do not exist in isolation**. Enterprise databases, data lakes, warehouse facts, dimensions, web logs, and third-party APIs reside across dozens of interconnected tables.

Today you conquer one of the most critical transitions in a professional data scientist's career:

```text
========================================================================================
                              DAY 40 ARCHITECTURAL JOURNEY
========================================================================================
  [Single Table Analysis]
            │
            ▼
  1. RELATIONAL DATA & NORMALIZATION ──► Why real data lives across multiple tables
            │
            ▼
  2. KEYS & CARDINALITY              ──► Primary Keys, Foreign Keys, 1:1, 1:M, M:M bridges
            │
            ▼
  3. RELATIONAL MERGE (pd.merge)     ──► Inner, Left, Right, Outer, Cross, Composite Keys
            │
            ▼
  4. INDEX-BASED JOIN (df.join)      ──► Fast index alignment vs relational merging
            │
            ▼
  5. CONCATENATION (pd.concat)       ──► Row stacking (axis=0) vs column binding (axis=1)
            │
            ▼
  6. INTEGRITY & VALIDATION          ──► validate=, indicator=True, semi-joins, anti-joins
            │
            ▼
  7. CARTESIAN DANGER CONTROL        ──► Diagnosing & preventing silent row multiplication
            │
            ▼
  8. MULTI-TABLE DATA PIPELINE       ──► Grain definition, financial KPIs, e-commerce engine
========================================================================================
```

---

## 🎯 1. Day 40 Learning Objectives

By the end of this intensive hands-on laboratory, you will be able to:
1. **Understand Relational Systems**: Internalize database normalization, entity relationships, and why production data is separated into specialized tables.
2. **Identify & Validate Keys**: Define primary keys and foreign keys; test key uniqueness with `.is_unique` and `.duplicated().sum()`.
3. **Master Relationship Cardinalities**: Formulate mental models and programmatic checks for **One-to-One (1:1)**, **One-to-Many (1:M)**, and **Many-to-Many (M:M)** relationships using bridge/junction tables.
4. **Execute All Relational Joins with `pd.merge()`**: Fluently implement Inner, Left, Right, Outer, and Cross joins with exact semantic precision.
5. **Handle Disparate Column Names & Composite Keys**: Merge seamlessly when key column names diverge (`left_on`, `right_on`) and across composite multi-column keys (`on=['customer_id', 'date']`).
6. **Leverage Index Alignment with `DataFrame.join()`**: Distinguish when index-based `.join()` is faster and more ergonomic than `.merge()`.
7. **Stack & Align Data with `pd.concat()`**: Concatenate vertically (`axis=0`) across time partitions and horizontally (`axis=1`) with rigorous index alignment awareness.
8. **Control Suffixes & Column Collisions**: Eliminate ambiguous `_x` and `_y` columns with explicit `suffixes=('_cust', '_ord')`.
9. **Diagnose Join Quality with `indicator=True`**: Inspect `_merge` distributions (`both`, `left_only`, `right_only`) to audit data coverage.
10. **Implement Semi-Joins & Anti-Joins**: Extract records that match or fail to match related tables without polluting the target schema.
11. **Prevent Silent Row Multiplication**: Uncover the mathematics of Cartesian explosions (e.g., $3 \\times 4 = 12$ rows) and protect downstream analytics from double-counting.
12. **Enforce Structural Constraints with `validate=`**: Guard production pipelines using `validate='one_to_many'`, `validate='many_to_one'`, and `validate='one_to_one'`.
13. **Master Table Grain & Analytical Modeling**: Define exactly what one row represents before and after merging, preventing flawed aggregations.
14. **Bridge Pandas and SQL**: Map Pandas operations directly to SQL `INNER JOIN`, `LEFT JOIN`, `FULL OUTER JOIN`, `CROSS JOIN`, and `UNION ALL`.
15. **Build Enterprise Multi-Table Pipelines**: Integrate customers, orders, items, products, and marketing campaigns into an enterprise analytical datamart.
"""))

    cells.append(('markdown', """---
## 💡 2. Teaching Philosophy: The 10-Step Mastery Cycle

Relational operations cannot be memorized as isolated function calls. Merging is an assertion about the physical and logical structure of your business entities.

Every concept in this notebook adheres to our strict **10-Step Pedagogical Framework**:
```text
Concept ──► Why It Matters ──► Mental Model ──► Syntax ──► Small Example ──► Real-World Dataset ──► Practice ──► Solution ──► Common Pitfalls ──► Professional Insight
```

> **The Golden Rule of Relational Data**:
> *Never merge two tables without first inspecting the grain of both tables, proving key uniqueness, and verifying the expected row count after the join.*
"""))

    cells.append(('markdown', """---
## 🏛️ 3. Relational Data Foundations & Database Normalization

### Why Real Data Lives in Multiple Tables

Imagine storing all e-commerce operations in a single, massive CSV spreadsheet:
* Every time a customer places an order with 5 items, their full name, home address, shipping city, age, and phone number are duplicated across all 5 rows.
* If a product changes price, we must update 100,000 past transaction rows or create conflicting price records.
* If a customer signs up but hasn't ordered yet, how do we record them? We would have to insert a row with null order IDs, null product IDs, and null prices.
* If an order is deleted, we might accidentally erase our only record of a product's description or a customer's address (**deletion anomaly**).

### The Solution: Database Normalization
In relational database design (Codd's Normal Forms), data is factored into **entities**:
* **Entity**: A real-world noun representing people, places, things, or events (e.g., `Customer`, `Product`, `Order`).
* **Normalized Table**: Each table represents exactly **one** entity at a clearly defined level of detail (**grain**).
* **Referential Integrity**: Tables are linked together using shared identifiers called **Keys**.

```text
+---------------------------------------------------------------------------------------+
|                                NORMALIZED ARCHITECTURE                                 |
+---------------------------------------------------------------------------------------+
|  CUSTOMERS TABLE            ORDERS TABLE                   ORDER_ITEMS TABLE          |
|  (1 row per customer)      (1 row per order)              (1 row per line item)       |
|  customer_id [PK] ◄──┐     order_id [PK] ◄────────┐       order_item_id [PK]          |
|  name                │     customer_id [FK] ──────┘       order_id [FK] ──────────────┤
|  city                └──── order_date                     product_id [FK] ───────┐    |
|  segment                   status                         quantity               │    |
|                                                           discount               │    |
|                                                                                  ▼    |
|                                                           PRODUCTS TABLE              |
|                                                           (1 row per product)         |
|                                                           product_id [PK] ◄───────────┘
|                                                           name, price, cost           |
+---------------------------------------------------------------------------------------+
```

### Benefits of Relational Normalization
1. **Zero Redundancy**: Information is stored in exactly one canonical location.
2. **Data Integrity**: Updates happen in one place; updates cannot create contradictory states.
3. **Storage Efficiency**: Compact numeric/string IDs replace repeating strings.
4. **Flexibility**: Analysts can join and recombine entities on the fly for any analytical question.
"""))

    cells.append(('markdown', """---
## ⚖️ 4. Single Table vs. Multiple Table Analysis

| Dimension | Single Flat Table (Denormalized) | Multi-Table Relational Model |
| :--- | :--- | :--- |
| **Storage Footprint** | Massive due to repeating string attributes across rows | Minimal; normalized entities stored once |
| **Update Anomalies** | High risk; changing an address requires rewriting millions of rows | Zero; update 1 row in the `customers` table |
| **Missing Entity Capture**| Hard; cannot easily record a customer with 0 orders without NaNs | Trivial; customer exists in `customers` table independently |
| **Query Complexity** | Simple filtering/grouping (no joins needed) | Requires deliberate relational joins & key validation |
| **Risk of Calculation Error**| High risk of double-counting parent totals when aggregating child rows | Requires strict adherence to **table grain** before aggregating |
| **Enterprise Standard** | Used in final analytical marts and OLAP feature stores | Standard OLTP storage for production transactional backends |
"""))

    cells.append(('markdown', """---
## 🔑 5. Primary Keys: Identifying Unique Records

A **Primary Key (PK)** is a column (or combination of columns) that **uniquely identifies** every individual row in a table.

### Formal Properties of a Primary Key:
1. **Uniqueness**: No two rows can share the exact same primary key value.
2. **Non-Null**: A primary key value can never be `NaN`, `None`, or empty.
3. **Immutability**: Primary keys should rarely, if ever, change over time.

### Checking Key Uniqueness in Pandas
Never assume an ID column is unique just because of its name. Always verify:
```python
# 1. Boolean check for uniqueness
df['customer_id'].is_unique

# 2. Count of duplicate keys (must equal 0 for a valid PK)
df['customer_id'].duplicated().sum()

# 3. Check for missing values (must equal 0 for a valid PK)
df['customer_id'].isna().sum()
```

If `duplicated().sum() > 0`, that column **cannot** safely serve as a primary key. Merging on it will cause row multiplication!
"""))

    cells.append(('markdown', """---
## 🔗 6. Foreign Keys: Establishing Cross-Table Links

A **Foreign Key (FK)** is a column in one table whose values reference the **Primary Key** of another table.

* The table containing the Primary Key is called the **Parent Table** (or Referenced Table).
* The table containing the Foreign Key is called the **Child Table** (or Referencing Table).

### Example:
* In `customers`, `customer_id` is the **Primary Key** (each customer appears exactly once).
* In `orders`, `customer_id` is a **Foreign Key** referencing `customers.customer_id`. A customer can place 0, 1, or 50 orders, so `customer_id` may repeat multiple times in `orders`.

```text
    PARENT TABLE: customers                      CHILD TABLE: orders
+-------------+---------------+          +----------+-------------+------------+
| customer_id | customer_name |          | order_id | customer_id | order_date |
+-------------+---------------+          +----------+-------------+------------+
| CUST_001    | Alice Smith   | ◄──┐     | ORD_101  | CUST_001    | 2024-05-01 |
| CUST_002    | Bob Johnson   |    ├─────| ORD_102  | CUST_001    | 2024-05-15 |
| CUST_003    | Carol Davis   | ◄──┼─────| ORD_103  | CUST_003    | 2024-05-20 |
+-------------+---------------+    └─────| ORD_104  | CUST_001    | 2024-06-02 |
                                         +----------+-------------+------------+
```

### Referential Integrity
A database enforces **Referential Integrity** if every Foreign Key value in the child table matches an existing Primary Key in the parent table.
When an order contains a `customer_id` that does **not** exist in `customers`, that order is called an **orphan record**. In real-world data pipelines, orphan records occur frequently due to deleted accounts, legacy sync errors, or distributed latency.
"""))

    cells.append(('markdown', """---
## 🔀 7. Relationship Types & Cardinality

The relationship between two tables is characterized by its **cardinality** (how many records in Table A match records in Table B).

```text
+-------------------+--------------------------------------------+-------------------------------------+
| Relationship Type | Definition                                 | Real-World Example                  |
+-------------------+--------------------------------------------+-------------------------------------+
| One-to-One (1:1)  | 1 row in Table A matches exactly 1 row in B| Customer ──► Customer Profile / KYC |
| One-to-Many (1:M) | 1 row in Table A matches N rows in Table B | Customer ──► Orders                 |
| Many-to-One (M:1) | N rows in Table A match 1 row in Table B   | Orders ──► Customer (reverse perspective) |
| Many-to-Many (M:M)| N rows in Table A match M rows in Table B  | Orders ◄──► Products                |
+-------------------+--------------------------------------------+-------------------------------------+
```

### The Many-to-Many Dilemma & Bridge (Junction) Tables
Direct Many-to-Many relationships cannot be modeled directly with a simple Foreign Key column without violating relational rules:
* One order contains multiple products.
* One product is sold in thousands of different orders.

To resolve this, relational architectures introduce a **Bridge Table** (also known as a **Junction Table** or **Associative Entity**):
* The bridge table is `order_items`.
* It decomposes the Many-to-Many relationship into **two One-to-Many relationships**:
  1. `orders (1)` ──► `order_items (Many)`
  2. `products (1)` ──► `order_items (Many)`

```text
  ORDERS (1)
     │
     ▼ (M)
ORDER_ITEMS (Bridge Table: order_id + product_id + quantity + discount)
     ▲ (M)
     │
  PRODUCTS (1)
```
"""))

    cells.append(('markdown', """---
## 🏭 8. Generating the Real-World E-Commerce Multi-Table Database

To master production-grade data science, toy 3-row DataFrames are insufficient. We now generate a realistic, reproducible **5-table e-commerce relational ecosystem** containing over **95,000 total records**.

### Designed-In Real-World Imperfections:
1. **Unmatched Customers**: 200 customers in `customers` have placed zero orders (dormant accounts).
2. **Orphan Orders**: 150 orders in `orders` reference non-existent customer IDs (legacy data glitches).
3. **Dead Inventory**: 40 products in `products` have never been purchased.
4. **Orphan Order Items**: 120 order items reference non-existent products or cancelled orders.
5. **Marketing Leads**: 250 leads in `marketing` never converted into registered customers.
6. **Realistic 1:M Multiplicity**: Customers place anywhere from 1 to 20+ orders; orders contain 1 to 6 order items.

Let's execute the synthetic generation script with a fixed random seed (`seed=42`) for 100% reproducibility.
"""))

    cells.append(('code', """# Environment setup & synthetic multi-table dataset generator
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime

# Fix random seed for exact reproducibility across all machines
rng = np.random.default_rng(42)

print("Building realistic multi-table relational dataset...")

# ==============================================================================
# TABLE 1: CUSTOMERS (5,000 rows)
# Grain: 1 row per unique registered customer
# ==============================================================================
n_customers = 5000
cust_ids = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]

first_names = ["James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael", "Linda",
               "David", "Elizabeth", "William", "Barbara", "Richard", "Susan", "Joseph", "Jessica",
               "Thomas", "Sarah", "Charles", "Karen", "Christopher", "Nancy", "Daniel", "Lisa",
               "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra", "Donald", "Ashley"]
last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
              "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas",
              "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson", "White", "Harris"]

sampled_first = rng.choice(first_names, size=n_customers)
sampled_last = rng.choice(last_names, size=n_customers)
cust_names = [f"{f} {l}" for f, l in zip(sampled_first, sampled_last)]

cities_regions = [
    ("New York", "East"), ("Boston", "East"), ("Philadelphia", "East"),
    ("Los Angeles", "West"), ("San Francisco", "West"), ("Seattle", "West"),
    ("Chicago", "Midwest"), ("Detroit", "Midwest"), ("Minneapolis", "Midwest"),
    ("Houston", "South"), ("Atlanta", "South"), ("Dallas", "South"), ("Miami", "South")
]
sampled_geo = [cities_regions[i] for i in rng.choice(len(cities_regions), size=n_customers)]
cust_cities = [g[0] for g in sampled_geo]
cust_regions = [g[1] for g in sampled_geo]

cust_genders = rng.choice(["Female", "Male", "Non-Binary"], size=n_customers, p=[0.50, 0.46, 0.04])
cust_ages = rng.integers(18, 76, size=n_customers)
cust_segments = rng.choice(["Consumer", "Corporate", "Small Business"], size=n_customers, p=[0.60, 0.25, 0.15])

start_date = pd.Timestamp("2022-01-01")
random_days = rng.integers(0, 730, size=n_customers)
cust_signup_dates = [start_date + pd.Timedelta(days=int(d)) for d in random_days]

customers = pd.DataFrame({
    "customer_id": cust_ids,
    "customer_name": cust_names,
    "gender": cust_genders,
    "age": cust_ages,
    "city": cust_cities,
    "region": cust_regions,
    "signup_date": cust_signup_dates,
    "customer_segment": cust_segments
})

# ==============================================================================
# TABLE 2: PRODUCTS (500 rows)
# Grain: 1 row per unique product SKU
# ==============================================================================
n_products = 500
prod_ids = [f"PROD_{i:04d}" for i in range(1, n_products + 1)]

categories_tree = {
    "Electronics": ["Smartphones", "Laptops", "Audio", "Accessories", "Wearables"],
    "Home & Kitchen": ["Cookware", "Small Appliances", "Furniture", "Bedding", "Decor"],
    "Apparel": ["Men's Wear", "Women's Wear", "Footwear", "Activewear", "Outerwear"],
    "Books & Media": ["Fiction", "Non-Fiction", "Technical", "Audiobooks", "Educational"],
    "Sports & Outdoors": ["Fitness Equipment", "Camping", "Cycling", "Team Sports", "Water Sports"]
}

prod_categories = []
prod_subcategories = []
prod_names = []
brands = ["ApexTech", "Nexus", "Vertex", "AuraHome", "Solstice", "Cascade", "Titan", "EcoLiving", "PulseSport", "Omni"]

for i in range(1, n_products + 1):
    cat = rng.choice(list(categories_tree.keys()))
    sub = rng.choice(categories_tree[cat])
    brand = rng.choice(brands)
    prod_categories.append(cat)
    prod_subcategories.append(sub)
    prod_names.append(f"{brand} {sub} Model-{i:03d}")

prod_brands = rng.choice(brands, size=n_products)
# Prices vary by category
base_prices = {"Electronics": 249.99, "Home & Kitchen": 79.99, "Apparel": 49.99, "Books & Media": 24.99, "Sports & Outdoors": 119.99}
prod_prices = []
prod_costs = []

for cat in prod_categories:
    bp = base_prices[cat]
    multiplier = rng.uniform(0.3, 3.5)
    price = round(bp * multiplier, 2)
    margin = rng.uniform(0.35, 0.70)
    cost = round(price * (1 - margin), 2)
    prod_prices.append(price)
    prod_costs.append(cost)

products = pd.DataFrame({
    "product_id": prod_ids,
    "product_name": prod_names,
    "category": prod_categories,
    "subcategory": prod_subcategories,
    "unit_price": prod_prices,
    "cost": prod_costs,
    "brand": prod_brands
})

# ==============================================================================
# TABLE 3: ORDERS (25,000 rows)
# Grain: 1 row per customer transaction/order
# ==============================================================================
n_orders = 25000
order_ids = [f"ORD_{i:06d}" for i in range(1, n_orders + 1)]

# 200 customers (indices 4800 to 4999) never order (unmatched customers)
active_cust_pool = cust_ids[:4800]
# Introduce 150 orphan orders with customer IDs that do NOT exist in customers (CUST_99001 to CUST_99150)
orphan_cust_pool = [f"CUST_99{i:03d}" for i in range(1, 151)]

# Sample active customers with a Pareto distribution (some power buyers)
weights = rng.pareto(a=1.5, size=len(active_cust_pool))
weights /= weights.sum()

sampled_active_custs = rng.choice(active_cust_pool, size=n_orders - 150, p=weights)
sampled_orphan_custs = rng.choice(orphan_cust_pool, size=150)
order_cust_ids = np.concatenate([sampled_active_custs, sampled_orphan_custs])
rng.shuffle(order_cust_ids)

order_start = pd.Timestamp("2024-01-01")
order_days = rng.integers(0, 545, size=n_orders)
order_dates = [order_start + pd.Timedelta(days=int(d)) for d in order_days]

order_statuses = rng.choice(["Completed", "Shipped", "Processing", "Cancelled", "Returned"],
                            size=n_orders, p=[0.72, 0.14, 0.06, 0.05, 0.03])
payment_methods = rng.choice(["Credit Card", "PayPal", "Debit Card", "Apple Pay", "Gift Card"],
                             size=n_orders, p=[0.55, 0.22, 0.12, 0.08, 0.03])

shipping_cities = [cities_regions[i][0] for i in rng.choice(len(cities_regions), size=n_orders)]

orders = pd.DataFrame({
    "order_id": order_ids,
    "customer_id": order_cust_ids,
    "order_date": order_dates,
    "order_status": order_statuses,
    "payment_method": payment_methods,
    "shipping_city": shipping_cities
})

# ==============================================================================
# TABLE 4: ORDER_ITEMS (62,500 rows)
# Grain: 1 row per individual line item in an order (Bridge table)
# ==============================================================================
# Each order has 1 to 5 items
items_per_order = rng.integers(1, 6, size=n_orders)
total_items = int(items_per_order.sum()) # approx 62,500 - 75,000

# Active products: exclude the last 40 products (PROD_0461 to PROD_0500 are dead inventory)
active_prods = prod_ids[:460]
# Orphan products: 120 items reference PROD_9991 to PROD_9999
orphan_prods = [f"PROD_99{i:02d}" for i in range(1, 10)]

repeated_order_ids = np.repeat(order_ids, items_per_order)
n_actual_items = len(repeated_order_ids)

sampled_item_prods = rng.choice(active_prods, size=n_actual_items)
# Inject 120 orphan product references
orphan_indices = rng.choice(n_actual_items, size=120, replace=False)
sampled_item_prods[orphan_indices] = rng.choice(orphan_prods, size=120)

item_quantities = rng.choice([1, 2, 3, 4, 5, 8], size=n_actual_items, p=[0.60, 0.22, 0.10, 0.05, 0.02, 0.01])
item_discounts = rng.choice([0.00, 0.05, 0.10, 0.15, 0.20, 0.25], size=n_actual_items, p=[0.55, 0.15, 0.15, 0.08, 0.05, 0.02])

order_items = pd.DataFrame({
    "order_id": repeated_order_ids,
    "product_id": sampled_item_prods,
    "quantity": item_quantities,
    "discount": item_discounts
}).drop_duplicates(subset=["order_id", "product_id"]).reset_index(drop=True)

# ==============================================================================
# TABLE 5: MARKETING (5,000 rows)
# Grain: 1 row per customer campaign acquisition record
# ==============================================================================
n_marketing = 5000
# 4,750 match existing customers, 250 are orphan marketing leads
mkt_cust_existing = cust_ids[:4750]
mkt_cust_orphan = [f"LEAD_{i:05d}" for i in range(1, 251)]
mkt_cust_ids = np.concatenate([mkt_cust_existing, mkt_cust_orphan])
rng.shuffle(mkt_cust_ids)

campaigns = ["Winter_Sale_24", "Spring_Blast_24", "Summer_Madness_24", "Black_Friday_24", "New_Year_25", "Brand_Awareness"]
channels = ["Google Ads", "Meta Ads", "Organic Search", "Email", "Affiliate", "TikTok Ads"]

mkt_campaigns = rng.choice(campaigns, size=n_marketing)
mkt_channels = rng.choice(channels, size=n_marketing, p=[0.30, 0.28, 0.15, 0.12, 0.08, 0.07])
mkt_cac = np.round(rng.uniform(5.0, 125.0, size=n_marketing), 2)
mkt_conversions = rng.choice([1, 0], size=n_marketing, p=[0.82, 0.18])

marketing = pd.DataFrame({
    "customer_id": mkt_cust_ids,
    "campaign": mkt_campaigns,
    "channel": mkt_channels,
    "acquisition_cost": mkt_cac,
    "conversion_flag": mkt_conversions
})

print(f"Generated 5 enterprise tables successfully:")
print(f"  * customers   : {customers.shape[0]:,d} rows x {customers.shape[1]} cols")
print(f"  * products    : {products.shape[0]:,d} rows x {products.shape[1]} cols")
print(f"  * orders      : {orders.shape[0]:,d} rows x {orders.shape[1]} cols")
print(f"  * order_items : {order_items.shape[0]:,d} rows x {order_items.shape[1]} cols")
print(f"  * marketing   : {marketing.shape[0]:,d} rows x {marketing.shape[1]} cols")
"""))

    cells.append(('markdown', """---
## 📖 9. Enterprise Data Dictionary

A production data scientist must understand the formal **grain**, **purpose**, and **keys** of every table before writing a single line of join logic.

| Table Name | Entity & Grain | Primary Key (PK) | Foreign Keys (FK) | Core Attributes | Relationship to Other Tables |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`customers`** | **Customer**: 1 row = 1 unique registered user | `customer_id` | *None* | `customer_name`, `gender`, `age`, `city`, `region`, `signup_date`, `customer_segment` | **1 : Many** with `orders`; **1 : 1** with `marketing` |
| **`products`** | **Product SKU**: 1 row = 1 catalog product | `product_id` | *None* | `product_name`, `category`, `subcategory`, `unit_price`, `cost`, `brand` | **1 : Many** with `order_items` |
| **`orders`** | **Order Transaction**: 1 row = 1 customer checkout event | `order_id` | `customer_id` ──► `customers.customer_id` | `order_date`, `order_status`, `payment_method`, `shipping_city` | **Many : 1** with `customers`; **1 : Many** with `order_items` |
| **`order_items`** | **Line Item (Bridge)**: 1 row = 1 product inside a specific order | `(order_id, product_id)` (Composite) | `order_id` ──► `orders.order_id`<br>`product_id` ──► `products.product_id` | `quantity`, `discount` | **Many : 1** with `orders`; **Many : 1** with `products` |
| **`marketing`** | **Campaign Acquisition**: 1 row = 1 acquired prospect/customer | `customer_id` | `customer_id` ──► `customers.customer_id` | `campaign`, `channel`, `acquisition_cost`, `conversion_flag` | **1 : 1** (or 0:1) with `customers` |
"""))

    cells.append(('markdown', """---
## 🗺️ 10. Entity Relationship Diagram (ERD)

Here is the structural schematic of our 5-table ecosystem. Note the cardinalities ($1$ vs $M$) and the central role of `order_items` as the junction table bridging orders and products:

```text
========================================================================================
                          ENTERPRISE ENTITY RELATIONSHIP DIAGRAM
========================================================================================

    +-------------------+                       +-------------------+
    |     MARKETING     |                       |     CUSTOMERS     |
    +-------------------+                       +-------------------+
    | customer_id  [PK] |                       | customer_id  [PK] |
    | campaign          |        1 : 1          | customer_name     |
    | channel           | ◄───────────────────► | gender, age       |
    | acquisition_cost  |    (Optional 0:1)     | city, region      |
    | conversion_flag   |                       | signup_date       |
    +-------------------+                       | customer_segment  |
                                                +-------------------+
                                                          │ 1
                                                          │
                                                          │ M
                                                +-------------------+
                                                |      ORDERS       |
                                                +-------------------+
                                                | order_id     [PK] |
                                                | customer_id  [FK] |
                                                | order_date        |
                                                | order_status      |
                                                | payment_method    |
                                                | shipping_city     |
                                                +-------------------+
                                                          │ 1
                                                          │
                                                          │ M
    +-------------------+                       +-------------------+
    |     PRODUCTS      |                       |    ORDER_ITEMS    |
    |                   |                       |  (Junction / Bridge)|
    +-------------------+                       +-------------------+
    | product_id   [PK] | ◄───────────────────  | order_id     [FK] |
    | product_name      |        1 : M          | product_id   [FK] |
    | category          |                       | quantity          |
    | subcategory       |                       | discount          |
    | unit_price, cost  |                       +-------------------+
    | brand             |
    +-------------------+
========================================================================================
```
"""))

    cells.append(('markdown', """---
## 🔬 11. Key Validation & Reusable Audit Engine

Before you attempt any join or merge in production, you must execute a strict **Pre-Merge Audit**:
1. **Uniqueness**: Is the candidate key truly unique in the parent table?
2. **Missingness**: Are there nulls in the key columns?
3. **Data Type Alignment**: Are both keys identical types (e.g., both integer, both string)? A string `"101"` will **never** match integer `101`.
4. **Referential Integrity**: What percentage of foreign keys find a match in the parent table?

Let's build a production-grade, reusable key audit function: `check_key_integrity()`.
"""))

    cells.append(('code', """# Production-Grade Reusable Key Integrity Audit Function
def check_key_integrity(df, key_col, table_name="Table"):
    \"\"\"
    Audits a candidate key column for nulls, duplicates, uniqueness, and data type.
    Returns a standardized dictionary of diagnostic metrics.
    \"\"\"
    total_rows = len(df)
    null_count = int(df[key_col].isna().sum())
    null_pct = (null_count / total_rows) * 100 if total_rows > 0 else 0.0
    
    # Non-null values for uniqueness inspection
    valid_series = df[key_col].dropna()
    unique_count = int(valid_series.nunique())
    dup_count = int(valid_series.duplicated().sum())
    is_unique = (dup_count == 0) and (null_count == 0)
    dtype_str = str(df[key_col].dtype)
    
    print(f"=== KEY AUDIT: [{table_name}].[{key_col}] ===")
    print(f"  * Total Rows       : {total_rows:,d}")
    print(f"  * Data Type        : {dtype_str}")
    print(f"  * Null Values      : {null_count:,d} ({null_pct:.2f}%)")
    print(f"  * Unique Values    : {unique_count:,d}")
    print(f"  * Duplicate Rows   : {dup_count:,d}")
    print(f"  * Candidate PK?    : {'✅ VALID PRIMARY KEY' if is_unique else '❌ CANNOT BE PRIMARY KEY (Duplicates or Nulls found)'}")
    print("-" * 55)
    
    return {
        "table": table_name,
        "key_col": key_col,
        "total_rows": total_rows,
        "null_count": null_count,
        "unique_count": unique_count,
        "duplicate_count": dup_count,
        "is_unique": is_unique,
        "dtype": dtype_str
    }

# Execute audits across our primary tables
audit_cust = check_key_integrity(customers, "customer_id", "customers")
audit_prod = check_key_integrity(products, "product_id", "products")
audit_ord_pk = check_key_integrity(orders, "order_id", "orders")
audit_ord_fk = check_key_integrity(orders, "customer_id", "orders (as FK)")
"""))

    return cells
