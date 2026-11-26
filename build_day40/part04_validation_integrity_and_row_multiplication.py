"""
part04_validation_integrity_and_row_multiplication.py - Week 6 Day 40
Sections 31-42: indicator=True, Finding Unmatched Records, Semi-Joins, Anti-Joins,
Row Multiplication Mechanics, Cartesian Horror Stories, validate= Parameter,
Merge Validation Workflow, 1:M, M:1, 1:1, and M:M Validations.
"""

def get_cells():
    cells = []

    # Section 31: indicator=True
    cells.append(('markdown', r"""---
## 🕵️ 31. Data Quality Auditing with `indicator=True`

In production, you should never blindly trust that a merge captured 100% of your data.
Passing `indicator=True` to `pd.merge()` is your first line of defense.

It appends an internal column named `_merge` with three possible categories:
* `'both'`: The key was successfully found in both DataFrames.
* `'left_only'`: The key existed in the left DataFrame but had no match in the right.
* `'right_only'`: The key existed in the right DataFrame but had no match in the left.

### Diagnostic Workflow:
```python
audit = pd.merge(df_a, df_b, on="key", how="outer", indicator=True)
audit["_merge"].value_counts()
```
"""))

    cells.append(('code', """# 31. Auditing Coverage Between Orders and Customers
orders_cust_audit = pd.merge(
    orders,
    customers,
    on="customer_id",
    how="outer",
    indicator=True
)

print("=== MERGE AUDIT REPORT: orders <-> customers ===")
audit_counts = orders_cust_audit["_merge"].value_counts()
print(audit_counts)

n_both = audit_counts["both"]
n_left_only = audit_counts["left_only"]
n_right_only = audit_counts["right_only"]

print(f"\\nBusiness Diagnostics:")
print(f"  * Matched Transactions      : {n_both:,d}")
print(f"  * Orphan Orders (No Cust)   : {n_left_only:,d}")
print(f"  * Inactive Custs (0 Orders) : {n_right_only:,d}")
"""))

    # Section 32: Finding Unmatched Records
    cells.append(('markdown', r"""---
## 🔍 32. Finding Unmatched Records Across the Business Ecosystem

Using `indicator=True`, we can instantly answer critical operational data quality questions:

1. **Orphan Orders**: Orders placed by non-existent customer accounts.
2. **Dormant Customers**: Registered customers who have never completed a transaction.
3. **Dead Inventory**: Products sitting in the catalog that have never appeared in any order item.
4. **Unconverted Leads**: Marketing prospects that never completed registration.
"""))

    cells.append(('code', """# 32. Extracting Unmatched Records
# 1. Orphan Orders (left_only from outer join)
orphan_orders = orders_cust_audit[orders_cust_audit["_merge"] == "left_only"][["order_id", "customer_id", "order_date", "order_status"]]
print(f"1. Orphan Orders Found : {len(orphan_orders):,d}")

# 2. Dormant Customers (right_only from outer join)
dormant_customers = orders_cust_audit[orders_cust_audit["_merge"] == "right_only"][["customer_id", "customer_name", "city", "signup_date"]]
print(f"2. Dormant Customers Found: {len(dormant_customers):,d}")

# 3. Dead Inventory (Products never ordered)
prod_item_audit = pd.merge(
    products[["product_id", "product_name", "category", "unit_price"]],
    order_items[["product_id"]].drop_duplicates(),
    on="product_id",
    how="left",
    indicator=True
)
dead_inventory = prod_item_audit[prod_item_audit["_merge"] == "left_only"]
print(f"3. Dead Inventory Products: {len(dead_inventory):,d}")

# 4. Marketing Leads without a Customer Account
mkt_cust_audit = pd.merge(
    marketing,
    customers[["customer_id"]],
    on="customer_id",
    how="left",
    indicator=True
)
orphan_leads = mkt_cust_audit[mkt_cust_audit["_merge"] == "left_only"]
print(f"4. Orphan Marketing Leads : {len(orphan_leads):,d}")
"""))

    # Section 33: Semi-Joins
    cells.append(('markdown', r"""---
## 🚪 33. The Semi-Join Concept: Filtering by Existence

A **Semi-Join** answers the question:
> *"Which records in Table A have at least one matching record in Table B?"*

### Critical Distinction:
Unlike an Inner Join, a Semi-Join:
1. **Never duplicates rows** in Table A if multiple matches exist in Table B.
2. **Never attaches columns** from Table B. It acts purely as an existential filter!

### Pandas Implementation:
The most idiomatic and performant way to write a Semi-Join in Pandas is using `.isin()`:
```python
semi_join = table_a[table_a['key'].isin(table_b['key'])]
```
"""))

    cells.append(('code', """# 33. Semi-Join Example: Active Customers
# Analytical Question: Which customers have placed at least one completed order?
completed_orders = orders[orders["order_status"] == "Completed"]

# Semi-Join: Keep customer records whose ID exists in completed_orders
active_customers_semi = customers[customers["customer_id"].isin(completed_orders["customer_id"])].copy()

print("=== SEMI-JOIN (CUSTOMERS WITH COMPLETED ORDERS) ===")
print(f"Total Registered Customers : {len(customers):,d}")
print(f"Active Customers with Orders: {len(active_customers_semi):,d}")
print(f"Customer schema unchanged  : {list(active_customers_semi.columns)}")
active_customers_semi.head(4)
"""))

    # Section 34: Anti-Joins
    cells.append(('markdown', r"""---
## 🚫 34. The Anti-Join Concept: Filtering by Absence

An **Anti-Join** answers the inverse question:
> *"Which records in Table A have ZERO matching records in Table B?"*

### Applications:
* Finding churned or inactive users.
* Identifying products that failed to sell during a promotion.
* Auditing missing invoices or unbilled time entries.

### Pandas Implementation:
Using boolean negation `~` with `.isin()`:
```python
anti_join = table_a[~table_a['key'].isin(table_b['key'])]
```
Or via `how="left"` merge with `indicator=True` filtering for `left_only`.
"""))

    cells.append(('code', """# 34. Anti-Join Example: Inactive Customers Target List
# Analytical Question: Which customers have never placed ANY order?
# We want their contact details for a win-back discount campaign.
inactive_customers_anti = customers[~customers["customer_id"].isin(orders["customer_id"])].copy()

print("=== ANTI-JOIN (CUSTOMERS WITH ZERO TRANSACTIONS) ===")
print(f"Inactive Customers to Target: {len(inactive_customers_anti):,d}")
assert len(inactive_customers_anti) == len(dormant_customers), "Anti-join must match dormant count!"
inactive_customers_anti[["customer_id", "customer_name", "city", "signup_date"]].head(5)
"""))

    # Section 35: Critical Topic - Row Multiplication
    cells.append(('markdown', r"""---
## 💥 35. Critical Topic: Row Multiplication & Cartesian Explosions

Row multiplication is the **#1 silent killer of analytics pipelines**.

### 1. Expected Repetition (One-to-Many)
In a healthy One-to-Many merge (e.g. `customers` [1] merged with `orders` [Many]), customer attributes repeat across each order.
* Customer `CUST_001` placed 3 orders.
* The merged DataFrame contains 3 rows for `CUST_001`.
* **This is normal and expected.**

### 2. Dangerous Cartesian Multiplication (Many-to-Many)
What happens if duplicate keys exist in **BOTH** tables?
* Table A has 3 rows for `id = 101`.
* Table B has 4 rows for `id = 101`.
* When merged on `id`, Pandas matches every row in A with every row in B:
$$\text{Rows Produced} = 3 \times 4 = 12 \text{ rows!}$$

```text
Table A (3 rows)                 Table B (4 rows)
[ 101, Promo_A ]   ──┐     ┌──   [ 101, Order_1 ]
[ 101, Promo_B ]   ──┼─ X ─┼──   [ 101, Order_2 ]   ===>  12 RESULT ROWS!
[ 101, Promo_C ]   ──┘     ├──   [ 101, Order_3 ]
                           └──   [ 101, Order_4 ]
```
"""))

    cells.append(('code', """# 35. Demonstrating Cartesian Row Multiplication
table_a = pd.DataFrame({
    "account_id": [101, 101, 101],
    "tag": ["VIP", "Newsletter", "MobileApp"]
})

table_b = pd.DataFrame({
    "account_id": [101, 101, 101, 101],
    "purchase_id": ["P1", "P2", "P3", "P4"],
    "amount": [50.0, 75.0, 100.0, 120.0]
})

print(f"Table A rows: {len(table_a)}")
print(f"Table B rows: {len(table_b)}")

cartesian_merge = pd.merge(table_a, table_b, on="account_id", how="inner")
print(f"Merged result rows: {len(cartesian_merge)} (Calculated as {len(table_a)} x {len(table_b)} = {len(cartesian_merge)})")
cartesian_merge.head(6)
"""))

    # Section 36: Many-to-Many Merge Warning & Silent Corruption
    cells.append(('markdown', r"""---
## 🚨 36. Many-to-Many Merge Warning: Silent Data Corruption

Consider the devastating business consequence of unintended row multiplication:

In the previous cell, total purchases in `table_b` were:
$$\$50 + \$75 + \$100 + \$120 = \$345.00$$

If an analyst calculates total revenue on the merged DataFrame:
```python
cartesian_merge['amount'].sum()  # Produces $1,035.00! Exactly 3x inflated!
```

```text
========================================================================================
                          FINANCIAL DISTORTION HORROR STORY
========================================================================================
  Actual Company Revenue       : $345.00
  Reported Merged Revenue      : $1,035.00  (300% Over-Reported!)
  Root Cause                   : Merged on non-unique key without validation!
========================================================================================
```

### The Defensive Rule:
Always check row counts immediately before and after every merge:
```python
initial_rows = len(left_df)
merged = pd.merge(left_df, right_df, on="key", how="left")
if len(merged) > initial_rows:
    print(f"WARNING: Rows expanded from {initial_rows} to {len(merged)}!")
```
"""))

    cells.append(('code', """# 36. Silent Corruption Demonstration
actual_rev = table_b["amount"].sum()
corrupted_rev = cartesian_merge["amount"].sum()

print("=== REVENUE CORRUPTION TEST ===")
print(f"Actual Revenue in Transactions : ${actual_rev:.2f}")
print(f"Corrupted Revenue after Merge  : ${corrupted_rev:.2f}")
print(f"Inflation Factor               : {corrupted_rev / actual_rev:.1f}x")
"""))

    # Section 37: validate= Parameter
    cells.append(('markdown', r"""---
## 🛡️ 37. The `validate=` Parameter: Enforcing Relational Constraints

Pandas includes a powerful built-in defense mechanism inside `pd.merge()`: the `validate` argument.

Instead of writing manual checks, tell Pandas what relationship **must** exist. If reality violates your assertion, Pandas immediately halts execution with a `pd.errors.MergeError`!

### Valid Options for `validate`:
* `"one_to_one"` (or `"1:1"`): Verifies merge keys are unique in **both** left and right DataFrames.
* `"one_to_many"` (or `"1:m"`): Verifies merge keys are unique in the **left** DataFrame.
* `"many_to_one"` (or `"m:1"`): Verifies merge keys are unique in the **right** DataFrame.
* `"many_to_many"` (or `"m:m"`): Default; allows non-unique keys on both sides without checking.
"""))

    cells.append(('code', """# 37. Catching Unintended Many-to-Many Merges with validate=
try:
    pd.merge(table_a, table_b, on="account_id", validate="one_to_many")
except pd.errors.MergeError as e:
    print("🛡️ MERGE BLOCKED BY PANDAS VALIDATION:")
    print(f"Error message: {e}")
"""))

    # Section 38: Merge Validation Workflow
    cells.append(('markdown', r"""---
## 📋 38. The 7-Step Professional Merge Validation Workflow

Every production data scientist should execute this systematic 7-step checklist before and after every merge:

```text
========================================================================================
                       THE 7-STEP MERGE VALIDATION WORKFLOW
========================================================================================
  Step 1: Check Key Uniqueness     ──► df[key].is_unique on the parent table
  Step 2: Determine Cardinality    ──► Is it 1:1, 1:M, M:1, or M:M?
  Step 3: Specify validate=        ──► Add validate='1:m' or 'm:1' explicitly
  Step 4: Execute Merge            ──► Choose correct join type (inner, left, outer)
  Step 5: Compare Row Volume       ──► Does len(merged) match theoretical expectation?
  Step 6: Audit Unmatched Records  ──► Inspect indicator=True for dropped data
  Step 7: Verify Result Grain      ──► Confirm what 1 row represents in the output
========================================================================================
```
"""))

    # Section 39: One-to-Many Example
    cells.append(('markdown', r"""---
## 📐 39. One-to-Many Validation: `customers` ──► `orders`

* Left Table: `customers` (Each customer appears once; key is unique).
* Right Table: `orders` (Each customer can have multiple orders).
* Expected Cardinality: `validate="one_to_many"`.
"""))

    cells.append(('code', """# 39. Validating One-to-Many Merge
cust_to_orders = pd.merge(
    customers,
    orders,
    on="customer_id",
    how="inner",
    validate="one_to_many"
)

print("✅ 'one_to_many' Validation Succeeded!")
print(f"Parent Customers Rows : {len(customers):,d}")
print(f"Child Orders Rows     : {len(orders):,d}")
print(f"Merged Output Rows    : {len(cust_to_orders):,d}")
"""))

    # Section 40: Many-to-One Example
    cells.append(('markdown', r"""---
## 📐 40. Many-to-One Validation: `orders` ──► `customers`

When reversing the table order:
* Left Table: `orders` (Many orders share the same customer).
* Right Table: `customers` (Each customer appears once; key is unique).
* Expected Cardinality: `validate="many_to_one"`.
"""))

    cells.append(('code', """# 40. Validating Many-to-One Merge
orders_to_cust = pd.merge(
    orders,
    customers,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

print("✅ 'many_to_one' Validation Succeeded!")
print(f"Left Table (Orders) Rows   : {len(orders):,d}")
print(f"Merged Output Rows         : {len(orders_to_cust):,d}")
assert len(orders) == len(orders_to_cust), "Left join with valid M:1 must preserve exact left row count!"
"""))

    # Section 41: One-to-One Example
    cells.append(('markdown', r"""---
## 📐 41. One-to-One Validation: `customers` ──► `customer_profiles`

In One-to-One merges, keys must be strictly unique in **both** tables.
Let's create a customer loyalty profile table and demonstrate both success and failure:
"""))

    cells.append(('code', """# 41. One-to-One Validation demonstration
loyalty_profiles = pd.DataFrame({
    "customer_id": cust_ids,
    "loyalty_tier": rng.choice(["Bronze", "Silver", "Gold", "Platinum"], size=n_customers, p=[0.5, 0.3, 0.15, 0.05]),
    "loyalty_points": rng.integers(0, 10000, size=n_customers)
})

# 1. Valid One-to-One merge succeeds
cust_with_profile = pd.merge(
    customers,
    loyalty_profiles,
    on="customer_id",
    how="inner",
    validate="one_to_one"
)
print("✅ 'one_to_one' Validation Succeeded on clean datasets!")

# 2. Corrupted profile table with a duplicate customer ID
corrupted_profiles = pd.concat([loyalty_profiles, loyalty_profiles.head(1)], ignore_index=True)
try:
    pd.merge(customers, corrupted_profiles, on="customer_id", validate="one_to_one")
except pd.errors.MergeError as e:
    print(f"❌ CAUGHT DUPLICATE PROFILE KEY: {e}")
"""))

    # Section 42: Many-to-Many
    cells.append(('markdown', r"""---
## 🤔 42. When is `validate="many_to_many"` Legitimate?

Is `many_to_many` always an error? **No.**

### Legitimate Many-to-Many Scenarios:
1. **Tags and Categories**: An article has 5 tags; each tag applies to 1,000 articles. Merging them to expand all tag-article pairs is mathematically intended.
2. **Dimension Cross-Products**: Generating an exhaustive grid of `(store, date)` or `(model, hyperparameter)` combinations.
3. **Bridge Table Expansion**: Joining an entity to a bridge table that itself contains multiple rows per entity.

### Illegitimate (Corrupt) Scenarios:
* Joining two transactional tables directly on a customer ID or date without an intermediate bridge table.
* Joining when you assumed the right table was a unique dimension table, but dirty data contained duplicate IDs.
"""))

    return cells
