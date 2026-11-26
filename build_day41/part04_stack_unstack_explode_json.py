"""
part04_stack_unstack_explode_json.py - Week 6 Day 41
Sections 23-32: stack(), unstack(), Stack vs Unstack Mental Model,
Stack/Unstack Practice, Missing Combinations, explode(), Multi-Column Explode,
Explode Real-World Domains, String Split + Explode, and Nested JSON / json_normalize().
"""

def get_cells():
    cells = []

    # Section 23: stack()
    cells.append(('markdown', """---

## 🥞 23. `df.stack()`: Migrating Column Headers into the Index

`df.stack()` "rotates" the innermost (or specified) column level down into the innermost row index level, making the DataFrame taller and narrower:

```python
df.stack(level=-1, dropna=True)
```

```text
========================================================================================
                                 THE STACK OPERATION
========================================================================================
       Wide Columns (axis=1)                      Taller MultiIndex (axis=0)
  Store    Q1     Q2                           Store    Quarter   Revenue
  S1      100    150           df.stack()      S1       Q1        100
  S2      200    250        ───────────────►            Q2        150
                                               S2       Q1        200
                                                        Q2        250
========================================================================================
```

Let's see this in action with both simple and MultiIndex columns."""))

    cells.append(('code', """# Build a wide quarterly financial table
finances_wide = pd.DataFrame(
    [[120, 140], [210, 260]],
    index=pd.Index(['Store_East', 'Store_West'], name='store'),
    columns=pd.Index(['Q1_Sales', 'Q2_Sales'], name='quarter')
)

print("--- Original DataFrame Before stack() ---")
display(finances_wide)

# Apply stack()
stacked_finances = finances_wide.stack()
print("--- Stacked Result (Series with MultiIndex) ---")
display(stacked_finances)
print("Index Type :", type(stacked_finances.index))
print("Index Names:", stacked_finances.index.names)
"""))

    # Section 24: unstack()
    cells.append(('markdown', """---

## 📦 24. `df.unstack()`: Migrating Index Levels into Columns

`df.unstack()` is the exact inverse of `stack()`. It "rotates" a row index level up into the column headers, making the DataFrame wider and shorter:

```python
df.unstack(level=-1, fill_value=None)
```

```text
========================================================================================
                                THE UNSTACK OPERATION
========================================================================================
   Hierarchical Rows (axis=0)                   Wide Column Matrix (axis=1)
  Region   Tier       Revenue                   Tier      Basic   Premium
  East     Basic      5000       df.unstack()   Region
           Premium    8500     ───────────────► East      5000    8500
  West     Basic      4200                      West      4200    9100
           Premium    9100
========================================================================================
```

Let's test `unstack()` on the stacked DataFrame from Section 23."""))

    cells.append(('code', """# Unstack the stacked finances DataFrame back to wide format
unstacked_finances = stacked_finances.unstack(level='quarter')

print("--- Unstacked Result (Wide Matrix) ---")
display(unstacked_finances)

# Unstacking the outer level ('store') instead of 'quarter'
unstacked_store = stacked_finances.unstack(level='store')
print("\\n--- Unstacked Outer Level ('store') into Columns ---")
display(unstacked_store)
"""))

    # Section 25: Stack vs Unstack Mental Model
    cells.append(('markdown', """---

## 🔄 25. Stack vs Unstack: Dual Transformation Mental Model

Mastering `stack()` and `unstack()` is simply understanding which axis labels are moving:

```text
                  ┌───────────────────────────────┐
                  │          COLUMNS              │
                  └──────────────┬────────────────┘
                                 │
                     df.stack()  │   ▲  df.unstack()
                     (Columns    │   │  (Index levels
                      move down) │   │   move up)
                                 ▼   │
                  ┌───────────────────────────────┐
                  │           INDEX               │
                  └───────────────────────────────┘
```

* **Use `stack()` when**: You have wide tables with metric/time headers that you need to collapse into a standardized hierarchical key for GroupBy or ML.
* **Use `unstack()` when**: You have aggregated multi-level summaries and want to pivot one dimension across columns to produce an executive comparison grid."""))

    # Section 26: Stack / Unstack Practice
    cells.append(('markdown', """---

## 🎯 26. Stack / Unstack Prediction Practice

Predict the resulting shape, index names, and column headers before running the code below!"""))

    cells.append(('code', """# Multi-Level Grid
idx_multi = pd.MultiIndex.from_product(
    [['2025', '2026'], ['North', 'South']],
    names=['year', 'region']
)
cols_multi = pd.MultiIndex.from_product(
    [['Revenue', 'Profit'], ['Actual', 'Budget']],
    names=['metric', 'type']
)

grid_complex = pd.DataFrame(
    np.arange(100, 116).reshape(4, 4),
    index=idx_multi,
    columns=cols_multi
)

print("--- Initial 2-Level Row & 2-Level Column Grid ---")
display(grid_complex)
print(f"Initial Shape: {grid_complex.shape}")

# Prediction 1: Unstack 'region' (Level 1 of index)
pred1 = grid_complex.unstack(level='region')
print("\\n--- 1. unstack(level='region') ---")
display(pred1)
print(f"Shape after unstack('region'): {pred1.shape} (Rows halved, Columns doubled!)")

# Prediction 2: Stack 'type' (Level 1 of columns)
pred2 = grid_complex.stack(level='type')
print("\\n--- 2. stack(level='type') ---")
display(pred2)
print(f"Shape after stack('type'): {pred2.shape} (Rows doubled, Columns halved!)")
"""))

    # Section 27: Missing Combinations
    cells.append(('markdown', """---

## ❓ 27. Missing Combinations: Truly Missing vs Structurally Absent vs Zero

When unstacking or pivoting, dimensions that lacked observations in the original dataset materialize as `NaN`:

> **Critical Data Science Distinction**:
> * **Truly Missing Data (`NaN`)**: A value existed in the real world, but our sensor failed or user skipped the question.
> * **Structurally Absent Combination**: A valid state that simply never occurred (e.g., Store A does not carry Winter Coats).
> * **Zero (`0`)**: A transaction occurred or was possible, and the measured quantity was zero.

Filling all `NaN` values with `0` blindly during reshaping can distort machine learning models (e.g., confusing "product was not available" with "product had zero sales")."""))

    cells.append(('code', """# Sparse sales occurrences
sparse_records = pd.DataFrame({
    'city': ['Austin', 'Austin', 'Seattle'],
    'product': ['BBQ Sauce', 'Coffee', 'Coffee'],
    'units': [500, 120, 950]
}).set_index(['city', 'product'])

print("--- Sparse Input ---")
display(sparse_records)

# Unstack without fill_value produces NaN for (Seattle, BBQ Sauce)
unstacked_raw = sparse_records.unstack()
print("--- Unstacked with Structural NaN ---")
display(unstacked_raw)

# Unstack with fill_value=0
unstacked_imputed = sparse_records.unstack(fill_value=0)
print("--- Unstacked with fill_value=0 ---")
display(unstacked_imputed)
"""))

    # Section 28: explode()
    cells.append(('markdown', """---

## 💥 28. `df.explode()`: Unpacking List-Like Columns into Multiple Rows

In real-world data pipelines, columns frequently contain embedded list-like data:
* User interest tags: `['Python', 'SQL', 'GCP']`
* Transaction item baskets: `['SKU_A', 'SKU_B', 'SKU_C']`

> **`df.explode()` transforms each element of a list-like cell into an individual row, replicating all other column values.**

```text
========================================================================================
                                 THE EXPLODE OPERATION
========================================================================================
  User       Interests                                User       Interests
  Ali        [Python, SQL, ML]       df.explode()     Ali        Python
  Fatima     [Docker, K8s]        ─────────────────►  Ali        SQL
                                                      Ali        ML
                                                      Fatima     Docker
                                                      Fatima     K8s
========================================================================================
```"""))

    cells.append(('code', """# Sample user profile data with list-like interests
user_profiles = pd.DataFrame({
    'user_id': ['USR_01', 'USR_02', 'USR_03'],
    'name': ['Ali', 'Fatima', 'Chen'],
    'interests': [['Python', 'SQL', 'Machine Learning'], ['Cloud', 'DevOps'], ['Data Viz']]
})

print("--- Nested List-Like User Profiles ---")
display(user_profiles)

# Explode the 'interests' column
exploded_profiles = user_profiles.explode('interests').reset_index(drop=True)

print("--- Exploded User Profiles (1 Row Per Interest) ---")
display(exploded_profiles)
"""))

    # Section 29: explode Multiple Columns
    cells.append(('markdown', """---

## 🔗 29. Exploding Multiple Columns Simultaneously

In Pandas 1.3+, `df.explode()` accepts a list of multiple column names to explode in parallel:
```python
df.explode(['items', 'quantities'])
```

### The Cardinal Constraint:
**All exploded columns in any given row must contain list-likes of equal length!**
If column $A$ has 3 items and column $B$ has 2 items in row $i$, Pandas will raise a `ValueError: columns must have matching element counts`."""))

    cells.append(('code', """# Balanced order line items
order_baskets = pd.DataFrame({
    'order_id': ['ORD_901', 'ORD_902'],
    'customer': ['Zack', 'Elena'],
    'items': [['Keyboard', 'Monitor'], ['Mouse', 'Cable', 'Adapter']],
    'quantities': [[1, 2], [2, 1, 3]],
    'unit_prices': [[80.0, 300.0], [25.0, 15.0, 20.0]]
})

print("--- Order Baskets with Parallel List Columns ---")
display(order_baskets)

# Explode multiple columns simultaneously
exploded_baskets = order_baskets.explode(['items', 'quantities', 'unit_prices']).reset_index(drop=True)

print("--- Simultaneously Exploded Line Items ---")
display(exploded_baskets)

# Demonstrate incompatible length failure safely
mismatched_basket = pd.DataFrame({
    'order_id': ['ORD_BAD'],
    'items': [['Item1', 'Item2']],
    'quantities': [[1]]  # Length 1 vs Length 2!
})

try:
    mismatched_basket.explode(['items', 'quantities'])
except ValueError as e:
    print(f"\\n❌ Caught Expected Mismatched Length Error: {e}")
"""))

    # Section 30: explode Real-World Use Cases
    cells.append(('markdown', """---

## 🌐 30. Real-World Explode Use Cases: NLP, Recommenders & Survey Data

Where does `explode()` feature prominently in data science careers?
1. **Recommendation Systems**: Unnesting past transaction histories to calculate item co-occurrence matrices.
2. **Natural Language Processing (NLP)**: Tokenized sentence lists exploded into word-level records for frequency distributions.
3. **Survey Analytics**: Multiple-choice checkbox answers unnested for categorical cross-tabs.
4. **Social Media Analytics**: Hashtag extraction from raw tweet payloads."""))

    cells.append(('code', """# NLP / Marketing: Hashtag Engagement Analysis
tweet_campaign = pd.DataFrame({
    'tweet_id': [1001, 1002, 1003],
    'brand': ['TechCorp', 'TechCorp', 'InnoSoft'],
    'hashtags': [['#AI', '#Python', '#Cloud'], ['#Tech', '#AI'], ['#Python', '#Coding']],
    'likes': [450, 280, 520]
})

# Explode and aggregate performance by hashtag
hashtag_stats = (
    tweet_campaign
    .explode('hashtags')
    .groupby('hashtags')
    .agg(
        frequency=('tweet_id', 'count'),
        total_likes=('likes', 'sum'),
        avg_likes=('likes', 'mean')
    )
    .sort_values(by='total_likes', ascending=False)
)

print("--- Exploded Hashtag Analytics Summary ---")
display(hashtag_stats)
"""))

    # Section 31: String Split + Explode
    cells.append(('markdown', """---

## 🪓 31. String Split + Explode: The Delimited-Text Pattern

Real-world CSV exports rarely contain clean Python lists. Instead, they contain delimited text strings like `"Python, SQL, Machine Learning"` or `"Tag1;Tag2;Tag3"`.

### The Two-Step Recipe:
1. Split the string into a Python list using `.str.split(', ')`
2. Unnest the list using `.explode()`"""))

    cells.append(('code', """# Raw candidate resume skills exported from an HR portal
resume_data = pd.DataFrame({
    'candidate_id': ['CAND_01', 'CAND_02', 'CAND_03'],
    'name': ['Marcus', 'Amina', 'Jin'],
    'raw_skills': ['Python, SQL, AWS, Docker', 'R, Statistics, Tableau', 'Python, PyTorch, C++, Linux']
})

print("--- Raw Delimited Candidate Data ---")
display(resume_data)

# Pipeline: Split string -> Explode rows -> Clean whitespace
cleaned_skills = (
    resume_data
    .assign(skill=resume_data['raw_skills'].str.split(','))
    .explode('skill')
    .assign(skill=lambda x: x['skill'].str.strip())
    .drop(columns=['raw_skills'])
    .reset_index(drop=True)
)

print("--- Cleaned and Exploded Individual Skills ---")
display(cleaned_skills)
"""))

    # Section 32: JSON-like / Nested Data
    cells.append(('markdown', """---

## 🗄️ 32. Handling Semi-Structured JSON: `pd.json_normalize()` + `explode()`

APIs and document stores (MongoDB, Firestore, DynamoDB) return semi-structured JSON objects containing nested dictionaries and arrays.

`pd.json_normalize()` flattens nested dictionaries into dotted column names (e.g. `geo.lat`, `geo.lng`), which can then be coupled with `explode()` to unnest child entity lists."""))

    cells.append(('code', """# Simulated REST API response payload from an e-commerce platform
api_payload = [
    {
        'customer_id': 'CUST_A',
        'location': {'city': 'Austin', 'state': 'TX'},
        'orders': [
            {'order_id': 'O10', 'total': 120.5},
            {'order_id': 'O11', 'total': 85.0}
        ]
    },
    {
        'customer_id': 'CUST_B',
        'location': {'city': 'Seattle', 'state': 'WA'},
        'orders': [
            {'order_id': 'O20', 'total': 310.25}
        ]
    }
]

# Step 1: Flatten top-level and nested dictionaries
df_normalized = pd.json_normalize(api_payload)
print("--- 1. json_normalize() Output ---")
display(df_normalized)

# Step 2: Explode the nested orders list
df_exploded_orders = df_normalized.explode('orders').reset_index(drop=True)
print("\\n--- 2. Exploded Orders Array ---")
display(df_exploded_orders)

# Step 3: Extract nested order dictionary keys into individual columns
df_final_orders = pd.concat([
    df_exploded_orders.drop(columns=['orders']),
    pd.json_normalize(df_exploded_orders['orders'])
], axis=1)

print("\\n--- 3. Fully Flattened Relational Analytical DataFrame ---")
display(df_final_orders)
"""))

    return cells
