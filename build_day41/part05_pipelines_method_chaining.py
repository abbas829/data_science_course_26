"""
part05_pipelines_method_chaining.py - Week 6 Day 41
Sections 33-41: assign(), Method Chaining, 6 Chaining Rules, pipe(),
Reusable Transformation Functions, query() in Pipelines, eval(),
End-to-End Column Pipeline, and Data Grain Integrity During Reshaping.
"""

def get_cells():
    cells = []

    # Section 33: assign()
    cells.append(('markdown', """---

## ⚡ 33. `df.assign()`: The Foundation of Functional Transformation Pipelines

In traditional Pandas code, analysts create new columns using imperative mutations:
```python
# Imperative mutation (breaks method chains, risks SettingWithCopyWarning)
df['revenue'] = df['quantity'] * df['price']
df['margin'] = df['revenue'] - df['cost']
```

> **The `assign()` Philosophy**:
> `df.assign(**kwargs)` creates or modifies columns and **returns a new DataFrame**, leaving the original unmodified. Crucially, it accepts **callables (lambda functions)** that receive the intermediate DataFrame in real time!

```python
df.assign(
    revenue=lambda x: x['quantity'] * x['unit_price'],
    margin_pct=lambda x: (x['revenue'] - x['total_cost']) / x['revenue']
)
```
Notice how `margin_pct` can immediately compute off `x['revenue']` within the exact same `assign()` call!"""))

    cells.append(('code', """# Sample transactional batch
orders_raw = pd.DataFrame({
    'order_id': [101, 102, 103, 104],
    'item': ['Widget_A', 'Gadget_B', 'Widget_A', 'Gadget_C'],
    'qty': [5, 12, 8, 2],
    'price': [20.0, 15.0, 20.0, 110.0],
    'cogs': [12.0, 9.0, 12.0, 75.0]
})

print("--- Raw Orders ---")
display(orders_raw)

# Functional feature engineering with df.assign() and lambdas
orders_enriched = orders_raw.assign(
    gross_revenue=lambda df_: df_['qty'] * df_['price'],
    total_cost=lambda df_: df_['qty'] * df_['cogs'],
    net_profit=lambda df_: df_['gross_revenue'] - df_['total_cost'],
    profit_margin=lambda df_: (df_['net_profit'] / df_['gross_revenue']).round(3)
)

print("--- Enriched Orders via df.assign() ---")
display(orders_enriched)
"""))

    # Section 34: Method Chaining
    cells.append(('markdown', """---

## 🔗 34. Method Chaining: Writing Clean, Expressive, Functional Code

Method chaining wraps an entire analytical sequence inside parentheses `(...)`, allowing operations to cascade seamlessly from one to the next without saving intermediate variables:

```python
clean_summary = (
    raw_df
    .rename(columns=str.lower)
    .query("status == 'ACTIVE'")
    .assign(revenue=lambda x: x['qty'] * x['price'])
    .groupby('region')['revenue']
    .sum()
    .reset_index()
    .sort_values(by='revenue', ascending=False)
)
```

### Strategic Benefits of Method Chaining:
1. **Linear Readability**: Code flows top-to-bottom like an English recipe.
2. **Eliminates Intermediate Clutter**: No more `df1`, `df2`, `temp_df`, `df_final` consuming RAM and causing copy-paste bugs.
3. **Reproducibility**: Entire analytical transformations become self-contained, testable blocks.
4. **Interactive Debugging**: You can comment out a single line (`# .query(...)`) to inspect upstream steps instantly."""))

    cells.append(('code', """# Build an end-to-end chained analytical pipeline
sales_stream = pd.DataFrame({
    'Region': ['East', 'West', 'East', 'North', 'West', 'East'],
    'Category': ['Electronics', 'Furniture', 'Electronics', 'Apparel', 'Furniture', 'Apparel'],
    'Units': [14, 5, 22, 18, 9, 30],
    'Unit_Price': [250.0, 600.0, 240.0, 45.0, 580.0, 40.0],
    'Status': ['Shipped', 'Shipped', 'Cancelled', 'Shipped', 'Shipped', 'Shipped']
})

print("--- Raw Sales Stream ---")
display(sales_stream)

# Method-Chained Analytical Transformation
regional_performance = (
    sales_stream
    .rename(columns=str.lower)
    .query("status == 'Shipped'")
    .assign(
        revenue=lambda df_: df_['units'] * df_['unit_price'],
        high_volume=lambda df_: df_['units'] >= 10
    )
    .groupby(['region', 'category'])
    .agg(
        total_units=('units', 'sum'),
        total_revenue=('revenue', 'sum'),
        avg_price=('unit_price', 'mean')
    )
    .reset_index()
    .sort_values(by='total_revenue', ascending=False)
)

print("--- Regional Performance Result from Chained Pipeline ---")
display(regional_performance)
"""))

    # Section 35: Method Chaining Rules
    cells.append(('markdown', """---

## 📜 35. The 6 Professional Rules of Method Chaining

To write production-grade method chains that enterprise engineering teams will admire rather than reject, follow these 6 industry rules:

```text
========================================================================================
                         6 GOLDEN RULES OF PANDAS METHOD CHAINING
========================================================================================
 1. LOGICAL PROGRESSION  ──► Filter early to drop rows before expensive transformations
 2. FORMATTING DISCIPLINE──► One method call per line, indented 4 spaces inside (...)
 3. CHAIN LENGTH LIMIT   ──► Break chains that exceed 8-10 operations at natural boundaries
 4. MODULAR FUNCTIONS    ──► Extract complex domain logic into standalone functions with .pipe()
 5. INTERMEDIATE ASSERTS ──► Validate schema and row counts at critical stage boundaries
 6. READABILITY OVER EGO ──► Never write obscure one-liners; clarity always trumps brevity
========================================================================================
```"""))

    # Section 36: pipe()
    cells.append(('markdown', """---

## 🚰 36. `df.pipe()`: Embedding Custom Functions into Pipelines

Standard Pandas methods like `.assign()` and `.query()` cannot do everything. When you need custom domain calculations, statistical modeling, or database lookups, `df.pipe()` allows you to insert custom functions directly into the method chain!

```python
df.pipe(func, *args, **kwargs)
```

### The Structure of a Pipeable Function:
A function designed for `.pipe()` must:
1. Accept a DataFrame as its **first argument**.
2. Perform its transformation.
3. Return a **DataFrame** (or modified copy)."""))

    cells.append(('code', """# Define two custom domain transformation functions
def drop_low_revenue_outliers(df: pd.DataFrame, min_revenue: float = 100.0) -> pd.DataFrame:
    \"\"\"Filters out transactions below a specific gross revenue threshold.\"\"\"
    return df[df['revenue'] >= min_revenue].copy()

def compute_tax_and_total(df: pd.DataFrame, tax_rate: float = 0.08) -> pd.DataFrame:
    \"\"\"Calculates sales tax and total customer billing amount.\"\"\"
    return df.assign(
        tax_amount=lambda x: (x['revenue'] * tax_rate).round(2),
        total_billed=lambda x: (x['revenue'] + x['tax_amount']).round(2)
    )

# Integrate custom functions cleanly using .pipe()
invoice_pipeline = (
    regional_performance
    .rename(columns={'total_revenue': 'revenue'})
    .pipe(drop_low_revenue_outliers, min_revenue=1000.0)
    .pipe(compute_tax_and_total, tax_rate=0.0825)
    .reset_index(drop=True)
)

print("--- Piped Invoice Pipeline Output ---")
display(invoice_pipeline)
"""))

    # Section 37: Reusable Transformation Functions
    cells.append(('markdown', """---

## 🧱 37. Building an Enterprise Reusable Transformation Suite

In enterprise data science, your code must be modular, unit-testable, and reusable across multiple notebooks and production training scripts.

Let's build a standardized suite of 5 reusable transformation functions:
1. `validate_required_columns(df, required_cols)`
2. `standardize_column_names(df)`
3. `clean_categorical_strings(df, cols)`
4. `add_financial_metrics(df)`
5. `remove_invalid_financials(df)`"""))

    cells.append(('code', """# 1. Schema Validation
def validate_required_columns(df: pd.DataFrame, required_cols: list) -> pd.DataFrame:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Dataframe missing required columns: {missing}")
    return df

# 2. Standardize Column Headers
def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda c: c.strip().lower().replace(' ', '_'))

# 3. Clean Categorical Whitespace
def clean_categorical_strings(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    df_clean = df.copy()
    for c in cols:
        if c in df_clean.columns and df_clean[c].dtype == 'object':
            df_clean[c] = df_clean[c].astype(str).str.strip().str.title()
    return df_clean

# 4. Financial Metric Calculation
def add_financial_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        revenue=lambda x: x['units'] * x['unit_price'],
        profit=lambda x: x['revenue'] - (x['units'] * x['unit_cost']),
        margin_pct=lambda x: ((x['profit'] / x['revenue']) * 100).round(1)
    )

# 5. Business Boundary Cleaning
def remove_invalid_financials(df: pd.DataFrame) -> pd.DataFrame:
    return df.query("units > 0 and unit_price > 0 and revenue >= 0").copy()

# Test the Modular Suite on Raw Messy Data
raw_messy = pd.DataFrame({
    ' Units ': [10, -5, 25, 14],
    'Unit Price': [50.0, 40.0, 120.0, 85.0],
    'Unit Cost': [30.0, 25.0, 70.0, 50.0],
    ' Category ': [' electronics ', 'furniture', ' ELECTRONICS', 'apparel ']
})

clean_processed = (
    raw_messy
    .pipe(standardize_column_names)
    .pipe(validate_required_columns, required_cols=['units', 'unit_price', 'unit_cost', 'category'])
    .pipe(clean_categorical_strings, cols=['category'])
    .pipe(add_financial_metrics)
    .pipe(remove_invalid_financials)
    .reset_index(drop=True)
)

print("--- Processed Output from Enterprise Function Suite ---")
display(clean_processed)
"""))

    # Section 38: query() in Pipelines
    cells.append(('markdown', """---

## 🔎 38. `df.query()` in Advanced Pipelines: Clean Expressions and Variables

`df.query()` filters DataFrames using concise boolean expressions evaluated as strings:

```python
df.query("revenue > 5000 and region in ['North', 'East']")
```

### Variable Referencing with `@`:
To reference an external Python variable inside a `query()` string, prefix it with the `@` symbol:

```python
target_threshold = 2500.0
target_regions = ['North', 'West']
df.query("revenue >= @target_threshold and region in @target_regions")
```

### When to Prefer `query()` vs Boolean Masking:
* **Prefer `query()`**: Inside long method chains, when combining multiple boolean filters, and when dynamic threshold variables are passed into functions.
* **Prefer Boolean Indexing (`df[...]`)**: When column names contain spaces or special symbols, when working with complex regex, or when selecting by dtype."""))

    cells.append(('code', """# Dynamic filtering with external parameters in method chains
min_margin = 35.0
allowed_cats = ['Electronics', 'Furniture']

filtered_pipeline = (
    clean_processed
    .query("margin_pct >= @min_margin and category in @allowed_cats")
    .sort_values(by='profit', ascending=False)
)

print("--- Query with External Variables (@min_margin, @allowed_cats) ---")
display(filtered_pipeline)
"""))

    # Section 39: eval()
    cells.append(('markdown', """---

## ⚡ 39. `df.eval()`: High-Performance Expression Evaluation

`df.eval()` parses and evaluates string expressions across DataFrame columns:

```python
df.eval("operating_profit = revenue - cogs - opex", inplace=False)
```

### Why `eval()` Matters:
1. **Memory Efficiency**: For large DataFrames ($1M+$ rows), standard Pandas operations create intermediate memory allocations for each operation (`(a + b) * c` creates a temporary array for `a + b`). `eval()` uses **NumExpr** under the hood, computing element-wise operations in CPU cache without intermediate array allocations!
2. **Readability**: Enables compact, spreadsheet-like multi-line column definitions.
3. **Caveat**: It is not faster for small DataFrames ($< 10,000$ rows) due to string parsing overhead, and it does not support arbitrary custom Python objects."""))

    cells.append(('code', """# Evaluating compound arithmetic expressions with df.eval()
finance_sample = pd.DataFrame({
    'revenue': [150000, 220000, 85000],
    'cogs': [90000, 130000, 48000],
    'opex': [25000, 35000, 18000],
    'tax_rate': [0.21, 0.21, 0.21]
})

# Single and multi-column evaluation
finance_evaluated = (
    finance_sample
    .eval("gross_profit = revenue - cogs")
    .eval("ebit = gross_profit - opex")
    .eval("net_income = ebit * (1 - tax_rate)")
)

print("--- Financial Statements Computed via df.eval() ---")
display(finance_evaluated)
"""))

    # Section 40: End-to-End Column Pipeline
    cells.append(('markdown', """---

## 🏭 40. The End-to-End Column Transformation Pipeline

Let's synthesize all concepts into a unified, reusable enterprise pipeline architecture:

```text
Raw Ingestion
     ↓
Rename Columns (Standardize snake_case)
     ↓
Convert Types (Categorical, Numeric, Datetime)
     ↓
Clean Categories (Strip strings, title case)
     ↓
Create Features (assign / eval)
     ↓
Filter Boundaries (query / valid grains)
     ↓
Reshape (melt / pivot)
     ↓
Aggregate (groupby / pivot_table)
     ↓
Validate (assert schema & non-null keys)
     ↓
Export / Modeling
```"""))

    cells.append(('code', """# Define the Master Analysis Pipeline Function
def build_analysis_pipeline(df_raw: pd.DataFrame) -> pd.DataFrame:
    \"\"\"End-to-End Reusable Transformation Pipeline.\"\"\"
    return (
        df_raw
        .rename(columns=lambda c: c.strip().lower().replace(' ', '_'))
        .astype({
            'store_id': 'category',
            'units': 'int32',
            'unit_price': 'float32',
            'unit_cost': 'float32'
        })
        .assign(
            revenue=lambda x: (x['units'] * x['unit_price']).round(2),
            cost=lambda x: (x['units'] * x['unit_cost']).round(2),
            profit=lambda x: (x['revenue'] - x['cost']).round(2)
        )
        .query("units > 0 and revenue > 0")
        .reset_index(drop=True)
    )

# Execute Master Pipeline on raw data
batch_input = pd.DataFrame({
    'Store ID ': ['S01', 'S02', 'S01', 'S03'],
    ' Units ': [15, 20, -2, 8],
    'Unit Price': [45.0, 60.0, 30.0, 110.0],
    'Unit Cost': [25.0, 35.0, 18.0, 65.0]
})

clean_batch = batch_input.pipe(build_analysis_pipeline)
print("--- Master Analysis Pipeline Output ---")
display(clean_batch)
"""))

    # Section 41: Data Grain During Reshaping
    cells.append(('markdown', """---

## 🧭 41. Preserving Data Grain During Reshaping

> **Data Grain Definition**: The level of real-world detail represented by **one individual row** in a table.

```text
========================================================================================
                          THE DANGER OF GRAIN SHIFTING
========================================================================================
  LEVEL 1: Customer-Level Grain        (1 row = 1 Customer)
           Customer: Alice | Lifetime Spend: $5,000

  LEVEL 2: Customer-Month Grain        (1 row = 1 Customer in 1 Month)
           Alice | Jan | $2,000
           Alice | Feb | $3,000

  LEVEL 3: Customer-Product Grain      (1 row = 1 Product bought by 1 Customer)
           Alice | Laptop | $4,500
           Alice | Mouse  | $500
========================================================================================
```

### The Double-Counting Trap:
If you merge a Customer-Level table with a Customer-Product table and then compute `df['lifetime_spend'].sum()`, **Alice's $5,000 lifetime spend will be summed twice**!

Always define and document the exact grain before and after every `melt`, `pivot`, and `explode` operation."""))

    return cells
