"""
part03_indexing_selection_filtering.py - Sections 15 to 26 for Week 6 Day 37
Column Selection, Row Indexing (.loc vs .iloc), Boolean Masking, Compound Filters, isin, between & query
"""

def get_cells():
    cells = []

    # Section 15: Column Selection
    cells.append(('markdown', """## 15. Column Selection: Single Brackets vs. Double Brackets

One of the most frequent sources of confusion for newcomers to Pandas is the critical distinction between single brackets `[]` and double brackets `[[]]`:

* **Single Brackets `df["col_name"]`:** Returns a **1D Pandas Series**.
  * Use when you need a single vector to perform math, compute statistics, or create a boolean mask.
* **Double Brackets `df[["col_name"]]` or `df[["col1", "col2"]]`:** Returns a **2D Pandas DataFrame**.
  * Use when you want a subset table, when feeding features to Scikit-Learn (which expects a 2D matrix), or when selecting multiple columns.

```text
  Single Bracket: df["income"]               Double Bracket: df[["income"]]
  ┌─────────────────────────┐                ┌─────────────────────────┐
  │ 0    48200.0            │                │       income            │
  │ 1    62100.0            │                │ 0    48200.0            │
  │ 2    51800.0            │                │ 1    62100.0            │
  │ Name: income, dtype:... │                │ 2    51800.0            │
  └─────────────────────────┘                └─────────────────────────┘
        Type: pd.Series                            Type: pd.DataFrame
        Shape: (5500,)                             Shape: (5500, 1)
```
"""))

    cells.append(('code', """# Single Bracket -> Returns Series
s_income = raw_df["income"]
print(f"df['income'] Type : {type(s_income)} | Shape: {s_income.shape}")

# Double Bracket -> Returns DataFrame (even with one column!)
df_income = raw_df[["income"]]
print(f"df[['income']] Type: {type(df_income)} | Shape: {df_income.shape}")

# Selecting multiple columns (requires double brackets or a list of column names)
selected_cols = ["name", "city", "income", "credit_score"]
subset_df = raw_df[selected_cols]
print(f"\\nMultiple Column Selection Shape: {subset_df.shape}")
display(subset_df.head(3))
"""))

    # Section 16: Row Selection & Indexers Introduction
    cells.append(('markdown', """## 16. Row Selection: The Dual Indexing Architecture (`.loc[]` vs. `.iloc[]`)

In standard Python, lists and dictionaries are accessed differently:
* Lists use integer positions: `my_list[0]`.
* Dictionaries use keys/labels: `my_dict["key"]`.

A Pandas DataFrame has **both** an explicit label-based axis and an underlying positional sequence. To avoid ambiguity, Pandas provides two primary accessors:

1. **`.loc[]` — Label-Based Indexer:**
   * Looks up rows and columns by their **explicit index labels** and **column names**.
2. **`.iloc[]` — Integer Position-Based Indexer:**
   * Looks up rows and columns strictly by their **0-based integer offset** ($0, 1, 2, \\dots, N-1$), identical to NumPy indexing.

> [!IMPORTANT]
> The syntax for both accessors follows the standard 2D matrix convention:
> `df.loc[row_indexer, column_indexer]`
> `df.iloc[row_indexer, column_indexer]`
"""))

    # Section 17: .loc Deeply
    cells.append(('markdown', """## 17. Deep Dive: `.loc[]` (Label-Based Selection)

Let us thoroughly explore `.loc[]` across both dimensions (rows and columns):

1. `df.loc[label]`: Selects a single row by its index label (returns a Series).
2. `df.loc[[label1, label2]]`: Selects specific rows by label list (returns a DataFrame).
3. `df.loc[start_label : end_label]`: **Label slicing.**
   * **CRITICAL RULE:** Unlike Python list slices, **both start and end labels are INCLUDED** in `.loc[]` slices!
4. `df.loc[:, "col_name"]`: All rows, single column label (returns Series).
5. `df.loc[:, ["col1", "col2"]]`: All rows, specific column labels (returns DataFrame).
6. `df.loc[row_slice, col_list]`: Sub-matrix selection combining row and column specifications.
"""))

    cells.append(('code', """# Demonstration of .loc with default integer index
print("--- 1. Single Row by Label (df.loc[0]) ---")
row_0 = raw_df.loc[0]
print(f"Type: {type(row_0)}")
print(f"Name: {row_0['name']}, City: {row_0['city']}, Income: {row_0['income']}")

print("\\n--- 2. Row Slice (df.loc[0:3]) ---")
# Notice: Rows 0, 1, 2, AND 3 are returned! (4 rows total because endpoint is INCLUSIVE!)
display(raw_df.loc[0:3, ["customer_id", "name", "city", "income"]])

# Demonstrate .loc with a non-integer custom index
sample_small = raw_df.head(4).copy()
sample_small.index = ["cust_A", "cust_B", "cust_C", "cust_D"]
print("\\n--- 3. Custom String Index with .loc ---")
print("Selecting 'cust_B' to 'cust_D' (Inclusive!) for columns 'name' and 'city':")
display(sample_small.loc["cust_B":"cust_D", ["name", "city"]])
"""))

    # Section 18: .iloc Deeply
    cells.append(('markdown', """## 18. Deep Dive: `.iloc[]` (Positional Selection)

`.iloc[]` ignores row labels and column names completely. It communicates directly with the underlying 2D array coordinates using 0-based integer indices:

1. `df.iloc[0]`: First physical row (returns Series).
2. `df.iloc[0:5]`: First 5 rows ($0, 1, 2, 3, 4$).
   * **CRITICAL RULE:** Like standard Python slices, **the stop index is EXCLUDED** in `.iloc[]`!
3. `df.iloc[:, 0]`: First physical column (returns Series).
4. `df.iloc[:, [0, 2, 5]]`: Specific columns by column indices ($0, 2, 5$).
5. `df.iloc[0:5, 1:4]`: Rows 0 through 4, columns 1 through 3.
"""))

    cells.append(('code', """print("--- 1. First Physical Row (df.iloc[0]) ---")
print(raw_df.iloc[0][["name", "city", "income"]])

print("\\n--- 2. Positional Slice (df.iloc[0:3]) ---")
# Rows 0, 1, 2 (Endpoint 3 is EXCLUDED! Exactly 3 rows returned)
display(raw_df.iloc[0:3, 0:4])

print("\\n--- 3. Negative Positional Indexing (Last 2 rows, Last 3 columns) ---")
display(raw_df.iloc[-2:, -3:])

print("\\n--- 4. Arbitrary Grid Selection by Integer Indices ---")
# Rows at index [10, 25, 50], Columns at index [1 (name), 4 (city), 5 (income)]
display(raw_df.iloc[[10, 25, 50], [1, 4, 5]])
"""))

    # Section 19: .loc vs .iloc Comparison Table
    cells.append(('markdown', """## 19. Comprehensive Comparison: `.loc[]` vs. `.iloc[]`

To permanently cement this distinction, consult this master reference table:

| Dimension | `.loc[]` (Label-Based) | `.iloc[]` (Integer Positional) |
| :--- | :--- | :--- |
| **Philosophy** | "Retrieve by the data's semantic labels" | "Retrieve by physical memory array coordinates" |
| **Row Indexer** | Index label (`"cust_123"`, `45`, `Timestamp`) | 0-based integer offset ($0, 1, \\dots, N-1$, $-1, -2$) |
| **Column Indexer** | Column label string (`"income"`, `["age", "city"]`) | Column position integer ($0, 1, 2, \\dots$, slices `1:4`) |
| **Slicing Endpoint** | **INCLUSIVE** (`"A":"C"` includes `"C"`) | **EXCLUSIVE** (`0:3` includes $0, 1, 2$; excludes $3$) |
| **Boolean Mask Support** | Yes (`df.loc[df["age"] > 30, ["name"]]`) | Yes, but only with raw boolean arrays matching length |
| **Common Mistake** | Passing an integer offset when index has string labels | Passing a column name string like `df.iloc[:, "age"]` (raises `TypeError`) |
"""))

    # Section 20: Boolean Masking
    cells.append(('markdown', """## 20. Boolean Masking: Vectorized Row Filtering

Filtering in Pandas operates via **Boolean Masking**:
1. You write a vectorized comparison condition against a column: `raw_df["age"] > 60`.
2. Pandas executes the comparison in C/vectorized code and produces a **Boolean Series** of identical length containing `True` and `False` values.
3. Passing this mask to `df[mask]` or `df.loc[mask]` returns a new DataFrame containing **only the rows where the mask is `True`**.

Let us observe this step-by-step:
"""))

    cells.append(('code', """# Step 1: Evaluate Condition -> Generates a Boolean Series
mask_senior = raw_df["age"] >= 65
print(f"Condition: raw_df['age'] >= 65")
print(f"Mask Type: {type(mask_senior)} | Total Trues: {mask_senior.sum():,}")
print("Mask Sample (First 5 booleans):")
print(mask_senior.head(5))

# Step 2: Apply the mask to filter rows
seniors_df = raw_df[mask_senior]
print(f"\\nFiltered DataFrame Shape: {seniors_df.shape}")
print(f"Min Age in Filtered Set : {seniors_df['age'].min()}")
display(seniors_df[["name", "age", "city", "income"]].head(3))
"""))

    # Section 21: Multiple Conditions
    cells.append(('markdown', """## 21. Multiple Conditions: Why Bitwise Operators (`&`, `|`, `~`) Are Mandatory

In standard Python, compound logic uses `and`, `or`, and `not`:
```python
if x > 10 and y < 20: ...
```

In Pandas and NumPy, **`and`, `or`, and `not` CANNOT be used on Series!**
* `and` evaluates the *truthiness of the entire container* as a single boolean, raising:
  `ValueError: The truth value of a Series is ambiguous. Use a.empty, a.bool(), a.item(), a.any() or a.all().`
* Instead, we use **element-wise bitwise operators**:
  * `&` for element-wise **AND**
  * `|` for element-wise **OR**
  * `~` for element-wise **NOT (Negation)**

> [!CAUTION]
> **Parentheses are mandatory!**
> In Python's operator precedence, `&` and `|` have higher precedence than comparison operators like `>`, `<`, `==`.
> Writing `df["age"] > 30 & df["income"] > 50000` evaluates as `df["age"] > (30 & df["income"]) > 50000`, which raises a `TypeError`!
> **Always wrap every individual condition in parentheses:**
> `(df["age"] > 30) & (df["income"] > 50000)`
"""))

    cells.append(('code', """# Compound Filter: Lahore residents with High Income (> 80,000)
lahore_high_income_mask = (raw_df["city"] == "Lahore") & (raw_df["income"] > 80000)
lahore_affluent = raw_df[lahore_high_income_mask]
print(f"Affluent Lahore Customers: {lahore_affluent.shape[0]:,} matches")
display(lahore_affluent[["name", "city", "income", "customer_segment"]].head(3))

# Compound OR Filter: Customers in Islamabad OR Peshawar
capital_or_north_mask = (raw_df["city"] == "Islamabad") | (raw_df["city"] == "Peshawar")
capital_north_df = raw_df[capital_or_north_mask]
print(f"\\nIslamabad or Peshawar Customers: {capital_north_df.shape[0]:,} matches")
print("City distribution in filtered set:")
print(capital_north_df["city"].value_counts())
"""))

    # Section 22: Negation
    cells.append(('markdown', """## 22. Logical Negation (`~`): Excluding Subsets

The tilde operator `~` flips all boolean values in a mask (`True` $\\rightarrow$ `False`, `False` $\\rightarrow$ `True`).

Use `~` to exclude specific categories, filter out outliers, or invert complex conditions without rewriting the logic.
"""))

    cells.append(('code', """# Exclude customers from Lahore and Karachi
not_major_hubs_mask = ~raw_df["city"].isin(["Lahore", "Karachi"])
regional_df = raw_df[not_major_hubs_mask]

print(f"Non-Major Hub Customers: {regional_df.shape[0]:,} rows")
print("Cities represented:")
print(regional_df["city"].value_counts())
"""))

    # Section 23: Filtering with isin()
    cells.append(('markdown', """## 23. Set Membership Filtering with `.isin()`

When checking whether a column's value matches any item in a list of categories, chaining multiple OR conditions `(df["city"] == "A") | (df["city"] == "B") | (df["city"] == "C")` is verbose, error-prone, and slow.

The `.isin()` method provides a clean, vectorized, set-membership filter:
```python
df[df["city"].isin(["Lahore", "Islamabad", "Karachi"])]
```
"""))

    cells.append(('code', """target_cities = ["Lahore", "Islamabad", "Karachi"]
hub_customers = raw_df[raw_df["city"].isin(target_cities)]

print(f"Total customers in target hubs: {hub_customers.shape[0]:,} / {raw_df.shape[0]:,}")
print(hub_customers["city"].value_counts())
"""))

    # Section 24: Range Filtering with between()
    cells.append(('markdown', """## 24. Range Filtering with `.between()`

Instead of writing `(df["income"] >= 50000) & (df["income"] <= 100000)`, Pandas provides the expressive `.between()` method:
```python
df[df["income"].between(50000, 100000, inclusive="both")]
```

* `inclusive="both"` (default): $50000 \\le x \\le 100000$.
* `inclusive="neither"`: $50000 < x < 100000$.
* `inclusive="left"`: $50000 \\le x < 100000$.
* `inclusive="right"`: $50000 < x \\le 100000$.
"""))

    cells.append(('code', """# Find middle-class income range: $40,000 to $75,000
mid_income_mask = raw_df["income"].between(40000, 75000, inclusive="both")
mid_income_df = raw_df[mid_income_mask]

print(f"Customers in [$40k, $75k] Income Bracket: {mid_income_df.shape[0]:,}")
print(f"Actual Min Income: ${mid_income_df['income'].min():,.2f}")
print(f"Actual Max Income: ${mid_income_df['income'].max():,.2f}")
"""))

    # Section 25: String Filtering
    cells.append(('markdown', """## 25. String Filtering: `.str.contains()`, `.str.startswith()`, `.str.endswith()`

Pandas provides a specialized `.str` accessor to execute vectorized string methods across text columns.

When filtering strings, **always handle missing values (`NaN`) using `na=False`**, otherwise missing entries will propagate as `NaN` into the boolean mask and cause filtering errors:

* `df["name"].str.contains("Khan", na=False)`
* `df["name"].str.startswith("Ali", na=False)`
* `df["name"].str.endswith("Malik", na=False)`
"""))

    cells.append(('code', """# Find customers with last name 'Khan'
khan_mask = raw_df["name"].str.contains("Khan", case=False, na=False)
khan_df = raw_df[khan_mask]
print(f"Customers named Khan: {khan_df.shape[0]:,}")
display(khan_df[["name", "city", "income"]].head(3))

# Find customers whose name starts with 'Ali'
ali_mask = raw_df["name"].str.startswith("Ali", na=False)
ali_df = raw_df[ali_mask]
print(f"\\nCustomers with first name Ali: {ali_df.shape[0]:,}")
display(ali_df[["name", "city"]].head(3))
"""))

    # Section 26: query()
    cells.append(('markdown', """## 26. Dynamic Filtering with `df.query()`

The `df.query()` method allows you to filter DataFrames using readable string expressions. It evaluates using the `numexpr` engine when available, offering high readability and concise syntax:

* Boolean operators inside `query()` can be written in plain English: `and`, `or`, `not`.
* Local Python variables can be referenced inside the query string using the `@` prefix: `@min_income`.
* Column names with spaces can be enclosed in backticks: `` `Customer Age` ``.
"""))

    cells.append(('code', """min_income_threshold = 95000
target_city = "Islamabad"

# Query using string expression with local variable references (@)
queried_df = raw_df.query("income > @min_income_threshold and city == @target_city and credit_score >= 700")

print(f"Queried matches: {queried_df.shape[0]}")
display(queried_df[["name", "city", "income", "credit_score", "customer_segment"]].head(3))
"""))

    return cells
