"""
part06_guided_practice_50.py - Section 55 for Week 6 Day 37
50 New Guided Practice Exercises across 8 Essential Categories
"""

def get_cells():
    cells = []

    cells.append(('markdown', """# 55. Guided Practice Section: 50 Comprehensive Hands-on Exercises

To build muscle memory and true mastery, you must write code. The following 50 exercises are distributed across 8 fundamental domains:

1. **Series (Exercises 1–8)**
2. **DataFrames (Exercises 9–16)**
3. **Indexing & Selection (Exercises 17–26)**
4. **Filtering & Logic (Exercises 27–36)**
5. **Sorting & Index Management (Exercises 37–41)**
6. **Data Types & Conversions (Exercises 42–45)**
7. **Missing Data & Duplicates (Exercises 46–48)**
8. **File I/O & Path Operations (Exercises 49–50)**

Every single exercise follows the rigorous 8-point specification:
* **Objective**
* **Problem Statement**
* **Starter Code**
* **Hint**
* **Expected Result**
* **Complete Solution (Executable)**
* **Explanation**
* **Expert Note**

---
"""))

    # We will generate all 50 exercises systematically
    exercises = [
        # --- Category 1: Series (1 to 8) ---
        (1, "Series", "Create Series with Custom Index", 
         "Create a Series named 'gdp' containing values [350, 4200, 1800, 2900] with index ['Pakistan', 'Germany', 'Canada', 'France']. Retrieve GDP for Canada.",
         "gdp_data = [350, 4200, 1800, 2900]\ncountries = ['Pakistan', 'Germany', 'Canada', 'France']\n# Your code here",
         "Pass index=countries to pd.Series and use ['Canada'] or .loc['Canada'] to retrieve.",
         "Canada GDP: 1800",
         """gdp_data = [350, 4200, 1800, 2900]
countries = ['Pakistan', 'Germany', 'Canada', 'France']
gdp = pd.Series(gdp_data, index=countries, name='gdp_billions')
canada_gdp = gdp.loc['Canada']
print(f"Canada GDP: {canada_gdp}")
print(gdp)""",
         "Passing the list of country labels assigns an explicit Index. Using .loc['Canada'] retrieves the scalar value by label.",
         "Explicit index lookup is O(1) in average time complexity because Pandas uses an underlying hash table for string indexes."),

        (2, "Series", "Series Element-wise Arithmetic & Scalar Math",
         "Given a Series of product prices in USD, convert all prices to PKR using an exchange rate of 280, then add a fixed shipping charge of 500 PKR.",
         "usd_prices = pd.Series([15.0, 45.0, 120.0, 8.5], index=['Book', 'Headphones', 'Monitor', 'Cable'])\n# Your code here",
         "Vectorized math allows (usd_prices * 280) + 500 directly.",
         "Monitor total: 34,100 PKR",
         """usd_prices = pd.Series([15.0, 45.0, 120.0, 8.5], index=['Book', 'Headphones', 'Monitor', 'Cable'])
pkr_prices = (usd_prices * 280.0) + 500.0
print(pkr_prices)
print(f"Monitor total: {pkr_prices['Monitor']:,.0f} PKR")""",
         "Arithmetic operators broadcast across all Series elements simultaneously without Python loops.",
         "Vectorized operations preserve the exact index labels without needing re-indexing."),

        (3, "Series", "Series Boolean Filtering and Masking",
         "Filter a Series of daily temperatures (Celsius) to keep only days where temperature exceeded 35°C, and count how many such days occurred.",
         "temps = pd.Series([32, 36, 41, 29, 38, 33, 42, 35], name='daily_temps')\n# Your code here",
         "temps[temps > 35] creates and applies the mask.",
         "4 days exceeded 35°C",
         """temps = pd.Series([32, 36, 41, 29, 38, 33, 42, 35], name='daily_temps')
hot_days = temps[temps > 35]
print("Hot Days (>35°C):")
print(hot_days)
print(f"Count of hot days: {len(hot_days)}")""",
         "Comparison operators produce a Boolean Series of True/False flags. Indexing the Series with that mask returns only True elements.",
         "Use .sum() on a boolean condition directly (e.g. (temps > 35).sum()) to count True values quickly."),

        (4, "Series", "Series Label Alignment on Addition",
         "Create two Series of employee hours worked in Week 1 and Week 2 with partially overlapping employees. Compute total hours using .add() with fill_value=0.",
         "w1 = pd.Series([40, 35, 45], index=['Ali', 'Sara', 'Zain'])\nw2 = pd.Series([38, 42, 20], index=['Sara', 'Zain', 'Hamza'])\n# Your code here",
         "Use w1.add(w2, fill_value=0) to prevent NaN for employees who only worked one week.",
         "Total hours for Ali: 40.0, Hamza: 20.0, Sara: 73.0",
         """w1 = pd.Series([40, 35, 45], index=['Ali', 'Sara', 'Zain'])
w2 = pd.Series([38, 42, 20], index=['Sara', 'Zain', 'Hamza'])
total_hours = w1.add(w2, fill_value=0.0)
print(total_hours)""",
         "Using + directly produces NaN for unmatched labels. .add(fill_value=0) substitutes 0 for missing operands prior to summation.",
         "Label alignment is the single most common cause of mysterious NaNs in data science pipelines."),

        (5, "Series", "Series String Accessor (.str)",
         "Extract uppercase email domains (after '@') from a Series of user email strings.",
         "emails = pd.Series(['ali@gmail.com', 'sara@company.org', 'ahmed@yahoo.com'])\n# Your code here",
         "Use emails.str.split('@').str[1].str.upper().",
         "GMAIL.COM, COMPANY.ORG, YAHOO.COM",
         """emails = pd.Series(['ali@gmail.com', 'sara@company.org', 'ahmed@yahoo.com'])
domains = emails.str.split('@').str[1].str.upper()
print(domains)""",
         "The .str accessor allows chaining string operations across all Series elements vectorially.",
         "Always pass na=False if filtering with .str.contains() to prevent propagating NaNs."),

        (6, "Series", "Series Statistical Quantiles and Frequencies",
         "Compute the 25th, 50th, and 75th percentiles of customer transaction values.",
         "tx = pd.Series([12.5, 45.0, 99.0, 25.0, 150.0, 32.0, 88.0, 15.0, 60.0, 210.0])\n# Your code here",
         "Call tx.quantile([0.25, 0.50, 0.75]).",
         "Percentiles computed successfully",
         """tx = pd.Series([12.5, 45.0, 99.0, 25.0, 150.0, 32.0, 88.0, 15.0, 60.0, 210.0])
q = tx.quantile([0.25, 0.50, 0.75])
print("Transaction Quantiles:")
print(q)""",
         "Quantiles provide non-parametric summary metrics that are robust against skewness and extreme outliers.",
         "The 50th percentile is mathematically identical to .median()."),

        (7, "Series", "Detect Missing and Finite Values in Series",
         "Identify which elements in a Series are missing (NaN) and replace them with the median of the non-missing values.",
         "sensor = pd.Series([23.4, np.nan, 25.1, np.nan, 22.8, 24.5])\n# Your code here",
         "Calculate med = sensor.median() and call sensor.fillna(med).",
         "Missing values replaced with median (23.95)",
         """sensor = pd.Series([23.4, np.nan, 25.1, np.nan, 22.8, 24.5])
med = sensor.median()
cleaned_sensor = sensor.fillna(med)
print("Cleaned Series:")
print(cleaned_sensor)
print(f"Imputed with median: {med:.2f}")""",
         "sensor.median() automatically skips NaNs. fillna(med) replaces missing slots with that calculated value.",
         "Median imputation is preferred over mean imputation when distributions are skewed."),

        (8, "Series", "Series Ranking and Sorting",
         "Rank students by their test scores descending (highest score gets rank 1).",
         "grades = pd.Series([78, 92, 85, 92, 64], index=['A', 'B', 'C', 'D', 'E'])\n# Your code here",
         "Use grades.rank(ascending=False, method='min').",
         "B & D tied at Rank 1",
         """grades = pd.Series([78, 92, 85, 92, 64], index=['A', 'B', 'C', 'D', 'E'])
ranks = grades.rank(ascending=False, method='min')
print("Student Ranks:")
print(ranks)""",
         "The .rank() method supports multiple tie-breaking methods ('average', 'min', 'max', 'dense').",
         "method='dense' is standard in competitive leaderboards where consecutive ranks have no numerical gaps."),

        # --- Category 2: DataFrames (9 to 16) ---
        (9, "DataFrames", "Create DataFrame from List of Dicts",
         "Construct a DataFrame from a list of customer order dictionaries containing 'order_id', 'amount', and 'status'.",
         "orders = [{'order_id': 'TX1', 'amount': 250, 'status': 'completed'}, {'order_id': 'TX2', 'amount': 120, 'status': 'pending'}]\n# Your code here",
         "pd.DataFrame(orders) automatically aligns keys as columns.",
         "DataFrame of 2 rows and 3 columns",
         """orders = [
    {'order_id': 'TX1', 'amount': 250, 'status': 'completed'},
    {'order_id': 'TX2', 'amount': 120, 'status': 'pending'},
    {'order_id': 'TX3', 'amount': 450, 'status': 'completed'}
]
df_orders = pd.DataFrame(orders)
print(df_orders)""",
         "List of dictionaries is the standard format returned by JSON REST APIs and MongoDB document queries.",
         "If some dictionaries have missing keys, Pandas automatically fills those row/column intersections with NaN."),

        (10, "DataFrames", "Create DataFrame from 2D NumPy Array with Column Names",
         "Convert a 4x3 NumPy array of random standard normal values into a DataFrame with columns ['Feature_1', 'Feature_2', 'Feature_3'].",
         "arr = np.random.default_rng(10).standard_normal((4, 3))\n# Your code here",
         "pd.DataFrame(arr, columns=['Feature_1', 'Feature_2', 'Feature_3'])",
         "4x3 DataFrame created",
         """arr = np.random.default_rng(10).standard_normal((4, 3))
df_features = pd.DataFrame(arr, columns=['Feature_1', 'Feature_2', 'Feature_3'])
display(df_features.round(3))""",
         "Wrapping NumPy arrays in DataFrames adds metadata (column names and index) while maintaining memory buffers.",
         "This pattern is ubiquitous when preprocessing arrays output from Scikit-Learn transformers."),

        (11, "DataFrames", "Inspect DataFrame Dimensions and Memory",
         "Check the shape, total number of elements, column names, and memory consumption in KB for a sample DataFrame.",
         "sample_df = raw_df[['customer_id', 'city', 'income', 'customer_segment']].copy()\n# Your code here",
         "Use .shape, .size, .columns, and .memory_usage(deep=True).sum().",
         "Inspection report printed",
         """sample_df = raw_df[['customer_id', 'city', 'income', 'customer_segment']].copy()
print(f"Shape: {sample_df.shape}")
print(f"Total Elements: {sample_df.size}")
print(f"Columns: {list(sample_df.columns)}")
mem_kb = sample_df.memory_usage(deep=True).sum() / 1024
print(f"Memory Footprint: {mem_kb:.2f} KB")""",
         ".memory_usage(deep=True) inspects the actual Python string objects referenced by object dtypes.",
         "Always pass deep=True when auditing memory; without it, Pandas only counts fixed pointer sizes."),

        (12, "DataFrames", "Add Derived Ratio Column",
         "In a retail DataFrame, calculate a 'discount_percentage' column as ((original_price - sale_price) / original_price) * 100.",
         "catalog = pd.DataFrame({'product': ['Shoes', 'Jacket', 'Hat'], 'original_price': [100.0, 200.0, 50.0], 'sale_price': [80.0, 150.0, 45.0]})\n# Your code here",
         "catalog['discount_pct'] = ((catalog['original_price'] - catalog['sale_price']) / catalog['original_price']) * 100",
         "Discounts: 20%, 25%, 10%",
         """catalog = pd.DataFrame({
    'product': ['Shoes', 'Jacket', 'Hat'],
    'original_price': [100.0, 200.0, 50.0],
    'sale_price': [80.0, 150.0, 45.0]
})
catalog['discount_pct'] = ((catalog['original_price'] - catalog['sale_price']) / catalog['original_price']) * 100
display(catalog)""",
         "Vectorized column arithmetic operates row-by-row across both columns simultaneously.",
         "Check for division by zero when denominator columns might contain zeros."),

        (13, "DataFrames", "Drop Multiple Columns",
         "Drop columns 'temp_a' and 'temp_b' from a DataFrame using the columns parameter.",
         "df_drop = pd.DataFrame({'id': [1, 2], 'temp_a': [99, 88], 'temp_b': [77, 66], 'target': [1, 0]})\n# Your code here",
         "df_drop.drop(columns=['temp_a', 'temp_b'])",
         "DataFrame with only 'id' and 'target' remaining",
         """df_drop = pd.DataFrame({'id': [1, 2], 'temp_a': [99, 88], 'temp_b': [77, 66], 'target': [1, 0]})
df_cleaned = df_drop.drop(columns=['temp_a', 'temp_b'])
display(df_cleaned)""",
         "Using columns=[...] avoids needing to specify axis=1.",
         "Never use inplace=True unless strictly necessary for memory optimization on massive datasets."),

        (14, "DataFrames", "Rename Columns with Dictionary Mapping",
         "Rename columns 'c_id' to 'customer_id' and 'rev' to 'revenue_usd'.",
         "df_rn = pd.DataFrame({'c_id': [1, 2], 'rev': [500, 1200]})\n# Your code here",
         "df_rn.rename(columns={'c_id': 'customer_id', 'rev': 'revenue_usd'})",
         "Renamed columns verified",
         """df_rn = pd.DataFrame({'c_id': [1, 2], 'rev': [500, 1200]})
df_renamed = df_rn.rename(columns={'c_id': 'customer_id', 'rev': 'revenue_usd'})
print(df_renamed.columns.tolist())""",
         ".rename() only affects keys present in the dictionary; unmentioned columns remain unchanged.",
         "This non-destructive pattern allows safe pipeline integration."),

        (15, "DataFrames", "Reorder Columns Explicitly",
         "Reorder columns so that 'target' appears first, followed by 'feature_a' and 'feature_b'.",
         "df_order = pd.DataFrame({'feature_a': [1, 2], 'feature_b': [3, 4], 'target': [0, 1]})\n# Your code here",
         "Select columns using df_order[['target', 'feature_a', 'feature_b']].",
         "Reordered DataFrame",
         """df_order = pd.DataFrame({'feature_a': [1, 2], 'feature_b': [3, 4], 'target': [0, 1]})
df_ordered = df_order[['target', 'feature_a', 'feature_b']]
print(df_ordered.columns.tolist())""",
         "Passing a reordered list of column names inside double brackets re-indexes columns in that sequence.",
         "This is standard practice when organizing feature stores before model ingestion."),

        (16, "DataFrames", "Create Summary Table using agg()",
         "Generate a summary table reporting mean, median, min, and max for 'income' and 'monthly_spending'.",
         "# Use raw_df[['income', 'monthly_spending']].agg(...)\n# Your code here",
         "raw_df[['income', 'monthly_spending']].agg(['mean', 'median', 'min', 'max'])",
         "Summary table displayed",
         """summary_stats = raw_df[['income', 'monthly_spending']].agg(['mean', 'median', 'min', 'max'])
display(summary_stats.round(2))""",
         ".agg() applies multiple statistical reduction functions across specified columns simultaneously.",
         "You can also pass custom functions or lambdas into .agg()."),

        # --- Category 3: Indexing & Selection (17 to 26) ---
        (17, "Indexing", "Single vs Double Brackets Column Selection",
         "Demonstrate that df['income'] returns a Series while df[['income']] returns a DataFrame.",
         "# Check type and shape for both\n# Your code here",
         "type(raw_df['income']) vs type(raw_df[['income']])",
         "Series (5500,) vs DataFrame (5500, 1)",
         """s = raw_df['income']
df_sub = raw_df[['income']]
print(f"Single bracket: {type(s)} | shape: {s.shape}")
print(f"Double bracket: {type(df_sub)} | shape: {df_sub.shape}")""",
         "Single brackets return a 1D Series. Double brackets return a 2D DataFrame.",
         "Passing a Series to Scikit-Learn will raise a ValueError expecting 2D array."),

        (18, "Indexing", "Label-based Row Selection with .loc",
         "Select the row with index label 10 and display its 'name', 'city', and 'income'.",
         "# Use raw_df.loc[10, ['name', 'city', 'income']]\n# Your code here",
         "raw_df.loc[10, ['name', 'city', 'income']]",
         "Customer attributes printed",
         """cust_10 = raw_df.loc[10, ['name', 'city', 'income']]
print(cust_10)""",
         ".loc accepts [row_indexer, column_indexer] using label names.",
         "If index 10 does not exist, .loc raises a KeyError."),

        (19, "Indexing", "Positional Slicing with .iloc",
         "Extract rows 10 through 14 (5 rows) and columns 0 through 2 (first 3 columns) using .iloc.",
         "# Use raw_df.iloc[10:15, 0:3]\n# Your code here",
         "Remember .iloc stop index is exclusive: 10:15 selects indices 10, 11, 12, 13, 14.",
         "5 rows and 3 columns displayed",
         """sliced_iloc = raw_df.iloc[10:15, 0:3]
display(sliced_iloc)""",
         ".iloc follows standard Python half-open slice intervals [start, stop).",
         "Never pass string column names to .iloc; it only accepts integer offsets."),

        (20, "Indexing", "Label Slicing Inclusivity Verification",
         "Demonstrate that .loc[0:3] includes index label 3 (4 rows total), whereas .iloc[0:3] excludes index 3 (3 rows total).",
         "# Compare len(raw_df.loc[0:3]) and len(raw_df.iloc[0:3])\n# Your code here",
         ".loc includes both endpoints; .iloc excludes the stop endpoint.",
         "loc count: 4, iloc count: 3",
         """loc_len = len(raw_df.loc[0:3])
iloc_len = len(raw_df.iloc[0:3])
print(f".loc[0:3] row count : {loc_len} (0, 1, 2, 3 included)")
print(f".iloc[0:3] row count: {iloc_len} (0, 1, 2 included; 3 excluded)")""",
         "Label slicing includes the endpoint because labels are semantic keys rather than offsets.",
         "This is one of the most common pitfalls when developers migrate from pure Python to Pandas."),

        (21, "Indexing", "Select by Negative Positional Indexing",
         "Retrieve the last 3 rows and last 2 columns of the DataFrame using .iloc.",
         "# Use raw_df.iloc[-3:, -2:]\n# Your code here",
         "Negative indices count backwards from the end (-1 is last).",
         "3 rows and 2 columns displayed",
         """last_slice = raw_df.iloc[-3:, -2:]
display(last_slice)""",
         "Negative indexing works in .iloc just like standard NumPy and Python lists.",
         ".loc does NOT support negative indexing unless -1 is an actual literal label in the index."),

        (22, "Indexing", "Set Custom Index and Query by Label",
         "Create a small DataFrame indexed by department code ('ENG', 'HR', 'FIN') and query 'ENG'.",
         "dept_df = pd.DataFrame({'headcount': [50, 12, 25], 'budget_m': [5.2, 1.1, 3.8]}, index=['ENG', 'HR', 'FIN'])\n# Your code here",
         "dept_df.loc['ENG']",
         "ENG headcount: 50, budget: 5.2",
         """dept_df = pd.DataFrame({'headcount': [50, 12, 25], 'budget_m': [5.2, 1.1, 3.8]}, index=['ENG', 'HR', 'FIN'])
print(dept_df.loc['ENG'])""",
         "Custom string indexes enable semantic key-value lookups like in-memory databases.",
         "Ensure custom index labels are unique for predictable single-row scalar retrieval."),

        (23, "Indexing", "Reset Index with drop=True",
         "Filter customers with age > 65 and reset the index with drop=True.",
         "seniors = raw_df[raw_df['age'] > 65]\n# Your code here",
         "seniors.reset_index(drop=True)",
         "Sequential index from 0 to N-1",
         """seniors = raw_df[raw_df['age'] > 65].reset_index(drop=True)
print(f"Seniors shape: {seniors.shape}")
print(f"Index head: {seniors.index[:5].tolist()}")""",
         "reset_index(drop=True) discards the old fragmented index labels.",
         "If drop=False (default), the old index becomes a new column named 'index'."),

        (24, "Indexing", "Scalar Extraction with .at and .iat",
         "Extract a single scalar cell value using fast accessors .at and .iat.",
         "# Use raw_df.at[0, 'name'] and raw_df.iat[0, 1]\n# Your code here",
         ".at is for fast label lookup; .iat is for fast integer offset lookup.",
         "Scalar extracted identically",
         """name_at = raw_df.at[0, 'name']
name_iat = raw_df.iat[0, 1]
print(f".at[0, 'name']: {name_at}")
print(f".iat[0, 1]    : {name_iat}")""",
         ".at and .iat are optimized for single-cell access and are significantly faster than .loc/.iloc in loops.",
         "Use .at/.iat when you need to inspect or update single cells inside tight iterative logic."),

        (25, "Indexing", "Select Columns by Data Type using select_dtypes",
         "Extract all numerical columns (floats and integers) from raw_df using select_dtypes.",
         "# Use raw_df.select_dtypes(include=[np.number])\n# Your code here",
         "raw_df.select_dtypes(include=['number'])",
         "Only numerical columns selected",
         """num_df = raw_df.select_dtypes(include=[np.number])
print(f"Numerical columns ({num_df.shape[1]}): {list(num_df.columns)}")""",
         "select_dtypes avoids hardcoding column names when preprocessing feature matrices.",
         "Include 'category' or 'object' to select non-numerical columns for encoding."),

        (26, "Indexing", "Boolean Row Selection using .loc with Column Projection",
         "Use .loc to filter customers earning > $90,000 and simultaneously project only 'name' and 'income'.",
         "# Use raw_df.loc[raw_df['income'] > 90000, ['name', 'income']]\n# Your code here",
         "Combine boolean condition in row position with column list in column position.",
         "Filtered subset with 2 columns",
         """high_earn = raw_df.loc[raw_df['income'] > 90000, ['name', 'income']]
print(f"Matches: {high_earn.shape[0]:,}")
display(high_earn.head(3))""",
         "Performing row filtering and column projection in a single .loc step is optimal and avoids intermediate copies.",
         "This pattern prevents SettingWithCopyWarning during subsequent assignments."),

        # --- Category 4: Filtering & Logic (27 to 36) ---
        (27, "Filtering", "Single Condition Numeric Filter",
         "Filter customers with credit_score < 500 (subprime credit).",
         "# Your code here",
         "raw_df[raw_df['credit_score'] < 500]",
         "Subprime customers displayed",
         """subprime = raw_df[raw_df['credit_score'] < 500]
print(f"Subprime Customers: {len(subprime)}")
display(subprime[['name', 'credit_score', 'customer_segment']].head(3))""",
         "Comparison generates boolean Series. Passing to df[] filters matching rows.",
         "Rows with NaN in credit_score evaluate to False and are automatically excluded."),

        (28, "Filtering", "Compound AND Condition with Parentheses",
         "Filter customers who live in 'Lahore' AND have annual income > $70,000.",
         "# Use (condition1) & (condition2)\n# Your code here",
         "Wrap each condition in parentheses and use &.",
         "Matches found in Lahore with high income",
         """lahore_affluent = raw_df[(raw_df['city'] == 'Lahore') & (raw_df['income'] > 70000)]
print(f"Affluent Lahoris: {len(lahore_affluent)}")""",
         "Bitwise & requires parentheses around each boolean comparison due to operator precedence.",
         "Using Python 'and' raises ValueError: truth value of Series is ambiguous."),

        (29, "Filtering", "Compound OR Condition",
         "Filter customers who belong to either 'Gold' OR 'Platinum' segment.",
         "# Use (raw_df['customer_segment'] == 'Gold') | (raw_df['customer_segment'] == 'Platinum')\n# Your code here",
         "Use bitwise | operator.",
         "VIP tier customers filtered",
         """vip_tier = raw_df[(raw_df['customer_segment'] == 'Gold') | (raw_df['customer_segment'] == 'Platinum')]
print(f"VIP Tier Customers: {len(vip_tier):,}")
print(vip_tier['customer_segment'].value_counts())""",
         "Bitwise | performs element-wise logical disjunction across boolean arrays.",
         "When checking membership across multiple categories, .isin() is cleaner."),

        (30, "Filtering", "Set Membership with isin()",
         "Filter customers living in 'Islamabad', 'Peshawar', or 'Quetta' using .isin().",
         "# Use raw_df[raw_df['city'].isin(['Islamabad', 'Peshawar', 'Quetta'])]\n# Your code here",
         ".isin() takes a list of candidate values.",
         "Filtered subset matching candidate cities",
         """north_west = raw_df[raw_df['city'].isin(['Islamabad', 'Peshawar', 'Quetta'])]
print(f"Regional Customers: {len(north_west):,}")
print(north_west['city'].value_counts())""",
         ".isin() is clean, highly readable, and vectorially optimized via hashing.",
         "You can also pass a Series, dictionary, or set into .isin()."),

        (31, "Filtering", "Negation Operator ~ with isin()",
         "Filter customers who do NOT live in 'Karachi' or 'Lahore' using the ~ operator.",
         "# Use raw_df[~raw_df['city'].isin(['Karachi', 'Lahore'])]\n# Your code here",
         "Prefix the condition with ~.",
         "Non-hub customers filtered",
         """non_major = raw_df[~raw_df['city'].isin(['Karachi', 'Lahore'])]
print(f"Other Cities Count: {len(non_major):,}")
print(non_major['city'].value_counts())""",
         "The tilde ~ flips True to False and False to True across the boolean mask.",
         "Negation is indispensable when filtering out known outliers or blacklisted categories."),

        (32, "Filtering", "Range Filtering with between()",
         "Filter customers with monthly_spending between $1,000 and $2,000 inclusive.",
         "# Use raw_df[raw_df['monthly_spending'].between(1000, 2000)]\n# Your code here",
         ".between(1000, 2000) defaults to inclusive='both'.",
         "Filtered customers within monthly spend range",
         """mid_spenders = raw_df[raw_df['monthly_spending'].between(1000, 2000)]
print(f"Mid Spenders ($1k-$2k): {len(mid_spenders):,}")
print(f"Spend Range: ${mid_spenders['monthly_spending'].min():.2f} - ${mid_spenders['monthly_spending'].max():.2f}")""",
         ".between() is cleaner than writing two separate comparison conditions with &.",
         "Supports inclusive='left', 'right', 'neither', or 'both'."),

        (33, "Filtering", "String Filtering with str.contains and na=False",
         "Filter customers whose name contains 'Fatima' safely handling any potential missing names.",
         "# Use raw_df[raw_df['name'].str.contains('Fatima', na=False)]\n# Your code here",
         "Pass na=False so missing names don't evaluate to NaN.",
         "All customers named Fatima returned",
         """fatima_df = raw_df[raw_df['name'].str.contains('Fatima', na=False)]
print(f"Customers with 'Fatima': {len(fatima_df)}")
display(fatima_df[['name', 'city', 'income']].head(3))""",
         "Without na=False, any NaN in the string column yields NaN in the mask, causing an indexing error.",
         "You can pass regex=True or case=False to customize pattern matching."),

        (34, "Filtering", "Filter with query() Method",
         "Filter customers older than 40 living in 'Karachi' using df.query().",
         "# Use raw_df.query(\"age > 40 and city == 'Karachi'\")\n# Your code here",
         "Write the expression as a string.",
         "Queried records printed",
         """karachi_seniors = raw_df.query("age > 40 and city == 'Karachi'")
print(f"Karachi Customers > 40: {len(karachi_seniors):,}")""",
         "Inside query(), you can use plain English 'and', 'or', 'not'.",
         "Column names with spaces must be wrapped in backticks."),

        (35, "Filtering", "Query with Local Variables using @ Prefix",
         "Use query() with a Python variable target_score = 750 to find customers with credit_score >= target_score.",
         "target_score = 750\n# Use raw_df.query('credit_score >= @target_score')\n# Your code here",
         "Prepend the variable name with @ inside the query string.",
         "Customers meeting target score retrieved",
         """target_score = 750
high_credit = raw_df.query("credit_score >= @target_score")
print(f"Customers with Credit Score >= {target_score}: {len(high_credit):,}")""",
         "The @ symbol instructs query() to evaluate the symbol in the local Python scope.",
         "This makes query strings dynamic and reusable in analytical scripts."),

        (36, "Filtering", "Filter Missing Rows with isna()",
         "Extract all customer records where 'satisfaction_score' is missing (NaN).",
         "# Use raw_df[raw_df['satisfaction_score'].isna()]\n# Your code here",
         "Call .isna() on the satisfaction_score column.",
         "Rows with missing satisfaction score isolated",
         """missing_csat = raw_df[raw_df['satisfaction_score'].isna()]
print(f"Records missing CSAT: {len(missing_csat):,}")
display(missing_csat[['name', 'city', 'satisfaction_score']].head(3))""",
         ".isna() returns True for NaN, None, or NaT entries.",
         "Analyzing missing subsets helps determine whether data is Missing Completely at Random (MCAR)."),

        # --- Category 5: Sorting & Index Management (37 to 41) ---
        (37, "Sorting", "Single Column Sort Descending",
         "Sort customers by income descending and show top 5 records.",
         "# Use raw_df.sort_values(by='income', ascending=False).head(5)\n# Your code here",
         "Set ascending=False.",
         "Top 5 income earners displayed",
         """top_earners_5 = raw_df.sort_values(by='income', ascending=False).head(5)
display(top_earners_5[['name', 'city', 'income', 'customer_segment']])""",
         "sort_values() sorts by column values and scrambles row indices.",
         "By default, NaNs are positioned at the end of the sorted output (na_position='last')."),

        (38, "Sorting", "Multi-Column Sort with Mixed Direction",
         "Sort customers by 'city' ascending (A-Z) and 'monthly_spending' descending (highest first).",
         "# Use raw_df.sort_values(by=['city', 'monthly_spending'], ascending=[True, False])\n# Your code here",
         "Pass lists to both by and ascending parameters.",
         "Multi-sorted table displayed",
         """multi_sorted = raw_df.sort_values(by=['city', 'monthly_spending'], ascending=[True, False])
display(multi_sorted[['city', 'name', 'monthly_spending']].head(6))""",
         "List of booleans in ascending allows granular directional control per column.",
         "Multi-column sorting is essential before grouped window calculations."),

        (39, "Sorting", "Sort by Index Labels with sort_index()",
         "Sort a scrambled DataFrame back to its original index order using sort_index().",
         "# Scramble: s = raw_df.head(10).sample(frac=1, random_state=1)\n# Sort: s.sort_index()\n# Your code here",
         "Call .sort_index() on the scrambled DataFrame.",
         "Index restored sequentially 0 to 9",
         """scrambled = raw_df.head(10).sample(frac=1, random_state=1)
print(f"Scrambled Index: {scrambled.index.tolist()}")
restored = scrambled.sort_index()
print(f"Restored Index : {restored.index.tolist()}")""",
         "sort_index() sorts rows by their index label values.",
         "Critical for time-series datasets to ensure chronological order."),

        (40, "Sorting", "Set Multi-Index with set_index",
         "Set a composite index consisting of ['city', 'customer_id'].",
         "# Use raw_df.head(10).set_index(['city', 'customer_id'])\n# Your code here",
         "Pass list of column names to set_index.",
         "MultiIndex DataFrame created",
         """multi_idx_df = raw_df.head(6).set_index(['city', 'customer_id'])
display(multi_idx_df[['name', 'income']])""",
         "Hierarchical MultiIndexes allow representing higher-dimensional data in 2D tables.",
         "Allows querying at both city level and customer level."),

        (41, "Sorting", "Reset Index and Rename Index Column",
         "Reset the index of a grouped value count series and rename columns to ['City', 'Customer_Count'].",
         "# s = raw_df['city'].value_counts().reset_index()\n# s.columns = ['City', 'Customer_Count']\n# Your code here",
         "Use .reset_index() on a Series to convert it into a 2-column DataFrame.",
         "Clean DataFrame of city counts",
         """city_counts = raw_df['city'].value_counts().reset_index()
city_counts.columns = ['City', 'Customer_Count']
display(city_counts)""",
         "Calling reset_index() on a Series produces a 2D DataFrame where index labels become a column.",
         "Standard pattern for turning aggregation outputs into reporting tables."),

        # --- Category 6: Data Types & Conversions (42 to 45) ---
        (42, "Data Types", "Convert Column to Categorical Dtype",
         "Convert 'gender' and 'customer_segment' columns to category dtype and verify memory savings.",
         "# Use df['gender'].astype('category')\n# Your code here",
         "Call .astype('category').",
         "Memory reduced significantly",
         """df_cat = raw_df[['gender', 'customer_segment']].copy()
mem_before = df_cat.memory_usage(deep=True).sum()
df_cat['gender'] = df_cat['gender'].astype('category')
df_cat['customer_segment'] = df_cat['customer_segment'].astype('category')
mem_after = df_cat.memory_usage(deep=True).sum()
print(f"Memory before: {mem_before/1024:.1f} KB | after: {mem_after/1024:.1f} KB")
print(f"Savings: {(1 - mem_after/mem_before)*100:.1f}%")""",
         "Categorical types store distinct strings once in an integer lookup table.",
         "Use category dtype for string columns with low cardinality (< 10% unique values)."),

        (43, "Data Types", "Convert String Dates to Datetime with pd.to_datetime",
         "Convert 'signup_date' to datetime64[ns] and extract the registration year.",
         "# Use pd.to_datetime(raw_df['signup_date']).dt.year\n# Your code here",
         "Call pd.to_datetime() and then use the .dt accessor.",
         "Registration years extracted",
         """signup_dt = pd.to_datetime(raw_df['signup_date'])
years = signup_dt.dt.year
print(f"Dtype: {signup_dt.dtype}")
print("Registrations by Year:")
print(years.value_counts().sort_index())""",
         "The .dt accessor exposes datetime components: year, month, day, dayofweek, etc.",
         "Allows powerful chronological feature engineering."),

        (44, "Data Types", "Robust Numeric Coercion with pd.to_numeric",
         "Safely convert a dirty price Series containing strings like '$12.50' and 'FREE' into floats.",
         "dirty_prices = pd.Series(['$12.50', '$45.00', 'FREE', '$99.99', 'N/A'])\n# Your code here",
         "Strip '$' using .str.replace('$', '', regex=False) then call pd.to_numeric(..., errors='coerce').",
         "Numeric series with NaNs for unparseables",
         """dirty_prices = pd.Series(['$12.50', '$45.00', 'FREE', '$99.99', 'N/A'])
cleaned_prices = pd.to_numeric(dirty_prices.str.replace('$', '', regex=False), errors='coerce')
display(pd.DataFrame({'Raw': dirty_prices, 'Cleaned_Float': cleaned_prices}))""",
         "errors='coerce' turns invalid strings into NaN rather than raising a ValueError.",
         "Essential tool for ingesting messy real-world web-scraped or manual data."),

        (45, "Data Types", "Convert Float to Nullable Integer Int64",
         "Convert the 'age' column (which contains NaNs) to Pandas modern nullable integer dtype 'Int64'.",
         "# In NumPy, integers cannot hold NaN. In Pandas, 'Int64' (capital I) can!\n# Use raw_df['age'].astype('Int64')\n# Your code here",
         "Use capital 'Int64' (Pandas nullable integer type).",
         "Age converted to Int64 with <NA>",
         """age_nullable = raw_df['age'].astype('Int64')
print(f"Original Dtype : {raw_df['age'].dtype}")
print(f"Nullable Dtype : {age_nullable.dtype}")
print(age_nullable.head(5))""",
         "Standard numpy int64 cannot store NaN (casting float with NaN to int raises an error).",
         "Pandas Nullable Types ('Int64', 'boolean', 'string') use an internal mask to support <NA>."),

        # --- Category 7: Missing Data & Duplicates (46 to 48) ---
        (46, "Missing/Duplicates", "Calculate Column-wise Missingness Percentage",
         "Compute the exact percentage of missing values in each column and return only columns where pct > 0.",
         "# Use (raw_df.isna().mean() * 100).round(2)\n# Your code here",
         "raw_df.isna().mean() gives proportions directly.",
         "Columns with missing percentage displayed",
         """null_pct = (raw_df.isna().mean() * 100).round(2)
active_nulls = null_pct[null_pct > 0]
print("Columns with Missing Data (%):")
print(active_nulls)""",
         "df.isna().mean() calculates sum of True divided by total rows, yielding proportion directly.",
         "Standard first diagnostic in any data preparation pipeline."),

        (47, "Missing/Duplicates", "Detect Exact Duplicate Rows",
         "Identify whether any completely identical duplicate rows exist in a DataFrame.",
         "# Use df.duplicated().sum()\n# Your code here",
         "df.duplicated() returns a boolean mask of duplicate rows.",
         "Duplicate row count reported",
         """exact_dups = raw_df.duplicated().sum()
print(f"Total Completely Identical Duplicate Rows: {exact_dups}")""",
         "df.duplicated() flags rows that match an earlier row across all columns.",
         "keep='first' (default) flags second and subsequent occurrences as True."),

        (48, "Missing/Duplicates", "Deduplicate by Subset Key Keeping First",
         "Drop duplicate customer IDs keeping the first occurrence, and report how many rows were dropped.",
         "# Use raw_df.drop_duplicates(subset=['customer_id'], keep='first')\n# Your code here",
         "Specify subset=['customer_id'].",
         "Rows dropped reported accurately",
         """before_len = len(raw_df)
deduped_df = raw_df.drop_duplicates(subset=['customer_id'], keep='first')
after_len = len(deduped_df)
print(f"Rows Before: {before_len:,} | Rows After: {after_len:,} | Dropped: {before_len - after_len}")""",
         "subset parameter restricts uniqueness check to primary key column(s).",
         "Always document the business logic for keeping 'first', 'last', or False."),

        # --- Category 8: File I/O (49 to 50) ---
        (49, "File I/O", "Save DataFrame to CSV without Index Column",
         "Save the first 50 rows of raw_df to 'top50_customers.csv' with index=False and verify file exists.",
         "from pathlib import Path\n# Your code here",
         "Use df.to_csv('filename.csv', index=False).",
         "top50_customers.csv saved and verified",
         """from pathlib import Path
out_file = Path("./sample_data/top50_customers.csv")
raw_df.head(50).to_csv(out_file, index=False)
print(f"File exists: {out_file.exists()} | Size: {out_file.stat().st_size:,} bytes")""",
         "Setting index=False avoids writing an unlabelled 'Unnamed: 0' index column.",
         "Omitting index=False is one of the top 5 mistakes made in production ETL."),

        (50, "File I/O", "Load CSV with Selective Columns and Types",
         "Read 'top50_customers.csv' loading only 'customer_id', 'city', and 'income', explicitly typing customer_id as int64.",
         "# Use pd.read_csv(..., usecols=[...], dtype={...})\n# Your code here",
         "Pass usecols=['customer_id', 'city', 'income'] and dtype={'customer_id': np.int64}.",
         "Selected columns loaded with correct types",
         """in_df = pd.read_csv(
    "./sample_data/top50_customers.csv",
    usecols=['customer_id', 'city', 'income'],
    dtype={'customer_id': np.int64}
)
print(in_df.info())
display(in_df.head(3))""",
         "Loading only necessary columns reduces RAM overhead by up to 90% on large datasets.",
         "Specifying dtypes upfront prevents Pandas from needing two-pass type inference.")
    ]

    for (num, cat, title, prob, starter, hint, exp, sol, expl, expert) in exercises:
        cells.append(('markdown', f"""### Exercise {num} ({cat}): {title}

**Objective:** Practice {title.lower()} in professional Pandas.

**Problem Statement:**
{prob}

**Starter Code:**
```python
{starter}
```

**Hint:** {hint}

**Expected Result:** {exp}

---
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Explanation:**
{expl}

> [!TIP]
> **Expert Note:** {expert}
"""))

    return cells
