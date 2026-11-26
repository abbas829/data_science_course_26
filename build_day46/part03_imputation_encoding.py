"""
part03_imputation_encoding.py - Sections 19 to 29
Missing Value Strategies, Mean vs Median Imputation with Outlier Demo,
SimpleImputer (median & most_frequent), Constant Imputation ("Missing"),
Missingness Indicators (add_indicator=True), Categorical Inconsistency Cleaning,
Ordinal vs Nominal Variables, OneHotEncoder, Unknown Category Handling,
OrdinalEncoder, Binary Variables.
"""

def get_cells():
    cells = []

    # Section 19: Missing Value Strategies
    cells.append(('markdown', """## 19. Missing Value Strategies

Missing data is not an error to be erased; it is an empirical phenomenon reflecting real-world conditions (unverified income, omitted survey fields, lost sensor packets).

```text
                           MISSING VALUE IMPUTATION STRATEGIES
                                           │
         ┌─────────────────────────────────┴─────────────────────────────────┐
         ▼                                                                   ▼
[NUMERICAL FEATURES]                                                [CATEGORICAL FEATURES]
 ├── Median: Robust to outliers & skewness                           ├── Mode / Most Frequent: Preserves dominant class
 ├── Mean: Optimal for symmetric Gaussian distributions              ├── Constant ("Missing"): Explicit new category
 ├── Constant (e.g. 0): Valid when zero denotes absence              └── Separate Category: When missingness denotes
 └── Model-Based (KNN/Iterative): Preserves multivariate covariance      a distinct customer operational status
```

### Strategic Decision Matrix

| Data Type | Strategy | When to Apply | Risk / Limitation |
| :--- | :--- | :--- | :--- |
| **Numerical** | **Median** | Skewed distributions (Income, Spend), heavy outliers. | Ignores correlations with other features. |
| **Numerical** | **Mean** | Truly normal, symmetric data (Credit Score, Age) with no outliers. | Outliers drag mean, introducing systematic bias. |
| **Numerical** | **Constant (0)** | When NaN denotes logical zero (e.g., bonus = NaN $\\implies$ $0). | Distorts variance if missingness was unobserved rather than zero. |
| **Categorical** | **Most Frequent** | Low missingness (< 3%) on high-consensus categories. | Artificially inflates frequency of the dominant mode. |
| **Categorical** | **Constant ("Missing")** | Significant missingness (> 5%) where omission carries meaning. | Increases cardinality by +1 category level. |
"""))

    # Section 20: Mean vs Median Imputation
    cells.append(('markdown', """## 20. Mean vs. Median Imputation under Heavy Outliers

Why does the choice between mean and median matter so profoundly?

Let us construct a concrete numerical experiment:
Suppose we observe 10 applicant incomes. The first 9 earn typical salaries around \\$50,000 to \\$60,000. The 10th applicant is a multimillionaire entrepreneur earning \\$5,000,000.
"""))

    # Code cell: Mean vs Median comparison
    cells.append(('code', """# Concrete Demonstration: Mean vs. Median Imputation with Outliers
incomes_sample = np.array([52000.0, 54000.0, 50000.0, 58000.0, 62000.0, 
                           49000.0, 55000.0, 53000.0, 57000.0, 5_000_000.0])

mean_val = np.mean(incomes_sample)
median_val = np.median(incomes_sample)

print("=" * 70)
print("EXPERIMENT: SENSITIVITY OF IMPUTATION METRICS TO AN EXTREME OUTLIER")
print("=" * 70)
print(f"Sample Incomes ($)   : {incomes_sample[:9]} + [5,000,000.0]")
print(f"Calculated Mean      : ${mean_val:,.2f}  <-- PULLED BY OUTLIER! (Unrealistic for typical applicant)")
print(f"Calculated Median    : ${median_val:,.2f}  <-- ROBUST! Accurately represents the central tendency")
print("-" * 70)
print(f"Discrepancy (Mean - Median) : ${mean_val - median_val:,.2f}")
print("Conclusion: On skewed economic features (Income, Wealth, Home Value),")
print("            always prioritize MEDIAN over MEAN imputation.")
print("=" * 70)
"""))

    # Section 21: Simple Imputation
    cells.append(('markdown', """## 21. Simple Imputation with scikit-learn `SimpleImputer`

`sklearn.impute.SimpleImputer` provides a production-grade, stateful transformer for replacing missing values.

### Key Operational Rules:
1. `strategy='median'`: Replaces missing entries with the median computed during `fit()`.
2. `strategy='mean'`: Replaces missing entries with the arithmetic mean computed during `fit()`.
3. `strategy='most_frequent'`: Replaces missing entries with the statistical mode (works on strings and numbers).
4. `imputer.statistics_`: Contains the exact values learned during `fit()`.
"""))

    # Code cell: SimpleImputer demo
    cells.append(('code', """# Demonstrating SimpleImputer on Numerical and Categorical Features
num_impute_demo = pd.DataFrame({
    'age': [25.0, 30.0, np.nan, 45.0, 50.0],
    'income': [50000.0, np.nan, 75000.0, 120000.0, 2000000.0]
})

cat_impute_demo = pd.DataFrame({
    'housing_type': ['Rented', 'Mortgaged', np.nan, 'Rented', 'Rented']
})

# Instantiate imputers
num_imputer = SimpleImputer(strategy='median')
cat_imputer = SimpleImputer(strategy='most_frequent')

# Fit on training data
num_imputer.fit(num_impute_demo)
cat_imputer.fit(cat_impute_demo)

print("LEARNED IMPUTATION STATISTICS:")
print(f"  * Numerical Medians   (age, income) : {num_imputer.statistics_}")
print(f"  * Categorical Mode    (housing)     : {cat_imputer.statistics_}")

# Transform
num_imputed_arr = num_imputer.transform(num_impute_demo)
cat_imputed_arr = cat_imputer.transform(cat_impute_demo)

print("\\nTransformed Numerical Data (No NaNs):")
display(pd.DataFrame(num_imputed_arr, columns=num_impute_demo.columns))

print("\\nTransformed Categorical Data (No NaNs):")
display(pd.DataFrame(cat_imputed_arr, columns=cat_impute_demo.columns))
"""))

    # Section 22: Constant Imputation
    cells.append(('markdown', """## 22. Constant Imputation: Preserving the "Missingness" Category

In credit risk, insurance, and medical diagnostics, an omitted field often carries predictive signal. For instance, if an applicant does not report a housing type, they may be transient or unbanked.

Using `SimpleImputer(strategy='constant', fill_value='Missing')` explicitly recodes `NaN` into an explicit string level: `'Missing'`. When later one-hot encoded, this yields a dedicated indicator column: `housing_type_Missing`.
"""))

    # Code cell: Constant Imputation Demo
    cells.append(('code', """# Constant Imputation with fill_value='Missing'
const_imputer = SimpleImputer(strategy='constant', fill_value='Missing')
const_imputed_arr = const_imputer.fit_transform(cat_impute_demo)

print("Constant Imputation Output (NaN replaced with literal 'Missing'):")
display(pd.DataFrame(const_imputed_arr, columns=cat_impute_demo.columns))
"""))

    # Section 23: Missingness Indicators
    cells.append(('markdown', """## 23. Missingness Indicators (`add_indicator=True`)

What if a numerical value is missing *not at random* (MNAR)?
For example, wealthy individuals or cash-economy workers may be far more likely to leave the `income` question blank.

If we simply impute the median \\$65,000, the model learns that the applicant earns \\$65,000 and completely forgets that the applicant withheld their income!

### The Solution: Missingness Indicators
A **Missingness Indicator** creates an auxiliary binary feature:
$$\\text{income\\_missing} = \\begin{cases} 1 & \\text{if raw income was NaN} \\\\ 0 & \\text{if raw income was observed} \\end{cases}$$

Scikit-learn provides this natively via `SimpleImputer(strategy='median', add_indicator=True)`.
"""))

    # Code cell: MissingIndicator demo
    cells.append(('code', """# Demonstrating add_indicator=True on Numerical Data
imputer_with_indicator = SimpleImputer(strategy='median', add_indicator=True)

raw_with_nans = np.array([
    [25.0, 50000.0],
    [32.0, np.nan],       # Income missing
    [np.nan, 85000.0],    # Age missing
    [45.0, 110000.0]
])

imputed_augmented = imputer_with_indicator.fit_transform(raw_with_nans)

# Get feature names including indicator flags
indicator_cols = ['age_imputed', 'income_imputed', 'age_was_missing', 'income_was_missing']
df_augmented = pd.DataFrame(imputed_augmented, columns=indicator_cols)

print("AUGMENTED MATRIX WITH MISSINGNESS INDICATORS:")
display(df_augmented)
"""))

    # Section 24: Categorical Inconsistency
    cells.append(('markdown', """## 24. Resolving Categorical Inconsistencies Before Encoding

In production relational databases, categorical data is frequently polluted by trailing spaces, mixed casing, and typographical variations:
```text
['Male', 'male', ' MALE ', 'm', 'Female', 'female', ' FEMALE']
```

If passed directly into `OneHotEncoder`, the encoder treats `'Male'`, `'male'`, and `' MALE '` as three completely unrelated orthogonal dimensions!

### Categorical Normalization Rules:
1. Strip leading and trailing whitespace: `.str.strip()`
2. Standardize casing to Title Case or Lower Case: `.str.title()` or `.str.lower()`
3. Map non-standard abbreviations via a dictionary mapping.
"""))

    # Code cell: Inconsistency demo
    cells.append(('code', """# Demonstrating Categorical Inconsistency and Normalization
raw_gender_series = pd.Series(['Male', 'male', ' MALE ', 'm', 'Female', 'female', ' FEMALE '])

print("Raw Unique Categories (Notice the severe fragmentation!):")
print(raw_gender_series.value_counts())

def clean_categorical_series(series, abbreviation_map=None):
    \"\"\"Standardizes whitespace, casing, and abbreviations for categorical text.\"\"\"
    cleaned = series.astype(str).str.strip().str.title()
    if abbreviation_map:
        cleaned = cleaned.replace(abbreviation_map)
    return cleaned

normalized_gender = clean_categorical_series(raw_gender_series, abbreviation_map={'M': 'Male', 'F': 'Female'})
print("\\nNormalized Unique Categories:")
print(normalized_gender.value_counts())
"""))

    # Section 25: Ordinal vs Nominal Variables
    cells.append(('markdown', """## 25. Ordinal vs. Nominal Variables

Categorical variables fall into two fundamentally distinct mathematical regimes:

```text
                           CATEGORICAL VARIABLE TAXONOMY
                                         │
         ┌───────────────────────────────┴───────────────────────────────┐
         ▼                                                               ▼
     [NOMINAL]                                                       [ORDINAL]
No intrinsic hierarchy or ordering.                             Strict natural hierarchy / rank order.
• City: ['Lahore', 'Karachi', 'Islamabad']                      • Education: High School < Bachelor < Master < PhD
• Employment: ['Salaried', 'Self-Employed']                     • Credit Rating: Poor < Fair < Good < Excellent
• Channel: ['Web', 'Mobile', 'Branch']                          • Risk Grade: Grade A < Grade B < Grade C
         │                                                               │
    [ENCODING]                                                      [ENCODING]
One-Hot Encoding (OneHotEncoder)                                Ordinal Encoding (OrdinalEncoder)
Creates orthogonal dummy binary flags:                          Maps to monotonic integer ranks:
City_Lahore, City_Karachi, City_Islamabad                       [1, 2, 3, 4] preserving distance relations.
```

### The Fatal Danger of Label Encoding Nominal Variables
If you encode `['Karachi', 'Lahore', 'Islamabad']` as `[0, 1, 2]`, a linear or neural model will assume:
$$\\text{Islamabad (2)} = 2 \\times \\text{Lahore (1)}$$
$$\\text{Islamabad (2)} - \\text{Lahore (1)} = \\text{Lahore (1)} - \\text{Karachi (0)}$$
This introduces false mathematical distances and geometry that severely biases linear decision boundaries!
"""))

    # Section 26: One-Hot Encoding
    cells.append(('markdown', """## 26. One-Hot Encoding with `OneHotEncoder`

`sklearn.preprocessing.OneHotEncoder` converts nominal categories into orthogonal binary basis vectors.

### Key Parameters for Robust Production Use:
* `handle_unknown='ignore'`: **Mandatory for production systems**. If a previously unseen category appears during inference, the encoder encodes all dummy columns as $0$ rather than crashing with an unhandled exception.
* `sparse_output=False`: Returns a standard NumPy 2D array instead of a SciPy CSR sparse matrix (ideal for small to medium feature counts).
* `drop=None` or `drop='first'`: Dropping the first dummy column prevents multicollinearity (the "dummy variable trap") in unregularized ordinary least squares (OLS) linear regression. For regularized models (L1/L2 Ridge/Lasso, Tree Ensembles), keep all levels (`drop=None`).
"""))

    # Code cell: OneHotEncoder demo
    cells.append(('code', """# Demonstrating OneHotEncoder on Nominal Features
cities_train = pd.DataFrame({'city': ['Karachi', 'Lahore', 'Islamabad', 'Karachi']})

ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ohe.fit(cities_train)

encoded_cities = ohe.transform(cities_train)
encoded_cols = ohe.get_feature_names_out(['city'])

print("ONE-HOT ENCODED TRAINING CITIES:")
display(pd.DataFrame(encoded_cities, columns=encoded_cols))
"""))

    # Section 27: Handle Unknown Categories
    cells.append(('markdown', """## 27. Handling Unknown Categories in Holdout / Production Data

What happens when an applicant applies from a city that was never present in the historical training dataset (e.g., `'Peshawar'`)?

### Scenario A: `handle_unknown='error'` (Default in older scikit-learn)
The pipeline crashes violently in production with:
`ValueError: Found unknown categories ['Peshawar'] in column 0 during transform`

### Scenario B: `handle_unknown='ignore'`
The encoder gracefully outputs all zeros $[0.0, 0.0, 0.0]$ for the city dummy columns, allowing the model to score the applicant based on their remaining financial features (income, credit score, debt ratio) without failure.
"""))

    # Code cell: Unknown Category Demo
    cells.append(('code', """# Demonstrating Unknown Category Handling
# Training set contains only 3 cities
X_train_city = pd.DataFrame({'city': ['Karachi', 'Lahore', 'Islamabad']})

# Test set contains a brand new city: 'Peshawar'
X_test_unseen = pd.DataFrame({'city': ['Lahore', 'Peshawar', 'Karachi']})

# Safe production encoder
safe_ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
safe_ohe.fit(X_train_city)

transformed_test_city = safe_ohe.transform(X_test_unseen)
df_test_encoded = pd.DataFrame(transformed_test_city, columns=safe_ohe.get_feature_names_out(['city']))
df_test_encoded.insert(0, 'raw_city', X_test_unseen['city'])

print("HANDLING UNSEEN CATEGORY ('Peshawar') WITH handle_unknown='ignore':")
print("Notice how 'Peshawar' receives 0.0 across all known columns without raising an error:")
display(df_test_encoded)
"""))

    # Section 28: Ordinal Encoding
    cells.append(('markdown', """## 28. Ordinal Encoding with Explicit Hierarchy

When a variable has an unambiguous natural progression (such as education level: High School < Bachelor < Master < PhD), `OrdinalEncoder` preserves this monotonic ordering.

### Critical Requirement:
You must explicitly supply the ordering hierarchy via the `categories` parameter. If you allow `OrdinalEncoder` to auto-detect categories, it sorts them alphabetically (`['Bachelor', 'High School', 'Master', 'PhD']`), corrupting the true academic order!
"""))

    # Code cell: OrdinalEncoder demo
    cells.append(('code', """# Demonstrating Explicit Ordinal Encoding
education_data = pd.DataFrame({
    'education': ['High School', 'PhD', 'Bachelor', 'Master', 'Bachelor']
})

# Explicit hierarchy from lowest to highest
education_hierarchy = [['High School', 'Bachelor', 'Master', 'PhD']]

ord_encoder = OrdinalEncoder(categories=education_hierarchy)
encoded_education = ord_encoder.fit_transform(education_data)

df_ord_result = pd.DataFrame({
    'raw_education': education_data['education'],
    'ordinal_rank': encoded_education.flatten()
})

print("EXPLICIT ORDINAL ENCODING (Preserving Academic Progression):")
display(df_ord_result)
"""))

    # Section 29: Binary Variables
    cells.append(('markdown', """## 29. Binary Variables: Do They Need Encoding?

Consider `has_previous_default`:
* Observed values: `0` (No previous default) and `1` (Has previous default).
* Mathematical type: Boolean indicator / Bernoulli trial.

### Professional Rule:
Binary features that are already formatted as numeric integers `0` and `1` are **already model-ready**.
* They do **not** require one-hot encoding (which would redundantly split 1 feature into 2 collinear columns: `default_0` and `default_1`).
* They do **not** require standardization (subtracting the mean and dividing by standard deviation destroys the intuitive probability interpretation without providing any optimization benefit).
* They simply pass through the pipeline intact, or undergo mode imputation if nulls exist.
"""))

    return cells
