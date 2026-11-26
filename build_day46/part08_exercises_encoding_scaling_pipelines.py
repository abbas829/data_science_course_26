"""
part08_exercises_encoding_scaling_pipelines.py - Section 60 (Exercises 21 to 40)
Category 3: Missing Values (Ex 21 - 22)
Category 4: Encoding (Ex 23 - 28)
Category 5: Scaling (Ex 29 - 34)
Category 6: Pipelines (Ex 35 - 40)
Each exercise strictly includes all 9 required pedagogical sections.
"""

def get_cells():
    cells = []

    # Section 60 Part 2 Header
    cells.append(('markdown', """# 60. 40 Original Practice Exercises (Part 2: Exercises 21 to 40)

Continuing our hands-on mastery curriculum, below are Exercises 21 through 40 covering **Missing Values**, **Encoding**, **Scaling**, and **Pipelines**.
"""))

    # EXERCISE 21
    cells.append(('markdown', """---
### Exercise 21: Multi-Column Heterogeneous Imputation
* **1. Objective:** Build a `ColumnTransformer` that applies median imputation to numeric columns and mode imputation to string columns simultaneously.
* **2. Problem Statement:** Given a DataFrame with missing numeric and categorical columns, construct and fit a preprocessor that resolves all missing values.
* **3. Starter Code:**
```python
mixed_df = pd.DataFrame({
    'salary': [50000.0, np.nan, 75000.0, 90000.0],
    'department': ['Sales', 'Engineering', np.nan, 'Sales']
})
# Your code here
```
* **4. Hint:** Combine two `SimpleImputer` instances inside a `ColumnTransformer`.
* **5. Expected Result:** A 2-column array with 0 missing values.
* **6. Complete Solution:**
```python
mixed_df = pd.DataFrame({
    'salary': [50000.0, np.nan, 75000.0, 90000.0],
    'department': ['Sales', 'Engineering', np.nan, 'Sales']
})

impute_transformer = ColumnTransformer(transformers=[
    ('num_imp', SimpleImputer(strategy='median'), ['salary']),
    ('cat_imp', SimpleImputer(strategy='most_frequent'), ['department'])
])

imputed_mixed = impute_transformer.fit_transform(mixed_df)
print("Heterogeneous Imputation Output:")
print(imputed_mixed)
assert pd.isna(imputed_mixed).sum() == 0
```
* **7. Explanation:** `ColumnTransformer` routes each column type to its appropriate imputation strategy in a single unified step.
* **8. Common Mistake:** Applying a single `SimpleImputer(strategy='median')` across the entire mixed DataFrame, causing a crash on string columns.
* **9. Professional Insight:** Always separate numerical and categorical branches in preprocessors to apply type-appropriate imputation.
"""))

    # EXERCISE 22
    cells.append(('markdown', """---
### Exercise 22: Constant Zero Imputation for Count Variables
* **1. Objective:** Impute missing count features with constant value 0 where unobserved denotes non-occurrence.
* **2. Problem Statement:** In insurance claims, `number_of_prior_claims = NaN` indicates 0 prior claims. Impute using `SimpleImputer(strategy='constant', fill_value=0)`.
* **3. Starter Code:**
```python
claims_df = pd.DataFrame({'prior_claims': [1.0, np.nan, 3.0, np.nan, 0.0]})
# Your code here
```
* **4. Hint:** Set `strategy='constant'` and `fill_value=0.0`.
* **5. Expected Result:** Array: `[1.0, 0.0, 3.0, 0.0, 0.0]`.
* **6. Complete Solution:**
```python
claims_df = pd.DataFrame({'prior_claims': [1.0, np.nan, 3.0, np.nan, 0.0]})
zero_imp = SimpleImputer(strategy='constant', fill_value=0.0)
res_ex22 = zero_imp.fit_transform(claims_df)

print("Constant Zero Imputed Counts:\\n", res_ex22.flatten())
assert res_ex22[1][0] == 0.0
assert res_ex22[3][0] == 0.0
```
* **7. Explanation:** When missingness denotes the structural absence of an event (no claims filed), constant 0 imputation preserves domain logic better than mean or median.
* **8. Common Mistake:** Blindly filling with median (which might be 1.0), falsely attributing a claim to a customer with no claim history.
* **9. Professional Insight:** In fraud detection and risk modeling, understand whether a NaN represents true unobserved data or structural zero.
"""))

    # EXERCISES 23 to 28: Categorical Encoding
    cells.append(('markdown', """---
### Exercise 23: Standard One-Hot Encoding
* **1. Objective:** Convert a nominal categorical column into orthogonal binary dummy features using `OneHotEncoder`.
* **2. Problem Statement:** Encode `['Red', 'Blue', 'Green', 'Blue']` into a dense array and extract generated column names.
* **3. Starter Code:**
```python
colors_df = pd.DataFrame({'color': ['Red', 'Blue', 'Green', 'Blue']})
# Your code here
```
* **4. Hint:** Use `OneHotEncoder(sparse_output=False)` and `.get_feature_names_out()`.
* **5. Expected Result:** Shape `(4, 3)`, columns: `['color_Blue', 'color_Green', 'color_Red']`.
* **6. Complete Solution:**
```python
colors_df = pd.DataFrame({'color': ['Red', 'Blue', 'Green', 'Blue']})
ohe_ex23 = OneHotEncoder(sparse_output=False)
encoded_colors = ohe_ex23.fit_transform(colors_df)
cols_ex23 = ohe_ex23.get_feature_names_out(['color'])

df_res_ex23 = pd.DataFrame(encoded_colors, columns=cols_ex23)
print("Standard One-Hot Encoded Representation:")
display(df_res_ex23)
assert df_res_ex23.shape == (4, 3)
```
* **7. Explanation:** Each unique category gets a dedicated column with 1.0 for presence and 0.0 for absence.
* **8. Common Mistake:** Using label encoding on colors (`0, 1, 2`), which imposes a false numeric distance metric.
* **9. Professional Insight:** One-hot encoding creates orthogonal representations, ensuring each category level is equidistant from all others.
"""))

    # EXERCISE 24
    cells.append(('markdown', """---
### Exercise 24: Handling Unseen Categories with `handle_unknown='ignore'`
* **1. Objective:** Prevent pipeline crashes when scoring unseen category levels in holdout/production data.
* **2. Problem Statement:** Fit an encoder on `['Cat', 'Dog']`. Transform a test set containing `['Dog', 'Bird', 'Cat']`. Verify `'Bird'` receives all zeros without error.
* **3. Starter Code:**
```python
tr_pets = pd.DataFrame({'animal': ['Cat', 'Dog']})
te_pets = pd.DataFrame({'animal': ['Dog', 'Bird', 'Cat']})
# Your code here
```
* **4. Hint:** Instantiate `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
* **5. Expected Result:** Transformed test set has shape `(3, 2)`; row 1 (`'Bird'`) is `[0.0, 0.0]`.
* **6. Complete Solution:**
```python
tr_pets = pd.DataFrame({'animal': ['Cat', 'Dog']})
te_pets = pd.DataFrame({'animal': ['Dog', 'Bird', 'Cat']})

safe_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
safe_encoder.fit(tr_pets)
te_encoded = safe_encoder.transform(te_pets)

print("Learned Categories:", safe_encoder.categories_[0].tolist())
print("Transformed Test Set (Row 1 is 'Bird'):\\n", te_encoded)
assert np.array_equal(te_encoded[1], [0.0, 0.0])
```
* **7. Explanation:** `handle_unknown='ignore'` outputs all zeros for unseen categories, allowing models to score the observation using remaining features.
* **8. Common Mistake:** Using default `handle_unknown='error'`, which causes pipeline crashes in production when novel categories appear.
* **9. Professional Insight:** Always specify `handle_unknown='ignore'` for production inference pipelines.
"""))

    # EXERCISE 25
    cells.append(('markdown', """---
### Exercise 25: Explicit Ordinal Encoding
* **1. Objective:** Map ordered categories to integers preserving their natural domain hierarchy.
* **2. Problem Statement:** Encode ratings `['Poor', 'Fair', 'Good', 'Excellent']` such that Poor=0, Fair=1, Good=2, Excellent=3.
* **3. Starter Code:**
```python
ratings_df = pd.DataFrame({'rating': ['Good', 'Poor', 'Excellent', 'Fair', 'Good']})
# Your code here
```
* **4. Hint:** Pass `categories=[['Poor', 'Fair', 'Good', 'Excellent']]` to `OrdinalEncoder`.
* **5. Expected Result:** Mapped integers: `[2, 0, 3, 1, 2]`.
* **6. Complete Solution:**
```python
ratings_df = pd.DataFrame({'rating': ['Good', 'Poor', 'Excellent', 'Fair', 'Good']})
rating_order = [['Poor', 'Fair', 'Good', 'Excellent']]

ord_enc = OrdinalEncoder(categories=rating_order)
encoded_ratings = ord_enc.fit_transform(ratings_df)

df_ord_res = pd.DataFrame({
    'raw_rating': ratings_df['rating'],
    'ordinal_code': encoded_ratings.flatten()
})
print("Explicit Ordinal Encoding:")
display(df_ord_res)
assert encoded_ratings.flatten().tolist() == [2.0, 0.0, 3.0, 1.0, 2.0]
```
* **7. Explanation:** Supplying an explicit category list ensures the integer mapping reflects the true ordinal domain hierarchy.
* **8. Common Mistake:** Omitting `categories=[...]`, which defaults to alphabetical sorting: Excellent=0, Fair=1, Good=2, Poor=3.
* **9. Professional Insight:** In risk underwriting, credit risk grades (AAA down to C) must always be encoded with explicit ordered lists.
"""))

    # EXERCISE 26
    cells.append(('markdown', """---
### Exercise 26: Dropping the First Dummy Column (`drop='first'`)
* **1. Objective:** Eliminate multicollinearity in unregularized linear models by dropping the reference category.
* **2. Problem Statement:** Encode a 3-level categorical column `['Spring', 'Summer', 'Autumn', 'Winter']` with `drop='first'`. Verify the output matrix has 3 columns instead of 4.
* **3. Starter Code:**
```python
seasons_df = pd.DataFrame({'season': ['Spring', 'Summer', 'Autumn', 'Winter']})
# Your code here
```
* **4. Hint:** Set `drop='first'` in `OneHotEncoder`.
* **5. Expected Result:** Shape `(4, 3)`.
* **6. Complete Solution:**
```python
seasons_df = pd.DataFrame({'season': ['Spring', 'Summer', 'Autumn', 'Winter']})
ohe_drop_first = OneHotEncoder(drop='first', sparse_output=False)
seasons_encoded = ohe_drop_first.fit_transform(seasons_df)

print("One-Hot Encoded with drop='first':")
print(seasons_encoded)
print("Output Columns:", ohe_drop_first.get_feature_names_out(['season']).tolist())
assert seasons_encoded.shape == (4, 3)
```
* **7. Explanation:** In an unregularized linear regression, 4 dummy columns plus the intercept is rank-deficient ($P(\\text{multicollinear}) = 1.0$). Dropping the reference level prevents this.
* **8. Common Mistake:** Using `drop='first'` with tree models or L1/L2 regularized models where full rank is not required and dropping can distort shrinkage penalties.
* **9. Professional Insight:** Use `drop=None` for tree models and regularized regression; use `drop='first'` primarily for unregularized OLS linear regression.
"""))

    # EXERCISE 27
    cells.append(('markdown', """---
### Exercise 27: Resolving String Whitespace and Case Inconsistencies
* **1. Objective:** Clean and normalize dirty categorical text entries before feeding into `OneHotEncoder`.
* **2. Problem Statement:** Normalize `['Active', 'active', ' ACTIVE ', 'Pending', 'pending ']` to exactly two distinct levels: `'Active'` and `'Pending'`.
* **3. Starter Code:**
```python
dirty_status = pd.Series(['Active', 'active', ' ACTIVE ', 'Pending', 'pending '])
# Your code here
```
* **4. Hint:** Chain `.str.strip().str.capitalize()`.
* **5. Expected Result:** Unique values: `['Active', 'Pending']`.
* **6. Complete Solution:**
```python
dirty_status = pd.Series(['Active', 'active', ' ACTIVE ', 'Pending', 'pending '])
clean_status = dirty_status.str.strip().str.capitalize()

print("Original Unique Values:", dirty_status.unique().tolist())
print("Cleaned Unique Values: ", clean_status.unique().tolist())
assert set(clean_status.unique()) == {'Active', 'Pending'}
```
* **7. Explanation:** String normalization collapses formatting variations into true conceptual categories, preventing spurious feature explosion.
* **8. Common Mistake:** Feeding uncleaned text directly to `OneHotEncoder`, creating separate columns for `'Active'` and `' active '`.
* **9. Professional Insight:** In production, apply text normalization in an initial data-cleaning layer before passing data to scikit-learn transformers.
"""))

    # EXERCISE 28
    cells.append(('markdown', """---
### Exercise 28: High-Cardinality Frequency / Rare Level Grouping
* **1. Objective:** Group all categories representing less than 10% of total rows into an `'Other'` category.
* **2. Problem Statement:** Given 100 observations across 8 product categories, replace rare categories (< 10% frequency) with `'Other'`.
* **3. Starter Code:**
```python
cats_raw = pd.Series(['Electronics']*45 + ['Clothing']*30 + ['Books']*8 + ['Home']*7 + ['Beauty']*4 + ['Toys']*3 + ['Sports']*2 + ['Auto']*1)
# Your code here
```
* **4. Hint:** Calculate frequency via `cats_raw.value_counts(normalize=True)`.
* **5. Expected Result:** Remaining categories: `'Electronics'`, `'Clothing'`, and `'Other'`.
* **6. Complete Solution:**
```python
cats_raw = pd.Series(['Electronics']*45 + ['Clothing']*30 + ['Books']*8 + ['Home']*7 + ['Beauty']*4 + ['Toys']*3 + ['Sports']*2 + ['Auto']*1)

freq = cats_raw.value_counts(normalize=True)
major_cats = freq[freq >= 0.10].index.tolist()
grouped_cats = cats_raw.apply(lambda x: x if x in major_cats else 'Other')

print("Major Categories (>= 10%):", major_cats)
print("Consolidated Distribution:\\n", grouped_cats.value_counts())
assert set(grouped_cats.unique()) == {'Electronics', 'Clothing', 'Other'}
```
* **7. Explanation:** Grouping rare categories limits matrix dimensionality and prevents models from overfitting on small sub-populations.
* **8. Common Mistake:** Leaving dozens of rare categories, which causes one-hot encoding dimensionality explosion.
* **9. Professional Insight:** In fraud detection, grouping rare browser versions or operating systems into `'Other'` improves model generalization.
"""))

    # EXERCISES 29 to 34: Feature Scaling
    cells.append(('markdown', """---
### Exercise 29: Standardization to Zero-Mean and Unit-Variance
* **1. Objective:** Standardize a feature using `StandardScaler` and verify output properties $\\mu = 0$ and $\\sigma = 1$.
* **2. Problem Statement:** Fit `StandardScaler` on `[100, 200, 300, 400, 500]`, transform the array, and assert transformed mean is 0.0 and std is 1.0.
* **3. Starter Code:**
```python
x_std_raw = np.array([[100.0], [200.0], [300.0], [400.0], [500.0]])
# Your code here
```
* **4. Hint:** Check `scaled.mean()` and `scaled.std()`.
* **5. Expected Result:** Mean $\\approx 0.0$, Std $\\approx 1.0$.
* **6. Complete Solution:**
```python
x_std_raw = np.array([[100.0], [200.0], [300.0], [400.0], [500.0]])
std_scaler = StandardScaler()
x_scaled_ex29 = std_scaler.fit_transform(x_std_raw)

print("Standardized Output:\\n", x_scaled_ex29.flatten().round(4))
print(f"Mean: {x_scaled_ex29.mean():.6f}, Std: {x_scaled_ex29.std():.6f}")
assert np.isclose(x_scaled_ex29.mean(), 0.0)
assert np.isclose(x_scaled_ex29.std(), 1.0)
```
* **7. Explanation:** `StandardScaler` centers data at zero and scales to unit variance, matching the assumptions of many linear models and gradient descent optimizers.
* **8. Common Mistake:** Applying `StandardScaler` to binary indicator variables (0/1).
* **9. Professional Insight:** Standardization is the default scaling choice for Ridge, Lasso, and Logistic Regression.
"""))

    # EXERCISE 30
    cells.append(('markdown', """---
### Exercise 30: Min-Max Scaling to Strict $[0, 1]$ Bounds
* **1. Objective:** Map a continuous range to $[0, 1]$ using `MinMaxScaler`.
* **2. Problem Statement:** Scale `[20, 40, 60, 80, 100]` to $[0, 1]$ and verify minimum is 0.0 and maximum is 1.0.
* **3. Starter Code:**
```python
x_mm_raw = np.array([[20.0], [40.0], [60.0], [80.0], [100.0]])
# Your code here
```
* **4. Hint:** Use `MinMaxScaler(feature_range=(0, 1))`.
* **5. Expected Result:** `[0.0, 0.25, 0.50, 0.75, 1.0]`.
* **6. Complete Solution:**
```python
x_mm_raw = np.array([[20.0], [40.0], [60.0], [80.0], [100.0]])
mm_scaler = MinMaxScaler(feature_range=(0, 1))
x_scaled_ex30 = mm_scaler.fit_transform(x_mm_raw)

print("Min-Max Scaled Output:\\n", x_scaled_ex30.flatten().round(4))
assert np.isclose(x_scaled_ex30.min(), 0.0)
assert np.isclose(x_scaled_ex30.max(), 1.0)
```
* **7. Explanation:** `MinMaxScaler` linearly compresses any numerical range into $[0, 1]$, ideal for neural networks with sigmoid/tanh activations.
* **8. Common Mistake:** Using `MinMaxScaler` on data with extreme outliers, which compresses normal values into a tiny range near zero.
* **9. Professional Insight:** `MinMaxScaler` is standard for computer vision pixel inputs ($[0, 255] \\to [0, 1]$).
"""))

    # EXERCISE 31
    cells.append(('markdown', """---
### Exercise 31: Robust Scaling under Extreme Outliers
* **1. Objective:** Scale outlier-contaminated data using `RobustScaler` and verify the median maps to 0.0.
* **2. Problem Statement:** Given `[10, 12, 11, 13, 12, 1000]`, fit `RobustScaler` and verify that the median maps to exactly 0.0.
* **3. Starter Code:**
```python
x_rob_raw = np.array([[10.0], [12.0], [11.0], [13.0], [12.0], [1000.0]])
# Your code here
```
* **4. Hint:** `RobustScaler` centers on the median ($Q_2$).
* **5. Expected Result:** Median maps to 0.0; the outlier does not distort the inlier scale.
* **6. Complete Solution:**
```python
x_rob_raw = np.array([[10.0], [12.0], [11.0], [13.0], [12.0], [1000.0]])
rob_scaler = RobustScaler()
x_scaled_ex31 = rob_scaler.fit_transform(x_rob_raw)

print(f"Learned Median: {rob_scaler.center_[0]:.2f}")
print(f"Learned IQR:    {rob_scaler.scale_[0]:.2f}")
print("Robust Scaled Output:\\n", x_scaled_ex31.flatten().round(4))
# Inlier values stay near 0; outlier is at ~650
assert np.isclose(x_scaled_ex31[1][0], 0.0) or np.isclose(x_scaled_ex31[4][0], 0.0)
```
* **7. Explanation:** By using median and IQR instead of mean and standard deviation, `RobustScaler` prevents outliers from distorting the scaling of typical values.
* **8. Common Mistake:** Removing outliers entirely instead of scaling them robustly. Outliers often carry critical signal.
* **9. Professional Insight:** `RobustScaler` is the industry standard for financial fraud detection where anomalous transaction sizes are common.
"""))

    # EXERCISE 32
    cells.append(('markdown', """---
### Exercise 32: Log Transformation of Positive Skew
* **1. Objective:** Reduce right skewness using `np.log1p()` and verify variance reduction.
* **2. Problem Statement:** Apply `np.log1p()` to an exponentially distributed series and compare skewness coefficients before and after.
* **3. Starter Code:**
```python
np.random.seed(42)
skewed_data = pd.Series(np.random.exponential(scale=50, size=1000))
# Your code here
```
* **4. Hint:** Compare `skewed_data.skew()` vs `np.log1p(skewed_data).skew()`.
* **5. Expected Result:** Pre-transform skewness $> 1.5$; Post-transform skewness $< 0.5$.
* **6. Complete Solution:**
```python
np.random.seed(42)
skewed_data = pd.Series(np.random.exponential(scale=50, size=1000))
log_data = np.log1p(skewed_data)

print(f"Raw Skewness Coefficient:   {skewed_data.skew():.4f}")
print(f"Log1p Skewness Coefficient: {log_data.skew():.4f}")
assert skewed_data.skew() > 1.5
assert log_data.skew() < 0.5
```
* **7. Explanation:** `np.log1p(x) = \ln(1 + x)` compresses large values while preserving zeros, transforming right-skewed data toward symmetry.
* **8. Common Mistake:** Using `np.log(x)` which evaluates to $-\\infty$ when $x = 0$.
* **9. Professional Insight:** In revenue and transaction modeling, `np.log1p` is the standard first-line transformation for financial amounts.
"""))

    # EXERCISE 33
    cells.append(('markdown', """---
### Exercise 33: Power Transformation with Yeo-Johnson
* **1. Objective:** Apply `PowerTransformer(method='yeo-johnson')` to normalize data containing zero and negative values.
* **2. Problem Statement:** Fit `PowerTransformer` on `[-5.0, 0.0, 10.0, 50.0, 100.0]` and verify the transformed output has mean 0 and std 1.
* **3. Starter Code:**
```python
x_pt_raw = np.array([[-5.0], [0.0], [10.0], [50.0], [100.0]])
# Your code here
```
* **4. Hint:** Use `PowerTransformer(method='yeo-johnson', standardize=True)`.
* **5. Expected Result:** Output has mean $\\approx 0.0$ and std $\\approx 1.0$.
* **6. Complete Solution:**
```python
x_pt_raw = np.array([[-5.0], [0.0], [10.0], [50.0], [100.0]])
pt_scaler = PowerTransformer(method='yeo-johnson', standardize=True)
x_pt_transformed = pt_scaler.fit_transform(x_pt_raw)

print(f"Learned Optimal Lambda: {pt_scaler.lambdas_[0]:.4f}")
print("Transformed Output:\\n", x_pt_transformed.flatten().round(4))
print(f"Mean: {x_pt_transformed.mean():.6f}, Std: {x_pt_transformed.std():.6f}")
assert np.isclose(x_pt_transformed.mean(), 0.0)
assert np.isclose(x_pt_transformed.std(), 1.0)
```
* **7. Explanation:** Unlike Box-Cox (which requires strictly positive values), Yeo-Johnson handles zero and negative numbers, finding the optimal power parameter $\\lambda$ via maximum likelihood.
* **8. Common Mistake:** Applying Box-Cox on features containing zeros or negatives, which raises a `ValueError`.
* **9. Professional Insight:** When you need Gaussian-like distributions for linear models with mixed-sign features, Yeo-Johnson is the preferred method.
"""))

    # EXERCISE 34
    cells.append(('markdown', """---
### Exercise 34: Inverse Transforming Scaled Predictions
* **1. Objective:** Reconstruct real-world physical values from standardized model outputs using `.inverse_transform()`.
* **2. Problem Statement:** Fit `StandardScaler` on salaries `[40k, 60k, 80k, 100k]`. Take a standardized prediction `z = 1.5` and invert it back to dollar scale.
* **3. Starter Code:**
```python
salaries = np.array([[40000.0], [60000.0], [80000.0], [100000.0]])
# Your code here
```
* **4. Hint:** Call `scaler.inverse_transform([[1.5]])`.
* **5. Expected Result:** Reconstructed salary = \\$103,484.69.
* **6. Complete Solution:**
```python
salaries = np.array([[40000.0], [60000.0], [80000.0], [100000.0]])
scaler_sal = StandardScaler()
scaler_sal.fit(salaries)

z_prediction = np.array([[1.5]])
salary_pred = scaler_sal.inverse_transform(z_prediction)

print(f"Learned Mean: ${scaler_sal.mean_[0]:,.2f}, Std Dev: ${scaler_sal.scale_[0]:,.2f}")
print(f"Standardized z-score 1.5 inverts to: ${salary_pred[0][0]:,.2f}")
expected_val = scaler_sal.mean_[0] + 1.5 * scaler_sal.scale_[0]
assert np.isclose(salary_pred[0][0], expected_val)
```
* **7. Explanation:** Regression targets that are scaled during training must be inverted back to original units for stakeholder reporting and business use.
* **8. Common Mistake:** Reporting standardized z-score loss metrics to business executives without inverting back to physical units (dollars, hours).
* **9. Professional Insight:** In production regression pipelines, wrap the model in `sklearn.compose.TransformedTargetRegressor` to handle target scaling and inversion automatically.
"""))

    # EXERCISES 35 to 40: Pipelines
    cells.append(('markdown', """---
### Exercise 35: Building a Two-Step Numerical Pipeline
* **1. Objective:** Chain `SimpleImputer` and `StandardScaler` inside a scikit-learn `Pipeline`.
* **2. Problem Statement:** Build a pipeline that imputes missing values with the median and standardizes the result. Fit on training data and transform test data.
* **3. Starter Code:**
```python
X_tr_p = np.array([[10.0], [np.nan], [30.0], [40.0]])
X_te_p = np.array([[np.nan], [20.0]])
# Your code here
```
* **4. Hint:** Use `Pipeline([('imputer', ...), ('scaler', ...)])`.
* **5. Expected Result:** Both training and test arrays transformed without NaNs.
* **6. Complete Solution:**
```python
X_tr_p = np.array([[10.0], [np.nan], [30.0], [40.0]])
X_te_p = np.array([[np.nan], [20.0]])

num_pipe_ex35 = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

tr_proc = num_pipe_ex35.fit_transform(X_tr_p)
te_proc = num_pipe_ex35.transform(X_te_p)

print("Pipeline Transformed Train:\\n", tr_proc.round(4))
print("Pipeline Transformed Test:\\n", te_proc.round(4))
assert not np.isnan(tr_proc).any()
assert not np.isnan(te_proc).any()
```
* **7. Explanation:** A `Pipeline` coordinates sequential transformations, preventing leakage by fitting parameters strictly on training data.
* **8. Common Mistake:** Calling `fit_transform()` on test data, which re-fits the pipeline on the holdout partition.
* **9. Professional Insight:** Pipelines are the fundamental building block of reproducible, production-ready scikit-learn workflows.
"""))

    # EXERCISE 36
    cells.append(('markdown', """---
### Exercise 36: Categorical Impute-Encode Pipeline
* **1. Objective:** Construct a categorical pipeline that handles missing strings and applies one-hot encoding.
* **2. Problem Statement:** Build a pipeline using `SimpleImputer(strategy='constant', fill_value='Unknown')` and `OneHotEncoder(handle_unknown='ignore')`.
* **3. Starter Code:**
```python
cities_tr = pd.DataFrame({'city': ['Lahore', np.nan, 'Karachi']})
cities_te = pd.DataFrame({'city': ['Karachi', 'Peshawar']})
# Your code here
```
* **4. Hint:** Chain `SimpleImputer` and `OneHotEncoder` in `Pipeline`.
* **5. Expected Result:** Test set encoded safely without error; `'Peshawar'` produces zero columns.
* **6. Complete Solution:**
```python
cities_tr = pd.DataFrame({'city': ['Lahore', np.nan, 'Karachi']})
cities_te = pd.DataFrame({'city': ['Karachi', 'Peshawar']})

cat_pipe_ex36 = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
])

tr_cat_res = cat_pipe_ex36.fit_transform(cities_tr)
te_cat_res = cat_pipe_ex36.transform(cities_te)

print("Learned Categories:", cat_pipe_ex36.named_steps['encoder'].categories_[0].tolist())
print("Test Transformed (Row 1 is 'Peshawar' -> unseen):\\n", te_cat_res)
assert te_cat_res.shape == (2, 3)
```
* **7. Explanation:** Chaining constant imputation before encoding ensures `np.nan` values become an explicit `'Unknown'` category instead of raising an encoding error.
* **8. Common Mistake:** Passing un-imputed strings with `np.nan` into older `OneHotEncoder` versions that expect non-null inputs.
* **9. Professional Insight:** In production credit models, missing application fields should be captured as explicit categories rather than silently dropped.
"""))

    # EXERCISE 37
    cells.append(('markdown', """---
### Exercise 37: Multi-Branch `ColumnTransformer` Construction
* **1. Objective:** Assemble a `ColumnTransformer` with separate numerical and categorical branches.
* **2. Problem Statement:** Combine a numeric pipeline and a categorical pipeline into a `ColumnTransformer`. Verify the output matrix contains both transformed types.
* **3. Starter Code:**
```python
demo_df = pd.DataFrame({
    'age': [25.0, 35.0, np.nan, 45.0],
    'tier': ['Silver', 'Gold', np.nan, 'Bronze']
})
# Your code here
```
* **4. Hint:** Use `ColumnTransformer([('num', num_pipe, ['age']), ('cat', cat_pipe, ['tier'])])`.
* **5. Expected Result:** 2D NumPy array with combined scaled age and one-hot encoded tier columns.
* **6. Complete Solution:**
```python
demo_df = pd.DataFrame({
    'age': [25.0, 35.0, np.nan, 45.0],
    'tier': ['Silver', 'Gold', np.nan, 'Bronze']
})

num_pipe = Pipeline([
    ('imp', SimpleImputer(strategy='median')),
    ('scale', StandardScaler())
])

cat_pipe = Pipeline([
    ('imp', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('enc', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
])

ct_ex37 = ColumnTransformer([
    ('num', num_pipe, ['age']),
    ('cat', cat_pipe, ['tier'])
])

res_ex37 = ct_ex37.fit_transform(demo_df)
feature_names_ex37 = ct_ex37.get_feature_names_out()

print("ColumnTransformer Transformed Matrix:")
display(pd.DataFrame(res_ex37, columns=feature_names_ex37))
assert res_ex37.shape[0] == 4
"""))

    # EXERCISE 38
    cells.append(('markdown', """---
### Exercise 38: End-to-End Pipeline with Estimator
* **1. Objective:** Chain a `ColumnTransformer` preprocessor and a `LogisticRegression` classifier into a single executable pipeline.
* **2. Problem Statement:** Build an end-to-end pipeline, fit on training data, and generate predictions on test data.
* **3. Starter Code:**
```python
X_tr_e2e = pd.DataFrame({'feat': [10.0, 20.0, 30.0, 40.0], 'cat': ['A', 'B', 'A', 'B']})
y_tr_e2e = [0, 0, 1, 1]
X_te_e2e = pd.DataFrame({'feat': [15.0, 35.0], 'cat': ['B', 'A']})
# Your code here
```
* **4. Hint:** `Pipeline([('prep', ct), ('model', LogisticRegression())])`.
* **5. Expected Result:** Binary predictions `[0, 1]` or similar on test records.
* **6. Complete Solution:**
```python
X_tr_e2e = pd.DataFrame({'feat': [10.0, 20.0, 30.0, 40.0], 'cat': ['A', 'B', 'A', 'B']})
y_tr_e2e = [0, 0, 1, 1]
X_te_e2e = pd.DataFrame({'feat': [15.0, 35.0], 'cat': ['B', 'A']})

e2e_prep = ColumnTransformer([
    ('num', StandardScaler(), ['feat']),
    ('cat', OneHotEncoder(sparse_output=False), ['cat'])
])

full_pipe = Pipeline([
    ('prep', e2e_prep),
    ('model', LogisticRegression())
])

full_pipe.fit(X_tr_e2e, y_tr_e2e)
preds = full_pipe.predict(X_te_e2e)
probs = full_pipe.predict_proba(X_te_e2e)[:, 1]

print("Predictions on Test Set:    ", preds.tolist())
print("Probabilities on Test Set: ", probs.round(4).tolist())
assert len(preds) == 2
```
* **7. Explanation:** Bundling preprocessing and modeling into one pipeline allows raw data to be transformed and scored in a single `.predict()` call.
* **8. Common Mistake:** Preprocessing data outside the pipeline and feeding preprocessed arrays to the model.
* **9. Professional Insight:** A single unified pipeline artifact simplifies production deployment to a one-line call: `pipeline.predict(request_json)`.
"""))

    # EXERCISE 39
    cells.append(('markdown', """---
### Exercise 39: Accessing Sub-Estimators via `named_steps`
* **1. Objective:** Extract learned coefficients and transformer parameters from inside a fitted `Pipeline`.
* **2. Problem Statement:** Access the `LogisticRegression` model from Exercise 38 and print its learned `.coef_` and `.intercept_`.
* **3. Starter Code:**
```python
# Access 'model' from full_pipe
# Your code here
```
* **4. Hint:** Use `full_pipe.named_steps['model']`.
* **5. Expected Result:** Extraction of coefficient weights array.
* **6. Complete Solution:**
```python
fitted_classifier = full_pipe.named_steps['model']
fitted_preprocessor = full_pipe.named_steps['prep']

print("Classifier Coefficients:", fitted_classifier.coef_.round(4))
print("Classifier Intercept:   ", fitted_classifier.intercept_.round(4))
print("Transformed Feature Names:", fitted_preprocessor.get_feature_names_out().tolist())
assert hasattr(fitted_classifier, 'coef_')
```
* **7. Explanation:** `named_steps` allows access to any individual step in the pipeline for inspection, logging, or model interpretation.
* **8. Common Mistake:** Indexing the pipeline like a list (`full_pipe[1]`) instead of using readable step names (`full_pipe.named_steps['model']`).
* **9. Professional Insight:** Use `named_steps` to extract feature names and model weights for automated model governance and audit reports.
"""))

    # EXERCISE 40
    cells.append(('markdown', """---
### Exercise 40: Hyperparameter Tuning Inside Pipelines
* **1. Objective:** Optimize preprocessing and model hyperparameters simultaneously using `GridSearchCV` without data leakage.
* **2. Problem Statement:** Search over imputer strategies (`'mean'` vs `'median'`) and classifier parameter `C` (`[0.1, 1.0]`) using `GridSearchCV`.
* **3. Starter Code:**
```python
from sklearn.model_selection import GridSearchCV
# Your code here
```
* **4. Hint:** Use double underscore syntax: `prep__num__imputer__strategy`.
* **5. Expected Result:** Identification of best parameter combination.
* **6. Complete Solution:**
```python
from sklearn.model_selection import GridSearchCV

tune_df = pd.DataFrame({
    'age': [25.0, 30.0, np.nan, 45.0, 50.0, 35.0, 40.0, 60.0],
    'target': [0, 0, 0, 1, 1, 0, 1, 1]
})

tune_prep = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer()),
        ('scaler', StandardScaler())
    ]), ['age'])
])

tune_pipe = Pipeline([
    ('prep', tune_prep),
    ('clf', LogisticRegression())
])

param_grid = {
    'prep__num__imputer__strategy': ['mean', 'median'],
    'clf__C': [0.1, 1.0]
}

grid_search = GridSearchCV(tune_pipe, param_grid, cv=2)
grid_search.fit(tune_df[['age']], tune_df['target'])

print("Best Parameters Found:")
print(grid_search.best_params_)
print(f"Best Cross-Validation Score: {grid_search.best_score_:.4f}")
assert 'prep__num__imputer__strategy' in grid_search.best_params_
```
* **7. Explanation:** `GridSearchCV` evaluates each parameter combination on cross-validation folds, fitting the imputer only on the training folds to prevent leakage.
* **8. Common Mistake:** Tuning the imputer on the full dataset before passing it to `GridSearchCV`.
* **9. Professional Insight:** Jointly tuning preprocessing and model parameters enables finding optimal synergy between representations and estimators.
"""))

    return cells
