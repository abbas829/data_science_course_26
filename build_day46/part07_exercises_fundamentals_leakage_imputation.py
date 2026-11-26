"""
part07_exercises_fundamentals_leakage_imputation.py - Section 60 (Exercises 1 to 20)
Category 1: Preprocessing Fundamentals (Ex 1 - 8)
Category 2: Leakage Prevention (Ex 9 - 16)
Category 3: Missing Values (Ex 17 - 20)
Each exercise strictly includes all 9 required pedagogical sections.
"""

def get_cells():
    cells = []

    # Section 60 Header
    cells.append(('markdown', """# 60. 40 Original Practice Exercises (Part 1: Exercises 1 to 20)

Mastery requires active deliberate practice. Below are 20 original exercises covering **Preprocessing Fundamentals**, **Leakage Prevention**, and **Missing Value Imputation**. Each exercise contains:
1. **Objective**
2. **Problem Statement**
3. **Starter Code**
4. **Hint**
5. **Expected Result**
6. **Complete Executable Solution**
7. **Detailed Explanation**
8. **Common Mistake to Avoid**
9. **Professional Production Insight**
"""))

    # EXERCISE 1
    cells.append(('markdown', """---
### Exercise 1: Distinguishing Feature Roles & Types
* **1. Objective:** Programmatically categorize a heterogeneous dictionary of columns into numerical, nominal, ordinal, binary, and identifier subsets.
* **2. Problem Statement:** Given a list of column metadata, write a function `classify_features(column_dict)` that returns a dictionary with keys `'numeric'`, `'nominal'`, `'ordinal'`, `'binary'`, and `'id'`.
* **3. Starter Code:**
```python
feature_meta = {
    'user_uuid': 'string identifier',
    'monthly_charges': 'float dollar amount',
    'customer_tier': 'ordered string: Bronze < Silver < Gold',
    'paperless_billing': 'boolean flag 0 or 1',
    'contract_type': 'unordered string: Month-to-Month, 1-Year, 2-Year'
}
# Your code here
```
* **4. Hint:** Use standard string keyword checks or dictionary lookup mapping.
* **5. Expected Result:** `{'id': ['user_uuid'], 'numeric': ['monthly_charges'], 'ordinal': ['customer_tier'], 'binary': ['paperless_billing'], 'nominal': ['contract_type']}`
* **6. Complete Solution:**
```python
def classify_features(meta_dict):
    buckets = {'numeric': [], 'nominal': [], 'ordinal': [], 'binary': [], 'id': []}
    for col, desc in meta_dict.items():
        d = desc.lower()
        if 'identifier' in d or 'uuid' in col:
            buckets['id'].append(col)
        elif 'ordered' in d or 'tier' in col:
            buckets['ordinal'].append(col)
        elif 'boolean' in d or 'flag' in d:
            buckets['binary'].append(col)
        elif 'float' in d or 'int' in d or 'amount' in d:
            buckets['numeric'].append(col)
        else:
            buckets['nominal'].append(col)
    return buckets

feature_meta = {
    'user_uuid': 'string identifier',
    'monthly_charges': 'float dollar amount',
    'customer_tier': 'ordered string: Bronze < Silver < Gold',
    'paperless_billing': 'boolean flag 0 or 1',
    'contract_type': 'unordered string: Month-to-Month, 1-Year, 2-Year'
}
print(classify_features(feature_meta))
```
* **7. Explanation:** Preprocessing begins with feature classification. Assigning columns to correct pipelines depends on their conceptual role, not just their physical storage datatype.
* **8. Common Mistake:** Classifying binary numeric flags (0/1) as continuous floats requiring standardization.
* **9. Professional Insight:** Always maintain a data dictionary configuration file (`features.yaml` or `schema.json`) in enterprise repositories to drive automated pipeline generation.
"""))

    # EXERCISE 2
    cells.append(('markdown', """---
### Exercise 2: Auditing Dataset Preprocessing Readiness
* **1. Objective:** Calculate column-level null percentages and identify which columns violate a 40% missingness threshold.
* **2. Problem Statement:** Write a function `check_missing_threshold(df, threshold=0.40)` that returns a list of column names with missingness exceeding the threshold.
* **3. Starter Code:**
```python
test_audit_df = pd.DataFrame({
    'col_a': [1, 2, np.nan, 4, 5],
    'col_b': [np.nan, np.nan, np.nan, 4, 5],
    'col_c': [1, 2, 3, 4, 5]
})
# Your code here
```
* **4. Hint:** Use `.isna().mean()` and boolean series indexing.
* **5. Expected Result:** `['col_b']` (since col_b has 3/5 = 60% missing values).
* **6. Complete Solution:**
```python
def check_missing_threshold(df, threshold=0.40):
    missing_rates = df.isna().mean()
    high_missing_cols = missing_rates[missing_rates > threshold].index.tolist()
    return high_missing_cols

test_audit_df = pd.DataFrame({
    'col_a': [1, 2, np.nan, 4, 5],
    'col_b': [np.nan, np.nan, np.nan, 4, 5],
    'col_c': [1, 2, 3, 4, 5]
})
print("Columns exceeding 40% missing:", check_missing_threshold(test_audit_df, 0.40))
```
* **7. Explanation:** Columns with severe missingness (> 40-50%) often inject more noise than signal when imputed. Identifying them early informs whether to drop or use missingness indicators.
* **8. Common Mistake:** Dropping high-missingness columns before checking whether the missingness itself is highly predictive (MNAR).
* **9. Professional Insight:** In fraud detection, missing phone numbers or emails frequently indicate synthetic identities. Never drop columns without evaluating their relationship with the target.
"""))

    # EXERCISE 3
    cells.append(('markdown', """---
### Exercise 3: Inspecting Transformer Learned State
* **1. Objective:** Extract learned attributes from a fitted `StandardScaler` and manually compute the transformed value.
* **2. Problem Statement:** Fit `StandardScaler` on array `[10, 20, 30, 40, 50]`. Extract `.mean_[0]` and `.scale_[0]`. Manually verify the z-score of raw value `30`.
* **3. Starter Code:**
```python
data_arr = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
# Your code here
```
* **4. Hint:** The formula is $z = (x - \\mu) / \\sigma$.
* **5. Expected Result:** Learned mean = 30.0, Scale = ~14.14, Manual z-score = 0.0.
* **6. Complete Solution:**
```python
data_arr = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
scaler_ex3 = StandardScaler()
scaler_ex3.fit(data_arr)

mu = scaler_ex3.mean_[0]
sigma = scaler_ex3.scale_[0]
manual_z = (30.0 - mu) / sigma
sklearn_z = scaler_ex3.transform([[30.0]])[0][0]

print(f"Learned Mean: {mu:.2f}, Learned Scale: {sigma:.2f}")
print(f"Manual z-score for 30.0: {manual_z:.4f}")
print(f"Scikit-Learn transform:  {sklearn_z:.4f}")
assert np.isclose(manual_z, sklearn_z)
```
* **7. Explanation:** `fit()` computes summary statistics; `transform()` applies the arithmetic formula.
* **8. Common Mistake:** Assuming `scaler.scale_` is variance. `scale_` is standard deviation ($S = \\sqrt{\\text{var\\_}}$).
* **9. Professional Insight:** In production debugging, printing the transformer's learned parameters allows instant verification of whether training data had unexpected drift.
"""))

    # EXERCISE 4
    cells.append(('markdown', """---
### Exercise 4: Reproducible Train/Test Partitioning
* **1. Objective:** Partition a DataFrame into train and test sets with reproducible random state and verify record counts.
* **2. Problem Statement:** Split a 1,000-row DataFrame into 80% train and 20% test using `random_state=42`. Print the row counts.
* **3. Starter Code:**
```python
df_ex4 = pd.DataFrame({'x': np.arange(1000), 'y': np.arange(1000) % 2})
# Your code here
```
* **4. Hint:** Import `train_test_split` from `sklearn.model_selection`.
* **5. Expected Result:** Train rows: 800, Test rows: 200.
* **6. Complete Solution:**
```python
df_ex4 = pd.DataFrame({'x': np.arange(1000), 'y': np.arange(1000) % 2})
tr_ex4, te_ex4 = train_test_split(df_ex4, test_size=0.20, random_state=42)
print(f"Train records: {len(tr_ex4)}, Test records: {len(te_ex4)}")
assert len(tr_ex4) == 800 and len(te_ex4) == 200
```
* **7. Explanation:** Specifying `random_state` seeds the internal pseudo-random number generator, guaranteeing identical train/test splits across runs and environments.
* **8. Common Mistake:** Leaving `random_state=None` in production scripts, causing different data splits every time tests or evaluations are run.
* **9. Professional Insight:** Always store the seed as an application-level constant (`RANDOM_STATE = 42`) referenced across all splits and models.
"""))

    # EXERCISE 5
    cells.append(('markdown', """---
### Exercise 5: Stratified Split Verification
* **1. Objective:** Verify that stratified splitting preserves minority class representation.
* **2. Problem Statement:** Given an imbalanced target with 5% positive cases in 2,000 samples, perform a stratified 80/20 split and verify that both train and test partitions contain exactly 5.0% positive cases.
* **3. Starter Code:**
```python
y_ex5 = pd.Series([1]*100 + [0]*1900)
# Your code here
```
* **4. Hint:** Pass `stratify=y_ex5` to `train_test_split`.
* **5. Expected Result:** Train positive rate: 0.05 (80 cases), Test positive rate: 0.05 (20 cases).
* **6. Complete Solution:**
```python
y_ex5 = pd.Series([1]*100 + [0]*1900)
y_tr5, y_te5 = train_test_split(y_ex5, test_size=0.20, random_state=42, stratify=y_ex5)

tr_rate = y_tr5.mean()
te_rate = y_te5.mean()
print(f"Train Class 1 Rate: {tr_rate:.4f} (Count: {y_tr5.sum()})")
print(f"Test Class 1 Rate:  {te_rate:.4f} (Count: {y_te5.sum()})")
assert np.isclose(tr_rate, 0.05) and np.isclose(te_rate, 0.05)
```
* **7. Explanation:** Stratification partitions each class stratum independently, eliminating sampling noise that could bias validation metrics.
* **8. Common Mistake:** Forgetting `stratify=y` on classification datasets with rare events.
* **9. Professional Insight:** In fraud detection with 0.1% base rates, unstratified splitting can yield zero positive cases in the test set. Always stratify.
"""))

    # EXERCISE 6
    cells.append(('markdown', """---
### Exercise 6: Temporal Split Implementation
* **1. Objective:** Split time-stamped records chronologically without random shuffling.
* **2. Problem Statement:** Split a dataset spanning 2023-01-01 to 2023-12-31 such that the first 9 months form the training set and the final 3 months form the test set.
* **3. Starter Code:**
```python
dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
df_temporal = pd.DataFrame({'date': dates, 'sales': np.random.poisson(50, len(dates))})
# Your code here
```
* **4. Hint:** Filter by date cutoff threshold: `'2023-10-01'`.
* **5. Expected Result:** Train rows: 273 (Jan-Sep), Test rows: 92 (Oct-Dec).
* **6. Complete Solution:**
```python
dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
df_temporal = pd.DataFrame({'date': dates, 'sales': np.random.poisson(50, len(dates))})

cutoff = pd.Timestamp('2023-10-01')
train_temp = df_temporal[df_temporal['date'] < cutoff]
test_temp = df_temporal[df_temporal['date'] >= cutoff]

print(f"Train Date Range: {train_temp['date'].min().date()} to {train_temp['date'].max().date()} ({len(train_temp)} rows)")
print(f"Test Date Range:  {test_temp['date'].min().date()} to {test_temp['date'].max().date()} ({len(test_temp)} rows)")
assert train_temp['date'].max() < test_temp['date'].min()
```
* **7. Explanation:** Temporal ordering mirrors deployment reality: models train on historical data to predict future events. Random splitting causes future-to-past lookahead leakage.
* **8. Common Mistake:** Calling `train_test_split(shuffle=True)` on financial time series.
* **9. Professional Insight:** In trading and demand forecasting, always test on out-of-time (OOT) holdout periods.
"""))

    # EXERCISE 7
    cells.append(('markdown', """---
### Exercise 7: Group-Aware Entity Partitioning
* **1. Objective:** Partition customer data such that no single customer's transactions appear in both train and test splits.
* **2. Problem Statement:** Use `GroupShuffleSplit` from `sklearn.model_selection` to split 10 transactions across 4 customers (80/20 train/test split). Verify customer ID sets are completely disjoint.
* **3. Starter Code:**
```python
from sklearn.model_selection import GroupShuffleSplit
df_groups = pd.DataFrame({
    'cust_id': ['C1', 'C1', 'C1', 'C2', 'C2', 'C3', 'C3', 'C3', 'C4', 'C4'],
    'spend': [10, 20, 15, 50, 45, 12, 18, 14, 80, 95]
})
# Your code here
```
* **4. Hint:** Pass `groups=df_groups['cust_id']` to `gss.split()`.
* **5. Expected Result:** Disjoint customer sets (intersection of unique customer IDs is empty).
* **6. Complete Solution:**
```python
from sklearn.model_selection import GroupShuffleSplit

df_groups = pd.DataFrame({
    'cust_id': ['C1', 'C1', 'C1', 'C2', 'C2', 'C3', 'C3', 'C3', 'C4', 'C4'],
    'spend': [10, 20, 15, 50, 45, 12, 18, 14, 80, 95]
})

gss = GroupShuffleSplit(n_splits=1, train_size=0.75, random_state=42)
train_idx, test_idx = next(gss.split(df_groups, groups=df_groups['cust_id']))

train_df = df_groups.iloc[train_idx]
test_df = df_groups.iloc[test_idx]

train_custs = set(train_df['cust_id'])
test_custs = set(test_df['cust_id'])
overlap = train_custs.intersection(test_custs)

print("Train Customers:", train_custs)
print("Test Customers: ", test_custs)
print("Overlap:        ", overlap)
assert len(overlap) == 0
```
* **7. Explanation:** When records are grouped by entity, standard random splitting allows the model to memorize entity-specific idiosyncrasies, inflating performance estimates.
* **8. Common Mistake:** Treating repeated observations of the same subject as independent samples.
* **9. Professional Insight:** In healthcare diagnostic modeling, patient-level splitting is required by medical AI regulatory bodies to prove generalization to new patients.
"""))

    # EXERCISE 8
    cells.append(('markdown', """---
### Exercise 8: Detecting Target Leakage via Correlation
* **1. Objective:** Identify suspicious features exhibiting unrealistic target correlation before modeling.
* **2. Problem Statement:** Compute correlation of all features with `target`. Flag any feature with $|r| > 0.95$ as potential target leakage.
* **3. Starter Code:**
```python
df_corr_leak = pd.DataFrame({
    'age': np.random.randint(20, 60, 100),
    'credit_score': np.random.randint(500, 800, 100),
    'recovery_fees': [0 if np.random.rand() > 0.1 else 500 for _ in range(100)],
    'target': np.random.binomial(1, 0.2, 100)
})
# Your code here
```
* **4. Hint:** Compute `.corr()['target']` and filter with `.abs() > 0.85`.
* **5. Expected Result:** Detection of high-correlation target proxies.
* **6. Complete Solution:**
```python
np.random.seed(42)
targets = np.random.binomial(1, 0.2, 100)
df_corr_leak = pd.DataFrame({
    'age': np.random.randint(20, 60, 100),
    'credit_score': np.random.randint(500, 800, 100),
    'settlement_balance': targets * np.random.uniform(500, 1500, 100), # Leaked target proxy!
    'target': targets
})

corrs = df_corr_leak.corr()['target'].drop('target')
suspicious = corrs[corrs.abs() > 0.85]
print("Feature Correlations with Target:")
print(corrs.round(4))
print("\\n[FLAGGED FOR DIRECT LEAKAGE]:", suspicious.index.tolist())
assert 'settlement_balance' in suspicious.index
```
* **7. Explanation:** Features with near-perfect correlation with the target are almost always target proxies created after the outcome occurred.
* **8. Common Mistake:** Celebrating a 0.99 AUC model instead of investigating why a single feature has an extreme correlation.
* **9. Professional Insight:** If a feature appears too good to be true, it is almost certainly target leakage. Always interrogate the operational timing of data collection.
"""))

    # EXERCISES 9 to 16: Leakage Prevention
    cells.append(('markdown', """---
### Exercise 9: Diagnosing Train-Test Scaling Leakage
* **1. Objective:** Calculate the parameter difference between leaky and leak-free standardization.
* **2. Problem Statement:** Given `X = [1, 2, 3, 4, 100]` where `[1, 2, 3, 4]` is train and `[100]` is test, compute the difference in the mean applied to standardize the training set under both approaches.
* **3. Starter Code:**
```python
X_all = np.array([1.0, 2.0, 3.0, 4.0, 100.0]).reshape(-1, 1)
# Your code here
```
* **4. Hint:** Compare `np.mean(X_all)` vs `np.mean(X_all[:4])`.
* **5. Expected Result:** Leaky mean: 22.0, Clean mean: 2.5, Distortion: 19.5 units.
* **6. Complete Solution:**
```python
X_all = np.array([1.0, 2.0, 3.0, 4.0, 100.0]).reshape(-1, 1)
leaky_mean = np.mean(X_all)
clean_mean = np.mean(X_all[:4])
distortion = leaky_mean - clean_mean

print(f"Leaky Mean:  {leaky_mean:.2f}")
print(f"Clean Mean:  {clean_mean:.2f}")
print(f"Distortion: {distortion:.2f}")
assert np.isclose(distortion, 19.5)
```
* **7. Explanation:** Fitting on all data allows the test outlier (`100.0`) to shift the centering parameter by 19.5 units, corrupting training representations.
* **8. Common Mistake:** Believing that minor leakage on large datasets doesn't matter. It violates the statistical guarantee of independent holdout evaluation.
* **9. Professional Insight:** Parameter contamination is difficult to detect post-hoc. Enforcing pipelines makes it structurally impossible.
"""))

    # EXERCISE 10
    cells.append(('markdown', """---
### Exercise 10: Leak-Free Missing Value Imputation
* **1. Objective:** Implement leak-free imputation using `SimpleImputer` across separate train and test DataFrames.
* **2. Problem Statement:** Given training and test sets with missing values, fit `SimpleImputer(strategy='median')` on train only, and transform both sets. Verify that test set values did not alter the median.
* **3. Starter Code:**
```python
train_imp_df = pd.DataFrame({'val': [10.0, 20.0, np.nan, 30.0]})
test_imp_df = pd.DataFrame({'val': [np.nan, 500.0]})
# Your code here
```
* **4. Hint:** Call `imputer.fit(train_imp_df)` and then `.transform()`.
* **5. Expected Result:** Learned median = 20.0. Test NaN is imputed as 20.0 (not affected by 500.0).
* **6. Complete Solution:**
```python
train_imp_df = pd.DataFrame({'val': [10.0, 20.0, np.nan, 30.0]})
test_imp_df = pd.DataFrame({'val': [np.nan, 500.0]})

imp_ex10 = SimpleImputer(strategy='median')
imp_ex10.fit(train_imp_df)

tr_trans = imp_ex10.transform(train_imp_df)
te_trans = imp_ex10.transform(test_imp_df)

print(f"Learned Imputation Median: {imp_ex10.statistics_[0]}")
print("Transformed Test Set:\\n", te_trans)
assert imp_ex10.statistics_[0] == 20.0
assert te_trans[0][0] == 20.0
```
* **7. Explanation:** Imputing test values with the training median simulates real-world scoring where future/unseen records cannot influence the estimation baseline.
* **8. Common Mistake:** Calling `test_imp_df.fillna(test_imp_df.median())`, which uses the test set's own median to fill its NaNs!
* **9. Professional Insight:** In production inference, single incoming API rows cannot compute their own median. They must use the training-derived median.
"""))

    # EXERCISE 11
    cells.append(('markdown', """---
### Exercise 11: Leak-Free Categorical Vocabulary Learning
* **1. Objective:** Encode categorical features using `OneHotEncoder(handle_unknown='ignore')` without fitting on test categories.
* **2. Problem Statement:** Train categories: `['A', 'B']`; Test categories: `['B', 'C']`. Fit encoder on train only, transform both, and verify that test category `'C'` produces all-zero columns without crashing.
* **3. Starter Code:**
```python
X_tr_cat = pd.DataFrame({'cat': ['A', 'B']})
X_te_cat = pd.DataFrame({'cat': ['B', 'C']})
# Your code here
```
* **4. Hint:** Inspect the output row for category `'C'`.
* **5. Expected Result:** Output for `'C'` is `[0.0, 0.0]`.
* **6. Complete Solution:**
```python
X_tr_cat = pd.DataFrame({'cat': ['A', 'B']})
X_te_cat = pd.DataFrame({'cat': ['B', 'C']})

ohe_ex11 = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ohe_ex11.fit(X_tr_cat)

tr_encoded = ohe_ex11.transform(X_tr_cat)
te_encoded = ohe_ex11.transform(X_te_cat)

print("Learned Categories:", ohe_ex11.categories_[0])
print("Test Transformed (Row 0 = 'B', Row 1 = 'C'):")
print(te_encoded)
assert np.array_equal(te_encoded[1], [0.0, 0.0])
```
* **7. Explanation:** Fitting the encoder on both train and test leaks the vocabulary of future categories. Using `handle_unknown='ignore'` gracefully handles unseen test levels without leakage.
* **8. Common Mistake:** Using `pd.get_dummies()` on the full dataset before splitting.
* **9. Professional Insight:** `pd.get_dummies()` is an exploratory tool, not a production tool. Always use `OneHotEncoder` inside pipelines for production ML.
"""))

    # EXERCISE 12
    cells.append(('markdown', """---
### Exercise 12: Preventing Rolling Window Temporal Leakage
* **1. Objective:** Calculate a 3-day rolling average without including the current day's target or future observations.
* **2. Problem Statement:** Given daily sales, compute a lagged rolling average using only strictly past days ($t-1, t-2, t-3$).
* **3. Starter Code:**
```python
daily_sales = pd.Series([100, 110, 120, 130, 140, 150])
# Your code here
```
* **4. Hint:** Use `.shift(1).rolling(3).mean()`.
* **5. Expected Result:** First 3 values are NaN; 4th value (index 3) is mean of [100, 110, 120] = 110.0.
* **6. Complete Solution:**
```python
daily_sales = pd.Series([100, 110, 120, 130, 140, 150])
# Shift by 1 to exclude current day, then roll 3
lagged_roll = daily_sales.shift(1).rolling(window=3).mean()

print("Original Daily Sales:")
print(daily_sales.tolist())
print("Lagged 3-Day Rolling Mean (Strictly Historical):")
print(lagged_roll.tolist())
assert np.isnan(lagged_roll[0])
assert lagged_roll[3] == 110.0
```
* **7. Explanation:** Calling `.rolling(3).mean()` without `.shift(1)` includes day $t$ in the predictor for day $t$. Shifting ensures strictly historical data is used.
* **8. Common Mistake:** Using centered rolling windows (`center=True`), which peeks directly into future records.
* **9. Professional Insight:** In algorithmic trading, lookahead bias from un-lagged features is the most common cause of backtests that fail in live trading.
"""))

    # EXERCISE 13
    cells.append(('markdown', """---
### Exercise 13: Leak-Free Min-Max Scaling Bounds
* **1. Objective:** Prove that transforming test data with training min-max bounds can produce values outside $[0, 1]$ and explain why this is mathematically correct.
* **2. Problem Statement:** Train data: `[10, 20, 30]`. Test data contains `[5, 40]`. Fit `MinMaxScaler` on train, transform test, and verify bounds exceed $[0, 1]$.
* **3. Starter Code:**
```python
tr_mm = np.array([[10.0], [20.0], [30.0]])
te_mm = np.array([[5.0], [40.0]])
# Your code here
```
* **4. Hint:** $x_{\\text{scaled}} = (x - 10) / (30 - 10) = (x - 10) / 20$.
* **5. Expected Result:** Transformed test values: `[-0.25, 1.50]`.
* **6. Complete Solution:**
```python
tr_mm = np.array([[10.0], [20.0], [30.0]])
te_mm = np.array([[5.0], [40.0]])

scaler_ex13 = MinMaxScaler()
scaler_ex13.fit(tr_mm)
te_scaled = scaler_ex13.transform(te_mm)

print(f"Transformed Test Values: {te_scaled.flatten().tolist()}")
assert te_scaled[0][0] == -0.25
assert te_scaled[1][0] == 1.50
```
* **7. Explanation:** The test set may contain values more extreme than the training set. Values outside $[0, 1]$ accurately reflect that the test observation exceeded the historical range.
* **8. Common Mistake:** Re-fitting `MinMaxScaler` on test data to force values back into $[0, 1]$. That destroys the relative scale learned from training.
* **9. Professional Insight:** If bounded activations require strict $[0, 1]$ inputs in production, use `clip=True` in `MinMaxScaler(clip=True)` rather than re-fitting.
"""))

    # EXERCISE 14
    cells.append(('markdown', """---
### Exercise 14: Cross-Validation with Pipeline Leakage Prevention
* **1. Objective:** Demonstrate that using `Pipeline` inside `cross_val_score` recalculates preprocessing statistics on every fold without leakage.
* **2. Problem Statement:** Using synthetic data, construct a `Pipeline` with `StandardScaler` and `LogisticRegression` and evaluate using 3-fold cross-validation.
* **3. Starter Code:**
```python
from sklearn.model_selection import cross_val_score
X_cv = np.random.randn(150, 4)
y_cv = np.random.binomial(1, 0.5, 150)
# Your code here
```
* **4. Hint:** Pass the pipeline directly to `cross_val_score`.
* **5. Expected Result:** Array of 3 fold accuracy scores.
* **6. Complete Solution:**
```python
from sklearn.model_selection import cross_val_score

np.random.seed(42)
X_cv = np.random.randn(150, 4)
y_cv = np.random.binomial(1, 0.5, 150)

cv_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression())
])

scores = cross_val_score(cv_pipe, X_cv, y_cv, cv=3)
print("Cross-Validation Scores across 3 folds:", scores.round(4))
print(f"Mean CV Score: {scores.mean():.4f}")
assert len(scores) == 3
```
* **7. Explanation:** `cross_val_score` clones the pipeline for each fold, calling `.fit()` only on the 2 training folds and `.score()` on the 1 validation fold.
* **8. Common Mistake:** Scaling the entire dataset before calling `cross_val_score(model, X_scaled, y)`.
* **9. Professional Insight:** Always pass full pipelines to hyperparameter tuning and cross-validation functions to ensure valid out-of-fold evaluations.
"""))

    # EXERCISE 15
    cells.append(('markdown', """---
### Exercise 15: Auditing Post-Outcome Feature Leakage
* **1. Objective:** Given a list of features with timestamp metadata, write a function that flags features captured after the loan decision event.
* **2. Problem Statement:** A loan application is submitted at timestamp $T_{\\text{decision}}$. Filter out any feature whose capture timestamp is greater than $T_{\\text{decision}}$.
* **3. Starter Code:**
```python
feature_timeline = {
    'credit_bureau_score': -5, # Captured 5 days before decision
    'monthly_salary': -2,       # Captured 2 days before decision
    'first_payment_status': +30, # Captured 30 days after decision
    'charge_off_amount': +180   # Captured 180 days after decision
}
# Your code here
```
* **4. Hint:** Filter dictionary keys where value $> 0$.
* **5. Expected Result:** Flagged leaky features: `['first_payment_status', 'charge_off_amount']`.
* **6. Complete Solution:**
```python
feature_timeline = {
    'credit_bureau_score': -5,
    'monthly_salary': -2,
    'first_payment_status': +30,
    'charge_off_amount': +180
}

leaky_post_event = [feat for feat, offset in feature_timeline.items() if offset > 0]
clean_pre_event = [feat for feat, offset in feature_timeline.items() if offset <= 0]

print("Approved Pre-Decision Predictors:", clean_pre_event)
print("Banned Post-Decision Leaks:     ", leaky_post_event)
assert 'first_payment_status' in leaky_post_event
```
* **7. Explanation:** Post-outcome variables are direct consequences of the target. Including them allows the model to predict the past using the future.
* **8. Common Mistake:** Assuming that because a column is in the database table, it was available when the loan decision was made.
* **9. Professional Insight:** Always interview business domain experts to establish the precise operational timestamp of every feature.
"""))

    # EXERCISE 16
    cells.append(('markdown', """---
### Exercise 16: Automated Pre-Split Leakage Assertion Suite
* **1. Objective:** Write an automated unit test that verifies a transformer has not been fitted before splitting.
* **2. Problem Statement:** Write an assertion function `assert_transformer_unfitted(transformer)` that checks whether any learned attribute ending in `_` exists on the object.
* **3. Starter Code:**
```python
scaler_fresh = StandardScaler()
scaler_dirty = StandardScaler().fit([[1], [2]])
# Your code here
```
* **4. Hint:** Check `[attr for attr in dir(transformer) if attr.endswith('_') and not attr.startswith('__')]`.
* **5. Expected Result:** `scaler_fresh` passes; `scaler_dirty` raises `AssertionError`.
* **6. Complete Solution:**
```python
def assert_transformer_unfitted(transformer):
    fitted_attrs = [
        attr for attr in dir(transformer) 
        if attr.endswith('_') and not attr.startswith('__')
    ]
    assert len(fitted_attrs) == 0, f"Leakage Alert! Transformer already contains fitted state: {fitted_attrs}"
    return True

scaler_fresh = StandardScaler()
scaler_dirty = StandardScaler().fit([[1], [2]])

print("Testing fresh scaler:", assert_transformer_unfitted(scaler_fresh))
try:
    assert_transformer_unfitted(scaler_dirty)
except AssertionError as e:
    print("Caught expected leak assertion:", e)
```
* **7. Explanation:** Scikit-learn transformer convention mandates that learned parameters end with a trailing underscore. Checking for these attributes detects premature fitting.
* **8. Common Mistake:** Reusing the same transformer instance across multiple experimental trials without re-initializing it.
* **9. Professional Insight:** Incorporate transformer state assertion checks into CI/CD automated test pipelines to prevent regressions.
"""))

    # EXERCISES 17 to 20: Missing Values
    cells.append(('markdown', """---
### Exercise 17: Median Imputation on Skewed Data
* **1. Objective:** Impute missing values on a right-skewed series using `SimpleImputer(strategy='median')`.
* **2. Problem Statement:** Impute `[100, 120, np.nan, 110, 50000]` using median strategy. Verify the imputed value is the median of the non-missing entries.
* **3. Starter Code:**
```python
skewed_sample = pd.DataFrame({'val': [100.0, 120.0, np.nan, 110.0, 50000.0]})
# Your code here
```
* **4. Hint:** Non-missing values are `[100, 110, 120, 50000]`. The median is $(110 + 120) / 2 = 115.0$.
* **5. Expected Result:** Imputed value = 115.0.
* **6. Complete Solution:**
```python
skewed_sample = pd.DataFrame({'val': [100.0, 120.0, np.nan, 110.0, 50000.0]})
med_imp = SimpleImputer(strategy='median')
res_ex17 = med_imp.fit_transform(skewed_sample)

print("Learned Median:", med_imp.statistics_[0])
print("Imputed Array:\\n", res_ex17.flatten())
assert med_imp.statistics_[0] == 115.0
assert res_ex17[2][0] == 115.0
```
* **7. Explanation:** The median (115.0) is unaffected by the extreme outlier (50000.0), unlike the mean (12582.5), which would severely distort the typical distribution.
* **8. Common Mistake:** Using mean imputation on financial amounts, real estate prices, or web traffic metrics.
* **9. Professional Insight:** Always visualize feature skewness before choosing an imputation strategy.
"""))

    # EXERCISE 18
    cells.append(('markdown', """---
### Exercise 18: Most Frequent Imputation for Categoricals
* **1. Objective:** Impute missing string categories using `SimpleImputer(strategy='most_frequent')`.
* **2. Problem Statement:** Impute `['Rented', 'Own', np.nan, 'Rented', 'Mortgaged', 'Rented']` and verify missing value is replaced by `'Rented'`.
* **3. Starter Code:**
```python
cat_series_ex18 = pd.DataFrame({'housing': ['Rented', 'Own', np.nan, 'Rented', 'Mortgaged', 'Rented']})
# Your code here
```
* **4. Hint:** `'Rented'` appears 3 times, making it the mode.
* **5. Expected Result:** Learned mode = `'Rented'`. All rows non-null.
* **6. Complete Solution:**
```python
cat_series_ex18 = pd.DataFrame({'housing': ['Rented', 'Own', np.nan, 'Rented', 'Mortgaged', 'Rented']})
mode_imp = SimpleImputer(strategy='most_frequent')
res_ex18 = mode_imp.fit_transform(cat_series_ex18)

print("Learned Categorical Mode:", mode_imp.statistics_[0])
print("Imputed Housing Categories:\\n", res_ex18.flatten())
assert mode_imp.statistics_[0] == 'Rented'
assert res_ex18[2][0] == 'Rented'
```
* **7. Explanation:** Mode imputation assigns the most probable category to unobserved records.
* **8. Common Mistake:** Using mode imputation when missingness exceeds 15-20%, which artificially inflates the dominant class and compresses entropy.
* **9. Professional Insight:** For higher missingness rates in categorical features, prefer constant imputation (`'Missing'`).
"""))

    # EXERCISE 19
    cells.append(('markdown', """---
### Exercise 19: Constant Categorical Imputation
* **1. Objective:** Preserve the signal of missingness by imputing an explicit string `'Missing'`.
* **2. Problem Statement:** Impute `['Web', np.nan, 'Mobile', 'Branch', np.nan]` using `SimpleImputer(strategy='constant', fill_value='Missing')`.
* **3. Starter Code:**
```python
channel_df = pd.DataFrame({'channel': ['Web', np.nan, 'Mobile', 'Branch', np.nan]})
# Your code here
```
* **4. Hint:** Set `strategy='constant'` and `fill_value='Missing'`.
* **5. Expected Result:** Array with `['Web', 'Missing', 'Mobile', 'Branch', 'Missing']`.
* **6. Complete Solution:**
```python
channel_df = pd.DataFrame({'channel': ['Web', np.nan, 'Mobile', 'Branch', np.nan]})
const_imp = SimpleImputer(strategy='constant', fill_value='Missing')
res_ex19 = const_imp.fit_transform(channel_df)

print("Constant Imputed Channels:\\n", res_ex19.flatten())
assert res_ex19[1][0] == 'Missing'
assert res_ex19[4][0] == 'Missing'
```
* **7. Explanation:** By creating an explicit `'Missing'` category, subsequent one-hot encoding produces a dedicated `channel_Missing` feature that models can use if missingness carries predictive signal.
* **8. Common Mistake:** Filling with empty string `""` or `"None"`, which can cause inconsistent downstream encoding.
* **9. Professional Insight:** In churn prediction, customers who omit voluntary profile fields consistently exhibit different hazard rates. Preserve that signal.
"""))

    # EXERCISE 20
    cells.append(('markdown', """---
### Exercise 20: Engineering Missingness Indicators
* **1. Objective:** Generate auxiliary binary indicator columns flagging imputed rows using `SimpleImputer(add_indicator=True)`.
* **2. Problem Statement:** Impute a 2-feature array where column 0 has NaNs and column 1 has NaNs, verifying that the output width expands to 4 columns.
* **3. Starter Code:**
```python
X_indic = np.array([
    [10.0, np.nan],
    [np.nan, 200.0],
    [30.0, 300.0],
    [40.0, np.nan]
])
# Your code here
```
* **4. Hint:** Check `output.shape[1]`.
* **5. Expected Result:** Imputed matrix shape = `(4, 4)`: 2 imputed values + 2 binary flags.
* **6. Complete Solution:**
```python
X_indic = np.array([
    [10.0, np.nan],
    [np.nan, 200.0],
    [30.0, 300.0],
    [40.0, np.nan]
])

indic_imp = SimpleImputer(strategy='median', add_indicator=True)
res_ex20 = indic_imp.fit_transform(X_indic)

print("Imputed Matrix with Auxiliary Indicator Columns (Shape:", res_ex20.shape, "):")
print(res_ex20)
assert res_ex20.shape == (4, 4)
# Column 2 indicates whether col 0 was missing; Column 3 indicates whether col 1 was missing
assert res_ex20[1, 2] == 1.0 # Row 1 had NaN in feature 0
assert res_ex20[0, 3] == 1.0 # Row 0 had NaN in feature 1
```
* **7. Explanation:** `add_indicator=True` gives the model both the central tendency estimate and the explicit fact that the value was originally missing.
* **8. Common Mistake:** Writing manual loops to add indicator columns instead of using scikit-learn's integrated `add_indicator` functionality.
* **9. Professional Insight:** Missing indicators are particularly valuable for tree-based models and generalized linear models when data is Missing Not at Random (MNAR).
"""))

    return cells
