"""
part09_challenges_debugging.py - Sections 61 and 62
15 Data Leakage Scenarios (Is this leakage? Why or why not?) & Detailed Solutions
15 Preprocessing Debugging Exercises (Broken Code -> Error -> Why -> Correct Code -> Explanation)
"""

def get_cells():
    cells = []

    # Section 61 Header
    cells.append(('markdown', """# 61. 15 Data Leakage Challenges: Scenario Analysis & Solutions

In enterprise data science, data leakage rarely announces itself with a traceback error. Instead, it operates silently, producing stellar validation metrics that disguise flawed methodology.

Below are 15 realistic production scenarios. For each, evaluate:
> **Is this data leakage? Why or why not? What is the correct remedy?**
"""))

    # Scenarios 1 to 5
    cells.append(('markdown', """---
### Challenge 1: Global Min-Max Scaling Before Splitting
* **Scenario:** An engineer normalizes a customer table using `MinMaxScaler().fit_transform(df)` to bound all columns to $[0, 1]$, then calls `train_test_split(df_scaled)`.
* **Verdict:** **YES, SEVERE LEAKAGE (Train-Test Preprocessing Leakage).**
* **Why:** The minimum and maximum bounds were learned using the entire dataset, including test samples. If an extreme maximum value resides in the test set, its magnitude compressed the training set's feature distributions prior to model fitting.
* **Remedy:** Call `train_test_split()` first. Fit `MinMaxScaler` strictly on `X_train`. Call `transform()` on `X_test`.

---
### Challenge 2: Global Mean Imputation
* **Scenario:** A team fills missing values in a customer database using `df.fillna(df.mean())`, then exports the clean table for modeling.
* **Verdict:** **YES, SEVERE LEAKAGE (Train-Test Preprocessing Leakage).**
* **Why:** The mean $\\mu$ includes values from test observations. The imputed values in the training set are contaminated with information from the holdout set.
* **Remedy:** Fit `SimpleImputer(strategy='mean')` solely on `X_train`, then transform both `X_train` and `X_test`.

---
### Challenge 3: Creating a Target-Derived Ratio
* **Scenario:** In an insurance claim fraud model, a data scientist engineers a feature: `claim_to_avg_fraud_claim_ratio = claim_amount / df[df['is_fraud']==1]['claim_amount'].mean()`.
* **Verdict:** **YES, CATASTROPHIC TARGET LEAKAGE.**
* **Why:** The feature directly utilizes the target variable `is_fraud` to compute the denominator. At inference time, `is_fraud` is unknown—it is the very outcome being predicted!
* **Remedy:** Calculate ratios against baseline population statistics or non-target benchmarks (e.g., average claim for that policy type).

---
### Challenge 4: Future Transaction Volume Predictor
* **Scenario:** A bank model predicts whether a loan applicant will default within 12 months. The feature set includes `total_atm_withdrawals_next_30_days`.
* **Verdict:** **YES, TEMPORAL LOOK-AHEAD LEAKAGE.**
* **Why:** At the moment of underwriting, the subsequent 30 days have not yet transpired.
* **Remedy:** Restrict feature engineering strictly to data timestamped on or before the application date ($t \\le T_{\\text{application}}$).

---
### Challenge 5: Longitudinal Customer Split
* **Scenario:** An e-commerce platform has 500,000 transaction records across 50,000 customers (average 10 purchases per user). They apply `train_test_split(shuffle=True)` to predict repurchase probability.
* **Verdict:** **YES, GROUP / ENTITY LEAKAGE.**
* **Why:** Records from the same customer appear in both train and test partitions. The model memorizes individual customer shopping patterns rather than learning generalizable cross-customer dynamics.
* **Remedy:** Use `GroupShuffleSplit` or `GroupKFold` grouped on `customer_id`.
"""))

    # Scenarios 6 to 10
    cells.append(('markdown', """---
### Challenge 6: Post-Default Account Disposition Feature
* **Scenario:** A credit card default risk model includes the feature `days_in_collections_status`.
* **Verdict:** **YES, DIRECT REVERSE-CAUSALITY LEAKAGE.**
* **Why:** An account is only sent to collections *after* defaulting. The feature is an operational consequence of the target event.
* **Remedy:** Audit feature capture timestamps; drop all variables created as part of the post-default collections process.

---
### Challenge 7: Category Vocabulary Learned from All Data
* **Scenario:** A machine learning engineer runs `pd.get_dummies(df['city'])` on the full 100,000-row dataset before splitting.
* **Verdict:** **YES, STRUCTURAL ENCODING LEAKAGE.**
* **Why:** The model's feature space includes category levels that may only exist in the test partition. In production, unseen categories cannot be pre-enumerated into columns.
* **Remedy:** Use `OneHotEncoder(handle_unknown='ignore')` fitted strictly on `X_train`.

---
### Challenge 8: Feature Selection on the Full Dataset
* **Scenario:** A researcher runs an ANOVA f-test or correlation analysis between all 500 candidate features and the target $y$ on the full dataset, selects the top 50 features, and then performs cross-validation.
* **Verdict:** **YES, SEVERE SELECTION LEAKAGE.**
* **Why:** The test folds were involved in selecting which features to retain. Cross-validation accuracy will be substantially inflated.
* **Remedy:** Feature selection must be embedded *inside* each cross-validation fold or pipeline.

---
### Challenge 9: Global IQR Outlier Trimming
* **Scenario:** A developer computes $Q_1$ and $Q_3$ for annual income across the entire dataset, removes all rows where `income > Q3 + 1.5*IQR`, and then splits into train and test sets.
* **Verdict:** **YES, PREPROCESSING & SELECTION LEAKAGE.**
* **Why:** The test set's distribution influenced the outlier thresholds, and removing test rows alters the real-world operational evaluation distribution.
* **Remedy:** Compute outlier bounds strictly from `X_train`. On the test set, never delete rows—clip or scale them using training parameters.

---
### Challenge 10: Random Split on Financial Stock Prices
* **Scenario:** A quantitative analyst predicts next-day stock price returns using a 5-year daily price history, splitting records randomly with `train_test_split(shuffle=True)`.
* **Verdict:** **YES, TEMPORAL LOOK-AHEAD LEAKAGE.**
* **Why:** The model trains on Tuesday to predict Monday, and trains on December to predict January. In financial markets, future price shocks leak information about past conditions.
* **Remedy:** Enforce a strict chronological temporal split (e.g., Train on Years 1-4; Test on Year 5).
"""))

    # Scenarios 11 to 15
    cells.append(('markdown', """---
### Challenge 11: Patient Records in Clinical AI
* **Scenario:** A hospital builds a diabetic retinopathy detector from 20,000 retinal images collected from 3,000 patients (several images per eye). They randomly partition images into 80% train and 20% test.
* **Verdict:** **YES, PATIENT-LEVEL ENTITY LEAKAGE.**
* **Why:** Left-eye and right-eye images from the same patient share unique retinal vascular architecture. The model learns patient identity rather than disease pathology.
* **Remedy:** Split by `patient_id` so that all images from any individual patient reside in only one partition.

---
### Challenge 12: Unlagged Moving Averages
* **Scenario:** A developer calculates a feature `weekly_avg_sales = sales.rolling(7).mean()` and uses it to predict `sales` on the same day.
* **Verdict:** **YES, SAME-DAY TARGET LEAKAGE.**
* **Why:** Standard `.rolling(7).mean()` includes day $t$. The feature contains the current day's target.
* **Remedy:** Shift the window: `sales.shift(1).rolling(7).mean()`.

---
### Challenge 13: Target Encoding with Global Means
* **Scenario:** A practitioner replaces categorical city names with the average default rate for each city computed across the entire dataset: `city_encoded = df.groupby('city')['target'].transform('mean')`.
* **Verdict:** **YES, SEVERE TARGET LEAKAGE.**
* **Why:** The feature directly injects holdout target values into the training representations.
* **Remedy:** Fit target encoders strictly within training folds, applying smoothing and out-of-fold calculation (`TargetEncoder(cv=5)`).

---
### Challenge 14: Oversampling (SMOTE) Before Splitting
* **Scenario:** Faced with 98% / 2% class imbalance, an analyst runs SMOTE on the full dataset to generate synthetic minority samples, then performs `train_test_split()`.
* **Verdict:** **YES, SYNTHETIC DATA LEAKAGE.**
* **Why:** SMOTE creates synthetic samples by interpolating between nearest neighbors. When applied globally, synthetic samples blend training and test points, creating near-identical twins across the train/test boundary.
* **Remedy:** Apply SMOTE strictly to `X_train` after splitting. The test set must remain untouched and reflect the true population base rate.

---
### Challenge 15: Cross-Validation After Preprocessing Outside the Loop
* **Scenario:** A team runs `X_scaled = StandardScaler().fit_transform(X)`, then executes `cross_val_score(model, X_scaled, y, cv=5)`.
* **Verdict:** **YES, CROSS-VALIDATION LEAKAGE.**
* **Why:** In each of the 5 iterations, the validation fold contributed to the mean and standard deviation of `X_scaled`.
* **Remedy:** Pass a `Pipeline([('scaler', StandardScaler()), ('model', model)])` to `cross_val_score`.
"""))

    # Section 62: Preprocessing Debugging Exercises
    cells.append(('markdown', """# 62. 15 Preprocessing Debugging Exercises

Below are 15 real-world code defects frequently encountered in data science pipelines. Each defect is presented in a structured troubleshooting format:
```text
Broken Code
    ↓
Error / Problem
    ↓
Why It Occurs
    ↓
Correct Code
    ↓
Explanation
```
"""))

    # Debugging 1 to 5
    cells.append(('markdown', """---
### Debugging 1: Re-Fitting Scaler on Test Data
```python
# BROKEN CODE:
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test) # BUG!
```
* **Error / Problem:** Re-fitting on test data creates two different coordinate spaces. Test predictions become meaningless.
* **Why:** `fit_transform(X_test)` recalculates $\\mu$ and $\\sigma$ from the test set, breaking the mapping learned during training.
```python
# CORRECT CODE:
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)      # Correct: apply frozen training parameters
```
* **Explanation:** `transform()` applies the frozen $\\mu$ and $\\sigma$ learned from `X_train`.

---
### Debugging 2: Passing Missing Values to StandardScaler
```python
# BROKEN CODE:
raw_vals = np.array([[10.0], [np.nan], [30.0]])
scaler = StandardScaler()
scaled = scaler.fit_transform(raw_vals) # Raises ValueError in older versions or propagates NaNs
```
* **Error / Problem:** Missing values either cause an error or propagate NaNs through the scaled matrix.
* **Why:** Scaling formulas ($z = (x - \\mu) / \\sigma$) cannot resolve unobserved numbers.
```python
# CORRECT CODE:
from sklearn.pipeline import Pipeline
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
clean_scaled = pipe.fit_transform(raw_vals)
```
* **Explanation:** Always impute missing values before applying scaling transformers.

---
### Debugging 3: Unhandled Novel Category Crash
```python
# BROKEN CODE:
encoder = OneHotEncoder() # Default handle_unknown='error'
encoder.fit(pd.DataFrame({'dept': ['HR', 'Finance']}))
encoder.transform(pd.DataFrame({'dept': ['HR', 'Legal']})) # Crashes with ValueError!
```
* **Error / Problem:** `ValueError: Found unknown categories ['Legal'] in column 0 during transform`.
* **Why:** Default `OneHotEncoder` configuration raises an exception on encountering unseen levels.
```python
# CORRECT CODE:
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
encoder.fit(pd.DataFrame({'dept': ['HR', 'Finance']}))
safe_result = encoder.transform(pd.DataFrame({'dept': ['HR', 'Legal']}))
```
* **Explanation:** `handle_unknown='ignore'` outputs zeros for novel categories without crashing.

---
### Debugging 4: Inconsistent Dummy Columns Between Train and Test
```python
# BROKEN CODE:
X_train_dummies = pd.get_dummies(X_train['city'])
X_test_dummies = pd.get_dummies(X_test['city'])
# X_train_dummies has 50 columns; X_test_dummies has 42 columns!
```
* **Error / Problem:** Dimensionality mismatch error when calling `model.predict(X_test_dummies)`.
* **Why:** `pd.get_dummies()` only creates columns for categories present in that specific DataFrame.
```python
# CORRECT CODE:
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_train_ohe = encoder.fit_transform(X_train[['city']])
X_test_ohe = encoder.transform(X_test[['city']]) # Guarantees identical column count!
```
* **Explanation:** Scikit-learn's `OneHotEncoder` maintains fixed column dimensions across splits.

---
### Debugging 5: Applying StandardScaler to One-Hot Encoded Columns
```python
# BROKEN CODE:
full_matrix = np.hstack([scaled_numerics, ohe_dummies])
final_scaled = StandardScaler().fit_transform(full_matrix) # BUG!
```
* **Error / Problem:** Binary columns become negative z-scores; sparsity is destroyed, and feature interpretability is lost.
* **Why:** Standardization centers dummy $0/1$ flags around negative means (e.g., $-0.15$), destroying binary interpretability.
```python
# CORRECT CODE:
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(sparse_output=False), cat_cols)
])
```
* **Explanation:** Use `ColumnTransformer` to apply `StandardScaler` only to continuous numeric columns.
"""))

    # Debugging 6 to 10
    cells.append(('markdown', """---
### Debugging 6: Misordered Pipeline Steps (Scale Before Impute)
```python
# BROKEN CODE:
broken_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('imputer', SimpleImputer(strategy='median'))
])
```
* **Error / Problem:** `StandardScaler` encounters NaNs and raises errors or produces invalid parameters.
* **Why:** Imputation must precede scaling so that complete data is available for calculating $\\mu$ and $\\sigma$.
```python
# CORRECT CODE:
correct_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
```
* **Explanation:** Order matters: Imputation $\\to$ Scaling $\\to$ Estimator.

---
### Debugging 7: Alphabetical Corruption in OrdinalEncoder
```python
# BROKEN CODE:
# Natural order: High School < Bachelor < Master < PhD
ord_enc = OrdinalEncoder() # Auto-sorts alphabetically!
ranks = ord_enc.fit_transform(pd.DataFrame({'edu': ['High School', 'Bachelor', 'Master', 'PhD']}))
# Results in: Bachelor=0, High School=1, Master=2, PhD=3!
```
* **Error / Problem:** Education ranks are scrambled; Bachelor is treated as lower than High School.
* **Why:** Unconfigured `OrdinalEncoder` sorts strings alphabetically.
```python
# CORRECT CODE:
ord_enc = OrdinalEncoder(categories=[['High School', 'Bachelor', 'Master', 'PhD']])
ranks = ord_enc.fit_transform(pd.DataFrame({'edu': ['High School', 'Bachelor', 'Master', 'PhD']}))
```
* **Explanation:** Always provide the explicit category hierarchy via `categories=[...]`.

---
### Debugging 8: Log Transform on Zero or Negative Values
```python
# BROKEN CODE:
raw_income = np.array([0.0, 50000.0, 100000.0])
log_income = np.log(raw_income) # Produces [-inf, 10.82, 11.51]!
```
* **Error / Problem:** Evaluates to $-\\infty$, corrupting matrix calculations and causing downstream model crashes.
* **Why:** The natural logarithm $\\ln(0)$ is mathematically undefined ($-\\infty$).
```python
# CORRECT CODE:
log_income = np.log1p(raw_income) # ln(1 + 0) = ln(1) = 0.0
```
* **Explanation:** `np.log1p(x)` handles non-negative values ($x \\ge 0$) cleanly by calculating $\\ln(1 + x)$.

---
### Debugging 9: Box-Cox on Zero or Negative Features
```python
# BROKEN CODE:
pt = PowerTransformer(method='box-cox')
pt.fit([[0.0], [10.0], [20.0]]) # Crashes with ValueError!
```
* **Error / Problem:** `ValueError: The Box-Cox transformation can only be applied to strictly positive data`.
* **Why:** Box-Cox requires strictly positive inputs ($x > 0$).
```python
# CORRECT CODE:
pt = PowerTransformer(method='yeo-johnson') # Supports zero and negative values
pt.fit([[0.0], [10.0], [20.0]])
```
* **Explanation:** Yeo-Johnson generalizes Box-Cox to accommodate zero and negative observations.

---
### Debugging 10: Identifier Column Fed Directly to Decision Tree
```python
# BROKEN CODE:
X_train['cust_id_num'] = X_train['customer_id'].astype('category').cat.codes
model = DecisionTreeClassifier().fit(X_train[['cust_id_num', 'income']], y_train)
```
* **Error / Problem:** Severe overfitting; the decision tree splits on arbitrary ID thresholds.
* **Why:** Customer IDs are arbitrary index strings with no causal relationship to the target.
```python
# CORRECT CODE:
# Drop customer_id from X; retain separately for tracking
X_train_model = X_train.drop(columns=['customer_id'])
model = DecisionTreeClassifier().fit(X_train_model, y_train)
```
* **Explanation:** Identifiers must not be treated as predictive features.
"""))

    # Debugging 11 to 15
    cells.append(('markdown', """---
### Debugging 11: Fitting SMOTE on Test Data
```python
# BROKEN CODE:
from imblearn.over_sampling import SMOTE
sm = SMOTE()
X_res, y_res = sm.fit_resample(X, y) # Resampling before splitting!
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
```
* **Error / Problem:** Synthetic samples bridge training and test partitions, inflating holdout metrics.
* **Why:** SMOTE interpolates between nearest neighbors across the entire dataset.
```python
# CORRECT CODE:
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y)
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train) # Resample TRAIN ONLY
```
* **Explanation:** The test set must retain its true natural population distribution.

---
### Debugging 12: SciPy CSR Sparse Matrix Passed to Algorithm Expecting Dense
```python
# BROKEN CODE:
encoder = OneHotEncoder(sparse_output=True)
sparse_mat = encoder.fit_transform(df[['city']])
import seaborn as sns
sns.heatmap(sparse_mat) # TypeError: sparse matrix not supported!
```
* **Error / Problem:** `TypeError: Sparse arrays/matrices are not supported`.
* **Why:** Many visualization and metric tools require dense NumPy arrays.
```python
# CORRECT CODE:
dense_mat = sparse_mat.toarray()
sns.heatmap(dense_mat[:10, :10])
```
* **Explanation:** Call `.toarray()` on SciPy sparse matrices when passing to libraries that do not support sparse format.

---
### Debugging 13: Passing 1D Array to Transformer
```python
# BROKEN CODE:
scaler = StandardScaler()
scaler.fit(df['income']) # Raises ValueError!
```
* **Error / Problem:** `ValueError: Expected 2D array, got 1D array instead`.
* **Why:** Scikit-learn transformers expect a 2D matrix of shape `(n_samples, n_features)`.
```python
# CORRECT CODE:
scaler.fit(df[['income']]) # Pass DataFrame or 2D slice: shape (n_samples, 1)
```
* **Explanation:** Use double brackets `[['income']]` or `.values.reshape(-1, 1)` to pass a 2D array.

---
### Debugging 14: ColumnTransformer Omitting Dropped Features
```python
# BROKEN CODE:
# remainder defaults to 'drop' in ColumnTransformer
ct = ColumnTransformer([
    ('num', StandardScaler(), ['age', 'income'])
])
# Features not in ['age', 'income'] silently disappear!
```
* **Error / Problem:** Unlisted features are dropped without warning.
* **Why:** The default setting for `ColumnTransformer` is `remainder='drop'`.
```python
# CORRECT CODE:
ct = ColumnTransformer([
    ('num', StandardScaler(), ['age', 'income'])
], remainder='passthrough') # Or explicitly list all column treatments
```
* **Explanation:** Set `remainder='passthrough'` if you want unlisted columns preserved, or list all columns explicitly.

---
### Debugging 15: Target Scaled Along with Predictors
```python
# BROKEN CODE:
df_scaled = StandardScaler().fit_transform(df[['feature_1', 'feature_2', 'target_y']])
X = df_scaled[:, :2]
y = df_scaled[:, 2] # Target scaled using global variance!
```
* **Error / Problem:** Target distribution leaks into feature scaling, and target values lose their original scale.
* **Why:** Features and target must be separated before applying any preprocessing.
```python
# CORRECT CODE:
X = df[['feature_1', 'feature_2']]
y = df['target_y']
X_tr, X_te, y_tr, y_te = train_test_split(X, y)
scaler = StandardScaler()
X_tr_scaled = scaler.fit_transform(X_tr)
X_te_scaled = scaler.transform(X_te)
```
* **Explanation:** Isolate $X$ and $y$ first, split second, and scale features third.
"""))

    return cells
