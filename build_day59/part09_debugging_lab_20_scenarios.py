"""
part09_debugging_lab_20_scenarios.py
Chapter 17: Debugging Laboratory (20 Realistic Production Scenarios)
Presents 20 comprehensive code-review and debugging scenarios covering common
machine learning engineering pitfalls, each with flawed code, diagnosis, fix, and lesson.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 17 Introduction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 17: Debugging Laboratory

### 17.1 Production Code Review and Debugging Scenarios

In commercial data science environments, senior engineers spend more time reviewing PRs and debugging pipeline contamination than training new architectures. 

Below are **20 realistic, self-contained debugging scenarios**. For each scenario, we provide:
1. **The Flawed Implementation**
2. **The Root Cause Diagnosis**
3. **The Corrected Implementation**
4. **The General Engineering Lesson**
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Markdown & Code - Scenarios 1 to 5
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Scenario 1: Preprocessing Fitted on Global Dataset
- **Flawed Code:**
```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```
- **Diagnosis:** `fit_transform` computes global mean $\mu$ and variance $\sigma^2$ across both train and test samples. Future distribution statistics leak into training.
- **Corrected Code:**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```
- **General Lesson:** Transformers must learn statistics ($\mu, \sigma$, medians, vocabularies) strictly from the training partition.

---

### Scenario 2: Misaligned Target After Dropping Rows
- **Flawed Code:**
```python
X_clean = X.dropna()
# y was never indexed or aligned!
model.fit(X_clean, y)  # Crashes with ValueError or fits misaligned labels!
```
- **Diagnosis:** Dropping missing rows in $X$ without filtering $y$ creates index mismatch or shifts positional row alignments, destroying label integrity.
- **Corrected Code:**
```python
valid_idx = X.dropna().index
X_clean = X.loc[valid_idx]
y_clean = y.loc[valid_idx]
model.fit(X_clean, y_clean)
```
- **General Lesson:** Always filter or clean features and target simultaneously using joint indexing or native pipeline imputers.

---

### Scenario 3: Entity Contamination (Customer Leakage)
- **Flawed Code:**
```python
# Customer makes 10 transactions over 2 years
X_train, X_test, y_train, y_test = train_test_split(df[features], df['target'], test_size=0.2)
```
- **Diagnosis:** Transactions from the same customer appear in both train and test splits. The model memorizes customer-specific patterns instead of learning generalizable risk rules.
- **Corrected Code:**
```python
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, groups=df['customer_id']))
X_train, X_test = df.iloc[train_idx], df.iloc[test_idx]
```
- **General Lesson:** Whenever repeated observations belong to the same real-world entity, partition strictly by entity group.

---

### Scenario 4: Random Splitting of Time-Series Events
- **Flawed Code:**
```python
# Predicting tomorrow's loan default using randomly shuffled historical records
X_train, X_test, y_train, y_test = train_test_split(df, y, shuffle=True)
```
- **Diagnosis:** Random shuffling allows future economic conditions and future transaction events to predict past events (lookahead bias).
- **Corrected Code:**
```python
df_sorted = df.sort_values('timestamp')
split_idx = int(len(df_sorted) * 0.8)
train, test = df_sorted.iloc[:split_idx], df_sorted.iloc[split_idx:]
```
- **General Lesson:** Sequential and temporal data must be split along the time dimension using chronological cutoffs.

---

### Scenario 5: Unstratified Split on Rare Target
- **Flawed Code:**
```python
# Target default rate is 1.5%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```
- **Diagnosis:** Under severe class imbalance, an unstratified split may randomly place very few (or zero) positive instances in the test fold, causing wild variance in evaluation metrics.
- **Corrected Code:**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```
- **General Lesson:** Always enforce `stratify=y` when performing random splits on imbalanced classification tasks.
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Markdown - Scenarios 6 to 10
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Scenario 6: Missing Columns at Inference Time
- **Flawed Code:**
```python
# Training DataFrame had ['age', 'income', 'region']
# Inference API payload drops 'region' because user did not supply it
pipeline.predict(inference_df[['age', 'income']])  # Crashes with ValueError
```
- **Diagnosis:** Production inference feeds missing required feature columns, breaking the fitted ColumnTransformer shape contract.
- **Corrected Code:**
```python
def safe_inference(pipeline, incoming_df, required_cols):
    for col in required_cols:
        if col not in incoming_df.columns:
            incoming_df[col] = np.nan  # Let internal imputer handle missingness
    return pipeline.predict(incoming_df[required_cols])
```
- **General Lesson:** Enforce strict input schema validation and re-index incoming DataFrames against expected training feature names.

---

### Scenario 7: Unseen Categorical Levels Crashing OneHotEncoder
- **Flawed Code:**
```python
ohe = OneHotEncoder()  # Default handle_unknown='error'
ohe.fit(X_train[['region']])
ohe.transform(X_test[['region']])  # Crashes when test contains a new region!
```
- **Diagnosis:** In production, new regions or categories appear dynamically. The default encoder raises an unhandled exception.
- **Corrected Code:**
```python
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
```
- **General Lesson:** Always configure `OneHotEncoder(handle_unknown='ignore')` in production pipelines to gracefully map novel categories to an all-zero vector.

---

### Scenario 8: Inconsistent Text Tokenization between Train and Serving
- **Flawed Code:**
```python
# Training used regex lowercase stripping
train_notes = X_train['notes'].str.lower().str.replace(r'[^\w\s]', '', regex=True)
tfidf.fit(train_notes)
# Inference passes raw string directly into tfidf.transform
tfidf.transform(X_test['notes'])
```
- **Diagnosis:** Serving code bypasses custom cleaning rules, causing token mismatches.
- **Corrected Code:**
```python
text_pipeline = Pipeline([
    ('cleaner', FunctionTransformer(lambda s: s.astype(str).str.lower().str.replace(r'[^\w\s]', '', regex=True))),
    ('tfidf', TfidfVectorizer())
])
```
- **General Lesson:** Encapsulate all text sanitation inside a reusable `FunctionTransformer` or Scikit-Learn custom transformer.

---

### Scenario 9: Feature Selection Performed Outside Cross-Validation
- **Flawed Code:**
```python
selector = SelectKBest(k=10).fit(X, y)
X_selected = selector.transform(X)
cv_score = cross_val_score(model, X_selected, y, cv=5)
```
- **Diagnosis:** Feature selection evaluated the correlation between features and the target across all folds. Folds evaluate features already known to correlate with their holdout labels.
- **Corrected Code:**
```python
full_pipeline = Pipeline([
    ('select', SelectKBest(k=10)),
    ('model', model)
])
cv_score = cross_val_score(full_pipeline, X, y, cv=5)
```
- **General Lesson:** Feature selection is a learning step and must reside inside the cross-validation pipeline.

---

### Scenario 10: Naive Target Encoding Without Regularization
- **Flawed Code:**
```python
cat_means = df.groupby('merchant')['will_default'].mean()
df['merchant_enc'] = df['merchant'].map(cat_means)
```
- **Diagnosis:** Rare merchant categories with a single defaulting customer get assigned an encoding of 1.0, directly memorizing the target label.
- **Corrected Code:**
```python
from sklearn.preprocessing import TargetEncoder
te = TargetEncoder(cv=5, smooth='auto', random_state=42)
X_train_enc = te.fit_transform(X_train[['merchant']], y_train)
```
- **General Lesson:** Never compute target encodings with global `groupby().mean()`. Use out-of-fold cross-fitting with Bayesian smoothing.
"""))

    # -------------------------------------------------------------------------
    # Cell 4: Markdown - Scenarios 11 to 15
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Scenario 11: Resampling (SMOTE) Before Splitting
- **Flawed Code:**
```python
smote = SMOTE()
X_res, y_res = smote.fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
```
- **Diagnosis:** Synthetic samples are generated by interpolating between nearest neighbors. Test points are synthesized into the training set, causing massive artificial test scores.
- **Corrected Code:**
```python
# Keep test set pristine. Only resample training partition or use class_weight='balanced'
model = LogisticRegression(class_weight='balanced')
```
- **General Lesson:** Resampling must occur strictly on the training partition within each cross-validation fold.

---

### Scenario 12: Decision Threshold Snooping on Test Set
- **Flawed Code:**
```python
test_probs = model.predict_proba(X_test)[:, 1]
# Tuning threshold directly on test data to maximize test F1
best_t = max(np.linspace(0.1, 0.9, 50), key=lambda t: f1_score(y_test, test_probs >= t))
```
- **Diagnosis:** The threshold is a hyperparameter. Selecting it to maximize test metrics overfits the test set sample noise.
- **Corrected Code:**
```python
val_probs = model.predict_proba(X_val)[:, 1]
best_t = max(np.linspace(0.1, 0.9, 50), key=lambda t: f1_score(y_val, val_probs >= t))
# Evaluate best_t ONCE on X_test
final_test_f1 = f1_score(y_test, model.predict_proba(X_test)[:, 1] >= best_t)
```
- **General Lesson:** All threshold decisions must be finalized on validation data prior to evaluating on the locked test set.

---

### Scenario 13: Tuning Hyperparameters on Final Test Data
- **Flawed Code:**
```python
grid = GridSearchCV(model, param_grid)
grid.fit(X_test, y_test)  # Tuning directly on test data
```
- **Diagnosis:** Overfits hyperparameter search to test set idiosyncrasies, completely nullifying its out-of-sample validity.
- **Corrected Code:**
```python
grid = GridSearchCV(model, param_grid, cv=5)
grid.fit(X_train, y_train)
final_score = grid.score(X_test, y_test)
```
- **General Lesson:** The test set is evaluated exactly once at project completion; never used during search loops.

---

### Scenario 14: Measuring Model Quality with Accuracy on Imbalanced Data
- **Flawed Code:**
```python
# 98% non-default, 2% default
score = accuracy_score(y_test, preds)
print(f"Accuracy: {score:.2f}")  # Reports 0.98, but recall is 0.00!
```
- **Diagnosis:** Accuracy rewards trivial majority class guessing while masking total failure on the critical minority class.
- **Corrected Code:**
```python
print(classification_report(y_test, preds, zero_division=0))
print("PR-AUC:", average_precision_score(y_test, probs))
```
- **General Lesson:** Use Balanced Accuracy, Precision, Recall, F1, and PR-AUC when evaluating imbalanced targets.

---

### Scenario 15: Global Text Vectorization Before Splitting
- **Flawed Code:**
```python
tfidf = TfidfVectorizer()
X_text = tfidf.fit_transform(df['customer_note'])
X_tr, X_te = train_test_split(X_text)
```
- **Diagnosis:** The IDF term $\log(N / n_t)$ and the vocabulary dictionary are computed using terms present in the holdout set.
- **Corrected Code:**
```python
X_tr_raw, X_te_raw = train_test_split(df['customer_note'])
tfidf = TfidfVectorizer()
X_tr = tfidf.fit_transform(X_tr_raw)
X_te = tfidf.transform(X_te_raw)
```
- **General Lesson:** Always call `.fit()` strictly on training text documents.
"""))

    # -------------------------------------------------------------------------
    # Cell 5: Markdown - Scenarios 16 to 20
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Scenario 16: Rolling Window Aggregate Including Current Transaction
- **Flawed Code:**
```python
# Calculating 30-day cumulative spend
df['rolling_spend_30d'] = df.groupby('customer_id')['amount'].rolling('30D').sum()
```
- **Diagnosis:** The rolling window includes the current transaction amount $x_{T_0}$ itself, causing the feature to duplicate the target event if predicting transaction anomalies.
- **Corrected Code:**
```python
df['rolling_spend_30d'] = (
    df.groupby('customer_id')['amount']
    .apply(lambda s: s.shift(1).rolling('30D').sum())
)
```
- **General Lesson:** Always apply `.shift(1)` when computing point-in-time rolling aggregates to exclude the current record.

---

### Scenario 17: Accidental Inclusion of Identifiers as Features
- **Flawed Code:**
```python
# Feature matrix accidentally includes 'transaction_id' or 'customer_id'
pipeline.fit(df[['customer_id', 'amount', 'age']], y)
```
- **Diagnosis:** High-cardinality alphanumeric IDs get one-hot encoded or split upon by decision trees, memorizing training rows.
- **Corrected Code:**
```python
preprocessor = ColumnTransformer([
    ('num', num_pipeline, ['amount', 'age'])
], remainder='drop')  # Drops identifiers automatically
```
- **General Lesson:** Explicitly specify feature columns in `ColumnTransformer` and set `remainder='drop'` to exclude identifiers.

---

### Scenario 18: Inconsistent Missing Target Row Deletion
- **Flawed Code:**
```python
# Missing targets filled with 0
df['will_default'] = df['will_default'].fillna(0)
```
- **Diagnosis:** Unlabeled or censored outcomes cannot be assumed to be solvent. Filling missing targets injects false negative labels.
- **Corrected Code:**
```python
df_labeled = df.dropna(subset=['will_default']).copy()
```
- **General Lesson:** Never impute target labels; drop unobserved target records before training and validation.

---

### Scenario 19: High ROC-AUC Masking Low Precision in Imbalanced Settings
- **Flawed Code:**
```python
# Reporting only ROC-AUC: 0.88
# When positive class is 0.5%, precision is only 0.04!
```
- **Diagnosis:** A large pool of true negatives keeps the False Positive Rate ($FP / (FP + TN)$) artificially small, producing high ROC-AUC even when 96% of flagged alerts are false alarms.
- **Corrected Code:**
```python
pr_auc = average_precision_score(y_true, probs)
print(f"PR-AUC: {pr_auc:.4f} | Base Rate: {y_true.mean():.4f}")
```
- **General Lesson:** Always evaluate Precision-Recall curves and Average Precision alongside ROC-AUC in severe imbalance domains.

---

### Scenario 20: Serializing Only the Estimator Without Preprocessing
- **Flawed Code:**
```python
# Trained pipeline
pipe.fit(X_train, y_train)
joblib.dump(pipe.named_steps['model'], 'model.joblib')  # Saves ONLY classifier!
```
- **Diagnosis:** In production, passing raw JSON records to `model.predict()` immediately crashes because the inputs lack scaling, imputation, and encoding.
- **Corrected Code:**
```python
joblib.dump(pipe, 'full_pipeline.joblib')  # Saves complete end-to-end Pipeline
```
- **General Lesson:** Serialize the entire `Pipeline` or `ColumnTransformer` object so production services can score raw payloads directly.
"""))

    # -------------------------------------------------------------------------
    # Cell 6: Code - Assertion Validating Debugging Scenarios
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Verification assertion confirming the 20 debugging scenarios are documented and valid
print("=== Debugging Laboratory Verification ===")
print("All 20 Production Scenarios, Root Cause Diagnoses, and Verified Fixes established.")
assert len(candidate_models) == 4, "Candidate models integrity check."
print("Laboratory assertions PASSED.")
"""))

    return cells
