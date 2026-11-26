"""
part05_pipeline_design_and_baselines.py
Chapters 7 & 8: Design Leakage-Safe Preprocessing Pipelines and Establish Baselines Before Complex Models
Covers ColumnTransformer, Pipeline, text vectorization on training partitions, and benchmarking
DummyClassifier against LogisticRegression, RandomForestClassifier, and HistGradientBoostingClassifier.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 7 Introduction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 7: Design a Leakage-Safe Preprocessing Pipeline

### 7.1 The Preprocessing Challenge with Mixed Data Types

In real-world data science, features arrive in heterogeneous formats:
- **Continuous numericals** with outliers (`annual_income`, `account_balance`, `transaction_amount`).
- **Bounded discrete counts** (`customer_age`, `transaction_count_30d`, `customer_tenure_days`).
- **Low-cardinality categoricals** (`employment_type`, `region`, `account_type`, `merchant_category`).
- **Unstructured narrative text** (`customer_note`).

If transformations are applied ad-hoc using standalone functions or global pandas operations:
1. Future statistics leak into training folds.
2. Training and serving code diverge, leading to **train-serving skew**.
3. Unseen categorical levels in production cause catastrophic exceptions.

### 7.2 The Scikit-Learn `ColumnTransformer` & `Pipeline` Architecture

The standard engineering solution is Scikit-Learn's `ColumnTransformer` wrapped inside an outer `Pipeline`:
- **`ColumnTransformer`** applies type-specific transformers to explicit column subsets.
- **`Pipeline`** chains transformers and the final estimator into a unified object that encapsulates `fit`, `transform`, and `predict`.

```
                    ┌─── [Numerical Features]   ───> SimpleImputer ───> StandardScaler ──┐
                    │                                                                    │
Raw Input Data ────┼─── [Categorical Features] ───> SimpleImputer ───> OneHotEncoder ────┼───> Concatenate ───> Estimator
                    │                                                                    │
                    └─── [Text Notes]           ───> TfidfVectorizer ───────────────────┘
```
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Pipeline Construction & Fit
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Define feature groupings explicitly
numerical_cols = [
    'customer_age', 'annual_income', 'account_balance',
    'transaction_amount', 'transaction_count_30d', 'customer_tenure_days'
]

categorical_cols = [
    'employment_type', 'region', 'account_type', 'merchant_category'
]

# 1. Numerical Sub-Pipeline (Median imputation + Robust scaling for financial skew)
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# 2. Categorical Sub-Pipeline (Constant imputation + One-Hot with handle_unknown='ignore')
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 3. Unified ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ],
    remainder='drop'  # Safely drops IDs and timestamps
)

print("Preprocessor architecture constructed successfully:")
print(preprocessor)
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Markdown - Standalone Text Pipeline Example
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 7.3 Standalone Text Vectorization Pipeline

When text narratives (`customer_note`) are processed, the `TfidfVectorizer` learns an $n$-gram vocabulary and Inverse Document Frequency (IDF) weights:

$$\text{IDF}(t, \mathcal{D}) = \ln\left(\frac{1 + |\mathcal{D}|}{1 + |\{d \in \mathcal{D} : t \in d\}|}\right) + 1$$

If `TfidfVectorizer.fit()` is called on the entire dataset, vocabulary words and IDF weights from the test set contaminate the training representation. We demonstrate a safe, self-contained text classification pipeline where vectorization is strictly learned on training folds.
"""))

    # -------------------------------------------------------------------------
    # Cell 4: Code - Text Pipeline Demonstration
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Separate text classification validation
text_data = cleaned_df[['customer_note']].copy()
y_text = cleaned_df['will_default'].values

X_tr_txt, X_te_txt, y_tr_txt, y_te_txt = train_test_split(
    text_data['customer_note'], y_text, test_size=0.2, stratify=y_text, random_state=42
)

# Text-specific pipeline: TF-IDF + LogisticRegression
text_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=50, stop_words='english')),
    ('clf', LogisticRegression(random_state=42))
])

# Fit strictly on X_tr_txt
text_pipeline.fit(X_tr_txt, y_tr_txt)
txt_preds = text_pipeline.predict(X_te_txt)
txt_probs = text_pipeline.predict_proba(X_te_txt)[:, 1]

print("=== Text Pipeline Training Evaluation ===")
print(f"Learned Vocabulary Size: {len(text_pipeline.named_steps['tfidf'].vocabulary_)} tokens")
print(f"Test ROC-AUC:            {roc_auc_score(y_te_txt, txt_probs):.4f}")
print("Top 5 Learned Features:", list(text_pipeline.named_steps['tfidf'].vocabulary_.keys())[:5])
"""))

    # -------------------------------------------------------------------------
    # Cell 5: Markdown - Chapter 8 Introduction: Baselines
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 8: Establish Baselines Before Building Complex Models

### 8.1 Why a Dummy Baseline is Mandatory

In an imbalanced classification problem where 86% of customers do not default (`will_default = 0`), a trivial model that constantly predicts "Solvent" achieves an **86% Accuracy score**.
- A naive engineer might mistake 86% accuracy for a successful model.
- However, the model has **Recall = 0.00**, **Precision = 0.00**, and identifies **zero defaults**.

Therefore, the `DummyClassifier(strategy='most_frequent')` establishes the non-negotiable floor against which every candidate model must be justified.

### 8.2 Candidate Model Portfolio

We benchmark four diverse algorithms using the identical preprocessor and identical training/validation split:
1. **`DummyClassifier` (Baseline Floor):** Predicts the majority class.
2. **`LogisticRegression` (Linear Baseline):** Highly interpretable, well-calibrated probabilities, convex loss.
3. **`RandomForestClassifier` (Non-linear Bagging):** Captures non-linear interactions, robust to outliers, tree ensemble.
4. **`HistGradientBoostingClassifier` (Non-linear Boosting):** Fast histogram-based gradient boosting, high predictive capacity.
"""))

    # -------------------------------------------------------------------------
    # Cell 6: Code - Train and Benchmark Candidate Models
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Prepare a standardized 3-way split using GroupShuffleSplit on customer_id:
# 70% Train, 15% Validation, 15% Final Test
gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, dev_test_idx = next(gss_outer.split(X_clean, y_clean, groups=X_clean['customer_id']))

X_dev_train = X_clean.iloc[train_idx].copy()
y_dev_train = y_clean.iloc[train_idx].copy()
dev_test_pool = X_clean.iloc[dev_test_idx].copy()
y_dev_test_pool = y_clean.iloc[dev_test_idx].copy()

# Split remaining 30% equally into Validation (15%) and Final Test (15%)
gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_idx, test_idx = next(gss_inner.split(dev_test_pool, y_dev_test_pool, groups=dev_test_pool['customer_id']))

X_dev_val = dev_test_pool.iloc[val_idx].copy()
y_dev_val = y_dev_test_pool.iloc[val_idx].copy()
X_final_test = dev_test_pool.iloc[test_idx].copy()
y_final_test = y_dev_test_pool.iloc[test_idx].copy()

print(f"Dataset Partitions Established:")
print(f"Development Train Set: {len(X_dev_train):,} rows ({y_dev_train.mean():.4f} default rate)")
print(f"Development Val Set:   {len(X_dev_val):,} rows ({y_dev_val.mean():.4f} default rate)")
print(f"LOCKED Final Test Set: {len(X_final_test):,} rows ({y_final_test.mean():.4f} default rate)")

# Candidate Model Definitions
candidate_models = {
    'Dummy Classifier': DummyClassifier(strategy='most_frequent'),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
    'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=80, max_depth=8, random_state=42)
}

benchmark_results = []

for name, clf in candidate_models.items():
    # Construct complete pipeline
    pipeline = Pipeline([
        ('prep', preprocessor),
        ('model', clf)
    ])
    
    # Measure execution time
    t0 = time.time()
    pipeline.fit(X_dev_train, y_dev_train)
    fit_duration = time.time() - t0
    
    # Predict on Validation Set
    val_preds = pipeline.predict(X_dev_val)
    val_probs = pipeline.predict_proba(X_dev_val)[:, 1] if hasattr(pipeline, "predict_proba") else None
    
    # Compute metrics
    metrics = summarize_binary_metrics(y_dev_val, val_preds, val_probs, model_name=name)
    metrics['fit_seconds'] = round(fit_duration, 3)
    benchmark_results.append(metrics)

# Display comparative results table
benchmark_df = pd.DataFrame(benchmark_results).set_index('model')
print("\n=== Model Benchmark Comparison on Validation Set ===")
display(benchmark_df[['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc', 'fit_seconds']])
"""))

    return cells
