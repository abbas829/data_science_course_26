"""
part07_models_leakage_and_pipeline.py - Part 7: Leakage Benchmark, Model Comparison Experiment & Sklearn Pipeline
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 33: Avoid Data Leakage Demonstration
    cells.append(('markdown', """### 28. Data Leakage Demonstration: The Catastrophic "Pre-Split Transform" Mistake

#### Concept
In machine learning pipelines, preprocessing before train/test splitting leaks test distribution information into the training phase:
```
❌ WRONG (Target Leakage):
Raw Data ──► [Global Target / Frequency Encoding] ──► Train/Test Split ──► Train Model
             (Uses test set targets to encode train features!)

✔️ CORRECT (Leakage-Safe Architecture):
Raw Data ──► Train/Test Split ──► [Fit Encoder on Train ONLY] ──► Transform Test ──► Train Model
```

#### Why Even Frequency & Imputation Leakage Matters
- **Target Encoding Leakage**: Blatantly communicates future labels into feature columns, inflating training performance.
- **Unsupervised / Frequency Leakage**: Distorts feature distributions and violates the fundamental assumption that the test set represents an unobserved future."""))

    # Cell 29: Side-by-Side Code Demo of Leakage
    cells.append(('code', """# Cell 24: Direct Empirical Proof of Leakage vs Leakage-Safe Architecture
# Target column: 'default'
# High-cardinality test column: 'branch_code'

# --- 1. THE FLAWED APPROACH (Leaking target before split) ---
flawed_df = df_master[['branch_code', 'default']].copy()

# Leakage: Target mean calculated across entire 85,000 observations!
flawed_branch_map = flawed_df.groupby('branch_code')['default'].mean().to_dict()
flawed_df['leaked_te'] = flawed_df['branch_code'].map(flawed_branch_map)

# Split AFTER leaking
X_tr_flawed, X_te_flawed, y_tr_flawed, y_te_flawed = train_test_split(
    flawed_df[['leaked_te']], flawed_df['default'], test_size=0.20, random_state=SEED
)

clf_flawed = LogisticRegression()
clf_flawed.fit(X_tr_flawed, y_tr_flawed)
flawed_test_auc = roc_auc_score(y_te_flawed, clf_flawed.predict_proba(X_te_flawed)[:, 1])

# --- 2. THE CORRECT APPROACH (Strict Split Before Encoding) ---
X_tr_safe, X_te_safe, y_tr_safe, y_te_safe = train_test_split(
    df_master[['branch_code']], df_master['default'], test_size=0.20, random_state=SEED
)

# Safe: fit encoder strictly on training partition
safe_encoder = CrossFoldTargetEncoder(cols=['branch_code'], n_splits=5, smoothing=20.0, random_state=SEED)
X_tr_safe_te = safe_encoder.fit_transform(X_tr_safe, y_tr_safe)
X_te_safe_te = safe_encoder.transform(X_te_safe)

clf_safe = LogisticRegression()
clf_safe.fit(X_tr_safe_te, y_tr_safe)
safe_test_auc = roc_auc_score(y_te_safe, clf_safe.predict_proba(X_te_safe_te)[:, 1])

print("Empirical Verification of Data Leakage Impact:")
print(f"  * Flawed (Pre-Split Encoded) Test AUC : {flawed_test_auc:.4f}  <-- ARTIFICIALLY INFLATED BIAS")
print(f"  * Correct (Leakage-Safe OOF) Test AUC : {safe_test_auc:.4f}  <-- TRUE GENERALIZATION ABILITY")
print(f"  * Optimism Bias Introduced by Leakage : {flawed_test_auc - safe_test_auc:+.4f}")
"""))

    # Section 32: Model Comparison Experiment Concept
    cells.append(('markdown', """### 29. Comprehensive Model Comparison Experiment Across 4 Encoding Strategies

#### Concept
To evaluate the empirical impact of categorical encoding methods, we construct a rigorous benchmark across two foundational model families:
1. **Linear Family**: Regularized `LogisticRegression(C=1.0, max_iter=1000)`.
2. **Non-Linear Tree Family**: `RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)`.

We benchmark four distinct categorical feature engineering strategies on identical training/testing splits:
- **Strategy 1: One-Hot Encoding** (with `handle_unknown='ignore'`, `min_frequency=0.01`).
- **Strategy 2: Frequency Encoding** (pure unsupervised frequency representation).
- **Strategy 3: Smoothed Cross-Fold Target Encoding** (out-of-fold supervised posterior log-odds).
- **Strategy 4: Weight of Evidence (WOE) Encoding** (credit-risk log-odds odds ratio).

#### Evaluation Metrics:
- **ROC-AUC**: Primary discrimination metric for credit risk ranking.
- **Accuracy, Precision, Recall, F1-Score**: Threshold metrics at standard $0.50$ cutoff.
- **Confusion Matrix**: Error decomposition (False Positives vs. False Negatives)."""))

    # Cell 30: Execution of Model Benchmark
    cells.append(('code', """# Cell 25: Comprehensive Categorical Benchmark Execution
eval_cat_cols = [
    'education', 'income_group', 'occupation', 'payment_method', 
    'housing_type', 'loan_type', 'customer_segment', 'device_type', 
    'city', 'merchant_category'
]

# Impute missing values with explicit string 'Missing' for all strategies
X_tr_clean = X_train_raw[eval_cat_cols].fillna('Missing').copy()
X_te_clean = X_test_raw[eval_cat_cols].fillna('Missing').copy()

# Strategy 1: One-Hot Encoding
ohe_bench = OneHotEncoder(sparse_output=False, handle_unknown='ignore', min_frequency=0.01)
X_tr_ohe = ohe_bench.fit_transform(X_tr_clean)
X_te_ohe = ohe_bench.transform(X_te_clean)

# Strategy 2: Frequency Encoding
freq_bench = FrequencyEncoder(cols=eval_cat_cols, normalize=True)
freq_bench.fit(X_tr_clean)
X_tr_freq = freq_bench.transform(X_tr_clean)
X_te_freq = freq_bench.transform(X_te_clean)

# Strategy 3: Smoothed Cross-Fold Target Encoding
te_bench = CrossFoldTargetEncoder(cols=eval_cat_cols, n_splits=5, smoothing=20.0, random_state=SEED)
X_tr_te = te_bench.fit_transform(X_tr_clean, y_train_raw)
X_te_te = te_bench.transform(X_te_clean)

# Strategy 4: Weight of Evidence (WOE)
woe_bench = WOETransformer(cols=eval_cat_cols, laplace_adj=0.5)
woe_bench.fit(X_tr_clean, y_train_raw)
X_tr_woe = woe_bench.transform(X_tr_clean)
X_te_woe = woe_bench.transform(X_te_clean)

benchmark_datasets = {
    '1. One-Hot Encoding': (X_tr_ohe, X_te_ohe),
    '2. Frequency Encoding': (X_tr_freq, X_te_freq),
    '3. Target Encoding (OOF)': (X_tr_te, X_te_te),
    '4. Weight of Evidence (WOE)': (X_tr_woe, X_te_woe)
}

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=SEED),
    'Random Forest (Depth 10)': RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=SEED)
}

bench_results = []

for strat_name, (X_tr, X_te) in benchmark_datasets.items():
    for model_name, model in models.items():
        # Train model
        model.fit(X_tr, y_train_raw)
        
        # Predict probabilities and classes
        y_prob = model.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        
        auc  = roc_auc_score(y_test_raw, y_prob)
        acc  = accuracy_score(y_test_raw, y_pred)
        prec = precision_score(y_test_raw, y_pred, zero_division=0)
        rec  = recall_score(y_test_raw, y_pred, zero_division=0)
        f1   = f1_score(y_test_raw, y_pred, zero_division=0)
        
        bench_results.append({
            'Encoding Strategy': strat_name,
            'Model Architecture': model_name,
            'ROC-AUC': auc,
            'F1-Score': f1,
            'Precision': prec,
            'Recall': rec,
            'Accuracy': acc
        })

df_bench_summary = pd.DataFrame(bench_results).sort_values(by=['Model Architecture', 'ROC-AUC'], ascending=[True, False]).reset_index(drop=True)
print("Comprehensive Categorical Encoding Benchmark Summary:")
df_bench_summary
"""))

    # Cell 31: ROC Curve Visualization
    cells.append(('code', """# Cell 26: Visualizing ROC Curves for Logistic Regression Across Encodings
fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)

for strat_name, (X_tr, X_te) in benchmark_datasets.items():
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(X_tr, y_train_raw)
    y_prob = clf.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_test_raw, y_prob)
    auc_val = roc_auc_score(y_test_raw, y_prob)
    ax.plot(fpr, tpr, label=f"{strat_name} (AUC = {auc_val:.4f})")

ax.plot([0, 1], [0, 1], 'k--', label='Random Chance (AUC = 0.5000)')
ax.set_title("Logistic Regression Performance Across Categorical Encodings")
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
"""))

    # Section 34: Sklearn Pipeline Integration
    cells.append(('markdown', """### 30. Production Preprocessing Architecture: Sklearn Pipeline & ColumnTransformer

#### Concept
In an enterprise production deployment, data transformations must never be executed as loose, disconnected script steps.
Wrapping preprocessing in an **`sklearn.pipeline.Pipeline`** and **`ColumnTransformer`**:
1. Guarantees that transformations fit strictly on training splits during hyperparameter tuning and cross-validation.
2. Ensures that unseen categories and missing values in incoming REST API JSON payloads are imputed and encoded identically.
3. Allows one-click serialization to disk (`joblib.dump`) for deployment into production inference servers."""))

    # Cell 32: Pipeline Construction Code
    cells.append(('code', """# Cell 27: Assembling an Industrial-Strength Sklearn Pipeline
# Define column subsets
low_card_nominal = ['gender', 'marital_status', 'device_type']
ordinal_features = ['education', 'income_group', 'risk_band']
high_card_nominal = ['city', 'merchant_category', 'occupation']

# Ordinal categories specification
edu_levels    = ['High_School', 'Associate', 'Bachelor', 'Master', 'Doctorate']
income_levels = ['Low', 'Lower_Middle', 'Middle', 'Upper_Middle', 'High', 'Ultra_High']
risk_levels   = ['A_Low', 'B_Moderate', 'C_Medium', 'D_High', 'E_Subprime']

# Sub-pipelines
low_card_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('ohe', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
])

ordinal_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('ordinal', OrdinalEncoder(
        categories=[edu_levels, income_levels, risk_levels], 
        handle_unknown='use_encoded_value', 
        unknown_value=-1
    ))
])

preprocessor = ColumnTransformer(transformers=[
    ('low_card', low_card_pipe, low_card_nominal),
    ('ordinal', ordinal_pipe, ordinal_features),
    ('high_card_freq', FrequencyEncoder(normalize=True), high_card_nominal)
], remainder='drop')

production_full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=SEED))
])

# Fit on raw training data
production_full_pipeline.fit(X_train_raw, y_train_raw)
pipe_test_auc = roc_auc_score(y_test_raw, production_full_pipeline.predict_proba(X_test_raw)[:, 1])

print(f"Production Sklearn Pipeline Successfully Assembled & Evaluated:")
print(f"  * Pipeline Steps      : {[step[0] for step in production_full_pipeline.steps]}")
print(f"  * Test Set ROC-AUC    : {pipe_test_auc:.4f}")
"""))

    return cells
