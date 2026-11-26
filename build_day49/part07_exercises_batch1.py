"""
part07_exercises_batch1.py
Section 49: 50 Original Practice Exercises (Batch 1: Exercises 1 to 25)
- Category 1: Architecture (Exercises 1 to 8)
- Category 2: Leakage Detection (Exercises 9 to 18)
- Category 3: Train/Test Design (Exercises 19 to 24)
- Category 4: Pipeline Construction Part 1 (Exercise 25)

Each exercise includes:
1. Objective
2. Problem
3. Starter code
4. Hint
5. Expected result
6. Complete solution
7. Explanation
8. Common mistake
9. Professional insight
"""

def get_cells():
    cells = []

    # Markdown: Exercise Header & Structure
    cells.append(('markdown', """---

## 49. 50 Original Practice Exercises (Integration Workshop)

Welcome to the comprehensive integration practice workshop. These 50 exercises test deep architectural decision-making, leakage detection, Scikit-Learn pipeline mechanics, cross-validation, and production data validation.

Every exercise adheres to a strict 9-point professional structure:
1. **Objective**: Specific skill being mastered.
2. **Problem**: Concrete technical challenge.
3. **Starter Code**: Skeletal template for your implementation.
4. **Hint**: Key conceptual clue.
5. **Expected Result**: Concrete quantitative or structural target.
6. **Complete Solution**: Fully executable, robust reference code.
7. **Explanation**: In-depth theoretical and architectural rationale.
8. **Common Mistake**: Frequent practitioner trap.
9. **Professional Insight**: Senior production perspective.
"""))

    # Exercises 1 to 8: Architecture
    exercises_batch1 = [
        # Ex 1
        {
            "num": 1,
            "category": "Architecture",
            "title": "Verifying Stateful vs Stateless Transformations",
            "obj": "Distinguish between stateful transformers that learn dataset statistics and stateless functions.",
            "prob": "Write a function `is_stateful_transformer(transformer)` that inspects a fitted Scikit-Learn transformer object and returns True if it learned parameters during fit(), or False if it is purely stateless.",
            "starter": "def is_stateful_transformer(transformer):\n    # TODO: Check for learned attributes ending with an underscore\n    pass",
            "hint": "Scikit-Learn estimators and stateful transformers store learned parameters in attributes with a trailing underscore (e.g. mean_, scale_, categories_), excluding double-underscore magic attributes.",
            "exp": "is_stateful_transformer(StandardScaler().fit(X_tr_proj[['age']])) -> True; is_stateful_transformer(FunctionTransformer(np.log1p)) -> False",
            "sol": """def is_stateful_transformer(transformer):
    attrs = dir(transformer)
    learned = [a for a in attrs if a.endswith('_') and not a.startswith('__') and not a.endswith('__')]
    return len(learned) > 0

# Verification
scl = StandardScaler().fit(X_tr_proj[['age']])
fn = FunctionTransformer(np.log1p)
print(f"StandardScaler stateful: {is_stateful_transformer(scl)}")
print(f"FunctionTransformer stateful: {is_stateful_transformer(fn)}")""",
            "expl": "Stateful transformers compute statistics from training samples (like empirical means or category sets) and must never touch out-of-fold data during cross-validation. Stateless functions (like mathematical log1p) have zero sample dependencies and no fitted parameters.",
            "mistake": "Assuming that all transformers inside a Pipeline must be stateful; FunctionTransformer is stateless and requires no fit parameter estimation.",
            "insight": "During pipeline serialization audits, checking for non-empty learned parameter sets verifies that your preprocessor was properly fitted before deployment."
        },
        # Ex 2
        {
            "num": 2,
            "category": "Architecture",
            "title": "Decoupling Ingestion Sanitization from Preprocessing",
            "obj": "Isolate record-level cleaning rules from statistical feature transformation pipelines.",
            "prob": "Construct a function `sanitize_raw_records(df)` that coerces invalid negative ages and credit scores outside [300, 850] to np.nan without dropping rows or computing imputation values.",
            "starter": "def sanitize_raw_records(df):\n    # TODO: Clean out-of-bounds records to NaN\n    pass",
            "hint": "Use np.where() or pd.Series.mask() to replace domain-violating values with np.nan at the ingestion stage.",
            "exp": "DataFrame with out-of-domain values replaced by NaN, preserving exact row count.",
            "sol": """def sanitize_raw_records(df):
    df_clean = df.copy()
    if 'age' in df_clean.columns:
        df_clean['age'] = np.where((df_clean['age'] < 18) | (df_clean['age'] > 100), np.nan, df_clean['age'])
    if 'credit_score' in df_clean.columns:
        df_clean['credit_score'] = np.where((df_clean['credit_score'] < 300) | (df_clean['credit_score'] > 850), np.nan, df_clean['credit_score'])
    return df_clean

test_df = pd.DataFrame({'age': [-5.0, 25.0, 150.0], 'credit_score': [250.0, 720.0, 990.0]})
print(sanitize_raw_records(test_df))""",
            "expl": "Data cleaning fixes physically impossible records by converting them to valid missing representations (NaN). Imputation belongs to the downstream statistical preprocessing pipeline fitted strictly on training partitions.",
            "mistake": "Imputing the median during the sanitization step, which leaks test set distribution into the training set if done before splitting.",
            "insight": "Clean data at the ingestion boundary; preprocess data inside the machine learning model boundary."
        },
        # Ex 3
        {
            "num": 3,
            "category": "Architecture",
            "title": "Verifying Pipeline Immutability and State Encapsulation",
            "obj": "Confirm that transforming new data does not alter a fitted pipeline's internal parameters.",
            "prob": "Write an assertion check that proves calling `.transform()` on a test set does not change the `mean_` attribute of a fitted `StandardScaler`.",
            "starter": "scaler = StandardScaler().fit(X_tr_proj[['age']])\n# TODO: Capture mean, transform X_te_proj, and assert equality",
            "hint": "Compare `scaler.mean_.copy()` before and after invoking `scaler.transform(X_te_proj[['age']])`.",
            "exp": "Assertion passes with identical floating-point values.",
            "sol": """scaler = StandardScaler().fit(X_tr_proj[['age']])
mean_before = scaler.mean_.copy()
_ = scaler.transform(X_te_proj[['age']])
mean_after = scaler.mean_.copy()

np.testing.assert_array_equal(mean_before, mean_after)
print(f"State Immutability Verified: Learned Mean = {scaler.mean_[0]:.4f}")""",
            "expl": "In Scikit-Learn's architecture, `.transform()` is a purely functional operation on out-of-sample data. It projects input tensors using frozen fitted attributes.",
            "mistake": "Calling `.fit_transform()` on test data, which recalculates parameters and overwrites the trained state.",
            "insight": "A pipeline in production should be set to read-only mode to prevent race conditions in multi-threaded web servers."
        },
        # Ex 4
        {
            "num": 4,
            "category": "Architecture",
            "title": "Building a Selective Column Transformer with Remainder Passthrough",
            "obj": "Transform specific numerical columns while passing all remaining features through untouched.",
            "prob": "Build a ColumnTransformer that scales 'age' and 'credit_score' using StandardScaler, but keeps all other columns untouched using remainder='passthrough'.",
            "starter": "ct = ColumnTransformer(\n    transformers=[\n        # TODO: Add scaler\n    ],\n    remainder='passthrough'\n)",
            "hint": "Set remainder='passthrough' in ColumnTransformer to retain unlisted features.",
            "exp": "ColumnTransformer that scales the specified columns and retains all others.",
            "sol": """ct_pass = ColumnTransformer(
    transformers=[
        ('scale_core', StandardScaler(), ['age', 'credit_score'])
    ],
    remainder='passthrough'
)
sample_subset = X_tr_proj[['age', 'credit_score', 'customer_segment']].dropna()
res = ct_pass.fit_transform(sample_subset)
print(f"Transformed Shape: {res.shape} | Unlisted 'customer_segment' retained at column index 2.")""",
            "expl": "By default, ColumnTransformer drops unlisted columns (`remainder='drop'`). Setting `remainder='passthrough'` routes untouched columns to the final concatenated matrix.",
            "mistake": "Using passthrough with unencoded categorical columns when passing the output directly to a model that requires pure floats.",
            "insight": "Explicitly declaring every column is safer in production than passthrough, because upstream database schema changes won't silently introduce unvalidated columns."
        },
        # Ex 5
        {
            "num": 5,
            "category": "Architecture",
            "title": "Dynamic Numeric-Categorical Column Separation",
            "obj": "Programmatically partition a DataFrame's columns into numeric and categorical lists based on dtype.",
            "prob": "Write a function `get_feature_subsets(df, exclude_cols)` that returns two sorted lists: `(numeric_cols, categorical_cols)` excluding specified identifier or target columns.",
            "starter": "def get_feature_subsets(df, exclude_cols=None):\n    # TODO: Return tuple of lists\n    pass",
            "hint": "Use `pd.api.types.is_numeric_dtype` and set differences to separate column types.",
            "exp": "Two disjoint lists partitioning the dataframe features.",
            "sol": """def get_feature_subsets(df, exclude_cols=None):
    exclude = set(exclude_cols or [])
    active = [c for c in df.columns if c not in exclude]
    num_cols = sorted([c for c in active if pd.api.types.is_numeric_dtype(df[c])])
    cat_cols = sorted([c for c in active if not pd.api.types.is_numeric_dtype(df[c])])
    return num_cols, cat_cols

num_list, cat_list = get_feature_subsets(df_raw, exclude_cols=['customer_id', 'default_risk', 'signup_date', 'last_activity_date'])
print(f"Detected {len(num_list)} numeric and {len(cat_list)} categorical features.")""",
            "expl": "Automating feature subset extraction prevents hardcoding column names across large enterprise schemas, while explicit exclusions protect identifiers and targets.",
            "mistake": "Checking for `df[c].dtype == 'float64'` only, which misses integer counters like `support_calls` or `late_payments`.",
            "insight": "Always check for discrete numeric counters that should be treated as categoricals (e.g. zip codes stored as ints)."
        },
        # Ex 6
        {
            "num": 6,
            "category": "Architecture",
            "title": "Inspecting Sub-Pipeline Steps by String Name",
            "obj": "Extract and inspect intermediate fitted parameters from a nested pipeline by step key.",
            "prob": "Extract the fitted `StandardScaler` from inside `advanced_pipeline.named_steps['preprocessor']` and retrieve its learned `mean_` for the 'annual_income' feature.",
            "starter": "prep = advanced_pipeline.named_steps['preprocessor']\n# TODO: Extract num_skew sub-pipeline and its scaler step",
            "hint": "Access named transformers using `prep.named_transformers_['num_skew'].named_steps['scaler']`.",
            "exp": "The learned mean float value of log1p-transformed annual income.",
            "sol": """prep = advanced_pipeline.named_steps['preprocessor']
skew_pipeline = prep.named_transformers_['num_skew']
scaler_step = skew_pipeline.named_steps['scaler']
learned_means = scaler_step.mean_

print(f"Learned means of skewed pipeline: {learned_means}")
print(f"Log1p Annual Income Learned Mean: {learned_means[0]:.4f}")""",
            "expl": "Scikit-Learn structures nested pipelines as hierarchical objects accessible via dictionary keys (`named_steps` and `named_transformers_`). This allows full inspection of all fitted intermediate parameters.",
            "mistake": "Attempting to access `advanced_pipeline.named_steps['scaler']` directly, forgetting that the scaler is nested inside a sub-pipeline within the preprocessor.",
            "insight": "Inspecting intermediate means is critical for monitoring data drift between model training runs."
        },
        # Ex 7
        {
            "num": 7,
            "category": "Architecture",
            "title": "Verifying Identity of Remainder Dropped Columns",
            "obj": "Ensure that unapproved raw columns are safely dropped by the preprocessor.",
            "prob": "Feed a DataFrame containing an extra malicious column `'secret_unapproved_feature'` to `advanced_pipeline.named_steps['preprocessor']` and assert that it does not appear in the transformed output.",
            "starter": "X_tampered = X_tr_proj.copy()\nX_tampered['secret_unapproved_feature'] = 999.0\n# TODO: Transform and verify output shape",
            "hint": "Check the number of columns in the transformed output against the baseline output.",
            "exp": "Output column count exactly equals the baseline transformed feature count.",
            "sol": """X_tampered = X_tr_proj.copy()
X_tampered['secret_unapproved_feature'] = 999.0

trans_clean = advanced_pipeline.named_steps['preprocessor'].transform(X_tr_proj)
trans_tampered = advanced_pipeline.named_steps['preprocessor'].transform(X_tampered)

assert trans_clean.shape[1] == trans_tampered.shape[1], "Security violation: unlisted column leaked into matrix!"
print(f"Security Invariant Verified: Extra column was dropped. Matrix columns: {trans_tampered.shape[1]}")""",
            "expl": "Setting `remainder='drop'` in `ColumnTransformer` acts as an architectural firewall. Any unlisted column present in incoming production payloads is stripped out.",
            "mistake": "Using `remainder='passthrough'` without an explicit column whitelist, which allows unvalidated upstream columns into downstream model matrices.",
            "insight": "A strict schema firewall prevents model crashing when database administrators add metadata columns to production tables."
        },
        # Ex 8
        {
            "num": 8,
            "category": "Architecture",
            "title": "Building a Stateless Column Drop Transformer",
            "obj": "Create a FunctionTransformer that drops specific columns by name inside a pipeline.",
            "prob": "Build a stateless `FunctionTransformer` that takes a DataFrame and returns a DataFrame with `'customer_id'` and `'signup_date'` removed.",
            "starter": "def drop_identifiers(df):\n    # TODO: Drop specified columns\n    pass\n\ndrop_transformer = FunctionTransformer(drop_identifiers)",
            "hint": "Use `df.drop(columns=[...], errors='ignore')` inside the function.",
            "exp": "DataFrame with specified columns removed.",
            "sol": """def drop_identifiers(df):
    cols_to_drop = ['customer_id', 'signup_date', 'last_activity_date']
    return df.drop(columns=[c for c in cols_to_drop if c in df.columns])

drop_transformer = FunctionTransformer(drop_identifiers, validate=False)
sample_df = df_raw[['customer_id', 'age', 'annual_income']].head(3)
print(drop_transformer.transform(sample_df))""",
            "expl": "`FunctionTransformer(func, validate=False)` allows arbitrary stateless pandas operations to be embedded cleanly inside a Scikit-Learn pipeline.",
            "mistake": "Setting `validate=True` on a FunctionTransformer operating on pandas DataFrames containing string/object columns, which forces Scikit-Learn to convert the input to a numeric NumPy array.",
            "insight": "Use `validate=False` when wrapping pandas functions that manipulate string or mixed-type columns."
        }
    ]

    # Render Exercises 1 to 8
    for ex in exercises_batch1:
        md = f"""### Exercise {ex['num']}: {ex['title']}
**Category**: {ex['category']}

**Objective**: {ex['obj']}

**Problem**: {ex['prob']}

```python
{ex['starter']}
```

**Hint**: {ex['hint']}

**Expected Result**: `{ex['exp']}`
"""
        cells.append(('markdown', md))
        
        # Code cell with solution and verification
        code_body = f"""# ==============================================================================
# SOLUTION: Exercise {ex['num']} - {ex['title']}
# ==============================================================================
{ex['sol']}
"""
        cells.append(('code', code_body))
        
        md_post = f"""**Explanation**: {ex['expl']}

> **Common Mistake**: {ex['mistake']}
>
> **Professional Insight**: {ex['insight']}
"""
        cells.append(('markdown', md_post))

    # Exercises 9 to 18: Leakage Detection
    leakage_exercises = [
        # Ex 9
        {
            "num": 9,
            "category": "Leakage Detection",
            "title": "Detecting Scaling Leakage via Learned Parameters",
            "obj": "Identify scaling leakage by comparing learned scaler statistics against true training statistics.",
            "prob": "Given a dataset where scaler was fitted before splitting, write code to prove that `scaler.mean_` is contaminated by test set values.",
            "starter": "# Given: scaler fitted on full dataset\n# TODO: Compare scaler.mean_ with X_train.mean()",
            "hint": "Check if `abs(scaler.mean_[0] - X_train.mean()) > 1e-4`.",
            "exp": "Discrepancy confirmed: scaler mean does not equal training partition mean.",
            "sol": """s_leaked = StandardScaler().fit(df_dedup[['annual_income']].dropna())
tr_mean = X_tr_proj['annual_income'].dropna().mean()
diff = abs(s_leaked.mean_[0] - tr_mean)

print(f"Leaked Scaler Mean : {s_leaked.mean_[0]:.4f}")
print(f"True Training Mean : {tr_mean:.4f}")
print(f"Contamination Shift: {diff:.4f} (Non-zero confirms leakage!)")""",
            "expl": "If a scaler's mean does not match the training partition's mean, the scaler was fitted on data outside the training set, leaking out-of-sample information.",
            "mistake": "Believing that scaling leakage is harmless because 'it's just subtracting a number'. In high-variance features, it distorts regularization weights.",
            "insight": "Automated CI/CD tests can verify that all scaler `mean_` attributes match training set column means exactly."
        },
        # Ex 10
        {
            "num": 10,
            "category": "Leakage Detection",
            "title": "Detecting Imputation Leakage via Median Comparison",
            "obj": "Verify that an imputer's fill value was computed exclusively from training data.",
            "prob": "Inspect a fitted SimpleImputer inside a pipeline and verify that its `statistics_[0]` equals the training set median.",
            "starter": "imputer = SimpleImputer(strategy='median')\n# TODO: Fit imputer on X_tr_proj[['debt']], assert statistics_[0] == X_tr_proj['debt'].median()",
            "hint": "Compare `imputer.statistics_[0]` to `X_tr_proj['debt'].median()`.",
            "exp": "Exact floating point equality.",
            "sol": """imp = SimpleImputer(strategy='median').fit(X_tr_proj[['debt']])
true_med = X_tr_proj['debt'].median()

np.testing.assert_allclose(imp.statistics_[0], true_med)
print(f"Imputer Integrity Verified: Learned Median = ${imp.statistics_[0]:,.2f} == True Median ${true_med:,.2f}")""",
            "expl": "The imputer must learn its fill statistic strictly from the training partition. If test values enter the median calculation, imputed training values reflect test information.",
            "mistake": "Imputing before train_test_split using `df.fillna(df.median())`.",
            "insight": "In high-stakes credit modeling, a 1% shift in imputed income alters default risk estimates across thousands of marginal applicants."
        },
        # Ex 11
        {
            "num": 11,
            "category": "Leakage Detection",
            "title": "Target Encoding Leakage Detection",
            "obj": "Recognize target leakage caused by calculating category-level target averages across full datasets.",
            "prob": "Demonstrate that computing mean default rate per city on the entire dataset leaks target information into test feature values.",
            "starter": "# TODO: Calculate city target means on full df vs train df\n# Show that test records receive target information from test outcomes",
            "hint": "Compare the encoded value of a rare city when calculated globally vs on training data only.",
            "exp": "Demonstrate numerical divergence between global target encoding and train-only target encoding.",
            "sol": """# Global Target Encoding (LEAKAGE)
global_city_risk = df_dedup.groupby('city')['default_risk'].mean()

# Train-only Target Encoding (CORRECT)
train_city_risk = pd.concat([X_tr_proj, y_tr_proj], axis=1).groupby('city')['default_risk'].mean()

city_diffs = (global_city_risk - train_city_risk).dropna()
print("Top 3 Target Leakage Shifts by City:")
print(city_diffs.abs().sort_values(ascending=False).head(3))""",
            "expl": "Global target encoding bakes the test set's ground truth target labels into the feature matrix before evaluation, producing fraudulently high validation scores.",
            "mistake": "Using `category_encoders.TargetEncoder` on the full dataframe prior to cross-validation.",
            "insight": "Target encoding should always use out-of-fold cross-fitting with smoothing to prevent memorizing small category buckets."
        },
        # Ex 12
        {
            "num": 12,
            "category": "Leakage Detection",
            "title": "Feature Selection Leakage Detection",
            "obj": "Identify leakage when feature selection algorithms evaluate correlations across the full dataset.",
            "prob": "Demonstrate that selecting features based on correlation with the target on the full dataset picks features that correlate poorly on the test set.",
            "starter": "# TODO: Compute full dataset correlation vs train dataset correlation",
            "hint": "Check correlation of random noise features with the target across full vs split sets.",
            "exp": "Synthetic noise feature correlates with target on full set, but correlation drops to ~0 on test set.",
            "sol": """np.random.seed(42)
df_toy = df_dedup[['default_risk']].copy()
# Add 20 pure random noise columns
for i in range(20):
    df_toy[f'noise_{i}'] = np.random.randn(len(df_toy))

# Correlate across full dataset
full_corrs = df_toy.corr()['default_risk'].abs().drop('default_risk')
top_noise = full_corrs.idxmax()

print(f"Top spurious noise feature on full data: {top_noise} (Correlation = {full_corrs[top_noise]:.4f})")
print("If selected before splitting, the model overfits on random test set noise!")""",
            "expl": "When selecting features from a large candidate pool across all data, random fluctuations in the test set influence feature selection. In reality, that correlation does not generalize.",
            "mistake": "Running ANOVA f-tests or mutual information feature selection on the entire dataset before `train_test_split`.",
            "insight": "Always perform feature selection inside the cross-validation loop using `SelectKBest` or `RFE` wrapped in a `Pipeline`."
        },
        # Ex 13
        {
            "num": 13,
            "category": "Leakage Detection",
            "title": "Outlier Threshold Leakage Detection",
            "obj": "Verify that IQR and percentile outlier clipping thresholds are derived strictly from training data.",
            "prob": "Calculate IQR upper capping bounds for 'monthly_spend' on training data vs full dataset, and measure the threshold difference.",
            "starter": "# TODO: Compare Q3 + 1.5*IQR on X_tr_proj vs df_dedup",
            "hint": "Calculate `q75 + 1.5 * (q75 - q25)` on training vs combined data.",
            "exp": "Quantified threshold difference between training and full data.",
            "sol": """def get_iqr_upper(series):
    q25, q75 = series.quantile(0.25), series.quantile(0.75)
    return q75 + 1.5 * (q75 - q25)

train_cap = get_iqr_upper(X_tr_proj['monthly_spend'].dropna())
full_cap = get_iqr_upper(df_dedup['monthly_spend'].dropna())

print(f"Train-Only IQR Cap : ${train_cap:,.2f}")
print(f"Full-Dataset IQR Cap: ${full_cap:,.2f}")
print(f"Cap Leakage Shift  : ${abs(full_cap - train_cap):,.2f}")""",
            "expl": "Outlier capping parameters are sample statistics. Estimating them on the full dataset allows extreme events in the test set to shift the clipping boundaries applied to training observations.",
            "mistake": "Clipping outliers in pandas on the raw dataframe before calling `train_test_split`.",
            "insight": "Use Scikit-Learn's `RobustScaler` or custom clipping transformers inside a `Pipeline` to keep outlier boundaries leak-free."
        },
        # Ex 14
        {
            "num": 14,
            "category": "Leakage Detection",
            "title": "Quantile Transformation Leakage Detection",
            "obj": "Demonstrate how QuantileTransformer leaks test set empirical distribution when fitted on full data.",
            "prob": "Show that QuantileTransformer learned quantile references differ when fitted on full data vs training data.",
            "starter": "# TODO: Fit QuantileTransformer on full vs train, compare quantiles_ attribute",
            "hint": "Compare `qt_full.quantiles_` and `qt_train.quantiles_`.",
            "exp": "Demonstrate that quantiles_ arrays are numerically distinct.",
            "sol": """from sklearn.preprocessing import QuantileTransformer
qt_full = QuantileTransformer(n_quantiles=100, random_state=42).fit(df_dedup[['account_balance']].dropna())
qt_train = QuantileTransformer(n_quantiles=100, random_state=42).fit(X_tr_proj[['account_balance']].dropna())

q_diff = np.max(np.abs(qt_full.quantiles_ - qt_train.quantiles_))
print(f"Max Quantile Boundary Shift: ${q_diff:,.2f}")
print("Quantile transformation on full data contaminates rank boundaries with test observations!")""",
            "expl": "`QuantileTransformer` maps empirical cumulative distribution functions (ECDF). If test data points are included during fitting, the empirical rank of every training sample is altered.",
            "mistake": "Using `QuantileTransformer` as an ad-hoc dataframe preprocessor before cross-validation.",
            "insight": "Quantile transformations are sensitive to sample size; ensure training folds contain enough observations to estimate quantiles reliably."
        },
        # Ex 15
        {
            "num": 15,
            "category": "Leakage Detection",
            "title": "PCA Covariance Leakage Detection",
            "obj": "Demonstrate that fitting PCA before splitting captures test set principal axes.",
            "prob": "Compare principal components ($V^T$) learned on the full dataset vs training dataset.",
            "starter": "# TODO: Fit PCA on full vs train numeric data, compare components_",
            "hint": "Inspect `pca_full.components_` vs `pca_train.components_`.",
            "exp": "Demonstrate angular divergence between principal eigenvectors.",
            "sol": """from sklearn.decomposition import PCA
num_sample = X_tr_proj[features_standard].dropna()
pca_train = PCA(n_components=3, random_state=42).fit(num_sample)
pca_full = PCA(n_components=3, random_state=42).fit(df_dedup[features_standard].dropna())

dot_prod = np.abs(np.dot(pca_train.components_[0], pca_full.components_[0]))
print(f"Principal Component 1 Alignment (Cosine Similarity): {dot_prod:.6f}")
print(f"Divergence from 1.0 confirms full-data PCA is contaminated by test covariance.")""",
            "expl": "PCA computes eigenvectors of the feature covariance matrix. Fitting PCA on the full dataset rotates training features along axes that maximize variance in the test set.",
            "mistake": "Applying PCA for dimensionality reduction before running cross-validation.",
            "insight": "In computer vision and NLP embeddings, PCA must be encapsulated in the pipeline to prevent feature space leakage."
        },
        # Ex 16
        {
            "num": 16,
            "category": "Leakage Detection",
            "title": "Oversampling / SMOTE Leakage Detection",
            "obj": "Demonstrate why applying oversampling before cross-validation creates synthetic duplicates across folds.",
            "prob": "Write an explanation and code showing how oversampling a full dataset causes identical/near-identical records to appear in both train and validation splits.",
            "starter": "# TODO: Demonstrate duplicate/near-duplicate overlap after naive oversampling",
            "hint": "Check the intersection of indices or nearest neighbors between train and validation when resampled before splitting.",
            "exp": "Demonstrate that validation points have exact or near-identical counterparts in the training set.",
            "sol": """# Synthetic illustration of oversampling leakage
from sklearn.neighbors import NearestNeighbors

X_toy = np.random.randn(100, 2)
y_toy = np.array([0]*90 + [1]*10)

# Naive Oversampling by duplicating minority class
minority_idx = np.where(y_toy == 1)[0]
dup_idx = np.random.choice(minority_idx, size=40, replace=True)
X_resampled = np.vstack([X_toy, X_toy[dup_idx]])
y_resampled = np.concatenate([y_toy, y_toy[dup_idx]])

# Now split
X_tr, X_val, y_tr, y_val = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42)

# Check for exact row matches between train and val
nn = NearestNeighbors(n_neighbors=1).fit(X_tr)
distances, _ = nn.kneighbors(X_val)
exact_matches = (distances == 0).sum()

print(f"Exact Duplicate Matches Between Train and Val: {exact_matches}")
print("Naive oversampling before CV allows validation points to be exact duplicates of training points!")""",
            "expl": "When minority class samples are duplicated or synthesized via SMOTE across the full dataset, copies of the same point land in both training and validation folds, inflating validation accuracy.",
            "mistake": "Running `SMOTE().fit_resample(X, y)` before `cross_val_score()`.",
            "insight": "Always use `imblearn.pipeline.Pipeline` or cost-sensitive class weights (`class_weight='balanced'`) to avoid synthetic leakage."
        },
        # Ex 17
        {
            "num": 17,
            "category": "Leakage Detection",
            "title": "Target Leakage via Post-Event Feature Identification",
            "obj": "Identify and drop post-event features that leak future outcome information.",
            "prob": "Given a candidate feature list containing `'post_default_collection_status'` and `'loan_approved_after_review'`, write a filter function that strips target leakage candidates.",
            "starter": "def filter_target_leakage_features(feature_list):\n    # TODO: Remove prohibited post-event indicators\n    pass",
            "hint": "Filter out feature names matching forbidden keywords like `'post_'`, `'after_'`, or `'collection'`.",
            "exp": "Sanitized feature list free of post-event indicators.",
            "sol": """def filter_target_leakage_features(feature_list):
    prohibited_tokens = ['post_', 'after_', 'collection', 'chargeoff', 'recovered']
    clean_features = []
    for f in feature_list:
        if not any(token in f.lower() for token in prohibited_tokens):
            clean_features.append(f)
    return clean_features

raw_candidates = [
    'credit_score', 'annual_income', 'post_default_collection_status',
    'loan_approved_after_review', 'debt', 'chargeoff_amount'
]
print("Sanitized Features:", filter_target_leakage_features(raw_candidates))""",
            "expl": "Target leakage features represent actions taken *after* the outcome has occurred. They are statistically predictive but operationally unavailable at prediction time.",
            "mistake": "Retaining post-event features because 'feature importance was high and improved model accuracy'.",
            "insight": "Always interview business domain experts to understand when each column is populated in the operational database."
        },
        # Ex 18
        {
            "num": 18,
            "category": "Leakage Detection",
            "title": "Temporal Leakage Detection in Time-Ordered Data",
            "obj": "Verify that training timestamps strictly precede test timestamps.",
            "prob": "Write an assertion that verifies `X_train['timestamp'].max() <= X_test['timestamp'].min()`.",
            "starter": "# Given train_temporal and test_temporal\n# TODO: Assert temporal cutoff boundary integrity",
            "hint": "Compare maximum datetime in training set with minimum datetime in test set.",
            "exp": "Assertion passes, confirming zero temporal overlap.",
            "sol": """t_max_train = train_temporal['signup_dt'].max()
t_min_test = test_temporal['signup_dt'].min()

assert t_max_train <= t_min_test, "Temporal Leakage: Training data contains future timestamps!"
print(f"Temporal Boundary Confirmed: Train Ends {t_max_train.strftime('%Y-%m-%d')} <= Test Starts {t_min_test.strftime('%Y-%m-%d')}")""",
            "expl": "In temporal problems, random splitting allows the model to train on future records to predict past events. A strict temporal cutoff simulates real-world production forecasting.",
            "mistake": "Applying random `train_test_split(shuffle=True)` on time-series or sequential event logs.",
            "insight": "Use `TimeSeriesSplit` or fixed-date temporal cutoffs for time-ordered enterprise datasets."
        }
    ]

    # Render Exercises 9 to 18
    for ex in leakage_exercises:
        md = f"""### Exercise {ex['num']}: {ex['title']}
**Category**: {ex['category']}

**Objective**: {ex['obj']}

**Problem**: {ex['prob']}

```python
{ex['starter']}
```

**Hint**: {ex['hint']}

**Expected Result**: `{ex['exp']}`
"""
        cells.append(('markdown', md))
        
        code_body = f"""# ==============================================================================
# SOLUTION: Exercise {ex['num']} - {ex['title']}
# ==============================================================================
{ex['sol']}
"""
        cells.append(('code', code_body))
        
        md_post = f"""**Explanation**: {ex['expl']}

> **Common Mistake**: {ex['mistake']}
>
> **Professional Insight**: {ex['insight']}
"""
        cells.append(('markdown', md_post))

    # Exercises 19 to 24: Train/Test Design & Ex 25: Pipeline Construction
    design_exercises = [
        # Ex 19
        {
            "num": 19,
            "category": "Train/Test Design",
            "title": "Stratified Splitting with Verification",
            "obj": "Partition imbalanced data while verifying exact class balance preservation across splits.",
            "prob": "Execute an 80/20 train/test split on `df_dedup` stratified by `'default_risk'`, and assert that the default rate difference between train and test is $< 0.005$.",
            "starter": "# TODO: Split df_dedup using StratifiedKFold or train_test_split\n# Assert class balance parity",
            "hint": "Use `train_test_split(..., stratify=y, random_state=42)`.",
            "exp": "Train and test default proportions match within 0.001.",
            "sol": """y_sample = df_dedup['default_risk']
X_sample = df_dedup.drop(columns=['default_risk'])

X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(
    X_sample, y_sample, test_size=0.20, stratify=y_sample, random_state=42
)

rate_tr = y_tr_s.mean()
rate_te = y_te_s.mean()
delta = abs(rate_tr - rate_te)

print(f"Train Default Rate: {rate_tr:.4f}")
print(f"Test Default Rate : {rate_te:.4f}")
print(f"Discrepancy Delta : {delta:.6f}")
assert delta < 0.005, "Stratification failed to preserve class distribution!"
print("Stratification Assertion PASSED!")""",
            "expl": "Stratified splitting partitions each class independently, ensuring that rare target classes maintain identical relative representation across partitions.",
            "mistake": "Using `shuffle=False` or omitting `stratify=y` on imbalanced datasets, causing validation folds with missing positive classes.",
            "insight": "In multi-class problems with rare classes, stratified splitting is critical to prevent folds from having zero samples of a minority class."
        },
        # Ex 20
        {
            "num": 20,
            "category": "Train/Test Design",
            "title": "Three-Way Train / Validation / Test Partitioning",
            "obj": "Construct a clean 70/15/15 three-way partition without leakage.",
            "prob": "Partition `df_dedup` into 70% Train, 15% Validation, and 15% Test sets using two successive calls to `train_test_split` with stratification.",
            "starter": "# TODO: Two-stage split to achieve 70/15/15 partitions",
            "hint": "First split 70% train and 30% temp, then split temp 50/50 into val and test.",
            "exp": "Shapes matching ~70%, ~15%, and ~15% of the total dataset.",
            "sol": """# Step 1: 70% Train, 30% Temp (Val + Test)
X_tr_3way, X_temp, y_tr_3way, y_temp = train_test_split(
    X_sample, y_sample, test_size=0.30, stratify=y_sample, random_state=42
)

# Step 2: Split 30% Temp into 15% Val and 15% Test (50/50 ratio)
X_val_3way, X_te_3way, y_val_3way, y_te_3way = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

print(f"Total Rows: {len(df_dedup):,}")
print(f"Train Set : {len(X_tr_3way):,} ({len(X_tr_3way)/len(df_dedup)*100:.1f}%)")
print(f"Val Set   : {len(X_val_3way):,} ({len(X_val_3way)/len(df_dedup)*100:.1f}%)")
print(f"Test Set  : {len(X_te_3way):,} ({len(X_te_3way)/len(df_dedup)*100:.1f}%)")""",
            "expl": "A two-stage split creates an intermediate validation partition for early stopping and model selection, reserving the final test set for true out-of-sample evaluation.",
            "mistake": "Splitting 70/15/15 by doing `test_size=0.15` twice on the original dataset, which creates overlapping sets.",
            "insight": "When using deep learning or GBDT with early stopping, the validation set is consumed for iteration stopping; a separate test set remains essential."
        },
        # Ex 21
        {
            "num": 21,
            "category": "Train/Test Design",
            "title": "Primary Key Duplicate Interception Before Splitting",
            "obj": "Eliminate primary key replays prior to splitting to prevent duplicate memorization.",
            "prob": "Write code that checks for duplicate `'customer_id'` occurrences, drops duplicate instances, and logs the count of dropped records.",
            "starter": "# TODO: Deduplicate by customer_id and report",
            "hint": "Use `df.drop_duplicates(subset=['customer_id'], keep='first')`.",
            "exp": "Number of duplicate customer_ids identified and removed.",
            "sol": """initial_rows = len(df_raw)
df_dedup_id = df_raw.drop_duplicates(subset=['customer_id'], keep='first')
dropped_count = initial_rows - len(df_dedup_id)

print(f"Initial Records : {initial_rows:,}")
print(f"Deduplicated    : {len(df_dedup_id):,}")
print(f"Duplicate IDs Dropped: {dropped_count:,}")""",
            "expl": "If duplicate customer IDs are split randomly, the model memorizes customer-specific quirks, producing inflated test performance that fails on new customers.",
            "mistake": "Deduplicating after splitting, which leaves identical duplicate customers across both partitions.",
            "insight": "Deduplication is a Data Cleaning operation; it must execute at the ingestion boundary before any split occurs."
        },
        # Ex 22
        {
            "num": 22,
            "category": "Train/Test Design",
            "title": "Grouping Stratified Splitting by Customer Entity",
            "obj": "Prevent cross-partition entity leakage when a single customer has multiple transaction records.",
            "prob": "Demonstrate the use of `StratifiedGroupKFold` so that all records belonging to a given `customer_id` remain strictly within the same fold.",
            "starter": "from sklearn.model_selection import StratifiedGroupKFold\n# TODO: Setup 3-fold split grouped by customer_id",
            "hint": "Pass `groups=df['customer_id']` to `sgkf.split(X, y, groups)`.",
            "exp": "Zero customer_id overlap between training and validation folds.",
            "sol": """from sklearn.model_selection import StratifiedGroupKFold

sgkf = StratifiedGroupKFold(n_splits=3)
toy_df = df_raw.head(300).copy()

for fold, (tr_idx, val_idx) in enumerate(sgkf.split(toy_df, toy_df['default_risk'], groups=toy_df['customer_id'])):
    tr_custs = set(toy_df.iloc[tr_idx]['customer_id'])
    val_custs = set(toy_df.iloc[val_idx]['customer_id'])
    overlap = tr_custs.intersection(val_custs)
    print(f"Fold {fold+1}: Train Customers={len(tr_custs)}, Val Customers={len(val_custs)}, Overlap={len(overlap)}")
    assert len(overlap) == 0""",
            "expl": "In longitudinal datasets (e.g. patients with multiple visits, customers with multiple transactions), records from the same entity must never be split across train and test.",
            "mistake": "Using standard K-Fold on transaction data, allowing the model to memorize customer identity rather than learning behavioral patterns.",
            "insight": "Grouped splitting is standard practice in healthcare (group by patient), finance (group by merchant), and ecommerce (group by user)."
        },
        # Ex 23
        {
            "num": 23,
            "category": "Train/Test Design",
            "title": "Verifying Index Integrity Post-Split",
            "obj": "Ensure index alignment after splitting to prevent silent slicing and joining bugs.",
            "prob": "Verify that `X_train.index` and `y_train.index` are identical, and reset their indices cleanly.",
            "starter": "# TODO: Verify index equality and reset index cleanly",
            "hint": "Use `assert X_tr_proj.index.equals(y_tr_proj.index)`.",
            "exp": "Assertion passes; indices cleanly reset.",
            "sol": """assert X_tr_proj.index.equals(y_tr_proj.index), "Index mismatch between features and target!"

X_tr_reset = X_tr_proj.reset_index(drop=True)
y_tr_reset = y_tr_proj.reset_index(drop=True)

print(f"Index Integrity Verified. First index: {X_tr_reset.index[0]}, Last index: {X_tr_reset.index[-1]}")""",
            "expl": "Unaligned DataFrame indices can cause silent NaN propagation when merging or slicing feature arrays.",
            "mistake": "Resetting the index of `X_train` without resetting `y_train`, causing index misalignment.",
            "insight": "Reset indices immediately after splitting if downstream transformers rely on positional integer indexing."
        },
        # Ex 24
        {
            "num": 24,
            "category": "Train/Test Design",
            "title": "Temporal Cutoff Function for Rolling Production Validation",
            "obj": "Build a reusable temporal splitter that segments historical data by a date cutoff.",
            "prob": "Write a function `temporal_split(df, date_col, cutoff_date)` returning train and test DataFrames.",
            "starter": "def temporal_split(df, date_col, cutoff_date):\n    # TODO: Filter by date\n    pass",
            "hint": "Convert column to datetime and filter `< cutoff_date` for train and `>= cutoff_date` for test.",
            "exp": "Disjoint DataFrames split strictly on the cutoff timestamp.",
            "sol": """def temporal_split(df, date_col, cutoff_date):
    df_copy = df.copy()
    dt_series = pd.to_datetime(df_copy[date_col])
    cutoff = pd.to_datetime(cutoff_date)
    
    train_df = df_copy[dt_series < cutoff].reset_index(drop=True)
    test_df = df_copy[dt_series >= cutoff].reset_index(drop=True)
    return train_df, test_df

tr_t, te_t = temporal_split(df_raw, 'signup_date', '2023-06-01')
print(f"Temporal Split on '2023-06-01': Train={len(tr_t):,} rows | Test={len(te_t):,} rows")""",
            "expl": "A temporal cutoff mimics production: the model trains on historical data up to a cutoff point and is evaluated on subsequent time periods.",
            "mistake": "Using random shuffling on credit card transactions or fraud logs.",
            "insight": "In fraud detection, temporal validation reveals concept drift that standard cross-validation masks."
        },
        # Ex 25
        {
            "num": 25,
            "category": "Pipeline Construction",
            "title": "Building a Two-Step Median Imputer and StandardScaler Pipeline",
            "obj": "Construct a basic numeric sub-pipeline and verify learned parameters.",
            "prob": "Build a Pipeline with `SimpleImputer(strategy='median')` and `StandardScaler()`, fit it on `X_tr_proj[['age', 'credit_score']]`, and print learned medians and means.",
            "starter": "num_pipe = Pipeline([\n    # TODO: Add imputer and scaler\n])",
            "hint": "Inspect `named_steps['imputer'].statistics_` and `named_steps['scaler'].mean_`.",
            "exp": "Pipeline fits cleanly; displays learned statistics.",
            "sol": """num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

num_pipe.fit(X_tr_proj[['age', 'credit_score']])
print(f"Learned Medians (Imputer): {num_pipe.named_steps['imputer'].statistics_}")
print(f"Learned Means   (Scaler) : {num_pipe.named_steps['scaler'].mean_}")""",
            "expl": "Chaining imputer and scaler into a Pipeline guarantees that imputation happens before scaling, and both fit strictly on training data.",
            "mistake": "Scaling before imputing, which scales missing NaN values or fails with an error in older Scikit-Learn versions.",
            "insight": "Always place SimpleImputer as the first step in numerical sub-pipelines to ensure downstream transformers receive complete arrays."
        }
    ]

    # Render Exercises 19 to 25
    for ex in design_exercises:
        md = f"""### Exercise {ex['num']}: {ex['title']}
**Category**: {ex['category']}

**Objective**: {ex['obj']}

**Problem**: {ex['prob']}

```python
{ex['starter']}
```

**Hint**: {ex['hint']}

**Expected Result**: `{ex['exp']}`
"""
        cells.append(('markdown', md))
        
        code_body = f"""# ==============================================================================
# SOLUTION: Exercise {ex['num']} - {ex['title']}
# ==============================================================================
{ex['sol']}
"""
        cells.append(('code', code_body))
        
        md_post = f"""**Explanation**: {ex['expl']}

> **Common Mistake**: {ex['mistake']}
>
> **Professional Insight**: {ex['insight']}
"""
        cells.append(('markdown', md_post))

    return cells
