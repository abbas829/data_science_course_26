"""
part09_labs_debugging.py
Sections 50 & 51:
- Section 50: Leakage Detection Lab (20 Intentionally Broken Preprocessing Workflows)
- Section 51: Pipeline Debugging Lab (15 Broken Production Pipelines with Fixes)
"""

def get_cells():
    cells = []

    # Markdown: Section 50 - Leakage Detection Lab Header
    cells.append(('markdown', """---

## 50. Leakage Detection Lab: 20 Broken Preprocessing Workflows

In this lab, you analyze **20 realistic, intentionally flawed machine learning workflows**. Each contains subtle or severe data leakage that inflates offline validation metrics while guaranteeing failure in production.

For every case, we examine:
1. **The Broken Code**: The flawed implementation.
2. **What Leaked**: The exact mechanism of contamination.
3. **Why It Leaked**: The mathematical and architectural rationale.
4. **How to Fix It**: The leak-free production solution.
"""))

    # Define 20 Leakage Scenarios
    leakage_cases = [
        ("Global Scaling Before Splitting",
         "StandardScaler().fit_transform(X) before train_test_split",
         "Test set mean and variance leak into the training feature scaling parameters.",
         "Split the raw data first; fit the scaler strictly on X_train."),
        
        ("Global Mean Imputation",
         "df['income'] = df['income'].fillna(df['income'].mean())",
         "The test set's central tendency is baked into missing training records.",
         "Use SimpleImputer(strategy='mean') inside a Pipeline fitted on X_train."),
         
        ("Target Encoding on the Full Dataset",
         "df['city_enc'] = df.groupby('city')['target'].transform('mean')",
         "Ground truth target labels from test records directly enter the feature matrix.",
         "Compute target encoding strictly within training folds, ideally with out-of-fold smoothing."),
         
        ("Feature Selection via Full-Data Correlation",
         "top_cols = df.corr()['target'].abs().nlargest(10).index",
         "Features are selected because they happen to correlate with test targets.",
         "Embed SelectKBest inside a Pipeline evaluated via cross-validation."),
         
        ("Outlier Trimming Using Full Dataset IQR",
         "cap = df['spend'].quantile(0.75) + 1.5 * IQR",
         "Test set extreme events influence the outlier clipping boundary applied to training.",
         "Calculate quantile boundaries on X_train only; apply fixed scalar bounds to X_test."),
         
        ("Quantile Transformation on Full Dataset",
         "QuantileTransformer().fit_transform(X)",
         "The empirical cumulative distribution function (ECDF) incorporates test set ranks.",
         "Fit QuantileTransformer exclusively on X_train; transform X_test out-of-sample."),
         
        ("PCA Dimensionality Reduction Before Split",
         "PCA(n_components=5).fit_transform(X)",
         "Principal eigenvectors align with directions of maximum variance in the test set.",
         "Fit PCA inside the training pipeline."),
         
        ("Oversampling (SMOTE) Before Cross-Validation",
         "X_res, y_res = SMOTE().fit_resample(X, y); cross_val_score(model, X_res, y_res)",
         "Synthetic points generated from test/validation folds leak into training folds.",
         "Use imblearn.pipeline.Pipeline to run SMOTE strictly inside training folds."),
         
        ("Hyperparameter Tuning Evaluated on Held-out Test Set",
         "for c in [0.1, 1.0]: score = model(C=c).fit(X_tr).score(X_te)",
         "The test set directly guides model selection, destroying its objectivity.",
         "Tune hyperparameters using StratifiedKFold on training data; evaluate test once."),
         
        ("Temporal Time-Travel via Random Shuffling",
         "train_test_split(timeseries_df, shuffle=True)",
         "Future economic and seasonal patterns are used to predict past observations.",
         "Sort chronologically and apply a strict temporal cutoff split."),
         
        ("Post-Event Features in Credit Risk",
         "Using 'post_default_collection_status' to predict 'default_risk'",
         "Information generated after default occurs is used as an input feature.",
         "Exclude post-event attributes that cannot exist at underwriting time."),
         
        ("Primary Key Duplicates Across Partitions",
         "train_test_split without dropping duplicate customer_ids",
         "The model memorizes customer identifiers, inflating accuracy on test duplicates.",
         "Deduplicate primary keys at ingestion before splitting."),
         
        ("Group Contamination Across Folds",
         "Splitting multiple hospital visits of the same patient randomly",
         "Patient-specific baseline biomarkers leak between training and validation folds.",
         "Use GroupKFold or StratifiedGroupKFold on patient_id."),
         
        ("Frequency Encoding on Full Dataset",
         "df['city_freq'] = df['city'].map(df['city'].value_counts())",
         "Category frequencies incorporate test set population proportions.",
         "Compute category frequencies strictly on X_train."),
         
        ("Normalizing Text TF-IDF Vectors Globally",
         "TfidfVectorizer().fit_transform(full_text_corpus)",
         "IDF weights incorporate inverse document frequencies from test documents.",
         "Fit TfidfVectorizer on training documents only."),
         
        ("Dropping Missing Rows After Splitting Based on Target",
         "X_tr = X_tr[y_tr.notna()]; X_te = X_te[y_te.notna()]",
         "Filtering records conditionally based on target characteristics distorts evaluation.",
         "Filter missing targets before splitting; never drop test rows conditionally."),
         
        ("K-Fold Cross-Validation on Pre-Scaled Data",
         "X_scaled = scale(X); cross_val_score(model, X_scaled, y)",
         "Validation fold statistics contaminate training folds inside every split.",
         "Pass the full Pipeline(scaler, model) to cross_val_score."),
         
        ("Learned Binning / Discretization on Full Data",
         "KBinsDiscretizer(n_bins=5).fit_transform(X)",
         "Bin edges are derived from test set percentiles.",
         "Fit KBinsDiscretizer strictly inside the training pipeline."),
         
        ("Data Imputation Using Downstream Target Information",
         "Imputing missing income using mean income of defaulters vs non-defaulters",
         "Target values are used to reconstruct missing feature values.",
         "Impute features using feature-only distributions (unsupervised imputation)."),
         
        ("Leakage via Lag Features Computed Without Grouping",
         "df['spend_lag1'] = df['spend'].shift(1) across interleaved customers",
         "Customer A receives the lagged transaction amount of Customer B.",
         "Always compute lag features within grouped customer entities: df.groupby('cust_id')['spend'].shift(1).")
    ]

    for idx, (title, broken, leak_mech, fix) in enumerate(leakage_cases, start=1):
        md = f"""### Case {idx}: {title}
- **Broken Workflow**: `{broken}`
- **What Leaked**: {leak_mech}
- **Architectural Remedy**: {fix}
"""
        cells.append(('markdown', md))

    # Markdown: Section 51 - Pipeline Debugging Lab Header
    cells.append(('markdown', """---

## 51. Pipeline Debugging Lab: 15 Broken Pipelines

This lab presents **15 broken Scikit-Learn pipelines** frequently encountered in production. Each example demonstrates a specific bug, its root cause, and the working correction.
"""))

    debugging_cases = [
        # Bug 1
        {
            "num": 1,
            "title": "Unseen Categorical Levels Crashing OneHotEncoder",
            "bug": "OneHotEncoder() crashes with ValueError when test data contains new categories.",
            "code": """# BROKEN
# enc = OneHotEncoder()
# enc.fit([['A'], ['B']])
# enc.transform([['C']]) # Raises ValueError: Found unknown categories ['C']

# FIXED
enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
enc.fit([['A'], ['B']])
print('Bug 1 Fixed: Encoded unseen category gracefully:', enc.transform([['C']]))"""
        },
        # Bug 2
        {
            "num": 2,
            "title": "Scaling Before Imputing",
            "bug": "StandardScaler fails or propagates NaNs if placed before SimpleImputer.",
            "code": """# BROKEN: Pipeline([('scaler', StandardScaler()), ('imputer', SimpleImputer())])
# FIXED:
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
sample_with_nan = np.array([[1.0], [np.nan], [3.0]])
print('Bug 2 Fixed: Imputed then scaled:\\n', pipe.fit_transform(sample_with_nan))"""
        },
        # Bug 3
        {
            "num": 3,
            "title": "Log Transform on Zeroes Producing -inf",
            "bug": "Using np.log on financial columns containing zeroes produces -inf.",
            "code": """# BROKEN: FunctionTransformer(np.log)
# FIXED:
log1p_trans = FunctionTransformer(np.log1p, validate=True, feature_names_out='one-to-one')
res = log1p_trans.fit_transform(np.array([[0.0], [100.0], [5000.0]]))
print('Bug 3 Fixed: Log1p safely maps 0 -> 0:', res.ravel())"""
        },
        # Bug 4
        {
            "num": 4,
            "title": "Mismatched Parameter Names in GridSearchCV",
            "bug": "GridSearchCV raises ValueError if parameter names do not match pipeline step names.",
            "code": """# BROKEN: param_grid = {'C': [0.1, 1.0]}
# FIXED: Use stepname__parameter
pipe = Pipeline([('clf', LogisticRegression())])
grid = GridSearchCV(pipe, param_grid={'clf__C': [0.1, 1.0]}, cv=2)
grid.fit(np.array([[1], [2], [3], [4]]), np.array([0, 0, 1, 1]))
print('Bug 4 Fixed: Best C param found:', grid.best_params_)"""
        },
        # Bug 5
        {
            "num": 5,
            "title": "ColumnTransformer Dropping Passthrough Features Accidentally",
            "bug": "Default remainder='drop' drops unlisted features silently.",
            "code": """# BROKEN: ColumnTransformer(transformers=[...]) drops everything else
# FIXED: Set remainder='passthrough' when intending to retain other features
ct = ColumnTransformer([('scale', StandardScaler(), [0])], remainder='passthrough')
res = ct.fit_transform(np.array([[1.0, 99.0], [2.0, 99.0]]))
print('Bug 5 Fixed: Passthrough retained column 1:', res[0])"""
        },
        # Bug 6
        {
            "num": 6,
            "title": "Dense Model Crashing on Sparse Matrix Output",
            "bug": "Estimators that require dense arrays crash when OneHotEncoder returns CSR matrix.",
            "code": """# BROKEN: OneHotEncoder(sparse_output=True) passed to dense-only custom code
# FIXED:
ohe_dense = OneHotEncoder(sparse_output=False)
res = ohe_dense.fit_transform([['cat'], ['dog']])
print('Bug 6 Fixed: Dense array returned directly, type:', type(res))"""
        },
        # Bug 7
        {
            "num": 7,
            "title": "Feature Name Length Mismatch in Custom Transformer",
            "bug": "get_feature_names_out raises error if custom transformer alters column count.",
            "code": """# FIXED: Custom transformer explicitly implements get_feature_names_out
class SafePassTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return X
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

spt = SafePassTransformer()
print('Bug 7 Fixed: Custom transformer feature names:', spt.get_feature_names_out(['f1', 'f2']))"""
        },
        # Bug 8
        {
            "num": 8,
            "title": "FunctionTransformer Converting DataFrame to Array with validate=True",
            "bug": "validate=True coerces DataFrame to float NumPy array, stripping column labels.",
            "code": """# BROKEN: FunctionTransformer(func, validate=True)
# FIXED: Set validate=False when processing pandas DataFrames
def strip_cols(df): return df[['a']]
ft = FunctionTransformer(strip_cols, validate=False)
df_toy = pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']})
print('Bug 8 Fixed: DataFrame output preserved:\\n', ft.transform(df_toy))"""
        },
        # Bug 9
        {
            "num": 9,
            "title": "Cross-Validation on Standalone Preprocessor",
            "bug": "Running cross_val_score on a ColumnTransformer without an estimator raises TypeError.",
            "code": """# BROKEN: cross_val_score(preprocessor, X, y)
# FIXED: Wrap in Pipeline with estimator
pipe_cv = Pipeline([('prep', preprocessor), ('clf', LogisticRegression())])
scores = cross_val_score(pipe_cv, X_tr_proj.iloc[:200], y_tr_proj.iloc[:200], cv=2)
print('Bug 9 Fixed: Pipeline evaluated cleanly via CV:', scores)"""
        },
        # Bug 10
        {
            "num": 10,
            "title": "Fit_Transform Called on Test Set",
            "bug": "Calling fit_transform on test data overwrites trained parameters with test statistics.",
            "code": """# BROKEN: X_test_trans = preprocessor.fit_transform(X_test)
# FIXED: Always call .transform() on test data!
X_te_trans = preprocessor.transform(X_te_proj.iloc[:10])
print('Bug 10 Fixed: Test data transformed passively using frozen training parameters.')"""
        },
        # Bug 11
        {
            "num": 11,
            "title": "Division by Zero in Custom StandardScaler",
            "bug": "Zero-variance constant columns produce division by zero (NaN) in scaling.",
            "code": """# FIXED: Add small epsilon or mask zero variance
def safe_scale(x):
    std = np.std(x, axis=0)
    std = np.where(std == 0, 1.0, std) # Protect constant columns
    return (x - np.mean(x, axis=0)) / std

constant_col = np.array([[5.0], [5.0], [5.0]])
print('Bug 11 Fixed: Safe scaling on constant column:\\n', safe_scale(constant_col))"""
        },
        # Bug 12
        {
            "num": 12,
            "title": "Target Leakage Column Included in Feature List",
            "bug": "Accidentally leaving the target or post-event column in X causes 100% false accuracy.",
            "code": """# FIXED: Explicitly sanitize feature list using set exclusion
raw_cols = ['age', 'income', 'default_risk', 'post_default_status']
clean_cols = [c for c in raw_cols if c not in {'default_risk', 'post_default_status'}]
print('Bug 12 Fixed: Sanitized feature list:', clean_cols)"""
        },
        # Bug 13
        {
            "num": 13,
            "title": "Categorical Imputation with Numeric Mean",
            "bug": "Using SimpleImputer(strategy='mean') on string columns raises TypeError.",
            "code": """# BROKEN: SimpleImputer(strategy='mean').fit([['NY'], ['LA']])
# FIXED: Use 'most_frequent' for categorical features
cat_imp = SimpleImputer(strategy='most_frequent')
print('Bug 13 Fixed: Imputed string category:', cat_imp.fit_transform([['NY'], [None], ['NY']]).ravel())"""
        },
        # Bug 14
        {
            "num": 14,
            "title": "Outlier Capping Function Mutating DataFrame In-Place",
            "bug": "Modifying input DataFrame in custom transformer causes side-effects across splits.",
            "code": """# BROKEN: def cap(df): df['x'] = ...; return df
# FIXED: Always operate on a copy
def safe_cap(df):
    out = df.copy()
    out['x'] = np.clip(out['x'], 0, 100)
    return out

df_orig = pd.DataFrame({'x': [50, 150]})
df_capped = safe_cap(df_orig)
print('Bug 14 Fixed: Original dataframe unaffected:', df_orig['x'].tolist(), '| Capped:', df_capped['x'].tolist())"""
        },
        # Bug 15
        {
            "num": 15,
            "title": "Pipeline Serialization Missing Custom Class Definition",
            "bug": "Unpickling fails with AttributeError if custom transformer class is not in __main__ or imported module.",
            "code": """# FIXED: Ensure custom transformers inherit from BaseEstimator and are importable
assert issubclass(RareCategoryGrouper, BaseEstimator)
print('Bug 15 Fixed: RareCategoryGrouper conforms to Scikit-Learn serialization standard.')"""
        }
    ]

    for bug in debugging_cases:
        md = f"""### Pipeline Bug {bug['num']}: {bug['title']}
**Symptom**: {bug['bug']}
"""
        cells.append(('markdown', md))
        code_body = f"""# ==============================================================================
# DEBUGGING LAB: Pipeline Bug {bug['num']}
# ==============================================================================
{bug['code']}
"""
        cells.append(('code', code_body))

    return cells
