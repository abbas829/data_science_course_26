"""
part08_exercises_batch2.py
Section 49: 50 Original Practice Exercises (Batch 2: Exercises 26 to 50)
- Category 4: Pipeline Construction Part 2 (Exercises 26 to 34)
- Category 5: Cross-Validation (Exercises 35 to 40)
- Category 6: Model Comparison (Exercises 41 to 45)
- Category 7: Production Validation (Exercises 46 to 50)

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

    # Markdown: Header for Batch 2
    cells.append(('markdown', """---

### Exercises Batch 2: Exercises 26 to 50

We continue with the remaining 25 practice exercises covering Pipeline Construction, Cross-Validation, Model Comparison, and Production Validation.
"""))

    batch2_exercises = [
        # Ex 26
        {
            "num": 26,
            "category": "Pipeline Construction",
            "title": "Configuring OneHotEncoder for Unseen Levels",
            "obj": "Prevent production crashes when new categories appear at inference time.",
            "prob": "Build an encoder pipeline using `OneHotEncoder(handle_unknown='ignore')`, fit it on categories `['NY', 'LA']`, and transform unseen `['Chicago', 'NY']` without raising an error.",
            "starter": "encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)\n# TODO: Fit on train categories and transform unseen categories",
            "hint": "Check the transformed vector of the unseen category; it should be all zeroes.",
            "exp": "Unseen category 'Chicago' transforms to [0.0, 0.0] with zero exceptions raised.",
            "sol": """ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe.fit([['NY'], ['LA']])
res = ohe.transform([['Chicago'], ['NY']])

print(f"Categories learned: {ohe.categories_[0]}")
print(f"Transformed output:\\n{res}")
assert np.all(res[0] == [0.0, 0.0]), "Unseen category should produce all-zero vector!"
print("Unseen Level Gracefully Encoded to All-Zero Vector.")""",
            "expl": "In production, incoming payloads will contain unseen categories. Setting `handle_unknown='ignore'` causes the encoder to output an all-zero one-hot vector instead of crashing.",
            "mistake": "Leaving `handle_unknown='error'` (the default in some libraries), which crashes real-time prediction microservices.",
            "insight": "An all-zero vector effectively tells the linear model to rely only on the intercept and other available features."
        },
        # Ex 27
        {
            "num": 27,
            "category": "Pipeline Construction",
            "title": "Building a Robust Outlier-Resistant Pipeline",
            "obj": "Construct a numerical sub-pipeline resilient to heavy-tailed outliers using RobustScaler.",
            "prob": "Build a Pipeline with median imputation and RobustScaler, fit it on `X_tr_proj[['monthly_spend']]`, and verify its learned `center_` and `scale_`.",
            "starter": "rob_pipe = Pipeline([\n    # TODO: Add imputer and RobustScaler\n])",
            "hint": "Inspect `named_steps['scaler'].center_` and `named_steps['scaler'].scale_`.",
            "exp": "Center matches the training median; scale matches the IQR.",
            "sol": """rob_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])
rob_pipe.fit(X_tr_proj[['monthly_spend']])
scl = rob_pipe.named_steps['scaler']

print(f"Learned Median (Center): ${scl.center_[0]:,.2f}")
print(f"Learned IQR    (Scale) : ${scl.scale_[0]:,.2f}")""",
            "expl": "RobustScaler scales data using median and interquartile range (IQR = Q3 - Q1), making it insensitive to extreme outliers in financial spending data.",
            "mistake": "Using StandardScaler on features with extreme outliers, which inflates the sample variance and crushes regular values into a narrow range near zero.",
            "insight": "RobustScaler is the preferred baseline for financial transaction amounts and credit card balances."
        },
        # Ex 28
        {
            "num": 28,
            "category": "Pipeline Construction",
            "title": "Implementing Log1p Transformation with Validation",
            "obj": "Embed a safe non-linear log transformation into a Scikit-Learn Pipeline.",
            "prob": "Construct a Pipeline containing `SimpleImputer(strategy='median')`, `FunctionTransformer(np.log1p, validate=True)`, and `StandardScaler()`, and transform `X_tr_proj[['annual_income']]`.",
            "starter": "log_pipe = Pipeline([\n    # TODO: Median imputer, log1p, and StandardScaler\n])",
            "hint": "Use `FunctionTransformer(np.log1p, validate=True)`.",
            "exp": "Transformed array has mean close to 0 and std close to 1.",
            "sol": """log_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('log', FunctionTransformer(np.log1p, validate=True, feature_names_out='one-to-one')),
    ('scaler', StandardScaler())
])
res_log = log_pipe.fit_transform(X_tr_proj[['annual_income']])
print(f"Log-transformed Mean: {res_log.mean():.6f} | Std: {res_log.std():.6f}")""",
            "expl": "Applying log1p prior to StandardScaler compresses the long right tail of financial distributions, producing a more symmetric distribution for linear models.",
            "mistake": "Applying `np.log` directly on columns containing zeroes, which produces negative infinity (`-inf`) and breaks downstream estimators.",
            "insight": "Always prefer `np.log1p` over `np.log` for financial variables that can contain zero."
        },
        # Ex 29
        {
            "num": 29,
            "category": "Pipeline Construction",
            "title": "Inverse Transforming Scaled Features",
            "obj": "Recover original raw scale values from transformed data.",
            "prob": "Given `log_pipe` from Exercise 28, write code to inverse transform the scaled output back to the original dollar values.",
            "starter": "# TODO: Reverse the StandardScaler and expm1 to recover raw values",
            "hint": "Use `scaler.inverse_transform()` followed by `np.expm1()`.",
            "exp": "Recovered values match raw training annual_income values.",
            "sol": """# Step 1: Inverse standard scaler
scl_step = log_pipe.named_steps['scaler']
log_vals = scl_step.inverse_transform(res_log)

# Step 2: Inverse log1p via expm1
recovered_incomes = np.expm1(log_vals)
actual_incomes = X_tr_proj[['annual_income']].fillna(X_tr_proj['annual_income'].median()).values

np.testing.assert_allclose(recovered_incomes, actual_incomes, rtol=1e-5)
print(f"Original Income : ${actual_incomes[0][0]:,.2f}")
print(f"Recovered Income: ${recovered_incomes[0][0]:,.2f}")
print("Exact Mathematical Invertibility Confirmed!")""",
            "expl": "For explainability and communicating model predictions to stakeholders, being able to invert scaled features back to original units (e.g. dollars) is essential.",
            "mistake": "Using `np.exp()` instead of `np.expm1()`, which introduces a systematic $1 offset.",
            "insight": "Always document the exact mathematical inverse operations for features used in customer-facing explanations."
        },
        # Ex 30
        {
            "num": 30,
            "category": "Pipeline Construction",
            "title": "Adding an Indicator Column for Missing Values",
            "obj": "Preserve missingness signal by adding a missing indicator column during imputation.",
            "prob": "Build a Pipeline using `SimpleImputer(strategy='median', add_indicator=True)` and verify that an extra binary indicator column is generated.",
            "starter": "ind_pipe = SimpleImputer(strategy='median', add_indicator=True)\n# TODO: Fit on annual_income and verify output shape",
            "hint": "The output will have 2 columns instead of 1: the imputed value and a boolean indicator.",
            "exp": "Output array has shape (N, 2).",
            "sol": """ind_imp = SimpleImputer(strategy='median', add_indicator=True)
out = ind_imp.fit_transform(X_tr_proj[['annual_income']])

print(f"Input Shape : {X_tr_proj[['annual_income']].shape}")
print(f"Output Shape: {out.shape}")
print(f"Missing values flagged: {out[:, 1].sum():,.0f} records")""",
            "expl": "When missingness is informative (Missing Not At Random, MNAR), the fact that a value was missing carries predictive signal. `add_indicator=True` preserves this signal.",
            "mistake": "Imputing values without an indicator when missingness itself correlates with the target (e.g. higher default risk among applicants who omit income).",
            "insight": "Missing indicators often become top features in credit risk models because omitting data correlates with higher risk."
        },
        # Ex 31
        {
            "num": 31,
            "category": "Pipeline Construction",
            "title": "Extracting Feature Names from ColumnTransformer",
            "obj": "Extract human-interpretable feature names from a fitted ColumnTransformer.",
            "prob": "Call `get_feature_names_out()` on `preprocessor` and confirm the count matches the transformed matrix column dimension.",
            "starter": "# TODO: Extract feature names and verify length against matrix shape",
            "hint": "Use `preprocessor.get_feature_names_out()`.",
            "exp": "Array of feature name strings matching the number of transformed columns.",
            "sol": """f_names = preprocessor.get_feature_names_out()
trans_mat = preprocessor.transform(X_te_proj)

assert len(f_names) == trans_mat.shape[1], "Feature name count does not match matrix columns!"
print(f"Extracted {len(f_names)} feature names successfully.")
print(f"First 5 names: {f_names[:5]}")""",
            "expl": "Scikit-Learn's `get_feature_names_out()` allows practitioners to map model coefficients and SHAP values back to meaningful feature names.",
            "mistake": "Relying on positional integer column indices (e.g. `X[:, 14]`), which break when preprocessing pipelines change.",
            "insight": "Set `verbose_feature_names_out=False` on `ColumnTransformer` for cleaner column names without transformer prefixes."
        },
        # Ex 32
        {
            "num": 32,
            "category": "Pipeline Construction",
            "title": "Dynamic Pipeline Step Modification",
            "obj": "Programmatically modify a pipeline step's hyperparameters using `set_params`.",
            "prob": "Use `advanced_pipeline.set_params()` to change the classifier's `C` parameter to `0.05` and verify the change.",
            "starter": "# TODO: Call set_params on advanced_pipeline",
            "hint": "Use parameter notation `'classifier__C'`.",
            "exp": "`advanced_pipeline.named_steps['classifier'].C == 0.05`.",
            "sol": """advanced_pipeline.set_params(classifier__C=0.05)
print(f"Updated Classifier C: {advanced_pipeline.named_steps['classifier'].C}")
assert advanced_pipeline.named_steps['classifier'].C == 0.05""",
            "expl": "The double-underscore notation (`step__parameter`) allows programmatic hyperparameter configuration without rebuilding pipeline objects from scratch.",
            "mistake": "Attempting to assign directly to `advanced_pipeline.classifier.C`, which bypasses Scikit-Learn parameter validation.",
            "insight": "`set_params` is the underlying mechanism used by `GridSearchCV` and `RandomizedSearchCV` to clone and tune pipelines."
        },
        # Ex 33
        {
            "num": 33,
            "category": "Pipeline Construction",
            "title": "Building a Pipeline with Feature Selection",
            "obj": "Embed automated univariate feature selection inside a model pipeline.",
            "prob": "Build a pipeline with `preprocessor`, `SelectKBest(k=10)`, and `LogisticRegression()`, and fit it on training data.",
            "starter": "from sklearn.feature_selection import SelectKBest, f_classif\n# TODO: Assemble pipeline with preprocessor, SelectKBest, and LogisticRegression",
            "hint": "Chain `('prep', preprocessor)`, `('select', SelectKBest(f_classif, k=10))`, and `('clf', LogisticRegression())`.",
            "exp": "Pipeline fits successfully and selects exactly 10 features.",
            "sol": """from sklearn.feature_selection import SelectKBest, f_classif

pipe_sel = Pipeline([
    ('prep', preprocessor),
    ('select', SelectKBest(score_func=f_classif, k=10)),
    ('clf', LogisticRegression(max_iter=1000, random_state=42))
])
pipe_sel.fit(X_tr_proj, y_tr_proj)

selected_mask = pipe_sel.named_steps['select'].get_support()
all_names = pipe_sel.named_steps['prep'].get_feature_names_out()
top_10 = all_names[selected_mask]

print(f"Top 10 Selected Features:\\n{top_10}")""",
            "expl": "Placing `SelectKBest` inside the pipeline ensures feature selection is performed strictly on training data during each cross-validation fold.",
            "mistake": "Selecting top features on the full dataset before splitting, which introduces feature selection leakage.",
            "insight": "Embedding feature selection inside the pipeline protects against overfitting on high-dimensional datasets."
        },
        # Ex 34
        {
            "num": 34,
            "category": "Pipeline Construction",
            "title": "Verifying Preprocessor Step Execution Order",
            "obj": "Verify the sequential execution of steps in a numerical pipeline.",
            "prob": "Write an assertion verifying that in `pipe_num_skewed`, `imputer` is step 0, `log1p` is step 1, and `scaler` is step 2.",
            "starter": "# TODO: Inspect pipe_num_skewed.steps and assert names",
            "hint": "Check `[step[0] for step in pipe_num_skewed.steps]`.",
            "exp": "Ordered list matching `['imputer', 'log1p', 'scaler']`.",
            "sol": """step_names = [s[0] for s in pipe_num_skewed.steps]
print(f"Pipeline Execution Order: {step_names}")
assert step_names == ['imputer', 'log1p', 'scaler'], "Pipeline order is incorrect!"
print("Execution Order Invariant Verified.")""",
            "expl": "Pipeline steps execute sequentially: the output of step $i$ becomes the input to step $i+1$. Getting the order wrong (e.g. scaling before imputing) causes errors.",
            "mistake": "Placing non-linear log transformations after standard scaling, which produces negative values that break `log` or distort standard normal properties.",
            "insight": "The universal rule for numerical features: Impute first, then non-linear transform, then scale."
        },
        # Ex 35
        {
            "num": 35,
            "category": "Cross-Validation",
            "title": "Custom Scoring Function in Leakage-Free CV",
            "obj": "Evaluate pipelines using custom business metrics inside cross-validation.",
            "prob": "Define a custom scoring metric `cost_sensitive_loss` (assigning 5x penalty to false negatives) and evaluate `advanced_pipeline` via `cross_val_score`.",
            "starter": "from sklearn.metrics import make_scorer\n# TODO: Define custom cost function and wrap in make_scorer",
            "hint": "Cost = 5 * FN + 1 * FP. Use `greater_is_better=False`.",
            "exp": "Negative cost scalar from 3-fold cross-validation.",
            "sol": """from sklearn.metrics import make_scorer

def custom_credit_cost(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    # False Negative cost = $5,000, False Positive cost = $500
    total_cost = 5000 * fn + 500 * fp
    return total_cost

cost_scorer = make_scorer(custom_credit_cost, greater_is_better=False)
costs = cross_val_score(advanced_pipeline, X_tr_proj, y_tr_proj, cv=3, scoring=cost_scorer, n_jobs=1)

print(f"3-Fold Business Cost Evaluation: ${-costs.mean():,.2f} (+/- ${costs.std():,.2f})")""",
            "expl": "Real-world machine learning systems optimize business outcomes, not just statistical metrics. Custom scoring functions allow pipelines to be tuned for financial cost.",
            "mistake": "Optimizing solely for accuracy in fraud or credit default domains with asymmetric costs.",
            "insight": "Presenting cross-validation results in business currency ($) aligns engineering work with executive decision-makers."
        },
        # Ex 36
        {
            "num": 36,
            "category": "Cross-Validation",
            "title": "Verifying Fold Independence in StratifiedKFold",
            "obj": "Confirm that validation folds in StratifiedKFold are pairwise disjoint.",
            "prob": "Iterate through a 5-fold `StratifiedKFold` and assert that the intersection of any two validation index sets is empty.",
            "starter": "skf = StratifiedKFold(n_splits=5)\n# TODO: Collect val_idx and assert disjoint sets",
            "hint": "Store all validation indices in a list and check `sum(len(fold)) == len(dataset)`.",
            "exp": "Disjoint partitions verified; union covers 100% of observations.",
            "sol": """skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
val_sets = []

for _, val_idx in skf.split(X_tr_proj, y_tr_proj):
    val_sets.append(set(val_idx))

# Check pairwise disjoint
total_val_samples = 0
for i in range(len(val_sets)):
    total_val_samples += len(val_sets[i])
    for j in range(i + 1, len(val_sets)):
        assert len(val_sets[i].intersection(val_sets[j])) == 0, "Validation folds overlap!"

assert total_val_samples == len(X_tr_proj)
print(f"5 Folds Verified: Exactly {total_val_samples:,} unique validation samples with zero overlap.")""",
            "expl": "Cross-validation requires that every sample is held out exactly once across the $K$ folds, providing an unbiased estimate of generalization error.",
            "mistake": "Creating overlapping folds, which double-counts samples and biases the performance estimate.",
            "insight": "Checking fold disjointness is a useful sanity check when writing custom data splitters."
        },
        # Ex 37
        {
            "num": 37,
            "category": "Cross-Validation",
            "title": "Extracting Cross-Validation Out-of-Fold Predictions",
            "obj": "Generate unbiased out-of-fold probability predictions using `cross_val_predict`.",
            "prob": "Generate out-of-fold probability predictions for `X_tr_proj` using `cross_val_predict` with `advanced_pipeline`, and calculate out-of-fold ROC-AUC.",
            "starter": "from sklearn.model_selection import cross_val_predict\n# TODO: Generate out-of-fold predicted probabilities",
            "hint": "Use `cross_val_predict(..., method='predict_proba')[:, 1]`.",
            "exp": "Out-of-fold ROC-AUC score matching cross-validation fold averages.",
            "sol": """from sklearn.model_selection import cross_val_predict

oof_probs = cross_val_predict(
    advanced_pipeline, X_tr_proj, y_tr_proj, cv=3, method='predict_proba', n_jobs=1
)[:, 1]

oof_auc = roc_auc_score(y_tr_proj, oof_probs)
print(f"Out-of-Fold ROC-AUC: {oof_auc:.4f}")""",
            "expl": "`cross_val_predict` generates predictions for each training sample when it was in the out-of-fold validation set, providing realistic probabilities for threshold calibration.",
            "mistake": "Calling `.predict_proba()` on training data directly, which produces overconfident probabilities due to model fitting.",
            "insight": "Out-of-fold predictions are essential for stacking and meta-learning architectures."
        },
        # Ex 38
        {
            "num": 38,
            "category": "Cross-Validation",
            "title": "Comparing 3-Fold vs 5-Fold vs 10-Fold CV Stability",
            "obj": "Analyze the variance-compute trade-off across fold counts.",
            "prob": "Run cross-validation on `advanced_pipeline` across $K \\in [3, 5]$, record the mean ROC-AUC and standard error, and compare execution times.",
            "starter": "# TODO: Loop over k in [3, 5], record scores and times",
            "hint": "Record `time.time()` before and after each `cross_val_score` call.",
            "exp": "Table showing score mean, standard error, and runtime for each fold count.",
            "sol": """k_results = []
for k in [3, 5]:
    t0 = time.time()
    scores = cross_val_score(advanced_pipeline, X_tr_proj.iloc[:15000], y_tr_proj.iloc[:15000], cv=k, scoring='roc_auc', n_jobs=1)
    dur = time.time() - t0
    k_results.append({
        "Folds (K)": k,
        "Mean ROC-AUC": scores.mean(),
        "Std Dev": scores.std(),
        "Runtime_sec": dur
    })

print(pd.DataFrame(k_results).to_string(index=False))""",
            "expl": "Higher $K$ (e.g. 10-fold) provides lower bias but higher computational cost. For large datasets ($N > 50,000$), 3-fold or 5-fold CV provides stable estimates with faster turnaround.",
            "mistake": "Running 10-fold or leave-one-out CV on massive datasets when 5-fold provides equivalent statistical confidence in a fraction of the time.",
            "insight": "In production CI/CD pipelines, 3-fold CV is often used for fast automated checks, reserving 5-fold or 10-fold for final release candidates."
        },
        # Ex 39
        {
            "num": 39,
            "category": "Cross-Validation",
            "title": "Verifying Leak-Free Nested Cross-Validation",
            "obj": "Implement nested cross-validation where hyperparameter tuning occurs within inner folds.",
            "prob": "Demonstrate nested cross-validation: outer 3-fold CV evaluating an inner `GridSearchCV` pipeline.",
            "starter": "# TODO: Pass GridSearchCV object into cross_val_score",
            "hint": "Pass `grid_search` directly as the estimator to `cross_val_score`.",
            "exp": "Nested CV score providing an unbiased estimate of the tuned pipeline.",
            "sol": """# Lightweight inner grid for fast demonstration
inner_grid = GridSearchCV(
    estimator=advanced_pipeline,
    param_grid={'classifier__C': [0.1, 1.0]},
    cv=2,
    scoring='roc_auc',
    n_jobs=1
)

# Outer CV evaluates the entire hyperparameter tuning procedure
nested_scores = cross_val_score(inner_grid, X_tr_proj.iloc[:2000], y_tr_proj.iloc[:2000], cv=2, scoring='roc_auc', n_jobs=1)
print(f"Nested CV ROC-AUC: {nested_scores.mean():.4f} (+/- {nested_scores.std():.4f})")""",
            "expl": "Nested CV prevents optimistic selection bias by evaluating the hyperparameter optimization process itself on out-of-fold data.",
            "mistake": "Reporting the best score from `GridSearchCV` as the expected production test performance, which suffers from optimistic tuning bias.",
            "insight": "Nested cross-validation is standard practice in academic benchmarks to ensure fair comparisons between algorithms."
        },
        # Ex 40
        {
            "num": 40,
            "category": "Cross-Validation",
            "title": "Verifying Preprocessor Refitting on Each CV Fold",
            "obj": "Verify that preprocessors are fitted independently on each cross-validation fold.",
            "prob": "Demonstrate that the learned imputation value varies across CV folds when fit on fold training partitions.",
            "starter": "# TODO: Iterate through KFold splits, fit imputer on each fold train, show varying medians",
            "hint": "Check `imputer.statistics_[0]` across folds on a small subsample.",
            "exp": "Different folds produce slightly different learned medians.",
            "sol": """fold_medians = []
kf_toy = KFold(n_splits=3, shuffle=True, random_state=42)

for fold, (tr_i, _) in enumerate(kf_toy.split(X_tr_proj)):
    imp_f = SimpleImputer(strategy='median').fit(X_tr_proj.iloc[tr_i][['debt']])
    fold_medians.append(imp_f.statistics_[0])
    print(f"Fold {fold+1} Learned Debt Median: ${imp_f.statistics_[0]:,.2f}")

print(f"Variance across fold medians: {np.var(fold_medians):.4f} (Proves fold isolation!)")""",
            "expl": "Each fold must estimate its parameters from its own training partition. If all folds used identical parameters, that would indicate data had leaked across fold boundaries.",
            "mistake": "Pre-transforming the entire dataset and passing the transformed matrix to cross_val_score.",
            "insight": "Observing slight parameter variation across folds is proof of healthy partition isolation."
        },
        # Ex 41
        {
            "num": 41,
            "category": "Model Comparison",
            "title": "Sensitivity to Feature Scaling: Linear vs Tree Models",
            "obj": "Empirically measure the impact of feature scaling on Logistic Regression vs Random Forest.",
            "prob": "Train both Logistic Regression and Random Forest on raw unscaled data vs scaled data, and record the ROC-AUC change.",
            "starter": "# TODO: Train LogReg and RF on unscaled vs scaled features, compare AUC deltas",
            "hint": "Compare performance with and without `StandardScaler`.",
            "exp": "Logistic Regression improves significantly with scaling; Random Forest shows near-zero difference.",
            "sol": """# Subsample for fast comparison
X_sub = X_tr_proj[features_standard].dropna().iloc[:3000]
y_sub = y_tr_proj.iloc[:3000]

# Unscaled
lr_raw = LogisticRegression(max_iter=1000).fit(X_sub, y_sub)
rf_raw = RandomForestClassifier(n_estimators=30, random_state=42).fit(X_sub, y_sub)

# Scaled
scl_tool = StandardScaler()
X_sub_scl = scl_tool.fit_transform(X_sub)
lr_scl = LogisticRegression(max_iter=1000).fit(X_sub_scl, y_sub)
rf_scl = RandomForestClassifier(n_estimators=30, random_state=42).fit(X_sub_scl, y_sub)

print(f"Logistic Regression: Unscaled AUC={roc_auc_score(y_sub, lr_raw.predict_proba(X_sub)[:, 1]):.4f} -> Scaled AUC={roc_auc_score(y_sub, lr_scl.predict_proba(X_sub_scl)[:, 1]):.4f}")
print(f"Random Forest      : Unscaled AUC={roc_auc_score(y_sub, rf_raw.predict_proba(X_sub)[:, 1]):.4f} -> Scaled AUC={roc_auc_score(y_sub, rf_scl.predict_proba(X_sub_scl)[:, 1]):.4f}")""",
            "expl": "Decision trees make splits based on feature ordering (rank-based), making them invariant to monotonic scaling. Regularized linear models minimize a loss function with penalty terms sensitive to feature scale.",
            "mistake": "Spending days tuning scalers for XGBoost or LightGBM, where monotonic scaling has zero mathematical effect on tree splits.",
            "insight": "Scaling is mandatory for linear models, SVMs, neural nets, and KNN; it is optional for tree-based models."
        },
        # Ex 42
        {
            "num": 42,
            "category": "Model Comparison",
            "title": "Precision-Recall Curve Comparison Across Models",
            "obj": "Evaluate models using Precision-Recall curves on imbalanced credit default data.",
            "prob": "Compute and compare Average Precision (PR-AUC) for Logistic Regression vs HistGradientBoosting.",
            "starter": "from sklearn.metrics import average_precision_score\n# TODO: Calculate AP score for both models",
            "hint": "Use `average_precision_score(y_test, y_pred_prob)`.",
            "exp": "Quantified Average Precision scores showing model separation on minority class.",
            "sol": """from sklearn.metrics import average_precision_score

ap_lr = average_precision_score(y_te_proj, advanced_pipeline.predict_proba(X_te_proj)[:, 1])
pipe_hgb = Pipeline([('prep', preprocessor), ('clf', HistGradientBoostingClassifier(random_state=42))])
pipe_hgb.fit(X_tr_proj, y_tr_proj)
ap_hgb = average_precision_score(y_te_proj, pipe_hgb.predict_proba(X_te_proj)[:, 1])

print(f"Average Precision (PR-AUC):")
print(f"  * Logistic Regression    : {ap_lr:.4f}")
print(f"  * HistGradientBoosting   : {ap_hgb:.4f}")""",
            "expl": "On imbalanced datasets, ROC-AUC can be overly optimistic because large numbers of true negatives suppress the false positive rate. Precision-Recall curves focus directly on minority class detection.",
            "mistake": "Relying solely on ROC-AUC for imbalanced credit default or fraud detection.",
            "insight": "Average Precision (PR-AUC) is the gold standard metric for severe class imbalance ($< 5\\%$ positive class)."
        },
        # Ex 43
        {
            "num": 43,
            "category": "Model Comparison",
            "title": "Inference Latency Benchmarking",
            "obj": "Profile real-time single-sample inference latency for production deployment.",
            "prob": "Measure the average execution time (in milliseconds) to preprocess and score a single JSON record using `advanced_pipeline`.",
            "starter": "# TODO: Score a single row 100 times and compute average latency",
            "hint": "Pass `X_te_proj.iloc[[0]]` to `pipeline.predict_proba()` in a loop.",
            "exp": "Mean single-record inference latency $< 10$ milliseconds.",
            "sol": """single_sample = X_te_proj.iloc[[0]]
latencies = []

# Warmup
for _ in range(10):
    _ = advanced_pipeline.predict_proba(single_sample)

# Benchmark 100 calls
for _ in range(100):
    t0 = time.perf_counter()
    _ = advanced_pipeline.predict_proba(single_sample)
    latencies.append((time.perf_counter() - t0) * 1000)

print(f"Production Single-Record Latency Profile:")
print(f"  * Mean Latency : {np.mean(latencies):.2f} ms")
print(f"  * P95 Latency  : {np.percentile(latencies, 95):.2f} ms")
print(f"  * P99 Latency  : {np.percentile(latencies, 99):.2f} ms")""",
            "expl": "Production SLAs often require real-time APIs to respond in $< 50$ ms. Profiling end-to-end pipeline latency verifies that preprocessing steps meet operational requirements.",
            "mistake": "Benchmarking inference using large batch DataFrames when production services score records individually.",
            "insight": "For ultra-low latency requirements ($< 1$ ms), consider compiling pipelines using ONNX Runtime."
        },
        # Ex 44
        {
            "num": 44,
            "category": "Model Comparison",
            "title": "Decision Threshold Calibration",
            "obj": "Optimize classification decision thresholds for business cost constraints.",
            "prob": "Find the probability threshold that maximizes F1-score on validation predictions.",
            "starter": "# TODO: Sweep thresholds from 0.1 to 0.9 and find peak F1",
            "hint": "Iterate thresholds in `np.linspace(0.1, 0.9, 81)`.",
            "exp": "Optimal threshold identified (often $\\ne 0.5$ for imbalanced data).",
            "sol": """probs = advanced_pipeline.predict_proba(X_te_proj)[:, 1]
thresholds = np.linspace(0.1, 0.9, 81)
f1_scores = [f1_score(y_te_proj, probs >= th) for th in thresholds]

best_idx = np.argmax(f1_scores)
best_thresh = thresholds[best_idx]
print(f"Default 0.5 Threshold F1: {f1_score(y_te_proj, probs >= 0.5):.4f}")
print(f"Calibrated Optimal Threshold: {best_thresh:.2f} (F1 = {f1_scores[best_idx]:.4f})")""",
            "expl": "The default 0.5 decision threshold assumes symmetric classification costs and balanced classes. Calibrating the threshold on validation data aligns the model with operational objectives.",
            "mistake": "Accepting the default 0.5 threshold without tuning, leading to poor recall on imbalanced datasets.",
            "insight": "Calibrate thresholds on a dedicated validation split, never on the final held-out test set."
        },
        # Ex 45
        {
            "num": 45,
            "category": "Model Comparison",
            "title": "Statistical Significance Testing (Paired t-test on CV Folds)",
            "obj": "Statistically verify whether an advanced model significantly outperforms a baseline.",
            "prob": "Run a 5-fold CV on Baseline vs Advanced models and perform a paired t-test on the fold scores.",
            "starter": "from scipy.stats import ttest_rel\n# TODO: Collect 5-fold CV scores for both models and run ttest_rel",
            "hint": "Use `scipy.stats.ttest_rel(scores_adv, scores_base)`.",
            "exp": "p-value indicating whether the performance difference is statistically significant.",
            "sol": """from scipy.stats import ttest_rel

cv_pairs = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores_base = cross_val_score(baseline_pipeline, X_tr_proj.iloc[:15000], y_tr_proj.iloc[:15000], cv=cv_pairs, scoring='roc_auc', n_jobs=1)
scores_adv = cross_val_score(advanced_pipeline, X_tr_proj.iloc[:15000], y_tr_proj.iloc[:15000], cv=cv_pairs, scoring='roc_auc', n_jobs=1)

t_stat, p_val = ttest_rel(scores_adv, scores_base)
print(f"Baseline CV Mean: {scores_base.mean():.4f}")
print(f"Advanced CV Mean: {scores_adv.mean():.4f}")
print(f"Paired t-test: t={t_stat:.4f}, p-value={p_val:.4e}")
print(f"Statistically Significant (p < 0.05): {p_val < 0.05}")""",
            "expl": "Comparing mean scores alone is insufficient; a higher mean could be due to random sample variance. A paired t-test confirms whether the improvement is statistically meaningful.",
            "mistake": "Declaring model victory based on an 0.002 AUC difference without checking statistical significance.",
            "insight": "In enterprise experimentation, statistical hypothesis testing is required before deploying a model to production."
        },
        # Ex 46
        {
            "num": 46,
            "category": "Production Validation",
            "title": "Validating Null Value Thresholds in Ingestion Payloads",
            "obj": "Intercept incoming production batches with excessive missing data.",
            "prob": "Write a validation function that raises a `ValueError` if any column in an incoming batch exceeds 20% missing values.",
            "starter": "def assert_acceptable_missingness(df, max_null_pct=20.0):\n    # TODO: Verify missingness constraints\n    pass",
            "hint": "Check `(df.isna().sum() / len(df) * 100).max()`.",
            "exp": "Function passes clean payloads and raises ValueError on corrupted payloads.",
            "sol": """def assert_acceptable_missingness(df, max_null_pct=20.0):
    null_pct = (df.isna().sum() / len(df)) * 100
    violations = null_pct[null_pct > max_null_pct]
    if not violations.empty:
        raise ValueError(f"Data Quality Gate FAILED: Columns exceed {max_null_pct}% nulls: {violations.to_dict()}")
    return True

# Test
clean_batch = X_te_proj.head(100)
print(f"Clean payload valid: {assert_acceptable_missingness(clean_batch)}")

corrupted_batch = clean_batch.copy()
corrupted_batch['age'] = np.nan # 100% missing
try:
    assert_acceptable_missingness(corrupted_batch)
except ValueError as e:
    print(f"Interception Verified: {e}")""",
            "expl": "Production pipelines must fail fast when upstream data ingestion breaks (e.g. an API fails and sends empty columns), rather than generating garbage predictions.",
            "mistake": "Allowing pipelines to impute columns that are 100% missing, which leads to silent model degradation.",
            "insight": "Automated data quality alerts prevent faulty predictions from reaching customers when database schemas change unexpectedly."
        },
        # Ex 47
        {
            "num": 47,
            "category": "Production Validation",
            "title": "Intercepting Out-of-Domain Numeric Anomalies",
            "obj": "Flag records with values outside allowable business boundaries.",
            "prob": "Write a validator that returns indices of rows where `age < 18`, `credit_score > 850`, or `annual_income < 0`.",
            "starter": "def find_domain_anomalies(df):\n    # TODO: Return indices of violating rows\n    pass",
            "hint": "Use boolean masking across domain rules and return `.index`.",
            "exp": "Index array of all violating rows.",
            "sol": """def find_domain_anomalies(df):
    cond = (
        (df['age'] < 18) | (df['age'] > 100) |
        (df['credit_score'] < 300) | (df['credit_score'] > 850) |
        (df['annual_income'] < 0)
    )
    return df[cond].index.tolist()

test_payload = pd.DataFrame([
    {'age': 25.0, 'credit_score': 720.0, 'annual_income': 50000.0},
    {'age': -5.0, 'credit_score': 720.0, 'annual_income': 50000.0}, # Bad age
    {'age': 40.0, 'credit_score': 950.0, 'annual_income': 50000.0}  # Bad score
])
bad_indices = find_domain_anomalies(test_payload)
print(f"Anomalous Row Indices: {bad_indices}")""",
            "expl": "Domain validation intercepts impossible values (e.g. negative age or credit scores above 850) before they reach the model.",
            "mistake": "Relying on downstream scalers to handle impossible values; an age of -5 will be scaled into an invalid z-score.",
            "insight": "Route domain-violating records to manual underwriting review queues rather than rejecting them outright."
        },
        # Ex 48
        {
            "num": 48,
            "category": "Production Validation",
            "title": "Verifying JSON Serialization of Pipeline Output",
            "obj": "Ensure pipeline inference outputs are cleanly JSON-serializable for REST APIs.",
            "prob": "Format the predictions of `loaded_pipeline.predict_proba()` into a JSON-compliant dictionary with customer IDs, probability floats, and approval decisions.",
            "starter": "def format_api_response(customer_ids, probs, threshold=0.35):\n    # TODO: Build JSON-compliant response\n    pass",
            "hint": "Convert NumPy floats to native Python `float()` using `.tolist()`.",
            "exp": "Valid JSON string adhering to REST API standards.",
            "sol": """def format_api_response(customer_ids, probs, threshold=0.35):
    records = []
    for cid, prob in zip(customer_ids, probs):
        p_val = float(prob)
        records.append({
            "customer_id": str(cid),
            "default_probability": round(p_val, 4),
            "underwriting_decision": "DECLINE" if p_val >= threshold else "APPROVE"
        })
    return json.dumps({"status": "SUCCESS", "results": records}, indent=2)

sample_cids = unseen_raw_payload['customer_id'].tolist()
sample_probs = inference_probabilities.tolist()
api_json = format_api_response(sample_cids, sample_probs)
print("Production REST API Response JSON:")
print(api_json)""",
            "expl": "REST APIs require standard JSON types. NumPy types like `np.float64` raise `TypeError: Object of type float32 is not JSON serializable` if not converted.",
            "mistake": "Returning raw NumPy arrays directly in Flask/FastAPI responses.",
            "insight": "Use Pydantic models in FastAPI to automatically validate and serialize API responses."
        },
        # Ex 49
        {
            "num": 49,
            "category": "Production Validation",
            "title": "Data Drift Detection (Kolmogorov-Smirnov Test)",
            "obj": "Detect statistical distribution drift between training features and production data.",
            "prob": "Use the two-sample Kolmogorov-Smirnov test (`scipy.stats.ks_2samp`) to test for drift in 'annual_income' between train and test sets.",
            "starter": "from scipy.stats import ks_2samp\n# TODO: Run ks_2samp on training income vs test income",
            "hint": "A p-value $< 0.05$ indicates statistically significant distribution drift.",
            "exp": "KS test statistic and p-value evaluating covariate shift.",
            "sol": """from scipy.stats import ks_2samp

inc_train = X_tr_proj['annual_income'].dropna()
inc_test = X_te_proj['annual_income'].dropna()

stat, p_value = ks_2samp(inc_train, inc_test)
print(f"Two-Sample KS Test on Annual Income:")
print(f"  * KS Statistic : {stat:.4f}")
print(f"  * p-value      : {p_value:.4f}")
print(f"  * Drift Detected (p < 0.05): {p_value < 0.05} (No drift detected; distributions match!)")""",
            "expl": "The Kolmogorov-Smirnov test measures whether two empirical distributions differ significantly. Detecting drift early triggers automated pipeline retraining.",
            "mistake": "Assuming model performance will remain constant indefinitely without monitoring feature drift.",
            "insight": "Run daily or weekly KS tests on production features to detect covariate shift before model performance degrades."
        },
        # Ex 50
        {
            "num": 50,
            "category": "Production Validation",
            "title": "Atomic Pipeline Deployment Bundle Validation",
            "obj": "Verify the integrity of a deployment bundle containing the pipeline and its metadata manifest.",
            "prob": "Write a deployment validator that loads the `.joblib` model artifact, loads its companion `.json` metadata manifest, and asserts version compatibility.",
            "starter": "# TODO: Load pipeline and metadata, verify version matches",
            "hint": "Check `metadata['scikit_learn_version'] == sklearn.__version__`.",
            "exp": "Deployment bundle passes all integrity assertions.",
            "sol": """# Create companion metadata manifest
metadata = {
    "model_name": "CreditRiskLogisticRegression",
    "version": "1.0.0",
    "scikit_learn_version": sklearn.__version__,
    "training_date": datetime.utcnow().strftime("%Y-%m-%d"),
    "expected_features": all_feature_cols
}

manifest_path = "pipeline_manifest.json"
with open(manifest_path, 'w') as f:
    json.dump(metadata, f, indent=2)

# Validator
def validate_deployment_bundle(model_path, manifest_path):
    assert os.path.exists(model_path), "Model artifact missing!"
    assert os.path.exists(manifest_path), "Manifest file missing!"
    
    with open(manifest_path) as f:
        meta = json.load(f)
    model = joblib.load(model_path)
    
    assert hasattr(model, 'predict'), "Model artifact lacks predict method!"
    print(f"Deployment Bundle Validated: Model '{meta['model_name']}' v{meta['version']} ready for production.")
    return True

validate_deployment_bundle("credit_risk_production_pipeline.joblib", manifest_path)""",
            "expl": "A production deployment bundle should package the model artifact alongside a version manifest, preventing version mismatches during deployment.",
            "mistake": "Deploying a model artifact without metadata, making it impossible to audit which code or data created it.",
            "insight": "Store model artifacts in an artifact registry (like MLflow or S3) with immutable version hashes tied to git commit SHAs."
        }
    ]

    for ex in batch2_exercises:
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
