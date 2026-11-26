"""
part04_cv_tuning_comparison.py
Sections 24 to 31:
- Section 24: Cross-Validation Without Leakage (Why preprocessing must be inside the CV loop)
- Section 25: Stratified Cross-Validation (Preserving minority class proportions)
- Section 26: Hyperparameter Tuning with Pipeline (GridSearchCV across model & preprocessing params)
- Section 27: Tuning Preprocessing Strategies (Ablation: StandardScaler vs RobustScaler vs PowerTransformer)
- Section 28: Multi-Model Benchmark (Logistic Regression vs Random Forest vs HistGradientBoosting)
- Section 29: Fair Model Comparison Protocol (Scientific consistency across splits and metrics)
- Section 30: Class Imbalance Dynamics (Why accuracy is deceptive; F1 & ROC-AUC analysis)
- Section 31: Preprocessing with Imbalanced Targets (Fitted inside folds, class_weight='balanced')
"""

def get_cells():
    cells = []

    # Markdown: Section 24 - Cross-Validation Without Leakage
    cells.append(('markdown', """---

## 24. Cross-Validation Without Leakage: Inside the Loop

Cross-validation is designed to simulate deployment to unseen data multiple times across distinct data folds. However, if preprocessing is conducted *before* `cross_val_score()` is called, the simulation is fundamentally flawed.

```text
========================================================================================
                      CROSS-VALIDATION LEAKAGE DYNAMICS
========================================================================================

INCORRECT: Preprocessing Outside Cross-Validation
  [ X_train (60k rows) ] ──> Fit Preprocessor ──> Transformed X_train
                                                       │
         ┌───────────────────┬───────────────────┬─────┴─────────────┐
         ▼                   ▼                   ▼                   ▼
      Fold 1              Fold 2              Fold 3              Fold 4
  (Validation folds evaluate on data whose mean, std, and categories were already learned!)

----------------------------------------------------------------------------------------

CORRECT: Preprocessing Encapsulated Inside the Pipeline
  For each Fold k (1 to K):
      1. Partition into Fold_Train and Fold_Val
      2. FIT Preprocessor strictly on Fold_Train
      3. TRANSFORM Fold_Train using Fold_Train stats
      4. TRANSFORM Fold_Val using Fold_Train stats (Out-of-fold validation is completely blind!)
      5. TRAIN Model on Transformed Fold_Train
      6. EVALUATE Model on Transformed Fold_Val
========================================================================================
```

Wrapping your `ColumnTransformer` and estimator inside a Scikit-Learn `Pipeline` ensures that `cross_val_score()` and `cross_validate()` automatically execute the **correct workflow on every single fold**.
"""))

    # Markdown: Section 25 - Stratified Cross-Validation
    cells.append(('markdown', """---

## 25. Stratified Cross-Validation

In classification problems with class imbalance (such as our credit default rate of $\\sim 15.2\\%$), standard $K$-Fold cross-validation randomly partitions data, leading to folds with fluctuating default proportions. In severe cases, a fold could have $8\\%$ defaults while another has $22\\%$, inflating cross-validation variance.

`StratifiedKFold` forces each fold to preserve the exact population class proportions ($15.2\\%$ positive cases in every training fold and validation fold).
"""))

    # Code Cell: Leakage-Free Stratified CV Execution
    cells.append(('code', """# ==============================================================================
# LEAKAGE-FREE STRATIFIED CROSS-VALIDATION
# ==============================================================================
# Setup 5-Fold Stratified Splitter
cv_stratified = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Execute CV with the FULL pipeline (Estimator + Preprocessing)
cv_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

print("Executing 5-Fold Stratified Cross-Validation on Advanced Pipeline...")
t0 = time.time()
cv_results = cross_validate(
    advanced_pipeline,
    X_train,
    y_train,
    cv=cv_stratified,
    scoring=cv_metrics,
    n_jobs=1,
    return_train_score=False
)
cv_time = time.time() - t0

cv_summary = {
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    "Mean Score": [
        cv_results['test_accuracy'].mean(),
        cv_results['test_precision'].mean(),
        cv_results['test_recall'].mean(),
        cv_results['test_f1'].mean(),
        cv_results['test_roc_auc'].mean()
    ],
    "Std Dev": [
        cv_results['test_accuracy'].std(),
        cv_results['test_precision'].std(),
        cv_results['test_recall'].std(),
        cv_results['test_f1'].std(),
        cv_results['test_roc_auc'].std()
    ]
}

cv_df = pd.DataFrame(cv_summary)
print(f"Cross-Validation Completed in {cv_time:.2f} seconds.")
print("\\n--- 5-FOLD STRATIFIED CV PERFORMANCE (LEAK-FREE) ---")
print(cv_df.to_string(index=False))
"""))

    # Markdown: Section 26 - Hyperparameter Tuning with Pipeline
    cells.append(('markdown', """---

## 26. Hyperparameter Tuning Inside the Pipeline

When tuning hyperparameters using `GridSearchCV` or `RandomizedSearchCV`, the search algorithm must evaluate candidate parameters across cross-validation folds. 

Because our pipeline encapsulates both the preprocessor and the classifier, hyperparameter tuning simultaneously explores:
1. **Model Hyperparameters**: e.g., regularization strength `classifier__C`, class weights `classifier__class_weight`.
2. **Preprocessing Hyperparameters**: e.g., categorical grouping threshold `preprocessor__cat__rare_grouper__min_frequency`.

Every candidate configuration is refitted strictly within each fold's training partition.
"""))

    # Code Cell: Hyperparameter Tuning via GridSearchCV
    cells.append(('code', """# ==============================================================================
# HYPERPARAMETER & PREPROCESSING TUNING VIA GRIDSEARCHCV
# ==============================================================================
param_grid = {
    'classifier__C': [0.1, 1.0],
    'classifier__class_weight': [None, 'balanced'],
    'preprocessor__cat__rare_grouper__min_frequency': [0.01, 0.02]
}

# 3-Fold Stratified search on representative partition for fast, responsive tuning
cv_grid = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
X_train_sub = X_train.iloc[:15000]
y_train_sub = y_train.iloc[:15000]

grid_search = GridSearchCV(
    estimator=advanced_pipeline,
    param_grid=param_grid,
    scoring='f1',
    cv=cv_grid,
    n_jobs=1,
    verbose=0
)

print("Starting Hyperparameter Tuning across Preprocessor & Estimator...")
t0 = time.time()
grid_search.fit(X_train_sub, y_train_sub)
t_grid = time.time() - t0

print(f"\\nTuning Completed in {t_grid:.2f} seconds.")
print(f"Optimal Parameters Found:\\n{grid_search.best_params_}")
print(f"Best Out-of-Fold F1 Score: {grid_search.best_score_:.4f}")

# Refit optimal pipeline on full training data
best_pipeline = grid_search.best_estimator_
best_pipeline.fit(X_train, y_train)

# Evaluate Best Tuned Model on Untouched Test Set
y_pred_best = best_pipeline.predict(X_test)
y_prob_best = best_pipeline.predict_proba(X_test)[:, 1]

print("\\n--- TUNED MODEL TEST SET PERFORMANCE ---")
print(f"Test Accuracy : {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Test Precision: {precision_score(y_test, y_pred_best, zero_division=0):.4f}")
print(f"Test Recall   : {recall_score(y_test, y_pred_best):.4f}")
print(f"Test F1 Score : {f1_score(y_test, y_pred_best):.4f}")
print(f"Test ROC-AUC  : {roc_auc_score(y_test, y_prob_best):.4f}")
"""))

    # Markdown: Section 27 - Tuning Preprocessing Strategies
    cells.append(('markdown', """---

## 27. Tuning Preprocessing Strategies: StandardScaler vs. RobustScaler

A common question in applied data science is: *Should I use `StandardScaler`, `RobustScaler`, or a non-linear `PowerTransformer`?*

Rather than guessing, we evaluate preprocessing strategies **empirically within the pipeline**.

Below, we construct an ablation study testing two distinct scaling transformations on numerical features while holding the classifier architecture constant:
- **Strategy 1**: Standard scaling ($\mu = 0, \sigma = 1$).
- **Strategy 2**: Robust scaling (Median and Interquartile Range, resistant to outliers).
"""))

    # Code Cell: Preprocessing Strategy Comparison
    cells.append(('code', """# ==============================================================================
# EMPIRICAL COMPARISON: STANDARD SCALER VS ROBUST SCALER IN PIPELINE
# ==============================================================================
pipe_all_standard = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), all_num_cols),
        ('cat', pipe_categorical, features_categorical)
    ]
)

pipe_all_robust = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ]), all_num_cols),
        ('cat', pipe_categorical, features_categorical)
    ]
)

pipe_std_model = Pipeline([('prep', pipe_all_standard), ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])
pipe_rob_model = Pipeline([('prep', pipe_all_robust), ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])

cv_fast = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
score_std = cross_val_score(pipe_std_model, X_train, y_train, cv=cv_fast, scoring='roc_auc', n_jobs=1).mean()
score_rob = cross_val_score(pipe_rob_model, X_train, y_train, cv=cv_fast, scoring='roc_auc', n_jobs=1).mean()

print("--- EMPIRICAL PREPROCESSING COMPARISON (3-Fold CV ROC-AUC) ---")
print(f"Pipeline with StandardScaler: ROC-AUC = {score_std:.4f}")
print(f"Pipeline with RobustScaler  : ROC-AUC = {score_rob:.4f}")
print(f"Delta: {score_rob - score_std:+.4f}")
"""))

    # Markdown: Section 28 - Model Comparison Across Algorithmic Families
    cells.append(('markdown', """---

## 28. Multi-Model Benchmark Across Algorithmic Families

Different algorithms exhibit fundamentally distinct relationships with preprocessed data:
1. **Regularized Linear Models (`LogisticRegression`)**:
   - Extremely sensitive to feature scale. An unscaled feature with variance $10^6$ will completely dominate the $L_1/L_2$ penalty term.
   - Strictly linear in the log-odds; non-linear transformations (`log1p`, Yeo-Johnson) directly improve linear separability.
2. **Ensemble Bagging Trees (`RandomForestClassifier`)**:
   - Invariant to monotonic scaling and transformations. A decision split at $\\text{Income} = 50,000$ is identical to a split at $\\log(50,000)$.
   - Sensitive to high-cardinality one-hot encoding (can cause deep, sparse, inefficient trees).
3. **Histogram Gradient Boosting (`HistGradientBoostingClassifier`)**:
   - State-of-the-art native tabular model. Bins continuous variables into 256 integer histograms.
   - Natively supports missing values and categorical features, but benefits from rare category grouping.

We benchmark all three families under the same pipeline structure.
"""))

    # Code Cell: Multi-Model Benchmark Execution
    cells.append(('code', """# ==============================================================================
# MULTI-MODEL BENCHMARK (LOGISTIC REGRESSION VS RANDOM FOREST VS HIST-GBDT)
# ==============================================================================
candidate_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=60, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=80, max_depth=6, random_state=RANDOM_STATE)
}

benchmark_records = []

for name, model in candidate_models.items():
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_duration = time.time() - t0
    
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else y_pred
    
    benchmark_records.append({
        "Model": name,
        "TrainTime_sec": fit_duration,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred),
        "F1_Score": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob)
    })

benchmark_df = pd.DataFrame(benchmark_records)
print("--- FAIR MULTI-MODEL BENCHMARK ON IDENTICAL TEST DATA ---")
print(benchmark_df.to_string(index=False))
"""))

    # Markdown: Section 29 - Fair Model Comparison Protocol
    cells.append(('markdown', """---

## 29. Fair Model Comparison Protocol

To ensure integrity when comparing models, senior engineers enforce a strict protocol:
1. **Identical Splitting**: Every model must be trained on the exact same `X_train` and evaluated on the exact same `X_test`.
2. **Identical Target Definition**: The target column must not undergo differing binarizations.
3. **Consistent Evaluation Metrics**: Models must be evaluated on the same metric set (e.g. F1-score or ROC-AUC for imbalanced credit risk).
4. **No Test-Set Feedback**: Hyperparameters must never be chosen based on `X_test` scores.
5. **Compute Transparency**: Inference latency and training duration must be recorded alongside predictive metrics.
"""))

    # Markdown: Section 30 - Class Imbalance Dynamics
    cells.append(('markdown', """---

## 30. Class Imbalance Dynamics: Why Accuracy is Misleading

In our credit default dataset, non-defaulters account for $\\sim 84.8\\%$ of the population.

Consider a trivial "Null Classifier" that predicts $y = 0$ for every single customer:
- **Accuracy**: $84.8\\%$ (appears deceptively high to business stakeholders).
- **Recall for Default**: $0.0\\%$ (catastrophic failure; every loan default is missed).
- **F1 Score**: $0.0$.

For imbalanced classification:
- **Precision**: When the model flags a default risk, how often is it correct?
- **Recall**: What fraction of actual defaulters did the model successfully intercept?
- **ROC-AUC**: Across all decision thresholds, how well does the model rank risky accounts above safe accounts?
"""))

    # Markdown: Section 31 - Preprocessing with Imbalanced Targets
    cells.append(('markdown', """---

## 31. Preprocessing with Imbalanced Targets

When handling imbalanced targets, remember two key principles:
1. **Preprocessing is Unsupervised**: Imputation, scaling, and one-hot encoding do not use the target $y$. However, they must still be fitted strictly on training folds to prevent feature leakage.
2. **Cost-Sensitive Learning**: Instead of risky oversampling before splitting, pass `class_weight='balanced'` to the estimator. This weights the loss function inversely proportional to class frequencies:
   $$w_c = \\frac{N}{2 \\cdot N_c}$$
   This requires zero dataset synthetic resampling and avoids duplicate-sample leakage.
"""))

    return cells
