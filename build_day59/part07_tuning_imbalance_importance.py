"""
part07_tuning_imbalance_importance.py
Chapters 11, 12, & 13: Hyperparameter Tuning, Class Imbalance Without Leakage, and Feature Inspection
Covers GridSearchCV inside pipelines with GroupKFold, class_weight='balanced', SMOTE leakage theory,
and permutation feature importance on validation partitions.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 11 Introduction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 11: Cross-Validation and Hyperparameter Tuning

### 11.1 Hyperparameters vs. Learned Parameters

- **Learned Parameters:** Quantities estimated directly by minimizing empirical risk over training instances (e.g., logistic regression weights $\mathbf{w}$, tree split thresholds).
- **Hyperparameters:** Structural configurations set before training that govern model complexity and optimization dynamics (e.g., tree `max_depth`, $L_2$ regularization parameter $C$, learning rate).

### 11.2 Tuning Strictly Inside the Pipeline

When tuning hyperparameters using `GridSearchCV` or `RandomizedSearchCV`, **the search object must wrap the entire Pipeline**. If preprocessing is performed outside, data from validation folds leaks into the search process, leading to optimistic selection of hyperparameter configurations that overfit the validation splits.

Furthermore, if the data contains entity groups (such as customer IDs), the cross-validation splitter passed to `GridSearchCV(cv=...)` MUST be a group-aware splitter such as `GroupKFold`.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Hyperparameter Tuning with Group-Aware Pipeline
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# We tune LogisticRegression hyperparameters using GroupKFold cross-validation
# Subsample development data slightly for fast, deterministic execution
tune_sample = X_dev_train.copy()
tune_sample_y = y_dev_train.copy()

# Base pipeline with preprocessing
tune_pipeline = Pipeline([
    ('prep', preprocessor),
    ('clf', LogisticRegression(max_iter=1000, random_state=42))
])

# Define parameter grid
param_grid = {
    'clf__C': [0.01, 0.1, 1.0, 10.0],
    'clf__class_weight': [None, 'balanced']
}

# GroupKFold ensures no customer appears in both train and validation folds during tuning
gkf_tuning = GroupKFold(n_splits=3)

grid_search = GridSearchCV(
    estimator=tune_pipeline,
    param_grid=param_grid,
    scoring='average_precision',  # PR-AUC optimal for imbalanced credit default
    cv=gkf_tuning,
    n_jobs=-1,
    return_train_score=True
)

print("Executing GridSearchCV with GroupKFold cross-validation...")
t_start = time.time()
grid_search.fit(tune_sample, tune_sample_y, groups=tune_sample['customer_id'])
t_elapsed = time.time() - t_start

print(f"Grid search completed in {t_elapsed:.2f} seconds.")
print(f"Best Hyperparameters: {grid_search.best_params_}")
print(f"Best Mean CV PR-AUC:  {grid_search.best_score_:.4f}")
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Markdown - Chapter 12 Introduction: Class Imbalance Without Leakage
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 12: Class Imbalance Without Leakage

### 12.1 The Mathematics of Class Weighting

Instead of physically duplicating minority samples or synthesizing records prior to splitting (which contaminates the validation set), Scikit-Learn allows algorithmic reweighting via `class_weight='balanced'`.

For binary classes $y \in \{0, 1\}$, the loss for class $j$ is scaled by:

$$w_j = \frac{N}{2 \cdot N_j}$$

Where:
- $N$ is the total number of training samples.
- $N_j$ is the number of samples in class $j$.

This assigns substantially higher penalty to errors on the rare default class without altering the dataset size or contaminating validation partitions.
"""))

    # -------------------------------------------------------------------------
    # Cell 4: Code - Class Weighting Comparison
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Compare standard unweighted Logistic Regression vs balanced Logistic Regression
lr_unweighted = Pipeline([
    ('prep', preprocessor),
    ('clf', LogisticRegression(C=1.0, class_weight=None, max_iter=1000, random_state=42))
])

lr_balanced = Pipeline([
    ('prep', preprocessor),
    ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42))
])

lr_unweighted.fit(X_dev_train, y_dev_train)
lr_balanced.fit(X_dev_train, y_dev_train)

# Evaluate on Validation Set
p_unw = lr_unweighted.predict(X_dev_val)
pr_unw = lr_unweighted.predict_proba(X_dev_val)[:, 1]
m_unw = summarize_binary_metrics(y_dev_val, p_unw, pr_unw, "LR Unweighted")

p_bal = lr_balanced.predict(X_dev_val)
pr_bal = lr_balanced.predict_proba(X_dev_val)[:, 1]
m_bal = summarize_binary_metrics(y_dev_val, p_bal, pr_bal, "LR Balanced")

imbalance_comp = pd.DataFrame([m_unw, m_bal]).set_index('model')
print("=== Impact of class_weight='balanced' on Default Recall & Precision ===")
display(imbalance_comp[['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc']])
"""))

    # -------------------------------------------------------------------------
    # Cell 5: Markdown - Chapter 13 Introduction: Feature Inspection
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 13: Feature Inspection and Model Interpretation

### 13.1 Permutation Importance on Held-Out Validation Data

Why is model-based feature importance (such as Gini impurity decrease in Random Forests) dangerous?
1. **In-Sample Bias:** Impurity importances are computed on the training set, overstating the importance of overfit features.
2. **Cardinality Bias:** High-cardinality features offer more split opportunities, receiving artificially inflated scores.

**Permutation Importance** overcomes both flaws:
For each feature $j$ on the **Validation Set**:
1. Compute the baseline validation score: $s_{\text{base}} = \text{Metric}(y_{\text{val}}, \hat{f}(X_{\text{val}}))$.
2. Permute column $j$ randomly: $\tilde{X}_{\text{val}}^{(j)}$.
3. Re-evaluate the model: $s_{\text{perm}} = \text{Metric}(y_{\text{val}}, \hat{f}(\tilde{X}_{\text{val}}^{(j)}))$.
4. Importance is the performance degradation: $I(j) = s_{\text{base}} - s_{\text{perm}}$.

> [!NOTE]
> Feature importance measures **predictive association**, NOT causal mechanisms. A high importance indicates strong correlation within the observed distribution, but does not prove intervention will change the outcome.
"""))

    # -------------------------------------------------------------------------
    # Cell 6: Code - Permutation Importance Evaluation & Plot
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# We evaluate Permutation Importance on the held-out validation set using our best model
perm_results = permutation_importance(
    estimator=best_pipeline,
    X=X_dev_val,
    y=y_dev_val,
    scoring='average_precision',
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

perm_importance_df = pd.DataFrame({
    'feature': X_dev_val.columns,
    'importance_mean': perm_results.importances_mean,
    'importance_std': perm_results.importances_std
}).sort_values(by='importance_mean', ascending=False)

print("=== Permutation Feature Importance (Evaluated on Validation Partition) ===")
display(perm_importance_df.head(8))

# Figure 7: Top Permutation Feature Importances
plt.figure()
top_features = perm_importance_df.head(6).sort_values(by='importance_mean')
plt.barh(top_features['feature'], top_features['importance_mean'], xerr=top_features['importance_std'])
plt.title("Figure 7: Validation Permutation Importance (PR-AUC Loss)")
plt.xlabel("Mean Loss in PR-AUC upon Permutation")
plt.ylabel("Raw Feature Name")
plt.grid(True)
plt.show()
"""))

    return cells
