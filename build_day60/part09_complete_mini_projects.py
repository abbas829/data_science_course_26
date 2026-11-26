"""
part09_complete_mini_projects.py
Chapter 16: Complete Regression Mini-Project
Chapter 17: Complete Classification Mini-Project
"""

def get_cells():
    cells = []
    
    # Chapter 16 Markdown: Regression Mini-Project Overview
    cells.append(("markdown", r"""# Chapter 16: Complete Regression Mini-Project

## 1. Project Objective & Problem Formulation
* **Business Objective:** Build an Automated Property Valuation Engine to predict fair residential market prices ($y$) based on physical and geographic housing characteristics.
* **Target Variable:** `price` (Continuous scalar in USD, strictly positive).
* **Evaluation Criteria:** Minimize Root Mean Squared Error (RMSE) to avoid catastrophic valuation mispricing, while maintaining high explanatory power ($R^2 > 0.85$).
* **Operational Constraint:** Sub-5 millisecond prediction latency per property; full pipeline encapsulation for zero-friction production inference.

---

## The 16-Step Regression Modeling Protocol
1. Define prediction objective and operational constraints.
2. Audit dataset schema, missingness, and distributions.
3. Establish 60/20/20 train/val/test splits; freeze test partition.
4. Establish naive mean baseline (`DummyRegressor`).
5. Fit benchmark Ordinary Least Squares (`LinearRegression`).
6. Fit non-linear tree model (`DecisionTreeRegressor`).
7. Fit ensemble model (`RandomForestRegressor`).
8. Compare candidate metrics on validation data.
9. Conduct 5-fold cross-validation on development data.
10. Tune top candidate hyperparameter grid.
11. Perform residual diagnostics and error audit.
12. Select and freeze winning architecture.
13. Execute final evaluation exactly ONCE on untouched test set.
14. Serialize complete end-to-end pipeline with `joblib`.
15. Reload pipeline and predict on raw production records.
16. Document model governance, limitations, and drift monitoring.
"""))

    # Chapter 16 Code: Steps 1-13 Execution
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Step 1 - 12: Regression Modeling Workflow Execution
# -------------------------------------------------------------------------
print("=" * 80)
print("EXECUTING REGRESSION MINI-PROJECT (HOUSE PRICE PREDICTION)")
print("=" * 80)

# Step 4: Baseline
reg_dummy = DummyRegressor(strategy="mean")
reg_dummy.fit(X_house_train, y_house_train)

# Step 5: Linear Regression Pipeline
pipe_ols = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])
pipe_ols.fit(X_house_train, y_house_train)

# Step 6: Decision Tree
pipe_dt = Pipeline([
    ('model', DecisionTreeRegressor(max_depth=5, random_state=SEED))
])
pipe_dt.fit(X_house_train, y_house_train)

# Step 7: Random Forest
pipe_rf = Pipeline([
    ('model', RandomForestRegressor(n_estimators=50, max_depth=8, random_state=SEED, n_jobs=-1))
])
pipe_rf.fit(X_house_train, y_house_train)

# Step 8: Compare on Validation Data
models_reg = {
    'Dummy Mean': reg_dummy,
    'OLS (Scaled)': pipe_ols,
    'Decision Tree': pipe_dt,
    'Random Forest': pipe_rf
}

val_reg_records = []
for name, m in models_reg.items():
    pred = m.predict(X_house_val)
    scores = compute_regression_metrics(y_house_val, pred)
    val_reg_records.append({
        'Model': name,
        'Val MAE ($)': scores['MAE'],
        'Val RMSE ($)': scores['RMSE'],
        'Val R2': scores['R2']
    })

df_reg_val_table = pd.DataFrame(val_reg_records)
print("Step 8: Validation Performance Benchmark:")
display(df_reg_val_table.round(3))

# Step 9: 5-Fold Cross-Validation on Development Data (OLS vs RF)
cv_kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_ols_rmse = -cross_val_score(pipe_ols, X_house_dev, y_house_dev, scoring='neg_root_mean_squared_error', cv=cv_kfold)
cv_rf_rmse = -cross_val_score(pipe_rf, X_house_dev, y_house_dev, scoring='neg_root_mean_squared_error', cv=cv_kfold)

print(f"\nStep 9: 5-Fold CV Mean RMSE:")
print(f"  OLS Pipeline   : ${cv_ols_rmse.mean():,.2f} ± ${cv_ols_rmse.std():,.2f}")
print(f"  Random Forest  : ${cv_rf_rmse.mean():,.2f} ± ${cv_rf_rmse.std():,.2f}")

# Step 10: Tune Linear Model via Ridge Regularization
param_grid_ridge = {'model__alpha': [0.1, 1.0, 10.0, 100.0, 500.0]}
pipe_ridge = Pipeline([
    ('scaler', StandardScaler()),
    ('model', Ridge(random_state=SEED))
])
grid_ridge = GridSearchCV(pipe_ridge, param_grid_ridge, scoring='neg_root_mean_squared_error', cv=5)
grid_ridge.fit(X_house_dev, y_house_dev)
print(f"\nStep 10: Best Ridge Regularization Alpha: {grid_ridge.best_params_['model__alpha']}")

# Step 12: Select Winning Model
winning_reg_pipeline = grid_ridge.best_estimator_

# Step 13: Final Evaluation on Untouched Test Set (ONCE)
final_test_pred = winning_reg_pipeline.predict(X_house_test)
final_test_metrics = compute_regression_metrics(y_house_test, final_test_pred)

print("\n" + "=" * 80)
print("Step 13: FINAL UNBIASED TEST SET EVALUATION (HOUSE PRICES)")
print("=" * 80)
for k, v in final_test_metrics.items():
    print(f"  Test {k:6s}: {v:12.2f}")
print("=" * 80)
"""))

    # Chapter 16 Code: Serialization & Serving (Steps 14-16)
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Step 14: Serialize Complete Fitted Pipeline
# -------------------------------------------------------------------------
REG_MODEL_FILE = "house_price_production_pipeline.joblib"
joblib.dump(winning_reg_pipeline, REG_MODEL_FILE)
print(f"Step 14: Saved fitted pipeline to {REG_MODEL_FILE} ({os.path.getsize(REG_MODEL_FILE) / 1024:.1f} KB)")

# Step 15: Reload and Predict on New Raw Records
reloaded_reg_pipe = joblib.load(REG_MODEL_FILE)

# Create two un-preprocessed new housing transactions
new_houses_raw = pd.DataFrame([
    {'area_sqft': 1850.0, 'bedrooms': 3, 'bathrooms': 2, 'house_age': 12.0, 'distance_to_city': 8.5},
    {'area_sqft': 3400.0, 'bedrooms': 5, 'bathrooms': 4, 'house_age': 2.0, 'distance_to_city': 4.2}
])

new_house_predictions = reloaded_reg_pipe.predict(new_houses_raw)

new_houses_raw['predicted_valuation'] = np.round(new_house_predictions, 2)
print("\nStep 15: Inference on Unseen Real-World Input Records:")
display(new_houses_raw)
"""))

    cells.append(("markdown", r"""### Step 16: Operational Considerations & Limitations (Regression)
1. **Model Governance & Assumptions:** The model relies on an additive linear structure with Gaussian errors. It assumes future real estate transactions follow the same macroeconomic regime.
2. **Failure Modes:** Severe valuation errors will occur if applied to non-standard properties (e.g., historic mansions $> 8,000$ sqft, rural farms with zero city connectivity).
3. **Drift Monitoring:** Production monitoring must track Feature Drift (Kolmogorov-Smirnov tests on `area_sqft` and `house_age`) and Target Drift (median valuation price tracking).
"""))

    # Chapter 17 Markdown: Classification Mini-Project Overview
    cells.append(("markdown", r"""# Chapter 17: Complete Classification Mini-Project

## 1. Project Objective & Problem Formulation
* **Business Objective:** Predict customer subscription churn ($y \in \{0, 1\}$) 30 days prior to contract expiration to enable targeted customer retention campaigns.
* **Target Variable:** `churn` (Binary, with $\approx 24\%$ positive prevalence).
* **Cost Structure:** False Negative (missed churner) = **\$450** lost lifetime value; False Positive (unnecessary promotion) = **\$30** promotional incentive cost.
* **Operational Constraint:** Probabilistic scoring required to prioritize high-risk, high-value accounts; end-to-end preprocessing inside serialized pipeline.

---

## The 16-Step Classification Modeling Protocol
1. Define prediction objective and asymmetric business costs.
2. Inspect target class distribution and feature types.
3. Establish 60/20/20 stratified partitions; freeze test partition.
4. Establish naive majority class baseline (`DummyClassifier`).
5. Fit benchmark `LogisticRegression` inside mixed-type pipeline.
6. Fit non-linear `DecisionTreeClassifier` pipeline.
7. Fit ensemble `RandomForestClassifier` pipeline.
8. Compare candidate metrics (ROC-AUC, PR-AUC, F1) on validation data.
9. Perform 5-fold stratified cross-validation on development data.
10. Tune top candidate hyperparameters optimizing for ROC-AUC.
11. Sweep decision thresholds $\tau \in [0.1, 0.9]$ on validation data against business cost matrix.
12. Select winning pipeline and freeze optimal operating threshold $\tau^*$.
13. Execute final evaluation exactly ONCE on untouched test set at $\tau^*$.
14. Serialize complete end-to-end pipeline with `joblib`.
15. Reload pipeline and predict probabilities and retention actions on raw records.
16. Document ethical guidelines, model limitations, and post-deployment monitoring.
"""))

    # Chapter 17 Code: Steps 1-13 Execution
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Step 1 - 12: Classification Modeling Workflow Execution
# -------------------------------------------------------------------------
print("=" * 80)
print("EXECUTING CLASSIFICATION MINI-PROJECT (CUSTOMER CHURN PREDICTION)")
print("=" * 80)

# Step 4: Baseline
clf_dummy = DummyClassifier(strategy="most_frequent")
clf_dummy.fit(X_churn_train, y_churn_train)

# Step 5: Logistic Regression Pipeline
pipe_lr = Pipeline([
    ('prep', preprocessor_churn),
    ('clf', LogisticRegression(random_state=SEED))
])
pipe_lr.fit(X_churn_train, y_churn_train)

# Step 6: Decision Tree Pipeline
pipe_tree = Pipeline([
    ('prep', preprocessor_churn),
    ('clf', DecisionTreeClassifier(max_depth=5, random_state=SEED))
])
pipe_tree.fit(X_churn_train, y_churn_train)

# Step 7: Random Forest Pipeline
pipe_forest = Pipeline([
    ('prep', preprocessor_churn),
    ('clf', RandomForestClassifier(n_estimators=50, max_depth=6, random_state=SEED, n_jobs=-1))
])
pipe_forest.fit(X_churn_train, y_churn_train)

# Step 8: Compare on Validation Data
models_clf = {
    'Dummy Majority': clf_dummy,
    'Logistic Regression': pipe_lr,
    'Decision Tree': pipe_tree,
    'Random Forest': pipe_forest
}

val_clf_records = []
for name, m in models_clf.items():
    pred = m.predict(X_churn_val)
    prob = m.predict_proba(X_churn_val)[:, 1] if hasattr(m, 'predict_proba') else None
    scores = compute_classification_metrics(y_churn_val, pred, prob)
    val_clf_records.append({
        'Model': name,
        'Accuracy': scores['Accuracy'],
        'Precision': scores['Precision'],
        'Recall': scores['Recall'],
        'F1': scores['F1'],
        'ROC-AUC': scores.get('ROC-AUC', 0.5)
    })

df_clf_val_table = pd.DataFrame(val_clf_records)
print("Step 8: Validation Performance Benchmark:")
display(df_clf_val_table.round(4))

# Step 9: 5-Fold Stratified CV on Development Data (LR vs RF)
cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_lr_auc = cross_val_score(pipe_lr, X_churn_dev, y_churn_dev, scoring='roc_auc', cv=cv_strat)
cv_rf_auc = cross_val_score(pipe_forest, X_churn_dev, y_churn_dev, scoring='roc_auc', cv=cv_strat)

print(f"\nStep 9: 5-Fold Stratified CV Mean ROC-AUC:")
print(f"  Logistic Regression : {cv_lr_auc.mean():.4f} ± {cv_lr_auc.std():.4f}")
print(f"  Random Forest       : {cv_rf_auc.mean():.4f} ± {cv_rf_auc.std():.4f}")

# Step 11: Threshold Optimization on Validation Data (Logistic Regression)
val_probs = pipe_lr.predict_proba(X_churn_val)[:, 1]
tau_sweep = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
best_tau = 0.50
min_business_loss = float('inf')

for tau in tau_sweep:
    y_pred_t = (val_probs >= tau).astype(int)
    cm_t = confusion_matrix(y_churn_val, y_pred_t)
    tn, fp, fn, tp = cm_t.ravel()
    cost = (fn * 450.0) + (fp * 30.0)
    if cost < min_business_loss:
        min_business_loss = cost
        best_tau = tau

print(f"\nStep 11: Optimal Business Decision Threshold: tau* = {best_tau:.2f} (Expected Loss: ${min_business_loss:,.2f})")

# Step 12: Select and Freeze Workflow
winning_clf_pipeline = pipe_lr
FROZEN_THRESHOLD: float = best_tau

# Step 13: Final Evaluation on Untouched Test Set at Frozen Threshold (ONCE)
test_probs = winning_clf_pipeline.predict_proba(X_churn_test)[:, 1]
test_pred_optimal = (test_probs >= FROZEN_THRESHOLD).astype(int)

final_test_clf_metrics = compute_classification_metrics(y_churn_test, test_pred_optimal, test_probs)
cm_test = confusion_matrix(y_churn_test, test_pred_optimal)
tn_t, fp_t, fn_t, tp_t = cm_test.ravel()
final_test_loss = (fn_t * 450.0) + (fp_t * 30.0)

print("\n" + "=" * 80)
print(f"Step 13: FINAL UNBIASED TEST SET EVALUATION (CHURN AT tau* = {FROZEN_THRESHOLD:.2f})")
print("=" * 80)
for k, v in final_test_clf_metrics.items():
    print(f"  Test {k:10s}: {v:8.4f}")
print(f"  Test Cost Loss : ${final_test_loss:,.2f}")
print(f"  Test Confusion Matrix:\n    TN={tn_t}, FP={fp_t}\n    FN={fn_t}, TP={tp_t}")
print("=" * 80)
"""))

    # Chapter 17 Code: Serialization & Serving (Steps 14-16)
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Step 14: Serialize Complete Fitted Pipeline
# -------------------------------------------------------------------------
CLF_MODEL_FILE = "customer_churn_production_pipeline.joblib"
joblib.dump(winning_clf_pipeline, CLF_MODEL_FILE)
print(f"Step 14: Saved fitted pipeline to {CLF_MODEL_FILE} ({os.path.getsize(CLF_MODEL_FILE) / 1024:.1f} KB)")

# Step 15: Reload and Predict on New Raw Customer Records
reloaded_clf_pipe = joblib.load(CLF_MODEL_FILE)

# Create two un-preprocessed new customer profiles
new_customers_raw = pd.DataFrame([
    {
        'tenure_months': 3,
        'monthly_charges': 95.50,
        'support_calls': 4,
        'contract_type': 'Month-to-Month',
        'payment_method': 'Electronic Check'
    },
    {
        'tenure_months': 48,
        'monthly_charges': 42.00,
        'support_calls': 0,
        'contract_type': 'Two-Year',
        'payment_method': 'Credit Card'
    }
])

pred_probs = reloaded_clf_pipe.predict_proba(new_customers_raw)[:, 1]
actions = ["Intervene with Retention Incentive" if p >= FROZEN_THRESHOLD else "Standard Service" for p in pred_probs]

new_customers_raw['churn_probability'] = np.round(pred_probs, 4)
new_customers_raw['operational_action'] = actions

print("\nStep 15: Inference on Unseen Real-World Customer Records:")
display(new_customers_raw)
"""))

    cells.append(("markdown", r"""### Step 16: Operational Governance & Limitations (Classification)
1. **Probabilities Are Not Proof:** A churn probability of 0.72 indicates high historical statistical risk; it does not constitute proof that the customer intends to cancel.
2. **Human-in-the-Loop Interventions:** Automated interventions should be positive (loyalty discounts, outreach) rather than punitive (service restrictions).
3. **Monitoring Needs:** Monitor population stability index (PSI) for `support_calls` and `monthly_charges` monthly to detect macro changes in customer behavior.
"""))

    return cells
