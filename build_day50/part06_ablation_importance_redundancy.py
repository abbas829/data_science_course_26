"""
part06_ablation_importance_redundancy.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Sections 32 to 36:
- Sec 32: Baseline vs Engineered Model (Model A vs Model B Comparison & ROC Curves)
- Sec 33: Feature Ablation Study (Stepwise Marginal Value of 5 Feature Blocks)
- Sec 34: Feature Importance Analysis (HistGradientBoosting / Permutation Importance)
- Sec 35: Feature Correlation Analysis (Correlation Matrix & Heatmap)
- Sec 36: Feature Redundancy & Multicollinearity (Detection of |r| > 0.98 & Pruning)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 32 Baseline vs Engineered Model
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 32. Baseline vs. Engineered Model: Empirical Performance Comparison

We now conduct a head-to-head empirical showdown:
* **Model A (Baseline)**: Trained strictly on raw demographic, transactional, and balance variables without engineered domain features.
* **Model B (Engineered)**: Trained on the complete feature set including financial ratios, behavioral rates, recency, multi-table aggregations, and interactions.

We evaluate both algorithms across:
1. `LogisticRegression` (Linear Model Family)
2. `HistGradientBoostingClassifier` (Modern Tree Ensemble Family)
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Code — Train & Compare Model A vs Model B
    # -------------------------------------------------------------------------
    code_compare = r"""# =============================================================================
# MODEL A (RAW) VS. MODEL B (ENGINEERED) EMPIRICAL COMPARISON
# =============================================================================
# Prepare Train/Test Split on Fully Featured Dataset
X_full = df_featured.drop(columns=['customer_id', 'signup_date', 'last_activity_date', 'default_risk'])
y_full = df_featured['default_risk']

# Re-split using identical random state for strict comparison
X_train_full, X_test_full, y_train_f, y_test_f = train_test_split(
    X_full, y_full, test_size=0.20, random_state=RANDOM_STATE, stratify=y_full
)

# Identify numerical and categorical columns in full feature set
all_num_cols = X_train_full.select_dtypes(include=[np.number]).columns.tolist()
all_cat_cols = X_train_full.select_dtypes(include=['object', 'category']).columns.tolist()

print(f"Engineered Dataset Total Features: {X_train_full.shape[1]}")
print(f"  * Numeric Features     : {len(all_num_cols)}")
print(f"  * Categorical Features : {len(all_cat_cols)}")

# Build Production ColumnTransformer for Engineered Features
full_preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), all_num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ]), all_cat_cols)
    ],
    remainder='drop'
)

# Pipeline B1: Logistic Regression on Engineered Features
pipeline_lr_eng = Pipeline([
    ('preprocessor', full_preprocessor),
    ('classifier', LogisticRegression(max_iter=500, random_state=RANDOM_STATE))
])

# Pipeline B2: Gradient Boosting on Engineered Features
pipeline_gb_eng = Pipeline([
    ('preprocessor', full_preprocessor),
    ('classifier', HistGradientBoostingClassifier(max_iter=60, random_state=RANDOM_STATE))
])

print("\nTraining Model B1: Logistic Regression on Engineered Features...")
t0 = time.time()
pipeline_lr_eng.fit(X_train_full, y_train_f)
t_lr_eng = time.time() - t0

print("Training Model B2: HistGradientBoosting on Engineered Features...")
t0 = time.time()
pipeline_gb_eng.fit(X_train_full, y_train_f)
t_gb_eng = time.time() - t0

# Evaluate Model B1
y_pred_lr_eng = pipeline_lr_eng.predict(X_test_full)
y_prob_lr_eng = pipeline_lr_eng.predict_proba(X_test_full)[:, 1]

# Evaluate Model B2
y_pred_gb_eng = pipeline_gb_eng.predict(X_test_full)
y_prob_gb_eng = pipeline_gb_eng.predict_proba(X_test_full)[:, 1]

# Also train HistGradientBoosting on Baseline Raw for completeness
pipeline_gb_base = Pipeline([
    ('preprocessor', baseline_preprocessor),
    ('classifier', HistGradientBoostingClassifier(max_iter=60, random_state=RANDOM_STATE))
])
pipeline_gb_base.fit(X_train_raw, y_train)
y_pred_gb_base = pipeline_gb_base.predict(X_test_raw)
y_prob_gb_base = pipeline_gb_base.predict_proba(X_test_raw)[:, 1]

comparison_records = [
    {
        'Model Experiment': 'Model A1: Logistic Regression (Raw Features)',
        'Feature Set': 'Raw Attributes (26 cols)',
        'Accuracy': accuracy_score(y_test, y_pred_base),
        'Precision': precision_score(y_test, y_pred_base),
        'Recall': recall_score(y_test, y_pred_base),
        'F1-Score': f1_score(y_test, y_pred_base),
        'ROC-AUC': roc_auc_score(y_test, y_prob_base),
        'Train Time (s)': baseline_metrics['Train Time (s)']
    },
    {
        'Model Experiment': 'Model A2: HistGradientBoosting (Raw Features)',
        'Feature Set': 'Raw Attributes (26 cols)',
        'Accuracy': accuracy_score(y_test, y_pred_gb_base),
        'Precision': precision_score(y_test, y_pred_gb_base),
        'Recall': recall_score(y_test, y_pred_gb_base),
        'F1-Score': f1_score(y_test, y_pred_gb_base),
        'ROC-AUC': roc_auc_score(y_test, y_prob_gb_base),
        'Train Time (s)': round(t_gb_eng, 3)
    },
    {
        'Model Experiment': 'Model B1: Logistic Regression (Engineered)',
        'Feature Set': 'Engineered Features (62 cols)',
        'Accuracy': accuracy_score(y_test_f, y_pred_lr_eng),
        'Precision': precision_score(y_test_f, y_pred_lr_eng),
        'Recall': recall_score(y_test_f, y_pred_lr_eng),
        'F1-Score': f1_score(y_test_f, y_pred_lr_eng),
        'ROC-AUC': roc_auc_score(y_test_f, y_prob_lr_eng),
        'Train Time (s)': round(t_lr_eng, 3)
    },
    {
        'Model Experiment': 'Model B2: HistGradientBoosting (Engineered)',
        'Feature Set': 'Engineered Features (62 cols)',
        'Accuracy': accuracy_score(y_test_f, y_pred_gb_eng),
        'Precision': precision_score(y_test_f, y_pred_gb_eng),
        'Recall': recall_score(y_test_f, y_pred_gb_eng),
        'F1-Score': f1_score(y_test_f, y_pred_gb_eng),
        'ROC-AUC': roc_auc_score(y_test_f, y_prob_gb_eng),
        'Train Time (s)': round(t_gb_eng, 3)
    }
]

df_comparison_results = pd.DataFrame(comparison_records)
print("EMPIRICAL BENCHMARK: RAW FEATURES VS. ENGINEERED FEATURES")
df_comparison_results
"""
    cells.append(('code', code_compare))

    # -------------------------------------------------------------------------
    # CELL 3: Code — Visualizing ROC Curves
    # -------------------------------------------------------------------------
    code_roc_plot = r"""# =============================================================================
# ROC CURVE COMPARISON: VISUALIZING THE INFORMATION LIFT
# =============================================================================
fpr_a1, tpr_a1, _ = roc_curve(y_test, y_prob_base)
fpr_a2, tpr_a2, _ = roc_curve(y_test, y_prob_gb_base)
fpr_b1, tpr_b1, _ = roc_curve(y_test_f, y_prob_lr_eng)
fpr_b2, tpr_b2, _ = roc_curve(y_test_f, y_prob_gb_eng)

plt.figure(figsize=(10, 7))
plt.plot(fpr_a1, tpr_a1, label=f"Model A1 (LR Raw) - AUC: {roc_auc_score(y_test, y_prob_base):.4f}", linestyle=':', color='gray', lw=2)
plt.plot(fpr_a2, tpr_a2, label=f"Model A2 (GB Raw) - AUC: {roc_auc_score(y_test, y_prob_gb_base):.4f}", linestyle='--', color='orange', lw=2)
plt.plot(fpr_b1, tpr_b1, label=f"Model B1 (LR Engineered) - AUC: {roc_auc_score(y_test_f, y_prob_lr_eng):.4f}", linestyle='-.', color='blue', lw=2)
plt.plot(fpr_b2, tpr_b2, label=f"Model B2 (GB Engineered) - AUC: {roc_auc_score(y_test_f, y_prob_gb_eng):.4f}", linestyle='-', color='crimson', lw=2.5)

plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Random Guessing (AUC: 0.5000)")
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=12)
plt.title("ROC Curve Lift: Raw Features vs. Engineered Features", fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=11, frameon=True)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
    cells.append(('code', code_roc_plot))

    # -------------------------------------------------------------------------
    # CELL 4: Markdown — Section 33 Feature Ablation Study
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 33. Feature Ablation Study: Measuring Marginal Information Gain

A critical engineering discipline is the **Ablation Study**. We evaluate the incremental contribution of each feature group by adding them sequentially to the baseline model:

1. **Step 1: Baseline** (Raw demographic & financial variables)
2. **Step 2: + Financial Ratios** (DTI, LTI, Spend-to-Income, Liquidity Runway)
3. **Step 3: + Behavioral Rates** (Transactions/mo, Late Pay Rate, Support Calls/mo)
4. **Step 4: + Date & Recency** (Tenure Days, Recency Ratio, Days Inactive)
5. **Step 5: + Transaction Aggregations** (250k Event Rollup, Spending Velocity)
6. **Step 6: + Interaction Terms** (Cross-products, quadratic terms, risk tiers)
"""))

    # -------------------------------------------------------------------------
    # CELL 5: Code — Feature Ablation Study
    # -------------------------------------------------------------------------
    code_ablation = r"""# =============================================================================
# FEATURE ABLATION STUDY: STEPWISE MARGINAL GAIN BENCHMARK
# =============================================================================
ablation_stages = [
    ("1. Baseline (Raw)", raw_numeric_features, raw_categorical_features),
    ("2. + Financial Ratios", 
     raw_numeric_features + ['debt_to_income_ratio', 'loan_to_income_ratio', 'spend_to_income_ratio', 
                             'balance_to_income_ratio', 'liquidity_runway_months'],
     raw_categorical_features),
    ("3. + Behavioral Rates",
     raw_numeric_features + ['debt_to_income_ratio', 'loan_to_income_ratio', 'spend_to_income_ratio', 
                             'balance_to_income_ratio', 'liquidity_runway_months', 'transactions_per_month', 
                             'late_payment_rate', 'support_calls_per_month', 'has_late_payment', 'high_debt_flag'],
     raw_categorical_features),
    ("4. + Date & Recency",
     raw_numeric_features + ['debt_to_income_ratio', 'loan_to_income_ratio', 'spend_to_income_ratio', 
                             'balance_to_income_ratio', 'liquidity_runway_months', 'transactions_per_month', 
                             'late_payment_rate', 'support_calls_per_month', 'has_late_payment', 'high_debt_flag',
                             'customer_tenure_days', 'days_since_last_activity', 'activity_recency_ratio'],
     raw_categorical_features + ['age_group']),
    ("5. + Tx Aggregations",
     raw_numeric_features + ['debt_to_income_ratio', 'loan_to_income_ratio', 'spend_to_income_ratio', 
                             'balance_to_income_ratio', 'liquidity_runway_months', 'transactions_per_month', 
                             'late_payment_rate', 'support_calls_per_month', 'has_late_payment', 'high_debt_flag',
                             'customer_tenure_days', 'days_since_last_activity', 'activity_recency_ratio',
                             'total_tx_amount', 'avg_tx_amount', 'spending_last_30_days', 'spending_velocity_30_vs_90'],
     raw_categorical_features + ['age_group']),
    ("6. + Interactions",
     all_num_cols,
     all_cat_cols)
]

ablation_results = []
baseline_auc_ref = None

print("Executing Stepwise Feature Ablation Study using Logistic Regression...")
for stage_name, num_cols, cat_cols in ablation_stages:
    # Build Stage Transformer
    stage_transformer = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), [c for c in num_cols if c in df_featured.columns]),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('ohe', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
            ]), [c for c in cat_cols if c in df_featured.columns])
        ],
        remainder='drop'
    )
    
    stage_pipe = Pipeline([
        ('prep', stage_transformer),
        ('clf', LogisticRegression(max_iter=400, random_state=RANDOM_STATE))
    ])
    
    stage_pipe.fit(df_featured.iloc[X_train_full.index], y_train_f)
    probs = stage_pipe.predict_proba(df_featured.iloc[X_test_full.index])[:, 1]
    preds = stage_pipe.predict(df_featured.iloc[X_test_full.index])
    
    auc = roc_auc_score(y_test_f, probs)
    f1 = f1_score(y_test_f, preds)
    
    if baseline_auc_ref is None:
        baseline_auc_ref = auc
        delta_auc = 0.0
    else:
        delta_auc = auc - baseline_auc_ref
        
    ablation_results.append({
        'Ablation Stage': stage_name,
        'Num Features': len(num_cols) + len(cat_cols),
        'F1-Score': f1,
        'ROC-AUC': auc,
        'Δ ROC-AUC vs Baseline': f1 if stage_name.startswith("1.") else f"+{delta_auc:.4f}"
    })
    print(f"  Completed {stage_name:<25} | ROC-AUC: {auc:.4f} (Δ: {delta_auc:+.4f})")

df_ablation = pd.DataFrame(ablation_results)
print("\nCUMULATIVE FEATURE ABLATION STUDY RESULTS:")
df_ablation
"""
    cells.append(('code', code_ablation))

    # -------------------------------------------------------------------------
    # CELL 6: Markdown — Section 34 Feature Importance Analysis
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 34. Feature Importance & Permutation Importance Analysis

### Tree-Based Importance vs. Permutation Importance:
* **Gini / Split Importance**: Measures how often a feature is chosen to split across trees and the variance/impurity reduction it delivers. *Caveat*: Biased toward high-cardinality and continuous features with many split points.
* **Permutation Importance**: Shuffles the values of feature $j$ on the **test set** and measures the resulting drop in model evaluation metric (ROC-AUC). If shuffling $j$ causes performance to plummet, the model relied heavily on that feature.

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        CRITICAL FEATURE IMPORTANCE CAVEATS                             │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Importance Does NOT Prove Causality: High importance indicates correlation with     │
│    the target, not that manipulating the feature will causally alter the outcome.      │
│ 2. Collinear Splitting: When two engineered features are collinear (e.g. DTI and      │
│    high_debt_flag), tree algorithms split importance between them, making each appear  │
│    individually less important than they truly are.                                    │
│ 3. Model Specificity: A feature crucial for a linear model (e.g. log transform) may    │
│    have low permutation importance in a tree model that is invariant to monotonic log. │
└────────────────────────────────────────────────────────────────────────────────────────┘
```
"""))

    # -------------------------------------------------------------------------
    # CELL 7: Code — Feature Importance Calculation & Plot
    # -------------------------------------------------------------------------
    code_importance = r"""# =============================================================================
# FEATURE IMPORTANCE & PERMUTATION ANALYSIS
# =============================================================================
# Train a dedicated Random Forest on engineered numeric features for direct tree importances
X_train_num = X_train_full[all_num_cols].fillna(0)
X_test_num = X_test_full[all_num_cols].fillna(0)

rf_model = RandomForestClassifier(n_estimators=80, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
rf_model.fit(X_train_num, y_train_f)

# Extract Tree Feature Importances
importances = rf_model.feature_importances_
feat_imp_df = pd.DataFrame({
    'Feature': all_num_cols,
    'Importance': importances
}).sort_values('Importance', ascending=False).reset_index(drop=True)

# Plot Top 15 Most Important Engineered Features
plt.figure(figsize=(10, 6))
sns.barplot(data=feat_imp_df.head(15), x='Importance', y='Feature', palette='viridis')
plt.title("Top 15 Most Predictive Engineered Features (Random Forest Importance)", fontsize=13, fontweight='bold')
plt.xlabel("Mean Impurity Reduction (Gini Importance)", fontsize=11)
plt.ylabel("Engineered Feature", fontsize=11)
plt.tight_layout()
plt.show()

print("Top 10 Most Predictive Engineered Features:")
feat_imp_df.head(10)
"""
    cells.append(('code', code_importance))

    # -------------------------------------------------------------------------
    # CELL 8: Markdown — Section 35 & 36 Feature Correlation & Redundancy
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 35. Feature Correlation Analysis

A fundamental maxim of feature engineering is:
> *"More features do not automatically mean more information."*

When multiple engineered features possess high mutual collinearity ($|r| > 0.90$), they provide redundant information, inflate coefficient variance in linear models, and slow down training.

---

## 36. Detecting and Pruning Feature Redundancy

We simulate an intentional redundancy injection (e.g. duplicating income representations), construct an automated correlation scanner to detect pairs where $|r| > 0.98$, and demonstrate safe pruning.
"""))

    # -------------------------------------------------------------------------
    # CELL 9: Code — Correlation Matrix & Redundancy Detector
    # -------------------------------------------------------------------------
    code_correlation = r"""# =============================================================================
# CORRELATION ANALYSIS & AUTOMATED REDUNDANCY DETECTOR
# =============================================================================
# Select top 12 predictive features + target
top_corr_features = feat_imp_df.head(12)['Feature'].tolist()
df_corr_subset = df_featured[top_corr_features + ['default_risk']]

corr_matrix = df_corr_subset.corr()

plt.figure(figsize=(11, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1.0, vmax=1.0, mask=mask, cbar_kws={'label': 'Pearson Correlation'})
plt.title("Correlation Matrix of Top Engineered Features with Default Risk", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# Automated Collinear Redundancy Scanner:
def detect_redundant_features(df, threshold=0.95):
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    
    redundant_pairs = []
    for col in upper.columns:
        high_corr = upper[col][upper[col] > threshold]
        for idx, val in high_corr.items():
            redundant_pairs.append({
                'Feature_1': idx,
                'Feature_2': col,
                'Correlation': round(val, 4)
            })
    return pd.DataFrame(redundant_pairs)

# Inject intentional duplicates to test the detector
df_test_redundancy = df_featured[['annual_income', 'monthly_income', 'debt', 'debt_to_income_ratio']].copy()
df_test_redundancy['annual_income_dup'] = df_test_redundancy['monthly_income'] * 12.0
df_test_redundancy['debt_copy'] = df_test_redundancy['debt'] * 1.00001

redundancy_audit = detect_redundant_features(df_test_redundancy, threshold=0.98)
print("Automated Redundancy Detector Results (|r| > 0.98):")
redundancy_audit
"""
    cells.append(('code', code_correlation))

    return cells
