"""
part07_feature_selection_and_ablation.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Sections 13 & 14: Feature Selection After Automated Generation, Collinearity Pruning & Structured Feature-Group Ablation Study.
"""

def get_cells():
    cells = []

    # Section 13: Feature Selection After Automated Generation Markdown
    cells.append(('markdown', r"""---

## 13. Feature Selection After Automated Generation

Automated feature generation expands candidate feature spaces exponentially. However, **more features do not imply superior models**:
1. **Curse of Dimensionality:** In high-dimensional spaces, data density drops asymptotically, inflating estimator variance.
2. **Multicollinearity & Overfitting:** Cross-products and polynomial terms exhibit intense correlation with their parent constituents, inducing numerical instability in matrix inversion ($(X^T X)^{-1}$).
3. **Inference Latency & Production Drag:** Computing dozens of redundant cross-table features in real-time scoring paths degrades SLA guarantees.

### 13.1 Multi-Tier Screening Protocol

```
    ┌───────────────────────────┐
    │ RAW GENERATED CANDIDATES  │  (e.g., 50 - 200 Features)
    └─────────────┬─────────────┘
                  │ Tier 1: Quality Filter
                  ▼
    ┌───────────────────────────┐
    │   MISSING / INF / CONST   │  Drop features with >10% missing, inf, or Var == 0
    └─────────────┬─────────────┘
                  │ Tier 2: Collinearity Filter
                  ▼
    ┌───────────────────────────┐
    │  CORRELATION PRUNING      │  Drop redundant pairs with |r| > 0.95
    └─────────────┬─────────────┘
                  │ Tier 3: Statistical Relevance
                  ▼
    ┌───────────────────────────┐
    │ MUTUAL INFO / L1 PENALTY  │  Retain top-K ranking or non-zero Lasso coefficients
    └─────────────┬─────────────┘
                  │ Final Tier: Model Validation
                  ▼
    ┌───────────────────────────┐
    │ SELECTED PRUNED MATRIX    │  (e.g., 15 - 25 High-Signal Features)
    └───────────────────────────┘
```
"""))

    cells.append(('code', r"""# 13.1 Multi-Stage Feature Screening Pipeline Implementation

def screen_and_prune_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    corr_threshold: float = 0.95,
    top_k_mi: int = 15
) -> Tuple[List[str], pd.DataFrame]:
    '''
    Executes a multi-tier feature screening pipeline:
    1. Near-zero variance filter
    2. Collinearity pruning (drops one of pairs with |corr| > threshold)
    3. Mutual Information ranking
    '''
    X_curr = X_train.copy()
    initial_cols = list(X_curr.columns)
    
    # Tier 1: Zero / Near-Zero Variance Filter
    variances = X_curr.var()
    non_constant_cols = list(variances[variances > 1e-5].index)
    dropped_constant = set(initial_cols) - set(non_constant_cols)
    X_curr = X_curr[non_constant_cols]
    
    # Tier 2: Pairwise Correlation Pruning
    corr_matrix = X_curr.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    dropped_collinear = set()
    for col in upper_tri.columns:
        if any(upper_tri[col] > corr_threshold):
            dropped_collinear.add(col)
            
    retained_uncorr = [c for c in non_constant_cols if c not in dropped_collinear]
    X_curr = X_curr[retained_uncorr]
    
    # Tier 3: Mutual Information Ranking (Subsampled for high throughput)
    sample_idx = rng.choice(len(X_curr), size=min(10_000, len(X_curr)), replace=False)
    from sklearn.feature_selection import mutual_info_classif
    mi_scores = mutual_info_classif(
        X_curr.iloc[sample_idx],
        y_train.iloc[sample_idx],
        random_state=42
    )
    
    df_mi = pd.DataFrame({
        'Feature': retained_uncorr,
        'Mutual_Info': mi_scores
    }).sort_values('Mutual_Info', ascending=False).reset_index(drop=True)
    
    final_selected = list(df_mi.head(top_k_mi)['Feature'])
    
    print("=" * 70)
    print("FEATURE SCREENING & PRUNING AUDIT REPORT")
    print("=" * 70)
    print(f"  * Initial Candidate Features : {len(initial_cols)}")
    print(f"  * Dropped (Near-Constant)    : {len(dropped_constant)}")
    print(f"  * Dropped (High Collinear)   : {len(dropped_collinear)}")
    print(f"  * Passed to MI Ranking       : {len(retained_uncorr)}")
    print(f"  * Final Top-K MI Retained    : {len(final_selected)}")
    print("=" * 70)
    
    return final_selected, df_mi

# Generate a wide feature pool from df_train using AutomatedFeatureGenerator
wide_afe = AutomatedFeatureGenerator(
    numerical_cols=[
        'transaction_amount', 'customer_risk_score', 'account_tenure_days',
        'historical_average_amount', 'historical_transaction_count', 'days_since_last_transaction'
    ],
    generate_products=True,
    generate_ratios=True,
    generate_powers=True,
    generate_cat_crosses=False,
    max_features=40
)

X_tr_wide = wide_afe.fit_transform(df_train.drop(columns=['is_fraud']))
y_tr = df_train['is_fraud']

selected_features, df_mi_report = screen_and_prune_features(
    X_tr_wide, y_tr, corr_threshold=0.90, top_k_mi=15
)

print("Top 8 Features by Mutual Information Score:")
display(df_mi_report.head(8))
"""))

    cells.append(('markdown', r"""### 13.2 Permutation Importance and Collinearity Caveats

While Scikit-Learn's `permutation_importance` is widely used for feature evaluation, it carries a **severe mathematical caveat in interaction-rich spaces**:
- When feature $x_1$ and its interaction $x_1 \cdot x_2$ are both in a model, permuting $x_1$ alone creates unrealistic synthetic records where the interaction value no longer matches its parent inputs.
- Furthermore, because the model can rely on $x_1 \cdot x_2$ as a surrogate for $x_1$, the observed drop in score for $x_1$ will be artificially dampened.
- *Rule:* Always interpret permutation importance alongside collinearity clustering or group-level permutation.
"""))

    # Section 14: Feature Ablation and Business Value Markdown & Code
    cells.append(('markdown', r"""---

## 14. Structured Feature-Group Ablation Study

An **ablation study** systematically isolates the marginal contribution of distinct feature families by training models with and without each group. This enables engineering teams to answer critical architectural questions:
1. Does this feature group deliver statistically significant metric lift?
2. Does the complexity, latency, and maintenance overhead justify the marginal gain?
3. Which feature groups introduce unacceptable point-in-time leakage or operational risk?
"""))

    cells.append(('code', r"""# 14.1 Structured Feature-Group Ablation Benchmark

# Define Feature Groups
base_features = [
    'transaction_amount', 'customer_risk_score', 'account_tenure_days',
    'historical_average_amount', 'historical_transaction_count'
]
domain_inter_features = [
    'amount_x_risk', 'amount_to_hist_avg_ratio', 'log_amount_to_hist_ratio', 'txn_velocity_per_tenure_day'
]
cyclical_temporal_features = [
    'hour_sin', 'hour_cos', 'amount_x_hour_sin', 'amount_x_hour_cos', 'late_night_high_amount'
]

# Impute and build unified evaluation pools for df_train and df_val
meds = df_train[base_features].median()

# Compute constituent blocks on df_train
df_tr_num_inter, _ = compute_numerical_interactions(df_train)
df_tr_temp_inter = compute_temporal_behavioral_interactions(df_train)
X_tr_pool = pd.concat([
    df_train[base_features].fillna(meds),
    df_tr_num_inter[domain_inter_features],
    df_tr_temp_inter[cyclical_temporal_features]
], axis=1)

# Compute constituent blocks on df_val
df_va_num_inter, _ = compute_numerical_interactions(df_val, stats_dict=train_num_stats)
df_va_temp_inter = compute_temporal_behavioral_interactions(df_val)
X_va_pool = pd.concat([
    df_val[base_features].fillna(meds),
    df_va_num_inter[domain_inter_features],
    df_va_temp_inter[cyclical_temporal_features]
], axis=1)

y_tr_full = df_train['is_fraud']
y_va_full = df_val['is_fraud']

# Define Ablation Experiments
ablation_configs = [
    ("Baseline (Raw Base Only)", base_features, "Low", "None", "Recommended Core"),
    ("Base + Domain Interactions", base_features + domain_inter_features, "High", "Low", "Strongly Recommended"),
    ("Base + Cyclical Temporal", base_features + cyclical_temporal_features, "High", "Low", "Recommended"),
    ("Full Synergistic Suite", base_features + domain_inter_features + cyclical_temporal_features, "Medium", "Medium", "Production Candidate")
]

ablation_records = []
baseline_roc = None

for group_name, col_list, interpretability, leakage_risk, recommendation in ablation_configs:
    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000, random_state=42))
    ])
    res = evaluate_classifier_performance(
        clf, X_tr_pool[col_list], y_tr_full, X_va_pool[col_list], y_va_full, model_name=group_name
    )
    
    if baseline_roc is None:
        baseline_roc = res['ROC_AUC']
        delta_roc = 0.0
    else:
        delta_roc = round(res['ROC_AUC'] - baseline_roc, 4)
        
    ablation_records.append({
        'Feature_Group': group_name,
        'Num_Features': len(col_list),
        'Val_ROC_AUC': res['ROC_AUC'],
        'Val_PR_AUC': res['PR_AUC'],
        'Val_F1': res['F1_Score'],
        'Delta_ROC': delta_roc,
        'Train_Time_s': res['Fit_Time_s'],
        'Interpretability': interpretability,
        'Leakage_Risk': leakage_risk,
        'Recommendation': recommendation
    })

df_ablation = pd.DataFrame(ablation_records)
print("=" * 80)
print("STRUCTURED FEATURE-GROUP ABLATION STUDY RESULTS")
print("=" * 80)
display(df_ablation)
"""))

    return cells
