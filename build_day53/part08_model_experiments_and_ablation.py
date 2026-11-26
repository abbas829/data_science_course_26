"""
part08_model_experiments_and_ablation.py - Part 8: Modeling Experiments, Ablation Study & Feature Importance
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 48: Model Experiment Setup & Target Generation
    cells.append(('markdown', """## Part 8: Modeling Experiments, Ablation Study & Feature Importance

---

### 31. End-to-End Prediction Experiment: Customer 30-Day Churn

We formulate a point-in-time customer churn prediction problem:
- **Prediction Cutoff ($T_{\\text{cutoff}}$)**: As of a specified midnight cutoff date, predict whether an active customer will place **zero orders** during the subsequent 30 calendar days.
- **Label**:
  $$y = \\begin{cases} 1 & \\text{if zero transactions in } (T_{\\text{cutoff}}, T_{\\text{cutoff}} + 30\\text{ days}] \\quad (\\text{Churn}) \\\\ 0 & \\text{if } \\ge 1 \\text{ transactions in } (T_{\\text{cutoff}}, T_{\\text{cutoff}} + 30\\text{ days}] \\quad (\\text{Active}) \\end{cases}$$
- **Chronological Split**:
  - **Training Cohort**: Cutoff $T_{\\text{train}} = \\text{2023-12-31}$ (predicting January 2024 churn).
  - **Out-of-Time Test Cohort**: Cutoff $T_{\\text{test}} = \\text{2024-06-30}$ (predicting July 2024 churn).

We construct five progressive feature tiers to evaluate the incremental value of temporal engineering:
- **Model A (Baseline)**: Raw static attributes (segment, region) and crude total transaction count.
- **Model B (+Calendar)**: Adding calendar components and year-progress features.
- **Model C (+Recency & Frequency)**: Adding point-in-time recency (days since last purchase) and historical frequency.
- **Model D (+Rolling & Inactivity)**: Adding 30d/90d rolling sums, expanding mean ticket, and inactivity ratios.
- **Model E (Full Temporal Suite)**: Adding velocity ratios ($7/30$), ticket growth ($30/90$), and spending volatility ($CV$).
"""))

    # Cell: Cohort and Feature Extraction Code
    cells.append(('code', """# Cell 26: Building Point-in-Time Customer Feature Cohorts
def build_point_in_time_cohort(df: pd.DataFrame, cutoff_date: pd.Timestamp) -> pd.DataFrame:
    \"\"\"
    Builds a leakage-free customer-level feature matrix and forward 30-day target as of cutoff_date.
    \"\"\"
    forward_30d = cutoff_date + pd.Timedelta(days=30)
    
    # 1. Historical data strictly <= cutoff_date
    hist = df[df['transaction_datetime'] <= cutoff_date]
    # Future data in forward 30-day evaluation window
    future = df[(df['transaction_datetime'] > cutoff_date) & (df['transaction_datetime'] <= forward_30d)]
    
    # Target: 1 if customer has ZERO orders in future window, else 0
    future_active_custs = set(future['customer_id'].unique())
    
    # Active customer universe: customers registered before cutoff with >= 1 historical order
    cust_groups = hist.groupby('customer_id')
    
    cohort = cust_groups.agg(
        last_tx=('transaction_datetime', 'max'),
        first_tx=('transaction_datetime', 'min'),
        reg_date=('registration_date', 'first'),
        segment=('customer_segment', 'first'),
        region=('region', 'first'),
        total_tx_count=('transaction_amount', 'count'),
        total_spend=('transaction_amount', 'sum'),
        mean_order_amount=('transaction_amount', 'mean')
    ).reset_index()
    
    # Target label
    cohort['churn_next_30d'] = (~cohort['customer_id'].isin(future_active_custs)).astype(int)
    
    # --- Feature Engineering Tiers ---
    # 1. Calendar & Progress
    cohort['reg_year'] = cohort['reg_date'].dt.year
    cohort['cutoff_month'] = cutoff_date.month
    cohort['cutoff_year_progress'] = round((cutoff_date.dayofyear - 1) / 365.25, 4)
    
    # 2. Recency & Frequency
    recency_days = (cutoff_date - cohort['last_tx']).dt.total_seconds() / 86400.0
    tenure_days = (cutoff_date - cohort['reg_date']).dt.total_seconds() / 86400.0
    cohort['recency_days'] = np.round(recency_days, 1)
    cohort['tenure_days'] = np.round(tenure_days, 1)
    cohort['purchase_frequency_rate'] = np.round(cohort['total_tx_count'] / (cohort['tenure_days'] / 30.0 + 1.0), 3)
    
    # 3. Rolling & Inactivity
    # 30-day and 90-day historical slices
    slice_30d = hist[hist['transaction_datetime'] >= (cutoff_date - pd.Timedelta(days=30))]
    slice_90d = hist[hist['transaction_datetime'] >= (cutoff_date - pd.Timedelta(days=90))]
    slice_7d  = hist[hist['transaction_datetime'] >= (cutoff_date - pd.Timedelta(days=7))]
    
    spend_7d_map  = slice_7d.groupby('customer_id')['transaction_amount'].sum().to_dict()
    spend_30d_map = slice_30d.groupby('customer_id')['transaction_amount'].sum().to_dict()
    spend_90d_map = slice_90d.groupby('customer_id')['transaction_amount'].sum().to_dict()
    std_30d_map   = slice_30d.groupby('customer_id')['transaction_amount'].std().fillna(0.0).to_dict()
    
    cohort['spend_7d']  = cohort['customer_id'].map(spend_7d_map).fillna(0.0).round(2)
    cohort['spend_30d'] = cohort['customer_id'].map(spend_30d_map).fillna(0.0).round(2)
    cohort['spend_90d'] = cohort['customer_id'].map(spend_90d_map).fillna(0.0).round(2)
    cohort['std_spend_30d'] = cohort['customer_id'].map(std_30d_map).fillna(0.0).round(2)
    
    mean_gap_map = hist.sort_values(['customer_id', 'transaction_datetime']).groupby('customer_id').apply(
        lambda g: (g['transaction_datetime'] - g['transaction_datetime'].shift(1)).dt.total_seconds().div(86400.0).mean()
    ).fillna(30.0).to_dict()
    
    cohort['historical_mean_gap'] = cohort['customer_id'].map(mean_gap_map).fillna(30.0).round(1)
    cohort['inactivity_anomaly_ratio'] = np.round(cohort['recency_days'] / (cohort['historical_mean_gap'] + 1.0), 3).clip(0, 20)
    
    # 4. Trend & Volatility
    eps = 1e-4
    cohort['velocity_ratio_7_vs_30'] = np.round(cohort['spend_7d'] / (((7.0/30.0) * cohort['spend_30d']) + eps), 4).clip(0, 10)
    cohort['spending_volatility_cv_30d'] = np.round(cohort['std_spend_30d'] / ((cohort['spend_30d'] / 3.0) + eps), 4).clip(0, 10)
    cohort['ticket_growth_30_vs_90'] = np.round(
        (cohort['spend_30d'] / 30.0 - cohort['spend_90d'] / 90.0) / (cohort['spend_90d'] / 90.0 + eps), 4
    ).clip(-5, 5)
    
    return cohort

print("Generating Chronological Feature Matrices...")
t0 = time.time()
train_cohort = build_point_in_time_cohort(raw_df, pd.Timestamp('2023-12-31 23:59:59'))
test_cohort  = build_point_in_time_cohort(raw_df, pd.Timestamp('2024-06-30 23:59:59'))
print(f"Cohorts built in {time.time()-t0:.2f}s: Train={len(train_cohort):,} customers, Test={len(test_cohort):,} customers.")
print(f"Train Churn Rate: {train_cohort['churn_next_30d'].mean()*100:.2f}% | Test Churn Rate: {test_cohort['churn_next_30d'].mean()*100:.2f}%")
display(train_cohort[['customer_id', 'recency_days', 'tenure_days', 'spend_30d', 'inactivity_anomaly_ratio', 'churn_next_30d']].head())
"""))

    # Cell: Model Training & Evaluation Across Feature Tiers
    cells.append(('code', """# Cell 27: Multi-Model Evaluation and Feature Ablation Benchmark
# Define feature tiers
feat_tier_A = ['total_tx_count', 'total_spend', 'mean_order_amount']
feat_tier_B = feat_tier_A + ['reg_year', 'cutoff_month', 'cutoff_year_progress']
feat_tier_C = feat_tier_B + ['recency_days', 'tenure_days', 'purchase_frequency_rate']
feat_tier_D = feat_tier_C + ['spend_30d', 'spend_90d', 'inactivity_anomaly_ratio']
feat_tier_E = feat_tier_D + ['spend_7d', 'velocity_ratio_7_vs_30', 'spending_volatility_cv_30d', 'ticket_growth_30_vs_90']

tiers = [
    ('Model A (Baseline Static)', feat_tier_A),
    ('Model B (+Calendar)', feat_tier_B),
    ('Model C (+Recency & Frequency)', feat_tier_C),
    ('Model D (+Rolling & Inactivity)', feat_tier_D),
    ('Model E (Full Temporal Suite)', feat_tier_E)
]

y_train = train_cohort['churn_next_30d'].values
y_test  = test_cohort['churn_next_30d'].values

results = []
trained_models = {}

for name, feat_cols in tiers:
    X_tr = train_cohort[feat_cols].fillna(0.0).values
    X_te = test_cohort[feat_cols].fillna(0.0).values
    
    # Scale features
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)
    
    # Logistic Regression
    lr = LogisticRegression(max_iter=500, random_state=SEED)
    lr.fit(X_tr_sc, y_train)
    lr_probs = lr.predict_proba(X_te_sc)[:, 1]
    lr_auc = roc_auc_score(y_test, lr_probs)
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED, n_jobs=-1)
    rf.fit(X_tr, y_train)
    rf_probs = rf.predict_proba(X_te)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_probs)
    rf_preds = (rf_probs >= 0.5).astype(int)
    
    trained_models[name] = (rf, feat_cols, rf_probs)
    
    results.append({
        'Model_Tier': name,
        'Num_Features': len(feat_cols),
        'LR_ROC_AUC': round(lr_auc, 4),
        'RF_ROC_AUC': round(rf_auc, 4),
        'RF_Accuracy': round(accuracy_score(y_test, rf_preds), 4),
        'RF_F1_Score': round(f1_score(y_test, rf_preds), 4),
        'RF_Recall': round(recall_score(y_test, rf_preds), 4)
    })

ablation_df = pd.DataFrame(results).set_index('Model_Tier')
print("Complete Temporal Feature Ablation Benchmark Results:")
display(ablation_df)

# Visualization 8: Out-of-Time ROC Curve Comparison Across Feature Tiers
fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)

for name, (rf_mod, f_cols, probs) in trained_models.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc_val = roc_auc_score(y_test, probs)
    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", linewidth=2)

ax.plot([0, 1], [0, 1], linestyle='--', color='gray', alpha=0.7)
ax.set_title("Out-of-Time Churn ROC Curves Across Temporal Feature Tiers", fontsize=13, pad=12)
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.legend(loc='lower right', framealpha=0.9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    # Cell: Feature Importance Analysis Code & Plot
    cells.append(('code', """# Cell 28: Model E Feature Importance & Temporal Grouping
best_rf, best_feats, _ = trained_models['Model E (Full Temporal Suite)']
feat_imp = pd.Series(best_rf.feature_importances_, index=best_feats).sort_values(ascending=True)

# Group features by category
def categorize_feat(f):
    if f in ['recency_days', 'inactivity_anomaly_ratio', 'historical_mean_gap']:
        return 'Recency & Inactivity'
    elif f in ['spend_7d', 'spend_30d', 'spend_90d']:
        return 'Rolling Windows'
    elif f in ['velocity_ratio_7_vs_30', 'spending_volatility_cv_30d', 'ticket_growth_30_vs_90']:
        return 'Trend & Volatility'
    elif f in ['reg_year', 'cutoff_month', 'cutoff_year_progress', 'tenure_days']:
        return 'Calendar & Tenure'
    else:
        return 'Static / Volume'

grouped_imp = pd.DataFrame({'importance': feat_imp, 'category': [categorize_feat(f) for f in feat_imp.index]})
agg_category_imp = grouped_imp.groupby('category')['importance'].sum().sort_values(ascending=False)

print("Aggregated Feature Importance by Temporal Family:")
display(agg_category_imp.to_frame())

# Visualization 9: Horizontal Bar Chart of Full Temporal Feature Importance
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111)
feat_imp.plot(kind='barh', ax=ax, edgecolor='black', alpha=0.8)
ax.set_title("Random Forest Feature Importance: Full Temporal Suite (Model E)", fontsize=13, pad=12)
ax.set_xlabel("Gini Feature Importance", fontsize=11)
ax.set_ylabel("Engineered Feature", fontsize=11)
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()
"""))

    return cells
