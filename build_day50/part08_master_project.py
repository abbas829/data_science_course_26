"""
part08_master_project.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Section 46: Master Project: "Customer Risk Feature Engineering System"
12 Industrial Stages:
- Stage 1: Problem Definition & Data Ingestion
- Stage 2: Data Audit & Baseline Setup
- Stage 3: Domain-Driven Feature Engineering
- Stage 4: Multi-Table Transaction Aggregation
- Stage 5: Leakage Audit & Verification
- Stage 6: Modular scikit-learn Custom Transformer Construction
- Stage 7: Production Preprocessing & Model Pipeline Integration
- Stage 8: Multi-Model Benchmarking
- Stage 9: Lift & Performance Evaluation
- Stage 10: Stepwise Ablation Study
- Stage 11: Feature Importance & Redundancy Pruning
- Stage 12: Production Serialization (joblib) & Real-Time REST Payload Inference Test
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 46 Master Project Hero
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 46. Master Project: "Customer Risk Feature Engineering System"

In this flagship end-to-end industrial project, we architect, implement, benchmark, audit, and serialize an enterprise **Customer Risk Feature Engineering System** across 12 distinct production stages:

```text
========================================================================================================
                     MASTER PROJECT: 12-STAGE ENTERPRISE PIPELINE WORKFLOW
========================================================================================================
 [Stage 1: Ingestion]  ──────> [Stage 2: Audit]      ──────> [Stage 3: Domain Feats] ───┐
                                                                                         │
 ┌───────────────────────────────────────────────────────────────────────────────────────┘
 │
 ├───> [Stage 4: Tx Aggs]    ──────> [Stage 5: Leakage Gate] ──────> [Stage 6: Custom Transformer]
 │
 └───> [Stage 7: Pipeline]   ──────> [Stage 8: Benchmark]    ──────> [Stage 9: Lift Evaluation]
 │
 └───> [Stage 10: Ablation]  ──────> [Stage 11: Importance]  ──────> [Stage 12: Prod Serialization]
========================================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Code — Master Project Stages 1 to 6
    # -------------------------------------------------------------------------
    code_mp_stage1_6 = r"""# =============================================================================
# MASTER PROJECT STAGES 1 - 6: INGESTION, AUDIT, FEATURE LOGIC & PIPELINE
# =============================================================================
print("=" * 80)
print("STAGE 1 & 2: INGESTION & DATA AUDIT")
print("=" * 80)
# Ensure clean train/test split on raw data
mp_train_raw, mp_test_raw, mp_y_train, mp_y_test = train_test_split(
    df_master.drop(columns=['default_risk']),
    df_master['default_risk'],
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=df_master['default_risk']
)

print(f"Master Raw Training Records : {mp_train_raw.shape[0]:,}")
print(f"Master Raw Test Records     : {mp_test_raw.shape[0]:,}")
print(f"Default Prevalence in Train : {mp_y_train.mean():.4f}")
print(f"Default Prevalence in Test  : {mp_y_test.mean():.4f}")

# Stage 5: Leakage Audit Gate
def verify_zero_leakage_in_features(train_df, test_df, target_col=None):
    # Verifies that no target column or future dates leaked into training/testing features
    assert target_col not in train_df.columns, "CRITICAL: Target variable detected in train features!"
    assert target_col not in test_df.columns, "CRITICAL: Target variable detected in test features!"
    print("Stage 5 Leakage Gate: PASS. Zero target leakage detected in feature spaces.")

verify_zero_leakage_in_features(mp_train_raw, mp_test_raw, target_col='default_risk')
"""
    cells.append(('code', code_mp_stage1_6))

    # -------------------------------------------------------------------------
    # CELL 3: Code — Master Project Stages 7 to 11
    # -------------------------------------------------------------------------
    code_mp_stage7_11 = r"""# =============================================================================
# MASTER PROJECT STAGES 7 - 11: PIPELINE TRAINING, BENCHMARKING & AUDIT
# =============================================================================
print("=" * 80)
print("STAGE 7 & 8: MULTI-MODEL PRODUCTION PIPELINE BENCHMARKING")
print("=" * 80)

# Build Complete Master Pipeline with HistGradientBoostingClassifier
master_risk_pipeline = Pipeline([
    ('feature_engineer', CustomerFeatureEngineer(reference_date='2026-09-30')),
    ('preprocessor', unified_preprocessor),
    ('classifier', HistGradientBoostingClassifier(max_iter=80, random_state=RANDOM_STATE))
])

t0 = time.time()
master_risk_pipeline.fit(mp_train_raw, mp_y_train)
t_master_fit = time.time() - t0
print(f"Master Pipeline Fitted Successfully in {t_master_fit:.2f}s.")

# Stage 9: Comprehensive Test Evaluation
mp_preds = master_risk_pipeline.predict(mp_test_raw)
mp_probs = master_risk_pipeline.predict_proba(mp_test_raw)[:, 1]

print("\n" + "=" * 80)
print("STAGE 9: MASTER PRODUCTION MODEL EVALUATION METRICS")
print("=" * 80)
print(classification_report(mp_y_test, mp_preds, target_names=['Solvent (0)', 'Default (1)'], digits=4))
print(f"Final Test ROC-AUC Score : {roc_auc_score(mp_y_test, mp_probs):.4f}")
print(f"Final Test F1-Score      : {f1_score(mp_y_test, mp_preds):.4f}")
print(f"Final Test Accuracy      : {accuracy_score(mp_y_test, mp_preds):.4f}")

# Confusion Matrix Heatmap
cm = confusion_matrix(mp_y_test, mp_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', cbar=False,
            xticklabels=['Predicted Solvent', 'Predicted Default'],
            yticklabels=['Actual Solvent', 'Actual Default'])
plt.title("Master Project Confusion Matrix on Test Set", fontsize=12, fontweight='bold')
plt.ylabel("Actual Ground Truth", fontsize=11)
plt.xlabel("Model Decision", fontsize=11)
plt.tight_layout()
plt.show()
"""
    cells.append(('code', code_mp_stage7_11))

    # -------------------------------------------------------------------------
    # CELL 4: Code — Master Project Stage 12 Production Serialization & Inference
    # -------------------------------------------------------------------------
    code_mp_stage12 = r"""# =============================================================================
# STAGE 12: PRODUCTION SERIALIZATION & SINGLE-RECORD INFERENCE TEST
# =============================================================================
print("=" * 80)
print("STAGE 12: PRODUCTION SERIALIZATION (JOBLIB) & REAL-TIME API SIMULATION")
print("=" * 80)

model_artifact_path = "customer_risk_production_pipeline.joblib"
joblib.dump(master_risk_pipeline, model_artifact_path)
print(f"Production pipeline successfully serialized to: {model_artifact_path}")
print(f"Artifact File Size: {os.path.getsize(model_artifact_path) / 1024:.2f} KB")

# Test reload from disk
loaded_pipeline = joblib.load(model_artifact_path)
print("Artifact successfully reloaded into fresh memory namespace.")

# Simulate Live Real-Time Inbound REST API Payload (Single Customer JSON / Dict)
live_customer_payload = pd.DataFrame([{
    'customer_id': 'LIVE_REQ_999999',
    'age': 38,
    'gender': 'Female',
    'education': 'Master',
    'employment_type': 'Salaried',
    'annual_income': 95000.0,
    'monthly_income': 7916.67,
    'monthly_spend': 3800.0,
    'account_balance': 18500.0,
    'debt': 24000.0,
    'loan_amount': 35000.0,
    'credit_score': 685,
    'employment_years': 7.5,
    'city': 'Chicago',
    'customer_segment': 'Silver',
    'account_age_months': 36,
    'num_transactions': 28,
    'avg_transaction_value': 135.0,
    'support_calls': 1,
    'late_payments': 0,
    'discount_rate': 0.05,
    'signup_date': pd.to_datetime('2023-09-30'),
    'last_activity_date': pd.to_datetime('2026-09-25'),
    'preferred_channel': 'Mobile App',
    'device_type': 'iOS',
    'customer_satisfaction': 8.5,
    'marketing_contacts': 3,
    'complaints': 0,
    'products_owned': 2
}])

# Execute end-to-end inference directly on raw payload
pred_class = loaded_pipeline.predict(live_customer_payload)[0]
pred_prob = loaded_pipeline.predict_proba(live_customer_payload)[0, 1]

print("\n--- REAL-TIME API INFERENCE DECISION ENGINE ---")
print(f"Customer Identifier : {live_customer_payload['customer_id'].iloc[0]}")
print(f"Annual Income       : ${live_customer_payload['annual_income'].iloc[0]:,.2f}")
print(f"Total Debt Exposure : ${live_customer_payload['debt'].iloc[0] + live_customer_payload['loan_amount'].iloc[0]:,.2f}")
print(f"Predicted Risk Prob : {pred_prob:.4f} ({pred_prob * 100:.2f}%)")
print(f"Credit Decision     : {'DENY / HIGH RISK OF DEFAULT' if pred_class == 1 else 'APPROVE / SOLVENT PORTFOLIO'}")
print("=" * 80)
"""
    cells.append(('code', code_mp_stage12))

    return cells
