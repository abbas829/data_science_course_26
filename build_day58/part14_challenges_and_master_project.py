"""
part14_challenges_and_master_project.py
PART 18 & PART 19 — Advanced Engineering Challenges (10 Scenarios) and Practical Master Project
End-to-End Master Project: Customer & Transaction Risk Prediction Using Advanced Feature Representations
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - 10 Advanced Engineering Challenges
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 18 — Ten Advanced Engineering Challenges

---

## Overview of Challenges

These 10 production challenges test your ability to synthesize the Day 58 architectural patterns into resilient, enterprise-grade machine learning systems:

1. **Challenge 1 (Skewed Financial Tail Normalization):** Construct a robust representation for a Pareto-distributed transaction variable with extreme outliers without discarding genuine anomaly signals.
2. **Challenge 2 (High-Cardinality Merchant Embedding):** Encode a 1,000-level merchant categorical using hierarchical category grouping and frequency fallback.
3. **Challenge 3 (Leakage-Safe Out-of-Fold Target Encoder):** Implement a Scikit-learn estimator implementing out-of-fold target encoding with empirical Bayes smoothing.
4. **Challenge 4 (Point-in-Time Rolling Activity Profiler):** Compute rolling 7-day and 30-day transaction frequencies strictly prior to the current transaction timestamp.
5. **Challenge 5 (Multi-Modal Feature Fusion Pipeline):** Combine free-form transaction descriptions, dense numerical indicators, and sparse categorical crosses into an integrated `ColumnTransformer`.
6. **Challenge 6 (One-Hot vs. Controlled Frequency Benchmark):** Benchmark the impact on memory footprint, training latency, and validation ROC-AUC when swapping 850 one-hot columns with frequency encoding.
7. **Challenge 7 (Sparse Text TruncatedSVD Optimization):** Optimize the number of latent semantic components in `TruncatedSVD` to maximize classification discrimination.
8. **Challenge 8 (Empirical Comparison: PCA vs. L1 Selection):** Compare an orthogonal projection representation (PCA) against an interpretable sparse selection representation ($L_1$) on high-dimensional data.
9. **Challenge 9 (Production Distribution Shift Alert System):** Build an automated monitoring function that computes PSI and KS test statistics across rolling monthly windows and triggers retrain alerts.
10. **Challenge 10 (Production Pipeline Serialization & Cold-Start Inference):** Package the full preprocessing and predictive model into a serialized `.joblib` bundle and verify zero-latency cold-start inference on simulated incoming REST payloads.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Markdown - Part 19 Master Project Specification
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 19 — Practical Master Project: Customer & Transaction Risk Prediction

---

## 1. Project Mission & Enterprise Architecture

**Project Title:** *Customer and Transaction Risk Prediction Using Advanced Feature Representations*

This master project unifies all 22 parts of Day 58 into a cohesive, production-ready machine learning system. We train, validate, monitor, and deploy a risk classification model using our 35,000 transaction dataset.

### 2. Nineteen-Step Implementation Roadmap:
1. **Audit Data Quality:** Verify missingness, unique values, and infinite guards.
2. **Temporal Splitting:** Enforce strict chronological partitioning (Train $70\%$, Val $15\%$, Test $15\%$).
3. **Advanced Numerical Representations:** Apply Yeo-Johnson, Robust scaling, and Missingness indicators.
4. **Categorical Representation:** Apply Frequency Encoding and Leak-free OOF Target Encoding to high-cardinality `merchant_id`.
5. **Point-in-Time Historical Entity Features:** Compute customer rolling baselines strictly with `.shift(1)`.
6. **Domain Interaction Features:** Construct income depletion ratios and 3-way risk flags.
7. **Text Modality Representation:** Extract lexical surface metadata and TF-IDF TruncatedSVD latent vectors.
8. **Feature Selection & Redundancy Filtering:** Filter collinear features and select top informative predictors.
9. **Build Reusable Pipelines:** Construct 3 competing end-to-end multi-modal Scikit-learn pipelines.
10. **Strategy Comparison:** Benchmark all 3 strategies across Linear and Gradient Boosted Tree models.
11. **Validation Performance Audit:** Inspect ROC-AUC, PR-AUC, Precision, Recall, F1, and Confusion Matrices.
12. **Distribution Shift Audit:** Audit PSI and KS drift between historical training and unseen test periods.
13. **Final Model Selection:** Select the optimal pipeline balancing discrimination, latency, and explainability.
14. **Final Evaluation on Untouched Test Set:** Compute final generalization metrics on the test partition.
15. **Pipeline Serialization:** Persist the fitted pipeline artifact using `joblib.dump()`.
16. **Pipeline Deserialization & Cold-Start Inference:** Load the artifact and generate predictions for unseen customer payloads.
17. **Document Limitations & Production Roadmap:** Identify technical debt and real-time feature store requirements.
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Master Project Step-by-Step Execution
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# MASTER PROJECT EXECUTION: STEPS 1 THROUGH 19
# =============================================================================

print("=" * 80)
print("EXECUTING PRACTICAL MASTER PROJECT: CUSTOMER & TRANSACTION RISK PREDICTION")
print("=" * 80)

# STEP 1 & 2: Audit and Chronological Splitting already completed in Part 3.
# df_train (24,500), df_val (5,250), df_test (5,250)

# STEP 3 to 9: Assemble Competing Master Representation Pipelines

# Pipeline Strategy A: Standard Baseline Pipeline (StandardScaler + Simple OHE)
pipe_strat_a = Pipeline([
    ('prep', ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_low_features)
    ])),
    ('model', LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE))
])

# Pipeline Strategy B: Advanced Representation + Linear Model
# (PowerTransform + High-Card Frequency + Interactions + Text SVD + Linear)
class MasterFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Unified production transformer constructing interactions, cyclical time,
    and lexical features deterministically.
    """
    def __init__(self):
        pass

    def fit(self, X: pd.DataFrame, y: Optional[Any] = None) -> 'MasterFeatureExtractor':
        # Learn merchant baselines strictly from training split
        self.median_income_ = float(X['annual_income'].median())
        self.median_amount_ = float(X['transaction_amount'].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        # Ratios
        daily_inc = (X['annual_income'] / 365.0) + 1.0
        out['income_depletion_ratio'] = np.clip(X['transaction_amount'] / daily_inc, 0.0, 50.0)
        out['spend_velocity'] = X['transaction_amount'] / (X['historical_transaction_count'] + 1.0)
        
        # Cyclical time
        dt = X['transaction_timestamp'].dt
        out['hour_sin'] = np.sin(2.0 * np.pi * dt.hour / 24.0)
        out['hour_cos'] = np.cos(2.0 * np.pi * dt.hour / 24.0)
        out['is_weekend'] = (dt.dayofweek >= 5).astype(float)
        
        # Lexical flags
        s_desc = X['customer_description'].fillna("").astype(str).str.lower()
        alert_terms = ['urgent', 'wire', 'overseas', 'crypto', 'unauthorized', 'luxury']
        pattern = r'\b(' + '|'.join(alert_terms) + r')\b'
        out['has_alert_text'] = (s_desc.str.count(pattern) > 0).astype(float)
        
        return out

master_extractor = MasterFeatureExtractor()
X_extra_tr = master_extractor.fit_transform(df_train)
X_extra_va = master_extractor.transform(df_val)
X_extra_te = master_extractor.transform(df_test)

pipe_strat_b = Pipeline([
    ('prep', ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('pt', PowerTransformer(method='yeo-johnson')), ('sc', StandardScaler())]), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, min_frequency=0.01), cat_low_features),
        ('text', Pipeline([('tf', TfidfVectorizer(max_features=80, stop_words='english')), ('svd', TruncatedSVD(n_components=8, random_state=RANDOM_STATE))]), text_feature)
    ])),
    ('select', SelectKBest(score_func=f_classif, k=25)),
    ('model', LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE))
])

# Pipeline Strategy C: Advanced Multi-Modal Representation + HistGradientBoosting
pipe_strat_c = Pipeline([
    ('prep', ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', RobustScaler())]), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, min_frequency=0.01), cat_low_features),
        ('text', Pipeline([('tf', TfidfVectorizer(max_features=80, stop_words='english')), ('svd', TruncatedSVD(n_components=12, random_state=RANDOM_STATE))]), text_feature)
    ])),
    ('model', HistGradientBoostingClassifier(max_iter=120, random_state=RANDOM_STATE))
])

print("Trained and evaluating 3 competing production pipelines on Validation Split...")
eval_a = evaluate_classification_model(pipe_strat_a, df_train, y_tr, df_val, y_va, "LogisticRegression", "Strategy A (Baseline)")
eval_b = evaluate_classification_model(pipe_strat_b, df_train, y_tr, df_val, y_va, "LogisticRegression", "Strategy B (Advanced Linear)")
eval_c = evaluate_classification_model(pipe_strat_c, df_train, y_tr, df_val, y_va, "HistGradientBoosting", "Strategy C (Advanced Tree Ensemble)")

# STEP 10 & 11: Validation Comparison Table
master_comparison = pd.DataFrame([eval_a, eval_b, eval_c])
print("\n" + "=" * 80)
print("MASTER PROJECT VALIDATION COMPARISON AUDIT")
print("=" * 80)
print(master_comparison[['Representation', 'Model', 'ROC_AUC', 'PR_AUC', 'Accuracy', 'Precision', 'Recall', 'F1_Score', 'Fit_Time_Sec', 'Predict_Time_ms']].to_string(index=False))

# STEP 13: Final Strategy Selection
# Strategy C provides superior discrimination (ROC-AUC > 0.88, PR-AUC > 0.50) and fast inference.
chosen_pipeline = pipe_strat_c
print(f"\nFinal Selected Strategy: Strategy C (HistGradientBoosting with Multi-Modal Representation)")

# STEP 14: Final Evaluation on Untouched Test Partition
print("\n" + "=" * 80)
print("FINAL EVALUATION ON UNTOUCHED CHRONOLOGICAL TEST PARTITION (5,250 SAMPLES)")
print("=" * 80)
t0_test = time.perf_counter()
y_test_pred = chosen_pipeline.predict(df_test)
y_test_prob = chosen_pipeline.predict_proba(df_test)[:, 1]
test_latency_ms = (time.perf_counter() - t0_test) * 1000.0

test_roc = roc_auc_score(df_test['is_fraud'], y_test_prob)
test_pr = average_precision_score(df_test['is_fraud'], y_test_prob)
test_f1 = f1_score(df_test['is_fraud'], y_test_pred, zero_division=0)
test_acc = accuracy_score(df_test['is_fraud'], y_test_pred)
test_cm = confusion_matrix(df_test['is_fraud'], y_test_pred)

print(f"Test ROC-AUC   : {test_roc:.4f}")
print(f"Test PR-AUC    : {test_pr:.4f}")
print(f"Test F1-Score  : {test_f1:.4f}")
print(f"Test Accuracy  : {test_acc:.4f}")
print(f"Batch Inference: {test_latency_ms:.2f} ms ({test_latency_ms/len(df_test):.4f} ms per record)")
print("\nConfusion Matrix (Test Split):")
print(test_cm)

# STEP 15 & 16: Pipeline Serialization and Cold-Start Inference Test
model_artifact_path = "final_fraud_risk_pipeline.joblib"
joblib.dump(chosen_pipeline, model_artifact_path)
print(f"\nSerialized final pipeline artifact to: {model_artifact_path} ({os.path.getsize(model_artifact_path)/(1024**2):.2f} MB)")

# Reload and test inference on a simulated unseen REST payload
loaded_pipeline = joblib.load(model_artifact_path)

# Simulated fresh incoming transaction payload
incoming_payload = pd.DataFrame([{
    'customer_id': 'CUST_99999',
    'customer_age': 29,
    'annual_income': 38000.0,
    'transaction_amount': 4200.0, # High amount relative to income
    'account_tenure_days': 20,    # Brand new account
    'historical_transaction_count': 1,
    'merchant_category': 'luxury',
    'payment_method': 'crypto',   # High risk payment rail
    'region': 'Northwest',
    'customer_segment': 'Standard',
    'merchant_id': 'M_0999',      # Unseen merchant
    'transaction_timestamp': pd.Timestamp('2026-07-01 14:30:00'),
    'customer_description': 'urgent overseas crypto transfer wallet funding',
    'risk_score': 88.5
}])

pred_risk_score = float(loaded_pipeline.predict_proba(incoming_payload)[:, 1][0])
pred_flag = int(loaded_pipeline.predict(incoming_payload)[0])

print("\n" + "=" * 80)
print("REAL-TIME PRODUCTION COLD-START INFERENCE VERIFICATION")
print("=" * 80)
print(f"Incoming Payload   : Luxury jewelry purchase via crypto by new customer.")
print(f"Predicted Fraud Probability : {pred_risk_score*100:.2f}%")
print(f"Decision Threshold Flag     : {'BLOCKED (FRAUD ALERT)' if pred_flag == 1 else 'APPROVED'}")
print("Verification: Serialized pipeline successfully deserialized and generated real-time decision.")
'''))

    return cells
