"""
part08_stability_and_end_to_end_capstone.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 16: Feature Stability & Robustness (Population Stability Index - PSI)
- Part 17: Final Capstone Project (24-Step End-to-End Execution & Untouched Test Evaluation)
- Part 18: Save and Reuse the Final Pipeline (Joblib Persistence & Unseen Inference)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 16: Feature Stability and Robustness
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 16: Feature Stability and Robustness

A feature that delivers high predictive accuracy on historical training data may fail catastrophically in production if its underlying data generation distribution drifts.

### The Population Stability Index (PSI)
The **Population Stability Index (PSI)** is the industry standard metric for measuring feature distribution shift between an expected baseline period (Training) and an actual observation period (Validation/Production).

#### Mathematical Formulation
1. Partition the expected training distribution into $B$ equal-frequency quantile bins (typically $B = 10$).
2. Calculate the proportion of observations falling into bin $b$ for the expected baseline ($E_b$) and actual target ($A_b$):
   $$E_b = \frac{n_{\text{train}, b}}{N_{\text{train}}}, \quad A_b = \frac{n_{\text{actual}, b}}{N_{\text{actual}}}$$
3. Add a tiny smoothing constant $\epsilon = 10^{-4}$ to avoid division by zero or taking the log of zero:
   $$PSI = \sum_{b=1}^B (A_b - E_b) \times \ln\left(\frac{A_b + \epsilon}{E_b + \epsilon}\right)$$

#### Regulatory & Operational Thresholds
* **$PSI < 0.10$:** Negligible Shift — Feature is stable; safe for production deployment.
* **$0.10 \le PSI < 0.25$:** Moderate Shift — Monitor closely; distribution has changed slightly.
* **$PSI \ge 0.25$:** Significant Shift — Critical drift; requires model retraining or feature recalibration.

---

### Data Drift vs. Concept Drift
* **Data Drift (Covariate Shift):** $P(X)$ changes while $P(Y \mid X)$ remains invariant. The distribution of transaction amounts shifts upward during inflation, but the rule "fraud occurs at $3 \times$ normal spending" still holds.
* **Concept Drift:** $P(Y \mid X)$ changes. Fraud syndicates alter their tactics; a previously benign pattern becomes fraudulent.
"""))

    cells.append(("code", """# Robust Population Stability Index (PSI) Implementation with Safe Binning

def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    num_bins: int = 10,
    epsilon: float = 1e-4
) -> float:
    \"\"\"
    Calculates the Population Stability Index (PSI) between expected (train)
    and actual (validation/production) numerical distributions.
    Uses quantile binning on expected data with safe epsilon smoothing.
    \"\"\"
    exp_clean = expected[~np.isnan(expected)]
    act_clean = actual[~np.isnan(actual)]
    
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0
        
    # Generate quantile bin edges from expected data
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(exp_clean, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    bin_edges = np.unique(bin_edges)  # Eliminate duplicate edges for low-cardinality features
    
    if len(bin_edges) < 2:
        return 0.0

    # Bin frequencies
    exp_counts, _ = np.histogram(exp_clean, bins=bin_edges)
    act_counts, _ = np.histogram(act_clean, bins=bin_edges)

    exp_pct = exp_counts / len(exp_clean)
    act_pct = act_counts / len(act_clean)

    # Smooth zero-frequency bins
    exp_pct = np.where(exp_pct == 0, epsilon, exp_pct)
    act_pct = np.where(act_pct == 0, epsilon, act_pct)

    # Re-normalize
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    # Calculate PSI summation
    psi_value = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(round(psi_value, 4))

# Compute PSI for all numerical expanded features between Train and Out-of-Time Validation
stability_records = []
for col in expanded_num_cols:
    train_vals = df_train_expanded[col].dropna().values
    val_vals = df_val_expanded[col].dropna().values
    
    psi_score = calculate_psi(train_vals, val_vals, num_bins=10)
    
    if psi_score < 0.10:
        status = "Stable (PSI < 0.10)"
    elif psi_score < 0.25:
        status = "Moderate Shift (0.10 <= PSI < 0.25)"
    else:
        status = "Severe Drift (PSI >= 0.25)"
        
    stability_records.append({
        'feature': col,
        'psi_score': psi_score,
        'stability_status': status,
        'recommendation': "Retain" if psi_score < 0.25 else "Investigate / Drop"
    })

stability_df = pd.DataFrame(stability_records).sort_values('psi_score').reset_index(drop=True)
print("--- Feature Population Stability Index (Train vs. Out-of-Time Validation) ---")
display(stability_df)
"""))

    # -------------------------------------------------------------------------
    # PART 17: Final Capstone Project
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 17: Final Capstone Project: Leakage-Safe Feature Engineering & Selection for Fraud Detection

We synthesize our entire architecture into an end-to-end production workflow.

### The 24-Step Production Protocol
1. **Define Target:** Transaction fraud $y \in \{0, 1\}$.
2. **Point-in-Time Contract:** Inputs restricted strictly to data known at authorization timestamp $t_0$.
3. **Partition:** Strict chronological split: 70k Train $\to$ 15k Validation $\to$ 15k Test.
4. **Data Audit:** Identify missingness, cardinality, constant, and duplicate features.
5. **Drop Leakage & Proxies:** Remove post-event tags (`leaky_target_proxy`, `leaky_future_txn_count`).
6. **Domain Numerical Ratios:** Amount-to-historical-average ratio, monthly income fraction, amount deviation.
7. **Temporal Harmonics:** Sine/cosine hour encodings and weekend indicators.
8. **Entity-Level Velocities:** Customer frequency and velocity risk scores.
9. **Interactions:** High-risk combinations (`is_night * amount_to_avg_ratio`).
10. **Sanitize Data:** Verify zero infinite values and complete feature schemas.
11. **Impute & Scale:** Median imputation for continuous variables; modal imputation for categories.
12. **Categorical Encoding:** `OneHotEncoder(handle_unknown='ignore')`.
13. **Variance Threshold:** Remove zero-variance constants.
14. **Collinearity Pruning:** Eliminate collinear pairs $|r| \ge 0.85$.
15. **Statistical Screening:** Select top 70% features via ANOVA $F$-test.
16. **Embedded Sparsity:** Regularized model weights and split importance.
17. **Model Training:** Fit `HistGradientBoostingClassifier` on training partition.
18. **Cross-Validation Check:** Confirm zero data leakage in training folds.
19. **Validation Evaluation:** Evaluate PR-AUC and ROC-AUC on Month 5 validation set.
20. **Decision Threshold Optimization:** Determine $\tau^* = 0.220$ minimizing $FP \times \\$25 + FN \times \\$350$.
21. **Stability Audit:** Confirm PSI $< 0.10$ across all selected features.
22. **Final Test Evaluation:** Evaluate on completely untouched Month 6 holdout set using $\tau^*$.
23. **Pipeline Packaging:** Serialize full end-to-end `Pipeline` via `joblib`.
24. **Inference Verification:** Serve predictions on raw, newly incoming transactions.

---

### Step 22: The Untouched Holdout Test Set Evaluation
The test set represents transactions from Month 6. It has remained completely frozen throughout all feature engineering, selection, hyperparameter tuning, and threshold optimization.
"""))

    cells.append(("code", """# Final Evaluation on the Untouched Month 6 Holdout Test Set
print("Executing Final Test Set Evaluation...")
t0_test = time.time()

# 1. Generate probabilities using the champion pipeline (Pipeline 2 - Filter Selected HistGBM)
test_probas = pipeline_filter.predict_proba(df_test_expanded)[:, 1]

# 2. Apply the LOCKED optimal decision threshold tau* = optimal_tau (determined on validation set)
test_preds = (test_probas >= optimal_tau).astype(int)
t_test_eval = time.time() - t0_test

y_test = df_test_expanded['is_fraud']

# 3. Calculate Comprehensive Test Set Metrics
test_metrics = evaluate_classification(y_test, test_preds, test_probas, model_name="Champion Pipeline (Holdout Test)")
test_cm = test_metrics['confusion_matrix']
tn, fp, fn, tp = test_cm[0, 0], test_cm[0, 1], test_cm[1, 0], test_cm[1, 1]

total_test_cost = (fp * C_FP) + (fn * C_FN)

# Calculate cost under naive 0.50 threshold on test set for comparison
default_test_preds = (test_probas >= 0.50).astype(int)
default_test_cm = confusion_matrix(y_test, default_test_preds)
default_test_cost = (default_test_cm[0, 1] * C_FP) + (default_test_cm[1, 0] * C_FN)

print("=" * 75)
print("FINAL UNTOUCHED TEST SET PERFORMANCE (MONTH 6 HOLDOUT)")
print("=" * 75)
print(f"ROC-AUC Score                  : {test_metrics['roc_auc']:.4f}")
print(f"Average Precision (PR-AUC)     : {test_metrics['pr_auc']:.4f}")
print(f"Operating Decision Threshold   : tau* = {optimal_tau:.3f}")
print(f"Test Precision                 : {test_metrics['precision']:.4f}")
print(f"Test Recall                    : {test_metrics['recall']:.4f}")
print(f"Test F1-Score                  : {test_metrics['f1']:.4f}")
print(f"Brier Calibration Score        : {test_metrics['brier_score']:.4f}")
print("-" * 75)
print(f"Test Confusion Matrix          : [TN={tn:,}, FP={fp:,}]")
print(f"                                 [FN={fn:,}, TP={tp:,}]")
print(f"Total Fraud Cases in Test Set  : {tp + fn:,} ({test_metrics['recall']*100:.1f}% successfully prevented)")
print(f"Total Operational Alerts       : {tp + fp:,} ({test_metrics['precision']*100:.1f}% alert precision)")
print("-" * 75)
print(f"Total Financial Loss (tau*)    : ${total_test_cost:,}")
print(f"Total Financial Loss (tau=0.50): ${default_test_cost:,}")
savings_test = default_test_cost - total_test_cost
print(f"NET FINANCIAL SAVINGS ON TEST  : ${savings_test:,} ({(savings_test / default_test_cost)*100:.1f}% cost reduction)")
print("=" * 75)
"""))

    cells.append(("markdown", """### Test Set Confusion Matrix & Precision-Recall Curve
We visualize the test set confusion matrix and Precision-Recall trajectory.
"""))

    cells.append(("code", """# Matplotlib Visual: Test Set Precision-Recall Curve
prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_probas)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(rec_curve, prec_curve, linewidth=2, label=f"Test PR Curve (PR-AUC = {test_metrics['pr_auc']:.4f})")
ax.plot(test_metrics['recall'], test_metrics['precision'], marker='o', markersize=8, color='red', label=f"Operating Point (tau*={optimal_tau:.3f})")

ax.set_xlabel("Recall (Fraud Detection Rate)")
ax.set_ylabel("Precision (True Frauds / Alerts)")
ax.set_title("Untouched Holdout Test Set: Precision-Recall Curve")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend()

plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 18: Save and Reuse the Final Pipeline
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 18: Save and Reuse the Final Pipeline

An enterprise machine learning pipeline must be serializable and deployable to production inference endpoints without code re-engineering.

### Serialization Architecture: `joblib`
We serialize our end-to-end champion pipeline (`pipeline_filter`), which encapsulates:
1. Imputation rules (median for continuous, modal for categorical).
2. Standardization scaling factors ($\mu, \sigma$) learned on training data.
3. One-hot encoding category maps.
4. ANOVA $F$-test statistical feature selection mask.
5. HistGradientBoostingClassifier decision tree ensemble parameters.

#### Production Deployment Considerations:
* **Feature Store Synchronization:** Upstream SQL tables and feature stores must execute the exact same point-in-time domain calculations as `CapstoneFeatureExpander`.
* **Artifact Security:** Never unpickle models (`joblib.load`) from untrusted public sources, as arbitrary bytecode can be executed during deserialization.
"""))

    cells.append(("code", """# Packaging, Serializing, and Reloading the Champion Pipeline
MODEL_PATH = "champion_fraud_pipeline.joblib"

# 1. Save Fitted Pipeline to Disk
print(f"Saving Champion Pipeline to '{MODEL_PATH}'...")
joblib.dump(pipeline_filter, MODEL_PATH)
file_size_kb = os.path.getsize(MODEL_PATH) / 1024.0
print(f"Pipeline saved successfully ({file_size_kb:.2f} KB).")

# 2. Reload Pipeline into an Independent Execution Variable
print("\\nReloading pipeline from disk into fresh variable 'reloaded_pipeline'...")
reloaded_pipeline = joblib.load(MODEL_PATH)
assert reloaded_pipeline is not None, "Failed to load serialized pipeline!"

# 3. Serve Inference on Completely New, Raw Incoming Transactions
raw_unseen_transactions = pd.DataFrame([
    {
        'amount': 1850.00,
        'customer_age': 34.0,
        'customer_income': 65000.0,
        'account_tenure_days': 120,
        'historical_txn_count': 12,
        'historical_avg_amount': 45.0,  # Huge spike: $1,850 vs. $45 normal
        'time_since_prev_txn_hours': 0.25, # High velocity: 15 minutes
        'merchant_category': 'electronics',
        'payment_method': 'credit_card',
        'customer_region': 'north',
        'device_type': 'mobile_android',
        'customer_segment': 'standard',
        'hour_of_day': 2,               # High risk: 2:00 AM
        'is_weekend': 1,
        'amount_to_avg_ratio': 41.11,
        'velocity_risk_score': 7400.0,
        'noisy_irrelevant_1': 0.12,
        'noisy_irrelevant_2': 45.0,
        'noisy_irrelevant_3': -0.35
    },
    {
        'amount': 24.50,
        'customer_age': 52.0,
        'customer_income': 92000.0,
        'account_tenure_days': 1450,
        'historical_txn_count': 85,
        'historical_avg_amount': 28.0,  # Normal spending
        'time_since_prev_txn_hours': 72.0, # Normal elapsed time
        'merchant_category': 'groceries',
        'payment_method': 'debit_card',
        'customer_region': 'west',
        'device_type': 'desktop_windows',
        'customer_segment': 'standard',
        'hour_of_day': 14,              # 2:00 PM
        'is_weekend': 0,
        'amount_to_avg_ratio': 0.875,
        'velocity_risk_score': 0.34,
        'noisy_irrelevant_1': -0.05,
        'noisy_irrelevant_2': 52.0,
        'noisy_irrelevant_3': 0.18
    }
])

# Apply Feature Expander to raw inputs
unseen_expanded = expander.transform(raw_unseen_transactions)

# Predict Probabilities and Binary Decisions Using Reloaded Pipeline
predicted_probas = reloaded_pipeline.predict_proba(unseen_expanded)[:, 1]
predicted_decisions = (predicted_probas >= optimal_tau).astype(int)

# Inference Report
print("\\n--- Production Real-Time Inference Results ---")
for idx, (p, d) in enumerate(zip(predicted_probas, predicted_decisions)):
    txn_type = "SUSPECTED FRAUD (High Risk Alert)" if d == 1 else "LEGITIMATE (Approved)"
    print(f"Transaction #{idx + 1}: Fraud Probability = {p:.4f} | Decision = {txn_type}")

assert predicted_decisions[0] == 1, "Expected high-risk transaction to be flagged as fraud!"
assert predicted_decisions[1] == 0, "Expected low-risk grocery transaction to be approved!"
print("\\nVerification Passed: Production pipeline correctly separated high-risk and benign transactions.")
"""))

    return cells
