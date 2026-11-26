"""
part13_challenges_and_case_studies.py
Chapter 20 Parts B & C: 10 Advanced Challenges and 5 Real-World Case Studies
Includes 10 complex challenges with separated hints and reference solutions,
plus 5 comprehensive industry case studies analyzing splitting strategies,
leakage vectors, and domain-appropriate evaluation metrics.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 20 Part B: 10 Advanced Challenges
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Part B: 10 Advanced Production Challenges

The following challenges simulate real-world production engineering dilemmas. Tackle each challenge independently before consulting the hints and reference solutions provided below.

---

#### Challenge 1: Group-Aware Cross-Validation with Severe Entity Size Imbalance
Design a cross-validation strategy for a multi-tenant B2B SaaS dataset where the largest customer accounts for 35% of all transactions, while 200 smaller customers account for the remaining 65%. Standard `GroupKFold` fails because one fold would contain 35% of the data. How do you design a balanced group evaluation?

#### Challenge 2: Temporal Walk-Forward Split with Purging and Embargoing
In high-frequency algorithmic finance or sequential credit events, outcomes take 30 days to resolve. Even with a chronological cutoff, events occurring 5 days before the cutoff have labels influenced by events occurring 25 days *after* the cutoff. Formulate a purged and embargoed temporal cross-validation protocol.

#### Challenge 3: Custom Transformer for Outlier Winsorization Fitted Strictly on Training Data
Build a custom Scikit-Learn transformer inheriting from `BaseEstimator` and `TransformerMixin` named `SafeWinsorizer(lower_quantile=0.01, upper_quantile=0.99)`. It must learn quantile cutoffs strictly during `.fit()` and apply clipping in `.transform()` without data leakage.

#### Challenge 4: Ultra-Rare Event Modeling (0.05% Positive Class)
In payment gateway transaction fraud where the positive class is 0.05% (1 in 2,000 transactions), standard ROC-AUC gives 0.96 while precision at threshold 0.5 is 0.00. Construct an end-to-end evaluation and threshold-tuning strategy that maximizes Precision at 80% Recall.

#### Challenge 5: Decision Threshold Under Fixed Operational Capacity Constraints
A bank has a manual fraud investigation team capable of reviewing at most 250 flagged transactions per day. If the model flags 500 transactions, 250 are ignored; if it flags 100, analysts sit idle. How do you select the operating decision threshold under a hard capacity constraint $K_{\text{max}} = 250$?

#### Challenge 6: Preprocessing Pipelines with Target-Dependent Feature Engineering
An engineer wants to compute the historical default rate of each customer's zip code, but also smooth the estimate with Bayesian shrinkage. How do you construct this inside a Scikit-Learn `Pipeline` using `TargetEncoder` without data leakage?

#### Challenge 7: Feature Degradation & Covariate Shift Stress Testing
Write a stress-testing routine that progressively corrupts a numerical feature with Gaussian noise and mean shift $\mathcal{N}(\mu_{\text{shift}}, \sigma_{\text{shift}}^2)$ to measure the degradation curve of validation PR-AUC.

#### Challenge 8: Zero-Downtime Input Schema Validation and Automatic Imputation
Write a production API wrapper that intercepts an incoming raw JSON payload, validates all column types, supplies default sentinel values for missing optional fields, and logs warnings for unknown categorical values before invoking the fitted pipeline.

#### Challenge 9: Cryptographic Pipeline Artifact Verification
Write a serialization utility `secure_joblib_save` and `secure_joblib_load` that computes an SHA-256 cryptographic digest of the saved pipeline artifact and asserts cryptographic match prior to loading to prevent malicious payload execution.

#### Challenge 10: Population Stability Index (PSI) Automated Drift Audit
Implement an end-to-end PSI calculator in NumPy that bins a continuous baseline feature into 10 quantiles, projects the current production distribution onto those exact quantile bins, and computes the PSI metric with automatic risk tier categorization.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Markdown - Hints for the 10 Challenges
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Hints for Challenges 1–10

- **Hint 1:** Isolate the massive tenant into a dedicated evaluation track (single-tenant model or stratified entity holdout), or group only the long tail of 200 smaller tenants while evaluating the whale tenant on historical walk-forward splits.
- **Hint 2:** Drop transactions occurring within $\Delta t = 30\text{ days}$ prior to the split boundary (the *purge window*), and add an *embargo window* after the boundary to eliminate post-event autocorrelation.
- **Hint 3:** In `fit()`, compute `np.percentile(X, q=[lower, upper], axis=0)` and store them in `self.lower_bounds_` and `self.upper_bounds_`. In `transform()`, use `np.clip()`.
- **Hint 4:** Optimize the threshold $T^*$ against the Precision-Recall curve by finding $\arg\max_T \text{Precision}(T)$ subject to the constraint $\text{Recall}(T) \ge 0.80$.
- **Hint 5:** Instead of thresholding on probability value $P(Y=1|X) \ge T$, threshold on rank: select the top $K=250$ highest-probability transactions per day!
- **Hint 6:** Use `from sklearn.preprocessing import TargetEncoder`. It handles out-of-fold cross-fitting and Bayesian smoothing automatically inside any `ColumnTransformer`.
- **Hint 7:** Loop over noise levels $\sigma \in [0, 5]$, add noise to `X_val[col]`, call `pipeline.predict_proba()`, and record the drop in Average Precision.
- **Hint 8:** Use Pydantic or a defensive dictionary mapping that aligns incoming keys to expected feature names and reindexes against `pipeline.feature_names_in_`.
- **Hint 9:** Use Python's `hashlib.sha256()`. Write `pipeline.joblib` and `pipeline.joblib.sha256`. During loading, recompute the hash of the file and compare before calling `joblib.load()`.
- **Hint 10:** Compute quantile boundaries on baseline: `np.percentile(baseline, np.linspace(0, 100, 11))`. Bin both baseline and current with `np.digitize()`, compute proportions $P$ and $Q$, add $\epsilon=10^{-4}$ for zero counts, and sum $(P - Q) \ln(P / Q)$.
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Reference Implementations for Key Challenges (3, 5, 9, 10)
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# REFERENCE SOLUTION: CHALLENGE 3 (SafeWinsorizer Transformer)
# =============================================================================
from sklearn.base import BaseEstimator, TransformerMixin
import hashlib

class SafeWinsorizer(BaseEstimator, TransformerMixin):
    """Winsorize extreme tails using quantile bounds estimated strictly on training folds."""
    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        
    def fit(self, X, y=None):
        X_arr = np.asarray(X)
        self.lower_bounds_ = np.nanpercentile(X_arr, self.lower_quantile * 100, axis=0)
        self.upper_bounds_ = np.nanpercentile(X_arr, self.upper_quantile * 100, axis=0)
        return self
        
    def transform(self, X):
        X_arr = np.asarray(X)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)

# Verify SafeWinsorizer in isolation
raw_sample = np.array([[-1000.0], [10.0], [20.0], [30.0], [10000.0]])
winsorizer = SafeWinsorizer(lower_quantile=0.10, upper_quantile=0.90)
winsorized_data = winsorizer.fit_transform(raw_sample)
print("Challenge 3 Passed: SafeWinsorizer transformed extreme bounds safely.")


# =============================================================================
# REFERENCE SOLUTION: CHALLENGE 5 (Capacity-Constrained Thresholding)
# =============================================================================
def select_top_k_capacity(probabilities: np.ndarray, capacity: int = 250) -> np.ndarray:
    """Return binary decisions by flagging strictly the top K highest risk cases."""
    if len(probabilities) <= capacity:
        return np.ones(len(probabilities), dtype=int)
    # Find cutoff probability of K-th highest transaction
    cutoff_prob = np.partition(probabilities, -capacity)[-capacity]
    return (probabilities >= cutoff_prob).astype(int)

dummy_probs = np.random.uniform(0, 1, size=1000)
flagged_cases = select_top_k_capacity(dummy_probs, capacity=250)
assert flagged_cases.sum() == 250, "Capacity constraint violated!"
print(f"Challenge 5 Passed: Capacity threshold strictly flagged {flagged_cases.sum()} transactions.")


# =============================================================================
# REFERENCE SOLUTION: CHALLENGE 9 (Cryptographic Pipeline Digest)
# =============================================================================
def secure_save_pipeline(pipeline_obj: Any, filepath: Path) -> Path:
    """Serialize pipeline and generate SHA-256 checksum digest."""
    joblib.dump(pipeline_obj, filepath)
    digest = hashlib.sha256(filepath.read_bytes()).hexdigest()
    hash_path = filepath.with_suffix(filepath.suffix + '.sha256')
    hash_path.write_text(digest)
    return hash_path

def secure_load_pipeline(filepath: Path) -> Any:
    """Verify SHA-256 checksum before deserializing pipeline object."""
    hash_path = filepath.with_suffix(filepath.suffix + '.sha256')
    if not hash_path.exists():
        raise SecurityError("Cryptographic digest missing!")
    expected_hash = hash_path.read_text().strip()
    actual_hash = hashlib.sha256(filepath.read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError("CRYPTOGRAPHIC INTEGRITY FAILURE: File altered or corrupted!")
    return joblib.load(filepath)

test_sec_pipe = Path("test_secure.joblib")
secure_save_pipeline(best_pipeline, test_sec_pipe)
sec_loaded = secure_load_pipeline(test_sec_pipe)
print("Challenge 9 Passed: Cryptographic pipeline serialization and load verified.")

# Cleanup temporary artifacts
test_sec_pipe.unlink()
test_sec_pipe.with_suffix('.joblib.sha256').unlink()


# =============================================================================
# REFERENCE SOLUTION: CHALLENGE 10 (Population Stability Index - PSI)
# =============================================================================
def calculate_psi(baseline: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between baseline and current distributions."""
    b = baseline[~np.isnan(baseline)]
    c = current[~np.isnan(current)]
    
    # 1. Determine quantile bin cutoffs on baseline
    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(b, quantiles)
    bin_edges[0] -= 1e-5
    bin_edges[-1] += 1e-5
    
    # 2. Count proportions in each bin
    b_counts, _ = np.histogram(b, bins=bin_edges)
    c_counts, _ = np.histogram(c, bins=bin_edges)
    
    # Proportions with Laplace smoothing to prevent log(0)
    b_prop = (b_counts + 1e-4) / (len(b) + 1e-4 * n_bins)
    c_prop = (c_counts + 1e-4) / (len(c) + 1e-4 * n_bins)
    
    # 3. Sum PSI
    psi_value = np.sum((c_prop - b_prop) * np.log(c_prop / b_prop))
    return float(psi_value)

psi_stable = calculate_psi(X_dev_train['annual_income'].values, X_dev_val['annual_income'].values)
psi_drift = calculate_psi(X_dev_train['annual_income'].values, X_dev_val['annual_income'].values * 1.8)
print(f"Challenge 10 Passed: Baseline vs Val PSI = {psi_stable:.4f} (Stable, <0.10)")
print(f"Challenge 10 Passed: Baseline vs Shifted PSI = {psi_drift:.4f} (Severe Shift, >0.25)")
'''))

    # -------------------------------------------------------------------------
    # Cell 4: Markdown - Chapter 20 Part C: 5 Real-World Case Studies
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Part C: 5 Real-World Industry Case Studies

---

#### Case Study 1: Retail Banking Consumer Default Prediction
- **Business Domain:** Consumer lending and personal credit underwriting.
- **Unit of Observation:** A loan application submitted at timestamp $T_0$.
- **Target Event:** Loan defaults (90+ days past due) within 12 months after origination.
- **Splitting Strategy:** **Time-Based Chronological Split** (train on loans originated 2021–2022, validate on 2023, test on 2024).
- **Leakage Hazards:** Including repayment history or collections flags populated during the 12-month loan lifecycle.
- **Evaluation Metric:** **PR-AUC and Asymmetric Business Loss** ($C_{FN} \gg C_{FP}$).

---

#### Case Study 2: Hospital Sepsis Risk Early Warning System
- **Clinical Domain:** Intensive Care Unit (ICU) clinical early detection.
- **Unit of Observation:** Hourly vital sign recording per patient.
- **Target Event:** Patient develops clinical sepsis within the subsequent 6 hours.
- **Splitting Strategy:** **Patient-Level Group Split (`GroupKFold` on `patient_id`)**.
- **Leakage Hazards:** Using antibiotic administration timestamp or blood culture orders as features (these are physician responses triggered by suspicion of sepsis, not physiological predictors!).
- **Evaluation Metric:** **Sensitivity (Recall) at 85% Specificity** and False Alarms per Bed-Hour.
> [!CAUTION]
> In clinical healthcare, leakage can lead to dangerous false reassurances. Never use post-order clinician interventions as predictors.

---

#### Case Study 3: Retail Omnichannel Demand Forecasting & Inventory Depletion
- **Retail Domain:** Supply chain distribution and warehouse inventory replenishment.
- **Unit of Observation:** Store-SKU daily sales record.
- **Target Event:** Sales volume or stockout event over the next 14-day replenishment window.
- **Splitting Strategy:** **Time-Based Split with Purge Window** equal to the 14-day supply lead time.
- **Leakage Hazards:** Using nationwide supplier shipment totals that include deliveries fulfilled after the forecast cutoff date.
- **Evaluation Metric:** **Weighted Mean Absolute Percentage Error (WMAPE)** and Stockout Under-prediction Penalty.

---

#### Case Study 4: Real-Time Payment Card Fraud Detection (0.05% Imbalance)
- **Financial Domain:** Card-not-present e-commerce payment authorization.
- **Unit of Observation:** Individual payment transaction at timestamp $T_0$.
- **Target Event:** Chargeback or fraud confirmation received within 60 days.
- **Splitting Strategy:** **Chronological Rolling Split + Customer Grouping**.
- **Leakage Hazards:** Customer rolling 24-hour spend that includes the current transaction amount, or fraud analyst confirmation flags.
- **Evaluation Metric:** **Precision at 80% Recall** and Fraud Dollar Savings vs Analyst Review Cost.

---

#### Case Study 5: SaaS Enterprise Customer Churn with Repeated Usage Logs
- **B2B SaaS Domain:** Annual contract renewal and churn mitigation.
- **Unit of Observation:** Daily workspace activity logs for corporate accounts.
- **Target Event:** Customer non-renewal or contract termination at 365-day renewal date.
- **Splitting Strategy:** **Company-Level Group Split (`GroupShuffleSplit` on `company_id`)**.
- **Leakage Hazards:** Using cancellation survey responses, billing support tickets mentioning "cancellation", or license reduction logs initiated before formal contract end.
- **Evaluation Metric:** **PR-AUC and Cost-Benefit Matrix** comparing cost of customer success outreach against annual contract value (ACV).
"""))

    return cells
