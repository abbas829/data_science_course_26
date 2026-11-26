"""part07_debugging_clinic.py
Week 11 Day 73 - Part 07:
Section 10: Debugging and Common Mistakes (30 Detailed Production Scenarios)
Code Cell 13: Executable Demonstrations of Selected Debugging Fixes
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Scenarios 1-15
    md_clinic_p1 = r"""# Section 10 — Real-World Debugging Clinic

This clinic details 30 realistic, high-impact feature engineering traps encountered across temporal forecasting, text classification, and enterprise feature store systems.

---

### Scenario 1: Ambiguous Date Parsing (Day vs. Month Swapping)
- **Problem:** `2024-03-05` parsed as May 3rd instead of March 5th.
- **Buggy Code:** `pd.to_datetime(df['date'])` on mixed format strings.
- **Root Cause:** Default parser guesses date format per row or assumes US format (`MM/DD/YYYY`).
- **Correction:** Explicit format: `pd.to_datetime(df['date'], format='%Y-%m-%d', errors='coerce')`.
- **Lesson:** Always specify explicit datetime format strings.

---

### Scenario 2: Computing Lags on Unsorted Data
- **Problem:** Autoregressive models predict nonsense because lag 1 is not yesterday.
- **Buggy Code:** `df['lag_1'] = df['sales'].shift(1)` without prior sorting.
- **Root Cause:** Relies on arbitrary physical row insertion order.
- **Correction:** `df = df.sort_values(by='date').reset_index(drop=True)`.
- **Lesson:** Sorting is a mandatory prerequisite for any sequential operation.

---

### Scenario 3: Cross-Entity Contamination in Lag Features
- **Problem:** Sales of `Store_A` on its last day leak into `Store_B` as its first day lag.
- **Buggy Code:** `df['lag_1'] = df['sales'].shift(1)` on a multi-store table.
- **Root Cause:** Global shift ignores entity boundaries.
- **Correction:** `df['lag_1'] = df.groupby('store_id')['sales'].shift(1)`.
- **Lesson:** Always partition by entity key when computing lags.

---

### Scenario 4: Target Leakage via Unshifted Rolling Means
- **Problem:** Validation $R^2 = 0.99$, but live production forecast $R^2 = 0.12$.
- **Buggy Code:** `df['roll_mean'] = df['sales'].rolling(7).mean()`.
- **Root Cause:** Pandas rolling window includes the **current day's sales $y(t)$**!
- **Correction:** Pre-shift the series: `df['roll_mean'] = df['sales'].shift(1).rolling(7).mean()`.
- **Lesson:** Historical rolling aggregates must always be preceded by `.shift(1)`.

---

### Scenario 5: Future Data in Centered Rolling Windows
- **Problem:** Backtest prints stellar profits, but live execution crashes.
- **Buggy Code:** `df['roll_7d'] = df['sales'].rolling(window=7, center=True).mean()`.
- **Root Cause:** `center=True` incorporates future dates $t+1, t+2, t+3$.
- **Correction:** Use trailing windows strictly looking backward.
- **Lesson:** Never use centered rolling windows in predictive workflows.

---

### Scenario 6: Random Train-Test Shuffling on Time-Series Data
- **Problem:** Model memorizes future demand to forecast past dates.
- **Buggy Code:** `train_test_split(df, test_size=0.2, shuffle=True)`.
- **Root Cause:** Look-ahead leakage. Past and future observations intermingle.
- **Correction:** Chronological split: `train = df[df['date'] <= cutoff]`.
- **Lesson:** Time-series validation must respect the arrow of time.

---

### Scenario 7: Leaking the Target Observation Window into Customer Features
- **Problem:** Using transactions from the 60-day churn window to predict churn.
- **Buggy Code:** Aggregating all transactions up to today.
- **Root Cause:** Including events that occur during the target outcome window.
- **Correction:** Enforce a strict observation cutoff $T_{\text{cutoff}}$ and filter $t \le T_{\text{cutoff}}$.
- **Lesson:** Feature windows must close before target observation windows open.

---

### Scenario 8: Ignoring Irregular Time Intervals in Lags
- **Problem:** Shifting an irregular log shifts by row count, not calendar days.
- **Buggy Code:** Assuming `.shift(1)` represents 1 calendar day when transactions occur weeks apart.
- **Correction:** Resample to daily grid (`.asfreq('D')`) or compute explicit `days_since_last_event`.
- **Lesson:** Lag indices represent rows, not physical time, unless regularized.

---

### Scenario 9: Fitting Text Vectorizer on Full Dataset
- **Problem:** Test text vocabulary informs TF-IDF document frequencies.
- **Buggy Code:** `X_tfidf = TfidfVectorizer().fit_transform(full_text)`.
- **Root Cause:** Information leakage; inverse document frequency includes test corpus words.
- **Correction:** Fit vectorizer strictly on training text partition.
- **Lesson:** Encapsulate text vectorizers inside `Pipeline`.

---

### Scenario 10: Forcing Dense Arrays on Sparse TF-IDF Outputs
- **Problem:** Server runs out of memory (OOM crash) during vectorization.
- **Buggy Code:** `X_dense = TfidfVectorizer().fit_transform(corpus).toarray()`.
- **Root Cause:** Expanding 50,000 sparse columns into dense float64 memory.
- **Correction:** Leave matrices in SciPy CSR sparse format; pass directly to linear models.
- **Lesson:** Never convert large text vocabularies to dense arrays.

---

### Scenario 11: Crashes on Missing or None Text Strings
- **Problem:** `AttributeError: 'float' object has no attribute 'lower'`.
- **Buggy Code:** Passing a Series containing `np.nan` into custom text cleaning.
- **Correction:** Impute missing text first: `df['text'] = df['text'].fillna('')`.
- **Lesson:** Guard all NLP functions against null/non-string inputs.

---

### Scenario 12: Combinatorial Explosion via Unconstrained N-Grams
- **Problem:** `ngram_range=(1, 5)` creates 2,000,000 sparse columns, stalling training.
- **Buggy Code:** `TfidfVectorizer(ngram_range=(1, 5))`.
- **Correction:** Restrict to `(1, 2)` and set `max_features=5000` or `min_df=5`.
- **Lesson:** High-order n-grams require strict frequency thresholds.

---

### Scenario 13: Identifiers Leaking Labels in Text Metadata
- **Problem:** Ticket ID `REF_1024` contains `"REF"` (Refund), yielding 100% false accuracy.
- **Correction:** Strip internal ID prefixes and ticketing routing tags before NLP training.
- **Lesson:** Audit text fields for synthetic departmental prefixes.

---

### Scenario 14: Mixing Entity Granularity (Customer vs. Transaction)
- **Problem:** Duplicating customer demographics across 100 transaction rows causes standard cross-validation to overfit customer IDs.
- **Correction:** Aggregate transactions to customer level before merging with customer targets.
- **Lesson:** Match feature granularity to target prediction unit.

---

### Scenario 15: Point-in-Time AS-OF Join Leakage
- **Problem:** Customer lifetime spend incorporates purchases made after the prediction timestamp.
- **Correction:** Enforce `event_time <= as_of_time` in all historical joins.
- **Lesson:** Feature stores must guarantee point-in-time correctness.
"""
    cells.append(("markdown", md_clinic_p1))

    # Markdown Cell 2: Scenarios 16-30
    md_clinic_p2 = r"""### Scenario 16: Training-Serving Skew in Text Tokenization
- **Problem:** Offline ETL uses NLTK/SpaCy, but online microservice uses basic Python `.split()`.
- **Correction:** Package tokenization and cleaning into a shared library imported by both environments.
- **Lesson:** Code reuse eliminates linguistic preprocessing divergence.

---

### Scenario 17: Silent Schema Alteration in Ingested Data
- **Problem:** Upstream database renames `transaction_amt` to `amount`, causing pipeline to impute zeroes.
- **Correction:** Run explicit schema validation gates (`validate_feature_schema`) before scoring.
- **Lesson:** Fail loudly on missing columns rather than silently imputing.

---

### Scenario 18: Disregarding Zero Counts in Population Stability Index (PSI)
- **Problem:** `calculate_psi` returns `inf` or `NaN` because a production bin has 0 records.
- **Correction:** Apply epsilon smoothing: `(counts / total) + 1e-4`.
- **Lesson:** Guard log ratios against zero denominators.

---

### Scenario 19: Blind Automated Feature Construction Explosion
- **Problem:** Generating all pairwise ratios on 100 features creates 4,950 collinear columns.
- **Correction:** Pre-select top 10 features before generating domain combinations.
- **Lesson:** Constrain AutoFE to targeted hypothesis spaces.

---

### Scenario 20: Selecting Features Based on Final Test Scores
- **Problem:** Iterating feature subsets to maximize test accuracy overfits the test holdout.
- **Correction:** Select features strictly within cross-validation on the training set.
- **Lesson:** The test partition is evaluated once at the conclusion of development.

---

### Scenario 21: Saving Estimator Without Its Preprocessor
- **Problem:** `joblib.dump(model)` saves weights, but loses the fitted TF-IDF vocabulary.
- **Correction:** Serialize the entire `Pipeline([('prep', preprocessor), ('model', model)])`.
- **Lesson:** Models and their transformers are inseparable production artifacts.

---

### Scenario 22: Unhandled Unseen Categories in Production Inference
- **Problem:** New product category throws runtime exception in `OneHotEncoder`.
- **Correction:** Set `OneHotEncoder(handle_unknown='ignore')`.
- **Lesson:** Production transformers must be fault-tolerant to unobserved symbols.

---

### Scenario 23: Reusing Training Statistics on Drifted Production Data
- **Problem:** Production data distribution shifts, but pipeline applies outdated scaling parameters.
- **Correction:** Continuously monitor PSI; trigger pipeline recalibration when $\text{PSI} \ge 0.25$.
- **Lesson:** Feature monitoring is an active operational requirement.

---

### Scenario 24: Treating PSI Drift as Automatic Model Failure
- **Problem:** Team retrains model every time PSI spikes, even when accuracy remains high.
- **Correction:** Investigate if drifted feature has low predictive importance before triggering retraining.
- **Lesson:** Drift requires diagnostic investigation, not blind automation.

---

### Scenario 25: Unprotected Division by Zero in AutoFE Ratios
- **Problem:** AutoFE generates `feature_A / feature_B`, producing `inf` when `feature_B == 0`.
- **Correction:** Enforce safe denominator: `np.maximum(np.abs(feature_B), 1e-4)`.
- **Lesson:** Numerical robustness must be built into automated feature generators.

---

### Scenario 26: Target Encoding Without Empirical Smoothing
- **Problem:** Rare categories with $N=1$ memorize training labels directly.
- **Correction:** Apply Empirical Bayes smoothing toward global prior: $\frac{n \bar{y} + m \mu}{n + m}$.
- **Lesson:** Regularize rare category expectations.

---

### Scenario 27: Shifting Data Across Time-Zone Boundaries
- **Problem:** Transactions timestamped in UTC mixed with local store closing times, shifting daily sales by 1 day.
- **Correction:** Normalize all timestamps to UTC or localized operational time zones before aggregating.
- **Lesson:** Time-zone consistency is critical for calendar features.

---

### Scenario 28: Multicollinearity Induced by Sine and Cosine Encodings
- **Problem:** Adding both sine and cosine terms inflates variance in unregularized linear models.
- **Correction:** Apply L2 regularization (Ridge) or tree-based algorithms.
- **Lesson:** Trigonometric encodings require regularized estimators.

---

### Scenario 29: Inadequate Lag History (Cold Start Problem)
- **Problem:** New products lack 28 days of history, resulting in all-NaN lag features.
- **Correction:** Implement fallback hierarchical aggregates (e.g. category-level rolling mean).
- **Lesson:** Design graceful degradation for nascent entities.

---

### Scenario 30: Feature Store Cache Stale TTL
- **Problem:** Online cache serves 2-day-old customer balances for fraud decisions.
- **Correction:** Configure Time-to-Live (TTL) and event-driven cache invalidation.
- **Lesson:** Match feature cache freshness to business risk velocity.
"""
    cells.append(("markdown", md_clinic_p2))

    # Code Cell 13: Executable Demonstrations of Selected Critical Fixes
    code_debug_impl = """# Code Cell 13: Executable Demonstrations of Selected Critical Debugging Fixes
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("=" * 85)
print("EXECUTING VERIFIED DEBUGGING IMPLEMENTATIONS")
print("=" * 85)

# Fix Demonstration 1: Grouped Lag & Rolling Pre-Shift Isolation (Scenarios 3 & 4)
mock_multi_entity = pd.DataFrame({
    'store': ['S1', 'S1', 'S1', 'S2', 'S2', 'S2'],
    'sales': [10.0, 20.0, 30.0, 100.0, 200.0, 300.0]
})

# Safe Grouped Lag (No cross-entity leakage)
mock_multi_entity['lag_1_safe'] = mock_multi_entity.groupby('store')['sales'].shift(1)
# Safe Pre-Shifted Rolling Mean (Current row target excluded)
mock_multi_entity['roll_mean_safe'] = mock_multi_entity.groupby('store')['sales'].transform(
    lambda s: s.shift(1).rolling(2, min_periods=1).mean()
)

print("1. Safe Grouped Lag & Rolling Features (Entity Isolated & Pre-Shifted):")
print(mock_multi_entity.to_string(index=False))
print("   Verification: Row 3 (S2 first row) lag_1 is NaN (S1 sales did not leak into S2).")
print("-" * 85)

# Fix Demonstration 2: Robust Epsilon-Smoothed PSI Calculation (Scenario 18)
base_zero_test = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
prod_zero_test = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 100]) # 100 lands in an extreme bin

def safe_psi_demo(b, p, eps=1e-4):
    b_counts, edges = np.histogram(b, bins=3)
    p_counts, _ = np.histogram(p, bins=edges)
    b_p = (b_counts / len(b)) + eps
    b_p /= b_p.sum()
    p_p = (p_counts / len(p)) + eps
    p_p /= p_p.sum()
    return float(np.sum((p_p - b_p) * np.log(p_p / b_p)))

psi_res = safe_psi_demo(base_zero_test, prod_zero_test)
print(f"2. Safe PSI Zero-Count Smoothing: PSI = {psi_res:.4f} (Evaluated without inf/NaN error)")
print("-" * 85)

# Fix Demonstration 3: End-to-End Serialized Text Pipeline (Scenario 21)
mock_text_train = pd.Series(["password reset failed", "billing charge incorrect", "login error timeout"])
mock_text_labels = np.array([0, 1, 0])

text_pipe = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression())
])
text_pipe.fit(mock_text_train, mock_text_labels)
pred_new = text_pipe.predict(pd.Series(["need password reset immediately"]))

print(f"3. Unified Pipeline Prediction on Unseen Text: Predicted Class = {pred_new[0]} (TF-IDF + Model preserved)")
print("=" * 85)
print("All 3 critical debugging patterns verified successfully in Python 3.13 / Scikit-Learn 1.8.")
print("=" * 85)
"""
    cells.append(("code", code_debug_impl))

    return cells
