"""part09_challenges_and_interviews.py
Week 11 Day 73 - Part 09:
Section 13: 10 Advanced Practical Challenges & Solutions
Section 14: 40 Senior Technical Interview Q&As
Code Cell 14: Executable Challenge Solutions (Walk-Forward Engine & Automated Drift Alert)
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 13 10 Practical Challenges & Solutions
    md_challenges = r"""# Section 13 — Ten Advanced Practical Challenges

These 10 enterprise challenges simulate complex real-world data science problems requiring temporal causality, text representations, feature stores, and automated production monitoring.

---

### Challenge 1: Multi-Store Multi-Horizon Retail Sales Forecasting
- **Business Problem:** A retail chain requires 7-day-ahead store-level sales forecasts to optimize perishable inventory replenishment.
- **Objective:** Construct a feature pipeline with store-grouped lags (1, 7, 14), 7-day rolling means, cyclical DOW encodings, and promotion elasticity ratios.
- **Evaluation Metric:** Holdout Test Root Mean Squared Error (RMSE).
- **Solution:** Partition by store and product; apply pre-shifted rolling means; evaluate chronologically using the final 60 days.

### Challenge 2: Low-Latency Multimodal Ticket Classification
- **Business Problem:** A SaaS helpdesk must route tickets to engineering teams in $< 5\text{ms}$. High-dimensional deep learning models violate the latency SLA.
- **Objective:** Build a multimodal `ColumnTransformer` combining Chi2-selected TF-IDF unigrams/bigrams ($K=150$) with customer metadata, achieving $> 88\%$ accuracy with sub-millisecond inference.
- **Solution:** `SelectKBest(chi2, k=150)` prunes sparse vocabulary; regularized Logistic Regression executes inference via a single sparse dot product.

### Challenge 3: Point-in-Time Correct Customer Churn Engine
- **Business Problem:** A fintech startup's churn model achieves $99\%$ accuracy in development, but fails completely in production.
- **Objective:** Audit the feature engineering pipeline, identify look-ahead transaction aggregation, and rebuild the historical feature matrix using strict point-in-time AS-OF joins at $T_{\text{cutoff}}$.
- **Solution:** Filter transaction ledgers strictly where `transaction_date <= cutoff_date` before computing customer-level RFM metrics.

### Challenge 4: Production Training-Serving Skew Audit Utility
- **Business Problem:** A deployed loan model predicts significantly higher default rates than historical backtests indicate.
- **Objective:** Build an automated test utility comparing offline training feature distributions against live online API feature logs to detect discrepancies.
- **Solution:** Execute Kolmogorov-Smirnov test and mean delta checks across offline and online feature vectors; flag features with $p < 0.01$.

### Challenge 5: Automated Feature Construction under Strict Collinearity Filtering
- **Business Problem:** Automated feature generators create thousands of collinear ratios and products that destabilize linear estimators.
- **Objective:** Implement a 2-stage AutoFE transformer that programmatically constructs pairwise ratios and differences, followed by greedy correlation pruning ($|r| > 0.85$).
- **Solution:** Subclass `BaseEstimator` and `TransformerMixin`; compute pairwise correlation matrix; drop the second feature in any pair exceeding the correlation threshold.

### Challenge 6: Automated PSI Feature Drift Detection Monitor
- **Business Problem:** An enterprise platform needs an automated CI/CD monitoring agent to detect data distribution drift in incoming production batches.
- **Objective:** Write a production monitoring class that ingests daily feature batches, calculates PSI across 10 baseline quantile bins, and generates an alert when $\text{PSI} \ge 0.25$.
- **Solution:** Pre-calculate baseline quantile bin edges; compute production bin counts with $\epsilon = 10^{-4}$ smoothing; compute $\sum (P - Q) \ln(P/Q)$; format alert report.

### Challenge 7: Sparse TF-IDF Vectorization under Severe Memory Constraints
- **Business Problem:** An embedded IoT device with 2 GB RAM must vectorize incoming system logs without memory crashes.
- **Objective:** Configure `TfidfVectorizer` to use `min_df=5`, `max_features=1000`, and process text batches without converting to dense arrays.
- **Solution:** Utilize streaming generators and sparse SciPy CSR matrices; avoid `.toarray()`.

### Challenge 8: Grouped Lag & Rolling Pre-Shift Integrity Verifier
- **Business Problem:** An engineering lead requires an automated unit test verifying that data science teams did not introduce look-ahead leakage into time-series features.
- **Objective:** Construct a test asserting that modifying target values on day $t$ does not alter feature values for day $t$.
- **Solution:** Create synthetic DataFrame; compute features; mutate $y(t)$; recompute features; assert that row $t$ features are identical.

### Challenge 9: End-to-End Pipeline Serialization & Microservice Mock Serving
- **Business Problem:** A trained multimodal pipeline must be containerized for deployment in a FastAPI microservice.
- **Objective:** Serialize the complete `ColumnTransformer` + `LogisticRegression` pipeline using `joblib`, deserialize in a clean environment, and score a raw JSON payload.
- **Solution:** `joblib.dump(pipeline, 'model.joblib')`; in API worker: `pipe = joblib.load('model.joblib')`; `pred = pipe.predict(pd.DataFrame([json_payload]))`.

### Challenge 10: Walk-Forward Expanding-Window Backtesting Engine
- **Business Problem:** Static train-test splits fail to evaluate model robustness over long-term seasonal regimes.
- **Objective:** Build a walk-forward backtesting framework that trains on an expanding window $[0, t_k]$ and tests on $[t_k + 1, t_k + 30]$, recording RMSE across 5 consecutive calendar quarters.
- **Solution:** Implement sequential time index slicing; record metrics per step; plot backtest trajectory.
"""
    cells.append(("markdown", md_challenges))

    # Code Cell 14: Executable Challenge Solutions
    code_challenge_impl = """# Code Cell 14: Executable Challenge Solutions (Walk-Forward Engine & Automated Drift Alert)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, root_mean_squared_error

print("=" * 85)
print("EXECUTING PRACTICAL CHALLENGE IMPLEMENTATIONS")
print("=" * 85)

# =============================================================================
# Challenge 10 Solution: Walk-Forward Expanding-Window Backtesting Engine
# =============================================================================
# Evaluate Store East - Product Alpha over 4 successive monthly test horizons
sub_sales = df_clean_sales[(df_clean_sales['store_id'] == 'Store_East') & 
                           (df_clean_sales['product_id'] == 'Product_Alpha')].sort_values('date').reset_index(drop=True)

feature_cols = ['sales_lag_1', 'sales_lag_7', 'sales_roll_mean_7d', 'is_weekend', 'effective_price', 'ad_spend']
X_wf = sub_sales[feature_cols].values
y_wf = sub_sales['units_sold'].values
dates_wf = sub_sales['date'].values

n_total = len(sub_sales)
test_horizon = 30  # 30 days per fold
n_folds = 4
start_train_size = n_total - (n_folds * test_horizon)

wf_results = []
for fold in range(n_folds):
    train_end = start_train_size + (fold * test_horizon)
    test_end = train_end + test_horizon
    
    X_tr_fold, y_tr_fold = X_wf[:train_end], y_wf[:train_end]
    X_te_fold, y_te_fold = X_wf[train_end:test_end], y_wf[train_end:test_end]
    
    model_wf = Ridge(alpha=5.0).fit(X_tr_fold, y_tr_fold)
    preds_wf = model_wf.predict(X_te_fold)
    rmse_fold = root_mean_squared_error(y_te_fold, preds_wf)
    
    wf_results.append({
        'Backtest Fold': f"Horizon {fold + 1}",
        'Training Days': train_end,
        'Test Date Range': f"{pd.to_datetime(dates_wf[train_end]).strftime('%Y-%m-%d')} to {pd.to_datetime(dates_wf[test_end-1]).strftime('%Y-%m-%d')}",
        'Holdout RMSE': round(rmse_fold, 2)
    })

df_wf = pd.DataFrame(wf_results)
print("1. Challenge 10 Verified: Walk-Forward Expanding-Window Backtest Results:")
print(df_wf.to_string(index=False))
print(f"   Mean Walk-Forward RMSE: {df_wf['Holdout RMSE'].mean():.2f} +/- {df_wf['Holdout RMSE'].std():.2f}")
print("-" * 85)

# =============================================================================
# Challenge 6 Solution: Automated Production Drift Incident Alert Engine
# =============================================================================
class AutomatedDriftMonitor:
    '''Production monitoring agent that evaluates incoming feature batches and triggers incident alerts.'''
    def __init__(self, baseline_ref: np.ndarray, feature_name: str, psi_threshold: float = 0.25):
        self.feature_name = feature_name
        self.psi_threshold = psi_threshold
        # Establish baseline reference quantiles
        self.clean_base = baseline_ref[~np.isnan(baseline_ref)]
        q_edges = np.linspace(0, 100, 11)
        self.bin_edges = np.unique(np.percentile(self.clean_base, q_edges))
        self.bin_edges[0] = -np.inf
        self.bin_edges[-1] = np.inf
        
        b_counts, _ = np.histogram(self.clean_base, bins=self.bin_edges)
        self.base_props = (b_counts / len(self.clean_base)) + 1e-4
        self.base_props /= self.base_props.sum()
        
    def evaluate_batch(self, current_batch: np.ndarray) -> Dict[str, Any]:
        clean_cur = current_batch[~np.isnan(current_batch)]
        c_counts, _ = np.histogram(clean_cur, bins=self.bin_edges)
        cur_props = (c_counts / len(clean_cur)) + 1e-4
        cur_props /= cur_props.sum()
        
        psi = float(np.sum((cur_props - self.base_props) * np.log(cur_props / self.base_props)))
        alert_triggered = bool(psi >= self.psi_threshold)
        
        return {
            'feature': self.feature_name,
            'psi': round(psi, 4),
            'baseline_mean': round(float(np.mean(self.clean_base)), 2),
            'current_mean': round(float(np.mean(clean_cur)), 2),
            'status': 'CRITICAL DRIFT ALERT' if alert_triggered else 'STABLE',
            'alert_triggered': alert_triggered
        }

# Verify Drift Monitor on Synthetic Production Stream
base_spend = df_transactions['amount'].values
drift_monitor = AutomatedDriftMonitor(base_spend, feature_name='transaction_amount')

# Simulate incoming healthy batch vs anomalous shifted batch
batch_healthy = rng.gamma(shape=3.0, scale=25.0, size=500)
batch_anomalous = rng.gamma(shape=5.5, scale=45.0, size=500)

res_healthy = drift_monitor.evaluate_batch(batch_healthy)
res_anom = drift_monitor.evaluate_batch(batch_anomalous)

print("2. Challenge 6 Verified: Automated Drift Incident Alert Engine:")
print(f"   Batch 1 (Normal Traffic):    PSI = {res_healthy['psi']} | Status = {res_healthy['status']}")
print(f"   Batch 2 (Anomalous Shift):   PSI = {res_anom['psi']} | Status = {res_anom['status']}")
assert res_healthy['alert_triggered'] == False, "False positive alert!"
assert res_anom['alert_triggered'] == True, "Failed to trigger alert on severe drift!"
print("=" * 85)
print("STATUS: BOTH CHALLENGE SOLUTIONS VERIFIED SUCCESSFULLY IN CLEAN ENVIRONMENT.")
print("=" * 85)
"""
    cells.append(("code", code_challenge_impl))

    # Markdown Cell 2: Section 14 40 Senior Technical Interview Q&As
    md_interviews = r"""# Section 14 — Forty Senior Technical Interview Questions & Answers

---

### Questions 1–10: Time-Based Feature Engineering & Temporal Leakage
1. **Q: Why is standard K-Fold cross-validation forbidden for time-series forecasting?**  
   **A:** Standard K-Fold shuffles observations randomly across time, distributing future dates into training folds and historical dates into validation folds. The model learns future market patterns and uses them to "predict" history (**look-ahead leakage**), creating artificially optimistic scores that collapse when predicting unseen future periods.
2. **Q: Explain the mathematical necessity of preceding a rolling-window calculation with `.shift(1)`.**  
   **A:** In Pandas, `df['target'].rolling(7).mean()` calculates $\frac{1}{7} \sum_{i=0}^6 y(t - i)$, which includes the current target $y(t)$ in the average! Preceding with `.shift(1)` computes $\frac{1}{7} \sum_{i=1}^7 y(t - i)$, ensuring that only historical observations prior to $t$ are accessible at prediction time.
3. **Q: How does cyclical trigonometric encoding solve the integer boundary discontinuity for months?**  
   **A:** Integer encoding maps January to 1 and December to 12 ($|12 - 1| = 11$). Cyclical encoding projects month onto a 2D unit circle: $(\sin(2\pi m / 12), \cos(2\pi m / 12))$. On the circle, the Euclidean distance between December and January is smoothly minimal ($0.518$), preserving physical continuity.
4. **Q: What is the entity boundary hazard when computing grouped lag features?**  
   **A:** If data contains multiple stores or products, applying a global `.shift(1)` allows the last observation of Store A to leak as the "yesterday sales" of Store B on its first day. Lags must always be partitioned using `.groupby(['store_id', 'product_id'])['target'].shift()`.
5. **Q: How does `TimeSeriesSplit` work in scikit-learn?**  
   **A:** It implements walk-forward cross-validation. For fold $k$, the training set consists of all historical observations up to $t_k$, and the validation set consists of the subsequent fixed-length interval $[t_k + 1, t_k + h]$. The training window expands forward with each fold.
6. **Q: When should an expanding window be used instead of a fixed rolling window?**  
   **A:** An expanding window is preferred when historical patterns remain permanently valid and cumulative volume matters (e.g. customer lifetime tenure, total historical transactions). A fixed rolling window is preferred when recent dynamics supersede distant history (e.g. 7-day velocity, seasonal demand).
7. **Q: What is an Exponentially Weighted Moving Average (EWMA), and why is it useful?**  
   **A:** EWMA computes $\hat{y}_t = \alpha y_{t-1} + (1 - \alpha) \hat{y}_{t-1}$, applying exponential decay to older observations. It provides a smooth moving average that reacts faster to sudden regime shifts than a uniform rolling mean.
8. **Q: How do you handle missing calendar dates in daily time-series data?**  
   **A:** Reindex or resample the DataFrame to a complete continuous calendar grid (`.asfreq('D')`). If missing dates are left unaddressed, `.shift(1)` shifts by row count rather than physical calendar time.
9. **Q: What is a Time-Since-Event feature, and how can it cause look-ahead leakage?**  
   **A:** It measures elapsed time between an event (e.g. last promotion) and the current timestamp $t$. Leakage occurs if the feature calculates time until the *next* event ($t_{\text{next}} - t$), which requires knowing the future.
10. **Q: Why is a simple naive persistence baseline (Lag 1) mandatory when evaluating forecasting models?**  
    **A:** In strongly autocorrelated time series (stock prices, retail demand), yesterday's value $y(t-1)$ naturally explains a large fraction of variance. A complex ML model must prove that it provides incremental value over simply predicting $y(t) = y(t-1)$.

---

### Questions 11–20: Text Feature Engineering & NLP
11. **Q: What is the mathematical formulation of TF-IDF?**  
    **A:** $\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$, where $\text{TF}$ is term frequency within document $d$ and $\text{IDF}(t) = \log\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$. It penalizes ubiquitous words and rewards corpus-specific vocabulary.
12. **Q: Why must a `TfidfVectorizer` be fitted strictly on training text?**  
    **A:** Fitting on the entire dataset incorporates the document frequencies $\text{df}(t)$ and vocabulary of the holdout test set into the inverse document frequency weights, violating test set isolation.
13. **Q: What are the trade-offs of setting `ngram_range=(1, 2)` vs. `(1, 1)`?**  
    **A:** Unigrams plus bigrams (`(1, 2)`) capture critical multi-word semantics (e.g. `"not_working"`, `"late_fee"`), but exponentially expand vocabulary width, increasing memory footprint and risk of overfitting.
14. **Q: How does Chi-Square ($\chi^2$) feature selection work for text classification?**  
    **A:** It computes the statistical dependence between term occurrences and categorical class labels using a $2 \times 2$ contingency table: $\chi^2 = \sum \frac{(O - E)^2}{E}$. Terms with high $\chi^2$ values are strongly non-randomly associated with specific classes.
15. **Q: Why should sparse matrices (`scipy.sparse.csr_matrix`) be preserved in text workflows?**  
    **A:** Text document-term matrices are typically $> 99\%$ sparse. Converting a $100,000 \times 20,000$ matrix to a dense NumPy array requires $16\text{ GB}$ of RAM, whereas sparse storage requires $< 50\text{ MB}$.
16. **Q: What handcrafted text features should be extracted before lowercasing text?**  
    **A:** Uppercase character count, uppercase ratio, exclamation mark count, question mark count, digit count, and raw character length.
17. **Q: How can regex patterns be integrated into tabular text pipelines?**  
    **A:** Extract binary flags or occurrence counts using regular expressions (e.g. `bool(re.search(r'error|code|500', text))` or currency symbol counts) as numerical columns passed into `ColumnTransformer`.
18. **Q: How do you interpret class coefficients in a fitted multi-class Logistic Regression text model?**  
    **A:** For class $c$, the coefficient $w_{c, j}$ represents the change in log-odds of class $c$ per unit increase in the TF-IDF weight of token $j$. Sorting feature names by $w_{c, j}$ reveals the most influential vocabulary terms for each class.
19. **Q: What is Vocabulary Drift, and how does it degrade production NLP models?**  
    **A:** Over time, users adopt new slang, product names, or error codes not present in the original training vocabulary. The model's out-of-vocabulary (OOV) rate increases, causing text inputs to become unmapped zero vectors.
20. **Q: How does `ColumnTransformer` enable multimodal feature fusion?**  
    **A:** It routes unstructured text columns through `TfidfVectorizer`, categorical columns through `OneHotEncoder`, and numerical columns through `StandardScaler`, horizontally concatenating the resulting sparse and dense arrays into a unified matrix.

---

### Questions 21–30: Feature Stores, Point-in-Time Correctness & Skew
21. **Q: What is a Feature Store, and what operational problem does it solve?**  
    **A:** A centralized architectural layer that manages, version-controls, registers, and serves machine learning features consistently across both batch offline training and low-latency online inference environments.
22. **Q: Contrast the storage and access requirements of Offline vs. Online Feature Stores.**  
    **A:** Offline stores use Parquet/Delta Lake on object storage (S3/GCS) optimized for high-throughput batch queries over years of historical data. Online stores use low-latency key-value stores (Redis/DynamoDB) optimized for sub-millisecond point lookups of the latest entity state.
23. **Q: Explain the AS-OF Join Fallacy in customer churn modeling.**  
    **A:** Calculating features for customer $C$ at prediction timestamp $T_{\text{cutoff}}$ using transactions that occurred after $T_{\text{cutoff}}$ causes severe look-ahead leakage. An AS-OF join guarantees that only transactions with $t \le T_{\text{cutoff}}$ are aggregated.
24. **Q: What is Training-Serving Skew, and how is it prevented?**  
    **A:** A discrepancy between feature values computed during model training and feature values computed during live inference. Prevented by using a shared, version-controlled feature transformation codebase imported by both offline backfills and online API endpoints.
25. **Q: What is Feature Lineage, and why is it required in regulated industries?**  
    **A:** The complete auditable provenance tracking of a feature from raw database tables, through intermediate transformation scripts, to model inputs. Required in banking and healthcare to explain model decisions and ensure compliance.
26. **Q: What is Time-to-Live (TTL) in an online feature cache?**  
    **A:** The duration for which a precomputed feature remains valid in the low-latency cache before being invalidated or refreshed from source event streams.
27. **Q: How do you handle Late-Arriving Events in a feature store?**  
    **A:** Maintain both `event_timestamp` (when the transaction occurred) and `ingestion_timestamp` (when the system recorded it). Point-in-time training joins must filter on `ingestion_timestamp \le T_{\text{cutoff}}` to mirror historical reality.
28. **Q: What is the role of a Feature Registry?**  
    **A:** A centralized metadata catalog documenting feature names, entity keys, statistical data types, descriptions, computation logic, freshness SLAs, and engineering team ownership.
29. **Q: How does schema validation prevent silent model failures?**  
    **A:** Schema gates assert that incoming production payloads contain expected column names, compatible data types, and null percentages below threshold before scoring, failing loudly rather than passing corrupted data.
30. **Q: Why is feature versioning necessary when updating transformation logic?**  
    **A:** If an engineer updates the definition of `customer_spend_30d` (e.g. excluding refunds), models trained on Version 1.0 will experience severe skew unless the feature version is incremented to Version 2.0.

---

### Questions 31–40: AutoFE, Feature Drift & Production Monitoring
31. **Q: What is the difference between Automated Feature Engineering (AutoFE) and AutoML?**  
    **A:** AutoFE programmatically constructs and selects candidate feature transformations (ratios, splines, lags). AutoML encompasses end-to-end model selection, hyperparameter tuning, and ensemble optimization.
32. **Q: How do you prevent combinatorial explosion in AutoFE?**  
    **A:** Restrict candidate generation to targeted domain combinations, limit polynomial degrees to $\le 2$, and apply multi-stage pruning (VarianceThreshold $\to$ Mutual Information) inside cross-validation.
33. **Q: Define the Population Stability Index (PSI) mathematically.**  
    **A:** $\text{PSI} = \sum_{b=1}^K (P_{\text{actual}}(b) - P_{\text{expected}}(b)) \times \ln(P_{\text{actual}}(b) / P_{\text{expected}}(b))$, where $P$ and $Q$ are empirical bin proportions across reference and current distributions.
34. **Q: What does a PSI score of 0.32 indicate, and what action should be taken?**  
    **A:** A PSI of 0.32 indicates **significant distribution drift** ($\ge 0.25$). The ML team must audit the upstream data pipeline for schema or demographic shifts, assess holdout performance, and evaluate model retraining.
35. **Q: Why must zero-count smoothing be applied when calculating PSI?**  
    **A:** If a production batch has zero samples in a reference bin, $P_{\text{actual}} = 0$, causing $\ln(0 / P_{\text{expected}})$ to evaluate to $-\infty$. Adding an epsilon floor ($\epsilon = 10^{-4}$) guarantees numerical stability.
36. **Q: Distinguish between Data Drift and Concept Drift.**  
    **A:** **Data Drift** is a shift in input distribution $P(X)$ while the relationship to target $P(Y \mid X)$ remains unchanged. **Concept Drift** is a fundamental shift in the relationship between inputs and targets $P(Y \mid X)$ (e.g. macroeconomic shifts altering fraud behavior).
37. **Q: Can a feature experience high PSI drift without degrading model performance?**  
    **A:** Yes; if the drifting feature has near-zero predictive importance (e.g. an uninformative noise column or redundant variable), model accuracy will remain stable despite high PSI.
38. **Q: How should feature selection be integrated into `GridSearchCV`?**  
    **A:** Place the feature selector inside a `Pipeline([('sel', SelectKBest()), ('model', Ridge())])` and tune `'sel__k'` alongside `'model__alpha'`. The selector is fitted strictly on the training fold of each split.
39. **Q: Why should automated retraining NOT be triggered blindly by a single drift metric?**  
    **A:** Upstream data pipeline outages, logging bugs, or transient holiday spikes can temporarily distort distributions. Blind retraining on corrupted data corrupts model weights; human investigation must precede retraining.
40. **Q: How do you monitor categorical feature drift in production?**  
    **A:** Track the percentage of novel unseen categories appearing in production inference, compute Chi-Square goodness-of-fit against baseline proportions, and track categorical null rates over time.
"""
    cells.append(("markdown", md_interviews))

    return cells
