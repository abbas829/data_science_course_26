"""part10_debugging_laboratory_30.py
Section 28: Debugging Laboratory
Contains 30 realistic, in-depth production ML debugging scenarios covering
data, pipelines, latency, memory, drift, MLOps, security, governance, and architecture.
Every scenario explicitly includes:
- Symptoms
- Root Cause
- Diagnostic Process
- Corrective Action
- Preventive Design Decision
"""

def get_cells():
    cells = []

    cells.append(("markdown", """# SECTION 28 — Debugging Laboratory: 30 Realistic Production Incidents

In production engineering, systems rarely fail with clean error messages. Instead, failures manifest as silent data corruptions, creeping latency spikes, memory leaks, uncalibrated financial losses, or security breaches.

This laboratory presents 30 real-world debugging post-mortems. For each incident, examine:
1. **Symptoms:** The outward operational anomaly observed by users, dashboards, or alerts.
2. **Root Cause:** The fundamental underlying technical defect.
3. **Diagnostic Process:** The step-by-step telemetry, log queries, and code profiling used to isolate the bug.
4. **Corrective Action:** The immediate tactical hotfix to restore service.
5. **Preventive Design Decision:** The permanent architectural guardrail implemented to ensure the incident never recurs.

---

### Incident Directory (Scenarios 1 to 30)
1. Data Ingestion Failure (Corrupted CSV Delimiters)
2. Silent Feature Unit Mismatch (Feet vs. Meters)
3. Schema Mismatch & Missing Categorical Encoding
4. Lookahead Target Leakage in Training Pipeline
5. Deceptively High Performance via Poor Temporal Validation
6. Inappropriate Model Selection (KNN on High-Dimensional Data)
7. Excessive Tail Latency Spikes (p99 > 800ms)
8. High Memory Consumption & Container OOM Kills
9. Upstream Database Contention Causing API Timeouts
10. Model Artifact Deserialization & Dependency Mismatch
11. Unreliable Fallback Masking Production Outage
12. Stale Features from Feature Store Materialization Lag
13. Covariate Shift (Data Drift) Causing Prediction Degradation
14. Sudden Concept Drift Following Macroeconomic Policy Shifts
15. Delayed Ground-Truth Labels Hiding True Error Rates
16. Incorrect Monitoring Metrics (Reporting Mean vs. Percentiles)
17. Overly Frequent Retraining Inducing Instability & High Costs
18. Rogue Model Promotion Bypassing Acceptance Gates
19. Deployment Rollback Failure Due to Incompatible Schemas
20. Non-Idempotent Event Retries Causing Duplicate Processing
21. Upstream Third-Party Data Provider Outage
22. Unversioned Model Artifacts & Missing Metadata Audits
23. Python Dependency Conflict in Container Deployment
24. Insecure Deserialization Vulnerability (Arbitrary Code Execution)
25. Sensitive PII Leaking into Telemetry Logs
26. Cloud Billing Explosion from Unconstrained Server Auto-Scaling
27. Overengineered Architecture Crushing Team Productivity
28. Inadequate Unit Test Coverage for Edge Cases
29. Missing Operational Ownership Between Data Science and SRE
30. Unclear Business Success Criteria Masking System Failure
"""))

    # Add Scenarios 1 to 15
    cells.append(("markdown", """### Incidents 1 through 15

#### Scenario 1: Data Ingestion Failure (Corrupted Delimiters)
- **Symptoms:** Nightly ETL batch pipeline failed at 02:14 AM; downstream training tables empty; Airflow DAG raised `ParserError: Error tokenizing data`.
- **Root Cause:** A source vendor changed their export format from comma-delimited (`,`) to tab-delimited (`\\t`) without notifying the downstream data team.
- **Diagnostic Process:** Examined raw ingestion chunk using `head -n 5 raw_batch.csv`; noticed lines contained zero commas and multiple tabs.
- **Corrective Action:** Re-ran ingestion script specifying `sep=None, engine='python'` to dynamically sniff the delimiter, then re-triggered Airflow.
- **Preventive Design Decision:** Implemented an automated **Data Contract validation step** (Great Expectations / Pandera) that verifies delimiter structure and schema headers before parsing raw files.

---

#### Scenario 2: Silent Feature Unit Mismatch (Square Footage vs. Square Meters)
- **Symptoms:** European housing model valuation plummeted by 90% for UK properties; users reported homes valued at $80,000 instead of $800,000. No code exceptions thrown!
- **Root Cause:** UK listings recorded area in square feet ($ft^2$), while the newly integrated European backend expected square meters ($m^2$). A $2,000 ft^2$ home was treated as $2,000 m^2$ ($21,500 ft^2$ mansion) or vice versa.
- **Diagnostic Process:** Plotted the distribution of the input feature `area` across countries; discovered a bimodal distribution with an exact $10.76\times$ scaling factor discrepancy.
- **Corrective Action:** Deployed a hotfix adding a unit normalization layer converting all inputs based on the `country_code` field: `area_sqm = area_sqft * 0.092903`.
- **Preventive Design Decision:** Enforced explicit unit metadata in feature names (e.g., renaming `area` to `gross_living_area_sqm`) and added strict min/max value validation bounds in the Pydantic schema.

---

#### Scenario 3: Schema Mismatch & Missing Categorical Encoding
- **Symptoms:** Production inference API returned HTTP 500 on 4% of customer checkout requests; logs showed `KeyError: 'zipcode_94199'`.
- **Root Cause:** A new municipal postal code was created by the postal service. The model's OneHotEncoder had been fitted with `handle_unknown='error'` rather than `handle_unknown='ignore'`.
- **Diagnostic Process:** Queried production API error logs filtering for HTTP 500; extracted the request payload for failed queries; confirmed `zipcode: "94199"` was absent from the training set.
- **Corrective Action:** Serialized a revised `ColumnTransformer` with `OneHotEncoder(handle_unknown='ignore')` and deployed to production.
- **Preventive Design Decision:** Mandated that all categorical transformers in production pipelines must use defensive unknown handling (`handle_unknown='ignore'` or fallback to an 'UNKNOWN' category token).

---

#### Scenario 4: Lookahead Target Leakage in Training Pipeline
- **Symptoms:** Customer churn model achieved a staggering 99.8% ROC-AUC during training, but in production, churn prediction accuracy dropped to random chance (52%).
- **Root Cause:** The feature `account_cancellation_survey_score` was included in training. This survey is only sent to customers *after* they hit the cancel button!
- **Diagnostic Process:** Computed SHAP feature importance on the candidate model; found that `account_cancellation_survey_score` accounted for 85% of total predictive power.
- **Corrective Action:** Removed the post-churn feature from the training query; retrained model. Realistic validation ROC-AUC fell to 78.4%.
- **Preventive Design Decision:** Implemented a feature provenance review process where all features must pass a **Point-in-Time Temporal Audit** proving they are populated $\ge 24$ hours before the prediction event.

---

#### Scenario 5: Deceptively High Performance via Poor Temporal Validation
- **Symptoms:** Stock price forecasting model demonstrated an $R^2 = 0.94$ during model validation. When launched live, the fund lost 4% in the first week.
- **Root Cause:** Engineers used standard `train_test_split(shuffle=True)` on daily closing prices. Randomly shuffling time-series data allows the model to interpolate between Monday and Wednesday to predict Tuesday!
- **Diagnostic Process:** Inspected validation split code; discovered uniform random shuffling across dates instead of a chronological cutoff date.
- **Corrective Action:** Replaced random split with `TimeSeriesSplit` and chronological holdout testing. The true out-of-sample $R^2$ was revealed to be $-0.02$.
- **Preventive Design Decision:** Architectural standard forbidding random splitting for any dataset with temporal or sequential dependencies.

---

#### Scenario 6: Inappropriate Model Selection (KNN on High-Dimensional Data)
- **Symptoms:** Recommendation API latency increased from 15ms to 1,200ms after expanding catalog features from 10 to 500 dimensions; CPU utilization pinned at 100%.
- **Root Cause:** The team deployed K-Nearest Neighbors (`KNeighborsClassifier`). KNN has $O(N \cdot D)$ inference complexity and scales catastrophically with dimensionality (*curse of dimensionality*).
- **Diagnostic Process:** Ran Python line profiler on the inference service; 98% of wall-clock time was consumed inside `kneighbors()` calculating pairwise Euclidean distances.
- **Corrective Action:** Replaced exact brute-force KNN with Approximate Nearest Neighbor (ANN) index using HNSW (Hierarchical Navigable Small World) via Faiss. Latency dropped to 3.2ms.
- **Preventive Design Decision:** Established algorithmic latency budget guidelines forbidding lazy non-parametric estimators for real-time serving paths.

---

#### Scenario 7: Excessive Tail Latency Spikes (p99 > 800ms)
- **Symptoms:** E-commerce checkout latency graphs showed a smooth median (p50 = 12ms), but p99 tail latency spiked to 850ms every 3 minutes, triggering gateway timeouts.
- **Root Cause:** The Python API worker was serializing predictions into a massive global in-memory list, triggering Python's generational garbage collection (GC) cycle every 3 minutes, freezing all worker threads.
- **Diagnostic Process:** Analyzed GC logs using `gc.set_debug(gc.DEBUG_STATS)`; correlated GC collection pauses with the exact timestamps of p99 latency spikes.
- **Corrective Action:** Eliminated the global list; streamed telemetry asynchronously via a dedicated background thread to a local Redis buffer.
- **Preventive Design Decision:** Standardized zero-allocation, stateless request handling in inference pods and tuned Python GC thresholds (`gc.set_threshold`).

---

#### Scenario 8: High Memory Consumption & Container OOM Kills
- **Symptoms:** Kubernetes pods serving a computer vision model crashed every 4 hours with `ExitCode 137 (OOMKilled)`.
- **Root Cause:** A memory leak in image preprocessing. Images converted to NumPy arrays were referenced in an unclosed PyTorch tensor graph, preventing memory deallocation.
- **Diagnostic Process:** Used `tracemalloc` to track memory allocation over 1,000 simulated requests; discovered steady 5 MB leak per request.
- **Corrective Action:** Wrapped inference calls inside `with torch.no_grad():` and explicitly invoked `del image_tensor` after output formatting.
- **Preventive Design Decision:** Added mandatory memory leak stress testing (10,000 simulated requests under memory profiling) to the CI/CD pipeline.

---

#### Scenario 9: Upstream Database Contention Causing API Timeouts
- **Symptoms:** Real-time scoring API experienced a 20% timeout rate every day at 09:00 AM; latency jumped from 20ms to 5,000ms.
- **Root Cause:** At 09:00 AM, the internal BI analytics team launched heavy analytical queries against the operational PostgreSQL database from which the ML API fetched user features.
- **Diagnostic Process:** Queried `pg_stat_activity`; discovered multiple multi-minute table-lock queries (`SELECT ... FOR UPDATE`) from Tableau dashboard users.
- **Corrective Action:** Created an isolated read-replica database specifically for the ML API, completely decoupling it from BI analytical workloads.
- **Preventive Design Decision:** Architected an in-memory **Online Feature Store (Redis)** so the real-time serving path never touches transactional relational databases.

---

#### Scenario 10: Model Artifact Deserialization & Dependency Mismatch
- **Symptoms:** New model version deployed to Kubernetes failed to boot with `AttributeError: 'HistGradientBoostingRegressor' object has no attribute '_bin_mapper'`.
- **Root Cause:** Model was trained on a data scientist's laptop running scikit-learn `1.6.0`, but the production Docker image was pinned to scikit-learn `1.4.2`.
- **Diagnostic Process:** Checked `pip list` in the Dockerfile vs. the training environment; identified minor version mismatch that altered internal estimator state attributes.
- **Corrective Action:** Rebuilt the production Docker container with exact pinned dependencies matching the training manifest.
- **Preventive Design Decision:** Enforced reproducible containerized training where models are trained inside the exact same Docker base image used for serving.

---

#### Scenario 11: Unreliable Fallback Masking Production Outage
- **Symptoms:** Financial fraud losses surged by $1.2M over a two-week period. System dashboards showed 100% API availability (HTTP 200 OK).
- **Root Cause:** The ML scoring service threw an internal exception, but a defensive `try...except` block caught the error and silently returned a default fallback probability of `0.01` (legitimate).
- **Diagnostic Process:** Audited production prediction logs; discovered that 100% of transactions over 14 days were assigned an identical probability of `0.01`.
- **Corrective Action:** Fixed the underlying database connection bug and deployed a fix.
- **Preventive Design Decision:** Mandated that any fallback prediction must set a response flag `"is_fallback": true` and increment a Prometheus counter `ml_fallback_invocations_total` that pages engineers if fallback rate $> 0.1\%$.

---

#### Scenario 12: Stale Features from Feature Store Materialization Lag
- **Symptoms:** Dynamic surge pricing model failed to adjust prices during a sudden thunderstorm; ride prices remained flat while demand exceeded supply 10x.
- **Root Cause:** The Spark streaming job that materialized ride demand from Kafka to Redis stalled due to an unhandled JSON parsing exception, leaving Redis features 4 hours stale.
- **Diagnostic Process:** Inspected timestamps inside Redis keys: `HGET user_demand_features last_updated_ts`; discovered timestamp was 4 hours behind system clock.
- **Corrective Action:** Restarted the streaming consumer with defensive JSON decoding and backfilled the Redis cache.
- **Preventive Design Decision:** Implemented a **Feature Freshness SLI**; if the timestamp of features retrieved from the online store is older than 5 minutes, the API alerts on-call and falls back to real-time aggregations.

---

#### Scenario 13: Covariate Shift (Data Drift) Causing Prediction Degradation
- **Symptoms:** Loan default prediction accuracy decayed by 25% over a 6-month period, despite zero code or schema changes.
- **Root Cause:** Macroeconomic inflation caused applicant debt-to-income (DTI) ratios to shift upward across the entire population (Covariate Shift).
- **Diagnostic Process:** Calculated the Population Stability Index (PSI) comparing current applicant DTI with baseline training data; $\text{PSI} = 0.38$ (severe drift).
- **Corrective Action:** Triggered automated retraining pipeline incorporating the last 90 days of high-inflation data.
- **Preventive Design Decision:** Deployed an automated nightly PSI drift radar that alerts the data science team when feature PSI exceeds 0.20.

---

#### Scenario 14: Sudden Concept Drift Following Macroeconomic Policy Shifts
- **Symptoms:** Central bank raised benchmark interest rates by 100 basis points overnight. Real estate sale price prediction error spiked from 4% MAE to 28% MAE within 48 hours.
- **Root Cause:** Concept Drift ($P(Y|X)$ shifted). The mathematical relationship between property square footage and clearing price changed because buyer borrowing power decreased by 15%.
- **Diagnostic Process:** Verified that input feature distributions (square footage, bedrooms) were stable ($\text{PSI} < 0.05$), yet model residuals were severely biased (consistently over-predicting).
- **Corrective Action:** Injected macroeconomic mortgage rate indices directly into the model as dynamic features and retrained on recent transactions.
- **Preventive Design Decision:** Added macro indicators to the core feature store and configured weekly retraining schedules for volatile financial assets.

---

#### Scenario 15: Delayed Ground-Truth Labels Hiding True Error Rates
- **Symptoms:** Medical malpractice risk model reported a pristine 0% error rate for 8 consecutive months. Suddenly, 50 lawsuits arrived simultaneously.
- **Root Cause:** Medical malpractice claims take an average of 18 months to be formally filed. The evaluation dashboard was naively treating recent unlabeled cases as "negative" (no malpractice).
- **Diagnostic Process:** Audited label pipeline logic; discovered that null label fields were imputed with $0$ in the evaluation metrics table.
- **Corrective Action:** Excluded records from the evaluation set until their 24-month observation maturity window had elapsed.
- **Preventive Design Decision:** Implemented **Maturity Window Masking** in all evaluation dashboards; metrics are only calculated on cohorts whose observation period has fully matured.
"""))

    # Add Scenarios 16 to 30
    cells.append(("markdown", """### Incidents 16 through 30

#### Scenario 16: Incorrect Monitoring Metrics (Reporting Mean vs. Percentiles)
- **Symptoms:** Executive dashboard showed API latency was "healthy" at 22ms, but mobile app store reviews dropped to 1.5 stars with complaints of "endless loading spinners".
- **Root Cause:** The monitoring dashboard reported **mean latency**, completely concealing a heavy tail where 5% of users experienced 3,500ms freezes.
- **Diagnostic Process:** Examined raw latency logs; calculated p50 (8ms), p90 (25ms), p95 (150ms), and p99 (3,400ms).
- **Corrective Action:** Updated all Grafana dashboards and alerts to monitor **p95 and p99 percentiles** exclusively.
- **Preventive Design Decision:** Company-wide engineering policy forbidding the use of arithmetic means for latency SLO reporting.

---

#### Scenario 17: Overly Frequent Retraining Inducing Instability & High Costs
- **Symptoms:** Cloud bill surged by $14,000 in one month; customer churn predictions fluctuated wildly from day to day, confusing sales reps.
- **Root Cause:** An automated retraining DAG was configured to retrain on every new batch of 500 records (every 4 hours), overfitting to temporary intraday noise.
- **Diagnostic Process:** Queried Airflow job history; discovered 180 model training runs per month, with high variance in model weights.
- **Corrective Action:** Reduced retraining cadence to a scheduled bi-weekly cycle, triggered off-cycle only if verified statistical drift occurred.
- **Preventive Design Decision:** Enforced a **Retraining Cooldown Policy** (minimum 7 days between training runs) and minimum sample size constraints ($N \ge 50,000$).

---

#### Scenario 18: Rogue Model Promotion Bypassing Acceptance Gates
- **Symptoms:** A junior data scientist pushed an experimental deep learning model that degraded classification accuracy by 30% directly into production.
- **Root Cause:** The deployment script allowed anyone with Git write permissions to manually update the production model registry pointer without running automated validation tests.
- **Diagnostic Process:** Checked MLflow audit logs; identified manual API call `transition_model_version_stage(stage='Production')` executed from a local workstation.
- **Corrective Action:** Immediately rolled back to the previous stable champion model; revoked direct API registry write access.
- **Preventive Design Decision:** Enforced **Role-Based Access Control (RBAC)** on the model registry. Only the automated CI/CD service account can promote models, requiring passed automated acceptance tests and two senior peer reviews.

---

#### Scenario 19: Deployment Rollback Failure Due to Incompatible Schemas
- **Symptoms:** During an emergency rollback from model v2 to v1, the v1 model crashed on 100% of requests, causing a complete system outage.
- **Root Cause:** Model v2 had introduced a new required feature `device_trust_score`. The upstream database schema had dropped an old feature `browser_version` required by v1. Rolling back the model binary broke because the data schema had not been rolled back!
- **Diagnostic Process:** Inspected traceback: `KeyError: 'browser_version'` during v1 pipeline transform.
- **Corrective Action:** Hotfixed the v1 pipeline to handle missing `browser_version` defensively, restoring traffic.
- **Preventive Design Decision:** Enforced **Backward-Compatible Schema Versioning**; pipelines must never delete fields from shared feature stores without a 6-month deprecation window.

---

#### Scenario 20: Non-Idempotent Event Retries Causing Duplicate Processing
- **Symptoms:** Customers who clicked "Process Loan Application" during a network blip had their credit score deducted three times, and three parallel loans were approved.
- **Root Cause:** The inference service was non-idempotent. When the client retried after an HTTP timeout, the backend re-executed the entire underwriting pipeline.
- **Diagnostic Process:** Examined database logs; found three loan approval records with identical customer IDs created within 400 milliseconds.
- **Corrective Action:** Voided duplicate applications and refunded credit check fees.
- **Preventive Design Decision:** Required all API requests to submit a unique `Idempotency-Key` header; cached keys in Redis for 24 hours to prevent duplicate execution.

---

#### Scenario 21: Upstream Third-Party Data Provider Outage
- **Symptoms:** Real-time identity verification API failed on 100% of requests; latency pinned at 30 seconds (gateway timeout).
- **Root Cause:** An external credit bureau API went down, and the ML service was executing synchronous HTTP requests without timeouts.
- **Diagnostic Process:** Ran `netstat` on the API containers; saw thousands of socket connections in `ESTABLISHED` state waiting on the external credit bureau IP.
- **Corrective Action:** Configured a strict 500ms timeout on all third-party HTTP calls and tripped the circuit breaker to route to an internal heuristic model.
- **Preventive Design Decision:** Wrapped all external API calls in a **Circuit Breaker pattern** with asynchronous background caching.

---

#### Scenario 22: Unversioned Model Artifacts & Missing Metadata Audits
- **Symptoms:** Compliance auditors requested the exact model code, training data, and hyperparameters used to reject a mortgage applicant 14 months ago; the engineering team could not reproduce or find the model.
- **Root Cause:** Model artifacts were overwritten in an S3 bucket named `model_latest.joblib` without Git commit hashes or training data snapshots.
- **Diagnostic Process:** Checked S3 bucket versioning (disabled); confirmed historical artifact was permanently lost.
- **Corrective Action:** Negotiated a regulatory settlement with auditors.
- **Preventive Design Decision:** Enforced immutable, cryptographically hashed model versioning: `model_{name}_{git_hash}_{timestamp}.joblib` stored alongside a formal JSON Model Card recording exact training data snapshots.

---

#### Scenario 23: Python Dependency Conflict in Container Deployment
- **Symptoms:** Docker container built successfully during CI, but crashed on startup in Kubernetes with `ImportError: cannot import name 'triu' from 'scipy.linalg'`.
- **Root Cause:** Dockerfile contained unpinned `pip install scikit-learn`, which pulled a newly released scikit-learn version incompatible with the pinned SciPy version.
- **Diagnostic Process:** Inspected `pip list` in the failed container; discovered scikit-learn had updated from 1.5 to 1.6 overnight during automated image build.
- **Corrective Action:** Pinned all Python dependencies using a strict lockfile (`requirements.txt` generated via `pip-compile`).
- **Preventive Design Decision:** Enforced immutable Docker image tagging (`:sha-xxxx`) and deterministic dependency lockfiles across all build pipelines.

---

#### Scenario 24: Insecure Deserialization Vulnerability (Arbitrary Code Execution)
- **Symptoms:** Security operations center detected an unauthorized reverse shell connecting from an ML inference container to an IP in Eastern Europe.
- **Root Cause:** A data scientist downloaded a community pre-trained model file `model.pkl` from a public forum and deployed it. The pickle file contained malicious payload executing `os.system()`.
- **Diagnostic Process:** Inspected raw byte stream of `model.pkl` using Python's `pickletools.dis()`; identified embedded `REDUCE` opcode calling `subprocess.Popen`.
- **Corrective Action:** Terminated compromised containers; isolated the VPC; rebuilt cluster from clean images.
- **Preventive Design Decision:** Banned untrusted pickle files; mandated cryptographic SHA-256 signature verification for all artifacts; transitioned to safe serialization formats (Safetensors / ONNX).

---

#### Scenario 25: Sensitive PII Leaking into Telemetry Logs
- **Symptoms:** Security audit discovered 2,000,000 customer credit card numbers, home addresses, and passwords in plaintext inside the company's Datadog logging repository.
- **Root Cause:** An engineer added `logger.info(f"Incoming payload: {request.dict()}")` for debugging without sanitizing sensitive fields.
- **Diagnostic Process:** Ran regex scan for credit card patterns (`^4[0-9]{12}(?:[0-9]{3})?$`) across logging clusters; matched millions of raw log entries.
- **Corrective Action:** Purged affected log indexes immediately; notified privacy officers.
- **Preventive Design Decision:** Implemented a **Log Sanitization Middleware** that intercepts all logging statements and automatically redacts PII using regex patterns before flushing to disk.

---

#### Scenario 26: Cloud Billing Explosion from Unconstrained Server Auto-Scaling
- **Symptoms:** Month-end AWS bill jumped from $3,000 to $48,000; finance department placed engineering under audit.
- **Root Cause:** A DDoS attack targeted the ML prediction endpoint. The Kubernetes Horizontal Pod Autoscaler (HPA) was configured with `maxReplicas: 500` and no rate limiting, scaling from 5 to 500 expensive GPU nodes.
- **Diagnostic Process:** Examined AWS Cost Explorer; saw massive spike in `EC2: g4dn.xlarge` instance hours correlated with automated bot traffic.
- **Corrective Action:** Scaled down idle pods; configured Cloudflare API rate limiting (max 50 requests/sec per API key).
- **Preventive Design Decision:** Set realistic hard budget caps on auto-scaling groups (`maxReplicas: 20`) and configured billing anomaly alarms in AWS Budgets.

---

#### Scenario 27: Overengineered Architecture Crushing Team Productivity
- **Symptoms:** A simple 500-customer churn model took 9 months to build; 4 senior engineers were fully occupied managing Kafka clusters, Spark streaming, and Kubernetes instead of shipping models.
- **Root Cause:** Overengineering. The team attempted to build a "Netflix-scale" distributed streaming architecture for a business problem that required a simple weekly SQL script.
- **Diagnostic Process:** Audited compute utilization: Kafka was processing 2 messages per minute; Spark clusters were 99.8% idle.
- **Corrective Action:** Deprecated Kafka, Spark, and Kubernetes; replaced with an Airflow DAG executing a vectorized Python script on a single VM.
- **Preventive Design Decision:** Adopted the **Rule of Simplicity**: architectures must be justified by measurable throughput and latency requirements, not technological fashion.

---

#### Scenario 28: Inadequate Unit Test Coverage for Edge Cases
- **Symptoms:** House price prediction service crashed on properties with 0 bedrooms (studio apartments) with `ZeroDivisionError`.
- **Root Cause:** A feature engineer wrote: `sqft_per_bedroom = sqft / bedrooms` without checking for zero bedrooms.
- **Diagnostic Process:** Isolated failed request payload in error logs: `{"bedrooms": 0, "sq_footage": 550}`.
- **Corrective Action:** Updated feature engineering: `sqft / np.maximum(bedrooms, 1)`.
- **Preventive Design Decision:** Created a **Defensive Unit Test Suite** that tests all feature pipelines against adversarial edge cases (zeros, negatives, extreme outliers, empty strings, nulls) before merging code.

---

#### Scenario 29: Missing Operational Ownership Between Data Science and SRE
- **Symptoms:** Production scoring API degraded at 2:00 AM on Saturday. The on-call SRE paged the data scientist, who refused to answer because "models aren't my job after deployment." The SRE had no documentation on how to restart the model.
- **Root Cause:** Lack of a clear **Service Level Agreement (SLA) & Operational Ownership Matrix** (RACI matrix).
- **Diagnostic Process:** Incident retrospective revealed zero runbooks or escalation paths.
- **Corrective Action:** SRE rolled back the container to a known stable image.
- **Preventive Design Decision:** Formulated a formal **Service Handover Checklist**: every model deployed to production must include a written Runbook, health probes, automated rollback scripts, and a designated secondary on-call engineer from the ML team.

---

#### Scenario 30: Unclear Business Success Criteria Masking System Failure
- **Symptoms:** An e-commerce recommendation system increased click-through rate (CTR) by 40%, yet overall company revenue fell by 12%.
- **Root Cause:** Misaligned optimization metric. The model learned to recommend cheap $1.00 phone screen protectors with clickbait images (high CTR) instead of high-margin $800 electronics (high revenue).
- **Diagnostic Process:** Analyzed conversion baskets; found average order value (AOV) plummeted from $145 to $18.
- **Corrective Action:** Reformulated ranking loss function from pure CTR prediction to **Expected Revenue Optimization**: $\text{Score} = P(\text{Click}) \times P(\text{Buy}|\text{Click}) \times \text{Item Margin}$.
- **Preventive Design Decision:** Mandatory executive sign-off ensuring that offline ML loss functions are mathematically tied directly to top-line commercial business KPIs.
"""))

    return cells
