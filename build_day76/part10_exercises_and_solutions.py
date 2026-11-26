"""part10_exercises_and_solutions.py
Section 28:
- Section 28A: 50 Practical Exercises Organized Across 5 Skill Levels
- Section 28B: Comprehensive Solutions for All 50 Exercises
"""

def get_cells():
    cells = []

    # Section 28A: Exercise Statements
    cells.append(("markdown", r"""# SECTION 28A — Practical Exercises: 50 Tasks Across 5 Levels

---

### Level 1: Fundamentals (Exercises 1–10)
1. **Exercise 1 (Concepts):** What is the core distinction between DevOps and MLOps?
2. **Exercise 2 (CT Loop):** Define Continuous Training (CT) and contrast it with traditional software Continuous Delivery (CD).
3. **Exercise 3 (Data Contracts):** What four components must be specified in a formal enterprise Data Contract?
4. **Exercise 4 (Drift Taxonomies):** Distinguish between Covariate Shift (Data Drift) and Concept Drift mathematically.
5. **Exercise 5 (Label Drift):** Define Label Drift and provide an example in financial credit lending.
6. **Exercise 6 (Prediction Drift):** Why does an increase in average model predictions not automatically indicate model failure?
7. **Exercise 7 (Acceptance Gates):** Why is achieving an $R^2$ of 0.90 insufficient proof that a model is safe to deploy?
8. **Exercise 8 (PSI Concept):** In the Population Stability Index (PSI), what do values of 0.05, 0.18, and 0.32 indicate?
9. **Exercise 9 (Model Registry):** Name the four standard lifecycle stages in an enterprise Model Registry.
10. **Exercise 10 (Governance):** What is a Model Card, and why is it legally required under the EU Artificial Intelligence Act?

---

### Level 2: Data and Model Validation (Exercises 11–20)
11. **Exercise 11 (Column Audit):** Write a Python function that raises a `ValueError` if any column in `['area_sqft', 'bedrooms']` is missing from `df`.
12. **Exercise 12 (Null Rate Audit):** Write a function that returns `False` if any column has a missing-value rate exceeding 4.0%.
13. **Exercise 13 (Range Firewall):** Write a snippet that identifies all rows where `age_years < 0` or `age_years > 120`.
14. **Exercise 14 (Categorical Domain Audit):** Given allowed locations `['Urban', 'Suburban', 'Rural']`, write code to detect novel unseen categories.
15. **Exercise 15 (Duplicate Check):** Write code to count duplicate rows in `df` and drop them while logging a warning.
16. **Exercise 16 (Unit Mismatch Check):** How does an explicit minimum boundary check (`area_sqft >= 300`) prevent square-meter unit errors?
17. **Exercise 17 (Baseline Comparison):** Write a function comparing candidate MAE against dummy median baseline MAE, returning percentage improvement.
18. **Exercise 18 (Invariant Test):** Write an assertion verifying that 100% of generated house price predictions are strictly finite and positive.
19. **Exercise 19 (Validation Report):** Write code compiling data validation results into a JSON-serializable dictionary.
20. **Exercise 20 (Target Validation):** Why should data validation checks also be applied to the target column `price` before retraining?

---

### Level 3: Monitoring and Retraining (Exercises 21–30)
21. **Exercise 21 (Decile Binning):** In PSI calculation, why must bin edges be derived strictly from the reference dataset?
22. **Exercise 22 (Laplace Smoothing):** Why is adding an epsilon ($\epsilon = 10^{-4}$) mandatory when calculating PSI?
23. **Exercise 23 (KS-Test Sensitivity):** Why can a two-sample Kolmogorov-Smirnov test be misleading when evaluated on 200,000 samples?
24. **Exercise 24 (Slice Monitoring):** Write a pandas groupby expression calculating MAE across property `location` slices.
25. **Exercise 25 (Delayed Ground Truth):** In real estate valuation, why can't model accuracy be monitored in real time on day 1 of listing?
26. **Exercise 26 (Retraining Trigger):** Write a decision rule that triggers retraining only if MAE degrades by > 15% AND labeled $N \ge 300$.
27. **Exercise 27 (Investigate State):** Under what telemetry conditions should an MLOps system recommend `INVESTIGATE` rather than retraining?
28. **Exercise 28 (Reject Data State):** Why should an automated retraining pipeline abort immediately if input data validation fails?
29. **Exercise 29 (Survivor Bias in Retraining):** Explain how retraining exclusively on approved loan applicants creates a negative feedback loop.
30. **Exercise 30 (Prediction Distribution Audit):** Write code comparing the 50th and 90th percentiles of reference vs production predictions.

---

### Level 4: Automation and Governance (Exercises 31–40)
31. **Exercise 31 (DAG Idempotency):** Explain the principle of task idempotency in Airflow or Prefect data pipelines.
32. **Exercise 32 (SHA-256 Checksum):** Write a Python snippet calculating the SHA-256 digest of `artifacts/pipeline.joblib`.
33. **Exercise 33 (Artifact Verification):** Write a function that audits a file on disk against its registry checksum before loading.
34. **Exercise 34 (Promotion Security Guard):** Implement logic in a model registry preventing any model in stage `Rejected` from being promoted.
35. **Exercise 35 (Emergency Rollback Handler):** Write a function that updates registry state to restore the most recent `Archived` version to `Production`.
36. **Exercise 36 (GitHub Actions CI):** Write a 6-line GitHub Actions YAML step that checks out code and runs pytest.
37. **Exercise 37 (Structured Logging):** Write code configuring a Python logger to output UTC timestamps and module names.
38. **Exercise 38 (PII Sanitization):** Write a function that redacts keys `['ssn', 'tax_id']` from dictionary logs.
39. **Exercise 39 (Latency SLA Gate):** Write an acceptance gate check verifying that 500 test records score in under 200 milliseconds.
40. **Exercise 40 (Metadata Lineage):** Why must model metadata record the training dataset's SHA-256 hash?

---

### Level 5: Advanced Design (Exercises 41–50)
41. **Exercise 41 (Canary vs Blue-Green):** Compare Canary deployment and Blue-Green deployment in terms of cost and risk.
42. **Exercise 42 (Shadow Serving):** What is the primary limitation of Shadow deployment for validating model UX?
43. **Exercise 43 (Alert Fatigue Defense):** How do you configure drift alert hysteresis to prevent hundreds of daily false alarms?
44. **Exercise 44 (Feature Store Skew):** How does an online/offline Feature Store (e.g. Feast) guarantee training-serving consistency?
45. **Exercise 45 (Cost-Sensitive Thresholds):** In fraud risk, if missing a fraudster costs \$5,000 and a false alarm costs \$50, how should the classification threshold be set?
46. **Exercise 46 (Chunked Batch Ingestion):** Write a snippet using `pd.read_csv(..., chunksize=25000)` to prevent out-of-memory crashes.
47. **Exercise 47 (Incident Response Triage):** List the first three actions an on-call MLOps engineer must take upon receiving a critical drift alert.
48. **Exercise 48 (EU AI Act Compliance):** Which tier of the EU AI Act governs biometric identification and credit scoring, and what does it mandate?
49. **Exercise 49 (Model Retirement Protocol):** When should an obsolete model version be deleted rather than kept in `Archived` status?
50. **Exercise 50 (Closed-Loop Retraining Policy):** Outline a complete 5-step automated policy governing retraining from drift alert to canary deployment.
"""))

    # Section 28B: Detailed Solutions
    cells.append(("markdown", r"""# SECTION 28B — Comprehensive Solutions for All 50 Exercises

---

### Solutions: Level 1 (Fundamentals)
- **Solution 1:** DevOps automates the lifecycle of deterministic Code and Configuration. MLOps automates the tripartite lifecycle of Code, Data, and probabilistic Model Artifacts, accounting for real-world distribution shifts.
- **Solution 2:** Continuous Delivery (CD) automates the packaging and deployment of application code. Continuous Training (CT) automates the retraining, re-evaluation, and validation of machine learning models on newly accumulated data streams.
- **Solution 3:** (1) Explicit column names and types, (2) Physical units of measurement, (3) Acceptable numerical ranges and categorical levels, (4) Missingness limits and schema evolution policies.
- **Solution 4:** Covariate Shift (Data Drift): $P(X)$ changes while $P(Y \mid X)$ is invariant. Concept Drift: $P(Y \mid X)$ changes over time regardless of whether $P(X)$ shifted.
- **Solution 5:** Label Drift: $P(Y)$ changes over time. Example: In an economic recession, the nationwide rate of loan default surges from 3% to 9% across all demographic categories.
- **Solution 6:** Prediction drift can occur legitimately when the input population shifts. If a real estate platform lists larger homes in wealthier suburbs, higher valuations accurately reflect the underlying data.
- **Solution 7:** High $R^2$ only proves statistical fit on a specific dataset. It does not verify inference latency SLAs, memory footprints, vulnerability to malformed inputs, numerical invariants, or fairness across protected slices.
- **Solution 8:** $\text{PSI} = 0.05$: Stable (no shift). $\text{PSI} = 0.18$: Moderate shift (warrants monitoring and investigation). $\text{PSI} = 0.32$: Significant drift (requires operational action or retraining).
- **Solution 9:** (1) `Candidate`, (2) `Approved`, (3) `Production` (Champion), (4) `Archived`.
- **Solution 10:** A Model Card is an auditable technical document detailing model architecture, intended domain uses, out-of-scope uses, validation performance, subgroup fairness metrics, and known limitations. It is required under high-risk AI provisions of the EU AI Act to ensure transparency and accountability.

---

### Solutions: Level 2 (Data and Model Validation)
- **Solution 11:**
  ```python
  def check_cols(df, req=['area_sqft', 'bedrooms']):
      missing = set(req) - set(df.columns)
      if missing: raise ValueError(f"Missing required columns: {sorted(list(missing))}")
  ```
- **Solution 12:**
  ```python
  def check_nulls(df, max_pct=0.04):
      return bool((df.isna().mean() <= max_pct).all())
  ```
- **Solution 13:**
  ```python
  invalid_age_rows = df[(df['age_years'] < 0) | (df['age_years'] > 120)]
  ```
- **Solution 14:**
  ```python
  allowed = {'Urban', 'Suburban', 'Rural'}
  unseen = set(df['location'].dropna().unique()) - allowed
  ```
- **Solution 15:**
  ```python
  dupe_count = df.duplicated().sum()
  if dupe_count > 0:
      print(f"WARNING: Dropping {dupe_count} duplicate records.")
      df = df.drop_duplicates()
  ```
- **Solution 16:** An apartment sent in square meters (e.g. 150 sqm) will arrive as `150.0`. Since residential living spaces in square feet rarely drop below 300 sqft, the rule `area_sqft >= 300` flags the entry immediately.
- **Solution 17:**
  ```python
  def eval_improvement(cand_mae, base_mae):
      return ((base_mae - cand_mae) / base_mae) * 100.0
  ```
- **Solution 18:**
  ```python
  assert np.all(np.isfinite(preds)) and np.all(preds > 0), "Invalid predictions detected"
  ```
- **Solution 19:**
  ```python
  report = {"rows": len(df), "nulls": df.isna().sum().to_dict(), "passed": bool(df.isna().mean().max() <= 0.05)}
  ```
- **Solution 20:** If incoming target records contain corrupt entries (e.g., negative prices or \$0 transactions), training on them will distort the loss function and degrade future model accuracy.

---

### Solutions: Level 3 (Monitoring and Retraining)
- **Solution 21:** Quantile bin edges must reflect the expected historical baseline distribution so that production sample counts can be compared against a stable reference standard.
- **Solution 22:** If a bin has zero production samples ($P_i = 0$), evaluating $\ln(P_i / Q_i)$ causes a mathematical domain error ($\ln(0)$ is undefined). Adding $\epsilon$ avoids zero division and undefined logarithms.
- **Solution 23:** On massive sample sizes ($N > 100,000$), statistical hypothesis tests have immense power; they flag trivial differences ($p < 0.0001$) that have zero commercial or practical significance.
- **Solution 24:**
  ```python
  slice_mae = df.groupby('location').apply(lambda g: mean_absolute_error(g['price'], g['pred'])).to_dict()
  ```
- **Solution 25:** Real estate sales take 30 to 90 days between initial listing and municipal deed finalization. True ground-truth transaction prices are physically unavailable on day 1.
- **Solution 26:**
  ```python
  def retrain_trigger(cur_mae, base_mae, n_labeled):
      return (cur_mae - base_mae) / base_mae > 0.15 and n_labeled >= 300
  ```
- **Solution 27:** When feature drift is statistically significant ($\text{PSI} \ge 0.25$), but current model predictive accuracy and residual errors remain healthy and stable.
- **Solution 28:** If training data has schema violations, corrupted numbers, or excessive nulls, retraining will produce a degraded or broken model that risks replacing a healthy production system.
- **Solution 29:** The model only observes repayment outcomes for approved applicants; rejected applicants are never observed. Retraining on this filtered sample reinforces past underwriting policies and magnifies bias.
- **Solution 30:**
  ```python
  p50_ref, p90_ref = np.percentile(preds_ref, [50, 90])
  p50_prod, p90_prod = np.percentile(preds_prod, [50, 90])
  ```

---

### Solutions: Level 4 (Automation and Governance)
- **Solution 31:** Executing an idempotent pipeline task multiple times with identical inputs produces the identical state without creating duplicate database records or conflicting artifacts.
- **Solution 32:**
  ```python
  import hashlib
  sha256 = hashlib.sha256(open("artifacts/pipeline.joblib", "rb").read()).hexdigest()
  ```
- **Solution 33:**
  ```python
  def verify_artifact(path, expected_hash):
      return hashlib.sha256(open(path, "rb").read()).hexdigest() == expected_hash
  ```
- **Solution 34:**
  ```python
  def promote(model_entry):
      if model_entry["stage"] != "Approved":
          raise PermissionError("Only models in 'Approved' stage can be promoted to Production.")
      model_entry["stage"] = "Production"
  ```
- **Solution 35:** Locate the active `Production` model in the registry, change its stage to `Quarantined_Rollback`, and transition the most recent `Archived` version back to `Production`.
- **Solution 36:**
  ```yaml
  - uses: actions/checkout@v4
  - uses: actions/setup-python@v5
    with:
      python-version: '3.11'
  - run: pip install pytest && pytest tests/ -v
  ```
- **Solution 37:**
  ```python
  import logging
  logging.basicConfig(level=logging.INFO, format="[%(asctime)s UTC] [%(name)s]: %(message)s")
  ```
- **Solution 38:**
  ```python
  def sanitize(payload, sensitive=['ssn', 'tax_id']):
      return {k: ("***REDACTED***" if k in sensitive else v) for k, v in payload.items()}
  ```
- **Solution 39:**
  ```python
  t0 = time.perf_counter()
  model.predict(X_test_500)
  assert (time.perf_counter() - t0) * 1000 < 200.0, "Latency SLA violated"
  ```
- **Solution 40:** Recording the dataset hash ensures complete data lineage, allowing engineers and regulatory auditors to verify the exact training records that produced a specific model artifact.

---

### Solutions: Level 5 (Advanced Design)
- **Solution 41:** **Canary:** Routes 2–5% of live traffic to the candidate; low risk, low infrastructure overhead, but requires traffic-splitting routers. **Blue-Green:** Maintains two identical physical environments; enables instant 100% cutover and rollback, but doubles infrastructure hosting costs.
- **Solution 42:** Shadow deployment cannot capture real user feedback, conversion behavior, or downstream interaction effects because candidate predictions are never returned to the user.
- **Solution 43:** (1) Require drift to persist across multiple consecutive evaluation windows before alerting. (2) Require both statistical significance ($p < 0.01$) and practical effect size ($\text{PSI} \ge 0.25$). (3) Group feature alerts into a single unified health report.
- **Solution 44:** An enterprise Feature Store defines feature computation logic once in code. It uses this logic for point-in-time correct historical training data joins and serves identical features with sub-10ms latency from Redis for online APIs.
- **Solution 45:** The classification probability threshold must be set significantly **lower** than 0.50 (e.g., 0.15 or 0.20). Because missing a fraudster is 100 times more costly than investigating a false alarm, the model should flag transactions even at low probability to maximize recall.
- **Solution 46:**
  ```python
  for chunk in pd.read_csv("huge_file.csv", chunksize=25000):
      preds = model.predict(chunk[features])
      chunk["pred"] = preds
      chunk.to_csv("out.csv", mode="a", header=False, index=False)
  ```
- **Solution 47:** (1) Verify whether the drift is causing error-rate spikes or business loss. (2) Check upstream data pipelines for schema changes or sensor bugs. (3) If live performance is degraded, trigger an emergency rollback to the previous stable baseline model.
- **Solution 48:** The **High-Risk AI Systems** tier. It mandates continuous risk management systems, high-quality training data governance, technical documentation, automatic logging of events, human oversight mechanisms, and high robustness.
- **Solution 49:** Models should only be deleted when retention compliance periods (e.g., 7 years for financial audits) expire, or when security vulnerabilities in their underlying serialized libraries cannot be mitigated.
- **Solution 50:**
  1. Automated monitoring detects sustained $\text{PSI} \ge 0.25$ and verified performance decay on delayed ground truth.
  2. CT workflow automatically provisions compute and ingests fresh validated training records.
  3. Preprocessing and candidate estimators are trained with recorded hyperparameters.
  4. Candidate must pass automated acceptance gates (beats Champion MAE on independent validation split, satisfies latency budget, passes invariant assertions).
  5. Candidate is registered as `Approved` and rolled out via Canary deployment (5% traffic initially) with automated rollback monitoring.
"""))

    return cells
