"""part10_exercises_and_solutions.py
Section 31:
- Section 31A: 50 Practical Exercises Organized Across 5 Distinct Skill Levels
- Section 31B: Comprehensive Solutions for All 50 Exercises
"""

def get_cells():
    cells = []

    # Section 31A: Exercises Statements
    cells.append(("markdown", """# SECTION 31 — Practical Exercises: 50 Tasks Across 5 Levels

---

### Level 1: Foundations (Exercises 1–10)
1. **Exercise 1 (Concepts):** Define what a machine learning model is from both a mathematical perspective and an operational deployment perspective.
2. **Exercise 2 (Serialization):** Explain the difference between serialization and deserialization, and name two Python libraries that perform it.
3. **Exercise 3 (Batch vs Real-Time):** List three distinct operational differences between batch inference and real-time inference.
4. **Exercise 4 (Pipelines):** Why is saving a raw scikit-learn estimator without its preprocessing pipeline considered an engineering anti-pattern?
5. **Exercise 5 (Reproducibility):** Explain why setting `random_state=42` does not guarantee 100% identical predictions across different operating systems.
6. **Exercise 6 (Unknown Categories):** What error occurs if `OneHotEncoder` encounters an unseen category during inference, and how do you prevent it?
7. **Exercise 7 (Metadata):** List five critical attributes that should be included in a production model metadata JSON document.
8. **Exercise 8 (SemVer):** In Semantic Versioning (`MAJOR.MINOR.PATCH`), describe a scenario that warrants a `MAJOR` version bump for a machine learning model.
9. **Exercise 9 (Security):** Why is loading an untrusted `.pkl` or `.joblib` file a severe security hazard?
10. **Exercise 10 (Imputation):** What failure occurs if an input payload contains missing values when passed directly to a tree-based model that does not handle NaNs?

---

### Level 2: Implementation (Exercises 11–20)
11. **Exercise 11 (Joblib Serialization):** Write a Python snippet that serializes a scikit-learn `Pipeline` object to `artifacts/model.joblib`.
12. **Exercise 12 (Joblib Deserialization):** Write a Python snippet that reloads the model from `artifacts/model.joblib` and prints its class type.
13. **Exercise 13 (Fidelity Assertion):** Write code using `np.testing.assert_allclose` to verify that predictions from an original model and reloaded model are identical within $10^{-7}$ relative tolerance.
14. **Exercise 14 (Metadata Export):** Write a function that accepts model metrics and saves a valid JSON file containing an ISO-8601 UTC timestamp.
15. **Exercise 15 (Input Type Check):** Write a function header that raises a `TypeError` if incoming prediction input is not a pandas DataFrame.
16. **Exercise 16 (Empty Input Guard):** Write a code snippet that validates whether an incoming DataFrame has zero rows and raises an informative `ValueError`.
17. **Exercise 17 (Missing Feature Check):** Given a list `['area', 'bedrooms', 'bathrooms']`, write code that identifies which required columns are missing from `df`.
18. **Exercise 18 (Feature Slicing & Ordering):** Write code to slice and order `df` columns to match an expected list `feature_cols`, ignoring any extra columns.
19. **Exercise 19 (Batch CSV Export):** Write a Python function that loads an input CSV, computes predictions, attaches them as `predicted_target`, and exports to an output CSV.
20. **Exercise 20 (Batch Processing Timer):** Using `time.perf_counter()`, measure and print the records-per-second throughput of a batch inference job.

---

### Level 3: Testing and Monitoring (Exercises 21–30)
21. **Exercise 21 (Output Shape Test):** Write an assertion verifying that the number of predicted rows matches the number of input rows.
22. **Exercise 22 (Finite Value Test):** Write an assertion verifying that predictions contain no `NaN` or `Inf` values.
23. **Exercise 23 (Non-Negative Bound Test):** Write an assertion verifying that predicted prices are strictly positive numbers.
24. **Exercise 24 (Column Order Invariance):** Write a test function verifying that shuffling the column order of an input DataFrame does not alter model predictions.
25. **Exercise 25 (Latency Microbenchmark):** Write a loop that runs single-record inference 100 times and computes the 95th percentile latency in milliseconds.
26. **Exercise 26 (Missing Rate Audit):** Write a function that accepts a DataFrame and returns a dictionary of columns with missing value percentages.
27. **Exercise 27 (KS-Test Drift):** Using `scipy.stats.ks_2samp`, write a function that compares a baseline continuous array and a production array, returning whether $p < 0.05$.
28. **Exercise 28 (PSI Implementation):** Write a Python function that computes the Population Stability Index (PSI) between two 1D NumPy arrays using 10 quantile bins.
29. **Exercise 29 (Regression Audit):** Given vectors `y_true` and `y_pred`, write a function that returns a dictionary containing MAE, RMSE, and $R^2$.
30. **Exercise 30 (Classification Audit):** Given binary vectors `y_true` and `y_pred`, write a function that returns Precision, Recall, and F1-Score.

---

### Level 4: Production Engineering (Exercises 31–40)
31. **Exercise 31 (FastAPI Route):** Write a compact FastAPI endpoint `@app.post('/predict')` that takes a Pydantic schema and returns a predicted float.
32. **Exercise 32 (Pydantic Field Bounds):** Write a Pydantic model for a property feature where `area_sqft` must be between 100 and 15,000.
33. **Exercise 33 (Streamlit Resource Cache):** In Streamlit, why should you use `@st.cache_resource` instead of `@st.cache_data` when loading a machine learning pipeline?
34. **Exercise 34 (Logging Configuration):** Write code configuring Python's standard `logging` module to output ISO timestamps, log levels, and messages.
35. **Exercise 35 (PII Masking):** Write a function that takes a dictionary payload and masks the value of key `"income"` with `"***REDACTED***"`.
36. **Exercise 36 (GitHub Actions):** Write a 5-line GitHub Actions YAML step that checks out code and sets up Python 3.11.
37. **Exercise 37 (Dockerfile Security):** Write the Dockerfile directives to create an unprivileged user `appuser` and switch execution to that user.
38. **Exercise 38 (Quarantine Pattern):** Write a function that processes rows one by one; if a row raises an exception, it appends the row to an `error_log` list rather than crashing.
39. **Exercise 39 (Champion/Challenger Gate):** Write logic that promotes a Challenger model to Champion only if its MAE is at least 2% lower than the Champion's MAE.
40. **Exercise 40 (Automated Rollback):** Write a function that reloads a backup model `baseline_v1.0.joblib` if an active model's test predictions fail an assertion.

---

### Level 5: Advanced Challenges (Exercises 41–50)
41. **Exercise 41 (Training-Serving Skew):** Describe how a mismatch in categorical string capitalization (e.g. `'Urban'` vs `'urban'`) causes silent prediction skew, and how to prevent it.
42. **Exercise 42 (Concept Drift vs Data Drift):** If feature distributions remain identical but target values drop by 30%, is this Data Drift or Concept Drift? What is the corrective action?
43. **Exercise 43 (Delayed Labels):** Explain why credit lending models cannot be monitored for true performance on day 1 of deployment.
44. **Exercise 44 (Selective Labels):** What is survivorship bias in loan approval models, and how does it bias historical training datasets?
45. **Exercise 45 (Cost-Sensitive Thresholds):** In financial fraud, if a False Negative costs \$2,000 and a False Positive costs \$50, should the classification probability threshold be higher or lower than 0.50?
46. **Exercise 46 (Chunked Batch Processing):** Write a code snippet using `pd.read_csv(..., chunksize=10000)` to process a massive 10GB CSV without exhausting RAM.
47. **Exercise 47 (Model Registry Stages):** What are the four standard lifecycle stages in an enterprise Model Registry (e.g., MLflow)?
48. **Exercise 48 (Multi-Stage Docker Builds):** Explain the primary benefit of multi-stage Docker builds for Python ML microservices.
49. **Exercise 49 (Retraining Triggers):** Why is blind scheduled retraining (e.g., every Monday at 2 AM) considered risky in enterprise MLOps?
50. **Exercise 50 (Zero-Downtime Deployment):** Explain the difference between Canary deployment and Blue-Green deployment for real-time model APIs.
"""))

    # Section 31B: Detailed Solutions for all 50 exercises
    cells.append(("markdown", """# SECTION 31B — Comprehensive Solutions for All 50 Exercises

---

### Solutions: Level 1 (Foundations)
- **Solution 1:** Mathematically, a trained model is a function $\\hat{y} = f(X; \\hat{\\theta})$ parameterized by weights learned on historical data. Operationally, it is an immutable, serialized software artifact containing feature transformation graphs, imputation statistics, encoding mappings, and runtime metadata packaged to score live data reliably within an infrastructure service.
- **Solution 2:** Serialization translates an in-memory object hierarchy into a persistent byte stream. Deserialization reconstructs the in-memory object graph from that byte stream. Libraries: `joblib` and standard library `pickle`.
- **Solution 3:** (1) Latency: Batch takes minutes/hours; real-time takes milliseconds. (2) Invocation: Batch is scheduled via cron/Airflow; real-time is triggered synchronously via HTTP/gRPC. (3) Infrastructure: Batch runs on distributed cluster/VM compute; real-time requires auto-scaling, load-balanced container APIs.
- **Solution 4:** Saving only the estimator discards the learned imputation rules, scaling factors, and categorical dictionaries. Live inputs will arrive unscaled and unencoded, crashing the estimator or causing catastrophic training-serving skew.
- **Solution 5:** Different operating systems use different default C math libraries (`glibc` vs `MSVCRT`), distinct hardware SIMD architectures (AVX vs NEON), and differing OpenMP parallel thread schedulers, introducing slight floating-point divergences.
- **Solution 6:** `OneHotEncoder` raises a `ValueError: Found unknown categories` unless instantiated with `handle_unknown='ignore'`. Setting `handle_unknown='ignore'` maps previously unseen categories to an all-zero one-hot vector safely.
- **Solution 7:** (1) Model name and semantic version. (2) UTC creation timestamp. (3) List of exact expected input feature names and data types. (4) Offline evaluation metrics (MAE, $R^2$, AUC). (5) Pinned dependency versions (Python, scikit-learn, NumPy).
- **Solution 8:** A `MAJOR` version bump is required when the input feature contract changes (e.g., adding a mandatory new feature column or deleting an existing one), as this breaks backwards compatibility with existing API callers.
- **Solution 9:** Python `pickle` and `joblib` byte streams can contain the `__reduce__` magic method, which executes arbitrary operating system commands during deserialization, allowing remote code execution attacks.
- **Solution 10:** The model will raise a `ValueError: Input contains NaN`. In production, all features must pass through an imputer (e.g., `SimpleImputer`) before reaching estimators that do not natively support missing values.

---

### Solutions: Level 2 (Implementation)
- **Solution 11:**
  ```python
  import joblib
  joblib.dump(pipeline, "artifacts/model.joblib")
  ```
- **Solution 12:**
  ```python
  import joblib
  model = joblib.load("artifacts/model.joblib")
  print(type(model).__name__)
  ```
- **Solution 13:**
  ```python
  import numpy as np
  np.testing.assert_allclose(orig_preds, reloaded_preds, rtol=1e-7, atol=1e-8)
  ```
- **Solution 14:**
  ```python
  import json
  from datetime import datetime, timezone
  def save_metadata(metrics: dict, path: str):
      payload = {"metrics": metrics, "timestamp_utc": datetime.now(timezone.utc).isoformat()}
      with open(path, "w") as f: json.dump(payload, f, indent=4)
  ```
- **Solution 15:**
  ```python
  def predict(df):
      if not isinstance(df, pd.DataFrame):
          raise TypeError(f"Expected DataFrame, got {type(df).__name__}")
  ```
- **Solution 16:**
  ```python
  if df.empty:
      raise ValueError("Input DataFrame is empty; cannot perform inference.")
  ```
- **Solution 17:**
  ```python
  missing = set(required_cols) - set(df.columns)
  if missing:
      raise ValueError(f"Missing columns: {sorted(list(missing))}")
  ```
- **Solution 18:**
  ```python
  clean_df = df[feature_cols].copy()
  ```
- **Solution 19:**
  ```python
  def batch_predict(in_path, out_path, model, cols):
      df = pd.read_csv(in_path)
      df["predicted_target"] = model.predict(df[cols])
      df.to_csv(out_path, index=False)
  ```
- **Solution 20:**
  ```python
  import time
  t0 = time.perf_counter()
  preds = model.predict(df[cols])
  elapsed = time.perf_counter() - t0
  print(f"Throughput: {len(df) / elapsed:.1f} records/sec")
  ```

---

### Solutions: Level 3 (Testing and Monitoring)
- **Solution 21:** `assert len(preds) == len(df), "Row count mismatch"`
- **Solution 22:** `assert np.all(np.isfinite(preds)), "Predictions contain NaN or Inf"`
- **Solution 23:** `assert np.all(preds > 0), "Predictions contain non-positive values"`
- **Solution 24:**
  ```python
  def test_column_invariance(model, df, cols):
      p1 = model.predict(df[cols])
      p2 = model.predict(df[cols[::-1]][cols])
      np.testing.assert_allclose(p1, p2)
  ```
- **Solution 25:**
  ```python
  lats = []
  for _ in range(100):
      t0 = time.perf_counter(); model.predict(single_row); lats.append((time.perf_counter() - t0) * 1000)
  p95 = np.percentile(lats, 95)
  ```
- **Solution 26:**
  ```python
  def null_audit(df):
      return (df.isna().mean() * 100).to_dict()
  ```
- **Solution 27:**
  ```python
  from scipy import stats
  def check_drift(base, prod):
      stat, p = stats.ks_2samp(base, prod)
      return p < 0.05
  ```
- **Solution 28:** (See complete vectorized `calculate_psi` function implemented in Section 17 of this notebook).
- **Solution 29:**
  ```python
  from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
  import numpy as np
  def reg_metrics(y_true, y_pred):
      return {"mae": mean_absolute_error(y_true, y_pred), "rmse": np.sqrt(mean_squared_error(y_true, y_pred)), "r2": r2_score(y_true, y_pred)}
  ```
- **Solution 30:**
  ```python
  from sklearn.metrics import precision_score, recall_score, f1_score
  def clf_metrics(y_true, y_pred):
      return {"precision": precision_score(y_true, y_pred), "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}
  ```

---

### Solutions: Level 4 (Production Engineering)
- **Solution 31:**
  ```python
  @app.post("/predict")
  def predict(req: HouseRequest):
      df = pd.DataFrame([req.dict()])
      val = pipeline.predict(df)[0]
      return {"prediction": round(float(val), 2)}
  ```
- **Solution 32:**
  ```python
  from pydantic import BaseModel, Field
  class PropModel(BaseModel):
      area_sqft: float = Field(..., gt=100, lt=15000)
  ```
- **Solution 33:** `@st.cache_resource` is designed for global, non-serializable, stateful shared objects (like trained ML pipelines or database connections). `@st.cache_data` is intended for serializable data frames and creates copies, wasting memory.
- **Solution 34:**
  ```python
  import logging
  logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
  ```
- **Solution 35:**
  ```python
  def mask_pii(d):
      return {k: ("***REDACTED***" if k == "income" else v) for k, v in d.items()}
  ```
- **Solution 36:**
  ```yaml
  - uses: actions/checkout@v4
  - uses: actions/setup-python@v5
    with:
      python-version: '3.11'
  ```
- **Solution 37:**
  ```dockerfile
  RUN groupadd -r appgroup && useradd -r -g appgroup appuser
  USER appuser
  ```
- **Solution 38:**
  ```python
  def safe_batch(df, model, cols):
      preds, errors = [], []
      for idx, row in df.iterrows():
          try: preds.append(model.predict(pd.DataFrame([row])[cols])[0])
          except Exception as e: errors.append((idx, str(e))); preds.append(None)
      return preds, errors
  ```
- **Solution 39:**
  ```python
  if (champ_mae - chall_mae) / champ_mae >= 0.02:
      promote(challenger)
  ```
- **Solution 40:**
  ```python
  def rollback_if_failed(test_fn, active_model, backup_path):
      if not test_fn(active_model):
          return joblib.load(backup_path)
      return active_model
  ```

---

### Solutions: Level 5 (Advanced Challenges)
- **Solution 41:** One-hot encoders are case-sensitive. `'Urban'` creates column `location_Urban=1`, while `'urban'` is treated as an unseen category and mapped to all zeros, causing price predictions to drop by \$30,000 silently. Prevention: Wrap categorical columns in a standardizer transformer that executes `.str.strip().str.title()` inside the pipeline.
- **Solution 42:** This is Concept Drift ($P(Y \mid X)$ shifted while $P(X)$ remained constant). Corrective action: Model retraining is required because the mathematical mapping from features to prices has fundamentally changed due to macroeconomic factors.
- **Solution 43:** Credit default is a delayed label; borrowers default over a period of 12 to 36 months. Immediate Day 1 evaluation has zero ground-truth outcomes available, making real-time accuracy calculation mathematically impossible.
- **Solution 44:** In lending, a business only observes loan repayment outcomes for applicants who were approved. Applicants who were rejected are never observed. Training future models strictly on approved applicants introduces severe survivorship bias (censored data).
- **Solution 45:** The decision threshold should be set significantly **lower** than 0.50 (e.g., 0.15 or 0.20). Since missing a fraudster (\$2,000 loss) is 40 times more expensive than investigating a false alarm (\$50 loss), the model must flag transactions even when fraud probability is relatively low to maximize recall.
- **Solution 46:**
  ```python
  for chunk in pd.read_csv("huge_data.csv", chunksize=10000):
      preds = model.predict(chunk[cols])
      chunk["pred"] = preds
      chunk.to_csv("out.csv", mode="a", header=False, index=False)
  ```
- **Solution 47:** (1) Development / Experimental, (2) Staging, (3) Production, (4) Archived.
- **Solution 48:** Multi-stage builds separate the build environment (compilers, wheel build tools) from the final runtime image, reducing container size by 60–80% and removing unnecessary compilers that could be exploited by attackers.
- **Solution 49:** Scheduled retraining blindly fits on whatever data was collected, regardless of whether data was corrupted, upstream schemas changed, or market dynamics shifted. It can overwrite a high-performing Champion with an inferior or corrupted model. Retraining should be triggered by validated drift or performance degradation gates.
- **Solution 50:** **Canary Deployment** routes a small percentage of live traffic (e.g., 5%) to the new model while 95% remains on the current model, allowing safe monitoring. **Blue-Green Deployment** maintains two identical production environments (Blue=Active, Green=Idle/New); once Green passes health audits, the router switches 100% of traffic to Green instantly, with zero downtime and immediate rollback capability.
"""))

    return cells
