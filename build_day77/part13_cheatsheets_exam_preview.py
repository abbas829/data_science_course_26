"""part13_cheatsheets_exam_preview.py
Sections 32 through 35:
- Section 32: Cheat Sheets (15 Reference Tables + Production Readiness Checklist)
- Section 33: Final Mastery Examination (30 Comprehensive Questions & Deep Answer Key)
- Section 34: Self-Assessment Rubric (1-5 Competency Checklist & Reflection Prompts)
- Section 35: Day 78 Preview (Advanced AI and Deep Learning System Architecture)
"""

def get_cells():
    cells = []

    # Section 32: Cheat Sheets
    cells.append(("markdown", """# SECTION 32 — Cheat Sheets & Architecture Reference Tables

### 15 Essential System Design Reference Tables

#### Table 1: End-to-End Machine Learning Lifecycle
| Stage | Primary Responsibility | Critical Artifact Produced | Failure Consequence if Skipped |
|---|---|---|---|
| **1. Business Requirements** | Define problem, scope, and commercial ROI. | Technical PRD & Success Metrics | Solving the wrong problem; zero business adoption. |
| **2. Data Ingestion** | Extract raw data reliably from sources. | Immutable Bronze Raw Storage | Missing data; pipeline silent failures. |
| **3. Data Contracts** | Validate schema types, nulls, and bounds. | Validation Report / Quarantined DLQ | Corrupt records crash or poison downstream models. |
| **4. Feature Engineering**| Extract signals without data leakage. | Serializable Feature Pipeline | Training-serving skew; catastrophic model rot. |
| **5. Model Training** | Fit algorithms on historical partitions. | Candidate Model Estimators | Overfitting; high compute waste. |
| **6. Acceptance Gates** | Audit candidate against champion & baselines. | Formal Model Evaluation Audit | Regressive models deployed to production. |
| **7. Model Serving** | Expose model via batch or REST/gRPC. | In-Memory Singleton Serving Endpoint | High latency timeouts; service crashes. |
| **8. Observability** | Monitor SLIs, latency tail, and data drift. | Prometheus Metrics & PSI Alarms | Silent model decay persisting for months. |
| **9. Continuous Training**| Retrain model upon verified drift. | Automated Retraining Pipeline | Stale models failing under macro regime shifts. |

---

#### Table 2: Business-to-ML Problem Formulation Translation
| Commercial Business Need | Standard ML Formulation | Loss Function / Optimization Target | Ideal Business Metric |
|---|---|---|---|
| **Filter spam / phishing emails** | Binary Classification | Binary Cross-Entropy / Log-Loss | High Precision at 99% (never spam legitimate mail). |
| **Forecast electricity grid load**| Multi-Horizon Time Series | Quantile Loss / Asymmetric Pinball | WAPE / P90 Pinball (prevent blackouts). |
| **Detect payment fraud** | Imbalanced Classification | Cost-Sensitive Weighted Loss | Cost-Weighted Loss ($Total Cost = C_{FP}FP + C_{FN}FN$). |
| **Recommend retail products** | Retrieval + Ranking | ListNet / LambdaMART / Cross-Entropy | NDCG@10, Conversion Rate, Average Order Value. |
| **Estimate property market value**| Tabular Regression | Huber Loss / Mean Absolute Error | Median Absolute Percentage Error (MedAPE), R2. |
| **Group customer personas** | Unsupervised Clustering | K-Means Inertia / Silhouette | Segment Lifetime Value variance and interpretability. |

---

#### Table 3: Functional vs. Non-Functional Requirements
| Requirement Type | Architectural Question | Target Metric Example | Failure Mode Example |
|---|---|---|---|
| **Functional** | What outputs does the system compute? | Prediction payload: `{"price": 845000}` | Model outputs NaN or negative price. |
| **Functional** | What upstream inputs are required? | JSON Schema with 5 required fields | Client sends missing field; schema crashes. |
| **Non-Functional** | How fast must predictions return? | p99 latency $\le 25\text{ ms}$ | Inference takes 800ms; gateway times out. |
| **Non-Functional** | How available must the service be? | Availability $\ge 99.95\%$ | Single VM crashes; service offline for 4 hours. |
| **Non-Functional** | How secure is customer data? | TLS 1.3 in transit; AES-256 at rest | Plaintext PII logged to public logging server. |
| **Non-Functional** | What is the financial cost cap? | Total infrastructure $\le \\$200/\text{month}$ | Auto-scaler provisions 50 GPU nodes ($5,000/mo). |

---

#### Table 4: Batch vs. Streaming vs. Real-Time Inference
| Architectural Dimension | Batch Inference | Streaming Inference | Real-Time Request-Response |
|---|---|---|---|
| **Trigger** | Scheduled Cron / Airflow | Unbounded Message Event (Kafka) | Synchronous HTTP/gRPC Request |
| **Latency** | Hours to Days | 100 ms to Seconds (Near-RT) | Sub-50 Milliseconds |
| **Throughput** | $10^7$ records/hour | $10^5$ events/second | 100 to 10,000 RPS |
| **Cost Profile** | Lowest (Spot compute clusters) | Moderate-High (24/7 streaming nodes)| Moderate-High (Reserved capacity) |
| **State Complexity** | Bounded file partitions | Complex (sliding/tumbling windows) | Stateless (In-memory cache lookups) |
| **Failure Recovery** | Simple re-run of failed batch | Replay Kafka from checkpoint offset| Instant client retry with backoff |

---

#### Table 5: Data Storage Architecture Comparison
| Storage Technology | Storage Modality | Query Latency | Monthly Cost per TB | Primary ML Role |
|---|---|---|---|---|
| **In-Memory (Redis)** | Key-Value / In-Memory | $< 1.5\text{ ms}$ | $800 - $1500 | Online real-time feature store cache. |
| **OLTP (PostgreSQL)** | Row-Oriented SQL | $2 - 10\text{ ms}$ | $150 - $300 | Application transactional user state. |
| **OLAP (Snowflake)** | Columnar SQL | $200\text{ ms} - 5\text{ s}$ | $25 - $40 | Analytical queries; offline feature extraction. |
| **Data Lake (S3/GCS)**| Object Storage (Parquet) | $50\text{ ms} - 2\text{ s}$ | $20 - $25 | Immutable Bronze/Silver lakehouse storage. |
| **Feature Store** | Dual Online/Offline Engine| $< 5\text{ ms}$ / Batch SQL | $35 - $60 | Unified feature definitions & time-travel joins. |

---

#### Table 6: Feature Engineering Architecture
| Signal Type | Transformation Technique | Missing Value Handling | Data Leakage Defense |
|---|---|---|---|
| **Numerical** | StandardScaler / RobustScaler / Log1p | Median Imputer + Missingness Flag | Fit strictly on training partition only. |
| **Categorical** | OneHotEncoder / TargetEncoder | Fill with `'UNKNOWN'` category token | Target encode with cross-validation smoothing. |
| **Temporal** | Cyclical $\sin(2\pi t / T), \cos(2\pi t / T)$| Forward-fill or zero delta | Exclude future dates; time-series split. |
| **Ratios / Crosses**| Domain interaction features ($x_1 / x_2$)| Guard division-by-zero ($\max(x_2, \epsilon)$)| Verify features are available at decision time. |
| **Aggregations** | Rolling 7-day velocity sums | Default to 0 for new entities | Point-in-time join matching event timestamp. |

---

#### Table 7: Model Selection Decision Considerations
| Algorithm Family | Interpretability | Inference Latency | Training Time | Ideal Enterprise Use Case |
|---|---|---|---|---|
| **Ridge / Logistic** | Highest (Linear weights) | Ultra-Fast ($< 0.5\text{ ms}$) | Seconds | Fast baselines; credit underwriting; ad bidding. |
| **Decision Trees** | High (Visual tree rules) | Fast ($< 1\text{ ms}$) | Seconds | Rapid exploratory prototyping; rule extraction. |
| **Random Forests** | Moderate (TreeSHAP) | Moderate ($5 - 15\text{ ms}$) | Minutes | Robust baselines; noisy tabular data. |
| **Gradient Boosting**| Moderate (SHAP values) | Fast ($1 - 5\text{ ms}$) | Minutes | State-of-the-art tabular accuracy; fraud; ranking. |
| **Deep Neural Nets** | Low (Black box) | Moderate ($10 - 50\text{ ms}$) | Hours (GPU) | Multimodal; unstructured images/audio/text. |
| **Transformers/LLMs**| Opaque | Slow ($100 - 2000\text{ ms}$) | Days (GPU cluster) | Document summarization; conversational agents. |

---

#### Table 8: Model Serving Patterns
| Serving Pattern | Implementation Stack | Scalability Mechanism | Key Architectural Risk |
|---|---|---|---|
| **Single VM Microservice** | FastAPI + Gunicorn on Linux VM | Vertical scale-up / Manual restart | Single point of failure; memory exhaustion. |
| **Serverless Containers** | AWS Lambda / Cloud Run | Automatic scale-to-zero / burst | Cold-start latency (1–3 seconds). |
| **Kubernetes (K8s)** | EKS/GKE with Triton / KServe | Horizontal Pod Auto-scaling (HPA) | High cluster maintenance cost and complexity. |
| **Edge Embedded** | ONNX Runtime / CoreML on device | Distributed across client hardware | Constrained RAM; firmware update delays. |

---

#### Table 9: Distributed Systems Terminology for ML
| Concept | Definition | Architectural Importance in ML |
|---|---|---|
| **Stateless Service** | Container retains no local session memory. | Enables instant horizontal auto-scaling and zero-downtime rolling deploys. |
| **Idempotency** | $f(f(x)) = f(x)$; duplicate calls yield identical state. | Prevents double-billing or multiple loan approvals during network retries. |
| **Circuit Breaker** | Trips OPEN when dependency failure rate $> \text{threshold}$.| Prevents cascading thread-pool exhaustion during upstream outages. |
| **Readiness Probe** | Verifies model weights have finished loading into RAM. | Prevents HTTP 502 Bad Gateway errors during container cold starts. |
| **Keep-Alive** | Reuses persistent TCP connections across HTTP requests. | Eliminates 3-way TCP handshake latency overhead on every query. |

---

#### Table 10: Scalability and Performance Profiling
| Performance Metric | How to Measure in Python | Target Optimization Strategy | Production SLO Benchmark |
|---|---|---|---|
| **Single Latency (p50)**| `np.percentile(latencies, 50)` | Eliminate Python object allocation; use C++ ONNX. | $\le 10\text{ ms}$ |
| **Tail Latency (p99)** | `np.percentile(latencies, 99)` | Tune garbage collection; remove blocking locks. | $\le 35\text{ ms}$ |
| **Batch Throughput** | $\text{Records} / \Delta t_{\text{total}}$ | Vectorized SIMD batching (1,000–10,000 rows). | $\ge 15,000\text{ records/sec}$ |
| **Memory Footprint** | `os.path.getsize()`, `tracemalloc` | Prune unused trees; quantize FP32 to INT8. | $\le 500\text{ MB per worker}$ |

---

#### Table 11: Monitoring and Reliability
| Telemetry Signal | Target Monitored | Computation Method | Alerting Threshold |
|---|---|---|---|
| **HTTP Error Rate** | Service reliability | $\text{Count}(5xx) / \text{Total Requests}$ | Alarm if $> 0.5\%$ over 5 minutes. |
| **Inference Latency** | Operational speed | Prometheus histogram (p95 bucket) | Alarm if $\text{p95} > \text{SLO Target}$. |
| **Population Stability**| Feature data drift | $\text{PSI} = \sum (A_b - E_b) \ln(A_b / E_b)$ | Retrain if $\text{PSI} \ge 0.20$. |
| **Prediction Drift** | Model output distribution | Chi-Square / KS-test on output probabilities| Alarm if positive rate shifts $> 20\%$. |
| **Fallback Rate** | System degradation | $\text{Count}(\text{Fallbacks}) / \text{Total}$ | Alarm if $> 0.1\%$ (indicates broken model). |

---

#### Table 12: CI/CD and MLOps Continuous Training
| Pipeline Step | Gate Condition | Action on Failure | Artifact Emitted |
|---|---|---|---|
| **1. Data Contract** | Missingness $< 2\%$; valid schema types | Abort pipeline; alert data eng | Sanitized Bronze Dataset |
| **2. Training** | Clean convergence; loss decreases | Abort training; log traceback | Serialized Candidate Pipeline |
| **3. Acceptance Gate** | Candidate MAE beats Champion by $\ge 3\%$ | Reject candidate; keep champion | Model Evaluation Report |
| **4. Shadow Deploy** | Zero runtime crashes over 48 hours | Reject candidate; page on-call | Telemetry Shadow Log |
| **5. Canary Rollout** | Canary error rate $< 0.5\%$ over 15 mins | Instant rollback to champion | Promoted Model Registry Tag |

---

#### Table 13: Security, Privacy, and Governance
| Security Hazard | Attack Mechanism | Protective Countermeasure | Regulatory Mandate |
|---|---|---|---|
| **Pickle Execution** | Embedded `__reduce__` shellcode in `.pkl` | SHA-256 signatures; use Safetensors/ONNX | SOC 2 / ISO 27001 |
| **Data Poisoning** | Adversarial injection into training pool | Automated outlier & anomaly detection | NIST AI Risk Management |
| **PII Leakage** | Plaintext customer records in stdout logs| Regex/NER Log Sanitization Filter | GDPR / CCPA / HIPAA |
| **Model Inversion** | Probing public API to reconstruct data | API rate limiting; differential privacy | Privacy by Design |
| **Unfair Bias** | Disparate impact across protected groups | Disaggregated demographic parity audit | EU AI Act / EEOC |

---

#### Table 14: Cloud ML Cost Optimization Rules of Thumb
| Architecture Choice | Cost Profile | Trade-off Accepted | When to Deploy |
|---|---|---|---|
| **Ephemeral Spot Batch** | 85% cheaper than 24/7 VMs | Latency is hours, not milliseconds | Nightly risk, churn, valuation scoring. |
| **Serverless Containers** | Pay-per-request; scales to zero | 1–2s cold start on first request | Sporadic, bursty real-time APIs (<100 RPS). |
| **Dedicated CPU VMs** | Predictable monthly cost | Paid during idle night hours | Consistent real-time traffic (100–1,000 RPS). |
| **GPU Acceleration** | 3x–5x more expensive than CPU | Mandatory for deep learning tensor ops | Large-scale LLMs, Vision, DLRM recommenders. |

---

#### Table 15: Architecture Decision Record (ADR) Anatomy
| ADR Section | Required Content | Purpose |
|---|---|---|
| **1. Title & Status** | Unique ID, Descriptive Title, Status (Accepted/Superseded) | Versioning and quick reference. |
| **2. Context** | Business background, constraints, and problem statement | Answers *"Why are we making this decision?"* |
| **3. Decision Drivers** | Latency, budget, team skill sets, throughput | Defines the criteria used to evaluate options. |
| **4. Considered Options** | Detailed list of 2 to 4 viable architectural patterns | Demonstrates thorough technical diligence. |
| **5. Decision & Rationale**| Selected option and explicit technical reasons | Formalizes the architectural commitment. |
| **6. Consequences** | Positive benefits and negative trade-offs accepted | Eliminates organizational amnesia and surprises. |

---

### Production ML System-Readiness Checklist
Before approving any machine learning system for enterprise production deployment, verify all 12 operational gates:

```markdown
[ ] 1. BUSINESS ALIGNMENT: Model optimization loss function is mathematically tied to commercial KPI.
[ ] 2. DATA CONTRACTS: Automated schema validation quarantines corrupt rows before reaching pipelines.
[ ] 3. LEAKAGE PREVENTION: Transformations fitted strictly on training partition; zero lookahead features.
[ ] 4. TEMPORAL VALIDATION: Validation split mirrors production temporal distribution (no random splits on time series).
[ ] 5. SINGLETON LOADING: Model artifact is loaded once in memory at startup, never inside route handlers.
[ ] 6. STRICT SCHEMA CONTRACTS: Pydantic/Protobuf enforces types, ranges, and rejection of malformed payloads.
[ ] 7. CIRCUIT BREAKERS: Remote calls wrapped in circuit breakers with tested, un-silent fallback heuristics.
[ ] 8. TAIL LATENCY SLO: p95 and p99 latency percentiles empirically verified under 2x simulated load.
[ ] 9. STATISTICAL DRIFT RADAR: Automated PSI telemetry monitors incoming features against baseline distributions.
[ ] 10. IMMUTABLE VERSIONING: Artifacts signed with SHA-256 and registered alongside a formal Model Card.
[ ] 11. AUTOMATED ROLLBACK: Zero-downtime traffic switching restores previous stable baseline on anomalies.
[ ] 12. SECURITY & PII AUDIT: Zero plaintext PII in logs; network isolation verified via private VPC subnets.
```
"""))

    # Section 33: Final Mastery Examination
    cells.append(("markdown", """# SECTION 33 — Final Mastery Examination: 30 Questions

Test your end-to-end ML system design capabilities. 

The examination comprises multiple-choice, architectural diagnosis, code analysis, and scenario design questions. Formulate your answers, then consult the detailed Answer Key in Section 33.2.

---

### Examination Questions

#### Question 1 (Multiple Choice)
Why does the paper *"Hidden Technical Debt in Machine Learning Systems"* assert that ML code constitutes only a tiny fraction of a production system?
- A) Modern ML algorithms are simple and do not require many lines of code.
- B) System behavior is an entangled function of code, configuration, and evolving data distributions, requiring massive supporting infrastructure for data validation, feature management, serving, and monitoring.
- C) Most ML systems should be replaced with simple SQL queries.
- D) Cloud providers manage the rest of the software automatically.

#### Question 2 (Scenario Diagnosis)
An online retail scoring service has an SLO of p95 latency $\le 30\text{ ms}$. CloudWatch reports mean latency is 12ms, but customer service reports widespread timeouts. What is the most likely root cause?
- A) The database is completely offline.
- B) A bimodal or heavy-tailed latency distribution where tail requests (p95/p99) take hundreds of milliseconds while fast cached requests skew the mean.
- C) The model is suffering from concept drift.
- D) The client application is using HTTP/2 instead of HTTP/1.1.

#### Question 3 (Mathematical Derivation)
In an automated fraud scoring system, the cost of a False Positive is $C_{FP} = \\$10$ (SMS verification), and the cost of a False Negative is $C_{FN} = \\$190$ (unrecovered chargeback). What is the theoretical Bayes-optimal decision threshold?
- A) 0.500
- B) 0.100
- C) 0.050
- D) 0.025

#### Question 4 (Code Analysis)
Examine this Python snippet:
```python
def predict_endpoint(payload: dict):
    model = joblib.load("production_model.joblib")
    features = extract_features(payload)
    return {"prediction": model.predict([features])[0]}
```
What is the catastrophic architectural defect in this implementation?
- A) It uses a dictionary instead of a tuple.
- B) It calls `joblib.load()` inside the HTTP request handler, triggering disk I/O and memory allocation on every request.
- C) It does not use deep learning.
- D) The return statement returns JSON.

#### Question 5 (Data Architecture)
Why must raw ingested data in the Bronze lakehouse zone be preserved immutably, even if corrupt or duplicate rows exist?
- A) To increase cloud storage billing intentionally.
- B) Because storage is cheap and deleting files takes CPU cycles.
- C) To provide a replayable audit trail, enable pipeline bug fixes, and support historical feature reprocessing.
- D) To satisfy Python syntax requirements.

#### Question 6 (Feature Store Architecture)
What specific form of data leakage is prevented by enforcing "point-in-time correctness" (time travel) in a feature store?
- A) Train-test split leakage.
- B) Lookahead data leakage (future information leaking into historical training observations).
- C) Categorical encoding leakage.
- D) Multicollinearity leakage.

#### Question 7 (Algorithm Selection)
An edge IoT microcontroller with 128 KB of RAM requires real-time anomaly detection in sub-0.5 milliseconds. Which algorithm is most architecturally appropriate?
- A) 100-tree Random Forest with TreeSHAP.
- B) Linear Ridge / Logistic Regression with quantized weights.
- C) Fine-tuned DistilBERT Transformer.
- D) ResNet-50 Convolutional Neural Network.

#### Question 8 (Evaluation Strategy)
Why does evaluating a stock price forecasting model using standard random K-Fold cross-validation yield invalid, deceptively optimistic performance?
- A) Stocks are too volatile for cross-validation.
- B) Random splitting shuffles future dates into the training set, allowing the model to interpolate between past and future data.
- C) Random cross-validation increases model bias.
- D) Scikit-learn does not support financial metrics.

#### Question 9 (Model Serving)
When is Batch Prediction preferred over real-time REST API serving?
- A) When predictions are required interactively in an active web checkout flow.
- B) When predictions can be generated on a scheduled cadence (e.g., overnight) and immediate responses are not required.
- C) When the dataset has zero missing values.
- D) When the model is written in C++ rather than Python.

#### Question 10 (Reliability Engineering)
What is the primary danger of returning a silent default fallback prediction when an ML inference service encounters an internal exception?
- A) The API will return an HTTP 500 status code.
- B) The fallback masks backend outages from monitoring dashboards, leading users to make business decisions on static defaults.
- C) The model weights will be permanently erased.
- D) The client network connection will close immediately.

#### Question 11 (Observability & Monitoring)
If a credit card default model's true labels take 24 months to mature, what is the primary early-warning radar an MLOps team should monitor in production?
- A) Ground-truth ROC-AUC.
- B) Mean Absolute Error on true defaults.
- C) Feature distribution drift (Population Stability Index - PSI) and output prediction drift.
- D) Monthly training compute hours.

#### Question 12 (Drift Interpretation)
A feature drift monitoring job reports that the `applicant_income` feature has a Population Stability Index of $\text{PSI} = 0.28$ relative to the training baseline. What action is required?
- A) Do nothing; $\text{PSI} < 0.50$ is completely normal.
- B) Delete the feature from the database immediately.
- C) Declare severe data drift; trigger an automated alert and initiate the retraining pipeline.
- D) Rollback the database to last year's backup.

#### Question 13 (Distributed Systems)
Why must requests to an automated financial risk scoring endpoint include a unique `Idempotency-Key` header?
- A) To authenticate the user password.
- B) To ensure that repeated requests caused by network retries do not execute duplicate irreversible business actions.
- C) To compress the JSON payload.
- D) To speed up Python execution time.

#### Question 14 (Fault Tolerance)
In a Circuit Breaker pattern, what occurs when the circuit transitions to the OPEN state?
- A) All traffic is routed directly to the database.
- B) Requests fail immediately or route to a fallback heuristic without waiting for network timeouts.
- C) The server shuts down permanently.
- D) The model initiates an automatic retraining run.

#### Question 15 (Scalability)
Why does batched vectorized inference achieve significantly higher throughput (records/sec) than iterative single-record scoring?
- A) Batching bypasses model weights.
- B) Batching leverages CPU SIMD vectorization and eliminates repetitive function-call overhead.
- C) Python processes lists faster than NumPy arrays.
- D) Batching runs only on Sundays.

#### Question 16 (Security)
Why is deploying an untrusted `.pkl` model file downloaded from an unverified public URL a severe security risk?
- A) Pickle files are uncompressed and waste bandwidth.
- B) Pickle deserialization can execute arbitrary malicious shellcode via Python's `__reduce__` mechanism.
- C) Pickle files only run on Windows machines.
- D) Pickle files cannot store neural network weights.

#### Question 17 (Governance)
What is the purpose of a formal Model Card in enterprise machine learning systems?
- A) To market the software to consumer buyers.
- B) To document intended use, out-of-scope boundaries, training data provenance, subgroup performance, and ethical limitations for auditing.
- C) To store the binary weights of the model.
- D) To replace automated unit testing.

#### Question 18 (CI/CD Gates)
During an automated Continuous Training (CT) pipeline run, a candidate model achieves a 0.5% improvement in validation MAE, but its p95 latency is 45ms (SLO budget is $\le 20\text{ ms}$). What should the Model Acceptance Gate do?
- A) Promote the candidate because accuracy improved.
- B) Reject the candidate because it violated the non-functional latency SLO budget.
- C) Delete the production champion model.
- D) Shut down the Kubernetes cluster.

#### Question 19 (Recommender Systems)
Why do high-scale recommendation platforms (e.g., YouTube, Netflix) employ a two-stage funnel (Retrieval followed by Ranking)?
- A) Deep neural networks cannot rank items.
- B) Scoring millions of catalog items with a complex model in 30ms is computationally impossible; retrieval prunes millions to hundreds in $<5\text{ms}$.
- C) Two models are always cheaper than one model.
- D) Vector databases do not support cosine similarity.

#### Question 20 (Demand Forecasting)
In retail demand forecasting, if the financial penalty of a stockout is $5\times$ higher than the cost of excess inventory spoilage, what loss function should be optimized?
- A) Mean Squared Error (MSE).
- B) Mean Absolute Percentage Error (MAPE).
- C) Quantile Pinball Loss at an upper quantile (e.g., $\alpha = 0.83$).
- D) Binary Cross-Entropy.

#### Question 21 (Short Answer)
Explain the difference between Covariate Shift and Concept Drift.

#### Question 22 (Short Answer)
What is Training-Serving Skew, and how does using an atomic scikit-learn `Pipeline` eliminate it?

#### Question 23 (Short Answer)
Define an Error Budget and explain how it prevents engineering burnout while maintaining system availability.

#### Question 24 (Short Answer)
Why is Mean Absolute Percentage Error (MAPE) mathematically problematic when evaluating datasets with zero or near-zero target values?

#### Question 25 (Short Answer)
What is the role of an in-memory LRU cache in a multi-tenant model serving platform hosting 500 distinct client models?

#### Question 26 (Scenario Design)
A bank is deploying an automated loan origination model. Under fair lending laws, the bank must provide an "adverse action notice" listing the top three reasons whenever an applicant is rejected. How must this requirement influence your model selection architecture?

#### Question 27 (Scenario Design)
Design a graceful degradation strategy for a real-time e-commerce recommendation widget when the vector database (ANN index) experiences a network partition.

#### Question 28 (Scenario Design)
Explain why an e-commerce ranking model trained to maximize Click-Through Rate (CTR) can inadvertently cannibalize gross company revenue, and how to reformulate the optimization target.

#### Question 29 (Debugging)
A deployed churn prediction model throws `ZeroDivisionError` on 0.2% of production requests. Trace the probable feature engineering root cause and describe the defensive code fix.

#### Question 30 (Architecture Selection)
Compare the operational complexity and cost of deploying an ML model on AWS Lambda (Serverless) vs. Amazon EKS (Kubernetes) for a workload processing 5,000 requests per day.
"""))

    # Section 33 Answer Key
    cells.append(("markdown", """---

### 33.2 Comprehensive Examination Answer Key & Rationale

```
====================================================================================================
FINAL EXAMINATION ANSWER KEY & PEDAGOGICAL RATIONALE
====================================================================================================
```

#### Answer 1: Correct: B
- **Rationale:** Sculley et al. proved that code is only ~5% of an ML system. The core challenge is managing the vast technical debt of data pipelines, configuration, schema enforcement, training-serving consistency, and drift monitoring.
- *Why A, C, D fail:* ML algorithms are mathematically complex; SQL cannot solve perceptual/predictive tasks; cloud providers do not automate business logic.

#### Answer 2: Correct: B
- **Rationale:** Mean latency conceals heavy tail percentiles. A small fraction of slow requests (cache misses, GC pauses) ruins user experience while the mean appears healthy.
- *Why A, C, D fail:* If the DB were offline, mean latency would be huge and error rate 100%; concept drift affects predictive accuracy, not network latency; HTTP/2 is faster than HTTP/1.1.

#### Answer 3: Correct: C
- **Rationale:** $p^* = \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{10}{10 + 190} = \frac{10}{200} = 0.050$.
- *Why A, B, D fail:* Naive 0.50 ignores asymmetric costs; 0.10 and 0.025 are arithmetic errors.

#### Answer 4: Correct: B
- **Rationale:** Loading the model artifact from disk on every HTTP request creates massive disk I/O, allocates megabytes of memory, and causes latency to skyrocket under concurrent load. The model must be loaded once at server startup as a singleton.
- *Why A, C, D fail:* Dictionaries are standard JSON payloads; deep learning is not mandatory; returning JSON is standard practice.

#### Answer 5: Correct: C
- **Rationale:** Raw Bronze data must be preserved immutably so that pipeline bugs can be backfilled, audit compliance is satisfied, and historical features can be recomputed.
- *Why A, B, D fail:* Cost is minimized, not maximized; storage is cheap but preservation is about auditability; Python does not require raw CSV storage.

#### Answer 6: Correct: B
- **Rationale:** Point-in-time correctness ("time travel") ensures that features retrieved for an entity reflect the exact state strictly at or before the historical event timestamp, preventing future lookahead data leakage.
- *Why A, C, D fail:* It does not relate to split syntax, one-hot encoding, or feature correlation.

#### Answer 7: Correct: B
- **Rationale:** Linear models with quantized weights require minimal RAM (< 5 KB) and execute via simple vector dot products ($w^T x + b$) in microseconds.
- *Why A, C, D fail:* Random forests require megabytes; Transformers and ResNets require megabytes/gigabytes and deep tensor runtimes.

#### Answer 8: Correct: B
- **Rationale:** Shuffling time-series data allows the model to interpolate between past and future dates (e.g., seeing prices on Monday and Wednesday to predict Tuesday), yielding deceptively high $R^2$ that collapses in production.
- *Why A, C, D fail:* Time-series splits work well; random splits decrease training bias artificially; scikit-learn supports regression metrics.

#### Answer 9: Correct: B
- **Rationale:** Batch prediction processes large groups of records offline on scheduled cadences, maximizing hardware utilization and cutting compute costs by 85%.
- *Why A, C, D fail:* Real-time checkout requires synchronous APIs; missing values can occur in both; language choice does not dictate serving pattern.

#### Answer 10: Correct: B
- **Rationale:** Silent fallbacks return HTTP 200 OK with default numbers, hiding severe system outages from monitoring dashboards while business operations degrade on dummy values.
- *Why A, C, D fail:* Silent fallbacks explicitly return 200 OK, not 500; weights are not erased; connection remains open.

#### Answer 11: Correct: C
- **Rationale:** When ground-truth labels take months/years to arrive, engineers cannot compute live accuracy metrics. Monitoring input feature drift (PSI) and prediction distributions serves as the primary early-warning radar.
- *Why A, B, D fail:* True labels do not exist yet, making ROC-AUC and MAE impossible to compute; compute hours do not reflect model accuracy.

#### Answer 12: Correct: C
- **Rationale:** $\text{PSI} \ge 0.20$ indicates significant statistical distribution shift, requiring immediate alerts and triggering automated retraining workflows.
- *Why A, B, D fail:* $\text{PSI} \ge 0.20$ is actionable drift; deleting the column breaks the pipeline; rolling back the DB does not fix applicant distribution changes.

#### Answer 13: Correct: B
- **Rationale:** Network timeouts can occur after the server processes a transaction. Idempotency keys allow the client to retry safely, receiving the cached result without executing duplicate irreversible billing actions.
- *Why A, C, D fail:* It is not an auth password; it does not compress payloads; it does not speed up Python execution.

#### Answer 14: Correct: B
- **Rationale:** When an upstream dependency fails repeatedly, the circuit trips OPEN to fail fast or route to a fallback heuristic without waiting for network timeouts, preventing cascading failures.
- *Why A, C, D fail:* Routing to a failing DB worsens the outage; server stays running; retraining is not triggered by network blips.

#### Answer 15: Correct: B
- **Rationale:** Batched inference groups memory contiguously, enabling CPU SIMD (AVX-512) vector instructions to score multiple rows per clock cycle while eliminating function-call overhead.
- *Why A, C, D fail:* Weights are evaluated; NumPy arrays are faster than lists; batching runs on any day.

#### Answer 16: Correct: B
- **Rationale:** Python's pickle format is Turing-complete bytecode. Deserializing unverified pickle files allows attackers to execute arbitrary shell commands via the `__reduce__` hook.
- *Why A, C, D fail:* Bandwidth is irrelevant; pickle is cross-platform; pickle can store any Python object.

#### Answer 17: Correct: B
- **Rationale:** Model Cards provide standardized documentation of intended domain, out-of-scope risks, data provenance, demographic fairness, and operational limits for regulatory governance.
- *Why A, C, D fail:* It is not marketing collateral; it is a text document, not a binary weight store; it complements unit tests.

#### Answer 18: Correct: B
- **Rationale:** Production acceptance gates must enforce both functional and non-functional requirements. Violating the latency budget will cause downstream gateway timeouts and system outages.
- *Why A, C, D fail:* Accuracy cannot override latency SLOs; deleting the champion causes an outage; shutting down the cluster is extreme.

#### Answer 19: Correct: B
- **Rationale:** Evaluating 50M items with a heavy model for every query takes seconds and violates latency budgets. Retrieval prunes 50M items to 500 in $<5\text{ms}$ using ANN vector search; ranking then scores the 500 items accurately.
- *Why A, C, D fail:* Neural nets excel at ranking; two models consume compute but enable feasibility; vector DBs natively support cosine similarity.

#### Answer 20: Correct: C
- **Rationale:** When stockouts cost $5x$ more than inventory spoilage, symmetric MSE penalizes under-forecasting insufficiently. Quantile Loss at $\alpha = 0.83$ directly minimizes total commercial financial loss.
- *Why A, B, D fail:* MSE assumes symmetric costs; MAPE fails on zero demand; cross-entropy is for classification.

#### Answer 21 (Short Answer Rationale)
- **Covariate Shift:** $P(X)$ changes while $P(Y|X)$ remains constant (e.g., applicants become wealthier, but the credit risk relationship is unchanged).
- **Concept Drift:** $P(Y|X)$ changes while $P(X)$ is constant (e.g., an interest rate hike causes identical-income applicants to default at higher rates).

#### Answer 22 (Short Answer Rationale)
- **Training-Serving Skew:** Discrepancies between feature computation during offline training and online inference.
- An atomic scikit-learn `Pipeline` encapsulates all preprocessing, imputers, scalers, and estimators in a single artifact, guaranteeing identical mathematical transformations in both environments.

#### Answer 23 (Short Answer Rationale)
- **Error Budget:** The allowable room for failure ($1.0 - \text{SLO}$). For a 99.9% SLO, the budget is 0.1% downtime (43.2 mins/month).
- If the budget is healthy, teams deploy new features rapidly; if the budget is exhausted, deployments freeze and focus shifts to reliability engineering.

#### Answer 24 (Short Answer Rationale)
- Formula: $\text{MAPE} = \frac{1}{N}\sum |\frac{y_i - \hat{y}_i}{y_i}|$.
- If actual demand $y_i = 0$, division by zero causes infinite or undefined values. For small $y_i \approx 0.1$, minor errors produce astronomical percentage penalties.

#### Answer 25 (Short Answer Rationale)
- Caches frequently queried models for high-traffic tenants in memory, while evicting dormant models to object storage (S3) when RAM thresholds are reached, bounding total cluster memory footprint.

#### Answer 26 (Scenario Design Rationale)
- Disqualifies opaque deep neural networks unless paired with certified post-hoc explainers. Favors **Generalized Additive Models (GAMs / Explainable Boosting Machines)** or regularized linear models where feature contributions are direct, monotonic, and legally defensible.

#### Answer 27 (Scenario Design Rationale)
- Trip the circuit breaker; fall back instantly to a precomputed **Popularity / Best-Sellers Cache** stored in local Redis, ensuring recommendation rails render in $< 5\text{ ms}$ with metadata `"degraded_fallback": true`.

#### Answer 28 (Scenario Design Rationale)
- Optimizing pure CTR causes models to recommend cheap $1 clickbait items that users click but generate negligible revenue. Reformulate target as **Expected Revenue Optimization**: $\text{Score} = P(\text{Click}) \times P(\text{Purchase}|\text{Click}) \times \text{Item Margin}$.

#### Answer 29 (Debugging Rationale)
- Root cause: Division by zero in interaction feature: `sqft / bedrooms` on studio apartments ($0$ bedrooms).
- Defensive code fix: `sqft / np.maximum(bedrooms, 1)`.

#### Answer 30 (Architecture Selection Rationale)
- For 5,000 requests/day (~0.06 RPS):
  - **AWS Lambda (Serverless):** Cost is practically **$0/month** (falls within free tier); zero servers or Kubernetes clusters to manage; instant deployment.
  - **Amazon EKS (Kubernetes):** Costs $\approx \\$75/month$ base cluster management fee plus EC2 node fees ($\ge \\$120/mo$), requiring complex networking, ingress, and DevOps maintenance. Lambda is the overwhelmingly superior choice.
```
"""))

    # Section 34: Self-Assessment
    cells.append(("markdown", """# SECTION 34 — Student Self-Assessment & Competency Rubric

Evaluate your practical mastery of End-to-End Machine Learning System Design across 15 core architectural competencies.

Rate your confidence on a scale of **1 to 5**:
- **1 — Novice:** Theoretical awareness; cannot design or implement independently.
- **2 — Advanced Beginner:** Can follow templates; requires guidance on trade-offs.
- **3 — Competent:** Can implement standard architectures; understands latency and cost trade-offs.
- **4 — Proficient:** Can architect resilient, distributed ML systems and debug complex production failures.
- **5 — Master / Principal:** Can lead enterprise architecture reviews, author ADRs, optimize TCO, and design mission-critical AI platforms from scratch.

---

### Competency Rating Table

| # | Core Architectural Competency | Rating (1–5) | Key Verification Milestone |
|---|---|:---:|---|
| 1 | **Business-to-ML Translation** | [ ] | Formulated crisp ML tasks and loss functions from ambiguous business goals. |
| 2 | **ML Necessity Evaluation** | [ ] | Applied 7-question framework to reject ML when rule-based logic suffices. |
| 3 | **Requirements Engineering** | [ ] | Defined formal SLAs, SLOs, SLIs, and calculated tail latency percentiles ($p95/p99$). |
| 4 | **Data Ingestion & Contracts** | [ ] | Implemented automated data validation, checksumming, and quarantine dead-letter queues. |
| 5 | **Storage Architecture** | [ ] | Differentiated OLTP, OLAP, Lakehouse, and evaluated ETL vs. ELT trade-offs. |
| 6 | **Feature Engineering Architecture** | [ ] | Built leakage-safe `ColumnTransformer` pipelines resilient to unseen categories and nulls. |
| 7 | **Point-in-Time Correctness** | [ ] | Designed time-travel joins preventing lookahead leakage in event-based training. |
| 8 | **Validation Strategy Design** | [ ] | Selected appropriate splits (Temporal, GroupKFold, Stratified) matching production reality. |
| 9 | **Algorithm Trade-Off Analysis** | [ ] | Evaluated bias-variance, inference latency, memory, and interpretability across 12 model families. |
| 10| **Serving Architecture Selection** | [ ] | Chosen optimal serving runtimes (Batch, REST API, Streaming, Edge, Serverless). |
| 11| **Distributed Systems Fundamentals** | [ ] | Applied statelessness, idempotency keys, exponential backoff, and circuit breakers. |
| 12| **Observability & Drift Telemetry** | [ ] | Computed Population Stability Index (PSI) and designed early-warning radar for delayed labels. |
| 13| **Continuous Training & CI/CD** | [ ] | Constructed automated training DAGs with strict acceptance gates and canary rollouts. |
| 14| **Security & Ethical Governance** | [ ] | Identified serialization vulnerabilities, redacted PII, and authored comprehensive Model Cards. |
| 15| **Cost Optimization & ADRs** | [ ] | Estimated cloud TCO across serving paradigms and authored formal Architecture Decision Records. |

---

### Reflective Self-Examination Prompts
1. *In which architectural domain do you feel strongest (e.g., feature pipelines, serving APIs, or drift monitoring)?*
2. *Which failure mode in the Debugging Laboratory (Section 28) was most surprising or counter-intuitive to your prior intuition?*
3. *If tasked with reducing the cloud infrastructure bill of an existing ML system by 50% tomorrow, what three architectural levers would you investigate first?*
"""))

    # Section 35: Day 78 Preview
    cells.append(("markdown", """# SECTION 35 — Day 78 Curriculum Preview

### Week 12, Day 78 — Advanced AI and Deep Learning System Architecture
#### Neural Network Deployment, GPU Inference Engines, Model Optimization, Transfer Learning, and Scalable AI Applications

---

### The Evolution from Classical ML to Modern Deep Learning Systems
In Day 77, we mastered the architectural foundations of machine learning system design, focusing on tabular pipelines, feature stores, GBDTs, and distributed microservices.

In **Day 78**, we transition from classical machine learning systems to the architectural demands of **Modern Deep Learning and Scalable AI Applications**. Deep learning workloads shatter traditional CPU assumptions, requiring specialized hardware acceleration, memory tensor management, and novel serving paradigms.

```
+----------------------------------------------------------------------------------------------------+
|                                    DAY 78 CURRICULUM ROADMAP                                       |
|                                                                                                    |
| [1. Deep Learning Serving Runtimes]   ---> Triton Inference Server, TorchServe, vLLM, TensorRT.    |
| [2. Hardware Acceleration]            ---> GPU architectures, CUDA streams, VRAM memory profiling. |
| [3. Model Compression & Optimization] ---> Post-Training Quantization (INT8/FP8), Pruning, Distill.|
| [4. High-Throughput Tensor Batching]  ---> Dynamic batching, continuous batching, memory arenas.   |
| [5. Distributed Fine-Tuning & Scale]  ---> Data Parallelism (DDP), ZeRO memory stages, LoRA/PEFT.  |
| [6. Scalable Multimodal AI Systems]   ---> Vision-Language architectures, embedding search caches.  |
+----------------------------------------------------------------------------------------------------+
```

Prepare your development environment for high-performance deep learning systems engineering as we embark on Week 12!
"""))

    return cells
