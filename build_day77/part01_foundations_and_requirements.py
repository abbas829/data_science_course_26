"""part01_foundations_and_requirements.py
Sections 1 through 4:
- Course Overview & Learning Objectives
- Section 1: Introduction to ML System Design
- Section 2: Problem Definition and Business Requirements (Cost-Sensitive Evaluation)
- Section 3: Determine Whether Machine Learning Is Necessary
- Section 4: Functional and Non-Functional Requirements (SLAs, SLOs, Tail Latency)
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(("markdown", """# Week 11, Day 77: End-to-End Machine Learning System Design Architecture
## Designing Scalable, Resilient, High-Throughput, Cost-Optimal, and Governed Enterprise AI Platforms

---

### Course Curriculum Navigation
- **Previous Lesson:** [Week 11, Day 76 — Advanced MLOps: Automated Pipelines, Drift Monitoring, and Retraining](file:///d:/data_science_course_26/Week_11_Day_76_Advanced_MLOps_Automated_Pipelines_Drift_Monitoring_Retraining.ipynb)
- **Current Lesson:** Week 11, Day 77 — End-to-End Machine Learning System Design Architecture
- **Next Lesson:** Week 12, Day 78 — Advanced AI and Deep Learning System Architecture: Neural Network Deployment, GPU Inference, and Model Optimization

---

### Executive Overview & Strategic Purpose
Over Days 74 through 76, we explored model interpretability, serialization, containerized deployment, drift monitoring, and automated retraining loops. However, in enterprise environments, **training an accurate model represents less than 10% of the engineering effort required to build a functioning AI product**.

A model running inside an isolated Jupyter notebook does not generate business revenue. To create sustained value, machine learning models must be integrated into resilient, distributed software architectures capable of ingesting streaming or batch data, processing features consistently, serving predictions under strict Service Level Objectives (SLOs), handling node failures gracefully, maintaining audit trails, and operating within tight financial budgets.

This master notebook teaches you the discipline of **Machine Learning System Design**: the end-to-end architectural practice of translating ambiguous business goals into robust, scalable, verifiable, and economically viable software systems.

---

### Key Learning Objectives
By completing this master notebook, you will be able to:
1. Master the principles of end-to-end Machine Learning System Design.
2. Translate complex, ambiguous business problems into well-posed ML formulations.
3. Formulate disciplined decision frameworks to determine when ML is necessary vs. when rule-based systems suffice.
4. Define measurable business KPIs and align them mathematically with model loss functions.
5. Architect robust data-ingestion pipelines handling batch, streaming, and real-time inputs.
6. Design feature engineering systems ensuring point-in-time correctness and eliminating training-serving skew.
7. Construct leakage-safe validation splits matching production temporal and grouped distributions.
8. Evaluate algorithmic trade-offs balancing predictive quality, inference latency, compute cost, and maintainability.
9. Select optimal model-serving paradigms: batch scoring, REST/gRPC APIs, streaming inference, and edge runtimes.
10. Apply distributed systems principles: idempotency, circuit breakers, caching, load balancing, and horizontal scaling.
11. Measure and optimize inference latency, tail latency percentiles (p50, p95, p99), and throughput (RPS).
12. Design fault-tolerant fallback workflows preventing cascading system failures during outages.
13. Implement comprehensive observability capturing infrastructure metrics, data drift, and concept drift.
14. Construct automated CI/CD and Continuous Training (CT) pipelines with strict acceptance gates and safe rollbacks.
15. Enforce enterprise security, privacy preservation (GDPR/CCPA), access controls, and ethical AI governance.
16. Calculate total cost of ownership (TCO) across compute, storage, egress, and operational engineering overhead.
17. Author formal Architecture Decision Records (ADRs) documenting system trade-offs and rationale.
18. Architect end-to-end production designs for Fraud Detection, Recommendation Systems, Demand Forecasting, and Churn Prevention.
19. Build and execute a production-grade house-price prediction system capstone with real computed metrics.
20. Solve 20 architectural design problems, 30 debugging incidents, 50 multi-level exercises, 10 system design challenges, and 50 interview questions.
"""))

    # Section 1
    cells.append(("markdown", """# SECTION 1 — Introduction to ML System Design

### 1.1 What Is Machine Learning System Design?
**Machine Learning System Design** is the holistic engineering discipline of architecting, building, operating, and evolving software systems whose core functionality depends on machine learning models. 

Unlike traditional software engineering—where program logic is authored explicitly by developers through deterministic algorithms—an ML system is **data-driven and probabilistic**. The system behavior is learned inductively from historical data distributions, making the software inherently dynamic, stateful, and subject to continuous environmental change.

As famously documented in Google's landmark paper (*Sculley et al., "Hidden Technical Debt in Machine Learning Systems"*), the actual machine learning code (e.g., fitting an algorithm) accounts for only a tiny fraction of the total codebase in a production ML system. The vast majority of the infrastructure is devoted to data ingestion, schema validation, feature transformation, resource management, telemetry, model serving, and governance.

```
+---------------------------------------------------------------------------------------+
|                                PRODUCTION ML SYSTEM                                  |
|                                                                                       |
|  +--------------------+   +---------------------+   +-------------------------------+ |
|  | Data Collection    |   | Data Verification   |   | Feature Engineering           | |
|  | & Ingestion (20%)  |   | & Contracts (10%)   |   | & Offline/Online Stores (15%) | |
|  +--------------------+   +---------------------+   +-------------------------------+ |
|                                                                                       |
|  +--------------------+   +---------------------+   +-------------------------------+ |
|  | Resource Mgmt      |   | ML CODE             |   | Model Evaluation              | |
|  | & Orchestration    |   | (5%)                |   | & Acceptance Gates (10%)      | |
|  | (10%)              |   | [fit / predict]     |   |                               | |
|  +--------------------+   +---------------------+   +-------------------------------+ |
|                                                                                       |
|  +--------------------+   +---------------------+   +-------------------------------+ |
|  | Serving Infra &    |   | Telemetry, Drift &  |   | Governance, Security          | |
|  | API Gateways (15%) |   | Monitoring (10%)    |   | & Auditing (5%)               | |
|  +--------------------+   +---------------------+   +-------------------------------+ |
+---------------------------------------------------------------------------------------+
```

---

### 1.2 Differentiating the Engineering Disciplines
A common source of failure in technology organizations is the conflation of distinct roles across the AI lifecycle. Let us formally differentiate these disciplines:

| Discipline | Primary Focus | Core Deliverable | Key Tooling |
|---|---|---|---|
| **Data Engineering** | Ingesting, transforming, storing, and organizing massive raw data streams reliably. | Clean data pipelines, schemas, data warehouses, lakehouses, ETL/ELT jobs. | Spark, SQL, Kafka, dbt, Airflow, Snowflake, Iceberg. |
| **ML Model Development** | Mathematical modeling, hypothesis testing, feature extraction, and optimizing loss functions. | High-performing candidate models, evaluation reports, experimentation logs. | NumPy, pandas, scikit-learn, PyTorch, LightGBM, XGBoost. |
| **ML Engineering (MLE)** | Bridging the gap between prototype models and production software systems. | Production-grade pipelines, low-latency inference services, packaging, feature transforms. | Docker, FastAPI, Triton, ONNX, C++, Python, Ray. |
| **MLOps (ML Operations)** | Automating, monitoring, testing, and governing the continuous lifecycle of ML assets. | CI/CD pipelines, automated retraining triggers, model registries, drift alarms. | GitHub Actions, MLflow, Kubeflow, Prometheus, Evidently, Great Expectations. |
| **Software Architecture** | Designing the structural blueprint, communication patterns, and boundaries of enterprise systems. | System architecture diagrams, microservices topologies, API contracts, ADRs. | Distributed protocols (REST/gRPC), Kubernetes, message queues, API gateways. |
| **AI Product Engineering** | Designing user-facing interfaces, workflows, and feedback loops around AI predictions. | Applications, dashboards, recommendation widgets, human-in-the-loop review queues. | React, TypeScript, Next.js, FastAPI, user analytics. |
| **ML System Design** | **The synthesis of all the above:** architecting the complete end-to-end solution to solve a business problem. | Comprehensive technical specifications, end-to-end architectures, SLA/SLO budgets, system implementations. | Architectural frameworks, cloud design patterns, system trade-off matrices. |

---

### 1.3 The Complete End-to-End ML Lifecycle
A production machine learning system operates as a closed-loop, continuous lifecycle:

```
[Business Problem] ---> [Requirements & Scope] ---> [Data Ingestion & Contracts]
         ^                                                      |
         |                                                      v
[Retraining Policy] <--- [Live Monitoring] <--- [Data Validation & Sanitization]
         |                       ^                              |
         v                       |                              v
[Continuous Training] ---> [Acceptance Gate] ---> [Feature Engineering Pipeline]
                                 |                              |
                                 v                              v
                      [Model Serving & APIs] <--- [Model Fitting & Evaluation]
```

Each stage exerts strict downstream and upstream dependencies:
1. **Business Problem & Requirements:** Establishes the expected ROI, target metrics, operational constraints, and risk tolerances.
2. **Data Collection & Ingestion:** Pulls raw events and entities from transactional databases, streaming logs, and third-party APIs.
3. **Data Validation:** Enforces structural schema integrity, range checks, and null tolerances before processing.
4. **Feature Engineering:** Transforms validated raw inputs into model-ready signals, guaranteeing identical transformations in both offline training and online serving.
5. **Model Training & Hyperparameter Tuning:** Fits mathematical algorithms on curated historical training partitions.
6. **Model Evaluation & Acceptance Gates:** Evaluates candidates against holdout validation sets, comparing business metrics, inference latency, memory footprint, and baseline champions.
7. **Model Serving:** Deploys approved models via batch inference jobs or low-latency REST/gRPC endpoints.
8. **Telemetry & Monitoring:** Continuously tracks operational metrics (throughput, latency, errors) and statistical drift (covariate shift, concept drift).
9. **Retraining & Feedback Loops:** Triggers automated or supervised pipeline execution upon detected performance decay.

---

### 1.4 Why High-Accuracy Models Fail as Business Products
A model achieving a 99% ROC-AUC in an offline notebook can still completely fail in production. Real-world failures stem from architectural, operational, and organizational mismatches:

1. **Inference Latency Bottlenecks:** A complex 200-tree ensemble or massive deep neural network that takes 800 milliseconds to score a request cannot be used in a real-time checkout flow requiring sub-50ms responses.
2. **Prohibitive Infrastructure Costs:** Serving millions of requests per day using unoptimized GPU instances or unbatched cloud microservices can consume more revenue than the model generates.
3. **Silent Data Quality Rot:** Upstream database engineers alter column definitions (e.g., changing currency from USD to cents, or changing postal code formatting), causing the model to produce garbage predictions without raising code exceptions.
4. **Training-Serving Skew:** Features computed in the batch training pipeline using SQL aggregations over 30 days are computed differently in the real-time API using in-memory state, corrupting the feature representation.
5. **Unreliable Predictions on Edge Cases:** The model outputs extreme, nonsensical values for rare out-of-distribution inputs, damaging user trust and brand reputation.
6. **Lack of User Adoption & Usability:** Predictions are delivered without explanations, confidence intervals, or actionable recommendations, leading operations teams to bypass the system.
7. **Regulatory & Privacy Violations:** Models trained on un-anonymized personally identifiable information (PII) violate GDPR/CCPA regulations, incurring severe regulatory penalties.
"""))

    # Section 2
    cells.append(("markdown", """# SECTION 2 — Problem Definition and Business Requirements

### 2.1 Converting Business Problems into Machine Learning Formulations
The most critical phase of ML system design is formulating an ambiguous business complaint or commercial ambition into a crisp, verifiable, mathematically sound machine learning task.

Consider seven common enterprise archetypes:

| Case Archetype | Business Problem | Intended Users | Prediction Target | Available Data | Frequency & Latency | Business Constraints | Key ML Metric | Potential Risks |
|---|---|---|---|---|---|---|---|---|
| **1. House Price Prediction** | Help buyers/sellers estimate fair market property values accurately. | Consumers, real estate agents, mortgage underwriters. | Continuous sale price ($USD) — **Regression**. | Historical property deeds, square footage, neighborhood comps, taxes. | On-demand / Daily batch; Latency < 150 ms. | Must explain top pricing drivers; cannot use protected demographic data. | MAE, MedAE, RMSE, $R^2$. | Macroeconomic interest rate shifts causing historical valuation drift. |
| **2. Customer Churn Prediction** | Proactively identify subscribers at risk of canceling before their renewal date. | Customer success managers, automated marketing platforms. | Binary churn indicator (0/1 within 30 days) — **Classification**. | Usage telemetry, login frequency, support ticket volume, billing history. | Weekly batch scoring; Latency hours acceptable. | Retention budget is limited; must prioritize high-value customers. | PR-AUC, Recall@Top-K%, Expected Value. | Interventions may alienate users; false negatives lose high-value accounts. |
| **3. Fraud Detection** | Prevent unauthorized or fraudulent payment transactions in real time. | Payment gateway, automated risk engine, fraud review analysts. | Probability of fraudulent charge (0.0 - 1.0) — **Classification**. | Device fingerprint, transaction velocity, geolocation, merchant category. | Real-time per transaction; Latency < 40 ms (p99). | False positive friction blocks legitimate shoppers; high false negative loss. | Recall at 95% Precision, Cost-weighted loss. | Adversarial fraud patterns morph rapidly; extreme class imbalance (<0.1%). |
| **4. Sales Forecasting** | Plan regional inventory distribution and supply chain logistics. | Supply chain planners, procurement directors, store managers. | Future product demand by SKU and store location — **Time Series**. | Historical daily unit sales, promotions, weather, holidays, price changes. | Daily/Weekly batch; Latency overnight. | Stockouts cause lost revenue; excess inventory incurs warehousing costs. | WAPE, MAE, Quantile Loss (P10/P50/P90). | Supplier disruptions; unpredictable pandemic or economic shocks. |
| **5. Product Recommendation** | Increase e-commerce average order value (AOV) and conversion rates. | Online retail shoppers, mobile app users. | Ranked list of relevant product IDs — **Ranking/Retrieval**. | User clickstreams, purchase history, item taxonomy, co-view graphs. | Real-time request; Latency < 30 ms (p95). | Must avoid recommending out-of-stock items; must guarantee catalog diversity. | NDCG@K, Precision@K, Hit Rate@K. | Popularity bias (echo chambers); cold-start failure for new items/users. |
| **6. Customer Segmentation** | Discover organic behavioral cohorts for tailored marketing messaging. | Growth marketing teams, product strategists. | Cluster assignment or embedding vector — **Unsupervised Learning**. | Demographic data, browsing categories, purchase frequency, basket size. | Monthly batch; Latency overnight. | Clusters must be interpretable and actionable by human marketers. | Silhouette Score, Davies-Bouldin, Stability. | Arbitrary cluster definitions; clusters shifting dynamically over seasons. |
| **7. Demand Forecasting** | Allocate dynamic compute servers or ride-hailing drivers dynamically. | Fleet dispatch algorithms, cloud infrastructure auto-scalers. | Aggregated demand volume across geographical/temporal zones. | GPS ride requests, live weather, transit schedules, event calendars. | Continuous near-real-time (every 5 min); Latency < 2 sec. | Under-allocation creates surge pricing delays; over-allocation idles resources. | Symmetric MAPE, RMSE, Directional Accuracy. | Weather anomalies; flash-mob demand spikes. |

---

### 2.2 Business KPIs vs. Machine Learning Metrics
A machine learning engineer optimizes an objective loss function (e.g., Mean Squared Error, Log-Loss), but stakeholders care about commercial outcomes (e.g., Customer Lifetime Value, EBITDA, Net Churn Rate, Gross Fraud Losses). 

Bridging this gap requires mapping ML metrics directly to business KPIs:

| Business KPI | Common Failure Mode | Ideal ML Metric | Architectural Implication |
|---|---|---|---|
| **Reduce Revenue Lost to Fraud** | High overall accuracy masking 0% fraud recall. | **Cost-Sensitive Loss / PR-AUC** | Optimize decision threshold to minimize financial payout, not error count. |
| **Minimize Real Estate Underwriting Loss** | Minimizing percentage error on cheap homes while mispricing multimillion-dollar estates. | **Mean Absolute Error (MAE) & Quantile Loss** | Train quantile regressors to bound upper and lower valuation risks. |
| **Increase Subscription Retention** | High accuracy by predicting nobody churns (95% non-churn class). | **Recall@Top 10% Decile** | The retention team only has budget to call the top 1,000 at-risk customers weekly. |
| **Prevent Inventory Stockouts** | Under-forecasting demand hurts 5x more than over-forecasting. | **Asymmetric Pinball Loss (P80 / P90)** | Asymmetric loss penalizes negative residuals far more severely than positive residuals. |

---

### 2.3 Mathematical Foundations: Cost-Sensitive Evaluation
In standard binary classification, the decision threshold is naively set to $p = 0.5$. In enterprise systems, however, the financial consequences of a False Positive ($FP$) and a False Negative ($FN$) are rarely symmetric.

Let:
- $C_{FP}$: The financial cost incurred when the model predicts positive on a true negative instance (e.g., blocking a legitimate credit card purchase, costing $15 in customer friction).
- $C_{FN}$: The financial cost incurred when the model predicts negative on a true positive instance (e.g., failing to detect a fraudulent transaction, resulting in a $250 chargeback loss).
- $FP(t), FN(t)$: The counts of false positives and false negatives obtained when applying decision threshold $t \in [0, 1]$.

The total financial cost as a function of the threshold $t$ is formulated as:

$$\text{Total Cost}(t) = C_{FP} \cdot FP(t) + C_{FN} \cdot FN(t)$$

Under Bayesian decision theory, the theoretical threshold $p^*$ that minimizes expected financial loss given true posterior probability $p = P(Y=1|X)$ is:

$$p^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$$

For instance, if $C_{FP} = \\$15$ and $C_{FN} = \\$250$:
$$p^* = \frac{15}{15 + 250} = \frac{15}{265} \approx 0.0566$$

Any transaction with a predicted fraud probability exceeding **5.66%** should be flagged, because the catastrophic cost of missing fraud dwarfs the minor cost of customer review!

Let us implement this cost-sensitive threshold optimization in Python.
"""))

    # Section 2 Code
    cells.append(("code", """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_curve

# Set global random state
RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

# 1. Simulate 5,000 transactions with 3% true fraud rate (severe imbalance)
n_samples = 5000
fraud_rate = 0.03
y_true = rng.binomial(n=1, p=fraud_rate, size=n_samples)

# 2. Simulate model predicted probabilities: fraudulent transactions skew higher
# Beta distributions generate realistic well-separated probabilities
prob_legit = rng.beta(a=0.8, b=8.0, size=n_samples)
prob_fraud = rng.beta(a=4.0, b=2.0, size=n_samples)
y_prob = np.where(y_true == 1, prob_fraud, prob_legit)

# 3. Define asymmetric business costs
C_FP = 15.0   # False Positive cost: SMS verification / customer friction
C_FN = 250.0  # False Negative cost: Chargeback liability & lost merchandise

# Theoretical Bayes optimal threshold
theoretical_p_star = C_FP / (C_FP + C_FN)

# 4. Sweep thresholds from 0.01 to 0.99 to find empirical minimum cost
thresholds = np.linspace(0.01, 0.99, 200)
costs = []
fps = []
fns = []

for t in thresholds:
    y_pred = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = (C_FP * fp) + (C_FN * fn)
    costs.append(total_cost)
    fps.append(fp)
    fns.append(fn)

costs = np.array(costs)
best_idx = np.argmin(costs)
optimal_threshold = thresholds[best_idx]
min_cost = costs[best_idx]

# Compare with default naive 0.50 threshold
default_idx = np.argmin(np.abs(thresholds - 0.50))
default_cost = costs[default_idx]
cost_savings = default_cost - min_cost

print(f"Cost-Sensitive Evaluation Benchmark:")
print(f"Total Transactions: {n_samples} (True Fraud: {np.sum(y_true)})")
print(f"C_FP: ${C_FP:.2f} | C_FN: ${C_FN:.2f}")
print(f"Theoretical Bayes Optimal Threshold: {theoretical_p_star:.4f}")
print(f"Empirical Optimal Threshold:         {optimal_threshold:.4f}")
print(f"Total Financial Cost at t=0.50:       ${default_cost:,.2f}")
print(f"Total Financial Cost at t={optimal_threshold:.4f}:     ${min_cost:,.2f}")
print(f"Direct Business Savings:             ${cost_savings:,.2f} ({cost_savings/default_cost*100:.1f}% reduction)")

# 5. Visualize the Cost Curve
plt.figure(figsize=(10, 5))
plt.plot(thresholds, costs, label="Total Cost ($)", color="blue", linewidth=2)
plt.axvline(0.50, color="gray", linestyle="--", label=f"Naive t=0.50 (${default_cost:,.0f})")
plt.axvline(optimal_threshold, color="red", linestyle="-", label=f"Optimal t={optimal_threshold:.3f} (${min_cost:,.0f})")
plt.title("Business Cost vs. Decision Threshold in Cost-Sensitive ML System")
plt.xlabel("Classification Decision Threshold (t)")
plt.ylabel("Total Financial Loss ($)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
"""))

    # Section 3
    cells.append(("markdown", """# SECTION 3 — Determine Whether Machine Learning Is Necessary

### 3.1 The Hierarchy of Solution Complexity
A fundamental engineering principle is that **machine learning should be the last resort, not the first impulse**. Machine learning introduces stochasticity, technical debt, operational overhead, and maintenance costs.

When evaluating a business requirement, engineers should evaluate solutions in ascending order of complexity:

```
[1. Static Business Rules]
         | (Fails if business logic exceeds ~20 brittle rules)
         v
[2. Deterministic Software Logic / Database Lookups]
         | (Fails if problem requires fuzzy patterns or generalization)
         v
[3. Classical Statistical Methods & Heuristics]
         | (Fails if multivariate non-linear interactions dominate)
         v
[4. Classical Machine Learning (Trees, Linear Models)]
         | (Fails if unstructured data: images, raw audio, raw text)
         v
[5. Deep Learning / Representation Learning]
         | (Fails if reasoning, zero-shot generation, or general dialogue required)
         v
[6. Foundation Models / Large Language Models (LLMs)]
```

---

### 3.2 The Seven-Question ML Necessity Framework
Before committing engineering resources to an ML project, answer the following seven architectural questions:

```
+-----------------------------------------------------------------------------------------------+
|                             ML NECESSITY DECISION FRAMEWORK                                   |
+---+---------------------------------------------------------+--------+------------------------+
| # | Architectural Question                                  | Answer | Decision Impact        |
+---+---------------------------------------------------------+--------+------------------------+
| 1 | Can the problem be solved with 100% deterministic rules? | YES -> | USE STATIC RULES.      |
|   | (e.g., tax brackets, discounts, password policies)      | NO  -> | Proceed to Question 2. |
+---+---------------------------------------------------------+--------+------------------------+
| 2 | Is clean, representative historical data available?     | NO  -> | DO NOT USE ML. Build   |
|   |                                                         |        | data pipelines first.  |
|   |                                                         | YES -> | Proceed to Question 3. |
+---+---------------------------------------------------------+--------+------------------------+
| 3 | Are underlying patterns too complex for manual coding?  | NO  -> | USE SIMPLE HEURISTICS. |
|   |                                                         | YES -> | Proceed to Question 4. |
+---+---------------------------------------------------------+--------+------------------------+
| 4 | Are reliable, timely ground-truth labels available?     | NO  -> | UNSUPERVISED / RULES.  |
|   |                                                         | YES -> | Proceed to Question 5. |
+---+---------------------------------------------------------+--------+------------------------+
| 5 | Does the expected business ROI exceed MLOps TCO?        | NO  -> | REJECT PROJECT.        |
|   |                                                         | YES -> | Proceed to Question 6. |
+---+---------------------------------------------------------+--------+------------------------+
| 6 | Can model outputs be objectively validated and safely   | NO  -> | DO NOT DEPLOY ML.      |
|   | handled when incorrect (containment & fallbacks)?       | YES -> | Proceed to Question 7. |
+---+---------------------------------------------------------+--------+------------------------+
| 7 | Is the problem distribution sufficiently stationary?    | NO  -> | REQUIRE ONLINE SYSTEM. |
|   |                                                         | YES -> | APPROVED FOR ML!       |
+---+---------------------------------------------------------+--------+------------------------+
```

---

### 3.3 Concrete Scenarios Where Machine Learning Is Unsuitable
1. **Corporate Tax Calculation:** Computing corporate income tax liability. Tax codes are legally codified, deterministic algorithms. Using an ML model would produce rounding discrepancies, hallucinate deductions, and trigger legal sanctions.
2. **Safety Emergency Stop Interlocks:** Industrial machinery emergency shutdown mechanisms. Requiring neural network inference to stop a high-voltage turbine introduces latency jitter and probabilistic failure modes. Deterministic physical relays are mandatory.
3. **Low-Frequency Strategic Decisions:** Predicting whether a company should acquire a specific competitor once a decade. With $N=1$ or $N=2$ historical examples, statistical learning is mathematically invalid. Expert corporate strategy outperforms models.
4. **Instant Invariable Lookups:** Retrieving product prices based on a barcode. A Key-Value cache (Redis) resolves in 0.2 milliseconds deterministically.
"""))

    # Section 4
    cells.append(("markdown", """# SECTION 4 — Functional and Non-Functional Requirements

### 4.1 Functional Requirements (What the System Does)
Functional requirements specify the operational capabilities, inputs, transformations, and outputs of the ML system:
- **Prediction Target:** What specific datatype, value range, and entity does the system output (e.g., property price in $USD, fraud probability $[0.0, 1.0]$, top-10 product IDs)?
- **Consumers:** Who or what calls the model (e.g., checkout microservice, overnight cron job, customer-facing mobile app)?
- **Input Payload:** What fields must be provided in the request payload, what are their data types, and how are missing fields handled?
- **Response Format:** What does the response JSON look like (e.g., prediction value, confidence score, model version hash, latency telemetry)?
- **Downstream Actions:** What action does the calling service execute upon receiving the prediction (e.g., accept transaction, divert to manual review, trigger SMS alert)?

---

### 4.2 Non-Functional Requirements (How the System Performs)
Non-functional requirements dictate the operational quality, scalability, security, and resilience of the architecture:

1. **Latency:** How quickly must the system return a prediction?
2. **Throughput:** How many concurrent queries per second (QPS) or requests per second (RPS) must the service sustain?
3. **Availability:** What proportion of time must the service be fully operational (e.g., 99.9% uptime = at most 43.8 minutes downtime per month)?
4. **Scalability:** Can the system dynamically scale from 10 RPS to 10,000 RPS during Black Friday sales without human intervention?
5. **Reliability & Fault Tolerance:** How does the service behave when a database node crashes or an invalid payload is sent?
6. **Security & Privacy:** Is data encrypted in transit (TLS 1.3) and at rest (AES-256)? Are access tokens enforced (OAuth2/JWT)?
7. **Cost Efficiency:** Does the compute, storage, and networking cost remain economically viable relative to the gross revenue generated?
8. **Observability:** Does the service emit structured JSON logs, Prometheus metrics, and distributed OpenTelemetry traces?

---

### 4.3 Engineering Definitions: SLA, SLO, SLI, and Error Budgets
- **SLI (Service Level Indicator):** A quantifiable metric measuring real-time performance (e.g., *HTTP GET latency*, *prediction error rate*).
- **SLO (Service Level Objective):** A target reliability goal agreed upon by the engineering team (e.g., *99% of prediction requests must complete in < 50ms over a rolling 30-day window*).
- **SLA (Service Level Agreement):** A formal commercial contract with customers specifying financial penalties or refunds if the service fails to meet the target.
- **Error Budget:** The allowable room for failure over a time period:

$$\text{Error Budget} = 1.0 - \text{SLO}$$

If your SLO is 99.9% availability over 30 days (43,200 minutes), your Error Budget is:
$$\text{Error Budget} = (1.0 - 0.999) \times 43,200\text{ min} = 43.2\text{ minutes of allowable downtime}$$

---

### 4.4 Why Average Latency Is Deceptive: Understanding Tail Latency ($p50, p95, p99$)
In production software, reporting the **mean (average) latency** hides catastrophic user experiences. 

Consider a service where 990 requests take 10 milliseconds, but 10 requests trigger garbage collection, lock contention, or network retries and take 1,000 milliseconds.
- Mean Latency: $\frac{(990 \times 10) + (10 \times 1000)}{1000} = \frac{9900 + 10000}{1000} = 19.9\text{ ms}$
- **The mean appears completely healthy (< 20 ms), yet 1% of your highest-value customers experienced a painful 1-second freeze!**

Production systems are governed by **percentiles**:
- **p50 (Median):** 50% of requests complete faster than this duration.
- **p95:** 95% of requests complete faster than this duration.
- **p99:** 99% of requests complete faster than this duration (the tail).
- **p99.9:** 99.9% of requests (1 in 1,000) complete faster than this duration.

Let us write a Python benchmark measuring request latency percentiles and verifying compliance against an illustrative SLO specification.
"""))

    # Section 4 Code
    cells.append(("code", """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Simulate 10,000 production API request latencies (in milliseconds)
# Most requests follow a fast log-normal distribution, but 2% hit slow external services / garbage collection
n_requests = 10000
fast_requests = rng.lognormal(mean=2.2, sigma=0.35, size=int(n_requests * 0.98)) # ~9 ms median
slow_tail = rng.uniform(low=80.0, high=250.0, size=int(n_requests * 0.02))      # Cache miss / GC pauses
all_latencies = np.concatenate([fast_requests, slow_tail])
rng.shuffle(all_latencies)

# Compute key latency statistics
mean_latency = np.mean(all_latencies)
p50 = np.percentile(all_latencies, 50)
p90 = np.percentile(all_latencies, 90)
p95 = np.percentile(all_latencies, 95)
p99 = np.percentile(all_latencies, 99)
p99_9 = np.percentile(all_latencies, 99.9)

# Illustrative Non-Functional Requirements (SLO)
SLO_TARGET_P95 = 35.0  # ms
SLO_TARGET_P99 = 150.0 # ms

p95_compliant = p95 <= SLO_TARGET_P95
p99_compliant = p99 <= SLO_TARGET_P99

print("=" * 60)
print("PRODUCTION LATENCY PROFILING & SLO AUDIT")
print("=" * 60)
print(f"Total Requests Analyzed:  {n_requests:,}")
print(f"Mean Latency:             {mean_latency:.2f} ms")
print(f"p50 (Median) Latency:     {p50:.2f} ms")
print(f"p90 Latency:              {p90:.2f} ms")
print(f"p95 Latency:              {p95:.2f} ms  (SLO Target: <= {SLO_TARGET_P95:.1f} ms) -> {'PASSED' if p95_compliant else 'BREACHED'}")
print(f"p99 (Tail) Latency:       {p99:.2f} ms  (SLO Target: <= {SLO_TARGET_P99:.1f} ms) -> {'PASSED' if p99_compliant else 'BREACHED'}")
print(f"p99.9 Latency:            {p99_9:.2f} ms")
print("=" * 60)

# Visualize Tail Latency Skew
plt.figure(figsize=(10, 5))
plt.hist(all_latencies, bins=100, color="steelblue", edgecolor="black", alpha=0.7)
plt.axvline(mean_latency, color="green", linestyle="--", linewidth=2, label=f"Mean ({mean_latency:.1f} ms)")
plt.axvline(p50, color="black", linestyle="-", linewidth=2, label=f"p50 ({p50:.1f} ms)")
plt.axvline(p95, color="orange", linestyle="-", linewidth=2, label=f"p95 ({p95:.1f} ms)")
plt.axvline(p99, color="red", linestyle="-", linewidth=2, label=f"p99 ({p99:.1f} ms)")
plt.title("API Request Latency Distribution: The Importance of Tail Percentiles")
plt.xlabel("Latency (milliseconds)")
plt.ylabel("Request Count")
plt.xlim(0, 200)
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
"""))

    return cells
