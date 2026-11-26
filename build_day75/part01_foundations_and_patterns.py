"""part01_foundations_and_patterns.py
Sections 1, 2, and 3:
- Section 1: Introduction to Model Deployment & MLOps Lifecycle
- Section 2: Understanding the Main Deployment Patterns
- Section 3: Project Setup, Reproducibility & Environment Configuration
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(("markdown", """# Week 11, Day 75: Model Deployment and MLOps Fundamentals
## Transforming Machine Learning Prototypes into Reproducible, Testable, and Production-Ready Systems

---

### Course Curriculum Navigation
- **Previous Lesson:** Week 11, Day 74 — Advanced Model Interpretability and Explainable AI (SHAP, LIME, Partial Dependence, and Diagnostic Auditing)
- **Current Lesson:** Week 11, Day 75 — Model Deployment, Serialization, Production Pipelines, Real-Time & Batch Inference, Monitoring, and MLOps Architecture
- **Next Lesson:** Week 11, Day 76 — Advanced MLOps: Automated Pipelines, Drift Detection, Retraining Strategies, Governance, and High-Reliability Serving

---

### Executive Overview & Educational Purpose
In machine learning research and exploratory data science, a project often concludes when a model achieves an impressive validation score inside an interactive notebook. In enterprise engineering, however, **a model that exists only in memory or in a notebook cell has zero business value**. 

To deliver value, the model must be:
1. **Serialized** into an immutable, version-controlled artifact.
2. **Coupled** with its exact preprocessing transformations (preventing training-serving skew).
3. **Served** via batch, real-time, or embedded inference architectures.
4. **Validated** against runtime schema violations, missing values, and corrupted inputs.
5. **Monitored** continuously for operational latency, data drift, concept drift, and performance decay.
6. **Governed** with clear rollback procedures, experiment tracking, and automated testing.

This master notebook provides an end-to-end, rigorous, hands-on foundation in **Model Deployment and Machine Learning Operations (MLOps)**. By the end of this session, you will possess both the theoretical clarity and the production-grade Python implementations required to take models from laboratory prototypes to resilient production systems.

---

### Key Learning Objectives
By completing this notebook, you will be able to:
1. Articulate the end-to-end Machine Learning Lifecycle from experimentation to continuous monitoring.
2. Differentiate the responsibilities of Data Scientists, Machine Learning Engineers, Software Engineers, and MLOps Engineers.
3. Contrast deployment patterns: Batch, Real-Time (REST API), Streaming, Edge, and Embedded UI.
4. Serialize and deserialize complete preprocessing-and-model pipelines using `joblib` and `pickle` with absolute fidelity.
5. Eliminate training-serving skew by embedding transformations within unified scikit-learn `Pipeline` and `ColumnTransformer` workflows.
6. Record comprehensive, reproducible model metadata (semantic versions, hardware environments, UTC timestamps, metric records).
7. Develop defensive inference functions with strict schema validation, type hints, and exception handling.
8. Execute automated batch prediction workflows over CSV files with row-level error handling and performance tracking.
9. Construct production-ready REST API architectures with FastAPI and interactive applications with Streamlit.
10. Implement automated test suites (unit, regression, schema, and determinism tests) for deployed estimators.
11. Build operational logging systems that capture processing duration, record throughput, and audit trails without leaking sensitive data.
12. Detect and quantify **Covariate Shift (Data Drift)** using Kolmogorov-Smirnov statistics and the **Population Stability Index (PSI)**.
13. Diagnose **Concept Drift** and manage delayed ground-truth feedback loops.
14. Implement champion/challenger candidate evaluation and automated model rollbacks.
15. Master containerization (Docker), continuous integration (CI/CD), security boundaries, and enterprise cloud architectures.
"""))

    # Section 1: Introduction to Model Deployment
    cells.append(("markdown", """# SECTION 1 — Introduction to Model Deployment and the MLOps Lifecycle

### 1.1 What Is a Trained Machine Learning Model?
Mathematically, a trained machine learning model is an empirical approximation function:
$$\\hat{y} = f(X; \\hat{\\theta})$$
where $X$ represents input feature vectors and $\\hat{\\theta}$ represents learned parameters (such as weight vectors in linear models, decision split thresholds in trees, or cluster centroids in unsupervised learning).

Computationally, however, a production model is **not just mathematical weights**. It is an encapsulation of:
1. **The Feature Engineering Pipeline:** Imputation rules, scaling coefficients (means, variances), categorical encodings (one-hot mappings, target encoders), and interaction logic.
2. **The Estimator Object:** The algorithm structure and fitted parameters $\\hat{\\theta}$.
3. **The Runtime Contract:** Expected feature names, explicit data types, allowable numerical ranges, and categorical cardinality.
4. **Environment Context:** Compatible library versions (scikit-learn, NumPy, Python) required to interpret the byte-stream.

### 1.2 What Does Model Deployment Mean?
**Model deployment** is the operational process of integrating a validated, serialized machine learning artifact into a production environment where it reliably consumes live input data, executes inference transformations, and supplies actionable predictions to end users, external applications, or automated downstream services.

### 1.3 Why Notebook Success Does Not Equal Production Readiness
A common failure in applied data science is the "Notebook Fallacy"—assuming that because `model.score(X_test, y_test)` returns $0.92$, the system is ready for launch. Notebooks are inherently:
- **State-Dependent:** Execution order can vary; variables can be altered in prior cells without explicit tracking.
- **In-Memory & Fragile:** Preprocessing steps are frequently written as ad-hoc pandas transformations executed in global scope.
- **Isolated:** They do not test concurrent requests, malformed network payloads, latency budgets, or hardware crashes.
- **Static:** They assume the data distribution observed during training will persist indefinitely in production.

### 1.4 Experimentation vs. Production Serving
| Dimension | Experimentation (Data Science) | Production Serving (MLOps / ML Engineering) |
| :--- | :--- | :--- |
| **Primary Goal** | Maximize predictive metric (AUC, $R^2$, F1) | Maximize reliability, minimize latency, guarantee uptime |
| **Data Flow** | Static historical datasets (CSV, Parquet, SQL) | Dynamic live payloads (JSON, streaming events, batch files) |
| **Code Style** | Exploratory, iterative, scripts, notebooks | Modular, typed, tested, containerized, version-controlled |
| **Error Tolerance**| Interactive debugging, visual inspection | Zero unhandled exceptions; defensive validation & fallbacks |
| **State** | Global variables, persistent Jupyter kernel | Stateless workers, isolated containers, idempotent pipelines |
| **Lifecycle** | Concludes with model selection report | Begins at deployment; continues through monitoring & retirement |

### 1.5 What Is MLOps? Extending DevOps to Machine Learning Systems
Traditional **DevOps** (Development Operations) unifies software development and IT operations through continuous integration, automated testing, version control, and continuous delivery (CI/CD).

**MLOps** (Machine Learning Operations) extends DevOps principles to machine learning systems. While traditional software engineering manages two primary assets—**Code** and **Configuration**—machine learning systems depend on a tripartite relationship:
$$\\text{Production System} = \\text{Code} \\;\\times\\; \\text{Data} \\;\\times\\; \\text{Model Artifacts}$$

Because real-world data shifts continuously, an ML system can fail even if its code has not changed by a single character. MLOps introduces automated practices to govern this unique vulnerability:
- **Continuous Integration (CI):** Testing not just code syntax, but data schemas, feature distributions, and model invariants.
- **Continuous Delivery (CD):** Automating the packaging, validation, and rollout of both pipeline code and model artifacts.
- **Continuous Training (CT):** Detecting distribution drift and orchestrating justified retraining pipelines.
- **Continuous Monitoring (CM):** Tracking serving latency, memory footprints, feature drift, and predictive quality.

### 1.6 Professional Roles in the ML Lifecycle
- **Data Scientist:** Formulates business problems, explores data, engineers novel features, and trains experimental algorithms.
- **Machine Learning Engineer:** Refactors experimental code into scalable, production-grade pipelines; optimizes inference latency; builds prediction services.
- **Software Engineer:** Integrates ML prediction endpoints into web interfaces, mobile apps, databases, and enterprise backends.
- **MLOps Engineer:** Designs and maintains the infrastructure: CI/CD pipelines, container registries, model registries, feature stores, and automated monitoring systems.

### 1.7 Core MLOps Concepts and Terminology
| Concept | Technical Meaning |
| :--- | :--- |
| **Training** | Fitting estimator parameters $\\hat{\\theta}$ on historical data using an optimization algorithm. |
| **Validation** | Evaluating candidate models and hyperparameter combinations on hold-out folds to tune configurations. |
| **Testing** | Evaluating the selected final pipeline on held-out data to assess unbiased generalization before deployment. |
| **Serialization** | Translating an in-memory object (pipeline, weights) into an immutable byte stream for persistent storage. |
| **Inference** | Executing preprocessing and forward-pass computations on unseen input features to produce predictions. |
| **Deployment** | Exposing the serialized pipeline to client applications via batch runners, REST/gRPC endpoints, or edge devices. |
| **Monitoring** | Continuously measuring telemetry: throughput, latency, input data quality, drift, and predictive accuracy. |
| **Retraining** | Updating the model pipeline on fresh data following justified statistical or operational triggers. |

### 1.8 The Complete Machine Learning Lifecycle
The machine learning lifecycle is an iterative, closed-loop workflow:
```
Data Ingestion ──> Validation ──> Preprocessing ──> Model Training ──> Evaluation ──> Registry
       ▲                                                                                   │
       │                                                                                   ▼
Retraining Trigger ◄── Model Monitoring ◄── Inference Serving ◄── Validation Gates ◄── Deployment
```

#### Plain-Text Lifecycle Walkthrough:
1. **Data Ingestion & Validation:** Raw records are ingested and audited against schema contracts and data quality constraints.
2. **Preprocessing Pipeline:** Deterministic transformations (imputation, scaling, encoding) fitted exclusively on training splits.
3. **Training & Hyperparameter Tuning:** Systematic search across algorithm architectures and regularization parameters.
4. **Offline Evaluation & Auditing:** Comprehensive checks across global metrics, fairness metrics, slice performance, and interpretability diagnostics.
5. **Serialization & Registration:** Packaging the complete pipeline and logging immutable artifacts with metadata into a Model Registry.
6. **Pre-Production Validation Gates:** Automated smoke tests, latency benchmarks, and container integration verification.
7. **Deployment & Serving:** Rolling out candidate pipelines via Canary, Shadow, or Blue/Green strategies.
8. **Runtime Monitoring:** Real-time auditing of input distributions, output distributions, prediction latency, and error codes.
9. **Ground-Truth Evaluation:** Assessing true production loss as delayed labels become available.
10. **Justified Retraining:** Initiating retraining workflows only when performance deterioration or severe drift is verified.
"""))

    # Section 2: Understanding Main Deployment Patterns
    cells.append(("markdown", """# SECTION 2 — Understanding the Main Deployment Patterns

Machine learning models are served through five primary operational paradigms, chosen based on latency budgets, throughput demands, infrastructure maturity, and network constraints.

---

### 2.1 Deployment Paradigms Explained

#### A. Batch Inference (Offline Scoring)
In **Batch Inference**, predictions are generated asynchronously for a large collection of input records on a scheduled cadence (e.g., hourly, nightly, weekly).
- **Workflow:** An automated job reads records from a data lake, database, or CSV file, processes them through the saved pipeline, and writes predictions back to persistent storage.
- **Examples:** Nightly credit risk scoring, weekly churn propensity predictions, monthly real-estate portfolio valuations.
- **Advantages:** High throughput, highly efficient resource utilization, immune to real-time network timeouts.
- **Trade-offs:** High latency (predictions are hours or days old); cannot react to immediate real-time user inputs.

#### B. Real-Time Inference (Request-Response / Online Serving)
In **Real-Time Inference**, the client sends a synchronous request containing raw feature values and blocks until the model returns a prediction.
- **Workflow:** Typically implemented via RESTful HTTP APIs (FastAPI, Flask) or high-performance RPC protocols (gRPC).
- **Examples:** Point-of-sale fraud detection, instant insurance quote generation, e-commerce dynamic pricing.
- **Advantages:** Immediate predictions based on instantaneous context; interactive user feedback.
- **Trade-offs:** Strict latency constraints (often < 50ms); requires auto-scaling infrastructure, high availability, and defensive error handling.

#### C. Streaming Inference (Event-Driven Scoring)
In **Streaming Inference**, predictions are triggered continuously by asynchronous messages published to an event bus (e.g., Apache Kafka, RabbitMQ, AWS Kinesis).
- **Workflow:** A stream consumer ingests an incoming event, retrieves supplementary features from an online feature store (e.g., Redis), generates a prediction, and emits the result onto an output topic.
- **Examples:** IoT sensor anomaly detection, real-time cyber intrusion alerts, continuous financial market tracking.
- **Advantages:** Near real-time reaction without synchronous blocking; naturally handles traffic spikes via message queues.
- **Trade-offs:** Complex distributed infrastructure; state management across sliding time windows.

#### D. Edge Deployment (On-Device Inference)
In **Edge Deployment**, the model is compiled and embedded directly onto the end-user device or physical appliance (smartphones, automotive microcontrollers, drones, edge gateways).
- **Workflow:** Models are converted into highly optimized, quantised runtimes (ONNX Runtime, TensorFlow Lite, Apple CoreML, TensorRT).
- **Examples:** Autonomous vehicle object avoidance, smartphone facial recognition, medical diagnostic monitors.
- **Advantages:** Ultra-low latency; functions without internet connectivity; enhanced data privacy (data never leaves device).
- **Trade-offs:** Severe memory, compute, and battery constraints; difficult to monitor and update over the air.

#### E. Embedded Application Deployment
In **Embedded Deployment**, the model runs inside the same process memory as a client software application (such as a Streamlit dashboard, a desktop application, or a local analytics tool).
- **Workflow:** The application loads the serialized `.joblib` pipeline into memory upon initialization and calls `.predict()` directly from UI event handlers.
- **Examples:** Internal data science exploration tools, executive decision-support dashboards, localized auditing tools.
- **Advantages:** Zero network latency, simple deployment architecture, minimal infrastructure overhead.
- **Trade-offs:** Tied to application lifecycle; memory footprint shared with the UI process; limited to single-machine resources.

---

### 2.2 Comprehensive Architecture Comparison Table

| Paradigm | Latency Target | Throughput | Infrastructure Requirements | Engineering Complexity | Best Suited For | Key Risks |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Batch** | Minutes to Hours | Millions of records / hr | Task schedulers (Cron, Airflow), Data Warehouses | Low to Moderate | Scheduled reporting, bulk risk scoring | Data staleness; memory overflow on huge files |
| **Real-Time (REST)** | 10ms – 250ms | 100 – 10,000 req / sec | Load balancers, API gateways, Container clusters (K8s) | Moderate to High | Interactive web apps, instant fraud checks | Latency spikes, downtime, traffic bursts |
| **Streaming** | 50ms – 1s | Continuous streams | Kafka / Flink / Kinesis, Online Feature Stores | High | Real-time sensor processing, event monitoring | Out-of-order events, stream consumer lags |
| **Edge** | < 10ms | Constrained by chip | Hardware accelerators (TPU, NPU), quantization engines | High (Hardware-specific) | Drones, mobile apps, medical devices | Model size limits, complex remote updates |
| **Embedded UI** | < 100ms | Single-user concurrent | Local runtime (Streamlit, Dash, Electron) | Very Low | Internal prototypes, analytical dashboards | Concurrency bottlenecks, memory leaks |

> [!TIP]
> **Engineering Rule of Thumb:** Always default to the simplest architecture that satisfies business requirements. If your business stakeholders only review customer risk scores once every Monday morning, deploying an expensive, auto-scaling Kubernetes cluster for real-time REST inference is an architectural anti-pattern. A simple, well-tested batch script is superior, cheaper, and more reliable.
"""))

    # Section 3: Project Setup & Reproducibility
    cells.append(("markdown", """# SECTION 3 — Project Setup, Reproducibility, and Directory Architecture

### 3.1 Foundations of Machine Learning Reproducibility
Reproducibility in production machine learning means that given the same input data, pipeline configuration, and environment, the system must produce **identical transformations and predictions**.

#### Deterministic vs. Nondeterministic Operations
- **Deterministic Operations:** Sorting, mathematical scaling, median imputation, and single-threaded linear algebra consistently yield identical bit-level outputs.
- **Nondeterministic Operations:** Sub-sampling, random forest bootstrapping, stochastic gradient descent, parallel thread scheduling, and floating-point optimizations can introduce variance unless strictly controlled.

#### Why Random Seeds Alone Do Not Guarantee Uniformity
Setting `random_state=42` is necessary, but it does **not** guarantee identical results across:
1. **Operating Systems:** Windows, Linux, and macOS use different default C math libraries (`glibc` vs `MSVCRT`), leading to subtle floating-point differences.
2. **Library Minor Versions:** An update from scikit-learn 1.4 to 1.8 can alter internal tree split tie-breaking logic.
3. **Underlying Hardware Architecture:** x86-64 versus ARM64 (e.g., Apple Silicon) use different SIMD instruction sets (AVX-512 vs NEON).
4. **Multiprocessing / OpenMP Scheduling:** Non-deterministic race conditions during parallel tree building (`n_jobs=-1`).

To achieve true reproducibility, an MLOps engineer must record:
- The random seed (`random_state=42`).
- The Python runtime version.
- The exact pinned library dependencies (`requirements.txt` / lockfiles).
- The execution platform and hardware architecture.

---

### 3.2 Directory Structure Setup
We will now establish a clean, production-grade directory layout for Day 75 using Python's standard `pathlib.Path`.
"""))

    # Section 3 Code: Environment setup and directory structure
    cells.append(("code", """# ==============================================================================
# SECTION 3: REPRODUCIBILITY & PROJECT STRUCTURE SETUP
# ==============================================================================

from pathlib import Path
import json
import time
import platform
import sys
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Filter non-critical runtime warnings for clean instructional output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------------------------------------
# 1. Reproducibility Configuration
# ------------------------------------------------------------------------------
RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

print(f"Python Runtime Version : {platform.python_version()}")
print(f"Platform Architecture  : {platform.platform()}")
print(f"Reproducibility Seed   : {RANDOM_STATE}")

# ------------------------------------------------------------------------------
# 2. Production Directory Layout
# ------------------------------------------------------------------------------
# We use relative paths anchored to the workspace root for universal OS compatibility
PROJECT_DIR = Path("mlops_day75_project")
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
DATA_DIR = PROJECT_DIR / "data"
REPORT_DIR = PROJECT_DIR / "reports"
SRC_DIR = PROJECT_DIR / "src"
TESTS_DIR = PROJECT_DIR / "tests"

directories = [PROJECT_DIR, ARTIFACT_DIR, DATA_DIR, REPORT_DIR, SRC_DIR, TESTS_DIR]

for d in directories:
    d.mkdir(parents=True, exist_ok=True)
    print(f"Verified directory: {d.as_posix()}/")

print("\\n[SUCCESS] Production workspace initialized with standard MLOps directory layout.")
"""))

    return cells
