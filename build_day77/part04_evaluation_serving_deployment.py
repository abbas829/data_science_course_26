"""part04_evaluation_serving_deployment.py
Sections 11 through 13:
- Section 11: Model Evaluation Beyond Accuracy (Calibration, Ranking NDCG, Brier Score)
- Section 12: Model Serving Architecture (Batch vs Real-Time, FastAPI & Pydantic Schema Pipeline)
- Section 13: Model Deployment Architecture (Deployment Options, Decision Matrix, K8s vs Serverless)
"""

def get_cells():
    cells = []

    # Section 11
    cells.append(("markdown", """# SECTION 11 — Model Evaluation Beyond Accuracy

### 11.1 The Pitfalls of Naive Accuracy
In enterprise ML, **accuracy is frequently the most dangerous metric to report**. 

In an ad-click dataset with a 0.1% click-through rate, a dummy classifier predicting "no click" for every user achieves **99.9% accuracy** while generating **$0 in advertising revenue**. 

Depending on the operational task, ML system architects must select domain-specific metrics:

```
+----------------------------------------------------------------------------------------------------+
| Task Family        | Primary Evaluation Metrics           | Critical Failure Mode Monitored        |
+----------------------------------------------------------------------------------------------------+
| Regression         | MAE, RMSE, MedAE, R2, Quantile Loss  | Outlier sensitivity (MSE), Zero-div (MAPE)|
| Imbalanced Classif | PR-AUC, Recall@Precision>=95%, F-beta| Majority class masking false negatives|
| Probabilistic Triage| Brier Score, Expected Calibration Err| Overconfident uncalibrated probabilities|
| Recommendation     | NDCG@K, Precision@K, Recall@K, MAP   | Recommending relevant items on page 10|
| Clustering         | Silhouette Score, Davies-Bouldin     | Arbitrary cluster count / dense noise |
+----------------------------------------------------------------------------------------------------+
```

---

### 11.2 Probability Calibration and the Brier Score
When classification probabilities drive downstream automated financial actions (e.g., loan underwriting or insurance pricing), the predicted scores must represent **true empirical probabilities**.

A model is calibrated if, among the instances assigned a predicted probability of 0.80, exactly 80% belong to the positive class.

The **Brier Score** measures the mean squared difference between predicted probabilities $\hat{p}_i$ and binary ground truth $y_i \in \{0, 1\}$:

$$\text{Brier Score} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2$$

A lower Brier score represents superior probabilistic calibration (0.0 is perfect calibration, 0.25 is uninformative coin-flipping for balanced classes).

---

### 11.3 Ranking Evaluation: Normalized Discounted Cumulative Gain (NDCG@K)
In recommendation and search engines, users only look at the top $K$ items. **NDCG@K** evaluates ranking quality by penalizing relevant items placed lower in the recommended list:

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{2^{rel_i} - 1}{\log_2(i + 1)}$$

$$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

Where $rel_i$ is the relevance score of the item at rank $i$, and $\text{IDCG@K}$ is the ideal DCG obtained by sorting items by relevance in perfect descending order.

Let us implement and visualize probability calibration and NDCG@K calculation in Python.
"""))

    # Section 11 Code
    cells.append(("code", """import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, ndcg_score
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

# 1. Simulate 2,000 predictions for Calibration & Brier Score Analysis
n_samples = 2000
y_true_binary = rng.binomial(1, 0.20, size=n_samples) # 20% positive rate

# Simulate an overconfident uncalibrated model (e.g., uncalibrated SVM or Deep Net)
# Probabilities pushed artificially toward 0.0 and 1.0
uncalibrated_probs = rng.beta(0.5, 0.5, size=n_samples)

# Simulate a well-calibrated model (probabilities reflect true frequencies)
calibrated_probs = np.clip(y_true_binary * 0.6 + rng.normal(0.2, 0.15, size=n_samples), 0.01, 0.99)

brier_uncal = brier_score_loss(y_true_binary, uncalibrated_probs)
brier_cal = brier_score_loss(y_true_binary, calibrated_probs)

auc_uncal = roc_auc_score(y_true_binary, uncalibrated_probs)
auc_cal = roc_auc_score(y_true_binary, calibrated_probs)

print("=" * 65)
print("PROBABILISTIC CALIBRATION & BRIER SCORE COMPARISON")
print("=" * 65)
print(f"Uncalibrated Model -> ROC-AUC: {auc_uncal:.4f} | Brier Score: {brier_uncal:.4f}")
print(f"Well-Calibrated   -> ROC-AUC: {auc_cal:.4f} | Brier Score: {brier_cal:.4f} (Lower = Better)")
print("Notice: A model can achieve a similar ROC-AUC yet have an atrocious")
print("Brier score, making it hazardous for automated financial risk decisions.")

# 2. Ranking Evaluation: NDCG@K on Recommended Items
# Ground truth relevance of 5 candidate items: [3 = highly relevant, 0 = irrelevant]
y_true_relevance = np.array([[3, 2, 3, 0, 1]])

# Model A ranks the top item first: [Item 0, Item 2, Item 1, Item 4, Item 3]
model_a_scores = np.array([[0.95, 0.70, 0.85, 0.10, 0.30]])

# Model B puts the most relevant item last: [Item 3, Item 4, Item 1, Item 2, Item 0]
model_b_scores = np.array([[0.10, 0.50, 0.40, 0.90, 0.60]])

ndcg_a = ndcg_score(y_true_relevance, model_a_scores, k=3)
ndcg_b = ndcg_score(y_true_relevance, model_b_scores, k=3)

print("\\n" + "=" * 65)
print("RECOMMENDATION RANKING AUDIT (NDCG@3)")
print("=" * 65)
print(f"Model A (Relevant items at top) NDCG@3: {ndcg_a:.4f}")
print(f"Model B (Irrelevant items at top) NDCG@3: {ndcg_b:.4f}")
print("=" * 65)
"""))

    # Section 12
    cells.append(("markdown", """# SECTION 12 — Model Serving Architecture

### 12.1 The Anatomy of a Production Inference Service
When serving machine learning models over HTTP or gRPC, the inference engine must be architected as a robust, isolated software component:

```
+--------------------------------------------------------------------------------------------------------+
|                                  PRODUCTION INFERENCE SERVICE                                          |
|                                                                                                        |
| [Client App]                                                                                           |
|      |                                                                                                 |
|      | 1. HTTP POST /v1/predict (JSON Payload)                                                         |
|      v                                                                                                 |
| [API Gateway & Ingress Router] (TLS termination, rate limiting, token authentication)                  |
|      |                                                                                                 |
|      v                                                                                                 |
| [Inference Service Worker] (FastAPI / Gunicorn / Uvicorn)                                              |
|      |                                                                                                 |
|      +---> 2. Request Schema Validation (Pydantic / Dataclasses: types, bounds, null checks)           |
|      |     (Returns HTTP 422 immediately if input violates contract)                                  |
|      |                                                                                                 |
|      +---> 3. Feature Enrichment (Optional online Redis lookup for precomputed entity signals)         |
|      |                                                                                                 |
|      +---> 4. Model Preprocessing & Predict (Loaded in-memory Singleton Pipeline)                       |
|      |                                                                                                 |
|      +---> 5. Post-Processing & Calibration (Apply decision threshold, clip values, format JSON)       |
|      |                                                                                                 |
|      +---> 6. Telemetry & Async Logging (Emit latency, prediction, inputs to Kafka/Prometheus)         |
|      |                                                                                                 |
|      v                                                                                                 |
| [Client Response] <-- HTTP 200 OK: {"prediction": 845000, "model_version": "v1.2", "latency_ms": 12.4}|
+--------------------------------------------------------------------------------------------------------+
```

---

### 12.2 Critical Rules for Low-Latency Serving
1. **Never Load Models Per Request:** Model artifacts (`.joblib`, `.onnx`, `.pt`) must be loaded into memory **once** at server startup (Application Lifespan handler) as a thread-safe singleton. Loading a model from disk during an HTTP request adds 50ms–500ms of disk I/O, instantly violating SLAs.
2. **Strict Schema Contracts:** Employ Pydantic to enforce data types, permissible ranges, and rejection of unknown fields before any code touches the model.
3. **Graceful Error Handling:** If a model fails or inputs trigger a math exception, catch the error defensively and return an informative HTTP status code (`400 Bad Request` or `503 Service Unavailable`) rather than crashing the worker process.

Let us build an illustrative production FastAPI and Pydantic serving pipeline, complete with health checks, request validation, defensive fallback, and end-to-end mock testing.
"""))

    # Section 12 Code
    cells.append(("code", """import time
import joblib
import pandas as pd
from typing import Optional

# 1. Define Production Request and Response Contracts (Pydantic / Dataclass Schema Contract)
class PropertyPredictionInput:
    \"\"\"Production request schema contract with strict boundary and format validation.\"\"\"
    def __init__(self, property_id: str, sq_footage: float, bedrooms: int, bathrooms: float, zipcode: str):
        if not (100.0 <= sq_footage <= 25000.0):
            raise ValueError(f"sq_footage {sq_footage} out of permissible bounds [100.0, 25000.0]")
        if not (0 <= bedrooms <= 20):
            raise ValueError(f"bedrooms {bedrooms} out of permissible bounds [0, 20]")
        if not (0.5 <= bathrooms <= 15.0):
            raise ValueError(f"bathrooms {bathrooms} out of permissible bounds [0.5, 15.0]")
            
        clean_zip = str(zipcode).strip()
        if len(clean_zip) != 5 or not clean_zip.isdigit():
            raise ValueError(f"Invalid postal code '{zipcode}'. Must be exactly 5 digits.")
            
        self.property_id = str(property_id)
        self.sq_footage = float(sq_footage)
        self.bedrooms = int(bedrooms)
        self.bathrooms = float(bathrooms)
        self.zipcode = clean_zip

    def model_dump(self) -> dict:
        return {
            "property_id": self.property_id,
            "sq_footage": self.sq_footage,
            "bedrooms": self.bedrooms,
            "bathrooms": self.bathrooms,
            "zipcode": self.zipcode
        }

class PropertyPredictionOutput:
    \"\"\"Production response schema contract.\"\"\"
    def __init__(self, property_id: str, predicted_price_usd: float, model_version: str, inference_latency_ms: float, status: str):
        self.property_id = property_id
        self.predicted_price_usd = predicted_price_usd
        self.model_version = model_version
        self.inference_latency_ms = inference_latency_ms
        self.status = status

    def model_dump(self) -> dict:
        return {
            "property_id": self.property_id,
            "predicted_price_usd": self.predicted_price_usd,
            "model_version": self.model_version,
            "inference_latency_ms": self.inference_latency_ms,
            "status": self.status
        }

# 2. Production Inference Service Class
class RealEstateInferenceService:
    \"\"\"Thread-safe, in-memory model serving engine with validation & telemetry.\"\"\"
    def __init__(self, model_pipeline, model_version: str = "v1.0.0"):
        self.model = model_pipeline
        self.model_version = model_version
        
    def predict_single(self, payload: PropertyPredictionInput) -> PropertyPredictionOutput:
        start_time = time.perf_counter()
        
        # Convert validated Pydantic model into DataFrame matching pipeline feature contract
        input_df = pd.DataFrame([{
            "sq_footage": payload.sq_footage,
            "bedrooms": payload.bedrooms,
            "bathrooms": payload.bathrooms,
            "zipcode": payload.zipcode
        }])
        
        try:
            raw_pred = self.model.predict(input_df)[0]
            # Ensure price cannot be negative
            clean_price = float(np.maximum(raw_pred, 50000.0))
            status = "SUCCESS"
        except Exception as e:
            # Fallback heuristic in case of internal model failure
            clean_price = float(payload.sq_footage * 350.0) # $350/sqft fallback
            status = f"FALLBACK_DEGRADED: {str(e)}"
            
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        
        return PropertyPredictionOutput(
            property_id=payload.property_id,
            predicted_price_usd=round(clean_price, 2),
            model_version=self.model_version,
            inference_latency_ms=round(latency_ms, 2),
            status=status
        )

# Instantiate service using our previously trained full_pipeline
service = RealEstateInferenceService(model_pipeline=full_pipeline, model_version="v2026.11.1")

# 3. Test Service with Valid Request
valid_request = PropertyPredictionInput(
    property_id="PROP_SF_882",
    sq_footage=2150.0,
    bedrooms=3,
    bathrooms=2.5,
    zipcode="94107"
)

response = service.predict_single(valid_request)

print("=" * 65)
print("PRODUCTION INFERENCE SERVICE EXECUTION TEST")
print("=" * 65)
print(f"Request Payload:  {valid_request.model_dump()}")
print(f"Response Payload: {response.model_dump()}")
print("=" * 65)

# 4. Test Schema Contract Validation Defense (Handling Invalid Zipcode)
try:
    invalid_request = PropertyPredictionInput(
        property_id="PROP_ERR",
        sq_footage=1500.0,
        bedrooms=2,
        bathrooms=1.0,
        zipcode="INVALID_ZIP"
    )
except Exception as err:
    print(f"Defensive Input Validation Passed: Correctly caught invalid input:")
    print(f"Error Message: {err}")
"""))

    # Section 13
    cells.append(("markdown", """# SECTION 13 — Model Deployment Architecture

### 13.1 Deployment Options Comparison
Once a model is serialized and packaged, engineers must select an execution environment based on scale, latency, and operational budget:

| Deployment Option | Typical Tech Stack | When to Use | Scalability & Elasticity | Infrastructure & Maintenance Cost | Operational Complexity |
|---|---|---|---|---|---|
| **Local Application** | Embedded SQLite, Desktop GUI | Internal developer testing, offline edge tools. | None (Single workstation). | Free (Uses existing machine). | Minimal. |
| **Streamlit / Gradio** | Python, WebSockets | Internal stakeholder demos, proof-of-concept validation. | Poor (< 20 concurrent users). | Very Low ($10 - $50/mo). | Low. |
| **FastAPI on Single VM** | Nginx, Gunicorn, Uvicorn on EC2 | Low-to-medium throughput applications (< 150 RPS). | Manual scaling / vertical scaling. | Low ($30 - $150/mo). | Moderate. |
| **Serverless Containers**| AWS Lambda, Google Cloud Run | Burst-heavy, unpredictable workloads (0 to 1,000 RPS). | Automatic scale-to-zero and instant scale-up. | Pay-per-request (Extremely cheap for low volume). | Low-Moderate (No cluster to manage). |
| **Kubernetes (K8s)** | EKS, GKE, KServe, Triton | High-scale enterprise platforms (> 1,000 RPS, multi-model). | Extreme elasticity (HPA, cluster auto-scaler). | High ($500 - $10,000+/mo). | Very High (Requires dedicated DevOps / SRE). |
| **Managed Cloud ML** | AWS SageMaker, Vertex AI | Teams prioritizing fast deployment over cost control. | Managed auto-scaling endpoints. | High (2x-3x markup over raw compute). | Moderate. |
| **Edge Devices** | ONNX Runtime, TensorRT, CoreML| IoT cameras, autonomous vehicles, offline mobile apps. | Distributed across millions of physical edge units. | Zero cloud serving cost (Runs on client hardware). | High (Firmware updates, constrained RAM). |

---

### 13.2 Deployment Decision Matrix
Use this architectural logic to select your deployment runtime:

```
[Need real-time prediction?]
      |
      +---> NO  --> [BATCH DEPLOYMENT]: Scheduled Airflow DAG / cron job querying database.
      |
      +---> YES --> [Must it run offline with zero internet?]
                          |
                          +---> YES --> [EDGE RUNTIME]: ONNX / CoreML embedded in client app.
                          |
                          +---> NO  --> [Does traffic scale from 0 to sporadic bursts?]
                                              |
                                              +---> YES --> [SERVERLESS]: Google Cloud Run / AWS Lambda.
                                              |
                                              +---> NO  --> [Do you need >1,000 RPS across 20+ models?]
                                                                  |
                                                                  +---> YES --> [KUBERNETES]: EKS/GKE with KServe.
                                                                  |
                                                                  +---> NO  --> [DOCKER ON VM]: FastAPI on Linux VM.
```

---

### 13.3 De-Mystifying Kubernetes: When to Avoid It
A major mistake in modern engineering is treating **Kubernetes** as the default runtime for every ML project. 

Operating a Kubernetes cluster requires configuring control planes, etcd databases, ingress controllers, CNI network overlays, persistent volume claims, horizontal pod auto-scalers (HPA), and specialized security policies. If your model serves 50 requests per minute for an internal marketing tool, deploying Kubernetes introduces thousands of dollars in cluster management fees and hundreds of hours of debugging overhead without any business benefit. 
"""))

    return cells
