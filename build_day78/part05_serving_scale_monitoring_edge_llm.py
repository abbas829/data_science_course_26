"""part05_serving_scale_monitoring_edge_llm.py
Parts 10 through 14:
- Part 10: Deep Learning Model Serving (FastAPI Schema Pipeline, Health Checks, Error Handling)
- Part 11: Scalable AI Application Architecture (Dynamic Batching, Scaling, Mermaid Diagram, Monolith vs Microservices)
- Part 12: Deep Learning Monitoring (System vs Model Monitoring, Synthetic Drift Simulation, Confidence Degradation)
- Part 13: Edge AI and Mobile Deployment (Cloud vs Edge Trade-Offs, Hardware Accelerators, Comparison Table)
- Part 14: Introduction to LLM Inference Systems (Prefill vs Decode, KV Cache Memory Formulations, TPS, TTFT)
"""

def get_cells():
    cells = []

    # Part 10
    cells.append(("markdown", """# PART 10 — Deep Learning Model Serving

### 10.1 Serving Paradigms for Deep Learning
Exposing a deep neural network to production applications requires selecting the appropriate serving topology:

```
+----------------------------------------------------------------------------------------------------+
|                                    DEEP LEARNING SERVING TOPOLOGIES                                 |
|                                                                                                    |
|  [Pattern]                 [Transport / Engine]        [Latency Profile]    [Ideal Use Case]       |
|  1. Synchronous REST/gRPC   FastAPI / Triton / Envoy    Sub-30 ms            Real-time interactive |
|  2. Asynchronous Queue      Celery / RabbitMQ / SQS     100 ms to seconds    Document OCR / Audio  |
|  3. Streaming Pipeline      Kafka / Flink / Triton      Continuous streams   Video stream analysis |
|  4. Scheduled Batch         Airflow / Ray / Spark       Hours (High QPS)     Nightly medical audits|
|  5. Embedded Edge           TFLite / ONNX / CoreML      Sub-5 ms (Offline)   Mobile camera filter  |
+----------------------------------------------------------------------------------------------------+
```

---

### 10.2 Production Serving Architecture with Schema Contracts
Let us build a self-contained, high-performance deep learning inference service in Python featuring:
- In-memory model singleton initialization (zero per-request disk I/O).
- Strict schema validation enforcing input bounds and tensor shapes.
- Defensive exception handling and graceful error responses.
- Production health-check endpoints (`/healthz` and `/readyz`).
"""))

    # Part 10 Code
    cells.append(("code", """import time
import numpy as np
import tensorflow as tf
from typing import Optional

# 1. Define Production Request and Response Contracts
class DigitPredictionRequest:
    \"\"\"Validates incoming image payload with strict shape and value constraints.\"\"\"
    def __init__(self, image_id: str, pixel_values: list[float]):
        if len(pixel_values) != 64:
            raise ValueError(f"Payload error: Expected exactly 64 pixels (8x8), received {len(pixel_values)}.")
        
        arr = np.array(pixel_values, dtype=np.float32)
        if (arr < 0.0).any() or (arr > 16.0).any():
            raise ValueError("Payload error: Pixel values must fall within raw range [0.0, 16.0].")
            
        self.image_id = str(image_id)
        self.pixel_values = arr

class DigitPredictionResponse:
    \"\"\"Production response schema with latency and class probabilities.\"\"\"
    def __init__(self, image_id: str, predicted_class: int, confidence: float, latency_ms: float, status: str):
        self.image_id = image_id
        self.predicted_class = int(predicted_class)
        self.confidence = float(confidence)
        self.latency_ms = float(latency_ms)
        self.status = status

    def to_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "predicted_class": self.predicted_class,
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 2),
            "status": self.status
        }

# 2. Production Inference Engine Class
class ProductionDLServingService:
    \"\"\"Thread-safe, in-memory model serving engine with validation, health checks, and fallback.\"\"\"
    def __init__(self, model_path: str, model_version: str = "v1.0.0"):
        self.model_version = model_version
        self.is_ready = False
        
        # Load model into RAM once at startup (Singleton)
        try:
            self.model = tf.keras.models.load_model(model_path)
            # Warm-up run to compile graph
            dummy_input = np.zeros((1, 8, 8, 1), dtype=np.float32)
            _ = self.model(dummy_input, training=False)
            self.is_ready = True
        except Exception as e:
            self.model = None
            self.init_error = str(e)
            
    def health_check(self) -> dict:
        return {
            "status": "HEALTHY" if self.is_ready else "DEGRADED",
            "model_version": self.model_version,
            "ready": self.is_ready
        }
        
    def predict_single(self, request: DigitPredictionRequest) -> DigitPredictionResponse:
        if not self.is_ready:
            raise RuntimeError("Inference service is not ready to accept traffic.")
            
        t_start = time.perf_counter()
        
        # Consistent preprocessing
        normalized = (request.pixel_values / 16.0).reshape(1, 8, 8, 1)
        
        # Forward pass (training=False disables dropout)
        probs = self.model(normalized, training=False).numpy()[0]
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        
        return DigitPredictionResponse(
            image_id=request.image_id,
            predicted_class=predicted_class,
            confidence=confidence,
            latency_ms=latency_ms,
            status="SUCCESS"
        )

# Instantiate Service
service = ProductionDLServingService(model_path=saved_artifact_path, model_version="v1.0.0")

print("=" * 65)
print("DEEP LEARNING MODEL SERVING SERVICE INITIALIZATION")
print("=" * 65)
print(f"Health Probe (/readyz): {service.health_check()}")

# 3. Test Valid Prediction Request
valid_payload = DigitPredictionRequest(
    image_id="IMG_SCAN_001",
    pixel_values=list(X_raw[3]) # Digit 3
)
response = service.predict_single(valid_payload)
print(f"Inference Request Processed: {response.to_dict()}")

# 4. Test Schema Contract Validation Defense
try:
    bad_payload = DigitPredictionRequest(
        image_id="IMG_ERR",
        pixel_values=[1.0, 2.0] # Corrupted: only 2 pixels!
    )
except ValueError as val_err:
    print(f"Defensive Contract Passed: Correctly caught invalid input -> {val_err}")
print("=" * 65)
"""))

    # Part 11
    cells.append(("markdown", """# PART 11 — Scalable AI Application Architecture

### 11.1 Dynamic Batching & Concurrency
In high-scale deep learning serving, single-sample ($B=1$) execution underutilizes GPU Tensor Cores. 

A **Dynamic Batcher** (e.g., inside Triton Inference Server) sits between incoming HTTP threads and the hardware worker. It buffers individual incoming requests for a micro-window (e.g., $5\text{ ms}$ max queue delay). If 16 requests arrive during that window, they are concatenated into a single $(16, H, W, C)$ tensor, processed in parallel in a single GPU/CPU pass, and sliced back into individual responses. This increases hardware throughput by **5x to 10x** with imperceptible latency penalty.

---

### 11.2 Scalable Inference Service Architecture

```mermaid
flowchart TD
    Client["Client Traffic (10,000 RPS)"] -->|HTTPS| Gateway["API Gateway / Envoy Ingress"]
    
    subgraph Routing_and_Caching["Ingress & Caching Layer"]
        Gateway --> Router["Ingress Router & Load Balancer"]
        Router --> Cache["In-Memory Cache (Redis)<br/>Prediction Dedup"]
    end
    
    subgraph Model_Serving_Cluster["Stateless Inference Fleet (Kubernetes / Triton)"]
        Router --> DynamicBatcher["Dynamic Batching Queue<br/>(Max 5ms / Batch=32)"]
        DynamicBatcher --> Worker1["Triton Worker Pod 1 (GPU/CPU)"]
        DynamicBatcher --> Worker2["Triton Worker Pod 2 (GPU/CPU)"]
        DynamicBatcher --> WorkerN["Triton Worker Pod N (Auto-Scaled)"]
    end
    
    subgraph Telemetry_and_Storage["Observability & Storage Layer"]
        Worker1 --> Telemetry["Prometheus Metrics & PSI Drift Radar"]
        Worker1 --> S3["Object Storage (Model Registry / Audit Logs)"]
    end
```

---

### 11.3 Monolithic vs. Distributed Microservice Trade-Offs
- **Monolith:** Data preprocessing, neural network inference, and database logic combined in a single Python container. Simple to deploy, zero network latency between components; limited by Python's Global Interpreter Lock (GIL) and couples CPU-bound preprocessing to expensive GPU instances.
- **Decoupled Microservices:** Preprocessing runs on cheap, elastic CPU nodes; inference runs on dedicated Triton GPU nodes. Maximizes hardware efficiency, isolates failures, but introduces minor inter-service network serialization overhead (gRPC).
"""))

    # Part 12
    cells.append(("markdown", """# PART 12 — Deep Learning Monitoring

### 12.1 The Two Pillars of Deep Learning Observability
1. **System Telemetry:** Tracks physical infrastructure health: GPU Core Utilization, VRAM allocated vs. reserved, CPU Load, Host RAM, p95/p99 Latency, and HTTP 5xx error spikes.
2. **Model & Data Telemetry:** Tracks statistical degradation:
   - **Input Image Drift:** Sudden changes in camera sensor lighting, blurriness, contrast, or resolution.
   - **Prediction Drift:** Output probability distribution shifting drastically (e.g., class 0 jumped from 10% to 55%).
   - **Confidence Degradation:** Mean maximum Softmax probability ($\max_c P(y=c|x)$) decaying from 0.94 to 0.62, signaling out-of-distribution inputs.

Let us simulate production input camera drift (severe Gaussian noise corruption) and demonstrate how an automated monitoring engine detects confidence decay and distribution shift.
"""))

    # Part 12 Code
    cells.append(("code", """import numpy as np
import pandas as pd
from scipy import stats

def compute_monitoring_health_report(
    clean_baseline_probs: np.ndarray,
    production_traffic_probs: np.ndarray
) -> dict:
    \"\"\"Calculates statistical confidence decay and prediction distribution drift.\"\"\"
    # 1. Confidence Metrics (Max Softmax Probability)
    baseline_conf = np.max(clean_baseline_probs, axis=1)
    prod_conf = np.max(production_traffic_probs, axis=1)
    
    mean_base_conf = float(np.mean(baseline_conf))
    mean_prod_conf = float(np.mean(prod_conf))
    conf_decay_pct = ((mean_base_conf - mean_prod_conf) / mean_base_conf) * 100.0
    
    # 2. Prediction Class Distributions
    base_classes = np.argmax(clean_baseline_probs, axis=1)
    prod_classes = np.argmax(production_traffic_probs, axis=1)
    
    # Wasserstein (Earth Mover's) Distance between predicted class frequencies
    base_dist = np.bincount(base_classes, minlength=10) / len(base_classes)
    prod_dist = np.bincount(prod_classes, minlength=10) / len(prod_classes)
    dist_shift_score = float(stats.wasserstein_distance(base_dist, prod_dist))
    
    # 3. Decision Policies
    is_confidence_alarm = conf_decay_pct >= 15.0 # Greater than 15% drop in confidence
    is_drift_alarm = dist_shift_score >= 0.05
    
    return {
        "baseline_mean_confidence": round(mean_base_conf, 4),
        "production_mean_confidence": round(mean_prod_conf, 4),
        "confidence_decay_pct": round(conf_decay_pct, 2),
        "distribution_shift_score": round(dist_shift_score, 4),
        "confidence_alarm_triggered": is_confidence_alarm,
        "prediction_drift_alarm_triggered": is_drift_alarm,
        "system_status": "ALERT: SEVERE OUT-OF-DISTRIBUTION DRIFT DETECTED" if (is_confidence_alarm or is_drift_alarm) else "HEALTHY"
    }

# Baseline Clean Traffic Predictions
baseline_probs = cnn_model.predict(X_test_img, verbose=0)

# Simulate Production Scenario A: Normal Stable Traffic (Minor sensor variance)
stable_prod_img = (X_test_img + rng.normal(0, 0.02, size=X_test_img.shape)).clip(0, 1)
stable_probs = cnn_model.predict(stable_prod_img, verbose=0)
report_stable = compute_monitoring_health_report(baseline_probs, stable_probs)

# Simulate Production Scenario B: Severe Sensor Drift (Lens smudge / high-variance thermal noise)
drifted_prod_img = (X_test_img * 0.4 + rng.normal(0.4, 0.25, size=X_test_img.shape)).clip(0, 1)
drifted_probs = cnn_model.predict(drifted_prod_img, verbose=0)
report_drifted = compute_monitoring_health_report(baseline_probs, drifted_probs)

print("=" * 70)
print("DEEP LEARNING MODEL MONITORING & STATISTICAL DRIFT AUDIT")
print("=" * 70)
print(f"Scenario 1 (Normal Operations):")
print(f"  Mean Confidence: {report_stable['production_mean_confidence']*100:.2f}% | Decay: {report_stable['confidence_decay_pct']}%")
print(f"  Distribution Shift Score: {report_stable['distribution_shift_score']} | Status: {report_stable['system_status']}")
print("-" * 70)
print(f"Scenario 2 (Corrupted Production Traffic):")
print(f"  Mean Confidence: {report_drifted['production_mean_confidence']*100:.2f}% | Decay: {report_drifted['confidence_decay_pct']}%")
print(f"  Distribution Shift Score: {report_drifted['distribution_shift_score']} | Status: >>> {report_drifted['system_status']} <<<")
print("=" * 70)
"""))

    # Part 13
    cells.append(("markdown", """# PART 13 — Edge AI and Mobile Deployment

### 13.1 Cloud vs. Edge Inference: Architectural Trade-Offs
Deploying deep learning systems is fundamentally a choice between centralized **Cloud Serving** and decentralized **Edge Execution**:

| Architectural Dimension | Cloud-Based Inference | Edge & Mobile AI Inference |
|---|---|---|
| **Latency** | Network latency bound ($50\text{ to }250\text{ ms}$). | Zero network latency (Sub-5 ms real-time). |
| **Connectivity Requirement**| Mandatory high-speed internet. | 100% offline autonomy (zero network required). |
| **Data Privacy & Compliance**| Raw biometric/medical data transmitted over WAN. | Data remains on user physical device (GDPR safe). |
| **Infrastructure Cost** | Ongoing cloud VM & egress fees (\$ thousands/mo).| Zero server cost (Runs on client compute). |
| **Compute Constraints** | Elastic multi-GPU clusters (H100/A100). | Constrained RAM (< 2 GB), battery power, thermal limits. |
| **Model Size Ceiling** | Hundreds of Gigabytes (LLMs, multi-billion). | Compact models ($\le 50\text{ MB}$, MobileNet, TFLite). |
| **Software Updates** | Instant rolling deployment via container registry.| Slow firmware updates subject to App Store reviews. |

---

### 13.2 Hardware Accelerators at the Edge
Modern edge platforms utilize specialized Neural Processing Units (NPUs):
- **Apple Neural Engine (ANE):** Integrated matrix math units delivering 35+ TOPS on mobile devices.
- **Google Coral Edge TPU:** ASIC accelerator processing 4 TOPS on 2 watts of power via USB or M.2.
- **NVIDIA Jetson:** Embedded GPU architectures supporting TensorRT for autonomous drones and robotics.
"""))

    # Part 14
    cells.append(("markdown", """# PART 14 — Introduction to LLM Inference Systems

### 14.1 The Two Phases of Transformer Inference
Large Language Models (LLMs) operate under two radically different computational phases during inference:

```
[Prompt: "The capital of France is"] ---> [PHASE 1: PREFILL PHASE] ---> Generates First Token: "Paris"
                                            - High Parallelism (Compute-Bound)
                                            - Evaluates full prompt in one matrix multiply
                                            - High GPU Tensor Core saturation
                                                    |
                                                    v
                                         [PHASE 2: DECODE PHASE]   ---> Generates Next Tokens: ",\nand its..."
                                            - Autoregressive Step-by-Step (Memory-Bound!)
                                            - Generates exactly 1 token per forward pass
                                            - Bound by GPU VRAM Memory Bandwidth
```

---

### 14.2 Key-Value (KV) Cache Memory Sizing
In autoregressive generation, computing self-attention requires the Key ($K$) and Value ($V$) projections of all prior tokens. Without caching, generating token $t$ requires recomputing attention over all $t-1$ tokens, incurring $O(T^2)$ computational complexity.

The **KV Cache** stores prior keys and values in GPU VRAM, reducing decode complexity to $O(T)$ per token. However, the KV cache grows dynamically with batch size and context length!

The memory required to store the KV cache in bytes is formulated as:

$$\text{KV Cache Memory (Bytes)} = 2 \times n_{\text{layers}} \times n_{\text{heads}} \times d_{\text{head}} \times L_{\text{context}} \times B \times P_{\text{bytes}}$$

Where:
- $2$: Accounts for both Key and Value tensors.
- $n_{\text{layers}}$: Number of Transformer layers.
- $n_{\text{heads}}$: Number of attention heads (or key-value heads in GQA).
- $d_{\text{head}}$: Dimension per head ($d_{\text{model}} / n_{\text{heads}}$).
- $L_{\text{context}}$: Sequence length in tokens.
- $B$: Concurrent batch size.
- $P_{\text{bytes}}$: Bytes per parameter (2 for FP16, 1 for INT8).

Let us compute the memory requirements for a standard 7-Billion parameter LLM.
"""))

    # Part 14 Code
    cells.append(("code", """def calculate_llm_inference_memory(
    num_params_billions: float = 7.0,
    weight_precision_bits: int = 16, # FP16 = 16 bits (2 bytes)
    num_layers: int = 32,
    num_kv_heads: int = 32,
    head_dim: int = 128,
    context_length: int = 4096,
    batch_size: int = 4
) -> dict:
    \"\"\"Calculates exact GPU VRAM memory requirements for weights and KV cache.\"\"\"
    
    # 1. Static Model Weights Footprint
    bytes_per_param = weight_precision_bits / 8.0
    weight_memory_gb = (num_params_billions * 1e9 * bytes_per_param) / (1024**3)
    
    # 2. Dynamic KV Cache Footprint (FP16 = 2 bytes)
    kv_bytes_per_element = 2.0
    total_elements_per_token = 2 * num_layers * num_kv_heads * head_dim
    kv_cache_bytes = total_elements_per_token * context_length * batch_size * kv_bytes_per_element
    kv_cache_memory_gb = kv_cache_bytes / (1024**3)
    
    # 3. Activation & System Overhead (Rule of thumb: ~20% of weights)
    overhead_gb = weight_memory_gb * 0.20
    total_vram_required_gb = weight_memory_gb + kv_cache_memory_gb + overhead_gb
    
    return {
        "model_parameters": f"{num_params_billions}B",
        "precision": f"{weight_precision_bits}-bit",
        "static_weights_vram_gb": round(weight_memory_gb, 2),
        "kv_cache_vram_gb": round(kv_cache_memory_gb, 2),
        "system_overhead_gb": round(overhead_gb, 2),
        "total_minimum_vram_gb": round(total_vram_required_gb, 2),
        "recommended_gpu": "NVIDIA RTX 4090 (24 GB) or A10G (24 GB)" if total_vram_required_gb <= 24 else "NVIDIA A100 (40GB/80GB)"
    }

llm_sizing = calculate_llm_inference_memory(
    num_params_billions=7.0,
    weight_precision_bits=16,
    num_layers=32,
    num_kv_heads=32,
    head_dim=128,
    context_length=4096,
    batch_size=4
)

print("=" * 70)
print("LARGE LANGUAGE MODEL (LLM) INFERENCE VRAM MEMORY AUDIT")
print("=" * 70)
print(f"Model Configuration:     {llm_sizing['model_parameters']} Params ({llm_sizing['precision']})")
print(f"Static Model Weights:    {llm_sizing['static_weights_vram_gb']} GB VRAM")
print(f"Dynamic KV Cache:        {llm_sizing['kv_cache_vram_gb']} GB VRAM (Context: 4,096 | Batch: 4)")
print(f"Activation Overhead:     {llm_sizing['system_overhead_gb']} GB VRAM")
print("-" * 70)
print(f"Total Minimum VRAM:      {llm_sizing['total_minimum_vram_gb']} GB")
print(f"Hardware Allocation:     >>> {llm_sizing['recommended_gpu']} <<<")
print("=" * 70)
print("Key Takeaway: Dynamic KV cache expands with context length and concurrent users,")
print("often exceeding the memory footprint of the static model weights themselves!")
"""))

    return cells
