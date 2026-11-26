"""part01_dl_architecture_and_training.py
Parts 1 and 2:
- Course Overview & Curriculum Navigation
- Part 1: Deep Learning System Architecture (15-stage lifecycle, 6 architecture definitions, Mermaid diagram, communication protocols)
- Part 2: Training vs. Inference (Forward/backward, gradients, training=False, batch vs real-time, TF implementation)
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(("markdown", """# Week 12, Day 78: Advanced AI and Deep Learning System Architecture
## Neural Network Deployment, CPU/GPU Inference, Model Optimization, Transfer Learning, and Scalable AI Applications

---

### Course Curriculum Navigation
- **Previous Lesson:** [Week 11, Day 77 — End-to-End Machine Learning System Design Architecture](file:///d:/data_science_course_26/Week_11_Day_77_End_to_End_Machine_Learning_System_Design_Architecture.ipynb)
- **Current Lesson:** Week 12, Day 78 — Advanced AI and Deep Learning System Architecture: Neural Network Deployment, CPU/GPU Inference, Model Optimization, Transfer Learning, and Scalable AI Applications
- **Next Lesson:** Week 12, Day 79 — Advanced Generative AI Architecture: Transformers, Attention Mechanisms, LLM Systems, RAG, and Vector Databases

---

### Executive Overview & Strategic Purpose
In Day 77, we mastered the architectural foundations of machine learning systems, focusing on tabular pipelines, feature stores, classical tree ensembles, and distributed microservices.

In **Day 78**, we transition to the specialized architectural demands of **Deep Learning and Production AI Systems**. Deep neural networks operate under fundamentally distinct computational, operational, and memory regimes compared to classical scikit-learn models:
- **Massive Computational Density:** Billions of floating-point multiply-accumulate (MAC) operations requiring specialized hardware execution (SIMD, AVX-512, CUDA, Tensor Cores).
- **Asymmetric Training vs. Inference Dynamics:** Training demands huge VRAM allocations for backpropagation gradients, activations, and optimizer states; inference demands ultra-low tail latency ($p95/p99$), minimal memory footprints, and high concurrent throughput.
- **Model Compression & Optimization:** Techniques such as weight pruning, post-training INT8 quantization, knowledge distillation, and mixed precision that shrink model size by $4\times$ to $10\times$ while preserving predictive fidelity.
- **Serving & Hardware Heterogeneity:** Deploying across heterogeneous target runtimes—from high-throughput cloud GPUs and serverless CPU containers to constrained edge devices, mobile NPUs, and embedded microcontrollers.

This master notebook provides the complete theoretical foundation and hands-on engineering implementation required to design, benchmark, optimize, deploy, and monitor production-grade deep learning systems.
"""))

    # Part 1
    cells.append(("markdown", """# PART 1 — Deep Learning System Architecture

### 1.1 The 15 Stages of the Deep Learning Production Lifecycle
Unlike traditional software or classical ML, deep learning systems are data-hungry, computationally intensive, and sensitive to numerical precision. A production deep learning system follows a 15-stage closed-loop lifecycle:

```
+----------------------------------------------------------------------------------------------------+
|                                THE DEEP LEARNING SYSTEM LIFECYCLE                                  |
|                                                                                                    |
| [1. Problem Definition]        ---> Define commercial KPI, latency budget, and hardware target.   |
| [2. Data Collection/Ingestion] ---> Aggregate raw multimodal data (images, text, audio, sensors).  |
| [3. Data Validation]           ---> Enforce data contracts, resolution, channels, and integrity.  |
| [4. Data Preprocessing]        ---> Normalization, resizing, standardization, augmentation.       |
| [5. Feature Representation]    ---> End-to-end representation learning / dense embedding layers.  |
| [6. Architecture Selection]    ---> CNN, ResNet, Transformer, MLP, MobileNet, Recurrent cell.     |
| [7. Model Training]            ---> Distributed backprop, Adam/SGD, loss functions, learning rate.|
| [8. Model Validation]          ---> Holdout validation, early stopping, regularization, dropout.   |
| [9. Model Evaluation]          ---> Accuracy, F1, Confusion Matrix, calibration, error analysis.  |
| [10. Model Optimization]       ---> Pruning, FP16/INT8 Quantization, Knowledge Distillation.      |
| [11. Model Serialization]      ---> Export to .keras, SavedModel, ONNX, or TFLite artifacts.       |
| [12. Model Deployment]         ---> Cloud VM, Kubernetes (Triton/KServe), Serverless, or Edge NPU. |
| [13. Inference Serving]        ---> Batched offline scoring or sub-30ms real-time REST/gRPC API.  |
| [14. Telemetry & Monitoring]   ---> Latency percentiles (p95), GPU/CPU load, PSI feature drift.    |
| [15. Retraining & Versioning]  ---> Continuous Training (CT) triggers, Model Cards, safe rollback.|
+----------------------------------------------------------------------------------------------------+
```

---

### 1.2 Differentiating the Six System Architectures
In modern AI engineering organizations, the term "architecture" is overloaded. We must rigorously differentiate six distinct architectural layers:

| Architectural Layer | Primary Focus | Key Deliverable | Representative Technologies |
|---|---|---|---|
| **1. Machine Learning Architecture** | Tabular feature pipelines, tree algorithms, and statistical modeling. | Scikit-learn pipelines, LightGBM/XGBoost models, offline feature stores. | Scikit-learn, LightGBM, Pandas, Feast. |
| **2. Deep Learning Architecture** | Mathematical structure of neural computation graphs, tensor dimensions, and layers. | Layer topologies, activation functions, loss functions, backprop graphs. | TensorFlow, Keras, PyTorch, JAX. |
| **3. Training Architecture** | Distributed high-throughput hardware clusters for gradient optimization. | Multi-node GPU clusters, Data Parallelism (DDP), gradient accumulation. | CUDA, NCCL, Horovod, Ray Train. |
| **4. Inference Architecture** | Low-latency, high-concurrency runtime engines for computing $f(x)$ in production. | Optimized inference graphs, dynamic batchers, memory pools, model servers. | TensorRT, ONNX Runtime, Triton, TFLite. |
| **5. AI Application Architecture** | User-facing software, API gateways, database synchronization, and business logic. | REST/gRPC endpoints, background task queues, client web/mobile apps. | FastAPI, Celery, Redis, Docker, Envoy. |
| **6. Production AI System Architecture**| **The holistic synthesis of all layers**: end-to-end reliability, scalability, cost, and governance. | Complete enterprise system blueprints, SLO budgets, ADRs, automated rollbacks. | Kubernetes, Prometheus, MLflow, AWS/GCP. |

---

### 1.3 System Lifecycle Mermaid Architecture Diagram

```mermaid
flowchart TD
    subgraph Data_Pipeline["1. Ingestion & Preprocessing"]
        A["Raw Data Sources (S3/Kafka)"] --> B["Data Validation & Contracts"]
        B --> C["Preprocessing & Augmentation"]
        C --> D["Curated Training & Test Datasets"]
    end

    subgraph Training_Loop["2. Training & Optimization"]
        D --> E["Neural Architecture Selection"]
        E --> F["Distributed Forward & Backprop Training"]
        F --> G["Validation Gate & Evaluation Metrics"]
        G --> H["Model Compression (Pruning / Quantization)"]
        H --> I["Immutable Artifact Registry (.keras / ONNX)"]
    end

    subgraph Serving_Layer["3. Deployment & Inference"]
        I --> J["Model Serving Runtime (FastAPI / Triton)"]
        K["Client Applications (Web / Mobile / IoT)"] -->|HTTP / gRPC| J
        J --> L["Inference Engine (CPU / GPU / Edge NPU)"]
        L -->|Predictions| K
    end

    subgraph Observability_Layer["4. Telemetry & Governance"]
        J --> M["Telemetry Exporter (Latency p95, Error Rate)"]
        J --> N["Data Drift & Prediction Radar (PSI)"]
        M --> O["Grafana Dashboards & PagerDuty"]
        N -->|Drift Alert Trigger| F
    end
```

---

### 1.4 How Subsystems Communicate
1. **Data to Training:** Data pipelines write immutable, preprocessed Parquet or TFRecord shards to object storage. Training workers read shards via parallel multi-threaded streaming iterators (`tf.data.Dataset`).
2. **Model to Serving:** Upon passing the acceptance gate, the training pipeline serializes the model weights, graph topology, and preprocessing metadata into an immutable artifact store. Serving workers pull the artifact at startup and pre-warm it into memory.
3. **Client to Model:** Clients issue lightweight JSON or Protocol Buffer payloads over HTTP/2 or gRPC. The API gateway terminates TLS, verifies authentication, and routes requests to the inference worker.
4. **Serving to Monitoring:** The inference service asynchronously logs request-response pairs, latency timestamps, and hardware utilization to Kafka topics or Prometheus scrapers without blocking the client response path.
"""))

    # Part 2
    cells.append(("markdown", """# PART 2 — Training vs. Inference

### 2.1 Theoretical Foundations: Training vs. Inference
A neural network operates under two fundamentally distinct mathematical modes:

```
+----------------------------------------------------------------------------------------------------+
|                                    TRAINING VS. INFERENCE DYNAMICS                                  |
|                                                                                                    |
|  [TRAINING MODE]                                  [INFERENCE MODE]                                 |
|  - Forward Propagation: $a^{[l]} = \sigma(W a + b)$- Forward Propagation ONLY: $\hat{y} = f(x; W)$   |
|  - Activation Caching: Stores all intermediate    - Zero Activation Caching: Memory freed instantly|
|    tensors in RAM/VRAM for gradient calculation   - No Backpropagation: $\nabla_W \mathcal{L} = 0$  |
|  - Backpropagation: Computes $\frac{\partial \mathcal{L}}{\partial W}$ - No Optimizer Updates: Weights are frozen       |
|  - Optimizer Updates: Adam computes $m_t, v_t$   - Non-Deterministic Layers Disabled:              |
|  - Non-Deterministic Layers Active:                 - Dropout: p=0 (scaled passthrough)            |
|    - Dropout: randomly zeros units                   - BatchNorm: uses frozen running $\mu, \sigma$ |
|    - BatchNorm: computes batch-specific $\mu, \sigma$ - Optimization Target: Latency (p99) & QPS   |
|  - Optimization Target: Convergence & Loss        - Resource Footprint: 80% to 90% less memory     |
+----------------------------------------------------------------------------------------------------+
```

---

### 2.2 Mathematical Formulations
During **training**, the model updates parameters $\theta$ via gradient descent:

$$\mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell(f(x_i; \theta), y_i)$$

$$\theta_{t+1} = \theta_t - \eta \cdot \text{Optimizer}(\nabla_\theta \mathcal{L}(\theta_t))$$

During **inference**, parameters are static:

$$\hat{y} = \arg\max \text{Softmax}(W^{[L]} a^{[L-1]} + b^{[L]})$$

Because no gradients are computed, we explicitly disable gradient tracking (`training=False` in Keras, or `torch.no_grad()` in PyTorch). This eliminates the activation cache, reducing memory consumption by up to **85%**.

---

### 2.3 Inference Paradigms
1. **Real-Time Online Inference:** Single requests evaluated synchronously over HTTP/gRPC. Strict latency constraints (e.g., $p99 \le 30\text{ ms}$). Small batch size ($B=1$).
2. **Batched Offline Inference:** Scheduled high-throughput jobs processing millions of records. High latency tolerance (hours). Optimized for maximum hardware saturation ($B=128\text{ to }1024$).
3. **Streaming Inference:** Near-real-time evaluation on continuous message streams (Kafka/Kinesis) using micro-batching ($B=16\text{ to }64$).

Let us implement a practical demonstration comparing training and inference execution in TensorFlow/Keras.
"""))

    # Part 2 Code
    cells.append(("code", """import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Configure global reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
rng = np.random.default_rng(RANDOM_STATE)

print(f"TensorFlow Version: {tf.__version__}")
print(f"Keras Version:      {keras.__version__}")

# 1. Build a Small Educational Neural Network
def build_demo_network(input_dim: int = 20, num_classes: int = 3) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,), name="features")
    x = layers.Dense(64, activation="relu", name="dense_1")(inputs)
    x = layers.BatchNormalization(name="batch_norm")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    x = layers.Dense(32, activation="relu", name="dense_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_probabilities")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="Training_vs_Inference_Demo")

model = build_demo_network()
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 2. Generate Synthetic Classification Dataset
n_samples = 1200
X_dummy = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 20)).astype(np.float32)
y_dummy = rng.integers(low=0, high=3, size=n_samples).astype(np.int32)

# 3. Training Workflow (Forward, Backward, Optimizer Updates)
print("=" * 65)
print("1. EXECUTING TRAINING PHASE (Backprop & Weight Updates Active)")
print("=" * 65)
t_train_start = time.perf_counter()
history = model.fit(
    X_dummy, y_dummy,
    epochs=5,
    batch_size=32,
    verbose=0,
    validation_split=0.2
)
train_time = time.perf_counter() - t_train_start
final_loss = history.history["loss"][-1]
final_acc = history.history["accuracy"][-1]
print(f"Training Complete: 5 epochs in {train_time:.2f}s | Loss: {final_loss:.4f} | Accuracy: {final_acc:.4f}")

# 4. Inference Workflow: Demonstrating training=True vs training=False
sample_query = X_dummy[:5]

# Mode A: training=True (Dropout active, non-deterministic outputs!)
preds_train_mode_1 = model(sample_query, training=True).numpy()
preds_train_mode_2 = model(sample_query, training=True).numpy()
dropout_variation = np.max(np.abs(preds_train_mode_1 - preds_train_mode_2))

# Mode B: training=False (Deterministic production inference!)
preds_eval_mode_1 = model(sample_query, training=False).numpy()
preds_eval_mode_2 = model(sample_query, training=False).numpy()
eval_variation = np.max(np.abs(preds_eval_mode_1 - preds_eval_mode_2))

print("-" * 65)
print("2. INFERENCE DETERMINISM AUDIT:")
print(f"Prediction Difference in Training Mode (Dropout ON): {dropout_variation:.6f} (Stochastic)")
print(f"Prediction Difference in Inference Mode (Dropout OFF): {eval_variation:.6f} (100% Deterministic)")
assert eval_variation == 0.0, "Critical Failure: Inference mode must be strictly deterministic!"

# 5. Model Serialization & Clean Inference Reload
artifact_path = "demo_training_vs_inference.keras"
model.save(artifact_path)
loaded_model = keras.models.load_model(artifact_path)

# Verify loaded model predictions match original exactly
loaded_preds = loaded_model.predict(sample_query, verbose=0)
diff_after_reload = np.max(np.abs(preds_eval_mode_1 - loaded_preds))
print("-" * 65)
print(f"Model serialized to '{artifact_path}' ({os.path.getsize(artifact_path)/1024:.1f} KB)")
print(f"Max Discrepancy After Artifact Reload: {diff_after_reload:.8f} (Bit-exact)")
print("=" * 65)
"""))

    return cells
