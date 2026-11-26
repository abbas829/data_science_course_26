"""part02_hardware_and_foundations.py
Parts 3 and 4:
- Part 3: CPU vs. GPU Computing (Hardware Architecture, CUDA, Memory Bandwidth, Hardware Detection)
- Part 4: Neural Network Implementation (TF/Keras vs PyTorch, Digits Dataset, Architecture, Training, Evaluation)
"""

def get_cells():
    cells = []

    # Part 3
    cells.append(("markdown", """# PART 3 — CPU vs. GPU Computing

### 3.1 Hardware Architecture: Latency-Oriented vs. Throughput-Oriented
Deep learning performance is dictated by the underlying microarchitecture of the compute hardware. Modern systems leverage two complementary processing paradigms:

```
+----------------------------------------------------------------------------------------------------+
|                                    CPU VS. GPU MICROARCHITECTURE                                   |
|                                                                                                    |
|  [CENTRAL PROCESSING UNIT (CPU)]                  [GRAPHICS PROCESSING UNIT (GPU)]                 |
|  - Optimized for sequential latency & logic.      - Optimized for massive parallel throughput.     |
|  - 4 to 64 heavy, powerful cores.                 - 2,000 to 16,000 lightweight SIMT cores.        |
|  - Massive L1, L2, L3 caches (~64 MB).            - Small per-core cache; high register density.   |
|  - Advanced branch prediction & out-of-order.     - Tensor Cores: hardware matrix multiply (MMA).  |
|  - Memory Bandwidth: 50 to 100 GB/s (DDR5).       - Memory Bandwidth: 500 to 3,000 GB/s (HBM3/GDDR6)|
|  - Primary Strength: Single-sample (B=1) inference- Primary Strength: Batched training & inference |
|    with zero PCIe bus transfer overhead.          - Constraint: PCIe data transfer bottleneck.     |
+----------------------------------------------------------------------------------------------------+
```

---

### 3.2 The Mathematics of Matrix Multiplication (GEMM)
At the core of deep learning is **General Matrix Multiply (GEMM)**:

$$C = \alpha \cdot A \times B + \beta \cdot C$$

For two $N \times N$ matrices, GEMM requires $O(N^3)$ multiply-accumulate (MAC) operations.
- On a **CPU**, execution relies on SIMD vector registers (e.g., AVX-512 processing 16 single-precision floats per instruction).
- On a **GPU**, execution is distributed across thousands of thread warps executing in lockstep. Specialized **Tensor Cores** compute an entire $16 \times 16 \times 16$ mixed-precision matrix multiplication in a single hardware clock cycle!

---

### 3.3 The Data Transfer Bottleneck (Host to Device)
In GPU computing, data resides in system host RAM (CPU memory). Before a neural network can execute forward propagation on a GPU:
1. Input batch must be copied over the **PCIe bus** from Host RAM to GPU VRAM ($\text{Host} \to \text{Device}$).
2. Forward propagation executes in high-bandwidth VRAM.
3. Predictions must be copied back over PCIe from VRAM to Host RAM ($\text{Device} \to \text{Host}$).

$$\text{Total Latency} = t_{\text{transfer\_in}} + t_{\text{inference}} + t_{\text{transfer\_out}}$$

For small batch sizes ($B=1$) on lightweight models, **PCIe data transfer latency (2–5 ms) often exceeds the actual compute time!** Consequently, CPUs frequently deliver lower latency for single-record real-time inference.

Let us run a hardware detection check using TensorFlow to profile the host environment.
"""))

    # Part 3 Code
    cells.append(("code", """import os
import platform
import psutil
import tensorflow as tf

def detect_compute_hardware() -> dict:
    \"\"\"Detects and reports available CPU and GPU compute capabilities.\"\"\"
    cpu_info = {
        "processor": platform.processor(),
        "architecture": platform.architecture()[0],
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "available_ram_gb": round(psutil.virtual_memory().available / (1024**3), 2)
    }
    
    # TensorFlow Hardware Devices
    cpus = tf.config.list_physical_devices("CPU")
    gpus = tf.config.list_physical_devices("GPU")
    
    gpu_details = []
    if gpus:
        for gpu in gpus:
            details = tf.config.experimental.get_device_details(gpu)
            gpu_details.append({
                "device_name": gpu.name,
                "compute_capability": details.get("compute_cap", "N/A"),
                "device_type": details.get("device_name", "Unknown GPU")
            })
            
    return {
        "host_os": f"{platform.system()} {platform.release()}",
        "cpu_specs": cpu_info,
        "tf_cpu_devices": len(cpus),
        "tf_gpu_devices": len(gpus),
        "gpu_details": gpu_details,
        "acceleration_status": "GPU Acceleration ACTIVE" if gpus else "CPU Execution Mode ACTIVE (Graceful Fallback)"
    }

hardware_report = detect_compute_hardware()

print("=" * 65)
print("DEEP LEARNING COMPUTE HARDWARE DIAGNOSTIC REPORT")
print("=" * 65)
print(f"Operating System:    {hardware_report['host_os']}")
print(f"Processor:           {hardware_report['cpu_specs']['processor']}")
print(f"Physical CPU Cores:  {hardware_report['cpu_specs']['physical_cores']}")
print(f"Logical Threads:     {hardware_report['cpu_specs']['logical_cores']}")
print(f"Total System RAM:    {hardware_report['cpu_specs']['total_ram_gb']} GB")
print(f"Available RAM:       {hardware_report['cpu_specs']['available_ram_gb']} GB")
print("-" * 65)
print(f"Detected GPUs:       {hardware_report['tf_gpu_devices']}")
print(f"Execution Status:    >>> {hardware_report['acceleration_status']} <<<")
if hardware_report['tf_gpu_devices'] == 0:
    print("Architectural Note: CPU execution is fully supported.")
    print("All models and pipelines in this notebook are designed to run efficiently on standard CPUs.")
print("=" * 65)
"""))

    # Part 4
    cells.append(("markdown", """# PART 4 — Neural Network Implementation

### 4.1 Framework Paradigms: TensorFlow/Keras vs. PyTorch
In enterprise engineering, TensorFlow/Keras and PyTorch represent the two dominant deep learning ecosystems:

| Architectural Dimension | TensorFlow / Keras | PyTorch |
|---|---|---|
| **Graph Paradigm** | Eager execution with `tf.function` static graph compilation. | Eager-first dynamic computation graphs (Imperative). |
| **API Abstraction** | High-level Keras Sequential/Functional + low-level `tf.GradientTape`. | Modular `torch.nn.Module` with explicit forward functions. |
| **Edge & Mobile Serving**| Industry standard: TensorFlow Lite (TFLite) deployed on billions of devices.| PyTorch Mobile / ExecuTorch (rapidly advancing). |
| **Production Serving** | Triton Inference Server, TensorFlow Serving, ONNX. | TorchServe, Triton Inference Server, ONNX, vLLM. |
| **Research Adoption** | Established in legacy enterprise production systems. | Dominates modern research, generative AI, and LLM development. |

---

### 4.2 Anatomy of Deep Neural Network Layers
- **Dense Layer ($z = W a + b$):** Fully connected linear projection computing dot products across all input neurons.
- **Activation Functions:**
  - **ReLU ($\max(0, z)$):** Fast, scale-invariant, mitigates vanishing gradients for positive inputs.
  - **Sigmoid ($\frac{1}{1 + e^{-z}}$):** Squeezes activations to $[0, 1]$; ideal for binary classification probabilities.
  - **Softmax ($\frac{e^{z_i}}{\sum e^{z_j}}$):** Multi-class probability distribution summing strictly to $1.0$.
- **Batch Normalization:** Normalizes intermediate layer activations across mini-batches ($\mu_B, \sigma_B^2$), accelerating training convergence and stabilizing deep architectures.
- **Dropout:** Regularization technique that randomly zeros activations with probability $p$ during training, preventing co-adaptation of feature detectors.

Let us implement, train, and evaluate a neural network on the Scikit-learn Digits dataset.
"""))

    # Part 4 Code
    cells.append(("code", """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Load and Validate Dataset (8x8 pixel grayscale handwritten digits)
digits = load_digits()
X_raw = digits.data.astype(np.float32)
y_raw = digits.target.astype(np.int32)
num_classes = len(np.unique(y_raw))

print(f"Dataset Loaded: {X_raw.shape[0]} samples, {X_raw.shape[1]} features (8x8 pixels), {num_classes} classes.")
print(f"Raw Pixel Value Range: Min={X_raw.min():.1f}, Max={X_raw.max():.1f}")

# 2. Data Preprocessing: Min-Max Normalization to [0.0, 1.0]
X_normalized = X_raw / 16.0

# 3. Train, Validation, and Test Partitioning (70% Train, 15% Val, 15% Test)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_normalized, y_raw, test_size=0.15, random_state=RANDOM_STATE, stratify=y_raw
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.1765, random_state=RANDOM_STATE, stratify=y_train_full
)

print(f"Partitions: Train={len(X_train):,}, Validation={len(X_val):,}, Test={len(X_test):,}")

# 4. Build Modular Neural Network Architecture
def create_digits_mlp(input_shape=(64,), num_classes=10) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="pixel_inputs")
    x = layers.Dense(128, activation="relu", name="dense_1")(inputs)
    x = layers.BatchNormalization(name="batch_norm_1")(x)
    x = layers.Dropout(0.25, name="dropout_1")(x)
    x = layers.Dense(64, activation="relu", name="dense_2")(x)
    x = layers.BatchNormalization(name="batch_norm_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="Digits_Classification_MLP")

mlp_model = create_digits_mlp()
mlp_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 5. Train Model with Validation Monitoring
t_start = time.perf_counter()
history = mlp_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    verbose=0
)
training_duration = time.perf_counter() - t_start

# 6. Evaluate on Untouched Holdout Test Set
test_loss, test_acc = mlp_model.evaluate(X_test, y_test, verbose=0)
y_pred_probs = mlp_model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print("=" * 65)
print("DIGITS CLASSIFICATION NEURAL NETWORK EVALUATION")
print("=" * 65)
print(f"Training Time:    {training_duration:.2f} seconds (20 epochs)")
print(f"Validation Loss:  {history.history['val_loss'][-1]:.4f} | Val Accuracy:  {history.history['val_accuracy'][-1]:.4f}")
print(f"Holdout Test Loss:{test_loss:.4f} | Test Accuracy: {test_acc:.4f}")
print("-" * 65)
print("Classification Report:")
print(classification_report(y_test, y_pred, digits=4))

# 7. Visualize Learning Curves
plt.figure(figsize=(10, 4))
plt.plot(history.history["accuracy"], label="Training Accuracy", linewidth=2)
plt.plot(history.history["val_accuracy"], label="Validation Accuracy", linewidth=2, linestyle="--")
plt.title("Neural Network Learning Curves: Training vs. Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
"""))

    return cells
