"""part03_cnn_and_benchmarking.py
Parts 5 and 6:
- Part 5: CNN Architecture and Image Inference (Convolutions, Kernels, Feature Maps, GAP, Image Inference Pipeline)
- Part 6: Deep Learning Inference Benchmarking (Warm-up, Repeated Trials, Batch Sizing, Latency Percentiles, Throughput)
"""

def get_cells():
    cells = []

    # Part 5
    cells.append(("markdown", """# PART 5 — CNN Architecture and Image Inference

### 5.1 Hierarchical Feature Extraction in Convolutional Neural Networks
Unlike flat Fully Connected (Dense) networks—which destroy 2D spatial relationships—**Convolutional Neural Networks (CNNs)** preserve spatial topology using parameter sharing and local receptive fields:

```
[Raw Image Pixels] ---> [Layer 1: Edge Detectors] ---> [Layer 2: Texture / Corner Motifs] ---> [Layer 3: Class Logits]
```

---

### 5.2 Mathematical Mechanics of 2D Convolution
For an input tensor $X$ and kernel $K \in \mathbb{R}^{k_h \times k_w}$, the 2D cross-correlation operation is formulated as:

$$(X * K)(i, j) = \sum_{m=0}^{k_h-1} \sum_{n=0}^{k_w-1} X(i + m, j + n) \cdot K(m, n)$$

The spatial output dimension $O$ given input spatial dimension $W$, kernel size $k$, padding $p$, and stride $s$ is:

$$O = \left\lfloor \frac{W - k + 2p}{s} \right\rfloor + 1$$

- **Global Average Pooling (GAP):** A modern architectural replacement for `Flatten()`. GAP computes the spatial average of each feature map ($\frac{1}{H \times W} \sum_{i,j} a_{i,j}$), reducing a $(H, W, C)$ tensor directly to a $(1, C)$ vector. This drastically reduces parameter count and prevents overfitting on the final classification layer.

Let us build, train, save, and reload a lightweight production CNN for image classification.
"""))

    # Part 5 Code
    cells.append(("code", """import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Reshape 64-dimensional flat vectors into 2D spatial image tensors: (8, 8, 1)
X_train_img = X_train.reshape(-1, 8, 8, 1)
X_val_img = X_val.reshape(-1, 8, 8, 1)
X_test_img = X_test.reshape(-1, 8, 8, 1)

print(f"Spatial Tensors Created: Train={X_train_img.shape}, Val={X_val_img.shape}, Test={X_test_img.shape}")

# 2. Build Lightweight Production CNN Architecture
def build_lightweight_cnn(input_shape=(8, 8, 1), num_classes=10) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="image_input")
    # Block 1
    x = layers.Conv2D(16, kernel_size=(3, 3), padding="same", activation="relu", name="conv_1")(inputs)
    x = layers.BatchNormalization(name="bn_1")(x)
    # Block 2
    x = layers.Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu", name="conv_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="max_pool")(x) # Downsample to 4x4
    # Global Pooling (Parameter efficient)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.2, name="dropout")(x)
    x = layers.Dense(32, activation="relu", name="dense_features")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="Lightweight_Production_CNN")

cnn_model = build_lightweight_cnn()
cnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 3. Train CNN Model
t_start = time.perf_counter()
cnn_history = cnn_model.fit(
    X_train_img, y_train,
    validation_data=(X_val_img, y_val),
    epochs=15,
    batch_size=32,
    verbose=0
)
cnn_train_time = time.perf_counter() - t_start

test_loss_cnn, test_acc_cnn = cnn_model.evaluate(X_test_img, y_test, verbose=0)
print("=" * 65)
print("LIGHTWEIGHT CNN IMAGE CLASSIFIER SUMMARY")
print("=" * 65)
print(f"Training Time:    {cnn_train_time:.2f} seconds (15 epochs)")
print(f"Test Accuracy:    {test_acc_cnn * 100:.2f}% | Test Loss: {test_loss_cnn:.4f}")
print(f"Total Parameters: {cnn_model.count_params():,}")

# 4. Save and Verify Image Preprocessing Consistency
cnn_artifact_path = "lightweight_cnn_digits.keras"
cnn_model.save(cnn_artifact_path)
reloaded_cnn = keras.models.load_model(cnn_artifact_path)

# Test Inference Pipeline on a Single New Image
sample_raw_pixel = X_raw[0] # Unnormalized raw pixel array [0..16]
def production_image_preprocessor(raw_pixels: np.ndarray) -> np.ndarray:
    \"\"\"Guarantees 100% training-serving consistency for image inference.\"\"\"
    normalized = raw_pixels.astype(np.float32) / 16.0
    return normalized.reshape(1, 8, 8, 1)

prepared_input = production_image_preprocessor(sample_raw_pixel)
predicted_probs = reloaded_cnn.predict(prepared_input, verbose=0)
predicted_digit = int(np.argmax(predicted_probs, axis=1)[0])
confidence = float(np.max(predicted_probs))

print("-" * 65)
print(f"Production Image Inference Test:")
print(f"Ground Truth Label: {y_raw[0]}")
print(f"Predicted Class:    {predicted_digit} (Confidence: {confidence*100:.2f}%)")
assert predicted_digit == y_raw[0], "Inference verification error!"
print("=" * 65)
"""))

    # Part 6
    cells.append(("markdown", """# PART 6 — Deep Learning Inference Benchmarking

### 6.1 Scientific Principles of Neural Network Benchmarking
Inference profiling in deep learning must follow strict scientific standards to avoid measurement artifacts:

1. **Model Warm-Up:** The initial inference pass triggers computation graph compilation (`tf.function` tracing), CUDA kernel initialization, and dynamic memory allocations. **Never measure the first inference pass.** Run at least 10 warm-up passes before recording metrics.
2. **Repeated Trials:** Measure across hundreds of trials to smooth out OS thread context-switching and background interrupts.
3. **Tail Latency Reporting:** Measure $p50$, $p95$, and $p99$ percentiles rather than relying strictly on the arithmetic mean.
4. **Throughput vs. Latency Trade-Off:** 
   $$\text{Throughput} = \frac{\text{Total Batched Samples}}{\text{Total Elapsed Time}} \quad [\text{samples/second}]$$
   $$\text{Per-Sample Latency} = \frac{\text{Batch Latency}}{\text{Batch Size}} \quad [\text{milliseconds}]$$

---

### 6.2 The Throughput-Latency Paradox
A critical system design mistake is confusing **throughput** with **real-time responsiveness**:
- A batch size of $B=64$ achieves massive throughput ($50,000\text{ samples/sec}$), but waiting for 64 incoming requests to accumulate before scoring introduces queueing delay, causing individual users to wait $80\text{ ms}$.
- A batch size of $B=1$ has lower aggregate throughput, but returns predictions in $1.5\text{ ms}$, satisfying real-time SLAs.

Let us build an enterprise-grade benchmarking engine in Python and profile our CNN across multiple batch sizes.
"""))

    # Part 6 Code
    cells.append(("code", """import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

def benchmark_neural_inference(
    model: tf.keras.Model,
    input_sample: np.ndarray,
    batch_sizes: list[int] = [1, 8, 16, 32, 64],
    num_warmup: int = 10,
    num_trials: int = 50
) -> pd.DataFrame:
    \"\"\"Rigorous inference benchmarking across batch sizes calculating latency percentiles and throughput.
    
    Parameters:
        model: Compiled or loaded Keras model.
        input_sample: Single input sample with feature dimensions matching model input.
        batch_sizes: List of batch sizes to profile.
        num_warmup: Number of initial unmeasured warm-up iterations.
        num_trials: Number of repeated timed trials per batch size.
        
    Returns:
        pd.DataFrame summarizing latency percentiles and throughput.
    \"\"\"
    results = []
    
    for b_size in batch_sizes:
        # Construct contiguous batch tensor
        batch_tensor = np.repeat(input_sample, b_size, axis=0).astype(np.float32)
        
        # 1. Warm-up Phase (Graph compilation and memory allocation)
        for _ in range(num_warmup):
            _ = model(batch_tensor, training=False)
            
        # 2. Timed Execution Phase
        latencies_ms = []
        for _ in range(num_trials):
            t_start = time.perf_counter()
            _ = model(batch_tensor, training=False)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            latencies_ms.append(elapsed_ms)
            
        latencies_ms = np.array(latencies_ms)
        p50 = np.percentile(latencies_ms, 50)
        p95 = np.percentile(latencies_ms, 95)
        p99 = np.percentile(latencies_ms, 99)
        mean_lat = np.mean(latencies_ms)
        
        # Throughput = total samples processed / total seconds elapsed
        total_time_sec = np.sum(latencies_ms) / 1000.0
        throughput = (b_size * num_trials) / total_time_sec
        per_sample_lat_ms = mean_lat / b_size
        
        results.append({
            "Batch Size": b_size,
            "Mean Latency (ms)": round(mean_lat, 2),
            "p50 Latency (ms)": round(p50, 2),
            "p95 Latency (ms)": round(p95, 2),
            "p99 Latency (ms)": round(p99, 2),
            "Per-Sample Latency (ms)": round(per_sample_lat_ms, 3),
            "Throughput (samples/sec)": round(throughput, 1)
        })
        
    return pd.DataFrame(results)

# Run benchmark on reloaded CNN model
benchmark_input = X_test_img[[0]] # Single sample of shape (1, 8, 8, 1)
df_benchmarks = benchmark_neural_inference(
    model=reloaded_cnn,
    input_sample=benchmark_input,
    batch_sizes=[1, 8, 16, 32, 64],
    num_warmup=10,
    num_trials=40
)

print("=" * 80)
print("PRODUCTION DEEP LEARNING INFERENCE BENCHMARK REPORT")
print("=" * 80)
print(df_benchmarks.to_string(index=False))
print("=" * 80)

# Visualize Throughput vs. Batch Size
plt.figure(figsize=(10, 4))
plt.plot(df_benchmarks["Batch Size"], df_benchmarks["Throughput (samples/sec)"], marker="o", linewidth=2)
plt.title("Hardware Vectorization Scaling: Throughput vs. Batch Size")
plt.xlabel("Batch Size")
plt.ylabel("Throughput (samples / second)")
plt.grid(True, alpha=0.3)
plt.show()
"""))

    return cells
