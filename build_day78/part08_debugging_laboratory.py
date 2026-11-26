"""part08_debugging_laboratory.py
Part 17: Debugging and Troubleshooting
Contains 25 comprehensive, realistic deep learning engineering post-mortems covering
hardware, CUDA, OOM, latency, gradients, quantization, serving, drift, and numerical stability.
Each problem explicitly details:
- Symptoms
- Likely Causes
- Diagnostic Code / Checks
- Step-by-Step Solution
- Prevention Strategy
"""

def get_cells():
    cells = []

    cells.append(("markdown", """# PART 17 — Debugging and Troubleshooting: 25 Production DL Incidents

In production deep learning, systems rarely fail with clean high-level exceptions. Failures typically manifest as silent numerical instability ($\text{NaN}$ loss), memory exhaustion ($\text{OOM}$ kills), creeping tail latency, uncalibrated probability drift, or hardware mismatches.

This laboratory presents **25 realistic deep learning engineering post-mortems**.

---

### Incident Directory (Problems 1 to 25)
1. GPU Device Not Detected by TensorFlow / PyTorch
2. CUDA and cuDNN Driver Version Mismatch
3. System Host RAM Out-of-Memory (OOM Killed: ExitCode 137)
4. GPU VRAM Out-of-Memory (`ResourceExhaustedError`)
5. Unusually Slow Inference Latency on Single Records
6. Excessive Batch Size Triggering Latency SLA Breaches
7. Tensor Dimension & Channel Ordering Mismatch (`NHWC` vs. `NCHW`)
8. Silent Image Normalization Skew ($[0, 255]$ vs. $[0.0, 1.0]$)
9. Model Deserialization Failure (`CustomLayer` Not Found)
10. Framework Minor Version Incompatibility in Deserialization
11. Missing Preprocessing Steps in Serving Endpoint
12. Permuted or Desynchronized Class Label Mapping
13. Catastrophic $\text{NaN}$ Loss During Model Training
14. Exploding Gradients in Deep Recurrent / Transformer Networks
15. Vanishing Gradients in Deep Feedforward Networks
16. Severe Overfitting (Validation Loss Divergence)
17. Persistent Model Underfitting
18. Severe Accuracy Degradation Following Post-Training Quantization
19. Numerical Underflow & Instability in FP16 Mixed Precision
20. Native Windows TensorFlow GPU Deprecation Conflicts
21. Numerical Divergence Between CPU and GPU Predictions
22. Inference API Timeout Under Traffic Spikes
23. Creeping Inference Tail Latency Spikes ($p99 > 500\text{ ms}$)
24. Covariate Shift / Input Image Sensor Drift
25. Prediction Distribution Collapse (Model Predicting Single Class)
"""))

    # Problems 1 to 12
    cells.append(("markdown", """### Problems 1 through 12

#### Problem 1: GPU Device Not Detected by Framework
- **Symptoms:** `tf.config.list_physical_devices('GPU')` returns an empty list `[]`; model training defaults to CPU and runs 20x slower.
- **Likely Causes:** Missing NVIDIA GPU drivers; CUDA toolkit not in system `PATH`; incompatible TensorFlow build.
- **Diagnostic Code:**
  ```python
  import tensorflow as tf
  print("GPUs Found:", tf.config.list_physical_devices('GPU'))
  # Run in terminal: nvidia-smi
  ```
- **Step-by-Step Solution:** Verify `nvidia-smi` runs in command prompt. Install compatible CUDA Toolkit and cuDNN libraries matching the framework build. On native Windows for TF $\ge 2.11$, GPU is deprecated; migrate to WSL2 (Windows Subsystem for Linux).
- **Prevention Strategy:** Use official, pinned NVIDIA Docker base images (`nvcr.io/nvidia/tensorflow`) for all training environments.

---

#### Problem 2: CUDA and cuDNN Driver Version Mismatch
- **Symptoms:** Crash on startup: `Could not load dynamic library 'cudart64_110.dll'` or `CUDNN_STATUS_INTERNAL_ERROR`.
- **Likely Causes:** Installed NVIDIA driver supports CUDA 12, but framework was compiled against CUDA 11.8.
- **Diagnostic Code:**
  ```bash
  nvcc --version
  nvidia-smi
  ```
- **Step-by-Step Solution:** Check the TensorFlow/PyTorch hardware compatibility matrix. Reinstall cuDNN binaries matching the exact CUDA runtime version.
- **Prevention Strategy:** Package environment using Conda (`conda install -c conda-forge cudatoolkit`) or Docker containers.

---

#### Problem 3: System Host RAM Out-of-Memory (OOM Killed: ExitCode 137)
- **Symptoms:** Training script terminated abruptly by Linux kernel: `Killed` (Exit code 137); no Python traceback.
- **Likely Causes:** Loading the entire multi-gigabyte raw dataset into memory using Python lists instead of streaming generators.
- **Diagnostic Code:**
  ```python
  import psutil
  print(f"RAM Usage: {psutil.virtual_memory().percent}%")
  ```
- **Step-by-Step Solution:** Transition data ingestion to disk-backed streaming generators (`tf.data.Dataset.from_tensor_slices` with `.prefetch()` and `.interleave()`).
- **Prevention Strategy:** Mandate generator-based streaming ETL pipelines; set container memory request limits in Kubernetes.

---

#### Problem 4: GPU VRAM Out-of-Memory (`ResourceExhaustedError`)
- **Symptoms:** Crash during epoch 1: `ResourceExhaustedError: OOM when allocating tensor with shape [128, 512, 512, 64]`.
- **Likely Causes:** Batch size too large for GPU VRAM; unreleased activation cache; memory fragmentation.
- **Diagnostic Code:**
  ```python
  # Enable dynamic VRAM growth
  gpus = tf.config.list_physical_devices('GPU')
  if gpus:
      tf.config.experimental.set_memory_growth(gpus[0], True)
  ```
- **Step-by-Step Solution:** Halve the batch size (e.g., $128 \to 64 \to 32$); implement **Gradient Accumulation** to maintain effective large batch size; enable mixed precision (FP16).
- **Prevention Strategy:** Profile memory using `tf.config.experimental.get_memory_info('GPU:0')` during warmup before running production workloads.

---

#### Problem 5: Unusually Slow Inference Latency on Single Records
- **Symptoms:** Single-sample inference ($B=1$) takes 45ms on a powerful GPU, but only 2ms on a modest CPU.
- **Likely Causes:** PCIe host-to-device data transfer overhead; GPU kernel launch latency dominates computation for tiny workloads.
- **Diagnostic Code:**
  ```python
  import time
  # Compare CPU vs GPU inference latency for batch size 1
  with tf.device('/CPU:0'):
      t0 = time.perf_counter(); _ = model(sample, training=False); cpu_time = time.perf_counter() - t0
  ```
- **Step-by-Step Solution:** Route single-sample real-time queries to optimized CPU instances (using OpenVINO or ONNX INT8). Reserve GPUs for batched workloads ($B \ge 32$).
- **Prevention Strategy:** Benchmark both hardware targets during the architecture phase to establish empirical latency crossover points.

---

#### Problem 6: Excessive Batch Size Triggering Latency SLA Breaches
- **Symptoms:** Batching increased throughput to 20,000 samples/sec, but p99 latency jumped to 150ms, breaching customer SLAs ($\le 40\text{ ms}$).
- **Likely Causes:** Dynamic batcher queue window configured too wide (e.g., waiting 50ms to accumulate 128 requests).
- **Diagnostic Code:**
  ```python
  # Inspect queue wait time vs compute time in server metrics
  queue_wait_ms = 48.0; compute_ms = 8.0 # Queue wait dominates!
  ```
- **Step-by-Step Solution:** Cap the maximum queue delay in Triton/FastAPI to $5\text{ ms}$ and reduce maximum batch size to $B=32$.
- **Prevention Strategy:** Configure dynamic batching timeouts derived from latency SLA budgets: $\text{Max Queue Delay} \le \text{SLO} - \text{Inference Time} - \text{Network Buffer}$.

---

#### Problem 7: Tensor Dimension & Channel Ordering Mismatch
- **Symptoms:** Model throws: `ValueError: Negative dimension size caused by subtracting 3 from 1 for 'conv2d/Conv2D'`.
- **Likely Causes:** Image fed in `NCHW` format (PyTorch standard: Batch, Channels, Height, Width) to a TensorFlow model expecting `NHWC` (Batch, Height, Width, Channels).
- **Diagnostic Code:**
  ```python
  print("Input Tensor Shape:", input_tensor.shape)
  print("Model Expected Input:", model.input_shape)
  ```
- **Step-by-Step Solution:** Transpose tensor dimensions explicitly: `input_tensor = tf.transpose(input_tensor, [0, 2, 3, 1])`.
- **Prevention Strategy:** Enforce shape assertions in production prediction schemas.

---

#### Problem 8: Silent Image Normalization Skew
- **Symptoms:** Computer vision model deployed to production yields garbage predictions (0.10 confidence on obvious objects). Zero errors thrown!
- **Likely Causes:** Model trained on normalized pixels $[0.0, 1.0]$ ($x / 255.0$), but serving API passed raw integer pixels $[0, 255]$.
- **Diagnostic Code:**
  ```python
  print(f"Inference Input Stats: Min={sample.min()}, Max={sample.max()}")
  assert sample.max() <= 1.0, "Normalization Error: Pixels exceed 1.0!"
  ```
- **Step-by-Step Solution:** Embed the normalization layer directly inside the model architecture: `layers.Rescaling(1./255)`.
- **Prevention Strategy:** Package preprocessing within the Keras model graph itself so preprocessing cannot be decoupled from inference.

---

#### Problem 9: Model Deserialization Failure (`CustomLayer` Missing)
- **Symptoms:** `ValueError: Unknown layer: 'CustomAttentionLayer'` when executing `keras.models.load_model()`.
- **Likely Causes:** Model used a custom layer subclass that was not registered with the Keras serialization registry.
- **Diagnostic Code:**
  ```python
  # Verify custom objects mapping
  custom_objects = {"CustomAttentionLayer": CustomAttentionLayer}
  model = keras.models.load_model(path, custom_objects=custom_objects)
  ```
- **Step-by-Step Solution:** Decorate custom layers with `@keras.saving.register_keras_serializable()` or pass custom objects dictionary explicitly.
- **Prevention Strategy:** Use standard Keras layers or register custom components in a shared corporate Python package.

---

#### Problem 10: Framework Version Incompatibility in Deserialization
- **Symptoms:** Model trained in TF 2.16 fails to load in TF 2.12 with `AttributeError: '_OpException' object has no attribute 'message'`.
- **Likely Causes:** Keras 3 architecture format changes introduced in TensorFlow 2.16+.
- **Diagnostic Code:**
  ```python
  import tensorflow as tf
  print("Runtime TF Version:", tf.__version__)
  ```
- **Step-by-Step Solution:** Export model using the backward-compatible `.keras` format or export to universal ONNX runtime format.
- **Prevention Strategy:** Pin container Docker images to exact minor framework versions (`tensorflow==2.16.1`).

---

#### Problem 11: Missing Preprocessing Steps in Serving Endpoint
- **Symptoms:** Text classification model outputs completely wrong categories for real-time API queries.
- **Likely Causes:** Inference endpoint stripped token lowercasing and punctuation stripping performed during training.
- **Diagnostic Code:** Compare raw tokens generated by training tokenizer vs. API tokenizer on identical string.
- **Step-by-Step Solution:** Bundle tokenizer/preprocessing pipeline into the serialized artifact or export end-to-end `TextVectorization` layer.
- **Prevention Strategy:** Zero-code-decoupling: Preprocessing must reside inside the computation graph.

---

#### Problem 12: Desynchronized Class Label Mapping
- **Symptoms:** Medical imaging model labels obvious pneumonia as "benign" and clear lungs as "malignant".
- **Likely Causes:** Model output index 0 was mapped to "benign" in training, but API hardcoded index 0 as "malignant".
- **Diagnostic Code:**
  ```python
  # Check metadata manifest
  with open("manifest.json") as f:
      print(json.load(f)["class_labels"])
  ```
- **Step-by-Step Solution:** Always export a JSON metadata manifest alongside the model artifact containing the explicit ordered `class_labels` array.
- **Prevention Strategy:** API response generator dynamically reads label mappings from the verified model metadata file.
"""))

    # Problems 13 to 25
    cells.append(("markdown", """### Problems 13 through 25

#### Problem 13: Catastrophic $\text{NaN}$ Loss During Training
- **Symptoms:** Epoch 3 displays `Loss: nan | Accuracy: 0.1000`. Weights become permanently corrupt.
- **Likely Causes:** Exploding gradients; division by zero in custom loss; `log(0)` in unclipped probabilities; learning rate too high.
- **Diagnostic Code:**
  ```python
  # Enable numerical debugging
  tf.debugging.enable_check_numerics()
  ```
- **Step-by-Step Solution:** Add epsilon smoothing inside logarithms (`tf.clip_by_value(p, 1e-7, 1.0 - 1e-7)`); reduce learning rate by 10x; implement **Gradient Clipping** (`clipnorm=1.0`).
- **Prevention Strategy:** Standardize on numerically stable built-in losses (`from_logits=True`).

---

#### Problem 14: Exploding Gradients in Deep Recurrent / Transformer Networks
- **Symptoms:** Gradient magnitudes exceed $10^6$; weights overflow to infinity; training diverges.
- **Likely Causes:** Repeated unconstrained matrix multiplications over long sequence lengths without normalization.
- **Diagnostic Code:**
  ```python
  # Monitor gradient norms during custom training loop
  grads = tape.gradient(loss, model.trainable_weights)
  grad_norm = tf.linalg.global_norm(grads)
  print("Global Gradient Norm:", grad_norm.numpy())
  ```
- **Step-by-Step Solution:** Apply gradient clipping in the optimizer: `keras.optimizers.Adam(clipvalue=0.5, clipnorm=1.0)`.
- **Prevention Strategy:** Incorporate Layer Normalization and residual connections in deep architectures.

---

#### Problem 15: Vanishing Gradients in Deep Feedforward Networks
- **Symptoms:** Early layer weights show zero parameter update across epochs; training stalls with high loss.
- **Likely Causes:** Deep stack of Sigmoid or Tanh activations saturating at extreme values; poor weight initialization.
- **Diagnostic Code:** Compute variance of gradients layer-by-layer; early layers have gradients $< 10^{-7}$.
- **Step-by-Step Solution:** Replace Sigmoid/Tanh with **ReLU / LeakyReLU** activations; use He (Kaiming) normal weight initialization.
- **Prevention Strategy:** Introduce Batch Normalization and residual skip connections.

---

#### Problem 16: Severe Overfitting (Validation Loss Divergence)
- **Symptoms:** Training accuracy reaches 99.8%, but validation accuracy peaks at 71% and validation loss trends steeply upward.
- **Likely Causes:** High model capacity relative to small training dataset size; absence of regularization.
- **Diagnostic Code:** Plot training vs. validation loss learning curves.
- **Step-by-Step Solution:** Add **Dropout (0.3–0.5)**; apply L2 weight regularization (`kernel_regularizer=keras.regularizers.l2(1e-4)`); inject data augmentation; configure `EarlyStopping(patience=3)`.
- **Prevention Strategy:** Enforce automated early stopping and cross-validation checkpoints.

---

#### Problem 17: Persistent Model Underfitting
- **Symptoms:** Training accuracy fails to exceed 55% on a 10-class problem; training loss plateaus at high values.
- **Likely Causes:** Model capacity too small (e.g., single hidden layer with 8 neurons); over-regularization (Dropout 0.8); learning rate too small.
- **Diagnostic Code:** Verify if model can overfit a tiny batch of 10 samples. If it cannot achieve 100% accuracy on 10 samples, the architecture is underfitting or buggy!
- **Step-by-Step Solution:** Increase layer depth and neuron count; remove excessive dropout; increase learning rate (e.g., $10^{-5} \to 10^{-3}$).
- **Prevention Strategy:** Always test that an architecture can memorize a 10-sample dummy batch before full training.

---

#### Problem 18: Severe Accuracy Degradation Post-Quantization
- **Symptoms:** FP32 model achieves 94% accuracy; converted INT8 TFLite model drops to 52% accuracy.
- **Likely Causes:** Aggressive post-training quantization on layers with wide dynamic weight ranges without representative calibration data.
- **Diagnostic Code:** Evaluate TFLite model layer-by-layer against FP32 outputs on holdout validation set.
- **Step-by-Step Solution:** Provide a **Representative Calibration Dataset** to `TFLiteConverter`:
  ```python
  def representative_data_gen():
      for sample in X_train[:200]:
          yield [sample.reshape(1, 8, 8, 1)]
  converter.representative_dataset = representative_data_gen
  ```
- **Prevention Strategy:** Adopt **Quantization-Aware Training (QAT)** if PTQ accuracy degradation exceeds 1.5%.

---

#### Problem 19: Numerical Underflow in Mixed-Precision Training
- **Symptoms:** Mixed precision (FP16) training produces zero gradients; weights fail to update.
- **Likely Causes:** FP16 minimum positive exponent is $2^{-14} \approx 6 \times 10^{-5}$. Small gradient updates underflow to zero.
- **Diagnostic Code:**
  ```python
  from tensorflow.keras import mixed_precision
  policy = mixed_precision.Policy('mixed_float16')
  mixed_precision.set_global_policy(policy)
  ```
- **Step-by-Step Solution:** Wrap optimizer with **Loss Scaling**: Keras `mixed_float16` policy does this automatically by multiplying loss by $2^{15}$ before backprop and unscaling before weight updates.
- **Prevention Strategy:** Use Bfloat16 on modern hardware (Google TPU / NVIDIA Ampere+) which shares FP32's dynamic range.

---

#### Problem 20: Native Windows TensorFlow GPU Deprecation Conflicts
- **Symptoms:** `pip install tensorflow[and-cuda]` fails or prints: `TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11`.
- **Likely Causes:** Google officially discontinued native Windows GPU builds starting with TF 2.11.
- **Diagnostic Code:** Check platform OS and TensorFlow version.
- **Step-by-Step Solution:** Install WSL2 (Ubuntu on Windows) with NVIDIA Container Toolkit, or use CPU execution with oneDNN optimizations.
- **Prevention Strategy:** Standardize corporate ML workstations on Linux or WSL2 for GPU-accelerated workflows.

---

#### Problem 21: Numerical Divergence Between CPU and GPU Predictions
- **Symptoms:** Running identical model on CPU produces probability 0.8241, but on GPU produces 0.8236.
- **Likely Causes:** Floating-point non-associativity: $(a + b) + c \neq a + (b + c)$ due to asynchronous parallel reduction order across GPU threads.
- **Diagnostic Code:**
  ```python
  # Check max discrepancy between CPU and GPU
  diff = np.max(np.abs(cpu_preds - gpu_preds))
  print("Hardware Discrepancy:", diff) # ~1e-5 is normal float32 round-off!
  ```
- **Step-by-Step Solution:** Understand that minor floating-point divergence ($< 10^{-4}$) is mathematically normal in parallel computing.
- **Prevention Strategy:** In unit tests, use `np.testing.assert_allclose(atol=1e-4)` rather than strict bitwise equality.

---

#### Problem 22: Inference API Timeout Under Traffic Spikes
- **Symptoms:** Client applications receive HTTP 504 Gateway Timeout during flash traffic bursts.
- **Likely Causes:** Python Gunicorn/Uvicorn workers blocked by synchronous deep learning forward passes, exhausting worker thread pools.
- **Diagnostic Code:** Monitor API server connection queue depth and CPU utilization.
- **Step-by-Step Solution:** Decouple API server from inference worker using an asynchronous task queue (Celery/RabbitMQ) or deploy Triton Inference Server with dynamic batching.
- **Prevention Strategy:** Configure Kubernetes Horizontal Pod Autoscaler (HPA) to scale replicas based on in-flight request queues.

---

#### Problem 23: Creeping Inference Tail Latency Spikes ($p99 > 500\text{ ms}$)
- **Symptoms:** Average latency is 8ms, but p99 latency spikes to 550ms every 60 seconds.
- **Likely Causes:** Memory leakage in request loop triggering heavy Python garbage collection pauses; disk logging locks.
- **Diagnostic Code:** Correlate GC collections (`gc.get_stats()`) with latency spike timestamps.
- **Step-by-Step Solution:** Avoid appending tensors to global lists; stream telemetry asynchronously via non-blocking zero-allocation buffers.
- **Prevention Strategy:** Perform load testing at 2x peak RPS for 60 minutes while profiling memory allocations (`tracemalloc`).

---

#### Problem 24: Covariate Shift / Input Image Sensor Drift
- **Symptoms:** Factory automated visual inspection model accuracy decays from 98% to 81% over 4 months.
- **Likely Causes:** Physical factory lighting bulb degradation and lens dust shifting input image brightness and contrast.
- **Diagnostic Code:** Calculate Population Stability Index (PSI) and pixel mean/variance distributions of incoming images.
- **Step-by-Step Solution:** Retrain model with heavy brightness/contrast data augmentation; deploy automated lens cleaning reminders.
- **Prevention Strategy:** Implement automated input image drift monitors alerting operations when image brightness distributions deviate by $> 20\%$.

---

#### Problem 25: Prediction Distribution Collapse (Predicting Single Class)
- **Symptoms:** Deployed model predicts Class 1 for 99.9% of incoming queries.
- **Likely Causes:** Severe training class imbalance; dying ReLU neurons across the final dense layer; uncalibrated thresholding.
- **Diagnostic Code:** Check Softmax logits across test samples; examine weight variance of the final dense layer.
- **Step-by-Step Solution:** Retrain with focal loss or class-balanced weighting; replace ReLU with LeakyReLU; initialize output layer bias to reflect empirical class priors: $b_0 = \ln(\text{pos}/\text{neg})$.
- **Prevention Strategy:** Monitor output prediction entropy: $\mathcal{H} = -\sum p_i \ln p_i$. Low entropy triggers an immediate anomaly alert.
"""))

    return cells
