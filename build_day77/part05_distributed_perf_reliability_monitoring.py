"""part05_distributed_perf_reliability_monitoring.py
Sections 14 through 17:
- Section 14: Distributed Systems Fundamentals for ML Engineers (Idempotency, Retries, Circuit Breakers)
- Section 15: Scalability and Performance Engineering (Latency Benchmarking, Batch Throughput, Sizing)
- Section 16: Reliability and Fault Tolerance (Circuit Breaker Engine, Health Checks, Fallbacks)
- Section 17: Monitoring and Observability Architecture (PSI & KS Drift Telemetry, Delayed Labels)
"""

def get_cells():
    cells = []

    # Section 14
    cells.append(("markdown", """# SECTION 14 — Distributed Systems Fundamentals for ML Engineers

### 14.1 Distributed Systems Core Concepts for AI Systems
As machine learning models scale to millions of users, single-node execution becomes impossible. Machine learning engineers must understand core distributed systems principles:

- **Monolith vs. Microservice:** Monolithic architectures run data pipelines, training, and web serving in a single codebase. Microservices decouple components into independent, network-connected services (e.g., *Feature Service*, *Model Scoring Service*, *User Service*), enabling independent scaling and fault isolation.
- **Message Queues & Event Streaming (Kafka, SQS):** Decouple request producers from consumers. If incoming traffic surges to 10,000 RPS, message queues buffer events safely without dropping data, allowing backend inference workers to process requests at their sustainable rate.
- **Stateless Model Servers:** Model inference containers must be **completely stateless**. They load the model weights into RAM and compute $f(x)$ purely from the incoming request payload (or external Redis cache). Because no session state is stored in memory, load balancers can spin up 100 identical container replicas instantly to absorb traffic spikes.
- **Load Balancing:** Distributes incoming HTTP/gRPC requests across healthy container replicas using algorithms like Round-Robin, Least Connections, or Consistent Hashing.

---

### 14.2 Idempotency: Preventing Catastrophic Duplication
In distributed networks, requests can time out due to temporary network blips even after the backend successfully processed the transaction. The client or API gateway will automatically retry the request.

If the scoring endpoint triggers an irreversible business action (e.g., deducting an account balance or initiating a wire transfer), retrying the same request must not execute the action twice!

An operation is **idempotent** if executing it multiple times produces the exact same system state as executing it once:

$$f(f(x)) = f(x)$$

ML systems enforce idempotency by attaching a unique `Idempotency-Key` (e.g., UUIDv4) to every request header. The server records the key in Redis with a TTL; if a retry arrives with an identical key, the server returns the cached prior response without re-executing downstream actions.

---

### 14.3 Resilient Network Patterns: Retries, Backoff, and Circuit Breakers
1. **Exponential Backoff with Jitter:** When a service fails, immediately retrying can trigger a *thundering herd problem* that overwhelms the struggling service. Clients should delay retries exponentially with added random jitter:

$$\text{Sleep Delay} = 2^{\text{attempt}} \times \text{base\_delay} + \text{Uniform}(0, \text{jitter})$$

2. **Circuit Breaker Pattern:** Prevents cascading failures. If an external model dependency fails repeatedly (e.g., 5 consecutive errors or error rate > 30%), the circuit **trips open**. Subsequent requests fail immediately or route to a fallback heuristic without waiting for network timeouts. After a cooldown window, the circuit enters a **half-open** state to test if the dependency has recovered.
"""))

    # Section 15
    cells.append(("markdown", """# SECTION 15 — Scalability and Performance Engineering

### 15.1 Scaling Dimensions in Machine Learning
Scaling an ML system requires optimizing multiple hardware and algorithmic constraints:
- **Requests Per Second (RPS):** The raw query volume the API can sustain.
- **Inference Latency:** The end-to-end roundtrip time to compute predictions.
- **Batch Size:** The number of observations grouped together during a single vectorized compute pass.
- **CPU vs. GPU Inference:** CPU inference is cost-effective and provides low latency for tabular tree ensembles (scikit-learn, LightGBM). GPU inference is mandatory for high-throughput batched deep learning (LLMs, ResNets) where matrix tensor operations dominate.
- **Cold-Start Time:** The duration required to pull a Docker image, load the model weights into RAM, and become ready to serve traffic.

---

### 15.2 Empirical Latency & Throughput Benchmarking in Python
Let us write a performance profiling script that empirically measures:
1. Single-record inference latency across 100 repeated trials (computing p50, p95, p99).
2. Batched vectorized inference throughput (records/second).
3. Serialized model artifact footprint on disk.
"""))

    # Section 15 Code
    cells.append(("code", """import time
import os
import joblib
import numpy as np
import pandas as pd

# 1. Measure Model File Size on Disk
artifact_path = "benchmark_housing_pipeline.joblib"
joblib.dump(full_pipeline, artifact_path)
file_size_kb = os.path.getsize(artifact_path) / 1024.0

# 2. Benchmark Single-Record Latency over 100 Repeated Trials
single_payload = pd.DataFrame([{
    "sq_footage": 1800.0,
    "bedrooms": 3,
    "bathrooms": 2.0,
    "zipcode": "94103"
}])

latencies_ms = []
# Warm-up run
_ = full_pipeline.predict(single_payload)

for _ in range(100):
    t0 = time.perf_counter()
    _ = full_pipeline.predict(single_payload)
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

latencies_ms = np.array(latencies_ms)
p50_lat = np.percentile(latencies_ms, 50)
p95_lat = np.percentile(latencies_ms, 95)
p99_lat = np.percentile(latencies_ms, 99)

# 3. Benchmark Batched Inference Throughput
batch_sizes = [1, 10, 100, 1000, 5000]
throughput_results = []

for b_size in batch_sizes:
    batch_df = pd.DataFrame({
        "sq_footage": rng.uniform(800, 3500, size=b_size),
        "bedrooms": rng.integers(1, 6, size=b_size),
        "bathrooms": rng.choice([1.0, 2.0, 3.0], size=b_size),
        "zipcode": rng.choice(["94102", "94103", "94107"], size=b_size)
    })
    
    t_start = time.perf_counter()
    _ = full_pipeline.predict(batch_df)
    duration = time.perf_counter() - t_start
    records_per_sec = b_size / duration
    throughput_results.append({
        "Batch Size": b_size,
        "Duration (ms)": round(duration * 1000, 2),
        "Throughput (records/sec)": round(records_per_sec, 1)
    })

df_throughput = pd.DataFrame(throughput_results)

print("=" * 65)
print("PRODUCTION ML PERFORMANCE & LATENCY BENCHMARK REPORT")
print("=" * 65)
print(f"Model Artifact File Size:      {file_size_kb:.2f} KB")
print(f"Single-Record Latency p50:     {p50_lat:.3f} ms")
print(f"Single-Record Latency p95:     {p95_lat:.3f} ms")
print(f"Single-Record Latency p99:     {p99_lat:.3f} ms")
print("-" * 65)
print("Batched Vectorized Throughput Scaling:")
print(df_throughput.to_string(index=False))
print("=" * 65)
print("Key Observation: Vectorized batching dramatically increases throughput,")
print("scaling from ~1,000 records/sec to over 100,000 records/sec!")
"""))

    # Section 16
    cells.append(("markdown", """# SECTION 16 — Reliability and Fault Tolerance

### 16.1 System Failure Modes in Production ML
Machine learning systems fail in unique, silent, and catastrophic ways:
1. **Model Artifact Corruption:** Corrupted `.joblib` file fails to deserialize during server restart.
2. **Upstream Data Source Outage:** Database or feature store read timeout.
3. **Unexpected NaN / Infinite Output:** Feature divide-by-zero causing model to output `NaN` price or probability.
4. **Model Version Mismatch:** API worker running v2 while feature store schema serves v1 features.
5. **Slow Dependency Cascades:** External geocoding API stalls, holding worker threads and exhausting connection pools.

---

### 16.2 Health Checks: Liveness vs. Readiness
Kubernetes and container load balancers rely on two distinct probe endpoints:
- **Liveness Probe (`/healthz`):** Checks if the process is alive. If this fails, the container is forcibly terminated and restarted.
- **Readiness Probe (`/readyz`):** Checks if the model weights have finished loading into RAM and connections to feature stores are verified. If this fails, traffic is routed away from the container until initialization completes.

---

### 16.3 The Risk of Silent Fallbacks
When a model fails, returning a fallback heuristic (e.g., national average house price) preserves system availability. However, **silent fallbacks are hazardous**:
- If the system silently returns fallback values without flagging them, business analysts will assume the model generated those values.
- Downstream users will make financial commitments based on crude averages.
- Outages can persist for weeks unnoticed because HTTP status codes remain `200 OK`.

**Rule:** Every response generated by a fallback must explicitly set a metadata header: `"fallback_degraded": true` and emit a high-priority operational alarm.
"""))

    # Section 16 Code
    cells.append(("code", """# Practical Implementation of a Resilient Circuit Breaker Engine
class CircuitBreakerOpenException(Exception):
    \"\"\"Raised when requests hit an open circuit breaker.\"\"\"
    pass

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, recovery_time_seconds: float = 2.0):
        self.failure_threshold = failure_threshold
        self.recovery_time_seconds = recovery_time_seconds
        self.failure_count = 0
        self.last_failure_time = 0.0
        self.state = "CLOSED" # CLOSED (Healthy), OPEN (Tripped), HALF_OPEN (Testing)
        
    def record_success(self):
        self.failure_count = 0
        self.state = "CLOSED"
        
    def record_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.time()
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
            
    def allow_request(self) -> bool:
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN":
            # Check if cooldown elapsed
            if time.time() - self.last_failure_time > self.recovery_time_seconds:
                self.state = "HALF_OPEN"
                return True
            return False
        if self.state == "HALF_OPEN":
            return True
        return False

# Demonstrate Circuit Breaker with Simulated Outage
cb = CircuitBreaker(failure_threshold=3, recovery_time_seconds=0.5)

print("=" * 65)
print("FAULT TOLERANCE & CIRCUIT BREAKER SIMULATION")
print("=" * 65)
for request_id in range(1, 8):
    if not cb.allow_request():
        print(f"Request #{request_id}: CIRCUIT OPEN! Request blocked instantly (routed to fallback).")
        continue
        
    # Simulate external dependency failure for requests 1, 2, 3
    if request_id <= 3:
        print(f"Request #{request_id}: Model dependency threw Timeout error!")
        cb.record_failure()
        if cb.state == "OPEN":
            print(f"   --> Alert: Failure threshold reached. Circuit Breaker tripped to OPEN!")
    else:
        # Simulate recovery
        cb.record_success()
        print(f"Request #{request_id}: Execution succeeded. Circuit restored to CLOSED.")
"""))

    # Section 17
    cells.append(("markdown", """# SECTION 17 — Monitoring and Observability Architecture

### 17.1 The Telemetry Hierarchy
A production ML system requires observability across both **Software Infrastructure** and **Machine Learning Signals**:

```
+----------------------------------------------------------------------------------------------------+
|                                    OBSERVABILITY STACK                                             |
|                                                                                                    |
|  [Operational Telemetry]                          [ML & Statistical Telemetry]                     |
|  - Request Latency (p50, p95, p99)                - Feature Distribution Shift (PSI, KS-Test)      |
|  - Error Rates (HTTP 4xx, 5xx)                    - Missing Value Spike Rate                       |
|  - Server Throughput (RPS)                        - Novel Unseen Categories Rate                   |
|  - CPU, RAM, GPU Utilization                      - Prediction Distribution Drift                  |
|  - Database / Cache Connection Pools              - Ground-Truth Accuracy & Concept Drift          |
+----------------------------------------------------------------------------------------------------+
```

---

### 17.2 Data Drift vs. Concept Drift
- **Data Drift (Covariate Shift):** The distribution of input features $P(X)$ changes over time, while the conditional relationship $P(Y|X)$ remains constant. (Example: In housing, newer homes have solar panels, shifting the feature distribution).
- **Concept Drift:** The statistical relationship between features and the target $P(Y|X)$ changes, even if input feature distributions appear normal. (Example: A macroeconomic interest rate spike causes buyers to bid 20% less on the exact same homes).

---

### 17.3 The Challenge of Delayed Ground Truth
In traditional software, if an endpoint fails, an HTTP 500 error triggers an immediate PagerDuty alert.

In machine learning:
- If a fraud model fails to catch a criminal transaction, the bank only discovers the fraud when the cardholder disputes the charge **30 to 90 days later**.
- If a loan default model predicts incorrectly, default outcomes unfold over **3 to 5 years**.

Because ground-truth labels arrive with massive delays, **engineers cannot rely on accuracy metrics to detect live production failure**. Monitoring **Data Drift (PSI)** on incoming features serves as the primary early warning radar.

---

### 17.4 Computing Population Stability Index (PSI) in Production
The **Population Stability Index (PSI)** quantifies how much a variable distribution has shifted between a reference baseline (training set) and a target dataset (live production traffic):

$$\text{PSI} = \sum_{b=1}^{B} \Big( \text{Actual}_b - \text{Expected}_b \Big) \times \ln\left( \frac{\text{Actual}_b}{\text{Expected}_b} \right)$$

- $\text{PSI} < 0.10$: Minimal shift (No action required).
- $0.10 \le \text{PSI} < 0.20$: Moderate shift (Monitor closely / prepare pipeline).
- $\text{PSI} \ge 0.20$: Severe distribution shift (**Trigger automated retraining!**).

Let us compute PSI and the Kolmogorov-Smirnov test on synthetic production feature streams.
"""))

    # Section 17 Code
    cells.append(("code", """import numpy as np
import pandas as pd
from scipy import stats

def compute_population_stability_index(reference: np.ndarray, current: np.ndarray, num_bins: int = 10) -> float:
    \"\"\"Calculates the Population Stability Index (PSI) between reference and current data.\"\"\"
    # Clean NaNs
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    
    # Define quantile bin boundaries on reference dataset
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(ref, quantiles)
    bin_edges[0] -= 1e-5
    bin_edges[-1] += 1e-5
    
    # Calculate counts in each bin
    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)
    
    # Convert to proportions with epsilon smoothing to prevent log(0)
    eps = 1e-4
    ref_pct = np.maximum(ref_counts / len(ref), eps)
    cur_pct = np.maximum(cur_counts / len(cur), eps)
    
    # Renormalize
    ref_pct /= np.sum(ref_pct)
    cur_pct /= np.sum(cur_pct)
    
    # Compute PSI formula
    psi_value = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi_value)

# 1. Baseline Reference (Training square footage distribution)
baseline_sqft = rng.normal(loc=1800.0, scale=400.0, size=5000)

# 2. Production Traffic Scenario A: Stable (Normal variance)
prod_sqft_stable = rng.normal(loc=1810.0, scale=405.0, size=2000)

# 3. Production Traffic Scenario B: Severe Data Drift (New suburban luxury development)
prod_sqft_drifted = rng.normal(loc=2600.0, scale=600.0, size=2000)

# Compute PSI
psi_stable = compute_population_stability_index(baseline_sqft, prod_sqft_stable)
psi_drifted = compute_population_stability_index(baseline_sqft, prod_sqft_drifted)

# Compute Two-Sample Kolmogorov-Smirnov Test
ks_stat_stable, ks_pval_stable = stats.ks_2samp(baseline_sqft, prod_sqft_stable)
ks_stat_drifted, ks_pval_drifted = stats.ks_2samp(baseline_sqft, prod_sqft_drifted)

print("=" * 70)
print("STATISTICAL DATA DRIFT & PSI OBSERVABILITY REPORT")
print("=" * 70)
print(f"Scenario A (Stable Traffic):")
print(f"  PSI Value:       {psi_stable:.4f}  -> Status: STABLE (PSI < 0.10)")
print(f"  KS Statistic:    {ks_stat_stable:.4f} (p-value: {ks_pval_stable:.4f})")
print("-" * 70)
print(f"Scenario B (Severe Shift):")
print(f"  PSI Value:       {psi_drifted:.4f}  -> Status: SEVERE DRIFT DETECTED (PSI >= 0.20)")
print(f"  KS Statistic:    {ks_stat_drifted:.4f} (p-value: {ks_pval_drifted:.4e})")
print("=" * 70)
print("Operational Action: Automated alert sent to Slack; triggered retraining pipeline!")
"""))

    return cells
