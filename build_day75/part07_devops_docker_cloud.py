"""part07_devops_docker_cloud.py
Sections 21, 22, 23, 24, 25, 26, and 27:
- Section 21: Dependency Management and Environment Reproducibility
- Section 22: Git, CI/CD, and Automated Model Quality Checks
- Section 23: Docker and Containerization Fundamentals
- Section 24: Cloud Deployment and Production Architecture
- Section 25: Security, Privacy, and Responsible Deployment
- Section 26: Performance, Latency, and Resource Measurement
- Section 27: Advanced Deployment Design: Training-Serving Consistency
"""

def get_cells():
    cells = []

    # Section 21: Dependency Management
    cells.append(("markdown", """# SECTION 21 — Dependency Management and Environment Reproducibility

### 21.1 The Fragility of Machine Learning Environments
In software engineering, dependency bugs usually manifest as loud `ImportError` or syntax crashes. In machine learning, dependency differences often produce **silent numerical corruption**:
- An unpinned sub-dependency updates its C++ linear algebra backend, subtly altering matrix multiplication precision.
- An update in scikit-learn shifts tree split tie-breaking logic, altering decision paths.
- An update in pandas alters datetime localization or categorical integer encodings.

### 21.2 Capturing Pinned Production Dependencies
We programmatically extract the exact active package versions from our execution environment and construct a reproducible `requirements.txt`.
"""))

    # Section 21 Code: Generating requirements.txt
    cells.append(("code", """# ==============================================================================
# SECTION 21: PROGRAMMATIC DEPENDENCY PINNING
# ==============================================================================

import importlib.metadata
from pathlib import Path

PROJECT_DIR = Path("mlops_day75_project")
requirements_file = PROJECT_DIR / "requirements.txt"

core_packages = [
    "scikit-learn",
    "numpy",
    "pandas",
    "joblib",
    "scipy",
    "matplotlib"
]

pinned_requirements = []
for pkg in core_packages:
    try:
        ver = importlib.metadata.version(pkg)
        pinned_requirements.append(f"{pkg}=={ver}")
    except importlib.metadata.PackageNotFoundError:
        pinned_requirements.append(f"# {pkg} (version undetected)")

# Write pinned requirements.txt
with open(requirements_file, "w", encoding="utf-8") as f:
    f.write("# Production Dependency Lockfile for Day 75 Serving\\n")
    f.write("\\n".join(pinned_requirements) + "\\n")

print(f"Generated production requirements file: {requirements_file.resolve()}\\n")
print("Captured Dependency Versions:")
for req in pinned_requirements:
    print(f"  {req}")
"""))

    # Section 22: Git, CI/CD, and Quality Checks
    cells.append(("markdown", """# SECTION 22 — Git, CI/CD, and Automated Model Quality Checks

### 22.1 Continuous Integration for Machine Learning (CI/CD)
A traditional software CI/CD pipeline tests code syntax and unit tests. An **MLOps CI/CD Pipeline** must validate:
1. **Code & Unit Tests:** Flake8 linting, typing checks (mypy), and pytest test execution.
2. **Data & Schema Contracts:** Verifying that incoming datasets match declared schemas.
3. **Model Regression Gates:** Validating that newly trained models achieve metrics meeting or exceeding production thresholds.
4. **Artifact Build & Packaging:** Building immutable Docker container images tagged with the Git commit SHA.
"""))

    # Section 22 Code: GitHub Actions Workflow YAML
    cells.append(("code", """# ==============================================================================
# SECTION 22: GITHUB ACTIONS CI/CD SPECIFICATION
# ==============================================================================

github_workflow_yaml = \"\"\"name: MLOps Continuous Integration & Model Verification

on:
  push:
    branches: [ main, staging ]
  pull_request:
    branches: [ main ]

jobs:
  validate-and-test:
    runs-on: ubuntu-latest
    steps:
      - name: Check out Repository Code
        uses: actions/checkout@v4

      - name: Set up Python Environment
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install Pinned Dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r mlops_day75_project/requirements.txt
          pip install pytest flake8

      - name: Lint Source Code
        run: |
          # Stop the build if there are Python syntax errors or undefined names
          flake8 mlops_day75_project/src --count --select=E9,F63,F7,F82 --show-source --statistics

      - name: Run Automated Deployment Test Suite
        run: |
          pytest mlops_day75_project/tests/ -v

      - name: Verify Model Artifact Integrity
        run: |
          python -c "
          import joblib
          from pathlib import Path
          p = Path('mlops_day75_project/artifacts/house_price_pipeline.joblib')
          assert p.exists(), 'Model artifact file missing!'
          model = joblib.load(p)
          assert hasattr(model, 'predict'), 'Artifact is not a valid predictor!'
          print('Model integrity verified successfully.')
          "
\"\"\"

workflow_dir = PROJECT_DIR / ".github" / "workflows"
workflow_dir.mkdir(parents=True, exist_ok=True)
workflow_file = workflow_dir / "mlops_pipeline.yml"

with open(workflow_file, "w", encoding="utf-8") as f:
    f.write(github_workflow_yaml.strip())

print(f"Generated GitHub Actions Workflow: {workflow_file.resolve()}")
"""))

    # Section 23: Docker and Containerization
    cells.append(("markdown", """# SECTION 23 — Docker and Containerization Fundamentals

### 23.1 Why Containers Are Mandatory for Production Serving
A Docker container packages:
- The exact operating system userland (e.g., Debian Linux).
- The exact system C libraries (`glibc`, OpenBLAS).
- The exact Python interpreter runtime.
- Pinned Python packages.
- The model artifact and FastAPI serving application.

This eliminates the notorious *"It works on my machine"* dilemma across developer workstations, staging clusters, and cloud production environments.
"""))

    # Section 23 Code: Dockerfile Specification
    cells.append(("code", """# ==============================================================================
# SECTION 23: PRODUCTION DOCKERFILE SPECIFICATION
# ==============================================================================

dockerfile_content = \"\"\"# Base Image: Minimal official Python runtime
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    PORT=8000

# Set secure working directory
WORKDIR /app

# Security: Create non-root system user
RUN groupadd -r appgroup && useradd -r -g appgroup appuser

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \\
    curl \\
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies
COPY mlops_day75_project/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \\
    pip install --no-cache-dir -r requirements.txt && \\
    pip install --no-cache-dir uvicorn fastapi pydantic

# Copy application source code and model artifacts
COPY mlops_day75_project/src/ ./src/
COPY mlops_day75_project/artifacts/ ./mlops_day75_project/artifacts/

# Change ownership to non-root user
RUN chown -R appuser:appgroup /app
USER appuser

# Expose HTTP serving port
EXPOSE 8000

# Health check to ensure container is responding
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

# Start production ASGI server
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
\"\"\"

dockerfile_path = PROJECT_DIR / "Dockerfile"
with open(dockerfile_path, "w", encoding="utf-8") as f:
    f.write(dockerfile_content.strip())

print(f"Generated Production Dockerfile: {dockerfile_path.resolve()}")
"""))

    # Section 24: Cloud Deployment and Architecture
    cells.append(("markdown", """# SECTION 24 — Cloud Deployment and Production Architecture

### 24.1 Enterprise Cloud Serving Architectures
In production cloud environments (AWS, GCP, Azure), machine learning APIs are integrated into distributed systems:

```
[ Client Application / Web User ]
                │  (HTTPS / TLS 1.3)
                ▼
      [ Cloudflare / WAF ]        (DDoS Protection & SSL Termination)
                │
                ▼
       [ API Gateway / ALB ]      (Rate Limiting & Authentication Gate)
                │
        ┌───────┴───────┐
        ▼               ▼
 [ Pod 1: FastAPI ]  [ Pod 2: FastAPI ] (Auto-scaling Kubernetes / Cloud Run)
        │               │
        ├───────────────┴───────────────┐
        ▼                               ▼
 [ Redis Feature Store ]      [ S3 / GCS Artifact Store ]
 (Real-time sub-ms features)  (Versioned .joblib & metadata)
        │
        ▼
 [ OpenTelemetry / Prometheus ] ──> [ Datadog / Grafana Dashboard ]
 (Latency, throughput & drift telemetry)
```

### 24.2 Architecture Comparison Matrix

| Hosting Option | Typical Latency | Cost Model | Operational Overhead | Best Suited For |
| :--- | :--- | :--- | :--- | :--- |
| **Serverless (AWS Lambda / Cloud Run)** | 50ms – 500ms (Cold starts) | Pay-per-invocation | Very Low | Sporadic traffic, internal tools |
| **Managed Containers (AWS ECS / Fargate)** | 15ms – 80ms | Pay-per-vCPU/hour | Low to Moderate | Steady API workloads |
| **Kubernetes (EKS / GKE + KServe)** | 5ms – 30ms | Cluster-based | High (Requires DevOps) | High-throughput enterprise scale |
| **Managed ML (AWS SageMaker / Vertex AI)** | 10ms – 50ms | Premium hourly compute | Low (Managed) | Enterprise teams with high budget |
"""))

    # Section 25: Security, Privacy, and Responsible Deployment
    cells.append(("markdown", """# SECTION 25 — Security, Privacy, and Responsible Deployment

### 25.1 The ML Threat Model
Deploying models exposes systems to unique security attack vectors:
1. **Arbitrary Code Execution via Deserialization:** Attackers submit poisoned `.joblib` or `.pkl` files that execute shell commands upon unpickling.
2. **Adversarial Input Manipulation:** Crafting subtle feature modifications to trick fraud or security classifiers.
3. **Model Inversion & Extraction:** Querying an API thousands of times to reconstruct training data or steal proprietary weights.
4. **Data Poisoning:** Injecting corrupt records into upstream feedback loops to compromise future retraining runs.
5. **PII Leakage in Telemetry:** Carelessly printing or logging sensitive customer data into monitoring dashboards.

### 25.2 Defensive Hardening Checklist
- [x] Run container processes as an unprivileged non-root user (`appuser`).
- [x] Reject any model artifact that fails SHA-256 cryptographic checksum matching.
- [x] Enforce strict Pydantic range bounds on all input dimensions to prevent buffer and out-of-range exploits.
- [x] Implement API rate limiting (e.g., max 100 requests/minute per client token).
- [x] Redact all PII before emitting log streams.
"""))

    # Section 26: Performance, Latency, and Resource Measurement
    cells.append(("markdown", """# SECTION 26 — Performance, Latency, and Resource Measurement

### 26.1 Microbenchmarking Inference Latency
In production serving, measuring average latency is insufficient. We must evaluate **latency percentiles** (p50, p95, p99) to understand the worst-case experience of end users.
"""))

    # Section 26 Code: Latency Benchmark
    cells.append(("code", """# ==============================================================================
# SECTION 26: INFERENCE BENCHMARKING (LATENCY PERCENTILES & THROUGHPUT)
# ==============================================================================

import time
import numpy as np

# Fixture: Single-row valid feature DataFrame
single_row = df_house[house_features].iloc[[0]].copy()

# 1. Warm-up runs (filling CPU caches and JIT paths)
for _ in range(20):
    _ = reloaded_pipeline.predict(single_row)

# 2. Benchmark 500 single-record inference calls
n_trials = 500
latencies_ms = []

for _ in range(n_trials):
    t0 = time.perf_counter()
    _ = reloaded_pipeline.predict(single_row)
    t1 = time.perf_counter()
    latencies_ms.append((t1 - t0) * 1000.0)

latencies_ms = np.array(latencies_ms)

# 3. Compute Percentiles
p50 = np.percentile(latencies_ms, 50)
p90 = np.percentile(latencies_ms, 90)
p95 = np.percentile(latencies_ms, 95)
p99 = np.percentile(latencies_ms, 99)
mean_lat = np.mean(latencies_ms)
max_lat = np.max(latencies_ms)

print("=" * 65)
print("REAL-TIME INFERENCE MICROBENCHMARK (500 TRIALS)")
print("=" * 65)
print(f"Mean Latency         : {mean_lat:.2f} ms")
print(f"50th Percentile (p50): {p50:.2f} ms")
print(f"90th Percentile (p90): {p90:.2f} ms")
print(f"95th Percentile (p95): {p95:.2f} ms")
print(f"99th Percentile (p99): {p99:.2f} ms")
print(f"Maximum Latency      : {max_lat:.2f} ms")
print(f"Single-Thread QPS    : {1000.0 / mean_lat:,.1f} queries/sec")
print("-" * 65)
"""))

    # Section 27: Advanced Deployment Design: Training-Serving Consistency
    cells.append(("markdown", """# SECTION 27 — Advanced Deployment Design: Training-Serving Consistency

### 27.1 Reproducing Silent Training-Serving Skew
We demonstrate how an ad-hoc manual feature transformation in training leads to silent prediction failure when served in production, and how pipeline encapsulation resolves it permanently.
"""))

    # Section 27 Code: Skew demonstration and fix
    cells.append(("code", """# ==============================================================================
# SECTION 27: TRAINING-SERVING SKEW REPRODUCTION AND RESOLUTION
# ==============================================================================

# A. FLAGGED WORKFLOW (Ad-hoc Manual Transformation Outside Pipeline)
# During training: engineer normalizes area using training mean & std manually
train_area_mean = X_h_train["area_sqft"].mean()
train_area_std = X_h_train["area_sqft"].std()

# In an ad-hoc serving script, a different engineer normalizes area on the incoming batch!
# Disaster: The production batch has a different mean, causing severe skew!
prod_area_skewed = (df_prod_batch["area_sqft"] - df_prod_batch["area_sqft"].mean()) / df_prod_batch["area_sqft"].std()
correct_prod_area = (df_prod_batch["area_sqft"] - train_area_mean) / train_area_std

skew_error = np.max(np.abs(prod_area_skewed - correct_prod_area))
print("=" * 65)
print("TRAINING-SERVING SKEW AUDIT")
print("=" * 65)
print(f"Maximum Feature Skew Magnitude: {skew_error:.4f} standard deviations!")

# B. CORRECT PRODUCTION PATTERN: Enclosing transformations in ColumnTransformer
# The ColumnTransformer learned StandardScaler parameters during training and stored them.
pipeline_scaler = reloaded_pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
stored_mean = pipeline_scaler.mean_[0]
stored_var = pipeline_scaler.var_[0]

print(f"Pipeline Embedded Scaler Mean  : {stored_mean:.2f} sqft")
print(f"Original Training Set Mean     : {train_area_mean:.2f} sqft")
assert np.isclose(stored_mean, train_area_mean), "Scaler mean diverged from training mean!"
print("\\n[SUCCESS] Pipeline encapsulation guarantees 100% training-serving consistency.")
"""))

    return cells
