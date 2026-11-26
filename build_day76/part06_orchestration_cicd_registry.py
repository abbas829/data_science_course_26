"""part06_orchestration_cicd_registry.py
Sections 16, 17, 18, and 19:
- Section 16: Pipeline Orchestration Concepts & Simulated Task DAG
- Section 17: CI/CD and Continuous Training (CT) Architecture
- Section 18: Enterprise Model Registry and Lifecycle Management
- Section 19: Safe Promotion, Deployment Strategies, and Rollback Protocols
"""

def get_cells():
    cells = []

    # Section 16: Pipeline Orchestration Concepts
    cells.append(("markdown", """# SECTION 16 — Pipeline Orchestration Concepts

### 16.1 Why Machine Learning Requires Workflow Orchestration
In production systems, machine learning workflows cannot be executed as monolithic Python scripts. They consist of distinct, decoupled computational tasks that execute across heterogeneous infrastructure (e.g., extracting data via distributed Spark jobs, training on GPU instances, and validating on lightweight CPU workers).

**Workflow Orchestration Platforms** (such as **Apache Airflow**, **Prefect**, **Dagster**, and **Kubeflow Pipelines**) manage these workflows by modeling them as **Directed Acyclic Graphs (DAGs)**.

```
[ Ingest Raw Data ] ──> [ Validate Data Contract ]
                                │
                        ┌───────┴───────┐
                        ▼               ▼
          [ Preprocess Features ]   [ Generate Data Audit ]
                        │
                        ▼
            [ Train Candidate Model ]
                        │
                        ▼
          [ Evaluate Acceptance Gates ]
                        │
                        ▼
         [ Register Artifact in Registry ]
```

---

### 16.2 Essential Orchestration Concepts
- **Directed Acyclic Graph (DAG):** A mathematical graph of nodes (tasks) and directed edges (dependencies) with no closed loops.
- **Task Isolation:** Each task executes in an isolated environment with explicit inputs and outputs.
- **Idempotency:** Executing a task multiple times with the same inputs produces the identical state without unintended side-effects.
- **Retries and Exponential Backoff:** Handling transient network or database connection errors automatically.
- **Backfills:** Re-running historical date partitions after fixing an upstream data transformation bug.
- **Task-Level Observability:** Tracking execution duration, memory consumption, and logs per node.
"""))

    # Section 16 Code: Simulated Orchestration Engine
    cells.append(("code", '''# ==============================================================================
# SECTION 16: SIMULATED TASK DAG ORCHESTRATION ENGINE
# ==============================================================================

class TaskContext:
    """Shared state container passed between orchestrated DAG tasks."""
    def __init__(self):
        self.state = {}
        self.logs = []

    def log(self, message: str):
        entry = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S.%f')[:-3]}] {message}"
        self.logs.append(entry)

class Task:
    """Atomic, isolated unit of computation in an ML DAG."""
    def __init__(self, name: str, action, max_retries: int = 2):
        self.name = name
        self.action = action
        self.max_retries = max_retries

    def execute(self, context: TaskContext) -> bool:
        context.log(f"Starting task: {self.name}")
        for attempt in range(1, self.max_retries + 1):
            try:
                self.action(context)
                context.log(f"Completed task: {self.name} (Attempt {attempt})")
                return True
            except Exception as exc:
                context.log(f"Task {self.name} failed attempt {attempt}/{self.max_retries}: {str(exc)}")
                if attempt == self.max_retries:
                    context.log(f"Task {self.name} failed permanently.")
                    return False
                time.sleep(0.05)
        return False

# Build a simulated DAG
def task_ingest(ctx: TaskContext):
    ctx.state["raw_data"] = df_train
    ctx.log(f"Ingested {len(df_train)} historical records.")

def task_validate(ctx: TaskContext):
    df = ctx.state["raw_data"]
    pass_cols, _ = validate_required_columns(df, FEATURE_CONTRACT + ["price"])
    if not pass_cols:
        raise ValueError("Data validation check failed.")
    ctx.state["validation_passed"] = True
    ctx.log("Data contract validated successfully.")

def task_train(ctx: TaskContext):
    train_res = train_candidate_model(
        training_data=ctx.state["raw_data"],
        validation_data=df_val,
        target_column="price",
        feature_columns=FEATURE_CONTRACT,
        numeric_features=NUM_COLS,
        categorical_features=CAT_COLS,
        model_version="1.0.0"
    )
    ctx.state["model"] = train_res["fitted_pipeline"]
    ctx.state["mae"] = train_res["candidate_metrics"]["mae"]
    ctx.log(f"Fitted candidate pipeline. Val MAE = ${ctx.state['mae']:,.2f}")

dag_tasks = [
    Task("IngestData", task_ingest),
    Task("ValidateContract", task_validate),
    Task("TrainPipeline", task_train)
]

# Execute DAG Coordinator
ctx = TaskContext()
print("=" * 65)
print("EXECUTING SIMULATED ORCHESTRATION DAG")
print("=" * 65)
dag_success = True
for t in dag_tasks:
    if not t.execute(ctx):
        dag_success = False
        break

for log_line in ctx.logs:
    print(log_line)
print(f"\\nDAG Execution Status: [{'SUCCESS' if dag_success else 'FAILED'}]")
'''))

    # Section 17: CI/CD and Continuous Training
    cells.append(("markdown", """# SECTION 17 — CI/CD and Continuous Training (CT)

### 17.1 Continuous Integration, Delivery, and Training
- **Continuous Integration (CI):** Automates linting (flake8), typing (mypy), and unit tests (pytest) on every Git commit or pull request.
- **Continuous Delivery (CD):** Automates building hardened Docker containers and deploying inference APIs to staging environments.
- **Continuous Training (CT):** Automates the retraining of model pipelines when triggered by verified data or concept drift.

```
[ New Labeled Data ] ──> [ Data Validation Gate ]
                                │
                        [ Train Candidate ]
                                │
                    [ Model Acceptance Gate ]
                                │
                    [ Policy / Human Review ]
                                │
                    [ Automated Canary Deploy ]
```

> [!WARNING]
> **The Danger of Full Auto-Deployment:** In mission-critical systems (finance, healthcare, legal), a newly trained model must **never** be auto-promoted to 100% of production traffic without an approval gate or progressive Canary rollout.
"""))

    # Section 17 Code: GitHub Actions CI/CD Specification
    cells.append(("code", '''# ==============================================================================
# SECTION 17: GITHUB ACTIONS CI/CD WORKFLOW SPECIFICATION
# ==============================================================================

github_ci_yaml = """name: MLOps Automated Continuous Integration & Validation

on:
  push:
    branches: [ main, staging ]
  pull_request:
    branches: [ main ]

jobs:
  mlops-ci-pipeline:
    runs-on: ubuntu-latest
    steps:
      - name: Check out source code
        uses: actions/checkout@v4

      - name: Set up Python 3.11 environment
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install flake8 pytest joblib scikit-learn pandas numpy scipy

      - name: Lint source code
        run: |
          flake8 advanced_mlops_day76/src --count --select=E9,F63,F7,F82 --show-source --statistics

      - name: Execute automated quality gates and unit tests
        run: |
          python -m pytest advanced_mlops_day76/tests/ -v

      - name: Audit model artifact checksum integrity
        run: |
          python -c "
          import hashlib, json
          from pathlib import Path
          meta = json.load(open('advanced_mlops_day76/metadata/model_metadata.json'))
          artifact = Path('advanced_mlops_day76/artifacts') / meta['artifact_filename']
          assert artifact.exists(), 'Artifact missing'
          sha = hashlib.sha256(open(artifact, 'rb').read()).hexdigest()
          assert sha == meta['artifact_sha256'], 'Checksum mismatch!'
          print('Artifact cryptographic checksum verified successfully.')
          "
"""

workflow_path = BASE_DIR / ".github" / "workflows" / "mlops_ci.yml"
workflow_path.parent.mkdir(parents=True, exist_ok=True)
with open(workflow_path, "w", encoding="utf-8") as f:
    f.write(github_ci_yaml.strip())

print(f"Generated production GitHub Actions CI/CD workflow: {workflow_path.resolve()}")
'''))

    # Section 18: Model Registry and Lifecycle Management
    cells.append(("markdown", """# SECTION 18 — Model Registry and Lifecycle Management

### 18.1 Lifecycle States in an Enterprise Model Registry
An enterprise **Model Registry** (such as in MLflow or Google Cloud Vertex AI) is a centralized catalog managing the lifecycle stages of trained model artifacts:
1. **`Candidate`:** A newly trained and packaged artifact awaiting validation.
2. **`Approved`:** A candidate that has satisfied all automated acceptance gates.
3. **`Production` (Champion):** The active model currently serving production inference traffic.
4. **`Archived`:** Former production models preserved for historical reproducibility and audit compliance.

#### Mandatory Governance Rules:
- A candidate that failed acceptance gates **cannot** transition to `Approved`.
- Every transition must record the user ID, timestamp, and justification.
- When a new model transitions to `Production`, the previous Champion is transitioned to `Archived`, remaining permanently available for instant rollback.
"""))

    # Section 18 Code: Model Registry Simulation
    cells.append(("code", '''# ==============================================================================
# SECTION 18: LOCAL ENTERPRISE MODEL REGISTRY IMPLEMENTATION
# ==============================================================================

class EnterpriseModelRegistry:
    """Production-grade Model Registry managing versions, stages, and governance logs."""
    def __init__(self, registry_file: Path):
        self.registry_file = registry_file
        if not self.registry_file.exists():
            self._save({"models": {}, "audit_log": []})

    def _load(self) -> dict:
        with open(self.registry_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def register_candidate(
        self,
        model_name: str,
        version: str,
        artifact_path: str,
        sha256: str,
        metrics: dict,
        passed_acceptance: bool
    ):
        data = self._load()
        if model_name not in data["models"]:
            data["models"][model_name] = []
            
        # Overwrite/update existing entry for the same version if re-registering
        data["models"][model_name] = [m for m in data["models"][model_name] if m["version"] != version]
            
        entry = {
            "version": version,
            "stage": "Approved" if passed_acceptance else "Rejected",
            "artifact_path": str(artifact_path),
            "sha256": sha256,
            "metrics": metrics,
            "registered_utc": datetime.now(timezone.utc).isoformat()
        }
        data["models"][model_name].append(entry)
        data["audit_log"].append({
            "action": "REGISTER_CANDIDATE",
            "model": model_name,
            "version": version,
            "status": entry["stage"],
            "timestamp": entry["registered_utc"]
        })
        self._save(data)
        print(f"[REGISTRY] Registered {model_name} v{version} -> Stage: [{entry['stage']}]")

    def promote_to_production(self, model_name: str, version: str, approver: str = "MLOps_Gatekeeper"):
        data = self._load()
        models = data["models"].get(model_name, [])
        target = next((m for m in models if m["version"] == version), None)
        
        if not target:
            raise ValueError(f"Model {model_name} v{version} not found in registry.")
        if target["stage"] != "Approved":
            raise PermissionError(f"Cannot promote model in '{target['stage']}' stage. Must be 'Approved'.")
            
        # Archive current production models
        for m in models:
            if m["stage"] == "Production":
                m["stage"] = "Archived"
                print(f"[REGISTRY] Archived previous production version v{m['version']}")
                
        target["stage"] = "Production"
        target["promoted_by"] = approver
        target["promoted_utc"] = datetime.now(timezone.utc).isoformat()
        
        data["audit_log"].append({
            "action": "PROMOTE_TO_PRODUCTION",
            "model": model_name,
            "version": version,
            "approver": approver,
            "timestamp": target["promoted_utc"]
        })
        self._save(data)
        print(f"[REGISTRY] PROMOTED {model_name} v{version} to [PRODUCTION]")

    def get_active_production_model(self, model_name: str) -> dict:
        data = self._load()
        models = data["models"].get(model_name, [])
        return next((m for m in models if m["stage"] == "Production"), None)

# Initialize local registry (clean file for idempotent execution)
registry_path = METADATA_DIR / "model_registry.json"
if registry_path.exists():
    registry_path.unlink()
registry = EnterpriseModelRegistry(registry_path)

# 1. Register v1.0.0
registry.register_candidate(
    model_name="house_price_valuation",
    version="1.0.0",
    artifact_path="artifacts/candidate_pipeline.joblib",
    sha256=artifact_checksum,
    metrics={"mae": gate_result_v1["candidate_mae"], "r2": gate_result_v1["candidate_r2"]},
    passed_acceptance=gate_result_v1["acceptance_passed"]
)

# 2. Promote v1.0.0 to Production
registry.promote_to_production("house_price_valuation", "1.0.0")

# 3. Register a failing candidate v1.0.1 (should be marked Rejected)
registry.register_candidate(
    model_name="house_price_valuation",
    version="1.0.1",
    artifact_path="artifacts/failing_pipeline.joblib",
    sha256="00000000000000000000",
    metrics={"mae": 99999.0, "r2": -1.5},
    passed_acceptance=False
)

# Verify promotion guard: Attempting to promote rejected candidate raises PermissionError
try:
    registry.promote_to_production("house_price_valuation", "1.0.1")
except PermissionError as pe:
    print(f"[REGISTRY GUARD] Successfully blocked illegal promotion: {pe}")
'''))

    # Section 19: Safe Promotion, Deployment Strategies, and Rollbacks
    cells.append(("markdown", """# SECTION 19 — Safe Promotion, Deployment, and Rollback

### 19.1 Deployment Traffic Routing Strategies
- **Canary Deployment:** Routes 2–5% of live requests to the new model version while 95% remains on the baseline. If error rates or latency spike, traffic is redirected to the baseline instantly.
- **Blue-Green Deployment:** Two identical physical production environments exist. 100% of traffic is switched to Green via load-balancer DNS once Green passes health audits.
- **Shadow Deployment:** Duplicate requests are scored asynchronously by the candidate model without returning results to users.

---

### 19.2 Automated Emergency Rollback Protocol
If the active production model experiences runtime anomalies (HTTP 500 errors or division-by-zero crashes), the MLOps router must execute an **instant rollback** to the last known stable Archived version.
"""))

    # Section 19 Code: Promotion & Emergency Rollback
    cells.append(("code", '''# ==============================================================================
# SECTION 19: PROMOTION SIMULATION & EMERGENCY ROLLBACK PROTOCOL
# ==============================================================================

# 1. Register and Promote Challenger v1.1.0 (trained in Section 8)
chall_path = ARTIFACT_DIR / "challenger_pipeline.joblib"
joblib.dump(challenger_pipe, chall_path)
chall_sha = calculate_sha256(chall_path)

registry.register_candidate(
    model_name="house_price_valuation",
    version="1.1.0",
    artifact_path=str(chall_path),
    sha256=chall_sha,
    metrics={"mae": round(chall_mae, 2), "r2": round(chall_r2, 4)},
    passed_acceptance=True
)
registry.promote_to_production("house_price_valuation", "1.1.0")

# Active production model is now v1.1.0
active_model = registry.get_active_production_model("house_price_valuation")
print(f"\\nCurrent Active Production Model: v{active_model['version']}")

# 2. Automated Emergency Rollback Handler
def trigger_emergency_model_rollback(model_name: str, registry_instance: EnterpriseModelRegistry) -> dict:
    """Reverts serving to the most recent Archived production version."""
    data = registry_instance._load()
    models = data["models"].get(model_name, [])
    
    # Locate active model and most recent archived model
    active = next((m for m in models if m["stage"] == "Production"), None)
    archived_candidates = [m for m in models if m["stage"] == "Archived"]
    
    if not archived_candidates:
        raise RuntimeError("Rollback failed: No archived historical versions available!")
        
    last_stable = archived_candidates[-1]
    
    if active:
        active["stage"] = "Quarantined_Rollback"
        
    last_stable["stage"] = "Production"
    last_stable["rollback_restored_utc"] = datetime.now(timezone.utc).isoformat()
    
    data["audit_log"].append({
        "action": "EMERGENCY_ROLLBACK",
        "model": model_name,
        "from_version": active["version"] if active else "unknown",
        "to_version": last_stable["version"],
        "timestamp": last_stable["rollback_restored_utc"]
    })
    registry_instance._save(data)
    active_ver = active["version"] if active else "none"
    print(f"[EMERGENCY ROLLBACK] Restored {model_name} to v{last_stable['version']} | Quarantined v{active_ver}")
    return last_stable

# Execute Emergency Rollback Simulation
rolled_back = trigger_emergency_model_rollback("house_price_valuation", registry)
current_active = registry.get_active_production_model("house_price_valuation")
print(f"Verified Active Serving After Rollback: v{current_active['version']}")
assert current_active["version"] == "1.0.0", "Rollback failed to restore v1.0.0!"
'''))

    return cells
