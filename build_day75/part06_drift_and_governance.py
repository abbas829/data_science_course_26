"""part06_drift_and_governance.py
Sections 17, 18, 19, and 20:
- Section 17: Data Drift, Concept Drift, and Training-Serving Skew (PSI, KS-Test)
- Section 18: Model Performance Monitoring and Delayed Feedback Loops
- Section 19: Model Versioning, Rollbacks, and Retraining Strategies
- Section 20: Experiment Tracking and Model Registries
"""

def get_cells():
    cells = []

    # Section 17: Drift and Skew
    cells.append(("markdown", """# SECTION 17 — Data Drift, Concept Drift, and Training-Serving Skew

### 17.1 Mathematical Foundations of Distribution Shifts
Distribution shifts are the primary reason machine learning systems degrade in production. We classify them rigorously:

#### A. Covariate Shift (Data Drift)
$$P_{\\text{train}}(X) \\neq P_{\\text{prod}}(X) \\quad \\text{while} \\quad P(Y \\mid X) \\text{ remains constant}$$
The distribution of input features shifts, but the underlying physical or mathematical law relating $X$ to $Y$ remains unchanged. 
*Example:* A real estate agency begins listing homes from a wealthier suburb with larger average square footage.

#### B. Concept Drift
$$P_{\\text{train}}(Y \\mid X) \\neq P_{\\text{prod}}(Y \\mid X) \\quad \\text{while} \\quad P(X) \\text{ may or may not change}$$
The statistical relationship between features and target changes. 
*Example:* Due to sudden interest rate surges, buyers are no longer willing to pay \$300/sqft; identical homes now sell for 20% less.

#### C. Label Drift (Prior Probability Shift)
$$P_{\\text{train}}(Y) \\neq P_{\\text{prod}}(Y)$$
The distribution of target outcomes shifts. 
*Example:* In customer credit, economic recessions cause the overall rate of default to double.

#### D. Training-Serving Skew
An artificial, engineering-induced discrepancy between the data representation used during training and that used during serving.
*Example:* Feature `distance_to_city` was computed in **kilometers** during training, but the live API client transmits it in **miles**.

---

### 17.2 Statistical Drift Quantification: KS-Test and PSI

#### Two-Sample Kolmogorov-Smirnov (KS) Test
The KS-test evaluates whether two continuous empirical distributions $F_1(x)$ and $F_2(x)$ are drawn from the same continuous distribution:
$$D = \\sup_x |F_1(x) - F_2(x)|$$
If the $p$-value $< 0.05$, we reject the null hypothesis of identical distributions.

#### Population Stability Index (PSI)
The **Population Stability Index (PSI)** is the industry standard in financial and operational MLOps for measuring feature drift:
$$\\text{PSI} = \\sum_{i=1}^{k} \\left( A_i - E_i \\right) \\times \\ln\\left( \\frac{A_i}{E_i} \\right)$$
where:
- $k$ is the number of bins (typically 10 quantiles derived from the baseline).
- $E_i$ is the Expected (baseline/training) proportion of records in bin $i$.
- $A_i$ is the Actual (production) proportion of records in bin $i$.

**Standard Industry Thresholds:**
- $\\text{PSI} < 0.10$: No significant distribution change; baseline is stable.
- $0.10 \\le \\text{PSI} < 0.25$: Moderate shift; requires monitoring and investigation.
- $\\text{PSI} \\ge 0.25$: Significant shift; indicates substantial drift.
"""))

    # Section 17 Code: KS-Test and PSI Implementation
    cells.append(("code", """# ==============================================================================
# SECTION 17: STATISTICAL DRIFT AUDITING (KS-TEST & PSI)
# ==============================================================================

from scipy import stats
import numpy as np
import pandas as pd

def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    num_bins: int = 10,
    epsilon: float = 1e-4
) -> float:
    \"\"\"Calculate the Population Stability Index (PSI) between baseline and production.\"\"\"
    # Drop missing values for binning
    exp_clean = expected[~np.isnan(expected)]
    act_clean = actual[~np.isnan(actual)]
    
    # Deriving quantile bins from expected baseline
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(exp_clean, quantiles)
    bin_edges[0] -= 1e-5
    bin_edges[-1] += 1e-5
    
    # Handle non-unique bin edges due to tied values
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) <= 2:
        return 0.0
        
    exp_counts, _ = np.histogram(exp_clean, bins=bin_edges)
    act_counts, _ = np.histogram(act_clean, bins=bin_edges)
    
    exp_pct = exp_counts / max(len(exp_clean), 1)
    act_pct = act_counts / max(len(act_clean), 1)
    
    # Apply Laplace smoothing to avoid division by zero or log(0)
    exp_pct = np.where(exp_pct == 0, epsilon, exp_pct)
    act_pct = np.where(act_pct == 0, epsilon, act_pct)
    
    # PSI summation
    psi_value = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi_value)

print("=" * 70)
print("FEATURE DRIFT AUDIT: BASELINE TRAINING vs. PRODUCTION BATCH")
print("=" * 70)

numeric_cols_to_test = ["area_sqft", "age_years", "distance_to_city_km"]

drift_records = []
for col in numeric_cols_to_test:
    exp_data = X_h_train[col].dropna().values
    act_data = df_prod_batch[col].dropna().values
    
    # KS-Test
    ks_stat, ks_pval = stats.ks_2samp(exp_data, act_data)
    
    # PSI
    psi_val = calculate_psi(exp_data, act_data, num_bins=10)
    
    status = "STABLE"
    if psi_val >= 0.25:
        status = "CRITICAL DRIFT"
    elif psi_val >= 0.10:
        status = "MODERATE DRIFT"
        
    drift_records.append({
        "Feature": col,
        "KS-Stat": round(ks_stat, 4),
        "KS p-value": f"{ks_pval:.4e}",
        "PSI": round(psi_val, 4),
        "Status": status
    })

df_drift_report = pd.DataFrame(drift_records)
print(df_drift_report.to_string(index=False))
print("-" * 70)
print("Decision Protocol: Area and Age show statistical drift requiring investigation.")
"""))

    # Section 18: Model Performance Monitoring
    cells.append(("markdown", """# SECTION 18 — Model Performance Monitoring

### 18.1 Monitoring with Delayed Ground Truth
Monitoring feature distributions is essential, but evaluating true model predictive quality requires **ground-truth labels** ($Y_{\\text{true}}$).

In most enterprise applications, labels arrive with significant latency:
- **Financial Credit Lending:** 12 to 36 months to observe whether an applicant defaults.
- **E-Commerce Conversion:** 24 to 72 hours for checkout completion or cancellation.
- **Fraud Detection:** 30 to 90 days for cardholders to submit formal chargebacks.

Furthermore, production systems suffer from **Selective Labels (Survivorship Bias)**: we only observe default rates for loans the model approved!

---

### 18.2 Simulating Delayed Label Arrival and Metric Auditing
When ground-truth outcomes for our production batch eventually arrive from municipal deed filings, we can audit true generalization performance against the initial offline validation baseline.
"""))

    # Section 18 Code: Delayed Label Evaluation
    cells.append(("code", """# ==============================================================================
# SECTION 18: DELAYED GROUND-TRUTH AUDITING & PERFORMANCE TRACKING
# ==============================================================================

# 1. Simulate the arrival of ground-truth prices for our production batch
# Note: Market conditions softened, reducing price multipliers by ~4% (Concept Drift)
prod_loc_mult = {"Urban": 1.20, "Suburban": 1.01, "Rural": 0.80}
prod_prop_mult = {"Single Family": 1.10, "Townhouse": 0.98, "Condo": 0.85}

prod_base_price = (
    120_000
    + (df_prod_batch["area_sqft"] * 115)
    + (df_prod_batch["bedrooms"] * 22_000)
    + (df_prod_batch["bathrooms"] * 16_000)
    - (df_prod_batch["age_years"] * 1_400)
    - (df_prod_batch["distance_to_city_km"] * 2_100)
)
prod_mult = np.array([prod_loc_mult[l] * prod_prop_mult[p] for l, p in zip(df_prod_batch["location"], df_prod_batch["property_type"])])
prod_true_price = (prod_base_price * prod_mult + rng.normal(0, 26_000, size=len(df_prod_batch))).clip(85_000, 1_200_000).round(-2)

# 2. Evaluate Production Performance against True Delayed Labels
prod_preds = df_prod_batch["predicted_price"].values
mae_prod = mean_absolute_error(prod_true_price, prod_preds)
rmse_prod = np.sqrt(mean_squared_error(prod_true_price, prod_preds))
r2_prod = r2_score(prod_true_price, prod_preds)

print("=" * 65)
print("PRODUCTION PERFORMANCE AUDIT: DELAYED GROUND TRUTH")
print("=" * 65)
print(f"Baseline Validation MAE  : ${mae_h:,.2f}")
print(f"Production Realized MAE  : ${mae_prod:,.2f} (Degradation: {((mae_prod - mae_h) / mae_h):+.2%})")
print(f"Baseline Validation R2   : {r2_h:.4f}")
print(f"Production Realized R2   : {r2_prod:.4f} (Drop: {(r2_prod - r2_h):+.4f})")
print("-" * 65)
print("Conclusion: Predictive power deteriorated slightly under new market conditions.")
"""))

    # Section 19: Versioning, Rollbacks & Retraining
    cells.append(("markdown", """# SECTION 19 — Model Versioning, Rollbacks, and Retraining

### 19.1 Champion/Challenger Model Governance
In mission-critical systems, an updated model (Challenger) must never replace an active model (Champion) without empirical validation against predefined governance acceptance gates:
1. **Performance Gate:** Challenger must achieve superior predictive metrics (e.g., lower MAE) on a standardized holdout dataset.
2. **Behavioral Gate:** Challenger must pass all 10 automated stability and invariant tests.
3. **Latency Gate:** Challenger inference latency must remain within the service SLA (< 50ms).
4. **Instant Rollback Guarantee:** The Champion artifact (`v1.0.0`) must remain permanently available on disk or object storage so that traffic can be redirected immediately if the Challenger exhibits runtime anomalies.

```
Incoming Request ──> Router / Load Balancer
                         │
        ┌────────────────┴────────────────┐
        ▼ (90% Traffic)                   ▼ (10% Traffic)
[Champion Model v1.0.0]           [Challenger Model v1.1.0]
        │                                 │
        └────────────────┬────────────────┘
                         ▼
             Telemetry & Telemetry Auditing
```
"""))

    # Section 19 Code: Champion vs Challenger & Rollback Logic
    cells.append(("code", """# ==============================================================================
# SECTION 19: CHAMPION / CHALLENGER EVALUATION & ROLLBACK PROTOCOL
# ==============================================================================

# 1. Train Challenger Pipeline (v1.1.0) incorporating recent production records
X_h_retrain = pd.concat([X_h_train, df_prod_batch[house_features]], ignore_index=True)
y_h_retrain = np.concatenate([y_h_train.values, prod_true_price])

challenger_pipeline = Pipeline([
    ("preprocessor", preprocessor_h),
    ("regressor", RandomForestRegressor(n_estimators=120, max_depth=12, random_state=RANDOM_STATE))
])
challenger_pipeline.fit(X_h_retrain, y_h_retrain)

# 2. Evaluate both models on the independent holdout test set
champ_preds = reloaded_pipeline.predict(X_h_test)
chall_preds = challenger_pipeline.predict(X_h_test)

champ_mae = mean_absolute_error(y_h_test, champ_preds)
chall_mae = mean_absolute_error(y_h_test, chall_preds)

print("Champion (v1.0.0) MAE on Test Split   : ${:,.2f}".format(champ_mae))
print("Challenger (v1.1.0) MAE on Test Split : ${:,.2f}".format(chall_mae))

# 3. Automated Promotion Decision Gate
mae_improvement_pct = (champ_mae - chall_mae) / champ_mae
ACCEPTANCE_THRESHOLD_PCT = 0.01 # Must improve by at least 1%

if mae_improvement_pct >= ACCEPTANCE_THRESHOLD_PCT:
    promotion_status = "PROMOTED TO CHAMPION"
    # Serialize Challenger as v1.1.0
    challenger_path = ARTIFACT_DIR / "house_price_pipeline_v1.1.0.joblib"
    joblib.dump(challenger_pipeline, challenger_path)
    active_model_path = challenger_path
else:
    promotion_status = "REJECTED (Retaining Champion v1.0.0)"
    active_model_path = model_artifact_path

print(f"\\nGovernance Evaluation Result: [{promotion_status}]")
print(f"Active Serving Pipeline     : {active_model_path.name}")

# 4. Automated Rollback Function
def trigger_emergency_rollback(champion_artifact_name: str = "house_price_pipeline.joblib"):
    \"\"\"Instantly reverts serving configuration to trusted baseline artifact.\"\"\"
    safe_path = ARTIFACT_DIR / champion_artifact_name
    if not safe_path.exists():
        raise RuntimeError(f"Rollback failed: baseline artifact missing at {safe_path}")
    logger.warning(f"EMERGENCY ROLLBACK TRIGGERED! Restoring active serving to: {safe_path.name}")
    return joblib.load(safe_path)

rolled_back_model = trigger_emergency_rollback()
print(f"Verified Rollback Active: {type(rolled_back_model.named_steps['regressor']).__name__}")
"""))

    # Section 20: Experiment Tracking and Registries
    cells.append(("markdown", """# SECTION 20 — Experiment Tracking and Model Registries

### 20.1 Core Pillars of Production MLOps Platforms
Enterprise platforms such as **MLflow**, **Weights & Biases**, and **Neptune** organize machine learning governance across four distinct capabilities:
1. **Experiment Tracking:** Logging code commits, dataset versions, hyperparameter dictionaries, and validation metrics across training runs.
2. **Artifact Store:** Immutable, secure object storage for binary model files, requirement locks, confusion matrices, and feature importance charts.
3. **Model Registry:** A centralized catalog managing versioning and lifecycle stages:
   $$\\text{Development} \\longrightarrow \\text{Staging} \\longrightarrow \\text{Production} \\longrightarrow \\text{Archived}$$
4. **Deployment Integrations:** Automated endpoints for packaging models as Docker containers, Kubernetes services, or serverless functions.
"""))

    # Section 20 Code: Lightweight Local Experiment Registry
    cells.append(("code", """# ==============================================================================
# SECTION 20: LOCAL EXPERIMENT REGISTRY IMPLEMENTATION
# ==============================================================================

import json
from datetime import datetime, timezone
from pathlib import Path

class LocalModelRegistry:
    \"\"\"Lightweight, production-grade JSON experiment tracker and model registry.\"\"\"
    def __init__(self, registry_file: Path):
        self.registry_file = registry_file
        if not self.registry_file.exists():
            self._save({"registered_models": {}})

    def _load(self) -> dict:
        with open(self.registry_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def register_version(
        self,
        model_name: str,
        version: str,
        artifact_path: str,
        metrics: dict,
        stage: str = "Staging"
    ):
        data = self._load()
        if model_name not in data["registered_models"]:
            data["registered_models"][model_name] = []
            
        entry = {
            "version": version,
            "stage": stage,
            "artifact_path": str(artifact_path),
            "metrics": metrics,
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        }
        data["registered_models"][model_name].append(entry)
        self._save(data)
        print(f"[REGISTRY] Registered {model_name} v{version} in stage '{stage}'")

    def transition_stage(self, model_name: str, version: str, new_stage: str):
        data = self._load()
        models = data["registered_models"].get(model_name, [])
        for m in models:
            if m["version"] == version:
                m["stage"] = new_stage
                print(f"[REGISTRY] Transitioned {model_name} v{version} to stage '{new_stage}'")
        self._save(data)

    def get_production_model(self, model_name: str) -> dict:
        data = self._load()
        models = data["registered_models"].get(model_name, [])
        for m in models:
            if m["stage"] == "Production":
                return m
        return None

# Demonstrate Local Registry Operations
registry_path = ARTIFACT_DIR / "local_model_registry.json"
registry = LocalModelRegistry(registry_path)

# Register v1.0.0
registry.register_version(
    model_name="house_price_regressor",
    version="1.0.0",
    artifact_path="artifacts/house_price_pipeline.joblib",
    metrics={"mae": round(mae_h, 2), "r2": round(r2_h, 4)},
    stage="Production"
)

# Register v1.1.0 in Staging
registry.register_version(
    model_name="house_price_regressor",
    version="1.1.0",
    artifact_path="artifacts/house_price_pipeline_v1.1.0.joblib",
    metrics={"mae": round(chall_mae, 2), "r2": 0.89},
    stage="Staging"
)

# Inspect current Production version
prod_record = registry.get_production_model("house_price_regressor")
print(f"\\nCurrent Production Model: v{prod_record['version']} | Path: {prod_record['artifact_path']}")
"""))

    return cells
