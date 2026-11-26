"""part11_speed_latency_decision_framework.py
Week 10 Day 70 - Part 11: Section 13 Speed & Latency Benchmarks & Section 14 Decision Framework
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 13 Overview
    md_sec13 = """# Section 13 — Training Speed, Inference Latency, and Memory Footprint

In production machine learning systems, predictive accuracy is only one facet of model selection. System engineers must also account for:
1. **Training Throughput:** How fast can the model retrain on fresh daily or hourly data batches?
2. **Prediction Latency (ms / 1,000 samples):** How quickly can the model score incoming requests at the API boundary?
3. **Memory Footprint:** Can the model fit into memory-constrained containerized microservices (e.g., AWS Lambda, edge IoT gateways)?

Let us run a benchmark measuring training duration, inference latency, and prediction throughput on identical test splits.
"""
    cells.append(("markdown", md_sec13))

    # Code Cell 14: Speed, Latency, and Throughput Benchmark
    code_speed_benchmark = """# Code Cell 14: Empirical Speed, Latency, and Throughput Benchmark
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.metrics import root_mean_squared_error

# Benchmark on the Industrial Turbine Dataset (Train: 2,100 samples, Test: 450 samples)
# Repeat test inference over 10 iterations to get stable latency measurements
N_LATENCY_REPEATS = 10
test_size = len(X_test_reg)

speed_models = [
    ("Random Forest (100 Trees)", m2_reg_rf),
    ("Classical GBR (100 Trees)", m3_reg_gbr),
    ("HistGradientBoosting (100 Trees)", m4_reg_hist)
]

if LIGHTGBM_AVAILABLE:
    speed_models.append(("LightGBM (100 Trees)", m5_reg_lgb))
if CATBOOST_AVAILABLE:
    speed_models.append(("CatBoost (100 Trees)", m6_reg_cb))

benchmark_audit = []

for name, model_pipe in speed_models:
    # 1. Measure Training Time
    t_start_fit = time.perf_counter()
    model_pipe.fit(X_train_reg, y_train_reg)
    fit_duration = time.perf_counter() - t_start_fit
    
    # 2. Warm-up inference
    _ = model_pipe.predict(X_test_reg)
    
    # 3. Measure Inference Latency
    t_start_infer = time.perf_counter()
    for _ in range(N_LATENCY_REPEATS):
        preds = model_pipe.predict(X_test_reg)
    total_infer_time = time.perf_counter() - t_start_infer
    
    # Compute latency metrics
    avg_batch_time = total_infer_time / N_LATENCY_REPEATS
    latency_per_1k = (avg_batch_time / test_size) * 1000.0 * 1000.0 # milliseconds per 1,000 samples
    throughput_samples_sec = (test_size * N_LATENCY_REPEATS) / total_infer_time
    test_rmse = root_mean_squared_error(y_test_reg, preds)
    
    benchmark_audit.append({
        'Model Architecture': name,
        'Fit Time (s)': round(fit_duration, 3),
        'Inference Latency (ms / 1k)': round(latency_per_1k, 2),
        'Throughput (samples/s)': int(throughput_samples_sec),
        'Test RMSE': round(test_rmse, 4)
    })

df_speed = pd.DataFrame(benchmark_audit)
print("=" * 85)
print("TRAINING SPEED, INFERENCE LATENCY, AND THROUGHPUT BENCHMARK")
print("=" * 85)
print(df_speed.to_string(index=False))
print("-" * 85)
"""
    cells.append(("code", code_speed_benchmark))

    # Markdown Cell 2: Section 14 Practical Decision Framework
    md_sec14 = """# Section 14 — Practical Model-Selection Decision Framework

Selecting the optimal gradient boosting engine requires matching data characteristics, operational constraints, and engineering governance. Use this decision matrix to guide your production architectural choices:

| Scenario | Data & Operational Characteristics | Primary Candidate | Secondary Candidate | Architectural Justification & Key Trade-offs |
| :--- | :--- | :--- | :--- | :--- |
| **Scenario A** | Many continuous features, missing values, non-linear physical interactions. | **LightGBM** | `HistGradientBoosting` | Fast histogram binning, native default-direction routing for missing values. |
| **Scenario B** | High volume of categorical features with meaningful nominal labels. | **CatBoost** | LightGBM | CatBoost's ordered target statistics eliminate target leakage and avoid one-hot dimensionality explosion. |
| **Scenario C** | High-cardinality categorical features ($> 1,000$ unique levels, e.g. User IDs, Zip Codes). | **CatBoost** | LightGBM | Classical one-hot encoding fails. CatBoost builds on-the-fly category combinations and robust smoothed statistics. |
| **Scenario D** | Small training dataset ($N < 5,000$ samples) where overfitting is dangerous. | **CatBoost** or **Classical GBR** | Random Forest | LightGBM's leaf-wise trees overfit small datasets rapidly. CatBoost's symmetric oblivious trees act as strong regularizers. |
| **Scenario E** | Constrained training hardware (limited CPU cores, small RAM budget, massive dataset). | **LightGBM** | `HistGradientBoosting` | GOSS and EFB drastically reduce active sample count and feature dimension; lowest RAM footprint. |
| **Scenario F** | Ultra-low inference latency is mission-critical (real-time sub-millisecond fraud scoring). | **CatBoost** | LightGBM | CatBoost's oblivious trees evaluate splits as bitwise integer operations ($\mathcal{O}(1)$ array lookup) with SIMD vectorization. |
| **Scenario G** | Zero external C++ or third-party package dependencies allowed in production. | **`HistGradientBoosting`** | `GradientBoosting` | Fully integrated in scikit-learn; zero deployment overhead, identical histogram speed. |
| **Scenario H** | High auditability, simplicity, non-specialist team maintenance. | **`HistGradientBoosting`** | Random Forest | Standard scikit-learn API, minimal esoteric hyperparameter tuning required, robust defaults. |
"""
    cells.append(("markdown", md_sec14))

    return cells
