"""
part01_foundations_math_and_environment.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Sections 1 to 3: Title Page, Environment Setup & Reproducibility, Mathematical Foundations of Feature Interactions.
"""

def get_cells():
    cells = []

    # Title Page
    cells.append(('markdown', r"""# Week 8 — Day 55
# Interaction, Polynomial & Automated Feature Engineering

---

## 1. Curriculum Position & Context

Welcome to **Day 55** of the Data Science & Machine Learning Master Curriculum!

### Curriculum Track: Phase 6 — Advanced Feature Engineering
- **Day 50:** Feature Engineering Fundamentals and Feature Creation
- **Day 51:** Advanced Numerical Feature Engineering (Scaling, Power Transforms, Discretization, Splines)
- **Day 52:** Advanced Categorical Feature Engineering (High-Cardinality, Target Encoding, Embeddings)
- **Day 53:** Advanced Time-Based and Temporal Feature Engineering (Calendar, Cyclical, Rolling Windows, RFM)
- **Day 54:** Advanced Aggregation, Group-Based and Entity-Level Feature Engineering
- **Day 55 (Today): Interaction, Polynomial & Automated Feature Engineering**
- **Day 56 (Tomorrow):** Feature Selection & The Complete Feature Engineering Capstone

### Estimated Study Time
**4.5 – 5.5 Hours** (Comprehensive lecture, interactive math, unit tests, leakage audits, comparative benchmarking, master capstone project, and mastery assessment).

### Required Libraries
- `numpy` (>= 1.24) — Deterministic vectorized mathematical computations
- `pandas` (>= 2.0) — High-throughput tabular manipulation and temporal partitioning
- `scipy` (>= 1.10) — Statistical hypothesis testing and sparse linear algebra
- `scikit-learn` (>= 1.3) — Estimators, transformers, polynomial expansion, pipelines, metrics
- `matplotlib` (>= 3.7) — Independent statistical visualizations (standalone figures, no subplots)
- `joblib` — Enterprise model and transformer persistence

### Practical Project Overview
In this masterclass, we tackle **Enterprise Fraud-Risk Prediction and Behavioral Anomaly Detection**. We will synthesize an enterprise-scale transaction fact table (100,000 transactions across 10,000 unique cardholders and 1,200 merchant categories). We will build:
1. Mathematical formulations of linear and non-linear interactions ($x_i \cdot x_j$, $x_i / x_j$, categorical crosses).
2. Polynomial expansions with controlled degree constraints and mathematical explosion bounds.
3. A fully functional, production-grade `AutomatedFeatureGenerator` adhering to scikit-learn transformer protocols.
4. Deep Feature Synthesis (DFS) relational aggregations with strict point-in-time correctness.
5. A comprehensive **Leakage Lab** identifying and repairing 15 distinct failure modes.
6. Rigorous comparative benchmarking evaluating baseline, manual domain, polynomial, and automated feature sets across linear and gradient-boosted architectures.

---

## 2. Learning Objectives

By the conclusion of this notebook, you will be able to:

1. **Explain the Essential Need for Interaction Features:** Formulate mathematically how feature interactions capture non-additive synergies that individual univariate features cannot represent.
2. **Identify Relationships Inaccessible to Simple Models:** Diagnose when linear, generalized linear, or shallow tree models fail due to missing cross-product or ratio signals.
3. **Construct Cross-Domain Feature Interactions:** Engineer numerical $\times$ numerical, numerical $\times$ categorical, categorical $\times$ categorical, and temporal $\times$ behavioral interactions safely.
4. **Govern Polynomial Expansion:** Deploy Scikit-Learn's `PolynomialFeatures` without triggering catastrophic dimensionality explosion, high multicollinearity, or memory exhaustion.
5. **Analyze Combinatorial Explosion Bounds:** Derive exact mathematical formulas ($\binom{p+d}{d}-1$ and $\sum_{k=1}^{\min(p,d)} \binom{p}{k}$) to pre-calculate feature space growth.
6. **Implement Controlled Automated Feature Generation:** Build an object-oriented, scikit-learn compatible transformer engine (`AutomatedFeatureGenerator`) enforcing safe mathematical operations, provenance tracking, and strict depth bounds.
7. **Master Deep Feature Synthesis (DFS) Principles:** Apply forward and reverse relational aggregation primitives across normalized entity graphs without circular dependencies.
8. **Enforce Leakage-Safe Feature Pipelines:** Guarantee point-in-time correctness, chronological partitioning, and eliminate all target-informed leakage during feature generation.
9. **Benchmark Feature Engineering Paradigms:** Statistically contrast baseline raw features, domain-expert interactions, polynomial expansions, and automated feature sets on identical out-of-time test data.
10. **Execute Multi-Stage Feature Screening & Pruning:** Eliminate redundant, zero-variance, highly collinear, and low-importance features using robust filter and wrapper techniques.
11. **Design Reusable, Testable ML Architecture:** Implement custom estimators inheriting from `BaseEstimator` and `TransformerMixin`, complete with automated unit verification suites.
12. **Quantify Incremental Business & Computational Value:** Run structured ablation experiments comparing ROC-AUC, PR-AUC, training latency, inference throughput, and memory footprint.
"""))

    # Environment Setup Markdown
    cells.append(('markdown', r"""---

## 3. Environment Setup & Reproducibility Framework

In machine learning feature engineering, **reproducibility is not an afterthought—it is a scientific prerequisite**. When testing whether an interaction term $x_1 \times x_2$ provides genuine lift over main effects $x_1$ and $x_2$, any variation in random data partitioning, synthetic noise generation, or cross-validation fold splitting can introduce confounding variance that mimics feature utility.

To ensure deterministic, reproducible results:
- We instantiate NumPy's modern Generator API: `rng = np.random.default_rng(42)`.
- We assign `random_state=42` across all stochastic Scikit-Learn transformers and estimators.
- We establish automated memory auditing and numerical health inspection routines.
"""))

    # Code Cell: Imports and Environment Setup
    cells.append(('code', r"""# Environment Verification and Global Configuration
import sys
import os
import io
import time
import math
import warnings
from typing import List, Dict, Tuple, Optional, Union, Any

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Suppress non-critical runtime warnings for clean presentation
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Global Deterministic Seed Configuration
GLOBAL_SEED = 42
rng = np.random.default_rng(GLOBAL_SEED)

# Verify Environment Versions
env_info = {
    "Python": sys.version.split()[0],
    "NumPy": np.__version__,
    "Pandas": pd.__version__,
    "Scipy": scipy.__version__,
    "Scikit-Learn": sklearn.__version__,
    "Joblib": joblib.__version__,
    "Matplotlib": matplotlib.__version__
}

print("=" * 60)
print("ENVIRONMENT INITIALIZED SUCCESSFULLY")
print("=" * 60)
for pkg, ver in env_info.items():
    print(f"  * {pkg:<15}: {ver}")
print(f"  * Global Random Seed : {GLOBAL_SEED}")
print("=" * 60)
"""))

    # Reusable Diagnostic & Audit Helpers Markdown & Code
    cells.append(('markdown', r"""### Reusable Audit & Evaluation Utilities

We establish three core auditing functions used throughout this masterclass:
1. `audit_dataframe_health(df)`: Scans for missing values, infinite entries, and records memory consumption.
2. `measure_memory_mb(df)`: Calculates exact in-memory RAM usage in Megabytes using deep memory profiling.
3. `evaluate_classifier_performance(model, X_train, y_train, X_val, y_val, model_name)`: Trains an estimator and reports ROC-AUC, Average Precision (PR-AUC), F1-score, precision, recall, training duration, and inference latency.
"""))

    cells.append(('code', r"""# Diagnostic and Evaluation Helpers

def measure_memory_mb(df: pd.DataFrame) -> float:
    '''Compute total DataFrame memory usage in Megabytes (deep inspection).'''
    return float(df.memory_usage(deep=True).sum() / (1024 * 1024))

def audit_dataframe_health(df: pd.DataFrame, label: str = "DataFrame") -> pd.DataFrame:
    '''
    Conducts a rigorous data-health inspection:
    Checks row count, column count, memory footprint, null counts, and infinite values.
    '''
    total_rows = len(df)
    total_cols = df.shape[1]
    mem_mb = measure_memory_mb(df)
    
    null_counts = df.isnull().sum()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_counts = {c: int(np.isinf(df[c]).sum()) for c in numeric_cols if np.isinf(df[c]).any()}
    
    print(f"--- [HEALTH AUDIT] {label} ---")
    print(f"  Shape          : {total_rows:,} rows x {total_cols} columns")
    print(f"  Memory Footprint: {mem_mb:.2f} MB")
    print(f"  Null Values    : {int(null_counts.sum())} total across {int((null_counts > 0).sum())} columns")
    if inf_counts:
        print(f"  [WARNING] Infinite Values Detected: {inf_counts}")
    else:
        print(f"  Infinite Values: None detected (Clean)")
    print("-" * 50)
    
    summary_df = pd.DataFrame({
        "DataType": df.dtypes,
        "NullCount": null_counts,
        "NullPct": (null_counts / total_rows * 100).round(2),
        "UniqueCount": df.nunique()
    })
    return summary_df

def evaluate_classifier_performance(
    model: Any,
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    X_val: Union[pd.DataFrame, np.ndarray],
    y_val: Union[pd.Series, np.ndarray],
    model_name: str = "Estimator"
) -> Dict[str, Any]:
    '''
    Fits an estimator and benchmarks performance, inference speed, and discrimination metrics.
    '''
    t0_fit = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0_fit
    
    t0_pred = time.perf_counter()
    if hasattr(model, "predict_proba"):
        y_val_proba = model.predict_proba(X_val)[:, 1]
    elif hasattr(model, "decision_function"):
        raw_scores = model.decision_function(X_val)
        y_val_proba = 1.0 / (1.0 + np.exp(-raw_scores))
    else:
        y_val_proba = model.predict(X_val)
    val_pred_time = time.perf_counter() - t0_pred
    
    y_val_pred = (y_val_proba >= 0.5).astype(int)
    
    roc_auc = float(roc_auc_score(y_val, y_val_proba))
    pr_auc = float(average_precision_score(y_val, y_val_proba))
    f1 = float(f1_score(y_val, y_val_pred, zero_division=0))
    prec = float(precision_score(y_val, y_val_pred, zero_division=0))
    rec = float(recall_score(y_val, y_val_pred, zero_division=0))
    
    num_features = X_train.shape[1] if hasattr(X_train, "shape") else len(X_train[0])
    
    results = {
        "Model": model_name,
        "Features": num_features,
        "ROC_AUC": round(roc_auc, 4),
        "PR_AUC": round(pr_auc, 4),
        "F1_Score": round(f1, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "Fit_Time_s": round(fit_time, 4),
        "Val_Inference_s": round(val_pred_time, 4)
    }
    return results

print("Diagnostic and Evaluation helpers defined successfully.")
"""))

    # PART 3: The Mathematics and Intuition of Feature Interactions
    cells.append(('markdown', r"""---

## 4. The Mathematics and Intuition of Feature Interactions

### 4.1 Feature Terminology & Taxonomy
Before developing interaction algorithms, we must rigorously define our feature taxonomy:

1. **Original Features ($x_j \in \mathbb{R}^n$):** Raw attributes recorded directly from transactional ingestion pipelines (e.g., `transaction_amount`, `customer_age`).
2. **Transformed Features ($f(x_j)$):** Univariate transformations altering scale or distribution without referencing another column (e.g., $\log(x_j + 1)$, $\sqrt{x_j}$, or standard scaling $\frac{x_j - \mu_j}{\sigma_j}$).
3. **Interaction Features ($g(x_i, x_j)$):** Bivariate or multivariate combinations where the effect of $x_i$ on the response $y$ is modulated by the value of $x_j$. The most fundamental interaction is the multiplicative cross-product:
   $$x_{ij} = x_i \cdot x_j$$
   Other common forms include ratios ($x_i / (x_j + \epsilon)$) and differences ($x_i - x_j$).
4. **Polynomial Features ($x_i^k, x_i^a \cdot x_j^b$ where $a+b \le d$):** High-order expansions capturing curvature and self-interaction (e.g., quadratic terms $x_i^2$) alongside cross-products.
5. **Domain-Driven Features:** Carefully curated interactions derived from business mechanics (e.g., `amount_to_historical_average_ratio = transaction_amount / historical_average_amount`).
6. **Automatically Generated Features:** Algorithmic syntheses created through exhaustive or heuristic searches over a mathematical primitive library (e.g., Deep Feature Synthesis).

---

### 4.2 Mathematical Intuition: The House Price Example

Consider predicting house price ($y$) from two continuous predictors: house size ($x_1$, in sq ft) and neighborhood quality index ($x_2$, score 1 to 10).

#### The Standard Linear Model (Main Effects Only):
$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \epsilon$$

In this additive model, the marginal rate of change of price with respect to house size is constant:
$$\frac{\partial y}{\partial x_1} = \beta_1$$
Regardless of whether neighborhood quality is an impoverished slum ($x_2 = 1$) or a luxury enclave ($x_2 = 10$), an extra square foot always adds exactly $\beta_1$ dollars. In reality, an additional 500 square feet in a premier luxury district is worth vastly more than in a distressed rural area. The true relationship is non-additive.

#### The Interaction Model:
$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 (x_1 \cdot x_2) + \epsilon$$

Now, observe the partial derivative with respect to house size:
$$\frac{\partial y}{\partial x_1} = \beta_1 + \beta_3 x_2$$

The coefficient $\beta_3$ represents the **moderating effect** of neighborhood quality on the value of house size. If $\beta_3 > 0$, higher neighborhood quality compounds the monetary return of additional square footage!

Let us demonstrate this with synthetic data, fit both models, and verify the mathematical divergence.
"""))

    cells.append(('code', r"""# Worked Mathematical Demonstration: Additive vs. Interaction Model

# 1. Generate synthetic housing data with known interaction dynamics
n_houses = 2000
size_sqft = rng.uniform(800, 4500, size=n_houses)
neighborhood_quality = rng.uniform(1.0, 10.0, size=n_houses)

# True Data Generating Process:
# Base price: $50,000
# Main effect size: $60 / sqft
# Main effect quality: $10,000 / point
# Interaction effect: $15 / (sqft * quality_point)
# Additive Gaussian noise: std $15,000
true_beta_0 = 50_000.0
true_beta_1 = 60.0
true_beta_2 = 10_000.0
true_beta_3 = 15.0

noise = rng.normal(0, 15_000, size=n_houses)
price_true = (
    true_beta_0 +
    true_beta_1 * size_sqft +
    true_beta_2 * neighborhood_quality +
    true_beta_3 * (size_sqft * neighborhood_quality) +
    noise
)

df_housing = pd.DataFrame({
    'size_sqft': size_sqft,
    'neighborhood_quality': neighborhood_quality,
    'price': price_true
})

# 2. Fit Additive Model (Linear Regression without interaction)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

X_main = df_housing[['size_sqft', 'neighborhood_quality']]
y = df_housing['price']

reg_additive = LinearRegression().fit(X_main, y)
y_pred_additive = reg_additive.predict(X_main)
r2_additive = r2_score(y, y_pred_additive)
rmse_additive = np.sqrt(mean_squared_error(y, y_pred_additive))

# 3. Fit Interaction Model (Linear Regression with x1 * x2)
df_housing['size_x_quality'] = df_housing['size_sqft'] * df_housing['neighborhood_quality']
X_inter = df_housing[['size_sqft', 'neighborhood_quality', 'size_x_quality']]

reg_inter = LinearRegression().fit(X_inter, y)
y_pred_inter = reg_inter.predict(X_inter)
r2_inter = r2_score(y, y_pred_inter)
rmse_inter = np.sqrt(mean_squared_error(y, y_pred_inter))

print("=" * 70)
print("HOUSING PRICE INTERACTION EXPERIMENT RESULTS")
print("=" * 70)
print(f"Additive Model:    R² = {r2_additive:.4f} | RMSE = ${rmse_additive:,.2f}")
print(f"Interaction Model: R² = {r2_inter:.4f} | RMSE = ${rmse_inter:,.2f}")
print("-" * 70)
print("Fitted Interaction Coefficients vs. Ground Truth:")
print(f"  Intercept  : Fitted = ${reg_inter.intercept_:,.1f} | True = ${true_beta_0:,.1f}")
print(f"  Size       : Fitted = ${reg_inter.coef_[0]:,.2f}  | True = ${true_beta_1:,.2f}")
print(f"  Quality    : Fitted = ${reg_inter.coef_[1]:,.2f}  | True = ${true_beta_2:,.2f}")
print(f"  Interaction: Fitted = ${reg_inter.coef_[2]:,.2f}  | True = ${true_beta_3:,.2f}")
print("=" * 70)
"""))

    cells.append(('markdown', r"""### 4.3 Why Interactions Do Not Automatically Improve Predictions

A pervasive fallacy among junior data practitioners is assuming that *more interactions always yield superior predictive performance*. In practice, the utility of an interaction term is dictated by five critical factors:

1. **The Underlying Data-Generating Process (DGP):** If the true physical or economic mechanism is strictly additive, adding cross-products introduces purely spurious parameters that model sample noise rather than signal.
2. **Noise and Variance Inflation:** In high-noise environments, estimating the additional interaction parameter $\beta_3$ increases model variance ($Var(\hat{y})$) via the Bias-Variance tradeoff. The reduction in bias may be completely dwarfed by the rise in variance.
3. **Sample Size Requirements:** Estimating an interaction requires adequately populating the joint feature space (i.e., observations with high $x_1$ & high $x_2$, high $x_1$ & low $x_2$, etc.). In sparse regions, interaction estimates become highly erratic.
4. **Regularization and Multicollinearity:** The product $x_1 \cdot x_2$ is inherently correlated with both $x_1$ and $x_2$ unless centered. Without proper shrinkage ($L_1$ or $L_2$ regularization), individual coefficient standard errors explode.
5. **Inductive Bias of the Model Family:** While linear models are blind to interactions unless explicitly engineered, deep decision tree ensembles (e.g., XGBoost, LightGBM, Random Forests) can implicitly approximate step-wise interactions through hierarchical sequential splits.

We will now visualize the housing interaction relationship directly.
"""))

    return cells
