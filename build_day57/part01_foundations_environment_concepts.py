"""
part01_foundations_environment_concepts.py
Week 9 Day 57: Feature Engineering: Feature Creation, Transformation, and Practical Implementation
Covers:
- Learning Objectives & Curriculum Information
- Part 1: Environment Setup, Reproducibility, Display & Memory Inspection Utilities
- Part 2: Introduction to Feature Engineering, Concepts, Taxonomy, Linearization Example
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # Curriculum Header & Learning Objectives
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Week 9 — Day 57: Feature Engineering Fundamentals and Practical Implementation

---

## Curriculum Metadata & Course Overview
* **Curriculum:** 365 Days of Data Science & Machine Learning Mastery
* **Week:** 9 — Feature Engineering, Representation Learning & Machine Learning Workflows
* **Day:** 57 — Feature Engineering: Feature Creation, Transformation, and Practical Implementation
* **Author / Instructors:** Senior Data Scientist, ML Engineer, Statistician & Python Specialist
* **Target Audience:** Intermediate to Advanced Data Scientists, Machine Learning Engineers
* **Estimated Study Time:** 8–10 hours (In-depth theoretical study, interactive execution, debugging labs, Kaggle capstone)
* **Hardware & Runtime Requirements:** Python 3.10+, 16 GB RAM recommended, standard CPU (no GPU or external cloud dependencies required)

---

## Executive Summary: Entering Week 9
In **Week 8 (Days 50–56)**, we explored the complete lifecycle of feature creation, advanced transformations, high-dimensional entity aggregations, and the mathematical mechanics of feature selection and leakage elimination.

Now, in **Week 9: Feature Engineering, Representation Learning & Machine Learning Workflows**, we take these concepts to an operational, end-to-end engineering standard. **Day 57** serves as the foundational cornerstone for Week 9: establishing how to systematically take raw, messy, heterogeneous tabular data—comprising skewed continuous measurements, nominal and ordinal categories, temporal logs, and unstructured text descriptions—and engineer an expressive, leak-free feature matrix optimized for predictive models.

Feature engineering is fundamentally the process of **injecting domain knowledge and inductive bias into the data representation**. While sophisticated algorithms (deep neural networks, gradient-boosted trees) can discover complex patterns, structuring inputs so that the underlying mathematical relationships are as explicit, linear, and unentangled as possible dramatically accelerates convergence, improves sample efficiency, reduces overfitting, and boosts real-world generalization.

---

## Detailed Learning Objectives
By completing this hands-on notebook, you will be able to:
1. **Explain the Purpose and Mechanics of Feature Engineering:** Articulate why raw data underperforms and how domain-driven representation learning enhances model hypothesis spaces.
2. **Identify Informative Predictors from Raw Columns:** Systematically audit raw attributes to differentiate predictive signals from noisy, redundant, and identifier columns.
3. **Create Meaningful Numerical and Domain-Specific Features:** Engineer ratios, differences, relative deviations, counts, binary thresholds, and composite indices with safe division guards.
4. **Apply Mathematical Distribution Transformations:** Implement logarithmic, `log1p`, square root, reciprocal, polynomial, and quantile transformations to stabilize variance and normalize heavy-tailed distributions.
5. **Generate Polynomial and Interaction Features:** Expand feature spaces mathematically using `PolynomialFeatures` and domain crosses while mitigating combinatorial explosion.
6. **Perform Numerical Binning and Discretization:** Apply equal-width, equal-frequency, quantile, and domain-defined discretizations, understanding the trade-offs between non-linear capture and information loss.
7. **Encode Categorical Variables Appropriately:** Implement One-Hot Encoding with unseen-category handling, Ordinal Encoding, Frequency Encoding, Rare-Category Pooling, and out-of-fold regularized Target Encoding.
8. **Extract Rich Temporal and Cyclical Signals:** Decompose datetime timestamps into calendar attributes, elapsed durations, and continuous cyclical harmonic pairs ($\sin / \cos$).
9. **Engineer Practical Text Features:** Extract lexical statistics (word counts, character lengths, keyword flags) and vector representations (CountVectorizer, TF-IDF) without vocabulary leakage.
10. **Construct Group-Level and Entity Aggregations:** Calculate hierarchical neighborhood and category statistics (means, medians, counts) and point-in-time relative deviations.
11. **Evaluate Feature Quality and Prune Redundancies:** Execute variance filtering, collinearity screening ($|r| > 0.85$), mutual information ranking, and model-based importance inspections.
12. **Prevent Data Leakage Across All Operations:** Enforce strict point-in-time causality, partition data prior to fitting transformations, and encapsulate all learned parameters inside Scikit-Learn pipelines.
13. **Architect Reusable Custom Transformers:** Build Scikit-Learn compatible classes inheriting from `BaseEstimator` and `TransformerMixin` for production inference serving.
14. **Benchmark Models Before and After Engineering:** Rigorously evaluate regression performance (MAE, RMSE, $R^2$) across linear and tree ensemble model families on identical partitions.
15. **Deliver a Complete Kaggle-Style End-to-End Pipeline:** Execute a 20-step capstone project predicting residential house prices, serialize the fitted workflow via `joblib`, and serve real-time predictions on unseen properties.
"""))

    # -------------------------------------------------------------------------
    # PART 1: Environment Setup
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 1: Environment Setup, Reproducibility & Foundation Utilities

Reproducibility is the bedrock of trustworthy feature engineering. If train/test partitions, random noise generators, or cross-validation splits fluctuate between runs, differences in model performance cannot be reliably attributed to feature engineering.

We initialize:
1. Global random seeds: `rng = np.random.default_rng(42)` and `GLOBAL_SEED = 42`.
2. Core scientific libraries: NumPy, Pandas, Matplotlib, SciPy, Scikit-learn, and Joblib.
3. Display utilities, memory inspection functions, and missing-value diagnostics.
4. Strict Matplotlib visualization standards: each chart rendered in its own standalone figure, without subplots or non-standard styling hacks.
"""))

    cells.append(("code", """# Environment Setup and Version Verification
import sys
import os
import io
import time
import math
import json
import warnings
from typing import List, Dict, Tuple, Optional, Union, Any

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    QuantileTransformer,
    PolynomialFeatures,
    OneHotEncoder,
    OrdinalEncoder,
    KBinsDiscretizer
)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_regression,
    mutual_info_regression
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib

# Initialize global reproducibility
GLOBAL_SEED: int = 42
rng = np.random.default_rng(GLOBAL_SEED)

print("=" * 70)
print("WEEK 9 DAY 57: FEATURE ENGINEERING ENVIRONMENT INITIALIZED")
print("=" * 70)
print(f"Python Version       : {sys.version.split()[0]}")
print(f"NumPy Version        : {np.__version__}")
print(f"Pandas Version       : {pd.__version__}")
print(f"SciPy Version        : {scipy.__version__}")
print(f"Scikit-Learn Version : {sklearn.__version__}")
print(f"Matplotlib Version   : {matplotlib.__version__}")
print(f"Joblib Version       : {joblib.__version__}")
print(f"Global Random Seed   : {GLOBAL_SEED}")
print("=" * 70)
"""))

    cells.append(("markdown", """### Reusable Display, Memory Profiling & Quality Utilities
Below, we define production-grade helper functions:
* `evaluate_regression`: Computes Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Coefficient of Determination ($R^2$).
* `memory_usage_report`: Analyzes DataFrame memory footprint per column in megabytes.
* `check_data_integrity`: Scans tables for missing values, infinite values, and data type distributions.
* `safe_divide`: Computes element-wise division with denominator regularization to prevent division-by-zero crashes.
"""))

    cells.append(("code", """# Reusable Evaluation, Profiling, and Safe Math Utilities

def evaluate_regression(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    model_name: str = "Estimator"
) -> Dict[str, Any]:
    \"\"\"
    Computes standard regression evaluation metrics: MAE, RMSE, and R2 score.
    \"\"\"
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p))
    
    return {
        "model_name": model_name,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2_score": round(r2, 4)
    }

def print_regression_summary(metrics: Dict[str, Any]) -> None:
    \"\"\"Prints formatted regression metrics.\"\"\"
    print(f"--- Evaluation Summary: {metrics['model_name']} ---")
    print(f"  Mean Absolute Error (MAE)  : ${metrics['mae']:,.2f}")
    print(f"  Root Mean Squared Error    : ${metrics['rmse']:,.2f}")
    print(f"  R^2 Score (Explained Var)  : {metrics['r2_score']:.4f}")

def memory_usage_report(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Returns DataFrame detailing memory consumption per column in megabytes.\"\"\"
    mem = df.memory_usage(deep=True)
    report = pd.DataFrame({
        "column": mem.index,
        "memory_bytes": mem.values,
        "memory_mb": (mem.values / (1024 ** 2)).round(3)
    }).sort_values("memory_mb", ascending=False).reset_index(drop=True)
    return report

def check_data_integrity(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Audits missing values, infinite values, cardinality, and data types.\"\"\"
    summary = []
    n_rows = len(df)
    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        pct_missing = round(100.0 * n_missing / n_rows, 2)
        n_inf = int(np.isinf(s).sum()) if pd.api.types.is_numeric_dtype(s) else 0
        n_unique = int(s.nunique(dropna=True))
        summary.append({
            "column": col,
            "dtype": str(s.dtype),
            "missing_count": n_missing,
            "missing_pct": pct_missing,
            "inf_count": n_inf,
            "unique_values": n_unique
        })
    return pd.DataFrame(summary)

def safe_divide(
    numerator: Union[pd.Series, np.ndarray],
    denominator: Union[pd.Series, np.ndarray],
    epsilon: float = 1e-5,
    default_fill: float = 0.0
) -> np.ndarray:
    \"\"\"
    Performs element-wise division with denominator regularization to avoid division by zero.
    Replaces remaining invalid values with default_fill.
    \"\"\"
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    
    # Regularize denominator
    safe_den = np.where(np.abs(den) < epsilon, epsilon * np.sign(den + 1e-12), den)
    result = num / safe_den
    
    # Clean infinities or NaNs
    result = np.where(np.isnan(result) | np.isinf(result), default_fill, result)
    return result

print("Foundation utilities compiled successfully.")
"""))

    # -------------------------------------------------------------------------
    # PART 2: Introduction to Feature Engineering
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 2: Introduction to Feature Engineering

In modern applied machine learning, the choice and quality of feature representations typically exert a larger impact on final performance than model selection or hyperparameter tuning.

### What is a Feature?
A **feature** is an individual measurable property, characteristic, or attribute of a phenomenon being observed. Mathematically, each observation is represented as a feature vector $\mathbf{x} = [x_1, x_2, \dots, x_p]^T \in \mathbb{R}^p$.

### What is Feature Engineering?
**Feature Engineering** is the disciplined process of using domain knowledge, mathematical transformations, and statistical principles to extract, construct, and refine informative predictors from raw data representations. Its goal is to make the structural patterns in the data more transparent and accessible to learning algorithms.

---

### The Four Tiers of Feature Representation
1. **Raw Features:** Attributes directly collected from source systems (e.g., `house_size = 2400`, `sale_date = "2024-05-12"`, `condition = "Good"`). Often contain noise, missing values, non-linear relationships, and irregular scales.
2. **Transformed Features:** Monotonic mathematical mappings of raw variables (e.g., $\ln(\text{house\_size})$, standard scaling $z = \frac{x - \mu}{\sigma}$). Stabilizes variance, symmetrizes distributions, and aligns scales.
3. **Engineered Features:** Newly constructed variables combining domain logic across multiple columns (e.g., $\text{living\_to\_lot\_ratio} = \frac{\text{house\_size}}{\text{lot\_size}}$, $\text{property\_age} = \text{sale\_year} - \text{build\_year}$).
4. **Selected Features:** The curated, non-redundant subset of features retained after multi-stage screening (variance filtering, correlation pruning, embedded importance) to prevent overfitting.

---

### The Complete Feature-Engineering Workflow
```
Raw Data
   │
   ▼
1. Data Inspection & Schema Audit (Data types, missingness, cardinality, outliers)
   │
   ▼
2. Train / Test Partitioning (CRITICAL: Split data before fitting any transformation!)
   │
   ▼
3. Feature Creation (Ratios, differences, counts, domain indicators, text metrics)
   │
   ▼
4. Numerical Transformations (Logarithm, power transforms, robust scaling)
   │
   ▼
5. Categorical & Temporal Encoding (One-hot, frequency, cyclical sine/cosine)
   │
   ▼
6. Group-Level & Aggregation Features (Neighborhood summaries, relative deviations)
   │
   ▼
7. Feature Quality & Selection (Variance thresholds, collinearity pruning, mutual info)
   │
   ▼
8. Model Training & Evaluation (Cross-validation, holdout benchmarking, ablation)
```

---

### Conceptual Proof: How Transformations Linearize Relationships
To understand why feature engineering works, consider a physical or financial relationship where the true target $y$ depends non-linearly on two predictors:
$$y = x_1 \cdot x_2^2 + \epsilon$$

If a standard Ordinary Least Squares (OLS) Linear Regression model is fitted on the raw features $[x_1, x_2]$, it can only learn a hyper-plane $y \approx w_1 x_1 + w_2 x_2 + b$. It fails completely because the true surface is non-linear and multiplicative.

However, if we engineer the explicit interaction term $z = x_1 \cdot x_2^2$, the relationship between $z$ and $y$ becomes perfectly linear: $y = 1.0 \cdot z + \epsilon$. The linear model now achieves near $100\%$ explained variance!

Below is an executable demonstration illustrating this principle.
"""))

    cells.append(("code", """# Small Worked Example: Linearizing a Multiplicative Non-Linear Relationship
# Generate 1,000 synthetic observations
n_toy = 1000
x1_toy = rng.uniform(1.0, 10.0, size=n_toy)
x2_toy = rng.uniform(1.0, 5.0, size=n_toy)

# True physical generative process: y = x1 * (x2^2) + noise
y_toy = x1_toy * (x2_toy ** 2) + rng.normal(0, 5.0, size=n_toy)

# 1. Model A: Linear Regression on Raw Features [x1, x2]
X_raw_toy = np.column_stack([x1_toy, x2_toy])
lr_raw = LinearRegression()
lr_raw.fit(X_raw_toy, y_toy)
r2_raw = lr_raw.score(X_raw_toy, y_toy)

# 2. Model B: Linear Regression with Engineered Interaction Feature z = x1 * (x2^2)
z_engineered = x1_toy * (x2_toy ** 2)
X_eng_toy = np.column_stack([x1_toy, x2_toy, z_engineered])
lr_eng = LinearRegression()
lr_eng.fit(X_eng_toy, y_toy)
r2_eng = lr_eng.score(X_eng_toy, y_toy)

print("--- The Power of Representation: Linearization Proof ---")
print(f"Model A (Raw Features [x1, x2])                   R^2 : {r2_raw:.4f}")
print(f"Model B (Engineered Feature [x1, x2, x1 * x2^2])   R^2 : {r2_eng:.4f}")
print(f"Performance Gain                                        : +{(r2_eng - r2_raw)*100:.2f}% explained variance")
"""))

    cells.append(("markdown", """### When Feature Engineering is Essential vs. When It Can Harm
* **Essential for Tabular Data:** Tabular business data (financial transactions, real estate pricing, customer churn) lacks the spatial or temporal translation invariance found in images or audio. Gradient-boosted trees and linear models rely heavily on engineered domain ratios, aggregations, and interactions to capture business reality.
* **When More Features Reduce Generalization:**
  * **The Curse of Dimensionality:** As feature count $p$ grows relative to sample size $N$, data sparsity increases exponentially, causing models to fit spurious noise.
  * **Multicollinearity:** Highly correlated engineered variants inflate parameter variance and destabilize linear models.
  * **Inference Overhead:** Every added feature increases memory footprint, serialization size, and production API latency.
"""))

    return cells
