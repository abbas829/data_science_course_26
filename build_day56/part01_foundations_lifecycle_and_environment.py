"""
part01_foundations_lifecycle_and_environment.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 1: Learning Objectives, Curriculum Info, Prerequisites, System Requirements
- Part 2: Environment Setup, Reproducibility, Core Utilities, Memory Profiling
- Part 3: Complete 16-Step Feature Engineering Lifecycle & Visual Workflow Diagram
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 1: Title, Curriculum, Learning Objectives
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Week 8 — Day 56: Feature Selection and the Complete Feature Engineering Capstone

---

## Curriculum Metadata & Course Overview
* **Curriculum:** 365 Days of Data Science & Machine Learning Mastery
* **Week:** 8 — Feature Engineering & Feature Selection
* **Day:** 56 — Feature Selection and the Complete Feature Engineering Capstone
* **Author / Instructors:** Senior Data Scientist, ML Engineer & Feature Engineering Specialist
* **Target Audience:** Intermediate to Advanced Data Scientists, Machine Learning Engineers
* **Estimated Study Time:** 8–10 hours (In-depth theoretical study, interactive execution, debugging labs, case studies)
* **Hardware & Runtime Requirements:** Python 3.10+, 16 GB RAM recommended, standard CPU (no GPU or external cloud dependencies required)

---

## Executive Summary: Consolidating Week 8
Over the past six intensive days of Week 8, we explored individual facets of feature engineering:
1. **Day 50:** Feature Engineering Fundamentals & Feature Creation (domain signals, transformations)
2. **Day 51:** Advanced Numerical Feature Engineering (scaling, power transforms, binning, clipping)
3. **Day 52:** Advanced Categorical Feature Engineering (frequency, target encoding, rare pooling, high cardinality)
4. **Day 53:** Advanced Time-Based & Temporal Feature Engineering (cyclical encodings, lags, lead windows, time deltas)
5. **Day 54:** Advanced Aggregation, Group-Based & Entity-Level Feature Engineering (customer summaries, rolling windows)
6. **Day 55:** Interaction, Polynomial & Automated Feature Engineering (pairwise crosses, ratios, search-space pruning)

Feature creation is an **expansionary** process that can easily inflate a dataset from 20 raw attributes to hundreds or thousands of candidate features. However, an uncontrolled feature explosion introduces severe risks:
* **The Curse of Dimensionality:** Data sparsity increases exponentially, making distance metrics and density estimates unreliable.
* **Overfitting & Noise Amplification:** Models learn spurious correlations that fail to generalize to future data.
* **Multicollinearity & Instability:** Collinear predictors destabilize coefficient estimation and feature attributions.
* **Operational Overhead:** Increased inference latency, inflated memory footprint, higher maintenance cost, and heightened susceptibility to data drift.

**Day 56 provides the disciplined, contractive counterpart to feature creation: Feature Selection and End-to-End Pipeline Packaging.** Today, you will master the art of pruning redundant, irrelevant, noisy, and leaky features, validating feature stability over time, and delivering a production-grade, leakage-safe machine learning workflow.

---

## Detailed Learning Objectives
By completing this hands-on capstone notebook, you will be able to:
1. **Master the Complete Feature Engineering Lifecycle:** Systematically navigate all 16 stages from problem definition to post-deployment monitoring.
2. **Distinguish Feature Generation vs. Preprocessing vs. Feature Selection:** Architect modular pipelines where each component executes in strict chronological and causal order.
3. **Detect & Eliminate Data Leakage:** Identify subtle leakage vectors including target proxies, post-event aggregates, future rolling windows, and cross-validation contamination.
4. **Execute Filter Methods:** Implement variance filtering, Pearson/Spearman correlation pruning, ANOVA F-tests, Chi-Square analysis, and Mutual Information with mathematical rigor.
5. **Execute Wrapper Methods:** Apply Recursive Feature Elimination (RFE), Cross-Validated RFE (RFECV), and Sequential Feature Selection (SFS) on controlled, representative data subsets.
6. **Master Embedded Feature Selection:** Leverage $L_1$ Lasso regularization, $L_2$ Ridge shrinkage, Elastic Net grouping, Random Forest Mean Decrease in Impurity (MDI), and Permutation Feature Importance.
7. **Handle Multicollinearity:** Compute and interpret the Variance Inflation Factor (VIF), condition numbers, and evaluate regularized alternatives to aggressive feature dropping.
8. **Build Mixed-Data Transformation Pipelines:** Combine `ColumnTransformer`, `Pipeline`, median/modal imputers, robust scalers, and `OneHotEncoder(handle_unknown='ignore')` with full feature-name tracking.
9. **Implement a 6-Stage Selection Funnel:** Funnel high-dimensional candidate feature spaces through domain screening, data quality checks, redundancy pruning, statistical tests, model-based selection, and ablation.
10. **Evaluate Imbalanced Classifiers Rigorously:** Explain why Precision-Recall AUC (Average Precision) is essential for fraud detection, avoiding misleading ROC-AUC interpretations.
11. **Optimize Decision Thresholds for Business Value:** Translate probability estimates into actionable decisions using empirical cost functions balancing False Positives vs. False Negatives.
12. **Assess Temporal Feature Stability:** Calculate the Population Stability Index (PSI) with safe binning and monitor distribution drift across sequential time windows.
13. **Persist & Serve Complete Workflows:** Serialize the fitted end-to-end pipeline using `joblib`, reload it in an isolated scope, and serve predictions on raw, unseen transactions.
14. **Diagnose & Debug Leakage:** Solve 20 complex real-world debugging scenarios, master 50 practice exercises, 10 advanced challenges, and analyze 5 industry case studies.
"""))

    # -------------------------------------------------------------------------
    # PART 2: Environment Setup
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 2: Environment Setup, Reproducibility & Foundation Utilities

A rigorous feature-selection study requires uncompromising reproducibility. If cross-validation folds, feature shuffling, or random noise generation vary across runs, empirical comparisons between feature sets become meaningless.

We initialize:
1. `GLOBAL_SEED = 42` and `rng = np.random.default_rng(42)`
2. Standard scientific libraries: NumPy, Pandas, Matplotlib, SciPy, Scikit-learn, and Joblib
3. Reusable evaluation metrics, memory auditing, and data integrity tools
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
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    SelectPercentile,
    f_classif,
    chi2,
    mutual_info_classif,
    RFE,
    RFECV,
    SequentialFeatureSelector,
    SelectFromModel
)
from sklearn.linear_model import LogisticRegression, ElasticNet
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib

# Initialize global reproducibility
GLOBAL_SEED: int = 42
rng = np.random.default_rng(GLOBAL_SEED)

print("=" * 70)
print("WEEK 8 DAY 56: CAPSTONE ENVIRONMENT INITIALIZED")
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

    cells.append(("markdown", """### Reusable Evaluation and Memory Inspection Utilities
Before engineering complex models, we define production-ready auditing functions:
* `evaluate_classification`: Calculates ROC-AUC, Average Precision (PR-AUC), Precision, Recall, F1-Score, Brier Score, and Confusion Matrix.
* `memory_usage_report`: Analyzes DataFrame memory consumption per column.
* `check_data_integrity`: Scans DataFrames for missing values, infinite values, and data type inconsistencies.
"""))

    cells.append(("code", """# Reusable Evaluation and Memory Profiling Utilities

def evaluate_classification(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    y_proba: Union[np.ndarray, pd.Series],
    model_name: str = "Estimator"
) -> Dict[str, Any]:
    \"\"\"
    Computes a comprehensive suite of classification metrics for binary problems.
    Particularly emphasizes Average Precision (PR-AUC) for imbalanced targets.
    \"\"\"
    y_true_arr = np.asarray(y_true).ravel()
    y_pred_arr = np.asarray(y_pred).ravel()
    y_proba_arr = np.asarray(y_proba).ravel()
    
    roc_auc = float(roc_auc_score(y_true_arr, y_proba_arr))
    avg_precision = float(average_precision_score(y_true_arr, y_proba_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    brier = float(brier_score_loss(y_true_arr, y_proba_arr))
    cm = confusion_matrix(y_true_arr, y_pred_arr)
    
    return {
        "model_name": model_name,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(avg_precision, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "brier_score": round(brier, 4),
        "confusion_matrix": cm,
        "true_negatives": int(cm[0, 0]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_positives": int(cm[1, 1])
    }

def print_evaluation_summary(metrics: Dict[str, Any]) -> None:
    \"\"\"Prints formatted classification metrics.\"\"\"
    print(f"--- Evaluation Summary: {metrics['model_name']} ---")
    print(f"  ROC-AUC Score          : {metrics['roc_auc']:.4f}")
    print(f"  Average Precision (PR) : {metrics['pr_auc']:.4f}")
    print(f"  Precision              : {metrics['precision']:.4f}")
    print(f"  Recall                 : {metrics['recall']:.4f}")
    print(f"  F1-Score               : {metrics['f1']:.4f}")
    print(f"  Brier Calibration Score: {metrics['brier_score']:.4f}")
    print(f"  Confusion Matrix       : [TN={metrics['true_negatives']}, FP={metrics['false_positives']}]")
    print(f"                           [FN={metrics['false_negatives']}, TP={metrics['true_positives']}]")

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
    \"\"\"Checks for missing values, infinite values, and data types.\"\"\"
    summary = []
    total_rows = len(df)
    for col in df.columns:
        series = df[col]
        n_missing = int(series.isna().sum())
        pct_missing = round(100.0 * n_missing / total_rows, 2)
        n_inf = int(np.isinf(series).sum()) if pd.api.types.is_numeric_dtype(series) else 0
        n_unique = int(series.nunique())
        summary.append({
            "feature": col,
            "dtype": str(series.dtype),
            "missing_count": n_missing,
            "missing_pct": pct_missing,
            "inf_count": n_inf,
            "unique_values": n_unique
        })
    return pd.DataFrame(summary)

print("Utility functions defined successfully.")
"""))

    # -------------------------------------------------------------------------
    # PART 3: The 16-Step Feature Engineering Lifecycle
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 3: The Complete Feature Engineering Lifecycle

Building production-grade machine learning models requires adhering to a structured 16-step lifecycle. Feature engineering is not a collection of disconnected ad-hoc transformations; it is a systematic pipeline with strict temporal, statistical, and operational boundaries.

### The 16-Step Production Architecture
1. **Define the Prediction Problem and Target:** Specify the exact operational question, unit of observation, target definition ($y \in \{0, 1\}$), and business objective.
2. **Identify Point-in-Time Predictor Availability:** For every candidate input, establish the exact timestamp at which it becomes accessible in production systems. Enforce that features known only after the event (post-settlement dispute tags, future chargeback notices) are strictly barred.
3. **Partition Data Chronologically:** Split observations into temporal blocks (Train $\to$ Validation $\to$ Test). For transaction fraud, random shuffling leaks temporal macro-trends and future customer behaviors into past predictions.
4. **Inspect and Validate Raw Features:** Audit schemas, missingness distributions, extreme outliers, cardinality, and constant columns.
5. **Create Domain-Driven Numerical Features:** Construct ratios, log transforms, normalized deviations, and velocity measurements based on physical/financial domain intuition.
6. **Engineer Categorical Features:** Apply frequency encoding, target encoding with out-of-fold regularization, rare-category pooling, and handle unknown categories.
7. **Construct Temporal and Cyclical Features:** Extract hour-of-day, day-of-week, weekend flags, elapsed time deltas, and sine/cosine cyclical harmonic transformations.
8. **Build Historical Entity-Level Aggregates:** Compute point-in-time correct customer and merchant profiles (e.g., cumulative transaction count, trailing mean amount) using historical records prior to the transaction timestamp.
9. **Create Selected Interactions and Polynomial Terms:** Generate bounded pairwise interactions ($X_i \cdot X_j, X_i / (X_j + \epsilon)$) and controlled non-linear terms.
10. **Apply Appropriate Preprocessing:** Impute missing values (median for continuous, modal/constant for categorical) and apply robust scaling to numerical predictors.
11. **Select and Prune Features:** Funnel candidate features through multi-stage selection: variance thresholding, collinearity pruning, statistical ranking, and model-based embedded selection.
12. **Tune Models Using Valid Cross-Validation:** Optimize hyperparameters using temporal cross-validation (`TimeSeriesSplit` or rolling out-of-time splits) strictly on training data.
13. **Evaluate on Validation Data:** Test alternative feature subsets and model architectures against a frozen out-of-time validation set.
14. **Evaluate the Final Model on Untouched Test Data:** Once the feature set, model architecture, and decision threshold are finalized, execute a single unbiased evaluation on the holdout test set.
15. **Package the Full End-to-End Pipeline:** Encapsulate all transformations, feature selection masks, and model weights into an atomic, reproducible scikit-learn `Pipeline`.
16. **Monitor Feature Quality and Drift Post-Deployment:** Track Population Stability Index (PSI), missingness drift, and prediction score distributions in production inference streams.

---

### Key Distinctions in the Workflow
| Concept | Primary Purpose | Timing | Input / Output |
| :--- | :--- | :--- | :--- |
| **Feature Generation** | Expand the representation space with non-linearities, domain signals, and entity aggregates | Pre-selection stage | Raw data $\to$ Candidate matrix ($p$ columns $\to M \gg p$ columns) |
| **Preprocessing** | Normalize scales, encode categories, and handle missing values for mathematical compatibility | Inside pipeline | Heterogeneous matrix $\to$ Clean numerical matrix |
| **Feature Selection** | Prune redundant, irrelevant, noisy, and unstable columns to find the optimal subset | Inside pipeline | High-dimensional matrix ($M$ cols $\to K < M$ cols) |
| **Model Training** | Fit functional parameters (weights, decision tree splits) | Inside pipeline | Selected feature matrix $\to$ Predictive function $f(X)$ |
| **Model Evaluation** | Estimate generalization performance on out-of-time distributions | Post-training | Holdout validation/test sets $\to$ Business & statistical metrics |

---

### Visual Workflow Diagram
Below, we render a clean architectural flowchart of this 16-step production lifecycle.
"""))

    cells.append(("code", """# Matplotlib Visual Workflow of the 16-Step Feature Engineering Lifecycle
fig, ax = plt.subplots(figsize=(12, 10))

steps = [
    "1. Define Problem & Target",
    "2. Point-in-Time Predictor Timeline",
    "3. Chronological Train / Val / Test Split",
    "4. Inspect & Validate Raw Features",
    "5. Domain Numerical Engineering",
    "6. Categorical Transformations",
    "7. Temporal & Cyclical Features",
    "8. Historical Entity Aggregates",
    "9. Controlled Interactions & Powers",
    "10. Pipeline Preprocessing (Impute/Scale)",
    "11. Staged Feature Selection Funnel",
    "12. Model Tuning (Temporal CV)",
    "13. Validation Set Evaluation",
    "14. Final Untouched Test Set Evaluation",
    "15. Atomic Pipeline Packaging (Joblib)",
    "16. Production Monitoring & PSI Drift"
]

y_pos = np.arange(len(steps))
widths = [0.85] * len(steps)

ax.barh(y_pos, widths, align='center', height=0.6)
ax.set_yticks(y_pos)
ax.set_yticklabels(steps)
ax.invert_yaxis()
ax.set_xlim(0, 1.2)
ax.set_xlabel("Lifecycle Execution Flow (Upstream to Downstream)")
ax.set_title("End-to-End Feature Engineering & Selection Architecture")
ax.grid(axis='x', linestyle='--', alpha=0.5)

# Annotate milestones
ax.text(0.9, 2.0, "[DATA CONTRACT]", verticalalignment='center', fontweight='bold')
ax.text(0.9, 8.0, "[FEATURE EXPANSION]", verticalalignment='center', fontweight='bold')
ax.text(0.9, 10.0, "[SELECTION FUNNEL]", verticalalignment='center', fontweight='bold')
ax.text(0.9, 13.0, "[OUT-OF-TIME TEST]", verticalalignment='center', fontweight='bold')
ax.text(0.9, 15.0, "[SERVING & MONITORING]", verticalalignment='center', fontweight='bold')

plt.tight_layout()
plt.show()
"""))

    return cells
