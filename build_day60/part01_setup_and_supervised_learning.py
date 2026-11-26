"""
part01_setup_and_supervised_learning.py
Chapter 1: Environment Setup and Reproducibility
Chapter 2: What Is Supervised Machine Learning?
"""

def get_cells():
    cells = []
    
    # Title & Introduction
    cells.append(("markdown", r"""# Week 9 Day 60 — Supervised Machine Learning: From Data to Predictive Models

---

## Executive Summary & Educational Mission

Welcome to **Day 60** of the Data Science and Machine Learning curriculum.

Throughout Weeks 1 through 8 and the initial days of Week 9, you mastered the mathematical and empirical foundations of data processing:
* Vectorized numerical computing with **NumPy**
* Tabular manipulation, aggregations, and data wrangling with **Pandas**
* Statistical distributions, hypothesis testing, and probability theory
* Exploratory data analysis (EDA) and publication-quality visualization with **Matplotlib**
* Feature engineering, scaling transformations, encoding schemes, and feature selection (Days 57–58)
* Leakage-safe machine learning pipelines, mixed-type transformers, and cross-validation strategies (Day 59)

**Today marks the critical turning point in your journey:** We transition from *preparing* data to *learning* from data. Today, we demystify how algorithms extract predictive patterns, how parameters are learned, how baselines are established, how errors are quantified, and how models are chosen and validated.

---

## Master Curriculum Roadmap (Chapters 1 – 21)

| Chapter | Title | Focus & Key Deliverables |
| :--- | :--- | :--- |
| **Ch 01** | **Environment Setup & Reproducibility** | Library imports, `rng` setup, PRNG determinism vs hardware variance, evaluation utilities |
| **Ch 02** | **What Is Supervised Machine Learning?** | First principles, $\hat{y} = f_\theta(X)$, parameters vs hyperparameters, regression vs classification |
| **Ch 03** | **Build Synthetic Datasets** | Dataset A (House Prices, $N=2,000$) & Dataset B (Customer Churn, $N=3,000$), audits & visualizations |
| **Ch 04** | **The Machine Learning Workflow** | 12-step end-to-end lifecycle, problem formulation, data leakage prevention review |
| **Ch 05** | **Training, Validation, & Test Data** | Triple-partition splitting, stratification, partition sizing assertions, test set freezing |
| **Ch 06** | **Establish a Baseline Model** | `DummyRegressor` & `DummyClassifier`, heuristic benchmarks, baseline acceptance criteria |
| **Ch 07** | **Regression Fundamentals** | `LinearRegression`, OLS loss, MAE, MSE, RMSE, $R^2$, residual diagnostic visualizations |
| **Ch 08** | **Classification Fundamentals** | `LogisticRegression`, sigmoid function, confusion matrix, precision, recall, F1, ROC-AUC, thresholding |
| **Ch 09** | **Compare Models** | Linear vs Tree vs Forest across regression and classification tasks, empirical performance tables |
| **Ch 10** | **Underfitting and Overfitting** | Bias-variance trade-off, synthetic 1D sine experiment, tree depth complexity curves |
| **Ch 11** | **Cross-Validation & Reliable Comparison** | `KFold`, `StratifiedKFold`, `cross_validate`, fold score variance, fold-isolated preprocessing |
| **Ch 12** | **Introduction to Regularization** | OLS vs Ridge ($L_2$) vs Lasso ($L_1$), coefficient shrinkage, sparsity, scaling prerequisite |
| **Ch 13** | **Feature Scaling & Model Sensitivity** | Empirical scale sensitivity in linear/regularized models vs scale invariance in decision trees |
| **Ch 14** | **Hyperparameters & Basic Tuning** | Parameters vs hyperparameters, `GridSearchCV`, validation-guided search, avoiding test leakage |
| **Ch 15** | **Error Analysis & Model Diagnostics** | Residual outlier auditing, false positive/negative analysis, error breakdown tables |
| **Ch 16** | **Complete Regression Mini-Project** | 16-step end-to-end House Price prediction system with serialization and verification |
| **Ch 17** | **Complete Classification Mini-Project** | 16-step end-to-end Customer Churn prediction system with probability calibration & reload |
| **Ch 18** | **Reusable Machine-Learning Utilities** | Production-ready evaluation functions, comparison tables, persistence helpers, unit tests |
| **Ch 19** | **Common Beginner Mistakes** | 20 real-world modeling mistakes diagnosed with bad examples and professional solutions |
| **Ch 20** | **Practice Exercises & Assessment** | 50 exercises (4 levels) + solutions, 10 challenges, 40 interview Q&As, 20-question mastery exam |
| **Ch 21** | **Final Reference Guide & Day 61 Preview** | Reference tables, production workflow template, 10 golden rules, preview of Week 10 Day 61 |

---
"""))

    # Chapter 1 Markdown
    cells.append(("markdown", r"""# Chapter 1: Environment Setup and Reproducibility

## 1. Concept and Definition
**Reproducibility** in machine learning is the requirement that an experimental analysis or model training run produces numerically consistent, verifiable artifacts across executions. 

Machine learning algorithms involve several sources of stochasticity:
1. **Pseudo-Random Number Generators (PRNGs):** Shuffling data during train/test splits, bootstrapping observations in Random Forests, initializing weights, and randomly sampling feature subsets.
2. **Algorithmic Stochasticity:** Optimization algorithms such as Stochastic Gradient Descent (SGD) that process random mini-batches of observations.
3. **Hardware and Software Runtime Variance:** Non-deterministic floating-point summation order in multi-threaded BLAS/LAPACK operations, AVX/SIMD vectorization differences, and software version disparities.

## 2. Why the Concept Matters
Without reproducible pipelines, machine learning engineering degenerates into guesswork:
* You cannot reliably tell if an observed 2% performance improvement was caused by feature engineering or by a lucky train/validation split.
* Production deployments cannot be debugged because edge-case errors cannot be faithfully reconstructed.
* Regulatory compliance and scientific auditing require exact traceability from raw training data to deployed weights.

## 3. Intuition Using a Practical Example
Imagine baking a cake. If the oven temperature drifts randomly by 30°C every time you bake, you cannot determine whether changing the amount of sugar improved the flavor. Fixing random seeds is the equivalent of calibrating your oven: it ensures that differences in the final outcome reflect deliberate changes to your ingredients and recipe, not uncontrollable environmental fluctuations.

## 4. Mathematical Explanation: Determinism vs. Reproducibility vs. Generalization
Let a learning algorithm be a mapping:
$$\mathcal{A}: \mathcal{D}_{\text{train}} \times \mathcal{S} \to f_\theta$$
where $\mathcal{D}_{\text{train}}$ is the training dataset and $\mathcal{S}$ is the internal PRNG state.

* **Determinism:** If $\mathcal{S}$ is fixed, $\mathcal{A}(\mathcal{D}_{\text{train}}, \mathcal{S})$ produces the exact same parameters $\theta$ on identical hardware.
* **Reproducibility:** A distinct practitioner running the same code and data reproduces $f_\theta$ within floating-point precision tolerances ($\|\theta_1 - \theta_2\|_\infty < \epsilon$).
* **Statistical Generalization:** The expected loss on unseen data drawn from the data-generating distribution $P(X, Y)$:
$$\mathcal{R}(f_\theta) = \mathbb{E}_{(X, Y) \sim P}\left[ L(Y, f_\theta(X)) \right]$$

> **Critical Rule:** Reproducibility does **not** guarantee generalization. A model can deterministically overfit or deterministically leak target information with 100% reproducibility. Reproducibility is a prerequisite for scientific validity, not a substitute for statistical rigor.

## 5. Small Worked Example
To ensure consistent pseudo-random state in modern NumPy, we instantiate an explicit `Generator` via `np.random.default_rng(seed)`. In Scikit-learn estimators, we set `random_state=42`.
"""))

    # Chapter 1 Code: Imports & Setup
    cells.append(("code", r'''# Standard Library imports
import os
import sys
import time
import math
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union, Callable

# Core Scientific & Data Processing Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Scikit-learn estimators, transformers, metrics, and model selection
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import (
    train_test_split,
    KFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    classification_report
)

# Serialization
import joblib

# Suppress minor non-fatal warnings for clean presentation
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Initialize recommended modern NumPy generator
SEED: int = 42
rng: np.random.Generator = np.random.default_rng(SEED)

print("=" * 80)
print("ENVIRONMENT INITIALIZED FOR SUPERVISED MACHINE LEARNING")
print("=" * 80)
print(f"Python Version      : {sys.version.split()[0]}")
print(f"NumPy Version       : {np.__version__}")
print(f"Pandas Version      : {pd.__version__}")
print(f"Scikit-learn Version: {sklearn.__version__}")
print(f"Joblib Version      : {joblib.__version__}")
print(f"Default Seed        : {SEED}")
print(f"PRNG Generator Type : {type(rng).__name__}")
print("=" * 80)
'''))

    # Chapter 1 Helper Functions
    cells.append(("markdown", r"""### 1.2 Reusable Evaluation Helper Functions
Before building datasets or fitting models, we establish standardized evaluation functions with explicit type hints and assertions. These functions compute metrics uniformly across all experiments in this notebook.
"""))

    cells.append(("code", r'''def compute_regression_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series]
) -> Dict[str, float]:
    """Compute standard regression performance metrics.
    
    Parameters
    ----------
    y_true : Union[np.ndarray, pd.Series]
        Ground truth continuous target values.
    y_pred : Union[np.ndarray, pd.Series]
        Model predicted continuous values.
        
    Returns
    -------
    Dict[str, float]
        Dictionary containing MAE, MSE, RMSE, and R2 scores.
    """
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    
    assert len(y_t) == len(y_p), f"Length mismatch: {len(y_t)} vs {len(y_p)}"
    assert len(y_t) > 0, "Target array must not be empty"
    
    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_t, y_p))
    
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


def compute_classification_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    y_prob: Optional[Union[np.ndarray, pd.Series]] = None
) -> Dict[str, float]:
    """Compute standard classification performance metrics.
    
    Parameters
    ----------
    y_true : Union[np.ndarray, pd.Series]
        Ground truth binary class labels (0 or 1).
    y_pred : Union[np.ndarray, pd.Series]
        Predicted binary class labels (0 or 1).
    y_prob : Optional[Union[np.ndarray, pd.Series]], optional
        Predicted positive-class probabilities P(Y=1|X), by default None.
        
    Returns
    -------
    Dict[str, float]
        Dictionary containing Accuracy, Precision, Recall, F1, and optionally ROC-AUC and PR-AUC.
    """
    y_t = np.asarray(y_true, dtype=int).ravel()
    y_p = np.asarray(y_pred, dtype=int).ravel()
    
    assert len(y_t) == len(y_p), f"Length mismatch: {len(y_t)} vs {len(y_p)}"
    assert set(np.unique(y_t)).issubset({0, 1}), f"Non-binary y_true: {np.unique(y_t)}"
    
    acc = float(accuracy_score(y_t, y_p))
    prec = float(precision_score(y_t, y_p, zero_division=0))
    rec = float(recall_score(y_t, y_p, zero_division=0))
    f1 = float(f1_score(y_t, y_p, zero_division=0))
    
    metrics = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1
    }
    
    if y_prob is not None:
        y_pr = np.asarray(y_prob, dtype=float).ravel()
        assert len(y_t) == len(y_pr), f"Length mismatch with probabilities: {len(y_t)} vs {len(y_pr)}"
        metrics["ROC-AUC"] = float(roc_auc_score(y_t, y_pr))
        metrics["PR-AUC"] = float(average_precision_score(y_t, y_pr))
        
    return metrics

# Quick verification test for helper functions
y_dummy_true = np.array([10.0, 20.0, 30.0])
y_dummy_pred = np.array([12.0, 19.0, 32.0])
reg_test = compute_regression_metrics(y_dummy_true, y_dummy_pred)
assert reg_test["MAE"] == (2.0 + 1.0 + 2.0) / 3.0
print("Helper functions defined and verified successfully.")
'''))

    # Chapter 2 Markdown: What is Supervised Learning?
    cells.append(("markdown", r"""# Chapter 2: What Is Supervised Machine Learning?

## 1. Concept and Definition
**Supervised Machine Learning** is the branch of artificial intelligence where an algorithm learns an empirical mapping function $f_\theta: \mathcal{X} \to \mathcal{Y}$ from a dataset of labeled input-output pairs:
$$\mathcal{D} = \left\{ (\mathbf{x}_i, y_i) \right\}_{i=1}^N$$
where:
* $\mathbf{x}_i \in \mathbb{R}^p$ is the $i$-th **feature vector** (attributes, regressors, covariates, independent variables).
* $y_i \in \mathcal{Y}$ is the corresponding **target label** (response, dependent variable, ground truth).
* $N$ is the number of **training observations**.
* $\theta$ represents the internal **model parameters** learned through mathematical optimization.

```
Traditional Programming:
    Data + Rules ------------> Answers

Supervised Machine Learning:
    Data + Answers (Labels) -> Rules / Learned Function f_θ
    New Data + f_θ ----------> Predictions (y_hat)
```

## 2. Why the Concept Matters
In rule-based programming, human domain experts explicitly write deterministic `if-else` branching logic. While effective for simple business rules, rule-based programming completely collapses when:
* The input dimensionality is high (e.g., hundreds of customer demographic and transaction signals).
* The underlying relationship is complex, non-linear, or stochastic.
* Patterns evolve dynamically over time (e.g., fraud patterns, financial market shifts).

Supervised machine learning replaces manual rule-writing with automated empirical risk minimization.

## 3. The Core Mathematical Formulation: $\hat{y} = f_\theta(X)$
Let us dissect every component of the fundamental supervised learning equation:

$$\hat{y} = f_\theta(\mathbf{x})$$

* **$\mathbf{x}$ (Feature Vector):** A vector $\begin{bmatrix} x_1 & x_2 & \dots & x_p \end{bmatrix}^T$ of observed measurements describing an entity (e.g., square footage, number of bedrooms, distance to city center).
* **$\theta$ (Model Parameters):** The internal numerical state learned by the algorithm during training. In linear regression, $\theta = \{\beta_0, \beta_1, \dots, \beta_p\}$ (intercept and slope coefficients). In a decision tree, $\theta$ represents the splitting features, split thresholds, and leaf values.
* **$f_\theta$ (Learned Prediction Function):** The mathematical function parameterized by $\theta$ that maps the input feature space $\mathcal{X}$ into the prediction space $\hat{\mathcal{Y}}$.
* **$\hat{y}$ (Predicted Target):** The model's estimated output for the input $\mathbf{x}$. In regression, $\hat{y} \in \mathbb{R}$ (e.g., \$450,000). In classification, $\hat{y}$ is either a discrete class label $\hat{y} \in \{0, 1\}$ or a calibrated class probability $\hat{p} = P(Y=1|\mathbf{x}) \in [0, 1]$.

## 4. Parameters vs. Hyperparameters
A vital distinction in machine learning engineering:
* **Model Parameters ($\theta$):** Learned directly from the training data by minimizing an empirical loss function. Examples: regression coefficients $\beta_j$, neural network weights, decision tree split thresholds. The practitioner does *not* set these manually.
* **Hyperparameters ($\lambda$):** External structural knobs set by the machine learning engineer *before* training begins. Examples: tree `max_depth`, regularization penalty $\alpha$, number of trees `n_estimators`, learning rate $\eta$. Hyperparameters control the capacity of the model and are tuned using validation data or cross-validation.

## 5. The Training Objective: Empirical Loss Minimization
During training, the algorithm searches for parameters $\theta^*$ that minimize the average loss over the training dataset:

$$\theta^* = \arg\min_\theta \frac{1}{N} \sum_{i=1}^N \mathcal{L}(y_i, f_\theta(\mathbf{x}_i))$$

where $\mathcal{L}(y_i, \hat{y}_i)$ is a task-specific **loss function**:
* For continuous targets (Regression): Squared Error $\mathcal{L}(y, \hat{y}) = (y - \hat{y})^2$ or Absolute Error $\mathcal{L}(y, \hat{y}) = |y - \hat{y}|$.
* For binary targets (Classification): Binary Cross-Entropy (Log Loss) $\mathcal{L}(y, \hat{p}) = -\left[ y \ln(\hat{p}) + (1 - y) \ln(1 - \hat{p}) \right]$.

## 6. Regression vs. Classification
Supervised learning problems fall into two primary paradigms:

| Property | Regression | Classification |
| :--- | :--- | :--- |
| **Target Space ($\mathcal{Y}$)** | Continuous numerical value ($\mathbb{R}$ or $\mathbb{R}^+$) | Categorical set (e.g., $\{0, 1\}$ or $\{C_1, C_2, \dots, C_K\}$) |
| **Prediction ($\hat{y}$)** | Point estimate $\hat{y} \in \mathbb{R}$ | Class label $\hat{y} \in \{0, 1\}$ or probability $\hat{p} \in [0, 1]$ |
| **Primary Loss** | Mean Squared Error (MSE), Mean Absolute Error (MAE) | Binary Cross-Entropy / Log Loss, Hinge Loss |
| **Evaluation Metrics** | MAE, MSE, RMSE, $R^2$, MAPE | Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC |
| **Real-World Examples** | Real estate appraisal, sales forecasting, temperature prediction | Customer churn, credit default, cancer detection, fraud detection |

## 7. Model Suitability Criteria
The choice of model depends strictly on:
1. **Prediction Objective:** Are you predicting an unbounded quantity, a bounded probability, or an operational decision?
2. **Data Modality & Cardinality:** Tabular numbers, high-cardinality categories, sparse text, or image arrays?
3. **Evaluation Alignment:** Is the penalty for errors symmetric ($MSE$) or asymmetric (cost of False Negatives $\gg$ cost of False Positives)?
4. **Operational Constraints:** Sub-millisecond latency requirements, compute budgets, and regulatory explainability mandates (e.g., Fair Lending laws requiring inspectable linear coefficients).
"""))

    return cells
