"""
part01_foundations_mental_model.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Sections 1 to 5:
- Sec 1: Day 50 Learning Objectives & Curriculum Position
- Sec 2: What is Feature Engineering? Representation Engineering
- Sec 3: Feature Engineering vs Data Preprocessing (Comparison & Overlap)
- Sec 4: Raw Features vs Engineered Features across 4 Industries
- Sec 5: The Feature Engineering Mental Model (8-Question Strategic Framework)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Notebook Title & Hero Header
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""# Week 8 — Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
## Phase 6: Feature Engineering — Core Foundations, Principles, Mathematics & Industrial Design

---

### Curriculum Position:
* **Days 1–33**: Python Programming, Computational Linear Algebra, Multivariate Calculus, Probability, Inferential Statistics & SQL.
* **Days 34–45**: NumPy Vectorization, Advanced Pandas Wrangling, Exploratory Data Analysis (EDA), Statistical Testing & Professional Data Visualization.
* **Days 46–49**: Complete Data Preprocessing Architecture (Missing Value Imputation, Outlier Treatment, Power Transformations, Feature Scaling, Categorical Encoders, Data Validation Quality Gates, Leakage Prevention & Production `Pipeline` / `ColumnTransformer` Systems).
* **TODAY (Day 50)**: **Phase 6 Launch — Feature Engineering**. We transition from *preparing data to be clean and numerically ingestible* to *extracting high-information representations of the underlying business and physical processes* to maximize machine learning predictive performance.

---

### Core Philosophy of Day 50:
> *"Data preprocessing makes raw data readable by algorithms; feature engineering makes the problem learnable by algorithms. Applied machine learning is fundamentally feature engineering."*
> — Andrew Ng

```text
========================================================================================================
                              THE REPRESENTATION ENGINEERING PIPELINE
========================================================================================================
   Raw Business Data             Information Extraction                  Model-Ready Intelligence
┌──────────────────────┐        ┌─────────────────────────┐             ┌────────────────────────┐
│ Customer Attributes  │        │   Domain Relationships  │             │ Predictive Signals     │
│ Event Timestamps     │───────>│   Rates & Ratios        │────────────>│ Non-linear Boundaries  │
│ Transaction Logs     │        │   Entity Aggregations   │             │ Machine Learning Model │
└──────────────────────┘        └─────────────────────────┘             └────────────────────────┘
  "What is recorded?"              "What does it mean?"                   "Why does it happen?"
========================================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Section 1 — Learning Objectives
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 1. Day 50 Learning Objectives

By the end of this intensive hands-on notebook, you will be able to:

1. **Articulate the Mathematical and Conceptual Boundary** separating data preprocessing (cleansing, scaling, encoding) from feature engineering (creating informative domain representations).
2. **Execute Domain-Driven Feature Engineering** across banking, e-commerce, real estate, and human capital analytics.
3. **Construct Stable Mathematical Features**: Ratios, differences, polynomial interactions, logarithmic compressions, and powers with complete zero-division and infinity safeguards.
4. **Engineer High-Signal Behavioral Rates**: Normalize cumulative counts by temporal tenure, active windows, and transaction frequencies.
5. **Formulate Binary and Categorical Indicators**: Design threshold features, multi-condition risk flags (`np.select`), and frequency encodings without data leakage.
6. **Extract Temporal and Recency Intelligence**: Parse timestamps into calendar components, calculate customer tenure, compute recency decay metrics, and prevent lookahead bias.
7. **Perform Multi-Table Entity Aggregations**: Roll up hundreds of thousands of event-level transaction logs into customer-level statistical profiles (sum, mean, median, spread, volatility).
8. **Diagnose and Neutralize Target and Temporal Leakage**: Formulate leakage-safe group statistics and training-only aggregations.
9. **Conduct Empirical Model Benchmarking & Feature Ablation**: Measure the exact marginal value of financial, behavioral, temporal, and interaction feature sets using `LogisticRegression` and `HistGradientBoostingClassifier`.
10. **Build Production-Grade Scikit-Learn Custom Transformers**: Package deterministic and stateful feature engineering routines into `BaseEstimator` and `TransformerMixin` pipelines.
11. **Standardize, Document, and Unit Test Features**: Implement software engineering quality standards for data science feature stores.

---

### The Fundamental Mental Shift:
Instead of asking:
> *"What columns do I have in this dataset?"*

A senior machine learning engineer asks:
> *"What underlying physical, financial, or behavioral dynamics govern the target variable, and what mathematical representation makes those dynamics transparent to the model?"*
"""))

    # -------------------------------------------------------------------------
    # CELL 3: Section 2 — What is Feature Engineering?
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 2. What is Feature Engineering?

Feature engineering is the process of using domain knowledge of the data to create features that make machine learning algorithms work better. It is the bridge between raw observational records and the mathematical representations required by statistical learning models.

```text
   Raw Data              Information Extraction           Engineered Representation           Model Optimization
┌──────────────┐        ┌─────────────────────────┐      ┌─────────────────────────────┐     ┌───────────────────────┐
│ annual_income│───────>│ Financial Capacity vs   │─────>│ debt_to_income_ratio        │────>│ Decision Boundary     │
│ debt         │        │ Obligations             │      │ spend_to_income_ratio       │     │ Becomes Monotonic     │
│ monthly_spend│        │                         │      │ discretionary_liquidity     │     │ and Highly Separable  │
└──────────────┘        └─────────────────────────┘      └─────────────────────────────┘     └───────────────────────┘
```

### Raw Attributes vs. Engineered Features: A Direct Contrast

| Raw Attribute | Limitations for Machine Learning | Engineered Representation | Why the Engineered Feature is Superior |
|---|---|---|---|
| `age = 45` | Static chronological count; does not reflect life stage or financial obligations. | `career_stage = 'Mid-Career'`<br>`years_to_retirement = 20` | Groups non-linear risk profiles and models future horizon. |
| `annual_income = $85,000`<br>`debt = $42,500` | Linear models treat them as independent coordinates; cannot detect leverage without explicit combinations. | `debt_to_income_ratio = 0.50` | Explicitly encodes solvency risk. An individual with $85k income and $42.5k debt has high stress; an individual with $500k income and $42.5k debt does not. |
| `num_transactions = 120` | Uninformative without time context (120 transactions over 10 years is dormant; over 1 week is hyperactive). | `transactions_per_month = 12.0` | Normalizes activity against tenure to represent true behavioral velocity. |
| `account_balance = $1,200`<br>`monthly_spend = $3,500` | Magnitude alone does not indicate burn rate or emergency cushion. | `burn_rate_coverage_months = 0.34` | Directly captures runway until insolvency (3.4 weeks). |

### Important Realization: Feature Engineering is NOT Merely "Adding Columns"
Adding dozens of collinear or arbitrary columns:
1. Increases model variance and leads to overfitting.
2. Dilutes gradient updates in neural networks and linear models.
3. Fragments tree splits in gradient boosted decision trees.
4. Increases computational latency in real-time inference serving.

Feature engineering is **curating informative representations** that isolate signal and discard noise.
"""))

    # -------------------------------------------------------------------------
    # CELL 4: Section 3 — Feature Engineering vs Data Preprocessing
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 3. Feature Engineering vs. Data Preprocessing

A common source of confusion for junior practitioners is the boundary between **Data Preprocessing** (covered in Days 46–49) and **Feature Engineering** (Phase 6). While they often execute within the same scikit-learn `Pipeline`, their objectives, mathematical foundations, and domain dependencies differ fundamentally.

### Detailed Architectural Comparison

| Dimension | Data Preprocessing (Days 46–49) | Feature Engineering (Phase 6) |
|---|---|---|
| **Primary Goal** | Data Hygiene & Algorithmic Compatibility (ensure tensors/matrices can be ingested without errors). | Information Extraction & Signal Amplification (maximize mutual information between $X$ and $y$). |
| **Typical Operations** | Mean/Median Imputation, Outlier Winsorization, One-Hot Encoding, StandardScaler, MinMaxScaler, Power Transforms. | Domain Ratios, Aggregations, Behavioral Rates, Date Differences, Multi-Condition Flags, Recency Decays. |
| **Domain Dependency** | Minimal. Statistical properties of distributions (variance, missingness, cardinality) drive decisions. | Heavy. Requires understanding the business, economic, physiological, or mechanical mechanisms. |
| **Dimensionality Impact** | Often expands dimensionality strictly to encode categorical levels (e.g. OHE). | Selectively synthesizes, merges, compresses, or expands features based on domain hypothesis. |
| **Information Content** | Preserves existing information while changing scale or format. | Uncovers latent relationships not explicitly stated in any single raw column. |

### The Gray Zone: Operations that Overlap
Some operations sit on the boundary between preprocessing and feature engineering:
* **Logarithmic Transformation (`np.log1p`)**:
  * *As Preprocessing*: Compressing skewness to satisfy the normality assumptions of linear regression or homoscedasticity of residuals.
  * *As Feature Engineering*: Transforming multiplicative market dynamics into additive linear relationships (e.g., compounding interest or elastic pricing).
* **Binning (`pd.cut` / `pd.qcut`)**:
  * *As Preprocessing*: Discretizing continuous variables to mitigate extreme outlier influence.
  * *As Feature Engineering*: Encoding institutional tax brackets, FICO score tiers (Subprime, Prime, Super-Prime), or clinical age cohorts.
"""))

    # -------------------------------------------------------------------------
    # CELL 5: Section 4 — Raw vs Engineered Features across 4 Industries
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 4. Raw Features vs. Engineered Features Across 4 Major Industries

To ground our intuition, let us examine how feature engineering transforms raw transactional records into high-value machine learning inputs across four core industries:

```text
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                INDUSTRY FEATURE TRANSFORMATION PATTERNS                         │
├─────────────────────┬────────────────────────────────────┬──────────────────────────────────────┤
│ Industry Domain     │ Raw Data Variables                 │ Engineered Machine Learning Features │
├─────────────────────┼────────────────────────────────────┼──────────────────────────────────────┤
│ 1. Banking & Credit │ • annual_income                    │ • debt_to_income_ratio (DTI)         │
│    Underwriting     │ • total_debt                       │ • loan_to_income_ratio (LTI)         │
│                     │ • requested_loan_amount            │ • payment_burden_percentage          │
│                     │ • monthly_spend                    │ • liquidity_buffer_months            │
│                     │ • savings_balance                  │ • credit_utilization_proxy           │
├─────────────────────┼────────────────────────────────────┼──────────────────────────────────────┤
│ 2. E-Commerce &     │ • order_id, order_timestamp        │ • average_order_value (AOV)          │
│    Marketplaces     │ • item_price, quantity             │ • purchase_velocity_30d_vs_90d       │
│                     │ • return_count                     │ • return_rate_percentage             │
│                     │ • session_duration, page_views     │ • cart_abandonment_ratio             │
│                     │ • customer_signup_date             │ • days_since_last_purchase (Recency) │
├─────────────────────┼────────────────────────────────────┼──────────────────────────────────────┤
│ 3. Real Estate &    │ • listing_price                    │ • price_per_square_foot              │
│    PropTech         │ • total_square_feet                │ • rooms_per_square_foot              │
│                     │ • bedrooms, bathrooms              │ • bathroom_to_bedroom_ratio          │
│                     │ • year_built, renovation_year      │ • property_effective_age             │
│                     │ • zip_code, distance_to_transit    │ • price_relative_to_zipcode_median   │
├─────────────────────┼────────────────────────────────────┼──────────────────────────────────────┤
│ 4. Human Capital &  │ • salary, bonus                    │ • comp_ratio_relative_to_band        │
│    People Analytics │ • years_experience, tenure_months  │ • salary_growth_per_year_experience  │
│                     │ • training_hours_completed         │ • training_intensity_per_quarter     │
│                     │ • last_promotion_date              │ • promotion_velocity_months          │
│                     │ • peer_recognition_count           │ • recognition_per_month_of_tenure    │
└─────────────────────┴────────────────────────────────────┴──────────────────────────────────────┘
```
"""))

    # -------------------------------------------------------------------------
    # CELL 6: Section 5 — The Feature Engineering Mental Model
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 5. The Feature Engineering Mental Model: An 8-Question Strategic Framework

Before writing a single line of pandas or scikit-learn code, a Senior Data Scientist applies this 8-question audit to evaluate any candidate feature:

```text
                         THE 8-QUESTION FEATURE AUDIT FRAMEWORK
                         ──────────────────────────────────────
                                ┌───────────────────────────┐
                                │ Candidate Feature Concept │
                                └─────────────┬─────────────┘
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
         [1. Target Alignment]                               [2. Information Horizon]
  What economic or behavioral process               Is this feature available at the exact
   governs the target variable?                      millisecond of inference in production?
                      │                                               │
                      ▼                                               ▼
         [3. Relational Synergy]                             [4. Domain Encoding]
  Can multiple raw columns combine into              Does this encode an established industry
   a dimensionless ratio or rate?                     metric (e.g., DTI, AOV, Burn Rate)?
                      │                                               │
                      ▼                                               ▼
         [5. Consistency & Stability]                        [6. Leakage Audit]
  Can this feature be calculated identically         Could this feature inadvertently encode
   for cold-start and future data?                    post-outcome information (lookahead)?
                      │                                               │
                      ▼                                               ▼
         [7. Mathematical Robustness]                        [8. Empirical Validation]
  Does it handle zero denominators, NaNs,             Does adding this feature improve CV F1
   infinities, and skewed tails safely?               or ROC-AUC without inflating variance?
```

### The 8 Invariants to Check:
1. **Target Alignment**: Does the feature represent a causal or correlated mechanism related to $y$, or is it statistical noise?
2. **Prediction-Time Availability**: Is the feature known when the model runs? *(Example: In credit default, you cannot use "number of collection calls after default" because that happens post-event!)*
3. **Relational Synergy**: Do isolated numbers hide true relationships? (e.g., $10,000 spend for someone making $20,000 vs. $200,000).
4. **Domain Encoding**: Are we leveraging decades of financial or business wisdom?
5. **Consistency & Reproducibility**: Will test data, batch inference, and single-record real-time REST APIs calculate the exact same mathematical formula?
6. **Leakage Prevention**: Did any training statistics (means, medians, frequencies) contaminate the validation or test sets?
7. **Mathematical Stability**: Does the calculation explode if a denominator is zero, missing, or negative?
8. **Empirical Justification**: Does an ablation study prove the feature justifies its computational and dimensionality overhead?

Let us now load our computational environment and construct our Master Benchmark Dataset.
"""))

    # -------------------------------------------------------------------------
    # CELL 7: Code Cell — Standard Imports & Global Configuration
    # -------------------------------------------------------------------------
    code_imports = r"""# =============================================================================
# ENVIRONMENT SETUP & REPRODUCIBILITY CONFIGURATION
# =============================================================================
import sys
import os
import time
import math
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

# Scikit-Learn Framework
import sklearn
from sklearn import set_config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.inspection import permutation_importance
import joblib

# Global Display and Seed Configuration
warnings.filterwarnings('ignore')
np.random.seed(42)
RANDOM_STATE = 42

pd.set_option('display.max_columns', 50)
pd.set_option('display.max_rows', 30)
pd.set_option('display.width', 1000)
pd.set_option('display.precision', 4)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100

print(f"System Initialized Successfully:")
print(f"  * Python Version     : {sys.version.split()[0]}")
print(f"  * NumPy Version      : {np.__version__}")
print(f"  * Pandas Version     : {pd.__version__}")
print(f"  * Scikit-Learn Ver.  : {sklearn.__version__}")
print(f"  * Random State       : {RANDOM_STATE}")
"""
    cells.append(('code', code_imports))

    return cells
