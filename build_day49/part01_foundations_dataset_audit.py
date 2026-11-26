"""
part01_foundations_dataset_audit.py
Sections 1 to 7:
- Section 1: Day 49 Learning Objectives
- Section 2: Phase 5 Complete Review (Day 46 -> 47 -> 48 -> 49 -> Day 50)
- Section 3: What is a Professional Preprocessing System? (12-Stage Lifecycle)
- Section 4: Data Cleaning vs Preprocessing vs Feature Engineering
- Section 5: Master Real-World Dataset (65,000 rows, 27 business columns, realistic flaws)
- Section 6: Raw Data Audit (profile_dataframe, missing_data_report, categorical_report, numerical_report)
- Section 7: Data Quality Gate (PASS/WARNING/FAIL across 5 quality dimensions)
"""

def get_cells():
    cells = []

    # Markdown: Title & Curriculum Banner
    cells.append(('markdown', """# Week 7 — Day 49: Complete Data Preprocessing Architecture, Leakage Prevention & Production-Ready Pipelines
## Phase 5: Data Preprocessing — FINAL INTEGRATION DAY | 26-Week Data Science & AI Curriculum

---

### **Executive Overview & Curriculum Context**
Welcome to **Day 49** of the Data Science & AI Curriculum. This is the **final integration milestone of Phase 5: Data Preprocessing**. 

Over the preceding three days, you mastered individual preprocessing pillars:
- **Day 46 (Data Preprocessing Foundations)**: Train/test split isolation, simple baseline imputations, standard one-hot encoding, and scaling fundamentals.
- **Day 47 (Advanced Missing Data, Outliers & Data Quality)**: Missingness mechanisms (MCAR, MAR, MNAR), multivariate imputation (KNN, iterative/MICE), robust outlier diagnostics (IQR, Modified Z-score, Mahalanobis, Isolation Forest), and data cleansing rules.
- **Day 48 (Advanced Feature Transformation & Scaling)**: Non-linear transformations (`log1p`, Box-Cox, Yeo-Johnson, Quantile/Rank), scaling mechanics (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), high-cardinality rare category grouping, and Scikit-Learn `ColumnTransformer` composition.

**Today on Day 49, we do NOT simply re-demonstrate isolated techniques.** Instead, we synthesize every concept into an end-to-end, production-grade architectural framework. You will answer the central operational question facing every Senior Data Scientist and Machine Learning Engineer:

> **"How do I convert a messy, noisy, multi-modal, real-world enterprise dataset into reliable, strictly leakage-safe, reproducible, and model-ready data that runs reliably in production?"**

---

## 1. Day 49 Learning Objectives

By the end of this master notebook, you will be equipped to:
1. **Architect End-to-End Preprocessing Systems**: Construct a modular 12-stage data processing lifecycle that strictly decouples data validation, data cleaning, and statistical preprocessing.
2. **Delineate Cleaning, Preprocessing, and Feature Engineering**: Systematically classify tabular operations to prevent data corruption, target contamination, and reproducibility failures.
3. **Execute Comprehensive Data Audits**: Build and automate vectorized dataframe profiling, missingness diagnostics, categorical cardinality reports, and numerical distributional audits.
4. **Implement Formal Data Quality Gates**: Program automated validation gates evaluating structural, completeness, validity, consistency, and uniqueness dimensions yielding definitive `PASS`, `WARNING`, and `FAIL` operational states.
5. **Enforce Leakage-Safe Train/Validation/Test Splits**: Understand mathematically and empirically why learned transformations must never touch out-of-fold or test data prior to parameter estimation.
6. **Detect and Prevent 10+ Forms of Preprocessing Leakage**: Identify and remediate scaling leakage, imputation leakage, target encoding leakage, feature selection leakage, outlier boundary leakage, and dimensional reduction leakage.
7. **Eliminate Target & Temporal Contamination**: Detect post-event features (target leakage) and implement temporal cutoff splitting to prevent future information back-propagation in time-ordered domains.
8. **Engineer Custom, Production-Ready Transformers**: Build Scikit-Learn compatible transformers (`RareCategoryGrouper`, etc.) adhering to the `BaseEstimator` and `TransformerMixin` API contracts.
9. **Build Heterogeneous `ColumnTransformer` Pipelines**: Seamlessly branch numeric sub-pipelines (skew handling, robust scaling, standard scaling) and categorical sub-pipelines (rare grouping, one-hot encoding with `handle_unknown='ignore'`).
10. **Preserve Dynamic Feature Lineage**: Extract, track, and interpret post-transformation feature names using `get_feature_names_out()` for model interpretability and explainability.
11. **Conduct Leakage-Free Cross-Validation & Hyperparameter Tuning**: Wrap preprocessing and estimators inside unified `Pipeline` objects for nested, unbiased `StratifiedKFold` evaluation and `GridSearchCV` optimization.
12. **Optimize Memory & Computational Efficiency**: Profile dense vs. sparse representation trade-offs on 60,000+ row datasets and build memory-aware production pipelines.
13. **Deploy Pipeline Persistence & Production Validation**: Serialize trained pipelines using `joblib`, construct production inference schemas, validate incoming payloads, and generate deterministic real-time predictions.
14. **Document Preprocessing Lineage & Decision Architecture**: Generate enterprise-grade preprocessing metadata manifests, feature audit matrices, and ablation benchmark comparisons.
"""))

    # Markdown: Section 2 - Phase 5 Complete Review
    cells.append(('markdown', """---

## 2. Phase 5 Complete Review: The Preprocessing Progression

To appreciate why Day 49 is structured as a complete architectural integration, examine the logical trajectory of Phase 5:

```text
========================================================================================
                               PHASE 5 INTEGRATION MAP
========================================================================================

      Day 46: Preprocessing Foundations
      ├─ Train/Test Split Isolation Mechanics
      ├─ Univariate Imputation (Mean, Median, Constant, Mode)
      ├─ Baseline Categorical Encoding (Label, Ordinal, One-Hot)
      └─ Basic Scaling (MinMax, Standard)
                    │
                    ▼
      Day 47: Missing Data, Outliers & Data Quality
      ├─ Missingness Mechanisms (MCAR, MAR, MNAR)
      ├─ Multivariate Imputation (IterativeImputer, KNNImputer)
      ├─ Outlier Detection & Treatment (IQR, Z-Score, Isolation Forest, Winsorization)
      └─ Data Quality Auditing & Integrity Checks
                    │
                    ▼
      Day 48: Feature Transformation & Scaling
      ├─ Distribution Diagnostics (Skewness, Kurtosis, Normality Tests)
      ├─ Non-Linear Corrections (Log1p, Sqrt, Box-Cox, Yeo-Johnson, Quantile)
      ├─ Robust Feature Scaling (RobustScaler vs StandardScaler vs MinMaxScaler)
      └─ High-Cardinality & Rare Category Grouping
                    │
                    ▼
      Day 49: Complete Preprocessing Architecture (TODAY)
      ├─ End-to-End Enterprise Architecture & Production Pipelines
      ├─ Strict Leakage Prevention & Audit (Preprocessing, Target, Temporal, Duplicate)
      ├─ Nested Cross-Validation & Pipeline Hyperparameter Tuning
      ├─ Memory Optimization (Sparse vs Dense) & Production Schema Validation
      └─ Pipeline Persistence, Serialization & Unseen Batch Inference
                    │
                    ▼
      Day 50: Feature Engineering (PHASE 6 PREVIEW)
      ├─ Domain Ratios, Aggregations, Polynomials, and Temporal Differencing
      └─ Feature Selection & Dimensionality Reduction
========================================================================================
```

### **Why Day 49 Connects the Entire Phase**
In industry, data preprocessing is rarely an isolated sequence of ad-hoc Jupyter commands. If an analyst computes the mean of a column across an entire dataset and replaces missing values before splitting, that single line invalidates every downstream accuracy metric, p-value, and cross-validation score.

Day 49 binds the tools developed in Days 46–48 into a robust, hardened machine learning asset.
"""))

    # Markdown: Section 3 - What is a Professional Preprocessing System?
    cells.append(('markdown', """---

## 3. What is a Professional Preprocessing System?

A professional machine learning preprocessing system is an **isolated, deterministic, reproducible state machine**. It converts unstructured or raw enterprise records into mathematically valid, leak-free numeric tensors required by learning algorithms.

### **The 12-Stage Enterprise Preprocessing Lifecycle**

```text
                                  1. RAW DATA INGESTION
                                            │
                                            ▼
                                  2. SCHEMA VALIDATION
                         (Check column presence, types, null-rules)
                                            │
                                            ▼
                                3. DATA QUALITY GATE
                         (Structural, Validity, Uniqueness, Consistency)
                                            │
                                            ▼
                                4. TRAIN / TEST SPLIT
                       (Temporal or Stratified split prior to learning)
                                            │
                                            ▼
                              5. FEATURE CLASSIFICATION
                    (Identifier, Target, Numeric, Categorical, Datetime)
                                            │
                                            ▼
                            6. MISSING-VALUE STRATEGY
                     (Median for skewed, Mode for categorical, etc.)
                                            │
                                            ▼
                                7. OUTLIER STRATEGY
                      (Capping, Winsorization, or Robust Scalers)
                                            │
                                            ▼
                              8. DISTRIBUTION CORRECTION
                     (Log1p, Yeo-Johnson for parametric sensitivity)
                                            │
                                            ▼
                             9. CATEGORICAL ENCODING
                      (Rare category pooling -> One-Hot Encoding)
                                            │
                                            ▼
                              10. NUMERICAL SCALING
                        (StandardScaler / RobustScaler fitted on Train)
                                            │
                                            ▼
                             11. MODEL TRAINING / FIT
                      (Linear, Tree, or Ensemble Estimator via Pipeline)
                                            │
                                            ▼
                           12. EVALUATION & SERIALIZATION
                   (Held-out Test evaluation, Joblib deployment bundle)
```

### **System Principles**
1. **Not Every Step is Mandatory for Every Column**: A tree-based model (e.g., Random Forest or LightGBM) does not strictly require Gaussian distribution transformation or scaling, whereas a regularized linear model (`LogisticRegression`, `Ridge`) or distance-based model (`KNN`, `SVM`) will completely fail if features with large variances dominate the objective function.
2. **State Encapsulation**: A transformer must encapsulate all learned parameters ($\mu$, $\sigma$, median, frequent category sets, quantile bins) in fitted attributes (indicated by trailing underscores like `mean_`, `scale_`, `categories_`) without polluting global application state.
3. **Inference Symmetry**: Applying the transformation pipeline to a single incoming JSON record in production must execute the **exact same arithmetic operations** with zero manual intervention.
"""))

    # Markdown: Section 4 - Data Cleaning vs Preprocessing vs Feature Engineering
    cells.append(('markdown', """---

## 4. Data Cleaning vs. Preprocessing vs. Feature Engineering

Novice practitioners frequently conflate data cleaning, preprocessing, and feature engineering into an undisciplined script. This is the single most common cause of **subtle production bugs and silent data leakage**.

| Dimension | Data Cleaning | Data Preprocessing | Feature Engineering |
| :--- | :--- | :--- | :--- |
| **Primary Objective** | Correct corrupted, invalid, impossible, or duplicate data. | Transform valid data into model-ready numerical formats. | Synthesize new informational signals from existing raw attributes. |
| **When is it Performed?** | **Before** train/test split (or row-level filtering) & during ingestion. | **Strictly inside** the pipeline, fitted **only on training data**. | Split-aware; aggregations must be learned strictly on train. |
| **Typical Operations** | - Dropping duplicate primary keys<br>- Fixing typos ('NY' vs 'New York')<br>- Coercing impossible values (Age = -5)<br>- Parsing ISO-8601 timestamps | - Imputing missing values ($\mu, \text{med}$)<br>- Standard / Robust scaling<br>- Non-linear power transformations<br>- One-Hot / Target encoding | - Debt-to-income ratios<br>- Days since last interaction<br>- Customer lifetime spend velocity<br>- Interaction terms ($X_1 \times X_2$) |
| **Learns Dataset Parameters?** | **No** (Record-level or deterministic domain rules). | **Yes** ($\mu, \sigma$, IQR, category frequencies). | **Contextual** (Ratios: No; Group aggregations: Yes). |
| **Leakage Risk if Misplaced** | Low (if purely row-level cleaning). High if dropping rows based on target distribution. | **Catastrophic** (Optimistic bias, ruined CV, test contamination). | **Catastrophic** if target or out-of-fold statistics leak into features. |

> **Critical Rule**: **Data Cleaning** fixes reality (e.g. converting string `"  $120,000 "` to float `120000.0`). **Data Preprocessing** prepares reality for linear algebra and optimization algorithms. Mixing these stages undermines pipeline portability.
"""))

    # Code Cell: Imports and Seed Configuration
    cells.append(('code', """# ==============================================================================
# BASELINE ENVIRONMENT SETUP & REPRODUCIBILITY CONFIGURATION
# ==============================================================================
import sys
import os
import time
import io
import json
import warnings
from pathlib import Path
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.stats import skew, kurtosis

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

import sklearn
from sklearn import set_config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
    cross_val_score,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    FunctionTransformer,
    PowerTransformer
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    GradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report
)
import joblib

# Display formatting & random state
set_config(transform_output="default")
pd.set_option('display.max_columns', 35)
pd.set_option('display.max_rows', 30)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', lambda x: f'{x:.4f}')

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 100
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print(f"System Initialized Successfully:")
print(f"  * Python Version   : {sys.version.split()[0]}")
print(f"  * Scikit-Learn     : {sklearn.__version__}")
print(f"  * Pandas           : {pd.__version__}")
print(f"  * NumPy            : {np.__version__}")
print(f"  * SciPy            : {scipy.__version__}")
print(f"  * Joblib           : {joblib.__version__}")
print(f"  * Global Random Seed: {RANDOM_STATE}")
"""))

    # Markdown: Section 5 - Master Real-World Dataset Generation
    cells.append(('markdown', """---

## 5. Master Real-World Dataset: Financial Credit & Customer Default

To faithfully replicate production challenges, we synthesize an enterprise dataset of **65,000 customers** across **27 business columns**. 

This is not a clean academic toy dataset. It contains the exact pathologies encountered in enterprise data warehouses:
1. **Severe Missingness**: MCAR, MAR, and MNAR patterns across income, credit score, satisfaction, and contact channels.
2. **Duplicate Records**: Exact replicated rows and duplicate IDs representing extraction replay errors.
3. **Corrupted & Impossible Values**: Negative ages (e.g. `-5`), ages over 120 (e.g. `999`), negative income, and impossible credit scores (e.g. `1250`).
4. **Casing & Spelling Inconsistencies**: Mixed casing (`'Private'`, `'private'`, `'PRIVATE'`), typos (`'salariied'`), and sentinel placeholders (`'Unknown'`, `'??'`).
5. **Temporal Inconsistencies**: Instances where `last_activity_date` occurs chronologically *before* `signup_date`.
6. **Heavy Skewness & Multi-Modal Outliers**: Log-normally distributed income, exponential debt, and heavy-tailed transaction sizes.
7. **High Cardinality with Rare Categories**: Geographic cities containing top tier hubs along with rural municipalities appearing in $< 0.05\\%$ of records.
8. **Unseen Categories in Production**: Geographic categories that appear only in prospective inference batches.
9. **Class Imbalance**: Realistic customer credit default risk distribution (~$15\\%$ defaults vs. $85\\%$ non-defaults).

### **Dataset Schema: 27 Specific Business Attributes**
1. `customer_id`: Unique alphanumeric customer identifier (with duplicates)
2. `age`: Customer age in years (with impossible negative and extreme values)
3. `gender`: Reported gender (mixed formatting, missing values)
4. `education`: Highest attained education level
5. `employment_type`: Primary source of employment (inconsistent strings, missing)
6. `annual_income`: Total yearly earnings (heavily right-skewed, positive)
7. `monthly_income`: Self-reported monthly income (cross-column relationship with annual)
8. `monthly_spend`: Average monthly credit card expenditures
9. `account_balance`: Liquid deposit account balance
10. `debt`: Total outstanding consumer liabilities (heavily right-skewed)
11. `loan_amount`: Current principal requested or active loan balance
12. `credit_score`: Standard FICO-like credit score (300 to 850 range, corrupted)
13. `employment_years`: Years with current employer
14. `city`: Residential metropolitan area (high cardinality + rare levels)
15. `customer_segment`: Tier categorization (`'Bronze'`, `'Silver'`, `'Gold'`, `'Platinum'`)
16. `account_age_months`: Tenure with financial institution in months
17. `num_transactions`: Annual count of account interactions
18. `avg_transaction_value`: Average currency value per transaction
19. `support_calls`: Inbound customer service complaints in past 12 months
20. `late_payments`: Count of 30+ day delinquencies in past 24 months
21. `discount_rate`: Promotional interest rate discount applied
22. `signup_date`: Date customer opened their relationship
23. `last_activity_date`: Most recent timestamp of customer engagement
24. `preferred_channel`: Dominant interaction channel (`'Mobile'`, `'Web'`, `'Branch'`)
25. `device_type`: Primary device recorded on session login
26. `customer_satisfaction`: CSAT score from 1.0 to 10.0 (with missingness)
27. `default_risk`: Target label (Binary: `1` = Defaulted, `0` = Fully Paid)
"""))

    # Code Cell: Master Dataset Generation
    cells.append(('code', """# ==============================================================================
# SYNTHESIS OF REALISTIC ENTERPRISE DATASET (65,000 ROWS x 27 COLUMNS)
# ==============================================================================
def generate_master_credit_dataset(n_samples=65000, seed=42):
    rng = np.random.default_rng(seed)
    
    # 1. Customer IDs
    raw_ids = rng.integers(100000, 999999, size=n_samples)
    customer_ids = [f"CUST-{cid:06d}" for cid in raw_ids]
    
    # 2. Demographic features
    age = rng.normal(loc=41.5, scale=12.5, size=n_samples)
    age = np.clip(age, 18, 85).astype(float)
    # Inject impossible values
    corrupt_age_idx = rng.choice(n_samples, size=int(n_samples * 0.005), replace=False)
    age[corrupt_age_idx[:len(corrupt_age_idx)//2]] = -5.0
    age[corrupt_age_idx[len(corrupt_age_idx)//2:]] = 999.0
    
    genders = rng.choice(['Male', 'Female', 'Non-Binary', 'Other', None], 
                         p=[0.48, 0.47, 0.02, 0.01, 0.02], size=n_samples)
    
    education_levels = rng.choice(['High School', 'Associate', 'Bachelor', 'Master', 'Doctorate'],
                                  p=[0.25, 0.15, 0.42, 0.14, 0.04], size=n_samples)
    
    # Employment type with formatting inconsistencies
    raw_emp = rng.choice(['Salaried', 'Self-Employed', 'Government', 'Private', 'Unemployed', 'Student'],
                         p=[0.50, 0.20, 0.12, 0.10, 0.05, 0.03], size=n_samples)
    employment_type = []
    for emp in raw_emp:
        roll = rng.random()
        if roll < 0.04:
            employment_type.append(None)
        elif roll < 0.08:
            employment_type.append('salariied') # Typo
        elif roll < 0.12:
            employment_type.append(emp.lower()) # Lowercase
        elif roll < 0.15:
            employment_type.append('??') # Sentinel
        else:
            employment_type.append(emp)
    employment_type = np.array(employment_type, dtype=object)
    
    # 3. Financial features (Log-normal & skewed)
    base_income = rng.lognormal(mean=10.8, sigma=0.65, size=n_samples) # Median ~$49,000
    annual_income = np.round(base_income, 2)
    # Impossible negative incomes
    corrupt_inc_idx = rng.choice(n_samples, size=25, replace=False)
    annual_income[corrupt_inc_idx] = -12000.0
    
    monthly_income = np.round(annual_income / 12.0 + rng.normal(0, 150, size=n_samples), 2)
    
    monthly_spend = np.round(np.clip(rng.lognormal(mean=7.5, sigma=0.55, size=n_samples), 100, 25000), 2)
    account_balance = np.round(np.clip(rng.lognormal(mean=8.5, sigma=1.1, size=n_samples) - 1000, 0, 500000), 2)
    debt = np.round(np.clip(rng.lognormal(mean=9.2, sigma=0.9, size=n_samples) - 500, 0, 350000), 2)
    loan_amount = np.round(np.clip(rng.lognormal(mean=9.5, sigma=0.75, size=n_samples), 1000, 100000), -2)
    
    # Credit score (FICO standard 300 to 850)
    # Higher debt and lower income reduces score
    score_latent = 710 - (debt / 2500) + (annual_income / 5000) - (monthly_spend / 300)
    score_noise = rng.normal(0, 45, size=n_samples)
    credit_score = np.clip(np.round(score_latent + score_noise), 300, 850)
    # Corrupt credit scores
    corrupt_cs_idx = rng.choice(n_samples, size=40, replace=False)
    credit_score[corrupt_cs_idx[:20]] = 1250.0 # Impossible high
    credit_score[corrupt_cs_idx[20:]] = 120.0  # Impossible low
    
    employment_years = np.clip(np.round(rng.exponential(scale=5.5, size=n_samples), 1), 0, 45)
    
    # 4. Geographic & Categorical features with rare levels
    major_cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 'San Antonio']
    rare_cities = ['Oatman', 'Gross', 'Monowi', 'Lost Springs', 'Buford', 'PhinDeli', 'Wonders']
    p_cities = np.array([0.24, 0.20, 0.16, 0.14, 0.12, 0.08, 0.055] + [0.0007]*len(rare_cities))
    p_cities = p_cities / p_cities.sum()
    city = rng.choice(major_cities + rare_cities, p=p_cities, size=n_samples)
    
    customer_segment = rng.choice(['Bronze', 'Silver', 'Gold', 'Platinum'], 
                                  p=[0.45, 0.32, 0.16, 0.07], size=n_samples)
    
    account_age_months = rng.integers(1, 240, size=n_samples)
    num_transactions = rng.poisson(lam=42, size=n_samples)
    avg_transaction_value = np.round(np.clip(rng.lognormal(mean=4.2, sigma=0.6, size=n_samples), 5, 2000), 2)
    
    support_calls = rng.poisson(lam=1.8, size=n_samples)
    late_payments = rng.choice([0, 1, 2, 3, 4, 5, 6, 8], 
                               p=[0.68, 0.15, 0.08, 0.04, 0.025, 0.015, 0.007, 0.003], size=n_samples)
    discount_rate = np.round(rng.uniform(0.01, 0.15, size=n_samples), 4)
    
    # 5. Temporal features
    base_date = datetime(2021, 1, 1)
    signup_days = rng.integers(0, 1400, size=n_samples)
    signup_dates = [base_date + timedelta(days=int(d)) for d in signup_days]
    
    last_act_days = [sd + timedelta(days=int(rng.integers(0, 365))) for sd in signup_dates]
    
    # Corrupt dates: last_activity before signup
    corrupt_date_idx = rng.choice(n_samples, size=60, replace=False)
    for idx in corrupt_date_idx:
        last_act_days[idx] = signup_dates[idx] - timedelta(days=int(rng.integers(10, 90)))
        
    signup_str = [d.strftime('%Y-%m-%d') for d in signup_dates]
    last_act_str = [d.strftime('%Y-%m-%d') for d in last_act_days]
    
    # 6. Technical interaction channels
    preferred_channel = rng.choice(['Mobile App', 'Online Banking', 'Branch', 'Telephone', None],
                                   p=[0.52, 0.31, 0.11, 0.04, 0.02], size=n_samples)
    device_type = rng.choice(['iOS', 'Android', 'Windows', 'MacOS', 'Linux'],
                             p=[0.44, 0.38, 0.12, 0.05, 0.01], size=n_samples)
    
    # CSAT score (1 to 10)
    csat = np.clip(np.round(rng.normal(loc=7.6, scale=1.8, size=n_samples), 1), 1.0, 10.0)
    
    # 7. Ground Truth Default Risk Target (~15.2% True Positive Rate)
    # Logit calculation linking latent risk to features
    # Higher debt/income, lower credit score, more late payments -> higher default probability
    dti_ratio = np.where(annual_income > 0, debt / (annual_income + 1.0), 2.0)
    z = (-2.8 
         + 1.8 * (dti_ratio > 0.45) 
         - 0.007 * (np.clip(credit_score, 300, 850) - 600)
         + 0.55 * late_payments
         + 0.18 * support_calls
         - 0.000015 * np.clip(annual_income, 0, 500000)
         + 0.12 * (customer_segment == 'Bronze')
         - 0.35 * (customer_segment == 'Platinum'))
    
    prob_default = 1.0 / (1.0 + np.exp(-z))
    default_risk = rng.binomial(n=1, p=np.clip(prob_default, 0.001, 0.999), size=n_samples)
    
    # Assemble DataFrame
    df = pd.DataFrame({
        'customer_id': customer_ids,
        'age': age,
        'gender': genders,
        'education': education_levels,
        'employment_type': employment_type,
        'annual_income': annual_income,
        'monthly_income': monthly_income,
        'monthly_spend': monthly_spend,
        'account_balance': account_balance,
        'debt': debt,
        'loan_amount': loan_amount,
        'credit_score': credit_score,
        'employment_years': employment_years,
        'city': city,
        'customer_segment': customer_segment,
        'account_age_months': account_age_months,
        'num_transactions': num_transactions,
        'avg_transaction_value': avg_transaction_value,
        'support_calls': support_calls,
        'late_payments': late_payments,
        'discount_rate': discount_rate,
        'signup_date': signup_str,
        'last_activity_date': last_act_str,
        'preferred_channel': preferred_channel,
        'device_type': device_type,
        'customer_satisfaction': csat,
        'default_risk': default_risk
    })
    
    # Inject systematic Missing Values (MAR & MCAR)
    # Income missing in 4.5% of records
    null_inc_idx = rng.choice(n_samples, size=int(n_samples * 0.045), replace=False)
    df.loc[null_inc_idx, 'annual_income'] = np.nan
    
    # Credit score missing in 3.8% of records
    null_cs_idx = rng.choice(n_samples, size=int(n_samples * 0.038), replace=False)
    df.loc[null_cs_idx, 'credit_score'] = np.nan
    
    # Debt missing in 2.5% of records
    null_debt_idx = rng.choice(n_samples, size=int(n_samples * 0.025), replace=False)
    df.loc[null_debt_idx, 'debt'] = np.nan
    
    # CSAT missing in 8.2% of records
    null_csat_idx = rng.choice(n_samples, size=int(n_samples * 0.082), replace=False)
    df.loc[null_csat_idx, 'customer_satisfaction'] = np.nan
    
    # Inject 350 exact duplicate rows
    dup_indices = rng.choice(n_samples, size=350, replace=False)
    duplicates = df.iloc[dup_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # Shuffle dataframe
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df

# Generate Master Dataset
df_raw = generate_master_credit_dataset(n_samples=65000, seed=RANDOM_STATE)
print(f"Master Dataset Generated Successfully: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
print(f"Target Distribution (default_risk):\\n{df_raw['default_risk'].value_counts(normalize=True).round(4).to_dict()}")
df_raw.head(3)
"""))

    # Markdown: Section 6 - Raw Data Audit Functions
    cells.append(('markdown', """---

## 6. Raw Data Audit: Vectorized Diagnostic Tooling

In production environments, automated diagnostic profiling must execute reliably across high-dimensional data without memory bloat. We define four professional audit functions:
1. `profile_dataframe(df)`: High-level architectural overview (dimensions, memory consumption, duplicate rates, data type counts).
2. `missing_data_report(df)`: Column-level missingness profiling (raw null counts, percentages, zero counts, and mechanism classification).
3. `categorical_report(df)`: Cardinality, mode frequencies, rare level counts ($< 1\\%$) and formatting anomalies.
4. `numerical_report(df)`: Parametric and non-parametric summary statistics, percentiles, skewness, kurtosis, and boundary anomalies.
"""))

    # Code Cell: Audit Functions Definition & Execution
    cells.append(('code', """# ==============================================================================
# PROFESSIONAL DATA AUDIT FUNCTIONS
# ==============================================================================
def profile_dataframe(df):
    \"\"\"Produce an architectural executive profile of a pandas DataFrame.\"\"\"
    mem_bytes = df.memory_usage(deep=True).sum()
    mem_mb = mem_bytes / (1024 * 1024)
    exact_duplicates = df.duplicated().sum()
    id_col = 'customer_id' if 'customer_id' in df.columns else df.columns[0]
    id_duplicates = df.duplicated(subset=[id_col]).sum() if id_col in df.columns else 0
    
    profile = {
        "Total Rows": f"{len(df):,}",
        "Total Columns": len(df.columns),
        "Memory Footprint": f"{mem_mb:.2f} MB",
        "Exact Duplicate Rows": f"{exact_duplicates:,} ({exact_duplicates / len(df) * 100:.2f}%)",
        "Duplicate Primary Keys": f"{id_duplicates:,} ({id_duplicates / len(df) * 100:.2f}%)",
        "Numeric Features": len(df.select_dtypes(include=[np.number]).columns),
        "Categorical/Object Features": len(df.select_dtypes(include=['object', 'category']).columns),
        "Datetime Features": len(df.select_dtypes(include=['datetime']).columns),
        "Total Missing Cells": f"{df.isna().sum().sum():,} ({df.isna().sum().sum() / (df.shape[0] * df.shape[1]) * 100:.2f}%)"
    }
    return pd.DataFrame(list(profile.items()), columns=["Metric", "Value"])

def missing_data_report(df):
    \"\"\"Generate a detailed missing data audit across all columns.\"\"\"
    total_rows = len(df)
    null_counts = df.isna().sum()
    null_pct = (null_counts / total_rows) * 100
    zero_counts = (df == 0).sum(numeric_only=False)
    dtypes = df.dtypes
    
    report = pd.DataFrame({
        "DataType": dtypes,
        "MissingCount": null_counts,
        "MissingPct": null_pct,
        "ZeroCount": zero_counts,
        "ZeroPct": (zero_counts / total_rows) * 100,
        "Cardinality": df.nunique(dropna=True)
    })
    report = report[report["MissingCount"] > 0].sort_values(by="MissingPct", ascending=False)
    return report

def categorical_report(df):
    \"\"\"Analyze categorical feature cardinality, dominant modes, and rare categories.\"\"\"
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    records = []
    
    for col in cat_cols:
        series = df[col].dropna()
        n_unique = series.nunique()
        val_counts = series.value_counts(normalize=True)
        top_mode = val_counts.index[0] if len(val_counts) > 0 else "N/A"
        top_mode_freq = val_counts.iloc[0] * 100 if len(val_counts) > 0 else 0.0
        
        # Rare categories appearing in less than 1% of non-null records
        rare_cats = val_counts[val_counts < 0.01].index.tolist()
        rare_count = len(rare_cats)
        rare_total_pct = val_counts[val_counts < 0.01].sum() * 100
        
        records.append({
            "Feature": col,
            "Cardinality": n_unique,
            "DominantMode": str(top_mode)[:20],
            "ModeFrequencyPct": top_mode_freq,
            "RareCategoriesCount (<1%)": rare_count,
            "RareCategoriesMassPct": rare_total_pct
        })
        
    return pd.DataFrame(records).sort_values(by="Cardinality", ascending=False)

def numerical_report(df):
    \"\"\"Generate parametric and non-parametric statistical summary for numerical columns.\"\"\"
    num_cols = df.select_dtypes(include=[np.number]).columns
    records = []
    
    for col in num_cols:
        series = df[col].dropna()
        if len(series) == 0:
            continue
        
        col_mean = series.mean()
        col_std = series.std()
        col_median = series.median()
        col_iqr = series.quantile(0.75) - series.quantile(0.25)
        col_skew = series.skew()
        col_kurt = series.kurtosis()
        col_min = series.min()
        col_max = series.max()
        
        records.append({
            "Feature": col,
            "Mean": col_mean,
            "Std": col_std,
            "Median": col_median,
            "IQR": col_iqr,
            "Min": col_min,
            "Max": col_max,
            "Skewness": col_skew,
            "Kurtosis": col_kurt
        })
        
    return pd.DataFrame(records).sort_values(by="Skewness", ascending=False, key=abs)

# Execute Data Audits
print("--- DATAFRAME ARCHITECTURAL PROFILE ---")
print(profile_dataframe(df_raw).to_string(index=False))

print("\\n--- MISSING DATA AUDIT (COLUMNS WITH NULLS) ---")
print(missing_data_report(df_raw).to_string())

print("\\n--- CATEGORICAL CARDINALITY & RARE LEVEL AUDIT ---")
print(categorical_report(df_raw).to_string(index=False))

print("\\n--- NUMERICAL DISTRIBUTION & SKEWNESS REPORT ---")
print(numerical_report(df_raw).head(10).to_string(index=False))
"""))

    # Markdown: Section 7 - Data Quality Gate
    cells.append(('markdown', """---

## 7. The Production Data Quality Gate

A **Data Quality Gate** is a deterministic verification layer that intercepts data payloads before any model ingestion or transformation pipeline occurs. It evaluates data against a rigorous operational contract spanning five dimensions:
1. **Structural Quality**: Verifies expected schema presence, column naming, expected data types, and non-empty batch volume.
2. **Completeness Quality**: Verifies that overall missingness does not exceed mission-critical thresholds ($< 15\\%$ column-level).
3. **Validity Quality**: Enforces domain boundaries (e.g., $18 \\le \\text{Age} \\le 100$, $\\text{Income} \\ge 0$, $300 \\le \\text{CreditScore} \\le 850$).
4. **Consistency Quality**: Validates cross-column relational constraints (e.g., $\\text{last\\_activity\\_date} \\ge \\text{signup\\_date}$).
5. **Uniqueness Quality**: Ensures zero exact duplicate records and enforces primary key integrity.

### **Gate Decision Hierarchy**
- `PASS`: All criteria met; pipeline execution proceeds automatically.
- `WARNING`: Non-fatal anomalies detected (e.g., minor rare categories or negligible missingness); execution proceeds with alerts dispatched to MLOps monitors.
- `FAIL`: Fatal integrity violation (e.g., missing critical target, corrupted primary keys $> 5\\%$, negative income violations $> 1\\%$); execution halts immediately to prevent downstream model failure.
"""))

    # Code Cell: Data Quality Gate Class & Execution
    cells.append(('code', """# ==============================================================================
# FORMAL PRODUCTION DATA QUALITY GATE
# ==============================================================================
class DataQualityGate:
    \"\"\"
    Production Data Quality Gate enforcing Structural, Completeness,
    Validity, Consistency, and Uniqueness integrity constraints.
    \"\"\"
    def __init__(self, expected_columns, required_ranges=None, max_missing_pct=15.0):
        self.expected_columns = set(expected_columns)
        self.required_ranges = required_ranges or {}
        self.max_missing_pct = max_missing_pct
        self.audit_log_ = []

    def evaluate(self, df):
        self.audit_log_ = []
        overall_status = "PASS"
        
        # 1. Structural Checks
        curr_cols = set(df.columns)
        missing_cols = self.expected_columns - curr_cols
        extra_cols = curr_cols - self.expected_columns
        
        if missing_cols:
            self.audit_log_.append({"Dimension": "Structural", "Rule": "Expected Columns Presence",
                                    "Status": "FAIL", "Details": f"Missing required columns: {missing_cols}"})
            overall_status = "FAIL"
        else:
            self.audit_log_.append({"Dimension": "Structural", "Rule": "Expected Columns Presence",
                                    "Status": "PASS", "Details": f"All {len(self.expected_columns)} expected columns present."})
            
        if extra_cols:
            self.audit_log_.append({"Dimension": "Structural", "Rule": "Unexpected Column Detection",
                                    "Status": "WARNING", "Details": f"Payload contains extra columns: {extra_cols}"})
            if overall_status != "FAIL": overall_status = "WARNING"
            
        if len(df) == 0:
            self.audit_log_.append({"Dimension": "Structural", "Rule": "Non-Empty Row Count",
                                    "Status": "FAIL", "Details": "Input dataframe contains 0 rows."})
            return "FAIL", pd.DataFrame(self.audit_log_)

        # 2. Completeness Checks
        null_pcts = (df.isna().sum() / len(df)) * 100
        severe_nulls = null_pcts[null_pcts > self.max_missing_pct]
        if not severe_nulls.empty:
            self.audit_log_.append({"Dimension": "Completeness", "Rule": f"Missingness < {self.max_missing_pct}%",
                                    "Status": "FAIL", "Details": f"Columns exceed null threshold: {severe_nulls.to_dict()}"})
            overall_status = "FAIL"
        else:
            self.audit_log_.append({"Dimension": "Completeness", "Rule": f"Missingness < {self.max_missing_pct}%",
                                    "Status": "PASS", "Details": "All columns within acceptable missingness limits."})

        # 3. Validity Checks (Domain Bounds)
        validity_issues = []
        for col, (min_v, max_v) in self.required_ranges.items():
            if col in df.columns:
                valid_series = df[col].dropna()
                out_of_bounds = (valid_series < min_v) | (valid_series > max_v)
                if out_of_bounds.any():
                    count = out_of_bounds.sum()
                    pct = count / len(df) * 100
                    validity_issues.append(f"{col}: {count} violations ({pct:.2f}%) outside [{min_v}, {max_v}]")
                    
        if validity_issues:
            self.audit_log_.append({"Dimension": "Validity", "Rule": "Numeric Domain Boundaries",
                                    "Status": "WARNING", "Details": "; ".join(validity_issues)})
            if overall_status != "FAIL": overall_status = "WARNING"
        else:
            self.audit_log_.append({"Dimension": "Validity", "Rule": "Numeric Domain Boundaries",
                                    "Status": "PASS", "Details": "All checked numerical columns conform to valid bounds."})

        # 4. Consistency Checks (Cross-Column & Temporal)
        if 'signup_date' in df.columns and 'last_activity_date' in df.columns:
            try:
                signups = pd.to_datetime(df['signup_date'], errors='coerce')
                last_acts = pd.to_datetime(df['last_activity_date'], errors='coerce')
                date_violations = (last_acts < signups).sum()
                if date_violations > 0:
                    self.audit_log_.append({"Dimension": "Consistency", "Rule": "Temporal Chronology",
                                            "Status": "WARNING", 
                                            "Details": f"{date_violations} records have last_activity_date < signup_date."})
                    if overall_status != "FAIL": overall_status = "WARNING"
                else:
                    self.audit_log_.append({"Dimension": "Consistency", "Rule": "Temporal Chronology",
                                            "Status": "PASS", "Details": "Temporal sequences strictly chronological."})
            except Exception as e:
                self.audit_log_.append({"Dimension": "Consistency", "Rule": "Date Parsing",
                                        "Status": "WARNING", "Details": f"Date parsing encountered errors: {e}"})

        # 5. Uniqueness Checks
        exact_dups = df.duplicated().sum()
        if exact_dups > 0:
            self.audit_log_.append({"Dimension": "Uniqueness", "Rule": "Zero Exact Duplicates",
                                    "Status": "WARNING", "Details": f"Detected {exact_dups} exact duplicate rows."})
            if overall_status != "FAIL": overall_status = "WARNING"
        else:
            self.audit_log_.append({"Dimension": "Uniqueness", "Rule": "Zero Exact Duplicates",
                                    "Status": "PASS", "Details": "No duplicate rows detected."})
            
        return overall_status, pd.DataFrame(self.audit_log_)

# Define Production Contract
expected_credit_columns = [
    'customer_id', 'age', 'gender', 'education', 'employment_type', 'annual_income',
    'monthly_income', 'monthly_spend', 'account_balance', 'debt', 'loan_amount',
    'credit_score', 'employment_years', 'city', 'customer_segment', 'account_age_months',
    'num_transactions', 'avg_transaction_value', 'support_calls', 'late_payments',
    'discount_rate', 'signup_date', 'last_activity_date', 'preferred_channel',
    'device_type', 'customer_satisfaction', 'default_risk'
]

domain_boundaries = {
    'age': (18, 100),
    'annual_income': (0, 2000000),
    'credit_score': (300, 850)
}

quality_gate = DataQualityGate(
    expected_columns=expected_credit_columns,
    required_ranges=domain_boundaries,
    max_missing_pct=15.0
)

gate_status, audit_results = quality_gate.evaluate(df_raw)
print(f"==================================================")
print(f"DATA QUALITY GATE STATUS: [{gate_status}]")
print(f"==================================================")
print(audit_results.to_string(index=False))
"""))

    return cells
