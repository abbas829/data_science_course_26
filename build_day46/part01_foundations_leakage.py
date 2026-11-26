"""
part01_foundations_leakage.py - Sections 1 to 12
Curriculum Context, Learning Objectives, What is Preprocessing, EDA vs Preprocessing,
Raw vs Model Data, Pipeline Workflow, Data Leakage Deep Dive, Simple Leakage Example,
Fit vs Transform, Train/Val/Test Data, Data Splitting, Stratified Splitting, Non-Random Splitting.
"""

def get_cells():
    cells = []

    # Title & Curriculum Header
    cells.append(('markdown', """# Week 7 — Day 46: Data Preprocessing Foundations
## Phase 5: Machine Learning & Preprocessing Foundations (Transition from Phase 4)

---

### Curriculum Context & Navigation
You have successfully completed:
* **Days 34–36**: High-Performance Numerical Computing with NumPy
* **Days 37–41**: Advanced Tabular Data Manipulation & Transformation with Pandas
* **Day 42**: DateTime Intelligence, Time-Series Foundations & Temporal Feature Extraction
* **Day 43**: Advanced Statistical Analysis & Hypothesis Testing
* **Day 44**: Professional Exploratory Data Analysis (EDA) & Data Auditing
* **Day 45**: Advanced Data Visualization & Analytical Storytelling

Welcome to **Phase 5: Data Preprocessing**! In Phase 4, your primary goal was exploratory: understanding patterns, generating hypotheses, and visualizing relationships. Now, we shift to **engineering**: preparing raw, messy, heterogeneous datasets into mathematically valid, statistically consistent, and leakage-free arrays ready for predictive machine learning algorithms.

---

### The Central Preprocessing Workflow
```text
Raw Analytical Data
       │
       ▼
Business / ML Objective
       │
       ▼
Data Audit & Quality Inspection
       │
       ▼
Train / Validation / Test Strategy (Split BEFORE Learning!)
       │
       ▼
Prevent Data Leakage (Enforce Boundary Walls)
       │
       ▼
Separate Features (X) and Target (y)
       │
       ▼
Identify Feature Types (Numeric, Nominal, Ordinal, Datetime, Binary, ID)
       │
       ▼
Fit Preprocessing Transformers ONLY on Training Data
       │
       ▼
Transform Validation / Test / Production Data Using Learned State
       │
       ▼
Validate Output Dimensions, Types, and Statistics
       │
       ▼
Reliable Model-Ready Matrix
```
"""))

    # Section 1: Learning Objectives
    cells.append(('markdown', """## 1. Day 46 Learning Objectives

By the end of this intensive hands-on lab, you will master:
1. **The Essence of Preprocessing**: Define data preprocessing rigorously and explain why it is distinct from exploratory analysis and ad-hoc cleaning.
2. **The Preprocessing Lifecycle**: Map every transformation step from raw database extraction to feature ingestion.
3. **Data Leakage Mastery**: Define direct, train-test, temporal, and group leakage, diagnosing subtle bugs before models reach production.
4. **Fit vs. Transform**: Articulate the profound mathematical distinction between *learning parameters* ($\mu, \sigma, \text{vocab}$) and *applying transformations*.
5. **Train / Validation / Test Splitting**: Implement unbiased partitioning strategies and explain the distinct roles of each subset.
6. **Stratified Splitting**: Apply stratified sampling to preserve critical class distributions in imbalanced classification tasks.
7. **Entity & Temporal Splitting**: Recognize when random splitting causes catastrophic leakage in longitudinal and group data.
8. **Feature Type Taxonomy**: Categorize features into continuous numerical, discrete numerical, nominal categorical, ordinal categorical, binary flags, datetime stamps, and entity identifiers.
9. **Missing Value Imputation**: Compare mean, median, mode, constant, and indicator imputation, understanding when each is statistically justified.
10. **Categorical Normalization & Inconsistency Resolution**: Standardize messy text categories before feeding them to encoders.
11. **Nominal vs. Ordinal Encoding**: Implement `OneHotEncoder` safely with `handle_unknown='ignore'` and map ordered categories with `OrdinalEncoder`.
12. **Numerical Scaling**: Formulate and apply `StandardScaler`, `MinMaxScaler`, and `RobustScaler`, identifying algorithm sensitivity (KNN/SVM vs. Decision Trees).
13. **Distribution Transformation**: Compress extreme right-skew using `np.log1p()`, `PowerTransformer` (Box-Cox & Yeo-Johnson), and `QuantileTransformer`.
14. **Datetime Engineering**: Extract cyclical and calendar features from timestamp variables.
15. **scikit-learn Pipeline Architecture**: Compose modular `Pipeline` steps that prevent data leakage automatically.
16. **ColumnTransformer Composition**: Route heterogeneous data columns through independent transformation branches.
17. **Transformed Feature Introspection**: Recover post-transformation column names via `get_feature_names_out()`.
18. **Sparse vs. Dense Matrix Optimization**: Balance memory consumption against algorithm constraints during one-hot encoding.
19. **Automated Sanity Validation**: Build reusable pre-flight check suites that verify output dimensions, null-counts, and data types.
20. **Production Pipeline Engineering**: Assemble an end-to-end, leak-free preprocessing system for a 30,000+ record credit default dataset.
"""))

    # Section 2: What is Data Preprocessing?
    cells.append(('markdown', """## 2. What is Data Preprocessing?

> **Formal Definition:**
> **Data preprocessing** is the systematic, deterministic transformation of raw, uncurated data into a consistent, valid, and model-ready mathematical representation while strictly preserving the signal required for the downstream analytical or machine learning objective.

### Why Preprocessing is NOT Simply "Cleaning Data"
Beginner practitioners often conflate "data cleaning" with "data preprocessing." They are fundamentally different stages:

```text
+--------------------------------------------------------------------------------------------------+
|                                    RAW DATA COMPLEXITY                                           |
+--------------------------------------------------------------------------------------------------+
   │
   ▼
[ DATA CLEANING ] (Day 38-41)
   • Correct typo errors ("N.Y." -> "New York")
   • Drop corrupted records (negative ages, impossible dates)
   • Deduplicate accidental database re-inserts
   • Result: Human-readable, accurate analytical table
   │
   ▼
[ DATA PREPROCESSING ] (Day 46)
   • Numerical Imputation: Estimating unobserved values via training distributions
   • Categorical Encoding: Mapping string labels to orthogonal vectors or calibrated ranks
   • Feature Scaling: Harmonizing disparate physical scales ($ vs. Years)
   • Skewness Transformation: Stabilizing non-constant variance for linear algorithms
   • Leakage Isolation: Enforcing strict epistemological walls between train and test
   • Result: Machine-readable numeric tensor / matrix optimized for loss convergence
```

Linear models, neural networks, support vector machines, and distance-based clustering algorithms compute dot products and Euclidean distances ($d = \\sqrt{\\sum (x_i - y_i)^2}$). If input features are strings, contain NaN voids, or have scales differing by orders of magnitude (e.g., Annual Income in \\$100,000s vs. Number of Children in units), the loss surfaces become severely distorted, and optimization algorithms will either fail to converge or allocate 99.9% of model weight to the feature with the largest raw magnitude.
"""))

    # Code cell: Imports & Environment Setup
    cells.append(('code', """# Standard Library and Core Data Science Stack Setup
import sys
import os
import io
import time
import math
from pathlib import Path
from datetime import datetime, timedelta
import warnings

# Suppress non-critical warnings for clean output
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configure scikit-learn display configuration
import sklearn
from sklearn import set_config
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    OneHotEncoder, OrdinalEncoder, PowerTransformer, QuantileTransformer
)
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Set modern plotting aesthetics and reproducible seed
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 100
set_config(display="diagram")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print(f"Environment Verification:")
print(f"  * Python Version : {sys.version.split()[0]}")
print(f"  * NumPy Version  : {np.__version__}")
print(f"  * Pandas Version : {pd.__version__}")
print(f"  * Scikit-Learn   : {sklearn.__version__}")
"""))

    # Section 3: EDA vs Preprocessing
    cells.append(('markdown', """## 3. EDA vs. Preprocessing: Two Distinct Disciplines

During Day 44 (Professional EDA) and Day 45 (Data Visualization), your goal was *epistemic discovery*: diagnosing distributions, spotting anomalies, and forming intuitive hypotheses.

In Day 46 Preprocessing, your goal is *mathematical formulation*: establishing a reproducible, immutable functional pipeline $f(X)$ that transforms raw observation vectors into model inputs.

| Dimension | Exploratory Data Analysis (EDA) | Data Preprocessing |
| :--- | :--- | :--- |
| **Primary Goal** | Understand structure, anomalies & patterns | Transform data into model-ready mathematical features |
| **Audience** | Human stakeholders, analysts, researchers | Machine learning estimators & optimization routines |
| **Execution Mindset** | Interactive, creative, iterative, diagnostic | Deterministic, leak-free, modular, automated |
| **Dataset Treatment** | Analyzes the entire dataset as an aggregate | Strictly separates Training from Holdout/Test |
| **Output Artifact** | Visualizations, summary tables, insights | Clean numeric matrices, fitted transformer objects |
| **Missing Values** | Asks *why* values are missing (MCAR/MAR/MNAR) | Imputes values using training statistics without leakage |
| **Outliers** | Investigates root cause (data error vs. signal) | Scales robustly or applies power transforms |
| **Deployment Role** | Run once during discovery & model framing | Embedded permanently into the production scoring service |

```text
EDA informs the Preprocessing Strategy.
Preprocessing executes the transformation.
```
"""))

    # Section 4: Raw Data vs Model Data
    cells.append(('markdown', """## 4. Raw Analytical Data vs. Model-Ready Representation

Consider a typical customer credit record retrieved from an operational transactional database:

### Raw Representation
```text
Customer_ID : "CUST-90812"              (String identifier - no predictive ordering)
Age         : 34                         (Continuous numeric integer)
Income      : $82,500.00                 (Continuous numeric currency, heavily right-skewed)
City        : "Lahore"                   (Nominal categorical string)
Gender      : "Male"                     (Binary string)
Education   : "Bachelor"                 (Ordinal categorical string)
App_Date    : "2024-03-15 14:22:10"      (ISO timestamp)
Purchased   : 1                          (Binary classification target)
```

Can we pass this raw record directly into `LogisticRegression()`, `LinearRegression()`, `KNeighborsClassifier()`, or `SVC()`?
**Absolutely not.** The Python runtime will immediately raise `ValueError: could not convert string to float: 'Lahore'`.

### Transformed Model-Ready Representation
To be consumed by machine learning algorithms, every feature must be projected into continuous or binary real numbers $\\mathbb{R}$:
```text
Age_scaled         : -0.4281   (Standardized: z = (34 - 39.5) / 12.8)
Income_log_scaled  :  0.8914   (Log-transformed then scaled to zero-mean, unit-variance)
City_Lahore        :  1.0      (One-Hot Indicator)
City_Islamabad     :  0.0      (One-Hot Indicator)
City_Karachi       :  0.0      (One-Hot Indicator)
Gender_Male        :  1.0      (Binary dummy)
Education_Rank     :  2.0      (Ordinal mapped: High School=1, Bachelor=2, Master=3, PhD=4)
App_DayOfWeek      :  4        (Extracted calendar feature: Friday)
App_Month          :  3        (Extracted calendar feature: March)
```

Let us demonstrate this concretely in code:
"""))

    # Code cell: Raw vs Model Data demo
    cells.append(('code', """# Concrete Demonstration: Raw DataFrame to Model-Ready Feature Matrix
demo_raw_df = pd.DataFrame({
    'customer_id': ['CUST-001', 'CUST-002', 'CUST-003', 'CUST-004'],
    'age': [25, 45, 35, 50],
    'income': [45000.0, 120000.0, 75000.0, 160000.0],
    'city': ['Lahore', 'Karachi', 'Islamabad', 'Lahore'],
    'education': ['Bachelor', 'Master', 'High School', 'PhD'],
    'has_default': [0, 1, 0, 0]
})

print("--- 1. RAW ANALYTICAL DATA (Human-Readable) ---")
display(demo_raw_df)

# Constructing model-ready numeric representation manually for intuition
demo_scaler = StandardScaler()
demo_ohe = OneHotEncoder(sparse_output=False)
demo_ord = OrdinalEncoder(categories=[['High School', 'Bachelor', 'Master', 'PhD']])

scaled_num = demo_scaler.fit_transform(demo_raw_df[['age', 'income']])
encoded_city = demo_ohe.fit_transform(demo_raw_df[['city']])
encoded_edu = demo_ord.fit_transform(demo_raw_df[['education']])

model_ready_matrix = np.hstack([scaled_num, encoded_city, encoded_edu, demo_raw_df[['has_default']].values])
model_cols = (
    ['age_std', 'income_std'] + 
    [f"city_{c}" for c in demo_ohe.categories_[0]] + 
    ['education_rank', 'has_default']
)

demo_model_df = pd.DataFrame(model_ready_matrix, columns=model_cols)
print("\\n--- 2. MODEL-READY MATRIX (Machine-Readable Array: Float64) ---")
display(demo_model_df)
"""))

    # Section 5: Preprocessing Pipeline
    cells.append(('markdown', """## 5. The Professional Preprocessing Pipeline

A preprocessing pipeline is not a loose collection of random scripts; it is a rigorous, directed acyclic graph (DAG) of transformations.

```text
+─────────────────────────────────────────────────────────────────────────────+
│                       RAW ENTERPRISE DATASET (df)                           │
+─────────────────────────────────────────────────────────────────────────────+
                                       │
                                       ▼
                       [ STAGE 1: COMPREHENSIVE DATA AUDIT ]
             Identify missing rates, dtypes, cardinality, target variable
                                       │
                                       ▼
                     [ STAGE 2: TRAIN / TEST PARTITIONING ]
                 Split BEFORE computing ANY summary statistics!
                      ├── X_train, y_train (80%)
                      └── X_test,  y_test  (20% - Sealed holdout vault)
                                       │
                                       ▼
                    [ STAGE 3: FEATURE TAXONOMY CLASSIFICATION ]
             Separate features by their intrinsic mathematical nature:
             ├── Identifiers (Drop or retain for entity tracking)
             ├── Continuous Numeric (Age, Income, Credit Score, Debt Ratio)
             ├── Discrete Numeric (Account counts, Year counts)
             ├── Nominal Categorical (City, Channel, Marital Status)
             ├── Ordinal Categorical (Education, Risk Grade)
             ├── Binary Indicators (Has Previous Default: 0/1)
             └── Datetime Timestamps (Application Date)
                                       │
                                       ▼
              [ STAGE 4: PARALLEL PREPROCESSING BRANCHES (TRAIN ONLY) ]
      ┌───────────────────────────────┼──────────────────────────────┐
      ▼                               ▼                              ▼
 [NUMERIC BRANCH]            [CATEGORICAL BRANCH]           [DATETIME BRANCH]
  Median Imputation           Most Frequent / Missing        Calendar Extraction
  Yeo-Johnson / Log           One-Hot Encoding (OHE)         Cyclical Sine/Cosine
  Robust / Standard Scaling   Drop First / Unknown='ignore'  Drop Raw Timestamps
      │                               │                              │
      └───────────────────────────────┼──────────────────────────────┘
                                       │
                                       ▼
                     [ STAGE 5: HORIZONTAL CONCATENATION ]
           Combined ColumnTransformer yields single float64 array
                                       │
                                       ▼
                 [ STAGE 6: TRANSFORM TEST SET USING TRAIN STATS ]
            X_test_transformed = column_transformer.transform(X_test)
                                       │
                                       ▼
                     [ STAGE 7: SANITY CHECKS & VERIFICATION ]
              Verify 0 nulls, matching columns, finite values
```
"""))

    # Section 6: Most Important Concept - Data Leakage
    cells.append(('markdown', """## 6. The Cardinal Sin of Machine Learning: Data Leakage

> **Formal Definition:**
> **Data leakage** (also known as *information leakage* or *target leakage*) occurs when information from outside the training dataset (such as the target variable or test/validation holdout samples) is inadvertently allowed to influence feature creation, parameter fitting, or model training.

When data leakage occurs:
* Your training loss and validation metrics look artificially spectacular ($R^2 = 0.999$, $\\text{ROC-AUC} = 0.998$).
* Stakeholders approve the model for production with great excitement.
* In production, the model encounters truly unseen records without the leaked signal and suffers a catastrophic collapse in performance.

### The Four Major Taxonomies of Data Leakage

```text
                               DATA LEAKAGE TAXONOMY
                                         │
    ┌────────────────────┬───────────────┴───────────────┬────────────────────┐
    ▼                    ▼                               ▼                    ▼
[DIRECT LEAKAGE]  [TRAIN-TEST LEAKAGE]          [TEMPORAL LEAKAGE]    [GROUP LEAKAGE]
Target proxy in   Global preprocessing           Future information    Same entity in
input features.   before splitting.             predicting past.      both Train & Test.
```

#### 1. Direct Target Leakage
A feature is included in $X$ that directly embeds the outcome $y$, or could only exist *after* the outcome occurred.
* *Example in Credit Default:* Including `collection_fee_paid` or `account_charged_off_date` as a predictor for `target_default`. Customers only pay collection fees *after* defaulting!
* *Example in Medical Diagnosis:* Including `post_op_recovery_time_days` to predict whether a patient needs surgery.

#### 2. Train-Test Preprocessing Leakage
Fitting transformers on the entire dataset $X$ before calling `train_test_split()`.
* When you call `scaler.fit(X)` or `imputer.fit(X)` on the full dataset, the mean $\\mu$, standard deviation $\\sigma$, or median includes the test samples. The test set has contaminated the training parameters.

#### 3. Temporal (Look-Ahead) Leakage
In time-series or event-driven datasets, using information from $t + 1$ to predict an outcome at time $t$.
* Randomly splitting time-stamped transactions: The model trains on transactions from December 2024 to predict transactions in January 2024. In real life, you cannot look into the future!

#### 4. Group / Entity Leakage
When multiple observations belong to the same underlying entity (e.g., patient, customer, device), and records from that entity are distributed across both train and test splits.
* The model simply memorizes the entity's idiosyncrasies rather than learning generalizable patterns.
"""))

    # Section 7: Simple Data Leakage Example
    cells.append(('markdown', """## 7. Simple Data Leakage Example: Wrong vs. Right

Let us create a clear, mathematically undeniable demonstration of preprocessing leakage using a synthetic dataset with a distinct outlier in the test set.

### The Flawed (Leaky) Workflow:
```python
# CATASTROPHIC LEAKAGE:
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)   # Learned mean and std from ALL data (including test!)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```

### The Correct (Leak-Free) Workflow:
```python
# LEAK-FREE:
X_train, X_test, y_train, y_test = train_test_split(X, y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # Learned ONLY from training records!
X_test_scaled  = scaler.transform(X_test)       # Evaluated using training parameters!
```

Let us observe how the learned parameters differ:
"""))

    # Code cell: Simple leakage demo
    cells.append(('code', """# Numerical Demonstration: Parameter Contamination via Data Leakage
# Imagine a feature X with 10 records. The 10th record is a future test record with an extreme value.
X_synthetic = np.array([[10.0], [12.0], [11.0], [13.0], [10.5], [11.5], [12.5], [11.0], [12.0], [150.0]])
# Assume index 0-7 are Training records, index 8-9 are Test records (record 9 is the extreme 150.0)
train_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7])
test_idx = np.array([8, 9])

X_tr_raw = X_synthetic[train_idx]
X_te_raw = X_synthetic[test_idx]

# --- THE WRONG (LEAKY) WAY ---
leaky_scaler = StandardScaler()
X_all_leaky_scaled = leaky_scaler.fit_transform(X_synthetic)
leaky_mean = leaky_scaler.mean_[0]
leaky_std = np.sqrt(leaky_scaler.var_[0])
X_tr_leaky = X_all_leaky_scaled[train_idx]
X_te_leaky = X_all_leaky_scaled[test_idx]

# --- THE CORRECT (LEAK-FREE) WAY ---
clean_scaler = StandardScaler()
X_tr_clean = clean_scaler.fit_transform(X_tr_raw) # Fit ONLY on train!
clean_mean = clean_scaler.mean_[0]
clean_std = np.sqrt(clean_scaler.var_[0])
X_te_clean = clean_scaler.transform(X_te_raw)     # Transform test using clean train stats!

print("=" * 75)
print("DEMONSTRATION: PARAMETER CONTAMINATION IN LEAKY VS LEAK-FREE PREPROCESSING")
print("=" * 75)
print(f"True Training Data Values     : {X_tr_raw.flatten().tolist()}")
print(f"Test Data Values (Outlier!)   : {X_te_raw.flatten().tolist()}")
print("-" * 75)
print(f"LEAKY Scaler Learned Mean     : {leaky_mean:.4f}  <-- SEVERELY BIASED by test outlier (150.0)!")
print(f"CLEAN Scaler Learned Mean     : {clean_mean:.4f}  <-- Honest reflection of training distribution.")
print("-" * 75)
print(f"LEAKY Scaler Learned Std Dev  : {leaky_std:.4f}   <-- Artificially inflated variance!")
print(f"CLEAN Scaler Learned Std Dev  : {clean_std:.4f}   <-- True variance of training domain.")
print("-" * 75)
print("Transformed Training Record 0 (Raw value = 10.0):")
print(f"  * Under Leaky Scaler        : {X_tr_leaky[0][0]:.4f} (Dampened and shifted toward negative)")
print(f"  * Under Clean Scaler        : {X_tr_clean[0][0]:.4f} (Accurate z-score relative to train mean)")
print("=" * 75)
"""))

    # Section 8: Fit vs Transform
    cells.append(('markdown', """## 8. Deep Dive: `fit()` vs. `transform()` vs. `fit_transform()`

Understanding the separation between learning state and executing transformation is the cornerstone of reliable machine learning engineering.

```text
               THE LIFECYCLE OF A SCIKIT-LEARN TRANSFORMER
               
      ┌─────────────────────────────────────────────────────────┐
      │                        DATA INPUT                       │
      └─────────────────────────────────────────────────────────┘
                                   │
         ┌─────────────────────────┴─────────────────────────┐
         │                                                   │
         ▼                                                   ▼
     fit(X_train)                                     transform(X)
   [LEARN STATE]                                    [APPLY STATE]
   Calculates & stores internal                     Uses pre-computed
   parameters (attributes ending in _).             parameters to map
   Returns 'self' without altering data.            any matrix into new space.
   • Mean: scaler.mean_                             • Computes: z = (X - mean_) / scale_
   • Variance: scaler.var_                          • Maps categories to integer columns
   • Median: imputer.statistics_                    • Does NOT alter internal state!
   • Vocab: encoder.categories_
         │                                                   ▲
         └─────────────────────────┬─────────────────────────┘
                                   │
                                   ▼
                        fit_transform(X_train)
                       [ATOMIC COMBO SHORTCUT]
             Efficiently fits on X_train and returns
             transformed X_train in a single optimized pass.
             NEVER call fit_transform() on test/validation data!
```

### Transformer State Inspection
Every parameter learned by a transformer during `fit()` is permanently stored in attributes that end with a trailing underscore (e.g., `mean_`, `scale_`, `statistics_`, `categories_`). If an attribute does not end in an underscore, it was a hyperparameter passed during initialization.
"""))

    # Code cell: Inspecting transformer parameters
    cells.append(('code', """# Inspecting Transformer Internal Learned State
sample_data = pd.DataFrame({
    'income': [50000.0, 60000.0, 75000.0, 90000.0, 110000.0],
    'education': ['High School', 'Bachelor', 'Master', 'Bachelor', 'PhD']
})

num_scaler = StandardScaler()
cat_encoder = OneHotEncoder(sparse_output=False)

# Before fitting: no trailing underscore attributes exist
print("Has num_scaler been fitted yet?", hasattr(num_scaler, 'mean_'))

# Fit on training sample
num_scaler.fit(sample_data[['income']])
cat_encoder.fit(sample_data[['education']])

print("\\n--- LEARNED PARAMETERS (TRAINING STATE) ---")
print(f"num_scaler.mean_           : {num_scaler.mean_}")
print(f"num_scaler.var_            : {num_scaler.var_}")
print(f"num_scaler.scale_ (std)    : {num_scaler.scale_}")
print(f"cat_encoder.categories_   : {cat_encoder.categories_}")

# Now transform new, unseen records using this frozen state
unseen_data = pd.DataFrame({
    'income': [80000.0, 120000.0],
    'education': ['Bachelor', 'PhD']
})

scaled_unseen = num_scaler.transform(unseen_data[['income']])
encoded_unseen = cat_encoder.transform(unseen_data[['education']])

print("\\n--- TRANSFORMED UNSEEN RECORDS (Using Frozen Parameters) ---")
print(pd.DataFrame(scaled_unseen, columns=['income_scaled']))
print(pd.DataFrame(encoded_unseen, columns=cat_encoder.get_feature_names_out(['education'])))
"""))

    # Section 9: Train / Validation / Test Data
    cells.append(('markdown', """## 9. Train, Validation, and Test Partitions

To build robust, generalizable machine learning systems, data must be partitioned into mutually exclusive subsets with strict, non-negotiable responsibilities:

```text
+───────────────────────────────────────────────────────────────────────────────────────────+
│                                  FULL HISTORICAL DATASET                                  │
+───────────────────────────────────────────────────────────────────────────────────────────+
                                              │
                    ┌─────────────────────────┴─────────────────────────┐
                    ▼                                                   ▼
+─────────────────────────────────────────+         +───────────────────────────────────────+
│         DEVELOPMENT SET (80%)           │         │            TEST SET (20%)             │
+─────────────────────────────────────────+         +───────────────────────────────────────+
                    │                               │ Sealed vault. Evaluated exactly ONCE  │
         ┌──────────┴──────────┐                    │ at the end of the project lifecycle.  │
         ▼                     ▼                    │ No decisions or tuning based on test! │
+──────────────────+ +────────────────────+         +───────────────────────────────────────+
│  TRAIN SET (60%) │ │ VALIDATION (20%)   │
+──────────────────+ +────────────────────+
│ Learn parameters │ │ Tune hyperparams,  │
│ (Weights, Means, │ │ select algorithms, │
│ Encodings).      │ │ prevent overfitting│
+──────────────────+ +────────────────────+
```

### Partitioning Strategies Compared

| Setup | Partition Ratios | When to Use | Key Vulnerability |
| :--- | :--- | :--- | :--- |
| **Train / Test** | 80% / 20% or 75% / 25% | Small datasets (< 10,000 rows) or when using K-Fold Cross Validation on the training split. | If hyperparameters are repeatedly tuned to improve test score, the test set becomes contaminated! |
| **Train / Val / Test** | 60% / 20% / 20% or 70% / 15% / 15% | Medium to large datasets (> 30,000 rows) requiring extensive model exploration and hyperparameter grid tuning. | Requires sufficient total observations so that test and validation subsets remain statistically representative. |
"""))

    # Section 10: Data Splitting
    cells.append(('markdown', """## 10. Data Splitting with `train_test_split`

Scikit-learn provides `sklearn.model_selection.train_test_split` for generating reproducible random partitions.

Key Parameters:
* `test_size`: Fraction (e.g., `0.2` for 20%) or absolute record count allocated to the holdout partition.
* `random_state`: Integer seed controlling the pseudo-random shuffling algorithm. Setting a fixed integer ensures byte-for-byte reproducibility across runs.
* `shuffle`: Boolean (defaults to `True`). Controls whether data is randomly permuted before splitting.
* `stratify`: Array-like containing target labels to enforce identical target class proportions.
"""))

    # Code cell: Splitting demo
    cells.append(('code', """# Standard Train/Validation/Test Partitioning Implementation
# Simulating a dataset of 5,000 observations
sim_X = pd.DataFrame({
    'feature_a': np.random.normal(50, 15, 5000),
    'feature_b': np.random.exponential(10, 5000)
})
sim_y = pd.Series(np.random.binomial(1, 0.25, 5000), name='target')

# Step 1: Split full data into Development (80%) and Final Test (20%)
X_dev, X_test, y_dev, y_test = train_test_split(
    sim_X, sim_y, 
    test_size=0.20, 
    random_state=RANDOM_STATE, 
    stratify=sim_y
)

# Step 2: Split Development set into Train (75% of dev = 60% of total) and Validation (25% of dev = 20% of total)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, 
    test_size=0.25, 
    random_state=RANDOM_STATE, 
    stratify=y_dev
)

print("PARTITION SUMMARY:")
print(f"  * Full Dataset Total Records       : {len(sim_X):,d} (100.0%)")
print(f"  * Training Partition (X_train)     : {len(X_train):,d} ({len(X_train)/len(sim_X):.1%})")
print(f"  * Validation Partition (X_val)    : {len(X_val):,d} ({len(X_val)/len(sim_X):.1%})")
print(f"  * Final Test Partition (X_test)    : {len(X_test):,d} ({len(X_test)/len(sim_X):.1%})")
"""))

    # Section 11: Stratified Splitting
    cells.append(('markdown', """## 11. Stratified Splitting: Preserving Class Distributions

In real-world classification problems (e.g., credit default, fraud detection, rare medical pathology), target classes are often severely imbalanced (e.g., 97% Non-Default vs. 3% Default).

If you use pure random splitting, random variation can cause:
1. Significant variance in positive class frequency across splits.
2. A test set with too few minority class samples to calculate stable recall, precision, or PR-AUC metrics.

### Solution: `stratify=y`
Stratification forces the splitting algorithm to partition each class independently, guaranteeing that the target distribution in `y_train` and `y_test` matches the original population distribution down to decimal precision.
"""))

    # Code cell: Stratification comparison
    cells.append(('code', """# Comparing Unstratified vs. Stratified Splitting on Imbalanced Data
# Create an imbalanced target where only 4% are positive cases (e.g. Fraud / Default)
imbalanced_y = pd.Series(np.random.choice([0, 1], size=10000, p=[0.96, 0.04]), name='default_flag')
imbalanced_X = pd.DataFrame({'feat': np.random.randn(10000)})

# Split without stratification
X_tr_un, X_te_un, y_tr_un, y_te_un = train_test_split(
    imbalanced_X, imbalanced_y, test_size=0.20, random_state=123, stratify=None
)

# Split WITH stratification
X_tr_st, X_te_st, y_tr_st, y_te_st = train_test_split(
    imbalanced_X, imbalanced_y, test_size=0.20, random_state=123, stratify=imbalanced_y
)

strat_comparison = pd.DataFrame({
    'Original Population': [
        (imbalanced_y == 0).mean() * 100, 
        (imbalanced_y == 1).mean() * 100,
        (imbalanced_y == 1).sum()
    ],
    'Unstratified Train': [
        (y_tr_un == 0).mean() * 100, 
        (y_tr_un == 1).mean() * 100,
        (y_tr_un == 1).sum()
    ],
    'Unstratified Test': [
        (y_te_un == 0).mean() * 100, 
        (y_te_un == 1).mean() * 100,
        (y_te_un == 1).sum()
    ],
    'Stratified Train': [
        (y_tr_st == 0).mean() * 100, 
        (y_tr_st == 1).mean() * 100,
        (y_tr_st == 1).sum()
    ],
    'Stratified Test': [
        (y_te_st == 0).mean() * 100, 
        (y_te_st == 1).mean() * 100,
        (y_te_st == 1).sum()
    ]
}, index=['Class 0 (%)', 'Class 1 (%)', 'Class 1 Count (N)'])

print("STRATIFICATION IMPACT ON CLASS PROPORTIONS:")
display(strat_comparison.round(2))
"""))

    # Section 12: When Random Splitting is NOT Appropriate
    cells.append(('markdown', """## 12. When Random Splitting is NOT Appropriate

`train_test_split(shuffle=True)` is the standard default for independent and identically distributed (i.i.d.) observations. However, in three major real-world enterprise scenarios, random splitting introduces severe data leakage and invalidates model evaluation:

```text
                        NON-I.I.D. SPLITTING CHALLENGES
                                       │
         ┌─────────────────────────────┼─────────────────────────────┐
         ▼                             ▼                             ▼
   [TEMPORAL DATA]               [GROUPED ENTITIES]           [PANEL / REPEATED]
Time-series, transactions,    Patients with multiple visits,  Longitudinal customer
market prices, logs.          customers with multi-loans.     quarterly snapshots.
         │                             │                             │
   [LEAKAGE DANGER]              [LEAKAGE DANGER]              [LEAKAGE DANGER]
Future records train models   Model memorizes individual    Model memorizes customer
predicting past events.       entity phenotypes.            baseline trajectory.
         │                             │                             │
    [SOLUTION]                    [SOLUTION]                    [SOLUTION]
Temporal Cutoff Split         GroupKFold / GroupSplit       Entity-Level Split
(Train: Jan-Oct; Test: Nov)   (All visits for ID in one)    (Unique IDs strictly partitioned)
```

### Concrete Decision Matrix:
1. **Time-Series / Event Stream**: Split on a fixed timestamp date threshold ($T_{\\text{split}}$). Train on $t \\le T_{\\text{split}}$, test on $t > T_{\\text{split}}$.
2. **Entity / Patient / Customer ID**: Group split. Ensure that all rows belonging to `customer_id = 1042` reside strictly in Train OR strictly in Test, never across both.
3. **Hierarchical / Spatial**: Spatial block splitting. Train on North Region, test on South Region to evaluate spatial generalizability.
"""))

    return cells
