"""part01_structure_and_datasets.py
Week 11 Day 72 - Part 01:
Title, Learning Objectives, Prerequisites, Table of Contents, Workflow Architecture,
and Dataset Synthesis (Regression & Classification) with Initial Exploratory Data Analysis.
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Title, Objectives, Prerequisites, Table of Contents & Core Philosophy
    md_header = r"""# Week 11 — Day 72: Advanced Feature Engineering
## Feature Selection, Interaction Features, Target Encoding, Dimensionality Reduction, and Leakage-Safe Feature Pipelines

---

## Executive Overview & Core Philosophy

In machine learning engineering, **features are the lens through which algorithms perceive reality**. A sophisticated gradient boosted ensemble or deep neural network cannot extract signal that has been obscured by poor representation, nor can it overcome the catastrophic bias introduced by data leakage. Conversely, an interpretable linear model equipped with domain-informed interaction terms, non-linear spline bases, and well-regularized target encodings frequently matches or surpasses complex black-box architectures while maintaining lower inference latency and regulatory auditability.

```
+----------------------------------------------------------------------------------------------------+
|                               THE FEATURE ENGINEERING PARADOX                                      |
+----------------------------------------------------------------------------------------------------+
| "Better features beat better algorithms, but leaky features destroy real-world systems."            |
|                                                                                                    |
| 1. Algorithm Centric:   Keep features static -> Tune hyper-parameters -> Marginal gain (+0.5%)    |
| 2. Feature Centric:     Expose physical interactions -> Linearize manifolds -> Massive gain (+12%)|
| 3. Leakage Guardrail:   Every transformer must learn parameters STRICTLY from training folds!      |
+----------------------------------------------------------------------------------------------------+
```

### The Seven Pillars of Feature Engineering
1. **Data Quality & Hygiene:** Addressing informative missingness, sensor dropouts, extreme heavy tails, and invalid measurement values.
2. **Feature Representation:** Transforming raw strings, high-cardinality categorical IDs, and continuous variables into algebraically informative representations.
3. **Non-Linear Expansions & Interactions:** Uncovering physical laws and business dynamics ($A \times B$, ratios, splines) that linear models cannot otherwise capture.
4. **Feature Selection:** Pruning redundant, collinear, and noisy dimensions to reduce variance, computational cost, and the risk of spurious correlations.
5. **Dimensionality Reduction:** Compressing high-dimensional feature spaces onto orthogonal principal manifolds via PCA and Truncated SVD.
6. **Leakage-Safe Architecture:** Encapsulating feature transformations within scikit-learn `Pipeline` and `ColumnTransformer` constructs to prevent test contamination.
7. **Production Feasibility:** Evaluating inference latency, memory footprint, and feature availability at prediction time.

---

## 20 Core Learning Objectives

By completing this master notebook, the learner will be able to:
1. Explain the fundamental differences between raw, derived, interaction, latent, and target-encoded features.
2. Demonstrate how feature representation dictates model capacity and underfitting/overfitting dynamics.
3. Differentiate between feature construction (engineering) and feature selection (pruning).
4. Identify and systematically eliminate the 8 primary vectors of feature-related data leakage.
5. Construct informative missingness indicators and evaluate when missingness itself constitutes predictive signal.
6. Compare and contrast `StandardScaler`, `MinMaxScaler`, and `RobustScaler` on skewed distributions with heavy outliers.
7. Apply logarithmic (`log1p`) and Yeo-Johnson power transformations to normalize positive and real-valued variables.
8. Implement leakage-free outlier handling using training-estimated IQR thresholds and Winsorization.
9. Evaluate equal-width, equal-frequency, and quantile discretization via `KBinsDiscretizer` and quantify information loss.
10. Engineer domain-specific ratio and difference features with robust protection against division-by-zero.
11. Formulate polynomial feature expansions and understand the risk of combinatorial feature explosion.
12. Implement piecewise continuous spline transformations via `SplineTransformer` for non-linear regression.
13. Contrast One-Hot Encoding, Ordinal Encoding, Frequency Encoding, and Target Encoding on high-cardinality categoricals.
14. Derive the empirical Bayes smoothed target encoding formula and execute leak-free cross-fitted out-of-fold encoding.
15. Filter features using variance thresholds, correlation matrices, and mutual information metrics inside cross-validation.
16. Compare model-based feature importance (L1 Lasso coefficients, tree impurity) with permutation importance.
17. Execute Recursive Feature Elimination (`RFE`) and Sequential Feature Selection (`SFS`) under strict runtime budgets.
18. Derive Principal Component Analysis (PCA) mathematically and interpret eigenvalues, scree plots, and reconstruction errors.
19. Construct end-to-end `ColumnTransformer` pipelines combining numerical transforms, categorical encoders, and feature selection.
20. Evaluate baseline vs. engineered feature pipelines using strict untouched holdout evaluation and error diagnostics.

---

## Prerequisites & Technical Stack

- **Python:** Version 3.10+ (tested on Python 3.13)
- **Core Libraries:** `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` (v1.4+)
- **System Constraints:** Optimized for standard Windows/Linux workstations with 16 GB RAM (zero GPU or paid API dependencies).

---

## Feature Engineering Workflow Architecture

```mermaid
flowchart TD
    RawData["Raw Input Dataset (X, y)"] --> Split["Leakage-Safe Stratified Split (Train / Val / Test)"]
    
    subgraph TrainFold["Training Partition (Fit & Learn)"]
        Split -->|Train Set Only| NumBranch["Numerical Pipeline"]
        Split -->|Train Set Only| CatBranch["Categorical Pipeline"]
        
        NumBranch --> ImpNum["Median Imputation + Missing Indicator"]
        ImpNum --> Scale["Robust / Power Transformation"]
        Scale --> Ratios["Domain Ratios & Spline Expansion"]
        
        CatBranch --> ImpCat["Missing Category Imputation"]
        ImpCat --> Rare["Rare-Category Grouping ('Other')"]
        Rare --> Enc["Cross-Fitted Target / One-Hot Encoding"]
        
        Ratios --> Combine["ColumnTransformer Feature Fusion"]
        Enc --> Combine
        
        Combine --> Select["Feature Selection (MI / L1 / Permutation)"]
        Select --> DR["Dimensionality Reduction (PCA / SVD)"]
    end
    
    subgraph TestFold["Holdout Test Partition (Transform Only)"]
        DR --> Model["Model Training (Ridge / HistGB / Classifier)"]
        Split -->|Untouched Test| TestFrozen["Frozen Pipeline Transform Only"]
        TestFrozen --> Model
        Model --> FinalEval["Honest Holdout Benchmark & Diagnostics"]
    end
```

---

## Complete Table of Contents

- **Part 1:** Notebook Structure, 20 Learning Objectives, Workflow Architecture & Philosophy
- **Part 2:** Realistic Synthetic Datasets:
  - Dataset A: Real Estate Regression ($N=2,000$ with non-linear kinetics & interactions)
  - Dataset B: Customer Churn Classification ($N=2,500$ with high-cardinality & rare categories)
  - Initial Exploratory Data Analysis & Visualizations (1 chart per figure)
- **Part 3:** Feature Engineering Fundamentals:
  - 3.1 What is a Feature?
  - 3.2 Why Feature Engineering Matters (Representation vs Complexity)
  - 3.3 Feature Engineering vs. Feature Selection
  - 3.4 Leakage-Safe Feature Engineering (The 8 Leakage Vectors)
- **Part 4:** Numerical Feature Engineering:
  - 4.1 Missing-Value Indicators
  - 4.2 Scaling and Standardization
  - 4.3 Logarithmic & Power Transformations (Box-Cox & Yeo-Johnson)
  - 4.4 Outlier Handling (IQR & Percentile Clipping)
  - 4.5 Binning & Discretization (`KBinsDiscretizer`)
  - 4.6 Ratios, Differences & Domain-Specific Features
- **Part 5:** Feature Interactions & Non-Linear Features:
  - 5.1 Polynomial Features (`PolynomialFeatures`)
  - 5.2 Manual Domain Interaction Features
  - 5.3 Spline Features (`SplineTransformer`)
  - 5.4 The Interaction Explosion & Combinatorial Complexity
- **Part 6:** Advanced Categorical Feature Engineering:
  - 6.1 One-Hot Encoding (`handle_unknown='ignore'`)
  - 6.2 Ordinal Encoding (Ordered vs Unordered Risks)
  - 6.3 Frequency & Count Encoding
  - 6.4 Rare-Category Grouping
  - 6.5 Target Encoding (Empirical Bayes Smoothing & Cross-Fitting)
  - 6.6 Categorical Encoding Comparison Matrix
- **Part 7:** Feature Selection:
  - 7.1 Variance Threshold
  - 7.2 Correlation-Based Filtering
  - 7.3 Univariate Feature Selection (F-test & Mutual Information)
  - 7.4 Model-Based Selection (L1 Lasso & Tree Impurity)
  - 7.5 Permutation Importance on Held-Out Validation
  - 7.6 Recursive Feature Elimination (`RFE`)
  - 7.7 Sequential Feature Selection (`SFS`)
  - 7.8 L1 Regularization Shrinkage Paths
  - 7.9 Feature Selection Stability Across Folds
  - 7.10 Comprehensive Comparison of 9 Feature Selection Strategies
- **Part 8:** Dimensionality Reduction:
  - 8.1 Mathematical Foundations of Dimensionality Reduction
  - 8.2 Principal Component Analysis (Derivation, Covariance & Scree Plot)
  - 8.3 PCA for Classification
  - 8.4 PCA for Regression
  - 8.5 Truncated SVD for Sparse High-Dimensional Matrices
  - 8.6 Non-Linear Manifold Projections (t-SNE & UMAP Insights)
  - 8.7 Selecting Component Counts via Validation
- **Part 9:** Leakage-Safe Feature Engineering Pipelines:
  - 9.1 Mixed-Data Preprocessing Pipeline (`ColumnTransformer`)
  - 9.2 Baseline vs Engineered Feature Pipeline Benchmark
  - 9.3 Feature Selection Inside Cross-Validation
  - 9.4 Dimensionality Reduction Inside Cross-Validation
  - 9.5 Hyperparameter Tuning over Preprocessing & Model
  - 9.6 Final Untouched Holdout Evaluation Protocol
- **Part 10:** Five Advanced Practical Experiments:
  - Experiment 1: Linear vs Polynomial vs Spline Non-Linear Features
  - Experiment 2: One-Hot vs Frequency vs Smoothed Target Encoding on High-Cardinality Data
  - Experiment 3: Pruning Noisy Features (Univariate vs L1 vs Tree vs Permutation)
  - Experiment 4: PCA Representation vs Selective Feature Filtering
  - Experiment 5: End-to-End Feature Engineering Impact on Real Estate & Churn
- **Part 11:** Reusable Feature Engineering Toolkit:
  - 10 Documented Production Functions
  - Custom Scikit-Learn Transformer (`OutlierClipper`)
  - Automated Unit Test Suite with Assertion Verification
- **Part 12:** Real-World Debugging Clinic (25 Practical Scenarios, Bugs, Fixes & Lessons)
- **Part 13:** 50 Practical Exercises Across 4 Difficulty Levels & Complete Solutions
- **Part 14:** 10 Advanced Practical Challenges with Hints & Complete Solutions
- **Part 15:** 40 Senior Technical Interview Q&As
- **Part 16:** 5 Revision Cheat Sheets & Decision Frameworks
- **Part 17:** Final Mastery Examination (20 Questions, Answer Key & Scoring Rubric)
- **Part 18:** Final Capstone Project: End-to-End Feature Engineering Workflow
- **Part 19 & 20:** Quality Standards, Summary, 25 Golden Concepts, 4 Production Checklists, Study Plan & Day 73 Preview
"""
    cells.append(("markdown", md_header))

    # Code Cell 1: Environment Audit & Reproducibility Setup
    code_env = """# Code Cell 01: Global Environment Audit & Reproducibility Setup
import sys
import platform
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

# Enforce deterministic random state across all experiments
GLOBAL_SEED = 42
rng = np.random.default_rng(GLOBAL_SEED)

print("=" * 85)
print("WEEK 11, DAY 72: ENVIRONMENT CONFIGURATION & AUDIT")
print("=" * 85)
print(f"Python Platform:       {platform.python_implementation()} {sys.version.split()[0]}")
print(f"Operating System:      {platform.system()} {platform.release()} ({platform.architecture()[0]})")
print(f"NumPy Version:         {np.__version__}")
print(f"Pandas Version:        {pd.__version__}")
print(f"Matplotlib Version:    {matplotlib.__version__}")
print(f"Seaborn Version:       {sns.__version__}")
print(f"Scikit-Learn Version:  {sklearn.__version__}")
print(f"Global Random Seed:    {GLOBAL_SEED} (strict determinism enabled)")
print("=" * 85)
print("Status: Environment verified. Advanced feature engineering modules ready.")
"""
    cells.append(("code", code_env))

    # Markdown Cell 2: Section 2 Synthetic Datasets Formulation
    md_sec2 = r"""# Section 2 — Generation of Realistic Machine Learning Datasets

To rigorously test advanced feature engineering techniques without relying on external network requests or toy datasets, we synthesize two production-scale datasets with realistic statistical properties:

### Dataset A: Continuous Real Estate Regression ($N=2,000$)
Simulates realistic property valuation with known physical principles, non-linear interactions, heavy outliers, and sensor noise:
- **Core Signal:** Living area ($\text{sqft}$), property age, construction quality tier, distance to metropolitan center, neighborhood index.
- **Physical Interactions:** $\text{Living Area} \times \text{Quality}$ (larger high-quality homes command super-linear price premiums).
- **Non-Linear Dynamics:** Exponential decay of price with distance to center ($\exp(-\text{dist} / 12)$).
- **Data Imperfections:** $6\%$ missing values in `garage_area`, $4\%$ missing in `lot_frontage`, heavy positive skewness in sale price, and $10$ irrelevant/redundant noisy features.

### Dataset B: Customer Churn Classification ($N=2,500$)
Simulates contractual customer retention with severe behavioral interactions, high-cardinality categorical variables, rare categories, and class imbalance:
- **Core Signal:** Customer age, account tenure, monthly spending, support complaints, contract type, payment method, geographic territory.
- **Behavioral Interactions:** High spending combined with high complaints exponentially accelerates churn probability.
- **High-Cardinality Categoricals:** Geographic territory ($45$ distinct regional codes, including rare areas with $< 5$ records).
- **Class Imbalance:** Realistic $\approx 22\%$ churn prevalence.
"""
    cells.append(("markdown", md_sec2))

    # Code Cell 2: Dataset Synthesis & Exploratory Data Analysis
    code_datasets = """# Code Cell 02: Dataset Synthesis & Exploratory Data Analysis
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 1. SYNTHESIZE DATASET A: REAL ESTATE REGRESSION (N = 2,000)
# =============================================================================
N_reg = 2000
area_sqft = rng.normal(loc=1950, scale=620, size=N_reg).clip(600, 5500)
bedrooms = rng.choice([1, 2, 3, 4, 5, 6], size=N_reg, p=[0.05, 0.20, 0.45, 0.20, 0.08, 0.02])
bathrooms = (0.5 * bedrooms + rng.choice([0.5, 1.0, 1.5], size=N_reg, p=[0.2, 0.6, 0.2])).clip(1.0, 4.5)
property_age = rng.uniform(0, 65, size=N_reg)
dist_center_km = rng.exponential(scale=14.0, size=N_reg).clip(1.0, 60.0)

quality_tiers = ['Economy', 'Standard', 'Custom', 'Luxury']
quality_p = [0.15, 0.50, 0.25, 0.10]
quality = rng.choice(quality_tiers, size=N_reg, p=quality_p)
quality_mult_map = {'Economy': 0.75, 'Standard': 1.0, 'Custom': 1.35, 'Luxury': 1.80}
quality_mult = np.array([quality_mult_map[q] for q in quality])

neighborhoods = ['Northwood', 'Riverbank', 'Centerville', 'Lakeside', 'GreenValley', 'IndustrialBay', 'Oakridge', 'HighlandPark']
neighborhood_p = [0.18, 0.16, 0.20, 0.12, 0.14, 0.05, 0.10, 0.05]
neighborhood = rng.choice(neighborhoods, size=N_reg, p=neighborhood_p)
neigh_premium_map = {
    'Northwood': 25000, 'Riverbank': 15000, 'Centerville': 45000, 'Lakeside': 60000,
    'GreenValley': 10000, 'IndustrialBay': -35000, 'Oakridge': 30000, 'HighlandPark': 75000
}
neigh_premium = np.array([neigh_premium_map[n] for n in neighborhood])

property_types = ['SingleFamily', 'Townhouse', 'Condo', 'Duplex']
prop_type = rng.choice(property_types, size=N_reg, p=[0.60, 0.20, 0.15, 0.05])

garage_cars = rng.choice([0, 1, 2, 3], size=N_reg, p=[0.12, 0.38, 0.42, 0.08])
lot_frontage = rng.normal(loc=68.0, scale=18.0, size=N_reg).clip(20.0, 150.0)

# Uninformative / Redundant / Noisy features
redundant_area_meters = area_sqft * 0.092903 + rng.normal(0, 1.0, size=N_reg)
noisy_sensor_1 = rng.normal(50, 10, size=N_reg)
noisy_sensor_2 = rng.uniform(0, 100, size=N_reg)
constant_feat = np.ones(N_reg) * 42.0

# Synthesize True Non-Linear Target Function (Sale Price in USD)
base_price = 120000.0
price = (
    base_price
    + (115.0 * area_sqft * (quality_mult ** 1.15))           # Physical interaction (Area x Quality)
    + (14000.0 * bathrooms)
    + (8500.0 * bedrooms)
    - (750.0 * property_age)
    + (18000.0 * garage_cars)
    + (85000.0 * np.exp(-dist_center_km / 12.0))             # Non-linear decay
    + neigh_premium
    + (0.015 * (area_sqft ** 1.5))                           # Non-linear super-linear expansion
    + rng.normal(0, 22000, size=N_reg)                      # Realistic irreducible noise
)

# Inject realistic missing values
lot_frontage_missing = lot_frontage.copy()
lot_frontage_missing[rng.choice(N_reg, size=int(N_reg * 0.05), replace=False)] = np.nan

garage_cars_missing = garage_cars.astype(float).copy()
garage_cars_missing[rng.choice(N_reg, size=int(N_reg * 0.06), replace=False)] = np.nan

df_house = pd.DataFrame({
    'area_sqft': area_sqft,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'property_age': property_age,
    'dist_center_km': dist_center_km,
    'quality': quality,
    'neighborhood': neighborhood,
    'prop_type': prop_type,
    'garage_cars': garage_cars_missing,
    'lot_frontage': lot_frontage_missing,
    'redundant_area_m2': redundant_area_meters,
    'noisy_sensor_1': noisy_sensor_1,
    'noisy_sensor_2': noisy_sensor_2,
    'constant_feat': constant_feat,
    'sale_price': price
})

# =============================================================================
# 2. SYNTHESIZE DATASET B: CUSTOMER CHURN CLASSIFICATION (N = 2,500)
# =============================================================================
N_clf = 2500
cust_age = rng.normal(41.0, 12.0, size=N_clf).clip(18, 80)
tenure_months = rng.uniform(1, 72, size=N_clf)
monthly_spend = rng.gamma(shape=4.0, scale=25.0, size=N_clf).clip(20.0, 350.0)
support_complaints = rng.poisson(lam=1.2, size=N_clf).clip(0, 9)

contract_types = ['Month-to-Month', 'One-Year', 'Two-Year']
contract = rng.choice(contract_types, size=N_clf, p=[0.55, 0.25, 0.20])

payment_methods = ['Electronic Check', 'Mailed Check', 'Bank Transfer', 'Credit Card']
payment = rng.choice(payment_methods, size=N_clf, p=[0.35, 0.20, 0.25, 0.20])

# High-cardinality territory feature with 45 distinct categories (including rare codes)
territory_pool = [f'TERR_{i:02d}' for i in range(1, 46)]
# Power-law probability distribution to create rare categories
raw_p = 1.0 / (np.arange(1, 46) ** 1.3)
territory_p = raw_p / raw_p.sum()
territory = rng.choice(territory_pool, size=N_clf, p=territory_p)

# Uninformative noise features
random_noise_feat = rng.normal(0, 1, size=N_clf)
redundant_spend = monthly_spend * 12.0 + rng.normal(0, 5.0, size=N_clf)

# Inject missing values in monthly spend
monthly_spend_missing = monthly_spend.copy()
monthly_spend_missing[rng.choice(N_clf, size=int(N_clf * 0.04), replace=False)] = np.nan

# True Latent Probability of Churn
log_odds = (
    -1.50
    + (0.012 * cust_age)
    - (0.045 * tenure_months)
    + (0.008 * monthly_spend)
    + (0.55 * support_complaints)
    + (0.0035 * monthly_spend * support_complaints)          # Behavioral Interaction: High spend + High complaints = extreme churn
    + np.where(contract == 'Month-to-Month', 0.85, np.where(contract == 'One-Year', -0.40, -1.10))
    + np.where(payment == 'Electronic Check', 0.45, -0.20)
    + rng.normal(0, 0.35, size=N_clf)
)

churn_prob = 1.0 / (1.0 + np.exp(-log_odds))
churn_label = (rng.uniform(0, 1, size=N_clf) < churn_prob).astype(int)

df_churn = pd.DataFrame({
    'cust_age': cust_age,
    'tenure_months': tenure_months,
    'monthly_spend': monthly_spend_missing,
    'support_complaints': support_complaints,
    'contract_type': contract,
    'payment_method': payment,
    'territory': territory,
    'random_noise_feat': random_noise_feat,
    'annual_spend_est': redundant_spend,
    'churn': churn_label
})

print("=" * 85)
print("SYNTHETIC DATASETS GENERATION AUDIT")
print("=" * 85)
print(f"Dataset A (Regression):     Shape = {df_house.shape} | Missing cells = {df_house.isna().sum().sum()}")
print(f"  Target: 'sale_price'     Mean = ${df_house['sale_price'].mean():,.2f} | Std = ${df_house['sale_price'].std():,.2f}")
print(f"Dataset B (Classification): Shape = {df_churn.shape} | Missing cells = {df_churn.isna().sum().sum()}")
print(f"  Target: 'churn'          Class 0 = {(df_churn['churn']==0).sum():,} | Class 1 = {(df_churn['churn']==1).sum():,} ({df_churn['churn'].mean()*100:.2f}%)")
print(f"  Territory Cardinality:   {df_churn['territory'].nunique()} unique categories across {len(df_churn)} samples")
print("-" * 85)

# Visualizing Exploratory Distributions (One chart per figure)
fig1, ax1 = plt.subplots(figsize=(7, 4.5))
ax1.hist(df_house['sale_price'], bins=40, edgecolor='black', alpha=0.75)
ax1.set_title("Dataset A: Real Estate Sale Price Target Distribution")
ax1.set_xlabel("Sale Price ($)")
ax1.set_ylabel("Frequency")
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

fig2, ax2 = plt.subplots(figsize=(7, 4.5))
ax2.scatter(df_house['area_sqft'], df_house['sale_price'], alpha=0.4)
ax2.set_title("Dataset A: Sale Price vs. Living Area (Interaction with Quality)")
ax2.set_xlabel("Living Area (sqft)")
ax2.set_ylabel("Sale Price ($)")
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

fig3, ax3 = plt.subplots(figsize=(7, 4.5))
churn_counts = df_churn['churn'].value_counts()
ax3.bar(['Retained (0)', 'Churned (1)'], churn_counts.values, edgecolor='black', alpha=0.75)
ax3.set_title(f"Dataset B: Customer Churn Class Balance (Prevalence = {df_churn['churn'].mean()*100:.1f}%)")
ax3.set_ylabel("Count")
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_datasets))

    return cells
