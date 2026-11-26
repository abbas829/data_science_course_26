"""part01_intro_and_datasets.py
Builds Sections 1, 2, and 3:
- Title Page & 20 Learning Objectives
- XAI Taxonomy & Conceptual Foundations
- Generation of Realistic Datasets (Dataset A: House Prices, Dataset B: Customer Default)
- Initial Exploratory Data Analysis & Single-Chart Visualizations
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Title Page & Executive Architecture
    md_intro = r"""# Week 11 — Day 74: Advanced Model Interpretability and Explainable AI (XAI)
## SHAP, LIME, Permutation Importance, Partial Dependence (PDP), Individual Conditional Expectation (ICE), and Model Diagnostics

---

## Executive Overview & Industry Context

Modern machine learning systems deployed in regulated and mission-critical domains—including algorithmic credit underwriting, automated fraud detection, algorithmic clinical diagnostics, and predictive pricing—must satisfy strict standards of **transparency, accountability, and technical verifiability**. A high cross-validation ROC-AUC or $R^2$ score is a necessary prerequisite, but it is insufficient to establish operational safety, legal compliance (e.g., GDPR Article 22, Fair Housing Act, Equal Credit Opportunity Act), or resilience against distribution shift.

**Explainable Artificial Intelligence (XAI)** transforms black-box estimators into auditable systems. It enables data scientists, auditors, and domain experts to:
1. Validate that the model is learning genuine domain principles rather than spurious statistical artifacts or target leakage.
2. Explain individual decisions to end users, loan applicants, and executive stakeholders.
3. Diagnose algorithmic failure modes, systematic error concentrations, and subgroup disparities.
4. Detect high-dimensional multicollinearity and feature attribution instability prior to production deployment.

```
+====================================================================================================+
|                              ENTERPRISE EXPLAINABILITY & AUDITING LIFECYCLE                         |
+====================================================================================================+
|                                                                                                    |
|    [Feature Data]                                                                                  |
|          |                                                                                         |
|          v                                                                                         |
|    [Leakage-Safe Preprocessing] ===> [Model Training & CV] ===> [Validation Split]                  |
|                                                                        |                           |
|   +--------------------------------------------------------------------+                           |
|   |                                                                                                |
|   v (Global Model Inspection)                        v (Local Individual Prediction Audit)         |
|  +-------------------------------------+            +--------------------------------------------+ |
|  | * Linear / Logistic Coefficients   |            | * Local Shapley Values (Waterfall / Force) | |
|  | * Tree Impurity MDI (Gini / MSE)   |            | * LIME Local Surrogate (Weighted Ridge)    | |
|  | * Permutation Feature Importance    |            | * Actionable Counterfactual Search         | |
|  | * Partial Dependence Plots (PDP)    |            | * Individual Conditional Expectation (ICE) | |
|  | * Global SHAP Summary / Beeswarm    |            +--------------------------------------------+ |
|  +-------------------------------------+                                   |                       |
|                   |                                                        |                       |
|                   +---------------------------+----------------------------+                       |
|                                               |                                                    |
|                                               v                                                    |
|                           +---------------------------------------+                                |
|                           | MODEL DIAGNOSTICS & RELIABILITY CHECK |                                |
|                           +---------------------------------------+                                |
|                           | 1. Residual / Error Clustering        |                                |
|                           | 2. Probability Calibration (Brier)    |                                |
|                           | 3. Subgroup Parity & Error Disparity  |                                |
|                           | 4. Attribution Stability Testing      |                                |
|                           +---------------------------------------+                                |
|                                               |                                                    |
|                                               v                                                    |
|                           +---------------------------------------+                                |
|                           | PRODUCTION SIGN-OFF / MODEL GOVERNANCE|                                |
+====================================================================================================+
```

---

## 20 Concrete Learning Objectives

1. **Differentiate Interpretability vs. Explainability:** Contrast intrinsic transparency with post-hoc model-agnostic attribution.
2. **Global vs. Local Explanations:** Formalize the mathematical and operational boundary between population-level feature relevance and single-instance decision attribution.
3. **Parametric Model Coefficients:** Extract, scale-standardize, and interpret linear regression slopes and logistic regression odds ratios ($e^{\beta_j}$) without misconstruing correlation as causation.
4. **Tree Impurity-Based Importance (MDI):** Identify the mathematical mechanisms causing Mean Decrease in Impurity to favor high-cardinality and continuous features.
5. **Permutation Feature Importance (PFI):** Compute and visualize drop-in-metric importance with empirical standard deviations over repeated resamplings.
6. **Collinearity Pitfalls in Importance:** Prove how feature redundancy splits attribution across correlated predictors.
7. **Partial Dependence Plots (PDP):** Derive and compute 1-way and 2-way marginal expectation curves: $PD_j(x) = \mathbb{E}_{X_{-j}}[f(x, X_{-j})]$.
8. **Individual Conditional Expectation (ICE):** Plot observation-level response paths to uncover hidden heterogeneous interactions masked by aggregate PDP curves.
9. **Cooperative Game Theory & Shapley Values:** Formulate the axiomatic foundations of Shapley values: Efficiency, Symmetry, Dummy (Null Player), and Additivity.
10. **The Shapley Coalition Formula:** Compute marginal player contributions across all $2^M$ subset permutations: $\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!(M-|S|-1)!}{M!} [f(S \cup \{i\}) - f(S)]$.
11. **SHAP Additive Property:** Verify that model prediction equals the expected base value plus feature attributions: $f(x) = \phi_0 + \sum_{j=1}^M \phi_j$.
12. **SHAP Explainer Topologies:** Distinguish computational mechanisms among `TreeExplainer`, `LinearExplainer`, and sampling-based `KernelExplainer`.
13. **SHAP Visualizations:** Generate and interpret beeswarm summary distributions, dependence scatter plots, and local waterfall decomposition charts.
14. **LIME Local Surrogates:** Formulate the local surrogate objective $\arg\min_{g \in G} [L(f, g, \pi_x) + \Omega(g)]$ and understand exponential proximity kernels.
15. **SHAP vs. LIME Comparison:** Contrast axiomatic mathematical guarantees against local perturbation sampling variance.
16. **Actionable Counterfactual Explanations:** Implement distance-constrained optimization algorithms answering: "What minimal change shifts the model's prediction?"
17. **Model Diagnostics & Error Clustering:** Evaluate residual distributions, heteroscedasticity, and false positive/negative risk patterns.
18. **Probability Calibration & Reliability:** Construct calibration curves, compute Brier scores, and assess confidence reliability.
19. **Subgroup Performance Auditing:** Diagnose disparate performance metrics across demographic, geographical, and behavioral partitions.
20. **Explanation Stability & Governance:** Quantify attribution sensitivity under bootstrap perturbations and establish responsible AI sign-off criteria.

---

## Complete Table of Contents

- **Part 1:** Executive Overview, 20 Learning Objectives & Enterprise Topology
- **Part 2:** Foundational Concepts: What is Model Interpretability?
- **Part 3:** Generation & Initial Inspection of Realistic Datasets:
  - Dataset A: Real Estate Valuation & Regression ($N=1,200$)
  - Dataset B: Consumer Credit Default Classification ($N=1,500$)
  - Exploratory Visualizations & Statistical Properties
- **Part 4:** Building Rigorous Baseline Models (Linear/Logistic vs. Tree Ensembles)
- **Part 5:** Model Coefficients & Built-In Impurity Feature Importance
- **Part 6:** Permutation Feature Importance (PFI) & Collinearity Dynamics
- **Part 7:** Partial Dependence Plots (PDP) — 1-Way and 2-Way Interactions
- **Part 8:** Individual Conditional Expectation (ICE) Curves
- **Part 9:** SHAP: Shapley Additive Explanations (Theory, Mathematics, Global & Local)
- **Part 10:** LIME: Local Interpretable Model-Agnostic Explanations
- **Part 11:** Systematic Comparison: SHAP vs. LIME
- **Part 12:** Counterfactual Explanations & Actionable Recourse
- **Part 13:** Model Diagnostics: Residuals, Calibration, Subgroups & Stability
- **Part 14:** Responsible AI, Governance & Ethical Considerations
- **Part 15:** Reusable Explainability Toolkit (12 Production Functions + 11 Unit Tests)
- **Part 16:** Real-World Debugging Clinic (30 Production Scenarios)
- **Part 17:** 50 Practical Exercises across 4 Tiers
- **Part 18:** Complete Executable Solutions to All 50 Exercises
- **Part 19:** 10 Comprehensive Practical Challenges with Solutions
- **Part 20:** 40 Senior Technical Interview Questions & In-Depth Answers
- **Part 21:** 5 Revision Cheat Sheets & Visual Summaries
- **Part 22:** 20-Question Final Mastery Exam with Rubric
- **Part 23:** Dual-Track Capstone Projects:
  - Track A: Real Estate Valuation Audit & Explainability Report
  - Track B: Credit Risk Underwriting Audit & Regulatory Compliance Pack
- **Part 24:** 25 Golden Rules, Quality Checklists & Day 75 Preview
"""
    cells.append(("markdown", md_intro))

    # Code Cell 1: Environment Setup & Global Configuration
    code_env = """# Code Cell 01: Environment Configuration & Library Verification
import sys
import os
import time
import warnings
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# Filter non-critical warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Seed and reproducibility configuration
GLOBAL_SEED = 42
rng = np.random.default_rng(GLOBAL_SEED)

# Verify Scikit-Learn installation
import sklearn
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, roc_auc_score, confusion_matrix, brier_score_loss
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

# Inspect Optional Explainability Packages
try:
    import shap
    SHAP_AVAILABLE = True
    shap_version = shap.__version__
except ImportError:
    SHAP_AVAILABLE = False
    shap_version = "NOT INSTALLED"

try:
    import lime
    LIME_AVAILABLE = True
    lime_version = lime.__version__
except ImportError:
    LIME_AVAILABLE = False
    lime_version = "NOT INSTALLED"

print("=" * 80)
print("WEEK 11, DAY 74: SYSTEM & EXPLAINABLE AI ENVIRONMENT SPECIFICATION")
print("=" * 80)
print(f"Python Platform:       {sys.version.split()[0]} ({sys.platform})")
print(f"NumPy Version:         {np.__version__}")
print(f"Pandas Version:        {pd.__version__}")
print(f"Matplotlib Version:    {matplotlib.__version__}")
print(f"Scikit-Learn Version:  {sklearn.__version__}")
print(f"SHAP Library Status:   {'INSTALLED (v' + shap_version + ')' if SHAP_AVAILABLE else 'UNAVAILABLE (Using Core XAI)'}")
print(f"LIME Library Status:   {'INSTALLED (v' + lime_version + ')' if LIME_AVAILABLE else 'UNAVAILABLE (Using Native Educational Surrogate)'}")
print(f"Global Random Seed:    {GLOBAL_SEED}")
print("=" * 80)
"""
    cells.append(("code", code_env))

    # Markdown Cell 2: Conceptual Foundations of XAI
    md_xai_concepts = r"""# Section 2 — Conceptual Foundations: What is Model Interpretability?

Machine learning models approximate complex multivariate mapping functions:
$$f: \mathcal{X} \to \mathcal{Y}$$
While optimization algorithms maximize predictive accuracy on training data, they do not inherently provide human-intelligible justifications for *how* features are utilized or *why* specific outputs are produced.

### Core Conceptual Dimensions of Interpretability

| Dimension | Category A | Category B | Technical Distinction |
| :--- | :--- | :--- | :--- |
| **Scope of Attribution** | **Global Interpretability** | **Local Interpretability** | Global explains the holistic function $f$ across the entire population $\mathcal{X}$. Local explains a specific decision $f(x_i)$ for an individual instance $x_i$. |
| **Model Specificity** | **Model-Specific** | **Model-Agnostic** | Model-specific methods exploit internal representations (e.g., weights $\beta$, tree split criteria). Model-agnostic treats $f$ as a black box queried purely via input-output pairs. |
| **Stage of Extraction** | **Intrinsic Transparency** | **Post-Hoc Explainability** | Intrinsic models (e.g., shallow decision trees, sparse linear models) are inherently interpretable by design. Post-hoc methods audit complex models after training. |

```
                       +-------------------------------------------------+
                       |             MODEL INTERPRETABILITY              |
                       +-------------------------------------------------+
                                       /                     \
                                      /                       \
                      +-----------------------+       +-----------------------+
                      | INTRINSIC (WHITE-BOX) |       |  POST-HOC (BLACK-BOX) |
                      +-----------------------+       +-----------------------+
                             /          \                     /          \
                            /            \                   /            \
                    +-----------+    +-----------+   +-----------+    +-----------+
                    |  GLOBAL   |    |   LOCAL   |   |  GLOBAL   |    |   LOCAL   |
                    +-----------+    +-----------+   +-----------+    +-----------+
                    | * Linear  |    | * Linear  |   | * Perm.   |    | * SHAP    |
                    |   Weights |    |   Contrib |   |   Import. |    |   Waterfall
                    | * Tree    |    | * Single  |   | * PDP /   |    | * LIME    |
                    |   Rules   |    |   Tree    |   |   2-Way   |    |   Surrogate
                    | * GAMs    |    |   Path    |   | * Global  |    | * Counter-
                    +-----------+    +-----------+   |   SHAP    |    |   factuals
                                                     +-----------+    +-----------+
```

### The Complexity vs. Interpretability Trade-Off Spectrum

Rather than a simplistic binary distinction, models lie along a continuous trade-off curve between functional capacity (expressiveness) and human interpretability:

1. **High Transparency / Low Capacity:** Sparse Linear Models, Logistic Regression with standardized weights, Single Decision Trees ($depth \le 4$).
2. **Intermediate Capacity & Transparency:** Generalized Additive Models (GAMs), Rule-Fit Ensembles, Shallow Random Forests ($depth \le 6$).
3. **High Capacity / Low Direct Transparency:** Deep Random Forests ($depth \ge 15$), Gradient Boosted Decision Trees (XGBoost, LightGBM, CatBoost), Multi-layer Neural Networks.

Post-hoc explainability methods bridge this gap by extracting mathematically sound local and global insights without sacrificing non-linear predictive capacity.
"""
    cells.append(("markdown", md_xai_concepts))

    # Markdown Cell 3: Datasets Formulation
    md_datasets_formulation = r"""# Section 3 — Generation & Inspection of Two Realistic Datasets

To evaluate model explainability across both regression and classification without external data dependencies or toy simplifications, we synthesize two realistic enterprise datasets:

### Dataset A: Real Estate Valuation Regression ($N=1,200$)
Simulates residential property valuation with known ground-truth physics, non-linear market dynamics, and interaction effects:
- **Numerical Features:** `living_area_sqft` ($800 - 4,500$), `property_age_years` ($0 - 65$), `distance_to_metro_miles` ($0.5 - 25.0$), `bedrooms` ($1 - 6$), `bathrooms` ($1.0 - 4.5$), `lot_size_sqft` ($2,000 - 20,000$).
- **Categorical Features:** `neighborhood` (`Downtown`, `Suburban_North`, `Suburban_South`, `Rural`), `construction_quality` (`Standard`, `High`, `Luxury`), `garage_type` (`Attached`, `Detached`, `None`).
- **Engineered Non-Linear Dynamics:** Price scales non-linearly with living area ($\text{area}^{1.15}$), decays exponentially with metro distance ($\exp(-0.06 \cdot d)$), exhibits strong interaction between `living_area_sqft` and `construction_quality`, and suffers from high collinearity between `living_area_sqft` and `lot_size_sqft`.
- **Target:** `sale_price_thousands` (USD thousands).

### Dataset B: Consumer Credit Default Classification ($N=1,500$)
Simulates an underwriting dataset with financial ratios, behavioral indicators, and regulatory audit requirements:
- **Numerical Features:** `customer_age` ($20 - 75$), `annual_income_k` ($25 - 250$), `debt_to_income_ratio` ($0.05 - 0.70$), `credit_utilization_ratio` ($0.02 - 0.98$), `num_missed_payments_2yr` ($0 - 6$), `account_tenure_years` ($0.5 - 20.0$), `irrelevant_noise_feature` ($\mathcal{N}(0, 1)$).
- **Categorical Features:** `employment_type` (`Salaried`, `Self_Employed`, `Contractor`, `Unemployed`), `loan_purpose` (`Debt_Consolidation`, `Home_Improvement`, `Auto`, `Education`).
- **Probabilistic Target Formulation:** Default probability is computed via a non-linear latent score passed through a sigmoid function:
  $$P(\text{Default} = 1) = \sigma\left(-2.5 + 4.2 \cdot \text{DTI} + 2.8 \cdot \text{Util}^{1.5} + 0.9 \cdot \text{Missed} - 0.015 \cdot \text{Income} + \text{EmploymentPenalty} + \epsilon\right)$$
"""
    cells.append(("markdown", md_datasets_formulation))

    # Code Cell 2: Dataset Synthesis & Exploratory Analysis
    code_datasets = """# Code Cell 02: Synthetic Dataset Generation & Exploratory Visualizations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 1. SYNTHESIZE DATASET A: REAL ESTATE VALUATION REGRESSION (N = 1,200)
# =============================================================================
N_A = 1200

living_area = rng.uniform(800, 4200, size=N_A)
bedrooms = np.clip(np.round(living_area / 650 + rng.normal(0, 0.6, size=N_A)), 1, 6).astype(int)
bathrooms = np.clip(np.round(bedrooms * 0.75 + rng.normal(0, 0.4, size=N_A) * 2) / 2, 1.0, 4.5)
property_age = rng.uniform(0, 60, size=N_A)
dist_metro = rng.exponential(scale=6.5, size=N_A) + 0.5
lot_size = living_area * rng.uniform(1.8, 4.5, size=N_A) + rng.normal(0, 500, size=N_A)
lot_size = np.clip(lot_size, 1500, 25000)

neighborhoods = rng.choice(['Downtown', 'Suburban_North', 'Suburban_South', 'Rural'], size=N_A, p=[0.25, 0.35, 0.25, 0.15])
quality = rng.choice(['Standard', 'High', 'Luxury'], size=N_A, p=[0.55, 0.32, 0.13])
garage = rng.choice(['Attached', 'Detached', 'None'], size=N_A, p=[0.60, 0.25, 0.15])

# Pricing physics with interactions and non-linearities
neigh_mult = {'Downtown': 1.45, 'Suburban_North': 1.15, 'Suburban_South': 1.00, 'Rural': 0.75}
quality_add = {'Standard': 0.0, 'High': 45.0, 'Luxury': 120.0}
garage_add = {'Attached': 25.0, 'Detached': 12.0, 'None': 0.0}

price = (
    85.0 
    + 0.14 * (living_area ** 1.08)
    + 12.0 * bathrooms
    - 1.25 * property_age
    + 15.0 * np.exp(-0.10 * dist_metro)
    + np.array([quality_add[q] for q in quality])
    + np.array([garage_add[g] for g in garage])
    + (living_area * 0.015 * (np.array([q == 'Luxury' for q in quality])))
)
# Multiply by neighborhood market factor
price = price * np.array([neigh_mult[n] for n in neighborhoods]) + rng.normal(0, 18.0, size=N_A)
price = np.clip(np.round(price, 1), 60.0, 1200.0)

# Introduce a small controlled missingness pattern (2% in lot_size and property_age)
mask_miss_lot = rng.uniform(size=N_A) < 0.025
mask_miss_age = rng.uniform(size=N_A) < 0.020
lot_size[mask_miss_lot] = np.nan
property_age[mask_miss_age] = np.nan

df_houses = pd.DataFrame({
    'living_area_sqft': living_area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'property_age_years': property_age,
    'distance_to_metro_miles': dist_metro,
    'lot_size_sqft': lot_size,
    'neighborhood': neighborhoods,
    'construction_quality': quality,
    'garage_type': garage,
    'sale_price_thousands': price
})

# =============================================================================
# 2. SYNTHESIZE DATASET B: CONSUMER CREDIT DEFAULT CLASSIFICATION (N = 1,500)
# =============================================================================
N_B = 1500

age = rng.uniform(21, 72, size=N_B)
income = np.exp(rng.normal(4.2, 0.45, size=N_B))  # Log-normal distribution ($k)
income = np.clip(np.round(income, 1), 22.0, 280.0)

dti = np.clip(rng.beta(2.2, 5.0, size=N_B) * 0.85, 0.05, 0.75)
utilization = np.clip(rng.beta(2.0, 3.5, size=N_B) * 1.1, 0.02, 0.98)
missed_payments = rng.poisson(lam=0.6, size=N_B)
missed_payments = np.clip(missed_payments, 0, 6)
account_tenure = np.clip(rng.exponential(scale=6.0, size=N_B) + 0.5, 0.5, 25.0)
irrelevant_noise = rng.normal(0, 1.0, size=N_B)

employment = rng.choice(['Salaried', 'Self_Employed', 'Contractor', 'Unemployed'], size=N_B, p=[0.60, 0.22, 0.12, 0.06])
loan_purpose = rng.choice(['Debt_Consolidation', 'Home_Improvement', 'Auto', 'Education'], size=N_B, p=[0.45, 0.25, 0.20, 0.10])

# Non-linear log-odds calculation
emp_risk = {'Salaried': -0.3, 'Self_Employed': 0.1, 'Contractor': 0.4, 'Unemployed': 1.6}
log_odds = (
    -2.8
    + 4.5 * dti
    + 3.2 * (utilization ** 1.4)
    + 0.85 * missed_payments
    - 0.012 * income
    - 0.04 * account_tenure
    + np.array([emp_risk[e] for e in employment])
    + rng.normal(0, 0.35, size=N_B)
)
p_default = 1.0 / (1.0 + np.exp(-log_odds))
default_flag = (rng.uniform(size=N_B) < p_default).astype(int)

# Inject 2% missingness into account_tenure
mask_miss_tenure = rng.uniform(size=N_B) < 0.02
account_tenure[mask_miss_tenure] = np.nan

df_credit = pd.DataFrame({
    'customer_age': age,
    'annual_income_k': income,
    'debt_to_income_ratio': dti,
    'credit_utilization_ratio': utilization,
    'num_missed_payments_2yr': missed_payments,
    'account_tenure_years': account_tenure,
    'irrelevant_noise_feature': irrelevant_noise,
    'employment_type': employment,
    'loan_purpose': loan_purpose,
    'default_status': default_flag
})

# =============================================================================
# 3. DISPLAY DATASET SUMMARY & AUDIT
# =============================================================================
print("=== DATASET A: REAL ESTATE VALUATION REGRESSION ===")
print(f"Shape: {df_houses.shape}")
print(f"Missing Values: {df_houses.isnull().sum().to_dict()}")
print(f"Target Summary (Sale Price $k): Min={df_houses['sale_price_thousands'].min():.1f}, "
      f"Mean={df_houses['sale_price_thousands'].mean():.1f}, Max={df_houses['sale_price_thousands'].max():.1f}\\n")

print("=== DATASET B: CONSUMER CREDIT DEFAULT CLASSIFICATION ===")
print(f"Shape: {df_credit.shape}")
print(f"Missing Values: {df_credit.isnull().sum().to_dict()}")
default_rate = df_credit['default_status'].mean() * 100.0
print(f"Target Summary: Default Rate = {default_rate:.2f}% (Class 1 = {df_credit['default_status'].sum()}, Class 0 = {(1 - df_credit['default_status']).sum()})\\n")

# Single Chart Visualizations (One plot per figure)
# Figure 1: Dataset A Living Area vs Price with Quality
plt.figure(figsize=(8, 5))
plt.scatter(df_houses['living_area_sqft'], df_houses['sale_price_thousands'], alpha=0.45)
plt.title("Dataset A: Sale Price vs. Living Area (Non-Linear Upward Trajectory)")
plt.xlabel("Living Area (sqft)")
plt.ylabel("Sale Price ($ thousands)")
plt.grid(True, alpha=0.3)
plt.show()

# Figure 2: Dataset B Credit Utilization vs Debt-to-Income colored by Default
plt.figure(figsize=(8, 5))
plt.scatter(df_credit['debt_to_income_ratio'], df_credit['credit_utilization_ratio'], 
            c=df_credit['default_status'], alpha=0.55, cmap='coolwarm')
plt.title("Dataset B: Credit Utilization vs. Debt-to-Income by Default Status")
plt.xlabel("Debt-to-Income Ratio")
plt.ylabel("Credit Utilization Ratio")
plt.colorbar(label="Default Status (0=Current, 1=Default)")
plt.grid(True, alpha=0.3)
plt.show()
"""
    cells.append(("code", code_datasets))

    return cells
