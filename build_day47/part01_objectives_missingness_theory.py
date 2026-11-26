"""
part01_objectives_missingness_theory.py
Sections 1 - 3:
- Learning Objectives & Curriculum Context
- Section 2: What is Missing Data? (Missing != Zero != Empty string != "Unknown" != "Not Applicable")
- Section 3: Mechanisms of Missingness (MCAR, MAR, MNAR, Assumptions vs Proof)
"""

def get_cells():
    cells = []

    # Title & Banner
    cells.append(('markdown', """# Week 7 — Day 47: Advanced Missing Data, Outlier Treatment & Data Quality
## Phase 5: Data Preprocessing | 26-Week Data Science & AI Curriculum

---

### **Executive Overview & Curriculum Context**
Welcome to **Day 47** of the Data Science & AI Curriculum. On **Day 46 (Data Preprocessing Foundations)**, you mastered the foundational mechanics of preprocessing:
* The absolute necessity of strict train/test separation to eliminate data leakage.
* The `fit` vs `transform` paradigm across Scikit-Learn transformers.
* Baseline numerical and categorical imputation (`SimpleImputer`).
* Standard encoding (`OneHotEncoder`, `OrdinalEncoder`) and feature scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`).
* Encapsulating transformations within atomic, reproducible `Pipeline` and `ColumnTransformer` objects.

**Today, we leave behind naive "drop-in" transformations.** In real-world enterprise data science, data is rarely "clean enough" for basic median imputation or arbitrary Z-score filtering. Applying naive fixes blindly often introduces catastrophic bias, strips vital business signals, distorts variance, and invalidates downstream statistical inferences.

```
                         THE DAY 47 ARCHITECTURE
  
       ┌─────────────────────────────────────────────────────────┐
       │                   DATA QUALITY AUDIT                    │
       │   Schema • Ranges • Categories • Dates • Duplicates     │
       └────────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │                 MISSING DATA DIAGNOSTICS                │
       │     Quantify Nullity • Missing Patterns • MCAR/MAR/MNAR │
       │     Nullity Correlation • Informative Missing Indicators│
       └────────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │              ADVANCED IMPUTATION STRATEGIES             │
       │   Random Sample • Group-wise • KNN • Iterative (MICE)   │
       │   Empirical Imputation Quality Benchmarking (MAE/RMSE)  │
       └────────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │             OUTLIER DETECTION & TREATMENT               │
       │   IQR • Z-Score • Robust MAD • Mahalanobis • IsoForest  │
       │   Winsorization • Clipping • Non-linear Transformations │
       │    Outlier Decision Matrix: Never Blindly Remove!       │
       └────────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │             PRODUCTION PREPROCESSING PIPELINES          │
       │   Leakage-Safe Preprocessing • Custom Estimators        │
       │   Automated Scorecards • Validated Model-Ready Data     │
       └─────────────────────────────────────────────────────────┘
```

---

## 1. DAY 47 LEARNING OBJECTIVES

By the end of this intensive hands-on lab, you will be able to:
1. **Understand Missing Data Mechanisms**: Differentiate mathematically and conceptually between **MCAR** (Missing Completely At Random), **MAR** (Missing At Random), and **MNAR** (Missing Not At Random).
2. **Diagnose Missingness Empirically**: Quantify nullity, plot missingness matrices and heatmaps, calculate missingness correlation matrices, and assess whether missingness is predictive of business outcomes.
3. **Select Sound Imputation Strategies**: Determine when deletion is statistically defensible versus when advanced multivariate imputation (KNN, Iterative / MICE, Group-wise) is required.
4. **Benchmark Imputation Quality**: Design controlled masking simulations to quantify imputation accuracy via Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
5. **Detect Univariate & Multivariate Outliers**: Implement Tukey's IQR fences, classical Z-scores, Median Absolute Deviation (MAD) robust Z-scores, Mahalanobis distances, and Isolation Forests.
6. **Classify Outliers Rigorously**: Distinguish data-entry bugs and sensor errors from valid, high-value extreme business observations using an Outlier Decision Matrix.
7. **Apply Controlled Outlier Treatments**: Implement Winsorization, percentile clipping, and log/power transformations without losing critical business signals.
8. **Enforce Comprehensive Data Quality**: Construct automated validation rules for numerical ranges, categorical vocabularies, temporal chronology, and cross-column business logic.
9. **Build Automated Quality Scorecards**: Generate production-grade data quality summaries reporting Completeness, Validity, Consistency, and Uniqueness.
10. **Engineer Leakage-Safe Preprocessing Workflows**: Combine custom Scikit-Learn transformers, `ColumnTransformer`, and `Pipeline` objects to ensure test-set purity and production reliability.
"""))

    # Section 2
    cells.append(('markdown', """---

## 2. WHAT IS MISSING DATA?

A foundational failure in data engineering is conflating "missingness" with other default values. 

> **Core Definition**: Missing data occurs when an expected value is unavailable, unknown, not recorded, or intentionally omitted during data collection.

In production databases and data pipelines, missingness is frequently masked or corrupted into values that appear valid on the surface but distort analytical models:

$$\\text{Missing } (\\text{NaN}) \\neq \\text{Zero } (0) \\neq \\text{Empty String } (\\text{""}) \\neq \\text{Sentinel String } (\\text{"Unknown"}) \\neq \\text{Structural Non-Applicability } (\\text{"N/A"})$$

Let us examine these critical semantic boundaries:
* **Missing (`NaN` / `None` / `<NA>`)**: The underlying attribute exists in reality for this entity, but the measurement is absent from the dataset (e.g., customer has an annual income, but refused to answer).
* **Zero (`0`)**: A valid quantitative magnitude indicating null quantity (e.g., `num_late_payments = 0` means perfect payment history; it does **not** mean payment history was unobserved!).
* **Empty String (`""`)**: A zero-length text value. Often introduced by bad CSV exports or web form defaults.
* **Sentinel String (`"Unknown"`, `"Missing"`, `"-999"`, `"9999"` )**: Arbitrary codes inserted by legacy COBOL or SQL systems to denote absence of data. If left untreated, numeric sentinel values like `-999` will ruin means, standard deviations, and distance calculations.
* **Structural Non-Applicability (`N/A`)**: The attribute cannot logically exist for this entity (e.g., `spouse_income` for an unmarried customer; `pregnancy_status` for biological male patients). Imputing a value here creates fabricated, nonsensical data.

Let us execute a concrete code demonstration showing how confusing these states corrupts statistics and model behavior.
"""))

    cells.append(('code', """# Demonstration: Semantic Differences in Missingness
import numpy as np
import pandas as pd

# Construct a micro-dataset illustrating the 5 distinct states
demo_df = pd.DataFrame({
    'customer_id': ['C101', 'C102', 'C103', 'C104', 'C105', 'C106'],
    'late_fees_paid': [50.0, 0.0, np.nan, -999.0, 0.0, np.nan],
    'employment_status': ['Employed', 'Self-Employed', '', 'Unknown', 'Unemployed', 'N/A (Retired)'],
    'spouse_income': [75000.0, 0.0, np.nan, 95000.0, np.nan, np.nan] # C105/C106 are unmarried
})

print("--- Raw Demo Dataset ---")
print(demo_df)

print("\\n--- Impact of Treating Sentinel (-999) as Valid Number ---")
true_valid_late_fees = demo_df.loc[demo_df['late_fees_paid'] >= 0, 'late_fees_paid']
naive_late_fees = demo_df['late_fees_paid'].dropna()

print(f"True Mean Late Fees (valid >= 0):  ${true_valid_late_fees.mean():.2f}")
print(f"Naive Mean Late Fees (with -999):   ${naive_late_fees.mean():.2f}  <-- Severe Catastrophic Bias!")

print("\\n--- Pandas Nullity Detection Across Representations ---")
nullity_check = pd.DataFrame({
    'value': demo_df['employment_status'],
    'is_isna': demo_df['employment_status'].isna(),
    'is_empty_str': demo_df['employment_status'] == '',
    'is_sentinel': demo_df['employment_status'].isin(['Unknown', 'N/A (Retired)', '-999'])
})
nullity_check
"""))

    # Section 3
    cells.append(('markdown', """---

## 3. MECHANISMS OF MISSINGNESS: MCAR, MAR, AND MNAR

In 1976, statistician Donald Rubin established the modern theoretical taxonomy of missing data. The validity of any imputation or deletion strategy depends entirely on the **missing-data mechanism** governing the data-generating process.

Let $Y = (Y_{obs}, Y_{mis})$ denote the complete data, partitioned into observed components $Y_{obs}$ and missing components $Y_{mis}$. Let $M$ be a binary indicator matrix where $M_{ij} = 1$ if $Y_{ij}$ is missing, and $M_{ij} = 0$ if $Y_{ij}$ is observed.

```
                           RUBIN'S TAXONOMY
  
    ┌─────────────────────────────────────────────────────────────────┐
    │ MCAR: Missing Completely At Random                              │
    │ P(M | Y_obs, Y_mis) = P(M)                                      │
    │ Missingness is completely independent of both observed          │
    │ and unobserved variables.                                       │
    │ Example: Laboratory test tube accidentally dropped and shattered│
    └────────────────────────────────┬────────────────────────────────┘
                                     │
                                     ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │ MAR: Missing At Random                                          │
    │ P(M | Y_obs, Y_mis) = P(M | Y_obs)                              │
    │ Missingness depends systematically on OBSERVED covariates,      │
    │ but conditional on Y_obs, it is independent of Y_mis itself.    │
    │ Example: Younger borrowers are less likely to report income,    │
    │ but conditional on age & education, missingness is random.      │
    └────────────────────────────────┬────────────────────────────────┘
                                     │
                                     ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │ MNAR: Missing Not At Random (Non-Ignorable)                     │
    │ P(M | Y_obs, Y_mis) depends directly on Y_mis or unobserved     │
    │ latent variables.                                               │
    │ Example: Ultra-wealthy individuals refuse to disclose income,   │
    │ or heavily delinquent borrowers refuse to answer debt questions.│
    └─────────────────────────────────────────────────────────────────┘
```

### 1. MCAR (Missing Completely At Random)
* **Mathematical Definition**: $P(M \\mid Y_{obs}, Y_{mis}) = P(M)$
* **Meaning**: The missing values are a purely random subsample of the full dataset. The observed data is an unbiased representative sample of the target population.
* **Consequence**: Complete-case analysis (listwise deletion) reduces sample size and statistical power, but **does not introduce systemic parameter estimation bias**.

### 2. MAR (Missing At Random)
* **Mathematical Definition**: $P(M \\mid Y_{obs}, Y_{mis}) = P(M \\mid Y_{obs})$
* **Meaning**: Missingness depends on information that is **observed and captured in other features**, not on the missing value itself. For example, if men are less likely to report depression symptoms than women, but within each gender group missingness is purely random, the missingness is MAR conditional on gender.
* **Consequence**: Deleting missing rows introduces **severe selection bias**. However, modern multivariate imputation (MICE, KNN, regression imputation) conditioned on the observed features can reconstruct unbiased estimates.

### 3. MNAR (Missing Not At Random / Non-Ignorable)
* **Mathematical Definition**: $P(M \\mid Y_{obs}, Y_{mis})$ depends directly on $Y_{mis}$ (even after conditioning on all observed variables $Y_{obs}$).
* **Meaning**: The fact that a value is missing is driven by the true unobserved value itself. For example:
  * High-income individuals are systematically more reluctant to disclose annual earnings.
  * Patients who experience extreme adverse drug reactions drop out of a clinical trial.
* **Consequence**: Standard imputation methods (mean, median, standard KNN, standard MICE) will produce **systematically biased estimates** because the missing data points differ fundamentally from the observed data points. MNAR requires explicit pattern-mixture modeling, sensitivity analysis, or creating informative missingness indicator features.

---

### **CRITICAL EPISTEMOLOGICAL PRINCIPLE: Assumptions vs Empirical Proof**

> [!WARNING]
> **Can we prove whether a dataset is MCAR, MAR, or MNAR purely from the observed data?**
> **NO.** It is mathematically **impossible** to definitively verify MNAR versus MAR from the observed data alone.
> Why? Because by definition, $Y_{mis}$ is **unobserved**! You cannot test whether unobserved values differ from observed values without external ground truth, re-contacting non-respondents, or relying on strong domain assumptions.
> 
> * We *can* test whether missingness correlates with **observed** variables (testing MCAR vs MAR using logistic regression or Little's MCAR test).
> * But we *cannot* statistically prove the absence of MNAR using only observed columns. MCAR, MAR, and MNAR are **working modeling assumptions** that must be justified through domain understanding and data-collection audits.
"""))

    cells.append(('code', """# Diagnostic Simulation: Testing Observed Association with Missingness
# (Testing MCAR vs MAR using Logistic Regression on an observed covariate)
import statsmodels.api as sm

np.random.seed(42)
n_samples = 1000

# True Age (observed)
sim_age = np.random.normal(loc=45, scale=12, size=n_samples).clip(18, 80)

# Case A: Income missing completely at random (MCAR)
mcar_missing_prob = 0.20
is_missing_mcar = np.random.binomial(1, mcar_missing_prob, size=n_samples)

# Case B: Income missing at random dependent on Age (MAR: older customers omit income)
# Log-odds of missingness increases with age
mar_logits = -3.0 + 0.05 * sim_age
mar_probs = 1 / (1 + np.exp(-mar_logits))
is_missing_mar = np.random.binomial(1, mar_probs, size=n_samples)

# Fit Logistic Regression to test if missingness indicator is predicted by Age
X_cov = sm.add_constant(sim_age)

model_mcar = sm.Logit(is_missing_mcar, X_cov).fit(disp=False)
model_mar = sm.Logit(is_missing_mar, X_cov).fit(disp=False)

print("=== MAR DIAGNOSTIC: LOGISTIC REGRESSION ON MISSINGNESS INDICATOR ===")
print(f"MCAR Model: Age Coef = {model_mcar.params[1]:.4f}, p-value = {model_mcar.pvalues[1]:.4f} (Not Significant -> Consistent with MCAR)")
print(f"MAR Model:  Age Coef = {model_mar.params[1]:.4f}, p-value = {model_mar.pvalues[1]:.4e} (Highly Significant -> Rejects MCAR, Supports MAR)")
"""))

    return cells
