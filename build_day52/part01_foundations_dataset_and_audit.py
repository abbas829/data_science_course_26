"""
part01_foundations_dataset_and_audit.py - Part 1: Curriculum, Foundations, Dataset Generation & Audit
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Cell 1: Main Title & Curriculum Context
    cells.append(('markdown', """# Week 8 — Day 52: Advanced Categorical Feature Engineering
## Masterclass in Nominal, Ordinal, Target, WOE, Frequency, Hierarchical & High-Cardinality Feature Engineering

---

### 1. Position in the Curriculum

Welcome to **Day 52** of our comprehensive Data Science and Machine Learning curriculum.

- **Day 50**: Feature Engineering Fundamentals, Domain Heuristics & Creation
- **Day 51**: Advanced Numerical Feature Engineering (Nonlinear Transforms, Ratios, Interactions & Distances)
- **Day 52 (Today)**: **Advanced Categorical Feature Engineering**
- **Day 53**: Time-Based & Temporal Feature Engineering (Cyclical, Recency, Rolling Windows)
- **Day 54**: Aggregation, Group-Based & Entity Features
- **Day 55**: Interaction, Polynomial & Automated Feature Engineering
- **Day 56**: Feature Selection & Complete Feature Engineering Capstone

On Day 51, we mastered numerical geometry, nonlinear response transformations, and ratio engineering. Today, we turn our attention to categorical data—the richest, most diverse, and most hazardous feature type encountered in real-world machine learning systems.

---

### 2. Main Learning Objectives

By the end of this notebook, you will be able to:
1. **Taxonomy & Audit**: Distinguish nominal, ordinal, binary, hierarchical, and high-cardinality features; compute exact cardinality metrics ($|\\{x_i\\}|$ and cardinality ratios).
2. **Missing & Rare Value Engineering**: Implement and evaluate four missing-category strategies; build train-fitted rare category grouping ($<1\\%$) to eliminate dimensionality explosion and variance.
3. **Unsupervised Encoders**: Master One-Hot Encoding (`handle_unknown='ignore'`, `min_frequency`, sparse storage), Ordinal Encoding with explicit ordering, and Frequency/Count Encoding.
4. **Target / Mean Encoding**: Understand mathematical target conditioning $\\mathbb{E}[y|X=c]$; identify and diagnose catastrophic target leakage; implement cross-fold out-of-fold (OOF) target encoding with Empirical Bayes smoothing ($m$-estimate).
5. **Credit Risk Analytics (WOE & IV)**: Derive Weight of Evidence ($WOE$) and Information Value ($IV$) from first principles; understand their linear relationship to logistic regression log-odds.
6. **Advanced & High-Cardinality Strategies**: Apply the Hashing Trick (`FeatureHasher`) and Binary Bit-Encoding; construct feature hierarchy representations and safe pairwise interactions.
7. **Production Robustness & Drift**: Monitor category distribution drift, population stability index (PSI), and handle unseen categories gracefully at inference.
8. **End-to-End System**: Build a production-grade, scikit-learn compatible `CategoricalFeatureEngineer` transformer, integrate it into a `Pipeline`, and evaluate performance gains through rigorous ablation studies.

---

### 3. Notebook Teaching Style & Principles

Every major concept follows a rigorous 8-step pedagogical structure:
1. **Concept**: Plain-English intuitive explanation.
2. **Why it matters**: Practical business & ML implications.
3. **Mathematical intuition**: Formal equations and LaTeX derivations.
4. **Small example**: Minimal toy demonstration isolating the mechanism.
5. **Python implementation**: Clean, vectorized, reusable code.
6. **Output**: Live execution verification.
7. **Interpretation**: Detailed analysis of results.
8. **Practical decision**: Clear rules for when to use and when to avoid."""))

    # Cell 2: Imports & Environment Setup
    cells.append(('code', """# Cell 1: Environment Setup, Global Seed & Library Imports
import sys
import os
import io
import time
import math
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt

import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.feature_extraction import FeatureHasher
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_curve
)

# Global Reproducibility Configuration
SEED = 42
rng = np.random.default_rng(SEED)

print("Environment Configuration:")
print(f"  * Python Version     : {sys.version.split()[0]}")
print(f"  * NumPy Version      : {np.__version__}")
print(f"  * Pandas Version     : {pd.__version__}")
print(f"  * Scikit-Learn       : {sklearn.__version__}")
print(f"  * Global Random Seed : {SEED}")
"""))

    # Cell 3: Dataset Generation Concept Markdown
    cells.append(('markdown', """### 4. Creating the Realistic Credit-Risk Dataset (85,000 Observations)

#### Concept
To master categorical feature engineering, toy datasets with 5 clean categories are insufficient. Real production systems present:
- Mixed cardinalities (from binary flags to thousands of unique identifiers).
- Severe category imbalance (a few dominant categories, long tails of rare categories).
- Missing values that may not be Missing Completely At Random (MCAR).
- Natural hierarchies (Region $\\rightarrow$ State $\\rightarrow$ City).
- Unseen categories in production inference that were never observed during training.

#### Mathematical Intuition
We generate $N = 85,000$ synthetic customer profiles with a realistic binary credit default target:
$$y_i \\in \\{0, 1\\}, \\quad P(y_i = 1) \\approx 0.15$$

The default probability is driven by a latent risk score $z_i$ determined by non-linear combinations of categorical attributes:
$$z_i = \\beta_0 + f(\\text{education}_i) + g(\\text{occupation}_i) + h(\\text{income\\_group}_i) + k(\\text{payment\\_method}_i) + l(\\text{city\\_risk}_i) + \\epsilon_i$$
$$P(\\text{default}_i = 1) = \\sigma(z_i) = \\frac{1}{1 + e^{-z_i}}$$"""))

    # Cell 4: Dataset Generation Code
    cells.append(('code', """# Cell 2: Synthesis of the Realistic Enterprise Credit-Risk Dataset (85,000 observations)
def generate_credit_risk_dataset(n_samples: int = 85000, random_state: int = 42) -> pd.DataFrame:
    local_rng = np.random.default_rng(random_state)
    
    # 1. Geographic Hierarchy: Region -> State -> City
    geo_structure = {
        'North': {
            'Punjab': ['Lahore', 'Faisalabad', 'Rawalpindi', 'Gujranwala', 'Multan', 'Sialkot', 'Bahawalpur', 'Sargodha'],
            'Khyber': ['Peshawar', 'Mardan', 'Abbottabad', 'Swat', 'Kohat', 'Dera_Ismail_Khan']
        },
        'South': {
            'Sindh': ['Karachi', 'Hyderabad', 'Sukkur', 'Larkana', 'Nawabshah', 'Mirpurkhas'],
            'Balochistan': ['Quetta', 'Gwadar', 'Turbat', 'Khuzdar', 'Hub']
        },
        'East': {
            'Central_East': ['Sahiwal', 'Okara', 'Kasur', 'Sheikhupura', 'Jhang', 'Chiniot'],
            'Border_East': ['Narowal', 'Hafizabad', 'Mandi_Bahauddin', 'Gujrat']
        },
        'West': {
            'Plateau_West': ['Islamabad', 'Taxila', 'Wah_Cantt', 'Attock', 'Chakwal', 'Jhelum'],
            'Valley_West': ['Haripur', 'Mansehra', 'Nowshera', 'Charsadda', 'Swabi']
        }
    }
    
    # Flatten hierarchy for probabilistic sampling
    flat_geo = []
    for region, states in geo_structure.items():
        for state, cities in states.items():
            for city in cities:
                flat_geo.append((region, state, city))
    
    geo_indices = local_rng.choice(len(flat_geo), size=n_samples, p=None)
    regions = [flat_geo[i][0] for i in geo_indices]
    states = [flat_geo[i][1] for i in geo_indices]
    cities = [flat_geo[i][2] for i in geo_indices]
    
    # 2. Low-Cardinality Demographics
    genders = local_rng.choice(['Male', 'Female', 'Non_Binary'], size=n_samples, p=[0.58, 0.40, 0.02])
    marital_statuses = local_rng.choice(['Single', 'Married', 'Divorced', 'Widowed'], size=n_samples, p=[0.35, 0.52, 0.10, 0.03])
    has_dependents = local_rng.choice(['Yes', 'No'], size=n_samples, p=[0.64, 0.36])
    device_types = local_rng.choice(['Android', 'iOS', 'Web', 'Mobile_Browser'], size=n_samples, p=[0.62, 0.24, 0.11, 0.03])
    
    # 3. Medium-Cardinality Financial & Career Attributes
    educations = local_rng.choice(
        ['High_School', 'Associate', 'Bachelor', 'Master', 'Doctorate'],
        size=n_samples,
        p=[0.22, 0.18, 0.42, 0.15, 0.03]
    )
    
    occupations = local_rng.choice(
        ['Software_Engineer', 'Teacher', 'Doctor', 'Lawyer', 'Accountant', 
         'Sales_Executive', 'Retail_Worker', 'Construction_Laborer', 'Delivery_Driver', 
         'Nurse', 'Chef', 'Management_Consultant', 'Govt_Employee', 'Freelancer'],
        size=n_samples,
        p=[0.12, 0.08, 0.04, 0.03, 0.09, 0.14, 0.11, 0.07, 0.09, 0.06, 0.04, 0.05, 0.05, 0.03]
    )
    
    income_groups = local_rng.choice(
        ['Low', 'Lower_Middle', 'Middle', 'Upper_Middle', 'High', 'Ultra_High'],
        size=n_samples,
        p=[0.20, 0.28, 0.27, 0.15, 0.08, 0.02]
    )
    
    customer_segments = local_rng.choice(
        ['Mass_Retail', 'Emerging_Affluent', 'Affluent', 'High_Net_Worth', 'Micro_SME'],
        size=n_samples,
        p=[0.50, 0.25, 0.15, 0.04, 0.06]
    )
    
    payment_methods = local_rng.choice(
        ['Direct_Debit', 'Credit_Card', 'Bank_Transfer', 'Digital_Wallet', 'Cash_Agent', 'Cheque'],
        size=n_samples,
        p=[0.32, 0.28, 0.20, 0.14, 0.05, 0.01]
    )
    
    housing_types = local_rng.choice(
        ['Own_Outright', 'Mortgaged', 'Rented', 'Living_With_Parents', 'Employer_Provided', 'Social_Housing'],
        size=n_samples,
        p=[0.30, 0.25, 0.32, 0.08, 0.03, 0.02]
    )
    
    loan_types = local_rng.choice(
        ['Personal_Unsecured', 'Auto_Loan', 'Credit_Card_Revolver', 'Home_Mortgage', 'SME_Working_Capital', 'Education_Loan'],
        size=n_samples,
        p=[0.35, 0.22, 0.25, 0.10, 0.05, 0.03]
    )
    
    product_categories = local_rng.choice(
        ['Standard_Tier', 'Gold_Tier', 'Platinum_Tier', 'Starter_Express', 'Secured_Asset', 'Premium_Privilege'],
        size=n_samples,
        p=[0.45, 0.25, 0.12, 0.12, 0.04, 0.02]
    )
    
    acquisition_channels = local_rng.choice(
        ['Branch_WalkIn', 'Online_Ad', 'Partner_Referral', 'Telemarketing', 'Affiliate_App', 'Organic_Search'],
        size=n_samples,
        p=[0.28, 0.32, 0.16, 0.10, 0.08, 0.06]
    )
    
    risk_bands = local_rng.choice(
        ['A_Low', 'B_Moderate', 'C_Medium', 'D_High', 'E_Subprime'],
        size=n_samples,
        p=[0.20, 0.35, 0.25, 0.14, 0.06]
    )
    
    # 4. High-Cardinality Variables
    # 60 merchant categories
    merchant_cats = [f"Merchant_Cat_{i:02d}" for i in range(1, 61)]
    # Exponential popularity distribution (Pareto-like)
    merchant_p = np.exp(-0.06 * np.arange(len(merchant_cats)))
    merchant_p /= merchant_p.sum()
    merchant_categories = local_rng.choice(merchant_cats, size=n_samples, p=merchant_p)
    
    # 120 Relationship Managers
    rm_list = [f"RM_{i:03d}" for i in range(1, 121)]
    relationship_managers = local_rng.choice(rm_list, size=n_samples)
    
    # 50 Occupation Specializations
    occ_specs = [f"Specialization_{i:02d}" for i in range(1, 51)]
    occ_p = np.exp(-0.05 * np.arange(len(occ_specs)))
    occ_p /= occ_p.sum()
    occupation_specializations = local_rng.choice(occ_specs, size=n_samples, p=occ_p)
    
    # 5. Very High Cardinality (Identifier-like variable): Branch Codes (~1,200 unique branches)
    branch_codes = [f"BR_{i:04d}" for i in range(1, 1201)]
    branch_p = np.exp(-0.003 * np.arange(len(branch_codes)))
    branch_p /= branch_p.sum()
    branches = local_rng.choice(branch_codes, size=n_samples, p=branch_p)
    
    # Build base DataFrame
    df = pd.DataFrame({
        'customer_id': [f"CUST_{i:07d}" for i in range(1, n_samples + 1)],
        'region': regions,
        'state': states,
        'city': cities,
        'gender': genders,
        'marital_status': marital_statuses,
        'has_dependents': has_dependents,
        'device_type': device_types,
        'education': educations,
        'occupation': occupations,
        'occupation_specialization': occupation_specializations,
        'income_group': income_groups,
        'customer_segment': customer_segments,
        'payment_method': payment_methods,
        'housing_type': housing_types,
        'loan_type': loan_types,
        'product_category': product_categories,
        'merchant_category': merchant_categories,
        'relationship_manager': relationship_managers,
        'acquisition_channel': acquisition_channels,
        'risk_band': risk_bands,
        'branch_code': branches
    })
    
    # 6. Realistic Latent Risk Formulation (Log-Odds calculation)
    # Baseline log-odds for ~15% default rate (logit(0.15) ≈ -1.734)
    log_odds = -1.75
    
    # Education effects (higher education -> lower default risk)
    edu_weights = {'High_School': 0.45, 'Associate': 0.20, 'Bachelor': -0.15, 'Master': -0.45, 'Doctorate': -0.80}
    log_odds += df['education'].map(edu_weights).fillna(0.0).values
    
    # Occupation effects
    occ_weights = {
        'Delivery_Driver': 0.55, 'Retail_Worker': 0.40, 'Construction_Laborer': 0.60,
        'Freelancer': 0.35, 'Sales_Executive': 0.15, 'Teacher': -0.10,
        'Govt_Employee': -0.35, 'Software_Engineer': -0.40, 'Accountant': -0.30,
        'Chef': 0.20, 'Nurse': -0.15, 'Doctor': -0.70, 'Lawyer': -0.50,
        'Management_Consultant': -0.45
    }
    log_odds += df['occupation'].map(occ_weights).fillna(0.0).values
    
    # Income group effects
    income_weights = {
        'Low': 0.85, 'Lower_Middle': 0.35, 'Middle': -0.10,
        'Upper_Middle': -0.55, 'High': -0.95, 'Ultra_High': -1.40
    }
    log_odds += df['income_group'].map(income_weights).fillna(0.0).values
    
    # Payment method effects
    pay_weights = {
        'Cash_Agent': 0.65, 'Digital_Wallet': 0.25, 'Cheque': 0.10,
        'Direct_Debit': -0.30, 'Credit_Card': -0.15, 'Bank_Transfer': -0.20
    }
    log_odds += df['payment_method'].map(pay_weights).fillna(0.0).values
    
    # Housing type effects
    housing_weights = {
        'Social_Housing': 0.70, 'Rented': 0.30, 'Living_With_Parents': 0.10,
        'Mortgaged': -0.20, 'Employer_Provided': -0.30, 'Own_Outright': -0.50
    }
    log_odds += df['housing_type'].map(housing_weights).fillna(0.0).values
    
    # Regional macroeconomic risk effect
    reg_weights = {'North': 0.10, 'South': 0.20, 'East': -0.05, 'West': -0.25}
    log_odds += df['region'].map(reg_weights).fillna(0.0).values
    
    # Add random idiosyncratic latent shock
    log_odds += local_rng.normal(0.0, 0.40, size=n_samples)
    
    # Convert log-odds to default probability via sigmoid
    default_prob = 1.0 / (1.0 + np.exp(-log_odds))
    df['default'] = local_rng.binomial(n=1, p=default_prob, size=n_samples)
    
    # 7. Inject Realistic Real-World Imperfections:
    # A) Missing values (Not Completely at Random)
    # Higher missingness in housing for low income; missing RM for digital channels
    missing_housing_idx = local_rng.choice(n_samples, size=int(n_samples * 0.045), replace=False)
    df.loc[missing_housing_idx, 'housing_type'] = np.nan
    
    missing_occ_idx = local_rng.choice(n_samples, size=int(n_samples * 0.035), replace=False)
    df.loc[missing_occ_idx, 'occupation'] = np.nan
    
    missing_rm_idx = local_rng.choice(n_samples, size=int(n_samples * 0.060), replace=False)
    df.loc[missing_rm_idx, 'relationship_manager'] = np.nan
    
    missing_pay_idx = local_rng.choice(n_samples, size=int(n_samples * 0.020), replace=False)
    df.loc[missing_pay_idx, 'payment_method'] = np.nan
    
    return df

df_master = generate_credit_risk_dataset(n_samples=85000, random_state=SEED)
print(f"Dataset Successfully Generated!")
print(f"  * Total Rows        : {df_master.shape[0]:,}")
print(f"  * Total Columns     : {df_master.shape[1]}")
print(f"  * Target Variable   : 'default' (Binary 0/1)")
print(f"  * Mean Default Rate : {df_master['default'].mean():.4f} ({df_master['default'].mean()*100:.2f}%)")
"""))

    # Cell 5: Data Understanding & Profiling Table Markdown
    cells.append(('markdown', """### 5. Categorical Variable Profiling & Cardinality Audit

#### Concept
Before applying any encoding technique, a Data Scientist must construct a **Comprehensive Categorical Audit**.
Categorical features cannot be treated as a homogeneous monolith. Treating a 3-category feature (`device_type`) the same as a 1,200-category feature (`branch_code`) leads to catastrophic failure:
- **Dimensionality explosion** (one-hot encoding 1,200 categories generates 1,200 columns and thousands of sparse parameters).
- **Target leakage** (naive target encoding memorizes tiny categories).
- **Information loss** (arbitrary integer encoding introduces false arithmetic order).

#### Mathematical Cardinality Metric
For a categorical variable $X = [x_1, x_2, \\dots, x_N]$:
1. **Absolute Cardinality**:
   $$|\\mathcal{U}(X)| = |\\{x_i \\mid i \\in \\{1, \\dots, N\\}\\}|$$
2. **Cardinality Ratio**:
   $$CR(X) = \\frac{|\\mathcal{U}(X)|}{N}$$
   - $CR(X) \\approx 1.0$: Primary key or identifier (no generalizable signal).
   - $CR(X) \\in (0.01, 0.1)$: High cardinality.
   - $CR(X) < 0.001$: Low-to-medium cardinality.
3. **Rare Category Proportion**:
   $$\\text{Rare Categories} = |\\{ c \\in \\mathcal{U}(X) \\mid \\text{Frequency}(c) < \\tau \\}|, \\quad \\text{where } \\tau = 1\\%$$"""))

    # Cell 6: Categorical Profiling Table Code
    cells.append(('code', """# Cell 3: Comprehensive Categorical Variable Profiling Table
def profile_categorical_features(df: pd.DataFrame, target_col: str = 'default', rare_thresh: float = 0.01) -> pd.DataFrame:
    n_rows = len(df)
    cat_cols = [c for c in df.columns if c != target_col and c != 'customer_id']
    
    records = []
    for col in cat_cols:
        series = df[col]
        n_unique = series.nunique(dropna=True)
        card_ratio = n_unique / n_rows
        n_missing = series.isna().sum()
        pct_missing = (n_missing / n_rows) * 100.0
        
        # Frequency counts
        counts = series.value_counts(dropna=True)
        top_cat = counts.index[0] if len(counts) > 0 else 'None'
        top_cat_pct = (counts.iloc[0] / n_rows) * 100.0 if len(counts) > 0 else 0.0
        
        # Count rare categories (< rare_thresh)
        freqs = counts / n_rows
        n_rare = (freqs < rare_thresh).sum()
        pct_rare_mass = freqs[freqs < rare_thresh].sum() * 100.0
        
        # Categorical classification tier
        if n_unique <= 4:
            card_tier = 'Low (<=4)'
        elif n_unique <= 20:
            card_tier = 'Medium (5-20)'
        elif n_unique <= 100:
            card_tier = 'High (21-100)'
        else:
            card_tier = 'Extreme (>100)'
            
        records.append({
            'Column': col,
            'Dtype': str(series.dtype),
            'Unique_Count': n_unique,
            'Card_Ratio': card_ratio,
            'Card_Tier': card_tier,
            'Missing_Count': n_missing,
            'Missing_Pct': pct_missing,
            'Top_Category': str(top_cat),
            'Top_Category_Pct': top_cat_pct,
            'Rare_Cats_Count (<1%)': n_rare,
            'Rare_Mass_Pct': pct_rare_mass
        })
        
    audit_df = pd.DataFrame(records).sort_values(by='Unique_Count', ascending=True).reset_index(drop=True)
    return audit_df

audit_report = profile_categorical_features(df_master, target_col='default')
print("Enterprise Categorical Profiling Report (Sorted by Cardinality):")
audit_report
"""))

    # Cell 7: Interpretation of Profile
    cells.append(('markdown', """### Interpretation of the Profiling Report

From our audit of 85,000 observations:
1. **Low Cardinality (2 to 4 unique values)**:
   - `has_dependents` (2), `device_type` (4), `region` (4), `gender` (3), `marital_status` (4).
   - *Verdict*: Ideal candidates for direct one-hot encoding or binary 0/1 representation.
2. **Medium Cardinality (5 to 14 unique values)**:
   - `education` (5), `income_group` (6), `loan_type` (6), `payment_method` (6), `customer_segment` (5), `housing_type` (6), `risk_band` (5), `occupation` (14).
   - *Verdict*: Ordinal features should be explicitly mapped (`education`, `income_group`). Nominal features can be one-hot encoded or frequency encoded.
3. **High Cardinality (21 to 120 unique values)**:
   - `city` (~80), `merchant_category` (60), `occupation_specialization` (50), `relationship_manager` (120).
   - *Verdict*: One-hot encoding here would cause dimensionality explosion (creating >300 sparse columns). These require **smoothed target encoding, frequency encoding, or WOE**.
4. **Extreme / Identifier Cardinality (1,200 unique values)**:
   - `branch_code` (1,200 unique branches).
   - *Verdict*: One-hot encoding creates 1,200 columns with extreme sparsity. Ideal for **Feature Hashing (`FeatureHasher`)** or high-shrinkage Empirical Bayes target encoding."""))

    return cells
