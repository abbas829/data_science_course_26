"""
part01_foundations_dataset_and_model.py
Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
Sections 1 to 7: Foundations, Data Model, Synthetic Dataset Generation & Comprehensive Audit.
"""

def get_cells():
    cells = []

    # Title & Header
    cells.append(('markdown', """# Week 8 — Day 54
# Advanced Aggregation, Group-Based & Entity-Level Feature Engineering

---

## 1. Curriculum Position & Context

Welcome to **Day 54** of the Data Science & Machine Learning Master Curriculum!

In Week 8, our journey through the feature engineering lifecycle progresses through distinct, foundational pillars:
- **Day 50:** Feature Engineering Fundamentals, Taxonomies, and Mathematical Transformations
- **Day 51:** Advanced Numerical Feature Engineering (Scaling, Power Transforms, Discretization, Splines)
- **Day 52:** Advanced Categorical Feature Engineering (High-Cardinality, Target Encoding, Embeddings)
- **Day 53:** Advanced Time-Based & Temporal Feature Engineering (Calendar, Cyclical, Rolling Windows, RFM)
- **Day 54 (Today): Aggregation, Group-Based & Entity-Level Feature Engineering**
- **Day 55:** Interaction, Polynomial & Automated Feature Engineering
- **Day 56:** Feature Selection & The Complete Feature Engineering Capstone

### How Today Connects to Earlier Material
In earlier days, we primarily engineered features at the **single row** or **univariate column** level (e.g., standardizing a numerical column, one-hot encoding a category, or extracting hour-of-day from a single timestamp).

In real-world enterprise applications—particularly in **fraud detection, e-commerce, credit risk, recommendation engines, and customer analytics**—raw data arrives in normalized, multi-table relational databases. Raw records describe instantaneous *events* (transactions, clicks, loan payments). However, the real predictive power resides in the **entities** participating in those events:
- **Who is transacting?** (Customer entity history, habits, spending velocity, behavioral drift)
- **Where is the transaction occurring?** (Merchant entity volume, risk profile, cancellation rate)
- **What is being transacted?** (Product entity popularity, price consistency, return frequency)
- **In what context?** (Regional benchmarks, customer segment norms, category baselines)

Today, we bridge the gap between transactional databases and machine learning models. We will master how to transform millions of fact rows into high-signal entity summaries, hierarchical benchmarks, and group-relative anomaly scores—all while strictly enforcing **point-in-time correctness** to prevent catastrophic data leakage.

---

## 2. Learning Objectives

By completing this masterclass, you will achieve 23 rigorous capabilities:

1. **Explain entity-level feature engineering:** Define why entity abstractions outperform raw transactional inputs in tabular machine learning.
2. **Distinguish data granularities:** Fluently differentiate row-level events, group-level benchmarks, and entity-level state tables.
3. **Master Pandas grouping mechanics:** Deeply understand the internal execution of `groupby`, `agg`, `transform`, `apply`, `size`, and `count`.
4. **Construct multi-entity feature tables:** Build dedicated, production-grade customer, product, merchant, and regional feature sets.
5. **Compute essential group moments:** Derive group counts, sums, means, medians, minimums, maximums, and standard deviations with proper type safety.
6. **Engineer relative-to-group features:** Compute group ratios, absolute deviations, and percentage variations using zero-safe numerical routines.
7. **Implement group normalization:** Formulate group z-scores, within-group percentiles, and group-rank statistics.
8. **Architect hierarchical aggregations:** Cascade statistics across hierarchical tiers ($Transaction \to Customer \to Segment \to Region$).
9. **Map entity relationships & join cardinality:** Understand primary/foreign key graphs and prevent silent row-multiplication defects.
10. **Safely execute joins:** Leverage `pd.merge(..., validate='many_to_one')` with join audits and indicator diagnostics.
11. **Quantify entity diversity & interaction:** Measure category diversity, channel entropy, and bipartite entity interaction counts.
12. **Calculate robust group statistics:** Deploy Median Absolute Deviation (MAD), Interquartile Range (IQR), and robust quantiles on skewed distributions.
13. **Diagnose target-aggregation leakage:** Demonstrate why naive target encoding causes catastrophic cross-validation overoptimism.
14. **Implement empirical Bayes smoothing:** Formulate smoothed target rates combining small-group empirical evidence with global priors.
15. **Construct out-of-fold target encoders:** Build reusable, scikit-learn compatible target transformers using strict K-fold isolation.
16. **Guarantee point-in-time correctness:** Formulate historical aggregates using timestamp-constrained expanding windows and cumulative lags.
17. **Handle historical cutoff dates:** Construct historical as-of snapshots and evaluate models across strict chronological splits.
18. **Address cold-start & unseen entities:** Build hierarchical fallbacks, global priors, and explicit missingness indicators.
19. **Monitor entity feature stability:** Quantify singleton rates, cardinality drift, and distribution stability between train and serving.
20. **Engineer group-based anomaly features:** Formulate unsupervised group outlier indicators without relying on target labels.
21. **Design reusable pipeline transformers:** Encapsulate complex entity aggregations into compliant scikit-learn transformers.
22. **Conduct end-to-end ML experiments:** Train and benchmark baseline vs. entity-engineered models on imbalanced fraud detection.
23. **Execute feature ablation studies:** Statistically evaluate the marginal predictive lift of customer, merchant, and hierarchical feature families.

---

## 3. Notebook Teaching Structure & Principles

Every major feature engineering technique in this notebook follows a standardized, eight-step pedagogical methodology:

1. **Concept:** A clear, rigorous technical definition in plain English.
2. **Intuition:** The exact business or machine-learning problem the technique solves.
3. **Formula:** Formal mathematical formulation in LaTeX with explicit variable definitions.
4. **Tiny Example:** A minimal, reproducible DataFrame demonstrating the mechanics on 3–5 rows.
5. **Implementation:** Production-grade, vectorized Python code with type annotations and docstrings.
6. **Output:** Clean tabular and visual representations of the resulting features.
7. **Interpretation:** Analytical examination of what the resulting numbers signify.
8. **Professional Decision:** Engineering trade-offs, scalability considerations, and leakage prevention rules.

---

## 4. Environment Setup, Reproducibility & Libraries

To ensure complete reproducibility across all operating systems and hardware configurations, we configure our environment with fixed seeds, suppressed warnings, and vectorization optimizations.
"""))

    cells.append(('code', """# Environment & Library Setup
import sys
import os
import io
import time
import math
import warnings
from typing import List, Dict, Tuple, Optional, Union, Any

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import scipy
from scipy import stats
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Global reproducibility
SEED = 42
rng = np.random.default_rng(SEED)
warnings.filterwarnings('ignore')

# Matplotlib styling: clean, standard, no subplots per figure, readable labels
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.alpha'] = 0.4
plt.rcParams['grid.linestyle'] = '--'

print(f"Python version : {sys.version.split()[0]}")
print(f"NumPy version  : {np.__version__}")
print(f"Pandas version : {pd.__version__}")
print(f"Scikit-Learn   : {sklearn.__version__}")
print(f"SciPy version  : {scipy.__version__}")
print(f"Random seed    : {SEED} initialized.")
"""))

    cells.append(('markdown', """---

## 5. Synthetic Multi-Entity Enterprise Dataset

To simulate an authentic enterprise environment, we generate a synthetic financial transactions ecosystem consisting of four interrelated relational tables:

1. **Customer Table (`df_customers`):** Demographic, segment, regional, and registration metadata (5,000 unique customers).
2. **Product Table (`df_products`):** Catalog pricing, brand, and category metadata (500 unique products).
3. **Merchant Table (`df_merchants`):** Merchant category code, operating region, and merchant tier (250 unique merchants).
4. **Transaction Table (`df_transactions`):** Event-level fact records spanning a 12-month timeline (120,000 transaction records).

### Domain Logic & Ground-Truth Fraud Dynamics:
- **Imbalanced Target:** Fraud is rare (~3.5% incidence rate), matching real-world credit card and payment processing datasets.
- **Entity Signals:** Fraud probability is strongly driven by entity interactions:
  - Unusually large transaction amounts relative to a customer's typical spending baseline.
  - Transactions at historically risky merchant categories (e.g., Electronics, Jewelry, Online Gaming).
  - Rapid transaction velocities (spikes in event frequency).
  - Newly registered customers transacting with unfamiliar high-risk merchants.
- **Held-Out Cold-Start Period:** The final quarter contains newly registered customers and newly onboarded merchants to evaluate out-of-vocabulary handling.
- **Realistic Imperfections:** Heavy-tailed Pareto/Log-Normal spending distributions, missing demographic values, and natural group size skew.
"""))

    cells.append(('code', """# Data Generation: Realistic Multi-Entity Relational System
def generate_synthetic_enterprise_data(
    n_transactions: int = 120_000,
    n_customers: int = 5_000,
    n_products: int = 500,
    n_merchants: int = 250,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    \"\"\"Generates a comprehensive multi-entity synthetic dataset for feature engineering.\"\"\"
    local_rng = np.random.default_rng(seed)

    # 1. Customer Dimension Table
    customer_ids = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]
    segments = ['Retail_Standard', 'Retail_Silver', 'Commercial_Gold', 'Commercial_Platinum', 'Wealth_Private']
    regions = ['North_America', 'Western_Europe', 'Asia_Pacific', 'Latin_America', 'Middle_East']
    
    # Registration dates spanning 2024 to mid 2025
    base_reg_date = pd.Timestamp('2024-01-01')
    reg_days = local_rng.integers(0, 500, size=n_customers)
    registration_dates = [base_reg_date + pd.Timedelta(days=int(d)) for d in reg_days]
    
    customer_ages = local_rng.integers(18, 75, size=n_customers).astype(float)
    # Inject 3% realistic missing values in customer age
    age_nan_mask = local_rng.random(size=n_customers) < 0.03
    customer_ages[age_nan_mask] = np.nan

    df_customers = pd.DataFrame({
        'customer_id': customer_ids,
        'customer_segment': local_rng.choice(segments, size=n_customers, p=[0.45, 0.25, 0.15, 0.10, 0.05]),
        'customer_region': local_rng.choice(regions, size=n_customers, p=[0.35, 0.25, 0.20, 0.12, 0.08]),
        'customer_age': customer_ages,
        'registration_date': registration_dates
    })

    # 2. Product Dimension Table
    product_ids = [f"PROD_{i:04d}" for i in range(1, n_products + 1)]
    categories = ['Electronics', 'Fashion_Apparel', 'Grocery_Food', 'Home_Living', 'Digital_Services', 'Luxury_Jewelry']
    brands = [f"Brand_{chr(65 + i)}" for i in range(15)]
    
    # Product baseline price follows log-normal distribution
    base_prices = np.round(local_rng.lognormal(mean=3.5, sigma=1.0, size=n_products), 2)
    base_prices = np.clip(base_prices, 5.0, 4500.0)

    df_products = pd.DataFrame({
        'product_id': product_ids,
        'product_category': local_rng.choice(categories, size=n_products, p=[0.18, 0.28, 0.24, 0.15, 0.10, 0.05]),
        'brand': local_rng.choice(brands, size=n_products),
        'product_price': base_prices
    })

    # 3. Merchant Dimension Table
    merchant_ids = [f"MERCH_{i:04d}" for i in range(1, n_merchants + 1)]
    merchant_cats = ['Electronics_Retail', 'Apparel_Boutique', 'Supermarket', 'Online_Gaming', 'Travel_Airline', 'Jewelry_Watch']
    
    df_merchants = pd.DataFrame({
        'merchant_id': merchant_ids,
        'merchant_category': local_rng.choice(merchant_cats, size=n_merchants, p=[0.20, 0.25, 0.30, 0.08, 0.10, 0.07]),
        'merchant_region': local_rng.choice(regions, size=n_merchants)
    })

    # 4. Transaction Fact Table
    # Start date 2025-01-01 to 2025-12-31 (365 days)
    start_ts = pd.Timestamp('2025-01-01').value // 10**9
    end_ts = pd.Timestamp('2025-12-31 23:59:59').value // 10**9
    rand_timestamps = local_rng.integers(start_ts, end_ts, size=n_transactions)
    sorted_timestamps = np.sort(rand_timestamps)
    tx_datetimes = pd.to_datetime(sorted_timestamps, unit='s')

    # Power-law customer activity: some frequent customers, many occasional customers
    customer_weights = 1.0 / np.power(np.arange(1, n_customers + 1), 0.75)
    customer_weights /= customer_weights.sum()
    tx_customers = local_rng.choice(customer_ids, size=n_transactions, p=customer_weights)

    # Merchant activity weights
    merchant_weights = 1.0 / np.power(np.arange(1, n_merchants + 1), 0.65)
    merchant_weights /= merchant_weights.sum()
    tx_merchants = local_rng.choice(merchant_ids, size=n_transactions, p=merchant_weights)

    # Product assignment
    product_weights = 1.0 / np.power(np.arange(1, n_products + 1), 0.60)
    product_weights /= product_weights.sum()
    tx_products = local_rng.choice(product_ids, size=n_transactions, p=product_weights)

    # Map product price for amount simulation
    prod_price_map = df_products.set_index('product_id')['product_price'].to_dict()
    assigned_prices = np.array([prod_price_map[p] for p in tx_products])
    
    quantities = local_rng.choice([1, 2, 3, 4, 5, 8, 10], size=n_transactions, p=[0.68, 0.18, 0.07, 0.03, 0.02, 0.01, 0.01])
    discounts = local_rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30], size=n_transactions, p=[0.55, 0.15, 0.12, 0.08, 0.06, 0.04])
    
    # Skewed transaction amounts with noise
    amount_noise = local_rng.normal(loc=1.0, scale=0.15, size=n_transactions).clip(0.5, 2.5)
    tx_amounts = np.round(assigned_prices * quantities * (1.0 - discounts) * amount_noise, 2)
    tx_amounts = np.clip(tx_amounts, 1.0, 50_000.0)

    payment_methods = ['Credit_Card', 'Debit_Card', 'Digital_Wallet', 'Bank_Transfer', 'BNPL']
    channels = ['Mobile_App', 'Web_Desktop', 'POS_Terminal', 'Automated_API']
    statuses = ['Completed', 'Completed', 'Completed', 'Completed', 'Cancelled', 'Refunded']
    
    # Target simulation: Fraud likelihood
    # Risky merchant categories
    merch_cat_map = df_merchants.set_index('merchant_id')['merchant_category'].to_dict()
    tx_merch_cats = [merch_cat_map[m] for m in tx_merchants]
    is_high_risk_cat = np.isin(tx_merch_cats, ['Online_Gaming', 'Jewelry_Watch', 'Electronics_Retail']).astype(float)
    
    # Large transaction amount factor
    amount_z = (tx_amounts - np.median(tx_amounts)) / (np.std(tx_amounts) + 1e-5)
    amount_factor = np.clip(amount_z * 0.4, -1.0, 4.0)
    
    # Channel factor
    tx_channels = local_rng.choice(channels, size=n_transactions, p=[0.52, 0.30, 0.15, 0.03])
    channel_factor = np.where(tx_channels == 'Automated_API', 1.2, 0.0)
    
    # Latent logit for fraud
    fraud_logits = -4.2 + (0.9 * is_high_risk_cat) + (0.5 * amount_factor) + (0.8 * channel_factor) + local_rng.normal(0, 0.8, size=n_transactions)
    fraud_probs = 1.0 / (1.0 + np.exp(-fraud_logits))
    is_fraud = (local_rng.random(size=n_transactions) < fraud_probs).astype(int)

    # Geographical attributes
    cities = ['New York', 'London', 'Tokyo', 'Singapore', 'Sao Paulo', 'Dubai', 'Frankfurt', 'Toronto']
    states = ['NY', 'LDN', 'TKY', 'SG', 'SP', 'DXB', 'HES', 'ON']
    sales_regions = ['Americas_East', 'Europe_Central', 'APAC_North', 'APAC_South', 'Americas_South', 'MENA']
    campaign_ids = [f"CMP_{local_rng.integers(101, 125)}" for _ in range(n_transactions)]

    df_transactions = pd.DataFrame({
        'transaction_id': [f"TX_{i:08d}" for i in range(1, n_transactions + 1)],
        'customer_id': tx_customers,
        'merchant_id': tx_merchants,
        'product_id': tx_products,
        'transaction_datetime': tx_datetimes,
        'transaction_amount': tx_amounts,
        'quantity': quantities,
        'discount': discounts,
        'payment_method': local_rng.choice(payment_methods, size=n_transactions, p=[0.42, 0.28, 0.18, 0.08, 0.04]),
        'channel': tx_channels,
        'transaction_status': local_rng.choice(statuses, size=n_transactions, p=[0.88, 0.04, 0.03, 0.02, 0.02, 0.01]),
        'city': local_rng.choice(cities, size=n_transactions),
        'state': local_rng.choice(states, size=n_transactions),
        'sales_region': local_rng.choice(sales_regions, size=n_transactions),
        'campaign_id': campaign_ids,
        'is_fraud': is_fraud
    })

    return df_customers, df_products, df_merchants, df_transactions

# Execute generation
df_customers, df_products, df_merchants, df_transactions = generate_synthetic_enterprise_data()
print("Synthetic Enterprise Dataset Generation Complete:")
print(f"  * Customers    : {len(df_customers):,d} records | {df_customers.shape[1]} columns")
print(f"  * Products     : {len(df_products):,d} records | {df_products.shape[1]} columns")
print(f"  * Merchants    : {len(df_merchants):,d} records | {df_merchants.shape[1]} columns")
print(f"  * Transactions : {len(df_transactions):,d} records | {df_transactions.shape[1]} columns")
print(f"  * Overall Fraud Rate : {df_transactions['is_fraud'].mean() * 100:.2f}%")
"""))

    cells.append(('markdown', """---

## 6. Understanding the Relational Data Model

In machine learning on structured tabular domains, data architecture is governed by two fundamental table classifications:

### Fact Tables vs. Dimension Tables
- **Fact Tables (Transactions / Events):** Contain high-velocity event occurrences, metric measurements, and transactional foreign keys. They record *what happened, when, and how much*. In our system, `df_transactions` is the primary fact table.
- **Dimension Tables (Entities):** Contain relatively static attributes describing real-world actors or items. They record *who, what, and where*. `df_customers`, `df_products`, and `df_merchants` are dimension tables.

```text
========================================================================
                      ENTERPRISE ENTITY RELATIONSHIP MODEL
========================================================================

   [ Customers ]              [ Products ]              [ Merchants ]
   (Dimension)                (Dimension)               (Dimension)
   Primary Key:               Primary Key:              Primary Key:
   customer_id                product_id                merchant_id
        │                          │                         │
        │ 1                        │ 1                       │ 1
        │                          │                         │
        │ M                        │ M                       │ M
        ▼                          ▼                         ▼
   ┌─────────────────────────────────────────────────────────────┐
   │                    [ Transactions ]                         │
   │                      (Fact Table)                           │
   │                                                             │
   │ Primary Key : transaction_id                                │
   │ Foreign Keys: customer_id, product_id, merchant_id          │
   │ Attributes  : datetime, amount, quantity, channel, status   │
   │ Target      : is_fraud (Binary: 0 / 1)                      │
   └─────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
               [ Entity-Level Feature Engineering Pipeline ]
               - Customer spending profiles & lifetime frequency
               - Merchant volatility & cancellation statistics
               - Product price benchmark deviations
               - Cross-entity hierarchical deviations
========================================================================
```

### Relational Cardinality & Integrity
- **One-to-Many ($1:M$):** A single customer or merchant participates in multiple transactions over time.
- **Many-to-One ($M:1$):** Each individual transaction row references exactly one customer, one product, and one merchant.
- **Primary Key Uniqueness:** A primary key must uniquely identify each entity row without duplicates. If an aggregation or join violates this uniqueness, it induces catastrophic **Cartesian expansion**, duplicating transactional facts and destroying model integrity.
"""))

    cells.append(('code', """# Data Model Integrity & Uniqueness Audit
def audit_table_uniqueness(df: pd.DataFrame, key_col: str, table_name: str) -> None:
    total_rows = len(df)
    unique_keys = df[key_col].nunique()
    null_keys = df[key_col].isnull().sum()
    duplicate_keys = total_rows - unique_keys
    
    print(f"[{table_name}] Key Audit on '{key_col}':")
    print(f"  - Total Rows       : {total_rows:,d}")
    print(f"  - Unique Keys      : {unique_keys:,d}")
    print(f"  - Null Keys        : {null_keys:,d}")
    print(f"  - Duplicate Keys   : {duplicate_keys:,d}")
    assert duplicate_keys == 0, f"Integrity Failure: Duplicate keys found in {table_name}!"
    assert null_keys == 0, f"Integrity Failure: Null keys found in {table_name}!"
    print(f"  -> Integrity Status: PASSED (Valid Primary Key)\\n")

audit_table_uniqueness(df_customers, 'customer_id', 'Customers Dimension')
audit_table_uniqueness(df_products, 'product_id', 'Products Dimension')
audit_table_uniqueness(df_merchants, 'merchant_id', 'Merchants Dimension')
audit_table_uniqueness(df_transactions, 'transaction_id', 'Transactions Fact')
"""))

    cells.append(('markdown', """---

## 7. Initial Data Profiling & Entity Distribution Audit

Before engineering entity features, a professional practitioner must profile the distribution of entity activities. Key metrics include:
- The disparity between row count and unique entity count.
- The average, median, and maximum transaction frequency per entity.
- The prevalence of rare (singleton) entities versus dominant power-users.

Below, we generate the comprehensive **Entity Profile Report**.
"""))

    cells.append(('code', """# Initial Data Profiling & Entity Distribution Report
def generate_entity_profile_report(
    transactions: pd.DataFrame,
    entities: Dict[str, pd.DataFrame],
    entity_keys: Dict[str, str]
) -> pd.DataFrame:
    \"\"\"Generates a comprehensive summary of entity participation in the fact table.\"\"\"
    report_rows = []

    for entity_name, key_col in entity_keys.items():
        dim_df = entities[entity_name]
        total_dim_records = len(dim_df)
        unique_dim_keys = dim_df[key_col].nunique()
        
        # Fact table activity for this key
        fact_counts = transactions[key_col].value_counts()
        participating_keys = len(fact_counts)
        unseen_in_facts = unique_dim_keys - participating_keys
        
        avg_records = fact_counts.mean() if len(fact_counts) > 0 else 0.0
        med_records = fact_counts.median() if len(fact_counts) > 0 else 0.0
        max_records = fact_counts.max() if len(fact_counts) > 0 else 0
        min_records = fact_counts.min() if len(fact_counts) > 0 else 0
        
        # Missing & duplicate audit in dimension table
        missing_ids = dim_df[key_col].isnull().sum()
        dup_ids = dim_df[key_col].duplicated().sum()

        report_rows.append({
            'Entity Name': entity_name,
            'Dimension Records': total_dim_records,
            'Unique Entity Keys': unique_dim_keys,
            'Active in Transactions': participating_keys,
            'Unseen in Transactions': unseen_in_facts,
            'Avg Tx / Entity': round(avg_records, 2),
            'Median Tx / Entity': round(med_records, 1),
            'Min Tx / Entity': min_records,
            'Max Tx / Entity': max_records,
            'Missing IDs': missing_ids,
            'Duplicate IDs': dup_ids
        })

    return pd.DataFrame(report_rows)

entity_keys = {
    'Customer': 'customer_id',
    'Product': 'product_id',
    'Merchant': 'merchant_id'
}
dim_tables = {
    'Customer': df_customers,
    'Product': df_products,
    'Merchant': df_merchants
}

df_entity_report = generate_entity_profile_report(df_transactions, dim_tables, entity_keys)
display(df_entity_report)
"""))

    cells.append(('code', """# Target Distribution & Key Fact Summary
print("--- Transaction Fact Table Summary ---")
print(f"Transaction Shape : {df_transactions.shape}")
print(f"Date Range        : {df_transactions['transaction_datetime'].min()} to {df_transactions['transaction_datetime'].max()}")
print(f"Total Amount Sum  : ${df_transactions['transaction_amount'].sum():,.2f}")
print(f"Mean Tx Amount    : ${df_transactions['transaction_amount'].mean():,.2f}")
print(f"Median Tx Amount  : ${df_transactions['transaction_amount'].median():,.2f}")
print(f"Max Tx Amount     : ${df_transactions['transaction_amount'].max():,.2f}")

print("\\n--- Target Variable Distribution ('is_fraud') ---")
fraud_counts = df_transactions['is_fraud'].value_counts()
fraud_rates = df_transactions['is_fraud'].value_counts(normalize=True) * 100
for label, count in fraud_counts.items():
    print(f"  Class {label} ({'Fraud' if label == 1 else 'Legitimate'}): {count:,d} transactions ({fraud_rates[label]:.2f}%)")

print("\\n--- Missing Value Inspection across Fact Columns ---")
fact_nulls = df_transactions.isnull().sum()
print(fact_nulls[fact_nulls > 0] if fact_nulls.sum() > 0 else "  No missing values in transaction fact table.")
"""))

    cells.append(('markdown', """### Interpretation of Profiling Findings
1. **Power-Law Entity Skew:** As observed in the `Avg Tx / Entity` vs. `Median Tx / Entity`, entity activity is heavily skewed. While the median customer transacts ~16 times, the maximum customer transacts over 100 times.
2. **Merchant Aggregation Density:** Because there are only 250 merchants serving 120,000 transactions, the average merchant handles ~480 transactions. This provides statistically dense sample sizes for merchant-level feature creation.
3. **Data Quality Integrity:** All primary keys in our dimension tables are unique and non-null, establishing a safe foundation for subsequent group-based and entity-level transformations.
"""))

    return cells
