"""part01_intro_and_datasets.py
Week 11 Day 73 - Part 01:
Title, Learning Objectives, Prerequisites, Table of Contents, Production Lifecycle,
and Synthesis of Three Realistic Datasets (Time-Series Sales, Customer Support Text, and Churn Transactions).
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Title, Objectives, Prerequisites, Table of Contents & Production Lifecycle
    md_header = r"""# Week 11 — Day 73: Advanced Feature Engineering in Practice
## Time-Based Features, Text Features, Feature Stores, and Automated Feature Selection

---

## Executive Overview & Production Philosophy

In Week 11 Day 72, we established the mathematical foundations of tabular feature engineering: non-linear spline transformations, polynomial interaction expansions, cross-fitted empirical Bayes target encoding, and leakage-safe preprocessing pipelines. 

However, in enterprise machine learning and competitive data science, **data is rarely static, flat, or purely numeric**. Real-world systems operate on:
1. **Dynamic Temporal Signals:** Transactions, inventory movements, customer clickstreams, and sensory telemetry where the arrow of time imposes strict causality constraints.
2. **Unstructured Text Streams:** Customer service tickets, error logs, product reviews, and medical narratives that require high-dimensional sparse representations and linguistic tokenization.
3. **Feature Serving Infrastructure:** Ensuring that the complex feature transformations designed during offline model training match real-time production serving bit-for-bit without **training-serving skew** or **temporal look-ahead leakage**.
4. **Automated Search & Quality Drift:** Programmatically synthesizing candidate feature spaces, selecting parsimonious predictors under latency SLAs, and continuously monitoring **Population Stability Index (PSI)** to detect data distribution drift.

```
+----------------------------------------------------------------------------------------------------+
|                               THE ENTERPRISE FEATURE LIFECYCLE                                     |
+----------------------------------------------------------------------------------------------------+
| Raw Ingestion ──> Schema Validation ──> Point-in-Time Feature Creation ──> Feature Validation     |
|       │                                                                           │                |
|       ▼                                                                           ▼                |
| Model Retraining <── Monitoring / Drift Alert <── Online Feature Serving <── Model Training & Eval |
+----------------------------------------------------------------------------------------------------+
```

---

## 20 Core Learning Objectives

By completing this master notebook, the learner will be able to:
1. Formulate the enterprise feature lifecycle from raw streaming ingestion to online serving and drift monitoring.
2. Distinguish between static calendar extraction, cyclical trigonometric encodings, and historical event deltas.
3. Apply cyclical sine and cosine mappings to preserve the topological continuity of hours, days, and months.
4. Construct leak-free lag features using Pandas `shift()`, strictly isolating entity boundaries across stores and products.
5. Engineer historical rolling-window summary statistics ($7\text{d}, 14\text{d}, 28\text{d}$) with mandatory preceding shifts to prevent target leakage.
6. Calculate exponentially weighted moving averages (EWMA) to model decay and recency in customer activity.
7. Implement customer-level point-in-time historical aggregates (AS-OF joins) that exclude post-cutoff transactions.
8. Execute leak-free chronological train-validation-test partitioning and rolling walk-forward cross-validation (`TimeSeriesSplit`).
9. Build a retail sales forecasting capstone evaluating machine learning regressors against naive historical baselines.
10. Clean and normalize unstructured text strings (whitespace stripping, punctuation handling, regex pattern extraction).
11. Compute handcrafted linguistic statistics (word counts, punctuation density, digit frequencies, uppercase ratios).
12. Contrast Bag-of-Words (`CountVectorizer`) with Term Frequency–Inverse Document Frequency (`TfidfVectorizer`).
13. Construct an end-to-end customer support ticket classification pipeline fitted strictly on training text.
14. Extract and visualize the most informative class-specific vocabulary coefficients from fitted logistic regression models.
15. Perform text-specific feature selection using Chi-Square ($\chi^2$) metrics inside cross-validation.
16. Build a multimodal `ColumnTransformer` fusing sparse TF-IDF text features with scaled numerical metadata.
17. Define the architecture and role of enterprise Feature Stores (offline analytical lakes vs. online low-latency key-value stores).
18. Implement an educational local Feature Store in Python supporting feature registration, point-in-time retrieval, and validation.
19. Diagnose, reproduce, and eliminate Training-Serving Skew using shared unified transformation modules.
20. Calculate the Population Stability Index (PSI) and implement an automated drift monitoring alert utility.

---

## Prerequisites & Technical Stack

- **Python Version:** 3.10+ (tested on Python 3.13)
- **Core Libraries:** `numpy`, `pandas`, `matplotlib`, `scikit-learn` (v1.4+), `re`, `datetime`, `collections`, `time`
- **System Footprint:** Optimized for standard Windows/Linux workstations with 16 GB RAM (zero GPU or external cloud dependencies).

---

## Production Feature Engineering Topology

```mermaid
flowchart TD
    Raw["Raw Multi-Modal Data Ingestion"] --> Gate["Schema & Timestamp Validation Gate"]
    
    subgraph Offline["Offline Feature Engineering & Training Pipeline"]
        Gate -->|Time-Series Stream| TS["Chronological Sort & Entity Isolation"]
        TS --> Lag["Lags & Pre-Shifted Rolling Windows (7d, 14d)"]
        Lag --> Cyc["Cyclical Trigonometric Encodings (Sin/Cos)"]
        
        Gate -->|Customer Text Stream| Text["Text Normalization & Regex Extraction"]
        Text --> TFIDF["TF-IDF Vectorization & Chi2 Selection"]
        
        Gate -->|Transactional Ledger| Ledger["Point-in-Time AS-OF Join (Feature Cutoff)"]
        Ledger --> CustHist["Customer Recency, Frequency, Monetary (RFM)"]
        
        Cyc --> Fusion["ColumnTransformer Multi-Modal Fusion"]
        TFIDF --> Fusion
        CustHist --> Fusion
        
        Fusion --> Train["Model Training (Ridge / HistGB / Classifier)"]
        Train --> Freeze["Serialize Pipeline Artifact (Joblib)"]
    end
    
    subgraph Online["Online Production Serving & Governance"]
        Freeze --> Store["Feature Store Registry & Metadata Catalog"]
        Store --> Serve["Low-Latency Online Inference API (< 5ms)"]
        Serve --> Monitor["Continuous Drift Monitor (PSI & Missingness)"]
        Monitor -->|PSI > 0.25 Alert| Retrain["Trigger Retraining Pipeline"]
    end
```

---

## Complete Table of Contents

- **Part 1:** Executive Overview, 20 Learning Objectives, Production Lifecycle & Topology
- **Part 2:** Generation & Initial Inspection of Three Realistic Datasets:
  - Dataset A: Time-Series Daily Retail Sales Forecasting ($N=1,500$)
  - Dataset B: Customer Support Ticket Text Classification ($N=1,200$)
  - Dataset C: Customer Transactions, Historical RFM & Churn Ledger ($N=2,000$)
  - Initial Exploratory Data Analysis & Single-Chart Visualizations
- **Part 3:** Advanced Time-Based Feature Engineering:
  - 3.1 Foundations of Temporal Information & Look-Ahead Pitfalls
  - 3.2 Datetime Conversion, Sorting & Regularity Validation
  - 3.3 Static Calendar Feature Extraction
  - 3.4 Cyclical Trigonometric Encodings ($\sin / \cos$)
  - 3.5 Time-Since-Event & Recency Mechanics
  - 3.6 Grouped Leakage-Safe Lag Features (Pandas `shift()`)
  - 3.7 Leakage-Safe Rolling-Window Statistics (`shift(1).rolling()`)
  - 3.8 Expanding Windows & Exponentially Weighted Moving Averages (EWMA)
  - 3.9 Customer Behavioral Trajectory Features
  - 3.10 Chronological Splitting vs. `TimeSeriesSplit`
  - 3.11 Time-Series Forecasting Capstone (Naive Baseline vs. Ridge vs. HistGB)
- **Part 4:** Advanced Text Feature Engineering:
  - 4.1 Unstructured Text as Machine Learning Input
  - 4.2 Text Cleaning & Regex Tokenization
  - 4.3 Handcrafted Linguistic & Structural Statistics
  - 4.4 Bag-of-Words & `CountVectorizer` Parameters
  - 4.5 Term Frequency–Inverse Document Frequency (`TfidfVectorizer`)
  - 4.6 Support Ticket Classification Pipeline & Evaluation
  - 4.7 Model Interpretability & Class-Specific Vocabulary Coefficients
  - 4.8 Text Feature Selection via Chi-Square ($\chi^2$)
  - 4.9 Combining Text with Tabular Metadata (`ColumnTransformer`)
  - 4.10 Limitations of Classical Text Feature Engineering
- **Part 5:** Feature Stores & Feature Management:
  - 5.1 Architecture of Enterprise Feature Stores
  - 5.2 Offline Analytical Lakes vs. Online Key-Value Serving
  - 5.3 Point-in-Time Correctness & The AS-OF Join Fallacy
  - 5.4 Implementing an Educational Local Feature Store
  - 5.5 Feature Registry, Lineage & Metadata Documentation
  - 5.6 Training-Serving Skew: Demonstration, Root Cause & Unified Code Solution
  - 5.7 Automated Feature Schema & Quality Validation
- **Part 6:** Automated Feature Engineering & Selection:
  - 6.1 Manual vs. Automated Feature Engineering
  - 6.2 Programmatic Feature Construction (Ratios, Lags, Differences)
  - 6.3 Automated Multi-Stage Feature Selection Workflow
  - 6.4 Hyperparameter Optimization via `GridSearchCV` over Pipelines
  - 6.5 Feature Selection Under Strict Latency & Memory Constraints
- **Part 7:** Feature Drift & Monitoring:
  - 7.1 Data Drift, Concept Drift & Label Drift
  - 7.2 Population Stability Index (PSI) Formulation & Caveats
  - 7.3 Automated Feature Quality Monitoring Function
  - 7.4 Feature Drift Capstone & Incident Response Playbook
- **Part 8:** Production-Ready Feature Engineering Pipeline (21-Step Workflow & Serialization)
- **Part 9:** Reusable 15-Function Feature Engineering Production Toolkit & Unit Tests
- **Part 10:** Real-World Debugging Clinic (30 Realistic Scenarios, Bugs, Fixes & Lessons)
- **Part 11:** Fifty Hands-On Exercises Across 4 Cognitive Tiers & Complete Solutions
- **Part 12:** Ten Advanced Practical Challenges with Business Scenarios & Solutions
- **Part 13:** Forty Senior Technical Interview Questions & Comprehensive Explanations
- **Part 14:** Five Revision Cheat Sheets (Time, Text, Feature Stores, AutoFE, Drift)
- **Part 15:** Final Mastery Examination (20 Questions, Answer Key & 100-Point Scoring Rubric)
- **Part 16:** Final Capstone Project:
  - Track A: Retail Sales Forecasting Engine
  - Track B: Customer Support Intelligence System
- **Part 17:** Final Quality Checklist, 25 Golden Concepts, Study Plan & Day 74 Preview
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
import sklearn

# Enforce deterministic random generation across all experiments
GLOBAL_SEED = 42
rng = np.random.default_rng(GLOBAL_SEED)

print("=" * 85)
print("WEEK 11, DAY 73: ENVIRONMENT CONFIGURATION & AUDIT")
print("=" * 85)
print(f"Python Platform:       {platform.python_implementation()} {sys.version.split()[0]}")
print(f"Operating System:      {platform.system()} {platform.release()} ({platform.architecture()[0]})")
print(f"NumPy Version:         {np.__version__}")
print(f"Pandas Version:        {pd.__version__}")
print(f"Matplotlib Version:    {matplotlib.__version__}")
print(f"Scikit-Learn Version:  {sklearn.__version__}")
print(f"Global Random Seed:    {GLOBAL_SEED} (strict determinism enabled)")
print("=" * 85)
print("Status: Environment verified. Time-series, text, and feature store modules ready.")
"""
    cells.append(("code", code_env))

    # Markdown Cell 2: Section 2 Synthetic Datasets Formulation
    md_sec2 = r"""# Section 2 — Generation of Three Realistic Synthetic Datasets

To evaluate dynamic time-series forecasting, unstructured text classification, and point-in-time customer feature engineering without relying on external network calls or toy datasets, we synthesize three realistic enterprise datasets:

### Dataset A: Time-Series Retail Sales Forecasting ($N=1,500$ daily observations)
Simulates multi-store, multi-product daily sales spanning over two continuous calendar years ($2024-01-01$ to $2025-06-30$):
- **Entities:** 2 distinct retail stores (`Store_A`, `Store_B`) across 2 product lines (`Electronics`, `Apparel`).
- **Dynamic Signals:** Regular unit price, promotional discount percentage, advertising budget, public holiday indicators.
- **Physical Dynamics:** Annual seasonality ($\sin(2\pi t / 365)$), weekly day-of-week purchasing cycles (Saturday/Sunday demand surge), price elasticity of demand, and promotional marketing spikes.
- **Target Variable:** `daily_units_sold` (continuous integer demand).

### Dataset B: Customer Support Ticket Text Classification ($N=1,200$ support tickets)
Simulates an enterprise omnichannel customer support desk:
- **Five Categories:** `Billing`, `Technical Support`, `Account Access`, `Delivery`, and `Refund`.
- **Text Corpus:** Realistic customer messages synthesized with controlled vocabulary variations, typos, punctuation density, and length variance.
- **Metadata:** Customer loyalty tier (`Enterprise`, `SMB`, `Consumer`), ticket submission timestamp, priority flag (`High`, `Medium`, `Low`).

### Dataset C: Customer Transactions, Historical RFM & Churn Ledger ($N=2,000$ events)
Simulates a transactional ledger across $300$ customer accounts:
- **Event Ledger:** Multiple timestamped transactions per customer with transaction amounts, categories, and payment types.
- **Prediction Cutoff:** A defined point-in-time horizon ($T_{\text{cutoff}}$) where churn in the subsequent $60$ days is evaluated.
- **Point-in-Time Constraint:** Features computed at $T_{\text{cutoff}}$ must strictly exclude transactions occurring at $t > T_{\text{cutoff}}$.
"""
    cells.append(("markdown", md_sec2))

    # Code Cell 2: Dataset Synthesis & Exploratory Data Analysis
    code_datasets = """# Code Cell 02: Dataset Synthesis & Exploratory Data Analysis
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 1. SYNTHESIZE DATASET A: TIME-SERIES RETAIL SALES (N = 1,500 Daily Records)
# =============================================================================
start_date = pd.to_datetime('2024-01-01')
n_days = 375  # ~1.25 years of daily history
date_range = pd.date_range(start=start_date, periods=n_days, freq='D')

records_sales = []
for store in ['Store_East', 'Store_West']:
    for product in ['Product_Alpha', 'Product_Beta']:
        base_demand = 85.0 if product == 'Product_Alpha' else 45.0
        base_price = 120.0 if product == 'Product_Alpha' else 240.0
        store_mult = 1.25 if store == 'Store_East' else 0.90
        
        for t_idx, dt in enumerate(date_range):
            # Calendar and Seasonality effects
            day_of_week = dt.dayofweek
            is_weekend = 1.0 if day_of_week in [5, 6] else 0.0
            day_of_year = dt.dayofyear
            annual_season = np.sin(2 * np.pi * day_of_year / 365.25)
            
            # Pricing and Promotions
            discount_pct = rng.choice([0.0, 0.10, 0.20, 0.35], p=[0.70, 0.15, 0.10, 0.05])
            effective_price = base_price * (1.0 - discount_pct)
            ad_spend = rng.gamma(shape=2.5, scale=40.0) if discount_pct > 0 else rng.gamma(shape=1.5, scale=15.0)
            
            # Holiday spikes (e.g. Black Friday ~day 328, Christmas ~day 358)
            is_holiday = 1.0 if day_of_year in [1, 180, 328, 329, 358, 359] else 0.0
            
            # True Demand Dynamics (elasticity + promotions + seasonality + noise)
            demand = (
                base_demand * store_mult
                + (25.0 * is_weekend)
                + (20.0 * annual_season)
                + (0.45 * ad_spend)
                + (75.0 * discount_pct)
                + (40.0 * is_holiday)
                - (0.15 * (effective_price - base_price))
                + rng.normal(0, 8.0)
            )
            units_sold = max(0, int(np.round(demand)))
            
            records_sales.append({
                'date': dt,
                'store_id': store,
                'product_id': product,
                'unit_price': base_price,
                'discount_pct': discount_pct,
                'ad_spend': round(ad_spend, 2),
                'is_holiday': int(is_holiday),
                'units_sold': units_sold
            })

df_sales = pd.DataFrame(records_sales).sort_values(by=['store_id', 'product_id', 'date']).reset_index(drop=True)

# =============================================================================
# 2. SYNTHESIZE DATASET B: CUSTOMER SUPPORT TICKETS (N = 1,200 Text Records)
# =============================================================================
N_tickets = 1200
categories = ['Billing', 'Technical Support', 'Account Access', 'Delivery', 'Refund']
cat_probs = [0.25, 0.30, 0.18, 0.15, 0.12]
assigned_cats = rng.choice(categories, size=N_tickets, p=cat_probs)

ticket_vocab = {
    'Billing': [
        "Incorrect charge of ${amount} on my monthly credit card statement.",
        "Double billed for subscription renewal after upgrade.",
        "Invoice number {id} shows incorrect VAT and tax calculations.",
        "Why was my account charged twice this billing cycle?",
        "Need clarification on unexpected late payment fee."
    ],
    'Technical Support': [
        "System crashes with error code 500 when exporting dashboard report.",
        "API webhook endpoint failing with timeout error on port 443.",
        "Mobile application freezes upon uploading profile avatar picture.",
        "Database connection pool exhausted during batch synchronization.",
        "Unable to integrate SDK version 2.4 with Python backend service."
    ],
    'Account Access': [
        "Locked out of account after password reset token expired.",
        "Two-factor authentication code SMS not arriving on mobile phone.",
        "Need to reset administrative credentials for employee email {id}@domain.com.",
        "SSO login failure with Okta SAML identity provider gateway.",
        "Lost access to recovery phone number and backup security keys."
    ],
    'Delivery': [
        "Tracking number {id} shows package in transit for 14 days without update.",
        "Order arrived damaged with broken exterior packaging and missing items.",
        "Courier delivery driver failed to leave parcel at designated front porch.",
        "Expedited overnight shipping delayed past scheduled delivery window.",
        "Shipping address was updated before dispatch but courier sent to old address."
    ],
    'Refund': [
        "Requesting immediate full refund for defective item returned under RMA {id}.",
        "Return parcel delivered to warehouse 10 days ago but refund not credited.",
        "Product did not match online catalog description, please initiate return refund.",
        "Merchant promised refund within 48 hours but funds have not posted.",
        "Order cancelled prior to fulfillment, request reversal of authorization hold."
    ]
}

messages = []
priorities = []
segments = []
creation_dates = pd.date_range(start='2024-01-01', periods=N_tickets, freq='7h')

for i, cat in enumerate(assigned_cats):
    template = rng.choice(ticket_vocab[cat])
    msg = template.format(amount=rng.choice([29, 99, 149, 299]), id=f"REQ_{rng.integers(1000, 9999)}")
    # Inject realistic punctuation or uppercase urgency
    if cat in ['Billing', 'Refund'] and rng.uniform() < 0.35:
        msg = msg.upper() + " PLEASE RESOLVE IMMEDIATELY!!!"
    elif cat == 'Technical Support' and rng.uniform() < 0.40:
        msg = msg + " [URGENT PROD OUTAGE]"
        
    messages.append(msg)
    prio = 'High' if ('IMMEDIATELY' in msg or 'OUTAGE' in msg or cat == 'Technical Support') else rng.choice(['Low', 'Medium'], p=[0.4, 0.6])
    priorities.append(prio)
    segments.append(rng.choice(['Enterprise', 'Mid-Market', 'SMB', 'Consumer'], p=[0.15, 0.25, 0.35, 0.25]))

df_tickets = pd.DataFrame({
    'ticket_id': [f"TCK_{i:05d}" for i in range(1, N_tickets + 1)],
    'created_at': creation_dates,
    'customer_segment': segments,
    'ticket_category': assigned_cats,
    'message_text': messages,
    'priority': priorities
})

# =============================================================================
# 3. SYNTHESIZE DATASET C: TRANSACTIONS & POINT-IN-TIME CHURN (N = 2,000 Events)
# =============================================================================
N_trans = 2000
n_customers = 300
cust_ids = [f"CUST_{i:04d}" for i in range(1, n_customers + 1)]

cust_signup = {c: pd.to_datetime('2023-06-01') + pd.Timedelta(days=int(rng.integers(0, 180))) for c in cust_ids}
prediction_cutoff = pd.to_datetime('2024-06-01')  # Cutoff timestamp T_cutoff

trans_records = []
for _ in range(N_trans):
    cid = rng.choice(cust_ids)
    s_date = cust_signup[cid]
    # Transactions occur between signup and 2024-08-31
    t_date = s_date + pd.Timedelta(days=int(rng.integers(1, 450)))
    amt = round(float(rng.gamma(shape=3.0, scale=25.0)), 2)
    cat = rng.choice(['Retail', 'Dining', 'Travel', 'Entertainment', 'Utilities'])
    trans_records.append({
        'customer_id': cid,
        'signup_date': s_date,
        'transaction_date': t_date,
        'amount': amt,
        'category': cat
    })

df_transactions = pd.DataFrame(trans_records).sort_values(by=['customer_id', 'transaction_date']).reset_index(drop=True)

# Generate Churn Label: Defined as zero transactions in the 60-day horizon AFTER cutoff (2024-06-01 to 2024-08-01)
post_cutoff_trans = df_transactions[(df_transactions['transaction_date'] > prediction_cutoff) & 
                                    (df_transactions['transaction_date'] <= prediction_cutoff + pd.Timedelta(days=60))]
active_post_cutoff = set(post_cutoff_trans['customer_id'].unique())

df_cust_churn = pd.DataFrame({'customer_id': cust_ids})
df_cust_churn['churn_next_60d'] = df_cust_churn['customer_id'].apply(lambda c: 0 if c in active_post_cutoff else 1)

print("=" * 85)
print("SYNTHETIC DATASETS GENERATION AUDIT")
print("=" * 85)
print(f"Dataset A (Sales Forecasting): Shape = {df_sales.shape} | Stores: {df_sales['store_id'].nunique()} | Date Range: {df_sales['date'].min().strftime('%Y-%m-%d')} to {df_sales['date'].max().strftime('%Y-%m-%d')}")
print(f"Dataset B (Support Tickets):   Shape = {df_tickets.shape} | Categories: {df_tickets['ticket_category'].nunique()} | Date Range: {df_tickets['created_at'].min().strftime('%Y-%m-%d')} to {df_tickets['created_at'].max().strftime('%Y-%m-%d')}")
print(f"Dataset C (Transactions):      Shape = {df_transactions.shape} across {n_customers} customers | Cutoff Date: {prediction_cutoff.strftime('%Y-%m-%d')}")
print(f"  Customer Churn Prevalence:   {df_cust_churn['churn_next_60d'].mean()*100:.2f}% ({(df_cust_churn['churn_next_60d']==1).sum()} churned, {(df_cust_churn['churn_next_60d']==0).sum()} retained)")
print("-" * 85)

# Visualizing Exploratory Distributions (One chart per figure)
fig1, ax1 = plt.subplots(figsize=(8, 4.5))
sample_series = df_sales[(df_sales['store_id'] == 'Store_East') & (df_sales['product_id'] == 'Product_Alpha')]
ax1.plot(sample_series['date'], sample_series['units_sold'], linewidth=1.5)
ax1.set_title("Dataset A: Daily Units Sold Over Time (Store East - Product Alpha)")
ax1.set_xlabel("Date")
ax1.set_ylabel("Units Sold")
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

fig2, ax2 = plt.subplots(figsize=(7, 4.5))
cat_counts = df_tickets['ticket_category'].value_counts()
ax2.bar(cat_counts.index, cat_counts.values, edgecolor='black', alpha=0.75)
ax2.set_title("Dataset B: Customer Support Ticket Category Distribution")
ax2.set_xlabel("Category")
ax2.set_ylabel("Ticket Count")
plt.xticks(rotation=20)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

fig3, ax3 = plt.subplots(figsize=(7, 4.5))
ax3.hist(df_transactions['amount'], bins=40, edgecolor='black', alpha=0.75)
ax3.set_title("Dataset C: Transaction Amount Distribution (USD)")
ax3.set_xlabel("Amount ($)")
ax3.set_ylabel("Frequency")
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_datasets))

    return cells
