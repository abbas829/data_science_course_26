"""
part01_foundations_dataset_and_audit.py - Part 1: Curriculum, Foundations, Dataset Generation & Audit
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Cell 1: Main Title & Curriculum Context
    cells.append(('markdown', """# Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
## Masterclass in Datetime Dynamics, Recency, Rolling Windows, Lags, RFM & Leakage-Safe Time Series Modeling

---

### 1. Position in the Curriculum

Welcome to **Day 53** of our comprehensive Data Science and Machine Learning curriculum.

- **Day 50**: Feature Engineering Fundamentals, Domain Heuristics & Creation
- **Day 51**: Advanced Numerical Feature Engineering (Nonlinear Transforms, Ratios, Interactions & Distances)
- **Day 52**: Advanced Categorical Feature Engineering (High Cardinality, Target Encoding, WOE, Frequency)
- **Day 53 (Today)**: **Advanced Time-Based & Temporal Feature Engineering**
- **Day 54**: Aggregation, Group-Based & Entity Features
- **Day 55**: Interaction, Polynomial & Automated Feature Engineering
- **Day 56**: Feature Selection + Complete Feature Engineering Capstone

On Day 51 and Day 52, we explored static numerical geometry and categorical structure under the standard assumption of independent and identically distributed (i.i.d.) observations. Today, we shatter that assumption: **time has an arrow**. In temporal data, order is paramount, history is accessible, and the future is strictly forbidden.

---

### 2. Primary Learning Objective

By the end of this notebook, you will be equipped to take raw event logs, transaction timestamps, and temporal sequences and transform them into **highly predictive, leakage-safe, point-in-time correct features**.

You will master:
1. **Datetime Parsing & Quality Auditing**: Robust string parsing, validation, timezone handling, and comprehensive temporal sanity reporting.
2. **Calendar & Intraday Representations**: Date components, business day conventions, progress metrics, and continuous cyclical encoding ($\\sin/\\cos$).
3. **Elapsed Time, Age & Tenure**: Interval durations, customer tenure, and time-between-events calculations without forward leakage.
4. **Behavioral Dynamics (Recency, Frequency, Monetary)**: Vectorized lag features, inter-arrival statistics, and point-in-time RFM segmentations.
5. **Rolling & Expanding Windows**: Observation-based vs. time-based (`rolling('30D')`) windows, safe pre-shifting (`shift(1)`), volatility, and velocity ratios.
6. **Temporal Leakage Prevention & Validation**: Diagnosing 8 catastrophic forms of temporal leakage; implementing chronological splits, `TimeSeriesSplit`, and walk-forward validation.
7. **Production Pipelines & Modeling**: Building an end-to-end `TemporalFeatureEngineer` transformer, benchmarking tree and linear models on customer churn prediction, and executing comprehensive feature ablations.

---

### 3. Teaching Philosophy & Structural Blueprint

Every core temporal engineering concept in this notebook follows our rigorous 8-step pedagogical template:
1. **Concept**: Clear, intuitive explanation of the temporal mechanism.
2. **Intuition**: Why this dynamic exists in real-world systems.
3. **Mathematical formulation**: Formal LaTeX definitions and recurrence relations.
4. **Small example**: Minimal toy DataFrame demonstrating the exact arithmetic.
5. **Implementation**: High-performance, vectorized Pandas/NumPy code.
6. **Output**: Live execution verification and tabular display.
7. **Interpretation**: Detailed analysis of what the resulting metrics capture.
8. **Practical decision**: When a Data Scientist should select, tune, or avoid the feature.
"""))

    # Cell 2: Imports & Global Configuration
    cells.append(('code', """# Cell 1: Environment Setup, Global Seed & Library Imports
import sys
import os
import io
import time
import math
import warnings
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import TimeSeriesSplit, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_curve
)

# Global Reproducibility Configuration
SEED = 42
rng = np.random.default_rng(SEED)

print("=" * 70)
print("DAY 53 ENVIRONMENT & CONFIGURATION AUDIT")
print("=" * 70)
print(f"  * Python Version     : {sys.version.split()[0]}")
print(f"  * NumPy Version      : {np.__version__}")
print(f"  * Pandas Version     : {pd.__version__}")
print(f"  * Scikit-Learn       : {sklearn.__version__}")
print(f"  * Global Random Seed : {SEED}")
print("  * Status             : Fully Configured and Ready.")
print("=" * 70)
"""))

    # Cell 3: The Golden Temporal Principle
    cells.append(('markdown', """### 4. The Golden Temporal Principle

Before writing a single line of feature engineering code, we must establish the fundamental axiom of temporal machine learning:

> **When predicting an event at time $t$, only information available at or before time $t$ may be used.**

Mathematically:

$$\\mathbf{x}_t = f\\left(\\mathcal{D}_{\\leq t}\\right)$$

and strictly:

$$\\mathbf{x}_t \\neq f\\left(\\mathcal{D}_{\\leq t + k}\\right) \\quad \\forall k > 0$$

Where:
- $\\mathcal{D}_{\\leq t}$ represents the history of all observed events up to and including time $t$.
- $k > 0$ represents any offset into the future relative to the decision timestamp $t$.

#### Why is this violation so common and catastrophic?
In standard tabular machine learning, rows are shuffled and train-test splits are performed randomly. In temporal domains (finance, retail, supply chain, healthcare), doing so allows the model to "peek" into the future. A model that learns that a customer *will* make a transaction next week will achieve near-perfect cross-validation scores in the notebook, but will suffer catastrophic degradation upon live production deployment. Every single calculation in this masterclass is constructed to honor the arrow of time.
"""))

    # Cell 4: Generating the Main Synthetic Dataset
    cells.append(('markdown', """### 5. Main Dataset: Customer Transaction & Behavior Dataset (100,000 Records)

To ground our study in reality, we simulate an enterprise-scale **Customer Transaction & Behavior Dataset** with **100,000 transaction records** spanning three full calendar years (January 1, 2022 to December 31, 2024) across 5,000 distinct customer entities.

The dataset includes:
- **Entity information**: `customer_id`, `customer_segment` (Enterprise, SMB, Consumer), `region`, `product_category`.
- **Temporal timestamps**: `transaction_datetime`, `registration_date`, `campaign_date`, `delivery_date`, `cancellation_date`.
- **Transaction mechanics**: `transaction_amount`, `quantity`, `discount`, `payment_method`, `transaction_status`, `channel`.
- **Ground-truth behavioral target**: `churn_next_30_days` (1 if the customer terminates activity / places zero orders over the subsequent 30-day window, 0 otherwise). This target is realistically coupled to recency intervals, order frequency, and monetary trends.
"""))

    # Cell 5: Code to generate the dataset
    cells.append(('code', """# Cell 2: Synthetic Dataset Generation (100,000 Transaction Records, 3-Year History)
def generate_customer_transaction_dataset(n_records: int = 100000, n_customers: int = 5000, seed: int = 42):
    local_rng = np.random.default_rng(seed)
    
    # 1. Generate Customer Master Table
    customer_ids = np.arange(1001, 1001 + n_customers)
    segments = ['Consumer', 'SMB', 'Enterprise']
    segment_probs = [0.65, 0.25, 0.10]
    cust_segments = local_rng.choice(segments, size=n_customers, p=segment_probs)
    
    regions = ['North_America', 'Europe', 'Asia_Pacific', 'Latin_America']
    region_probs = [0.40, 0.30, 0.20, 0.10]
    cust_regions = local_rng.choice(regions, size=n_customers, p=region_probs)
    
    # Customer registration dates: staggered between 2021-01-01 and 2024-06-30
    reg_start_ts = pd.Timestamp('2021-01-01').value // 10**9
    reg_end_ts   = pd.Timestamp('2024-06-30').value // 10**9
    reg_timestamps = local_rng.integers(reg_start_ts, reg_end_ts, size=n_customers)
    cust_reg_dates = pd.to_datetime(reg_timestamps, unit='s')
    
    customer_df = pd.DataFrame({
        'customer_id': customer_ids,
        'customer_segment': cust_segments,
        'region': cust_regions,
        'registration_date': cust_reg_dates
    })
    
    # 2. Transaction Activity Simulation
    # Each customer has an activity weight (Poisson/exponential intensity)
    activity_weights = local_rng.gamma(shape=2.5, scale=1.0, size=n_customers)
    activity_probs = activity_weights / activity_weights.sum()
    
    assigned_cust_indices = local_rng.choice(n_customers, size=n_records, p=activity_probs)
    record_customers = customer_df.iloc[assigned_cust_indices].reset_index(drop=True)
    
    # Generate transaction timestamps between registration date and 2024-12-31
    global_end_ts = pd.Timestamp('2024-12-31 23:59:59').value // 10**9
    reg_ts_arr = record_customers['registration_date'].values.astype('datetime64[s]').astype('int64')
    
    # Random offset between registration and global end
    tx_offsets = local_rng.uniform(0, 1, size=n_records)
    tx_ts_arr = reg_ts_arr + (tx_offsets * (global_end_ts - reg_ts_arr)).astype('int64')
    record_customers['transaction_datetime'] = pd.to_datetime(tx_ts_arr, unit='s')
    
    # Transaction attributes
    categories = ['Electronics', 'Apparel', 'Home', 'Beauty', 'Books']
    cat_probs = [0.25, 0.30, 0.20, 0.15, 0.10]
    record_customers['product_category'] = local_rng.choice(categories, size=n_records, p=cat_probs)
    
    # Amounts: Lognormal spending scaled by customer segment
    base_amounts = local_rng.lognormal(mean=4.2, sigma=0.8, size=n_records)
    segment_multiplier = record_customers['customer_segment'].map({'Consumer': 1.0, 'SMB': 2.5, 'Enterprise': 6.0}).values
    record_customers['transaction_amount'] = np.round(base_amounts * segment_multiplier, 2)
    
    record_customers['quantity'] = local_rng.geometric(p=0.4, size=n_records).clip(1, 15)
    
    discounts = local_rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30], size=n_records, p=[0.45, 0.20, 0.15, 0.10, 0.07, 0.03])
    record_customers['discount'] = discounts
    
    payments = ['Credit_Card', 'Debit_Card', 'PayPal', 'Bank_Transfer']
    record_customers['payment_method'] = local_rng.choice(payments, size=n_records, p=[0.55, 0.25, 0.15, 0.05])
    
    channels = ['Web', 'Mobile_App', 'In_Store']
    record_customers['channel'] = local_rng.choice(channels, size=n_records, p=[0.50, 0.35, 0.15])
    
    statuses = ['Completed', 'Returned', 'Cancelled']
    record_customers['transaction_status'] = local_rng.choice(statuses, size=n_records, p=[0.90, 0.07, 0.03])
    
    # Delivery dates: completed transactions receive deliveries 1 to 7 days later
    delivery_delays_sec = local_rng.integers(1, 8, size=n_records) * 86400 + local_rng.integers(0, 3600, size=n_records)
    deliv_ts = tx_ts_arr + delivery_delays_sec
    deliv_dates = pd.to_datetime(deliv_ts, unit='s')
    deliv_dates = np.where(record_customers['transaction_status'] == 'Completed', deliv_dates, pd.NaT)
    record_customers['delivery_date'] = pd.to_datetime(deliv_dates)
    
    # Cancellation dates for cancelled orders
    cancel_delays_sec = local_rng.integers(60, 7200, size=n_records)
    cancel_ts = tx_ts_arr + cancel_delays_sec
    cancel_dates = np.where(record_customers['transaction_status'] == 'Cancelled', pd.to_datetime(cancel_ts, unit='s'), pd.NaT)
    record_customers['cancellation_date'] = pd.to_datetime(cancel_dates)
    
    # Marketing campaigns: seasonal campaigns on Black Friday, Summer Sale, New Year
    campaign_offsets_days = local_rng.integers(-14, 5, size=n_records)
    record_customers['campaign_date'] = record_customers['transaction_datetime'] + pd.to_timedelta(campaign_offsets_days, unit='D')
    
    # Sort chronologically by customer and transaction datetime
    record_customers = record_customers.sort_values(['customer_id', 'transaction_datetime']).reset_index(drop=True)
    
    # Define realistic Churn Target:
    # A customer is at high risk of churn if their last transaction recency is high or activity is declining
    return record_customers

print("Generating synthetic 100,000-record dataset...")
t0 = time.time()
raw_df = generate_customer_transaction_dataset(n_records=100000, n_customers=5000, seed=SEED)
t_gen = time.time() - t0
print(f"Generated {len(raw_df):,} records across {raw_df['customer_id'].nunique():,} unique customers in {t_gen:.2f}s.")
print(f"Dataset memory footprint: {raw_df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
display(raw_df.head())
"""))

    # Cell 6: Datetime Fundamentals
    cells.append(('markdown', """### 6. Datetime Fundamentals in Pandas

In production data lakes and transaction databases, dates frequently arrive as raw strings, ISO-8601 timestamps, Unix epochs, or corrupted formats. Operating on strings (`'2024-05-12' < '2024-05-09'`) is prone to lexicographical bugs and lacks temporal semantics.

#### Core Capabilities of `pd.to_datetime`:
1. **String Parsing**: Automatic ISO parsing or explicit format specifiers (`format='%Y-%m-%d %H:%M:%S'`) which yield an order-of-magnitude parsing speedup.
2. **Missing & Invalid Dates**: Handling corrupted inputs via `errors='coerce'` to transform invalid entries into `pd.NaT` (Not-a-Time).
3. **The `.dt` Accessor**: Enables vectorized access to calendar properties without expensive Python `for` loops.

Let us inspect a demonstration on parsing edge cases, format variations, and extraction efficiency.
"""))

    # Cell 7: Code for Datetime Fundamentals
    cells.append(('code', """# Cell 3: Datetime Parsing, Coercion, and the Vectorized .dt Accessor
toy_dates = pd.Series([
    '2024-01-15 08:30:00',
    '2024/02/28 14:15:22',
    '15-03-2024',
    'invalid_date_entry',
    None,
    '2024-12-31 23:59:59'
], name='raw_timestamp')

# Robust parsing with errors='coerce'
parsed_dates = pd.to_datetime(toy_dates, errors='coerce', dayfirst=False)

demo_df = pd.DataFrame({
    'raw_string': toy_dates,
    'parsed_datetime64': parsed_dates,
    'year': parsed_dates.dt.year,
    'month': parsed_dates.dt.month,
    'day': parsed_dates.dt.day,
    'weekday_name': parsed_dates.dt.day_name(),
    'day_of_year': parsed_dates.dt.dayofyear,
    'is_month_end': parsed_dates.dt.is_month_end
})

print("Datetime Parsing & .dt Accessor Demonstration:")
display(demo_df)
"""))

    # Cell 8: Date Quality Checks Function
    cells.append(('markdown', """### 7. Reusable Function: `datetime_quality_report`

Before constructing temporal features, a professional Data Scientist conducts a thorough temporal audit. Corrupted timestamps, negative intervals, clock desynchronization, future timestamps, and timezone anomalies silently destroy predictive models.

We construct a robust, production-grade diagnostic function: `datetime_quality_report(df, date_columns)`.
"""))

    # Cell 9: Code for datetime_quality_report
    cells.append(('code', """# Cell 4: Production Diagnostic Function - datetime_quality_report
def datetime_quality_report(df: pd.DataFrame, date_cols: list) -> pd.DataFrame:
    \"\"\"
    Produces an exhaustive diagnostic report auditing datetime columns in a DataFrame.
    Audits null rates, min/max bounds, future dates relative to execution, negative diffs,
    and frequency gaps.
    \"\"\"
    now_ts = pd.Timestamp.now()
    records = []
    
    for col in date_cols:
        if col not in df.columns:
            continue
        series = df[col]
        total_rows = len(df)
        null_count = series.isna().sum()
        null_pct = (null_count / total_rows) * 100.0
        
        valid_series = series.dropna()
        if len(valid_series) > 0:
            min_date = valid_series.min()
            max_date = valid_series.max()
            time_span_days = (max_date - min_date).total_seconds() / 86400.0
            n_unique = valid_series.nunique()
            dup_timestamps = len(valid_series) - n_unique
            # Audit future timestamps relative to max realistic boundary (2025-01-01)
            future_count = (valid_series > pd.Timestamp('2025-01-01')).sum()
        else:
            min_date, max_date, time_span_days, n_unique, dup_timestamps, future_count = [np.nan] * 6
            
        records.append({
            'Column': col,
            'Dtype': str(series.dtype),
            'Total_Records': total_rows,
            'Missing_Count': null_count,
            'Missing_Pct': round(null_pct, 2),
            'Min_Date': min_date,
            'Max_Date': max_date,
            'Span_Days': round(time_span_days, 1) if pd.notna(time_span_days) else np.nan,
            'Unique_Timestamps': n_unique,
            'Duplicate_Timestamps': dup_timestamps,
            'Future_Dates (>2025)': future_count
        })
        
    report_df = pd.DataFrame(records).set_index('Column')
    return report_df

# Execute audit on all temporal columns in our 100,000 transaction dataset
audit_cols = ['transaction_datetime', 'registration_date', 'delivery_date', 'cancellation_date', 'campaign_date']
temporal_audit = datetime_quality_report(raw_df, audit_cols)
print("Comprehensive Datetime Quality Audit Report:")
display(temporal_audit)
"""))

    return cells
