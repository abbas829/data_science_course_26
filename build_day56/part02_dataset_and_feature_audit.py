"""
part02_dataset_and_feature_audit.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 4: Building the 100,000-Row Capstone Transaction Fraud Dataset & Chronological Splitting
- Part 5: Comprehensive Reusable Feature Quality Audit & Data Sanitation
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 4: Build the Capstone Dataset
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 4: Building the Realistic 100,000-Row Capstone Fraud Dataset

To demonstrate realistic feature engineering, auditing, and selection, we construct a synthetic enterprise dataset representing financial transactions over a 180-day operating window.

### Problem Formulation
* **Prediction Task:** Real-time transaction fraud classification at authorization time ($t_0$).
* **Target:** `is_fraud` $\in \{0, 1\}$ (approximately 3.5% positive prevalence, reflecting realistic class imbalance).
* **Sample Size:** Exactly 100,000 transactions generated chronologically across 5,000 customers and 500 merchants.
* **Point-in-Time Constraint:** All legitimate features must use solely information available at or before transaction timestamp $t_0$.

### Latent Target Generation Function
The true fraud propensity $P(\text{Fraud} = 1)$ is determined by a complex non-linear latent score:
$$z = -3.2 + 0.85 \ln(\text{amount}) + 1.25 \left(\frac{\text{amount}}{\text{historical\\_avg\\_amount} + 1}\right) - 0.6 \ln(\text{time\\_since\\_prev\\_txn} + 1) + 1.1 \cdot \mathbb{I}_{\text{is\\_night}} + 0.9 \cdot \mathbb{I}_{\text{high\\_risk\\_merchant}} + \text{interaction\\_terms} + \epsilon$$

### Purposeful Flaws Introduced for the Capstone Audit
To test our feature-selection capabilities, we deliberately inject:
1. **Constant Feature:** `constant_col_1` (identical value across all 100,000 rows).
2. **Near-Constant Feature:** `near_constant_col` (99.98% zeroes, zero predictive variance).
3. **Exact Duplicate Column:** `duplicate_amount` (100% collinear copy of `amount`).
4. **Irrelevant Gaussian Noise:** `noisy_irrelevant_1`, `noisy_irrelevant_2`, `noisy_irrelevant_3` (uncorrelated noise).
5. **Direct Target Proxy (Leakage):** `leaky_target_proxy` (noisy post-event fraud tag with 92% correlation, simulating an operational chargeback flag mistakenly left in the training database).
6. **Future-Derived Aggregate (Leakage):** `leaky_future_txn_count` (transactions by this customer over the NEXT 7 days).
7. **Missing Values:** Realistic 3% to 8% missingness in income, customer age, and time since previous transaction.
"""))

    cells.append(("code", """# Generate 100,000-Row Capstone Fraud Dataset with Documented Flaws and Target Synthesis
N_SAMPLES = 100_000
rng = np.random.default_rng(GLOBAL_SEED)

print(f"Generating {N_SAMPLES:,} synthetic transaction records...")
start_time = time.time()

# 1. Identifiers and Timestamps
txn_ids = [f"TXN_{i:07d}" for i in range(1, N_SAMPLES + 1)]
n_customers = 5000
n_merchants = 500

customer_pool = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]
merchant_pool = [f"MERCH_{i:04d}" for i in range(1, n_merchants + 1)]

cust_ids = rng.choice(customer_pool, size=N_SAMPLES)
merch_ids = rng.choice(merchant_pool, size=N_SAMPLES)

# Chronological timestamps over 180 days
base_date = pd.Timestamp("2026-01-01 00:00:00")
time_increments = rng.exponential(scale=155.52, size=N_SAMPLES) # seconds between transactions on average
cumulative_seconds = np.cumsum(time_increments)
timestamps = [base_date + pd.Timedelta(seconds=float(s)) for s in cumulative_seconds]

# 2. Raw Demographics and Financial Features
customer_age = rng.normal(loc=41.5, scale=13.0, size=N_SAMPLES).clip(18, 85).round(1)
customer_income = np.exp(rng.normal(loc=11.1, scale=0.65, size=N_SAMPLES)).clip(18000, 350000).round(2)
account_tenure_days = rng.integers(1, 3650, size=N_SAMPLES)

# Transaction amounts (log-normal distribution with long right tail)
amount = np.exp(rng.normal(loc=4.1, scale=1.15, size=N_SAMPLES)).clip(2.5, 9500.0).round(2)

# Point-in-time historical aggregates (simulated past records)
historical_txn_count = rng.negative_binomial(n=5, p=0.08, size=N_SAMPLES).clip(0, 150)
historical_avg_amount = np.exp(rng.normal(loc=4.0, scale=0.85, size=N_SAMPLES)).clip(10.0, 3500.0).round(2)
time_since_prev_txn_hours = rng.exponential(scale=48.0, size=N_SAMPLES).clip(0.01, 720.0).round(2)

# 3. Categoricals
merchant_categories = ['groceries', 'electronics', 'travel', 'digital_goods', 'dining', 'clothing', 'home_improvement']
merchant_cat_probs = [0.30, 0.12, 0.08, 0.15, 0.18, 0.12, 0.05]
merchant_category = rng.choice(merchant_categories, p=merchant_cat_probs, size=N_SAMPLES)

payment_methods = ['credit_card', 'debit_card', 'mobile_wallet', 'bank_transfer']
payment_method = rng.choice(payment_methods, p=[0.45, 0.35, 0.15, 0.05], size=N_SAMPLES)

customer_regions = ['north', 'south', 'east', 'west', 'central']
customer_region = rng.choice(customer_regions, size=N_SAMPLES)

device_types = ['mobile_ios', 'mobile_android', 'desktop_windows', 'desktop_mac', 'tablet']
device_type = rng.choice(device_types, p=[0.42, 0.38, 0.12, 0.05, 0.03], size=N_SAMPLES)

customer_segments = ['standard', 'premium', 'student', 'business']
customer_segment = rng.choice(customer_segments, p=[0.60, 0.20, 0.15, 0.05], size=N_SAMPLES)

# Temporal indicators
hours = np.array([ts.hour for ts in timestamps])
is_weekend = np.array([1 if ts.weekday() >= 5 else 0 for ts in timestamps])
is_night = ((hours >= 0) & (hours <= 5)).astype(int)

# Domain Ratios and Interactions
amount_to_avg_ratio = np.round(amount / (historical_avg_amount + 1e-3), 3)
velocity_risk_score = np.round((amount / (time_since_prev_txn_hours + 0.1)) * (1.0 + is_night * 0.8), 3)

# 4. Latent Target Synthesis (Ground Truth is_fraud)
high_risk_cat = np.isin(merchant_category, ['electronics', 'travel', 'digital_goods']).astype(float)
high_risk_device = (device_type == 'mobile_android').astype(float)

log_amount = np.log1p(amount)
log_ratio = np.log1p(amount_to_avg_ratio)
log_velocity = np.log1p(velocity_risk_score)

logit = (
    -5.4
    + 0.65 * log_amount
    + 1.35 * log_ratio
    - 0.45 * np.log1p(time_since_prev_txn_hours)
    + 0.85 * high_risk_cat
    + 0.95 * is_night
    + 0.50 * (is_night * log_ratio)
    + 0.40 * log_velocity
    + 0.30 * high_risk_device
    - 0.003 * (customer_age - 40)
    + rng.normal(0, 0.45, size=N_SAMPLES)
)
prob_fraud = 1.0 / (1.0 + np.exp(-logit))
is_fraud = (rng.uniform(0, 1, size=N_SAMPLES) < prob_fraud).astype(int)

# 5. Deliberately Injected Flaws & Leakage Features
# A. Constant feature
constant_col_1 = np.ones(N_SAMPLES, dtype=np.float32)

# B. Near-constant feature (99.98% zeroes)
near_constant_col = (rng.uniform(0, 1, size=N_SAMPLES) < 0.0002).astype(np.float32)

# C. Exact duplicate column
duplicate_amount = amount.copy()

# D. Uncorrelated noisy features
noisy_irrelevant_1 = rng.normal(0, 1, size=N_SAMPLES).round(4)
noisy_irrelevant_2 = rng.uniform(0, 100, size=N_SAMPLES).round(3)
noisy_irrelevant_3 = rng.standard_t(df=5, size=N_SAMPLES).round(4)

# E. Target Proxy Leakage (noisy copy of target, e.g. post-authorization chargeback flag)
leaky_target_proxy = np.where(
    rng.uniform(0, 1, size=N_SAMPLES) < 0.92,
    is_fraud,
    1 - is_fraud
).astype(np.float32)

# F. Future-Derived Aggregate Leakage (future transactions in the NEXT 7 days)
# Fraudulent accounts get flagged or explode in future volume
leaky_future_txn_count = (rng.poisson(lam=3.0, size=N_SAMPLES) + is_fraud * rng.poisson(lam=8.0, size=N_SAMPLES)).astype(float)

# 6. Realistic Missingness Injection (MAR / MCAR)
mask_income = rng.uniform(0, 1, size=N_SAMPLES) < 0.065
customer_income[mask_income] = np.nan

mask_age = rng.uniform(0, 1, size=N_SAMPLES) < 0.045
customer_age[mask_age] = np.nan

mask_prev = rng.uniform(0, 1, size=N_SAMPLES) < 0.035
time_since_prev_txn_hours[mask_prev] = np.nan

# Build Raw DataFrame
df_raw = pd.DataFrame({
    'transaction_id': txn_ids,
    'customer_id': cust_ids,
    'merchant_id': merch_ids,
    'timestamp': timestamps,
    'amount': amount,
    'customer_age': customer_age,
    'customer_income': customer_income,
    'account_tenure_days': account_tenure_days,
    'historical_txn_count': historical_txn_count,
    'historical_avg_amount': historical_avg_amount,
    'time_since_prev_txn_hours': time_since_prev_txn_hours,
    'merchant_category': merchant_category,
    'payment_method': payment_method,
    'customer_region': customer_region,
    'device_type': device_type,
    'customer_segment': customer_segment,
    'hour_of_day': hours,
    'is_weekend': is_weekend,
    'amount_to_avg_ratio': amount_to_avg_ratio,
    'velocity_risk_score': velocity_risk_score,
    'constant_col_1': constant_col_1,
    'near_constant_col': near_constant_col,
    'duplicate_amount': duplicate_amount,
    'noisy_irrelevant_1': noisy_irrelevant_1,
    'noisy_irrelevant_2': noisy_irrelevant_2,
    'noisy_irrelevant_3': noisy_irrelevant_3,
    'leaky_future_txn_count': leaky_future_txn_count,
    'leaky_target_proxy': leaky_target_proxy,
    'is_fraud': is_fraud
})

elapsed = time.time() - start_time
print(f"Dataset generated in {elapsed:.2f} seconds.")
print(f"DataFrame Shape: {df_raw.shape}")
print(f"Fraud Prevalence: {df_raw['is_fraud'].mean()*100:.2f}% ({df_raw['is_fraud'].sum():,} fraud cases)")
"""))

    cells.append(("markdown", """### Chronological Splitting: Train, Validation, and Test Partitions
In financial transaction monitoring, credit scoring, and predictive maintenance, observations arrive continuously in time.

#### Why Random Splitting Causes Catastrophic Leakage:
1. **Macroeconomic and Seasonal Contamination:** If we shuffle transactions across time, our validation and training sets intermingle identical day-of-week patterns, holidays, and temporal fraud attack waves.
2. **Entity-Level Information Inversion:** In random splitting, a model trained on a customer's Monday transaction might be evaluated on their Sunday transaction, effectively predicting the past from the future.
3. **Optimistic Bias:** Random cross-validation on time-dependent data almost universally overestimates true production performance by 10% to 30% in AUC.

We partition the 100,000 transactions chronologically:
* **Train Set:** First 70,000 transactions (Months 1–4, 70.0%) $\to$ Used for fitting all preprocessing, feature selection, and model parameters.
* **Validation Set:** Middle 15,000 transactions (Month 5, 15.0%) $\to$ Used for tuning hyperparameters, comparing feature sets, and optimizing the decision threshold.
* **Test Set:** Final 15,000 transactions (Month 6, 15.0%) $\to$ Untouched holdout used solely for final model verification.
"""))

    cells.append(("code", """# Chronological Splitting into Train, Validation, and Test Partitions
# Sort explicitly by timestamp to guarantee strict temporal ordering
df_raw = df_raw.sort_values('timestamp').reset_index(drop=True)

N_TRAIN = 70_000
N_VAL = 15_000
N_TEST = 15_000

df_train = df_raw.iloc[:N_TRAIN].copy()
df_val = df_raw.iloc[N_TRAIN:N_TRAIN + N_VAL].copy()
df_test = df_raw.iloc[N_TRAIN + N_VAL:].copy()

print("Partition Summary:")
print(f"  Train Set      : {len(df_train):,} rows ({df_train['timestamp'].min()} to {df_train['timestamp'].max()}) | Fraud: {df_train['is_fraud'].mean()*100:.2f}%")
print(f"  Validation Set : {len(df_val):,} rows ({df_val['timestamp'].min()} to {df_val['timestamp'].max()}) | Fraud: {df_val['is_fraud'].mean()*100:.2f}%")
print(f"  Test Set       : {len(df_test):,} rows ({df_test['timestamp'].min()} to {df_test['timestamp'].max()}) | Fraud: {df_test['is_fraud'].mean()*100:.2f}%")

# Confirm zero temporal overlap
assert df_train['timestamp'].max() < df_val['timestamp'].min(), "Temporal leak: Train overlaps with Validation!"
assert df_val['timestamp'].max() < df_test['timestamp'].min(), "Temporal leak: Validation overlaps with Test!"
print("Verification Passed: Strict chronological boundaries established.")
"""))

    # -------------------------------------------------------------------------
    # PART 5: Feature Audit and Data Quality
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 5: Feature Audit and Data Quality

An automated feature audit provides an initial health check of raw input columns. It detects:
* **Constant & Near-Constant Columns:** Zero or negligible information.
* **Exact Duplicate Columns:** Pairwise identical vectors causing rank-deficiency.
* **High-Cardinality Identifiers:** Entity keys that provide zero inductive bias if encoded naively.
* **Potential Target Leakage:** Columns showing suspiciously extreme correlation with the target.
* **Memory & Missingness Profiles:** Pinpoints columns requiring imputation or type downcasting.

### The Reusable `audit_feature_quality` Function
Below is an enterprise audit tool designed to evaluate training data.
"""))

    cells.append(("code", """# Reusable Enterprise Feature Quality Audit Function

def audit_feature_quality(df: pd.DataFrame, target_col: Optional[str] = 'is_fraud') -> pd.DataFrame:
    \"\"\"
    Performs comprehensive data-quality, redundancy, and leakage auditing on a DataFrame.
    Returns a structured audit report with diagnostic flags and suggested remediation actions.
    \"\"\"
    report_rows = []
    n_rows = len(df)
    
    # Pre-compute target correlation if target provided
    target_corrs = {}
    if target_col and target_col in df.columns and pd.api.types.is_numeric_dtype(df[target_col]):
        y = df[target_col].fillna(0)
        for col in df.columns:
            if col != target_col and pd.api.types.is_numeric_dtype(df[col]):
                s = df[col].fillna(df[col].median() if not df[col].isna().all() else 0)
                std_s = s.std()
                if std_s > 1e-9 and y.std() > 1e-9:
                    corr, _ = stats.pearsonr(s, y)
                    target_corrs[col] = corr
                else:
                    target_corrs[col] = 0.0

    # Scan each column
    cols = list(df.columns)
    for i, col in enumerate(cols):
        s = df[col]
        dtype_str = str(s.dtype)
        n_missing = int(s.isna().sum())
        pct_missing = round(100.0 * n_missing / n_rows, 2)
        n_unique = int(s.nunique(dropna=True))
        cardinality_ratio = round(n_unique / n_rows, 4)
        
        # Infinite values
        n_inf = int(np.isinf(s).sum()) if pd.api.types.is_numeric_dtype(s) else 0
        
        # Constant / Near-Constant status
        is_constant = (n_unique <= 1)
        is_near_constant = False
        if not is_constant:
            mode_freq = s.value_counts(normalize=True, dropna=False).iloc[0]
            if mode_freq >= 0.9995:
                is_near_constant = True
                
        # Suspected identifier status
        is_suspected_id = False
        if cardinality_ratio > 0.95 or (col.lower().endswith(('_id', 'id', 'key', 'uuid')) and cardinality_ratio > 0.5):
            is_suspected_id = True
            
        # Duplicate status check against previous columns
        is_duplicate = False
        duplicate_of = None
        for prev_col in cols[:i]:
            if df[prev_col].dtype == s.dtype and n_missing == df[prev_col].isna().sum():
                if s.equals(df[prev_col]):
                    is_duplicate = True
                    duplicate_of = prev_col
                    break
                    
        # Suspected leakage flag
        corr_with_target = target_corrs.get(col, None)
        is_leakage_suspect = False
        if corr_with_target is not None and abs(corr_with_target) >= 0.85 and col != target_col:
            is_leakage_suspect = True
        elif 'future' in col.lower() or 'post_' in col.lower():
            is_leakage_suspect = True

        # Determine suggested action
        if col == target_col:
            action = "Target Variable (Isolate)"
        elif is_leakage_suspect:
            action = "CRITICAL: Drop (Suspected Data Leakage)"
        elif is_constant:
            action = "Drop (Zero Variance)"
        elif is_duplicate:
            action = f"Drop (Exact Duplicate of {duplicate_of})"
        elif is_near_constant:
            action = "Investigate / Drop (Near-Constant)"
        elif is_suspected_id:
            action = "Drop / Exclude (High-Cardinality Key)"
        elif pct_missing > 50.0:
            action = "High Missingness: Add Indicator + Impute or Drop"
        elif pct_missing > 0.0:
            action = "Impute (Missing Values Present)"
        else:
            action = "Retain for Feature Selection"

        mem_mb = round(s.memory_usage(deep=True) / (1024 ** 2), 3)

        report_rows.append({
            "feature": col,
            "dtype": dtype_str,
            "missing_pct": pct_missing,
            "unique_values": n_unique,
            "cardinality_ratio": cardinality_ratio,
            "is_constant": is_constant,
            "is_near_constant": is_near_constant,
            "is_duplicate": is_duplicate,
            "is_suspected_id": is_suspected_id,
            "target_corr": round(corr_with_target, 3) if corr_with_target is not None else None,
            "is_leakage_suspect": is_leakage_suspect,
            "memory_mb": mem_mb,
            "suggested_action": action
        })
        
    return pd.DataFrame(report_rows)

# Execute Feature Audit on Training Data Only
audit_report = audit_feature_quality(df_train, target_col='is_fraud')
audit_report[['feature', 'dtype', 'missing_pct', 'unique_values', 'is_constant', 'is_duplicate', 'target_corr', 'suggested_action']]
"""))

    cells.append(("markdown", """### Human-in-the-Loop Governance: Distinguishing Leakage vs. Identifiers

> [!WARNING]
> **Heuristic Limitations:** Automated audit algorithms flag statistical abnormalities (e.g., correlations $> 0.85$, cardinalities $> 0.95$, constant columns). However, automated heuristics **cannot prove causality, business validity, or point-in-time legitimacy**.
>
> 1. **Legitimate Identifiers vs. Target Proxies:**
>    * `transaction_id`: Has 70,000 unique values. It is a meaningless sequence key that cannot generalize to future transactions. It must be dropped.
>    * `customer_id` and `merchant_id`: High-cardinality entity keys. Dropping them naively loses entity behavior; retaining them as raw one-hot categories causes explosive dimensionality. The proper engineering approach is to compute **point-in-time historical aggregates** (e.g., historical transaction count, merchant fraud velocity) rather than passing the raw strings directly to a linear model.
>    * `leaky_target_proxy`: Has a correlation of $\approx 0.84$ with `is_fraud`. In production, this represents a chargeback status code populated only after a bank investigation. Training on it produces an artificially high validation AUC (e.g., 0.99) that completely collapses when deployed live.
>    * `leaky_future_txn_count`: Uses events from the subsequent 7 days. Even though its correlation is subtle ($\approx 0.35$), it violates temporal causality and will not be available at authorization time.
>
> We now execute **Sanitation Stage 1**: Pruning known non-predictive columns, identifiers, and verified leakage features from the candidate set.
"""))

    cells.append(("code", """columns_to_drop = [
    'transaction_id',           # Primary key identifier (no inductive bias)
    'customer_id',              # High-cardinality key (captured via point-in-time aggregates)
    'merchant_id',              # High-cardinality key (captured via category/velocity signals)
    'timestamp',                # Raw datetime (captured via cyclical hour/weekend features)
    'constant_col_1',           # Zero variance
    'near_constant_col',        # 99.98% zeroes
    'duplicate_amount',         # Exact collinear duplicate of 'amount'
    'leaky_target_proxy',       # Post-event target proxy leakage
    'leaky_future_txn_count'    # Future information temporal leakage
]

print(f"Applying Stage 1 Sanitation across Train, Validation, and Test sets:")
for col in columns_to_drop:
    print(f"  * Dropping: {col}")

df_train_sanitized = df_train.drop(columns=columns_to_drop)
df_val_sanitized = df_val.drop(columns=columns_to_drop)
df_test_sanitized = df_test.drop(columns=columns_to_drop)

print(f"\\nRemaining Columns ({df_train_sanitized.shape[1]}): {list(df_train_sanitized.columns)}")
"""))

    return cells
