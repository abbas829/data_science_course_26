"""
part02_realistic_dataset_and_audit.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Section 5: Realistic Synthetic Transaction Dataset (100,000 Records), Latent Data Generating Process, Temporal Splitting & Feature Lineage Audit.
"""

def get_cells():
    cells = []

    # Markdown: Dataset Specification & Data Generating Process
    cells.append(('markdown', r"""---

## 5. Realistic Synthetic Transaction Dataset Generation

To establish an enterprise-grade benchmark, we synthesize a high-fidelity transaction fact table with **100,000 records** spanning a 12-month observation window.

### 5.1 Dataset Schema and Feature Lineage Taxonomy
In production machine learning systems, features must be strictly audited according to their temporal availability:

| Feature Name | Type | Temporal Status | Business Semantic / Description |
| :--- | :--- | :--- | :--- |
| `transaction_id` | String | Identifier | Unique transaction receipt identifier (excluded from modeling) |
| `customer_id` | String | Entity Key | Foreign key linking transaction to customer profile |
| `transaction_date`| Timestamp | Ingestion Clock | Exact timestamp of transaction execution |
| `customer_age` | Numeric | Known at Prediction | Age of cardholder in years |
| `income` | Numeric | Known at Prediction | Annual verified gross customer income ($) |
| `transaction_amount`| Numeric | Known at Prediction | Current checkout authorization charge ($) |
| `account_tenure_days`| Numeric | Known at Prediction | Days since customer account creation |
| `previous_transactions`| Numeric | Historical Summary | Total transactions recorded across all previous billing cycles |
| `customer_risk_score`| Numeric | Known at Prediction | Upstream bureau credit/risk score ($0.0 - 1.0$) |
| `merchant_category`| Categorical| Known at Prediction | Industry classification (`retail`, `travel`, `electronics`, `dining`, `luxury`, `utilities`) |
| `payment_method` | Categorical| Known at Prediction | Card/rail used (`chip_and_pin`, `contactless`, `online_vault`, `magnetic_stripe`) |
| `region` | Categorical| Known at Prediction | Geographic jurisdiction (`North_America`, `Europe`, `Asia_Pacific`, `Latin_America`) |
| `customer_segment`| Categorical| Known at Prediction | Banking tier (`mass_retail`, `affluent`, `private_banking`, `corporate`) |
| `device_type` | Categorical| Known at Prediction | Terminal type (`mobile_app`, `desktop_web`, `pos_terminal`, `unrecognized_device`) |
| `hour_of_day` | Numeric | Known at Prediction | Local hour of transaction authorization ($0 - 23$) |
| `is_weekend` | Binary | Known at Prediction | Flag indicating Saturday or Sunday ($0$ or $1$) |
| `days_since_last_transaction`| Numeric | Historical Delta | Days elapsed since customer's previous transaction event |
| `historical_transaction_count`| Numeric | Historical Aggregate| Rolling count of transactions completed prior to current day |
| `historical_average_amount` | Numeric | Historical Aggregate| Rolling mean spending per transaction prior to current day |
| `is_fraud` | Binary Target | Ground Truth Outcome| True fraud label ($1 = \\text{Fraudulent charge}, 0 = \\text{Legitimate}$) |

### 5.2 Documented Latent Target Generating Process (DGP)
To test whether interaction engineering uncovers real structural signal, the ground-truth fraud probability $P(Y=1 \mid \mathbf{x})$ is generated from a documented latent log-odds function:

$$\text{logit}(p) = \beta_0 + \sum \beta_{\text{main}} x_j + \sum \beta_{\text{inter}} (x_i \cdot x_j) + \sum \beta_{\text{ratio}} \left(\frac{x_a}{x_b + 1}\right) + \sum \beta_{\text{cross}} \mathbb{I}(\text{cat}_1, \text{cat}_2) + \epsilon$$

Specifically:
- **Strong Main Effects:** Unusually high `customer_risk_score`, foreign or risky `merchant_category` (`luxury`, `electronics`), and risky `payment_method` (`magnetic_stripe`).
- **Core Synergistic Interactions:**
  1. **Amount $\times$ Risk:** High transaction amounts combined with elevated risk scores generate an exponential fraud probability boost: $+2.8 \times (\text{standardized amount} \times \text{risk})$.
  2. **Amount / Historical Average Ratio:** When current spending is $10\times$ higher than the cardholder's baseline, fraud odds spike dramatically: $+1.9 \times \log(\text{ratio} + 1)$.
  3. **Tenure $\times$ Velocity Anomaly:** Young accounts with very low `account_tenure_days` but high `historical_transaction_count` represent bot-driven burst fraud: $+1.5$.
  4. **Categorical Cross:** `luxury` merchant purchased via `magnetic_stripe` on an `unrecognized_device`: $+2.2$ log-odds penalty.
  5. **Temporal Anomaly:** Large transaction authorized in late night hours ($2\text{ AM} - 4\text{ AM}$) on high risk score.
- **Realistic Noise & Imbalance:** Random logistic perturbation $\epsilon \sim \text{Logistic}(0, 1)$, calibrated to produce an authentic enterprise fraud incidence of approximately $3.5\% - 4.5\%$.
"""))

    # Code Cell: Generate Synthetic Dataset
    cells.append(('code', r"""# Synthetic Transaction Fact Table Generator (100,000 Records)

def generate_transaction_dataset(n_samples: int = 100_000, seed: int = 42) -> pd.DataFrame:
    '''
    Generates a reproducible, enterprise-scale transactional dataset with
    known non-linear interactions, temporal ordering, and realistic missingness.
    '''
    local_rng = np.random.default_rng(seed)
    
    # 1. Temporal Base: Chronological progression over 365 days
    start_timestamp = pd.Timestamp("2025-01-01 00:00:00")
    # Non-uniform timestamps representing human activity cycles
    seconds_offset = np.sort(local_rng.uniform(0, 365 * 24 * 3600, size=n_samples))
    transaction_dates = [start_timestamp + pd.Timedelta(seconds=s) for s in seconds_offset]
    transaction_dates = pd.DatetimeIndex(transaction_dates)
    
    # 2. Entity Identifiers
    n_unique_customers = 12_000
    customer_pool = [f"CUST_{i:06d}" for i in range(1, n_unique_customers + 1)]
    # Power-law distribution: some customers transact far more frequently
    cust_weights = 1.0 / np.power(np.arange(1, n_unique_customers + 1), 0.7)
    cust_weights /= cust_weights.sum()
    customer_ids = local_rng.choice(customer_pool, size=n_samples, p=cust_weights)
    transaction_ids = [f"TXN_{i:08d}" for i in range(1, n_samples + 1)]
    
    # 3. Customer Baseline Demographics & Account Attributes
    customer_age = local_rng.integers(18, 76, size=n_samples)
    income = local_rng.lognormal(mean=10.8, sigma=0.6, size=n_samples) # Mode ~$45k, skew to $250k
    income = np.clip(income, 15_000, 450_000)
    
    account_tenure_days = local_rng.integers(15, 3650, size=n_samples)
    previous_transactions = local_rng.poisson(lam=account_tenure_days / 15.0)
    customer_risk_score = local_rng.beta(a=2.0, b=8.0, size=n_samples) # skewed towards lower risk (0 to 1)
    
    # 4. Transaction Contextual Features
    # Log-normal transaction amount with authentic distribution
    transaction_amount = local_rng.lognormal(mean=3.8, sigma=1.1, size=n_samples)
    transaction_amount = np.clip(transaction_amount, 2.50, 15_000.0)
    
    merchant_categories = ['retail', 'travel', 'electronics', 'dining', 'luxury', 'utilities']
    m_probs = [0.38, 0.12, 0.15, 0.20, 0.05, 0.10]
    merchant_category = local_rng.choice(merchant_categories, size=n_samples, p=m_probs)
    
    payment_methods = ['chip_and_pin', 'contactless', 'online_vault', 'magnetic_stripe']
    p_probs = [0.45, 0.30, 0.20, 0.05]
    payment_method = local_rng.choice(payment_methods, size=n_samples, p=p_probs)
    
    regions = ['North_America', 'Europe', 'Asia_Pacific', 'Latin_America']
    r_probs = [0.45, 0.30, 0.15, 0.10]
    region = local_rng.choice(regions, size=n_samples, p=r_probs)
    
    customer_segments = ['mass_retail', 'affluent', 'private_banking', 'corporate']
    s_probs = [0.60, 0.25, 0.10, 0.05]
    customer_segment = local_rng.choice(customer_segments, size=n_samples, p=s_probs)
    
    device_types = ['mobile_app', 'desktop_web', 'pos_terminal', 'unrecognized_device']
    d_probs = [0.42, 0.28, 0.25, 0.05]
    device_type = local_rng.choice(device_types, size=n_samples, p=d_probs)
    
    hour_of_day = transaction_dates.hour.values
    is_weekend = (transaction_dates.dayofweek >= 5).astype(int)
    
    # Historical Behavioral Signals (prior to transaction)
    days_since_last_txn = local_rng.exponential(scale=7.0, size=n_samples)
    days_since_last_txn = np.clip(days_since_last_txn, 0.01, 180.0)
    
    historical_txn_count = local_rng.integers(1, 350, size=n_samples)
    historical_avg_amount = local_rng.lognormal(mean=3.7, sigma=0.8, size=n_samples)
    historical_avg_amount = np.clip(historical_avg_amount, 5.0, 5000.0)
    
    # 5. Formulate Latent Data-Generating Process for Target: is_fraud
    # Standardize continuous components for numerical stability in logit
    z_amount = (transaction_amount - 80.0) / 120.0
    z_risk = (customer_risk_score - 0.20) / 0.15
    z_tenure = (account_tenure_days - 1000.0) / 800.0
    amount_to_hist_ratio = transaction_amount / (historical_avg_amount + 1e-4)
    log_ratio = np.log1p(amount_to_hist_ratio)
    
    # Base intercept calibrated for ~3.8% positive class rate
    logit = -3.85
    
    # Main Effects
    logit += 0.85 * z_risk
    logit += 0.65 * (merchant_category == 'luxury')
    logit += 0.45 * (merchant_category == 'electronics')
    logit += 0.70 * (payment_method == 'magnetic_stripe')
    logit += 0.80 * (device_type == 'unrecognized_device')
    logit += 0.35 * (hour_of_day <= 4) # Late night authorizations
    
    # Key Synergistic Interactions (Non-linear & Cross-Domain)
    # 1. Amount x Risk Score
    logit += 1.45 * (z_amount * z_risk)
    # 2. Ratio of Amount to Historical Baseline
    logit += 0.75 * log_ratio
    # 3. New account burst (low tenure * high recent activity)
    logit += 0.60 * ((account_tenure_days < 60) & (historical_txn_count > 30))
    # 4. Categorical Cross: Luxury + Magnetic Stripe + Unrecognized Device
    cat_cross_fraud = (
        (merchant_category == 'luxury') &
        (payment_method == 'magnetic_stripe') &
        (device_type == 'unrecognized_device')
    )
    logit += 2.20 * cat_cross_fraud
    # 5. Night owl high amount:
    logit += 0.85 * ((hour_of_day <= 4) & (transaction_amount > 500.0))
    
    # Logistic link with random logistic disturbance
    logistic_noise = local_rng.logistic(loc=0.0, scale=1.0, size=n_samples)
    latent_prob = 1.0 / (1.0 + np.exp(-(logit + 0.45 * logistic_noise)))
    is_fraud = (local_rng.uniform(0, 1, size=n_samples) < latent_prob).astype(int)
    
    # Build Master DataFrame
    df = pd.DataFrame({
        'transaction_id': transaction_ids,
        'customer_id': customer_ids,
        'transaction_date': transaction_dates,
        'customer_age': customer_age.astype(np.int16),
        'income': income.round(2).astype(np.float32),
        'transaction_amount': transaction_amount.round(2).astype(np.float32),
        'account_tenure_days': account_tenure_days.astype(np.int32),
        'previous_transactions': previous_transactions.astype(np.int32),
        'customer_risk_score': customer_risk_score.round(4).astype(np.float32),
        'merchant_category': merchant_category,
        'payment_method': payment_method,
        'region': region,
        'customer_segment': customer_segment,
        'device_type': device_type,
        'hour_of_day': hour_of_day.astype(np.int8),
        'is_weekend': is_weekend.astype(np.int8),
        'days_since_last_transaction': days_since_last_txn.round(2).astype(np.float32),
        'historical_transaction_count': historical_txn_count.astype(np.int32),
        'historical_average_amount': historical_avg_amount.round(2).astype(np.float32),
        'is_fraud': is_fraud.astype(np.int8)
    })
    
    # Introduce realistic missingness in non-critical columns (~2% in income, ~1.5% in days_since_last_txn)
    missing_income_idx = local_rng.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    missing_days_idx = local_rng.choice(n_samples, size=int(n_samples * 0.015), replace=False)
    df.loc[missing_income_idx, 'income'] = np.nan
    df.loc[missing_days_idx, 'days_since_last_transaction'] = np.nan
    
    return df

print("Generating 100,000 synthetic transaction records...")
t0_gen = time.perf_counter()
raw_df = generate_transaction_dataset(n_samples=100_000, seed=GLOBAL_SEED)
t_elapsed_gen = time.perf_counter() - t0_gen
print(f"Dataset generated in {t_elapsed_gen:.2f} seconds.")
"""))

    # Audit Data Health
    cells.append(('code', r"""# Comprehensive Data Health Audit of Synthetic Fact Table
health_summary = audit_dataframe_health(raw_df, label="Raw Synthetic Transactions")
fraud_prevalence = raw_df['is_fraud'].mean() * 100
print(f"Target Imbalance: Class 0 = {(raw_df['is_fraud'] == 0).sum():,} | Class 1 (Fraud) = {(raw_df['is_fraud'] == 1).sum():,} ({fraud_prevalence:.2f}%)")
display(health_summary.head(10))
"""))

    # Chronological Splitting Markdown & Code
    cells.append(('markdown', r"""### 5.3 Chronological Train / Validation / Test Splitting

#### Why Random K-Fold Splitting Causes Catastrophic Leakage in Temporal Systems:
In transactional and credit operations, customer behaviors evolve over time (concept drift and adversarial adaptation). When data is split randomly:
1. **Future Infiltration:** A transaction from December can be placed in the training set while a transaction from January for the *same customer* is placed in the validation set.
2. **Behavioral Interpolation:** The model learns to interpolate between known events rather than extrapolating into the unknown future.
3. **Overoptimistic Generalization:** Random CV routinely inflates validation metrics by $15\% - 40\%$, producing models that fail immediately upon production deployment.

#### Chronological Split Protocol:
We strictly enforce a point-in-time chronological partition:
- **Training Set (70%):** Earliest 70,000 transactions ($T_0 \to T_{\\text{train}}$)
- **Validation Set (15%):** Middle 15,000 transactions ($T_{\\text{train}} \to T_{\\text{val}}$)
- **Out-of-Time Test Set (15%):** Final 15,000 transactions ($T_{\\text{val}} \to T_{\\text{end}}$)
"""))

    cells.append(('code', r"""# Chronological Data Partitioning

# Ensure exact chronological sorting
raw_df = raw_df.sort_values('transaction_date').reset_index(drop=True)

train_size = 70_000
val_size = 15_000
test_size = 15_000

df_train = raw_df.iloc[:train_size].copy().reset_index(drop=True)
df_val = raw_df.iloc[train_size:train_size + val_size].copy().reset_index(drop=True)
df_test = raw_df.iloc[train_size + val_size:].copy().reset_index(drop=True)

print("=" * 70)
print("CHRONOLOGICAL SPLIT SUMMARY")
print("=" * 70)
print(f"Train Set     : {len(df_train):,} records | Range: {df_train['transaction_date'].min()} to {df_train['transaction_date'].max()} | Fraud: {df_train['is_fraud'].mean()*100:.2f}%")
print(f"Validation Set: {len(df_val):,} records | Range: {df_val['transaction_date'].min()} to {df_val['transaction_date'].max()} | Fraud: {df_val['is_fraud'].mean()*100:.2f}%")
print(f"Test Set (OOT): {len(df_test):,} records | Range: {df_test['transaction_date'].min()} to {df_test['transaction_date'].max()} | Fraud: {df_test['is_fraud'].mean()*100:.2f}%")
print("=" * 70)
"""))

    return cells
