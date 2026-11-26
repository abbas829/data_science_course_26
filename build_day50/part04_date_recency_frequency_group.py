"""
part04_date_recency_frequency_group.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Sections 17 to 22:
- Sec 17: Date Feature Engineering (signup_date, last_activity_date, tenure)
- Sec 18: Recency Features (recency decay, activity_recency_ratio)
- Sec 19: Frequency Encoding (Training-only calculation, handling unseen levels)
- Sec 20: Group-Based Features (Safe vs Unsafe group statistics, target leakage prevention)
- Sec 21: Aggregation Features with 250,000 Transactions Dataset (Entity-level rollup)
- Sec 22: Time-Aware Aggregations (7-day, 30-day, 90-day windows, temporal cutoff)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 17 & 18 Date & Recency Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 17. Date Feature Engineering: Unlocking Temporal Dynamics

Raw timestamps (e.g. `2021-04-14 09:22:15`) cannot be fed directly into machine learning models. Instead, we extract **cyclical, ordinal, and elapsed duration representations**:

```text
       Raw Timestamp                    Calendar Components                  Duration Metrics
┌──────────────────────────┐        ┌────────────────────────────┐      ┌─────────────────────────┐
│ signup_date              │───────>│ signup_year                │─────>│ customer_tenure_days    │
│ 2021-04-14               │        │ signup_month               │      │ customer_tenure_months  │
│                          │        │ signup_quarter             │      │                         │
│ last_activity_date       │        │ signup_weekday             │      │ days_since_last_activity│
│ 2026-09-22               │        │ last_activity_weekday      │      │ activity_recency_ratio  │
└──────────────────────────┘        └────────────────────────────┘      └─────────────────────────┘
```

### Components Engineered:
1. **Calendar Components**:
   * `signup_year`, `signup_month`, `signup_quarter`, `signup_weekday`
   * `last_activity_weekday`
2. **Tenure & Age**:
   * `customer_tenure_days = (reference_date - signup_date).days`
   * `customer_tenure_months = customer_tenure_days / 30.4375`

---

## 18. Recency Features: "Recency is More Informative Than Raw Dates"

In customer analytics, marketing response, and credit risk, **recency of engagement** is one of the strongest predictors of churn and distress:
* A customer who logged in **yesterday** is highly engaged.
* A customer who hasn't logged in for **150 days** is either dormant, churned, or experiencing severe operational dislocation.

### The Recency Ratio:
$$\text{activity\_recency\_ratio} = \frac{\text{days\_since\_last\_activity}}{\text{customer\_tenure\_days} + 1}$$
* If close to $0.0$: Customer was active very recently relative to their lifetime.
* If close to $1.0$: Customer signed up and immediately abandoned the platform.
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Markdown — Section 19 Frequency Encoding
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 19. Frequency Features: Leakage-Safe Frequency Encoding

When categorical variables possess **moderate to high cardinality** (e.g., cities, postal codes, product categories), One-Hot Encoding creates sparse, high-dimensional matrices that drastically increase memory and model variance.

### Frequency Encoding Mechanics:
Convert each category string into its **empirical probability of occurrence** in the training distribution:
$$\text{Freq}(c) = \frac{\sum_{i=1}^{N_{\text{train}}} \mathbb{I}(X_i = c)}{N_{\text{train}}}$$

```text
Category Level      Count in Train (N=64,000)      Frequency Feature Value
'New York'          12,800                         0.2000
'Los Angeles'        9,600                         0.1500
'Dallas'             3,200                         0.0500
'Unseen in Test'         0                         0.0000 (Imputed with fallback)
```

### Critical Leakage Safeguards:
1. **Train-Only Calculation**: Frequencies must be computed **strictly on `X_train`**. Never compute frequencies on the full dataset before splitting!
2. **Handling Unseen Levels in Production**: If a test sample arrives with a category not present in `X_train`, map it to `0.0` or the minimum training frequency.
"""))

    # -------------------------------------------------------------------------
    # CELL 3: Markdown — Section 20 Group-Based Features & Leakage
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 20. Group-Based Features: Contextual Statistics & Leakage Prevention

Group-based features benchmark an individual's behavior against their peer cohort:
* `average_spend_by_city`
* `average_income_by_employment_type`
* `average_credit_score_by_segment`
* `income_relative_to_employment_mean = annual_income / group_mean_income`

### The Critical Leakage Trap:
```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        THE GROUP-STATISTICS LEAKAGE DISASTER                           │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ ❌ THE WRONG (LEAKY) WAY:                                                              │
│    df['city_mean_spend'] = df.groupby('city')['monthly_spend'].transform('mean')       │
│    X_train, X_test, y_train, y_test = train_test_split(df, ...)                        │
│    --> Fails in Production! Test set spending data was blended into training features!  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  THE CORRECT (LEAKAGE-SAFE) WAY:                                                      │
│    1. Split first: X_train, X_test                                                     │
│    2. Compute mapping table on X_train only:                                           │
│       city_spend_map = X_train.groupby('city')['monthly_spend'].mean()                 │
│       global_train_mean = X_train['monthly_spend'].mean()                              │
│    3. Map to X_train and X_test using .map().fillna(global_train_mean)                 │
└────────────────────────────────────────────────────────────────────────────────────────┘
```
"""))

    # -------------------------------------------------------------------------
    # CELL 4: Markdown — Section 21 & 22 Aggregation & Time-Aware Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 21. Multi-Table Aggregation Features: 250,000-Row Transaction Engine

In real-world data science, raw data rarely lives in a single flat table. Predictive signals are buried in **one-to-many transactional event logs**:

```text
┌───────────────────────────┐         ┌────────────────────────────────────────────────────────────┐
│      CUSTOMERS TABLE      │         │                     TRANSACTIONS TABLE                     │
├───────────────────────────┤         ├────────────────────────────────────────────────────────────┤
│ customer_id: CUST_00001   │ 1 ────> N │ tx_id: TX_000001, customer_id: CUST_00001, amount: $120.50│
│ customer_id: CUST_00002   │         │ tx_id: TX_000002, customer_id: CUST_00001, amount:  $45.10│
└───────────────────────────┘         └────────────────────────────────────────────────────────────┘
                                                      │
                                                      ▼ Entity-Level Aggregation (.groupby)
                                      ┌────────────────────────────────────────────────────────────┐
                                      │ • total_transaction_amount (sum)                           │
                                      │ • transaction_count (count)                                │
                                      │ • avg_transaction_amount (mean)                            │
                                      │ • median_transaction_amount (median)                       │
                                      │ • max_transaction_amount (max)                             │
                                      │ • min_transaction_amount (min)                             │
                                      │ • transaction_amount_std (volatility)                      │
                                      └────────────────────────────────────────────────────────────┘
```

---

## 22. Time-Aware Aggregations: Lookback Windows & Temporal Horizon

Event logs allow us to measure **spending velocity** across fixed rolling lookback windows:
* `spending_last_7_days`: Short-term spike detection.
* `spending_last_30_days`: Immediate cash outflow.
* `spending_last_90_days`: Medium-term expenditure baseline.
* `spending_velocity_30_vs_90`:
  $$\text{spending\_velocity} = \frac{\text{spending\_last\_30\_days}}{\frac{1}{3} \times \text{spending\_last\_90\_days} + 1.0}$$
  * A velocity $> 1.5$ signals accelerating expenditure (liquidity stress).
  * A velocity $< 0.5$ signals sudden contraction (disengagement or loss of credit).
"""))

    # -------------------------------------------------------------------------
    # CELL 5: Code — Transaction Generation & Aggregation Pipeline
    # -------------------------------------------------------------------------
    code_tx_agg = r"""# =============================================================================
# SYNTHESIS & AGGREGATION: 250,000 TRANSACTION EVENT LOG
# =============================================================================
def generate_and_aggregate_transactions(customer_df, n_transactions=250000, random_state=42):
    rng = np.random.default_rng(random_state)
    t0 = time.time()
    print(f"Synthesizing high-velocity transaction event log (N = {n_transactions:,})...")
    
    # Sample customer IDs proportionally
    customer_ids = customer_df['customer_id'].values
    tx_customer_ids = rng.choice(customer_ids, size=n_transactions)
    
    # Transaction IDs
    tx_ids = np.array([f"TX_{i:08d}" for i in range(1, n_transactions + 1)])
    
    # Transaction Types
    tx_types = rng.choice(['POS', 'Online', 'ATM', 'Transfer', 'BillPay'], size=n_transactions, p=[0.40, 0.35, 0.10, 0.10, 0.05])
    
    # Transaction Amounts (Lognormal distribution)
    base_amounts = rng.lognormal(mean=3.8, sigma=1.0, size=n_transactions)
    tx_amounts = np.clip(base_amounts, 2.0, 5000.0).round(2)
    
    # Transaction Dates within the last 180 days relative to 2026-09-30
    ref_date = datetime(2026, 9, 30)
    days_ago = rng.integers(0, 180, size=n_transactions)
    tx_dates = [ref_date - timedelta(days=int(d)) for d in days_ago]
    
    # Create Transaction DataFrame
    df_tx = pd.DataFrame({
        'transaction_id': tx_ids,
        'customer_id': tx_customer_ids,
        'transaction_amount': tx_amounts,
        'transaction_date': pd.to_datetime(tx_dates),
        'transaction_type': tx_types,
        'days_ago': days_ago
    })
    
    print(f"Transactions generated in {time.time() - t0:.2f}s. Calculating multi-level customer aggregations...")
    t1 = time.time()
    
    # 1. Full-History Aggregations per customer
    tx_agg_full = df_tx.groupby('customer_id').agg(
        total_tx_amount=('transaction_amount', 'sum'),
        tx_count=('transaction_amount', 'count'),
        avg_tx_amount=('transaction_amount', 'mean'),
        median_tx_amount=('transaction_amount', 'median'),
        max_tx_amount=('transaction_amount', 'max'),
        min_tx_amount=('transaction_amount', 'min'),
        tx_amount_std=('transaction_amount', 'std')
    ).reset_index()
    
    tx_agg_full['tx_amount_std'] = tx_agg_full['tx_amount_std'].fillna(0.0)
    
    # 2. Time-Aware Lookback Windows (7d, 30d, 90d)
    tx_7d = df_tx[df_tx['days_ago'] <= 7].groupby('customer_id')['transaction_amount'].agg(
        spending_last_7_days='sum',
        tx_count_last_7_days='count'
    ).reset_index()
    
    tx_30d = df_tx[df_tx['days_ago'] <= 30].groupby('customer_id')['transaction_amount'].agg(
        spending_last_30_days='sum',
        tx_count_last_30_days='count'
    ).reset_index()
    
    tx_90d = df_tx[df_tx['days_ago'] <= 90].groupby('customer_id')['transaction_amount'].agg(
        spending_last_90_days='sum'
    ).reset_index()
    
    # 3. Merge Aggregations
    tx_summary = tx_agg_full.merge(tx_7d, on='customer_id', how='left')
    tx_summary = tx_summary.merge(tx_30d, on='customer_id', how='left')
    tx_summary = tx_summary.merge(tx_90d, on='customer_id', how='left')
    
    # Fill non-active windows with 0.0
    fill_cols = [
        'spending_last_7_days', 'tx_count_last_7_days', 
        'spending_last_30_days', 'tx_count_last_30_days', 'spending_last_90_days'
    ]
    tx_summary[fill_cols] = tx_summary[fill_cols].fillna(0.0)
    
    # Spending Velocity: 30d vs 90d
    expected_monthly_from_90d = (tx_summary['spending_last_90_days'] / 3.0) + 1e-5
    tx_summary['spending_velocity_30_vs_90'] = tx_summary['spending_last_30_days'] / expected_monthly_from_90d
    
    print(f"Aggregation completed in {time.time() - t1:.2f}s.")
    print(f"Aggregated Profile Shape: {tx_summary.shape[0]:,} customers with transaction profiles.")
    return df_tx, tx_summary

df_transactions, df_tx_customer_agg = generate_and_aggregate_transactions(df_master, n_transactions=250000, random_state=42)
df_tx_customer_agg.head(5)
"""
    cells.append(('code', code_tx_agg))

    # -------------------------------------------------------------------------
    # CELL 6: Code — Merge Date, Recency, Frequency & Group Features
    # -------------------------------------------------------------------------
    code_date_freq_group = r"""# =============================================================================
# INTEGRATION: DATE, RECENCY, FREQUENCY & SAFE GROUP-BASED FEATURES
# =============================================================================
def apply_date_recency_and_merges(df, tx_agg_df=None, ref_date=datetime(2026, 9, 30)):
    df_out = df.copy()
    ref_dt = pd.to_datetime(ref_date)
    
    # 1. Date Components & Tenure (Sec 17)
    if 'signup_date' in df_out.columns:
        s_date = pd.to_datetime(df_out['signup_date'], errors='coerce')
        df_out['signup_year'] = s_date.dt.year.fillna(2020).astype(int)
        df_out['signup_month'] = s_date.dt.month.fillna(1).astype(int)
        df_out['signup_quarter'] = s_date.dt.quarter.fillna(1).astype(int)
        df_out['signup_weekday'] = s_date.dt.dayofweek.fillna(0).astype(int)
        df_out['customer_tenure_days'] = (ref_dt - s_date).dt.days.clip(lower=1).fillna(30).astype(int)
    
    if 'last_activity_date' in df_out.columns:
        l_date = pd.to_datetime(df_out['last_activity_date'], errors='coerce')
        df_out['last_activity_weekday'] = l_date.dt.dayofweek.fillna(0).astype(int)
        df_out['days_since_last_activity'] = (ref_dt - l_date).dt.days.clip(lower=0).fillna(0).astype(int)
    
    # Recency Ratio (Sec 18)
    if 'days_since_last_activity' in df_out.columns and 'customer_tenure_days' in df_out.columns:
        df_out['activity_recency_ratio'] = safe_ratio(
            df_out['days_since_last_activity'],
            df_out['customer_tenure_days'],
            clip_bounds=(0.0, 1.0)
        )
    
    # 2. Merge Transaction Aggregations (Sec 21 & 22)
    if tx_agg_df is not None:
        df_out = df_out.merge(tx_agg_df, on='customer_id', how='left')
        tx_feature_cols = [
            'total_tx_amount', 'tx_count', 'avg_tx_amount', 'median_tx_amount',
            'max_tx_amount', 'min_tx_amount', 'tx_amount_std', 'spending_last_7_days',
            'tx_count_last_7_days', 'spending_last_30_days', 'tx_count_last_30_days',
            'spending_last_90_days', 'spending_velocity_30_vs_90'
        ]
        present_cols = [c for c in tx_feature_cols if c in df_out.columns]
        df_out[present_cols] = df_out[present_cols].fillna(0.0)
    
    return df_out

print("Merging Date, Recency, and Transaction-Level Aggregations into Feature DataFrame...")
df_enriched = apply_date_recency_and_merges(df_math_engineered, df_tx_customer_agg)
print(f"Enriched DataFrame shape: {df_enriched.shape[0]:,} rows x {df_enriched.shape[1]} columns.")
"""
    cells.append(('code', code_date_freq_group))

    return cells
