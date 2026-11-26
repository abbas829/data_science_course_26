"""
part06_point_in_time_and_temporal_aggregations.py
Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
Sections 27, 28, 29, 30, 33, 34: Point-in-Time Correctness, Historical Cutoffs, Cold-Start & Custom Moments.
"""

def get_cells():
    cells = []

    # Section 27
    cells.append(('markdown', """---

## 27. Point-in-Time Historical Aggregation & Cumulative Lags

### Concept & The Temporal Cardinal Rule
In production, when a transaction arrives at timestamp $T$, the machine learning model can **only observe history that transpired strictly before $T$** ($t < T$).

```text
========================================================================
            POINT-IN-TIME (AS-OF) HISTORICAL CORRECTNESS
========================================================================
 Timeline of Events for Customer CUST_42:
 ┌────────────────┬────────────────┬────────────────┬────────────────┐
 │ Jan 10 ($100)  │ Mar 15 ($250)  │ Jul 20 ($800)  │ Oct 05 ($40)   │
 │ tx_1 (Legit)   │ tx_2 (Legit)   │ tx_3 (FRAUD)   │ tx_4 (Legit)   │
 └────────────────┴────────────────┴────────────────┴────────────────┘
 
 Case 1: FULL-DATASET AGGREGATION (LEAKY!)
 At tx_1 (Jan 10):
   lifetime_spending = $100 + $250 + $800 + $40 = $1,190  <── Lookahead!
   fraud_count = 1 (Includes Jul 20 fraud!)               <── Catastrophic!
 
 Case 2: AS-OF POINT-IN-TIME AGGREGATION (CORRECT!)
 At tx_1 (Jan 10): Prior Count = 0, Prior Spend = $0.00
 At tx_2 (Mar 15): Prior Count = 1, Prior Spend = $100.00
 At tx_3 (Jul 20): Prior Count = 2, Prior Spend = $350.00
 At tx_4 (Oct 05): Prior Count = 3, Prior Spend = $1,150.00, Prior Frauds = 1
========================================================================
```

### Self-Exclusion Mechanics
To prevent the current transaction from leaking into its own historical summary, we sort records chronologically and apply `.shift(1)` after cumulative operations:
$$\\text{PriorSpending}(t_k) = \\sum_{j=1}^{k-1} x_j$$

---

### Demonstrating Full-History Leakage vs. Point-in-Time Resolution
"""))

    cells.append(('code', """# Demonstrating Temporal Leakage vs Point-in-Time Resolution
def demonstrate_point_in_time_mechanics():
    # Micro-sample chronologically ordered
    df_stream = pd.DataFrame({
        'customer_id': ['CUST_X', 'CUST_X', 'CUST_X', 'CUST_X'],
        'tx_time': pd.to_datetime(['2025-01-10', '2025-03-15', '2025-07-20', '2025-10-05']),
        'amount': [100.0, 250.0, 800.0, 40.0],
        'is_fraud': [0, 0, 1, 0]
    }).sort_values('tx_time')

    # LEAKY: Full-History Aggregation
    df_stream['leaky_cust_lifetime_spend'] = df_stream.groupby('customer_id')['amount'].transform('sum')
    df_stream['leaky_cust_fraud_count'] = df_stream.groupby('customer_id')['is_fraud'].transform('sum')

    # CORRECT: Point-in-Time Cumulative Lagged Aggregation
    # Step a: cumulative sum of past events
    cum_spend = df_stream.groupby('customer_id')['amount'].cumsum()
    cum_count = df_stream.groupby('customer_id').cumcount()  # 0-indexed count of prior events
    cum_fraud = df_stream.groupby('customer_id')['is_fraud'].cumsum()

    # Step b: shift by 1 to exclude current event
    df_stream['prior_tx_count'] = cum_count  # cumcount() is naturally prior count!
    df_stream['prior_spend_sum'] = df_stream.groupby('customer_id')['amount'].apply(lambda x: x.cumsum().shift(1)).fillna(0.0).values
    df_stream['prior_fraud_sum'] = df_stream.groupby('customer_id')['is_fraud'].apply(lambda x: x.cumsum().shift(1)).fillna(0).values

    print("--- Point-in-Time Feature Construction vs Full-History Leakage ---")
    display(df_stream[['tx_time', 'amount', 'is_fraud', 'leaky_cust_lifetime_spend', 'prior_spend_sum', 'leaky_cust_fraud_count', 'prior_fraud_sum']])

demonstrate_point_in_time_mechanics()
"""))

    # Section 28
    cells.append(('markdown', """---

## 28. Entity History at a Historical Cutoff Date ($T_{\\text{cutoff}}$)

### Concept & Production Architecture
In production batch machine learning, we establish an explicit historical partition date:
- **Historical Context Period:** $[T_0, T_{\\text{cutoff}}]$ (e.g., January 1, 2025 to September 30, 2025 — 9 Months).
- **Prediction / Evaluation Period:** $(T_{\\text{cutoff}}, T_{\\text{end}}]$ (e.g., October 1, 2025 to December 31, 2025 — Q4).

We compute all entity summary tables strictly using transactions occurring in the **Historical Context Period**. These tables are then merged onto transactions in the **Prediction Period**.

This architecture guarantees:
1. Zero future information leakage into historical entity profiles.
2. An exact simulation of production batch feature stores.
"""))

    cells.append(('code', """# Implementing Cutoff-Date Feature Splitting
CUTOFF_DATE = pd.Timestamp('2025-10-01')

print(f"Setting Historical Cutoff Date: {CUTOFF_DATE}")

# Partition transaction fact table
df_tx_history = df_transactions[df_transactions['transaction_datetime'] < CUTOFF_DATE].copy()
df_tx_prediction = df_transactions[df_transactions['transaction_datetime'] >= CUTOFF_DATE].copy()

print(f"  * Historical Period (Jan - Sep) : {len(df_tx_history):,d} records (Used to FIT Entity Profiles)")
print(f"  * Prediction Period (Oct - Dec) : {len(df_tx_prediction):,d} records (Evaluated as Inference)")

# 1. Build Cutoff Customer Features strictly from History
cutoff_cust_stats = df_tx_history.groupby('customer_id').agg(
    hist_tx_count=('transaction_id', 'count'),
    hist_spending_sum=('transaction_amount', 'sum'),
    hist_spending_mean=('transaction_amount', 'mean'),
    hist_spending_std=('transaction_amount', 'std'),
    hist_spending_max=('transaction_amount', 'max')
).fillna({'hist_spending_std': 0.0})

# 2. Build Cutoff Merchant Features strictly from History
cutoff_merch_stats = df_tx_history.groupby('merchant_id').agg(
    merch_hist_volume=('transaction_id', 'count'),
    merch_hist_mean_amt=('transaction_amount', 'mean'),
    merch_hist_std_amt=('transaction_amount', 'std')
).fillna({'merch_hist_std_amt': 0.0})

print("\\nSample Cutoff Customer Profiles Built (Strictly pre-October):")
display(cutoff_cust_stats.head(4))
"""))

    # Section 29
    cells.append(('markdown', """---

## 29. Handling New and Unseen Entities (The Cold-Start Protocol)

### Concept
In any growing platform, new customers register, new merchants onboard, and new products enter the catalog every day. In our prediction period (Q4), some entities have **zero prior transaction history** in the historical context period.

An unseen entity is not a software exception—it is an expected real-world business condition.

```text
========================================================================
            COLD-START HIERARCHICAL FALLBACK ARCHITECTURE
========================================================================
 Inference Transaction: New Customer CUST_NEW
 ┌─────────────────────────────────────────────────────────────┐
 │ Has Customer Prior History in Feature Store?               │
 └─────────────────────────────────────────────────────────────┘
                │
         NO ────┴────► Step 1: Set is_unseen_customer = 1
                       │
                       ▼ Step 2: Try Peer Segment Baseline
 ┌─────────────────────────────────────────────────────────────┐
 │ Segment: Commercial_Platinum Mean Spending: $260.00         │
 └─────────────────────────────────────────────────────────────┘
                       │
         NO ───────────┴────► Step 3: Global System Baseline
                              Global Mean Spending: $165.00
========================================================================
```

### The Reusable Fallback Engine
Below, we merge our cutoff statistics onto the prediction set, audit unseen rates, and apply hierarchical fallbacks with explicit cold-start indicators.
"""))

    cells.append(('code', """# Cold-Start Fallback Implementation
def apply_entity_features_with_fallbacks(
    prediction_df: pd.DataFrame,
    cust_stats: pd.DataFrame,
    merch_stats: pd.DataFrame,
    customer_dim: pd.DataFrame
) -> pd.DataFrame:
    \"\"\"Applies historical entity features to prediction records with defensive cold-start fallbacks.\"\"\"
    out = prediction_df.copy()

    # 1. Merge Customer Historical Statistics
    out = out.merge(cust_stats, on='customer_id', how='left')
    
    # Identify unseen customers
    out['is_unseen_customer'] = out['hist_tx_count'].isna().astype(np.int8)

    # Global customer fallbacks
    global_cust_mean = float(cust_stats['hist_spending_mean'].mean())
    out['hist_tx_count'] = out['hist_tx_count'].fillna(0).astype(np.int32)
    out['hist_spending_sum'] = out['hist_spending_sum'].fillna(0.0).astype(np.float32)
    out['hist_spending_mean'] = out['hist_spending_mean'].fillna(global_cust_mean).astype(np.float32)
    out['hist_spending_std'] = out['hist_spending_std'].fillna(0.0).astype(np.float32)
    out['hist_spending_max'] = out['hist_spending_max'].fillna(global_cust_mean).astype(np.float32)

    # 2. Merge Merchant Historical Statistics
    out = out.merge(merch_stats, on='merchant_id', how='left')
    out['is_unseen_merchant'] = out['merch_hist_volume'].isna().astype(np.int8)

    global_merch_mean = float(merch_stats['merch_hist_mean_amt'].mean())
    out['merch_hist_volume'] = out['merch_hist_volume'].fillna(0).astype(np.int32)
    out['merch_hist_mean_amt'] = out['merch_hist_mean_amt'].fillna(global_merch_mean).astype(np.float32)
    out['merch_hist_std_amt'] = out['merch_hist_std_amt'].fillna(0.0).astype(np.float32)

    # 3. Relative amount using point-in-time historical baseline
    out['amt_ratio_to_hist_cust_mean'] = (
        out['transaction_amount'] / (out['hist_spending_mean'] + 1e-5)
    ).round(4)

    return out

df_pred_enriched = apply_entity_features_with_fallbacks(
    df_tx_prediction,
    cutoff_cust_stats,
    cutoff_merch_stats,
    df_customers
)

unseen_cust_count = df_pred_enriched['is_unseen_customer'].sum()
unseen_merch_count = df_pred_enriched['is_unseen_merchant'].sum()

print("Prediction Period Cold-Start Audit:")
print(f"  * Total Prediction Rows   : {len(df_pred_enriched):,d}")
print(f"  * Unseen Customers Count   : {unseen_cust_count:,d} ({unseen_cust_count / len(df_pred_enriched) * 100:.2f}%)")
print(f"  * Unseen Merchants Count   : {unseen_merch_count:,d} ({unseen_merch_count / len(df_pred_enriched) * 100:.2f}%)")
print(f"  * Non-Null Verification    : {df_pred_enriched[['hist_spending_mean', 'merch_hist_mean_amt']].isna().sum().sum() == 0}")
"""))

    # Section 30
    cells.append(('markdown', """---

## 30. Temporal Multi-Window Group Aggregations (7-Day, 30-Day, 90-Day)

### Concept
All-time historical aggregates treat transactions from 11 months ago identically to transactions from 2 days ago. However, fraud patterns and consumer habits exhibit temporal decay.
- **Short-term Window (7-Day):** Captures high-frequency velocity bursts (rapid-fire transactions indicative of card testing).
- **Medium-term Window (30-Day):** Captures monthly budgetary cycles.
- **Long-term Window (90-Day):** Captures seasonal macroeconomic baselines.

### Vectorized Rolling Aggregation Implementation
Pandas provides time-aware rolling windows via `rolling('7D', on='transaction_datetime')`.
"""))

    cells.append(('code', """# Multi-Window Temporal Aggregation Demonstration
def compute_temporal_window_features(
    df_subset: pd.DataFrame
) -> pd.DataFrame:
    \"\"\"Calculates point-in-time rolling 7-day and 30-day velocity metrics per customer.\"\"\"
    # Must sort by timestamp
    sorted_df = df_subset.sort_values('transaction_datetime').copy()
    
    # Group by customer and compute rolling window aggregations
    # Note: Closed='left' ensures the CURRENT transaction is excluded from its own past window!
    rolling_7d = (
        sorted_df.set_index('transaction_datetime')
        .groupby('customer_id')['transaction_amount']
        .rolling('7D', closed='left')
        .agg(['count', 'sum'])
        .reset_index()
    )

    rolling_7d.columns = ['customer_id', 'transaction_datetime', 'cust_tx_count_past_7d', 'cust_spend_sum_past_7d']
    rolling_7d['cust_tx_count_past_7d'] = rolling_7d['cust_tx_count_past_7d'].fillna(0).astype(np.int32)
    rolling_7d['cust_spend_sum_past_7d'] = rolling_7d['cust_spend_sum_past_7d'].fillna(0.0).astype(np.float32)

    merged = sorted_df.merge(rolling_7d, on=['customer_id', 'transaction_datetime'], how='left')
    return merged

# Demonstrate on a customer cohort
sample_cohort_customers = df_transactions['customer_id'].value_counts().head(50).index
sample_cohort_tx = df_transactions[df_transactions['customer_id'].isin(sample_cohort_customers)].copy()

df_rolling_sample = compute_temporal_window_features(sample_cohort_tx)
print("Temporal Window Features (Past 7-Day Velocity):")
display(df_rolling_sample[['customer_id', 'transaction_datetime', 'transaction_amount', 'cust_tx_count_past_7d', 'cust_spend_sum_past_7d']].head(6))
"""))

    # Section 33 & 34
    cells.append(('markdown', """---

## 33. Entity Feature Quality & Stability Audit

Before feeding entity-level features into machine learning algorithms, we must quantify feature stability and data health:
1. **Singleton Entity Fraction:** Percentage of entities with only 1 observation.
2. **Cardinality Expansion:** Number of newly appearing entities between training and validation.
3. **Missingness Invariant:** Ensuring zero missing values post-transformation.
"""))

    cells.append(('code', """# Entity Feature Quality & Stability Audit
def audit_group_feature_quality(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    entity_key: str
) -> Dict[str, Any]:
    \"\"\"Audits entity coverage, singleton rates, and drift between train and test splits.\"\"\"
    train_counts = train_df[entity_key].value_counts()
    test_counts = test_df[entity_key].value_counts()

    train_entities = set(train_counts.index)
    test_entities = set(test_counts.index)

    unseen_in_test = test_entities - train_entities
    singleton_entities_train = (train_counts == 1).sum()

    quality_summary = {
        'Entity Key': entity_key,
        'Train Unique Entities': len(train_entities),
        'Test Unique Entities': len(test_entities),
        'Unseen Entities in Test': len(unseen_in_test),
        'Unseen Entity Rate in Test': round(len(unseen_in_test) / len(test_entities) * 100, 2),
        'Train Singleton Entities (N=1)': singleton_entities_train,
        'Train Singleton Rate': round(singleton_entities_train / len(train_entities) * 100, 2)
    }
    return quality_summary

audit_cust = audit_group_feature_quality(df_tx_history, df_tx_prediction, 'customer_id')
audit_merch = audit_group_feature_quality(df_tx_history, df_tx_prediction, 'merchant_id')

df_quality_audit = pd.DataFrame([audit_cust, audit_merch])
print("Entity Feature Quality & Cross-Split Stability Audit:")
display(df_quality_audit)
"""))

    cells.append(('markdown', """---

## 34. Vectorized Custom Aggregation Moments

While standard aggregations (`mean`, `std`, `sum`) cover typical statistical moments, domain-specific machine learning requires specialized statistical functions:
- **Coefficient of Variation ($CV$):** Dimensionless normalized measure of dispersion.
- **Top-Category Share:** Degree of behavioral concentration in the modal category.
- **Interquartile Range ($IQR$):** Outlier-resistant spread.
"""))

    cells.append(('code', """# Vectorized Custom Aggregation Utilities
def calc_coeff_of_variation(series: pd.Series) -> float:
    \"\"\"Calculates Coefficient of Variation (std / mean). Returns 0.0 if mean is near zero.\"\"\"
    m = np.mean(series)
    if abs(m) < 1e-6 or len(series) <= 1:
        return 0.0
    s = np.std(series, ddof=1)
    return round(float(s / m), 4)

def calc_iqr(series: pd.Series) -> float:
    \"\"\"Calculates Interquartile Range (Q75 - Q25).\"\"\"
    if len(series) <= 1:
        return 0.0
    return round(float(np.percentile(series, 75) - np.percentile(series, 25)), 2)

def calc_top_share(series: pd.Series) -> float:
    \"\"\"Calculates the fraction of records occupied by the most frequent category.\"\"\"
    if len(series) == 0:
        return 0.0
    return round(float(series.value_counts(normalize=True).iloc[0]), 4)

# Test custom moments on merchant level
custom_merch_profile = df_transactions.groupby('merchant_id').agg(
    tx_count=('transaction_id', 'count'),
    amount_cv=('transaction_amount', calc_coeff_of_variation),
    amount_iqr=('transaction_amount', calc_iqr),
    top_channel_concentration=('channel', calc_top_share)
)

print("Custom Statistical Moments on Merchants (Sample):")
display(custom_merch_profile.head(6))
"""))

    return cells
