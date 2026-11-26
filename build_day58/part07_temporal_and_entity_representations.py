"""
part07_temporal_and_entity_representations.py
PART 7 & PART 8 — Temporal, Event-Based, and Entity-Level Representations
Point-in-Time Rolling Aggregations, Leakage Demonstration with shift(1), Cyclical Encoding, and Cold-Start Handling
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Temporal & Entity Foundations and Leakage Trap
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 7 & PART 8 — Temporal, Event-Based, and Entity-Level Representations

---

## 1. Point-in-Time Correctness in Event Streams

In real-time fraud mitigation and transaction scoring, an observation arrives at exact timestamp $t_i$. The model must make an authorization decision in under 50 milliseconds.

At timestamp $t_i$, **the current transaction itself has not yet completed, has not settled, and cannot be part of its own historical baseline**. 

Furthermore, future events $\{t_j \mid t_j > t_i\}$ do not exist in the real world. Calculating aggregates over an entire dataset (or using rolling windows without backward shifting) causes **catastrophic lookahead leakage**:
- In the offline backtest, the feature includes future information or the transaction's own value.
- In production, future events are unavailable, causing severe prediction degradation.

---

## 2. The Rolling Window Leakage Pitfall Demonstrated

Consider calculating a customer's rolling 3-transaction mean amount:

### 2.1 The Flawed (Leaky) Approach:
```python
# FLAWED: rolling window includes the current row (row i)
df['leaky_rolling_mean'] = df.groupby('customer_id')['transaction_amount'].transform(
    lambda s: s.rolling(window=3, min_periods=1).mean()
)
```
*Why this leaks:* For row $i$, the mean is $\frac{x_{i-2} + x_{i-1} + x_i}{3}$. The current transaction's amount $x_i$ is directly embedded inside the baseline against which $x_i$ is compared! If $x_i$ is an extreme fraudulent burst of $\$10,000$, `leaky_rolling_mean` immediately spikes to $\$3,500$, dampening the deviation ratio $\frac{x_i}{\text{baseline}}$ and blinding the model.

### 2.2 The Corrected (Leak-Free) Approach:
```python
# CORRECTED: shift(1) strictly excludes the current row from its own historical baseline
df['correct_rolling_mean'] = df.groupby('customer_id')['transaction_amount'].transform(
    lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
)
```
*Why this is safe:* The historical window strictly averages $\{x_{i-3}, x_{i-2}, x_{i-1}\}$. For the first transaction of a new customer, `.shift(1)` produces `NaN`, which is handled via cold-start fallback (e.g., segment median).

---

## 3. Cyclical Representations for Periodic Temporal Signals

Calendar features such as hour of day ($h \in [0, 23]$) and day of week ($d \in [0, 6]$) are fundamentally circular: hour $23$ is adjacent to hour $0$. In standard numerical representation, $|23 - 0| = 23$, which fools distance metrics and linear models into treating midnight and 11 PM as polar opposites.

To preserve circular topology, we map periodic signals onto the unit circle via sine and cosine harmonic projections:

$$
x_{\sin} = \sin\left(\frac{2\pi \cdot t}{T}\right), \quad x_{\cos} = \cos\left(\frac{2\pi \cdot t}{T}\right)
$$

where $T = 24$ for hours of the day, and $T = 7$ for days of the week.

---

## 4. Entity-Level Benchmarks and Cold-Start Handling

To detect anomalies, we benchmark the individual transaction against multiple reference populations:
1. **Customer Historical Mean:** $\frac{\text{amount}_i}{\mu_{\text{cust, past}} + \epsilon}$
2. **Customer Recency:** Time elapsed since previous transaction: $\Delta t = t_i - t_{i-1}$
3. **Segment Median Deviation:** $\frac{\text{amount}_i}{\text{median}(\text{segment}) + \epsilon}$
4. **Merchant Empirical Baseline:** Mean transaction size for the merchant learned during training.

### Handling Unseen Entities (Cold Start):
When a new customer or merchant appears for the first time:
- Customer historical mean is missing (`NaN`) $\rightarrow$ Impute with the customer's segment median.
- Merchant baseline is missing $\rightarrow$ Impute with the merchant category global mean.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Leakage Demonstration: Leaky vs Correct Rolling Mean
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# LEAKAGE LAB EXPERIMENT: FLAWED VS. CORRECTED ROLLING FEATURES
# =============================================================================

# Create a toy customer sequence to expose the exact mathematical leak
toy_events = pd.DataFrame({
    'customer_id': ['CUST_01', 'CUST_01', 'CUST_01', 'CUST_01'],
    'timestamp': pd.to_datetime(['2026-01-01 10:00', '2026-01-01 12:00', '2026-01-01 14:00', '2026-01-01 16:00']),
    'transaction_amount': [50.0, 60.0, 70.0, 5000.0] # 4th transaction is a $5,000 fraud burst!
})

# 1. Flawed calculation: Includes row 4 in row 4's baseline!
toy_events['leaky_baseline'] = toy_events.groupby('customer_id')['transaction_amount'].transform(
    lambda s: s.rolling(window=3, min_periods=1).mean()
)
toy_events['leaky_ratio'] = toy_events['transaction_amount'] / toy_events['leaky_baseline']

# 2. Correct calculation: shift(1) excludes the current transaction
toy_events['correct_baseline'] = toy_events.groupby('customer_id')['transaction_amount'].transform(
    lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
)
# For the first row, fill cold-start with global prior (e.g., 60.0)
toy_events['correct_baseline_filled'] = toy_events['correct_baseline'].fillna(60.0)
toy_events['correct_ratio'] = toy_events['transaction_amount'] / toy_events['correct_baseline_filled']

print("=" * 80)
print("ROLLING LEAKAGE PROOF: THE IMPACT OF shift(1)")
print("=" * 80)
print(toy_events[['customer_id', 'transaction_amount', 'leaky_baseline', 'leaky_ratio', 'correct_baseline_filled', 'correct_ratio']])
print("=" * 80)
print("CRITICAL FINDING ON TRANSACTION 4 ($5,000 Burst):")
print(f" - Leaky Ratio   : {toy_events['leaky_ratio'].iloc[3]:.2f}x (Current amount corrupted its own baseline!)")
print(f" - Correct Ratio : {toy_events['correct_ratio'].iloc[3]:.2f}x (True anomaly exposed against strictly past events!)")
'''))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Leak-Free Temporal & Entity Feature Generator for Dataset
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# LEAK-FREE TEMPORAL & ENTITY FEATURE GENERATION ON FULL DATASET
# =============================================================================

def compute_temporal_and_entity_features(
    df_in: pd.DataFrame,
    merchant_baseline_map: Optional[Dict[str, float]] = None,
    segment_baseline_map: Optional[Dict[str, float]] = None
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, float]]:
    """
    Construct point-in-time leak-free temporal and entity-relative features.
    
    Parameters
    ----------
    df_in : pd.DataFrame
        Chronologically sorted transaction records.
    merchant_baseline_map : Optional[Dict]
        Learned training baselines for merchants. If None, learned from df_in.
    segment_baseline_map : Optional[Dict]
        Learned training baselines for segments. If None, learned from df_in.
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict, Dict]
        Engineered feature DataFrame, merchant baselines, segment baselines.
    """
    df_sorted = df_in.sort_values('transaction_timestamp').copy()
    out = pd.DataFrame(index=df_sorted.index)
    
    # 1. Cyclical Harmonic Encodings of Time
    dt = df_sorted['transaction_timestamp'].dt
    hour = dt.hour
    dayofweek = dt.dayofweek
    
    out['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0)
    out['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0)
    out['dow_sin'] = np.sin(2.0 * np.pi * dayofweek / 7.0)
    out['dow_cos'] = np.cos(2.0 * np.pi * dayofweek / 7.0)
    out['is_weekend'] = (dayofweek >= 5).astype(int)
    
    # 2. Time Elapsed Since Customer's Prior Transaction (Seconds)
    # Using shift(1) strictly within each customer
    time_diff = df_sorted.groupby('customer_id')['transaction_timestamp'].diff().dt.total_seconds()
    # Replace NaN (first transaction for customer) with large default (e.g., 30 days = 2,592,000s)
    out['time_since_last_tx_sec'] = time_diff.fillna(2592000.0)
    out['log_time_since_last_tx'] = np.log1p(out['time_since_last_tx_sec'])
    
    # 3. Customer Historical Rolling 5-Transaction Baseline Amount
    # Using shift(1) to prevent current transaction leakage!
    cust_hist_mean = df_sorted.groupby('customer_id')['transaction_amount'].transform(
        lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
    )
    
    # 4. Segment Baselines (Median amount per segment learned on training data)
    if segment_baseline_map is None:
        segment_baseline_map = df_sorted.groupby('customer_segment')['transaction_amount'].median().to_dict()
    global_median_amt = float(df_sorted['transaction_amount'].median())
    
    # Fill cold-start customer baseline with segment median
    segment_medians = df_sorted['customer_segment'].map(segment_baseline_map).fillna(global_median_amt)
    cust_baseline_filled = cust_hist_mean.fillna(segment_medians)
    
    # Customer Relative Ratio
    out['cust_amount_relative_ratio'] = df_sorted['transaction_amount'] / (cust_baseline_filled + 1.0)
    
    # 5. Merchant Baseline Amount
    if merchant_baseline_map is None:
        merchant_baseline_map = df_sorted.groupby('merchant_id')['transaction_amount'].mean().to_dict()
    global_mean_amt = float(df_sorted['transaction_amount'].mean())
    
    merchant_baselines = df_sorted['merchant_id'].map(merchant_baseline_map).fillna(global_mean_amt)
    out['merchant_amount_relative_ratio'] = df_sorted['transaction_amount'] / (merchant_baselines + 1.0)
    
    return out, merchant_baseline_map, segment_baseline_map

# Generate leak-free temporal & entity features
# Learn merchant and segment baselines strictly from df_train!
X_temp_train, m_baselines, s_baselines = compute_temporal_and_entity_features(df_train)
X_temp_val, _, _ = compute_temporal_and_entity_features(df_val, merchant_baseline_map=m_baselines, segment_baseline_map=s_baselines)

print("=" * 80)
print("LEAK-FREE TEMPORAL & ENTITY FEATURES GENERATED")
print("=" * 80)
print(f"Generated {X_temp_train.shape[1]} temporal & entity features:")
for col in X_temp_train.columns:
    print(f" - {col:30s} (Mean: {X_temp_train[col].mean():.3f} | Std: {X_temp_train[col].std():.3f})")
print("\nSample Engineered Records:")
print(X_temp_train.head(4).round(3))
'''))

    # -------------------------------------------------------------------------
    # Cell 4: Code - Standalone Visualizations of Temporal Encodings
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# VISUALIZING CYCLICAL TEMPORAL ENCODINGS (STANDALONE FIGURES)
# (Adhering to rule: Each chart has its own figure, no subplots, default styles)
# =============================================================================

# Chart 1: Cyclical Hour of Day Circle Plot
plt.figure(figsize=(7, 7))
plt.scatter(X_temp_train['hour_cos'].iloc[:300], X_temp_train['hour_sin'].iloc[:300], alpha=0.5)
plt.title("Hour of Day Mapped onto Unit Circle (Preserving 23h -> 0h Continuity)")
plt.xlabel("cos(2*pi*hour / 24)")
plt.ylabel("sin(2*pi*hour / 24)")
plt.show()

# Chart 2: Customer Amount Relative Ratio Distribution
plt.figure(figsize=(8, 5))
plt.hist(np.clip(X_temp_train['cust_amount_relative_ratio'], 0, 15), bins=50)
plt.title("Customer Amount Relative Ratio (Current Amount / Past Rolling Baseline)")
plt.xlabel("Relative Ratio (Capped at 15 for visualization)")
plt.ylabel("Frequency")
plt.show()
'''))

    return cells
