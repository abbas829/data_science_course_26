"""
part03_durations_recency_and_lags.py - Part 3: Date Differences, Tenure, Recency, Inter-Event Intervals & Lags
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 15: Date Difference Features
    cells.append(('markdown', """## Part 3: Date Differences, Tenure, Recency, Inter-Event Intervals & Lags

---

### 14. Date Difference & Duration Features

#### 1. Concept
Date difference features quantify the elapsed physical time between two distinct lifecycle events:
- Order placement to final delivery: $\\Delta t_{\\text{delivery}} = t_{\\text{delivery}} - t_{\\text{order}}$
- Marketing touchpoint to purchase: $\\Delta t_{\\text{campaign}} = t_{\\text{purchase}} - t_{\\text{campaign}}$
- Customer registration to first transaction: $\\Delta t_{\\text{activation}} = t_{\\text{first\\_tx}} - t_{\\text{registration}}$

#### 2. Mathematical Formulation

$$\\Delta t = \\frac{\\text{Timestamp}_{\\text{end}} - \\text{Timestamp}_{\\text{start}}}{\\text{Scale}}$$

Where $\\text{Scale} \\in \\{86400\\text{ s (days)}, 3600\\text{ s (hours)}, 60\\text{ s (minutes)}\\}$.

#### 3. Data-Quality Sanity Check: Negative Durations
In physical reality, time cannot run backwards. If $t_{\\text{end}} < t_{\\text{start}}$, it signals clock drift, asynchronous database write races, or data corruption.
"""))

    # Cell: Date difference code
    cells.append(('code', """# Cell 11: Vectorized Duration Engineering and Anomaly Detection
def calculate_duration_features(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Vectorized computation of lifecycle durations with physical sanity constraints.
    \"\"\"
    duration_df = pd.DataFrame(index=df.index)
    
    # 1. Delivery duration in days (for completed transactions)
    delivery_delta_sec = (df['delivery_date'] - df['transaction_datetime']).dt.total_seconds()
    duration_df['delivery_duration_days'] = np.round(delivery_delta_sec / 86400.0, 2)
    
    # 2. Campaign to transaction latency in days
    campaign_delta_sec = (df['transaction_datetime'] - df['campaign_date']).dt.total_seconds()
    duration_df['campaign_to_tx_days'] = np.round(campaign_delta_sec / 86400.0, 2)
    
    # Audit for negative durations (physical violations)
    neg_delivery = (duration_df['delivery_duration_days'] < 0).sum()
    print(f"Physical Duration Validation Audit:")
    print(f"  * Negative delivery durations detected: {neg_delivery}")
    
    return duration_df

duration_feats = calculate_duration_features(raw_df)
print("Computed Durations (Sample 5 rows):")
display(duration_feats.head())
"""))

    # Section 16: Age and Tenure Features
    cells.append(('markdown', """### 15. Customer Age and Tenure Features

#### 1. Concept & Intuition
A customer's **tenure** represents their cumulative relationship lifespan with the company up to the exact moment an action occurs. A customer spending \\$100 on their 1st day behaves fundamentally differently from a loyal subscriber spending \\$100 in their 3rd year.

#### 2. The Golden Rule of Tenure (Leakage Prevention)
> **Tenure must ALWAYS be calculated relative to the transaction timestamp $t_i$, NEVER relative to an arbitrary global timestamp like `pd.Timestamp.now()` or `df['transaction_datetime'].max()`.**

If you compute:

$$\\text{Tenure}_{\\text{leaked}} = t_{\\text{dataset\\_max}} - t_{\\text{registration}}$$

You assign a static tenure across all rows for that customer. For an event that occurred in 2022, the model receives tenure information from late 2024!

The correct point-in-time calculation is:

$$\\text{Tenure}(t_i) = t_i - t_{\\text{registration}}$$
"""))

    # Cell: Customer Tenure code
    cells.append(('code', """# Cell 12: Point-in-Time Correct Customer Tenure Engineering
def calculate_point_in_time_tenure(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Computes strictly point-in-time customer tenure in days, months, and lifecycle tiers.
    \"\"\"
    tenure_sec = (df['transaction_datetime'] - df['registration_date']).dt.total_seconds()
    tenure_days = np.maximum(0.0, tenure_sec / 86400.0)
    
    tenure_months = tenure_days / 30.4375
    tenure_years = tenure_days / 365.25
    
    # Customer lifecycle stages
    tenure_bucket = pd.cut(
        tenure_days,
        bins=[-1, 30, 90, 180, 365, np.inf],
        labels=['New (0-30d)', 'Onboarding (31-90d)', 'Developing (91-180d)', 'Established (181-365d)', 'Loyal (>365d)']
    )
    
    return pd.DataFrame({
        'tenure_days': np.round(tenure_days, 1),
        'tenure_months': np.round(tenure_months, 2),
        'tenure_years': np.round(tenure_years, 2),
        'tenure_stage': tenure_bucket
    }, index=df.index)

tenure_feats = calculate_point_in_time_tenure(raw_df)
print("Customer Point-in-Time Tenure Distribution:")
display(tenure_feats['tenure_stage'].value_counts().to_frame())
display(tenure_feats.head())
"""))

    # Section 17 & 18: Recency & Time Between Events
    cells.append(('markdown', """### 16. Recency & Inter-Event Arrival Times

#### 1. Concept & Intuition
**Recency** is universally acknowledged as the single most powerful behavioral feature in customer relationship management (CRM) and predictive churn modeling.
As physical time elapses since a customer's last interaction:
1. Brand recall decays exponentially.
2. The likelihood that the customer fulfilled their need with a competitor approaches 1.
3. Churn hazard rates accelerate.

#### 2. Mathematical Formulation
Let $(t_{i, 1}, t_{i, 2}, \\dots, t_{i, m})$ be the chronologically ordered event timestamps for customer $i$.
For transaction $k$ ($k > 1$):

$$\\text{DaysSincePrevious}_{i, k} = \\frac{t_{i, k} - t_{i, k-1}}{86400\\text{ s}}$$

For the first transaction of a customer ($k = 1$), there is no prior transaction. Point-in-time correctness requires filling with a domain sentinel (e.g., tenure at that moment, or a large neutral value like 999.0).

#### 3. Critical Sorting Invariant
> **BEFORE CALLING `groupby('customer_id').shift()`, THE DATAFRAME MUST BE SORTED BY `['customer_id', 'transaction_datetime']`.**

Failing to sort causes `.shift(1)` to pull an arbitrary row from the index order, causing nonsensical negative intervals and silent target contamination.
"""))

    # Cell: Inter-Event time code & distribution plot
    cells.append(('code', """# Cell 13: Vectorized Inter-Event Time and Recency Calculation
def calculate_inter_event_recency(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Vectorized computation of time elapsed since previous customer event.
    Enforces strict sorting invariant before group shifting.
    \"\"\"
    # Ensure chronological sort invariant
    sorted_df = df.sort_values(['customer_id', 'transaction_datetime'])
    
    # Shift previous timestamp within each customer group
    prev_tx_ts = sorted_df.groupby('customer_id')['transaction_datetime'].shift(1)
    
    # Calculate difference in days
    inter_event_sec = (sorted_df['transaction_datetime'] - prev_tx_ts).dt.total_seconds()
    inter_event_days = np.round(inter_event_sec / 86400.0, 2)
    
    # For first transaction (NaN), fill with tenure up to that date
    tenure_days = (sorted_df['transaction_datetime'] - sorted_df['registration_date']).dt.total_seconds() / 86400.0
    is_first_tx = inter_event_days.isna().astype(np.int8)
    filled_recency = inter_event_days.fillna(tenure_days).round(2)
    
    recency_df = pd.DataFrame({
        'is_first_transaction': is_first_tx,
        'days_since_previous_tx': filled_recency
    }, index=sorted_df.index)
    
    return recency_df.reindex(df.index)

recency_feats = calculate_inter_event_recency(raw_df)
print("Inter-Event Recency Feature Summary:")
display(recency_feats.describe().T)

# Visualization 3: Distribution of Days Between Transactions (Gaps)
valid_gaps = recency_feats[recency_feats['is_first_transaction'] == 0]['days_since_previous_tx']
fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
ax.hist(valid_gaps.clip(upper=180), bins=45, edgecolor='black', alpha=0.75)
ax.set_title("Customer Inter-Transaction Interval Distribution (Capped at 180 Days)", fontsize=13, pad=12)
ax.set_xlabel("Days Elapsed Since Previous Transaction", fontsize=11)
ax.set_ylabel("Frequency (Count)", fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    # Section 19 & 20: Lag Features and Lead Caveat
    cells.append(('markdown', """### 17. Lag Features vs. The Lead Feature Trap

#### 1. Concept: Lag Features
A **lag feature** retrieves the historical value of an attribute from $k$ steps prior in the sequence:

$$\\text{Lag}_k(x_{i, t}) = x_{i, t - k}$$

For customer $i$ at event $t$:
- $\\text{Lag}_1(\\text{amount})$: The monetary total spent on their immediate prior order.
- $\\text{Lag}_2(\\text{amount})$: The amount spent two orders ago.
- $\\text{Lag}_1(\\text{channel})$: The digital channel used previously.

Lags allow machine learning algorithms to measure immediate momentum, sudden surges (potential fraud), or sudden drops (potential abandonment).

#### 2. Concept: Lead Features and The Temporal Leakage Trap
A **lead feature** shifts values from the **future** into the current row:

$$\\text{Lead}_k(x_{i, t}) = x_{i, t + k}$$

#### 3. Retrospective Analysis vs. Real-Time Inference
- **Legitimate Use**: In offline post-hoc studies, retrospective medical cohorts, or target engineering (e.g., $y = \\mathbb{I}_{\\text{Lead}_1(t) - t > 30}$ to define churn), lead operations are indispensable for defining the response.
- **Strict Prohibition**: **Lead features CANNOT be included in the feature matrix $\\mathbf{X}_t$**. At inference time $t$, $x_{t+1}$ does not yet exist in the physical universe.
"""))

    # Cell: Lag feature implementation
    cells.append(('code', """# Cell 14: Lag Feature Generation Across Numerical and Categorical Attributes
def generate_customer_lag_features(df: pd.DataFrame, num_cols: list, cat_cols: list, max_lags: int = 3) -> pd.DataFrame:
    \"\"\"
    Computes lag_1, lag_2, ..., lag_k features for specified columns grouped by customer.
    \"\"\"
    sorted_df = df.sort_values(['customer_id', 'transaction_datetime'])
    lag_dict = {}
    
    grouped = sorted_df.groupby('customer_id')
    for k in range(1, max_lags + 1):
        for col in num_cols:
            lag_series = grouped[col].shift(k)
            # Impute NaN (where fewer than k past events exist) with 0.0 or group median
            lag_dict[f'{col}_lag_{k}'] = lag_series.fillna(0.0).astype(np.float32)
            
        for col in cat_cols:
            lag_series = grouped[col].shift(k)
            lag_dict[f'{col}_lag_{k}'] = lag_series.fillna('None_NoPrior').astype(str)
            
    lag_df = pd.DataFrame(lag_dict, index=sorted_df.index)
    return lag_df.reindex(df.index)

lag_features = generate_customer_lag_features(
    raw_df,
    num_cols=['transaction_amount', 'quantity', 'discount'],
    cat_cols=['channel', 'product_category'],
    max_lags=2
)
print("Lag Features Preview (First 5 rows):")
display(lag_features.head())
"""))

    return cells
