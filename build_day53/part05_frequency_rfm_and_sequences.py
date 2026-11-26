"""
part05_frequency_rfm_and_sequences.py - Part 5: RFM System, Frequency, Inactivity, Sequences & Seasonal Windows
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 29 & 30: Frequency & Complete RFM System
    cells.append(('markdown', """## Part 5: RFM System, Frequency, Inactivity, Sequences & Seasonal Windows

---

### 21. Frequency & The Complete RFM Feature Engineering System

#### 1. Concept: The Classical RFM Framework
The **RFM (Recency, Frequency, Monetary)** model is the cornerstone of quantitative customer relationship management and lifecycle marketing:
- **Recency ($R$)**: How many days have elapsed since the customer's last purchase? (Lower is better).
- **Frequency ($F$)**: How many total purchases did the customer make within the lookback window? (Higher is better).
- **Monetary ($M$)**: How much total revenue did the customer generate within the lookback window? (Higher is better).

#### 2. Point-in-Time Correctness in RFM
> **CRITICAL PITFALL: An RFM table computed using `df['transaction_datetime'].max()` leaks future orders into historical training partitions.**

To make RFM leakage-safe:
1. Define an explicit reference cutoff date $T_{\\text{ref}}$ (e.g., $T_{\\text{ref}} = \\text{2024-06-30}$).
2. Filter strictly to historical records: $\\mathcal{D}_{\\text{hist}} = \\{x_i : t_i \\le T_{\\text{ref}}\\}$.
3. Compute $R$, $F$, and $M$ strictly within this historical window.
4. Predict outcomes occurring in the subsequent forward evaluation window $(T_{\\text{ref}}, T_{\\text{ref}} + 30\\text{ days}]$.

#### 3. Mathematical Scoring & RFM Segmentation
We assign quantile-based scores $S_R, S_F, S_M \\in \\{1, 2, 3, 4, 5\\}$:
- For Recency: Quintile 5 is the most recent (lowest days), Quintile 1 is the most stale.
- For Frequency & Monetary: Quintile 5 is the highest volume/spend.

Customers are then mapped to actionable lifecycle segments:
- **Champions**: $S_R \\ge 4, S_F \\ge 4, S_M \\ge 4$
- **Loyal Customers**: $S_R \\ge 3, S_F \\ge 3$
- **Potential Loyalists**: $S_R \\ge 4, S_F \\le 2$
- **At Risk**: $S_R \\le 2, S_F \\ge 3, S_M \\ge 3$
- **Hibernating / Lost**: $S_R = 1, S_F = 1$
"""))

    # Cell: RFM Implementation code & customer segment visualization
    cells.append(('code', """# Cell 18: Point-in-Time Correct RFM Engine & Customer Segmentation
def calculate_point_in_time_rfm(df: pd.DataFrame, cutoff_date: pd.Timestamp, lookback_days: int = 365) -> pd.DataFrame:
    \"\"\"
    Computes strictly point-in-time RFM metrics and behavioral segments as of cutoff_date.
    Guarantees zero forward leakage by filtering to t <= cutoff_date.
    \"\"\"
    start_lookback = cutoff_date - pd.Timedelta(days=lookback_days)
    
    # 1. Historical slice
    hist_mask = (df['transaction_datetime'] <= cutoff_date) & (df['transaction_datetime'] >= start_lookback)
    hist_df = df[hist_mask]
    
    # 2. Customer level aggregation
    rfm_grouped = hist_df.groupby('customer_id').agg(
        last_transaction=('transaction_datetime', 'max'),
        frequency=('transaction_amount', 'count'),
        monetary=('transaction_amount', 'sum')
    )
    
    # Recency: days elapsed from last transaction to cutoff_date
    rfm_grouped['recency'] = (cutoff_date - rfm_grouped['last_transaction']).dt.total_seconds() / 86400.0
    rfm_grouped['recency'] = np.round(rfm_grouped['recency'], 2)
    
    # 3. Quantile scoring (1 to 5)
    # Recency: inverted (lowest days -> score 5)
    rfm_grouped['r_score'] = pd.qcut(rfm_grouped['recency'], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    # Frequency & Monetary: rank-based qcut with handling for ties
    rfm_grouped['f_score'] = pd.qcut(rfm_grouped['frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm_grouped['m_score'] = pd.qcut(rfm_grouped['monetary'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    
    rfm_grouped['rfm_score'] = rfm_grouped['r_score'].astype(str) + rfm_grouped['f_score'].astype(str) + rfm_grouped['m_score'].astype(str)
    
    # 4. Segment taxonomy
    def assign_segment(row):
        r, f, m = row['r_score'], row['f_score'], row['m_score']
        if r >= 4 and f >= 4 and m >= 4:
            return 'Champions'
        elif r >= 3 and f >= 3:
            return 'Loyal Customers'
        elif r >= 4 and f <= 2:
            return 'Potential Loyalists'
        elif r <= 2 and f >= 3:
            return 'At Risk'
        elif r <= 2 and f <= 2:
            return 'Hibernating'
        else:
            return 'Need Attention'
            
    rfm_grouped['rfm_segment'] = rfm_grouped.apply(assign_segment, axis=1)
    return rfm_grouped

# Execute RFM as of 2024-06-30
rfm_snapshot = calculate_point_in_time_rfm(raw_df, cutoff_date=pd.Timestamp('2024-06-30 23:59:59'), lookback_days=365)
print(f"Point-in-Time RFM Snapshot (as of 2024-06-30) for {len(rfm_snapshot):,} active customers:")
display(rfm_snapshot.head())

# Visualization 5: RFM Customer Segment Breakdown
segment_counts = rfm_snapshot['rfm_segment'].value_counts()
fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
ax.bar(segment_counts.index, segment_counts.values, edgecolor='black', alpha=0.8)
ax.set_title("Point-in-Time RFM Customer Segment Distribution (Lookback = 365 Days)", fontsize=13, pad=12)
ax.set_xlabel("RFM Behavioral Segment", fontsize=11)
ax.set_ylabel("Customer Count", fontsize=11)
ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()
"""))

    # Section 31 to 37: Sequence Transitions, Category Switches, and Inactivity Dynamics
    cells.append(('markdown', """### 22. Inactivity Dynamics, Sequence Gaps & Category Switching Latency

#### 1. Concept: Inactivity Anomaly Ratio
A customer who typically purchases every 5 days and is now at 25 days of inactivity is exhibiting a major behavioral red flag. Conversely, a customer who typically purchases every 45 days and is at 25 days is well within normal cadence.
Thus, **raw recency alone is insufficient**; we must evaluate **relative inactivity**:

$$\\text{InactivityRatio}_{i, t} = \\frac{\\text{DaysSincePrevious}_{i, t}}{\\text{HistoricalMeanGap}_{i, t} + \\epsilon}$$

$$\\text{InactivityVolatility}_{i, t} = \\frac{\\text{MaxHistoricalGap}_{i, t}}{\\text{MinHistoricalGap}_{i, t} + \\epsilon}$$

#### 2. Concept: Category Switching Latency
Customer loyalty shifts can be detected by tracking sequence transitions across categorical choices (e.g., changes in `product_category` or `channel`).
Let:

$$C_{i, t} = \\mathbb{I}\\left(\\text{Category}_{i, t} \\neq \\text{Category}_{i, t-1}\\right)$$

We engineer:
- Cumulative category switches to date.
- Days elapsed since the last category exploration event.
"""))

    # Cell: Inactivity & Sequence Dynamics code
    cells.append(('code', """# Cell 19: Sequence Dynamics, Inactivity Ratios, and Category Switch Latencies
def extract_sequence_and_inactivity_features(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Computes relative inactivity ratios, inter-transaction gap dynamics, and category transition metrics.
    \"\"\"
    sorted_df = df.sort_values(['customer_id', 'transaction_datetime']).copy()
    grouped = sorted_df.groupby('customer_id')
    
    # 1. Previous transaction date and gap in days
    prev_date = grouped['transaction_datetime'].shift(1)
    gap_days = (sorted_df['transaction_datetime'] - prev_date).dt.total_seconds() / 86400.0
    
    # Cumulative mean gap up to previous transaction
    expanding_mean_gap = grouped.apply(lambda g: (g['transaction_datetime'] - g['transaction_datetime'].shift(1)).dt.total_seconds().div(86400.0).expanding().mean()).reset_index(level=0, drop=True)
    
    # 2. Inactivity Anomaly Ratio
    inactivity_ratio = (gap_days / (expanding_mean_gap + 1.0)).fillna(1.0).round(3)
    
    # 3. Category transition flags
    prev_cat = grouped['product_category'].shift(1)
    is_cat_switch = (sorted_df['product_category'] != prev_cat) & prev_cat.notna()
    cum_cat_switches = grouped.apply(lambda g: ((g['product_category'] != g['product_category'].shift(1)) & g['product_category'].shift(1).notna()).cumsum()).reset_index(level=0, drop=True)
    
    seq_df = pd.DataFrame({
        'inter_tx_gap_days': gap_days.fillna(0.0).round(2),
        'expanding_mean_gap_days': expanding_mean_gap.fillna(0.0).round(2),
        'inactivity_anomaly_ratio': inactivity_ratio.clip(0, 20),
        'is_category_switch': is_cat_switch.astype(np.int8),
        'cumulative_category_switches': cum_cat_switches.astype(np.int16)
    }, index=sorted_df.index)
    
    return seq_df.reindex(df.index)

seq_feats = extract_sequence_and_inactivity_features(raw_df)
print("Sequence Dynamics & Inactivity Features Preview:")
display(seq_feats.head())
"""))

    return cells
