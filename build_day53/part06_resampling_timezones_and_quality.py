"""
part06_resampling_timezones_and_quality.py - Part 6: Resampling, Irregular Series, Timezones & Temporal Quality Audit
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 38 & 39: Temporal Aggregation & Datetime Resampling
    cells.append(('markdown', """## Part 6: Resampling, Irregular Series, Timezones & Temporal Quality Audit

---

### 23. Temporal Aggregation & Datetime Resampling

#### 1. Concept: Event-Level vs. Time-Aggregated Representations
In machine learning systems, data exists in two primary temporal granularities:
1. **Event-Level Representation**: A row per transaction/click. Timestamps arrive at irregular, continuous intervals. Ideal for fraud detection, recommendation, and immediate hazard scoring.
2. **Time-Aggregated Representation**: Regular temporal intervals (daily, weekly, monthly). Ideal for demand forecasting, capacity planning, and cohort churn tracking.

#### 2. Resampling Dynamics in Pandas
Pandas `.resample()` operates like a temporal `groupby`, bucketizing time series into regular intervals:
- Daily: `'D'`
- Weekly: `'W'`
- Monthly: `'ME'` (Month-End) or `'MS'` (Month-Start)

Let us demonstrate how to resample irregular transactions into a regular customer-month and platform-wide weekly demand series.
"""))

    # Cell: Resampling code & platform weekly trend plot
    cells.append(('code', """# Cell 20: Temporal Resampling from Irregular Transactions to Regular Series
def resample_platform_demand(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Converts irregular event-level transactions into regular weekly platform-wide metrics.
    \"\"\"
    temp_df = df.set_index('transaction_datetime')
    # Resample weekly using sum, count, and average
    weekly_series = temp_df.resample('W').agg(
        weekly_revenue=('transaction_amount', 'sum'),
        weekly_transactions=('transaction_amount', 'count'),
        avg_order_value=('transaction_amount', 'mean'),
        total_quantity=('quantity', 'sum')
    )
    return weekly_series

platform_weekly = resample_platform_demand(raw_df)
print("Platform-Wide Weekly Resampled Metrics (First 5 weeks):")
display(platform_weekly.head())

# Visualization 6: Platform-Wide Weekly Transaction Revenue Over Time
fig = plt.figure(figsize=(11, 5))
ax = fig.add_subplot(111)
ax.plot(platform_weekly.index, platform_weekly['weekly_revenue'], linewidth=2)
ax.set_title("Platform-Wide Weekly Gross Transaction Volume (2022 - 2024)", fontsize=13, pad=12)
ax.set_xlabel("Calendar Week", fontsize=11)
ax.set_ylabel("Total Weekly Revenue ($)", fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    # Section 40: Missing Dates & Irregular Series
    cells.append(('markdown', """### 24. Missing Dates vs. Zero Activity in Irregular Series

#### 1. The Fundamental Distinction
In time-series modeling, one of the most widespread errors is confusing **missing data** with **zero activity**:
- **Missing Data (Data Loss)**: A sensor disconnected; database outage; missing survey response. The true value existed in nature but was unrecorded.
- **Zero Activity (Physical Inactivity)**: A customer did not purchase anything on Tuesday. There is no row.

#### 2. Imputation Trap
If you reindex a customer's transaction history to a daily grid and apply `ffill()` (forward-fill) to `transaction_amount`:
- You falsely declare that the customer spent \\$500 every single day following a \\$500 order!
- Correct imputation: `0.0` for amount and count; `ffill()` only for state variables like subscription status or balance.
"""))

    # Cell: Zero activity vs missing demonstration code
    cells.append(('code', """# Cell 21: Demonstration of Reindexing Irregular Event Series to Regular Daily Grid
demo_cust_id = raw_df['customer_id'].iloc[0]
cust_slice = raw_df[raw_df['customer_id'] == demo_cust_id].sort_values('transaction_datetime')

# Create a regular daily index across the customer's lifespan
daily_grid = pd.date_range(
    start=cust_slice['transaction_datetime'].min().floor('D'),
    end=cust_slice['transaction_datetime'].min().floor('D') + pd.Timedelta(days=14),
    freq='D'
)

# Aggregate customer transactions per day
daily_activity = cust_slice.set_index('transaction_datetime').resample('D').agg(
    daily_spend=('transaction_amount', 'sum'),
    order_count=('transaction_amount', 'count')
).reindex(daily_grid)

# Show difference between incorrect ffill vs correct zero-fill
daily_activity['incorrect_ffill_spend'] = daily_activity['daily_spend'].ffill()
daily_activity['correct_zerofill_spend'] = daily_activity['daily_spend'].fillna(0.0)

print(f"Daily Reindexing & Inactivity Handling for Customer {demo_cust_id}:")
display(daily_activity.head(10))
"""))

    # Section 41: Timezone Awareness & DST
    cells.append(('markdown', """### 25. Timezone Awareness: Naive vs. Aware & UTC vs. Local

#### 1. Concept: Timezone Pitfalls in Global Systems
- **Timezone-Naive**: Timestamp with no reference meridian (`2024-05-01 14:00:00`). Is it London? Tokyo? San Francisco?
- **Timezone-Aware**: Explicit offset from UTC (`2024-05-01 14:00:00-04:00` or `2024-05-01 18:00:00+00:00`).

#### 2. The Golden Rule of Timezones in ML
1. **Store & Align in UTC**: Every event ingested into feature stores and logs must be stored in UTC (`tz='UTC'`). This guarantees correct ordering across servers worldwide.
2. **Localize for Behavioral Features**: Human habits (eating lunch at 12:00, sleeping at 02:00, commuting at 08:00) occur in **local wall-clock time**.
   - If you compute `hour` in UTC for a customer in Los Angeles (UTC-7), an order placed at 08:00 AM local time becomes 15:00 (afternoon). The model completely misidentifies their morning routine!
"""))

    # Cell: Timezone demonstration code
    cells.append(('code', """# Cell 22: Timezone Localization, Conversion, and Wall-Clock Behavioral Alignment
naive_timestamps = pd.Series([
    pd.Timestamp('2024-06-15 14:00:00'),
    pd.Timestamp('2024-06-15 14:00:00'),
    pd.Timestamp('2024-06-15 14:00:00')
], name='naive_timestamp')

# Localize to UTC
utc_timestamps = naive_timestamps.dt.tz_localize('UTC')

# Convert to distinct local commercial regions
ny_time = utc_timestamps.dt.tz_convert('America/New_York')
london_time = utc_timestamps.dt.tz_convert('Europe/London')
tokyo_time = utc_timestamps.dt.tz_convert('Asia/Tokyo')

tz_comparison_df = pd.DataFrame({
    'UTC_Timestamp': utc_timestamps,
    'NY_Local_Time': ny_time,
    'NY_Local_Hour': ny_time.dt.hour,
    'Tokyo_Local_Time': tokyo_time,
    'Tokyo_Local_Hour': tokyo_time.dt.hour
})

print("Timezone Conversion and Local Wall-Clock Hour Shift:")
display(tz_comparison_df)
"""))

    # Section 42: Comprehensive Temporal Data Quality Report
    cells.append(('markdown', """### 26. Production Temporal Quality Assurance: `temporal_quality_report`

We construct an automated, high-throughput verification suite that flags:
1. **Chronological sequence inversions** (transactions dated prior to account registration).
2. **Delivery causality violations** (delivery completed prior to order timestamp).
3. **Cancellation anomalies** (cancellation logged before transaction timestamp).
4. **Duplicate timestamps** per customer.
5. **Future dates** beyond valid operational horizons.
"""))

    # Cell: Temporal Quality Report Code
    cells.append(('code', """# Cell 23: Production Temporal Integrity and Sanity Auditor
def temporal_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Performs comprehensive point-in-time and causality audits across lifecycle events.
    \"\"\"
    n_total = len(df)
    
    # 1. Event prior to registration
    pre_reg = (df['transaction_datetime'] < df['registration_date']).sum()
    
    # 2. Delivery prior to transaction
    valid_deliv = df['delivery_date'].dropna()
    pre_tx_deliv = (df['delivery_date'] < df['transaction_datetime']).sum()
    
    # 3. Cancellation prior to transaction
    pre_tx_cancel = (df['cancellation_date'] < df['transaction_datetime']).sum()
    
    # 4. Duplicate timestamps per customer
    dup_per_cust = df.duplicated(subset=['customer_id', 'transaction_datetime']).sum()
    
    # 5. Future date violations (relative to 2025-01-01)
    future_violations = (df['transaction_datetime'] > pd.Timestamp('2025-01-01')).sum()
    
    audit_table = pd.DataFrame([
        {'Rule': 'Transaction < Registration Date', 'Violations': pre_reg, 'Violation_Rate_%': round(pre_reg / n_total * 100, 4), 'Status': 'PASS' if pre_reg == 0 else 'FAIL'},
        {'Rule': 'Delivery < Transaction Timestamp', 'Violations': pre_tx_deliv, 'Violation_Rate_%': round(pre_tx_deliv / n_total * 100, 4), 'Status': 'PASS' if pre_tx_deliv == 0 else 'FAIL'},
        {'Rule': 'Cancellation < Transaction Timestamp', 'Violations': pre_tx_cancel, 'Violation_Rate_%': round(pre_tx_cancel / n_total * 100, 4), 'Status': 'PASS' if pre_tx_cancel == 0 else 'FAIL'},
        {'Rule': 'Duplicate Timestamps per Customer', 'Violations': dup_per_cust, 'Violation_Rate_%': round(dup_per_cust / n_total * 100, 4), 'Status': 'PASS' if dup_per_cust == 0 else 'FAIL'},
        {'Rule': 'Future Timestamps (> 2025-01-01)', 'Violations': future_violations, 'Violation_Rate_%': round(future_violations / n_total * 100, 4), 'Status': 'PASS' if future_violations == 0 else 'FAIL'}
    ]).set_index('Rule')
    
    return audit_table

integrity_audit = temporal_quality_report(raw_df)
print("Automated Temporal Integrity Audit Results:")
display(integrity_audit)
"""))

    return cells
