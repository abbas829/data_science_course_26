"""
part12_practice_exercises_50.py - Part 12: 50 Graded Practice Exercises (Beginner to Expert)
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 57: 50 Hands-On Practice Exercises
    cells.append(('markdown', """## Part 12: 50 Graded Hands-On Practice Exercises

---

### 38. 50 Graded Practice Exercises with Solutions

This comprehensive curriculum progresses from **Beginner** (datetime extraction) to **Intermediate** (recency, lags, rolling), **Advanced** (trend, volatility, RFM, cyclical), and **Expert** (point-in-time pipelines, leakage audits, walk-forward architectures).
"""))

    # Cell: Exercises 1 to 15 (Beginner)
    cells.append(('code', """# Cell 32: Exercises 1 to 15 (Beginner Tier: Datetime Parsing & Calendar Extraction)
print("=" * 70)
print("EXECUTING EXERCISES 1 TO 15 (BEGINNER TIER)")
print("=" * 70)

# Ex 1: Robust Parsing of Mixed Formats
s1 = pd.Series(['2024-01-10', '15/02/2024', 'invalid'])
ex1_res = pd.to_datetime(s1, errors='coerce', format='mixed')
assert ex1_res.isna().sum() == 1
print("[Ex 01] Robust mixed format parsing: PASSED")

# Ex 2: Extract Four Basic Calendar Components
ts2 = pd.Timestamp('2024-07-15 14:30:00')
ex2_res = (ts2.year, ts2.month, ts2.day, ts2.hour)
assert ex2_res == (2024, 7, 15, 14)
print("[Ex 02] Calendar components extraction: PASSED")

# Ex 3: Day of Week Name and Number
ex3_dow = ts2.dayofweek # Monday=0
ex3_name = ts2.day_name()
assert ex3_dow == 0 and ex3_name == 'Monday'
print("[Ex 03] Day of week and name: PASSED")

# Ex 4: Binary Weekend Indicator
s4 = pd.date_range('2024-01-01', periods=7, freq='D')
is_weekend = (s4.dayofweek >= 5).astype(int)
assert is_weekend.sum() == 2
print("[Ex 04] Vectorized weekend indicator: PASSED")

# Ex 5: Fiscal Quarter Calculation
dt5 = pd.Timestamp('2024-11-05')
assert dt5.quarter == 4
print("[Ex 05] Fiscal quarter computation: PASSED")

# Ex 6: ISO Week Number
dt6 = pd.Timestamp('2024-01-01')
assert dt6.isocalendar().week == 1
print("[Ex 06] ISO week number: PASSED")

# Ex 7: Day of Year
dt7 = pd.Timestamp('2024-02-01')
assert dt7.dayofyear == 32
print("[Ex 07] Day of year extraction: PASSED")

# Ex 8: Month-End Boundary Indicator
s8 = pd.date_range('2024-02-27', periods=4, freq='D') # 27, 28, 29 (leap), 1
assert s8.is_month_end.tolist() == [False, False, True, False]
print("[Ex 08] Leap-year aware month-end detection: PASSED")

# Ex 9: Days Remaining in Month
dt9 = pd.Timestamp('2024-03-25')
days_rem = dt9.days_in_month - dt9.day
assert days_rem == 6
print("[Ex 09] Days remaining in month: PASSED")

# Ex 10: Normalized Month Progress
m_prog = round((dt9.day - 1) / (dt9.days_in_month - 1), 4)
assert m_prog == round(24 / 30, 4)
print("[Ex 10] Normalized month progress fraction: PASSED")

# Ex 11: Business Day Indicator
dow11 = dt9.dayofweek
is_bus = int(dow11 < 5)
assert is_bus == 1
print("[Ex 11] Business day indicator: PASSED")

# Ex 12: Extract Intraday Minute and Second
ts12 = pd.Timestamp('2024-05-01 18:45:30')
assert (ts12.minute, ts12.second) == (45, 30)
print("[Ex 12] Intraday resolution extraction: PASSED")

# Ex 13: Bin Hour into 4 Diurnal Phases
def get_diurnal_phase(hour):
    if hour < 6: return 'Night'
    elif hour < 12: return 'Morning'
    elif hour < 18: return 'Afternoon'
    else: return 'Evening'
assert get_diurnal_phase(14) == 'Afternoon'
print("[Ex 13] Diurnal time phase binning: PASSED")

# Ex 14: Daylight Commercial Business Hours Flag
def is_bus_hour(ts):
    return int(ts.dayofweek < 5 and 9 <= ts.hour < 17)
assert is_bus_hour(pd.Timestamp('2024-05-01 10:30')) == 1
assert is_bus_hour(pd.Timestamp('2024-05-04 10:30')) == 0 # Saturday
print("[Ex 14] Commercial business hours filter: PASSED")

# Ex 15: Epoch Timestamp Conversion
ts15 = pd.Timestamp('2024-01-01 00:00:00')
epoch_sec = ts15.timestamp()
assert epoch_sec == 1704067200.0
print("[Ex 15] POSIX epoch timestamp conversion: PASSED")
"""))

    # Cell: Exercises 16 to 30 (Intermediate)
    cells.append(('code', """# Cell 33: Exercises 16 to 30 (Intermediate Tier: Durations, Recency, Lags & Windows)
print("=" * 70)
print("EXECUTING EXERCISES 16 TO 30 (INTERMEDIATE TIER)")
print("=" * 70)

# Ex 16: Physical Elapsed Duration in Days
t_start = pd.Timestamp('2024-01-10 10:00:00')
t_end   = pd.Timestamp('2024-01-15 22:00:00')
dur_days = round((t_end - t_start).total_seconds() / 86400.0, 2)
assert dur_days == 5.5
print("[Ex 16] Physical elapsed duration: PASSED")

# Ex 17: Point-in-Time Customer Tenure
reg_ts = pd.Timestamp('2023-01-01')
event_ts = pd.Timestamp('2024-01-01')
tenure_m = round((event_ts - reg_ts).total_seconds() / (86400.0 * 30.4375), 1)
assert tenure_m == 12.0
print("[Ex 17] Point-in-time customer tenure: PASSED")

# Ex 18: Customer Inter-Event Arrival Delta
toy_tx = pd.DataFrame({'cust': [1, 1], 'time': [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-01-11')]})
toy_tx['prev'] = toy_tx.groupby('cust')['time'].shift(1)
toy_tx['gap_days'] = (toy_tx['time'] - toy_tx['prev']).dt.total_seconds() / 86400.0
assert toy_tx['gap_days'].iloc[1] == 10.0
print("[Ex 18] Customer inter-event arrival delta: PASSED")

# Ex 19: Lag-1 Purchase Amount
toy_df = pd.DataFrame({'cust': [1, 1, 1], 'amount': [100.0, 150.0, 200.0]})
toy_df['amount_lag1'] = toy_df.groupby('cust')['amount'].shift(1)
assert toy_df['amount_lag1'].tolist() == [np.nan, 100.0, 150.0] or (np.isnan(toy_df['amount_lag1'].iloc[0]) and toy_df['amount_lag1'].iloc[1] == 100.0)
print("[Ex 19] Lag-1 feature generation: PASSED")

# Ex 20: Lag-2 Purchase Amount
toy_df['amount_lag2'] = toy_df.groupby('cust')['amount'].shift(2)
assert toy_df['amount_lag2'].iloc[2] == 100.0
print("[Ex 20] Multi-step lag-2 feature: PASSED")

# Ex 21: Categorical Channel Lag
toy_df['channel'] = ['Web', 'App', 'In_Store']
toy_df['prev_channel'] = toy_df.groupby('cust')['channel'].shift(1)
assert toy_df['prev_channel'].iloc[1] == 'Web'
print("[Ex 21] Categorical sequence lag: PASSED")

# Ex 22: Point-in-Time Cumulative Spending
toy_df['cum_spend'] = toy_df.groupby('cust')['amount'].cumsum()
assert toy_df['cum_spend'].tolist() == [100.0, 250.0, 450.0]
print("[Ex 22] Point-in-time cumulative sum: PASSED")

# Ex 23: Cumulative Transaction Order Sequence Count
toy_df['order_seq'] = toy_df.groupby('cust').cumcount() + 1
assert toy_df['order_seq'].tolist() == [1, 2, 3]
print("[Ex 23] Cumulative transaction counter: PASSED")

# Ex 24: Cumulative Expanding Average Ticket Size
toy_df['expanding_avg'] = toy_df['cum_spend'] / toy_df['order_seq']
assert toy_df['expanding_avg'].tolist() == [100.0, 125.0, 150.0]
print("[Ex 24] Expanding average ticket size: PASSED")

# Ex 25: Shift-1 Invariant on Rolling Window
s25 = pd.Series([10.0, 20.0, 30.0, 40.0])
safe_roll_mean = s25.shift(1).rolling(2).mean()
assert np.isnan(safe_roll_mean.iloc[1]) and safe_roll_mean.iloc[2] == 15.0
print("[Ex 25] Shift-1 rolling invariant: PASSED")

# Ex 26: Rolling 3-Period Standard Deviation
roll_std = s25.shift(1).rolling(3).std()
assert round(roll_std.iloc[3], 2) == 10.0 # std of [10, 20, 30]
print("[Ex 26] Rolling standard deviation: PASSED")

# Ex 27: Time-Based Rolling Sum on DatetimeIndex
df_time = pd.DataFrame({'spend': [50, 100, 200]}, index=pd.date_range('2024-01-01', periods=3, freq='2D'))
time_roll = df_time['spend'].rolling('3D').sum()
assert time_roll.iloc[1] == 150 # Jan 1 + Jan 3
print("[Ex 27] Time-based rolling window ('3D'): PASSED")

# Ex 28: Rolling Minimum and Maximum Range
roll_min = s25.rolling(2).min()
roll_max = s25.rolling(2).max()
assert (roll_max - roll_min).iloc[1] == 10.0
print("[Ex 28] Rolling min-max range spread: PASSED")

# Ex 29: Inter-Arrival Gap Anomaly Detection
gaps = pd.Series([5, 6, 4, 30]) # sudden dormancy
mean_gap = gaps.iloc[:3].mean()
anomaly_ratio = gaps.iloc[3] / mean_gap
assert round(anomaly_ratio, 1) == 6.0
print("[Ex 29] Inter-arrival gap anomaly ratio: PASSED")

# Ex 30: Vectorized Lead Target Generation (Ground Truth Label)
df_lead = pd.DataFrame({'time': pd.date_range('2024-01-01', periods=3, freq='10D')})
df_lead['next_time'] = df_lead['time'].shift(-1)
df_lead['days_to_next'] = (df_lead['next_time'] - df_lead['time']).dt.days
assert df_lead['days_to_next'].iloc[0] == 10
print("[Ex 30] Ground-truth lead label construction: PASSED")
"""))

    # Cell: Exercises 31 to 40 (Advanced)
    cells.append(('code', """# Cell 34: Exercises 31 to 40 (Advanced Tier: Velocity, RFM, Cyclical & Quality)
print("=" * 70)
print("EXECUTING EXERCISES 31 TO 40 (ADVANCED TIER)")
print("=" * 70)

# Ex 31: Cyclical Month Sine and Cosine
m_val = 1
m_sin = round(np.sin(2 * np.pi * (m_val - 1) / 12), 4)
m_cos = round(np.cos(2 * np.pi * (m_val - 1) / 12), 4)
assert m_sin == 0.0 and m_cos == 1.0
print("[Ex 31] Cyclical month sine/cosine coordinates: PASSED")

# Ex 32: Cyclical Hour Encoding for Midnight vs Midday
h_mid = round(np.cos(2 * np.pi * 0 / 24), 4)
h_noon = round(np.cos(2 * np.pi * 12 / 24), 4)
assert h_mid == 1.0 and h_noon == -1.0
print("[Ex 32] Circadian polar coordinates: PASSED")

# Ex 33: Short-to-Long Spend Velocity Ratio
spend_7d = 70.0
spend_30d = 100.0
velocity = round(spend_7d / ((7.0 / 30.0) * spend_30d + 1e-4), 2)
assert velocity == 3.0
print("[Ex 33] Normalized spending velocity ratio: PASSED")

# Ex 34: Coefficient of Variation Volatility
mu, sigma = 100.0, 25.0
cv = round(sigma / (mu + 1e-4), 2)
assert cv == 0.25
print("[Ex 34] Scale-invariant coefficient of variation: PASSED")

# Ex 35: Point-in-Time Recency relative to Cutoff
cutoff_ref = pd.Timestamp('2024-06-30')
last_order = pd.Timestamp('2024-06-15')
rfm_recency = (cutoff_ref - last_order).days
assert rfm_recency == 15
print("[Ex 35] Point-in-time RFM recency: PASSED")

# Ex 36: Point-in-Time RFM Frequency
sample_orders = pd.Series([pd.Timestamp('2024-01-10'), pd.Timestamp('2024-05-12'), pd.Timestamp('2024-07-02')])
rfm_freq = (sample_orders <= cutoff_ref).sum()
assert rfm_freq == 2
print("[Ex 36] Leakage-free RFM frequency filter: PASSED")

# Ex 37: Promotional Campaign Event Window Indicator
today = pd.Timestamp('2024-11-25')
black_friday = pd.Timestamp('2024-11-29')
days_until_event = (black_friday - today).days
is_promo_window = int(0 <= days_until_event <= 7)
assert is_promo_window == 1
print("[Ex 37] Event proximity indicator: PASSED")

# Ex 38: Category Switch Sequence Latency
cats = pd.Series(['Electronics', 'Electronics', 'Apparel'])
is_switch = (cats != cats.shift(1)) & cats.shift(1).notna()
assert is_switch.tolist() == [False, False, True]
print("[Ex 38] Category sequence transition detection: PASSED")

# Ex 39: Weekly Resampling Aggregation
df_res = pd.DataFrame({'amt': [10, 20, 30]}, index=pd.date_range('2024-01-01', periods=3, freq='2D'))
weekly_agg = df_res.resample('W').sum()
assert weekly_agg['amt'].iloc[0] == 60
print("[Ex 39] Datetime resampling aggregation: PASSED")

# Ex 40: Timezone Aware Conversion
t_utc = pd.Timestamp('2024-06-01 12:00:00', tz='UTC')
t_est = t_utc.tz_convert('America/New_York')
assert t_est.hour == 8 # 4-hour offset in summer EDT
print("[Ex 40] Timezone localization & wall-clock conversion: PASSED")
"""))

    # Cell: Exercises 41 to 50 (Expert)
    cells.append(('code', """# Cell 35: Exercises 41 to 50 (Expert Tier: Production Pipelines, Leakage & Validation)
print("=" * 70)
print("EXECUTING EXERCISES 41 TO 50 (EXPERT TIER)")
print("=" * 70)

# Ex 41: Detecting Full-Dataset Aggregation Leakage
def audit_aggregation_leakage(df, entity_col, target_col):
    raw_sum = df.groupby(entity_col)[target_col].transform('sum')
    cum_sum = df.groupby(entity_col)[target_col].cumsum()
    # If raw sum exceeds cumsum at step 0, it leaks future data!
    has_leak = bool((raw_sum > cum_sum).any())
    return has_leak
df_leak = pd.DataFrame({'cust': [1, 1], 'amount': [10, 20]})
assert audit_aggregation_leakage(df_leak, 'cust', 'amount') == True
print("[Ex 41] Static aggregation leakage detector: PASSED")

# Ex 42: Chronological Train-Validation Split Verification
tr_dates = pd.date_range('2023-01-01', '2023-12-31')
val_dates = pd.date_range('2024-01-01', '2024-06-30')
assert tr_dates.max() < val_dates.min()
print("[Ex 42] Disjoint chronological boundary assertion: PASSED")

# Ex 43: TimeSeriesSplit Expanding Window Folds Generator
tscv_test = TimeSeriesSplit(n_splits=3)
splits = list(tscv_test.split(np.arange(100)))
for tr, te in splits:
    assert max(tr) < min(te)
print("[Ex 43] TimeSeriesSplit non-overlapping assertion: PASSED")

# Ex 44: Walk-Forward Sliding Window Indexer
def walk_forward_indices(n_total, train_size, test_size, step):
    for start in range(0, n_total - train_size - test_size + 1, step):
        tr = list(range(start, start + train_size))
        te = list(range(start + train_size, start + train_size + test_size))
        yield tr, te
wf_splits = list(walk_forward_indices(100, 40, 10, 10))
assert len(wf_splits) == 6
print("[Ex 44] Sliding-window walk-forward generator: PASSED")

# Ex 45: Zero-Fill vs Forward-Fill Activity Auditor
daily_series = pd.Series([100.0, np.nan, np.nan])
assert daily_series.fillna(0.0).sum() == 100.0
assert daily_series.ffill().sum() == 300.0 # 200 ghost revenue!
print("[Ex 45] Ghost revenue ffill audit: PASSED")

# Ex 46: Out-of-Fold Historical Target Encoding
df_te = pd.DataFrame({'group': ['A', 'A', 'B', 'B'], 'y': [0, 1, 1, 1]})
# Expanding historical target mean (excluding current row)
oof_te = df_te.groupby('group')['y'].apply(lambda s: s.shift(1).expanding().mean())
assert np.isnan(oof_te.iloc[0]) and oof_te.iloc[1] == 0.0
print("[Ex 46] Point-in-time historical target encoding: PASSED")

# Ex 47: Temporal Feature Engineer Fit/Transform Schema Check
tfe_test = TemporalFeatureEngineer()
tfe_test.fit(pd.DataFrame({'transaction_datetime': [pd.Timestamp('2024-01-01')]}))
assert tfe_test.fitted_max_date_ == pd.Timestamp('2024-01-01')
print("[Ex 47] Transformer state persistence: PASSED")

# Ex 48: Population Stability Index (PSI) Drift Monitor
def calculate_psi(expected, actual, bins=10):
    exp_pct, _ = np.histogram(expected, bins=bins)
    act_pct, _ = np.histogram(actual, bins=bins)
    exp_pct = np.maximum(exp_pct / len(expected), 1e-4)
    act_pct = np.maximum(act_pct / len(actual), 1e-4)
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return round(psi, 4)
psi_rng = np.random.default_rng(42)
val_psi = calculate_psi(psi_rng.normal(0, 1, 2000), psi_rng.normal(0, 1, 2000))
assert val_psi < 0.25 # PSI < 0.25 indicates no major distribution shift
print("[Ex 48] PSI temporal distribution drift monitor: PASSED")

# Ex 49: Causality Sequence Auditor (Delivery < Order Violation)
tx_ts_test = pd.Timestamp('2024-05-10 12:00:00')
deliv_ts_bad = pd.Timestamp('2024-05-09 10:00:00')
has_causality_violation = bool(deliv_ts_bad < tx_ts_test)
assert has_causality_violation == True
print("[Ex 49] Causality violation detector: PASSED")

# Ex 50: Point-in-Time Cutoff Filter Invariant
df_stream_test = pd.DataFrame({'t': pd.date_range('2024-01-01', periods=5, freq='D')})
cutoff_test = pd.Timestamp('2024-01-03')
filtered_view = df_stream_test[df_stream_test['t'] <= cutoff_test]
assert filtered_view['t'].max() == cutoff_test
print("[Ex 50] Strict point-in-time cutoff invariant: PASSED")
"""))

    return cells
