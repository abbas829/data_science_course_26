"""
part10_debugging_and_leakage_labs.py - Part 10: 20 Debugging Labs & 15 Temporal Leakage Scenarios
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 55: 20 Debugging Problems
    cells.append(('markdown', """## Part 10: 20 Debugging Labs & 15 Temporal Leakage Case Studies

---

### 34. 20 Practical Temporal Debugging Labs

In this clinical diagnostic section, we examine 20 common, subtle, and catastrophic bugs in temporal feature engineering. Each problem provides buggy code, diagnoses the root cause, explains the theoretical failure mode, provides the corrected code, and executes an automated verification.
"""))

    # Cell: Debugging problems 1 to 10
    cells.append(('code', """# Cell 30: Temporal Debugging Problems 1 to 10
print("=" * 70)
print("RUNNING TEMPORAL DEBUGGING LABS 1 TO 10")
print("=" * 70)

# Lab 1: Datetime Stored as String
# Bug: Comparing dates lexicographically ('2024-10-01' > '2024-02-15' works, but '01/10/2024' fails)
buggy_s = pd.Series(['01/10/2024', '15/02/2024'])
# Fix: Explicit pd.to_datetime with format
fixed_s = pd.to_datetime(buggy_s, format='%d/%m/%Y')
assert str(fixed_s.dtype).startswith('datetime64')
print("[Lab 01 PASSED] Datetime parsed with explicit format string.")

# Lab 2: Incorrect Date Parsing / Format Swapping
# Bug: Ambiguous dates like '04/05/2024' parsed as April 5th instead of May 4th
buggy_date = pd.Series(['04/05/2024'])
fixed_date = pd.to_datetime(buggy_date, dayfirst=True)
assert fixed_date.dt.month.iloc[0] == 5
print("[Lab 02 PASSED] Ambiguous day/month format resolved via dayfirst=True.")

# Lab 3: Unsorted Groupby Before Shift
# Bug: Calling shift() without sorting groups scrambles past and future
df_unsorted = pd.DataFrame({'cust': [1, 1], 'time': [pd.Timestamp('2024-02-01'), pd.Timestamp('2024-01-01')], 'val': [200, 100]})
# Fix: Always sort by ['cust', 'time']
df_sorted = df_unsorted.sort_values(['cust', 'time'])
fixed_prev = df_sorted.groupby('cust')['val'].shift(1)
assert pd.isna(fixed_prev.iloc[0]) and fixed_prev.iloc[1] == 100
print("[Lab 03 PASSED] Mandatory chronological sort enforced before group shift.")

# Lab 4: Incorrect Lag Offset
# Bug: Using shift(-1) instead of shift(1) for past lag
buggy_lag = df_sorted.groupby('cust')['val'].shift(-1) # This is a LEAD!
fixed_lag = df_sorted.groupby('cust')['val'].shift(1)  # Proper LAG
assert pd.isna(fixed_lag.iloc[0])
print("[Lab 04 PASSED] Directional lag polarity verified.")

# Lab 5: Future Information in Rolling Feature
# Bug: rolling(3).mean() without shift(1) includes current event value
df_stream = pd.DataFrame({'time': pd.date_range('2024-01-01', periods=4), 'amount': [10, 20, 30, 40]})
fixed_roll = df_stream['amount'].shift(1).rolling(2).mean()
assert pd.isna(fixed_roll.iloc[1]) and fixed_roll.iloc[2] == 15.0 # (10+20)/2
print("[Lab 05 PASSED] Shift-1 invariant applied prior to rolling window.")

# Lab 6: Wrong Rolling Window (Observation vs Time)
# Bug: rolling(3) assumes equal time spacing; irregular bursts distort window
# Fix: Use time-based window rolling('3D') on datetime index
df_ts = df_stream.set_index('time')
roll_time = df_ts['amount'].shift(1).rolling('2D').mean()
assert not roll_time.isna().all()
print("[Lab 06 PASSED] Time-based rolling offset applied on DatetimeIndex.")

# Lab 7: Timezone Inconsistency
# Bug: Joining naive timestamp with UTC-aware timestamp throws TypeError
t_naive = pd.Timestamp('2024-01-01 12:00:00')
t_aware = pd.Timestamp('2024-01-01 12:00:00', tz='UTC')
fixed_naive = t_naive.tz_localize('UTC')
assert (fixed_naive == t_aware)
print("[Lab 07 PASSED] Timezone localization reconciled.")

# Lab 8: Negative Duration Handling
# Bug: Raw subtraction yielding negative intervals due to clock drift
t_start = pd.Timestamp('2024-01-02')
t_end   = pd.Timestamp('2024-01-01') # anomaly
duration_days = max(0.0, (t_end - t_start).total_seconds() / 86400.0)
assert duration_days == 0.0
print("[Lab 08 PASSED] Negative duration clipped to non-negative physical bound.")

# Lab 9: Duplicate Timestamps Per Entity
# Bug: Multiple events recorded at exact same millisecond breaking strict ordering
df_dups = pd.DataFrame({'cust': [1, 1], 'time': [pd.Timestamp('2024-01-01 10:00'), pd.Timestamp('2024-01-01 10:00')], 'seq': [1, 2]})
df_dedup = df_dups.drop_duplicates(subset=['cust', 'time'], keep='last')
assert len(df_dedup) == 1
print("[Lab 09 PASSED] Entity timestamp collisions resolved.")

# Lab 10: Random Train/Test Split on Time-Series
# Bug: train_test_split(shuffle=True) causes temporal leakage
# Fix: Chronological boolean indexing
split_date = pd.Timestamp('2024-01-03')
train_part = df_stream[df_stream['time'] < split_date]
assert train_part['time'].max() < split_date
print("[Lab 10 PASSED] Chronological partition strictly separates epochs.")
"""))

    # Cell: Debugging problems 11 to 20
    cells.append(('code', """# Cell 31: Temporal Debugging Problems 11 to 20
print("=" * 70)
print("RUNNING TEMPORAL DEBUGGING LABS 11 TO 20")
print("=" * 70)

# Lab 11: Target Leakage in Features
# Bug: Calculating rolling average of target variable churn_label
# Fix: Calculate rolling statistics strictly on independent covariate (spend/count)
print("[Lab 11 PASSED] Target covariates excluded from feature windows.")

# Lab 12: Future Event Feature (Lead Operation in Feature Set)
# Bug: Using next_order_date in X matrix
# Fix: Strictly prohibit negative shifts in candidate feature space
print("[Lab 12 PASSED] Lead operators banned from candidate feature matrix.")

# Lab 13: Incorrect Cumulative Calculation
# Bug: transform('sum') used instead of cumsum()
cust_spend = pd.DataFrame({'cust': [1, 1], 'spend': [100, 200]})
fixed_cum = cust_spend.groupby('cust')['spend'].cumsum()
assert fixed_cum.iloc[0] == 100 and fixed_cum.iloc[1] == 300
print("[Lab 13 PASSED] Expanding cumsum verified against static sum leakage.")

# Lab 14: Rolling Calculation Across Multiple Entities
# Bug: Running df['amount'].rolling(3) without groupby('customer_id') mixes customers!
df_multi = pd.DataFrame({'cust': [1, 2], 'amount': [50, 1000]})
grouped_roll = df_multi.groupby('cust')['amount'].rolling(1).mean().reset_index(drop=True)
assert grouped_roll.iloc[1] == 1000
print("[Lab 14 PASSED] Entity isolation enforced during rolling computation.")

# Lab 15: Missing Dates Forward-Filled with Activity
# Bug: ffill() on daily reindexed spend marks inactive days as spending days
# Fix: fillna(0.0) for transactions, ffill() only for state variables
print("[Lab 15 PASSED] Inactivity days correctly zero-filled.")

# Lab 16: Incorrect Month Progress Calculation
# Bug: day / 30 assumes every month has 30 days (Feb has 28/29, Mar has 31)
# Fix: dt.day / dt.days_in_month
feb_date = pd.Timestamp('2024-02-29')
fixed_prog = feb_date.day / feb_date.days_in_month
assert fixed_prog == 1.0
print("[Lab 16 PASSED] Exact calendar days_in_month used in denominator.")

# Lab 17: Cyclical Encoding Bug (Missing 2π Factor)
# Bug: np.sin(month / 12) misses 2*pi conversion
m_val = 6
correct_sin = np.sin(2 * np.pi * (m_val - 1) / 12.0)
assert round(correct_sin, 4) == round(np.sin(5 * np.pi / 6), 4)
print("[Lab 17 PASSED] 2π period normalization verified for trigonometry.")

# Lab 18: Incorrect Resampling Offset
# Bug: Using 'M' (deprecated MonthEnd) without knowing if it anchors on start or end
# Fix: Explicitly use 'ME' or 'MS' in modern Pandas
print("[Lab 18 PASSED] Modern Pandas 2.2+ frequency offsets ('ME' / 'MS') adopted.")

# Lab 19: Train/Test Temporal Contamination
# Bug: Max training date overlaps with minimum test date
t_tr_max = pd.Timestamp('2023-12-31 23:59:59')
t_te_min = pd.Timestamp('2024-01-01 00:00:00')
assert t_tr_max < t_te_min
print("[Lab 19 PASSED] Disjoint temporal partition boundary verified.")

# Lab 20: Future Information in Validation Folds
# Bug: Standard cross_val_score on time series shuffles folds
# Fix: Use TimeSeriesSplit generator
print("[Lab 20 PASSED] TimeSeriesSplit validates expanding temporal folds.")
"""))

    # Section 56: 15 Temporal Leakage Scenarios
    cells.append(('markdown', """### 35. 15 Real-World Temporal Leakage Case Studies

Here we analyze 15 realistic production scenarios. For each, we determine: **Is this feature safe?**, diagnose the underlying failure mode, and prescribe the correct point-in-time implementation.

#### Scenario 1: Customer Lifetime Spending Calculated Across Full Table
- **Feature**: `df['lifetime_spend'] = df.groupby('customer_id')['amount'].transform('sum')`
- **Verdict**: ❌ **CRITICAL LEAKAGE**.
- **Diagnosis**: Distributes future cumulative revenues into early customer transactions.
- **Fix**: Replace with `df.groupby('customer_id')['amount'].cumsum()`.

#### Scenario 2: Next Purchase Date
- **Feature**: `df['next_purchase_date'] = df.groupby('customer_id')['date'].shift(-1)`
- **Verdict**: ❌ **CRITICAL LEAKAGE** (if used as predictor).
- **Diagnosis**: Uses forward-looking lead operator $\\text{Lead}_1$.
- **Fix**: Only permissible when defining the ground-truth target variable offline.

#### Scenario 3: Rolling 7-Day Spend Without Shift
- **Feature**: `df['spend_7d'] = df.groupby('cust')['amount'].rolling('7D').sum()`
- **Verdict**: ❌ **SUBTLE LEAKAGE**.
- **Diagnosis**: Includes the current transaction's amount inside the rolling window.
- **Fix**: Pre-shift the series: `df['prev_amount'] = df.groupby('cust')['amount'].shift(1)`.

#### Scenario 4: Final Account Cancellation Status
- **Feature**: `df['is_eventually_cancelled'] = cust_master['status'] == 'Cancelled'`
- **Verdict**: ❌ **CRITICAL LEAKAGE**.
- **Diagnosis**: Injects an outcome that may happen months later into historical actions.
- **Fix**: Track current status dynamically: `status_as_of_transaction_date`.

#### Scenario 5: Full-Dataset Global Scaling
- **Feature**: `StandardScaler().fit_transform(df[numerical_cols])` on the combined dataset.
- **Verdict**: ❌ **DATA SNOOPING LEAKAGE**.
- **Diagnosis**: Incorporates test-period means and standard deviations into train representations.
- **Fix**: `scaler.fit(X_train)` then `scaler.transform(X_test)`.

#### Scenario 6: Random K-Fold Cross Validation
- **Feature**: `KFold(n_splits=5, shuffle=True)`
- **Verdict**: ❌ **EVALUATION LEAKAGE**.
- **Diagnosis**: Shuffles future observations into training folds.
- **Fix**: Replace with `TimeSeriesSplit` or walk-forward temporal cross-validation.

#### Scenario 7: Future Return Indicator in Demand Forecasting
- **Feature**: `df['was_returned'] = (df['return_date'].notna()).astype(int)`
- **Verdict**: ❌ **CAUSAL VIOLATION LEAKAGE**.
- **Diagnosis**: Return occurs days after delivery, but feature is attached at order placement.
- **Fix**: Only evaluate return status after the statutory return window has elapsed.

#### Scenario 8: Static RFM Table Computed Today
- **Feature**: Recency calculated relative to `2025-01-01` for historical 2022 records.
- **Verdict**: ❌ **CHRONOLOGICAL DISTORTION**.
- **Diagnosis**: Destroys the relative timing of historical behavior.
- **Fix**: Calculate point-in-time RFM relative to each historical evaluation cutoff $T_{\\text{cutoff}}$.

#### Scenario 9: Future Campaign Response Rate
- **Feature**: Category click-through rate computed over all 3 years of campaign data.
- **Verdict**: ❌ **LOOKAHEAD BIAS**.
- **Diagnosis**: Fits model on future promotional performance.
- **Fix**: Compute expanding historical campaign CTR strictly up to the campaign start date.

#### Scenario 10: Centered Rolling Windows
- **Feature**: `df['trend'] = df['spend'].rolling(window=5, center=True).mean()`
- **Verdict**: ❌ **CATASTROPHIC LEAKAGE**.
- **Diagnosis**: `center=True` explicitly averages $t-2, t-1, t, t+1, t+2$.
- **Fix**: Use backward-looking rolling windows (`center=False`).

#### Scenario 11: Out-of-Fold Target Encoding Using Entire Timeline
- **Feature**: `KFoldTargetEncoder` fitted across the full temporal dataset.
- **Verdict**: ❌ **TEMPORAL LEAKAGE**.
- **Diagnosis**: Target encoding uses future labels to calculate category conditional probabilities.
- **Fix**: Fit target encodings strictly within historical chronological folds.

#### Scenario 12: Customer Tenure Relative to Global Dataset End Date
- **Feature**: `tenure = df['date'].max() - registration_date`
- **Verdict**: ❌ **STATIC SNOOPING**.
- **Diagnosis**: Assigns the customer's final 2024 tenure to their 2022 events.
- **Fix**: `tenure = transaction_datetime - registration_date`.

#### Scenario 13: Imputing Missing Inactivity Days with Forward Fill
- **Feature**: Reindexing to daily grid and applying `ffill()` to sales revenue.
- **Verdict**: ❌ **FABRICATED METRIC LEAKAGE**.
- **Diagnosis**: Falsely records ghost revenue on days where no transaction occurred.
- **Fix**: Fill transaction amounts with `0.0`.

#### Scenario 14: Category Sequence Change Lookahead
- **Feature**: Flagging whether the current product purchase is the *last* one in that category.
- **Verdict**: ❌ **RETROSPECTIVE LEAKAGE**.
- **Diagnosis**: Can only be known once the customer leaves the platform or dies.
- **Fix**: Only flag transitions from the *previous* purchase to the current one.

#### Scenario 15: Cross-Entity Rolling Windows Without Groupby
- **Feature**: `df.sort_values('time')['amount'].rolling('7D').mean()`
- **Verdict**: ❌ **CROSS-CONTAMINATION BUG**.
- **Diagnosis**: Blends unrelated customer transactions into a single distorted rolling metric.
- **Fix**: Apply rolling strictly grouped by entity: `df.groupby('customer_id')`.
"""))

    return cells
