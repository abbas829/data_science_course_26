"""
part06_feature_engineering_customer_timezones.py - Week 6 Day 42
Sections 46-57: Reusable Date Feature Engineering Pipeline,
Customer Recency & Cadence Features, Inter-Event Duration (diff().dt.days),
Timedelta vs Timestamp vs Period Architecture, Timezone Localization & Conversion,
Business Calendars & Holidays, Missing Dates & Alignment with date_range,
Data Quality Checks & Integrity Auditing, Future Data Leakage Prevention,
and Chronological Train/Test Splitting for ML.
"""

def get_cells():
    cells = []

    # Section 46: Date-Based Feature Engineering
    cells.append(('markdown', """---

## 🛠️ 46. Reusable Date-Based Feature Engineering Function

### Concept & Production Best Practice
In machine learning pipelines, time features must be generated deterministically and without mutating the input DataFrame.
Here is a production-grade, vectorized feature engineering function adhering to pure functional design."""))

    cells.append(('code', """def create_date_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    \"\"\"
    Vectorized extraction of calendar and cyclical features from a datetime column.
    Guarantees no side effects on the input DataFrame.
    \"\"\"
    # Ensure pure functional behavior via deep copy
    out = df.copy()
    
    # Ensure column is parsed to datetime64[ns]
    dt_col = pd.to_datetime(out[date_column])
    
    out["year"] = dt_col.dt.year.astype("int32")
    out["quarter"] = dt_col.dt.quarter.astype("int8")
    out["month"] = dt_col.dt.month.astype("int8")
    out["day"] = dt_col.dt.day.astype("int8")
    out["day_of_week"] = dt_col.dt.dayofweek.astype("int8")
    out["day_name"] = dt_col.dt.day_name().astype("category")
    out["is_weekend"] = (dt_col.dt.dayofweek >= 5).astype("bool")
    out["day_of_year"] = dt_col.dt.day_of_year.astype("int16")
    out["week_of_year"] = dt_col.dt.isocalendar().week.astype("int8")
    out["is_month_start"] = dt_col.dt.is_month_start.astype("bool")
    out["is_month_end"] = dt_col.dt.is_month_end.astype("bool")
    out["is_quarter_start"] = dt_col.dt.is_quarter_start.astype("bool")
    out["is_quarter_end"] = dt_col.dt.is_quarter_end.astype("bool")
    
    return out

# Verification test on sample records
sample_raw = pd.DataFrame({"order_date": ["2026-01-01", "2026-02-14", "2026-03-31", "2026-12-25"]})
sample_engineered = create_date_features(sample_raw, "order_date")
display(sample_engineered)"""))

    # Section 47: Time-Based Customer Features
    cells.append(('markdown', """---

## 👥 47. Customer Temporal Features: Recency & Lifetime Velocity

### Concept & Recency
In customer analytics and churn modeling, when a customer last interacted is often the single most predictive feature of future conversion.
* **First Purchase Date**: The customer's cohort acquisition anchor.
* **Last Purchase Date**: The most recent transaction timestamp.
* **Recency (`days_since_last_purchase`)**: Calendar days elapsed between the customer's last purchase and an anchor analysis date (e.g. today or snapshot date).
* **Customer Lifetime (Tenure)**: Days between first purchase and last purchase.

Let's generate a customer transaction log and build customer-level recency features."""))

    cells.append(('code', """rng_cust = np.random.default_rng(42)

# Generate 500 orders across 50 customers over 180 days
customer_ids = [f"CUST_{i:03d}" for i in range(1, 51)]
order_dates = pd.to_datetime("2026-01-01") + pd.to_timedelta(rng_cust.integers(0, 180, 500), unit="D")
order_amounts = np.round(rng_cust.exponential(scale=75, size=500) + 15, 2)

orders_df = pd.DataFrame({
    "customer_id": rng_cust.choice(customer_ids, size=500),
    "order_date": order_dates,
    "amount": order_amounts
}).sort_values(["customer_id", "order_date"]).reset_index(drop=True)

# Snapshot date representing the analytical cutoff (end of Q2 2026)
snapshot_date = pd.Timestamp("2026-07-01")

# Build customer temporal feature matrix
customer_features = orders_df.groupby("customer_id").agg(
    first_purchase=("order_date", "min"),
    last_purchase=("order_date", "max"),
    total_orders=("amount", "count"),
    total_revenue=("amount", "sum"),
    average_order_value=("amount", "mean")
).round(2)

# Calculate temporal intervals
customer_features["tenure_days"] = (customer_features["last_purchase"] - customer_features["first_purchase"]).dt.days
customer_features["days_since_last_purchase"] = (snapshot_date - customer_features["last_purchase"]).dt.days

print("=== CUSTOMER TEMPORAL FEATURES & RECENCY PROFILE ===")
display(customer_features.head(6))"""))

    # Section 48: Time Between Events
    cells.append(('markdown', """---

## ⏱️ 48. Time Between Events: Purchase Intervals & Inter-Arrival Times

### Concept & Production Utility
How frequently does a customer return? In IoT telemetry, what is the duration between error signals?
Calculating the time elapsed between sequential events for the same entity requires:
```python
df.groupby("customer_id")["order_date"].diff().dt.days
```

Let's measure customer inter-purchase intervals."""))

    cells.append(('code', """orders_df["days_since_previous_order"] = (
    orders_df.groupby("customer_id")["order_date"].diff().dt.days
)

print("=== INTER-ORDER INTERVALS (FIRST 10 CUSTOMER ORDERS) ===")
display(orders_df.head(10))"""))

    # Section 49: Datetime + Time Deltas
    cells.append(('markdown', """---

## ⌛ 49. Datetime Coordinates: Timestamp vs Timedelta vs Period

### Architectural Comparison
The triad of Pandas temporal types each serve distinct mathematical and business purposes:

| Concept | Pandas Class | Real-World Representation | Example |
| :--- | :--- | :--- | :--- |
| **Point in Time** | `pd.Timestamp` | A specific instant on a timeline | `2026-01-15 14:32:00` |
| **Duration of Time** | `pd.Timedelta` | An absolute difference between two instants | `7 days, 04:30:00` |
| **Span of Time** | `pd.Period` | A bounded regular calendar interval | `2026Q1` or `2026-05` |

Let's verify operations across all three in code."""))

    cells.append(('code', """# Point in time
t1 = pd.Timestamp("2026-03-01 09:00:00")
t2 = pd.Timestamp("2026-03-08 17:30:00")

# Duration of time (Timedelta)
duration = t2 - t1
print(f"Timestamp 1       : {t1}")
print(f"Timestamp 2       : {t2}")
print(f"Timedelta Duration: {duration}")
print(f"Duration in Days  : {duration.days} days")
print(f"Duration in Secs  : {duration.total_seconds():,.0f} seconds")

# Period span
p = pd.Period("2026-03", freq="M")
print(f"Period            : {p}")
print(f"Contains t1?      : {p.start_time <= t1 <= p.end_time}")"""))

    # Section 50: Time Zones
    cells.append(('markdown', """---

## 🌍 50. Time Zones: Localization, Conversion & UTC Standards

### Concept & Production Best Practices
1. **Naive Datetime**: Contains no timezone metadata (`2026-01-01 12:00:00`). Is it London, New York, or Tokyo? Naive timestamps invite catastrophic errors when merging servers across regions.
2. **Aware Datetime**: Contains explicit UTC offset (`2026-01-01 12:00:00+00:00`).
3. **Enterprise Rule**: **Always store and process timestamps in UTC**. Localize only at the final dashboard presentation layer.

### Methods:
* `tz_localize('UTC')`: Informs Pandas that a naive series is UTC.
* `tz_convert('America/New_York')`: Converts UTC timestamps to a local timezone (adjusting clock for Daylight Saving Time automatically).

Let's demonstrate localization and conversion."""))

    cells.append(('code', """# Create a naive timestamp
naive_ts = pd.Timestamp("2026-07-01 12:00:00")
print(f"Naive Timestamp: {naive_ts} | tz: {naive_ts.tz}")

# Localize to UTC
utc_ts = naive_ts.tz_localize("UTC")
print(f"UTC Aware Timestamp: {utc_ts} | tz: {utc_ts.tz}")

# Convert to New York and Tokyo
ny_ts = utc_ts.tz_convert("America/New_York")
tokyo_ts = utc_ts.tz_convert("Asia/Tokyo")

print(f"New York Time (EDT) : {ny_ts} (UTC -4)")
print(f"Tokyo Time (JST)    : {tokyo_ts} (UTC +9)")"""))

    # Section 51: Business Day & Holiday Calendars
    cells.append(('markdown', """---

## 🏛️ 51. Business Day & Holiday Calendars

### Concept & Custom Schedules
Standard `freq='B'` skips Saturdays and Sundays. However, true corporate schedules also skip federal and national holidays (New Year's Day, Memorial Day, Christmas, etc.).
Using `pandas.tseries.holiday`, you can integrate custom holiday calendars into business day calculations."""))

    cells.append(('code', """from pandas.tseries.holiday import USFederalHolidayCalendar

cal = USFederalHolidayCalendar()
holidays = cal.holidays(start="2026-01-01", end="2026-12-31")

print(f"Total US Federal Holidays in 2026: {len(holidays)}")
print("Sample Holidays:")
for h in holidays[:4]:
    print(f"  * {h.date()} ({h.day_name()})")"""))

    # Section 52 & 53: Missing Dates & date_range
    cells.append(('markdown', """---

## 🧩 52 & 53. Missing Dates in Time Series & `pd.date_range()` Alignment

### Concept: Missing Observation vs Missing Date
* **Missing Observation (NaN value)**: The date row exists (`2026-01-05`), but `sales = NaN`.
* **Missing Date (Omission)**: The entire row for `2026-01-05` is completely absent from the DataFrame!

Missing dates break rolling windows and shift calculations. To restore temporal integrity:
1. Generate the complete expected calendar using `pd.date_range(start, end, freq="D")`.
2. Reindex or merge the DataFrame against this complete calendar axis.

Let's demonstrate how to detect and repair missing date gaps."""))

    cells.append(('code', """# Create a DataFrame with gaps (Jan 3 and Jan 5 are completely missing)
gapped_records = pd.DataFrame({
    "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-06"]),
    "sales": [1200.0, 1500.0, 1800.0, 2100.0]
}).set_index("date")

print("=== ORIGINAL GAPPED TIME SERIES ===")
display(gapped_records)

# 1. Generate complete continuous date axis
full_calendar = pd.date_range(start="2026-01-01", end="2026-01-06", freq="D")

# 2. Reindex to expose the missing dates
reindexed_df = gapped_records.reindex(full_calendar)
reindexed_df.index.name = "date"
reindexed_df["was_missing"] = reindexed_df["sales"].isna()

print("\\n=== REINDEXED CONTINUOUS TIME SERIES (EXPOSING GAPS) ===")
display(reindexed_df)"""))

    # Section 54: Time-Series Data Quality Checks
    cells.append(('markdown', """---

## 🛡️ 54. Time-Series Data Quality Checks: Reusable Auditing Function

### Production Gatekeeper
Before feeding a time series to a forecasting model or executive KPI dashboard, run an automated audit verifying:
1. No duplicate timestamps.
2. Complete monotonicity (sorted in ascending order).
3. No future dates beyond an allowed threshold.
4. Total count of missing dates.

Let's construct and execute this validation suite."""))

    cells.append(('code', """def validate_timeseries_integrity(df: pd.DataFrame, date_col: str, expected_freq: str = "D"):
    \"\"\"
    Performs comprehensive quality checks on a time-series column.
    \"\"\"
    ts_series = pd.to_datetime(df[date_col]).dropna()
    total_rows = len(ts_series)
    duplicates = ts_series.duplicated().sum()
    is_sorted = ts_series.is_monotonic_increasing
    min_date = ts_series.min()
    max_date = ts_series.max()
    
    # Check for gaps if daily
    if expected_freq == "D":
        expected_range = pd.date_range(min_date, max_date, freq="D")
        actual_set = set(ts_series.dt.date)
        missing_count = len(expected_range) - len(actual_set)
    else:
        missing_count = "N/A"
        
    audit_report = {
        "total_rows": total_rows,
        "duplicate_timestamps": int(duplicates),
        "is_chronologically_sorted": bool(is_sorted),
        "start_date": str(min_date.date()),
        "end_date": str(max_date.date()),
        "missing_calendar_dates": missing_count,
        "quality_score": 100 if (duplicates == 0 and is_sorted and missing_count == 0) else 80
    }
    return pd.Series(audit_report)

print("Integrity Audit on Reindexed Daily Series:")
print(validate_timeseries_integrity(reindexed_df.reset_index(), "date"))"""))

    # Section 55: Time-Series Data Integrity
    cells.append(('markdown', """---

## 🔧 55. Resolving Duplicate Timestamps

### Concept & Resolution Strategies
When duplicate timestamps occur in an event log (e.g., two orders recorded at the exact same second), you cannot set a unique DatetimeIndex without resolving them.
* **Strategy A (Aggregation)**: Sum or average duplicate rows to collapse into a single unified record.
* **Strategy B (Jitter / Microsecond Disambiguation)**: Retain records by distinguishing sequence orders.

Let's resolve duplicate timestamps via aggregation."""))

    cells.append(('code', """dup_records = pd.DataFrame({
    "date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03"]),
    "sales": [100.0, 150.0, 200.0, 220.0, 300.0]
})

print(f"Duplicates present: {dup_records['date'].duplicated().sum()}")

# Resolve duplicates via GroupBy aggregation before establishing DatetimeIndex
deduped_df = dup_records.groupby("date", as_index=True)["sales"].sum().to_frame()
print("Resolved series with clean unique DatetimeIndex:")
display(deduped_df)"""))

    # Section 56: Data Leakage Prevention
    cells.append(('markdown', """---

## 🚫 56. Future Data Leakage Prevention: Rules of Engagement

### The Fundamental Law of Time-Series Machine Learning
> **Rule of Temporal Causality**: Feature engineering at row $t$ may ONLY utilize information available at or prior to time $t$. Any inclusion of information from $t+1, t+2, \dots$ constitutes **future data leakage**.

```text
========================================================================================
                          LEAKAGE DETECTION TAXONOMY
========================================================================================
  [LEGAL / SAFE]:
  * lag_1 = shift(1)                     ──► Strictly in the past
  * rolling_7 = rolling(7).mean()        ──► Backward-looking window [t-6 to t]
  * expanding_mean = expanding().mean()  ──► Backward-looking from t0 to t

  [ILLEGAL / LEAKAGE]:
  * lead_1 = shift(-1)                   ──► Tomorrow's observation leaked into today
  * rolling_centered = rolling(7, center=True).mean() ──► Uses 3 days into future!
  * global_scaler = StandardScaler().fit(entire_dataset) ──► Test distribution leaked!
========================================================================================
```

Let's verify that our rolling and expanding windows are backward-looking and contain zero future leakage."""))

    cells.append(('code', """# Demonstration: Verifying that rolling() is backward-looking by default
test_seq = pd.Series([10, 20, 30, 40, 50], index=pd.date_range("2026-01-01", periods=5, freq="D"))

safe_rolling = test_seq.rolling(3).mean()
# At 2026-01-03, window is [10, 20, 30] -> mean = 20.0
# Notice that 40 (Jan 4) has ZERO influence on Jan 3!
print("=== VERIFYING ZERO LEAKAGE IN ROLLING WINDOWS ===")
display(pd.DataFrame({"value": test_seq, "backward_rolling_3": safe_rolling}))"""))

    # Section 57: Train / Test Split for Time Data
    cells.append(('markdown', """---

## 🔀 57. Train / Test Split for Time Data: Chronological Slicing

### Why Random `train_test_split` Is Fatal for Time Series
Using Scikit-Learn's `train_test_split(shuffle=True)` on time-series data shuffles future rows into the training set and past rows into the test set. The model memorizes future patterns to predict past events, yielding absurdly high validation scores that fail completely when deployed.

### The Correct Practice: Chronological Cutoff Split
Choose a strict calendar cutoff (e.g. 80% date threshold):
* **Training Set**: Historical data from start date up to cutoff.
* **Test Set**: Future data from cutoff onward.

Let's execute a clean chronological split."""))

    cells.append(('code', """# Simulate 365 days of data
ml_dates = pd.date_range("2026-01-01", "2026-12-31", freq="D")
ml_df = pd.DataFrame({"sales": rng_cust.normal(10000, 1000, len(ml_dates))}, index=ml_dates)

# Define 80% chronological split cutoff
cutoff_idx = int(len(ml_df) * 0.8)
cutoff_date = ml_df.index[cutoff_idx]

train_df = ml_df.loc[:cutoff_date]
test_df = ml_df.loc[cutoff_date + pd.Timedelta(days=1):]

print("=== CHRONOLOGICAL TEMPORAL SPLIT ===")
print(f"Cutoff Date     : {cutoff_date.date()}")
print(f"Training Span   : {train_df.index.min().date()} to {train_df.index.max().date()} ({len(train_df)} days)")
print(f"Testing Span    : {test_df.index.min().date()} to {test_df.index.max().date()} ({len(test_df)} days)")
assert train_df.index.max() < test_df.index.min(), "Strict temporal separation verified!"
print("Zero overlap: Train end is strictly before Test start.")"""))

    return cells
