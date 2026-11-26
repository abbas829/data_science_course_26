"""
part01_foundations_datetime_parsing.py - Week 6 Day 42
Sections 1-9: Learning Objectives, Teaching Framework, Time-Series Mental Model,
DateTime Fundamentals, Parsing Messy Dates, DateTime Validation Workflow,
DateTime Component Extraction, Weekend/Weekday Features, and Periods.
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(('markdown', """# ⏱️ Week 6 — Day 42: Advanced Pandas: DateTime, Time Series, Resampling, Rolling Windows & Time-Based Feature Engineering
### Phase 4: Data Analysis with Python | 26-Week Data Science & AI Roadmap

---

## 🎯 1. Day 42 Learning Objectives

Welcome to **Day 42**! Over Days 34–41, you conquered NumPy array computing, foundational DataFrames, data cleaning, GroupBy aggregations, relational merging, and multi-dimensional reshaping with MultiIndexes and method-chained pipelines.

Today marks a major pedagogical leap: **temporal data science**. Time is not just another categorical column or arbitrary numeric variable. Time has **direction, periodicity, seasonality, non-stationarity, and an immutable causal arrow**. 

```text
========================================================================================
                              DAY 42 ARCHITECTURAL PROGRESSION
========================================================================================
  1. DATETIME OBJECTS       ──► Timestamps, DatetimeIndex, nanosecond resolution, ISO-8601
             │
             ▼
  2. DATE PARSING & AUDIT   ──► Robust coercing, multi-format parsing, NaT investigation
             │
             ▼
  3. COMPONENT EXTRACTION   ──► Calendar attributes: year, quarter, month, day, weekday, flags
             │
             ▼
  4. DATETIME INDEXING      ──► Monotonic time-coordinates, partial-string slicing, offsets
             │
             ▼
  5. RESAMPLING ENGINE      ──► Frequency downsampling (ME, W, D) vs upsampling, multi-metric agg
             │
             ▼
  6. WINDOW CALCULATIONS    ──► Rolling (fixed & time-aware), Expanding (cumulative), EWM (smoothing)
             │
             ▼
  7. SHIFTS, LAGS & RATES   ──► Temporal shifts, leads (leakage warning), diffs, percentage growth
             │
             ▼
  8. GROUPED TIME DYNAMICS  ──► Multi-entity rolling windows, entity lag, customer purchase intervals
             │
             ▼
  9. PRODUCTION ML FEATURES ──► Time-aware splits, zero-leakage feature store, pipeline export
========================================================================================
```

### Specific Capabilities You Will Master:
* Distinguish `pd.Timestamp`, `pd.Timedelta`, `pd.Period`, and `np.datetime64[ns]` at the memory level.
* Parse messy, multi-format, and corrupt temporal strings safely with `pd.to_datetime()` and build strict validation gates.
* Extract rich calendar features (`.dt.year`, `.dt.month`, `.dt.day_name()`, `.dt.quarter`, `.dt.is_month_end`, `.dt.dayofweek`).
* Establish monotonic, chronological `DatetimeIndex` structures for efficient slice retrieval (`df.loc['2026-01':'2026-03']`).
* Resample high-frequency transactions to daily, weekly, and monthly analytical grains using modern Pandas frequency aliases (`ME`, `MS`, `W`, `D`, `QE`, `h`).
* Calculate moving statistics over fixed-period (`rolling(7)`) and calendar-duration (`rolling('7D')`) windows.
* Implement cumulative metrics (`expanding()`, `cumsum()`, `cummax()`) and exponential smoothing (`ewm()`).
* Construct temporal lag features (`shift(1)`) while diagnosing and eliminating future-data leakage (`shift(-1)`).
* Measure customer purchase cadence, inter-event duration, and churn risk via grouped `diff().dt.days`.
* Engineer production-grade, leak-free feature pipelines with chronological validation splits for downstream machine learning.

---

## 🧠 2. Teaching Philosophy & Structural Framework

Every major concept in Day 42 adheres to the production-tested curriculum standard:

```text
Concept Definition
       ↓
Why It Matters in Enterprise Systems
       ↓
Mental Model & Data Coordinate Diagram
       ↓
Standard Syntax & Parameters
       ↓
Micro-Example
       ↓
Real-World Production Implementation
       ↓
Hands-On Practice & Verification
       ↓
Common Traps & Edge Cases
       ↓
Senior Data Scientist / ML Engineer Takeaway
```

---

## ⏳ 3. Time-Series Mental Model: The Arrow of Time

> **Core Principle**: Time-series analysis is not simply working with dates. It is understanding observations in their strict temporal order and extracting information from that order without violating causality.

In standard cross-sectional machine learning (e.g., predicting house prices), rows are often assumed to be independent and identically distributed ($i.i.d.$). You can shuffle rows randomly without destroying the underlying joint probability distribution.

In **temporal data**, shuffling destroys the primary signal. An observation at time $t$ is conditioned on the state at $t-1, t-2, \dots, t-k$.

```text
========================================================================================
                              THE TIME-SERIES SIGNAL CHAIN
========================================================================================
  Raw Timestamp  ──►  "2026-01-15 08:32:15.120+00:00" (Unstructured / String / Epoch)
        │
        ▼
  pd.Timestamp   ──►  64-bit nanosecond integer relative to UNIX epoch (1970-01-01)
        │
        ▼
  DatetimeIndex  ──►  Monotonically sorted temporal coordinate axis for the DataFrame
        │
        ▼
  Temporal Grain ──►  Defined frequency: Hourly (h) ──► Daily (D) ──► Monthly (ME)
        │
        ▼
  Resampling     ──►  Aggregate irregular events into uniform calendar intervals
        │
        ▼
  Window State   ──►  Rolling moving averages, expanding baselines, exponential weights
        │
        ▼
  Lag Dynamics   ──►  Autoregressive signals (t-1, t-7, t-30) representing past momentum
        │
        ▼
  Feature Store  ──►  ML-ready matrix without future leakage (Time-aware train/test split)
========================================================================================
```"""))

    # Section 4: Datetime Fundamentals
    cells.append(('markdown', """---

## 🏛️ 4. DateTime Fundamentals: Timestamps, Types & Representations

### Concept & Why It Matters
In Python, standard `datetime.datetime` objects are general-purpose but slow when scaled to millions of rows because they store Python heap objects for each element.
Pandas builds on NumPy's `datetime64[ns]` array structure, representing time as a contiguous 64-bit integer representing nanoseconds elapsed since the **UNIX Epoch** (`1970-01-01 00:00:00 UTC`).

### Types Breakdown:
1. **`pd.Timestamp`**: A single point in time (the Pandas equivalent of Python's `datetime.datetime`, but nanosecond-precise).
2. **`pd.DatetimeIndex`**: An immutable, vectorized index of `Timestamp` objects providing high-speed slicing and frequency awareness.
3. **`np.datetime64[ns]`**: The underlying primitive NumPy scalar/array data type.
4. **`date` vs `datetime`**: A `date` contains year, month, day; a `datetime` additionally tracks hours, minutes, seconds, milliseconds, and microseconds.
5. **`string` vs `datetime`**: Strings (`object` or `string` dtype) have lexicographical ordering (`"2026-02-01" > "2026-01-15"`, but `"15/01/2026"` will sort alphabetically before `"02/02/2026"`, destroying chronological ordering). Converting to `datetime64` restores true chronological ordering and enables vectorized `.dt` arithmetic.

Let's verify these fundamental representations in code."""))

    cells.append(('code', """import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 1. Scalar Timestamp creation
ts = pd.to_datetime("2026-01-15 08:30:00")
print(f"Scalar Timestamp: {ts} | Type: {type(ts)}")
print(f"Underlying NumPy value (ns): {ts.value} | As datetime64: {ts.to_datetime64()}")

# 2. Sequence conversion into DatetimeIndex
dates_list = ["2026-01-01", "2026-01-15", "2026-02-01", "2026-03-01"]
dt_index = pd.to_datetime(dates_list)
print(f"\\nDatetimeIndex: {dt_index}")
print(f"Index dtype: {dt_index.dtype} | Resolution: {dt_index.resolution}")

# 3. String comparison trap vs Datetime comparison
str_dates = pd.Series(["15-01-2026", "02-02-2026", "01-01-2026"])
dt_dates = pd.to_datetime(str_dates, format="%d-%m-%Y")

comp_df = pd.DataFrame({
    "Raw_String": str_dates,
    "String_Sort": str_dates.sort_values().values,
    "Datetime_Sort": dt_dates.sort_values().dt.strftime("%d-%m-%Y").values
})
display(comp_df)"""))

    # Section 5: Parsing DateTime Data
    cells.append(('markdown', """---

## 🛠️ 5. Parsing DateTime Data: Robust Ingestion & Error Strategies

### Concept & Production Reality
Real-world enterprise data feeds rarely supply clean ISO-8601 strings (`YYYY-MM-DD`). In production data lakes, logs, and ERP exports, you will encounter:
* Mixed European (`DD/MM/YYYY`) and American (`MM/DD/YYYY`) formats.
* Written month names (`"January 15, 2026"`).
* Deliberately corrupted strings (`"invalid date"`, `"N/A"`, `"9999-99-99"`).
* Null values (`None`, `np.nan`).

### The `pd.to_datetime()` Error Modes:
* **`errors='raise'`** (Default): Immediately crashes with `ParserError` or `ValueError` upon encountering the first corrupt string. Use when data contract violations must halt the ingestion pipeline.
* **`errors='coerce'`**: Converts valid date strings to `Timestamp` and silently turns all corrupt, unparseable strings into `pd.NaT` (*Not-a-Time*). This is the industry standard for messy data lake ingestion, **provided it is followed by an audit step**.
* **`errors='ignore'`**: Deprecated in recent Pandas versions. (Previously returned input unchanged).

### Crucial Parsing Parameters:
* `format`: Explicitly pass `format="%Y-%m-%d"` or `format="ISO8601"` whenever known. Providing an explicit format accelerates parsing by **5x to 20x** because Pandas bypasses heuristics.
* `dayfirst=True`: Instructs parser that `"01/02/2026"` is February 1st, not January 2nd.

Let's test robust parsing across a messy batch of inputs."""))

    cells.append(('code', """messy_date_strings = [
    "2026-01-15",
    "15/01/2026",
    "January 15, 2026",
    "2026/01/15",
    "invalid date",
    "missing date",
    None,
    "2026-02-30",  # February 30th does not exist!
    "2026-11-28 14:45:00"
]

raw_df = pd.DataFrame({"raw_record": messy_date_strings})

# Demonstration: Coercing corrupt dates into NaT
parsed_dates = pd.to_datetime(raw_df["raw_record"], errors="coerce", format="mixed")
raw_df["parsed_datetime"] = parsed_dates
raw_df["is_nat"] = raw_df["parsed_datetime"].isna()
raw_df["detected_type"] = raw_df["parsed_datetime"].apply(lambda x: type(x).__name__)

display(raw_df)"""))

    # Section 6: DateTime Validation Workflow
    cells.append(('markdown', """---

## 🔍 6. DateTime Validation Workflow: From Raw Strings to Certified Truth

### Concept & Production Reality
Never execute `errors="coerce"` without immediately inspecting and recording what was coerced. If 15% of your sales records silently become `NaT`, your revenue aggregation will silently undercount revenue by 15%, leading to catastrophic business errors.

```text
========================================================================================
                          PRODUCTION DATE VALIDATION PIPELINE
========================================================================================
  [Raw Strings]
        │
        ▼
  [Parse with errors='coerce']
        │
        ▼
  [Split into Valid vs NaT]
        ├───► If NaT Count == 0 ──► Emit Validation Clean Status
        │
        └───► If NaT Count > 0  ──► Quarantine Corrupt Rows
                                ──► Log Ingestion Failure Rate (%)
                                ──► Route to Exception Queue or Impute
        │
        ▼
  [Range Check: Past vs Future Reality Bounds (e.g., 2000 <= Year <= Current Year + 1)]
        │
        ▼
  [Certified Temporal Series]
========================================================================================
```

Let's implement a reusable audit gate in code."""))

    cells.append(('code', """def audit_datetime_ingestion(df: pd.DataFrame, col_name: str, min_year: int = 2020, max_year: int = 2030):
    \"\"\"
    Audits a datetime column for parsing failures, range violations, and missingness.
    Returns a clean DataFrame, quarantined rows, and a validation scorecard.
    \"\"\"
    total_records = len(df)
    parsed_col = pd.to_datetime(df[col_name], errors="coerce", format="mixed")
    
    nat_mask = parsed_col.isna()
    nat_count = nat_mask.sum()
    nat_pct = (nat_count / total_records) * 100
    
    # Boundary validation on successfully parsed dates
    valid_dates = parsed_col.dropna()
    year_violations = ((valid_dates.dt.year < min_year) | (valid_dates.dt.year > max_year))
    violation_count = year_violations.sum()
    
    clean_mask = (~nat_mask) & (~parsed_col.isin(valid_dates[year_violations]))
    
    scorecard = {
        "total_records": total_records,
        "clean_records": int(clean_mask.sum()),
        "nat_failures": int(nat_count),
        "nat_failure_pct": round(nat_pct, 2),
        "range_violations": int(violation_count),
        "validation_passed": bool(nat_count == 0 and violation_count == 0)
    }
    
    clean_df = df[clean_mask].copy()
    clean_df[col_name + "_parsed"] = parsed_col[clean_mask]
    
    quarantine_df = df[~clean_mask].copy()
    quarantine_df["failure_reason"] = np.where(
        nat_mask[~clean_mask], "Unparseable Date / NaT", "Year Out of Reasonable Range"
    )
    
    return clean_df, quarantine_df, pd.Series(scorecard)

# Run the audit on synthetic ingestion data
test_records = pd.DataFrame({
    "tx_id": [101, 102, 103, 104, 105, 106, 107],
    "raw_timestamp": [
        "2026-01-10 10:15:00",
        "2026-02-14",
        "corrupted_stream_chunk",
        "1899-12-31",  # Unrealistic legacy system glitch
        "2026-03-25 18:00:00",
        None,
        "2026-04-01"
    ]
})

clean_sub, quarantined, report = audit_datetime_ingestion(test_records, "raw_timestamp", 2020, 2030)
print("=== INGESTION AUDIT SCORECARD ===")
print(report)
print("\\n=== QUARANTINED RECORDS ===")
display(quarantined)"""))

    # Section 7: DateTime Component Extraction
    cells.append(('markdown', """---

## 📅 7. DateTime Component Extraction: The `.dt` Accessor

### Concept & Why It Matters
Once a Series is stored with dtype `datetime64[ns]`, Pandas equips it with the vectorized `.dt` accessor (analogous to `.str` for text or `.cat` for categories).
Component extraction transforms a single 1-dimensional timestamp into multidimensional calendar features that machine learning models and business dashboards require.

### Core Calendar Attributes & Methods:
* `dt.year`: Integer calendar year (e.g., `2026`).
* `dt.quarter`: Integer calendar quarter (`1, 2, 3, 4`).
* `dt.month`: Integer month (`1` to `12`).
* `dt.month_name()`: String month name (`"January"`, `"February"`, etc.).
* `dt.day`: Day of month (`1` to `31`).
* `dt.dayofweek`: Zero-indexed day of week (`0 = Monday`, `6 = Sunday`).
* `dt.day_name()`: String day name (`"Monday"`, `"Tuesday"`, etc.).
* `dt.is_month_start`: Boolean flag indicating first day of the calendar month.
* `dt.is_month_end`: Boolean flag indicating final day of the calendar month (handles 28, 29, 30, and 31 days automatically).
* `dt.is_quarter_start` / `dt.is_quarter_end`: Boolean flags for financial quarter boundaries.
* `dt.is_leap_year`: Boolean leap year indicator.
* `dt.day_of_year`: Ordinal day of the year (`1` to `365/366`).
* `dt.isocalendar().week`: ISO-8601 calendar week (`1` to `52/53`).

Let's generate a feature matrix demonstrating these components across a calendar span."""))

    cells.append(('code', """# Generate a span of dates covering end of February and start of March 2026
calendar_dates = pd.date_range(start="2026-02-26", end="2026-03-04", freq="D")
cal_df = pd.DataFrame({"date": calendar_dates})

# Extract full suite of temporal calendar features
features_df = pd.DataFrame({
    "date": cal_df["date"],
    "year": cal_df["date"].dt.year,
    "quarter": cal_df["date"].dt.quarter,
    "month": cal_df["date"].dt.month,
    "month_name": cal_df["date"].dt.month_name(),
    "day": cal_df["date"].dt.day,
    "day_of_year": cal_df["date"].dt.day_of_year,
    "iso_week": cal_df["date"].dt.isocalendar().week.astype(int),
    "weekday_num": cal_df["date"].dt.dayofweek,
    "weekday_name": cal_df["date"].dt.day_name(),
    "is_month_start": cal_df["date"].dt.is_month_start,
    "is_month_end": cal_df["date"].dt.is_month_end
})

display(features_df)"""))

    # Section 8: Weekend / Weekday Features
    cells.append(('markdown', """---

## 🏖️ 8. Weekend vs Weekday Features & Cyclical Business Dynamics

### Concept & Production Reality
Human economic activity is strongly governed by the 7-day cyclical week. Retail stores, restaurants, streaming platforms, and recreational venues experience surges on weekends. Conversely, B2B SaaS applications, logistics networks, and financial stock exchanges experience primary volume on business weekdays.

### Mental Model & The Python Weekday Convention:
Pandas adheres to the standard ISO/Python convention:
```text
  0 = Monday
  1 = Tuesday
  2 = Wednesday
  3 = Thursday
  4 = Friday
  ────────────────────────── (Business Days: dayofweek < 5)
  5 = Saturday
  6 = Sunday
  ────────────────────────── (Weekend Days: dayofweek >= 5)
```

Let's simulate a transactional sales dataset and examine the structural divergence between weekend and weekday performance."""))

    cells.append(('code', """rng = np.random.default_rng(42)

# Generate 90 days of transactions from Jan 1, 2026 to Mar 31, 2026
sim_dates = pd.date_range("2026-01-01", "2026-03-31", freq="D")
n_days = len(sim_dates)

# Weekdays have baseline sales of $5,000; Weekends have a surge of +$3,500
is_weekend_mask = sim_dates.dayofweek >= 5
base_sales = np.where(is_weekend_mask, 8500.0, 5000.0)
sales_noise = rng.normal(loc=0, scale=400, size=n_days)
actual_sales = np.round(base_sales + sales_noise, 2)

# Orders: Weekdays average 120 orders, Weekends average 210 orders
base_orders = np.where(is_weekend_mask, 210, 120)
orders = base_orders + rng.integers(-15, 16, size=n_days)

retail_daily = pd.DataFrame({
    "date": sim_dates,
    "sales": actual_sales,
    "orders": orders
})

# Feature Engineering: Weekend, Day Name, and AOV
retail_daily["day_of_week"] = retail_daily["date"].dt.dayofweek
retail_daily["day_name"] = retail_daily["date"].dt.day_name()
retail_daily["is_weekend"] = retail_daily["day_of_week"] >= 5
retail_daily["avg_order_value"] = np.round(retail_daily["sales"] / retail_daily["orders"], 2)

# Analytical aggregation: Weekend vs Weekday Performance Profile
weekend_summary = retail_daily.groupby("is_weekend").agg(
    total_sales=("sales", "sum"),
    mean_daily_sales=("sales", "mean"),
    mean_daily_orders=("orders", "mean"),
    mean_aov=("avg_order_value", "mean")
).rename(index={False: "Weekday (Mon-Fri)", True: "Weekend (Sat-Sun)"})

print("=== WEEKDAY VS WEEKEND STRUCTURAL PROFILES ===")
display(weekend_summary)"""))

    # Section 9: Periods
    cells.append(('markdown', """---

## ⏳ 9. Periods: Points in Time vs Intervals of Time

### Concept & Why It Matters
* A **`pd.Timestamp`** represents an instantaneous point in time (e.g., `2026-01-15 14:30:00.000000`).
* A **`pd.Period`** represents an entire span or interval of time (e.g., the whole month of `January 2026`, or `Q1 2026`, or the fiscal year `2026`).

### When to Use `Period` Over `Timestamp`:
1. **Financial Reporting & Billing**: Subscription software charges on a monthly cycle; reporting quarterly revenue (`2026Q1`) requires grouping all events within that interval regardless of exact timestamp.
2. **Cohort Analysis**: Grouping users by their registration cohort (e.g. `2026-01`) is cleaner with `Period("2026-01", freq="M")`.
3. **Calendar Arithmetic**: Adding `1` to `Period("2026-01", freq="M")` cleanly yields `Period("2026-02", freq="M")` without worrying about days in month (28 vs 30 vs 31).

### Conversion:
* `ts_series.dt.to_period(freq)`: Converts Timestamps into Period objects.
* `period_series.dt.to_timestamp(how='start' | 'end')`: Converts Periods back into exact boundary Timestamps.

Let's demonstrate Period creation, arithmetic, and cohort assignment."""))

    cells.append(('code', """ts_samples = pd.Series(pd.to_datetime(["2026-01-15", "2026-02-28", "2026-05-10", "2026-11-20"]))

period_df = pd.DataFrame({"timestamp": ts_samples})

# Convert to monthly, quarterly, and annual periods
period_df["month_period"] = period_df["timestamp"].dt.to_period("M")
period_df["quarter_period"] = period_df["timestamp"].dt.to_period("Q")
period_df["year_period"] = period_df["timestamp"].dt.to_period("Y")

# Demonstrate period arithmetic: Shift 2 months into future
period_df["plus_2_months"] = period_df["month_period"] + 2

# Demonstrate converting period back to boundary timestamps (start vs end of period)
period_df["period_start_ts"] = period_df["month_period"].dt.to_timestamp(how="start")
period_df["period_end_ts"] = period_df["month_period"].dt.to_timestamp(how="end")

print("=== PERIOD CONVERSIONS AND BOUNDARY RECONSTRUCTION ===")
display(period_df)"""))

    return cells
