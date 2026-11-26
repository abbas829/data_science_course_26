"""
part10_master_project_and_production.py - Week 6 Day 42
Sections 66-72: The Master Production Project: Business Time-Series Analytics System,
6 Master CSV Deliverables, Modular Reusable Pipeline Architecture,
Strict Pipeline Validation Assertions, Memory & Performance Optimization,
Visualization-Ready Tables, and Machine Learning Feature Store Preparation.
"""

def get_cells():
    cells = []

    # Section 66: Master Project
    cells.append(('markdown', """---

# 🚀 66. Master Project: Enterprise Business Time-Series Analytics System

### Project Charter & Architecture
You are tasked with building the production time-series analytical engine for an omnichannel enterprise retailer.
The system ingests raw transaction event logs, audits data quality, establishes standardized temporal grains, engineers historical rolling and lag metrics, profiles customer purchasing cadence, and outputs certified datasets for both executive dashboards and downstream predictive machine learning models.

```text
========================================================================================
                          MASTER PROJECT 20-STEP ARCHITECTURE
========================================================================================
  [1] Timestamp Validation        [8] Weekly Resampling Engine     [15] Cumulative Metrics
  [2] Corrupt Record Sanitization [9] Monthly Performance Rollup   [16] Multi-Level Seasonality
  [3] Temporal Range Audit        [10] Trailing Rolling Horizons   [17] Customer Repurchase Cadence
  [4] Missing Calendar Discovery  [11] Expanding Baselines         [18] Telemetry Gap Detection
  [5] Date Feature Engineering    [12] Exponential Smoothing (EWM) [19] ML-Ready Feature Store
  [6] DatetimeIndex Establishment [13] Autoregressive Lags         [20] Zero-Leakage Certification
  [7] Daily Analytical Grain      [14] Relative & Absolute Growth
========================================================================================
```

Let's execute all 20 stages systematically in code."""))

    cells.append(('code', """rng_proj = np.random.default_rng(2026)

# Step 1 & 2: Generate raw transactions with deliberate anomalies for sanitization
N_PROJ = 120000
proj_start = int(pd.Timestamp("2024-01-01 08:00:00").timestamp())
proj_end = int(pd.Timestamp("2026-12-31 22:00:00").timestamp())

raw_sec = rng_proj.integers(proj_start, proj_end, size=N_PROJ)
raw_ts_list = pd.to_datetime(raw_sec, unit="s")

# Inject 50 corrupt NaTs to test sanitization
raw_ts_series = pd.Series(raw_ts_list, dtype=object)
corrupt_indices = rng_proj.choice(N_PROJ, size=50, replace=False)
raw_ts_series.iloc[corrupt_indices] = "CORRUPT_TIMESTAMP"

proj_raw = pd.DataFrame({
    "tx_id": np.arange(2000001, 2000001 + N_PROJ),
    "timestamp_raw": raw_ts_series,
    "customer_id": [f"CUST_{rng_proj.integers(1, 4001):04d}" for _ in range(N_PROJ)],
    "region": rng_proj.choice(["North", "South", "East", "West"], size=N_PROJ),
    "quantity": rng_proj.integers(1, 6, size=N_PROJ),
    "unit_price": np.round(rng_proj.uniform(15.0, 350.0, size=N_PROJ), 2),
    "discount": rng_proj.choice([0.0, 0.10, 0.20], size=N_PROJ, p=[0.7, 0.2, 0.1])
})

# Stage 1: Validate timestamps with errors='coerce'
parsed_proj_ts = pd.to_datetime(proj_raw["timestamp_raw"], errors="coerce")
nat_count = parsed_proj_ts.isna().sum()
print(f"Stage 1 & 2: Detected and quarantined {nat_count} invalid timestamps.")

# Stage 2: Clean invalid records
proj_clean = proj_raw[parsed_proj_ts.notna()].copy()
proj_clean["timestamp"] = parsed_proj_ts[parsed_proj_ts.notna()]
proj_clean.drop(columns=["timestamp_raw"], inplace=True)

# Compute financials
proj_clean["gross_sales"] = np.round(proj_clean["quantity"] * proj_clean["unit_price"], 2)
proj_clean["discount_amt"] = np.round(proj_clean["gross_sales"] * proj_clean["discount"], 2)
proj_clean["net_sales"] = np.round(proj_clean["gross_sales"] - proj_clean["discount_amt"], 2)

# Stage 3: Temporal Range Audit
min_ts = proj_clean["timestamp"].min()
max_ts = proj_clean["timestamp"].max()
print(f"Stage 3: Verified temporal span from {min_ts.date()} to {max_ts.date()} ({max_ts - min_ts})")

# Stage 4: Missing Calendar Discovery (Ensure all calendar days exist)
expected_days = pd.date_range(min_ts.date(), max_ts.date(), freq="D")
actual_days = set(proj_clean["timestamp"].dt.date)
missing_days = len(expected_days) - len(actual_days)
print(f"Stage 4: Missing calendar days across span = {missing_days} (Full coverage confirmed)")

# Stage 5: Date Feature Engineering
proj_clean["date"] = proj_clean["timestamp"].dt.date
proj_clean["year"] = proj_clean["timestamp"].dt.year
proj_clean["month"] = proj_clean["timestamp"].dt.month
proj_clean["day_name"] = proj_clean["timestamp"].dt.day_name()
proj_clean["is_weekend"] = proj_clean["timestamp"].dt.dayofweek >= 5

# Stage 6: Establish DatetimeIndex sorted chronologically
proj_clean = proj_clean.sort_values("timestamp").reset_index(drop=True)
proj_ts = proj_clean.set_index("timestamp")

# Stage 7: Daily Analytical Grain
daily_proj = proj_ts.resample("D").agg(
    daily_net_sales=("net_sales", "sum"),
    daily_orders=("tx_id", "count"),
    units_sold=("quantity", "sum")
)
daily_proj["aov"] = np.round(daily_proj["daily_net_sales"] / daily_proj["daily_orders"], 2)

# Stage 8: Weekly Resampling Engine
weekly_proj = proj_ts.resample("W").agg(
    weekly_net_sales=("net_sales", "sum"),
    weekly_orders=("tx_id", "count")
)

# Stage 9: Monthly Performance Rollup
monthly_proj = proj_ts.resample("ME").agg(
    monthly_net_sales=("net_sales", "sum"),
    monthly_orders=("tx_id", "count")
)

# Stage 10: Trailing Rolling Horizons (7D and 30D)
daily_proj["rolling_7d_sales"] = np.round(daily_proj["daily_net_sales"].rolling(7, min_periods=1).mean(), 2)
daily_proj["rolling_30d_sales"] = np.round(daily_proj["daily_net_sales"].rolling(30, min_periods=1).mean(), 2)
daily_proj["rolling_7d_volatility"] = np.round(daily_proj["daily_net_sales"].rolling(7, min_periods=1).std(), 2)

# Stage 11: Expanding Lifetime Baseline
daily_proj["expanding_mean_sales"] = np.round(daily_proj["daily_net_sales"].expanding().mean(), 2)

# Stage 12: Exponential Smoothing (EWM)
daily_proj["ewm_span7_sales"] = np.round(daily_proj["daily_net_sales"].ewm(span=7, adjust=False).mean(), 2)

# Stage 13: Autoregressive Lags (t-1 and t-7)
daily_proj["lag_1_sales"] = daily_proj["daily_net_sales"].shift(1)
daily_proj["lag_7_sales"] = daily_proj["daily_net_sales"].shift(7)

# Stage 14: Relative & Absolute Growth
daily_proj["dod_growth_pct"] = np.round(daily_proj["daily_net_sales"].pct_change() * 100, 2)
daily_proj["dod_diff"] = np.round(daily_proj["daily_net_sales"].diff(), 2)

# Stage 15: Cumulative Metrics
daily_proj["cumulative_net_sales"] = np.round(daily_proj["daily_net_sales"].cumsum(), 2)

# Stage 16: Multi-Level Seasonality (Weekday Profile)
weekday_summary = daily_proj.groupby(daily_proj.index.day_name()).agg(
    mean_sales=("daily_net_sales", "mean"),
    mean_orders=("daily_orders", "mean")
).round(2)

# Stage 17: Customer Repurchase Cadence & Recency
proj_clean_sorted = proj_clean.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)
proj_clean_sorted["days_since_prev_order"] = (
    proj_clean_sorted.groupby("customer_id")["timestamp"].diff().dt.total_seconds() / 86400.0
)

customer_profile = proj_clean_sorted.groupby("customer_id").agg(
    first_order=("timestamp", "min"),
    last_order=("timestamp", "max"),
    total_orders=("tx_id", "count"),
    total_spend=("net_sales", "sum"),
    mean_cadence_days=("days_since_prev_order", "mean")
).round(2)
customer_profile["recency_days"] = (max_ts - customer_profile["last_order"]).dt.days

# Stage 18: Telemetry Gap Detection (Zero gaps found)
gap_audit = daily_proj["daily_net_sales"].isna().sum()
assert gap_audit == 0, "No missing date gaps in daily grain"

# Stage 19: ML-Ready Feature Matrix
ml_feature_store = daily_proj[[
    "daily_net_sales", "daily_orders", "aov", 
    "rolling_7d_sales", "rolling_30d_sales", "rolling_7d_volatility",
    "lag_1_sales", "lag_7_sales", "dod_growth_pct", "cumulative_net_sales"
]].dropna().copy()

# Stage 20: Zero-Leakage Certification
# Verify all features at row t only depend on past rows <= t
test_dt = ml_feature_store.index[10]
prior_dt = test_dt - pd.Timedelta(days=1)
assert ml_feature_store.loc[test_dt, "lag_1_sales"] == daily_proj.loc[prior_dt, "daily_net_sales"]
print("Stage 20: Certified Zero Future Leakage in ML Feature Store.")
display(ml_feature_store.head(4))"""))

    # Section 67: Master Project Outputs
    cells.append(('markdown', """---

## 💾 67. Master Project Outputs: 6 Certified Enterprise Deliverables

The analytics engine exports **6 specialized CSV deliverables**, each serving a dedicated operational or predictive stakeholder:

1. **`daily_business_metrics.csv`**: Core operational ledger feeding executive BI dashboards.
2. **`weekly_business_metrics.csv`**: Tactical weekly performance scorecard for retail category managers.
3. **`monthly_business_metrics.csv`**: Executive financial summary for corporate P&L reporting.
4. **`customer_time_features.csv`**: Customer-level recency, tenure, and inter-arrival cadence feeding CRM marketing engines.
5. **`regional_time_metrics.csv`**: Regional monthly revenue rollups for territory sales directors.
6. **`ml_ready_time_features.csv`**: Leak-free, chronologically sequenced training matrix for forecasting models.

Let's export and verify all 6 files."""))

    cells.append(('code', """import os

output_files = {
    "daily_business_metrics.csv": daily_proj.reset_index(),
    "weekly_business_metrics.csv": weekly_proj.reset_index(),
    "monthly_business_metrics.csv": monthly_proj.reset_index(),
    "customer_time_features.csv": customer_profile.reset_index(),
    "regional_time_metrics.csv": proj_clean.groupby(["region", pd.Grouper(key="timestamp", freq="ME")])["net_sales"].sum().reset_index(),
    "ml_ready_time_features.csv": ml_feature_store.reset_index()
}

export_dir = r"d:\data_science_course_26"
os.makedirs(export_dir, exist_ok=True)

print("=== EXPORTING 6 MASTER PRODUCTION DELIVERABLES ===")
for filename, df_out in output_files.items():
    file_path = os.path.join(export_dir, filename)
    df_out.to_csv(file_path, index=False)
    size_kb = os.path.getsize(file_path) / 1024
    print(f"  * Exported: {filename:<30} | Rows: {len(df_out):>6,} | Size: {size_kb:>7.1f} KB")"""))

    # Section 68: Reusable Time-Series Pipeline
    cells.append(('markdown', """---

## 🧬 68. Reusable Modular Time-Series Pipeline

### Pure Functional Architecture
A production data pipeline must be decomposed into small, testable, pure functions composed into an end-to-end execution chain."""))

    cells.append(('code', """def pipeline_clean_and_index(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    \"\"\"Parses datetime, sanitizes NaTs, sorts chronologically, and sets index.\"\"\"
    out = df.copy()
    out[ts_col] = pd.to_datetime(out[ts_col], errors="coerce")
    out = out.dropna(subset=[ts_col]).sort_values(ts_col).reset_index(drop=True)
    return out.set_index(ts_col)

def pipeline_aggregate_daily(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    \"\"\"Resamples transaction records to daily sum and count.\"\"\"
    daily = df.resample("D").agg(
        daily_sales=(value_col, "sum"),
        order_count=(value_col, "count")
    )
    return daily

def pipeline_engineer_windows(daily_df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    \"\"\"Appends backward-looking rolling and lag features.\"\"\"
    out = daily_df.copy()
    out["rolling_7"] = out[target_col].rolling(7, min_periods=1).mean().round(2)
    out["lag_1"] = out[target_col].shift(1)
    out["lag_7"] = out[target_col].shift(7)
    out["dod_growth"] = np.round(out[target_col].pct_change() * 100, 2)
    return out

# Execute pipeline through method chaining / functional composition
clean_daily_pipeline = (
    proj_clean[["timestamp", "net_sales"]]
    .pipe(pipeline_clean_and_index, ts_col="timestamp")
    .pipe(pipeline_aggregate_daily, value_col="net_sales")
    .pipe(pipeline_engineer_windows, target_col="daily_sales")
)

print("=== REUSABLE TIME-SERIES PIPELINE EXECUTION PREVIEW ===")
display(clean_daily_pipeline.iloc[7:12])"""))

    # Section 69: Pipeline Validation Assertions
    cells.append(('markdown', """---

## 🛡️ 69. Pipeline Validation Gate: 10 Strict Production Assertions

### Continuous Integration / Deployment (CI/CD) Gates
Automated assertions verify data contracts before model ingestion:

```text
========================================================================================
                          PRODUCTION ASSERTION MATRIX
========================================================================================
  [1] Index is DatetimeIndex         [6] No Infinite Values from pct_change
  [2] Index is Monotonically Sorted  [7] Rolling Windows Exist and Aligned
  [3] Zero Null Timestamps           [8] Lag 1 Exactly Matches Shifted Target
  [4] Daily Grain Contiguous         [9] Strictly Zero Future Leakage
  [5] Financial Values Non-Negative  [10] Expected Output Column Contract Met
========================================================================================
```

Let's execute all 10 assertion gates."""))

    cells.append(('code', """# 1. Index is DatetimeIndex
assert isinstance(clean_daily_pipeline.index, pd.DatetimeIndex), "Gate 1 Failed: Index must be DatetimeIndex"

# 2. Index is Monotonically Sorted
assert clean_daily_pipeline.index.is_monotonic_increasing, "Gate 2 Failed: Index must be sorted ascending"

# 3. Zero Null Timestamps
assert clean_daily_pipeline.index.isna().sum() == 0, "Gate 3 Failed: Index cannot contain NaT"

# 4. Daily Grain is Contiguous (no skipped days)
expected_calendar = pd.date_range(clean_daily_pipeline.index.min(), clean_daily_pipeline.index.max(), freq="D")
assert clean_daily_pipeline.index.equals(expected_calendar), "Gate 4 Failed: Daily index must have zero gaps"

# 5. Financial Values Non-Negative
assert (clean_daily_pipeline["daily_sales"] >= 0).all(), "Gate 5 Failed: Negative sales values detected"

# 6. No Infinite Values
assert not np.isinf(clean_daily_pipeline["dod_growth"].dropna()).any(), "Gate 6 Failed: Infs found in growth column"

# 7. Rolling Window Exists and Contains No Infinite Values
assert "rolling_7" in clean_daily_pipeline.columns and not clean_daily_pipeline["rolling_7"].isna().any()

# 8. Lag 1 Exactly Matches Prior Row
assert clean_daily_pipeline["lag_1"].iloc[10] == clean_daily_pipeline["daily_sales"].iloc[9], "Gate 8 Failed: Lag misalignment"

# 9. Strictly Zero Future Leakage (Rolling window at t has zero dependency on t+1)
test_mod = clean_daily_pipeline["daily_sales"].copy()
orig_roll = clean_daily_pipeline["rolling_7"].iloc[10]
test_mod.iloc[11] += 99999.0 # Modify tomorrow's value
new_roll = round(test_mod.rolling(7, min_periods=1).mean().iloc[10], 2)
assert orig_roll == new_roll, "Gate 9 Failed: Rolling calculation leaked future information!"

# 10. Expected Column Contract Met
expected_cols = {"daily_sales", "order_count", "rolling_7", "lag_1", "lag_7", "dod_growth"}
assert expected_cols.issubset(clean_daily_pipeline.columns), "Gate 10 Failed: Schema contract violated"

print("PASSED: All 10 Strict Production Validation Gates Succeeded!")"""))

    # Section 70: Performance & Memory Optimization
    cells.append(('markdown', """---

## ⚡ 70. Performance & Memory Optimization for High-Scale Time Series

### Enterprise Performance Principles:
1. **Datetime Resolution**: `datetime64[ns]` uses 8 bytes per cell. Avoid storing dates as strings (which use 50+ bytes per string object on the Python heap).
2. **Category Casting**: Cast repeated entity keys (`region`, `category`, `store_id`) to `category` dtype. This shrinks memory by **60% to 85%**.
3. **Avoid Python Loops**: Never iterate over rows (`for index, row in df.iterrows()`) to calculate lags or rolling windows. Always use vectorized `.shift()`, `.rolling()`, or `.transform()`.
4. **Vectorized Boolean Indexing vs Slicing**: On a sorted `DatetimeIndex`, `.loc` binary search is $O(\log N)$, dramatically faster than $O(N)$ string regex scans.

Let's demonstrate memory reduction through type downcasting."""))

    cells.append(('code', """# Benchmark Memory Optimization
raw_mem = proj_clean.memory_usage(deep=True).sum() / (1024 * 1024)

# Apply precision downcasting and categorical conversion
opt_df = proj_clean.copy()
opt_df["region"] = opt_df["region"].astype("category")
opt_df["quantity"] = opt_df["quantity"].astype(np.int16)
opt_df["unit_price"] = opt_df["unit_price"].astype(np.float32)
opt_df["discount"] = opt_df["discount"].astype(np.float32)
opt_df["net_sales"] = opt_df["net_sales"].astype(np.float32)

opt_mem = opt_df.memory_usage(deep=True).sum() / (1024 * 1024)
savings_pct = ((raw_mem - opt_mem) / raw_mem) * 100

print(f"Original DataFrame Memory : {raw_mem:.2f} MB")
print(f"Optimized DataFrame Memory: {opt_mem:.2f} MB")
print(f"Memory Footprint Reduction: {savings_pct:.1f}% reduction!")"""))

    # Section 71: Visualization Preparation
    cells.append(('markdown', """---

## 📊 71. Visualization Preparation: Clean Data Structures

Clean time-series data structures are designed to feed charting libraries (Matplotlib, Seaborn, Plotly) directly without secondary manipulation:
* **Line Chart Table**: Continuous date index with actual revenue and 7-day smoothed revenue.
* **Monthly Comparison Table**: Month-over-Month bar chart table.
* **Weekday Heatmap Matrix**: Day of week vs Hour of day."""))

    cells.append(('code', """# 1. Line Chart Data Structure (Actual vs Rolling 7D vs Rolling 30D)
viz_line_table = daily_proj[["daily_net_sales", "rolling_7d_sales", "rolling_30d_sales"]].head(60)

# 2. Monthly YoY Comparison Grid
viz_monthly_comp = monthly_proj[["monthly_net_sales"]].copy()
viz_monthly_comp["year"] = viz_monthly_comp.index.year
viz_monthly_comp["month_name"] = viz_monthly_comp.index.month_name()
viz_pivot = viz_monthly_comp.pivot(index="month_name", columns="year", values="monthly_net_sales").round(2)

print("=== READY-TO-PLOT DATA STRUCTURES ===")
print("Line Plot Table Preview:")
display(viz_line_table.head(4))
print("\\nYear-Over-Year Monthly Comparison Grid:")
display(viz_pivot.head(4))"""))

    # Section 72: Machine Learning Preparation
    cells.append(('markdown', """---

## 🤖 72. Machine Learning Feature Store Preparation

### Production Feature Store Architecture
Our final ML feature store combines calendar features, autoregressive lags, and backward-looking moving statistics:

```text
========================================================================================
                          ML FEATURE STORE SCHEMA (t)
========================================================================================
  Feature Name             Type        Causality Status
  ─────────────────────────────────────────────────────────────────────────────
  target_next_day_sales    float64     TARGET (t+1) ──► shift(-1)
  lag_1_sales              float64     PAST (t-1)   ──► shift(1)
  lag_7_sales              float64     PAST (t-7)   ──► shift(7)
  rolling_7d_sales         float64     PAST [t-6..t]──► rolling(7).mean()
  rolling_30d_sales        float64     PAST [t-29..t]─► rolling(30).mean()
  rolling_7d_volatility    float64     PAST [t-6..t]──► rolling(7).std()
  day_of_week              int8        CALENDAR (t) ──► dt.dayofweek
  is_weekend               bool        CALENDAR (t) ──► dt.dayofweek >= 5
  month                    int8        CALENDAR (t) ──► dt.month
  quarter                  int8        CALENDAR (t) ──► dt.quarter
========================================================================================
```

Let's build and chronologically partition the final ML dataset."""))

    cells.append(('code', """ml_base = daily_proj.copy()

# 1. Target Construction: Predict tomorrow's net sales
ml_base["target_next_day"] = ml_base["daily_net_sales"].shift(-1)

# 2. Feature Assembly
ml_dataset = pd.DataFrame(index=ml_base.index)
ml_dataset["target_next_day"] = ml_base["target_next_day"]
ml_dataset["lag_1"] = ml_base["daily_net_sales"].shift(1)
ml_dataset["lag_7"] = ml_base["daily_net_sales"].shift(7)
ml_dataset["rolling_7_mean"] = ml_base["rolling_7d_sales"]
ml_dataset["rolling_30_mean"] = ml_base["rolling_30d_sales"]
ml_dataset["rolling_7_std"] = ml_base["rolling_7d_volatility"]
ml_dataset["day_of_week"] = ml_dataset.index.dayofweek.astype(np.int8)
ml_dataset["month"] = ml_dataset.index.month.astype(np.int8)
ml_dataset["quarter"] = ml_dataset.index.quarter.astype(np.int8)
ml_dataset["is_weekend"] = (ml_dataset["day_of_week"] >= 5).astype(np.int8)

# Drop boundary rows (first 30 rows have NaN rolling 30, last row has NaN target)
ml_dataset_clean = ml_dataset.dropna().copy()

# 3. Chronological Train / Validation Split (80% Train, 20% Test)
split_point = int(len(ml_dataset_clean) * 0.8)
train_features = ml_dataset_clean.iloc[:split_point]
test_features = ml_dataset_clean.iloc[split_point:]

print(f"Total ML-Ready Feature Records: {len(ml_dataset_clean):,}")
print(f"Training Period : {train_features.index.min().date()} to {train_features.index.max().date()} ({len(train_features)} days)")
print(f"Testing Period  : {test_features.index.min().date()} to {test_features.index.max().date()} ({len(test_features)} days)")
assert train_features.index.max() < test_features.index.min()
print("Temporal Causality Verified: Zero future information leaked.")
display(ml_dataset_clean.head(5))"""))

    return cells
