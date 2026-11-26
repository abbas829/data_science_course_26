"""
part03_resampling_aggregation_grouper.py - Week 6 Day 42
Sections 16-24: Resampling Foundations, Daily to Weekly, Daily to Monthly,
Multi-Metric Resampling & Column Flattening, Hourly to Daily Aggregation,
Business-Day Analysis & Non-Missing Weekends, Resampling with Groups,
Resampling vs GroupBy Decision Architecture, and pd.Grouper.
"""

def get_cells():
    cells = []

    # Section 16: Resampling Foundations
    cells.append(('markdown', """---

## 🔄 16. Resampling Foundations: Changing Temporal Granularity

### Concept & Why It Matters
**Resampling** is the time-series equivalent of GroupBy, specifically engineered for dates and timestamps.
* **Downsampling**: Reducing frequency from fine granularity to coarse granularity (e.g., aggregating 1-second ticks into 1-minute candles, or hourly telemetry into daily summaries). Downsampling **always requires an aggregation function** (`sum`, `mean`, `max`, `std`).
* **Upsampling**: Increasing frequency from coarse granularity to fine granularity (e.g., converting monthly economic GDP figures into daily estimates). Upsampling creates empty bins that require interpolation or filling (`ffill`, `bfill`, `interpolate`).

```text
========================================================================================
                          DOWNSAMPLING VS UPSAMPLING
========================================================================================
  DOWNSAMPLING (Aggregation):
  Hourly Records (t00, t01, ..., t23) ──► [.resample('D').sum()] ──► 1 Daily Record
  High Frequency ───────────────────────────────────────────────► Low Frequency

  UPSAMPLING (Interpolation / Expansion):
  Daily Record (Jan 1)                ──► [.resample('h').ffill()] ──► 24 Hourly Records
  Low Frequency  ───────────────────────────────────────────────► High Frequency
========================================================================================
```

### Basic Syntax:
```python
# Downsample DataFrame with DatetimeIndex to Month-End Sum
df.resample("ME").sum()
```

Let's build a rich transactional time series to master resampling."""))

    cells.append(('code', """rng = np.random.default_rng(2026)

# Generate 365 daily observations for 2026
daily_dates = pd.date_range("2026-01-01", "2026-12-31", freq="D")
n_records = len(daily_dates)

# Simulate seasonal sales with trend and weekday variation
day_of_year = daily_dates.day_of_year.values
trend = np.linspace(5000, 9000, n_records)
seasonality = 1500 * np.sin(2 * np.pi * day_of_year / 365.25)
day_effect = np.where(daily_dates.dayofweek >= 5, 2500, 0)
noise = rng.normal(0, 300, n_records)

sales = np.round(trend + seasonality + day_effect + noise, 2)
orders = np.round(sales / rng.uniform(35, 65, n_records)).astype(int)
profit = np.round(sales * rng.uniform(0.18, 0.28, n_records), 2)

daily_retail = pd.DataFrame({
    "sales": sales,
    "orders": orders,
    "profit": profit
}, index=daily_dates)
daily_retail.index.name = "date"

print(f"Daily retail records initialized: {len(daily_retail)} days (from {daily_retail.index.min().date()} to {daily_retail.index.max().date()})")
display(daily_retail.head(5))"""))

    # Section 17: Daily to Weekly
    cells.append(('markdown', """---

## 📊 17. Downsampling: Daily to Weekly Resampling

### Mechanics & Syntax
When resampling with `"W"` (Weekly), Pandas groups all timestamps occurring within each 7-day calendar window (ending by default on Sunday midnight) and applies the specified aggregation.

```python
weekly_sales = daily_retail["sales"].resample("W").sum()
```

### Anchoring Options:
By default, `"W"` anchors to Sunday (`W-SUN`). You can anchor to any day of the week:
* `W-MON`: Week ending Monday
* `W-FRI`: Week ending Friday (common in financial markets)

Let's execute daily-to-weekly downsampling and inspect the output."""))

    cells.append(('code', """# Resample daily sales to weekly total sales (Sunday end)
weekly_sales = daily_retail["sales"].resample("W").sum()
weekly_orders = daily_retail["orders"].resample("W").sum()

weekly_df = pd.DataFrame({
    "weekly_sales": weekly_sales,
    "weekly_orders": weekly_orders,
    "weekly_aov": np.round(weekly_sales / weekly_orders, 2)
})

print("=== WEEKLY RESAMPLED SALES (FIRST 6 WEEKS) ===")
print(f"Original Daily Rows : {len(daily_retail)}")
print(f"Resampled Weekly Rows: {len(weekly_df)}")
display(weekly_df.head(6))"""))

    # Section 18: Daily to Monthly
    cells.append(('markdown', """---

## 🗓️ 18. Downsampling: Daily to Monthly Resampling

### Mechanics & Syntax
Monthly resampling aggregates all days belonging to each calendar month.
In modern Pandas, **`ME`** (Month End) or **`MS`** (Month Start) should be used:
* `df.resample("ME").sum()`: Timestamp label placed on the last calendar day of each month (`2026-01-31`, `2026-02-28`, `2026-03-31`).
* `df.resample("MS").sum()`: Timestamp label placed on the first day of each month (`2026-01-01`, `2026-02-01`).

Let's compute multiple monthly statistics simultaneously."""))

    cells.append(('code', """# Resample sales into monthly summary metrics
monthly_sales = daily_retail["sales"].resample("ME").agg(
    total_sales="sum",
    mean_daily_sales="mean",
    max_daily_sales="max",
    min_daily_sales="min",
    active_days="count"
).round(2)

print("=== MONTHLY SALES SUMMARY (2026) ===")
display(monthly_sales)"""))

    # Section 19: Multi-Metric Resampling & Column Flattening
    cells.append(('markdown', """---

## 🧱 19. Multi-Metric Resampling & Clean MultiIndex Column Flattening

### Concept & Connection to Day 41
When multiple columns are resampled with a dictionary of multiple aggregation functions, Pandas returns a **MultiIndex column hierarchy** (e.g., `('sales', 'sum')`, `('sales', 'mean')`, `('orders', 'sum')`).
As mastered on Day 41, hierarchical column tuples should be flattened in production pipelines to maintain clean downstream schema compatibility.

```python
# Resample dictionary
resampled = df.resample("ME").agg({
    "sales": ["sum", "mean"],
    "orders": "sum",
    "profit": ["sum", "mean"]
})

# Flatten columns safely
resampled.columns = [f"{col}_{agg}" for col, agg in resampled.columns]
```

Let's demonstrate this full end-to-end transformation."""))

    cells.append(('code', """# Multi-column, multi-metric resampling
monthly_multi = daily_retail.resample("ME").agg({
    "sales": ["sum", "mean"],
    "orders": "sum",
    "profit": ["sum", "mean"]
})

print("MultiIndex Column Output Before Flattening:")
print(monthly_multi.columns)

# Flatten columns using list comprehension (Day 41 Best Practice)
monthly_clean = monthly_multi.copy()
monthly_clean.columns = [f"{col}_{agg}" for col, agg in monthly_clean.columns]
monthly_clean["profit_margin_pct"] = np.round((monthly_clean["profit_sum"] / monthly_clean["sales_sum"]) * 100, 2)

print("\\n=== CLEAN FLATTENED MONTHLY DATASET ===")
display(monthly_clean.head(6))"""))

    # Section 20: Hourly to Daily
    cells.append(('markdown', """---

## ⏰ 20. High-Frequency Downsampling: Hourly to Daily Aggregation

### Production Scenario
E-commerce web servers, payment gateways, and POS checkouts log transactions in real-time or hourly intervals.
To build daily dashboards or financial reporting ledgers, these high-frequency event streams must be resampled down to the daily grain (`freq='D'`).

Let's generate 720 hours (30 days of hourly transactions) and resample to daily KPIs."""))

    cells.append(('code', """rng = np.random.default_rng(999)

# 30 days of hourly timestamps = 720 hours
hourly_index = pd.date_range("2026-06-01 00:00:00", periods=720, freq="h")

# Simulate diurnal (day/night) traffic cycle
hour_of_day = hourly_index.hour.values
diurnal_multiplier = np.sin((hour_of_day - 6) / 24 * 2 * np.pi)
hourly_base_tx = np.clip(50 + 40 * diurnal_multiplier + rng.normal(0, 8, 720), 5, 120).astype(int)
hourly_base_rev = np.round(hourly_base_tx * rng.uniform(40, 85, 720), 2)

hourly_df = pd.DataFrame({
    "transactions": hourly_base_tx,
    "revenue": hourly_base_rev
}, index=hourly_index)
hourly_df.index.name = "timestamp"

# Resample from Hourly to Daily Grain
daily_from_hourly = hourly_df.resample("D").agg(
    total_revenue=("revenue", "sum"),
    total_transactions=("transactions", "sum"),
    peak_hourly_revenue=("revenue", "max"),
    peak_hourly_transactions=("transactions", "max")
)
daily_from_hourly["avg_revenue_per_tx"] = np.round(
    daily_from_hourly["total_revenue"] / daily_from_hourly["total_transactions"], 2
)

print(f"Hourly Records Ingested : {len(hourly_df)}")
print(f"Daily Aggregated Records : {len(daily_from_hourly)}")
display(daily_from_hourly.head(7))"""))

    # Section 21: Business-Day Analysis
    cells.append(('markdown', """---

## 💼 21. Business-Day Analysis: Why Missing Weekends ≠ Missing Data

### Concept & Production Reality
In corporate finance, B2B SaaS, and stock market exchanges (e.g. NYSE, NASDAQ), trading and transaction systems operate exclusively on business days (**Monday through Friday**, excluding federal holidays).
If an inexperienced data analyst runs an automated missing-value check on stock data across a calendar year, they will erroneously report ~104 missing rows because Saturdays and Sundays are absent!

### Key Insight:
* In calendar datasets (retail, e-commerce, power grid): Missing dates represent genuine data dropouts or outages.
* In business-calendar datasets: Missing weekend dates are **expected structural non-operating periods**.

Let's demonstrate how to properly construct and reindex business-day data using `freq='B'`."""))

    cells.append(('code', """# Create a business-day index for Q1 2026 (Mon-Fri only)
bday_index = pd.date_range("2026-01-01", "2026-03-31", freq="B")
print(f"Total Calendar Days in Q1 2026 : {len(pd.date_range('2026-01-01', '2026-03-31', freq='D'))}")
print(f"Total Business Days in Q1 2026 : {len(bday_index)}")

# Verify zero weekend days exist in business-day index
assert (bday_index.dayofweek >= 5).sum() == 0, "No Saturdays or Sundays allowed in 'B' freq!"

b2b_sales = pd.DataFrame({
    "contract_revenue": np.round(rng.normal(45000, 6000, len(bday_index)), 2),
    "active_seats": rng.integers(120, 200, len(bday_index))
}, index=bday_index)
b2b_sales.index.name = "business_date"

print("\\nFirst 5 Business Days:")
display(b2b_sales.head(5))"""))

    # Section 22: Resampling with Groups
    cells.append(('markdown', """---

## 🌐 22. Grouped Resampling: Multi-Entity Time Aggregation

### Concept & Production Scenario
In real-world business analysis, time series rarely exist in isolation. You almost always have multiple regions, stores, customer segments, or machine IDs emitting concurrent time series.
To resample each entity's time series independently, combine `groupby()` with `.resample()`:

```python
df.groupby("region").resample("ME")["sales"].sum()
```

### Resulting Data Structure:
The result is a **MultiIndex Series/DataFrame** where:
* **Level 0**: The grouping category (e.g., `region`).
* **Level 1**: The resampled DatetimeIndex (e.g., `date` at `ME` frequency).

Let's build a multi-region retail dataset and perform grouped resampling."""))

    cells.append(('code', """# Simulate 4 regions across 180 days
regions = ["North", "South", "East", "West"]
panel_dates = pd.date_range("2026-01-01", periods=180, freq="D")

records = []
for reg in regions:
    reg_multiplier = {"North": 1.2, "South": 0.9, "East": 1.1, "West": 0.8}[reg]
    reg_sales = np.round(rng.normal(8000 * reg_multiplier, 800, len(panel_dates)), 2)
    for d, s in zip(panel_dates, reg_sales):
        records.append({"date": d, "region": reg, "sales": s})

panel_df = pd.DataFrame(records).set_index("date")

# Grouped resampling: Monthly sales by region
regional_monthly = panel_df.groupby("region").resample("ME")["sales"].agg(["sum", "mean"]).round(2)

print("=== REGIONAL MONTHLY RESAMPLED (MultiIndex Level 0: region, Level 1: date) ===")
display(regional_monthly.head(10))"""))

    # Section 23: Resampling vs GroupBy Decision Table
    cells.append(('markdown', """---

## 🧭 23. Resampling vs GroupBy: The Architectural Decision Framework

### Architectural Comparison
Choosing between `resample()`, `groupby()`, and `pd.Grouper()` is a frequent architectural decision in production pipelines:

| Requirement | Recommended Tool | Syntax Example |
| :--- | :--- | :--- |
| **Group by categorical column only** | `df.groupby()` | `df.groupby("region")["sales"].sum()` |
| **Group by calendar frequency (date is index)** | `df.resample()` | `df.resample("ME")["sales"].sum()` |
| **Group by entity + calendar frequency (date is index)** | `df.groupby().resample()` | `df.groupby("region").resample("ME")["sales"].sum()` |
| **Group by entity + calendar frequency (date is regular column)** | `df.groupby()` + `pd.Grouper()` | `df.groupby(["region", pd.Grouper(key="date", freq="ME")])["sales"].sum()` |
| **Arbitrary custom intervals (e.g., 45-min bins)** | `pd.cut()` or `resample("45min")` | `df.resample("45min")["sales"].sum()` |
| **Moving historical window (not bucketing)** | `df.rolling()` | `df["sales"].rolling(7).mean()` |"""))

    # Section 24: pd.Grouper
    cells.append(('markdown', """---

## 🎯 24. `pd.Grouper`: Frequency Grouping on Regular Columns

### Concept & Why It Matters
While `.resample()` requires the date to be the DataFrame's index, enterprise DataFrames frequently maintain a composite primary key or integer index.
**`pd.Grouper(key="col_name", freq="...")`** allows you to perform calendar frequency grouping on **any arbitrary datetime column without setting it as the index**.

```python
df.groupby(["region", pd.Grouper(key="transaction_date", freq="ME")])["sales"].sum()
```

Let's test `pd.Grouper` on a flat DataFrame."""))

    cells.append(('code', """flat_panel = panel_df.reset_index()

# Group by region and monthly date frequency directly without touching the index
grouper_result = (
    flat_panel.groupby(["region", pd.Grouper(key="date", freq="ME")])["sales"]
    .sum()
    .reset_index()
    .rename(columns={"sales": "total_monthly_sales"})
)

print("=== PD.GROUPER OUTPUT ON FLAT DATAFRAME ===")
display(grouper_result.head(8))"""))

    return cells
