"""
part07_case_studies_retail_web_iot.py - Week 6 Day 42
Sections 58-62: Three Major Industrial Case Studies:
1. Section 58-59: Enterprise Retail Case Study (100,000+ Transactions & 25-Step Analytical Pipeline)
2. Section 60: Executive Business Dashboard Dataset
3. Section 61: E-Commerce Web Traffic Case Study (Hourly Telemetry)
4. Section 62: Industrial IoT Telemetry Case Study (Multi-Machine Predictive Maintenance Stream)
"""

def get_cells():
    cells = []

    # Section 58: Retail Dataset Generation (100,000 Rows)
    cells.append(('markdown', """---

## 🛒 58. Enterprise Retail Case Study: 100,000+ Transaction Stream

### Production Scenario & Schema Architecture
To mirror enterprise data lake scale, we simulate a multi-year retail transactions dataset of **105,000 records** spanning 2024-01-01 to 2026-12-31 across 4 geographic regions, 20 store locations, 5,000 distinct customers, and 5 merchandise categories.

```text
========================================================================================
                          RETAIL TRANSACTIONS SCHEMA
========================================================================================
  Column Name          Type        Description
  ─────────────────────────────────────────────────────────────────────────────
  transaction_id       int64       Unique surrogate transaction identifier
  timestamp            datetime64  Exact timestamp of the purchase
  customer_id          object      Customer identifier (CUST_0001 to CUST_5000)
  store_id             object      Store identifier (STORE_01 to STORE_20)
  region               category    Geographic sales territory (North, South, East, West)
  product_id           object      Product SKU identifier
  category             category    Merchandise class (Electronics, Apparel, Home, etc.)
  quantity             int32       Units purchased (1 to 10)
  unit_price           float64     Base price per unit ($10 to $500)
  discount             float64     Promotional discount percentage (0% to 30%)
  payment_method       category    Payment channel (Credit Card, Debit, Apple Pay, Cash)
  revenue              float64     Gross total: quantity * unit_price
  discount_amount      float64     Discount value: revenue * discount
  net_revenue          float64     Net booked revenue: revenue - discount_amount
========================================================================================
```

Let's generate this high-volume transaction dataset efficiently using vectorized NumPy routines."""))

    cells.append(('code', """rng_ret = np.random.default_rng(42)
N_RECORDS = 105000

# 1. Generate realistic timestamps over 3 full calendar years (2024 to 2026)
start_sec = int(pd.Timestamp("2024-01-01 08:00:00").timestamp())
end_sec = int(pd.Timestamp("2026-12-31 22:00:00").timestamp())
random_seconds = rng_ret.integers(start_sec, end_sec, size=N_RECORDS)
timestamps = pd.to_datetime(random_seconds, unit="s")

# 2. Categorical dimensions
regions_list = np.array(["North", "South", "East", "West"])
categories_list = np.array(["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports"])
payment_methods = np.array(["Credit Card", "Apple Pay", "Debit Card", "Cash"])

region_choices = rng_ret.choice(regions_list, size=N_RECORDS, p=[0.30, 0.25, 0.25, 0.20])
category_choices = rng_ret.choice(categories_list, size=N_RECORDS, p=[0.35, 0.25, 0.15, 0.15, 0.10])
pay_choices = rng_ret.choice(payment_methods, size=N_RECORDS, p=[0.50, 0.25, 0.15, 0.10])

# Stores mapped to regions
store_ids = np.array([f"STORE_{rng_ret.integers(1, 21):02d}" for _ in range(N_RECORDS)])
cust_ids = np.array([f"CUST_{rng_ret.integers(1, 5001):04d}" for _ in range(N_RECORDS)])
prod_ids = np.array([f"SKU_{rng_ret.integers(1, 501):03d}" for _ in range(N_RECORDS)])

# Quantities and Prices conditioned on category
base_prices = {"Electronics": 250.0, "Apparel": 55.0, "Home & Kitchen": 85.0, "Beauty": 35.0, "Sports": 70.0}
price_means = np.array([base_prices[cat] for cat in category_choices])
unit_prices = np.round(np.clip(rng_ret.normal(price_means, price_means * 0.25), 5.0, 1500.0), 2)
quantities = rng_ret.integers(1, 6, size=N_RECORDS)
discounts = np.round(rng_ret.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30], size=N_RECORDS, p=[0.5, 0.15, 0.15, 0.10, 0.05, 0.05]), 2)

# Vectorized financial calculations
gross_rev = np.round(quantities * unit_prices, 2)
disc_amt = np.round(gross_rev * discounts, 2)
net_rev = np.round(gross_rev - disc_amt, 2)

retail_raw = pd.DataFrame({
    "transaction_id": np.arange(1000001, 1000001 + N_RECORDS),
    "timestamp": timestamps,
    "customer_id": cust_ids,
    "store_id": store_ids,
    "region": pd.Categorical(region_choices),
    "product_id": prod_ids,
    "category": pd.Categorical(category_choices),
    "quantity": quantities.astype(np.int32),
    "unit_price": unit_prices,
    "discount": discounts,
    "payment_method": pd.Categorical(pay_choices),
    "revenue": gross_rev,
    "discount_amount": disc_amt,
    "net_revenue": net_rev
})

print(f"Generated {len(retail_raw):,} retail transactions.")
print(f"Memory Footprint : {retail_raw.memory_usage(deep=True).sum() / (1024*1024):.2f} MB")
display(retail_raw.head(4))"""))

    # Section 59: Complete 25-Step Retail Analysis
    cells.append(('markdown', """---

## 🔬 59. Complete Retail Time-Series Analysis: The 25-Step Production Pipeline

We now execute the comprehensive 25-step production analytical workflow across the 105,000 transactions:

```text
========================================================================================
                          THE 25-STEP PRODUCTION PIPELINE
========================================================================================
  [1] Datetime Parsing             [10] Regional Temporal Dynamics   [19] Cumulative Total
  [2] Quality Ingestion Audit      [11] Rolling 7-Day Net Revenue    [20] Month-over-Month
  [3] Calendar Feature Extraction  [12] Rolling 30-Day Net Revenue   [21] Year-over-Year
  [4] DatetimeIndex Establishment  [13] Rolling Volatility (7D std)  [22] Customer Recency
  [5] Daily Aggregation            [14] Expanding Lifetime Baseline  [23] Inter-Purchase Time
  [6] Weekly Resampling            [15] Exponential Smoothing (EMA)  [24] Volatility Outliers
  [7] Monthly Aggregation          [16] Daily Autoregressive Lag 1   [25] ML-Ready Feature Set
  [8] Weekday Performance Profile  [17] Weekly Seasonal Lag 7
  [9] Weekend Surge Analysis       [18] Day-over-Day Growth %
========================================================================================
```

Let's execute all 25 steps systematically."""))

    cells.append(('code', """# Step 1: Ensure parsing to datetime64[ns]
retail_df = retail_raw.copy()
retail_df["timestamp"] = pd.to_datetime(retail_df["timestamp"])

# Step 2: Validate zero null timestamps and sort chronologically
assert retail_df["timestamp"].isna().sum() == 0, "No NaT timestamps allowed"
retail_df = retail_df.sort_values("timestamp").reset_index(drop=True)

# Step 3: Date feature extraction
retail_df["date"] = retail_df["timestamp"].dt.date
retail_df["year"] = retail_df["timestamp"].dt.year
retail_df["month"] = retail_df["timestamp"].dt.month
retail_df["day_name"] = retail_df["timestamp"].dt.day_name()
retail_df["day_of_week"] = retail_df["timestamp"].dt.dayofweek
retail_df["is_weekend"] = retail_df["day_of_week"] >= 5

# Step 4: Promote timestamp to DatetimeIndex
retail_ts = retail_df.set_index("timestamp")

# Step 5: Daily Aggregation
daily_retail_metrics = retail_ts.resample("D").agg(
    daily_gross_rev=("revenue", "sum"),
    daily_net_rev=("net_revenue", "sum"),
    total_orders=("transaction_id", "count"),
    units_sold=("quantity", "sum")
)
daily_retail_metrics["aov"] = np.round(daily_retail_metrics["daily_net_rev"] / daily_retail_metrics["total_orders"], 2)

# Step 6: Weekly Resampling
weekly_retail_metrics = retail_ts.resample("W").agg(
    weekly_net_rev=("net_revenue", "sum"),
    weekly_orders=("transaction_id", "count")
)

# Step 7: Monthly Aggregation
monthly_retail_metrics = retail_ts.resample("ME").agg(
    monthly_net_rev=("net_revenue", "sum"),
    monthly_orders=("transaction_id", "count")
)

# Steps 8 & 9: Weekday vs Weekend Profile
weekday_profile = daily_retail_metrics.groupby(daily_retail_metrics.index.day_name()).agg(
    mean_net_rev=("daily_net_rev", "mean"),
    mean_orders=("total_orders", "mean")
).round(2)

# Step 10: Regional Temporal Aggregation
regional_monthly_rev = retail_df.groupby(["region", pd.Grouper(key="timestamp", freq="ME")])["net_revenue"].sum().unstack(level=0)

# Steps 11 & 12: Rolling 7-day and 30-day net revenue
daily_retail_metrics["rolling_7d_rev"] = np.round(daily_retail_metrics["daily_net_rev"].rolling(7, min_periods=1).mean(), 2)
daily_retail_metrics["rolling_30d_rev"] = np.round(daily_retail_metrics["daily_net_rev"].rolling(30, min_periods=1).mean(), 2)

# Step 13: Rolling 7-day Volatility (std)
daily_retail_metrics["rolling_7d_std"] = np.round(daily_retail_metrics["daily_net_rev"].rolling(7, min_periods=1).std(), 2)

# Step 14: Expanding lifetime baseline
daily_retail_metrics["expanding_avg_rev"] = np.round(daily_retail_metrics["daily_net_rev"].expanding().mean(), 2)

# Step 15: Exponential Moving Average (span=7)
daily_retail_metrics["ewm_span7_rev"] = np.round(daily_retail_metrics["daily_net_rev"].ewm(span=7, adjust=False).mean(), 2)

# Steps 16 & 17: Daily Lag (t-1) and Weekly Lag (t-7)
daily_retail_metrics["lag_1_rev"] = daily_retail_metrics["daily_net_rev"].shift(1)
daily_retail_metrics["lag_7_rev"] = daily_retail_metrics["daily_net_rev"].shift(7)

# Step 18: Day-over-Day Growth %
daily_retail_metrics["dod_growth_pct"] = np.round(
    ((daily_retail_metrics["daily_net_rev"] - daily_retail_metrics["lag_1_rev"]) / daily_retail_metrics["lag_1_rev"]) * 100, 2
)

# Step 19: Cumulative Revenue
daily_retail_metrics["cumulative_net_rev"] = daily_retail_metrics["daily_net_rev"].cumsum().round(2)

# Step 20: Month-over-Month Growth %
monthly_retail_metrics["prev_month_rev"] = monthly_retail_metrics["monthly_net_rev"].shift(1)
monthly_retail_metrics["mom_growth_pct"] = np.round(
    ((monthly_retail_metrics["monthly_net_rev"] - monthly_retail_metrics["prev_month_rev"]) / monthly_retail_metrics["prev_month_rev"]) * 100, 2
)

# Step 21: Year-over-Year Growth % (12-period lag)
monthly_retail_metrics["same_month_prev_year"] = monthly_retail_metrics["monthly_net_rev"].shift(12)
monthly_retail_metrics["yoy_growth_pct"] = np.round(
    ((monthly_retail_metrics["monthly_net_rev"] - monthly_retail_metrics["same_month_prev_year"]) / monthly_retail_metrics["same_month_prev_year"]) * 100, 2
)

# Step 22: Customer Recency
end_snapshot = retail_df["timestamp"].max()
customer_kpis = retail_df.groupby("customer_id").agg(
    last_tx=("timestamp", "max"),
    total_tx=("transaction_id", "count"),
    total_spend=("net_revenue", "sum")
)
customer_kpis["recency_days"] = (end_snapshot - customer_kpis["last_tx"]).dt.days

# Step 23: Time Between Customer Purchases
retail_df["days_between_purchases"] = retail_df.groupby("customer_id")["timestamp"].diff().dt.total_seconds() / 86400.0

# Step 24: Anomaly Detection via Volatility Bounds
upper_band = daily_retail_metrics["rolling_7d_rev"] + 2.5 * daily_retail_metrics["rolling_7d_std"]
daily_retail_metrics["is_revenue_outlier"] = daily_retail_metrics["daily_net_rev"] > upper_band

# Step 25: ML-Ready Feature Selection
ml_ready_retail = daily_retail_metrics[[
    "daily_net_rev", "total_orders", "aov", 
    "rolling_7d_rev", "rolling_30d_rev", "rolling_7d_std", 
    "lag_1_rev", "lag_7_rev", "dod_growth_pct"
]].dropna().copy()

print("=== 25-STEP RETAIL PIPELINE COMPLETED SUCCESSFULLY ===")
print(f"Total Transactions Processed : {len(retail_df):,}")
print(f"Total Gross Revenue Booked   : ${retail_df['revenue'].sum():,.2f}")
print(f"Total Net Revenue Booked     : ${retail_df['net_revenue'].sum():,.2f}")
print(f"Daily Aggregated Grain       : {len(daily_retail_metrics)} days")
print(f"Monthly Aggregated Grain     : {len(monthly_retail_metrics)} months")
display(daily_retail_metrics.iloc[10:16][["daily_net_rev", "rolling_7d_rev", "lag_1_rev", "dod_growth_pct", "is_revenue_outlier"]])"""))

    # Section 60: Business Dashboard Dataset
    cells.append(('markdown', """---

## 📊 60. Executive Business Dashboard Dataset

### Concept & Production Delivery
Business Intelligence (BI) dashboards (Tableau, PowerBI, Looker, Streamlit) require pre-aggregated, denormalized summary tables with trailing moving metrics and growth rates baked into each daily record.
Here is the clean executive dashboard dataset."""))

    cells.append(('code', """dashboard_table = daily_retail_metrics[[
    "daily_net_rev",
    "total_orders",
    "aov",
    "rolling_7d_rev",
    "rolling_30d_rev",
    "rolling_7d_std",
    "cumulative_net_rev",
    "dod_growth_pct"
]].copy().reset_index()

dashboard_table.rename(columns={
    "timestamp": "date",
    "daily_net_rev": "daily_revenue",
    "total_orders": "daily_orders",
    "avg_order_value": "avg_order_value",
    "rolling_7d_rev": "rolling_7d_revenue",
    "rolling_30d_rev": "rolling_30d_revenue",
    "cumulative_net_rev": "cumulative_revenue",
    "dod_growth_pct": "daily_growth_pct"
}, inplace=True)

# Calculate weekly growth on daily table (7-day relative rate)
dashboard_table["weekly_growth_pct"] = np.round(
    dashboard_table["daily_revenue"].pct_change(7) * 100, 2
)

print("=== EXECUTIVE BUSINESS DASHBOARD DATASET (PREVIEW) ===")
display(dashboard_table.tail(6))"""))

    # Section 61: Second Case Study - Website Traffic
    cells.append(('markdown', """---

## 🌐 61. Second Case Study: E-Commerce Hourly Web Traffic & Conversion

### Scenario & Schema Architecture
Analyzing server request logs, user acquisition channels, device categories, and real-time conversion rates across 2,160 consecutive hours (90 days).

```text
========================================================================================
                          WEB TRAFFIC TELEMETRY SCHEMA
========================================================================================
  Column Name      Type        Description
  ─────────────────────────────────────────────────────────────────────────────
  timestamp        datetime64  Hourly timestamp [2026-04-01 00:00 to 2026-06-29 23:00]
  source           category    Acquisition channel (Organic Search, Paid Ads, Social, Direct)
  device           category    User client device (Mobile, Desktop, Tablet)
  country          category    Visitor location (US, UK, Germany, Canada)
  sessions         int32       Total web sessions initiated during the hour
  users            int32       Unique visitors active
  conversions      int32       Total checkout completions
  revenue          float64     Total booked e-commerce revenue
========================================================================================
```

Let's simulate and analyze this hourly digital traffic stream."""))

    cells.append(('code', """rng_web = np.random.default_rng(555)

web_dates = pd.date_range("2026-04-01 00:00", periods=2160, freq="h")
sources = ["Organic Search", "Paid Ads", "Social", "Direct"]
devices = ["Mobile", "Desktop", "Tablet"]
countries = ["US", "UK", "Germany", "Canada"]

# Hourly sessions following diurnal rhythm
hour_arr = web_dates.hour.values
diurnal_factor = 1.0 + 0.6 * np.sin((hour_arr - 6) / 24 * 2 * np.pi)

base_sessions = (rng_web.poisson(lam=1200, size=len(web_dates)) * diurnal_factor).astype(int)
base_users = (base_sessions * rng_web.uniform(0.78, 0.88, len(web_dates))).astype(int)
conv_rate = rng_web.uniform(0.018, 0.042, len(web_dates))
conversions = np.round(base_sessions * conv_rate).astype(int)
rev = np.round(conversions * rng_web.normal(68.0, 10.0, len(web_dates)), 2)

web_traffic_df = pd.DataFrame({
    "sessions": base_sessions,
    "users": base_users,
    "conversions": conversions,
    "revenue": rev,
    "source": rng_web.choice(sources, size=len(web_dates)),
    "device": rng_web.choice(devices, size=len(web_dates), p=[0.55, 0.35, 0.10]),
    "country": rng_web.choice(countries, size=len(web_dates), p=[0.50, 0.20, 0.15, 0.15])
}, index=web_dates)
web_traffic_df.index.name = "timestamp"

# Resample to Daily Performance Grain
daily_web = web_traffic_df.resample("D").agg(
    daily_sessions=("sessions", "sum"),
    daily_users=("users", "sum"),
    daily_conversions=("conversions", "sum"),
    daily_revenue=("revenue", "sum")
)
daily_web["conversion_rate_pct"] = np.round((daily_web["daily_conversions"] / daily_web["daily_sessions"]) * 100, 2)
daily_web["rolling_7d_traffic"] = daily_web["daily_sessions"].rolling(7, min_periods=1).mean().round(1)
daily_web["traffic_lag_1d"] = daily_web["daily_sessions"].shift(1)

print("=== WEB TRAFFIC DAILY AGGREGATION & ROLLING VELOCITY ===")
display(daily_web.head(6))"""))

    # Section 62: Third Mini Case Study - Sensor Data
    cells.append(('markdown', """---

## 🏭 62. Third Case Study: Industrial IoT Sensor Telemetry Stream

### Industrial Scenario & Predictive Maintenance
High-precision manufacturing machinery emits high-frequency telemetry.
Predicting hardware failure requires monitoring rolling temperature mean, rolling vibration variance, and threshold alerts across multiple machine units.

```text
========================================================================================
                          IOT SENSOR SCHEMA
========================================================================================
  Column Name      Type        Description
  ─────────────────────────────────────────────────────────────────────────────
  timestamp        datetime64  15-minute sensor ping frequency
  machine_id       category    Equipment unit (MACH_A, MACH_B, MACH_C)
  temperature      float64     Internal motor core temperature (°C)
  pressure         float64     Hydraulic line pressure (PSI)
  vibration        float64     Tri-axial vibration velocity (mm/s)
========================================================================================
```

Let's simulate and analyze the sensor telemetry stream."""))

    cells.append(('code', """rng_iot = np.random.default_rng(333)

# 14 days of 15-minute intervals = 1,344 readings per machine
iot_index = pd.date_range("2026-05-01 00:00", periods=1344, freq="15min")
machines = ["MACH_A", "MACH_B", "MACH_C"]

iot_records = []
for m in machines:
    temp_base = 72.0 if m != "MACH_B" else 84.0  # Machine B runs hotter
    temp = np.round(rng_iot.normal(temp_base, 3.5, len(iot_index)), 2)
    # Inject overheating episode in Machine B near end of period
    if m == "MACH_B":
        temp[-80:] += np.linspace(5, 25, 80)
    pressure = np.round(rng_iot.normal(120.0, 8.0, len(iot_index)), 2)
    vibration = np.round(rng_iot.exponential(scale=1.5, size=len(iot_index)), 2)
    
    for t_stamp, t_val, p_val, v_val in zip(iot_index, temp, pressure, vibration):
        iot_records.append({
            "timestamp": t_stamp,
            "machine_id": m,
            "temperature": t_val,
            "pressure": p_val,
            "vibration": v_val
        })

iot_df = pd.DataFrame(iot_records).set_index("timestamp")

# Downsample to Hourly Machine Health Grain
hourly_iot = iot_df.groupby("machine_id").resample("h").agg(
    temp_mean=("temperature", "mean"),
    temp_max=("temperature", "max"),
    vibration_mean=("vibration", "mean"),
    vibration_max=("vibration", "max"),
    pressure_mean=("pressure", "mean")
).round(2).reset_index()

# Multi-Entity Rolling Statistics: 6-hour moving average and volatility per machine
hourly_iot["rolling_6h_temp_mean"] = (
    hourly_iot.groupby("machine_id")["temp_mean"]
    .transform(lambda s: s.rolling(6, min_periods=1).mean().round(2))
)
hourly_iot["rolling_6h_temp_std"] = (
    hourly_iot.groupby("machine_id")["temp_mean"]
    .transform(lambda s: s.rolling(6, min_periods=1).std().round(2))
)

# Critical Thermal Threshold Flag (> 95°C)
hourly_iot["thermal_alarm_flag"] = hourly_iot["temp_max"] > 95.0

print(f"Total Raw 15-Minute Sensor Readings : {len(iot_df):,}")
print(f"Hourly Downsampled Telemetry Rows   : {len(hourly_iot):,}")
print(f"Total Thermal Alarms Triggered      : {hourly_iot['thermal_alarm_flag'].sum()}")
print("\\nThermal Alarm Sample (Machine B Degradation):")
display(hourly_iot[hourly_iot["thermal_alarm_flag"]].head(5))"""))

    return cells
