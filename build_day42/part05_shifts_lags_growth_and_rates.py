"""
part05_shifts_lags_growth_and_rates.py - Week 6 Day 42
Sections 36-45: Lag Features (shift(1)), Lead Features (shift(-1)) & Leakage Trap,
Percentage Change (pct_change), Absolute Difference (diff), Grouped Lag Mechanics,
Grouped Rolling Windows with transform(), Cumulative Group Metrics,
Month-Over-Month (MoM) Analytics, Year-Over-Year (YoY) Analytics,
and Seasonality Detection via Pivot Tables.
"""

def get_cells():
    cells = []

    # Section 36: Lag Features
    cells.append(('markdown', """---

## ⏳ 36. Lag Features: Autoregressive Temporal Memory

### Concept & Mental Model
A **lag feature** shifts a series backward in time so that an observation at time $t$ has direct access to the value at time $t-k$.
In tabular machine learning for time series, **lag features are often the strongest predictive signals**, capturing momentum, recent level, and autoregressive memory.

```text
========================================================================================
                          LAG MECHANICS: shift(k)
========================================================================================
  Date         Sales    shift(1) [Lag 1]     shift(7) [Lag 7]
  ─────────────────────────────────────────────────────────────────────────────
  2026-01-01   $100     NaN                  NaN
  2026-01-02   $120     $100                 NaN
  2026-01-03   $110     $120                 NaN
  ...
  2026-01-08   $130     $115                 $100 (Same day last week!)
========================================================================================
```

### Syntax:
```python
df["sales_lag_1"] = df["sales"].shift(1)  # Yesterday's sales
df["sales_lag_7"] = df["sales"].shift(7)  # Same weekday last week
```

Let's construct lag features on our daily time series."""))

    cells.append(('code', """lag_df = daily_stream[["sales"]].copy()

# Generate autoregressive lags
lag_df["lag_1"] = lag_df["sales"].shift(1)
lag_df["lag_2"] = lag_df["sales"].shift(2)
lag_df["lag_7"] = lag_df["sales"].shift(7)  # Seasonal 7-day weekly lag

print("=== DAILY SALES WITH 1-DAY, 2-DAY, AND 7-DAY AUTOREGRESSIVE LAGS ===")
display(lag_df.iloc[6:13])"""))

    # Section 37: Lead Features & Data Leakage
    cells.append(('markdown', """---

## ⚠️ 37. Lead Features (`shift(-1)`) & The Data Leakage Catastrophe

### Concept & The Future-Data Leakage Trap
A **negative shift** (`shift(-1)`) pulls future values into the current row:
```python
df["sales_lead_1"] = df["sales"].shift(-1)  # Tomorrow's sales
```

### When Lead Features Are Legitimate:
* **Constructing the Supervised Learning Target**: In forecasting, your target variable $y_t$ is typically tomorrow's sales:
  $$y_t = \text{sales}_{t+1} = \text{shift}(-1)$$

### When Lead Features Cause Catastrophic Failure:
* **Feature Leakage**: If `shift(-1)` is used as an input **feature** (predictor $X$), your model gets access to future data during training. It will achieve near-perfect training accuracy (99.9% $R^2$), but **completely collapse in production** where the future is unknown!

Let's demonstrate target construction vs feature leakage."""))

    cells.append(('code', """leakage_demo = daily_stream[["sales"]].copy().head(8)

# Legitimate Target Construction: Predict sales 1 day ahead
leakage_demo["target_next_day_sales"] = leakage_demo["sales"].shift(-1)

# Legitimate Feature: Yesterday's sales
leakage_demo["feature_yesterday_sales"] = leakage_demo["sales"].shift(1)

print("=== PROPER SUPERVISED LEARNING SETUP (Feature vs Target) ===")
print("Row t uses feature_yesterday_sales to predict target_next_day_sales:")
display(leakage_demo)"""))

    # Section 38: Percentage Change
    cells.append(('markdown', """---

## 📈 38. Percentage Change: Day-over-Day Growth Rates

### Concept & Formula
Percentage change calculates the relative rate of change between the current and previous period:
$$\text{pct\_change}_t = \frac{x_t - x_{t-1}}{x_{t-1}}$$

### Production Caveats:
1. **Zero Denominator Trap**: If $x_{t-1} = 0$, `pct_change()` yields `inf` or `NaN`. Always replace `inf` with `np.nan` or cap extreme growth rates.
2. **First Element**: The first element of any `pct_change()` is always `NaN`.

Let's compute day-over-day and week-over-week percentage change."""))

    cells.append(('code', """growth_df = daily_stream[["sales"]].copy().head(10)

# Day-over-Day (DoD) growth
growth_df["dod_pct_change"] = np.round(growth_df["sales"].pct_change(1) * 100, 2)

# Week-over-Week (WoW) growth (7-period lag)
growth_df["wow_pct_change"] = np.round(growth_df["sales"].pct_change(7) * 100, 2)

display(growth_df)"""))

    # Section 39: Difference (diff)
    cells.append(('markdown', """---

## ➖ 39. Absolute Difference: `diff()` vs `pct_change()`

### Concept & Comparison
* **`df["sales"].diff(1)`**: Computes the absolute change: $x_t - x_{t-1}$.
* **`df["sales"].pct_change(1)`**: Computes the relative change: $(x_t - x_{t-1}) / x_{t-1}$.

### Why `diff()` Matters for Stationarity:
In time series forecasting (ARIMA, SARIMAX), non-stationary series with strong trends cannot be modeled directly. Applying `diff(1)` (**first differencing**) removes linear trends, transforming a non-stationary random walk into a stationary mean-reverting series.

Let's contrast `diff()` and `pct_change()`."""))

    cells.append(('code', """diff_df = daily_stream[["sales"]].copy().head(8)

diff_df["absolute_diff_1d"] = diff_df["sales"].diff(1)
diff_df["pct_change_1d"] = np.round(diff_df["sales"].pct_change(1) * 100, 2)

# Verify identity: absolute_diff / previous_day == pct_change
previous_day = diff_df["sales"].shift(1)
calculated_pct = (diff_df["absolute_diff_1d"] / previous_day) * 100
assert np.allclose(diff_df["pct_change_1d"].dropna(), calculated_pct.round(2).dropna())

display(diff_df)"""))

    # Section 40: Lag + Group
    cells.append(('markdown', """---

## 🛡️ 40. Grouped Shifts: Preventing Cross-Entity Contamination

### Concept & Production Bug
When working with multi-entity panel data (multiple stores, regions, or customers), running `df["sales"].shift(1)` without grouping introduces a fatal bug:
**The first row of Store B receives the last row of Store A as its lag!**

```text
========================================================================================
                          THE UNGROUPED SHIFT DISASTER
========================================================================================
  Entity    Date         Sales    Ungrouped shift(1)     Grouped shift(1)
  ─────────────────────────────────────────────────────────────────────────────
  Store A   2026-01-31   $500     $450                   $450
  Store B   2026-01-01   $100     $500 <── LEAK/BUG!     NaN  <── Correct!
========================================================================================
```

### The Correct Syntax:
```python
df["entity_lag_1"] = df.groupby("store_id")["sales"].shift(1)
```

Let's verify this critical separation in code."""))

    cells.append(('code', """panel_mini = pd.DataFrame({
    "store": ["Store_A", "Store_A", "Store_A", "Store_B", "Store_B", "Store_B"],
    "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-01", "2026-01-02", "2026-01-03"]),
    "sales": [100.0, 110.0, 120.0, 500.0, 520.0, 540.0]
})

# Incorrect ungrouped shift
panel_mini["ungrouped_shift"] = panel_mini["sales"].shift(1)

# Correct grouped shift
panel_mini["grouped_shift"] = panel_mini.groupby("store")["sales"].shift(1)

print("=== COMPARISON: UNGROUPED SHIFT VS GROUPED SHIFT ===")
display(panel_mini)"""))

    # Section 41: Grouped Rolling Windows
    cells.append(('markdown', """---

## 🔀 41. Grouped Rolling Windows with `transform()`

### Concept & Syntax
Just as lags must be grouped, rolling windows across multiple entities must not bleed across boundaries.
To calculate a 7-day rolling average per store while keeping the result aligned with the original DataFrame rows, use **`groupby().transform()`**:

```python
df["store_rolling_7_sales"] = (
    df.groupby("store_id")["sales"]
    .transform(lambda s: s.rolling(7, min_periods=1).mean())
)
```

Let's execute this on our multi-region panel data."""))

    cells.append(('code', """panel_stream = panel_df.copy().reset_index()

# Sort chronologically within each region before rolling!
panel_stream = panel_stream.sort_values(["region", "date"]).reset_index(drop=True)

# Calculate regional 7-day moving average using transform
panel_stream["regional_rolling_7_mean"] = (
    panel_stream.groupby("region")["sales"]
    .transform(lambda s: s.rolling(7, min_periods=1).mean().round(2))
)

display(panel_stream.groupby("region").head(3))"""))

    # Section 42: Cumulative Group Metrics
    cells.append(('markdown', """---

## 📊 42. Cumulative Group Metrics

### Concept & Implementation
Tracking year-to-date (YTD) revenue or total orders per entity requires grouping before running cumulative operations (`cumsum()`, `cummax()`, `cumcount()`):

```python
df["regional_ytd_sales"] = df.groupby("region")["sales"].cumsum()
```

Let's compute running regional totals."""))

    cells.append(('code', """panel_stream["regional_cumulative_sales"] = (
    panel_stream.groupby("region")["sales"].cumsum().round(2)
)

print("=== REGIONAL CUMULATIVE SALES PROGRESSION ===")
display(panel_stream.groupby("region").tail(2))"""))

    # Section 43: Month-Over-Month Analysis
    cells.append(('markdown', """---

## 📆 43. Month-Over-Month (MoM) Growth Analysis

### Business Definition & Pipeline
Month-Over-Month (MoM) analysis compares the current calendar month's total revenue to the preceding month's revenue:
* **Absolute MoM Change**: $\text{Revenue}_{\text{month}} - \text{Revenue}_{\text{month}-1}$
* **MoM Growth Rate (%)**: $\frac{\text{Absolute Change}}{\text{Revenue}_{\text{month}-1}} \times 100$

Let's build a clean MoM analytical table."""))

    cells.append(('code', """mom_summary = daily_retail["sales"].resample("ME").sum().to_frame(name="monthly_revenue")

mom_summary["previous_month_revenue"] = mom_summary["monthly_revenue"].shift(1)
mom_summary["mom_absolute_change"] = mom_summary["monthly_revenue"] - mom_summary["previous_month_revenue"]
mom_summary["mom_growth_rate_pct"] = np.round(
    (mom_summary["mom_absolute_change"] / mom_summary["previous_month_revenue"]) * 100, 2
)

print("=== 2026 MONTH-OVER-MONTH (MoM) FINANCIAL PERFORMANCE ===")
display(mom_summary)"""))

    # Section 44: Year-Over-Year Analysis
    cells.append(('markdown', """---

## 🗓️ 44. Year-Over-Year (YoY) Growth Analysis

### Concept & Assumptions
Month-over-month growth can be deceptive due to seasonal holidays (e.g. December retail surges followed by January slumps).
**Year-Over-Year (YoY)** measures performance against the exact same calendar month in the previous year:
$$\text{YoY Growth}_t = \frac{\text{Revenue}_t - \text{Revenue}_{t-12}}{\text{Revenue}_{t-12}} \times 100$$

### Critical Requirement:
YoY calculation on monthly data requires a 12-period shift (`shift(12)`). This assumes:
1. Every intervening month is present (zero missing monthly rows).
2. The frequency is strictly monthly.

Let's simulate 24 months (2025 and 2026) and compute YoY growth."""))

    cells.append(('code', """# 24 consecutive months of revenue
months_24 = pd.date_range("2025-01-01", "2026-12-31", freq="ME")
rng_yoy = np.random.default_rng(888)

# Growth trend of +15% per year with December seasonality
trend_24 = np.linspace(100000, 140000, 24)
season_24 = np.array([0, -10000, 5000, 2000, 4000, 8000, 6000, 7000, 12000, 15000, 30000, 60000] * 2)
noise_24 = rng_yoy.normal(0, 3000, 24)

yoy_df = pd.DataFrame({
    "monthly_revenue": np.round(trend_24 + season_24 + noise_24, 2)
}, index=months_24)
yoy_df.index.name = "month"

# Calculate YoY Growth using 12-period shift
yoy_df["same_month_last_year"] = yoy_df["monthly_revenue"].shift(12)
yoy_df["yoy_growth_pct"] = np.round(
    ((yoy_df["monthly_revenue"] - yoy_df["same_month_last_year"]) / yoy_df["same_month_last_year"]) * 100, 2
)

print("=== YEAR-OVER-YEAR (YoY) ANALYSIS (2026 PERFORMANCE VS 2025 BASELINE) ===")
display(yoy_df.loc["2026"])"""))

    # Section 45: Seasonality Detection - Introduction
    cells.append(('markdown', """---

## 🔍 45. Seasonality Detection: Multi-Granularity Profiling

### Concept & Exploratory Diagnostic
Before deploying machine learning or statistical time series forecasting (SARIMAX, Prophet), senior data scientists inspect seasonality across multiple hierarchical temporal slices:
1. **Day-of-Week Seasonality**: Does Sunday outsell Wednesday?
2. **Month-of-Year Seasonality**: Does Q4 generate 40% of annual revenue?
3. **Hour-of-Day Seasonality**: At what hour does server latency spike?

We can extract these profiles cleanly using `pivot_table()` and GroupBy aggregations."""))

    cells.append(('code', """# Build a 2-year daily series to evaluate calendar seasonality
full_dates = pd.date_range("2025-01-01", "2026-12-31", freq="D")
daily_full = pd.DataFrame({"sales": np.round(rng_yoy.normal(12000, 2000, len(full_dates)), 2)}, index=full_dates)

daily_full["year"] = daily_full.index.year
daily_full["month_name"] = daily_full.index.month_name()
daily_full["month"] = daily_full.index.month
daily_full["day_name"] = daily_full.index.day_name()
daily_full["day_of_week"] = daily_full.index.dayofweek

# 1. Day-of-Week Seasonality Profile
dow_profile = (
    daily_full.groupby(["day_of_week", "day_name"])["sales"]
    .agg(mean_daily_sales="mean", median_sales="median", std_sales="std")
    .round(2)
)
print("=== DAY-OF-WEEK SEASONAL PROFILE ===")
display(dow_profile)

# 2. Year x Month Heatmap Table via Pivot Table (Day 41 Connection)
month_order = ["January", "February", "March", "April", "May", "June", 
               "July", "August", "September", "October", "November", "December"]
seasonal_pivot = daily_full.pivot_table(
    index="month_name",
    columns="year",
    values="sales",
    aggfunc="mean"
).reindex(month_order).round(2)

print("\\n=== YEAR-OVER-YEAR MONTHLY AVERAGE COMPARISON ===")
display(seasonal_pivot)"""))

    return cells
