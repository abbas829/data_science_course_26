"""
part04_rolling_expanding_ewm_windows.py - Week 6 Day 42
Sections 25-35: Rolling Windows Foundations, Moving Averages (3, 7, 30-day),
Rolling Sum, Rolling Volatility (std), Minimum Periods (min_periods),
Fixed vs Time-Based Rolling Windows (rolling(7) vs rolling('7D')),
Expanding Windows, Expanding Sum vs cumsum(), Expanding Min/Max (cummax/cummin),
Exponentially Weighted Windows (ewm), and SMA vs EMA Comparison.
"""

def get_cells():
    cells = []

    # Section 25: Rolling Windows Foundations
    cells.append(('markdown', """---

## 🪟 25. Rolling Windows: Moving Historical Statistics

### Concept & Mental Model
Unlike resampling (which buckets non-overlapping intervals and shrinks the row count), **rolling window calculations** compute statistics over a sliding historical window, preserving the original row count.

```text
========================================================================================
                          THE ROLLING WINDOW SLIDING MECHANIC
========================================================================================
  Index   Value    Rolling Window (Size = 3)                   Rolling Mean
  ─────────────────────────────────────────────────────────────────────────────
  t0:     10   ──► [10,  ?,  ?] (Window incomplete: < 3 rows) ──► NaN
  t1:     14   ──► [10, 14,  ?] (Window incomplete: < 3 rows) ──► NaN
  t2:     18   ──► [10, 14, 18] ──────────────────────────────► (10+14+18)/3 = 14.0
  t3:     22   ──► [14, 18, 22] ──────────────────────────────► (14+18+22)/3 = 18.0
  t4:     20   ──► [18, 22, 20] ──────────────────────────────► (18+22+20)/3 = 20.0
========================================================================================
```

### Syntax:
```python
df["rolling_mean_7"] = df["sales"].rolling(window=7).mean()
```

Let's generate a continuous daily sales series and compute our first rolling window."""))

    cells.append(('code', """rng = np.random.default_rng(777)

# 120 days of daily sales data with cyclical weekly seasonality
dates_120 = pd.date_range("2026-01-01", periods=120, freq="D")
base = 10000 + np.linspace(0, 4000, 120)
cycle = 2500 * np.sin(2 * np.pi * dates_120.dayofweek / 7)
noise = rng.normal(0, 400, 120)
daily_stream = pd.DataFrame({"sales": np.round(base + cycle + noise, 2)}, index=dates_120)
daily_stream.index.name = "date"

# Calculate 7-day rolling average
daily_stream["rolling_7_mean"] = np.round(daily_stream["sales"].rolling(7).mean(), 2)

print("=== ROLLING 7-DAY AVERAGE (SHOWING INITIAL NANS & SLIDING CONVERGENCE) ===")
display(daily_stream.head(10))"""))

    # Section 26: Moving Averages
    cells.append(('markdown', """---

## 📈 26. Multi-Horizon Moving Averages: Short, Medium & Long Trends

### Analytical Purpose
Moving averages filter out high-frequency random noise and day-of-week seasonality, exposing the underlying macroeconomic trajectory:
* **3-Day Moving Average (`MA_3`)**: Captures ultra-short-term momentum without lagging significantly behind reality.
* **7-Day Moving Average (`MA_7`)**: Eliminates the 7-day cyclical day-of-week effect completely (smooths out weekend spikes and weekday troughs).
* **30-Day Moving Average (`MA_30`)**: Reveals intermediate monthly trends, frequently used in financial crossover trading signals (Golden Cross / Death Cross).

Let's compute all three horizons simultaneously."""))

    cells.append(('code', """daily_stream["ma_3"] = np.round(daily_stream["sales"].rolling(3).mean(), 2)
daily_stream["ma_7"] = np.round(daily_stream["sales"].rolling(7).mean(), 2)
daily_stream["ma_30"] = np.round(daily_stream["sales"].rolling(30).mean(), 2)

print("=== MULTI-HORIZON MOVING AVERAGES (DAY 30 ONWARD) ===")
display(daily_stream.iloc[28:35][["sales", "ma_3", "ma_7", "ma_30"]])"""))

    # Section 27: Rolling Sum
    cells.append(('markdown', """---

## 💰 27. Rolling Sum: Trailing Window Performance

### Use Cases & Business Context
While moving averages describe velocity, **rolling sums** measure cumulative volume over fixed trailing periods:
* **Trailing 7-Day Revenue**: Primary metric for retail store managers to track immediate weekly quota attainment.
* **Trailing 30-Day Revenue (L30D)**: Standard SaaS metric for active user revenue run-rate.
* **Trailing 90-Day Bookings**: Rolling quarterly quota measurement.

Let's add trailing rolling sums."""))

    cells.append(('code', """daily_stream["trailing_7d_sales"] = np.round(daily_stream["sales"].rolling(7).sum(), 2)
daily_stream["trailing_30d_sales"] = np.round(daily_stream["sales"].rolling(30).sum(), 2)

display(daily_stream.iloc[30:35][["sales", "trailing_7d_sales", "trailing_30d_sales"]])"""))

    # Section 28: Rolling Standard Deviation
    cells.append(('markdown', """---

## ⚡ 28. Rolling Standard Deviation: Volatility & Regime Shifts

### Concept & Risk Analysis
Standard deviation calculated across a rolling window measures **temporal volatility**.
* Low rolling std: Predictable, stable business operations.
* Sudden spike in rolling std: Operational instability, promotional campaigns, inventory stockouts, or market shock regimes.

In automated anomaly detection, an observation deviating more than $2.5 \times \text{rolling\_std}$ from the $\text{rolling\_mean}$ is flagged as a potential operational outlier.

Let's compute rolling volatility and detect volatility regimes."""))

    cells.append(('code', """daily_stream["rolling_7_std"] = np.round(daily_stream["sales"].rolling(7).std(), 2)
daily_stream["rolling_30_std"] = np.round(daily_stream["sales"].rolling(30).std(), 2)

# Compute upper volatility threshold (Bollinger-style envelope)
daily_stream["volatility_upper_2std"] = np.round(
    daily_stream["rolling_7_mean"] + 2 * daily_stream["rolling_7_std"], 2
)

display(daily_stream.iloc[15:22][["sales", "rolling_7_mean", "rolling_7_std", "volatility_upper_2std"]])"""))

    # Section 29: Minimum Periods
    cells.append(('markdown', """---

## 🛡️ 29. Minimum Periods (`min_periods`): Managing Boundary Cold-Start

### Concept & Production Pitfall
By default, `rolling(window=k)` requires all $k$ observations to be present before outputting a non-NaN value. For a 30-day window, the first 29 rows will be `NaN`.
In production dashboards, dropping or showing `NaN` for the first month of data is often unacceptable to business stakeholders.

### The Solution:
`min_periods=p` allows the window to produce valid outputs as soon as $p$ observations are available:
```python
df["sales"].rolling(window=7, min_periods=1).mean()
```
With `min_periods=1`, row 1 calculates the mean of 1 row; row 2 calculates the mean of 2 rows; until row 7, where it stabilizes to the full 7-row moving average.

Let's compare default `min_periods` vs relaxed `min_periods`."""))

    cells.append(('code', """comparison_mp = pd.DataFrame({
    "sales": daily_stream["sales"].head(8),
    "rolling_7_default (min=7)": daily_stream["sales"].rolling(7).mean().head(8).round(2),
    "rolling_7_relaxed (min=1)": daily_stream["sales"].rolling(7, min_periods=1).mean().head(8).round(2),
    "rolling_7_balanced(min=3)": daily_stream["sales"].rolling(7, min_periods=3).mean().head(8).round(2)
})

print("=== EFFECT OF MIN_PERIODS ON COLD-START WINDOWS ===")
display(comparison_mp)"""))

    # Section 30: Time-Based Rolling Windows
    cells.append(('markdown', """---

## ⏱️ 30. Observation-Based vs Time-Based Rolling Windows: `rolling(7)` vs `rolling('7D')`

### The Crucial Architectural Distinction
This is one of the most vital technical distinctions in advanced Pandas:

```text
========================================================================================
                      OBSERVATION-BASED VS TIME-BASED WINDOWS
========================================================================================
  df.rolling(7):
  * Fixed Row Count: Exactly 7 consecutive rows.
  * Assumes Uniform Time: If 2 days are missing (e.g., weekend), it reaches across 
    9 calendar days to grab 7 rows!
  * Blind to Calendar Time.

  df.rolling('7D'):
  * Calendar Duration: All observations occurring in the preceding 7 calendar days 
    [t - 7 days, t].
  * Handles Missing Dates & Irregular Frequencies gracefully!
  * Requires a sorted, monotonic DatetimeIndex.
========================================================================================
```

Let's test this directly on a dataset containing irregular dates (missing weekends)."""))

    cells.append(('code', """# Create a time series with missing weekends (business days only)
irreg_dates = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-12"])
# Notice: Jan 2 is Fri; Jan 5 is Mon (2-day weekend missing); Jan 12 is Mon (2-day weekend missing)
irreg_sales = pd.Series([100.0, 150.0, 120.0, 130.0, 140.0, 160.0, 200.0], index=irreg_dates, name="sales")

window_comp = pd.DataFrame({"sales": irreg_sales})
# Observation-based: looks back 3 rows
window_comp["rolling_3_rows"] = irreg_sales.rolling(3).mean()
# Time-based: looks back 3 calendar days (72 hours)
window_comp["rolling_3_days"] = irreg_sales.rolling("3D").mean()

print("=== OBSERVATION-BASED (3 rows) VS CALENDAR TIME-BASED ('3D') ===")
display(window_comp)
print("\\nNotice on 2026-01-05:")
print(f"rolling(3) grabs Jan 2, Jan 5, and preceding rows (across 3 rows): mean = {window_comp.loc['2026-01-05', 'rolling_3_rows']}")
print(f"rolling('3D') looks back 3 calendar days (Jan 2 to Jan 5). Since Jan 2 is exactly 3 days prior, it only includes days inside [t - 3D, t]!")"""))

    # Section 31: Expanding Windows
    cells.append(('markdown', """---

## 🏔️ 31. Expanding Windows: The Accumulating Baseline

### Concept & Mental Model
Unlike a rolling window (which drops older records as it slides forward), an **expanding window** fixes the starting point at observation 0 and expands the window with every new observation.

```text
========================================================================================
                          THE EXPANDING WINDOW ACCUMULATION
========================================================================================
  Step t0: [x0]                         ──► Statistic(x0)
  Step t1: [x0, x1]                     ──► Statistic(x0, x1)
  Step t2: [x0, x1, x2]                 ──► Statistic(x0, x1, x2)
  ...
  Step tN: [x0, x1, x2, ..., xN]        ──► Statistic(all history to date)
========================================================================================
```

### Syntax:
```python
df["cumulative_mean"] = df["sales"].expanding().mean()
```

### Analytical Purpose:
Expanding windows calculate **lifetime-to-date benchmarks** (e.g., all-time historical conversion rate, company lifetime average daily order volume).

Let's compute expanding statistics."""))

    cells.append(('code', """daily_stream["expanding_mean"] = np.round(daily_stream["sales"].expanding().mean(), 2)
daily_stream["expanding_std"] = np.round(daily_stream["sales"].expanding().std(), 2)

display(daily_stream.head(6)[["sales", "expanding_mean", "expanding_std"]])"""))

    # Section 32: Expanding Sum vs cumsum()
    cells.append(('markdown', """---

## ➕ 32. Expanding Sum vs `cumsum()`: Equivalence & Performance

### Concept & Equivalence
* `df["sales"].expanding().sum()`: General-purpose expanding aggregation window.
* `df["sales"].cumsum()`: Optimized specialized C-level cumulative sum.

Both produce numerically identical results. However, `cumsum()` is **2x to 5x faster** because it avoids the overhead of the generic window iterator.

Let's verify their numerical equivalence."""))

    cells.append(('code', """exp_sum = daily_stream["sales"].expanding().sum()
cum_sum = daily_stream["sales"].cumsum()

# Verify exact numerical match
assert np.allclose(exp_sum.values, cum_sum.values), "cumsum and expanding sum must match!"

daily_stream["cumulative_revenue"] = cum_sum
print(f"Verified: Total Cumulative Sales at Day 120 = ${daily_stream['cumulative_revenue'].iloc[-1]:,.2f}")"""))

    # Section 33: Expanding Min / Max
    cells.append(('markdown', """---

## 🏆 33. Running Maximum & Minimum: `cummax()` and `cummin()`

### Business & Financial Applications
1. **All-Time High (ATH)**: `df["sales"].cummax()` records the highest sales achieved up to the current date.
2. **Drawdown Analysis**: Measuring the percentage decline from the running all-time peak:
   $$\text{Drawdown} = \frac{\text{sales} - \text{cummax}}{\text{cummax}}$$
3. **Price Floor**: `df["cost"].cummin()` tracks the lowest cost recorded historically.

Let's compute running maximums and trailing drawdowns."""))

    cells.append(('code', """daily_stream["all_time_high_sales"] = daily_stream["sales"].cummax()
daily_stream["running_floor_sales"] = daily_stream["sales"].cummin()

# Calculate percentage drawdown from all-time high
daily_stream["drawdown_from_ath_pct"] = np.round(
    ((daily_stream["sales"] - daily_stream["all_time_high_sales"]) / daily_stream["all_time_high_sales"]) * 100, 2
)

print("=== RUNNING ATH AND PEAK DRAWDOWN METRICS ===")
display(daily_stream.iloc[20:26][["sales", "all_time_high_sales", "drawdown_from_ath_pct"]])"""))

    # Section 34: Exponentially Weighted Windows
    cells.append(('markdown', """---

## 🌊 34. Exponentially Weighted Windows (`ewm`): Recency-Weighted Smoothing

### Concept & Mathematical Intuition
In a Simple Moving Average (SMA), an observation from 6 days ago carries the **exact same weight ($1/7$)** as yesterday's observation, and an observation from 8 days ago has zero weight.
In real-world business dynamics, **yesterday's data carries far more predictive signal than data from 2 weeks ago**.

**Exponential Moving Average (EMA)** addresses this by applying exponentially decreasing weights into the past:
$$y_t = \alpha x_t + (1 - \alpha) y_{t-1}$$
where $\alpha \in (0, 1]$ is the smoothing factor.

### Common Parameterizations:
* `span`: Often intuitive for business analysts. For instance, `span=7` roughly corresponds to a 7-day half-decay window ($\alpha = \frac{2}{\text{span} + 1} = \frac{2}{8} = 0.25$).
* `halflife`: Time period over which the exponential weight drops by exactly 50%.

Let's compute the exponential moving average."""))

    cells.append(('code', """# Compute 7-day and 30-day exponential moving averages
daily_stream["ewm_span_7"] = np.round(daily_stream["sales"].ewm(span=7, adjust=False).mean(), 2)
daily_stream["ewm_span_30"] = np.round(daily_stream["sales"].ewm(span=30, adjust=False).mean(), 2)

display(daily_stream.iloc[25:31][["sales", "ma_7", "ewm_span_7", "ma_30", "ewm_span_30"]])"""))

    # Section 35: Moving Average vs EWM
    cells.append(('markdown', """---

## 🥊 35. Simple Moving Average (SMA) vs Exponential Moving Average (EMA)

### Conceptual Comparison & When to Use Which:

| Attribute | Simple Moving Average (`rolling.mean()`) | Exponential Moving Average (`ewm.mean()`) |
| :--- | :--- | :--- |
| **Weighting Scheme** | Uniform: Every point in window gets weight $1/k$ | Exponential: Recency-weighted decay |
| **Responsiveness** | Slower; lags trend changes | Faster; reacts quickly to recent shifts |
| **Outlier Resilience** | Higher; single outlier diluted across window | Lower; sudden spike strongly pulls the average |
| **Edge Dropoff** | "Ghost effect": Drops abruptly when outlier exits window | Smooth decay: Never has abrupt cliff dropoff |
| **Recommended Use** | Static historical baseline & accounting reporting | Dynamic operational monitoring & algorithmic features |

Let's demonstrate responsiveness following a sudden market spike."""))

    cells.append(('code', """# Inject a sudden 1-day promotional spike at index 40
spike_df = daily_stream[["sales"]].copy().iloc[35:50]
spike_df.loc[spike_df.index[5], "sales"] += 10000.0  # Big promotional surge

spike_df["sma_5"] = spike_df["sales"].rolling(5).mean().round(2)
spike_df["ema_5"] = spike_df["sales"].ewm(span=5, adjust=False).mean().round(2)

print("=== SMA VS EMA BEHAVIOR DURING AND AFTER PROMOTIONAL SURGE ===")
display(spike_df)"""))

    return cells
