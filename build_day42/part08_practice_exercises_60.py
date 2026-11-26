"""
part08_practice_exercises_60.py - Week 6 Day 42
Section 63: 60 Original Practice Exercises
Categories:
- Datetime: 10 Exercises (1-10)
- Time Indexing: 8 Exercises (11-18)
- Resampling: 12 Exercises (19-30)
- Rolling / Expanding / EWM: 12 Exercises (31-42)
- Lag / Lead / Difference: 8 Exercises (43-50)
- Time-Based Feature Engineering: 10 Exercises (51-60)
"""

def get_cells():
    cells = []

    # Section Header
    cells.append(('markdown', """---

# 🏋️ 63. 60 New Practice Exercises

This section delivers **60 original, rigorous exercises** designed to cement your mastery across every dimension of Day 42.
Every exercise includes:
* **Objective & Problem Statement**
* **Starter Code & Dataset**
* **Strategic Hint**
* **Expected Output**
* **Complete Tested Solution**
* **Deep Architectural Explanation & Professional Insight**

Difficulty systematically progresses from **Intermediate** $\\rightarrow$ **Advanced** $\\rightarrow$ **Expert**."""))

    # CATEGORY 1: DATETIME (Exercises 1-10)
    cells.append(('markdown', """## 🏷️ Category 1: Datetime Foundations & Parsing (Exercises 1–10)"""))

    # Ex 1
    cells.append(('markdown', """### Exercise 1: High-Performance Explicit Parsing
* **Difficulty**: Intermediate
* **Objective**: Accelerate date parsing using explicit format strings.
* **Problem**: Convert a Series of 10,000 ISO date strings using default auto-inference vs explicit `format="%Y-%m-%d"`. Compare execution speed.
* **Hint**: Use `time.perf_counter()` to benchmark both calls.
* **Expected Output**: Both produce identical `datetime64[ns]` Series, with explicit format running significantly faster."""))
    cells.append(('code', """# Exercise 1 Solution
raw_iso_strings = pd.Series(["2026-05-15"] * 10000)

t0 = time.perf_counter()
dt_auto = pd.to_datetime(raw_iso_strings)
t_auto = time.perf_counter() - t0

t0 = time.perf_counter()
dt_explicit = pd.to_datetime(raw_iso_strings, format="%Y-%m-%d")
t_explicit = time.perf_counter() - t0

assert dt_auto.equals(dt_explicit)
print(f"Ex 1 - Auto-inference time : {t_auto*1000:.2f} ms")
print(f"Ex 1 - Explicit format time: {t_explicit*1000:.2f} ms")
print(f"Ex 1 - Speedup factor       : {t_auto / t_explicit:.2f}x faster")
"""))
    cells.append(('markdown', """* **Explanation**: Explicit `format` strings bypass Pandas' multi-format trial-and-error regex heuristic loop, parsing directly at C-speed.
* **Professional Insight**: In production ETL processing millions of log records, specifying `format` saves gigabytes of CPU cycles."""))

    # Ex 2
    cells.append(('markdown', """### Exercise 2: Auditing NaTs from Coerced Corrupt Dates
* **Difficulty**: Intermediate
* **Objective**: Safely isolate corrupt strings converted to `NaT`.
* **Problem**: Parse a Series of messy dates with `errors="coerce"`. Separate clean rows from corrupted rows and calculate the corruption rate.
* **Hint**: Filter using `.isna()`.
* **Expected Output**: A clean Series, a quarantined Series, and percentage of corrupted records."""))
    cells.append(('code', """# Exercise 2 Solution
raw_feed = pd.Series(["2026-01-10", "bad_date", "2026-02-29", "2026-03-15", "NULL", "2026-04-01"])
parsed = pd.to_datetime(raw_feed, errors="coerce")

clean_dates = parsed.dropna()
quarantined_raw = raw_feed[parsed.isna()]
corruption_rate = (len(quarantined_raw) / len(raw_feed)) * 100

print(f"Ex 2 - Clean Dates Count      : {len(clean_dates)}")
print(f"Ex 2 - Corrupted Records Count: {len(quarantined_raw)} ({corruption_rate:.1f}%)")
print("Corrupted Raw Strings:")
display(quarantined_raw)
"""))
    cells.append(('markdown', """* **Explanation**: `errors="coerce"` replaces unparseable strings (like "2026-02-29" in a non-leap year) with `pd.NaT`.
* **Professional Insight**: Never drop NaTs silently without logging the raw input text to an ingestion audit table."""))

    # Ex 3
    cells.append(('markdown', """### Exercise 3: Disambiguating International Dates (`dayfirst=True`)
* **Difficulty**: Intermediate
* **Objective**: Resolve ambiguous dates like `"01/02/2026"`.
* **Problem**: Parse `"01/02/2026"` once using default US ordering (`MM/DD/YYYY`) and once using European ordering (`DD/MM/YYYY`). Verify the extracted month.
* **Hint**: Use `dayfirst=True`.
* **Expected Output**: US parses as January 2nd; European parses as February 1st."""))
    cells.append(('code', """# Exercise 3 Solution
ambig_date = "01/02/2026"
us_date = pd.to_datetime(ambig_date, dayfirst=False)
eu_date = pd.to_datetime(ambig_date, dayfirst=True)

print(f"Ex 3 - US Parsing (MM/DD/YYYY)  : {us_date.date()} (Month: {us_date.month_name()})")
print(f"Ex 3 - EU Parsing (DD/MM/YYYY)  : {eu_date.date()} (Month: {eu_date.month_name()})")
assert us_date.month == 1 and eu_date.month == 2
"""))
    cells.append(('markdown', """* **Explanation**: `dayfirst=True` forces the parser to interpret the leading token as the day when ambiguous.
* **Professional Insight**: Multi-national data lakes must tag incoming files with source locale to avoid silent 1-month date flips."""))

    # Ex 4
    cells.append(('markdown', """### Exercise 4: Parsing UNIX Epoch Integers
* **Difficulty**: Intermediate
* **Objective**: Convert integer epoch timestamps to human-readable UTC timestamps.
* **Problem**: Convert an array of seconds-based timestamps (`1767225600`) and milliseconds-based timestamps to `datetime64[ns]`.
* **Hint**: Pass `unit="s"` and `unit="ms"`.
* **Expected Output**: Correct datetime representations in year 2026."""))
    cells.append(('code', """# Exercise 4 Solution
epoch_seconds = [1767225600, 1767312000] # Jan 1 & Jan 2, 2026 UTC
epoch_millis = [1767225600000, 1767312000000]

dt_from_sec = pd.to_datetime(epoch_seconds, unit="s")
dt_from_ms = pd.to_datetime(epoch_millis, unit="ms")

print("Ex 4 - From Seconds     :", dt_from_sec.values)
print("Ex 4 - From Milliseconds:", dt_from_ms.values)
assert dt_from_sec.equals(dt_from_ms)
"""))
    cells.append(('markdown', """* **Explanation**: UNIX epoch timestamps measure elapsed duration since 1970-01-01. Specifying `unit` scales integers to nanoseconds.
* **Professional Insight**: Passing milliseconds to `unit="s"` produces dates thousands of years in the future (overflow bug)."""))

    # Ex 5
    cells.append(('markdown', """### Exercise 5: Extracting Calendar Triad (Year, Month, Day)
* **Difficulty**: Intermediate
* **Objective**: Extract integer calendar attributes using `.dt`.
* **Problem**: Given a Series of timestamps, create a DataFrame with `year`, `month`, and `day` as integer columns.
* **Hint**: Use `s.dt.year`, `s.dt.month`, `s.dt.day`.
* **Expected Output**: DataFrame with 3 integer columns."""))
    cells.append(('code', """# Exercise 5 Solution
dates_s = pd.Series(pd.date_range("2026-07-04", periods=3, freq="D"))
cal_triad = pd.DataFrame({
    "original": dates_s,
    "year": dates_s.dt.year,
    "month": dates_s.dt.month,
    "day": dates_s.dt.day
})
print("Ex 5 - Calendar Triad:")
display(cal_triad)
"""))
    cells.append(('markdown', """* **Explanation**: The `.dt` accessor vectorizes attribute extraction across the underlying NumPy datetime array.
* **Professional Insight**: Store extracted calendar integers as small integer types (`int16`, `int8`) to minimize memory."""))

    # Ex 6
    cells.append(('markdown', """### Exercise 6: Day Name & ISO Week Extraction
* **Difficulty**: Intermediate
* **Objective**: Extract human-readable day names and ISO calendar weeks.
* **Problem**: For a series of dates, extract the string day name and the integer ISO week number.
* **Hint**: Use `.dt.day_name()` and `.dt.isocalendar().week`.
* **Expected Output**: Columns with weekday string and week integer."""))
    cells.append(('code', """# Exercise 6 Solution
target_dates = pd.Series(pd.to_datetime(["2026-01-01", "2026-07-04", "2026-12-31"]))
iso_info = pd.DataFrame({
    "date": target_dates,
    "day_name": target_dates.dt.day_name(),
    "iso_week": target_dates.dt.isocalendar().week.astype(int)
})
print("Ex 6 - ISO Week & Day Name:")
display(iso_info)
"""))
    cells.append(('markdown', """* **Explanation**: `.dt.isocalendar()` returns year, week, and day under the international standard ISO-8601.
* **Professional Insight**: Standard `.dt.week` was deprecated in favor of `.dt.isocalendar().week` to prevent year boundary edge cases."""))

    # Ex 7
    cells.append(('markdown', """### Exercise 7: Month-End and Month-Start Boundary Flags
* **Difficulty**: Intermediate
* **Objective**: Flag calendar boundaries using boolean properties.
* **Problem**: Identify which dates in a sequence are month-starts or month-ends.
* **Hint**: Use `.dt.is_month_start` and `.dt.is_month_end`.
* **Expected Output**: Boolean series flagging boundaries."""))
    cells.append(('code', """# Exercise 7 Solution
boundary_dates = pd.Series(pd.to_datetime(["2026-01-31", "2026-02-01", "2026-02-15", "2026-02-28", "2026-03-01"]))
bounds_df = pd.DataFrame({
    "date": boundary_dates,
    "is_start": boundary_dates.dt.is_month_start,
    "is_end": boundary_dates.dt.is_month_end
})
print("Ex 7 - Month Boundaries:")
display(bounds_df)
"""))
    cells.append(('markdown', """* **Explanation**: `is_month_end` automatically accounts for 28, 29, 30, and 31 days per month without manual logic.
* **Professional Insight**: Useful for billing systems that trigger billing invoices on month-end."""))

    # Ex 8
    cells.append(('markdown', """### Exercise 8: Converting Timestamps to Monthly & Quarterly Periods
* **Difficulty**: Advanced
* **Objective**: Convert points in time to bounded period spans.
* **Problem**: Convert daily timestamps to monthly (`'M'`) and quarterly (`'Q'`) Period objects.
* **Hint**: Use `.dt.to_period()`.
* **Expected Output**: Series with Period dtypes `period[M]` and `period[Q-DEC]`."""))
    cells.append(('code', """# Exercise 8 Solution
ts_ser = pd.Series(pd.date_range("2026-01-15", periods=3, freq="45D"))
period_res = pd.DataFrame({
    "timestamp": ts_ser,
    "monthly_period": ts_ser.dt.to_period("M"),
    "quarterly_period": ts_ser.dt.to_period("Q")
})
print("Ex 8 - Periods:")
display(period_res)
"""))
    cells.append(('markdown', """* **Explanation**: Periods represent intervals rather than instants, making them ideal for quarterly accounting rollups.
* **Professional Insight**: Period objects group identical periods together naturally during GroupBy aggregations."""))

    # Ex 9
    cells.append(('markdown', """### Exercise 9: Period Arithmetic & Boundary Timestamp Reconstruction
* **Difficulty**: Advanced
* **Objective**: Add intervals to periods and reconstruct timestamp bounds.
* **Problem**: Take a monthly period, advance it by 3 months, and extract its start and end timestamps.
* **Hint**: Use `+ 3` and `.dt.to_timestamp(how='start' | 'end')`.
* **Expected Output**: Reconstructed start and end timestamps."""))
    cells.append(('code', """# Exercise 9 Solution
initial_p = pd.Series([pd.Period("2026-01", freq="M")])
advanced_p = initial_p + 3 # Moves to 2026-04

reconstructed = pd.DataFrame({
    "initial": initial_p,
    "plus_3_months": advanced_p,
    "start_ts": advanced_p.dt.to_timestamp(how="start"),
    "end_ts": advanced_p.dt.to_timestamp(how="end")
})
print("Ex 9 - Period Arithmetic:")
display(reconstructed)
"""))
    cells.append(('markdown', """* **Explanation**: Adding integers to `Period` shifts the interval by $k$ periods without manual calendar calculation.
* **Professional Insight**: Reconstructing with `how='end'` captures the microsecond right before the next month starts."""))

    # Ex 10
    cells.append(('markdown', """### Exercise 10: Timestamp Subtraction to Duration Metrics
* **Difficulty**: Advanced
* **Objective**: Compute duration between two timestamp series in days and total seconds.
* **Problem**: Given ticket creation and resolution timestamps, compute turnaround duration in fractional days and integer seconds.
* **Hint**: Subtract series to get `Timedelta`, then use `.dt.total_seconds()`.
* **Expected Output**: Columns with days and total seconds."""))
    cells.append(('code', """# Exercise 10 Solution
tickets = pd.DataFrame({
    "created": pd.to_datetime(["2026-01-10 09:30:00", "2026-01-12 14:00:00"]),
    "resolved": pd.to_datetime(["2026-01-11 15:45:00", "2026-01-15 18:20:00"])
})
diff_delta = tickets["resolved"] - tickets["created"]
tickets["duration_days"] = np.round(diff_delta.dt.total_seconds() / 86400.0, 2)
tickets["duration_seconds"] = diff_delta.dt.total_seconds().astype(int)

print("Ex 10 - Support Ticket Resolution Duration:")
display(tickets)
"""))
    cells.append(('markdown', """* **Explanation**: `Timedelta.total_seconds()` converts complex durations into uniform float seconds for downstream arithmetic.
* **Professional Insight**: Avoid `.dt.seconds` when measuring intervals longer than 24 hours, as `.seconds` returns only the remainder within the day!"""))

    # CATEGORY 2: TIME INDEXING (Exercises 11-18)
    cells.append(('markdown', """## 🏷️ Category 2: Time Indexing & Selection (Exercises 11–18)"""))

    # Ex 11
    cells.append(('markdown', """### Exercise 11: Setting DatetimeIndex with Uniqueness Integrity
* **Difficulty**: Intermediate
* **Objective**: Promote a date column to DatetimeIndex while trapping duplicates.
* **Problem**: Verify integrity when setting a timestamp index on a transaction log.
* **Hint**: Use `set_index('date', verify_integrity=True)`.
* **Expected Output**: DataFrame indexed by DatetimeIndex."""))
    cells.append(('code', """# Exercise 11 Solution
log_data = pd.DataFrame({
    "date": pd.date_range("2026-01-01", periods=4, freq="D"),
    "val": [10, 20, 30, 40]
})
indexed_log = log_data.set_index("date", verify_integrity=True)
print("Ex 11 - DatetimeIndex Established:", type(indexed_log.index))
display(indexed_log)
"""))
    cells.append(('markdown', """* **Explanation**: `verify_integrity=True` guarantees that timestamps are distinct primary keys.
* **Professional Insight**: Duplicate index timestamps cause `.loc` slicing to return duplicate blocks or fail."""))

    # Ex 12
    cells.append(('markdown', """### Exercise 12: Partial-String Querying for Whole Month
* **Difficulty**: Intermediate
* **Objective**: Query an entire month with string syntax without creating Timestamp objects.
* **Problem**: Extract all records for February 2026 from a year-long daily dataset.
* **Hint**: `df.loc['2026-02']`.
* **Expected Output**: 28 rows spanning Feb 1 to Feb 28, 2026."""))
    cells.append(('code', """# Exercise 12 Solution
full_year = pd.DataFrame({
    "revenue": np.ones(365)
}, index=pd.date_range("2026-01-01", periods=365, freq="D"))

feb_subset = full_year.loc["2026-02"]
print(f"Ex 12 - Rows in Feb 2026: {len(feb_subset)}")
assert len(feb_subset) == 28
"""))
    cells.append(('markdown', """* **Explanation**: Pandas interprets `"2026-02"` as the closed interval `[2026-02-01 00:00:00, 2026-02-28 23:59:59.999999999]`.
* **Professional Insight**: Eliminates error-prone manual date boundary construction."""))

    # Ex 13
    cells.append(('markdown', """### Exercise 13: Time-Based Range Slicing
* **Difficulty**: Intermediate
* **Objective**: Slice across arbitrary date boundaries.
* **Problem**: Extract records from `"2026-01-15"` through `"2026-02-10"`.
* **Hint**: Use `.loc['2026-01-15':'2026-02-10']`.
* **Expected Output**: Exactly 27 rows."""))
    cells.append(('code', """# Exercise 13 Solution
slice_27 = full_year.loc["2026-01-15":"2026-02-10"]
print(f"Ex 13 - Extracted slice length: {len(slice_27)}")
assert len(slice_27) == 27
"""))
    cells.append(('markdown', """* **Explanation**: Label-based slices on sorted DatetimeIndexes include both endpoints.
* **Professional Insight**: Always verify `df.index.is_monotonic_increasing` before executing range slices."""))

    # Ex 14
    cells.append(('markdown', """### Exercise 14: Enforcing Index Monotonicity
* **Difficulty**: Advanced
* **Objective**: Diagnose and correct unsorted DatetimeIndex order.
* **Problem**: Given a scrambled DatetimeIndex, assert monotonicity fails, sort it, and verify it passes.
* **Hint**: Use `sort_index()`.
* **Expected Output**: Monotonicity confirmed."""))
    cells.append(('code', """# Exercise 14 Solution
scrambled = full_year.sample(frac=1.0, random_state=123)
assert not scrambled.index.is_monotonic_increasing

corrected = scrambled.sort_index()
assert corrected.index.is_monotonic_increasing
print("Ex 14 - Successfully restored monotonicity via sort_index()")
"""))
    cells.append(('markdown', """* **Explanation**: An unsorted index breaks binary search, forcing Pandas into expensive fallbacks or raising errors.
* **Professional Insight**: Add `assert df.index.is_monotonic_increasing` as an automated pipeline test."""))

    # Ex 15
    cells.append(('markdown', """### Exercise 15: Exact Timestamp Slicing with Milliseconds
* **Difficulty**: Advanced
* **Objective**: Slice high-frequency timestamps with sub-second precision.
* **Problem**: Query records between `"2026-01-01 10:00:00.100"` and `"2026-01-01 10:00:00.500"`.
* **Hint**: Pass millisecond strings to `.loc`.
* **Expected Output**: Sub-second rows extracted correctly."""))
    cells.append(('code', """# Exercise 15 Solution
ms_index = pd.date_range("2026-01-01 10:00:00", periods=10, freq="100ms")
hf_df = pd.DataFrame({"tick": np.arange(10)}, index=ms_index)

sub_slice = hf_df.loc["2026-01-01 10:00:00.200":"2026-01-01 10:00:00.600"]
print(f"Ex 15 - Millisecond records extracted: {len(sub_slice)}")
display(sub_slice)
"""))
    cells.append(('markdown', """* **Explanation**: Pandas nanosecond timestamps resolve up to 9 decimal places of precision.
* **Professional Insight**: Ideal for high-frequency trading (HFT) and real-time IoT signal processing."""))

    # Ex 16
    cells.append(('markdown', """### Exercise 16: Calendar DateOffset vs Timedelta
* **Difficulty**: Advanced
* **Objective**: Contrast `DateOffset(months=1)` with `Timedelta(days=30)`.
* **Problem**: Starting on `2026-01-31`, advance 1 month using both methods and compare the resulting calendar date.
* **Hint**: `DateOffset` clamps to Feb 28; `Timedelta` lands in March.
* **Expected Output**: Feb 28 vs March 2."""))
    cells.append(('code', """# Exercise 16 Solution
start_dt = pd.Timestamp("2026-01-31")
res_offset = start_dt + pd.DateOffset(months=1)
res_delta = start_dt + pd.Timedelta(days=30)

print(f"Ex 16 - Starting Date              : {start_dt.date()}")
print(f"Ex 16 - + pd.DateOffset(months=1)  : {res_offset.date()} (Clamps to Feb 28)")
print(f"Ex 16 - + pd.Timedelta(days=30)    : {res_delta.date()} (Overlaps to March 2)")
"""))
    cells.append(('markdown', """* **Explanation**: `DateOffset` respects calendar month lengths, whereas `Timedelta` is a fixed duration of $86400 \\times 30$ seconds.
* **Professional Insight**: Never use `Timedelta(days=30)` for billing renewals or monthly churn cohorts."""))

    # Ex 17
    cells.append(('markdown', """### Exercise 17: Snapping Dates to Month Boundaries
* **Difficulty**: Advanced
* **Objective**: Snap arbitrary mid-month dates to month-end using offsets.
* **Problem**: For a series of mid-month dates, snap each forward to the last calendar day of its respective month.
* **Hint**: Use `+ pd.offsets.MonthEnd(0)`.
* **Expected Output**: Every date transformed to its month-end day."""))
    cells.append(('code', """# Exercise 17 Solution
mid_dates = pd.Series(pd.to_datetime(["2026-01-14", "2026-02-05", "2026-03-22"]))
snapped = mid_dates + pd.offsets.MonthEnd(0)

snap_df = pd.DataFrame({"original": mid_dates, "snapped_month_end": snapped})
print("Ex 17 - Snapped to Month End:")
display(snap_df)
"""))
    cells.append(('markdown', """* **Explanation**: `MonthEnd(0)` snaps an existing date to the end of the current month (or remains unchanged if already on month-end).
* **Professional Insight**: Speeds up calendar alignment when joining mid-month transactions with monthly financial budgets."""))

    # Ex 18
    cells.append(('markdown', """### Exercise 18: Generating Business Day Calendar (`freq='B'`)
* **Difficulty**: Advanced
* **Objective**: Generate a sequence of workdays skipping Saturdays and Sundays.
* **Problem**: Create a 10-day business calendar starting on Friday `2026-01-02` and verify no weekend days exist.
* **Hint**: Use `freq='B'`.
* **Expected Output**: 10 timestamps, all with `dayofweek < 5`."""))
    cells.append(('code', """# Exercise 18 Solution
b_days = pd.date_range("2026-01-02", periods=10, freq="B")
weekend_count = (b_days.dayofweek >= 5).sum()
assert weekend_count == 0
print(f"Ex 18 - 10 Business Days Generated (Weekend count: {weekend_count}):")
print([str(d.date()) for d in b_days])
"""))
    cells.append(('markdown', """* **Explanation**: Frequency `'B'` automatically steps across Saturdays and Sundays.
* **Professional Insight**: Essential for financial equity models where market trading is closed on weekends."""))

    # CATEGORY 3: RESAMPLING (Exercises 19-30)
    cells.append(('markdown', """## 🏷️ Category 3: Resampling & Time Aggregation (Exercises 19–30)"""))

    # Ex 19
    cells.append(('markdown', """### Exercise 19: Downsampling Daily to Weekly Sum
* **Difficulty**: Intermediate
* **Objective**: Resample daily sales to weekly total sales.
* **Problem**: Given 28 days of daily sales, resample to weekly total sales using `freq='W'`.
* **Hint**: `df.resample('W').sum()`.
* **Expected Output**: Exactly 4 weekly rows."""))
    cells.append(('code', """# Exercise 19 Solution
d28 = pd.DataFrame({"sales": np.ones(28) * 100}, index=pd.date_range("2026-01-01", periods=28, freq="D"))
w_sales = d28.resample("W").sum()
print(f"Ex 19 - Resampled weekly rows: {len(w_sales)}")
display(w_sales)
"""))
    cells.append(('markdown', """* **Explanation**: Resampling aggregates daily values into weekly bins anchored to Sunday.
* **Professional Insight**: The first weekly bin may contain fewer than 7 days if Jan 1 is not a Monday."""))

    # Ex 20
    cells.append(('markdown', """### Exercise 20: Weekly Resampling Anchored to Monday (`W-MON`)
* **Difficulty**: Intermediate
* **Objective**: Change the anchoring day of weekly resampling.
* **Problem**: Resample daily data into weekly buckets ending on Mondays.
* **Hint**: Pass `freq='W-MON'`.
* **Expected Output**: Weekly index timestamps all falling on Mondays."""))
    cells.append(('code', """# Exercise 20 Solution
w_mon = d28.resample("W-MON").sum()
assert (w_mon.index.day_name() == "Monday").all()
print("Ex 20 - Resampled to Monday-Anchored Weeks:")
display(w_mon.head(3))
"""))
    cells.append(('markdown', """* **Explanation**: Frequency modifiers like `-MON`, `-FRI` specify which day marks the bin closing boundary.
* **Professional Insight**: Match your weekly anchor to your company's executive reporting cadence."""))

    # Ex 21
    cells.append(('markdown', """### Exercise 21: Daily to Month-End (`ME`) Resampling
* **Difficulty**: Intermediate
* **Objective**: Aggregate daily sales to calendar month ends using modern aliases.
* **Problem**: Aggregate 90 daily records to monthly totals using modern alias `'ME'`.
* **Hint**: Avoid deprecated `'M'`, use `'ME'`.
* **Expected Output**: 3 monthly summary rows."""))
    cells.append(('code', """# Exercise 21 Solution
d90 = pd.DataFrame({"sales": np.ones(90) * 50}, index=pd.date_range("2026-01-01", periods=90, freq="D"))
me_sales = d90.resample("ME").sum()
print("Ex 21 - Monthly Total Sales (ME):")
display(me_sales)
"""))
    cells.append(('markdown', """* **Explanation**: `'ME'` stands for Month-End and places the index timestamp on the final day of the month.
* **Professional Insight**: Modern Pandas deprecates `'M'` in favor of `'ME'` to distinguish from Month-Start `'MS'`."""))

    # Ex 22
    cells.append(('markdown', """### Exercise 22: Multi-Metric Monthly Resampling
* **Difficulty**: Advanced
* **Objective**: Compute multiple aggregation statistics simultaneously during resampling.
* **Problem**: Resample daily data to month-end, computing `sum` and `mean` for sales, and `sum` for orders.
* **Hint**: Pass a dictionary to `.agg()`.
* **Expected Output**: DataFrame with MultiIndex columns."""))
    cells.append(('code', """# Exercise 22 Solution
multi_daily = pd.DataFrame({
    "sales": [100, 200, 300, 400],
    "orders": [2, 4, 5, 8]
}, index=pd.date_range("2026-01-01", periods=4, freq="15D"))

multi_agg = multi_daily.resample("ME").agg({
    "sales": ["sum", "mean"],
    "orders": "sum"
})
print("Ex 22 - Multi-Metric Resampling:")
display(multi_agg)
"""))
    cells.append(('markdown', """* **Explanation**: Dictionary aggregation allows targeting different statistics to different metric columns.
* **Professional Insight**: Always inspect `multi_agg.columns` after multi-metric resampling."""))

    # Ex 23
    cells.append(('markdown', """### Exercise 23: Flattening Hierarchical Resampling Columns
* **Difficulty**: Advanced
* **Objective**: Flatten MultiIndex columns created in Exercise 22 into clean single-level strings.
* **Problem**: Transform `('sales', 'sum')` into `'sales_sum'` cleanly.
* **Hint**: `[f"{c}_{a}" for c, a in df.columns]`.
* **Expected Output**: Clean flat column names."""))
    cells.append(('code', """# Exercise 23 Solution
flat_resampled = multi_agg.copy()
flat_resampled.columns = [f"{col}_{agg}" for col, agg in flat_resampled.columns]
print("Ex 23 - Flattened Column Headers:")
print(flat_resampled.columns.tolist())
display(flat_resampled)
"""))
    cells.append(('markdown', """* **Explanation**: List comprehension string formatting collapses tuple headers into standard identifiers.
* **Professional Insight**: Single-level strings are required before exporting to CSV or relational databases."""))

    # Ex 24
    cells.append(('markdown', """### Exercise 24: Resampling Tick Data to OHLC Financial Bars
* **Difficulty**: Advanced
* **Objective**: Create Open-High-Low-Close (OHLC) financial candlestick data.
* **Problem**: Resample 1-minute stock prices into 5-minute OHLC bars using `.ohlc()`.
* **Hint**: `df['price'].resample('5min').ohlc()`.
* **Expected Output**: Columns `open`, `high`, `low`, `close`."""))
    cells.append(('code', """# Exercise 24 Solution
rng_ohlc = np.random.default_rng(42)
ticks_15 = pd.DataFrame({
    "price": 100.0 + np.cumsum(rng_ohlc.normal(0, 0.5, 15))
}, index=pd.date_range("2026-01-01 09:30", periods=15, freq="min"))

bars_5m = ticks_15["price"].resample("5min").ohlc().round(2)
print("Ex 24 - 5-Minute OHLC Financial Bars:")
display(bars_5m)
"""))
    cells.append(('markdown', """* **Explanation**: `.ohlc()` computes the first (open), maximum (high), minimum (low), and last (close) observation per bin.
* **Professional Insight**: Standard data structure for algorithmic trading and technical market analysis."""))

    # Ex 25
    cells.append(('markdown', """### Exercise 25: Resampling Hourly Transactions with Peak Metric
* **Difficulty**: Advanced
* **Objective**: Find the peak hourly volume for each day during daily downsampling.
* **Problem**: Resample 72 hours of transaction data to daily, calculating total daily volume and peak single-hour volume.
* **Hint**: `agg(total=('tx', 'sum'), peak=('tx', 'max'))`.
* **Expected Output**: Daily metrics including peak hour."""))
    cells.append(('code', """# Exercise 25 Solution
hourly_data = pd.DataFrame({
    "tx": rng_ohlc.integers(10, 80, 72)
}, index=pd.date_range("2026-01-01 00:00", periods=72, freq="h"))

daily_peaks = hourly_data.resample("D").agg(
    total_volume=("tx", "sum"),
    peak_single_hour=("tx", "max")
)
print("Ex 25 - Daily Volume with Peak Hourly Spike:")
display(daily_peaks)
"""))
    cells.append(('markdown', """* **Explanation**: Combining `sum` and `max` allows capacity planners to track both total daily load and burst peak load.
* **Professional Insight**: Peak hourly metrics guide server auto-scaling policies."""))

    # Ex 26
    cells.append(('markdown', """### Exercise 26: Grouped Resampling (`groupby().resample()`)
* **Difficulty**: Advanced
* **Objective**: Downsample multi-entity time series independently.
* **Problem**: Resample a dataset of 2 stores across 60 days to monthly total revenue per store.
* **Hint**: `df.groupby('store').resample('ME')['sales'].sum()`.
* **Expected Output**: MultiIndex Series indexed by `(store, date)`."""))
    cells.append(('code', """# Exercise 26 Solution
multi_store = pd.DataFrame({
    "store": ["Store_1"] * 60 + ["Store_2"] * 60,
    "sales": np.ones(120) * 100
}, index=pd.date_range("2026-01-01", periods=60, freq="D").tolist() * 2)

store_monthly = multi_store.groupby("store").resample("ME")["sales"].sum()
print("Ex 26 - Grouped Monthly Resampling:")
display(store_monthly)
"""))
    cells.append(('markdown', """* **Explanation**: Resampling executes independently within each group partition.
* **Professional Insight**: The result is a MultiIndex Series where Level 0 is the category and Level 1 is the date."""))

    # Ex 27
    cells.append(('markdown', """### Exercise 27: Aggregating with `pd.Grouper` on Flat Columns
* **Difficulty**: Advanced
* **Objective**: Perform calendar frequency aggregation without setting the date as index.
* **Problem**: Use `pd.Grouper(key="order_date", freq="ME")` on a flat DataFrame.
* **Hint**: Pass `pd.Grouper` inside `groupby()`.
* **Expected Output**: Monthly totals grouped on flat table."""))
    cells.append(('code', """# Exercise 27 Solution
flat_orders = pd.DataFrame({
    "order_date": pd.date_range("2026-01-01", periods=90, freq="D"),
    "amount": np.ones(90) * 25
})

grouper_res = flat_orders.groupby(pd.Grouper(key="order_date", freq="ME"))["amount"].sum().reset_index()
print("Ex 27 - pd.Grouper Results:")
display(grouper_res)
"""))
    cells.append(('markdown', """* **Explanation**: `pd.Grouper` enables time bucketing directly on ordinary DataFrame columns.
* **Professional Insight**: Ideal when the DataFrame index is already occupied by a unique order UUID."""))

    # Ex 28
    cells.append(('markdown', """### Exercise 28: Upsampling Monthly Targets to Daily with Forward Fill
* **Difficulty**: Expert
* **Objective**: Upsample low-frequency targets into high-frequency daily values.
* **Problem**: Take 3 monthly budget targets and upsample to daily frequency using `.ffill()`.
* **Hint**: `df.resample('D').ffill()`.
* **Expected Output**: Daily series carrying the monthly target across all days."""))
    cells.append(('code', """# Exercise 28 Solution
monthly_targets = pd.DataFrame({
    "target": [30000, 35000, 40000]
}, index=pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"]))

daily_targets = monthly_targets.resample("D").ffill()
print(f"Ex 28 - Upsampled rows: {len(daily_targets)} (First 5 rows):")
display(daily_targets.head(5))
"""))
    cells.append(('markdown', """* **Explanation**: Upsampling creates intermediate empty timestamps that `.ffill()` propagates forward from the last known value.
* **Professional Insight**: Essential for comparing real-time daily sales against monthly operational quotas."""))

    # Ex 29
    cells.append(('markdown', """### Exercise 29: Upsampling with Linear Interpolation
* **Difficulty**: Expert
* **Objective**: Smoothly interpolate values between coarse timestamps.
* **Problem**: Upsample a weekly sensor measurement to daily frequency using linear interpolation.
* **Hint**: `.resample('D').interpolate(method='linear')`.
* **Expected Output**: Smooth daily progression between weekly points."""))
    cells.append(('code', """# Exercise 29 Solution
weekly_sensor = pd.DataFrame({
    "temp": [20.0, 27.0]
}, index=pd.to_datetime(["2026-01-01", "2026-01-08"]))

daily_interpolated = weekly_sensor.resample("D").interpolate(method="linear").round(2)
print("Ex 29 - Linear Interpolated Daily Temperatures:")
display(daily_interpolated)
"""))
    cells.append(('markdown', """* **Explanation**: Linear interpolation calculates intermediate slope values between known anchor points.
* **Professional Insight**: Prevents abrupt step-function artifacts in physical sensor telemetry."""))

    # Ex 30
    cells.append(('markdown', """### Exercise 30: Custom Resampling Boundary Control (`closed` & `label`)
* **Difficulty**: Expert
* **Objective**: Control whether bin intervals are left-closed or right-closed.
* **Problem**: Resample 10-minute intervals into 30-minute bins, comparing `label='left'` vs `label='right'`.
* **Hint**: Use `closed='right', label='right'`.
* **Expected Output**: Contrasting bin timestamp labels."""))
    cells.append(('code', """# Exercise 30 Solution
ten_min = pd.DataFrame({
    "val": np.arange(6)
}, index=pd.date_range("2026-01-01 00:00", periods=6, freq="10min"))

left_res = ten_min.resample("30min", label="left", closed="left").sum()
right_res = ten_min.resample("30min", label="right", closed="right").sum()

comp_bins = pd.DataFrame({"Left_Labeled": left_res["val"], "Right_Labeled": right_res["val"]})
print("Ex 30 - Resampling Bin Boundary Control:")
display(comp_bins)
"""))
    cells.append(('markdown', """* **Explanation**: `closed` defines which boundary is included; `label` defines which boundary timestamp names the bin.
* **Professional Insight**: Financial reporting typically demands `closed='right', label='right'` for trailing intervals."""))

    # CATEGORY 4: ROLLING, EXPANDING & EWM (Exercises 31-42)
    cells.append(('markdown', """## 🏷️ Category 4: Rolling, Expanding & EWM Windows (Exercises 31–42)"""))

    # Ex 31
    cells.append(('markdown', """### Exercise 31: Simple 7-Day Moving Average
* **Difficulty**: Intermediate
* **Objective**: Compute a standard 7-observation moving average.
* **Problem**: Calculate `rolling(7).mean()` on a series of 14 daily numbers.
* **Hint**: First 6 values will be `NaN`.
* **Expected Output**: Series with 6 NaNs followed by moving averages."""))
    cells.append(('code', """# Exercise 31 Solution
s14 = pd.Series(np.arange(1, 15, dtype=float))
ma7 = s14.rolling(7).mean()
print("Ex 31 - 7-Day Moving Average (Showing NaNs and convergence):")
display(pd.DataFrame({"val": s14, "ma7": ma7}))
"""))
    cells.append(('markdown', """* **Explanation**: A window of size 7 requires 7 observations before emitting its first output.
* **Professional Insight**: Standard metric for removing weekly seasonality from operational charts."""))

    # Ex 32
    cells.append(('markdown', """### Exercise 32: Eliminating Cold-Start NaNs with `min_periods=1`
* **Difficulty**: Intermediate
* **Objective**: Produce valid rolling calculations immediately from row 1.
* **Problem**: Calculate a 7-day rolling average with `min_periods=1` on the same series from Exercise 31.
* **Hint**: Pass `min_periods=1`.
* **Expected Output**: Zero NaNs across all 14 rows."""))
    cells.append(('code', """# Exercise 32 Solution
ma7_min1 = s14.rolling(7, min_periods=1).mean()
assert ma7_min1.isna().sum() == 0
print("Ex 32 - Zero NaNs with min_periods=1:")
display(pd.DataFrame({"val": s14, "ma7_min1": ma7_min1}).head(6))
"""))
    cells.append(('markdown', """* **Explanation**: `min_periods=1` calculates the mean over whatever history is currently available (expanding up to 7).
* **Professional Insight**: Prevents missing values from breaking early dashboard records."""))

    # Ex 33
    cells.append(('markdown', """### Exercise 33: Multi-Horizon Moving Averages (3, 7, 30)
* **Difficulty**: Intermediate
* **Objective**: Build multi-horizon technical trend indicators.
* **Problem**: On a 60-day sales series, compute 3-day, 7-day, and 30-day moving averages in a single pipeline.
* **Hint**: Assign multiple rolling columns.
* **Expected Output**: DataFrame with 3 rolling columns."""))
    cells.append(('code', """# Exercise 33 Solution
s60 = pd.DataFrame({"sales": rng_ohlc.normal(1000, 100, 60)})
s60["ma_3"] = s60["sales"].rolling(3, min_periods=1).mean().round(1)
s60["ma_7"] = s60["sales"].rolling(7, min_periods=1).mean().round(1)
s60["ma_30"] = s60["sales"].rolling(30, min_periods=1).mean().round(1)

print("Ex 33 - Multi-Horizon Moving Averages:")
display(s60.iloc[28:34])
"""))
    cells.append(('markdown', """* **Explanation**: Comparing short-term (MA3) against long-term (MA30) detects momentum shifts and trend reversals.
* **Professional Insight**: Essential features in quantitative algorithmic trading."""))

    # Ex 34
    cells.append(('markdown', """### Exercise 34: Trailing 7-Day Rolling Sum
* **Difficulty**: Intermediate
* **Objective**: Measure rolling cumulative volume.
* **Problem**: Calculate trailing 7-day total revenue using `rolling(7).sum()`.
* **Hint**: `.rolling(7).sum()`.
* **Expected Output**: Column tracking trailing 7-day revenue."""))
    cells.append(('code', """# Exercise 34 Solution
s60["trailing_7d_sum"] = s60["sales"].rolling(7, min_periods=1).sum().round(1)
print("Ex 34 - Trailing 7-Day Rolling Sum:")
display(s60[["sales", "trailing_7d_sum"]].head(5))
"""))
    cells.append(('markdown', """* **Explanation**: Rolling sums measure trailing window capacity or revenue quota progress.
* **Professional Insight**: Useful for rolling safety audits (e.g. total driving hours in trailing 7 days)."""))

    # Ex 35
    cells.append(('markdown', """### Exercise 35: Rolling Standard Deviation & Volatility Bands
* **Difficulty**: Advanced
* **Objective**: Quantify time-series volatility over a moving window.
* **Problem**: Calculate a 7-day rolling std, and construct an upper band at $\text{mean} + 2 \times \text{std}$.
* **Hint**: Use `.rolling(7).std()`.
* **Expected Output**: Volatility and upper threshold columns."""))
    cells.append(('code', """# Exercise 35 Solution
s60["rolling_7_std"] = s60["sales"].rolling(7, min_periods=2).std().round(2)
s60["upper_band"] = (s60["ma_7"] + 2 * s60["rolling_7_std"]).round(2)
print("Ex 35 - Rolling Volatility Bands:")
display(s60[["sales", "ma_7", "rolling_7_std", "upper_band"]].iloc[6:11])
"""))
    cells.append(('markdown', """* **Explanation**: Rolling volatility measures market instability and dynamically adjusts anomaly thresholds.
* **Professional Insight**: This is the exact foundation of Bollinger Bands in technical finance."""))

    # Ex 36
    cells.append(('markdown', """### Exercise 36: Observation Rolling vs Time-Based Rolling (`'7D'`)
* **Difficulty**: Advanced
* **Objective**: Distinguish between row-based and duration-based rolling windows.
* **Problem**: Given business days (missing weekends), compute `rolling(5)` and `rolling('5D')` and demonstrate where they diverge.
* **Hint**: `rolling('5D')` uses calendar duration; `rolling(5)` uses 5 rows.
* **Expected Output**: Different outputs following the weekend gap."""))
    cells.append(('code', """# Exercise 36 Solution
b_dates = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]) # Fri, Mon, Tue, Wed, Thu
b_series = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0], index=b_dates)

comp_win = pd.DataFrame({
    "val": b_series,
    "row_rolling_3": b_series.rolling(3).mean(),
    "time_rolling_3D": b_series.rolling("3D").mean()
})
print("Ex 36 - Row-based vs Calendar-Duration Rolling:")
display(comp_win)
"""))
    cells.append(('markdown', """* **Explanation**: On Monday Jan 5, `rolling('3D')` only looks back 3 calendar days (Jan 2 to Jan 5), whereas `rolling(3)` reaches further back into history to grab 3 rows.
* **Professional Insight**: Use time-based strings (`'7D'`) when processing datasets with irregular gaps or missing days."""))

    # Ex 37
    cells.append(('markdown', """### Exercise 37: Expanding Window Mean (Cumulative Historical Baseline)
* **Difficulty**: Advanced
* **Objective**: Track lifetime average performance up to the current moment.
* **Problem**: Calculate `expanding().mean()` on daily sales.
* **Hint**: Use `.expanding().mean()`.
* **Expected Output**: Expanding average smoothing toward the global mean."""))
    cells.append(('code', """# Exercise 37 Solution
s60["expanding_mean"] = s60["sales"].expanding().mean().round(2)
print("Ex 37 - Expanding Historical Baseline:")
display(s60[["sales", "expanding_mean"]].head(6))
"""))
    cells.append(('markdown', """* **Explanation**: Expanding windows incorporate all data from time 0 up to time $t$.
* **Professional Insight**: Serves as a dynamic historical benchmark without future leakage."""))

    # Ex 38
    cells.append(('markdown', """### Exercise 38: Expanding Sum vs Specialized `cumsum()`
* **Difficulty**: Advanced
* **Objective**: Verify equivalence and measure performance gains of `cumsum()`.
* **Problem**: Compare `expanding().sum()` with `cumsum()` on 50,000 values.
* **Hint**: Use `assert np.allclose()`.
* **Expected Output**: Numerical identity confirmed with `cumsum()` executing faster."""))
    cells.append(('code', """# Exercise 38 Solution
big_series = pd.Series(rng_ohlc.normal(10, 2, 50000))

t0 = time.perf_counter()
res_exp = big_series.expanding().sum()
t_exp = time.perf_counter() - t0

t0 = time.perf_counter()
res_cum = big_series.cumsum()
t_cum = time.perf_counter() - t0

assert np.allclose(res_exp.values, res_cum.values)
print(f"Ex 38 - expanding().sum() time: {t_exp*1000:.2f} ms")
print(f"Ex 38 - cumsum() time         : {t_cum*1000:.2f} ms")
print(f"Ex 38 - cumsum speedup        : {t_exp / t_cum:.2f}x faster")
"""))
    cells.append(('markdown', """* **Explanation**: `cumsum()` executes dedicated C-level vector loops, avoiding Python window iterator overhead.
* **Professional Insight**: Always prefer `cumsum()`, `cummax()`, and `cummin()` over generic expanding calls when calculating sums or extremes."""))

    # Ex 39
    cells.append(('markdown', """### Exercise 39: All-Time High & Peak Drawdown Percentage
* **Difficulty**: Advanced
* **Objective**: Calculate running peak and trailing percentage decline.
* **Problem**: Using `cummax()`, calculate running peak sales and percentage drawdown from the peak.
* **Hint**: `drawdown = (sales - peak) / peak * 100`.
* **Expected Output**: Columns showing peak and drawdown."""))
    cells.append(('code', """# Exercise 39 Solution
dd_demo = pd.DataFrame({"sales": [100, 120, 110, 90, 130, 125]})
dd_demo["peak_sales"] = dd_demo["sales"].cummax()
dd_demo["drawdown_pct"] = np.round(((dd_demo["sales"] - dd_demo["peak_sales"]) / dd_demo["peak_sales"]) * 100, 2)

print("Ex 39 - All-Time High and Drawdown Analysis:")
display(dd_demo)
"""))
    cells.append(('markdown', """* **Explanation**: Drawdown tracks the decline from the historical high-water mark.
* **Professional Insight**: Critical metric in risk management and portfolio stress-testing."""))

    # Ex 40
    cells.append(('markdown', """### Exercise 40: Running Floor with `cummin()`
* **Difficulty**: Advanced
* **Objective**: Maintain a running record of historical minimums.
* **Problem**: Track the lowest observed price up to each point in time.
* **Hint**: Use `df['price'].cummin()`.
* **Expected Output**: Non-increasing running minimum column."""))
    cells.append(('code', """# Exercise 40 Solution
prices = pd.DataFrame({"price": [45.0, 42.0, 43.5, 39.0, 41.0, 38.5]})
prices["historical_floor"] = prices["price"].cummin()
print("Ex 40 - Running Floor Price:")
display(prices)
"""))
    cells.append(('markdown', """* **Explanation**: `cummin()` monotonically decreases or remains constant, locking in new historical lows.
* **Professional Insight**: Used in procurement analytics to monitor commodity cost baselines."""))

    # Ex 41
    cells.append(('markdown', """### Exercise 41: Exponential Moving Average (`ewm`) with Span
* **Difficulty**: Expert
* **Objective**: Apply recency-weighted exponential smoothing.
* **Problem**: Calculate an Exponential Moving Average using `ewm(span=7)`.
* **Hint**: `df['sales'].ewm(span=7, adjust=False).mean()`.
* **Expected Output**: Smoothed EMA reacting faster to recent changes than SMA."""))
    cells.append(('code', """# Exercise 41 Solution
ema_demo = pd.DataFrame({"sales": [10, 10, 10, 50, 10, 10]})
ema_demo["sma_3"] = ema_demo["sales"].rolling(3).mean().round(2)
ema_demo["ema_span3"] = ema_demo["sales"].ewm(span=3, adjust=False).mean().round(2)

print("Ex 41 - EMA vs SMA Reaction to Spike:")
display(ema_demo)
"""))
    cells.append(('markdown', """* **Explanation**: EMA assigns exponential decaying weight to older points, providing immediate responsiveness to new signals.
* **Professional Insight**: Preferred in machine learning feature engineering because it has no hard cutoff window boundary."""))

    # Ex 42
    cells.append(('markdown', """### Exercise 42: Grouped Rolling Windows via `groupby().transform()`
* **Difficulty**: Expert
* **Objective**: Compute rolling averages across multiple entities without index corruption.
* **Problem**: Calculate a 3-day rolling sales average within each customer segment, keeping output aligned to original rows.
* **Hint**: `df.groupby('segment')['sales'].transform(lambda s: s.rolling(3, min_periods=1).mean())`.
* **Expected Output**: Aligned column with segment-specific rolling averages."""))
    cells.append(('code', """# Exercise 42 Solution
seg_data = pd.DataFrame({
    "segment": ["Retail", "Retail", "Retail", "B2B", "B2B", "B2B"],
    "date": pd.date_range("2026-01-01", periods=3, freq="D").tolist() * 2,
    "sales": [100.0, 120.0, 140.0, 1000.0, 1200.0, 1400.0]
}).sort_values(["segment", "date"]).reset_index(drop=True)

seg_data["segment_rolling_avg"] = (
    seg_data.groupby("segment")["sales"]
    .transform(lambda s: s.rolling(3, min_periods=1).mean().round(2))
)
print("Ex 42 - Grouped Rolling Windows:")
display(seg_data)
"""))
    cells.append(('markdown', """* **Explanation**: `transform()` applies the rolling window independently per group and broadcasts the result back into original row order.
* **Professional Insight**: Always verify data is sorted by entity and date before executing grouped rolling transforms."""))

    # CATEGORY 5: LAG, LEAD & DIFFERENCE (Exercises 43-50)
    cells.append(('markdown', """## 🏷️ Category 5: Shifts, Lags, Leads & Rates (Exercises 43–50)"""))

    # Ex 43
    cells.append(('markdown', """### Exercise 43: Constructing Autoregressive Lag-1 (`shift(1)`)
* **Difficulty**: Intermediate
* **Objective**: Create yesterday's value as a predictive feature.
* **Problem**: Shift a sales series forward by 1 period so row $t$ contains sales from $t-1$.
* **Hint**: `df['sales'].shift(1)`.
* **Expected Output**: First value is NaN, subsequent values lagged by 1."""))
    cells.append(('code', """# Exercise 43 Solution
ts_mini = pd.DataFrame({"sales": [100, 110, 125, 140]}, index=pd.date_range("2026-01-01", periods=4, freq="D"))
ts_mini["lag_1"] = ts_mini["sales"].shift(1)
print("Ex 43 - Autoregressive Lag 1:")
display(ts_mini)
"""))
    cells.append(('markdown', """* **Explanation**: `shift(1)` moves values down by 1 row, making past observations available to the current row.
* **Professional Insight**: Lag 1 is typically the single most important numerical feature in time-series tabular modeling."""))

    # Ex 44
    cells.append(('markdown', """### Exercise 44: Seasonal Weekly Lag-7 (`shift(7)`)
* **Difficulty**: Intermediate
* **Objective**: Capture 7-day cyclical seasonality.
* **Problem**: Construct a 7-day lag feature on a 14-day sales series.
* **Hint**: `df['sales'].shift(7)`.
* **Expected Output**: 7 NaNs followed by values from exactly one week prior."""))
    cells.append(('code', """# Exercise 44 Solution
ts_14d = pd.DataFrame({"sales": np.arange(10, 24)}, index=pd.date_range("2026-01-01", periods=14, freq="D"))
ts_14d["lag_7"] = ts_14d["sales"].shift(7)
print("Ex 44 - Seasonal Weekly Lag 7:")
display(ts_14d.iloc[5:10])
"""))
    cells.append(('markdown', """* **Explanation**: Comparing today's sales to the same weekday last week eliminates day-of-week noise.
* **Professional Insight**: In retail, Sunday sales should be compared to last Sunday, not Saturday."""))

    # Ex 45
    cells.append(('markdown', """### Exercise 45: Lead Feature Construction for Forecasting Target
* **Difficulty**: Advanced
* **Objective**: Build tomorrow's sales as the supervised machine learning target.
* **Problem**: Use `shift(-1)` to create a `target_next_day` column on a sales series.
* **Hint**: `df['sales'].shift(-1)`.
* **Expected Output**: Final row is NaN; all other rows contain the subsequent day's sales."""))
    cells.append(('code', """# Exercise 45 Solution
ts_mini["target_next_day"] = ts_mini["sales"].shift(-1)
print("Ex 45 - Supervised Target via Lead Feature:")
display(ts_mini)
"""))
    cells.append(('markdown', """* **Explanation**: A negative shift brings future values into the current row to act as the ground-truth prediction target $y$.
* **Professional Insight**: Drop the final row (`dropna()`) before training, as tomorrow's actual value is not yet known."""))

    # Ex 46
    cells.append(('markdown', """### Exercise 46: Detecting Accidental Future Leakage
* **Difficulty**: Advanced
* **Objective**: Audit feature matrices for illegal future information.
* **Problem**: Given a candidate feature column, verify that it does not have a correlation with future target greater than 0.999.
* **Hint**: Check if feature is identical to `target`.
* **Expected Output**: Confirmation that feature matrix is leak-free."""))
    cells.append(('code', """# Exercise 46 Solution
rng_ex46 = np.random.default_rng(42)
sales_seq = rng_ex46.normal(100, 15, 20)
candidate_features = pd.DataFrame({
    "sales": sales_seq,
    "feat_yesterday": pd.Series(sales_seq).shift(1),
    "feat_leaking_tomorrow": pd.Series(sales_seq).shift(-1),
    "target_tomorrow": pd.Series(sales_seq).shift(-1)
})

# Audit check: Detect which feature perfectly leaks target_tomorrow
corr_with_target = candidate_features.corr()["target_tomorrow"]
is_yesterday_leaking = bool(corr_with_target["feat_yesterday"] > 0.9999)
is_tomorrow_leaking = bool(corr_with_target["feat_leaking_tomorrow"] > 0.9999)

print("Ex 46 - Feature Audit:")
print(f"  * feat_yesterday leakage flag       : {is_yesterday_leaking} (corr: {corr_with_target['feat_yesterday']:.3f})")
print(f"  * feat_leaking_tomorrow leakage flag: {is_tomorrow_leaking} (corr: {corr_with_target['feat_leaking_tomorrow']:.3f})")
assert not is_yesterday_leaking, "Past lag should not perfectly correlate with future target"
assert is_tomorrow_leaking, "Lead feature correctly trapped as future leakage"
"""))
    cells.append(('markdown', """* **Explanation**: Accidental inclusion of lead features or future rolling statistics manifests as unrealistically high correlations ($r = 1.0$) with the prediction target.
* **Professional Insight**: Automated CI/CD feature audit pipelines flag any feature with $|r| > 0.98$ against the target for manual inspection."""))

    # Ex 47
    cells.append(('markdown', """### Exercise 47: Day-over-Day Percentage Change (`pct_change()`)
* **Difficulty**: Advanced
* **Objective**: Calculate relative rate of change.
* **Problem**: Compute Day-over-Day (DoD) growth percentage on daily revenue.
* **Hint**: `df['sales'].pct_change() * 100`.
* **Expected Output**: Series of percentage changes."""))
    cells.append(('code', """# Exercise 47 Solution
ts_mini["dod_pct"] = np.round(ts_mini["sales"].pct_change() * 100, 2)
print("Ex 47 - Day-over-Day Growth %:")
display(ts_mini[["sales", "dod_pct"]])
"""))
    cells.append(('markdown', """* **Explanation**: `pct_change()` computes $(x_t - x_{t-1}) / x_{t-1}$.
* **Professional Insight**: Handle zero denominators by replacing `inf` with `np.nan` before modeling."""))

    # Ex 48
    cells.append(('markdown', """### Exercise 48: First Differencing for Stationarity (`diff(1)`)
* **Difficulty**: Advanced
* **Objective**: Remove linear trend via differencing.
* **Problem**: Compute first difference ($x_t - x_{t-1}$) on a linearly trending series.
* **Hint**: `df['sales'].diff(1)`.
* **Expected Output**: Stationary constant difference series."""))
    cells.append(('code', """# Exercise 48 Solution
linear_trend = pd.Series([100, 110, 120, 130, 140])
diff_1 = linear_trend.diff(1)
print("Ex 48 - Differenced Series (Stationary Constant):")
print(diff_1.dropna().tolist())
assert (diff_1.dropna() == 10).all()
"""))
    cells.append(('markdown', """* **Explanation**: Differencing removes trend components, converting non-stationary series into stationary inputs for ARIMA/SARIMAX models.
* **Professional Insight**: Second differencing (`diff(2)`) removes acceleration/quadratic trends."""))

    # Ex 49
    cells.append(('markdown', """### Exercise 49: Grouped Entity Lag Separation
* **Difficulty**: Expert
* **Objective**: Prevent cross-entity lag contamination.
* **Problem**: Compute 1-day lag on a panel dataset with two stores, ensuring Store 2's first row is `NaN`.
* **Hint**: `df.groupby('store')['sales'].shift(1)`.
* **Expected Output**: Store 2 row 1 must be NaN."""))
    cells.append(('code', """# Exercise 49 Solution
panel_test = pd.DataFrame({
    "store": ["A", "A", "B", "B"],
    "sales": [10, 20, 100, 200]
})
panel_test["grouped_lag_1"] = panel_test.groupby("store")["sales"].shift(1)
print("Ex 49 - Correctly Separated Grouped Lag:")
display(panel_test)
assert pd.isna(panel_test.loc[2, "grouped_lag_1"])
"""))
    cells.append(('markdown', """* **Explanation**: Without grouping, row 2 (Store B) would erroneously receive 20 (Store A) as its lag.
* **Professional Insight**: Cross-entity lag bleeding is one of the most common silent bugs in production feature pipelines."""))

    # Ex 50
    cells.append(('markdown', """### Exercise 50: Month-over-Month Revenue Growth
* **Difficulty**: Expert
* **Objective**: Construct corporate MoM growth financial reporting.
* **Problem**: On monthly revenue data, calculate absolute dollar change and percentage growth rate.
* **Hint**: Combine `diff(1)` and `pct_change()`.
* **Expected Output**: Clean MoM financial table."""))
    cells.append(('code', """# Exercise 50 Solution
monthly_rev_demo = pd.DataFrame({
    "revenue": [50000.0, 58000.0, 55000.0, 62000.0]
}, index=pd.date_range("2026-01-01", periods=4, freq="ME"))

monthly_rev_demo["abs_change"] = monthly_rev_demo["revenue"].diff(1)
monthly_rev_demo["growth_pct"] = np.round(monthly_rev_demo["revenue"].pct_change(1) * 100, 2)
print("Ex 50 - MoM Financial Table:")
display(monthly_rev_demo)
"""))
    cells.append(('markdown', """* **Explanation**: Executive leadership requires both absolute dollar gain and relative percentage velocity.
* **Professional Insight**: Highlight negative percentage growth months with visual formatting or alert triggers."""))

    # CATEGORY 6: TIME-BASED FEATURE ENGINEERING (Exercises 51-60)
    cells.append(('markdown', """## 🏷️ Category 6: Time-Based Feature Engineering (Exercises 51–60)"""))

    # Ex 51
    cells.append(('markdown', """### Exercise 51: Weekend Binary Indicator
* **Difficulty**: Intermediate
* **Objective**: Engineer weekend flags from dates.
* **Problem**: Create a boolean column indicating whether a date falls on Saturday or Sunday.
* **Hint**: `df['date'].dt.dayofweek >= 5`.
* **Expected Output**: Boolean series with True on weekends."""))
    cells.append(('code', """# Exercise 51 Solution
cal_week = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=7, freq="D")})
cal_week["day_name"] = cal_week["date"].dt.day_name()
cal_week["is_weekend"] = cal_week["date"].dt.dayofweek >= 5
print("Ex 51 - Weekend Binary Indicator:")
display(cal_week[["date", "day_name", "is_weekend"]])
"""))
    cells.append(('markdown', """* **Explanation**: Day of week runs from 0 (Monday) to 6 (Sunday), so $\\ge 5$ isolates weekends.
* **Professional Insight**: Weekend indicators capture structural demand differences in B2C and retail models."""))

    # Ex 52
    cells.append(('markdown', """### Exercise 52: Cyclical Sine & Cosine Day-of-Week Encoding
* **Difficulty**: Advanced
* **Objective**: Preserve circular calendar topology for neural networks and linear models.
* **Problem**: Transform integer day-of-week (0-6) into cyclical `sin` and `cos` coordinates.
* **Hint**: $\\sin(2\\pi \\times \\text{dow} / 7)$ and $\\cos(2\\pi \\times \\text{dow} / 7)$.
* **Expected Output**: Continuous cyclical features where Sunday (6) is adjacent to Monday (0)."""))
    cells.append(('code', """# Exercise 52 Solution
dow = cal_week["date"].dt.dayofweek
cal_week["sin_dow"] = np.round(np.sin(2 * np.pi * dow / 7), 3)
cal_week["cos_dow"] = np.round(np.cos(2 * np.pi * dow / 7), 3)

print("Ex 52 - Cyclical Day-of-Week Encoding:")
display(cal_week[["day_name", "sin_dow", "cos_dow"]])
"""))
    cells.append(('markdown', """* **Explanation**: Linear models see 0 (Monday) and 6 (Sunday) as maximally distant. Cyclical encoding places them adjacent on a 2D unit circle.
* **Professional Insight**: Essential feature preprocessing for XGBoost, LightGBM, and neural networks."""))

    # Ex 53
    cells.append(('markdown', """### Exercise 53: Cyclical Hour-of-Day Encoding
* **Difficulty**: Advanced
* **Objective**: Encode 24-hour diurnal cycle cyclically.
* **Problem**: Given hourly timestamps, generate `sin_hour` and `cos_hour` using 24-hour period.
* **Hint**: Period is 24.
* **Expected Output**: Cyclical coordinates for 23:00 and 00:00 showing close proximity."""))
    cells.append(('code', """# Exercise 53 Solution
hours_s = pd.Series([22, 23, 0, 1])
sin_h = np.round(np.sin(2 * np.pi * hours_s / 24), 3)
cos_h = np.round(np.cos(2 * np.pi * hours_s / 24), 3)

print("Ex 53 - Hour 23 vs Hour 0 Proximity:")
display(pd.DataFrame({"hour": hours_s, "sin": sin_h, "cos": cos_h}))
"""))
    cells.append(('markdown', """* **Explanation**: Hour 23 (11 PM) and Hour 0 (midnight) are only 1 hour apart, correctly reflected by their cyclical coordinates.
* **Professional Insight**: Standard preprocessing for server load forecasting and electricity grid prediction."""))

    # Ex 54
    cells.append(('markdown', """### Exercise 54: Customer Tenure (Days Since First Purchase)
* **Difficulty**: Advanced
* **Objective**: Measure customer relationship duration.
* **Problem**: On an order log, compute each customer's tenure in days at the time of each order.
* **Hint**: Subtract customer's first purchase date from the current order date.
* **Expected Output**: Monotonically increasing tenure in days per customer."""))
    cells.append(('code', """# Exercise 54 Solution
cust_orders = pd.DataFrame({
    "customer": ["C1", "C1", "C2", "C2"],
    "date": pd.to_datetime(["2026-01-01", "2026-01-20", "2026-02-01", "2026-02-15"])
})
first_purchases = cust_orders.groupby("customer")["date"].transform("min")
cust_orders["tenure_days"] = (cust_orders["date"] - first_purchases).dt.days

print("Ex 54 - Customer Tenure Feature:")
display(cust_orders)
"""))
    cells.append(('markdown', """* **Explanation**: Measures how long a customer has been active with the brand at the moment of transaction.
* **Professional Insight**: Customer lifetime value (LTV) models heavily weight customer tenure."""))

    # Ex 55
    cells.append(('markdown', """### Exercise 55: Customer Recency Calculation
* **Difficulty**: Advanced
* **Objective**: Calculate days elapsed since last purchase relative to an analytical snapshot date.
* **Problem**: Given a snapshot date of `2026-03-31`, compute recency for each customer.
* **Hint**: `snapshot_date - max_purchase_date`.
* **Expected Output**: Single recency integer per customer."""))
    cells.append(('code', """# Exercise 55 Solution
snap = pd.Timestamp("2026-03-31")
recency_df = cust_orders.groupby("customer")["date"].max().to_frame(name="last_order")
recency_df["recency_days"] = (snap - recency_df["last_order"]).dt.days

print("Ex 55 - Customer Recency Snapshot:")
display(recency_df)
"""))
    cells.append(('markdown', """* **Explanation**: Recency is the primary predictor of future customer churn.
* **Professional Insight**: Customers with high recency (> 90 days) should be flagged for win-back campaigns."""))

    # Ex 56
    cells.append(('markdown', """### Exercise 56: Customer Inter-Arrival Time
* **Difficulty**: Advanced
* **Objective**: Measure cadence between sequential customer purchases.
* **Problem**: Compute the number of days elapsed between sequential orders for each customer.
* **Hint**: `df.groupby('customer')['date'].diff().dt.days`.
* **Expected Output**: First order is NaN, subsequent orders show days elapsed."""))
    cells.append(('code', """# Exercise 56 Solution
cust_orders["days_since_prev"] = cust_orders.groupby("customer")["date"].diff().dt.days
print("Ex 56 - Inter-Arrival Days:")
display(cust_orders)
"""))
    cells.append(('markdown', """* **Explanation**: Captures purchasing frequency acceleration or deceleration.
* **Professional Insight**: If inter-arrival times double, churn probability increases dramatically."""))

    # Ex 57
    cells.append(('markdown', """### Exercise 57: Timezone Localization to UTC
* **Difficulty**: Advanced
* **Objective**: Convert naive timestamps into UTC-aware timestamps.
* **Problem**: Localize naive system logs to UTC and verify timezone metadata.
* **Hint**: `df['date'].dt.tz_localize('UTC')`.
* **Expected Output**: Datetime Series with `UTC` timezone."""))
    cells.append(('code', """# Exercise 57 Solution
naive_s = pd.Series(pd.date_range("2026-01-01", periods=3, freq="D"))
utc_s = naive_s.dt.tz_localize("UTC")
print(f"Ex 57 - Localized to: {utc_s.dt.tz}")
display(utc_s)
"""))
    cells.append(('markdown', """* **Explanation**: Localization attaches timezone metadata without altering the clock time.
* **Professional Insight**: All timestamps in cloud databases should be normalized to UTC."""))

    # Ex 58
    cells.append(('markdown', """### Exercise 58: Timezone Conversion to US Eastern
* **Difficulty**: Advanced
* **Objective**: Convert UTC timestamps to local timezone with daylight saving adjustment.
* **Problem**: Convert the UTC timestamps from Exercise 57 to `'America/New_York'`.
* **Hint**: `.dt.tz_convert('America/New_York')`.
* **Expected Output**: Timestamps with `-05:00` Eastern Standard Time offset."""))
    cells.append(('code', """# Exercise 58 Solution
ny_s = utc_s.dt.tz_convert("America/New_York")
print(f"Ex 58 - Converted to NY: {ny_s.dt.tz}")
display(ny_s)
"""))
    cells.append(('markdown', """* **Explanation**: `tz_convert` adjusts the clock hour according to the target timezone's UTC offset.
* **Professional Insight**: Never apply `tz_localize` to a series that is already timezone-aware."""))

    # Ex 59
    cells.append(('markdown', """### Exercise 59: Reindexing Against Complete Calendar
* **Difficulty**: Expert
* **Objective**: Expose missing calendar dates by reindexing against `pd.date_range()`.
* **Problem**: Given a daily dataset missing Jan 3, reindex against full Jan 1 to Jan 5 range and flag imputed rows.
* **Hint**: `df.reindex(full_calendar)`.
* **Expected Output**: Jan 3 row exposed with NaN values."""))
    cells.append(('code', """# Exercise 59 Solution
sparse_data = pd.DataFrame({"sales": [10, 20, 40, 50]}, index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-05"]))
full_axis = pd.date_range("2026-01-01", "2026-01-05", freq="D")

reindexed = sparse_data.reindex(full_axis)
reindexed["was_missing"] = reindexed["sales"].isna()
print("Ex 59 - Exposed Missing Date Gap:")
display(reindexed)
"""))
    cells.append(('markdown', """* **Explanation**: Reindexing expands the DataFrame coordinate axis, inserting NaNs where dates were skipped.
* **Professional Insight**: Critical preliminary step before computing time-series autocorrelation or rolling windows."""))

    # Ex 60
    cells.append(('markdown', """### Exercise 60: Leak-Free Chronological Train/Test Temporal Split
* **Difficulty**: Expert
* **Objective**: Partition time-series data without future information leakage.
* **Problem**: Split a 100-day dataset into 80% train and 20% test chronologically, asserting zero overlap.
* **Hint**: Slice using integer index threshold or calendar date cutoff.
* **Expected Output**: Train set completely precedes test set in time."""))
    cells.append(('code', """# Exercise 60 Solution
all_100d = pd.DataFrame({"sales": rng_ohlc.normal(500, 50, 100)}, index=pd.date_range("2026-01-01", periods=100, freq="D"))

split_idx = int(len(all_100d) * 0.8)
split_date = all_100d.index[split_idx]

train_set = all_100d.loc[:split_date]
test_set = all_100d.loc[split_date + pd.Timedelta(days=1):]

print(f"Ex 60 - Chronological Split Date : {split_date.date()}")
print(f"Ex 60 - Train Dates               : {train_set.index.min().date()} to {train_set.index.max().date()} ({len(train_set)} rows)")
print(f"Ex 60 - Test Dates                : {test_set.index.min().date()} to {test_set.index.max().date()} ({len(test_set)} rows)")
assert train_set.index.max() < test_set.index.min()
print("Verification Succeeded: Zero leakage, train strictly precedes test.")
"""))
    cells.append(('markdown', """* **Explanation**: Chronological splitting mirrors production reality: the model trains on the past to predict an unseen future.
* **Professional Insight**: Never use random k-fold cross-validation on time-series problems. Use `TimeSeriesSplit`."""))

    return cells
