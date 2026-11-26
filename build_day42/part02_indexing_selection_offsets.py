"""
part02_indexing_selection_offsets.py - Week 6 Day 42
Sections 10-15: Datetime Index, Time-Based Selection & Slicing,
Time-Based Filtering vs Boolean Masking, Datetime Sorting & Monotonicity,
Date Offsets (pd.DateOffset), and Modern Frequency Aliases.
"""

def get_cells():
    cells = []

    # Section 10: Datetime Index
    cells.append(('markdown', """---

## 📌 10. The DatetimeIndex: Structural Architecture & Speed

### Concept & Why It Matters
When a `datetime64[ns]` column is promoted to the index (`df.set_index("date")`), Pandas promotes the DataFrame's coordinate system into a **`pd.DatetimeIndex`**.

### Architectural Advantages:
1. **Partial-String Indexing**: You can query entire years (`df.loc["2026"]`), entire months (`df.loc["2026-02"]`), or date slices (`df.loc["2026-01-15":"2026-02-20"]`) using intuitive string syntax.
2. **High-Performance Binary Search**: When the index is monotonically increasing (`df.index.is_monotonic_increasing`), slicing runs in $O(\log N)$ time rather than full $O(N)$ table scans.
3. **Native Resampling**: Resampling (`df.resample()`) natively requires a `DatetimeIndex` (or an explicit `on=` argument).
4. **Time-Aware Rolling**: Duration-based rolling windows (such as `rolling("7D")`) require an explicit, monotonic DatetimeIndex.

Let's inspect the creation and properties of a `DatetimeIndex`."""))

    cells.append(('code', """rng = np.random.default_rng(101)

# Generate 180 consecutive daily timestamps
dates = pd.date_range(start="2026-01-01", periods=180, freq="D")
sales_values = np.round(rng.normal(loc=12000, scale=1500, size=180), 2)
transactions = rng.integers(low=150, high=350, size=180)

# Build DataFrame with DatetimeIndex
ts_df = pd.DataFrame({
    "sales": sales_values,
    "transactions": transactions
}, index=dates)
ts_df.index.name = "date"

print("=== DATETIMEINDEX STRUCTURAL METADATA ===")
print(f"Index Type       : {type(ts_df.index)}")
print(f"Index Dtype      : {ts_df.index.dtype}")
print(f"Index Length     : {len(ts_df.index)}")
print(f"Monotonic Ascending? : {ts_df.index.is_monotonic_increasing}")
print(f"Has Inferred Freq?   : {ts_df.index.freqstr}")
print("\\nFirst 5 Records:")
display(ts_df.head(5))"""))

    # Section 11: Time-Based Selection
    cells.append(('markdown', """---

## ✂️ 11. Time-Based Selection & Partial-String Slicing

### Concept & Syntax
With a sorted `DatetimeIndex`, Pandas supports **partial-string indexing**. You do not need to construct explicit start-and-end datetime objects.

### Selection Patterns:
* **Entire Year**: `df.loc["2026"]` — retrieves all timestamps in calendar year 2026.
* **Entire Month**: `df.loc["2026-02"]` — retrieves all timestamps in February 2026.
* **Exact Single Day**: `df.loc["2026-02-14"]` — retrieves rows for February 14th.
* **Closed Date Slice**: `df.loc["2026-01-15":"2026-02-15"]` — slices from Jan 15 up to and including Feb 15 (**both endpoints are inclusive** in label slicing).
* **Multi-Month Range**: `df.loc["2026-01":"2026-03"]` — slices from the first millisecond of January to the final millisecond of March.

Let's execute each of these selection modes."""))

    cells.append(('code', """# 1. Select an entire month (February 2026)
feb_data = ts_df.loc["2026-02"]
print(f"February rows returned: {len(feb_data)} (from {feb_data.index.min().date()} to {feb_data.index.max().date()})")

# 2. Slice across month boundary (Jan 25, 2026 to Feb 5, 2026)
slice_data = ts_df.loc["2026-01-25":"2026-02-05"]
print(f"Cross-month slice rows: {len(slice_data)}")

# 3. Single day lookup
single_day = ts_df.loc["2026-03-15"]

print("\\nSample of cross-month slice:")
display(slice_data.head(6))"""))

    # Section 12: Time-Based Filtering
    cells.append(('markdown', """---

## ⚖️ 12. Time-Based Filtering: `.loc[]` Slicing vs Boolean Conditions

### Concept & Comparison
There are two primary ways to restrict time ranges in Pandas:
1. **DatetimeIndex Label Slicing**: `df.loc["2026-01-01":"2026-01-31"]`
2. **Boolean Column Masking**: `df[(df["date"] >= "2026-01-01") & (df["date"] <= "2026-01-31")]`

### Decision Matrix:
| Feature | DatetimeIndex `.loc[]` Slicing | Boolean Column Masking |
| :--- | :--- | :--- |
| **Prerequisite** | Column must be the index and sorted | Operates on any regular column |
| **Syntax Brevity** | Very clean (`"2026-01"`) | Verbose (`(col >= a) & (col <= b)`) |
| **Time Complexity** | $O(\log N)$ binary search on sorted index | $O(N)$ full table scan |
| **Endpoint Inclusion** | Both slice endpoints inclusive | Explicit (`>=` vs `>`, `<=` vs `<`) |
| **Multiple Entities** | Difficult if index has non-unique timestamps | Easy with composite boolean filters |

Let's compare them in performance and behavior."""))

    cells.append(('code', """# Reset index to create a standard column for benchmarking comparison
flat_df = ts_df.reset_index()

# 1. Label-based selection via DatetimeIndex
slice_result = ts_df.loc["2026-02-01":"2026-02-28"]

# 2. Boolean masking on flat column
mask_result = flat_df[(flat_df["date"] >= "2026-02-01") & (flat_df["date"] <= "2026-02-28")]

# Verify identity of extracted data
assert len(slice_result) == len(mask_result)
assert np.allclose(slice_result["sales"].values, mask_result["sales"].values)
print(f"Verified: Both approaches extracted {len(slice_result)} rows identically.")
print(f"Slice Result Total Sales: ${slice_result['sales'].sum():,.2f}")"""))

    # Section 13: Datetime Sorting
    cells.append(('markdown', """---

## 🌪️ 13. Datetime Sorting: Why Chronological Order is Paramount

### Concept & Production Pitfall
In relational databases or event streams (Kafka, Kinesis), records frequently arrive out-of-order due to network latency, retry queues, or distributed worker partitions.
Operating on an unsorted temporal Series causes:
1. **Silent Slicing Failures**: `df.loc["2026-01-01":"2026-01-31"]` on an unsorted index can raise a `KeyError` or return truncated, incorrect rows!
2. **Corrupted Rolling Windows**: Rolling windows assume row $i$ immediately follows row $i-1$ in time. If shuffled, rolling statistics calculate moving averages across chaotic jumps in history.
3. **False Lag Signals**: `shift(1)` will fetch the row above, which is not the previous day!

Always guarantee monotonicity before temporal calculations:
```python
df = df.sort_index()  # if DatetimeIndex
df = df.sort_values("date")  # if regular column
```

Let's witness the slicing trap on an unsorted index."""))

    cells.append(('code', """# Intentionally shuffle the DatetimeIndex DataFrame
unsorted_df = ts_df.sample(frac=1.0, random_state=42)

print(f"Is original index monotonic? {ts_df.index.is_monotonic_increasing}")
print(f"Is shuffled index monotonic? {unsorted_df.index.is_monotonic_increasing}")

# Attempting a slice on unsorted index
print("\\nDemonstrating safe practice: Always sort_index() before slicing!")
re_sorted_df = unsorted_df.sort_index()
assert re_sorted_df.index.is_monotonic_increasing
sliced_sorted = re_sorted_df.loc["2026-01-10":"2026-01-15"]
display(sliced_sorted)"""))

    # Section 14: Date Offsets
    cells.append(('markdown', """---

## 📆 14. Date Offsets: Calendar-Aware Temporal Arithmetic

### Concept & Why It Matters
Adding a fixed duration (like 30 days) does not accurately reflect calendar shifts because months have 28, 29, 30, or 31 days, and years can be leap years.
* **`pd.Timedelta`**: Represents an **exact duration of absolute time** (e.g., exactly 86,400 seconds for 1 day). Adding `Timedelta(days=30)` to Jan 15 always lands on Feb 14.
* **`pd.DateOffset`**: Represents a **calendar-aware relative interval**. Adding `pd.DateOffset(months=1)` to Jan 15 shifts to Feb 15; adding to Jan 31 shifts intelligently to Feb 28.

### Common DateOffset Variants:
* `pd.DateOffset(days=7)`: Calendar days.
* `pd.DateOffset(months=1)`: Exactly one calendar month forward.
* `pd.DateOffset(years=1)`: Exactly one calendar year forward.
* `pd.offsets.MonthEnd()`: Advances to the next month-end boundary.
* `pd.offsets.BDay(1)`: Advances to the next business day (skipping weekends).

Let's test calendar-aware offsets in code."""))

    cells.append(('code', """from pandas.tseries.offsets import MonthEnd, MonthBegin, BDay

anchor_date = pd.Timestamp("2026-01-31 10:00:00")
print(f"Anchor Date: {anchor_date} ({anchor_date.day_name()})")

# 1. Standard DateOffset vs Timedelta
one_month_offset = anchor_date + pd.DateOffset(months=1)
thirty_days_delta = anchor_date + pd.Timedelta(days=30)
print(f"+ DateOffset(months=1) : {one_month_offset} (Intelligently lands on last day of Feb)")
print(f"+ Timedelta(days=30)    : {thirty_days_delta} (Lands on March 2nd!)")

# 2. Boundary snapping offsets
next_month_end = anchor_date + MonthEnd(1)
next_bday = anchor_date + BDay(1)
print(f"+ MonthEnd(1)           : {next_month_end}")
print(f"+ BDay(1) (Next Biz Day): {next_bday} ({next_bday.day_name()})")

# Vectorized DateOffset on a Series
sample_dates = pd.Series(pd.date_range("2026-02-26", periods=4, freq="D"))
offset_table = pd.DataFrame({
    "Original": sample_dates,
    "Plus_1_Month": sample_dates + pd.DateOffset(months=1),
    "Plus_1_Year": sample_dates + pd.DateOffset(years=1),
    "Snap_Month_End": sample_dates + MonthEnd(0)
})
display(offset_table)"""))

    # Section 15: Frequency Aliases
    cells.append(('markdown', """---

## 🏷️ 15. Modern Frequency Aliases: The Complete Standard

### Modern Pandas Standard
Pandas frequency aliases specify the target frequency for date ranges, resampling, and time-aware offsets.
In modern Pandas (2.2+ and 3.0+), several legacy single-letter aliases were modernized to eliminate ambiguities between calendar endpoints and offsets:

| Modern Alias | Meaning | Legacy Alias (Deprecated/Obsolete) |
| :--- | :--- | :--- |
| **`D`** | Calendar Day | `D` |
| **`B`** | Business Day (Mon-Fri) | `B` |
| **`W`** | Weekly (defaults to Sunday) | `W` |
| **`W-MON`** | Weekly on Mondays | `W-MON` |
| **`ME`** | Month End | `M` (Deprecated) |
| **`MS`** | Month Start | `MS` |
| **`QE`** | Quarter End | `Q` (Deprecated) |
| **`QS`** | Quarter Start | `QS` |
| **`YE`** | Year End | `Y` or `A` (Deprecated) |
| **`YS`** | Year Start | `YS` or `AS` |
| **`h`** | Hour | `H` (Deprecated) |
| **`min`** | Minute | `T` or `min` |
| **`s`** | Second | `S` (Deprecated) |

> **Production Warning**: Always use **`ME`**, **`QE`**, and **`YE`** for month/quarter/year-end aggregations in modern Python pipelines to ensure forward compatibility.

Let's test these modern aliases across `pd.date_range` generators."""))

    cells.append(('code', """# Demonstrating modern frequency aliases
freq_demos = {
    "D (Daily)": pd.date_range("2026-01-01", periods=3, freq="D"),
    "B (Business Day)": pd.date_range("2026-01-02", periods=3, freq="B"), # Skips Jan 3-4 (Sat/Sun)
    "W (Weekly)": pd.date_range("2026-01-01", periods=3, freq="W"),
    "ME (Month-End)": pd.date_range("2026-01-01", periods=3, freq="ME"),
    "MS (Month-Start)": pd.date_range("2026-01-01", periods=3, freq="MS"),
    "QE (Quarter-End)": pd.date_range("2026-01-01", periods=3, freq="QE"),
    "h (Hourly)": pd.date_range("2026-01-01 00:00", periods=3, freq="h")
}

for label, drange in freq_demos.items():
    formatted = [str(d) for d in drange]
    print(f"{label:<18} ──► {formatted}")"""))

    return cells
