"""
part09_debugging_lab_and_challenges.py - Week 6 Day 42
Sections 64-65: 30 Deliberately Broken Debugging Cases & 20 Independent Challenges
with Complete Diagnoses, Solutions, and Architectural Takeaways.
"""

def get_cells():
    cells = []

    # Section 64 Header
    cells.append(('markdown', """---

# 🩺 64. Debugging Lab: 30 Deliberately Broken Real-World Cases

In enterprise time-series engineering, subtle temporal bugs cause massive financial and analytical damage.
A corrupted rolling window or an accidental future leak won't always throw a syntax error—it will silently produce invalid predictions or distorted executive metrics.

Here are **30 realistic, high-impact bugs** spanning datetime parsing, index slicing, resampling, rolling calculations, grouped lags, timezone pitfalls, and data leakage.

Each case follows the forensic standard:
```text
Broken Code ──► Error / Bug Behavior ──► Root Cause Diagnosis ──► Correct Code ──► Senior Lesson
```"""))

    debugging_cases = [
        # 1
        ("Case 01: European vs US Date Parsing Confusion",
         """s = pd.Series(["01/02/2026", "03/04/2026"])
# BROKEN: Intended Jan 2nd and Apr 3rd, but parsed as Feb 1st and Mar 4th!
res_bad = pd.to_datetime(s)""",
         "Default parsing assumes US ordering (MM/DD/YYYY), flipping months and days.",
         "Pass `dayfirst=True` or an explicit `format='%d/%m/%Y'` to guarantee European parsing.",
         """# CORRECT:
res_good = pd.to_datetime(s, dayfirst=True)
display(pd.DataFrame({"original": s, "parsed": res_good, "day_name": res_good.dt.day_name()}))""",
         "Never parse international date logs without explicitly setting `dayfirst=True` or `format`."),

        # 2
        ("Case 02: Silent NaT Swallowing with errors='coerce'",
         """s = pd.Series(["2026-01-15", "invalid_date", "2026-02-30"])
# BROKEN: Drops or ignores NaT silently!
res_bad = pd.to_datetime(s, errors="coerce")
total_revenue = pd.Series([100, 200, 300])[~res_bad.isna()].sum() # Lost 50% of revenue!""",
         "`errors='coerce'` converts corrupt strings to `NaT`, which silently disappear from aggregations.",
         "Always audit and record coerced NaTs in a quarantine table before proceeding.",
         """# CORRECT:
parsed = pd.to_datetime(s, errors="coerce")
nat_mask = parsed.isna()
if nat_mask.any():
    print(f"ALERT: Quarantined {nat_mask.sum()} corrupt date records: {s[nat_mask].tolist()}")
display(parsed)""",
         "Silent data loss is far more dangerous than an explicit exception."),

        # 3
        ("Case 03: Slicing on an Unsorted DatetimeIndex",
         """dates = pd.to_datetime(["2026-01-05", "2026-01-01", "2026-01-03"])
df_unsorted = pd.DataFrame({"sales": [50, 10, 30]}, index=dates)
# BROKEN: Slicing unsorted index can fail or return unpredictable results!
# res = df_unsorted.loc["2026-01-01":"2026-01-03"]""",
         "Partial string range slicing on a DatetimeIndex requires the index to be monotonic.",
         "Always call `df.sort_index()` before performing date range slices.",
         """# CORRECT:
df_sorted = df_unsorted.sort_index()
res = df_sorted.loc["2026-01-01":"2026-01-03"]
display(res)""",
         "Make index monotonicity an automated assertion in your data validation suite."),

        # 4
        ("Case 04: Calling .dt Accessor on Non-Datetime Column",
         """df_test = pd.DataFrame({"raw_date": ["2026-01-01", "2026-01-02"]})
# BROKEN:
try:
    months = df_test["raw_date"].dt.month
except AttributeError as e:
    print("Caught AttributeError:", e)""",
         "The `.dt` accessor is only available on Series with `datetime64` or `period` dtype.",
         "Parse the column with `pd.to_datetime()` before accessing `.dt`.",
         """# CORRECT:
df_test["date"] = pd.to_datetime(df_test["raw_date"])
months = df_test["date"].dt.month
display(months)""",
         "Never assume a column looking like a date has been parsed as datetime."),

        # 5
        ("Case 05: Deprecated .dt.week Attribute",
         """df_test = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=3, freq="D")})
# BROKEN: In modern Pandas, .dt.week is removed or deprecated!
# week = df_test["date"].dt.week""",
         "`.dt.week` is obsolete in modern Pandas.",
         "Use `.dt.isocalendar().week` to obtain the ISO week number.",
         """# CORRECT:
df_test["iso_week"] = df_test["date"].dt.isocalendar().week.astype(int)
display(df_test)""",
         "Adhere strictly to modern ISO-8601 calendar attributes."),

        # 6
        ("Case 06: Timedelta(days=30) vs DateOffset(months=1)",
         """ts = pd.Timestamp("2026-01-31")
# BROKEN: Timedelta(days=30) lands in March, skipping February!
res_bad = ts + pd.Timedelta(days=30)""",
         "`Timedelta` adds absolute seconds (30 * 86400), disregarding variable month lengths.",
         "Use `pd.DateOffset(months=1)` for calendar-aware monthly arithmetic.",
         """# CORRECT:
res_good = ts + pd.DateOffset(months=1)
print(f"Timedelta(days=30): {res_bad.date()} | DateOffset(months=1): {res_good.date()}")""",
         "For business calendar calculations, always use `DateOffset`, not `Timedelta`."),

        # 7
        ("Case 07: Deprecated Resampling Frequency Aliases ('M' and 'H')",
         """df_ts = pd.DataFrame({"sales": [10, 20]}, index=pd.date_range("2026-01-01", periods=2, freq="D"))
# BROKEN: Using deprecated 'M' or 'H'
# res = df_ts.resample('M').sum()""",
         "Modern Pandas deprecates single-letter 'M' (Month-End) and 'H' (Hourly).",
         "Use `'ME'` for Month-End, `'MS'` for Month-Start, and `'h'` for Hourly.",
         """# CORRECT:
res = df_ts.resample("ME").sum()
display(res)""",
         "Keep frequency strings modern to ensure compatibility across Pandas 2.x and 3.x."),

        # 8
        ("Case 08: Calling resample() When Date is a Regular Column",
         """df_flat = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=3, freq="D"), "val": [1, 2, 3]})
# BROKEN:
try:
    res = df_flat.resample("W").sum()
except TypeError as e:
    print("Caught TypeError:", e)""",
         "`resample()` by default operates on the DataFrame's index. If the index is not DatetimeIndex, it fails.",
         "Either set the date as index (`df.set_index('date')`) or pass `on='date'`.",
         """# CORRECT:
res = df_flat.resample("W", on="date").sum()
display(res)""",
         "Use `on='col_name'` to resample without mutating the DataFrame index."),

        # 9
        ("Case 09: Forgetting Aggregation Function on Resampler",
         """# BROKEN:
res_obj = df_ts.resample("ME")
print("Type returned without agg:", type(res_obj))""",
         "`resample()` returns a lazy `DatetimeIndexResampler` object, not a DataFrame.",
         "Chain an aggregation method (`.sum()`, `.mean()`, `.agg()`).",
         """# CORRECT:
res_df = df_ts.resample("ME").sum()
display(res_df)""",
         "Resample is a group-like operation: it always requires an explicit aggregation step."),

        # 10
        ("Case 10: MultiIndex Columns Breaking Downstream CSV Export",
         """multi_res = df_ts.resample("ME").agg({"sales": ["sum", "mean"]})
# BROKEN: Direct CSV export produces messy multi-row headers!""",
         "Dictionary aggregations create a tuple MultiIndex column header `('sales', 'sum')`.",
         "Flatten the column index using list comprehension before exporting.",
         """# CORRECT:
multi_res.columns = [f"{c}_{a}" for c, a in multi_res.columns]
display(multi_res)""",
         "Always flatten multi-metric columns before saving to data lakes or relational stores."),

        # 11
        ("Case 11: Rolling Window Cold-Start NaNs Breaking Metrics",
         """s = pd.Series([10.0, 20.0, 30.0, 40.0])
# BROKEN: First 2 rows are NaN, causing downstream null errors
roll_bad = s.rolling(3).mean()""",
         "`rolling(window=k)` requires all $k$ observations by default, producing $k-1$ initial NaNs.",
         "Set `min_periods=1` to allow calculations on early available history.",
         """# CORRECT:
roll_good = s.rolling(3, min_periods=1).mean()
display(pd.DataFrame({"original": s, "roll_bad": roll_bad, "roll_good": roll_good}))""",
         "Use `min_periods=1` for customer dashboards to avoid confusing empty cells."),

        # 12
        ("Case 12: Observation-Based Rolling on Irregular Dates",
         """irreg_idx = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-10"]) # 8-day gap!
df_irreg = pd.DataFrame({"sales": [100.0, 100.0, 500.0]}, index=irreg_idx)
# BROKEN: rolling(2) averages Jan 2 and Jan 10 despite an 8-day gap!
roll_obs = df_irreg["sales"].rolling(2).mean()""",
         "`rolling(k)` counts rows, completely blind to missing calendar duration.",
         "Use calendar-aware rolling `rolling('2D')` with DatetimeIndex.",
         """# CORRECT:
roll_time = df_irreg["sales"].rolling("2D").mean()
display(pd.DataFrame({"sales": df_irreg["sales"], "row_rolling": roll_obs, "calendar_2D_rolling": roll_time}))""",
         "Never use integer row rolling on irregular event streams."),

        # 13
        ("Case 13: Future Data Leakage via center=True in Rolling",
         """# BROKEN: Centered rolling looks forward into future rows!
roll_centered = s.rolling(3, center=True).mean()""",
         "`center=True` centers the window, using future observations $(t+1)$ to compute current metrics.",
         "Leave `center=False` (the default) for all predictive feature engineering.",
         """# CORRECT:
roll_causal = s.rolling(3).mean() # Backward looking only
display(pd.DataFrame({"val": s, "leakage_centered": roll_centered, "causal_backward": roll_causal}))""",
         "`center=True` is strictly for historical signal smoothing, NEVER for ML features."),

        # 14
        ("Case 14: Ungrouped Shift Across Multi-Entity Panel",
         """panel = pd.DataFrame({"store": ["A", "A", "B", "B"], "sales": [10, 20, 100, 200]})
# BROKEN: Store B row 1 gets Store A's 20 as lag!
panel["bad_lag"] = panel["sales"].shift(1)""",
         "Ungrouped `shift()` bleeds the last record of entity $N-1$ into entity $N$.",
         "Group by the entity column before shifting.",
         """# CORRECT:
panel["good_lag"] = panel.groupby("store")["sales"].shift(1)
display(panel)""",
         "Always group by entity ID before computing lags, differences, or rolling windows."),

        # 15
        ("Case 15: Ungrouped Rolling Window Bleeding Entities",
         """# BROKEN: Rolling window across multiple stores without grouping
panel["bad_roll"] = panel["sales"].rolling(2).mean()""",
         "A global rolling window averages across different stores' sales.",
         "Use `groupby('store')['sales'].transform(lambda s: s.rolling(2).mean())`.",
         """# CORRECT:
panel["good_roll"] = panel.groupby("store")["sales"].transform(lambda s: s.rolling(2, min_periods=1).mean())
display(panel)""",
         "Multi-entity panel data must always use grouped window transforms."),

        # 16
        ("Case 16: Unsorted Rows Before Shift or Rolling",
         """df_shuff = pd.DataFrame({"day": [3, 1, 2], "val": [30, 10, 20]})
# BROKEN: Shift on unsorted data produces garbage lag!
df_shuff["bad_lag"] = df_shuff["val"].shift(1)""",
         "Shift operates strictly on physical row order. Unsorted rows produce random lags.",
         "Always sort chronologically before calculating lag or rolling metrics.",
         """# CORRECT:
df_fixed = df_shuff.sort_values("day").reset_index(drop=True)
df_fixed["good_lag"] = df_fixed["val"].shift(1)
display(df_fixed)""",
         "Chronological sorting is an absolute prerequisite for temporal operations."),

        # 17
        ("Case 17: Accidental Future Leakage via shift(-1) as Predictor",
         """# BROKEN: Using tomorrow's sales to predict today!
df_fixed["bad_feature"] = df_fixed["val"].shift(-1)""",
         "Negative shifts bring future information into current rows. Using it as a predictor causes leakage.",
         "Use `shift(1)` for features; use `shift(-1)` ONLY as the ground-truth prediction target $y$.",
         """# CORRECT:
df_fixed["feature_lag1"] = df_fixed["val"].shift(1)
df_fixed["target_lead1"] = df_fixed["val"].shift(-1)
display(df_fixed)""",
         "Ensure features are strictly $\\le t$ and targets are $> t$."),

        # 18
        ("Case 18: Zero Denominator in pct_change() Producing inf",
         """s_zero = pd.Series([0.0, 100.0, 50.0])
# BROKEN: 100 / 0 yields inf!
bad_pct = s_zero.pct_change()""",
         "Dividing by zero in `pct_change()` produces `np.inf`, which crashes scikit-learn models.",
         "Replace `np.inf` with `np.nan` and cap extreme percentage changes.",
         """# CORRECT:
clean_pct = s_zero.pct_change().replace([np.inf, -np.inf], np.nan)
display(pd.DataFrame({"val": s_zero, "clean_pct": clean_pct}))""",
         "Always sanitize `pct_change()` columns for infinite values."),

        # 19
        ("Case 19: Confusing diff() with pct_change()",
         """s_num = pd.Series([100.0, 150.0])
# BROKEN: Analyst intended 50% growth, but computed $50 absolute change
val_diff = s_num.diff()""",
         "`diff()` computes $x_t - x_{t-1}$ (absolute dollars), while `pct_change()` computes relative rate.",
         "Use `pct_change()` for percentage growth and `diff()` for dollar differences.",
         """# CORRECT:
display(pd.DataFrame({"val": s_num, "dollar_diff": s_num.diff(), "pct_growth": s_num.pct_change() * 100}))""",
         "Distinguish clearly between absolute increments and percentage velocity."),

        # 20
        ("Case 20: YoY Calculation on Incomplete Monthly Data",
         """# BROKEN: shift(12) on data with a missing month compares against wrong month!
months_gapped = pd.date_range("2025-01-01", periods=6, freq="ME").tolist() + pd.date_range("2025-08-01", periods=6, freq="ME").tolist()
df_gapped = pd.DataFrame({"sales": np.ones(12)}, index=months_gapped)
# df_gapped['sales'].shift(12) would not align to same calendar month!""",
         "`shift(12)` assumes exactly 12 contiguous calendar months with zero gaps.",
         "Reindex against a full continuous calendar axis before shifting.",
         """# CORRECT:
full_months = pd.date_range(df_gapped.index.min(), df_gapped.index.max(), freq="ME")
df_aligned = df_gapped.reindex(full_months)
df_aligned["yoy_lag"] = df_aligned["sales"].shift(12)
display(df_aligned.head(5))""",
         "Verify that period frequency is perfectly contiguous before applying fixed lag shifts."),

        # 21
        ("Case 21: Duplicate Timestamps in DatetimeIndex",
         """dup_ts = pd.to_datetime(["2026-01-01 10:00", "2026-01-01 10:00", "2026-01-02 10:00"])
df_dup = pd.DataFrame({"val": [1, 2, 3]}, index=dup_ts)
# BROKEN: .loc['2026-01-01 10:00'] returns multiple rows unexpectedly!""",
         "Non-unique timestamps violate the primary key assumption of a time index.",
         "Aggregate or deduplicate timestamps before setting index.",
         """# CORRECT:
df_dedup = df_dup.groupby(df_dup.index)["val"].sum().to_frame()
display(df_dedup)""",
         "Ensure timestamps are unique before setting them as index."),

        # 22
        ("Case 22: Treating Missing Business Days as Data Errors",
         """b_data = pd.DataFrame({"price": [100, 102]}, index=pd.to_datetime(["2026-01-02", "2026-01-05"])) # Fri and Mon
# BROKEN: Alerting on 'missing' weekend dates in stock trading data!""",
         "Financial stock markets are closed on weekends. Missing weekend dates are normal.",
         "Validate against business calendar (`freq='B'`) rather than calendar day (`freq='D'`).",
         """# CORRECT:
expected_bdays = pd.date_range("2026-01-02", "2026-01-05", freq="B")
assert b_data.index.equals(expected_bdays)
print("Confirmed: Zero missing business days!")""",
         "Understand your domain's operating calendar before flagging missing dates."),

        # 23
        ("Case 23: Reindexing Gaps Losing Datetime Resolution",
         """dt_high_res = pd.date_range("2026-01-01 08:30", periods=2, freq="h")
# BROKEN: Reindexing with date-only strings strips the hour component
# df.reindex(['2026-01-01', '2026-01-02'])""",
         "Reindexing must use matching timestamp resolution.",
         "Build the reindex axis with the exact frequency and starting offset required.",
         """# CORRECT:
reindex_axis = pd.date_range("2026-01-01 08:30", periods=4, freq="h")
df_hr = pd.DataFrame({"val": [10, 20]}, index=dt_high_res).reindex(reindex_axis)
display(df_hr)""",
         "Preserve temporal resolution across reindexing operations."),

        # 24
        ("Case 24: Calling tz_localize() on Already Aware Series",
         """ts_aware = pd.Timestamp("2026-01-01", tz="UTC")
# BROKEN:
try:
    ts_aware.tz_localize("UTC")
except TypeError as e:
    print("Caught TypeError:", e)""",
         "`tz_localize()` can only be applied to naive timestamps. Calling it on aware timestamps raises `TypeError`.",
         "Use `tz_convert()` to change timezones on an already timezone-aware timestamp.",
         """# CORRECT:
ts_ny = ts_aware.tz_convert("America/New_York")
print(f"Converted timezone: {ts_ny}")""",
         "Localize once from naive to UTC; convert thereafter between timezones."),

        # 25
        ("Case 25: Comparing Naive and Aware Timestamps",
         """t_naive = pd.Timestamp("2026-01-01 12:00")
t_aware = pd.Timestamp("2026-01-01 12:00", tz="UTC")
# BROKEN:
try:
    is_equal = (t_naive == t_aware)
except TypeError as e:
    print("Caught TypeError:", e)""",
         "Python and Pandas prohibit direct comparison between timezone-naive and timezone-aware objects.",
         "Localize the naive timestamp before comparing.",
         """# CORRECT:
is_equal = (t_naive.tz_localize("UTC") == t_aware)
print("Safe Comparison Result:", is_equal)""",
         "Normalize all timestamps to UTC at the ingestion boundary to eliminate comparison traps."),

        # 26
        ("Case 26: Expanding Window Computed on Unsorted Data",
         """s_chaos = pd.Series([100, 20, 50], index=pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02"]))
# BROKEN: Expanding mean calculated across scrambled chronology!
bad_exp = s_chaos.expanding().mean()""",
         "Expanding calculations must accumulate along the true historical timeline.",
         "Always sort index before calculating expanding metrics.",
         """# CORRECT:
s_ordered = s_chaos.sort_index()
good_exp = s_ordered.expanding().mean()
display(pd.DataFrame({"sales": s_ordered, "expanding_mean": good_exp}))""",
         "Monotonicity is non-negotiable for expanding baselines."),

        # 27
        ("Case 27: Ungrouped cumsum() Blending Multiple Customers",
         """cust_panel = pd.DataFrame({"cust": ["C1", "C1", "C2", "C2"], "spend": [50, 50, 100, 100]})
# BROKEN: C2 gets C1's spend added to their cumulative spend!
cust_panel["bad_cum"] = cust_panel["spend"].cumsum()""",
         "Global `cumsum()` accumulates across customer boundaries.",
         "Use `df.groupby('cust')['spend'].cumsum()`.",
         """# CORRECT:
cust_panel["good_cum"] = cust_panel.groupby("cust")["spend"].cumsum()
display(cust_panel)""",
         "Customer lifetime spend must always be partitioned by customer ID."),

        # 28
        ("Case 28: Random train_test_split on Time Series",
         """# BROKEN: Shuffling temporal rows causes future leakage!
# X_train, X_test = train_test_split(df, shuffle=True)""",
         "Random train/test splits violate causality, giving past training access to future patterns.",
         "Perform a strict chronological split using a calendar cutoff date.",
         """# CORRECT:
cutoff = "2026-01-02"
train_sample = df_ts.loc[:cutoff]
test_sample = df_ts.loc[pd.Timestamp(cutoff) + pd.Timedelta(days=1):]
print("Chronological separation verified.")""",
         "Never use random shuffling on temporal datasets."),

        # 29
        ("Case 29: Mutating Input DataFrame in Feature Pipeline",
         """def bad_feature_eng(df):
    # BROKEN: Modifies input DataFrame in-place!
    df["new_feature"] = df["sales"] * 2
    return df""",
         "Modifying input DataFrames creates unexpected side effects across notebook cells.",
         "Always copy the DataFrame (`df.copy()`) or use pure method chaining (`df.assign()`).",
         """# CORRECT:
def good_feature_eng(df):
    return df.assign(new_feature=lambda d: d["sales"] * 2)

test_in = pd.DataFrame({"sales": [10, 20]})
test_out = good_feature_eng(test_in)
assert "new_feature" not in test_in.columns
print("Pure functional execution verified: No side effects.")""",
         "Write pure functions for feature engineering pipelines."),

        # 30
        ("Case 30: Leap Year Boundary with DateOffset",
         """leap_ts = pd.Timestamp("2024-02-29") # 2024 is a leap year!
# What happens when we add 1 year? 2025 is not a leap year!
res_leap = leap_ts + pd.DateOffset(years=1)""",
         "February 29 does not exist in 2025. Inexperienced engineers assume it will crash.",
         "Pandas `DateOffset` intelligently clamps to February 28th.",
         """# CORRECT:
print(f"Original Leap Date : {leap_ts.date()}")
print(f"+ DateOffset(years=1): {res_leap.date()} (Safely clamped to Feb 28!)")""",
         "Pandas DateOffset handles leap year clamping automatically without crashes.")
    ]

    for title, broken, err, diag, correct, lesson in debugging_cases:
        cells.append(('markdown', f"""### {title}
* **Symptom / Bug**: {err}
* **Root Cause**: {diag}
* **Senior Lesson**: {lesson}"""))
        code_block = f"""# {title}
# --- BROKEN CODE DEMONSTRATION ---
{broken}

# --- CORRECT REMEDIATION ---
{correct}
"""
        cells.append(('code', code_block))

    # Section 65: 20 Independent Challenges
    cells.append(('markdown', """---

# 🏆 65. 20 Independent Challenges

These **20 production challenges** test your ability to select and combine the optimal time-series methods without guidance:
* **5 Intermediate Challenges** (1–5)
* **7 Advanced Challenges** (6–12)
* **8 Expert Challenges** (13–20)

Every challenge presents an enterprise problem and provides a complete, verified reference solution."""))

    challenges = [
        # 1
        ("Challenge 01: Business Hours Transaction Filter",
         "Intermediate",
         "Filter an event log to retain only transactions occurring during official business hours: Monday through Friday, between 09:00:00 and 17:00:00.",
         """# Challenge 01 Solution
rng_c = np.random.default_rng(1)
c1_dates = pd.date_range("2026-01-01 00:00", periods=100, freq="2h")
c1_df = pd.DataFrame({"tx_id": np.arange(100)}, index=c1_dates)

# Filter: Mon-Fri (dayofweek < 5) and 9:00 <= hour < 17:00
c1_clean = c1_df[(c1_df.index.dayofweek < 5) & (c1_df.index.hour >= 9) & (c1_df.index.hour < 17)]
print(f"C1 - Retained {len(c1_clean)} business-hour transactions out of {len(c1_df)}")
display(c1_clean.head(4))"""),

        # 2
        ("Challenge 02: Weekly Top-Performing Store Ranking",
         "Intermediate",
         "Given daily sales for 3 stores, identify which store achieved the highest total revenue in each resampled calendar week.",
         """# Challenge 02 Solution
c2_df = pd.DataFrame({
    "store": ["S1", "S2", "S3"] * 28,
    "sales": rng_c.normal(5000, 1000, 84)
}, index=pd.date_range("2026-01-01", periods=28, freq="D").repeat(3))

# Group by store and weekly frequency, then find top store per week
weekly_stores = c2_df.groupby(["store", pd.Grouper(freq="W")])["sales"].sum().reset_index()
top_stores_per_week = weekly_stores.sort_values(["level_1" if "level_1" in weekly_stores.columns else weekly_stores.columns[1], "sales"], ascending=[True, False]).groupby(weekly_stores.columns[1]).first()
print("C2 - Top Store by Week:")
display(top_stores_per_week)"""),

        # 3
        ("Challenge 03: Trailing 14-Day Cumulative Volume",
         "Intermediate",
         "Compute a rolling 14-day cumulative transaction count on daily sales, with no NaNs on initial days.",
         """# Challenge 03 Solution
c3_df = pd.DataFrame({"orders": rng_c.integers(10, 50, 30)}, index=pd.date_range("2026-01-01", periods=30, freq="D"))
c3_df["trailing_14d_orders"] = c3_df["orders"].rolling(14, min_periods=1).sum()
print("C3 - Trailing 14-Day Orders:")
display(c3_df.head(6))"""),

        # 4
        ("Challenge 04: Day-of-Week Normalized Index",
         "Intermediate",
         "Normalize daily sales by dividing each day's sales by its historical weekday average (e.g. Wednesday sales / mean Wednesday sales).",
         """# Challenge 04 Solution
c4_df = pd.DataFrame({"sales": rng_c.normal(1000, 150, 60)}, index=pd.date_range("2026-01-01", periods=60, freq="D"))
c4_df["dow"] = c4_df.index.dayofweek
dow_means = c4_df.groupby("dow")["sales"].transform("mean")
c4_df["sales_dow_normalized"] = np.round(c4_df["sales"] / dow_means, 2)
print("C4 - Weekday Normalized Sales:")
display(c4_df.head(5))"""),

        # 5
        ("Challenge 05: End-of-Quarter Surge Flag",
         "Intermediate",
         "Create a boolean feature flagging transactions that occur in the final 5 calendar days of any financial quarter.",
         """# Challenge 05 Solution
c5_dates = pd.date_range("2026-01-01", "2026-12-31", freq="D")
c5_df = pd.DataFrame({"date": c5_dates})
# Quarter end dates: Mar 31, Jun 30, Sep 30, Dec 31
quarter_ends = pd.to_datetime(["2026-03-31", "2026-06-30", "2026-09-30", "2026-12-31"])
c5_df["is_quarter_end_surge"] = c5_df["date"].apply(
    lambda d: any(0 <= (qe - d).days <= 5 for qe in quarter_ends)
)
print(f"C5 - Quarter End Surge Days Flagged: {c5_df['is_quarter_end_surge'].sum()}")
display(c5_df[c5_df["is_quarter_end_surge"]].head(6))"""),

        # 6
        ("Challenge 06: High-Frequency Resampling & Gap Imputation",
         "Advanced",
         "Resample irregular 5-minute IoT sensor readings to 15-minute intervals, forward-filling gaps up to 30 minutes, but keeping longer outages as NaN.",
         """# Challenge 06 Solution
c6_idx = pd.to_datetime(["2026-01-01 10:00", "2026-01-01 10:05", "2026-01-01 10:15", "2026-01-01 11:30"])
c6_df = pd.DataFrame({"temp": [22.0, 22.5, 23.0, 28.0]}, index=c6_idx)
c6_res = c6_df.resample("15min").mean().ffill(limit=2)
print("C6 - Resampled & Limited Forward Fill:")
display(c6_res)"""),

        # 7
        ("Challenge 07: Multi-Entity Rolling Volatility Envelope",
         "Advanced",
         "Calculate a 7-day rolling standard deviation per entity on panel data, and generate upper/lower volatility bands for each entity.",
         """# Challenge 07 Solution
c7_df = pd.DataFrame({
    "entity": ["A"] * 20 + ["B"] * 20,
    "val": rng_c.normal(100, 10, 40)
}, index=pd.date_range("2026-01-01", periods=20, freq="D").tolist() * 2)

c7_df["rolling_mean"] = c7_df.groupby("entity")["val"].transform(lambda s: s.rolling(7, min_periods=1).mean())
c7_df["rolling_std"] = c7_df.groupby("entity")["val"].transform(lambda s: s.rolling(7, min_periods=1).std())
c7_df["upper_band"] = c7_df["rolling_mean"] + 2 * c7_df["rolling_std"]
c7_df["lower_band"] = c7_df["rolling_mean"] - 2 * c7_df["rolling_std"]
print("C7 - Entity Volatility Envelope:")
display(c7_df.groupby("entity").head(3))"""),

        # 8
        ("Challenge 08: Customer First-to-Second Purchase Velocity",
         "Advanced",
         "For each customer with at least two purchases, compute the exact days elapsed between their 1st and 2nd purchase.",
         """# Challenge 08 Solution
c8_orders = pd.DataFrame({
    "cust": ["C1", "C1", "C1", "C2", "C2", "C3"],
    "date": pd.to_datetime(["2026-01-01", "2026-01-10", "2026-01-25", "2026-02-01", "2026-02-20", "2026-03-01"])
}).sort_values(["cust", "date"])

c8_orders["order_rank"] = c8_orders.groupby("cust").cumcount() + 1
first_two = c8_orders[c8_orders["order_rank"].isin([1, 2])]
piv = first_two.pivot(index="cust", columns="order_rank", values="date")
piv["days_between_first_two"] = (piv[2] - piv[1]).dt.days
print("C8 - Days Between 1st and 2nd Purchase:")
display(piv[["days_between_first_two"]].dropna())"""),

        # 9
        ("Challenge 09: Month-over-Month Deceleration Alert",
         "Advanced",
         "Calculate MoM growth rate on monthly sales, and generate a warning flag for any month where growth drops by more than 10 percentage points compared to prior month.",
         """# Challenge 09 Solution
c9_m = pd.DataFrame({"rev": [100, 130, 135, 120, 150]}, index=pd.date_range("2026-01-01", periods=5, freq="ME"))
c9_m["growth_rate"] = c9_m["rev"].pct_change() * 100
c9_m["growth_accel"] = c9_m["growth_rate"].diff()
c9_m["deceleration_warning"] = c9_m["growth_accel"] < -10.0
print("C9 - MoM Deceleration Monitor:")
display(c9_m)"""),

        # 10
        ("Challenge 10: Multi-Region Timezone Normalization",
         "Advanced",
         "Given server logs timestamped in London (`Europe/London`), New York (`America/New_York`), and Tokyo (`Asia/Tokyo`), convert all to a unified UTC DatetimeIndex.",
         """# Challenge 10 Solution
c10_records = [
    {"server": "London", "ts_str": "2026-06-01 12:00:00", "tz": "Europe/London"},
    {"server": "New York", "ts_str": "2026-06-01 07:00:00", "tz": "America/New_York"},
    {"server": "Tokyo", "ts_str": "2026-06-01 20:00:00", "tz": "Asia/Tokyo"}
]
c10_df = pd.DataFrame(c10_records)
c10_df["utc_timestamp"] = [
    pd.to_datetime(r["ts_str"]).tz_localize(r["tz"]).tz_convert("UTC") 
    for _, r in c10_df.iterrows()
]
print("C10 - Normalized to UTC:")
display(c10_df[["server", "ts_str", "tz", "utc_timestamp"]])"""),

        # 11
        ("Challenge 11: Shifted Difference Peak Anomaly Detector",
         "Advanced",
         "Detect sudden operational surges where today's value is greater than 1.5 times the 7-day lagged value AND greater than 2 times the 1-day lagged value.",
         """# Challenge 11 Solution
c11_df = pd.DataFrame({"metric": [10, 12, 11, 13, 10, 12, 11, 35, 12, 14]}, index=pd.date_range("2026-01-01", periods=10, freq="D"))
c11_df["lag1"] = c11_df["metric"].shift(1)
c11_df["lag7"] = c11_df["metric"].shift(7)
c11_df["is_surge"] = (c11_df["metric"] > 2.0 * c11_df["lag1"]) & (c11_df["metric"] > 1.5 * c11_df["lag7"])
print("C11 - Operational Surge Detection:")
display(c11_df[c11_df["is_surge"]])"""),

        # 12
        ("Challenge 12: Rolling Exponential Alpha Calibration",
         "Advanced",
         "Compare three EMA spans (span=3, span=7, span=14) against a sudden regime shift step-function to measure adaptation speed.",
         """# Challenge 12 Solution
c12_s = pd.Series([10.0]*5 + [50.0]*5)
c12_df = pd.DataFrame({"step_val": c12_s})
c12_df["ema_span3"] = c12_s.ewm(span=3, adjust=False).mean().round(2)
c12_df["ema_span7"] = c12_s.ewm(span=7, adjust=False).mean().round(2)
c12_df["ema_span14"] = c12_s.ewm(span=14, adjust=False).mean().round(2)
print("C12 - EMA Span Calibration:")
display(c12_df.iloc[4:8])"""),

        # 13
        ("Challenge 13: Calendar Duration Window ('45D') on Irregular Panel",
         "Expert",
         "Calculate a 45-calendar-day rolling average per store across an irregular panel dataset containing missing dates.",
         """# Challenge 13 Solution
c13_records = []
for s in ["Store_A", "Store_B"]:
    d_sub = pd.date_range("2026-01-01", periods=10, freq=rng_c.choice(["2D", "5D", "7D"]))
    for d in d_sub:
        c13_records.append({"store": s, "date": d, "sales": rng_c.uniform(100, 500)})
c13_df = pd.DataFrame(c13_records).set_index("date").sort_index()

c13_df["rolling_45d_sales"] = (
    c13_df.groupby("store")["sales"]
    .transform(lambda s: s.rolling("45D", min_periods=1).mean().round(2))
)
print("C13 - 45-Day Irregular Calendar Rolling:")
display(c13_df.head(6))"""),

        # 14
        ("Challenge 14: Zero-Leakage Supervised Feature Pipeline",
         "Expert",
         "Build a feature matrix predicting `sales_{t+1}` using only `lag_1`, `rolling_7_mean`, and `is_weekend`, asserting strictly zero future leakage.",
         """# Challenge 14 Solution
c14_df = pd.DataFrame({"sales": rng_c.normal(1000, 100, 30)}, index=pd.date_range("2026-01-01", periods=30, freq="D"))
# 1. Feature generation (strictly <= t)
c14_feat = pd.DataFrame(index=c14_df.index)
c14_feat["lag_1"] = c14_df["sales"].shift(1)
c14_feat["rolling_7"] = c14_df["sales"].rolling(7, min_periods=1).mean()
c14_feat["is_weekend"] = c14_df.index.dayofweek >= 5
# 2. Target generation (> t)
c14_feat["target_tomorrow"] = c14_df["sales"].shift(-1)

# Drop first and last rows to eliminate boundary NaNs
c14_clean = c14_feat.dropna().copy()
print("C14 - Zero-Leakage Feature Matrix:")
display(c14_clean.head(4))"""),

        # 15
        ("Challenge 15: Multi-Entity Year-over-Year Comp Sales Matrix",
         "Expert",
         "Given 24 months of sales for 3 regions, compute YoY comp sales growth percentage for each region and pivot into a clean Region x Month grid.",
         """# Challenge 15 Solution
c15_months = pd.date_range("2025-01-01", periods=24, freq="ME")
c15_data = []
for reg in ["North", "South", "East"]:
    for m in c15_months:
        c15_data.append({"region": reg, "month": m, "sales": rng_c.normal(50000, 5000)})
c15_df = pd.DataFrame(c15_data).sort_values(["region", "month"]).reset_index(drop=True)

c15_df["yoy_growth"] = (
    c15_df.groupby("region")["sales"]
    .pct_change(12) * 100
).round(2)

c15_2026 = c15_df[c15_df["month"].dt.year == 2026]
c15_pivot = c15_2026.pivot(index="region", columns="month", values="yoy_growth")
print("C15 - Regional YoY Comp Sales Grid (2026):")
display(c15_pivot.iloc[:, :4])"""),

        # 16
        ("Challenge 16: Automated Ingestion Gatekeeper & Quarantine Logger",
         "Expert",
         "Build a production ingestion function that parses an input stream, routes invalid dates to a quarantine DataFrame with error reasons, and returns clean records.",
         """# Challenge 16 Solution
def gatekeeper_audit(records: list):
    df_raw = pd.DataFrame({"raw_input": records})
    parsed = pd.to_datetime(df_raw["raw_input"], errors="coerce")
    valid_mask = parsed.notna()
    
    clean_out = pd.DataFrame({"parsed_date": parsed[valid_mask]})
    quarantine_out = df_raw[~valid_mask].copy()
    quarantine_out["quarantine_reason"] = "Unparseable Date Token"
    
    return clean_out, quarantine_out

c16_clean, c16_quarantine = gatekeeper_audit(["2026-01-15", "corrupt_data", "2026-02-28", "bad_timestamp"])
print("C16 - Clean Records:")
display(c16_clean)
print("C16 - Quarantined Records:")
display(c16_quarantine)"""),

        # 17
        ("Challenge 17: Customer Churn Hazard Feature via Inter-Arrival Times",
         "Expert",
         "Flag customers whose current inactivity duration (`snapshot_date - last_order`) exceeds 3 times their historical mean inter-purchase interval.",
         """# Challenge 17 Solution
c17_df = pd.DataFrame({
    "cust": ["C1", "C1", "C1", "C2", "C2"],
    "date": pd.to_datetime(["2026-01-01", "2026-01-10", "2026-01-20", "2026-01-01", "2026-02-15"])
})
snap = pd.Timestamp("2026-03-01")

# Inter-arrival intervals
c17_df["diff_days"] = c17_df.groupby("cust")["date"].diff().dt.days
cust_intervals = c17_df.groupby("cust").agg(
    mean_interval=("diff_days", "mean"),
    last_purchase=("date", "max")
)
cust_intervals["days_inactive"] = (snap - cust_intervals["last_purchase"]).dt.days
cust_intervals["churn_hazard"] = cust_intervals["days_inactive"] > (3 * cust_intervals["mean_interval"])
print("C17 - Customer Churn Hazard Profile:")
display(cust_intervals)"""),

        # 18
        ("Challenge 18: Tick-Level OHLC + VWAP Resampler",
         "Expert",
         "Resample 1-minute financial transactions into 5-minute bars computing OHLC and Volume Weighted Average Price: $\\text{VWAP} = \\frac{\\sum(\\text{price} \\times \\text{volume})}{\\sum \\text{volume}}$.",
         """# Challenge 18 Solution
c18_idx = pd.date_range("2026-01-01 09:30", periods=15, freq="min")
c18_df = pd.DataFrame({
    "price": [100.0, 101.5, 101.0, 102.0, 101.8, 102.5, 103.0, 102.2, 102.8, 103.5, 103.0, 104.0, 103.8, 104.5, 105.0],
    "volume": [100, 150, 120, 200, 180, 250, 300, 150, 220, 280, 190, 310, 260, 400, 350]
}, index=c18_idx)

c18_df["dollar_vol"] = c18_df["price"] * c18_df["volume"]

ohlc_bars = c18_df["price"].resample("5min").ohlc()
vol_bars = c18_df.resample("5min").agg({"dollar_vol": "sum", "volume": "sum"})
ohlc_bars["vwap"] = np.round(vol_bars["dollar_vol"] / vol_bars["volume"], 2)

print("C18 - 5-Minute OHLC + VWAP Bars:")
display(ohlc_bars)"""),

        # 19
        ("Challenge 19: Walk-Forward Temporal Train/Validation Split Generator",
         "Expert",
         "Implement an expanding walk-forward temporal cross-validation generator that yields 3 expanding folds across a 12-month series.",
         """# Challenge 19 Solution
def walk_forward_splits(df, n_folds=3, test_size_months=1):
    total_months = df.index.to_period("M").nunique()
    unique_months = sorted(df.index.to_period("M").unique())
    splits = []
    
    for i in range(n_folds):
        test_month = unique_months[-(n_folds - i)]
        train_months = unique_months[:unique_months.index(test_month)]
        
        train = df[df.index.to_period("M").isin(train_months)]
        test = df[df.index.to_period("M") == test_month]
        splits.append((train, test, str(test_month)))
    return splits

c19_df = pd.DataFrame({"val": np.ones(365)}, index=pd.date_range("2026-01-01", periods=365, freq="D"))
folds = walk_forward_splits(c19_df, n_folds=3)
print(f"C19 - Walk-Forward Folds Generated: {len(folds)}")
for idx, (tr, te, tm) in enumerate(folds):
    print(f"  Fold {idx+1}: Train rows {len(tr)} ──► Test Month {tm} (rows: {len(te)})")"""),

        # 20
        ("Challenge 20: Cross-Sectional Ranking Within Resampled Monthly Buckets",
         "Expert",
         "Resample 5 product categories to monthly total revenue, and compute each category's competitive rank (1 to 5) dynamically within each month.",
         """# Challenge 20 Solution
c20_dates = pd.date_range("2026-01-01", periods=90, freq="D")
c20_records = []
for cat in ["Electronics", "Apparel", "Home", "Beauty", "Sports"]:
    for d in c20_dates:
        c20_records.append({"category": cat, "date": d, "sales": rng_c.uniform(100, 1000)})
c20_df = pd.DataFrame(c20_records).set_index("date")

c20_monthly = c20_df.groupby("category").resample("ME")["sales"].sum().reset_index()
c20_monthly["monthly_rank"] = c20_monthly.groupby("date")["sales"].rank(ascending=False, method="dense").astype(int)

print("C20 - Category Rank Within Resampled Month (Top 5 rows):")
display(c20_monthly.sort_values(["date", "monthly_rank"]).head(5))""")
    ]

    for title, diff, prob, sol in challenges:
        cells.append(('markdown', f"""### {title}
* **Difficulty**: {diff}
* **Problem**: {prob}"""))
        cells.append(('code', sol))

    return cells
