"""
part02_calendar_cyclical_and_hours.py - Part 2: Calendar, Weekday, Business-Day, Progress, Cyclical & Intraday Features
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 9: Basic Calendar Features
    cells.append(('markdown', """## Part 2: Calendar, Weekday, Business-Day, Progress, Cyclical & Intraday Features

---

### 8. Basic Calendar Features

#### 1. Concept
Calendar features extract discrete temporal components from timestamps into tabular columns: year, quarter, month, week, day, weekday, day-of-year, and boundary flags (month-end, quarter-end).

#### 2. Intuition
Human socio-economic behavior is strictly governed by calendar rhythms: paycheck schedules, fiscal year reporting, school calendars, holiday shopping sprees, and seasonal weather patterns. A model without calendar features must infer these periodicity patterns indirectly or fail to capture them altogether.

#### 3. Mathematical Formulation
Given timestamp $t_i$:

$$\\text{Year}(t_i) \\in \\mathbb{Z}^+, \\quad \\text{Month}(t_i) \\in \\{1,\\dots,12\\}, \\quad \\text{Day}(t_i) \\in \\{1,\\dots,31\\}$$

$$\\text{DayOfWeek}(t_i) \\in \\{0,\\dots,6\\} \\quad (0=\\text{Monday}, 6=\\text{Sunday})$$

$$\\text{DayOfYear}(t_i) \\in \\{1,\\dots,366\\}$$

Boundary indicators:

$$\\mathbb{I}_{\\text{MonthEnd}}(t_i) = \\begin{cases} 1 & \\text{if } \\text{Day}(t_i) = \\text{DaysInMonth}(t_i) \\\\ 0 & \\text{otherwise} \\end{cases}$$

#### 4. Small Example & 5. Implementation
Let us implement a vectorized calendar extractor and evaluate its predictive potential.
"""))

    # Cell: Calendar extraction implementation
    cells.append(('code', """# Cell 5: Calendar Feature Extraction
def extract_calendar_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    \"\"\"
    Extracts high-dimensional calendar components from a datetime column.
    All operations are strictly point-in-time and vectorized.
    \"\"\"
    dt = df[datetime_col].dt
    cal_df = pd.DataFrame(index=df.index)
    
    cal_df['year'] = dt.year.astype(np.int16)
    cal_df['quarter'] = dt.quarter.astype(np.int8)
    cal_df['month'] = dt.month.astype(np.int8)
    cal_df['week'] = dt.isocalendar().week.astype(np.int8)
    cal_df['day'] = dt.day.astype(np.int8)
    cal_df['dayofweek'] = dt.dayofweek.astype(np.int8)
    cal_df['dayofyear'] = dt.dayofyear.astype(np.int16)
    
    # Boundary and period indicators
    cal_df['is_weekend'] = (cal_df['dayofweek'] >= 5).astype(np.int8)
    cal_df['is_month_start'] = dt.is_month_start.astype(np.int8)
    cal_df['is_month_end'] = dt.is_month_end.astype(np.int8)
    cal_df['is_quarter_start'] = dt.is_quarter_start.astype(np.int8)
    cal_df['is_quarter_end'] = dt.is_quarter_end.astype(np.int8)
    cal_df['is_year_start'] = dt.is_year_start.astype(np.int8)
    cal_df['is_year_end'] = dt.is_year_end.astype(np.int8)
    
    return cal_df

calendar_feats = extract_calendar_features(raw_df.head(1000), 'transaction_datetime')
print("Extracted Calendar Features (Sample 5 rows):")
display(calendar_feats.head())
"""))

    # Section 10: Weekday Features
    cells.append(('markdown', """### 9. Weekday Features & Domain Behavior

#### 1. Concept & Intuition
Consumer and enterprise behavior diverges dramatically between weekdays and weekends:
- **B2B / Enterprise**: Activity peaks Tuesday–Thursday during business hours; weekends drop to near zero.
- **B2C / E-Commerce**: Browsing increases on weekday evenings; transaction checkout volume surges Saturday–Sunday.
- **Financial Banking**: Settlement delays and clearinghouse cutoffs occur exclusively on business days.

Let us inspect aggregate transaction behavior across all 7 days of the week on our 100,000 transaction dataset.
"""))

    # Cell: Weekday analysis code
    cells.append(('code', """# Cell 6: Weekday Transaction Dynamics Analysis
weekday_stats = raw_df.assign(
    weekday_name=raw_df['transaction_datetime'].dt.day_name(),
    dayofweek=raw_df['transaction_datetime'].dt.dayofweek,
    is_weekend=(raw_df['transaction_datetime'].dt.dayofweek >= 5).astype(int)
).groupby(['dayofweek', 'weekday_name', 'is_weekend']).agg(
    transaction_count=('transaction_amount', 'count'),
    mean_amount=('transaction_amount', 'mean'),
    median_amount=('transaction_amount', 'median'),
    mean_discount=('discount', 'mean'),
    total_revenue=('transaction_amount', 'sum')
).reset_index().sort_values('dayofweek')

weekday_stats['volume_pct'] = np.round((weekday_stats['transaction_count'] / len(raw_df)) * 100, 2)
print("Aggregated Behavior by Day of Week:")
display(weekday_stats[['weekday_name', 'is_weekend', 'transaction_count', 'volume_pct', 'mean_amount', 'mean_discount']])
"""))

    # Section 11: Business-Day Features
    cells.append(('markdown', """### 10. Business-Day Features: Calendar vs. Working Days

#### 1. Concept & Intuition
A standard calendar treats every day identically. In finance, supply chain, and B2B SaaS, **calendar days** and **business days** represent fundamentally different physical realities. An order placed on Friday afternoon that delivers on Monday took **3 calendar days** but only **1 business day**. Failing to model business days introduces spurious noise into delivery delay predictions and SLA compliance models.

#### 2. Mathematical Formulation
Let $\\mathcal{B} \\subset \\mathbb{Z}^+$ be the set of working days (excluding weekends and statutory holidays).
For date $t_i$:

$$\\mathbb{I}_{\\text{BusDay}}(t_i) = \\begin{cases} 1 & \\text{if } t_i \\in \\mathcal{B} \\\\ 0 & \\text{otherwise} \\end{cases}$$

$$\\Delta_{\\text{prevBus}}(t_i) = \\min \\{ k \\ge 0 : (t_i - k\\text{ days}) \\in \\mathcal{B} \\}$$

$$\\Delta_{\\text{nextBus}}(t_i) = \\min \\{ k \\ge 0 : (t_i + k\\text{ days}) \\in \\mathcal{B} \\}$$
"""))

    # Cell: Business-Day Implementation
    cells.append(('code', """# Cell 7: Business-Day Features Implementation
def extract_business_day_features(dates: pd.Series) -> pd.DataFrame:
    \"\"\"
    Computes business-day indicator, days elapsed since previous business day,
    and days until next business day.
    \"\"\"
    # Standard business days: Monday=0 to Friday=4
    dow = dates.dt.dayofweek
    is_busday = (dow < 5).astype(np.int8)
    
    # Days since previous business day:
    # Saturday (5) -> 1 day since Friday; Sunday (6) -> 2 days since Friday; Weekdays -> 0
    days_since_prev_bus = np.where(dow == 5, 1, np.where(dow == 6, 2, 0)).astype(np.int8)
    
    # Days until next business day:
    # Saturday (5) -> 2 days until Monday; Sunday (6) -> 1 day until Monday; Weekdays -> 0
    days_until_next_bus = np.where(dow == 5, 2, np.where(dow == 6, 1, 0)).astype(np.int8)
    
    return pd.DataFrame({
        'is_business_day': is_busday,
        'days_since_prev_bus_day': days_since_prev_bus,
        'days_until_next_bus_day': days_until_next_bus
    }, index=dates.index)

sample_dates = pd.date_range('2024-05-30', periods=7, freq='D')
sample_bus_df = pd.DataFrame({'date': sample_dates, 'day_name': sample_dates.day_name()})
bus_feats = extract_business_day_features(sample_bus_df['date'])
print("Business-Day Feature Validation:")
display(pd.concat([sample_bus_df, bus_feats], axis=1))
"""))

    # Section 12: Month and Quarter Progress Features
    cells.append(('markdown', """### 11. Month, Quarter & Year Progress Features

#### 1. Concept
Instead of merely encoding raw day numbers (which vary in length across months: 28, 29, 30, 31), normalized **progress metrics** project any point in time onto a continuous unit scale $[0, 1]$.

#### 2. Mathematical Formulation

$$\\text{MonthProgress}(t_i) = \\frac{\\text{Day}(t_i) - 1}{\\text{DaysInMonth}(t_i) - 1}$$

$$\\text{QuarterProgress}(t_i) = \\frac{\\text{DayOfQuarter}(t_i) - 1}{\\text{DaysInQuarter}(t_i) - 1}$$

$$\\text{YearProgress}(t_i) = \\frac{\\text{DayOfYear}(t_i) - 1}{\\text{DaysInYear}(t_i) - 1}$$

#### 3. Practical Value
Normalized progress features capture:
1. **Sales quota urgency**: Corporate procurement teams rush to exhaust budgets during the final $10\\%$ of each quarter.
2. **Subscription renewals**: Consumer billing happens disproportionately on the 1st or 15th.
3. **Paycheck spending bursts**: End-of-month and mid-month liquidity cycles.
"""))

    # Cell: Progress features code
    cells.append(('code', """# Cell 8: Vectorized Temporal Progress Features
def extract_temporal_progress_features(dates: pd.Series) -> pd.DataFrame:
    \"\"\"
    Calculates normalized fraction of elapsed time within month, quarter, and year.
    \"\"\"
    dt = dates.dt
    days_in_month = dt.days_in_month
    day_of_month = dt.day
    
    month_progress = (day_of_month - 1) / (days_in_month - 1).clip(lower=1)
    days_remaining_month = days_in_month - day_of_month
    
    # Quarter calculation
    q_start_month = (dt.quarter - 1) * 3 + 1
    # Day of year normalized
    year_progress = (dt.dayofyear - 1) / np.where(dt.is_leap_year, 365, 364)
    
    return pd.DataFrame({
        'day_of_month': day_of_month,
        'days_in_month': days_in_month,
        'days_remaining_in_month': days_remaining_month,
        'month_progress': np.round(month_progress, 4),
        'year_progress': np.round(year_progress, 4)
    }, index=dates.index)

progress_demo = extract_temporal_progress_features(raw_df['transaction_datetime'].iloc[::20000])
print("Temporal Progress Features Across Dataset Subsample:")
display(progress_demo)
"""))

    # Section 13: Cyclical Encoding
    cells.append(('markdown', """### 12. Cyclical Encoding via Sine and Cosine Transformations

#### 1. Concept
Periodic temporal features—such as hour of day (0–23), day of week (0–6), and month of year (1–12)—are inherently **cyclical**. However, standard ordinal encoding places December ($12$) at the maximum distance from January ($1$), even though physically they are only 1 month apart!

#### 2. The Euclidean Distance Problem
Let $x$ be the month index. Under ordinal distance:

$$d(12, 1) = |12 - 1| = 11$$

$$d(6, 7) = |6 - 7| = 1$$

A linear or distance-based model (KNN, SVM, Neural Network, Logistic Regression) assumes December and January are polar opposites. Tree models are forced to create disjoint splits ($x \\ge 12$ OR $x \\le 1$) to capture winter behavior.

#### 3. Mathematical Formulation: Polar Coordinate Projection
To preserve cyclic topology, we project the scalar feature onto the 2D unit circle using trigonometric mapping:

$$x_{\\sin} = \\sin\\left(2\\pi \\frac{x - x_{\\min}}{\\text{Period}}\\right)$$

$$x_{\\cos} = \\cos\\left(2\\pi \\frac{x - x_{\\min}}{\\text{Period}}\\right)$$

Where:
- For **Month**: $x \\in \\{1,\\dots,12\\}$, $\\text{Period} = 12$.
- For **Day of Week**: $x \\in \\{0,\\dots,6\\}$, $\\text{Period} = 7$.
- For **Hour**: $x \\in \\{0,\\dots,23\\}$, $\\text{Period} = 24$.
- For **Day of Year**: $x \\in \\{1,\\dots,366\\}$, $\\text{Period} = 365.25$.

Now, the Euclidean distance between December ($12$) and January ($1$) on the unit circle is:

$$d((x_{\\sin, 12}, x_{\\cos, 12}), (x_{\\sin, 1}, x_{\\cos, 1})) = 2\\sin\\left(\\frac{\\pi}{12}\\right) \\approx 0.5176$$

Identical to the distance between June ($6$) and July ($7$)!
"""))

    # Cell: Cyclical encoding code & unit circle plot
    cells.append(('code', """# Cell 9: Cyclical Encoding Implementation & Unit Circle Geometry
def cyclical_encode(series: pd.Series, period: float, offset: float = 0.0) -> pd.DataFrame:
    \"\"\"
    Maps a periodic integer series onto sine and cosine components.
    \"\"\"
    scaled_rad = 2 * np.pi * (series - offset) / period
    sin_feat = np.sin(scaled_rad)
    cos_feat = np.cos(scaled_rad)
    col_name = series.name if series.name else 'feat'
    return pd.DataFrame({
        f'{col_name}_sin': np.round(sin_feat, 6),
        f'{col_name}_cos': np.round(cos_feat, 6)
    }, index=series.index)

# Demo on 12 calendar months
months_series = pd.Series(np.arange(1, 13), name='month')
cyclical_months = cyclical_encode(months_series, period=12, offset=1)
cyclical_demo = pd.concat([months_series, cyclical_months], axis=1)
print("12-Month Cyclical Encoding Table:")
display(cyclical_demo)

# Visualization 1: Unit Circle Projection of 12 Calendar Months
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(111)
circle = plt.Circle((0, 0), 1.0, fill=False, linestyle='--', alpha=0.7)
ax.add_artist(circle)

sin_vals = cyclical_demo['month_sin'].values
cos_vals = cyclical_demo['month_cos'].values

# Scatter plot of month coordinates
ax.scatter(sin_vals, cos_vals, s=120)
for i, name in enumerate(month_names):
    ax.annotate(f" {name} ({i+1})", (sin_vals[i], cos_vals[i]), fontsize=11, fontweight='bold')

ax.axhline(0, linestyle=':', alpha=0.5)
ax.axvline(0, linestyle=':', alpha=0.5)
ax.set_xlim(-1.25, 1.25)
ax.set_ylim(-1.25, 1.25)
ax.set_title("Cyclical Encoding: Continuous Unit Circle Projection of 12 Months", fontsize=13, pad=15)
ax.set_xlabel("Sine Component (sin(2π * (month-1) / 12))", fontsize=11)
ax.set_ylabel("Cosine Component (cos(2π * (month-1) / 12))", fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    # Section 14: Hour-of-Day Features
    cells.append(('markdown', """### 13. Hour-of-Day & Intraday Temporal Features

#### 1. Concept & Intuition
For transaction logs, clickstreams, fraud detection, server telemetry, and call center logs, intraday timestamps contain rich behavioral signals. Fraud attempts spike between 01:00 and 04:00 (low customer monitoring); enterprise transactions occur during business hours; mobile orders peak during commuting hours and late evening relaxation.

#### 2. Intraday Feature Suite
- `hour`: Integer 0 to 23.
- `minute`: Integer 0 to 59.
- `hour_block`: Categorical time bin ('Night' [0-6), 'Morning' [6-12), 'Afternoon' [12-18), 'Evening' [18-24)).
- `is_business_hours`: Binary indicator for [09:00, 17:00) on weekdays.
- `is_peak_hours`: Binary indicator for lunchtime (12:00–14:00) or evening shopping peak (19:00–21:00).
- `hour_sin`, `hour_cos`: Continuous circular representations with period = 24.
"""))

    # Cell: Intraday extraction code & activity distribution plot
    cells.append(('code', """# Cell 10: Intraday Feature Extraction & Activity Profile
def extract_intraday_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    \"\"\"
    Vectorized extraction of intraday temporal features and cyclical representations.
    \"\"\"
    dt = df[datetime_col].dt
    hour = dt.hour
    minute = dt.minute
    dow = dt.dayofweek
    
    # Hour blocks
    hour_block = pd.cut(
        hour,
        bins=[-1, 5, 11, 17, 23],
        labels=['Night', 'Morning', 'Afternoon', 'Evening']
    )
    
    # Business hours: Monday-Friday between 09:00 and 17:00
    is_bus_hours = ((dow < 5) & (hour >= 9) & (hour < 17)).astype(np.int8)
    
    # Peak shopping hours: 12-14 or 19-21
    is_peak_hours = (((hour >= 12) & (hour < 14)) | ((hour >= 19) & (hour < 21))).astype(np.int8)
    
    # Cyclical hour encoding
    scaled_rad = 2 * np.pi * hour / 24.0
    hour_sin = np.round(np.sin(scaled_rad), 6)
    hour_cos = np.round(np.cos(scaled_rad), 6)
    
    return pd.DataFrame({
        'hour': hour.astype(np.int8),
        'minute': minute.astype(np.int8),
        'hour_block': hour_block,
        'is_business_hours': is_bus_hours,
        'is_peak_hours': is_peak_hours,
        'hour_sin': hour_sin,
        'hour_cos': hour_cos
    }, index=df.index)

intraday_feats = extract_intraday_features(raw_df, 'transaction_datetime')
print("Intraday Features Summary:")
display(intraday_feats.head())

# Visualization 2: Hourly Transaction Volume Distribution
hourly_dist = intraday_feats['hour'].value_counts().sort_index()
fig = plt.figure(figsize=(10, 5))
ax = fig.add_subplot(111)
ax.plot(hourly_dist.index, hourly_dist.values, marker='o', linewidth=2)
ax.set_title("Intraday Distribution: Transaction Volume by Hour of Day", fontsize=13, pad=12)
ax.set_xlabel("Hour of Day (0 to 23)", fontsize=11)
ax.set_ylabel("Total Transactions Recorded", fontsize=11)
ax.set_xticks(range(0, 24))
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    return cells
