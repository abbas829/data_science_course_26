"""
part02_matplotlib_mastery_layouts.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Sections 6 - 17: Matplotlib Architecture, OO API, GridSpec, Subplots, Axis Control, Log Scales,
                 Date Formatting, Annotations, Direct Labeling, Color Theory, Accessibility, Seaborn Theming
"""

def get_cells():
    cells = []

    # Section 6: Matplotlib Architecture
    cells.append(('markdown', """---
## 6. MATPLOTLIB ARCHITECTURE: STATE-BASED VS OBJECT-ORIENTED API

Matplotlib possesses a dual personality originating from its historical emulation of MATLAB:
1. **The Pyplot State-Machine (`plt.*`)**: Tracks the "current" figure and "current" axes in a global hidden state. Simple for quick exploratory single-line plots, but catastrophic for complex, multi-panel production engineering.
2. **The Object-Oriented (OO) API (`fig, ax = plt.subplots(...)`)**: Explicitly instantiates and manipulates canvas containers (`Figure`) and plotting viewports (`Axes`).

```text
    MATPLOTLIB OBJECT-ORIENTED HIERARCHY
   ┌──────────────────────────────────────────────────────────────┐
   │ Figure (Canvas Container)                                    │
   │                                                              │
   │   ┌──────────────────────────┐   ┌─────────────────────────┐ │
   │   │ Axes 1 (Plotting Area)   │   │ Axes 2 (Plotting Area)  │ │
   │   │  ├─ XAxis (Ticks/Labels) │   │  ├─ XAxis (Ticks/Labels)│ │
   │   │  ├─ YAxis (Ticks/Labels) │   │  ├─ YAxis (Ticks/Labels)│ │
   │   │  ├─ Spines (Borders)     │   │  ├─ Spines (Borders)    │ │
   │   │  ├─ Lines / Bars / Text  │   │  ├─ Lines / Bars / Text │ │
   │   │  └─ Title / Legend       │   │  └─ Title / Legend      │ │
   │   └──────────────────────────┘   └─────────────────────────┘ │
   └──────────────────────────────────────────────────────────────┘
```

### Why Senior Engineers Exclusively Use the OO API:
* **Thread Safety & Encapsulation**: No global mutation of shared visual state.
* **Deterministic Layout Control**: Direct programmatic access to sub-elements across nested grids.
* **Component Reusability**: Plotting functions accept `ax: plt.Axes` as a parameter and decorate it cleanly without touching the surrounding figure.
"""))

    # Section 7: Figure and Axes Deep Dive
    cells.append(('markdown', """---
## 7. ANATOMY OF A PROFESSIONAL CANVAS: FIGURE AND AXES

Every pixel on a visualization must serve an informational purpose. In the OO paradigm:
* `Figure`: The top-level bounding canvas, controlling DPI, background fill, dimensions, and overall title (`suptitle`).
* `Axes`: The coordinate system containing data, spines (top, right, bottom, left), ticks, labels, and plot elements.

Let us construct an enterprise-grade financial baseline chart illustrating complete axis, spine, and tick control.
"""))

    cells.append(('code', """# Professional Figure & Axes Architecture Demonstration
import matplotlib.ticker as ticker

# Aggregate monthly sales & profit for 2024-2025
monthly_perf = (
    df.set_index('date')
    .resample('ME')[['sales', 'profit']]
    .sum()
    .reset_index()
)

# Initialize Figure and single Axes with explicit DPI and dimensions
fig, ax = plt.subplots(figsize=(12, 5.5), dpi=100)

# Render primary data elements
ax.plot(monthly_perf['date'], monthly_perf['sales'] / 1e3, 
        color='#1f77b4', linewidth=2.5, marker='o', markersize=5, label='Gross Sales ($K)')
ax.plot(monthly_perf['date'], monthly_perf['profit'] / 1e3, 
        color='#2ca02c', linewidth=2.5, marker='s', markersize=5, linestyle='--', label='Net Profit ($K)')

# Professional Spine Discipline: Despine top and right borders (maximize data-ink ratio)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#888888')
ax.spines['bottom'].set_color('#888888')

# Tick & Grid Optimization
ax.tick_params(axis='both', which='major', labelsize=10, colors='#333333')
ax.grid(True, linestyle=':', alpha=0.6, color='#bbbbbb')
ax.set_axisbelow(True)  # Gridlines strictly behind data lines

# Professional Typography & Hierarchy
ax.set_title("Enterprise Omnichannel Performance: Monthly Sales vs. Profit (2024–2025)", 
             fontsize=14, fontweight='bold', pad=15, loc='left', color='#111111')
ax.set_xlabel("Operational Month", fontsize=11, labelpad=10, fontweight='semibold')
ax.set_ylabel("Revenue & Earnings ($ in Thousands)", fontsize=11, labelpad=10, fontweight='semibold')

# Currency Formatter
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"${x:,.0f}K"))

# Selective Legend Positioning
ax.legend(frameon=True, facecolor='#ffffff', edgecolor='#dddddd', fontsize=10, loc='upper left')

plt.tight_layout()
plt.show()
"""))

    # Section 8: Multi-Axis Layouts with GridSpec
    cells.append(('markdown', """---
## 8. MULTI-AXIS CANVAS ARCHITECTURES: SUBPLOTS & GRIDSPEC

When a single view cannot represent multivariate relationships without visual collision, engineers use **Multi-Axis Layouts**.
* `plt.subplots(nrows, ncols)`: Efficient for uniform $M \\times N$ grids.
* `matplotlib.gridspec.GridSpec`: Necessary for non-uniform, asymmetrical, dashboard-style layouts where primary visual elements demand greater canvas real estate.

Below, we construct an asymmetrical executive layout featuring a hero trend chart alongside two supporting analytical panels.
"""))

    cells.append(('code', """# Asymmetrical Multi-Panel Dashboard Layout via GridSpec
import matplotlib.gridspec as gridspec

fig = plt.figure(figsize=(14, 8), dpi=100)
gs = gridspec.GridSpec(nrows=2, ncols=2, width_ratios=[1.4, 1.0], height_ratios=[1.0, 1.0], hspace=0.35, wspace=0.25)

# Panel 1: Hero Chart - Spanning both rows on the left
ax_hero = fig.add_subplot(gs[:, 0])

# Panel 2: Upper Right - Category Profitability
ax_top_right = fig.add_subplot(gs[0, 1])

# Panel 3: Lower Right - Regional Return Rates
ax_bot_right = fig.add_subplot(gs[1, 1])

# --- Plot 1: Hero - Daily Rolling 30-Day Sales Velocity ---
daily_sales = df.set_index('date').resample('D')['sales'].sum()
rolling_sales = daily_sales.rolling(30, min_periods=7).mean() / 1e3

ax_hero.plot(daily_sales.index, daily_sales / 1e3, color='#b0c4de', alpha=0.5, linewidth=0.8, label='Daily Sales')
ax_hero.plot(rolling_sales.index, rolling_sales, color='#0f4c81', linewidth=2.5, label='30-Day Trailing Velocity')
ax_hero.set_title("A. Trailing 30-Day Revenue Velocity ($K / Day)", fontsize=12, fontweight='bold', loc='left')
ax_hero.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax_hero.spines['top'].set_visible(False)
ax_hero.spines['right'].set_visible(False)
ax_hero.legend(loc='upper left', frameon=False)
ax_hero.grid(True, linestyle=':', alpha=0.5)

# --- Plot 2: Category Profit Margins ---
cat_summary = df.groupby('category').agg({'sales': 'sum', 'profit': 'sum'}).reset_index()
cat_summary['margin_pct'] = (cat_summary['profit'] / cat_summary['sales']) * 100
colors = ['#2ca02c' if m >= 25 else '#ff7f0e' for m in cat_summary['margin_pct']]

ax_top_right.barh(cat_summary['category'], cat_summary['margin_pct'], color=colors, height=0.55)
ax_top_right.set_title("B. Profit Margin (%) by Product Category", fontsize=11, fontweight='bold', loc='left')
ax_top_right.set_xlabel("Margin %", fontsize=9)
ax_top_right.xaxis.set_major_formatter(ticker.PercentFormatter())
ax_top_right.spines['top'].set_visible(False)
ax_top_right.spines['right'].set_visible(False)
for idx, row in cat_summary.iterrows():
    ax_top_right.text(row['margin_pct'] + 0.8, idx, f"{row['margin_pct']:.1f}%", va='center', fontsize=9, fontweight='semibold')
ax_top_right.set_xlim(0, max(cat_summary['margin_pct']) * 1.25)
ax_top_right.grid(axis='x', linestyle=':', alpha=0.5)

# --- Plot 3: Return Rate by Region ---
region_returns = df.groupby('region')['returned'].mean().reset_index()
region_returns['return_pct'] = region_returns['returned'] * 100
region_returns.sort_values('return_pct', ascending=True, inplace=True)

ax_bot_right.bar(region_returns['region'], region_returns['return_pct'], color='#d62728', alpha=0.75, width=0.5)
ax_bot_right.set_title("C. Merchandise Return Rate (%) by Region", fontsize=11, fontweight='bold', loc='left')
ax_bot_right.set_ylabel("Return %", fontsize=9)
ax_bot_right.yaxis.set_major_formatter(ticker.PercentFormatter())
ax_bot_right.spines['top'].set_visible(False)
ax_bot_right.spines['right'].set_visible(False)
for idx, row in region_returns.reset_index().iterrows():
    ax_bot_right.text(idx, row['return_pct'] + 0.3, f"{row['return_pct']:.1f}%", ha='center', fontsize=9)
ax_bot_right.set_ylim(0, max(region_returns['return_pct']) * 1.3)
ax_bot_right.grid(axis='y', linestyle=':', alpha=0.5)

plt.suptitle("Omnichannel Enterprise Diagnostic Panel: 2024–2025 Overview", fontsize=15, fontweight='bold', y=0.98)
plt.show()
"""))

    # Section 9: Subplots for Analytical Comparison
    cells.append(('markdown', """---
## 9. SUBPLOTS FOR ANALYTICAL COMPARISON: ALIGNED TIME AXES

When investigating multivariate temporal interactions, stacking separate metrics with **horizontally shared X-axes (`sharex=True`)** allows the eye to perform instant vertical cross-sectional comparisons across identical time slices.

Below, we align four synchronized corporate metrics:
1. Gross Monthly Sales
2. Net Monthly Profit
3. Total Monthly Order Volume
4. Average Monthly Discount Tier
"""))

    cells.append(('code', """# Vertically Synchronized Analytical Time-Series Stacking
monthly_metrics = df.set_index('date').resample('ME').agg({
    'sales': 'sum',
    'profit': 'sum',
    'transaction_id': 'count',
    'discount': 'mean'
}).rename(columns={'transaction_id': 'orders'})

fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(13, 10), sharex=True, dpi=100)
dates = monthly_metrics.index

# Subplot 1: Sales
axes[0].plot(dates, monthly_metrics['sales'] / 1e3, color='#1f77b4', lw=2.2, marker='o', ms=4)
axes[0].set_ylabel("Sales ($K)", fontweight='bold', fontsize=9)
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
axes[0].set_title("Synchronized Temporal Variance Diagnostic (Aligned Time Axes)", fontsize=13, fontweight='bold', loc='left', pad=10)

# Subplot 2: Profit
axes[1].plot(dates, monthly_metrics['profit'] / 1e3, color='#2ca02c', lw=2.2, marker='s', ms=4)
axes[1].set_ylabel("Profit ($K)", fontweight='bold', fontsize=9)
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))

# Subplot 3: Order Volume
axes[2].plot(dates, monthly_metrics['orders'], color='#9467bd', lw=2.2, marker='^', ms=4)
axes[2].set_ylabel("Orders", fontweight='bold', fontsize=9)
axes[2].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{x:,.0f}"))

# Subplot 4: Average Discount Tier
axes[3].plot(dates, monthly_metrics['discount'] * 100, color='#d62728', lw=2.2, marker='d', ms=4)
axes[3].set_ylabel("Avg Disc %", fontweight='bold', fontsize=9)
axes[3].yaxis.set_major_formatter(ticker.PercentFormatter())
axes[3].set_xlabel("Operational Calendar Month", fontweight='bold', fontsize=10)

for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 10: Professional Axis Control
    cells.append(('markdown', """---
## 10. PROFESSIONAL AXIS CONTROL & FORMATTING

Amateur visualizations display raw machine-formatted scientific notation (e.g. `1e6`) or unrounded floats (e.g. `0.23948723`). Professional charts enforce strict domain-specific formatting:
* Currency formatting: `$1,250K`, `$4.2M`
* Percentage formatting: `12.5%`
* Integer counts: `10,000`
* Explicit limits (`xlim`, `ylim`) to eliminate awkward boundary clipping.
"""))

    cells.append(('code', """# Domain Formatting with Custom Matplotlib Formatters
fig, ax = plt.subplots(figsize=(10, 4.5), dpi=100)

subcat_sales = df.groupby('sub_category')['sales'].sum().sort_values(ascending=True)

bars = ax.barh(subcat_sales.index, subcat_sales / 1e3, color='#3470a3', edgecolor='none', height=0.65)

# Formatting axes
ax.set_title("Total Revenue by Product Sub-Category (2024–2025)", fontsize=13, fontweight='bold', loc='left', pad=12)
ax.set_xlabel("Total Sales Volume", fontsize=10, fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"${x:,.0f}K"))
ax.set_xlim(0, (subcat_sales.max() / 1e3) * 1.15)

# Despine
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle='--', alpha=0.4)

# Direct data value callout on each bar
for bar in bars:
    w = bar.get_width()
    ax.text(w + 10, bar.get_y() + bar.get_height() / 2, f"${w:,.1f}K", va='center', ha='left', fontsize=8.5, color='#222222')

plt.tight_layout()
plt.show()
"""))

    # Section 11: Logarithmic Scales
    cells.append(('markdown', """---
## 11. LOGARITHMIC SCALES: REVEALING SKEWED POWER LAWS

In enterprise transaction logs, revenue and quantities frequently follow power-law or log-normal distributions: thousands of small transactions ($10–$50) coexist with rare enterprise transactions ($10,000+).

On a **linear scale**, the bottom 90% of data is crushed into an indistinguishable vertical stripe against the origin.
On a **logarithmic scale**, each unit represents an order of magnitude, uncovering geometric growth and multi-modal clustering across small and large transactions.
"""))

    cells.append(('code', """# Linear vs Logarithmic Scale Side-by-Side Comparison
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5), dpi=100)

# Panel 1: Linear Scale (Distorted by Extreme Values)
axes[0].hist(df['sales'], bins=60, color='#1f77b4', edgecolor='white', alpha=0.85)
axes[0].set_title("A. Linear Scale: Distribution Crushed at Origin", fontsize=11, fontweight='bold', loc='left')
axes[0].set_xlabel("Transaction Sales ($)", fontsize=10)
axes[0].set_ylabel("Frequency", fontsize=10)
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{x:,.0f}"))
axes[0].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
axes[0].grid(True, linestyle=':', alpha=0.4)

# Panel 2: Logarithmic Scale (Symmetrical Pattern Unveiled)
axes[1].hist(df['sales'], bins=np.logspace(np.log10(max(1.0, df['sales'].min())), np.log10(df['sales'].max()), 60),
             color='#ff7f0e', edgecolor='white', alpha=0.85)
axes[1].set_xscale('log')
axes[1].set_title("B. Logarithmic Scale: Structural Distribution Revealed", fontsize=11, fontweight='bold', loc='left')
axes[1].set_xlabel("Transaction Sales ($ Log Scale)", fontsize=10)
axes[1].set_ylabel("Frequency", fontsize=10)
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{x:,.0f}"))
axes[1].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
axes[1].grid(True, linestyle=':', alpha=0.4)

plt.suptitle("Perceptual Distortion Audit: Linear vs Logarithmic Sales Encoding", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    # Section 12: Date Visualization
    cells.append(('markdown', """---
## 12. DATE & TEMPORAL VISUALIZATION

Time-series charts must balance granularity with visual clarity. Key professional techniques:
* **Date Locators**: Use `matplotlib.dates.MonthLocator` and `QuarterLocator` rather than automatic arbitrary tick placement.
* **Date Formatters**: Use `DateFormatter('%b %Y')` to prevent unreadable ISO date strings.
* **Rolling Trend Smoothing**: Overlay a 7-day or 30-day moving average over raw transaction volatility.
* **Milestone / Event Markers**: Annotate operational events (e.g., promotional campaigns, supply chain shocks).
"""))

    cells.append(('code', """# Advanced Date Formatting & Event Tracking
import matplotlib.dates as mdates

weekly_sales = df.set_index('date').resample('W-MON')['sales'].sum() / 1e3
rolling_4w = weekly_sales.rolling(4, min_periods=2).mean()

fig, ax = plt.subplots(figsize=(13, 5), dpi=100)

ax.plot(weekly_sales.index, weekly_sales, color='#9ecae1', lw=1.2, marker='.', alpha=0.8, label='Weekly Sales ($K)')
ax.plot(rolling_4w.index, rolling_4w, color='#08519c', lw=2.5, label='4-Week Trailing Moving Average')

# Date Locator & Formatter
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
fig.autofmt_xdate(rotation=0, ha='center')

# Event Markers (e.g., Black Friday / Cyber Monday surge)
ax.axvspan(pd.Timestamp('2024-11-20'), pd.Timestamp('2024-12-05'), color='#fee0d2', alpha=0.5, label='Q4 Promotional Surge')
ax.axvspan(pd.Timestamp('2025-11-20'), pd.Timestamp('2025-12-05'), color='#fee0d2', alpha=0.5)

# Styling
ax.set_title("Enterprise Omnichannel Weekly Revenue Trajectory with Seasonal Spans", fontsize=13, fontweight='bold', loc='left')
ax.set_ylabel("Weekly Sales ($K)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)
ax.legend(frameon=True, facecolor='#ffffff', edgecolor='#e0e0e0', loc='upper left')

plt.tight_layout()
plt.show()
"""))

    # Section 13: Annotations
    cells.append(('markdown', """---
## 13. STRATEGIC ANNOTATIONS: GUIDING COGNITIVE FOCUS

Unannotated charts force the audience to scan the canvas, calculate mental deltas, and guess the key takeaway.
Professional charts employ **Selective Annotations** with callout arrows:
* Pointing directly to all-time highs/lows.
* Documenting structural anomalies or regime shifts.
* Adding context (e.g. *"+42% YoY surge due to new enterprise hardware launch"*).
"""))

    cells.append(('code', """# Targeted Contextual Annotations with Callout Vectors
monthly_profit = df.set_index('date').resample('ME')['profit'].sum() / 1e3

fig, ax = plt.subplots(figsize=(12, 5), dpi=100)
ax.plot(monthly_profit.index, monthly_profit, color='#2b8cbe', lw=2.5, marker='o', ms=5)

# Identify All-Time Max and Min
max_date = monthly_profit.idxmax()
max_val = monthly_profit.max()

min_date = monthly_profit.idxmin()
min_val = monthly_profit.min()

# Annotate Peak
ax.annotate(
    f"All-Time Peak Profit\\n${max_val:,.1f}K\\n(Q4 Holiday Demand)",
    xy=(mdates.date2num(max_date), max_val),
    xytext=(mdates.date2num(max_date) - 80, max_val + 15),
    arrowprops=dict(facecolor='#08589e', edgecolor='none', shrink=0.08, width=1.5, headwidth=6),
    fontsize=9, fontweight='semibold', color='#08589e',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f8ff', edgecolor='#08589e', lw=0.8)
)

# Annotate Trough
ax.annotate(
    f"Operational Trough\\n${min_val:,.1f}K\\n(Post-Holiday Returns)",
    xy=(mdates.date2num(min_date), min_val),
    xytext=(mdates.date2num(min_date) + 30, min_val - 20),
    arrowprops=dict(facecolor='#cb181d', edgecolor='none', shrink=0.08, width=1.5, headwidth=6),
    fontsize=9, fontweight='semibold', color='#cb181d',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff5f0', edgecolor='#cb181d', lw=0.8)
)

ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_title("Monthly Net Profit Trajectory with Critical Strategic Callouts", fontsize=13, fontweight='bold', loc='left')
ax.set_ylabel("Net Profit ($K)", fontweight='semibold')
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 14: Direct Labeling
    cells.append(('markdown', """---
## 14. DIRECT LABELING VS. THE LEGEND DISCONNECT

Traditional legends create a cognitive bottleneck known as the **Split-Attention Effect**: the reader's eyes must repeatedly dart back and forth between color patches in the legend box and lines on the canvas.

**Direct Labeling** prints the category label immediately adjacent to the terminal point of each line, eliminating cognitive lookup latency entirely.
"""))

    cells.append(('code', """# Direct Line Labeling (Eliminating Legend Clutter)
category_monthly = (
    df.set_index('date')
    .groupby(['category', pd.Grouper(freq='ME')])['sales']
    .sum()
    .unstack(level=0) / 1e3
)

fig, ax = plt.subplots(figsize=(12, 5.5), dpi=100)

palette = {'Technology': '#08519c', 'Office Supplies': '#31a354', 'Furniture': '#e6550d'}

for cat in category_monthly.columns:
    series = category_monthly[cat]
    ax.plot(series.index, series, color=palette[cat], lw=2.5, marker='o', ms=4)
    # Direct terminal text label
    last_date = series.index[-1]
    last_val = series.iloc[-1]
    ax.text(
        mdates.date2num(last_date) + 8, last_val, f" {cat}\\n (${last_val:,.1f}K)",
        va='center', ha='left', fontsize=9.5, fontweight='bold', color=palette[cat]
    )

ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.set_xlim(category_monthly.index[0], category_monthly.index[-1] + pd.Timedelta(days=75))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_title("Direct Series Labeling: Monthly Sales by Category (Zero Legend Lookup)", fontsize=13, fontweight='bold', loc='left')
ax.set_ylabel("Sales Volume ($K)", fontweight='semibold')
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 15: Color Theory
    cells.append(('markdown', """---
## 15. COLOR AS A QUANTITATIVE DATA ENCODING

Color is one of the most abused visual channels in data science. Color must encode data type semantics:
1. **Categorical Palettes** (Qualitative): Unordered categories (e.g. Regions: North, South, East, West). Colors must have equal perceived luminance to avoid artificial weighting.
2. **Sequential Palettes**: Ordered quantitative magnitudes (e.g. Sales from low to high). Perceptually uniform lightness ramp (e.g. `Blues`, `Viridis`).
3. **Diverging Palettes**: Ordered values with a meaningful neutral zero/critical midpoint (e.g. Net Profit from negative [Loss = Red] through neutral [Breakeven = Gray/White] to positive [Profit = Green/Blue]).
"""))

    cells.append(('code', """# Tripartite Color Palette Taxonomy
fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 4.5), dpi=100)

# 1. Categorical
cat_colors = sns.color_palette("Set2", 6)
axes[0].bar(range(6), [1]*6, color=cat_colors, width=0.8)
axes[0].set_title("A. Categorical: Equal visual weight for nominal entities", fontsize=10, fontweight='bold', loc='left')
axes[0].set_xticks(range(6))
axes[0].set_xticklabels(['Region A', 'Region B', 'Region C', 'Region D', 'Region E', 'Region F'])

# 2. Sequential
seq_colors = sns.color_palette("Blues", 6)
axes[1].bar(range(6), [1]*6, color=seq_colors, width=0.8)
axes[1].set_title("B. Sequential: Monotonically increasing luminance for continuous volume", fontsize=10, fontweight='bold', loc='left')
axes[1].set_xticks(range(6))
axes[1].set_xticklabels(['$0-10K', '$10-25K', '$25-50K', '$50-100K', '$100-250K', '$250K+'])

# 3. Diverging
div_colors = sns.color_palette("vlag", 7)
axes[2].bar(range(7), [1]*7, color=div_colors, width=0.8)
axes[2].set_title("C. Diverging: Bipolar contrast anchored around a critical neutral balance point ($0)", fontsize=10, fontweight='bold', loc='left')
axes[2].set_xticks(range(7))
axes[2].set_xticklabels(['-$15K', '-$10K', '-$5K', '$0 (Par)', '+$5K', '+$10K', '+$15K'])

for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_yticks([])

plt.tight_layout()
plt.show()
"""))

    # Section 16: Colorblind-Friendly Visualization
    cells.append(('markdown', """---
## 16. COLORBLIND-FRIENDLY ACCESSIBLE VISUALIZATION

Approximately **8% of men and 0.5% of women** have congenital Color Vision Deficiency (CVD), most commonly deuteranomaly/protanomaly (red-green blindness).
Relying solely on green/red differences renders charts completely illegible to these stakeholders.

### Professional Accessibility Rules:
1. **Never use red vs green as the sole distinguishing feature**.
2. **Use Perceptually Uniform Palettes** (`viridis`, `cividis`, `plasma`, or ColorBrewer CVD-safe palettes).
3. **Redundant Visual Encoding**: Combine color with distinct **markers** (`o`, `s`, `^`), **line styles** (`-`, `--`, `:.`), and **hatch patterns**.
"""))

    cells.append(('code', """# CVD-Safe Redundant Visual Encoding
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 4.8), dpi=100)

sample_data = df.groupby('region').agg({'sales': 'mean', 'profit': 'mean'}).reset_index()

# BAD PRACTICE: Red vs Green without redundant shapes
axes[0].bar(sample_data['region'], sample_data['profit'], color=['#00ff00', '#ff0000', '#00ff00', '#ff0000'])
axes[0].set_title("POOR: Pure Red/Green Encoding (Illegible under Deuteranopia)", fontsize=10, fontweight='bold', color='#cb181d')
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
axes[0].set_ylabel("Mean Profit ($)")

# ACCESSIBLE PRACTICE: CVD-Safe Palette + Redundant Markers + Value Labels
colors_accessible = ['#2166ac' if p >= 0 else '#b2182b' for p in sample_data['profit']]
bars = axes[1].bar(sample_data['region'], sample_data['profit'], color=colors_accessible, width=0.55, edgecolor='#333333', lw=1)
axes[1].axhline(0, color='#333333', lw=1.2, ls='--')
axes[1].set_title("ACCESSIBLE: Diverging ColorBrewer Palette + Direct Labeling", fontsize=10, fontweight='bold', color='#08519c')
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
axes[1].set_ylabel("Mean Profit ($)")
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))

for bar in bars:
    h = bar.get_height()
    y_pos = h + 1 if h >= 0 else h - 4
    axes[1].text(bar.get_x() + bar.get_width()/2, y_pos, f"${h:,.1f}", ha='center', fontsize=9.5, fontweight='bold')

plt.tight_layout()
plt.show()
"""))

    # Section 17: Professional Seaborn Theming
    cells.append(('markdown', """---
## 17. PROFESSIONAL SEABORN THEMING & DESIGN CONSISTENCY

Seaborn streamlines statistical styling through four global orthogonal parameters:
1. `sns.set_theme()`: Top-level theme initializer.
2. `context`: Controls scaling of elements (`paper`, `notebook`, `talk`, `poster`).
3. `style`: Structural canvas grid (`whitegrid`, `darkgrid`, `ticks`, `white`).
4. `font_scale`: Proportional scaling of typography across all elements.

> *"Consistency matters more than decoration. A dashboard with three divergent styling palettes is an analytical liability."*
"""))

    cells.append(('code', """# Systematic Seaborn Theming Configuration
sns.set_theme(
    context='notebook',
    style='whitegrid',
    palette='deep',
    font='sans-serif',
    font_scale=1.05,
    rc={
        'axes.edgecolor': '#999999',
        'axes.linewidth': 0.8,
        'grid.linestyle': '--',
        'grid.alpha': 0.5,
        'figure.titlesize': 14,
        'figure.titleweight': 'bold'
    }
)

# Test styled Seaborn visual
fig, ax = plt.subplots(figsize=(10, 4.5), dpi=100)
sns.boxplot(
    data=df, x='category', y='profit', hue='customer_segment',
    showfliers=False, palette='Blues', ax=ax
)
ax.set_title("Distribution of Profit by Category and Customer Segment (Outliers Truncated)", loc='left', pad=12)
ax.set_ylabel("Net Profit ($)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(title='Customer Segment', frameon=True, loc='upper right')

plt.tight_layout()
plt.show()
"""))

    return cells
