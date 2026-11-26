"""
part05_dashboard_storytelling_principles.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Sections 44 - 61: Dashboard Layouts, KPI Design & MoM Comparisons, Design Principles,
                 Exploratory vs Explanatory, Storytelling Framework, 6-Chart Storyboard,
                 10 Before/After Chart Improvements, Misleading Axes, Data-Ink Ratio,
                 Chart Junk, Visual Hierarchy, Annotated Executive Chart, Statistical Uncertainty,
                 Bootstrapping, Distribution + Uncertainty, Multivariate Storytelling, Interactive Explorer
"""

def get_cells():
    cells = []

    # Section 44 - 47: Dashboard-Style Layout & KPI Design
    cells.append(('markdown', """---
## 44. DASHBOARD-STYLE ARCHITECTURE INSIDE JUPYTER

An executive dashboard is a purpose-built decision support interface. It synthesizes operational health into:
1. **Executive Headline KPI Summary Cards**: High-level telemetry with period-over-period delta badges.
2. **Synchronized Time Trends**: Revealing trajectory, momentum, and inflection points.
3. **Categorical & Geographic Breakdown Panels**: Identifying growth engines and systemic bottlenecks.
4. **Embedded Client-Side Interactive Exploration**: Enabling leadership to interrogate data points dynamically.
"""))

    cells.append(('code', """# Complete Executive Dashboard Layout Inside the Notebook
import matplotlib.gridspec as gridspec

# 1. Compute Executive KPI Summary Metrics
latest_date = df['date'].max()
curr_month = df[df['date'] >= (latest_date - pd.Timedelta(days=30))]
prev_month = df[(df['date'] < (latest_date - pd.Timedelta(days=30))) & (df['date'] >= (latest_date - pd.Timedelta(days=60)))]

sales_curr = curr_month['sales'].sum()
sales_prev = prev_month['sales'].sum()
sales_mom = ((sales_curr - sales_prev) / sales_prev) * 100

profit_curr = curr_month['profit'].sum()
profit_prev = prev_month['profit'].sum()
profit_mom = ((profit_curr - profit_prev) / profit_prev) * 100

orders_curr = len(curr_month)
orders_prev = len(prev_month)
orders_mom = ((orders_curr - orders_prev) / orders_prev) * 100

aov_curr = curr_month['sales'].mean()
aov_prev = prev_month['sales'].mean()
aov_mom = ((aov_curr - aov_prev) / aov_prev) * 100

ret_curr = curr_month['returned'].mean() * 100
ret_prev = prev_month['returned'].mean() * 100
ret_mom = ret_curr - ret_prev  # Percentage point delta

# 2. Render Canvas
fig = plt.figure(figsize=(16, 12), dpi=100)
gs = gridspec.GridSpec(nrows=3, ncols=3, height_ratios=[0.35, 1.0, 1.0], hspace=0.35, wspace=0.25)

# --- Row 0: KPI Summary Banners ---
kpi_data = [
    ("TOTAL REVENUE", f"${sales_curr/1e3:,.1f}K", f"{sales_mom:+.1f}% MoM", sales_mom >= 0),
    ("NET OPERATING PROFIT", f"${profit_curr/1e3:,.1f}K", f"{profit_mom:+.1f}% MoM", profit_mom >= 0),
    ("ORDER VOLUME", f"{orders_curr:,}", f"{orders_mom:+.1f}% MoM", orders_mom >= 0),
    ("AVG ORDER VALUE (AOV)", f"${aov_curr:,.1f}", f"{aov_mom:+.1f}% MoM", aov_mom >= 0),
    ("MERCHANDISE RETURN RATE", f"{ret_curr:.1f}%", f"{ret_mom:+.1f} pts", ret_mom <= 0)
]

# We render the 5 KPIs across 3 columns in the top row
ax_kpi = fig.add_subplot(gs[0, :])
ax_kpi.axis('off')
for i, (title, val, mom, positive) in enumerate(kpi_data):
    x_pos = 0.02 + i * 0.20
    bg_color = '#f8f9fa'
    delta_color = '#2ca02c' if positive else '#d62728'
    ax_kpi.text(x_pos, 0.70, title, fontsize=8.5, fontweight='bold', color='#666666', transform=ax_kpi.transAxes)
    ax_kpi.text(x_pos, 0.35, val, fontsize=15, fontweight='bold', color='#111111', transform=ax_kpi.transAxes)
    ax_kpi.text(x_pos, 0.05, mom, fontsize=9, fontweight='bold', color=delta_color, transform=ax_kpi.transAxes)

# --- Row 1: Left - Monthly Sales & Profit Trajectory ---
ax_trend = fig.add_subplot(gs[1, :2])
monthly_ts = df.set_index('date').resample('ME')[['sales', 'profit']].sum() / 1e3
ax_trend.plot(monthly_ts.index, monthly_ts['sales'], color='#1f77b4', lw=2.2, label='Sales ($K)')
ax_trend.plot(monthly_ts.index, monthly_ts['profit'], color='#2ca02c', lw=2.2, label='Profit ($K)')
ax_trend.set_title("Executive Trend: Monthly Revenue vs. Profit Trajectory", fontsize=11, fontweight='bold', loc='left')
ax_trend.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax_trend.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
ax_trend.spines['top'].set_visible(False)
ax_trend.spines['right'].set_visible(False)
ax_trend.legend(frameon=False, loc='upper left')
ax_trend.grid(True, linestyle=':', alpha=0.5)

# --- Row 1: Right - Sales by Category ---
ax_cat = fig.add_subplot(gs[1, 2])
cat_sales = df.groupby('category')['sales'].sum() / 1e3
ax_cat.pie(cat_sales, labels=cat_sales.index, autopct='%1.1f%%', colors=['#1f77b4', '#aec7e8', '#ff7f0e'],
           startangle=140, wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
ax_cat.set_title("Revenue Contribution by Category", fontsize=11, fontweight='bold', loc='left')

# --- Row 2: Left - Profit by Region ---
ax_reg = fig.add_subplot(gs[2, 0])
reg_profit = df.groupby('region')['profit'].sum() / 1e3
bars_reg = ax_reg.bar(reg_profit.index, reg_profit, color='#3182bd', width=0.55)
ax_reg.set_title("Net Profit by Region ($K)", fontsize=11, fontweight='bold', loc='left')
ax_reg.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax_reg.spines['top'].set_visible(False)
ax_reg.spines['right'].set_visible(False)
ax_reg.grid(axis='y', linestyle=':', alpha=0.5)

# --- Row 2: Middle - Customer Segment Performance ---
ax_seg = fig.add_subplot(gs[2, 1])
seg_perf = df.groupby('customer_segment')['profit'].mean()
ax_seg.barh(seg_perf.index, seg_perf, color='#31a354', height=0.55)
ax_seg.set_title("Mean Profit per Transaction by Segment", fontsize=11, fontweight='bold', loc='left')
ax_seg.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax_seg.spines['top'].set_visible(False)
ax_seg.spines['right'].set_visible(False)
ax_seg.grid(axis='x', linestyle=':', alpha=0.5)

# --- Row 2: Right - Return Rate by Channel ---
ax_chan = fig.add_subplot(gs[2, 2])
chan_ret = df.groupby('sales_channel')['returned'].mean() * 100
ax_chan.bar(chan_ret.index, chan_ret, color='#e6550d', width=0.55)
ax_chan.set_title("Return Rate (%) by Sales Channel", fontsize=11, fontweight='bold', loc='left')
ax_chan.yaxis.set_major_formatter(ticker.PercentFormatter())
ax_chan.spines['top'].set_visible(False)
ax_chan.spines['right'].set_visible(False)
ax_chan.tick_params(axis='x', rotation=30)
ax_chan.grid(axis='y', linestyle=':', alpha=0.5)

plt.suptitle("ENTERPRISE OMNICHANNEL EXECUTIVE TELEMETRY DASHBOARD", fontsize=14, fontweight='bold', y=0.98)
plt.show()
"""))

    # Section 48: Exploratory vs Explanatory
    cells.append(('markdown', """---
## 48. EXPLORATORY VS. EXPLANATORY VISUALIZATION (SIDE-BY-SIDE AUDIT)

A fatal error among junior data scientists is presenting raw exploratory charts to executive decision-makers.
* **Exploratory Visualizations** are built for the **analyst**: they are uncurated, display maximum data density, include zero annotations, and explore potential correlations.
* **Explanatory Visualizations** are engineered for the **stakeholder**: they feature an explicit narrative title, eliminate non-essential clutter, highlight the focal insight with strategic color, and provide actionable business implications.
"""))

    cells.append(('code', """# Exploratory vs Explanatory Visualization Contrast
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 5.5), dpi=100)

sample_sub = df[df['sub_category'].isin(['Tables', 'Chairs', 'Phones', 'Storage', 'Binders'])].sample(1500, random_state=42)

# --- VERSION A: Raw Exploratory (Analyst View) ---
sns.scatterplot(data=sample_sub, x='discount', y='profit', hue='sub_category', alpha=0.7, ax=axes[0])
axes[0].set_title("Exploratory: Discount vs Profit (Raw Cloud)", fontsize=11, fontweight='bold', color='#555555')
axes[0].set_xlabel("Discount")
axes[0].set_ylabel("Profit")

# --- VERSION B: Executive Explanatory (Stakeholder Narrative) ---
# Highlight ONLY 'Tables' while graying out all other categories
for subcat in sample_sub['sub_category'].unique():
    subset = sample_sub[sample_sub['sub_category'] == subcat]
    if subcat == 'Tables':
        axes[1].scatter(subset['discount'], subset['profit'], color='#cb181d', alpha=0.9, s=30, label='Tables (Loss Leader)')
    else:
        axes[1].scatter(subset['discount'], subset['profit'], color='#cccccc', alpha=0.3, s=15)

axes[1].axhline(0, color='#333333', linestyle='--', lw=1.2)
axes[1].axvline(0.20, color='#cb181d', linestyle=':', lw=1.5)

# Explanatory Callout
axes[1].annotate(
    "Critical Collapse:\\nDiscounts >20% on Tables\\ngenerate severe losses",
    xy=(0.35, -250), xytext=(0.45, -450),
    arrowprops=dict(facecolor='#cb181d', shrink=0.08, width=1.5, headwidth=5),
    fontsize=9.5, fontweight='bold', color='#cb181d',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff5f0', edgecolor='#cb181d')
)

axes[1].set_title("Explanatory: Pricing Anomaly in 'Tables' Destroys Operating Margin", fontsize=11, fontweight='bold', color='#111111')
axes[1].set_xlabel("Promotional Discount Tier", fontweight='semibold')
axes[1].set_ylabel("Net Profit ($)", fontweight='semibold')
axes[1].xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
axes[1].legend(loc='lower left', frameon=True)
axes[1].grid(True, linestyle=':', alpha=0.5)

plt.suptitle("Cognitive Transformation: From Exploratory Noise to Executive Signal", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    # Section 49 - 50: Storytelling Framework & 6-Chart Storyboard
    cells.append(('markdown', """---
## 49. THE DATA STORYTELLING TRANSMISSION FRAMEWORK

A professional data story follows a 6-phase transmission vector:
$$\\text{Context} \\longrightarrow \\text{Question} \\longrightarrow \\text{Evidence} \\longrightarrow \\text{Insight} \\longrightarrow \\text{Implication} \\longrightarrow \\text{Action}$$

### The 6-Chart Business Storyboard:
1. **Chart 1 (Macro Reality)**: Revenue growth is strong (+18% YoY), but Profit Margins are deteriorating.
2. **Chart 2 (Temporal Inflection)**: The divergence accelerated starting Q3 2024.
3. **Chart 3 (Categorical Decomposition)**: Technology and Supplies are healthy; Furniture margins are negative.
4. **Chart 4 (Micro Diagnosis)**: Inside Furniture, "Tables" is hemorrhaging cash.
5. **Chart 5 (Root Cause Hypothesis)**: Deep discounting (>25%) coupled with high freight shipping costs is causing margin collapse.
6. **Chart 6 (Strategic Action Simulation)**: Capping table discounts at 15% recovers $420K in annualized net operating profit.
"""))

    cells.append(('code', """# Complete 6-Chart Business Storyboard Narrative
fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(16, 9), dpi=100)

# Storyboard 1: Overall Performance
df_quarterly = df.set_index('date').resample('QE')[['sales', 'profit']].sum() / 1e3
axes[0, 0].plot(df_quarterly.index.astype(str), df_quarterly['sales'], marker='o', color='#1f77b4', lw=2, label='Sales')
axes[0, 0].plot(df_quarterly.index.astype(str), df_quarterly['profit'], marker='s', color='#2ca02c', lw=2, label='Profit')
axes[0, 0].set_title("1. Context: Revenue Expands, But Profit Stalls", fontsize=10, fontweight='bold', loc='left')
axes[0, 0].legend(frameon=False)
axes[0, 0].spines['top'].set_visible(False); axes[0, 0].spines['right'].set_visible(False)

# Storyboard 2: Monthly Profit Margin Trend
monthly_margin = (df.set_index('date').resample('ME')['profit'].sum() / df.set_index('date').resample('ME')['sales'].sum()) * 100
axes[0, 1].plot(monthly_margin.index, monthly_margin, color='#d62728', lw=2.2, marker='.')
axes[0, 1].set_title("2. Trend: Profit Margin Erodes in H2 2024", fontsize=10, fontweight='bold', loc='left')
axes[0, 1].yaxis.set_major_formatter(ticker.PercentFormatter())
axes[0, 1].xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
axes[0, 1].spines['top'].set_visible(False); axes[0, 1].spines['right'].set_visible(False)

# Storyboard 3: Category Profitability
cat_margin = (df.groupby('category')['profit'].sum() / df.groupby('category')['sales'].sum()) * 100
axes[0, 2].bar(cat_margin.index, cat_margin, color=['#2ca02c', '#d62728', '#2ca02c'], width=0.5)
axes[0, 2].set_title("3. Breakdown: Furniture Margin is Dangerously Depressed", fontsize=10, fontweight='bold', loc='left')
axes[0, 2].yaxis.set_major_formatter(ticker.PercentFormatter())
axes[0, 2].spines['top'].set_visible(False); axes[0, 2].spines['right'].set_visible(False)

# Storyboard 4: Furniture Sub-Category Audit
furn_sub = df[df['category'] == 'Furniture'].groupby('sub_category')['profit'].sum() / 1e3
axes[1, 0].barh(furn_sub.index, furn_sub, color=['#d62728' if v < 0 else '#3182bd' for v in furn_sub], height=0.55)
axes[1, 0].axvline(0, color='black', lw=1)
axes[1, 0].set_title("4. Problem: 'Tables' Accounts for 100% of Sector Loss", fontsize=10, fontweight='bold', loc='left')
axes[1, 0].spines['top'].set_visible(False); axes[1, 0].spines['right'].set_visible(False)

# Storyboard 5: Discount vs Profit in Tables
tables_data = df[df['sub_category'] == 'Tables'].sample(800, random_state=42)
axes[1, 1].scatter(tables_data['discount'], tables_data['profit'], color='#d62728', alpha=0.5, s=15)
axes[1, 1].axhline(0, color='black', linestyle='--', lw=1)
axes[1, 1].set_title("5. Root Cause: Discounting Beyond 20% Guarantees Loss", fontsize=10, fontweight='bold', loc='left')
axes[1, 1].set_xlabel("Discount Tier")
axes[1, 1].spines['top'].set_visible(False); axes[1, 1].spines['right'].set_visible(False)

# Storyboard 6: Remediation Simulation
table_sales = df[df['sub_category'] == 'Tables']
sim_profit = table_sales['profit'].copy()
# Simulate capping discounts at 15%
sim_profit[table_sales['discount'] > 0.15] += (table_sales[table_sales['discount'] > 0.15]['sales'] * 0.12)
recovery_k = (sim_profit.sum() - table_sales['profit'].sum()) / 1e3

axes[1, 2].bar(['Current Net Loss', 'Simulated Recovery'], [table_sales['profit'].sum()/1e3, sim_profit.sum()/1e3],
               color=['#d62728', '#2ca02c'], width=0.5)
axes[1, 2].set_title(f"6. Action: Capping Discounts Recovers +${recovery_k:,.0f}K", fontsize=10, fontweight='bold', loc='left')
axes[1, 2].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
axes[1, 2].spines['top'].set_visible(False); axes[1, 2].spines['right'].set_visible(False)

plt.suptitle("STRATEGIC 6-ACT EXECUTIVE NARRATIVE: THE FURNITURE MARGIN CRISIS", fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()
"""))

    # Section 51: 10 Before/After Visualization Improvements
    cells.append(('markdown', """---
## 51. 10 BEFORE/AFTER VISUALIZATION REMEDIATION CASE STUDIES

We systematically examine 10 anti-patterns in data visualization, diagnose their cognitive flaws, and apply professional remediation:

| # | Anti-Pattern | Root Flaw | Professional Remedy |
| :- | :--- | :--- | :--- |
| **1** | Multi-Slice Pie Chart | Human vision cannot evaluate 2D angles/arc lengths | Horizontal sorted bar chart |
| **2** | Truncated Y-Axis on Bar Chart | Distorts proportional visual area, exaggerating small variances | Zero-anchored Y-axis baseline |
| **3** | Rainbow / Jet Color Palette | Introduces false visual gradients; not CVD-accessible | Monochromatic or perceptually uniform palette (`viridis`/`Blues`) |
| **4** | Unsorted Categorical Bars | Forces cognitive zig-zag searching | Descending/Ascending sorting |
| **5** | Saturated 2D Scatter Overplotting | Hides distribution shape under black opaque blob | Hexagonal binning or 2D density contours |
| **6** | Dual Unaligned Y-Axes | Confuses visual intersection points; implies false causality | Vertically stacked subplots with shared X-axis |
| **7** | Excessive Gridlines & Black Frames | Clutters non-data ink, creating visual vibration | Despined axes with subtle 20% alpha dotted grids |
| **8** | Spaghetti Line Chart (12+ Lines) | Unreadable visual collision | Small multiples or highlight primary line with muted context |
| **9** | Unlabeled Legend Distraction | Split-attention lookup latency | End-of-line direct labeling |
| **10**| False Precision Raw Numerics | Clutters chart with irrelevant decimals (`$12,492.3847`) | Rounded domain formatting (`$12.5K`) |
"""))

    cells.append(('code', """# Demonstration of Before & After Remediation (Example 1: Pie vs Sorted Bar)
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5), dpi=100)

subcat_sample = df.groupby('sub_category')['sales'].sum().head(8)

# BAD: Overcrowded Pie Chart
axes[0].pie(subcat_sample, labels=subcat_sample.index, autopct='%1.0f%%', startangle=90)
axes[0].set_title("POOR: 8-Slice Pie Chart (Angle & Area Distortion)", fontsize=11, fontweight='bold', color='#cb181d')

# GOOD: Sorted Horizontal Bar Chart
sorted_sub = subcat_sample.sort_values(ascending=True) / 1e3
bars = axes[1].barh(sorted_sub.index, sorted_sub, color='#2b5c8f', height=0.6)
axes[1].set_title("IMPROVED: Sorted Horizontal Bars with Precise Value Callouts", fontsize=11, fontweight='bold', color='#08519c')
axes[1].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
axes[1].grid(axis='x', linestyle=':', alpha=0.5)

for bar in bars:
    w = bar.get_width()
    axes[1].text(w + 10, bar.get_y() + bar.get_height()/2, f"${w:,.1f}K", va='center', fontsize=9)

plt.suptitle("Before & After Remediation Case Study: Partitions vs Magnitudes", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    # Section 52 - 56: Misleading Axes, Data-Ink Ratio, Chart Junk, Executive Chart
    cells.append(('markdown', """---
## 52. MISLEADING AXES, DATA-INK RATIO & CHART JUNK

### Edward Tufte's Data-Ink Maxim:
$$\\text{Data-Ink Ratio} = \\frac{\\text{Data-Ink}}{\\text{Total Ink Used to Print the Graphic}}$$
* **Goal**: Maximize the data-ink ratio.
* Eliminate pseudo-3D perspective planes, heavy borders, redundant background gradients, and noisy dark gridlines.

### Truncated Axis Peril:
Truncating a bar chart's Y-axis violates the **Lie Factor**:
$$\\text{Lie Factor} = \\frac{\\text{Size of Effect Shown in Graphic}}{\\text{Size of Effect in Data}}$$
A 2% difference between two regional sales figures can visually appear as a 500% difference if the axis starts at 98% instead of 0%.
"""))

    cells.append(('code', """# The Lie Factor: Truncated Axis vs True Baseline
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 4.8), dpi=100)

regions = ['North', 'South']
sales_val = [100.0, 105.0]

# BAD: Truncated Axis exaggerating a 5% difference
axes[0].bar(regions, sales_val, color=['#1f77b4', '#d62728'], width=0.45)
axes[0].set_ylim(95, 106)
axes[0].set_title("POOR: Truncated Y-Axis (5% Difference Appears 500% Larger)", fontsize=10.5, fontweight='bold', color='#cb181d')
axes[0].set_ylabel("Sales ($ Millions)")
axes[0].spines['top'].set_visible(False); axes[0].spines['right'].set_visible(False)

# GOOD: Zero Baseline showing true proportional difference
axes[1].bar(regions, sales_val, color=['#2b5c8f', '#41b6c4'], width=0.45)
axes[1].set_ylim(0, 125)
axes[1].set_title("IMPROVED: Zero-Anchored Baseline (Honest Proportional Encoding)", fontsize=10.5, fontweight='bold', color='#08519c')
axes[1].set_ylabel("Sales ($ Millions)")
axes[1].spines['top'].set_visible(False); axes[1].spines['right'].set_visible(False)
for idx, val in enumerate(sales_val):
    axes[1].text(idx, val + 2, f"${val:,.0f}M", ha='center', fontweight='bold', fontsize=9.5)

plt.suptitle("The Geometry of Deception: Axis Truncation & Lie Factor Audit", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    cells.append(('code', """# Definitive Annotated Executive-Level Master Chart
monthly_data = df.set_index('date').resample('ME')['profit'].sum() / 1e3

fig, ax = plt.subplots(figsize=(13, 5.5), dpi=100)

# Main trend line
ax.plot(monthly_data.index, monthly_data, color='#0f4c81', lw=3.0, marker='o', markersize=6)
ax.fill_between(monthly_data.index, monthly_data, color='#0f4c81', alpha=0.08)

# Subtitle and Header Hierarchy
ax.text(0.0, 1.15, "Operating Net Profit Dynamics (2024–2025)", transform=ax.transAxes, fontsize=14, fontweight='bold', color='#111111')
ax.text(0.0, 1.08, "Monthly operating profit peaked during Q4 holiday cycles; margin contraction observed in early Q1.", transform=ax.transAxes, fontsize=10.5, color='#555555')

# Executive Source Callout
ax.text(1.0, -0.15, "Source: Enterprise Omnichannel Financial Ledger | Audited Data", transform=ax.transAxes, fontsize=8.5, fontstyle='italic', ha='right', color='#777777')

# Key Historical Annotation
ax.annotate(
    "Black Friday / Cyber Monday\\nHistorical Earnings Record",
    xy=(mdates.date2num(pd.Timestamp('2024-11-30')), monthly_data['2024-11-30']),
    xytext=(mdates.date2num(pd.Timestamp('2024-07-01')), monthly_data['2024-11-30'] + 10),
    arrowprops=dict(facecolor='#0f4c81', shrink=0.08, width=1.5, headwidth=6),
    fontweight='bold', fontsize=9, color='#0f4c81',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#eef5fb', edgecolor='#0f4c81')
)

ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 57 - 60: Statistical Uncertainty & Bootstrapping
    cells.append(('markdown', """---
## 57. STATISTICAL UNCERTAINTY VISUALIZATION & BOOTSTRAPPING

> *"A point estimate without confidence intervals is an invitation to false precision."*

Reporting a mean profit margin of **18.4%** implies absolute certainty.
When sampling finite customer segments, the sample mean is subject to stochastic sampling variance.

We implement a **non-parametric bootstrap (1,000 resamples)** to visualize the 95% empirical confidence interval:
"""))

    cells.append(('code', """# Non-Parametric Bootstrap of Segment Profit Margins
def bootstrap_mean(data, n_boot=1000, ci=95):
    resamples = rng.choice(data, size=(n_boot, len(data)), replace=True)
    boot_means = np.mean(resamples, axis=1)
    lower = np.percentile(boot_means, (100 - ci) / 2)
    upper = np.percentile(boot_means, 100 - (100 - ci) / 2)
    return np.mean(data), lower, upper, boot_means

fig, ax = plt.subplots(figsize=(11, 5), dpi=100)

segments = df['customer_segment'].unique()
y_positions = np.arange(len(segments))

for idx, seg in enumerate(segments):
    seg_profit = df[df['customer_segment'] == seg]['profit'].values
    mean_val, ci_low, ci_high, boot_dist = bootstrap_mean(seg_profit, n_boot=1000)
    
    # Plot Confidence Bar
    ax.plot([ci_low, ci_high], [idx, idx], color='#08519c', lw=3.0)
    ax.plot(mean_val, idx, marker='o', markersize=8, color='#08519c')
    ax.text(mean_val, idx + 0.18, f"${mean_val:,.1f} (95% CI: [${ci_low:,.1f}, ${ci_high:,.1f}])", 
            ha='center', fontsize=9, fontweight='semibold')

ax.set_yticks(y_positions)
ax.set_yticklabels(segments, fontweight='bold', fontsize=10)
ax.set_xlabel("Mean Net Profit per Transaction ($)", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.set_title("Non-Parametric Bootstrap: 95% Confidence Intervals for Transaction Profitability", fontsize=12, fontweight='bold', loc='left', pad=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 61: Interactive Business Exploration Project
    cells.append(('markdown', """---
## 61. INTERACTIVE BUSINESS EXPLORATION TOOL (PLOTLY MULTI-FACET)

We construct an interactive multi-faceted business intelligence exploration canvas allowing dynamic inspection of Sales, Profit, and Returns across categories and customer segments.
"""))

    cells.append(('code', """# Interactive Multi-Dimensional Business Explorer
agg_explorer = df.groupby(['category', 'customer_segment', 'region']).agg({
    'sales': 'sum',
    'profit': 'sum',
    'returned': 'mean'
}).reset_index()

agg_explorer['return_rate_pct'] = (agg_explorer['returned'] * 100).round(1)
agg_explorer['sales_k'] = (agg_explorer['sales'] / 1e3).round(1)
agg_explorer['profit_k'] = (agg_explorer['profit'] / 1e3).round(1)

fig_proj = px.sunburst(
    agg_explorer,
    path=['region', 'category', 'customer_segment'],
    values='sales_k',
    color='profit_k',
    color_continuous_scale='RdYlGn',
    title="Interactive Hierarchical Sunburst: Region -> Category -> Segment (Values: Sales $K, Color: Profit $K)"
)

fig_proj.update_layout(template='plotly_white')
fig_proj.show()
"""))

    return cells
