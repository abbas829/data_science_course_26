"""
part04_business_visualizations_analytics.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Sections 31 - 43: Waterfall Analysis, Pareto 80/20, Conversion Funnel, Cohort Retention,
                 Calendar Heatmap, Advanced Plotly, Interactive Scatter/Line/Bar/Heatmap,
                 Plotly Faceting, Animations, Client-Side Interactive Filtering
"""

def get_cells():
    cells = []

    # Section 31: Waterfall-Style Business Analysis
    cells.append(('markdown', """---
## 31. WATERFALL-STYLE FINANCIAL ANALYSIS (THE P&L BRIDGE)

A **Waterfall Chart** is an indispensable tool in management consulting and corporate finance. It visualizes how an initial starting financial balance (e.g. Gross Sales) is sequentially transformed by positive additions and negative subtractions into a final ending balance (Net Profit).

We build a pure Matplotlib implementation without external dependencies, decomposing the enterprise P&L:
$$\\text{Gross Revenue} - \\text{COGS} - \\text{Discounts} - \\text{Shipping Costs} = \\text{Net Operating Profit}$$
"""))

    cells.append(('code', """# Pure Matplotlib Waterfall Financial Bridge
# Calculate overall enterprise aggregates
gross_rev = (df['sales'] / (1.0 - df['discount'])).sum() / 1e6
discounts = (gross_rev - (df['sales'].sum() / 1e6))
cogs = df['cost'].sum() / 1e6
shipping = df['shipping_cost'].sum() / 1e6
net_profit = df['profit'].sum() / 1e6

stages = ['Gross Revenue', 'Discounts', 'COGS', 'Shipping', 'Net Profit']
amounts = [gross_rev, -discounts, -cogs, -shipping, net_profit]

# Calculate running totals for waterfall bottoms
running_total = 0
bottoms = []
for idx, (stage, amt) in enumerate(zip(stages, amounts)):
    if idx == 0 or idx == len(stages) - 1:
        bottoms.append(0)
        running_total += amt if idx == 0 else 0
    else:
        bottoms.append(running_total + amt if amt < 0 else running_total)
        running_total += amt

fig, ax = plt.subplots(figsize=(11, 5.5), dpi=100)

colors = ['#1f77b4', '#d62728', '#d62728', '#d62728', '#2ca02c']
bars = ax.bar(stages, [abs(a) for a in amounts], bottom=bottoms, color=colors, width=0.55, edgecolor='#333333', lw=1)

# Annotate values and step connectors
for idx, (bar, amt) in enumerate(zip(bars, amounts)):
    y_pos = bar.get_y() + bar.get_height() / 2
    prefix = "+" if amt > 0 and idx > 0 else ""
    ax.text(bar.get_x() + bar.get_width()/2, y_pos, f"{prefix}${amt:,.2f}M", 
            ha='center', va='center', color='white', fontweight='bold', fontsize=9.5)
    
    # Connecting lines between bars
    if idx < len(bars) - 1:
        step_y = bar.get_y() if amounts[idx] < 0 else bar.get_y() + bar.get_height()
        ax.plot([bar.get_x() + bar.get_width(), bars[idx+1].get_x()], [step_y, step_y], color='#888888', linestyle=':', lw=1.2)

ax.set_title("Enterprise Financial Waterfall: Gross Revenue to Net Operating Profit Bridge ($M)", fontsize=13, fontweight='bold', loc='left', pad=12)
ax.set_ylabel("Capital Volume ($ Millions)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.1f}M"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 32: Pareto Analysis
    cells.append(('markdown', """---
## 32. PARETO 80/20 ANALYSIS

The **Pareto Principle** posits that roughly 80% of consequences come from 20% of causes (e.g. 80% of revenue driven by 20% of products).
A Pareto chart overlays:
1. **Sorted Bars**: Primary metric (Sales) descending by category.
2. **Cumulative Percentage Line**: Secondary Y-axis tracking cumulative contribution up to 100%.
"""))

    cells.append(('code', """# Pareto 80/20 Analysis on Product Sub-Categories
subcat_sales = df.groupby('sub_category')['sales'].sum().sort_values(ascending=False).reset_index()
subcat_sales['sales_k'] = subcat_sales['sales'] / 1e3
subcat_sales['cum_pct'] = (subcat_sales['sales'].cumsum() / subcat_sales['sales'].sum()) * 100

fig, ax1 = plt.subplots(figsize=(12, 5.5), dpi=100)
ax2 = ax1.twinx()

# Primary Axis: Bars
bars = ax1.bar(subcat_sales['sub_category'], subcat_sales['sales_k'], color='#2b5c8f', width=0.6, alpha=0.9)
ax1.set_ylabel("Sales ($K)", color='#2b5c8f', fontweight='bold')
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax1.tick_params(axis='x', rotation=45)

# Secondary Axis: Cumulative Curve
ax2.plot(subcat_sales['sub_category'], subcat_sales['cum_pct'], color='#d62728', marker='o', lw=2.2, ms=5)
ax2.axhline(80, color='#d62728', linestyle='--', lw=1.2, label='80% Cumulative Threshold')
ax2.set_ylabel("Cumulative Contribution (%)", color='#d62728', fontweight='bold')
ax2.yaxis.set_major_formatter(ticker.PercentFormatter())
ax2.set_ylim(0, 105)

ax1.set_title("Pareto 80/20 Analysis: Cumulative Revenue Concentration by Sub-Category", fontsize=13, fontweight='bold', loc='left', pad=12)
ax1.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)
ax1.grid(True, linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    # Section 33: Funnel-Style Analysis
    cells.append(('markdown', """---
## 33. CONVERSION FUNNEL-STYLE ANALYSIS

A **Conversion Funnel** visualizes linear drop-off stages in customer acquisition and fulfillment:
$$\\text{Visitors} \\longrightarrow \\text{Product Views} \\longrightarrow \\text{Add to Cart} \\longrightarrow \\text{Purchased Orders} \\longrightarrow \\text{Retained (Non-Returned)}$$
"""))

    cells.append(('code', """# Conversion Funnel with Stage-to-Stage Drop-off Metrics
funnel_stages = ['Platform Visitors', 'Product Views', 'Cart Additions', 'Completed Orders', 'Retained Orders']
counts = [500_000, 240_000, 145_000, len(df), int((df['returned'] == 0).sum())]

fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

y_pos = np.arange(len(funnel_stages))
colors = sns.color_palette("mako", len(funnel_stages))

bars = ax.barh(y_pos, counts, color=colors, height=0.6, edgecolor='#333333', lw=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(funnel_stages, fontweight='bold', fontsize=10)
ax.invert_yaxis()  # Top-down funnel flow

ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{x:,.0f}"))
ax.set_xlabel("Count of Customer Interactions", fontweight='semibold')
ax.set_title("Customer Lifecycle Conversion Funnel & Terminal Retention", fontsize=13, fontweight='bold', loc='left', pad=12)

# Direct annotations with stage conversion %
for idx, bar in enumerate(bars):
    w = bar.get_width()
    pct_top = (w / counts[0]) * 100
    step_pct = (w / counts[idx - 1] * 100) if idx > 0 else 100.0
    label = f"{w:,.0f}  ({pct_top:.1f}% of top | {step_pct:.1f}% of prev)"
    ax.text(w + 10_000, bar.get_y() + bar.get_height()/2, label, va='center', fontsize=9, fontweight='semibold')

ax.set_xlim(0, counts[0] * 1.45)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    # Section 34: Cohort-Style Visualization
    cells.append(('markdown', """---
## 34. COHORT-STYLE RETENTION MATRIX HEATMAP

Cohort analysis groups users by their first acquisition period (e.g. First Purchase Month) and tracks repeat activity across subsequent operational months ($M_0, M_1, \\dots, M_{11}$).
"""))

    cells.append(('code', """# Customer Monthly Cohort Retention Heatmap
# Derive customer acquisition month
df['order_period'] = df['date'].dt.to_period('M')
df['cohort'] = df.groupby('customer_id')['date'].transform('min').dt.to_period('M')

# Filter for 2024 cohorts
df_2024 = df[df['cohort'] <= '2024-06'].copy()
df_2024['cohort_period'] = (df_2024['order_period'].astype(int) - df_2024['cohort'].astype(int))

cohort_data = df_2024.groupby(['cohort', 'cohort_period'])['customer_id'].nunique().reset_index()
cohort_matrix = cohort_data.pivot(index='cohort', columns='cohort_period', values='customer_id')

# Calculate retention percentage relative to cohort size (period 0)
cohort_sizes = cohort_matrix.iloc[:, 0]
retention_matrix = cohort_matrix.divide(cohort_sizes, axis=0) * 100

fig, ax = plt.subplots(figsize=(11, 5), dpi=100)
sns.heatmap(
    retention_matrix, annot=True, fmt='.1f', cmap='Blues',
    vmin=0, vmax=100, cbar_kws={'label': 'Retention %'}, ax=ax
)

ax.set_title("Customer Retention Cohort Matrix (H1 2024 Inception Cohorts)", fontsize=13, fontweight='bold', loc='left', pad=12)
ax.set_xlabel("Operational Periods Since Inception (Months)", fontweight='semibold')
ax.set_ylabel("Acquisition Cohort", fontweight='semibold')

plt.tight_layout()
plt.show()
"""))

    # Section 35: Calendar Heatmap Concept
    cells.append(('markdown', """---
## 35. CALENDAR-STYLE SALES INTENSITY HEATMAP

Retail performance fluctuates dramatically across days of the week and weeks of the year due to paydays, operational weekends, and holidays.
A **Calendar Heatmap** arrays weekly cycles along the Y-axis (Monday–Sunday) and calendar weeks along the X-axis.
"""))

    cells.append(('code', """# Calendar Sales Intensity Heatmap (2024 Operational Year)
df_cal = df[df['date'].dt.year == 2024].copy()
df_cal['weekday'] = df_cal['date'].dt.day_name()
df_cal['week_num'] = df_cal['date'].dt.isocalendar().week

weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
cal_matrix = df_cal.pivot_table(index='weekday', columns='week_num', values='sales', aggfunc='sum') / 1e3
cal_matrix = cal_matrix.reindex(weekday_order)

fig, ax = plt.subplots(figsize=(15, 4.5), dpi=100)
sns.heatmap(cal_matrix, cmap='YlGnBu', cbar_kws={'label': 'Daily Sales ($K)'}, ax=ax, linewidths=0.2)

ax.set_title("Operational Calendar Heatmap: 2024 Daily Revenue Rhythm ($K)", fontsize=13, fontweight='bold', loc='left', pad=12)
ax.set_xlabel("Calendar Week Number (1 to 52)", fontweight='semibold')
ax.set_ylabel("Day of Week", fontweight='semibold')

plt.tight_layout()
plt.show()
"""))

    # Section 36 - 43: Advanced Plotly
    cells.append(('markdown', """---
## 36. ADVANCED PLOTLY INTRODUCTION: CLIENT-SIDE WEB INTERACTIVITY

Static charts provide immutable communication, but executive exploration often requires interrogating specific data points.
**Plotly** builds interactive, WebGL-accelerated visualizations featuring:
* **Interactive Tooltips (Hover)**: Display multi-variable context on demand without cluttering the canvas.
* **Dynamic Range Sliders & Time Brushes**: Zoom into specific historical volatility intervals.
* **Trace Isolation**: Toggle categories on/off by clicking items in the interactive legend.
"""))

    cells.append(('code', """# Interactive Plotly Express Multi-Variable Scatter Plot
sample_plotly = df.sample(4000, random_state=42)

fig_scatter = px.scatter(
    sample_plotly,
    x='sales',
    y='profit',
    color='category',
    size='quantity',
    hover_data=['sub_category', 'region', 'discount', 'returned'],
    title="Interactive Multi-Variable Scatter: Sales vs. Profit (Hover for Operational Metadata)",
    labels={'sales': 'Gross Sales ($)', 'profit': 'Net Profit ($)'},
    color_discrete_sequence=px.colors.qualitative.Bold,
    opacity=0.7
)

fig_scatter.update_layout(
    template='plotly_white',
    hoverlabel=dict(bgcolor="white", font_size=12, font_family="sans-serif")
)
fig_scatter.show()
"""))

    cells.append(('code', """# Interactive Plotly Line Chart with Time Range Slider & Selectors
monthly_reg = (
    df.set_index('date')
    .groupby(['region', pd.Grouper(freq='ME')])['sales']
    .sum()
    .reset_index()
)

fig_line = px.line(
    monthly_reg,
    x='date',
    y='sales',
    color='region',
    title="Interactive Regional Revenue Trajectory with Range Slider",
    labels={'sales': 'Monthly Sales ($)', 'date': 'Calendar Month'},
    markers=True
)

fig_line.update_xaxes(
    rangeslider_visible=True,
    rangeselector=dict(
        buttons=list([
            dict(count=3, label="3m", step="month", stepmode="backward"),
            dict(count=6, label="6m", step="month", stepmode="backward"),
            dict(count=1, label="YTD", step="year", stepmode="todate"),
            dict(step="all", label="All")
        ])
    )
)

fig_line.update_layout(template='plotly_white')
fig_line.show()
"""))

    cells.append(('code', """# Interactive Bar Chart: Category Sales & Regional Breakdown
cat_reg_sales = df.groupby(['category', 'region'])['sales'].sum().reset_index()

fig_bar = px.bar(
    cat_reg_sales,
    x='category',
    y='sales',
    color='region',
    barmode='group',
    title="Interactive Grouped Bar Chart: Category Sales by Region",
    labels={'sales': 'Total Sales ($)', 'category': 'Product Category'},
    text_auto='.2s'
)

fig_bar.update_layout(template='plotly_white')
fig_bar.show()
"""))

    cells.append(('code', """# Interactive Plotly Heatmap: Regional Category Profitability
pivot_profit = df.pivot_table(index='sub_category', columns='region', values='profit', aggfunc='sum')

fig_heat = px.imshow(
    pivot_profit,
    labels=dict(x="Region", y="Sub-Category", color="Net Profit ($)"),
    x=pivot_profit.columns,
    y=pivot_profit.index,
    color_continuous_scale="RdBu",
    title="Interactive Heatmap: Regional Sub-Category Net Profit Matrix"
)

fig_heat.update_layout(template='plotly_white')
fig_heat.show()
"""))

    cells.append(('code', """# Interactive Plotly Small Multiples (Faceting)
fig_facet = px.histogram(
    df.sample(5000, random_state=42),
    x='sales',
    color='category',
    facet_col='region',
    facet_col_wrap=2,
    nbins=30,
    title="Interactive Faceted Distributions: Sales by Region",
    labels={'sales': 'Transaction Sales ($)'}
)

fig_facet.update_layout(template='plotly_white')
fig_facet.show()
"""))

    cells.append(('code', """# Interactive Animated Bubble Chart over Time
# Aggregate quarterly by region and category
df['quarter'] = df['date'].dt.to_period('Q').astype(str)
quarterly_agg = df.groupby(['quarter', 'region', 'category']).agg({
    'sales': 'sum',
    'profit': 'sum',
    'quantity': 'sum'
}).reset_index()

fig_anim = px.scatter(
    quarterly_agg,
    x='sales',
    y='profit',
    animation_frame='quarter',
    animation_group='category',
    size='quantity',
    color='category',
    hover_name='region',
    title="Quarterly Animated Evolution: Sales vs Profit Dynamics",
    labels={'sales': 'Quarterly Sales ($)', 'profit': 'Quarterly Profit ($)'},
    range_x=[0, quarterly_agg['sales'].max() * 1.1],
    range_y=[quarterly_agg['profit'].min() * 1.1, quarterly_agg['profit'].max() * 1.1]
)

fig_anim.update_layout(template='plotly_white')
fig_anim.show()
"""))

    cells.append(('code', """# Interactive Client-Side Metric Explorer with Dropdown Menu
# Prepare pre-aggregated data
reg_summary = df.groupby('region').agg({
    'sales': 'sum',
    'profit': 'sum',
    'returned': 'mean'
}).reset_index()

fig_dropdown = go.Figure()

# Add Sales Trace (visible by default)
fig_dropdown.add_trace(go.Bar(
    x=reg_summary['region'], y=reg_summary['sales'],
    name="Total Sales ($)", marker_color='#1f77b4', visible=True
))

# Add Profit Trace (hidden initially)
fig_dropdown.add_trace(go.Bar(
    x=reg_summary['region'], y=reg_summary['profit'],
    name="Net Profit ($)", marker_color='#2ca02c', visible=False
))

# Add Return Rate Trace (hidden initially)
fig_dropdown.add_trace(go.Bar(
    x=reg_summary['region'], y=reg_summary['returned'] * 100,
    name="Return Rate (%)", marker_color='#d62728', visible=False
))

# Updatemenus: Dropdown Filter
fig_dropdown.update_layout(
    updatemenus=[
        dict(
            active=0,
            buttons=list([
                dict(label="Sales Volume ($)", method="update", args=[{"visible": [True, False, False]}, {"title": "Regional Comparison: Total Sales ($)"}]),
                dict(label="Net Profit ($)", method="update", args=[{"visible": [False, True, False]}, {"title": "Regional Comparison: Net Profit ($)"}]),
                dict(label="Return Rate (%)", method="update", args=[{"visible": [False, False, True]}, {"title": "Regional Comparison: Return Rate (%)"}])
            ]),
            direction="down",
            pad={"r": 10, "t": 10},
            showactive=True,
            x=0.1,
            xanchor="left",
            y=1.15,
            yanchor="top"
        ),
    ],
    title="Client-Side Interactive Metric Explorer (Select Metric via Dropdown)",
    template='plotly_white'
)

fig_dropdown.show()
"""))

    return cells
