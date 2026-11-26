"""
part07b_exercises_advanced_plotly_storytelling.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Section 64 (Part 2): 24 Hands-on Practice Exercises
(Advanced Visualization 17-24, Plotly Interactive 25-32, Storytelling 33-40)
Each with Objective, Problem, Starter code, Hint, Expected Output, Complete Solution,
Interpretation, Professional Insight, and Common Mistake.
"""

def get_cells():
    cells = []

    # Section 64 (Part 2) Introduction
    cells.append(('markdown', """---
# 64. 40 COMPREHENSIVE PRACTICE EXERCISES (PART 2: ADVANCED, PLOTLY & STORYTELLING)

This module provides **24 advanced, hands-on coding exercises** covering bespoke visual geometries, client-side interactive Plotly components, and persuasive data storytelling frameworks.
"""))

    # EXERCISE 17: Donut Chart with Center KPI Callout
    cells.append(('markdown', """### Exercise 17 (Advanced): Donut Chart with Center KPI Metric
* **Objective**: Construct a publication-grade donut chart with the central hole displaying total corporate revenue.
* **Problem**: Present broad category revenue shares while preserving the central whitespace for aggregate KPI telemetry.
* **Starter Code**:
```python
# fig, ax = plt.subplots()
# wedges, texts, autotexts = ax.pie(..., wedgeprops=dict(width=0.4, edgecolor='white'))
# ax.text(0, 0, ..., ha='center', va='center')
```
* **Hint**: Set `wedgeprops=dict(width=0.35)` to create the donut hole.
* **Expected Output**: A clean ring with 3 slices and bold central text displaying total revenue.
"""))

    cells.append(('code', """# Solution: Exercise 17
cat_sales = df.groupby('category')['sales'].sum()
total_sales_m = cat_sales.sum() / 1e6

fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
palette = ['#08519c', '#3182bd', '#6baed6']

wedges, texts, autotexts = ax.pie(
    cat_sales, labels=cat_sales.index, autopct='%1.1f%%',
    pctdistance=0.78, startangle=140, colors=palette,
    wedgeprops=dict(width=0.35, edgecolor='white', linewidth=2)
)

for at in autotexts:
    at.set_color('white')
    at.set_fontweight('bold')

# Center KPI Text
ax.text(0, 0.08, "TOTAL REVENUE", ha='center', va='center', fontsize=10, fontweight='bold', color='#666666')
ax.text(0, -0.08, f"${total_sales_m:,.2f}M", ha='center', va='center', fontsize=16, fontweight='bold', color='#111111')

ax.set_title("Ex 17: Enterprise Revenue Share with Centralized KPI Callout", fontsize=12, fontweight='bold', pad=15)
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Technology leads corporate revenue with 42% share, while the central hole clearly delivers the aggregate top-line figure.
* **Professional Insight**: Donut charts improve on pie charts by repurposing uninformative center area for summary metrics.
* **Common Mistake**: Leaving the donut ring too thin, causing percentage labels to clip over the borders.
"""))

    # EXERCISE 18: 2D Density Contours
    cells.append(('markdown', """---
### Exercise 18 (Advanced): 2D Density Contours for Continuous Covariance
* **Objective**: Overlay continuous 2D density contour levels over a scatter sample to expose modal density peaks.
* **Problem**: Determine where the dense core of transaction profitability lies relative to customer age.
* **Starter Code**:
```python
# sns.kdeplot(data=sample_df, x='customer_age', y='profit', levels=6, fill=True)
```
* **Hint**: Sample 2,000 points and use `levels=7` for clear topographic contours.
* **Expected Output**: Topographic density curves displaying bivariate concentration.
"""))

    cells.append(('code', """# Solution: Exercise 18
sample_ex18 = df.dropna(subset=['customer_age']).sample(2500, random_state=42)

fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
sns.kdeplot(
    data=sample_ex18, x='customer_age', y='profit',
    levels=7, cmap='mako', fill=True, alpha=0.6, ax=ax
)

ax.scatter(sample_ex18['customer_age'], sample_ex18['profit'], color='#333333', s=4, alpha=0.15)
ax.axhline(0, color='red', ls='--', lw=1)

ax.set_title("Ex 18: Bivariate 2D Density Contours (Customer Age vs Profit)", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Customer Age", fontweight='semibold')
ax.set_ylabel("Net Profit ($)", fontweight='semibold')
ax.set_ylim(-150, 300)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The highest density cluster concentrates between ages 30–50 with net profits around $25–$75.
* **Professional Insight**: Contours reveal bivariate modes that individual scatter points obscure.
* **Common Mistake**: Calculating 2D KDE on 100,000 un-sampled rows, resulting in long execution times.
"""))

    # EXERCISE 19: Dumbbell / DNA Plot
    cells.append(('markdown', """---
### Exercise 19 (Advanced): Dumbbell Plot for Year-over-Year (YoY) Shifts
* **Objective**: Create a horizontal dumbbell plot showing 2024 vs 2025 revenue across the top 10 sub-categories.
* **Problem**: Compare multi-category shift across two distinct temporal periods without messy grouped bars.
* **Starter Code**:
```python
# ax.plot([y2024, y2025], [i, i], color='gray')
# ax.scatter(y2024, i, color='blue')
# ax.scatter(y2025, i, color='green')
```
* **Hint**: Connect corresponding points with a horizontal line segment.
* **Expected Output**: A series of horizontal dumbbells with blue (2024) and green (2025) nodes.
"""))

    cells.append(('code', """# Solution: Exercise 19
yoy_sub = df.groupby(['sub_category', df['date'].dt.year])['sales'].sum().unstack() / 1e3
yoy_sub['delta'] = yoy_sub[2025] - yoy_sub[2024]
yoy_sub.sort_values(2025, inplace=True)

fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
y_pos = np.arange(len(yoy_sub))

# Connecting Lines
for i, (sub, row) in enumerate(yoy_sub.iterrows()):
    ax.plot([row[2024], row[2025]], [i, i], color='#999999', lw=2.0, zorder=1)

# Nodes
ax.scatter(yoy_sub[2024], y_pos, color='#1f77b4', s=70, zorder=2, label='2024 Sales')
ax.scatter(yoy_sub[2025], y_pos, color='#2ca02c', s=70, zorder=2, label='2025 Sales')

ax.set_yticks(y_pos)
ax.set_yticklabels(yoy_sub.index, fontweight='semibold')
ax.set_title("Ex 19: Dumbbell Plot: YoY Revenue Shift by Sub-Category (2024 vs 2025)", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Gross Sales ($ in Thousands)", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=True, loc='lower right')
ax.grid(axis='x', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Almost all sub-categories expanded in 2025, with Laptops and Phones exhibiting the widest spans.
* **Professional Insight**: Dumbbell plots focus visual attention directly on the distance (magnitude of change) between two states.
* **Common Mistake**: Using grouped vertical bars that force the eye to compare heights across neighboring columns.
"""))

    # EXERCISE 20: Slope Chart
    cells.append(('markdown', """---
### Exercise 20 (Advanced): Slope Chart for Period-over-Period Metric Shifts
* **Objective**: Construct a slope chart showing regional return rate changes from 2024 to 2025.
* **Problem**: Visualize relative rank changes and magnitude shifts across two discrete points in time.
* **Starter Code**:
```python
# for reg in regions:
#     ax.plot([0, 1], [val2024, val2025], marker='o')
```
* **Hint**: Set X-ticks strictly to `[0, 1]` with labels `['2024', '2025']`.
* **Expected Output**: A clean slope chart with labeled lines connecting two vertical axes.
"""))

    cells.append(('code', """# Solution: Exercise 20
reg_yoy = df.groupby(['region', df['date'].dt.year])['returned'].mean().unstack() * 100

fig, ax = plt.subplots(figsize=(7, 5), dpi=100)
colors_slope = {'North': '#1f77b4', 'South': '#d62728', 'East': '#2ca02c', 'West': '#9467bd'}

for reg, row in reg_yoy.iterrows():
    ax.plot([0, 1], [row[2024], row[2025]], color=colors_slope[reg], lw=2.5, marker='o', ms=6)
    ax.text(-0.05, row[2024], f"{reg} ({row[2024]:.1f}%)", ha='right', va='center', fontweight='bold', color=colors_slope[reg])
    ax.text(1.05, row[2025], f"{reg} ({row[2025]:.1f}%)", ha='left', va='center', fontweight='bold', color=colors_slope[reg])

ax.set_xticks([0, 1])
ax.set_xticklabels(['FY 2024', 'FY 2025'], fontsize=11, fontweight='bold')
ax.set_xlim(-0.35, 1.35)
ax.set_ylabel("Merchandise Return Rate (%)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.PercentFormatter())
ax.set_title("Ex 20: Regional Return Rate Trajectory (Slope Chart)", fontsize=12, fontweight='bold', loc='left', pad=15)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The South region exhibits the steepest positive slope, indicating deteriorating return dynamics.
* **Professional Insight**: Slope charts eliminate visual clutter when comparing before/after states across 3 to 6 entities.
* **Common Mistake**: Overcrowding with 20+ entities, causing overlapping text labels.
"""))

    # EXERCISE 21: Parallel Coordinates
    cells.append(('markdown', """---
### Exercise 21 (Advanced): Parallel Coordinates Plot for High-Dimensional Profiling
* **Objective**: Use `pd.plotting.parallel_coordinates()` to visualize normalized multi-dimensional metrics across Customer Segments.
* **Problem**: Uncover distinct multivariate signatures across Consumer, Corporate, Home Office, and Enterprise tiers.
* **Starter Code**:
```python
# from pandas.plotting import parallel_coordinates
# parallel_coordinates(summary_df, 'customer_segment', color=...)
```
* **Hint**: Min-Max normalize numerical features to $[0, 1]$ before plotting.
* **Expected Output**: Multi-line profile traces crossing parallel vertical axes.
"""))

    cells.append(('code', """# Solution: Exercise 21
from pandas.plotting import parallel_coordinates

seg_prof = df.groupby('customer_segment').agg({
    'sales': 'mean',
    'profit': 'mean',
    'discount': 'mean',
    'quantity': 'mean',
    'returned': 'mean'
}).reset_index()

# Min-Max Normalization to [0, 1]
norm_df = seg_prof.copy()
for col in ['sales', 'profit', 'discount', 'quantity', 'returned']:
    norm_df[col] = (norm_df[col] - df[col].min()) / (df[col].max() - df[col].min()) * 100

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=100)
parallel_coordinates(norm_df, 'customer_segment', colormap='Set1', ax=ax, linewidth=2.5)

ax.set_title("Ex 21: Normalized Multivariate Profiles Across Customer Segments", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Normalized Metric Index (0 to 100)", fontweight='semibold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)
ax.legend(title='Customer Segment', loc='upper right')

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Enterprise accounts rank highest in sales and quantity while maintaining moderate discounts.
* **Professional Insight**: Parallel coordinates allow simultaneous visual evaluation of 4+ continuous features across categories.
* **Common Mistake**: Failing to normalize features, allowing large metrics (e.g. Sales) to completely crush small metrics (e.g. Discount).
"""))

    # EXERCISE 22: Treemap
    cells.append(('markdown', """---
### Exercise 22 (Advanced): Plotly Treemap for Hierarchical Revenue Composition
* **Objective**: Construct an interactive Plotly Treemap displaying `category` $\\rightarrow$ `sub_category` sized by `sales` and colored by `profit`.
* **Problem**: Present nested compositional hierarchies with dual quantitative encodings.
* **Starter Code**:
```python
# px.treemap(agg_data, path=['category', 'sub_category'], values='sales', color='profit')
```
* **Hint**: Use `color_continuous_scale='RdYlGn'` to highlight profitable vs unprofitable nodes.
* **Expected Output**: Nested rectangular tiles sized by revenue and shaded by profit.
"""))

    cells.append(('code', """# Solution: Exercise 22
tree_agg = df.groupby(['category', 'sub_category']).agg({'sales': 'sum', 'profit': 'sum'}).reset_index()

fig_tree = px.treemap(
    tree_agg,
    path=['category', 'sub_category'],
    values='sales',
    color='profit',
    color_continuous_scale='RdYlGn',
    title="Ex 22: Interactive Hierarchical Treemap: Category & Sub-Category Performance"
)
fig_tree.update_layout(template='plotly_white')
fig_tree.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Laptops and Phones dominate rectangular area and show bright green (high profit), whereas Tables shows red (negative profit).
* **Professional Insight**: Treemaps are the premier visual encoding for nested part-to-whole hierarchies.
* **Common Mistake**: Using treemaps when hierarchy levels have negative values in the sizing metric.
"""))

    # EXERCISE 23: Marginal Rug Plots
    cells.append(('markdown', """---
### Exercise 23 (Advanced): Scatter Plot with Marginal Rug Encodings
* **Objective**: Create a scatter plot with 1D tick marks along the axes ("rug plot") displaying individual marginal observations.
* **Problem**: Preserve visibility of exact data point positions along the boundaries.
* **Starter Code**:
```python
# sns.scatterplot(...)
# sns.rugplot(..., color='black', alpha=0.3)
```
* **Hint**: Sample 800 rows for clean, distinct rug ticks.
* **Expected Output**: A scatter plot bordered by fine comb-like tick marks.
"""))

    cells.append(('code', """# Solution: Exercise 23
sample_ex23 = df.sample(800, random_state=42)

fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
sns.scatterplot(data=sample_ex23, x='sales', y='profit', color='#3182bd', alpha=0.5, s=25, ax=ax)
sns.rugplot(data=sample_ex23, x='sales', y='profit', color='#08519c', alpha=0.3, height=0.04, ax=ax)

ax.set_title("Ex 23: Bivariate Scatter with Marginal Rug Encodings", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Sales ($)", fontweight='semibold')
ax.set_ylabel("Profit ($)", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The rug plot exposes high transaction density near zero, which is obscured by the scatter points.
* **Professional Insight**: Rug plots provide zero-parameter marginal distribution visibility without binning assumptions.
* **Common Mistake**: Applying rug plots to 100k rows, turning the axis spines into solid black blocks.
"""))

    # EXERCISE 24: Lorenz Curve
    cells.append(('markdown', """---
### Exercise 24 (Advanced): Lorenz Curve & Gini Coefficient for Customer Revenue
* **Objective**: Calculate and plot the Lorenz Curve of customer revenue inequality, comparing it against the line of perfect equality.
* **Problem**: Determine the level of customer concentration in enterprise revenue.
* **Starter Code**:
```python
# cust_rev = df.groupby('customer_id')['sales'].sum().sort_values()
# cum_sales = np.cumsum(cust_rev) / cust_rev.sum()
```
* **Hint**: Plot cumulative population fraction vs cumulative revenue fraction.
* **Expected Output**: A curved Lorenz line bowing below the 45-degree diagonal.
"""))

    cells.append(('code', """# Solution: Exercise 24
cust_rev = df.groupby('customer_id')['sales'].sum().sort_values().values
cum_sales = np.cumsum(cust_rev) / np.sum(cust_rev)
cum_pop = np.linspace(0, 1, len(cust_rev))

# Approximate Gini Coefficient
trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
gini = 1 - 2 * trapz_fn(cum_sales, cum_pop)

fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
ax.plot(cum_pop, cum_sales, color='#08519c', lw=2.5, label=f'Lorenz Curve (Gini = {gini:.2f})')
ax.plot([0, 1], [0, 1], color='#cb181d', ls='--', lw=1.5, label='Perfect Equality (45° Line)')

ax.fill_between(cum_pop, cum_sales, cum_pop, color='#08519c', alpha=0.15)
ax.set_title("Ex 24: Lorenz Curve: Customer Revenue Concentration Audit", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Cumulative Share of Customers", fontweight='semibold')
ax.set_ylabel("Cumulative Share of Gross Revenue", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=True, loc='upper left')
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The Gini coefficient is ~0.35, indicating moderate concentration where the top 20% of customers drive ~45% of total sales.
* **Professional Insight**: Lorenz curves provide mathematical evaluation of customer reliance risk.
* **Common Mistake**: Sorting descending instead of ascending, which inverts the curve above the diagonal.
"""))

    # EXERCISE 25 - 32: Plotly
    cells.append(('markdown', """---
### Exercise 25 (Plotly): Interactive Candlestick / OHLC Box Representation
* **Objective**: Use `go.Figure(go.Box(...))` to build an interactive monthly sales box plot showing median, quartiles, and extremes.
* **Problem**: Build interactive financial distribution summaries over time.
* **Starter Code**:
```python
# go.Figure(go.Box(x=df['date'].dt.to_period('M').astype(str), y=df['sales']))
```
* **Hint**: Use `boxpoints=False` to maintain rendering speed.
* **Expected Output**: An interactive monthly box plot with hover tooltips.
"""))

    cells.append(('code', """# Solution: Exercise 25
monthly_sample = df.sample(8000, random_state=42).copy()
monthly_sample['month_str'] = monthly_sample['date'].dt.to_period('M').astype(str)

fig_box = px.box(
    monthly_sample, x='month_str', y='sales',
    title="Ex 25: Interactive Monthly Sales Distribution (Interactive Tooltips)",
    labels={'month_str': 'Operational Month', 'sales': 'Sales ($)'}
)
fig_box.update_layout(template='plotly_white')
fig_box.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Monthly median sales remain stable near $120–$140, while upper whiskers expand during Q4.
* **Professional Insight**: Interactive box plots allow executives to inspect quartiles directly on hover without reading static tables.
* **Common Mistake**: Plotting all 100k outlier points in the browser, causing DOM lag.
"""))

    # EXERCISE 26: Plotly Ternary Plot
    cells.append(('markdown', """---
### Exercise 26 (Plotly): Interactive Ternary Plot for 3-Component Composition
* **Objective**: Create a ternary plot displaying the compositional split of sales across the 3 categories for each regional city.
* **Problem**: Analyze product category mix across metropolitan markets.
* **Starter Code**:
```python
# px.scatter_ternary(city_comp, a='Tech', b='Furn', c='Supplies', hover_name='city')
```
* **Hint**: City shares must sum to 100%.
* **Expected Output**: A triangular coordinate space mapping city category profiles.
"""))

    cells.append(('code', """# Solution: Exercise 26
city_mix = df.pivot_table(index='city', columns='category', values='sales', aggfunc='sum')
city_mix = city_mix.divide(city_mix.sum(axis=1), axis=0).reset_index()

fig_tern = px.scatter_ternary(
    city_mix, a='Technology', b='Furniture', c='Office Supplies',
    hover_name='city', size_max=15,
    title="Ex 26: Ternary Plot: 3-Part Category Revenue Mix by Metropolitan Market"
)
fig_tern.update_layout(template='plotly_white')
fig_tern.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Most cities cluster near the center-left, indicating balanced demand with a lean toward Technology.
* **Professional Insight**: Ternary plots represent 3 compositional proportions that sum to 100%.
* **Common Mistake**: Passing raw volume instead of normalized proportions to ternary coordinates.
"""))

    # EXERCISE 27: Plotly Sankey Diagram
    cells.append(('markdown', """---
### Exercise 27 (Plotly): Interactive Sankey Diagram for Customer Flow
* **Objective**: Build a Sankey diagram showing order flow from `customer_segment` $\\rightarrow$ `category` $\\rightarrow$ `returned`.
* **Problem**: Trace multi-stage customer volume through product categories to terminal fulfillment.
* **Starter Code**:
```python
# go.Sankey(node=dict(...), link=dict(source=..., target=..., value=...))
```
* **Hint**: Encode unique node labels with sequential integer indices.
* **Expected Output**: An interactive flow diagram with fluid bandwidth ribbons.
"""))

    cells.append(('code', """# Solution: Exercise 27
# 1. Segments to Categories
f1 = df.groupby(['customer_segment', 'category']).size().reset_index(name='count')
# 2. Categories to Return Status
f2 = df.groupby(['category', 'returned']).size().reset_index(name='count')
f2['returned_label'] = f2['returned'].map({0: 'Retained Order', 1: 'Returned Order'})

# Map Unique Labels to Indices
all_nodes = list(df['customer_segment'].unique()) + list(df['category'].unique()) + ['Retained Order', 'Returned Order']
node_dict = {name: i for i, name in enumerate(all_nodes)}

sources = [node_dict[r['customer_segment']] for _, r in f1.iterrows()] + [node_dict[r['category']] for _, r in f2.iterrows()]
targets = [node_dict[r['category']] for _, r in f1.iterrows()] + [node_dict[r['returned_label']] for _, r in f2.iterrows()]
values = list(f1['count']) + list(f2['count'])

fig_sankey = go.Figure(data=[go.Sankey(
    node=dict(pad=15, thickness=20, line=dict(color="black", width=0.5), label=all_nodes, color="#3182bd"),
    link=dict(source=sources, target=targets, value=values, color="rgba(49, 130, 189, 0.3)")
)])

fig_sankey.update_layout(title_text="Ex 27: Multi-Stage Customer Order Flow to Fulfillment (Sankey)", template='plotly_white')
fig_sankey.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Consumer orders drive the majority of volume into all three categories, with roughly 12% terminating in returns.
* **Professional Insight**: Sankey diagrams are the most effective visual tool for tracking conversion, funnel drop-off, and energy/volume flows.
* **Common Mistake**: Mis-indexing source and target integer IDs, causing twisted or looping links.
"""))

    # EXERCISE 28: Plotly Dual Axis
    cells.append(('markdown', """---
### Exercise 28 (Plotly): Interactive Dual-Axis Chart with `make_subplots`
* **Objective**: Create an interactive dual-axis chart with `plotly.subplots.make_subplots(specs=[[{"secondary_y": True}]])`.
* **Problem**: Allow executives to zoom and inspect monthly Sales and Return Rate with independent hover tooltips.
* **Starter Code**:
```python
# from plotly.subplots import make_subplots
# fig = make_subplots(specs=[[{"secondary_y": True}]])
```
* **Hint**: Use `secondary_y=True` on the second trace.
* **Expected Output**: A synchronized interactive chart with left and right Y-axes.
"""))

    cells.append(('code', """# Solution: Exercise 28
from plotly.subplots import make_subplots

m_agg = df.set_index('date').resample('ME').agg({'sales': 'sum', 'returned': 'mean'}).reset_index()

fig_dual = make_subplots(specs=[[{"secondary_y": True}]])

fig_dual.add_trace(
    go.Scatter(x=m_agg['date'], y=m_agg['sales'], name="Monthly Sales ($)", line=dict(color='#1f77b4', width=2.5)),
    secondary_y=False
)

fig_dual.add_trace(
    go.Scatter(x=m_agg['date'], y=m_agg['returned'] * 100, name="Return Rate (%)", line=dict(color='#d62728', width=2.5, dash='dash')),
    secondary_y=True
)

fig_dual.update_layout(title_text="Ex 28: Interactive Synchronized Dual-Axis (Sales & Return Rate)", template='plotly_white')
fig_dual.update_yaxes(title_text="Sales ($)", secondary_y=False)
fig_dual.update_yaxes(title_text="Return Rate (%)", secondary_y=True)
fig_dual.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Synchronized interactive zooming enables micro-inspection of specific holiday promotional periods.
* **Professional Insight**: Plotly dual-axis charts allow clients to isolate traces by clicking legend entries.
* **Common Mistake**: Omitting `specs=[[{"secondary_y": True}]]`, which causes Plotly to throw an error when `secondary_y=True` is passed to `add_trace`.
"""))

    # EXERCISE 29: Plotly Hovertemplate
    cells.append(('markdown', """---
### Exercise 29 (Plotly): Custom Hovertemplate Engineering
* **Objective**: Design a bespoke HTML hover tooltip on an interactive scatter plot showing Sub-Category, Transaction ID, Sales, Margin %, and Return Flag.
* **Problem**: Default hover strings contain raw unformatted variable names.
* **Starter Code**:
```python
# fig.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>Sales: $%{x:,.2f}...")
```
* **Hint**: Pass metadata into `customdata`.
* **Expected Output**: Rich HTML tooltips appearing on cursor hover.
"""))

    cells.append(('code', """# Solution: Exercise 29
sample_ex29 = df.sample(1500, random_state=42).copy()
sample_ex29['margin_pct'] = (sample_ex29['profit'] / sample_ex29['sales'] * 100).round(1)

fig_hover = go.Figure(data=go.Scatter(
    x=sample_ex29['sales'],
    y=sample_ex29['profit'],
    mode='markers',
    marker=dict(color=sample_ex29['discount'], colorscale='Viridis', showscale=True, size=8, colorbar=dict(title="Discount")),
    customdata=np.stack((sample_ex29['sub_category'], sample_ex29['transaction_id'], sample_ex29['margin_pct'], sample_ex29['returned']), axis=-1),
    hovertemplate=(
        "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
        "Gross Sales: $%{x:,.2f}<br>"
        "Net Profit: $%{y:,.2f}<br>"
        "Margin: %{customdata[2]}%<br>"
        "Returned: %{customdata[3]}<extra></extra>"
    )
))

fig_hover.update_layout(title="Ex 29: Custom Enterprise HTML Tooltip Engineering", template='plotly_white')
fig_hover.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Clean tooltips provide immediate operational context without cluttering the visual canvas.
* **Professional Insight**: Appending `<extra></extra>` eliminates the default secondary trace box in Plotly tooltips.
* **Common Mistake**: Forgetting `axis=-1` in `np.stack()`, which transposes the customdata array and breaks column indices.
"""))

    # EXERCISE 30: Plotly Bubble Map
    cells.append(('markdown', """---
### Exercise 30 (Plotly): Metropolitan Geographic Performance Bubble Plot
* **Objective**: Aggregate sales and profit by City and plot an interactive bubble chart representing city performance.
* **Problem**: Compare metropolitan market throughput across regions.
* **Starter Code**:
```python
# px.scatter(city_df, x='sales', y='profit', size='orders', color='region', hover_name='city')
```
* **Hint**: Scale bubble size by order volume.
* **Expected Output**: An interactive bubble chart mapping city economics.
"""))

    cells.append(('code', """# Solution: Exercise 30
city_summary = df.groupby(['city', 'region']).agg({
    'sales': 'sum',
    'profit': 'sum',
    'transaction_id': 'count'
}).reset_index().rename(columns={'transaction_id': 'orders'})

city_summary['sales_k'] = city_summary['sales'] / 1e3
city_summary['profit_k'] = city_summary['profit'] / 1e3

fig_city = px.scatter(
    city_summary, x='sales_k', y='profit_k', size='orders', color='region',
    hover_name='city', text='city',
    title="Ex 30: Metropolitan Market Hub Performance (Size = Order Volume)",
    labels={'sales_k': 'Total Sales ($K)', 'profit_k': 'Total Net Profit ($K)'}
)
fig_city.update_traces(textposition='top center')
fig_city.update_layout(template='plotly_white')
fig_city.show()
"""))

    cells.append(('markdown', """* **Interpretation**: New York and Los Angeles lead in sales, profit, and order volume, while smaller hubs cluster near the origin.
* **Professional Insight**: Labeling bubble markers with `textposition='top center'` enables rapid executive identification of key hubs.
* **Common Mistake**: Using geographic choropleths when regional hubs are discrete metropolitan points rather than continuous polygons.
"""))

    # EXERCISE 31: Plotly Sunburst
    cells.append(('markdown', """---
### Exercise 31 (Plotly): Multi-Level Hierarchical Sunburst
* **Objective**: Construct an interactive Sunburst chart mapping `region` $\\rightarrow$ `category` $\\rightarrow$ `sub_category`.
* **Problem**: Provide an intuitive click-to-expand radial hierarchy for regional product lines.
* **Starter Code**:
```python
# px.sunburst(df_sub, path=['region', 'category', 'sub_category'], values='sales')
```
* **Hint**: Sizing by sales creates proportional arc angles.
* **Expected Output**: Concentric radial rings that zoom in upon clicking.
"""))

    cells.append(('code', """# Solution: Exercise 31
sun_agg = df.groupby(['region', 'category', 'sub_category'])['sales'].sum().reset_index()

fig_sun = px.sunburst(
    sun_agg, path=['region', 'category', 'sub_category'], values='sales',
    title="Ex 31: Interactive Radial Sunburst Hierarchy (Click Sector to Drill Down)"
)
fig_sun.update_layout(template='plotly_white')
fig_sun.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Radial proportions show consistent category shares across all four geographic regions.
* **Professional Insight**: Sunburst charts provide intuitive click-to-zoom drill-down capabilities for non-technical stakeholders.
* **Common Mistake**: Passing negative values to `values`, which breaks radial geometry in Plotly.
"""))

    # EXERCISE 32: Plotly Animated Bar Race Concept
    cells.append(('markdown', """---
### Exercise 32 (Plotly): Animated Quarterly Regional Revenue Evolution
* **Objective**: Build an animated bar chart showing regional sales evolving quarter-by-quarter across 2024 and 2025.
* **Problem**: Showcase temporal shifts in market dominance over time.
* **Starter Code**:
```python
# px.bar(q_data, x='region', y='sales', animation_frame='quarter', range_y=[0, max_y])
```
* **Hint**: Set static `range_y` so axis bounds do not jump during animation.
* **Expected Output**: An interactive bar chart with a Play button and scrubber slider.
"""))

    cells.append(('code', """# Solution: Exercise 32
q_reg = df.groupby([df['date'].dt.to_period('Q').astype(str).rename('quarter'), 'region'])['sales'].sum().reset_index()

fig_anim_bar = px.bar(
    q_reg, x='region', y='sales', color='region',
    animation_frame='quarter',
    range_y=[0, q_reg['sales'].max() * 1.15],
    title="Ex 32: Animated Quarterly Regional Sales Trajectory (Press Play)",
    labels={'sales': 'Quarterly Sales ($)', 'region': 'Geographic Region'}
)
fig_anim_bar.update_layout(template='plotly_white', showlegend=False)
fig_anim_bar.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The animation illustrates how the North and West regions consistently lead, with surges during Q4 quarters.
* **Professional Insight**: Always fix the axis limits (`range_y`) during animations to avoid jarring visual jumps.
* **Common Mistake**: Failing to set `range_y`, which causes the Y-axis to rescale on every frame and misleads viewers.
"""))

    # EXERCISE 33 - 40: Storytelling
    cells.append(('markdown', """---
### Exercise 33 (Storytelling): The "Declining Margin" Explanatory Chart
* **Objective**: Create a focused explanatory chart that guides the viewer's eye to declining profit margins using an annotated threshold line and callout text.
* **Problem**: Communicate that despite record revenue, operating margin fell below the 15% corporate threshold in late 2025.
* **Starter Code**:
```python
# ax.plot(margin_series)
# ax.axhline(15, color='red', ls='--')
# ax.annotate(...)
```
* **Hint**: Use contrasting colors to highlight the breach zone.
* **Expected Output**: A line chart with an annotated warning zone below the threshold.
"""))

    cells.append(('code', """# Solution: Exercise 33
monthly_margin = (df.set_index('date').resample('ME')['profit'].sum() / df.set_index('date').resample('ME')['sales'].sum()) * 100

fig, ax = plt.subplots(figsize=(11, 4.8), dpi=100)

ax.plot(monthly_margin.index, monthly_margin, color='#08519c', lw=2.5, marker='o')
ax.axhline(15.0, color='#cb181d', ls='--', lw=1.5, label='Corporate Minimum Margin Target (15.0%)')

# Highlight Breach Zone
ax.fill_between(monthly_margin.index, monthly_margin, 15.0, where=(monthly_margin < 15.0), color='#cb181d', alpha=0.2, label='Target Breach (Margin Compression)')

ax.annotate(
    "Target Breach:\\nQ3-Q4 2025 Margin fell to 14.1%\\ndue to aggressive discounting",
    xy=(mdates.date2num(pd.Timestamp('2025-10-31')), 14.1),
    xytext=(mdates.date2num(pd.Timestamp('2025-02-01')), 12.5),
    arrowprops=dict(facecolor='#cb181d', shrink=0.08, width=1.5, headwidth=5),
    fontsize=9.5, fontweight='bold', color='#cb181d',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff5f0', edgecolor='#cb181d')
)

ax.set_title("Ex 33: Explanatory Story: Operating Margin Compression Below Corporate Target", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Net Operating Margin (%)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.PercentFormatter())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='lower left', frameon=True)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The chart immediately directs executive attention to the breach period in late 2025.
* **Professional Insight**: Explanatory charts establish a benchmark target line and highlight variance from that standard.
* **Common Mistake**: Presenting the line without a target benchmark, leaving stakeholders to guess what constitutes acceptable margin.
"""))

    # EXERCISE 34: Storytelling - Loss Leader Anomaly
    cells.append(('markdown', """---
### Exercise 34 (Storytelling): The "Loss-Leader" Anomaly Narrative
* **Objective**: Isolate and showcase the negative margin anomaly in "Tables" by graying out all healthy sub-categories.
* **Problem**: Prove to executive leadership that an isolated subcategory is responsible for dragging down Furniture sector profits.
* **Starter Code**:
```python
# for sub in subcategories:
#     color = 'red' if sub == 'Tables' else '#cccccc'
#     ax.plot(...)
```
* **Hint**: Use selective high-contrast focal coloring.
* **Expected Output**: A chart where 14 lines are muted gray and only the anomaly is bold red.
"""))

    cells.append(('code', """# Solution: Exercise 34
subcat_monthly = df.set_index('date').groupby(['sub_category', pd.Grouper(freq='QE')])['profit'].sum().unstack(level=0) / 1e3

fig, ax = plt.subplots(figsize=(11, 5), dpi=100)

for col in subcat_monthly.columns:
    if col == 'Tables':
        ax.plot(subcat_monthly.index.astype(str), subcat_monthly[col], color='#cb181d', lw=3.0, marker='o', label='Tables (Severe Loss)', zorder=5)
    else:
        ax.plot(subcat_monthly.index.astype(str), subcat_monthly[col], color='#cccccc', lw=1.0, alpha=0.6, zorder=1)

ax.axhline(0, color='black', ls='--', lw=1)
ax.set_title("Ex 34: De-Emphasized Context: 'Tables' is the Sole Severe Profit Drain", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Quarterly Net Profit ($K)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='lower left', frameon=True)
ax.grid(True, linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: All other sub-categories generate consistent positive profit; Tables is uniquely negative throughout the biennial cycle.
* **Professional Insight**: Graying out non-focal data is the single most powerful visual technique to eliminate noise in executive presentations.
* **Common Mistake**: Coloring all 15 lines with distinct rainbow colors, creating an unreadable spaghetti chart.
"""))

    # EXERCISE 35: Storytelling - 2x2 Strategic Matrix
    cells.append(('markdown', """---
### Exercise 35 (Storytelling): Strategic BCG-Style Performance Matrix
* **Objective**: Plot sub-categories on a 2x2 matrix (X = Sales Volume, Y = Profit Margin %) partitioned by median lines into 4 quadrants: "Stars", "Cash Cows", "Question Marks", "Dogs".
* **Problem**: Categorize the product portfolio for strategic capital allocation.
* **Starter Code**:
```python
# ax.axvline(med_sales); ax.axhline(med_margin)
# ax.scatter(...)
```
* **Hint**: Annotate quadrant labels in the corners.
* **Expected Output**: A 4-quadrant strategic matrix with labeled quadrants.
"""))

    cells.append(('code', """# Solution: Exercise 35
portfolio = df.groupby('sub_category').agg({'sales': 'sum', 'profit': 'sum'}).reset_index()
portfolio['sales_m'] = portfolio['sales'] / 1e6
portfolio['margin_pct'] = (portfolio['profit'] / portfolio['sales']) * 100

x_med = portfolio['sales_m'].median()
y_med = portfolio['margin_pct'].median()

fig, ax = plt.subplots(figsize=(10, 6), dpi=100)

ax.scatter(portfolio['sales_m'], portfolio['margin_pct'], color='#08519c', s=80, alpha=0.8)
for _, r in portfolio.iterrows():
    ax.text(r['sales_m'] + 0.05, r['margin_pct'], r['sub_category'], fontsize=8.5, fontweight='semibold')

# Quadrant Dividing Lines
ax.axvline(x_med, color='#888888', ls=':', lw=1.2)
ax.axhline(y_med, color='#888888', ls=':', lw=1.2)

# Quadrant Strategic Labels
ax.text(0.95, 0.95, "STARS\\n(High Volume, High Margin)", transform=ax.transAxes, ha='right', va='top', fontsize=10, fontweight='bold', color='#2ca02c')
ax.text(0.05, 0.95, "NICHE PROFIT MAKERS\\n(Low Volume, High Margin)", transform=ax.transAxes, ha='left', va='top', fontsize=10, fontweight='bold', color='#1f77b4')
ax.text(0.95, 0.05, "VOLUME DRIVERS\\n(High Volume, Low Margin)", transform=ax.transAxes, ha='right', va='bottom', fontsize=10, fontweight='bold', color='#ff7f0e')
ax.text(0.05, 0.05, "STRATEGIC DRAINS\\n(Low Volume, Low Margin)", transform=ax.transAxes, ha='left', va='bottom', fontsize=10, fontweight='bold', color='#cb181d')

ax.set_title("Ex 35: Enterprise Portfolio Matrix: Capital Allocation Quadrants", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Gross Sales ($ Millions)", fontweight='semibold')
ax.set_ylabel("Net Operating Margin (%)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.PercentFormatter())
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.1f}M"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.3)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Laptops and Phones occupy the "Stars" quadrant; Tables falls into the "Strategic Drains" quadrant.
* **Professional Insight**: 2x2 strategic matrices bridge statistical data science and executive corporate strategy.
* **Common Mistake**: Setting the quadrant center to zero rather than median/mean performance benchmarks.
"""))

    # EXERCISE 36: Storytelling - Data-Ink Optimization
    cells.append(('markdown', """---
### Exercise 36 (Storytelling): Tufte-Style Minimalist Bar Chart
* **Objective**: Redesign a standard bar chart to achieve a maximum data-ink ratio by removing all spines, background fills, and tick marks.
* **Problem**: Eliminate visual clutter while maintaining full data integrity.
* **Starter Code**:
```python
# for spine in ax.spines.values(): spine.set_visible(False)
# ax.tick_params(left=False, bottom=False)
```
* **Hint**: Use direct text labels at the end of bars instead of X-axis ticks.
* **Expected Output**: A minimalist bar chart with zero chart junk.
"""))

    cells.append(('code', """# Solution: Exercise 36
channel_pnl = df.groupby('sales_channel')['profit'].sum().sort_values(ascending=True) / 1e3

fig, ax = plt.subplots(figsize=(9, 4), dpi=100)

bars = ax.barh(channel_pnl.index, channel_pnl, color='#3182bd', height=0.5)

# Tufte Despining
for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(left=False, bottom=False, labelbottom=False)
ax.set_yticks(range(len(channel_pnl)))
ax.set_yticklabels(channel_pnl.index, fontweight='bold', fontsize=10, color='#333333')

# Direct Value Labeling
for bar in bars:
    w = bar.get_width()
    ax.text(w + 15, bar.get_y() + bar.get_height()/2, f"${w:,.0f}K", va='center', fontweight='bold', fontsize=9.5, color='#08519c')

ax.set_xlim(0, channel_pnl.max() * 1.2)
ax.set_title("Ex 36: Tufte Minimalist Bar Chart: Pure Data-Ink Ratio (Zero Spines/Ticks)", fontsize=11, fontweight='bold', loc='left', pad=12)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Online Web and Direct Retail generate the vast majority of net profit.
* **Professional Insight**: Removing redundant axes and borders directs 100% of cognitive energy to data values.
* **Common Mistake**: Removing value labels alongside the axis, leaving viewers unable to read magnitudes.
"""))

    # EXERCISE 37: Storytelling - Return Vulnerability
    cells.append(('markdown', """---
### Exercise 37 (Storytelling): The Discount-to-Return Hazard Curve
* **Objective**: Plot return rate % across discrete discount bins, adding callout text explaining the operational mechanism.
* **Problem**: Demonstrate that steep discounting creates an adverse selection cycle where return rates triple.
* **Starter Code**:
```python
# bins = [0, 0.1, 0.2, 0.3, 0.5, 0.7]
# ax.plot(bin_centers, return_rates, marker='o')
```
* **Hint**: Add an annotation warning of the >20% return hazard zone.
* **Expected Output**: An ascending hazard curve with an explanatory callout box.
"""))

    cells.append(('code', """# Solution: Exercise 37
df['disc_tier'] = pd.cut(df['discount'], bins=[-0.01, 0.10, 0.20, 0.35, 0.50, 1.0], labels=['0-10%', '11-20%', '21-35%', '36-50%', '>50%'])
hazard = df.groupby('disc_tier', observed=False)['returned'].mean() * 100

fig, ax = plt.subplots(figsize=(10, 4.5), dpi=100)

ax.plot(hazard.index.astype(str), hazard, color='#d62728', lw=2.5, marker='s', ms=6)
ax.fill_between(hazard.index.astype(str), hazard, color='#d62728', alpha=0.1)

ax.annotate(
    "Hazard Zone:\\nDeep discounts triple return rates\\ndue to impulse purchasing",
    xy=(3, hazard.iloc[3]), xytext=(1.5, hazard.iloc[3] + 4),
    arrowprops=dict(facecolor='#d62728', shrink=0.08, width=1.5, headwidth=5),
    fontsize=9.5, fontweight='bold', color='#d62728',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff5f0', edgecolor='#d62728')
)

ax.set_title("Ex 37: The Discount-to-Return Hazard Curve: Adverse Selection Vulnerability", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Promotional Discount Tier", fontweight='semibold')
ax.set_ylabel("Merchandise Return Rate (%)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.PercentFormatter())
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Return rates rise from 6% at low discounts to over 18% at heavy discounts (>35%).
* **Professional Insight**: Visualizing hazard curves connects pricing strategy to supply chain return costs.
* **Common Mistake**: Treating discount as a linear predictor without binning, which conceals threshold inflection points.
"""))

    # EXERCISE 38: Storytelling - Spotlight Focus
    cells.append(('markdown', """---
### Exercise 38 (Storytelling): The Spotlight Focus: Highlighting a Single Region
* **Objective**: Plot regional sales trajectories with the West highlighted in bold blue and the remaining 3 regions in muted gray.
* **Problem**: Focus executive focus on West region expansion without losing comparative context.
* **Starter Code**:
```python
# for reg in regions:
#     color = 'blue' if reg == 'West' else '#cccccc'
#     ax.plot(...)
```
* **Hint**: Use `zorder=5` on the spotlighted line to ensure it renders on top.
* **Expected Output**: A 4-line chart where one line is prominent and the others provide muted context.
"""))

    cells.append(('code', """# Solution: Exercise 38
reg_monthly = df.set_index('date').groupby(['region', pd.Grouper(freq='ME')])['sales'].sum().unstack(level=0) / 1e3

fig, ax = plt.subplots(figsize=(11, 4.8), dpi=100)

for reg in reg_monthly.columns:
    if reg == 'West':
        ax.plot(reg_monthly.index, reg_monthly[reg], color='#08519c', lw=3.0, marker='o', label='West Region (Market Leader)', zorder=5)
    else:
        ax.plot(reg_monthly.index, reg_monthly[reg], color='#cccccc', lw=1.2, ls='--', alpha=0.8, label='Other Regions' if reg=='East' else "", zorder=2)

ax.set_title("Ex 38: Spotlight Focus: West Region Revenue Outperformance", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Monthly Sales ($K)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=True, loc='upper left')
ax.grid(True, linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The West region maintained higher sales volume across both operating years.
* **Professional Insight**: Spotlight visualization provides context without overwhelming the viewer with competing colors.
* **Common Mistake**: Labeling all 3 muted lines in the legend, recreating legend clutter.
"""))

    # EXERCISE 39: Storytelling - Before-After Intervention
    cells.append(('markdown', """---
### Exercise 39 (Storytelling): The Policy Intervention Interrupted Time-Series
* **Objective**: Visualize the effect of a mid-period policy change using a vertical intervention line and pre/post trend fits.
* **Problem**: Demonstrate the impact of a January 2025 discount cap policy on profit trajectory.
* **Starter Code**:
```python
# ax.axvline(intervention_date, color='black', ls='--')
# ax.plot(pre_dates, pre_fit); ax.plot(post_dates, post_fit)
```
* **Hint**: Fit separate linear trends before and after the intervention date.
* **Expected Output**: A time-series chart bisected by a dashed intervention marker with slope changes.
"""))

    cells.append(('code', """# Solution: Exercise 39
m_prof = df.set_index('date').resample('ME')['profit'].sum().reset_index()
m_prof['sales_k'] = m_prof['profit'] / 1e3
split_date = pd.Timestamp('2025-01-01')

pre = m_prof[m_prof['date'] < split_date]
post = m_prof[m_prof['date'] >= split_date]

fig, ax = plt.subplots(figsize=(11, 5), dpi=100)

ax.plot(m_prof['date'], m_prof['sales_k'], color='#3182bd', lw=1.5, marker='o', alpha=0.7, label='Actual Monthly Profit')

# Fit Pre-intervention
x_pre = np.arange(len(pre))
p_pre = np.poly1d(np.polyfit(x_pre, pre['sales_k'], 1))
ax.plot(pre['date'], p_pre(x_pre), color='#cb181d', lw=2.5, ls='--', label='Pre-Policy Trajectory (Declining)')

# Fit Post-intervention
x_post = np.arange(len(post))
p_post = np.poly1d(np.polyfit(x_post, post['sales_k'], 1))
ax.plot(post['date'], p_post(x_post), color='#2ca02c', lw=2.5, ls='--', label='Post-Policy Trajectory (Rebounding)')

# Intervention Marker
ax.axvline(split_date, color='black', lw=1.5, ls=':')
ax.annotate(
    "Policy Intervention:\\nDiscount Cap Enacted\\n(Jan 1, 2025)",
    xy=(mdates.date2num(split_date), 180), xytext=(mdates.date2num(split_date) - 120, 210),
    arrowprops=dict(facecolor='black', shrink=0.08, width=1.2, headwidth=4),
    fontweight='bold', fontsize=9, bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0')
)

ax.set_title("Ex 39: Interrupted Time-Series: Reversing Margin Compression Post-Policy", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Monthly Profit ($K)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='lower left', frameon=True)
ax.grid(True, linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The post-intervention slope shows positive recovery following policy enactment.
* **Professional Insight**: Interrupted time-series charts provide visual evidence of policy intervention effects.
* **Common Mistake**: Connecting the pre- and post-trendlines across the intervention boundary, masking the discontinuity.
"""))

    # EXERCISE 40: Storytelling - C-Suite Executive One-Pager
    cells.append(('markdown', """---
### Exercise 40 (Storytelling): The Executive One-Pager Decision Brief
* **Objective**: Build a clean 3-element executive summary card featuring: Headline Takeaway, Visual Signal, and Recommended Next Action.
* **Problem**: Executive leadership requires a standalone visual brief that can be reviewed in under 30 seconds.
* **Starter Code**:
```python
# fig, ax = plt.subplots(figsize=(10, 4))
# Render focused chart + text blocks
```
* **Hint**: Combine a focused bar chart with clear explanatory text blocks.
* **Expected Output**: A decision-ready executive visual brief.
"""))

    cells.append(('code', """# Solution: Exercise 40
fig, (ax_text, ax_chart) = plt.subplots(nrows=1, ncols=2, figsize=(14, 4.5), gridspec_kw={'width_ratios': [1, 1.2]}, dpi=100)

# Left Panel: Executive Text Briefing
ax_text.axis('off')
ax_text.text(0.0, 0.95, "EXECUTIVE BRIEF: MARGIN RECOVERY ACTION", fontsize=11, fontweight='bold', color='#cb181d')
ax_text.text(0.0, 0.78, "Key Problem:", fontsize=10, fontweight='bold', color='#111111')
ax_text.text(0.0, 0.65, "Promotional discounts >20% on Furniture (primarily\\nTables) generated an annualized net loss of $280K.\\nFreight shipping exacerbates negative margins.", fontsize=9.5, color='#444444')

ax_text.text(0.0, 0.45, "Recommended Strategic Action:", fontsize=10, fontweight='bold', color='#111111')
ax_text.text(0.0, 0.30, "1. Enforce a hard 15% discount cap on Tables.\\n2. Restructure freight surcharges for oversized freight.\\n3. Reallocate promotion budget to Technology.", fontsize=9.5, color='#444444')

ax_text.text(0.0, 0.08, "Projected Financial Impact: +$420K Annualized Net Profit", fontsize=10, fontweight='bold', color='#2ca02c')

# Right Panel: Focused Comparison Bar Chart
cat_pnl = df.groupby('category').agg({'sales': 'sum', 'profit': 'sum'}).reset_index()
cat_pnl['margin_pct'] = (cat_pnl['profit'] / cat_pnl['sales']) * 100
colors_brief = ['#2ca02c', '#cb181d', '#2ca02c']

bars = ax_chart.bar(cat_pnl['category'], cat_pnl['margin_pct'], color=colors_brief, width=0.5)
ax_chart.axhline(0, color='black', lw=1)
ax_chart.axhline(15, color='#888888', ls='--', lw=1.2, label='Target (15%)')
ax_chart.set_title("Operating Margin (%) by Product Category", fontsize=10.5, fontweight='bold', loc='left')
ax_chart.set_ylabel("Net Margin (%)", fontweight='semibold')
ax_chart.yaxis.set_major_formatter(ticker.PercentFormatter())
ax_chart.spines['top'].set_visible(False)
ax_chart.spines['right'].set_visible(False)
ax_chart.legend(frameon=False, loc='upper right')

for bar in bars:
    h = bar.get_height()
    ax_chart.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.1f}%", ha='center', fontweight='bold', fontsize=9.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Side-by-side executive text and data visualization provide context, insight, and strategic recommendation in a single view.
* **Professional Insight**: Executive presentations succeed when visual evidence is paired with explicit next steps and expected financial return.
* **Common Mistake**: Showing a chart without stating the problem, business implication, or recommended action.
"""))

    return cells
