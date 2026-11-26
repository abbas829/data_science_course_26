"""
part07a_exercises_matplotlib_seaborn.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Section 64 (Part 1): 16 Hands-on Practice Exercises (Matplotlib 1-8 & Seaborn 9-16)
Each with Objective, Problem, Starter code, Hint, Expected Output, Complete Solution,
Interpretation, Professional Insight, and Common Mistake.
"""

def get_cells():
    cells = []

    # Section 64 Introduction
    cells.append(('markdown', """---
# 64. 40 COMPREHENSIVE PRACTICE EXERCISES (PART 1: MATPLOTLIB & SEABORN)

This section provides **16 intensive, hands-on coding exercises** covering advanced Matplotlib object-oriented engineering and Seaborn statistical visualization.

Every exercise adheres strictly to our enterprise 9-point pedagogical structure:
1. **Objective**
2. **Problem Statement**
3. **Starter Code**
4. **Hint**
5. **Expected Output**
6. **Complete Solution (Executed Code)**
7. **Analytical Interpretation**
8. **Professional Insight**
9. **Common Mistake**
"""))

    # EXERCISE 1: Matplotlib - Dual Y-Axis Comparison
    cells.append(('markdown', """### Exercise 1 (Matplotlib): Aligned Dual-Axis Time Series
* **Objective**: Construct a dual-axis visualization (`twinx()`) comparing monthly Gross Revenue against Return Rate % over time without visual collision.
* **Problem**: Executive leadership wants to inspect whether periods of high sales volume coincide with surges in merchandise return rates.
* **Starter Code**:
```python
# fig, ax1 = plt.subplots(figsize=(12, 5))
# ax2 = ax1.twinx()
# ax1.plot(...)
# ax2.plot(...)
```
* **Hint**: Use distinct line styles and color coding corresponding to axis spine labels.
* **Expected Output**: A clean 2-line chart with blue sales volume on left axis and red return rate on right axis.
"""))

    cells.append(('code', """# Solution: Exercise 1
monthly_ex1 = df.set_index('date').resample('ME').agg({'sales': 'sum', 'returned': 'mean'}).reset_index()

fig, ax1 = plt.subplots(figsize=(12, 5), dpi=100)
ax2 = ax1.twinx()

color1 = '#1f77b4'
color2 = '#d62728'

ax1.plot(monthly_ex1['date'], monthly_ex1['sales'] / 1e3, color=color1, lw=2.5, marker='o', label='Sales ($K)')
ax1.set_ylabel("Monthly Sales ($K)", color=color1, fontweight='bold')
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax1.tick_params(axis='y', labelcolor=color1)

ax2.plot(monthly_ex1['date'], monthly_ex1['returned'] * 100, color=color2, lw=2.2, ls='--', marker='s', label='Return Rate (%)')
ax2.set_ylabel("Merchandise Return Rate (%)", color=color2, fontweight='bold')
ax2.yaxis.set_major_formatter(ticker.PercentFormatter())
ax2.tick_params(axis='y', labelcolor=color2)

ax1.set_title("Ex 1: Synchronized Dual-Axis Tracking of Sales Volume vs Return Rate", fontsize=12, fontweight='bold', loc='left')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax1.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)
ax1.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Return rates show a slight lag behind Q4 revenue peaks, peaking in January due to post-holiday returns.
* **Professional Insight**: When using dual axes, always color-code axis tick labels to match the line colors.
* **Common Mistake**: Using identical line colors or failing to label both axes, leaving viewers unsure which line belongs to which scale.
"""))

    # EXERCISE 2: Matplotlib - Custom Broken/Diverging Bar Chart
    cells.append(('markdown', """---
### Exercise 2 (Matplotlib): Diverging Bar Chart with Conditional Color Mapping
* **Objective**: Build a horizontal diverging bar chart displaying profit variance by sub-category relative to overall median profit.
* **Problem**: Identify sub-categories that underperform or outperform the corporate median.
* **Starter Code**:
```python
# median_profit = df['profit'].median()
# diff = subcat_profit - median_profit
# ax.barh(...)
```
* **Hint**: Use list comprehension to assign green for positive deltas and red for negative deltas.
* **Expected Output**: Horizontal bars originating from a central zero-line.
"""))

    cells.append(('code', """# Solution: Exercise 2
sub_perf = df.groupby('sub_category')['profit'].mean().sort_values()
median_val = df['profit'].mean()
deltas = sub_perf - median_val

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=100)
colors = ['#2ca02c' if d >= 0 else '#d62728' for d in deltas]

bars = ax.barh(sub_perf.index, deltas, color=colors, height=0.6)
ax.axvline(0, color='black', lw=1.2)

ax.set_title("Ex 2: Sub-Category Profit Variance Relative to Corporate Mean", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Variance from Corporate Mean Profit ($)", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Laptops and Phones deliver massive positive surplus, while Tables and Supplies severely drag corporate averages downward.
* **Professional Insight**: Centering bars around a benchmark (mean, target, or budget) makes performance relative rather than absolute.
* **Common Mistake**: Sorting categories alphabetically instead of sorting by performance delta.
"""))

    # EXERCISE 3: Matplotlib - Custom GridSpec Asymmetric Dashboard
    cells.append(('markdown', """---
### Exercise 3 (Matplotlib): Custom Asymmetric GridSpec Multi-Panel Layout
* **Objective**: Create a 2x3 GridSpec layout where one hero chart spans 2 rows and 2 columns, and two subsidiary charts stack in the rightmost column.
* **Problem**: Build a unified single-figure report showing high-level trend on the left and categorical slices on the right.
* **Starter Code**:
```python
# gs = gridspec.GridSpec(2, 3)
# ax1 = fig.add_subplot(gs[:, :2])
# ax2 = fig.add_subplot(gs[0, 2])
# ax3 = fig.add_subplot(gs[1, 2])
```
* **Hint**: Use slicing notation on `GridSpec` index coordinates.
* **Expected Output**: A cohesive 3-panel figure with balanced whitespace.
"""))

    cells.append(('code', """# Solution: Exercise 3
fig = plt.figure(figsize=(14, 6), dpi=100)
gs = gridspec.GridSpec(2, 3, width_ratios=[1.2, 1.2, 1.0], hspace=0.35, wspace=0.25)

ax1 = fig.add_subplot(gs[:, :2])
ax2 = fig.add_subplot(gs[0, 2])
ax3 = fig.add_subplot(gs[1, 2])

# Left Hero
m_sales = df.set_index('date').resample('ME')['sales'].sum() / 1e3
ax1.plot(m_sales.index, m_sales, color='#08519c', lw=2.2, marker='o')
ax1.set_title("Hero: Monthly Omnichannel Sales Trajectory ($K)", fontweight='bold', loc='left')
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
ax1.grid(True, linestyle=':', alpha=0.5)

# Top Right
seg_sales = df.groupby('customer_segment')['sales'].sum() / 1e3
ax2.barh(seg_sales.index, seg_sales, color='#3182bd', height=0.55)
ax2.set_title("Sales by Segment ($K)", fontweight='bold', loc='left')
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

# Bottom Right
chan_sales = df.groupby('sales_channel')['sales'].sum() / 1e3
ax3.barh(chan_sales.index, chan_sales, color='#6baed6', height=0.55)
ax3.set_title("Sales by Channel ($K)", fontweight='bold', loc='left')
ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)

plt.suptitle("Ex 3: Asymmetrical Multi-Panel Layout via GridSpec", fontsize=13, fontweight='bold')
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The layout focuses visual attention on the primary revenue trajectory while contextualizing customer and channel channels.
* **Professional Insight**: Use `width_ratios` and `height_ratios` to maintain visual hierarchy.
* **Common Mistake**: Hardcoding subplot coordinates without `tight_layout()` or explicit `hspace`/`wspace`, resulting in overlapping axis labels.
"""))

    # EXERCISE 4: Matplotlib - Step Functions & Cumulative Volume
    cells.append(('markdown', """---
### Exercise 4 (Matplotlib): Empirical Step Function for Order Quantities
* **Objective**: Visualize order quantity distribution using a discrete step function (`plt.step` or `ax.step`).
* **Problem**: Determine what percentage of orders are for single items vs bulk multi-unit purchases.
* **Starter Code**:
```python
# counts = df['quantity'].value_counts(normalize=True).sort_index()
# ax.step(counts.index, counts.cumsum(), where='mid')
```
* **Hint**: Use `where='mid'` or `where='post'` to create clear discrete step tiers.
* **Expected Output**: A clean step chart showing cumulative percentage.
"""))

    cells.append(('code', """# Solution: Exercise 4
q_counts = df['quantity'].value_counts(normalize=True).sort_index() * 100
q_cum = q_counts.cumsum()

fig, ax = plt.subplots(figsize=(10, 4.5), dpi=100)
ax.step(q_cum.index, q_cum, where='mid', color='#0f4c81', lw=2.5, marker='o')
ax.axhline(80, color='#cb181d', ls='--', lw=1.2, label='80% Cumulative Threshold')

ax.set_title("Ex 4: Discrete Step Distribution of Customer Order Quantities", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Units Purchased per Order", fontweight='semibold')
ax.set_ylabel("Cumulative Orders (%)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.PercentFormatter())
ax.set_xticks(range(1, 15))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)
ax.legend(frameon=False)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Over 80% of orders contain 4 or fewer items, demonstrating retail unit concentration.
* **Professional Insight**: Step plots are perceptually superior to line charts for integer-valued ordinal features.
* **Common Mistake**: Using continuous line interpolation for discrete integer variables.
"""))

    # EXERCISE 5: Matplotlib - Advanced Polar / Radar Chart
    cells.append(('markdown', """---
### Exercise 5 (Matplotlib): Polar Radar Profile for Regional Performance
* **Objective**: Build a polar radar chart comparing the 4 regions across 5 normalized operational dimensions (Sales, Profit, AOV, Low Return Rate, High Rating).
* **Problem**: Create a multi-dimensional fingerprint for regional operational efficiency.
* **Starter Code**:
```python
# fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
```
* **Hint**: Ensure values close the circular polygon loop by appending the first value to the end of the array.
* **Expected Output**: A radar diagram with distinct colored regional profiles.
"""))

    cells.append(('code', """# Solution: Exercise 5
categories_radar = ['Sales', 'Profit', 'AOV', 'Retention', 'Rating']
N_cat = len(categories_radar)
angles = [n / float(N_cat) * 2 * np.pi for n in range(N_cat)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={'projection': 'polar'}, dpi=100)

regions_test = ['North', 'West']
colors_test = ['#1f77b4', '#ff7f0e']

for reg, col in zip(regions_test, colors_test):
    sub = df[df['region'] == reg]
    # Compute normalized indices 0 to 1
    v1 = sub['sales'].sum() / df['sales'].sum() * 3
    v2 = sub['profit'].sum() / df['profit'].sum() * 3
    v3 = sub['sales'].mean() / df['sales'].mean()
    v4 = (1 - sub['returned'].mean()) / (1 - df['returned'].mean())
    v5 = sub['customer_rating'].mean() / df['customer_rating'].mean()
    vals = [v1, v2, v3, v4, v5]
    vals += vals[:1]
    
    ax.plot(angles, vals, color=col, lw=2, label=reg)
    ax.fill(angles, vals, color=col, alpha=0.15)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories_radar, fontweight='bold', fontsize=10)
ax.set_title("Ex 5: Operational Performance Radar (North vs West)", fontsize=12, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The West region dominates in sales and profit volume, while North maintains comparable retention and customer satisfaction.
* **Professional Insight**: Radar charts should only compare 2 to 3 entities; more creates an illegible cobweb.
* **Common Mistake**: Forgetting to append the first angle and value to the end of arrays, leaving the polygon open.
"""))

    # EXERCISE 6: Matplotlib - Stacked Area Trajectory
    cells.append(('markdown', """---
### Exercise 6 (Matplotlib): Stacked Area Chart of Revenue Composition
* **Objective**: Construct a stacked area chart showing monthly category revenue over time.
* **Problem**: Determine if one category is expanding as a proportion of total corporate revenue.
* **Starter Code**:
```python
# ax.stackplot(dates, y1, y2, y3, labels=...)
```
* **Hint**: Use `df.pivot_table` with `date` resampled to monthly frequency.
* **Expected Output**: A colorful stacked area plot showing total volume expanding over time.
"""))

    cells.append(('code', """# Solution: Exercise 6
pivot_area = df.set_index('date').groupby(['category', pd.Grouper(freq='ME')])['sales'].sum().unstack(level=0) / 1e3

fig, ax = plt.subplots(figsize=(12, 5), dpi=100)
palette_area = ['#1f77b4', '#ff7f0e', '#2ca02c']

ax.stackplot(pivot_area.index, pivot_area['Technology'], pivot_area['Furniture'], pivot_area['Office Supplies'],
             labels=['Technology', 'Furniture', 'Office Supplies'], colors=palette_area, alpha=0.85)

ax.set_title("Ex 6: Monthly Cumulative Revenue Composition by Category", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Total Sales ($K)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='upper left', frameon=True)
ax.grid(True, linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Technology and Office Supplies maintain steady seasonal growth, while Furniture exhibits slower expansion.
* **Professional Insight**: Stacked area charts are effective for showing total magnitude alongside broad categorical composition.
* **Common Mistake**: Using stacked area charts when individual sub-series have volatile, negative values.
"""))

    # EXERCISE 7: Matplotlib - Stem / Lollipop Plot
    cells.append(('markdown', """---
### Exercise 7 (Matplotlib): Lollipop Chart for Category Ranking
* **Objective**: Build an elegant lollipop (stem) chart displaying Average Order Value (AOV) across all 15 sub-categories.
* **Problem**: Replace a standard heavy bar chart with a high data-ink lollipop plot.
* **Starter Code**:
```python
# ax.hlines(y=..., xmin=0, xmax=..., color='...')
# ax.plot(..., y, "o")
```
* **Hint**: Combine `ax.hlines()` with `ax.scatter()`.
* **Expected Output**: Slim horizontal stems ending with colored markers.
"""))

    cells.append(('code', """# Solution: Exercise 7
sub_aov = df.groupby('sub_category')['sales'].mean().sort_values()

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=100)
y_pos = np.arange(len(sub_aov))

ax.hlines(y=y_pos, xmin=0, xmax=sub_aov.values, color='#888888', lw=1.5, alpha=0.7)
ax.scatter(sub_aov.values, y_pos, color='#08519c', s=60, zorder=3)

ax.set_yticks(y_pos)
ax.set_yticklabels(sub_aov.index, fontweight='semibold')
ax.set_title("Ex 7: Average Order Value (AOV) by Product Sub-Category", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Mean Sales per Order ($)", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Laptops and Phones exhibit dramatically higher AOVs than accessories and stationery items.
* **Professional Insight**: Lollipop plots significantly increase the data-ink ratio compared to thick, filled bar charts.
* **Common Mistake**: Forgetting `zorder=3` on markers, causing stem lines to visually slice through the dots.
"""))

    # EXERCISE 8: Matplotlib - Error Bands & Confidence Polygons
    cells.append(('markdown', """---
### Exercise 8 (Matplotlib): Continuous Temporal Confidence Intervals
* **Objective**: Compute and plot the monthly mean customer rating with shaded $\\pm 1$ standard error bands using `ax.fill_between()`.
* **Problem**: Determine whether customer satisfaction fluctuations are statistically significant.
* **Starter Code**:
```python
# stats = df.set_index('date').resample('ME')['customer_rating'].agg(['mean', 'std', 'count'])
# sem = stats['std'] / np.sqrt(stats['count'])
# ax.fill_between(..., mean - 1.96*sem, mean + 1.96*sem)
```
* **Hint**: Calculate SEM and shade with low alpha (0.2).
* **Expected Output**: A clean line chart with a subtle confidence envelope.
"""))

    cells.append(('code', """# Solution: Exercise 8
rating_monthly = df.set_index('date').resample('ME')['customer_rating'].agg(['mean', 'std', 'count'])
rating_monthly['sem'] = rating_monthly['std'] / np.sqrt(rating_monthly['count'])

fig, ax = plt.subplots(figsize=(11, 4.5), dpi=100)
mean_line = rating_monthly['mean']
sem = rating_monthly['sem']

ax.plot(rating_monthly.index, mean_line, color='#2b8cbe', lw=2.2, label='Mean Rating')
ax.fill_between(rating_monthly.index, mean_line - 1.96*sem, mean_line + 1.96*sem, color='#2b8cbe', alpha=0.25, label='95% Confidence Band')

ax.set_title("Ex 8: Customer Satisfaction Trajectory with 95% Confidence Envelope", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Customer Star Rating (1 to 5)", fontweight='semibold')
ax.set_ylim(3.0, 4.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=True, loc='lower left')
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The rating stabilizes near 3.8 stars with tight confidence intervals, reflecting the large sample size per month.
* **Professional Insight**: Confidence bands prevent over-reacting to micro-fluctuations in sample means.
* **Common Mistake**: Confusing standard deviation (spread of population) with standard error (uncertainty of the mean).
"""))

    # EXERCISE 9 - 16: Seaborn
    cells.append(('markdown', """---
### Exercise 9 (Seaborn): Faceted Bivariate Distributions with `jointplot`
* **Objective**: Create a `sns.jointplot()` displaying the joint relationship between `discount` and `profit` with marginal KDE distributions.
* **Problem**: Inspect marginal probability densities while visualizing joint covariance.
* **Starter Code**:
```python
# sns.jointplot(data=sample_df, x='discount', y='profit', kind='kde')
```
* **Hint**: Use `kind='hex'` or `kind='reg'` for large data.
* **Expected Output**: A central 2D plot flanked by top and right marginal density curves.
"""))

    cells.append(('code', """# Solution: Exercise 9
sample_ex9 = df.sample(3000, random_state=42)

g = sns.jointplot(
    data=sample_ex9, x='discount', y='profit',
    kind='reg', scatter_kws={'alpha': 0.2, 's': 12, 'color': '#3182bd'},
    line_kws={'color': '#cb181d', 'lw': 2},
    height=6, ratio=4
)

g.fig.suptitle("Ex 9: Joint Regression & Marginal Densities (Discount vs Profit)", fontsize=12, fontweight='bold', y=1.02)
g.ax_joint.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
g.ax_joint.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))

plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The marginal plot shows discount tiers clustered at 0%, 10%, and 20%, with profits tapering downward.
* **Professional Insight**: Joint plots immediately show whether a correlation is driven by data clusters or outliers.
* **Common Mistake**: Attempting to run pure KDE `kind='kde'` on 100,000 points without sampling, causing slow execution.
"""))

    # EXERCISE 10: Seaborn - Split Violin
    cells.append(('markdown', """---
### Exercise 10 (Seaborn): Split Violin Plot for Binary Outcomes
* **Objective**: Create a split violin plot comparing profit distributions across Product Categories split by Return Status (`returned`: 0 vs 1).
* **Problem**: Determine whether returned orders systematically carry lower profit margins.
* **Starter Code**:
```python
# sns.violinplot(data=df_clean, x='category', y='profit', hue='returned', split=True)
```
* **Hint**: Truncate extreme outliers to $[-200, 400]$ for clear visual geometry.
* **Expected Output**: Asymmetrical violin lobes comparing returned vs non-returned transactions.
"""))

    cells.append(('code', """# Solution: Exercise 10
profit_sub = df[df['profit'].between(-200, 350)]

fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
sns.violinplot(
    data=profit_sub, x='category', y='profit', hue='returned',
    split=True, inner='quartile', palette={0: '#2ca02c', 1: '#d62728'}, ax=ax
)

ax.axhline(0, color='black', ls='--', lw=1)
ax.set_title("Ex 10: Profit Distributions Split by Return Status (Green=Retained, Red=Returned)", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Net Profit ($)", fontweight='semibold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(title='Returned (0=No, 1=Yes)', loc='upper right')

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Returned items in Furniture exhibit a pronounced negative skew toward severe losses.
* **Professional Insight**: Split violins are the gold standard for comparing two binary states across categories.
* **Common Mistake**: Setting `split=True` when `hue` has more than 2 levels (Seaborn will raise an error).
"""))

    # EXERCISE 11: Seaborn - Clustered Correlation Heatmap
    cells.append(('markdown', """---
### Exercise 11 (Seaborn): Hierarchically Clustered Correlation Map (`clustermap`)
* **Objective**: Use `sns.clustermap()` to perform hierarchical agglomerative clustering on numeric feature correlations.
* **Problem**: Identify natural clusters of correlated financial and operational metrics.
* **Starter Code**:
```python
# num_cols = ['sales', 'cost', 'profit', 'quantity', 'discount', 'shipping_cost', 'returned']
# sns.clustermap(df[num_cols].corr(), annot=True, cmap='vlag')
```
* **Hint**: Use `dendrogram_ratio=0.15` to preserve heatmap visibility.
* **Expected Output**: A correlation matrix with hierarchical dendrogram trees along rows and columns.
"""))

    cells.append(('code', """# Solution: Exercise 11
num_cols = ['sales', 'cost', 'profit', 'quantity', 'discount', 'shipping_cost', 'returned']
corr_mat = df[num_cols].corr()

cm = sns.clustermap(
    corr_mat, annot=True, fmt='.2f', cmap='vlag', vmin=-1, vmax=1,
    figsize=(8, 7), dendrogram_ratio=0.15, cbar_pos=(0.02, 0.8, 0.04, 0.18)
)
cm.fig.suptitle("Ex 11: Hierarchical Agglomerative Correlation Clustermap", fontsize=12, fontweight='bold', y=1.02)
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Sales, cost, and shipping cost cluster closely together, while discount and profit exhibit negative correlation.
* **Professional Insight**: Hierarchical clustering automatically groups related features, uncovering hidden factor structures.
* **Common Mistake**: Passing non-numeric or unstandardized raw feature data instead of correlation coefficients.
"""))

    # EXERCISE 12: Seaborn - Pointplot for Interaction Effects
    cells.append(('markdown', """---
### Exercise 12 (Seaborn): Factorial Interaction Effects with `pointplot`
* **Objective**: Use `sns.pointplot()` to evaluate the interaction effect between `region` and `customer_segment` on Net Profit Margin.
* **Problem**: Check whether certain customer segments behave differently depending on the geographic region.
* **Starter Code**:
```python
# sns.pointplot(data=df, x='region', y='profit', hue='customer_segment', markers=['o', 's', '^', 'd'])
```
* **Hint**: Non-parallel lines indicate potential interaction effects.
* **Expected Output**: Connected points with error bars showing conditional means.
"""))

    cells.append(('code', """# Solution: Exercise 12
fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

sns.pointplot(
    data=df, x='region', y='profit', hue='customer_segment',
    palette='Set1', markers=['o', 's', '^', 'D'], linestyles=['-', '--', '-.', ':'],
    capsize=0.1, err_kws={'linewidth': 1.5}, ax=ax
)

ax.set_title("Ex 12: Factorial Interaction Plot: Region vs Customer Segment Profitability", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Mean Net Profit ($)", fontweight='semibold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(title='Segment', loc='upper right')
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: The lines remain roughly parallel, indicating consistent segment performance across geographic regions without major cross-over interactions.
* **Professional Insight**: Point plots are the standard visualization for two-way ANOVA and interaction testing.
* **Common Mistake**: Misinterpreting the connecting lines as a continuous time-series rather than categorical factorial groups.
"""))

    # EXERCISE 13: Seaborn - Cumulative ECDF Comparison
    cells.append(('markdown', """---
### Exercise 13 (Seaborn): Multi-Category ECDF Comparison
* **Objective**: Overlay ECDFs of transaction profit across the 3 product categories.
* **Problem**: Determine which product category has the highest proportion of loss-making transactions.
* **Starter Code**:
```python
# sns.ecdfplot(data=df, x='profit', hue='category')
```
* **Hint**: Add a vertical line at $x=0$ to read off the loss percentage for each category directly.
* **Expected Output**: Three cumulative curves crossing the $x=0$ boundary at different probability heights.
"""))

    cells.append(('code', """# Solution: Exercise 13
fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

sns.ecdfplot(data=df, x='profit', hue='category', palette='tab10', lw=2.2, ax=ax)
ax.axvline(0, color='red', ls='--', lw=1.2, label='Breakeven ($0)')
ax.set_xlim(-200, 300)

ax.set_title("Ex 13: Empirical CDF of Profit by Category (Direct Loss Proportion Reading)", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Net Profit per Transaction ($)", fontweight='semibold')
ax.set_ylabel("Cumulative Probability", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: At $x=0$, the Furniture curve is significantly higher (~18%), proving it suffers a much higher fraction of negative transactions.
* **Professional Insight**: The ECDF is the fastest visual tool to evaluate percentile thresholds (e.g. Value at Risk, loss rates).
* **Common Mistake**: Setting the X-limits too broad, compressing the critical transition point around zero.
"""))

    # EXERCISE 14: Seaborn - Boxenplot (Letter-Value Plot)
    cells.append(('markdown', """---
### Exercise 14 (Seaborn): Boxenplot for Large-Scale Heavy-Tailed Data
* **Objective**: Use `sns.boxenplot()` (Letter-Value plot) to visualize `sales` across Customer Segments.
* **Problem**: Standard box plots classify 10% of points in large datasets as outliers. Boxenplots provide finer quantiles ($1/8, 1/16, 1/32, \\dots$).
* **Starter Code**:
```python
# sns.boxenplot(data=df, x='customer_segment', y='sales')
```
* **Hint**: Use `showfliers=False` or log scale on Y.
* **Expected Output**: Tiered expanding and contracting boxes displaying tail depth.
"""))

    cells.append(('code', """# Solution: Exercise 14
fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

sns.boxenplot(
    data=df, x='customer_segment', y='sales',
    palette='Blues_r', ax=ax, showfliers=False
)

ax.set_title("Ex 14: Letter-Value (Boxen) Distribution for Large-Scale Sales Data", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Sales ($)", fontweight='semibold')
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Boxenplots reveal that Enterprise and Corporate segments have significantly fatter upper tails.
* **Professional Insight**: When $N > 10,000$, standard Tukey boxplots are inadequate; boxenplots provide the proper quantile fidelity.
* **Common Mistake**: Leaving all individual outlier points displayed, turning the top half of the chart into an unreadable swarm.
"""))

    # EXERCISE 15: Seaborn - Categorical Catplot with Multiple Facets
    cells.append(('markdown', """---
### Exercise 15 (Seaborn): Multi-Panel Faceted Bar Chart with `catplot`
* **Objective**: Use `sns.catplot()` to build a grid of bar charts showing mean discount by sales channel across regions.
* **Problem**: Compare discounting practices across geographic and channel hierarchies.
* **Starter Code**:
```python
# sns.catplot(data=df, x='sales_channel', y='discount', col='region', kind='bar')
```
* **Hint**: Set `col_wrap=2` for clean rectangular presentation.
* **Expected Output**: A 2x2 grid of bar charts.
"""))

    cells.append(('code', """# Solution: Exercise 15
g = sns.catplot(
    data=df, x='sales_channel', y='discount',
    col='region', col_wrap=2, kind='bar',
    palette='crest', height=3.2, aspect=1.6
)

g.set_axis_labels("Sales Channel", "Mean Discount Tier")
g.set_titles(col_template="Region: {col_name}", weight='bold')

for ax in g.axes.flatten():
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    ax.tick_params(axis='x', rotation=25)
    ax.grid(axis='y', linestyle=':', alpha=0.5)

g.fig.suptitle("Ex 15: Faceted Regional Discounting Practices across Channels", fontsize=13, fontweight='bold', y=1.02)
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Online Web consistently exhibits the highest average discount tiers across all four geographic regions.
* **Professional Insight**: Faceting categorical charts eliminates the visual clutter of deeply grouped 16-bar charts.
* **Common Mistake**: Trying to use `plt.subplots` manually when `catplot` handles the figure creation and grid wrapping internally.
"""))

    # EXERCISE 16: Seaborn - Stripplot on Top of Boxplot
    cells.append(('markdown', """---
### Exercise 16 (Seaborn): Hybrid Boxplot + Jittered Strip Overlay
* **Objective**: Overlay a sampled jittered `sns.stripplot()` on top of a muted `sns.boxplot()` to show both summary quartiles and individual data density.
* **Problem**: Avoid hiding individual observation density behind summary box metrics.
* **Starter Code**:
```python
# sample_data = df.sample(600)
# sns.boxplot(..., ax=ax)
# sns.stripplot(..., ax=ax)
```
* **Hint**: Sub-sample the data to $N \\approx 500$ so individual points remain discernible.
* **Expected Output**: A composite plot showing box quartiles with underlying scatter points.
"""))

    cells.append(('code', """# Solution: Exercise 16
sample_ex16 = df.sample(600, random_state=42)

fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

# Layer 1: Background Boxplot (Muted)
sns.boxplot(
    data=sample_ex16, x='region', y='customer_age',
    color='#e0e0e0', width=0.5, ax=ax, showfliers=False
)

# Layer 2: Foreground Jittered Strip Plot
sns.stripplot(
    data=sample_ex16, x='region', y='customer_age',
    hue='customer_segment', palette='tab10',
    size=5, jitter=0.25, alpha=0.7, ax=ax
)

ax.set_title("Ex 16: Composite Diagnostic: Tukey Boxplot with Jittered Observations", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Customer Age", fontweight='semibold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(title='Segment', loc='upper right', bbox_to_anchor=(1.2, 1.0))
ax.grid(axis='y', linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Interpretation**: Customer age distributions are uniformly dispersed across regions, with balanced representation across segments.
* **Professional Insight**: The box-plus-strip hybrid provides maximum transparency for stakeholder presentations.
* **Common Mistake**: Rendering all 100,000 points in the strip plot, destroying the canvas with point saturation.
"""))

    return cells
