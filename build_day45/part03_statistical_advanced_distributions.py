"""
part03_statistical_advanced_distributions.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Sections 18 - 30: Advanced Distributions, ECDF, Ridge Stacking, Categorical Comparison, Small Multiples,
                 FacetGrid, Heatmaps & Normalization, Scatter Enhancement, Overplotting, Hexbin, Trendlines, Bubble Charts
"""

def get_cells():
    cells = []

    # Section 18: Advanced Distribution Visualization
    cells.append(('markdown', """---
## 18. ADVANCED DISTRIBUTION VISUALIZATION: THE 6-VIEW TAXONOMY

In data science, examining summary statistics (mean, standard deviation) without visualizing the underlying distribution leads to fatal modeling errors (e.g. Anscombe's Quartet, Simpson's Paradox).

We contrast **six classical distribution encodings** applied to the exact same numeric feature (`customer_age` / `profit`):

| Technique | What It Reveals | Computational Strengths | Major Limitations |
| :--- | :--- | :--- | :--- |
| **Histogram** | Absolute frequency across discrete bins | Fast, intuitive to non-technical audiences | Highly sensitive to arbitrary bin width/anchor selection |
| **Kernel Density Estimation (KDE)**| Smoothed continuous probability density | Highlights multimodal peaks and inflection points | Bandwidth choice can over-smooth or hallucinate density |
| **Empirical Cumulative Distribution Function (ECDF)** | Exact percentile value for every observation | Zero parameter tuning (no bins, no bandwidth); no data loss | Requires statistical training to interpret slopes |
| **Box Plot (Tukey)** | Median, interquartile range (IQR), and outliers | Excellent for compact multi-group visual comparison | Masks multimodality (a bimodal distribution looks identical to uniform) |
| **Violin Plot** | Combines box plot quartiles with mirror KDE | Exposes multimodality and density across groups | Complex for non-technical stakeholders; sensitive to KDE tails |
| **Strip / Swarm Plot** | Individual data points with jitter | Maximum data transparency for small datasets ($N < 500$) | Completely unusable for large data due to visual occlusion |
"""))

    cells.append(('code', """# The 6-View Distribution Taxonomy on Customer Age
age_clean = df['customer_age'].dropna()

fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(16, 9), dpi=100)

# 1. Histogram
sns.histplot(age_clean, bins=25, color='#1f77b4', ax=axes[0, 0], kde=False)
axes[0, 0].set_title("1. Histogram (25 Bins)", fontweight='bold', loc='left')
axes[0, 0].set_xlabel("Customer Age")
axes[0, 0].set_ylabel("Count")

# 2. Kernel Density Estimate (KDE)
sns.kdeplot(age_clean, color='#ff7f0e', fill=True, alpha=0.4, lw=2, ax=axes[0, 1])
axes[0, 1].set_title("2. Kernel Density Estimate (KDE)", fontweight='bold', loc='left')
axes[0, 1].set_xlabel("Customer Age")
axes[0, 1].set_ylabel("Density")

# 3. Empirical Cumulative Distribution Function (ECDF)
sns.ecdfplot(age_clean, color='#2ca02c', lw=2.5, ax=axes[0, 2])
axes[0, 2].axhline(0.5, color='gray', linestyle=':', label='Median (50th %ile)')
axes[0, 2].set_title("3. ECDF (Exact Percentiles)", fontweight='bold', loc='left')
axes[0, 2].set_xlabel("Customer Age")
axes[0, 2].set_ylabel("Cumulative Probability")
axes[0, 2].legend(loc='lower right', frameon=True)

# 4. Box Plot (Tukey 1.5*IQR)
sns.boxplot(x=age_clean, color='#9467bd', ax=axes[1, 0], width=0.4)
axes[1, 0].set_title("4. Box Plot (Quartiles & Whiskers)", fontweight='bold', loc='left')
axes[1, 0].set_xlabel("Customer Age")

# 5. Violin Plot (Density + Quartiles)
sns.violinplot(x=age_clean, color='#8c564b', inner='quartile', ax=axes[1, 1], width=0.6)
axes[1, 1].set_title("5. Violin Plot (Symmetric KDE)", fontweight='bold', loc='left')
axes[1, 1].set_xlabel("Customer Age")

# 6. Sampled Strip Plot with Jitter (N=500 for demonstration)
sample_strip = age_clean.sample(500, random_state=42)
sns.stripplot(x=sample_strip, color='#e377c2', alpha=0.6, jitter=0.25, size=4, ax=axes[1, 2])
axes[1, 2].set_title("6. Strip Plot (Sampled N=500, Jittered)", fontweight='bold', loc='left')
axes[1, 2].set_xlabel("Customer Age")

for ax in axes.flatten():
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle=':', alpha=0.5)

plt.suptitle("Comparative Distribution Architectures on Customer Demographics", fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()
"""))

    # Section 19: Distribution Comparison Across Groups
    cells.append(('markdown', """---
## 19. MULTI-GROUP DISTRIBUTION COMPARISON

When comparing continuous distributions across discrete categories (e.g. Net Profit across Regions or Customer Segments), overlaying multiple histograms creates visual chaos.

Senior practitioners use **Faceted Box Plots** or **Split Violins** paired with horizontal zero-lines to isolate loss-making tails from profitable cohorts.
"""))

    cells.append(('code', """# Multi-Group Profit Distribution Comparison
fig, ax = plt.subplots(figsize=(12, 5.5), dpi=100)

# Filter extreme outliers for clear visual comparison of core distributions
profit_core = df[df['profit'].between(-200, 400)]

sns.violinplot(
    data=profit_core, x='region', y='profit', hue='customer_segment',
    palette='Set2', split=False, cut=0, inner='quartile', ax=ax
)

ax.axhline(0, color='#d62728', linestyle='--', linewidth=1.2, label='Breakeven ($0)')
ax.set_title("Net Profit Distribution Across Regions & Customer Segments (Core Range [-$200, +$400])", fontsize=12, fontweight='bold', loc='left', pad=12)
ax.set_ylabel("Net Profit ($)", fontweight='semibold')
ax.set_xlabel("Geographic Region", fontweight='semibold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(title='Segment', frameon=True, loc='upper right')
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 20: Ridgelike Stacked Distributions
    cells.append(('markdown', """---
## 20. RIDGELIKE / VERTICALLY STACKED DISTRIBUTIONS

A **Ridgeline plot** (Joyplot) partially overlaps multiple density plots vertically, allowing rapid cross-category comparison of distribution shapes, modes, and skews.

Without requiring external unverified packages like `joypy`, we construct an elegant, publication-grade ridgelike display using standard Matplotlib and Seaborn KDE primitives.
"""))

    cells.append(('code', """# Pure Matplotlib/Seaborn Vertically Stacked Ridgeline Display
subcats = ['Laptops', 'Phones', 'Chairs', 'Tables', 'Storage', 'Binders', 'Appliances']
palette = sns.color_palette("viridis", len(subcats))

fig, axes = plt.subplots(nrows=len(subcats), ncols=1, figsize=(10, 8), sharex=True, dpi=100)

for idx, (subcat, color) in enumerate(zip(subcats, palette)):
    ax = axes[idx]
    sub_data = df[(df['sub_category'] == subcat) & (df['profit'].between(-300, 500))]['profit']
    
    # Plot KDE with shaded area
    sns.kdeplot(sub_data, ax=ax, color=color, fill=True, alpha=0.6, lw=1.5)
    ax.axvline(0, color='#333333', linestyle=':', lw=1.0)
    
    # Label each ridge directly on the left spine
    ax.text(-320, ax.get_ylim()[1] * 0.35, subcat, fontweight='bold', fontsize=9.5, color=color, ha='right', va='center')
    
    # Styling and spine pruning
    ax.set_xlim(-300, 500)
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    if idx < len(subcats) - 1:
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])
    else:
        ax.set_xlabel("Net Profit ($)", fontweight='bold', fontsize=10)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))

plt.subplots_adjust(hspace=-0.25)
plt.suptitle("Vertically Stacked Ridgeline Distributions: Profit Profiles across Product Lines", fontsize=13, fontweight='bold', y=0.95)
plt.show()
"""))

    # Section 21: Advanced Categorical Visualization
    cells.append(('markdown', """---
## 21. ADVANCED CATEGORICAL COMPARISONS & SORTING DISCIPLINE

A categorical bar chart where categories are arranged alphabetically or randomly forces the viewer to jump around to find ranks.
**Rule of Categorical Visualization**: *Always sort categories by the primary metric of interest unless an intrinsic temporal or ordinal sequence exists.*

We compare:
1. **Sorted Horizontal Bars**: Optimal when category names are long.
2. **Normalized 100% Stacked Bars**: Optimal for compositional comparison across groups.
3. **Point Plots (Means with Error Bounds)**: Optimal for testing group differences.
"""))

    cells.append(('code', """# Advanced Categorical Techniques: Sorted & Normalized Composition
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6), dpi=100)

# Panel 1: Sorted Horizontal Bars with Category Color Coding
subcat_perf = df.groupby('sub_category').agg({'sales': 'sum', 'category': 'first'}).reset_index()
subcat_perf['sales_k'] = subcat_perf['sales'] / 1e3
subcat_perf.sort_values('sales_k', ascending=True, inplace=True)

cat_color_map = {'Technology': '#1f77b4', 'Furniture': '#ff7f0e', 'Office Supplies': '#2ca02c'}
colors = [cat_color_map[c] for c in subcat_perf['category']]

axes[0].barh(subcat_perf['sub_category'], subcat_perf['sales_k'], color=colors, height=0.65)
axes[0].set_title("A. Sorted Horizontal Bars (Long Labels & Rank Clarity)", fontsize=11, fontweight='bold', loc='left')
axes[0].set_xlabel("Gross Sales ($ in Thousands)", fontweight='semibold')
axes[0].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
axes[0].grid(axis='x', linestyle=':', alpha=0.5)

# Panel 2: 100% Normalized Stacked Bar: Return Status by Customer Segment
seg_return = pd.crosstab(df['customer_segment'], df['returned'], normalize='index') * 100
seg_return.plot(kind='bar', stacked=True, color=['#2ca02c', '#d62728'], ax=axes[1], width=0.5, edgecolor='none')
axes[1].set_title("B. 100% Normalized Composition: Return Rate by Segment", fontsize=11, fontweight='bold', loc='left')
axes[1].set_ylabel("Proportion of Orders (%)", fontweight='semibold')
axes[1].set_xlabel("Customer Segment", fontweight='semibold')
axes[1].yaxis.set_major_formatter(ticker.PercentFormatter())
axes[1].legend(['Retained (Success)', 'Returned (Lost)'], loc='upper right', frameon=True)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
axes[1].tick_params(axis='x', rotation=0)

plt.suptitle("Professional Categorical Structuring & Visual Encodings", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    # Section 22 & 23: Small Multiples & FacetGrid
    cells.append(('markdown', """---
## 22. SMALL MULTIPLES & SEABORN FACETING (`FacetGrid`, `relplot`, `catplot`)

> *"Small multiples are economical in their form, but rich in their contents... They visually enforce comparisons of changes, of the differences among objects, of the scope of alternatives."* — Edward Tufte

Overplotting 12 distinct regional time-series onto a single canvas creates a tangle of lines ("spaghetti plot").
**Small multiples** partition the data across sub-panels with identical scale, allowing instant lateral visual comparison.
"""))

    cells.append(('code', """# Small Multiples via Seaborn FacetGrid: Monthly Sales by Region & Category
monthly_facet = (
    df.set_index('date')
    .groupby(['region', 'category', pd.Grouper(freq='ME')])['sales']
    .sum()
    .reset_index()
)
monthly_facet['sales_k'] = monthly_facet['sales'] / 1e3

g = sns.relplot(
    data=monthly_facet, x='date', y='sales_k',
    col='region', hue='category', kind='line',
    col_wrap=2, height=3.5, aspect=1.6,
    palette='tab10', linewidth=2.0, marker='o', markersize=3
)

g.set_axis_labels("Calendar Date", "Sales ($K)")
g.set_titles(col_template="Region: {col_name}", weight='bold')

for ax in g.axes.flatten():
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
    ax.grid(True, linestyle=':', alpha=0.5)

g.fig.suptitle("Small Multiples: Regional Sales Trajectories Across Product Categories", fontsize=14, fontweight='bold', y=1.02)
plt.show()
"""))

    # Section 24 & 25: Heatmaps and Normalization
    cells.append(('markdown', """---
## 24. ADVANCED HEATMAPS & NORMALIZATION MECHANICS

Heatmaps excel at displaying two-dimensional matrix interactions (e.g. Category $\\times$ Month Sales, or Region $\\times$ Payment Method Returns).

### The Peril of Raw Counts:
Displaying raw transaction counts creates an artificial bias: large regions (e.g. West) dominate the color scale, hiding localized operational anomalies.
**Normalized Heatmaps** (row-percentage or column-percentage) reveal the true propensity or penetration rate regardless of total group volume.
"""))

    cells.append(('code', """# Raw vs Normalized Heatmap Comparison
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 5.5), dpi=100)

# 1. Raw Return Counts by Sub-Category and Region
raw_matrix = pd.pivot_table(df[df['returned'] == 1], index='sub_category', columns='region', values='transaction_id', aggfunc='count')

sns.heatmap(raw_matrix, cmap='YlOrRd', annot=True, fmt='d', cbar_kws={'label': 'Returned Transactions'}, ax=axes[0])
axes[0].set_title("A. Raw Returned Count (Misleading: Biased by Volume)", fontsize=11, fontweight='bold', loc='left')
axes[0].set_ylabel("Sub-Category", fontweight='semibold')
axes[0].set_xlabel("Region", fontweight='semibold')

# 2. Normalized Return Rate (%) by Sub-Category and Region
total_matrix = pd.pivot_table(df, index='sub_category', columns='region', values='transaction_id', aggfunc='count')
norm_return_rate = (raw_matrix / total_matrix) * 100

sns.heatmap(norm_return_rate, cmap='coolwarm', annot=True, fmt='.1f', vmin=5, vmax=35, cbar_kws={'label': 'Return Rate (%)'}, ax=axes[1])
axes[1].set_title("B. Row-Normalized Return Rate (%) (True Anomaly Exposure)", fontsize=11, fontweight='bold', loc='left')
axes[1].set_ylabel("")
axes[1].set_xlabel("Region", fontweight='semibold')

plt.suptitle("Heatmap Engineering: Raw Volume Bias vs Normalized Intensity", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    # Section 26, 27, 28: Overplotting & Hexbin
    cells.append(('markdown', """---
## 26. THE CHALLENGE OF OVERPLOTTING & HEXBIN DENSITY ENCODING

When plotting 100,000 observations on a standard scatter plot, individual data points overlap to form an opaque, solid mass ("ink saturation").
The analyst loses all visibility into:
1. Where 95% of the data actually clusters.
2. The true joint probability density.
3. The presence of subtle multimodal sub-clusters.

### Systematic Solutions to Overplotting:
1. **Alpha Blending (Transparency)**: Useful up to $N \\approx 5,000$.
2. **Deterministic Sub-Sampling**: Useful for rapid interactive exploration.
3. **Hexagonal Binning (`plt.hexbin`)**: Divides the 2D plane into regular hexagons and colors each bin by observation count. It operates as a 2D histogram, perfectly scaling to millions of points without performance degradation.
"""))

    cells.append(('code', """# Overplotting Remediation: Scatter vs Hexbin on 100,000 Points
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6), dpi=100)

# Panel 1: Severe Overplotting (Standard Scatter on 100,000 Points)
axes[0].scatter(df['discount'], df['profit'], color='#1f77b4', alpha=0.3, s=8, edgecolors='none')
axes[0].set_title("A. Saturated Scatter Plot (100K Points: Total Occlusion)", fontsize=11, fontweight='bold', loc='left')
axes[0].set_xlabel("Discount Tier", fontweight='semibold')
axes[0].set_ylabel("Net Profit ($)", fontweight='semibold')
axes[0].axhline(0, color='red', linestyle='--', lw=1.2)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
axes[0].grid(True, linestyle=':', alpha=0.5)

# Panel 2: Hexagonal Binning (True 2D Joint Density Unveiled)
hb = axes[1].hexbin(
    df['discount'], df['profit'], gridsize=40, cmap='plasma',
    bins='log', mincnt=1
)
cb = fig.colorbar(hb, ax=axes[1], orientation='vertical')
cb.set_label('Log10(Count of Transactions)', fontweight='semibold')

axes[1].set_title("B. Hexbin 2D Density (Revealing True Concentration Hotspots)", fontsize=11, fontweight='bold', loc='left')
axes[1].set_xlabel("Discount Tier", fontweight='semibold')
axes[1].set_ylabel("Net Profit ($)", fontweight='semibold')
axes[1].axhline(0, color='white', linestyle='--', lw=1.2)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

plt.suptitle("Scale-Robust Visual Architecture: Overcoming 100k Point Overplotting", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    # Section 29: Trend Lines & Descriptive Regression
    cells.append(('markdown', """---
## 29. TREND LINES & DESCRIPTIVE NON-LINEAR REGRESSION

> *"A trend line is a descriptive summary of visual covariance, NOT mathematical proof of causality."*

Adding a trend line guides the eye along the central conditional expectation $E[Y|X]$.
We combine linear regression fits with non-linear polynomial smoothing to examine the margin collapse of high discounting.
"""))

    cells.append(('code', """# Descriptive Trend Lines: Linear vs Polynomial Fit
fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

# Sample 3,000 points for clear visual trend inspection
sample_df = df.sample(3000, random_state=42)

sns.regplot(
    data=sample_df, x='discount', y='profit',
    order=2,  # 2nd-degree polynomial curve to capture non-linear collapse
    scatter_kws={'alpha': 0.25, 'color': '#6baed6', 's': 12},
    line_kws={'color': '#cb181d', 'linewidth': 2.5, 'label': 'Polynomial Trend (Order 2)'},
    ax=ax
)

ax.axhline(0, color='#333333', linestyle=':', lw=1.2, label='Breakeven Line')
ax.set_title("Descriptive Regression Trend: The Non-Linear Impact of Discounting on Profit", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Discount Tier (0.0 = 0%, 0.5 = 50%)", fontweight='semibold')
ax.set_ylabel("Net Profit ($)", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=True, loc='lower left')
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 30: Bubble Charts
    cells.append(('markdown', """---
## 30. BUBBLE CHARTS: HIGH-DIMENSIONAL ENCODINGS & PERCEPTUAL LIMITS

A bubble chart maps four distinct data dimensions simultaneously:
1. **X-Axis**: Sales Volume (Continuous)
2. **Y-Axis**: Net Profit (Continuous)
3. **Bubble Area (Size)**: Total Quantity Ordered (Continuous)
4. **Bubble Color (Hue)**: Geographic Region (Nominal)

### Cognitive & Perceptual Warning:
The human brain is accurate at decoding **1D Position** (X/Y axis) but notoriously inaccurate at decoding **2D Area** (bubble size) and **Color Intensity**.
*Always scale bubble radius by $\\sqrt{\\text{Value}}$ so that area—not radius—is proportional to the data.*
"""))

    cells.append(('code', """# 4-Dimensional Perceptual Bubble Chart
subcat_agg = df.groupby(['sub_category', 'region']).agg({
    'sales': 'sum',
    'profit': 'sum',
    'quantity': 'sum'
}).reset_index()

fig, ax = plt.subplots(figsize=(11, 6), dpi=100)

region_palette = {'North': '#1f77b4', 'South': '#ff7f0e', 'East': '#2ca02c', 'West': '#9467bd'}

# Scale size such that Area is linearly proportional to quantity
size_scale = (subcat_agg['quantity'] / subcat_agg['quantity'].max()) * 900 + 40

scatter = ax.scatter(
    subcat_agg['sales'] / 1e3, subcat_agg['profit'] / 1e3,
    s=size_scale, c=subcat_agg['region'].map(region_palette),
    alpha=0.65, edgecolors='black', linewidth=0.8
)

ax.axhline(0, color='red', linestyle='--', lw=1)
ax.set_title("Multi-Dimensional Bubble Chart: Sub-Category Profitability by Region & Volume", fontsize=13, fontweight='bold', loc='left')
ax.set_xlabel("Total Sales ($ in Thousands)", fontweight='semibold')
ax.set_ylabel("Total Net Profit ($ in Thousands)", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)

# Custom legend for regions
for reg, col in region_palette.items():
    ax.scatter([], [], c=col, alpha=0.7, edgecolors='black', s=80, label=reg)
ax.legend(title='Region', frameon=True, loc='upper left')

plt.tight_layout()
plt.show()
"""))

    return cells
