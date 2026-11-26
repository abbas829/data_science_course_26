"""
part08a_challenges_and_debugging.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Sections 65 - 68: 20 Chart-Selection Challenges, 15 Visualization Debugging Labs,
                 10 Data Storytelling Challenges, 10 Executive Dashboard Strategy Scenarios
"""

def get_cells():
    cells = []

    # Section 65: 20 Chart-Selection Challenges
    cells.append(('markdown', """---
# 65. 20 PROFESSIONAL CHART-SELECTION CHALLENGES

In enterprise data science, chart selection is governed by visual cognitive perception:

```text
Visual Encoding Accuracy Hierarchy (Cleveland & McGill):
Position along a common scale > Position along non-aligned scales > Length > Direction/Slope > Angle > Area > Volume > Color Saturation/Hue
```

Below are **20 real-world analytical scenarios**. For each challenge, analyze the question and review the recommended visual encoding, alternatives, and perceptual trade-offs.

---

### Challenge 1: Evaluating Skewness and Tail Risks in Transaction Values
* **Analytical Question**: Is the revenue distribution heavily right-skewed, and what is the exact 99th percentile value?
* **Context**: Financial transaction monitoring across 100,000 records.
* **Recommended Chart**: **ECDF (Empirical Cumulative Distribution Function)** paired with a **Log-Scale Histogram**.
* **Viable Alternatives**: Boxenplot (Letter-Value plot) or Violin plot with log transform.
* **Justification**: An ECDF preserves every single observation without binning artifacts and allows direct reading of any percentile (e.g. 0.99) on the Y-axis.
* **Limitations**: Non-technical stakeholders often struggle to interpret cumulative probability curves without an explanatory orientation.

---

### Challenge 2: Detecting High-Volume 2D Scatter Clusters without Overplotting
* **Analytical Question**: Where does the dense mass of 100,000 transactions lie in the 2D space of Discount Tier vs. Net Profit?
* **Context**: Identifying margin collapse thresholds across massive point clouds.
* **Recommended Chart**: **Hexagonal Binning (`plt.hexbin`)** with logarithmic color scaling.
* **Viable Alternatives**: 2D KDE contour map, 2D rectangular heatmap, or alpha-blended sub-sample ($N=3,000$).
* **Justification**: Standard scatter plots saturate into an uninformative opaque mass. Hexbin computes a 2D histogram that accurately reflects local density.
* **Limitations**: Hexbins do not show individual discrete outlier points along the remote boundaries unless mincnt=1 is configured.

---

### Challenge 3: Tracking Year-over-Year Shift Across 15 Product Lines
* **Analytical Question**: How did revenue for each of our 15 sub-categories change from 2024 to 2025?
* **Context**: Annual executive portfolio review.
* **Recommended Chart**: **Horizontal Dumbbell (DNA) Plot**.
* **Viable Alternatives**: Slope chart (if lines don't tangle) or horizontal paired grouped bars.
* **Justification**: A dumbbell plot minimizes ink while emphasizing the delta (length of the connecting bar) and current rank.
* **Limitations**: Does not reveal the monthly volatility occurring within each annual interval.

---

### Challenge 4: Visualizing Customer Cohort Retention Over 12 Operational Months
* **Analytical Question**: Do customers acquired during holiday promotional months exhibit lower repeat retention than organic cohorts?
* **Context**: Customer lifecycle and churn analysis.
* **Recommended Chart**: **Cohort Retention Matrix Heatmap** (Rows = Acquisition Cohort, Columns = Months Since Inception).
* **Viable Alternatives**: Faceted line charts of retention decay curves.
* **Justification**: The 2D matrix structure allows simultaneous reading of horizontal cohort decay, vertical calendar shocks, and diagonal tenure effects.
* **Limitations**: Color perception is imprecise; values must be printed directly within each matrix cell.

---

### Challenge 5: P&L Margin Walkdown from Gross Revenue to Net Operating Income
* **Analytical Question**: How do COGS, promotional discounts, logistics freight, and administrative overhead chip away at top-line revenue?
* **Context**: C-Suite board meeting on corporate profitability.
* **Recommended Chart**: **Waterfall P&L Bridge Chart**.
* **Viable Alternatives**: Sankey diagram or multi-layer stacked bar chart.
* **Justification**: Floating waterfall bars illustrate the sequential erosive impact of cost centers on the margin.
* **Limitations**: Unsuited for cyclical or branching flows; strictly models linear sequential accounting walks.

---

### Challenge 6: Pareto 80/20 Revenue Contribution Concentration
* **Analytical Question**: Does the top 20% of our product catalog account for 80% of total commercial revenue?
* **Context**: SKU rationalization and inventory warehouse planning.
* **Recommended Chart**: **Pareto Chart** (Descending sorted bar chart with dual-axis cumulative percentage curve).
* **Viable Alternatives**: Lorenz curve or Treemap.
* **Justification**: Directly displays individual SKU revenue while simultaneously tracking cumulative portfolio contribution against the 80% reference line.
* **Limitations**: Dual Y-axes require clear visual distinction to avoid confusing bar heights with cumulative percentages.

---

### Challenge 7: Multi-Stage E-Commerce Fulfillment & Conversion Drop-Off
* **Analytical Question**: At which stage of the customer lifecycle (Platform Visit $\\rightarrow$ Product Page $\\rightarrow$ Cart $\\rightarrow$ Checkout $\\rightarrow$ Retention) is drop-off most severe?
* **Context**: Omnichannel digital checkout optimization.
* **Recommended Chart**: **Vertical or Horizontal Conversion Funnel Chart** with stage-to-stage percentage annotations.
* **Viable Alternatives**: Sankey diagram or step-down bar chart.
* **Justification**: Emphasizes stage-to-stage drop-off rates and highlights the primary conversion bottleneck.
* **Limitations**: Implies a strictly linear sequence, ignoring users who browse multiple times before purchasing.

---

### Challenge 8: Identifying Weekly and Hourly Operational Retail Velocity
* **Analytical Question**: Which days of the week and weeks of the year experience peak transaction intensity?
* **Context**: Supply chain warehouse staffing and customer support scheduling.
* **Recommended Chart**: **Calendar Heatmap** (Y-axis = Day of Week, X-axis = Week Number of Year).
* **Viable Alternatives**: Faceted weekly line charts or radial clock charts.
* **Justification**: Displays 365 days of operational intensity in a compact, recognizable calendar layout.
* **Limitations**: Cannot display multiple continuous metrics simultaneously (limited to a single metric like sales or volume).

---

### Challenge 9: Comparing Regional Distributions with Heavy Multimodality
* **Analytical Question**: Does customer transaction size in the West region exhibit multiple distinct modal tiers compared to the South?
* **Context**: Regional pricing strategy audit.
* **Recommended Chart**: **Vertically Stacked Ridgeline Plot** (Partially overlapping KDE curves with a shared X-axis).
* **Viable Alternatives**: Multi-panel faceted histograms or violin plots.
* **Justification**: Stacked KDEs show modal peaks across groups without the occluding overlap of grouped boxplots.
* **Limitations**: Kernel bandwidth smoothing can mask sharp discrete price points if set too high.

---

### Challenge 10: Multi-Dimensional Strategic Portfolio Classification
* **Analytical Question**: How do our 15 sub-categories map onto a 2x2 growth-share grid (Sales Volume vs. Net Profit Margin)?
* **Context**: Corporate resource allocation and SKU divestment strategy.
* **Recommended Chart**: **BCG-Style 4-Quadrant Bubble Chart** (Quadrant boundaries anchored at medians).
* **Viable Alternatives**: Grouped tabular scorecards or parallel coordinate plots.
* **Justification**: Instantly classifies products into actionable strategic categories: Stars, Cash Cows, Volume Drivers, and Profit Drains.
* **Limitations**: Area encoding (bubble size) has low perceptual precision; precise numbers must be accessible via tooltips or labels.

---

### Challenge 11: Real-Time Executive KPI Telemetry Monitoring
* **Analytical Question**: What are our 5 core operational metrics right now, and how do they compare to the prior month?
* **Context**: CEO daily morning dashboard.
* **Recommended Chart**: **KPI Summary Headline Cards with Period-over-Period Delta Indicators**.
* **Viable Alternatives**: Bullet graphs or sparkline trend widgets.
* **Justification**: Delivers rapid, low-friction situational awareness without requiring chart decoding.
* **Limitations**: Lacks historical context beyond the immediate comparison window unless paired with sparklines.

---

### Challenge 12: Inspecting Three-Variable Compositional Splits Across Markets
* **Analytical Question**: What is the proportional balance among Technology, Furniture, and Office Supplies in each regional hub?
* **Context**: Store merchandising layout and category allocation.
* **Recommended Chart**: **Ternary Plot** (Barycentric coordinate system summing to 100%).
* **Viable Alternatives**: 100% normalized stacked bar chart.
* **Justification**: Reveals clustering in three-part compositional space that stacked bars can obscure.
* **Limitations**: Requires specialized training to read non-orthogonal triangular axes.

---

### Challenge 13: Tracing Multi-Stage Customer Order Journeys
* **Analytical Question**: How does order volume flow from Customer Segment through Sales Channel to final Return Status?
* **Context**: Channel partner performance and return logistics.
* **Recommended Chart**: **Interactive Sankey Flow Diagram**.
* **Viable Alternatives**: Alluvial diagram or nested multi-level sunburst.
* **Justification**: Visualizes complex, branching many-to-many flows with bandwidth proportional to transaction volume.
* **Limitations**: Dense flows with many crossing links can degrade into visual chaos ("spaghetti ribbons").

---

### Challenge 14: Comparing Pre- vs Post-Intervention Policy Trajectories
* **Analytical Question**: Did enacting a discount cap on January 1, 2025 reverse the quarterly profit margin decline?
* **Context**: Board presentation on pricing governance.
* **Recommended Chart**: **Interrupted Time-Series Chart** with a vertical intervention marker and segmented regression trendlines.
* **Viable Alternatives**: Difference-in-Differences (DiD) paired parallel line chart.
* **Justification**: Explicitly visualizes the discontinuity in both intercept and slope following the policy intervention.
* **Limitations**: Does not prove causality on its own without controlling for exogenous confounding factors.

---

### Challenge 15: Evaluating Statistical Uncertainty Across Segment Means
* **Analytical Question**: Are Corporate order values statistically significantly higher than Home Office, or is the observed difference sampling noise?
* **Context**: Enterprise pricing tier justification.
* **Recommended Chart**: **Point Estimate Plot with 95% Bootstrap Confidence Intervals**.
* **Viable Alternatives**: Tukey-Kramer HSD multiple comparison interval plot.
* **Justification**: Shows both the point estimate and the margin of error, preventing false precision.
* **Limitations**: Non-statisticians often confuse confidence intervals with standard deviation (data spread).

---

### Challenge 16: Exploring Hierarchical Product Catalog Revenue and Margin
* **Analytical Question**: Which sub-categories and individual product tiers dominate sales, and are they profitable?
* **Context**: Merchandising category review.
* **Recommended Chart**: **Interactive Hierarchical Treemap** (Size = Sales, Color = Net Margin %).
* **Viable Alternatives**: Radial Sunburst chart or collapsible dendrogram.
* **Justification**: Space-filling rectangular layout provides high information density across multiple hierarchy levels.
* **Limitations**: Deeply nested hierarchies with hundreds of small nodes become unreadable without interactive zoom.

---

### Challenge 17: Multi-Line Time Series with 8 Competing Series
* **Analytical Question**: How did sales across all 8 major regional hubs evolve over the last 24 months?
* **Context**: Regional operations review.
* **Recommended Chart**: **Small Multiples Grid** (2x4 array of synchronized single-line charts with shared Y-scale).
* **Viable Alternatives**: Spaghetti plot with a spotlight focus on the leader and others grayed out.
* **Justification**: Separates overlapping lines into clean, comparable sub-panels, eliminating the spaghetti plot problem.
* **Limitations**: Consumes more canvas real estate than a single overlay plot.

---

### Challenge 18: Assessing Multivariate Correlation Structure
* **Analytical Question**: Which operational variables (Sales, Cost, Profit, Quantity, Discount, Shipping, Age, Rating) move together?
* **Context**: Pre-modeling feature selection and collinearity audit.
* **Recommended Chart**: **Hierarchically Clustered Correlation Heatmap (`clustermap`)** with dendrogram trees.
* **Viable Alternatives**: Pairwise scatter plot matrix (SPLOM) or network graph.
* **Justification**: Dendrogram reordering groups collinear features together, exposing latent factor blocks.
* **Limitations**: Pearson correlation captures only linear relationships; non-linear associations may appear near zero.

---

### Challenge 19: Spotlighting One Category Against Corporate Context
* **Analytical Question**: How does the newly launched "Appliances" sub-category compare to the historical baseline of all other products?
* **Context**: Product launch review.
* **Recommended Chart**: **Spotlight Chart** (Target line rendered in bold brand color; all other 14 lines rendered in muted, thin gray).
* **Viable Alternatives**: Small multiples with a highlighted panel.
* **Justification**: Focuses 100% of cognitive attention on the target product while preserving the historical benchmark context.
* **Limitations**: Stakeholders cannot easily identify individual background lines.

---

### Challenge 20: Communicating Budget Variance Across Departments
* **Analytical Question**: Which departments exceeded their operational spending budget, and by what dollar and percentage amount?
* **Context**: CFO quarterly budget review.
* **Recommended Chart**: **Bullet Graph** (Target line, performance bar, and qualitative background performance bands).
* **Viable Alternatives**: Horizontal diverging bar chart or waterfall variance bridge.
* **Justification**: Encodes actual performance, target threshold, and qualitative rating in a fraction of the space of traditional gauges.
* **Limitations**: Requires stakeholder familiarity with Stephen Few's bullet graph anatomy.
"""))

    # Section 66: 15 Visualization Debugging Labs
    cells.append(('markdown', """---
# 66. 15 VISUALIZATION DEBUGGING LABS

Senior visualization engineers must identify four distinct classes of visualization errors:
1. **Coding Error**: Syntax bugs, dimension mismatches, incorrect API usage.
2. **Analytical Error**: Aggregating rates improperly, misleading denominators, wrong scale choices.
3. **Visualization Error**: Overplotting, un-anchored bar axes, rainbow color abuse, chart junk.
4. **Communication Error**: Missing units, uninformative titles, split-attention legend reliance.

Below are **15 debugging challenges** with problem diagnosis and corrected solutions.
"""))

    # Debugging 1: The Broken Pie Chart
    cells.append(('code', """# Debugging Lab 1: The Broken Overcrowded Pie Chart
# POOR CODE:
# plt.pie(df.groupby('sub_category')['sales'].sum(), labels=df['sub_category'].unique())

# --- ERROR AUDIT ---
# 1. Coding Bug: labels=df['sub_category'].unique() does not match the groupby sorted order!
# 2. Vis Bug: 15-slice pie chart is unreadable; angle comparisons fail.
# 3. Comm Bug: No dollar values or percentage formatting.

# --- CORRECTED PRODUCTION SOLUTION ---
subcat_sales_clean = df.groupby('sub_category')['sales'].sum().sort_values(ascending=True) / 1e3

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=100)
bars = ax.barh(subcat_sales_clean.index, subcat_sales_clean, color='#1f77b4', height=0.6)

ax.set_title("Lab 1 (Fixed): Sub-Category Gross Sales ($K) Ranked Descending", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Sales ($ in Thousands)", fontweight='semibold')
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle=':', alpha=0.5)

for bar in bars:
    w = bar.get_width()
    ax.text(w + 10, bar.get_y() + bar.get_height()/2, f"${w:,.1f}K", va='center', fontsize=9)

plt.tight_layout()
plt.show()
"""))

    # Debugging 2: Truncated Axis Lie Factor
    cells.append(('code', """# Debugging Lab 2: The Truncated Axis Distortion
# POOR CODE:
# plt.bar(['A', 'B'], [500, 510]); plt.ylim(495, 515)

# --- ERROR AUDIT ---
# 1. Vis Bug: Bar chart Y-axis truncated at 495, exaggerating a 2% difference into a 300% visual discrepancy.
# 2. Analytical Bug: Violates proportional area encoding.

# --- CORRECTED PRODUCTION SOLUTION ---
fig, ax = plt.subplots(figsize=(7, 4), dpi=100)
cats = ['Channel A', 'Channel B']
vals = [500.0, 510.0]

bars = ax.bar(cats, vals, color=['#3182bd', '#41b6c4'], width=0.45)
ax.set_ylim(0, 600)  # Always anchor bar charts to zero!
ax.set_ylabel("Order Throughput (Units)", fontweight='semibold')
ax.set_title("Lab 2 (Fixed): Zero-Anchored Honest Visual Encoding (2% Actual Variance)", fontsize=11, fontweight='bold', loc='left')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 15, f"{h:,.0f}", ha='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.show()
"""))

    # Debugging 3: 100k Point Overplotting
    cells.append(('code', """# Debugging Lab 3: Severe Overplotting on Large Datasets
# POOR CODE:
# plt.scatter(df['discount'], df['profit'])

# --- ERROR AUDIT ---
# 1. Vis Bug: 100,000 opaque points overlap into a black blob, hiding data density.

# --- CORRECTED PRODUCTION SOLUTION ---
fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
hb = ax.hexbin(df['discount'], df['profit'], gridsize=35, cmap='viridis', bins='log', mincnt=1)
cb = fig.colorbar(hb, ax=ax)
cb.set_label("Log10(Transaction Count)", fontweight='semibold')

ax.axhline(0, color='red', ls='--', lw=1.2)
ax.set_title("Lab 3 (Fixed): Hexbin Density Encoding for 100,000 Observations", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Discount Tier", fontweight='semibold')
ax.set_ylabel("Net Profit ($)", fontweight='semibold')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
"""))

    # Debugging 4: Rainbow Color Palette
    cells.append(('code', """# Debugging Lab 4: Rainbow Jet Palette & CVD Accessibility
# POOR CODE:
# plt.scatter(df['sales'], df['profit'], c=df['discount'], cmap='jet')

# --- ERROR AUDIT ---
# 1. Vis Bug: 'jet' colormap creates false perceptual thresholds and is unreadable for colorblind viewers.

# --- CORRECTED PRODUCTION SOLUTION ---
sample_lab4 = df.sample(1500, random_state=42)
fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

sc = ax.scatter(sample_lab4['sales'], sample_lab4['profit'], c=sample_lab4['discount'], cmap='cividis', alpha=0.7, s=20)
cb = fig.colorbar(sc, ax=ax)
cb.set_label("Promotional Discount", fontweight='semibold')

ax.axhline(0, color='red', ls=':', lw=1)
ax.set_title("Lab 4 (Fixed): Perceptually Uniform & CVD-Safe Colormap ('cividis')", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Gross Sales ($)", fontweight='semibold')
ax.set_ylabel("Net Profit ($)", fontweight='semibold')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
"""))

    # Debugging 5: Dual Axis Scale Conflict
    cells.append(('code', """# Debugging Lab 5: Misleading Dual Y-Axes with Arbitrary Intersections
# POOR CODE:
# ax1.plot(sales); ax2.plot(profit); # without scale matching or color coordination

# --- ERROR AUDIT ---
# 1. Comm Bug: Lines visually cross at an arbitrary point, misleading viewers into seeing false equilibrium.

# --- CORRECTED PRODUCTION SOLUTION ---
m_lab5 = df.set_index('date').resample('ME')[['sales', 'profit']].sum() / 1e3

fig, (ax_top, ax_bot) = plt.subplots(nrows=2, ncols=1, figsize=(11, 6), sharex=True, dpi=100)

ax_top.plot(m_lab5.index, m_lab5['sales'], color='#08519c', lw=2.2, marker='o')
ax_top.set_ylabel("Sales ($K)", fontweight='bold', color='#08519c')
ax_top.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax_top.set_title("Lab 5 (Fixed): Stacked Subplots with Shared X-Axis (Zero Scale Confusion)", fontsize=12, fontweight='bold', loc='left')
ax_top.spines['top'].set_visible(False); ax_top.spines['right'].set_visible(False)
ax_top.grid(True, linestyle=':', alpha=0.5)

ax_bot.plot(m_lab5.index, m_lab5['profit'], color='#2ca02c', lw=2.2, marker='s')
ax_bot.set_ylabel("Profit ($K)", fontweight='bold', color='#2ca02c')
ax_bot.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax_bot.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax_bot.spines['top'].set_visible(False); ax_bot.spines['right'].set_visible(False)
ax_bot.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Debugging 6: Simpson's Paradox Concealment
    cells.append(('code', """# Debugging Lab 6: Aggregated Masking of Simpson's Paradox
# POOR CODE:
# sns.regplot(data=df, x='discount', y='profit') # masks opposing sub-group relationships

# --- ERROR AUDIT ---
# 1. Analytical Bug: Aggregated trend hides opposing category relationships.

# --- CORRECTED PRODUCTION SOLUTION ---
fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
sample_lab6 = df.sample(2500, random_state=42)

sns.scatterplot(data=sample_lab6, x='discount', y='profit', hue='category', alpha=0.4, s=15, ax=ax)
for cat, col in zip(['Technology', 'Furniture', 'Office Supplies'], ['#1f77b4', '#d62728', '#2ca02c']):
    sub = sample_lab6[sample_lab6['category'] == cat]
    sns.regplot(data=sub, x='discount', y='profit', scatter=False, ax=ax, color=col, label=f"{cat} Trend")

ax.axhline(0, color='black', ls='--', lw=1)
ax.set_title("Lab 6 (Fixed): Disaggregated Regression Revealing Category-Specific Slopes", fontsize=12, fontweight='bold', loc='left')
ax.set_ylabel("Net Profit ($)", fontweight='semibold')
ax.legend(frameon=True, loc='lower left')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
"""))

    # Debugging 7: Spaghetti Chart
    cells.append(('code', """# Debugging Lab 7: The Unreadable 15-Line Spaghetti Plot
# POOR CODE:
# for s in df['sub_category'].unique(): plt.plot(dates, s_sales)

# --- ERROR AUDIT ---
# 1. Vis Bug: 15 overlapping colored lines create visual clutter.

# --- CORRECTED PRODUCTION SOLUTION ---
# Small Multiples faceting solves spaghetti plots
sub_top4 = df[df['sub_category'].isin(['Laptops', 'Phones', 'Chairs', 'Tables'])].set_index('date')
m_top4 = sub_top4.groupby(['sub_category', pd.Grouper(freq='ME')])['sales'].sum().reset_index()
m_top4['sales_k'] = m_top4['sales'] / 1e3

g = sns.relplot(
    data=m_top4, x='date', y='sales_k', col='sub_category', col_wrap=2,
    kind='line', height=2.8, aspect=1.8, color='#08519c', lw=2.2, marker='o'
)
g.set_titles(col_template="Sub-Category: {col_name}", weight='bold')
g.set_axis_labels("Date", "Sales ($K)")
for ax in g.axes.flatten():
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    ax.grid(True, linestyle=':', alpha=0.5)

g.fig.suptitle("Lab 7 (Fixed): Small Multiples Eliminating Spaghetti Plot Collisions", fontsize=12, fontweight='bold', y=1.03)
plt.show()
"""))

    # Debugging 8: False Precision Formatting
    cells.append(('code', """# Debugging Lab 8: Unrounded Machine Numbers on Axis Ticks
# POOR CODE:
# ax.plot(monthly_sales) # yields machine labels like 1245892.38472

# --- ERROR AUDIT ---
# 1. Comm Bug: 10 unrounded decimal places generate cognitive friction for readers.

# --- CORRECTED PRODUCTION SOLUTION ---
fig, ax = plt.subplots(figsize=(9, 4), dpi=100)
m_sales_lab8 = df.set_index('date').resample('ME')['sales'].sum()

ax.plot(m_sales_lab8.index, m_sales_lab8, color='#08519c', lw=2.2)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x/1e6:,.2f}M"))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

ax.set_title("Lab 8 (Fixed): Human-Centric Financial Domain Formatting ($M)", fontsize=11, fontweight='bold', loc='left')
ax.set_ylabel("Sales ($ Millions)", fontweight='semibold')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Debugging 9: Raw Count Heatmap Bias
    cells.append(('code', """# Debugging Lab 9: Volume Bias in Raw Cross-Tabulations
# POOR CODE:
# sns.heatmap(pd.crosstab(df['sub_category'], df['returned'])) # raw counts dominated by big volume

# --- ERROR AUDIT ---
# 1. Analytical Bug: High-volume sub-categories dominate color scale, masking true return rates.

# --- CORRECTED PRODUCTION SOLUTION ---
fig, ax = plt.subplots(figsize=(10, 4.5), dpi=100)
norm_tab = pd.crosstab(df['sub_category'], df['returned'], normalize='index') * 100

sns.heatmap(norm_tab[[1]], annot=True, fmt='.1f', cmap='Reds', cbar_kws={'label': 'Return Rate %'}, ax=ax)
ax.set_title("Lab 9 (Fixed): Row-Normalized Return Rate % (True Risk Unveiled)", fontsize=11, fontweight='bold', loc='left')
ax.set_ylabel("Sub-Category", fontweight='semibold')
ax.set_xlabel("Merchandise Return Rate (%)", fontweight='semibold')

plt.tight_layout()
plt.show()
"""))

    # Debugging 10: Non-Parametric Bootstrap CI
    cells.append(('code', """# Debugging Lab 10: Missing Uncertainty on Sample Estimates
# POOR CODE:
# plt.bar(segments, means) # zero error bars, implying mathematical certainty

# --- ERROR AUDIT ---
# 1. Analytical Bug: Reporting point estimates without error bars creates false precision.

# --- CORRECTED PRODUCTION SOLUTION ---
fig, ax = plt.subplots(figsize=(9, 4.5), dpi=100)

seg_stats = df.groupby('customer_segment')['profit'].agg(['mean', 'sem']).reset_index()

ax.bar(
    seg_stats['customer_segment'], seg_stats['mean'],
    yerr=1.96 * seg_stats['sem'], capsize=5,
    color='#3182bd', width=0.5, edgecolor='#333333', ecolor='#cb181d', lw=1
)

ax.set_title("Lab 10 (Fixed): Point Estimates with 95% Confidence Intervals", fontsize=11, fontweight='bold', loc='left')
ax.set_ylabel("Mean Profit per Order ($)", fontweight='semibold')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Debugging 11: Non-Zero Baselines on Line Charts (When Appropriate)
    cells.append(('code', """# Debugging Lab 11: Forcing Zero Baseline on Line Charts with Tight Ranges
# POOR CODE:
# plt.plot(customer_ratings); plt.ylim(0, 5) # crushes rating variation from 3.7 to 3.9 into flat line

# --- ERROR AUDIT ---
# 1. Vis Bug: Forcing zero on a line chart tracking a tight metric (e.g. 3.7 to 3.9 stars) obscures meaningful trend.
# Note: Bar charts MUST anchor to 0; Line charts track relative trajectory!

# --- CORRECTED PRODUCTION SOLUTION ---
rating_ts = df.set_index('date').resample('ME')['customer_rating'].mean()

fig, ax = plt.subplots(figsize=(10, 4), dpi=100)
ax.plot(rating_ts.index, rating_ts, color='#08519c', lw=2.2, marker='o')
ax.set_ylim(3.5, 4.2)  # Focus on operational range for line trends

ax.set_title("Lab 11 (Fixed): Line Chart Calibrated to Meaningful Operational Range", fontsize=11, fontweight='bold', loc='left')
ax.set_ylabel("Mean Customer Rating (Stars)", fontweight='semibold')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Debugging 12: Chart Junk Eliminator
    cells.append(('code', """# Debugging Lab 12: Eliminating 3D Pseudo-Perspective & Heavy Frames
# POOR CODE:
# Heavy borders, dark gridlines, shadow effects, and noisy background fills.

# --- CORRECTED PRODUCTION SOLUTION ---
fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
reg_counts = df['region'].value_counts()

ax.bar(reg_counts.index, reg_counts / 1e3, color='#4292c6', width=0.5)
ax.set_title("Lab 12 (Fixed): Clean Minimalist Presentation (Zero Chart Junk)", fontsize=11, fontweight='bold', loc='left')
ax.set_ylabel("Transactions (Thousands)", fontweight='semibold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle=':', alpha=0.4)

plt.tight_layout()
plt.show()
"""))

    # Debugging 13: Aspect Ratio Distortion
    cells.append(('code', """# Debugging Lab 13: Aspect Ratio Distorting Perceived Trend Slopes
# POOR CODE:
# figsize=(2, 10) creates artificial vertical cliff; figsize=(18, 2) flattens steep spikes.

# --- CORRECTED PRODUCTION SOLUTION ---
# Use the "Banking to 45 Degrees" rule (Cleveland): average orientation of line segments should be ~45 degrees.
fig, ax = plt.subplots(figsize=(10, 4.5), dpi=100)
m_pnl = df.set_index('date').resample('ME')['profit'].sum() / 1e3

ax.plot(m_pnl.index, m_pnl, color='#2ca02c', lw=2.2)
ax.set_title("Lab 13 (Fixed): Balanced 16:9 Aspect Ratio (Preserving Natural Slopes)", fontsize=11, fontweight='bold', loc='left')
ax.set_ylabel("Net Profit ($K)", fontweight='semibold')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Debugging 14: Over-smoothed KDE
    cells.append(('code', """# Debugging Lab 14: Hallucinated Modes via Over-Smoothed KDE
# POOR CODE:
# sns.kdeplot(discrete_data, bw_adjust=4.0) # over-smooths, creating fictitious mass below 0

# --- CORRECTED PRODUCTION SOLUTION ---
q_data = df['quantity'].sample(3000, random_state=42)

fig, ax = plt.subplots(figsize=(9, 4), dpi=100)
# Use discrete histogram for integer quantities
sns.histplot(q_data, discrete=True, color='#08519c', ax=ax, alpha=0.85)

ax.set_title("Lab 14 (Fixed): Discrete Histogram for Integer Quantities (No Smoothing Artifacts)", fontsize=11, fontweight='bold', loc='left')
ax.set_xlabel("Order Quantity (Units)", fontweight='semibold')
ax.set_ylabel("Frequency", fontweight='semibold')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Debugging 15: Missing Legend Semantics
    cells.append(('code', """# Debugging Lab 15: Split-Attention Legend Lookup
# POOR CODE:
# Multiple colored lines with a detached legend box in the top-right corner.

# --- CORRECTED PRODUCTION SOLUTION ---
fig, ax = plt.subplots(figsize=(11, 4.5), dpi=100)
pivot_cats = df.set_index('date').groupby(['category', pd.Grouper(freq='ME')])['sales'].sum().unstack(level=0) / 1e3

colors = {'Technology': '#08519c', 'Furniture': '#e6550d', 'Office Supplies': '#31a354'}
for cat in pivot_cats.columns:
    series = pivot_cats[cat]
    ax.plot(series.index, series, color=colors[cat], lw=2.5)
    # Direct Labeling at terminal point
    ax.text(series.index[-1] + pd.Timedelta(days=8), series.iloc[-1], f" {cat}", 
            color=colors[cat], fontweight='bold', va='center', fontsize=9.5)

ax.set_xlim(pivot_cats.index[0], pivot_cats.index[-1] + pd.Timedelta(days=70))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"${x:,.0f}K"))
ax.set_title("Lab 15 (Fixed): Direct Terminal Labeling (Zero Legend Lookup)", fontsize=11, fontweight='bold', loc='left')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # Section 67: 10 Data Storytelling Challenges
    cells.append(('markdown', """---
# 67. 10 DATA STORYTELLING CHALLENGES

Transforming raw statistical aggregates into executive decisions requires:
1. **Headline Finding** (Action-oriented title, not descriptive metric name).
2. **Visual Focus** (Strategic color highlight, muted context).
3. **Contextual Annotation** (Direct arrow pointing to inflection point).
4. **Strategic Business Implication** (What happens if we take no action?).
5. **Prescriptive Next Step** (Immediate recommended intervention).

---

### Challenge 1: The Discount Margin Collapse
* **Raw Finding**: When discounts exceed 20%, average transaction profit drops from +$65 to -$112.
* **Executive Headline**: *"Uncapped Promotional Discounts Incurred $420K in Net Operational Losses"*
* **Recommended Visual**: Diverging bar chart showing mean profit by discount bracket, highlighted red beyond 20%.
* **Strategic Implication**: Volume growth from deep discounts is cannibalizing gross margin and driving net operating losses.
* **Prescriptive Action**: Implement a hard automated block on discounts >20% across all sales channels.

---

### Challenge 2: The Return Rate Shipping Leakage
* **Raw Finding**: Furniture return rate is 16.4%, and each return costs $48 in unrecoverable freight logistics.
* **Executive Headline**: *"Bulky Furniture Returns Consumed $190K in Unrecoverable Freight Logistics"*
* **Recommended Visual**: Grouped bar chart comparing Gross Margin vs Logistics Return Losses by category.
* **Strategic Implication**: Free return shipping on large freight items eliminates profitability across the Furniture catalog.
* **Prescriptive Action**: Institute a restocking freight surcharge on heavy Furniture returns.

---

### Challenge 3: Enterprise Contract Value Concentration
* **Raw Finding**: Enterprise accounts represent 10% of order volume but contribute 32% of total operating profit.
* **Executive Headline**: *"Enterprise Accounts Drive 3.2x Disproportionate Operating Margin"*
* **Recommended Visual**: 100% normalized stacked bar comparing Order Volume Share vs Net Profit Share.
* **Strategic Implication**: Small retail customer acquisition is resource-intensive compared to high-margin B2B contracts.
* **Prescriptive Action**: Shift 25% of digital marketing budget into dedicated B2B account-based sales development.

---

### Challenge 4: Holiday Surge Inventory Depletion
* **Raw Finding**: Q4 sales peak by +85% in November/December, accompanied by a 2.4x increase in delivery SLA breaches.
* **Executive Headline**: *"Q4 Revenue Records Strained Regional Logistics, Tripling Delivery Delays"*
* **Recommended Visual**: Synchronized dual-panel time series showing Sales Surges alongside Delivery Breach Rates.
* **Strategic Implication**: Fulfillment bottlenecks during holiday surges depress customer repeat purchasing rates in Q1.
* **Prescriptive Action**: Secure temporary regional 3PL warehouse capacity 90 days before Q4 holiday cycles.

---

### Challenge 5: Digital Web Channel Margin Supremacy
* **Raw Finding**: Online Web orders have an operating profit margin of 21.2% versus 12.4% for Direct Retail stores.
* **Executive Headline**: *"Digital Channel Generates 71% Higher Operating Margin than Retail Stores"*
* **Recommended Visual**: Waterfall margin bridge contrasting physical store fixed overhead against digital fulfillment.
* **Strategic Implication**: Physical retail stores carry high fixed overhead that is diluting corporate return on capital.
* **Prescriptive Action**: Accelerate omnichannel digital fulfillment and renegotiate underperforming retail store leases.

---

### Challenge 6: South Region Customer Retention Decay
* **Raw Finding**: South region 6-month customer cohort retention fell from 28% to 17% in 2025.
* **Executive Headline**: *"Southern Customer Retention Collapsed 11 Percentage Points in FY 2025"*
* **Recommended Visual**: Cohort retention decay curves with South region highlighted in warning red.
* **Strategic Implication**: Customer churn in the South will create a severe revenue shortfall in subsequent quarters.
* **Prescriptive Action**: Audit Southern fulfillment partner SLAs and initiate a targeted re-engagement campaign.

---

### Challenge 7: Office Supplies Steady Cash Engine
* **Raw Finding**: Office Supplies generates low average order values ($35) but consistent 38% operating margins with low return rates (4.1%).
* **Executive Headline**: *"Office Supplies Delivers Reliable 38% Cash Margin with Minimal Return Friction"*
* **Recommended Visual**: 2x2 BCG Matrix highlighting Office Supplies firmly in the high-margin "Cash Cow" quadrant.
* **Strategic Implication**: Low-ticket consumable office supplies provide the cash flow stability that subsidizes growth initiatives.
* **Prescriptive Action**: Introduce automated subscription replenishment for high-velocity Office Supplies.

---

### Challenge 8: Adverse Selection in Deep Discount Tiers
* **Raw Finding**: Customers whose first purchase was discounted >40% exhibit 3x higher churn and 2.5x higher return rates.
* **Executive Headline**: *"Deep Discount Acquisition Creates Adverse Selection: High Returns and Zero Retention"*
* **Recommended Visual**: Side-by-side bar chart comparing Lifetime Value (LTV) across initial discount acquisition tiers.
* **Strategic Implication**: Acquiring customers via deep discounts damages brand equity and attracts non-retained bargain seekers.
* **Prescriptive Action**: Eliminate discounts on initial customer acquisition campaigns; substitute value-add incentives.

---

### Challenge 9: Weekend Consumer Return Surge
* **Raw Finding**: Orders placed on Saturday and Sunday experience an 18.2% return rate versus 9.1% for weekday corporate orders.
* **Executive Headline**: *"Weekend Impulse Purchases Generate Double the Return Volume of Weekday Orders"*
* **Recommended Visual**: Calendar weekday heatmap paired with return probability bars.
* **Strategic Implication**: Weekend mobile impulse shopping drives high reverse-logistics handling costs.
* **Prescriptive Action**: Implement 2-hour order review windows and post-purchase confirmation prompts for weekend orders.

---

### Challenge 10: The Post-Holiday Margin Hangover
* **Raw Finding**: January operating profit drops to biennial lows (-$45K in Furniture) due to concentrated return processing.
* **Executive Headline**: *"January Reverse Logistics Erases 35% of Q4 Net Earnings"*
* **Recommended Visual**: Time-series waterfall showing Q4 gross earnings diminished by January return processing costs.
* **Strategic Implication**: Reported Q4 financial bonuses overstate true net earnings by ignoring anticipated January returns.
* **Prescriptive Action**: Accrue realistic reverse-logistics reserves during Q4 financial reporting.
"""))

    # Section 68: 10 Executive Dashboard Questions
    cells.append(('markdown', """---
# 68. 10 EXECUTIVE DASHBOARD STRATEGY SCENARIOS

When architecting dashboards for C-Suite leadership, visualization engineers must make strategic trade-offs regarding visual hierarchy, refresh frequency, and metric selection.

---

### Scenario 1: The CEO High-Level Situational Overview
* **Scenario**: The CEO has 90 seconds between meetings on an iPad.
* **Optimal Visual Structure**: 4 Large-format KPI cards (Revenue, Operating Margin %, Net Cash Flow, Customer Retention) with period-over-period delta badges and a 12-month sparkline.
* **Information to Remove**: All detailed categorical breakdown bars, data tables, and correlation scatter plots.
* **Justification**: Executive time is scarce; the dashboard must provide instant status recognition without requiring manual navigation.

---

### Scenario 2: The CFO Margin Preservation Monitor
* **Scenario**: The CFO needs to prevent budget overruns and margin leakage across operating divisions.
* **Optimal Visual Structure**: Waterfall P&L margin walk-down combined with a budget variance table (Red/Yellow/Green variance flags).
* **Key Metric**: Net Operating Margin Variance from Target (in Basis Points).
* **Information to Remove**: Top-of-funnel web traffic and platform visitor metrics.
* **Justification**: Finance leaders focus on bottom-line capital efficiency and contract compliance, not raw visitor volume.

---

### Scenario 3: The VP of Supply Chain Fulfillment Tracker
* **Scenario**: Managing inventory, freight transit times, and distribution center backlogs.
* **Optimal Visual Structure**: Regional warehouse throughput bars, delivery SLA breach trendline, and return volume heatmaps.
* **Key Metric**: On-Time In-Full (OTIF) Delivery % and Return Processing Cycle Time.
* **Information to Remove**: Marketing spend and customer acquisition CAC metrics.
* **Justification**: Operational supply chain leadership requires tactical throughput telemetry to redirect distribution routing.

---

### Scenario 4: The VP of Marketing Campaign ROI Dashboard
* **Scenario**: Evaluating multi-channel ad spend and customer acquisition efficiency.
* **Optimal Visual Structure**: Channel customer acquisition cost (CAC) vs. Customer Lifetime Value (LTV) ratio chart paired with conversion funnels.
* **Key Metric**: LTV / CAC Ratio (Target $> 3.0$).
* **Information to Remove**: COGS accounting breakdowns and administrative overhead allocations.
* **Justification**: Marketing leaders optimize marginal return on ad spend across acquisition channels.

---

### Scenario 5: Managing the Information Overload Crisis
* **Scenario**: A dashboard currently displays 24 competing charts on a single unscrollable screen.
* **Strategic Remedy**: Apply progressive disclosure:
  1. Top View: 4 Core Health KPIs.
  2. Diagnostic View: Tabbed panels partitioning Marketing, Sales, Operations, and Finance.
  3. Detail View: On-demand click-to-drilldown modal screens.
* **Information to Remove**: 16 subordinate operational charts moved into dedicated sub-tabs.
* **Justification**: Visual cognitive capacity is limited; displaying 24 charts simultaneously degrades decision-making quality.

---

### Scenario 6: Real-Time vs. Daily Batch Operational Cadence
* **Scenario**: Stakeholders demand a "real-time streaming" dashboard for annual merchandise planning.
* **Strategic Remedy**: Reject real-time streaming; establish a daily/weekly batch refresh cycle.
* **Justification**: Long-term merchandise planning decisions occur on weekly and quarterly cycles. Real-time sub-second feeds introduce noise that distracts from structural trends.

---

### Scenario 7: Choosing Between Alert Badges and Full Histograms
* **Scenario**: Tracking system error rates and order fulfillment failures.
* **Optimal Visual Structure**: Threshold alert badges (Green = $<1\\%$, Yellow = $1-3\\%$, Red = $>3\\%$) paired with an exception list of failed transactions.
* **Information to Remove**: Continuous frequency histograms of non-failing orders.
* **Justification**: Operational management operates on the **Management by Exception** principle: only surface transactions that breach operating tolerances.

---

### Scenario 8: Eliminating Vanity Metrics from Executive Reporting
* **Scenario**: The current dashboard prominently displays "Total Platform Clicks" and "Gross Page Impressions".
* **Strategic Remedy**: Replace clicks and impressions with **Revenue per Thousand Visits (RPM)** and **Completed Conversion Margin %**.
* **Justification**: Clicks and impressions are vanity metrics that correlate poorly with commercial cash flow and margin health.

---

### Scenario 9: Ensuring Mobile & Tablet Responsive Layouts
* **Scenario**: Field sales directors review dashboards on mobile devices while traveling.
* **Optimal Visual Structure**: Single-column vertical stacking layout with large touch-friendly filter toggles.
* **Information to Remove**: Multi-column 4x4 GridSpec layouts and dense heatmaps that require horizontal scrolling.
* **Justification**: Multi-column layouts render illegibly on mobile screens; vertical scroll cards provide intuitive navigation.

---

### Scenario 10: Establishing Automated Diagnostic Alerting
* **Scenario**: A critical operational metric (e.g. Return Rate) breaches corporate tolerances.
* **Optimal Visual Structure**: Automated conditional alert banner at the top of the dashboard containing:
  1. The breach magnitude (*"Return rate reached 18.2%, exceeding 12% tolerance"*).
  2. The root-cause driver (*"Driven by 45% discount campaign on Furniture"*).
  3. Direct link to remediation workflow.
* **Justification**: Dashboards should not merely display data; they should proactively guide operational remediation.
"""))

    return cells
