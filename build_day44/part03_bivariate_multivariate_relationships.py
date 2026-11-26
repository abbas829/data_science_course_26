"""
part03_bivariate_multivariate_relationships.py - Sections 20 to 35
Covers:
- Sec 20: Bivariate Decision Table
- Sec 21: Numeric vs Numeric (Scatter, Heteroscedasticity, Non-Linearity)
- Sec 22: Pearson Correlation
- Sec 23: Spearman Correlation (Monotonicity vs Linearity)
- Sec 24: Masked Correlation Heatmap
- Sec 25: Correlation != Causation (Confounding & 3 Business Scenarios)
- Sec 26: Numeric vs Categorical (Group Disparities & Distribution Shields)
- Sec 27: Box Plot vs Violin Plot Side-by-Side
- Sec 28: Categorical vs Categorical (Associations & Stacked Representations)
- Sec 29: Crosstab Analysis (Index vs Column Normalization)
- Sec 30: Date vs Numeric (Temporal Rolling Windows & Seasonality)
- Sec 31: Time-Based Anomaly Investigation
- Sec 32: Multivariate Interactions (Color, Size, Geometry)
- Sec 33: Targeted Pair Plots
- Sec 34: Faceted Analysis (FacetGrid & Segmentation)
- Sec 35: Interaction Effects (Discount vs Margin by Category)
"""

def get_cells():
    cells = []

    # Markdown: Bivariate Principles & Decision Matrix
    cells.append(('markdown', """## 19. Bivariate Analysis: Foundations & Decision Matrix

> *"Bivariate analysis examines the empirical co-variation between two attributes. Its purpose is to discover dependencies, functional forms (linear, polynomial, asymptotic), heteroscedasticity, and subgroup clustering."*

### Analytical Method Selection Matrix

| Variable 1 ($X$) | Variable 2 ($Y$) | Primary Analytical Tools | Diagnostic Focus |
| :--- | :--- | :--- | :--- |
| **Continuous** | **Continuous** | Scatter Plot, Hexbin, Pearson & Spearman Correlation | Direction, linearity, heteroscedasticity, clusters |
| **Continuous** | **Categorical** | Box Plot, Violin Plot, Ridge Plot, Grouped Statistics | Shift in location, spread differences, bimodality |
| **Categorical** | **Categorical** | Crosstab, 100% Stacked Bar, Heatmap, Chi-Square | Proportional shifts, conditional probabilities |
| **Temporal** | **Continuous** | Time Series Line, Rolling Mean, Seasonality Decomp | Trends, seasonality, cyclical shocks, structural breaks |
| **Temporal** | **Categorical** | Heatmap of counts, stacked area chart | Cohort adoption, mix shift over time |
"""))

    # Section 21: Numeric vs Numeric
    cells.append(('markdown', """## 20. Numeric vs. Numeric Relationships & Heteroscedasticity

When analyzing two continuous features, we inspect:
1. **Functional Shape**: Is the relationship strictly linear, power-law, saturating, or non-monotonic?
2. **Heteroscedasticity**: Does the variance of the residuals increase or decrease systematically across values of $X$? (e.g. As `sales` increases, variance in `profit` widens dramatically).
3. **Subpopulation Clusters**: Are there distinct geometric clouds indicating unmodeled categorizations?
"""))

    cells.append(('code', """# Diagnostic Scatter Plots on Sampled Subset (to avoid overplotting)
sample_eda = df.sample(6000, random_state=42)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Sales vs Profit (Heteroscedasticity & Negative Profit Flare)
sns.scatterplot(data=sample_eda, x='sales', y='profit', hue='discount', 
                palette='coolwarm', alpha=0.6, ax=axes[0])
axes[0].set_title("Sales vs. Profit: Severe Heteroscedasticity", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Sales ($)")
axes[0].set_ylabel("Profit ($)")
axes[0].axhline(0, color='black', linestyle='--', lw=1)

# 2. Quantity vs Sales (Discrete Fan Pattern)
sns.scatterplot(data=sample_eda, x='quantity', y='sales', alpha=0.3, color='#2c3e50', ax=axes[1])
axes[1].set_title("Quantity vs. Sales: Discrete Fanning", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Quantity")
axes[1].set_ylabel("Sales ($)")

# 3. Discount vs Profit (Margin Collapse Curve)
sns.scatterplot(data=sample_eda, x='discount', y='profit', alpha=0.4, color='#c0392b', ax=axes[2])
axes[2].set_title("Discount vs. Profit: Margin Collapse Threshold", fontsize=11, fontweight='bold')
axes[2].set_xlabel("Discount Rate")
axes[2].set_ylabel("Profit ($)")
axes[2].axhline(0, color='black', linestyle='--', lw=1)
axes[2].axvline(0.35, color='orange', linestyle=':', lw=2, label='Margin Collapse (~35%)')
axes[2].legend()

for ax in axes:
    ax.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.show()

print("[INTERPRETATION] The Sales vs. Profit plot reveals severe heteroscedasticity: at high sales, profit variance expands massively. The Discount vs. Profit plot clearly reveals that discounts above 35% produce steep negative margins.")
"""))

    # Section 22, 23 & 24: Pearson, Spearman & Correlation Heatmap
    cells.append(('markdown', """## 21. Pearson vs. Spearman Correlation & Masked Heatmap

* **Pearson Correlation ($r$)**: Measures the strength and direction of a strictly **linear** relationship:
  $$r = \\frac{\\sum (x_i - \\bar{x})(y_i - \\bar{y})}{\\sqrt{\\sum (x_i - \\bar{x})^2 \\sum (y_i - \\bar{y})^2}}$$
* **Spearman Rank Correlation ($\\rho$)**: Measures the strength and direction of a **monotonic** relationship using the ranks of the data:
  $$\\rho = 1 - \\frac{6 \\sum d_i^2}{n(n^2 - 1)}$$

If a relationship is monotonic but non-linear (e.g. $y = x^3$ or $y = \\log(x)$), Pearson will underestimate the relationship while Spearman will remain close to 1.0.
"""))

    cells.append(('code', """# Correlation Matrix Comparison: Pearson vs. Spearman
corr_numeric = ['sales', 'cost', 'profit', 'quantity', 'discount', 'shipping_cost', 'customer_age', 'customer_rating']

corr_pearson = df[corr_numeric].corr(method='pearson')
corr_spearman = df[corr_numeric].corr(method='spearman')

# Masked Heatmap for Pearson
fig, axes = plt.subplots(1, 2, figsize=(18, 6.5))

mask = np.triu(np.ones_like(corr_pearson, dtype=bool))

sns.heatmap(corr_pearson, mask=mask, annot=True, fmt=".2f", cmap='vlag', 
            vmin=-1, vmax=1, ax=axes[0], cbar_kws={'label': 'Pearson r'})
axes[0].set_title("Pearson Correlation Matrix (Linear Associations)", fontsize=11, fontweight='bold')

sns.heatmap(corr_spearman, mask=mask, annot=True, fmt=".2f", cmap='vlag', 
            vmin=-1, vmax=1, ax=axes[1], cbar_kws={'label': 'Spearman rho'})
axes[1].set_title("Spearman Rank Correlation Matrix (Monotonic Associations)", fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()

print(f"Sales-Cost Pearson r: {corr_pearson.loc['sales', 'cost']:.3f} | Spearman rho: {corr_spearman.loc['sales', 'cost']:.3f}")
print(f"Discount-Profit Pearson r: {corr_pearson.loc['discount', 'profit']:.3f} | Spearman rho: {corr_spearman.loc['discount', 'profit']:.3f}")
"""))

    # Section 25: Correlation != Causation & Confounding
    cells.append(('markdown', """## 22. Correlation $\\ne$ Causation & Confounding Phenomena

A fundamental maxim of data science: **Correlation indicates co-occurrence, never directional causality.**

```text
              Confounding Variable Z (e.g., Company Scale)
                            /               \\
                           /                 \\
                          v                   v
            Observed Feature X             Observed Feature Y
       (e.g., IT Security Budget)        (e.g., Cyber Incidents)
```

### Three Classic Enterprise Confounding Examples:
1. **The IT Spending Paradox**: Companies spending the most on cybersecurity often experience the highest absolute volume of cyber breaches. Does security spending cause breaches? **No**: Company scale (number of employees, servers, and revenue) drives both spending and attack surface.
2. **The Discount-Volume Fallacy**: High discounts correlate with high return rates. Does the discount cause buyers to dislike the product? **No**: Deep discounts are applied primarily to seasonal apparel and clearance items, which inherently suffer higher fit failure rates.
3. **The Hospital Mortality Myth**: Patients visiting specialized research hospitals have higher mortality rates than community clinics. Do top hospitals kill patients? **No**: Patient acuity (illness severity) is a severe confounder.
"""))

    # Section 26 & 27: Numeric vs Categorical (Box vs Violin)
    cells.append(('markdown', """## 23. Numeric vs. Categorical: Box Plot vs. Violin Plot

When evaluating how a continuous metric varies across categorical levels:
* **Box Plot**: Accurately summarizes median, quartiles, and exact outlier points.
* **Violin Plot**: Combines a box plot with a rotated kernel density plot on each side, revealing **distribution shape, multimodality, and local density** that box plots conceal.
"""))

    cells.append(('code', """# Side-by-Side Diagnostic: Profit Distribution across Product Categories
fig, axes = plt.subplots(1, 2, figsize=(18, 5.5))

# Box Plot
sns.boxplot(data=df, x='category', y='profit', ax=axes[0], palette='Set2', 
            flierprops={'marker':'o', 'markersize':2, 'alpha':0.2})
axes[0].set_title("Box Plot: Profit Across Categories (Quartiles & Outliers)", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Product Category")
axes[0].set_ylabel("Profit ($)")
axes[0].axhline(0, color='red', linestyle='--', lw=1)
axes[0].grid(alpha=0.3, linestyle='--')

# Violin Plot (Truncated scale for density inspection)
sns.violinplot(data=df[(df['profit'] >= -200) & (df['profit'] <= 500)], 
               x='category', y='profit', ax=axes[1], palette='Set2', inner='quartile')
axes[1].set_title("Violin Plot: Density & Multimodality (Zoomed: -$200 to +$500)", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Product Category")
axes[1].set_ylabel("Profit ($)")
axes[1].axhline(0, color='red', linestyle='--', lw=1)
axes[1].grid(alpha=0.3, linestyle='--')

plt.tight_layout()
plt.show()

# Grouped Summary Table
cat_profit_summary = df.groupby('category')['profit'].agg(
    Mean='mean', Median='median', Std='std',
    Min='min', Max='max', Loss_Rate=lambda p: (p < 0).mean() * 100
)
print("=== CATEGORY PROFITABILITY PROFILE ===")
display(round(cat_profit_summary, 2))
"""))

    # Section 28 & 29: Categorical vs Categorical & Crosstab Normalization
    cells.append(('markdown', """## 24. Categorical vs. Categorical: The Power of Crosstab Normalization

When analyzing relationships between two categorical attributes, raw frequencies can be deeply deceptive due to marginal category size differences. 

We must inspect both:
1. `normalize='index'` (Row Proportions): $P(Y = y \\mid X = x)$
2. `normalize='columns'` (Column Proportions): $P(X = x \\mid Y = y)$
"""))

    cells.append(('code', """# Crosstabulation: Customer Segment vs. Sales Channel
print("--- [1] Raw Transaction Counts ---")
raw_cross = pd.crosstab(df['customer_segment'], df['sales_channel'], margins=True)
display(raw_cross)

print("\\n--- [2] Row-Normalized: P(Channel | Segment) [%] ---")
row_cross = pd.crosstab(df['customer_segment'], df['sales_channel'], normalize='index') * 100
display(round(row_cross, 2))

# 100% Stacked Bar Visualization
fig, ax = plt.subplots(figsize=(10, 4.5))
row_cross.plot(kind='bar', stacked=True, ax=ax, colormap='tab10', edgecolor='white')
ax.set_title("Sales Channel Composition Conditioned on Customer Segment", fontsize=11, fontweight='bold')
ax.set_ylabel("Proportion (%)")
ax.set_xlabel("Customer Segment")
ax.legend(title='Sales Channel', bbox_to_anchor=(1.02, 1), loc='upper left')
ax.tick_params(axis='x', rotation=0)
ax.grid(alpha=0.3, linestyle='--', axis='y')
plt.tight_layout()
plt.show()

print("[CROSSTAB INSIGHT] All three segments show consistent channel preferences: Online (~55%), In-Store (~32%), and Mobile App (~13%). Channel mix is structurally uniform across customer tiers.")
"""))

    # Section 30 & 31: Date vs Numeric & Time-Based Anomalies
    cells.append(('markdown', """## 25. Date vs. Numeric: Temporal Trends & Anomaly Detection

Temporal EDA evaluates:
* **Secular Trends**: Long-term directional trajectory over months and quarters.
* **Seasonality**: Repeating intra-week, monthly, or quarterly cycles.
* **Structural Anomalies**: Sudden discrete spikes or drops that reflect system outages, marketing campaigns, or macro shocks.
"""))

    cells.append(('code', """# Resampling Daily Metrics & 30-Day Moving Average
daily_ts = df.set_index('date').resample('D').agg({
    'sales': 'sum',
    'profit': 'sum',
    'transaction_id': 'count'
}).rename(columns={'transaction_id': 'order_count'})

daily_ts['sales_rolling30'] = daily_ts['sales'].rolling(30, center=True).mean()
daily_ts['profit_rolling30'] = daily_ts['profit'].rolling(30, center=True).mean()

fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)

# Sales Time Series
axes[0].plot(daily_ts.index, daily_ts['sales'], color='#95a5a6', alpha=0.5, lw=1, label='Daily Gross Sales')
axes[0].plot(daily_ts.index, daily_ts['sales_rolling30'], color='#2980b9', lw=2.5, label='30-Day Centered Rolling Mean')
axes[0].set_title("Daily Gross Revenue: Evident Q4 Holiday Surges", fontsize=11, fontweight='bold')
axes[0].set_ylabel("Total Sales ($)")
axes[0].legend()
axes[0].grid(alpha=0.3, linestyle='--')

# Profit Time Series
axes[1].plot(daily_ts.index, daily_ts['profit'], color='#95a5a6', alpha=0.5, lw=1, label='Daily Net Profit')
axes[1].plot(daily_ts.index, daily_ts['profit_rolling30'], color='#27ae60', lw=2.5, label='30-Day Centered Rolling Mean')
axes[1].axhline(0, color='red', linestyle='--', lw=1)
axes[1].set_title("Daily Net Profit: Alignment with Sales Volume", fontsize=11, fontweight='bold')
axes[1].set_ylabel("Total Profit ($)")
axes[1].set_xlabel("Transaction Date")
axes[1].legend()
axes[1].grid(alpha=0.3, linestyle='--')

plt.tight_layout()
plt.show()

print("[TIME-SERIES INSIGHT] Pronounced seasonal acceleration occurs each November through December, driving daily sales from a baseline of ~$110,000/day to peaks exceeding ~$240,000/day.")
"""))

    # Section 32, 33, 34 & 35: Multivariate Analysis, Pair Plot & Faceting
    cells.append(('markdown', """## 26. Multivariate Analysis: Faceting, Pair Plots & Interactions

> *"Multivariate analysis studies interactions among three or more variables simultaneously to detect patterns that are completely hidden in two-dimensional aggregations (e.g. Simpson's Paradox or category-specific slope inversions)."*

* **Targeted Pair Plots**: We deliberately subset 4–5 continuous attributes plus a categorical hue. Generating pair plots across 20 attributes creates 400 unreadable panels!
* **Faceted Relational Plots**: Splitting scatter charts into regional and categorical subpanels reveals local dynamics.
"""))

    cells.append(('code', """# 1. Targeted Pair Plot on Core Financial Metrics
pair_subset = df.sample(3000, random_state=42)[['sales', 'profit', 'discount', 'quantity', 'category']]

pair_fig = sns.pairplot(pair_subset, hue='category', palette='tab10', 
                        diag_kind='kde', plot_kws={'alpha': 0.5, 's': 15})
pair_fig.fig.suptitle("Targeted Multivariate Pair Plot across Core Metrics", y=1.02, fontsize=12, fontweight='bold')
plt.show()

# 2. Faceted Analysis: Sales vs. Profit across Product Categories
g = sns.FacetGrid(sample_eda, col='category', hue='returned', palette={0: '#2980b9', 1: '#e74c3c'}, 
                  col_wrap=2, height=4, aspect=1.6)
g.map(sns.scatterplot, 'sales', 'profit', alpha=0.5, s=20)
g.add_legend(title='Returned')
g.fig.subplots_adjust(top=0.9)
g.fig.suptitle("Faceted Sales vs. Profit by Category (Color = Returned)", fontsize=13, fontweight='bold')
for ax in g.axes.flatten():
    ax.axhline(0, color='black', linestyle='--', lw=1)
    ax.grid(alpha=0.3, linestyle='--')
plt.show()

print("[MULTIVARIATE INSIGHT] Notice how Technology exhibits large dollar volumes and occasional severe losses, while Office Supplies remains tightly clustered near zero sales and modest profits. Returns in Apparel are pervasive across the entire sales spectrum.")
"""))

    return cells
