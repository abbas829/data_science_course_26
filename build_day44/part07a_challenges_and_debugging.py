"""
part07a_challenges_and_debugging.py - Sections 59 & 60
Covers:
- Sec 59: 25 Professional Visualization Challenges (Chart Selection & Rationales)
- Sec 60: 20 EDA Debugging Exercises (Broken Analysis -> Problem -> Why It Is Wrong -> Correct Code -> Interpretation)
"""

def get_cells():
    cells = []

    # Markdown: Visualization Challenges
    cells.append(('markdown', """# Part 7A: 25 Visualization Selection Challenges & 20 Debugging Labs

---

## 35. 25 Professional Visualization Challenges (Chart Selection Guide)

In professional analytics, choosing the wrong chart obscures insight and misleads decision-makers. Below are 25 real-world analytical scenarios where you must select the optimal visualization, explain why alternative charts fail, and review the reference implementation.

| # | Analytical Objective / Question | Recommended Chart | Suboptimal / Misleading Chart | Design Rationale |
| :- | :--- | :--- | :--- | :--- |
| **1** | Heavy-tailed revenue distribution with zero-inflation | **Binned Histogram with Log-Scale or ECDF** | Standard Linear Histogram (5 bins) | Linear bins crush 95% of data into the first bin; log scale reveals the full tail. |
| **2** | Compare sales spread across 5 regions with unequal sizes | **Box Plot or Violin Plot** | Overlaid Histograms | Overlaid histograms create illegible overlapping color mud with 5 groups. |
| **3** | Weekly revenue trajectory with 30-day moving average | **Time-Series Line Chart with Trend Overlay** | Bar Chart with 104 individual bars | Line charts visually emphasize continuity, momentum, and rate of change. |
| **4** | Discount vs Profit relationship across 4 categories | **Faceted Scatter Plot (FacetGrid)** | Single Scatter with 4 overlapping hues | Overlapping points conceal category-specific slopes and negative margin clusters. |
| **5** | Overview of linear dependencies across 8 numeric metrics | **Masked Correlation Heatmap** | 8x8 Pair Plot | Pair plot produces 64 tiny subplots; heatmap provides immediate numeric matrix. |
| **6** | Distribution of discrete customer satisfaction ratings (1-5) | **Discrete Frequency Bar Chart** | Continuous KDE Plot | KDE hallucinates non-existent continuous ratings (e.g. 2.47 stars). |
| **7** | Sales channel share conditioned on customer segment | **100% Stacked Bar Chart** | Grouped Side-by-Side Bar Chart | 100% stacked bars directly communicate conditional probability $P(Y \mid X)$. |
| **8** | Detect extreme bivariate outliers in sales vs quantity | **Scatter Plot with Alpha Transparency** | Hexbin Chart | Hexbins group points into density cells, hiding individual extreme leverage dots. |
| **9** | Deconvolve bimodal age distribution by channel | **Multi-Hue Overlaid KDE (bandwidth=2)** | Grouped Box Plot | Box plots hide bimodality and hollow valleys between modes. |
| **10** | Direct percentile lookup without binning bias | **ECDF (Empirical Cumulative Distribution)** | Histogram | ECDF has zero binning parameters; percentiles read directly from Y-axis. |
| **11** | Hierarchical category and subcategory revenue | **Sorted Horizontal Bar Chart with Facets** | 3D Nested Pie Chart | Angles in 3D pie charts cannot be accurately ranked by human perception. |
| **12** | Audit missing rating rate across return status | **Normalized Crosstab Bar Chart** | Raw Count Grouped Bar | Raw counts hide proportions when retained orders outnumber returns 9 to 1. |
| **13** | Regional enterprise revenue ranking | **Sorted Horizontal Bar Chart** | Unsorted Vertical Column Chart | Horizontal layout provides readable labels without awkward 45-degree tilting. |
| **14** | Heteroscedasticity across sales deciles | **Box Plot of Profit by Sales Decile** | Global Scatter Plot alone | Decile box plots clearly show monotonic widening of IQR across deciles. |
| **15** | Compare mean vs median drift across categories | **Paired Dumbbell Plot or Grouped Bar** | Single Mean Bar Chart | Reporting only mean hides skew and tail leverage. |
| **16** | Year-over-year monthly seasonality comparison | **Dual-Line Chart (Month on X, Year as Hue)** | Single Continuous 24-Month Line | Overlaying calendar months exposes recurring Q4 holiday acceleration. |
| **17** | Return rate across discount tiers with uncertainty | **Point Plot with 95% Confidence Intervals** | Unannotated Bar Chart | Confidence intervals communicate statistical significance of return shifts. |
| **18** | Screen 20 features for extreme multicollinearity | **Dendrogram / Clustered Correlation Heatmap**| Tabular list of 190 correlation pairs | Hierarchical clustering groups collinear feature blocks visually. |
| **19** | Shipping cost distribution across order quantities | **Box Plot with Jittered Strip Plot Overlay** | Pure Box Plot | Strip plot reveals exact point density and discrete integer quantity banding. |
| **20** | Order quantity frequency distribution (integers 1-12) | **Discrete Integer Count Plot** | Smooth Continuous Density Curve | Discrete counts highlight integer drop-offs at standard carton sizes. |
| **21** | Cohort customer retention across 8 quarters | **Cohort Triangle Heatmap** | 8 Separate Line Charts | Heatmap matrix shows retention degradation across age and cohort vintage. |
| **22** | 4-variable relationship (Sales, Profit, Discount, Qty) | **Scatter Plot with Color and Point Size** | 3D Scatter Plot | 3D scatter plots suffer from perspective occlusion and lack depth cues on 2D screens. |
| **23** | Physical boundary compliance for promotional discount | **Histogram with Annotated Red Threshold Fences**| Unannotated Density Curve | Explicit vertical fence lines immediately flag illegal negative or >100% values. |
| **24** | Customer lifetime value across acquisition channels | **Box Plot with Log-Transformed Y-Axis** | Linear Box Plot | Log scale prevents massive VIP outliers from compressing lower quartiles to zero. |
| **25** | Executive KPI actual vs target operating margin | **Bullet Graph or Bar with Reference Line** | Radial Gauge / Speedometer Chart | Bullet charts save screen real estate and enable direct precision benchmarking. |
"""))

    cells.append(('code', """# Demonstration: Visualization Challenge #1 (Log-Scale Histogram for Heavy-Tailed Revenue)
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))

# Suboptimal: Linear Scale (Everything compressed into bin 1)
sns.histplot(df['sales'], bins=30, ax=axes[0], color='#e74c3c')
axes[0].set_title("SUBOPTIMAL: Linear Scale (Severe Compression)", fontsize=11, fontweight='bold', color='red')
axes[0].set_xlabel("Sales ($)")
axes[0].set_ylabel("Order Count")

# Optimal: Log-Scale (Reveals true log-normal distribution)
sns.histplot(df['sales'], bins=40, log_scale=True, ax=axes[1], color='#27ae60', edgecolor='white')
axes[1].set_title("OPTIMAL: Log10 Scale (Reveals Complete Tail Structure)", fontsize=11, fontweight='bold', color='green')
axes[1].set_xlabel("Sales ($ Log Scale)")
axes[1].set_ylabel("Order Count")

for ax in axes: ax.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.show()

print("[VIZ CHALLENGE #1 VERDICT] Log-scale transformation reveals that sales spans 3 orders of magnitude with a smooth bell shape in log-space.")
"""))

    # Section 60: 20 EDA Debugging Exercises
    cells.append(('markdown', """---
## 36. 20 EDA Debugging Exercises

Below are 20 deliberately flawed analytical code snippets encountered in industry, followed by the exact error diagnosis, statistical consequence, and production-grade correction.
"""))

    debugging_labs = [
        (1, "Truncating Y-Axis on a Bar Chart",
         "# BROKEN: Truncating axis exaggerates trivial differences\nfig, ax = plt.subplots()\ns = pd.Series({'East': 24.2, 'West': 24.8})\ns.plot(kind='bar', ax=ax)\nax.set_ylim(24.0, 25.0)  # Flawed truncation\n",
         "Artificially sets the y-axis lower bound to 24.0 instead of 0.0.",
         "Violates visual perception integrity; makes a 2.5% difference appear as an 800% performance surge.",
         """# CORRECT: Always anchor bar charts at zero baseline
s = pd.Series({'East': 24.2, 'West': 24.8})
fig, ax = plt.subplots(figsize=(6, 3))
s.plot(kind='bar', ax=ax, color='#2980b9')
ax.set_ylim(0, 30.0)
ax.set_title("Correct: Zero Baseline Anchored", fontweight='bold')
ax.set_ylabel("Operating Margin (%)")
plt.tight_layout()
plt.show()""",
         "Bar lengths encode value through physical height; starting above zero destroys geometric proportionality."),

        (2, "Applying Smooth KDE to Discrete Counts",
         "# BROKEN: Applying KDE to discrete integer quantity\nsns.kdeplot(df['quantity'])  # Implies 2.37 units exist\n",
         "Using a continuous kernel smoother on discrete integer variables.",
         "Hallucinates fractional quantities (e.g. 1.7 units) and smooths away discrete packaging thresholds.",
         """# CORRECT: Use discrete count plot or discrete bar chart
fig, ax = plt.subplots(figsize=(7, 3))
sns.countplot(data=df, x='quantity', ax=ax, palette='viridis')
ax.set_title("Correct: Discrete Count Plot for Integer Quantities", fontweight='bold')
plt.tight_layout()
plt.show()""",
         "Discrete counts must be plotted with discrete bars with visible gaps to reflect countable domain semantics."),

        (3, "KDE Boundary Spillover on Strictly Positive Data",
         "# BROKEN: KDE spills below zero on positive shipping cost\nsns.kdeplot(df['shipping_cost'].dropna())\n",
         "Gaussian kernel places probability mass below the physical boundary of $0.00.",
         "Falsely leads stakeholders to believe customers were credited negative freight fees.",
         """# CORRECT: Apply cut=0 or clip bounds to respect physical limits
fig, ax = plt.subplots(figsize=(7, 3))
sns.kdeplot(df['shipping_cost'].dropna(), cut=0, clip=(0, None), ax=ax, color='#e67e22', lw=2)
ax.set_title("Correct: Boundary-Constrained KDE (cut=0)", fontweight='bold')
plt.tight_layout()
plt.show()""",
         "Whenever physical domains are bounded, density estimators must be constrained to the valid support."),

        (4, "Averaging Group Margins Instead of Aggregating Totals",
         "# BROKEN: Computing mean of margin percentages across categories\nbad_margin = df.groupby('category').apply(lambda g: (g['profit'] / g['sales']).mean() * 100)\n",
         "Averages row-level percentages without weighting by order size.",
         "Treats a $10 sale with 50% margin equally with a $100,000 enterprise order with 5% margin.",
         """# CORRECT: Aggregate dollar totals first, then divide
tot_perf = df.groupby('category').agg({'profit': 'sum', 'sales': 'sum'})
true_margin = (tot_perf['profit'] / tot_perf['sales']) * 100
print("Correct Weighted Operating Margin (%):")
display(round(true_margin, 2))""",
         "In financial analytics, ratio of sums is commercially meaningful; mean of ratios is statistically misleading."),

        (5, "Blind 3-Sigma Outlier Deletion on Heavy-Tailed Data",
         "# BROKEN: Blindly filtering out points where |Z| > 3 on skewed sales\nz = (df['sales'] - df['sales'].mean()) / df['sales'].std()\nclean_df = df[z.abs() <= 3]  # Deletes major revenue!\n",
         "Applying Gaussian 3-sigma rules to log-normal, heavy-tailed data.",
         "Deletes legitimate high-value enterprise transactions that account for over 10% of total revenue.",
         """# CORRECT: Use domain segmentation or log-transformation before evaluating anomalies
p99_sales = df['sales'].quantile(0.99)
print(f"Top 1% Sales Threshold: ${p99_sales:,.2f}")
print("Correct Approach: Retain and segment into B2B cohort rather than deleting.")""",
         "Outliers in business data are often the most valuable customers, not measurement errors."),

        (6, "Calculating Statistical Moments on Identifier Keys",
         "# BROKEN: Computing mean and standard deviation on customer_id\ncust_nums = df['customer_id'].str.extract('(\\\\d+)').astype(float)\nmean_id = cust_nums.mean()\n",
         "Treating surrogate identifier numbers as quantitative interval variables.",
         "Surrogate keys have no numerical meaning; their average is an arbitrary artifact of database auto-incrementing.",
         """# CORRECT: Treat identifiers strictly as categorical entities for cardinality tracking
unique_custs = df['customer_id'].nunique()
print(f"Correct: Total Unique Customer Entities = {unique_custs:,}")""",
         "Never calculate arithmetic means or variances on identifier codes, postal codes, or phone numbers."),

        (7, "Plotting 100,000 Points in Scatter Plot without Alpha (Black Blob)",
         "# BROKEN: Plotting 100,000 opaque points creates a solid black blob\nplt.scatter(df['sales'], df['profit'])  # Overplotting disaster\n",
         "Rendering 100,000 solid points simultaneously on a 2D plane.",
         "Complete occlusion: impossible to determine point density, clusters, or local frequency.",
         """# CORRECT: Subsample representative points and apply alpha transparency
sub = df.sample(3000, random_state=42)
fig, ax = plt.subplots(figsize=(7, 3))
sns.scatterplot(data=sub, x='sales', y='profit', alpha=0.3, s=15, ax=ax, color='#2c3e50')
ax.set_title("Correct: Subsampled (n=3000) with Alpha Transparency", fontweight='bold')
plt.tight_layout()
plt.show()""",
         "Overplotting creates visual deception; subsampling with transparency accurately reveals bivariate density."),

        (8, "Unsorted High-Cardinality Horizontal Bar Chart",
         "# BROKEN: Plotting 12 subcategories in random un-sorted order\ndf['sub_category'].value_counts().plot(kind='bar')\n",
         "Plotting categories alphabetically or arbitrarily without sorting by metric value.",
         "Forces the viewer's eye to jump back and forth to find the highest, median, and lowest performers.",
         """# CORRECT: Always sort horizontal bar charts by descending metric value
fig, ax = plt.subplots(figsize=(7, 4))
sub_counts = df['sub_category'].value_counts().sort_values(ascending=True)
sub_counts.plot(kind='barh', ax=ax, color='#34495e')
ax.set_title("Correct: Sorted Horizontal Bar Chart", fontweight='bold')
ax.set_xlabel("Order Count")
plt.tight_layout()
plt.show()""",
         "Ordering categories by value reduces cognitive load and allows immediate ranking perception."),

        (9, "Imputing Missing Ratings with Mean Prior to Missingness Audit",
         "# BROKEN: Blindly filling missing customer rating with mean\ndf['customer_rating'].fillna(df['customer_rating'].mean(), inplace=True)\n",
         "Imputing missing data before verifying whether missingness correlates with business outcomes.",
         "Distorts the empirical distribution and destroys missingness signals (e.g. unrated orders having different return rates).",
         """# CORRECT: Audit missingness mechanism and create indicator if informative
missing_rate_ret = df.groupby('returned')['customer_rating'].apply(lambda s: s.isna().mean())
print("Missing Rating Rate across Retained vs Returned:")
display(round(missing_rate_ret * 100, 2))""",
         "Always analyze missingness patterns before applying imputation algorithms."),

        (10, "Applying `np.log` to Negative Numbers (Producing NaNs)",
         "# BROKEN: Applying raw np.log to profit which contains negative values\nlog_prof = np.log(df['profit'])  # Generates runtime warnings and NaNs!\n",
         "Mathematical failure: natural logarithm is undefined for values $\le 0$.",
         "Converts all unprofitable transactions into NaNs, completely censoring the most critical business risk observations.",
         """# CORRECT: Use sign-preserving transformations or analyze positive/negative subsets
# Sign-preserving log: sign(x) * log1p(|x|)
sign_log_prof = np.sign(df['profit']) * np.log1p(df['profit'].abs())
print(f"Correct Sign-Preserving Log Bounds: {sign_log_prof.min():.2f} to {sign_log_prof.max():.2f}")
assert sign_log_prof.isna().sum() == 0""",
         "Never apply standard log transforms to variables with zero or negative support without mathematical protection."),

        (11, "Confusing Correlation with Causation in Marketing Attribution",
         "# BROKEN: Concluding that discounts cause higher returns because corr > 0\n",
         "Drawing causal policy conclusions from observational correlation without controlling for confounders.",
         "Prompts marketing to cancel discounts, ignoring that discounts are applied to clearance apparel which inherently suffers high returns.",
         """# CORRECT: Stratify correlation across confounding categories
apparel_corr = df[df['category']=='Apparel']['discount'].corr(df[df['category']=='Apparel']['returned'])
tech_corr = df[df['category']=='Technology']['discount'].corr(df[df['category']=='Technology']['returned'])
print(f"Within-Apparel Discount vs Return Corr : {apparel_corr:.3f}")
print(f"Within-Technology Discount vs Return Corr: {tech_corr:.3f}")""",
         "Always control for confounding variables before asserting causal business mechanisms."),

        (12, "Generating a 20x20 Unreadable Full Pair Plot",
         "# BROKEN: Calling sns.pairplot(df) across all 20 columns\n",
         "Generating 400 subplots spanning text, dates, and identifiers.",
         "Produces an unreadable 50MB image that crashes browser sessions and provides zero cognitive clarity.",
         """# CORRECT: Select 3-4 key numeric features and 1 categorical hue
sub_pair = df.sample(1000, random_state=42)[['sales', 'profit', 'discount', 'category']]
print("Correct Approach: Target 3-4 continuous metrics with categorical hue.")""",
         "Targeted visualizations answer specific questions; exhaustive pair plots generate noise."),

        (13, "Using Rainbow Colormap for Diverging Profit Data",
         "# BROKEN: Using 'jet' or 'rainbow' palette on profit\nsns.heatmap(corr_m, cmap='jet')\n",
         "Using non-perceptually uniform rainbow colormaps on diverging financial metrics.",
         "Rainbow palettes introduce false boundaries and distort color vision for colorblind readers.",
         """# CORRECT: Use perceptually uniform diverging palettes (vlag, coolwarm, RdBu)
fig, ax = plt.subplots(figsize=(5, 3))
sns.heatmap(df[['sales', 'profit']].corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
ax.set_title("Correct: Perceptually Uniform Diverging Palette", fontweight='bold')
plt.tight_layout()
plt.show()""",
         "Use diverging palettes (red-to-blue) with zero centered at the neutral white anchor for bipolar metrics."),

        (14, "Comparing Raw Category Counts without Population Normalization",
         "# BROKEN: Comparing raw return counts across categories\nraw_ret = df[df['returned']==1]['category'].value_counts()\n",
         "Evaluating raw return counts when Office Supplies has 2x the order volume of Technology.",
         "Falsely suggests Office Supplies has a worse return problem than Apparel due to sheer volume differences.",
         """# CORRECT: Calculate return rate as percentage of each category's total volume
cat_ret_rate = (df.groupby('category')['returned'].mean() * 100).sort_values(ascending=False)
print("Correct: Return Rate as % of Category Volume:")
display(round(cat_ret_rate, 2))""",
         "Always normalize event frequencies by the exposure base to compute true risk rates."),

        (15, "Deleting Duplicate Customer IDs Assuming They Are Data Errors",
         "# BROKEN: Dropping rows with duplicate customer_id\ndf.drop_duplicates(subset=['customer_id'])  # Destroys repeat purchase data!\n",
         "Confusing repeated entity participation with duplicate transaction logging.",
         "Erases customer lifetime value, purchase cadence, and retention history.",
         """# CORRECT: Audit exact row duplicates vs repeated customer events
exact_dupes = df.duplicated().sum()
print(f"Correct: Exact Duplicate Records = {exact_dupes}. Repeat customer rows are preserved.")""",
         "Repeat transactions are the foundation of customer analytics; never purge them without cause."),

        (16, "Plotting Raw Timestamps on Categorical Axis",
         "# BROKEN: Plotting raw hourly timestamps directly on x-axis without resampling\n",
         "Treating 17,000 distinct timestamps as individual discrete tick marks.",
         "Renders an overlapping solid black axis label bar that freezes the rendering pipeline.",
         """# CORRECT: Resample time series to regular business frequency (Daily, Weekly, Monthly)
monthly_rev = df.set_index('date').resample('ME')['sales'].sum()
print(f"Correct: Resampled to {len(monthly_rev)} monthly periods.")""",
         "Always resample high-frequency time series to an analytical cadence appropriate for visualization."),

        (17, "Dual Y-Axis with Incompatible Scales Distorting Trends",
         "# BROKEN: Plotting Sales ($10M) and Margin % (15%) on dual axes with arbitrary scales\n",
         "Manipulating dual axis bounds to visually align two unrelated trends.",
         "Creates a false impression of correlation by visually forcing curves to overlap.",
         """# CORRECT: Use two separate stacked subplots sharing the same time axis
fig, axes = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
monthly_rev.plot(ax=axes[0], color='#2980b9')
axes[0].set_ylabel("Sales ($)")
axes[0].set_title("Correct: Stacked Subplots with Shared Time Axis", fontweight='bold')
plt.tight_layout()
plt.show()""",
         "Stacked subplots prevent axis manipulation while enabling synchronized temporal comparison."),

        (18, "Interpreting Pearson Correlation on Strong U-Shaped Relationship",
         "# BROKEN: Concluding zero relationship because Pearson r == 0 on y = x^2\n",
         "Assuming Pearson correlation tests for arbitrary relationships.",
         "Pearson tests strictly for linear relationships; a perfect quadratic curve $y = x^2$ has Pearson $r \\approx 0$.",
         """# CORRECT: Inspect scatter plot and fit non-linear polynomial or tree models
x_u = np.linspace(-10, 10, 200)
y_u = x_u**2
r_linear = np.corrcoef(x_u, y_u)[0, 1]
print(f"Pearson r on Perfect Quadratic: {r_linear:.4f} (Blind to strong non-linear link!)")""",
         "Never interpret $r=0$ as independence without visual scatter verification."),

        (19, "Data Leakage: Including Post-Outcome Attributes in EDA Modeling",
         "# BROKEN: Using customer_service_refund_call to predict return probability\n",
         "Including a variable that only exists AFTER the event has occurred.",
         "Model achieves 99% accuracy in training but fails completely in production when predicting before the return occurs.",
         """# CORRECT: Filter dataset strictly to attributes available at time of checkout
checkout_features = ['sales', 'quantity', 'discount', 'category', 'customer_segment']
print(f"Correct Checkout-Time Features: {checkout_features}")""",
         "EDA must verify the temporal point-of-origin for every feature before model inclusion."),

        (20, "Simpson's Paradox: Concluding Positive Return on Discounts",
         "# BROKEN: Concluding high discounts increase profit based on aggregate correlation\n",
         "Failing to decompose correlations across categories with divergent margins.",
         "Misguides commercial strategy into expanding deep discount programs.",
         """# CORRECT: Calculate correlation stratified by product category
for cat in df['category'].unique():
    r = df[df['category']==cat]['discount'].corr(df[df['category']==cat]['profit'])
    print(f"Category {cat:15s} Discount-Profit Corr: {r:+.3f}")""",
         "Aggregate statistics can completely mask subgroup behavioral truths.")
    ]

    for qid, title, broken, prob, why, corr, interp in debugging_labs:
        cells.append(('markdown', f"""### Debugging Lab {qid}: {title}
**Broken Analysis**:
```python
{broken}
```
**Problem**: {prob}  
**Why It Is Wrong**: {why}  
**Correct Code**:
"""))
        cells.append(('code', corr))
        cells.append(('markdown', f"""**Interpretation**: {interp}
"""))

    return cells
