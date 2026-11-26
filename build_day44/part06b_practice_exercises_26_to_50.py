"""
part06b_practice_exercises_26_to_50.py - Section 58 (Exercises 26 to 50)
Covers:
- Bivariate Analysis: Exercise 26
- Multivariate Analysis: Exercises 27 to 34
- Correlation Analysis: Exercises 35 to 40
- Outlier Investigation: Exercises 41 to 45
- EDA Storytelling: Exercises 46 to 50
Every exercise includes:
1. Objective, 2. Problem, 3. Context, 4. Starter code, 5. Hint,
6. Expected result, 7. Complete solution, 8. Interpretation, 9. Common mistake, 10. Professional insight.
"""

def get_cells():
    cells = []

    cells.append(('markdown', """# Part 6B: Original Practice Exercises (26 to 50 of 50)

---

### Category C (Cont.): Bivariate Analysis (Exercise 26)
"""))

    # Exercise 26
    ex_26 = [
        (26, "Confounding Variable Simulation (Correlation != Causation)",
         "Simulate two independent features $X_1$ and $X_2$ that become strongly correlated due to a shared confounder $Z$ (e.g. Company Headcount).",
         "Synthetic confounding demonstration.",
         "# Starter code\nnp.random.seed(42)\nz = np.random.uniform(50, 1000, 500)\n",
         "Create x1 = 0.5*z + noise and x2 = 0.8*z + noise. Compute correlation between x1 and x2.",
         "High correlation (r > 0.70) between two variables that have zero direct causal relationship.",
         """rng_conf = np.random.default_rng(42)
z = rng_conf.uniform(50, 1000, 1000)  # Confounder: Company Headcount
it_budget = 500 * z + rng_conf.normal(0, 50000, 1000)  # X1: IT Budget
breaches = 0.05 * z + rng_conf.normal(0, 5, 1000)       # X2: Security Breaches

r_confounded = np.corrcoef(it_budget, breaches)[0, 1]
print(f"Spurious Correlation between IT Budget and Breaches: {r_confounded:.4f}")
assert r_confounded > 0.75""",
         "Empirically proves that two completely independent business metrics can display strong positive correlation purely due to shared exposure to company scale.",
         "Recommending cutting the IT budget to decrease security breaches based on this positive correlation.",
         "Always check for lurking scale confounders (revenue, headcount, transaction volume) before drawing policy conclusions."),
    ]

    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_26:
        cells.append(('markdown', f"""### Exercise {qid}: {title}
**Objective**: Understand confounding and observational correlation limits.  
**Problem**: {prob}  
**Context**: {ctx}  
**Starter Code**:
```python
{starter}
```
**Hint**: {hint}  
**Expected Result**: {exp}
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Statistical Interpretation**: {interp}  
**Common Mistake**: {mist}  
**Professional Insight**: {ins}
"""))

    # Exercises 27 to 34: Multivariate Analysis
    cells.append(('markdown', """---
### Category D: Multivariate Analysis (Exercises 27 to 34)
"""))

    ex_multivariate = [
        (27, "Three-Way Multi-Index Groupby on Sales, Margin & Region",
         "Perform a multi-dimensional aggregation grouping by `region` and `category` to calculate total revenue, total profit, and aggregate operating margin %.",
         "`df` master retail dataset.",
         "# Starter code\nmulti_geo_cat = None\n",
         "df.groupby(['region', 'category']).agg(...). Compute profit/sales * 100.",
         "Multi-index summary table with 20 rows.",
         """geo_cat = df.groupby(['region', 'category']).agg(
    Revenue=('sales', 'sum'),
    Profit=('profit', 'sum')
)
geo_cat['Margin_%'] = (geo_cat['Profit'] / geo_cat['Revenue']) * 100
print("=== REGION x CATEGORY FINANCIAL PROFILE (TOP 5) ===")
display(round(geo_cat.sort_values(by='Revenue', ascending=False).head(5), 2))
assert len(geo_cat) == 20""",
         "Reveals which category-region combinations generate the bulk of enterprise profits and which generate drag.",
         "Averaging row-level margins across categories instead of aggregating totals first.",
         "Senior leaders make regional resource allocation decisions based on regional-category matrices."),

        (28, "Simpson's Paradox in Category Discount Regimes",
         "Demonstrate how an aggregate positive correlation between two features can invert when stratified across categories.",
         "Synthetic Simpson's Paradox demonstration.",
         "# Starter code\nsim_df = None\n",
         "Create two groups where within-group slope is negative, but group 2 has higher x and y, creating positive overall slope.",
         "Overall correlation positive, subgroup correlations negative.",
         """rng_s = np.random.default_rng(42)
# Subgroup A (High baseline, negative slope)
xA = rng_s.uniform(10, 30, 200)
yA = 100 - 1.5 * xA + rng_s.normal(0, 2, 200)
# Subgroup B (Low baseline, negative slope)
xB = rng_s.uniform(30, 60, 200)
yB = 180 - 1.5 * xB + rng_s.normal(0, 2, 200)

df_sp = pd.DataFrame({'x': np.concatenate([xA, xB]), 
                      'y': np.concatenate([yA, yB]), 
                      'group': ['A']*200 + ['B']*200})

r_overall = df_sp['x'].corr(df_sp['y'])
r_grpA = df_sp[df_sp['group']=='A']['x'].corr(df_sp[df_sp['group']=='A']['y'])
r_grpB = df_sp[df_sp['group']=='B']['x'].corr(df_sp[df_sp['group']=='B']['y'])

print(f"Overall Population Correlation : {r_overall:+.3f} (POSITIVE!)")
print(f"Within Subgroup A Correlation  : {r_grpA:+.3f} (NEGATIVE)")
print(f"Within Subgroup B Correlation  : {r_grpB:+.3f} (NEGATIVE)")
assert r_overall > 0 and r_grpA < 0 and r_grpB < 0""",
         "Simpson's Paradox: Aggregate trend reverses when data is partitioned into meaningful underlying subgroups.",
         "Trusting global correlation coefficients without testing for group-level sign inversions.",
         "Always segment your correlation analyses across core business categories and customer cohorts."),

        (29, "Multi-Attribute Relational Scatter with 4 Visual Dimensions",
         "Plot `sales` (X), `profit` (Y), `discount` (Color), and `quantity` (Size) on a 1,000-row sample to inspect 4 attributes simultaneously.",
         "`df` sampled subset.",
         "# Starter code\nfig, ax = plt.subplots(figsize=(10, 5))\n",
         "Use sns.scatterplot with x='sales', y='profit', hue='discount', size='quantity'.",
         "4-dimensional relational plot.",
         """fig, ax = plt.subplots(figsize=(11, 5))
sub_4d = df.sample(1000, random_state=42)
scatter = sns.scatterplot(data=sub_4d, x='sales', y='profit', hue='discount', 
                          size='quantity', sizes=(20, 150), palette='viridis', alpha=0.7, ax=ax)
ax.axhline(0, color='red', linestyle='--', lw=1)
ax.set_title("4D Multivariate Analysis: Sales, Profit, Discount (Hue), Quantity (Size)", fontsize=11, fontweight='bold')
ax.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.show()
assert len(sub_4d) == 1000""",
         "Visualizes interactions between volume, revenue, discounting, and net profit in a single pane.",
         "Overcrowding the chart with 100,000 points, turning the canvas into a solid opaque blur.",
         "Sampling is an essential visualization technique for large datasets to avoid overplotting."),

        (30, "Multi-Index Pivot Table for Channel-Category Margin Heatmap",
         "Build a pivot table computing the profit margin % across all combinations of `category` and `sales_channel`.",
         "`df` master retail dataset.",
         "# Starter code\nmargin_pivot = None\n",
         "Pivot sum of profit and sales. Compute margin as profit/sales * 100.",
         "Pivot table displaying margin % for every category-channel pair.",
         """prof_piv = df.pivot_table(index='category', columns='sales_channel', values='profit', aggfunc='sum')
sales_piv = df.pivot_table(index='category', columns='sales_channel', values='sales', aggfunc='sum')
margin_matrix = (prof_piv / sales_piv) * 100
print("=== OPERATING MARGIN MATRIX (%) ===")
display(round(margin_matrix, 2))
assert margin_matrix.shape == (4, 3)""",
         "Provides a comprehensive commercial health grid across product categories and distribution channels.",
         "Computing mean of margin percentages, which assigns equal weight to $10 orders and $10,000 orders.",
         "Channel profitability matrices identify which business divisions require immediate operational turnaround."),

        (31, "Feature Interaction Ratio: Discount-to-Freight Burden",
         "Create an interaction ratio `discount_freight_ratio = (discount * sales) / shipping_cost` and evaluate its correlation with profit.",
         "`df` master retail dataset.",
         "# Starter code\ndf_feat = df[['sales', 'discount', 'shipping_cost', 'profit']].dropna().copy()\n",
         "Compute ratio and measure Pearson and Spearman correlation with profit.",
         "Correlation coefficients quantifying the combined drag of discounting and freight.",
         """df_feat = df[['sales', 'discount', 'shipping_cost', 'profit']].dropna().copy()
df_feat['promo_dollar_loss'] = df_feat['discount'] * df_feat['sales']
df_feat['promo_freight_interaction'] = df_feat['promo_dollar_loss'] / (df_feat['shipping_cost'] + 1.0)
r_p = df_feat['promo_freight_interaction'].corr(df_feat['profit'], method='pearson')
r_s = df_feat['promo_freight_interaction'].corr(df_feat['profit'], method='spearman')
print(f"Interaction Correlation with Profit -> Pearson: {r_p:.3f} | Spearman: {r_s:.3f}")
assert r_s < 0.0
assert -1.0 <= r_s <= 1.0""",
         "Engineering compound interaction ratios captures non-linear compounding effects between promotional expense and logistics.",
         "Feeding raw features into linear models without testing interaction ratios.",
         "Composite financial risk ratios often serve as powerful inputs for automated credit and margin scoring engines."),

        (32, "Within-Group Z-Score Transformation as a Normalizer",
         "Calculate the group-relative Z-score of `sales` within each `category` and confirm each group has mean ~0 and std ~1.",
         "`df[['category', 'sales']]`",
         "# Starter code\ndf_z = df[['category', 'sales']].copy()\n",
         "Groupby 'category' and apply transform(lambda s: (s - s.mean()) / s.std()).",
         "Standardized scores with mean ~0.0 and std ~1.0 within each category.",
         """df_z = df[['category', 'sales']].copy()
cat_m = df_z.groupby('category')['sales'].transform('mean')
cat_s = df_z.groupby('category')['sales'].transform('std')
df_z['sales_local_z'] = (df_z['sales'] - cat_m) / cat_s

z_checks = df_z.groupby('category')['sales_local_z'].agg(['mean', 'std'])
print("=== WITHIN-CATEGORY NORMALIZED Z-SCORE CHECKS ===")
display(round(z_checks, 4))
assert np.allclose(z_checks['mean'], 0, atol=1e-3)
assert np.allclose(z_checks['std'], 1, atol=1e-3)""",
         "Normalizes out baseline price scale differences across categories, allowing fair anomaly detection across heterogeneous lines.",
         "Using global standard deviation to standardize multi-category transaction datasets.",
         "Group-relative features allow downstream gradient descent algorithms to converge faster without category scale distortion."),

        (33, "Faceted Distribution Inspection across Customer Segments",
         "Calculate the 25th, 50th, and 75th percentiles of `sales` separately for each `customer_segment`.",
         "`df[['customer_segment', 'sales']]`",
         "# Starter code\nseg_quantiles = None\n",
         "Groupby 'customer_segment'['sales'].quantile([0.25, 0.5, 0.75]).unstack().",
         "Table of quartiles per customer tier.",
         """seg_quantiles = df.groupby('customer_segment')['sales'].quantile([0.25, 0.50, 0.75]).unstack()
seg_quantiles.columns = ['Q1 (P25)', 'Median (P50)', 'Q3 (P75)']
seg_quantiles['IQR'] = seg_quantiles['Q3 (P75)'] - seg_quantiles['Q1 (P25)']
print("=== SALES DISTRIBUTION QUANTILES BY SEGMENT ===")
display(round(seg_quantiles, 2))
assert len(seg_quantiles) == 3""",
         "Proves whether high-tier segments differ by baseline median order size or simply by right-tail volatility.",
         "Assuming the top segment has a vastly higher median without checking quantiles.",
         "Corporate and Home Office often share similar medians with Consumers, but exhibit much wider IQRs due to bulk orders."),

        (34, "Cohort Retention Analysis: Monthly Transacting Base",
         "Calculate the number of unique active customers transacting in each quarter across 2024 and 2025.",
         "`df[['customer_id', 'date']]`",
         "# Starter code\nquarterly_active = None\n",
         "Create a Year-Quarter period column and compute nunique() of customer_id.",
         "Quarterly active customer counts.",
         """df_cohort = df[['customer_id', 'date']].copy()
df_cohort['Quarter'] = df_cohort['date'].dt.to_period('Q')
quarterly_active = df_cohort.groupby('Quarter')['customer_id'].nunique()
print("=== UNIQUE ACTIVE CUSTOMERS BY QUARTER ===")
for q, cnt in quarterly_active.items():
    print(f"  {q}: {cnt:,} unique buyers")
assert len(quarterly_active) == 8""",
         "Tracks repeat engagement over time, verifying the sustained vitality of the active customer base.",
         "Confusing total transaction count with unique active customer count.",
         "Active buyer retention over multi-year horizons is the primary valuation driver for subscription and retail firms.")
    ]

    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_multivariate:
        cells.append(('markdown', f"""### Exercise {qid}: {title}
**Objective**: Master multivariate interactions, group normalization, and faceting.  
**Problem**: {prob}  
**Context**: {ctx}  
**Starter Code**:
```python
{starter}
```
**Hint**: {hint}  
**Expected Result**: {exp}
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Statistical Interpretation**: {interp}  
**Common Mistake**: {mist}  
**Professional Insight**: {ins}
"""))

    # Exercises 35 to 40: Correlation Analysis
    cells.append(('markdown', """---
### Category E: Correlation Analysis (Exercises 35 to 40)
"""))

    ex_correlation = [
        (35, "Top Redundant Feature Pairs Extraction",
         "Write a function to extract all numerical feature pairs with absolute Pearson correlation $|r| > 0.80$, excluding self-correlations.",
         "`df` numerical features.",
         "# Starter code\nhighly_correlated_pairs = []\n",
         "Iterate over upper triangle of df.corr().",
         "List of highly collinear pairs.",
         """corr_matrix = df.select_dtypes(include=[np.number]).corr().abs()
high_pairs = []
cols = corr_matrix.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        col1, col2 = cols[i], cols[j]
        val = corr_matrix.loc[col1, col2]
        if val > 0.80:
            high_pairs.append((col1, col2, round(val, 4)))

print(f"Feature Pairs with |r| > 0.80: {high_pairs}")
assert ('sales', 'cost') in [(p[0], p[1]) for p in high_pairs] or ('cost', 'sales') in [(p[0], p[1]) for p in high_pairs]""",
         "Identifies severe multicollinearity (e.g. `sales` vs `cost`), warning modelers against including both in unregularized regressions.",
         "Failing to filter out diagonal self-correlations (r=1.0) and duplicate bidirectional pairs.",
         "Multicollinear predictors inflate standard errors and destabilize coefficient interpretations in linear models."),

        (36, "Correlation Sensitivity to Heavy-Tailed Outliers",
         "Inject 5 extreme leverage points into a copy of `sales` and `profit` and measure the distortion of the Pearson correlation coefficient.",
         "`df[['sales', 'profit']]`",
         "# Starter code\ndf_sens = df[['sales', 'profit']].dropna().head(1000).copy()\n",
         "Compute baseline r. Inject 5 points with x=100,000, y=-50,000 and recompute r.",
         "Severe shift in Pearson r, demonstrating vulnerability to extreme leverage points.",
         """df_sens = df[['sales', 'profit']].dropna().head(1000).copy()
r_base = df_sens['sales'].corr(df_sens['profit'])
# Inject extreme leverage outliers
outliers = pd.DataFrame({'sales': [100000, 120000, 150000, 200000, 250000],
                         'profit': [-80000, -90000, -120000, -150000, -200000]})
df_corrupted = pd.concat([df_sens, outliers], ignore_index=True)
r_corrupted = df_corrupted['sales'].corr(df_corrupted['profit'])
print(f"Baseline Correlation  : {r_base:+.4f}")
print(f"Corrupted Correlation : {r_corrupted:+.4f}")
assert r_corrupted < r_base - 0.20""",
         "Pearson correlation is fundamentally non-robust: a mere 5 extreme leverage points can flip or collapse the metric.",
         "Relying solely on Pearson correlation without inspecting scatter plots for influential leverage points.",
         "Always calculate Spearman rank correlation alongside Pearson to verify outlier resistance."),

        (37, "Partial Correlation Formulation: Controlling for Scale",
         "Calculate the partial correlation between `profit` and `shipping_cost` while controlling for order `quantity`.",
         "`df[['profit', 'shipping_cost', 'quantity']]`",
         "# Starter code\npartial_corr = 0.0\n",
         "Formula: r_xy_z = (r_xy - r_xz * r_yz) / sqrt((1 - r_xz^2) * (1 - r_yz^2)).",
         "Partial correlation coefficient netting out quantity.",
         """sub = df[['profit', 'shipping_cost', 'quantity']].dropna()
r_xy = sub['profit'].corr(sub['shipping_cost'])
r_xz = sub['profit'].corr(sub['quantity'])
r_yz = sub['shipping_cost'].corr(sub['quantity'])

partial_corr = (r_xy - r_xz * r_yz) / (np.sqrt(1 - r_xz**2) * np.sqrt(1 - r_yz**2))
print(f"Raw Correlation (Profit vs Shipping)       : {r_xy:.4f}")
print(f"Partial Correlation (Controlling Quantity) : {partial_corr:.4f}")
assert -1.0 <= partial_corr <= 1.0""",
         "Removes the common effect of transaction scale (quantity) from the relationship between profit and logistics fees.",
         "Assuming the raw bivariate correlation accurately reflects the isolated relationship between two features.",
         "Partial correlations form the mathematical foundation of graphical models and causal path discovery."),

        (38, "Rank Invariance under Monotonic Exponential Warping",
         "Prove that applying an exponential transformation $Y = \\exp(X / 1000)$ preserves Spearman rank correlation while altering Pearson.",
         "`df[['sales', 'cost']]`",
         "# Starter code\ndf_warp = df[['sales', 'cost']].head(1000).copy()\n",
         "Compute Pearson and Spearman before and after transforming sales.",
         "Spearman correlation remains identical; Pearson correlation shifts.",
         """df_warp = df[['sales', 'cost']].head(1000).copy()
r_p_orig = df_warp['sales'].corr(df_warp['cost'], method='pearson')
r_s_orig = df_warp['sales'].corr(df_warp['cost'], method='spearman')

df_warp['sales_warp'] = np.exp(df_warp['sales'] / 5000.0)
r_p_warp = df_warp['sales_warp'].corr(df_warp['cost'], method='pearson')
r_s_warp = df_warp['sales_warp'].corr(df_warp['cost'], method='spearman')

print(f"Pearson Correlation  : Original = {r_p_orig:.4f} | Warped = {r_p_warp:.4f}")
print(f"Spearman Correlation : Original = {r_s_orig:.4f} | Warped = {r_s_warp:.4f}")
assert np.isclose(r_s_orig, r_s_warp, atol=1e-4)""",
         "Spearman correlation is strictly rank-based, making it completely invariant under any strictly increasing monotonic transformation.",
         "Believing that monotonic transformations (e.g. log, exp, square root) alter rank orderings.",
         "Rank preservation makes Spearman correlation the preferred exploratory metric when feature scales are arbitrary."),

        (39, "Target Feature Correlation Ranking Engine",
         "Generate a sorted table ranking all numerical attributes by their correlation with the continuous outcome `profit`.",
         "`df` numerical features.",
         "# Starter code\ntarget_corr_table = None\n",
         "Compute df.corr()['profit'].sort_values().",
         "Sorted correlation series from most negative to most positive.",
         """num_cols = df.select_dtypes(include=[np.number]).columns
profit_corrs = df[num_cols].corr()['profit'].drop('profit').sort_values()
print("=== NUMERICAL CORRELATIONS WITH PROFIT ===")
for col, val in profit_corrs.items():
    print(f"  {col:18s}: {val:+.3f}")
assert 'discount' in profit_corrs.index""",
         "Identifies which features share the strongest linear relationship with the business bottom line.",
         "Assuming features with near-zero linear correlation are useless, ignoring strong non-linear relationships.",
         "Target correlation ranking is a standard first pass for linear feature screening."),

        (40, "Cross-Correlation of Daily Sales and Daily Returns",
         "Compute the Pearson correlation between daily aggregate sales volume and daily return counts across the 2-year horizon.",
         "`df[['date', 'sales', 'returned']]`",
         "# Starter code\ndaily_corr = 0.0\n",
         "Resample daily, sum sales, sum returned, compute .corr().",
         "Positive correlation indicating that return volume tracks sales volume.",
         """daily_agg = df.set_index('date').resample('D').agg({'sales': 'sum', 'returned': 'sum'})
daily_corr = daily_agg['sales'].corr(daily_agg['returned'])
print(f"Daily Correlation between Sales Volume and Return Volume: {daily_corr:.4f}")
assert daily_corr > 0.40""",
         "Confirms that return volume is primarily driven by macro order volume rather than isolated return crisis events.",
         "Evaluating raw returns without normalizing by daily transaction volume.",
         "Logistics teams must staff reverse fulfillment centers proportional to sales volume with a 7-14 day shipping lag.")
    ]

    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_multivariate:
        pass # already appended above
    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_correlation:
        cells.append(('markdown', f"""### Exercise {qid}: {title}
**Objective**: Master correlation diagnostics, multicollinearity, and invariance principles.  
**Problem**: {prob}  
**Context**: {ctx}  
**Starter Code**:
```python
{starter}
```
**Hint**: {hint}  
**Expected Result**: {exp}
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Statistical Interpretation**: {interp}  
**Common Mistake**: {mist}  
**Professional Insight**: {ins}
"""))

    # Exercises 41 to 45: Outlier Investigation
    cells.append(('markdown', """---
### Category F: Outlier Investigation (Exercises 41 to 45)
"""))

    ex_outlier = [
        (41, "Isolation of High-Ticket B2B Commercial Buyers",
         "Filter and profile all transactions where `quantity` > 75 units, reporting total revenue, total profit, and dominant category.",
         "`df` master retail dataset.",
         "# Starter code\nb2b_txns = None\n",
         "Filter df[df['quantity'] > 75].",
         "Summary of B2B transactions.",
         """b2b = df[df['quantity'] > 75]
print(f"B2B Bulk Purchases Count: {len(b2b)}")
print(f"Total B2B Revenue: ${b2b['sales'].sum():,.2f}")
print(f"Total B2B Profit : ${b2b['profit'].sum():,.2f}")
print("Category Breakdown:")
print(b2b['category'].value_counts())
assert len(b2b) > 20""",
         "Identifies a distinct high-volume B2B cohort that operates with different economics than regular retail consumers.",
         "Deleting these records as 'erroneous outliers' when they represent high-value commercial accounts.",
         "Specialized commercial segments require separate pricing models and dedicated B2B sales pipelines."),

        (42, "Catastrophic Promotional Loss Leader Audit",
         "Identify all transactions generating a loss worse than -$500 and determine their average discount and category distribution.",
         "`df` master retail dataset.",
         "# Starter code\nloss_leaders = None\n",
         "Filter df[df['profit'] < -500]. Compute mean discount and category value counts.",
         "Summary of catastrophic loss transactions.",
         """losses = df[df['profit'] < -500]
print(f"Severe Loss Transactions (Profit < -$500): {len(losses)}")
print(f"Average Discount on Severe Losses: {losses['discount'].mean()*100:.1f}%")
print("Categories Driving Severe Losses:"); print(losses['category'].value_counts())
assert len(losses) > 10
assert losses['discount'].mean() > 0.50""",
         "Proves that extreme loss outliers are driven by deep discounts (>50%) on expensive Technology inventory.",
         "Assuming negative profits are caused by data recording glitches rather than valid promotional campaigns.",
         "Promotional loss-leaders must have hard order quantity ceilings to prevent massive margin leakage."),

        (43, "Within-Category IQR Anomaly Flagging",
         "Write a function to identify transactions that exceed 3 * IQR above Q3 strictly within their own product category.",
         "`df[['category', 'sales']]`",
         "# Starter code\ndef find_category_iqr_outliers(data):\n    pass\n",
         "Group by category, calculate Q1, Q3, IQR, and filter sales > Q3 + 3*IQR.",
         "Dataframe of category-relative extreme outliers.",
         """def find_category_iqr_outliers(data):
    outliers_list = []
    for cat, group in data.groupby('category'):
        q1, q3 = group['sales'].quantile([0.25, 0.75])
        iqr = q3 - q1
        upper_bound = q3 + 3.0 * iqr
        cat_outliers = group[group['sales'] > upper_bound]
        outliers_list.append(cat_outliers)
    return pd.concat(outliers_list)

cat_outliers_df = find_category_iqr_outliers(df)
print(f"Category-Relative Extreme Outliers: {len(cat_outliers_df):,}")
print("Outliers by Category:")
print(cat_outliers_df['category'].value_counts())
assert len(cat_outliers_df) > 100""",
         "Detects extreme anomalies relative to local category baselines, capturing rare Office Supplies transactions that global filters miss.",
         "Using an unstratified global threshold that only flags Technology items as outliers.",
         "Segmented anomaly detection ensures fair risk monitoring across high-ticket and low-ticket catalogs."),

        (44, "Outlier Impact on Location Metrics (Mean vs Median Drift)",
         "Measure the absolute drift between mean and median for `sales` and `profit` across the entire dataset.",
         "`df[['sales', 'profit']]`",
         "# Starter code\nsales_drift = 0.0\nprofit_drift = 0.0\n",
         "Compute abs(mean - median) / median * 100.",
         "Percentage drift values illustrating sensitivity to skewed tails.",
         """s_mean, s_med = df['sales'].mean(), df['sales'].median()
p_mean, p_med = df['profit'].mean(), df['profit'].median()
s_drift = abs(s_mean - s_med) / s_med * 100
p_drift = abs(p_mean - p_med) / abs(p_med) * 100
print(f"Sales  -> Mean: ${s_mean:.2f} | Median: ${s_med:.2f} | Drift: {s_drift:.1f}%")
print(f"Profit -> Mean: ${p_mean:.2f} | Median: ${p_med:.2f} | Drift: {p_drift:.1f}%")
assert s_drift > 20.0""",
         "Massive drift between mean and median indicates that reporting only the arithmetic mean misleads business decision makers.",
         "Reporting the mean as the 'typical' customer order value when median represents the 50th percentile reality.",
         "In professional reporting, always present median and IQR alongside mean and standard deviation for skewed metrics."),

        (45, "Impact of Trimming Top 1% of Orders on Portfolio Revenue",
         "Calculate what percentage of total company revenue is generated by the top 1% of transactions.",
         "`df['sales']`",
         "# Starter code\ntop1_pct_revenue_share = 0.0\n",
         "Find 99th percentile of sales. Sum sales >= p99, divide by total sales.",
         "Percentage share (~8-15%).",
         """p99 = df['sales'].quantile(0.99)
top1_sales = df[df['sales'] >= p99]['sales'].sum()
total_sales = df['sales'].sum()
top1_share = (top1_sales / total_sales) * 100
print(f"99th Percentile Sales Threshold: ${p99:,.2f}")
print(f"Total Revenue from Top 1% Orders: ${top1_sales:,.2f}")
print(f"Share of Enterprise Revenue Generated by Top 1%: {top1_share:.2f}%")
assert top1_share > 5.0""",
         "Demonstrates Pareto-like revenue concentration where a tiny fraction of transactions dictates overall corporate cash flow.",
         "Deleting the top 1% of transactions during preprocessing, effectively throwing away a significant share of revenue.",
         "Recognizing extreme concentrations prevents modelers from discarding the most commercially critical transactions.")
    ]

    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_outlier:
        cells.append(('markdown', f"""### Exercise {qid}: {title}
**Objective**: Master outlier diagnostics, local context, and business implications.  
**Problem**: {prob}  
**Context**: {ctx}  
**Starter Code**:
```python
{starter}
```
**Hint**: {hint}  
**Expected Result**: {exp}
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Statistical Interpretation**: {interp}  
**Common Mistake**: {mist}  
**Professional Insight**: {ins}
"""))

    # Exercises 46 to 50: EDA Storytelling
    cells.append(('markdown', """---
### Category G: EDA Storytelling & Executive Synthesis (Exercises 46 to 50)
"""))

    ex_storytelling = [
        (46, "Translating Statistical Skewness into Operational Risk",
         "Convert a positive skewness of +4.2 in shipping cost into an executive operational risk summary.",
         "Supply chain freight variance.",
         "# Starter code\nrisk_narrative = ''\n",
         "Frame positive skew in terms of unbudgeted freight spikes and long-distance fulfillment.",
         "Executive summary explaining the financial risk of heavy-tailed shipping costs.",
         """risk_narrative = (
    "EXECUTIVE RISK ALERT: While median shipping cost is stable at $8.50 per order, the distribution exhibits "
    "heavy-tailed positive skewness (+4.2). The top 5% of orders incur freight surcharges exceeding $45.00, "
    "driven by bulky furniture shipments and cross-country expedited deliveries. This operational variance creates "
    "unbudgeted fulfillment drag of approximately $340,000 annually. We recommend establishing regional fulfillment "
    "hubs and passing freight surcharges to orders exceeding standard weight thresholds."
)
print(risk_narrative)
assert len(risk_narrative) > 200""",
         "Translates abstract mathematical moments (skewness = 4.2) into concrete dollarized business exposure and actionable logistics strategy.",
         "Telling an executive 'the skewness of shipping cost is 4.2', which provides zero actionable context.",
         "Executives fund operational solutions when data scientists translate statistical parameters into risk dollars."),

        (47, "Crafting an Executive Narrative on Discount Governance",
         "Draft an executive briefing note explaining the margin collapse observed at discounts above 35%.",
         "Promotional margin elasticity.",
         "# Starter code\nbriefing_note = ''\n",
         "Contrast full-price margin with deep-discount losses and propose a discount authorization workflow.",
         "Structured executive brief with findings, evidence, and policy recommendation.",
         """briefing_note = (
    "STRATEGIC PRICING DIRECTIVE: Empirical analysis of 100,000 transactions reveals a severe structural margin cliff. "
    "Orders discounted below 25% maintain healthy net margins of 18-24%. However, when promotional discounts cross 35%, "
    "average profit collapses into negative territory (-$24.50/order), worsening to -$148/order on electronics past 50%. "
    "Deep discounting currently accounts for $620,000 in unnecessary EBITDA leakage. We recommend implementing automated "
    "system controls requiring Regional VP sign-off for any discount exceeding 30%."
)
print(briefing_note)
assert 'EBITDA' in briefing_note""",
         "Connects empirical discount bins to corporate margin governance and automated pricing controls.",
         "Framing the analysis as an academic observation rather than an urgent commercial policy decision.",
         "A great data analyst does not stop at finding a problem; they propose the operational mechanism to fix it."),

        (48, "Communicating Reverse Logistics Costs to Supply Chain Leaders",
         "Draft an analytical memo explaining the 18.2% return rate in Apparel and its impact on working capital.",
         "Omnichannel reverse logistics.",
         "# Starter code\nlogistics_memo = ''\n",
         "Highlight return volume, restock delays, reverse freight, and sizing guidance.",
         "Strategic memo addressing apparel return rates.",
         """logistics_memo = (
    "SUPPLY CHAIN MEMO: Apparel return rates currently stand at 18.2% (vs 5.1% in Technology), with Online orders "
    "driving 72% of all return volume. Reverse freight handling and inspection delays tie up $1.1M in seasonal "
    "working capital. Sizing inconsistency is the primary driver of multi-size purchasing. We recommend integrating "
    "virtual sizing tools on the e-commerce storefront and introducing instant-exchange incentives to preserve net revenue."
)
print(logistics_memo)
assert 'Apparel' in logistics_memo""",
         "Combines return percentages, working capital impact, and front-end merchandising solutions.",
         "Treating return rates as purely a customer service issue rather than a supply chain and working capital liability.",
         "Reverse logistics in e-commerce costs an average of 30% of original item value; reducing returns directly expands EBITDA."),

        (49, "Formulating Testable Hypotheses from Q4 Seasonality",
         "Formulate two testable business hypotheses based on the observed 115% surge in Q4 holiday sales.",
         "Time series seasonal acceleration.",
         "# Starter code\nhypotheses = []\n",
         "Propose specific A/B tests or operational inventory policies.",
         "Two testable hypotheses with defined success metrics.",
         """hypotheses = [
    "H1: Pre-positioning top 20% high-velocity holiday inventory in regional 3PL facilities by October 15 will reduce peak shipping fees by 14% without increasing stockouts.",
    "H2: Replacing blanket promotional discounts with bundled gift-set packaging during Black Friday will sustain average order margins above 20% while matching prior-year gross volume."
]
for h in hypotheses:
    print(h)
assert len(hypotheses) == 2""",
         "Translates seasonal time-series observations into controlled, testable operational experiments.",
         "Stating obvious platitudes like 'sales will go up in December so we should sell more'.",
         "Hypotheses must be falsifiable and tied to clear operational levers and measurable KPIs."),

        (50, "Synthesizing the Complete EDA into an Executive Dashboard Vision",
         "Define the 4 primary KPIs and 4 interactive drill-downs for an enterprise executive EDA monitoring cockpit.",
         "Business intelligence dashboard strategy.",
         "# Starter code\nkpis = []\ndrill_downs = []\n",
         "List 4 core financial/operational KPIs and 4 dimensional filters.",
         "Executive dashboard specification.",
         """kpis = [
    "Net Operating Margin % (Target: >15%)",
    "Return Friction Rate % (Target: <8%)",
    "Negative-Margin Order Volume (Target: <2%)",
    "Customer Net Promoter Index (Target: >+20)"
]
drill_downs = [
    "Geography (Region & City)",
    "Product Taxonomy (Category & Sub-Category)",
    "Sales Channel (Online, In-Store, App)",
    "Customer Tier (Consumer, Corporate, Home Office)"
]
print("EXECUTIVE COCKPIT SPECIFICATION:")
print("Core Metrics:")
for k in kpis: print(f"  * {k}")
print("Dimensional Slicers:")
for d in drill_downs: print(f"  * {d}")
assert len(kpis) == 4 and len(drill_downs) == 4""",
         "Concludes the exploratory investigation by specifying the permanent monitoring instrumentation needed by senior leadership.",
         "Creating a dashboard with 40 unorganized metrics that overwhelms users with cognitive overload.",
         "The ultimate goal of EDA is to graduate proven analytical metrics into operational production dashboards.")
    ]

    for qid, title, prob, ctx, starter, hint, exp, sol, interp, mist, ins in ex_storytelling:
        cells.append(('markdown', f"""### Exercise {qid}: {title}
**Objective**: Master executive communication, narrative structuring, and hypothesis formulation.  
**Problem**: {prob}  
**Context**: {ctx}  
**Starter Code**:
```python
{starter}
```
**Hint**: {hint}  
**Expected Result**: {exp}
"""))
        cells.append(('code', sol))
        cells.append(('markdown', f"""**Statistical Interpretation**: {interp}  
**Common Mistake**: {mist}  
**Professional Insight**: {ins}
"""))

    return cells
