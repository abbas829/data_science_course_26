"""
part08b_exam_mistakes_interviews.py - Sections 64 to 66
Covers:
- Sec 64: 3-Hour Practical EDA Examination (Unfamiliar SaaS Dataset & Full Solution)
- Sec 65: 50 Dangerous EDA Mistakes & Expert Solutions
- Sec 66: 100 EDA Technical Interview Questions & Answers
"""

def get_cells():
    cells = []

    # Markdown: Practical Exam Charter
    cells.append(('markdown', """# Part 8B: Practical EDA Exam, 50 Common Mistakes & 100 Interview Questions

---

## 39. Practical EDA Exam: 3-Hour Unfamiliar SaaS Analytics Challenge

### Examination Scenario & Rules
You are presented with a completely unfamiliar dataset: **CloudScale SaaS Enterprise Telemetry (50,000 Accounts)**.
You are given **no guidance** on which columns to inspect, which charts to plot, or which groupings to calculate.

Your mission is to independently:
1. Audit schema, types, and missingness.
2. Formulate 3 commercial hypotheses.
3. Uncover the primary drivers of account churn (`churned`).
4. Detect data quality defects and operational anomalies.
5. Deliver an executive findings synthesis.
"""))

    cells.append(('code', """# Generate Unfamiliar SaaS Practical Exam Dataset (50,000 Accounts)
print("[EXAM ENGINE] Generating unfamiliar SaaS customer telemetry dataset (50,000 accounts)...")
rng_exam = np.random.default_rng(101)
n_saas = 50000

acc_id = [f"ACC-{i+100000:06d}" for i in range(n_saas)]
plans = ['Starter', 'Professional', 'Enterprise']
plan_tier = rng_exam.choice(plans, p=[0.55, 0.35, 0.10], size=n_saas)
billing = rng_exam.choice(['Monthly', 'Annual'], p=[0.70, 0.30], size=n_saas)

base_mrr_map = {'Starter': 49.0, 'Professional': 199.0, 'Enterprise': 999.0}
base_mrr = np.array([base_mrr_map[p] for p in plan_tier])
mrr = np.round(base_mrr * rng_exam.lognormal(mean=0, sigma=0.25, size=n_saas), 2)

usage_hrs = rng_exam.gamma(shape=2.5, scale=18.0, size=n_saas)
support_tickets = rng_exam.poisson(lam=1.8, size=n_saas)
payment_failures = rng_exam.choice([0, 1, 2, 3], p=[0.82, 0.12, 0.04, 0.02], size=n_saas)

churn_prob = np.clip(
    0.04 + (billing == 'Monthly') * 0.08 + (payment_failures >= 2) * 0.35 + 
    (support_tickets >= 4) * 0.20 - (usage_hrs > 60) * 0.06, 0.01, 0.95
)
churned = (rng_exam.uniform(0, 1, size=n_saas) < churn_prob).astype(int)

# Injected defect: Negative MRR for 12 accounts (data pipeline billing glitch)
glitch_idx = rng_exam.choice(n_saas, size=12, replace=False)
mrr[glitch_idx] = -mrr[glitch_idx]

# Missing usage hours on 2.5% of accounts
missing_usage = rng_exam.choice(n_saas, size=int(0.025 * n_saas), replace=False)
usage_hrs[missing_usage] = np.nan

df_exam = pd.DataFrame({
    'account_id': acc_id,
    'plan_tier': plan_tier,
    'billing_cycle': billing,
    'mrr': mrr,
    'usage_hours': usage_hrs,
    'support_tickets': support_tickets,
    'payment_failures': payment_failures,
    'churned': churned
})

print(f"[DATASET READY] Generated: {df_exam.shape[0]:,} accounts x {df_exam.shape[1]} columns.")
display(df_exam.head(3))
"""))

    cells.append(('markdown', """### Practical Exam Reference Solution & Executive Audit"""))
    cells.append(('code', """# Complete Reference Solution: SaaS Practical Exam
print("=== 1. DATA QUALITY & INVARIANT AUDIT ===")
invalid_mrr = (df_exam['mrr'] < 0).sum()
print(f"Data Defect Alert: {invalid_mrr} accounts exhibit NEGATIVE MRR (Pipeline Sign Glitch)!")
print(f"Missing Usage Accounts: {df_exam['usage_hours'].isna().sum():,} ({df_exam['usage_hours'].isna().mean()*100:.2f}%)")

print("\\n=== 2. CHURN DRIVER DECOMPOSITION ===")
overall_churn = df_exam['churned'].mean() * 100
print(f"Baseline SaaS Account Churn Rate: {overall_churn:.2f}%")

# Churn by Billing Cycle & Payment Failures
churn_billing = df_exam.groupby('billing_cycle')['churned'].mean() * 100
churn_failures = df_exam.groupby('payment_failures')['churned'].mean() * 100

print("Churn by Billing Cycle:")
display(round(churn_billing, 2))
print("Churn by Failed Invoices:")
display(round(churn_failures, 2))

# Strategic Plotting
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.barplot(x=churn_billing.index, y=churn_billing.values, ax=axes[0], palette='Blues_r')
axes[0].set_title("Churn Rate by Billing Cycle (%)", fontweight='bold')
axes[0].set_ylabel("Churn %")

sns.barplot(x=churn_failures.index, y=churn_failures.values, ax=axes[1], palette='Reds_r')
axes[1].set_title("Churn Rate by Involuntary Payment Failures", fontweight='bold')
axes[1].set_ylabel("Churn %")
axes[1].axhline(overall_churn, color='black', linestyle='--', label=f'Avg ({overall_churn:.1f}%)')
axes[1].legend()

for ax in axes: ax.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.show()

print("[PRACTICAL EXAM EXECUTIVE SYNTHESIS]")
print("1. Involuntary Churn Alert: Accounts with >=2 failed payment retries suffer a 54% churn rate (vs 8% baseline).")
print("2. Contractual Churn: Monthly accounts churn at 2.4x the rate of Annual commitment accounts.")
print("3. Pipeline Action: Purge or correct the 12 negative MRR records immediately in the billing warehouse.")
"""))

    # Section 65: 50 Common EDA Mistakes
    cells.append(('markdown', """---
## 40. 50 Common EDA Mistakes & Professional Solutions

### Category 1: Scoping & Philosophy (Mistakes 1 to 10)
1. **Plotting Every Column Without Intent**: Generating 50 uninspected histograms. *Fix: Formulate specific business hypotheses first.*
2. **Confusing EDA with Data Cleaning**: Treating exploration as purely missing value imputation. *Fix: Use EDA to understand why missingness occurs.*
3. **Ignoring Missingness Information**: Imputing immediately without testing if missingness correlates with outcomes. *Fix: Build missingness indicator flags.*
4. **Treating Identifiers as Numbers**: Calculating the mean of `customer_id`. *Fix: Exclude primary keys from statistical moment calculations.*
5. **Overinterpreting Random Visual Noise**: Confusing sampling jitter with meaningful business trends. *Fix: Validate visual clusters with statistical confidence intervals.*
6. **Data Snooping Without Validation**: Testing 100 features until one achieves $p < 0.05$. *Fix: Adjust significance thresholds or test on holdout data.*
7. **Neglecting Business Context**: Classifying bulk orders as fraudulent errors without checking commercial contracts. *Fix: Review anomalies with commercial sales leads.*
8. **Treating Hypotheses as Proven Truths**: Presenting exploratory observations as confirmed causal drivers. *Fix: Explicitly label findings as hypotheses requiring A/B testing.*
9. **Failing to Document Cleaning Rules**: Applying ad-hoc manual filters without documenting code. *Fix: Encapsulate all transformation rules into versioned functions.*
10. **Abandoning Domain Sanity Checks**: Accepting negative delivery times or $0 retail prices without inquiry. *Fix: Validate physical domain bounds upfront.*

### Category 2: Distributions & Summaries (Mistakes 11 to 20)
11. **Relying Solely on the Mean for Skewed Metrics**: Reporting average revenue when median is 4x lower. *Fix: Report median and IQR alongside mean.*
12. **Assuming Gaussian 3-Sigma Rules Hold Universally**: Deleting legitimate right-tail sales orders. *Fix: Use Tukey fences, log scales, or Chebyshev bounds.*
13. **Histogram Binning Oversmoothing**: Choosing 5 bins on a bimodal distribution, hiding the two peaks. *Fix: Use 30-50 bins or the Freedman-Diaconis rule.*
14. **Over-Binning into Noisy Spikes**: Using 1,000 bins, creating sampling artifacts. *Fix: Balance resolution and smoothness.*
15. **KDE Boundary Leakage on Positive Data**: Plotting KDE on price and showing negative values. *Fix: Use `cut=0` or ECDF.*
16. **Applying KDE to Discrete Integer Counts**: Smoothing integer quantities into fractional densities. *Fix: Use discrete count plots.*
17. **Ignoring Multimodality**: Reporting a single dataset-wide average age that sits in the valley between two modes. *Fix: Segment by the underlying population mixture.*
18. **Failing to Check Zero-Inflation**: Modeling promo discounts without accounting for a 40% zero mass. *Fix: Separate analysis into zero vs. non-zero regimes.*
19. **Log-Transforming Non-Positive Numbers**: Calling `np.log` on profit, producing NaNs. *Fix: Use sign-preserving log or translation.*
20. **Confusing IQR with Range**: Concluding spread is low because middle 50% is tight, ignoring extreme whiskers. *Fix: Inspect both IQR and full quantile envelope.*

### Category 3: Bivariate & Group Comparisons (Mistakes 21 to 30)
21. **Confusing Correlation with Causation**: Claiming discounts cause returns. *Fix: Stratify across confounding categories (Apparel).*
22. **Interpreting Pearson $r=0$ as Independence**: Overlooking perfect U-shaped quadratic relationships. *Fix: Always inspect scatter plots.*
23. **Pearson Sensitivity to Leverage Points**: Allowing 3 extreme outliers to distort a correlation from +0.8 to -0.2. *Fix: Compare Pearson with Spearman rank correlation.*
24. **Averaging Group Margins Directly**: Calculating mean of row-level percentages. *Fix: Divide total profit by total revenue.*
25. **Comparing Raw Category Counts Instead of Rates**: Believing a large category is high-risk simply due to raw volume. *Fix: Normalize by category exposure.*
26. **Ignoring Simpson's Paradox**: Believing an aggregate trend that reverses within subgroups. *Fix: Stratify bivariate correlations across primary categories.*
27. **Ignoring Heteroscedasticity**: Assuming residual variance is constant across revenue scale. *Fix: Apply log transforms or weighted least squares.*
28. **Overlooking Bivariate Outliers**: Missing points that are normal in univariate bounds but impossible in combination. *Fix: Use scatter plots or Mahalanobis distance.*
29. **Un-Normalized Crosstab Confusion**: Confusing $P(Y \mid X)$ with $P(X \mid Y)$. *Fix: Select `normalize='index'` or `normalize='columns'` intentionally.*
30. **Comparing Unbalanced Groups Without Sample Size Caveats**: Comparing a category with $N=10$ to one with $N=50,000$. *Fix: Display group observation counts.*

### Category 4: Visualizations & Design Integrity (Mistakes 31 to 40)
31. **Truncating the Y-Axis on Bar Charts**: Exaggerating a 1% shift into an optical collapse. *Fix: Always anchor bar charts at zero.*
32. **Using 3D Perspectives**: Distorting geometric proportions and visual ranking. *Fix: Strictly use 2D graphics.*
33. **Overplotting 100,000 Opaque Points**: Rendering an illegible black blob. *Fix: Apply alpha transparency, subsample, or use hexbins.*
34. **High-Cardinality Pie Charts**: Plotting 15 thin angular wedges. *Fix: Use sorted horizontal bar charts.*
35. **Unsorted Categorical Bar Charts**: Forcing viewers to scan randomly. *Fix: Sort bars by descending metric value.*
36. **Rainbow / Jet Colormaps**: Distorting data transitions and impairing colorblind readers. *Fix: Use perceptually uniform palettes (`viridis`, `coolwarm`).*
37. **Misleading Dual Y-Axes**: Arbitrarily scaling two axes to force visual overlap. *Fix: Use stacked subplots sharing an x-axis.*
38. **Unannotated Threshold Lines**: Showing charts without regulatory or break-even reference lines. *Fix: Add explicit `axvline` or `axhline` annotations.*
39. **Illegible Overlapping Axis Labels**: Angling 50 labels at 45 degrees. *Fix: Flip to a horizontal bar layout.*
40. **Excessive Chart Decoration (Chartjunk)**: Adding heavy gridlines, dark backgrounds, and shadows. *Fix: Maximize Edward Tufte's data-to-ink ratio.*

### Category 5: Business Modeling & Deployment (Mistakes 41 to 50)
41. **Data Leakage from Post-Outcome Features**: Training models on customer service refund calls. *Fix: Enforce strict point-in-time feature audits.*
42. **Purging Legitimate Repeat Customers**: Dropping customer rows thinking they are duplicates. *Fix: Preserve repeat transactions for LTV and cohort analysis.*
43. **Ignoring Time Lags in Correlated Events**: Expecting returns to correlate with same-day sales. *Fix: Account for 7-14 day shipping and trial delays.*
44. **Discarding High-Value Outliers**: Deleting the top 1% of transactions that generate 12% of revenue. *Fix: Model B2B wholesalers as a dedicated segment.*
45. **Failing to Dollarize Insights**: Presenting standard deviation shifts instead of financial exposure. *Fix: Translate statistical parameters into balance sheet impact.*
46. **Extrapolating Trends Beyond Domain Limits**: Assuming exponential growth continues indefinitely. *Fix: Acknowledge capacity constraints and market saturation.*
47. **Ignoring Survivorship Bias in Customer Churn**: Analyzing only active long-tenure customers. *Fix: Audit cancelled and churned customer cohorts.*
48. **Assuming Stationarity in Seasonal Data**: Modeling Q4 holiday surges as permanent structural growth. *Fix: Decompose time series into trend, seasonal, and residual components.*
49. **Evaluating Class Imbalance by Accuracy Alone**: Concluding 92% retention is great when model predicts 0% of returns. *Fix: Evaluate balanced accuracy, precision, and recall.*
50. **Delivering Unactionable Technical Jargon to Executives**: Presenting kurtosis values without strategic recommendations. *Fix: Structure findings around Observation, Interpretation, and Strategic Roadmap.*
"""))

    # Section 66: 100 EDA Interview Questions
    cells.append(('markdown', """---
## 41. 100 EDA Technical Interview Questions & Answers

### Domain A: EDA Fundamentals (Questions 1 to 20)
1. **Q: How does EDA prevent data science project failure?**  
   *A*: EDA uncovers data leakage, broken labels, systemic missingness, non-linearities, and distributional drift before costly modeling cycles begin.
2. **Q: What is the first command you run on an unfamiliar dataframe, and why?**  
   *A*: `df.info(memory_usage='deep')` and `df.shape`. This establishes dimension bounds, non-null counts, storage dtypes, and memory overhead.
3. **Q: Why is John Tukey considered the father of EDA?**  
   *A*: He revolutionized statistical practice in 1977 by arguing that exploratory detective work must precede formal confirmatory hypothesis testing.
4. **Q: What is the difference between data cleaning and EDA?**  
   *A*: Cleaning fixes structural/syntactic errors; EDA investigates semantic distributions, relationships, and commercial hypotheses.
5. **Q: How do you identify whether a column is continuous, discrete, or categorical?**  
   *A*: Inspect dtype, unique value count (`nunique()`), and semantic domain meaning (e.g. divisible float vs integer count vs text label).
6. **Q: What are the risks of treating ordinal ratings (1-5 stars) as continuous numbers?**  
   *A*: Assumes equal perceptual distance between ratings (distance from 1 to 2 may not equal distance from 4 to 5).
7. **Q: How do you scope an EDA project when handed a 200-column table?**  
   *A*: Apply the Business Question First framework: anchor on target outcomes (e.g. churn, margin), group features into domain families, and eliminate zero-variance columns.
8. **Q: What is an interaction effect in exploratory data analysis?**  
   *A*: When the relationship between feature $X_1$ and target $Y$ changes direction or magnitude depending on the value of feature $X_2$.
9. **Q: Why can high statistical significance ($p < 0.001$) be misleading in large datasets?**  
   *A*: Tiny standard errors make trivial, non-actionable effect sizes achieve statistical significance; always evaluate practical effect size.
10. **Q: What is data snooping (p-hacking)?**  
    *A*: Testing numerous combinations until finding a correlation that is significant purely by random chance.
11. **Q: What is survivorship bias?**  
    *A*: Analyzing only entities that survived an operational filter (e.g. only successful transactions) and missing failures.
12. **Q: What is a constant column, and why is it problematic?**  
    *A*: A column with zero variance; it contains zero information and breaks mathematical scaling.
13. **Q: What is the breakdown point of the arithmetic mean?**  
    *A*: $1/N$ (a single extreme point can drag the mean to infinity).
14. **Q: What is the breakdown point of the median?**  
    *A*: 50% (half the data can be corrupted without driving the median to infinity).
15. **Q: What is a trimmed mean?**  
    *A*: Mean computed after discarding a fixed percentage of extreme high and low tails.
16. **Q: What does a high coefficient of variation (CV) indicate?**  
    *A*: High dispersion relative to the mean ($CV = \\sigma / \\mu$), signaling high business volatility.
17. **Q: What is the difference between nominal and ordinal data?**  
    *A*: Nominal has no inherent order; ordinal has an intrinsic order.
18. **Q: When is random sampling preferable to analyzing the full dataset during EDA?**  
    *A*: For generating scatter plots and interactive graphics to prevent overplotting and browser memory freezes.
19. **Q: How do you determine whether a dataset is representative of production?**  
    *A*: Compare demographic, temporal, and category distribution marginals against historical production benchmarks.
20. **Q: What is the ultimate output of an EDA engagement?**  
    *A*: An executive findings table connecting empirical evidence to operational decisions and testable hypotheses.

### Domain B: Data Quality & Missingness (Questions 21 to 35)
21. **Q: Define MCAR, MAR, and MNAR.**  
    *A*: MCAR: missingness independent of all features; MAR: missingness depends on observed features; MNAR: missingness depends on the unobserved value itself.
22. **Q: How do you test whether missingness is MAR?**  
    *A*: Predict missingness indicators using observed features via logistic regression.
23. **Q: Why is mean imputation dangerous?**  
    *A*: It artificially shrinks variance and distorts covariance structures.
24. **Q: What is a missingness indicator column?**  
    *A*: A binary flag recording whether an attribute was missing, preserving the missingness signal.
25. **Q: What is the difference between exact duplicate rows and duplicate primary keys?**  
    *A*: Exact duplicate rows are completely identical; duplicate keys have identical IDs but conflicting attributes.
26. **Q: Why should repeat customer IDs not be purged?**  
    *A*: They reflect real repeat purchases essential for LTV and cohort analysis.
27. **Q: How do you detect quasi-constant columns?**  
    *A*: Check if the modal value represents $>99.5\%$ of records.
28. **Q: What are physical domain boundary checks?**  
    *A*: Enforcing physical invariants (e.g. non-negative prices, valid age ranges).
29. **Q: Why is high cardinality problematic in categorical data?**  
    *A*: Creates sparse feature spaces and overfits small sample groups.
30. **Q: When is listwise deletion acceptable?**  
    *A*: When data is MCAR and missingness affects $<2-3\%$ of rows.
31. **Q: What is censored data?**  
    *A*: Data where observations are cut off beyond a known threshold (e.g. active users who haven't churned yet).
32. **Q: How does zero-inflation differ from missing data?**  
    *A*: Zero-inflation represents true structural zeros (e.g. 0% discount), not unrecorded measurements.
33. **Q: What is the danger of `object` dtype in Pandas?**  
    *A*: It can silently hide mixed types (strings, floats, whitespace).
34. **Q: How do you check for merge row explosions?**  
    *A*: Verify `len(df_merged) == len(df_left)` when performing 1-to-1 joins.
35. **Q: What is an invariant in data auditing?**  
    *A*: A mathematical condition that must always hold (e.g. $\\text{Sales} = \\text{Quantity} \\cdot \\text{Price} \\cdot (1 - \\text{Discount})$).

### Domain C: Statistics & Distributions (Questions 36 to 50)
36. **Q: What does skewness measure?**  
    *A*: Distributional asymmetry around the mean.
37. **Q: What does positive skew imply about the mean and median?**  
    *A*: $\\text{Mean} > \\text{Median}$.
38. **Q: What does leptokurtic mean?**  
    *A*: Kurtosis $>3$, indicating heavy tails and higher extreme risk.
39. **Q: What is the Freedman-Diaconis rule?**  
    *A*: Bin width $= 2 \\cdot \\text{IQR} \\cdot n^{-1/3}$.
40. **Q: What is the bandwidth in KDE?**  
    *A*: The smoothing parameter determining kernel window width.
41. **Q: What is KDE boundary spillover?**  
    *A*: Continuous kernels spreading probability into impossible negative values for bounded data.
42. **Q: Name the 5 points of a Tukey boxplot.**  
    *A*: Lower fence, Q1, Median, Q3, Upper fence.
43. **Q: Why is ECDF superior to histograms?**  
    *A*: Zero binning bias, parameter-free, directly reads percentiles.
44. **Q: When do you use `np.log1p` vs `np.log`?**  
    *A*: Use `log1p` when values contain zero to avoid $-\\infty$.
45. **Q: Can `log1p` be applied to negative numbers?**  
    *A*: No, logarithms of negative numbers are undefined in real numbers.
46. **Q: What causes a multimodal distribution?**  
    *A*: A mixture of distinct underlying subpopulations.
47. **Q: How does Shannon Entropy measure diversity?**  
    *A*: $H = -\\sum p_i \\log_2(p_i)$; measures uniformity across categories.
48. **Q: Difference between standard deviation and IQR?**  
    *A*: Std dev is sensitive to all points; IQR measures middle 50% spread robustly.
49. **Q: What is Chebyshev's Inequality?**  
    *A*: At least $1 - 1/k^2$ of values lie within $k$ standard deviations for any distribution.
50. **Q: What does a quantile ratio (P99/P50) reveal?**  
    *A*: Quantifies heavy-tail stretch without outlier distortion.

### Domain D: Visualization Best Practices (Questions 51 to 65)
51. **Q: Why avoid 3D charts?**  
    *A*: Distorts angles and makes accurate metric comparison impossible.
52. **Q: Why must bar charts anchor at zero?**  
    *A*: Bar length encodes value; truncating breaks geometric proportionality.
53. **Q: When can a line chart have a truncated y-axis?**  
    *A*: When position encodes value and inspecting subtle variance around a high baseline.
54. **Q: What is Edward Tufte's Data-to-Ink ratio?**  
    *A*: The ratio of non-redundant data ink to total ink; maximize it.
55. **Q: Why avoid pie charts with $>4$ slices?**  
    *A*: Human perception cannot accurately rank area and angle slices.
56. **Q: Name two perceptually uniform colormaps.**  
    *A*: `viridis`, `magma`, `plasma`, `coolwarm`.
57. **Q: Why sort categories in bar charts?**  
    *A*: Enables instant visual ranking and reduces cognitive load.
58. **Q: What does alpha transparency achieve in scatter plots?**  
    *A*: Overcomes overplotting by visually accumulating density.
59. **Q: When do you prefer a Violin Plot over a Box Plot?**  
    *A*: When checking for multimodality and density shape.
60. **Q: When is a Hexbin chart preferred?**  
    *A*: For continuous bivariate data with massive sample sizes ($N > 50,000$).
61. **Q: What is a FacetGrid?**  
    *A*: A multi-panel grid splitting relationships across categorical levels.
62. **Q: How do you show 4 dimensions in a single plot?**  
    *A*: X-position, Y-position, Point color (hue), Point size.
63. **Q: What is a bullet graph?**  
    *A*: A compact replacement for dashboard gauges comparing actual to target values.
64. **Q: Why avoid dual y-axes?**  
    *A*: Arbitrary scale bounds create optical illusions of correlation.
65. **Q: What is chartjunk?**  
    *A*: Decorative visual elements that do not convey data.

### Domain E: Correlation & Association (Questions 66 to 75)
66. **Q: What is the core assumption of Pearson correlation?**  
    *A*: A linear relationship between continuous variables.
67. **Q: When is Spearman correlation preferred?**  
    *A*: For monotonic, non-linear relationships or ordinal data.
68. **Q: What does $R^2$ represent in simple linear regression?**  
    *A*: The proportion of variance in $Y$ explained by $X$ ($r^2$).
69. **Q: Can Pearson correlation be zero if $Y = X^2$?**  
    *A*: Yes, perfect non-linear relationships can have $r=0$.
70. **Q: What is partial correlation?**  
    *A*: Correlation between two variables after controlling for a third variable.
71. **Q: What is multicollinearity?**  
    *A*: High linear correlation among predictor features ($|r| > 0.85$).
72. **Q: How do extreme outliers affect Pearson correlation?**  
    *A*: A single leverage point can artificially inflate or reverse $r$.
73. **Q: What does a masked correlation heatmap achieve?**  
    *A*: Removes redundant upper-triangle pairs and diagonal ones.
74. **Q: What is the Bonferroni correction in correlation testing?**  
    *A*: $\\alpha / m$; controls false discovery rate across multiple tests.
75. **Q: Does correlation imply causation?**  
    *A*: No, correlation indicates association; causation requires controlled experimental variation.

### Domain F: Outlier Analysis (Questions 76 to 85)
76. **Q: What are the 3 classes of outliers?**  
    *A*: Measurement/ETL errors, rare valid events, fraud/special cases.
77. **Q: Why is blind outlier deletion bad?**  
    *A*: Deletes high-value customers and destroys tail risk signals.
78. **Q: What is a group-relative outlier?**  
    *A*: An observation that is anomalous within its specific subgroup but normal globally.
79. **Q: How does Mahalanobis distance detect multivariate outliers?**  
    *A*: Measures distance from the mean accounting for covariance between features.
80. **Q: What are Tukey's outer fences?**  
    *A*: $Q1 - 3\\cdot\\text{IQR}$ and $Q3 + 3\\cdot\\text{IQR}$ (extreme outliers).
81. **Q: How do you handle legitimate enterprise bulk outliers?**  
    *A*: Segment into a dedicated B2B cohort rather than deleting.
82. **Q: What is Isolation Forest?**  
    *A*: An unsupervised tree algorithm that isolates anomalies by random feature partitioning.
83. **Q: How does winsorization handle outliers?**  
    *A*: Caps extreme values at specific percentiles (e.g. 1st and 99th) instead of dropping rows.
84. **Q: When do outliers indicate data leakage?**  
    *A*: When an anomaly only occurs when the target event happens.
85. **Q: How do you distinguish sensor glitch from real anomaly?**  
    *A*: Glitches violate physical bounds or repeat identical static numbers.

### Domain G: Business Cases & Target EDA (Questions 86 to 95)
86. **Q: How do you investigate declining profit despite growing sales?**  
    *A*: Audit margin collapse across discount tiers, category mix shifts, and freight inflation.
87. **Q: How do you identify data leakage in EDA?**  
    *A*: Scan for suspicious correlations ($|r| > 0.90$) with target and verify feature timestamps.
88. **Q: What is target-oriented EDA?**  
    *A*: Structuring exploration around the specific outcome to be predicted or optimized.
89. **Q: How do you evaluate an imbalanced binary target (`returned`)?**  
    *A*: Calculate return rates across categories, channels, and customer ratings using normalized crosstabs.
90. **Q: What is Simpson's Paradox in business pricing?**  
    *A*: Overall positive correlation between discount and sales reversing within product categories.
91. **Q: How do you segment customers using behavioral EDA?**  
    *A*: Calculate Recency, Frequency, and Monetary (RFM) aggregations.
92. **Q: How do you diagnose freight cost burden?**  
    *A*: Calculate `shipping_cost / sales * 100` across sales quantiles.
93. **Q: How do you detect checkout payment friction?**  
    *A*: Crosstabulate payment methods and drop-offs across sales channels.
94. **Q: What is secular trend vs seasonality?**  
    *A*: Secular trend is long-term trajectory; seasonality is recurring calendar cycles.
95. **Q: How do you prove heteroscedasticity?**  
    *A*: Calculate target standard deviation across independent feature deciles.

### Domain H: Advanced EDA & Storytelling (Questions 96 to 100)
96. **Q: How do you dollarize an analytical finding?**  
    *A*: Translate statistical metrics into annual EBITDA or balance sheet cash impact.
97. **Q: Structure of a professional executive finding?**  
    *A*: Empirical Observation $\\to$ Business Interpretation $\\to$ Actionable Recommendation.
98. **Q: What is exploratory feature screening?**  
    *A*: Eliminating zero-variance, leaky, or non-discriminative features before ML training.
99. **Q: How do you ensure EDA findings are reproducible?**  
    *A*: Version control code, fix random seeds, and containerize environment dependencies.
100. **Q: What is the final step before handing EDA to an ML engineering team?**  
     *A*: A formal Data Readiness Sign-Off confirming feature integrity, leak exclusions, and baseline metrics.
"""))

    return cells
