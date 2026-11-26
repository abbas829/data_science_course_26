"""
part07b_business_cases_and_expert.py - Sections 61 & 62
Covers:
- Sec 61: 20 Real-World Business Case Questions (5-Point Decision Architecture)
- Sec 62: 10 Expert Open-Ended EDA Challenges with Full Reference Solutions
"""

def get_cells():
    cells = []

    # Markdown: Business Case Framework
    cells.append(('markdown', """# Part 7B: 20 Real-World Business Cases & 10 Expert Challenges

---

## 37. 20 Strategic Business Case Questions (5-Point Decision Architecture)

For every enterprise scenario, the professional analyst must systematically define:
1. **What should be investigated?** (Root hypothesis)
2. **Which variables are needed?** (Feature subset)
3. **Which EDA method should be used?** (Statistical test/aggregation)
4. **Which visualization is appropriate?** (Visual diagnostic)
5. **What conclusions CAN and CANNOT be made?** (Causal limits)
"""))

    business_cases = [
        (1, "Declining Operating Profit Despite Expanding Revenue",
         "Gross revenue increased by 14% year-over-year, but net operating margin collapsed by 280 bps.",
         "Investigate margin compression across product mix, discounting depth, and fulfillment cost inflation.",
         "`sales`, `cost`, `profit`, `discount`, `shipping_cost`, `category`, `sub_category`.",
         "Bivariate margin ratio by category, multi-tier discount profiling, and freight burden ratio.",
         "Faceted scatter plot of Sales vs Profit by Category, and a Binned Bar Chart of Discount vs Margin %.",
         "CAN conclude: Specific high-discount categories are generating steep net losses. CANNOT conclude: Whether eliminating discounts will preserve sales volume without elasticity testing."),

        (2, "Surging Product Return Rates in E-Commerce Channels",
         "Online return rate expanded from 9% to 18%, causing warehouse bottlenecking.",
         "Investigate return rates stratified across product categories, sizing consistency, and customer review scores.",
         "`returned`, `sales_channel`, `category`, `sub_category`, `customer_rating`.",
         "Normalized crosstabs P(Return | Channel, Category) and logistic regression odds ratios.",
         "100% Stacked Bar Chart of return proportions across channels, and Heatmap of Category vs Channel.",
         "CAN conclude: Return friction is concentrated specifically in Online Apparel. CANNOT conclude: Whether poor quality or sizing discrepancies caused the returns without text review analysis."),

        (3, "Severe Regional Performance Imbalance",
         "Region South generates only 15% of enterprise revenue and exhibits negative aggregate profit.",
         "Determine whether underperformance is driven by low order volume, poor product mix, or elevated regional shipping surcharges.",
         "`region`, `city`, `sales`, `profit`, `shipping_cost`, `category`.",
         "Grouped financial summaries by region, freight burden percentage, and category penetration index.",
         "Choropleth or Sorted Horizontal Bar Chart of profit margin by region, and Decile Box Plot of shipping costs.",
         "CAN conclude: Region South incurs 35% higher fulfillment freight per unit. CANNOT conclude: Whether regional marketing was mismanaged."),

        (4, "Uncontrolled Sales Team Discounting",
         "Sales reps are applying discretionary discounts up to 50% to close quarterly quotas.",
         "Identify the exact discount threshold where transactions turn unprofitable across categories.",
         "`discount`, `profit`, `sales`, `customer_segment`, `category`.",
         "Nonlinear threshold regression, piecewise binned margin calculations, and loss-leader auditing.",
         "Scatter Plot of Discount vs Profit with zero-profit threshold line and shaded unprofitability zone.",
         "CAN conclude: Discounts exceeding 35% generate average losses of $48/order. CANNOT conclude: Whether customers would have bought at 20% discount."),

        (5, "Customer Segment Margin Disparity",
         "Corporate accounts generate large revenue but seem to require heavy customer service overhead.",
         "Compare gross margin, average order value, order frequency, and return rates across customer segments.",
         "`customer_segment`, `sales`, `profit`, `quantity`, `returned`.",
         "RFM multi-attribute customer profiling and segment-level financial decomposition.",
         "Side-by-side Violin Plots of order profit by segment and Stacked Bar of channel mix.",
         "CAN conclude: Corporate orders have higher variance and larger freight burdens. CANNOT conclude: Total account profitability without factoring enterprise software licensing costs."),

        (6, "Product Taxonomy Underperformance & Rationalization",
         "15 out of 100 subcategories contribute less than 1% of revenue and negative net profit.",
         "Perform product portfolio rationalization to identify candidates for inventory sunsetting.",
         "`sub_category`, `product_id`, `sales`, `profit`, `quantity`.",
         "Pareto analysis (80/20 rule), cumulative profit curves, and velocity ranking.",
         "Lorenz Curve of cumulative profit and Sorted Horizontal Bar Chart of subcategory margins.",
         "CAN conclude: The bottom 10 subcategories generate cumulative losses of $140,000. CANNOT conclude: Whether cutting them will alienate core buyers who purchase them as cross-sell accessories."),

        (7, "Shipping Surcharge Shock on Low-Ticket Baskets",
         "Small basket orders (<$25) are generating negative unit economics due to fixed freight fees.",
         "Measure the freight cost ratio as a percentage of gross order value across order value buckets.",
         "`sales`, `shipping_cost`, `quantity`, `profit`.",
         "Quantile binning of sales and calculating freight burden percentage `shipping_cost / sales * 100`.",
         "Line plot of Freight Burden % vs Order Value Deciles, with threshold line for break-even margin.",
         "CAN conclude: Orders under $35 incur freight burdens exceeding 22% of revenue. CANNOT conclude: Optimal free-shipping threshold without price elasticity experiment."),

        (8, "Unusual Midnight Transaction Volume Spike",
         "Automated monitoring detected a 400% transaction surge between 2:00 AM and 4:00 AM on a Tuesday.",
         "Investigate potential credential stuffing, coupon scraping bot attacks, or scheduled batch API re-runs.",
         "`date`, `transaction_id`, `customer_id`, `payment_method`, `sales`, `quantity`, `discount`.",
         "Hourly timestamp aggregation, unique customer ratio per hour, and payment distribution audit.",
         "Time series line chart with 1-hour resolution and Bar Chart of payment methods during the spike.",
         "CAN conclude: Transactions originated from identical IP masks or coupon codes. CANNOT conclude: Fraudulent intent without security log forensic audit."),

        (9, "Apparel Category Fit Failure & Inventory Stagnation",
         "Apparel return rates are escalating while warehouse dwell time doubles.",
         "Examine whether returns are concentrated in footwear vs basics, and correlation with customer star ratings.",
         "`sub_category`, `returned`, `customer_rating`, `sales_channel`.",
         "Crosstabulation of subcategories vs return rate and rating disparity analysis.",
         "Grouped Bar Chart of return rate across subcategories and Box Plot of ratings by return status.",
         "CAN conclude: Footwear and Outerwear drive 84% of apparel returns. CANNOT conclude: Fabric defect vs sizing error without textual review NLP."),

        (10, "Q4 Holiday Seasonality Bottleneck",
         "Fulfillment delays and negative customer reviews spike predictably every November and December.",
         "Quantify the magnitude of the holiday volume surge and measure impact on delivery duration.",
         "`date`, `sales`, `quantity`, `shipping_cost`, `customer_rating`.",
         "Monthly and weekly time series decomposition and year-over-year volume indexing.",
         "Dual-line seasonal trajectory chart and Heatmap of daily sales across calendar weeks.",
         "CAN conclude: Daily volume expands 2.1x from baseline during Q4. CANNOT conclude: Third-party carrier capacity limits from internal database alone."),

        (11, "Accelerating Churn in Mid-Tier Consumer Accounts",
         "Repeat transaction cadence has declined among customers acquired through digital marketing campaigns.",
         "Measure inter-purchase interval (recency) and cohort survival across acquisition channels.",
         "`customer_id`, `date`, `sales_channel`, `sales`.",
         "Cohort retention matrix and Kaplan-Meier style inter-purchase duration analysis.",
         "Cohort Retention Triangle Heatmap and ECDF of days between purchases.",
         "CAN conclude: Digital ad cohorts exhibit 40% lower 90-day repeat rates. CANNOT conclude: Ad campaign creative fatigue without ad spend data."),

        (12, "Mobile App Checkout Abandonment and Friction",
         "Mobile app represents 13% of volume but suffers 2x lower average order value than desktop web.",
         "Investigate basket size, product category mix, and payment method friction on mobile devices.",
         "`sales_channel`, `sales`, `quantity`, `payment_method`, `customer_age`.",
         "Channel-conditioned basket analysis and demographic cross-tabulation.",
         "Side-by-side Box Plots of sales by channel and Stacked Bar of payment methods.",
         "CAN conclude: Mobile app users are predominantly younger and purchase lower-ticket items. CANNOT conclude: Checkout UX bugs without session replay telemetry."),

        (13, "Payment Gateway Failure & Surcharge Disparities",
         "Credit card transaction processing fees increased by $85,000 without revenue expansion.",
         "Audit payment method distribution across order tiers and evaluate cash handling costs.",
         "`payment_method`, `sales`, `sales_channel`, `region`.",
         "Payment mix proportions across channels and average transaction size per payment type.",
         "100% Stacked Bar Chart of payment method by region and Box Plot of order size by payment.",
         "CAN conclude: Higher credit card penetration in corporate accounts expands merchant processing fees. CANNOT conclude: Gateway fraud rates."),

        (14, "B2B Commercial Wholesaler Retail Cannibalization",
         "Commercial buyers are purchasing retail stock using promotional consumer coupons.",
         "Identify high-quantity orders (>50 units) utilizing retail promotional discounts.",
         "`customer_id`, `quantity`, `discount`, `sales`, `profit`.",
         "B2B transaction isolation, coupon utilization audit, and bulk margin analysis.",
         "Scatter Plot of Quantity vs Discount with point size indicating net dollar loss.",
         "CAN conclude: 28 commercial buyers extracted $45,000 in consumer discount subsidies. CANNOT conclude: Contractual breach without customer terms review."),

        (15, "Customer Star Rating Deterioration in Electronics",
         "Technology ratings dropped from 4.3 to 3.6 stars over 6 months.",
         "Examine whether rating decline correlates with delivery delays, product returns, or specific subcategories.",
         "`date`, `category`, `sub_category`, `customer_rating`, `returned`, `shipping_cost`.",
         "Rolling monthly mean rating by subcategory and rating differences by return outcome.",
         "Multi-line monthly rating trend chart by subcategory with reference target line.",
         "CAN conclude: Rating drop is isolated strictly to Laptops subcategory. CANNOT conclude: Hardware component failure without customer support ticket logs."),

        (16, "Negative Margin Spillover from Free Shipping Promotions",
         "Free shipping marketing promotions created a spike in total orders but a collapse in cash flow.",
         "Compare gross margin and shipping cost across discounted orders vs full-price orders.",
         "`sales`, `shipping_cost`, `profit`, `discount`.",
         "Bivariate margin profile and net margin calculation after 100% shipping subsidy absorption.",
         "Decile Box Plot of net profit across discount tiers under free shipping assumptions.",
         "CAN conclude: Absorbing freight on orders <$50 creates immediate operating losses. CANNOT conclude: Lifetime value of acquired promo customers."),

        (17, "Inventory Overstock & Clearance Margin Destruction",
         "Excess inventory in Furniture is being liquidated at 50-70% discounts, destroying division profit.",
         "Quantify the total dollar loss generated by clearance inventory liquidation.",
         "`category`, `sub_category`, `discount`, `profit`, `sales`.",
         "Sum of negative profit on clearance transactions (>40% discount) and inventory turnover proxy.",
         "Waterfall Chart of gross margin to net margin across discount buckets.",
         "CAN conclude: Clearance discounting in Furniture eroded $180,000 in division profit. CANNOT conclude: Holding cost savings from warehouse space recovery."),

        (18, "Q1 Post-Holiday Revenue Cliff & Cash Flow Volatility",
         "January revenue collapses by 60% compared to December peak, straining working capital.",
         "Analyze the magnitude of the post-holiday slump and track return processing surge in January.",
         "`date`, `sales`, `profit`, `returned`.",
         "Weekly time series rolling aggregations and lag correlation between sales and returns.",
         "Dual-axis or Stacked Time Series showing sales drop against return surge.",
         "CAN conclude: Return volume peaks 14 days after the December sales peak. CANNOT conclude: Long-term enterprise solvency from seasonality alone."),

        (19, "VIP Customer Segment Margin Dilution",
         "Top 5% of spenders receive bespoke account discounts, but generate lower net margins than standard consumers.",
         "Calculate net operating margin % across customer lifetime value tiers.",
         "`customer_id`, `sales`, `profit`, `discount`.",
         "Customer RFM segmentation, LTV quantile bucketing, and tier margin aggregation.",
         "Bar Chart of Operating Margin % across Customer Spend Quintiles.",
         "CAN conclude: VIP accounts receive 2x average discounts, depressing net margin to 8.2%. CANNOT conclude: Account defection probability if discounts are standardized."),

        (20, "Omnichannel Return Disparities (Buy Online, Return In-Store)",
         "Retail physical stores report excessive reverse logistics costs handling online returns.",
         "Evaluate return rates across sales channels and cross-reference store inventory absorption.",
         "`sales_channel`, `returned`, `category`, `shipping_cost`.",
         "Channel return proportion tables and reverse logistics cost estimates.",
         "Grouped Bar Chart of return rate and freight cost across distribution channels.",
         "CAN conclude: Online orders generate 3x the return rate of In-Store purchases. CANNOT conclude: In-store foot traffic monetization from return drop-offs.")
    ]

    for cid, title, scen, q1, q2, q3, q4, q5 in business_cases:
        cells.append(('markdown', f"""### Business Case {cid}: {title}
**Scenario**: {scen}  
1. **Investigation Focus**: {q1}  
2. **Required Variables**: {q2}  
3. **EDA Methodology**: {q3}  
4. **Recommended Visualization**: {q4}  
5. **Conclusions Justified & Caveats**: {q5}
"""))

    # Section 62: 10 Expert EDA Challenges
    cells.append(('markdown', """---
## 38. 10 Expert EDA Challenges (Open-Ended Scenarios)

These 10 challenges present complex enterprise analytical scenarios where the workflow is unguided. Complete reference solutions are provided.
"""))

    expert_challenges = [
        (1, "Automated Anomaly Scoring Engine via Robust Mahalanobis Distance",
         "Implement a robust multi-attribute anomaly scoring function on `sales` and `profit` using robust covariance.",
         """# Expert Challenge 1: Robust Bivariate Anomaly Scoring
def robust_anomaly_scoring(data, col1='sales', col2='profit', threshold=9.0):
    sub = data[[col1, col2]].dropna()
    mean = sub.mean()
    cov = sub.cov()
    inv_cov = np.linalg.pinv(cov)
    diff_vals = (sub - mean).values
    md2 = np.sum(diff_vals.dot(inv_cov) * diff_vals, axis=1)
    anomalies = sub[md2 > threshold]
    print(f"Total Bivariate Anomalies Detected (Threshold={threshold}): {len(anomalies):,}")
    return anomalies

anom_pts = robust_anomaly_scoring(df, threshold=12.0)
assert len(anom_pts) > 0"""),

        (2, "Simpson's Paradox Automated Scanner",
         "Write a function that iterates through all categorical features and tests whether the overall correlation between `discount` and `profit` flips sign within any subgroup.",
         """# Expert Challenge 2: Simpson's Paradox Scanner
def scan_simpsons_paradox(data, x='discount', y='profit', cat_cols=['category', 'region', 'customer_segment']):
    base_corr = data[x].corr(data[y])
    print(f"Dataset-Wide Overall Correlation ({x} vs {y}): {base_corr:+.3f}")
    inversions = []
    for cat in cat_cols:
        for val, group in data.groupby(cat):
            sub_corr = group[x].corr(group[y])
            if (base_corr > 0 and sub_corr < 0) or (base_corr < 0 and sub_corr > 0):
                inversions.append((cat, val, sub_corr))
                print(f"  [ALERT] Sign Inversion in {cat}='{val}': r = {sub_corr:+.3f}")
    if not inversions:
        print("No sign inversions detected across audited categories.")
    return inversions

invs = scan_simpsons_paradox(df)"""),

        (3, "Customer RFM Behavioral Clustering Pre-Profiler",
         "Calculate RFM metrics per customer and segment them into 4 actionable quadrants: Champions, Loyal, At-Risk, Lost.",
         """# Expert Challenge 3: RFM Behavioral Quadrants
ref = df['date'].max() + pd.Timedelta(days=1)
rfm = df.groupby('customer_id').agg({
    'date': lambda d: (ref - d.max()).days,
    'transaction_id': 'count',
    'sales': 'sum'
}).rename(columns={'date': 'Recency', 'transaction_id': 'Frequency', 'sales': 'Monetary'})

r_med = rfm['Recency'].median()
f_med = rfm['Frequency'].median()

def assign_quadrant(row):
    if row['Recency'] <= r_med and row['Frequency'] >= f_med: return 'Champions'
    elif row['Recency'] > r_med and row['Frequency'] >= f_med: return 'At-Risk Loyal'
    elif row['Recency'] <= r_med and row['Frequency'] < f_med: return 'New / Promising'
    else: return 'Hibernating / Lost'

rfm['Segment'] = rfm.apply(assign_quadrant, axis=1)
print("=== RFM CUSTOMER ARCHETYPES ===")
display(rfm['Segment'].value_counts(normalize=True) * 100)
assert rfm['Segment'].nunique() == 4"""),

        (4, "Piecewise Margin Breakpoint Finder",
         "Determine the exact discount threshold (to nearest 5%) where mean operating profit crosses from positive to negative.",
         """# Expert Challenge 4: Piecewise Margin Breakpoint Finder
disc_clean = df[['discount', 'profit']].dropna().copy()
disc_clean['disc_5pct'] = (disc_clean['discount'] * 20).round() / 20.0
step_prof = disc_clean.groupby('disc_5pct')['profit'].mean()

breakpoint_val = None
for d_val, prof_val in step_prof.items():
    if prof_val < 0:
        breakpoint_val = d_val
        break

print(f"Critical Margin Collapse Breakpoint: Discount = {breakpoint_val*100:.0f}% (Mean Profit = ${step_prof[breakpoint_val]:.2f})")
assert breakpoint_val <= 0.40"""),

        (5, "Automated Data Leakage Scanner",
         "Scan all features in a dataframe and flag any variable with correlation $|r| > 0.85$ with the target `returned`.",
         """# Expert Challenge 5: Automated Leakage Scanner
def scan_leakage(data, target='returned', threshold=0.85):
    num_cols = data.select_dtypes(include=[np.number]).columns
    if target not in num_cols: return []
    leaks = []
    for c in num_cols:
        if c == target: continue
        r = data[c].corr(data[target])
        if abs(r) >= threshold:
            leaks.append((c, round(r, 4)))
            print(f"  [CRITICAL LEAKAGE FLAG] Feature '{c}' has r = {r:+.4f} with target!")
    if not leaks:
        print("No severe linear leakage features detected.")
    return leaks

leak_res = scan_leakage(df)
assert len(leak_res) == 0"""),

        (6, "Dynamic ECDF Quantile Engine",
         "Create an ECDF query engine that returns the exact value corresponding to any input cumulative probability $\\alpha$.",
         """# Expert Challenge 6: Dynamic ECDF Quantile Lookup
def ecdf_quantile(series, alpha=0.90):
    s_clean = series.dropna().sort_values()
    idx = int(np.ceil(alpha * len(s_clean))) - 1
    return s_clean.iloc[max(0, min(idx, len(s_clean)-1))]

q90_val = ecdf_quantile(df['sales'], alpha=0.90)
np_q90 = df['sales'].quantile(0.90)
print(f"ECDF Engine Q90: ${q90_val:,.2f} | Pandas Q90: ${np_q90:,.2f}")
assert np.isclose(q90_val, np_q90, atol=1.0)"""),

        (7, "Hierarchical Category Margin Decomposition",
         "Decompose total profit into Category, Sub-Category, and Sales Channel, returning a sorted tree table of dollar contributions.",
         """# Expert Challenge 7: Hierarchical Margin Decomposition
tree_decomp = df.groupby(['category', 'sub_category', 'sales_channel']).agg(
    Revenue=('sales', 'sum'),
    Profit=('profit', 'sum')
)
tree_decomp['Margin_%'] = (tree_decomp['Profit'] / tree_decomp['Revenue']) * 100
tree_decomp['Profit_Share_%'] = (tree_decomp['Profit'] / df['profit'].sum()) * 100
tree_sorted = tree_decomp.sort_values(by='Profit', ascending=False)
print("=== TOP 5 MOST PROFITABLE BUSINESS DIVISIONS ===")
display(round(tree_sorted.head(5), 2))
assert len(tree_sorted) > 10"""),

        (8, "Time-Series Seasonality Decomposition & Residual Spikes",
         "Decompose daily sales into 30-day trend, calculate residuals, and identify dates where residuals exceed 3 standard deviations.",
         """# Expert Challenge 8: Seasonality Residual Spikes
daily_s = df.set_index('date').resample('D')['sales'].sum()
trend = daily_s.rolling(30, center=True).mean()
resid = daily_s - trend
resid_sd = resid.std()
shock_dates = daily_s[resid.abs() > 3.0 * resid_sd]
print(f"Dates with Statistical Residual Shocks (>3 Sigma): {len(shock_dates)}")
if len(shock_dates) > 0:
    print(shock_dates.head(3))"""),

        (9, "Category Disproportionate Return Risk Odds Ratio",
         "Calculate the empirical Odds Ratio of an item being returned in Apparel compared to Technology.",
         """# Expert Challenge 9: Return Odds Ratio (Apparel vs Tech)
p_app = df[df['category']=='Apparel']['returned'].mean()
odds_app = p_app / (1.0 - p_app)

p_tech = df[df['category']=='Technology']['returned'].mean()
odds_tech = p_tech / (1.0 - p_tech)

odds_ratio = odds_app / odds_tech
print(f"Apparel Return Odds: {odds_app:.4f} | Technology Return Odds: {odds_tech:.4f}")
print(f"Odds Ratio (Apparel vs Technology): {odds_ratio:.2f}x higher return odds")
assert odds_ratio > 2.5"""),

        (10, "Automated Executive Finding Formatter",
         "Write a function that accepts any categorical dimension and continuous outcome, returning an executive-ready statistical brief.",
         """# Expert Challenge 10: Automated Executive Brief Generator
def generate_executive_brief(data, group_col='category', metric_col='profit'):
    agg = data.groupby(group_col)[metric_col].agg(['mean', 'median', 'std', 'sum'])
    top_performer = agg['sum'].idxmax()
    lowest_performer = agg['sum'].idxmin()
    total_val = agg['sum'].sum()
    top_share = (agg.loc[top_performer, 'sum'] / total_val) * 100
    
    brief = (
        f"EXECUTIVE BRIEF FOR {group_col.upper()} vs {metric_col.upper()}:\\n"
        f"  * Total Portfolio Volume: ${total_val:,.2f}\\n"
        f"  * Leading Segment       : '{top_performer}' contributing ${agg.loc[top_performer, 'sum']:,.2f} ({top_share:.1f}% share)\\n"
        f"  * Lagging Segment       : '{lowest_performer}' generating ${agg.loc[lowest_performer, 'sum']:,.2f}\\n"
        f"  * Volatility Leader     : '{agg['std'].idxmax()}' with standard deviation of ${agg['std'].max():,.2f}"
    )
    print(brief)
    return brief

brief_text = generate_executive_brief(df, 'region', 'sales')
assert 'EXECUTIVE BRIEF' in brief_text""")
    ]

    for qid, title, desc, sol in expert_challenges:
        cells.append(('markdown', f"""### Expert Challenge {qid}: {title}
**Objective**: {desc}
"""))
        cells.append(('code', sol))

    return cells
