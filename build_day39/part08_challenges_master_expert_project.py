"""
part08_challenges_master_expert_project.py - Week 6 Day 39
Sections 54-56: 20 Independent Challenges (5 Intermediate, 7 Advanced, 8 Expert),
Section 55: Master Project: Reusable Business Analytics Engine with Pandas,
Section 56: Expert Project: Enterprise B2B SaaS Subscriptions & Churn Analytics.
"""

def get_cells():
    cells = []

    # Section 54: 20 Independent Challenges
    cells.append(('markdown', """---
# 🧗 54. 20 Independent Analytical Challenges

Below are **20 real-world commercial challenges** graduated across three difficulty tiers:
- **5 Intermediate Challenges**
- **7 Advanced Challenges**
- **8 Expert Challenges**

Each challenge presents the business context, exact requirements, and expected deliverable first, followed immediately by production reference solutions.
"""))

    challenges_meta = [
        # Intermediate (1-5)
        (1, "Intermediate", "Territory Sales Rep Balanced Scorecard",
         "Territory executives need to evaluate each salesperson's deal volume, total revenue, average margin percentage, and unique customer reach.",
         "df.groupby('salesperson').agg(...)",
         "rep_scorecard = df.groupby('salesperson').agg(\n    total_revenue=('revenue', 'sum'),\n    total_profit=('profit', 'sum'),\n    total_deals=('transaction_id', 'count'),\n    unique_customers=('customer_id', 'nunique')\n).reset_index()\nrep_scorecard['weighted_margin_pct'] = (rep_scorecard['total_profit'] / rep_scorecard['total_revenue'] * 100).round(2)\nprint('Challenge 1 Solution: Sales Rep Balanced Scorecard')\ndisplay(rep_scorecard.head(5))"),

        (2, "Intermediate", "Metropolitan Market Share Analysis",
         "For each city, calculate its percentage contribution to its parent region's total sales volume.",
         "City-level grouping with regional transform sum.",
         "city_rev = df.groupby(['region', 'city'], as_index=False)['revenue'].sum()\ncity_rev['region_total'] = city_rev.groupby('region')['revenue'].transform('sum')\ncity_rev['market_share_pct'] = (city_rev['revenue'] / city_rev['region_total'] * 100).round(2)\nprint('Challenge 2 Solution: City Market Share of Region')\ndisplay(city_rev.head(6))"),

        (3, "Intermediate", "Seasonal Quarterly Performance Tracking",
         "Group transactions by calendar quarter ('Q1', 'Q2', 'Q3', 'Q4') and product category to measure quarterly revenue trends.",
         "df['quarter'] = df['date'].dt.to_period('Q'); groupby(['quarter', 'product_category'])",
         "df_q = df.copy()\ndf_q['quarter'] = df_q['date'].dt.to_period('Q').astype(str)\nqtr_pivot = pd.pivot_table(df_q, values='revenue', index='quarter', columns='product_category', aggfunc='sum')\nprint('Challenge 3 Solution: Quarterly Revenue by Category')\ndisplay(qtr_pivot.map('${:,.2f}'.format))"),

        (4, "Intermediate", "Promotional Discount Efficiency Audit",
         "Group by discount tier (0%, 5%, 10%, 15%, 20%, 25%) and determine whether steeper discounts correlate with higher average units purchased.",
         "df.groupby('discount').agg(avg_quantity=('quantity', 'mean'), avg_rev=('revenue', 'mean'))",
         "disc_audit = df.groupby('discount').agg(\n    order_count=('transaction_id', 'count'),\n    avg_units=('quantity', 'mean'),\n    avg_revenue=('revenue', 'mean'),\n    total_profit=('profit', 'sum')\n).round(2).reset_index()\nprint('Challenge 4 Solution: Discount Tier Elasticity')\ndisplay(disc_audit)"),

        (5, "Intermediate", "Demographic Age Tier Spending Habits",
         "Bin customers into 4 age cohorts: 'Young Adult (20-35)', 'Mid Career (36-50)', 'Senior (51-68)' and compare AOV and category preference.",
         "pd.cut(df['age'], bins=[20, 35, 50, 70], labels=...) followed by GroupBy.",
         "df_age = df.copy()\ndf_age['age_group'] = pd.cut(df_age['age'], bins=[20, 35, 50, 70], labels=['Young Adult (20-35)', 'Mid Career (36-50)', 'Senior (51-68)'])\nage_summary = df_age.groupby('age_group', observed=False).agg(\n    orders=('transaction_id', 'count'),\n    aov=('revenue', 'mean'),\n    total_revenue=('revenue', 'sum')\n).round(2).reset_index()\nprint('Challenge 5 Solution: Demographic Age Group Scorecard')\ndisplay(age_summary)"),

        # Advanced (6-12)
        (6, "Advanced", "Customer Repurchase Velocity (Inter-Purchase Days)",
         "Calculate the median days between consecutive orders for customers with 2 or more orders.",
         "Sort by customer and date, calculate shift diff, and take median per customer.",
         "df_seq = df.sort_values(['customer_id', 'date']).copy()\ndf_seq['days_between'] = df_seq.groupby('customer_id')['date'].diff().dt.days\nrep_velocity = df_seq.groupby('customer_id')['days_between'].median().dropna()\nprint(f'Challenge 6 Solution: Overall Median Days Between Orders: {rep_velocity.median():.1f} days')\nprint(f'Evaluated across {len(rep_velocity):,} repeat buyers.')"),

        (7, "Advanced", "Top 2 Products by Margin in Every Category",
         "Identify the top 2 products with the highest true profit margin inside each product department.",
         "Aggregate profit and revenue at product level, compute margin, rank within category.",
         "prod_m = df.groupby(['product_category', 'product']).agg(p=('profit', 'sum'), r=('revenue', 'sum')).reset_index()\nprod_m['margin_pct'] = (prod_m['p'] / prod_m['r'] * 100).round(2)\nprod_m['cat_rank'] = prod_m.groupby('product_category')['margin_pct'].rank(ascending=False, method='min').astype(int)\ntop_margin_prods = prod_m[prod_m['cat_rank'] <= 2].sort_values(['product_category', 'cat_rank'])\nprint('Challenge 7 Solution: Top 2 Margin Products per Category')\ndisplay(top_margin_prods[['product_category', 'product', 'margin_pct', 'cat_rank']])"),

        (8, "Advanced", "Fulfillment Risk Score by Payment Channel",
         "Calculate the combined defect rate (% of orders either 'Cancelled' or 'Refunded') across payment methods, sorted descending.",
         "Group by payment_method, aggregate mean of order_status.isin(['Cancelled', 'Refunded']).",
         "defect_rate = df.groupby('payment_method')['order_status'].agg(\n    defect_rate_pct=lambda s: round(s.isin(['Cancelled', 'Refunded']).mean() * 100, 2),\n    total_orders='count'\n).reset_index().sort_values(by='defect_rate_pct', ascending=False)\nprint('Challenge 8 Solution: Settlement Channel Fulfillment Risk')\ndisplay(defect_rate)"),

        (9, "Advanced", "Intra-Regional Sales Rep Revenue Disparity (Gini Coefficient)",
         "Measure the dispersion/inequality of sales volume among sales reps within each region using custom Gini function.",
         "Define custom Gini formula, group by region, apply to salesperson aggregated revenue.",
         "def calc_gini(s):\n    arr = np.sort(s.values)\n    n = len(arr)\n    idx = np.arange(1, n + 1)\n    return (np.sum((2 * idx - n - 1) * arr)) / (n * np.sum(arr))\n\nrep_rev = df.groupby(['region', 'salesperson'])['revenue'].sum().reset_index()\ngini_per_reg = rep_rev.groupby('region')['revenue'].agg(gini=calc_gini).round(3)\nprint('Challenge 9 Solution: Intra-Regional Rep Gini Index (0=Equal, 1=Concentrated)')\ndisplay(gini_per_reg)"),

        (10, "Advanced", "Pareto Analysis (80/20 Rule) of Customers",
         "Determine the exact percentage of total revenue generated by the top 20% of customers.",
         "Group by customer_id, sum revenue, sort descending, cumulative sum, evaluate at 20% index.",
         "cust_tot = df.groupby('customer_id')['revenue'].sum().sort_values(ascending=False).reset_index()\ncust_tot['cum_revenue'] = cust_tot['revenue'].cumsum()\ntot_rev = cust_tot['revenue'].sum()\ntop_20_count = int(len(cust_tot) * 0.20)\npareto_rev_pct = (cust_tot.iloc[top_20_count]['cum_revenue'] / tot_rev) * 100\nprint(f'Challenge 10 Solution: Top 20% of customers generate {pareto_rev_pct:.2f}% of total company revenue.')"),

        (11, "Advanced", "Monthly Cohort Analysis: First Purchase Month Retention",
         "Assign customers to acquisition cohorts based on their first purchase month and track monthly transaction volume.",
         "df.groupby('customer_id')['date'].transform('min').dt.to_period('M')",
         "df_cohort = df.copy()\ndf_cohort['order_month'] = df_cohort['date'].dt.to_period('M')\ndf_cohort['cohort_month'] = df_cohort.groupby('customer_id')['date'].transform('min').dt.to_period('M')\ncohort_ct = pd.crosstab(df_cohort['cohort_month'], df_cohort['order_month'])\nprint('Challenge 11 Solution: Customer Acquisition Cohort Matrix (Active Orders)')\ndisplay(cohort_ct.iloc[:4, :4])"),

        (12, "Advanced", "Dynamic Pricing Deviation Index",
         "Calculate how much each product's transaction unit_price diverged from its catalog baseline price.",
         "df['price_baseline'] = df.groupby('product')['unit_price'].transform('median')",
         "df_dyn = df.copy()\ndf_dyn['catalog_base'] = df_dyn.groupby('product')['unit_price'].transform('median')\ndf_dyn['pricing_divergence_pct'] = ((df_dyn['unit_price'] - df_dyn['catalog_base']) / df_dyn['catalog_base'] * 100).round(2)\nprint('Challenge 12 Solution: Price Divergence Range Across Catalog:')\nprint(df_dyn.groupby('product')['pricing_divergence_pct'].agg(['min', 'max']).head(4))"),

        # Expert (13-20)
        (13, "Expert", "Rolling 30-Day Salesperson Revenue Momentum",
         "Calculate the rolling 30-day sum of revenue for each salesperson across their transaction timeline.",
         "Sort by salesperson and date, set date as index, group by salesperson and call .rolling('30D').",
         "df_roll = df.sort_values('date').set_index('date')[['salesperson', 'revenue']].copy()\nroll_30d = df_roll.groupby('salesperson')['revenue'].rolling('30D').sum().reset_index()\nprint('Challenge 13 Solution: Rolling 30-Day Revenue Sample')\ndisplay(roll_30d.head(5))"),

        (14, "Expert", "RFM Segmentation via GroupBy (Recency, Frequency, Monetary)",
         "Compute RFM scores: Recency (days since last order relative to max date), Frequency (total orders), Monetary (total revenue) per customer.",
         "Aggregate date -> lambda s: (max_date - s.max()).days, transaction_id -> count, revenue -> sum.",
         "max_dt = df['date'].max()\nrfm = df.groupby('customer_id').agg(\n    recency=('date', lambda s: (max_dt - s.max()).days),\n    frequency=('transaction_id', 'count'),\n    monetary=('revenue', 'sum')\n).round(2).reset_index()\nprint('Challenge 14 Solution: Customer RFM Profiles')\ndisplay(rfm.head(5))"),

        (15, "Expert", "Customer Cross-Category Buying Breadth",
         "Find the percentage of customers who have purchased across all 4 product categories.",
         "df.groupby('customer_id')['product_category'].nunique() == 4",
         "cat_breadth = df.groupby('customer_id')['product_category'].nunique()\nmulti_cat_buyers = (cat_breadth == 4).mean() * 100\nprint(f'Challenge 15 Solution: {multi_cat_buyers:.2f}% of customers purchased across all 4 product categories.')"),

        (16, "Expert", "Weighted Regional Satisfaction Index",
         "Compute a volume-weighted satisfaction score for each region, adjusting for missing ratings.",
         "Multiply rating by quantity, divide by sum of quantities for rated orders.",
         "rated_df = df[df['customer_rating'].notna()].copy()\nrated_df['wt_rating'] = rated_df['customer_rating'] * rated_df['quantity']\nreg_csat = rated_df.groupby('region').agg(tot_wt=('wt_rating', 'sum'), tot_qty=('quantity', 'sum'))\nreg_csat['weighted_csat'] = (reg_csat['tot_wt'] / reg_csat['tot_qty']).round(3)\nprint('Challenge 16 Solution: Volume-Weighted Regional Customer Satisfaction')\ndisplay(reg_csat[['weighted_csat']])"),

        (17, "Expert", "Customer Order Frequency Deciles & Value Concentration",
         "Divide the customer base into 10 frequency deciles and calculate the total revenue generated by each decile.",
         "Group by customer_id, get order count, pd.qcut into 10 deciles, group by decile and sum revenue.",
         "cust_orders = df.groupby('customer_id').agg(orders=('transaction_id', 'count'), rev=('revenue', 'sum')).reset_index()\ncust_orders['decile'] = pd.qcut(cust_orders['orders'], q=10, labels=False, duplicates='drop')\ndecile_summary = cust_orders.groupby('decile').agg(cust_count=('customer_id', 'count'), total_rev=('rev', 'sum')).reset_index()\ndecile_summary['rev_share_pct'] = (decile_summary['total_rev'] / decile_summary['total_rev'].sum() * 100).round(2)\nprint('Challenge 17 Solution: Customer Decile Concentration')\ndisplay(decile_summary)"),

        (18, "Expert", "Sales Force Quota Attainment & Target Spread",
         "Assuming an annual salesperson revenue quota of $2,000,000, calculate quota attainment percentage and bonus tier per rep.",
         "Group by salesperson, sum revenue, divide by 2M quota.",
         "quota = 2_000_000.0\nrep_quota = df.groupby('salesperson')['revenue'].sum().reset_index()\nrep_quota['attainment_pct'] = (rep_quota['revenue'] / quota * 100).round(2)\nrep_quota['bonus_tier'] = np.where(rep_quota['attainment_pct'] >= 110, 'Tier 1 (120% Bonus)', np.where(rep_quota['attainment_pct'] >= 100, 'Tier 2 (100% Bonus)', 'Under Quota'))\nprint('Challenge 18 Solution: Sales Quota Attainment Table')\ndisplay(rep_quota.sort_values(by='attainment_pct', ascending=False))"),

        (19, "Expert", "Product Affinity Matrix via Binary Co-Occurrence",
         "Calculate how frequently pairs of product categories are purchased together by the same customer.",
         "Build binary customer-category matrix, dot product with transpose.",
         "cust_cat_mat = pd.crosstab(df['customer_id'], df['product_category']).clip(upper=1)\naffinity_mat = cust_cat_mat.T.dot(cust_cat_mat)\nprint('Challenge 19 Solution: Customer Category Co-Occurrence Matrix')\ndisplay(affinity_mat)"),

        (20, "Expert", "Comprehensive Churn Risk Feature Matrix",
         "Engineer 4 group-level behavioral features per customer: total spend, order count, days since last order, and average rating given.",
         "Named aggregation on customer_id combining temporal, volume, financial, and feedback metrics.",
         "ref_date = df['date'].max()\nchurn_features = df.groupby('customer_id').agg(\n    lifetime_spend=('revenue', 'sum'),\n    total_orders=('transaction_id', 'count'),\n    days_inactive=('date', lambda s: (ref_date - s.max()).days),\n    avg_rating_given=('customer_rating', 'mean')\n).round(2).reset_index()\nprint('Challenge 20 Solution: Customer Behavioral Churn Feature Matrix')\ndisplay(churn_features.head(5))")
    ]

    for num, tier, title, context, req, sol in challenges_meta:
        cells.append(('markdown', f"""---
### 🏆 Challenge {num} [{tier}]: {title}

**Business Scenario**: {context}
**Requirements & Strategy**: {req}
"""))
        cells.append(('code', f"# Challenge {num} Reference Implementation\n{sol}"))

    # Section 55: Master Project
    cells.append(('markdown', """---
# 🚀 55. Master Project: Building a Production Business Analytics Engine with Pandas

In this project, we engineer a **modular, production-grade Business Analytics Engine**.
Rather than writing ad-hoc scripts, professional data scientists build reusable analytical functions that ingest any compliant transaction DataFrame and output standardized executive intelligence packages.

### Engine Module Architecture:
1. `revenue_by_group(df, group_columns)`
2. `profit_by_group(df, group_columns)`
3. `customer_summary(df)`
4. `product_summary(df)`
5. `regional_summary(df)`
6. `top_n_within_group(df, group_col, value_col, n=3)`
7. `generate_executive_dashboard(df)`
"""))

    cells.append(('code', """# Master Project: Reusable Business Analytics Engine Implementation

class BusinessAnalyticsEngine:
    \"\"\"
    Production-grade analytical engine for multi-dimensional business performance analysis.
    \"\"\"
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def revenue_by_group(self, group_columns):
        \"\"\"Summarizes revenue, transaction volume, and average order value.\"\"\"
        if isinstance(group_columns, str):
            group_columns = [group_columns]
        res = self.df.groupby(group_columns, as_index=False).agg(
            total_revenue=("revenue", "sum"),
            order_count=("transaction_id", "count"),
            aov=("revenue", "mean")
        ).sort_values(by="total_revenue", ascending=False).reset_index(drop=True)
        res["share_pct"] = ((res["total_revenue"] / res["total_revenue"].sum()) * 100).round(2)
        return res

    def profit_by_group(self, group_columns):
        \"\"\"Calculates true weighted profit margin and profit contribution.\"\"\"
        if isinstance(group_columns, str):
            group_columns = [group_columns]
        res = self.df.groupby(group_columns, as_index=False).agg(
            total_revenue=("revenue", "sum"),
            total_cost=("cost", "sum"),
            total_profit=("profit", "sum")
        ).sort_values(by="total_profit", ascending=False).reset_index(drop=True)
        res["weighted_margin_pct"] = ((res["total_profit"] / res["total_revenue"]) * 100).round(2)
        return res

    def customer_summary(self):
        \"\"\"Profiles customer cohorts across segments with LTV and frequency.\"\"\"
        res = self.df.groupby("customer_segment", as_index=False).agg(
            unique_accounts=("customer_id", "nunique"),
            total_transactions=("transaction_id", "count"),
            total_revenue=("revenue", "sum"),
            avg_rating=("customer_rating", "mean")
        )
        res["rev_per_customer"] = (res["total_revenue"] / res["unique_accounts"]).round(2)
        res["orders_per_customer"] = (res["total_transactions"] / res["unique_accounts"]).round(2)
        return res.sort_values(by="total_revenue", ascending=False).reset_index(drop=True)

    def product_summary(self):
        \"\"\"Measures category unit economics, volume, and discount levels.\"\"\"
        res = self.df.groupby("product_category", as_index=False).agg(
            units_sold=("quantity", "sum"),
            total_revenue=("revenue", "sum"),
            total_profit=("profit", "sum"),
            avg_discount=("discount", "mean")
        )
        res["blended_margin_pct"] = ((res["total_profit"] / res["total_revenue"]) * 100).round(2)
        res["avg_discount_pct"] = (res["avg_discount"] * 100).round(2)
        return res.sort_values(by="total_revenue", ascending=False).reset_index(drop=True)

    def regional_summary(self):
        \"\"\"Builds complete geographical scorecard.\"\"\"
        res = self.df.groupby("region", as_index=False).agg(
            active_cities=("city", "nunique"),
            total_revenue=("revenue", "sum"),
            total_profit=("profit", "sum"),
            unique_buyers=("customer_id", "nunique")
        )
        res["regional_margin_pct"] = ((res["total_profit"] / res["total_revenue"]) * 100).round(2)
        return res.sort_values(by="total_revenue", ascending=False).reset_index(drop=True)

    def top_n_within_group(self, group_col: str, value_col: str, n: int = 3):
        \"\"\"Extracts the top-N records within each group partition.\"\"\"
        ranked = self.df.sort_values(by=[group_col, value_col], ascending=[True, False])
        return ranked.groupby(group_col).head(n).reset_index(drop=True)

    def generate_executive_package(self):
        \"\"\"Runs end-to-end audit package.\"\"\"
        print(\"=\" * 80)
        print(\"EXECUTIVE BUSINESS ANALYTICS PACKAGE GENERATED\")
        print(\"=\" * 80)
        print(\"\\n--- 1. Regional Scorecard ---\")
        display(self.regional_summary())
        print(\"\\n--- 2. Customer Cohort Profile ---\")
        display(self.customer_summary())
        print(\"\\n--- 3. Product Category Health ---\")
        display(self.product_summary())
        print(\"=\" * 80)

# Instantiate and Execute the Analytics Engine
engine = BusinessAnalyticsEngine(df)
engine.generate_executive_package()
"""))

    # Section 56: Expert Project
    cells.append(('markdown', """---
# 👑 56. Expert Project: Enterprise B2B SaaS Subscriptions & Churn Analytics

### Business Context:
You are hired by **CloudScale Technologies**, an enterprise B2B SaaS provider.
You receive a brand-new dataset of **15,000 subscription events** representing enterprise contracts.
Management does **not** specify which Pandas operations to use.

You must autonomously:
1. Identify primary dimensions, measures, and temporal attributes.
2. Formulate essential SaaS KPIs:
   - **Monthly Recurring Revenue (MRR)**
   - **Net Revenue Retention (NRR)**
   - **Annual Contract Value (ACV)**
   - **Churn Rate by Plan Tier**
3. Select appropriate aggregation strategies (avoiding unweighted averages).
4. Build a comprehensive cross-tabular executive reporting deck.
"""))

    cells.append(('code', """# Expert Project: Generate Enterprise SaaS Dataset & Autonomously Solve

rng_saas = np.random.default_rng(101)
N_SAAS = 15_000

plans = [\"Starter\", \"Professional\", \"Enterprise\", \"Ultimate Scale\"]
billing_cycles = [\"Monthly\", \"Annual\"]
industries = [\"FinTech\", \"HealthCare\", \"E-Commerce\", \"Manufacturing\", \"EdTech\"]
regions_saas = [\"North America\", \"EMEA\", \"APAC\", \"LATAM\"]

# Synthetic SaaS Contract Data
base_mrr = {\"Starter\": 150.0, \"Professional\": 650.0, \"Enterprise\": 2400.0, \"Ultimate Scale\": 6500.0}
sampled_plans = rng_saas.choice(plans, size=N_SAAS, p=[0.35, 0.35, 0.22, 0.08])
sampled_cycles = rng_saas.choice(billing_cycles, size=N_SAAS, p=[0.40, 0.60])
sampled_industries = rng_saas.choice(industries, size=N_SAAS)
sampled_saas_regions = rng_saas.choice(regions_saas, size=N_SAAS, p=[0.45, 0.28, 0.20, 0.07])

# Seats, usage, churn
seats = []
mrr_vals = []
for p in sampled_plans:
    base = base_mrr[p]
    s_count = int(rng_saas.integers(5, 50) if p in [\"Starter\", \"Professional\"] else rng_saas.integers(50, 500))
    seats.append(s_count)
    mrr_vals.append(round(base * rng_saas.uniform(0.90, 1.15), 2))

# Status: Active, Upgraded, Churned
statuses_saas = rng_saas.choice([\"Active\", \"Upgraded\", \"Churned\"], size=N_SAAS, p=[0.74, 0.16, 0.10])
nps_scores = rng_saas.choice([7, 8, 9, 10, np.nan, 4, 5], size=N_SAAS, p=[0.25, 0.30, 0.20, 0.10, 0.10, 0.03, 0.02])

df_saas = pd.DataFrame({
    \"contract_id\": [f\"CNT-{i:06d}\" for i in range(1, N_SAAS + 1)],
    \"account_id\": [f\"ACC-{rng_saas.integers(1000, 3500)}\" for _ in range(N_SAAS)],
    \"plan_tier\": sampled_plans,
    \"billing_cycle\": sampled_cycles,
    \"industry\": sampled_industries,
    \"region\": sampled_saas_regions,
    \"seats\": seats,
    \"mrr\": mrr_vals,
    \"status\": statuses_saas,
    \"nps_score\": nps_scores
})

# Calculate ARR (Annual Recurring Revenue)
df_saas[\"arr\"] = df_saas[\"mrr\"] * 12.0

print(f\"SaaS Contract Dataset: {df_saas.shape[0]:,} rows x {df_saas.shape[1]} columns\")
print(f\"Total Contracted ARR: ${df_saas['arr'].sum():,.2f}\")
df_saas.head(4)
"""))

    cells.append(('code', """# Expert Project: Autonomous End-to-End Analytical Solution

# 1. SaaS Tier Performance Scorecard
saas_tier_summary = df_saas.groupby(\"plan_tier\").agg(
    total_contracts=(\"contract_id\", \"count\"),
    total_arr=(\"arr\", \"sum\"),
    avg_mrr=(\"mrr\", \"mean\"),
    churn_rate=(\"status\", lambda s: round((s == \"Churned\").mean() * 100, 2)),
    avg_nps=(\"nps_score\", \"mean\")
).round(2).reset_index()

saas_tier_summary[\"arr_share_pct\"] = (
    (saas_tier_summary[\"total_arr\"] / saas_tier_summary[\"total_arr\"].sum()) * 100
).round(2)
saas_tier_summary[\"total_arr\"] = saas_tier_summary[\"total_arr\"].map(\"${:,.2f}\".format)
saas_tier_summary[\"avg_mrr\"] = saas_tier_summary[\"avg_mrr\"] .map(\"${:,.2f}\".format)
saas_tier_summary[\"churn_rate\"] = saas_tier_summary[\"churn_rate\"].map(\"{:.2f}%\".format)

print(\"--- 1. SaaS Plan Tier Performance & Churn Scorecard ---\")
display(saas_tier_summary)

# 2. Industry x Billing Cycle ARR Pivot Table
industry_pivot = pd.pivot_table(
    df_saas,
    values=\"arr\",
    index=\"industry\",
    columns=\"billing_cycle\",
    aggfunc=\"sum\",
    margins=True,
    margins_name=\"Total ARR\"
).round(2)

print(\"\\n--- 2. Contracted ARR Matrix by Industry & Billing Cycle ($) ---\")
display(industry_pivot.map(\"${:,.2f}\".format))

# 3. Churn Propensity Crosstab Normalized by Industry
churn_ct = pd.crosstab(
    df_saas[\"industry\"],
    df_saas[\"status\"],
    normalize=\"index\"
) * 100.0

print(\"\\n--- 3. Contract Status Distribution per Industry (Row % sums to 100%) ---\")
display(churn_ct.round(2).map(\"{:.2f}%\".format))
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 08 loaded successfully with {len(get_cells())} cells.")
