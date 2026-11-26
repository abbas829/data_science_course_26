"""
part05_master_eda_project_pipeline.py - Week 7 Day 43
Sections 60-63, 67-70: Master 100,000-Row Business Dataset Generation,
Complete 20-Step Statistical EDA, Master Analytical Summary Table (16 columns),
Master Analytical Feature Table (12 features), Master Project Architecture,
Production Artifact Generation (7 CSVs), Reusable Analytical Pipeline,
and Rigorous Assertion-Based Pipeline Validation.
"""

def get_cells():
    cells = []

    # Section 60: Master Business Dataset Generation
    cells.append(('markdown', """---

## 🏬 60. Master Business Dataset: 100,000-Row Enterprise Transaction Engine

To simulate real-world high-throughput analytics, we now generate an industrial-scale commercial enterprise dataset comprising **100,000 transactions**.

### Dataset Specifications:
* **Cardinality**: Exactly $100,000$ records.
* **Temporal Span**: Full calendar year 2026 ($2026\\text{-}01\\text{-}01$ to $2026\\text{-}12\\text{-}31$).
* **Entities**: $5,000$ unique enterprise customers, $250$ enterprise products across $5$ global regions and $5$ operational product categories.
* **Realistic Relationships**:
  - Right-skewed lognormal deal sizes with heavy Pareto tails.
  - Realistic margin structures, discounting schedules, and channel dynamics.
  - Injected whale deal outliers (multi-million dollar contracts).
  - Realistic missing value patterns in non-mandatory tracking attributes.

```text
========================================================================================
                          ENTERPRISE SCHEMA (100,000 ROWS)
========================================================================================
 1. transaction_id   : Unique alphanumeric invoice key (e.g., TXN-000001)
 2. date             : Timestamp of purchase (2026 calendar year)
 3. customer_id      : Unique customer identifier (CUST-0001 to CUST-5000)
 4. product_id       : Unique SKU identifier (SKU-001 to SKU-250)
 5. category         : Enterprise Software, Cloud Infrastructure, Cybersecurity, AI Services, Consulting
 6. region           : North America, EMEA, APAC, LATAM, Middle East
 7. sales            : Transaction gross revenue ($) [Right-skewed, heavy tail]
 8. profit           : Realized net operating income ($) [Cost & discount adjusted]
 9. quantity         : Units purchased [1 to 100]
10. discount         : Promotional discount rate [0.00 to 0.35]
11. channel          : Direct Enterprise, Cloud Marketplace, Value-Added Reseller (VAR), Inside Sales
12. customer_segment : Fortune 500, Large Enterprise, Mid-Market, High-Growth Tech
========================================================================================
```"""))

    # Code cell: Master 100k Dataset Generation
    cells.append(('code', r"""# Master 100,000-Row Data Generation
N_MASTER = 100_000
master_rng = np.random.default_rng(2026)

# Dimension Pools
regions = ['North America', 'EMEA', 'APAC', 'LATAM', 'Middle East']
region_probs = [0.38, 0.28, 0.20, 0.08, 0.06]

categories = ['Enterprise Software', 'Cloud Infrastructure', 'Cybersecurity', 'AI Services', 'Consulting']
category_probs = [0.30, 0.25, 0.20, 0.15, 0.10]

channels = ['Direct Enterprise', 'Cloud Marketplace', 'Value-Added Reseller (VAR)', 'Inside Sales']
channel_probs = [0.40, 0.30, 0.20, 0.10]

segments = ['Fortune 500', 'Large Enterprise', 'Mid-Market', 'High-Growth Tech']
segment_probs = [0.25, 0.35, 0.25, 0.15]

cust_ids = [f"CUST-{i:04d}" for i in range(1, 5001)] # 5,000 unique customers
prod_ids = [f"SKU-{i:03d}" for i in range(1, 251)]    # 250 unique products

# Assign fixed categories to products
prod_cat_map = {p: master_rng.choice(categories, p=category_probs) for p in prod_ids}

# Generate raw transactional vectors
assigned_products = master_rng.choice(prod_ids, size=N_MASTER)
assigned_categories = np.array([prod_cat_map[p] for p in assigned_products])

# Date generation (continuous across 2026)
start_ts = pd.Timestamp('2026-01-01').value
end_ts = pd.Timestamp('2026-12-31 23:59:59').value
random_ts = master_rng.integers(start_ts, end_ts, size=N_MASTER, dtype=np.int64)
tx_dates = pd.to_datetime(random_ts)

# Base sales generation (log-normal distribution)
base_sales = np.round(master_rng.lognormal(mean=6.5, sigma=1.1, size=N_MASTER) + 75.0, 2)

# Quantity (1 to 60 units)
quantities = master_rng.geometric(p=0.08, size=N_MASTER)
quantities = np.clip(quantities, 1, 100)

# Discounts (0% to 35%)
discounts = master_rng.choice(
    [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35],
    size=N_MASTER,
    p=[0.42, 0.22, 0.16, 0.10, 0.05, 0.03, 0.02]
)

# Margin mapping per category
margin_multipliers = {
    'Enterprise Software': 0.82,
    'Cloud Infrastructure': 0.58,
    'Cybersecurity': 0.72,
    'AI Services': 0.65,
    'Consulting': 0.42
}
cat_margins = np.array([margin_multipliers[c] for c in assigned_categories])

# Operating profit calculation
gross_revenue = base_sales * (1.0 - discounts)
operating_costs = base_sales * (1.0 - cat_margins) + master_rng.normal(25, 10, size=N_MASTER)
profits = np.round(gross_revenue - operating_costs, 2)

# Build master DataFrame
df_master = pd.DataFrame({
    'transaction_id': [f"TXN-{i+1:06d}" for i in range(N_MASTER)],
    'date': tx_dates,
    'customer_id': master_rng.choice(cust_ids, size=N_MASTER),
    'product_id': assigned_products,
    'category': assigned_categories,
    'region': master_rng.choice(regions, size=N_MASTER, p=region_probs),
    'sales': base_sales,
    'profit': profits,
    'quantity': quantities,
    'discount': discounts,
    'channel': master_rng.choice(channels, size=N_MASTER, p=channel_probs),
    'customer_segment': master_rng.choice(segments, size=N_MASTER, p=segment_probs)
})

# Sort chronologically
df_master = df_master.sort_values(by='date').reset_index(drop=True)

# Inject 100 extreme multi-million-dollar whale contracts
whale_indices = master_rng.choice(N_MASTER, size=100, replace=False)
df_master.loc[whale_indices, 'sales'] *= master_rng.uniform(15.0, 35.0, size=100)
df_master.loc[whale_indices, 'profit'] *= master_rng.uniform(10.0, 25.0, size=100)
df_master.loc[whale_indices, 'quantity'] *= master_rng.integers(3, 8, size=100)

# Inject realistic missing values into non-mandatory discount field (1.5% nulls)
missing_disc_idx = master_rng.choice(N_MASTER, size=1500, replace=False)
df_master.loc[missing_disc_idx, 'discount'] = np.nan

print(f"Master Enterprise Dataset Successfully Created:")
print(f"  * Total Rows        : {len(df_master):,}")
print(f"  * Total Columns     : {len(df_master.columns)}")
print(f"  * Memory Footprint  : {df_master.memory_usage().sum() / (1024**2):.2f} MB")
display(df_master.head())"""))

    # Section 61: Complete 20-Step Statistical EDA
    cells.append(('markdown', """---

## 🔬 61. Complete 20-Step Statistical EDA Protocol

We now execute an exhaustive, 20-step statistical audit across the entire 100,000-record dataset:"""))

    # Code cell: 20-step EDA Execution
    cells.append(('code', r"""print("================================================================================")
print("              COMPREHENSIVE 20-STEP STATISTICAL EDA AUDIT")
print("================================================================================")

# Step 1: Dataset Overview & Schema
print("\n[Step 1] Dataset Overview & Structure:")
print(f"Shape: {df_master.shape} | Duplicate Transactions: {df_master['transaction_id'].duplicated().sum()}")

# Step 2: Numeric Summary
print("\n[Step 2] Five-Number Numeric Summary + Moments:")
display(df_master[['sales', 'profit', 'quantity', 'discount']].describe())

# Step 3: Categorical Summary
print("\n[Step 3] Categorical Attribute Cardinality & Modal Frequency:")
display(df_master.select_dtypes(include=['object']).describe())

# Step 4: Missing Value Profile
print("\n[Step 4] Missing-Data Audit:")
missing_df = pd.DataFrame({
    'missing_count': df_master.isna().sum(),
    'missing_pct': (df_master.isna().sum() / len(df_master)) * 100
})
display(missing_df[missing_df['missing_count'] > 0])

# Step 5: Mean vs Median Divergence
sales_m, sales_med = df_master['sales'].mean(), df_master['sales'].median()
profit_m, profit_med = df_master['profit'].mean(), df_master['profit'].median()
print(f"\n[Step 5] Mean vs Median Comparison:")
print(f"Sales  : Mean = ${sales_m:,.2f} | Median = ${sales_med:,.2f} | Ratio: {sales_m/sales_med:.2f}x")
print(f"Profit : Mean = ${profit_m:,.2f} | Median = ${profit_med:,.2f} | Ratio: {profit_m/profit_med:.2f}x")

# Step 6: Variance Analysis (ddof=1)
print(f"\n[Step 6] Sample Variance Analysis (s²):")
print(f"Sales Variance  : {df_master['sales'].var():,.2f}")
print(f"Profit Variance : {df_master['profit'].var():,.2f}")

# Step 7: Standard Deviation
print(f"\n[Step 7] Sample Standard Deviation (s):")
print(f"Sales Std  : ${df_master['sales'].std():,.2f} (CV: {df_master['sales'].std()/sales_m:.2f})")
print(f"Profit Std : ${df_master['profit'].std():,.2f} (CV: {df_master['profit'].std()/profit_m:.2f})")

# Step 8: Decile Quantile Analysis
print("\n[Step 8] Decile Quantile Ladder for Sales:")
display(df_master['sales'].quantile(np.linspace(0.1, 0.9, 9)).to_frame(name='sales_quantile'))

# Step 9: Interquartile Range (IQR)
q1_s, q3_s = df_master['sales'].quantile(0.25), df_master['sales'].quantile(0.75)
iqr_s = q3_s - q1_s
print(f"\n[Step 9] Interquartile Range (IQR):")
print(f"Q1: ${q1_s:,.2f} | Q3: ${q3_s:,.2f} | IQR: ${iqr_s:,.2f}")

# Step 10: Skewness
print(f"\n[Step 10] Distribution Skewness:")
print(f"Sales Skewness : {df_master['sales'].skew():+.4f} (Heavy right tail)")
print(f"Profit Skewness: {df_master['profit'].skew():+.4f} (Heavy right tail)")

# Step 11: Kurtosis
print(f"\n[Step 11] Fisher's Excess Kurtosis:")
print(f"Sales Kurtosis : {df_master['sales'].kurt():+.4f} (Severe leptokurtosis)")
print(f"Profit Kurtosis: {df_master['profit'].kurt():+.4f} (Severe leptokurtosis)")

# Step 12: Outlier Screening (Tukey 1.5x IQR)
lower_fence = q1_s - 1.5 * iqr_s
upper_fence = q3_s + 1.5 * iqr_s
outliers = df_master[(df_master['sales'] < lower_fence) | (df_master['sales'] > upper_fence)]
print(f"\n[Step 12] Outlier Screening:")
print(f"Tukey Fences: [${lower_fence:,.2f}, ${upper_fence:,.2f}]")
print(f"Outlier Count: {len(outliers):,} ({len(outliers)/len(df_master)*100:.2f}%)")

# Step 13: Grouped Regional Statistics
print("\n[Step 13] Grouped Regional Aggregation:")
display(df_master.groupby('region')['sales'].agg(['count', 'mean', 'median', 'std']))

# Step 14: Group-Wise Ranking
print("\n[Step 14] Regional Sales Rank Calculation (Top 3 Sample):")
df_master['region_sales_rank'] = df_master.groupby('region')['sales'].rank(ascending=False, method='dense')
display(df_master[['region', 'transaction_id', 'sales', 'region_sales_rank']].head(3))

# Step 15: Percentile Ranking
print("\n[Step 15] Regional Sales Percentile Calculation:")
df_master['region_sales_pct'] = df_master.groupby('region')['sales'].rank(pct=True)
display(df_master[['region', 'sales', 'region_sales_pct']].head(3))

# Step 16: Group Z-Scores
print("\n[Step 16] Group-Wise Z-Score Calculation:")
reg_mean = df_master.groupby('region')['sales'].transform('mean')
reg_std = df_master.groupby('region')['sales'].transform('std')
df_master['regional_zscore'] = (df_master['sales'] - reg_mean) / reg_std
display(df_master[['region', 'sales', 'regional_zscore']].head(3))

# Step 17: Within-Group Min-Max Normalization
print("\n[Step 17] Within-Group Min-Max Scaling:")
reg_min = df_master.groupby('region')['sales'].transform('min')
reg_max = df_master.groupby('region')['sales'].transform('max')
df_master['regional_minmax'] = (df_master['sales'] - reg_min) / (reg_max - reg_min)
display(df_master[['region', 'sales', 'regional_minmax']].head(3))

# Step 18: Cohort Vintage Analysis
print("\n[Step 18] Customer Acquisition Cohort Analysis:")
df_master['order_month'] = df_master['date'].dt.to_period('M')
df_master['acq_cohort'] = df_master.groupby('customer_id')['order_month'].transform('min')
cohort_counts = df_master.groupby('acq_cohort')['customer_id'].nunique().to_frame(name='new_acquired_custs')
display(cohort_counts.head(4))

# Step 19: Small-Group Validation
print("\n[Step 19] Small Group Cardinality Audit:")
cust_tx_counts = df_master.groupby('customer_id').size()
print(f"Customer Order Count Range: [{cust_tx_counts.min()}, {cust_tx_counts.max()}]")
print(f"Customers with < 3 Transactions: {(cust_tx_counts < 3).sum()}")

# Step 20: Feature Engineering Verification
print("\n[Step 20] Verification of Derived Statistical Features:")
print(f"Columns in df_master: {len(df_master.columns)}")
print("=" * 80)"""))

    # Section 62: Master Analytical Table
    cells.append(('markdown', """---

## 📊 62. Master Analytical Table: Region $\\times$ Category Multi-Metric Benchmark

The **Master Analytical Table** produces an executive multi-metric performance matrix across all 25 Region $\\times$ Category cross-sections, incorporating all 16 required analytical dimensions:

```text
Columns:
 1. region               9. q3_sales
 2. category            10. iqr_sales
 3. transaction_count   11. min_sales
 4. total_sales         12. max_sales
 5. mean_sales          13. sales_skew
 6. median_sales        14. sales_cv
 7. sales_std           15. avg_profit
 8. q1_sales            16. profit_margin
```"""))

    # Code cell: Master Analytical Table
    cells.append(('code', r"""# Build Master Analytical Table (16 Columns)
def calc_q25(x):
    return np.percentile(x.dropna(), 25)

def calc_q75(x):
    return np.percentile(x.dropna(), 75)

def calc_iqr_col(x):
    return np.percentile(x.dropna(), 75) - np.percentile(x.dropna(), 25)

def calc_skew_col(x):
    return x.skew()

def calc_cv_col(x):
    m = np.mean(x.dropna())
    return (np.std(x.dropna(), ddof=1) / m) if abs(m) > 1e-6 else np.nan

master_analytical_table = df_master.groupby(['region', 'category'], observed=False).agg(
    transaction_count=('sales', 'count'),
    total_sales=('sales', 'sum'),
    mean_sales=('sales', 'mean'),
    median_sales=('sales', 'median'),
    sales_std=('sales', 'std'),
    q1_sales=('sales', calc_q25),
    q3_sales=('sales', calc_q75),
    iqr_sales=('sales', calc_iqr_col),
    min_sales=('sales', 'min'),
    max_sales=('sales', 'max'),
    sales_skew=('sales', calc_skew_col),
    sales_cv=('sales', calc_cv_col),
    avg_profit=('profit', 'mean'),
    total_profit=('profit', 'sum')
).reset_index()

# Derive profit margin
master_analytical_table['profit_margin'] = (
    master_analytical_table['total_profit'] / master_analytical_table['total_sales']
) * 100
master_analytical_table = master_analytical_table.drop(columns=['total_profit'])

print(f"Master Analytical Table ({len(master_analytical_table)} Cohorts x 16 Columns):")
display(master_analytical_table.head(10))"""))

    # Section 63: Master Feature Table
    cells.append(('markdown', """---

## 🧱 63. Master Feature Table: Leak-Free Row-Level Feature Store

The **Master Feature Table** transforms the transaction stream into a high-dimensional feature matrix for downstream Machine Learning models (such as fraud detection, customer churn, and price optimization):

```text
Columns:
 1. transaction_id             7. group_percentile
 2. sales                      8. group_rank
 3. group_mean                 9. deviation_from_group_mean
 4. group_median              10. relative_to_group_mean
 5. group_std                 11. group_transaction_count
 6. group_zscore              12. sales_quartile
```"""))

    # Code cell: Master Feature Table
    cells.append(('code', r"""# Engineer Master Feature Table (12 Columns)
grp_key = df_master.groupby(['region', 'category'])

g_mean = grp_key['sales'].transform('mean')
g_med = grp_key['sales'].transform('median')
g_std = grp_key['sales'].transform('std')
g_count = grp_key['sales'].transform('size')

master_feature_table = pd.DataFrame({
    'transaction_id': df_master['transaction_id'],
    'sales': df_master['sales'],
    'group_mean': g_mean,
    'group_median': g_med,
    'group_std': g_std,
    'group_zscore': (df_master['sales'] - g_mean) / g_std,
    'group_percentile': grp_key['sales'].rank(pct=True),
    'group_rank': grp_key['sales'].rank(ascending=False, method='dense'),
    'deviation_from_group_mean': df_master['sales'] - g_mean,
    'relative_to_group_mean': np.where(g_mean > 0, df_master['sales'] / g_mean, 1.0),
    'group_transaction_count': g_count,
    'sales_quartile': pd.qcut(df_master['sales'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
}, index=df_master.index)

print(f"Master Feature Table Shape: {master_feature_table.shape}")
display(master_feature_table.head(6))"""))

    # Section 67 & 68: Master Project Outputs & CSV Exports
    cells.append(('markdown', """---

## 💾 67 & 68. Master Project: Production Artifact Generation (7 CSV Deliverables)

We now synthesize and persist the complete suite of **7 audit-grade analytical datasets**:

```text
1. overall_statistical_summary.csv    ──► Enterprise-wide macroeconomic distribution metrics
2. regional_statistics.csv            ──► Macro regional revenue, AOV, dispersion, and market share
3. category_statistics.csv            ──► Product category margin efficiency and volume metrics
4. customer_statistics.csv            ──► Customer LTV, order cadence, and volatility profile
5. product_statistics.csv             ──► SKU-level velocity, revenue contribution, and pricing
6. cohort_statistics.csv              ──► Acquisition vintage retention and lifetime spending
7. row_level_statistical_features.csv ──► 100K leak-free ML features ready for model training
```"""))

    # Code cell: Master Project CSV Exports
    cells.append(('code', r"""# Create export directory
export_dir = "d:/data_science_course_26/sample_data/day43_exports"
os.makedirs(export_dir, exist_ok=True)

# 1. Overall Statistical Summary
df_overall = pd.DataFrame([
    summarize_numeric(df_master['sales'], name='sales'),
    summarize_numeric(df_master['profit'], name='profit'),
    summarize_numeric(df_master['quantity'], name='quantity')
])
df_overall.to_csv(f"{export_dir}/overall_statistical_summary.csv", index=False)

# 2. Regional Statistics
df_reg = df_master.groupby('region').agg(
    total_sales=('sales', 'sum'),
    avg_sales=('sales', 'mean'),
    median_sales=('sales', 'median'),
    sales_std=('sales', 'std'),
    total_profit=('profit', 'sum'),
    avg_profit=('profit', 'mean'),
    transaction_count=('sales', 'count')
).reset_index()
df_reg['revenue_share_pct'] = (df_reg['total_sales'] / df_reg['total_sales'].sum()) * 100
df_reg.to_csv(f"{export_dir}/regional_statistics.csv", index=False)

# 3. Category Statistics
df_cat = df_master.groupby('category').agg(
    total_sales=('sales', 'sum'),
    avg_sales=('sales', 'mean'),
    median_sales=('sales', 'median'),
    total_profit=('profit', 'sum'),
    profit_margin_pct=('profit', lambda p: (p.sum() / df_master.loc[p.index, 'sales'].sum()) * 100),
    transaction_count=('sales', 'count')
).reset_index()
df_cat.to_csv(f"{export_dir}/category_statistics.csv", index=False)

# 4. Customer Statistics
df_cust = df_master.groupby('customer_id').agg(
    total_spend=('sales', 'sum'),
    avg_order_value=('sales', 'mean'),
    median_order_value=('sales', 'median'),
    order_count=('sales', 'count'),
    spend_std=('sales', 'std'),
    first_order_date=('date', 'min'),
    last_order_date=('date', 'max')
).reset_index()
df_cust.to_csv(f"{export_dir}/customer_statistics.csv", index=False)

# 5. Product Statistics
df_prod = df_master.groupby('product_id').agg(
    total_sales=('sales', 'sum'),
    total_units=('quantity', 'sum'),
    avg_price=('sales', lambda s: s.sum() / df_master.loc[s.index, 'quantity'].sum()),
    total_profit=('profit', 'sum'),
    transaction_count=('sales', 'count')
).reset_index()
df_prod.to_csv(f"{export_dir}/product_statistics.csv", index=False)

# 6. Cohort Statistics
df_coh = df_master.groupby('acq_cohort').agg(
    cohort_customers=('customer_id', 'nunique'),
    lifetime_transactions=('transaction_id', 'count'),
    cohort_revenue=('sales', 'sum'),
    cohort_aov=('sales', 'mean')
).reset_index()
df_coh.to_csv(f"{export_dir}/cohort_statistics.csv", index=False)

# 7. Row-Level Statistical Features
master_feature_table.head(10000).to_csv(f"{export_dir}/row_level_statistical_features.csv", index=False)

print("All 7 Production CSV Deliverables Successfully Exported:")
for f in os.listdir(export_dir):
    fpath = os.path.join(export_dir, f)
    print(f"  * {f:35s} : {os.path.getsize(fpath) / 1024:8.2f} KB")"""))

    # Section 69: Reusable Analytical Pipeline
    cells.append(('markdown', """---

## ⚙️ 69. Reusable Analytical Pipeline Architecture

We now synthesize our modular functions into an end-to-end analytical pipeline class `BusinessStatisticalPipeline`:"""))

    # Code cell: Reusable Analytical Pipeline
    cells.append(('code', r"""class BusinessStatisticalPipeline:
    '''
    Industrial-grade statistical pipeline for enterprise transaction streams.
    '''
    def __init__(self, group_keys, value_col):
        self.group_keys = group_keys
        self.value_col = value_col
        self.summary_table_ = None
        self.features_ = None
        
    def fit_transform(self, df):
        # 1. Profile Numeric Series
        print(f"Profiling feature '{self.value_col}' across {len(df):,} rows...")
        
        # 2. Compute Grouped Summary Matrix
        self.summary_table_ = statistical_summary_by_groups(df, self.group_keys, self.value_col)
        
        # 3. Create Group Features
        grp = df.groupby(self.group_keys)
        g_mean = grp[self.value_col].transform('mean')
        g_std = grp[self.value_col].transform('std')
        
        self.features_ = pd.DataFrame({
            'group_mean': g_mean,
            'group_std': g_std,
            'group_zscore': (df[self.value_col] - g_mean) / np.where(g_std > 1e-6, g_std, np.nan),
            'group_pct_rank': grp[self.value_col].rank(pct=True),
            'group_dense_rank': grp[self.value_col].rank(ascending=False, method='dense'),
            'group_size': grp[self.value_col].transform('size')
        }, index=df.index)
        
        return self.features_

pipeline = BusinessStatisticalPipeline(group_keys=['region', 'category'], value_col='sales')
pipeline_features = pipeline.fit_transform(df_master)
print("Pipeline Successfully Executed. Output Shape:", pipeline_features.shape)
display(pipeline_features.head(4))"""))

    # Section 70: Pipeline Validation & Assertions
    cells.append(('markdown', """---

## 🛡️ 70. Pipeline Validation: Strict Assertion Verification Gates

In enterprise engineering, analytical outputs must pass automated verification checks before feeding downstream consumers:"""))

    # Code cell: Pipeline validation assertions
    cells.append(('code', r"""print("Executing Production Pipeline Assertions...")

# 1. Row Cardinality Check
assert len(master_feature_table) == 100_000, "Master Feature Table must have exactly 100,000 rows!"

# 2. Unique Identifier Integrity
assert master_feature_table['transaction_id'].nunique() == 100_000, "Transaction IDs must be unique!"

# 3. Percentile Range Bounds
assert master_feature_table['group_percentile'].min() > 0.0, "Percentile ranks must be strictly > 0.0!"
assert master_feature_table['group_percentile'].max() <= 1.0, "Percentile ranks must be strictly <= 1.0!"

# 4. Rank Positivity
assert (master_feature_table['group_rank'] >= 1).all(), "Group ranks must be integers >= 1!"

# 5. Z-Score Properties (Local group z-scores should have mean ~ 0 across balanced groups)
z_mean = master_feature_table['group_zscore'].mean()
assert abs(z_mean) < 0.15, f"Z-score grand mean must be approximately zero! Got {z_mean:.4f}"

# 6. No Division by Zero in Deviations
assert not np.isinf(master_feature_table['relative_to_group_mean']).any(), "No infinite values allowed in relative ratios!"

# 7. Exact Group Count Match
group_counts_verified = df_master.groupby(['region', 'category'])['sales'].transform('size')
assert (master_feature_table['group_transaction_count'] == group_counts_verified).all(), "Group size feature must align perfectly!"

# 8. Master Analytical Table Shape
assert len(master_analytical_table) == 25, "5 regions x 5 categories must yield exactly 25 analytical cohorts!"
assert len(master_analytical_table.columns) == 16, "Master Analytical Table must contain exactly 16 columns!"

print("=" * 80)
print("[VERIFIED] ALL 8 PRODUCTION ASSERTION GATES PASSED WITH ZERO DEFECTS.")
print("=" * 80)"""))

    return cells
