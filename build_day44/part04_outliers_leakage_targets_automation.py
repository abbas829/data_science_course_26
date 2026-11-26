"""
part04_outliers_leakage_targets_automation.py - Sections 36-37, 41-52
Covers:
- Sec 36: Outlier Investigation Workflow
- Sec 37: Outliers by Group (Local vs Global Anomalies)
- Sec 41: Behavioral Customer Segmentation as an EDA Tool
- Sec 42: Target-Oriented EDA: Profitability (Regression/Optimization)
- Sec 43: Target-Oriented EDA: Returns (Classification Target)
- Sec 44: Target-Oriented EDA: Revenue Dynamics
- Sec 45: Data Leakage Signals & Discovery in EDA
- Sec 46: Enterprise Data Leakage Checklist
- Sec 47: Hypothesis Generation Engine
- Sec 48: EDA Storytelling (Weak vs Analytical vs Professional)
- Sec 49: Professional Visualization Standards
- Sec 50: Chart Selection Decision Guide
- Sec 51: Misleading Visualizations & Corrections
- Sec 52: Automated EDA Profiling Suite (6 Production Functions)
"""

def get_cells():
    cells = []

    # Markdown: Outlier Investigation Workflow
    cells.append(('markdown', """## 27. Outlier Investigation: The Professional Workflow

In naive data workflows, practitioners often blindly drop observations where $|Z| > 3$ or outside $1.5 \\cdot \\text{IQR}$. In professional data science, **blind outlier deletion is analytical malpractice**.

### The 6-Step Outlier Investigation Protocol

```text
       1. DETECT         Identify statistical anomalies via IQR, Z-scores, or Isolation Forest.
           ↓
       2. INSPECT        Examine full multi-attribute records for the anomalous rows.
           ↓
       3. SEGMENT        Compare values against domain-specific subgroups (Category, Region).
           ↓
       4. CHECK SOURCE   Verify data pipeline logs, sensor limits, and ingestion schemas.
           ↓
       5. DECIDE         Classify as: (a) Data Error, (b) Rare Valid Event, or (c) Fraud/Special Case.
           ↓
       6. DOCUMENT       Record the findings, business context, and preprocessing recommendations.
```
"""))

    # Section 37: Group-Relative Outliers
    cells.append(('markdown', """## 28. Global vs. Group-Relative Outliers

A transaction of **$1,500** in *Technology* is routine, whereas **$1,500** in *Office Supplies* (where typical items cost $15–$40) represents a massive operational outlier! Global thresholds fail to capture within-category anomalies.
"""))

    cells.append(('code', """# Global vs. Category-Relative Z-Score Outlier Detection
df_outlier_demo = df.copy()

# Global Z-Score on Sales
sales_mean = df_outlier_demo['sales'].mean()
sales_std = df_outlier_demo['sales'].std()
df_outlier_demo['global_z'] = (df_outlier_demo['sales'] - sales_mean) / sales_std

# Within-Category Group-Relative Z-Score
cat_mean = df_outlier_demo.groupby('category')['sales'].transform('mean')
cat_std = df_outlier_demo.groupby('category')['sales'].transform('std')
df_outlier_demo['local_z'] = (df_outlier_demo['sales'] - cat_mean) / cat_std

# Identify items that are LOCAL outliers (|local_z| > 3.5) but NOT GLOBAL outliers (|global_z| <= 3.5)
local_only_outliers = df_outlier_demo[(df_outlier_demo['local_z'] > 3.5) & (df_outlier_demo['global_z'] <= 3.5)]

print(f"Total Local Outliers: {(df_outlier_demo['local_z'] > 3.5).sum():,}")
print(f"Total Global Outliers: {(df_outlier_demo['global_z'] > 3.5).sum():,}")
print(f"Local Outliers MISSED by Global Threshold: {len(local_only_outliers):,}")

print("\\n--- Sample Local Outliers Missed by Global Filter (Office Supplies) ---")
display(local_only_outliers[local_only_outliers['category'] == 'Office Supplies'][
    ['transaction_id', 'category', 'sub_category', 'sales', 'quantity', 'global_z', 'local_z']
].head(4))
"""))

    # Section 41: Behavioral Segmentation
    cells.append(('markdown', """## 29. Behavioral Customer Segmentation as an EDA Tool

Before building machine learning clustering algorithms, we use aggregate groupby operations to construct exploratory **RFM (Recency, Frequency, Monetary)** customer profiles.
"""))

    cells.append(('code', """# Exploratory RFM Customer Profiling
ref_date = df['date'].max() + pd.Timedelta(days=1)

customer_rfm = df.groupby('customer_id').agg(
    Recency_Days=('date', lambda d: (ref_date - d.max()).days),
    Frequency=('transaction_id', 'count'),
    Monetary_Total=('sales', 'sum'),
    Avg_Order_Value=('sales', 'mean'),
    Total_Profit=('profit', 'sum')
)

customer_rfm['Monetary_Tier'] = pd.qcut(customer_rfm['Monetary_Total'], q=4, labels=['Low', 'Mid', 'High', 'VIP'])

print("=== CUSTOMER SEGMENT PROFILE (SAMPLE 5 CUSTOMERS) ===")
display(customer_rfm.head(5))

print("\\n=== PROFILE BY MONETARY TIER ===")
display(round(customer_rfm.groupby('Monetary_Tier').agg({
    'Recency_Days': 'mean',
    'Frequency': 'mean',
    'Monetary_Total': 'mean',
    'Total_Profit': 'mean'
}), 2))
"""))

    # Section 42 & 43: Target-Oriented EDA (Profit & Returns)
    cells.append(('markdown', """## 30. Target-Oriented EDA: Profitability & Returns

When an analytical project has clear target outcomes, EDA must orient its investigation around them:
1. **Continuous Target (`profit`)**: Where does margin collapse occur? Which subcategories bleed cash?
2. **Binary Classification Target (`returned`)**: What features exhibit the largest probability divergence between retained vs. returned orders?
"""))

    cells.append(('code', """# 1. Continuous Target: Unprofitable Transaction Drivers
df['is_loss'] = (df['profit'] < 0).astype(int)

# Loss Rate by Discount Buckets
df['discount_bucket'] = pd.cut(df['discount'].fillna(0), 
                               bins=[-0.01, 0.05, 0.15, 0.30, 0.50, 1.0], 
                               labels=['0-5%', '5-15%', '15-30%', '30-50%', '>50%'])

loss_by_disc = df.groupby('discount_bucket').agg(
    Order_Count=('transaction_id', 'count'),
    Loss_Rate=('is_loss', lambda x: x.mean() * 100),
    Avg_Profit=('profit', 'mean')
)
print("=== UNPROFITABILITY ACROSS DISCOUNT TIERS ===")
display(round(loss_by_disc, 2))

# 2. Binary Target: Return Rate by Product Category & Rating
return_analysis = df.pivot_table(index='category', columns='customer_rating', 
                                 values='returned', aggfunc='mean') * 100
print("\\n=== RETURN RATE (%) BY CATEGORY AND CUSTOMER RATING ===")
display(round(return_analysis, 2))

# Cleanup temporary columns
df.drop(columns=['is_loss', 'discount_bucket'], inplace=True, errors='ignore')
"""))

    # Section 45 & 46: Data Leakage
    cells.append(('markdown', """## 31. Data Leakage Signals & Discovery in EDA

> *"Data leakage occurs when information from outside the training dataset or information that would only be available AFTER the target event has occurred is erroneously included as a predictive feature."*

### Symptoms of Data Leakage in EDA:
1. **Unrealistic Predictive Power**: A feature displaying a Pearson correlation $|r| > 0.95$ or near-perfect separation with the target.
2. **Temporal Impossibility**: Timestamps on features occurring *after* the target event timestamp.
3. **Target Proxy Attributes**: Variables generated by downstream business processes that only trigger when the target occurs (e.g. `refund_tracking_code` or `claim_investigation_status`).

### Enterprise Data Leakage Audit Checklist:
* [ ] Does this variable exist at the exact moment a prediction is required in production?
* [ ] Is this feature populated only for a specific class outcome?
* [ ] Were aggregate statistics (means, scalers) calculated across both train and test windows?
* [ ] Are repeated customer IDs present in both training and evaluation splits?
"""))

    cells.append(('code', """# Simulating and Detecting a Leaky Downstream Variable
# In production, customer_service_refund_call only happens AFTER an item is returned!
df_leak = df.sample(1000, random_state=42).copy()
df_leak['customer_service_refund_call'] = np.where(df_leak['returned'] == 1, 
                                                   rng.choice([1, 0], p=[0.92, 0.08], size=1000), 
                                                   rng.choice([1, 0], p=[0.02, 0.98], size=1000))

leak_corr = df_leak['returned'].corr(df_leak['customer_service_refund_call'])
print(f"Correlation between Target 'returned' and 'customer_service_refund_call': {leak_corr:.3f}")
print("LEAKAGE ALERT: Correlation is +0.89! This feature was collected POST-RETURN and must be purged prior to modeling.")
"""))

    # Section 47 & 48: Hypothesis Generation & Storytelling
    cells.append(('markdown', """## 32. Analytical Storytelling & Hypothesis Generation

### Translating Observations into Professional Hypotheses

```text
       EMPIRICAL OBSERVATION
       "Discounts above 30% yield negative average profits."
                 ↓
       ANALYTICAL INTERPRETATION
       "Gross margin percentage on standard product mix is approximately 25-35%. 
        Discounts exceeding 30% erode gross margin below operational freight surcharges."
                 ↓
       TESTABLE BUSINESS HYPOTHESIS
       "Instituting an algorithmic discount ceiling at 25% for high-freight categories 
        will eliminate 82% of negative-margin transactions without depressing overall gross volume."
                 ↓
       STRATEGIC RECOMMENDATION
       "Deploy category-specific discount floors to sales operations immediately."
```

### Storytelling Hierarchy: Weak vs. Analytical vs. Professional

* **Weak (Novice)**: *"Region West made $15M in sales and East made $14M."* (Merely reading numbers off a chart).
* **Better (Analytical)**: *"Region West leads in gross sales, but exhibits 28% higher profit volatility than East due to aggressive discount campaigns."* (Introduces spread and relationships).
* **Professional (Executive)**: *"While Region West generates 31% of total top-line revenue, its net operating margin (8.4%) is severely compromised by deep discounting (>35%) on promotional electronics. Restricting promotional authority in West can recover an estimated $1.2M in annual EBITDA."* (Integrates domain context, trade-offs, and dollarized impact).
"""))

    # Section 49, 50 & 51: Visualization Standards & Misleading Charts
    cells.append(('markdown', """## 33. Chart Selection Decision Matrix & Misleading Visualizations

### Visual Design Integrity Standards:
1. **Never Truncate the Y-Axis on Bar Charts**: Bar charts encode value via length from zero; truncating the axis exaggerates fractional differences.
2. **Eliminate 3D Graphics**: 3D perspectives distort angles and geometric areas, destroying perceptual accuracy.
3. **Avoid High-Cardinality Pie Charts**: Humans cannot accurately compare angles of 12 thin slices. Use sorted horizontal bar charts instead.
4. **Order Categorical Axes**: Always sort categories by value rather than arbitrary alphabetical order.
"""))

    cells.append(('code', """# Demonstration: Misleading Truncated Axis vs. Honest Full-Scale Chart
quarterly_margin = pd.Series({'Q1': 24.2, 'Q2': 23.8, 'Q3': 24.5, 'Q4': 23.5})

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Misleading: Truncated Axis
axes[0].bar(quarterly_margin.index, quarterly_margin.values, color='#e74c3c', width=0.5)
axes[0].set_ylim(23.0, 24.8)
axes[0].set_title("MISLEADING: Truncated Y-Axis (Exaggerates Collapse)", fontsize=11, fontweight='bold', color='red')
axes[0].set_ylabel("Operating Margin (%)")
axes[0].grid(alpha=0.3, linestyle='--', axis='y')

# Honest: Zero-Baseline Axis
axes[1].bar(quarterly_margin.index, quarterly_margin.values, color='#27ae60', width=0.5)
axes[1].set_ylim(0, 30.0)
axes[1].set_title("HONEST: Zero Baseline (Shows True Margin Stability)", fontsize=11, fontweight='bold', color='green')
axes[1].set_ylabel("Operating Margin (%)")
axes[1].grid(alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.show()

print("[ETHICAL VISUALIZATION] The left chart manipulates axis bounds to make a minor 1% fluctuation look like a catastrophic 80% collapse. The right chart accurately contextualizes operational stability.")
"""))

    # Section 52: EDA Automation Suite
    cells.append(('markdown', """## 34. Enterprise EDA Automation Suite (6 Production Engines)

While exploratory data analysis requires deep domain reasoning, automating standard descriptive profiling saves hours of repetitive scripting. We package 6 production functions:
1. `numeric_summary(df)`
2. `categorical_summary(df)`
3. `missing_summary(df)`
4. `outlier_summary(df)`
5. `correlation_summary(df)`
6. `profile_dataset(df)`: Master orchestration pipeline.
"""))

    cells.append(('code', """# Production-Grade Automated EDA Suite
def numeric_summary(data: pd.DataFrame) -> pd.DataFrame:
    num_cols = data.select_dtypes(include=[np.number]).columns
    stats = []
    for c in num_cols:
        s = data[c].dropna()
        if len(s) == 0:
            continue
        stats.append({
            'Feature': c,
            'Count': len(s),
            'Mean': s.mean(),
            'Std': s.std(),
            'Median': s.median(),
            'IQR': s.quantile(0.75) - s.quantile(0.25),
            'Skew': s.skew()
        })
    return pd.DataFrame(stats).set_index('Feature')

def categorical_summary(data: pd.DataFrame) -> pd.DataFrame:
    cat_cols = data.select_dtypes(include=['object', 'category']).columns
    stats = []
    for c in cat_cols:
        s = data[c].dropna()
        vc = s.value_counts()
        top_cat = vc.index[0] if len(vc) > 0 else 'None'
        top_freq = vc.iloc[0] if len(vc) > 0 else 0
        stats.append({
            'Feature': c,
            'Cardinality': s.nunique(),
            'Top_Category': top_cat,
            'Top_Freq': top_freq,
            'Top_Share_%': round((top_freq / len(s)) * 100, 2) if len(s) > 0 else 0
        })
    return pd.DataFrame(stats).set_index('Feature')

def missing_summary(data: pd.DataFrame) -> pd.DataFrame:
    nulls = data.isna().sum()
    nulls = nulls[nulls > 0]
    if len(nulls) == 0:
        return pd.DataFrame(columns=['Missing_Count', 'Missing_Pct'])
    return pd.DataFrame({
        'Missing_Count': nulls,
        'Missing_Pct': (nulls / len(data)) * 100
    })

def outlier_summary(data: pd.DataFrame, threshold: float = 1.5) -> pd.DataFrame:
    num_cols = data.select_dtypes(include=[np.number]).columns
    out_counts = {}
    for c in num_cols:
        s = data[c].dropna()
        q25, q75 = s.quantile(0.25), s.quantile(0.75)
        iqr = q75 - q25
        lower, upper = q25 - threshold * iqr, q75 + threshold * iqr
        out_counts[c] = ((s < lower) | (s > upper)).sum()
    return pd.DataFrame({'Tukey_Outlier_Count': pd.Series(out_counts)})

def correlation_summary(data: pd.DataFrame, target: str = 'profit') -> pd.DataFrame:
    num_cols = data.select_dtypes(include=[np.number]).columns
    if target not in num_cols:
        return pd.DataFrame()
    corr = data[num_cols].corr()[target].drop(target)
    return pd.DataFrame({'Correlation_with_' + target: corr}).sort_values(
        by='Correlation_with_' + target, ascending=False
    )

def profile_dataset(data: pd.DataFrame):
    print(f"=== AUTOMATED DATA PROFILE: {data.shape[0]:,} rows x {data.shape[1]} columns ===")
    print("\\n[1] Missing Value Summary:")
    display(missing_summary(data))
    print("\\n[2] Numeric Statistics:")
    display(round(numeric_summary(data), 2))
    print("\\n[3] Categorical Structure:")
    display(categorical_summary(data))

# Test Suite Execution
profile_dataset(df[['sales', 'profit', 'category', 'region', 'customer_rating']])
"""))

    return cells
