"""
part13_master_project_challenge.py - Sections 54 & 55 for Week 6 Day 34
"""

def get_cells():
    cells = []

    # 54. Final Master Project
    cells.append(('markdown', """## 54. Final Master Project: Enterprise NumPy Data Science Analytics Engine

### 1. Project Overview & Architecture
In this capstone enterprise project, you will build an **End-to-End Multidimensional Analytics Engine** in pure NumPy.
You will process an enterprise dataset formatted as a **3D tensor**:
$$\\text{Shape: } (N_{\\text{customers}}, M_{\\text{months}}, K_{\\text{metrics}}) = (50, 12, 4)$$

#### Metrics Recorded Across 12 Months:
* **Metric 0:** Monthly Spend ($USD)
* **Metric 1:** Transaction Frequency (Purchases count)
* **Metric 2:** Customer Engagement Time (Minutes on platform)
* **Metric 3:** Customer Support Inquiries (Ticket count)

#### End-to-End Pipeline Phases:
1. **Tensor Generation & Inspection:** Profiling memory and dimensional layout.
2. **Data Cleaning & Anomaly Correction:** Injecting and cleaning synthetic missing data and sensor spikes.
3. **Multi-Axis Statistical Aggregations:** Comprehensive distribution summaries across time and customer cohorts.
4. **Customer Lifetime Value (CLV) & Ranking:** Profiling highest-value and churn-risk accounts.
5. **Macro-Temporal Analytics:** Evaluating monthly enterprise growth, seasonal trends, and velocity.
6. **Broadcasting & Inflation Adjustment:** Applying temporal deflators across the tensor with zero copies.
7. **Feature Transformation & Scoring:** Multi-feature standardization and linear risk scoring via `@`.
8. **Executive Visualization Dashboard:** Generating multi-panel scientific charts with Matplotlib.
"""))

    cells.append(('code', """# Final Master Project: Enterprise Analytics Engine
rng = np.random.default_rng(2026)

# -------------------------------------------------------------
# PHASE 1: TENSOR GENERATION & METADATA PROFILING
# -------------------------------------------------------------
N_CUSTOMERS = 50
N_MONTHS = 12
N_METRICS = 4
metric_names = ["Monthly Spend ($)", "Transactions", "Engagement (min)", "Support Tickets"]

# Synthesize baseline data
# Spend ~ LogNormal, Transactions ~ Poisson, Engagement ~ Normal, Tickets ~ Poisson
spend = rng.lognormal(mean=5.5, sigma=0.6, size=(N_CUSTOMERS, N_MONTHS, 1)) # ~$200 - $1,500
txns = rng.integers(1, 25, size=(N_CUSTOMERS, N_MONTHS, 1)).astype(np.float64)
engagement = rng.normal(120.0, 30.0, size=(N_CUSTOMERS, N_MONTHS, 1))
tickets = rng.integers(0, 5, size=(N_CUSTOMERS, N_MONTHS, 1)).astype(np.float64)

# Assemble 3D Tensor
enterprise_tensor = np.concatenate([spend, txns, engagement, tickets], axis=2)

print("=" * 65)
print("PHASE 1: ENTERPRISE TENSOR METADATA")
print(f"Tensor Shape       : {enterprise_tensor.shape} (Customers x Months x Metrics)")
print(f"Rank (ndim)        : {enterprise_tensor.ndim}")
print(f"Total Data Elements: {enterprise_tensor.size:,}")
print(f"Memory Footprint   : {enterprise_tensor.nbytes:,} bytes ({enterprise_tensor.nbytes / 1024:.2f} KB)")
print("=" * 65)

# -------------------------------------------------------------
# PHASE 2: DATA CLEANING & ANOMALY CORRECTION
# -------------------------------------------------------------
# Inject realistic corruption: 20 random missing values and 5 extreme payment spikes
corrupt_c = rng.integers(0, N_CUSTOMERS, size=20)
corrupt_m = rng.integers(0, N_MONTHS, size=20)
enterprise_tensor[corrupt_c, corrupt_m, 0] = np.nan

# Extreme sensor error (negative engagement time)
enterprise_tensor[5, 2, 2] = -999.0

# 1. Fix negative engagement times (clip to 0.0 minimum)
enterprise_tensor[:, :, 2] = np.clip(enterprise_tensor[:, :, 2], 0.0, None)

# 2. Impute missing Spend values using customer-specific median spend
for c in range(N_CUSTOMERS):
    cust_spend = enterprise_tensor[c, :, 0]
    if np.isnan(cust_spend).any():
        med_spend = np.nanmedian(cust_spend)
        enterprise_tensor[c, :, 0] = np.where(np.isnan(cust_spend), med_spend, cust_spend)

print("PHASE 2: CLEANING VERIFICATION")
print(f"Total NaNs remaining in tensor: {np.sum(np.isnan(enterprise_tensor))}")
print(f"Minimum Engagement time post-clip: {np.min(enterprise_tensor[:, :, 2]):.2f} min")
print("-" * 65)

# -------------------------------------------------------------
# PHASE 3 & 4: CUSTOMER & COHORT METRICS
# -------------------------------------------------------------
# Total Annual Spend per Customer (Collapse Axis 1 -> Months)
annual_cust_spend = np.sum(enterprise_tensor[:, :, 0], axis=1)
annual_cust_txns  = np.sum(enterprise_tensor[:, :, 1], axis=1)

top_cust_idx = np.argmax(annual_cust_spend)
lowest_cust_idx = np.argmin(annual_cust_spend)

# Cohort Ranking (Descending)
rank_order = np.argsort(-annual_cust_spend)

print("PHASE 3 & 4: CUSTOMER LIFETIME VALUE (CLV) HIGHLIGHTS")
print(f"Top Customer    : ID #{top_cust_idx:02d} | Annual Spend: ${annual_cust_spend[top_cust_idx]:,.2f} | Txns: {int(annual_cust_txns[top_cust_idx])}")
print(f"Lowest Customer : ID #{lowest_cust_idx:02d} | Annual Spend: ${annual_cust_spend[lowest_cust_idx]:,.2f} | Txns: {int(annual_cust_txns[lowest_cust_idx])}")
print(f"Cohort Mean Annual Spend: ${np.mean(annual_cust_spend):,.2f} (Std: ${np.std(annual_cust_spend):,.2f})")
print("-" * 65)

# -------------------------------------------------------------
# PHASE 5 & 6: MONTHLY TEMPORAL TRENDS & BROADCASTING
# -------------------------------------------------------------
# Total Enterprise Spend per Month (Collapse Axis 0 -> Customers)
monthly_enterprise_spend = np.sum(enterprise_tensor[:, :, 0], axis=0)
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Month-over-Month spend growth (%)
mom_growth = ((monthly_enterprise_spend[1:] - monthly_enterprise_spend[:-1]) / monthly_enterprise_spend[:-1]) * 100

# Broadcasting: Apply economic inflation adjustment factor across months
# Shape of factor: (1, 12, 1) to broadcast across (50, 12, 4)
inflation_weights = np.linspace(1.00, 1.05, 12).reshape(1, 12, 1)
deflated_tensor = enterprise_tensor.copy()
deflated_tensor[:, :, :1] = deflated_tensor[:, :, :1] / inflation_weights

print("PHASE 5 & 6: MACRO TEMPORAL METRICS")
print(f"Peak Month   : {month_names[np.argmax(monthly_enterprise_spend)]} (${np.max(monthly_enterprise_spend):,.2f})")
print(f"Trough Month : {month_names[np.argmin(monthly_enterprise_spend)]} (${np.min(monthly_enterprise_spend):,.2f})")
print(f"Average Monthly Growth Rate: {np.mean(mom_growth):+.2f}%")
print("-" * 65)

# -------------------------------------------------------------
# PHASE 7: FEATURE SCORING VIA MATRIX MULTIPLICATION
# -------------------------------------------------------------
# Compute annual mean metrics per customer -> Matrix of shape (50, 4)
customer_feature_matrix = np.mean(enterprise_tensor, axis=1)

# Standardize features (Z-score)
feat_mu = customer_feature_matrix.mean(axis=0)
feat_sigma = customer_feature_matrix.std(axis=0)
customer_standardized = (customer_feature_matrix - feat_mu) / feat_sigma

# Model Weights for Customer Health Index [Spend (+), Txns (+), Engagement (+), Tickets (-)]
health_weights = np.array([0.40, 0.30, 0.25, -0.35])
health_scores = customer_standardized @ health_weights

print("PHASE 7: CUSTOMER HEALTH SCORING MODEL")
print("Standardized Feature Matrix Shape:", customer_standardized.shape)
print("Health Weights Vector             :", health_weights)
print("Health Scores Summary -> Min:", np.round(np.min(health_scores), 2), "| Max:", np.round(np.max(health_scores), 2))
print("Top 3 Healthiest Accounts (IDs)  :", np.argsort(-health_scores)[:3])
print("Top 3 At-Risk Accounts (IDs)     :", np.argsort(health_scores)[:3])
print("=" * 65)

# -------------------------------------------------------------
# PHASE 8: EXECUTIVE VISUALIZATION DASHBOARD
# -------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# 1. Monthly Enterprise Revenue Trend
axes[0, 0].plot(month_names, monthly_enterprise_spend / 1000, marker='o', color='navy', linewidth=2)
axes[0, 0].set_title("1. Monthly Enterprise Spend ($k)", fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel("Revenue ($k)")
axes[0, 0].grid(True, linestyle='--', alpha=0.5)

# 2. Customer Spend Distribution
axes[0, 1].hist(annual_cust_spend / 1000, bins=15, color='teal', edgecolor='black', alpha=0.7)
axes[0, 1].axvline(np.mean(annual_cust_spend)/1000, color='red', linestyle='--', linewidth=2, label='Mean Spend')
axes[0, 1].set_title("2. Annual Spend Distribution ($k)", fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel("Annual Spend ($k)")
axes[0, 1].set_ylabel("Customer Count")
axes[0, 1].legend()
axes[0, 1].grid(True, linestyle='--', alpha=0.5)

# 3. MoM Growth Rates
axes[1, 0].bar(month_names[1:], mom_growth, color=np.where(mom_growth >= 0, 'forestgreen', 'firebrick'), edgecolor='black')
axes[1, 0].axhline(0, color='black', linewidth=1)
axes[1, 0].set_title("3. Month-over-Month Spend Growth (%)", fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel("Growth Rate (%)")
axes[1, 0].grid(True, linestyle='--', alpha=0.5)

# 4. Customer Health Score vs Annual Spend
axes[1, 1].scatter(annual_cust_spend / 1000, health_scores, c=health_scores, cmap='coolwarm', edgecolor='black', s=60)
axes[1, 1].axhline(0, color='gray', linestyle=':')
axes[1, 1].set_title("4. Customer Health Score vs. Annual Spend", fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel("Annual Spend ($k)")
axes[1, 1].set_ylabel("Computed Health Score")
axes[1, 1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # 55. Final Challenge
    cells.append(('markdown', """## 55. Final Expert Challenge: Pure NumPy Analytical Pipeline

### The Challenge Statement
You are provided with an untrusted, raw diagnostic sensor dataset representing 100 equipment units across 5 numerical features:
1. `Operating Temperature` (deg C) - expected [40, 100]
2. `Vibration Frequency` (Hz) - expected [10, 80]
3. `Power Draw` (kW) - expected [5, 50]
4. `Operational Age` (Months) - expected [1, 60]
5. `Maintenance Incident Code` - discrete [0, 1, 2, 3]

The raw dataset contains **missing values (NaN)**, **sensor glitches (negative values)**, **extreme outliers (> 5 sigma)**, and **differing numerical scales**.

### Required Pipeline Steps:
1. **Inspect** dataset dimensions, dtypes, and memory footprint.
2. **Detect** invalid physical domain values (e.g. negative temperature or power) and replace with `NaN`.
3. **Handle** missing values by imputing column medians in pure NumPy.
4. **Detect & Clip** extreme statistical outliers beyond 3 standard deviations ($Z$-score $|z| > 3$).
5. **Normalize** Feature 3 (Power Draw) using Min-Max scaling to $[0, 1]$.
6. **Standardize** Features 0, 1, and 2 using $Z$-score scaling (mean=0, std=1).
7. **Calculate** complete descriptive summaries (mean, std, min, max) for every feature.
8. **Use Broadcasting** to compute pairwise differences between all equipment units across Feature 0.
9. **Use Vectorization** to compute a non-linear Failure Risk Index:
   $$\\text{Risk} = \\sqrt{T_{\\text{std}}^2 + V_{\\text{std}}^2} \\times \\exp(P_{\\text{norm}})$$
10. **Calculate Correlation** between Vibration and Power Draw using pure linear algebra:
    $$r_{xy} = \\frac{\\sum (x - \\bar{x})(y - \\bar{y})}{\\sqrt{\\sum(x - \\bar{x})^2 \\sum(y - \\bar{y})^2}}$$
11. **Build Feature Matrix** $X$ from the processed numerical attributes.
12. **Perform Matrix Multiplication** with failure weight vector $w$ to predict remaining useful life (RUL).
13. **Generate Final Analytical Summary** identifying the top 5 highest-risk units.

---
### Complete Verified Solution:
"""))

    cells.append(('code', """# Final Challenge: Pure NumPy Numerical Data Analysis Pipeline
rng = np.random.default_rng(999)
N_UNITS = 100

# -------------------------------------------------------------
# STEP 1: RAW DATA INGESTION & INSPECTION
# -------------------------------------------------------------
# Synthesize raw data with flaws
raw_data = np.column_stack([
    rng.normal(70.0, 12.0, size=N_UNITS),  # Temp
    rng.normal(45.0, 15.0, size=N_UNITS),  # Vibration
    rng.normal(25.0, 8.0, size=N_UNITS),   # Power
    rng.integers(1, 61, size=N_UNITS),     # Age
    rng.integers(0, 4, size=N_UNITS)       # Code
])

# Inject corruption: 8 missing values, 3 negative glitches, 2 extreme outliers
raw_data[rng.integers(0, N_UNITS, 8), 0] = np.nan
raw_data[12, 1] = -50.0  # Invalid negative vibration
raw_data[34, 2] = -15.0  # Invalid negative power
raw_data[55, 0] = 350.0  # Extreme impossible temperature
raw_data[78, 1] = 400.0  # Extreme impossible vibration

print("STEP 1: INITIAL DATA INSPECTION")
print(f"Shape: {raw_data.shape} | Dtype: {raw_data.dtype} | Memory: {raw_data.nbytes} bytes")
print(f"Initial NaNs present: {np.sum(np.isnan(raw_data))}")

# -------------------------------------------------------------
# STEP 2 & 3: INVALID DETECTION & MEDIAN IMPUTATION
# -------------------------------------------------------------
# Replace physically impossible values with NaN
# Temp must be [20, 150]; Vibration must be [0, 150]; Power must be [0, 100]
raw_data[:, 0] = np.where((raw_data[:, 0] < 20) | (raw_data[:, 0] > 150), np.nan, raw_data[:, 0])
raw_data[:, 1] = np.where((raw_data[:, 1] < 0) | (raw_data[:, 1] > 150), np.nan, raw_data[:, 1])
raw_data[:, 2] = np.where((raw_data[:, 2] < 0) | (raw_data[:, 2] > 100), np.nan, raw_data[:, 2])

print(f"Total NaNs after invalid domain filtering: {np.sum(np.isnan(raw_data))}")

# Impute NaNs with column medians
for col in range(raw_data.shape[1]):
    c_data = raw_data[:, col]
    med = np.nanmedian(c_data)
    raw_data[:, col] = np.where(np.isnan(c_data), med, c_data)

print(f"Verification: NaNs post-imputation: {np.sum(np.isnan(raw_data))}")

# -------------------------------------------------------------
# STEP 4: OUTLIER CLIPPING VIA 3-SIGMA
# -------------------------------------------------------------
for col in range(3):
    mu = np.mean(raw_data[:, col])
    sigma = np.std(raw_data[:, col])
    raw_data[:, col] = np.clip(raw_data[:, col], mu - 3*sigma, mu + 3*sigma)

# -------------------------------------------------------------
# STEP 5 & 6: NORMALIZATION & STANDARDIZATION
# -------------------------------------------------------------
# Min-Max normalize Feature 2 (Power Draw)
p_min, p_max = raw_data[:, 2].min(), raw_data[:, 2].max()
power_norm = (raw_data[:, 2] - p_min) / (p_max - p_min)

# Standardize Features 0 and 1 (Temp and Vibration)
temp_std = (raw_data[:, 0] - raw_data[:, 0].mean()) / raw_data[:, 0].std()
vib_std  = (raw_data[:, 1] - raw_data[:, 1].mean()) / raw_data[:, 1].std()

# -------------------------------------------------------------
# STEP 7: STATISTICAL SUMMARY
# -------------------------------------------------------------
print("\\nSTEP 7: CLEANED FEATURE DESCRIPTIVE STATISTICS")
for i, name in enumerate(["Temp", "Vibration", "Power", "Age", "Code"]):
    col = raw_data[:, i]
    print(f"  * {name:10s} : Mean={np.mean(col):6.2f} | Std={np.std(col):5.2f} | Min={np.min(col):5.2f} | Max={np.max(col):6.2f}")

# -------------------------------------------------------------
# STEP 8: BROADCASTING PAIRWISE TEMP DIFFERENCES
# -------------------------------------------------------------
temp_sample = raw_data[:5, 0] # First 5 units
pairwise_temp_diff = np.abs(temp_sample[:, np.newaxis] - temp_sample[np.newaxis, :])
print("\\nSTEP 8: Pairwise Temperature Difference Matrix (5x5):\\n", np.round(pairwise_temp_diff, 2))

# -------------------------------------------------------------
# STEP 9: VECTORIZED NON-LINEAR RISK INDEX
# -------------------------------------------------------------
risk_index = np.sqrt(temp_std**2 + vib_std**2) * np.exp(power_norm)
print("\\nSTEP 9: Vectorized Risk Index Computed -> Mean:", np.round(np.mean(risk_index), 2))

# -------------------------------------------------------------
# STEP 10: PURE NUMPY PEARSON CORRELATION
# -------------------------------------------------------------
x_c = raw_data[:, 1] - np.mean(raw_data[:, 1])
y_c = raw_data[:, 2] - np.mean(raw_data[:, 2])
r_vib_power = np.sum(x_c * y_c) / np.sqrt(np.sum(x_c**2) * np.sum(y_c**2))
print(f"\\nSTEP 10: Pearson Correlation (Vibration vs. Power): {r_vib_power:.4f}")

# -------------------------------------------------------------
# STEP 11 & 12: FEATURE MATRIX & MATRIX MULTIPLICATION
# -------------------------------------------------------------
# Assemble cleaned feature matrix X: [Temp_std, Vib_std, Power_norm, Age/60]
X_clean = np.column_stack([temp_std, vib_std, power_norm, raw_data[:, 3] / 60.0])
rul_weights = np.array([-15.0, -12.0, -8.0, -20.0]) # Negative impacts on remaining life
baseline_life = 100.0 # Nominal 100 months life

predicted_rul = X_clean @ rul_weights + baseline_life

# -------------------------------------------------------------
# STEP 13: FINAL ANALYTICAL SUMMARY
# -------------------------------------------------------------
top_risk_indices = np.argsort(risk_index)[-5:][::-1] # 5 highest risk units

print("=" * 65)
print("STEP 13: TOP 5 CRITICAL AT-RISK EQUIPMENT UNITS")
print("=" * 65)
for rank, idx in enumerate(top_risk_indices, 1):
    print(f"Rank #{rank} | Unit ID: {idx:03d} | Risk Index: {risk_index[idx]:6.2f} | Predicted RUL: {predicted_rul[idx]:5.1f} months | Temp: {raw_data[idx, 0]:.1f} C")
print("=" * 65)
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 13 loaded successfully with {len(cells)} cells.")
