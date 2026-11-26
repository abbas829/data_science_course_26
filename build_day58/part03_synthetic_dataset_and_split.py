"""
part03_synthetic_dataset_and_split.py
PART 3 — Create a Realistic Mixed-Type Dataset
Generating 35,000 Customer & Transaction Records, Target Generation Mechanism, and Chronological Splitting
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Dataset Architecture and Target Semantics
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 3 — Realistic Mixed-Type Dataset Generation

---

## 1. Domain Scenario: Financial Transaction Risk and Fraud Prediction

In this hands-on curriculum, we build an enterprise-scale synthetic dataset modeling **real-time transaction authorization and customer credit/fraud risk**. 

The dataset contains $N = 35,000$ transactional records spanning a 180-day chronological observation window.

### 1.1 Specification of Attributes

| Feature Name | Type | Cardinality / Distribution | Semantic Description | Available at Inference? |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | Identifier | ~4,500 unique customers | Unique customer account identifier | Yes |
| `customer_age` | Numerical (int) | Uniform [21, 75] | Age in years | Yes |
| `annual_income` | Numerical (float) | Log-Normal ($\mu=10.8, \sigma=0.75$) | Reported annual gross earnings ($20k - $450k) | Yes |
| `transaction_amount` | Numerical (float) | Heavy-Tailed Pareto / Log-Normal | Current transaction authorization amount ($2 - $15,000+) | Yes |
| `account_tenure_days`| Numerical (int) | Uniform [15, 2500] | Days since account onboarding | Yes |
| `historical_transaction_count`| Numerical (int) | Poisson ($\lambda=45$) | Cumulative historical transaction count | Yes |
| `merchant_category` | Categorical | 12 distinct industries | Retail, Travel, Electronics, Grocery, Luxury, etc. | Yes |
| `payment_method` | Categorical | 5 methods | `credit_card`, `debit_card`, `bank_transfer`, `wallet`, `crypto` | Yes |
| `region` | Categorical | 8 geographical regions | `North`, `South`, `East`, `West`, `Central`, `Northeast`, etc. | Yes |
| `customer_segment` | Categorical | 4 tiers | `Standard`, `Silver`, `Gold`, `Platinum` | Yes |
| `merchant_id` | Categorical | **850 distinct merchants** | High-cardinality merchant identifier following power-law frequency | Yes |
| `transaction_timestamp` | Datetime | 180 days span | UTC timestamp of authorization request | Yes |
| `customer_description`| Text string | Varied vocab | Transaction memo/notes entered during checkout | Yes |
| `risk_score` | Numerical (float) | Normal with ~5% missingness | Third-party bureau risk index (0.0 to 100.0) | Yes |
| **`is_fraud`** | **Binary Target** | **{0, 1} (~8.5% prevalence)** | **Ground truth fraud/chargeback indicator** | **NO (Target to predict)** |

---

## 2. Mathematical Target Generation Mechanism

The ground truth label $y \in \{0, 1\}$ is generated using a latent non-linear logistic hazard function:

$$
P(y=1 \mid \mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

where the latent risk index $z$ combines non-linear terms, domain interactions, categorical risk offsets, and text risk triggers:

$$
\begin{aligned}
z = -3.20 &+ 1.85 \cdot \log_{10}(\text{amount} + 1) \cdot \mathbb{I}_{[\text{amount} > \$1,500]} \\
&- 0.95 \cdot \log_{1p}(\text{income}) \\
&+ 1.40 \cdot \frac{\text{amount}}{\frac{\text{income}}{365} + 10} \quad \text{(Daily Income Depletion Ratio)} \\
&- 0.75 \cdot \frac{\text{tenure}}{365} \quad \text{(Tenure Shield)} \\
&+ 1.25 \cdot \mathbb{I}_{[\text{payment} = \text{'crypto'}]} + 0.95 \cdot \mathbb{I}_{[\text{payment} = \text{'bank\_transfer'}]} \\
&+ 1.65 \cdot \mathbb{I}_{[\text{category} = \text{'luxury'}]} + 1.20 \cdot \mathbb{I}_{[\text{category} = \text{'electronics'}]} \\
&+ \beta_{\text{merchant}}(m) \quad \text{(Latent merchant-specific fraud rate)} \\
&+ 0.035 \cdot (\text{risk\_score} - 50) \\
&+ 1.80 \cdot \mathbb{I}_{[\text{memo contains 'urgent' or 'overseas' or 'crypto' or 'unauthorized'}]} \\
&+ \epsilon, \quad \epsilon \sim \mathcal{N}(0, 0.45^2)
\end{aligned}
$$

Thresholding at $\sigma(z) > 0.48$ yields an empirical positive class balance of approximately $8.5\%$, reflecting realistic fraud/risk imbalance.

---

## 3. Strict Chronological Splitting vs. Random Splitting

In production event streams, **random K-Fold or random shuffle splitting is fatal**:
1. **Lookahead Leakage:** A random split places transactions from Day 175 into training and transactions from Day 10 into test. Any rolling customer aggregate or merchant frequency learned in training leaks future behaviors backwards in time.
2. **Concept & Covariate Drift:** Consumer behaviors, merchant volumes, and fraud tactics evolve chronologically. Chronological splitting simulates real-world deployment: models train on the historical past and predict on the unobserved future.

We partition the 35,000 chronological observations into:
- **Training Set (70%):** Days 1 to 126 ($N = 24,500$)
- **Validation Set (15%):** Days 127 to 153 ($N = 5,250$)
- **Test Set (15%):** Days 154 to 180 ($N = 5,250$)
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Dataset Generation Script
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =============================================================================
# SYNTHETIC DATASET GENERATION (35,000 RECORDS)
# =============================================================================

N_RECORDS = 35000
N_CUSTOMERS = 4200
N_MERCHANTS = 850

# 1. Customer Pool Generation
customer_ids = [f"CUST_{i:05d}" for i in range(1, N_CUSTOMERS + 1)]
cust_ages = rng.integers(21, 76, size=N_CUSTOMERS)
cust_incomes = np.round(rng.lognormal(mean=11.0, sigma=0.65, size=N_CUSTOMERS), 2)
# Ensure realistic income bounds ($22k - $450k)
cust_incomes = np.clip(cust_incomes, 22000.0, 450000.0)
cust_segments = rng.choice(['Standard', 'Silver', 'Gold', 'Platinum'], size=N_CUSTOMERS, p=[0.55, 0.25, 0.15, 0.05])
cust_tenure_baseline = rng.integers(15, 2400, size=N_CUSTOMERS)

customer_db = pd.DataFrame({
    'customer_id': customer_ids,
    'customer_age': cust_ages,
    'annual_income': cust_incomes,
    'customer_segment': cust_segments,
    'account_tenure_days': cust_tenure_baseline
})

# 2. Merchant Pool Generation (Power-Law Frequency & Latent Merchant Risk)
merchant_ids = [f"M_{i:04d}" for i in range(1, N_MERCHANTS + 1)]
# Power law / Zipf distribution for merchant popularity
merchant_weights = 1.0 / (np.arange(1, N_MERCHANTS + 1) ** 0.85)
merchant_weights /= merchant_weights.sum()

# Assign latent merchant risk offset: a few rogue merchants have elevated fraud
merchant_latent_risk = rng.normal(0.0, 0.4, size=N_MERCHANTS)
# Inject 25 high-risk rogue merchants
rogue_indices = rng.choice(N_MERCHANTS, size=25, replace=False)
merchant_latent_risk[rogue_indices] += rng.uniform(1.8, 3.2, size=25)
merchant_risk_dict = dict(zip(merchant_ids, merchant_latent_risk))

# 3. Transaction Timestamps Generation (Ordered over 180 days)
start_epoch = pd.Timestamp("2026-01-01 00:00:00")
end_epoch = pd.Timestamp("2026-06-30 23:59:59")
delta_seconds = int((end_epoch - start_epoch).total_seconds())

random_seconds = np.sort(rng.integers(0, delta_seconds, size=N_RECORDS))
timestamps = [start_epoch + pd.Timedelta(seconds=int(s)) for s in random_seconds]

# 4. Transaction Assignments
sampled_cust_idx = rng.choice(N_CUSTOMERS, size=N_RECORDS)
sampled_cust = customer_db.iloc[sampled_cust_idx].reset_index(drop=True)
sampled_merchants = rng.choice(merchant_ids, size=N_RECORDS, p=merchant_weights)

# 5. Transaction Amounts (Heavy-tailed lognormal + Pareto burst)
base_amounts = rng.lognormal(mean=3.8, sigma=1.1, size=N_RECORDS)
outlier_mask = rng.random(size=N_RECORDS) < 0.04
base_amounts[outlier_mask] += rng.pareto(a=2.2, size=outlier_mask.sum()) * 850.0
transaction_amounts = np.round(np.clip(base_amounts, 2.50, 18500.0), 2)

# 6. Categorical Contexts
categories = ['grocery', 'retail', 'dining', 'travel', 'electronics', 
              'entertainment', 'luxury', 'services', 'utilities', 'health', 'automotive', 'telecom']
cat_probs = [0.22, 0.18, 0.14, 0.08, 0.08, 0.07, 0.04, 0.05, 0.05, 0.04, 0.03, 0.02]
merchant_cats = rng.choice(categories, size=N_RECORDS, p=cat_probs)

payment_methods = ['credit_card', 'debit_card', 'bank_transfer', 'digital_wallet', 'crypto']
pay_probs = [0.46, 0.28, 0.12, 0.11, 0.03]
payment_choices = rng.choice(payment_methods, size=N_RECORDS, p=pay_probs)

regions = ['North', 'South', 'East', 'West', 'Central', 'Northeast', 'Northwest', 'Southeast']
region_choices = rng.choice(regions, size=N_RECORDS)

# Historical count
historical_counts = rng.poisson(lam=38, size=N_RECORDS) + rng.integers(1, 15, size=N_RECORDS)

# Risk score with 5.5% missingness
raw_risk_scores = rng.normal(50.0, 18.0, size=N_RECORDS)
raw_risk_scores = np.clip(raw_risk_scores, 5.0, 98.0)
missing_risk_mask = rng.random(size=N_RECORDS) < 0.055
risk_scores = np.where(missing_risk_mask, np.nan, np.round(raw_risk_scores, 1))

# 7. Synthetic Transaction Memos (Text descriptions with domain cues)
safe_templates = [
    "routine monthly grocery market purchase",
    "coffee shop and breakfast dining",
    "ecommerce household supplies order",
    "fuel gas station pump authorization",
    "streaming subscription monthly fee",
    "retail clothing apparel boutique store",
    "pharmacy health prescription refill",
    "restaurant family dinner weekend celebration"
]
suspicious_templates = [
    "urgent wire transfer overseas beneficiary funds",
    "rapid crypto asset exchange purchase wallet",
    "unusual bulk electronics gift cards authorization",
    "unauthorized foreign terminal withdrawal alert",
    "expedited high value jewelry luxury wire payment",
    "emergency overseas peer transfer urgent immediate"
]

memo_choices = []
is_suspicious_text = np.zeros(N_RECORDS, dtype=int)
for i in range(N_RECORDS):
    # Higher chance of suspicious text if payment is crypto or amount > 2000
    p_suspicious = 0.04
    if payment_choices[i] == 'crypto':
        p_suspicious += 0.35
    if transaction_amounts[i] > 1800:
        p_suspicious += 0.25
        
    if rng.random() < p_suspicious:
        memo_choices.append(rng.choice(suspicious_templates))
        is_suspicious_text[i] = 1
    else:
        memo_choices.append(rng.choice(safe_templates))

# 8. Ground Truth Latent Hazard and Target Generation
daily_income = (sampled_cust['annual_income'].values / 365.0) + 1e-3
spend_to_daily_income = transaction_amounts / daily_income
log_amount = np.log10(transaction_amounts + 1.0)
log_income = np.log1p(sampled_cust['annual_income'].values)
tenure_years = sampled_cust['account_tenure_days'].values / 365.0
merchant_offsets = np.array([merchant_risk_dict[m] for m in sampled_merchants])
imputed_risk = np.where(np.isnan(risk_scores), 50.0, risk_scores)

# Latent logit formula
logit = (
    -3.35
    + 1.75 * (log_amount - 2.0) * (transaction_amounts > 800)
    - 0.85 * (log_income - 11.0)
    + 1.35 * np.clip(spend_to_daily_income - 1.5, 0, 15)
    - 0.65 * tenure_years
    + 1.45 * (payment_choices == 'crypto')
    + 0.90 * (payment_choices == 'bank_transfer')
    + 1.50 * (merchant_cats == 'luxury')
    + 1.15 * (merchant_cats == 'electronics')
    + merchant_offsets
    + 0.032 * (imputed_risk - 50.0)
    + 1.70 * is_suspicious_text
    + rng.normal(0, 0.45, size=N_RECORDS)
)

probabilities = 1.0 / (1.0 + np.exp(-logit))
is_fraud = (probabilities > 0.48).astype(int)

# Assemble DataFrame
df = pd.DataFrame({
    'customer_id': sampled_cust['customer_id'].values,
    'customer_age': sampled_cust['customer_age'].values,
    'annual_income': sampled_cust['annual_income'].values,
    'transaction_amount': transaction_amounts,
    'account_tenure_days': sampled_cust['account_tenure_days'].values,
    'historical_transaction_count': historical_counts,
    'merchant_category': merchant_cats,
    'payment_method': payment_choices,
    'region': region_choices,
    'customer_segment': sampled_cust['customer_segment'].values,
    'merchant_id': sampled_merchants,
    'transaction_timestamp': timestamps,
    'customer_description': memo_choices,
    'risk_score': risk_scores,
    'is_fraud': is_fraud
})

print(f"Synthesized full dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Overall Fraud Rate: {df['is_fraud'].mean()*100:.2f}% ({df['is_fraud'].sum():,} fraudulent cases)")
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Chronological Train / Validation / Test Splitting
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =============================================================================
# CHRONOLOGICAL PARTITIONING (70% TRAIN | 15% VALIDATION | 15% TEST)
# =============================================================================

# Sort strictly by timestamp to maintain temporal integrity
df = df.sort_values('transaction_timestamp').reset_index(drop=True)

n_total = len(df)
train_end_idx = int(0.70 * n_total) # 24,500
val_end_idx = int(0.85 * n_total)   # 29,750

df_train = df.iloc[:train_end_idx].copy().reset_index(drop=True)
df_val = df.iloc[train_end_idx:val_end_idx].copy().reset_index(drop=True)
df_test = df.iloc[val_end_idx:].copy().reset_index(drop=True)

print("=" * 80)
print("CHRONOLOGICAL PARTITIONS SUMMARY")
print("=" * 80)
print(f"Train Set      : {len(df_train):,} rows | Span: {df_train['transaction_timestamp'].min()} to {df_train['transaction_timestamp'].max()} | Fraud: {df_train['is_fraud'].mean()*100:.2f}%")
print(f"Validation Set : {len(df_val):,} rows | Span: {df_val['transaction_timestamp'].min()} to {df_val['transaction_timestamp'].max()} | Fraud: {df_val['is_fraud'].mean()*100:.2f}%")
print(f"Test Set       : {len(df_test):,} rows | Span: {df_test['transaction_timestamp'].min()} to {df_test['transaction_timestamp'].max()} | Fraud: {df_test['is_fraud'].mean()*100:.2f}%")
print("=" * 80)

# Display Data Quality Audit on Training Partition
quality_report = check_data_quality(df_train, "Training Split")
print(quality_report[['Feature', 'Dtype', 'Missing_Pct', 'Unique_Values', 'Infinite_Count']])
"""))

    return cells
