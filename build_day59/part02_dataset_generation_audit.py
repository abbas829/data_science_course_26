"""
part02_dataset_generation_audit.py
Chapters 2 & 3: Create a Realistic Raw Dataset and Raw Data Audit & Quality Assessment
Generates a 35,000-row synthetic customer transaction dataset with controlled flaws,
data dictionary, audit_dataset function, and diagnostic visualizations.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 2 Introduction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 2: Create a Realistic Raw Dataset

### 2.1 Context, Motivation, and Problem Definition

In introductory tutorials, machine learning practitioners are typically handed clean, pre-split tabular matrices where every feature has been sanitized, imputed, and scaled. In commercial production, raw operational databases and data warehouses look vastly different:

1. **Entities & Transactions:** Customer actions are logged as event transactions over time, meaning multiple records belong to the same underlying customer.
2. **Data-Quality Defects:** Input forms allow dirty casing, trailing whitespace, missing values, malformed timestamps, and corrupted entries.
3. **Severe Class Imbalance:** Severe adverse events like loan defaults, insurance fraud, or churn represent a minority of observations (typically 5% to 15%).
4. **Target Leakage Traps:** Operational tables often store fields that are populated downstream *after* an event has occurred (e.g., collection agency status, write-off flags, post-delinquency late fees).

### 2.2 Prediction Task and Point-in-Time Formulation

Before touching any data or writing a single line of modeling code, a Senior Data Scientist must formally establish the **Point-in-Time Prediction Contract**:

- **Prediction Time ($T_0$):** The exact moment a customer initiates a transaction or applies for credit line extension.
- **Available Features ($\mathcal{X}_{T_0}$):** Only information recorded and verifiable strictly **at or prior to** $T_0$.
- **Target Observation Window ($[T_0, T_0 + \Delta t]$):** Whether the customer defaults (`will_default = 1`) within $\Delta t = 90\text{ days}$ following $T_0$.
- **Leakage Violation:** Any feature whose value depends on information recorded during or after $[T_0, T_0 + \Delta t]$ is **target leakage** and must never be permitted in training or inference.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Dataset Generation Function
    # -------------------------------------------------------------------------
    cells.append(("code", r'''def generate_synthetic_transactions(
    n_records: int = 35000,
    n_customers: int = 4500,
    random_seed: int = 42
) -> pd.DataFrame:
    """Generate a realistic raw customer transaction dataset with controlled data-quality flaws

    and a deliberate target leakage feature.
    """
    local_rng = np.random.default_rng(random_seed)
    
    # 1. Customer Base Properties
    customer_ids = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]
    cust_base_age = local_rng.integers(19, 72, size=n_customers)
    cust_base_income = local_rng.lognormal(mean=10.8, sigma=0.55, size=n_customers)  # ~$49,000 median
    cust_base_risk_score = local_rng.normal(0.0, 1.0, size=n_customers)
    
    # Map customer baseline into dictionary
    cust_dict = {
        cid: (age, inc, risk)
        for cid, age, inc, risk in zip(customer_ids, cust_base_age, cust_base_income, cust_base_risk_score)
    }
    
    # 2. Transaction Records Generation
    assigned_cust_ids = local_rng.choice(customer_ids, size=n_records, replace=True)
    transaction_ids = [f"TXN_{i:07d}" for i in range(1, n_records + 1)]
    
    # Timestamps spanning 2 years (2023-01-01 to 2024-12-31)
    start_ts = pd.Timestamp("2023-01-01").value
    end_ts = pd.Timestamp("2024-12-31").value
    random_timestamps = pd.to_datetime(local_rng.uniform(start_ts, end_ts, size=n_records))
    
    # Customer registration date (1 to 5 years prior to transaction)
    days_prior = local_rng.integers(30, 1825, size=n_records)
    cust_since_dates = [(ts - pd.Timedelta(days=int(d))).strftime('%Y-%m-%d')
                        for ts, d in zip(random_timestamps, days_prior)]
    
    # Extract baseline customer properties
    ages = []
    incomes = []
    risks = []
    for cid in assigned_cust_ids:
        a, inc, r = cust_dict[cid]
        ages.append(a)
        incomes.append(inc)
        risks.append(r)
        
    ages = np.array(ages, dtype=float)
    incomes = np.array(incomes, dtype=float)
    risks = np.array(risks, dtype=float)
    
    # Account balance (correlated with income, with overdraft risk)
    account_balances = incomes * 0.12 + local_rng.normal(2000, 4500, size=n_records) - (risks * 1500)
    
    # Transaction amount (lognormal distribution, occasional extreme amounts)
    transaction_amounts = local_rng.lognormal(mean=4.2, sigma=1.1, size=n_records)  # ~$66 median
    
    # 30-day transaction velocity
    txn_count_30d = np.clip(local_rng.poisson(lam=12, size=n_records) + (risks > 1.0) * 8, 1, 95)
    
    # Categoricals with raw dirty casing and whitespace
    emp_types_raw = ['Salaried', 'Self-Employed', 'Contractor', 'Unemployed', 'Retired']
    emp_probs = [0.55, 0.22, 0.12, 0.06, 0.05]
    emp_type_clean = local_rng.choice(emp_types_raw, size=n_records, p=emp_probs)
    
    regions_raw = ['North', 'South', 'East', 'West', 'Central', 'Overseas_Territory']
    reg_probs = [0.28, 0.25, 0.22, 0.18, 0.06, 0.01]
    region_clean = local_rng.choice(regions_raw, size=n_records, p=reg_probs)
    
    account_types = local_rng.choice(['Checking', 'Savings', 'Money_Market', 'Investment'], 
                                     size=n_records, p=[0.50, 0.35, 0.10, 0.05])
    
    merchant_cats = local_rng.choice(
        ['Grocery', 'Electronics', 'Travel', 'Dining', 'Gambling', 'Utilities', 'Healthcare', 'Entertainment'],
        size=n_records,
        p=[0.30, 0.12, 0.08, 0.18, 0.04, 0.14, 0.08, 0.06]
    )
    
    # Customer text notes
    memo_templates = [
        "Customer completed regular grocery purchase.",
        "Routine utility bill autopay transaction.",
        "Cardholder requested temporary credit line increase.",
        "Urgent dispute filed regarding unrecognized merchant charge.",
        "Account holder updated residential address and telephone number.",
        "Repeated overdraft notifications delivered via automated SMS.",
        "International travel transaction notification logged.",
        "Standard payroll direct deposit verified."
    ]
    customer_notes = local_rng.choice(memo_templates, size=n_records)
    
    # 3. Ground Truth Target Generation (will_default)
    # Log-odds of default based on income, balance, velocity, gambling, and baseline risk
    log_odds = (
        - 2.4
        + 0.65 * risks
        - 0.000015 * (incomes - 50000)
        - 0.00018 * (account_balances - 5000)
        + 0.022 * (txn_count_30d - 12)
        + 1.15 * (merchant_cats == 'Gambling')
        + 0.85 * (emp_type_clean == 'Unemployed')
    )
    default_probs = 1.0 / (1.0 + np.exp(-np.clip(log_odds, -6.0, 6.0)))
    will_default = (local_rng.uniform(0.0, 1.0, size=n_records) < default_probs).astype(int)
    
    # 4. Construct Deliberate Target Leakage Feature
    # 'post_default_collection_status' is recorded ONLY after an account enters delinquency/default
    post_default_status = []
    for d in will_default:
        if d == 1:
            post_default_status.append(local_rng.choice(['In_Collection', 'Written_Off', 'Settlement_Pending'], p=[0.70, 0.25, 0.05]))
        else:
            post_default_status.append('None')
            
    # Assemble Base DataFrame
    df = pd.DataFrame({
        'customer_id': assigned_cust_ids,
        'transaction_id': transaction_ids,
        'transaction_timestamp': random_timestamps.strftime('%Y-%m-%d %H:%M:%S'),
        'customer_since': cust_since_dates,
        'customer_age': ages,
        'annual_income': np.round(incomes, 2),
        'account_balance': np.round(account_balances, 2),
        'transaction_amount': np.round(transaction_amounts, 2),
        'transaction_count_30d': txn_count_30d,
        'employment_type': emp_type_clean,
        'region': region_clean,
        'account_type': account_types,
        'merchant_category': merchant_cats,
        'customer_note': customer_notes,
        'post_default_collection_status': post_default_status,  # LEAKAGE FEATURE
        'will_default': will_default
    })
    
    # 5. Inject Controlled Real-World Imperfections
    # A. Inconsistent string casing & whitespace
    dirty_emp_mask = local_rng.uniform(0, 1, size=n_records) < 0.15
    df.loc[dirty_emp_mask, 'employment_type'] = df.loc[dirty_emp_mask, 'employment_type'].apply(
        lambda s: f"  {s.upper()} " if local_rng.uniform() > 0.5 else s.lower()
    )
    
    # B. Missing values
    # Numerical missingness
    age_nan_mask = local_rng.uniform(0, 1, size=n_records) < 0.05
    df.loc[age_nan_mask, 'customer_age'] = np.nan
    
    income_nan_mask = local_rng.uniform(0, 1, size=n_records) < 0.08
    df.loc[income_nan_mask, 'annual_income'] = np.nan
    
    balance_nan_mask = local_rng.uniform(0, 1, size=n_records) < 0.04
    df.loc[balance_nan_mask, 'account_balance'] = np.nan
    
    # Categorical missingness
    emp_nan_mask = local_rng.uniform(0, 1, size=n_records) < 0.06
    df.loc[emp_nan_mask, 'employment_type'] = np.nan
    
    region_nan_mask = local_rng.uniform(0, 1, size=n_records) < 0.03
    df.loc[region_nan_mask, 'region'] = np.nan
    
    # C. Malformed dates in customer_since
    malformed_date_mask = local_rng.uniform(0, 1, size=n_records) < 0.01
    bad_dates = ['2021-02-31', 'invalid_date', '9999-99-99', '2019-13-45']
    df.loc[malformed_date_mask, 'customer_since'] = local_rng.choice(bad_dates, size=malformed_date_mask.sum())
    
    # D. Inject 50 duplicate records
    dup_indices = local_rng.choice(df.index, size=50, replace=False)
    dup_rows = df.loc[dup_indices].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)
    
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    return df

# Generate our raw master transaction dataset
raw_df = generate_synthetic_transactions(n_records=35000, n_customers=4500, random_seed=42)
print(f"Generated Raw Master Dataset successfully.")
print(f"Shape: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")
'''))

    # -------------------------------------------------------------------------
    # Cell 3: Markdown - Data Dictionary
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 2.3 Data Dictionary and Schema Assessment

Before inspecting summaries, we establish the official **Data Dictionary** that dictates the semantic meaning, expected data type, and prediction-time availability for each feature.

| Column Name | Semantic Meaning | Raw Type | Expected Type | Available at $T_0$? | Classification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `customer_id` | Unique identifier for customer entity | `object` | `string` | Yes | **Identifier** (Group Key) |
| `transaction_id` | Unique identifier for transaction record | `object` | `string` | Yes | **Identifier** (Primary Key) |
| `transaction_timestamp` | Timestamp of the event ($T_0$) | `object` | `datetime64[ns]` | Yes | **Temporal Index** |
| `customer_since` | Account creation date | `object` | `datetime64[ns]` | Yes | **Predictive Feature** |
| `customer_age` | Age of customer in years | `float64` | `float64` | Yes | **Predictive Feature** (Numerical) |
| `annual_income` | Verified gross annual income ($) | `float64` | `float64` | Yes | **Predictive Feature** (Numerical) |
| `account_balance` | Real-time depository balance ($) | `float64` | `float64` | Yes | **Predictive Feature** (Numerical) |
| `transaction_amount` | Dollar amount of current transaction ($) | `float64` | `float64` | Yes | **Predictive Feature** (Numerical) |
| `transaction_count_30d` | Cumulative transaction count past 30 days | `int64` | `int64` | Yes | **Predictive Feature** (Numerical) |
| `employment_type` | Primary employment category | `object` | `string` | Yes | **Predictive Feature** (Categorical) |
| `region` | Geographical operating territory | `object` | `string` | Yes | **Predictive Feature** (Categorical) |
| `account_type` | Depository tier | `object` | `string` | Yes | **Predictive Feature** (Categorical) |
| `merchant_category` | Merchant industry classification | `object` | `string` | Yes | **Predictive Feature** (Categorical) |
| `customer_note` | Free-form servicing memo / narrative | `object` | `string` | Yes | **Predictive Feature** (Text) |
| `post_default_collection_status`| Status with post-chargeoff debt collection | `object` | `string` | **NO (Post-$T_0$)** | **TARGET LEAKAGE TRAP** |
| `will_default` | 90-day future default indicator | `int64` | `int64` | **NO (Target)** | **Ground Truth Target** |

> [!WARNING]
> Notice the critical status of `post_default_collection_status`. In an unvetted corporate database, this column is readily accessible in the analytical warehouse table. However, it is an administrative artifact populated **only after** an account defaults. If included in a training matrix, any machine learning model will achieve artificial near-perfect accuracy while remaining utterly useless in production!
"""))

    # -------------------------------------------------------------------------
    # Cell 4: Markdown - Chapter 3 Introduction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 3: Raw Data Audit and Quality Assessment

### 3.1 Systematic Data-Quality Auditing

A robust machine learning workflow begins with an automated, reproducible audit. We construct a comprehensive audit function `audit_dataset` that returns a structured report covering:
- Dimensionality & missingness
- Data types & cardinality
- Summary descriptive statistics
- Distribution skewness
- Detected anomalies
"""))

    # -------------------------------------------------------------------------
    # Cell 5: Code - audit_dataset Implementation
    # -------------------------------------------------------------------------
    cells.append(("code", r'''def audit_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Perform an exhaustive, production-grade data quality audit on a pandas DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The raw dataset to inspect.

    Returns
    -------
    pd.DataFrame
        A structured audit report indexed by column name.
    """
    audit_rows = []
    n_rows = len(df)
    
    for col in df.columns:
        s = df[col]
        n_missing = s.isnull().sum()
        pct_missing = (n_missing / n_rows) * 100.0
        n_unique = s.nunique(dropna=True)
        dtype = str(s.dtype)
        
        row_info = {
            'column_name': col,
            'data_type': dtype,
            'missing_count': n_missing,
            'missing_pct': round(pct_missing, 2),
            'unique_count': n_unique,
            'cardinality_ratio': round(n_unique / n_rows, 5)
        }
        
        # Numerical profiling
        if pd.api.types.is_numeric_dtype(s):
            clean_s = s.dropna()
            if len(clean_s) > 0:
                row_info['min_val'] = round(clean_s.min(), 2)
                row_info['median_val'] = round(clean_s.median(), 2)
                row_info['max_val'] = round(clean_s.max(), 2)
                row_info['mean_val'] = round(clean_s.mean(), 2)
                row_info['skew'] = round(clean_s.skew(), 2)
            else:
                row_info['min_val'] = np.nan
                row_info['median_val'] = np.nan
                row_info['max_val'] = np.nan
                row_info['mean_val'] = np.nan
                row_info['skew'] = np.nan
        else:
            # Categorical / string profiling
            clean_s = s.dropna().astype(str)
            top_val = clean_s.value_counts().index[0] if len(clean_s) > 0 else "N/A"
            top_freq = clean_s.value_counts().iloc[0] if len(clean_s) > 0 else 0
            row_info['min_val'] = "N/A"
            row_info['median_val'] = f"Top: {top_val} ({top_freq})"
            row_info['max_val'] = "N/A"
            row_info['mean_val'] = "N/A"
            row_info['skew'] = np.nan
            
        audit_rows.append(row_info)
        
    audit_df = pd.DataFrame(audit_rows).set_index('column_name')
    return audit_df

# Execute the audit on our raw dataset
audit_report = audit_dataset(raw_df)
print("=== Complete Raw Dataset Audit Report ===")
display(audit_report[['data_type', 'missing_count', 'missing_pct', 'unique_count', 'mean_val', 'skew']])
'''))

    # -------------------------------------------------------------------------
    # Cell 6: Markdown - Visualizations Overview
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 3.2 Visual Exploratory Audit

We generate four focused diagnostic figures illustrating the key properties of the raw data:
1. **Missing-Value Proportions:** Identifies features requiring imputation.
2. **Target Distribution:** Quantifies the severity of class imbalance.
3. **Feature Distribution (Transaction Amount):** Visualizes the heavy right skew of financial transactions.
4. **Default Rate by Employment Type:** Explores feature-target association prior to cleaning.

*Per project guidelines: Each chart is rendered in a dedicated figure using default Matplotlib formatting without hardcoded custom styling.*
"""))

    # -------------------------------------------------------------------------
    # Cell 7: Code - Missing Values Plot
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# Figure 1: Missing-Value Percentages
plt.figure()
missing_data = audit_report[audit_report['missing_pct'] > 0]['missing_pct'].sort_values()
missing_data.plot(kind='barh')
plt.title("Figure 1: Missing Value Percentage by Column")
plt.xlabel("Percentage (%) Missing")
plt.ylabel("Column Name")
plt.grid(True)
plt.show()
'''))

    # -------------------------------------------------------------------------
    # Cell 8: Code - Target Class Distribution Plot
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# Figure 2: Target-Class Distribution
plt.figure()
target_counts = raw_df['will_default'].value_counts()
target_counts.plot(kind='bar')
plt.title("Figure 2: Target Class Distribution (will_default)")
plt.xlabel("Default Outcome (0 = Solvent, 1 = Defaulted)")
plt.ylabel("Record Count")
plt.xticks([0, 1], ["Solvent (0)", "Default (1)"], rotation=0)
for idx, count in enumerate(target_counts):
    pct = (count / len(raw_df)) * 100
    plt.text(idx, count + 500, f"{count:,} ({pct:.1f}%)", ha='center')
plt.show()
'''))

    # -------------------------------------------------------------------------
    # Cell 9: Code - Numerical Distribution Plot
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# Figure 3: Numerical Distribution of Transaction Amount (Log Scale)
plt.figure()
clean_amounts = raw_df['transaction_amount'].dropna()
plt.hist(np.log1p(clean_amounts), bins=40, edgecolor='black')
plt.title("Figure 3: Distribution of Log(1 + Transaction Amount)")
plt.xlabel("Log1p(Transaction Amount in USD)")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()
'''))

    # -------------------------------------------------------------------------
    # Cell 10: Code - Feature vs Target Relationship Plot
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# Figure 4: Default Rate by Standardized Employment Type
plt.figure()
# Clean temporary series for plotting
clean_emp = raw_df['employment_type'].dropna().astype(str).str.strip().str.title()
emp_target = pd.DataFrame({'employment_type': clean_emp, 'will_default': raw_df.loc[clean_emp.index, 'will_default']})
emp_default_rate = emp_target.groupby('employment_type')['will_default'].mean().sort_values()

emp_default_rate.plot(kind='bar')
plt.title("Figure 4: Historical Default Rate by Employment Type")
plt.xlabel("Employment Type")
plt.ylabel("Proportion Defaulted (will_default = 1)")
plt.grid(True)
plt.show()
'''))

    # -------------------------------------------------------------------------
    # Cell 11: Markdown - Quality vs Modeling Problem
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 3.3 Data-Quality Problem vs. Modeling Problem

A vital conceptual skill for ML engineers is distinguishing between:

- **A Data-Quality Problem:** A flaw in the representation, collection, or encoding of data that corrupts ground-truth reality. Examples:
  - Trailing spaces in `' Salaried '` causing Python to see it as a distinct category from `'Salaried'`.
  - Malformed dates like `'2021-02-31'` that break calendar parsing.
  - Duplicated network packets causing duplicate rows.
  - Missing data due to database ingest timeouts.
  *Resolution: Resolved through deterministic data cleaning, schema validation, and defensive parsing.*

- **A Modeling Problem:** A statistical challenge inherent to the real-world domain. Examples:
  - Genuine class imbalance (defaults represent 14% of loans).
  - High variance or heavy tails in financial income.
  - Weak predictive signals or complex non-linear interactions.
  *Resolution: Resolved through algorithm selection, class weighting, regularization, loss formulations, and probability calibration.*

Attempting to "solve" a data-quality problem using a complex model leads to brittle pipelines. Conversely, attempting to "clean away" genuine variance (such as arbitrarily deleting legitimate wealthy customers) destroys valid signal.
"""))

    return cells
