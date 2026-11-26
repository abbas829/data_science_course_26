"""
part02_master_dataset_and_baseline.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Sections 6 to 7:
- Sec 6: Master Customer Dataset Generation (80,000 rows, 30 columns, realistic non-linear target)
- Sec 7: Baseline Model Architecture, Split & Benchmark Evaluation (Accuracy, Precision, Recall, F1, ROC-AUC)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 6 Master Dataset Introduction
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 6. Master Dataset Generation: 80,000-Row Customer Risk Dataset

To explore feature engineering in a genuine industrial context, we generate a comprehensive, realistic customer banking and portfolio dataset containing **80,000 customer records** across **30 distinct columns**.

### Required Schema & Attribute Categories:
1. **Identifiers**: `customer_id`
2. **Demographics**: `age`, `gender`, `education`, `city`
3. **Employment & Income**: `employment_type`, `annual_income`, `monthly_income`, `employment_years`
4. **Financial Assets & Liabilities**: `account_balance`, `debt`, `loan_amount`, `credit_score`
5. **Customer Relationship & Loyalty**: `customer_segment`, `account_age_months`, `products_owned`, `signup_date`, `last_activity_date`
6. **Activity & Behavioral Metrics**: `num_transactions`, `avg_transaction_value`, `monthly_spend`, `discount_rate`
7. **Service & Risk Indicators**: `support_calls`, `late_payments`, `complaints`, `customer_satisfaction`, `marketing_contacts`
8. **Channel & Technology**: `preferred_channel`, `device_type`
9. **Ground Truth Target**: `default_risk` (Binary indicator: 1 = defaulted / severely delinquent within 12 months; 0 = solvent)

### Crucial Pedagogical Design of the Data Generator:
In real-world credit risk, the target `default_risk` is **not a simple linear sum of raw attributes**. A customer earning \$200,000 with \$100,000 debt is significantly lower risk than a customer earning \$30,000 with \$25,000 debt. Risk is fundamentally driven by **ratios, interaction terms, rates of delinquency relative to tenure, and liquidity buffers**.

Our data generator explicitly constructs the ground truth probability from these non-linear domain dynamics. Consequently:
* A baseline model trained on **raw variables alone** will struggle to capture the non-linear boundaries.
* An engineered model equipped with **domain ratios and behavioral rates** will achieve a dramatic leap in predictive performance!
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Code — Master Dataset Generation
    # -------------------------------------------------------------------------
    code_gen = r"""# =============================================================================
# MASTER DATASET SYNTHESIS (N = 80,000 RECORDS)
# =============================================================================
def generate_customer_risk_dataset(n_samples=80000, random_state=42):
    rng = np.random.default_rng(random_state)
    
    print(f"Generating realistic enterprise customer risk dataset (N = {n_samples:,})...")
    t0 = time.time()
    
    # 1. Identifiers & Demographics
    customer_id = np.array([f"CUST_{i:06d}" for i in range(1, n_samples + 1)])
    age = rng.integers(18, 76, size=n_samples)
    gender = rng.choice(['Male', 'Female', 'Non-Binary'], size=n_samples, p=[0.49, 0.49, 0.02])
    education = rng.choice(
        ['High School', 'Bachelor', 'Master', 'Doctorate', 'Vocational'],
        size=n_samples,
        p=[0.25, 0.45, 0.18, 0.04, 0.08]
    )
    
    # 2. Employment & Location
    employment_type = rng.choice(
        ['Salaried', 'Self-Employed', 'Freelance', 'Unemployed', 'Retired'],
        size=n_samples,
        p=[0.55, 0.20, 0.10, 0.05, 0.10]
    )
    
    # Employment years correlated with age
    max_emp_years = np.clip(age - 18, 0, 45)
    employment_years = np.clip(rng.gamma(shape=2.5, scale=2.5, size=n_samples), 0, max_emp_years).round(1)
    
    # Cities across geographical tiers
    cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 
              'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'Austin']
    city = rng.choice(cities, size=n_samples)
    
    # 3. Financial Fundamentals (Lognormal & Correlated)
    # Baseline income shifted by education & employment
    edu_mult = {'High School': 0.8, 'Vocational': 0.9, 'Bachelor': 1.15, 'Master': 1.45, 'Doctorate': 1.75}
    emp_mult = {'Salaried': 1.1, 'Self-Employed': 1.05, 'Freelance': 0.85, 'Unemployed': 0.35, 'Retired': 0.70}
    
    multiplier = np.array([edu_mult[e] * emp_mult[m] for e, m in zip(education, employment_type)])
    base_income = rng.lognormal(mean=10.8, sigma=0.55, size=n_samples)
    annual_income = np.clip(base_income * multiplier, 15000, 450000).round(2)
    
    # Monthly income with slight seasonal/bonus noise
    monthly_income = (annual_income / 12.0 * rng.uniform(0.95, 1.05, size=n_samples)).round(2)
    
    # Monthly spending (correlated with income but influenced by lifestyle)
    spending_prop = np.clip(rng.beta(a=3, b=5, size=n_samples) + rng.uniform(-0.1, 0.25, size=n_samples), 0.20, 1.30)
    monthly_spend = (monthly_income * spending_prop).round(2)
    
    # Account balance (liquidity cushion, lognormal)
    account_balance = np.clip(rng.lognormal(mean=8.5, sigma=1.2, size=n_samples) * (annual_income / 50000), 100, 600000).round(2)
    
    # Debt & Loans
    debt = np.clip(annual_income * rng.beta(a=2, b=4, size=n_samples) * rng.uniform(0.1, 1.5, size=n_samples), 0, 300000).round(2)
    loan_amount = np.clip(annual_income * rng.choice([0, 0.5, 1.5, 3.0], size=n_samples, p=[0.25, 0.35, 0.25, 0.15]) * rng.uniform(0.8, 1.2, size=n_samples), 0, 500000).round(2)
    
    # Credit Score (300 to 850, FICO curve shifted downward by debt-to-income)
    dti_latent = debt / (annual_income + 1e-5)
    credit_base = 720 - (dti_latent * 110) + rng.normal(0, 45, size=n_samples)
    credit_score = np.clip(credit_base, 300, 850).astype(int)
    
    # 4. Tenure & Dates
    account_age_months = rng.integers(1, 144, size=n_samples) # up to 12 years
    ref_date = datetime(2026, 9, 30)
    
    # Signup date based on tenure
    signup_days_ago = account_age_months * 30 + rng.integers(0, 30, size=n_samples)
    signup_dates = [ref_date - timedelta(days=int(d)) for d in signup_days_ago]
    
    # Last activity date (recency gap 0 to 180 days)
    recency_days = rng.geometric(p=0.04, size=n_samples) - 1
    recency_days = np.clip(recency_days, 0, signup_days_ago) # cannot precede signup
    last_act_dates = [ref_date - timedelta(days=int(r)) for r in recency_days]
    
    # 5. Customer Relationship & Behavior
    customer_segment = rng.choice(
        ['Standard', 'Bronze', 'Silver', 'Gold', 'Platinum'],
        size=n_samples,
        p=[0.35, 0.25, 0.20, 0.14, 0.06]
    )
    products_owned = rng.integers(1, 7, size=n_samples)
    
    # Transaction patterns
    num_transactions = np.clip(rng.poisson(lam=18, size=n_samples) + rng.integers(1, 15, size=n_samples), 1, 95)
    avg_transaction_value = np.clip(monthly_spend / (num_transactions + 1e-5) * rng.uniform(0.85, 1.15, size=n_samples), 5, 2500).round(2)
    
    # Service, Support & Friction
    support_calls = rng.poisson(lam=2.2, size=n_samples)
    late_payments = rng.poisson(lam=0.8, size=n_samples)
    complaints = rng.poisson(lam=0.4, size=n_samples)
    marketing_contacts = rng.poisson(lam=4.5, size=n_samples)
    discount_rate = np.clip(rng.beta(1.5, 8.0, size=n_samples), 0.0, 0.45).round(3)
    
    customer_satisfaction = np.clip(rng.normal(7.5, 1.8, size=n_samples) - (complaints * 1.2) - (support_calls * 0.2), 1, 10).round(1)
    preferred_channel = rng.choice(['Mobile App', 'Web Portal', 'Branch', 'Phone'], size=n_samples, p=[0.48, 0.32, 0.12, 0.08])
    device_type = rng.choice(['iOS', 'Android', 'Windows', 'macOS', 'Linux'], size=n_samples, p=[0.42, 0.38, 0.12, 0.06, 0.02])
    
    # 6. Realistic Ground-Truth Target Formulation (default_risk)
    # Probability is strongly driven by domain features:
    # - Debt-to-Income (DTI)
    # - Spend-to-Income (Cash Burn)
    # - Liquidity Runway (Balance / Monthly Spend)
    # - Late Payment Rate (Late Payments / Tenure in Years)
    # - Credit Score Thresholds
    tenure_years = account_age_months / 12.0
    safe_dti = debt / (annual_income + 1e-5)
    safe_spend_ratio = monthly_spend / (monthly_income + 1e-5)
    liquidity_months = account_balance / (monthly_spend + 1e-5)
    late_payment_rate = late_payments / (tenure_years + 0.5)
    
    # Latent log-odds of default
    log_odds = (
        -3.80
        + 3.20 * safe_dti                           # High debt burden strongly increases risk
        + 2.10 * (safe_spend_ratio > 0.95).astype(float) # Living paycheck-to-paycheck
        - 0.85 * np.log1p(liquidity_months)         # Emergency savings cushion mitigates risk
        + 1.45 * late_payment_rate                  # Habitual delinquency rate per tenure unit
        - 0.0085 * (credit_score - 600)             # Lower credit score increases risk
        + 0.65 * (complaints > 2).astype(float)     # Institutional friction/dispute proxy
        + rng.normal(0, 0.35, size=n_samples)       # Idiosyncratic latent noise
    )
    
    prob_default = 1.0 / (1.0 + np.exp(-log_odds))
    default_risk = (rng.uniform(0, 1, size=n_samples) < prob_default).astype(int)
    
    # Assemble DataFrame
    df = pd.DataFrame({
        'customer_id': customer_id,
        'age': age,
        'gender': gender,
        'education': education,
        'employment_type': employment_type,
        'annual_income': annual_income,
        'monthly_income': monthly_income,
        'monthly_spend': monthly_spend,
        'account_balance': account_balance,
        'debt': debt,
        'loan_amount': loan_amount,
        'credit_score': credit_score,
        'employment_years': employment_years,
        'city': city,
        'customer_segment': customer_segment,
        'account_age_months': account_age_months,
        'num_transactions': num_transactions,
        'avg_transaction_value': avg_transaction_value,
        'support_calls': support_calls,
        'late_payments': late_payments,
        'discount_rate': discount_rate,
        'signup_date': pd.to_datetime(signup_dates),
        'last_activity_date': pd.to_datetime(last_act_dates),
        'preferred_channel': preferred_channel,
        'device_type': device_type,
        'customer_satisfaction': customer_satisfaction,
        'marketing_contacts': marketing_contacts,
        'complaints': complaints,
        'products_owned': products_owned,
        'default_risk': default_risk
    })
    
    print(f"Dataset successfully synthesized in {time.time() - t0:.2f} seconds.")
    print(f"Dataset Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Default Risk Distribution: {df['default_risk'].value_counts(normalize=True).to_dict()}")
    return df

df_master = generate_customer_risk_dataset(n_samples=80000, random_state=42)
df_master.head(5)
"""
    cells.append(('code', code_gen))

    # -------------------------------------------------------------------------
    # CELL 3: Markdown — Section 7 Baseline Model Architecture
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 7. Baseline Model: Raw Features Benchmark

Before creating a single engineered feature, a disciplined machine learning practitioner must establish a rigorous **baseline**. 

### The Baseline Protocol:
1. **Stratified Holdout Split**: Isolate 20% of the dataset ($N = 16,000$) as an untouched test set using stratified sampling on `default_risk`.
2. **Minimal Data Preprocessing**:
   * Raw numerical features: Impute missing values with `median`, scale with `StandardScaler`.
   * Raw categorical features: Impute missing values with `most_frequent`, encode with `OneHotEncoder(handle_unknown='ignore', drop='first')`.
   * Raw non-predictive identifiers & raw timestamps: Exclude `customer_id`, `signup_date`, `last_activity_date` (as raw strings/timestamps cannot be ingested directly into linear models without feature extraction).
3. **Model**: Standard `LogisticRegression(max_iter=500, random_state=42)`.
4. **Metrics Tracked**: Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
"""))

    # -------------------------------------------------------------------------
    # CELL 4: Code — Baseline Model Training & Benchmark Table
    # -------------------------------------------------------------------------
    code_baseline = r"""# =============================================================================
# STRATIFIED TRAIN / TEST SPLIT & BASELINE MODEL BENCHMARK
# =============================================================================
X_raw = df_master.drop(columns=['default_risk'])
y = df_master['default_risk']

# Define raw feature subsets
raw_numeric_features = [
    'age', 'annual_income', 'monthly_income', 'monthly_spend', 
    'account_balance', 'debt', 'loan_amount', 'credit_score', 
    'employment_years', 'account_age_months', 'num_transactions', 
    'avg_transaction_value', 'support_calls', 'late_payments', 
    'discount_rate', 'customer_satisfaction', 'marketing_contacts', 
    'complaints', 'products_owned'
]

raw_categorical_features = [
    'gender', 'education', 'employment_type', 'city', 
    'customer_segment', 'preferred_channel', 'device_type'
]

# Excluded from baseline raw model: customer_id, signup_date, last_activity_date
print(f"Raw Numeric Features Count     : {len(raw_numeric_features)}")
print(f"Raw Categorical Features Count : {len(raw_categorical_features)}")

# Stratified 80/20 train/test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

print(f"Training Set Size : {X_train_raw.shape[0]:,} samples")
print(f"Test Set Size     : {X_test_raw.shape[0]:,} samples")

# Build Minimal Preprocessing Baseline Pipeline
baseline_preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), raw_numeric_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ]), raw_categorical_features)
    ],
    remainder='drop'
)

baseline_pipeline = Pipeline([
    ('preprocessor', baseline_preprocessor),
    ('classifier', LogisticRegression(max_iter=500, random_state=RANDOM_STATE))
])

# Train Baseline
print("\nTraining Baseline Logistic Regression on RAW features...")
t_b0 = time.time()
baseline_pipeline.fit(X_train_raw, y_train)
t_b_train = time.time() - t_b0

# Evaluate Baseline
y_pred_base = baseline_pipeline.predict(X_test_raw)
y_prob_base = baseline_pipeline.predict_proba(X_test_raw)[:, 1]

baseline_metrics = {
    'Model': 'Baseline (Raw Features Only)',
    'Feature Count': len(raw_numeric_features) + len(raw_categorical_features),
    'Accuracy': accuracy_score(y_test, y_pred_base),
    'Precision': precision_score(y_test, y_pred_base),
    'Recall': recall_score(y_test, y_pred_base),
    'F1-Score': f1_score(y_test, y_pred_base),
    'ROC-AUC': roc_auc_score(y_test, y_prob_base),
    'Train Time (s)': round(t_b_train, 3)
}

baseline_results_df = pd.DataFrame([baseline_metrics])
print(f"Baseline Training Complete in {t_b_train:.2f}s.")
baseline_results_df
"""
    cells.append(('code', code_baseline))

    return cells
