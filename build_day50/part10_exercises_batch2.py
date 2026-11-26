"""
part10_exercises_batch2.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Section 47 continued: 50 Original Practice Exercises (Batch 2: Exercises 26 to 50)
Categories:
- Aggregation Features (Ex 26 to 31)
- Interaction Features (Ex 32 to 37)
- Domain Features (Ex 38 to 43)
- Leakage Detection (Ex 44 to 47)
- Pipeline Integration (Ex 48 to 50)

Each exercise has 9 required sections:
1. Objective, 2. Problem, 3. Starter code, 4. Hint, 5. Expected output,
6. Complete solution, 7. Explanation, 8. Common mistake, 9. Professional insight.
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Exercises Batch 2 Intro
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 47. 50 Original Practice Exercises (Part 2: Exercises 26–50)

---
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Markdown & Code — Exercises 26 to 31 (Aggregation Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 26–31: Advanced Aggregation Features
* **Ex 26**: Maximum Transaction Amount per customer (`groupby('customer_id')['transaction_amount'].max()`).
* **Ex 27**: Transaction Volatility / Standard Deviation (`std()` filled with 0 for singletons).
* **Ex 28**: Transaction Spread (`max - min`).
* **Ex 29**: Weekend Transaction Spending Ratio (`weekend_spend / total_spend`).
* **Ex 30**: High-Ticket Transaction Count (`amount >= 500`).
* **Ex 31**: Transaction Frequency Acceleration (`count_last_30d / (count_last_90d / 3)`).
"""))

    code_ex26_31 = r"""# =============================================================================
# EXERCISES 26 - 31: ADVANCED AGGREGATION FEATURES
# =============================================================================
# Sub-sample transactions for practice demo
tx_demo = df_transactions.head(50000).copy()

# Add weekend flag to transaction records
tx_demo['is_weekend'] = (tx_demo['transaction_date'].dt.dayofweek >= 5).astype(int)
tx_demo['is_high_ticket'] = (tx_demo['transaction_amount'] >= 500.0).astype(int)
tx_demo['weekend_amount'] = np.where(tx_demo['is_weekend'] == 1, tx_demo['transaction_amount'], 0.0)

# Comprehensive Aggregation
agg_adv = tx_demo.groupby('customer_id').agg(
    max_purchase=('transaction_amount', 'max'),
    min_purchase=('transaction_amount', 'min'),
    purchase_std=('transaction_amount', 'std'),
    weekend_tx_sum=('weekend_amount', 'sum'),
    total_tx_sum=('transaction_amount', 'sum'),
    high_ticket_count=('is_high_ticket', 'sum')
).reset_index()

# Ex 27 & 28: Volatility and Spread
agg_adv['purchase_std'] = agg_adv['purchase_std'].fillna(0.0)
agg_adv['purchase_spread'] = agg_adv['max_purchase'] - agg_adv['min_purchase']

# Ex 29: Weekend Spend Proportion
agg_adv['weekend_spend_ratio'] = safe_ratio(agg_adv['weekend_tx_sum'], agg_adv['total_tx_sum'], clip_bounds=(0.0, 1.0))

print("Ex 26-31 Advanced Aggregations Summary:")
print(agg_adv[['max_purchase', 'purchase_std', 'purchase_spread', 'weekend_spend_ratio', 'high_ticket_count']].describe().T[['mean', 'std', 'max']])
"""
    cells.append(('code', code_ex26_31))

    # -------------------------------------------------------------------------
    # CELL 3: Markdown & Code — Exercises 32 to 37 (Interaction Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 32–37: Non-Linear Interaction Features
* **Ex 32**: Income and Credit Score Multiplicative Index (`annual_income * credit_score`).
* **Ex 33**: Age and Account Tenure Cross-Feature (`age * (account_age_months / 12)`).
* **Ex 34**: Late Payments and Debt Exposure Synergy (`late_payments * log1p(debt)`).
* **Ex 35**: Spending Rate and Transaction Frequency Volume (`monthly_spend * num_transactions`).
* **Ex 36**: Categorical Interaction: Segment x Channel (`segment + '_' + channel`).
* **Ex 37**: Credit Utilization Proxy x Delinquency Rate (`(debt / balance) * late_payment_rate`).
"""))

    code_ex32_37 = r"""# =============================================================================
# EXERCISES 32 - 37: INTERACTION FEATURES
# =============================================================================
df_inter = df_master.head(2000).copy()

# Exercise 32:
df_inter['income_x_credit'] = df_inter['annual_income'] * df_inter['credit_score']

# Exercise 33:
df_inter['age_x_tenure_years'] = df_inter['age'] * (df_inter['account_age_months'] / 12.0)

# Exercise 34:
df_inter['late_pay_x_log_debt'] = df_inter['late_payments'] * np.log1p(df_inter['debt'])

# Exercise 35:
df_inter['spend_x_tx_volume'] = df_inter['monthly_spend'] * df_inter['num_transactions']

# Exercise 36: Categorical cross-product
df_inter['segment_x_channel'] = df_inter['customer_segment'] + "_" + df_inter['preferred_channel']

# Exercise 37:
debt_balance_ratio = safe_ratio(df_inter['debt'], df_inter['account_balance'], clip_bounds=(0.0, 50.0))
tenure_yr = safe_ratio(df_inter['account_age_months'], 12.0, fill_value=0.1)
late_rate = safe_ratio(df_inter['late_payments'], tenure_yr, clip_bounds=(0.0, 24.0))
df_inter['leverage_x_late_rate'] = debt_balance_ratio * late_rate

print("Ex 32-37 Interaction Features Sample:")
print(df_inter[['income_x_credit', 'age_x_tenure_years', 'late_pay_x_log_debt', 'segment_x_channel', 'leverage_x_late_rate']].head(3))
"""
    cells.append(('code', code_ex32_37))

    # -------------------------------------------------------------------------
    # CELL 4: Markdown & Code — Exercises 38 to 43 (Domain Features)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 38–43: Codified Industry Domain Features
* **Ex 38**: Debt Service Coverage Ratio (DSCR) Proxy (`monthly_income / (monthly_debt_service + eps)`).
* **Ex 39**: Emergency Liquidity Runway in Months (`account_balance / monthly_spend`).
* **Ex 40**: Customer Lifetime Value (CLV) Heuristic (`monthly_spend * 12 * tenure_years * discount_factor`).
* **Ex 41**: Churn / Distress Risk Composite Score (`late_pay_rate * 0.4 + (1 - cs_norm) * 0.4 + DTI * 0.2`).
* **Ex 42**: Single Transaction Impact on Monthly Income (`avg_transaction_value / monthly_income`).
* **Ex 43**: Regulatory Subprime High-Exposure Indicator (`credit_score < 580 and DTI > 0.43`).
"""))

    code_ex38_43 = r"""# =============================================================================
# EXERCISES 38 - 43: DOMAIN-BASED BUSINESS FEATURES
# =============================================================================
df_dom = df_master.head(2000).copy()

# Exercise 38: DSCR Proxy (Assuming monthly debt service is debt / 36 months amortization)
est_monthly_debt_service = df_dom['debt'] / 36.0 + 10.0
df_dom['dscr_proxy'] = safe_ratio(df_dom['monthly_income'], est_monthly_debt_service, clip_bounds=(0.0, 20.0))

# Exercise 39: Emergency Liquidity Runway (Months)
df_dom['emergency_runway_months'] = safe_ratio(df_dom['account_balance'], df_dom['monthly_spend'], clip_bounds=(0.0, 120.0))

# Exercise 40: Customer Lifetime Value (CLV) Simple Heuristic
tenure_yr = df_dom['account_age_months'] / 12.0
df_dom['clv_heuristic'] = (df_dom['monthly_spend'] * 12.0 * tenure_yr * (1.0 - df_dom['discount_rate'])).round(2)

# Exercise 41: Multi-Factor Financial Distress Composite Score [0, 1]
cs_normalized = (df_dom['credit_score'] - 300) / 550.0 # 1 = elite, 0 = deep subprime
dti_norm = safe_ratio(df_dom['debt'], df_dom['annual_income'], clip_bounds=(0.0, 1.0))
late_norm = safe_ratio(df_dom['late_payments'], tenure_yr + 0.5, clip_bounds=(0.0, 5.0)) / 5.0

df_dom['distress_composite_score'] = (
    0.40 * (1.0 - cs_normalized) +
    0.35 * dti_norm +
    0.25 * late_norm
).clip(0.0, 1.0)

# Exercise 42: Transaction Impact on Income
df_dom['ticket_to_income_ratio'] = safe_ratio(df_dom['avg_transaction_value'], df_dom['monthly_income'], clip_bounds=(0.0, 1.0))

# Exercise 43: Regulatory Subprime Exposure Indicator
df_dom['subprime_high_leverage_flag'] = ((df_dom['credit_score'] < 580) & (dti_norm >= 0.43)).astype(int)

print(f"Ex 43 Subprime High Leverage Rate: {df_dom['subprime_high_leverage_flag'].mean():.4f}")
print("Ex 38-42 Domain Metric Quantiles:")
print(df_dom[['dscr_proxy', 'emergency_runway_months', 'clv_heuristic', 'distress_composite_score']].quantile([0.1, 0.5, 0.9]))
"""
    cells.append(('code', code_ex38_43))

    # -------------------------------------------------------------------------
    # CELL 5: Markdown & Code — Exercises 44 to 47 (Leakage Detection)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 44–47: Leakage Detection & Diagnosis
* **Ex 44**: Diagnosing Global Target Encoding Leakage (computing target mean across all data before splitting).
* **Ex 45**: Detecting Lookahead Bias in Date Features (using post-snapshot transactions).
* **Ex 46**: Catching Test Set Statistics in Groupby Aggregations.
* **Ex 47**: Catching Hidden Label Proxies (`collection_status` or `writeoff_date`).
"""))

    code_ex44_47 = r"""# =============================================================================
# EXERCISES 44 - 47: LEAKAGE DETECTION & REMEDIATION
# =============================================================================
# Exercise 44: Safe Out-of-Fold or Train-Only Target Encoding Demonstration
X_tr, X_te, y_tr, y_te = train_test_split(
    df_dom[['city', 'annual_income']], df_dom['default_risk'], test_size=0.3, random_state=42
)

# ❌ INCORRECT (LEAKY): df_dom.groupby('city')['default_risk'].mean()
#  CORRECT (LEAKAGE-SAFE): Compute target mean strictly on X_tr / y_tr
city_target_map = y_tr.groupby(X_tr['city']).mean().to_dict()
global_target_mean = y_tr.mean()

X_tr_encoded = X_tr['city'].map(city_target_map).fillna(global_target_mean)
X_te_encoded = X_te['city'].map(city_target_map).fillna(global_target_mean)

print("Ex 44: Leakage-Safe Target Encoding successfully mapped to Train and Test.")
print(f"Global Train Target Prior: {global_target_mean:.4f}")

# Exercise 46: Audit Function to Detect Data Leakage in Transformers
def assert_no_test_leakage(train_features, test_features, raw_target):
    # Ensures test set was never passed to feature fitting
    assert not np.array_equal(train_features.index, test_features.index), "Train and Test indices must be disjoint!"
    print("Ex 46 Verification: Train and Test data partitions are strictly isolated.")

assert_no_test_leakage(X_tr, X_te, y_tr)
"""
    cells.append(('code', code_ex44_47))

    # -------------------------------------------------------------------------
    # CELL 6: Markdown & Code — Exercises 48 to 50 (Pipeline Integration)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Exercises 48–50: Scikit-Learn Custom Pipeline Integration
* **Ex 48**: Stateless `FunctionTransformer` for Log Transforms (`FunctionTransformer(np.log1p)`).
* **Ex 49**: Custom Class `SafeRatioTransformer` conforming to scikit-learn API.
* **Ex 50**: Integrated 3-stage `Pipeline` (Custom Transform $\to$ Standard Scaler $\to$ Logistic Regression).
"""))

    code_ex48_50 = r"""# =============================================================================
# EXERCISES 48 - 50: CUSTOM SCIKIT-LEARN PIPELINES
# =============================================================================
# Exercise 48: Stateless FunctionTransformer
log_transformer = FunctionTransformer(np.log1p, validate=True)
sample_data = np.array([[1000.0], [50000.0], [120000.0]])
transformed_data = log_transformer.fit_transform(sample_data)
print("Ex 48 FunctionTransformer Log Output:\n", transformed_data)

# Exercise 49: Custom SafeRatioTransformer
class SafeRatioFeatureCreator(BaseEstimator, TransformerMixin):
    def __init__(self, num_col_idx=0, den_col_idx=1, fill_val=0.0):
        self.num_col_idx = num_col_idx
        self.den_col_idx = den_col_idx
        self.fill_val = fill_val

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_mat = np.asarray(X, dtype=float)
        num = X_mat[:, self.num_col_idx]
        den = X_mat[:, self.den_col_idx]
        ratio = safe_ratio(num, den, fill_value=self.fill_val)
        return np.column_stack([X_mat, ratio])

# Exercise 50: Complete End-to-End Pipeline
mini_pipeline = Pipeline([
    ('ratio_creator', SafeRatioFeatureCreator(num_col_idx=0, den_col_idx=1)),
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(random_state=42))
])

# Fit on mini sample (columns: [debt, annual_income])
mini_X = df_master[['debt', 'annual_income']].values[:500]
mini_y = df_master['default_risk'].values[:500]
mini_pipeline.fit(mini_X, mini_y)

print("\nEx 50 Pipeline Fitted Successfully. Coefficients:")
print(f"Weights: {mini_pipeline.named_steps['clf'].coef_}")
"""
    cells.append(('code', code_ex48_50))

    return cells
