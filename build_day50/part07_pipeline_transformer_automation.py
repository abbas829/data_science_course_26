"""
part07_pipeline_transformer_automation.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Sections 37 to 45:
- Sec 37: Feature Engineering Inside a Pipeline (Custom Transformer Integration)
- Sec 38: Leakage-Safe Custom Transformer Architecture (BaseEstimator, TransformerMixin, fit/transform)
- Sec 39: Train/Test Consistency Verification
- Sec 40: Feature Engineering Modular Function Library
- Sec 41: Professional Feature Naming Standard
- Sec 42: Comprehensive Feature Documentation Table (30+ Features Documented)
- Sec 43: Master Feature Engineering Automation Function (engineer_features)
- Sec 44: Automated Unit Tests for Feature Pipeline
- Sec 45: Feature Engineering Debugging Lab (10 Deliberately Broken Code Snippets & Solutions)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 37 & 38 Custom Transformer Architecture
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 37. Feature Engineering Inside a Pipeline

In production machine learning systems, feature engineering cannot exist as disconnected Jupyter Notebook script cells. It must be encapsulated into **scikit-learn compatible custom transformers**:

```text
========================================================================================================
                          PRODUCTION SCIKIT-LEARN PIPELINE ARCHITECTURE
========================================================================================================
                                     ┌───────────────────────────────────┐
                                     │  Raw Production Ingestion Payload │
                                     │  (Demographics, Accounts, Dates)  │
                                     └─────────────────┬─────────────────┘
                                                       │
                                                       ▼
                                     ┌───────────────────────────────────┐
                                     │ Step 1: CustomerFeatureEngineer   │
                                     │ (Ratios, Rates, Dates, Recency)   │
                                     └─────────────────┬─────────────────┘
                                                       │
                                                       ▼
                                     ┌───────────────────────────────────┐
                                     │ Step 2: ColumnTransformer         │
                                     │ (Median Impute + Robust Scaling,  │
                                     │  Most-Freq Impute + One-Hot Enc)  │
                                     └─────────────────┬─────────────────┘
                                                       │
                                                       ▼
                                     ┌───────────────────────────────────┐
                                     │ Step 3: Predictive Classifier     │
                                     │ (HistGradientBoosting / Logistic) │
                                     └─────────────────┬─────────────────┘
                                                       │
                                                       ▼
                                     ┌───────────────────────────────────┐
                                     │ Calibrated Production Risk Scores │
                                     └───────────────────────────────────┘
========================================================================================================
```

---

## 38. Leakage-Safe Custom Transformer: `CustomerFeatureEngineer`

To conform to the scikit-learn API:
1. Inherit from `BaseEstimator` and `TransformerMixin`.
2. Implement `fit(X, y=None)`:
   * For **deterministic stateless operations** (e.g. `debt / income`), `fit` simply records column metadata and returns `self`.
   * For **stateful operations** (e.g. empirical quantiles, training frequency tables, training group statistics), `fit` calculates parameters **strictly on the training data** and stores them as internal attributes ending with an underscore (`self.group_means_`).
3. Implement `transform(X)`: Applies the formulas using parameters learned during `fit`.
4. Implement `get_feature_names_out()`: Facilitates downstream schema tracking and explainability.
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Code — CustomerFeatureEngineer Implementation
    # -------------------------------------------------------------------------
    code_transformer = r"""# =============================================================================
# PRODUCTION-GRADE SCIKIT-LEARN FEATURE ENGINEERING TRANSFORMER
# =============================================================================
class CustomerFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, reference_date='2026-09-30', eps=1e-7):
        self.reference_date = reference_date
        self.eps = eps
        self.feature_names_out_ = None
        self.city_freq_map_ = {}
        self.global_city_freq_ = 0.0

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        
        # Stateful parameter learning: Compute city frequency strictly on training data
        if 'city' in X_df.columns:
            counts = X_df['city'].value_counts(normalize=True)
            self.city_freq_map_ = counts.to_dict()
            self.global_city_freq_ = float(counts.min() if not counts.empty else 0.0)
            
        return self

    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        ref_dt = pd.to_datetime(self.reference_date)
        
        # 1. Financial Ratios
        if 'debt' in X_df.columns and 'annual_income' in X_df.columns:
            X_df['debt_to_income_ratio'] = safe_ratio(X_df['debt'], X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 10.0))
            X_df['loan_to_income_ratio'] = safe_ratio(X_df.get('loan_amount', 0), X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 15.0))
            X_df['total_debt_exposure'] = X_df['debt'] + X_df.get('loan_amount', 0)
            
        if 'monthly_spend' in X_df.columns and 'annual_income' in X_df.columns:
            X_df['spend_to_income_ratio'] = safe_ratio(X_df['monthly_spend'] * 12.0, X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 5.0))
            
        if 'account_balance' in X_df.columns and 'monthly_spend' in X_df.columns:
            X_df['liquidity_runway_months'] = safe_ratio(X_df['account_balance'], X_df['monthly_spend'], eps=self.eps, clip_bounds=(0.0, 120.0))
            
        # 2. Behavioral Rates
        if 'account_age_months' in X_df.columns:
            tenure_yr = safe_ratio(X_df['account_age_months'], 12.0, fill_value=0.1, eps=self.eps)
            if 'num_transactions' in X_df.columns:
                X_df['transactions_per_month'] = safe_ratio(X_df['num_transactions'], X_df['account_age_months'], eps=self.eps, clip_bounds=(0.0, 50.0))
            if 'late_payments' in X_df.columns:
                X_df['late_payment_rate'] = safe_ratio(X_df['late_payments'], tenure_yr, eps=self.eps, clip_bounds=(0.0, 24.0))
            if 'support_calls' in X_df.columns:
                X_df['support_calls_per_month'] = safe_ratio(X_df['support_calls'], X_df['account_age_months'], eps=self.eps, clip_bounds=(0.0, 5.0))
                
        # 3. Binary Flags & Thresholds
        if 'late_payments' in X_df.columns:
            X_df['has_late_payment'] = (X_df['late_payments'] > 0).astype(int)
        if 'complaints' in X_df.columns:
            X_df['has_complaint'] = (X_df['complaints'] > 0).astype(int)
        if 'credit_score' in X_df.columns:
            X_df['low_credit_score_flag'] = (X_df['credit_score'] < 580).astype(int)
        if 'debt_to_income_ratio' in X_df.columns:
            X_df['high_debt_flag'] = (X_df['debt_to_income_ratio'] >= 0.43).astype(int)
            
        # 4. Dates & Recency
        if 'signup_date' in X_df.columns:
            s_dates = pd.to_datetime(X_df['signup_date'], errors='coerce')
            tenure_days = (ref_dt - s_dates).dt.days.clip(lower=1)
            X_df['customer_tenure_days'] = tenure_days
            X_df['signup_year'] = s_dates.dt.year.fillna(2020).astype(int)
            
            if 'last_activity_date' in X_df.columns:
                l_dates = pd.to_datetime(X_df['last_activity_date'], errors='coerce')
                recency_days = (ref_dt - l_dates).dt.days.clip(lower=0)
                X_df['days_since_last_activity'] = recency_days
                X_df['activity_recency_ratio'] = safe_ratio(recency_days, tenure_days, eps=self.eps, clip_bounds=(0.0, 1.0))

        # 5. Stateful Frequency Encoding
        if 'city' in X_df.columns:
            X_df['city_frequency'] = X_df['city'].map(self.city_freq_map_).fillna(self.global_city_freq_)
            
        # 6. Interaction Terms
        if 'annual_income' in X_df.columns and 'credit_score' in X_df.columns:
            X_df['income_x_credit_score'] = X_df['annual_income'] * X_df['credit_score']
            
        # Drop raw high-cardinality/timestamp columns not directly consumed by downstream models
        drop_cols = ['customer_id', 'signup_date', 'last_activity_date']
        X_df = X_df.drop(columns=[c for c in drop_cols if c in X_df.columns], errors='ignore')
        
        self.feature_names_out_ = np.array(X_df.columns, dtype=object)
        return X_df

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

print("CustomerFeatureEngineer defined successfully.")
"""
    cells.append(('code', code_transformer))

    # -------------------------------------------------------------------------
    # CELL 3: Markdown — Section 39 Train/Test Consistency
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 39. Train/Test Consistency: Single Pipeline Execution

In an enterprise architecture:
* `pipeline.fit(X_train, y_train)` fits the feature engineer, fits the column transformers, and fits the estimator.
* `pipeline.predict(X_test)` evaluates `X_test` with **zero manual script modifications**, guaranteeing absolute train/test parity and preventing production skew.
"""))

    # -------------------------------------------------------------------------
    # CELL 4: Code — Unified Pipeline Construction & Parity Test
    # -------------------------------------------------------------------------
    code_unified_pipeline = r"""# =============================================================================
# END-TO-END UNIFIED PRODUCTION PIPELINE VERIFICATION
# =============================================================================
# Define pipeline components
fe_step = CustomerFeatureEngineer(reference_date='2026-09-30')

# Fit transformer temporarily to infer generated schema
dummy_transformed = fe_step.fit_transform(X_train_raw.head(100))
gen_num_cols = dummy_transformed.select_dtypes(include=[np.number]).columns.tolist()
gen_cat_cols = dummy_transformed.select_dtypes(include=['object', 'category']).columns.tolist()

unified_preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), gen_num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ]), gen_cat_cols)
    ],
    remainder='drop'
)

unified_production_pipeline = Pipeline([
    ('feature_engineer', CustomerFeatureEngineer(reference_date='2026-09-30')),
    ('preprocessor', unified_preprocessor),
    ('classifier', HistGradientBoostingClassifier(max_iter=60, random_state=RANDOM_STATE))
])

print("Fitting End-to-End Unified Pipeline (Feature Engineer -> Preprocessor -> Classifier)...")
t0 = time.time()
unified_production_pipeline.fit(X_train_raw, y_train)
t_fit = time.time() - t0
print(f"Pipeline fitted on {X_train_raw.shape[0]:,} raw training samples in {t_fit:.2f}s.")

# Score strictly on RAW test set
y_pred_prod = unified_production_pipeline.predict(X_test_raw)
y_prob_prod = unified_production_pipeline.predict_proba(X_test_raw)[:, 1]

prod_roc = roc_auc_score(y_test, y_prob_prod)
prod_f1 = f1_score(y_test, y_pred_prod)

print(f"\nUnified Production Pipeline Test Set Evaluation:")
print(f"  * ROC-AUC Score : {prod_roc:.4f}")
print(f"  * F1-Score      : {prod_f1:.4f}")
print(f"  * Accuracy      : {accuracy_score(y_test, y_pred_prod):.4f}")
print(f"  * Precision     : {precision_score(y_test, y_pred_prod):.4f}")
print(f"  * Recall        : {recall_score(y_test, y_pred_prod):.4f}")
"""
    cells.append(('code', code_unified_pipeline))

    # -------------------------------------------------------------------------
    # CELL 5: Markdown — Section 40, 41, 42, 43 Documentation & Function Library
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 40. Modular Feature Engineering Function Library

For analytical scripts and data prep pipelines, we provide standalone, pure functions that adhere to functional programming paradigms (stateless, pure, non-mutating):

* `create_financial_features(df)`
* `create_behavioral_features(df)`
* `create_date_features(df, reference_date)`
* `create_interaction_features(df)`
* `engineer_features(df, tx_df)`

---

## 41. Feature Naming Standards

```text
┌─────────────────────────┬──────────────┬────────────────────────────────────────────────────────┐
│ Feature Sub-Type        │ Prefix/Tag   │ Canonical Examples                                     │
├─────────────────────────┼──────────────┼────────────────────────────────────────────────────────┤
│ Ratios & Quotients      │ ratio_ / _rt │ debt_to_income_ratio, spend_to_income_ratio            │
│ Rates per Time Unit     │ rate_ / _rate│ late_payment_rate, transactions_per_month              │
│ Binary Boolean Flags    │ has_ / is_   │ has_late_payment, is_subprime, high_debt_flag          │
│ Logarithmic Transforms  │ log_         │ log_annual_income, log_debt                            │
│ Aggregated Statistics   │ agg_ / _sum  │ total_tx_amount, avg_tx_amount, tx_amount_std          │
│ Time / Tenure Horizons  │ days_ / _mo  │ days_since_last_activity, customer_tenure_days         │
│ Cross-Interactions      │ _x_          │ income_x_credit_score, spend_x_tx_freq                 │
└─────────────────────────┴──────────────┴────────────────────────────────────────────────────────┘
```

---

## 42. Comprehensive Feature Documentation Table (30 Core Engineered Features)

| # | Feature Name | Mathematical Formula | Feature Type | Business Rationale | Leakage Risk | Downstream Usage |
|---|---|---|---|---|---|---|
| 1 | `debt_to_income_ratio` | `debt / (income + eps)` | Mathematical Ratio | Measures solvency & leverage | None (Historical) | Linear & Tree splits |
| 2 | `loan_to_income_ratio` | `loan_amt / (income + eps)` | Mathematical Ratio | Long-term debt burden | None (Historical) | Linear & Tree splits |
| 3 | `spend_to_income_ratio`| `(spend * 12) / (income + eps)` | Mathematical Ratio | Cash flow burn velocity | None (Historical) | Risk indicator |
| 4 | `balance_to_income_ratio`| `balance / (income + eps)` | Mathematical Ratio | Liquid wealth buffer | None (Historical) | Wealth tiering |
| 5 | `loan_to_balance_ratio`| `loan_amt / (balance + eps)` | Mathematical Ratio | Immediate payoff coverage | None (Historical) | Liquidity stress |
| 6 | `debt_to_balance_ratio`| `debt / (balance + eps)` | Mathematical Ratio | Unsecured leverage index | None (Historical) | Delinquency proxy |
| 7 | `monthly_spend_to_income`| `monthly_spend / monthly_income` | Mathematical Ratio | Monthly cash margin | None (Historical) | Budget stress |
| 8 | `liquidity_runway_months`| `balance / (monthly_spend + eps)`| Mathematical Ratio | Months until bankruptcy | None (Historical) | Insolvency runway |
| 9 | `total_debt_exposure` | `debt + loan_amount` | Mathematical Sum | Gross liabilities | None (Historical) | Exposure sizing |
| 10 | `income_minus_debt` | `annual_income - debt` | Mathematical Diff | Net income solvency cushion| None (Historical) | Linear models |
| 11 | `discretionary_savings` | `monthly_income - monthly_spend`| Mathematical Diff | Monthly cash surplus | None (Historical) | Affluence indicator |
| 12 | `transactions_per_month`| `num_tx / (account_age_mo + eps)`| Behavioral Rate | Engagement frequency | None (Historical) | Activity velocity |
| 13 | `spend_per_transaction`| `monthly_spend / (num_tx + eps)`| Behavioral Rate | Average ticket size proxy | None (Historical) | Fraud / Lifestyle |
| 14 | `late_payment_rate` | `late_payments / (tenure_yr + eps)`| Behavioral Rate | Habitual delinquency rate | None (Historical) | High-signal risk |
| 15 | `support_calls_per_month`| `support_calls / (account_age_mo)`| Behavioral Rate | Customer friction velocity | None (Historical) | Churn / Distress |
| 16 | `complaints_per_month` | `complaints / (account_age_mo)` | Behavioral Rate | Escalation severity rate | None (Historical) | Operational dispute |
| 17 | `products_per_year_tenure`| `products / (tenure_yr + eps)` | Behavioral Rate | Cross-sell adoption velocity| None (Historical) | Loyalty indicator |
| 18 | `has_late_payment` | `I(late_payments > 0)` | Binary Flag | Delinquency incident flag | None (Historical) | Tree partition |
| 19 | `has_complaint` | `I(complaints > 0)` | Binary Flag | Grievance incident flag | None (Historical) | Tree partition |
| 20 | `low_credit_score_flag`| `I(credit_score < 580)` | Threshold Flag | Subprime underwriting tier | None (Historical) | Regulatory cutoff |
| 21 | `high_debt_flag` | `I(DTI >= 0.43)` | Threshold Flag | CFPB Qualified Mortgage cap| None (Historical) | Regulatory cutoff |
| 22 | `high_spending_flag` | `I(spend_to_income >= 0.90)` | Threshold Flag | Paycheck-to-paycheck living| None (Historical) | Fragility flag |
| 23 | `customer_tenure_days` | `(ref_date - signup_date).days` | Date Duration | Full account relationship | None (Historical) | Baseline scale |
| 24 | `days_since_last_activity`| `(ref_date - last_act).days` | Date Recency | Days elapsed since login | None (Historical) | Churn signal |
| 25 | `activity_recency_ratio`| `days_inactive / (tenure_days)` | Recency Ratio | Proportional inactivity | None (Historical) | Dormancy rate |
| 26 | `city_frequency` | `P(city in Train)` | Frequency Encoding | Regional urbanization density| Train Only | Non-sparse geo |
| 27 | `income_x_credit_score`| `annual_income * credit_score` | Cross-Interaction | High-income prime score | None (Historical) | Non-linear synergy |
| 28 | `credit_x_late_pay_rate`| `credit_score * late_pay_rate` | Cross-Interaction | Delinquency credit decay | None (Historical) | Severe risk |
| 29 | `spending_last_30_days` | `Sum(tx_amount in past 30d)` | Rolling Window | Immediate expenditure burn | None (Historical) | Velocity trigger |
| 30 | `spending_velocity_30_90`| `spend_30d / (spend_90d / 3)` | Temporal Velocity | Accelerating outflow flag | None (Historical) | Liquidity shock |

---

## 43. Master Automation Function: `engineer_features()`
"""))

    # -------------------------------------------------------------------------
    # CELL 6: Code — Master engineer_features Function & Unit Tests
    # -------------------------------------------------------------------------
    code_master_func_tests = r"""# =============================================================================
# MASTER AUTOMATION FUNCTION & RIGOROUS UNIT TESTS
# =============================================================================
def engineer_features(df, tx_summary_df=None, reference_date='2026-09-30'):
    # Master pure function executing full Day 50 feature engineering pipeline
    df_res = apply_mathematical_financial_behavioral_features(df)
    df_res = apply_date_recency_and_merges(df_res, tx_summary_df, ref_date=pd.to_datetime(reference_date))
    df_res = apply_interaction_and_composite_features(df_res)
    return df_res

# -----------------------------------------------------------------------------
# Section 44: Rigorous Software Engineering Unit Tests for Features
# -----------------------------------------------------------------------------
def test_feature_engineering_suite():
    print("Executing Feature Engineering Unit Test Suite...")
    
    # Test 1: Safe Ratio Resilience
    assert safe_ratio(100, 0, fill_value=0.0) == 0.0, "Zero denominator must return fill_value!"
    assert safe_ratio(np.nan, 50, fill_value=0.0) == 0.0, "NaN numerator must return fill_value!"
    assert safe_ratio(100, np.nan, fill_value=0.0) == 0.0, "NaN denominator must return fill_value!"
    assert safe_ratio(1000, 10, clip_bounds=(0, 50)) == 50.0, "Upper clip bound violated!"
    
    # Test 2: Synthesize Tiny Edge-Case Payload
    test_payload = pd.DataFrame({
        'customer_id': ['T_001', 'T_002'],
        'age': [25, 65],
        'gender': ['Female', 'Male'],
        'education': ['Bachelor', 'High School'],
        'employment_type': ['Salaried', 'Retired'],
        'annual_income': [100000.0, 0.0], # Zero income edge case!
        'monthly_income': [8333.33, 0.0],
        'monthly_spend': [3000.0, 500.0],
        'account_balance': [20000.0, 0.0],
        'debt': [10000.0, 5000.0],
        'loan_amount': [20000.0, 0.0],
        'credit_score': [750, 480],
        'employment_years': [3.0, 40.0],
        'city': ['New York', 'Dallas'],
        'customer_segment': ['Gold', 'Standard'],
        'account_age_months': [24, 1], # 1 month edge case
        'num_transactions': [15, 0],
        'avg_transaction_value': [200.0, 0.0],
        'support_calls': [1, 8],
        'late_payments': [0, 3],
        'discount_rate': [0.05, 0.20],
        'signup_date': [pd.to_datetime('2024-09-30'), pd.to_datetime('2026-08-30')],
        'last_activity_date': [pd.to_datetime('2026-09-28'), pd.to_datetime('2026-09-10')],
        'preferred_channel': ['Mobile App', 'Branch'],
        'device_type': ['iOS', 'Android'],
        'customer_satisfaction': [9.0, 2.0],
        'marketing_contacts': [2, 10],
        'complaints': [0, 2],
        'products_owned': [3, 1]
    })
    
    feat_res = engineer_features(test_payload)
    
    # Assertions on Output Validity
    assert feat_res.shape[0] == 2, "Row count changed unexpectedly!"
    assert not np.isinf(feat_res['debt_to_income_ratio']).any(), "Infinities detected in debt_to_income_ratio!"
    assert not feat_res['debt_to_income_ratio'].isna().any(), "NaNs detected in debt_to_income_ratio!"
    assert feat_res.loc[1, 'debt_to_income_ratio'] == 0.0, "Zero income should yield 0.0 DTI under safe_ratio!"
    assert (feat_res['has_late_payment'].isin([0, 1])).all(), "Binary flags must strictly be 0 or 1!"
    assert (feat_res['customer_tenure_days'] > 0).all(), "Tenure days must be positive!"
    assert feat_res.loc[1, 'low_credit_score_flag'] == 1, "Credit score 480 must trigger low_credit_score_flag!"
    assert feat_res.loc[0, 'low_credit_score_flag'] == 0, "Credit score 750 must not trigger flag!"
    
    print("ALL 8 UNIT TESTS PASSED WITH ZERO ERRORS.")

test_feature_engineering_suite()
"""
    cells.append(('code', code_master_func_tests))

    # -------------------------------------------------------------------------
    # CELL 7: Markdown — Section 45 Feature Engineering Debugging Lab
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 45. Feature Engineering Debugging Lab: 10 Real-World Bugs & Solutions

Even seasoned engineers occasionally introduce catastrophic bugs during feature extraction. Below are **10 classic real-world bugs**, their diagnostics, and production-grade fixes:

```text
┌────┬─────────────────────────────┬──────────────────────────────────────────────────────────────────┐
│ #  │ Bug Pattern                 │ Root Cause & Professional Solution                               │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 1  │ Division by Zero            │ Bug: `df['A'] / df['B']` produces `np.inf` on zero denominators. │
│    │                             │ Fix: Use `safe_ratio(df['A'], df['B'], fill_value=0.0)`.          │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 2  │ Negative Customer Tenure    │ Bug: `df['signup_date'] - ref_date` yields negative timedelta.   │
│    │                             │ Fix: Chronology invariant: `(ref_date - df['signup']).dt.days`.  │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 3  │ Groupby Global Overwrite    │ Bug: `df.groupby('city')['spend'].mean()` without `.transform()` │
│    │                             │ returns series of length 10 instead of length N.                 │
│    │                             │ Fix: Use `.transform('mean')` or explicit `.merge()`.            │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 4  │ Post-Event Target Leakage   │ Bug: Including `collection_call_count` measured post-default.    │
│    │                             │ Fix: Enforce strict snapshot timestamp boundary filtering.       │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 5  │ Cartesian Merge Explosion   │ Bug: Merging on non-unique foreign keys duplicates customer rows!│
│    │                             │ Fix: Pre-aggregate child table to 1-row-per-customer before merge│
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 6  │ Simpson's Paradox in Mean   │ Bug: Taking `mean()` of `avg_transaction_value` across months.   │
│    │                             │ Fix: Recalculate from raw sums: `total_spend / total_tx_count`.  │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 7  │ Index Misalignment          │ Bug: Assigning Series with different index produces 100% NaNs!   │
│    │                             │ Fix: `df['new'] = s.values` or align `.index = df.index`.        │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 8  │ Out-of-Order `np.select`    │ Bug: Broad condition placed before narrow sub-condition.         │
│    │                             │ Fix: Order conditions strictly from most specific to general.    │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 9  │ Full-Dataset Frequency Leak │ Bug: `df['city'].value_counts()` computed before train/test split│
│    │                             │ Fix: Calculate value_counts strictly on `X_train` and `.map()`.  │
├────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ 10 │ Unhandled Production Levels │ Bug: Unseen category in test payload returns NaN from `.map()`.  │
│    │                             │ Fix: Always append `.fillna(global_train_default)`.              │
└────┴─────────────────────────────┴──────────────────────────────────────────────────────────────────┘
```
"""))

    # -------------------------------------------------------------------------
    # CELL 8: Code — Debugging Lab Demonstrations
    # -------------------------------------------------------------------------
    code_debug_demo = r"""# =============================================================================
# DEBUGGING LAB: DEMONSTRATING AND FIXING INDEX MISALIGNMENT & MERGE EXPLOSIONS
# =============================================================================
# Diagnostic Demo 1: Index Misalignment Bug
df_toy = pd.DataFrame({'val': [10, 20, 30]}, index=[101, 102, 103])
broken_series = pd.Series([100, 200, 300], index=[0, 1, 2]) # Misaligned index!

df_toy['broken_assignment'] = broken_series # Produces NaNs due to index mismatch!
df_toy['fixed_assignment'] = broken_series.values # Correct: Assigns raw underlying array!

print("Diagnostic 1: Index Misalignment Bug & Fix:")
print(df_toy)

# Diagnostic Demo 2: Cartesian Merge Duplicate Detection
parent_df = pd.DataFrame({'customer_id': ['C1', 'C2'], 'income': [50000, 75000]})
child_unaggregated = pd.DataFrame({'customer_id': ['C1', 'C1', 'C2'], 'tx_amount': [10, 20, 50]})

# Leaky / explosive merge without pre-aggregation:
exploded_merge = parent_df.merge(child_unaggregated, on='customer_id', how='left')
print(f"\nDiagnostic 2: Cartesian Merge Explosion: {len(parent_df)} parent rows became {len(exploded_merge)} rows!")

# Clean aggregate merge:
clean_child_agg = child_unaggregated.groupby('customer_id')['tx_amount'].sum().reset_index()
safe_merge = parent_df.merge(clean_child_agg, on='customer_id', how='left')
print(f"Safe Pre-Aggregated Merge: Preserved exact {len(safe_merge)} parent rows.")
"""
    cells.append(('code', code_debug_demo))

    return cells
