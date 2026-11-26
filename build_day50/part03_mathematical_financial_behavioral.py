"""
part03_mathematical_financial_behavioral.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Sections 8 to 16:
- Sec 8: Feature Engineering Taxonomy (A to G)
- Sec 9: Simple Mathematical Features (Sum, Diff, Product, Ratio, Stability)
- Sec 10: Safe Ratio Engineering (reusable safe_ratio function)
- Sec 11: Financial Ratio Features (7 ratios with complete audit: formula, intuition, utility, risks, leakage)
- Sec 12: Behavioral Rate Features (7 rates normalized by tenure/activity)
- Sec 13: Count vs Binary Indicator Features (sparsity & non-linearity)
- Sec 14: Threshold Features (domain vs data-driven vs arbitrary)
- Sec 15: Binning Strategies (pd.cut vs pd.qcut vs domain intervals)
- Sec 16: Logarithmic Features (np.log1p skewness compression)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 8 Feature Engineering Taxonomy
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 8. The Feature Engineering Taxonomy

To engineer features systematically rather than haphazardly, we organize all feature creation methods into an exhaustive **7-branch taxonomy**:

```text
========================================================================================================
                                  THE 7-BRANCH FEATURE ENGINEERING TAXONOMY
========================================================================================================
┌─────────────────────────┬──────────────────────────────┬─────────────────────────────────────────────┐
│ Category                │ Core Mathematical Operations │ Concrete Real-World Examples                │
├─────────────────────────┼──────────────────────────────┼─────────────────────────────────────────────┤
│ A. Mathematical         │ Sum, Difference, Product,    │ • total_debt_exposure = debt + loan_amount  │
│    Features             │ Ratio, Logarithm, Powers     │ • net_liquid_cushion = balance - spend      │
│                         │                              │ • log_annual_income = log1p(income)         │
├─────────────────────────┼──────────────────────────────┼─────────────────────────────────────────────┤
│ B. Interaction          │ Cross-Products, Ratios of    │ • income_x_credit_score                     │
│    Features             │ Interactions, Conditionals   │ • credit_score_x_late_payment_rate          │
│                         │                              │ • segment_x_preferred_channel               │
├─────────────────────────┼──────────────────────────────┼─────────────────────────────────────────────┤
│ C. Aggregation          │ Group-by statistics: Sum,    │ • customer_total_transactions               │
│    Features             │ Mean, Median, Min, Max, Std  │ • customer_avg_monthly_spend                │
│                         │                              │ • spend_volatility_std                      │
├─────────────────────────┼──────────────────────────────┼─────────────────────────────────────────────┤
│ D. Date & Temporal      │ Calendar extraction, Tenure, │ • customer_tenure_months                    │
│    Features             │ Recency gaps, Velocity       │ • days_since_last_activity                  │
│                         │                              │ • activity_recency_ratio                    │
├─────────────────────────┼──────────────────────────────┼─────────────────────────────────────────────┤
│ E. Categorical          │ Frequency encoding, Rare-    │ • city_frequency_probability                │
│    Features             │ level grouping, Combinations │ • high_value_channel_indicator              │
│                         │                              │ • combined_edu_employment_tier              │
├─────────────────────────┼──────────────────────────────┼─────────────────────────────────────────────┤
│ F. Behavioral           │ Rate of action per unit of   │ • transactions_per_month_tenure             │
│    Features             │ time or expenditure          │ • spend_per_transaction                     │
│                         │                              │ • complaints_per_year_tenure                │
├─────────────────────────┼──────────────────────────────┼─────────────────────────────────────────────┤
│ G. Domain & Business    │ Codified industry standards  │ • debt_to_income_ratio (DTI)                │
│    Features             │ and regulatory metrics       │ • emergency_savings_runway_months           │
│                         │                              │ • living_paycheck_to_paycheck_flag          │
└─────────────────────────┴──────────────────────────────┴─────────────────────────────────────────────┘
```
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Markdown — Section 9 Simple Mathematical Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 9. Simple Mathematical Features

Elementary arithmetic operators ($+$, $-$, $\times$, $\div$) allow us to synthesize compound business concepts from isolated measurements.

### 1. Addition ($A + B$): Combining Exposure and Capital
* **Use Case**: Summing disparate liability or asset accounts into a consolidated figure.
* **Example**:
  $$\text{total\_debt\_exposure} = \text{debt} + \text{loan\_amount}$$
* **Intuition**: Credit limits and underwriting caps govern *total aggregate exposure*, not individual loan silos.

### 2. Difference ($A - B$): Net Worth & Liquidity Margins
* **Use Case**: Comparing cash inflow against debt or expenditures.
* **Example**:
  $$\text{income\_minus\_debt} = \text{annual\_income} - \text{debt}$$
  $$\text{discretionary\_savings\_buffer} = \text{monthly\_income} - \text{monthly\_spend}$$
* **Intuition**: Captures surplus cash generation. Negative values signal negative monthly cash flow.

### 3. Product ($A \times B$): Compounding Intensity & Volume
* **Use Case**: Modeling simultaneous scaling effects.
* **Example**:
  $$\text{annual\_transaction\_volume\_proxy} = \text{num\_transactions} \times \text{avg\_transaction\_value} \times 12$$

### 4. Ratio ($A \div B$): Relative Scale & Efficiency
* **Use Case**: Measuring leverage, efficiency, or concentration.
* **Example**:
  $$\text{debt\_to\_income} = \frac{\text{debt}}{\text{annual\_income}}$$
* **The Hazard**: Naive floating-point division ($A / B$) is notoriously dangerous in production pipelines!
"""))

    # -------------------------------------------------------------------------
    # CELL 3: Markdown — Section 10 Safe Ratio Engineering
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 10. Safe Ratio Engineering: The `safe_ratio()` Function

### Why Blindly Doing `df['A'] / df['B']` Kills Machine Learning Pipelines:
1. **Division by Zero**: If $B = 0$, NumPy generates `np.inf` or `-np.inf`. Scikit-learn estimators (`LinearRegression`, `LogisticRegression`, `HistGradientBoostingClassifier`, `RandomForestClassifier`) will immediately throw a fatal `ValueError: Input contains NaN, infinity or a value too large for dtype('float64')`.
2. **Missing Denominators**: If either numerator or denominator is `NaN`, standard division produces `NaN`, requiring extra imputation steps.
3. **Negative Denominators**: When computing coverage or runway ratios, a negative denominator flips the sign unintuitively (e.g. $-\$5,000$ cash / $-\$2,000$ burn yields $+2.5$).
4. **Extreme Outliers from Tiny Denominators**: If $B = 0.0001$, the ratio explodes to $10,000,000$, distorting mean, standard deviation, and gradient descent updates.

### The Production Standard: `safe_ratio()`
To eliminate these issues, we construct a vector-optimized, production-hardened `safe_ratio` utility:
"""))

    # -------------------------------------------------------------------------
    # CELL 4: Code — safe_ratio Implementation & Verification
    # -------------------------------------------------------------------------
    code_safe_ratio = r"""# =============================================================================
# PRODUCTION-GRADE SAFE RATIO UTILITY
# =============================================================================
def safe_ratio(numerator, denominator, fill_value=0.0, eps=1e-7, clip_bounds=(None, None)):
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    
    if num.ndim == 0 and den.ndim == 0:
        if np.isnan(num) or np.isnan(den) or abs(den) <= eps:
            val = fill_value
        else:
            val = num / den
            if np.isinf(val) or np.isnan(val):
                val = fill_value
            lower, upper = clip_bounds
            if lower is not None or upper is not None:
                val = np.clip(val, lower, upper)
        return float(val)
        
    num, den = np.broadcast_arrays(num, den)
    with np.errstate(divide='ignore', invalid='ignore'):
        valid_mask = (~np.isnan(num)) & (~np.isnan(den)) & (np.abs(den) > eps)
        result = np.full_like(num, fill_value=fill_value, dtype=float)
        result[valid_mask] = num[valid_mask] / den[valid_mask]
        result[np.isinf(result) | np.isnan(result)] = fill_value
        lower, upper = clip_bounds
        if lower is not None or upper is not None:
            result = np.clip(result, a_min=lower, a_max=upper)
            
    if isinstance(numerator, pd.Series):
        return pd.Series(result, index=numerator.index, name=numerator.name)
    return result

# Demonstration of resilience against division hazards:
test_num = pd.Series([100.0, 50.0,  0.0,  75.0, np.nan, 200.0])
test_den = pd.Series([ 20.0,  0.0, 10.0, -15.0,  30.0,   0.000000001])

res_naive = test_num / test_den
res_safe  = safe_ratio(test_num, test_den, fill_value=0.0, eps=1e-6, clip_bounds=(-100.0, 100.0))

comparison_df = pd.DataFrame({
    'Numerator': test_num,
    'Denominator': test_den,
    'Naive Division (A / B)': res_naive,
    'safe_ratio(A, B)': res_safe
})
print("Hazard Audit: Naive Division vs. safe_ratio()")
comparison_df
"""
    cells.append(('code', code_safe_ratio))

    # -------------------------------------------------------------------------
    # CELL 5: Markdown — Section 11 Financial Ratio Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 11. Financial Ratio Features: 7 High-Signal Domain Metrics

In financial services and risk modeling, domain ratios provide scale-invariant indicators of economic health. We engineer 7 core financial ratios for our customer dataset:

```text
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 CORE FINANCIAL RATIO INVENTORY & AUDIT                                 │
├────┬─────────────────────────────┬─────────────────────────────────────────────────┬───────────────────┤
│ #  │ Feature Name                │ Formula                                         │ Leakage Risk      │
├────┼─────────────────────────────┼─────────────────────────────────────────────────┼───────────────────┤
│ 1  │ debt_to_income_ratio        │ safe_ratio(debt, annual_income)                 │ None (Historical) │
│ 2  │ loan_to_income_ratio        │ safe_ratio(loan_amount, annual_income)          │ None (Historical) │
│ 3  │ spend_to_income_ratio       │ safe_ratio(monthly_spend * 12, annual_income)   │ None (Historical) │
│ 4  │ balance_to_income_ratio     │ safe_ratio(account_balance, annual_income)      │ None (Historical) │
│ 5  │ loan_to_balance_ratio       │ safe_ratio(loan_amount, account_balance)        │ None (Historical) │
│ 6  │ debt_to_balance_ratio       │ safe_ratio(debt, account_balance)               │ None (Historical) │
│ 7  │ monthly_spend_to_income     │ safe_ratio(monthly_spend, monthly_income)       │ None (Historical) │
└────┴─────────────────────────────┴─────────────────────────────────────────────────┴───────────────────┘
```

### Deep Audit of the 7 Financial Ratios:

#### 1. `debt_to_income_ratio` (DTI)
* **Business Interpretation**: The proportion of annual gross income encumbered by debt. Standard mortgage and lending benchmarks flag DTI $> 0.43$ as high risk.
* **Potential Usefulness**: Directly scales debt magnitude by capacity to pay. A \$50k debt on \$200k income ($\text{DTI} = 0.25$) is safe; on \$35k income ($\text{DTI} = 1.43$) it is insolvent.
* **Potential Risk**: Can be skewed if income is reported as zero or near-zero; requires `safe_ratio` with clipping bounds.
* **Leakage Consideration**: Safe. Uses historical annualized figures recorded prior to the underwriting event.

#### 2. `loan_to_income_ratio` (LTI)
* **Business Interpretation**: Size of outstanding term loans relative to annual earning power.
* **Potential Usefulness**: Isolates long-term structured amortizing debt from revolving credit card balances.

#### 3. `spend_to_income_ratio`
* **Business Interpretation**: Annualized burn rate relative to gross earnings.
* **Potential Usefulness**: Ratios $> 1.0$ indicate the household is running an active cash deficit and drawing down savings or accumulating debt.

#### 4. `balance_to_income_ratio`
* **Business Interpretation**: Cash wealth accumulation multiple.
* **Potential Usefulness**: Identifies affluent or disciplined savers who retain substantial liquid wealth relative to income.

#### 5. `loan_to_balance_ratio`
* **Business Interpretation**: Obligation size relative to immediate liquid reserves.
* **Potential Usefulness**: Measures whether a customer could immediately liquidate savings to settle loans in a catastrophic emergency.

#### 6. `debt_to_balance_ratio`
* **Business Interpretation**: Leverage against cash.
* **Potential Usefulness**: Differentiates debtors with collateral/cash from unsecured debtors with zero reserves.

#### 7. `monthly_spend_to_income`
* **Business Interpretation**: Granular monthly burn-to-earn velocity.
* **Potential Usefulness**: High-frequency indicator of monthly cash margin.
"""))

    # -------------------------------------------------------------------------
    # CELL 6: Markdown — Section 12 Behavioral Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 12. Behavioral Features: 7 Tenure-Normalized Rate Metrics

### Why Cumulative Counts are Deceptive:
Raw integer counts (e.g. `num_transactions = 100`, `late_payments = 3`, `support_calls = 10`) are heavily confounded by **customer tenure**:
* Customer A: 3 late payments over **10 years** (120 months) $\implies \mathbf{0.25}$ late payments/year (Highly reliable customer).
* Customer B: 3 late payments over **3 months** $\implies \mathbf{12.0}$ late payments/year (Imminent default risk!).

If a machine learning model receives only raw `late_payments`, it cannot distinguish Customer A from Customer B without learning an intricate multi-split interaction. By engineering **rate features**, we hand the normalized behavioral velocity directly to the algorithm!

```text
┌────┬─────────────────────────────┬────────────────────────────────────────────────────────┐
│ #  │ Behavioral Rate Feature     │ Formula                                                │
├────┼─────────────────────────────┼────────────────────────────────────────────────────────┤
│ 1  │ transactions_per_month      │ safe_ratio(num_transactions, account_age_months)       │
│ 2  │ spend_per_transaction       │ safe_ratio(monthly_spend, num_transactions)            │
│ 3  │ support_calls_per_month     │ safe_ratio(support_calls, account_age_months)          │
│ 4  │ complaints_per_month        │ safe_ratio(complaints, account_age_months)             │
│ 5  │ marketing_contact_rate      │ safe_ratio(marketing_contacts, account_age_months)     │
│ 6  │ late_payment_rate           │ safe_ratio(late_payments, account_age_months / 12.0)   │
│ 7  │ products_per_year_tenure    │ safe_ratio(products_owned, account_age_months / 12.0)  │
└────┴─────────────────────────────┴────────────────────────────────────────────────────────┘
```
"""))

    # -------------------------------------------------------------------------
    # CELL 7: Markdown — Section 13 Count Features & Indicators
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 13. Count vs. Binary Indicator Features

In credit and churn modeling, rare adverse events often exhibit **extreme non-linear step functions**. 

### Count vs. Binary Indicator:
* `complaints` $\in \{0, 1, 2, 3, 4, 5\}$
  * For linear models, each increment $+1$ assumes a constant additive penalty on log-odds ($\beta \cdot x$).
  * In reality, the difference between **0 complaints** and **1 complaint** is a massive psychological and behavioral transition (from satisfied to aggrieved), whereas the difference between **4 and 5 complaints** is marginal.
* Binary indicators (`has_complaint`, `has_late_payment`) convert zero-inflated count distributions into clean boolean split signals.

We engineer:
* `has_complaint`: $1$ if `complaints` $> 0$, else $0$.
* `has_late_payment`: $1$ if `late_payments` $> 0$, else $0$.
* `has_multiple_products`: $1$ if `products_owned` $> 1$, else $0$.
* `has_support_interaction`: $1$ if `support_calls` $> 0$, else $0$.
* `has_marketing_contact`: $1$ if `marketing_contacts` $> 0$, else $0$.
"""))

    # -------------------------------------------------------------------------
    # CELL 8: Markdown — Section 14 Threshold Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 14. Threshold Features: Domain-Informed vs. Arbitrary Flags

Threshold features discretize continuous metrics into binary indicators based on domain milestones:

```text
   Continuous Distribution               Domain Threshold Boundary              Binary Representation
┌──────────────────────────────┐        ┌───────────────────────────────┐      ┌──────────────────────┐
│ credit_score ∈ [300, 850]    │───────>│ Subprime Cutoff (< 580)       │─────>│ is_subprime ∈ {0, 1} │
│ debt_to_income ∈ [0, 5.0]    │        │ Qualified Mortgage Cap (> 0.43│      │ high_debt_burden     │
└──────────────────────────────┘        └───────────────────────────────┘      └──────────────────────┘
```

### The 3 Threshold Philosophies:
1. **Domain-Informed Thresholds (Gold Standard)**: Derived from codified regulatory rules or economic realities (e.g. FICO $< 580$ is universally classified as "Subprime"; DTI $> 0.43$ violates CFPB Qualified Mortgage standards).
2. **Data-Driven Quantile Thresholds**: Derived from training set empirical percentiles (e.g. top 10% highest spenders: `monthly_spend > P90`). Must be computed *strictly on the training set* to prevent data leakage!
3. **Arbitrary Thresholds (Dangerous)**: Choosing ad-hoc numbers without statistical or domain justification (e.g. `age > 41.5`). Fragile and prone to overfitting.

We construct 6 domain-informed threshold features:
* `high_income`: `annual_income >= 120,000` (Upper middle-class affluence threshold)
* `high_debt`: `debt_to_income_ratio >= 0.43` (Regulatory mortgage debt ceiling)
* `high_spending`: `spend_to_income_ratio >= 0.90` (Living paycheck-to-paycheck flag)
* `low_credit_score`: `credit_score < 580` (FICO Subprime boundary)
* `frequent_late_payer`: `late_payment_rate >= 1.5` (Delinquency rate $> 1.5$ per year)
* `high_support_usage`: `support_calls >= 5` (Operational friction indicator)
"""))

    # -------------------------------------------------------------------------
    # CELL 9: Markdown — Section 15 Binning Strategies
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 15. Discretization & Binning: `pd.cut()` vs. `pd.qcut()`

Binning transforms continuous variables into discrete categorical bands.

```text
┌──────────────────────┬──────────────────────────────────────────┬──────────────────────────────────────────┐
│ Binning Methodology  │ Pandas Function                          │ Core Mechanics & Use Case                │
├──────────────────────┼──────────────────────────────────────────┼──────────────────────────────────────────┤
│ Equal-Width Binning  │ pd.cut(df['col'], bins=5)                │ Divides the range [min, max] into equal  │
│                      │                                          │ length intervals. Highly sensitive to    │
│                      │                                          │ outlier skewness!                        │
├──────────────────────┼──────────────────────────────────────────┼──────────────────────────────────────────┤
│ Quantile Binning     │ pd.qcut(df['col'], q=5)                  │ Divides data into equal sample-size      │
│                      │                                          │ bins (e.g. quintiles). Guarantees equal  │
│                      │                                          │ representation across all categories.    │
├──────────────────────┼──────────────────────────────────────────┼──────────────────────────────────────────┤
│ Domain-Based Bins    │ pd.cut(df['col'], bins=[0, 580, 670, ...])│ Leverages industry taxonomy (e.g. FICO   │
│                      │                                          │ credit score tiers).                     │
└──────────────────────┴──────────────────────────────────────────┴──────────────────────────────────────────┘
```

### Demonstration of Domain Binning:
* `age_group`: Young Adult ($18–30$), Early Career ($31–45$), Prime Earning ($46–60$), Senior ($61+$).
* `income_group`: Low ($< \$40\text{k}$), Middle (\$40k–\$85k), Upper-Middle (\$85k–\$150k), Affluent ($\ge \$150\text{k}$).
* `credit_score_group`: Deep Subprime ($< 580$), Fair ($580–669$), Good ($670–739$), Very Good ($740–799$), Exceptional ($800–850$).
"""))

    # -------------------------------------------------------------------------
    # CELL 10: Markdown — Section 16 Logarithmic Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 16. Logarithmic Features: Compressing Heavy-Tailed Distributions

Monetary distributions (income, debt, transaction volume, asset valuation) almost universally follow **Pareto or Lognormal distributions** with extreme right skewness.

### Why Apply `np.log1p()`:
1. **Compresses Multi-Order-of-Magnitude Variance**: Reduces a range of $\$15,000 \to \$450,000$ to $9.6 \to 13.0$.
2. **Stabilizes Gradient Updates**: In gradient-based models (Logistic Regression, Neural Networks), extreme outliers produce massive gradient steps that destabilize convergence.
3. **Linearizes Elastic Relationships**: In economics, percentage changes in income produce proportional shifts in spending ($\log(Y) \approx \beta \log(X)$).
4. **Safety with Zero**: `np.log1p(x)` calculates $\ln(1 + x)$, natively avoiding $\ln(0) = -\infty$ for zero-value accounts.

We engineer:
* `log_annual_income = np.log1p(annual_income)`
* `log_debt = np.log1p(debt)`
* `log_monthly_spend = np.log1p(monthly_spend)`
* `log_loan_amount = np.log1p(loan_amount)`
"""))

    # -------------------------------------------------------------------------
    # CELL 11: Code — Implementation of Sections 9-16 Feature Creation
    # -------------------------------------------------------------------------
    code_feat_creation = r"""# =============================================================================
# IMPLEMENTATION: FINANCIAL, BEHAVIORAL, BINNING & LOGARITHMIC FEATURES
# =============================================================================
def apply_mathematical_financial_behavioral_features(df):
    df_out = df.copy()
    
    # 1. Simple Mathematical Features (Sec 9)
    df_out['total_debt_exposure'] = df_out['debt'] + df_out['loan_amount']
    df_out['income_minus_debt'] = df_out['annual_income'] - df_out['debt']
    df_out['discretionary_savings_buffer'] = df_out['monthly_income'] - df_out['monthly_spend']
    df_out['income_spend_interaction'] = df_out['annual_income'] * df_out['monthly_spend']
    
    # 2. Financial Ratio Features using safe_ratio (Sec 10 & 11)
    df_out['debt_to_income_ratio'] = safe_ratio(df_out['debt'], df_out['annual_income'], clip_bounds=(0.0, 10.0))
    df_out['loan_to_income_ratio'] = safe_ratio(df_out['loan_amount'], df_out['annual_income'], clip_bounds=(0.0, 15.0))
    df_out['spend_to_income_ratio'] = safe_ratio(df_out['monthly_spend'] * 12.0, df_out['annual_income'], clip_bounds=(0.0, 5.0))
    df_out['balance_to_income_ratio'] = safe_ratio(df_out['account_balance'], df_out['annual_income'], clip_bounds=(0.0, 20.0))
    df_out['loan_to_balance_ratio'] = safe_ratio(df_out['loan_amount'], df_out['account_balance'], clip_bounds=(0.0, 50.0))
    df_out['debt_to_balance_ratio'] = safe_ratio(df_out['debt'], df_out['account_balance'], clip_bounds=(0.0, 50.0))
    df_out['monthly_spend_to_income'] = safe_ratio(df_out['monthly_spend'], df_out['monthly_income'], clip_bounds=(0.0, 5.0))
    
    # Liquidity Runway in Months
    df_out['liquidity_runway_months'] = safe_ratio(df_out['account_balance'], df_out['monthly_spend'], clip_bounds=(0.0, 120.0))
    
    # 3. Behavioral Features (Sec 12)
    tenure_years = safe_ratio(df_out['account_age_months'], 12.0, fill_value=0.1)
    df_out['transactions_per_month'] = safe_ratio(df_out['num_transactions'], df_out['account_age_months'], clip_bounds=(0.0, 50.0))
    df_out['spend_per_transaction'] = safe_ratio(df_out['monthly_spend'], df_out['num_transactions'], clip_bounds=(0.0, 5000.0))
    df_out['support_calls_per_month'] = safe_ratio(df_out['support_calls'], df_out['account_age_months'], clip_bounds=(0.0, 5.0))
    df_out['complaints_per_month'] = safe_ratio(df_out['complaints'], df_out['account_age_months'], clip_bounds=(0.0, 2.0))
    df_out['marketing_contact_rate'] = safe_ratio(df_out['marketing_contacts'], df_out['account_age_months'], clip_bounds=(0.0, 10.0))
    df_out['late_payment_rate'] = safe_ratio(df_out['late_payments'], tenure_years, clip_bounds=(0.0, 24.0))
    df_out['products_per_year_tenure'] = safe_ratio(df_out['products_owned'], tenure_years, clip_bounds=(0.0, 12.0))
    
    # 4. Count & Binary Indicators (Sec 13)
    df_out['has_complaint'] = (df_out['complaints'] > 0).astype(int)
    df_out['has_late_payment'] = (df_out['late_payments'] > 0).astype(int)
    df_out['has_multiple_products'] = (df_out['products_owned'] > 1).astype(int)
    df_out['has_support_interaction'] = (df_out['support_calls'] > 0).astype(int)
    df_out['has_marketing_contact'] = (df_out['marketing_contacts'] > 0).astype(int)
    
    # 5. Threshold Features (Sec 14)
    df_out['high_income_flag'] = (df_out['annual_income'] >= 120000).astype(int)
    df_out['high_debt_flag'] = (df_out['debt_to_income_ratio'] >= 0.43).astype(int)
    df_out['high_spending_flag'] = (df_out['spend_to_income_ratio'] >= 0.90).astype(int)
    df_out['low_credit_score_flag'] = (df_out['credit_score'] < 580).astype(int)
    df_out['frequent_late_payer_flag'] = (df_out['late_payment_rate'] >= 1.5).astype(int)
    df_out['high_support_usage_flag'] = (df_out['support_calls'] >= 5).astype(int)
    
    # 6. Binning (Sec 15)
    df_out['age_group'] = pd.cut(
        df_out['age'],
        bins=[17, 30, 45, 60, 100],
        labels=['Young_Adult', 'Early_Career', 'Prime_Earning', 'Senior']
    ).astype(str)
    
    df_out['income_group'] = pd.cut(
        df_out['annual_income'],
        bins=[0, 40000, 85000, 150000, np.inf],
        labels=['Low', 'Middle', 'Upper_Middle', 'Affluent']
    ).astype(str)
    
    df_out['credit_score_group'] = pd.cut(
        df_out['credit_score'],
        bins=[299, 579, 669, 739, 799, 851],
        labels=['Deep_Subprime', 'Fair', 'Good', 'Very_Good', 'Exceptional']
    ).astype(str)
    
    # 7. Logarithmic Features (Sec 16)
    df_out['log_annual_income'] = np.log1p(df_out['annual_income'])
    df_out['log_debt'] = np.log1p(df_out['debt'])
    df_out['log_monthly_spend'] = np.log1p(df_out['monthly_spend'])
    df_out['log_loan_amount'] = np.log1p(df_out['loan_amount'])
    
    return df_out

print("Applying Mathematical, Financial, Behavioral, Binning & Logarithmic Transformations...")
t0 = time.time()
df_math_engineered = apply_mathematical_financial_behavioral_features(df_master)
print(f"Feature block created successfully in {time.time() - t0:.2f}s.")
print(f"New DataFrame shape: {df_math_engineered.shape[1]} columns (added {df_math_engineered.shape[1] - df_master.shape[1]} features).")

sample_cols = [
    'customer_id', 'debt_to_income_ratio', 'spend_to_income_ratio', 
    'liquidity_runway_months', 'late_payment_rate', 'credit_score_group', 
    'log_annual_income', 'high_debt_flag'
]
df_math_engineered[sample_cols].head(5)
"""
    cells.append(('code', code_feat_creation))

    return cells
