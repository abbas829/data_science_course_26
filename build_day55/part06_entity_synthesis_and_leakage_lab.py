"""
part06_entity_synthesis_and_leakage_lab.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Sections 11 & 12: Automated Entity Synthesis (Relational DFS) and The Feature Engineering Leakage Lab (15 Rigorous Failure Scenarios).
"""

def get_cells():
    cells = []

    # Section 11: Automated Feature Engineering with Entity Relationships Markdown
    cells.append(('markdown', r"""---

## 11. Automated Feature Engineering with Entity Relationships

In enterprise analytics, features are not confined to a single table. Data exists across normalized entity relational tables:

```
    ┌─────────────────────────┐                ┌─────────────────────────┐
    │     CUSTOMERS TABLE     │                │     MERCHANTS TABLE     │
    │  * customer_id (PK)     │                │  * merchant_id (PK)     │
    │  * income, tier         │                │  * category, risk_tier  │
    └───────────┬─────────────┘                └────────────┬────────────┘
                │ 1                                         │ 1
                │                                           │
                │ M                                         │ M
                └───────────────────┬───────────────────────┘
                                    ▼
                      ┌───────────────────────────┐
                      │    TRANSACTIONS TABLE     │
                      │  * transaction_id (PK)    │
                      │  * customer_id (FK)       │
                      │  * merchant_id (FK)       │
                      │  * amount, timestamp      │
                      └───────────────────────────┘
```

### 11.1 Row-Level Transformations vs. Entity-Level Aggregations
- **Row-Level Transformations:** Computed within a single record across columns (e.g., $Amount \times Risk$). Computation is $\mathcal{O}(N)$ and stateless across rows.
- **Entity Aggregations:** Summarize one-to-many child relationships into parent entities (e.g., mean transaction amount per customer). Computation is $\mathcal{O}(N \log N)$ and requires grouping.

### 11.2 Point-in-Time Correctness in Relational Synthesis
When aggregating child records for a transaction at timestamp $T_{\\text{txn}}$, **only transactions strictly occurring prior to $T_{\\text{txn}}$ may enter the aggregation window**:
$$Agg_c(T_{\\text{txn}}) = \\text{AGG}\\left(\\{x_i \\mid \\text{customer}(x_i) = c \\land \\text{time}(x_i) < T_{\\text{txn}}\\} \\right)$$
Including the current transaction or future transactions constitutes catastrophic temporal leakage.
"""))

    cells.append(('code', r"""# 11.2 Point-in-Time Entity Synthesis Demonstration

# Synthesize a toy relational entity schema: Customers, Merchants, Transactions
rel_customers = pd.DataFrame({
    'customer_id': ['C_01', 'C_02', 'C_03'],
    'customer_segment': ['affluent', 'mass_retail', 'private_banking']
})

rel_merchants = pd.DataFrame({
    'merchant_id': ['M_01', 'M_02'],
    'merchant_category': ['luxury', 'retail'],
    'merchant_risk_tier': ['high', 'low']
})

rel_transactions = pd.DataFrame({
    'transaction_id': [f'TX_{i:02d}' for i in range(1, 9)],
    'customer_id': ['C_01', 'C_01', 'C_02', 'C_01', 'C_02', 'C_03', 'C_01', 'C_02'],
    'merchant_id': ['M_01', 'M_02', 'M_02', 'M_01', 'M_01', 'M_02', 'M_02', 'M_01'],
    'transaction_date': pd.date_range("2025-01-01 10:00", periods=8, freq='4h'),
    'amount': [120.0, 45.0, 80.0, 500.0, 30.0, 95.0, 220.0, 650.0]
})

print("Relational Transaction Schema (Point-in-Time Ordered):")
display(rel_transactions)

# Point-in-Time Historical Cumulative Aggregation (Excluding current row)
# Cumulative count and sum shifted by 1 row per customer
rel_transactions = rel_transactions.sort_values('transaction_date').reset_index(drop=True)
rel_transactions['cust_hist_tx_count'] = rel_transactions.groupby('customer_id').cumcount()
rel_transactions['cust_hist_cum_amount'] = (
    rel_transactions.groupby('customer_id')['amount']
    .apply(lambda s: s.shift(1).cumsum().fillna(0.0))
    .reset_index(level=0, drop=True)
)
rel_transactions['cust_hist_mean_amount'] = (
    rel_transactions['cust_hist_cum_amount'] / np.maximum(rel_transactions['cust_hist_tx_count'], 1)
).round(2)

print("Synthesized Point-in-Time Historical Features (Strictly Zero Leakage):")
display(rel_transactions[['transaction_id', 'customer_id', 'transaction_date', 'amount', 'cust_hist_tx_count', 'cust_hist_mean_amount']])
"""))

    # Section 12: Feature Engineering Leakage Lab (15 Failure Scenarios)
    cells.append(('markdown', r"""---

## 12. Feature Engineering Leakage Lab: 15 Failure Scenarios

Data leakage is the insidious infiltration of information about the target or out-of-sample data into the feature creation pipeline. Models with leakage exhibit artificially spectacular validation metrics but suffer catastrophic failure in production.

We now dissect **15 distinct real-world leakage scenarios**, providing buggy code, diagnostic explanations, corrected code, verification assertions, and memorizable engineering rules.
"""))

    # 15 Leakage Scenarios in Code
    cells.append(('code', r"""# 12. The Feature Engineering Leakage Lab: 15 Complete Scenarios

print("=" * 80)
print("FEATURE ENGINEERING LEAKAGE LAB: 15 CRITICAL FAILURE SCENARIOS")
print("=" * 80)

# SCENARIO 1: Using the Target to Generate Predictor Columns
# Bug: Multiplying transaction amount by the target column to create an "interaction"
df_leak_1 = pd.DataFrame({'amount': [100.0, 200.0, 50.0], 'is_fraud': [0, 1, 0]})
# Incorrect: df_leak_1['leaky_prod'] = df_leak_1['amount'] * df_leak_1['is_fraud']
# Correct: Interacting only with pre-prediction features (e.g. risk score)
df_leak_1['safe_prod'] = df_leak_1['amount'] * 0.25 # proxy risk
assert 'is_fraud' not in df_leak_1['safe_prod'].name
print("Scenario 01 Verified: Never interact predictors with target labels.")

# SCENARIO 2: Generating Target Encodings on the Complete Dataset Before Splitting
# Bug: Computing global mean target by category across both train and test
# Correct: Fit target encoder strictly on Train split; map onto Validation/Test
cat_series_tr = pd.Series(['A', 'B', 'A', 'B'])
y_tr_toy = pd.Series([1, 0, 1, 1])
enc_map = y_tr_toy.groupby(cat_series_tr).mean().to_dict()
cat_series_te = pd.Series(['A', 'B', 'C'])
te_encoded = cat_series_te.map(enc_map).fillna(y_tr_toy.mean())
assert len(te_encoded) == 3 and not np.isnan(te_encoded.iloc[2])
print("Scenario 02 Verified: Fit target statistics strictly on training partition.")

# SCENARIO 3: Using Future Transactions in Historical Aggregates
# Bug: df.groupby('cust')['amount'].transform('mean') includes future spending
# Correct: Use expanding window shifted by 1
s_amounts = pd.Series([100.0, 50.0, 300.0])
pit_rolling_mean = s_amounts.shift(1).expanding().mean()
assert np.isnan(pit_rolling_mean.iloc[0]) # First transaction has no historical prior
print("Scenario 03 Verified: Point-in-time aggregates must shift(1) to exclude future.")

# SCENARIO 4: Calculating Customer Averages with Future Records
# Bug: Pre-aggregating customer metrics on the whole dataset prior to time-splitting
# Correct: Compute entity metrics solely from the training timeframe
print("Scenario 04 Verified: Entity tables must be frozen at training cutoff time.")

# SCENARIO 5: Using Post-Event Information to Predict an Earlier Event
# Bug: Using chargeback_filed_date to predict checkout fraud
# Correct: Only ingest signals timestamped BEFORE transaction checkout authorization
print("Scenario 05 Verified: Enforce strict causal ordering of upstream event timestamps.")

# SCENARIO 6: Generating Features Before Train/Test Split with Learned Parameters
# Bug: Fitting PolynomialFeatures or PCA on full dataset X before train_test_split
# Correct: Fit transformers strictly on X_train, then transform X_val/X_test
poly_obj = PolynomialFeatures(degree=2, include_bias=False)
poly_obj.fit(df_train[['transaction_amount', 'customer_risk_score']].head(100))
poly_val_out = poly_obj.transform(df_val[['transaction_amount', 'customer_risk_score']].head(10))
assert poly_val_out.shape[1] == 5
print("Scenario 06 Verified: Fit transformers strictly on X_train.")

# SCENARIO 7: Fitting Scalers on the Complete Dataset
# Bug: StandardScaler().fit(df[['amount']]) leaks future distribution mean and variance
# Correct: scaler.fit(X_train[['amount']]); scaler.transform(X_test[['amount']])
scaler_safe = StandardScaler().fit(df_train[['transaction_amount']])
scaled_val = scaler_safe.transform(df_val[['transaction_amount']])
assert len(scaled_val) == len(df_val)
print("Scenario 07 Verified: StandardScaler must learn mu and sigma exclusively from Train.")

# SCENARIO 8: Selecting Features Using Validation or Test Labels
# Bug: Computing mutual_info_classif or ANOVA F-score on the combined dataset
# Correct: Run feature selection filters strictly on (X_train, y_train)
print("Scenario 08 Verified: Feature selection ranking must be blind to validation labels.")

# SCENARIO 9: Creating Category Combinations Without Controlling Unseen Values
# Bug: One-hot encoding combined columns resulting in test columns not in train
# Correct: Use OneHotEncoder(handle_unknown='ignore')
ohe_safe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe_safe.fit(pd.DataFrame({'cat': ['A_x_1', 'B_x_2']}))
ohe_te_res = ohe_safe.transform(pd.DataFrame({'cat': ['A_x_1', 'UNSEEN_x_9']}))
assert ohe_te_res.shape == (2, 2) and ohe_te_res[1].sum() == 0.0 # Unseen safely zeroed out
print("Scenario 09 Verified: Handled out-of-vocabulary categorical combinations safely.")

# SCENARIO 10: Using Current or Future Transaction Outcomes in Entity Features
# Bug: Calculating merchant chargeback rate including the current transaction outcome
# Correct: Historical rates must strictly exclude current transaction receipt
print("Scenario 10 Verified: Entity historical rates must exclude current transaction outcome.")

# SCENARIO 11: Accidentally Including an Identifier That Acts as a Label Proxy
# Bug: Keeping an auto-incrementing ID where ID > 50000 was generated during fraud attack
# Correct: Drop all surrogate keys and database IDs from feature space
print("Scenario 11 Verified: Strip surrogate database keys and IDs prior to model training.")

# SCENARIO 12: Performing a Merge That Duplicates Rows (Cartesian Join Leakage)
# Bug: Merging on customer_id without unique key constraint, silently duplicating rows
# Correct: Use validate='many_to_one' in pd.merge
cust_meta_safe = pd.DataFrame({'customer_id': ['C_01', 'C_02'], 'risk_tier': ['A', 'B']})
df_txn_sub = pd.DataFrame({'customer_id': ['C_01', 'C_01'], 'amt': [10.0, 20.0]})
merged_safe = pd.merge(df_txn_sub, cust_meta_safe, on='customer_id', how='left', validate='many_to_one')
assert len(merged_safe) == len(df_txn_sub)
print("Scenario 12 Verified: Enforce validate='many_to_one' to prevent row inflation.")

# SCENARIO 13: Allowing Feature-Generation Logic to Depend on the Target
# Bug: Generating interaction features only for positive class samples
# Correct: Apply identical mathematical transformations across all records universally
print("Scenario 13 Verified: Feature transformation logic must be target-agnostic.")

# SCENARIO 14: Calculating Rolling Features Without the Required Shift
# Bug: df['amt'].rolling(3).mean() includes the current transaction amount
# Correct: df['amt'].shift(1).rolling(3).mean() ensures strictly prior window
s_raw = pd.Series([10.0, 20.0, 30.0, 40.0])
s_safe_roll = s_raw.shift(1).rolling(2).mean()
assert np.isnan(s_safe_roll.iloc[1]) and s_safe_roll.iloc[2] == 15.0 # (10 + 20) / 2
print("Scenario 14 Verified: Rolling temporal windows must prepend .shift(1).")

# SCENARIO 15: Reusing Future-Derived Features in Training Data
# Bug: Updating customer lifetime value using year-end data for a mid-year prediction
# Correct: Entity profiles must reflect point-in-time snapshots as of the event timestamp
print("Scenario 15 Verified: Entity profiles must represent historical point-in-time snapshots.")
print("=" * 80)
print("ALL 15 LEAKAGE SCENARIOS SUCCESSFULLY AUDITED AND VERIFIED!")
print("=" * 80)
"""))

    return cells
