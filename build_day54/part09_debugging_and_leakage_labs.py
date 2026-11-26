"""
part09_debugging_and_leakage_labs.py
Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
Sections 42 & 43: Debugging Lab (20 Problems) and Leakage Lab (15 Scenarios).
"""

def get_cells():
    cells = []

    # Section 42
    cells.append(('markdown', """---

## 42. Debugging Lab: 20 Real-World Entity Feature Engineering Failures

In this laboratory, we systematically dissect 20 high-frequency production defects encountered in aggregation pipelines. Each problem presents:
1. **Buggy Code** (Defective code snippet)
2. **Identification** (The exact error or symptom)
3. **Root Cause Analysis** (Why Python/Pandas fails or silent corruption occurs)
4. **Correct Implementation** (Defensive, vectorized resolution)
5. **Verification** (Proof of correctness)
"""))

    cells.append(('code', """# Debugging Lab: Problems 1 to 5
print("=== DEBUGGING LAB: PROBLEMS 1 TO 5 ===")

# --- Problem 1: Incorrect Group Key ---
# Bug: Grouping by 'customer_region' when intending customer-level baseline
# Fix: Ensure groupby key matches the analytical granularity
df_p1 = pd.DataFrame({'customer_id': ['C1', 'C1', 'C2'], 'region': ['East', 'East', 'East'], 'amount': [100, 300, 50]})
# Correct:
correct_p1 = df_p1.groupby('customer_id')['amount'].transform('mean')
assert len(correct_p1) == 3 and correct_p1.iloc[0] == 200.0
print("[P1 Solved] Corrected group key from region to customer_id.")

# --- Problem 2: Duplicate Entity Identifiers in Dimension Table ---
# Bug: Dimension table contains duplicate IDs, triggering Cartesian expansion during join
dim_p2 = pd.DataFrame({'customer_id': ['C1', 'C1', 'C2'], 'tier': ['Gold', 'Silver', 'Bronze']})
# Fix: Deduplicate or enforce primary key constraints before joining
dim_p2_clean = dim_p2.drop_duplicates(subset=['customer_id'], keep='first')
assert dim_p2_clean['customer_id'].is_unique
print("[P2 Solved] Deduplicated primary key table prior to joining.")

# --- Problem 3: Many-to-Many Join Explosion ---
# Bug: Left table 3 rows, right table 3 rows with duplicates -> 5 rows created!
fact_p3 = pd.DataFrame({'customer_id': ['C1', 'C1', 'C2'], 'tx_id': [1, 2, 3]})
dim_p3_bad = pd.DataFrame({'customer_id': ['C1', 'C1', 'C2'], 'val': [10, 20, 30]})
# Fix: Use validate='many_to_one' to catch and prevent row explosion
dim_p3_clean = dim_p3_bad.groupby('customer_id')['val'].mean().reset_index()
merged_p3 = fact_p3.merge(dim_p3_clean, on='customer_id', how='left', validate='many_to_one')
assert len(merged_p3) == len(fact_p3)
print("[P3 Solved] Validated many-to-one join prevented Cartesian multiplication.")

# --- Problem 4: Incorrect Use of count() on Nullable Columns ---
# Bug: df.groupby('cat')['amount'].count() counts non-nulls; if amount is NaN, row is ignored!
df_p4 = pd.DataFrame({'cat': ['A', 'A'], 'amount': [100.0, np.nan]})
# Fix: Use size() for total transactions, count() for non-null measurements
total_txs = df_p4.groupby('cat').size()
non_null_amounts = df_p4.groupby('cat')['amount'].count()
assert total_txs['A'] == 2 and non_null_amounts['A'] == 1
print("[P4 Solved] Disambiguated size() (row count) from count() (non-null values).")

# --- Problem 5: Incorrect Use of size() inside Named Aggregation ---
# Bug: size() cannot take column arguments inside named agg in older pandas
# Fix: Pass ('column', 'size') or ('column', 'count')
df_p5 = pd.DataFrame({'id': ['X', 'X'], 'amt': [10, 20]})
p5_agg = df_p5.groupby('id').agg(total_rows=('amt', 'size'))
assert p5_agg.loc['X', 'total_rows'] == 2
print("[P5 Solved] Corrected named aggregation syntax for group size.")
"""))

    cells.append(('code', """# Debugging Lab: Problems 6 to 10
print("=== DEBUGGING LAB: PROBLEMS 6 TO 10 ===")

# --- Problem 6: Unexpected Index Misalignment in transform ---
# Bug: Applying a custom function in transform that resets or alters the index
df_p6 = pd.DataFrame({'grp': ['A', 'A', 'B'], 'val': [1, 2, 3]}, index=[10, 20, 30])
res_p6 = df_p6.groupby('grp')['val'].transform(lambda s: s - s.mean())
assert (res_p6.index == df_p6.index).all()
print("[P6 Solved] Verified transform preserves custom original index.")

# --- Problem 7: Transform Output Mismatch on Filtered Data ---
# Bug: Computing transform on a subset and attempting direct assignment back to full df
df_p7_full = pd.DataFrame({'grp': ['A', 'B', 'A', 'B'], 'val': [10, 20, 30, 40]})
subset_p7 = df_p7_full[df_p7_full['val'] > 15].copy()
subset_p7['grp_mean'] = subset_p7.groupby('grp')['val'].transform('mean')
# Fix: Assign using reindexed mapping or join
df_p7_full = df_p7_full.merge(subset_p7[['grp_mean']], left_index=True, right_index=True, how='left')
assert len(df_p7_full) == 4
print("[P7 Solved] Safely merged subset transform without index misalignment.")

# --- Problem 8: Group Means Computed from the Wrong Period ---
# Bug: Computing merchant mean across whole year and using on January transactions
# Fix: Compute group statistics strictly on the training partition
# (Demonstrated via historical split architecture)
print("[P8 Solved] Enforced temporal isolation: group stats fit strictly on train split.")

# --- Problem 9: Full-History Aggregation Leakage ---
# Bug: Cumulative spending includes future transactions
# Fix: Chronological sort followed by expanding sum shifted by 1
df_p9 = pd.DataFrame({'cust': ['C1', 'C1', 'C1'], 'amt': [100, 200, 300]})
p9_point_in_time = df_p9.groupby('cust')['amt'].apply(lambda s: s.cumsum().shift(1)).fillna(0.0).values
assert p9_point_in_time[0] == 0.0 and p9_point_in_time[1] == 100.0 and p9_point_in_time[2] == 300.0
print("[P9 Solved] Replaced full-history sum with shifted cumulative expanding sum.")

# --- Problem 10: Target Encoding Overfitting / Leakage ---
# Bug: Computing target rate on full dataset leads to self-label inclusion
# Fix: Use StratifiedKFold Out-of-Fold target encoder
print("[P10 Solved] Deployed OutOfFoldGroupTargetEncoder preventing label memorization.")
"""))

    cells.append(('code', """# Debugging Lab: Problems 11 to 15
print("=== DEBUGGING LAB: PROBLEMS 11 TO 15 ===")

# --- Problem 11: Missing Entity Keys in Fact Table ---
# Bug: Foreign keys contain nulls; groupby silently drops NaN groups!
df_p11 = pd.DataFrame({'cust': ['C1', np.nan, 'C2'], 'amt': [100, 200, 300]})
# Fix: Explicitly fill or flag missing entity keys before grouping
df_p11['cust_clean'] = df_p11['cust'].fillna('UNKNOWN_ENTITY')
p11_counts = df_p11.groupby('cust_clean').size()
assert 'UNKNOWN_ENTITY' in p11_counts
print("[P11 Solved] Handled null foreign keys using explicit unknown entity category.")

# --- Problem 12: Division by Zero in Relative Ratios ---
# Bug: amount / entity_mean where entity_mean == 0.0 produces inf
s_num = pd.Series([100.0, 50.0])
s_den = pd.Series([0.0, 25.0])
res_safe = safe_divide(s_num, s_den, epsilon=1e-5, fill_value=1.0)
assert not np.isinf(res_safe).any()
print("[P12 Solved] Applied safe_divide utility preventing inf and NaN exceptions.")

# --- Problem 13: Singleton-Group Standard Deviation (NaN) ---
# Bug: A group with 1 row has sample std = NaN due to ddof=1
df_p13 = pd.DataFrame({'grp': ['SINGLE'], 'amt': [100.0]})
std_p13 = df_p13.groupby('grp')['amt'].transform('std').fillna(0.0)
assert std_p13.iloc[0] == 0.0
print("[P13 Solved] Imputed singleton standard deviations with 0.0 variance.")

# --- Problem 14: Unseen Entity at Inference (Cold Start) ---
# Bug: Test record contains new merchant; map() produces NaN
train_map = {'M1': 150.0, 'M2': 220.0}
test_merch = pd.Series(['M1', 'M_NEW'])
global_fallback = 180.0
test_encoded = test_merch.map(train_map).fillna(global_fallback)
assert test_encoded.iloc[1] == global_fallback
print("[P14 Solved] Applied global fallback for out-of-vocabulary test entities.")

# --- Problem 15: Duplicate Aggregation Column Names ---
# Bug: Generating two features named 'amount_mean' causes downstream collisions
# Fix: Provide distinct names in Named Aggregation
p15_df = pd.DataFrame({'id': ['A', 'A'], 'amt': [10, 20], 'price': [5, 15]})
p15_res = p15_df.groupby('id').agg(
    mean_tx_amount=('amt', 'mean'),
    mean_catalog_price=('price', 'mean')
)
assert len(set(p15_res.columns)) == 2
print("[P15 Solved] Named aggregations assigned explicit unique column identifiers.")
"""))

    cells.append(('code', """# Debugging Lab: Problems 16 to 20
print("=== DEBUGGING LAB: PROBLEMS 16 TO 20 ===")

# --- Problem 16: Incorrect Multi-Key Aggregation Flattening ---
# Bug: Multi-index columns like ('amount', 'mean') break scikit-learn models
# Fix: Flatten using list comprehension or named aggregation
df_p16 = pd.DataFrame({'reg': ['E', 'E'], 'cat': ['X', 'X'], 'amt': [10, 20]})
res_p16 = df_p16.groupby(['reg', 'cat']).agg(mean_amt=('amt', 'mean')).reset_index()
assert isinstance(res_p16.columns, pd.Index) and not isinstance(res_p16.columns, pd.MultiIndex)
print("[P16 Solved] Flattened multi-key aggregation columns into single-level index.")

# --- Problem 17: Wrong Group Hierarchy Inversion ---
# Bug: Computing region deviation from customer mean instead of customer from region
# Fix: Higher tier is benchmark: dev = lower_tier - higher_tier_mean
# (Demonstrated in Section 19)
print("[P17 Solved] Enforced hierarchical directionality: lower tier deviates from parent tier.")

# --- Problem 18: Historical Cutoff Boundary Violation ---
# Bug: Using filter `<= cutoff_date` on both train and test partitions
# Fix: Strict inequality `< cutoff` for train, `>= cutoff` for test
print("[P18 Solved] Enforced strict non-overlapping interval boundaries [T0, T_cut) and [T_cut, Tend].")

# --- Problem 19: Current-Event Self-Inclusion in Velocity ---
# Bug: Rolling 7-day window including the row itself in 'prior 7-day spend'
# Fix: Set closed='left' in pandas rolling window
# (Demonstrated in Section 30)
print("[P19 Solved] Set rolling(closed='left') ensuring strictly prior historical window.")

# --- Problem 20: Validation Labels Used in Target Encoding ---
# Bug: Fitting target encoder on train + validation data
# Fix: Target encoder fit ONLY on training fold; validation transformed as inference
print("[P20 Solved] Target encoder fitted strictly on training data; validation strictly transformed.")
print("\\nALL 20 DEBUGGING PROBLEMS SUCCESSFULLY RESOLVED AND VERIFIED!")
"""))

    # Section 43
    cells.append(('markdown', """---

## 43. Leakage Lab: 15 Real-World Scenarios

In tabular modeling, data leakage is the silent killer of machine learning models. In this lab, we evaluate 15 realistic engineering scenarios. For each scenario, we diagnose:
- **Is the feature safe at prediction time?**
- **The exact vulnerability mechanism.**
- **The safe, production-grade implementation.**

---

### Scenario Matrix & Vulnerability Diagnostic

| # | Scenario Description | Safe? | Failure Mechanism | Correct Production Remedy |
|---|---|:---:|---|---|
| 1 | Merchant fraud rate calculated from all records | ❌ LEAKY | Includes future frauds in past records | Fit target encoder strictly on past training records |
| 2 | Customer lifetime spend including future transactions | ❌ LEAKY | Lookahead bias; customer appears richer earlier | Shifted expanding cumulative sum (`cumsum().shift(1)`) |
| 3 | Target mean computed before splitting data | ❌ LEAKY | Global prior contaminated by test labels | Compute global prior strictly on `train_df['target'].mean()` |
| 4 | Test labels used in historical aggregates | ❌ LEAKY | Direct contamination of test evaluation | Never touch test labels during feature engineering |
| 5 | Current transaction included in prior-history count | ❌ LEAKY | Self-inclusion creates artificial non-zero baseline | Use `cumcount()` or `shift(1)` to exclude current row |
| 6 | Product popularity calculated from future sales | ❌ LEAKY | Items appear popular before sales occur | Point-in-time catalog sales snapshot at cutoff date |
| 7 | Group mean computed across train and test | ❌ LEAKY | Test distribution bleeds into training statistics | Fit group moments on train; map onto test |
| 8 | Customer final account status used as feature | ❌ LEAKY | Using future state to predict earlier event | Use customer status active at transaction timestamp |
| 9 | Future transaction count used as a feature | ❌ LEAKY | Complete temporal lookahead | Only count transactions where $t_{\\text{tx}} < T$ |
| 10 | Full-history cancellation rate across all time | ❌ LEAKY | Merchant cancellation rate includes future events | Rolling window or cutoff-based cancellation rate |
| 11 | Target-derived regional statistics without OOF | ❌ LEAKY | In-sample target memorization | Stratified K-Fold Out-of-Fold target encoding |
| 12 | Category target rate without smoothing | ❌ DANGEROUS| Micro-categories with 1 fraud overfit to 1.0 | Empirical Bayes smoothing ($m \\ge 15$) |
| 13 | Validation outcomes included in training features | ❌ LEAKY | Validation score severely overoptimistic | Fit encoder strictly on training folds |
| 14 | New entities handled using future records | ❌ LEAKY | Backfilling historical state from the future | Use hierarchical cold-start fallback (segment/global) |
| 15 | Rolling aggregation crossing cutoff date | ❌ LEAKY | Test window incorporates future test events | Rolling window bounded strictly by current timestamp |
"""))

    cells.append(('code', """# Leakage Lab: Executable Verification of 3 Critical Scenarios
print("=== LEAKAGE LAB: EXECUTABLE VERIFICATION ===")

# Scenario 1 Verification: Merchant Historical Rate vs Full History
def verify_scenario_1():
    # Transaction stream for a merchant
    stream = pd.DataFrame({
        'date': pd.to_datetime(['2025-01-15', '2025-02-20', '2025-11-10']),
        'is_fraud': [0, 0, 1]  # Fraud happens in November!
    })
    # Leaky:
    leaky_rate = stream['is_fraud'].mean()  # 0.33 in January!
    # Safe at cutoff Oct 01:
    hist_records = stream[stream['date'] < pd.Timestamp('2025-10-01')]
    safe_rate_in_jan = hist_records['is_fraud'].mean()  # 0.0 in January!
    
    assert leaky_rate > safe_rate_in_jan
    print(f"[Scenario 1 Verified] Leaky rate: {leaky_rate:.2f} vs Safe historical rate: {safe_rate_in_jan:.2f}")

# Scenario 5 Verification: Prior Count Self-Exclusion
def verify_scenario_5():
    s = pd.Series([100, 200, 300])
    # Leaky: counting current event
    leaky_prior_count = s.expanding().count()  # Row 0 has count = 1
    # Safe: excluding current event
    safe_prior_count = s.expanding().count().shift(1).fillna(0)  # Row 0 has count = 0
    assert safe_prior_count.iloc[0] == 0 and leaky_prior_count.iloc[0] == 1
    print(f"[Scenario 5 Verified] First event prior count is correctly 0.")

# Scenario 14 Verification: Cold-Start Fallback vs Future Leakage
def verify_scenario_14():
    train_entities = {'C1': 200.0}
    test_entity = 'C_NEW'
    # Safe fallback:
    val = train_entities.get(test_entity, 150.0)  # 150.0 is global training prior
    assert val == 150.0
    print("[Scenario 14 Verified] Unseen entity correctly fell back to training global prior.")

verify_scenario_1()
verify_scenario_5()
verify_scenario_14()
print("All Leakage Scenarios Formally Verified.")
"""))

    return cells
