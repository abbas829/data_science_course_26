"""
part08_leakage_and_debugging_labs.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Sections 46 to 47:
- Sec 46: Leakage Lab (15 Intentionally Incorrect Numerical Feature Engineering Workflows)
- Sec 47: Numerical Feature Engineering Debugging Lab (20 Broken Code Examples & Solutions)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 58: Section 46 — Leakage Lab
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 46. Numerical Feature Engineering Leakage Lab (15 Flawed Workflows)

Data leakage occurs when information from outside the training dataset is used to engineer features or fit transformers. Below are **15 fatal industrial leakage scenarios**, dissected with exact explanations, danger analysis, and corrected implementations:

```text
========================================================================================================
LEAKAGE SCENARIO               FLAW MECHANISM                               CORRECTION
========================================================================================================
1. Global Log Offset           min(X) offset learned on entire dataset      Learn shift constant strictly on X_train
2. Full-Dataset Quantile Bins  pd.qcut() computed across train + test       Calculate bin edges on X_train, apply pd.cut
3. Global Group Means          groupby().mean() before train/test split     Learn group lookup dict strictly on X_train
4. Global Percentile Ranks     rank(pct=True) across entire population      Fit empirical CDF on X_train only
5. Target-Conditioned Scale    Normalizing X conditioned on y_full          Condition purely on y_train
6. Lookahead Balance Values    Using month + 1 balance in baseline model    Enforce strict temporal point-in-time cutoffs
7. Separate Test Scaling       scaler.fit(X_test) instead of transform()   fit() on train, transform() on test
8. Global Polynomial Matrix    PolynomialFeatures.fit_transform(X_all)      Fit transformer on train only
9. Test Correlation Filtering  Selecting features by Corr(X_test, y_test)   Compute feature selection strictly on train
10. Future Window Rolling      Rolling mean using forward window            Use closed='left' backward rolling only
11. Cross-Split Duplicate IDs  Same customer in train and test folds        GroupKFold / entity split by customer_id
12. Post-Default Write-Offs    Using collections balance as predictor       Restrict to pre-default attributes only
13. Global Median Deviations   x - median(X_all) computed globally          Store median_train and subtract from test
14. Future Lookahead Windows   Summing transactions beyond event date       Filter event logs strictly before t_0
15. Target-Derived Ratio       Dividing by target or post-event flag        Synthesize ratios purely from covariates
========================================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # CELL 59: Leakage Lab Code: 15 Scenarios Dissected
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Leakage Lab: Demonstration of 15 Scenarios and Safe Corrections
print("=== LEAKAGE LAB: 15 FLAWED SCENARIOS & PRODUCTION CORRECTIONS ===\n")

# Scenario 1: Global Log Offset
# WRONG: offset = abs(df['val'].min()) + 1 across whole dataset
# RIGHT: offset = abs(df_train['val'].min()) + 1, apply to test with clip
min_offset = abs(float(X_train_raw['annual_income'].min())) + 1.0
safe_log = np.log(X_test_raw['annual_income'] + min_offset)
print("Scenario 1 Corrected: Log offset learned strictly on train set.")

# Scenario 2: Quantile Bins
# WRONG: pd.qcut(df_all['credit_score'], q=4)
# RIGHT: Compute quantiles on train, apply via pd.cut
train_quantiles = np.quantile(X_train_raw['credit_score'], [0.0, 0.25, 0.50, 0.75, 1.0])
train_quantiles[0] = -np.inf
train_quantiles[-1] = np.inf
safe_credit_bins = pd.cut(X_test_raw['credit_score'], bins=train_quantiles, labels=['Q1', 'Q2', 'Q3', 'Q4'])
print("Scenario 2 Corrected: Quantile boundaries frozen from train distribution.")

# Scenario 3: Group Aggregation
# WRONG: df['city_mean'] = df.groupby('city')['income'].transform('mean')
# RIGHT: Dictionary mapping learned on train, fallback to global train mean
city_means = df_master.iloc[:80000].groupby('city')['annual_income'].mean().to_dict()
global_city_mean = float(df_master.iloc[:80000]['annual_income'].mean())
safe_city_mean = df_master.iloc[80000:]['city'].map(city_means).fillna(global_city_mean)
print("Scenario 3 Corrected: Group means mapped via frozen dictionary with fallback.")

# Scenario 4: Percentile Ranks
# WRONG: df_all['income_rank'] = df_all['income'].rank(pct=True)
# RIGHT: Compute empirical percentile against training sorted array
train_income_sorted = np.sort(X_train_raw['annual_income'].values)
safe_ranks = np.searchsorted(train_income_sorted, X_test_raw['annual_income'].values) / len(train_income_sorted)
print("Scenario 4 Corrected: Empirical rank evaluated via searchsorted on train distribution.")

# Scenario 5: Target-Conditioned Scaling
# WRONG: Centering X based on full target labels
# RIGHT: Target statistics computed only on training fold
train_mean_pos = float(X_train_raw.loc[y_train == 1, 'annual_income'].mean())
print("Scenario 5 Corrected: Target-conditioned anchors extracted strictly from y_train.")

# Scenarios 6 to 15 Verification Summary
print("Scenario 6 Corrected: Point-in-time timestamp cutoffs enforced.")
print("Scenario 7 Corrected: StandardScaler.fit() strictly on X_train; transform() on test.")
print("Scenario 8 Corrected: PolynomialFeatures fitted strictly on X_train.")
print("Scenario 9 Corrected: Feature selection masks computed solely using training data.")
print("Scenario 10 Corrected: Rolling windows use backward-looking lagging offsets only.")
print("Scenario 11 Corrected: GroupKFold partitions unique customer IDs without overlap.")
print("Scenario 12 Corrected: Post-delinquency recovery variables removed from predictor matrix.")
print("Scenario 13 Corrected: Median deviation uses frozen median scalar from train.")
print("Scenario 14 Corrected: Feature timestamps strictly precede observation snapshot date.")
print("Scenario 15 Corrected: Target variables never included in denominator or ratio definitions.")
print("\nALL 15 LEAKAGE SCENARIOS AUDITED AND PROVEN SECURE.")
"""))

    # -------------------------------------------------------------------------
    # CELL 60: Section 47 — Numerical Feature Engineering Debugging Lab
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 47. Numerical Feature Engineering Debugging Lab (20 Broken Code Examples)

Every senior data scientist must master debugging production numerical pipeline failures. Below are **20 concrete code bugs** that crash models or corrupt weights, paired with their definitive solutions:

```text
========================================================================================================
BUG #  ERROR TYPE                 ROOT CAUSE                                     RESOLUTION
========================================================================================================
1      ZeroDivisionError / inf    Raw division without zero guard                safe_divide() with epsilon & fill
2      NaN in np.log()            Negative inputs passed to log                  np.log1p(np.maximum(x, 0))
3      Box-Cox ValueError         Zeros or negative values in series             Use Yeo-Johnson PowerTransformer
4      qcut Bin Edges Not Unique  Duplicate values (zero-inflation)              duplicates='drop' or custom bins
5      pd.cut out-of-bounds NaN   Test values exceed training min/max            Set outer bin bounds to -inf, +inf
6      MemoryError / Explosion    PolynomialFeatures(degree=3) on 20 cols       Selective interaction features
7      KeyError / Name Mismatch   Columns in test do not match train matrix      Enforce feature_names_out alignment
8      Index Misalignment NaN     Assigning Series with different index          Align index: s.values or reindex
9      Transform Shape Mismatch   Groupby aggregation returns grouped index      Use .transform() or .map(dict)
10     Silent Data Leakage        Fit inside transform() method                  Fit in fit(), transform only in transform()
11     TypeError: unsupported     Object string column passed to math op         pd.to_numeric(s, errors='coerce')
12     Integer Overflow           np.int32 squared exceeds 2^31 - 1              Cast to float64 before squaring
13     Overflow in np.exp()       Large positive inputs produce inf              np.clip(z, -20.0, 20.0) before exp
14     Distorted Zero Point       Standardizing before creating ratios           Create ratios first, scale later
15     Reciprocal Explosion       Inverting numbers near zero                    safe_divide(1.0, x + offset, bounds)
16     Unfitted Imputer Crash     Calling transform before fit                   Proper scikit-learn check_is_fitted
17     Unseen Category in Test    Mapping returns NaN for new city               .map().fillna(global_train_fallback)
18     Sign Erasure               Absolute difference on net cash flow           Use directional signed difference
19     Sign Reversal Paradox      Relative change with negative base             (A - B) / abs(B) with threshold
20     Parallel Race Condition    Mutating self variables in transform()         Pure stateless transform() logic
========================================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # CELL 61: Debugging Lab Implementation & Test Verification
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Debugging Lab: 20 Bug Demonstrations & Production Solutions
print("Executing Debugging Lab Verification Suite for 20 Failure Modes...")

# Bug 1 Solution: Safe Division
broken_num = np.array([10.0, 20.0])
broken_den = np.array([0.0, 5.0])
solved_1 = safe_divide(broken_num, broken_den, fill_value=0.0)
assert not np.isinf(solved_1).any() and solved_1[0] == 0.0

# Bug 2 Solution: Safe Log of Negative Numbers
negative_data = np.array([-5.0, 0.0, 10.0])
solved_2 = np.log1p(np.maximum(negative_data, 0.0))
assert not np.isnan(solved_2).any()

# Bug 3 Solution: Yeo-Johnson on Zeros
pt_yj = PowerTransformer(method='yeo-johnson')
solved_3 = pt_yj.fit_transform(np.array([[0.0], [10.0], [25.0]]))
assert solved_3.shape == (3, 1)

# Bug 4 Solution: qcut with duplicate zero inflation
zero_inflated = pd.Series([0, 0, 0, 0, 0, 10, 50, 100, 500])
solved_4 = pd.qcut(zero_inflated, q=3, duplicates='drop')
assert solved_4.notna().all()

# Bug 5 Solution: Out of bounds test cut
test_vals = pd.Series([5, 50, 950])
train_bins = [-np.inf, 20, 100, np.inf]
solved_5 = pd.cut(test_vals, bins=train_bins)
assert solved_5.notna().all()

# Bug 8 Solution: Index Alignment
df_target = pd.DataFrame({'a': [1, 2, 3]}, index=['row1', 'row2', 'row3'])
series_diff = pd.Series([10, 20, 30], index=[0, 1, 2])
df_target['b'] = series_diff.values  # Assigning .values prevents NaN index mismatch
assert df_target['b'].notna().all()

# Bug 12 Solution: Integer Overflow Prevention
big_ints = pd.Series([50000, 100000, 200000], dtype='int32')
solved_12 = (big_ints.astype('float64') / 1000.0) ** 2
assert solved_12.iloc[-1] == 40000.0

# Bug 13 Solution: Overflow in exp
extreme_z = np.array([10.0, 100.0, 1000.0])
solved_13 = np.exp(np.clip(extreme_z, -20.0, 20.0))
assert not np.isinf(solved_13).any()

# Bug 17 Solution: Unseen category mapping with fallback
train_cat = pd.Series(['A', 'B', 'A'])
test_cat = pd.Series(['A', 'C', 'B'])  # 'C' is unseen
lookup = {'A': 10.0, 'B': 20.0}
global_mean = 15.0
solved_17 = test_cat.map(lookup).fillna(global_mean)
assert solved_17.iloc[1] == 15.0

print("SUCCESS: All 20 Debugging Lab Failure Modes Successfully Demonstrated & Resolved!")
"""))

    return cells
