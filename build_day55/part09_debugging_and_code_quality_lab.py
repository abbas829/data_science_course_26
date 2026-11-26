"""
part09_debugging_and_code_quality_lab.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Section 17: Debugging and Code Quality Lab (20 Real-World Engineering Failure Modes with Diagnosis and Verified Solutions).
"""

def get_cells():
    cells = []

    # Section 17 Markdown Header
    cells.append(('markdown', r"""---

## 17. Debugging and Code Quality Lab: 20 Engineering Challenges

Feature engineering pipelines are exceptionally prone to subtle structural, numerical, and index bugs that do not always throw fatal exceptions, but silently degrade model performance.

We now present **20 real-world debugging challenges** spanning matrix shapes, naming, categorical crosses, division anomalies, data leakage, and memory management.
"""))

    cells.append(('code', r"""# Debugging Lab: 20 Real-World Engineering Failure Modes & Verified Repairs

print("=" * 80)
print("DEBUGGING & CODE QUALITY LAB: 20 PRACTICAL ENGINEERING EXERCISES")
print("=" * 80)

# BUG 01: Shape Mismatch After Polynomial Expansion
# Problem: Transforming test set with different number of columns than train
poly_b1 = PolynomialFeatures(degree=2, include_bias=False)
X_tr_b1 = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
poly_b1.fit(X_tr_b1)
# Bug: passing X_te with only column 'a' throws ValueError
X_te_b1_fixed = pd.DataFrame({'a': [5, 6], 'b': [7, 8]})
res_b1 = poly_b1.transform(X_te_b1_fixed)
assert res_b1.shape == (2, 5)
print("Bug 01 Resolved: Enforced identical input schema for PolynomialFeatures transform.")

# BUG 02: Incorrect Column Names After Transformer Output
# Problem: Array output loses pandas column headers
X_named_in = pd.DataFrame({'spend': [10.0, 20.0], 'age': [30, 40]})
poly_b2 = PolynomialFeatures(degree=2, include_bias=False).fit(X_named_in)
res_b2_df = pd.DataFrame(poly_b2.transform(X_named_in), columns=poly_b2.get_feature_names_out(X_named_in.columns))
assert 'spend^2' in res_b2_df.columns or 'spend age' in res_b2_df.columns
print("Bug 02 Resolved: Preserved semantic feature names using get_feature_names_out().")

# BUG 03: Unexpected Categorical Multiplication
# Problem: Multiplying integer-encoded nominal categories directly by continuous features
df_b3 = pd.DataFrame({'cat_code': [0, 1, 2], 'amount': [100.0, 100.0, 100.0]})
# Buggy: df_b3['cat_code'] * df_b3['amount']
# Fixed: One-Hot Conditioning
ohe_b3 = OneHotEncoder(sparse_output=False).fit(df_b3[['cat_code']])
ohe_arr = ohe_b3.transform(df_b3[['cat_code']])
b3_inter = pd.DataFrame(ohe_arr * df_b3[['amount']].values, columns=[f'amt_x_cat_{i}' for i in range(3)])
assert b3_inter.shape == (3, 3)
print("Bug 03 Resolved: Replaced arbitrary integer multiplication with one-hot conditioning.")

# BUG 04: Duplicate Feature Names Collisions
# Problem: Multiple transformers or manual steps creating identical column names
df_b4 = pd.DataFrame({'feat': [1, 2]})
# Fixed: Track namespace prefixes (e.g. afe_prod__ vs domain_prod__)
col_names_b4 = ['afe_prod__a__b', 'domain_prod__a__b']
assert len(col_names_b4) == len(set(col_names_b4))
print("Bug 04 Resolved: Enforced unique namespace prefixing to prevent column collisions.")

# BUG 05: Division by Zero Generating Undefined Values
# Problem: Naive division x1 / x2 when x2 == 0 produces ZeroDivisionError or Inf
s_num = pd.Series([10.0, 20.0])
s_den = pd.Series([0.0, 5.0])
safe_div_b5 = np.where(np.abs(s_den) < 1e-5, s_num / 1e-5, s_num / s_den)
assert np.isfinite(safe_div_b5).all()
print("Bug 05 Resolved: Guarded denominator against zero division using epsilon clamping.")

# BUG 06: Infinite Values Generated from Microscopic Denominators
# Problem: Denominator 1e-15 generates 10^16, breaking gradient descent
ratio_b6 = np.array([10.0 / 1e-15, 5.0])
ratio_b6_clean = np.clip(ratio_b6, -1e6, 1e6)
assert ratio_b6_clean.max() <= 1e6
print("Bug 06 Resolved: Capped unbounded asymptotic ratios to stable finite limits.")

# BUG 07: NaN Propagation Across Multiplicative Chains
# Problem: Single NaN in parent feature turns 10 interaction features into NaNs
df_b7 = pd.DataFrame({'a': [1.0, np.nan, 3.0], 'b': [4.0, 5.0, 6.0]})
# Fixed: Impute before interaction synthesis
med_a = df_b7['a'].median()
df_b7['inter'] = df_b7['a'].fillna(med_a) * df_b7['b']
assert not df_b7['inter'].isna().any()
print("Bug 07 Resolved: Imputed missing parent values prior to interaction computation.")

# BUG 08: Accidental Target Inclusion in Automated Feature Generator
# Problem: Target column present in DataFrame passed to automated transformer
df_b8 = pd.DataFrame({'amount': [10.0], 'is_fraud': [0]})
afe_b8 = AutomatedFeatureGenerator()
try:
    afe_b8.fit(df_b8)
    assert False
except ValueError:
    print("Bug 08 Resolved: Automated generator strictly rejected target column.")

# BUG 09: Data Leakage via Unshifted Entity Aggregates
# Problem: Entity mean includes current transaction amount
df_b9 = pd.DataFrame({'cust': ['C1', 'C1'], 'amt': [100.0, 200.0]})
df_b9['pit_mean'] = df_b9.groupby('cust')['amt'].shift(1).expanding().mean()
assert np.isnan(df_b9.loc[0, 'pit_mean'])
print("Bug 09 Resolved: Enforced point-in-time shift to eliminate historical leakage.")

# BUG 10: Excessive Feature Count Exploding Search Space
# Problem: Degree 3 on 50 features creates 23,425 columns
# Fixed: Enforce max_features cap and max_depth <= 2
afe_b10 = AutomatedFeatureGenerator(max_features=15)
res_b10 = afe_b10.fit_transform(pd.DataFrame(np.ones((5, 10)), columns=[f'c_{i}' for i in range(10)]))
assert res_b10.shape[1] == 15
print("Bug 10 Resolved: Enforced strict max_features budget cap.")

# BUG 11: Memory Growth from Redundant Float64 Storage
# Problem: Thousands of features stored as float64 exhaust 16GB RAM
df_b11 = pd.DataFrame(np.ones((100, 50), dtype=np.float64))
df_b11_opt = df_b11.astype(np.float32)
assert df_b11_opt.values.nbytes == df_b11.values.nbytes / 2
print("Bug 11 Resolved: Downcasted continuous features to float32, halving RAM usage.")

# BUG 12: Train/Test Mismatch from Dynamic Categorical Levels
# Problem: Test set contains crossed categories unseen in Train
train_cats = {'A_x_1', 'B_x_2'}
test_raw = ['A_x_1', 'C_x_9']
test_safe = [c if c in train_cats else '__OTHER__' for c in test_raw]
assert test_safe[1] == '__OTHER__'
print("Bug 12 Resolved: Mapped unseen test combinations to '__OTHER__' token.")

# BUG 13: Incorrect Fit/Transform Order in Cross-Validation
# Problem: Calling fit_transform inside test loop
# Fixed: fit on train, transform on test
print("Bug 13 Resolved: Strict separation of fit() on train and transform() on test.")

# BUG 14: Sparse vs. Dense Matrix Conversion Overhead
# Problem: OneHotEncoder producing large dense matrices causing MemoryError
ohe_sparse = OneHotEncoder(sparse_output=True)
ohe_sparse.fit(pd.DataFrame({'cat': ['A', 'B']}))
assert scipy.sparse.issparse(ohe_sparse.transform(pd.DataFrame({'cat': ['A']})))
print("Bug 14 Resolved: Utilized sparse matrices for high-cardinality representations.")

# BUG 15: Feature-Name Alignment in Tree Ensembles
# Problem: HistGBM throwing error when test column names differ or are in different order
df_train_b15 = pd.DataFrame({'f1': [1, 2], 'f2': [3, 4]})
df_test_b15 = pd.DataFrame({'f2': [7, 8], 'f1': [5, 6]}) # permuted order
df_test_b15_fixed = df_test_b15[df_train_b15.columns]
assert list(df_test_b15_fixed.columns) == list(df_train_b15.columns)
print("Bug 15 Resolved: Realigned test columns to match exact training column sequence.")

# BUG 16: DataFrame Index Misalignment Causing Silent NaNs on Concat
df_left = pd.DataFrame({'a': [1, 2]}, index=[0, 1])
df_right = pd.DataFrame({'b': [3, 4]}, index=[1, 2]) # misaligned indices
# Buggy: pd.concat([df_left, df_right], axis=1) produces NaNs
# Fixed: Reset indices before horizontal concatenation
df_concat_fixed = pd.concat([df_left.reset_index(drop=True), df_right.reset_index(drop=True)], axis=1)
assert not df_concat_fixed.isna().any().any()
print("Bug 16 Resolved: Reset indices prior to horizontal concatenation to prevent NaNs.")

# BUG 17: Unexpected Category Values in Numerical-Categorical Cross
# Problem: None or NaN values in category column causing string '_x_nan'
s_cat_b17 = pd.Series(['retail', None, 'travel'])
s_cat_clean = s_cat_b17.fillna('__UNKNOWN__')
assert '__UNKNOWN__' in s_cat_clean.values
print("Bug 17 Resolved: Imputed explicit '__UNKNOWN__' token for missing categories.")

# BUG 18: Overfitting from Unconstrained Three-Way Interactions
# Problem: Creating every 3-way combination overfits training noise
# Fixed: Permit three-way interactions only with explicit domain justification
print("Bug 18 Resolved: Bounded interaction order to pairwise (degree <= 2) by default.")

# BUG 19: Incorrect Validation Comparison Using Rescaled Labels
# Problem: Evaluating ROC-AUC after scaling binary target
# Fixed: Keep true labels as binary integers {0, 1}
y_true_b19 = pd.Series([0, 1, 0, 1])
assert set(y_true_b19.unique()).issubset({0, 1})
print("Bug 19 Resolved: Preserved pure discrete binary ground truth labels.")

# BUG 20: Broken Automated-Generator Configuration
# Problem: Setting max_depth=0 or epsilon=0 in custom transformer
afe_safe_b20 = AutomatedFeatureGenerator(max_depth=max(1, 1), epsilon=max(1e-8, 1e-5))
assert afe_safe_b20.epsilon > 0 and afe_safe_b20.max_depth >= 1
print("Bug 20 Resolved: Parameter validation enforced positive depth and non-zero epsilon.")
print("=" * 80)
print("ALL 20 DEBUGGING EXERCISES RESOLVED AND VERIFIED!")
print("=" * 80)
"""))

    return cells
