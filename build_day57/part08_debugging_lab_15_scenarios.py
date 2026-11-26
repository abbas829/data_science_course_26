"""
part08_debugging_lab_15_scenarios.py
Week 9 Day 57: Feature Engineering: Feature Creation, Transformation, and Practical Implementation
Covers:
- Part 17: Practical Debugging Lab (15 Realistic Scenarios with Buggy Code, Explanation, Corrected Code, and Assertions)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    cells.append(("markdown", """## Part 17: Practical Debugging Lab (15 Scenarios)

In production feature engineering, subtle bugs often execute without throwing Python exceptions while silently destroying model performance, causing severe data leakage, or crashing real-time inference pipelines.

This debugging lab examines **15 realistic scenarios**, explaining the mathematical and engineering root cause, providing the corrected code, and proving the fix with unit assertions.
"""))

    # Scenarios 1 to 5
    cells.append(("markdown", """### Debugging Scenarios 1–5: Mathematical Transforms, Division, & Leakage"""))
    cells.append(("code", """# Scenario 1: Log Transformation of Non-Positive / Zero Values
# BUGGY CODE:
# s = pd.Series([100.0, 0.0, -5.0, 50.0])
# res = np.log(s)  # np.log(0) -> -inf; np.log(-5) -> NaN!

# ROOT CAUSE:
# The natural logarithm ln(x) is only defined for x > 0. Values of 0 evaluate to -inf,
# and negative numbers evaluate to NaN, silently corrupting downstream estimators.

# CORRECTED CODE:
s = pd.Series([100.0, 0.0, -5.0, 50.0])
res_corrected = np.log1p(np.maximum(0.0, s))

# VERIFICATION ASSERTION:
assert np.all(np.isfinite(res_corrected)), "Scenario 1 Failed: Non-finite values detected!"
assert res_corrected.iloc[1] == 0.0, "Scenario 1 Failed: log1p(0) must equal 0.0!"
print(" Scenario 1 Resolved: Zero-safe log1p with non-negative lower bound.")
"""))

    cells.append(("code", """# Scenario 2: Unsafe Division in Ratio Feature Creation
# BUGGY CODE:
# house_size = pd.Series([2000.0, 1500.0, 3000.0])
# bedrooms = pd.Series([3.0, 0.0, np.nan])  # Studio apartments have 0 bedrooms!
# ratio = house_size / bedrooms  # Division by zero produces inf; nan produces nan!

# ROOT CAUSE:
# In real estate, studio lofts frequently have 0 bedrooms. Direct division produces
# IEEE 754 infinity (+inf), causing downstream linear models to blow up weights to infinity.

# CORRECTED CODE:
house_size = pd.Series([2000.0, 1500.0, 3000.0])
bedrooms = pd.Series([3.0, 0.0, np.nan])

ratio_corrected = house_size / (bedrooms.fillna(1.0).clip(lower=0.5))

# VERIFICATION ASSERTION:
assert np.all(np.isfinite(ratio_corrected)), "Scenario 2 Failed: Infs or NaNs found in ratio!"
assert ratio_corrected.iloc[1] == 1500.0 / 0.5, "Scenario 2 Failed: Bedroom floor not applied correctly!"
print(" Scenario 2 Resolved: Safe division with null filling and denominator clipping.")
"""))

    cells.append(("code", """# Scenario 3: Global Target Encoding Leakage
# BUGGY CODE:
# df_all = pd.concat([df_train, df_test])
# hood_means = df_all.groupby('neighborhood')['sale_price'].mean()
# df_train['hood_enc'] = df_train['neighborhood'].map(hood_means)
# df_test['hood_enc'] = df_test['neighborhood'].map(hood_means)

# ROOT CAUSE:
# Computing target means across the concatenated dataset leaks test target labels into
# the feature representation, inflating cross-validation scores and failing in production.

# CORRECTED CODE:
train_hood_means = df_train.groupby('neighborhood')['sale_price'].mean().to_dict()
global_train_mean = df_train['sale_price'].mean()

train_enc_safe = df_train['neighborhood'].map(train_hood_means).fillna(global_train_mean)
test_enc_safe = df_test['neighborhood'].map(train_hood_means).fillna(global_train_mean)

# VERIFICATION ASSERTION:
assert len(train_enc_safe) == len(df_train), "Scenario 3 Failed: Length mismatch!"
assert not df_test['sale_price'].isnull().any(), "Test prices exist for scoring only"
# Ensure test targets were NEVER used to compute train_hood_means
assert set(train_hood_means.keys()) == set(df_train['neighborhood'].unique())
print(" Scenario 3 Resolved: Target statistics fitted strictly on training partition.")
"""))

    cells.append(("code", """# Scenario 4: Text Vectorizer Vocabulary Leakage
# BUGGY CODE:
# vectorizer = TfidfVectorizer()
# X_all_tfidf = vectorizer.fit_transform(pd.concat([df_train['description'], df_test['description']]))

# ROOT CAUSE:
# Fitting vectorizer on test text leaks out-of-sample terms and alters inverse document
# frequencies (IDF weights), violating the fundamental requirement of untouched test evaluation.

# CORRECTED CODE:
vec_clean = TfidfVectorizer(max_features=15, stop_words='english')
X_tr_tfidf_clean = vec_clean.fit_transform(df_train['description'].fillna(""))
X_te_tfidf_clean = vec_clean.transform(df_test['description'].fillna(""))

# VERIFICATION ASSERTION:
assert X_tr_tfidf_clean.shape[1] == X_te_tfidf_clean.shape[1], "Scenario 4 Failed: Vocabulary dimension mismatch!"
assert len(vec_clean.vocabulary_) == 15, "Scenario 4 Failed: Vocabulary size mismatch!"
print(" Scenario 4 Resolved: Vectorizer fitted exclusively on training corpus.")
"""))

    cells.append(("code", """# Scenario 5: Unseen Categorical Levels Crashing One-Hot Encoder
# BUGGY CODE:
# ohe_buggy = OneHotEncoder(sparse_output=False) # default handle_unknown='error'!
# ohe_buggy.fit(pd.DataFrame({'city': ['New York', 'Chicago', 'Miami']}))
# ohe_buggy.transform(pd.DataFrame({'city': ['London']})) # CRASHES: ValueError!

# ROOT CAUSE:
# Production test sets often encounter novel, rare, or misspelled categories not seen
# during model training. The default behavior raises ValueError, terminating the API server.

# CORRECTED CODE:
ohe_robust = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ohe_robust.fit(pd.DataFrame({'city': ['New York', 'Chicago', 'Miami']}))
res_unseen = ohe_robust.transform(pd.DataFrame({'city': ['London']}))

# VERIFICATION ASSERTION:
assert res_unseen.shape == (1, 3), "Scenario 5 Failed: Output shape mismatch!"
assert np.all(res_unseen == 0.0), "Scenario 5 Failed: Unseen level must produce all-zero vector!"
print(" Scenario 5 Resolved: handle_unknown='ignore' outputs zero vectors for novel categories.")
"""))

    # Scenarios 6 to 10
    cells.append(("markdown", """### Debugging Scenarios 6–10: Encoding, Cyclical Time, & Pipeline Safety"""))
    cells.append(("code", """# Scenario 6: Arbitrary Integer Label Encoding on Nominal Features
# BUGGY CODE:
# df['neighborhood_code'] = df['neighborhood'].astype('category').cat.codes
# model = Ridge().fit(df[['neighborhood_code']], y)

# ROOT CAUSE:
# Assigning arbitrary integers (e.g. 0, 1, 2) to unordered nominal entities forces linear
# models to assume a single linear slope across arbitrary categories, degrading model fit.

# CORRECTED CODE:
ohe_hood = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
hood_encoded_matrix = ohe_hood.fit_transform(df_train[['neighborhood']])

# VERIFICATION ASSERTION:
assert hood_encoded_matrix.shape[1] == len(df_train['neighborhood'].unique()), "Scenario 6 Failed: Dimension mismatch!"
assert set(np.unique(hood_encoded_matrix)).issubset({0.0, 1.0}), "Scenario 6 Failed: Must be binary indicators!"
print(" Scenario 6 Resolved: Nominal categories transformed into proper orthogonal indicators.")
"""))

    cells.append(("code", """# Scenario 7: Temporal Lookahead in Rolling Aggregations
# BUGGY CODE:
# df.sort_values('sale_date', inplace=True)
# df['rolling_avg_price'] = df['sale_price'].rolling(window=30, center=True).mean() # center=True looks ahead 15 days!

# ROOT CAUSE:
# Centered rolling windows use future target prices to compute current feature values,
# creating massive future lookahead leakage that fails completely at prediction time.

# CORRECTED CODE:
df_temp_audit = df_train[['sale_date', 'sale_price']].sort_values('sale_date').copy()
# Closed on left, shifted by 1 day to strictly use PAST transactions
df_temp_audit['safe_past_avg'] = df_temp_audit['sale_price'].shift(1).rolling(window=30, min_periods=1).mean()

# VERIFICATION ASSERTION:
assert df_temp_audit['safe_past_avg'].iloc[0] is np.nan or np.isnan(df_temp_audit['safe_past_avg'].iloc[0]), "Scenario 7 Failed: Row 0 must have no lookahead!"
print(" Scenario 7 Resolved: Rolling windows shifted to enforce strict past-only causality.")
"""))

    cells.append(("code", """# Scenario 8: Calendar Boundary Distortion in Cyclical Features
# BUGGY CODE:
# df['month_dist'] = np.abs(df['month_a'] - df['month_b']) # Dec (12) vs Jan (1) gives distance 11!

# ROOT CAUSE:
# Linear numerical representations treat circular domains as open intervals, creating an
# artificial boundary discontinuity between adjacent cycles (Dec 31 and Jan 1).

# CORRECTED CODE:
def cyclical_distance_months(m1, m2):
    sin1, cos1 = np.sin(2 * np.pi * m1 / 12), np.cos(2 * np.pi * m1 / 12)
    sin2, cos2 = np.sin(2 * np.pi * m2 / 12), np.cos(2 * np.pi * m2 / 12)
    return np.sqrt((sin1 - sin2)**2 + (cos1 - cos2)**2)

dist_12_1 = cyclical_distance_months(12, 1)
dist_12_6 = cyclical_distance_months(12, 6)

# VERIFICATION ASSERTION:
assert dist_12_1 < 0.6, "Scenario 8 Failed: Dec and Jan must be close in cyclical space!"
assert dist_12_6 > 1.9, "Scenario 8 Failed: Dec and Jun must be opposite poles!"
print(" Scenario 8 Resolved: Harmonic sine/cosine transforms preserve circular geometry.")
"""))

    cells.append(("code", """# Scenario 9: Polynomial Feature Explosion on Unscaled Variables
# BUGGY CODE:
# poly = PolynomialFeatures(degree=3)
# raw_large = np.array([[3000.0, 50000.0]]) # 3000^3 = 2.7e10; 50000^3 = 1.25e14!
# poly_out = poly.fit_transform(raw_large) # Causes float overflow & ill-conditioned matrix

# ROOT CAUSE:
# Higher-order powers of raw multi-thousand values produce astronomical floating point
# magnitudes, causing numerical underflow/overflow in matrix inversion (X^T X)^(-1).

# CORRECTED CODE:
scaler_sc9 = StandardScaler()
scaled_vals = scaler_sc9.fit_transform(np.array([[1000.0, 20000.0], [3000.0, 50000.0]]))
poly_sc9 = PolynomialFeatures(degree=3, include_bias=False)
poly_safe_out = poly_sc9.fit_transform(scaled_vals)

# VERIFICATION ASSERTION:
assert np.all(np.abs(poly_safe_out) < 100.0), "Scenario 9 Failed: Magnitudes exceeded safe threshold!"
print(" Scenario 9 Resolved: Variables standardized prior to polynomial expansion.")
"""))

    cells.append(("code", """# Scenario 10: In-Place DataFrame Mutation in Custom Transformers
# BUGGY CODE:
# class BuggyTransformer(BaseEstimator, TransformerMixin):
#     def fit(self, X, y=None): return self
#     def transform(self, X):
#         X['new_feature'] = X['house_size'] * 2.0  # MUTATES CALLER'S DATAFRAME IN-PLACE!
#         return X

# ROOT CAUSE:
# Mutating the input DataFrame in-place causes side-effects across the entire notebook or
# training loop, invalidating raw inputs and corrupting cross-validation folds.

# CORRECTED CODE:
class CleanTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): 
        return self
    def transform(self, X):
        X_out = X.copy()  # Defensive copy isolates mutation
        X_out['new_feature'] = X_out['house_size'] * 2.0
        return X_out

df_raw_test = pd.DataFrame({'house_size': [1500.0, 2500.0]})
ct = CleanTransformer()
df_transformed_test = ct.transform(df_raw_test)

# VERIFICATION ASSERTION:
assert 'new_feature' not in df_raw_test.columns, "Scenario 10 Failed: Caller's DataFrame was mutated!"
assert 'new_feature' in df_transformed_test.columns, "Scenario 10 Failed: Transformed DataFrame missing feature!"
print(" Scenario 10 Resolved: Explicit defensive copy prevents in-place mutation.")
"""))

    # Scenarios 11 to 15
    cells.append(("markdown", """### Debugging Scenarios 11–15: Outliers, Multicollinearity, & Schema Drift"""))
    cells.append(("code", """# Scenario 11: Leaky Group Aggregations Across Combined Data
# BUGGY CODE:
# df_full = pd.concat([df_train, df_test])
# df_full['hood_mean_size'] = df_full.groupby('neighborhood')['house_size'].transform('mean')

# ROOT CAUSE:
# Computing group aggregations on the combined dataset allows test set sample properties
# to contaminate the mean, artificially boosting validation scores.

# CORRECTED CODE:
hood_means_train = df_train.groupby('neighborhood')['house_size'].mean().to_dict()
global_mean_train = df_train['house_size'].mean()

train_hood_size = df_train['neighborhood'].map(hood_means_train).fillna(global_mean_train)
test_hood_size = df_test['neighborhood'].map(hood_means_train).fillna(global_mean_train)

# VERIFICATION ASSERTION:
assert not test_hood_size.isnull().any(), "Scenario 11 Failed: NaNs found in test group feature!"
print(" Scenario 11 Resolved: Group statistics computed strictly on train with global prior fallback.")
"""))

    cells.append(("code", """# Scenario 12: Dummy Variable Trap in Unregularized OLS
# BUGGY CODE:
# ohe_dummy = OneHotEncoder(drop=None, sparse_output=False) # All k dummy columns retained
# lr = LinearRegression(fit_intercept=True) # Full rank failure: columns sum to constant vector 1!

# ROOT CAUSE:
# When all k dummy columns are included alongside an intercept term, the sum of dummy
# columns equals 1.0 (the intercept vector). This creates exact collinearity (rank deficiency).

# CORRECTED CODE:
# Solution A: Use drop='first' for unregularized OLS
ohe_drop_first = OneHotEncoder(drop='first', sparse_output=False)
X_ohe_drop = ohe_drop_first.fit_transform(df_train[['property_type']])

# Solution B: Retain all levels but apply Ridge (L2 penalty stabilizes singular matrix)
ridge_dummy_safe = Ridge(alpha=1.0).fit(X_tr_raw, y_train)

# VERIFICATION ASSERTION:
assert X_ohe_drop.shape[1] == len(df_train['property_type'].unique()) - 1, "Scenario 12 Failed: Drop first not applied!"
assert np.all(np.isfinite(ridge_dummy_safe.coef_)), "Scenario 12 Failed: Ridge coefficients unstable!"
print(" Scenario 12 Resolved: Handled via drop='first' or L2 regularization.")
"""))

    cells.append(("code", """# Scenario 13: Quantile Discretization Collapse on Duplicate Values
# BUGGY CODE:
# s_zeros = pd.Series([0.0]*80 + [10.0, 20.0, 30.0, 40.0])
# pd.qcut(s_zeros, q=5) # CRASHES: ValueError: Bin edges must be unique!

# ROOT CAUSE:
# When a feature contains a large mass of duplicate values (e.g. 80% zeros in rainfall or
# insurance claims), quantile bin edges collapse to identical values, throwing ValueError.

# CORRECTED CODE:
s_zeros = pd.Series([0.0]*80 + [10.0, 20.0, 30.0, 40.0])
binned_safe = pd.qcut(s_zeros, q=5, duplicates='drop')

# VERIFICATION ASSERTION:
assert len(binned_safe) == len(s_zeros), "Scenario 13 Failed: Output length mismatch!"
assert binned_safe.nunique() <= 5, "Scenario 13 Failed: Unexpected number of bins!"
print(" Scenario 13 Resolved: duplicates='drop' gracefully merges collapsed quantile edges.")
"""))

    cells.append(("code", """# Scenario 14: MinMax Scaling Distorted by Extreme Outliers
# BUGGY CODE:
# s_outlier = np.array([10.0, 12.0, 15.0, 14.0, 10000.0]).reshape(-1, 1)
# scaled = MinMaxScaler().fit_transform(s_outlier) # Normal points compressed into [0.000, 0.0005]!

# ROOT CAUSE:
# MinMaxScaler maps [min, max] linearly to [0, 1]. A single extreme outlier forces 99%
# of the regular distribution into a microscopic fraction of the feature space.

# CORRECTED CODE:
s_outlier = np.array([10.0, 12.0, 15.0, 14.0, 10000.0]).reshape(-1, 1)
scaler_robust = RobustScaler()
scaled_robust = scaler_robust.fit_transform(s_outlier)

# VERIFICATION ASSERTION:
# First four normal points should maintain healthy spread near 0
normal_spread = scaled_robust[:4].max() - scaled_robust[:4].min()
assert normal_spread > 0.5, "Scenario 14 Failed: Regular points compressed too heavily!"
print(" Scenario 14 Resolved: RobustScaler uses median and IQR, resisting extreme outliers.")
"""))

    cells.append(("code", """# Scenario 15: Schema Drift & Extraneous ID Column in Production Inference
# BUGGY CODE:
# def predict_prod(raw_payload_df):
#     return model.predict(raw_payload_df) # CRASHES if payload contains 'user_id' or 'transaction_id'!

# ROOT CAUSE:
# Production request payloads frequently include tracking headers, customer IDs, or
# timestamp metadata that were not feature columns in model training, causing shape mismatch.

# CORRECTED CODE:
class ProductionPayloadSanitizer(BaseEstimator, TransformerMixin):
    def __init__(self, expected_features):
        self.expected_features = expected_features
    def fit(self, X, y=None): 
        return self
    def transform(self, X):
        X_out = X.copy()
        # Keep only expected features; fill missing expected columns with NaN for imputer
        for col in self.expected_features:
            if col not in X_out.columns:
                X_out[col] = np.nan
        return X_out[self.expected_features]

expected_cols = ['house_size', 'bedrooms', 'bathrooms']
sanitizer = ProductionPayloadSanitizer(expected_features=expected_cols)

prod_payload = pd.DataFrame([{'request_id': 'REQ_123', 'house_size': 2200.0, 'bedrooms': 3, 'bathrooms': 2.0}])
clean_payload = sanitizer.transform(prod_payload)

# VERIFICATION ASSERTION:
assert list(clean_payload.columns) == expected_cols, "Scenario 15 Failed: Column alignment mismatch!"
assert 'request_id' not in clean_payload.columns, "Scenario 15 Failed: Extraneous ID was not removed!"
print(" Scenario 15 Resolved: Production sanitizer strips extraneous fields and aligns schema.")
"""))

    return cells
