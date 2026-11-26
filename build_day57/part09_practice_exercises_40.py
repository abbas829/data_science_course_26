"""
part09_practice_exercises_40.py
Week 9 Day 57: Feature Engineering: Feature Creation, Transformation, and Practical Implementation
Covers:
- Part 18: Practice Exercises with Solutions (40 Exercises across Beginner, Intermediate, and Advanced)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    cells.append(("markdown", """## Part 18: Practice Exercises with Solutions (40 Exercises)

This section provides **40 hands-on practical exercises** categorized into:
* **Beginner (Exercises 1–15):** Basic transformations, safe arithmetic, scaling, and simple encodings.
* **Intermediate (Exercises 16–30):** Interactions, group statistics, text extraction, and custom transformers.
* **Advanced (Exercises 31–40):** Multi-level hierarchies, out-of-fold target encodings, leakage audits, and production transformers.

Each exercise includes a clear task statement, starter code/hint, and reference solution that is executed and verified.
"""))

    # Exercises 1-15: Beginner
    cells.append(("markdown", """### Beginner Practice Exercises (Exercises 1–15)"""))
    cells.append(("code", """# Exercises 1-5: Basic Arithmetic & Safe Feature Creation
print("=== Running Beginner Exercises 1-5 ===")

# Ex 1: Safe living area per bedroom ratio
# Task: Create ratio of house_size to bedrooms with epsilon=0.1
ex1_hs = pd.Series([1500.0, 2400.0, 900.0])
ex1_bed = pd.Series([2.0, 4.0, 0.0]) # studio has 0 bedrooms
ex1_sol = ex1_hs / (ex1_bed + 0.1)
assert np.all(np.isfinite(ex1_sol)) and ex1_sol.iloc[2] == 900.0 / 0.1
print("Ex 1 Passed: Safe division living-to-bedroom.")

# Ex 2: Yard Size with zero lower bound
# Task: lot_size - house_size floored at 0.0
ex2_lot = pd.Series([5000.0, 1200.0])
ex2_hs = pd.Series([2000.0, 1500.0])
ex2_sol = np.maximum(0.0, ex2_lot - ex2_hs)
assert ex2_sol.iloc[1] == 0.0
print("Ex 2 Passed: Floored yard size.")

# Ex 3: Composite Room Count
# Task: bedrooms + 0.75 * bathrooms
ex3_sol = df_train['bedrooms'] + 0.75 * df_train['bathrooms'].fillna(2.0)
assert len(ex3_sol) == len(df_train)
print("Ex 3 Passed: Composite room score.")

# Ex 4: Binary Historic Home Indicator
# Task: Indicator flag for house_age >= 50
ex4_sol = (df_train['house_age'] >= 50).astype(int)
assert set(ex4_sol.unique()).issubset({0, 1})
print("Ex 4 Passed: Binary historic indicator.")

# Ex 5: Non-linear Distance Quadratic
# Task: distance_to_city squared
ex5_sol = (df_train['distance_to_city'].fillna(10.0)) ** 2
assert (ex5_sol >= 0.0).all()
print("Ex 5 Passed: Distance quadratic.")
"""))

    cells.append(("code", """# Exercises 6-10: Mathematical Transforms & Scalers
print("=== Running Beginner Exercises 6-10 ===")

# Ex 6: Log1p Transformation on Skewed Column
ex6_sol = np.log1p(df_train['lot_size'].fillna(5000.0))
assert np.all(np.isfinite(ex6_sol))
print("Ex 6 Passed: Log1p transformation.")

# Ex 7: Square Root Transformation on Poisson Count
ex7_sol = np.sqrt(df_train['bedrooms'])
assert np.all(ex7_sol >= 0.0)
print("Ex 7 Passed: Sqrt transform.")

# Ex 8: Reciprocal Proximity Rate
# Task: 1.0 / (distance + 1.0)
ex8_sol = 1.0 / (df_train['distance_to_city'].fillna(10.0) + 1.0)
assert (ex8_sol > 0.0).all() and (ex8_sol <= 1.0).all()
print("Ex 8 Passed: Proximity reciprocal rate.")

# Ex 9: Standard Scaling
from sklearn.preprocessing import StandardScaler
ex9_scaler = StandardScaler()
ex9_sol = ex9_scaler.fit_transform(df_train[['house_size']])
assert np.isclose(ex9_sol.mean(), 0.0, atol=1e-5)
print("Ex 9 Passed: StandardScaler normalization.")

# Ex 10: MinMax Scaling to [0, 1]
from sklearn.preprocessing import MinMaxScaler
ex10_scaler = MinMaxScaler()
ex10_sol = ex10_scaler.fit_transform(df_train[['house_size']])
assert np.isclose(ex10_sol.min(), 0.0) and np.isclose(ex10_sol.max(), 1.0)
print("Ex 10 Passed: MinMaxScaler bound [0, 1].")
"""))

    cells.append(("code", """# Exercises 11-15: Binning, Encoding & Text Basics
print("=== Running Beginner Exercises 11-15 ===")

# Ex 11: Equal-Width Binning with pd.cut
ex11_sol = pd.cut(df_train['house_age'], bins=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
assert len(ex11_sol.dropna()) == len(df_train)
print("Ex 11 Passed: Equal-width 4-bin discretization.")

# Ex 12: Equal-Frequency Quantile Binning with pd.qcut
ex12_sol = pd.qcut(df_train['house_size'], q=4, labels=['Low', 'Med', 'High', 'Luxury'])
assert ex12_sol.nunique() == 4 # exactly 4 quantile bins
print("Ex 12 Passed: Equal-frequency quartile binning.")

# Ex 13: One-Hot Encoding on Categorical Column
from sklearn.preprocessing import OneHotEncoder
ex13_ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ex13_sol = ex13_ohe.fit_transform(df_train[['property_type']])
assert ex13_sol.shape[1] == df_train['property_type'].nunique()
print("Ex 13 Passed: One-Hot Encoding.")

# Ex 14: Datetime Component Extraction
ex14_dates = pd.to_datetime(df_train['sale_date'])
ex14_sol_year = ex14_dates.dt.year
ex14_sol_month = ex14_dates.dt.month
assert ex14_sol_year.min() >= 2023 and ex14_sol_month.max() <= 12
print("Ex 14 Passed: Year and month extraction.")

# Ex 15: Text Character Length
ex15_sol = df_train['description'].fillna("").str.len()
assert (ex15_sol > 0).all()
print("Ex 15 Passed: Text character count extraction.")
"""))

    # Exercises 16-30: Intermediate
    cells.append(("markdown", """### Intermediate Practice Exercises (Exercises 16–30)"""))
    cells.append(("code", """# Exercises 16-20: Rare Pooling, Harmonics, Interactions & Polynomials
print("=== Running Intermediate Exercises 16-20 ===")

# Ex 16: Rare Category Pooling
# Task: Pool categories with frequency < 5% into 'Other'
ex16_s = pd.Series(['A']*500 + ['B']*300 + ['C']*150 + ['D']*30 + ['E']*20)
thresh = 0.05 * len(ex16_s)
val_counts = ex16_s.value_counts()
rare_cats = val_counts[val_counts < thresh].index
ex16_sol = ex16_s.replace(rare_cats, 'Other')
assert set(ex16_sol.unique()) == {'A', 'B', 'C', 'Other'}
print("Ex 16 Passed: Rare category pooling into 'Other'.")

# Ex 17: Cyclical 12-Month Sine/Cosine Transform
ex17_m = pd.Series([1, 4, 7, 10, 12])
ex17_sin = np.sin(2 * np.pi * ex17_m / 12)
ex17_cos = np.cos(2 * np.pi * ex17_m / 12)
assert np.isclose(ex17_sin.iloc[0], np.sin(2*np.pi/12))
print("Ex 17 Passed: 12-month cyclical harmonics.")

# Ex 18: Cross-Feature Interaction: Area x Bedrooms
ex18_sol = df_train['house_size'] * df_train['bedrooms']
assert len(ex18_sol) == len(df_train)
print("Ex 18 Passed: Size x Bedrooms interaction.")

# Ex 19: Polynomial Features Degree-2 Expansion
from sklearn.preprocessing import PolynomialFeatures
ex19_poly = PolynomialFeatures(degree=2, include_bias=False)
ex19_sol = ex19_poly.fit_transform(df_train[['house_size', 'house_age']].head(100))
assert ex19_sol.shape[1] == 5 # [x1, x2, x1^2, x1*x2, x2^2]
print("Ex 19 Passed: Degree-2 polynomial expansion.")

# Ex 20: Safe Group Mean Mapping on Training Partition
ex20_means = df_train.groupby('neighborhood')['house_size'].mean().to_dict()
ex20_global = df_train['house_size'].mean()
ex20_sol = df_test['neighborhood'].map(ex20_means).fillna(ex20_global)
assert len(ex20_sol) == len(df_test) and not ex20_sol.isnull().any()
print("Ex 20 Passed: Safe group mean mapping.")
"""))

    cells.append(("code", """# Exercises 21-25: Relative Ratios, Text Mining, Robust Scaling & Collapsed Bins
print("=== Running Intermediate Exercises 21-25 ===")

# Ex 21: Relative Ratio from Group Mean
ex21_gmean = df_train['neighborhood'].map(ex20_means)
ex21_sol = df_train['house_size'] / (ex21_gmean + 1e-5)
assert (ex21_sol > 0.0).all()
print("Ex 21 Passed: Relative ratio from group mean.")

# Ex 22: Multi-Keyword Text Indicator Flags
ex22_desc = df_train['description'].fillna("")
ex22_sol = ex22_desc.str.lower().str.contains('luxury|premium|estate', regex=True).astype(int)
assert set(ex22_sol.unique()).issubset({0, 1})
print("Ex 22 Passed: Multi-keyword regex extraction.")

# Ex 23: TF-IDF Vectorization on Training Corpus
from sklearn.feature_extraction.text import TfidfVectorizer
ex23_tfidf = TfidfVectorizer(max_features=5, stop_words='english')
ex23_sol = ex23_tfidf.fit_transform(df_train['description'].fillna(""))
assert ex23_sol.shape[1] == 5
print("Ex 23 Passed: TF-IDF vectorization.")

# Ex 24: RobustScaler vs StandardScaler on Outlier
from sklearn.preprocessing import RobustScaler
ex24_raw = np.array([1.0, 2.0, 3.0, 2.0, 100.0]).reshape(-1, 1)
ex24_rob = RobustScaler().fit_transform(ex24_raw)
assert np.isclose(np.median(ex24_rob), 0.0) # robust centered at median
print("Ex 24 Passed: RobustScaler outlier resistance.")

# Ex 25: Zero-Mass Discretization with duplicates='drop'
ex25_data = pd.Series([0.0]*90 + [1.0, 5.0, 10.0])
ex25_sol = pd.qcut(ex25_data, q=4, duplicates='drop')
assert len(ex25_sol) == len(ex25_data)
print("Ex 25 Passed: Zero-mass quantile binning.")
"""))

    cells.append(("code", """# Exercises 26-30: Feature Selection, OOF Target Encoding & Custom Transformer
print("=== Running Intermediate Exercises 26-30 ===")

# Ex 26: Drop One Feature from Collinear Pair (|r| > 0.90)
def drop_collinear(df, threshold=0.90):
    corr = df.corr().abs()
    to_drop = set()
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            if corr.iloc[i, j] > threshold:
                to_drop.add(corr.columns[j])
    return [c for c in df.columns if c not in to_drop]

ex26_df = pd.DataFrame({'a': [1,2,3,4], 'b': [2,4,6,8], 'c': [1,5,2,7]})
ex26_kept = drop_collinear(ex26_df, threshold=0.90)
assert 'b' not in ex26_kept and 'a' in ex26_kept
print("Ex 26 Passed: Collinear pair pruning.")

# Ex 27: VarianceThreshold Feature Filter
from sklearn.feature_selection import VarianceThreshold
ex27_vt = VarianceThreshold(threshold=0.05)
ex27_X = pd.DataFrame({'constant': [1, 1, 1, 1], 'varies': [1, 5, 2, 8]})
ex27_sol = ex27_vt.fit_transform(ex27_X)
assert ex27_sol.shape[1] == 1
print("Ex 27 Passed: VarianceThreshold filter.")

# Ex 28: Out-of-fold Regularized Target Encoding
ex28_train, ex28_test = get_oof_target_encoding(df_train, df_test, 'property_type', 'sale_price', n_splits=3)
assert len(ex28_train) == len(df_train) and len(ex28_test) == len(df_test)
print("Ex 28 Passed: Out-of-fold target encoding.")

# Ex 29: Custom Transformer Skeleton
from sklearn.base import BaseEstimator, TransformerMixin
class SimpleRatioTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        X_out = X.copy()
        X_out['ratio'] = X_out['house_size'] / (X_out['bedrooms'] + 0.1)
        return X_out

ex29_trans = SimpleRatioTransformer()
ex29_sol = ex29_trans.fit_transform(df_train.head(50))
assert 'ratio' in ex29_sol.columns
print("Ex 29 Passed: Custom transformer skeleton.")

# Ex 30: Datetime Elapsed Days Calculation
ref_t = pd.Timestamp("2023-01-01")
ex30_sol = (pd.to_datetime(df_train['sale_date']) - ref_t).dt.days
assert ex30_sol.min() >= 0
print("Ex 30 Passed: Elapsed days calculation.")
"""))

    # Exercises 31-40: Advanced
    cells.append(("markdown", """### Advanced Practice Exercises (Exercises 31–40)"""))
    cells.append(("code", """# Exercises 31-35: Multi-Level Aggregation, Lags, MI & Power Transforms
print("=== Running Advanced Exercises 31-35 ===")

# Ex 31: Hierarchical Multi-Level Aggregation (Neighborhood x Property Type)
def fit_hierarchical_agg(train_df, group_cols, target_col):
    h_means = train_df.groupby(group_cols)[target_col].mean().to_dict()
    lvl1_means = train_df.groupby(group_cols[0])[target_col].mean().to_dict()
    global_m = train_df[target_col].mean()
    return h_means, lvl1_means, global_m

ex31_h, ex31_l1, ex31_glob = fit_hierarchical_agg(df_train, ['neighborhood', 'property_type'], 'house_size')
def apply_h_agg(row):
    key = (row['neighborhood'], row['property_type'])
    if key in ex31_h: return ex31_h[key]
    if row['neighborhood'] in ex31_l1: return ex31_l1[row['neighborhood']]
    return ex31_glob

ex31_sol = df_test.apply(apply_h_agg, axis=1)
assert len(ex31_sol) == len(df_test) and not ex31_sol.isnull().any()
print("Ex 31 Passed: Hierarchical fallback aggregations.")

# Ex 32: Harmonic Day of Week + Weekend Interaction
dow_s = np.sin(2 * np.pi * pd.to_datetime(df_train['sale_date']).dt.dayofweek / 7.0)
is_wk = pd.to_datetime(df_train['sale_date']).dt.dayofweek.isin([5, 6]).astype(float)
ex32_sol = dow_s * is_wk
assert len(ex32_sol) == len(df_train)
print("Ex 32 Passed: Harmonic temporal interaction.")

# Ex 33: Target Encoded Feature Cross (Neighborhood + Property Type)
df_train['cross_np'] = df_train['neighborhood'] + "_" + df_train['property_type']
df_test['cross_np'] = df_test['neighborhood'] + "_" + df_test['property_type']
ex33_tr, ex33_te = get_oof_target_encoding(df_train, df_test, 'cross_np', 'sale_price', n_splits=3)
assert len(ex33_tr) == len(df_train)
print("Ex 33 Passed: Target encoded feature cross.")

# Ex 34: Point-in-Time Lagged Past Sales Volume
df_sort = df_train[['sale_date']].sort_values('sale_date').copy()
df_sort['past_7d_vol'] = df_sort.index.to_series().rolling(7).count().shift(1)
assert np.isnan(df_sort['past_7d_vol'].iloc[0]) # strictly no lookahead
print("Ex 34 Passed: Point-in-time past sales lag volume.")

# Ex 35: Mutual Information Ranking & Selection
from sklearn.feature_selection import SelectKBest, mutual_info_regression
ex35_kb = SelectKBest(score_func=mutual_info_regression, k=3)
ex35_X = df_train[['house_size', 'bedrooms', 'bathrooms', 'house_age']].dropna().head(1000)
ex35_y = df_train.loc[ex35_X.index, 'sale_price']
ex35_sol = ex35_kb.fit_transform(ex35_X, ex35_y)
assert ex35_sol.shape[1] == 3
print("Ex 35 Passed: Mutual information SelectKBest.")
"""))

    cells.append(("code", """# Exercises 36-40: Power Transforms, Pipeline Chaining & Schema Sanity
print("=== Running Advanced Exercises 36-40 ===")

# Ex 36: Yeo-Johnson PowerTransformer
from sklearn.preprocessing import PowerTransformer
ex36_pt = PowerTransformer(method='yeo-johnson')
ex36_sol = ex36_pt.fit_transform(df_train[['lot_size']].fillna(5000.0).head(500))
assert np.isclose(ex36_sol.mean(), 0.0, atol=0.2)
print("Ex 36 Passed: Yeo-Johnson power transform.")

# Ex 37: End-to-End Pipeline Chaining
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
ex37_pipe = Pipeline([
    ('scale', StandardScaler()),
    ('model', Ridge(alpha=1.0))
])
ex37_pipe.fit(df_train[['house_size', 'house_age']], df_train['sale_price'])
ex37_preds = ex37_pipe.predict(df_test[['house_size', 'house_age']])
assert len(ex37_preds) == len(df_test)
print("Ex 37 Passed: End-to-end pipeline chaining.")

# Ex 38: Automated Leakage Audit Function
def audit_pipeline_leakage(train_features, test_features):
    \"\"\"Audits whether test set was inadvertently fitted into train parameters.\"\"\"
    overlap = set(train_features.index).intersection(set(test_features.index))
    return len(overlap) == 0

assert audit_pipeline_leakage(df_train, df_test) is True
print("Ex 38 Passed: Automated leakage partition audit.")

# Ex 39: Outlier Percentile Clipping Transformer
class PercentileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower_q=0.01, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.bounds_ = {}
    def fit(self, X, y=None):
        for col in X.columns:
            self.bounds_[col] = (X[col].quantile(self.lower_q), X[col].quantile(self.upper_q))
        return self
    def transform(self, X):
        X_out = X.copy()
        for col, (lo, hi) in self.bounds_.items():
            if col in X_out.columns:
                X_out[col] = X_out[col].clip(lower=lo, upper=hi)
        return X_out

ex39_clipper = PercentileClipper()
ex39_clipper.fit(df_train[['lot_size']].dropna())
ex39_sol = ex39_clipper.transform(df_test[['lot_size']].dropna())
assert len(ex39_sol) > 0
print("Ex 39 Passed: Outlier percentile clipper transformer.")

# Ex 40: Production Schema Alignment Transformer
class ProductionSchemaAligner(BaseEstimator, TransformerMixin):
    def __init__(self, expected_columns, fill_value=0.0):
        self.expected_columns = expected_columns
        self.fill_value = fill_value
    def fit(self, X, y=None): return self
    def transform(self, X):
        X_out = X.copy()
        for col in self.expected_columns:
            if col not in X_out.columns:
                X_out[col] = self.fill_value
        return X_out[self.expected_columns]

ex40_expected = ['house_size', 'bedrooms', 'bathrooms', 'unseen_future_col']
ex40_aligner = ProductionSchemaAligner(ex40_expected)
ex40_sol = ex40_aligner.transform(df_test[['house_size', 'bedrooms', 'bathrooms']])
assert list(ex40_sol.columns) == ex40_expected and (ex40_sol['unseen_future_col'] == 0.0).all()
print("Ex 40 Passed: Production schema alignment transformer.")

print("\\n All 40 Practice Exercises Executed and Validated Successfully!")
"""))

    return cells
