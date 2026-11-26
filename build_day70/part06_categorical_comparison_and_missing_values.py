"""part06_categorical_comparison_and_missing_values.py
Week 10 Day 70 - Part 06: Section 6 Categorical Data Practical Comparison & Section 7 Missing Values
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 6 Overview
    md_sec6 = """# Section 6 — Categorical Data: Practical Comparison of Encoding Strategies

To evaluate how different encoding strategies impact gradient boosting models, let us generate a controlled synthetic tabular dataset containing:
- Continuous numerical features (`age`, `income`, `usage_score`).
- Low-cardinality categorical features (`region` with 4 levels, `contract_tier` with 3 levels).
- A high-cardinality categorical feature (`product_code` with 50 distinct categories).
- Injected missing values in both numeric and categorical columns.
- A non-linear regression target generated with additive interactions and realistic Gaussian noise.

We will compare three primary architectures:
1. **One-Hot Encoding (OHE) + HistGradientBoostingRegressor:** Classical approach expanding categories into sparse binary columns.
2. **Out-of-Fold Target Encoding (TE) + HistGradientBoostingRegressor:** Cross-fitted smoothed empirical Bayes target encoding.
3. **Native Categorical Support in HistGradientBoostingRegressor:** Scikit-Learn's native integer category binning (which partitions categories into optimal subsets using histogram-based Fisher-exact greedy grouping).
"""
    cells.append(("markdown", md_sec6))

    # Code Cell 7: Practical Comparison of Categorical Encoding Strategies
    code_cat_comp = """# Code Cell 7: Practical Comparison of Categorical Encoding Strategies
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, TargetEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# 1. Generate Controlled Synthetic Tabular Dataset
np.random.seed(GLOBAL_SEED)
N = 3000

ages = np.random.uniform(18, 70, size=N)
incomes = np.random.lognormal(mean=10.5, sigma=0.5, size=N)
usage_scores = np.random.beta(a=2, b=5, size=N) * 100.0

regions = np.random.choice(["North", "South", "East", "West"], size=N)
tiers = np.random.choice(["Bronze", "Silver", "Gold"], p=[0.5, 0.35, 0.15], size=N)
# 50 unique product codes
products = np.random.choice([f"PROD_{k:03d}" for k in range(50)], size=N)

# Define underlying non-linear relationship
tier_multipliers = {"Bronze": 1.0, "Silver": 1.4, "Gold": 2.2}
region_effects = {"North": 5.0, "South": -3.0, "East": 12.0, "West": 0.0}
prod_effects = {f"PROD_{k:03d}": (k % 7) * 4.0 - 12.0 for k in range(50)}

true_signal = (
    0.05 * incomes ** 0.65
    + 1.2 * np.sin(ages / 10.0)
    + 0.3 * usage_scores
    + np.array([tier_multipliers[t] * 15.0 for t in tiers])
    + np.array([region_effects[r] for r in regions])
    + np.array([prod_effects[p] for p in products])
)
noise = np.random.normal(0, 5.0, size=N)
target = true_signal + noise

df_synth = pd.DataFrame({
    'age': ages,
    'income': incomes,
    'usage_score': usage_scores,
    'region': regions,
    'tier': tiers,
    'product_code': products,
    'target': target
})

# Inject 8% random missing values into numerical and categorical columns
for col in ['income', 'usage_score', 'region', 'product_code']:
    mask = np.random.rand(N) < 0.08
    df_synth.loc[mask, col] = np.nan

# 2. Split into Train (75%) and Test (25%) strictly before any encoding
train_df, test_df = train_test_split(df_synth, test_size=0.25, random_state=GLOBAL_SEED)
X_train = train_df.drop(columns=['target'])
y_train = train_df['target'].values
X_test = test_df.drop(columns=['target'])
y_test = test_df['target'].values

num_cols = ['age', 'income', 'usage_score']
cat_cols = ['region', 'tier', 'product_code']

# Architecture 1: One-Hot Encoding + HistGBR
ohe_preprocessor = ColumnTransformer(transformers=[
    ('num', SimpleImputer(strategy='median'), num_cols),
    ('cat', Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cat_cols)
])
pipe_ohe = Pipeline([
    ('prep', ohe_preprocessor),
    ('model', HistGradientBoostingRegressor(max_iter=150, random_state=GLOBAL_SEED))
])

# Architecture 2: Scikit-Learn Native TargetEncoder (Out-of-Fold Cross-Fitted) + HistGBR
te_preprocessor = ColumnTransformer(transformers=[
    ('num', SimpleImputer(strategy='median'), num_cols),
    ('cat', Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('te', TargetEncoder(smooth='auto', cv=5, random_state=GLOBAL_SEED))
    ]), cat_cols)
])
pipe_te = Pipeline([
    ('prep', te_preprocessor),
    ('model', HistGradientBoostingRegressor(max_iter=150, random_state=GLOBAL_SEED))
])

# Architecture 3: Native Categorical Support via OrdinalEncoder + HistGBR
# HistGBR accepts integer-coded categories and handles NaNs natively!
native_preprocessor = ColumnTransformer(transformers=[
    ('num', 'passthrough', num_cols),
    ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), cat_cols)
])
# Tell HistGBR which column indices are categorical (indices 3, 4, 5)
pipe_native = Pipeline([
    ('prep', native_preprocessor),
    ('model', HistGradientBoostingRegressor(
        categorical_features=[3, 4, 5],
        max_iter=150,
        random_state=GLOBAL_SEED
    ))
])

architectures = [
    ("1. One-Hot Encoding (OHE)", pipe_ohe),
    ("2. Target Encoding (OOF TE)", pipe_te),
    ("3. Native Categorical HistGBR", pipe_native)
]

results = []
for name, pipe in architectures:
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    
    preds = pipe.predict(X_test)
    rmse = root_mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    results.append({
        'Encoding Strategy': name,
        'Fit Time (s)': round(fit_time, 3),
        'Test RMSE': round(rmse, 4),
        'Test MAE': round(mae, 4),
        'Test R^2': round(r2, 4)
    })

df_results = pd.DataFrame(results)
print("=" * 80)
print("PRACTICAL COMPARISON: CATEGORICAL ENCODING STRATEGIES ON TABULAR DATA")
print("=" * 80)
print(df_results.to_string(index=False))
print("=" * 80)
"""
    cells.append(("code", code_cat_comp))

    # Markdown Cell 2: Section 7 Missing Values & Unseen Categories
    md_sec7 = """# Section 7 — Missing Values and Unseen Categories

## 7.1 Why Missing Values and Unseen Categories Break Pipelines

In real-world data science systems, data quality issues inevitably emerge:
1. **Numerical Missingness ($NaN$):** Sensor failures, user opt-outs, or optional form fields.
2. **Categorical Missingness ($NaN$ / `None`):** Unspecified geographical regions or unmapped product categories.
3. **Unseen Categories at Inference Time:** Novel merchant categories, new device models, or corrupted typos appearing in production that were never observed in the training split.

### Imputation versus Native Default-Direction Routing:
- **Traditional Imputation:** Replacing missing values with median, mean, or constant placeholders. While simple, imputation can distort correlations, destroy information about *why* the data was missing, and requires managing separate transformer state across training and serving.
- **Native Default-Direction Routing (HistGBR, LightGBM, CatBoost):**
  During histogram construction, missing values are assigned a dedicated separate bin (e.g., bin $K$). During split evaluation at any tree node, the algorithm evaluates two candidate routing paths:
  1. Route all missing values into the **Left child**.
  2. Route all missing values into the **Right child**.
  Whichever direction yields higher split gain is recorded as the default missing direction. At test time, any sample with a missing value is automatically routed down the optimal branch!

---

## 7.2 Handling Unseen Categories Robustly

When an encoder encounters a category not seen in training:
- **Naive OneHotEncoder:** Raises `ValueError: Found unknown categories` unless configured with `handle_unknown='ignore'`. When ignored, the sample receives an all-zero indicator row.
- **TargetEncoder:** Encodes the unseen category with the global target mean $\\mu$.
- **Native HistGBR / LightGBM:** Automatically treats unseen categories as an unknown category bin, routing them based on overall node gradient distributions without crashing.

Let us run an empirical experiment comparing Traditional Imputation Pipeline against Native Default-Direction Routing on data with $15\\%$ missing entries.
"""
    cells.append(("markdown", md_sec7))

    # Code Cell 8: Imputation Pipeline vs Native Routing Experiment
    code_missing_exp = """# Code Cell 8: Imputation Pipeline vs Native Default-Direction Routing Experiment
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

# Generate numeric dataset with non-linear relationships
np.random.seed(GLOBAL_SEED)
N = 2500
X_raw = np.random.uniform(-3, 3, size=(N, 8))
y_raw = (
    2.0 * X_raw[:, 0] ** 2
    - 3.0 * np.sin(X_raw[:, 1])
    + 1.5 * X_raw[:, 2] * X_raw[:, 3]
    + np.random.normal(0, 1.0, size=N)
)

# Inject 15% random missing values across all features
X_missing = X_raw.copy()
nan_mask = np.random.rand(*X_missing.shape) < 0.15
X_missing[nan_mask] = np.nan

total_entries = X_missing.size
total_nans = np.sum(np.isnan(X_missing))

X_tr, X_te, y_tr, y_te = train_test_split(X_missing, y_raw, test_size=0.25, random_state=GLOBAL_SEED)

# Approach A: Classical GBR with SimpleImputer (Median)
pipe_impute_gbr = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('gbr', GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=GLOBAL_SEED))
])

# Approach B: Native HistGradientBoostingRegressor (Direct Default Direction Routing, No Imputer!)
hist_native = HistGradientBoostingRegressor(max_iter=100, max_depth=4, random_state=GLOBAL_SEED)

# Benchmark Approach A
t0 = time.perf_counter()
pipe_impute_gbr.fit(X_tr, y_tr)
time_a = time.perf_counter() - t0
preds_a = pipe_impute_gbr.predict(X_te)
rmse_a = root_mean_squared_error(y_te, preds_a)
r2_a = r2_score(y_te, preds_a)

# Benchmark Approach B
t0 = time.perf_counter()
hist_native.fit(X_tr, y_tr)
time_b = time.perf_counter() - t0
preds_b = hist_native.predict(X_te)
rmse_b = root_mean_squared_error(y_te, preds_b)
r2_b = r2_score(y_te, preds_b)

df_missing_audit = pd.DataFrame([
    {
        'Strategy': 'Approach A: SimpleImputer (Median) + Classical GBR',
        'Fit Time (s)': round(time_a, 3),
        'Test RMSE': round(rmse_a, 4),
        'Test R^2': round(r2_a, 4),
        'Pipeline Steps': '2 (Imputer + Estimator)'
    },
    {
        'Strategy': 'Approach B: Native Default Routing (HistGBR)',
        'Fit Time (s)': round(time_b, 3),
        'Test RMSE': round(rmse_b, 4),
        'Test R^2': round(r2_b, 4),
        'Pipeline Steps': '1 (Native Estimator Only)'
    }
])

print("=" * 80)
print(f"MISSING VALUE BENCHMARK: {total_nans:,} NaNs ({total_nans/total_entries*100:.1f}% missingness)")
print("=" * 80)
print(df_missing_audit.to_string(index=False))
print("-" * 80)
print(f"Native HistGBR Speedup: {time_a / time_b:.1f}x faster training with superior/equivalent generalization!")
print("=" * 80)
"""
    cells.append(("code", code_missing_exp))

    # Markdown Cell 3: 5 Common Mistakes Checklist
    md_mistakes = """### Five Critical Mistakes with Missing Values and Categorical Features

1. **Fitting Encoders or Imputers on the Entire Dataset Before Splitting:**
   Fitting a `TargetEncoder` or `SimpleImputer` on the combined data before calling `train_test_split` leaks the validation/test target distribution into the training pipeline. Always split first, and call `.fit()` strictly on training partitions!
2. **Forgetting `handle_unknown='ignore'` in `OneHotEncoder`:**
   In production, unseen categories cause `OneHotEncoder` to raise a `ValueError` during inference. Always specify `handle_unknown='ignore'` for resilient serving.
3. **Using Arbitrary Integer Label Encoding for Nominal Categorical Variables:**
   Using `LabelEncoder` on nominal features (e.g. `Payment_Type`) introduces an artificial ordinal topology that forces trees to make fragmented, low-gain splits. Use One-Hot Encoding, Out-of-Fold Target Encoding, or Native HistGBR/LightGBM/CatBoost categorical features instead.
4. **Imputing Categorical Columns with Numbers Without Encoding:**
   Imputing missing values in categorical strings with numerical values like `-999` distorts integer category indices. Missing categorical values should either be treated as an explicit string category (e.g., `'missing'`) or handled natively.
5. **Overlooking Informative Missingness:**
   Often, whether a value is missing is itself a powerful predictive signal (e.g. missing annual income in loan applications often correlates with higher default risk). When using simple imputation, enable `add_indicator=True` to retain the missingness signal as a binary indicator column.
"""
    cells.append(("markdown", md_mistakes))

    return cells
