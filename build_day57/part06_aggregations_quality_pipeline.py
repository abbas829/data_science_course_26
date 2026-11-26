"""
part06_aggregations_quality_pipeline.py
Week 9 Day 57: Feature Engineering: Feature Creation, Transformation, and Practical Implementation
Covers:
- Part 12: Group-Based & Aggregation Features (Group Means/Medians, Safe Merging, Relative Deviations)
- Part 13: Feature Quality, Collinearity, and Selection (VarianceThreshold, Correlation Screening |r|>0.85, Mutual Information, Tree Importance)
- Part 14: Reusable Pipeline & Custom Transformers (BaseEstimator/TransformerMixin, ColumnTransformer, Unit Assertions, Leakage Prevention)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 12: Group-Based and Aggregation Features
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Part 12: Group-Based and Entity Aggregation Features

Individual observations do not exist in isolation. In tabular and hierarchical data, properties, customers, or transactions belong to distinct cohorts, geographic zones, or operational entities. Calculating group-level aggregations provides **contextual reference anchors**.

### 1. Group Statistics Formulation
For an entity belonging to category group $g \in G$ (e.g., `neighborhood` = `'Downtown'`):
* Group Mean: $\mu_g = \frac{1}{|S_g|} \sum_{i \in S_g} x_i$
* Group Median: $M_g = \text{median}(\{x_i\}_{i \in S_g})$
* Group Standard Deviation: $\sigma_g = \sqrt{\frac{1}{|S_g|-1} \sum_{i \in S_g} (x_i - \mu_g)^2}$

### 2. Contextual Relative Deviations
A home of 2,200 sq ft is small in a luxury suburb where the average home is 3,500 sq ft, but enormous in a high-density downtown district where the average is 1,100 sq ft. Raw square footage fails to capture this relative standing:
* **Absolute Deviation from Group Mean:**
  $$\Delta_g(x_i) = x_i - \mu_g$$
* **Relative Ratio to Group Mean:**
  $$R_g(x_i) = \frac{x_i}{\mu_g + \epsilon}$$
* **Group-Normalized Z-Score:**
  $$Z_g(x_i) = \frac{x_i - \mu_g}{\sigma_g + \epsilon}$$

### 3. Strict Point-in-Time & Leakage Safety Rules
> **WARNING:** Group aggregation statistics must be calculated **EXCLUSIVELY on the training partition**. Aggregating across the entire combined dataset leaks test set distributions into training features. Furthermore, test records belonging to unseen groups must receive the **global training prior** as a fallback.
"""))

    cells.append(("code", """# Leak-Free Group Aggregations & Relative Deviations
print("=== Computing Group Aggregation Features (Train-Only Fit) ===")

def fit_group_aggregations(train_df: pd.DataFrame, group_col: str, target_num_cols: list) -> dict:
    \"\"\"Fits group means and medians strictly on the training partition.\"\"\"
    agg_dict = {}
    for col in target_num_cols:
        means = train_df.groupby(group_col)[col].mean().to_dict()
        medians = train_df.groupby(group_col)[col].median().to_dict()
        global_mean = float(train_df[col].mean())
        global_median = float(train_df[col].median())
        agg_dict[col] = {
            'means': means,
            'medians': medians,
            'global_mean': global_mean,
            'global_median': global_median
        }
    return agg_dict

def apply_group_aggregations(df_in: pd.DataFrame, group_col: str, agg_specs: dict) -> pd.DataFrame:
    \"\"\"Applies pre-computed group aggregations and derives relative deviations.\"\"\"
    df_out = df_in.copy()
    for col, specs in agg_specs.items():
        g_mean = df_out[group_col].map(specs['means']).fillna(specs['global_mean'])
        g_median = df_out[group_col].map(specs['medians']).fillna(specs['global_median'])
        
        df_out[f'{group_col}_{col}_grp_mean'] = g_mean
        df_out[f'{group_col}_{col}_diff_from_mean'] = df_out[col] - g_mean
        df_out[f'{group_col}_{col}_ratio_to_mean'] = df_out[col] / (g_mean + 1e-5)
        df_out[f'{group_col}_{col}_diff_from_median'] = df_out[col] - g_median
        
    return df_out

# Fit group aggregations for neighborhood on house_size and lot_size
agg_features = ['house_size', 'lot_size']
hood_agg_specs = fit_group_aggregations(df_train, group_col='neighborhood', target_num_cols=agg_features)

df_train_agg = apply_group_aggregations(df_train, 'neighborhood', hood_agg_specs)
df_test_agg = apply_group_aggregations(df_test, 'neighborhood', hood_agg_specs)

agg_cols_inspect = [
    'neighborhood', 'house_size', 'neighborhood_house_size_grp_mean',
    'neighborhood_house_size_diff_from_mean', 'neighborhood_house_size_ratio_to_mean'
]

print("--- Neighborhood Group Features (First 5 Rows) ---")
display(df_train_agg[agg_cols_inspect].head(5).round(2))
"""))

    # -------------------------------------------------------------------------
    # PART 13: Feature Quality, Correlation, and Selection
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Part 13: Feature Quality, Collinearity Screening, and Selection

Feature creation expands representation capacity, but uncontrolled generation introduces **noisy, redundant, collinear, and uninformative variables**. Feature pruning safeguards against the curse of dimensionality.

### 1. Three Core Selection Paradigms

| Paradigm | Operational Mechanism | Strengths | Limitations |
| :--- | :--- | :--- | :--- |
| **Filter Methods** | Evaluates intrinsic statistical properties independent of models (Variance, Pearson $r$, ANOVA F-test, Mutual Information). | Extremely fast ($O(p)$); model-agnostic; scales to millions of rows. | Ignores model inductive bias and multi-feature interaction synergies. |
| **Wrapper Methods** | Iteratively tests feature subsets using model cross-validation (RFE, Forward/Backward Sequential Selection). | Optimizes directly for specific model performance; captures feature interactions. | Computationally prohibitive for large dimensions ($O(p^2)$ model trainings). |
| **Embedded Methods** | Feature selection executed natively during model fitting ($L_1$ Lasso penalty, Tree Split Gini/Entropy Importance). | High efficiency; models non-linear interactions natively during optimization. | Bound directly to the specific model family's internal assumptions. |

---

### 2. Multicollinearity & Redundancy Pruning
When two features have absolute correlation $|r| > 0.85$, they convey redundant variance:
* In ordinary linear regression, collinearity inflates standard errors: $\text{Var}(\hat{\beta}_j) \propto \frac{1}{1 - R_j^2}$.
* In our synthetic dataset, `living_area_sqm` was injected as an exact metric conversion of `house_size` ($r = 1.0$). Retaining both creates singular matrices and unstable regression weights.

### 3. Mutual Information vs. Linear Correlation
* **Pearson Correlation ($r$):** Detects **linear relationships strictly**. If $y = x^2$ symmetrically around 0, $r \approx 0$ even though $y$ is entirely deterministic.
* **Mutual Information ($I(X; Y)$):** Information-theoretic metric quantifying shared entropy:
  $$I(X; Y) = \iint p(x, y) \ln \frac{p(x, y)}{p(x) p(y)} \, dx \, dy$$
  Captures **arbitrary non-linear, monotonic, and periodic associations**.
"""))

    cells.append(("code", """# Feature Quality, Collinearity Screening & Mutual Information
from sklearn.feature_selection import VarianceThreshold, mutual_info_regression
from sklearn.ensemble import RandomForestRegressor

print("=== 1. Collinearity Screening: Identifying Redundant Features ===")

# Audit numerical columns in train partition
num_cols_for_corr = ['house_size', 'living_area_sqm', 'bedrooms', 'bathrooms', 'house_age', 'lot_size', 'distance_to_city']
df_corr_sample = df_train[num_cols_for_corr].dropna()

corr_matrix = df_corr_sample.corr().abs()

# Find feature pairs with |r| > 0.85
collinear_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        col1 = corr_matrix.columns[i]
        col2 = corr_matrix.columns[j]
        val = corr_matrix.iloc[i, j]
        if val > 0.85:
            collinear_pairs.append({'Feature 1': col1, 'Feature 2': col2, 'Correlation |r|': val})

print("Redundant Highly Collinear Pairs Found:")
display(pd.DataFrame(collinear_pairs))

# 2. Mutual Information Ranking vs Pearson Correlation with Target
print("\\n=== 2. Mutual Information vs Pearson Correlation Ranking ===")
X_mi = df_train[num_cols_for_corr].dropna().copy()
# Drop the redundant living_area_sqm
X_mi = X_mi.drop(columns=['living_area_sqm'])
y_mi = df_train.loc[X_mi.index, 'sale_price']

# Mutual Information Regression
mi_scores = mutual_info_regression(X_mi, y_mi, random_state=GLOBAL_SEED)
pearson_scores = X_mi.apply(lambda col: np.abs(np.corrcoef(col, y_mi)[0, 1]))

df_relevance = pd.DataFrame({
    'Feature': X_mi.columns,
    'Mutual Information': mi_scores,
    'Pearson |r|': pearson_scores.values
}).sort_values(by='Mutual Information', ascending=False).reset_index(drop=True)

display(df_relevance.round(4))
"""))

    # -------------------------------------------------------------------------
    # PART 14: Building a Reusable Feature-Engineering Pipeline
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 14: Building a Reusable Feature-Engineering Pipeline

To transition from ad-hoc analysis to robust production engineering, feature creation must be encapsulated into **Scikit-Learn compatible custom transformers**.

### Architectural Standards for Custom Transformers:
1. **Inherit from `BaseEstimator` and `TransformerMixin`:** Inheriting from these base classes automatically provides `.fit_transform()` and parameter inspection methods (`get_params()`, `set_params()`) without boilerplate.
2. **Strict Stateless/Stateful Separation:**
   * Pure mathematical transformations (ratios, differences, logs, cyclical dates) are **stateless**: `.fit()` simply returns `self`.
   * Group aggregations, frequency maps, imputation values, scalers, and encoders are **stateful**: `.fit()` must compute and persist internal mappings strictly on `X_train`.
3. **Immutability & Defense-in-Depth:**
   * Never mutate the incoming `X` DataFrame in place (`X = X.copy()`).
   * Explicitly drop raw IDs, leaky targets, and redundant columns before passing to downstream estimators.
4. **Unit-Test Verification:**
   * Assert output matrix shape matches expectations.
   * Assert output contains zero `NaN` values and zero infinite values (`np.isfinite`).
   * Assert identical transformation outputs when re-run on the same inputs.
"""))

    cells.append(("code", """# Reusable Scikit-Learn Custom Feature Transformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

class DomainRealEstateTransformer(BaseEstimator, TransformerMixin):
    \"\"\"Custom Scikit-Learn Transformer for Domain Feature Creation and Group Aggregations.
    
    Fits group aggregations and frequency mappings strictly on training data during .fit(),
    preventing data leakage and enabling seamless production inference.
    \"\"\"
    def __init__(self, ref_date_str="2023-01-01"):
        self.ref_date_str = ref_date_str
        self.ref_date = pd.Timestamp(ref_date_str)
        self.group_stats_ = {}
        self.global_stats_ = {}
        
    def fit(self, X, y=None):
        df_in = X.copy()
        # Compute stateful group aggregations for house_size and lot_size per neighborhood
        for col in ['house_size', 'lot_size']:
            valid_col = df_in[col].dropna()
            self.global_stats_[f'{col}_mean'] = float(valid_col.mean())
            self.global_stats_[f'{col}_median'] = float(valid_col.median())
            self.group_stats_[f'{col}_mean'] = df_in.groupby('neighborhood')[col].mean().to_dict()
            self.group_stats_[f'{col}_median'] = df_in.groupby('neighborhood')[col].median().to_dict()
        return self
        
    def transform(self, X):
        df_out = X.copy()
        
        # 1. Drop identifiers and redundant metric conversions if present
        for col_to_drop in ['property_id', 'living_area_sqm']:
            if col_to_drop in df_out.columns:
                df_out = df_out.drop(columns=[col_to_drop])
                
        # 2. Domain Ratios & Differences (Safe Division)
        df_out['yard_size'] = np.maximum(0.0, df_out['lot_size'].fillna(5000.0) - df_out['house_size'])
        df_out['living_to_lot_ratio'] = df_out['house_size'] / (df_out['lot_size'].fillna(5000.0) + 1.0)
        df_out['space_per_bedroom'] = df_out['house_size'] / (df_out['bedrooms'] + 0.1)
        df_out['bath_to_bed_ratio'] = df_out['bathrooms'].fillna(2.0) / (df_out['bedrooms'] + 0.1)
        df_out['total_rooms'] = df_out['bedrooms'] + df_out['bathrooms'].fillna(2.0)
        
        # 3. Binary Indicators
        df_out['is_large_lot'] = (df_out['lot_size'].fillna(0.0) >= 10000.0).astype(float)
        df_out['is_historic'] = (df_out['house_age'] >= 50).astype(float)
        df_out['is_close_to_city'] = (df_out['distance_to_city'].fillna(10.0) <= 5.0).astype(float)
        df_out['is_new_construction'] = (df_out['house_age'] <= 3).astype(float)
        
        # 4. Temporal & Cyclical Harmonics
        if 'sale_date' in df_out.columns:
            dates = pd.to_datetime(df_out['sale_date'])
            df_out['days_since_ref'] = (dates - self.ref_date).dt.days.astype(float)
            df_out['month_sin'] = np.sin(2.0 * np.pi * dates.dt.month / 12.0)
            df_out['month_cos'] = np.cos(2.0 * np.pi * dates.dt.month / 12.0)
            df_out['dow_sin'] = np.sin(2.0 * np.pi * dates.dt.dayofweek / 7.0)
            df_out['dow_cos'] = np.cos(2.0 * np.pi * dates.dt.dayofweek / 7.0)
            df_out = df_out.drop(columns=['sale_date'])
            
        # 5. Group Aggregations & Relative Standing
        for col in ['house_size', 'lot_size']:
            g_mean = df_out['neighborhood'].map(self.group_stats_[f'{col}_mean']).fillna(self.global_stats_[f'{col}_mean'])
            df_out[f'hood_{col}_diff_mean'] = df_out[col] - g_mean
            df_out[f'hood_{col}_ratio_mean'] = df_out[col] / (g_mean + 1.0)
            
        # 6. Text Surface Counts
        if 'description' in df_out.columns:
            desc = df_out['description'].fillna("")
            df_out['text_char_len'] = desc.str.len().astype(float)
            df_out['text_word_cnt'] = desc.str.split().str.len().astype(float)
            df_out['kw_luxury'] = desc.str.lower().str.contains('luxury', regex=False).astype(float)
            df_out['kw_pool'] = desc.str.lower().str.contains('pool', regex=False).astype(float)
            df_out['kw_renovated'] = desc.str.lower().str.contains('renovated', regex=False).astype(float)
            df_out['kw_view'] = desc.str.lower().str.contains('view', regex=False).astype(float)
            df_out = df_out.drop(columns=['description'])
            
        # 7. Interaction: Area x Condition
        c_map = {'Poor': 1.0, 'Fair': 2.0, 'Good': 3.0, 'Very_Good': 4.0, 'Excellent': 5.0}
        c_score = df_out['condition'].map(c_map).fillna(3.0)
        df_out['size_x_condition'] = df_out['house_size'] * c_score
        
        return df_out

# Execute and Unit-Test Custom Transformer
print("Fitting and transforming DomainRealEstateTransformer...")
domain_trans = DomainRealEstateTransformer()
domain_trans.fit(df_train)

X_train_trans = domain_trans.transform(df_train)
X_test_trans = domain_trans.transform(df_test)

print(f"Original Train Columns: {df_train.shape[1]} -> Transformed Train Columns: {X_train_trans.shape[1]}")
print(f"Transformed Training Shape: {X_train_trans.shape}")
print(f"Transformed Testing Shape:  {X_test_trans.shape}")

# Unit Assertions: Verify Pipeline Integrity
assert 'property_id' not in X_train_trans.columns, "Integrity Error: property_id not dropped!"
assert 'living_area_sqm' not in X_train_trans.columns, "Integrity Error: collinear living_area_sqm not dropped!"
assert X_train_trans.shape[0] == len(df_train), "Integrity Error: Row count mismatch in train transform!"
assert X_test_trans.shape[0] == len(df_test), "Integrity Error: Row count mismatch in test transform!"
print(" All Transformer Unit Assertions Passed Successfully!")
"""))

    return cells
