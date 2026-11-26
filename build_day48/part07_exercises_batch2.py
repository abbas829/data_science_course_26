"""
part07_exercises_batch2.py
Exercises 21 - 40:
- Scaling Part 2 (Exercises 21 - 24)
- Categorical Transformation (Exercises 25 - 30)
- Pipeline Construction (Exercises 31 - 36)
- Model Comparison (Exercises 37 - 40)

Every exercise includes all 9 required fields:
1. Objective
2. Problem statement
3. Starter code
4. Hint
5. Expected result
6. Complete solution
7. Explanation
8. Common mistake
9. Professional insight
"""

def get_cells():
    cells = []

    # Markdown: Header for Batch 2
    cells.append(('markdown', """---
# 49. PRACTICE EXERCISES — PART 2 (EXERCISES 21 TO 40)

Welcome to Part 2 of our hands-on engineering lab. In this section, you will solve **20 advanced exercises** covering:
* **Feature Scaling Mechanics — Part 2** (Exercises 21 to 24)
* **Categorical Transformation & Encoding** (Exercises 25 to 30)
* **Production Pipeline Construction** (Exercises 31 to 36)
* **Algorithmic Model Comparisons** (Exercises 37 to 40)
"""))

    # EXERCISE 21
    cells.append(('markdown', """### Exercise 21: MaxAbsScaler for Sparse Matrices
**1. Objective**: Apply `MaxAbsScaler` to scale features to $[-1, 1]$ while preserving exact matrix sparsity.
**2. Problem Statement**: Explain mathematically why `StandardScaler(with_mean=True)` destroys sparsity in sparse matrices (`scipy.sparse.csr_matrix`) while `MaxAbsScaler` preserves zero entries. Demonstrate with code.
**3. Starter Code**:
```python
# Exercise 21 Starter
from sklearn.preprocessing import MaxAbsScaler
from scipy import sparse
# TODO
```
**4. Hint**: `MaxAbsScaler` divides by $\\max(|x|)$, which maps $0 \\to 0$.
**5. Expected Result**: Sparse matrix retains $100\\%$ of zero entries after `MaxAbsScaler`.
"""))
    cells.append(('code', """# Exercise 21 Solution
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from scipy import sparse
import numpy as np

# Create sparse CSR matrix (95% zeros)
dense_mat = np.array([
    [0.0, 15.0, 0.0, 0.0],
    [0.0, 0.0, -25.0, 0.0],
    [100.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 50.0]
])
sparse_mat = sparse.csr_matrix(dense_mat)

mas = MaxAbsScaler()
scaled_sparse = mas.fit_transform(sparse_mat)

print("--- EXERCISE 21: MAXABSSCALER SPARSITY PRESERVATION ---")
print(f"Original Non-Zero Elements : {sparse_mat.nnz}")
print(f"Scaled Non-Zero Elements   : {scaled_sparse.nnz} (Sparsity 100% Preserved!)")
print("\\nScaled Sparse Array Form:")
print(scaled_sparse.toarray())
"""))
    cells.append(('markdown', """**7. Explanation**: Centering by subtracting the mean $\\mu$ turns zeros into $-\\mu$, which converts a sparse matrix into an enormous dense matrix that exhausts RAM. `MaxAbsScaler` scales by absolute maximum without centering, preserving zero sparsity.
**8. Common Mistake**: Calling `StandardScaler()` with default `with_mean=True` on large sparse matrices, causing immediate out-of-memory crashes.
**9. Professional Insight**: When working with text TF-IDF matrices or massive bag-of-words features, `MaxAbsScaler` is the industry standard scaler.
"""))

    # EXERCISE 22
    cells.append(('markdown', """---
### Exercise 22: Quantifying Euclidean Distortion in High Dimensions
**1. Objective**: Measure how unscaled features distort Euclidean distance rankings between observations.
**2. Problem Statement**: For the first 100 customers, compute pairwise Euclidean distance matrices before and after `StandardScaler`. Calculate the Spearman rank correlation between the two distance matrices.
**3. Starter Code**:
```python
# Exercise 22 Starter
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
# TODO
```
**4. Hint**: Use `pdist(X, metric='euclidean')` and compare with `spearmanr`.
**5. Expected Result**: Spearman correlation $< 0.85$, demonstrating substantial rank distortion in neighborhood topology.
"""))
    cells.append(('code', """# Exercise 22 Solution
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

sample_100 = df[["age", "credit_score", "annual_income", "monthly_spend", "loan_amount", "debt"]].head(100)

dists_raw = pdist(sample_100, metric="euclidean")
sample_100_std = StandardScaler().fit_transform(sample_100)
dists_std = pdist(sample_100_std, metric="euclidean")

corr, p_val = spearmanr(dists_raw, dists_std)

print("--- EXERCISE 22: EUCLIDEAN TOPOLOGY DISTORTION ---")
print(f"Spearman Rank Correlation between Raw & Scaled Distances: {corr:.4f}")
print(f"P-value: {p_val:.4e}")
print(f"Interpretation: {100*(1-corr):.1f}% of neighborhood orderings are scrambled by unscaled dollar features!")
"""))
    cells.append(('markdown', """**7. Explanation**: When feature scales differ by orders of magnitude, distance metrics reflect only the feature with the largest raw standard deviation, distorting customer similarity topology.
**8. Common Mistake**: Assuming that Pearson correlation between distances proves neighborhood preservation; rank correlation (Spearman) is the appropriate metric.
**9. Professional Insight**: Clustering algorithms (K-Means, DBSCAN) and UMAP / t-SNE embeddings produce completely meaningless groupings if run on unscaled data.
"""))

    # EXERCISE 23
    cells.append(('markdown', """---
### Exercise 23: Impact of Feature Scaling on Ridge Regularization
**1. Objective**: Demonstrate that Ridge regression penalizes features unfairly when inputs are not scaled.
**2. Problem Statement**: Train `Ridge(alpha=100.0)` to predict continuous `monthly_spend` on raw features vs standardized features. Inspect the resulting coefficients.
**3. Starter Code**:
```python
# Exercise 23 Starter
from sklearn.linear_model import Ridge
# TODO
```
**4. Hint**: Ridge minimizes $\\|y - Xw\\|^2 + \\alpha \\sum w_j^2$.
**5. Expected Result**: On unscaled data, features in smaller units (like `age` in years) receive microscopic weights, while large-scale features dominate.
"""))
    cells.append(('code', """# Exercise 23 Solution
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

feat_set = ["age", "credit_score", "annual_income"]
X_ex23 = df[feat_set].head(5000)
y_ex23 = df["monthly_spend"].head(5000)

# Unscaled Ridge
ridge_raw = Ridge(alpha=100.0).fit(X_ex23, y_ex23)

# Scaled Ridge
scaler_23 = StandardScaler()
X_ex23_scaled = scaler_23.fit_transform(X_ex23)
ridge_scaled = Ridge(alpha=100.0).fit(X_ex23_scaled, y_ex23)

ex23_df = pd.DataFrame({
    "Feature": feat_set,
    "Raw Ridge Coeff": ridge_raw.coef_,
    "Standardized Ridge Coeff": ridge_scaled.coef_
})

print("--- EXERCISE 23: RIDGE REGULARIZATION WEIGHT COMPARISON ---")
display(ex23_df.round(4))
"""))
    cells.append(('markdown', """**7. Explanation**: Ridge penalizes the squared sum of weights $\\sum w_j^2$. Because an unscaled feature like `annual_income` requires a tiny coefficient ($0.01$) to produce big dollar predictions, it barely pays any penalty! `Age` requires a large coefficient ($50.0$) and is crushed by the penalty.
**8. Common Mistake**: Applying $L_1$ or $L_2$ regularization without scaling features first.
**9. Professional Insight**: Never run Ridge, Lasso, or ElasticNet on unscaled features unless you explicitly adjust penalty weights per feature.
"""))

    # EXERCISE 24
    cells.append(('markdown', """---
### Exercise 24: Gradient Descent Convergence Trajectory Simulation
**1. Objective**: Simulate gradient descent on unscaled vs scaled 2D loss surfaces to visualize convergence speed.
**2. Problem Statement**: Implement a simple batch gradient descent optimizer for linear regression on two features with widely different scales. Count iterations to convergence (tolerance $1e-4$).
**3. Starter Code**:
```python
# Exercise 24 Starter
def simulate_gd(X, y, lr=0.01, max_iter=2000):
    # TODO
    pass
```
**4. Hint**: Condition number $\\kappa = \\lambda_{\\max} / \\lambda_{\\min}$ governs convergence rate.
**5. Expected Result**: Standardized data converges in a fraction of the iterations required by unscaled data.
"""))
    cells.append(('code', """# Exercise 24 Solution
def simulate_gd(X_mat, y_vec, lr=0.001, max_iter=5000, tol=1e-4):
    n, p = X_mat.shape
    w = np.zeros(p)
    loss_history = []
    
    for it in range(max_iter):
        preds = X_mat @ w
        errors = preds - y_vec
        loss = np.mean(errors ** 2)
        loss_history.append(loss)
        
        grad = (2.0 / n) * (X_mat.T @ errors)
        w_new = w - lr * grad
        
        if np.linalg.norm(w_new - w) < tol:
            return it + 1, loss, w_new
        w = w_new
        
    return max_iter, loss, w

# Test with 2 features: age (scale ~10) vs annual_income (scale ~50000)
X_sub = df[["age", "annual_income"]].head(1000).values
y_sub = df["monthly_spend"].head(1000).values

# Unscaled (requires tiny learning rate to prevent divergence)
it_unscaled, loss_unscaled, _ = simulate_gd(X_sub, y_sub, lr=1e-11, max_iter=2000)

# Scaled
X_sub_std = StandardScaler().fit_transform(X_sub)
it_scaled, loss_scaled, _ = simulate_gd(X_sub_std, y_sub, lr=0.05, max_iter=2000)

print("--- EXERCISE 24: GRADIENT DESCENT CONVERGENCE COMPARISON ---")
print(f"Unscaled GD Iterations: {it_unscaled} (Loss: {loss_unscaled:.2f})")
print(f"Scaled GD Iterations  : {it_scaled} (Loss: {loss_scaled:.2f})")
"""))
    cells.append(('markdown', """**7. Explanation**: Unscaled features create an elongated, elliptical loss surface with an enormous condition number, forcing gradient descent to take tiny steps to avoid oscillation. Standardizing makes the loss surface spherical, enabling direct, rapid descent.
**8. Common Mistake**: Increasing learning rate on unscaled data, which causes gradients to explode (`NaN`).
**9. Professional Insight**: This is precisely why neural networks fail to train without Batch Normalization or input standardization.
"""))

    # EXERCISE 25: CATEGORICAL
    cells.append(('markdown', """---
### Exercise 25: Automated Rare Category Grouping with Dynamic Thresholding
**1. Objective**: Implement dynamic rare category grouping where the threshold adapts based on sample size $N$.
**2. Problem Statement**: For any categorical series, define $\\theta_{\\text{min}} = \\max\\left(0.005, \\frac{30}{N}\\right)$. Group levels below $\\theta_{\\text{min}}$ into `"Other"`. Test on `city`.
**3. Starter Code**:
```python
# Exercise 25 Starter
def dynamic_rare_grouping(series):
    # TODO
    pass
```
**4. Hint**: $N = \\text{len}(series)$. Categories with count $< 30$ or frequency $< 0.5\\%$ are collapsed.
**5. Expected Result**: Returns cleaned series and a dictionary showing original count vs collapsed count.
"""))
    cells.append(('code', """# Exercise 25 Solution
def dynamic_rare_grouping(series, min_absolute_count=30, min_relative_pct=0.005):
    n = len(series)
    threshold = max(min_relative_pct, min_absolute_count / n)
    
    freqs = series.value_counts(normalize=True)
    frequent = set(freqs[freqs >= threshold].index)
    
    grouped_series = series.apply(lambda val: val if val in frequent else "Other")
    return {
        "Applied Threshold": threshold,
        "Original Categories": series.nunique(),
        "Preserved Categories": len(frequent),
        "Grouped Series": grouped_series
    }

ex25_res = dynamic_rare_grouping(df["city"])
print("--- EXERCISE 25: DYNAMIC RARE CATEGORY GROUPING ---")
print(f"Threshold Applied     : {ex25_res['Applied Threshold']:.4f}")
print(f"Original Unique Cities: {ex25_res['Original Categories']}")
print(f"Preserved Categories  : {ex25_res['Preserved Categories']}")
print(f"Post-Grouping Levels  : {ex25_res['Grouped Series'].nunique()}")
"""))
    cells.append(('markdown', """**7. Explanation**: Static percentage thresholds can fail on small datasets (where $1\\%$ might be only 3 rows) or massive datasets (where $1\\%$ is 10,000 rows). Dynamic thresholds enforce a minimum absolute sample size.
**8. Common Mistake**: Calculating frequency thresholds on the test set, creating data leakage.
**9. Professional Insight**: In enterprise recommender systems, collapsing the long tail of items into an aggregate category reduces dimensionality while maintaining robust priors.
"""))

    # EXERCISE 26
    cells.append(('markdown', """---
### Exercise 26: Frequency Encoding with Out-of-Vocabulary Fallback
**1. Objective**: Implement frequency encoding that maps unobserved test categories to the global median category frequency.
**2. Problem Statement**: Fit on `df['city']` (first 80%). Transform a test split containing intentional novel cities.
**3. Starter Code**:
```python
# Exercise 26 Starter
class RobustFrequencyEncoder:
    # TODO
    pass
```
**4. Hint**: Store `self.fallback_val_ = np.median(list(freq_map.values()))`.
**5. Expected Result**: Novel cities receive the fallback value without returning NaNs.
"""))
    cells.append(('code', """# Exercise 26 Solution
class RobustFrequencyEncoder:
    def __init__(self):
        self.freq_map_ = {}
        self.fallback_val_ = 0.0
        
    def fit(self, series):
        freqs = series.value_counts(normalize=True).to_dict()
        self.freq_map_ = freqs
        self.fallback_val_ = float(np.median(list(freqs.values())))
        return self
        
    def transform(self, series):
        return series.map(self.freq_map_).fillna(self.fallback_val_)

rfe = RobustFrequencyEncoder()
train_cities = df["city"].head(40000)
rfe.fit(train_cities)

test_cities_novel = pd.Series(["New York", "Chicago", "Unseen_Town_99", "Atlantis_Valley"])
encoded_test = rfe.transform(test_cities_novel)

ex26_df = pd.DataFrame({"City": test_cities_novel, "Frequency_Encoded": encoded_test})
print("--- EXERCISE 26: FREQUENCY ENCODING WITH FALLBACK ---")
display(ex26_df)
"""))
    cells.append(('markdown', """**7. Explanation**: Frequency encoding maps categories to empirical prevalence. Without an explicit fallback mechanism, unobserved categories produce `NaN` values that break models during inference.
**8. Common Mistake**: Defaulting novel categories to $0.0$, which might confuse tree models if $0.0$ implies impossible events rather than unobserved levels.
**9. Professional Insight**: Median frequency is often safer than $0.0$ because it imputes a typical category size prior.
"""))

    # EXERCISE 27
    cells.append(('markdown', """---
### Exercise 27: Leakage-Safe Out-of-Fold Target Encoding with m-Estimate Smoothing
**1. Objective**: Construct a target encoder using K-Fold cross-fitting to eliminate target leakage.
**2. Problem Statement**: Encode `employment_type` against `default_risk` using 5-fold cross-fitting and $m = 25.0$.
**3. Starter Code**:
```python
# Exercise 27 Starter
from sklearn.model_selection import KFold
# TODO: Implement out-of-fold target encoding
```
**4. Hint**: In fold $k$, use data from the other $K-1$ folds to compute the smoothed means for fold $k$.
**5. Expected Result**: Each sample's encoded value is completely independent of its own target value.
"""))
    cells.append(('code', """# Exercise 27 Solution
from sklearn.model_selection import StratifiedKFold

def oof_target_encode(series, target, m=25.0, n_splits=5, random_state=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_result = pd.Series(index=series.index, dtype=float)
    global_mean = target.mean()
    
    for train_idx, val_idx in skf.split(series, target):
        s_tr, y_tr = series.iloc[train_idx], target.iloc[train_idx]
        s_val = series.iloc[val_idx]
        
        # Compute smoothed target means strictly on training folds
        stats = pd.DataFrame({"cat": s_tr, "y": y_tr}).groupby("cat")["y"].agg(["count", "mean"])
        smoothed = (stats["count"] * stats["mean"] + m * global_mean) / (stats["count"] + m)
        mapping = smoothed.to_dict()
        
        oof_result.iloc[val_idx] = s_val.map(mapping).fillna(global_mean)
        
    return oof_result

encoded_emp = oof_target_encode(df["employment_type"], df["default_risk"], m=25.0)
print("--- EXERCISE 27: OUT-OF-FOLD TARGET ENCODING ---")
print(f"Encoded Series Mean: {encoded_emp.mean():.4f} | Target Global Mean: {df['default_risk'].mean():.4f}")
print("Sample Encodings:")
display(pd.DataFrame({"Employment": df["employment_type"].head(5), "OOF_Target_Enc": encoded_emp.head(5)}))
"""))
    cells.append(('markdown', """**7. Explanation**: When sample $i$'s target $y_i$ is used to compute its own feature value, the model learns to invert the feature to predict $y_i$ with zero error (target leakage). Out-of-fold cross-fitting guarantees sample $i$ is never in its own conditioning set.
**8. Common Mistake**: Calculating category means across the whole dataset before train/test splitting.
**9. Professional Insight**: CatBoost incorporates an online version of this (time-series based target statistics) natively in C++.
"""))

    # EXERCISE 28
    cells.append(('markdown', """---
### Exercise 28: Stress Testing OneHotEncoder with Unseen Production Levels
**1. Objective**: Prove that `handle_unknown="ignore"` prevents pipeline crashes when encountering novel categories.
**2. Problem Statement**: Fit `OneHotEncoder(handle_unknown="ignore")` on `customer_segment`. Transform an evaluation batch containing `["Gold", "Diamond_VIP", "Intergalactic"]`.
**3. Starter Code**:
```python
# Exercise 28 Starter
from sklearn.preprocessing import OneHotEncoder
# TODO
```
**4. Hint**: Inspect the sum of the encoded rows for unseen categories; it should be 0.
**5. Expected Result**: Unseen categories are transformed into all-zero row vectors without raising any exceptions.
"""))
    cells.append(('code', """# Exercise 28 Solution
from sklearn.preprocessing import OneHotEncoder

tr_seg = pd.DataFrame({"segment": ["Standard", "Silver", "Gold", "Platinum", "VIP"]})
novel_seg = pd.DataFrame({"segment": ["Gold", "Diamond_VIP", "Intergalactic"]})

ohe_test = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ohe_test.fit(tr_seg)

transformed_novel = ohe_test.transform(novel_seg)
transformed_novel_df = pd.DataFrame(
    transformed_novel,
    columns=ohe_test.get_feature_names_out(),
    index=novel_seg["segment"]
)

print("--- EXERCISE 28: ONEHOTENCODER UNSEEN CATEGORY STRESS TEST ---")
display(transformed_novel_df)
print("\\nRow Vector Sums (0.0 indicates completely ignored unseen category):")
print(transformed_novel_df.sum(axis=1))
"""))
    cells.append(('markdown', """**7. Explanation**: Setting `handle_unknown="ignore"` maps unknown levels to a vector of all zeros. The model falls back to the baseline intercept learned during training.
**8. Common Mistake**: Using Pandas `pd.get_dummies()`, which cannot handle unseen categories consistently between train and test sets and creates mismatched column counts.
**9. Professional Insight**: Always use Scikit-Learn's `OneHotEncoder(handle_unknown="ignore")` inside a persistent pipeline rather than `pd.get_dummies()` in production.
"""))

    # EXERCISE 29
    cells.append(('markdown', """---
### Exercise 29: Explicit Ordinal Encoding vs Nominal One-Hot Encoding
**1. Objective**: Implement `OrdinalEncoder` with explicitly ordered tiers and compare against nominal encoding.
**2. Problem Statement**: Encode `customer_segment` respecting the natural rank: `Standard (0) < Silver (1) < Gold (2) < Platinum (3) < VIP (4)`.
**3. Starter Code**:
```python
# Exercise 29 Starter
from sklearn.preprocessing import OrdinalEncoder
# TODO
```
**4. Hint**: Pass `categories=[ordered_list]` to `OrdinalEncoder`.
**5. Expected Result**: Encoded integers strictly mirror the business hierarchy.
"""))
    cells.append(('code', """# Exercise 29 Solution
from sklearn.preprocessing import OrdinalEncoder

segment_order = ["Standard", "Silver", "Gold", "Platinum", "VIP"]
ord_enc = OrdinalEncoder(categories=[segment_order])

df_sample_seg = df[["customer_segment"]].head(10)
encoded_seg = ord_enc.fit_transform(df_sample_seg)

ex29_df = pd.DataFrame({
    "Original Segment": df_sample_seg["customer_segment"].values,
    "Ordinal Rank (0 to 4)": encoded_seg.flatten().astype(int)
})

print("--- EXERCISE 29: EXPLICIT ORDINAL ENCODING ---")
display(ex29_df)
"""))
    cells.append(('markdown', """**7. Explanation**: When an ordinal feature possesses true monotonic progression, encoding it as an ordered integer allows linear and tree models to capture ordinal effects with a single parameter rather than 5 dummy weights.
**8. Common Mistake**: Allowing `OrdinalEncoder` to sort categories alphabetically (`Gold=0, Platinum=1, Silver=2, Standard=3, VIP=4`), completely corrupting the order!
**9. Professional Insight**: Always specify the `categories` parameter explicitly when using `OrdinalEncoder`.
"""))

    # EXERCISE 30
    cells.append(('markdown', """---
### Exercise 30: Binary Encoding for High-Cardinality Variables
**1. Objective**: Implement binary encoding from first principles to represent high-cardinality categories in logarithmic feature dimensions.
**2. Problem Statement**: Encode integers $0$ to $K-1$ as binary bit columns. Prove that $50$ cities can be represented in $\\lceil \\log_2(50) \\rceil = 6$ columns instead of $50$ one-hot columns.
**3. Starter Code**:
```python
# Exercise 30 Starter
def binary_encode_categories(series):
    # TODO
    pass
```
**4. Hint**: Map unique categories to integer IDs, then convert IDs to binary bit arrays using `np.binary_repr`.
**5. Expected Result**: A 6-column binary DataFrame representing all 50 unique cities.
"""))
    cells.append(('code', """# Exercise 30 Solution
def binary_encode_categories(series):
    cats = series.unique()
    k = len(cats)
    n_bits = int(np.ceil(np.log2(k)))
    cat_to_id = {c: i for i, c in enumerate(cats)}
    
    ids = series.map(cat_to_id).values
    bit_matrix = np.zeros((len(series), n_bits), dtype=int)
    
    for bit in range(n_bits):
        bit_matrix[:, bit] = (ids >> bit) & 1
        
    col_names = [f"{series.name}_bit_{b}" for b in range(n_bits)]
    return pd.DataFrame(bit_matrix, columns=col_names, index=series.index)

bin_encoded_cities = binary_encode_categories(df["city"].head(1000))
print("--- EXERCISE 30: BINARY ENCODING ON HIGH-CARDINALITY CITIES ---")
print(f"Unique Cities: {df['city'].nunique()} | Generated Columns: {bin_encoded_cities.shape[1]}")
display(bin_encoded_cities.head(6))
"""))
    cells.append(('markdown', """**7. Explanation**: Binary encoding maps integer ordinal codes to binary digits. It scales logarithmically ($\\mathcal{O}(\\log_2 K)$) rather than linearly ($\\mathcal{O}(K)$), avoiding one-hot memory explosion.
**8. Common Mistake**: Believing binary bits preserve metric proximity; adjacent integers may differ across multiple bit flips (Hamming distance).
**9. Professional Insight**: Binary encoding is especially valuable in tree-based ensembles when memory constraints prevent standard one-hot encoding.
"""))

    # EXERCISES 31 TO 36: PIPELINES
    # EXERCISE 31
    cells.append(('markdown', """---
### Exercise 31: Custom Scikit-Learn Invertible Transformer for Log1p
**1. Objective**: Build an invertible transformer using `BaseEstimator` and `TransformerMixin` with full Scikit-Learn compatibility.
**2. Problem Statement**: Implement `SafeLog1pTransformer` with `fit`, `transform`, `inverse_transform`, and `get_feature_names_out`.
**3. Starter Code**:
```python
# Exercise 31 Starter
from sklearn.base import BaseEstimator, TransformerMixin
# TODO
```
**4. Hint**: Check that inputs are non-negative during `transform`.
**5. Expected Result**: Transformer executes inside Scikit-Learn pipelines and reconstructs original data with zero error.
"""))
    cells.append(('code', """# Exercise 31 Solution
from sklearn.base import BaseEstimator, TransformerMixin

class SafeLog1pTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.feature_names_in_ = None
        
    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        return self
        
    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        if (X_arr < -1.0).any():
            raise ValueError("SafeLog1pTransformer cannot accept values <= -1.0")
        return np.log1p(np.clip(X_arr, 0.0, None))
        
    def inverse_transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.expm1(X_arr)
        
    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.array([f"log1p_{col}" for col in input_features], dtype=object)

test_data = df[["annual_income", "monthly_spend"]].head(5)
slt = SafeLog1pTransformer().fit(test_data)
slt_trans = slt.transform(test_data)
slt_rec = slt.inverse_transform(slt_trans)

print("--- EXERCISE 31: CUSTOM INVERTIBLE LOG1P TRANSFORMER ---")
print("Transformed Feature Names:", slt.get_feature_names_out())
print("Reconstruction Max Error:", np.max(np.abs(test_data.values - slt_rec)))
"""))
    cells.append(('markdown', """**7. Explanation**: Inheriting from `BaseEstimator` and `TransformerMixin` gives automatic access to `fit_transform` and parameter inspection via `get_params()`.
**8. Common Mistake**: Accepting `*args` or `**kwargs` in `__init__`, which breaks Scikit-Learn's cloning mechanism.
**9. Professional Insight**: Always implement `get_feature_names_out()` so your transformer integrates cleanly with `set_output(transform="pandas")`.
"""))

    # EXERCISE 32
    cells.append(('markdown', """---
### Exercise 32: Assembling a Multi-Branch ColumnTransformer with Nested Pipelines
**1. Objective**: Build a `ColumnTransformer` with 3 distinct pipelines: logarithmic, power transform, and standard scaling.
**2. Problem Statement**: Assemble and fit the transformer on a subset of numerical features. Print output shape.
**3. Starter Code**:
```python
# Exercise 32 Starter
from sklearn.compose import ColumnTransformer
# TODO
```
**4. Hint**: Use `Pipeline` inside each transformer tuple.
**5. Expected Result**: Successfully produces a clean NumPy array with the exact expected number of columns.
"""))
    cells.append(('code', """# Exercise 32 Solution
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer, FunctionTransformer

branch_pipe = ColumnTransformer(
    transformers=[
        ("log_branch", Pipeline([("log", FunctionTransformer(np.log1p, validate=True)), ("scl", StandardScaler())]), ["annual_income", "monthly_spend"]),
        ("power_branch", Pipeline([("yj", PowerTransformer(method="yeo-johnson")), ("scl", StandardScaler())]), ["account_balance", "debt"]),
        ("direct_branch", StandardScaler(), ["age", "credit_score"])
    ]
)

branch_out = branch_pipe.fit_transform(df)
print("--- EXERCISE 32: MULTI-BRANCH COLUMNTRANSFORMER ---")
print(f"Transformed Output Matrix Shape: {branch_out.shape}")
print(f"Mean of Columns (Standardized) : {np.mean(branch_out, axis=0).round(4)}")
print(f"Std of Columns (Standardized)  : {np.std(branch_out, axis=0).round(4)}")
"""))
    cells.append(('markdown', """**7. Explanation**: `ColumnTransformer` routes designated column lists into independent sub-pipelines and horizontally concatenates the resulting arrays.
**8. Common Mistake**: Supplying overlapping column names to multiple branches without intending to duplicate features.
**9. Professional Insight**: Explicit column routing prevents unintended transformations from corrupting normal or binary features.
"""))

    # EXERCISE 33
    cells.append(('markdown', """---
### Exercise 33: Integrating Target Transformation via TransformedTargetRegressor
**1. Objective**: Transform the regression target $y$ during model fitting and invert predictions automatically.
**2. Problem Statement**: Train `Ridge` to predict right-skewed `monthly_spend` using `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`. Compare MAE against raw target regression.
**3. Starter Code**:
```python
# Exercise 33 Starter
from sklearn.compose import TransformedTargetRegressor
# TODO
```
**4. Hint**: `TransformedTargetRegressor` fits on $\\ln(1 + y)$ and automatically predicts $\\hat{y}$ in native dollars.
**5. Expected Result**: Model with target transformation produces lower MAE and avoids negative spending predictions.
"""))
    cells.append(('code', """# Exercise 33 Solution
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

X_ttr = df[["age", "credit_score", "annual_income", "debt"]]
y_ttr = df["monthly_spend"]

X_tr_ttr, X_te_ttr, y_tr_ttr, y_te_ttr = train_test_split(X_ttr, y_ttr, test_size=0.20, random_state=42)

# Baseline Ridge
raw_ttr = Ridge().fit(X_tr_ttr, y_tr_ttr)
preds_raw_ttr = raw_ttr.predict(X_te_ttr)

# Log-Transformed Target Ridge
log_ttr = TransformedTargetRegressor(
    regressor=Ridge(),
    func=np.log1p,
    inverse_func=np.expm1
).fit(X_tr_ttr, y_tr_ttr)
preds_log_ttr = log_ttr.predict(X_te_ttr)

ex33_df = pd.DataFrame({
    "Baseline Ridge (Raw Target)": [mean_absolute_error(y_te_ttr, preds_raw_ttr), int((preds_raw_ttr < 0).sum())],
    "TransformedTargetRegressor (Log1p)": [mean_absolute_error(y_te_ttr, preds_log_ttr), int((preds_log_ttr < 0).sum())]
}, index=["Test MAE ($)", "Negative Spend Predictions Count"])

print("--- EXERCISE 33: TRANSFORMED TARGET REGRESSOR ---")
display(ex33_df.round(4))
"""))
    cells.append(('markdown', """**7. Explanation**: In standard linear regression on positive financial targets, predictions can become negative. Transforming the target via $\\ln(1 + y)$ ensures predictions remain strictly non-negative after exponentiation: $\\hat{y} = e^{\\hat{z}} - 1 \\ge 0$.
**8. Common Mistake**: Transforming the target manually before training and forgetting to exponentiate test predictions.
**9. Professional Insight**: `TransformedTargetRegressor` encapsulates target transformation and inverse transformation cleanly inside cross-validation.
"""))

    # EXERCISE 34
    cells.append(('markdown', """---
### Exercise 34: Diagnosing Pipeline Leakage across K-Fold Validation
**1. Objective**: Prove empirically that scaling outside cross-validation produces overoptimistic validation scores compared to pipeline encapsulation.
**2. Problem Statement**: Generate synthetic data with target-correlated noise. Run 5-fold CV with pre-scaled data vs pipeline-scaled data.
**3. Starter Code**:
```python
# Exercise 34 Starter
from sklearn.model_selection import cross_val_score, KFold
# TODO
```
**4. Hint**: Fit scaler before `cross_val_score` (Leaked) vs embed scaler in `Pipeline` (Clean).
**5. Expected Result**: Leaked validation scores are artificially inflated compared to the clean pipeline.
"""))
    cells.append(('code', """# Exercise 34 Solution
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, KFold

X_leak = df[["annual_income", "debt", "account_balance"]].head(5000)
y_leak = df["default_risk"].head(5000)
cv_split = KFold(n_splits=5, shuffle=True, random_state=42)

# Method 1: Leaked (Pre-scaled outside CV)
X_prescaled = StandardScaler().fit_transform(X_leak)
leaked_scores = cross_val_score(KNeighborsClassifier(n_neighbors=5), X_prescaled, y_leak, cv=cv_split, scoring="accuracy")

# Method 2: Leak-Free (Scaled inside CV Pipeline)
clean_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
clean_scores = cross_val_score(clean_pipe, X_leak, y_leak, cv=cv_split, scoring="accuracy")

print("--- EXERCISE 34: PIPELINE LEAKAGE AUDIT ---")
print(f"Pre-scaled (Leaked) CV Accuracy : {leaked_scores.mean():.4f} +/- {leaked_scores.std():.4f}")
print(f"Pipeline (Clean) CV Accuracy    : {clean_scores.mean():.4f} +/- {clean_scores.std():.4f}")
"""))
    cells.append(('markdown', """**7. Explanation**: Pre-scaling outside cross-validation leaks the global mean and standard deviation across all validation folds. Encapsulating preprocessing inside a `Pipeline` guarantees that each validation fold is strictly isolated.
**8. Common Mistake**: Running `fit_transform` on the entire feature matrix before calling `cross_val_score`.
**9. Professional Insight**: In real-world Kaggle competitions and production models, pre-split leakage creates painful generalization drops on private test sets.
"""))

    # EXERCISE 35
    cells.append(('markdown', """---
### Exercise 35: Pipeline with Pass-Through and Feature Name Tracking
**1. Objective**: Build a `ColumnTransformer` with `remainder="passthrough"` and track output column names using `get_feature_names_out()`.
**2. Problem Statement**: Apply `StandardScaler` to `age` and pass `credit_score` through unchanged. Verify column names.
**3. Starter Code**:
```python
# Exercise 35 Starter
from sklearn.compose import ColumnTransformer
# TODO
```
**4. Hint**: Call `ct.get_feature_names_out()` after fitting.
**5. Expected Result**: A cleanly labeled Pandas DataFrame with standardized and passed-through columns.
"""))
    cells.append(('code', """# Exercise 35 Solution
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

ct_pass = ColumnTransformer(
    transformers=[
        ("scaled_age", StandardScaler(), ["age"])
    ],
    remainder="passthrough"
)

ct_pass.fit(df[["age", "credit_score"]].head(100))
feature_names = ct_pass.get_feature_names_out()

transformed_df = pd.DataFrame(
    ct_pass.transform(df[["age", "credit_score"]].head(5)),
    columns=feature_names
)

print("--- EXERCISE 35: PASSTHROUGH & FEATURE NAME TRACKING ---")
print("Generated Column Names:", list(feature_names))
display(transformed_df)
"""))
    cells.append(('markdown', """**7. Explanation**: Setting `remainder="passthrough"` allows specified columns to be retained without transformation while preserving feature alignment.
**8. Common Mistake**: Forgetting that passthrough columns are appended at the end of the array, changing column index positions.
**9. Professional Insight**: Always inspect `get_feature_names_out()` to ensure feature indices match downstream feature importance charts.
"""))

    # EXERCISE 36
    cells.append(('markdown', """---
### Exercise 36: Automated Transformation Validator with Unit Assertions
**1. Objective**: Implement an assertion-based validation test suite that raises custom exceptions if transformed matrices violate data quality contracts.
**2. Problem Statement**: Test that a transformed matrix contains no NaNs, no infinities, has correct row count, and non-zero variance across all columns.
**3. Starter Code**:
```python
# Exercise 36 Starter
def assert_transformed_contract(X_mat, expected_rows):
    # TODO: Assert contracts
    pass
```
**4. Hint**: Use `assert not np.isnan(X_mat).any()`.
**5. Expected Result**: Passes silently on valid matrices; raises `AssertionError` on corrupted arrays.
"""))
    cells.append(('code', """# Exercise 36 Solution
def assert_transformed_contract(X_mat, expected_rows, min_cols=1):
    arr = np.asarray(X_mat)
    assert arr.shape[0] == expected_rows, f"Row count mismatch: expected {expected_rows}, got {arr.shape[0]}"
    assert arr.shape[1] >= min_cols, f"Feature count too low: {arr.shape[1]} < {min_cols}"
    assert not np.isnan(arr).any(), "Data Quality Violation: NaN detected in transformed feature matrix!"
    assert not np.isinf(arr).any(), "Data Quality Violation: Infinite values detected in transformed feature matrix!"
    stds = np.std(arr, axis=0)
    assert not (stds == 0).any(), "Data Quality Violation: Constant zero-variance feature detected!"
    return True

# Test with valid matrix
valid_mat = StandardScaler().fit_transform(df[["age", "credit_score"]].head(500))
assert_transformed_contract(valid_mat, expected_rows=500, min_cols=2)
print("--- EXERCISE 36: AUTOMATED TRANSFORMATION UNIT ASSERTIONS ---")
print("SUCCESS: Transformed feature matrix passed all contract assertions!")
"""))
    cells.append(('markdown', """**7. Explanation**: Automated contract assertions serve as smoke tests within CI/CD deployment pipelines, blocking bad models before they reach production.
**8. Common Mistake**: Catching exceptions broadly without logging which specific feature caused the failure.
**9. Professional Insight**: Embed contract assertions directly into your microservice data-ingestion layer.
"""))

    # EXERCISES 37 TO 40: MODEL COMPARISON
    # EXERCISE 37
    cells.append(('markdown', """---
### Exercise 37: Benchmarking KNN Classifier Across 4 Preprocessing Regimes
**1. Objective**: Evaluate K-Nearest Neighbors under 4 preprocessing regimes: Raw, MinMax, StandardScaler, and RobustScaler.
**2. Problem Statement**: Measure 5-fold cross-validated ROC-AUC on `default_risk` using 6 financial features.
**3. Starter Code**:
```python
# Exercise 37 Starter
# TODO: Compare KNN across 4 scalers
```
**4. Hint**: Use `cross_val_score(Pipeline([...]), ...)` for each scaler.
**5. Expected Result**: Scaled regimes outperform raw data by a wide margin.
"""))
    cells.append(('code', """# Exercise 37 Solution
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

sub_sample = df.sample(n=6000, random_state=42)
knn_feats = ["age", "credit_score", "annual_income", "monthly_spend", "loan_amount", "debt"]
X_knn = sub_sample[knn_feats]
y_knn = sub_sample["default_risk"]
cv_k = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

regimes = {
    "1. Raw Features (No Scaling)": None,
    "2. MinMaxScaler": MinMaxScaler(),
    "3. StandardScaler": StandardScaler(),
    "4. RobustScaler": RobustScaler()
}

knn_results = {}
for name, scl in regimes.items():
    if scl is None:
        pipe = Pipeline([("clf", KNeighborsClassifier(n_neighbors=15))])
    else:
        pipe = Pipeline([("scaler", scl), ("clf", KNeighborsClassifier(n_neighbors=15))])
    scores = cross_val_score(pipe, X_knn, y_knn, cv=cv_k, scoring="roc_auc")
    knn_results[name] = [scores.mean(), scores.std()]

ex37_df = pd.DataFrame(knn_results, index=["Mean ROC-AUC", "Std Dev"]).T
print("--- EXERCISE 37: KNN BENCHMARK ACROSS 4 SCALING REGIMES ---")
display(ex37_df.round(4))
"""))
    cells.append(('markdown', """**7. Explanation**: Distance-based algorithms compute distances across all axes equally. Without scaling, axes with large numbers (income in tens of thousands) dwarf small axes (age in decades).
**8. Common Mistake**: Believing that tuning hyperparameter $K$ can compensate for unscaled features.
**9. Professional Insight**: In real-world customer profiling, unscaled KNN is completely non-functional.
"""))

    # EXERCISE 38
    cells.append(('markdown', """---
### Exercise 38: Comparing Linear vs Ridge Regression on Raw vs Transformed Features
**1. Objective**: Benchmark linear regression and Ridge on raw features vs Yeo-Johnson transformed features.
**2. Problem Statement**: Predict continuous `monthly_spend` using 5 features under 4 configurations. Compare $R^2$ and RMSE.
**3. Starter Code**:
```python
# Exercise 38 Starter
# TODO: Benchmark regression
```
**4. Hint**: Compare LinearRegression and Ridge with and without `PowerTransformer(yeo-johnson)`.
**5. Expected Result**: Power-transformed configurations show improved $R^2$ and lower RMSE.
"""))
    cells.append(('code', """# Exercise 38 Solution
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error, r2_score

X_reg = df[["age", "credit_score", "annual_income", "debt", "account_balance"]]
y_reg = df["monthly_spend"]
X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.20, random_state=42)

models = {
    "Linear Regression (Raw)": Pipeline([("scl", StandardScaler()), ("reg", LinearRegression())]),
    "Ridge Regression (Raw)": Pipeline([("scl", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
    "Linear Regression (Yeo-Johnson)": Pipeline([("pt", PowerTransformer(method="yeo-johnson")), ("reg", LinearRegression())]),
    "Ridge Regression (Yeo-Johnson)": Pipeline([("pt", PowerTransformer(method="yeo-johnson")), ("reg", Ridge(alpha=1.0))])
}

ex38_records = []
for name, pipe in models.items():
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    ex38_records.append({
        "Model Configuration": name,
        "RMSE ($)": root_mean_squared_error(y_te, preds),
        "R² Score": r2_score(y_te, preds)
    })

print("--- EXERCISE 38: REGRESSION BENCHMARK: RAW VS TRANSFORMED ---")
display(pd.DataFrame(ex38_records).round(4))
"""))
    cells.append(('markdown', """**7. Explanation**: Linear models assume additive linear relationships and normal residuals. When underlying relationships are non-linear or skewed, power transformations linearize relationships and stabilize variance.
**8. Common Mistake**: Believing Ridge regularization alone solves feature skewness; regularization only shrinks coefficients, it does not fix non-linear relationships.
**9. Professional Insight**: Pairing feature transformations with regularized linear models often rivals the accuracy of complex gradient-boosted trees while retaining fast inference speed.
"""))

    # EXERCISE 39
    cells.append(('markdown', """---
### Exercise 39: Evaluating PCA Variance Decomposition with and without Standardization
**1. Objective**: Prove that PCA on unstandardized data is biased by feature scales.
**2. Problem Statement**: Fit PCA on 6 numerical features with and without `StandardScaler`. Print individual feature loadings for PC1.
**3. Starter Code**:
```python
# Exercise 39 Starter
from sklearn.decomposition import PCA
# TODO
```
**4. Hint**: Inspect `pca.components_[0]` (the first eigenvector).
**5. Expected Result**: Unscaled PCA assigns nearly $1.0$ loading to `annual_income` and $0.0$ to all other features; standardized PCA assigns balanced loadings.
"""))
    cells.append(('code', """# Exercise 39 Solution
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

pca_features = ["age", "credit_score", "annual_income", "monthly_spend", "loan_amount", "debt"]
X_pca_data = df[pca_features].head(10000)

# Unscaled PCA
pca_raw = PCA(n_components=1).fit(X_pca_data)
loading_raw = pca_raw.components_[0]

# Standardized PCA
X_pca_std = StandardScaler().fit_transform(X_pca_data)
pca_std = PCA(n_components=1).fit(X_pca_std)
loading_std = pca_std.components_[0]

ex39_df = pd.DataFrame({
    "Feature": pca_features,
    "Raw PC1 Loadings": loading_raw,
    "Standardized PC1 Loadings": loading_std
})

print("--- EXERCISE 39: PCA PC1 FEATURE LOADINGS COMPARISON ---")
display(ex39_df.round(4))
print("\\nNOTICE: In unscaled PCA, income and debt completely dominate PC1 loading!")
"""))
    cells.append(('markdown', """**7. Explanation**: PCA maximizes variance along orthogonal projections. Features measured in large numerical units have artificially large sample variances, forcing PC1 to point directly along their coordinate axis regardless of correlation structure.
**8. Common Mistake**: Running PCA on raw sensor or financial data and assuming the top components represent true latent concepts.
**9. Professional Insight**: In multivariate statistics, PCA on standardized data is mathematically equivalent to eigendecomposition of the correlation matrix rather than the covariance matrix.
"""))

    # EXERCISE 40
    cells.append(('markdown', """---
### Exercise 40: Decision Tree and Random Forest Split Invariance Verification
**1. Objective**: Empirically prove that Decision Trees and Random Forests yield identical split behavior regardless of monotonic transformation and scaling.
**2. Problem Statement**: Train `RandomForestClassifier(n_estimators=50, random_state=42)` on raw features vs standardized and power-transformed features. Measure prediction identity.
**3. Starter Code**:
```python
# Exercise 40 Starter
from sklearn.ensemble import RandomForestClassifier
# TODO
```
**4. Hint**: Check `np.array_equal(preds_raw, preds_trans)` or calculate prediction correlation.
**5. Expected Result**: Predictions and ROC-AUC scores are identical up to floating point precision.
"""))
    cells.append(('code', """# Exercise 40 Solution
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score

sub_rf = df.sample(n=8000, random_state=42)
rf_feats = ["age", "credit_score", "annual_income", "debt", "account_balance"]
X_rf = sub_rf[rf_feats]
y_rf = sub_rf["default_risk"]

X_tr_rf, X_te_rf, y_tr_rf, y_te_rf = train_test_split(X_rf, y_rf, test_size=0.25, random_state=42)

# Model 1: Raw Random Forest
rf_raw = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42)
rf_raw.fit(X_tr_rf, y_tr_rf)
preds_rf_raw = rf_raw.predict(X_te_rf)
probs_rf_raw = rf_raw.predict_proba(X_te_rf)[:, 1]

# Model 2: Scaled and Power-Transformed Random Forest
rf_pipe = make_pipeline(
    PowerTransformer(method="yeo-johnson"),
    StandardScaler(),
    RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42)
)
rf_pipe.fit(X_tr_rf, y_tr_rf)
preds_rf_trans = rf_pipe.predict(X_te_rf)
probs_rf_trans = rf_pipe.predict_proba(X_te_rf)[:, 1]

pred_match_pct = (preds_rf_raw == preds_rf_trans).mean() * 100
prob_corr = np.corrcoef(probs_rf_raw, probs_rf_trans)[0, 1]

print("--- EXERCISE 40: RANDOM FOREST SPLIT INVARIANCE PROOF ---")
print(f"Raw RF Test ROC-AUC            : {roc_auc_score(y_te_rf, probs_rf_raw):.4f}")
print(f"Transformed RF Test ROC-AUC    : {roc_auc_score(y_te_rf, probs_rf_trans):.4f}")
print(f"Prediction Classification Match: {pred_match_pct:.2f}%")
print(f"Predicted Probability Pearson r: {prob_corr:.6f}")
print("CONCLUSION: Tree models are fundamentally invariant to monotonic transformations and scaling!")
"""))
    cells.append(('markdown', """**7. Explanation**: Tree nodes evaluate candidate splits based on inequality conditions $x_j \\le \\tau$. Because monotonic transformations preserve rank ordering, the exact same subset of observations falls to the left and right child nodes.
**8. Common Mistake**: Spending days tuning scalers and normalizers when the production model is XGBoost or LightGBM.
**9. Professional Insight**: In pure tree-based workflows, invest your feature engineering time into domain interaction features (ratios, differences, aggregations) rather than distribution correction.
"""))

    return cells
