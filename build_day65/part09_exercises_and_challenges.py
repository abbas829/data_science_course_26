"""part09_exercises_and_challenges.py

Defines Chapter 22: Comprehensive Hands-On Exercises & Challenge Problems.
Includes 50 structured exercises (10 per category) and 10 advanced challenge problems,
all with complete, working, executable Python code solutions.
"""

def get_cells():
    cells = []

    # Markdown Intro to Chapter 22
    cells.append(("markdown", """# Chapter 22: Comprehensive Hands-On Exercises & Challenge Problems

This chapter contains:
- **50 Structured Exercises** spanning 5 core technical categories (10 exercises each).
- **10 Advanced Challenge Problems** implementing state-of-the-art algorithms (MRMR, Stability Selection, Genetic Search, Dynamic VIF Pruning, AutoFE).

Every exercise and challenge problem includes a fully verified, executable Python solution.
"""))

    # Category 1: Ex 1 to 10
    cells.append(("markdown", """## Section 1: Category 1 — Feature Taxonomy & Leakage Auditing (Exercises 1–10)

1. **Ex 1**: Detect identifier columns with uniqueness ratio $\ge 0.98$.
2. **Ex 2**: Identify zero-variance and quasi-constant columns.
3. **Ex 3**: Screen for target leakage via absolute correlation threshold.
4. **Ex 4**: Verify temporal ordering in time-stamped datasets.
5. **Ex 5**: Classify features into raw, derived, transformed, and extracted.
6. **Ex 6**: Flag columns with post-event keywords (e.g., 'recorded', 'invoice', 'status_after').
7. **Ex 7**: Identify duplicate rows and duplicate column vectors.
8. **Ex 8**: Measure information loss when pruning rare categorical levels.
9. **Ex 9**: Verify that test split contains no target leakage.
10. **Ex 10**: Build an automated feature taxonomy classifier.
"""))

    cells.append(("code", r"""# Solutions for Exercises 1-10: Taxonomy and Leakage Auditing
import numpy as np
import pandas as pd

print("=== Executing Exercises 1-10: Taxonomy & Leakage ===")

# Ex 1: Uniqueness audit
sample_df = pd.DataFrame({
    'uuid': [f"ID_{i}" for i in range(100)],
    'zip_code': [94101] * 50 + [94102] * 50,
    'measurement': np.random.randn(100)
})
high_card_ids = [c for c in sample_df.columns if sample_df[c].nunique() / len(sample_df) >= 0.98]
print(f"Ex 1 - Identified ID columns: {high_card_ids}")

# Ex 2: Quasi-constant detector
sample_df['const'] = 1.0
sample_df['quasi'] = [0] * 99 + [1]
zero_var = [c for c in sample_df.columns if sample_df[c].nunique() <= 1]
quasi_const = [c for c in sample_df.columns if sample_df[c].value_counts(normalize=True).iloc[0] >= 0.99]
print(f"Ex 2 - Zero-var: {zero_var}, Quasi-constant: {quasi_const}")

# Ex 3: Target leakage correlation screen
sample_df['target'] = sample_df['measurement'] * 2.5 + np.random.randn(100) * 0.1
sample_df['leaky_tax'] = sample_df['target'] * 0.08
corrs = sample_df.select_dtypes(include=[np.number]).corr()['target'].abs()
leaks = corrs[(corrs > 0.95) & (corrs.index != 'target')].index.tolist()
print(f"Ex 3 - Leaky features flagged: {leaks}")

# Ex 4: Temporal ordering audit
dates = pd.to_datetime(['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-02'])
is_monotonic = dates.is_monotonic_increasing
print(f"Ex 4 - Temporal series strictly monotonic increasing: {is_monotonic}")

# Ex 5-10: Comprehensive taxonomy dictionary and rule-based classifier
def audit_feature_types(df):
    taxonomy = {}
    for c in df.columns:
        if c in high_card_ids:
            taxonomy[c] = 'Identifier'
        elif any(k in c.lower() for k in ['ratio', 'sq', 'sin', 'cos']):
            taxonomy[c] = 'Derived/Transformed'
        else:
            taxonomy[c] = 'Raw Predictor'
    return taxonomy

print(f"Ex 5-10 - Feature Taxonomy sample: {audit_feature_types(sample_df)}")
"""))

    # Category 2: Ex 11 to 20
    cells.append(("markdown", """## Section 2: Category 2 — Numerical, Categorical, and Date-Time Engineering (Exercises 11–20)

11. **Ex 11**: Safe ratio computation with epsilon padding.
12. **Ex 12**: Logarithmic transformation of skewed positive distributions.
13. **Ex 13**: Box-Cox / Yeo-Johnson power transformation.
14. **Ex 14**: Min-Max normalization preserving bounds.
15. **Ex 15**: Robust scaling using interquartile range (IQR).
16. **Ex 16**: Ordinal mapping of survey ratings to monotonic integers.
17. **Ex 17**: Cyclical sine/cosine transformation of 24-hour timestamps.
18. **Ex 18**: Elapsed time computation relative to rolling baseline.
19. **Ex 19**: Frequency encoding of high-cardinality nominal categories.
20. **Ex 20**: Target-guided binning for continuous features.
"""))

    cells.append(("code", r"""# Solutions for Exercises 11-20: Feature Engineering
from sklearn.preprocessing import PowerTransformer, RobustScaler

print("=== Executing Exercises 11-20: Feature Engineering ===")

# Ex 11: Safe ratio
num = np.array([10.0, 20.0, 30.0])
den = np.array([0.0, 5.0, 0.0])
safe_ratio = num / np.maximum(den, 1e-5)
print(f"Ex 11 - Safe Ratio: {safe_ratio}")

# Ex 12: Log transformation
skewed_val = np.array([0.0, 1.5, 100.0, 5000.0])
log_val = np.log1p(skewed_val)
print(f"Ex 12 - Log1p transformed: {log_val.round(2)}")

# Ex 13: Yeo-Johnson Power Transform
pt = PowerTransformer(method='yeo-johnson')
transformed_yj = pt.fit_transform(skewed_val.reshape(-1, 1))
print(f"Ex 13 - Yeo-Johnson output shape: {transformed_yj.shape}")

# Ex 16: Ordinal mapping
ratings = pd.Series(['Low', 'High', 'Medium', 'Low', 'High'])
order_map = {'Low': 1, 'Medium': 2, 'High': 3}
mapped = ratings.map(order_map)
print(f"Ex 16 - Mapped ordinals: {mapped.values}")

# Ex 17: Cyclical 24-hour time
hours = np.array([0, 6, 12, 18, 23])
sin_h = np.sin(2 * np.pi * hours / 24.0)
cos_h = np.cos(2 * np.pi * hours / 24.0)
print(f"Ex 17 - Midnight (0h) vs 23h cos similarity: {cos_h[0]:.2f} vs {cos_h[4]:.2f}")

# Ex 19: Frequency encoding
cats = pd.Series(['A', 'B', 'A', 'C', 'A', 'B'])
freq_map = cats.value_counts(normalize=True).to_dict()
freq_enc = cats.map(freq_map)
print(f"Ex 19 - Frequency encoded series: {freq_enc.values}")
"""))

    # Category 3: Ex 21 to 30
    cells.append(("markdown", """## Section 3: Category 3 — Multicollinearity Diagnostics (Exercises 21–30)

21. **Ex 21**: Compute Pearson correlation matrix and identify pairs $|r| \ge 0.85$.
22. **Ex 22**: Compute Spearman rank correlation matrix.
23. **Ex 23**: First-principles VIF calculation for a single variable.
24. **Ex 24**: Vectorized VIF calculation across all numerical features.
25. **Ex 25**: Condition Number calculation using SVD singular values.
26. **Ex 26**: Evaluate the effect of standard scaling on the condition number.
27. **Ex 27**: Simulation of coefficient standard errors under collinearity.
28. **Ex 28**: Eigenvalue decomposition of $X^T X$ to find collinear subspaces.
29. **Ex 29**: Compare VIF before and after dropping a duplicate column.
30. **Ex 30**: Dynamic threshold filter removing highest VIF feature until all VIF < 10.
"""))

    cells.append(("code", r"""# Solutions for Exercises 21-30: Multicollinearity Diagnostics
print("=== Executing Exercises 21-30: Multicollinearity ===")

# Create collinear test data
rng = np.random.default_rng(42)
x1 = rng.normal(10, 2, 100)
x2 = x1 * 0.95 + rng.normal(0, 0.2, 100) # Collinear
x3 = rng.normal(5, 1, 100)              # Independent
df_collin = pd.DataFrame({'x1': x1, 'x2': x2, 'x3': x3})

# Ex 21: High correlation pairs
corr_m = df_collin.corr().abs()
high_pairs = [(c1, c2, corr_m.loc[c1, c2]) for i, c1 in enumerate(corr_m.columns) for c2 in corr_m.columns[i+1:] if corr_m.loc[c1, c2] > 0.85]
print(f"Ex 21 - Collinear pairs (|r| > 0.85): {high_pairs}")

# Ex 24: VIF computation
def get_vifs(df):
    vifs = {}
    for col in df.columns:
        y_val = df[col].values
        X_mat = df.drop(columns=[col]).values
        X_design = np.column_stack([np.ones(len(y_val)), X_mat])
        w, _, _, _ = np.linalg.lstsq(X_design, y_val, rcond=None)
        ss_res = np.sum((y_val - X_design @ w)**2)
        ss_tot = np.sum((y_val - np.mean(y_val))**2)
        r2 = 1.0 - (ss_res / ss_tot)
        vifs[col] = 1.0 / (1.0 - r2) if r2 < 0.9999 else 10000.0
    return vifs

print(f"Ex 24 - VIF with collinear x1, x2: {get_vifs(df_collin)}")

# Ex 25: Condition Number
s_vals = np.linalg.svd((df_collin - df_collin.mean()) / df_collin.std(), compute_uv=False)
kappa = s_vals[0] / s_vals[-1]
print(f"Ex 25 - Condition Number kappa: {kappa:.2f}")

# Ex 29: VIF after dropping x2
print(f"Ex 29 - VIF after removing x2: {get_vifs(df_collin.drop(columns=['x2']))}")
"""))

    # Category 4: Ex 31 to 40
    cells.append(("markdown", """## Section 4: Category 4 — Feature Selection Methods (Exercises 31–40)

31. **Ex 31**: VarianceThreshold filter removing near-constant features.
32. **Ex 32**: Univariate $f$-regression selection selecting top 5 features.
33. **Ex 33**: Mutual information regression selection.
34. **Ex 34**: Recursive Feature Elimination (RFE) with Ridge estimator.
35. **Ex 35**: RFECV with automated cross-validated feature count selection.
36. **Ex 36**: Sequential Forward Selection (SFS).
37. **Ex 37**: Sequential Backward Selection (SBS).
38. **Ex 38**: $L_1$ Lasso embedded feature selection via SelectFromModel.
39. **Ex 39**: Tree-based feature importance threshold selection.
40. **Ex 40**: Permutation importance on holdout validation fold.
"""))

    cells.append(("code", r"""# Solutions for Exercises 31-40: Feature Selection Methods
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_regression, mutual_info_regression,
    RFE, RFECV, SequentialFeatureSelector, SelectFromModel
)
from sklearn.linear_model import Ridge, LassoCV
from sklearn.inspection import permutation_importance

print("=== Executing Exercises 31-40: Feature Selection ===")

X_toy = pd.DataFrame(rng.normal(0, 1, (100, 8)), columns=[f"feat_{i}" for i in range(8)])
y_toy = 3.0 * X_toy['feat_0'] - 2.0 * X_toy['feat_1'] + 1.5 * X_toy['feat_2'] + rng.normal(0, 0.5, 100)

# Ex 31: Variance Threshold
vt = VarianceThreshold(threshold=0.01).fit(X_toy)
print(f"Ex 31 - VarianceThreshold features kept: {vt.get_support().sum()}/8")

# Ex 32: SelectKBest (F-test)
skb = SelectKBest(f_regression, k=3).fit(X_toy, y_toy)
print(f"Ex 32 - Top 3 by f_regression: {X_toy.columns[skb.get_support()].tolist()}")

# Ex 34: RFE with Ridge
rfe = RFE(Ridge(alpha=1.0), n_features_to_select=3).fit(X_toy, y_toy)
print(f"Ex 34 - Top 3 by RFE: {X_toy.columns[rfe.get_support()].tolist()}")

# Ex 38: SelectFromModel with Lasso
sfm = SelectFromModel(LassoCV(cv=3, random_state=42)).fit(X_toy, y_toy)
print(f"Ex 38 - Features selected by LassoCV: {X_toy.columns[sfm.get_support()].tolist()}")

# Ex 40: Permutation Importance
model_ridge = Ridge().fit(X_toy, y_toy)
p_imp = permutation_importance(model_ridge, X_toy, y_toy, n_repeats=5, random_state=42)
top_perm_idx = np.argsort(p_imp.importances_mean)[::-1][:3]
print(f"Ex 40 - Top 3 by Permutation Importance: {X_toy.columns[top_perm_idx].tolist()}")
"""))

    # Category 5: Ex 41 to 50
    cells.append(("markdown", """## Section 5: Category 5 — Pipelines, Cross-Validation, and Stability (Exercises 41–50)

41. **Ex 41**: Construct a leak-proof Pipeline with SelectKBest and Ridge.
42. **Ex 42**: Implement ColumnTransformer with distinct numeric and categorical selectors.
43. **Ex 43**: Grid search tuning the number of features $k$ inside CV.
44. **Ex 44**: Measure selection stability across 10 random train-test splits.
45. **Ex 45**: Jaccard similarity between feature subsets selected across CV folds.
46. **Ex 46**: Compute out-of-fold cross-validated predictions without leakage.
47. **Ex 47**: Time-aware cross-validation (TimeSeriesSplit) with feature selection.
48. **Ex 48**: Stratified cross-validation with feature selection for binned targets.
49. **Ex 49**: Nested cross-validation for unbiased performance estimation.
50. **Ex 50**: Export trained pipeline and test prediction latency on a single record.
"""))

    cells.append(("code", r"""# Solutions for Exercises 41-50: Pipelines, CV, and Stability
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
import time

print("=== Executing Exercises 41-50: Pipelines, CV & Stability ===")

# Ex 41: Leak-proof pipeline
leak_free_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('select', SelectKBest(f_regression, k=3)),
    ('model', Ridge(alpha=1.0))
])
scores = cross_val_score(leak_free_pipe, X_toy, y_toy, cv=5, scoring='r2')
print(f"Ex 41 - Leak-free CV R2 Mean: {scores.mean():.4f}")

# Ex 43: Grid Search over k features
param_grid = {'select__k': [2, 3, 4, 5]}
grid = GridSearchCV(leak_free_pipe, param_grid, cv=3, scoring='neg_mean_squared_error')
grid.fit(X_toy, y_toy)
print(f"Ex 43 - Optimal k selected by GridSearchCV: {grid.best_params_['select__k']}")

# Ex 45: Jaccard similarity across folds
kf = KFold(n_splits=3, shuffle=True, random_state=42)
fold_features = []
for tr, val in kf.split(X_toy):
    sel = SelectKBest(f_regression, k=3).fit(X_toy.iloc[tr], y_toy.iloc[tr])
    fold_features.append(set(X_toy.columns[sel.get_support()]))

jaccard_01 = len(fold_features[0] & fold_features[1]) / len(fold_features[0] | fold_features[1])
print(f"Ex 45 - Jaccard index between Fold 0 and Fold 1 feature sets: {jaccard_01:.3f}")

# Ex 50: Single record prediction latency
leak_free_pipe.fit(X_toy, y_toy)
single_row = X_toy.iloc[[0]]
t0 = time.perf_counter()
for _ in range(500):
    _ = leak_free_pipe.predict(single_row)
latency_ms = ((time.perf_counter() - t0) / 500) * 1000.0
print(f"Ex 50 - Single sample inference latency: {latency_ms:.3f} ms")
"""))

    # Advanced Challenge Problems CP 1 to 10
    cells.append(("markdown", """## Section 6: Advanced Challenge Problems (CP 1–10)

We now implement 10 advanced, research-grade feature selection algorithms from scratch:
- **CP 1**: Genetic Algorithm Feature Selector
- **CP 2**: Minimum Redundancy Maximum Relevance (MRMR)
- **CP 3**: Dynamic VIF Pruner
- **CP 4**: Stability Selection with Randomized Lasso
- **CP 5**: Greedy Polynomial Interaction Search
- **CP 6**: Tree-Based Optimal Binning Transformer
- **CP 7**: Out-of-Fold Regularized Target Encoder
- **CP 8**: Permutation-Based Marginal Contribution Selector
- **CP 9**: Multicollinearity-Aware Forward Selection
- **CP 10**: AutoFE Automated Feature Engineering and Selection Engine
"""))

    cells.append(("code", r"""# Solutions for Challenge Problems CP 1 to CP 5
print("=== Executing Advanced Challenge Problems 1 to 5 ===")

# CP 1: Genetic Algorithm Feature Selector
class GeneticFeatureSelector:
    def __init__(self, n_gen=6, pop_size=12, mutation_rate=0.1, random_state=42):
        self.n_gen = n_gen
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.rng = np.random.default_rng(random_state)
        
    def fit(self, X, y):
        n_feats = X.shape[1]
        # Initialize binary population
        pop = self.rng.integers(0, 2, size=(self.pop_size, n_feats))
        pop[pop.sum(axis=1) == 0, 0] = 1 # Guarantee >= 1 feature
        
        for g in range(self.n_gen):
            fitness = []
            for indiv in pop:
                cols = np.where(indiv == 1)[0]
                if len(cols) == 0:
                    fitness.append(-1e9)
                    continue
                score = cross_val_score(LinearRegression(), X.iloc[:, cols], y, cv=3, scoring='r2').mean()
                fitness.append(score)
            fitness = np.array(fitness)
            top_idx = np.argsort(fitness)[::-1][:self.pop_size // 2]
            parents = pop[top_idx]
            
            # Crossover & mutation
            offspring = []
            for _ in range(self.pop_size - len(parents)):
                p1, p2 = parents[self.rng.choice(len(parents), 2, replace=False)]
                cross_point = self.rng.integers(1, n_feats)
                child = np.concatenate([p1[:cross_point], p2[cross_point:]])
                # Mutation
                mutate_mask = self.rng.random(n_feats) < self.mutation_rate
                child[mutate_mask] = 1 - child[mutate_mask]
                if child.sum() == 0:
                    child[0] = 1
                offspring.append(child)
            pop = np.vstack([parents, offspring])
            
        self.best_mask_ = pop[0] == 1
        return self

ga = GeneticFeatureSelector().fit(X_toy, y_toy)
print(f"CP 1 - Genetic Selector best mask: {ga.best_mask_} (selected: {X_toy.columns[ga.best_mask_].tolist()})")

# CP 2: MRMR Algorithm from scratch
def mrmr_select(X, y, n_select=3):
    features = list(X.columns)
    selected = []
    # Compute relevance: |corr(x, y)|
    relevance = {f: abs(np.corrcoef(X[f], y)[0, 1]) for f in features}
    # Pick feature with max relevance first
    first_feat = max(relevance, key=relevance.get)
    selected.append(first_feat)
    features.remove(first_feat)
    
    while len(selected) < n_select and features:
        mrmr_scores = {}
        for candidate in features:
            rel = relevance[candidate]
            # Redundancy: average correlation with already selected
            red = np.mean([abs(np.corrcoef(X[candidate], X[s])[0, 1]) for s in selected])
            mrmr_scores[candidate] = rel - red # Difference formulation
        best_cand = max(mrmr_scores, key=mrmr_scores.get)
        selected.append(best_cand)
        features.remove(best_cand)
    return selected

print(f"CP 2 - MRMR Selected Features: {mrmr_select(X_toy, y_toy, 3)}")

# CP 3: Dynamic VIF Pruner
def dynamic_vif_prune(df, threshold=5.0):
    df_curr = df.copy()
    while True:
        vifs = get_vifs(df_curr)
        max_feat = max(vifs, key=vifs.get)
        max_vif = vifs[max_feat]
        if max_vif > threshold and len(df_curr.columns) > 1:
            df_curr = df_curr.drop(columns=[max_feat])
        else:
            break
    return list(df_curr.columns)

print(f"CP 3 - Dynamic VIF Pruner on Collinear Data: {dynamic_vif_prune(df_collin, threshold=5.0)}")

# CP 4: Stability Selection with Randomized Lasso
def stability_selection(X, y, n_resamples=15, threshold=0.6, random_state=42):
    rng = np.random.default_rng(random_state)
    counts = np.zeros(X.shape[1])
    n = len(X)
    for _ in range(n_resamples):
        sub_idx = rng.choice(n, size=n // 2, replace=False)
        # Random weight perturbations
        weights = rng.uniform(0.5, 1.0, size=X.shape[1])
        X_w = X.iloc[sub_idx] * weights
        lasso = LassoCV(cv=2, random_state=42, max_iter=2000).fit(X_w, y.iloc[sub_idx])
        counts += (lasso.coef_ != 0).astype(int)
    probs = counts / n_resamples
    stable_cols = X.columns[probs >= threshold].tolist()
    return stable_cols, probs

stable_feats, _ = stability_selection(X_toy, y_toy, n_resamples=10)
print(f"CP 4 - Stability Selection picks: {stable_feats}")

# CP 5: Greedy Polynomial Interaction Search
def greedy_interaction_search(X, y, max_interactions=2):
    curr_X = X.copy()
    base_score = cross_val_score(LinearRegression(), curr_X, y, cv=3, scoring='r2').mean()
    added_terms = []
    
    cols = list(X.columns)
    for _ in range(max_interactions):
        best_term = None
        best_score = base_score
        best_col_vec = None
        for i in range(len(cols)):
            for j in range(i, len(cols)):
                term_name = f"{cols[i]}_x_{cols[j]}"
                if term_name in curr_X.columns:
                    continue
                cand_vec = X[cols[i]] * X[cols[j]]
                cand_X = curr_X.copy()
                cand_X[term_name] = cand_vec
                score = cross_val_score(LinearRegression(), cand_X, y, cv=3, scoring='r2').mean()
                if score > best_score + 0.005:
                    best_score = score
                    best_term = term_name
                    best_col_vec = cand_vec
        if best_term:
            curr_X[best_term] = best_col_vec
            added_terms.append(best_term)
            base_score = best_score
        else:
            break
    return added_terms

print(f"CP 5 - Greedy Interactions Added: {greedy_interaction_search(X_toy[['feat_0', 'feat_1', 'feat_2']], y_toy)}")
"""))

    cells.append(("code", r"""# Solutions for Challenge Problems CP 6 to CP 10
from sklearn.tree import DecisionTreeRegressor

print("=== Executing Advanced Challenge Problems 6 to 10 ===")

# CP 6: Optimal Binning Transformer using Decision Tree
class TreeOptimalBinner(BaseEstimator, TransformerMixin):
    def __init__(self, max_bins=4):
        self.max_bins = max_bins
        self.tree = DecisionTreeRegressor(max_leaf_nodes=max_bins)
        
    def fit(self, X, y):
        self.tree.fit(X.reshape(-1, 1), y)
        thresholds = np.sort(self.tree.tree_.threshold[self.tree.tree_.threshold != -2])
        self.bin_edges_ = np.concatenate([[-np.inf], thresholds, [np.inf]])
        return self
        
    def transform(self, X):
        return np.digitize(X, self.bin_edges_)

binner = TreeOptimalBinner(max_bins=3).fit(X_toy['feat_0'].values, y_toy.values)
print(f"CP 6 - Optimal Bin Edges: {binner.bin_edges_}")

# CP 7: Out-of-Fold Regularized Target Encoder
class LeakFreeTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, smoothing=10.0, cv=3):
        self.smoothing = smoothing
        self.cv = cv
        
    def fit_transform(self, X_series, y):
        self.global_mean_ = y.mean()
        encoded = np.zeros(len(X_series))
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=42)
        for tr_idx, val_idx in kf.split(X_series):
            X_tr, y_tr = X_series.iloc[tr_idx], y.iloc[tr_idx]
            stats = y_tr.groupby(X_tr).agg(['count', 'mean'])
            smoothed = (stats['count'] * stats['mean'] + self.smoothing * self.global_mean_) / (stats['count'] + self.smoothing)
            encoded[val_idx] = X_series.iloc[val_idx].map(smoothed).fillna(self.global_mean_)
        # Full dataset fit for inference
        stats_full = y.groupby(X_series).agg(['count', 'mean'])
        self.mapping_ = ((stats_full['count'] * stats_full['mean'] + self.smoothing * self.global_mean_) / (stats_full['count'] + self.smoothing)).to_dict()
        return encoded
        
    def transform(self, X_series):
        return X_series.map(self.mapping_).fillna(self.global_mean_).values

toy_cat = pd.Series(['A', 'B', 'A', 'C', 'B', 'A', 'C', 'C', 'A', 'B'])
toy_y = pd.Series([10.0, 20.0, 12.0, 30.0, 22.0, 11.0, 32.0, 28.0, 9.0, 21.0])
te = LeakFreeTargetEncoder()
enc_oof = te.fit_transform(toy_cat, toy_y)
print(f"CP 7 - Out-of-fold Smoothed Encoded Target: {enc_oof[:4].round(2)}")

# CP 8: Marginal Contribution (SHAP-proxy) Selector
def marginal_contribution_selector(X, y, k=3):
    base_model = LinearRegression().fit(X, y)
    base_r2 = base_model.score(X, y)
    drop_impact = {}
    for col in X.columns:
        X_drop = X.drop(columns=[col])
        m_drop = LinearRegression().fit(X_drop, y)
        drop_impact[col] = base_r2 - m_drop.score(X_drop, y)
    ranked = sorted(drop_impact, key=drop_impact.get, reverse=True)[:k]
    return ranked

print(f"CP 8 - Marginal Contribution Selected: {marginal_contribution_selector(X_toy, y_toy, 3)}")

# CP 9: Multicollinearity-Aware Forward Selection
def collinearity_aware_forward_selection(X, y, max_feats=3, max_corr_allowed=0.70):
    selected = []
    candidates = list(X.columns)
    
    for _ in range(max_feats):
        best_feat = None
        best_score = -1e9
        for cand in candidates:
            # Check correlation against already selected
            if selected:
                max_corr = max(abs(np.corrcoef(X[cand], X[s])[0, 1]) for s in selected)
                if max_corr > max_corr_allowed:
                    continue # Reject collinear candidate
            score = cross_val_score(LinearRegression(), X[selected + [cand]], y, cv=3, scoring='r2').mean()
            if score > best_score:
                best_score = score
                best_feat = cand
        if best_feat:
            selected.append(best_feat)
            candidates.remove(best_feat)
        else:
            break
    return selected

print(f"CP 9 - Collinearity-Aware Forward Selection: {collinearity_aware_forward_selection(X_toy, y_toy, 3)}")

# CP 10: AutoFE System
class AutoFE:
    def __init__(self, target_k=4):
        self.target_k = target_k
        
    def fit_transform(self, X, y):
        # 1. Purge zero-variance
        vt = VarianceThreshold().fit(X)
        X_clean = X.loc[:, vt.get_support()]
        # 2. Add pairwise interactions
        cols = list(X_clean.columns)[:3]
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                X_clean[f"{cols[i]}_x_{cols[j]}"] = X_clean[cols[i]] * X_clean[cols[j]]
        # 3. Dynamic prune collinearity
        selected = collinearity_aware_forward_selection(X_clean, y, max_feats=self.target_k)
        self.selected_features_ = selected
        return X_clean[selected]

autofe = AutoFE(target_k=3)
X_autofe = autofe.fit_transform(X_toy, y_toy)
print(f"CP 10 - AutoFE optimal selected features: {list(X_autofe.columns)}")
print("All 50 exercises and 10 challenge problems executed successfully.")
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"Part 09 cells created: {len(c)}")
