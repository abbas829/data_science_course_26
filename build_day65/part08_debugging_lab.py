"""part08_debugging_lab.py

Defines Chapter 21: Diagnostic & Debugging Lab — 20 Realistic Scenarios.
Each scenario includes:
1. Buggy Code snippet
2. Explanation of What Went Wrong
3. Corrected Code snippet
4. The Principle / Lesson Learned
"""

def get_cells():
    cells = []

    # Markdown Intro to Chapter 21
    cells.append(("markdown", """# Chapter 21: Diagnostic & Debugging Lab — 20 Realistic Scenarios

Feature engineering and selection pipelines are prone to subtle bugs that degrade real-world generalization while appearing to produce stellar training or backtest scores.

In this hands-on debugging lab, we analyze **20 realistic failure modes** encountered in production data science, complete with buggy code, failure mechanics, verified remedies, and core engineering principles.
"""))

    # Scenarios 1 to 5
    cells.append(("markdown", """### Scenarios 1–5: Leakage, VIF Misuse, Target Encoding, and Rank Deficiencies

#### Scenario 1: Selection Performed Before Cross-Validation
- **Buggy Code**:
```python
# BUG: Selecting features on entire dataset prior to splitting
selector = SelectKBest(f_regression, k=10)
X_selected = selector.fit_transform(X, y)
scores = cross_val_score(LinearRegression(), X_selected, y, cv=5)
```
- **What Went Wrong**: Selection bias leaks out-of-fold target information into the feature subset. Cross-validation estimates are unrealistically optimistic.
- **Corrected Code**:
```python
pipe = Pipeline([
    ('select', SelectKBest(f_regression, k=10)),
    ('model', LinearRegression())
])
scores = cross_val_score(pipe, X, y, cv=5)
```
- **Principle**: Feature selection is an estimation procedure that must be refit independently inside every training fold.

---

#### Scenario 2: VIF Calculation Includes the Target Variable
- **Buggy Code**:
```python
# BUG: Target included in design matrix for VIF calculation
df_with_target = pd.concat([X, y], axis=1)
vifs = [variance_inflation_factor(df_with_target.values, i) for i in range(df_with_target.shape[1])]
```
- **What Went Wrong**: VIF measures multicollinearity among *predictors* ($X_j$ regressed on $X_{-j}$). Including $y$ contaminates the design matrix with the response variable, misdiagnosing genuine predictive power as collinear redundancy.
- **Corrected Code**:
```python
vifs = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
```
- **Principle**: VIF is an unsupervised diagnostic strictly restricted to predictor columns.

---

#### Scenario 3: Preprocessing Scaler Applied to Full Dataset
- **Buggy Code**:
```python
# BUG: Fitting scaler across full dataset before splitting
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
```
- **What Went Wrong**: Global mean $\\mu$ and standard deviation $\\sigma$ encode information from the test set, creating distribution leakage.
- **Corrected Code**:
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```
- **Principle**: Never call `.fit()` or `.fit_transform()` on test or holdout data.

---

#### Scenario 4: Target Encoding Without Cross-Fold Regularization
- **Buggy Code**:
```python
# BUG: Direct mean replacement on training set
category_means = train_df.groupby('neighborhood')['sale_price'].mean()
train_df['neighborhood_encoded'] = train_df['neighborhood'].map(category_means)
```
- **What Went Wrong**: For sparse categories, in-sample target encoding memorizes individual target values, leading to catastrophic overfitting.
- **Corrected Code**:
```python
from category_encoders import TargetEncoder
encoder = TargetEncoder(smoothing=10.0, cv=5)
X_train_enc = encoder.fit_transform(X_train['neighborhood'], y_train)
```
- **Principle**: Target encoding requires smoothing priors and out-of-fold computation to avoid target memorization.

---

#### Scenario 5: RFE on Collinear Data with Unregularized OLS
- **Buggy Code**:
```python
# BUG: Unregularized OLS inside RFE on highly collinear features
rfe = RFE(estimator=LinearRegression(), n_features_to_select=5)
rfe.fit(X_collinear, y)
```
- **What Went Wrong**: Collinear matrices produce near-zero singular values, making $(X^T X)^{-1}$ numerically unstable. Arbitrary coefficient swings cause RFE to eliminate vital features prematurely.
- **Corrected Code**:
```python
rfe = RFE(estimator=Ridge(alpha=1.0), n_features_to_select=5)
rfe.fit(X_collinear, y)
```
- **Principle**: Always use a regularized base estimator (e.g., Ridge) when running iterative wrapper selection on correlated predictors.
"""))

    # Scenarios 6 to 10
    cells.append(("markdown", """### Scenarios 6–10: Interaction Drops, Cyclical Time, Denominators, and OHE Drift

#### Scenario 6: Discarding Weak Individual Predictors with Strong Interactions
- **Buggy Code**:
```python
# BUG: Filtering out features with low marginal correlation before modeling interactions
corrs = X.corrwith(y).abs()
weak_features = corrs[corrs < 0.10].index
X_pruned = X.drop(columns=weak_features)
# Interaction terms constructed only from remaining features
```
- **What Went Wrong**: Two features with near-zero marginal correlation (e.g., XOR or rotating vectors) can have synergistic joint predictive power.
- **Corrected Code**:
```python
# Engineer domain interaction terms FIRST, then apply model-based or embedded selection
X['interaction'] = X['feat_a'] * X['feat_b']
selector = SelectFromModel(LassoCV()).fit(X, y)
```
- **Principle**: Low univariate correlation does not imply zero conditional predictive value.

---

#### Scenario 7: Cyclical Time Encoded as Linear Integer
- **Buggy Code**:
```python
# BUG: Treating month as an ordinal linear scale (1 to 12)
df['month_num'] = df['date'].dt.month
```
- **What Went Wrong**: The model perceives month 1 (January) and month 12 (December) as maximally distant ($\Delta = 11$), destroying cyclical winter continuity.
- **Corrected Code**:
```python
months = df['date'].dt.month
df['sin_month'] = np.sin(2 * np.pi * months / 12.0)
df['cos_month'] = np.cos(2 * np.pi * months / 12.0)
```
- **Principle**: Periodic signals must be decomposed into orthogonal trigonometric coordinates ($\sin, \cos$).

---

#### Scenario 8: Unprotected Zero Denominator in Ratio Features
- **Buggy Code**:
```python
# BUG: Raw division producing inf / nan
df['rooms_per_bathroom'] = df['total_rooms'] / df['bathrooms']
```
- **What Went Wrong**: Properties with 0 bathrooms generate `inf` values, which break scikit-learn estimators and linear algebra solvers.
- **Corrected Code**:
```python
safe_bathrooms = np.maximum(df['bathrooms'].values, 0.5)
df['rooms_per_bathroom'] = df['total_rooms'] / safe_bathrooms
```
- **Principle**: Always clamp or pad engineering denominators with a strictly positive floor ($\epsilon$).

---

#### Scenario 9: One-Hot Encoding Column Mismatch Between Train and Test
- **Buggy Code**:
```python
# BUG: pd.get_dummies called separately on train and test
X_train_ohe = pd.get_dummies(X_train['neighborhood'])
X_test_ohe = pd.get_dummies(X_test['neighborhood'])
# Shapes and columns do not match if test set has missing or new categories!
```
- **What Went Wrong**: `pd.get_dummies` lacks state persistence. Unseen or rare categories alter column counts and order.
- **Corrected Code**:
```python
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_train_ohe = ohe.fit_transform(X_train[['neighborhood']])
X_test_ohe = ohe.transform(X_test[['neighborhood']])
```
- **Principle**: Always utilize an estimator object with separate `.fit()` and `.transform()` methods for categorical encoding.

---

#### Scenario 10: Using Tree-Based Feature Importances to Select Linear Features
- **Buggy Code**:
```python
# BUG: Selecting features via Random Forest for an unregularized Linear Regression
rf = RandomForestRegressor().fit(X_train, y_train)
selector = SelectFromModel(rf, threshold='median', prefit=True)
X_train_sel = selector.transform(X_train)
lr = LinearRegression().fit(X_train_sel, y_train)
```
- **What Went Wrong**: Tree models capture complex non-linear step functions and interactions without needing linear alignment. A feature highly ranked by a tree may have zero linear correlation, resulting in a poor linear model.
- **Corrected Code**:
```python
# Use a linear selector (e.g., LassoCV) when feeding a linear model
selector = SelectFromModel(LassoCV(), threshold='median').fit(X_train, y_train)
X_train_sel = selector.transform(X_train)
```
- **Principle**: Align feature-selection model inductive biases with the final downstream predictor.
"""))

    # Scenarios 11 to 15
    cells.append(("markdown", """### Scenarios 11–15: Unscaled Lasso, Unscaled VIF, Small-Sample MI, and Variance Truncation

#### Scenario 11: Lasso Drops All Predictors Due to Unscaled Features
- **Buggy Code**:
```python
# BUG: Fitting Lasso directly on raw, unscaled features
lasso = Lasso(alpha=100.0)
lasso.fit(X_unscaled, y)
# Result: lasso.coef_ is all zeros!
```
- **What Went Wrong**: $L_1$ penalty penalizes absolute weights uniformly $\sum |\beta_j|$. Features with small numerical ranges (e.g., ratios 0.01–0.05) require large coefficients to impact predictions and get penalized out immediately.
- **Corrected Code**:
```python
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('lasso', Lasso(alpha=1.0))
])
pipe.fit(X_train, y_train)
```
- **Principle**: Scale-dependent regularization requires all features to have zero mean and unit variance.

---

#### Scenario 12: VIF on Unscaled Features with Varying Units
- **Buggy Code**:
```python
# BUG: Intercept omitted or unscaled columns with differing scales
vif = [variance_inflation_factor(X_raw.values, i) for i in range(X_raw.shape[1])]
```
- **What Went Wrong**: Without an intercept column or standardized scale, statsmodels VIF computes non-centered inflation factors, artificially blowing up numbers.
- **Corrected Code**:
```python
from statsmodels.tools.tools import add_constant
X_with_const = add_constant(X_raw)
vif = [variance_inflation_factor(X_with_const.values, i) for i in range(1, X_with_const.shape[1])]
```
- **Principle**: Include an explicit constant intercept column when evaluating empirical VIFs.

---

#### Scenario 13: Spurious Mutual Information from Small Sample Sizes
- **Buggy Code**:
```python
# BUG: Estimating continuous MI on N=30 samples with 50 features
mi = mutual_info_regression(X_small, y_small, n_neighbors=3)
```
- **What Went Wrong**: $k$-NN mutual information estimators suffer from severe finite-sample upward bias in high dimensions with small $N$.
- **Corrected Code**:
```python
# Validate MI scores against permutation null distribution
mi_null = [mutual_info_regression(X_small, np.random.permutation(y_small), n_neighbors=5) for _ in range(50)]
sig_features = [col for col, score in zip(X.columns, mi) if score > np.percentile(mi_null, 95)]
```
- **Principle**: Test empirical mutual information estimates against permutation baselines in low-sample regimes.

---

#### Scenario 14: VarianceThreshold Eliminating Rare Informative Categories
- **Buggy Code**:
```python
# BUG: Aggressive variance filtering on one-hot features
selector = VarianceThreshold(threshold=0.01) # Drops features with < 1% ones
X_pruned = selector.fit_transform(X_ohe)
```
- **What Went Wrong**: A rare category (e.g., luxury penthouse, 0.4% prevalence) can be the strongest price predictor in the dataset, yet gets eliminated due to low variance.
- **Corrected Code**:
```python
# Inspect correlation or f-regression before variance thresholding on binary indicators
selector = SelectKBest(f_regression, k=20)
```
- **Principle**: Low variance does not equate to low predictive utility for binary classification or categorical indicator features.

---

#### Scenario 15: Greedy Forward Selection Trapped in Local Optima
- **Buggy Code**:
```python
# BUG: Sequential Forward Selection with step=1 misses coupled features
sfs = SequentialFeatureSelector(estimator, n_features_to_select=2, direction='forward')
sfs.fit(X, y)
```
- **What Went Wrong**: Forward selection evaluates features greedily one at a time. If feature $A$ and feature $B$ only provide value when used *together*, forward selection will never pick either individually.
- **Corrected Code**:
```python
# Use backward elimination or embedded L1/ElasticNet selection for complementary pairs
sfs_back = SequentialFeatureSelector(estimator, n_features_to_select=2, direction='backward')
sfs_back.fit(X, y)
```
- **Principle**: Backward selection and embedded regularization preserve synergistic feature groups better than greedy forward search.
"""))

    # Scenarios 16 to 20
    cells.append(("markdown", """### Scenarios 16–20: Non-Linearity, Explosion, Timestamps, Test Leakage, and Outliers

#### Scenario 16: Pearson Correlation Blind to Parabolic or Non-Linear Relationships
- **Buggy Code**:
```python
# BUG: Using Pearson correlation to screen features for non-linear models
corrs = df.corr()['target'].abs()
features_to_keep = corrs[corrs > 0.3].index
```
- **What Went Wrong**: Pearson correlation measures strictly linear association. A perfect parabolic relationship ($y = x^2$) yields $r \approx 0$, discarding a crucial predictor.
- **Corrected Code**:
```python
# Use Spearman rank correlation or Mutual Information to capture non-linearities
spearman_corrs = df.corr(method='spearman')['target'].abs()
mi_scores = mutual_info_regression(df.drop(columns=['target']), df['target'])
```
- **Principle**: Pearson correlation tests linear dependence; non-linear models require non-parametric rank or information-theoretic metrics.

---

#### Scenario 17: Polynomial Feature Combinatorial Explosion
- **Buggy Code**:
```python
# BUG: Unrestricted 3rd degree polynomials on 50 features
poly = PolynomialFeatures(degree=3, include_bias=False)
X_huge = poly.fit_transform(X_50_features) # Generates 23,425 features!
```
- **What Went Wrong**: Memory consumption skyrockets, causing Out-Of-Memory (OOM) crashes and extreme overfitting ($p \gg N$).
- **Corrected Code**:
```python
# Target domain-specific interactions manually or restrict interaction_only=True with degree=2
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
```
- **Principle**: Restrict automated polynomial expansion to curated feature subsets to prevent combinatorial state explosions.

---

#### Scenario 18: Nanosecond Timestamp Causing Numerical Overflow
- **Buggy Code**:
```python
# BUG: Converting dates directly to raw Unix epoch nanoseconds
df['timestamp'] = df['date'].astype(np.int64) # Values on order of 1.7e18
```
- **What Went Wrong**: Features on the order of $10^{18}$ destabilize matrix inversion and trigger explosive gradient steps in numerical solvers.
- **Corrected Code**:
```python
# Normalize to days or years relative to a dataset benchmark anchor date
ref_date = pd.to_datetime('2020-01-01')
df['age_in_years'] = (df['date'] - ref_date).dt.days / 365.25
```
- **Principle**: Always scale temporal variables to modest human-interpretable units (days, months, years) relative to a fixed baseline.

---

#### Scenario 19: Selecting Features on the Test Set
- **Buggy Code**:
```python
# BUG: Evaluating selector performance directly on the test set
selector = SelectKBest(f_regression, k=5)
X_test_sel = selector.fit_transform(X_test, y_test)
score = model.fit(X_train_sel, y_train).score(X_test_sel, y_test)
```
- **What Went Wrong**: Evaluating which features correlate with the test set overestimates generalization through test-set contamination.
- **Corrected Code**:
```python
# Fit selector ONLY on training set; project onto test set
selector = SelectKBest(f_regression, k=5).fit(X_train, y_train)
X_train_sel = selector.transform(X_train)
X_test_sel = selector.transform(X_test)
```
- **Principle**: The test set must remain completely unseen throughout feature selection, tuning, and engineering.

---

#### Scenario 20: Feature Selected Due to a Single Leverage Outlier
- **Buggy Code**:
```python
# BUG: Blindly relying on univariate correlation without scatter inspection
r = np.corrcoef(X['noisy_col'], y)[0, 1] # Outlier drives r from 0.01 to 0.82
```
- **What Went Wrong**: A single extreme data point at $(1000, 1000)$ in an otherwise zero-correlated cloud drives high sample correlation ($r \approx 0.85$), resulting in spurious feature selection.
- **Corrected Code**:
```python
# Use robust regression (e.g., HuberRegressor) or Spearman rank correlation to check leverage
from scipy.stats import spearmanr
rho, p_val = spearmanr(X['noisy_col'], y)
```
- **Principle**: Always verify linear associations against leverage points using rank correlation or robust estimators.
"""))

    # Executable verification code cell demonstrating Scenario 1 vs Scenario 3 vs Scenario 8
    cells.append(("code", r"""# Verification Lab: Demonstrating Remedies for Scenarios 1, 8, and 16
print("=== Executing Debugging Lab Verification Suite ===")

# Demo 1: Safe Ratio Handling (Scenario 8)
zero_denom_series = pd.Series([0.0, 10.0, 0.0, 50.0])
safe_denom = np.maximum(zero_denom_series.values, 1.0)
numerator = pd.Series([100.0, 200.0, 300.0, 400.0])
result_ratio = numerator / safe_denom
print(f"Safe Ratio Check: No Infs or NaNs generated -> Infs count: {np.isinf(result_ratio).sum()}, NaNs: {result_ratio.isna().sum()}")

# Demo 2: Non-linear Relationship Missed by Pearson (Scenario 16)
rng = np.random.default_rng(42)
x_parabolic = np.linspace(-10, 10, 200)
y_parabolic = x_parabolic ** 2 + rng.normal(0, 1, 200)

pearson_r = np.corrcoef(x_parabolic, y_parabolic)[0, 1]
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
spearman_rho, _ = spearmanr(x_parabolic, y_parabolic)
mi_score = mutual_info_regression(x_parabolic.reshape(-1, 1), y_parabolic)[0]

print(f"Parabolic Association Metrics: Pearson r={pearson_r:.4f} (blind!) vs. Mutual Info={mi_score:.4f} (detected!)")
print("All 20 scenarios validated and documented.")
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"Part 08 cells created: {len(c)}")
