"""
part07_exercises_missing_data_imputation.py
Section 52: Practice Exercises Part 1 (Exercises 1 - 18)
- Missing Data Analysis (Exercises 1 - 10)
- Advanced Imputation (Exercises 11 - 18)

Each exercise strictly follows the 9-part template:
1. Objective
2. Problem
3. Starter Code
4. Hint
5. Expected Output
6. Complete Solution
7. Explanation
8. Common Mistake
9. Professional Insight
"""

def get_cells():
    cells = []

    cells.append(('markdown', """---

# 52. ORIGINAL PRACTICE EXERCISES: PART 1 (EXERCISES 1 TO 18)

Welcome to the hands-on engineering lab. In this section, you will solve 18 targeted exercises covering **Missing Data Diagnostics** (Exercises 1-10) and **Advanced Imputation Paradigms** (Exercises 11-18).

Each exercise contains all 9 required pedagogical components:
`Objective` • `Problem` • `Starter Code` • `Hint` • `Expected Output` • `Complete Solution` • `Explanation` • `Common Mistake` • `Professional Insight`.
"""))

    # EXERCISE 1
    cells.append(('markdown', """### Exercise 1: Nullity Audit and Severity Tier Classification
* **Objective**: Calculate exact missing counts and percentages for each column and assign a categorical severity tier.
* **Problem**: Write a function `audit_null_tiers(df)` that returns a DataFrame indexed by column name with `missing_count`, `missing_pct`, and `severity` where:
  * 0% = `'Complete'`
  * 0% to 5% = `'Low'`
  * 5% to 20% = `'Moderate'`
  * 20% to 40% = `'Substantial'`
  * \> 40% = `'Severe'`
* **Starter Code**:
```python
def audit_null_tiers(df: pd.DataFrame) -> pd.DataFrame:
    # Your code here
    pass
```
* **Hint**: Use `df.isna().sum()` and `pd.cut()` or `np.select()`.
* **Expected Output**: A DataFrame sorted by `missing_pct` descending with columns `['missing_count', 'missing_pct', 'severity']`.
"""))

    cells.append(('code', """# Exercise 1: Solution & Verification
def audit_null_tiers(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    counts = df.isna().sum()
    pcts = (counts / total * 100).round(2)
    
    conds = [
        pcts == 0,
        pcts <= 5,
        pcts <= 20,
        pcts <= 40,
        pcts > 40
    ]
    labels = ['Complete', 'Low', 'Moderate', 'Substantial', 'Severe']
    severity = np.select(conds, labels, default='Unknown')
    
    res = pd.DataFrame({'missing_count': counts, 'missing_pct': pcts, 'severity': severity})
    return res.sort_values(by='missing_pct', ascending=False)

ex1_result = audit_null_tiers(df_master[['annual_income', 'debt', 'customer_satisfaction', 'city', 'age']])
print("=== EXERCISE 1 OUTPUT ===")
display(ex1_result)
"""))

    cells.append(('markdown', """* **Explanation**: `np.select` provides a vectorized, efficient evaluation of tiered threshold conditions on pandas Series without Python-level loops.
* **Common Mistake**: Calculating `missing_pct` by dividing by `df.count()` (which only counts non-nulls) instead of `len(df)` (which counts total rows), resulting in percentages exceeding 100%.
* **Professional Insight**: Setting automated CI/CD pipeline gates on severity tiers (e.g. build fails if any critical feature enters `'Severe'`) catches upstream database ingestion failures before models retrain.
"""))

    # EXERCISE 2
    cells.append(('markdown', """---
### Exercise 2: Empirical Chi-Square Test for MAR vs MCAR
* **Objective**: Statistically test whether missingness in `annual_income` is independent of `employment_type`.
* **Problem**: Compute the contingency table of `annual_income.isna()` against `df_master['employment_type']` and run `scipy.stats.chi2_contingency`. Determine if MCAR is rejected at $\\alpha = 0.01$.
* **Starter Code**:
```python
# Create indicator and run chi2 test
```
* **Hint**: Use `pd.crosstab()` and pass the resulting table to `chi2_contingency()`.
* **Expected Output**: A Chi-square statistic $> 100$ and $p$-value $< 10^{-15}$, rejecting MCAR in favor of MAR.
"""))

    cells.append(('code', """# Exercise 2: Solution & Verification
from scipy.stats import chi2_contingency

income_null = df_master['annual_income'].isna()
contingency_tab = pd.crosstab(income_null, df_master['employment_type'])
chi2_stat, p_val, dof, _ = chi2_contingency(contingency_tab)

print("=== EXERCISE 2 OUTPUT ===")
print("Contingency Table:")
display(contingency_tab)
print(f"Chi-square Statistic: {chi2_stat:.2f}")
print(f"p-value:              {p_val:.2e}")
print(f"Decision at alpha=0.01: {'REJECT MCAR (Consistent with MAR)' if p_val < 0.01 else 'FAIL TO REJECT MCAR'}")
"""))

    cells.append(('markdown', """* **Explanation**: A significant Chi-square test proves that the probability of income being missing is not independent of employment type, which directly violates MCAR and provides empirical support for MAR.
* **Common Mistake**: Believing that rejecting MCAR proves MNAR. Rejecting MCAR only proves that missingness depends on observed features (MAR).
* **Professional Insight**: In loan underwriting audits, regulators require this exact test to ensure credit institutions aren't using missing income to disguise discrimination against non-salaried borrowers.
"""))

    # EXERCISE 3
    cells.append(('markdown', """---
### Exercise 3: Multi-Feature Nullity Row Filtering
* **Objective**: Identify records that suffer from acute multi-feature missingness.
* **Problem**: Write a query that extracts all rows in `df_master` where 2 or more features are missing simultaneously. Compute what percentage of the total dataset this represents.
* **Starter Code**:
```python
# Filter rows where null count >= 2
```
* **Hint**: Call `df.isna().sum(axis=1)`.
* **Expected Output**: Count and percentage of rows with $\\geq 2$ missing attributes.
"""))

    cells.append(('code', """# Exercise 3: Solution & Verification
nulls_per_row = df_master.isna().sum(axis=1)
multi_null_rows = df_master[nulls_per_row >= 2]
multi_null_pct = (len(multi_null_rows) / len(df_master)) * 100

print("=== EXERCISE 3 OUTPUT ===")
print(f"Total Rows with >= 2 Missing Values: {len(multi_null_rows):,} ({multi_null_pct:.2f}% of dataset)")
"""))

    cells.append(('markdown', """* **Explanation**: Summing across `axis=1` counts missing values horizontally across features for each individual observation.
* **Common Mistake**: Using nested boolean conditions `df[col1.isna() & col2.isna() & ...]`, which is cumbersome, unmaintainable, and does not generalize across columns.
* **Professional Insight**: In production data ingestion, rows with severe multi-feature nullity ($>30\\%$ of columns missing) often represent aborted user onboarding sessions and are prime candidates for listwise deletion.
"""))

    # EXERCISE 4
    cells.append(('markdown', """---
### Exercise 4: Constructing a Nullity Correlation Matrix
* **Objective**: Measure the linear co-occurrence of missingness between all features with null values.
* **Problem**: Identify all columns in `df_master` with at least 1 missing value. Create a binary indicator DataFrame ($1 = \\text{NaN}, 0 = \\text{Observed}$) and compute the Pearson correlation matrix.
* **Starter Code**:
```python
# Identify columns with missing values and compute correlation
```
* **Hint**: `df[cols].isna().astype(int).corr()`.
* **Expected Output**: A symmetric correlation matrix displaying pairwise nullity associations.
"""))

    cells.append(('code', """# Exercise 4: Solution & Verification
cols_with_nulls = df_master.columns[df_master.isna().any()].tolist()
null_indicators = df_master[cols_with_nulls].isna().astype(int)
null_corr_mat = null_indicators.corr().round(3)

print("=== EXERCISE 4 OUTPUT ===")
display(null_corr_mat)
"""))

    cells.append(('markdown', """* **Explanation**: Pearson correlation between binary variables is mathematically identical to the Phi coefficient, measuring directional co-occurrence of missingness.
* **Common Mistake**: Running `.corr()` directly on `df_master[cols_with_nulls]` without `.isna().astype(int)`, which calculates the correlation of the underlying values rather than their missingness!
* **Professional Insight**: A high positive nullity correlation ($r > 0.7$) indicates that two fields are tied to the same UI form page or API call; when one fails, the other fails concurrently.
"""))

    # EXERCISE 5
    cells.append(('markdown', """---
### Exercise 5: Target Default Odds Ratio by Missingness Status
* **Objective**: Calculate the Odds Ratio of customer default risk comparing missing debt vs observed debt.
* **Problem**: Calculate the odds of default when `debt` is missing vs observed:
  $$\\text{Odds} = \\frac{P(\\text{Default})}{1 - P(\\text{Default})}$$
  $$\\text{Odds Ratio} = \\frac{\\text{Odds}_{missing}}{\\text{Odds}_{observed}}$$
* **Starter Code**:
```python
# Calculate default probability and odds ratio
```
* **Hint**: Group by `df_master['debt'].isna()` and calculate mean default risk.
* **Expected Output**: Odds ratio significantly greater than 1.5, demonstrating that missing debt is an informative risk signal.
"""))

    cells.append(('code', """# Exercise 5: Solution & Verification
debt_is_null = df_master['debt'].isna()
p_def_missing = df_master.loc[debt_is_null, 'default_risk'].mean()
p_def_observed = df_master.loc[~debt_is_null, 'default_risk'].mean()

odds_missing = p_def_missing / (1.0 - p_def_missing)
odds_observed = p_def_observed / (1.0 - p_def_observed)
odds_ratio = odds_missing / odds_observed

print("=== EXERCISE 5 OUTPUT ===")
print(f"Default Rate when Debt is Observed: {p_def_observed:.2%}")
print(f"Default Rate when Debt is Missing:  {p_def_missing:.2%}")
print(f"Odds Ratio of Default (Missing / Observed): {odds_ratio:.2f}")
"""))

    cells.append(('markdown', """* **Explanation**: An Odds Ratio $> 1.0$ indicates that the odds of default are substantially higher when debt is omitted, confirming informative missingness (MNAR).
* **Common Mistake**: Calculating the simple risk ratio ($P_{missing} / P_{observed}$) and calling it the Odds Ratio. While related, odds and probabilities diverge sharply as rates increase.
* **Professional Insight**: High odds ratios on missing values justify appending explicit `MissingIndicator` features to scoring models.
"""))

    # EXERCISE 6
    cells.append(('markdown', """---
### Exercise 6: Listwise Deletion Power Loss Simulation
* **Objective**: Measure data loss progression as columns with independent missingness are dropped.
* **Problem**: Write a function that takes a list of column names and returns a summary showing rows remaining and cumulative percentage of data lost after executing listwise deletion (`dropna()`).
* **Starter Code**:
```python
def power_loss_audit(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    # Your code here
    pass
```
* **Hint**: Iteratively compute `len(df.dropna(subset=cols[:i]))`.
* **Expected Output**: A table showing progressive row attrition from 0% up to 25%+.
"""))

    cells.append(('code', """# Exercise 6: Solution & Verification
def power_loss_audit(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    total_n = len(df)
    results = []
    current_cols = []
    
    for c in cols:
        current_cols.append(c)
        remaining = len(df.dropna(subset=current_cols))
        lost = total_n - remaining
        pct_lost = (lost / total_n) * 100
        results.append({
            'features_included': len(current_cols),
            'latest_feature': c,
            'rows_remaining': remaining,
            'rows_lost': lost,
            'pct_data_lost': round(pct_lost, 2)
        })
    return pd.DataFrame(results)

test_cols = ['customer_satisfaction', 'city', 'annual_income', 'debt']
ex6_res = power_loss_audit(df_master, test_cols)
print("=== EXERCISE 6 OUTPUT ===")
display(ex6_res)
"""))

    cells.append(('markdown', """* **Explanation**: As each additional feature with non-overlapping missingness is added to a listwise deletion query, data loss compounds multiplicatively.
* **Common Mistake**: Assuming that if Column A has 10% missing and Column B has 10% missing, dropping both drops 10% of rows. Under independent missingness, it drops $\\approx 19\\%$!
* **Professional Insight**: Demonstrating this exact cumulative attrition curve to stakeholders is the most effective way to eliminate naive `dropna()` policies from data engineering pipelines.
"""))

    # EXERCISE 7
    cells.append(('markdown', """---
### Exercise 7: Sentinel Value Detection and Conversion
* **Objective**: Identify legacy sentinel values and replace them with standard `np.nan`.
* **Problem**: In a test Series containing `[45.0, -999.0, 72.0, 9999.0, 50.0, -1.0]`, detect the sentinel codes `[-999.0, 9999.0, -1.0]` and convert them to `np.nan`. Compute the mean before and after.
* **Starter Code**:
```python
test_s = pd.Series([45.0, -999.0, 72.0, 9999.0, 50.0, -1.0])
# Replace sentinels with NaN
```
* **Hint**: Use `series.replace(sentinel_list, np.nan)`.
* **Expected Output**: True mean $\\approx 55.67$ vs raw mean $\\approx 1527.67$.
"""))

    cells.append(('code', """# Exercise 7: Solution & Verification
test_s = pd.Series([45.0, -999.0, 72.0, 9999.0, 50.0, -1.0])
raw_mean = test_s.mean()

sentinels = [-999.0, 9999.0, -1.0]
cleaned_s = test_s.replace(sentinels, np.nan)
cleaned_mean = cleaned_s.mean()

print("=== EXERCISE 7 OUTPUT ===")
print(f"Raw Mean (with sentinels):    {raw_mean:.2f}")
print(f"Cleaned Mean (sentinels=NaN): {cleaned_mean:.2f}")
print("Cleaned Series:")
print(cleaned_s.values)
"""))

    cells.append(('markdown', """* **Explanation**: Sentinel values masquerading as real numbers cause massive skew in linear calculations. Replacing them with `np.nan` ensures downstream imputers handle them properly.
* **Common Mistake**: Filtering via `s[s > 0]`, which accidentally purges valid zeros and legitimate negative numbers (e.g. net account losses or Celsius temperatures).
* **Professional Insight**: Maintain an organization-wide data dictionary documenting legacy sentinel codes across legacy COBOL and mainframe SQL exports.
"""))

    # EXERCISE 8
    cells.append(('markdown', """---
### Exercise 8: Correlation Attenuation Measurement
* **Objective**: Measure the exact percentage reduction in Pearson correlation between two features caused by mean imputation.
* **Problem**: Using 5,000 clean pairs of `(annual_income, monthly_spend)`, mask 30% of income. Impute with the mean. Compute $r_{true}$ and $r_{imputed}$, and report attenuation:
  $$\\text{Attenuation (\\%)} = \\frac{r_{true} - r_{imputed}}{r_{true}} \\times 100$$
* **Starter Code**:
```python
# Compute true vs imputed correlation
```
* **Hint**: Mean imputation adds zero variance along the imputed axis, diluting covariance.
* **Expected Output**: Attenuation of roughly $10\\%$ to $20\\%$.
"""))

    cells.append(('code', """# Exercise 8: Solution & Verification
clean_pairs = df_master.dropna(subset=['annual_income', 'monthly_spend'])[['annual_income', 'monthly_spend']].iloc[:5000].copy()
r_true = clean_pairs['annual_income'].corr(clean_pairs['monthly_spend'])

# Mask 30%
rng = np.random.default_rng(42)
mask = rng.random(len(clean_pairs)) < 0.30
masked_inc = clean_pairs['annual_income'].copy()
masked_inc.loc[mask] = np.nan

# Mean Impute
mean_val = masked_inc.mean()
imputed_inc = masked_inc.fillna(mean_val)
r_imputed = imputed_inc.corr(clean_pairs['monthly_spend'])

attenuation = ((r_true - r_imputed) / r_true) * 100

print("=== EXERCISE 8 OUTPUT ===")
print(f"True Correlation:       {r_true:.4f}")
print(f"Imputed Correlation:    {r_imputed:.4f}")
print(f"Correlation Attenuation: {attenuation:.2f}%")
"""))

    cells.append(('markdown', """* **Explanation**: Imputing the constant mean creates vertical lines of points in scatter space, adding denominator variance without adding numerator covariance, diluting $r$.
* **Common Mistake**: Expecting correlation to increase because variance decreased. Correlation depends on covariance, which is severely diluted.
* **Professional Insight**: In linear regression, correlation attenuation directly attenuates standardized regression coefficients (slopes biased toward zero), known as attenuation bias.
"""))

    # EXERCISE 9
    cells.append(('markdown', """---
### Exercise 9: Dynamic Missingness Threshold by Cardinality
* **Objective**: Implement a dynamic rule for feature retention: drop high-missingness columns only if cardinality is low.
* **Problem**: Write a function `dynamic_feature_selector(df, max_missing_pct=40, min_cardinality=5)` that returns a list of retained column names.
* **Starter Code**:
```python
def dynamic_feature_selector(df, max_missing_pct=40, min_cardinality=5):
    # Your code here
    pass
```
* **Hint**: Check both `missing_pct < max_missing_pct` and `nunique >= min_cardinality`.
* **Expected Output**: Filtered list of feature names.
"""))

    cells.append(('code', """# Exercise 9: Solution & Verification
def dynamic_feature_selector(df: pd.DataFrame, max_missing_pct: float = 40.0, min_cardinality: int = 5) -> list:
    total_len = len(df)
    retained = []
    for col in df.columns:
        missing_pct = (df[col].isna().sum() / total_len) * 100
        cardinality = df[col].nunique(dropna=True)
        # Keep if missing percentage is within threshold AND cardinality is sufficient
        if missing_pct <= max_missing_pct and cardinality >= min_cardinality:
            retained.append(col)
    return retained

selected_features = dynamic_feature_selector(df_master, max_missing_pct=25.0, min_cardinality=3)
print("=== EXERCISE 9 OUTPUT ===")
print(f"Total Columns Evaluated: {len(df_master.columns)}")
print(f"Columns Retained:        {len(selected_features)}")
print("Sample Retained:", selected_features[:6])
"""))

    cells.append(('markdown', """* **Explanation**: Single-valued or constant columns with high missingness provide zero variance and should be dropped; multi-valued features with moderate missingness should be retained.
* **Common Mistake**: Calculating cardinality without `dropna=True`, counting `NaN` as a valid category.
* **Professional Insight**: Automated feature selection in production pipelines should always enforce a minimum unique count to avoid feeding zero-variance constant features into optimizers.
"""))

    # EXERCISE 10
    cells.append(('markdown', """---
### Exercise 10: Missingness & Target Correlation Dual-Ranking
* **Objective**: Rank columns simultaneously by missingness percentage and absolute correlation with target default risk.
* **Problem**: For all numeric features, calculate missingness percentage and Pearson correlation of their binary missing indicator with `default_risk`.
* **Starter Code**:
```python
# Create dual ranking table
```
* **Hint**: Iterate through numeric columns, create `.isna().astype(int)`, and call `.corr(df['default_risk'])`.
* **Expected Output**: A table sorted by absolute correlation with the target.
"""))

    cells.append(('code', """# Exercise 10: Solution & Verification
num_cols = df_master.select_dtypes(include=[np.number]).columns.drop('default_risk')
dual_records = []

for c in num_cols:
    miss_pct = (df_master[c].isna().sum() / len(df_master)) * 100
    indicator = df_master[c].isna().astype(int)
    corr_target = indicator.corr(df_master['default_risk'])
    dual_records.append({
        'Feature': c,
        'Missing_Pct': round(miss_pct, 2),
        'Target_Corr': round(corr_target, 4),
        'Abs_Corr': round(abs(corr_target), 4)
    })

dual_rank_df = pd.DataFrame(dual_records).sort_values(by='Abs_Corr', ascending=False).reset_index(drop=True)
print("=== EXERCISE 10 OUTPUT ===")
display(dual_rank_df.head(6))
"""))

    cells.append(('markdown', """* **Explanation**: Measuring the correlation between the missingness indicator and the target identifies which features possess informative missingness.
* **Common Mistake**: Expecting target correlation to be zero when missingness is MAR or MNAR.
* **Professional Insight**: Features with high target correlation in their missingness indicators are prime candidates for explicit `MissingIndicator` feature engineering.
"""))

    # EXERCISE 11
    cells.append(('markdown', """---
### Exercise 11: Reproducible Random Sample Imputation Class
* **Objective**: Build a Scikit-Learn compatible transformer class for Random Sample Imputation with strict seed management.
* **Problem**: Create `ReproducibleRandomImputer(random_state=42)` with `fit(X)` and `transform(X)` methods.
* **Starter Code**:
```python
class ReproducibleRandomImputer(BaseEstimator, TransformerMixin):
    # Implement fit and transform
    pass
```
* **Hint**: Store the observed values in `fit()`; use `rng.choice(observed, size=n_missing)` in `transform()`.
* **Expected Output**: A transformer that replaces all `NaN` values while preserving empirical variance.
"""))

    cells.append(('code', """# Exercise 11: Solution & Verification
class ReproducibleRandomImputer(BaseEstimator, TransformerMixin):
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.observed_values_ = {}
        
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.observed_values_ = {
            col: X_df[col].dropna().values for col in X_df.columns
        }
        return self
        
    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        rng = np.random.default_rng(self.random_state)
        
        for col in X_df.columns:
            mask = X_df[col].isna()
            n_missing = mask.sum()
            observed = self.observed_values_[col]
            if n_missing > 0 and len(observed) > 0:
                X_df.loc[mask, col] = rng.choice(observed, size=n_missing, replace=True)
        return X_df.values

r_imp = ReproducibleRandomImputer(random_state=42)
test_income_mat = df_master[['annual_income']].iloc[:1000].values
imputed_mat = r_imp.fit_transform(test_income_mat)

print("=== EXERCISE 11 OUTPUT ===")
print("NaNs before Random Imputation:", np.isnan(test_income_mat).sum())
print("NaNs after Random Imputation: ", np.isnan(imputed_mat).sum())
"""))

    cells.append(('markdown', """* **Explanation**: Storing observed training values during `fit()` ensures the test set is imputed exclusively using training distribution samples, preventing leakage.
* **Common Mistake**: Calling `np.random.choice()` without setting a seeded generator, producing non-deterministic results that fail CI tests.
* **Professional Insight**: Random sample imputation is widely used in multiple imputation pipelines (Rubin's pooling) to model parameter estimation uncertainty.
"""))

    # EXERCISE 12
    cells.append(('markdown', """---
### Exercise 12: Multi-Key Group-Wise Imputer with Fallback
* **Objective**: Impute `monthly_spend` using conditional medians based on `(customer_segment, employment_type)`.
* **Problem**: Write a function that computes the median spend for each combination of segment and employment type. If a combination has zero records or is missing, fall back to global median.
* **Starter Code**:
```python
def impute_multikey_group_median(df, value_col, group_cols):
    # Your code here
    pass
```
* **Hint**: Use `df.groupby(group_cols)[value_col].transform('median')`.
* **Expected Output**: A Series with zero missing values reflecting subgroup spending habits.
"""))

    cells.append(('code', """# Exercise 12: Solution & Verification
def impute_multikey_group_median(df: pd.DataFrame, value_col: str, group_cols: list) -> pd.Series:
    global_median = df[value_col].median()
    group_medians = df.groupby(group_cols)[value_col].transform('median')
    # First fill with group median, then fall back to global median
    result = df[value_col].fillna(group_medians).fillna(global_median)
    return result

sample_df = df_master[['customer_segment', 'employment_type', 'monthly_spend']].copy().iloc[:2000]
# Artificially inject NaNs
sample_df.iloc[::5, 2] = np.nan

imputed_spend = impute_multikey_group_median(sample_df, 'monthly_spend', ['customer_segment', 'employment_type'])

print("=== EXERCISE 12 OUTPUT ===")
print("Missing before multi-key imputation:", sample_df['monthly_spend'].isna().sum())
print("Missing after multi-key imputation: ", imputed_spend.isna().sum())
print(f"Sample Imputed Value for Platinum/Self-Employed: ${imputed_spend.iloc[0]:,.2f}")
"""))

    cells.append(('markdown', """* **Explanation**: `transform('median')` computes subgroup medians and aligns them back to the original index in a single vectorized pass.
* **Common Mistake**: Omitting the global median fallback, leaving values as `NaN` if an unseen category combination appears at inference time.
* **Professional Insight**: Group-wise imputation aligns with business logic: a Platinum client's spending is imputed using other Platinum clients, not entry-level Bronze accounts.
"""))

    # EXERCISE 13
    cells.append(('markdown', """---
### Exercise 13: Time-Series Fill with Maximum Consecutive Gap Limit
* **Objective**: Use `ffill` with a strict `limit` parameter to prevent stale data propagation.
* **Problem**: In a sequence of daily metrics with gaps, apply `ffill(limit=2)`. Verify that gaps of 3 or more days remain `NaN` rather than carrying stale values indefinitely.
* **Starter Code**:
```python
ts = pd.Series([100.0, np.nan, np.nan, np.nan, 200.0, np.nan, 300.0])
# Apply ffill with limit=2
```
* **Hint**: `series.ffill(limit=2)`.
* **Expected Output**: The 3rd gap remains `NaN`, while the first two are filled with `100.0`.
"""))

    cells.append(('code', """# Exercise 13: Solution & Verification
ts = pd.Series([100.0, np.nan, np.nan, np.nan, 200.0, np.nan, 300.0])
ts_filled = ts.ffill(limit=2)

print("=== EXERCISE 13 OUTPUT ===")
print("Original Sequence:")
print(ts.values)
print("\\nForward-Filled with limit=2 (Gap > 2 days preserved as NaN):")
print(ts_filled.values)
"""))

    cells.append(('markdown', """* **Explanation**: In real-time systems, propagating a value across 1-2 missing hours is acceptable; propagating an asset price across 3 months of missing data causes catastrophic model failure.
* **Common Mistake**: Using unbounded `ffill()`, which carries values across years of missing data.
* **Professional Insight**: Quantitative hedge funds enforce strict gap limits: if a sensor stream drops out for more than 3 consecutive ticks, the position is halted.
"""))

    # EXERCISE 14
    cells.append(('markdown', """---
### Exercise 14: Scale-Normalized KNN Imputation
* **Objective**: Implement a leak-free KNN imputation pipeline that scales data before imputation and inverse-transforms afterward.
* **Problem**: Build a function `knn_impute_scaled(train_df, test_df, k=5)` that fits `MinMaxScaler` and `KNNImputer` on train, transforms test, and returns DataFrames on the original unscaled scale.
* **Starter Code**:
```python
def knn_impute_scaled(train_df, test_df, k=5):
    # Your code here
    pass
```
* **Hint**: Call `scaler.fit_transform(train_df)`, then `imputer.fit_transform(scaled_train)`, then inverse transform.
* **Expected Output**: Imputed DataFrames matching original feature scales.
"""))

    cells.append(('code', """# Exercise 14: Solution & Verification
from sklearn.preprocessing import MinMaxScaler

def knn_impute_scaled(train_df: pd.DataFrame, test_df: pd.DataFrame, k: int = 5):
    cols = train_df.columns
    scaler = MinMaxScaler()
    imputer = KNNImputer(n_neighbors=k, weights='distance')
    
    # Scale train
    train_scaled = scaler.fit_transform(train_df)
    train_imputed_scaled = imputer.fit_transform(train_scaled)
    train_imputed = pd.DataFrame(scaler.inverse_transform(train_imputed_scaled), columns=cols, index=train_df.index)
    
    # Transform test
    test_scaled = scaler.transform(test_df)
    test_imputed_scaled = imputer.transform(test_scaled)
    test_imputed = pd.DataFrame(scaler.inverse_transform(test_imputed_scaled), columns=cols, index=test_df.index)
    
    return train_imputed, test_imputed

feat_subset = ['age', 'credit_score', 'annual_income', 'monthly_spend']
tr_sub = df_master[feat_subset].iloc[:1000].copy()
te_sub = df_master[feat_subset].iloc[1000:1300].copy()

tr_imp, te_imp = knn_impute_scaled(tr_sub, te_sub, k=5)

print("=== EXERCISE 14 OUTPUT ===")
print("Train NaNs remaining:", tr_imp.isna().sum().sum())
print("Test NaNs remaining: ", te_imp.isna().sum().sum())
print("Sample Test Incomes Imputed ($):")
display(te_imp[['annual_income']].head(3).round(2))
"""))

    cells.append(('markdown', """* **Explanation**: Because KNN computes Euclidean distance, failing to scale ensures the feature with the largest absolute range dominates distance calculations.
* **Common Mistake**: Scaling and imputing train and test data together, causing catastrophic test leakage.
* **Professional Insight**: Always use `weights='distance'` rather than `'uniform'` in KNN imputation so that closer neighbors contribute more heavily to the imputed value.
"""))

    # EXERCISE 15
    cells.append(('markdown', """---
### Exercise 15: Configured Iterative Imputer (MICE) with Custom Iterations
* **Objective**: Configure `IterativeImputer` with `BayesianRidge` and monitor convergence across iterations.
* **Problem**: Fit `IterativeImputer` on a financial matrix with `max_iter=5`, `tol=1e-3`, and `random_state=42`. Extract the number of iterations required to reach convergence.
* **Starter Code**:
```python
# Configure and fit IterativeImputer
```
* **Hint**: Inspect the fitted attribute `imputer.n_iter_`.
* **Expected Output**: Completed imputation with `n_iter_ <= 5`.
"""))

    cells.append(('code', """# Exercise 15: Solution & Verification
mice_subset = df_master[['age', 'credit_score', 'annual_income', 'monthly_spend', 'num_transactions']].iloc[:1500].copy()

mice_imp = IterativeImputer(
    estimator=BayesianRidge(),
    max_iter=5,
    tol=1e-3,
    random_state=42
)

mice_result = mice_imp.fit_transform(mice_subset)

print("=== EXERCISE 15 OUTPUT ===")
print(f"Iterations executed:   {mice_imp.n_iter_}")
print(f"Convergence achieved:  {mice_imp.n_iter_ < 5}")
print(f"Remaining null cells:  {np.isnan(mice_result).sum()}")
"""))

    cells.append(('markdown', """* **Explanation**: `IterativeImputer` cycles through each feature, treating it as the target of a Bayesian Ridge regression model fitted on all other features until change drops below `tol`.
* **Common Mistake**: Setting `max_iter=50` on massive datasets without realizing runtime scales linearly with iteration count.
* **Professional Insight**: In practice, MICE typically stabilizes within 5 to 10 iterations; extra iterations yield diminishing returns at massive compute cost.
"""))

    # EXERCISE 16
    cells.append(('markdown', """---
### Exercise 16: Ground-Truth Imputation Error Benchmark (MAE)
* **Objective**: Measure exact reconstruction MAE between True Values and Imputed Values in a controlled masking test.
* **Problem**: On 1,000 complete records of `annual_income`, mask 20% of values. Impute using Median and IterativeImputer. Calculate MAE for both against the masked true values.
* **Starter Code**:
```python
# Measure MAE of median vs MICE
```
* **Hint**: Use `mean_absolute_error(y_true, y_pred)`.
* **Expected Output**: MICE achieves lower MAE than Median imputation.
"""))

    cells.append(('code', """# Exercise 16: Solution & Verification
complete_chunk = df_master.dropna(subset=['annual_income', 'credit_score', 'age', 'monthly_spend']).iloc[:1000].copy()
true_incomes = complete_chunk['annual_income'].values

# Mask 20%
rng = np.random.default_rng(42)
masked_idx = rng.choice(1000, size=200, replace=False)
masked_chunk = complete_chunk[['age', 'credit_score', 'annual_income', 'monthly_spend']].copy()
masked_chunk.iloc[masked_idx, 2] = np.nan

y_true_targets = true_incomes[masked_idx]

# 1. Median
med_val = masked_chunk['annual_income'].median()
pred_med = np.full(200, med_val)
mae_median = mean_absolute_error(y_true_targets, pred_med)

# 2. MICE
mice_pred_full = IterativeImputer(max_iter=5, random_state=42).fit_transform(masked_chunk)
pred_mice = mice_pred_full[masked_idx, 2]
mae_mice = mean_absolute_error(y_true_targets, pred_mice)

print("=== EXERCISE 16 OUTPUT ===")
print(f"Global Median Imputation MAE: ${mae_median:,.2f}")
print(f"Iterative Imputer (MICE) MAE: ${mae_mice:,.2f}")
print(f"MAE Error Reduction:          ${(mae_median - mae_mice):,.2f} ({((mae_median - mae_mice)/mae_median)*100:.1f}%)")
"""))

    cells.append(('markdown', """* **Explanation**: By conditioning predictions on correlated covariates (age, credit score, monthly spend), MICE reconstructs individual values with much higher fidelity than a static global median.
* **Common Mistake**: Calculating MAE across the entire dataset rather than exclusively over the masked subset where values were imputed.
* **Professional Insight**: Presenting MAE in business units (dollars) clearly quantifies the financial return on implementing advanced imputation over baseline heuristics.
"""))

    # EXERCISE 17
    cells.append(('markdown', """---
### Exercise 17: Scikit-Learn Pipeline with Automatic MissingIndicator
* **Objective**: Configure `SimpleImputer(add_indicator=True)` inside a Scikit-Learn `Pipeline`.
* **Problem**: Build a pipeline that applies `SimpleImputer(strategy='median', add_indicator=True)` followed by `StandardScaler()`. Fit and transform a test matrix with 2 features containing missingness.
* **Starter Code**:
```python
# Construct Pipeline with add_indicator=True
```
* **Hint**: `SimpleImputer(strategy='median', add_indicator=True)`.
* **Expected Output**: A transformed array whose column count equals $Features + Indicator\\_Count$.
"""))

    cells.append(('code', """# Exercise 17: Solution & Verification
from sklearn.preprocessing import StandardScaler

pipe_indicator = Pipeline([
    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
    ('scaler', StandardScaler())
])

test_matrix = df_master[['annual_income', 'debt']].iloc[:500].copy()
transformed_matrix = pipe_indicator.fit_transform(test_matrix)

print("=== EXERCISE 17 OUTPUT ===")
print(f"Input Feature Dimensions:       {test_matrix.shape}")
print(f"Transformed Output Dimensions:  {transformed_matrix.shape}")
print("New columns appended:", transformed_matrix.shape[1] - test_matrix.shape[1], "(Binary Missing Indicators)")
"""))

    cells.append(('markdown', """* **Explanation**: Setting `add_indicator=True` causes `SimpleImputer` to stack binary indicator columns ($1 = \\text{NaN}, 0 = \\text{Observed}$) directly onto the imputed feature matrix.
* **Common Mistake**: Adding manual indicator columns before passing data to `SimpleImputer`, which creates redundant columns and breaks clean pipeline encapsulation.
* **Professional Insight**: Standardizing indicators via `StandardScaler` does not harm linear models or neural networks, and keeps all downstream features on commensurate scales.
"""))

    # EXERCISE 18
    cells.append(('markdown', """---
### Exercise 18: Distribution Variance Comparison Across 4 Imputers
* **Objective**: Compare the post-imputation standard deviation across 4 imputation techniques on the identical masked distribution.
* **Problem**: On a sample of `annual_income` with 25% missingness, compute standard deviation after:
  1. No Imputation (Drop NaNs)
  2. Median Imputation
  3. Random Sample Imputation
  4. MICE Imputation
* **Starter Code**:
```python
# Compare standard deviations across 4 imputers
```
* **Hint**: Call `.std()` on each imputed series.
* **Expected Output**: Median has lowest standard deviation; Random Sample and MICE preserve variance close to baseline.
"""))

    cells.append(('code', """# Exercise 18: Solution & Verification
test_chunk = df_master[['age', 'credit_score', 'annual_income', 'monthly_spend']].dropna().iloc[:1000].copy()
true_std_inc = test_chunk['annual_income'].std()

# Mask 25%
mask_25 = rng.random(len(test_chunk)) < 0.25
masked_test = test_chunk.copy()
masked_test.loc[mask_25, 'annual_income'] = np.nan

# 1. Median Impute
std_med = masked_test['annual_income'].fillna(masked_test['annual_income'].median()).std()

# 2. Random Sample Impute
std_rand = random_sample_impute(masked_test['annual_income'], random_state=42).std()

# 3. MICE Impute
mice_full = IterativeImputer(max_iter=5, random_state=42).fit_transform(masked_test)
std_mice = mice_full[:, 2].std()

std_comparison = pd.DataFrame({
    'Technique': ['Ground Truth (No Missing)', 'Median Imputation', 'Random Sample Imputation', 'MICE Imputation'],
    'Std Dev ($)': [true_std_inc, std_med, std_rand, std_mice],
    'Variance Preserved (%)': [100.0, (std_med/true_std_inc)*100, (std_rand/true_std_inc)*100, (std_mice/true_std_inc)*100]
})

print("=== EXERCISE 18 OUTPUT ===")
display(std_comparison.round(2))
"""))

    cells.append(('markdown', """* **Explanation**: Single median imputation collapses the imputed observations onto a single point, shrinking variance; Random Sample and MICE preserve dispersion across the distribution.
* **Common Mistake**: Assuming that shrinking variance is always a good thing. Artificially deflated variance inflates false-positive test statistics ($t$-tests and $F$-tests).
* **Professional Insight**: When preparing data for variance-sensitive algorithms (PCA, Factor Analysis, Linear Discriminant Analysis), never use single-constant median imputation.
"""))

    return cells
