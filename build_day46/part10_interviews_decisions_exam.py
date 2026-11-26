"""
part10_interviews_decisions_exam.py - Sections 63 to 72
20 Foundational Interview Questions, 20 Advanced Scenario Interview Questions,
Preprocessing Decision Table, Professional Preprocessing Checklist, 40 Common Mistakes,
3-Hour Practical Exam with Complete Reference Solution, Master Cheat Sheet,
10 Expert Mental Models, Day 46 Mastery Checklist, Day 47 Preview.
"""

def get_cells():
    cells = []

    # Section 63: 20 Foundational Interview Questions
    cells.append(('markdown', """# 63. 20 Preprocessing Interview Questions & Detailed Answers

### Q1: What is the formal definition of data preprocessing, and how does it differ from data cleaning?
**Answer:** Data cleaning focuses on data hygiene—correcting typographic errors, dropping corrupted rows, and standardizing data formats. Data preprocessing is the systematic mathematical transformation of clean analytical data into model-ready numerical matrices (imputation, encoding, scaling, distribution normalization) while preserving predictive signal and preventing data leakage.

### Q2: What is the mathematical and operational difference between `fit()` and `transform()`?
**Answer:** `fit()` estimates and stores internal state parameters from a training matrix (e.g., sample mean $\\mu$, sample standard deviation $\\sigma$, category vocabularies, or quantiles), returning `self` without modifying the data. `transform()` uses those pre-computed parameters to project an input matrix into the transformed feature space. `fit_transform()` is an optimized convenience method that executes both operations sequentially on the training set.

### Q3: Define data leakage and explain why it is dangerous in enterprise machine learning.
**Answer:** Data leakage occurs when information from outside the training dataset (such as target values or test/validation samples) contaminates feature creation, parameter fitting, or model training. It produces artificially inflated validation metrics during development, followed by catastrophic performance degradation when the model encounters unseen data in production.

### Q4: Why must `train_test_split()` precede any preprocessing transformations?
**Answer:** If transformations are fitted on the entire dataset before splitting, summary statistics (means, standard deviations, medians, categorical levels) incorporate information from the test partition. This violates the core assumption that holdout sets represent completely unseen future data.

### Q5: When should you use median imputation instead of mean imputation for numerical data?
**Answer:** Median imputation is preferred when the feature distribution is skewed or contains extreme outliers (e.g., income, transaction amounts, real estate values). The median has a 50% breakdown point and is invariant to extreme tail magnitudes, whereas the arithmetic mean is pulled toward outliers, introducing systematic bias.

### Q6: What does `OneHotEncoder(handle_unknown='ignore')` do when an unseen category appears during inference?
**Answer:** Instead of raising a `ValueError`, the encoder outputs all zeros ($0.0$) across all dummy indicator columns for that categorical feature. This allows the model to score the observation using its remaining features.

### Q7: Why is it dangerous to label-encode nominal categorical variables?
**Answer:** Label encoding assigns arbitrary integers (e.g., $0, 1, 2$) to unordered categories (e.g., Lahore, Karachi, Islamabad). Distance-based algorithms (KNN, SVM) and linear models interpret these numbers as meaningful distances and orderings ($2 > 1 > 0$, $2 - 1 = 1 - 0$), imposing false geometric assumptions on the feature space.

### Q8: What is the mathematical formula for `StandardScaler`? What are the mean and variance of the output?
**Answer:** $z = \\frac{x - \\mu}{\\sigma}$, where $\\mu$ is the empirical training mean and $\\sigma$ is the empirical training standard deviation. The transformed distribution has a mean of approximately $0.0$ and a standard deviation and variance of approximately $1.0$.

### Q9: What is the difference between `StandardScaler` and `RobustScaler`?
**Answer:** `StandardScaler` centers by the mean and scales by standard deviation, both of which are sensitive to outliers. `RobustScaler` centers by the median ($Q_2$) and scales by the Interquartile Range ($\\text{IQR} = Q_3 - Q_1$), preventing extreme values from distorting the scaling parameters.

### Q10: Why are tree-based models (Random Forest, XGBoost) generally invariant to monotonic feature scaling?
**Answer:** Tree algorithms partition data based on rank order and threshold inequalities ($x_j \\le \\theta$). Because monotonic transformations (like standardization or min-max scaling) preserve relative ordering ($x_a < x_b \\iff z_a < z_b$), the optimal split points remain fundamentally identical.

### Q11: What is the purpose of `scikit-learn.pipeline.Pipeline`?
**Answer:** `Pipeline` chains multiple transformer steps with an optional final estimator into a unified object. It guarantees that transformations are fitted strictly on training folds during cross-validation, preventing data leakage and simplifying deployment to a single serializable artifact.

### Q12: How does `ColumnTransformer` handle datasets with mixed data types?
**Answer:** `ColumnTransformer` routes specified subsets of columns to independent transformation pipelines (e.g., numerical pipeline to continuous columns, categorical pipeline to string columns) and horizontally concatenates the resulting arrays into a single model-ready matrix.

### Q13: Why is `np.log1p(x)` preferred over `np.log(x)` for financial and count data?
**Answer:** `np.log1p(x)` calculates $\\ln(1 + x)$. If an observation has value $0.0$ (e.g., \\$0 debt), `np.log(0)` evaluates to $-\\infty$ and raises a runtime warning, whereas `np.log1p(0) = \ln(1) = 0.0$, safely handling zero values.

### Q14: What is the difference between Box-Cox and Yeo-Johnson power transformations?
**Answer:** Box-Cox strictly requires strictly positive data ($x > 0$). Yeo-Johnson modifies the power function to support positive, zero, and negative values, making it applicable to features with mixed signs.

### Q15: Why should entity identifiers (e.g., `customer_id`, `uuid`) be excluded from predictive features?
**Answer:** Identifiers are arbitrary database keys with no causal or generalizable relationship to the target outcome. Including them encourages models to memorize specific records rather than learning generalizable patterns.

### Q16: What is a missingness indicator, and when is it useful?
**Answer:** A missingness indicator is an auxiliary binary feature ($1$ if original value was NaN, $0$ if observed). It preserves the signal that data was omitted, which is particularly valuable when data is Missing Not at Random (MNAR).

### Q17: What is the trade-off between dense NumPy arrays and SciPy sparse matrices after one-hot encoding?
**Answer:** Dense arrays store every value in RAM, which can cause out-of-memory errors when encoding high-cardinality features. Sparse matrices store only non-zero coordinates and values, dramatically reducing memory usage for high-dimensional, mostly-zero feature matrices.

### Q18: What is stratified splitting, and why is it essential for imbalanced classification?
**Answer:** Stratified splitting partitions data such that each split maintains the same proportion of target classes as the original population. In imbalanced datasets, it prevents random sampling variations from starving the test set of positive examples.

### Q19: What is temporal leakage, and how is it prevented?
**Answer:** Temporal leakage occurs when future information is used to predict past events (e.g., randomly splitting time-stamped transactions). It is prevented by enforcing chronological cutoffs: training on records up to time $T$, and evaluating on records after time $T$.

### Q20: How do you recover post-transformation feature names from a fitted `ColumnTransformer`?
**Answer:** Call `get_feature_names_out()` on the fitted `ColumnTransformer` instance.
"""))

    # Section 64: 20 Advanced Interview Questions
    cells.append(('markdown', """# 64. 20 Advanced Scenario-Based Interview Questions & Answers

### Q21: What happens if your test set contains a new category level that was never present in the training set?
**Answer:** If the encoder is configured with `handle_unknown='error'` (the default in some libraries), it will raise an exception during `transform()`. With `handle_unknown='ignore'`, it outputs zeros across all dummy columns for that feature. In production, this allows scoring to proceed using the remaining features.

### Q22: Why must feature scaling happen after splitting, even if scaling is an unsupervised transformation that does not look at the target $y$?
**Answer:** Unsupervised does not mean leakage-free. `StandardScaler` computes the global sample mean $\\mu$ and standard deviation $\\sigma$. If computed on the full dataset, the test set's distribution parameters influence the training representations, invalidating the independence assumption required for unbiased generalization estimates.

### Q23: When would you choose `RobustScaler` over `StandardScaler`?
**Answer:** Choose `RobustScaler` when the dataset contains significant outliers or heavy-tailed distributions that cannot be trimmed. `RobustScaler` centers on the median and scales by the IQR, both of which are resistant to extreme values, ensuring inliers are not compressed into a narrow range.

### Q24: What is target leakage, and how can you detect it during exploratory audits?
**Answer:** Target leakage occurs when an input feature includes the target or information only available after the outcome has occurred. It can be detected during data audits by looking for suspiciously high feature correlations ($|r| > 0.90$), near-zero training loss, or features with timestamps later than the decision event.

### Q25: How can customer-level leakage occur in cross-validation, and how do you resolve it?
**Answer:** When multiple records belong to the same customer (e.g., repeat transactions or medical visits), standard random K-Fold cross-validation places records from the same individual in both training and validation folds. The model memorizes individual-specific traits. This is resolved by using `GroupKFold` or `GroupShuffleSplit` on `customer_id`.

### Q26: Why should preprocessing be bundled and saved with the model in a single pipeline artifact?
**Answer:** Bundling prevents train-serve skew. In production, raw incoming data must undergo the exact same transformation steps using the exact parameters learned during training. A single serialized pipeline guarantees that imputation values, categorical vocabularies, and scaling factors match between training and deployment.

### Q27: When should an analytical column be dropped rather than imputed?
**Answer:** Drop a column when: (1) missingness exceeds 60-70% and missingness itself is not predictive; (2) the column is an arbitrary identifier with no causal signal; (3) the column is a post-outcome variable that causes target leakage; or (4) the column has zero variance (constant value across all rows).

### Q28: What problems occur when naive one-hot encoding is applied to a categorical feature with 100,000 unique values?
**Answer:** It creates 100,000 sparse columns, causing the curse of dimensionality, extreme memory consumption, slow training, and risk of severe overfitting on rare categories. Mitigation strategies include rare-category grouping, target encoding with smoothing, frequency encoding, or feature hashing.

### Q29: What is the risk of using `MinMaxScaler` on data with extreme positive outliers?
**Answer:** The outlier becomes $1.0$, and the vast majority of ordinary observations are compressed into a narrow interval near $0.0$ (e.g., $[0.000, 0.005]$). This severely degrades the resolution of the feature for the model.

### Q30: Why should you avoid calling `fit_transform()` on validation or test datasets?
**Answer:** Calling `fit_transform()` on holdout sets re-fits the transformer parameters on the holdout data, creating a different coordinate space than the one the model was trained on. Test data must be transformed strictly using the training parameters via `transform()`.

### Q31: How do missing value mechanisms (MCAR, MAR, MNAR) influence preprocessing decisions?
**Answer:** For MCAR (Missing Completely at Random), simple median/mean imputation is statistically unbiased. For MAR (Missing at Random), imputation conditioned on related features (or iterative/KNN imputation) is preferred. For MNAR (Missing Not at Random), the missingness itself contains signal, so adding missingness indicators (`add_indicator=True`) or explicit `'Missing'` categories is essential.

### Q32: Why does unregularized OLS linear regression require `drop='first'` in one-hot encoding, while Ridge/Lasso regression prefers `drop=None`?
**Answer:** In unregularized OLS, including all dummy columns plus an intercept creates perfect multicollinearity (singular matrix), causing inversion failure. Regularized models (L1/L2) do not suffer from matrix singularity because the penalty term stabilizes the inversion, and keeping all categories allows symmetric penalization across all levels.

### Q33: In time-series forecasting, why is standard K-Fold cross-validation invalid?
**Answer:** Standard K-Fold randomly assigns temporal points across folds, allowing future observations to train models predicting past events. Temporal validation requires expanding-window or rolling-window forward-chaining splits (`TimeSeriesSplit`) where the training fold always strictly precedes the validation fold in time.

### Q34: What is the impact of applying `StandardScaler` to binary indicator features ($0/1$)?
**Answer:** It shifts the clean $0.0$ and $1.0$ flags into negative and positive floats centered around zero (e.g., $-0.22$ and $+3.81$), destroying interpretability and sparsity without providing any optimization benefit to the model.

### Q35: How does `QuantileTransformer` differ fundamentally from `PowerTransformer`?
**Answer:** `PowerTransformer` applies a parametric mathematical function (optimizing $\\lambda$) that attempts to transform data toward a Gaussian distribution while preserving linear relationships. `QuantileTransformer` is a non-parametric approach that maps empirical ranks to a uniform or normal distribution, which can smooth complex multi-modal distributions but breaks linear feature correlations.

### Q36: When is constant zero imputation appropriate for numerical features?
**Answer:** When missingness represents the structural absence of an activity rather than an unobserved measurement (e.g., `prior_claims = NaN` meaning the customer had 0 claims, or `bonus = NaN` meaning 0 bonus was paid).

### Q37: How do you prevent data leakage when using target encoding?
**Answer:** Calculate category target means strictly using out-of-fold samples (e.g., 5-fold cross-validation scheme within the training split) and apply empirical Bayes smoothing toward the global prior to prevent rare categories from memorizing small sample targets.

### Q38: Why should you avoid dropping missing rows (`df.dropna()`) in production scoring pipelines?
**Answer:** In production inference, dropping an incoming customer request because a non-critical field is missing means failing to return a prediction, degrading service availability. The pipeline must have robust imputation strategies to handle any pattern of missing inputs.

### Q39: What is the purpose of `FunctionTransformer` in scikit-learn?
**Answer:** `FunctionTransformer` converts a stateless Python function (such as `np.log1p` or a custom date parser) into an official scikit-learn transformer conforming to the `fit`/`transform` interface, allowing it to be included in a `Pipeline` or `ColumnTransformer`.

### Q40: What automated validation checks should run in a production ML scoring pipeline before feeding data to the model?
**Answer:** Verify that: (1) feature column count and names match training specifications; (2) zero unexpected NaNs exist post-imputation; (3) all values are finite (no $\\pm\\infty$); (4) data types are numeric; and (5) feature values fall within realistic operational bounds.
"""))

    # Section 65: Preprocessing Decision Table
    cells.append(('markdown', """# 65. The Preprocessing Decision Table

| Data Problem / Attribute | Primary Strategy | Alternative Strategy | Critical Consideration / Trade-off |
| :--- | :--- | :--- | :--- |
| **Missing Numeric (Skewed / Outliers)** | `SimpleImputer(strategy='median')` | `RobustScaler` with indicator | Preserves central tendency without outlier distortion. |
| **Missing Numeric (Gaussian / Symmetric)** | `SimpleImputer(strategy='mean')` | Median imputation | Ensure data is truly symmetric with no extreme tails. |
| **Missing Categorical (High Consensus, < 5%)** | `SimpleImputer(strategy='most_frequent')` | Mode imputation | Avoid if mode frequency is low or missingness carries signal. |
| **Missing Categorical (Informative, > 5%)** | `SimpleImputer(strategy='constant', fill_value='Missing')` | Missingness indicator | Adds a dedicated category level to preserve unobserved signal. |
| **Nominal Categorical (Low Cardinality, < 15)** | `OneHotEncoder(handle_unknown='ignore')` | `drop='first'` for OLS | Always set `handle_unknown='ignore'` for production resilience. |
| **Nominal Categorical (High Cardinality, > 30)** | Group rare levels (< 2%) into `'Other'` $\\to$ OHE | Frequency / Target encoding | Prevents dimensionality explosion and overfitting. |
| **Ordinal Categorical (Rank Ordered)** | `OrdinalEncoder(categories=[[...]])` | Manual mapping dictionary | Explicit category hierarchy must be provided. |
| **Binary Features (Already 0 / 1)** | `passthrough` (Untouched) | Mode imputation if nulls | Do not standardize binary indicators. |
| **Disparate Numerical Scales (Linear / SVM)** | `StandardScaler()` | `MinMaxScaler()` | Sensitive to extreme outliers; consider robust scaling if tails are heavy. |
| **Severe Numerical Outliers (Finance / Fraud)** | `RobustScaler()` | Winsorization / Clipping | Centers on median and scales by IQR to protect inliers. |
| **Bounded Numerical Range Required ([0, 1])** | `MinMaxScaler(clip=True)` | Standardization | Outliers compress normal values; use `clip=True` for test safety. |
| **Heavy Positive Skewness (Income / Spend)** | `FunctionTransformer(np.log1p)` | `PowerTransformer(yeo-johnson)` | Requires $x \\ge 0$; compresses extreme positive ranges. |
| **Multi-Modal / Complex Skewed Data** | `PowerTransformer(method='yeo-johnson')` | `QuantileTransformer()` | Stabilizes variance toward Gaussian distribution. |
| **Datetime Timestamps** | Extract Year, Month, Day, DayOfWeek, Weekend | Cyclical Sine/Cosine encoding | Raw timestamp strings cannot be consumed by models directly. |
| **Entity Identifiers (Customer ID / UUID)** | Drop from feature matrix $X$ | Use for `GroupKFold` split | Identifiers are not generalizable features. |
"""))

    # Section 66: Professional Preprocessing Checklist
    cells.append(('markdown', """# 66. The Professional Preprocessing Checklist

```text
[✓] PHASE 1: BUSINESS & TARGET AUDIT
    [ ] Business objective and evaluation metric clearly defined.
    [ ] Target vector y separated from feature matrix X before any transformation.
    [ ] Target leakage audit completed: no post-outcome variables exist in X.
    [ ] Class imbalance audited; stratified sampling strategy selected if needed.

[✓] PHASE 2: PARTITIONING & LEAKAGE BOUNDARY WALLS
    [ ] Partitioning strategy selected: Random, Stratified, Temporal, or Group-aware.
    [ ] train_test_split() executed BEFORE fitting any transformer.
    [ ] Holdout test partition set aside and sealed until final evaluation.
    [ ] Cross-validation uses Pipeline to prevent out-of-fold leakage.

[✓] PHASE 3: FEATURE TAXONOMY CLASSIFICATION
    [ ] Continuous numerical columns inventoried.
    [ ] Discrete count columns inventoried.
    [ ] Nominal categorical columns inventoried.
    [ ] Ordinal categorical columns inventoried with explicit hierarchies.
    [ ] Binary flags verified as 0/1.
    [ ] Datetime strings identified for feature extraction.
    [ ] Identifier columns flagged to be dropped from X.

[✓] PHASE 4: IMPUTATION & CLEANING
    [ ] Text categories cleaned (whitespace stripped, casing standardized).
    [ ] Numerical missing values imputed (median for skewed, mean for normal).
    [ ] Missingness indicators evaluated for non-random omissions.
    [ ] Categorical missing values handled (mode or explicit 'Missing').

[✓] PHASE 5: ENCODING & SCALING
    [ ] High-cardinality nominals grouped into 'Other' before encoding.
    [ ] OneHotEncoder configured with handle_unknown='ignore'.
    [ ] Scaling selected based on model sensitivity and outlier profile.
    [ ] Skewed positive features transformed via log1p or Yeo-Johnson.
    [ ] Binary features passed through without standardization.

[✓] PHASE 6: PIPELINE COMPOSITION & DEPLOYMENT
    [ ] All transformation branches integrated via ColumnTransformer.
    [ ] Preprocessor and estimator unified in a single Pipeline.
    [ ] Pre-flight validation checks executed (0 nulls, finite values, matching dimensions).
    [ ] Transformed feature names extracted via get_feature_names_out().
    [ ] Full pipeline serialized as a single reproducible artifact.
```
"""))

    # Section 67: 40 Common Preprocessing Mistakes
    cells.append(('markdown', """# 67. 40 Common Preprocessing Mistakes to Avoid

1. **Global Preprocessing Before Splitting**: Fitting any scaler, imputer, or encoder on the combined dataset before partitioning.
2. **Re-fitting on Test Data**: Calling `scaler.fit_transform(X_test)` instead of `scaler.transform(X_test)`.
3. **Using Target-Derived Predictors**: Engineering features that incorporate the target variable directly.
4. **Including Post-Outcome Variables**: Using variables that are only generated after the target event has occurred.
5. **Treating Identifiers as Features**: Feeding customer IDs, social security numbers, or account UUIDs into models.
6. **Ignoring Novel Categories in Production**: Using `OneHotEncoder(handle_unknown='error')`, causing production crashes on new levels.
7. **Alphabetical Ordinal Encoding**: Omitting explicit category hierarchies, letting `OrdinalEncoder` sort alphabetically.
8. **Standardizing Binary Indicators**: Applying `StandardScaler` to clean 0/1 indicator columns.
9. **Ignoring Heavy Feature Skewness**: Feeding raw, heavy-tailed financial features into linear models without transformation.
10. **Blind Outlier Trimming**: Deleting outlier rows from test datasets, invalidating real-world performance estimates.
11. **Inconsistent Dummy Columns**: Using `pd.get_dummies()` separately on train and test sets, causing column count mismatches.
12. **Using Mean Imputation on Skewed Data**: Letting extreme outliers bias the imputed central tendency.
13. **Failing to Strip String Whitespace**: Allowing `'Active'` and `' Active '` to be treated as different categories.
14. **Passing Raw Datetime Strings to Estimators**: Failing to extract calendar and cyclical components from timestamps.
15. **Applying Box-Cox to Non-Positive Data**: Raising errors by applying Box-Cox to features containing zeros or negatives.
16. **Using `np.log` Instead of `np.log1p`**: Producing $-\\infty$ when applying logarithms to zero-valued observations.
17. **Random Splitting on Time-Series Data**: Training on future observations to predict past events.
18. **Random Splitting on Repeated Entities**: Distributing multiple observations of the same entity across train and test splits.
19. **Unstratified Splitting on Imbalanced Classes**: Starving the test set of positive examples.
20. **Applying SMOTE Before Splitting**: Creating synthetic twins across the train/test boundary.
21. **Feature Selection on the Entire Dataset**: Selecting top features before cross-validation.
22. **Misordering Pipeline Steps**: Placing scaling before imputation, causing NaN errors in the scaler.
23. **Ignoring Matrix Sparsity in High-Cardinality Encodings**: Causing out-of-memory errors by forcing large sparse matrices to dense arrays.
24. **Using Label Encoding on Nominal Variables**: Imposing false numerical ordering on unordered categories.
25. **Dropping Missing Rows in Production**: Rejecting incoming API requests because non-critical fields are missing.
26. **Failing to Track Transformed Column Names**: Losing feature names needed for feature importance and model explainability.
27. **Target Scaling Without Inversion**: Reporting standardized regression metrics without inverting back to physical units.
28. **Centering Rolling Windows in Time-Series**: Using `rolling(center=True)`, which peeks into future data points.
29. **Global Outlier Removal**: Using full-dataset statistics to set outlier thresholds.
30. **Target Encoding Without Smoothing**: Overfitting rare categories to small-sample target values.
31. **Serializing Disconnected Transformation Objects**: Saving separate scalers, imputers, and models instead of a unified pipeline.
32. **Failing to Set `remainder='drop'` or `'passthrough'`**: Unintentionally dropping or leaking unlisted columns in `ColumnTransformer`.
33. **Assuming `SimpleImputer` Retains Column Names**: Forgetting that older transformer outputs are raw NumPy arrays.
34. **Applying Min-Max Scaling to Heavy-Tailed Data**: Compressing typical observations into a tiny band near zero.
35. **Ignoring Missingness as a Feature**: Imputing MNAR data without evaluating missingness indicators.
36. **Re-calculating Scaling Parameters During Cross-Validation**: Scaling data outside the CV loop.
37. **Assuming Zero and NaN Are Always Interchangeable**: Filling NaNs with zero when missingness does not represent structural absence.
38. **Failing to Document the Feature Dictionary**: Leaving feature definitions ambiguous for engineering and compliance teams.
39. **Over-Transforming Features for Tree Models**: Applying complex power transforms and scaling that provide no benefit to decision trees.
40. **Skipping Pre-Flight Sanity Checks**: Passing arrays to models without verifying dimensions, finite values, and zero NaNs.
"""))

    # Section 68: Final Practical Exam
    cells.append(('markdown', """# 68. Final Practical Examination: 3-Hour Challenge

### Exam Scenario & Brief
You are a Senior Machine Learning Engineer at **CloudScale Technologies**, an enterprise B2B SaaS platform. The VP of Customer Success has tasked you with building an automated, leak-free preprocessing pipeline to predict annual customer subscription churn (`churn_target`).

You are provided with an unfamiliar dataset: `df_saas_churn` (12,000 corporate account records).

### Constraints:
* You are **NOT** told which imputation strategies, scalers, or encoders to use.
* You are **NOT** told which columns to drop or transform.
* You must independently audit the data, establish the strategy, enforce leakage boundaries, build the pipeline, and validate the output.

### 12 Required Deliverables:
1. **Audit**: Profile data hygiene, missing rates, and cardinality.
2. **Target Isolation**: Separate features $X$ from target $y$.
3. **Leakage Analysis**: Identify identifiers and potential target proxies.
4. **Feature Classification**: Map all features to appropriate transformation categories.
5. **Splitting Strategy**: Execute a stratified train/test split.
6. **Missing-Value Strategy**: Implement appropriate imputation for each data type.
7. **Encoding**: Apply safe categorical encoding with unseen category handling.
8. **Scaling**: Select scale-appropriate transformers for continuous features.
9. **Transformation**: Handle skewed financial amounts.
10. **Pipeline Architecture**: Compose modular pipelines.
11. **ColumnTransformer Assembly**: Unify all branches.
12. **Sanity Validation**: Execute automated pre-flight checks and report final dimensions.
"""))

    # Code cell: Exam Dataset & Reference Solution
    cells.append(('code', """# FINAL PRACTICAL EXAM: DATASET GENERATION & COMPLETE REFERENCE SOLUTION
def generate_saas_churn_exam_dataset(n_samples=12000, seed=101):
    rng = np.random.default_rng(seed)
    
    account_ids = [f"ACCT-{idx:05d}" for idx in range(10000, 10000 + n_samples)]
    company_age_months = rng.integers(1, 120, size=n_samples)
    
    # MRR (Monthly Recurring Revenue): Heavy right-skew with outliers
    mrr = np.round(rng.lognormal(mean=7.5, sigma=1.1, size=n_samples), 2)
    # Inject outliers
    outlier_idx = rng.choice(n_samples, size=50, replace=False)
    mrr[outlier_idx] = rng.uniform(50000, 250000, size=50)
    
    support_tickets = rng.poisson(lam=3.2, size=n_samples)
    active_users = np.clip((mrr / 150) * rng.uniform(0.5, 1.5, size=n_samples), 1, None).astype(int)
    
    contract_tier = rng.choice(['Startup', 'Growth', 'Enterprise', 'Strategic'], size=n_samples, p=[0.40, 0.35, 0.20, 0.05])
    billing_cycle = rng.choice(['Monthly', 'Annual', 'Multi-Year'], size=n_samples, p=[0.55, 0.35, 0.10])
    industry = rng.choice(['Fintech', 'Healthcare', 'E-commerce', 'Edtech', 'Logistics', 'Retail', 'Other'], size=n_samples)
    auto_renew = rng.choice([0, 1], size=n_samples, p=[0.25, 0.75])
    
    # Target churn (influenced by tickets, contract type, and MRR)
    logit_churn = (
        -1.5 
        + (support_tickets > 5).astype(int) * 1.2 
        - (billing_cycle == 'Annual').astype(int) * 0.8
        - (billing_cycle == 'Multi-Year').astype(int) * 1.5
        + (contract_tier == 'Startup').astype(int) * 0.6
        + rng.normal(0, 0.5, size=n_samples)
    )
    p_churn = 1.0 / (1.0 + np.exp(-logit_churn))
    churn_target = (rng.random(size=n_samples) < p_churn).astype(int)
    
    df_exam = pd.DataFrame({
        'account_id': account_ids,
        'company_age_months': company_age_months,
        'monthly_recurring_revenue': mrr,
        'support_tickets': support_tickets,
        'active_users': active_users,
        'contract_tier': contract_tier,
        'billing_cycle': billing_cycle,
        'industry': industry,
        'auto_renew_enabled': auto_renew,
        'churn_target': churn_target
    })
    
    # Inject missing values
    df_exam.loc[rng.choice(n_samples, 350, replace=False), 'monthly_recurring_revenue'] = np.nan
    df_exam.loc[rng.choice(n_samples, 200, replace=False), 'billing_cycle'] = np.nan
    return df_exam

# Generate exam dataset
df_exam = generate_saas_churn_exam_dataset()
print("=" * 80)
print(f"PRACTICAL EXAM DATASET LOADED: {df_exam.shape[0]:,d} rows x {df_exam.shape[1]} columns")
print(f"Churn Rate: {df_exam['churn_target'].mean():.2%}")
print("=" * 80)

# --- COMPLETE REFERENCE SOLUTION ---
# Step 1 & 2: Target Isolation
X_exam = df_exam.drop(columns=['churn_target'])
y_exam = df_exam['churn_target']

# Step 3 & 4: Feature Classification
exam_num_cols = ['company_age_months', 'support_tickets', 'active_users']
exam_skew_cols = ['monthly_recurring_revenue']
exam_nom_cols = ['billing_cycle', 'industry']
exam_ord_cols = ['contract_tier']
exam_bin_cols = ['auto_renew_enabled']
exam_drop_cols = ['account_id']

# Step 5: Stratified Train / Test Partitioning
X_tr_ex, X_te_ex, y_tr_ex, y_te_ex = train_test_split(
    X_exam, y_exam, test_size=0.20, random_state=42, stratify=y_exam
)

# Steps 6 to 11: Modular Pipeline Assembly
num_pipe_exam = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

skew_pipe_exam = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('yeo', PowerTransformer(method='yeo-johnson'))
])

nom_pipe_exam = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
])

ord_pipe_exam = Pipeline([
    ('encoder', OrdinalEncoder(categories=[['Startup', 'Growth', 'Enterprise', 'Strategic']]))
])

exam_preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipe_exam, exam_num_cols),
        ('skew', skew_pipe_exam, exam_skew_cols),
        ('nom', nom_pipe_exam, exam_nom_cols),
        ('ord', ord_pipe_exam, exam_ord_cols),
        ('bin', 'passthrough', exam_bin_cols)
    ],
    remainder='drop'
)

# Step 12: Fit on Train, Transform Test & Validate
X_tr_proc = exam_preprocessor.fit_transform(X_tr_ex)
X_te_proc = exam_preprocessor.transform(X_te_ex)
exam_feature_names = exam_preprocessor.get_feature_names_out()

validate_preprocessed_data(
    X_tr_proc, X_te_proc, y_tr_ex, y_te_ex, 
    feature_names=exam_feature_names
)

print(f"\\nFINAL EXAM AUDIT: {X_tr_proc.shape[1]} model-ready features generated successfully!")
"""))

    # Section 69: Final Master Cheat Sheet
    cells.append(('markdown', """# 69. The Final Master Cheat Sheet

### 1. Partitioning (`sklearn.model_selection`)
```python
from sklearn.model_selection import train_test_split, GroupShuffleSplit

# Stratified Split (Classification)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Group-Aware Split (Repeated Entities)
gss = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df['customer_id']))
```

### 2. Imputation (`sklearn.impute`)
```python
from sklearn.impute import SimpleImputer

# Numerical Median Imputation with Missingness Indicator
num_imp = SimpleImputer(strategy='median', add_indicator=True)

# Categorical Constant Imputation
cat_imp = SimpleImputer(strategy='constant', fill_value='Missing')
```

### 3. Categorical Encoding (`sklearn.preprocessing`)
```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# Safe Production One-Hot Encoding
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

# Explicit Ordinal Hierarchy Encoding
ord_enc = OrdinalEncoder(categories=[['Bronze', 'Silver', 'Gold']])
```

### 4. Numerical Scaling (`sklearn.preprocessing`)
```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

std_scaler = StandardScaler()    # z = (x - mean) / std (Gaussian data)
min_scaler = MinMaxScaler()      # x_scaled = (x - min) / (max - min) ([0, 1] bounds)
rob_scaler = RobustScaler()      # x_scaled = (x - median) / IQR (Outlier resistant)
```

### 5. Transformations (`sklearn.preprocessing`)
```python
from sklearn.preprocessing import PowerTransformer, FunctionTransformer

# Yeo-Johnson Power Transform (Normalizing mixed-sign distributions)
pt = PowerTransformer(method='yeo-johnson', standardize=True)

# Log1p Transform (Compressing right-skewed positive data)
log_trans = FunctionTransformer(np.log1p, validate=True)
```

### 6. Pipeline & ColumnTransformer Architecture
```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Compose Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scale', RobustScaler())]), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='Missing')), 
                          ('enc', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))]), cat_cols),
        ('bin', 'passthrough', bin_cols)
    ],
    remainder='drop'
)

# End-to-End Pipeline
full_pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LogisticRegression())
])
```
"""))

    # Section 70: Expert Mental Models
    cells.append(('markdown', """# 70. 10 Expert Mental Models for Data Preprocessing

> **Mental Model 1:**
> *Never fit preprocessing on information that should remain unseen.*

> **Mental Model 2:**
> *`fit()` learns; `transform()` applies.*

> **Mental Model 3:**
> *The test set is for evaluation, not learning.*

> **Mental Model 4:**
> *Preprocessing must be reproducible.*

> **Mental Model 5:**
> *Different feature types require different transformations.*

> **Mental Model 6:**
> *There is no universally best imputation or scaling method.*

> **Mental Model 7:**
> *Pipelines reduce leakage and improve reproducibility.*

> **Mental Model 8:**
> *Unknown categories are a deployment problem, not just a training problem.*

> **Mental Model 9:**
> *A model is only as reliable as the process used to prepare its inputs.*

> **Mental Model 10:**
> *Good preprocessing preserves useful information while removing representation problems.*
"""))

    # Section 71: Day 46 Mastery Checklist
    cells.append(('markdown', """# 71. Day 46 Mastery Checklist

Review your learning progress against today's core competencies:

```text
[✓] I understand what data preprocessing is and how it differs from EDA and data cleaning.
[✓] I understand the roles of training, validation, and test datasets.
[✓] I can define and identify direct, train-test, temporal, and group data leakage.
[✓] I can explain the mathematical and operational difference between fit() and transform().
[✓] I can separate features (X) and target (y) without target leakage.
[✓] I can classify features into continuous, discrete, nominal, ordinal, binary, and datetime types.
[✓] I understand why entity identifiers must be dropped from feature matrices.
[✓] I can handle numerical missing values using median, mean, and constant imputation.
[✓] I can handle categorical missing values using mode and constant ('Missing') imputation.
[✓] I understand when and how to generate missingness indicators.
[✓] I can clean whitespace and casing inconsistencies before encoding.
[✓] I can apply OneHotEncoder with handle_unknown='ignore' to handle unseen test categories.
[✓] I can apply OrdinalEncoder with explicit domain hierarchies.
[✓] I understand StandardScaler, MinMaxScaler, and RobustScaler formulas, trade-offs, and use cases.
[✓] I can apply np.log1p, PowerTransformer (Yeo-Johnson), and QuantileTransformer to skewed data.
[✓] I can extract calendar and cyclical attributes from datetime strings.
[✓] I can build modular Scikit-Learn Pipelines.
[✓] I can route heterogeneous columns through ColumnTransformer.
[✓] I can build and train an end-to-end Pipeline combining preprocessing and an estimator.
[✓] I can extract transformed feature names via get_feature_names_out().
[✓] I can run automated pre-flight integrity sanity checks on transformed data.
[✓] I can prevent data leakage across every stage of the preprocessing lifecycle.
[✓] I can build a production-grade, leak-free preprocessing pipeline from scratch.
```
"""))

    # Section 72: Day 47 Preview
    cells.append(('markdown', """# 72. Day 47 Preview: Advanced Missing Data, Outlier Treatment & Data Quality

Congratulations on completing Day 46 and building a rock-solid foundation in data preprocessing and leakage prevention!

Tomorrow, in **Week 7 — Day 47**, we continue Phase 5 by diving deeper into data quality:

### Topics Covered in Day 47:
* **Missing Data Mechanisms in Depth**: Formalizing MCAR (Missing Completely at Random), MAR (Missing at Random), and MNAR (Missing Not at Random) with statistical tests (Little's MCAR test).
* **Advanced Imputation Strategies**: Multivariate imputation via Chained Equations (MICE / `IterativeImputer`) and K-Nearest Neighbors imputation (`KNNImputer`).
* **Visualizing Missingness Topologies**: Missing data heatmaps, matrix plots, and dendrograms via `missingno`.
* **Outlier Detection & Treatment**: Parametric z-scores vs. non-parametric IQR vs. Isolation Forests vs. Local Outlier Factor (LOF).
* **Robust Outlier Engineering**: Winsorization, empirical percentile clipping, and log-ratio stabilization.
* **Data Quality Scoring & Validation Suites**: Measuring record completeness, uniqueness, consistency, and distribution drift.

*Get ready to elevate your data preparation skills to senior production engineering standards!*
"""))

    return cells
