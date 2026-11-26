"""
part08_scenarios_debugging.py
Sections 50 & 53:
- Section 50: 20 Transformation Decision Scenarios (detailed case studies with reference answers)
- Section 53: Debugging Section (16 broken code examples with intentional mistakes, diagnoses, and corrected solutions)
"""

def get_cells():
    cells = []

    # Markdown: Header for Scenarios
    cells.append(('markdown', """---
# 50. 20 TRANSFORMATION DECISION SCENARIOS

In real-world data science, choosing the correct transformation is not a mechanical recipe—it requires synthesizing domain physics, mathematical constraints, and the mathematical properties of downstream algorithms.

Below are **20 realistic production scenarios**. Each scenario presents a specific challenge, followed by an architectural decision, rationale, and reference implementation.

---

### Scenario 1: Income with Extreme Right Skew in Linear Credit Scoring
* **Scenario**: Gross annual income spans from \\$15,000 to \\$10,000,000 with a sample skewness of $+4.8$. The regulatory compliance committee requires an interpretable Logistic Regression scorecard.
* **Architectural Decision**: Apply `np.log1p` (or Yeo-Johnson), followed by `StandardScaler`.
* **Rationale**: Compresses orders of magnitude, linearizes the diminishing marginal utility of income, eliminates high-leverage points that distort hyperplane slopes, and allows interpretation via log-odds elasticity.

### Scenario 2: Zero-Inflated Continuous Discounts ($45\\%$ Exact Zeros)
* **Scenario**: `discount_amount` contains 45% true zeros (customers receiving no promotional subsidy) and positive values up to \\$500. Downstream model is regularized Ridge regression.
* **Architectural Decision**: Apply `np.log1p(x)` wrapped in `FunctionTransformer(np.log1p, inverse_func=np.expm1)`, followed by `StandardScaler`.
* **Rationale**: Standard `np.log` produces $-\\infty$ on zeros, crashing estimators. `np.log1p(0) = 0`, keeping zeros anchored at the origin while smoothly compressing promotional claims.

### Scenario 3: Depository Balances with Negative Overdraft Liabilities
* **Scenario**: Customer account balances contain negative values ($-\\text{\\$2,500}$ overdraft), true zeros, and positive balances up to \\$500,000. Downstream model is a neural network.
* **Architectural Decision**: Apply `PowerTransformer(method="yeo-johnson", standardize=True)`.
* **Rationale**: Box-Cox and standard logarithms fail on negative numbers. Yeo-Johnson is strictly monotonic and continuously parameterized across both positive and negative real numbers.

### Scenario 4: Approximately Normal FICO Credit Scores
* **Scenario**: FICO credit scores are bell-shaped and symmetric (mean 680, std 65, skewness $-0.04$). Downstream model is Support Vector Machines (SVM) with RBF kernel.
* **Architectural Decision**: Apply `StandardScaler` directly without any non-linear transformation.
* **Rationale**: The distribution is already Gaussian. Applying log or power transforms would inject artificial skewness and destroy symmetry. Standard scaling is necessary because SVM margins are metric-sensitive.

### Scenario 5: Heavy-Tailed Financial Obligations with Severe Extreme Outliers
* **Scenario**: Outstanding debt exhibits Pareto-like power-law behavior with extreme tail observations ($100\\times$ the 99th percentile). The outliers represent genuine ultra-high-net-worth debt, not data entry errors.
* **Architectural Decision**: Apply `PowerTransformer(method="yeo-johnson")` followed by `RobustScaler`.
* **Rationale**: The power transform compresses the tail; `RobustScaler` uses the median and IQR to ensure that the remaining extreme observations do not inflate the scale parameter.

### Scenario 6: Discretely Clumped Feature with High Multi-Modal Repetition
* **Scenario**: In an e-commerce platform, `shipping_weight` has thousands of identical repeated values at standard shipping tiers (e.g., exactly 0.5 kg, 1.0 kg, 2.0 kg, 5.0 kg).
* **Architectural Decision**: Treat as numeric with `StandardScaler`, or bin into an ordinal categorical feature. Avoid `QuantileTransformer`.
* **Rationale**: `QuantileTransformer` introduces ranking ties and artificial step artifacts when encountering high numbers of identical values.

### Scenario 7: Monthly Transaction Counts from a Poisson Process
* **Scenario**: `transaction_count` represents discrete monthly logins or card swipes (mean 28, variance 31). Downstream model is an ElasticNet linear model.
* **Architectural Decision**: Apply Square-Root transformation $f(x) = \\sqrt{x}$, followed by `StandardScaler`.
* **Rationale**: For Poisson counts, the square root is the canonical variance-stabilizing transformation ($\\text{Var}(\\sqrt{X}) \\approx 0.25$), satisfying homoscedasticity.

### Scenario 8: Geographic City Feature with 2,500 Unique Municipalities
* **Scenario**: Customer records contain 2,500 distinct cities. Standard one-hot encoding would create 2,500 sparse columns, exhausting memory and causing severe overfitting.
* **Architectural Decision**: Apply `RareCategoryEncoder(min_frequency=0.01)` to retain top metros and collapse the long tail into `"Other"`, followed by `OneHotEncoder(handle_unknown="ignore")` or Smoothed Target Encoding.
* **Rationale**: Eliminates the curse of dimensionality while retaining distinct parameters for statistically significant metropolitan markets.

### Scenario 9: Rare Category Appearing Only Twice in Training
* **Scenario**: Category `"Specialty_Sub_Product_Z"` appears only 2 times in a training dataset of 100,000 rows.
* **Architectural Decision**: Group into `"Other"` or an aggregate parent category.
* **Rationale**: Estimating an independent parameter on $N=2$ observations leads to high variance and over-parameterization.

### Scenario 10: Unseen Category Arriving in Production Inference
* **Scenario**: A newly incorporated town `"Tech_Park_South"` appears in a production inference API batch. It was never observed during model training.
* **Architectural Decision**: Ensure the upstream pipeline uses `OneHotEncoder(handle_unknown="ignore")`.
* **Rationale**: Encodes the unseen category as a zero-vector across all dummy columns, preventing API crashes and gracefully defaulting to baseline intercept.

### Scenario 11: Feature Bounded Strictly in $[0, 1]$ (Historical Probability)
* **Scenario**: An external risk score feature is strictly bounded in the open interval $(0, 1)$. Downstream model is Linear Regression.
* **Architectural Decision**: Apply the Logit (Log-Odds) transformation: $f(p) = \\ln\\left(\\frac{p}{1 - p}\\right)$, followed by `StandardScaler`.
* **Rationale**: Maps the bounded $[0, 1]$ interval to the unbounded real line $(-\\infty, +\\infty)$, matching the unbounded assumption of linear models.

### Scenario 12: Bimodal Distribution from Two Latent Customer Populations
* **Scenario**: `account_balance` has a dense cluster around \\$500 (retail students) and another around \\$75,000 (affluent professionals).
* **Architectural Decision**: Train a 2-component Gaussian Mixture Model (GMM) or K-Means clustering feature, append cluster probabilities, and use `RobustScaler`.
* **Rationale**: Unimodal power transformations cannot force a genuinely bimodal mixture into a single Gaussian bell curve without distorting valley density.

### Scenario 13: Physical Network Latency with Occasional Severe Timeout Spikes
* **Scenario**: API response time averages 45ms, but network timeouts create extreme spikes of 30,000ms. Downstream model is K-Nearest Neighbors.
* **Architectural Decision**: Clip values at the 99.5th percentile (Winsorization) or apply `np.log1p`, followed by `RobustScaler`.
* **Rationale**: Without compression, a single 30,000ms timeout dominates Euclidean neighborhood distance across all features.

### Scenario 14: Cyclical Time Feature (Hour of Day: $0$ to $23$)
* **Scenario**: Transaction timestamps have `hour_of_day` ($0, 1, \\dots, 23$). Hour 23 and Hour 0 are adjacent in time (1 hour apart), but numerically distant ($|23 - 0| = 23$).
* **Architectural Decision**: Apply cyclical trigonometric encoding:
  $$x_{\\sin} = \\sin\\left(\\frac{2\\pi \\cdot \\text{hour}}{24}\\right), \\quad x_{\\cos} = \\cos\\left(\\frac{2\\pi \\cdot \\text{hour}}{24}\\right)$$
* **Rationale**: Preserves the continuous circular topology of time; distance between 23:00 and 00:00 becomes minimal.

### Scenario 15: Heavily Skewed Predictor for LightGBM / XGBoost
* **Scenario**: `annual_income` is heavily skewed ($S = 4.2$), but the production model is a tuned LightGBM gradient boosted tree.
* **Architectural Decision**: Leave the feature in its raw form (no transformation or scaling needed).
* **Rationale**: Decision trees evaluate split points via sorted quantiles. Monotonic transformations preserve rank order exactly, leaving tree splits unchanged.

### Scenario 16: Target Variable in Regression is Heavily Right-Skewed ($y > 0$)
* **Scenario**: Predicting customer lifetime financial value ($y \\in [\\$100, \\$250,000]$). Residuals of standard linear regression show severe heteroscedasticity and fanning.
* **Architectural Decision**: Wrap the regression model in `TransformedTargetRegressor(regressor=Ridge(), func=np.log1p, inverse_func=np.expm1)`.
* **Rationale**: Stabilizes target variance, prevents negative predictions, and automatically inverts predictions back to dollar scale.

### Scenario 17: Regulatory Requirement for Interpretable Percentage Elasticity
* **Scenario**: Banking regulators require economists to audit the percentage impact of interest rate changes on deposit volume.
* **Architectural Decision**: Fit a Log-Log specification: $\\ln(y) = \\beta_0 + \\beta_1 \\ln(x)$.
* **Rationale**: $\\beta_1$ represents constant elasticity: a $1\\%$ change in $x$ produces an exact $\\beta_1\\%$ change in $y$.

### Scenario 18: High-Cardinality Feature with Small Sample Size ($N = 2,000$)
* **Scenario**: `merchant_category` has 80 levels, but total training data is only 2,000 rows.
* **Architectural Decision**: Apply Frequency Encoding or Smoothed Target Encoding with high smoothing weight ($m = 50.0$).
* **Rationale**: One-hot encoding would consume 80 degrees of freedom on a small sample, causing severe overfitting. High smoothing shrinks rare categories toward the global prior.

### Scenario 19: Real-Time C++ Microservice Inference (< 1ms Latency SLA)
* **Scenario**: Model must score streaming payments with a sub-millisecond SLA. Dependencies like Scikit-Learn or SciPy cannot be loaded in the C++ execution engine.
* **Architectural Decision**: Use `np.log1p` and pre-extracted scalar constants $\\mu_j$ and $\\sigma_j$ for Z-score scaling: $z_j = \\frac{\\ln(1 + x_j) - \\mu_j}{\\sigma_j}$.
* **Rationale**: Compiles to standard C math instructions (`log1p(x)`) with zero library dependencies, executing in nanoseconds.

### Scenario 20: Structural Zeros with Positive Continuous Claims (Tweedie / Two-Part)
* **Scenario**: Insurance claims where 90% of policyholders have \\$0 in claims, while 10% have positive claims following a heavy-tailed Gamma distribution.
* **Architectural Decision**: Create an explicit binary indicator `has_claim = (claims > 0).astype(int)` and transform positive claims with `np.log1p`, or deploy a Compound Poisson-Gamma (Tweedie) regression model.
* **Rationale**: Decouples the discrete probability of occurrence from the continuous conditional severity.
"""))

    # Markdown: Header for Debugging Section
    cells.append(('markdown', """---
# 53. DEBUGGING SECTION: 16 BROKEN PRODUCTION CODE EXAMPLES

Every senior engineer must be able to diagnose subtle data leakage, silent numeric corruption, and pipeline crashes. 

Below are **16 broken code examples**. Each contains an intentional flaw commonly encountered in production systems. Study the bug, analyze the diagnostic explanation, and examine the corrected code.
"""))

    # Code: Debugging 1 to 4
    cells.append(('code', """# Debugging Challenges 1 to 4: Leakage, Zeros, Infs, and Negatives

print("=== DEBUGGING CHALLENGE 1: Pre-Split Scaling Leakage ===")
# BROKEN CODE:
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X) # <--- BUG: Leaks test set into training mu and sigma!
# X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

# CORRECTED CODE:
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(df[["age", "credit_score"]], df["default_risk"], test_size=0.2, random_state=42)
scaler_fixed = StandardScaler()
X_train_clean = scaler_fixed.fit_transform(X_train_c) # Fit ONLY on train!
X_test_clean = scaler_fixed.transform(X_test_c)        # Transform test using train params!
print("Challenge 1 Fixed: Scaler fitted strictly on X_train.")

print("\\n=== DEBUGGING CHALLENGE 2: np.log on Data Containing Zeros ===")
# BROKEN CODE:
# discount_log = np.log(df['discount_amount']) # <--- BUG: Evaluates to -inf on 0.0!

# CORRECTED CODE:
discount_clean = np.log1p(df["discount_amount"]) # Maps 0 -> 0 safely
print(f"Challenge 2 Fixed: Any -inf in log1p? {np.isneginf(discount_clean).any()}")

print("\\n=== DEBUGGING CHALLENGE 3: Box-Cox on Zero or Negative Values ===")
# BROKEN CODE:
# pt_bc = PowerTransformer(method="box-cox")
# pt_bc.fit(df[['account_balance']]) # <--- BUG: Crashes because balance contains negatives!

# CORRECTED CODE:
pt_yj_fixed = PowerTransformer(method="yeo-johnson") # Yeo-Johnson handles negatives!
bal_fixed = pt_yj_fixed.fit_transform(df[["account_balance"]])
print(f"Challenge 3 Fixed: Yeo-Johnson transformed balance shape: {bal_fixed.shape}")

print("\\n=== DEBUGGING CHALLENGE 4: Naive Constant Shift on Negative Values ===")
# BROKEN CODE:
# shift = abs(df['account_balance'].min()) + 1
# bal_log = np.log(df['account_balance'] + shift) # <--- BUG: Arbitrary shift distorts zero origin and breaks on test negatives!

# CORRECTED CODE:
# Use sign-preserving symmetric log or Yeo-Johnson
bal_symlog = np.sign(df["account_balance"]) * np.log1p(np.abs(df["account_balance"]))
print(f"Challenge 4 Fixed: Sign-preserving log skewness: {bal_symlog.skew():.2f}")
"""))

    # Code: Debugging 5 to 8
    cells.append(('code', """# Debugging Challenges 5 to 8: Target Leakage, Test Scaling, Unseen Levels, & Categorical Scalers

print("=== DEBUGGING CHALLENGE 5: Target Encoding on Whole Dataset ===")
# BROKEN CODE:
# target_map = df.groupby('city')['default_risk'].mean().to_dict() # <--- BUG: Severe target leakage!
# df['city_enc'] = df['city'].map(target_map)

# CORRECTED CODE:
# Compute target encoding strictly on training split
X_tr_5, X_te_5, y_tr_5, y_te_5 = train_test_split(df[["city"]], df["default_risk"], test_size=0.2, random_state=42)
target_map_clean = pd.DataFrame({"city": X_tr_5["city"], "y": y_tr_5}).groupby("city")["y"].mean().to_dict()
X_tr_5["city_enc"] = X_tr_5["city"].map(target_map_clean)
X_te_5["city_enc"] = X_te_5["city"].map(target_map_clean).fillna(y_tr_5.mean())
print("Challenge 5 Fixed: Target encoding learned strictly from training targets.")

print("\\n=== DEBUGGING CHALLENGE 6: Re-Fitting Scaler on Test Data ===")
# BROKEN CODE:
# scaler = StandardScaler()
# X_tr_s = scaler.fit_transform(X_tr)
# X_te_s = scaler.fit_transform(X_te) # <--- BUG: Recomputes mu and sigma on test set!

# CORRECTED CODE:
X_te_s_clean = scaler_fixed.transform(X_test_c) # Must call transform(), never fit()!
print("Challenge 6 Fixed: Test data transformed using frozen training scaler.")

print("\\n=== DEBUGGING CHALLENGE 7: OneHotEncoder Crashing on Novel Categories ===")
# BROKEN CODE:
# ohe = OneHotEncoder(handle_unknown="error") # <--- BUG: Production API crashes when unseen level arrives!

# CORRECTED CODE:
ohe_prod = OneHotEncoder(handle_unknown="ignore", sparse_output=False) # Safely outputs all 0s for novel levels
ohe_prod.fit(pd.DataFrame({"cat": ["A", "B"]}))
test_novel = ohe_prod.transform(pd.DataFrame({"cat": ["C"]}))
print(f"Challenge 7 Fixed: Unseen category encoded safely as: {test_novel.flatten()}")

print("\\n=== DEBUGGING CHALLENGE 8: Applying StandardScaler to Nominal Integer Categories ===")
# BROKEN CODE:
# df['zip_code_scaled'] = StandardScaler().fit_transform(df[['zip_code']]) # <--- BUG: Normalizes arbitrary postal codes!

# CORRECTED CODE:
# Nominal categories must be encoded via One-Hot, Frequency, or Target encoding!
print("Challenge 8 Fixed: Never apply StandardScaler to nominal IDs or categorical codes.")
"""))

    # Code: Debugging 9 to 12
    cells.append(('code', """# Debugging Challenges 9 to 12: Target Inversion, Feature Names, Outlier Scalers, & Ordinal Ordering

print("=== DEBUGGING CHALLENGE 9: Forgetting to Invert Target Transformations ===")
# BROKEN CODE:
# y_tr_log = np.log1p(y_tr)
# model.fit(X_tr, y_tr_log)
# preds = model.predict(X_te) # <--- BUG: Predictions are in log space, evaluating MAE against raw dollar y_te!

# CORRECTED CODE:
# Use TransformedTargetRegressor or explicitly call np.expm1(preds)
from sklearn.compose import TransformedTargetRegressor
ttr_clean = TransformedTargetRegressor(regressor=Ridge(), func=np.log1p, inverse_func=np.expm1)
print("Challenge 9 Fixed: TransformedTargetRegressor automatically handles inverse transformation.")

print("\\n=== DEBUGGING CHALLENGE 10: Losing Column Names in NumPy Output ===")
# BROKEN CODE:
# X_scaled_arr = scaler.fit_transform(df[num_cols])
# df_next = pd.DataFrame(X_scaled_arr) # <--- BUG: Loses column names, disrupting feature tracking!

# CORRECTED CODE:
# Configure Scikit-Learn to output Pandas DataFrames natively
from sklearn import set_config
set_config(transform_output="pandas")
sample_std_df = StandardScaler().fit_transform(df[["age", "credit_score"]].head(5))
print(f"Challenge 10 Fixed: Output type is {type(sample_std_df)}, retains columns: {list(sample_std_df.columns)}")
set_config(transform_output="default") # reset

print("\\n=== DEBUGGING CHALLENGE 11: Using MinMaxScaler with Heavy Outliers ===")
# BROKEN CODE:
# mms = MinMaxScaler()
# X_debt_scaled = mms.fit_transform(df[['debt']]) # <--- BUG: Single Pareto outlier collapses 99% of data into [0, 0.05]!

# CORRECTED CODE:
# Use PowerTransformer or RobustScaler for heavy-tailed variables
rs_debt = RobustScaler().fit_transform(df[["debt"]])
print(f"Challenge 11 Fixed: RobustScaler debt IQR span: {np.percentile(rs_debt, 75) - np.percentile(rs_debt, 25):.4f}")

print("\\n=== DEBUGGING CHALLENGE 12: OrdinalEncoder with Default Alphabetical Ordering ===")
# BROKEN CODE:
# enc = OrdinalEncoder() # <--- BUG: Sorts alphabetically: Gold=0, Platinum=1, Silver=2, Standard=3, VIP=4!

# CORRECTED CODE:
ordered_tiers = ["Standard", "Silver", "Gold", "Platinum", "VIP"]
enc_fixed = OrdinalEncoder(categories=[ordered_tiers])
print("Challenge 12 Fixed: OrdinalEncoder configured with explicit business ranking.")
"""))

    # Code: Debugging 13 to 16
    cells.append(('code', """# Debugging Challenges 13 to 16: Test Frequency Mapping, 1D Reshaping, Leakage in CV, & Column Misalignment

print("=== DEBUGGING CHALLENGE 13: Recomputing Frequency Map on Test Data ===")
# BROKEN CODE:
# test_freq = X_test['city'].value_counts(normalize=True) # <--- BUG: Computes test prevalence instead of using training map!

# CORRECTED CODE:
# Map training frequency dictionary onto test split
train_freq_dict = X_train_c["age"].value_counts(normalize=True).to_dict()
test_freq_clean = X_test_c["age"].map(train_freq_dict).fillna(0.0)
print("Challenge 13 Fixed: Test frequencies mapped strictly using training lookup.")

print("\\n=== DEBUGGING CHALLENGE 14: Passing 1D Series to Scikit-Learn Scaler ===")
# BROKEN CODE:
# scaler.fit(df['age']) # <--- BUG: ValueError: Expected 2D array, got 1D array instead!

# CORRECTED CODE:
scaler_2d = StandardScaler().fit(df[["age"]]) # Pass DataFrame with double brackets [[col]]
print(f"Challenge 14 Fixed: 2D array passed, learned mean: {scaler_2d.mean_[0]:.2f}")

print("\\n=== DEBUGGING CHALLENGE 15: Pre-Transforming Features Outside Cross-Validation ===")
# BROKEN CODE:
# X_pt = PowerTransformer().fit_transform(X) # <--- BUG: Leaks validation folds during cross_val_score!
# scores = cross_val_score(model, X_pt, y, cv=5)

# CORRECTED CODE:
cv_pipe = Pipeline([
    ("pt", PowerTransformer(method="yeo-johnson")),
    ("clf", LogisticRegression())
])
print("Challenge 15 Fixed: Transformation encapsulated inside Pipeline for leak-free CV.")

print("\\n=== DEBUGGING CHALLENGE 16: Mismatched Columns in ColumnTransformer ===")
# BROKEN CODE:
# ct = ColumnTransformer(transformers=[('num', StandardScaler(), num_cols)], remainder='passthrough')
# # <--- BUG: If test dataframe has reordered columns, ColumnTransformer misaligns passthrough features!

# CORRECTED CODE:
# Explicitly specify all column lists and set remainder="drop"
master_ct_clean = ColumnTransformer(
    transformers=[("num", StandardScaler(), ["age", "credit_score"])],
    remainder="drop"
)
print("Challenge 16 Fixed: ColumnTransformer explicit column routing configured.")
"""))

    return cells
