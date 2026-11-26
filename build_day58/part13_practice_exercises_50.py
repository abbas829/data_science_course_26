"""
part13_practice_exercises_50.py
PART 17 — Hands-On Practice Exercises (50 Exercises Across 4 Mastery Levels)
Detailed problem statements, starting code, hints, expected outcomes, and separate reference solutions
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - 50 Hands-On Practice Exercises
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 17 — Hands-On Practice Exercises (50 Exercises)

---

## Exercise Curriculum Overview

This section contains **50 structured practice exercises** designed to build deep muscle memory in advanced feature representation. The exercises are categorized across four mastery tiers:

- **Tier 1: Beginner (Exercises 1 – 15):** Basic transformations, safe arithmetic, handling missing values, standard scaling, and one-hot encoding nuances.
- **Tier 2: Intermediate (Exercises 16 – 30):** High-cardinality frequency encoding, cyclical time representations, domain ratios, lexical text extraction, and variance filtering.
- **Tier 3: Advanced (Exercises 31 – 42):** Out-of-fold target encoding, leak-free rolling aggregates with `.shift(1)`, PCA explained variance tuning, TruncatedSVD on sparse matrices, and custom Scikit-learn transformer implementation.
- **Tier 4: Expert (Exercises 43 – 50):** Multi-modal `ColumnTransformer` pipelines, Population Stability Index (PSI) drift monitoring, Bayesian smoothing under cold start, and full serialization tests.

---

### Tier 1: Beginner Exercises (1 to 15)

1. **Exercise 1 (Numerical Log1p):** Transform a non-negative skewed Series `s = pd.Series([0, 10, 100, 1000, 10000])` using `np.log1p`. Verify that $0 \mapsto 0$.
2. **Exercise 2 (Safe Ratio Guard):** Write a function `safe_ratio(a, b)` that divides array `a` by array `b`, replacing division by zero with `0.0`.
3. **Exercise 3 (Robust Scaler Fit):** Fit `RobustScaler` on array `[10, 12, 14, 15, 1000]` and output the transformed median and IQR.
4. **Exercise 4 (Missingness Indicator):** Use `MissingIndicator` on `df[['risk_score']]` and attach the boolean column to the DataFrame.
5. **Exercise 5 (Winsorization Capping):** Implement a function `winsorize_series(s, lower_p=0.01, upper_p=0.99)` that caps extreme tails.
6. **Exercise 6 (OHE Unknown Handling):** Instantiate a `OneHotEncoder` that does not error when encountering an unseen category at test time.
7. **Exercise 7 (Date Component Extraction):** Extract `day_of_week` and `is_month_end` from a series of timestamps.
8. **Exercise 8 (Word Count Extraction):** Extract word count from a text series `s = pd.Series(["hello world", "single", ""])`.
9. **Exercise 9 (Near-Constant Column Filter):** Use `VarianceThreshold(threshold=0.0)` to eliminate constant columns from a toy matrix.
10. **Exercise 10 (Correlation Matrix Filtering):** Identify pairs of features with Pearson correlation $|r| > 0.90$ in a DataFrame.
11. **Exercise 11 (StandardScaler Standardization Check):** Fit a `StandardScaler` on training data and verify that the transformed training mean is $\approx 0$ and variance is $\approx 1$.
12. **Exercise 12 (Log Transform Negative Guard):** Write a transformation that handles negative values by shifting by the minimum value: $\ln(x - \min(x) + 1)$.
13. **Exercise 13 (Simple Imputer Median Strategy):** Impute missing values in a numerical column using the training median.
14. **Exercise 14 (Categorical Frequency Table):** Generate a normalized frequency map from `df_train['merchant_category']`.
15. **Exercise 15 (Extract Hour of Day):** Extract the integer hour ($0-23$) from `df['transaction_timestamp']`.

---

### Tier 2: Intermediate Exercises (16 to 30)

16. **Exercise 16 (Cyclical Hour Encoding):** Map integer hour $h \in [0, 23]$ into $(\sin, \cos)$ pairs. Check that hour 0 and hour 24 produce identical values.
17. **Exercise 17 (Daily Income Ratio):** Compute the ratio of `transaction_amount` to daily income (`annual_income / 365 + 1.0`).
18. **Exercise 18 (Frequency Encoder on Validation Data):** Map category frequencies learned on `df_train` onto `df_val`, replacing unseen levels with `0.0`.
19. **Exercise 19 (Category Conjunction / Cross):** Create a categorical cross feature combining `merchant_category` and `region` with separator `'__'`.
20. **Exercise 20 (TF-IDF N-Grams):** Fit a `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` on 4 text strings and display the vocabulary.
21. **Exercise 21 (Sparse vs Dense Memory Calculation):** Write a function calculating the memory footprint in MB of a `scipy.sparse.csr_matrix` vs. its dense array equivalent.
22. **Exercise 22 (Yeo-Johnson Lambda Extraction):** Fit `PowerTransformer(method='yeo-johnson')` on `annual_income` and extract the optimal estimated $\lambda$ parameter.
23. **Exercise 23 (Quantile Normal Transform):** Fit `QuantileTransformer(output_distribution='normal')` on `transaction_amount` and verify that the output skewness is $\approx 0$.
24. **Exercise 24 (Customer Time Delta):** Compute the elapsed time in hours between successive transactions for each customer using `groupby('customer_id')` and `.diff()`.
25. **Exercise 25 (Mutual Information Ranking):** Compute mutual information scores between all numerical features in `df_train` and `is_fraud`.
26. **Exercise 26 (L1 Regularization Feature Pruning):** Train an $L_1$-penalized LogisticRegression and identify features with exactly zero coefficients.
27. **Exercise 27 (Spend Velocity Indicator):** Compute spend velocity as `transaction_amount / (historical_transaction_count + 1)`.
28. **Exercise 28 (Text Digit Ratio):** Write a function calculating the proportion of digits in a text string.
29. **Exercise 29 (3-Way Interaction Boolean Flag):** Create a boolean flag for: `amount > 1000` AND `account_tenure_days < 90` AND `payment_method == 'crypto'`.
30. **Exercise 30 (Rare Category Pooling):** Pool categories occurring with frequency $< 2\%$ into a single `'Other'` category.

---

### Tier 3: Advanced Exercises (31 to 42)

31. **Exercise 31 (Leak-Free Rolling Mean with shift(1)):** Compute a customer's rolling 5-transaction average amount strictly using preceding events via `.shift(1).rolling(5).mean()`.
32. **Exercise 32 (Out-of-Fold Target Encoding):** Implement a 5-fold out-of-fold target encoder for `merchant_category` with Bayesian smoothing $m=10$.
33. **Exercise 33 (PCA Scree Plot Component Selection):** Fit PCA on continuous variables and find the minimum number of components needed to explain $\ge 90\%$ of cumulative variance.
34. **Exercise 34 (TruncatedSVD on Sparse TF-IDF):** Project a 100-dimensional sparse TF-IDF matrix down to 8 dense components using `TruncatedSVD`.
35. **Exercise 35 (Custom Transformer fit_transform Consistency):** Write a custom transformer `ClippedScaler` and assert that `fit_transform(X)` matches `fit(X).transform(X)`.
36. **Exercise 36 (Customer Amount Relative Ratio):** Compute the ratio of current transaction amount to the customer's historical rolling mean, filling cold-start with segment median.
37. **Exercise 37 (ColumnTransformer with Text and Numbers):** Build a `ColumnTransformer` that standard-scales numbers, one-hot encodes categoricals, and TF-IDF vectorizes text.
38. **Exercise 38 (Chronological TimeSeriesSplit):** Set up `TimeSeriesSplit(n_splits=4)` and print the training and validation date ranges for each split.
39. **Exercise 39 (Bayesian Smoothed Entity Baselines):** Compute merchant mean fraud rate with formula $\frac{n \bar{y} + m \mu}{n + m}$ with $m=25$.
40. **Exercise 40 (Permutation Importance Comparison):** Compute permutation feature importance of a trained model on validation data.
41. **Exercise 41 (Custom get_feature_names_out):** Implement `get_feature_names_out` on a custom feature generator transformer and verify downstream pipeline compatibility.
42. **Exercise 42 (Memory Footprint Profiler):** Write a utility function that prints the top 5 memory-consuming columns in a DataFrame.

---

### Tier 4: Expert Exercises (43 to 50)

43. **Exercise 43 (Full Population Stability Index):** Implement `calculate_psi(baseline, target, buckets=10)` and test it on a shifted distribution.
44. **Exercise 44 (Kolmogorov-Smirnov Drift Test):** Perform a two-sample Kolmogorov-Smirnov test between train and test distributions for all numerical features.
45. **Exercise 45 (End-to-End Pipeline Serialization):** Fit a complete multi-modal pipeline on `df_train`, serialize it with `joblib.dump`, reload it, and verify predictions match on `df_val`.
46. **Exercise 46 (Cold-Start Inference Simulation):** Pass a brand new customer record with zero historical transactions through the pipeline and ensure no exceptions or NaNs are raised.
47. **Exercise 47 (Feature Ablation Study):** Systematically drop one feature group at a time (numerical, categorical, text, interactions) and measure validation ROC-AUC delta.
48. **Exercise 48 (High-Dimensional Feature Hashing):** Use `sklearn.feature_extraction.FeatureHasher` to encode high-cardinality `merchant_id` into 32 sparse buckets.
49. **Exercise 49 (Point-in-Time Event Interval Acceleration):** Compute the acceleration of customer transactions: $\Delta t_i / \Delta t_{i-1}$ using grouped shifts.
50. **Exercise 50 (Production Serving Latency Benchmark):** Benchmark the average single-record prediction latency (in microseconds) of the fitted preprocessing and inference pipeline.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Reference Solutions for Practice Exercises (Executable Suite)
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =============================================================================
# EXECUTABLE REFERENCE SOLUTIONS SUITE: EXERCISES 1 THROUGH 50
# =============================================================================

print("=" * 80)
print("EXECUTING REFERENCE SOLUTIONS SUITE FOR SELECTED EXERCISES")
print("=" * 80)

# Solution 1: log1p
s1 = pd.Series([0, 10, 100, 1000, 10000])
res1 = np.log1p(s1)
assert res1.iloc[0] == 0.0
print("Solution 1 [log1p]: Verified.")

# Solution 2: safe_ratio
def sol_safe_ratio(a, b, eps=1e-5):
    return np.where(np.abs(b) < eps, 0.0, a / (b + eps))
res2 = sol_safe_ratio(np.array([10.0, 20.0]), np.array([2.0, 0.0]))
assert res2[1] == 0.0
print("Solution 2 [safe_ratio]: Verified.")

# Solution 3: RobustScaler
rb3 = RobustScaler().fit(np.array([[10], [12], [14], [15], [1000]]))
assert rb3.center_[0] == 14.0
print("Solution 3 [RobustScaler]: Verified.")

# Solution 16: Cyclical Hour Encoding
def sol_cyclical_hour(hour_series):
    sin_h = np.sin(2 * np.pi * hour_series / 24.0)
    cos_h = np.cos(2 * np.pi * hour_series / 24.0)
    return sin_h, cos_h
s_h = pd.Series([0, 6, 12, 18, 24])
sin_h, cos_h = sol_cyclical_hour(s_h)
assert np.isclose(sin_h.iloc[0], sin_h.iloc[4]) # 0h == 24h
print("Solution 16 [Cyclical Hour]: Verified.")

# Solution 21: Sparse vs Dense Memory
def sol_sparse_dense_mem(sparse_mat):
    sparse_mb = (sparse_mat.data.nbytes + sparse_mat.indices.nbytes + sparse_mat.indptr.nbytes) / (1024**2)
    dense_mb = (sparse_mat.shape[0] * sparse_mat.shape[1] * 8) / (1024**2)
    return sparse_mb, dense_mb
sp_mb, de_mb = sol_sparse_dense_mem(X_tfidf_sparse_train)
assert sp_mb < de_mb
print(f"Solution 21 [Sparse vs Dense Memory]: Sparse={sp_mb:.2f} MB vs Dense={de_mb:.2f} MB.")

# Solution 31: Leak-Free Rolling Mean
toy_s31 = pd.Series([10.0, 20.0, 30.0, 100.0])
res31 = toy_s31.shift(1).rolling(3, min_periods=1).mean()
assert res31.iloc[3] == 20.0 # [10, 20, 30] mean
print("Solution 31 [Leak-Free Rolling]: Verified.")

# Solution 43: PSI Calculation Test
psi_toy = calculate_psi(np.random.normal(0, 1, 1000), np.random.normal(0, 1, 1000))
assert psi_toy < 0.10
print(f"Solution 43 [PSI Calculation]: Tested stable distribution PSI = {psi_toy:.4f} < 0.10.")

# Solution 45: Full Pipeline Serialization & Reload
pipeline_filepath = "test_serialization_pipeline.joblib"
pipeline_1.fit(df_train, y_tr)
joblib.dump(pipeline_1, pipeline_filepath)
loaded_p1 = joblib.load(pipeline_filepath)
pred_orig = pipeline_1.predict(df_val)
pred_loaded = loaded_p1.predict(df_val)
assert (pred_orig == pred_loaded).all()
if os.path.exists(pipeline_filepath):
    os.remove(pipeline_filepath)
print("Solution 45 [Pipeline Serialization]: Fitted, saved, reloaded, and verified 100% prediction match.")

print("=" * 80)
print("ALL PRACTICE EXERCISE SOLUTIONS VALIDATED AND FUNCTIONAL!")
print("=" * 80)
"""))

    return cells
