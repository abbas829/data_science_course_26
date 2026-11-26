"""
part10_interviews_decisions_exam_mental_models.py
Sections 56 - 65:
- Section 56: 25 Comprehensive Interview Questions & In-Depth Technical Answers
- Section 57: 15 Advanced Production Interview Scenarios & Architectural Solutions
- Section 58: Dual Practical Decision Trees (Missing Data Tree & Outlier Decision Tree)
- Section 59: Master Preprocessing & Data Quality Cheat Sheet
- Section 60: 50 Dangerous Common Mistakes in Missing Data, Outliers & Data Quality
- Section 61: 3-Hour Advanced Practical Examination (Messy Dataset + Complete Reference Solution)
- Section 62: Professional 20-Point Data Quality Checklist
- Section 63: 10 Expert Mental Models for Data Cleaning
- Section 64: Day 47 Mastery Checklist (28 Core Competencies)
- Section 65: Day 48 Curriculum Preview (Feature Transformation & Scaling)
"""

def get_cells():
    cells = []

    # Section 56: 25 Interview Questions & Answers
    cells.append(('markdown', """---

# 56. 25 ADVANCED INTERVIEW QUESTIONS & RIGOROUS TECHNICAL ANSWERS

These questions reflect senior, staff, and principal machine learning engineering and quantitative data science interview loops.

---

### **Q1: Define MCAR, MAR, and MNAR mathematically using Rubin's missing data formulation.**
* **Answer**: Let $Y = (Y_{obs}, Y_{mis})$ be the data matrix and $M$ be the binary missingness indicator matrix ($M_{ij}=1$ if missing, $0$ otherwise).
  * **MCAR (Missing Completely At Random)**: $P(M \\mid Y_{obs}, Y_{mis}, \\phi) = P(M \\mid \\phi)$. Missingness is statistically independent of both observed and unobserved data. Complete-case analysis is unbiased but suffers power loss.
  * **MAR (Missing At Random)**: $P(M \\mid Y_{obs}, Y_{mis}, \\phi) = P(M \\mid Y_{obs}, \\phi)$. Missingness depends on observed features $Y_{obs}$ but is conditionally independent of $Y_{mis}$. Complete-case analysis is biased; likelihood-based and multivariate imputation methods are unbiased.
  * **MNAR (Missing Not At Random)**: $P(M \\mid Y_{obs}, Y_{mis}, \\phi)$ depends directly on the unobserved values $Y_{mis}$ itself. Standard imputation is biased; requires joint modeling or pattern-mixture models.

---

### **Q2: Can you empirically prove that a feature is MNAR from the observed dataset alone? Why or why not?**
* **Answer**: **No, it is mathematically impossible.** By definition, $Y_{mis}$ is unobserved. You cannot evaluate whether $P(M \\mid Y_{mis})$ depends on values you do not possess without external ground truth, follow-up sampling, or unprovable identifying assumptions. We can empirically reject MCAR in favor of MAR by testing association with observed covariates, but distinguishing MAR from MNAR requires domain expertise.

---

### **Q3: What statistical distortions occur when substituting missing values with the sample mean?**
* **Answer**: Mean imputation causes four major distortions:
  1. **Variance Deflation**: Imputing a constant adds zero variance, artificially shrinking $\\sigma^2$.
  2. **Correlation Attenuation**: Covariance with other features is diluted, biasing Pearson correlations toward zero.
  3. **Distribution Distortion**: Creates an artificial spike (point mass) at the mean, destroying normality and bimodality.
  4. **Hypothesis Testing Invalidation**: Standard errors are underestimated, artificially inflating $t$-statistics and creating false-positive Type I errors.

---

### **Q4: How does KNN Imputer calculate distances when other features are also partially missing?**
* **Answer**: Scikit-Learn's `KNNImputer` uses the **Nan-Euclidean Distance Metric**. Given two vectors $u$ and $v$ of dimension $p$, distance is calculated only over the coordinates present in both vectors, scaled up by the ratio of total features to common features:
  $$d(u, v) = \\sqrt{\\frac{p}{|\\text{common}|} \\sum_{i \\in \\text{common}} (u_i - v_i)^2}$$
  If no features overlap, distance is infinite.

---

### **Q5: Explain the mechanics of MICE (Multivariate Imputation by Chained Equations).**
* **Answer**: MICE operates via a Gibbs-like fully conditional specification:
  1. Initialize all missing values with univariate draws or medians.
  2. For feature $Y_1$, reset its imputed values back to missing.
  3. Fit a regression model $Y_1 \\sim f(Y_2, Y_3, \\dots, Y_p)$ on observed rows.
  4. Predict and draw replacements for $Y_1$'s missing values.
  5. Repeat sequentially for $Y_2, \\dots, Y_p$.
  6. Cycle through all features for $T$ iterations (typically 5 to 10) until convergence.

---

### **Q6: When is adding a Missingness Indicator (`add_indicator=True`) beneficial, and when does it introduce target leakage?**
* **Answer**: It is beneficial when missingness is informative (MAR or MNAR), allowing estimators to learn distinct intercept offsets or split directions for non-respondents. It introduces **target leakage** when missingness is an operational artifact tied to the target—such as an emergency underwriting program where loans destined for fast-track approval bypass documentation checks.

---

### **Q7: Why does listwise deletion (`df.dropna()`) introduce selection bias under MAR?**
* **Answer**: Under MAR, missingness depends on observed features (e.g. self-employed borrowers omit income). Dropping rows with missing income purges self-employed borrowers from the dataset. The resulting sample is no longer representative of the target population, and models trained on it will fail to generalize to self-employed users.

---

### **Q8: What is Tukey's IQR rule, and what theoretical Gaussian percentile does $1.5 \\times \\text{IQR}$ correspond to?**
* **Answer**: Tukey's fences define bounds as $[Q_1 - 1.5 \\cdot \\text{IQR}, Q_3 + 1.5 \\cdot \\text{IQR}]$. For a standard normal distribution $\\mathcal{N}(0, 1)$, $Q_1 = -0.6745\\sigma$, $Q_3 = 0.6745\\sigma$, and $\\text{IQR} = 1.349\\sigma$. The fences sit at $\\pm (0.6745 + 1.5 \\times 1.349)\\sigma = \\pm 2.698\\sigma$, which excludes approximately $0.70\\%$ of a Gaussian distribution ($0.35\\%$ in each tail).

---

### **Q9: Why does the classical Z-score break down in the presence of extreme outliers (the masking effect)?**
* **Answer**: The classical Z-score uses the sample mean $\\bar{x}$ and sample standard deviation $s$. Both have a breakdown point of $\\frac{1}{n} \\approx 0\\%$. A single massive outlier inflates $s$ quadratically. Because the denominator is inflated, all other genuine outliers have smaller Z-scores and escape detection.

---

### **Q10: What is the Median Absolute Deviation (MAD), and why is its breakdown point 50%?**
* **Answer**: $\\text{MAD} = \\text{Median}(|x_i - \\text{Median}(X)|)$. The median has a breakdown point of $50\\%$, meaning up to half the sample can be replaced by arbitrary infinite values without moving the median to infinity. Multiplying MAD by $1 / \\Phi^{-1}(0.75) \\approx 1.4826$ (or $0.6745$ in the numerator) yields a robust, unbiased estimator of $\\sigma$ for Gaussian data.

---

### **Q11: Differentiate between Winsorization and Truncation (Clipping).**
* **Answer**: **Winsorization** replaces extreme observations with empirical percentiles learned from the sample (e.g., set all values below the 1st percentile to $P_{0.01}$ and above 99th to $P_{0.99}$). **Clipping** enforces deterministic physical or domain boundaries (e.g., credit scores clipped to $[300, 850]$).

---

### **Q12: Why is Mahalanobis distance superior to Euclidean distance for multivariate outlier detection?**
* **Answer**: Euclidean distance assumes isotropic (spherical), uncorrelated variance across all dimensions. If features are correlated, Euclidean distance misjudges extremity. Mahalanobis distance scales deviations by the inverse covariance matrix $\\boldsymbol{\\Sigma}^{-1}$, measuring distance along the principal axes of the data ellipsoid.

---

### **Q13: How does Isolation Forest isolate anomalies, and why is it $O(n \\log n)$?**
* **Answer**: Isolation Forest recursively partitions data by randomly selecting a feature and a split value between its min and max. Anomalies reside in low-density regions and require far fewer random splits to isolate (shorter tree path length $h(x)$). Because trees are grown to shallow depths without computing pairwise distances, time complexity scales as $O(t \\cdot \\psi \\log \\psi)$, where $\\psi$ is subsample size (typically 256).

---

### **Q14: Explain why tree-based models (Random Forest, XGBoost) are still susceptible to data quality errors.**
* **Answer**: While tree split rules are invariant to monotonic transformations, **data quality errors (e.g. age = 250, loan = -999) corrupt tree learning**. A decision tree will isolate `-999` into dedicated pure leaf nodes, assigning extreme probability predictions to that bogus value and overfitting noise.

---

### **Q15: What is the difference between exact row duplicates, entity duplicates, and accidental duplicates?**
* **Answer**:
  * **Exact Duplicates**: Every column is identical across rows (caused by network retries; safe to drop).
  * **Entity Duplicates**: Same entity primary key (e.g. `customer_id`) appears multiple times with differing attributes (caused by longitudinal events; requires aggregation or latest-timestamp selection).
  * **Accidental Duplicates**: Collisions on business keys (same user, timestamp, and amount; caused by double-click submissions; requires deduplicating on compound keys).

---

### **Q16: How do you design an imputation strategy for a feature that is structurally non-applicable?**
* **Answer**: Never impute with mean, median, or MICE! Structural non-applicability (e.g. `spouse_income` for unmarried applicants) should be encoded deterministically: fill with a domain-appropriate constant (e.g. `0.0`) and create a companion categorical or binary indicator (`has_spouse = 0`).

---

### **Q17: Why must outlier treatment parameters be learned exclusively on the training partition?**
* **Answer**: Calculating outlier fences or Winsorization percentiles on the combined dataset leaks information about the test set distribution into the training pipeline. If the test set contains an extreme spike, the learned upper bound would be inflated, altering training representations.

---

### **Q18: What is the Chi-Square distribution assumption in Mahalanobis outlier detection?**
* **Answer**: If $X \\sim \\mathcal{N}_p(\\boldsymbol{\\mu}, \\boldsymbol{\\Sigma})$, then the squared Mahalanobis distance $D_M^2 = (X - \\boldsymbol{\\mu})^T \\boldsymbol{\\Sigma}^{-1} (X - \\boldsymbol{\\mu})$ follows a central Chi-Square distribution with $p$ degrees of freedom: $D_M^2 \\sim \\chi^2_p$. Outliers are flagged when $1 - F_{\\chi^2_p}(D_M^2) < \\alpha$.

---

### **Q19: Explain the masking and swamping problems in multivariate outlier detection.**
* **Answer**:
  * **Masking**: A cluster of multiple outliers inflates the covariance matrix, making other outliers appear close to the center and causing false negatives.
  * **Swamping**: Outliers distort the covariance centroid, causing normal inliers to appear far from the centroid and causing false positives.
  * *Remedy*: Use Minimum Covariance Determinant (MCD) estimators (`EllipticEnvelope`).

---

### **Q20: Why should you never use `ffill` or `bfill` on cross-sectional tabular data?**
* **Answer**: Cross-sectional tabular rows represent independent entities (different customers). Row $i+1$ has no physical continuity with row $i$. Applying `ffill()` fills a customer's missing attribute with an unrelated person's data based purely on file sorting order.

---

### **Q21: How do you evaluate imputation quality when ground truth is unknown in production?**
* **Answer**: Conduct an **Empirical Masking Benchmark**:
  1. Take the subset of fully observed records.
  2. Artificially mask a matching proportion of values under the hypothesized missingness mechanism.
  3. Impute and calculate MAE, RMSE, and Wasserstein distance against true values.
  4. Train the downstream model on imputed data and compare cross-validation AUC/F1.

---

### **Q22: Why does `np.log1p(x)` fail on negative numbers, and how should it be guarded?**
* **Answer**: $\\log(z)$ is undefined in real numbers for $z \\leq 0$. `np.log1p(x)` computes $\\log(1 + x)$, which is undefined for $x < -1$. If a column contains negative financial balances, it must be guarded by clipping `s.clip(lower=0.0)` or using a signed Yeo-Johnson power transformation.

---

### **Q23: What are the 4 quantitative pillars of an enterprise Data Quality Scorecard?**
* **Answer**:
  1. **Completeness**: Proportion of non-missing cells.
  2. **Validity**: Conformance to domain ranges, data types, and vocabularies.
  3. **Consistency**: Agreement across cross-column rules and temporal chronology.
  4. **Uniqueness**: Absence of unauthorized duplicate records or primary key collisions.

---

### **Q24: How does high collinearity affect Iterative Imputer (MICE)?**
* **Answer**: In MICE, each feature is regressed against all other features. Severe multicollinearity causes unstable OLS coefficients. This is why Scikit-Learn's default estimator is `BayesianRidge`, which applies $L_2$ regularization priors to prevent matrix singularity.

---

### **Q25: What is the danger of "over-cleaning" a training dataset prior to modeling?**
* **Answer**: Over-cleaning purges legitimate extreme observations (VIP clients, fraud attacks, market crashes). The resulting model learns an artificially low-variance distribution, underpredicts risk, fails on high-value inputs, and exhibits high generalization error in production.
"""))

    # Section 57: 15 Advanced Production Interview Scenarios
    cells.append(('markdown', """---

## 57. 15 ADVANCED PRODUCTION INTERVIEW SCENARIOS

---

### **Scenario 1: Massive Missingness in High-Cardinality Zip Code**
* **Question**: In an insurance claim model, `zip_code` is missing in $35\\%$ of records. How do you handle this?
* **Answer**: Do not impute with the most frequent zip code (which would dump $35\\%$ of users into one neighborhood). Group by higher-level geographical hierarchies (state, metropolitan area) or map zip code to demographic aggregates (median neighborhood income) and impute the continuous aggregate with group-median, retaining a binary `zip_code_missing` indicator.

---

### **Scenario 2: Asymmetric Extreme Wealth Distribution in Wealth Management**
* **Question**: In an investment app, $0.1\\%$ of accounts hold $> \\$10\\text{M}$, while the median is $\\$1,500$. Linear regression predictions are erratic.
* **Answer**: Do not drop the high-net-worth clients! Use a two-stage hurdle/ensemble model: Stage 1 classifies whether an account is mass-retail vs private-wealth; Stage 2 fits separate models or applies a log-log power transformation with Huber loss to resist tail leverage.

---

### **Scenario 3: Sensor Latency Outage in Autonomous Fleet**
* **Question**: LIDAR telemetry experiences 200ms dropouts when driving under tunnels.
* **Answer**: Treat as a time-series Kalman Filter state-estimation problem. Fuse dead-reckoning IMU (inertial measurement unit) and wheel-odometry sensors to propagate vehicle state through the tunnel, bounding uncertainty.

---

### **Scenario 4: High-Dimensional Imputation with 500 Features**
* **Question**: A dataset has 500 features and 100,000 rows with $10\\%$ missingness. KNN imputer crashes with out-of-memory errors.
* **Answer**: KNN has $O(N^2 \\cdot P)$ complexity. Replace KNN with a chained sequence of `SimpleImputer(add_indicator=True)` and MissForest (Random Forest imputer) fitted on the top 30 most predictive features selected via mutual information, or use matrix factorization (SoftImpute).

---

### **Scenario 5: Testing for Target Leakage in Missing Indicators**
* **Question**: A model's validation AUC jumps from 0.72 to 0.98 when you add missing indicators. What do you do?
* **Answer**: Treat this as an immediate alarm for target leakage! Interview data engineering and business teams to trace the data-generating process. Check if the missing indicator correlates with a post-event operational action (e.g. customer service rep only filled the field after loan default).

---

### **Scenario 6: Mixed Data Types in Multivariate Outlier Detection**
* **Question**: How do you detect multivariate outliers when features include continuous income, ordinal education, and nominal city?
* **Answer**: Classical Mahalanobis distance fails on categorical data. Use Gower's distance with PAM (Medoid clustering), or train an unsupervised Autoencoder on one-hot encoded features and use reconstruction error as the anomaly score.

---

### **Scenario 7: Date of Birth in the Future**
* **Question**: $0.05\\%$ of credit applicants have birth dates in 2035. What is the root cause and remediation?
* **Answer**: Two-digit year parsing bug (e.g. `'35'` parsed as 2035 instead of 1935). Fix the upstream parsing logic with an explicit pivot year rule: if `year > current_year`, subtract 100 years.

---

### **Scenario 8: Regulatory Fair Lending Audit of Outlier Removal**
* **Question**: The CFPB audits your credit underwriting pipeline and finds you dropped all borrowers with $> 5$ support calls as "outliers".
* **Answer**: This is a major regulatory compliance violation. Support call volume may correlate with protected classes or accessibility needs. Reinstate the borrowers, winsorize the feature at the 99th percentile, and demonstrate absence of disparate impact.

---

### **Scenario 9: Cold-Start Missingness in E-Commerce Recommendation**
* **Question**: New users have zero purchase history. How do you feed them into collaborative filtering models?
* **Answer**: Fall back to content-based features (acquisition channel, device OS, geo-IP location) and populate initial embeddings with the population centroid or popularity-weighted Bayesian average.

---

### **Scenario 10: Skewed Target Variable in Regression**
* **Question**: Customer Lifetime Value (LTV) is zero for $70\\%$ of users and ranges up to $\\$50,000$ for the rest.
* **Answer**: Standard OLS regression fails. Use a Two-Part Hurdle Model: Part 1 uses Logistic Regression to predict $P(\\text{LTV} > 0)$; Part 2 uses a Gamma or Log-Normal GLM on positive spenders.

---

### **Scenario 11: Production Schema Drift (New Unseen Category)**
* **Question**: A new `employment_type = 'Gig-Worker'` appears in production inference that was not present in the training data.
* **Answer**: If using standard OneHotEncoder without protection, it throws an error. Always set `OneHotEncoder(handle_unknown='ignore')` in production pipelines, which encodes unseen categories as all zeros.

---

### **Scenario 12: High-Frequency Transaction Double-Click Deduplication**
* **Question**: Payment gateway receives identical charges for the same customer 300ms apart.
* **Answer**: Idempotency key deduplication. Create a deterministic hash `hash(customer_id, amount, floor(timestamp, 5_seconds))` and reject matching hashes within a 5-second sliding window.

---

### **Scenario 13: Imputing Missing Values in Survival Analysis**
* **Question**: In patient survival modeling, clinical covariates are missing for subjects who died early.
* **Answer**: Missingness is MNAR. Standard imputation causes severe survival bias. Use multiple imputation with the Nelson-Aalen cumulative hazard estimator and event indicator included as covariates.

---

### **Scenario 14: Unsupervised Anomaly Detection Threshold Calibration**
* **Question**: Isolation Forest outputs continuous anomaly scores. How do you pick the decision threshold without ground-truth labels?
* **Answer**: Use Extreme Value Theory (EVT) / Peak-Over-Threshold (POT) approach, or calibrate the threshold against operational capacity (e.g. fraud operations team can review exactly 200 cases per day, so set threshold at the 99.8th percentile).

---

### **Scenario 15: Pipeline Degradation Post-Deployment (Concept Drift in Missingness)**
* **Question**: Six months after deployment, model accuracy drops $15\\%$. Feature values look normal, but nullity in `debt` dropped from $18\\%$ to $1\\%$.
* **Answer**: The application UI made `debt` a mandatory field. The model relied on `debt_missing=1` as a primary risk predictor. With nullity gone, the model's learned weights are misaligned. Retrain the model on data collected after the UI change.
"""))

    # Section 58: Data Quality Decision Trees
    cells.append(('markdown', """---

## 58. DUAL PRODUCTION DECISION TREES

### **Tree 1: Missing Data Treatment Protocol**

```
                         IS THE ATTRIBUTE MISSING?
                                    │
                                   YES
                                    │
                                    ▼
                     Can it be recovered upstream?
                     (Cache, re-query DB, fix bug)
                            ┌───────┴───────┐
                           YES              NO
                            │               │
                            ▼               ▼
                        RECOVER     Is it structurally
                                     non-applicable?
                                    ┌───────┴───────┐
                                   YES              NO
                                    │               │
                                    ▼               ▼
                                SET 0 / N/A   Is missingness
                                + INDICATOR    informative?
                                              (MAR / MNAR)
                                             ┌──────┴──────┐
                                            YES            NO (MCAR)
                                             │             │
                                             ▼             ▼
                                        IMPUTE VIA     Is N > 100k &
                                        MICE / KNN     Missing < 2%?
                                        + INDICATOR   ┌────┴────┐
                                                     YES        NO
                                                      │         │
                                                      ▼         ▼
                                                   LISTWISE   MEDIAN /
                                                   DELETION   MODE FILL
```

---

### **Tree 2: Extreme Outlier Treatment Protocol**

```
                       IS THE VALUE EXTREME?
                                 │
                                YES
                                 │
                                 ▼
                     Is it physically impossible?
                     (Age=250, Credit=999, Loan=-500)
                            ┌────┴────┐
                           YES        NO
                            │         │
                            ▼         ▼
                        DOMAIN    Is it a legitimate
                        REPAIR    high-value event?
                        (Clip /   (VIP client, Black Swan)
                        Set NaN)     ┌────┴────┐
                                    YES        NO (Malfunction/Typo)
                                     │         │
                                     ▼         ▼
                                 Does model  PURGE OR
                                tolerate it? IMPUTE
                                ┌────┴────┐
                               YES        NO (OLS / KNN / PCA)
                                │         │
                                ▼         ▼
                             RETAIN    WINSORIZE /
                            UNTOUCHED  LOG-TRANSFORM
```
"""))

    # Section 59: Master Cheat Sheet
    cells.append(('markdown', """---

## 59. MASTER DATA QUALITY & PREPROCESSING CHEAT SHEET

| Operation | Syntax | When to Use | Critical Limitations |
|---|---|---|---|
| **Null Audit** | `df.isna().sum()` | First step of every EDA | Does not detect sentinel values (`-999`, `'Unknown'`) |
| **Complete Drop** | `df.dropna(subset=[cols])` | Low MCAR missingness ($<2\\%$) | Severe power loss and MAR selection bias |
| **Simple Impute** | `SimpleImputer(strategy='median', add_indicator=True)` | Baseline tabular imputation | Shrinks variance; dilutes correlations |
| **KNN Impute** | `KNNImputer(n_neighbors=5, weights='distance')` | Complex multivariate relationships | $O(N^2)$ complexity; requires pre-scaling |
| **Iterative Impute**| `IterativeImputer(estimator=BayesianRidge())` | Gold standard for MAR data | Higher compute time; sensitive to collinearity |
| **Time Fill** | `df['val'].ffill(limit=2)` | Chronological time series only | Never use on cross-sectional tabular data |
| **IQR Detection** | `Q1 - 1.5*IQR`, `Q3 + 1.5*IQR` | Non-parametric univariate screening | Flags legitimate tail values in skewed data |
| **Z-Score** | `(x - mean) / std` | Gaussian distributed features | Severe masking failure on skewed or dirty data |
| **Robust Z-Score**| `0.6745 * (x - median) / MAD` | Unscreened data with potential blunders | $50\\%$ breakdown point; assumes unimodal data |
| **Mahalanobis** | `mahalanobis(u, v, inv_cov)` | Correlated multivariate screening | Requires invertible covariance; assumes Gaussian |
| **Isolation Forest**| `IsolationForest(contamination=0.02)` | Non-parametric multidimensional anomaly | Contamination is a hyperparameter, not ground truth |
| **Winsorization**| `series.clip(lower=p01, upper=p99)` | Taming high leverage in linear models | Destroys natural tail ranking at boundary |
| **Log Transform** | `np.log1p(series)` | Heavy right-skewed positive features | Undefined for negative values |
| **Range Validation**| `s.between(min_val, max_val)` | Business and regulatory domain gates | Requires explicit domain knowledge thresholds |
| **Deduplication** | `df.drop_duplicates(subset=keys)` | Purging ingestion retries | Dropping without key understanding destroys history |
| **Pipeline** | `Pipeline([('imp', ...), ('sc', ...)])` | Mandatory production encapsulation | All transformers must adhere to `fit`/`transform` |
"""))

    # Section 60: 50 Common Mistakes
    cells.append(('markdown', """---

## 60. 50 COMMON MISTAKES IN MISSING DATA, OUTLIERS & DATA QUALITY

1. Assuming all missing data is MCAR without testing associations.
2. Blindly executing `df.dropna()` and destroying the majority of your dataset.
3. Imputing zeros for missing numerical features where zero is a valid quantity.
4. Using mean imputation on heavily right-skewed features (income, spend).
5. Failing to extract missingness indicators on MAR/MNAR features.
6. Fitting an imputer on the combined train + test dataset (data leakage).
7. Imputing structurally non-applicable attributes (e.g. spouse income for single people).
8. Using `ffill()` or `bfill()` on unsorted or cross-sectional tabular data.
9. Backward filling (`bfill`) in time-series forecasting (future lookahead leakage).
10. Running KNN imputer on unscaled features, allowing large-scale features to dominate.
11. Running KNN imputer with $k=5$ on 500,000 rows without subsampling or indexing.
12. Forgetting to set a random seed on stochastic imputers and Isolation Forests.
13. Treating outliers as data errors automatically.
14. Deleting legitimate ultra-high-net-worth clients from financial models.
15. Applying classical Z-score ($|Z| > 3$) to exponential or Pareto distributions.
16. Failing to realize that a single extreme outlier masks all other outliers in Z-scores.
17. Using Euclidean distance instead of Mahalanobis distance for correlated features.
18. Assuming decision tree models are completely immune to data quality errors.
19. Clipping features without documenting business thresholds in code reviews.
20. Calculating Winsorization quantiles on test data during inference.
21. Applying `np.log()` instead of `np.log1p()`, causing `-inf` crashes on zeros.
22. Applying `np.log1p()` to negative numbers without clipping.
23. Assuming Isolation Forest's `contamination` parameter is an objective ground truth.
24. Failing to detect multivariate anomalies that are normal univariately.
25. Dropping duplicates with `df.drop_duplicates()` without checking entity keys.
26. Comparing date strings lexicographically instead of parsing to `pd.to_datetime`.
27. Allowing chronological paradoxes (activity date earlier than registration date).
28. Allowing negative principal balances on loans and debt.
29. Ignoring mixed casing and trailing whitespace before categorical one-hot encoding.
30. Using `s.replace(0, np.nan)` when zero is a legitimate measurement.
31. Hardcoding range checks in ad-hoc scripts rather than reusable pipeline gates.
32. Ignoring cross-column consistency rules (employment years $>$ age).
33. Over-cleaning training data until models only work on median individuals.
34. Running outlier detection on post-imputed data after single-constant median fill.
35. Imputing before removing data entry blunders, corrupting imputer estimates.
36. Performing feature selection before splitting train and test sets.
37. Modifying a pandas slice directly and ignoring `SettingWithCopyWarning`.
38. Using floating point equality (`==`) instead of `np.isclose()`.
39. Forgetting to set `handle_unknown='ignore'` in production `OneHotEncoder`.
40. Creating missingness indicators after imputation has already erased the NaNs.
41. Using MICE on 500 collinear features without regularization, causing singular matrices.
42. Relying on `df.info()` as a comprehensive data quality report.
43. Failing to standardize legacy sentinel codes (`-999`, `9999`) to `np.nan`.
44. Treating customer support calls as normal without checking for acute fraud spikes.
45. Assuming all duplicate customer IDs are errors (ignoring longitudinal event tables).
46. Dropping columns with $> 50\\%$ missingness when the column is an informative fraud signal.
47. Trusting vendor API geocoding coordinates without checking for "Null Island" (0.0, 0.0).
48. Failing to inverse-transform scaled data after KNN imputation.
49. Setting validation gates that only warn rather than halting pipelines on critical failures.
50. Evaluating data cleaning decisions only by training accuracy rather than test set generalization.
"""))

    # Section 61: 3-Hour Final Practical Examination
    cells.append(('markdown', """---

## 61. 3-HOUR FINAL PRACTICAL EXAMINATION: THE CORRUPTED LENDING SYSTEM

### **Exam Instructions:**
You are the Lead Data Quality & Preprocessing Engineer at an enterprise lending platform. You are handed an unfamiliar, raw, corrupted customer dataset (`df_exam_raw`).

Your mission:
1. **Stage 1: Ingestion Audit**: Profile schema, nullity, and duplicate records.
2. **Stage 2: Deterministic Data Quality Enforcement**: Enforce domain ranges, repair categoricals, resolve temporal chronology, and purge redundant duplicates.
3. **Stage 3: Missingness Diagnostics**: Classify mechanisms and engineer informative missingness indicators.
4. **Stage 4: Outlier Treatment**: Winsorize high-leverage continuous variables and clip regulatory limits.
5. **Stage 5: Leak-Free Preprocessing Architecture**: Build an atomic Scikit-Learn `ColumnTransformer` + `Pipeline` workflow.
6. **Stage 6: Estimator Benchmarking & Post-Validation**: Train a baseline risk classifier and generate a final Data Quality Certification Scorecard.
"""))

    cells.append(('code', """# Section 61: Generating the Unfamiliar Exam Dataset (5,000 Records)
np.random.seed(99)
N_exam = 5000

# Base features
exam_ids = [f"EXAM-{i:05d}" for i in range(1, N_exam + 1)]
exam_age = np.random.normal(42, 14, N_exam).round()
exam_income = np.random.exponential(55000, N_exam).round(2) + 15000
exam_credit = np.random.normal(670, 75, N_exam).round()
exam_loan = (exam_income * np.random.uniform(0.1, 0.6, N_exam)).round(2)
exam_emp_years = (np.random.exponential(6, N_exam)).round()
exam_emp_type = np.random.choice(['Salaried', 'Self-Employed', 'Unemployed', 'Retired'], N_exam, p=[0.5, 0.25, 0.15, 0.1])
exam_default = np.random.binomial(1, 0.15, N_exam)

exam_signup = [datetime(2022, 1, 1) + timedelta(days=int(d)) for d in np.random.uniform(0, 1000, N_exam)]
exam_activity = [s + timedelta(days=int(np.random.uniform(10, 200))) for s in exam_signup]

df_exam_raw = pd.DataFrame({
    'customer_id': exam_ids,
    'age': exam_age,
    'annual_income': exam_income,
    'credit_score': exam_credit,
    'loan_amount': exam_loan,
    'employment_years': exam_emp_years,
    'employment_type': exam_emp_type,
    'signup_date': exam_signup,
    'last_activity_date': exam_activity,
    'default_risk': exam_default
})

# INJECT REALISTIC CORRUPTIONS:
# 1. Missingness: MAR income (unemployed omit income)
df_exam_raw.loc[df_exam_raw['employment_type'] == 'Unemployed', 'annual_income'] = np.nan
# MCAR loan amount
df_exam_raw.loc[np.random.rand(N_exam) < 0.08, 'loan_amount'] = np.nan

# 2. Impossible values
df_exam_raw.iloc[10:15, df_exam_raw.columns.get_loc('age')] = 220.0
df_exam_raw.iloc[20:25, df_exam_raw.columns.get_loc('credit_score')] = 999.0
df_exam_raw.iloc[30:35, df_exam_raw.columns.get_loc('loan_amount')] = -800.0

# 3. Categorical corruption
df_exam_raw.iloc[50:70, df_exam_raw.columns.get_loc('employment_type')] = 'salaried '
df_exam_raw.iloc[70:90, df_exam_raw.columns.get_loc('employment_type')] = 'SELF_EMP'

# 4. Chronological paradox
for idx in range(100, 110):
    df_exam_raw.iloc[idx, df_exam_raw.columns.get_loc('last_activity_date')] = df_exam_raw.iloc[idx, df_exam_raw.columns.get_loc('signup_date')] - timedelta(days=50)

# 5. Exact duplicates
dups = df_exam_raw.iloc[:25].copy()
df_exam_raw = pd.concat([df_exam_raw, dups], ignore_index=True)

print(f"Exam Raw Dataset Generated: {df_exam_raw.shape[0]:,} rows x {df_exam_raw.shape[1]} columns")
df_exam_raw.head(3)
"""))

    cells.append(('markdown', """---

### **Official Practical Exam Reference Solution**

Here is the production-grade, 7-stage end-to-end solution:
"""))

    cells.append(('code', """# FINAL PRACTICAL EXAM: COMPLETE REFERENCE SOLUTION
print("=" * 80)
print("STAGE 1: RAW INGESTION AUDIT")
print("=" * 80)
audit_ex = missing_data_report(df_exam_raw)
display(audit_ex)

print("\\n" + "=" * 80)
print("STAGE 2: DETERMINISTIC DATA QUALITY REPAIR")
print("=" * 80)
df_sol = df_exam_raw.drop_duplicates(keep='first').reset_index(drop=True)
print(f"Duplicates purged: {len(df_exam_raw) - len(df_sol)} exact rows removed.")

# Categorical normalization
emp_fix = {'salaried ': 'Salaried', 'salaried': 'Salaried', 'SELF_EMP': 'Self-Employed'}
df_sol['employment_type'] = df_sol['employment_type'].replace(emp_fix).str.strip()

# Domain boundaries: Age, Credit, Loan
df_sol.loc[(df_sol['age'] < 18) | (df_sol['age'] > 105), 'age'] = np.nan
df_sol['credit_score'] = df_sol['credit_score'].clip(300.0, 850.0)
df_sol['loan_amount'] = df_sol['loan_amount'].clip(lower=0.0)

# Chronological repair
time_paradox = df_sol['last_activity_date'] < df_sol['signup_date']
df_sol.loc[time_paradox, 'last_activity_date'] = df_sol.loc[time_paradox, 'signup_date']
print(f"Chronological paradoxes resolved: {time_paradox.sum()} records corrected.")

print("\\n" + "=" * 80)
print("STAGE 3 & 4: PARTITIONING & LEAK-FREE PREPROCESSING PIPELINE")
print("=" * 80)
X_ex = df_sol[['age', 'annual_income', 'credit_score', 'loan_amount', 'employment_years', 'employment_type']]
y_ex = df_sol['default_risk']

X_tr_e, X_te_e, y_tr_e, y_te_e = train_test_split(X_ex, y_ex, test_size=0.20, random_state=42, stratify=y_ex)

num_features = ['age', 'credit_score', 'employment_years']
skew_features = ['annual_income', 'loan_amount']
cat_features = ['employment_type']

skew_prep = Pipeline([
    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
    ('winsor', LearnableWinsorizer(lower_quantile=0.01, upper_quantile=0.99)),
    ('scaler', RobustScaler())
])

num_prep = Pipeline([
    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
    ('scaler', RobustScaler())
])

cat_prep = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

full_preprocessor = ColumnTransformer([
    ('skew', skew_prep, skew_features),
    ('num', num_prep, num_features),
    ('cat', cat_prep, cat_features)
])

final_exam_pipeline = Pipeline([
    ('prep', full_preprocessor),
    ('model', LogisticRegression(max_iter=500, random_state=42))
])

print("\\n" + "=" * 80)
print("STAGE 5: TRAINING, PREDICTION & CERTIFICATION AUDIT")
print("=" * 80)
final_exam_pipeline.fit(X_tr_e, y_tr_e)
y_pred_e = final_exam_pipeline.predict(X_te_e)
y_prob_e = final_exam_pipeline.predict_proba(X_te_e)[:, 1]

print(f"Exam Model Test ROC-AUC: {roc_auc_score(y_te_e, y_prob_e):.4f}")
print("\\nFinal Scorecard on Post-Cleaning Data:")
final_scorecard = compute_quality_scorecard(df_sol)
display(final_scorecard)
"""))

    # Section 62: Professional 20-Point Checklist
    cells.append(('markdown', """---

## 62. PROFESSIONAL 20-POINT DATA QUALITY CHECKLIST

Print this verification protocol before deploying any data pipeline to production:

```text
[X] 1. Schema & Data Types: Verified exact dtypes; no numeric columns stored as object strings.
[X] 2. Sentinel Conversion: Identified and replaced legacy sentinels (-999, 9999, 'Unknown') with np.nan.
[X] 3. Nullity Audit: Quantified missing counts and percentages across all columns.
[X] 4. Missingness Mechanisms: Analyzed MCAR vs MAR; confirmed whether nullity correlates with observed features.
[X] 5. Target Association: Checked if missingness predicts target default; created missing indicators where informative.
[X] 6. Deletion Safety: Verified that complete-case analysis (dropna) does not introduce selection bias.
[X] 7. Imputation Soundness: Imputed skewed features with median/MICE; never used mean on skewed distributions.
[X] 8. Pre-Scaling for Distance: Scaled all features before applying KNN imputation or Mahalanobis distance.
[X] 9. Time-Aware Safety: Never applied ffill/bfill to cross-sectional tabular customer records.
[X] 10. Impossible Demographics: Enforced biological domain bounds (18 <= age <= 105); converted blunders to NaN.
[X] 11. Impossible Financials: Clipped regulatory FICO bounds [300, 850]; verified non-negative loan balances.
[X] 12. Categorical Normalization: Stripped whitespace, standardized casing, and normalized synonyms.
[X] 13. Temporal Chronology: Verified no future timestamps; asserted last_activity >= signup_date.
[X] 14. Duplicate Disentanglement: Separated exact row retries from entity key updates.
[X] 15. Cross-Column Logic: Asserted career years <= age - 16.
[X] 16. Outlier Restraint: Never blindly deleted outliers; preserved legitimate high-value customers.
[X] 17. Controlled Winsorization: Learned percentile bounds strictly on training partition; transformed test partition.
[X] 18. Zero Data Leakage: Encapsulated all statistical transformations within ColumnTransformer and Pipeline.
[X] 19. Unseen Category Defense: Configured OneHotEncoder(handle_unknown='ignore') for production inference.
[X] 20. Post-Validation Audit: Confirmed zero remaining NaNs, infinite values, or shape mismatches in transformed matrix.
```
"""))

    # Section 63: 10 Expert Mental Models
    cells.append(('markdown', """---

## 63. 10 EXPERT MENTAL MODELS FOR DATA QUALITY & CLEANING

### **Mental Model 1: Missingness is Information Until Proven Otherwise**
Never treat missingness as an inconvenient blank space to be erased. The act of non-disclosure is often the single most predictive feature in human and financial telemetry.

### **Mental Model 2: MCAR, MAR, and MNAR are Working Assumptions, Not Mathematical Proofs**
You can never prove the absence of MNAR using only observed data. Statistical choices reflect domain assumptions about the data-generating process.

### **Mental Model 3: An Outlier is Not Automatically an Error**
Extreme points are often where business value resides. Purging outliers deletes VIP spenders, market crashes, and fraud attacks.

### **Mental Model 4: Detect First, Investigate Second, Treat Third**
Detection is a mathematical calculation; treatment is a business decision. Never automate destructive data dropping.

### **Mental Model 5: Domain Context Trumps Statistical Heuristics**
No statistical rule ($1.5 \\times \\text{IQR}$, $|Z| > 3$, $50\\%$ nullity) overrides physical reality or business logic.

### **Mental Model 6: Imputation Alters the Distribution**
Imputation is an active statistical intervention. Single constant imputation reduces variance; random sample disrupts covariance; MICE preserves both. Choose consciously.

### **Mental Model 7: Deletion Often Introduces More Bias Than Retention**
Dropping incomplete rows under MAR distorts your sample into an unrepresentative subpopulation.

### **Mental Model 8: Validation Rules Should Reflect Business Contracts**
Translate physical and legal requirements into automated unit tests. Enforce contracts at the ingestion boundary.

### **Mental Model 9: Preprocessing Decisions Must Be Documented and Auditable**
In enterprise systems, undocumented cleaning is technical debt. Maintain an explicit Preprocessing Decision Log.

### **Mental Model 10: The Goal is Not "Clean Data"; the Goal is "Reliable Inference"**
The objective is not an aesthetically pleasing Gaussian curve; it is a resilient system that produces accurate, generalizable real-world decisions.
"""))

    # Section 64: Day 47 Mastery Checklist
    cells.append(('markdown', """---

## 64. DAY 47 MASTERY CHECKLIST

Confirm your command of all 28 core competencies:

```text
[X] 1. I understand Rubin's missing data taxonomy: MCAR, MAR, and MNAR.
[X] 2. I understand why MNAR cannot be mathematically proven from observed data alone.
[X] 3. I can build a production missing data audit reporting counts, percentages, and severity tiers.
[X] 4. I can visualize missingness matrices and heatmaps using pure Matplotlib and Seaborn.
[X] 5. I can calculate and interpret a nullity correlation matrix.
[X] 6. I know when to engineer explicit binary Missingness Indicators.
[X] 7. I can measure statistical association between feature missingness and business targets.
[X] 8. I understand the mathematical power loss and selection bias of listwise deletion.
[X] 9. I can debunk the arbitrary "50% missing column drop" rule using a 6-factor evaluation framework.
[X] 10. I understand the statistical distortions of mean/median imputation: variance shrinkage and correlation attenuation.
[X] 11. I can implement reproducible Random Sample Imputation.
[X] 12. I can implement Group-wise Imputation with global fallbacks.
[X] 13. I understand why forward/backward filling must never be applied to cross-sectional tabular data.
[X] 14. I can configure, scale, and execute Scikit-Learn's KNNImputer.
[X] 15. I understand the round-robin chained equations of IterativeImputer (MICE).
[X] 16. I can conduct a controlled ground-truth masking benchmark to evaluate MAE and RMSE.
[X] 17. I can classify outliers into 4 categories: legitimate extremes, entry errors, malfunctions, and rare events.
[X] 18. I can implement Tukey's IQR fences for standard (1.5x) and extreme (3.0x) outliers.
[X] 19. I understand the masking effect of classical Z-scores on contaminated data.
[X] 20. I can implement Median Absolute Deviation (MAD) Robust Z-scores with a 50% breakdown point.
[X] 21. I can implement percentile Winsorization and domain-grounded clipping.
[X] 22. I can reduce skewness using np.log1p transformations.
[X] 23. I understand algorithm sensitivity to outliers across Linear, KNN, SVM, PCA, and Tree models.
[X] 24. I can detect multivariate outliers using Mahalanobis distance and Isolation Forest.
[X] 25. I can write automated validation gates for ranges, categorical vocabularies, and temporal sequences.
[X] 26. I can compute an automated 4-Pillar Data Quality Scorecard.
[X] 27. I can construct custom Scikit-Learn transformers adhering to BaseEstimator and TransformerMixin.
[X] 28. I can engineer an end-to-end, leakage-free ColumnTransformer and Pipeline workflow.
```
"""))

    # Section 65: Day 48 Preview
    cells.append(('markdown', """---

## 65. DAY 48 CURRICULUM PREVIEW

Congratulations on conquering **Day 47: Advanced Missing Data, Outlier Treatment & Data Quality**!

Tomorrow, on **Day 48**, Phase 5 continues with:
### **Advanced Feature Transformation & Scaling**
* **Normalization vs Standardization**: Deep dive into $L_1, L_2$, Min-Max, Z-score, and MaxAbs scalers.
* **Power Transformations**: Box-Cox (strictly positive) vs Yeo-Johnson (handling zeros and negative numbers).
* **Quantile Transformations**: Mapping arbitrary continuous empirical distributions to Uniform or Gaussian densities.
* **Categorical Representation Strategies**: Target Encoding, CatBoost Encoding, Frequency/Count Encoding, and Weight of Evidence (WoE).
* **Rare Category Handling**: Minimum frequency thresholds and grouping tails into `'Other'`.
* **Feature Transformation Pipelines**: Designing composite transformation workflows with validation benchmarks.

*See you on Day 48!*
"""))

    return cells
