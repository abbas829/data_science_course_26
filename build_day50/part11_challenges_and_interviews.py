"""
part11_challenges_and_interviews.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Sections 48 & 49:
- Sec 48: 20 Scenario-Based Feature Engineering Challenges with Complete Expert Answers
- Sec 49: 30 Advanced Technical Interview Questions with In-Depth Answers
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 48: 20 Scenario-Based Challenges
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 48. 20 Scenario-Based Feature Engineering Challenges

Here are 20 complex, real-world business scenarios encountered by Principal Machine Learning Engineers, complete with strategic answers:

---

### Challenge 1: Annual Income and Monthly Spend — Financial Burden Representation
* **Scenario**: You have `annual_income` and `monthly_spend`. What features best describe financial stress?
* **Expert Answer**:
  1. `annualized_burn_rate = (monthly_spend * 12) / (annual_income + eps)`: Values $> 1.0$ indicate living in structural cash deficit.
  2. `discretionary_cash_flow = (annual_income / 12) - monthly_spend`: Absolute dollar margin per month.
  3. `paycheck_to_paycheck_flag = np.where(monthly_spend >= 0.90 * (annual_income / 12), 1, 0)`.

---

### Challenge 2: Multi-Year Transaction History — Capturing Behavioral Evolution
* **Scenario**: You have 3 years of timestamped purchase records. How do you represent customer behavior at inference time?
* **Expert Answer**:
  1. **Recency**: Days elapsed since the last purchase relative to prediction date.
  2. **Frequency Acceleration**: Ratio of transactions in the last 30 days vs. annualized 30-day baseline ($\text{count}_{30d} / (\text{count}_{365d} / 12)$).
  3. **Monetary Drift**: Difference between average ticket size in the last 60 days vs. customer lifetime median.
  4. **Volatility**: Standard deviation of inter-purchase intervals in days.

---

### Challenge 3: Sudden Dramatic Performance Jump in Validation
* **Scenario**: You add a single new feature and your test ROC-AUC jumps from 0.74 to 0.998. What must you immediately investigate?
* **Expert Answer**:
  Target leakage! A jump of that magnitude on tabular business data almost never reflects authentic predictive discovery. Immediately audit:
  1. Does the feature record an action taken *in response to* the target event? (e.g. `late_fee_assessed`, `account_suspended_flag`, `cancellation_survey_score`).
  2. Was the feature populated after the outcome occurred?
  3. Is there an identity lookup leakage (e.g. user ID hash or internal CRM status flag that changes upon default)?

---

### Challenge 4: High-Cardinality Categorical with 500 Categories
* **Scenario**: You have a categorical column (e.g. `merchant_category_code` or `zip_code`) with 500 levels. What are your architectural options?
* **Expert Answer**:
  1. **Frequency Encoding**: Replace each category with its empirical probability in the training set ($P(c \in \text{Train})$).
  2. **Target Encoding (with Out-of-Fold cross-validation and smoothing)**: Replace category with smoothed target mean $S_i = \alpha \cdot \bar{y}_c + (1 - \alpha) \cdot \bar{y}_{\text{global}}$.
  3. **Rare Level Grouping**: Collapse categories with $< 1\%$ representation into a single `'Other'` category.
  4. **Entity Embeddings**: Train a low-dimensional dense embedding (e.g. 16-D) via PyTorch/TensorFlow or CatBoost.

---

### Challenge 5: Cold-Start Records with Missing Denominators
* **Scenario**: Calculating `spend / num_transactions` for newly signed-up customers where `num_transactions = 0`.
* **Expert Answer**:
  Use `safe_ratio(spend, num_transactions, fill_value=0.0)`. Furthermore, engineer a companion binary indicator `has_zero_transactions = (num_transactions == 0).astype(int)`. This provides tree models with an explicit categorical split to separate cold-start users from established dormant users.

---

### Challenge 6: Highly Volatile Seasonal Sales
* **Scenario**: E-commerce sales spike 800% during Black Friday / Cyber Monday. How do you prevent month features from overfitting?
* **Expert Answer**:
  1. Decompose calendar effects into **cyclical coordinates**: $\sin(2\pi \cdot \text{month}/12)$ and $\cos(2\pi \cdot \text{month}/12)$.
  2. Create explicit **holiday proximity features**: `days_to_nearest_major_holiday` and binary indicator `is_black_friday_window`.
  3. Use year-over-year percentage change rather than raw dollar differences.

---

### Challenge 7: Skewed Wealth Distributions with Negative Values
* **Scenario**: Net worth can be $-\$500,000$ (insolvent student/medical debt) or $+\$50,000,000$. Standard `np.log1p` fails on negative numbers.
* **Expert Answer**:
  Implement the **Signed Logarithmic Transformation**:
  $$f(x) = \text{sign}(x) \cdot \ln(1 + |x|)$$
  This preserves the negative sign, compresses multi-million dollar variances into symmetric ranges, and maps zero smoothly to zero.

---

### Challenge 8: Micro-Transactions vs. Whales
* **Scenario**: Gaming platform where 99% of purchases are $\$0.99$ and 1% are $\$5,000.00$.
* **Expert Answer**:
  1. Engineer percentile rank: `df['spend_percentile_in_cohort']`.
  2. Create whale indicator: `is_top_1_percent_spender`.
  3. Calculate Gini coefficient of transaction amounts per user.

---

### Challenge 9: Real-Time Fraud Latency Constraints (< 10ms)
* **Scenario**: Model must score credit card swipes within 10ms at point-of-sale. You want multi-month aggregations.
* **Expert Answer**:
  Do NOT compute group aggregations on historical database tables during the REST call! Pre-compute rolling aggregations asynchronously in an in-memory streaming Feature Store (e.g. Redis, Feast, Hopsworks). The live API payload passes only `customer_id` and `current_amount`; the pipeline executes a low-latency key-value lookup in Redis to retrieve pre-computed 30-day aggregates.

---

### Challenge 10: Multi-Currency International Transactions
* **Scenario**: Transactions recorded in USD, EUR, JPY, GBP, and INR.
* **Expert Answer**:
  1. Convert all monetary figures to a single base currency (USD) using the **historical exchange rate on the transaction date** (prevent lookahead bias!).
  2. Engineer an indicator: `is_foreign_currency_transaction`.
  3. Calculate the ratio of foreign currency spend to total monthly spend.

---

### Challenge 11: Non-Stationary Time Series Drift
* **Scenario**: Macroeconomic inflation causes average customer debt to increase 15% across two years.
* **Expert Answer**:
  Avoid using raw dollar amounts as unnormalized inputs. Rely heavily on **scale-invariant domain ratios** (e.g. `debt_to_income`, `spend_to_income`, `balance_to_debt`). Ratios remain stable and interpretable across macroeconomic inflation cycles.

---

### Challenge 12: Sparse Interaction Spaces
* **Scenario**: Cross-product of two categorical features (e.g. `job_title` x `city`) produces 50,000 levels with 98% having count = 1.
* **Expert Answer**:
  Do not one-hot encode the cross product. Group both variables into high-level macro clusters before interacting (e.g. `industry_tier` x `city_tier`), yielding only $4 \times 3 = 12$ dense, statistically meaningful interaction levels.

---

### Challenge 13: Sensor Telemetry Anomaly Detection
* **Scenario**: IoT temperature sensors sampled at 100Hz.
* **Expert Answer**:
  Transform raw time-series windows into frequency-domain and statistical features:
  1. Rolling standard deviation, skewness, and kurtosis over 5-second windows.
  2. Exponential Moving Average (EMA) delta: `temp_current - temp_ema_60s`.
  3. Spectral power in frequency bands using Fast Fourier Transform (FFT).

---

### Challenge 14: Clinical Patient Vital Signs
* **Scenario**: Hospital patient records contain blood pressure, heart rate, and oxygen saturation over 24 hours.
* **Expert Answer**:
  1. Shock Index: $\text{Heart Rate} / \text{Systolic BP}$ (established clinical marker for occult shock).
  2. Mean Arterial Pressure (MAP): $(2 \times \text{Diastolic BP} + \text{Systolic BP}) / 3$.
  3. Vital sign instability: Coefficient of variation ($\sigma / \mu$) over the past 6 hours.

---

### Challenge 15: Subscription Churn with Incomplete Usage Records
* **Scenario**: SaaS customers log in intermittently; days without login have missing rows.
* **Expert Answer**:
  Forward-fill state features, but explicitly engineer:
  1. `days_since_last_login`.
  2. `login_frequency_trend`: logins in last 14 days divided by logins in prior 14 days.
  3. Companion missingness indicator: `is_telemetry_silent_last_7d`.

---

### Challenge 16: Supply Chain Lead Time Estimation
* **Scenario**: Predicting delivery delay given shipping distance, warehouse origin, and carrier.
* **Expert Answer**:
  1. Distance-to-carrier speed proxy: `distance_km / carrier_historical_avg_speed`.
  2. Origin congestion ratio: `current_warehouse_open_orders / warehouse_rated_capacity`.
  3. Weather hazard index along shipping corridor.

---

### Challenge 17: Search Engine Query Relevance
* **Scenario**: Matching user search queries to product catalog titles.
* **Expert Answer**:
  1. Jaccard similarity between query tokens and product title tokens.
  2. Levenshtein edit distance ratio.
  3. Exact substring match indicator: `is_query_exact_in_title`.
  4. Cosine similarity between dense BERT sentence embeddings.

---

### Challenge 18: Ad Click-Through Rate (CTR) Cold-Start
* **Scenario**: New advertisements launched with zero historical impressions.
* **Expert Answer**:
  1. Fall back to **hierarchical group averages**: Advertiser historical CTR $\to$ Campaign category CTR $\to$ Global network CTR.
  2. Compute visual and text embeddings from ad creative images and copy.

---

### Challenge 19: Regulatory Fairness and Protected Proxies
* **Scenario**: Underwriting model must comply with Fair Housing / ECOA laws prohibiting race/gender bias.
* **Expert Answer**:
  1. Audit feature correlations against protected classes. If `zip_code` or `high_school_name` exhibits $> 0.85$ correlation with protected demographics, it acts as a discriminatory proxy and must be pruned.
  2. Replace geographical proxies with asset-based ratios (DTI, loan-to-value).

---

### Challenge 20: Overfitting from Feature Over-Generation
* **Scenario**: An automated feature generation library generated 4,500 features for a 5,000-row training set. Model has 99% train accuracy, 52% test accuracy.
* **Expert Answer**:
  1. Prune all features with zero variance or $> 95\%$ missingness.
  2. Compute correlation matrix and prune collinear pairs with $|r| > 0.90$.
  3. Perform L1-regularized feature selection (Lasso / ElasticNet) or Tree-based Permutation Importance to select the top 30–50 domain-justified features.
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Markdown — Section 49: 30 Advanced Technical Interview Questions
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 49. 30 Advanced Technical Interview Questions & Answers

---

### Q1: What is the formal difference between feature extraction, feature creation, and feature transformation?
**Answer**:
* **Feature Extraction**: Projecting high-dimensional raw unstructured inputs (pixels, audio waveforms, text documents) into a lower-dimensional latent space (e.g. PCA, t-SNE, autoencoders, CNN embeddings).
* **Feature Creation**: Synthesizing entirely new domain representations from existing structured variables via mathematical formulas, aggregations, ratios, or external datasets (e.g. DTI, customer tenure, AOV).
* **Feature Transformation**: Modifying the mathematical scale or distribution of an existing feature without altering its fundamental information content (e.g. StandardScaler, MinMax, Box-Cox, QuantileTransformer).

---

### Q2: Why can a ratio feature drastically improve a linear model's performance while barely changing a deep decision tree?
**Answer**:
A linear model can only separate classes using a linear hyperplane: $\sum w_i x_i + b = 0$. It cannot evaluate $x_1 / x_2 \ge c$ because that represents a hyperbolic decision boundary ($x_1 \ge c \cdot x_2$). Passing the explicit ratio linearizes the boundary in the model's coordinate space. A decision tree, in contrast, can approximate the hyperbolic boundary via orthogonal step-functions, though providing the ratio still saves tree depth and sample complexity.

---

### Q3: What is "Target Leakage", and how does it manifest in feature engineering?
**Answer**:
Target leakage occurs when candidate features incorporate information that is causally or temporally downstream of the target outcome, or when the feature is calculated using information not available at prediction time. In credit default, including `account_status_in_collections` is target leakage because accounts are sent to collections *after* defaulting.

---

### Q4: Explain the difference between Target Leakage and Train-Test Contamination.
**Answer**:
* **Target Leakage**: The feature itself inherently encodes the future or the target label (e.g. `refund_amount` predicting `order_returned`). It fails in production even if properly split.
* **Train-Test Contamination**: The mathematical calculation of a valid historical feature used test/validation set statistics (e.g. calculating global mean or frequency table on the entire dataset prior to splitting).

---

### Q5: When should a feature NOT be created? Give three distinct criteria.
**Answer**:
1. When it cannot be calculated consistently at production inference time (operational SLA failure).
2. When it represents an illegal or unapproved regulatory proxy for protected demographic classes.
3. When it is perfectly collinear ($|r| \approx 1.0$) with an existing feature and adds zero marginal information while increasing model variance.

---

### Q6: How do you handle division by zero when engineering ratios in high-throughput production systems?
**Answer**:
Implement a vectorized `safe_ratio` function that:
1. Adds a small numerical epsilon ($\epsilon = 10^{-7}$) or masks zeros.
2. Imputes zero/invalid denominators with a domain-appropriate neutral fill value (typically $0.0$).
3. Clips the resulting ratio between realistic domain boundaries (e.g. $[0, 50]$) to prevent extreme outlier explosion.

---

### Q7: Why is quantile binning (`pd.qcut`) generally safer than equal-width binning (`pd.cut`) for skewed monetary variables?
**Answer**:
Equal-width binning divides $[min, max]$ into equal segments. When data has extreme right skewness (e.g. income from $\$15\text{k}$ to $\$5\text{M}$), $99\%$ of samples fall into the very first bin, while the remaining bins are virtually empty. Quantile binning ensures that every bin contains exactly the same number of observations ($N / q$), maximizing informational entropy and preventing sparse split errors.

---

### Q8: What is lookahead bias, and how do you design time-aware aggregation features to prevent it?
**Answer**:
Lookahead bias occurs when historical aggregations include event records timestamped *after* the prediction cutoff point $T_0$. To prevent it, enforce a strict temporal filter:
$$\text{Feature}(u, T_0) = \text{Agg}\left( \{ \text{Event}_i \mid \text{Event}_i.\text{user} = u \;\wedge\; \text{Event}_i.\text{timestamp} < T_0 \} \right)$$

---

### Q9: Why must frequency encoding tables be computed strictly on the training set?
**Answer**:
Computing frequency encoding on the full dataset leaks the category distribution of the validation/test set into the training features. If a rare category appears 10 times in test but only once in train, its full-dataset frequency will artificially signal higher prevalence than what was historically observed, invalidating CV error estimates.

---

### Q10: How does Simpson's Paradox corrupt multi-level aggregation features?
**Answer**:
Simpson's Paradox occurs when an average of averages does not equal the true weighted average:
$$\frac{1}{K} \sum_{k=1}^K \bar{x}_k \neq \frac{\sum x_i}{N}$$
Computing `avg_spend` by averaging monthly average tickets biases the metric toward months with low volume. Aggregations must always be computed from raw sums and counts: $\sum \text{amount} / \sum \text{count}$.

---

### Q11: Explain the mathematical mechanism of the Box-Cox and Yeo-Johnson transformations.
**Answer**:
Power transformations seek a parameter $\lambda$ that maximizes the normality of the feature distribution:
* **Box-Cox**: Requires strictly positive values ($x > 0$):
  $$y^{(\lambda)} = \frac{x^\lambda - 1}{\lambda} \quad (\lambda \neq 0), \quad \ln(x) \quad (\lambda = 0)$$
* **Yeo-Johnson**: Extends Box-Cox to accommodate negative and zero values through piecewise continuous transformations.

---

### Q12: How do interaction features affect the VIF (Variance Inflation Factor) in regression models?
**Answer**:
Creating an interaction $X_1 \cdot X_2$ where $X_1$ and $X_2$ are positive and non-centered introduces extreme structural multicollinearity ($VIF > 100$). To mitigate this, center both variables around their training means before multiplying:
$$\text{Interaction} = (X_1 - \mu_1) \times (X_2 - \mu_2)$$

---

### Q13: What is the primary operational advantage of implementing feature engineering inside a scikit-learn `Pipeline`?
**Answer**:
It enforces strict computational reproducibility and eliminates data leakage by ensuring that all stateful parameters (scalers, imputers, frequency maps) are fitted strictly on training folds during cross-validation, and applied identically to test or production scoring payloads without manual preprocessing scripts.

---

### Q14: How do you evaluate whether a new engineered feature is genuinely useful?
**Answer**:
Conduct a controlled **Ablation Study**:
1. Fix the baseline cross-validation split and hyperparameter seed.
2. Train the model with and without the feature.
3. Measure the statistical significance of metric improvement ($\Delta \text{ROC-AUC}$ or $\Delta F_1$).
4. Compute **Permutation Importance** on holdout folds. If permutation importance is $\le 0$, the feature adds noise and must be pruned.

---

### Q15: Why can high-cardinality categorical features mislead tree-based feature importance?
**Answer**:
In decision trees, features with many unique values (e.g. zip codes, customer IDs) offer vastly more numerical candidate split thresholds. Trees can achieve high in-sample purity reductions by splitting on idiosyncratic random noise in high-cardinality features, inflating their Gini/MDI importance despite poor generalization.

---

### Q16: How do you encode cyclical date features like hour of day (0-23) or month of year (1-12)?
**Answer**:
Map the discrete integer onto a unit circle using sine and cosine transformations:
$$x_{\sin} = \sin\left(\frac{2\pi \cdot t}{T}\right), \quad x_{\cos} = \cos\left(\frac{2\pi \cdot t}{T}\right)$$
This preserves the cyclical continuity where hour 23 and hour 0 are distance 1 apart rather than 23 apart.

---

### Q17: What is the risk of using `PolynomialFeatures` with `degree >= 3`?
**Answer**:
Combinatorial explosion of feature dimensions ($O(p^d)$). For 50 features at degree 3, the number of columns explodes to over 23,000, creating severe memory exhaustion, extreme multicollinearity, and catastrophic overfitting.

---

### Q18: What is a "proxy feature", and why is it dangerous in regulated industries?
**Answer**:
A proxy feature is a non-protected variable that is highly correlated with a legally protected demographic attribute (e.g. neighborhood zip code serving as a proxy for race). In credit and hiring models, using proxy features violates disparate impact regulations (ECOA, EEOC) even if race or gender is omitted.

---

### Q19: When engineering features from event logs, how do you decide the optimal lookback window (e.g. 7d vs 30d vs 90d)?
**Answer**:
Domain alignment and empirical cross-validation. A 7-day window captures immediate shocks and acute anomalies (e.g. fraud or server crash); a 30-day window captures monthly billing cycles; a 90-day window captures quarterly baseline trends. Computing the ratio between short-term and long-term windows (velocity) frequently yields the strongest predictive signal.

---

### Q20: What is the difference between Gini Feature Importance and Permutation Feature Importance?
**Answer**:
* **Gini (Mean Decrease in Impurity)**: Computed during training based on how much each feature split reduced node impurity. Fast, but biased toward high-cardinality features and calculated on training data.
* **Permutation Importance**: Computed on holdout validation data by randomly shuffling a single feature's column and measuring the drop in model evaluation metric. Unbiased, model-agnostic, and reflects true generalization impact.

---

### Q21: What is a "cold-start" feature, and how do you handle it in production?
**Answer**:
Cold-start occurs when an entity (new customer or product) has no historical transaction records. Aggregated features (total spend, avg ticket) evaluate to `NaN` or 0. Solutions:
1. Impute missing aggregates with global training medians or segment medians.
2. Engineer an explicit binary indicator `is_cold_start = 1`.
3. Rely on static demographic or ingestion features until activity thresholds are reached.

---

### Q22: Why should you avoid computing group statistics using target labels ($y$) without out-of-fold cross-validation?
**Answer**:
Direct target encoding ($X_{\text{enc}} = \text{mean}(y \mid \text{group})$) causes severe target leakage. The model learns to memorize group target means rather than generalizable signals. To prevent leakage, compute target encodings using **K-Fold out-of-fold partitions with additive smoothing / shrinkage toward the global prior**.

---

### Q23: How does feature scaling interact with feature engineering?
**Answer**:
Feature creation should precede feature scaling. First engineer domain ratios, log transforms, and interaction terms so that the underlying mathematical relationships ($A / B, A \cdot B$) reflect genuine physical units. Once all features exist, apply `StandardScaler` or `RobustScaler` across the entire resulting matrix inside a pipeline.

---

### Q24: What is the purpose of adding a companion binary missingness indicator?
**Answer**:
When missingness is **Missing Not at Random (MNAR)**, the very fact that a value is missing conveys strong predictive signal (e.g. a borrower refusing to disclose income or a patient skipping a diagnostic test). A companion indicator `is_missing_income = df['income'].isna().astype(int)` preserves this behavioral signal even after the continuous column is imputed with the median.

---

### Q25: How do you verify that an engineered feature is numerically stable across floating-point platforms?
**Answer**:
1. Check for infinite values (`np.isinf`) and NaNs (`np.isnan`).
2. Verify behavior on boundary values ($0, -1, 10^{12}, -10^{12}$).
3. Assert that machine epsilon differences ($\epsilon = 10^{-16}$) do not flip output categories.
4. Unit test across Linux (x86_64) and ARM architectures with fixed random seeds.

---

### Q26: Explain the difference between cumulative features and windowed rolling features.
**Answer**:
* **Cumulative Features**: Aggregated over the entire lifespan of the entity ($t_0 \to T_{\text{pred}}$), reflecting lifetime value or total tenure experience. Highly dependent on entity age.
* **Windowed Rolling Features**: Aggregated strictly over a fixed preceding time delta ($T_{\text{pred}} - \Delta t \to T_{\text{pred}}$), reflecting current operating velocity and momentum independent of lifetime tenure.

---

### Q27: Why do tree models benefit from monotonic transformations of features in certain edge cases?
**Answer**:
While decision tree split points are invariant to strictly monotonic transformations of individual features, gradient boosting algorithms place regularized penalties on split candidates and leaf weights. Compressing heavy-tailed distributions via `log1p` clusters extreme outliers closer to the distribution body, allowing trees to find more robust, less sample-sparse split thresholds.

---

### Q28: What is "Feature Drift", and how does feature engineering mitigate or exacerbate it?
**Answer**:
Feature drift occurs when the distribution $P(X)$ changes over time while the conditional distribution $P(y \mid X)$ remains unchanged (covariate shift). Engineering unnormalized raw dollar amounts exacerbates drift under macroeconomic inflation. Engineering scale-invariant ratios ($A / B$) and percentile ranks mitigates drift by anchoring features to invariant relative proportions.

---

### Q29: What is the role of domain knowledge in modern automated feature engineering (AutoFE)?
**Answer**:
AutoFE tools (Featuretools, Deep Feature Synthesis) can mechanically generate thousands of permutations of mathematical operators, but they lack semantic awareness. They cannot distinguish a standard banking solvency ratio ($\text{Debt} / \text{Income}$) from nonsense ($\text{Age} / \text{ZIP\_Code}$). Domain knowledge guides search constraints, filters non-viable combinations, and defines semantic feature hierarchies.

---

### Q30: How do you document feature definitions for enterprise governance and auditing?
**Answer**:
Maintain a centralized **Feature Store Catalog** documenting:
1. Feature Name & Semantic Version.
2. Formal Mathematical Equation.
3. Source Tables & Ingestion Timestamps.
4. Business Definition & Regulatory Ownership.
5. Leakage Risk & Temporal Constraints.
6. Permissible Value Bounds & Missingness Strategy.
7. Downstream Consumer Models.
"""))

    return cells
