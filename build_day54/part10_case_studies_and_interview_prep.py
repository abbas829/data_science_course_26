"""
part10_case_studies_and_interview_prep.py
Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
Sections 46 & 47: Five Real-World Case Studies & 40 Comprehensive Interview Questions and Answers.
"""

def get_cells():
    cells = []

    # Section 46
    cells.append(('markdown', """---

## 46. Five Real-World Enterprise Case Studies

In this section, we examine five comprehensive industry case studies illustrating how entity-level and group-based feature engineering powers modern machine learning systems.

---

### Case Study 1 — Real-Time Payment Fraud Detection
- **Business Problem:** An international payments processor handles 50 million card transactions daily with a 0.08% fraud rate. Machine learning models must score transactions within 40 milliseconds at authorization.
- **Entity Structure:** Fact Table: `Transactions`. Dimension Tables: `Cardholders`, `Merchants`, `Terminal_Devices`, `Issuing_Banks`.
- **Feature Design:**
  - Ratio of transaction amount to cardholder's 30-day median spending.
  - Number of distinct countries visited by cardholder in the past 24 hours.
  - Out-of-fold smoothed merchant fraud rate over past 90 days ($m=50$).
  - Terminal-level transaction velocity (transactions per minute).
- **Leakage Risks:** Including the current transaction in velocity counters; utilizing chargeback outcomes that take 60 days to settle to predict immediate fraud.
- **Validation:** Strict out-of-time chronological validation with a 30-day reporting latency gap.
- **Evaluation:** Precision at 90% Recall, Area Under the Precision-Recall Curve (PR-AUC), and False Positive Ratio.
- **Business Interpretation:** Relative deviation features caught 74% of card-not-present fraud bursts while reducing legitimate customer card declines by 38%.

---

### Case Study 2 — High-Volume E-Commerce Conversion & Churn
- **Business Problem:** An online marketplace seeks to predict 30-day customer churn and identify cross-selling opportunities across 10 million active users.
- **Entity Structure:** Fact Tables: `Order_Events`, `Cart_Additions`, `Search_Sessions`. Dimension Tables: `Users`, `Products`, `Sellers`, `Brands`.
- **Feature Design:**
  - Customer purchase frequency relative to their registration cohort baseline.
  - Shannon entropy of purchased product categories (specialist vs. generalist).
  - Seller product return rate relative to the category median.
  - Recency, Frequency, and Monetary (RFM) decile ranks within customer geographic region.
- **Leakage Risks:** Using post-period cart activities; computing customer lifetime value including post-churn returns.
- **Validation:** Windowed backtesting (6-month feature window, 30-day observation window, 30-day outcome window).
- **Evaluation:** Lift at Top Decile, ROC-AUC, and Churn Prevention Net Revenue.
- **Business Interpretation:** Category diversity entropy and seller return rate deviations improved churn early-warning lead time from 7 days to 24 days.

---

### Case Study 3 — Consumer Credit Risk & Default Prediction
- **Business Problem:** A digital neobank automates personal loan underwriting decisions. The model predicts the probability of 90+ days delinquency within 12 months of origination.
- **Entity Structure:** Fact Table: `Bank_Account_Transactions`, `Prior_Loan_Installments`. Dimension Tables: `Borrowers`, `Employers`, `Credit_Bureaus`.
- **Feature Design:**
  - Borrower monthly net cash-flow variability ($CV = \\sigma_{\\text{income}} / \\mu_{\\text{income}}$).
  - Out-of-fold smoothed default rate per employer industry code ($m=100$).
  - Ratio of requested loan installment to median monthly disposable balance.
  - Hierarchical debt-to-income deviation relative to the regional income tier.
- **Leakage Risks:** Utilizing loan restructuring status or post-origination collection calls as features.
- **Validation:** Cohort-based out-of-time validation on loans originated in prior calendar years.
- **Evaluation:** Gini Coefficient, Kolmogorov-Smirnov (KS) statistic, and Default Rate at 15% Approval Cutoff.
- **Business Interpretation:** Employer industry smoothed default rates and cash-flow volatility reduced portfolio write-offs by \$12 million annually while maintaining loan origination volume.

---

### Case Study 4 — Retail Demand Forecasting & Inventory Optimization
- **Business Problem:** A national supermarket chain with 450 stores forecasts daily store-SKU unit sales 14 days in advance to prevent stockouts and minimize perishables spoilage.
- **Entity Structure:** Fact Table: `Daily_Store_SKU_Sales`. Dimension Tables: `Stores`, `SKUs`, `Subcategories`, `Distribution_Centers`.
- **Feature Design:**
  - SKU sales volume relative to store-level department average sales.
  - Store-level promotional elasticity: ratio of discounted unit lift to chain-wide lift.
  - Subcategory stockout rate in surrounding geographic cluster.
  - Exponential moving average of store-SKU sales over 7, 28, and 84 days.
- **Leakage Risks:** Incorporating promotional calendars that were revised after the forecast generation date; using contemporaneously recorded chain sales.
- **Validation:** Rolling origin temporal backtesting with a 14-day forecast horizon blackout window.
- **Evaluation:** Weighted Absolute Percentage Error (WAPE), Root Mean Squared Scaled Error (RMSSE).
- **Business Interpretation:** Hierarchical department benchmark ratios improved fresh produce demand forecasts by 18.4%, reducing organic waste by 9%.

---

### Case Study 5 — Enterprise Customer Lifetime Value & Micro-Segmentation
- **Business Problem:** A B2B SaaS platform clusters 25,000 corporate tenants into actionable service tiers based on usage intensity and expansion likelihood.
- **Entity Structure:** Fact Table: `API_Call_Logs`, `Seat_Licenses`, `Support_Tickets`. Dimension Tables: `Enterprises`, `Industries`, `Sales_Reps`.
- **Feature Design:**
  - Active user license utilization ratio (Monthly Active Users / Total Purchased Seats).
  - Support ticket resolution friction relative to peer corporate size cohort.
  - API call volume growth rate relative to industry-specific median trajectory.
  - Bipartite feature breadth: number of enterprise software integrations connected per account.
- **Leakage Risks:** Including expansion contract values signed in the evaluation quarter.
- **Validation:** Cross-sectional quarterly cohort analysis with 12-month tenure tracking.
- **Evaluation:** Silhouette Score, Davies-Bouldin Index, and Downstream Expansion Revenue Correlation.
- **Business Interpretation:** Feature breadth and license utilization deviation cleanly segmented high-potential accounts, doubling enterprise upsell win rates.
"""))

    # Section 47
    cells.append(('markdown', """---

## 47. Advanced Technical Interview Preparation (40 Questions & Model Answers)

This section provides 40 battle-tested technical interview questions spanning four difficulty tiers.

---

### Tier 1: Fundamentals (Questions 1 to 10)

**Q1: What is entity-level feature engineering, and how does it differ from row-level feature engineering?**
> **Answer:** Row-level feature engineering transforms attributes within an individual observation (e.g., extracting day of week or log-transforming transaction amount). Entity-level feature engineering aggregates information across multiple historical events belonging to a distinct business entity (e.g., customer, merchant, product) to build persistent behavioral profiles, baselines, and variance metrics.

**Q2: What is the internal execution difference between `groupby().agg()` and `groupby().transform()` in Pandas?**
> **Answer:** `agg()` reduces the dataset dimension, returning a DataFrame with one row per unique group key containing the summary scalar. `transform()` computes the group statistic and broadcasts the result back across the original row index, returning an object of identical length and index alignment as the input.

**Q3: Explain the difference between `df.groupby('key').size()` and `df.groupby('key').count()`.**
> **Answer:** `size()` counts the total number of rows in each group, including `NaN` values. `count()` counts only non-null values in the specified column(s). In data quality auditing, `size() - count()` yields the missing value count per group.

**Q4: What is Named Aggregation in Pandas and why is it preferred over dictionary aggregation?**
> **Answer:** Introduced in Pandas 0.25, Named Aggregation uses keyword arguments (`new_col=('source_col', 'agg_func')`) to produce a clean, single-level column index with deterministic names in a single operation, avoiding fragile multi-index tuple flattening.

**Q5: What are the three phases of the Split-Apply-Combine paradigm?**
> **Answer:** 1. **Split:** Data is partitioned into subsets based on unique keys using an internal hash table. 2. **Apply:** An aggregation, transformation, or filtering function is executed independently on each partition. 3. **Combine:** The partial results are concatenated into a consolidated output structure.

**Q6: Why does calculating the sample standard deviation on a singleton group ($N=1$) produce `NaN`?**
> **Answer:** Sample standard deviation uses $N-1$ degrees of freedom in Bessel's correction: $s = \\sqrt{\\frac{\\sum (x - \\bar{x})^2}{N-1}}$. For $N=1$, the denominator is $1-1=0$, resulting in division by zero and returning `NaN`.

**Q7: How should degrees-of-freedom `NaN` values in group standard deviation features be handled?**
> **Answer:** They should be filled with `0.0`. A group with one observation exhibits zero observed sample variance.

**Q8: What is a dimension table versus a fact table in relational database modeling?**
> **Answer:** A fact table contains event records, numerical measurements, and transactional foreign keys (e.g., transactions, logs). A dimension table contains descriptive context and metadata about entities (e.g., customer demographics, merchant categories).

**Q9: What is group-relative feature engineering?**
> **Answer:** Transforming an absolute measurement into a normalized deviation or ratio relative to the entity's or cohort's baseline (e.g., $\\text{amount} / \\bar{x}_{\\text{customer}}$). It answers: *Is this event typical for this specific entity?*

**Q10: Why must you implement safe division when constructing ratio features?**
> **Answer:** If an entity has zero historical baseline (e.g., zero returns or zero spend), dividing by the group mean causes division by zero, generating `inf` or `NaN` which crashes linear models, neural networks, and tree algorithms.

---

### Tier 2: Intermediate (Questions 11 to 20)

**Q11: What is an accidental Many-to-Many ($M:M$) join explosion, and how do you prevent it in Pandas?**
> **Answer:** If the right-hand dimension/summary table contains accidental duplicate keys, a left merge matches each left row to multiple right rows, multiplying the total row count and duplicating facts and labels. Prevent it using `pd.merge(..., validate='many_to_one')`, which raises a `MergeError` if right keys are non-unique.

**Q12: How do you calculate a safe group z-score in Pandas?**
> **Answer:** Standardize using group mean and standard deviation via `transform()`, while applying a zero-variance guard: when $\\sigma_{\\text{group}} \\le \\epsilon$ or $N=1$, set $Z=0.0$ to prevent infinite division.

**Q13: Why are robust group moments (Median, MAD, IQR) superior to mean and standard deviation for financial transactions?**
> **Answer:** Financial data is heavily skewed and Pareto-distributed. Extreme outliers pull the sample mean upward and inflate standard deviation quadratically, masking true anomalies. Median and Median Absolute Deviation (MAD) are resistant to up to 50% contamination by outliers.

**Q14: What is Shannon Diversity Entropy, and what signal does it capture in customer feature engineering?**
> **Answer:** $H = -\\sum p_i \\log_2(p_i)$ measures the dispersion of a categorical distribution. High entropy indicates diverse behavior across multiple categories; low entropy indicates focused activity. In fraud and account takeover, a sudden spike in channel or category entropy signals unauthorized access.

**Q15: What is hierarchical feature engineering?**
> **Answer:** Cascading statistical benchmarks across nested entity levels (e.g., $Transaction \\to Customer \\to Segment \\to Region$) and computing deviations across tiers, separating individual behavior from peer cohort norms.

**Q16: When should you use multi-key grouping (e.g., `['customer_id', 'product_category']`)?**
> **Answer:** When behavioral dynamics depend on the intersection of two entities. For example, a customer's spending on electronics may be completely distinct from their grocery spending.

**Q17: What is the primary risk of high-cardinality multi-key grouping?**
> **Answer:** Sparsity and micro-groups. The Cartesian product generates thousands of cells with $N=1$ or $N=0$, producing noisy, high-variance estimates that overfit unless smoothed.

**Q18: What is bipartite degree in the context of entity feature engineering?**
> **Answer:** The count of unique counterparties an entity connects with in the transaction graph (e.g., unique merchants visited by a customer, or unique customers served by a merchant).

**Q19: How do you measure pair-wise interaction strength without a graph database?**
> **Answer:** By grouping on the composite pair key `groupby(['customer_id', 'merchant_id'])['transaction_id'].transform('count')` to determine how often that specific pair has interacted.

**Q20: Why is `groupby().apply()` generally discouraged for simple aggregations in Pandas?**
> **Answer:** `apply()` executes in an unvectorized Python loop, incurring massive interpreter overhead. Native Cython-optimized methods like `agg()`, `transform()`, and named aggregations are often 50x to 100x faster.

---

### Tier 3: Advanced (Questions 21 to 30)

**Q21: What is Target-Based Aggregation (Mean Target Encoding) and why is it effective?**
> **Answer:** Replacing a high-cardinality categorical entity with the posterior mean of the target variable conditioned on that entity ($P(Y=1 \\mid E=g)$). It compresses thousands of sparse categories into a single, highly dense continuous dimension directly optimized for the objective.

**Q22: Why does naive target encoding cause severe cross-validation overoptimism?**
> **Answer:** When an entity's target rate is computed including the current row's label, the row's own target leaks into its feature. In rare groups ($N=1$), the feature perfectly equals the label, enabling the model to achieve 100% training score by memorization without learning generalizable patterns.

**Q23: How does Out-of-Fold (OOF) Target Encoding eliminate target leakage?**
> **Answer:** The training data is split into $K$ folds. For any observation in fold $k$, its target-encoded feature is calculated exclusively using data from the remaining $K-1$ folds. Its own label is mathematically excluded from its feature calculation.

**Q24: State the formula for Empirical Bayes Smoothing in target encoding and explain its parameters.**
> **Answer:** $\\text{SmoothedRate}_g = \\frac{n_g \\bar{y}_g + m \\mu}{n_g + m}$, where $n_g$ is group size, $\\bar{y}_g$ is empirical group target mean, $\\mu$ is global training target prior, and $m$ is smoothing weight. For small groups ($n_g \\ll m$), the estimate regresses toward $\\mu$; for large groups ($n_g \\gg m$), it converges to $\\bar{y}_g$.

**Q25: What is point-in-time correctness in historical feature engineering?**
> **Answer:** The strict requirement that any feature constructed for an event at timestamp $T$ must only use data available strictly before $T$ ($t < T$). No future records or labels can participate in historical calculation.

**Q26: How do you construct point-in-time cumulative customer spend without lookahead bias?**
> **Answer:** Sort transactions chronologically, group by customer, calculate cumulative sum, and shift by 1: `df.groupby('customer_id')['amount'].apply(lambda s: s.cumsum().shift(1)).fillna(0.0)`.

**Q27: What is the difference between rolling window aggregation and expanding window aggregation?**
> **Answer:** An expanding window accumulates all historical records from the entity's inception up to the current timestamp ($t < T$). A rolling window restricts accumulation to a fixed lookback horizon (e.g., past 7 days: $[T-7\\text{d}, T)$).

**Q28: Why must rolling windows use `closed='left'` in time-aware feature engineering?**
> **Answer:** By default, rolling windows in Pandas include the right boundary (`closed='right'`), which includes the current event's measurement in its own historical rolling window. Setting `closed='left'` enforces self-exclusion.

**Q29: How should an out-of-fold target encoder score test/validation records?**
> **Answer:** It must NOT use K-fold logic on test data. It maps the pre-computed smoothed rates fitted on 100% of the training data. If an entity is unseen, it falls back to the global training prior $\\mu_{\\text{train}}$. Test labels are NEVER accessed!

**Q30: Why is accuracy a misleading metric when evaluating entity features on fraud detection?**
> **Answer:** Fraud is severely imbalanced (e.g., 0.5% fraud). A naive model predicting constant zero achieves 99.5% accuracy while catching zero fraud. Evaluators must use ROC-AUC, Average Precision (PR-AUC), and Recall at operational Precision thresholds.

---

### Tier 4: Production & Systems (Questions 31 to 40)

**Q31: What is the Cold-Start problem in entity feature engineering, and what is the hierarchical fallback strategy?**
> **Answer:** In inference, newly registered entities possess zero historical records in the feature store. The fallback strategy cascades from micro to macro: Entity baseline $\\to$ Peer Segment baseline $\\to$ Macro-Regional baseline $\\to$ Global training prior, accompanied by an explicit `is_unseen_entity` indicator flag.

**Q32: What is an Entity Feature Store and what architectural problem does it solve?**
> **Answer:** A centralized data management layer that unifies feature definitions, computes offline historical aggregates for training (with point-in-time as-of joins), and serves online low-latency entity snapshots for real-time scoring, eliminating training-serving skew.

**Q33: What is Training-Serving Skew and how does it manifest in entity aggregations?**
> **Answer:** A discrepancy between feature values computed during offline model training versus online inference. It occurs when offline training code uses full-history vectorization while online streaming services calculate rolling micro-batches, or when time boundaries diverge.

**Q34: How do you detect Entity Feature Drift between training and production?**
> **Answer:** Monitor Population Stability Index (PSI), Wasserstein Distance, unseen entity rates, singleton entity rates, and feature missingness over sliding production windows compared to the baseline training distribution.

**Q35: When calculating entity features across 100 million rows, how do you optimize Pandas performance?**
> **Answer:** 1. Downcast numeric dtypes (`float64` $\\to$ `float32`, `int64` $\\to$ `int32`). 2. Convert low-to-medium cardinality strings to `category`. 3. Perform a single multi-column Named Aggregation instead of repeated individual transforms. 4. Avoid Python functions inside `.apply()`.

**Q36: What is a Point-in-Time 'As-Of' Join in feature store architectures?**
> **Answer:** A temporal join that matches an event record at timestamp $T$ with the latest entity state recorded strictly at or before $T$ ($t_{\\text{state}} \\le T$), preventing future state lookahead.

**Q37: Why is it dangerous to normalize entity features using standard scalers fit on the combined train and test set?**
> **Answer:** Fitting scalers across train and test leaks the mean and variance of the test set into training inputs, violating independent testing assumptions. Scalers must be fit strictly on training splits.

**Q38: In credit scoring, how do you handle an entity that changes address or segment midway through history?**
> **Answer:** Use Slowly Changing Dimensions (SCD Type 2) with effective date intervals (`valid_from`, `valid_to`), ensuring transactions join with the entity attributes active at that specific historical timestamp.

**Q39: How does feature ablation validate whether a newly engineered entity feature family provides genuine lift?**
> **Answer:** Train baseline Model $M_0$. Add feature family $F_1$ to create $M_1$. Benchmark $M_1$ vs. $M_0$ on identical out-of-time test partitions. If PR-AUC or business metric improves beyond statistical noise without inflating latency or drift, the feature family is justified.

**Q40: If a newly engineered merchant fraud feature achieves a Random Forest feature importance of 92%, what is your immediate engineering reaction?**
> **Answer:** Investigate for severe target leakage immediately! Real-world predictive signals are distributed; a 92% dominance almost always indicates self-label contamination, post-event backfilling, or target encoding evaluated in-sample without out-of-fold isolation.
"""))

    return cells
