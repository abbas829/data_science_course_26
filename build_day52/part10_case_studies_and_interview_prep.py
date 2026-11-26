"""
part10_case_studies_and_interview_prep.py - Part 10: 5 Practical Case Studies & 40 Technical Interview Questions
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 39: Practical Case Studies Title
    cells.append(('markdown', """### 36. Five Enterprise Case Studies in Categorical Feature Engineering

In real-world data science, categorical feature engineering decisions are dictated by **regulatory requirements, latency budgets, cardinality scale, and interpretability mandates**.

Here are 5 comprehensive industry case studies:

---

#### Case Study 1 — Retail Banking & Credit Risk: Loan Default Prediction
- **Business Problem**: Predict whether a personal loan or credit card applicant will default within 12 months ($y \\in \\{0, 1\\}$).
- **Data Attributes**: `income_group` (6), `education` (5), `occupation` (14), `housing_type` (6), `city` (80), `payment_method` (6), `risk_band` (5).
- **Categorical Analysis**: Strict regulatory requirements (Basel compliance, Fair Lending audit). Linear models are mandated for credit scorecards.
- **Encoding Strategy**:
  - `income_group` & `education`: Explicit Ordinal Encoding or monotonic Weight of Evidence (WOE).
  - `city` & `occupation`: Group rare categories ($<1\\%$); apply Laplace-smoothed WOE and Information Value (IV) screening.
  - `housing_type`: Explicit `"Missing"` category (informative non-MCAR signal).
- **Leakage Risks**: Computing WOE across the entire applicant database before train/validation split.
- **Model & Evaluation**: Regularized Logistic Regression with Scorecard scaling; evaluated via ROC-AUC and Gini coefficient ($2 \\times \\text{AUC} - 1$).
- **Business Interpretation**: WOE enforces strict monotonicity and interpretable point-allocations for credit committee review.

---

#### Case Study 2 — E-Commerce Marketplace: Conversion & Purchase Prediction
- **Business Problem**: Real-time prediction of whether an incoming visitor will purchase an item ($y \\in \\{0, 1\\}$) within a 30-minute session.
- **Data Attributes**: `device_type` (4), `user_region` (8), `product_category` (120), `merchant_id` (45,000), `referrer_channel` (15).
- **Categorical Analysis**: Latency budget is $<15$ milliseconds. `merchant_id` has 45,000 categories with massive long-tail sparsity.
- **Encoding Strategy**:
  - `device_type` & `referrer_channel`: One-Hot Encoding.
  - `product_category`: Frequency Encoding + High-level taxonomy grouping (Parent Category).
  - `merchant_id`: Feature Hashing (`FeatureHasher(n_features=64)`) to avoid maintaining a 45,000-key dictionary in real-time inference microservice memory.
- **Leakage Risks**: Normalizing frequency by real-time incoming session batches.
- **Model & Evaluation**: LightGBM / XGBoost; evaluated via Log-Loss and PR-AUC.
- **Business Interpretation**: Hashing enables sub-10ms scoring without Redis cache misses for new boutique merchants.

---

#### Case Study 3 — Human Resources Analytics: Employee Attrition Forecasting
- **Business Problem**: Forecast whether a high-performing employee will resign within the next two quarters ($y \\in \\{0, 1\\}$).
- **Data Attributes**: `department` (12), `job_role` (35), `education_field` (8), `overtime_status` (2), `career_level` (5), `work_location` (20).
- **Categorical Analysis**: Low-to-moderate sample size ($N \\approx 5,000$). High risk of overfitting.
- **Encoding Strategy**:
  - `overtime_status`: 0/1 binary mapping.
  - `career_level`: Ordinal encoding ($1 < 2 < 3 < 4 < 5$).
  - `department` & `job_role`: Target encoding with high smoothing ($m = 50$) to avoid memorizing small teams.
  - Categorical Interaction: `career_level` $\\times$ `overtime_status` (capturing burnout at junior/mid levels).
- **Leakage Risks**: Target encoding calculated on company-wide data including future resignation waves.
- **Model & Evaluation**: Random Forest / Logistic Regression; evaluated via Recall and F1-Score.
- **Business Interpretation**: Identifies toxic department/role combinations driving voluntary turnover.

---

#### Case Study 4 — Digital Marketing: Omnichannel Campaign Conversion
- **Business Problem**: Optimize ad spend by predicting customer response to multichannel marketing offers ($y \\in \\{0, 1\\}$).
- **Data Attributes**: `acquisition_channel` (6), `device_type` (4), `customer_segment` (5), `creative_variant` (25), `geo_dma` (150).
- **Categorical Analysis**: Heavy interaction effects between device, channel, and creative messaging.
- **Encoding Strategy**:
  - Multi-level pairwise interaction: `acquisition_channel` $\\times$ `device_type` (e.g. `Online_Ad_iOS` vs `Online_Ad_Android`).
  - `creative_variant`: Smoothed out-of-fold target encoding.
  - `geo_dma`: Frequency rank and regional cluster aggregation.
- **Leakage Risks**: In-sample memorization of short-lived campaign creative variants.
- **Model & Evaluation**: CatBoost / Gradient Boosting; evaluated via ROC-AUC and Top-Decile Lift.
- **Business Interpretation**: Doubles ROI by suppressing low-converting channel/device combinations.

---

#### Case Study 5 — Healthcare Analytics: 30-Day Hospital Readmission Risk
- **Business Problem**: Predict whether a discharged patient will experience unplanned hospital readmission within 30 days ($y \\in \\{0, 1\\}$).
- **Data Attributes**: `primary_diagnosis_icd` (850), `physician_specialty` (40), `insurance_type` (5), `discharge_disposition` (18), `hospital_facility` (25).
- **Categorical Analysis**: Strict compliance with HIPAA and clinical explainability.
- **Encoding Strategy**:
  - `primary_diagnosis_icd`: Truncate to 3-character Clinical Classifications Software (CCS) parent codes ($850 \\to 120$ clinical categories), followed by Frequency and Out-of-Fold Target Encoding.
  - `discharge_disposition`: Explicit `"Home"` vs `"Rehab"` vs `"Hospice"` one-hot indicators.
  - `physician_specialty`: Rare category grouping into `"Other_Specialty"`.
- **Leakage Risks**: Using readmission records from the validation period to compute diagnosis target rates.
- **Model & Evaluation**: Regularized Logistic Regression / Cost-Sensitive Random Forest; evaluated via Sensitivity (Recall at 90% Specificity).
- **Business Interpretation**: Enables targeted post-discharge clinical nurse outreach for high-risk diagnostic clusters."""))

    # Section 42: 40 Advanced Interview Questions
    cells.append(('markdown', """### 37. 40 Advanced Technical Interview Questions and Answers

#### Category A: Conceptual Foundations (Questions 1–10)
1. **What is categorical feature engineering and why is it necessary?**
   - *Answer*: Machine learning algorithms operate strictly on real-valued tensors and geometric vector spaces. Categorical feature engineering maps discrete symbols into numerical representations that preserve mathematical properties (orthogonality, order, popularity, or posterior log-odds) without introducing spurious numerical assumptions.
2. **What is the mathematical definition of categorical cardinality?**
   - *Answer*: Cardinality is the number of distinct elements in the category support set: $|\\mathcal{U}(X)| = |\\{x_i \\mid i \\in \\{1, \\dots, N\\}\\}|$. The cardinality ratio is $CR(X) = |\\mathcal{U}(X)| / N$.
3. **What is the difference between nominal and ordinal variables?**
   - *Answer*: Nominal variables have no natural order (only equivalence relations $x_i = x_j$ are valid). Ordinal variables have a strict, transitive monotonic ordering ($c_1 < c_2 < \\dots < c_K$), meaning directional comparisons are valid even if distances are unequal.
4. **Why is one-hot encoding inappropriate for high-cardinality features?**
   - *Answer*: It causes dimensionality explosion, creating huge sparse matrices that exhaust RAM, increase training latency, dilute decision-tree split effectiveness, and degrade the matrix condition number in linear models.
5. **What is the dummy variable trap?**
   - *Answer*: In unregularized linear models with an intercept, $K$ one-hot columns sum exactly to the column vector of ones $\\mathbf{1}$. This creates perfect multicollinearity, making $\\mathbf{X}^T \\mathbf{X}$ non-invertible.
6. **When should you use `drop=None` vs `drop='first'` in scikit-learn's `OneHotEncoder`?**
   - *Answer*: Use `drop='first'` for unregularized OLS linear regression to avoid multicollinearity. Use `drop=None` for regularized models (L1/L2) and tree-based models to ensure symmetric penalization and natural split paths.
7. **Why is arbitrary integer encoding of nominal features dangerous?**
   - *Answer*: It imposes false arithmetic relationships (e.g. $Toyota(2) > BMW(1) > Apple(0)$). Linear models force linear scaling across arbitrary labels, and tree models make meaningless interval splits.
8. **What is frequency encoding and when is it useful?**
   - *Answer*: Frequency encoding replaces a category with its empirical proportion in the dataset ($FE(c) = n_c / N$). It compresses any cardinality into a 1D continuous metric of category popularity.
9. **What is the primary failure mode of frequency encoding?**
   - *Answer*: Frequency collision: two completely different categories with the same occurrence count receive identical numerical values, erasing their identity signal.
10. **What is an indicator variable for missingness?**
    - *Answer*: A binary feature $M_i = \\mathbb{I}(x_i \\text{ is NaN})$ created alongside the imputed column, capturing whether the data absence itself possesses predictive signal.

---

#### Category B: Practical Implementation & Leakage (Questions 11–20)
11. **What is target encoding?**
    - *Answer*: Replacing a category with the expected value of the target conditioned on that category: $TE(c) = \\mathbb{E}[y \\mid X=c]$.
12. **Why does naive target encoding cause catastrophic overfitting?**
    - *Answer*: If computed globally or in-sample, categories with very small sample sizes directly memorize the target label (e.g. 1 sample with $y=1 \\implies TE=1.0$), leaking the ground truth into the feature matrix.
13. **How does Out-of-Fold (OOF) target encoding prevent leakage?**
    - *Answer*: Training data is partitioned into $K$ folds. For each fold, category means are computed strictly using the other $K-1$ folds, guaranteeing that observation $i$'s target value is never used to compute its own feature value.
14. **What is Empirical Bayes smoothing in target encoding?**
    - *Answer*: Shrinking noisy category sample means toward the global prior mean $\\mu$ using formula $TE_{\\text{smooth}} = \\frac{n_c \\bar{y}_c + m \\mu}{n_c + m}$, where $m$ governs shrinkage strength.
15. **How should unseen categories in the test set be handled by a target encoder?**
    - *Answer*: They must fall back directly to the global training target prior mean $\\mu = \\mathbb{E}_{\\text{train}}[y]$.
16. **Why is Leave-One-Out (LOO) target encoding risky for binary classification?**
    - *Answer*: In small categories, the LOO formula $\\frac{\\sum y - y_i}{n_c - 1}$ perfectly inverts the target (e.g. if $n_c=2$, $y_i=1 \\implies TE=0$ and $y_i=0 \\implies TE=1$), allowing the model to invert the feature into a label oracle.
17. **What is Ordered Target Encoding and why is it used in CatBoost?**
    - *Answer*: It processes data along a random permutation stream, computing target statistics strictly from historical preceding observations, eliminating leakage without multi-fold computational overhead.
18. **Why must rare category grouping be learned strictly on the training set?**
    - *Answer*: If learned on the full dataset, test set category counts influence which categories are retained, leaking test distribution information.
19. **How do you configure scikit-learn's `OneHotEncoder` for production inference?**
    - *Answer*: Use `handle_unknown='ignore'` and `sparse_output=False` (or sparse if model supports it), ensuring unseen categories produce zero vectors instead of crashing.
20. **Why should you never use `pd.get_dummies` in a production ML pipeline?**
    - *Answer*: `pd.get_dummies` does not maintain a persistent learned vocabulary. If test data is missing a category or contains a new one, the output columns and dimensions will mismatch the training matrix, crashing the model.

---

#### Category C: Advanced & Statistical Methods (Questions 21–30)
21. **What is Weight of Evidence (WOE)?**
    - *Answer*: $WOE_c = \\ln \\left( \\frac{\\text{Distr}_{\\text{Good}, c}}{\\text{Distr}_{\\text{Bad}, c}} \\right) = \\ln \\left( \\frac{n_{\\text{Good}, c} / N_{\\text{Good}}}{n_{\\text{Bad}, c} / N_{\\text{Bad}}} \\right)$. It measures the log-odds ratio of a category discriminating between classes.
22. **Why is WOE so popular in credit risk scorecards?**
    - *Answer*: Because it linearizes categorical relationships directly with the log-odds of default. In logistic regression, a WOE-transformed feature yields an optimal theoretical coefficient of $\\beta \\approx 1.0$.
23. **How do you handle zero counts in WOE calculation?**
    - *Answer*: Apply Laplace smoothing adjustments (e.g. $+0.5$) to numerator and denominator counts to prevent division by zero or $\\ln(0)$.
24. **What is Information Value (IV) mathematically?**
    - *Answer*: $IV = \\sum_c (\\text{Distr}_{\\text{Good}, c} - \\text{Distr}_{\\text{Bad}, c}) \\times WOE_c$. It is the symmetrized Kullback-Leibler divergence between Good and Bad distributions.
25. **What are the industry threshold benchmarks for Information Value (IV)?**
    - *Answer*: $<0.02$ (unpredictive), $0.02–0.10$ (weak), $0.10–0.30$ (medium), $0.30–0.50$ (strong), $>0.50$ (suspicious / potential target leakage).
26. **What is the Hashing Trick (`FeatureHasher`)?**
    - *Answer*: Applying a hash function $h(x) \\pmod B$ to map category strings directly into a fixed $B$-dimensional space without storing a vocabulary dictionary in memory.
27. **What is the trade-off of Feature Hashing?**
    - *Answer*: Hash collisions. Two different categories mapping to the same bucket add variance, and features lose interpretability, but memory and streaming throughput are bounded.
28. **How does Binary Bit Encoding work?**
    - *Answer*: It assigns each category an integer ID and represents that integer as binary bits, requiring only $\\lceil \\log_2(K) \\rceil$ columns.
29. **What is Population Stability Index (PSI) for categorical data?**
    - *Answer*: $PSI = \\sum (P_{\\text{test}}(c) - P_{\\text{train}}(c)) \\times \\ln(P_{\\text{test}}(c) / P_{\\text{train}}(c))$. It quantifies categorical distribution drift between baseline training and production.
30. **What PSI thresholds trigger model retraining?**
    - *Answer*: $PSI < 0.10$ indicates stability; $0.10 \\le PSI < 0.25$ indicates moderate drift; $PSI \\ge 0.25$ indicates significant drift requiring retraining.

---

#### Category D: Production Architecture & System Design (Questions 31–40)
31. **How do you structure an sklearn Pipeline for mixed categorical types?**
    - *Answer*: Use `ColumnTransformer` with separate `Pipeline` branches for low-cardinality nominals (`OneHotEncoder`), ordinals (`OrdinalEncoder`), and high-cardinality features (`FrequencyEncoder` or custom target encoder).
32. **How do you prevent data leakage during hyperparameter tuning of categorical encoders?**
    - *Answer*: Embed the encoder inside the `Pipeline` passed to `GridSearchCV` or `cross_val_score`, ensuring the encoder fits strictly on the inner training folds.
33. **What is categorical combinatorial explosion?**
    - *Answer*: Synthesizing pairwise interactions ($A \\times B$) between features with high cardinality, generating thousands of sparse pairs with negligible sample counts.
34. **How do you safeguard against combinatorial explosion?**
    - *Answer*: Impose a strict minimum frequency threshold (e.g. $n \\ge 100$ or frequency $\\ge 1\\%$) on the synthesized pairs, mapping all rare combinations into `'Other_Pair'`.
35. **How do you engineer features from a geographic hierarchy (Region $\\to$ State $\\to$ City)?**
    - *Answer*: Calculate macro parent frequency, conditional within-parent frequency ($P(\\text{City} \\mid \\text{State})$), and leakage-safe out-of-fold target rates at both regional and city tiers.
36. **What is the difference between supervised and unsupervised categorical encodings?**
    - *Answer*: Unsupervised encodings (One-Hot, Ordinal, Frequency, Hashing) do not use target labels and have zero target leakage risk. Supervised encodings (Target, WOE) use labels and require cross-fold validation architectures.
37. **How do you test categorical transformers in CI/CD pipelines?**
    - *Answer*: Write unit tests asserting: resilience to unseen categories, resilience to NaNs, preservation of output dimensions, and strict execution of `transform` without target labels.
38. **Why does high-cardinality one-hot encoding hurt tree-based models?**
    - *Answer*: It spreads variance across hundreds of binary splits. At each node, the tree tests a single category against all others, leading to deep, unbalanced trees with high variance and poor feature importance attribution.
39. **How would you handle a categorical feature with 1,000,000 unique values in a real-time scoring API?**
    - *Answer*: Use Feature Hashing (`FeatureHasher`) with 32 or 64 buckets, or high-shrinkage Empirical Bayes target encoding persisted in an in-memory key-value store (e.g. Redis).
40. **What is the golden rule of production categorical feature engineering?**
    - *Answer*: Learn all vocabularies, thresholds, and statistics strictly on training data; always configure fallback paths for unseen and missing categories; and never expose future target labels to feature generation."""))

    return cells
