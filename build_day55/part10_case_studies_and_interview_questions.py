"""
part10_case_studies_and_interview_questions.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Sections 18 & 19: Five Industry Case Studies (with Executable Code) & 40 Rigorous Technical Interview Questions with Answers.
"""

def get_cells():
    cells = []

    # Section 18: Five Industry Case Studies Markdown
    cells.append(('markdown', r"""---

## 18. Five Practical Industry Case Studies

We explore five foundational enterprise machine learning domains where interaction and polynomial feature engineering drive commercial value.

---

### Case Study 1: Credit Risk & Default Prediction (Executable Mini-Project)
- **Business Objective:** Minimize default rates on revolving consumer credit while maximizing loan origination volume.
- **Target Definition:** Binary default indicator (`default_90dpd = 1` if borrower reaches 90 days past due within 12 months).
- **Candidate Features:** `debt_to_income`, `credit_utilization`, `delinquency_count`, `fico_score`, `annual_income`.
- **Key Interactions:**
  1. `utilization_x_dti`: Compounding risk when borrower carries high revolving debt alongside heavy installment debt.
  2. `income_to_loan_ratio`: Fundamental affordability ratio.
  3. `delinquency_per_tenure_year`: Normalized delinquency velocity.
- **Leakage Risk:** Incorporating credit inquiries or payments recorded *after* the loan origination date.
- **Validation Protocol:** Out-of-time vintage cohort validation (e.g., train on 2023 originations, validate on 2024).
- **Model Family:** Monotonic regularized Logistic Regression or LightGBM with monotonic constraints.
- **Primary Metric:** Gini Coefficient / ROC-AUC, Expected Maximum Loss.
"""))

    cells.append(('code', r"""# Case Study 1: Executable Credit Risk Feature Interaction Implementation

df_credit_toy = pd.DataFrame({
    'annual_income': [45_000, 120_000, 30_000, 85_000, 55_000],
    'total_debt': [20_000, 15_000, 25_000, 10_000, 35_000],
    'revolving_utilization': [0.85, 0.20, 0.95, 0.35, 0.75],
    'fico_score': [620, 780, 580, 740, 640],
    'default_90dpd': [1, 0, 1, 0, 1]
})

# Engineer Key Credit Interactions
df_credit_eng = pd.DataFrame(index=df_credit_toy.index)
df_credit_eng['dti_ratio'] = df_credit_toy['total_debt'] / (df_credit_toy['annual_income'] + 1.0)
df_credit_eng['utilization_x_dti'] = df_credit_toy['revolving_utilization'] * df_credit_eng['dti_ratio']
df_credit_eng['income_to_debt_buffer'] = df_credit_toy['annual_income'] - df_credit_toy['total_debt']
df_credit_eng['risk_composite'] = (1000 - df_credit_toy['fico_score']) * df_credit_toy['revolving_utilization']

print("Case Study 1: Credit Risk Engineered Feature Set:")
display(pd.concat([df_credit_toy, df_credit_eng], axis=1))
"""))

    cells.append(('markdown', r"""---

### Case Study 2: Real-Time Payment Fraud Detection (Executable Mini-Project)
- **Business Objective:** Block unauthorized card-not-present transactions with sub-50ms latency.
- **Target Definition:** `is_fraud = 1` (confirmed unauthorized chargeback).
- **Candidate Features:** `amount`, `customer_risk_score`, `time_delta`, `device_trust_score`.
- **Key Interactions:**
  1. `amount_to_customer_mean_ratio`: Spending anomaly relative to personal historical baseline.
  2. `amount_x_risk_score`: High value authorization under low trust profile.
  3. `unrecognized_device_x_late_night`: High-risk contextual convergence.
- **Deployment Consideration:** Engineered features must be computed via low-latency streaming feature stores (e.g., Redis/Feast).
"""))

    cells.append(('code', r"""# Case Study 2: Executable Payment Fraud Interaction Pipeline

df_fraud_toy = pd.DataFrame({
    'txn_amount': [25.0, 1200.0, 50.0, 450.0, 3000.0],
    'cust_hist_avg': [30.0, 80.0, 45.0, 500.0, 100.0],
    'device_trust': [0.95, 0.10, 0.88, 0.90, 0.05],
    'is_fraud': [0, 1, 0, 0, 1]
})

df_fraud_eng = pd.DataFrame(index=df_fraud_toy.index)
# Spend anomaly ratio
df_fraud_eng['spend_ratio_to_hist'] = df_fraud_toy['txn_amount'] / (df_fraud_toy['cust_hist_avg'] + 1e-4)
# Compound risk
df_fraud_eng['amount_x_untrusted_device'] = df_fraud_toy['txn_amount'] * (1.0 - df_fraud_toy['device_trust'])
# Log anomaly factor
df_fraud_eng['log_anomaly_factor'] = np.log1p(df_fraud_eng['spend_ratio_to_hist']) * (1.0 - df_fraud_toy['device_trust'])

print("Case Study 2: Fraud Detection Engineered Features:")
display(pd.concat([df_fraud_toy, df_fraud_eng], axis=1))
"""))

    cells.append(('markdown', r"""---

### Case Study 3: Real Estate Valuation & Hedonic House Price Modeling
- **Business Objective:** Automated valuation model (AVM) for residential mortgage collateral.
- **Target:** Continuous transaction sales price in USD (`price`).
- **Key Interactions:**
  1. `sqft_living_x_neighborhood_tier`: Marginal square foot price scales with location prestige.
  2. `lot_size_to_living_area_ratio`: Proportion of yard to dwelling space.
  3. `age_x_renovation_flag`: Depreciation mitigated by modern rehabilitation.
- **Model Family:** ElasticNet Regression or CatBoost with spatial splines.

---

### Case Study 4: SaaS Subscription Customer Churn Prediction
- **Business Objective:** Identify enterprise accounts at risk of non-renewal 60 days before contract expiration.
- **Target:** `churned = 1` (account fails to renew contract).
- **Key Interactions:**
  1. `active_seats_to_contracted_seats_ratio`: Seat utilization rate.
  2. `ticket_count_x_days_unresolved`: Escalated support friction intensity.
  3. `usage_trend_x_contract_remaining_months`: Usage drop occurring close to contract renewal.
- **Model Family:** Random Forest or Cox Proportional Hazards survival analysis.

---

### Case Study 5: E-Commerce Conversion & Purchase Intent
- **Business Objective:** Predict checkout likelihood within active user session to trigger targeted discount incentives.
- **Target:** `session_purchase = 1`.
- **Key Interactions:**
  1. `cart_value_to_avg_product_price_ratio`: Relative cart volume.
  2. `dwell_time_x_item_view_count`: Browsing depth intensity.
  3. `discount_pct_x_price_sensitivity_score`: Personalized elasticity responsiveness.
- **Model Family:** Logistic Regression or Fast Shallow Tree Ensembles.
"""))

    # Section 19: 40 Technical Interview Questions & Answers
    cells.append(('markdown', r"""---

## 19. Forty Technical Interview Questions & Answers

### Domain 1: Interaction Foundations & Mathematics

1. **What is the mathematical definition of a two-way interaction in a predictive model?**
   *Answer:* A two-way interaction occurs when the effect of predictor $x_1$ on the response $y$ depends on the level of predictor $x_2$. Mathematically, $\\frac{\\partial y}{\\partial x_1} = f(x_2)$, modeled linearly via $\\beta_3 (x_1 \\cdot x_2)$.
2. **How does an interaction feature differ from a simple univariate transformation?**
   *Answer:* A univariate transformation ($f(x_1) = \\log(x_1)$ or $x_1^2$) alters the scale, shape, or linearity of a single feature independently. An interaction ($g(x_1, x_2)$) combines two distinct variables, creating a multi-dimensional joint feature surface.
3. **Can an interaction term be non-multiplicative?**
   *Answer:* Yes. Interactions can be ratios ($x_1 / x_2$), differences ($x_1 - x_2$), logical conjunctions ($A \\land B$), or group-conditioned statistics ($x_1 - \\mu_{x_1 \\mid C}$).
4. **Why do decision tree ensembles handle interactions differently than linear models?**
   *Answer:* A linear model requires interaction terms to be explicitly created because it is an additive hyperplane. Decision trees naturally capture interactions through sequential recursive splitting (split on $x_1$, then split child node on $x_2$).
5. **If decision trees can learn interactions, why should we engineer them explicitly for tree models?**
   *Answer:* Decision trees approximate continuous interactions (like $x_1 / x_2$ or $x_1 \\cdot x_2$) using inefficient axis-aligned step functions, requiring deep trees and excessive sample size. Providing explicit ratios smooths decision boundaries and improves generalization.
6. **What is the mathematical formula for the number of full polynomial features up to degree $d$ for $p$ variables?**
   *Answer:* Excluding the bias term, $N = \\binom{p + d}{d} - 1 = \\frac{(p + d)!}{p! \\, d!} - 1$.
7. **What is the formula for interaction-only features up to degree $d$?**
   *Answer:* $N = \\sum_{k=1}^{\\min(p, d)} \\binom{p}{k}$.
8. **Explain the Strong Heredity Principle in interaction modeling.**
   *Answer:* Strong heredity dictates that an interaction term $x_1 x_2$ may only be included in a model if *both* corresponding main effects $x_1$ and $x_2$ are also included.
9. **Explain the Weak Heredity Principle.**
   *Answer:* Weak heredity allows the inclusion of interaction $x_1 x_2$ as long as *at least one* parent main effect ($x_1$ or $x_2$) is present.
10. **Why does violating heredity create problems with affine coordinate shifts?**
    *Answer:* If main effect $x_1$ is omitted, shifting the origin of $x_1$ ($x_1 \\to x_1 + c$) fundamentally alters the fitted predictions and relative importance of the model, breaking scale invariance.

---

### Domain 2: Categorical & High-Cardinality Crosses

11. **Why is it dangerous to multiply an integer-encoded categorical feature by a continuous feature?**
    *Answer:* Arbitrary integer assignments (e.g., Cat=1, Dog=2, Bird=3) impose a fictitious metric order and scale. Multiplying forces Dog to have twice the effect of Cat, which is arbitrary and invalid.
12. **How should a continuous feature be interacted with a nominal categorical variable?**
    *Answer:* One-hot encode the categorical column and multiply the continuous variable by each binary indicator ($x \\cdot \\mathbb{I}(\\text{cat}=k)$), allowing the model to learn a distinct slope for every category.
13. **What is the combinatorial danger of crossing two high-cardinality categorical features?**
    *Answer:* Cardinality explosion. Crossing two features with cardinalities $|C_1|$ and $|C_2|$ yields up to $|C_1| \\times |C_2|$ distinct levels, leading to extreme sparsity, memory exhaustion, and cold-start errors.
14. **How do you safely control cardinality when creating crossed categorical features?**
    *Answer:* Set a minimum frequency threshold (e.g., must represent $\\ge 0.5\\%$ of training volume), retain only the top $K$ most frequent combinations, and collapse rare or unseen pairs into an `__OTHER__` token.
15. **How should unseen categorical crosses in the test set be handled?**
    *Answer:* They must be mapped deterministically to the `__OTHER__` bucket learned during training, preventing runtime missing value errors or missing column exceptions.

---

### Domain 3: Automated Feature Engineering & Deep Feature Synthesis

16. **What is a "feature primitive" in automated feature engineering?**
    *Answer:* A primitive is a standardized mathematical operation applied across columns (transform primitives like log, square, product) or across entity groups (aggregation primitives like mean, count, std, max).
17. **What is the difference between a transform primitive and an aggregation primitive?**
    *Answer:* Transform primitives operate within individual rows across one or more columns. Aggregation primitives operate across multiple rows grouped by an entity identifier.
18. **What does "feature depth" mean in Deep Feature Synthesis?**
    *Answer:* Feature depth represents the number of cascaded primitive operations applied sequentially across relational paths (e.g., Depth 1: Mean(Amount); Depth 2: Mean(Log(Amount))).
19. **Why is unconstrained feature depth dangerous in automated feature engineering?**
    *Answer:* The search space grows exponentially with depth (combinatorial explosion), consuming massive RAM, slowing execution, and generating thousands of noisy, collinear features.
20. **What is feature provenance and why is it mandatory in production systems?**
    *Answer:* Feature provenance is the explicit metadata record detailing the exact parent inputs, transformation rules, and hyperparameter settings used to construct a synthetic feature, ensuring auditability and reproducible deployment.

---

### Domain 4: Data Leakage & Point-in-Time Correctness

21. **What is point-in-time correctness?**
    *Answer:* The guarantee that any feature calculated for an event at timestamp $T$ uses only data that was strictly known and recorded prior to $T$.
22. **Why does calculating rolling averages without a shift cause data leakage?**
    *Answer:* `df['amt'].rolling(k).mean()` includes the current event's amount in its own historical baseline. It must be written as `df['amt'].shift(1).rolling(k).mean()`.
23. **Can fitting a StandardScaler before train/test splitting cause leakage?**
    *Answer:* Yes. It leaks global mean and variance from validation/test data into the training distribution, slightly biasing scaling parameters.
24. **Why is random K-Fold cross-validation inappropriate for temporal transactional datasets?**
    *Answer:* It leaks future behavioral patterns and customer states into training folds, causing temporal interpolation and overly optimistic validation scores. Chronological splitting is required.
25. **How can entity table merges create silent Cartesian leakage?**
    *Answer:* Joining on non-unique foreign keys without `validate='many_to_one'` silently duplicates transaction rows, distorting evaluation weights and metrics.
26. **What is target leakage in automated feature engineering?**
    *Answer:* When the target column $y$ or downstream consequences of $y$ accidentally enter the primitive transformation library, creating trivial, non-generalizable predictors.
27. **How does out-of-fold target encoding prevent leakage?**
    *Answer:* By computing categorical target means strictly on the remaining $K-1$ training folds, preventing any sample from using its own target value in its feature representation.
28. **Is it leakage to use the validation set to select features?**
    *Answer:* Yes. Selecting features based on validation scores optimizes the feature set to validation noise. Feature selection must occur strictly within training folds.
29. **What is a "label proxy" identifier?**
    *Answer:* An operational database column (like an auto-incrementing transaction ID or post-settlement flag) that correlates with the target due to batch processing artifacts.
30. **Why must transformers save imputation statistics exclusively from the training split?**
    *Answer:* To avoid incorporating validation distribution medians or modes into test data transformations.

---

### Domain 5: Collinearity, Selection & Regularization

31. **Why does polynomial expansion cause severe multicollinearity?**
    *Answer:* Uncentered terms like $x_1$ and $x_1^2$ naturally have high covariance, causing Variance Inflation Factors (VIF) to spike and inflating coefficient standard errors.
32. **How does mean centering mitigate multicollinearity in polynomial features?**
    *Answer:* Centering replaces $x_1$ with $(x_1 - \\bar{x}_1)$, making the linear term and quadratic term $(x_1 - \\bar{x}_1)^2$ orthogonal for symmetric distributions ($Cov(z, z^2) = 0$).
33. **Why is standard scaling mandatory before fitting regularized linear models with interactions?**
    *Answer:* $L_1$ and $L_2$ penalties penalize coefficients uniformly. If unscaled, higher-order terms with massive numerical variances receive unfairly weak penalization compared to smaller terms.
34. **Why can permutation importance be misleading in the presence of interaction terms?**
    *Answer:* Permuting $x_1$ while leaving $x_1 x_2$ unpermuted creates nonsensical records, and the model can leverage the intact cross-product as a proxy, underestimating $x_1$'s true importance.
35. **What is correlation pruning in automated feature selection?**
    *Answer:* Identifying pairs of generated features with absolute Pearson/Spearman correlation above a threshold (e.g., $|r| > 0.90$) and discarding one to reduce redundancy.
36. **How does L1 (Lasso) regularization perform automated interaction pruning?**
    *Answer:* The $L_1$ penalty drives non-essential, redundant interaction coefficients to exactly zero, performing convex feature selection embedded within model fitting.
37. **What is mutual information and why is it useful for interaction screening?**
    *Answer:* Mutual information measures both linear and non-linear dependencies between a continuous feature and a discrete target, making it capable of detecting non-linear synergies that linear correlation misses.
38. **What is the computational complexity of exhaustive pair selection among $p$ features?**
    *Answer:* $\\mathcal{O}(p^2)$ candidate pairs, which becomes computationally prohibitive when evaluating model fits for each pair if $p > 1000$.
39. **When should you prefer a simpler model over a model with 50 engineered interactions?**
    *Answer:* When the simpler model achieves statistically indistinguishable validation metrics while offering lower inference latency, reduced memory usage, and easier operational maintenance.
40. **How do you guarantee production feature consistency when deploying an automated generator?**
    *Answer:* Package the fitted `AutomatedFeatureGenerator` within a serialized Scikit-Learn `Pipeline` (via `joblib`), ensuring identical columns, transformations, and imputations are applied during real-time scoring.
"""))

    return cells
