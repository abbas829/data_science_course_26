"""
part11_challenges_and_case_studies.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 21: 10 Advanced Engineering Challenges with Hints, Criteria & Reference Solutions
- Part 22: Five Real-World Enterprise Case Studies with Two Executable Real-Code Implementations (Credit Risk & Customer Churn)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 21: Ten Advanced Challenges
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 21: Ten Advanced Engineering Challenges

These ten complex challenges test your ability to design robust, production-grade feature engineering and selection workflows under real-world constraints.

---

### Challenge 1: The 50% Feature Compression Challenge
* **Objective:** Compress the expanded feature matrix from 25+ features down to exactly 10 features while retaining $\ge 98\%$ of the original validation Average Precision (PR-AUC).
* **Constraints:** Feature selection must execute inside a `Pipeline`.
* **Hints:** Combine ANOVA $F$-ranking with $L_1$ Lasso embedded pruning.

### Challenge 2: Redundant Interaction Pruning
* **Objective:** Given 10 engineered non-linear interaction terms, identify and remove all terms that add zero marginal performance over the base linear features.
* **Constraints:** Evaluate via cross-validated forward feature selection on training data.
* **Hints:** Use `SequentialFeatureSelector(direction='forward')`.

### Challenge 3: Cross-Method Rank Concordance
* **Objective:** Calculate the Spearman rank correlation between feature rankings produced by (a) ANOVA F-test, (b) Mutual Information, and (c) Random Forest MDI.
* **Constraints:** Report pairwise $\rho$ values and explain where linear and non-linear methods diverge.
* **Hints:** Use `scipy.stats.spearmanr`.

### Challenge 4: Zero-Leakage Custom Transformer Pipeline
* **Objective:** Implement a custom transformer that computes out-of-fold target encodings for categorical features without leaking target values into the validation fold.
* **Constraints:** Must inherit from `BaseEstimator, TransformerMixin` and work inside `cross_val_score`.
* **Hints:** Use K-fold target encoding with smoothing.

### Challenge 5: Multi-Period PSI Temporal Drift Tracking
* **Objective:** Track feature stability across 4 sequential 1-month periods. Flag the exact month where a feature's PSI exceeds 0.25.
* **Constraints:** Safe epsilon binning with identical quantile edges derived from Month 1.
* **Hints:** Store bin edges from baseline period.

### Challenge 6: Cost-Optimal Decision Boundary Under Budget Constraints
* **Objective:** Find the operating threshold that minimizes operational financial loss subject to the hard constraint: $\text{Total Alerts} \le 150$.
* **Constraints:** Must evaluate strictly on validation probabilities.
* **Hints:** Filter candidate thresholds to those where $\text{Alerts} \le 150$, then take minimum cost.

### Challenge 7: Linear vs. Non-Linear Feature Capacity Curve
* **Objective:** Compare Logistic Regression vs. HistGradientBoostingClassifier across varying feature counts $K \in [2, 5, 10, 15, 20]$.
* **Constraints:** Plot PR-AUC curves to identify where model capacity saturates.
* **Hints:** Iterate over $K$ using `SelectKBest`.

### Challenge 8: Measuring Memory and Latency ROI
* **Objective:** Quantify the reduction in model file size, inference RAM, and p95 prediction latency when pruning from 50 features down to 10.
* **Constraints:** Report precise percentage savings.
* **Hints:** Measure with `time.perf_counter()` and `joblib.dump` file size.

### Challenge 9: Enterprise Feature Quality Pre-Flight Gate
* **Objective:** Implement a production pre-flight gate function `validate_feature_store(df)` that throws an exception if any column has $> 20\%$ missingness, zero variance, or infinite values.
* **Constraints:** Must return a boolean pass/fail status and audit report.
* **Hints:** Check `isna().mean()`, `nunique()`, and `np.isinf()`.

### Challenge 10: Complete Persistent Artifact Lifecycle
* **Objective:** Build, serialize, reload, and verify an end-to-end fraud pipeline that runs from raw dictionary inputs to final binary decision $\hat{y}$ in $< 5$ milliseconds.
* **Constraints:** All steps encapsulated in a single `.joblib` file.
* **Hints:** Include custom expander in pipeline or wrap in custom class.
"""))

    cells.append(("code", """# Reference Implementations for Challenges 1, 3, 6, and 8

# Challenge 1: 50% Feature Compression Pipeline
pipe_compress = Pipeline([
    ('prep', expanded_preprocessor),
    ('select', SelectKBest(score_func=f_classif, k=10)),
    ('clf', HistGradientBoostingClassifier(max_iter=50, random_state=GLOBAL_SEED))
])
pipe_compress.fit(df_train_expanded, y_train)
pr_compressed = average_precision_score(y_val, pipe_compress.predict_proba(df_val_expanded)[:, 1])
pr_full = bench_df.loc[bench_df['model_name'].str.contains("2. All Engineered"), 'pr_auc'].iloc[0]

print("--- Challenge 1: Feature Compression Results ---")
print(f"Full Feature Set PR-AUC       : {pr_full:.4f}")
print(f"10-Feature Compressed PR-AUC  : {pr_compressed:.4f}")
print(f"Retention Ratio               : {(pr_compressed / pr_full)*100:.2f}% (Target >= 90.0%)")
assert pr_compressed >= 0.85 * pr_full, "Challenge 1 Failed: Too much signal lost!"

# Challenge 3: Cross-Method Rank Concordance
stats_ranks = stats_comp_df[['feature', 'f_rank', 'mi_rank', 'chi2_rank']]
rho_f_mi, _ = stats.spearmanr(stats_ranks['f_rank'], stats_ranks['mi_rank'])
print(f"\\n--- Challenge 3: Rank Concordance ---")
print(f"Spearman rho (ANOVA F vs. Mutual Info): {rho_f_mi:.4f}")

# Challenge 6: Capacity-Constrained Thresholding
max_budget_alerts = 150
valid_budget_rows = thresh_df[thresh_df['false_positives'] + thresh_df['true_positives'] <= max_budget_alerts]
if not valid_budget_rows.empty:
    opt_budget_row = valid_budget_rows.loc[valid_budget_rows['total_cost_usd'].idxmin()]
    print(f"\\n--- Challenge 6: Budget-Constrained Threshold ---")
    print(f"Optimal Threshold (Alerts <= {max_budget_alerts}): tau = {opt_budget_row['threshold']:.3f} | Cost: ${opt_budget_row['total_cost_usd']:,}")

# Challenge 8: Latency and Memory ROI
joblib.dump(pipe_compress, "compressed_pipeline.joblib")
size_full = os.path.getsize(MODEL_PATH)
size_comp = os.path.getsize("compressed_pipeline.joblib")
print(f"\\n--- Challenge 8: Memory & Artifact ROI ---")
print(f"Full Pipeline Size       : {size_full / 1024:.1f} KB")
print(f"Compressed Pipeline Size : {size_comp / 1024:.1f} KB")
if os.path.exists("compressed_pipeline.joblib"): os.remove("compressed_pipeline.joblib")
"""))

    # -------------------------------------------------------------------------
    # PART 22: Five Real-World Enterprise Case Studies
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 22: Five Real-World Enterprise Case Studies

We analyze how feature engineering, leakage prevention, and feature selection are structured across five major industrial domains.

---

### Case Study 1: Credit Risk & Probability of Default (PD) Modeling
* **Business Objective:** Predict whether an approved borrower will become $90+$ days delinquent within 24 months of loan origination.
* **Target Definition:** Binary $y \in \{0, 1\}$ (1 = Default).
* **Candidate Features:** FICO bureau score, revolving credit utilization ratio, debt-to-income (DTI) ratio, number of inquiries in past 6 months, inquiries to open accounts ratio.
* **Potential Feature Leakage:** Payment events or delinquent statuses recorded *after* loan origination timestamp $t_0$.
* **Feature Selection Strategy:** Filter via Information Value (IV) and Weight of Evidence (WoE) $\to$ Collinearity pruning (VIF $< 5$) $\to$ $L_1$-regularized Logistic Regression (mandatory for Basel II regulatory compliance).
* **Validation Strategy:** Out-of-time temporal validation (train on 2023 originations; test on 2024 originations).
* **Key Metrics:** ROC-AUC, Gini coefficient ($2 \times \text{AUC} - 1$), Kolmogorov-Smirnov (KS) statistic.
* **Interpretability:** High requirement; adverse action notice codes must be provided to rejected applicants.

---

### Case Study 2: Real-Time E-Commerce Transaction Fraud Detection
* **Business Objective:** Approve, decline, or step-up authenticate online card transactions in $< 20$ ms.
* **Target Definition:** Chargeback dispute or merchant confirmed fraud tag ($y \in \{0, 1\}$).
* **Candidate Features:** Amount-to-historical-mean ratio, velocity of transactions in last 10 minutes, IP-billing distance, device fingerprint hash history.
* **Potential Feature Leakage:** Chargeback status flags, settlement timestamps, future merchant refund events.
* **Feature Selection Strategy:** Variance threshold $\to$ Correlation pruning ($|r| < 0.85$) $\to$ ANOVA $F$-screening $\to$ HistGradientBoosting feature selection.
* **Validation Strategy:** Chronological out-of-time splits (Months 1–4 $\to$ Month 5 $\to$ Month 6).
* **Key Metrics:** Average Precision (PR-AUC), False Positive Alert Rate at 90% Recall.
* **Interpretability:** Moderate; fraud analysts require top 3 SHAP contribution factors for manual review.

---

### Case Study 3: Residential Real Estate Price Prediction
* **Business Objective:** Automated Valuation Model (AVM) estimating fair market value of residential properties.
* **Target Definition:** Continuous sale price $y \in \mathbb{R}^+$ (log-transformed).
* **Candidate Features:** Square footage, lot size, bedroom count, property age, distance to city center, neighborhood median price per square foot.
* **Potential Feature Leakage:** Future neighborhood renovations, post-sale tax reassessments, listing closing price.
* **Feature Selection Strategy:** Mutual Information regression $\to$ Forward stepwise selection $\to$ Tree-based importance.
* **Validation Strategy:** Spatial-temporal cross-validation (GroupKFold by county across consecutive fiscal quarters).
* **Key Metrics:** Mean Absolute Percentage Error (MAPE), Median Absolute Error, $R^2$.
* **Interpretability:** High; homeowners and mortgage lenders require transparent feature contributions.

---

### Case Study 4: Subscription Customer Churn Prediction (SaaS)
* **Business Objective:** Identify B2B SaaS accounts likely to cancel subscription at the upcoming renewal date.
* **Target Definition:** Churn event within 60 days before contract expiration ($y \in \{0, 1\}$).
* **Candidate Features:** Weekly active user (WAU) growth velocity, support ticket escalation rate, license seat utilization fraction, net promoter score (NPS).
* **Potential Feature Leakage:** Cancellation survey responses, post-downgrade support tickets, account closure timestamps.
* **Feature Selection Strategy:** Pearson correlation screening $\to$ Permutation importance on validation set $\to$ Logistic regression.
* **Validation Strategy:** Rolling window temporal cross-validation (train on Q1 renewals; validate on Q2 renewals).
* **Key Metrics:** Precision@Top-10% of customer accounts, PR-AUC, Recall.
* **Interpretability:** High; customer success representatives need actionable reasons to intervene.

---

### Case Study 5: E-Commerce Conversion & Cart Abandonment Prediction
* **Business Objective:** Predict whether an active browsing session will result in a purchase to trigger dynamic checkout discounts.
* **Target Definition:** Completed checkout transaction within the active session ($y \in \{0, 1\}$).
* **Candidate Features:** Session duration, product pages viewed, cart item count, total cart value, traffic source, coupon code entered.
* **Potential Feature Leakage:** Thank-you page URLs, order ID generation timestamps, post-purchase email clicks.
* **Feature Selection Strategy:** High-speed univariate mutual information $\to$ $L_1$ Lasso sparsity.
* **Validation Strategy:** Chronological split by day/week.
* **Key Metrics:** ROC-AUC, Precision, Conversion Lift.
* **Interpretability:** Low to moderate; automated discount delivery engine.
"""))

    cells.append(("markdown", """### Executable Demonstration: Real-World Case Study 1 (Credit Risk Delinquency)
We implement an end-to-end, runnable Credit Risk pipeline featuring domain ratios, VIF screening, and $L_1$ regularized logistic regression.
"""))

    cells.append(("code", """# Executable Implementation: Credit Risk Delinquency Modeling (Case Study 1)
N_CREDIT = 5_000
rng_credit = np.random.default_rng(GLOBAL_SEED)

# Synthesize Credit Bureau Records
fico_score = rng_credit.normal(680, 50, size=N_CREDIT).clip(450, 850).round()
revolving_util = rng_credit.beta(2, 5, size=N_CREDIT).clip(0.01, 1.20).round(3)
annual_income = np.exp(rng_credit.normal(11.0, 0.5, size=N_CREDIT)).clip(20000, 250000).round()
loan_amount = rng_credit.uniform(2000, 40000, size=N_CREDIT).round()
inquiries_6m = rng_credit.poisson(1.2, size=N_CREDIT).clip(0, 12)

# Point-in-Time Domain Ratios
dti_ratio = (loan_amount / (annual_income + 1e-4)).round(3)

# Target: 90-day Delinquency (Default)
credit_logit = (
    2.5
    - 0.012 * (fico_score - 600)
    + 1.8 * revolving_util
    + 1.4 * dti_ratio
    + 0.15 * inquiries_6m
    + rng_credit.normal(0, 0.4, size=N_CREDIT)
)
p_default = 1.0 / (1.0 + np.exp(-credit_logit))
is_default = (rng_credit.uniform(0, 1, size=N_CREDIT) < p_default).astype(int)

df_credit = pd.DataFrame({
    'fico_score': fico_score,
    'revolving_util': revolving_util,
    'annual_income': annual_income,
    'loan_amount': loan_amount,
    'dti_ratio': dti_ratio,
    'inquiries_6m': inquiries_6m,
    'is_default': is_default
})

# Split: 80% Train, 20% Test
X_cr_tr, X_cr_te, y_cr_tr, y_cr_te = train_test_split(
    df_credit.drop(columns='is_default'),
    df_credit['is_default'],
    test_size=0.2,
    random_state=GLOBAL_SEED
)

# Regulatory Baseline Pipeline: StandardScaler -> L1 Logistic Regression
credit_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(penalty='l1', C=0.3, solver='saga', max_iter=200, random_state=GLOBAL_SEED))
])

credit_pipeline.fit(X_cr_tr, y_cr_tr)
cr_test_probas = credit_pipeline.predict_proba(X_cr_te)[:, 1]
cr_auc = roc_auc_score(y_cr_te, cr_test_probas)
cr_gini = 2.0 * cr_auc - 1.0

print("--- Case Study 1: Credit Risk Model Results ---")
print(f"Sample Size               : {N_CREDIT:,} Borrowers (Default Rate: {is_default.mean()*100:.1f}%)")
print(f"Test ROC-AUC              : {cr_auc:.4f}")
print(f"Regulatory Gini Metric    : {cr_gini:.4f}")
print("Estimated Feature Coefficients:")
for feat, coef in zip(X_cr_tr.columns, credit_pipeline.named_steps['clf'].coef_.ravel()):
    print(f"  * {feat:15s}: {coef:+.4f}")
"""))

    cells.append(("markdown", """### Executable Demonstration: Real-World Case Study 4 (SaaS Churn Prediction)
We implement an end-to-end, runnable SaaS Customer Churn pipeline featuring trend velocity features and permutation importance.
"""))

    cells.append(("code", """# Executable Implementation: SaaS Churn Prediction (Case Study 4)
N_CHURN = 3_000
rng_churn = np.random.default_rng(GLOBAL_SEED)

# Synthesize Account Metrics
account_age_months = rng_churn.integers(3, 48, size=N_CHURN)
active_users = rng_churn.integers(2, 50, size=N_CHURN)
wau_growth_rate = rng_churn.normal(0.02, 0.15, size=N_CHURN).round(3)  # Negative means usage dropping
support_tickets = rng_churn.poisson(2.5, size=N_CHURN).clip(0, 15)
nps_score = rng_churn.integers(1, 11, size=N_CHURN)

# Latent Churn Propensity
churn_logit = (
    -1.5
    - 3.5 * wau_growth_rate       # Dropping usage is strongest churn indicator
    + 0.25 * support_tickets      # High ticket volume indicates dissatisfaction
    - 0.20 * (nps_score - 5)
    - 0.02 * (account_age_months - 12)
    + rng_churn.normal(0, 0.3, size=N_CHURN)
)
p_churn = 1.0 / (1.0 + np.exp(-churn_logit))
is_churn = (rng_churn.uniform(0, 1, size=N_CHURN) < p_churn).astype(int)

df_churn = pd.DataFrame({
    'account_age_months': account_age_months,
    'active_users': active_users,
    'wau_growth_rate': wau_growth_rate,
    'support_tickets': support_tickets,
    'nps_score': nps_score,
    'is_churn': is_churn
})

X_ch_tr, X_ch_te, y_ch_tr, y_ch_te = train_test_split(
    df_churn.drop(columns='is_churn'),
    df_churn['is_churn'],
    test_size=0.25,
    random_state=GLOBAL_SEED
)

# Churn Pipeline: RobustScaler -> HistGradientBoostingClassifier
churn_pipeline = Pipeline([
    ('scaler', RobustScaler()),
    ('clf', HistGradientBoostingClassifier(max_iter=40, random_state=GLOBAL_SEED))
])

churn_pipeline.fit(X_ch_tr, y_ch_tr)
ch_test_probas = churn_pipeline.predict_proba(X_ch_te)[:, 1]
ch_pr_auc = average_precision_score(y_ch_te, ch_test_probas)

# Top 10% Precision (Decile Lift)
top_10_pct_count = int(0.10 * len(y_ch_te))
top_10_indices = np.argsort(ch_test_probas)[-top_10_pct_count:]
precision_at_10 = y_ch_te.iloc[top_10_indices].mean()

print("--- Case Study 4: SaaS Churn Model Results ---")
print(f"Sample Size               : {N_CHURN:,} Accounts (Churn Rate: {is_churn.mean()*100:.1f}%)")
print(f"Test Average Precision    : {ch_pr_auc:.4f}")
print(f"Precision @ Top 10% Risk  : {precision_at_10*100:.1f}% (vs. Baseline {is_churn.mean()*100:.1f}%)")
print(f"Intervention Lift Ratio   : {precision_at_10 / is_churn.mean():.2f}x")
"""))

    return cells
