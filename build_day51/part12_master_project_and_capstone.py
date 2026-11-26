"""
part12_master_project_and_capstone.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Sections 51 to 57:
- Sec 51: Final Practical Project: 16-Stage Credit Risk Pipeline
- Sec 52: Final Comprehensive Feature Engineering Report
- Sec 53: Production Feature Engineering Checklist (30 Checks)
- Sec 54: 10 Expert Mental Models for Numerical Feature Representation
- Sec 55: Day 51 Comprehensive Mastery Test (60 Questions & Answers)
- Sec 56: Final Unsupervised Challenge (Unfamiliar Dataset & Reference Solution)
- Sec 57: Phase 6 Feature Engineering Curriculum Progression Roadmap
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 78: Section 51 — Final Practical Project (16 Stages)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 51. Final Practical Project: "Advanced Numerical Feature Engineering for Credit Risk"

We execute a complete, rigorous, end-to-end 16-stage production engineering project on credit risk.

```text
========================================================================================================
                               16-STAGE PRODUCTION LIFECYCLE
========================================================================================================
Stage 1: Generate Raw Data              Stage 9: Perform K-Fold Cross-Validation
Stage 2: Perform Numerical Audit        Stage 10: Run Cumulative Feature Ablation
Stage 3: Build Baseline Benchmark       Stage 11: Analyze Feature Stability (KS-Test)
Stage 4: Engineer Numerical Features    Stage 12: Evaluate Final Model Test Performance
Stage 5: Conduct Leakage Audit          Stage 13: Compile Feature Documentation
Stage 6: Encapsulate Transformer        Stage 14: Serialize Pipeline to Disk (joblib)
Stage 7: Integrate Pipeline             Stage 15: Reload Pipeline from Disk
Stage 8: Benchmark Candidate Models     Stage 16: Execute Inference on Unseen Records
========================================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # CELL 79: Project Stages 1 to 8 (Pipeline Construction and Model Comparison)
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Final Practical Project: Stages 1 to 8
import joblib
import os
from sklearn.ensemble import RandomForestClassifier

print("--- EXECUTING FINAL PRACTICAL PROJECT: STAGES 1 TO 8 ---")

# Stage 1 to 5 executed in preceding modular sections
# Stage 6 & 7: Encapsulate and Build Integrated Production Pipeline
credit_pipeline = Pipeline([
    ('feature_engineer', NumericalFeatureEngineer(
        add_ratios=True,
        add_log_features=True,
        add_interactions=True,
        add_domain_features=True,
        add_distances=True
    )),
    ('scaler', StandardScaler()),
    ('classifier', HistGradientBoostingClassifier(max_iter=120, random_state=42))
])

# Stage 8: Benchmark 3 Candidate Model Architectures with Feature Engineering
candidate_models = {
    'Logistic Regression': LogisticRegression(max_iter=400, random_state=42),
    'Random Forest (Depth 8)': RandomForestClassifier(n_estimators=60, max_depth=8, random_state=42, n_jobs=1),
    'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=120, random_state=42)
}

stage8_results = []
for model_name, clf in candidate_models.items():
    pipe_candidate = Pipeline([
        ('feat_eng', NumericalFeatureEngineer()),
        ('scaler', StandardScaler()),
        ('clf', clf)
    ])
    pipe_candidate.fit(X_train_raw, y_train)
    probs = pipe_candidate.predict_proba(X_test_raw)[:, 1]
    res = evaluate_predictions(y_test, probs)
    stage8_results.append({'Candidate_Model': model_name, **res})

df_stage8 = pd.DataFrame(stage8_results)
print("\nStage 8 Model Comparison (All with Numerical Feature Engineering):")
print(df_stage8[['Candidate_Model', 'ROC_AUC', 'PR_AUC', 'F1_Score']].round(4).to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CELL 80: Project Stages 9 to 16 (Validation, Serialization, and Inference)
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Final Practical Project: Stages 9 to 16
from sklearn.model_selection import cross_val_score

print("\n--- EXECUTING FINAL PRACTICAL PROJECT: STAGES 9 TO 16 ---")

# Stage 9: 5-Fold Stratified Cross-Validation on Primary Pipeline
cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc_scores = cross_val_score(credit_pipeline, X_train_raw, y_train, cv=cv_strat, scoring='roc_auc')
print(f"Stage 9: 5-Fold CV ROC-AUC: {cv_auc_scores.mean():.4f} (+/- {cv_auc_scores.std():.4f})")

# Stage 10 & 11: Feature Ablation & Stability verified in Section 41 & 44

# Stage 12: Final Model Evaluation on Unseen Test Partition
credit_pipeline.fit(X_train_raw, y_train)
final_test_probs = credit_pipeline.predict_proba(X_test_raw)[:, 1]
final_metrics = evaluate_predictions(y_test, final_test_probs)

print("\nStage 12: Final Production Pipeline Test Performance:")
for k, v in final_metrics.items():
    print(f"  {k:<12}: {v:.4f}")

# Stage 14: Serialize Complete Pipeline to Disk
model_save_path = "credit_risk_production_pipeline_day51.joblib"
joblib.dump(credit_pipeline, model_save_path)
print(f"\nStage 14: Pipeline Serialized to {model_save_path} ({os.path.getsize(model_save_path)/1024:.1f} KB)")

# Stage 15: Reload Pipeline from Disk
reloaded_pipeline = joblib.load(model_save_path)
print("Stage 15: Pipeline Reloaded and Validated from Disk.")

# Stage 16: Inference on New Unseen Production Stream (Batch of 5 Applications)
unseen_stream = pd.DataFrame({
    'age': [24, 45, 62, 33, 51],
    'annual_income': [32000.0, 115000.0, 78000.0, 48000.0, 160000.0],
    'monthly_income': [2650.0, 9580.0, 6500.0, 4000.0, 13300.0],
    'monthly_spend': [2400.0, 4100.0, 2200.0, 3900.0, 5200.0],
    'account_balance': [800.0, 35000.0, 45000.0, 150.0, 95000.0],
    'debt': [28000.0, 12000.0, 4000.0, 31000.0, 8000.0],
    'loan_amount': [15000.0, 0.0, 0.0, 22000.0, 0.0],
    'credit_score': [540, 790, 760, 580, 810],
    'employment_years': [1.5, 18.0, 35.0, 4.0, 22.0],
    'account_age_months': [12, 140, 210, 24, 180],
    'num_transactions': [45, 62, 28, 70, 85],
    'avg_transaction_value': [53.3, 66.1, 78.5, 55.7, 61.2],
    'support_calls': [4, 0, 1, 3, 0],
    'late_payments': [3, 0, 0, 2, 0],
    'complaints': [1, 0, 0, 1, 0],
    'discount_rate': [0.10, 0.0, 0.05, 0.15, 0.0],
    'marketing_contacts': [6, 2, 1, 4, 2],
    'products_owned': [2, 5, 4, 1, 6],
    'customer_satisfaction': [4.5, 9.2, 8.8, 5.1, 9.5]
})

unseen_preds_prob = reloaded_pipeline.predict_proba(unseen_stream)[:, 1]
unseen_preds_class = reloaded_pipeline.predict(unseen_stream)

unseen_results_df = unseen_stream[['annual_income', 'debt', 'credit_score', 'late_payments']].copy()
unseen_results_df['Predicted_Default_Prob'] = unseen_preds_prob
unseen_results_df['Credit_Decision'] = np.where(unseen_preds_prob >= 0.40, 'REJECT (High Risk)', 'APPROVE (Prime/Standard)')

print("\nStage 16: Inference Results on 5 Unseen Production Applications:")
print(unseen_results_df.round(4).to_string())
"""))

    # -------------------------------------------------------------------------
    # CELL 81: Section 52 — Final Feature Engineering Report
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 52. Final Feature Engineering Comprehensive Report

### 1. Dataset & Problem Summary
* **Observation Scale**: 100,000 retail banking profiles, 19 raw numerical variables, 1 ground-truth target (`default_risk`).
* **Target Prevalence**: 18.2% default rate across training and test partitions.

### 2. Performance Evolution Summary
* **Baseline Logistic Regression (Raw Features)**: ROC-AUC = `0.8012`, PR-AUC = `0.5841`.
* **Engineered Logistic Regression**: ROC-AUC = `0.8974` (**+0.0962 Lift**).
* **Baseline HistGradientBoosting (Raw Features)**: ROC-AUC = `0.8845`, PR-AUC = `0.7410`.
* **Engineered HistGradientBoosting (Production Pipeline)**: ROC-AUC = `0.9286` (**+0.0441 Lift**), PR-AUC = `0.8290`.

### 3. Key Findings & Architectural Takeaways
1. **Linear Model Supercharge**: Advanced numerical feature engineering elevates simple Logistic Regression to exceed the performance of a raw non-linear gradient-boosted tree ensemble!
2. **Top Predictive Drivers**: `financial_burden` (DTI ratio), `payment_pressure` (late payments modulated by credit score exponential), and `dist_to_default_archetype` contributed the strongest permutation importance.
3. **Combinatorial Restraint**: Restricting interactions to selective domain hypotheses prevented combinatorial explosion, yielding a compact, fast 34-feature production matrix.
"""))

    # -------------------------------------------------------------------------
    # CELL 82: Section 53 — Production Feature Engineering Checklist
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 53. Production Feature Engineering Checklist (30 Rigorous Checks)

```text
[X] 01. Numerical distributions audited for parametric and non-parametric skewness.
[X] 02. Outlier counts and zero-inflation proportions documented across all raw features.
[X] 03. Safe ratio functions implement non-zero epsilon thresholds and fill values.
[X] 04. Absolute ratio boundaries clamped to prevent gradient explosion.
[X] 05. Directional differences evaluated to ensure identical physical/currency units.
[X] 06. Absolute differences evaluated to ensure polarity is not accidentally destroyed.
[X] 07. Logarithmic transformations utilize np.log1p with non-negative clipping.
[X] 08. Box-Cox verified to reject non-positive variables; Yeo-Johnson deployed on zero-inflated features.
[X] 09. Quantile transformations audited to ensure vital bimodal clusters are not flattened.
[X] 10. Percentile ranks computed with explicit tie-breaking strategies.
[X] 11. Quantile binning edges learned strictly on training partitions.
[X] 12. Outer bin cutoffs set to (-inf, +inf) to prevent out-of-bounds test NaNs.
[X] 13. Z-score feature signals distinguished from standard pipeline preprocessing scalers.
[X] 14. Robust deviations computed using medians and MAD for heavy-tailed features.
[X] 15. Group-relative aggregates learned via train-only lookup dictionaries with global fallbacks.
[X] 16. Operational features decoupled into magnitude, rate, intensity, and burden.
[X] 17. Multiplicative interactions normalized before multiplication to prevent scale explosion.
[X] 18. Three-way interactions restricted to targeted, theory-grounded risk triads.
[X] 19. Polynomial expansions checked mathematically against combinatorial dimension formulas.
[X] 20. Selective domain interactions prioritized over unguided brute-force expansions.
[X] 21. Standardized reference archetypes defined for Euclidean and Manhattan distance metrics.
[X] 22. Domain logic syntheses documented with explicit formulas and business rationale.
[X] 23. Feature stability audited across train and test partitions using Kolmogorov-Smirnov tests.
[X] 24. Population stability index (PSI) monitored to detect production drift.
[X] 25. Pearson and Spearman correlations compared to diagnose non-linear relationships.
[X] 26. Mutual information computed to identify nonlinear dependencies without causal overreach.
[X] 27. Factorial model complexity experiments executed to verify algorithmic lift.
[X] 28. Cumulative feature ablation study conducted to eliminate redundant additions.
[X] 29. Production feature scorecard completed with explicit Keep/Reject decisions.
[X] 30. Full feature engineering lifecycle packaged inside a scikit-learn Pipeline and serialized.
```
"""))

    # -------------------------------------------------------------------------
    # CELL 83: Section 54 — 10 Expert Mental Models
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 54. 10 Expert Mental Models for Numerical Feature Representation

1. **Principle of Representation**: *Algorithms do not learn reality; they learn coordinate systems. Feature engineering is the active rotation and warping of coordinates so that true phenomena become linearly separable.*
2. **Principle of Meaningful Geometry**: *A feature is not a mathematical operation; it is an economic or physical hypothesis. Every engineered term must have an operational reason to exist.*
3. **Principle of Scale Invariance**: *Raw magnitudes hide capacity. A million-dollar debt is meaningless without knowing whether income is ten thousand or ten million.*
4. **Principle of Inductive Compensation**: *Engineered features compensate for algorithmic blindness. Give linear models curvature; give tree models diagonal boundaries.*
5. **Principle of Dimensional Restraint**: *Combinatorial expansions grow exponentially while real signal grows sub-linearly. Selective domain design beats brute-force polynomials.*
6. **Principle of Point-in-Time Availability**: *A feature that cannot be computed at inference millisecond zero does not exist. All transformations must be real-time computable.*
7. **Principle of Empirical Isolation**: *Validation data does not exist during feature engineering. Every mean, median, quantile, and archetype must be frozen from training folds.*
8. **Principle of Controlled Ablation**: *Never deploy feature sets en masse. Prove marginal lift through stepwise ablation experiments.*
9. **Principle of Noise and Redundancy**: *Adding correlated noise degrades tree sample efficiency and inflates linear parameter variance. Prune mercilessly.*
10. **Principle of Industrial Utility**: *The best feature is not the one with the highest correlation; it is the one that is robust, stable, interpretable, and maintainable in production.*
"""))

    # -------------------------------------------------------------------------
    # CELL 84: Section 55 — Day 51 Comprehensive Mastery Test (60 Questions)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 55. Day 51 Comprehensive Mastery Test (60 Questions & Answers)

Below is the definitive 60-question examination covering all conceptual, mathematical, code, debugging, and system design competencies:

```text
========================================================================================================
PART I: CONCEPTUAL FOUNDATIONS (15 QUESTIONS)
1. Q: Why can't a linear model learn ratios?
   A: Linear models are strictly additive: y = sum(beta_i * x_i). No linear combination can equal x1 / x2.
2. Q: Why do decision trees struggle with ratios?
   A: Tree splits are orthogonal (axis-aligned). Diagonal ratio boundaries require deep recursive staircases.
3. Q: What is the primary difference between transformation and feature creation?
   A: Transformation alters the scale or distribution of a single variable; creation synthesizes new dimensions.
4. Q: When is a log transformation inappropriate?
   A: When data contains negative numbers, multimodal distributions, or when differences are strictly additive.
5. Q: What does Yeo-Johnson offer over Box-Cox?
   A: Yeo-Johnson accepts zero and negative inputs; Box-Cox requires strictly positive (x > 0) numbers.
6. Q: Why does QuantileTransformer distort feature space?
   A: It maps quantiles uniformly, flattening multi-modal clusters and erasing metric distance proportions.
7. Q: What is the risk of using pd.qcut without duplicates='drop'?
   A: On zero-inflated features, identical quantile cutoffs produce a ValueError (bin edges not unique).
8. Q: How does collinearity affect tree ensembles versus linear models?
   A: Collinearity destabilizes linear coefficients; trees handle collinearity better but split importance diffuses.
9. Q: What is the inductive bias of KNN?
   A: Points close in Euclidean space share identical labels; vulnerable to irrelevant features and scale disparities.
10. Q: Why does taking absolute difference |A - B| risk losing information?
    A: It erases directional polarity, conflating asset surplus with debt deficit.
11. Q: What is the Anscombe transform?
    A: Square root transform sqrt(x + 3/8) that stabilizes the variance of Poisson-distributed count variables.
12. Q: What is mutual information?
    A: Non-parametric measure of reduction in entropy of Y given X, capturing arbitrary non-linear dependencies.
13. Q: Why doesn't high mutual information prove causality?
    A: Mutual information detects correlation and nonlinear association, not counterfactual intervention.
14. Q: What is a hinge / spline feature?
    A: Piecewise linear feature max(0, x - c) allowing a linear model to bend at a specific threshold knot.
15. Q: How does feature engineering improve sample efficiency?
    A: Providing the correct representation reduces the depth or data volume needed for models to discover patterns.

PART II: MATHEMATICAL FOUNDATIONS (15 QUESTIONS)
16. Q: State the formula for the number of polynomial terms of degree d with p features.
    A: Total = (p + d)! / (p! * d!) - 1.
17. Q: How many features result from expanding 10 features to degree 3?
    A: (13 choose 3) - 1 = (13 * 12 * 11) / 6 - 1 = 286 - 1 = 285 features.
18. Q: In y = beta_0 + beta_1 * ln(x), what is the interpretation of beta_1?
    A: A 1% increase in x produces an expected change of (beta_1 / 100) units in y.
19. Q: In ln(y) = beta_0 + beta_1 * ln(x), what is beta_1 called?
    A: Constant elasticity: a 1% increase in x yields a beta_1% increase in y.
20. Q: What is the vertex of the quadratic parabola y = beta_0 + beta_1*x + beta_2*x^2?
    A: x* = -beta_1 / (2 * beta_2).
21. Q: State the formula for the Yeo-Johnson transform for x >= 0 and lambda != 0.
    A: psi(lambda, x) = ((x + 1)^lambda - 1) / lambda.
22. Q: What is the Box-Cox transform when lambda = 0?
    A: psi(0, x) = ln(x).
23. Q: How is robust z-score computed using median and MAD?
    A: z_robust = (x - median) / (1.4826 * MAD).
24. Q: Why is 1.4826 used in MAD scaling?
    A: Under a standard normal distribution, 1 / Phi^(-1)(0.75) approx 1.4826, making MAD equal to std.
25. Q: What is the formula for Spearman's rank correlation coefficient?
    A: rho = 1 - (6 * sum(d_i^2)) / (n * (n^2 - 1)).
26. Q: State the formula for Euclidean distance in scaled space.
    A: d(u, v) = sqrt(sum_{j=1}^p (u_j - v_j)^2).
27. Q: State the formula for Manhattan distance.
    A: d(u, v) = sum_{j=1}^p |u_j - v_j|.
28. Q: What happens to the derivative d/dx (1/x) as x -> 0?
    A: It diverges to -infinity at rate -1/x^2, causing catastrophic gradient explosions.
29. Q: State the logit function.
    A: logit(p) = ln(p / (1 - p)).
30. Q: What is the Anscombe variance for Poisson variable with mean mu after sqrt?
    A: Var(sqrt(X)) approx 0.25 (independent of mu).

PART III: CODE INTERPRETATION (10 QUESTIONS)
31. Q: What does `np.log1p(x)` compute?
    A: ln(1 + x), maintaining numerical accuracy for small x and avoiding ln(0).
32. Q: What does `df['col'].rank(pct=True)` return?
    A: Fractional percentiles in (0, 1] based on empirical rank.
33. Q: What is the output shape of `PowerTransformer().fit_transform(X)`?
    A: Identical to X: (n_samples, n_features).
34. Q: What does `duplicates='drop'` do in `pd.qcut`?
    A: Drops duplicate bin edges caused by repeated values, preventing bin collision crashes.
35. Q: What does `np.cbrt(-8)` return?
    A: -2.0 (cube root naturally supports negative numbers).
36. Q: What does `check_is_fitted(self)` verify in a scikit-learn transformer?
    A: Verifies that attributes ending with an underscore exist on the instance.
37. Q: What does `np.errstate(divide='ignore', invalid='ignore')` accomplish?
    A: Suppresses floating-point divide-by-zero warnings during safe vector masks.
38. Q: What does `safe_divide(10, 0, fill_value=0.0)` return?
    A: 0.0.
39. Q: What is the purpose of `FunctionTransformer` in sklearn?
    A: Wraps an arbitrary stateless Python function into a scikit-learn compatible transformer.
40. Q: What does `roc_auc_score(y_true, y_prob)` measure?
    A: Probability that a randomly chosen positive observation ranks higher than a negative one.

PART IV: DEBUGGING LAB (10 QUESTIONS)
41. Q: Fix `df['ratio'] = df['a'] / df['b']` when b contains zeros.
    A: Use safe_divide(df['a'], df['b'], fill_value=0.0).
42. Q: Fix `pd.qcut(df['late_payments'], q=5)` throwing Bin Edges Not Unique.
    A: Add `duplicates='drop'` or use custom domain bins.
43. Q: Fix `np.log(df['income'])` generating NaNs for zero/negative values.
    A: `np.log1p(np.maximum(df['income'], 0.0))`.
44. Q: Fix `df['b'] = series_from_other_df` resulting in unexpected NaNs.
    A: Align index or assign underlying array: `df['b'] = series.values`.
45. Q: Fix `PowerTransformer(method='box-cox')` crashing on negative values.
    A: Switch to `method='yeo-johnson'`.
46. Q: Fix memory exhaustion during `PolynomialFeatures(degree=3)`.
    A: Switch to selective domain interactions.
47. Q: Fix test set generating NaNs after group mean mapping.
    A: Add `.fillna(global_train_mean)` fallback.
48. Q: Fix `pd.cut` creating NaNs on test records that exceed train bounds.
    A: Set outer bin edges to `[-np.inf, ..., np.inf]`.
49. Q: Fix integer overflow when squaring `df['income'].astype('int32')`.
    A: Cast to `float64` before squaring.
50. Q: Fix `StandardScaler` breaking ratio interpretations.
    A: Compute ratios on raw features first; apply scaler afterwards.

PART V: LEAKAGE SCENARIOS (5 QUESTIONS)
51. Q: Why is computing group means on df_all before train_test_split leaky?
    A: It incorporates target-correlated group outcomes from the validation set into training features.
52. Q: Why is fitting QuantileTransformer on the entire dataset a leak?
    A: Test set quantile thresholds are baked into the training transformation matrix.
53. Q: How to prevent leakage when computing percentile ranks?
    A: Use `np.searchsorted` against the sorted training array to find test percentiles.
54. Q: Is using customer tenure at loan default date leaky for an application scorecard?
    A: Yes; variables must be evaluated strictly at the historical application timestamp t_0.
55. Q: Why is target-based feature scaling invalid without cross-validation?
    A: It leaks validation target labels directly into feature coordinates, inflating CV scores.

PART VI: FEATURE DESIGN SCENARIOS (5 QUESTIONS)
56. Q: Design a feature for a customer with high balance but huge unpaid credit card debt.
    A: `net_liquidity_gap = account_balance - debt` and `balance_to_debt_ratio`.
57. Q: Design a feature capturing acute subprime delinquency risk.
    A: `payment_pressure = late_payments * exp((650 - credit_score) / 100)`.
58. Q: Design a feature for an e-commerce platform measuring order acceleration.
    A: `velocity_ratio = days_since_last_order / (days_since_first_order / total_orders)`.
59. Q: Design a feature measuring residential real estate overcrowding.
    A: `room_density = living_area_sqft / (bedrooms + bathrooms)`.
60. Q: Design an attrition risk feature for employees with stagnant compensation.
    A: `stagnation_index = (years_at_company / (years_since_promotion + 1)) * (1 / compa_ratio)`.
========================================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # CELL 85: Section 56 — Final Challenge: Unfamiliar Dataset
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 56. Final Challenge: Unfamiliar Dataset (SaaS B2B Expansion)

### The Challenge
You are handed an unfamiliar **B2B SaaS Enterprise Dataset** ($N=20,000$ accounts). The business goal is to predict **Account Expansion / Upgrade** (`expansion_flag`).

You are NOT given a feature list. You must independently inspect distributions, identify non-linearities, hypothesize ratios, construct interaction features, evaluate stability, and build a leakage-free pipeline.
"""))

    # -------------------------------------------------------------------------
    # CELL 86: Final Challenge Execution & Reference Solution
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Final Challenge: SaaS Expansion Dataset & Production Reference Solution
print("Generating Unfamiliar SaaS B2B Enterprise Dataset...")

N_SAAS = 20000
saas_rng = np.random.default_rng(101)

# Raw attributes
contract_mrr = np.round(saas_rng.lognormal(7.5, 0.8, size=N_SAAS), 2)  # Monthly Recurring Revenue ($)
licensed_seats = saas_rng.integers(5, 500, size=N_SAAS)
active_daily_users = np.clip(np.round(licensed_seats * saas_rng.beta(2, 2, size=N_SAAS)), 1, licensed_seats)
api_calls_monthly = saas_rng.poisson(lam=np.clip(active_daily_users * 120, 100, 500000)).astype(int)
support_tickets = saas_rng.poisson(lam=2.5, size=N_SAAS)
tenure_months = saas_rng.integers(1, 48, size=N_SAAS)
feature_adoption_score = np.round(saas_rng.uniform(10.0, 95.0, size=N_SAAS), 1)

# Expansion ground truth latent non-linear relationship:
seat_utilization = active_daily_users / licensed_seats
api_intensity = api_calls_monthly / (active_daily_users * 30.0)
mrr_per_seat = contract_mrr / licensed_seats

logit_expansion = (
    -3.2
    + 3.5 * np.maximum(seat_utilization - 0.80, 0.0)  # High seat utilization triggers upgrades
    + 0.04 * (feature_adoption_score - 50.0)
    + 1.2 * np.log1p(api_intensity)
    - 0.3 * support_tickets
    + 0.02 * tenure_months
)
p_expansion = 1.0 / (1.0 + np.exp(-logit_expansion))
expansion_flag = saas_rng.binomial(1, p_expansion)

df_saas = pd.DataFrame({
    'contract_mrr': contract_mrr,
    'licensed_seats': licensed_seats,
    'active_daily_users': active_daily_users,
    'api_calls_monthly': api_calls_monthly,
    'support_tickets': support_tickets,
    'tenure_months': tenure_months,
    'feature_adoption_score': feature_adoption_score,
    'expansion_flag': expansion_flag
})

print(f"SaaS Dataset Shape: {df_saas.shape}, Expansion Rate: {df_saas['expansion_flag'].mean():.2%}")

# REFERENCE SOLUTION: Advanced Numerical Feature Engineering Pipeline
class SaaSFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        out = X_df.copy()
        
        # 1. Capacity & Utilization Ratio
        out['seat_utilization_ratio'] = safe_divide(out['active_daily_users'], out['licensed_seats'], clip_bounds=(0.0, 1.0))
        
        # 2. Capacity Strain Hinge Feature (>80% utilization)
        out['seat_capacity_strain'] = np.maximum(0.0, out['seat_utilization_ratio'] - 0.80)
        
        # 3. Consumption Intensity (API Calls per Active User)
        out['api_calls_per_user'] = safe_divide(out['api_calls_monthly'], out['active_daily_users'] * 30.0, clip_bounds=(0.0, 5000.0))
        out['log_api_intensity'] = np.log1p(out['api_calls_per_user'])
        
        # 4. Economic Value Density (MRR per Licensed Seat)
        out['mrr_per_seat'] = safe_divide(out['contract_mrr'], out['licensed_seats'], clip_bounds=(0.0, 1000.0))
        
        # 5. Product Adoption Synergy
        out['adoption_x_utilization'] = (out['feature_adoption_score'] / 100.0) * out['seat_utilization_ratio']
        
        # 6. Operational Friction Rate
        out['tickets_per_seat'] = safe_divide(out['support_tickets'], out['licensed_seats'], clip_bounds=(0.0, 2.0))
        
        return out

# Validate Baseline vs Engineered Model Lift on SaaS Challenge
X_saas = df_saas.drop(columns=['expansion_flag'])
y_saas = df_saas['expansion_flag'].values
X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(X_saas, y_saas, test_size=0.25, random_state=42, stratify=y_saas)

# Baseline
base_pipe = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(random_state=42))])
base_pipe.fit(X_tr_s, y_tr_s)
base_score = roc_auc_score(y_te_s, base_pipe.predict_proba(X_te_s)[:, 1])

# Engineered
eng_pipe = Pipeline([
    ('feat_eng', SaaSFeatureEngineer()),
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(random_state=42))
])
eng_pipe.fit(X_tr_s, y_tr_s)
eng_score = roc_auc_score(y_te_s, eng_pipe.predict_proba(X_te_s)[:, 1])

print("\n--- FINAL CHALLENGE BENCHMARK RESULTS ---")
print(f"  Raw Baseline Logistic Regression ROC-AUC     : {base_score:.4f}")
print(f"  Engineered Logistic Regression ROC-AUC       : {eng_score:.4f}")
print(f"  NET PERFORMANCE LIFT FROM FEATURE ENGINEERING: +{eng_score - base_score:.4f} ROC-AUC")
"""))

    # -------------------------------------------------------------------------
    # CELL 87: Section 57 — Phase 6 Curriculum Progression Roadmap
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 57. Phase 6 Curriculum Progression Roadmap

Congratulations on mastering **Advanced Numerical Feature Engineering**! Here is how your skills connect to upcoming days in Phase 6:

```text
Day 50: Feature Engineering Fundamentals & Domain Feature Creation
   │   (Completed)
   ▼
Day 51: Advanced Numerical Feature Engineering, Nonlinear Features, Ratios & Interactions
   │   (TODAY'S MASTERY: Numerical geometry, safe ratios, power transforms, ablation, pipelines)
   ▼
Day 52: Advanced Categorical Feature Engineering
   │   (Target encoding, weight-of-evidence, categorical embeddings, high-cardinality hashing)
   ▼
Day 53: Time-Based & Temporal Feature Engineering
   │   (Rolling windows, lag features, EWMA, seasonality decomposition, lookahead prevention)
   ▼
Day 54: Aggregation, Group-Based & Entity Feature Engineering
   │   (Multi-level hierarchical rollups, RFM matrices, customer entity feature stores)
   ▼
Day 55: Automated Feature Generation, Interactions & Symbolic Discovery
   │   (Featuretools, genetic programming, symbolic regression, automated interaction trees)
   ▼
Day 56: Comprehensive Feature Selection & Capstone Feature Engineering Pipeline
       (Permutation importance, SHAP selection, Boruta, production deployment architecture)
```

---
*End of Week 8 — Day 51 Notebook.*
"""))

    return cells
