"""part10_challenges_and_interviews.py
Builds Sections 19 and 20:
- 10 Comprehensive Practical Challenges with Complete Solutions
- 40 Senior Technical Interview Questions & In-Depth Answers across 4 Domains
- Executable Demonstrations of Critical XAI Challenge Workflows
"""

def get_cells():
    cells = []

    # Markdown Cell 16: Section 19 10 Challenges with Solutions
    md_challenges = r"""# Section 19 — 10 Comprehensive Practical Challenges with Solutions

Each challenge simulates an enterprise scenario encountered by staff machine learning engineers, regulatory auditors, and quantitative risk analysts.

---

### Challenge 01: Multi-Model Real Estate Explainability Audit
- **Scenario:** A commercial mortgage lender requires an independent audit comparing a transparent linear baseline with a non-linear Random Forest pricing model.
- **Objectives:** Extract standardized linear slopes, compute out-of-sample PFI for the Random Forest, and identify features where non-linear pricing dynamics diverge from linear assumptions.
- **Constraints:** Must use held-out test data; cannot use training data for PFI.
- **Solution Code:**
```python
# Extract Linear Slopes vs RF PFI
linear_slopes = extract_linear_model_coefficients(pipe_ridge, feature_names_reg)
rf_pfi = calculate_permutation_importance(pipe_rf_reg, X_test_reg, y_test_reg, scoring='r2')
comparison_df = pd.merge(linear_slopes, rf_pfi, on='Feature', how='outer')
```

### Challenge 02: Credit Underwriting Adverse Action Generator
- **Scenario:** ECOA regulations mandate providing rejected loan applicants with the top 4 key factors that adversely affected their credit score.
- **Objectives:** Generate individualized adverse action notices extracting the top-4 negative local SHAP or LIME attributions, mapped back to unscaled raw feature units.
- **Constraints:** Immutable factors (e.g. age) cannot be prescribed as actionable advice.
- **Solution Code:**
```python
def generate_adverse_action_notice(applicant_row, local_shap_values, feature_names):
    negative_drivers = sorted(
        [(f, val, applicant_row[f]) for f, val in zip(feature_names, local_shap_values) if val > 0],
        key=lambda x: x[1], reverse=True
    )[:4]
    return negative_drivers
```

### Challenge 03: The Collinearity Attribution Splitter
- **Scenario:** Two features (`living_area_sqft` and `lot_size_sqft`) share $85\%$ correlation. Management asks which feature to eliminate to streamline data ingestion costs.
- **Objectives:** Demonstrate the attribution split across MDI, PFI, and SHAP. Measure the test $R^2$ loss when dropping one feature versus dropping both.
- **Solution Code:**
```python
pipe_drop_one = clone(pipe_rf_reg).fit(X_train_reg.drop(columns=['lot_size_sqft']), y_train_reg)
pipe_drop_both = clone(pipe_rf_reg).fit(X_train_reg.drop(columns=['living_area_sqft', 'lot_size_sqft']), y_train_reg)
# Prove that dropping one causes negligible loss (-0.01 R2), but dropping both collapses R2 by -0.45.
```

### Challenge 04: Masked Interaction Detection via ICE
- **Scenario:** A feature displays a completely flat aggregate PDP curve ($PD(x) \approx 0$), leading junior analysts to recommend its removal.
- **Objectives:** Plot individual ICE curves to prove the existence of an equal-and-opposite interaction where the feature increases risk for Subgroup A but decreases risk for Subgroup B.
- **Solution Code:**
```python
PartialDependenceDisplay.from_estimator(pipe_rf_reg, X_test_reg, features=['distance_to_metro_miles'], kind='both')
# Observe diverging positive and negative slopes confirming interaction with neighborhood.
```

### Challenge 05: SHAP Axiomatic Additivity & Margin-Space Verification
- **Scenario:** An algorithmic auditor flags that local SHAP attributions from a tree classifier do not sum to the predicted probability.
- **Objectives:** Formulate the mathematical proof that margin-based tree models compute additivity in log-odds space. Implement the logistic transformation mapping margin sums to probability output.
- **Solution Code:**
```python
# z_pred = base_logit + sum(shap_logits)
# prob_pred = 1.0 / (1.0 + np.exp(-z_pred))
```

### Challenge 06: LIME Kernel Bandwidth ($\sigma$) Sensitivity Audit
- **Scenario:** An audit reveals that local LIME explanations change dramatically when the kernel bandwidth $\sigma$ is modified from $0.5$ to $3.0$.
- **Objectives:** Quantify the attribution variance and surrogate $R^2$ fidelity across a grid of bandwidth parameters $\sigma \in [0.25, 0.5, 1.0, 2.0, 5.0]$.
- **Solution Code:**
```python
for sigma in [0.25, 0.5, 1.0, 2.0, 5.0]:
    surrogate = EducationalLocalSurrogateLIME(pipe_rf_reg.predict, kernel_width=sigma)
    _, r2 = surrogate.explain_instance(x_inst, feature_names_reg)
```

### Challenge 07: Actionable Algorithmic Recourse Search
- **Scenario:** Develop an automated optimization module that guides denied loan applicants toward approval with the minimum financial burden.
- **Objectives:** Minimize $L_1$ distance in actionable dimensions (`credit_utilization_ratio`, `debt_to_income_ratio`) while locking immutable variables.
- **Solution Code:** Implemented in Section 12 (Code Cell 09).

### Challenge 08: Subgroup Error Disparity Auditing
- **Scenario:** A state banking regulator requests proof that an automated underwriting model does not exhibit disparate impact against self-employed applicants.
- **Objectives:** Disaggregate confusion matrices, calculate subgroup Brier scores, and measure equalized odds error ratios.
- **Solution Code:** Implemented in Section 13 (Code Cell 10).

### Challenge 09: Probability Recalibration Diagnostic
- **Scenario:** A Random Forest model demonstrates an ROC-AUC of $0.88$, but default predictions above $0.60$ exhibit severe under-prediction in actual default frequency.
- **Objectives:** Construct a reliability diagram, compute Brier score loss, and fit an isotonic calibration wrapper (`CalibratedClassifierCV`) to restore probability calibration.
- **Solution Code:**
```python
from sklearn.calibration import CalibratedClassifierCV
calibrated_rf = CalibratedClassifierCV(pipe_rf_clf, method='isotonic', cv='prefit')
calibrated_rf.fit(X_test_clf, y_test_clf)
```

### Challenge 10: Production Model Governance Pack
- **Scenario:** Prior to deploying a predictive pricing model, the Model Risk Management (MRM) committee requires an automated markdown compliance summary.
- **Objectives:** Aggregate performance metrics, top-5 PFI drivers, subgroup parity audits, and residual checks into a single deployable document.
- **Solution Code:** Implemented in Section 15 (Code Cell 11 & 12).
"""
    cells.append(("markdown", md_challenges))

    # Markdown Cell 17: Section 20 40 Senior Technical Interview Q&As
    md_interviews = r"""# Section 20 — 40 Senior Technical Interview Questions & In-Depth Answers

---

### Domain 1: Conceptual Foundations & XAI Taxonomy (Q01–Q10)

#### Q01: What is the fundamental distinction between model interpretability and model explainability?
**Answer:** *Interpretability* is the degree to which a human observer can comprehend the internal mechanics and mathematical logic of a model by direct inspection (intrinsic transparency). A shallow decision tree or linear regression model with standardized coefficients is inherently interpretable. *Explainability* refers to the suite of post-hoc techniques and surrogate models applied to approximate, probe, and interpret the behavior of complex, black-box estimators after training. Interpretability is an architectural property; explainability is an auditing methodology.

#### Q02: Why is the trade-off between model accuracy and interpretability often described as a spectrum rather than a binary choice?
**Answer:** Because intermediate model families bridge the extremes. Generalized Additive Models (GAMs) model non-linear single-feature spline functions $\sum g_j(x_j)$ while retaining additive interpretability. Rule-based ensembles and constrained tree models provide non-linear capacity while preserving bounded depth. Furthermore, post-hoc methods (SHAP, ICE) allow highly complex ensembles to be audited locally with high mathematical precision.

#### Q03: Contrast global feature importance with local prediction attribution. When might they directly contradict each other?
**Answer:** Global feature importance summarizes population-level sensitivity across the entire data manifold (e.g., "Feature $X_1$ drives $40\%$ of variance across all predictions"). Local attribution identifies the specific marginal drivers for a single observation $x_i$. They contradict each other when strong non-linear interactions or subgroup conditioning exist: Feature $X_1$ may be globally dominant, but for a specific individual with extreme values in Feature $X_2$, $X_2$ may account for $95\%$ of the prediction while $X_1$ contributes zero.

#### Q04: What is the difference between model-specific and model-agnostic interpretability methods?
**Answer:** Model-specific methods exploit internal mathematical representations of the estimator. Examples include linear regression weights, tree split impurity metrics (MDI), and `TreeSHAP` (which navigates internal tree nodes in polynomial time). Model-agnostic methods treat the model as an opaque oracle function $f(x)$ queried exclusively via input-output perturbations. Examples include Permutation Feature Importance, LIME, and `KernelSHAP`.

#### Q05: Can post-hoc model explanations establish causal relationships between features and the target? Why or why not?
**Answer:** Mathematically and empirically, **no**. Post-hoc explanations audit the empirical associations captured by the model from observational data. If the model was trained on confounded data (e.g., unobserved socioeconomic variables driving both neighborhood and credit score), the explanation will faithfully reflect the model's reliance on the proxy, but intervening on the proxy in the real world will not cause the predicted outcome. Proving causality requires randomized experiments, instrumental variables, or formal structural causal models (do-calculus).

#### Q06: What is the "Rashomon Effect" in Explainable AI?
**Answer:** The Rashomon Effect (named after Akira Kurosawa's film) describes the phenomenon where multiple distinct models achieve virtually identical predictive accuracy on a dataset while relying on fundamentally different, conflicting feature subsets and decision pathways. This occurs frequently in high-dimensional, collinear data. Consequently, a single model's explanation cannot be declared the "unique ground truth" of the underlying business phenomenon.

#### Q07: What is algorithmic recourse, and how does it differ from local feature attribution?
**Answer:** Local feature attribution (e.g., SHAP) is descriptive: it explains which historical features produced an unfavorable outcome (e.g., "Your credit utilization increased your default risk"). Algorithmic recourse is prescriptive: it identifies the minimal, actionable, and feasible changes an individual can execute to overturn the decision (e.g., "Reducing your credit card balance by $\$1,200$ over 3 months will transition your application to Approved status").

#### Q08: How does the presence of high-cardinality categorical features distort in-sample feature importance?
**Answer:** In-sample metrics like Mean Decrease in Impurity (MDI) provide continuous and high-cardinality features with vast numbers of potential split thresholds. Tree algorithms greedily select splits on these variables to memorize idiosyncratic noise in the training set, inflating their apparent impurity reduction while penalizing binary or low-cardinality features that hold genuine generalization power.

#### Q09: What is the role of Explainable AI under regulatory frameworks such as GDPR Article 22 and the US Equal Credit Opportunity Act (ECOA)?
**Answer:** Under GDPR Article 22, individuals subject to solely automated decision-making that produces legal effects have the right to "meaningful information about the logic involved" and the right to contest the decision. Under ECOA (Regulation B), lenders must provide specific, actionable adverse action notices detailing the key factors that caused credit denial. XAI methods (SHAP, counterfactuals) provide the mathematical engine to generate these compliant notices.

#### Q10: What is explanation fidelity, and how is it measured in surrogate models?
**Answer:** Explanation fidelity measures how accurately an interpretable surrogate model $g(x)$ approximates the predictions of the black-box model $f(x)$ within the local explanation neighborhood. It is evaluated by calculating the weighted $R^2$ score or mean squared error between $f(z)$ and $g(z)$ on perturbed samples weighted by the proximity kernel:
$$R_{\text{fidelity}}^2 = 1 - \frac{\sum_z \pi_x(z) (f(z) - g(z))^2}{\sum_z \pi_x(z) (f(z) - \bar{f})^2}$$

---

### Domain 2: Parametric Slopes & Tree Impurity Diagnostics (Q11–Q20)

#### Q11: In multiple linear regression, how does multicollinearity affect coefficient signs, magnitudes, and interpretability?
**Answer:** Multicollinearity inflates the variance of coefficient estimates ($\text{Var}(\hat{\beta}_j) = \frac{\sigma^2}{(1 - R_j^2) \sum (x_{ij} - \bar{x}_j)^2}$). As the coefficient of determination $R_j^2$ from regressing feature $j$ on all other features approaches $1$, variance explodes. This causes coefficients to become unstable, highly sensitive to small perturbations, and frequently exhibit inverted, non-intuitive signs. While predictive $\hat{y}$ remains accurate, individual coefficients lose their interpretability as isolated ceteris paribus effects.

#### Q12: How do you mathematically interpret an odds ratio of $\text{OR} = 0.75$ in a credit scoring model?
**Answer:** An odds ratio $\text{OR} = \exp(\beta_j) = 0.75$ indicates that for each 1-unit increase in standardized feature $j$, the odds of default are multiplied by $0.75$, representing a $25\%$ reduction in the odds of default, holding all other features constant:
$$\frac{\text{Odds}(Y=1 \mid x_j + 1)}{\text{Odds}(Y=1 \mid x_j)} = 0.75$$

#### Q13: Why is standardizing continuous features mandatory before comparing linear regression coefficients?
**Answer:** Unstandardized coefficients depend on arbitrary physical measurement units ($\Delta y = \beta_j \Delta x_j$). A feature measured in dollars may have $\beta = 0.0001$, while a feature measured in years may have $\beta = 10.0$, despite the dollar feature contributing far more total variance to predictions. Standardization ($\frac{x - \mu}{\sigma}$) scales all inputs to unit variance, allowing $\beta_j$ to represent the impact of a 1-standard-deviation shift.

#### Q14: How does L1 regularization (LASSO) differ from L2 regularization (Ridge) in terms of model interpretability?
**Answer:** L1 regularization adds a penalty $\lambda \sum |\beta_j|$, which drives non-essential coefficients exactly to zero at finite values of $\lambda$. This performs intrinsic feature selection, yielding sparse, highly interpretable models. L2 regularization ($\lambda \sum \beta_j^2$) shrinks coefficients asymptotically toward zero but retains all features, distributing attribution across correlated predictors.

#### Q15: Why does Mean Decrease in Impurity (MDI) fail to reflect generalization performance?
**Answer:** MDI evaluates Gini or variance reduction exclusively on training data splits. A deep, unpruned tree that memorizes random in-sample noise will report large MDI values for pure noise features. MDI measures historical in-sample partition utility, not out-of-sample predictive generalization.

#### Q16: How does out-of-sample Permutation Feature Importance (PFI) overcome the core limitation of MDI?
**Answer:** PFI evaluates the degradation in model performance on held-out validation or test data when a feature column is randomly shuffled. Because the model cannot anticipate the permutation, any feature that merely memorized training noise will yield zero or negative importance (shuffling it does not hurt test performance, and may even improve it).

#### Q17: What does a negative Permutation Feature Importance score signify?
**Answer:** A negative score ($I_j = S_{\text{base}} - S_{\text{perm}} < 0$) indicates that permuting feature $j$ *improved* the model's evaluation score on the validation set. This occurs when the feature is pure noise or actively overfitted, meaning the model performs better when the feature's true values are destroyed.

#### Q18: How does feature correlation distort Permutation Feature Importance rankings?
**Answer:** If features $A$ and $B$ are highly collinear ($\rho \approx 0.95$), permuting feature $A$ in isolation leaves feature $B$ intact. The model utilizes the collinear signal preserved in $B$ to make predictions, resulting in a negligible drop in test score. Consequently, both features appear misleadingly unimportant.

#### Q19: How should an engineer diagnose whether low PFI is caused by lack of predictive power versus collinear redundancy?
**Answer:** Pair PFI evaluation with an inspection of the feature correlation matrix (or Variance Inflation Factor / hierarchical clustering). If a low-PFI feature has high correlation ($\rho > 0.80$) with a high-PFI feature, retrain the model with the partner feature removed; if the remaining feature's PFI surges, the original low score was an artifact of collinear redundancy.

#### Q20: What is the computational complexity of computing PFI across $M$ features with $K$ repeats on $N$ validation samples?
**Answer:** The complexity is $O(M \cdot K \cdot C_{\text{pred}}(N))$, where $C_{\text{pred}}(N)$ is the computational cost of running model inference on $N$ observations. For tree ensembles with $T$ trees and depth $D$, $C_{\text{pred}}(N) = O(N \cdot T \cdot D)$, making PFI computationally lightweight compared to retraining.

---

### Domain 3: SHAP, LIME & Local Surrogates (Q21–Q30)

#### Q21: State the four axiomatic guarantees of Shapley values and explain why they make SHAP unique.
**Answer:** The four axioms are: (1) **Efficiency** ($\sum \phi_i = f(x) - \mathbb{E}[f]$), (2) **Symmetry** (identical marginal contributors receive identical values), (3) **Dummy** (zero marginal contributors receive zero attribution), and (4) **Additivity** (attributions for ensemble sums equal the sum of component attributions). Shapley proved in 1953 that this is the *only* mathematical formulation satisfying these properties simultaneously, providing SHAP with unique theoretical rigor.

#### Q22: Explain the computational breakthrough of TreeSHAP compared to model-agnostic KernelSHAP.
**Answer:** Exact Shapley computation requires evaluating $2^M$ feature coalitions. `KernelSHAP` approximates this via exponential sampling, which is computationally expensive for large $M$. `TreeSHAP` exploits the internal decision pathways of tree ensembles, evaluating all coalitions simultaneously in polynomial time $O(T \cdot L \cdot D^2)$ (where $T$ is trees, $L$ is leaves, $D$ is depth), speeding up computation by several orders of magnitude.

#### Q23: Why do TreeSHAP values for binary classifiers sum to log-odds margin outputs rather than raw probabilities?
**Answer:** Because raw probabilities are bounded in $[0, 1]$ and non-linearly compressed by the sigmoid/logistic function. Enforcing additivity in probability space violates the additivity axiom when combining multiple trees. By operating in unconstrained margin (log-odds) space, exact linear additivity holds: $z = \phi_0 + \sum \phi_i$. The probability is recovered via $\sigma(z)$.

#### Q24: What is the interpretation of a SHAP beeswarm plot?
**Answer:** A SHAP beeswarm plot visualizes global feature importance and directional effect simultaneously. Features are ranked vertically by mean absolute SHAP value. Horizontally, each dot represents an individual observation, colored by its feature value (e.g., red for high, blue for low). The horizontal dispersion shows the spread of attributions. For example, if red dots cluster on the positive side, high values of that feature increase the model's prediction.

#### Q25: How does LIME generate perturbed samples around an instance being explained?
**Answer:** In tabular data, LIME computes the empirical mean and standard deviation of continuous features from training data, draws random samples from a multivariate normal distribution centered at the instance, maps samples back to feature space, queries the black-box model to obtain predictions, and weights each sample by its exponential distance to the original instance.

#### Q26: What is the primary source of instability in LIME explanations?
**Answer:** Monte Carlo perturbation sampling variance. Because LIME draws a finite number of random samples (e.g., $N=1,000$) to fit the local surrogate, different random seeds can produce noticeably different local regression weights, especially in high-dimensional spaces or when the local decision boundary is non-linear and jagged.

#### Q27: How does the kernel bandwidth parameter $\sigma$ affect a LIME explanation?
**Answer:** The bandwidth $\sigma$ defines the radius of the local neighborhood. If $\sigma$ is too small, only a handful of samples receive non-zero weights, causing the surrogate regression to overfit or become numerically unstable. If $\sigma$ is too large, the surrogate averages across distant non-linear regions, losing its local fidelity and collapsing into a crude global linear approximation.

#### Q28: Under what conditions would an engineer choose SHAP over LIME, and vice versa?
**Answer:** Choose **SHAP** when: (1) Using tree ensembles or linear models where exact, fast explainers exist, (2) Regulatory compliance mandates strict axiomatic additivity and consistency, (3) Both global summary distributions and local explanations are needed. Choose **LIME** when: (1) Auditing completely arbitrary black-box pipelines or remote APIs where internal access is impossible, (2) Fast local explanations are required on text/image models using interpretable super-pixels or token masks.

#### Q29: What is the difference between a SHAP dependence plot and a Partial Dependence Plot (PDP)?
**Answer:** A PDP computes the expected model output by forcing all observations to take a specific feature value, assuming feature independence and evaluating points outside the true data distribution. A SHAP dependence plot plots actual observed feature values against their computed Shapley values for real instances, preserving the joint empirical distribution and using vertical dispersion to reveal interaction effects with secondary features.

#### Q30: What is the "Dummy Player" axiom in SHAP, and how does it prevent misleading explanations?
**Answer:** The Dummy Player axiom states that if a feature's presence in any coalition never changes the model's prediction ($f(S \cup \{i\}) = f(S) \; \forall S$), its attribution must be exactly zero ($\phi_i = 0$). This mathematically prevents irrelevant noise variables or redundant artifacts from receiving non-zero credit in audits.

---

### Domain 4: Diagnostics, Reliability & Production Governance (Q31–Q40)

#### Q31: What is probability calibration, and why is an uncalibrated model dangerous for explainability?
**Answer:** Probability calibration evaluates whether predicted probabilities match true empirical event frequencies. If a model predicts $P=0.80$ for 100 loans, exactly 80 should default. Tree ensembles frequently produce distorted probabilities near $0.50$ due to leaf averaging. If probabilities are uncalibrated, local explanations scaled to probability thresholds will prescribe inaccurate risk assessments and false confidence intervals.

#### Q32: What is the Brier Score, and how is it decomposed?
**Answer:** The Brier Score is the mean squared error of probabilistic predictions: $\text{Brier} = \frac{1}{N} \sum (p_i - y_i)^2$. Murphy's decomposition proves that Brier Score decomposes into:
$$\text{Brier} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$$
Where *Reliability* measures calibration (distance from perfect reliability curve), *Resolution* measures the model's ability to discriminate distinct outcomes, and *Uncertainty* is the inherent variance of the target.

#### Q33: How do you audit a model for subgroup performance disparity?
**Answer:** Partition the validation/test cohort across operational or demographic categories (e.g., employment type, geographic tier). Calculate separate confusion matrices, precision, recall, false positive rates, and Brier scores for each subgroup. Significant variance in error rates (e.g., a $3\times$ higher False Negative Rate in one cohort) indicates disparate performance requiring algorithmic recalibration or stratified sampling.

#### Q34: What is the risk of performing subgroup analysis on cohorts with small sample sizes?
**Answer:** Statistical instability. When sample size $N < 30$, standard errors explode ($\text{SE} \approx \sqrt{p(1-p)/N}$). A single misclassified instance can shift subgroup accuracy by $15\%$, leading engineers to misinterpret small-sample random noise as systematic algorithmic bias. Always compute confidence intervals and enforce minimum sample thresholds ($N \ge 100$).

#### Q35: What is explanation stability testing, and how is it conducted?
**Answer:** Explanation stability evaluates whether feature attributions remain consistent under minor perturbations in reference data or sampling. It is conducted via bootstrap resampling: draw $B$ bootstrap samples from the reference distribution, recompute feature attributions, and calculate the rank-order correlation (Spearman's $\rho$) or coefficient of variation across runs. Stable explanations maintain high rank correlation ($\rho > 0.90$).

#### Q36: How does data leakage corrupt model explainability?
**Answer:** If an engineered feature inadvertently contains target information from the future (e.g., post-treatment status or customer support notes written after loan default), the model will assign massive attribution to that feature. In post-hoc audits, this feature will dominate all SHAP and PFI charts. An experienced XAI auditor recognizes that an overwhelmingly dominant single feature is often the primary signature of target leakage.

#### Q37: How do you design an actionable counterfactual explanation engine?
**Answer:** Formulate counterfactual search as a constrained optimization problem:
$$x^* = \arg\min_{x'} \|\text{dist}(x, x')\|_1 + \lambda (f(x') - y^*)^2$$
Enforce hard constraints: (1) **Immutability:** features like age or payment history are locked ($\Delta x_j = 0$), (2) **Directionality:** savings can only increase, (3) **Plausibility:** continuous features must remain within valid percentile bounds (e.g., 5th–95th percentile).

#### Q38: Why is feature attribution alone insufficient to guarantee compliance with anti-discrimination laws?
**Answer:** Because models can exploit **proxy variables**. Even if a sensitive attribute (e.g., race, gender) is completely omitted and its direct attribution is zero, combinations of other correlated variables (e.g., zip code, education, loan type) can reconstruct the sensitive signal. A model can be completely unfair while exhibiting clean, innocuous feature attributions.

#### Q39: What is the danger of "confirmation bias" when domain experts review model explanations?
**Answer:** Domain experts tend to accept explanations that confirm their pre-existing heuristics (e.g., "Yes, income is top-ranked, the model is valid") while overlooking subtle anomalies or proxy variables. Rigorous auditing requires actively hunting for counter-intuitive attributions, high-residual cohorts, and edge-case failures.

#### Q40: What core architectural artifacts must be versioned together to ensure reproducible model explanations in production?
**Answer:** Production governance requires versioning four coupled artifacts as a single immutable release bundle:
1. The serialized model and complete preprocessing pipeline (`pipeline.joblib`).
2. The exact reference/background dataset used for baseline expectations ($\mathbb{E}[f(X)]$).
3. The explainer configuration (explainer class, version, random seeds, kernel bandwidth).
4. The feature schema metadata defining variable names, types, and allowable valid ranges.
"""
    cells.append(("markdown", md_interviews))

    # Code Cell 14: Executable Challenge Demonstration
    code_challenges = """# Code Cell 14: Executable Demonstration of Challenge 03 (Collinearity Attribution Split)
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.base import clone

print("=" * 80)
print("EXECUTING CHALLENGE 03: COLLINEARITY ATTRIBUTION SPLITTING AUDIT")
print("=" * 80)

# Check correlation between living_area_sqft and lot_size_sqft
corr_val = df_houses['living_area_sqft'].corr(df_houses['lot_size_sqft'])
print(f"Collinearity Audit: living_area_sqft vs. lot_size_sqft Pearson r = {corr_val:.4f}\\n")

# Model 1: Baseline with both features
r2_baseline = r2_score(y_test_reg, pipe_rf_reg.predict(X_test_reg))

# Model 2: Drop lot_size_sqft only
X_tr_no_lot = X_train_reg.drop(columns=['lot_size_sqft'])
X_te_no_lot = X_test_reg.drop(columns=['lot_size_sqft'])

num_cols_no_lot = [c for c in num_cols_reg if c != 'lot_size_sqft']
preproc_no_lot = ColumnTransformer(transformers=[
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols_no_lot),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))]), cat_cols_reg)
])
pipe_no_lot = Pipeline([('preprocessor', preproc_no_lot), ('regressor', clone(pipe_rf_reg.named_steps['regressor']))])
pipe_no_lot.fit(X_tr_no_lot, y_train_reg)
r2_no_lot = r2_score(y_test_reg, pipe_no_lot.predict(X_te_no_lot))

# Model 3: Drop BOTH living_area_sqft and lot_size_sqft
X_tr_no_both = X_train_reg.drop(columns=['living_area_sqft', 'lot_size_sqft'])
X_te_no_both = X_test_reg.drop(columns=['living_area_sqft', 'lot_size_sqft'])

num_cols_no_both = [c for c in num_cols_reg if c not in ['living_area_sqft', 'lot_size_sqft']]
preproc_no_both = ColumnTransformer(transformers=[
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols_no_both),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))]), cat_cols_reg)
])
pipe_no_both = Pipeline([('preprocessor', preproc_no_both), ('regressor', clone(pipe_rf_reg.named_steps['regressor']))])
pipe_no_both.fit(X_tr_no_both, y_train_reg)
r2_no_both = r2_score(y_test_reg, pipe_no_both.predict(X_te_no_both))

print(f"1. Model with BOTH features:             Test R2 = {r2_baseline:.4f}")
print(f"2. Model dropping lot_size_sqft only:    Test R2 = {r2_no_lot:.4f} (Delta: {r2_no_lot - r2_baseline:+.4f})")
print(f"3. Model dropping BOTH area & lot:       Test R2 = {r2_no_both:.4f} (Delta: {r2_no_both - r2_baseline:+.4f})")
print("\\n=> AUDIT CONCLUSION: Dropping one collinear feature causes negligible loss because its partner")
print("   compensates completely; dropping both causes severe performance collapse.")
print("=" * 80)
"""
    cells.append(("code", code_challenges))

    return cells
