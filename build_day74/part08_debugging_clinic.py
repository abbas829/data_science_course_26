"""part08_debugging_clinic.py
Builds Section 16:
- 30 Real-World Debugging Clinic Scenarios
- Problem, Buggy Code, Error/Symptom, Root Cause, Working Fix, and Engineering Prevention Rule
- Executable Demonstrations of Critical Debugging Scenarios
"""

def get_cells():
    cells = []

    # Markdown Cell 13: Section 16 Debugging Clinic Overview
    md_clinic = r"""# Section 16 — Real-World Debugging Clinic: 30 Production Failure Modes

This clinic catalogues 30 high-impact pitfalls in model interpretability and Explainable AI encountered in production environments. Each scenario details the architectural anti-pattern, buggy code snippet, symptom, root cause, working fix, and engineering prevention rule.

---

### Scenario 01: Unstandardized Coefficients Comparison
- **Mistake:** Comparing linear regression coefficients directly when features have vastly different scales (e.g., income in dollars vs. age in years).
- **Buggy Snippet:** `plt.bar(features, model.coef_)`
- **Symptom:** Features with tiny numerical units (e.g., annual income in dollars where $100,000$ yields $\beta \approx 10^{-5}$) appear completely insignificant, while age ($\beta \approx 50$) appears dominant.
- **Root Cause:** Unstandardized coefficients depend on the arbitrary unit of measurement: $\Delta y = \beta_j \Delta x_j$.
- **Fix:** Standardize continuous features with `StandardScaler()` prior to fitting, or multiply coefficients by feature standard deviations: $\beta_j^* = \beta_j \cdot \sigma(x_j)$.
- **Prevention Rule:** Never compare raw regression coefficients without unit normalization.

### Scenario 02: Interpreting Logistic Coefficients as Direct Probabilities
- **Mistake:** Stating that a logistic regression coefficient $\beta_j = 0.5$ means "the probability increases by 50 percentage points".
- **Buggy Snippet:** `prob_change = logit_model.coef_[0]`
- **Symptom:** Wildly erroneous stakeholder claims; probabilities mathematically exceeding $1.0$.
- **Root Cause:** Logistic regression models the log-odds $\ln(p / (1-p))$, not probability $p$. The odds ratio is $\text{OR} = \exp(\beta_j)$.
- **Fix:** Explain impact in terms of relative odds: "A 1-unit increase multiplies the odds of default by $\exp(0.5) \approx 1.65$ (a $65\%$ increase in odds)".
- **Prevention Rule:** Always distinguish odds ratios from marginal probability shifts.

### Scenario 03: Treating Tree Impurity (MDI) as General Feature Relevance
- **Mistake:** Relying on `RandomForestClassifier.feature_importances_` to prune features for production.
- **Buggy Snippet:** `important_features = features[rf.feature_importances_ > 0.05]`
- **Symptom:** Continuous noise features (e.g., timestamp IDs or random floats) get high MDI, while binary ground-truth predictors get discarded.
- **Root Cause:** MDI counts in-sample split purity gains; continuous variables offer infinitely more candidate thresholds to split noise.
- **Fix:** Use out-of-sample Permutation Feature Importance (`permutation_importance`) on a held-out validation set.
- **Prevention Rule:** Never use MDI as the sole criteria for feature selection in production.

### Scenario 04: Computing Permutation Importance on the Training Split
- **Mistake:** Running `permutation_importance(model, X_train, y_train)`.
- **Buggy Snippet:** `pfi = permutation_importance(rf, X_train, y_train)`
- **Symptom:** Memorized noisy features appear critical because shuffling them degrades overfitted training scores.
- **Root Cause:** PFI on training data measures what the model *memorized*, not what generalizes out-of-sample.
- **Fix:** Evaluate PFI exclusively on validation or out-of-fold data: `permutation_importance(rf, X_val, y_val)`.
- **Prevention Rule:** Model interpretability must audit generalization performance, not memorization capacity.

### Scenario 05: Ignoring Collinear Redundancy in Feature Importance
- **Mistake:** Concluding a feature is useless because its PFI or MDI is near zero, despite being a known business driver.
- **Buggy Snippet:** `drop_list = [f for f, imp in zip(cols, pfi.importances_mean) if imp < 0.01]`
- **Symptom:** Eliminating redundant features crashes model performance because the partner feature alone was not sufficient.
- **Root Cause:** Correlated features divide attribution. Shuffling one feature allows the model to leverage its collinear twin.
- **Fix:** Cluster correlated features using hierarchical clustering or VIF before calculating attribution.
- **Prevention Rule:** Pair all feature importance evaluations with collinearity correlation matrices.

### Scenario 06: Explaining the Wrong Classification Class in SHAP / LIME
- **Mistake:** Passing multi-class model probabilities or extracting index 0 when explaining a rare positive fraud or default event.
- **Buggy Snippet:** `shap_values = explainer(X_test)[:, :, 0]  # Extracts Class 0 (Non-Default)`
- **Symptom:** Signs are inverted: features increasing default risk appear with negative blue bars.
- **Root Cause:** Binary classification produces two complementary probability outputs; index 0 represents the negative class.
- **Fix:** Explicitly extract the index corresponding to the target event: `shap_values = explainer(X)[:, :, 1]`.
- **Prevention Rule:** Unit test explanation polarity against a known synthetic edge case.

### Scenario 07: Confusing Predicted Class Labels with Probabilities in Local Surrogates
- **Mistake:** Passing `model.predict` (discrete classes 0 or 1) instead of `model.predict_proba` to a local surrogate explainer.
- **Buggy Snippet:** `explainer.explain_instance(x, model.predict)`
- **Symptom:** Local surrogate regression fails to converge or produces erratic, step-like attribution weights.
- **Root Cause:** Local linear surrogates require continuous smooth probability gradients to estimate local tangents.
- **Fix:** Always provide continuous probability estimation functions: `model.predict_proba`.
- **Prevention Rule:** Enforce continuous float return types in explanation function signatures.

### Scenario 08: Transformed Feature Name Misalignment
- **Mistake:** Indexing fitted pipeline coefficients using the raw pre-transformation column names.
- **Buggy Snippet:** `pd.Series(pipe.named_steps['reg'].coef_, index=X_raw.columns)`
- **Symptom:** Shape mismatch error (`ValueError: Length of values does not match length of index`) or disastrously wrong feature names assigned to weights.
- **Root Cause:** One-hot encoding expands categorical columns into multiple dummy indicator columns.
- **Fix:** Recover expanded names via `pipe.named_steps['preproc'].get_feature_names_out()`.
- **Prevention Rule:** Never index transformed coefficients with raw unencoded feature names.

### Scenario 09: Explaining Transformed Variables Without Documenting Reversal
- **Mistake:** Providing customer adverse action notices quoting standardized z-scores (e.g., "Your credit utilization was +2.4 SD").
- **Buggy Snippet:** `print(f"Driver: {feat} = {x_trans[feat]}")`
- **Symptom:** Regulatory rejection of notices; customer confusion.
- **Root Cause:** Standardized features are meaningful to gradient solvers, not human applicants.
- **Fix:** Map standardized values back to raw human units before generating adverse action reports.
- **Prevention Rule:** Local explanations intended for stakeholders must be presented in native business units.

### Scenario 10: Incompatible SHAP API Versioning Syntax
- **Mistake:** Calling deprecated SHAP functions like `shap.summary_plot(shap_values.values)` without passing the explanation object.
- **Buggy Snippet:** `shap.plots.waterfall(shap_values)` on a 2D array.
- **Symptom:** `TypeError: An Explanation object was expected but an ndarray was received.`
- **Root Cause:** Modern SHAP (v0.40+) encapsulates values, base values, and data into an `Explanation` slice.
- **Fix:** Pass a single instance slice of the `Explanation` object: `shap.plots.waterfall(shap_values[0])`.
- **Prevention Rule:** Pin SHAP API syntax to `shap.Explanation` objects.

### Scenario 11: Assuming All SHAP Explainers Return Identical Shapes
- **Mistake:** Writing universal explanation parsing code assuming `shap_values` is always a 2D array.
- **Buggy Snippet:** `total_attr = shap_values.sum(axis=1)`
- **Symptom:** `IndexError` or unexpected shape when switching between `TreeExplainer` and `KernelExplainer`.
- **Root Cause:** Binary `TreeExplainer` in recent versions returns `(N, M)`, whereas multiclass returns `(N, M, C)`.
- **Fix:** Validate dimensions explicitly: `if shap_vals.ndim == 3: shap_vals = shap_vals[:, :, class_idx]`.
- **Prevention Rule:** Assert dimensionality before performing mathematical reductions.

### Scenario 12: Misinterpreting SHAP Output Scales (Log-Odds vs. Probabilities)
- **Mistake:** Summing SHAP values from a tree classifier and expecting them to sum to the predicted probability.
- **Buggy Snippet:** `assert base_val + np.sum(shap_vals) == predicted_prob`
- **Symptom:** Assertion failure; sum equals $1.85$ while predicted probability is $0.86$.
- **Root Cause:** `TreeExplainer` on margin-based models defaults to **log-odds (logit)** space to preserve exact additivity.
- **Fix:** Transform the sum through the logistic sigmoid: $\sigma(\phi_0 + \sum \phi_i) = \frac{1}{1 + \exp(-(\phi_0 + \sum \phi_i))}$.
- **Prevention Rule:** Always verify whether the explainer operates in margin (log-odds) or probability space.

### Scenario 13: Using Enormous Background Datasets in KernelExplainer
- **Mistake:** Passing the entire training set ($N=50,000$) as the background dataset to `shap.KernelExplainer`.
- **Buggy Snippet:** `explainer = shap.KernelExplainer(model.predict_proba, X_train)`
- **Symptom:** Kernel hangs indefinitely, consuming $100\%$ CPU for hours.
- **Root Cause:** `KernelExplainer` evaluates model predictions $O(N_{\text{background}} \cdot 2^{|M|})$ times.
- **Fix:** Summarize background data using k-means medoids or random subsampling: `shap.sample(X_train, 100)`.
- **Prevention Rule:** Restrict model-agnostic background samples to $50 - 100$ representative medoids.

### Scenario 14: Over-Sampling Perturbations in LIME on High-Dimensional Data
- **Mistake:** Generating $100,000$ perturbations for a 500-feature text classification problem.
- **Buggy Snippet:** `lime.explain_instance(x, model.predict_proba, num_samples=100000)`
- **Symptom:** Out-of-memory crash during distance matrix computation.
- **Root Cause:** Memory consumption scales as $O(N_{\text{samples}} \cdot D)$.
- **Fix:** Cap perturbation samples to $1,000 - 2,000$ and apply sparse representation.
- **Prevention Rule:** Set explicit memory and sample bounds on local perturbation engines.

### Scenario 15: Assuming SHAP Values Establish Real-World Causality
- **Mistake:** Advising a business executive: "If we decrease customer tenure by 2 years, default rate will drop by $15\%$."
- **Buggy Snippet:** *Executive report stating SHAP proves causal levers.*
- **Symptom:** Regulatory audit sanctions and disastrous operational interventions.
- **Root Cause:** Observational attribution reflects statistical association within the historical training distribution, not the counterfactual effect of an intervention.
- **Fix:** Clearly label attributions as observational associations; validate policy interventions using randomized controlled trials (A/B testing) or do-calculus.
- **Prevention Rule:** Explicitly prohibit causal language in model explanation headers.

### Scenario 16: Extrapolating Local LIME Surrogates Globally
- **Mistake:** Using a LIME linear model fitted around applicant $A$ to predict or explain applicant $B$.
- **Buggy Snippet:** `pred_b = lime_surrogate.predict(x_b)`
- **Symptom:** Massive prediction error and nonsensical explanations.
- **Root Cause:** LIME surrogate $g$ is optimized strictly within a local radius $\sigma$ around instance $x_a$.
- **Fix:** Fit a fresh surrogate for every distinct instance being explained.
- **Prevention Rule:** Never serialize and reuse local surrogate weights across different observations.

### Scenario 17: Passing Unweighted Samples to Local Surrogates
- **Mistake:** Fitting the local linear surrogate using standard OLS without applying sample proximity weights $\pi_x(z)$.
- **Buggy Snippet:** `Ridge().fit(z_samples, f_z)  # Missing sample_weight!`
- **Symptom:** The surrogate explains global average trends rather than local instance behavior.
- **Root Cause:** Without distance weighting, the surrogate solves standard global linear regression over perturbed noise.
- **Fix:** Pass exponential proximity weights to the surrogate solver: `Ridge().fit(z_samples, f_z, sample_weight=weights)`.
- **Prevention Rule:** Assert non-uniform sample weights in all local surrogate algorithms.

### Scenario 18: Random Seed Sensitivity in Local Surrogates
- **Mistake:** Re-running LIME on the exact same applicant and obtaining conflicting explanations for an adverse action notice.
- **Buggy Snippet:** `explainer.explain_instance(x, model, random_state=None)`
- **Symptom:** Auditor observes top feature shifting between runs, invalidating compliance.
- **Root Cause:** Monte Carlo perturbation sampling introduces variance when sample count $N$ is small.
- **Fix:** Fix explicit random seeds and increase perturbation sample size until feature rankings stabilize.
- **Prevention Rule:** Require deterministic seeding and bootstrap stability verification for compliance explanations.

### Scenario 19: Confusing Partial Dependence (PDP) with ICE
- **Mistake:** Concluding a feature has zero effect because its PDP curve is completely horizontal.
- **Buggy Snippet:** `PartialDependenceDisplay.from_estimator(model, X, ['feature_with_interaction'], kind='average')`
- **Symptom:** Model actually uses the feature heavily; PDP curve shows flat zero slope.
- **Root Cause:** Positive effects in one subgroup cancel negative effects in another when averaged across the population.
- **Fix:** Always inspect ICE curves alongside PDP: `kind='both'`.
- **Prevention Rule:** Never interpret flat PDP curves without verifying individual ICE trajectory dispersion.

### Scenario 20: PDP Extrapolation in Strongly Correlated Features
- **Mistake:** Interpreting a 2-way PDP between `square_feet` and `bedrooms` in unrealistic grid regions (e.g. 5 bedrooms in 400 sqft).
- **Buggy Snippet:** *Evaluating PDP across a full Cartesian grid without checking joint support.*
- **Symptom:** Nonsensical model predictions dominating the partial dependence display.
- **Root Cause:** PDP computes marginal expectations by forcing unrealistic feature combinations outside the training manifold.
- **Fix:** Overlay a 2D scatter plot of empirical training points or evaluate Accumulated Local Effects (ALE).
- **Prevention Rule:** Add rug plots or scatter overlays to PDP displays to identify empty support zones.

### Scenario 21: Prescribing Unrealistic or Impossible Counterfactuals
- **Mistake:** An algorithmic recourse engine telling a rejected applicant: "Decrease your age by 8 years."
- **Buggy Snippet:** `counterfactual = minimize_distance(x, immutable_features=[])`
- **Symptom:** Absurd customer-facing recommendations; reputational and regulatory disaster.
- **Root Cause:** Optimization objective lacks immutability and monotonicity constraints.
- **Fix:** Constrain immutable features (age, historical missed payments) and enforce directional constraints (tenure can only increase).
- **Prevention Rule:** Categorize features into immutable, actionable, and non-actionable before counterfactual search.

### Scenario 22: Ignoring Probability Calibration in Decision Thresholds
- **Mistake:** Applying a fixed $0.50$ decision threshold on an uncalibrated Random Forest with high Brier score loss.
- **Buggy Snippet:** `is_approved = (pipe.predict_proba(x)[:, 1] < 0.50)`
- **Symptom:** Excess default losses despite stellar test ROC-AUC.
- **Root Cause:** Tree ensembles push probabilities away from 0 and 1, distorting the empirical risk mapping.
- **Fix:** Calibrate probabilities using `CalibratedClassifierCV(method='isotonic')` or optimize operating thresholds via cost-utility curves.
- **Prevention Rule:** Mandatory Brier score and calibration curve sign-off prior to production deployment.

### Scenario 23: Masking Disparate Impact via Aggregate Global Accuracy
- **Mistake:** Reporting $95\%$ model accuracy without evaluating performance across customer sub-segments.
- **Buggy Snippet:** `print(f"Overall Accuracy: {accuracy_score(y_test, y_pred)}")`
- **Symptom:** The model achieves $98\%$ accuracy on prime salaried applicants, but only $45\%$ accuracy on self-employed applicants.
- **Root Cause:** High-prevalence majority cohorts dominate aggregate loss functions.
- **Fix:** Compute subgroup confusion matrices and accuracy disparities across operational cohorts.
- **Prevention Rule:** Disaggregate all evaluation metrics across protected and operational groups.

### Scenario 24: Drawing Subgroup Conclusions from Low-Sample Noise
- **Mistake:** Over-interpreting a $100\%$ default rate in a subgroup that contains only 3 test applicants.
- **Buggy Snippet:** `report_subgroup_disparity(min_sample_size=1)`
- **Symptom:** Misguided engineering efforts chasing small-sample random noise.
- **Root Cause:** Standard error of proportion $\sqrt{p(1-p)/N}$ explodes when $N$ is small.
- **Fix:** Require minimum sample thresholds ($N \ge 50$) and compute Wilson score confidence intervals.
- **Prevention Rule:** Suppress subgroup reporting when sample counts fail minimum statistical power requirements.

### Scenario 25: Treating High Explanation Stability as Proof of Correctness
- **Mistake:** Assuming that because an explanation method produces identical results across 10 runs, the explanation is ground truth.
- **Buggy Snippet:** `assert explanation_variance == 0  # Declared 100% correct!`
- **Symptom:** An algorithm consistently reproduces a biased, flawed attribution.
- **Root Cause:** Stability measures deterministic precision, not epistemological accuracy.
- **Fix:** Triangulate findings across multiple independent XAI paradigms (Parametric slopes, PFI, SHAP, ICE).
- **Prevention Rule:** High stability is a necessary condition for reliability, never a sufficient condition for truth.

### Scenario 26: Comparing Explanations Across Incompatible Output Scales
- **Mistake:** Directly comparing Logistic Regression coefficients (log-odds) with Random Forest probability importances.
- **Buggy Snippet:** `df_compare = pd.DataFrame({'Logit': coef, 'RF': rf_mdi})`
- **Symptom:** Rankings appear completely contradictory, confusing executives.
- **Root Cause:** Log-odds are unbounded $(-\infty, +\infty)$, while tree probability splits are bounded $[0, 1]$.
- **Fix:** Standardize both metrics to rank-orders or convert both to marginal probability impacts.
- **Prevention Rule:** Never plot attributions on shared axes without scale normalization.

### Scenario 27: Handling Missing Values During Local Explanations
- **Mistake:** Passing unhandled `np.nan` values directly into a model-agnostic perturbation engine.
- **Buggy Snippet:** `perturbations = x_raw + rng.normal(0, 1, size=(1000, 10))  # Propagates NaNs`
- **Symptom:** Black-box predictor returns all-NaN outputs or throws `ValueError`.
- **Root Cause:** Distance calculations and estimators crash on missing values unless wrapped in preprocessing pipelines.
- **Fix:** Pass raw inputs through the full pipeline containing `SimpleImputer` before perturbation.
- **Prevention Rule:** Ensure all explanation routines execute through complete, self-contained pipeline objects.

### Scenario 28: Using Test Set Results to Manually Tune Explanations
- **Mistake:** Changing feature engineering or dropping variables repeatedly based on final test set SHAP plots.
- **Buggy Snippet:** *Looping over test set explanations to adjust training parameters.*
- **Symptom:** Subtle data leakage; overfitted explanations that fail on future production cohorts.
- **Root Cause:** Test sets must remain uncorrupted holdouts used exclusively for final unbiased validation.
- **Fix:** Conduct all exploratory interpretability audits on training or cross-validation holdouts.
- **Prevention Rule:** Lock test set access behind audit governance protocols.

### Scenario 29: Assuming Feature Importance Implies Algorithmic Fairness
- **Mistake:** Believing that because a sensitive attribute (e.g., zip code or gender) has low feature importance, the model is fair.
- **Buggy Snippet:** `if shap_importance['zip_code'] < 0.01: approve_fairness()`
- **Symptom:** Regulatory action for disparate impact via proxy variables.
- **Root Cause:** Redundant features (e.g., credit history, school district) act as proxies, reconstructing sensitive signals.
- **Fix:** Conduct formal demographic parity and equalized odds fairness audits.
- **Prevention Rule:** Low feature attribution is never proof of demographic fairness.

### Scenario 30: Decoupling Preprocessing from the Serialized Estimator
- **Mistake:** Saving only `model.pkl` and relying on external, unversioned scripts to preprocess explanation inputs.
- **Buggy Snippet:** `joblib.dump(pipe.named_steps['model'], 'estimator.pkl')`
- **Symptom:** Production serving crash due to missing one-hot columns or mismatched scaling parameters.
- **Root Cause:** Inconsistent feature encoding destroys explanation integrity and model accuracy.
- **Fix:** Serialize the complete, unified `Pipeline` containing both preprocessor and estimator.
- **Prevention Rule:** Never serialize a bare estimator without its attached preprocessing pipeline.
"""
    cells.append(("markdown", md_clinic))

    # Code Cell 13: Executable Demonstrations of Clinic Scenarios
    code_clinic = """# Code Cell 13: Executable Demonstrations of Critical XAI Debugging Scenarios
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

print("=" * 80)
print("EXECUTING REAL-WORLD XAI DEBUGGING SCENARIOS")
print("=" * 80)

# -----------------------------------------------------------------------------
# Demonstration 1: Scenario 04 — Training vs. Validation Permutation Importance
# -----------------------------------------------------------------------------
# Train an overfitted decision tree on random noise to prove in-sample PFI illusion
from sklearn.tree import DecisionTreeClassifier

X_noise_train = rng.normal(0, 1, size=(200, 5))
y_noise_train = rng.integers(0, 2, size=200) # Pure random noise!

X_noise_val = rng.normal(0, 1, size=(200, 5))
y_noise_val = rng.integers(0, 2, size=200)

tree_overfit = DecisionTreeClassifier(max_depth=None, random_state=42)
tree_overfit.fit(X_noise_train, y_noise_train)

pfi_train_illusion = permutation_importance(tree_overfit, X_noise_train, y_noise_train, scoring='accuracy', random_state=42)
pfi_val_reality = permutation_importance(tree_overfit, X_noise_val, y_noise_val, scoring='accuracy', random_state=42)

print("Scenario 04 Audit: Decision Tree Fitted on PURE RANDOM NOISE:")
print(f"  Training Set Apparent PFI (Memorization Illusion): {pfi_train_illusion.importances_mean.mean():.4f} (High Importance!)")
print(f"  Validation Set True PFI (Generalization Reality): {pfi_val_reality.importances_mean.mean():.4f} (Zero/Negative Importance)")
print("  => Proven: Never run permutation importance on the training split!\\n")

# -----------------------------------------------------------------------------
# Demonstration 2: Scenario 12 — Verifying Logit vs. Probability Scale
# -----------------------------------------------------------------------------
# Show how log-odds additivity maps cleanly through the sigmoid function
z_base = 0.50
shap_deltas = np.array([0.80, -0.40, 1.10, -0.25])
z_final = z_base + np.sum(shap_deltas)

prob_final = 1.0 / (1.0 + np.exp(-z_final))
print("Scenario 12 Audit: Log-Odds to Probability Transformation:")
print(f"  Base Log-Odds:          z_0 = {z_base:.2f}")
print(f"  Sum of SHAP Logits:     sum(phi) = {np.sum(shap_deltas):.2f}")
print(f"  Final Output Logit:     z_final = {z_final:.2f}")
print(f"  True Model Probability: P(Y=1) = sigma(z_final) = {prob_final * 100:.2f}%")
print("  => Proven: SHAP additivity holds in logit space; probability requires sigmoid mapping.")
print("=" * 80)
"""
    cells.append(("code", code_clinic))

    return cells
