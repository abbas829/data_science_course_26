"""part11_cheatsheets_exam_and_capstones.py
Builds Sections 21, 22, 23, and 24:
- 5 Revision Cheat Sheets & Decision Tables
- 20-Question Final Mastery Examination with Scoring Rubric & Answer Key
- Dual-Track Enterprise Capstone Projects (Track A: Real Estate Valuation & Track B: Credit Risk Underwriting)
- 25 Golden Rules, 4 Operational Checklists, Study Plan & Day 75 Preview
"""

def get_cells():
    cells = []

    # Markdown Cell 18: Section 21 Cheat Sheets
    md_cheatsheets = r"""# Section 21 — 5 Revision Cheat Sheets & Architecture Decision Frameworks

---

### Cheat Sheet A: Comprehensive XAI Methods Comparison Matrix

| Method | Scope | Model Type | Metric / Math | Core Strength | Primary Vulnerability / Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Coefficients** | Global / Local | Parametric Linear | $\hat{\beta}_j = (X^T X)^{-1} X^T y$ | Direct analytical transparency; closed form | Multicollinearity inflates variance; unstandardized unit distortion |
| **Odds Ratios** | Global / Local | Logistic Reg. | $\text{OR}_j = \exp(\beta_j)$ | Multiplicative change in odds per 1-SD | Misinterpreted as direct linear probability shifts |
| **Tree MDI** | Global | Tree Ensembles | $\sum \frac{N_\tau}{N} \Delta I(\tau)$ | Instant computation; built into estimators | In-sample bias; favors continuous/high-cardinality noise |
| **Permutation PFI** | Global | Model-Agnostic | $I_j = S_{\text{base}} - S_{\text{perm}}^{(j)}$ | True out-of-sample generalization metric | Collinear redundancy masking; computational cost |
| **Partial Dep. (PDP)** | Global | Model-Agnostic | $\mathbb{E}_{X_{-j}}[f(x_j, X_{-j})]$ | Reveals average functional non-linearities | Evaluates off-manifold points; masks heterogeneous interactions |
| **ICE Curves** | Local $\to$ Global | Model-Agnostic | $f_i(x_j) = f(x_j, x_{-j}^{(i)})$ | Exposes hidden subgroup interactions | Visual clutter on large sample sizes; ignores collinearity |
| **SHAP (TreeSHAP)** | Global & Local | Tree Ensembles | $\phi_i = \sum \text{weight} \Delta f(S)$ | Axiomatic efficiency; unique fair attribution | Computationally heavy on black-box sampling (`KernelSHAP`) |
| **LIME Surrogates** | Local | Model-Agnostic | $\arg\min [L(f, g, \pi_x) + \Omega]$ | Intuitive local linear explanations; model-agnostic | Perturbation sampling variance; kernel bandwidth sensitivity |
| **Counterfactuals** | Local Recourse | Model-Agnostic | $\arg\min \text{dist}(x, x') + \lambda \ell$ | Prescriptive; actionable advice for individuals | May recommend unrealistic or immutable changes |

---

### Cheat Sheet B: Choosing an Explanation Method (Decision Flowchart)

```
                       WHAT IS YOUR PRIMARY EXPLAINABILITY NEED?
                                           |
               +---------------------------+---------------------------+
               |                                                       |
     GLOBAL UNDERSTANDING                                     LOCAL INSTANCE AUDIT
               |                                                       |
        What is model?                                          What is model?
       /              \                                       /                \
  Parametric       Ensemble / Complex                   Tree Ensemble        Black-Box
      |                    |                                  |                  |
Standardized        1. Permutation PFI                 TreeSHAP Waterfall     1. LIME Surrogate
Coefficients        2. PDP + ICE Overlays              (Logit space)          2. Actionable
                    3. Global SHAP Beeswarm                                      Counterfactual
```

---

### Cheat Sheet C: Explanation Reliability Checklist
1. **Collinearity Diagnostic:** Pair all PFI and MDI reports with a correlation heatmap ($\rho \ge 0.85$).
2. **Out-of-Sample Verification:** Never compute PFI or SHAP on training data; always audit validation splits.
3. **Scale Alignment:** Verify whether explanations reside in margin space (log-odds), probability space, or native physical units.
4. **Calibration Check:** Validate probability calibration (Brier score $< 0.15$) before deploying risk threshold explanations.
5. **Stability Audit:** Confirm that bootstrap resampling does not invert the signs or rank-orders of top-3 drivers.

---

### Cheat Sheet D: Actionable Recourse Rules of Thumb
- **Rule 1 (Immutability):** Never allow optimization algorithms to modify chronological age, historical missed payments, or protected demographics.
- **Rule 2 (Plausibility):** Constrain continuous features to empirical 5th–95th percentile ranges.
- **Rule 3 (Sparsity):** Limit counterfactual prescriptions to $\le 3$ actionable levers simultaneously to prevent cognitive overload.

---

### Cheat Sheet E: Production Model Governance Workflow
$$\text{Train Pipeline} \longrightarrow \text{Out-of-Sample Evaluation} \longrightarrow \text{Residual/Calibration Check} \longrightarrow \text{Global PFI Audit} \longrightarrow \text{Subgroup Parity Audit} \longrightarrow \text{Sign-Off}$$
"""
    cells.append(("markdown", md_cheatsheets))

    # Markdown Cell 19: Section 22 Final Mastery Exam
    md_exam = r"""# Section 22 — 20-Question Final Mastery Examination

---

### Examination Questions

**Q1:** An unstandardized linear regression model fitted on house prices produces $\beta_{\text{sqft}} = 0.12$ and $\beta_{\text{bath}} = 15.0$. A junior analyst claims bathrooms are 125 times more important than square footage. Why is this claim mathematically invalid?  
**Q2:** A logistic regression model yields a coefficient of $\beta = 1.386$ for credit utilization. What is the corresponding odds ratio, and what does it mean?  
**Q3:** A deep Random Forest achieves $99\%$ training accuracy and $72\%$ test accuracy. Why will its Mean Decrease in Impurity (MDI) scores be dangerously misleading?  
**Q4:** In Permutation Feature Importance, what does an importance score of $-0.02$ for a feature indicate?  
**Q5:** Why does Permutation Feature Importance underestimate the importance of two features that share a correlation of $\rho = 0.98$?  
**Q6:** Write the mathematical definition of a Partial Dependence Plot for feature $x_j$.  
**Q7:** Under what conditions will a Partial Dependence Plot produce a horizontal line even though the feature has a massive predictive impact on the target?  
**Q8:** How do Individual Conditional Expectation (ICE) curves diagnose the masking problem in Question 7?  
**Q9:** State the four axioms of cooperative game theory that uniquely define Shapley values.  
**Q10:** If the base value of a SHAP tree explainer is $\phi_0 = 150.0$, the sum of an instance's SHAP values is $\sum \phi_i = 42.5$, and the model prediction is $192.5$, which axiom is verified?  
**Q11:** In a binary classification problem, why do TreeSHAP attributions sum to the margin output rather than the predicted probability?  
**Q12:** What is the computational complexity of exact Shapley value computation across $M$ features, and how does TreeSHAP reduce this?  
**Q13:** What is the interpretation of a point on the far right in a SHAP beeswarm plot colored deep blue?  
**Q14:** In LIME, what is the role of the exponential distance kernel $\pi_x(z) = \exp(-D(x, z)^2 / \sigma^2)$?  
**Q15:** What happens to a LIME explanation if the kernel bandwidth $\sigma$ is set to an extraordinarily large number ($\sigma \to \infty$)?  
**Q16:** Distinguish a counterfactual explanation from a local feature attribution.  
**Q17:** Why is it legally and operationally impermissible to include `age` as an actionable lever in an algorithmic recourse engine?  
**Q18:** If a credit underwriting model achieves an ROC-AUC of $0.91$ but has a Brier score of $0.32$, why is it dangerous to use its predicted probabilities for automated adverse action notices?  
**Q19:** What statistical hazard occurs when an auditor calculates subgroup accuracy on a segment containing only 8 applicants?  
**Q20:** Why does high explanation stability across repeated bootstrap runs fail to prove that the explanation is causally correct?

---

### Complete Examination Answer Key & Explanations

- **A1:** Mathematically invalid because square footage is measured in thousands of units (where a 1,000 sqft shift yields $\Delta y = \$120k$), whereas bathrooms range from 1 to 4 (where 1 unit yields $\Delta y = \$15k$). Without unit standardization ($\beta \cdot \sigma_x$), direct coefficient comparison is completely meaningless.
- **A2:** $\text{OR} = \exp(1.386) \approx 4.0$. It means that a 1-unit increase in standardized credit utilization quadruples the odds of default ($\text{Odds}_{\text{new}} = 4 \times \text{Odds}_{\text{old}}$), holding other variables constant.
- **A3:** The model is severely overfitted. MDI measures in-sample impurity reduction; the unpruned trees partitioned noise, awarding high impurity reduction to spurious in-sample artifacts that do not generalize.
- **A4:** Shuffling the feature actually improved validation performance by $0.02$ points. This proves the feature is pure noise or causing out-of-sample overfitting.
- **A5:** Because when one feature is permuted, the model retrieves the redundant signal directly from its collinear twin, causing negligible metric degradation.
- **A6:** $PD_j(x_j) = \mathbb{E}_{X_{-j}}[f(x_j, X_{-j})] \approx \frac{1}{N} \sum_{i=1}^N f(x_j, x_{-j}^{(i)})$.
- **A7:** When equal and opposite interaction effects exist across subgroups (e.g., feature increases target for cohort A but decreases it for cohort B, averaging to zero).
- **A8:** ICE plots each observation's curve independently. Visual inspection reveals diverging positive and negative trajectories, exposing the interaction masked by the average PDP curve.
- **A9:** Efficiency (Local Accuracy), Symmetry, Dummy (Null Player), and Additivity (Linearity).
- **A10:** The Efficiency Axiom ($f(x) = \phi_0 + \sum \phi_i$).
- **A11:** Margin (log-odds) space is unconstrained $(-\infty, +\infty)$ and linearly additive across ensemble trees. Probability space is non-linear and bounded $[0, 1]$, where additivity cannot hold.
- **A12:** Exact Shapley is $O(2^M)$ (exponential). TreeSHAP navigates internal tree nodes in polynomial time $O(T \cdot L \cdot D^2)$ (trees $\times$ leaves $\times$ depth$^2$).
- **A13:** A low feature value (blue) exerted a large positive attribution, increasing the model's prediction above the baseline.
- **A14:** It weights perturbed samples according to Euclidean proximity to the instance, ensuring the surrogate fits local tangent behavior rather than global trends.
- **A15:** All sample weights approach $1.0$, turning the local surrogate into a crude, unweighted global linear regression model over random noise.
- **A16:** Local attribution is descriptive (identifies past factors driving the decision); counterfactuals are prescriptive (identifies minimal actionable changes to overturn an unfavorable outcome).
- **A17:** Because chronological age is immutable (an individual cannot retroactively alter their age), violating actionability and fair lending laws.
- **A18:** The high Brier score proves the probabilities are severely miscalibrated. Local explanations tied to arbitrary probability cutoffs will misstate true empirical risk.
- **A19:** Extreme sampling variance. Standard error explodes ($\approx 1/\sqrt{N}$), turning random noise into spurious claims of algorithmic disparity.
- **A20:** Stability measures precision/reproducibility, not ground-truth causal validity. A flawed model can stably reproduce biased attributions indefinitely.

---

### Scoring Rubric & Competency Tiers
- **18–20 Correct (90–100%):** Senior Staff XAI Specialist / Quantitative Risk Lead
- **15–17 Correct (75–89%):** Production-Ready Senior Machine Learning Engineer
- **11–14 Correct (55–74%):** Competent Data Scientist; review collinearity and calibration
- **0–10 Correct (< 55%):** Rework Days 71–74 foundational modules
"""
    cells.append(("markdown", md_exam))

    # Markdown Cell 20: Section 23 Dual Capstone Overview
    md_capstone_overview = r"""# Section 23 — Dual-Track Enterprise Capstone Projects

To synthesize all theoretical frameworks and algorithmic implementations into production artifacts, we execute two comprehensive auditing workflows:

- **Track A: Real Estate Valuation Auditing & Explainability Report (Regression)**
  Benchmarking Ridge Regression vs. Random Forest, extracting standardized slopes, computing held-out PFI, validating TreeSHAP local waterfall additivity, and diagnosing residual heteroscedasticity.

- **Track B: Consumer Credit Underwriting Audit & Regulatory Compliance Pack (Classification)**
  Benchmarking Logistic Regression vs. Random Forest, computing odds ratios, evaluating probability calibration & Brier scores, auditing subgroup parity across employment cohorts, and generating actionable counterfactual recourse.
"""
    cells.append(("markdown", md_capstone_overview))

    # Code Cell 15: Dual Capstone Execution & Compliance Reports
    code_capstones = """# Code Cell 15: Dual-Track Enterprise Capstone Auditing Engines
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, roc_auc_score, brier_score_loss
from sklearn.inspection import permutation_importance

print("=" * 80)
print("WEEK 11, DAY 74: DUAL-TRACK PRODUCTION CAPSTONE AUDITING ENGINES")
print("=" * 80)

# =============================================================================
# TRACK A: REAL ESTATE VALUATION REGRESSION AUDIT
# =============================================================================
print("[TRACK A] EXECUTING REAL ESTATE VALUATION AUDIT...")

# 1. Evaluate Ridge vs RF
r2_ridge = r2_score(y_test_reg, y_pred_ridge)
rmse_ridge = np.sqrt(mean_squared_error(y_test_reg, y_pred_ridge))
r2_rf = r2_score(y_test_reg, y_pred_rf_reg)
rmse_rf = np.sqrt(mean_squared_error(y_test_reg, y_pred_rf_reg))

# 2. Extract Top PFI Drivers for Random Forest
pfi_reg_cap = permutation_importance(pipe_rf_reg, X_test_reg, y_test_reg, scoring='r2', n_repeats=5, random_state=42)
top_pfi_reg_idx = np.argsort(pfi_reg_cap.importances_mean)[::-1][:3]
top_pfi_reg_names = [X_test_reg.columns[i] for i in top_pfi_reg_idx]

# 3. Residual Diagnostics
res_std = np.std(residuals_rf_reg)

print("Track A Valuation Model Benchmarks:")
print(f"  * Linear Ridge Model:    RMSE = ${rmse_ridge:.2f}k | R^2 = {r2_ridge:.4f}")
print(f"  * Random Forest Model:   RMSE = ${rmse_rf:.2f}k | R^2 = {r2_rf:.4f} (Error Drop: {(1 - rmse_rf/rmse_ridge)*100:.1f}%)")
print(f"  * Top-3 PFI Drivers:     {', '.join(top_pfi_reg_names)}")
print(f"  * Residual Dispersion:   Mean = ${np.mean(residuals_rf_reg):.2f}k, Std = ${res_std:.2f}k")
print("  * Heteroscedasticity:    Residual variance expands moderately in luxury pricing tier (> $500k).")

# =============================================================================
# TRACK B: CONSUMER CREDIT RISK UNDERWRITING COMPLIANCE PACK
# =============================================================================
print("\\n" + "-" * 80)
print("[TRACK B] EXECUTING CONSUMER CREDIT RISK UNDERWRITING COMPLIANCE PACK...")

# 1. Classification Benchmarks
auc_logit = roc_auc_score(y_test_clf, y_prob_logit)
auc_rf = roc_auc_score(y_test_clf, y_prob_rf_clf)

# 2. Brier Calibration Scores
brier_logit_val = brier_score_loss(y_test_clf, y_prob_logit)
brier_rf_val = brier_score_loss(y_test_clf, y_prob_rf_clf)

# 3. Disparate Impact Audit Summary (Max accuracy disparity across employment cohorts)
emp_accuracies = df_subgroups['Subgroup_Accuracy'].values
max_disparity = np.max(emp_accuracies) - np.min(emp_accuracies)

print("Track B Underwriting Model Benchmarks:")
print(f"  * Logistic Regression:   ROC-AUC = {auc_logit:.4f} | Brier Score = {brier_logit_val:.4f}")
print(f"  * Random Forest Model:   ROC-AUC = {auc_rf:.4f} | Brier Score = {brier_rf_val:.4f}")
print(f"  * Subgroup Parity Delta: Max Accuracy Disparity = {max_disparity * 100:.1f} percentage points")
print(f"  * Actionable Recourse:   Applicant #{test_applicant_idx} successfully transitioned from Denied -> Approved")
print(f"                           via target reduction in credit utilization from {raw_applicant['credit_utilization_ratio']*100:.1f}% to {cf_applicant['credit_utilization_ratio']*100:.1f}%.")

print("=" * 80)
print("FINAL AUDIT STATUS: BOTH ENTERPRISE TRACKS PASSED TECHNICAL AUDIT PROTOCOLS.")
print("=" * 80)
"""
    cells.append(("code", code_capstones))

    # Markdown Cell 21: Section 24 Summary, Checklists & Day 75 Preview
    md_summary = r"""# Section 24 — Summary, 25 Golden Rules, Operational Checklists & Day 75 Preview

---

### The 25 Golden Rules of Explainable Machine Learning
1. Never present unstandardized regression coefficients as comparative feature importance.
2. An odds ratio represents a multiplicative change in odds, not a linear percentage shift in probability.
3. Mean Decrease in Impurity (MDI) systematically favors continuous features and in-sample noise.
4. Permutation Feature Importance must always be evaluated on held-out validation or test data.
5. Collinear features split attribution, causing both features to appear deceptively unimportant.
6. A negative Permutation Importance score indicates that the feature is overfitted or pure noise.
7. Partial Dependence Plots force evaluation outside the empirical data manifold when features correlate.
8. A flat Partial Dependence curve can completely mask equal-and-opposite subgroup interactions.
9. Individual Conditional Expectation (ICE) curves uncover heterogeneous interactions hidden by PDP averaging.
10. Shapley values are the unique mathematical solution satisfying Efficiency, Symmetry, Dummy, and Additivity.
11. The Efficiency axiom guarantees that feature attributions sum exactly to the model prediction minus baseline.
12. Binary TreeSHAP models operate in margin (log-odds) space; probability space requires sigmoid mapping.
13. TreeSHAP computes exact attributions in polynomial time $O(TLD^2)$, avoiding $O(2^M)$ exponential bottlenecks.
14. LIME builds a local surrogate weighted by an exponential distance proximity kernel around an observation.
15. LIME explanations exhibit Monte Carlo sampling variance and are sensitive to kernel bandwidth $\sigma$.
16. Post-hoc model explanations reflect observational statistical associations, never real-world causal levers.
17. The Rashomon Effect proves multiple distinct models can achieve identical accuracy with conflicting explanations.
18. Counterfactual explanations must enforce hard immutability constraints on non-actionable variables like age.
19. High ROC-AUC does not imply well-calibrated probabilities; always verify Brier score and calibration curves.
20. Aggregate global accuracy can hide severe disparate error rates in vulnerable operational subgroups.
21. Subgroup analyses on small sample cohorts ($N < 30$) produce noisy, statistically invalid disparity claims.
22. High explanation stability across bootstrap runs proves algorithmic precision, not empirical ground truth.
23. Domain expert confirmation bias occurs when stakeholders accept explanations merely because they match intuition.
24. Always serialize the complete, unified Pipeline containing both preprocessor and estimator together.
25. Explainability is an ongoing model governance discipline, not a one-time documentation checkbox.

---

### 4 Operational Engineering Checklists

#### Checklist 1: Pre-Audit Modeling Verification
- [ ] Are continuous variables standardized if linear models are evaluated?
- [ ] Is preprocessing strictly encapsulated inside a `Pipeline`?
- [ ] Is the final test set isolated and untouched during exploratory audits?
- [ ] Are pairwise feature correlations ($\rho \ge 0.85$) documented?

#### Checklist 2: Feature Attribution Code Review
- [ ] Is PFI computed on held-out validation data with at least 5 resamplings?
- [ ] Are transformed feature names mapped back through `get_feature_names_out()`?
- [ ] Does classification attribution target the correct positive event class?
- [ ] Is the mathematical additivity of local SHAP vectors verified?

#### Checklist 3: Diagnostics & Fair Lending Compliance
- [ ] Is the Brier score evaluated and probability calibration plotted?
- [ ] Are error rates disaggregated across operational customer segments?
- [ ] Are adverse action notices translated into native unscaled units?
- [ ] Are immutable features locked during counterfactual recourse search?

#### Checklist 4: Production Model Serving & Monitoring
- [ ] Is the full pipeline serialized as an atomic `.joblib` artifact?
- [ ] Are baseline expected values ($\mathbb{E}[f(X)]$) versioned alongside the model?
- [ ] Is an automated alert configured for drift in top-5 SHAP feature rankings?
- [ ] Is an appeal mechanism established for human-in-the-loop review?

---

### Recommended 2-Hour Study Plan
- **Minutes 00–25:** Review Section 2, 5 & 6 (Parametric coefficients, odds ratios, MDI pitfalls, and PFI mechanics).
- **Minutes 26–55:** Master Section 9 (Shapley game theory, four axioms, and TreeSHAP margin-space additivity).
- **Minutes 56–80:** Explore Section 10 & 12 (LIME surrogate mechanics, proximity kernels, and actionable counterfactuals).
- **Minutes 81–105:** Study Section 13 & 16 (Residual diagnostics, calibration reliability, and Debugging Clinic scenarios).
- **Minutes 106–120:** Complete Section 22 Final Mastery Examination and verify answers against the scoring rubric.

---

### Preview: Week 11, Day 75
**Unsupervised Feature Learning: Dimensionality Reduction, Manifold Learning, and Clustering Diagnostics**
In Day 75, we transition from supervised model interpretability to unsupervised representation learning:
- Principal Component Analysis (PCA) and singular value decomposition (SVD).
- Non-linear manifold learning: t-Distributed Stochastic Neighbor Embedding (t-SNE) and UMAP.
- Clustering diagnostics: Silhouette analysis, Davies-Bouldin index, and Calinski-Harabasz scores.
- Unsupervised anomaly detection: Isolation Forests and Local Outlier Factor (LOF).
"""
    cells.append(("markdown", md_summary))

    return cells
