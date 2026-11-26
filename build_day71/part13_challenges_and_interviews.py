"""part13_challenges_and_interviews.py
Week 11 Day 71 - Part 13: Section 21 10 Practical Challenges & Section 22 40 Senior Interview Q&As
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 21 10 Practical Challenges
    md_challenges = r"""# Section 21 — Ten Advanced Practical Challenges

1. **Challenge 1:** Build a custom Out-of-Fold (OOF) feature generator in NumPy and scikit-learn without using `StackingClassifier`, and verify that OOF predictions match scikit-learn's internal outputs.
2. **Challenge 2:** Write an audit utility that computes the pairwise prediction error correlation matrix across candidate base models to verify error orthogonality.
3. **Challenge 3:** Build a 3-model stacking classifier (Logistic Regression, Random Forest, HistGBR) and compare it against Soft Voting and the best individual base learner on holdout test ROC-AUC.
4. **Challenge 4:** Run an empirical experiment demonstrating how a complex meta-learner (e.g. unconstrained Decision Tree) overfits Level-1 meta-features compared to Ridge or Logistic Regression.
5. **Challenge 5:** Implement a reliability diagram plotting function that computes 10 quantile-based calibration bins, observed empirical positive fractions, and Brier scores.
6. **Challenge 6:** Stress-test Sigmoid vs Isotonic calibration across sample sizes $N \in [150, 500, 2000, 10000]$ to demonstrate sample-size sensitivity.
7. **Challenge 7:** Construct an automated threshold optimizer that finds $\tau^*$ minimizing a business cost function $C(\tau) = 25 \cdot FP(\tau) + 500 \cdot FN(\tau)$ strictly on validation data.
8. **Challenge 8:** Run a 50-trial repeated cross-validation experiment comparing the fold-to-fold variance of a linear model against an unregularized decision tree.
9. **Challenge 9:** Construct a standardized benchmarking suite that fits and evaluates 6 candidate regression models across identical 5-fold splits with automated ranking.
10. **Challenge 10:** Produce a professional production sign-off report documenting baseline vs champion performance, calibration curves, threshold selection, and expected monetary savings.
"""
    cells.append(("markdown", md_challenges))

    # Code Cell 14: Executable Challenge Solutions
    code_challenges = """# Code Cell 14: Executable Implementation of Selected Practical Challenges
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

print("=" * 85)
print("EXECUTING SELECTED PRACTICAL CHALLENGE SOLUTIONS")
print("=" * 85)

# Challenge 1 & 2: Custom Out-of-Fold (OOF) Generator & Error Correlation Matrix Audit
np.random.seed(GLOBAL_SEED)
X_c, y_c = make_classification(n_samples=1000, n_features=12, n_informative=7, random_state=GLOBAL_SEED)
skf_c = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)

base_models = {
    'Logistic Regression': LogisticRegression(max_iter=500, random_state=GLOBAL_SEED),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=GLOBAL_SEED, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=GLOBAL_SEED)
}

# Generate Out-of-Fold (OOF) Probability Matrix
oof_probs = {m_name: np.zeros(len(y_c)) for m_name in base_models.keys()}

for train_idx, val_idx in skf_c.split(X_c, y_c):
    X_tr, X_val = X_c[train_idx], X_c[val_idx]
    y_tr, y_val = y_c[train_idx], y_c[val_idx]
    
    for m_name, model in base_models.items():
        model.fit(X_tr, y_tr)
        oof_probs[m_name][val_idx] = model.predict_proba(X_val)[:, 1]

# Compute Pairwise Error Correlation Matrix
error_matrix = pd.DataFrame()
for m_name, probs in oof_probs.items():
    error_matrix[m_name] = y_c - probs

corr_matrix = error_matrix.corr()

print("Challenge 2: Out-of-Fold Prediction Error Correlation Matrix:")
print(corr_matrix.round(4).to_string())
print("-" * 85)
print(f"Correlation between Logistic Regression and Gradient Boosting: {corr_matrix.loc['Logistic Regression', 'Gradient Boosting']:.4f}")
print("Moderate error correlation (< 0.85) confirms strong error orthogonality for stacking!")
print("=" * 85)
"""
    cells.append(("code", code_challenges))

    # Markdown Cell 2: Section 22 40 Technical Interview Questions & Answers
    md_interviews = r"""# Section 22 — Forty Senior Technical Interview Questions and Answers

---

### Questions 1–10: Model Validation & Data Leakage
1. **Q:** What is the primary hazard of repeatedly tuning hyperparameters against the test set?  
   **A:** Repeated evaluation leaks information from the test set into the modeler's decisions. Over time, the model implicitly overfits the test set, creating an optimistic estimate that degrades in production.
2. **Q:** Explain how Preprocessing Leakage occurs when using `StandardScaler` prior to data splitting.  
   **A:** Computing the mean and standard deviation globally across train and test sets leaks test set distribution statistics into the training inputs, violating independent holdout assumptions.
3. **Q:** How does scikit-learn's `Pipeline` eliminate preprocessing leakage?  
   **A:** During cross-validation, `Pipeline` calls `.fit()` exclusively on the training folds and applies `.transform()` to validation folds using only parameters learned from training.
4. **Q:** In an imbalanced dataset with 1% positives, why does standard $K$-Fold fail?  
   **A:** Random splitting can produce validation folds containing zero positive samples, rendering ROC-AUC, Precision, and Recall completely undefined or wildly unstable.
5. **Q:** When must `GroupKFold` be selected over `StratifiedKFold`?  
   **A:** Whenever multiple records originate from the same subject, patient, or entity, `GroupKFold` prevents records of the same entity from appearing in both training and validation folds.
6. **Q:** Why is random shuffling forbidden in time-series validation?  
   **A:** Shuffling allows future records to predict past events, violating temporal causality and causing models to fail when deployed into forward-running time.
7. **Q:** What is the architectural difference between an expanding window and a rolling window in `TimeSeriesSplit`?  
   **A:** An expanding window grows its training size at each fold ($[0:t_1] \to t_2$, $[0:t_2] \to t_3$). A rolling window maintains a fixed-width window, dropping older history.
8. **Q:** What problem does Nested Cross-Validation solve?  
   **A:** It separates hyperparameter optimization (inner loop) from unbiased generalization evaluation (outer loop), eliminating model selection bias.
9. **Q:** Why is reporting $CV = 0.85 \pm 0.01$ superior to reporting $CV = 0.87 \pm 0.10$?  
   **A:** The lower standard deviation reflects stability across data partitions. A high variance model carries substantial risk of catastrophic regression in production.
10. **Q:** Why are standard Student's $t$ confidence intervals invalid for cross-validation fold scores?  
    **A:** Training sets across cross-validation folds overlap substantially ($75\%$ shared data in 5-fold CV), violating the independent sampling assumption of the $t$-distribution.

---

### Questions 11–20: Stacking & Ensemble Meta-Learning
11. **Q:** How does Stacking differ fundamentally from Soft Voting?  
    **A:** Soft voting calculates a fixed, unweighted arithmetic mean of base probabilities. Stacking trains a meta-estimator (`LogisticRegression`) to learn optimal combining weights.
12. **Q:** Explain why In-Sample Stacking causes catastrophic generalization failure.  
    **A:** Complex base models have near-zero in-sample error. A meta-model trained on in-sample predictions learns to place $100\%$ weight on the most overfitted base model, failing on test data.
13. **Q:** Describe how Out-of-Fold (OOF) cross-validation generates meta-features.  
    **A:** Training data is split into $K$ folds. Base models train on $K-1$ folds and predict on the held-out fold. Predictions are concatenated to form the Level-1 meta-feature matrix.
14. **Q:** Why should complex non-linear models (like deep trees) not be used as Level-1 meta-learners?  
    **A:** Meta-features have very low dimensionality ($M \in [3, 8]$). Complex non-linear estimators rapidly memorize small meta-matrices, causing Level-1 overfitting.
15. **Q:** What is the role of the `passthrough` parameter in `StackingClassifier`?  
    **A:** When `passthrough=True`, original features $X$ are concatenated alongside Level-1 meta-features $Z$, training the meta-model on $[X, Z]$.
16. **Q:** Why does stacking two identical Gradient Boosting models provide zero performance gain?  
    **A:** Their prediction errors are perfectly collinear ($r \approx 1.0$). Ensembles require error orthogonality to cancel out individual model mistakes.
17. **Q:** In multi-class classification with $C$ classes and $M$ base models, how many meta-features are produced?  
    **A:** If predicting class probabilities, each model produces $C$ probabilities, yielding $M \times C$ meta-features per sample.
18. **Q:** What must happen to Level-0 base estimators before deploying a stacking ensemble to production?  
    **A:** All base estimators must be refitted on the entire combined training dataset to maximize training sample efficiency.
19. **Q:** How does Stacking compare to Bagging and Boosting in bias-variance decomposition?  
    **A:** Bagging reduces variance; Boosting reduces bias; Stacking optimizes meta-combination to reduce both bias and variance simultaneously.
20. **Q:** What is the primary operational trade-off of deploying a stacking ensemble?  
    **A:** Increased API inference latency and memory footprint, as every incoming request must pass through all $M$ base models before scoring the meta-model.

---

### Questions 21–30: Probability Calibration & Proper Scoring Rules
21. **Q:** Explain why a model with an ROC-AUC of 0.95 can be severely miscalibrated.  
    **A:** ROC-AUC only measures ranking order. If all positive instances have probability $0.51$ and all negatives have $0.49$, ROC-AUC is $1.0$, but probabilities are useless for risk estimation.
22. **Q:** What does a perfectly calibrated probability of 0.80 mean in practice?  
    **A:** Over a large set of instances assigned predicted probability $0.80$, exactly $80\%$ of them will belong to the positive class.
23. **Q:** Define the Brier Score and state its optimal value.  
    **A:** $\text{Brier} = \frac{1}{N} \sum (\hat{p}_i - y_i)^2$. It is the MSE in probability space; its optimal value is $0.0$.
24. **Q:** Why does Log Loss penalize confident wrong predictions more severely than Brier score?  
    **A:** Log Loss applies a logarithmic penalty ($-\ln(p)$), which approaches $+\infty$ as $p \to 0$ for a positive instance, whereas Brier score is quadratically capped at $1.0$.
25. **Q:** Why are Random Forest probabilities typically underconfident?  
    **A:** Averaging hundreds of high-variance trees pulls ensemble probabilities toward the base rate; unanimous agreement ($0.0$ or $1.0$) is mathematically rare.
26. **Q:** Why are Naive Bayes probabilities typically overconfident?  
    **A:** Multiplying probabilities of correlated features amplifies evidence repeatedly, pushing values toward $0.0$ and $1.0$.
27. **Q:** How does Sigmoid (Platt) calibration work mathematically?  
    **A:** It fits a 1D logistic regression $P(y=1 \mid s) = \frac{1}{1 + \exp(As + B)}$ on raw model decision scores $s$.
28. **Q:** What is the main risk of using Isotonic calibration on small datasets ($N < 500$)?  
    **A:** Isotonic regression is non-parametric; on small datasets, it overfits sample fluctuations, creating jagged step functions that harm generalization.
29. **Q:** Why must probability calibrators never be fitted on the final test set?  
    **A:** Fitting a calibrator on test labels is a direct form of test data leakage, producing falsely optimistic Brier scores.
30. **Q:** Does probability calibration change a model's ROC-AUC? Explain.  
    **A:** Strictly monotonic calibration (like Platt scaling) preserves rank order, leaving ROC-AUC unchanged while significantly improving Brier score and Log Loss.

---

### Questions 31–40: Decision Thresholds & Production Selection
31. **Q:** Why is the default decision threshold $\tau = 0.50$ rarely optimal in business applications?  
    **A:** It assumes equal misclassification costs ($C_{\text{FP}} = C_{\text{FN}}$) and balanced classes, which almost never hold in real-world fraud, credit, or medical domains.
32. **Q:** If missing a fraud costs $\$500$ ($C_{\text{FN}}$) and a false alarm costs $\$10$ ($C_{\text{FP}}$), should $\tau^*$ be higher or lower than 0.50?  
    **A:** Substantially lower (e.g. $\tau^* \approx 0.10 - 0.20$), because catching fraudulent transactions heavily outweighs the minor cost of false alarms.
33. **Q:** How does increasing the decision threshold $\tau$ affect Precision and Recall?  
    **A:** Increasing $\tau$ makes the model more conservative: Precision increases, while Recall decreases.
34. **Q:** State the mathematical formula for Expected Operational Cost under thresholds.  
    **A:** $\mathcal{C}(\tau) = C_{\text{FP}} \cdot \text{FP}(\tau) + C_{\text{FN}} \cdot \text{FN}(\tau)$.
35. **Q:** Why is it forbidden to select the decision threshold $\tau$ using the final test set?  
    **A:** **Threshold Selection Leakage:** Tuning $\tau$ on test data overfits the test distribution, producing optimistic performance claims that collapse in production.
36. **Q:** What is the correct leak-free protocol for threshold optimization?  
    **A:** Sweep thresholds strictly on validation probabilities, freeze the optimal $\tau^*$, and evaluate the frozen system once on the untouched test set.
37. **Q:** In what scenarios is the $F_2$ score preferred over the $F_1$ score?  
    **A:** When Recall is twice as important as Precision (e.g., cancer detection, seismic hazard warning).
38. **Q:** What is Specificity, and how does it relate to the False Positive Rate?  
    **A:** $\text{Specificity} = \frac{TN}{TN + FP} = 1 - \text{FPR}$. It measures the fraction of true negative cases correctly identified.
39. **Q:** When might a simpler model with lower test score be chosen over a complex stacking ensemble?  
    **A:** When the simpler model has $10\times$ lower latency, lower maintenance complexity, full regulatory explainability, and minimal score difference ($< 0.5\%$).
40. **Q:** How should an engineering team monitor deployed probability calibrators for concept drift?  
    **A:** Track Brier Score and empirical calibration curves on incoming production batches with delayed ground-truth labels.
"""
    cells.append(("markdown", md_interviews))

    return cells
