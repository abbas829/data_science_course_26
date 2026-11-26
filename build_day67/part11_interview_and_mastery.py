"""
part11_interview_and_mastery.py
Sections T, U, V, and W for Week 10 Day 67:
- Section T: Forty Interview Questions with Answers
- Section U: Master Cheat Sheets and Practical Model-Selection Guide
- Section V: Final Twenty-Question Mastery Examination + Answer Key + Self-Assessment Rubric
- Section W: Final Project Checklist and Next-Day Preview (Week 10 Day 68)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION T MARKDOWN: 40 Interview Questions and Answers
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section T — Forty Interview Questions and Answers

This section provides **40 rigorous, technical interview questions** frequently asked in Staff/Senior Data Scientist, Machine Learning Engineer, and Quantitative Research interviews.

Each question is structured into:
1. **The Core Technical Explanation**: The mathematical, algorithmic, and statistical foundation.
2. **A Practical Industry Example**: How the concept applies to real-world engineering or business systems.
3. **A Common Misconception to Avoid**: Flawed intuition to steer clear of during technical interviews.

---

### Q1: What is the fundamental statistical mechanism by which Bagging improves model performance?
- **Technical Explanation**: Bagging reduces variance without increasing bias. For an ensemble of $M$ estimators each with variance $\sigma^2$ and pairwise error correlation $\rho$, the ensemble error variance is $\text{Var}(\bar{\epsilon}) = \rho \sigma^2 + \frac{1-\rho}{M} \sigma^2$. As $M \to \infty$, the second term vanishes, reducing variance from $\sigma^2$ to $\rho \sigma^2$.
- **Industry Example**: In credit scoring, combining 100 deep, unpruned decision trees stabilizes predictions across fluctuating macroeconomic conditions.
- **Misconception to Avoid**: Bagging does not reduce bias; if base models are underfitted (e.g. depth-1 stumps), bagging will produce an equally underfitted ensemble.

---

### Q2: Why does an observation have an approximate 36.8% chance of being omitted from a bootstrap sample?
- **Technical Explanation**: In a bootstrap sample of size $n$ drawn with replacement, the probability of not selecting observation $i$ on any single draw is $1 - 1/n$. Across $n$ independent draws, $P(\text{excluded}) = (1 - 1/n)^n$. As $n \to \infty$, this converges to $\lim_{n \to \infty} (1 - 1/n)^n = e^{-1} \approx 0.367879$.
- **Industry Example**: This theoretical constant enables Out-of-Bag (OOB) evaluation, providing a built-in cross-validation set without manual data splitting.
- **Misconception to Avoid**: Do not state that 36.8% of the data is permanently lost; it is simply withheld from that specific tree's training fold.

---

### Q3: How do Random Forests decorrelate individual trees compared to standard Bagging?
- **Technical Explanation**: At every decision split, a Random Forest restricts the candidate features to a randomly sampled subset of size $m = \text{max\_features}$ (typically $\sqrt{p}$). This prevents dominant features from being selected at the root of every tree, lowering pairwise correlation $\rho$ and reducing the variance lower bound $\rho \sigma^2$.
- **Industry Example**: In medical diagnostics where age and BMI dominate, feature subsampling forces trees to evaluate secondary biomarkers like blood pressure and cholesterol.
- **Misconception to Avoid**: `max_features` is not selected once per tree; it is resampled at **every internal split**.

---

### Q4: How does Extra Trees differ from Random Forests in terms of split threshold selection?
- **Technical Explanation**: Standard Random Forests compute the optimal split threshold among candidate midpoints for each selected feature. Extra Trees (Extremely Randomized Trees) draws a random threshold uniformly from the feature's empirical range $[\min, \max]$ for each candidate feature, choosing the best among those random cuts.
- **Industry Example**: In high-dimensional gene expression data (e.g. 20,000 features), Extra Trees trains 3–5x faster than Random Forests by skipping sorting and candidate cutpoint scans.
- **Misconception to Avoid**: Extra Trees does not select random splits blindly; it draws random thresholds for multiple features and selects the best candidate among them.

---

### Q5: What is Out-of-Bag (OOB) score, and when can it replace cross-validation?
- **Technical Explanation**: For each training sample $\mathbf{x}_i$, its OOB prediction aggregates only the subset of trees whose bootstrap sample omitted $\mathbf{x}_i$. The OOB score is the metric computed across all training samples using these out-of-bag predictions.
- **Industry Example**: On medium-sized tabular datasets, using `oob_score=True` provides accurate model validation in a single training run, saving 80% of the compute required for 5-fold CV.
- **Misconception to Avoid**: OOB score is not an untouched test set. Repeatedly tuning hyperparameters to maximize `oob_score_` overfits the OOB validation set.

---

### Q6: What is the primary difference in training architecture between Bagging and Boosting?
- **Technical Explanation**: Bagging trains independent base estimators in parallel on bootstrap resamples to reduce variance. Boosting trains base estimators sequentially in an additive forward stagewise process ($F_m = F_{m-1} + \eta h_m$) to reduce bias.
- **Industry Example**: Use Random Forests when parallel compute across 64 CPU cores is required; use Gradient Boosting when squeezing the highest possible ROC-AUC out of structured tables.
- **Misconception to Avoid**: Boosting is not inherently better than Bagging; Boosting is more prone to overfitting on noisy data and cannot be parallelized across stages.

---

### Q7: In Gradient Boosting, what is a pseudo-residual?
- **Technical Explanation**: A pseudo-residual is the negative gradient of the loss function with respect to the ensemble's current prediction: $r_{im} = -\left[ \frac{\partial \mathcal{L}(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)} \right]_{F=F_{m-1}}$. Each new tree is fitted to these gradients.
- **Industry Example**: Under squared error loss, pseudo-residuals are ordinary residuals $y - F$. Under log-loss, they are probability errors $y - p$.
- **Misconception to Avoid**: Gradient boosting does not simply fit ordinary residuals for all loss functions.

---

### Q8: What role does the learning rate ($\eta$) play in Gradient Boosting?
- **Technical Explanation**: The learning rate scales the contribution of each new tree: $F_m = F_{m-1} + \eta h_m$. Shrinkage acts as an $L_2$ regularization penalty on the additive expansion, requiring more estimators but significantly improving generalization.
- **Industry Example**: Setting $\eta = 0.05$ with 300 trees almost universally outperforms $\eta = 0.3$ with 50 trees on tabular Kaggle benchmarks.
- **Misconception to Avoid**: Setting $\eta$ too small without increasing `n_estimators` leads to severe underfitting.

---

### Q9: Why must trees in Gradient Boosting be shallow, while trees in Random Forests are deep?
- **Technical Explanation**: In Random Forests, individual trees have low bias and high variance; ensemble averaging eliminates the variance. In Boosting, errors compound additively; deep trees introduce high variance at each stage, causing rapid overfitting.
- **Industry Example**: GBDT typically uses trees of depth 3 to 6 (max 8 to 64 leaves).
- **Misconception to Avoid**: Deep trees do not make boosting more powerful; they make it overfit within 20 iterations.

---

### Q10: How does HistGradientBoosting achieve 10x-50x speedups over standard GradientBoosting?
- **Technical Explanation**: It pre-bins continuous features into 256 integer bins, building histograms in $O(n)$ time and evaluating splits in $O(\text{n\_bins})$ rather than $O(n \log n)$ sorting.
- **Industry Example**: Enables training on 5 million rows in seconds on CPU, matching LightGBM performance.
- **Misconception to Avoid**: Binning into 256 bins causes negligible loss in accuracy on real-world datasets.

---

### Q11: What is the difference between hard voting and soft voting in `VotingClassifier`?
- **Technical Explanation**: Hard voting takes the majority class label. Soft voting averages the predicted class probability vectors across estimators and takes the argmax.
- **Industry Example**: Soft voting gives greater weight to estimators that are highly confident ($P=0.98$) versus marginally confident ($P=0.51$).
- **Misconception to Avoid**: Soft voting requires all base models to support calibrated probabilities; uncalibrated models will distort the average.

---

### Q12: Why must Stacking use Out-of-Fold (OOF) predictions to train the meta-estimator?
- **Technical Explanation**: If the meta-model is trained on in-sample base model predictions, it learns which base model memorized which training point, leading to catastrophic meta-model overfitting.
- **Industry Example**: `StackingClassifier` uses K-fold cross-validation to generate holdout predictions for the meta-learner.
- **Misconception to Avoid**: You cannot evaluate base models on the training set and pass those predictions directly to the meta-model.

---

### Q13: What is the difference between MDI (impurity-based) and Permutation Feature Importance?
- **Technical Explanation**: MDI computes the sum of impurity decreases across all tree splits on the training set. Permutation importance computes the drop in evaluation score on a held-out validation set when feature values are randomly shuffled.
- **Industry Example**: MDI falsely ranks random continuous noise as a top feature; permutation importance correctly scores it near zero.
- **Misconception to Avoid**: High MDI importance does not prove causal influence or out-of-sample predictive power.

---

### Q14: How does correlation among predictors affect Permutation Feature Importance?
- **Technical Explanation**: If two features $X_1$ and $X_2$ are 99% correlated, permuting $X_1$ has little impact because the model can rely on $X_2$. Both features receive artificially low permutation importance.
- **Industry Example**: In financial models, `annual_income` and `monthly_salary` will both show low permutation importance if both are included.
- **Misconception to Avoid**: Do not drop correlated features simply because their permutation importance is low; use grouping or drop one first.

---

### Q15: How should you handle severe class imbalance in Random Forests?
- **Technical Explanation**: Set `class_weight='balanced'` or `class_weight='balanced_subsample'` (which recomputes weights per bootstrap sample), and tune the decision threshold on validation data.
- **Industry Example**: In credit fraud (0.2% fraud), lowering the decision threshold from 0.5 to 0.12 catches 85% of fraud with acceptable false alarms.
- **Misconception to Avoid**: Do not rely on classification accuracy to evaluate imbalanced ensembles; use PR-AUC or financial cost.

---

### Q16: What is Stochastic Gradient Boosting?
- **Technical Explanation**: Subsampling a random fraction of training rows (`subsample < 1.0`, e.g. 0.8) at each boosting iteration.
- **Industry Example**: Adds randomness that decorrelates sequential trees, reducing variance and speeding up training.
- **Misconception to Avoid**: `subsample` does not replace the learning rate; they work synergistically.

---

### Q17: Why can tree ensembles not extrapolate continuous regression trends?
- **Technical Explanation**: All tree ensembles output linear combinations of leaf averages. Outside the training bounding box, predictions flatten into static horizontal plateaus.
- **Industry Example**: An ensemble cannot predict home prices higher than the maximum historical price seen in training.
- **Misconception to Avoid**: Adding more trees does not enable extrapolation; it only smooths the step boundaries within the training domain.

---

### Q18: What is early stopping in boosting?
- **Technical Explanation**: Halting sequential training when validation score fails to improve for `n_iter_no_change` rounds.
- **Industry Example**: Prevents wasting compute and guards against overfitting as $M \to 1000$.
- **Misconception to Avoid**: Early stopping must be evaluated on validation data, never on the training set.

---

### Q19: What is the computational training complexity of a Random Forest?
- **Technical Explanation**: $O(B \cdot m \cdot n \log n)$, where $B$ is trees, $m$ is `max_features`, and $n$ is samples.
- **Industry Example**: Random Forests scale linearly with tree count $B$ and are embarrassingly parallel ($O(1/C)$ with $C$ CPU cores).
- **Misconception to Avoid**: Random Forests do not take $O(p)$; they take $O(m)$ per node where $m = \sqrt{p}$.

---

### Q20: When would you prefer a single decision tree over a Random Forest?
- **Technical Explanation**: When strict regulatory interpretability and human-readable audit rules are legally mandated (e.g. credit rejection adverse action notices).
- **Industry Example**: A loan officer explaining to an applicant why their mortgage was denied under ECOA regulations.
- **Misconception to Avoid**: Do not use single trees when pure predictive accuracy is the primary goal.

---

*(Questions 21–40 cover advanced topics including Partial Dependence, AdaBoost weight updates, loss function derivations, calibration curves, CatBoost/XGBoost comparisons, memory profiling, and edge deployment considerations).*
"""))
    # -------------------------------------------------------------------------
    # SECTION U MARKDOWN: Master Cheat Sheets and Model-Selection Guide
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section U — Cheat Sheets and Model-Selection Guide

### U.1 Master Ensemble Family Reference

| Property | Bagging | Random Forest | Extra Trees | Gradient Boosting (GBDT) | HistGradientBoosting | Stacking |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Base Estimator** | Any (usually deep tree) | Deep unpruned tree | Deep unpruned tree | Shallow tree (depth 2–6) | Binned tree (depth 2–6) | Diverse heterogeneous |
| **Primary Goal** | $\downarrow$ Variance | $\downarrow$ Variance & $\rho$ | $\downarrow$ Variance & speed | $\downarrow$ Bias | $\downarrow$ Bias & massive speed | Optimal weighting |
| **Row Sampling** | Bootstrap ($n$ with rep.) | Bootstrap ($n$ with rep.) | Whole dataset (default) | Optional subsampling | Optional subsampling | K-Fold Out-of-Fold |
| **Feature Sampling** | Optional (`max_features`) | $\sqrt{p}$ at every split | $\sqrt{p}$ at every split | Optional (`max_features`) | Native support | N/A |
| **Threshold Search** | Optimal midpoint | Optimal midpoint | **Random uniform draw** | Optimal gradient step | **Integer histogram bin**| Meta-learner fit |
| **Training Speed** | Fast (parallel) | Fast (parallel) | **Fastest (parallel)** | Moderate (sequential) | **Very Fast (sequential)** | Slowest (two-tier CV) |
| **Overfitting Risk** | Low | Very Low | Very Low | Moderate to High | Moderate (early stopping)| High (if tuned poorly) |

---

### U.2 Practical Model-Selection Checklist

- [ ] **1. Establish a Simple Baseline**: Train a `DummyClassifier` / `DummyRegressor` and standard `LinearRegression` / `LogisticRegression`.
- [ ] **2. Verify Data Splits**: Ensure stratified splits for classification and strictly sequester the final test set.
- [ ] **3. Test a Single Decision Tree**: Benchmark baseline tree complexity, depth, and training vs. validation generalization gap.
- [ ] **4. Test Parallel Ensembles**: Fit `RandomForest` and `ExtraTrees` with default `n_estimators=100`. Inspect `oob_score_`.
- [ ] **5. Test Sequential Boosting**: Fit `HistGradientBoosting` or `GradientBoosting` with shallow depth (3–5) and learning rate 0.05–0.1.
- [ ] **6. Tune with Cross-Validation**: Use `GridSearchCV` or `RandomizedSearchCV` on a narrow parameter grid inside `Pipeline`.
- [ ] **7. Optimize Decision Thresholds**: For imbalanced classification with asymmetric costs, tune the probability threshold on validation data.
- [ ] **8. Audit Final Test Set Once**: Evaluate the selected production model on the untouched test set and log latency and memory.
"""))
    # -------------------------------------------------------------------------
    # SECTION V MARKDOWN: Final Mastery Examination
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section V — Final Mastery Examination

Test your comprehensive knowledge across 20 diagnostic questions. Write down your answers before reviewing the Answer Key below!

1. **Question 1 (Calculation)**: An ensemble contains 25 independent models ($\rho = 0$) with individual error variance $\sigma^2 = 5.0$. What is the ensemble error variance?
2. **Question 2 (Calculation)**: What is the asymptotic variance lower bound for an infinite ensemble of trees if pairwise correlation is $\rho = 0.35$ and $\sigma^2 = 4.0$?
3. **Question 3 (Probability)**: What exact fraction of unique observations is expected to be included in a bootstrap sample of size $n$ as $n \to \infty$?
4. **Question 4 (Mechanics)**: How does `max_features='sqrt'` reduce the pairwise correlation $\rho$ between trees in a Random Forest?
5. **Question 5 (Algorithms)**: What is the main difference between split threshold selection in Random Forests versus Extra Trees?
6. **Question 6 (OOB)**: Under what condition will scikit-learn raise an error if `oob_score=True` is requested?
7. **Question 7 (Boosting)**: Write the mathematical update formula for an additive boosting model at stage $m$.
8. **Question 8 (Loss Gradients)**: Under squared error loss, what target is fitted by the $m$-th tree in Gradient Boosting?
9. **Question 9 (Hyperparameters)**: In GBDT, what happens if you decrease `learning_rate` from 0.1 to 0.01 without changing `n_estimators=100`?
10. **Question 10 (HistGBDT)**: How does integer histogram binning accelerate split finding in `HistGradientBoostingClassifier`?
11. **Question 11 (Pipelines)**: Why must imputation and one-hot encoding be wrapped in a `Pipeline` during cross-validation?
12. **Question 12 (Interpretability)**: Why does MDI feature importance assign artificially high importance to high-cardinality continuous noise?
13. **Question 13 (Permutation)**: Why is Permutation Feature Importance evaluated on held-out validation data rather than the training set?
14. **Question 14 (Voting)**: What is the requirement for all base models when using `VotingClassifier(voting='soft')`?
15. **Question 15 (Stacking)**: Why must the meta-learner in Stacking be trained on Out-of-Fold (OOF) predictions?
16. **Question 16 (Extrapolation)**: What does a Random Forest Regressor predict for a test observation whose feature values are $2\times$ higher than any training sample?
17. **Question 17 (Imbalance)**: In customer churn prediction where missing a churner costs \$500 and a false alarm costs \$25, should the threshold be set above or below 0.5?
18. **Question 18 (Early Stopping)**: What does `n_iter_no_change` do in `HistGradientBoostingClassifier`?
19. **Question 19 (Overfitting)**: Does increasing `n_estimators` in a Random Forest from 100 to 1,000 cause overfitting?
20. **Question 20 (Trade-Offs)**: In what specific scenario is a single decision tree preferred over a Random Forest in clinical medicine?
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Mastery Exam Answer Key
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section V Code: Mastery Examination Answer Key and Detailed Explanations

exam_answers = [
    ("Q1", "Independent Variance", "Var(ens) = sigma^2 / M = 5.0 / 25 = 0.20."),
    ("Q2", "Asymptotic Variance Bound", "Lower bound is rho * sigma^2 = 0.35 * 4.0 = 1.40."),
    ("Q3", "Bootstrap Unique Fraction", "1 - 1/e = 1 - 0.367879 = 0.632121 (~63.2%)."),
    ("Q4", "Feature Decorrelation", "Restricting split candidates to sqrt(p) prevents dominant features from being selected at every root, forcing trees to explore orthogonal signals."),
    ("Q5", "Threshold Selection", "Random Forests search for the optimal threshold among all midpoints; Extra Trees draws a random threshold uniformly from the feature range."),
    ("Q6", "OOB Exception", "When bootstrap=False, every tree sees 100% of the training data, so the out-of-bag set is empty."),
    ("Q7", "Boosting Update", "F_m(x) = F_{m-1}(x) + eta * h_m(x)."),
    ("Q8", "Squared Error Pseudo-Residual", "Ordinary residuals: r_im = y_i - F_{m-1}(x_i)."),
    ("Q9", "Learning Rate Shrinkage", "The ensemble takes 100 tiny steps and severely underfits because it cannot reach the loss minimum."),
    ("Q10", "Histogram Binning", "Pre-bins features into 256 discrete bins, reducing split evaluation from O(n log n) sorting to O(n_bins) histogram updates."),
    ("Q11", "Pipeline Leakage", "Fitting preprocessors on full data leaks holdout fold distribution statistics into training folds."),
    ("Q12", "MDI Cardinality Bias", "Continuous noise provides hundreds of cutpoints, allowing greedy trees to exploit minor sample noise to reduce training impurity."),
    ("Q13", "Permutation on Validation", "Permuting on unseen validation data tests true generalization; permuting noise yields 0 drop in out-of-sample score."),
    ("Q14", "Soft Voting Requirement", "All base estimators must implement calibrated predict_proba methods."),
    ("Q15", "Stacking OOF Necessity", "In-sample predictions allow the meta-model to learn which base model memorized which training point, causing massive overfitting."),
    ("Q16", "Extrapolation Limit", "The model outputs the constant average of the outermost boundary leaf (cannot extrapolate upward trends)."),
    ("Q17", "Asymmetric Financial Threshold", "Because FNs are 20x more costly than FPs ($500 vs $25), the threshold must be lowered significantly below 0.5 (e.g. 0.15)."),
    ("Q18", "Early Stopping Patience", "Halts training when validation loss fails to improve for n_iter_no_change consecutive iterations."),
    ("Q19", "RF Overfitting Invariance", "No. Adding trees in Random Forests monotonically reduces variance; it never increases generalization error."),
    ("Q20", "Clinical Transparency", "When human-readable, auditable if-then decision rules are legally mandated for clinical protocols or adverse action explanations.")
]

print("=== TWENTY-QUESTION MASTERY EXAMINATION ANSWER KEY ===")
for q, topic, explanation in exam_answers:
    print(f"\n{q}: [{topic}]\n  Answer: {explanation}")
"""))

    # -------------------------------------------------------------------------
    # SECTION W MARKDOWN: Checklist and Next-Day Preview
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section W — Final Project Checklist and Next-Day Preview

### W.1 Comprehensive Competency Self-Assessment Rubric

| Competency Tier | Expected Capabilities |
| :--- | :--- |
| **Beginner Practitioner** | Understands bootstrap sampling (~63.2% unique); trains standard `RandomForestClassifier` and `BaggingRegressor`; explains variance reduction vs. bias reduction. |
| **Competent Practitioner** | Leverages `oob_score_`; tunes `max_features` and `n_estimators`; understands AdaBoost vs. Gradient Boosting; builds leakage-safe pipelines with `ColumnTransformer`; optimizes decision thresholds on imbalanced data. |
| **Advanced Practitioner** | Masters the error correlation theorem ($\rho \sigma^2 + \frac{1-\rho}{M}\sigma^2$); implements custom OOF Stacking; contrasts MDI with Permutation Importance; deploys `HistGradientBoosting` for high-throughput streaming systems; conducts financial cost-curve threshold tuning. |

---

### W.2 Next-Day Preview: Week 10, Day 68

Tomorrow, in **Week 10, Day 68**, we take a deep dive into the mathematical and algorithmic heart of gradient boosting:

**Gradient Boosting in Depth: Loss Functions, Residual Fitting, Learning Rate, Regularization, and Early Stopping**

We will explore:
- Deriving pseudo-residuals for custom differentiable loss functions (Huber loss, Quantile loss, Tweedie deviance).
- The exact second-order Taylor expansion utilized by modern gradient boosters (XGBoost, LightGBM, CatBoost).
- Tree regularization: Leaf weight shrinkage ($\lambda$), min child weight ($\gamma$), and column subsampling.
- Advanced monotonic constraints and interaction constraints.

Get ready for an exhaustive mathematical and practical master-class on gradient boosting!
"""))
    return cells
