"""part12_exercises_and_solutions.py
Week 11 Day 71 - Part 12: Section 20 Fifty Hands-On Exercises & Separate Solutions Section
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 20 50 Exercises
    md_exercises = r"""# Section 20 — Fifty Hands-On Exercises

This section presents 50 comprehensive exercises organized into five thematic domains. Complete solutions are provided in the separate solutions section immediately following the exercises.

---

### Group A: Validation and Leakage (Exercises 1–10)
1. **The Test Peeking Paradox:** Explain why evaluating 50 model iterations against the same test set invalidates its status as an unbiased holdout.
2. **Preprocessing Leakage Mechanics:** If an imputer computes the training median as 45.0, but computing it globally across train+test yields 52.0, explain what information has leaked.
3. **Pipeline Protection:** Explain how `Pipeline(steps=[('scaler', StandardScaler()), ('model', Ridge())])` prevents preprocessing leakage during 5-fold cross-validation.
4. **K-Fold vs Stratified K-Fold:** A dataset has 1,000 samples with 50 positive instances (5% prevalence). In 5-fold cross-validation, what is the exact positive count per fold under Stratified K-Fold vs random K-Fold?
5. **Group Leakage in Medical Imaging:** An image dataset contains 5 X-rays per patient. Explain why random splitting yields falsely optimistic diagnostic performance.
6. **Temporal Leakage in Financial Data:** Explain what happens if an analyst uses `train_test_split(shuffle=True)` on daily stock return records.
7. **TimeSeriesSplit Expansion:** Describe the structural difference between an expanding window and a rolling window in `TimeSeriesSplit`.
8. **Nested Cross-Validation Purpose:** State the distinct objectives of the inner loop versus the outer loop in nested cross-validation.
9. **Fold Score Variance:** Explain why reporting $CV = 0.88 \pm 0.08$ represents higher deployment risk than $CV = 0.86 \pm 0.01$.
10. **Reproducibility Guarantee:** List three separate configuration settings required to ensure 100% reproducible cross-validation results in scikit-learn.

---

### Group B: Benchmarking and Stacking (Exercises 11–20)
11. **Baseline Model Requirement:** Why must every classification benchmark include a `DummyClassifier`?
12. **Model Diversity Principle:** Why does stacking a Random Forest with an Extra Trees model usually provide less gain than stacking a Random Forest with Logistic Regression?
13. **In-Sample Stacking Catastrophe:** Explain why training a stacking meta-model on in-sample base model predictions causes generalization failure.
14. **Out-of-Fold Generation Protocol:** In 5-fold stacking, describe how the Level-1 meta-feature for training sample $i$ is generated.
15. **Soft Voting vs Stacking:** What is the fundamental mathematical difference between `VotingClassifier(voting='soft')` and `StackingClassifier`?
16. **Meta-Learner Complexity Risk:** Why should deep decision trees or complex neural networks rarely be used as Level-1 meta-learners?
17. **The `passthrough` Parameter:** Explain the effect of setting `passthrough=True` in `StackingClassifier`.
18. **Multi-Class Stacking Dimensionality:** If a 3-class classification problem uses 4 base models, how many meta-features are generated for each sample?
19. **Refitting Base Estimators:** After the stacking meta-model is trained on out-of-fold features, what must happen to the base estimators before deploying the pipeline?
20. **Error Correlation Check:** How can an engineer verify whether two base models make correlated errors?

---

### Group C: Probability Calibration (Exercises 21–30)
21. **Calibration Definition:** State the formal mathematical condition for a perfectly calibrated probabilistic classifier.
22. **Ranking vs Calibration:** Explain why a model with an ROC-AUC of 0.96 can have a terrible Brier score.
23. **Reliability Diagram Structure:** Describe what is plotted on the x-axis and y-axis of a calibration curve.
24. **Brier Score Calculation:** Calculate the Brier score for two samples: Sample 1 ($y_1=1, \hat{p}_1=0.8$), Sample 2 ($y_2=0, \hat{p}_2=0.2$).
25. **Log Loss Sensitivity:** Explain why predicting $\hat{p} = 0.999$ on a negative sample ($y=0$) incurs a catastrophic Log Loss penalty.
26. **Random Forest Miscalibration:** Why are Random Forest probabilities typically pushed away from 0 and 1 toward the center?
27. **Naive Bayes Miscalibration:** Why are Naive Bayes probabilities typically overconfident (pushed to 0 and 1)?
28. **Sigmoid (Platt) Scaling Formula:** Write the mathematical equation for Platt scaling and identify the number of free parameters.
29. **Isotonic Calibration Mechanics:** Explain how isotonic regression fits a calibration curve and state its primary limitation on small datasets.
30. **Calibration Holdout Isolation:** Why must `CalibratedClassifierCV` be fitted using internal cross-validation or on a separate calibration split?

---

### Group D: Threshold Optimization (Exercises 31–40)
31. **Default Threshold Flaw:** Explain why $\tau = 0.50$ is inappropriate for a disease screening test with 1% prevalence.
32. **Threshold Impact on Confusion Matrix:** As decision threshold $\tau$ increases from 0.20 to 0.80, what happens to False Positives ($FP$) and False Negatives ($FN$)?
33. **Precision-Recall Trade-off:** Explain how lowering the decision threshold affects precision and recall.
34. **Expected Cost Formula:** Write the expected operational cost formula $C(\tau)$ given false alarm cost $C_{\text{FP}}$ and missed detection cost $C_{\text{FN}}$.
35. **Cost Asymmetry Impact:** In credit fraud where $C_{\text{FN}} = \$1000$ and $C_{\text{FP}} = \$20$, should the optimal threshold $\tau^*$ be higher or lower than 0.50?
36. **Minimum Recall Constraint:** Formulate the mathematical optimization problem of maximizing precision subject to a minimum recall constraint of $90\%$.
37. **Threshold Leakage Prevention:** Describe the exact five-step protocol for selecting and evaluating a decision threshold without test set leakage.
38. **F-Beta Metric Role:** In what scenarios should an engineer optimize the $F_2$ score rather than the standard $F_1$ score?
39. **Specificity Definition:** Write the formula for specificity in terms of $TN$ and $FP$, and explain its relationship to False Positive Rate.
40. **Brier Score vs Thresholding:** Does probability threshold optimization alter a model's Brier score? Explain why or why not.

---

### Group E: Advanced Model Selection (Exercises 41–50)
41. **Model Selection Bias:** What is "selection bias" in machine learning, and how does nested cross-validation mitigate it?
42. **Inner vs Outer Loop Scoring:** In nested cross-validation, which loop's scores should be reported in an executive summary?
43. **Statistically Insignificant Differences:** Model A has CV score $0.852 \pm 0.03$; Model B has $0.854 \pm 0.03$. Can you declare Model B superior?
44. **High Variance Diagnosis:** If a model achieves 99% train accuracy and 72% cross-validation accuracy, diagnose the statistical problem.
45. **High Bias Diagnosis:** If a model achieves 65% train accuracy and 64% cross-validation accuracy on a problem with 90% human baseline, diagnose the statistical problem.
46. **Computational Budgeting:** If a 5-fold stacking ensemble has 4 base models each taking 10 seconds to fit, calculate the total training time required.
47. **Feature Importance in Stacking:** Why is it difficult to extract traditional feature importance scores from a stacking ensemble?
48. **Inference Latency in Stacking:** Explain why deploying a stacking ensemble increases API inference latency compared to a single model.
49. **Drift Monitoring:** What metric should be monitored in production to detect whether a deployed classifier's probabilities are becoming uncalibrated?
50. **Executive Model Selection Report:** List five non-accuracy criteria that an engineering team must evaluate before deploying an ensemble to production.
"""
    cells.append(("markdown", md_exercises))

    # Markdown Cell 2: Separate Solutions Section
    md_solutions = r"""# Complete Solutions to Fifty Exercises

### Solutions: Group A (Validation and Leakage)
1. Reusing the test set to make decisions iteratively leaks test set information into the modeler's choices. After 50 iterations, the model is implicitly overfitted to that specific test set, creating optimistic bias.
2. The imputer incorporates the higher test values into its training median, shifting the baseline distribution upward. The model is trained on data informed by future/unseen samples.
3. `Pipeline` ensures `StandardScaler.fit()` is called exclusively on the 4 training folds. When the 5th held-out fold is transformed, it uses the training fold's mean and variance.
4. Stratified K-Fold guarantees exactly $50 / 5 = 10$ positive samples in every fold. Random K-Fold produces a binomial distribution where some folds may have 4 samples and others 16.
5. Random splitting places different X-rays of the same patient into both training and validation folds. The model learns individual patient features (e.g. bone shape) rather than pathology.
6. Random shuffling allows future prices to predict past prices, violating temporal causality.
7. Expanding window increases training size at each fold ($t_1 \to t_2$, then $t_1 \to t_3$). Rolling window maintains a fixed training window size ($t_1 \to t_2$, then $t_2 \to t_3$).
8. Inner loop selects optimal hyperparameters. Outer loop evaluates the generalization performance of the entire model-fitting process on unseen folds.
9. $CV = 0.88 \pm 0.08$ indicates extreme sensitivity to data partitioning; on an unfavorable production batch, performance could drop to $0.80$. $0.86 \pm 0.01$ is predictable and stable.
10. 1) Setting `random_state` in the CV splitter; 2) Setting `random_state` in all stochastic estimators; 3) Setting single-threaded execution (`n_jobs=1`) if floating-point reduction order causes non-determinism.

### Solutions: Group B (Benchmarking and Stacking)
11. A baseline model (`DummyClassifier`) establishes the minimum performance floor (e.g. majority class prevalence), confirming that candidate models have learned genuine signal.
12. Random Forest and Extra Trees are both tree-bagging algorithms with highly correlated errors. Logistic Regression uses linear hyperplanes, providing orthogonal error patterns.
13. In-sample base predictions have near-zero error because complex models memorize training data. The meta-model learns to assign all weight to the most overfitted base model, failing on test data.
14. Base models are trained on $K-1$ folds and predict on the held-out $k$-th fold. The meta-feature for sample $i$ is its prediction from models that never saw sample $i$ during training.
15. Soft voting computes a fixed, unweighted or manually weighted arithmetic average of base probabilities. Stacking trains a machine learning estimator (`LogisticRegression`) to learn optimal weights.
16. Meta-features have very low dimensionality ($M \in [3, 8]$). Complex non-linear models easily memorize small meta-matrices, leading to Level-1 overfitting.
17. It concatenates the original input features $X$ alongside Level-1 meta-features $Z$, training the meta-model on $[X, Z]$.
18. For 3 classes and 4 base models predicting class probabilities, each model outputs 3 probabilities, yielding $3 \times 4 = 12$ meta-features per sample.
19. All base estimators must be refitted on the entire combined training dataset $\mathcal{D}$ so they possess maximal training data for production inference.
20. Compute the Pearson or Spearman correlation matrix between the out-of-fold prediction error vectors $(y - \hat{y}_m)$ across all pairs of base models.

### Solutions: Group C (Probability Calibration)
21. $P(y = 1 \mid \hat{p}(x) = p) = p$ for all $p \in [0, 1]$.
22. ROC-AUC only measures relative ranking order. If all positive instances have probability $0.52$ and all negatives have $0.48$, ROC-AUC is a perfect $1.0$, but probabilities are completely uncalibrated.
23. X-axis: Mean predicted probability across quantile bins. Y-axis: Empirical fraction of true positive instances observed in each bin.
24. $\text{Brier} = \frac{(0.8 - 1)^2 + (0.2 - 0)^2}{2} = \frac{(-0.2)^2 + (0.2)^2}{2} = \frac{0.04 + 0.04}{2} = 0.04$.
25. $\operatorname{Loss} = -(0 \cdot \ln(0.999) + 1 \cdot \ln(0.001)) = -\ln(0.001) \approx 6.91$, which heavily penalizes confident wrong decisions.
26. Random Forest averages binary predictions across hundreds of trees. Unanimous agreement ($0.0$ or $1.0$) is rare, pulling ensemble averages toward the base rate ($\approx 0.5$).
27. Naive Bayes assumes feature conditional independence. Multiplying probabilities of correlated features amplifies evidence repeatedly, pushing values toward $0.0$ and $1.0$.
28. $P(y=1 \mid s) = \frac{1}{1 + \exp(A s + B)}$. It has exactly 2 free parameters ($A, B$).
29. Isotonic regression fits a non-decreasing step function. On small datasets, it creates discontinuous steps that memorize sample noise.
30. Fitting a calibrator on test labels leaks the ground-truth outcomes into the calibration parameters, invalidating performance evaluation.

### Solutions: Group D (Threshold Optimization)
31. At $1\%$ prevalence, threshold $0.50$ produces almost zero positive predictions, yielding $0\%$ recall.
32. As $\tau$ increases, the model predicts positive less often: False Positives ($FP$) decrease, while False Negatives ($FN$) increase.
33. Lowering $\tau$ increases Recall (catches more positives) but decreases Precision (introduces more false alarms).
34. $C(\tau) = C_{\text{FP}} \cdot \text{FP}(\tau) + C_{\text{FN}} \cdot \text{FN}(\tau)$.
35. Much lower than $0.50$ (e.g. $\tau^* \approx 0.10 - 0.20$), because missing a fraud costs $50\times$ more than a false alarm.
36. $\max_{\tau} \operatorname{Precision}(\tau) \quad \text{subject to } \operatorname{Recall}(\tau) \ge 0.90$.
37. 1) Split train/test; 2) Train model on train; 3) Predict validation probabilities; 4) Optimize $\tau^*$ on validation data; 5) Freeze model and $\tau^*$, then evaluate once on test data.
38. When Recall is twice as important as Precision (e.g. cancer screening, malware detection).
39. $\text{Specificity} = \frac{TN}{TN + FP} = 1 - \text{FPR}$. It measures the fraction of true negative cases correctly identified.
40. No. The Brier score evaluates continuous probabilities $\hat{p}_i$. Thresholding only affects discrete binary predictions $\hat{y}_i$.

### Solutions: Group E (Advanced Model Selection)
41. Selection bias occurs when hyperparameter tuning picks a model that overfits validation folds. Nested CV isolates hyperparameter selection from generalization estimation.
42. The outer loop scores, which reflect unbiased performance across held-out outer folds.
43. No. The difference ($0.002$) is an order of magnitude smaller than the cross-validation standard deviation ($0.03$), indicating it is likely random noise.
44. High Variance (Overfitting). The model has memorized training noise. Regularize the model, prune trees, or increase training data.
45. High Bias (Underfitting). The model lacks capacity to capture underlying patterns. Use a more expressive non-linear model or engineer interaction features.
46. 5 folds $\times$ 4 base models = 20 fits $\times$ 10s = 200s for OOF features, plus refitting 4 models on full data (40s), plus meta-model fit ($\approx 1$s) $\approx 241$ seconds.
47. Base models transform raw features into Level-1 predictions; the meta-learner only sees base model outputs, obscuring direct input-target relationships.
48. Scoring a test sample requires running inference through all $M$ base models sequentially or in parallel before scoring the meta-model.
49. The Brier Score or Log Loss on incoming production batches with delayed ground-truth feedback.
50. 1) Inference latency (ms per request); 2) RAM and disk footprint; 3) Retraining frequency and pipeline complexity; 4) Explainability/compliance requirements; 5) Fallback behavior during missing sensor inputs.
"""
    cells.append(("markdown", md_solutions))

    return cells
