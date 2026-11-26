"""
part12_exercises_50_and_solutions.py
Chapter 20: Practice Exercises and Assessment
Part A: 50 Practical Exercises across 4 Difficulty Levels with Complete Solutions Section
"""

def get_cells():
    cells = []
    
    # Exercises Markdown (Questions Only)
    cells.append(("markdown", r"""# Chapter 20: Practice Exercises and Assessment

## Part A: 50 Practical Exercises

---

### Level 1: Beginner Foundations (Exercises 1 – 15)

1. **Supervised vs Unsupervised:** Explain the mathematical distinction between a supervised dataset $\mathcal{D}_{\text{sup}}$ and an unsupervised dataset $\mathcal{D}_{\text{unsup}}$.
2. **Parameters vs Hyperparameters:** Identify which of the following are learned parameters ($\theta$) and which are hyperparameters ($\lambda$):
   (a) Linear regression slope $\beta_1$, (b) Ridge penalty $\alpha$, (c) Decision tree split threshold $c$, (d) Random forest `n_estimators`, (e) Logistic regression intercept $\beta_0$.
3. **Problem Formulation:** Classify each task as Regression or Classification:
   (a) Estimating default probability on a personal loan, (b) Predicting hospital stay duration in days, (c) Predicting whether an email is spam, (d) Estimating resale value of a used car.
4. **Baseline Regression:** What prediction value does `DummyRegressor(strategy='mean')` return for any test sample? What is its expected $R^2$ on the training set?
5. **Baseline Classification:** In a credit card fraud dataset with 9,900 legitimate transactions and 100 fraudulent transactions, what accuracy does `DummyClassifier(strategy='most_frequent')` achieve? Why is this model useless?
6. **Residual Calculation:** A house sells for \$450,000. Your model predicted \$420,000. Calculate the residual error $e_i = y_i - \hat{y}_i$. Did the model under-predict or over-predict?
7. **MAE vs MSE:** If a model makes errors of $[+2, -4, +6]$, calculate the Mean Absolute Error (MAE) and Mean Squared Error (MSE).
8. **Units of RMSE:** Why is Root Mean Squared Error (RMSE) preferred over Mean Squared Error (MSE) when communicating with non-technical business stakeholders?
9. **Sigmoid Range:** What are the mathematical bounds of the standard logistic sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ as $z \to +\infty$ and $z \to -\infty$? What is $\sigma(0)$?
10. **Class Prediction:** Given a predicted probability $\hat{p} = 0.62$ and a decision threshold $\tau = 0.65$, what is the predicted class label $\hat{y} \in \{0, 1\}$?
11. **Confusion Matrix Terms:** Define the four cells of a binary confusion matrix: TP, TN, FP, FN.
12. **Precision Definition:** Write the formula for Precision. If a spam filter flags 100 emails as spam, and 85 are truly spam while 15 are legitimate, what is its precision?
13. **Recall Definition:** Write the formula for Recall. If an inbox receives 200 actual spam emails, and the filter catches 150 of them, what is the recall?
14. **Why Accuracy Fails:** In a dataset with 95 negative samples and 5 positive samples, a model predicts negative for every row. Calculate its Accuracy and its Recall for the positive class.
15. **Train/Val/Test Ratios:** In a dataset of 10,000 records, how many records are allocated to training, validation, and test sets under a 60/20/20 triple partition?

---

### Level 2: Intermediate Workflows & Modeling (Exercises 16 – 30)

16. **Why $R^2$ Can Be Negative:** Explain how $R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$ can be negative on an unseen validation set.
17. **Standardization Formula:** Write the mathematical equation for Z-score standardization. If a feature has mean $\mu = 50$ and $\sigma = 10$, what is the standardized value of $x = 75$?
18. **Tree Scale Invariance:** Why is a decision tree completely invariant to monotonic feature transformations like standardization or logarithmic scaling?
19. **Scale Sensitivity in Ridge:** Why does Ridge regression require feature scaling before fitting, while ordinary least squares without regularization does not strictly require it for parameter consistency?
20. **$L_1$ vs $L_2$ Penalties:** State the penalty terms added to the RSS loss in Ridge regression and Lasso regression.
21. **Sparsity in Lasso:** Why does Lasso ($L_1$) drive feature coefficients to exactly zero, whereas Ridge ($L_2$) only shrinks them asymptotically toward zero?
22. **Stratification Purpose:** When partitioning a dataset for binary classification, why should you specify `stratify=y` in `train_test_split`?
23. **Cross-Validation Score vs Test Score:** What is the fundamental conceptual difference between the cross-validation score obtained during `GridSearchCV` and the score on the final test set?
24. **Data Leakage in Scalers:** Explain what happens if you execute `scaler.fit_transform(X)` on your entire dataset *before* calling `train_test_split`.
25. **The Bias-Variance Trade-Off:** In the decomposition $\text{MSE} = \text{Bias}^2 + \text{Variance} + \sigma^2$, which component dominates when a decision tree has `max_depth=1`? Which dominates when `max_depth=25`?
26. **Threshold Optimization:** If the cost of a False Negative is \$1,000 and the cost of a False Positive is \$20, should the operating threshold $\tau$ be higher or lower than 0.50? Explain.
27. **F1-Score Harmonic Mean:** Why does the F1-score use the harmonic mean of precision and recall rather than their simple arithmetic average?
28. **ROC-AUC Interpretation:** Explain the probabilistic interpretation of the Area Under the ROC Curve (ROC-AUC). What does ROC-AUC = 0.85 mean?
29. **Pipeline Encapsulation:** Why is it considered best engineering practice to bundle transformers and estimators inside a Scikit-learn `Pipeline` rather than executing them as loose objects?
30. **Multicollinearity in OLS:** How does high feature collinearity affect the stability and variance of OLS regression coefficients?

---

### Level 3: Advanced Diagnostics & Optimization (Exercises 31 – 40)

31. **Homoscedasticity vs Heteroscedasticity:** Define heteroscedasticity. What does a "fan-shaped" or "funnel-shaped" residual plot indicate?
32. **Normal Equations Derivation:** Given $\text{RSS}(\boldsymbol{\beta}) = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$, derive the normal equation $\mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = \mathbf{X}^T \mathbf{y}$.
33. **Ridge Invertibility Proof:** Why is the Ridge matrix $(\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})$ guaranteed to be invertible for any $\alpha > 0$, even if $\mathbf{X}^T \mathbf{X}$ is singular?
34. **Grouped Splitting Necessity:** Suppose a medical dataset contains 5 chest X-rays each from 1,000 patients ($N=5,000$). Why will standard random `train_test_split` produce severe data leakage? What splitter should be used?
35. **Temporal Splitting Necessity:** Why is random $K$-fold cross-validation inappropriate for algorithmic trading or stock price forecasting? What splitter should be used?
36. **PR-AUC vs ROC-AUC:** Why is the Precision-Recall Area Under the Curve (PR-AUC / Average Precision) more informative than ROC-AUC when evaluating rare event detection (e.g., 0.1% fraud)?
37. **Residual Outlier Auditing:** How do you programmatically define a regression residual outlier? Write a one-line vectorized NumPy or Pandas condition.
38. **Underfitting vs Overfitting Detection:** If a model achieves 99.8% training accuracy but 71.2% validation accuracy, what is the diagnosed condition? Name three concrete remedies.
39. **Lasso Multicollinearity Trap:** If two features $x_1$ and $x_2$ are perfectly correlated ($r = 1.0$), how does Lasso select between them? Does this indicate causal importance?
40. **Model Serialization Verification:** After saving a pipeline with `joblib.dump(pipe, 'model.joblib')`, what validation steps should you execute immediately before deploying the artifact?

---

### Level 4: Expert Architecture & Production Systems (Exercises 41 – 50)

41. **Gauss-Markov Theorem Conditions:** State the five Gauss-Markov conditions under which Ordinary Least Squares is the Best Linear Unbiased Estimator (BLUE).
42. **Double Descent Phenomenon:** Modern deep learning research demonstrates that test error can decrease again when model parameter count exceeds sample size ($p \gg N$). How does this reconcile with classical bias-variance trade-off theory?
43. **Training-Serving Skew:** What is training-serving skew, and how does encapsulation in a Scikit-learn `Pipeline` defend against it?
44. **Subgroup Performance Auditing:** Explain why a model with an aggregate ROC-AUC of 0.90 can still be unsafe or unfair to deploy across demographic or geographic subgroups.
45. **Cost-Utility Decision Matrix:** Formulate the mathematical objective function for selecting the optimal decision threshold $\tau^*$ that minimizes total expected operational cost given cost vector $[C_{TP}, C_{TN}, C_{FP}, C_{FN}]$.
46. **Feature Drift Detection:** How can the two-sample Kolmogorov-Smirnov (KS) test be used in post-deployment monitoring to detect tabular feature drift?
47. **Log-Odds vs Odds vs Probability:** If the log-odds of churn are $\text{logit} = 0.0$, what are the odds? What is the probability $p$? If log-odds increase by $\ln(2) \approx 0.693$, what happens to the odds?
48. **Class Imbalance: Downsampling vs Reweighting:** What is the mathematical difference between training with `class_weight='balanced'` in logistic regression versus downsampling the majority class?
49. **Permutation Feature Importance vs Impurity Importance:** Why is Random Forest Gini impurity importance biased toward high-cardinality numerical features, and why is validation permutation importance superior?
50. **Model Governance & Model Cards:** What five sections must be documented in a production Machine Learning Model Card before regulatory deployment?
"""))

    # Solutions Markdown (Separate Section)
    cells.append(("markdown", r"""---

## Part A Solutions: Complete Reference Explanations (Exercises 1 – 50)

### Solutions 1 – 15: Beginner Foundations

1. **Solution:** $\mathcal{D}_{\text{sup}} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ contains feature vectors paired with ground-truth target labels $y_i$. $\mathcal{D}_{\text{unsup}} = \{\mathbf{x}_i\}_{i=1}^N$ contains only feature vectors; the objective is to discover latent geometric structure, clusters, or manifold representations without target feedback.
2. **Solution:**
   - (a) Slope $\beta_1$: **Model Parameter** (learned via OLS loss minimization).
   - (b) Ridge penalty $\alpha$: **Hyperparameter** (set before training to constrain capacity).
   - (c) Decision tree split threshold $c$: **Model Parameter** (discovered by greedy impurity search).
   - (d) Random forest `n_estimators`: **Hyperparameter** (chosen by practitioner).
   - (e) Intercept $\beta_0$: **Model Parameter** (learned).
3. **Solution:**
   - (a) Default probability: **Classification** (predicting probability of discrete event $Y \in \{0, 1\}$).
   - (b) Hospital stay duration: **Regression** (predicting continuous numerical days $\mathbb{R}^+$).
   - (c) Spam detection: **Classification** (discrete binary label).
   - (d) Car resale value: **Regression** (continuous currency value in USD).
4. **Solution:** It predicts the training sample mean $\bar{y}_{\text{train}}$ for every observation. By definition, its training $R^2 = 1 - \frac{\sum (y_i - \bar{y})^2}{\sum (y_i - \bar{y})^2} = 1 - 1 = \mathbf{0.0}$.
5. **Solution:** Accuracy $= \frac{9900}{9900 + 100} = \mathbf{99.0\%}$. It is useless because it predicts zero fraud cases, completely failing the business objective of fraud prevention while exhibiting an artificially flattering accuracy score.
6. **Solution:** Residual $e_i = y_i - \hat{y}_i = \$450{,}000 - \$420{,}000 = \mathbf{+\$30{,}000}$. The model **under-predicted** the true price by \$30,000.
7. **Solution:**
   - Absolute errors: $|2| = 2, |-4| = 4, |6| = 6$. $\text{MAE} = \frac{2 + 4 + 6}{3} = \mathbf{4.0}$.
   - Squared errors: $2^2 = 4, (-4)^2 = 16, 6^2 = 36$. $\text{MSE} = \frac{4 + 16 + 36}{3} = \frac{56}{3} \approx \mathbf{18.67}$.
8. **Solution:** RMSE takes the square root of MSE ($\sqrt{\text{MSE}}$), restoring the error metric to the **exact same physical units as the target variable** (e.g., dollars, kilograms, days) rather than squared units (e.g., dollars squared).
9. **Solution:** As $z \to +\infty, \sigma(z) \to \mathbf{1.0}$. As $z \to -\infty, \sigma(z) \to \mathbf{0.0}$. At $z = 0$, $\sigma(0) = \frac{1}{1 + e^0} = \frac{1}{2} = \mathbf{0.50}$. Bounds are the open interval $(0, 1)$.
10. **Solution:** Because $\hat{p} = 0.62 < \tau = 0.65$, the condition $\hat{p} \ge \tau$ is false. The predicted label is $\mathbf{\hat{y} = 0}$ (Negative).
11. **Solution:**
    - **True Positive (TP):** Actual positive ($y=1$), correctly predicted as positive ($\hat{y}=1$).
    - **True Negative (TN):** Actual negative ($y=0$), correctly predicted as negative ($\hat{y}=0$).
    - **False Positive (FP):** Actual negative ($y=0$), incorrectly predicted as positive ($\hat{y}=1$) [Type I error].
    - **False Negative (FN):** Actual positive ($y=1$), incorrectly predicted as negative ($\hat{y}=0$) [Type II error].
12. **Solution:** $\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{85}{85 + 15} = \frac{85}{100} = \mathbf{0.85}$ (85%).
13. **Solution:** $\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{150}{200} = \mathbf{0.75}$ (75%).
14. **Solution:** All 95 negatives are correct ($\text{TN}=95$), all 5 positives are missed ($\text{FN}=5, \text{TP}=0$).
    - $\text{Accuracy} = \frac{95 + 0}{100} = \mathbf{95.0\%}$.
    - $\text{Recall} = \frac{0}{0 + 5} = \mathbf{0.0\%}$.
15. **Solution:** Under a 60/20/20 split:
    - Training: $10{,}000 \times 0.60 = \mathbf{6{,}000\text{ records}}$.
    - Validation: $10{,}000 \times 0.20 = \mathbf{2{,}000\text{ records}}$.
    - Test: $10{,}000 \times 0.20 = \mathbf{2{,}000\text{ records}}$.

---

### Solutions 16 – 30: Intermediate Workflows & Modeling

16. **Solution:** On validation data, $R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$, where $\text{SS}_{\text{tot}} = \sum (y_{\text{val}} - \bar{y}_{\text{val}})^2$. If model predictions on validation data have a larger sum of squared errors than simply predicting the constant validation mean $\bar{y}_{\text{val}}$, then $\frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} > 1$, making $R^2 < 0$. This indicates catastrophic underfitting or extreme distribution shift.
17. **Solution:** $z = \frac{x - \mu}{\sigma}$. For $x = 75, \mu = 50, \sigma = 10$: $z = \frac{75 - 50}{10} = \frac{25}{10} = \mathbf{+2.50}$.
18. **Solution:** Decision trees partition feature space using individual coordinate inequality cuts ($x_j \le c$). Because any strictly monotonic transformation $h(x)$ preserves the strict ordering of samples ($x_a \le x_b \iff h(x_a) \le h(x_b)$), the split point merely maps to $h(c)$ and the impurity reduction is 100% identical.
19. **Solution:** Ridge adds the penalty $\alpha \sum_{j=1}^p \beta_j^2$. If features have disparate scales, coefficients corresponding to naturally large features will be tiny, while coefficients for small features must be large to have predictive impact. The penalty unfairly punishes features measured in smaller units. In unregularized OLS, coefficients scale inversely with feature variance to yield identical predictions regardless of units.
20. **Solution:**
    - Ridge ($L_2$): $\Omega(\boldsymbol{\beta}) = \alpha \|\boldsymbol{\beta}\|_2^2 = \alpha \sum_{j=1}^p \beta_j^2$.
    - Lasso ($L_1$): $\Omega(\boldsymbol{\beta}) = \alpha \|\boldsymbol{\beta}\|_1 = \alpha \sum_{j=1}^p |\beta_j|$.
21. **Solution:** The $L_1$ penalty constraint region is a rhomboid (diamond) with sharp corners located at coordinate axes where some $\beta_j = 0$. The elliptical contours of the squared error loss frequently contact this constraint region at these corners. In contrast, the $L_2$ constraint is a smooth hypersphere without corners, so loss contours contact it at points where coefficients are small but strictly non-zero.
22. **Solution:** `stratify=y` ensures that the relative frequency of each target class in the training, validation, and test partitions exactly matches the class proportion in the original parent dataset. Without stratification, rare positive cases can be disproportionately omitted from the validation or test partitions.
23. **Solution:** The cross-validation score in `GridSearchCV` is used to **select** the winning hyperparameter configuration and is prone to slight optimistic selection bias. The final test score is evaluated on a completely untouched partition that played zero role in algorithm selection or hyperparameter tuning, providing an honest, unbiased generalization estimate.
24. **Solution:** It causes **preprocessing data leakage**. The mean $\mu$ and standard deviation $\sigma$ computed by the scaler incorporate data from the test partition. The model is trained on data conditioned on test statistics, producing over-optimistic validation metrics that degrade in production.
25. **Solution:**
    - At `max_depth=1` (Decision Stump): **Bias dominates** (severe underfitting; cannot capture non-linear patterns).
    - At `max_depth=25`: **Variance dominates** (severe overfitting; memorizes individual training sample noise).
26. **Solution:** The threshold $\tau$ should be **much lower than 0.50** (e.g., $\tau \in [0.15, 0.30]$). Because missing an actual positive (FN) costs \$1,000 while a false alarm (FP) costs only \$20, the business should eagerly predict positive even when confidence is modest.
27. **Solution:** The harmonic mean $\frac{2 P R}{P + R}$ is dominated by the smaller of the two values. If Precision is 0.90 but Recall is 0.02, the arithmetic mean is $\frac{0.90 + 0.02}{2} = 0.46$ (artificially flattering), whereas the harmonic mean collapses to $2 \times \frac{0.90 \times 0.02}{0.92} \approx \mathbf{0.039}$, faithfully signaling model failure.
28. **Solution:** ROC-AUC equals the probability that the classifier will rank a randomly chosen positive observation higher than a randomly chosen negative observation: $P(\hat{p}(X^+) > \hat{p}(X^-)) = 0.85$.
29. **Solution:** A `Pipeline` ensures that preprocessing transformations are fitted strictly on training folds during cross-validation, eliminates training-serving skew, guarantees atomic parameter persistence, and simplifies inference to a single `.predict()` call.
30. **Solution:** Multicollinearity makes the matrix $\mathbf{X}^T \mathbf{X}$ nearly singular (condition number explodes). While predictions $\hat{y}$ remain unbiased, coefficient estimates $\hat{\boldsymbol{\beta}}$ suffer from massive variance ($\text{Var}(\hat{\beta}) \to \infty$), becoming numerically unstable and uninterpretable.

---

### Solutions 31 – 40: Advanced Diagnostics & Optimization

31. **Solution:** Heteroscedasticity is non-constant error variance: $\text{Var}(\epsilon_i | \mathbf{x}_i) \ne \sigma^2$. A fan-shaped residual plot (where residual spread expands as predicted values increase) indicates that prediction error grows proportionally with the target, violating OLS assumptions. A logarithmic target transform ($\ln(y)$) typically stabilizes the variance.
32. **Solution:**
    $$\text{RSS}(\boldsymbol{\beta}) = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T (\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \mathbf{y}^T \mathbf{y} - 2\boldsymbol{\beta}^T \mathbf{X}^T \mathbf{y} + \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{X} \boldsymbol{\beta}$$
    Taking the gradient with respect to $\boldsymbol{\beta}$ and setting to zero:
    $$\nabla_{\boldsymbol{\beta}} \text{RSS} = -2\mathbf{X}^T \mathbf{y} + 2\mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = \mathbf{0} \implies \mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = \mathbf{X}^T \mathbf{y}$$
33. **Solution:** The matrix $\mathbf{X}^T \mathbf{X}$ is symmetric positive semi-definite (all eigenvalues $\lambda_i \ge 0$). Adding $\alpha \mathbf{I}$ shifts every eigenvalue: $\lambda_i' = \lambda_i + \alpha$. For any $\alpha > 0$, all eigenvalues are strictly positive ($\lambda_i' > 0$). A matrix with strictly positive eigenvalues is strictly positive definite and invertible.
34. **Solution:** Multiple records from the same patient share identical anatomy, genetic background, and institutional imaging artifacts. Random splitting places photos from the same patient across train and test sets, allowing the model to achieve high accuracy by memorizing patient identities rather than pathology. Use **`GroupKFold`** or **`GroupShuffleSplit`** grouped by `patient_id`.
35. **Solution:** Financial markets exhibit temporal dependence, macroeconomic drift, and volatility clustering. Random CV uses future data to predict the past, causing temporal data leakage. Use **`TimeSeriesSplit`** or rolling/expanding chronological train-test cutoffs.
36. **Solution:** ROC-AUC includes False Positive Rate ($\frac{\text{FP}}{\text{FP} + \text{TN}}$). When negatives are overwhelmingly dominant ($N_{\text{neg}} \gg N_{\text{pos}}$), millions of True Negatives cause the denominator to explode, keeping FPR small even if raw False Positives are unacceptably high. PR-AUC replaces TN with Precision ($\frac{\text{TP}}{\text{TP} + \text{FP}}$), directly penalizing False Positives regardless of negative class volume.
37. **Solution:**
```python
outliers = df[np.abs(y_true - y_pred) > 2.0 * np.sqrt(mean_squared_error(y_true, y_pred))]
```
38. **Solution:** **High Variance (Overfitting)**. The massive generalization gap (99.8% vs 71.2%) indicates noise memorization.
    - Remedies: (1) Apply regularization (constrain tree `max_depth`, increase `min_samples_leaf`), (2) Ensemble with Random Forests or Gradient Boosting, (3) Perform feature selection to remove uninformative variables.
39. **Solution:** When features are collinear, the $L_1$ penalty surface is indifferent between them; minor random sample perturbations cause Lasso to pick one arbitrarily and force the other to zero. Dropping a feature under Lasso does **not** indicate lack of causal relationship or lack of scientific relevance.
40. **Solution:**
    1. Verify file size $> 0$ and verify loading via `joblib.load()`.
    2. Pass an un-preprocessed validation sample and assert that prediction shape matches input row count.
    3. Assert `np.allclose(pipe.predict(X_val), loaded_pipe.predict(X_val))` to guarantee bitwise reproducibility.
    4. Verify handling of unseen categorical levels (e.g., `handle_unknown='ignore'`).

---

### Solutions 41 – 50: Expert Architecture & Production Systems

41. **Solution:**
    1. Linearity: $Y = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$.
    2. Strict exogeneity: $E[\boldsymbol{\epsilon} | \mathbf{X}] = \mathbf{0}$.
    3. No multicollinearity: $\text{rank}(\mathbf{X}) = p+1$.
    4. Homoscedasticity: $\text{Var}(\epsilon_i | \mathbf{X}) = \sigma^2 \quad \forall i$.
    5. No autocorrelation: $\text{Cov}(\epsilon_i, \epsilon_k | \mathbf{X}) = 0 \quad \forall i \ne k$.
42. **Solution:** In classical regimes ($p < N$), increasing capacity increases variance. In the modern overparameterized regime ($p \gg N$), models interpolate training data perfectly ($MSE_{\text{train}} = 0$). Implicit regularization inherent in optimization algorithms (such as gradient descent finding the minimum-norm solution $\min \|\boldsymbol{\beta}\|_2$) produces smooth interpolating functions that generalize well, creating a second descent in test error.
43. **Solution:** Training-serving skew is the difference in performance and data distribution between training and production inference, commonly caused by divergent feature engineering implementations (e.g., Python in training vs. SQL/Java in serving). Scikit-learn pipelines encapsulate transformers and estimators into a single artifact, ensuring identical transformations run in both environments.
44. **Solution:** An aggregate ROC-AUC can be dominated by a majority demographic where the model performs exceptionally well (e.g., AUC = 0.95), concealing catastrophic performance (e.g., AUC = 0.60) in a vulnerable minority subgroup. Responsible production systems require disaggregated performance audits across protected attributes.
45. **Solution:**
    $$\tau^* = \arg\min_{\tau \in [0, 1]} \left\{ C_{\text{TP}} \cdot \text{TP}(\tau) + C_{\text{TN}} \cdot \text{TN}(\tau) + C_{\text{FP}} \cdot \text{FP}(\tau) + C_{\text{FN}} \cdot \text{FN}(\tau) \right\}$$
    computed across candidate thresholds on held-out validation data.
46. **Solution:** The two-sample KS test tests the null hypothesis $H_0: F_{\text{prod}}(X) = F_{\text{train}}(X)$. For each feature, compare production streaming distributions against baseline training distributions. If $p < 0.01$ (or KS statistic $D > D_{\text{crit}}$), feature drift is flagged, triggering an alert for model retraining.
47. **Solution:**
    - Log-odds $= 0 \implies \text{Odds} = e^0 = \mathbf{1.0}$ (1 to 1 even odds).
    - Probability $p = \frac{\text{Odds}}{1 + \text{Odds}} = \frac{1}{1 + 1} = \mathbf{0.50}$ (50%).
    - If log-odds increase by $\ln(2)$, new odds $= e^{0 + \ln(2)} = \mathbf{2.0}$. The odds of churn **double**.
48. **Solution:** `class_weight='balanced'` multiplies the loss of minority samples by $w_1 = \frac{N}{2 N_1}$, modifying the gradient without discarding data. Downsampling randomly deletes majority observations, equalizing class counts but permanently discarding valuable training data and statistical power.
49. **Solution:** Random Forest Gini impurity importance calculates total split impurity decrease. Features with high cardinality (many unique values) offer more opportunities for random split optimizations, artificially inflating their Gini score even if they contain zero predictive signal. Permutation importance shuffles values on held-out validation data and measures the drop in metric, providing an unbiased assessment.
50. **Solution:**
    1. **Model Details:** Architecture, version, author, date, license.
    2. **Intended Use:** Domain application, intended users, explicit out-of-scope use cases.
    3. **Training & Evaluation Data:** Datasets used, sampling strategy, preprocessing, demographic breakdown.
    4. **Quantitative Metrics:** Disaggregated performance across subgroups, threshold analysis, error distributions.
    5. **Limitations & Ethical Considerations:** Failure modes, known biases, human-in-the-loop requirements.
"""))

    return cells
