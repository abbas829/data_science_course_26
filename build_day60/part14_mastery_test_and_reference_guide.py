"""
part14_mastery_test_and_reference_guide.py
Chapter 20: Practice Exercises and Assessment
Part D: Final Mastery Test (20 Questions, Answer Key, Self-Assessment Checklist)
Chapter 21: Final Reference Guide & Day 61 Preview
"""

def get_cells():
    cells = []
    
    # Part D: Final Mastery Test Questions Markdown
    cells.append(("markdown", r"""## Part D: Final Mastery Test (20 Questions)

Test your end-to-end mastery of supervised machine learning. Questions span theoretical foundations, metric calculations, code interpretation, and real-world debugging. The answer key with full explanations follows in the next section.

---

### Questions

#### Question 1 (Conceptual)
In the learning framework $\hat{y} = f_\theta(\mathbf{x})$, which component represents an entity that is learned through empirical risk minimization?
* (A) $\mathbf{x}$
* (B) $\theta$
* (C) $\lambda$ (the hyperparameter)
* (D) $y$

#### Question 2 (Metric Calculation)
A regression model evaluated on 4 validation samples produces residuals $e = y - \hat{y}$ of $[+10, -20, +10, -20]$. What is the Root Mean Squared Error (RMSE)?
* (A) 15.0
* (B) 15.81
* (C) 250.0
* (D) 16.50

#### Question 3 (Metric Interpretation)
On a held-out test set of 1,000 houses, a polynomial regression model scores $R^2 = -0.42$. What does this negative score definitively indicate?
* (A) The model made errors with negative signs.
* (B) The true underlying relationship is non-linear.
* (C) The model's predictions have a larger sum of squared errors than simply predicting the target mean $\bar{y}$.
* (D) The dataset has high multicollinearity.

#### Question 4 (Baseline Evaluation)
In an employee attrition dataset, 88% of employees stay ($y=0$) and 12% leave ($y=1$). A data scientist trains a model and reports 87% accuracy. What should be your immediate conclusion?
* (A) The model has demonstrated strong predictive utility.
* (B) The model is worse than a trivial `DummyClassifier` that predicts 0 every time.
* (C) The data scientist should increase the tree depth.
* (D) The model has high variance.

#### Question 5 (Classification Metrics)
A cancer screening classifier achieves the following validation confusion matrix: $\text{TP}=40, \text{FN}=10, \text{FP}=30, \text{TN}=920$. What is the model's Recall (Sensitivity) for detecting cancer?
* (A) 80.0%
* (B) 57.1%
* (C) 96.0%
* (D) 40.0%

#### Question 6 (Classification Metrics)
Using the same confusion matrix from Question 5 ($\text{TP}=40, \text{FN}=10, \text{FP}=30, \text{TN}=920$), what is the model's Precision?
* (A) 80.0%
* (B) 57.1%
* (C) 75.0%
* (D) 92.0%

#### Question 7 (Algorithm Selection)
You have a dataset with 50 tabular features containing complex, non-linear interactions and mixed numerical and categorical scales. You have 10 minutes to deliver a strong baseline without extensive feature normalization. Which algorithm is most suitable?
* (A) Ordinary Least Squares
* (B) Support Vector Machine with RBF kernel
* (C) Random Forest Classifier
* (D) Ridge Regression

#### Question 8 (Feature Scaling Sensitivity)
Which of the following algorithms produces 100% mathematically identical split decisions regardless of whether features are scaled using `StandardScaler`?
* (A) Logistic Regression with $L_2$ penalty
* (B) Decision Tree Regressor
* (C) Ridge Regression
* (D) $K$-Nearest Neighbors

#### Question 9 (Data Leakage Diagnosis)
Examine this Python code snippet:
```python
scaler = StandardScaler()
X_norm = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_norm, y, test_size=0.2)
model.fit(X_train, y_train)
```
What critical flaw is present?
* (A) Feature dimension mismatch.
* (B) Preprocessing data leakage from fitting the scaler before the train/test split.
* (C) Incompatible numpy array types.
* (D) Failure to specify `random_state`.

#### Question 10 (Regularization Mechanics)
What is the primary operational difference between Ridge ($L_2$) and Lasso ($L_1$) regression?
* (A) Ridge can set coefficients to exact zero; Lasso cannot.
* (B) Lasso sets uninformative coefficients to exact zero, performing feature selection; Ridge shrinks them toward zero without zeroing them out.
* (C) Ridge requires feature scaling; Lasso does not.
* (D) Lasso is convex; Ridge is non-convex.

#### Question 11 (Bias-Variance Trade-Off)
A model scores 99.4% accuracy on training data and 68.1% accuracy on validation data. How is this model diagnosed, and what is the primary error component?
* (A) High Bias (Underfitting)
* (B) High Variance (Overfitting)
* (C) High Irreducible Noise
* (D) Optimal generalization

#### Question 12 (Threshold Optimization)
In an automated fraud blocking system, falsely blocking a legitimate customer (FP) loses \$5 in support friction, while missing a fraudster (FN) loses \$2,000 in chargeback fines. Which decision threshold $\tau$ is most appropriate?
* (A) $\tau = 0.50$ (Standard threshold)
* (B) $\tau = 0.85$ (High confidence threshold)
* (C) $\tau = 0.15$ (Aggressive fraud prevention threshold)
* (D) $\tau = 1.00$

#### Question 13 (Cross-Validation Integrity)
Why must a `ColumnTransformer` be placed inside a Scikit-learn `Pipeline` when passed to `cross_val_score(pipeline, X, y, cv=5)`?
* (A) To reduce RAM memory consumption.
* (B) To ensure transformers fit only on the 4 training folds in each iteration, preventing leakage into the 5th validation fold.
* (C) To automatically parallelize computation across CPU cores.
* (D) To convert pandas DataFrames into PyTorch tensors.

#### Question 14 (Code Interpretation)
Consider the following Scikit-learn code:
```python
grid = GridSearchCV(estimator=pipe, param_grid={'model__alpha': [1, 10]}, cv=5)
grid.fit(X_dev, y_dev)
print(grid.best_score_)
```
What does `grid.best_score_` represent?
* (A) The final performance on the unseen test set.
* (B) The mean cross-validation score across the 5 internal folds for the winning hyperparameter.
* (C) The score on the training dataset.
* (D) The probability of model overfitting.

#### Question 15 (Grouped Splitting)
A clinical dataset contains 12 ECG recordings for each of 500 patients ($N=6,000$). If you evaluate an algorithm using standard random `KFold`, what failure will occur?
* (A) High bias.
* (B) Identity leakage across folds, yielding artificially optimistic scores that collapse when tested on new patients.
* (C) Target class imbalance.
* (D) Singular matrix inversion.

#### Question 16 (Logistic Regression Formulation)
In logistic regression, if the linear score $z = \mathbf{x}^T \boldsymbol{\beta} = 0.0$, what is the predicted probability $\hat{p} = \sigma(z)$?
* (A) 0.0
* (B) 0.50
* (C) 1.0
* (D) Undefined

#### Question 17 (Diagnostic Interpretation)
You plot residuals $e_i$ on the $y$-axis against predicted prices $\hat{y}_i$ on the $x$-axis. The scatter forms a distinct U-shaped curve. What does this diagnosis establish?
* (A) The model errors are homoscedastic.
* (B) The model has captured all systematic relationships.
* (C) The true relationship has a non-linear (e.g., quadratic) component that the linear model failed to capture.
* (D) The dataset requires more training observations.

#### Question 18 (PR-AUC vs ROC-AUC)
In a transaction monitoring system where only 1 in 10,000 transactions is fraudulent (prevalence = 0.01%), which evaluation metric is most sensitive to increases in False Positives?
* (A) ROC-AUC
* (B) Average Precision (PR-AUC)
* (C) Training Accuracy
* (D) Mean Absolute Error

#### Question 19 (Production Persistence)
What is the primary danger of saving only the estimator weights (`joblib.dump(clf)`) rather than the entire pipeline (`joblib.dump(pipe)`)?
* (A) The file format will be corrupted.
* (B) Training-serving skew: production requests will bypass scalers and encoders, causing silent prediction corruption.
* (C) Python cannot deserialize individual estimators.
* (D) It slows down prediction throughput.

#### Question 20 (Causal vs Predictive AI)
A marketing churn model discovers that `customer_service_calls` has a large positive coefficient ($\beta = +0.82$). A junior analyst recommends disconnecting the customer service phone line to reduce churn. How should the Senior Data Scientist respond?
* (A) Approve the recommendation because the $p$-value is statistically significant.
* (B) Reject the recommendation, explaining that predictive association ($E[Y|X]$) is not causal ($E[Y|\text{do}(X)]$). High calls are a symptom of customer dissatisfaction, not the root cause.
* (C) Retrain the model using Lasso to force the coefficient to zero.
* (D) Change the metric from ROC-AUC to Precision.
"""))

    # Mastery Test Answer Key Markdown
    cells.append(("markdown", r"""---

## Mastery Test Answer Key & Explanations

| Question | Correct Answer | Technical Explanation |
| :---: | :---: | :--- |
| **Q1** | **(B)** | $\theta$ represents the internal model parameters learned through optimization. $\mathbf{x}$ is the observed input, $\lambda$ is a hyperparameter set prior to training, and $y$ is the ground truth. |
| **Q2** | **(B)** | Squared residuals: $10^2 = 100, (-20)^2 = 400, 10^2 = 100, (-20)^2 = 400$. Mean Squared Error: $\text{MSE} = \frac{100 + 400 + 100 + 400}{4} = \frac{1000}{4} = 250$. $\text{RMSE} = \sqrt{250} \approx \mathbf{15.81}$. |
| **Q3** | **(C)** | On unseen data, $R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$. A negative value means $\text{SS}_{\text{res}} > \text{SS}_{\text{tot}}$, proving that the model performs worse than simply predicting the target mean $\bar{y}$. |
| **Q4** | **(B)** | A naive `DummyClassifier` predicting the majority class achieves 88% accuracy without learning any features. A model scoring 87% accuracy is worse than predicting 0 every time. |
| **Q5** | **(A)** | $\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{40}{40 + 10} = \frac{40}{50} = \mathbf{0.80}$ (80.0%). |
| **Q6** | **(B)** | $\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{40}{40 + 30} = \frac{40}{70} \approx \mathbf{0.5714}$ (57.1%). |
| **Q7** | **(C)** | `RandomForestClassifier` handles non-linear interactions natively, requires zero feature scaling, handles mixed feature types, and has low risk of severe overfit with default parameters. |
| **Q8** | **(B)** | Decision tree splits evaluate rank-order inequalities ($x_j \le c$). Because standard scaling is a strictly monotonic linear transformation, it preserves sample ordering, leaving splits and impurity gains 100% identical. |
| **Q9** | **(B)** | Executing `fit_transform` before splitting calculates mean and variance across both training and test data, leaking test-set distribution statistics into the training process. |
| **Q10** | **(B)** | The non-differentiable sharp vertices of the $L_1$ penalty ball intersect loss contours at coordinate axes, driving uninformative coefficients to exactly zero (sparsity). Ridge shrinks coefficients asymptotically without zeroing them. |
| **Q11** | **(B)** | A large generalization gap (99.4% train vs. 68.1% val) is the textbook definition of High Variance (Overfitting). The model memorized training noise. |
| **Q12** | **(C)** | Because the cost of a missed fraudster (FN = \$2,000) is 400x higher than a false alarm (FP = \$5), the optimal threshold must be aggressive ($\tau \ll 0.50$, such as 0.15) to catch as many positive cases as possible. |
| **Q13** | **(B)** | Encapsulating transformers inside a `Pipeline` guarantees that `.fit()` is called only on the training folds of each split, preventing validation fold leakage. |
| **Q14** | **(B)** | `best_score_` is the cross-validation score across internal folds on development data. It is not an unbiased test set evaluation. |
| **Q15** | **(B)** | Clustered records from the same patient placed across folds cause identity leakage: the model memorizes patient features rather than disease pathology. `GroupKFold` is required. |
| **Q16** | **(B)** | $\sigma(0) = \frac{1}{1 + e^0} = \frac{1}{1 + 1} = \mathbf{0.50}$. When the linear score is zero, the model estimates equal odds (50% probability). |
| **Q17** | **(C)** | A U-shaped residual pattern proves that residuals are systematically correlated with predictions, demonstrating that a non-linear curvature in the data was omitted by the linear model. |
| **Q18** | **(B)** | Under extreme imbalance, False Positive Rate in ROC-AUC has $N_{\text{neg}}$ in its denominator and barely moves when FP rises. Precision in PR-AUC has $\text{TP} + \text{FP}$ in its denominator and drops sharply. |
| **Q19** | **(B)** | Without encapsulating preprocessing in the pipeline, raw production inputs will be fed directly to the estimator without scaling or encoding, corrupting predictions. |
| **Q20** | **(B)** | Machine learning models estimate conditional expectations, not causal counterfactuals. Customer service calls are an effect of service frustration, not the cause of churn. |

---

### Self-Assessment & Competency Rubric

Score yourself based on your correct answers out of 20:

* **18 – 20 Correct (Mastery Level):** Exceptional command of supervised machine learning theory, metrics, and production engineering. Ready to architect production pipelines and lead modeling projects.
* **15 – 17 Correct (Proficient Level):** Solid conceptual understanding with minor gaps in specialized diagnostics or mathematical formulations. Ready for applied data science roles.
* **12 – 14 Correct (Developing Level):** Competent with basic workflows, but vulnerable to subtle pitfalls like leakage, metric misinterpretation, and baseline omission. Review Chapters 5, 8, and 19.
* **Below 12 Correct (Novice Level):** Re-read Chapters 1 through 15 thoroughly and execute all code cells step-by-step.
"""))

    # Chapter 21 Markdown: Final Reference Guide
    cells.append(("markdown", r"""# Chapter 21: Final Reference Guide

---

## 1. Regression vs. Classification Architecture Comparison

| Architectural Dimension | Supervised Regression | Supervised Classification |
| :--- | :--- | :--- |
| **Target Variable Type** | Continuous numerical scalar ($\mathbb{R}$ or $\mathbb{R}^+$) | Discrete categorical label ($\{0, 1\}$ or $\{C_1, \dots, C_K\}$) |
| **Model Output** | Real-valued prediction $\hat{y} \in \mathbb{R}$ | Calibrated probability $\hat{p} \in [0, 1]$ and discrete class $\hat{y}$ |
| **Baseline Estimator** | `DummyRegressor(strategy='mean')` | `DummyClassifier(strategy='most_frequent')` |
| **Standard Parametric Algorithm** | `LinearRegression`, `Ridge`, `Lasso` | `LogisticRegression` |
| **Standard Non-Parametric Model** | `DecisionTreeRegressor`, `RandomForestRegressor` | `DecisionTreeClassifier`, `RandomForestClassifier` |
| **Primary Loss Function** | Squared Error ($L_2$), Absolute Error ($L_1$), Huber | Binary Cross-Entropy / Log Loss, Hinge Loss |
| **Core Evaluation Metrics** | MAE, MSE, RMSE, $R^2$ | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC |
| **Post-Processing Step** | Clamping, inverse scaling, target re-transformation | Decision threshold selection ($\tau^*$) based on business costs |
| **Primary Diagnostic Tool** | Residual plots ($e$ vs. $\hat{y}$, residual histograms) | Confusion matrix, ROC curve, PR curve, calibration plot |

---

## 2. Evaluation Metric Selection Decision Matrix

| Problem Characteristic / Business Goal | Recommended Metric | Why This Metric Is Recommended |
| :--- | :--- | :--- |
| **Continuous Target, equal penalty for small and large errors** | **MAE** | Robust to extreme outliers; intuitive target units. |
| **Continuous Target, severe penalty for catastrophic mispredictions** | **RMSE** | Quadratic penalty on large errors; target units. |
| **Continuous Target, benchmarking against naive mean baseline** | **$R^2$ Score** | Normalized variance ratio relative to naive mean. |
| **Balanced Binary Classes, symmetric operational error costs** | **Accuracy** | Direct percentage of correct decisions. |
| **Imbalanced Classes, False Positives are expensive (Spam, Bans)** | **Precision** | Minimizes false positive alarms. |
| **Imbalanced Classes, False Negatives are catastrophic (Cancer, Fraud)** | **Recall** | Maximizes positive event capture. |
| **Imbalanced Classes, need balanced precision-recall compromise** | **F1-Score** | Harmonic mean punishing extreme imbalances. |
| **Classification, need threshold-independent ranking capability** | **ROC-AUC** | Evaluates ranking across all potential thresholds. |
| **Severe Class Imbalance ($\le 1\%$ positive prevalence)** | **PR-AUC (Avg Precision)** | Focuses exclusively on positive class fidelity. |

---

## 3. The 10 Golden Rules of Supervised Machine Learning

1. **Always establish a dummy baseline first:** If your model cannot comfortably beat predicting the mean or majority class, it provides zero utility.
2. **Never fit preprocessing on test data:** Scalers, imputers, and encoders must compute parameters strictly on training partitions.
3. **Encapsulate everything in a `Pipeline`:** Never manage standalone scalers and loose estimators in production.
4. **Freeze the test set:** The test set must be sealed until all modeling decisions, feature choices, and hyperparameter tuning are finalized.
5. **Never tune thresholds on the test set:** Optimal decision thresholds ($\tau^*$) must be calibrated on validation data.
6. **Scale features before regularizing:** Ridge and Lasso penalties treat coefficient magnitudes uniformly; unscaled features cause arbitrary penalization.
7. **Always check class distributions:** Never trust accuracy alone on imbalanced datasets.
8. **Inspect individual errors:** Aggregate metrics hide critical subgroup vulnerabilities; audit your worst residuals and misclassifications.
9. **Never confuse predictive association with causality:** A model conditional expectation $E[Y|X]$ does not prove that changing $X$ will change $Y$.
10. **Prefer simplicity until complexity proves its value:** Start with linear models and simple trees; only deploy complex ensembles if cross-validated performance margins clearly justify operational costs.

---

## 4. Production-Ready End-to-End Pipeline Template

```python
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

# 1. Split Data
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev)

# 2. Build Pipeline
num_cols = ['feature1', 'feature2']
cat_cols = ['category1']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
])

pipeline = Pipeline([
    ('prep', preprocessor),
    ('model', LogisticRegression(random_state=42))
])

# 3. Cross-Validate on Dev
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, X_dev, y_dev, cv=cv, scoring='roc_auc')
print(f"CV ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

# 4. Fit & Select Threshold on Val
pipeline.fit(X_train, y_train)
val_probs = pipeline.predict_proba(X_val)[:, 1]
# ... calibrate optimal threshold tau* on val ...

# 5. Final Evaluation on Untouched Test (ONCE)
test_probs = pipeline.predict_proba(X_test)[:, 1]

# 6. Serialize Complete Artifact
joblib.dump(pipeline, "production_pipeline.joblib")
```

---

## 5. Suggested Portfolio Extensions
To showcase professional machine learning mastery on GitHub or in interviews, consider extending these foundations into full projects:
1. **Automated Valuation Model (AVM) with Spatial Features:** Ingest real-world housing data (e.g., King County Housing or Ames Housing), engineer spatial distances to transit hubs, and build a containerized FastAPI endpoint with model monitoring.
2. **End-to-End Customer Retention System:** Train an ensemble classifier on telecom churn data, calibrate probabilities using Platt Scaling (`CalibratedClassifierCV`), build a cost-utility threshold optimizer, and build an interactive Streamlit dashboard.
3. **Medical Diagnostic Risk Triage System:** Construct a leakage-safe diagnostic model on clinical records using `GroupKFold` by patient, optimize for high recall, and generate automated Model Cards and subgroup fairness audits.
4. **Drift Detection & Automated Retraining Harness:** Deploy a pipeline alongside an automated drift detection engine that computes population stability index (PSI) and Kolmogorov-Smirnov statistics, triggering retraining when data drifts.

---

## 6. Preview of Week 10 Day 61: Advanced Regression Algorithms

Now that you have mastered the conceptual and empirical foundations of supervised learning, Day 61 initiates the next major phase of the curriculum: **In-Depth Regression Algorithms**.

In Day 61, we will delve deep into:
1. **Mathematical Derivation of Ordinary Least Squares:** Vector calculus derivations, geometric projections onto column spaces, and the hat matrix ($\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$).
2. **Analytical vs. Iterative Optimization:** Closed-form normal equations vs. Batch Gradient Descent, Stochastic Gradient Descent (SGD), and Mini-Batch SGD.
3. **Gauss-Markov Theorem & Hypothesis Testing:** Rigorous proof of BLUE, standard errors of coefficients, $t$-statistics, $p$-values, and confidence intervals.
4. **Comprehensive Diagnostic Suite:** Durbin-Watson tests for autocorrelation, Breusch-Pagan tests for heteroscedasticity, Cook's Distance for leverage points, and Variance Inflation Factor (VIF) for multicollinearity.
5. **Polynomial and Spline Regression:** Capturing complex non-linear relationships using basis expansions and piecewise polynomial splines without losing linear interpretability.

*Congratulations on completing Day 60! You have successfully established the foundational bridge from data preparation to rigorous predictive modeling.*
"""))

    return cells
