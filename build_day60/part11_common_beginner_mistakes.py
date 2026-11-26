"""
part11_common_beginner_mistakes.py
Chapter 19: Common Beginner Mistakes in Supervised Machine Learning
"""

def get_cells():
    cells = []
    
    # Chapter 19 Markdown: Introduction
    cells.append(("markdown", r"""# Chapter 19: Common Beginner Mistakes

In applied machine learning engineering, catastrophic failures rarely stem from mathematical inability to understand algorithms. Instead, failures almost universally result from procedural mistakes: invalid evaluation frameworks, subtle data leakages, inappropriate metric selection, or conflating statistical correlation with real-world causality.

Below are **20 classic beginner mistakes**, complete with diagnoses, concrete flawed examples, and production-grade corrections.

---

### Mistake 1: Training Without a Baseline
* **The Problem:** Training a complex model (e.g., Random Forest or Neural Network) and celebrating an accuracy score without knowing what a trivial heuristic achieves.
* **Flawed Practice:** Fitting a classifier on a 96% majority dataset, achieving 95% accuracy, and believing the model is ready for deployment.
* **Better Approach:** Always fit `DummyClassifier(strategy='most_frequent')` or `DummyRegressor(strategy='mean')` first. A model that cannot convincingly beat the baseline provides negative business value.

---

### Mistake 2: Using the Wrong Target Variable or Target Format
* **The Problem:** Predicting a post-event metric or using an un-transformed target with heavy skew, or failing to align target timestamps with feature generation windows.
* **Flawed Practice:** Predicting raw total revenue when 90% of customers spend \$0 and 0.1% spend \$100,000 without log-transforming or segmenting.
* **Better Approach:** Audit the target distribution, apply appropriate log or Box-Cox transformations for skewed regression targets, or formulate a two-stage hurdle model.

---

### Mistake 3: Confusing Regression with Classification
* **The Problem:** Treating an ordered continuous quantity as discrete classes (or vice versa), losing numerical distance information.
* **Flawed Practice:** Rounding house prices to the nearest \$100k and treating them as 10 distinct classes with cross-entropy loss, where predicting \$400k for a \$500k house is penalized the same as predicting \$1,000,000!
* **Better Approach:** Use regression (squared/absolute error loss) whenever target values represent measurable numerical quantities where distance between errors matters.

---

### Mistake 4: Relying Exclusively on Accuracy for Imbalanced Classes
* **The Problem:** In a fraud detection dataset with 1% fraud, predicting all zeros achieves 99.0% accuracy while failing to detect a single fraudulent transaction.
* **Flawed Practice:**
```python
# FLAWED: Optimizing accuracy on 99:1 imbalanced dataset
score = accuracy_score(y_true, y_pred)  # Returns 0.99, model is useless
```
* **Better Approach:** Use Precision, Recall, F1-Score, PR-AUC, and cost-weighted utility matrices:
```python
# CORRECT: Evaluate PR-AUC and Recall
pr_auc = average_precision_score(y_true, y_prob)
rec = recall_score(y_true, y_pred)
```

---

### Mistake 5: Ignoring Target Leakage (Future Information Leakage)
* **The Problem:** Including features in the training matrix that are only created *after* the target event has occurred or that serve as a direct proxy for the target.
* **Flawed Practice:** Including `refund_processed_date` or `cancellation_survey_score` as features to predict whether a customer will cancel their subscription.
* **Better Approach:** Formulate a strict temporal cut-off line $t_{\text{pred}}$. Features may only aggregate historical information available strictly *prior* to $t_{\text{pred}}$.

---

### Mistake 6: Fitting Preprocessing Transformers on the Full Dataset Before Splitting
* **The Problem:** Computing scaler parameters ($\mu, \sigma$) or imputer medians using the complete dataset before train/test splitting.
* **Flawed Practice:**
```python
# FLAWED: Preprocessing leakage
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Uses test data mean/variance!
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```
* **Better Approach:** Fit transformers *exclusively* on the training partition inside a `Pipeline`:
```python
# CORRECT: Fit only on training data
pipe = Pipeline([('scaler', StandardScaler()), ('model', Ridge())])
pipe.fit(X_train, y_train)
```

---

### Mistake 7: Repeatedly Checking Test Set Performance During Tuning
* **The Problem:** Modifying hyperparameters, engineering new features, or changing algorithms based on test set scores.
* **Flawed Practice:** Looking at test accuracy, changing tree `max_depth` from 5 to 7, seeing test accuracy rise by 1%, and choosing 7. This is **test-set snooping**.
* **Better Approach:** Maintain a strict triple split (Train / Validation / Test) or use Cross-Validation on the development partition. The test set must be evaluated **exactly once** at the very end of the project.

---

### Mistake 8: Choosing Evaluation Metrics Disconnected from Business Costs
* **The Problem:** Optimizing for default technical metrics (e.g., $R^2$ or accuracy) when the business consequences of false positives and false negatives are vastly asymmetric.
* **Flawed Practice:** Setting classification threshold $\tau = 0.50$ when a missed cancer diagnosis (FN) results in death, while a follow-up biopsy (FP) costs \$200.
* **Better Approach:** Quantify the dollar or utility cost matrix $C(FP)$ and $C(FN)$, and tune decision thresholds on validation data to minimize total expected business loss.

---

### Mistake 9: Misinterpreting $R^2$ as "Percentage of Variance Explained" on Unseen Data
* **The Problem:** Assuming $R^2$ is always between 0 and 1, or believing a high training $R^2$ proves a model makes accurate real-world predictions.
* **Flawed Practice:** Fitting an unconstrained polynomial regression with $R^2_{\text{train}} = 0.99$, and assuming it will explain 99% of future market variance.
* **Better Approach:** On validation/test sets, $R^2$ measures relative squared error against the validation mean and can be negative ($R^2 < 0$), signaling that the model performs worse than predicting the mean!

---

### Mistake 10: Assuming 100% Training Accuracy Means a Great Model (Overfitting)
* **The Problem:** Evaluating the model solely on the training data used to fit it.
* **Flawed Practice:** Training an unpruned decision tree with `max_depth=None`, observing 100% training accuracy, and shipping it to production.
* **Better Approach:** Always track the generalization gap ($\text{Score}_{\text{train}} - \text{Score}_{\text{val}}$). A large gap is the classic signature of severe variance and memorization.

---

### Mistake 11: Using Inappropriate Splitting Strategies for Grouped or Temporal Data
* **The Problem:** Applying naive `train_test_split` to time-series data or clustered repeated-measures data (e.g., multiple medical records per patient).
* **Flawed Practice:** Splitting 10 ECG recordings from the same patient across both training and test sets. The model simply memorizes the patient's heart anatomy.
* **Better Approach:** Use `GroupKFold` or `GroupShuffleSplit` for patient/entity grouping, and chronological cutoff or `TimeSeriesSplit` for temporal datasets.

---

### Mistake 12: Silently Dropping Missing Values Without Auditing Missingness Mechanisms
* **The Problem:** Running `df.dropna()` without understanding *why* data is missing.
* **Flawed Practice:** Dropping 40% of observations because the optional field `high_net_worth_assets` was empty, introducing massive survivorship and selection bias.
* **Better Approach:** Audit missingness patterns. Use `SimpleImputer` or `IterativeImputer` with missingness indicator flags (`MissingIndicator`), and differentiate MCAR, MAR, and MNAR.

---

### Mistake 13: Forgetting to Scale Features for Scale-Sensitive Models
* **The Problem:** Fitting regularized linear models (`Ridge`, `Lasso`), logistic regression, or support vector machines on unstandardized variables.
* **Flawed Practice:** Training `Ridge(alpha=10)` where feature $x_1$ is salary (\$100,000) and $x_2$ is age (35 years). The penalty crushes $x_2$'s coefficient simply due to its unit scale.
* **Better Approach:** Always prepend `StandardScaler()` or `RobustScaler()` in front of distance-based and regularized estimators.

---

### Mistake 14: Misinterpreting Regression Coefficients as Causal Effects
* **The Problem:** Assuming that because feature $x_j$ has a positive coefficient $\beta_j > 0$, intervening to increase $x_j$ will cause $y$ to increase.
* **Flawed Practice:** Observing that customers who make 5 support calls churn more often, and concluding the business should disconnect the support phone lines to reduce churn!
* **Better Approach:** Recognize that machine learning models capture observational conditional expectations $E[Y|X]$, not causal counterfactuals $E[Y|\text{do}(X)]$. Use causal inference frameworks (DAGs, instrumental variables, randomized A/B tests) to guide policy changes.

---

### Mistake 15: Overcomplicating the Model Architecture Prematurely
* **The Problem:** Jumping straight to deep neural networks, complex stacking ensembles, or gradient boosting before testing a simple linear baseline.
* **Flawed Practice:** Spending 3 weeks tuning an XGBoost model that scores $R^2 = 0.88$, when Ordinary Least Squares achieves $R^2 = 0.87$ in 5 milliseconds with full explainability.
* **Better Approach:** Follow the law of parsimony (Occam's Razor). Start with simple, interpretable baselines; only adopt complexity if the cross-validated performance margin clearly justifies the latency and maintenance costs.

---

### Mistake 16: Tuning Too Many Hyperparameters Simultaneously Without Strategy
* **The Problem:** Setting up an exhaustive 10-parameter grid search with 50,000 candidate combinations, causing hours of redundant computation.
* **Flawed Practice:**
```python
# FLAWED: Combinatorial explosion
param_grid = {'n_estimators': [50, 100, 200], 'max_depth': range(1, 20), 'min_samples_split': range(2, 20)}
# 3 * 19 * 18 = 1026 combinations * 5 folds = 5,130 fits!
```
* **Better Approach:** Use `RandomizedSearchCV` or Bayesian Optimization (Optuna), focusing on the 2 or 3 most influential hyperparameters (e.g., `learning_rate` and `max_depth`).

---

### Mistake 17: Reporting Cross-Validation Score as Final Test Performance
* **The Problem:** Treating `grid_search.best_score_` as the unbiased estimate of production performance.
* **Flawed Practice:** Claiming in a client presentation that the model will achieve 92% ROC-AUC in production because `best_score_` was 0.92.
* **Better Approach:** Cross-validation on the development set is used to *select* hyperparameters. The chosen model must be evaluated on the frozen, held-out test set to produce the final unbiased estimate.

---

### Mistake 18: Failing to Examine Individual Prediction Errors and Residuals
* **The Problem:** Looking only at aggregate summary statistics (RMSE, Accuracy) without inspecting where the model fails.
* **Flawed Practice:** Shipping a credit model with 94% accuracy, completely unaware that it rejects 100% of applicants from a specific zip code due to residual bias.
* **Better Approach:** Perform systematic error audits: inspect the top 1% worst prediction errors, analyze residual plots for heteroscedasticity, and audit false positives/negatives across demographic subgroups.

---

### Mistake 19: Saving the Estimator Separately from Preprocessing Transformers
* **The Problem:** Serializing only the model weights (`joblib.dump(model)`) and writing custom ad-hoc preprocessing code in the production API.
* **Flawed Practice:**
```python
# FLAWED: Fragmented deployment
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(model, 'model.pkl')
# In production: Someone forgets to apply the scaler, leading to silent prediction corruption!
```
* **Better Approach:** Always encapsulate preprocessing and modeling inside an atomic Scikit-learn `Pipeline` and serialize the entire pipeline as a single artifact.

---

### Mistake 20: Conflating Statistical Association with Real-World Causation in Decision-Making
* **The Problem:** Advising business executives to execute business interventions based on feature importances or linear coefficients.
* **Flawed Practice:** Telling a retail client that because customer account age has the highest feature importance in a churn model, giving everyone fake 5-year account status will prevent churn.
* **Better Approach:** Clearly document that supervised models answer: *"Given current observational conditions, what is the most likely target value?"* They do NOT answer: *"If we change variable $X$, how will target $Y$ respond?"*
"""))

    return cells
