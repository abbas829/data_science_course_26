"""
part14_interview_cheatsheets_exam.py
Chapter 20 Parts D, E, & F: Interview Questions, Cheat Sheets, and Final Mastery Examination
Includes 40 comprehensive interview questions with detailed senior-level answers,
8 Markdown cheat sheets, and a 20-question mastery examination with solutions & self-assessment.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 20 Part D: 40 Interview Questions (1 to 20)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Part D: 40 Senior Data Science Interview Questions & Answers

#### Foundational to Intermediate (Questions 1–20)

1. **Q: What is data leakage and why is it more dangerous than ordinary overfitting?**
   *A:* Overfitting degrades validation scores, making poor generalization obvious before deployment. Data leakage artificially inflates validation and test scores because the model has access to information it will not have in production. It goes undetected in development and fails catastrophically in production.

2. **Q: How does `ColumnTransformer` prevent preprocessing leakage compared to manual Pandas operations?**
   *A:* Manual Pandas operations often compute summary statistics ($\mu, \sigma$, medians, quantiles) across the whole DataFrame prior to splitting. `ColumnTransformer` binds transformers into Scikit-Learn's estimator API, ensuring `.fit()` is executed strictly on the training partition within each cross-validation fold.

3. **Q: What does `handle_unknown='ignore'` do in `OneHotEncoder`?**
   *A:* By default, `handle_unknown='error'`, which crashes inference if a previously unseen categorical level appears. Setting `'ignore'` causes the encoder to output an all-zero vector for unseen categories, ensuring zero-downtime inference.

4. **Q: Why is `StandardScaler` inappropriate for features with heavy outlier contamination?**
   *A:* The sample mean $\mu$ and standard deviation $\sigma$ are non-robust statistics with a breakdown point of $0\%$. A single extreme outlier drastically inflates $\sigma$, compressing the majority of normal feature values into a tight cluster near zero. `RobustScaler` (using median and IQR) has a breakdown point of $50\%$.

5. **Q: Explain the difference between `StratifiedKFold` and `GroupKFold`.**
   *A:* `StratifiedKFold` ensures that the target class distribution (e.g. 10% positive) is preserved across all folds. `GroupKFold` ensures that no entity group (e.g., customer or patient ID) appears in both training and validation folds.

6. **Q: When would you use `StratifiedGroupKFold`?**
   *A:* When your dataset has both repeated entity groups (requiring group isolation) and severe target class imbalance (requiring stratification). It attempts to optimize group segregation while keeping class ratios constant across folds.

7. **Q: Why does random train/test splitting fail on time-series data?**
   *A:* Random splitting violates temporal causality. Future records are placed in the training set to predict historical records in the test set (lookahead bias), understating error because models benefit from unearned knowledge of future trends.

8. **Q: What is target leakage? Give a real-world banking example.**
   *A:* Target leakage occurs when a feature directly proxies or encodes the target label because it was recorded downstream after the event occurred. Example: `collections_agency_referral_date` in loan default prediction—this timestamp is only populated after an account has already defaulted.

9. **Q: Why should SMOTE or random oversampling never be performed before train/test splitting?**
   *A:* SMOTE creates synthetic samples by interpolating between nearest neighbors. If applied pre-split, synthetic points generated from test-set minority instances will be placed in the training set, causing synthetic duplicates of test instances to leak into training.

10. **Q: What is the purpose of `SimpleImputer(add_indicator=True)`?**
    *A:* It appends a binary indicator column marking whether each value was originally missing. In many operational datasets, missingness is Missing Not at Random (MNAR), meaning the act of omitting a field is itself predictive.

11. **Q: Explain why accuracy is a flawed metric for imbalanced classification.**
    *A:* If positive events represent 1% of transactions, a model predicting class 0 for every instance achieves 99% accuracy while detecting zero positive cases (Recall = 0.0).

12. **Q: What is the mathematical definition of Precision and Recall?**
    *A:* $\text{Precision} = \frac{TP}{TP + FP}$ (purity of positive alerts). $\text{Recall} = \frac{TP}{TP + FN}$ (coverage of actual positives).

13. **Q: How does the $F_1$-score balance Precision and Recall?**
    *A:* The $F_1$-score is their harmonic mean: $2 \frac{P \cdot R}{P + R}$. The harmonic mean punishes extreme divergence: if either Precision or Recall approaches 0, $F_1$ collapses to 0.

14. **Q: Why is ROC-AUC insensitive to class imbalance, and why can that be problematic?**
    *A:* ROC-AUC plots $TPR$ against $FPR = \frac{FP}{FP + TN}$. When $TN$ is massive, large spikes in $FP$ produce tiny increases in $FPR$. A model can have an ROC-AUC of 0.95 while having a precision of only 5%.

15. **Q: What is PR-AUC (Average Precision), and when is it preferred over ROC-AUC?**
    *A:* PR-AUC calculates the area under the Precision-Recall curve. It focuses exclusively on the minority positive class without being inflated by true negatives, making it preferred for rare events (<5% prevalence).

16. **Q: What is Balanced Accuracy?**
    *A:* $\frac{1}{2}(\text{Sensitivity} + \text{Specificity})$. It gives equal weight to accuracy on the positive class and accuracy on the negative class. A trivial constant-class guesser always scores 0.50.

17. **Q: Why is the default classification threshold of 0.5 rarely optimal in commercial applications?**
    *A:* 0.5 assumes symmetric misclassification costs ($Cost(FN) = Cost(FP)$). In fraud, credit default, and healthcare, False Negatives are substantially more costly than False Positives, requiring a lower threshold to capture more positive cases.

18. **Q: On which dataset partition should the operating probability threshold be chosen?**
    *A:* On the **Validation Set**, never the Test Set. The threshold is an empirical hyperparameter; tuning it on the test set causes test-set overfitting.

19. **Q: What is the difference between `cross_val_score` and `cross_validate` in Scikit-Learn?**
    *A:* `cross_val_score` evaluates a single metric string. `cross_validate` evaluates multiple metrics simultaneously and returns train scores, fit times, and score times.

20. **Q: How do you perform feature selection without data leakage inside cross-validation?**
    *A:* Wrap the feature selector (e.g., `SelectKBest` or `RFECV`) as an explicit step inside a Scikit-Learn `Pipeline` ahead of the estimator. The selector is fitted strictly on the training folds.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Markdown - Interview Questions 21 to 40 (Senior Level)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""#### Advanced to Senior Level (Questions 21–40)

21. **Q: What is Nested Cross-Validation and when is it required?**
    *A:* Nested CV has an outer loop to estimate generalization error and an inner loop to tune hyperparameters. It is required when the dataset is small and hyperparameter optimization might overfit a single validation partition.

22. **Q: What is Target Encoding Leakage, and how does Scikit-Learn's `TargetEncoder` prevent it?**
    *A:* Replacing a category with the target mean computed across the full dataset causes the category value to encode the row's own label. Scikit-Learn's `TargetEncoder` uses out-of-fold cross-fitting (`cv=5`) to compute encodings out-of-sample and applies Bayesian smoothing toward the global prior.

23. **Q: Explain how to derive the optimal decision threshold $T^*$ using a business cost matrix.**
    *A:* For binary classes with costs $C_{FN}$ and $C_{FP}$, the expected loss is minimized when the probability threshold satisfies:
    $$T^* = \frac{C_{FP}}{C_{FN} + C_{FP}}$$

24. **Q: What is Permutation Feature Importance, and why is it superior to MDI (Mean Decrease in Impurity)?**
    *A:* MDI measures Gini impurity decrease in-sample on the training set and is heavily biased toward high-cardinality features. Permutation importance permutes a column on held-out validation data and measures the actual drop in validation performance.

25. **Q: Can Permutation Importance establish causal relationships between features and the target?**
    *A:* **No.** It measures predictive association within the observed joint distribution $P(X, Y)$. Correlation does not imply causation; manipulating a high-importance feature will not necessarily alter the target.

26. **Q: What is Training-Serving Skew and what are its three most common causes?**
    *A:* Differences in performance or behavior between development training and production inference. Causes: (1) training on batch historical tables while inference runs on live APIs, (2) discrepancies between Python offline code and production SQL/Java transformations, and (3) distribution drift over time.

27. **Q: Why must a full `Pipeline` rather than just the trained estimator be serialized with `joblib`?**
    *A:* If only the estimator is saved, production services must duplicate data imputation, scaling, and categorical encoding manually, leading to train-serving skew and runtime crashes on unscaled data.

28. **Q: How do you monitor production models when ground-truth labels take 6 months to arrive?**
    *A:* Monitor input features and model outputs rather than labels: (1) feature drift via Two-Sample Kolmogorov-Smirnov tests or PSI, (2) missing value rates, and (3) prediction distribution drift ($P(\hat{Y}=1)$).

29. **Q: What is the Two-Sample Kolmogorov-Smirnov (KS) test in model monitoring?**
    *A:* A non-parametric test comparing the empirical cumulative distribution functions of a feature in baseline training vs production. If $p < 0.01$ and KS statistic $> 0.05$, significant covariate shift is detected.

30. **Q: Explain Population Stability Index (PSI) and how to interpret its values.**
    *A:* $PSI = \sum (Actual_i - Expected_i) \ln(Actual_i / Expected_i)$ across binned intervals. $PSI < 0.1$ indicates no shift; $0.1 \le PSI < 0.25$ indicates moderate shift; $PSI \ge 0.25$ indicates significant distribution shift requiring retraining.

31. **Q: What is an AS-OF (Point-in-Time) Join and why is it essential for feature stores?**
    *A:* An AS-OF join matches event timestamp $T_0$ to the most recent feature record timestamp $T_{\text{feat}} \le T_0$, guaranteeing that feature updates occurring after $T_0$ are never joined to historical event rows.

32. **Q: What is Lookahead Bias in rolling window features, and how do you prevent it?**
    *A:* Occurs when a 30-day rolling aggregate includes the transaction occurring at the current timestamp $T_0$. Prevented by calling `.shift(1)` before applying `.rolling()`.

33. **Q: What is Adversarial Validation?**
    *A:* Label training data as 0 and test data as 1, drop original labels, and train a classifier to distinguish train from test. If the classifier achieves ROC-AUC $\approx 0.50$, train and test distributions match; if ROC-AUC is high, significant covariate shift exists.

34. **Q: How does `HistGradientBoostingClassifier` handle missing values natively without an imputer?**
    *A:* During training, at each split, missing values are assigned to whichever child node maximizes the split gain. At inference, missing values follow the learned missingness direction automatically.

35. **Q: Why does saving a pipeline with `pickle` or `joblib` present security risks?**
    *A:* Pickle files execute arbitrary Python bytecode upon deserialization. Loading an unvetted pickle file can allow remote code execution. Models should be signed with cryptographic hashes (SHA-256).

36. **Q: Explain the difference between Covariate Shift and Concept Drift.**
    *A:* Covariate Shift: input distribution $P(X)$ changes while conditional probability $P(Y \mid X)$ remains unchanged. Concept Drift: the underlying relationship $P(Y \mid X)$ changes (e.g. consumer spending patterns change after high inflation).

37. **Q: What is probability calibration (Platt Scaling vs Isotonic Regression), and why is it necessary?**
    *A:* Some models (e.g., SVMs, naive Bayes, deep trees) output distorted probabilities that rank well (high ROC-AUC) but do not reflect true frequencies. Calibration maps raw outputs to true probabilities so an 80% score occurs 80% of the time.

38. **Q: In an imbalanced problem, why might `class_weight='balanced'` be preferred over threshold tuning?**
    *A:* They can be combined, but `class_weight='balanced'` directly modifies the loss function during optimization, forcing the gradient descent or tree split finder to focus on minority instances during tree construction.

39. **Q: What is an embargo period in temporal cross-validation?**
    *A:* A buffer period immediately following a test window where training samples are removed to prevent post-event autocorrelation from leaking into training folds.

40. **Q: You inspect a candidate pipeline and notice an ROC-AUC of 0.999. What are your immediate diagnostic steps?**
    *A:* (1) Inspect feature importance for single-feature dominance; (2) Check data dictionary for post-event target leakage fields; (3) Verify entity and temporal isolation between train and test; (4) Check for duplicate rows; (5) Review the correlation matrix between candidate features and $y$.
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Markdown - Chapter 20 Part E: 8 Comprehensive Cheat Sheets
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Part E: 8 Comprehensive Markdown Cheat Sheets

#### Cheat Sheet 1: Common Splitting Strategies
| Strategy | Scikit-Learn Class | Primary Assumption | Failure Risk if Violated |
| :--- | :--- | :--- | :--- |
| **Random Split** | `train_test_split(shuffle=True)` | Independent, identically distributed records | Severe leakage if entities or time dependencies exist |
| **Stratified Split** | `StratifiedKFold`, `train_test_split(stratify=y)` | Single records, severe target imbalance | Rare target class absent or distorted across folds |
| **Group-Based Split** | `GroupShuffleSplit`, `GroupKFold` | Repeated observations per entity | Entity leakage: memorizing customer/patient baseline |
| **Time-Based Split** | `TimeSeriesSplit`, date cutoff | Sequential, non-stationary temporal events | Lookahead bias: using future trends to predict history |

---

#### Cheat Sheet 2: The 10 Leakage Archetypes & Prevention
| Leakage Type | Root Cause | Preventive Control |
| :--- | :--- | :--- |
| **Target Leakage** | Feature populated downstream after target event | Verify availability at prediction point $T_0$; drop post-event columns |
| **Preprocessing Leakage** | Fitting scalers/imputers on full dataset | Encapsulate transforms inside `Pipeline` / `ColumnTransformer` |
| **Group Leakage** | Entity records split across train and test | Partition strictly with `GroupShuffleSplit` on entity ID |
| **Temporal Leakage** | Shuffling temporal sequences | Use chronological cutoffs; apply `.shift(1)` to rollings |
| **Duplicate Leakage** | Re-ingested duplicate records across splits | Deduplicate by primary key before splitting |
| **Feature-Selection Leakage** | Selecting top features on full dataset | Place `SelectKBest` or `RFE` inside cross-validation pipeline |
| **Target-Encoding Leakage** | Naive `groupby().mean()` across dataset | Use `TargetEncoder(cv=5, smooth='auto')` |
| **Resampling Leakage** | Applying SMOTE before splitting | Only resample inside training folds or use `class_weight='balanced'` |
| **Threshold Snooping** | Selecting operating threshold on test data | Select threshold strictly on Validation set |
| **Test Set Tuning** | Iteratively optimizing hyperparameters on test set | Freeze test set until final pipeline is locked |

---

#### Cheat Sheet 3: Scikit-Learn Preprocessing Tools
| Transformer | Purpose | Key Parameters |
| :--- | :--- | :--- |
| `SimpleImputer` | Missing value replacement | `strategy='median'`, `strategy='constant'`, `add_indicator=True` |
| `StandardScaler` | Zero-mean, unit-variance scaling | `with_mean=True`, `with_std=True` |
| `RobustScaler` | Outlier-resilient median/IQR scaling | `quantile_range=(25.0, 75.0)` |
| `OneHotEncoder` | Categorical encoding | `handle_unknown='ignore'`, `sparse_output=False` |
| `TargetEncoder` | Regularized target mean encoding | `cv=5`, `smooth='auto'` |
| `TfidfVectorizer` | Text tokenization & IDF weighting | `max_features=100`, `stop_words='english'` |

---

#### Cheat Sheet 4: Pipeline Architectural Patterns
```python
# Pattern: Mixed-Type ColumnTransformer + Estimator Pipeline
preprocessor = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scale', RobustScaler())]), num_cols),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='Missing')), 
                      ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_cols)
], remainder='drop')

pipeline = Pipeline([
    ('prep', preprocessor),
    ('model', HistGradientBoostingClassifier(random_state=42))
])
```

---

#### Cheat Sheet 5: Classification Metrics Decision Matrix
| Metric | Formula | Best Used When... | Major Blind Spot |
| :--- | :--- | :--- | :--- |
| **Accuracy** | $\frac{TP+TN}{Total}$ | Classes are perfectly balanced | Deceptive under class imbalance |
| **Precision** | $\frac{TP}{TP+FP}$ | False Positives are expensive (spam, marketing) | Ignores False Negatives |
| **Recall** | $\frac{TP}{TP+FN}$ | False Negatives are critical (fraud, disease) | Ignores False Positives |
| **Balanced Acc** | $\frac{1}{2}(TPR+TNR)$ | Imbalanced target, equal importance to both classes | Does not reflect business dollar loss |
| **ROC-AUC** | $\int TPR d(FPR)$ | Evaluating global ranking ability across thresholds | Inflated by large True Negative pool |
| **PR-AUC** | $\int P d(R)$ | Rare positive class (<5% prevalence) | Baseline equals class prevalence |

---

#### Cheat Sheet 6: Cross-Validation Methods Comparison
| Method | Preserves Order? | Preserves Groups? | Preserves Class Proportions? |
| :--- | :--- | :--- | :--- |
| `KFold` | No | No | No |
| `StratifiedKFold` | No | No | **Yes** |
| `GroupKFold` | No | **Yes** | No |
| `StratifiedGroupKFold` | No | **Yes** | **Yes** |
| `TimeSeriesSplit` | **Yes** | No | No |

---

#### Cheat Sheet 7: Model-Selection Rules
1. **Always Establish a Dummy Baseline:** Benchmark against `DummyClassifier(strategy='most_frequent')`.
2. **Start with Interpretable Linear Models:** Train `LogisticRegression` before gradient boosting.
3. **Align Metric with Cost:** Optimize thresholds using financial loss matrices, not arbitrary 0.5 cutoffs.
4. **Prefer Robust Ensembles for Tabular Data:** Gradient boosting (`HistGradientBoostingClassifier`, LightGBM) handles non-linearities and missing values robustly.
5. **Check Calibration:** Verify that predicted probabilities reflect empirical frequencies.

---

#### Cheat Sheet 8: Production Readiness Checklist
- [ ] Schema validation implemented on input payloads.
- [ ] Leakage features quarantined and dropped at ingestion.
- [ ] Categorical encoders configured with `handle_unknown='ignore'`.
- [ ] Numerical imputers and scalers encapsulated inside `Pipeline`.
- [ ] Operating threshold optimized on Validation set.
- [ ] Single final evaluation performed on locked Test set.
- [ ] Pipeline serialized as a unified `.joblib` artifact with SHA-256 hash.
- [ ] Drift monitoring implemented (Two-Sample KS test / PSI).
"""))

    # -------------------------------------------------------------------------
    # Cell 4: Markdown - Chapter 20 Part F: Final Mastery Exam (20 Questions)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### Part F: Final Mastery Examination (20 Questions)

Test your end-to-end understanding. Answer all 20 questions before reviewing the solutions below.

1. An engineer scales features using `StandardScaler` across all 50,000 rows, then performs 5-fold cross-validation. What type of leakage occurred?
2. If loan defaults represent 5% of your dataset, what is the accuracy of a model that always predicts zero defaults?
3. A bank underwriter flags high-risk accounts. If missing a default costs \$4,000 and rejecting a good applicant costs \$200, what is the theoretical optimal probability cutoff threshold?
4. In `ColumnTransformer`, what is the effect of setting `remainder='drop'`?
5. Why must text vectorizers like `TfidfVectorizer` be fitted strictly on `X_train`?
6. When predicting hospital patient readmission with multiple visits per patient, which Scikit-Learn splitter must be used?
7. What is the fundamental difference between Covariate Shift and Concept Drift?
8. In a 3-way partition (Train, Validation, Test), how many times should the Test set be evaluated?
9. Why does `OneHotEncoder(handle_unknown='ignore')` output an all-zero vector for a new category instead of raising an error?
10. If an ensemble model achieves an ROC-AUC of 0.999 on a financial credit dataset, what should be your immediate hypothesis?
11. How does `GroupShuffleSplit` differ from `GroupKFold`?
12. Why does applying SMOTE to the whole dataset before splitting produce deceptively high test scores?
13. What is the breakdown point of `StandardScaler` vs `RobustScaler`?
14. In computing 30-day customer transaction volume, why is `.shift(1)` required before `.rolling()`?
15. What metric should be used instead of ROC-AUC when evaluating a fraud model with 0.05% positive prevalence?
16. How does Permutation Feature Importance overcome the cardinality bias of tree MDI importance?
17. What statistical test can be used to monitor numerical feature distribution drift in production?
18. What risk is introduced by serializing Python models with `pickle` or `joblib`?
19. What is the purpose of an AS-OF join in a machine learning feature store?
20. In Scikit-Learn's `TargetEncoder`, how is target leakage prevented during training?

---

### Mastery Examination Solutions & Explanations

1. **Preprocessing Leakage:** Global $\mu$ and $\sigma$ incorporated information from validation folds.
2. **95% Accuracy:** ($47,500 / 50,000$).
3. **$T^* \approx 0.0476$:** $T^* = \frac{200}{4000 + 200} = \frac{200}{4200} \approx 0.0476$.
4. Discards all unspecified columns, safely removing IDs, timestamps, and unvetted features.
5. Prevents vocabulary and IDF weights from holdout documents from contaminating the training space.
6. `GroupKFold` or `GroupShuffleSplit` on `patient_id`.
7. Covariate Shift is a change in $P(X)$; Concept Drift is a change in the conditional mapping $P(Y \mid X)$.
8. **Exactly once**, at the conclusion of the project after the pipeline and operating threshold are frozen.
9. An all-zero vector indicates that none of the training categories are active, avoiding an unhandled runtime exception.
10. Severe target leakage or entity contamination across splits.
11. `GroupShuffleSplit` produces a single train/test split preserving groups; `GroupKFold` generates $K$ non-overlapping group folds.
12. Synthetic samples created by interpolating test instances are placed in the training set.
13. `StandardScaler` has a breakdown point of $0\%$; `RobustScaler` has a breakdown point of $50\%$.
14. Excludes the current transaction at $T_0$ from the historical baseline window.
15. Precision-Recall Area Under the Curve (PR-AUC / Average Precision).
16. Permutes feature values on held-out validation data, evaluating actual out-of-sample loss.
17. The Two-Sample Kolmogorov-Smirnov (KS) test or Population Stability Index (PSI).
18. Deserialization of unvetted files can execute arbitrary code (remote code execution vulnerability).
19. Matches event timestamps strictly to feature updates that occurred at or prior to $T_0$.
20. Uses internal out-of-fold cross-fitting (`cv=5`) with Bayesian smoothing toward the prior.

---

### Student Self-Assessment Checklist

Before proceeding to Day 60, verify your operational readiness:
- [ ] I can audit a raw dataset and detect missingness, invalid dates, and dirty string casing.
- [ ] I can formulate the point-in-time prediction contract ($T_0$) and identify target leakage fields.
- [ ] I can distinguish when to use Random, Stratified, Group, and Time-based splits.
- [ ] I can construct a Scikit-Learn `ColumnTransformer` with mixed numerical and categorical pipelines.
- [ ] I can benchmark candidate models against a `DummyClassifier` baseline.
- [ ] I can tune an operating decision threshold using an asymmetric business cost matrix.
- [ ] I can evaluate models using PR-AUC, Balanced Accuracy, and Confusion Matrices.
- [ ] I can inspect features using validation-set Permutation Importance.
- [ ] I can serialize a complete pipeline with `joblib` and score raw input payloads with schema validation.
- [ ] I can implement basic distribution drift detection using the Two-Sample KS test.
"""))

    return cells
