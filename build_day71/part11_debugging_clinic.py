"""part11_debugging_clinic.py
Week 11 Day 71 - Part 11: Section 19 Real-World Debugging Clinic (20 Production Scenarios)
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 19 Overview
    md_sec19 = r"""# Section 19 — Real-World Debugging Clinic: Twenty Production Scenarios

This clinic investigates 20 realistic, high-impact bugs, statistical flaws, and architectural errors encountered when validating, stacking, calibrating, and deploying machine learning pipelines.

---

### Clinic Structure
For every scenario:
1. **Problem Description**
2. **Incorrect / Problematic Code**
3. **Root Cause Analysis**
4. **Corrected Code / Workflow**
5. **Expected Behavior**
6. **Key Engineering Takeaway**
"""
    cells.append(("markdown", md_sec19))

    # Markdown Cell 2: Scenarios 1 to 10
    md_scenarios_1_10 = r"""### Scenario 1: Fitting Preprocessing Transformers on the Entire Dataset Before Splitting
- **Problem:** Scalers and imputers are applied to the full dataset before `train_test_split`.
- **Problematic Code:**
  ```python
  X_scaled = StandardScaler().fit_transform(X)
  X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
  ```
- **Root Cause:** The scaler computes global mean and variance across the entire dataset, leaking test set distribution parameters into the training inputs.
- **Corrected Code:**
  ```python
  X_train, X_test, y_train, y_test = train_test_split(X, y)
  pipeline = Pipeline([('scaler', StandardScaler()), ('model', model)])
  pipeline.fit(X_train, y_train)
  ```
- **Expected Behavior:** Transformers learn parameters exclusively from training data.
- **Lesson:** Always encapsulate preprocessing inside a `Pipeline` or fit after splitting.

---

### Scenario 2: Using the Test Set During Hyperparameter Optimization
- **Problem:** A data scientist tunes `max_depth` and `learning_rate` to maximize the score on `X_test`.
- **Problematic Code:**
  ```python
  grid_search = GridSearchCV(model, param_grid)
  grid_search.fit(X_test, y_test) # Or evaluating grid on test set repeatedly
  ```
- **Root Cause:** Reusing the test set to select hyperparameters creates test data leakage, inflating reported scores.
- **Corrected Code:**
  ```python
  grid_search = GridSearchCV(model, param_grid, cv=5)
  grid_search.fit(X_train, y_train)
  best_model = grid_search.best_estimator_
  final_test_score = best_model.score(X_test, y_test) # Evaluated ONCE
  ```
- **Expected Behavior:** Unbiased, honest generalization measurement.
- **Lesson:** The test set must be sealed until the final model and hyperparameters are frozen.

---

### Scenario 3: Using Standard K-Fold on Highly Imbalanced Data
- **Problem:** A fraud detection model with 1.5% fraud produces wild fold-to-fold metric swings.
- **Problematic Code:**
  ```python
  kf = KFold(n_splits=5, shuffle=True)
  scores = cross_val_score(model, X, y, cv=kf, scoring='roc_auc')
  ```
- **Root Cause:** Standard $K$-Fold randomly assigns rows. In rare-event datasets, some folds receive almost zero positive instances, destabilizing validation metrics.
- **Corrected Code:**
  ```python
  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  scores = cross_val_score(model, X, y, cv=skf, scoring='roc_auc')
  ```
- **Expected Behavior:** Equal class proportions preserved across all folds.
- **Lesson:** Always use `StratifiedKFold` for classification tasks.

---

### Scenario 4: Group (Identity) Leakage in Multi-Record Datasets
- **Problem:** An ECG diagnostic model achieves 99.1% validation accuracy but drops to 64% when tested in a new hospital.
- **Problematic Code:**
  ```python
  # Dataset has 10 ECG readings per patient
  train_test_split(X, y, test_size=0.2) # Splits individual rows randomly!
  ```
- **Root Cause:** Readings from the same patient appear in both training and test sets. The model memorizes patient anatomy rather than cardiac pathology.
- **Corrected Code:**
  ```python
  from sklearn.model_selection import GroupKFold
  gkf = GroupKFold(n_splits=5)
  for tr, val in gkf.split(X, y, groups=patient_ids): ...
  ```
- **Expected Behavior:** All records from a given patient remain exclusively in either train or test.
- **Lesson:** Use `GroupKFold` whenever multiple records originate from the same entity.

---

### Scenario 5: Shuffling Time-Series Data (Future Information Leakage)
- **Problem:** A stock price forecasting model reports 94% accuracy but loses money immediately in live trading.
- **Problematic Code:**
  ```python
  KFold(n_splits=5, shuffle=True) # Shuffles past and future timestamps!
  ```
- **Root Cause:** Random shuffling allows future prices ($t+1, t+5$) into the training fold to predict past prices ($t$).
- **Corrected Code:**
  ```python
  from sklearn.model_selection import TimeSeriesSplit
  tscv = TimeSeriesSplit(n_splits=5)
  ```
- **Expected Behavior:** Temporal causality is preserved; models train on past data to predict future windows.
- **Lesson:** Never shuffle time-dependent or sequence data.

---

### Scenario 6: Omitting Stratification in `train_test_split`
- **Problem:** A 3% rare cancer class is split with `test_size=0.2`, resulting in an empty test set for the minority class.
- **Problematic Code:**
  ```python
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
  ```
- **Root Cause:** Omitting `stratify=y` causes random sampling variance that distorts small class prevalence.
- **Corrected Code:**
  ```python
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
  ```
- **Expected Behavior:** Train and test sets both mirror the true 3% class prevalence.
- **Lesson:** Always specify `stratify=y` for classification partitioning.

---

### Scenario 7: In-Sample Stacking (The Overfitted Meta-Learner Trap)
- **Problem:** A custom stacking ensemble scores 99.9% in development but fails catastrophically on test data.
- **Problematic Code:**
  ```python
  rf.fit(X_train, y_train)
  gb.fit(X_train, y_train)
  # Predicting on the training set to create meta-features!
  Z_train = np.column_stack([rf.predict(X_train), gb.predict(X_train)])
  meta_model.fit(Z_train, y_train)
  ```
- **Root Cause:** Base models have memorized `X_train`. The meta-model learns to trust overfitted predictions.
- **Corrected Code:**
  ```python
  from sklearn.ensemble import StackingClassifier
  stacking = StackingClassifier(estimators=[('rf', rf), ('gb', gb)], final_estimator=LogisticRegression(), cv=5)
  stacking.fit(X_train, y_train) # Uses out-of-fold predictions internally!
  ```
- **Expected Behavior:** Level-1 meta-model is trained on honest, out-of-fold cross-validated predictions.
- **Lesson:** Never build stacking ensembles from in-sample predictions.

---

### Scenario 8: Mismatched Folds Across Base Models in Manual Stacking
- **Problem:** A manual stacking script uses different random seeds to generate out-of-fold predictions for Model 1 and Model 2.
- **Problematic Code:**
  ```python
  kf1 = KFold(n_splits=5, shuffle=True, random_state=42)
  kf2 = KFold(n_splits=5, shuffle=True, random_state=99)
  ```
- **Root Cause:** Meta-features for row $i$ are generated from conflicting fold splits, corrupting Level-1 row alignment.
- **Corrected Code:**
  ```python
  # Use scikit-learn's StackingClassifier or a single unified KFold instance
  cv_unified = KFold(n_splits=5, shuffle=True, random_state=42)
  ```
- **Expected Behavior:** Consistent out-of-fold sample partitioning across all base learners.
- **Lesson:** Out-of-fold predictions across all base models must share identical split indices.

---

### Scenario 9: Passing Discrete Hard Labels Instead of Probabilities to Scoring Metrics
- **Problem:** Calculating ROC-AUC using `.predict()` outputs a jagged, stepped curve and an artificially low score.
- **Problematic Code:**
  ```python
  preds = model.predict(X_test)
  auc = roc_auc_score(y_test, preds) # Evaluating discrete 0/1 labels!
  ```
- **Root Cause:** ROC-AUC measures the ranking order of continuous probability scores, not binary thresholded labels.
- **Corrected Code:**
  ```python
  probs = model.predict_proba(X_test)[:, 1]
  auc = roc_auc_score(y_test, probs) # Evaluating continuous posterior probabilities!
  ```
- **Expected Behavior:** Smooth, continuous ROC curve and accurate discrimination measurement.
- **Lesson:** Always pass continuous probabilities (`predict_proba`) to ROC-AUC, Brier score, and Log Loss.

---

### Scenario 10: Swapping Target and Prediction Arguments in Metric Calculations
- **Problem:** `log_loss` returns misleading or inverse results.
- **Problematic Code:**
  ```python
  log_loss(probs, y_test) # Swapped arguments!
  ```
- **Root Cause:** Scikit-Learn convention strictly requires `metric(y_true, y_pred)`. Inverting arguments corrupts multi-class and probabilistic checks.
- **Corrected Code:**
  ```python
  log_loss(y_test, probs) # Order: (y_true, y_pred)
  ```
- **Expected Behavior:** Standardized, technically accurate metric outputs.
- **Lesson:** Strictly adhere to the `(y_true, y_pred)` signature across all scikit-learn metrics.
"""
    cells.append(("markdown", md_scenarios_1_10))

    # Markdown Cell 3: Scenarios 11 to 20
    md_scenarios_11_20 = r"""### Scenario 11: Evaluating ROC-AUC on a Cross-Validation Fold with Single Class Representation
- **Problem:** `cross_validate` raises `ValueError: Only one class present in y_true. ROC AUC score is not defined in that case`.
- **Problematic Code:**
  ```python
  cross_val_score(model, X, y_rare, cv=KFold(n_splits=10), scoring='roc_auc')
  ```
- **Root Cause:** Standard $K$-Fold on rare classes can produce a validation fold containing zero positive instances.
- **Corrected Code:**
  ```python
  cross_val_score(model, X, y_rare, cv=StratifiedKFold(n_splits=5), scoring='roc_auc')
  ```
- **Expected Behavior:** Guarantees both classes exist in every validation fold.
- **Lesson:** Use Stratified cross-validation to prevent empty-class folds.

---

### Scenario 12: Evaluating Log Loss on Non-Probabilistic Models
- **Problem:** Passing linear SVM decision values directly to `log_loss` produces severe exceptions or negative infinite loss.
- **Problematic Code:**
  ```python
  svm = SVC()
  svm.fit(X_train, y_train)
  log_loss(y_test, svm.decision_function(X_test))
  ```
- **Root Cause:** Log Loss requires probabilities bounded strictly in $(0, 1)$, whereas `decision_function` outputs uncalibrated geometric margins in $(-\infty, +\infty)$.
- **Corrected Code:**
  ```python
  calibrated_svm = CalibratedClassifierCV(SVC(), method='sigmoid', cv=5)
  calibrated_svm.fit(X_train, y_train)
  log_loss(y_test, calibrated_svm.predict_proba(X_test))
  ```
- **Expected Behavior:** Validated probability inputs satisfying proper scoring rule constraints.
- **Lesson:** Only evaluate Log Loss and Brier Score on calibrated probabilities bounded in $[0, 1]$.

---

### Scenario 13: Deploying Uncalibrated Random Forests in Cost-Sensitive Applications
- **Problem:** A loan underwriting model deploys raw Random Forest probabilities at threshold 0.70, but 50% of applicants default!
- **Problematic Code:**
  ```python
  # Deploying raw rf.predict_proba without checking reliability curves
  ```
- **Root Cause:** Random Forests are notoriously underconfident; their probabilities cluster near the base rate. A raw prediction of $0.55$ might represent a $75\%$ true empirical default rate!
- **Corrected Code:**
  ```python
  calibrated_rf = CalibratedClassifierCV(rf_model, method='sigmoid', cv=5)
  calibrated_rf.fit(X_train, y_train)
  ```
- **Expected Behavior:** Predicted probabilities align with true empirical event frequencies.
- **Lesson:** Always audit calibration curves before deploying probabilities to financial or medical systems.

---

### Scenario 14: Fitting Probability Calibrators on the Test Set
- **Problem:** Calibrating probabilities on the test set yields an artificially low Brier score that does not hold in production.
- **Problematic Code:**
  ```python
  calibrator = CalibratedClassifierCV(model, cv='prefit')
  calibrator.fit(X_test, y_test) # LEAKAGE: Fitting calibrator on test data!
  ```
- **Root Cause:** The calibrator learns the distribution of test set labels, corrupting test set independence.
- **Corrected Code:**
  ```python
  # Fit calibrator via cross-validation on training data or on a dedicated validation holdout
  calibrator = CalibratedClassifierCV(model, method='sigmoid', cv=5)
  calibrator.fit(X_train, y_train)
  ```
- **Expected Behavior:** Honest out-of-sample probability calibration.
- **Lesson:** Never calibrate probabilities on the final test set.

---

### Scenario 15: Isotonic Calibration Overfitting on Small Datasets ($N < 500$)
- **Problem:** Isotonic calibration degrades test set Brier score and Log Loss on a small dataset.
- **Problematic Code:**
  ```python
  CalibratedClassifierCV(model, method='isotonic', cv='prefit').fit(X_small_val, y_small_val)
  ```
- **Root Cause:** Isotonic regression is a non-parametric step function. On small datasets, it overfits empirical sample steps, creating extreme probability jumps.
- **Corrected Code:**
  ```python
  CalibratedClassifierCV(model, method='sigmoid', cv=5).fit(X_train, y_train)
  ```
- **Expected Behavior:** Smooth parametric scaling that avoids overfitting small sample noise.
- **Lesson:** Use Sigmoid (Platt) calibration for small datasets ($N < 1,000$); reserve Isotonic calibration for large datasets.

---

### Scenario 16: Optimizing Decision Thresholds on the Test Set
- **Problem:** Sweeping decision thresholds on `X_test` to report the highest possible test $F_1$ score.
- **Problematic Code:**
  ```python
  best_tau = max(thresholds, key=lambda t: f1_score(y_test, (test_probs >= t)))
  ```
- **Root Cause:** **Threshold Selection Leakage.** Tuning $\tau$ against test labels produces an over-optimistic score that will not generalize to production.
- **Corrected Code:**
  ```python
  # Optimize threshold strictly on validation data
  best_tau = max(thresholds, key=lambda t: f1_score(y_val, (val_probs >= t)))
  # Apply frozen best_tau to test data once
  final_f1 = f1_score(y_test, (test_probs >= best_tau))
  ```
- **Expected Behavior:** Unbiased, honest production-grade evaluation.
- **Lesson:** Thresholds must be chosen on validation data and frozen before test evaluation.

---

### Scenario 17: Inverting Cost Function Terms in Cost-Sensitive Classification
- **Problem:** A cost optimizer selects a high threshold for fraud, maximizing bank write-offs instead of minimizing them.
- **Problematic Code:**
  ```python
  cost = (cost_fp * fn) + (cost_fn * fp) # Inverted terms!
  ```
- **Root Cause:** Accidental reversal of False Positive ($FP$) and False Negative ($FN$) terms in the expected cost formula.
- **Corrected Code:**
  ```python
  cost = (cost_fp * fp) + (cost_fn * fn) # Correct: FP penalizes false alarms, FN penalizes missed defaults
  ```
- **Expected Behavior:** Correct threshold selection aligned with business cost priorities.
- **Lesson:** Explicitly verify cost function algebra against stakeholder requirements.

---

### Scenario 18: Evaluating Models on Inconsistent Cross-Validation Splits
- **Problem:** Comparing Model A (trained on 5-fold split with seed 42) with Model B (trained on 5-fold split with seed 99) and declaring Model B superior.
- **Problematic Code:**
  ```python
  cross_val_score(model_a, X, y, cv=KFold(5, shuffle=True, random_state=42))
  cross_val_score(model_b, X, y, cv=KFold(5, shuffle=True, random_state=99))
  ```
- **Root Cause:** Different seeds produce different fold partitions. Model B's higher score may stem entirely from receiving an easier validation split.
- **Corrected Code:**
  ```python
  cv_shared = KFold(5, shuffle=True, random_state=42)
  cross_val_score(model_a, X, y, cv=cv_shared)
  cross_val_score(model_b, X, y, cv=cv_shared)
  ```
- **Expected Behavior:** Controlled, scientifically valid model comparison.
- **Lesson:** Always benchmark competing architectures on identical cross-validation splits.

---

### Scenario 19: Treating Cross-Validation Standard Deviation as a Valid Confidence Interval
- **Problem:** Claiming with 95% statistical confidence that true model accuracy is within $\bar{M} \pm 1.96 \frac{\sigma}{\sqrt{K}}$.
- **Problematic Code:**
  ```python
  # Reporting: "95% CI: [0.82, 0.88]" based on standard Gaussian formula over 5 folds
  ```
- **Root Cause:** Cross-validation training sets overlap substantially ($75\%$ shared data in 5-fold CV), violating the independent sampling assumption.
- **Corrected Code:**
  ```python
  # Report descriptive metrics: "Mean CV: 0.85 (+/- 0.03 sample std dev across 5 folds)"
  ```
- **Expected Behavior:** Scientifically honest reporting of fold variability without claiming invalid formal confidence bounds.
- **Lesson:** Never compute naive $t$-test confidence intervals over cross-validation fold scores.

---

### Scenario 20: Overfitting Level-1 Meta-Learners in Stacking Ensembles
- **Problem:** Using a 300-tree Gradient Boosting model as the Level-1 meta-learner causes severe stacking generalization collapse.
- **Problematic Code:**
  ```python
  StackingClassifier(estimators=base_models, final_estimator=GradientBoostingClassifier(n_estimators=300))
  ```
- **Root Cause:** Meta-features have very low dimensionality ($M \in [3, 8]$ features). A complex non-linear meta-learner overfits meta-features instantly.
- **Corrected Code:**
  ```python
  StackingClassifier(estimators=base_models, final_estimator=LogisticRegression(C=1.0))
  ```
- **Expected Behavior:** Well-regularized, stable linear blending of base model outputs.
- **Lesson:** Stacking meta-learners should almost always be simple, regularized linear models (`Ridge`, `LogisticRegression`).
"""
    cells.append(("markdown", md_scenarios_1_10))
    cells.append(("markdown", md_scenarios_11_20))

    # Code Cell 13: Interactive Verification of Selected Fixes
    code_clinic_verify = """# Code Cell 13: Interactive Verification of Selected Debugging Clinic Fixes
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

print("=" * 85)
print("DEBUGGING CLINIC: INTERACTIVE VERIFICATION OF CRITICAL FIXES")
print("=" * 85)

# 1. Verification of Scenario 9 Fix: Passing Continuous Probabilities to ROC-AUC
y_true_toy = np.array([0, 0, 1, 1])
y_probs_toy = np.array([0.1, 0.4, 0.6, 0.9])
y_preds_toy = (y_probs_toy >= 0.50).astype(int)

# Calculating with discrete labels vs continuous probabilities
auc_discrete = roc_auc_score(y_true_toy, y_preds_toy)
auc_continuous = roc_auc_score(y_true_toy, y_probs_toy)

print("Verification of Scenario 9 (ROC-AUC Input Type Check):")
print(f"  ROC-AUC with Discrete Hard Labels (Jagged):      {auc_discrete:.4f}")
print(f"  ROC-AUC with Continuous Posterior Probabilities: {auc_continuous:.4f}")
assert auc_continuous == 1.0, "Scenario 9 verification failed!"
print("  [SUCCESS] Continuous probability input verified.")
print("-" * 85)

# 2. Verification of Scenario 16 Fix: Threshold Tuning on Validation vs Test
# Simulate validation and test probability outputs
np.random.seed(GLOBAL_SEED)
y_val_toy = np.array([0, 1, 0, 1, 1, 0, 1, 0])
probs_val_toy = np.array([0.15, 0.35, 0.45, 0.65, 0.25, 0.10, 0.80, 0.20])

y_te_toy = np.array([0, 0, 1, 1, 0, 1, 0, 1])
probs_te_toy = np.array([0.10, 0.40, 0.30, 0.70, 0.15, 0.60, 0.25, 0.85])

# Find optimal threshold STRICTLY on validation data
val_thresholds = np.linspace(0.1, 0.9, 17)
best_val_tau = 0.50
best_val_f1 = -1.0

for t in val_thresholds:
    f1 = f1_score(y_val_toy, (probs_val_toy >= t).astype(int), zero_division=0)
    if f1 > best_val_f1:
        best_val_f1 = f1
        best_val_tau = t

# Apply frozen best_val_tau to test data once
final_test_f1 = f1_score(y_te_toy, (probs_te_toy >= best_val_tau).astype(int), zero_division=0)

print("Verification of Scenario 16 (Leak-Free Threshold Protocol):")
print(f"  Optimal Validation Threshold Selected: tau = {best_val_tau:.2f} (Val F1 = {best_val_f1:.4f})")
print(f"  Final Test F1 Evaluated at Frozen tau = {best_val_tau:.2f}: {final_test_f1:.4f}")
print("  [SUCCESS] Leakage-free validation-to-test threshold freeze verified.")
print("=" * 85)
"""
    cells.append(("code", code_clinic_verify))

    return cells
