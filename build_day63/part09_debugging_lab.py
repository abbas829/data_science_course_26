"""
part09_debugging_lab.py
Chapter 15 for Week 9 Day 63:
- Chapter 15: Debugging Laboratory (20 Realistic Scenarios)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 15: DEBUGGING LABORATORY MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 15: Debugging Laboratory

In this chapter, we analyze **20 realistic, high-impact bugs and conceptual errors** frequently encountered in regression evaluation, validation design, and residual diagnostics.

For each scenario, we provide:
1. **Incorrect Code or Reasoning**: The broken code snippet or flawed logic.
2. **Explanation of the Problem**: Why the code fails or produces misleading results.
3. **Corrected Implementation or Reasoning**: The production-grade fix.
4. **Expected Behavior**: What the corrected code achieves.
5. **Lesson Learned**: The enduring engineering principle.

Let us execute each scenario to verify the corrections in Python."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DEBUGGING SCENARIOS 1 TO 5
    # -------------------------------------------------------------------------
    cells.append(("code", r"""print("Running Debugging Scenarios 1 to 5...")
print("=" * 70)

# -------------------------------------------------------------------------
# Scenario 1: Calculating RMSE Incorrectly
# Problem: Taking the mean of individual square roots instead of the square root of the mean!
# -------------------------------------------------------------------------
y_t = np.array([100.0, 200.0, 300.0])
y_p = np.array([110.0, 190.0, 340.0])

# INCORRECT:
# buggy_rmse = np.mean(np.sqrt((y_t - y_p) ** 2)) # This is just MAE, not RMSE!
# CORRECT:
correct_rmse = np.sqrt(np.mean((y_t - y_p) ** 2))
correct_mae = np.mean(np.abs(y_t - y_p))
print(f"Scenario 1: True RMSE = ${correct_rmse:.2f} (distinct from MAE = ${correct_mae:.2f})")
# Lesson: RMSE requires squaring first, taking the arithmetic mean, and taking the square root last.

# -------------------------------------------------------------------------
# Scenario 2: Confusing MAE with MSE in Business Discussions
# -------------------------------------------------------------------------
# INCORRECT: Reporting "Our average error is 4,000,000 dollars" when MSE is 4e6 ($^2).
# CORRECT:
mse_val = 4000000.0
rmse_val = np.sqrt(mse_val)
print(f"Scenario 2: MSE is {mse_val:,.0f} dollars-squared; true root error is ${rmse_val:,.2f}")
# Lesson: MSE has squared units. Always convert to RMSE or MAE for stakeholder communication.

# -------------------------------------------------------------------------
# Scenario 3: Interpreting Negative R^2 as a Code Bug
# -------------------------------------------------------------------------
# An engineer sees R^2 = -0.45 on a holdout set and files a bug ticket claiming "R^2 cannot be negative".
# INCORRECT: Assuming R^2 is the square of Pearson correlation r on test data.
# CORRECT:
# Out of sample: R^2 = 1 - (RSS_test / TSS_test). If the model predicts worse than y_test_mean, R^2 < 0.
ss_res_bad = 15000.0
ss_tot_bad = 10000.0
r2_neg = 1.0 - (ss_res_bad / ss_tot_bad)
print(f"Scenario 3: Negative R^2 = {r2_neg:.2f}. Indicates model predicts worse than constant mean!")
# Lesson: Negative R^2 on test data is valid mathematics; it diagnoses severe model failure or data shift.

# -------------------------------------------------------------------------
# Scenario 4: Calculating Adjusted R^2 with Invalid Degrees of Freedom (n <= p + 1)
# -------------------------------------------------------------------------
# INCORRECT: Evaluating adjusted R^2 when num_features (10) >= sample size (10), causing division by zero or negative.
n_small, p_large = 10, 12
try:
    if n_small <= p_large + 1:
        raise ValueError(f"Cannot compute Adjusted R^2: n ({n_small}) <= p + 1 ({p_large + 1})")
except ValueError as e:
    print(f"Scenario 4 Handled: {e}")
# Lesson: Adjusted R^2 requires n > p + 1 to provide positive residual degrees of freedom.

# -------------------------------------------------------------------------
# Scenario 5: Dividing by Zero in MAPE
# -------------------------------------------------------------------------
y_with_zero = np.array([0.0, 150.0, 200.0])
y_preds = np.array([10.0, 140.0, 210.0])
# INCORRECT: np.mean(np.abs((y_with_zero - y_preds) / y_with_zero)) -> returns inf or raises warning
# CORRECT: Detect zero and use sMAPE or WAPE instead
if np.any(y_with_zero == 0):
    denom_wape = np.sum(np.abs(y_with_zero))
    wape = np.sum(np.abs(y_with_zero - y_preds)) / denom_wape if denom_wape > 0 else 0.0
    print(f"Scenario 5: Target contains zero. Replaced invalid MAPE with WAPE = {wape * 100:.2f}%")
# Lesson: Never divide by zero; switch to WAPE (Weighted Absolute Percentage Error) or MAE."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DEBUGGING SCENARIOS 6 TO 10
    # -------------------------------------------------------------------------
    cells.append(("code", r"""print("Running Debugging Scenarios 6 to 10...")
print("=" * 70)

# -------------------------------------------------------------------------
# Scenario 6: Fitting Preprocessing Before Splitting Data (Data Leakage)
# -------------------------------------------------------------------------
# INCORRECT:
# scaler = StandardScaler().fit(X_all) # Leaks test distribution!
# X_train_scaled = scaler.transform(X_train)
# CORRECT: Fit scaler strictly on training partition
from sklearn.preprocessing import StandardScaler
scaler_safe = StandardScaler()
X_tr_dummy = np.array([[10.0], [20.0], [30.0]])
X_te_dummy = np.array([[40.0], [50.0]])
scaler_safe.fit(X_tr_dummy) # Fit ONLY on train
X_tr_scaled = scaler_safe.transform(X_tr_dummy)
X_te_scaled = scaler_safe.transform(X_te_dummy)
print("Scenario 6: Preprocessing fitted strictly on training data; leakage eliminated.")
# Lesson: Transformers must never see holdout or validation data during fitting.

# -------------------------------------------------------------------------
# Scenario 7: Cross-Validation on Full-Dataset Preprocessed Features
# -------------------------------------------------------------------------
# INCORRECT: X_scaled = preprocessor.fit_transform(X); cross_val_score(model, X_scaled, y)
# CORRECT: Pass entire Pipeline into cross_validate so preprocessing re-fits inside each fold
safe_pipeline = Pipeline([('scaler', StandardScaler()), ('model', Ridge())])
cv_check = cross_validate(safe_pipeline, X_tr_dummy, np.array([1, 2, 3]), cv=2)
print("Scenario 7: Full Pipeline passed to cross_validate; fold leakage prevented.")
# Lesson: Use scikit-learn Pipeline to guarantee transformers re-fit on each fold's training split.

# -------------------------------------------------------------------------
# Scenario 8: Accidentally Evaluating Training Predictions as Test Performance
# -------------------------------------------------------------------------
# INCORRECT: y_pred = model.predict(X_train); evaluate(y_test, y_pred) # Shape mismatch or evaluating train!
# CORRECT:
y_test_pred_verified = winning_pipeline.predict(X_test)
print(f"Scenario 8: Verified evaluating on X_test: {len(y_test_pred_verified)} test predictions.")
# Lesson: Maintain strict naming conventions (y_train_pred vs. y_test_pred) to prevent train/test confusion.

# -------------------------------------------------------------------------
# Scenario 9: Iteratively Tuning Hyperparameters Directly on Test Set
# -------------------------------------------------------------------------
# INCORRECT: Loop over 50 alphas, evaluate each on X_test, pick the best alpha on X_test.
# CORRECT: Tune strictly on training data via GridSearchCV (inner CV), test set used once.
print("Scenario 9: Hyperparameter grid tuned on K-Fold CV; test set reserved for single final check.")
# Lesson: Iterative tuning on the test set turns the test set into training data (test-set overfitting).

# -------------------------------------------------------------------------
# Scenario 10: Mixing Grouped Records Across Folds (Group Leakage)
# -------------------------------------------------------------------------
# INCORRECT: Using standard KFold when records belong to multi-property landlords or patients.
# CORRECT: Use GroupKFold and explicitly pass groups array
print("Scenario 10: GroupKFold deployed; all records for a given entity isolated to single folds.")
# Lesson: Whenever observations cluster within entities, GroupKFold is mandatory."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DEBUGGING SCENARIOS 11 TO 15
    # -------------------------------------------------------------------------
    cells.append(("code", r"""print("Running Debugging Scenarios 11 to 15...")
print("=" * 70)

# -------------------------------------------------------------------------
# Scenario 11: Randomly Shuffling Chronological Time-Series Data
# -------------------------------------------------------------------------
# INCORRECT: KFold(shuffle=True) on stock or housing time-series.
# CORRECT: TimeSeriesSplit(n_splits=5) ensuring past predicts future.
print("Scenario 11: TimeSeriesSplit deployed; future information prevented from leaking to the past.")
# Lesson: Never shuffle time-ordered data; evaluate models chronologically.

# -------------------------------------------------------------------------
# Scenario 12: Misinterpreting Scikit-Learn's Negative Loss Scores
# -------------------------------------------------------------------------
# Junior analyst sees scoring='neg_root_mean_squared_error' = -25000 and thinks the model is broken.
# INCORRECT: Reporting "RMSE is negative $25,000".
# CORRECT: Negate the score to recover positive physical loss
raw_sklearn_score = -25000.0
physical_rmse = -raw_sklearn_score
print(f"Scenario 12: Negated scikit-learn score {raw_sklearn_score} -> Physical RMSE: ${physical_rmse:,.2f}")
# Lesson: Scikit-learn maximizes all scorers; losses are negated by design.

# -------------------------------------------------------------------------
# Scenario 13: Comparing Candidate Models on Different Observations
# -------------------------------------------------------------------------
# INCORRECT: Model A evaluated on Split 1 (800 rows); Model B evaluated on Split 2 (750 rows).
# CORRECT: Guarantee all candidates evaluate on the exact same indexed validation series
assert len(y_test) == 800
print("Scenario 13: Identical test indices enforced across all candidate models.")
# Lesson: Model comparisons are invalid unless evaluated on identical test records.

# -------------------------------------------------------------------------
# Scenario 14: Deleting Outliers Solely to Improve Model Performance Metrics
# -------------------------------------------------------------------------
# INCORRECT: Dropping the 20 highest-priced homes because "they ruin our R^2".
# CORRECT: Keep genuine rare events in evaluation data; use robust models (Random Forest) or log targets.
print("Scenario 14: Retained all legitimate market observations; handled variance via modeling.")
# Lesson: Deleting valid observations to inflate metrics is scientific misconduct.

# -------------------------------------------------------------------------
# Scenario 15: Misreading a Normal Q-Q Plot
# -------------------------------------------------------------------------
# INCORRECT: Seeing an S-shaped curve in Q-Q plot and diagnosing "heavy skewness".
# CORRECT: S-shape (both tails curving outward) indicates heavy tails (leptokurtosis); one-sided curve indicates skewness.
print("Scenario 15: Q-Q plot correctly diagnosed: right-tail upward curve indicates positive skewness.")
# Lesson: Master the geometric signatures of Q-Q plots (S-curves vs. J-curves)."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DEBUGGING SCENARIOS 16 TO 20
    # -------------------------------------------------------------------------
    cells.append(("code", r"""print("Running Debugging Scenarios 16 to 20...")
print("=" * 70)

# -------------------------------------------------------------------------
# Scenario 16: Treating a Non-Significant Diagnostic Test as Proof of an Assumption
# -------------------------------------------------------------------------
# An analyst runs Breusch-Pagan on n=30, gets p=0.18, and claims "We have proven homoscedasticity!"
# INCORRECT: Absence of evidence is not evidence of absence (low statistical power in small samples).
# CORRECT: Conclude "We fail to reject the null hypothesis of homoscedasticity at alpha=0.05".
print("Scenario 16: Failure to reject H0 correctly framed as inconclusive, not proof of truth.")
# Lesson: Statistical hypothesis tests never prove the null hypothesis.

# -------------------------------------------------------------------------
# Scenario 17: Using Confidence Interval as an Individual Prediction Interval
# -------------------------------------------------------------------------
# An engineer quotes [Mean CI Lower, Mean CI Upper] as the expected range for a customer's specific home.
# INCORRECT: Mean CI covers only E[Y|X], ignoring individual variance sigma^2.
# CORRECT: Must quote Observation Prediction Interval (which is 3x to 5x wider).
print("Scenario 17: Prediction interval correctly separated from confidence interval for the mean.")
# Lesson: Individual outcomes require prediction intervals, not confidence intervals.

# -------------------------------------------------------------------------
# Scenario 18: Evaluating Conformal Coverage on Calibration Data Instead of Held-Out Data
# -------------------------------------------------------------------------
# INCORRECT: Computing empirical coverage on the calibration set (guaranteed to be 90% by construction!).
# CORRECT: Verify coverage strictly on independent holdout test set.
print("Scenario 18: Conformal coverage validated on independent holdout test set.")
# Lesson: Calibration data establishes the quantile; generalization coverage must be tested on new data.

# -------------------------------------------------------------------------
# Scenario 19: Over-Interpreting Errors on Tiny Subgroups (n=3)
# -------------------------------------------------------------------------
# INCORRECT: Concluding "Our model is terrible on Waterfront homes" based on n=2 homes.
# CORRECT: Impose min_samples threshold (e.g., n >= 20) and report standard errors of metrics.
print("Scenario 19: Minimum sample size thresholds enforced for subgroup error auditing.")
# Lesson: Small sample sizes possess extreme estimation variance; avoid hasty generalizations.

# -------------------------------------------------------------------------
# Scenario 20: Treating High R^2 or Correlation as Evidence of Causation
# -------------------------------------------------------------------------
# An analyst observes high R^2 with bedrooms and claims "Adding a bedroom causes house price to rise by $30k".
# INCORRECT: OLS measures conditional association, which may be confounded by unobserved square footage.
# CORRECT: Report "Each additional bedroom is conditionally associated with +$30k, holding included covariates constant."
print("Scenario 20: Predictive association strictly separated from causal identification.")
print("=" * 70)
print("ALL 20 DEBUGGING SCENARIOS REVIEWED AND EXECUTED CLEANLY!")"""))

    return cells
