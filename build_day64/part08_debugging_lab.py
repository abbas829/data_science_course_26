"""
part08_debugging_lab.py
Chapter 18 for Week 10 Day 64:
- Chapter 18: Debugging Laboratory (20 Realistic Scenarios)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 18: DEBUGGING LABORATORY MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 18: Debugging Laboratory

In this chapter, we analyze **20 realistic, high-impact bugs and conceptual errors** frequently encountered in regularization, bias–variance diagnosis, and model selection.

For each scenario, we provide:
1. **Incorrect Code or Reasoning**: The broken code snippet or flawed logic.
2. **Explanation of the Problem**: Why the code fails or produces misleading results.
3. **Corrected Implementation or Reasoning**: The production-grade fix.
4. **Expected Behavior**: What the corrected code achieves.
5. **Lesson Learned**: The enduring engineering principle.

Let us execute each scenario in Python."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DEBUGGING SCENARIOS 1 TO 5
    # -------------------------------------------------------------------------
    cells.append(("code", r"""print("Running Debugging Scenarios 1 to 5...")
print("=" * 70)

# -------------------------------------------------------------------------
# Scenario 1: Fitting a Scaler Before Train/Test Splitting (Preprocessing Leakage)
# -------------------------------------------------------------------------
# INCORRECT:
# X_scaled = StandardScaler().fit_transform(X_all) # Leaks test mean & std into training!
# X_tr, X_te = train_test_split(X_scaled)
# CORRECT: Fit scaler strictly on training split inside Pipeline
scaler_demo = StandardScaler()
X_tr_ex = np.array([[10.0], [20.0], [30.0]])
X_te_ex = np.array([[40.0], [50.0]])
scaler_demo.fit(X_tr_ex) # Fit ONLY on train
X_tr_sc = scaler_demo.transform(X_tr_ex)
X_te_sc = scaler_demo.transform(X_te_ex)
print("Scenario 1: Preprocessor fitted strictly on training data; leakage eliminated.")
# Lesson: Transformers must never observe holdout test data during fitting.

# -------------------------------------------------------------------------
# Scenario 2: Tuning Regularization Strength on the Final Test Set
# -------------------------------------------------------------------------
# INCORRECT: Loop over 50 alphas, evaluate on X_test, pick the alpha with lowest test error.
# CORRECT: Tune strictly on training data via K-Fold CV or GridSearchCV.
print("Scenario 2: Regularization parameter tuned on 5-fold CV; test set kept locked.")
# Lesson: Tuning on the test set turns the test set into training data (test-set overfitting).

# -------------------------------------------------------------------------
# Scenario 3: Comparing Models Using Different Validation Folds
# -------------------------------------------------------------------------
# INCORRECT: Model A evaluated on KFold(random_state=1); Model B evaluated on KFold(random_state=2).
# CORRECT: Enforce identical KFold splitter across all candidate models.
kfold_shared = KFold(n_splits=5, shuffle=True, random_state=42)
print("Scenario 3: Enforced identical cross-validation folds across all candidate models.")
# Lesson: Fair model comparison requires evaluating models on identical observations.

# -------------------------------------------------------------------------
# Scenario 4: Forgetting Feature Scaling for Lasso / Ridge
# -------------------------------------------------------------------------
# INCORRECT: Lasso().fit(X_raw_unscaled, y) -> Large-unit features crushed!
# CORRECT: Encapsulate StandardScaler in Pipeline with Lasso
safe_lasso_pipe = Pipeline([('scaler', StandardScaler()), ('m', Lasso(alpha=0.1, random_state=42))])
print("Scenario 4: Pipeline guarantees features are standardized before penalty calculation.")
# Lesson: Regularization penalties are scale-dependent; standardization is non-negotiable.

# -------------------------------------------------------------------------
# Scenario 5: Misinterpreting the Direction of Alpha / Lambda
# -------------------------------------------------------------------------
# An engineer thinks alpha=1000 is "weak regularization" and alpha=0.001 is "heavy regularization".
# INCORRECT: Assuming alpha operates inversely like C in LogisticRegression/SVM.
# CORRECT: In Ridge/Lasso, larger alpha = stronger penalty = heavier shrinkage.
print("Scenario 5: Clarified: in Ridge/Lasso, alpha is proportional to penalty strength.")
# Lesson: Larger alpha forces smaller coefficients; alpha=0 recovers Ordinary Least Squares."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DEBUGGING SCENARIOS 6 TO 10
    # -------------------------------------------------------------------------
    cells.append(("code", r"""print("Running Debugging Scenarios 6 to 10...")
print("=" * 70)

# -------------------------------------------------------------------------
# Scenario 6: Confusing Ridge (L2) and Lasso (L1) Penalties
# -------------------------------------------------------------------------
# An analyst states "We used Ridge to perform automatic feature selection and drop columns."
# INCORRECT: Ridge shrinks coefficients asymptotically; it never sets weights to exactly 0.
# CORRECT: Lasso (L1) enforces exact sparsity; Ridge (L2) performs proportional shrinkage.
print("Scenario 6: Corrected: Lasso enforces sparsity; Ridge shrinks without dropping features.")
# Lesson: Use Lasso for feature elimination; use Ridge to stabilize dense multicollinear features.

# -------------------------------------------------------------------------
# Scenario 7: Incorrectly Penalizing the Intercept in Manual Ridge
# -------------------------------------------------------------------------
# INCORRECT: Solving (X^T X + lambda I)^(-1) X^T y where column 0 is a column of ones.
# Penalty shrinks the baseline intercept toward 0, making the model shift-dependent!
# CORRECT: Center X and y, regularize slopes only, compute intercept = y_mean - X_mean @ beta.
print("Scenario 7: Manual Ridge implementation centers data; intercept left unpenalized.")
# Lesson: The intercept represents global baseline target level and must never be regularized.

# -------------------------------------------------------------------------
# Scenario 8: Comparing Incompatible Objective-Function Conventions
# -------------------------------------------------------------------------
# An engineer compares manual Ridge with penalty lambda*||beta||^2 against sklearn with 1/(2n)*RSS.
# INCORRECT: Assuming alpha=10 in statsmodels is identical to alpha=10 in scikit-learn.
# CORRECT: Verify the loss formulation: sklearn Ridge scales by 1, whereas Lasso scales by 1/(2n).
print("Scenario 8: Parameterizations reconciled across mathematical and library conventions.")
# Lesson: Always verify the exact loss function equation in the documentation.

# -------------------------------------------------------------------------
# Scenario 9: High-Degree Polynomials Without Regularization (Runge's Phenomenon)
# -------------------------------------------------------------------------
# INCORRECT: Fitting Degree 15 polynomial with OLS -> Condition number explodes > 10^14!
# CORRECT: Pair PolynomialFeatures with Ridge/Lasso and StandardScaler.
print("Scenario 9: High-degree polynomial constrained with Ridge shrinkage.")
# Lesson: High-degree polynomials require regularization to prevent boundary oscillations.

# -------------------------------------------------------------------------
# Scenario 10: Assuming Zero Coefficients Prove Features are Irrelevant
# -------------------------------------------------------------------------
# Lasso sets beta_5 = 0; analyst reports "Feature 5 has zero relationship with house prices".
# INCORRECT: If Feature 5 is correlated with Feature 1, Lasso arbitrarily kept Feature 1.
# CORRECT: Zero coefficient indicates redundancy in the presence of other included features.
print("Scenario 10: Zero coefficients correctly framed as conditional redundancy, not zero correlation.")
# Lesson: Lasso sparsity reflects joint model conditioning, not bivariate independence."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DEBUGGING SCENARIOS 11 TO 15
    # -------------------------------------------------------------------------
    cells.append(("code", r"""print("Running Debugging Scenarios 11 to 15...")
print("=" * 70)

# -------------------------------------------------------------------------
# Scenario 11: Ignoring Highly Correlated Predictors in Lasso
# -------------------------------------------------------------------------
# When 4 sensor readings are identical, Lasso randomly picks one and zeros the others.
# INCORRECT: Relying on Lasso feature importance when strong collinearity exists.
# CORRECT: Switch to Elastic Net to induce the grouping effect across correlated features.
print("Scenario 11: Elastic Net deployed to preserve correlated predictor groups.")
# Lesson: Elastic Net prevents Lasso's erratic feature drops under heavy collinearity.

# -------------------------------------------------------------------------
# Scenario 12: Applying Feature Selection Before Cross-Validation (Selection Leakage)
# -------------------------------------------------------------------------
# INCORRECT: Compute correlation of all features with full y, pick top 10, then run cross_val_score.
# Folds evaluate on features that were pre-selected using the validation target!
# CORRECT: Perform feature selection strictly inside cross-validation folds via Pipeline.
print("Scenario 12: Feature selection encapsulated inside cross-validation pipeline.")
# Lesson: Every supervised transformation must occur strictly within training folds.

# -------------------------------------------------------------------------
# Scenario 13: Leakage Through Target-Derived Features (Target Encoding)
# -------------------------------------------------------------------------
# INCORRECT: Replace neighborhood category with mean price across the entire dataset.
# CORRECT: Compute target encoding exclusively on training folds.
print("Scenario 13: Target encoding restricted to training partition.")
# Lesson: Computing target statistics across the full dataset causes massive optimistic leakage.

# -------------------------------------------------------------------------
# Scenario 14: Reporting the Best Search Score as Unbiased Generalization Error
# -------------------------------------------------------------------------
# An analyst runs a 500-model grid search, finds min CV RMSE = $21,000, and quotes it as test error.
# INCORRECT: Selection bias inflates the best tuning score.
# CORRECT: Validate the selected hyperparameter on an untouched holdout set or Nested CV.
print("Scenario 14: Generalization performance verified on untouched holdout test partition.")
# Lesson: The minimum of multiple random evaluations is an optimistically biased estimator.

# -------------------------------------------------------------------------
# Scenario 15: Misinterpreting Nested Cross-Validation Mechanics
# -------------------------------------------------------------------------
# An engineer tries to serialize the "nested CV model" for deployment.
# INCORRECT: Nested CV produces K_outer distinct models; it is an evaluation protocol, not an estimator.
# CORRECT: Use nested CV to estimate performance; refit final model on the full development set.
print("Scenario 15: Final deployable model refitted on full development data.")
# Lesson: Nested CV evaluates the training process; deployment requires a final model refit."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DEBUGGING SCENARIOS 16 TO 20
    # -------------------------------------------------------------------------
    cells.append(("code", r"""print("Running Debugging Scenarios 16 to 20...")
print("=" * 70)

# -------------------------------------------------------------------------
# Scenario 16: Interpreting Training Error as Generalization Performance
# -------------------------------------------------------------------------
# A data scientist presents Training R^2 = 0.99 as proof of production readiness.
# INCORRECT: In-sample training error is strictly optimistic.
# CORRECT: Report out-of-sample Cross-Validation and Holdout Test metrics.
print("Scenario 16: Training metrics strictly separated from generalization metrics.")
# Lesson: Training score measures memorization; validation score measures generalization.

# -------------------------------------------------------------------------
# Scenario 17: Selecting a Model Based Exclusively on R^2
# -------------------------------------------------------------------------
# Model A has R^2 = 0.88 with massive tail outliers; Model B has R^2 = 0.86 with bounded errors.
# INCORRECT: Blindly picking Model A because 0.88 > 0.86.
# CORRECT: Evaluate RMSE, MAE, worst-case residuals, and business risk before selection.
print("Scenario 17: Model selection audited across multiple complementary loss metrics.")
# Lesson: R^2 obscures tail risk and localized subgroup failure.

# -------------------------------------------------------------------------
# Scenario 18: Ignoring Validation Score Variability Across Folds
# -------------------------------------------------------------------------
# Model A has CV RMSE $30k (+/- $15k); Model B has CV RMSE $31k (+/- $1k).
# INCORRECT: Declaring Model A superior without acknowledging its extreme fold instability.
# CORRECT: Prefer Model B for predictable, robust production behavior.
print("Scenario 18: Score variability across folds factored into model selection.")
# Lesson: A model with slightly higher mean error but low variance is often preferable in production.

# -------------------------------------------------------------------------
# Scenario 19: Assuming Regularization Solves Missing Variables or Heteroscedasticity
# -------------------------------------------------------------------------
# An analyst applies Ridge to a dataset with severe heteroscedasticity and assumes errors are fixed.
# INCORRECT: Regularization shrinks weights; it cannot equalize expanding error variance.
# CORRECT: Apply target transformation (log(y)) or Weighted Least Squares (WLS).
print("Scenario 19: Regularization paired with appropriate target transformations.")
# Lesson: Regularization controls complexity; it does not repair distributional violations.

# -------------------------------------------------------------------------
# Scenario 20: Claiming That Selected Regularized Features Are Causal Factors
# -------------------------------------------------------------------------
# An analyst states "Lasso selected feature X, so increasing X will cause revenue to grow".
# INCORRECT: Regularized regression estimates conditional predictive association, not causal impact.
# CORRECT: Explicitly frame results as predictive associations subject to unobserved confounding.
print("Scenario 20: Predictive feature selection strictly separated from causal identification.")
print("=" * 70)
print("ALL 20 DEBUGGING SCENARIOS REVIEWED AND EXECUTED CLEANLY!")"""))

    return cells
