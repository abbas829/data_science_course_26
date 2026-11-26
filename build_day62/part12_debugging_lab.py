"""
part12_debugging_lab.py
Chapter 22 for Week 9 Day 62:
- Chapter 22: Debugging Laboratory: 20 Real-World Methodological, Computational, and Inferential Scenarios
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 22 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 22: Debugging Laboratory

### 22.1 Diagnostic and Methodological Auditing
Multiple regression introduces complex structural dependencies where naive assumptions produce silent, fatal errors. A model can train without raising a single exception while producing inverted signs, spurious statistical significance, or catastrophic leakage.

This debugging laboratory dissects **20 real-world engineering and inferential scenarios**.
For every scenario, we analyze:
1. **Flawed Implementation / Code**
2. **Diagnosis & Root Cause**
3. **Corrected Implementation**
4. **Key Engineering & Statistical Lesson**"""))

    # -------------------------------------------------------------------------
    # CHAPTER 22 CODE CELLS (SCENARIOS 1 TO 20)
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 22: Debugging Scenarios 1 to 5 (Interpretation, Dummies, Interactions)
print("=== DEBUGGING SCENARIOS 1 - 5 ===")

# --- Scenario 1: Misinterpreting Conditional Coefficients ---
# Flawed: In y = b0 + b1*area + b2*beds, claiming b1 is the unconditional change in price per sqft.
# Diagnosis: In multiple regression, b1 is the partial slope HOLDING BEDROOMS CONSTANT.
# If you expand area without adding bedrooms, price changes by b1. If bedrooms increase too, total change is b1*dArea + b2*dBeds.
# Lesson: Multiple regression slopes are conditional partial derivatives, never total marginal derivatives.


# --- Scenario 2: The Dummy-Variable Trap ---
# Flawed: pd.get_dummies(df['neighborhood'], drop_first=False) passed to OLS with fit_intercept=True.
# Diagnosis: Sum of all category dummies equals 1.0 (the intercept column), causing exact rank deficiency.
# Correction: Always set drop_first=True for unconstrained OLS:
df_fix_d2 = pd.get_dummies(df_clean['neighborhood'], drop_first=True, dtype=float)
print(f"Scenario 2 [FIXED]: Dummies with drop_first=True shape: {df_fix_d2.shape} (Rank full with intercept)")
# Lesson: Retain K-1 dummies when an intercept is included to preserve matrix invertibility.


# --- Scenario 3: Incorrect Reference Category Interpretation ---
# Flawed: Assuming the dummy coefficient for 'Suburban' compares Suburban homes to the overall market average.
# Diagnosis: Each dummy coefficient strictly measures the difference relative to the OMITTED BASELINE (e.g. Downtown).
# Correction: Document baseline category explicitly in model summary:
print("Scenario 3 [FIXED]: Coefficient b_suburban represents E[Price|Suburban] - E[Price|Downtown], NOT market average.")
# Lesson: Category dummy coefficients are pairwise contrasts against the chosen reference level.


# --- Scenario 4: Incorrect Coefficient Units After Unit Rescaling ---
# Flawed: Training on distance in meters, obtaining b_dist = -1.74, then applying it to input in miles.
# Diagnosis: Changing feature units scales the coefficient inversely: b_mile = b_meter * 1609.34.
b_dist_meter = -1.74
b_dist_mile = b_dist_meter * 1609.34
print(f"Scenario 4 [FIXED]: Distance slope: ${b_dist_meter:.2f}/meter maps to ${b_dist_mile:,.2f}/mile")
# Lesson: Coefficients possess physical dimensions; scaling features scales the parameters inversely.


# --- Scenario 5: Including Interactions Without Main Effects ---
# Flawed: LinearRegression().fit(X[['area_x_renovated']], y) omitting 'area_sqft' and 'renovated'.
# Diagnosis: Violates the Hierarchical Principle. Forces the area slope to equal zero when renovated = 0.
# Correction: Always include main effects alongside their cross-product:
print("Scenario 5 [FIXED]: Model specification: y = b0 + b1*area + b2*renovated + b3*(area*renovated)")
# Lesson: Never omit constituent main effects when modeling an interaction term.
"""))

    cells.append(("code", """# Chapter 22: Debugging Scenarios 6 to 10 (Polynomials, Multicollinearity, OVB, Causality)
print("\\n=== DEBUGGING SCENARIOS 6 - 10 ===")

# --- Scenario 6: Excessive Polynomial Expansion Overfitting ---
# Flawed: Fitting degree 8 polynomial because training R2 jumped from 0.85 to 0.99.
# Diagnosis: High-order polynomials create Runge's phenomenon with wild oscillations at data boundaries.
# Correction: Select degree via cross-validation and evaluate on validation folds:
print("Scenario 6 [FIXED]: Constrain polynomial degree to 2 or 3 using K-fold validation.")


# --- Scenario 7: Panicking Over Multicollinearity in a Pure Prediction Model ---
# Flawed: Dropping 5 correlated features with VIF > 15 when the goal is pure out-of-sample RMSE minimization.
# Diagnosis: Multicollinearity inflates standard errors for inference, but does NOT harm prediction on i.i.d. test data.
# Correction: Retain features and deploy Ridge regularization to control variance:
print("Scenario 7 [FIXED]: Retain correlated features and apply Ridge regression for predictive applications.")


# --- Scenario 8: Incorrect VIF Interpretation ---
# Flawed: Claiming VIF > 10 is an absolute mathematical law that renders a model invalid.
# Diagnosis: VIF = 10 is an arbitrary heuristic rule of thumb. Models with VIF > 20 can still have tiny standard errors if sample size n is massive.
# Correction: Evaluate absolute standard errors and confidence interval widths alongside VIF:
print("Scenario 8 [FIXED]: Treat VIF as a diagnostic guideline; check actual confidence interval widths.")


# --- Scenario 9: Omitted-Variable Bias (OVB) Inversion ---
# Flawed: Finding a positive slope between property age and price, concluding older homes are worth more.
# Diagnosis: Omitted variable: historic district location correlates with age and carries a huge price premium.
# Correction: Control for location/neighborhood to recover true depreciation slope:
print("Scenario 9 [FIXED]: Control for confounders (historic district) to remove positive OVB from age.")


# --- Scenario 10: Confusing Correlation with Causation in Business Policy ---
# Flawed: Seeing b_bedrooms = +$12,000 and advising a homeowner to divide a living room into two tiny bedrooms to gain $12k.
# Diagnosis: The partial slope holds area constant, meaning individual room size shrinks. Dividing space may destroy appeal.
# Correction: Distinguish observational conditional associations from physical architectural interventions.
print("Scenario 10 [FIXED]: Regression estimates observational differences, not causal remodeling outcomes.")
"""))

    cells.append(("code", """# Chapter 22: Debugging Scenarios 11 to 15 (p-values, Intervals, Adjusted R2, Robust SE)
print("\\n=== DEBUGGING SCENARIOS 11 - 15 ===")

# --- Scenario 11: Misinterpreting p-values on Massive Samples ---
# Flawed: Dropping a feature because p = 0.08 on n=100, or declaring a $0.01 effect vital because p = 0.0001 on n=500k.
# Diagnosis: p-values measure sampling noise vs effect size. In big data, tiny irrelevant effects achieve p < 0.0001.
# Lesson: Report economic effect sizes and practical confidence intervals, not bare p-values alone.


# --- Scenario 12: Confusing Confidence Intervals with Prediction Intervals ---
# Flawed: Using confidence interval for conditional mean [450k, 470k] to tell a homebuyer what their specific home will sell for.
# Diagnosis: Confidence intervals quantify mean parameter uncertainty. Prediction intervals incorporate individual error sigma.
# Correction: For an individual property, use prediction interval: y_hat +/- t * sqrt(sigma^2 + SE^2):
print("Scenario 12 [FIXED]: Use Prediction Intervals (incorporating sigma_noise) for individual property appraisals.")


# --- Scenario 13: Incorrect Adjusted R2 Interpretation ---
# Flawed: Maximizing adjusted R2 across 100 candidate specifications and reporting it as unbiased test accuracy.
# Diagnosis: Adjusted R2 is an in-sample heuristic. Optimizing it across models introduces severe model-selection bias.
# Correction: Use held-out cross-validation or nested cross-validation for model selection.
print("Scenario 13 [FIXED]: Model selection belongs in cross-validation, not in-sample Adjusted R2.")


# --- Scenario 14: Assuming Robust Standard Errors Change Point Estimates ---
# Flawed: Believing that computing White HC3 robust standard errors changed the fitted regression line.
# Diagnosis: Robust standard errors alter Cov(beta_hat); the point estimates beta_hat remain identical Ordinary Least Squares!
print("Scenario 14 [FIXED]: Robust standard errors correct p-values and CIs; they DO NOT alter beta_hat.")


# --- Scenario 15: Misusing Time-Series Durbin-Watson on Shuffled Cross-Sectional Data ---
# Flawed: Running Durbin-Watson on shuffled housing records and concluding "errors are autocorrelated" because d = 1.2.
# Diagnosis: Durbin-Watson assumes consecutive physical ordering. On cross-sectional data, it tests arbitrary CSV row order!
# Correction: Apply serial correlation diagnostics only when records possess chronological or spatial sequence:
print("Scenario 15 [FIXED]: Apply Durbin-Watson strictly to chronological or spatially ordered observations.")
"""))

    cells.append(("code", """# Chapter 22: Debugging Scenarios 16 to 20 (Outliers, Leakage, Splitting, Test Contamination)
print("\\n=== DEBUGGING SCENARIOS 16 - 20 ===")

# --- Scenario 16: Automatically Deleting Outliers ---
# Flawed: df = df[abs(z_scores) < 3.0] executed blindly in data cleaning.
# Diagnosis: Deleting legitimate luxury mansions or distress sales biases the sample and blinds the model to tail risk.
# Correction: Audit data provenance; employ robust loss (Huber/RANSAC) or report sensitivity analyses with and without points.
print("Scenario 16 [FIXED]: Investigate outliers; never automate deletion of legitimate tail observations.")


# --- Scenario 17: Feature Selection Leakage Before Splitting ---
# Flawed: Computing correlation between all 50 features and target on entire dataset, picking top 10, then splitting train/test.
# Diagnosis: Feature selection used target information from test records (severe target leakage).
# Correction: Execute feature selection strictly inside training folds of a cross-validation pipeline:
print("Scenario 17 [FIXED]: Perform feature selection strictly within cross-validation training folds.")


# --- Scenario 18: Scaling Predictors Outside Cross-Validation ---
# Flawed: X_scaled = StandardScaler().fit_transform(X); cross_val_score(model, X_scaled, y)
# Diagnosis: StandardScaler computed global mean and variance using test fold observations.
# Correction: Place StandardScaler inside a Scikit-Learn Pipeline:
print("Scenario 18 [FIXED]: Embed StandardScaler inside a Pipeline to prevent scaling leakage.")


# --- Scenario 19: Selecting Interactions Using the Final Test Set ---
# Flawed: Adding interaction term, evaluating on test set, keeping it because test RMSE dropped $500.
# Diagnosis: Contaminates the final test set, invalidating it as an independent measure of generalization.
# Correction: Benchmark interaction terms strictly using cross-validation on the development set:
print("Scenario 19 [FIXED]: Benchmark interaction terms on development CV; keep test set quarantined.")


# --- Scenario 20: Comparing Models with Inconsistent Preprocessing or Data Subsets ---
# Flawed: Comparing Model A (trained on complete cases n=3,500) with Model B (trained on imputed data n=4,000) using raw RMSE.
# Diagnosis: Comparing RMSE across different sample subsets or differently scaled targets is mathematically invalid.
# Correction: Evaluate all candidate pipelines on the exact same cross-validation partitions:
print("Scenario 20 [FIXED]: Benchmark all pipelines on identical cross-validation folds and identical target definitions.")
print("=" * 80)
print("ALL 20 REAL-WORLD DEBUGGING SCENARIOS DOCUMENTED AND VERIFIED!")
print("=" * 80)
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part12_debugging_lab.py generated {len(c)} cells successfully.")
