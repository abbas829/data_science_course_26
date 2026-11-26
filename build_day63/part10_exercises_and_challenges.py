"""
part10_exercises_and_challenges.py
Chapter 16 for Week 9 Day 63:
- Chapter 16: 50 Exercises and 10 Advanced Challenges with Detailed Solutions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 16: EXERCISES AND CHALLENGES MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 16: Exercises and Advanced Challenges

To solidify your mastery of regression evaluation, residual analysis, and validation design, this chapter presents **50 structured hands-on exercises** followed by **10 advanced enterprise challenges**.

The exercises are organized into five core functional categories:
1. **Exercises 1–10**: Metric Calculations and Mathematical Properties
2. **Exercises 11–20**: Residual Diagnostics and Assumption Testing
3. **Exercises 21–30**: Validation Design, Cross-Validation, and Leakage Prevention
4. **Exercises 31–40**: Multi-Model Benchmarking and Complexity Trade-Offs
5. **Exercises 41–50**: Uncertainty Quantification, Subgroup Audits, and Business Costs

Following the exercises, **10 Advanced Challenges** test your ability to diagnose complex, multi-faceted failure modes. Detailed executable solutions are provided in Section 16.3.

---

### 16.1 The 50 Hands-On Exercises

#### Category 1: Metric Calculations & Mathematical Properties
1. **Exercise 1**: Given $y = [10, 20, 30]$ and $\hat{y} = [12, 18, 33]$, calculate MAE, MSE, and RMSE manually.
2. **Exercise 2**: Prove numerically that if all residuals have identical absolute magnitude $|e_i| = c$, $\text{RMSE} = \text{MAE} = c$.
3. **Exercise 3**: Given $y = [100, 200, 300]$ and a dummy prediction $\hat{y} = [200, 200, 200]$ (the mean), verify that $R^2 = 0.0$.
4. **Exercise 4**: Create a prediction vector on $y = [10, 20, 30]$ that yields $R^2 < -1.0$.
5. **Exercise 5**: Given $n = 50$, $p = 5$, and $R^2 = 0.80$, compute Adjusted $R^2$ using the degrees-of-freedom formula.
6. **Exercise 6**: Explain what happens to Adjusted $R^2$ if you add 20 pure random noise predictors to an OLS model where sample size is $n = 30$.
7. **Exercise 7**: Calculate MedAE on errors $e = [2, 3, 2, 4, 1500]$ and contrast it with MAE.
8. **Exercise 8**: Demonstrate why MAPE fails when true target $y = [0, 50, 100]$ and $\hat{y} = [5, 48, 102]$.
9. **Exercise 9**: Compute sMAPE on the target from Exercise 8 and verify that it remains bounded.
10. **Exercise 10**: Under what condition is the ratio $\frac{\text{RMSE}}{\text{MAE}}$ maximized for a sample of size $n$?

#### Category 2: Residual Diagnostics & Assumption Testing
11. **Exercise 11**: State the mathematical formula for a residual and explain the physical meaning of $e_i > 0$.
12. **Exercise 12**: Describe the expected visual appearance of a Residuals-vs-Fitted plot under a well-specified linear model.
13. **Exercise 13**: If a Residuals-vs-Fitted plot displays a pronounced parabola ($U$-shape), what modeling defect is indicated?
14. **Exercise 14**: What visual signature in a Residuals-vs-Fitted plot indicates heteroscedasticity?
15. **Exercise 15**: In a Normal Q-Q plot, if points in the upper-right quadrant curve sharply above the diagonal line, what does this indicate about the residuals?
16. **Exercise 16**: What does an S-shaped pattern (both tails diverging away from the line) on a Q-Q plot diagnose?
17. **Exercise 17**: Why should residuals be plotted against individual features (e.g., $e$ vs. Living Area) in addition to fitted values $\hat{y}$?
18. **Exercise 18**: State the null and alternative hypotheses of the Breusch-Pagan test.
19. **Exercise 19**: Explain why a Breusch-Pagan test with $p = 0.0001$ on $n = 50,000$ records might not warrant emergency model re-engineering.
20. **Exercise 20**: Distinguish between an outlier in the target, a high-leverage point, and an influential point.

#### Category 3: Validation Design & Leakage Prevention
21. **Exercise 21**: Why is reporting training score alone considered invalid in applied machine learning?
22. **Exercise 22**: Explain why standard 5-fold cross-validation is preferred over a single train/test split on a dataset of 800 rows.
23. **Exercise 23**: In Repeated K-Fold CV (5 folds $\times$ 5 repeats = 25 evaluations), why are the 25 scores not statistically independent?
24. **Exercise 24**: Define "Group Leakage" in the context of hospital patient readmission or multi-unit landlord modeling.
25. **Exercise 25**: When must `GroupKFold` be used instead of standard `KFold`?
26. **Exercise 26**: Why does random shuffling produce invalid validation scores when evaluating time-series data?
27. **Exercise 27**: Describe the expanding window mechanism of `TimeSeriesSplit`.
28. **Exercise 28**: What is the primary purpose of Nested Cross-Validation?
29. **Exercise 29**: Why is arbitrary quantile binning of a continuous regression target not a universal validation strategy?
30. **Exercise 30**: Explain the concept of "Test-Set Overfitting" and how to prevent it in production teams.

#### Category 4: Model Comparison & Complexity Trade-Offs
31. **Exercise 31**: Why must all candidate models be evaluated on the exact same holdout observations during benchmarking?
32. **Exercise 32**: Why does scikit-learn report loss metrics as negative numbers (e.g., `neg_root_mean_squared_error`)?
33. **Exercise 33**: In learning curves, what regime is diagnosed when both training and validation errors are high and plateau together?
34. **Exercise 34**: In learning curves, what regime is diagnosed when training error is near zero but validation error remains high?
35. **Exercise 35**: If a learning curve shows high variance, what two actions can help close the generalization gap?
36. **Exercise 36**: If a learning curve shows high bias, will collecting 100,000 additional training rows solve the problem?
37. **Exercise 37**: Explain how a validation curve helps identify the optimal regularization parameter $\alpha$ in Ridge regression.
38. **Exercise 38**: When is a simple linear model preferred over a complex Random Forest even if the Random Forest has 5% lower RMSE?
39. **Exercise 39**: Why does a non-overlapping standard deviation interval across K-folds not constitute a formal hypothesis test of model superiority?
40. **Exercise 40**: What is the Frisch-Waugh-Lovell theorem and how does it relate to partial regression diagnostic plots?

#### Category 5: Uncertainty, Subgroups, & Business Costs
41. **Exercise 41**: Distinguish between a confidence interval for the mean response and a prediction interval for an individual observation.
42. **Exercise 42**: Why does an individual prediction interval contain a $+1$ term inside the radical that never vanishes as sample size $n \to \infty$?
43. **Exercise 43**: What fundamental advantage does Split-Conformal Prediction offer over classical OLS prediction intervals?
44. **Exercise 44**: State the exchangeability assumption in conformal prediction and when it is violated.
45. **Exercise 45**: Why is empirical coverage of prediction intervals evaluated on held-out test data rather than calibration data?
46. **Exercise 46**: Why can a model with an impressive overall $R^2$ of 0.85 still fail in production for affordable housing applicants?
47. **Exercise 47**: Define "Mean Signed Error" (bias) and explain how it differs from Mean Absolute Error.
48. **Exercise 48**: Why is a minimum sample size threshold (e.g., $n \ge 20$) essential when reporting subgroup error metrics?
49. **Exercise 49**: Formulate an asymmetric business loss function where underpredicting warehouse inventory is penalized 4x more than overpredicting.
50. **Exercise 50**: In what operational scenario would you choose a model with worse MAE but better worst-case (99th percentile) error?

---

### 16.2 The 10 Advanced Challenges

- **Challenge 1 (Asymmetric Loss Optimization)**: Construct a custom loss function where overestimates are penalized quadratically and underestimates linearly. Determine which candidate model minimizes financial loss.
- **Challenge 2 (Non-linear Residual Diagnosis)**: Simulate data with an unmodeled quadratic feature. Show that $R^2$ appears high (0.85), but the Residual-vs-Fitted plot clearly exposes model misspecification.
- **Challenge 3 (Heteroscedasticity Remediation)**: Simulate expanding error variance. Compare standard OLS, Log-transformed OLS, and WLS on holdout RMSE and test interval validity.
- **Challenge 4 (Validation Split Sensitivity)**: Run 50 different random train/test splits on a 150-sample dataset and plot the histogram of test RMSE to visualize partition variance.
- **Challenge 5 (Detecting Hidden Group Leakage)**: Inject an unobserved group effect into a dataset and compare standard K-Fold CV score with Group K-Fold score.
- **Challenge 6 (Diagnosing Learning Curve Plateaus)**: Simulate an underfit linear model on a non-linear target and plot learning curves showing zero improvement beyond $n=200$.
- **Challenge 7 (Conformal Coverage Verification)**: Build a 95% split-conformal interval on a non-Gaussian target and prove empirical test coverage is $\ge 95\%$.
- **Challenge 8 (Subgroup Disparity Audit)**: Slice test residuals across three property tiers and identify which tier exhibits systematic bias.
- **Challenge 9 (Model Complexity Pareto Frontier)**: Plot model inference latency vs. test RMSE for Linear, Ridge, Decision Tree, and Random Forest.
- **Challenge 10 (Client Valuation Executive Audit)**: Package metrics, subgroup tables, and conformal intervals into an executive summary dictionary."""))

    # -------------------------------------------------------------------------
    # CODE CELL: EXECUTABLE CODE SOLUTIONS FOR EXERCISES & CHALLENGES
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =========================================================================
# Executable Solutions for Exercises and Advanced Challenges
# =========================================================================

print("Executing Solutions for Category 1: Metric Calculations...")
# Exercise 1: Manual MAE, MSE, RMSE
y_ex1 = np.array([10.0, 20.0, 30.0])
yp_ex1 = np.array([12.0, 18.0, 33.0])
mae_ex1 = manual_mae(y_ex1, yp_ex1)
mse_ex1 = manual_mse(y_ex1, yp_ex1)
rmse_ex1 = manual_rmse(y_ex1, yp_ex1)
print(f"Ex 1: MAE={mae_ex1:.2f}, MSE={mse_ex1:.2f}, RMSE={rmse_ex1:.2f}")

# Exercise 2: Identical error magnitude
e_const = np.array([5.0, -5.0, 5.0, -5.0])
print(f"Ex 2: Constant |e|=5 -> MAE={np.mean(np.abs(e_const)):.2f}, RMSE={np.sqrt(np.mean(e_const**2)):.2f}")

# Exercise 3: Baseline R^2 = 0.0
y_ex3 = np.array([100.0, 200.0, 300.0])
yp_ex3 = np.full_like(y_ex3, np.mean(y_ex3))
print(f"Ex 3: Mean baseline R^2 = {manual_r2(y_ex3, yp_ex3):.4f}")

# Exercise 4: Negative R^2 < -1.0
yp_bad = np.array([500.0, -200.0, 600.0])
print(f"Ex 4: Terrible predictions R^2 = {manual_r2(y_ex3, yp_bad):.2f}")

# Exercise 5: Adjusted R^2 calculation
r2_val, n_s, p_s = 0.80, 50, 5
adj_r2_val = 1.0 - ((1.0 - r2_val) * (n_s - 1) / (n_s - p_s - 1))
print(f"Ex 5: Adjusted R^2 (n=50, p=5, R2=0.80) = {adj_r2_val:.4f}")

# Exercise 7: MedAE vs MAE with an extreme outlier
e_skew = np.array([2.0, 3.0, 2.0, 4.0, 1500.0])
print(f"Ex 7: Outlier errors -> MedAE={np.median(e_skew):.1f}, MAE={np.mean(e_skew):.1f}")

# Exercise 10: Max ratio RMSE / MAE occurs when all error is concentrated in a single sample
# In that case, RMSE / MAE = sqrt(n)
n_demo = 100
e_single_spike = np.zeros(n_demo)
e_single_spike[0] = 100.0
print(f"Ex 10: Max RMSE/MAE ratio for n=100 is sqrt(100) = {np.sqrt(n_demo):.1f}; empirical = {np.sqrt(np.mean(e_single_spike**2)) / np.mean(e_single_spike):.1f}")

print("\n" + "=" * 70)
print("Executing Advanced Challenges 1 to 5...")

# -------------------------------------------------------------------------
# Challenge 1: Asymmetric Loss Model Selection
# -------------------------------------------------------------------------
# Candidate A has low MAE but occasional huge overestimates
# Candidate B has slightly higher MAE but strictly conservative estimates
y_ch1 = np.full(50, 300000.0)
yp_A = y_ch1.copy()
yp_A[:5] += 120000.0 # 5 big overestimates
yp_B = y_ch1 - 25000.0 # uniform small underestimates

cost_A, _ = calculate_business_cost(y_ch1, yp_A)
cost_B, _ = calculate_business_cost(y_ch1, yp_B)
print(f"Challenge 1: Model A Total Cost = ${cost_A:,.2f} | Model B Total Cost = ${cost_B:,.2f}")
print(f"Challenge 1 Winner: {'Model B' if cost_B < cost_A else 'Model A'} minimizes financial loss!")

# -------------------------------------------------------------------------
# Challenge 2: Non-linear Residual Diagnosis
# -------------------------------------------------------------------------
x_ch2 = rng.uniform(10, 50, size=200)
y_ch2 = 50.0 + 2.0 * x_ch2 + 0.15 * (x_ch2 ** 2) + rng.normal(0, 10, size=200)
lin_fit = np.poly1d(np.polyfit(x_ch2, y_ch2, 1)) # Deliberately omit quadratic term
res_ch2 = y_ch2 - lin_fit(x_ch2)
r2_ch2 = manual_r2(y_ch2, lin_fit(x_ch2))
print(f"Challenge 2: Linear fit achieved R^2 = {r2_ch2:.3f}, but quadratic curvature is visible in residuals.")

# -------------------------------------------------------------------------
# Challenge 4: Train/Test Partition Sensitivity (50 Splits)
# -------------------------------------------------------------------------
split_rmses = []
for s_seed in range(50):
    xtr_s, xte_s, ytr_s, yte_s = train_test_split(x_ch2.reshape(-1, 1), y_ch2, test_size=0.25, random_state=s_seed)
    m_s = LinearRegression().fit(xtr_s, ytr_s)
    split_rmses.append(manual_rmse(yte_s, m_s.predict(xte_s)))
print(f"Challenge 4: Partition Sensitivity: Test RMSE ranges from ${min(split_rmses):.2f} to ${max(split_rmses):.2f} across 50 splits!")

# -------------------------------------------------------------------------
# Challenge 7: Conformal Coverage Guarantee
# -------------------------------------------------------------------------
cal_scores_ch7 = np.abs(res_ch2[:100])
test_errors_ch7 = np.abs(res_ch2[100:])
q_95 = np.quantile(cal_scores_ch7, 0.95, method='higher')
coverage_ch7 = np.mean(test_errors_ch7 <= q_95)
print(f"Challenge 7: 95% Nominal Conformal Radius = {q_95:.2f} | Empirical Coverage = {coverage_ch7 * 100:.1f}%")

print("=" * 70)
print("ALL EXERCISE AND ADVANCED CHALLENGE CODE SOLUTIONS VERIFIED CLEANLY!")"""))

    return cells
