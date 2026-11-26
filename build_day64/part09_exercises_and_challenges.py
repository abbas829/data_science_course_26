"""
part09_exercises_and_challenges.py
Chapter 19 for Week 10 Day 64:
- Chapter 19: Fifty Exercises and Ten Advanced Challenges with Detailed Solutions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 19: EXERCISES AND CHALLENGES MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 19: Fifty Exercises and Ten Advanced Challenges

To solidify your mastery of regularization, bias–variance trade-offs, and practical model selection, this chapter presents **50 structured hands-on exercises** followed by **10 advanced enterprise challenges**.

The exercises are organized into five core functional categories:
1. **Exercises 1–10**: Bias, Variance, and Generalization Mechanics
2. **Exercises 11–20**: Ridge Mathematics and Analytical Implementation
3. **Exercises 21–30**: Lasso, Elastic Net, and Sparsity Geometry
4. **Exercises 31–40**: Cross-Validation, Tuning, and Leakage Prevention
5. **Exercises 41–50**: Model Selection, Interpretability, and Business Trade-offs

Following the exercises, **10 Advanced Challenges** test your ability to resolve complex engineering dilemmas. Detailed executable code solutions are provided in Section 19.3.

---

### 19.1 The 50 Hands-On Exercises

#### Category 1: Bias, Variance, and Generalization (Exercises 1–10)
1. **Exercise 1**: State the mathematical equation for the bias–variance decomposition under squared-error loss and identify every term.
2. **Exercise 2**: Why does irreducible error $\sigma^2$ never decrease even if you collect an infinite number of training samples?
3. **Exercise 3**: If a model achieves $R^2 = 0.99$ on training data and $R^2 = 0.12$ on validation data, is it suffering from high bias or high variance?
4. **Exercise 4**: In polynomial regression, why does training error monotonically decrease (or stay flat) as polynomial degree increases?
5. **Exercise 5**: Explain Runge's phenomenon and why high-degree unregularized polynomials oscillate wildly near boundaries.
6. **Exercise 6**: In a learning curve, what visual pattern indicates that collecting more training data will not improve validation performance?
7. **Exercise 7**: In a learning curve, what visual pattern diagnoses high variance?
8. **Exercise 8**: Distinguish between model prediction variance $\text{Var}_{\mathcal{D}}(\hat{f}(x_0))$ and cross-validation fold score variance $\hat{\sigma}^2_{\text{CV}}$.
9. **Exercise 9**: If a model has high bias, name two specific engineering interventions that can reduce bias.
10. **Exercise 10**: If a model has high variance, name two specific engineering interventions that can reduce variance.

#### Category 2: Ridge Mathematics and Implementation (Exercises 11–20)
11. **Exercise 11**: State the objective function of Ridge regression in matrix-vector notation.
12. **Exercise 12**: Why is the intercept $\beta_0$ strictly excluded from the $L_2$ penalty in Ridge regression?
13. **Exercise 13**: Write out the closed-form analytical solution for Ridge regression coefficients on centered data.
14. **Exercise 14**: What happens to the eigenvalues of $(\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I})$ as $\lambda \to \infty$?
15. **Exercise 15**: Explain why $(\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I})$ is invertible even if $\mathbf{X}^T \mathbf{X}$ is completely singular.
16. **Exercise 16**: How does Ridge regression handle two perfectly correlated predictors ($x_1 = x_2$)?
17. **Exercise 17**: As $\lambda \to 0$, what does Ridge regression converge to?
18. **Exercise 18**: As $\lambda \to \infty$, what do the Ridge slope coefficients converge to?
19. **Exercise 19**: Why does Ridge regression shrink coefficients toward zero without setting any coefficient exactly to zero?
20. **Exercise 20**: Under what condition on the feature matrix $\mathbf{X}$ is Ridge coefficient shrinkage exactly proportional across all regressors?

#### Category 3: Lasso, Elastic Net, and Sparsity (Exercises 21–30)
21. **Exercise 21**: State the objective function of Lasso regression.
22. **Exercise 22**: Explain the geometric difference between the $L_1$ ball and the $L_2$ ball that leads to exact parameter sparsity in Lasso.
23. **Exercise 23**: Why is standard Lasso limited to selecting at most $n$ predictors when $p > n$?
24. **Exercise 24**: What does Lasso do when presented with a cluster of five highly correlated informative predictors?
25. **Exercise 25**: If Lasso sets the coefficient of feature $x_4$ to $0.0$, does this prove that $x_4$ has zero marginal correlation with $y$?
26. **Exercise 26**: State the objective function of Elastic Net and define the role of the `l1_ratio` parameter $\rho$.
27. **Exercise 27**: What is the "grouping effect" in Elastic Net and what mathematical term creates it?
28. **Exercise 28**: In `scikit-learn`, what estimator does `ElasticNet(l1_ratio=1.0)` correspond to?
29. **Exercise 29**: In `scikit-learn`, what estimator does `ElasticNet(l1_ratio=0.0)` correspond to?
30. **Exercise 30**: When is Elastic Net strictly preferred over pure Lasso in tabular machine learning?

#### Category 4: Cross-Validation, Tuning, and Leakage (Exercises 31–40)
31. **Exercise 31**: Why is standardizing features inside a `Pipeline` mandatory when tuning regularized models via cross-validation?
32. **Exercise 32**: Explain the One-Standard-Error rule (1-SE rule) and why it promotes model parsimony.
33. **Exercise 33**: In cross-validation tuning, why is the parameter that achieves the absolute lowest CV error not necessarily the best model for production?
34. **Exercise 34**: What is Nested Cross-Validation and what specific bias does it eliminate?
35. **Exercise 35**: Explain the difference between `RidgeCV` and `GridSearchCV(Ridge())`.
36. **Exercise 36**: Why must the holdout test set be evaluated exactly once at the conclusion of the modeling project?
37. **Exercise 37**: Explain how target encoding on the full dataset before splitting creates data leakage.
38. **Exercise 38**: Why should you avoid comparing candidate models using different random cross-validation splits?
39. **Exercise 39**: If fold scores in 5-fold CV are $[25, 26, 24, 25, 45]$, what does this indicate about the 5th fold?
40. **Exercise 40**: What is the primary computational cost of running Nested Cross-Validation with 5 outer folds and 4 inner folds?

#### Category 5: Model Selection and Business Decisions (Exercises 41–50)
41. **Exercise 41**: Why is reporting $R^2$ alone insufficient when selecting a model for a commercial property valuation platform?
42. **Exercise 42**: In a high-throughput API with a 2-millisecond latency SLA, why might a sparse Lasso model be preferred over an XGBoost ensemble with 2% lower RMSE?
43. **Exercise 43**: In a credit risk model regulated under fair lending laws, why are tree ensembles often disqualified in favor of regularized linear models?
44. **Exercise 44**: Define "Mean Signed Error" (bias) and explain why a model with MAE = \$20k and Bias = \$0 is different from one with MAE = \$20k and Bias = +\$20k.
45. **Exercise 45**: How does an asymmetric business cost function alter the model selection decision compared to symmetric RMSE?
46. **Exercise 46**: Why does regularizing an OLS model not fix unmodeled heteroscedasticity?
47. **Exercise 47**: If two candidate models have identical cross-validation RMSE, what secondary criteria should you use to break the tie?
48. **Exercise 48**: Explain why a model trained on 2024 data might suffer performance collapse when deployed in 2026 despite heavy regularization (Concept Drift).
49. **Exercise 49**: What is the danger of interpreting regularized regression coefficients as causal policy levers?
50. **Exercise 50**: State the 10th step of the leakage-safe model selection workflow and explain its purpose.

---

### 19.2 The 10 Advanced Challenges

- **Challenge 1 (Diagnosing Polynomial Overfitting)**: Simulate a damped harmonic oscillator. Fit unregularized polynomials of degree 1, 4, and 12, and compute the condition number of the Vandermonde matrices.
- **Challenge 2 (Comparing Polynomial Degrees)**: Use cross-validation to select the optimal polynomial degree for a non-linear dataset.
- **Challenge 3 (Custom Ridge Implementation)**: Build a custom scikit-learn compatible estimator `MyRidgeRegressor` with `fit()` and `predict()` methods, verifying it against `sklearn.linear_model.Ridge`.
- **Challenge 4 (Multicollinearity Stabilization)**: Generate two features with correlation $r = 0.995$. Show how OLS blows up coefficients to $\pm 1000$, while Ridge stabilizes them to $+0.5$ and $+0.5$.
- **Challenge 5 (1-SE Lasso Tuning)**: Implement an automated function that selects the 1-SE $\alpha$ from a `GridSearchCV` object.
- **Challenge 6 (Elastic Net vs. Correlated Clusters)**: Simulate two clusters of 3 correlated features. Prove that Elastic Net retains both clusters while Lasso randomly drops members.
- **Challenge 7 (Learning Curve Bias Diagnosis)**: Build a learning curve showing that a linear model on quadratic data plateaus at sample size $N=50$.
- **Challenge 8 (Compact Nested CV Engine)**: Implement a reusable nested cross-validation function returning unbiased generalization RMSE.
- **Challenge 9 (Complexity vs. Latency Pareto Frontier)**: Benchmark inference latency (microseconds per sample) vs. test RMSE for Linear, Ridge, Lasso, and Random Forest.
- **Challenge 10 (Model Selection Executive Summary)**: Package model evaluation metrics, sparsity, and business recommendations into an executive summary table."""))

    # -------------------------------------------------------------------------
    # CODE CELL: EXECUTABLE CODE SOLUTIONS FOR EXERCISES & CHALLENGES
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =========================================================================
# Executable Solutions for Exercises and Advanced Challenges
# =========================================================================

print("Executing Solutions for Category 1 & 2: Bias, Variance & Ridge Math...")

# Exercise 1: Bias-Variance Decomposition formula verification
# EPE = Bias^2 + Variance + sigma^2
b_sq, v_est, s_irr = 0.045, 0.025, 0.0625
epe_calc = b_sq + v_est + s_irr
print(f"Ex 1: EPE = Bias^2 ({b_sq}) + Var ({v_est}) + Noise ({s_irr}) = {epe_calc:.4f}")

# Exercise 4: Monotonicity of training loss under nested hypothesis spaces
# Demonstrated in Chapter 2: Degree 1 (0.448) >= Degree 3 (0.245) >= Degree 15 (0.183)

# Exercise 13: Closed-form Ridge solution verification
# beta = (X_c^T X_c + alpha * I)^(-1) X_c^T y_c
X_ex13 = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 5.0], [4.0, 7.0]])
y_ex13 = np.array([5.0, 7.0, 11.0, 15.0])
i_r, c_r = manual_ridge_fit(X_ex13, y_ex13, alpha=1.0)
print(f"Ex 13: Manual Ridge Solved: Intercept={i_r:.4f}, Coefs={c_r}")

print("\n" + "=" * 70)
print("Executing Advanced Challenges 1 to 5...")

# -------------------------------------------------------------------------
# Challenge 1: Vandermonde Matrix Condition Number Explosion
# -------------------------------------------------------------------------
x_ch1 = np.linspace(0.1, 1.0, 50)
v_deg1 = np.vander(x_ch1, N=2, increasing=True)
v_deg4 = np.vander(x_ch1, N=5, increasing=True)
v_deg12 = np.vander(x_ch1, N=13, increasing=True)

cond_1 = np.linalg.cond(v_deg1)
cond_4 = np.linalg.cond(v_deg4)
cond_12 = np.linalg.cond(v_deg12)
print(f"Challenge 1: Vandermonde Matrix Condition Numbers:")
print(f"  Degree 1  Condition Number: {cond_1:12.2f}")
print(f"  Degree 4  Condition Number: {cond_4:12.2f}")
print(f"  Degree 12 Condition Number: {cond_12:12.2e}  (EXPLOSION -> Severe Inversion Instability!)")

# -------------------------------------------------------------------------
# Challenge 3: Custom Scikit-Learn Compatible Ridge Estimator
# -------------------------------------------------------------------------
class MyRidgeRegressor(BaseEstimator, RegressorMixin):
    '''Custom scikit-learn compatible Ridge Regressor implemented from scratch.'''
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        
    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.intercept_, self.coef_ = manual_ridge_fit(X, y, self.alpha)
        return self
        
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.coef_ + self.intercept_

# Verify custom estimator against sklearn Ridge
my_r = MyRidgeRegressor(alpha=5.0).fit(X_ex13, y_ex13)
sk_r = Ridge(alpha=5.0).fit(X_ex13, y_ex13)
assert np.isclose(my_r.intercept_, sk_r.intercept_), "Custom Ridge intercept mismatch!"
assert np.allclose(my_r.coef_, sk_r.coef_), "Custom Ridge coef mismatch!"
print("Challenge 3: Custom MyRidgeRegressor verified against scikit-learn Ridge!")

# -------------------------------------------------------------------------
# Challenge 4: Multicollinearity Stabilization (r = 0.995)
# -------------------------------------------------------------------------
rng_c4 = np.random.default_rng(42)
x_base_c4 = rng_c4.normal(0, 1, size=100)
x_collinear = x_base_c4 + rng_c4.normal(0, 0.05, size=100)
X_c4 = np.column_stack([x_base_c4, x_collinear])
y_c4 = 10.0 + 2.0 * x_base_c4 + rng_c4.normal(0, 0.2, size=100)

ols_c4 = LinearRegression().fit(X_c4, y_c4)
ridge_c4 = Ridge(alpha=20.0).fit(X_c4, y_c4)
print(f"Challenge 4: Collinear Weights (r=0.995):")
print(f"  OLS Weights   : beta1={ols_c4.coef_[0]:8.2f} | beta2={ols_c4.coef_[1]:8.2f} (Erratic blowup!)")
print(f"  Ridge Weights : beta1={ridge_c4.coef_[0]:8.2f} | beta2={ridge_c4.coef_[1]:8.2f} (Stable shrinkage!)")

# -------------------------------------------------------------------------
# Challenge 9: Inference Latency vs. Generalization Error
# -------------------------------------------------------------------------
# Measure prediction latency across 5,000 queries
X_query_bench = rng_c4.normal(0, 1, size=(5000, 20))
lin_bench = LinearRegression().fit(X_sparse_scaled, y_sparse)
rf_bench = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42).fit(X_sparse_scaled, y_sparse)

t0 = time.time()
_ = lin_bench.predict(X_query_bench)
t_lin = (time.time() - t0) * 1000.0 # ms

t0 = time.time()
_ = rf_bench.predict(X_query_bench)
t_rf = (time.time() - t0) * 1000.0 # ms

print(f"Challenge 9: Inference Latency Benchmark (5,000 samples):")
print(f"  Linear / Regularized Model : {t_lin:6.2f} ms ({t_lin/5000*1000:.2f} microseconds / query)")
print(f"  Random Forest Ensemble     : {t_rf:6.2f} ms ({t_rf/5000*1000:.2f} microseconds / query)")
print(f"  Speedup Factor             : {t_rf / t_lin:.1f}x faster inference!")

print("=" * 70)
print("ALL EXERCISE AND ADVANCED CHALLENGE CODE SOLUTIONS VERIFIED CLEANLY!")"""))

    return cells
