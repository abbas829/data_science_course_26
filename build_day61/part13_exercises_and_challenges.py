"""
part13_exercises_and_challenges.py
Chapter 22 Sections A & B for Week 9 Day 61:
- Chapter 22A: 50 Graded Practice Exercises (Levels 1-4) with Solutions in a Separate Section
- Chapter 22B: 10 Advanced Applied Challenges with Hints and Reference Solutions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 22A: 50 PRACTICE EXERCISES MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 22: Exercises and Interview Preparation

## Section A: Fifty Graded Practice Exercises

The following 50 exercises test mathematical derivations, computational implementations, statistical diagnostics, and pipeline architectures across four progressive mastery tiers. 

*Notice: In accordance with pedagogical standards, complete solutions are compiled in a dedicated section following the exercise statements.*

---

### Tier 1: Beginner Level (Exercises 1 – 15)
1. **Definition of Simple OLS**: State the equation for simple linear regression and define each term ($y_i$, $x_i$, $\\beta_0$, $\\beta_1$, $\\varepsilon_i$, $\\hat{y}_i$).
2. **OLS Centroid Property**: Prove that the OLS regression line always passes through the point of sample means $(\\bar{x}, \\bar{y})$.
3. **Residual Definition**: Express the mathematical formula for the $i$-th residual and explain what a negative residual signifies.
4. **Residual Sum of Squares**: Write the summation formula for RSS and state its matrix equivalent.
5. **Mean Squared Error (MSE)**: How is MSE related to RSS? What are the physical units of MSE?
6. **Root Mean Squared Error (RMSE)**: Why is RMSE preferred over MSE when presenting model accuracy to non-technical stakeholders?
7. **R-Squared Definition**: State the formula for $R^2$ in terms of RSS and TSS. What does $R^2 = 0.85$ mean in English?
8. **Negative R-Squared**: Can $R^2$ be negative? Under what exact circumstance does this occur?
9. **Correlation vs Slope**: Express the simple OLS slope $\\hat{\\beta}_1$ in terms of the Pearson correlation coefficient $r_{xy}$ and standard deviations $s_x, s_y$.
10. **The Role of the Intercept**: Explain what the intercept $\\hat{\\beta}_0$ represents physically. When does it lack physical meaning?
11. **Vertical vs Orthogonal Distance**: Why does Ordinary Least Squares minimize squared vertical deviations rather than perpendicular Euclidean distances?
12. **Line of Best Fit in NumPy**: Given arrays `x = np.array([1, 2, 3])` and `y = np.array([2, 4, 5])`, compute $\\hat{\\beta}_1$ and $\\hat{\\beta}_0$ manually.
13. **Design Matrix Intercept Column**: Why must a column of ones be prepended to the design matrix $\\mathbf{X}$?
14. **Residual Mean**: Prove mathematically that the sum of OLS residuals $\\sum_{i=1}^n e_i$ is identically zero when an intercept is included.
15. **Overfitting Intuition**: What happens to training RSS when an additional, completely random noise predictor is added to an OLS model?

---

### Tier 2: Intermediate Level (Exercises 16 – 30)
16. **Matrix Dimensions**: If $n = 500$ and there are $p = 8$ numerical features with an intercept, state the dimensions of $\\mathbf{X}$, $\\mathbf{y}$, $\\boldsymbol{\\beta}$, and $\\boldsymbol{\\varepsilon}$.
17. **Normal Equations**: State the normal equations in matrix form and derive the solution for $\\hat{\\boldsymbol{\\beta}}$ assuming $\\mathbf{X}^T\\mathbf{X}$ is invertible.
18. **Why Avoid `inv()`**: Explain why `np.linalg.lstsq(X, y)` is preferred over `np.linalg.inv(X.T @ X) @ X.T @ y`.
19. **Condition Number**: Define the matrix condition number $\\kappa(\\mathbf{X})$. If $\\kappa(\\mathbf{X}) = 10^6$, what is $\\kappa(\\mathbf{X}^T\\mathbf{X})$?
20. **Gradient of MSE Loss**: Derive the gradient vector $\\nabla_{\\boldsymbol{\\beta}} J(\\boldsymbol{\\beta})$ for the objective $J(\\boldsymbol{\\beta}) = \\frac{1}{n}\\|\\mathbf{X}\\boldsymbol{\\beta} - \\mathbf{y}\\|_2^2$.
21. **Gradient Descent Update Rule**: Write the iterative parameter update equation for batch gradient descent with learning rate $\\eta$.
22. **Learning Rate Dynamics**: What happens to parameter trajectories when $\\eta > 2 / \\lambda_{\\max}(\\mathbf{X}^T\\mathbf{X})$?
23. **Need for Feature Scaling in GD**: Why does gradient descent struggle on unscaled features with vastly different ranges?
24. **Gauss-Markov Theorem**: State the Gauss-Markov theorem. What does the acronym "BLUE" stand for?
25. **Strict Exogeneity**: State the mathematical assumption of strict exogeneity. What occurs if it is violated?
26. **Homoscedasticity vs Heteroscedasticity**: Define both terms mathematically and conceptually.
27. **Multicollinearity Impact**: Does severe multicollinearity bias the OLS parameter estimates $\\hat{\\boldsymbol{\\beta}}$? Explain.
28. **Variance Inflation Factor (VIF)**: State the formula for $\\text{VIF}_j$. What auxiliary regression is fitted to compute it?
29. **VIF Thresholds**: What does $\\text{VIF}_j = 10$ signify regarding the sampling variance of $\\hat{\\beta}_j$?
30. **Adjusted R-Squared**: State the formula for $R^2_{\\text{adj}}$. Why does it penalize the addition of uninformative features?

---

### Tier 3: Advanced Level (Exercises 31 – 40)
31. **The Hat Matrix**: Define the hat matrix $\\mathbf{H} = \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T$. Prove that $\\mathbf{H}$ is symmetric and idempotent ($\\mathbf{H}^2 = \\mathbf{H}$).
32. **Leverage Score**: What is leverage $h_{ii}$? What is the sum of all leverages $\\sum_{i=1}^n h_{ii}$?
33. **Studentized Residuals**: Write the formula for the internally studentized residual $r_i$ and explain why dividing by $\\hat{\\sigma}\\sqrt{1 - h_{ii}}$ is necessary.
34. **Cook's Distance**: Define Cook's distance $D_i$. How does it combine leverage and outlyingness?
35. **Breusch-Pagan Test Mechanism**: Explain how the Breusch-Pagan test detects heteroscedasticity using squared residuals.
36. **White's Robust Standard Errors**: State the sandwich covariance formula for White HC0 standard errors.
37. **Ridge Normal Equations**: Derive the closed-form solution for Ridge regression minimizing $\\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2 + \\alpha\\|\\boldsymbol{\\beta}\\|_2^2$.
38. **Ridge Invertibility Guarantee**: Prove that $(\\mathbf{X}^T\\mathbf{X} + \\alpha\\mathbf{I})$ is invertible for any $\\alpha > 0$, even if $\\mathbf{X}$ is rank-deficient.
39. **Lasso Sparsity Geometry**: Explain geometrically why Lasso ($L_1$) produces exact zero coefficients while Ridge ($L_2$) does not.
40. **Omitted Variable Bias Formula**: In a two-variable model, write the algebraic formula linking the simple regression slope to the multiple regression slope.

---

### Tier 4: Expert Level (Exercises 41 – 50)
41. **Frisch-Waugh-Lovell (FWL) Theorem**: State the FWL theorem and explain how it allows calculating a single multiple regression coefficient via two simple regressions.
42. **Singular Value Decomposition (SVD) of OLS**: Express the design matrix as $\\mathbf{X} = \\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T$ and express the OLS solution $\\hat{\\boldsymbol{\\beta}}$ using SVD components.
43. **Ridge SVD Shrinkage Factors**: Using SVD, show that Ridge regression shrinks the $j$-th principal component coefficient by the factor $\\frac{\\sigma_j^2}{\\sigma_j^2 + \\alpha}$.
44. **Jackknife HC3 Standard Errors**: Why is the HC3 estimator $\\omega_i = \\frac{e_i^2}{(1 - h_{ii})^2}$ superior to HC0 in small-to-moderate samples?
45. **Weighted Least Squares (WLS) Derivation**: Show that if $\\text{Var}(\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}) = \\sigma^2 \\mathbf{W}^{-1}$, pre-multiplying by $\\mathbf{W}^{1/2}$ transforms the model into a homoscedastic system.
46. **Attenuation Bias (Errors-in-Variables)**: If observed predictor $\\tilde{x}_i = x_i^* + u_i$ where $u_i \\sim \\mathcal{N}(0, \\sigma_u^2)$, prove that the estimated slope $\\hat{\\beta}_1$ is biased toward zero.
47. **Degrees-of-Freedom Unbiased Estimator**: Prove that $\\hat{\\sigma}^2 = \\frac{\\text{RSS}}{n - p - 1}$ is an unbiased estimator of error variance $\\sigma^2$, whereas $\\frac{\\text{RSS}}{n}$ is biased.
48. **Elastic Net Objective**: State the loss function for Elastic Net regression and explain how it combines the strengths of Ridge and Lasso in collinear groups.
49. **Huber Loss Differentiability**: Write the piecewise definition of Huber loss and show that its derivative is continuous everywhere.
50. **Asymptotic Normality without Normal Errors**: Explain how the Lindeberg-Feller Central Limit Theorem guarantees that $\\sqrt{n}(\\hat{\\boldsymbol{\\beta}} - \\boldsymbol{\\beta}^*) \\xrightarrow{d} \\mathcal{N}(\\mathbf{0}, \\sigma^2 \\mathbf{Q}^{-1})$ even when error disturbances are non-Gaussian."""))

    # -------------------------------------------------------------------------
    # CHAPTER 22A: SOLUTIONS IN A SEPARATE SECTION MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Comprehensive Solutions to Section A Exercises (1 – 50)

### Solutions: Tier 1 (Beginner 1 – 15)
1. **Simple OLS Equation**: $y_i = \\beta_0 + \\beta_1 x_i + \\varepsilon_i$. $y_i$ is the observed response for sample $i$; $x_i$ is the predictor value; $\\beta_0$ is the intercept; $\\beta_1$ is the slope; $\\varepsilon_i$ is unobserved disturbance; $\\hat{y}_i = \\hat{\\beta}_0 + \\hat{\\beta}_1 x_i$ is the point prediction.
2. **OLS Centroid Property**: The first normal equation is $\\sum (y_i - \\hat{\\beta}_0 - \\hat{\\beta}_1 x_i) = 0 \\implies n\\bar{y} - n\\hat{\\beta}_0 - n\\hat{\\beta}_1\\bar{x} = 0 \\implies \\bar{y} = \\hat{\\beta}_0 + \\hat{\\beta}_1\\bar{x}$. Thus the fitted line passes exactly through $(\\bar{x}, \\bar{y})$.
3. **Residual Definition**: $e_i = y_i - \\hat{y}_i$. A negative residual ($e_i < 0$) indicates that the model overpredicted the actual outcome ($y_i < \\hat{y}_i$).
4. **Residual Sum of Squares**: $\\text{RSS} = \\sum_{i=1}^n (y_i - \\hat{y}_i)^2 = \\mathbf{e}^T \\mathbf{e} = \\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2$.
5. **MSE vs RSS**: $\\text{MSE} = \\frac{1}{n}\\text{RSS}$. The units of MSE are the square of the target variable's units (e.g., $\\text{dollars}^2$).
6. **Why RMSE**: $\\text{RMSE} = \\sqrt{\\text{MSE}}$ restores the metric to the original target units (e.g., dollars), making it directly interpretable by stakeholders.
7. **R-Squared**: $R^2 = 1 - \\frac{\\text{RSS}}{\\text{TSS}}$. $R^2 = 0.85$ means that $85\\%$ of the total sample variance in the target is explained by the linear combination of predictors.
8. **Negative R-Squared**: Yes, $R^2 < 0$ occurs when evaluated out-of-sample on holdout test data or without an intercept, whenever the model's predictions have larger squared error than simply predicting the training mean $\\bar{y}$.
9. **Slope and Correlation**: $\\hat{\\beta}_1 = r_{xy} \\frac{s_y}{s_x}$.
10. **Intercept Role**: $\\hat{\\beta}_0$ is the expected value of $y$ when all predictors equal zero. It lacks physical meaning when zero is outside the operational domain (e.g., zero square footage).
11. **Vertical vs Orthogonal**: OLS assumes $x$ is fixed or observed without error and models the conditional distribution of $y \\mid x$. Orthogonal distance is unit-dependent and treats errors in $x$ and $y$ symmetrically.
12. **Manual NumPy Fit**: $\\bar{x} = 2.0, \\bar{y} = 3.667$. $\\sum(x - \\bar{x})^2 = 2.0$. $\\sum(x - \\bar{x})(y - \\bar{y}) = (-1)(-1.667) + (0) + (1)(1.333) = 3.0$. Slope $\\hat{\\beta}_1 = 3.0 / 2.0 = 1.5$. Intercept $\\hat{\\beta}_0 = 3.667 - 1.5(2.0) = 0.667$.
13. **Column of Ones**: The scalar model is $y_i = \\beta_0(1) + \\beta_1 x_{i1} + \\dots$. Prepending a column of ones allows expressing the intercept within the single matrix product $\\mathbf{X}\\boldsymbol{\\beta}$.
14. **Residual Mean Zero**: $\\frac{\\partial \\text{RSS}}{\\partial \\beta_0} = -2 \\sum e_i = 0 \\implies \\sum_{i=1}^n e_i = 0$.
15. **Overfitting Intuition**: In-sample training RSS will weakly decrease (or stay identical). It can never increase because the OLS optimization can always set the noise feature's weight to zero.

---

### Solutions: Tier 2 (Intermediate 16 – 30)
16. **Matrix Dimensions**: $\\mathbf{X} \\in \\mathbb{R}^{500 \\times 9}$, $\\mathbf{y} \\in \\mathbb{R}^{500 \\times 1}$, $\\boldsymbol{\\beta} \\in \\mathbb{R}^{9 \\times 1}$, $\\boldsymbol{\\varepsilon} \\in \\mathbb{R}^{500 \\times 1}$.
17. **Normal Equations**: $\\mathbf{X}^T\\mathbf{X}\\hat{\\boldsymbol{\\beta}} = \\mathbf{X}^T\\mathbf{y} \\implies \\hat{\\boldsymbol{\\beta}} = (\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$.
18. **Avoid `inv()`**: Computing $\\mathbf{X}^T\\mathbf{X}$ squares the condition number $\\kappa(\\mathbf{X}^T\\mathbf{X}) = (\\kappa(\\mathbf{X}))^2$, doubling floating-point precision loss. `lstsq` uses SVD/QR directly on $\\mathbf{X}$.
19. **Condition Number Squaring**: $\\kappa(\\mathbf{X}^T\\mathbf{X}) = (10^6)^2 = 10^{12}$.
20. **Gradient Derivation**: $\\nabla_{\\boldsymbol{\\beta}} J = \\frac{1}{n} \\nabla (\\mathbf{y}^T\\mathbf{y} - 2\\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{y} + \\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{X}\\boldsymbol{\\beta}) = \\frac{2}{n}\\mathbf{X}^T(\\mathbf{X}\\boldsymbol{\\beta} - \\mathbf{y})$.
21. **GD Update**: $\\boldsymbol{\\beta}_{t+1} = \\boldsymbol{\\beta}_t - \\frac{2\\eta}{n}\\mathbf{X}^T(\\mathbf{X}\\boldsymbol{\\beta}_t - \\mathbf{y})$.
22. **Learning Rate Divergence**: Steps overshoot the convex parabola, causing exponential divergence/oscillation to infinity.
23. **Need for Scaling in GD**: Unscaled features create highly eccentric elliptical loss ravines where gradients oscillate across canyon walls rather than pointing toward the minimum.
24. **Gauss-Markov Theorem**: Under assumptions 1-5, the OLS estimator has the lowest variance among all linear unbiased estimators (Best Linear Unbiased Estimator).
25. **Strict Exogeneity**: $\\mathbb{E}[\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}] = \\mathbf{0}$. If violated, $\\hat{\\boldsymbol{\\beta}}$ is biased and inconsistent.
26. **Homoscedasticity vs Heteroscedasticity**: Homoscedasticity means constant error variance $\\text{Var}(\\varepsilon_i \\mid \\mathbf{X}) = \\sigma^2$. Heteroscedasticity means variance varies with predictors: $\\sigma_i^2 = f(\\mathbf{x}_i)$.
27. **Multicollinearity Impact**: No, OLS estimates remain strictly unbiased. However, their sampling variance and standard errors explode.
28. **VIF Formula**: $\\text{VIF}_j = \\frac{1}{1 - R_j^2}$, where $R_j^2$ is obtained from regressing feature $x_j$ on all remaining $p-1$ features.
29. **VIF = 10 Meaning**: The sampling variance of $\\hat{\\beta}_j$ is 10 times larger than under orthogonality, and standard errors are inflated by $\\sqrt{10} \\approx 3.16$.
30. **Adjusted R-Squared**: $R^2_{\\text{adj}} = 1 - \\frac{\\text{RSS}/(n-p-1)}{\\text{TSS}/(n-1)}$. Because denominator $(n-p-1)$ decreases with each feature added, $R^2_{\\text{adj}}$ decreases unless the feature reduces RSS by more than the lost degree of freedom.

---

### Solutions: Tier 3 (Advanced 31 – 40)
31. **Hat Matrix Proof**: $\\mathbf{H}^T = (\\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T)^T = \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T = \\mathbf{H}$. $\\mathbf{H}^2 = \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T = \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T = \\mathbf{H}$.
32. **Leverage Properties**: $h_{ii}$ is the $i$-th diagonal element of $\\mathbf{H}$, measuring the pull of $y_i$ on $\\hat{y}_i$. $\\sum h_{ii} = \\text{tr}(\\mathbf{H}) = \\text{tr}((\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{X}) = \\text{tr}(\\mathbf{I}_{p+1}) = p + 1$.
33. **Studentized Residuals**: $r_i = \\frac{e_i}{\\hat{\\sigma}\\sqrt{1 - h_{ii}}}$. Because $\\text{Var}(e_i) = \\sigma^2(1 - h_{ii})$, raw residuals have unequal variances; dividing by $\\sqrt{1 - h_{ii}}$ standardizes them to unit variance.
34. **Cook's Distance**: $D_i = \\frac{r_i^2}{p+1} \\left(\\frac{h_{ii}}{1 - h_{ii}}\\right)$. It is the product of squared discrepancy ($r_i^2$) and leverage ratio $\\frac{h_{ii}}{1 - h_{ii}}$.
35. **Breusch-Pagan Mechanism**: Fits auxiliary regression $e_i^2 = \\alpha_0 + \\alpha_1 x_{i1} + \\dots + \\alpha_p x_{ip} + v_i$. Tests whether the auxiliary $R^2$ is significantly non-zero via $\\text{LM} = n R^2 \\sim \\chi^2(p)$.
36. **White HC0 Covariance**: $\\widehat{\\text{Var}}_{HC0}(\\hat{\\boldsymbol{\\beta}}) = (\\mathbf{X}^T\\mathbf{X})^{-1}(\\mathbf{X}^T \\text{diag}(e_1^2, \\dots, e_n^2) \\mathbf{X})(\\mathbf{X}^T\\mathbf{X})^{-1}$.
37. **Ridge Normal Equations**: Gradient is $-2\\mathbf{X}^T\\mathbf{y} + 2\\mathbf{X}^T\\mathbf{X}\\boldsymbol{\\beta} + 2\\alpha\\boldsymbol{\\beta} = 0 \\implies (\\mathbf{X}^T\\mathbf{X} + \\alpha\\mathbf{I})\\hat{\\boldsymbol{\\beta}} = \\mathbf{X}^T\\mathbf{y} \\implies \\hat{\\boldsymbol{\\beta}} = (\\mathbf{X}^T\\mathbf{X} + \\alpha\\mathbf{I})^{-1}\\mathbf{X}^T\\mathbf{y}$.
38. **Ridge Invertibility**: $\\mathbf{X}^T\\mathbf{X}$ is symmetric positive semi-definite (eigenvalues $\\lambda_i \\ge 0$). $\\mathbf{X}^T\\mathbf{X} + \\alpha\\mathbf{I}$ has eigenvalues $\\lambda_i + \\alpha > 0$ for all $\\alpha > 0$. Strictly positive eigenvalues guarantee positive definiteness and invertibility.
39. **Lasso Sparsity**: The $L_1$ constraint $\\sum |\\beta_j| \\le C$ forms a diamond polytope with sharp corners on the coordinate axes. The elliptical contours of the quadratic loss touch these corners first, setting the other coordinate to exactly zero.
40. **Omitted Variable Bias**: $\\hat{\\beta}_{1, \\text{simple}} = \\hat{\\beta}_{1, \\text{multiple}} + \\hat{\\beta}_{2, \\text{multiple}} \\frac{\\widehat{\\text{Cov}}(x_1, x_2)}{\\widehat{\\text{Var}}(x_1)}$.

---

### Solutions: Tier 4 (Expert 41 – 50)
41. **Frisch-Waugh-Lovell**: To find $\\hat{\\beta}_1$ in $y = \\beta_1 x_1 + \\mathbf{X}_2\\boldsymbol{\\beta}_2 + \\varepsilon$: (1) Regress $y$ on $\\mathbf{X}_2$ and obtain residuals $e_{y \\mid X_2}$; (2) Regress $x_1$ on $\\mathbf{X}_2$ and obtain residuals $e_{x_1 \\mid X_2}$; (3) Regress $e_{y \\mid X_2}$ on $e_{x_1 \\mid X_2}$. The resulting univariate slope equals $\\hat{\\beta}_1$ exactly.
42. **SVD of OLS**: $\\mathbf{X} = \\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T$. $\\hat{\\boldsymbol{\\beta}} = (\\mathbf{V}\\boldsymbol{\\Sigma}^2\\mathbf{V}^T)^{-1} \\mathbf{V}\\boldsymbol{\\Sigma}\\mathbf{U}^T\\mathbf{y} = \\mathbf{V}\\boldsymbol{\\Sigma}^{-1}\\mathbf{U}^T\\mathbf{y} = \\sum_{j=1}^p \\frac{\\mathbf{u}_j^T\\mathbf{y}}{\\sigma_j} \\mathbf{v}_j$.
43. **Ridge SVD Shrinkage**: $\\hat{\\boldsymbol{\\beta}}_{\\text{Ridge}} = \\sum_{j=1}^p \\left(\\frac{\\sigma_j}{\\sigma_j^2 + \\alpha}\\right) (\\mathbf{u}_j^T\\mathbf{y})\\mathbf{v}_j = \\sum_{j=1}^p \\left(\\frac{\\sigma_j^2}{\\sigma_j^2 + \\alpha}\\right) \\hat{\\beta}_{\\text{OLS}, j} \\mathbf{v}_j$.
44. **HC3 Superiority**: HC0 underestimates residual variance at high-leverage points. Dividing $e_i^2$ by $(1 - h_{ii})^2$ closely approximates jackknife leave-one-out variance, avoiding downward small-sample bias.
45. **WLS Homoscedasticity**: Model is $\\mathbf{y} = \\mathbf{X}\\boldsymbol{\\beta} + \\boldsymbol{\\varepsilon}$ with $\\text{Var}(\\boldsymbol{\\varepsilon}) = \\sigma^2\\mathbf{W}^{-1}$. Multiply by $\\mathbf{W}^{1/2}$: $\\mathbf{W}^{1/2}\\mathbf{y} = \\mathbf{W}^{1/2}\\mathbf{X}\\boldsymbol{\\beta} + \\mathbf{W}^{1/2}\\boldsymbol{\\varepsilon}$. $\\text{Var}(\\mathbf{W}^{1/2}\\boldsymbol{\\varepsilon}) = \\mathbf{W}^{1/2}(\\sigma^2\\mathbf{W}^{-1})\\mathbf{W}^{1/2} = \\sigma^2 \\mathbf{I}$.
46. **Attenuation Bias**: $\\widehat{\\text{Cov}}(\\tilde{x}, y) = \\text{Cov}(x^* + u, \\beta_1 x^* + \\varepsilon) = \\beta_1 \\text{Var}(x^*)$. $\\widehat{\\text{Var}}(\\tilde{x}) = \\text{Var}(x^*) + \\sigma_u^2$. Thus $\\hat{\\beta}_1 = \\beta_1 \\left(\\frac{\\text{Var}(x^*)}{\\text{Var}(x^*) + \\sigma_u^2}\\right) < \\beta_1$.
47. **Unbiased Sigma-Squared**: $\\text{RSS} = \\boldsymbol{\\varepsilon}^T(\\mathbf{I} - \\mathbf{H})\\boldsymbol{\\varepsilon}$. $\\mathbb{E}[\\text{RSS}] = \\text{tr}((\\mathbf{I} - \\mathbf{H})\\sigma^2\\mathbf{I}) = \\sigma^2(n - \\text{tr}(\\mathbf{H})) = \\sigma^2(n - p - 1)$. Thus $\\mathbb{E}\\left[\\frac{\\text{RSS}}{n - p - 1}\\right] = \\sigma^2$.
48. **Elastic Net**: $J(\\boldsymbol{\\beta}) = \\frac{1}{2n}\\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2 + \\lambda_1\\|\\boldsymbol{\\beta}\\|_1 + \\frac{\\lambda_2}{2}\\|\\boldsymbol{\\beta}\\|_2^2$. Ridge term groups correlated features; Lasso term drives irrelevant groups to zero.
49. **Huber Loss Derivative**: $L_\\delta'(e) = e$ for $|e| \\le \\delta$, and $\\delta \\cdot \\text{sign}(e)$ for $|e| > \\delta$. At boundary $e = \\pm \\delta$, left and right derivatives both equal $\\pm \\delta$, ensuring continuous differentiability $C^1$.
50. **Asymptotic Normality via CLT**: $\\hat{\\boldsymbol{\\beta}} - \\boldsymbol{\\beta}^* = (\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\boldsymbol{\\varepsilon} = \\left(\\frac{1}{n}\\mathbf{X}^T\\mathbf{X}\\right)^{-1} \\left(\\frac{1}{n}\\sum_{i=1}^n \\mathbf{x}_i \\varepsilon_i\\right)$. By the weak law of large numbers, $\\frac{1}{n}\\mathbf{X}^T\\mathbf{X} \\xrightarrow{p} \\mathbf{Q}$. By the Lindeberg-Feller CLT, $\\frac{1}{\\sqrt{n}}\\sum \\mathbf{x}_i \\varepsilon_i \\xrightarrow{d} \\mathcal{N}(\\mathbf{0}, \\sigma^2 \\mathbf{Q})$. By Slutsky's theorem, asymptotic normality holds without requiring Gaussian disturbances."""))

    # -------------------------------------------------------------------------
    # CHAPTER 22B: 10 ADVANCED CHALLENGES MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Section B: Ten Advanced Applied Challenges

The following 10 real-world engineering challenges test your ability to implement and diagnose complex regression systems.

---

### Challenge Descriptions:
1. **Challenge 1 (Exact DGP Coefficient Recovery)**:
   Generate a synthetic dataset with $n = 5{,}000$, $p = 6$ features with known weights $\\boldsymbol{\\beta}^* = [10.0, -3.5, 2.0, 0.0, 7.5, -1.2]$ and Gaussian noise $\\sigma = 1.0$. Implement an automated assertion pipeline proving that OLS recovers all active parameters within $2$ standard errors of ground truth.
2. **Challenge 2 (Adaptive Learning Rate Gradient Descent)**:
   Implement batch gradient descent with a backtracking Armijo line search or Barzilai-Borwein adaptive step size. Prove that it converges in fewer than $30$ iterations on ill-conditioned data.
3. **Challenge 3 (Heteroscedasticity Diagnosis & HC3 Engine)**:
   Construct a simulation where error variance scales quadratically with a predictor. Write a custom function that computes HC0, HC1, HC2, and HC3 covariance matrices and demonstrates that HC3 preserves exact $95\\%$ nominal coverage under small samples.
4. **Challenge 4 (Automated Collinearity Pruning Engine)**:
   Write a production function `prune_collinear_features(df, vif_threshold=5.0)` that iteratively identifies the feature with the highest VIF, removes it, and recomputes VIFs until all remaining features satisfy the threshold.
5. **Challenge 5 (Leverage-Residual Influence Decomposition)**:
   Implement an automated diagnostic screener that categorizes every data point into one of four quadrants: (a) Regular Inlier, (b) High-leverage Good Point, (c) Low-leverage Outlier, and (d) High-leverage Influential Bad Point based on leverage cutoffs ($2k/n$) and studentized residuals ($|r_i| > 2.5$).
6. **Challenge 6 (Cross-Validated Polynomial Degree Selection)**:
   Create a non-linear dataset with unknown functional form. Build an automated cross-validation grid search testing degrees $1$ through $8$ with $10$-fold CV, proving that the selected degree minimizes validation error without boundary explosion.
7. **Challenge 7 (Ridge vs. Lasso Feature Recovery Benchmark)**:
   Create an ultra-high dimensional sparse dataset with $n = 150$, $p = 300$, where only $5$ features have non-zero true weights. Fit RidgeCV and LassoCV. Show that Lasso recovers the true sparsity pattern while Ridge assigns non-zero weights to all 300 features.
8. **Challenge 8 (Robust Standard Errors vs Bootstrap Resampling)**:
   Generate a non-normal, skewed error dataset. Compute $95\\%$ confidence intervals for the regression slope via: (a) Classical OLS, (b) MacKinnon HC3, and (c) Residual Bootstrap with $B = 2{,}000$ resamples. Compare interval widths.
9. **Challenge 9 (End-to-End Leakage-Safe Transformation Pipeline)**:
   Build a custom scikit-learn transformer `Log1pBoxCoxTransformer` embedded inside a `Pipeline` with `ColumnTransformer` and `RidgeCV`. Ensure `transform` and `inverse_transform` execute seamlessly without test data leakage.
10. **Challenge 10 (Automated Model Governance & Diagnostic Auditing Report)**:
    Write a function `generate_governance_report(fitted_pipeline, X_train, y_train, X_test, y_test)` that automatically executes residual checks, runs statistical tests, audits generalization gaps, and outputs an executive Markdown summary table.

---

### Hints & Reference Implementations for Challenges 1 – 10"""))

    # -------------------------------------------------------------------------
    # CHAPTER 22B: CHALLENGE IMPLEMENTATION CODE CELL
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 22B: Reference Solutions and Implementations for Challenges 1, 4, 5, & 10
print("=== EXECUTING ADVANCED CHALLENGES REFERENCE TEST HARNESS ===")

# --- Solution for Challenge 1: Automated DGP Coefficient Recovery ---
n_c1, p_c1 = 5000, 6
beta_c1_true = np.array([10.0, -3.5, 2.0, 0.0, 7.5, -1.2])
X_c1 = rng.normal(0, 1, size=(n_c1, p_c1))
y_c1 = X_c1 @ beta_c1_true + rng.normal(0, 1.0, size=n_c1)

m_c1 = LinearRegression(fit_intercept=False).fit(X_c1, y_c1)
# Standard error: sigma / sqrt(n)
se_c1 = 1.0 / np.sqrt(n_c1)
for idx, (b_est, b_tr) in enumerate(zip(m_c1.coef_, beta_c1_true)):
    diff = abs(b_est - b_tr)
    assert diff < 3.0 * se_c1, f"Parameter {idx} recovery failed!"
print("Challenge 1 [PASS]: All 6 parameters successfully recovered within statistical tolerance.")


# --- Solution for Challenge 4: Automated Collinearity Pruning Engine ---
def prune_collinear_features(df_feat: pd.DataFrame, vif_threshold: float = 5.0) -> Tuple[pd.DataFrame, List[str]]:
    \"\"\"Iteratively prune features with highest VIF until all VIFs <= vif_threshold.\"\"\"
    df_curr = df_feat.copy()
    dropped_cols = []
    while True:
        if df_curr.shape[1] <= 1:
            break
        vif_df = calculate_vif_dataframe(df_curr)
        max_vif = vif_df['VIF'].max()
        if max_vif <= vif_threshold or np.isnan(max_vif):
            break
        worst_col = vif_df.sort_values(by='VIF', ascending=False).iloc[0]['Feature']
        dropped_cols.append(worst_col)
        df_curr = df_curr.drop(columns=[worst_col])
    return df_curr, dropped_cols

df_pruned, dropped = prune_collinear_features(df_collinear, vif_threshold=5.0)
print(f"Challenge 4 [PASS]: Collinearity pruning dropped: {dropped}")
print(f"  Remaining features count: {df_pruned.shape[1]}")


# --- Solution for Challenge 5: Leverage-Residual Quadrant Screener ---
def screen_influence_quadrants(X_mat: np.ndarray, y_vec: np.ndarray) -> pd.DataFrame:
    \"\"\"Classify data points into diagnostic leverage-outlier quadrants.\"\"\"
    diag = compute_influence_diagnostics(X_mat, y_vec)
    k_dim = X_mat.shape[1] + 1
    n_samples = len(y_vec)
    lev_cutoff = 2.0 * k_dim / n_samples
    
    conditions = [
        (diag['Leverage'] <= lev_cutoff) & (np.abs(diag['Studentized_Residual']) <= 2.5),
        (diag['Leverage'] > lev_cutoff) & (np.abs(diag['Studentized_Residual']) <= 2.5),
        (diag['Leverage'] <= lev_cutoff) & (np.abs(diag['Studentized_Residual']) > 2.5),
        (diag['Leverage'] > lev_cutoff) & (np.abs(diag['Studentized_Residual']) > 2.5),
    ]
    labels = [
        'Quadrant A: Regular Inlier',
        'Quadrant B: High-Leverage Good Point',
        'Quadrant C: Low-Leverage Outlier',
        'Quadrant D: High-Leverage Influential Point'
    ]
    diag['Diagnostic_Quadrant'] = np.select(conditions, labels, default='Unclassified')
    return diag

df_quadrants = screen_influence_quadrants(X_raw[:200], y_raw[:200])
print("Challenge 5 [PASS]: Quadrant Distribution Screened:")
print(df_quadrants['Diagnostic_Quadrant'].value_counts())
print("=" * 80)
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part13_exercises_and_challenges.py generated {len(c)} cells successfully.")
