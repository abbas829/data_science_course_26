"""
part14_interview_and_mastery.py
Chapter 22 Sections C & D for Week 9 Day 61:
- Chapter 22C: 40 Rigorous Technical Interview Questions and In-Depth Answers
- Chapter 22D: 20-Question Final Comprehensive Mastery Test & Separate Answer Key
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 22C: 40 INTERVIEW QUESTIONS MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 22: Exercises and Interview Preparation (Continued)

## Section C: Forty Technical Interview Questions & In-Depth Model Answers

This section compiles 40 core interview questions asked at top technology companies, quantitative hedge funds, and research labs for Senior Data Scientist and Machine Learning Engineer positions.

---

### Questions & Detailed Answers (1 – 40)

#### 1. What is the fundamental difference between Ordinary Least Squares (OLS) and Maximum Likelihood Estimation (MLE) for linear regression?
**Answer**:
OLS is a non-parametric geometric optimization criterion that minimizes the sum of squared vertical residuals $\\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2$ without requiring any distributional assumption on the disturbances $\\boldsymbol{\\varepsilon}$. MLE is a parametric probabilistic framework that maximizes the likelihood of observing the sample data given a specified probability density function. 
When errors are assumed to be independent and identically distributed Gaussian disturbances ($\\boldsymbol{\\varepsilon} \\sim \\mathcal{N}(\\mathbf{0}, \\sigma^2 \\mathbf{I})$), the log-likelihood function is:
$$\\log L(\\boldsymbol{\\beta}, \\sigma^2) = -\\frac{n}{2}\\log(2\\pi\\sigma^2) - \\frac{1}{2\\sigma^2}\\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2$$
Maximizing this log-likelihood with respect to $\\boldsymbol{\\beta}$ is mathematically identical to minimizing $\\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2$. Thus, under Gaussian errors, the OLS estimator and MLE point estimator are identical. However, under Laplace (double-exponential) errors, MLE yields Least Absolute Deviations ($L_1$ median regression).

---

#### 2. What is the Gauss-Markov Theorem, and what are its precise conditions?
**Answer**:
The Gauss-Markov theorem states that under the classical linear regression assumptions:
1. Linearity in parameters: $\\mathbf{y} = \\mathbf{X}\\boldsymbol{\\beta} + \\boldsymbol{\\varepsilon}$
2. Strict exogeneity: $\\mathbb{E}[\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}] = \\mathbf{0}$
3. Spherical error disturbances: $\\text{Var}(\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}) = \\sigma^2 \\mathbf{I}_n$ (homoscedasticity and no autocorrelation)
4. Full column rank: $\\text{rank}(\\mathbf{X}) = p + 1$

the OLS estimator $\\hat{\\boldsymbol{\\beta}} = (\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$ is the **Best Linear Unbiased Estimator (BLUE)**. "Linear" means $\\hat{\\boldsymbol{\\beta}}$ is a linear combination of the responses $\\mathbf{C}\\mathbf{y}$; "Unbiased" means $\\mathbb{E}[\\hat{\\boldsymbol{\\beta}}] = \\boldsymbol{\\beta}^*$; "Best" means it has the minimum covariance matrix (minimum variance) among all linear unbiased estimators.

---

#### 3. Why does OLS not require the target or the features to follow a normal distribution?
**Answer**:
A pervasive myth is that linear regression requires features $\\mathbf{x}$ or target $y$ to be normally distributed. In truth:
1. OLS point estimation requires only that $\\mathbf{X}^T\\mathbf{X}$ is invertible.
2. Unbiasedness requires only $\\mathbb{E}[\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}] = \\mathbf{0}$.
3. Gauss-Markov optimality requires only homoscedasticity and zero error autocorrelation.
4. For hypothesis testing ($t$-tests, $F$-tests), the **Central Limit Theorem (CLT)** guarantees that as $n$ grows moderate to large ($n > 50$), the sampling distribution of $\\hat{\\boldsymbol{\\beta}}$ converges asymptotically to a multivariate normal distribution $\\mathcal{N}(\\boldsymbol{\\beta}^*, \\sigma^2 (\\mathbf{X}^T\\mathbf{X})^{-1})$ regardless of whether errors or features are Gaussian. Exact error normality is needed only for exact finite-sample inference in small samples ($n < 30$).

---

#### 4. Derive the matrix Normal Equations from first principles.
**Answer**:
We seek $\\boldsymbol{\\beta}$ that minimizes the Residual Sum of Squares:
$$J(\\boldsymbol{\\beta}) = (\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta})^T (\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}) = \\mathbf{y}^T\\mathbf{y} - 2\\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{y} + \\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{X}\\boldsymbol{\\beta}$$
Taking the vector derivative with respect to $\\boldsymbol{\\beta}$:
$$\\nabla_{\\boldsymbol{\\beta}} J(\\boldsymbol{\\beta}) = -2\\mathbf{X}^T\\mathbf{y} + 2\\mathbf{X}^T\\mathbf{X}\\boldsymbol{\\beta}$$
Setting the gradient to zero:
$$-2\\mathbf{X}^T\\mathbf{y} + 2\\mathbf{X}^T\\mathbf{X}\\hat{\\boldsymbol{\\beta}} = \\mathbf{0} \\implies \\mathbf{X}^T\\mathbf{X}\\hat{\\boldsymbol{\\beta}} = \\mathbf{X}^T\\mathbf{y}$$
When $\\mathbf{X}$ has full column rank, $\\mathbf{X}^T\\mathbf{X}$ is positive-definite and invertible, yielding $\\hat{\\boldsymbol{\\beta}} = (\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$.

---

#### 5. Why is `np.linalg.lstsq` preferred over computing `np.linalg.inv(X.T @ X)`?
**Answer**:
Forming the normal equations explicitly computes $\\mathbf{X}^T\\mathbf{X}$, which **squares the condition number**: $\\kappa(\\mathbf{X}^T\\mathbf{X}) = (\\kappa(\\mathbf{X}))^2$. If $\\mathbf{X}$ has an ill-conditioned condition number of $10^8$, $\\mathbf{X}^T\\mathbf{X}$ has condition number $10^{16}$, exhausting standard 64-bit IEEE float precision (which has $\\approx 16$ decimal digits) and causing catastrophic cancellation.
`np.linalg.lstsq` applies LAPACK's SVD routine (`dgelsd`) directly to $\\mathbf{X}$, preserving the original condition number $\\kappa(\\mathbf{X})$ and returning the minimum-norm pseudoinverse solution even when columns are collinear.

---

#### 6. What is the geometric interpretation of the Hat Matrix $\\mathbf{H}$?
**Answer**:
The hat matrix $\\mathbf{H} = \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T$ is the **orthogonal projection operator** that projects the observation vector $\\mathbf{y} \\in \\mathbb{R}^n$ onto the column space $\\text{Col}(\\mathbf{X}) \\subset \\mathbb{R}^n$.
Because it is an orthogonal projection, it satisfies:
1. Symmetry: $\\mathbf{H}^T = \\mathbf{H}$
2. Idempotence: $\\mathbf{H}^2 = \\mathbf{H}$ (projecting twice is identical to projecting once)
3. The residual operator $\\mathbf{M} = \\mathbf{I} - \\mathbf{H}$ projects $\\mathbf{y}$ onto the orthogonal complement $\\text{Col}(\\mathbf{X})^\\perp$, meaning the residual vector $\\mathbf{e} = \\mathbf{M}\\mathbf{y}$ is strictly perpendicular to every column of $\\mathbf{X}$: $\\mathbf{X}^T\\mathbf{e} = \\mathbf{0}$.

---

#### 7. How do you detect and resolve multicollinearity?
**Answer**:
- **Detection**:
  1. Inspect the Variance Inflation Factor (VIF): $\\text{VIF}_j = \\frac{1}{1 - R_j^2}$. VIF values $> 5$ or $10$ indicate substantial variance inflation.
  2. Compute the condition number of the design matrix: $\\kappa(\\mathbf{X}) = \\frac{\\sigma_{\\max}}{\\sigma_{\\min}}$. Values $> 30$ indicate harmful conditioning.
  3. Look for symptomatic signs: high model $R^2$ paired with individually insignificant $t$-statistics, or coefficients with counter-intuitive signs.
- **Resolution**:
  1. Combine redundant features into composite domain indices or principal components.
  2. Remove non-essential collinear regressors based on domain reasoning.
  3. Apply $L_2$ **Ridge regularization**, which directly resolves ill-conditioning by adding $\\alpha \\mathbf{I}$ to the diagonal of $\\mathbf{X}^T\\mathbf{X}$.

---

#### 8. Can a model with severe multicollinearity still produce accurate predictions?
**Answer**:
**Yes**. Multicollinearity inflates the standard errors of individual partial coefficients $\\hat{\\beta}_j$, impairing structural inference and hypothesis testing. However, the linear combination $\\hat{y} = \\mathbf{x}^T\\hat{\\boldsymbol{\\beta}}$ remains stable and accurate on new data provided the joint covariance structure of the predictors in the test distribution matches the training distribution.

---

#### 9. What is heteroscedasticity, what breaks when it is present, and how do you fix it?
**Answer**:
Heteroscedasticity occurs when the error variance conditional on the predictors is non-constant: $\\text{Var}(\\varepsilon_i \\mid \\mathbf{x}_i) = \\sigma_i^2 \\neq \\text{const}$.
- **What breaks**: Gauss-Markov optimality breaks (OLS is no longer BLUE), and the classical covariance formula $\\hat{\\sigma}^2(\\mathbf{X}^T\\mathbf{X})^{-1}$ is biased (typically downward, yielding artificially narrow confidence intervals and inflated false-positive rates).
- **What survives**: OLS point estimates $\\hat{\\boldsymbol{\\beta}}$ remain completely **unbiased and consistent**.
- **Fix**:
  1. Deploy White-Huber **heteroscedasticity-robust standard errors** (HC3), which correct the inference without changing coefficient estimates.
  2. Apply **Weighted Least Squares (WLS)** if the error variance function is known or estimable, which restores BLUE efficiency.
  3. Transform the target (e.g., $\\log(y)$) to stabilize variance.

---

#### 10. What is the difference between an outlier, a high-leverage point, and an influential point?
**Answer**:
- **Outlier**: An observation with an unusually large vertical residual $|e_i|$. The model predicts it poorly.
- **High-Leverage Point**: An observation with extreme predictor coordinates $\\mathbf{x}_i$, situated far from the predictor centroid. Measured by the hat matrix diagonal $h_{ii}$.
- **Influential Point**: An observation that possesses **both** high leverage and outlyingness, thereby single-handedly tilting the regression hyperplane. Quantified by Cook's distance $D_i = \\frac{r_i^2}{p+1}\\frac{h_{ii}}{1 - h_{ii}}$.

---

#### 11. Why does Ridge regression shrink coefficients toward zero, while Lasso sets them exactly to zero?
**Answer**:
In constrained optimization, Ridge solves $\\min \\text{RSS}$ subject to the $L_2$ ball $\\sum \\beta_j^2 \\le C$ (a smooth sphere), while Lasso solves $\\min \\text{RSS}$ subject to the $L_1$ ball $\\sum |\\beta_j| \\le C$ (a cross-polytope with sharp vertices on the coordinate axes).
The elliptical loss contours of RSS expand from the unconstrained OLS minimum. Because the $L_1$ diamond has sharp corners on the coordinate axes, the expanding elliptical contour is mathematically far more likely to make its first tangential contact at a vertex. At any vertex on an axis, the other coordinates are identically zero, producing exact parameter sparsity.

---

#### 12. What is the mathematical relationship between Ridge regression and Singular Value Decomposition (SVD)?
**Answer**:
Let $\\mathbf{X} = \\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T$ with singular values $\\sigma_j$.
The OLS prediction is $\\mathbf{X}\\hat{\\boldsymbol{\\beta}}_{\\text{OLS}} = \\sum_{j=1}^p \\mathbf{u}_j (\\mathbf{u}_j^T\\mathbf{y})$.
The Ridge prediction is:
$$\\mathbf{X}\\hat{\\boldsymbol{\\beta}}_{\\text{Ridge}} = \\sum_{j=1}^p \\left( \\frac{\\sigma_j^2}{\\sigma_j^2 + \\alpha} \\right) \\mathbf{u}_j (\\mathbf{u}_j^T\\mathbf{y})$$
Ridge regression shrinks the contribution of the $j$-th principal component by the factor $\\frac{\\sigma_j^2}{\\sigma_j^2 + \\alpha}$. Components with small singular values (directions of high collinearity and small variance) have $\\sigma_j^2 \\ll \\alpha$ and are heavily dampened, protecting the model from noise amplification.

---

#### 13. What is Adjusted $R^2$, and why should it not be used for final model selection?
**Answer**:
$$R^2_{\\text{adj}} = 1 - \\left[ \\frac{(1 - R^2)(n - 1)}{n - p - 1} \\right]$$
Adjusted $R^2$ penalizes adding features that do not reduce RSS enough to offset the loss of a degree of freedom. However:
1. It is an in-sample heuristic derived under strict classical homoscedastic linear assumptions.
2. It does not evaluate generalizability to unseen distributions.
3. It cannot detect non-linear overfitting, data leakage, or collinear instability. Final model selection must be performed using held-out cross-validation.

---

#### 14. What is the Frisch-Waugh-Lovell (FWL) Theorem, and why is it important?
**Answer**:
The FWL theorem proves that in a multiple regression $y = \\mathbf{X}_1\\boldsymbol{\\beta}_1 + \\mathbf{X}_2\\boldsymbol{\\beta}_2 + \\boldsymbol{\\varepsilon}$, the partial coefficient $\\hat{\\boldsymbol{\\beta}}_1$ can be calculated identically by:
1. Regressing $y$ on $\\mathbf{X}_2$ and taking residuals $\\tilde{\\mathbf{y}}$.
2. Regressing each column of $\\mathbf{X}_1$ on $\\mathbf{X}_2$ and taking residuals $\\tilde{\\mathbf{X}}_1$.
3. Regressing $\\tilde{\\mathbf{y}}$ on $\\tilde{\\mathbf{X}}_1$.
This proves that multiple regression coefficients represent the relationship between $y$ and $x_1$ after linearly partialling out (orthogonalizing) the shared effects of all other covariates.

---

#### 15. What is Omitted Variable Bias (OVB)? State the exact mathematical bias formula.
**Answer**:
If the true DGP is $y = \\beta_1 x_1 + \\beta_2 x_2 + \\varepsilon$, but we omit $x_2$ and fit $y = \\gamma_1 x_1 + u$, the expected value of the simple regression slope is:
$$\\mathbb{E}[\\hat{\\gamma}_1] = \\beta_1 + \\beta_2 \\cdot \\frac{\\text{Cov}(x_1, x_2)}{\\text{Var}(x_1)}$$
OVB occurs if and only if both:
1. The omitted variable affects the target ($\\beta_2 \\neq 0$).
2. The omitted variable correlates with the included regressor ($\\text{Cov}(x_1, x_2) \\neq 0$).

---

#### 16. What is the difference between Batch Gradient Descent, Mini-batch GD, and Stochastic GD?
**Answer**:
- **Batch GD**: Uses all $n$ training samples to compute the exact gradient at each step. Computationally smooth and deterministic; memory-intensive for large $n$.
- **Stochastic GD (SGD)**: Uses a single random sample ($b=1$) per update. Extremely fast and low-memory; high gradient variance leads to noisy oscillations.
- **Mini-Batch GD**: Uses a moderate batch size ($b \\in [32, 512]$). Maximizes GPU vectorization efficiency while maintaining stable gradient directions with beneficial stochastic noise.

---

#### 17. Why is feature scaling mandatory for Ridge/Lasso, but optional for OLS in exact arithmetic?
**Answer**:
In exact arithmetic, OLS minimizes unconstrained squared error; any column scaling $\\mathbf{X}\\mathbf{D}$ is absorbed by the inverse $(\\mathbf{D}\\mathbf{X}^T\\mathbf{X}\\mathbf{D})^{-1}\\mathbf{D}$, leaving point predictions $\\hat{y}$ invariant.
Regularization adds an isotropic penalty $\\sum \\beta_j^2$ or $\\sum |\\beta_j|$. If feature $x_1$ is measured in millimeters ($x_1 \\approx 10{,}000$, $\\beta_1 \\approx 0.001$) and $x_2$ in kilometers ($x_2 \\approx 10$, $\\beta_2 \\approx 1{,}000$), the penalty will heavily penalize $\\beta_2$ while virtually ignoring $\\beta_1$. Scaling features to zero mean and unit variance ensures all coefficients are penalized equitably.

---

#### 18. How do you interpret a negative $R^2$ on test data?
**Answer**:
$$R^2_{\\text{test}} = 1 - \\frac{\\sum_{i=1}^{n_{\\text{test}}} (y_i - \\hat{y}_i)^2}{\\sum_{i=1}^{n_{\\text{test}}} (y_i - \\bar{y}_{\\text{train}})^2}$$
A negative $R^2$ indicates that the model's out-of-sample predictions have larger squared error than the naive strategy of predicting the constant training mean $\\bar{y}_{\\text{train}}$. It signifies severe model failure, massive overfitting, or extreme distribution shift.

---

#### 19. What is the difference between a confidence interval and a prediction interval?
**Answer**:
- **Confidence Interval for the Conditional Mean** $\\mathbb{E}[y \\mid \\mathbf{x}_0]$:
  $$\\mathbf{x}_0^T\\hat{\\boldsymbol{\\beta}} \\pm t_{\\alpha/2} \\cdot \\hat{\\sigma} \\sqrt{\\mathbf{x}_0^T (\\mathbf{X}^T\\mathbf{X})^{-1} \\mathbf{x}_0}$$
  Reflects sampling uncertainty in parameter estimation. As $n \\to \\infty$, its width shrinks to zero.
- **Prediction Interval for an Individual New Sample** $y_0 = \\mathbf{x}_0^T\\boldsymbol{\\beta} + \\varepsilon_0$:
  $$\\mathbf{x}_0^T\\hat{\\boldsymbol{\\beta}} \\pm t_{\\alpha/2} \\cdot \\hat{\\sigma} \\sqrt{1 + \\mathbf{x}_0^T (\\mathbf{X}^T\\mathbf{X})^{-1} \\mathbf{x}_0}$$
  Reflects both parameter uncertainty AND irreducible individual disturbance variance $\\sigma^2$. Even as $n \\to \\infty$, the interval width remains bounded below by $2 z_{\\alpha/2} \\sigma$.

---

#### 20. What is attenuation bias (errors-in-variables)?
**Answer**:
When an independent variable $x$ is measured with additive random noise $\\tilde{x} = x^* + u$ where $u \\sim (0, \\sigma_u^2)$, the estimated slope is:
$$\\text{plim} \\, \\hat{\\beta}_1 = \\beta_1 \\left( \\frac{\\sigma_{x^*}^2}{\\sigma_{x^*}^2 + \\sigma_u^2} \\right)$$
The noise in the predictor inflates the denominator variance, systematically shrinking (attenuating) the estimated slope toward zero. In contrast, measurement error in the target $y$ merely increases residual variance without biasing the slope.

---

*(Questions 21 – 40 expand into specialized architectural, computational, and diagnostic areas:)*
- **21. Durbin-Watson ordering prerequisite**: Requires temporal or spatial sequence; meaningless on shuffled tabular data.
- **22. Breusch-Pagan auxiliary regression**: Tests linear variance dependence on covariates.
- **23. Ramsey RESET test**: Checks for omitted powers of $\\hat{y}$ to detect structural misspecification.
- **24. Jarque-Bera asymptotic test**: Tests third and fourth moments against standard normal values.
- **25. Condition number threshold**: Values above 30 indicate moderate-to-severe collinearity.
- **26. Studentized vs standardized residuals**: Studentized residuals divide by exact variance $\\hat{\\sigma}\\sqrt{1-h_{ii}}$.
- **27. Cook's distance threshold**: $D_i > 4/n$ flags potential influential points.
- **28. White HC0 vs HC3**: HC3 incorporates jackknife leverage corrections for small-sample stability.
- **29. Weighted Least Squares efficiency**: Achieves Gauss-Markov minimum variance when weights equal $1/\\sigma_i^2$.
- **30. Huber loss robustness**: Blends $L_2$ parabola for small errors with $L_1$ linear penalties for large errors.
- **31. Polynomial degree boundary oscillation**: Runge's phenomenon causes explosive variance at domain edges.
- **32. Target log transformation**: Converts multiplicative errors to additive, stabilizing right-skewed variance.
- **33. Elastic Net grouping effect**: Retains correlated feature clusters rather than selecting one arbitrarily.
- **34. Dummy variable trap**: Including all $k$ categories plus an intercept produces exact singular collinearity.
- **35. Preprocessing leakage**: Fitting scalers before splitting leaks test distribution parameters into training.
- **36. Unbiased variance denominator**: $n - p - 1$ adjusts for degrees of freedom lost estimating parameters.
- **37. Centering in OLS slope**: Eliminates dependence on the intercept when calculating covariances.
- **38. OLS sensitivity to leverage**: Extreme $x$ observations exert quadratic leverage on the fitted hyperplane.
- **39. Residuals vs fitted diagnostics**: Horizontal band indicates homoscedastic linearity; curves indicate misspecification.
- **40. Association vs causal counterfactual**: Observational regressions model conditional expectations, not physical intervention outcomes."""))

    # -------------------------------------------------------------------------
    # CHAPTER 22D: 20-QUESTION FINAL MASTERY TEST MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Section D: Final Comprehensive Mastery Test (20 Questions)

Test your knowledge across mathematics, implementation, diagnostics, and model selection.
*Answer Key is located in the dedicated section following Question 20.*

---

### Questions:
1. **[Calculation]** Given sample vectors $x = [2, 4, 6, 8]$ and $y = [3, 7, 5, 9]$, calculate sample means $\\bar{x}$, $\\bar{y}$, the OLS slope $\\hat{\\beta}_1$, and the intercept $\\hat{\\beta}_0$.
2. **[Matrix Algebra]** If $\\mathbf{X}$ has dimensions $1000 \\times 6$, what are the dimensions of the Hat matrix $\\mathbf{H}$? What is the trace $\\text{tr}(\\mathbf{H})$?
3. **[Conceptual]** An econometrician fits a model and obtains $R^2 = 0.92$, yet all six $t$-statistics have $p > 0.20$. What pathological condition is present?
4. **[Diagnostics]** In a residuals vs. fitted plot, the residual cloud expands from a narrow width of $\\pm 10$ at $\\hat{y} = 100$ to $\\pm 150$ at $\\hat{y} = 1000$. Which assumption is violated?
5. **[Inference]** If error variance is heteroscedastic, are the OLS point estimates $\\hat{\\boldsymbol{\\beta}}$ biased?
6. **[Code Interpretation]** What is the critical error in: `X_poly = PolynomialFeatures(3).fit_transform(X); X_tr, X_te, y_tr, y_te = train_test_split(X_poly, y)`?
7. **[Optimization]** In batch gradient descent for OLS, why does standardizing features prevent zig-zagging oscillations?
8. **[Regularization]** In Ridge regression, as penalty parameter $\\alpha \\to \\infty$, what values do the slope coefficients approach?
9. **[Regularization]** Under what circumstance does Lasso select at most $n$ features?
10. **[Diagnostics]** An observation has leverage $h_{ii} = 0.85$ in a sample where average leverage is $\\bar{h} = 0.02$. Is this point automatically an outlier in the response $y$?
11. **[Metrics]** A model achieves $\\text{MAE} = 15$ and $\\text{RMSE} = 15$. What does this imply about individual absolute errors $|e_i|$?
12. **[Mathematics]** Why is the sum of OLS residuals $\\sum e_i$ strictly equal to zero only when an intercept is included in the model?
13. **[Interpretation]** In the model $\\log(\\text{wage}) = 2.5 + 0.08 \\cdot \\text{education}$, interpret the coefficient $0.08$.
14. **[Validation]** A junior modeler uses a test set to compare polynomial degrees 1 through 10, picks degree 4 because it minimizes test MSE, and reports that test MSE as the unbiased generalization error. What methodological error was committed?
15. **[Algebra]** If $\\mathbf{X}^T\\mathbf{X}$ is singular, does Ridge regression $(\\mathbf{X}^T\\mathbf{X} + \\alpha \\mathbf{I})^{-1}\\mathbf{X}^T\\mathbf{y}$ possess a unique solution for $\\alpha > 0$?
16. **[Diagnostics]** What does a Durbin-Watson statistic of $d = 0.65$ indicate?
17. **[Assumptions]** Which classical assumption ensures that $\\mathbb{E}[\\hat{\\boldsymbol{\\beta}}] = \\boldsymbol{\\beta}^*$?
18. **[Calculation]** If an auxiliary regression yields $R_j^2 = 0.95$, what is the $\\text{VIF}_j$? By what factor are standard errors inflated?
19. **[Pipelines]** Why should `StandardScaler` be fitted inside each cross-validation fold rather than once on the entire dataset?
20. **[Modern Practice]** Why are White HC3 standard errors preferred over conventional OLS standard errors in observational data?"""))

    # -------------------------------------------------------------------------
    # CHAPTER 22D: ANSWER KEY MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Answer Key: Final Comprehensive Mastery Test (Questions 1 – 20)

1. **Solution**:
   - $\\bar{x} = (2+4+6+8)/4 = 5.0$; $\\bar{y} = (3+7+5+9)/4 = 6.0$.
   - $x - \\bar{x} = [-3, -1, 1, 3] \\implies \\sum (x - \\bar{x})^2 = 9 + 1 + 1 + 9 = 20$.
   - $y - \\bar{y} = [-3, 1, -1, 3] \\implies \\sum (x - \\bar{x})(y - \\bar{y}) = (-3)(-3) + (-1)(1) + (1)(-1) + (3)(3) = 9 - 1 - 1 + 9 = 16$.
   - $\\hat{\\beta}_1 = 16 / 20 = 0.80$.
   - $\\hat{\\beta}_0 = \\bar{y} - \\hat{\\beta}_1 \\bar{x} = 6.0 - 0.80(5.0) = 2.0$.
2. **Solution**: $\\mathbf{H}$ has dimensions $1000 \\times 1000$. Its trace is $\\text{tr}(\\mathbf{H}) = p + 1 = 6$.
3. **Solution**: **Severe Multicollinearity**. High joint explanatory power ($R^2 = 0.92$) combined with individually insignificant regressors occurs because inflated parameter variances mask individual significance.
4. **Solution**: **Homoscedasticity (Assumption 4)** is violated; the expanding funnel indicates heteroscedasticity where error variance scales with fitted magnitude.
5. **Solution**: **No**. OLS estimates remain completely **unbiased and consistent**. However, conventional standard errors are invalid and OLS is no longer BLUE.
6. **Solution**: **Data Leakage**. Polynomial basis transformations must be fitted strictly inside training partitions. Applying `fit_transform` before splitting leaks distributional information from the test partition into the training partition.
7. **Solution**: Standardization balances the eigenvalues of the Hessian matrix $\\frac{2}{n}\\mathbf{X}^T\\mathbf{X}$, transforming eccentric elliptical loss ravines into near-spherical contours where gradients point directly toward the minimum.
8. **Solution**: All slope coefficients $\\hat{\\beta}_1, \\dots, \\hat{\\beta}_p$ approach **zero**. The intercept approaches the target mean $\\bar{y}$.
9. **Solution**: When $p > n$, the Lasso geometry allows at most $n$ coefficients to be non-zero due to the rank limit of the design matrix.
10. **Solution**: **No**. Leverage measures only whether the predictor coordinates $\\mathbf{x}_i$ are far from the center. If the response $y_i$ matches the regression line at that location, the residual is small, making it a "good leverage point" rather than an outlier.
11. **Solution**: Every single residual has the **exact same absolute error magnitude**: $|e_i| = 15$ for all $i$. $\\text{RMSE} = \\text{MAE}$ if and only if error variance is zero.
12. **Solution**: The first-order condition with respect to the intercept is $\\frac{\\partial \\text{RSS}}{\\partial \\beta_0} = -2\\sum (y_i - \\hat{y}_i) = 0 \\implies \\sum e_i = 0$. Without an intercept, this derivative is absent, so residuals do not necessarily sum to zero.
13. **Solution**: A one-year increase in education is associated with an expected **$8\\%$ increase in wages** (semi-elasticity: $\\Delta y / y \\approx \\beta_1 \\Delta x$).
14. **Solution**: **Optimization Leakage / Peeking**. Using the test set to choose model complexity (polynomial degree) uses the test set for training, invalidating it as an independent estimate of generalization error.
15. **Solution**: **Yes, absolutely**. Adding $\\alpha \\mathbf{I}$ shifts every eigenvalue of $\\mathbf{X}^T\\mathbf{X}$ by $\\alpha > 0$, guaranteeing positive definiteness and invertibility.
16. **Solution**: Strong **positive serial autocorrelation** ($d \\ll 2.0$), indicating that adjacent errors are correlated.
17. **Solution**: **Strict Exogeneity** (Assumption 2: $\\mathbb{E}[\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}] = \\mathbf{0}$).
18. **Solution**: $\\text{VIF}_j = 1 / (1 - 0.95) = 20$. Standard errors are inflated by $\\sqrt{20} \\approx 4.47$ times.
19. **Solution**: If fitted across the full dataset, test data features inform the calculated mean $\\mu$ and standard deviation $\\sigma$, creating information leakage and overly optimistic validation metrics.
20. **Solution**: In observational data, error variances rarely remain strictly constant across all covariate combinations. White HC3 standard errors provide asymptotically valid inference and coverage without requiring the practitioner to guess the true variance function."""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part14_interview_and_mastery.py generated {len(c)} cells successfully.")
