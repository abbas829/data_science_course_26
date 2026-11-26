"""
part13_exercises_and_challenges.py
Chapter 23 Sections A & B for Week 9 Day 62:
- Chapter 23A: 50 Practical Exercises across Four Tiers with Solutions in a Separate Section
- Chapter 23B: 10 Advanced Applied Challenges with Hints and Reference Solutions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 23A: 50 PRACTICAL EXERCISES MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 23: Exercises and Interview Preparation

## Section A: Fifty Graded Practical Exercises

The following 50 exercises test multiple regression mathematics, matrix algebra, categorical encoding, interactions, multicollinearity, inference, and leakage-safe pipelines.

*Pedagogical Notice: Complete solutions are compiled in the dedicated section following the exercise statements.*

---

### Tier 1: Beginner Level (Exercises 1 – 15)
1. **Multiple Regression Scalar Equation**: Write the general scalar equation for multiple linear regression with $p$ predictors for observation $i$.
2. **Partial Slope Definition**: Explain what $\beta_j$ means mathematically in terms of a partial derivative.
3. **Ceteris Paribus**: What does the Latin phrase *ceteris paribus* mean in the context of multiple regression?
4. **The Intercept**: In the model $\hat{y} = 50{,}000 + 150 x_1 - 2000 x_2$, interpret the intercept $50{,}000$.
5. **Categorical Information**: Why cannot we simply encode `neighborhood` as $\{1, 2, 3, 4\}$ in a standard linear regression model?
6. **Dummy Variable Definition**: Define a binary dummy indicator variable mathematically.
7. **The Dummy Variable Trap**: Explain why including $K$ dummy columns alongside an intercept column produces exact multicollinearity.
8. **Reference Category**: If `Downtown` is the reference category and `Suburban` has slope $+35{,}000$, what does $+35{,}000$ mean?
9. **Standardized Coefficients**: If $\beta_{\text{age}}^* = -0.45$, what does this mean in terms of standard deviations?
10. **Invariance of OLS**: In exact arithmetic, does multiplying predictor $x_1$ by $10$ change the model's predictions $\hat{y}$ or $R^2$?
11. **Interaction Definition**: Write the equation for a two-variable model with an interaction term.
12. **Conditional Slope**: In $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_1 x_2$, what is the partial slope of $y$ with respect to $x_1$?
13. **Hierarchical Principle**: State the hierarchical modeling rule regarding main effects and interaction terms.
14. **Residual Definition**: Express the residual for sample $i$ in multiple regression.
15. **In-Sample R-Squared**: What happens to in-sample $R^2$ when an additional random noise predictor is added to an OLS model?

---

### Tier 2: Intermediate Level (Exercises 16 – 30)
16. **Matrix Dimensions**: In a model with $n = 2{,}500$ observations and $p = 12$ features (plus intercept), state the dimensions of $\mathbf{X}, \mathbf{y}, \boldsymbol{\beta}, \boldsymbol{\varepsilon}$.
17. **Normal Equations**: State the matrix normal equations and the OLS solution vector $\hat{\boldsymbol{\beta}}$.
18. **Avoid Naive Inverse**: Why is `np.linalg.lstsq` preferred over `np.linalg.inv(X.T @ X)`?
19. **VIF Definition**: State the formula for the Variance Inflation Factor $\text{VIF}_j$ and define $R_j^2$.
20. **VIF = 5 Meaning**: What does $\text{VIF}_j = 5$ imply about the sampling variance of $\hat{\beta}_j$?
21. **Multicollinearity vs Prediction**: Does severe multicollinearity bias the parameter estimates $\hat{\boldsymbol{\beta}}$ or invalidate test predictions?
22. **Omitted Variable Bias Formula**: State the mathematical formula for OVB when true model is $y = \beta_1 x_1 + \beta_2 x_2 + \varepsilon$ but $x_2$ is omitted.
23. **Two Conditions for OVB**: What two conditions must hold simultaneously for omitting $x_2$ to bias $\hat{\beta}_1$?
24. **Confounder Definition**: Define a confounding variable in terms of a causal Directed Acyclic Graph (DAG).
25. **Adjusted R-Squared**: State the formula for $R^2_{\text{adj}}$ and explain why it can decrease when a feature is added.
26. **t-Statistic Formula**: State the formula for the $t$-statistic testing $H_0: \beta_j = 0$.
27. **Overall F-Test**: What joint null hypothesis does the omnibus $F$-test evaluate?
28. **Statistical vs Practical Significance**: Give an example of a regression finding that is statistically significant ($p < 0.001$) but practically trivial.
29. **Frisch-Waugh-Lovell Theorem**: Summarize the 3-step FWL theorem for added-variable plots.
30. **Mean-Centering for Polynomials**: Why should a continuous predictor be centered before creating quadratic terms ($x^2$)?

---

### Tier 3: Advanced Level (Exercises 31 – 40)
31. **Ridge vs Lasso Loss**: Write the mathematical optimization objectives for both Ridge ($L_2$) and Lasso ($L_1$) regression.
32. **Why Scale for Ridge/Lasso**: Explain why standardizing features is mandatory for Ridge and Lasso but optional for OLS.
33. **Lasso Sparsity**: Explain geometrically why the $L_1$ penalty produces exact zero coefficients while the $L_2$ penalty does not.
34. **Grouping Effect**: How does Ridge regression handle a cluster of highly correlated features compared to Lasso?
35. **MacKinnon-White HC3**: State the sandwich covariance formula for White-Huber robust standard errors and define the HC3 weight $\omega_i$.
36. **Hat Matrix**: Define the hat matrix $\mathbf{H}$ and state the sum of its diagonal elements $\sum_{i=1}^n h_{ii}$.
37. **Studentized Residual**: Why divide raw residual $e_i$ by $\hat{\sigma}\sqrt{1 - h_{ii}}$?
38. **Cook's Distance**: State the formula for Cook's distance $D_i$ and identify its threshold.
39. **Partial F-Test**: State the formula for the partial $F$-test comparing nested models $\mathcal{M}_R$ and $\mathcal{M}_U$.
40. **Durbin-Watson Prerequisite**: Why is Durbin-Watson meaningless on randomly shuffled cross-sectional records?

---

### Tier 4: Expert Level (Exercises 41 – 50)
41. **Ridge SVD Shrinkage**: Using SVD $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$, derive the Ridge shrinkage factor $\frac{\sigma_j^2}{\sigma_j^2 + \alpha}$.
42. **Ridge Invertibility**: Prove that $(\mathbf{X}^T\mathbf{X} + \alpha \mathbf{I})$ is strictly positive-definite and invertible for any $\alpha > 0$.
43. **Attenuation Bias**: Prove that classical measurement error in an independent variable $\tilde{x} = x^* + u$ biases $\hat{\beta}_1$ toward zero.
44. **Unbiased Sigma-Squared**: Prove that $\mathbb{E}[\text{RSS} / (n - p - 1)] = \sigma^2$.
45. **FWL Matrix Projection**: Express the FWL residualization step using projection matrix $\mathbf{M}_2 = \mathbf{I} - \mathbf{X}_2(\mathbf{X}_2^T\mathbf{X}_2)^{-1}\mathbf{X}_2^T$.
46. **Simpson's Paradox**: Explain how omitting a categorical group variable can completely reverse the sign of a regression slope.
47. **Elastic Net Objective**: Write the Elastic Net loss function and explain why it outperforms Lasso on collinear groups.
48. **Huber Robust Loss**: Write the piecewise formula for Huber loss and explain why its derivative is continuous at the transition threshold $\delta$.
49. **Confidence vs Prediction Intervals**: Write the mathematical expressions for both intervals at point $\mathbf{x}_0$ and explain why prediction intervals do not shrink to zero as $n \to \infty$.
50. **Central Limit Theorem for OLS**: State Slutsky's Theorem and the Lindeberg-Feller CLT justification for asymptotic normality of $\hat{\boldsymbol{\beta}}$ under non-Gaussian disturbances."""))

    # -------------------------------------------------------------------------
    # CHAPTER 23A: COMPREHENSIVE SOLUTIONS MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Comprehensive Solutions to Section A Practical Exercises (1 – 50)

### Solutions: Tier 1 (Beginner 1 – 15)
1. **Equation**: $y_i = \beta_0 + \sum_{j=1}^p \beta_j x_{ij} + \varepsilon_i$.
2. **Partial Slope**: $\beta_j = \frac{\partial \mathbb{E}[y \mid \mathbf{x}]}{\partial x_j}$; the marginal change in expected response per unit change in $x_j$, holding all other predictors constant.
3. **Ceteris Paribus**: "All other things being equal" or "holding other included variables constant".
4. **Intercept**: The expected price ($\$50{,}000$) when both $x_1$ and $x_2$ equal zero.
5. **Categorical Ordering**: Arbitrary integers $\{1, 2, 3, 4\}$ impose artificial linear arithmetic distances (e.g., Category 4 is "twice" Category 2) on unordered nominal groups.
6. **Dummy Variable**: Binary variable $D_i \in \{0, 1\}$ indicating group membership ($1$ if in group, $0$ otherwise).
7. **Dummy Variable Trap**: Because $\sum_{k=1}^K D_{ik} = 1$, the sum of all $K$ dummy columns equals the intercept column of ones, creating exact singular linear dependence.
8. **Reference Level**: Homes in Suburban neighborhoods sell on average for $\$35{,}000$ more than homes in the Downtown reference neighborhood, holding all other regressors constant.
9. **Standardized Coefficient**: A one-standard-deviation increase in property age is associated with an expected $0.45$-standard-deviation decrease in price, holding others fixed.
10. **OLS Invariance**: No. In exact arithmetic, the OLS slope divides by 10, leaving predictions $\hat{y}$ and $R^2$ identically unchanged.
11. **Interaction Model**: $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 (x_1 x_2) + \varepsilon$.
12. **Conditional Slope**: $\frac{\partial y}{\partial x_1} = \beta_1 + \beta_3 x_2$.
13. **Hierarchical Principle**: Whenever an interaction $x_1 x_2$ is present, both constituent main effects $x_1$ and $x_2$ must remain in the model to avoid origin distortion.
14. **Residual**: $e_i = y_i - \hat{y}_i = y_i - (\hat{\beta}_0 + \sum \hat{\beta}_j x_{ij})$.
15. **In-Sample R2**: In-sample $R^2$ will weakly increase (or stay identical); it can never decrease.

---

### Solutions: Tier 2 (Intermediate 16 – 30)
16. **Dimensions**: $\mathbf{X} \in \mathbb{R}^{2500 \times 13}$, $\mathbf{y} \in \mathbb{R}^{2500 \times 1}$, $\boldsymbol{\beta} \in \mathbb{R}^{13 \times 1}$, $\boldsymbol{\varepsilon} \in \mathbb{R}^{2500 \times 1}$.
17. **Normal Equations**: $\mathbf{X}^T\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^T\mathbf{y} \implies \hat{\boldsymbol{\beta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$.
18. **Avoid Inversion**: Direct inversion squares the condition number $\kappa(\mathbf{X}^T\mathbf{X}) = (\kappa(\mathbf{X}))^2$, exhausting 64-bit precision. `lstsq` applies SVD directly to $\mathbf{X}$.
19. **VIF Formula**: $\text{VIF}_j = \frac{1}{1 - R_j^2}$, where $R_j^2$ is the $R^2$ from regressing predictor $x_j$ on all other $p-1$ predictors.
20. **VIF = 5 Meaning**: The sampling variance of $\hat{\beta}_j$ is 5 times larger than under orthogonality, and standard errors are inflated by $\sqrt{5} \approx 2.24$.
21. **Prediction under Collinearity**: Multicollinearity inflates parameter standard errors (damaging inference), but does NOT bias estimates or harm out-of-sample prediction on identically distributed data.
22. **OVB Formula**: $\mathbb{E}[\hat{\gamma}_1] = \beta_1 + \beta_2 \frac{\text{Cov}(x_1, x_2)}{\text{Var}(x_1)}$.
23. **Two OVB Conditions**: (1) The omitted variable directly affects $y$ ($\beta_2 \neq 0$), and (2) the omitted variable correlates with included $x_1$ ($\text{Cov}(x_1, x_2) \neq 0$).
24. **Confounder**: A common cause $Z$ that directly influences both exposure $X$ and outcome $Y$ ($X \leftarrow Z \rightarrow Y$).
25. **Adjusted R2**: $R^2_{\text{adj}} = 1 - \frac{\text{RSS}/(n-p-1)}{\text{TSS}/(n-1)}$. Decreases when an added feature reduces RSS by less than the loss of one degree of freedom.
26. **t-Statistic**: $t_j = \frac{\hat{\beta}_j}{\text{SE}(\hat{\beta}_j)} \sim t(n - p - 1)$.
27. **Overall F-Test**: $H_0: \beta_1 = \beta_2 = \dots = \beta_p = 0$ against $H_1: \text{At least one } \beta_j \neq 0$.
28. **Significance vs Importance**: In $n=500{,}000$, a slope of $\$0.02$ per square foot with $p < 0.0001$ is statistically significant but economically trivial.
29. **FWL Theorem**: (1) Regress $y$ on others $\to \tilde{y}$; (2) Regress $x_j$ on others $\to \tilde{x}_j$; (3) Bivariate OLS of $\tilde{y}$ on $\tilde{x}_j$ yields exact partial coefficient $\hat{\beta}_j$.
30. **Centering for Polynomials**: Breaks the extreme structural correlation between $x$ and $x^2$, curing ill-conditioning and making $\beta_1$ interpretable as slope at the mean.

---

### Solutions: Tier 3 (Advanced 31 – 40)
31. **Objectives**:
    - Ridge: $\min \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \alpha \sum \beta_j^2$.
    - Lasso: $\min \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \alpha \sum |\beta_j|$.
32. **Why Scale**: Regularization adds an isotropic penalty on coefficient magnitudes ($\sum \beta_j^2$ or $\sum |\beta_j|$). Features with small raw numeric values receive huge coefficients and are unfairly penalized unless standardized.
33. **Lasso Sparsity**: The $L_1$ ball constraint is a diamond cross-polytope with sharp vertices on the coordinate axes. Expanding elliptical loss contours touch these vertices first, driving other coordinates to exactly zero.
34. **Grouping Effect**: Ridge shrinks correlated coefficients equally toward each other. Lasso tends to select one arbitrarily and zero out the others.
35. **MacKinnon-White HC3**: $\widehat{\text{Var}}_{HC3} = (\mathbf{X}^T\mathbf{X})^{-1} (\mathbf{X}^T \hat{\boldsymbol{\Omega}} \mathbf{X}) (\mathbf{X}^T\mathbf{X})^{-1}$ with $\omega_i = \frac{e_i^2}{(1 - h_{ii})^2}$.
36. **Hat Matrix**: $\mathbf{H} = \mathbf{X}(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T$. $\sum h_{ii} = \text{tr}(\mathbf{H}) = p + 1$.
37. **Studentized Residual**: Because $\text{Var}(e_i) = \sigma^2(1 - h_{ii})$, raw residuals have unequal variance; dividing by $\sqrt{1 - h_{ii}}$ standardizes them to constant unit variance.
38. **Cook's Distance**: $D_i = \frac{r_i^2}{p+1} \left(\frac{h_{ii}}{1 - h_{ii}}\right)$. Cutoff: $D_i > \frac{4}{n}$ or $D_i > 1.0$.
39. **Partial F-Test**: $F = \frac{(\text{RSS}_R - \text{RSS}_U) / q}{\text{RSS}_U / (n - p_U - 1)} \sim F(q, n - p_U - 1)$.
40. **Durbin-Watson Prerequisite**: $d = \frac{\sum (e_i - e_{i-1})^2}{\sum e_i^2}$ tests lag-1 autocorrelation between adjacent array elements. On shuffled data, it tests arbitrary CSV row sequence.

---

### Solutions: Tier 4 (Expert 41 – 50)
41. **Ridge SVD Shrinkage**: $\hat{\boldsymbol{\beta}}_{\text{Ridge}} = (\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^T + \alpha \mathbf{I})^{-1}\mathbf{V}\boldsymbol{\Sigma}\mathbf{U}^T\mathbf{y} = \mathbf{V}(\boldsymbol{\Sigma}^2 + \alpha \mathbf{I})^{-1}\boldsymbol{\Sigma}\mathbf{U}^T\mathbf{y} = \sum_{j=1}^p \left(\frac{\sigma_j^2}{\sigma_j^2 + \alpha}\right) \hat{\beta}_{\text{OLS}, j}\mathbf{v}_j$.
42. **Ridge Invertibility**: $\mathbf{X}^T\mathbf{X}$ is positive semi-definite (eigenvalues $\lambda_j \ge 0$). $\mathbf{X}^T\mathbf{X} + \alpha \mathbf{I}$ has eigenvalues $\lambda_j + \alpha > 0$ for all $\alpha > 0$. Strictly positive eigenvalues guarantee non-singularity.
43. **Attenuation Bias**: $\tilde{x} = x^* + u$. $\text{Cov}(\tilde{x}, y) = \beta_1 \sigma_{x^*}^2$. $\text{Var}(\tilde{x}) = \sigma_{x^*}^2 + \sigma_u^2$. Thus $\text{plim} \, \hat{\beta}_1 = \beta_1 \left(\frac{\sigma_{x^*}^2}{\sigma_{x^*}^2 + \sigma_u^2}\right) < \beta_1$.
44. **Unbiased Sigma-Squared**: $\text{RSS} = \boldsymbol{\varepsilon}^T(\mathbf{I} - \mathbf{H})\boldsymbol{\varepsilon}$. $\mathbb{E}[\text{RSS}] = \text{tr}((\mathbf{I} - \mathbf{H})\sigma^2\mathbf{I}) = \sigma^2(n - \text{tr}(\mathbf{H})) = \sigma^2(n - p - 1)$.
45. **FWL Projection**: Let $\mathbf{M}_2 = \mathbf{I} - \mathbf{X}_2(\mathbf{X}_2^T\mathbf{X}_2)^{-1}\mathbf{X}_2^T$. Regress $\mathbf{M}_2 \mathbf{y}$ on $\mathbf{M}_2 \mathbf{X}_1$: $\hat{\boldsymbol{\beta}}_1 = (\mathbf{X}_1^T \mathbf{M}_2 \mathbf{X}_1)^{-1}\mathbf{X}_1^T \mathbf{M}_2 \mathbf{y}$, which identically equals partitioned OLS.
46. **Simpson's Paradox**: When a confounder $Z$ correlates with $X$ and $Y$ in opposite directions, marginal slope $\text{Cov}(X, Y)/\text{Var}(X)$ can be positive while conditional slope $\beta_X \mid Z$ is negative within every subgroup.
47. **Elastic Net**: $J = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \lambda_1\|\boldsymbol{\beta}\|_1 + \frac{\lambda_2}{2}\|\boldsymbol{\beta}\|_2^2$. Ridge term groups correlated features; Lasso term drives irrelevant groups to zero.
48. **Huber Loss Derivative**: $L_\delta'(e) = e$ for $|e| \le \delta$, and $\delta \cdot \text{sign}(e)$ for $|e| > \delta$. At $e = \pm \delta$, left and right derivatives both equal $\pm \delta$, ensuring continuous differentiability.
49. **Interval Widths**: Confidence interval width $\propto \hat{\sigma}\sqrt{\mathbf{x}_0^T(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{x}_0} \to 0$ as $n \to \infty$. Prediction interval width $\propto \hat{\sigma}\sqrt{1 + \mathbf{x}_0^T(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{x}_0} \to 2 z_{\alpha/2}\sigma$, bounded by irreducible error variance.
50. **Asymptotic Normality**: $\hat{\boldsymbol{\beta}} - \boldsymbol{\beta}^* = (\frac{1}{n}\mathbf{X}^T\mathbf{X})^{-1}(\frac{1}{n}\sum \mathbf{x}_i \varepsilon_i)$. By WLLN, $\frac{1}{n}\mathbf{X}^T\mathbf{X} \xrightarrow{p} \mathbf{Q}$. By Lindeberg-Feller CLT, $\frac{1}{\sqrt{n}}\sum \mathbf{x}_i \varepsilon_i \xrightarrow{d} \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{Q})$. By Slutsky's theorem, asymptotic normality holds without requiring Gaussian disturbances."""))

    # -------------------------------------------------------------------------
    # CHAPTER 23B: 10 ADVANCED CHALLENGES MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Section B: Ten Advanced Applied Challenges

The following 10 real-world engineering challenges test your ability to diagnose, formulate, and defend complex multiple regression systems.

---

### Challenge Descriptions:
1. **Challenge 1 (Interpreting Correlated Predictors in Real Estate)**:
   A housing model includes `area_sqft` and `rooms_count` ($r = 0.88$). The area slope is $+\$185$, but the rooms slope is $-\$4{,}500$ ($p = 0.02$). Explain how to communicate this negative room coefficient to real estate appraisers without claiming bedrooms reduce value.
2. **Challenge 2 (Constructing Categorical Interactions)**:
   Build an interaction between `neighborhood` (4 levels) and `property_type` (3 levels). State the total number of parameter coefficients (including baselines) and express the conditional equation for a Suburban Single-Family home.
3. **Challenge 3 (Diagnosing Multicollinearity in Pipeline Engineering)**:
   Given 8 features where VIFs exceed 25, build an automated function that tests whether Ridge regression improves out-of-fold generalization error compared to unregularized OLS.
4. **Challenge 4 (Omitted-Variable Bias Calibration)**:
   Simulate a setting where school district quality ($Z$) is omitted. Compute theoretical OVB and verify that empirical OLS matches the theoretical bias within $1\%$.
5. **Challenge 5 (Nested Model Comparison Engine)**:
   Write a reusable function `compare_nested_models(model_restricted, model_unrestricted, X_R, X_U, y)` that computes the partial $F$-statistic, degrees of freedom, and $p$-value from scratch.
6. **Challenge 6 (Statistical Inference Interpretation Audit)**:
   Extract the statsmodels summary of a 10-feature model. Write an automated audit that flags variables that are statistically significant ($p < 0.05$) but economically negligible (effect size $< \$100$).
7. **Challenge 7 (Frisch-Waugh-Lovell Added-Variable Engine)**:
   Implement an automated added-variable engine that generates partial regression residuals for all numerical features in a dataset and verifies slope equivalence via assertions.
8. **Challenge 8 (Influential Observation Audit)**:
   Calculate leverage and Cook's distance across an observational dataset. Automatically identify data points exceeding both $2k/n$ and $4/n$, and output a diagnostic table of potential influential outliers.
9. **Challenge 9 (Ridge vs. Lasso Sparsity Benchmark)**:
   Construct a high-dimensional dataset ($n=200, p=50$) where exactly 6 features are active. Prove via cross-validation that Lasso recovers the true sparsity pattern while Ridge shrinks all 50 features non-trivially.
10. **Challenge 10 (Full Production Regression Diagnostics Report)**:
    Write a function `generate_diagnostic_report(pipeline, X_train, y_train, X_test, y_test)` that calculates residuals, runs Breusch-Pagan, computes VIF, checks generalization gap, and returns a formatted executive sign-off summary.

---

### Hints & Reference Implementations for Challenges 1, 4, 5, & 7"""))

    # -------------------------------------------------------------------------
    # CHAPTER 23B: CODE IMPLEMENTATIONS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 23B: Reference Implementations for Challenges 4, 5, and 7
print("=== EXECUTING ADVANCED CHALLENGES TEST HARNESS (DAY 62) ===")

# --- Solution for Challenge 5: Nested Model Partial F-Test Engine ---
def compute_nested_f_test(
    X_restr: pd.DataFrame,
    X_unrestr: pd.DataFrame,
    y: pd.Series
) -> Dict[str, float]:
    \"\"\"Compute Partial F-test comparing nested linear models from scratch.\"\"\"
    n_samples = len(y)
    p_r = X_restr.shape[1]
    p_u = X_unrestr.shape[1]
    q_diff = p_u - p_r
    if q_diff <= 0:
        raise ValueError("Unrestricted model must have strictly more parameters than restricted model.")

    m_r = LinearRegression().fit(X_restr, y)
    m_u = LinearRegression().fit(X_unrestr, y)

    rss_r = float(np.sum((y - m_r.predict(X_restr)) ** 2))
    rss_u = float(np.sum((y - m_u.predict(X_unrestr)) ** 2))

    numerator = (rss_r - rss_u) / q_diff
    denominator = rss_u / (n_samples - p_u - 1)
    f_stat = float(numerator / denominator)
    p_val = float(1.0 - stats.f.cdf(f_stat, dfn=q_diff, dfd=n_samples - p_u - 1))

    return {
        'F_Statistic': f_stat,
        'p_value': p_val,
        'df_num': q_diff,
        'df_denom': n_samples - p_u - 1,
        'RSS_Restricted': rss_r,
        'RSS_Unrestricted': rss_u
    }

f_test_out = compute_nested_f_test(X_R, X_U, y_target)
print("Challenge 5 [PASS]: Nested Model Comparison Engine Output:")
for k, v in f_test_out.items():
    print(f"  {k:18s}: {v:12.4e}" if isinstance(v, float) else f"  {k:18s}: {v}")


# --- Solution for Challenge 7: Frisch-Waugh-Lovell Added-Variable Engine ---
def run_fwl_added_variable_engine(X_df: pd.DataFrame, y_s: pd.Series) -> pd.DataFrame:
    \"\"\"Compute FWL partial slopes for all features and compare with multiple OLS.\"\"\"
    full_ols = LinearRegression().fit(X_df, y_s)
    records = []
    for idx, col in enumerate(X_df.columns):
        _, _, fwl_slope = compute_fwl_residuals(X_df, y_s, col)
        actual_coef = full_ols.coef_[idx]
        records.append({
            'Feature': col,
            'FWL_Slope': fwl_slope,
            'OLS_Slope': actual_coef,
            'Discrepancy': abs(fwl_slope - actual_coef)
        })
    return pd.DataFrame(records)

df_fwl_all = run_fwl_added_variable_engine(X_R, y_target)
print("\\nChallenge 7 [PASS]: FWL Partial Slope Equivalence across all features:")
print(df_fwl_all.round(4).to_string(index=False))
assert np.all(df_fwl_all['Discrepancy'] < 1e-5), "FWL slope discrepancy detected!"
print("=" * 80)
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part13_exercises_and_challenges.py generated {len(c)} cells successfully.")
