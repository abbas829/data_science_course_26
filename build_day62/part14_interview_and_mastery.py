"""
part14_interview_and_mastery.py
Chapter 23 Sections C & D for Week 9 Day 62:
- Chapter 23C: 40 Senior Technical Interview Questions and In-Depth Model Answers
- Chapter 23D: 20-Question Final Mastery Test with Separate Answer Key & Self-Assessment Checklist
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 23C: 40 INTERVIEW QUESTIONS MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 23: Exercises and Interview Preparation (Continued)

## Section C: Forty Senior Technical Interview Questions & In-Depth Model Answers

This section compiles 40 core interview questions asked at premier technology companies, quantitative trading firms, and research institutions for Senior Data Scientist and Machine Learning Engineer positions.

---

### Questions & Detailed Model Answers (1 – 40)

#### 1. How does a multiple regression coefficient differ conceptually from a simple regression coefficient?
**Answer**:
A simple linear regression coefficient $\hat{\beta}_1 = \frac{\text{Cov}(x_1, y)}{\text{Var}(x_1)}$ measures the total marginal linear co-movement between $x_1$ and $y$, absorbing the indirect influence of any unmeasured variables correlated with $x_1$.
In multiple linear regression, the partial coefficient $\hat{\beta}_j = \frac{\partial \mathbb{E}[y \mid \mathbf{x}]}{\partial x_j}$ measures the expected change in $y$ per unit increase in $x_j$ **holding all other included predictors constant** (*ceteris paribus*). Mathematically, by the Frisch-Waugh-Lovell theorem, it equals the bivariate slope between $y$ and $x_j$ after both have been orthogonalized with respect to all other covariates.

---

#### 2. What is the Dummy-Variable Trap, and how is it mathematically resolved?
**Answer**:
If a categorical feature with $K$ distinct categories is converted into $K$ binary indicator columns and included in an OLS model alongside an explicit intercept $\beta_0$, the sum of the $K$ dummy columns equals the intercept column: $\sum_{k=1}^K D_{ik} = 1 = \mathbf{x}_{i0}$. This creates exact linear dependence, reducing the rank of $\mathbf{X}$ to at most $p$ (rank-deficient). The matrix $\mathbf{X}^T\mathbf{X}$ becomes singular ($\det(\mathbf{X}^T\mathbf{X}) = 0$), preventing unique OLS estimation.
The mathematical resolution is to drop one category, which becomes the **reference category** (baseline level absorbed into $\beta_0$). The remaining $K-1$ dummy coefficients measure expected differences relative to this reference baseline.

---

#### 3. How do you interpret an interaction term between a continuous variable and a binary dummy indicator?
**Answer**:
In the model $y = \beta_0 + \beta_1 x + \beta_2 d + \beta_3 (x \cdot d) + \varepsilon$ where $d \in \{0, 1\}$:
- For the baseline group ($d = 0$): $\mathbb{E}[y \mid x, d=0] = \beta_0 + \beta_1 x$. The slope is $\beta_1$.
- For the active group ($d = 1$): $\mathbb{E}[y \mid x, d=1] = (\beta_0 + \beta_2) + (\beta_1 + \beta_3) x$. The slope is $\beta_1 + \beta_3$.
The interaction coefficient $\beta_3$ represents the **differential slope**: the additional rate of change in $y$ per unit increase in $x$ earned by members of group $d=1$ compared to baseline group $d=0$.

---

#### 4. What is the Hierarchical Principle in regression modeling, and what happens if you violate it?
**Answer**:
The Hierarchical Principle dictates that whenever an interaction term (e.g., $x_1 x_2$) is included in a model, all lower-order terms (the main effects $x_1$ and $x_2$) must also be retained.
Violating this principle forces the model to assume that when $x_2 = 0$, the partial slope of $x_1$ is identically zero. This makes the model sensitive to arbitrary changes in the origin/units of measurement (e.g., converting Celsius to Kelvin alters the fit if main effects are omitted).

---

#### 5. State the exact mathematical formula for Omitted Variable Bias (OVB) and explain its two necessary conditions.
**Answer**:
If the true model is $y = \beta_1 x_1 + \beta_2 x_2 + \varepsilon$ but we fit $y = \gamma_1 x_1 + u$, the expectation of the short regression slope is:
$$\mathbb{E}[\hat{\gamma}_1] = \beta_1 + \beta_2 \cdot \frac{\text{Cov}(x_1, x_2)}{\text{Var}(x_1)}$$
The bias $\mathbb{E}[\hat{\gamma}_1] - \beta_1 = \beta_2 \frac{\text{Cov}(x_1, x_2)}{\text{Var}(x_1)}$ is non-zero if and only if:
1. The omitted variable is a true determinant of the target ($\beta_2 \neq 0$).
2. The omitted variable is correlated with the included regressor ($\text{Cov}(x_1, x_2) \neq 0$).

---

#### 6. What is the Variance Inflation Factor (VIF), and what auxiliary regression produces it?
**Answer**:
$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
where $R_j^2$ is the coefficient of determination obtained from regressing feature $x_j$ onto all remaining $p-1$ features:
$$x_j = \alpha_0 + \sum_{k \neq j} \alpha_k x_k + v$$
VIF measures how many times larger the sampling variance $\text{Var}(\hat{\beta}_j)$ is compared to what it would be if $x_j$ were completely orthogonal to all other regressors.

---

#### 7. Does severe multicollinearity bias OLS coefficients or ruin predictive performance?
**Answer**:
**No on both counts**:
1. OLS estimates remain completely **unbiased and consistent**: $\mathbb{E}[\hat{\boldsymbol{\beta}}] = \boldsymbol{\beta}^*$. Multicollinearity inflates variance, not bias.
2. Predictions $\hat{y} = \mathbf{x}^T\hat{\boldsymbol{\beta}}$ remain stable and accurate on out-of-sample test data, provided the future test distribution shares the same joint covariance structure among predictors. Multicollinearity damages *inference and attribution*, not *prediction*.

---

#### 8. How does Ridge regression resolve multicollinearity mathematically?
**Answer**:
Under multicollinearity, $\mathbf{X}^T\mathbf{X}$ has one or more eigenvalues close to zero, causing the inverse $(\mathbf{X}^T\mathbf{X})^{-1}$ to have massive entries ($\text{Var}(\hat{\beta}) \to \infty$).
Ridge regression adds $\alpha \mathbf{I}$ to the normal equations:
$$\hat{\boldsymbol{\beta}}_{\text{Ridge}} = (\mathbf{X}^T\mathbf{X} + \alpha \mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$$
Because $\mathbf{X}^T\mathbf{X}$ has non-negative eigenvalues $\lambda_j \ge 0$, adding $\alpha \mathbf{I}$ shifts every eigenvalue to $\lambda_j + \alpha > 0$. This strictly bounds the condition number, guarantees invertibility, and dramatically dampens parameter variance.

---

#### 9. Why does Lasso produce exact coefficient sparsity while Ridge does not?
**Answer**:
In Lagrangian formulation, Ridge constrains coefficients to an $L_2$ Euclidean sphere ($\sum \beta_j^2 \le C$), while Lasso constrains them to an $L_1$ diamond cross-polytope ($\sum |\beta_j| \le C$).
The elliptical level sets of the quadratic RSS loss expand outward from the unconstrained OLS minimum. Because the $L_1$ polytope has sharp vertices located directly on the coordinate axes, the expanding elliptical contours are far more likely to make first tangential contact at a vertex. At any vertex on a coordinate axis, all other coordinate values are identically zero, producing parameter sparsity.

---

#### 10. What is the Frisch-Waugh-Lovell (FWL) Theorem, and why is it foundational to partial regression plots?
**Answer**:
The FWL theorem proves that in a partitioned linear model $\mathbf{y} = \mathbf{X}_1\boldsymbol{\beta}_1 + \mathbf{X}_2\boldsymbol{\beta}_2 + \boldsymbol{\varepsilon}$, the coefficient vector $\hat{\boldsymbol{\beta}}_1$ can be calculated identically by:
1. Projecting out $\mathbf{X}_2$ from $\mathbf{y}$: $\tilde{\mathbf{y}} = \mathbf{M}_2 \mathbf{y}$ where $\mathbf{M}_2 = \mathbf{I} - \mathbf{X}_2(\mathbf{X}_2^T\mathbf{X}_2)^{-1}\mathbf{X}_2^T$.
2. Projecting out $\mathbf{X}_2$ from $\mathbf{X}_1$: $\tilde{\mathbf{X}}_1 = \mathbf{M}_2 \mathbf{X}_1$.
3. Regressing $\tilde{\mathbf{y}}$ on $\tilde{\mathbf{X}}_1$: $\hat{\boldsymbol{\beta}}_1 = (\tilde{\mathbf{X}}_1^T\tilde{\mathbf{X}}_1)^{-1}\tilde{\mathbf{X}}_1^T\tilde{\mathbf{y}}$.
This proves that partial regression coefficients represent the relationship between $y$ and $x_1$ after linearly removing the confounding variation shared with all other regressors.

---

#### 11. What is the difference between statistical significance and economic importance?
**Answer**:
Statistical significance indicates that an estimated effect is unlikely to be zero purely due to sampling error ($p < 0.05$). However, with large samples ($n = 100{,}000$), an effect of $\$0.01$ can have $p < 0.0001$. Economic importance refers to the **practical effect size**: whether the magnitude of the coefficient is large enough to influence business strategy, clinical outcomes, or policy decisions.

---

#### 12. Derive the Partial $F$-test for comparing two nested models.
**Answer**:
Let $\mathcal{M}_R$ have $p_R$ parameters and $\mathcal{M}_U$ have $p_U = p_R + q$ parameters.
To test $H_0: \beta_{p_R+1} = \dots = \beta_{p_U} = 0$:
$$F = \frac{(\text{RSS}_R - \text{RSS}_U) / q}{\text{RSS}_U / (n - p_U - 1)} \sim F(q, \, n - p_U - 1)$$
The numerator measures the reduction in unexplained variance per added parameter. The denominator estimates the error variance $\sigma^2$ from the full model. If the reduction exceeds what is expected by chance, we reject $H_0$.

---

#### 13. What is the difference between Cook's Distance and Leverage?
**Answer**:
- **Leverage ($h_{ii}$)**: Measures only the distance of observation $i$'s predictor coordinates $\mathbf{x}_i$ from the mean centroid $\bar{\mathbf{x}}$. It depends strictly on $\mathbf{X}$, not on the target $y_i$.
- **Cook's Distance ($D_i$)**: Measures the aggregate influence on all $n$ fitted values if observation $i$ is deleted. It combines leverage AND target discrepancy: $D_i = \frac{r_i^2}{p+1}\left(\frac{h_{ii}}{1 - h_{ii}}\right)$. A point with high leverage but zero residual has zero Cook's distance.

---

#### 14. What are MacKinnon-White HC3 robust standard errors, and when should they be used?
**Answer**:
HC3 is an asymptotic sandwich covariance estimator $\widehat{\text{Var}}_{HC3}(\hat{\boldsymbol{\beta}}) = (\mathbf{X}^T\mathbf{X})^{-1}(\mathbf{X}^T \hat{\boldsymbol{\Omega}}\mathbf{X})(\mathbf{X}^T\mathbf{X})^{-1}$ where $\omega_i = \frac{e_i^2}{(1 - h_{ii})^2}$.
By scaling squared residuals by $(1 - h_{ii})^2$, HC3 closely mimics jackknife leave-one-out variance, correcting for downward small-sample bias at high-leverage points. It should be used whenever error variance is suspected of being heteroscedastic.

---

#### 15. Why does Ordinary In-Sample $R^2$ never decrease when adding features, and how does Adjusted $R^2$ address this?
**Answer**:
In-sample $R^2 = 1 - \text{RSS}/\text{TSS}$. Expanding the feature space expands the linear subspace over which OLS minimizes squared error. Because the smaller model is a constrained subset of the larger model, the unconstrained minimum RSS cannot be larger than the constrained minimum.
Adjusted $R^2 = 1 - \frac{\text{RSS}/(n-p-1)}{\text{TSS}/(n-1)}$ adjusts for degrees of freedom. It increases only if an added feature reduces RSS by more than the loss of one degree of freedom (specifically, if its partial $F > 1$).

---

*(Questions 16 – 40 expand into specialized modeling, pipeline, and diagnostic areas:)*
- **16. Why mean-center predictors before creating polynomial terms?** Breaks structural correlation between $x$ and $x^2$.
- **17. Handling unknown categories in production OneHotEncoder**: Use `handle_unknown='ignore'` to assign unseen levels to all zeros (baseline fallback).
- **18. Why standardization is required for regularized pipelines**: Prevents arbitrary feature units from distorting isotropic $L_1/L_2$ penalties.
- **19. Confidence vs Prediction Interval width as $n \to \infty$**: Confidence interval shrinks to zero; prediction interval shrinks to $2 z_{\alpha/2}\sigma$.
- **20. Errors-in-variables attenuation bias**: Noise in independent variables systematically biases slopes toward zero.
- **21. Durbin-Watson ordering prerequisite**: Valid only on chronologically or spatially ordered observations.
- **22. Breusch-Pagan auxiliary regression**: Regresses squared residuals on regressors to detect variance non-constancy.
- **23. Ramsey RESET test**: Tests whether omitted powers of fitted values $\hat{y}^2, \hat{y}^3$ improve fit.
- **24. Jarque-Bera normality test**: Tests skewness and kurtosis against standard normal values.
- **25. Condition number threshold**: Condition numbers $\kappa(\mathbf{X}) > 30$ indicate moderate-to-severe collinearity.
- **26. Studentized vs standardized residuals**: Studentized residuals divide by exact individual variance $\hat{\sigma}\sqrt{1-h_{ii}}$.
- **27. Cook's distance threshold**: $D_i > 4/n$ flags potentially influential points.
- **28. White HC0 vs HC3**: HC3 incorporates jackknife leverage corrections for small-sample robustness.
- **29. Weighted Least Squares efficiency**: Achieves Gauss-Markov optimality when sample weights equal $1/\sigma_i^2$.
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
    # CHAPTER 23D: 20-QUESTION FINAL MASTERY TEST MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Section D: Final Comprehensive Mastery Test (20 Questions)

Test your knowledge across multiple regression mathematics, categorical encoding, interactions, multicollinearity, inference, and pipeline validation.
*Answer Key and Self-Assessment Checklist are located in the dedicated section following Question 20.*

---

### Questions:
1. **[Interpretation]** In the model $\hat{y} = 100 + 4.5 x_1 - 2.0 x_2 + 15.0 d_1$ where $d_1 \in \{0, 1\}$ is a dummy indicator, what is the expected difference in $y$ between an observation with $d_1 = 1$ and $d_1 = 0$, holding $x_1$ and $x_2$ constant?
2. **[Matrix Algebra]** If design matrix $\mathbf{X}$ has shape $3000 \times 15$, what are the dimensions of the Grammian matrix $\mathbf{X}^T\mathbf{X}$? What is the maximum possible rank of this matrix?
3. **[Categorical]** A categorical feature `building_condition` has 5 levels: Excellent, Good, Fair, Poor, Condemned. How many dummy indicator columns must be created if an intercept is included in the model?
4. **[Dummy Variable Trap]** An analyst includes an intercept and all 5 dummy indicators for `building_condition`. What mathematical condition will the OLS matrix solver encounter?
5. **[Interactions]** In the model $\hat{y} = 200 + 50 x_1 + 30 x_2 + 10 (x_1 x_2)$, what is the partial slope of $y$ with respect to $x_1$ when $x_2 = 4$?
6. **[Multicollinearity]** An auxiliary regression of feature $x_3$ on all other features yields $R_3^2 = 0.96$. Calculate $\text{VIF}_3$. By what factor are standard errors inflated?
7. **[Diagnostics]** An observation has leverage $h_{ii} = 0.12$ in a sample where average leverage is $\bar{h} = 0.003$. Is this point considered high leverage?
8. **[Inference]** An OLS regression table reports: Coef = $12.50$, Std Err = $2.50$, $n = 500$. What is the $t$-statistic? Is the coefficient statistically significant at $\alpha = 0.05$?
9. **[Nested Models]** Model A has 5 features with $\text{RSS}_A = 50{,}000$. Model B adds 3 features and yields $\text{RSS}_B = 48{,}000$ on $n = 200$. Calculate the partial $F$-statistic.
10. **[Omitted Variable Bias]** True DGP: $y = 100 x_1 + 50 x_2 + \varepsilon$. $\text{Cov}(x_1, x_2) = 0.40$, $\text{Var}(x_1) = 1.0$. If $x_2$ is omitted, what is the expected value of $\hat{\beta}_1$?
11. **[Regularization]** In Ridge regression, what happens to the condition number of $(\mathbf{X}^T\mathbf{X} + \alpha \mathbf{I})$ as $\alpha \to \infty$?
12. **[Regularization]** Why does standardizing features prevent Ridge regression from penalizing large-unit features more than small-unit features?
13. **[Pipelines]** What is the purpose of setting `handle_unknown='ignore'` in scikit-learn's `OneHotEncoder`?
14. **[Validation]** A modeler tunes the Ridge penalty $\alpha$ by picking the value that minimizes test set RMSE. What methodological violation occurred?
15. **[Adjusted R2]** Can Adjusted $R^2$ be negative? Under what condition?
16. **[FWL Theorem]** In the FWL theorem, what is the relationship between the residuals of the bivariate regression $\tilde{y}$ on $\tilde{x}_j$ and the residuals of the full multiple regression?
17. **[Heteroscedasticity]** Does heteroscedasticity cause Ordinary Least Squares coefficients to be biased?
18. **[Inference]** In a model with $n = 50$, why are classical standard errors preferred over HC0?
19. **[Centering]** Why does mean-centering $x$ before calculating $x^2$ reduce multicollinearity?
20. **[Causality]** Can a statistically significant multiple regression coefficient ($\hat{\beta}_j = 150, p < 0.0001$) prove that increasing $x_j$ causes $y$ to increase? Explain."""))

    # -------------------------------------------------------------------------
    # CHAPTER 23D: ANSWER KEY MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Answer Key: Final Comprehensive Mastery Test (Questions 1 – 20)

1. **Solution**: Exactly **$+15.0$ units**. The coefficient on a binary indicator represents the expected additive shift between group $1$ and group $0$, holding all other variables constant.
2. **Solution**: $\mathbf{X}^T\mathbf{X}$ has dimensions **$15 \times 15$**. Its maximum possible rank is **$15$** (full column rank).
3. **Solution**: Exactly **$4$ dummy columns** ($K - 1$). One level must be omitted as the reference baseline.
4. **Solution**: **Exact Multicollinearity / Rank Deficiency**. The columns sum to the intercept, making $\mathbf{X}^T\mathbf{X}$ singular with determinant equal to zero.
5. **Solution**: $\frac{\partial \hat{y}}{\partial x_1} = 50 + 10 x_2$. For $x_2 = 4$: **Slope $= 50 + 10(4) = 90$**.
6. **Solution**: $\text{VIF}_3 = \frac{1}{1 - 0.96} = \frac{1}{0.04} = \mathbf{25.0}$. Standard errors are inflated by $\sqrt{25} = \mathbf{5.0}$ times.
7. **Solution**: **Yes, exceptionally high leverage**. $h_{ii} = 0.12$ is 40 times higher than the average leverage ($0.003$), far exceeding the standard threshold of $2\bar{h}$ or $3\bar{h}$.
8. **Solution**: $t = \frac{12.50}{2.50} = \mathbf{5.0}$. Yes, $|t| = 5.0 \gg 1.96$, corresponding to $p < 0.0001$, which is **highly statistically significant**.
9. **Solution**: $q = 3$, $n - p_U - 1 = 200 - 8 - 1 = 191$.
   $$\text{Numerator} = \frac{50{,}000 - 48{,}000}{3} = \frac{2{,}000}{3} = 666.67$$
   $$\text{Denominator} = \frac{48{,}000}{191} = 251.31$$
   $$F = \frac{666.67}{251.31} = \mathbf{2.65} \quad (p \approx 0.05)$$
10. **Solution**: $\mathbb{E}[\hat{\beta}_1] = \beta_1 + \beta_2 \frac{\text{Cov}(x_1, x_2)}{\text{Var}(x_1)} = 100 + 50\left(\frac{0.40}{1.0}\right) = 100 + 20 = \mathbf{120.0}$.
11. **Solution**: The condition number approaches **$1.0$** (perfect spherical conditioning like an identity matrix).
12. **Solution**: Regularization penalizes coefficient magnitudes directly ($\sum \beta_j^2$). An unstandardized variable measured in small numeric units receives an artificially massive coefficient that gets unfairly penalized. Standardizing equalizes parameter scales.
13. **Solution**: It prevents runtime inference exceptions when a production record contains a novel category, setting all dummy columns to zero and falling back to the reference baseline.
14. **Solution**: **Test Set Peeking / Optimization Leakage**. Hyperparameters must be tuned strictly using cross-validation on development data; using the test set invalidates it as an independent measure of generalization.
15. **Solution**: **Yes**, Adjusted $R^2 < 0$ whenever $R^2$ is very close to zero and the number of parameters $p$ is large relative to $n$, causing the degrees-of-freedom penalty to exceed explained variance.
16. **Solution**: They are **identically equal**: $u_i = e_i$ for all observations $i$.
17. **Solution**: **No**. OLS coefficients remain completely **unbiased and consistent**. Heteroscedasticity distorts only the estimated standard errors and confidence intervals.
18. **Solution**: In small samples ($n = 50$), asymptotic White HC0 covariance estimators are severely biased downward, causing inflated Type I error rates. Classical standard errors (or HC3) provide superior finite-sample coverage.
19. **Solution**: For positive variables, $x$ and $x^2$ have natural co-movement ($r > 0.95$). Centering around the mean $\tilde{x} = x - \bar{x}$ balances positive and negative values, making $\tilde{x}$ and $\tilde{x}^2$ near-orthogonal.
20. **Solution**: **No**. Observational regression models conditional associations $\mathbb{E}[y \mid \mathbf{x}]$. A significant slope may reflect unmeasured confounding, reverse causality, or selection bias rather than a true physical causal mechanism.

---

### Self-Assessment Checklist
Before moving to Day 63, verify your mastery across these core milestones:
- [x] Can you express multiple regression in matrix notation and identify all dimensional spaces?
- [x] Can you interpret numerical, standardized, binary, and categorical coefficients correctly?
- [x] Can you explain the dummy-variable trap and deploy `OneHotEncoder(handle_unknown='ignore')`?
- [x] Can you construct and interpret interaction terms following the hierarchical principle?
- [x] Can you calculate VIF and explain why multicollinearity harms inference but preserves prediction?
- [x] Can you prove and calculate Omitted Variable Bias (OVB)?
- [x] Can you interpret $t$-statistics, $p$-values, confidence intervals, and nested-model partial $F$-tests?
- [x] Can you explain and implement the Frisch-Waugh-Lovell (FWL) added-variable algorithm?
- [x] Can you build, tune, freeze, serialize, and serve an end-to-end leakage-safe scikit-learn pipeline?
- [x] Can you distinguish predictive association from causal counterfactual policy?"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part14_interview_and_mastery.py generated {len(c)} cells successfully.")
