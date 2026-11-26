"""
part06_inference_and_nested_models.py
Chapters 11 & 12 for Week 9 Day 62:
- Chapter 11: Statistical Inference for Multiple Regression: t-tests, p-values, Confidence Intervals, and F-tests
- Chapter 12: Model Fit, In-Sample R2 Inflation, Adjusted R2, and Nested Model Comparison
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 11 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 11: Statistical Inference for Multiple Regression

### 11.1 The Classical Inferential Framework
Beyond generating point predictions $\hat{y}$, multiple linear regression provides an inferential framework to test hypotheses about population parameters $\boldsymbol{\beta}^*$:

$$y_i = \beta_0 + \beta_1 x_{i1} + \dots + \beta_p x_{ip} + \varepsilon_i, \quad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$$

When the classical Gauss-Markov and error normality assumptions hold:
$$\hat{\boldsymbol{\beta}} \sim \mathcal{N}\Big(\boldsymbol{\beta}^*, \, \sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}\Big)$$

Because the true disturbance variance $\sigma^2$ is unknown, we estimate it using the unbiased sample residual variance:
$$\hat{\sigma}^2 = \frac{\text{RSS}}{n - p - 1} = \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{n - p - 1}$$
The square root $\hat{\sigma} = \sqrt{\hat{\sigma}^2}$ is termed the **Residual Standard Error (RSE)**.

---

### 11.2 Individual Parameter Hypothesis Tests ($t$-Statistics)
To test whether predictor $j$ has a statistically significant partial linear relationship with $y$ after controlling for all other $p-1$ predictors:
- **Null Hypothesis**: $H_0: \beta_j = 0$
- **Alternative Hypothesis**: $H_1: \beta_j \neq 0$
- **Standard Error of $\hat{\beta}_j$**:
  $$\text{SE}(\hat{\beta}_j) = \hat{\sigma} \sqrt{[(\mathbf{X}^T\mathbf{X})^{-1}]_{jj}}$$
- **Test Statistic**:
  $$t_j = \frac{\hat{\beta}_j - 0}{\text{SE}(\hat{\beta}_j)} \sim t(n - p - 1)$$
- **$p$-Value**: The two-tailed probability of observing a $t$-statistic as extreme or more extreme than $|t_j|$ under the null hypothesis:
  $$p = 2 \times \Big(1 - F_t(|t_j|; \, n - p - 1)\Big)$$
- **$(1 - \alpha)$ Confidence Interval**:
  $$\hat{\beta}_j \pm t_{\alpha/2, \, n-p-1} \times \text{SE}(\hat{\beta}_j)$$

---

### 11.3 The Overall Model Significance Test ($F$-Test)
Before examining individual $t$-tests, we test the **omnibus null hypothesis** that *none* of the $p$ explanatory features have any linear relationship with $y$:
- **Null Hypothesis**: $H_0: \beta_1 = \beta_2 = \dots = \beta_p = 0$
- **Alternative Hypothesis**: $H_1: \text{At least one } \beta_j \neq 0$
- **$F$-Statistic**:
  $$F = \frac{(\text{TSS} - \text{RSS}) / p}{\text{RSS} / (n - p - 1)} = \frac{R^2 / p}{(1 - R^2) / (n - p - 1)} \sim F(p, \, n - p - 1)$$

Let us fit our complete model using `statsmodels` (with robust fallbacks) and inspect the statistical inference table."""))

    # -------------------------------------------------------------------------
    # CHAPTER 11 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 11: Statistical Inference with statsmodels OLS Summary Table
# Prepare complete design matrix with numerical covariates and categorical dummies
X_full_df = pd.concat([
    df_clean[num_covariates],
    dummies_proper,
    df_clean[['renovated', 'area_x_renovated']]
], axis=1)

y_full_vec = df_clean['price']

if HAS_STATSMODELS:
    # Add explicit constant for statsmodels
    X_sm = sm.add_constant(X_full_df)
    ols_sm_model = sm.OLS(y_full_vec, X_sm).fit()
    
    # Print selective core summary table
    print("=== STATSMODELS OLS STATISTICAL INFERENCE SUMMARY ===")
    print(ols_sm_model.summary().tables[0])
    print("\\n" + "=" * 80)
    print("ESTIMATED COEFFICIENTS, STANDARD ERRORS, T-STATS, AND 95% CONFIDENCE INTERVALS:")
    print("=" * 80)
    print(ols_sm_model.summary().tables[1])
else:
    # Pure NumPy fallback
    n_pts, p_pts = X_full_df.shape
    X_des_pts = np.column_stack([np.ones(n_pts), X_full_df.values])
    b_sol, _, _, _ = np.linalg.lstsq(X_des_pts, y_full_vec, rcond=None)
    res_pts = y_full_vec - X_des_pts @ b_sol
    dof_pts = n_pts - p_pts - 1
    sigma_sq_pts = np.sum(res_pts ** 2) / dof_pts
    cov_pts = sigma_sq_pts * np.linalg.inv(X_des_pts.T @ X_des_pts)
    se_pts = np.sqrt(np.diag(cov_pts))
    t_pts = b_sol / se_pts
    p_pts_vals = 2 * (1 - stats.t.cdf(np.abs(t_pts), df=dof_pts))
    
    df_sm_fallback = pd.DataFrame({
        'Feature': ['const'] + X_full_df.columns.tolist(),
        'Coef': b_sol,
        'Std Err': se_pts,
        't': t_pts,
        'P>|t|': p_pts_vals
    })
    print(df_sm_fallback.round(4).to_string(index=False))
"""))

    cells.append(("markdown", r"""### 11.4 Statistical Significance vs. Practical Importance vs. Causality

1. **Statistical Significance is NOT Practical Importance**:
   With $n = 4{,}000$, a coefficient of $\$0.05$ with standard error $\$0.01$ achieves $t = 5.0$ and $p < 0.0001$. While statistically distinguishable from zero, a 5-cent effect is completely trivial in real-estate valuations. Always evaluate the **economic effect size** alongside $p$-values.
2. **A Large $p$-Value Does NOT Prove "No Effect"**:
   Failing to reject $H_0$ ($p = 0.28$) simply means our sample does not have sufficient statistical power to distinguish the coefficient from zero. It does not prove the true parameter is zero.
3. **The Multiple Testing Trap**:
   If an analyst tests 20 irrelevant features at threshold $\alpha = 0.05$, the probability of finding at least one false positive purely by chance is:
   $$P(\text{At least 1 false positive}) = 1 - (1 - 0.05)^{20} = 1 - 0.358 = 64.2\%$$
   Exploratory $p$-hacking without multiplicity corrections (Bonferroni, False Discovery Rate) produces spurious discoveries."""))

    # -------------------------------------------------------------------------
    # CHAPTER 12 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 12: Model Fit and Nested Model Comparison

### 12.1 The Mathematical Mechanics of In-Sample $R^2$ Inflation
A fundamental algebraic law of Ordinary Least Squares is:
$$\text{Adding ANY additional predictor to an OLS model NEVER decreases in-sample } R^2$$

#### Mathematical Proof:
Let $\mathcal{M}_1$ have feature space $\text{Col}(\mathbf{X}_1) \subset \mathbb{R}^n$, and $\mathcal{M}_2$ have expanded feature space $\text{Col}(\mathbf{X}_1, \mathbf{X}_2) \subset \mathbb{R}^n$.
The OLS optimization over $\mathcal{M}_2$ solves:
$$\text{RSS}_2 = \min_{\boldsymbol{\beta}_1, \boldsymbol{\beta}_2} \|\mathbf{y} - \mathbf{X}_1\boldsymbol{\beta}_1 - \mathbf{X}_2\boldsymbol{\beta}_2\|_2^2$$
Because setting $\boldsymbol{\beta}_2 = \mathbf{0}$ is a valid candidate solution that reproduces $\mathcal{M}_1$:
$$\text{RSS}_2 \le \text{RSS}_1 \implies R^2_2 \ge R^2_1$$
Even if $\mathbf{X}_2$ consists of pure Gaussian noise, OLS will assign tiny non-zero weights that capitalize on chance correlations in the training sample, strictly reducing training RSS.

---

### 12.2 Adjusted $R^2$ as an In-Sample Degrees-of-Freedom Penalty
To penalize uninformative complexity, Adjusted $R^2$ replaces sum-of-squares with mean-squares (degrees-of-freedom corrections):
$$R^2_{\text{adj}} = 1 - \frac{\text{RSS} / (n - p - 1)}{\text{TSS} / (n - 1)}$$
- If an added feature reduces RSS by less than what is expected by chance (specifically, if its partial $F$-statistic is $< 1.0$), $R^2_{\text{adj}}$ **decreases**.

---

### 12.3 Nested Model Comparison via the Partial $F$-Test
When comparing a simpler **Restricted Model ($\mathcal{M}_R$)** with $p_R$ parameters against an expanded **Unrestricted Model ($\mathcal{M}_U$)** with $p_U = p_R + q$ parameters:
- **Null Hypothesis**: $H_0: \beta_{p_R+1} = \beta_{p_R+2} = \dots = \beta_{p_U} = 0$ (The $q$ extra features add zero explanatory power).
- **Partial $F$-Statistic**:
  $$F = \frac{(\text{RSS}_R - \text{RSS}_U) / q}{\text{RSS}_U / (n - p_U - 1)} \sim F(q, \, n - p_U - 1)$$

Let us compare a restricted numerical-only model with an unrestricted full model containing categorical dummies and interactions."""))

    # -------------------------------------------------------------------------
    # CHAPTER 12 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 12: Nested Model Comparison via Partial F-Test
# Restricted Model (Model R): Continuous numerical features only (6 features)
X_R = df_clean[num_covariates]
# Unrestricted Model (Model U): Numerical + Categorical Dummies + Interaction (13 features)
X_U = X_full_df

y_target = df_clean['price']
n_obs_nest = len(y_target)
q_extra = X_U.shape[1] - X_R.shape[1]

# Fit both models
m_R = LinearRegression().fit(X_R, y_target)
m_U = LinearRegression().fit(X_U, y_target)

# Compute RSS and R2
rss_R = float(np.sum((y_target - m_R.predict(X_R)) ** 2))
rss_U = float(np.sum((y_target - m_U.predict(X_U)) ** 2))
tss_nest = float(np.sum((y_target - np.mean(y_target)) ** 2))

r2_R = 1.0 - (rss_R / tss_nest)
r2_U = 1.0 - (rss_U / tss_nest)

p_R = X_R.shape[1]
p_U = X_U.shape[1]
r2_adj_R = 1.0 - ((rss_R / (n_obs_nest - p_R - 1)) / (tss_nest / (n_obs_nest - 1)))
r2_adj_U = 1.0 - ((rss_U / (n_obs_nest - p_U - 1)) / (tss_nest / (n_obs_nest - 1)))

# Partial F-Statistic calculation
numerator_F = (rss_R - rss_U) / q_extra
denominator_F = rss_U / (n_obs_nest - p_U - 1)
partial_F = numerator_F / denominator_F
p_value_F = 1.0 - stats.f.cdf(partial_F, dfn=q_extra, dfd=n_obs_nest - p_U - 1)

print("=== NESTED MODEL PARTIAL F-TEST COMPARISON ===")
print(f"Restricted Model R (Numerical Only)  : p = {p_R:2d} | RSS = ${rss_R:.3e} | R2 = {r2_R:.4f} | R2_Adj = {r2_adj_R:.4f}")
print(f"Unrestricted Model U (Full Features) : p = {p_U:2d} | RSS = ${rss_U:.3e} | R2 = {r2_U:.4f} | R2_Adj = {r2_adj_U:.4f}")
print(f"\\nAdded Predictors Count (q)           : {q_extra}")
print(f"Partial F-Statistic                  : {partial_F:10.2f}")
print(f"Partial F-Test p-value               : {p_value_F:.4e}")
print(f"Statistical Decision                 : {'Reject H0 (Full model significantly superior)' if p_value_F < 0.05 else 'Fail to reject H0'}")

# Verify via statsmodels anova_lm if available
if HAS_STATSMODELS:
    from statsmodels.stats.anova import anova_lm
    m_R_sm = sm.OLS(y_target, sm.add_constant(X_R)).fit()
    m_U_sm = sm.OLS(y_target, sm.add_constant(X_U)).fit()
    anova_table = anova_lm(m_R_sm, m_U_sm)
    print("\\nStatsmodels anova_lm Verification Table:")
    print(anova_table)
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part06_inference_and_nested_models.py generated {len(c)} cells successfully.")
