"""
part05_multicollinearity_and_ovb.py
Chapters 9 & 10 for Week 9 Day 62:
- Chapter 9: Multicollinearity in Depth: VIF, Condition Numbers, and the Correlation Sweep Experiment
- Chapter 10: Omitted-Variable Bias, Confounding Structures, and Predictive vs. Causal Modeling
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 9 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 9: Multicollinearity in Depth

### 9.1 The Mechanics of Multicollinearity
Multicollinearity arises when two or more predictor variables in a multiple regression model are linearly correlated.

To understand why multicollinearity destabilizes coefficient estimation, consider the variance-covariance matrix of the OLS estimator:
$$\text{Var}(\hat{\boldsymbol{\beta}} \mid \mathbf{X}) = \sigma^2 (\mathbf{X}^T\mathbf{X})^{-1}$$

For any individual slope coefficient $\hat{\beta}_j$, its sampling variance can be decomposed as:
$$\text{Var}(\hat{\beta}_j) = \frac{\sigma^2}{\sum_{i=1}^n (x_{ij} - \bar{x}_j)^2} \times \frac{1}{1 - R_j^2}$$

where $R_j^2$ is the coefficient of determination obtained from an auxiliary OLS regression of predictor $x_j$ onto all remaining $p-1$ predictors.

The second term is defined as the **Variance Inflation Factor (VIF)**:
$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
- **Standard Error Inflation**: $\text{SE}(\hat{\beta}_j) = \sqrt{\text{Var}(\hat{\beta}_j)} \propto \sqrt{\text{VIF}_j}$.
- If $\text{VIF}_j = 1.0$ ($R_j^2 = 0$): $x_j$ is orthogonal to all other regressors (minimum variance).
- If $\text{VIF}_j = 10.0$ ($R_j^2 = 0.90$): The sampling variance is 10 times larger than under orthogonality, and the standard error is inflated by $\sqrt{10} \approx 3.16$.
- If $\text{VIF}_j = 100.0$ ($R_j^2 = 0.99$): Standard errors are inflated tenfold!

---

### 9.2 Multicollinearity vs. Pairwise Correlation
A frequent trap for junior practitioners is relying solely on pairwise correlation matrices:
- Two variables can have moderate pairwise correlation (e.g., $r = 0.45$), yet a linear combination of three or four features can predict $x_j$ with $R_j^2 = 0.98$ ($\text{VIF} = 50$).
- **VIF detects multi-variable collinearity that pairwise correlations completely miss**.

---

### 9.3 Prediction Stability vs. Coefficient Stability
A crucial distinction in machine learning:
1. **Inference is Damaged**: Multicollinearity makes individual coefficients $\hat{\beta}_j$ volatile, causes wide confidence intervals, flips signs, and produces high $p$-values.
2. **Prediction is Preserved**: The linear combination $\hat{y} = \mathbf{x}^T\hat{\boldsymbol{\beta}}$ remains stable, consistent, and accurate on new records, provided the joint correlation structure of the predictors does not change!

Let us demonstrate this via a controlled correlation sweep experiment."""))

    # -------------------------------------------------------------------------
    # CHAPTER 9 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 9: The Controlled Correlation Sweep Experiment
# Systematically vary the correlation r between x1 and x2 from 0.0 to 0.999
r_values = [0.0, 0.50, 0.80, 0.90, 0.95, 0.99, 0.999]
sweep_records = []

n_sim = 1500
true_w1, true_w2 = 100.0, -50.0

for r in r_values:
    # Generate two predictors with exact target correlation r
    z1 = rng.normal(0, 1, size=n_sim)
    z2 = rng.normal(0, 1, size=n_sim)
    x1_s = z1
    x2_s = r * z1 + np.sqrt(max(1.0 - r**2, 1e-10)) * z2
    
    # Target
    y_s = 20.0 + true_w1 * x1_s + true_w2 * x2_s + rng.normal(0, 10.0, size=n_sim)
    
    # Train / Test split to evaluate out-of-sample prediction
    X_s = np.column_stack([x1_s, x2_s])
    X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(X_s, y_s, test_size=0.30, random_state=RANDOM_STATE)
    
    # Fit OLS
    m_s = LinearRegression().fit(X_tr_s, y_tr_s)
    y_pred_te = m_s.predict(X_te_s)
    
    # VIF for x1
    aux_r2 = LinearRegression().fit(X_s[:, 1].reshape(-1, 1), X_s[:, 0]).score(X_s[:, 1].reshape(-1, 1), X_s[:, 0])
    vif_s = 1.0 / max(1.0 - aux_r2, 1e-6)
    
    # Condition number of design matrix
    cond_s = np.linalg.cond(np.column_stack([np.ones(len(X_s)), X_s]))
    
    sweep_records.append({
        'Correlation r': r,
        'VIF_x1': vif_s,
        'Condition kappa(X)': cond_s,
        'Estimated b1': m_s.coef_[0],
        'Estimated b2': m_s.coef_[1],
        'Test RMSE ($)': np.sqrt(mean_squared_error(y_te_s, y_pred_te)),
        'Test R2': r2_score(y_te_s, y_pred_te)
    })

df_sweep = pd.DataFrame(sweep_records)
print("Correlation Sweep: Impact of Multicollinearity on Coefficients vs Predictions:")
print(df_sweep.round(3).to_string(index=False))
print("\\nCore Finding: As correlation approaches 1.0, individual coefficients swing, but Test RMSE and Test R2 remain remarkably stable!")
"""))

    cells.append(("code", """# Figure 3: Coefficient Instability vs Prediction Robustness under Multicollinearity
plt.figure(figsize=(8, 5))
plt.plot(df_sweep['Correlation r'], df_sweep['Estimated b1'], marker='o', label="Estimated b1 (True = +100)")
plt.plot(df_sweep['Correlation r'], df_sweep['Estimated b2'], marker='s', label="Estimated b2 (True = -50)")
plt.axhline(100.0, linestyle="--", label="True b1 Baseline")
plt.axhline(-50.0, linestyle="--", label="True b2 Baseline")
plt.title("Figure 3: Coefficient Trajectory as Predictor Collinearity Increases")
plt.xlabel("Correlation between x1 and x2")
plt.ylabel("Estimated Coefficient Value")
plt.legend()
plt.grid(True)
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 10 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 10: Omitted-Variable Bias and Confounding

### 10.1 Confounding Architectures and Directed Acyclic Graphs (DAGs)
In empirical science, a **confounder** $Z$ is a variable that causally influences both the exposure/treatment $X$ and the outcome $Y$:

```
          Confounder Z (e.g., Neighborhood Wealth)
                  /              \
                 /                \
                v                  v
     Predictor X (Home Size) ---> Outcome Y (Price)
```

If we regress $Y$ solely on $X$, omitting $Z$:
1. $X$ receives credit not only for its direct effect on $Y$, but also for the back-door association flowing through $Z$.
2. The estimated coefficient $\hat{\beta}_X$ is **confounded and structurally biased**.

---

### 10.2 Omitted Confounder vs. Irrelevant Noise Variable
Practitioners often wonder: *Is including an unnecessary variable as harmful as omitting a necessary one?*

| Scenario | Mathematical Impact on $\hat{\boldsymbol{\beta}}$ | Impact on Standard Errors | Practical Consequence |
| :--- | :--- | :--- | :--- |
| **Omitting a Relevant Confounder** | **Biased and Inconsistent** ($\mathbb{E}[\hat{\beta}] \neq \beta^*$) | Standard errors cannot be trusted | Severe structural error; invalid conclusions |
| **Including an Irrelevant Noise Feature** | **Unbiased and Consistent** ($\mathbb{E}[\hat{\beta}] = \beta^*$) | Slight variance increase ($\frac{n-1}{n-p-2}$) | Harmless in moderate/large samples ($n \gg p$) |

> **Rule of Thumb**: When in doubt, omitting an essential confounder causes fatal bias, whereas including a harmless noise variable merely costs a single degree of freedom.

---

### 10.3 Predictive vs. Causal Modeling
Linear regression outputs:
$$\hat{\beta}_j = \frac{\partial \mathbb{E}[y \mid \mathbf{x}]}{\partial x_j}$$
This is an **observational conditional expectation**. It describes how the average target differs among subsets of houses with different attributes.
It does **NOT** describe what will happen to house price if a municipal authority passes a law forcibly expanding property dimensions. Causal counterfactual claims require identification assumptions (e.g., conditional exogeneity $\mathbb{E}[\varepsilon \mid \mathbf{X}] = 0$, instrumental variables, or randomized experiments) that can never be verified from observational regression tables alone."""))

    # -------------------------------------------------------------------------
    # CHAPTER 10 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 10: Controlled Confounding Simulation
n_conf = 2000

# Confounder Z: Neighborhood affluence index
Z_affluence = rng.normal(0, 1, size=n_conf)

# Predictor X: Home square footage (wealthier neighborhoods build larger homes)
X_size = 2000.0 + 400.0 * Z_affluence + rng.normal(0, 200.0, size=n_conf)

# Target Y: Price (both size and affluence independently increase price)
true_size_effect = 120.0        # True structural slope ($120/sqft)
true_affluence_effect = 75000.0 # True affluence premium ($75k/SD)
Y_price = 50000.0 + true_size_effect * X_size + true_affluence_effect * Z_affluence + rng.normal(0, 20000.0, size=n_conf)

# 1. Unadjusted (Confounded) Regression: Regressing Price solely on Size
m_confounded = LinearRegression().fit(X_size.reshape(-1, 1), Y_price)

# 2. Adjusted (De-confounded) Regression: Controlling for Affluence Z
m_adjusted = LinearRegression().fit(np.column_stack([X_size, Z_affluence]), Y_price)

print("Confounding Demonstration:")
print(f"  True Causal Size Effect (beta_X)      : ${true_size_effect:8.2f} / sq.ft.")
print(f"  Confounded Model Slope (Omitting Z)   : ${m_confounded.coef_[0]:8.2f} / sq.ft. (Massively Overestimated!)")
print(f"  Adjusted Model Slope (Controlling Z)  : ${m_adjusted.coef_[0]:8.2f} / sq.ft. (Unbiased Structural Recovery)")
print(f"  Adjusted Affluence Coefficient        : ${m_adjusted.coef_[1]:8.2f} (True = $75,000)")
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part05_multicollinearity_and_ovb.py generated {len(c)} cells successfully.")
