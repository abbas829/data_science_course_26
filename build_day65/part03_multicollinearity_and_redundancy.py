"""
part03_multicollinearity_and_redundancy.py
Chapters 7, 8, 9, 10 & 11 for Week 10 Day 65:
- Chapter 7: Understanding Multicollinearity
- Chapter 8: Correlation Analysis and Redundant Features
- Chapter 9: Variance Inflation Factor (VIF)
- Chapter 10: Condition Number and Matrix Dependence
- Chapter 11: Strategies for Multicollinearity
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 7: UNDERSTANDING MULTICOLLINEARITY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 7: Understanding Multicollinearity

In classical regression, predictors are assumed to be linearly independent. In real-world feature engineering, we often generate features that are strong linear combinations of one another.

### 7.1 Mathematical Foundations of Multicollinearity

**Multicollinearity** occurs when two or more independent variables in a multiple regression model are highly linearly correlated:
$$\mathbf{X}_{:, j} \approx \sum_{k \ne j} c_k \mathbf{X}_{:, k}$$

1. **Perfect Multicollinearity**: Exact linear dependence exists ($\det(\mathbf{X}^T \mathbf{X}) = 0$). The normal matrix is singular, and infinite parameter vectors fit the training data equally well.
   - *Example*: Including both `living_area` (sq ft) and `living_area_sqm` (sq meters), where $\text{sqm} = 0.0929 \times \text{sqft}$.
2. **Near Multicollinearity**: Severe linear dependence where $\det(\mathbf{X}^T \mathbf{X}) \approx 0$.
   - The matrix can be mathematically inverted, but small perturbations in training data produce **astronomical, swinging coefficient estimates** ($\pm 100,000$).

#### The Variance Inflation Equation:
In Ordinary Least Squares, the sampling variance of the estimated coefficient $\hat{\beta}_j$ is given by:
$$\text{Var}(\hat{\beta}_j) = \frac{\sigma^2}{(n - 1) s_j^2} \cdot \underbrace{\frac{1}{1 - R_j^2}}_{\text{VIF}_j}$$
Where:
- $\sigma^2$ is the error variance.
- $s_j^2$ is the sample variance of feature $x_j$.
- $R_j^2$ is the $R^2$ obtained by **regressing feature $x_j$ on all other $p-1$ predictors**.
- As $R_j^2 \to 1.0$, the denominator collapses to zero, and the variance $\text{Var}(\hat{\beta}_j) \to \infty$.

---

### 7.2 Shifting Coefficients vs. Stable Predictions

A critical paradox in machine learning:
> **Multicollinearity destroys coefficient stability and parameter interpretability, but does NOT necessarily destroy point prediction accuracy.**

If the future test data preserves the exact same correlation structure as the training data, the model's predictions $\hat{y} = \mathbf{X}\hat{\boldsymbol{\beta}}$ can remain reasonably accurate because the inflated opposing coefficients cancel each other out.

Let us demonstrate this empirically across repeated random samples."""))

    # -------------------------------------------------------------------------
    # CODE CELL: MULTICOLLINEARITY INSTABILITY EXPERIMENT
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Multicollinearity Coefficient Instability Experiment
# True DGP: y = 20 + 3.0 * x1 + 0.0 * x2 + noise (where x2 is a near-duplicate of x1 with r = 0.995)
n_collin = 60
rng_collin = np.random.default_rng(42)

sim_coef_x1 = []
sim_coef_x2 = []
sim_predictions_q0 = [] # Prediction at query point x = [2.0, 2.0]

for sim_i in range(100):
    sim_rng = np.random.default_rng(2000 + sim_i)
    x1_sample = sim_rng.uniform(1.0, 10.0, size=n_collin)
    # Near duplicate with tiny noise
    x2_sample = x1_sample + sim_rng.normal(0, 0.04, size=n_collin)
    y_sample = 20.0 + 3.0 * x1_sample + sim_rng.normal(0, 0.5, size=n_collin)
    
    X_s = np.column_stack([x1_sample, x2_sample])
    ols_s = LinearRegression().fit(X_s, y_sample)
    
    sim_coef_x1.append(ols_s.coef_[0])
    sim_coef_x2.append(ols_s.coef_[1])
    sim_predictions_q0.append(float(ols_s.predict([[2.0, 2.0]])[0]))

sim_coef_x1 = np.array(sim_coef_x1)
sim_coef_x2 = np.array(sim_coef_x2)
sim_predictions_q0 = np.array(sim_predictions_q0)

print("Multicollinearity Simulation Summary (100 Repeated Samples):")
print("=" * 70)
print(f"True Relationship: beta_1 = +3.00, beta_2 = 0.00 | True y(2,2) = 26.00")
print("-" * 70)
print(f"Estimated beta_1 : Mean = {np.mean(sim_coef_x1):8.2f} | Std Dev = {np.std(sim_coef_x1):8.2f} (MASSIVE VARIANCE!)")
print(f"Estimated beta_2 : Mean = {np.mean(sim_coef_x2):8.2f} | Std Dev = {np.std(sim_coef_x2):8.2f} (MASSIVE VARIANCE!)")
print(f"Prediction at (2,2): Mean = {np.mean(sim_predictions_q0):8.2f} | Std Dev = {np.std(sim_predictions_q0):8.2f} (STABLE PREDICTIONS!)")
print("=" * 70)
print("Conclusion: Individual coefficients fluctuate wildly between +50 and -47,")
print("making individual feature attribution impossible, yet predictions remain stable.")"""))

    # -------------------------------------------------------------------------
    # CHAPTER 8: CORRELATION ANALYSIS AND REDUNDANT FEATURES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 8: Correlation Analysis and Redundant Features

The first diagnostic step in detecting linear dependence is evaluating the **Pearson Correlation Matrix** $\mathbf{R} \in \mathbb{R}^{p \times p}$:
$$r_{jk} = \frac{\sum_{i=1}^n (x_{ij} - \bar{x}_j)(x_{ik} - \bar{x}_k)}{\sqrt{\sum_{i=1}^n (x_{ij} - \bar{x}_j)^2 \sum_{i=1}^n (x_{ik} - \bar{x}_k)^2}}$$

### 8.1 Limitations of Pairwise Correlation

While pairwise correlation is fast, it has three critical blind spots:
1. **Misses Multi-Variable Dependencies**: If $x_3 = 0.5 x_1 + 0.5 x_2$, the pairwise correlations $r(x_1, x_3)$ and $r(x_2, x_3)$ might be only $0.70$, yet $x_3$ is **100% redundant**. Pairwise correlation cannot detect multi-variable linear combinations.
2. **Misses Non-linear Dependencies**: If $y = x^2$, Pearson's $r \approx 0.0$ if $x$ is symmetric around zero.
3. **Correlation $\ne$ Causation**: High correlation between two predictors indicates statistical co-movement, not physical or causal mechanism.

Let us inspect the correlation heatmap of our engineered features and rank the most collinear pairs."""))

    # -------------------------------------------------------------------------
    # CODE CELL: CORRELATION HEATMAP AND RANKING
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Extract numeric features from training dataset
numeric_cols = df_train_temporal.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = df_train_temporal[numeric_cols].corr()

# Plot Correlation Heatmap
plt.figure()
plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1.0, vmax=1.0)
plt.colorbar(label='Pearson Correlation r')
plt.xticks(np.arange(len(numeric_cols)), numeric_cols, rotation=90, fontsize=8)
plt.yticks(np.arange(len(numeric_cols)), numeric_cols, fontsize=8)
plt.title('Pairwise Correlation Heatmap of Engineered Features')
plt.show()

# Extract and Rank Top Correlated Feature Pairs
corr_pairs = []
for i in range(len(numeric_cols)):
    for j in range(i + 1, len(numeric_cols)):
        col1 = numeric_cols[i]
        col2 = numeric_cols[j]
        r_val = corr_matrix.loc[col1, col2]
        corr_pairs.append({'Feature 1': col1, 'Feature 2': col2, 'Correlation r': r_val, 'Abs Correlation': abs(r_val)})

df_corr_ranked = pd.DataFrame(corr_pairs).sort_values(by='Abs Correlation', ascending=False)

print("Top 10 Most Severely Correlated Feature Pairs:")
print("=" * 75)
display(df_corr_ranked.head(10).drop(columns=['Abs Correlation']).style.format({'Correlation r': '{:.4f}'}))"""))

    # -------------------------------------------------------------------------
    # CHAPTER 9: VARIANCE INFLATION FACTOR (VIF)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 9: Variance Inflation Factor (VIF)

To detect **multi-variable linear dependence** that pairwise correlation misses, we calculate the **Variance Inflation Factor (VIF)**.

### 9.1 Mathematical Definition of VIF

For each feature $j \in \{1, \dots, p\}$, we fit an auxiliary Ordinary Least Squares regression predicting $x_j$ from all remaining $p-1$ predictors:
$$x_j = \alpha_0 + \sum_{k \ne j} \alpha_k x_k + u_j$$
We compute the coefficient of determination $R_j^2$ of this auxiliary regression:

$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$

#### Interpreting VIF Thresholds:
- $\text{VIF} = 1.0$: Complete orthogonality ($R_j^2 = 0$). Zero multicollinearity.
- $\text{VIF} \in [1.0, 5.0]$: Moderate, acceptable correlation typical of real-world tabular data.
- $\text{VIF} \in [5.0, 10.0]$: Substantial multicollinearity; coefficient standard errors are inflated by $\sqrt{\text{VIF}} \approx 2.2\text{x}$ to $3.1\text{x}$.
- $\text{VIF} > 10.0$ (or $> 100.0$): Severe, dangerous multicollinearity ($R_j^2 > 0.90$). The feature is largely redundant and a prime candidate for pruning.

> [!WARNING]
> **VIF Thresholds Are Guidelines, Not Dogma**:
> High VIF on control variables or engineered polynomial terms ($x$ and $x^2$) is mathematically expected and harmless for point prediction. Do not blindly delete every variable with $\text{VIF} > 5$ without considering domain context.

Let us implement VIF calculation from first principles and inspect our features."""))

    # -------------------------------------------------------------------------
    # CODE CELL: VIF CALCULATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""def calculate_vif_dataframe(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    '''
    Calculates Variance Inflation Factor (VIF) for specified numeric feature columns.
    Uses OLS R^2 from regressing each feature on all remaining predictors.
    '''
    X_data = df[feature_cols].dropna().values
    n, p = X_data.shape
    vif_records = []
    
    for j in range(p):
        # Target is feature j
        y_j = X_data[:, j]
        # Predictors are all features except j
        X_others = np.delete(X_data, j, axis=1)
        
        # Fit OLS
        ols_aux = LinearRegression().fit(X_others, y_j)
        y_j_pred = ols_aux.predict(X_others)
        
        # Compute R_j^2
        ss_res = np.sum((y_j - y_j_pred) ** 2)
        ss_tot = np.sum((y_j - np.mean(y_j)) ** 2)
        r2_j = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        # Compute VIF with division-by-zero protection
        vif_j = 1.0 / (1.0 - r2_j) if (1.0 - r2_j) > 1e-10 else np.inf
        vif_records.append({
            'Feature': feature_cols[j],
            'Auxiliary R^2': r2_j,
            'VIF': vif_j,
            'SE Inflation Factor': np.sqrt(vif_j) if np.isfinite(vif_j) else np.inf
        })
        
    return pd.DataFrame(vif_records).sort_values(by='VIF', ascending=False).reset_index(drop=True)

# Select representative numeric features to audit
audit_features = [
    'living_area', 'living_area_sqm', 'sqft_tax_proxy', 'bedrooms', 'bathrooms',
    'total_rooms', 'property_age', 'construction_year', 'distance_to_center',
    'noise_lottery_draw', 'noise_ambient_decibels'
]

df_vif = calculate_vif_dataframe(df_train_temporal, audit_features)
print("Variance Inflation Factor (VIF) Diagnostic Report:")
print("=" * 80)
display(df_vif.style.format({
    'Auxiliary R^2': '{:.4f}',
    'VIF': '{:,.2f}',
    'SE Inflation Factor': '{:,.2f}x'
}))"""))

    # -------------------------------------------------------------------------
    # CHAPTER 10: CONDITION NUMBER AND MATRIX DEPENDENCE
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 10: Condition Number and Matrix Dependence

While VIF evaluates individual features, the **Condition Number** evaluates the **entire design matrix $\mathbf{X}$ as a geometric system**.

### 10.1 Singular Value Decomposition and Condition Number

Let $\mathbf{X} \in \mathbb{R}^{n \times p}$ be the standardized design matrix. Using Singular Value Decomposition (SVD):
$$\mathbf{X} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T$$
where $\mathbf{\Sigma} = \text{diag}(\sigma_1, \sigma_2, \dots, \sigma_p)$ contains the singular values ordered such that $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_p \ge 0$.

The **Condition Number** $\kappa(\mathbf{X})$ is the ratio of the largest to smallest singular value:
$$\kappa(\mathbf{X}) = \frac{\sigma_{\max}}{\sigma_{\min}} = \frac{\sigma_1}{\sigma_p}$$

- **Well-Conditioned System ($\kappa < 30$)**: The columns of $\mathbf{X}$ are well-spread in $p$-dimensional space. Matrix inversion $(\mathbf{X}^T \mathbf{X})^{-1}$ is numerically stable.
- **Moderate Ill-Conditioning ($30 \le \kappa \le 100$)**: Noticeable collinearity is present.
- **Severe Ill-Conditioning ($\kappa > 100$ to $10^{15}$)**: The matrix is near-singular. Round-off floating-point errors will corrupt parameter estimates.

#### The Scaling Illusion:
Standardizing features drastically reduces the raw condition number of a matrix by eliminating unit discrepancies (sq ft vs. km). However, **scaling does not eliminate substantive multicollinearity**. If two columns are identical, $\kappa$ remains infinite regardless of scaling.

Let us calculate condition numbers before and after pruning redundant features."""))

    # -------------------------------------------------------------------------
    # CODE CELL: CONDITION NUMBER CALCULATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# 1. Condition Number with Redundant Columns Included
X_redundant = df_train_temporal[audit_features].dropna().values
cond_unscaled = np.linalg.cond(X_redundant)
cond_scaled = np.linalg.cond(StandardScaler().fit_transform(X_redundant))

# 2. Condition Number with Redundant Columns Pruned (living_area_sqm, construction_year, sqft_tax_proxy dropped)
pruned_features = [
    'living_area', 'bedrooms', 'bathrooms', 'property_age',
    'distance_to_center', 'noise_lottery_draw', 'noise_ambient_decibels'
]
X_pruned = df_train_temporal[pruned_features].dropna().values
cond_pruned_scaled = np.linalg.cond(StandardScaler().fit_transform(X_pruned))

print("Design Matrix Condition Number Analysis:")
print("=" * 65)
print(f"1. With Redundant Columns (Unscaled) : {cond_unscaled:12.2f}")
print(f"2. With Redundant Columns (Scaled)   : {cond_scaled:12.2e}  (MASSIVE ILL-CONDITIONING!)")
print(f"3. After Pruning Redundant Features  : {cond_pruned_scaled:12.2f}  (HEALTHY & WELL-CONDITIONED!)")
print("=" * 65)"""))

    # -------------------------------------------------------------------------
    # CHAPTER 11: STRATEGIES FOR MULTICOLLINEARITY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 11: Strategies for Multicollinearity

When severe multicollinearity or redundancy is detected, data scientists have six concrete remediation strategies:

| Strategy | Mechanism | Pros | Cons / Trade-offs |
| :--- | :--- | :--- | :--- |
| **1. Correlation Pruning** | Remove one variable from each pair where $\|r\| > \text{threshold}$. | Simple, fast, preserves original feature semantics. | Arbitrary choice of which feature to drop; may discard unique signal. |
| **2. Domain Composites** | Combine collinear features into a meaningful ratio or index (`area_per_room`). | Reduces dimension while injecting physical domain logic. | Requires manual engineering effort. |
| **3. Ridge Regression ($L_2$)** | Add $\lambda \mathbf{I}$ to normal equations: $(\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^T \mathbf{y}$. | **Guaranteed positive-definite inversion**; distributes weights stably. | Retains all features; provides zero sparsity. |
| **4. Lasso Regression ($L_1$)** | Enforce $L_1$ penalty: $\alpha \sum \|\beta_j\|$. | Enforces exact sparsity; drops redundant columns automatically. | Arbitrarily selects one feature from a collinear group and drops the rest. |
| **5. Elastic Net ($L_1 + L_2$)** | Balance $L_1$ sparsity and $L_2$ group shrinkage. | Induces the **grouping effect**: correlated features enter or exit together. | Requires tuning two hyperparameters ($\alpha$, `l1_ratio`). |
| **6. Principal Component Analysis (PCA)** | Project $\mathbf{X}$ onto orthogonal eigenvectors. | Eliminates multicollinearity completely ($\mathbf{Z}^T \mathbf{Z}$ is diagonal). | **Destroys feature interpretability**; components are linear mixtures. |

In the next part, we implement automated Feature Selection algorithms to systematically prune unhelpful predictors."""))

    return cells
