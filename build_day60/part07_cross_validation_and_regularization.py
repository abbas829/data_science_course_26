"""
part07_cross_validation_and_regularization.py
Chapter 11: Cross-Validation and Reliable Model Comparison
Chapter 12: Introduction to Regularization
"""

def get_cells():
    cells = []
    
    # Chapter 11 Markdown: Cross-Validation
    cells.append(("markdown", r"""# Chapter 11: Cross-Validation and Reliable Model Comparison

## 1. Concept and Definition
**$K$-Fold Cross-Validation** is a resampling procedure used to evaluate machine learning models on limited datasets without relying on a single, potentially idiosyncratic train-validation split.

The development partition $\mathcal{D}_{\text{dev}}$ is divided into $K$ disjoint, approximately equal-sized subsets (folds):
$$\mathcal{D}_{\text{dev}} = \mathcal{F}_1 \cup \mathcal{F}_2 \cup \dots \cup \mathcal{F}_K$$

For each fold $k \in \{1, 2, \dots, K\}$:
1. The model is trained on the remaining $K-1$ folds: $\mathcal{D}_{\text{train}}^{(k)} = \mathcal{D}_{\text{dev}} \setminus \mathcal{F}_k$.
2. The model is evaluated on the held-out validation fold: $\mathcal{F}_k$.
3. The validation score $s_k$ is recorded.

The overall cross-validation estimate is the empirical mean and standard deviation:
$$\bar{s} = \frac{1}{K} \sum_{k=1}^K s_k, \quad \hat{\sigma}_s = \sqrt{\frac{1}{K-1}\sum_{k=1}^K (s_k - \bar{s})^2}$$

```
Development Data (100% of Dev Partition)
┌──────────┬──────────┬──────────┬──────────┬──────────┐
│  Fold 1  │  Fold 2  │  Fold 3  │  Fold 4  │  Fold 5  │
└──────────┴──────────┴──────────┴──────────┴──────────┘
Iteration 1: [  VAL   ] [  TRAIN ] [  TRAIN ] [  TRAIN ] [  TRAIN ] ──> Score 1
Iteration 2: [  TRAIN ] [  VAL   ] [  TRAIN ] [  TRAIN ] [  TRAIN ] ──> Score 2
Iteration 3: [  TRAIN ] [  TRAIN ] [  VAL   ] [  TRAIN ] [  TRAIN ] ──> Score 3
Iteration 4: [  TRAIN ] [  TRAIN ] [  TRAIN ] [  VAL   ] [  TRAIN ] ──> Score 4
Iteration 5: [  TRAIN ] [  TRAIN ] [  TRAIN ] [  TRAIN ] [  VAL   ] ──> Score 5

Cross-Validation Estimate = Mean(Scores) ± Std(Scores)
```

## 2. Why Single Splits Are Noisy
A single train/validation split provides only a single point estimate. If an unusual cluster of outliers ends up in the validation set, performance appears artificially terrible; if an easy subset ends up in validation, performance appears unrealistically stellar. 

$K$-fold cross-validation:
1. Uses 100% of the development data for validation across the $K$ iterations.
2. Quantifies estimation uncertainty via $\hat{\sigma}_s$.

## 3. Strict Preprocessing Isolation Inside Every Fold
> **The Golden Law of Cross-Validation:** Preprocessing transformations (scaling, imputation, encoding) must be fitted **exclusively on the $K-1$ training folds** of each iteration. Passing a pre-scaled feature matrix into cross-validation is illegal because it leaks information across folds! Encapsulating transformers inside a Scikit-Learn `Pipeline` guarantees strict isolation automatically.
"""))

    # Chapter 11 Code: K-Fold and StratifiedKFold
    cells.append(("code", r"""# -------------------------------------------------------------------------
# 5-Fold Stratified Cross-Validation on Customer Churn Pipeline
# -------------------------------------------------------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Define scoring metrics for multi-metric cross-validation
scoring_metrics = {
    'accuracy': 'accuracy',
    'precision': 'precision',
    'recall': 'recall',
    'f1': 'f1',
    'roc_auc': 'roc_auc'
}

# Run cross_validate on the complete pipeline and development partition
cv_results = cross_validate(
    pipe_logreg,
    X_churn_dev,
    y_churn_dev,
    cv=skf,
    scoring=scoring_metrics,
    return_train_score=True,
    n_jobs=-1
)

cv_summary = {}
for m in scoring_metrics.keys():
    test_scores = cv_results[f'test_{m}']
    train_scores = cv_results[f'train_{m}']
    cv_summary[m] = {
        'Train Mean': float(np.mean(train_scores)),
        'CV Mean': float(np.mean(test_scores)),
        'CV Std': float(np.std(test_scores)),
        'Min Fold': float(np.min(test_scores)),
        'Max Fold': float(np.max(test_scores))
    }

df_cv_summary = pd.DataFrame(cv_summary).T
print("5-Fold Stratified Cross-Validation Results (Customer Churn Logistic Pipeline):")
display(df_cv_summary.round(4))

print("\nComparison: 5-Fold CV ROC-AUC vs. Single Validation Split ROC-AUC:")
print(f"  Single Split Val ROC-AUC: {metrics_clf_logreg['ROC-AUC']:.4f}")
print(f"  5-Fold CV Mean ROC-AUC  : {df_cv_summary.loc['roc_auc', 'CV Mean']:.4f} ± {df_cv_summary.loc['roc_auc', 'CV Std']:.4f}")
"""))

    # Chapter 12 Markdown: Introduction to Regularization
    cells.append(("markdown", r"""# Chapter 12: Introduction to Regularization

## 1. Concept and Definition
**Regularization** is the deliberate introduction of a mathematical penalty term $\Omega(\boldsymbol{\beta})$ into the objective function to discourage model complexity and constrain parameter magnitude:

$$\min_{\boldsymbol{\beta}} \left\{ \mathcal{L}(\mathbf{y}, \mathbf{X}\boldsymbol{\beta}) + \alpha \Omega(\boldsymbol{\beta}) \right\}$$

where $\alpha \ge 0$ is the regularization hyperparameter controlling the trade-off between fitting the training data and keeping coefficients small.

## 2. Ordinary Least Squares vs. Ridge vs. Lasso

### 1. Ordinary Least Squares (OLS)
$$\min_{\boldsymbol{\beta}} \sum_{i=1}^N (y_i - \mathbf{x}_i^T \boldsymbol{\beta})^2$$
* No penalty ($\alpha = 0$).
* Highly vulnerable to multicollinearity; matrix $\mathbf{X}^T\mathbf{X}$ becomes near-singular, causing coefficient variance to explode ($\text{Var}(\hat{\beta}) \to \infty$).

### 2. Ridge Regression ($L_2$ Regularization)
$$\min_{\boldsymbol{\beta}} \left\{ \sum_{i=1}^N (y_i - \mathbf{x}_i^T \boldsymbol{\beta})^2 + \alpha \sum_{j=1}^p \beta_j^2 \right\} = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \alpha \|\boldsymbol{\beta}\|_2^2$$
* Adds squared Euclidean norm of coefficients.
* Closed-form solution: $\hat{\boldsymbol{\beta}}_{\text{Ridge}} = (\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}$.
* The matrix $(\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})$ is strictly positive definite and always invertible!
* Shrinks coefficients toward zero asymptotically, but **never forces them to exactly zero**.

### 3. Lasso Regression ($L_1$ Regularization)
$$\min_{\boldsymbol{\beta}} \left\{ \sum_{i=1}^N (y_i - \mathbf{x}_i^T \boldsymbol{\beta})^2 + \alpha \sum_{j=1}^p |\beta_j| \right\} = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \alpha \|\boldsymbol{\beta}\|_1$$
* Adds sum of absolute coefficient values.
* The non-differentiable sharp corners of the $L_1$ ball intersect the loss contours at coordinate axes, driving uninformative or redundant feature coefficients **to exactly zero**.
* Performs automated feature selection and produces sparse models.

```
       L1 Penalty (Lasso)                   L2 Penalty (Ridge)
              ▲ β2                                 ▲ β2
              │                                    │
           ╭──┴──╮                             ╭───┴───╮
          ╱   │   ╲                          ╭─╯   │   ╰─╮
         ╱    │    ╲                        ╭╯     │     ╰╮
────────◆─────┼─────◆────────► β1     ──────┼──────┼──────┼──────► β1
         ╲    │    ╱                        ╰╮     │     ╭╯
          ╲   │   ╱                          ╰─╮   │   ╭─╯
           ╰──┬──╯                             ╰───┬───╯
              │                                    │
    Intersects at Axis (β2=0)              Shrinks Smoothly (β≠0)
```

## 3. The Non-Negotiable Prerequisite: Feature Scaling
Regularization penalties treat all coefficient magnitudes identically:
$$\alpha \sum \beta_j^2$$
* If `area_sqft` ranges from 700 to 4200, its natural coefficient is $\approx 175$.
* If `house_age` ranges from 0 to 50, its natural coefficient is $\approx -1400$.

If features are unscaled, the penalty will heavily penalize the larger coefficient ($-1400$) regardless of its true predictive value! **All features must be standardized to zero mean and unit variance before fitting regularized linear models.**
"""))

    # Chapter 12 Code: OLS vs Ridge vs Lasso Comparison
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Compare OLS, Ridge, and Lasso on Standardized House Price Features
# -------------------------------------------------------------------------
# Pipeline with StandardScaler for fair coefficient comparison
scaler = StandardScaler()
X_house_train_scaled = scaler.fit_transform(X_house_train)
X_house_val_scaled = scaler.transform(X_house_val)

# Fit OLS
ols = LinearRegression()
ols.fit(X_house_train_scaled, y_house_train)

# Fit Ridge (alpha = 10.0)
ridge = Ridge(alpha=10.0, random_state=SEED)
ridge.fit(X_house_train_scaled, y_house_train)

# Fit Lasso (alpha = 500.0 to demonstrate shrinkage and sparsity)
lasso = Lasso(alpha=500.0, random_state=SEED)
lasso.fit(X_house_train_scaled, y_house_train)

# Compile coefficient comparison table
df_regularization = pd.DataFrame({
    'Feature': feature_names,
    'OLS Coeff': ols.coef_,
    'Ridge (L2) Coeff': ridge.coef_,
    'Lasso (L1) Coeff': lasso.coef_
})

print("Standardized Feature Coefficients across Regularization Regimes:")
display(df_regularization.round(2))

# Evaluate metrics on validation set
reg_models = {'OLS': ols, 'Ridge (alpha=10)': ridge, 'Lasso (alpha=500)': lasso}
reg_eval_rows = []

for name, model in reg_models.items():
    p_val = model.predict(X_house_val_scaled)
    m = compute_regression_metrics(y_house_val, p_val)
    reg_eval_rows.append({
        'Model': name,
        'MAE ($)': m['MAE'],
        'RMSE ($)': m['RMSE'],
        'R2 Score': m['R2']
    })

df_reg_metrics = pd.DataFrame(reg_eval_rows)
print("\nValidation Performance Comparison:")
display(df_reg_metrics.round(3))
"""))

    cells.append(("markdown", r"""### 12.1 Warning on Lasso Feature Selection and Causality
While Lasso provides automatic feature pruning by setting coefficients to zero, **Lasso does not establish causal significance**:
* If two features are highly collinear (e.g., `bedrooms` and `bathrooms`), Lasso arbitrarily retains one and zeros out the other based on minor sample noise.
* Dropping a feature does not mean it has no real-world relationship with the target.
* Retaining a feature does not prove an intervention on that feature will change the target outcome.
"""))

    return cells
