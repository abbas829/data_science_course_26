"""
part06_model_comparison_and_overfitting.py
Chapter 9: Compare Models
Chapter 10: Underfitting and Overfitting
"""

def get_cells():
    cells = []
    
    # Chapter 9 Markdown: Compare Models
    cells.append(("markdown", r"""# Chapter 9: Compare Models

## 1. Concept and Definition
**Model Comparison** is the systematic benchmarking of distinct algorithmic families on identical validation data under uniform evaluation metrics.

In modern applied machine learning, no single algorithm dominates all problem domains (**The No Free Lunch Theorem**). A rigorous practitioner evaluates a spectrum of model families ranging from simple linear baselines to non-linear tree ensembles:
1. **Heuristic Baselines (`Dummy`):** Establishes the performance floor.
2. **Parametric Linear Models (`LinearRegression`, `LogisticRegression`):** Fast, interpretable, low variance, but high bias if the true relationship is non-linear.
3. **Single Decision Trees (`DecisionTree`):** Captures arbitrary non-linear boundaries and high-order interactions without feature scaling, but prone to high variance.
4. **Ensemble Random Forests (`RandomForest`):** Reduces variance through bootstrap aggregation (bagging) and random subspace feature sampling.

## 2. Regression Model Comparison
We train all four candidate models on `X_house_train` and benchmark them on `X_house_val`.
"""))

    # Chapter 9 Code: Regression Candidates
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Benchmarking Regression Candidates on House Prices
# -------------------------------------------------------------------------
reg_candidates = {
    'Dummy (Mean)': DummyRegressor(strategy="mean"),
    'Linear Regression': LinearRegression(),
    'Decision Tree (depth=5)': DecisionTreeRegressor(max_depth=5, random_state=SEED),
    'Random Forest (n=50, depth=8)': RandomForestRegressor(
        n_estimators=50, max_depth=8, random_state=SEED, n_jobs=-1
    )
}

reg_comparison_rows = []

for name, model in reg_candidates.items():
    # Fit model on training data
    model.fit(X_house_train, y_house_train)
    
    # Predict on validation data
    y_pred = model.predict(X_house_val)
    m = compute_regression_metrics(y_house_val, y_pred)
    
    reg_comparison_rows.append({
        'Model': name,
        'MAE ($)': m['MAE'],
        'RMSE ($)': m['RMSE'],
        'R2 Score': m['R2']
    })

df_reg_comparison = pd.DataFrame(reg_comparison_rows)
print("Regression Candidate Comparison (Validation Set):")
display(df_reg_comparison.round(3))
"""))

    # Chapter 9 Markdown & Code: Classification Candidates
    cells.append(("markdown", r"""## 3. Classification Model Comparison
Next, we evaluate all four classification candidate models on the customer churn dataset. Because classification models require categorical feature encoding, each estimator is encapsulated within a complete, leakage-safe `Pipeline` using our `preprocessor_churn`.
"""))

    cells.append(("code", r"""# -------------------------------------------------------------------------
# Benchmarking Classification Candidates on Customer Churn
# -------------------------------------------------------------------------
clf_candidates = {
    'Dummy (Majority)': DummyClassifier(strategy="most_frequent"),
    'Logistic Regression': LogisticRegression(random_state=SEED),
    'Decision Tree (depth=5)': DecisionTreeClassifier(max_depth=5, random_state=SEED),
    'Random Forest (n=50, depth=8)': RandomForestClassifier(
        n_estimators=50, max_depth=8, random_state=SEED, n_jobs=-1
    )
}

clf_comparison_rows = []

for name, clf in clf_candidates.items():
    # Construct complete pipeline
    pipe = Pipeline(steps=[
        ('preprocessor', preprocessor_churn),
        ('classifier', clf)
    ])
    
    # Fit on training data
    pipe.fit(X_churn_train, y_churn_train)
    
    # Predict on validation data
    y_pred = pipe.predict(X_churn_val)
    y_prob = pipe.predict_proba(X_churn_val)[:, 1] if hasattr(pipe, "predict_proba") else None
    
    m = compute_classification_metrics(y_churn_val, y_pred, y_prob)
    
    clf_comparison_rows.append({
        'Model': name,
        'Accuracy': m['Accuracy'],
        'Precision': m['Precision'],
        'Recall': m['Recall'],
        'F1-Score': m['F1'],
        'ROC-AUC': m.get('ROC-AUC', np.nan),
        'PR-AUC': m.get('PR-AUC', np.nan)
    })

df_clf_comparison = pd.DataFrame(clf_comparison_rows)
print("Classification Candidate Comparison (Validation Set):")
display(df_clf_comparison.round(4))
"""))

    cells.append(("markdown", r"""### 9.1 Algorithmic Trade-Offs and Architectural Insights
* **Why Linear Models Win When Patterns Are Additive:** In our house price dataset, the underlying data-generating function is purely additive and linear. Hence, `LinearRegression` achieves lower RMSE and higher $R^2$ than a single decision tree, which approximates smooth hyperplanes using coarse step functions.
* **Why Trees Capture Interactions Naturally:** Decision trees partition feature space using orthogonal cuts ($x_j \le c$). They inherently capture interactions without requiring manual polynomial feature engineering.
* **Why Ensembles Reduce Variance:** Random Forests train $B$ decorrelated trees on bootstrap samples. By averaging predictions:
$$\text{Var}\left(\frac{1}{B}\sum_{b=1}^B T_b(\mathbf{x})\right) = \rho \sigma^2 + \frac{1 - \rho}{B}\sigma^2$$
As $B$ grows, the independent variance component $\frac{1-\rho}{B}\sigma^2 \to 0$, producing dramatic variance reduction over single trees.
"""))

    # Chapter 10 Markdown: Underfitting and Overfitting
    cells.append(("markdown", r"""# Chapter 10: Underfitting and Overfitting

## 1. Concept and Definition
The central challenge in supervised machine learning is achieving strong generalization to unseen data. This challenge is governed by the tension between:
* **Underfitting (High Bias):** The model is structurally too simplistic to capture the underlying deterministic relationship ($E[\hat{f}(\mathbf{x})] \ne f^*(\mathbf{x})$). Both training error and validation error remain unacceptably high.
* **Overfitting (High Variance):** The model is excessively flexible and fits the random noise $\epsilon$ present in the training sample. Training error approaches zero, while validation error diverges sharply.

## 2. Mathematical Explanation: The Bias-Variance Decomposition
For any supervised regression estimator $\hat{f}$, the expected out-of-sample squared error decomposes into three additive components:

$$\mathbb{E}\left[ (Y - \hat{f}(\mathbf{x}))^2 \right] = \underbrace{\left( \text{Bias}[\hat{f}(\mathbf{x})] \right)^2}_{\text{Approximation Inadequacy}} + \underbrace{\text{Var}[\hat{f}(\mathbf{x})]}_{\text{Sample Sensitivity}} + \underbrace{\sigma^2_{\epsilon}}_{\text{Irreducible Noise}}$$

* $\text{Bias}[\hat{f}(\mathbf{x})] = \mathbb{E}[\hat{f}(\mathbf{x})] - f^*(\mathbf{x})$
* $\text{Var}[\hat{f}(\mathbf{x})] = \mathbb{E}\left[ (\hat{f}(\mathbf{x}) - \mathbb{E}[\hat{f}(\mathbf{x})])^2 \right]$
* $\sigma^2_\epsilon = \text{Var}(Y | \mathbf{x})$ (the fundamental stochastic limit of the universe)

```
Error
  ▲                                           Validation Error Curve
  │       ╭─────────╮                                ╭─────────────
  │      ╭╯ Under-   ╰╮          Optimal            ╭╯  Overfitting
  │     ╭╯   fitting   ╰╮       Complexity         ╭╯   (High Var)
  │    ╭╯  (High Bias)   ╰─────────────────────────╯
  │   ╭╯                                        
  │  ╭╯                 Training Error Curve    
  │ ╭╯─────────────────────────────────────────────────────────────
  └───────────────────────────────────────────────────────────────►
                         Model Complexity (e.g., Tree Depth)
```

## 3. Controlled 1D Simulation: Tree Depth vs. Generalization Error
We generate a non-linear one-dimensional target:
$$y = \sin(x) + \epsilon, \quad x \in [-3, 3], \quad \epsilon \sim \mathcal{N}(0, 0.25^2)$$
We fit `DecisionTreeRegressor` across `max_depth` $\in \{1, 2, \dots, 14\}$ and track the divergence between training error and validation error.
"""))

    # Chapter 10 Code: 1D Experiment & Error Tracking
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Synthetic 1D Non-Linear Experiment (Sine Wave + Noise)
# -------------------------------------------------------------------------
N_1D = 400
x_1d = rng.uniform(-3.0, 3.0, size=(N_1D, 1))
y_1d = np.sin(x_1d).ravel() + rng.normal(0, 0.25, size=N_1D)

# Split into train (70%) and validation (30%)
x_1d_train, x_1d_val, y_1d_train, y_1d_val = train_test_split(
    x_1d, y_1d, test_size=0.30, random_state=SEED
)

depth_range = list(range(1, 15))
train_errors_mse = []
val_errors_mse = []

for depth in depth_range:
    dt = DecisionTreeRegressor(max_depth=depth, random_state=SEED)
    dt.fit(x_1d_train, y_1d_train)
    
    # Train error
    p_train = dt.predict(x_1d_train)
    train_errors_mse.append(mean_squared_error(y_1d_train, p_train))
    
    # Validation error
    p_val = dt.predict(x_1d_val)
    val_errors_mse.append(mean_squared_error(y_1d_val, p_val))

df_depth_audit = pd.DataFrame({
    'Max Depth': depth_range,
    'Train MSE': train_errors_mse,
    'Val MSE': val_errors_mse,
    'Generalization Gap': np.array(val_errors_mse) - np.array(train_errors_mse)
})

print("Decision Tree Complexity vs. Error Profile (First 7 Depths):")
display(df_depth_audit.head(7).round(4))
"""))

    # Chapter 10 Visualizations: U-Shaped Complexity Curve (One figure per chart, default styles!)
    cells.append(("markdown", r"""### 10.1 Visualizing the Bias-Variance Trade-Off Curve
The figure below demonstrates the classic divergence: training error drops monotonically toward zero as depth increases, while validation error reaches a global minimum around depth 3–4 before deteriorating due to variance.
"""))

    cells.append(("code", r"""# Figure: Training vs Validation MSE across Model Complexity
plt.figure()
plt.plot(depth_range, train_errors_mse, marker='o', label="Training MSE (Bias Reduction)")
plt.plot(depth_range, val_errors_mse, marker='s', label="Validation MSE (Generalization)")
plt.title("The Bias-Variance Trade-off: Decision Tree Depth vs. Error")
plt.xlabel("Tree Complexity (max_depth)")
plt.ylabel("Mean Squared Error (MSE)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("markdown", r"""### 10.2 Remedies for Underfitting and Overfitting
* **To Combat Underfitting:**
  1. Increase model capacity (e.g., deeper trees, higher-order polynomials, neural networks).
  2. Engineer informative non-linear domain features.
  3. Reduce regularization penalties ($\alpha \downarrow$).
* **To Combat Overfitting:**
  1. Regularize model parameters ($L_1, L_2$, weight decay, tree depth limits).
  2. Collect more training observations ($N \uparrow$).
  3. Apply ensembling techniques (bagging, random forests).
  4. Perform feature selection to prune uninformative noise features.
"""))

    return cells
