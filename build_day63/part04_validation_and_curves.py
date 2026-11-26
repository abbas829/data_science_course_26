"""
part04_validation_and_curves.py
Chapters 7 & 8 for Week 9 Day 63:
- Chapter 7: Cross-Validation and Validation Design
- Chapter 8: Learning Curves and Validation Curves
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 7: CROSS-VALIDATION AND VALIDATION DESIGN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 7: Cross-Validation and Validation Design

Validation is the cornerstone of empirical machine learning. Its mathematical purpose is to estimate the expected out-of-sample risk (generalization error) on unseen data drawn from the true joint distribution $P(\mathbf{X}, Y)$:
$$\mathcal{R}(\hat{f}) = \mathbb{E}_{(\mathbf{X}, Y) \sim P}[L(Y, \hat{f}(\mathbf{X}))]$$

Without a rigorous validation design tailored to the underlying data-generating process, reported metrics are either dangerously optimistic or wildly unrepresentative.

---

### 7.1 Cross-Validation Architectures

Let us systematically analyze and implement five major validation architectures.

#### A. Simple Train/Test Split
- **Mechanism**: Randomly partitions data once into training (e.g., 80%) and test (20%).
- **Pros**: Fast, computationally inexpensive.
- **Cons**: High partition variance. On small or moderately sized datasets ($n < 5,000$), a lucky or unlucky split can swing reported RMSE by 10%–25%.

#### B. Standard K-Fold Cross-Validation
- **Mechanism**: Splits data into $K$ mutually exclusive folds. Iterates $K$ times, holding out fold $k$ for validation while training on the remaining $K-1$ folds.
- **Score Reporting**: Always report both the **mean** and **standard deviation** across folds:
  $$\bar{S} = \frac{1}{K}\sum_{k=1}^K S_k, \quad \hat{\sigma}_S = \sqrt{\frac{1}{K-1}\sum_{k=1}^K (S_k - \bar{S})^2}$$
- **Fold Independence**: Assumes individual samples are independently and identically distributed (i.i.d.).

#### C. Repeated K-Fold Cross-Validation
- **Mechanism**: Runs K-Fold cross-validation multiple times (e.g., 5 folds repeated 3 times = 15 total splits), with different random shufflings.
- **Use Case**: Quantifies the stability of the model to different data partitionings.
- **Statistical Nuance**: The 15 evaluation scores are **not independent** because training sets heavily overlap across repetitions. Do not use standard Student's $t$-tests across repeated folds without Nadeau-Bengio correction!

---

### 7.2 Group Leakage and Group K-Fold Cross-Validation

In real-world applications, data points often belong to natural **clusters or groups**:
- Multiple properties owned by the same property developer or landlord.
- Multiple transactions from the same corporate client.
- Multiple patient records from the same hospital.

If records from the same landlord appear in both the training set and the validation set, the model can memorize landlord-specific quirks (e.g., specific paint quality, landscaping standards) rather than learning true market valuation patterns. This is **Group Leakage**.

When the model is deployed to value properties from **new, unseen landlords**, performance collapses.

Let us construct a synthetic multi-property landlord dataset and prove how standard K-Fold yields deceptively optimistic scores compared to `GroupKFold`."""))

    # -------------------------------------------------------------------------
    # CODE CELL: GROUP K-FOLD VS STANDARD K-FOLD DEMO
    # -------------------------------------------------------------------------
    cells.append(("code", r"""from sklearn.model_selection import KFold, RepeatedKFold, GroupKFold, cross_validate
from sklearn.linear_model import Ridge

# Generate synthetic housing dataset with 200 distinct Property Landlords
rng_grp = np.random.default_rng(42)
n_records = 2500
n_landlords = 150

# Assign properties to landlords (some landlords own many properties)
landlord_ids = rng_grp.choice(np.arange(n_landlords), size=n_records)

# Landlord idiosyncratic pricing bias: some landlords systematically overprice or add premium finishes
landlord_effects = rng_grp.normal(0.0, 35000.0, size=n_landlords)
assigned_effects = landlord_effects[landlord_ids]

# Create features
living_sqft = rng_grp.uniform(1000, 3500, size=n_records)
bedrooms_grp = rng_grp.integers(2, 6, size=n_records)
dist_grp = rng_grp.uniform(1, 30, size=n_records)

# True price combines general market rules + landlord-specific signature
price_grp = 100000.0 + 140.0 * living_sqft + 15000.0 * bedrooms_grp - 2500.0 * dist_grp + assigned_effects + rng_grp.normal(0, 15000, size=n_records)

X_grp = pd.DataFrame({
    'living_sqft': living_sqft,
    'bedrooms': bedrooms_grp,
    'distance': dist_grp,
    'landlord_id': landlord_ids
})
y_grp = price_grp

# Feature matrix excluding landlord_id (the model does NOT know landlord identity)
X_features = X_grp[['living_sqft', 'bedrooms', 'distance']]

# 1. Standard K-Fold (LEAKAGE: properties from the same landlord appear in both train and val folds!)
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
cv_standard = cross_validate(Ridge(alpha=1.0), X_features, y_grp, cv=kfold, scoring='neg_root_mean_squared_error')
std_rmse_mean = -cv_standard['test_score'].mean()
std_rmse_std = cv_standard['test_score'].std()

# 2. Group K-Fold (LEAKAGE-FREE: all properties from a landlord are strictly in train OR val, never both!)
group_kfold = GroupKFold(n_splits=5)
cv_group = cross_validate(Ridge(alpha=1.0), X_features, y_grp, cv=group_kfold, groups=landlord_ids, scoring='neg_root_mean_squared_error')
grp_rmse_mean = -cv_group['test_score'].mean()
grp_rmse_std = cv_group['test_score'].std()

print("Group Leakage Empirical Audit:")
print("=" * 75)
print(f"Standard K-Fold (Naive / Leaked) RMSE : ${std_rmse_mean:,.2f} (+/- ${std_rmse_std:,.2f})")
print(f"Group K-Fold (Realistic Unseen) RMSE : ${grp_rmse_mean:,.2f} (+/- ${grp_rmse_std:,.2f})")
print(f"Generalization Error Penalty          : +${grp_rmse_mean - std_rmse_mean:,.2f} (+{(grp_rmse_mean - std_rmse_mean)/std_rmse_mean * 100:.1f}%)")
print("=" * 75)
print("Conclusion: Standard K-Fold severely underestimated production error because")
print("correlated landlord pricing signatures leaked across training and validation folds!")"""))

    # -------------------------------------------------------------------------
    # MARKDOWN & CODE: TIME-BASED VALIDATION (TIMESERIES SPLIT)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 7.3 Temporal Validation and TimeSeriesSplit

In financial markets, real estate, and macroeconomic forecasting, time moves in one direction. Future events cannot influence past events.

#### The Pitfall of Random Shuffling on Time-Series Data
If you randomly shuffle time-series data, training folds will contain observations from October 2026, while validation folds contain observations from January 2026. The model uses future market conditions, inflation rates, and sentiment to "predict" the past.
When deployed in production, the model must predict into the future, and performance collapses.

`TimeSeriesSplit` respects chronological ordering:
- Fold 1: Train on Month 1–6, Validate on Month 7.
- Fold 2: Train on Month 1–7, Validate on Month 8.
- Fold $K$: Train on Month 1–$(T-1)$, Validate on Month $T$.

Let us demonstrate this with a synthetic monthly housing price index with changing macroeconomic inflation."""))

    # -------------------------------------------------------------------------
    # CODE CELL: TIMESERIES SPLIT DEMO
    # -------------------------------------------------------------------------
    cells.append(("code", r"""from sklearn.model_selection import TimeSeriesSplit

# Generate 36 months of chronological housing sales with inflation and seasonality
rng_time = np.random.default_rng(42)
months = np.repeat(np.arange(1, 37), 50) # 50 sales per month over 36 months = 1800 records
n_time = len(months)

# Macroeconomic interest rate trend (falling then rising)
macro_rate = 3.0 + 0.08 * months + 0.5 * np.sin(2 * np.pi * months / 12)

# Square footage
sqft_time = rng_time.uniform(1000, 3200, size=n_time)

# House price has upward inflation trend and sensitivity to macro rate
price_time = (
    120000.0 
    + 150.0 * sqft_time 
    + 3500.0 * months # Macro trend (+$3.5k per month inflation)
    - 12000.0 * macro_rate[months - 1]
    + rng_time.normal(0, 20000, size=n_time)
)

X_time = pd.DataFrame({'sqft': sqft_time, 'month': months})
y_time = price_time

# 1. Random K-Fold (INVALID: Leaks future inflation into past training folds!)
cv_time_shuffled = cross_validate(Ridge(alpha=1.0), X_time, y_time, cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring='neg_root_mean_squared_error')
shuffled_rmse = -cv_time_shuffled['test_score'].mean()

# 2. TimeSeriesSplit (VALID: strictly expands historical training window forward)
cv_time_forward = cross_validate(Ridge(alpha=1.0), X_time, y_time, cv=TimeSeriesSplit(n_splits=5), scoring='neg_root_mean_squared_error')
temporal_rmse = -cv_time_forward['test_score'].mean()

print("Temporal Leakage vs. Chronological Cross-Validation:")
print("=" * 70)
print(f"Randomly Shuffled K-Fold RMSE : ${shuffled_rmse:,.2f}  (Deceptively optimistic)")
print(f"TimeSeriesSplit (Forward) RMSE: ${temporal_rmse:,.2f}  (Realistic production risk)")
print(f"Performance Gap               : +${temporal_rmse - shuffled_rmse:,.2f}")
print("=" * 70)"""))

    # -------------------------------------------------------------------------
    # MARKDOWN & CODE: NESTED CROSS-VALIDATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 7.4 Nested Cross-Validation

When we use cross-validation to search over hyperparameter grids (e.g., finding the best Ridge $\alpha$ or Random Forest `max_depth`), the best score achieved across the grid search is slightly **optimistically biased**. Because we chose the hyperparameter that performed best on those validation folds, the validation score reflects both model skill and lucky partition variance.

**Nested Cross-Validation** resolves this by establishing two nested loops:
1. **Inner Loop**: Performs $K_{\text{inner}}$-fold cross-validation to select the optimal hyperparameters.
2. **Outer Loop**: Evaluates the model selected by the inner loop on $K_{\text{outer}}$ unseen test folds, providing an **unbiased estimate of generalization error**.

```mermaid
flowchart TD
    A["Entire Dataset"] --> B["Outer Fold 1 Test"]
    A --> C["Outer Fold 2 Test"]
    A --> D["Outer Fold 3 Test"]
    
    subgraph OuterLoop ["Outer Cross-Validation (Unbiased Generalization Estimate)"]
        E["Outer Fold 1 Train"] --> F["Inner 3-Fold Grid Search"]
        subgraph InnerLoop ["Inner Cross-Validation (Hyperparameter Tuning)"]
            F --> G["Fold A Val"]
            F --> H["Fold B Val"]
            F --> I["Fold C Val"]
            G & H & I --> J["Pick Best Hyperparameters"]
        end
        J --> K["Fit on Entire Outer Train"]
        K --> L["Evaluate on Outer Fold 1 Test"]
    end
```

Let us run a lightweight nested cross-validation demonstration."""))

    # -------------------------------------------------------------------------
    # CODE CELL: NESTED CV DEMONSTRATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""from sklearn.model_selection import GridSearchCV

# Light demonstration of Nested Cross-Validation
# Outer Loop: 4-Fold CV (Generalization Error Estimation)
# Inner Loop: 3-Fold CV (Ridge alpha Tuning)

param_grid = {'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]}
inner_cv = KFold(n_splits=3, shuffle=True, random_state=42)
outer_cv = KFold(n_splits=4, shuffle=True, random_state=42)

# Inner loop estimator
grid_search = GridSearchCV(
    estimator=Ridge(),
    param_grid=param_grid,
    cv=inner_cv,
    scoring='neg_root_mean_squared_error'
)

# Outer loop evaluation
nested_cv_results = cross_validate(
    estimator=grid_search,
    X=X_train_processed,
    y=y_train,
    cv=outer_cv,
    scoring=['neg_root_mean_squared_error', 'neg_mean_absolute_error'],
    return_estimator=True
)

nested_rmse_scores = -nested_cv_results['test_neg_root_mean_squared_error']
nested_mae_scores = -nested_cv_results['test_neg_mean_absolute_error']

print("Nested Cross-Validation Audit (4 Outer Folds x 3 Inner Folds):")
print("=" * 70)
for fold_idx, (rmse_val, mae_val, est) in enumerate(zip(nested_rmse_scores, nested_mae_scores, nested_cv_results['estimator']), 1):
    best_alpha = est.best_params_['alpha']
    print(f"Outer Fold {fold_idx}: Best Inner alpha={best_alpha:<6} | Test RMSE=${rmse_val:,.2f} | Test MAE=${mae_val:,.2f}")

print("-" * 70)
print(f"Unbiased Nested CV Generalization RMSE: ${nested_rmse_scores.mean():,.2f} (+/- ${nested_rmse_scores.std():,.2f})")
print(f"Unbiased Nested CV Generalization MAE : ${nested_mae_scores.mean():,.2f} (+/- ${nested_mae_scores.std():,.2f})")
print("=" * 70)"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: VALIDATION STRATEGY DECISION GUIDE
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 7.5 Practical Validation Strategy Decision Guide

Selecting the appropriate validation architecture depends strictly on data volume, grouping structure, and temporal dependencies:

| Validation Architecture | When to Use | When NOT to Use | Primary Leakage Risk / Failure Mode |
| :--- | :--- | :--- | :--- |
| **Simple Train/Test Split** | Massive datasets ($n > 100,000$) where model training is slow; rapid baseline prototyping. | Small or medium datasets ($n < 10,000$); high stake production models. | High partition variance; a single split may yield an unrepresentative evaluation score. |
| **K-Fold Cross-Validation** | Standard tabular datasets with independent, identically distributed (i.i.d.) observations. | Data with grouping structures, repeat customers, or time-series ordering. | Leaks correlated group signals or future temporal trends into training folds. |
| **Repeated K-Fold** | Small datasets ($n < 2,000$) or noisy targets where partition sensitivity must be quantified. | Computationally expensive models (e.g., deep learning or huge ensembles). | Flawed statistical tests if analyst treats repeated folds as independent observations. |
| **Group K-Fold** | Clustered data: multiple rows per patient, landlord, company, school, or device. | When the future production task will only evaluate the *exact same* groups already seen. | Group leakage: model memorizes group-level idiosyncrasies and fails on new groups. |
| **TimeSeriesSplit** | Data where observations are ordered in time and future outcomes depend on past trends. | Pure cross-sectional data where observation timestamp has no economic relevance. | Future leakage: model uses future prices/trends to predict past transactions. |
| **Nested Cross-Validation** | High-stakes benchmarks and academic studies where hyperparameter tuning must be strictly unbiased. | Daily production pipelines with heavy compute constraints where simple K-Fold is adequate. | Computational cost ($K_{\text{outer}} \times K_{\text{inner}}$ model fits). |

> [!NOTE]
> **Can We Use Stratified K-Fold in Regression?**
> In classification, `StratifiedKFold` ensures class proportions remain constant across folds. In regression, some practitioners attempt to bin the continuous target $y$ into quantiles and stratify by bins.
> While binning can prevent extreme target outliers from clustering in a single fold, **arbitrary target binning is not a universal regression validation solution**. It discretizes a continuous distribution, discards intra-bin variance, and cannot substitute for structural grouping (`GroupKFold`) or temporal ordering (`TimeSeriesSplit`).

---

# Chapter 8: Learning Curves and Validation Curves

### 8.1 Diagnosing Bias and Variance with Empirical Curves

A common dilemma in applied machine learning is knowing what to do when a model underperforms:
- Should we collect more training data?
- Should we engineer more features?
- Should we increase or decrease regularization?

Two empirical diagnostic tools provide definitive answers:
1. **Learning Curves**: Plot training score and validation score as a function of **training sample size** ($n_{\text{train}}$).
2. **Validation Curves**: Plot training score and validation score as a function of a **single hyperparameter** (e.g., tree depth, regularization strength $\alpha$).

---

### 8.2 Interpreting Learning Curve Regimes

```
     Error (Loss)                               Error (Loss)
       ^                                          ^
       |   Validation Error                       |   Validation Error
       |   -------------------                    |   \
       |                                          |    \   High Variance Gap
       |   -------------------                    |     \-------------------
       |   Training Error                         |     -------------------- Training Error
       +-------------------------> Data (n)       +-------------------------> Data (n)
            HIGH BIAS (Underfitting)                   HIGH VARIANCE (Overfitting)
```

1. **High Bias (Underfitting)**:
   - **Symptom**: Both training error and validation error are **high**.
   - **Plateau**: As sample size increases, training error and validation error converge quickly to an unacceptably high error level.
   - **Remedy**: **Adding more data will NOT help!** You need a more expressive model, more features, polynomial terms, or less regularization.
2. **High Variance (Overfitting)**:
   - **Symptom**: Training error is very low, but validation error is substantially higher (a persistent gap).
   - **Trajectory**: As sample size increases, validation error continues to decrease.
   - **Remedy**: **Adding more data WILL help!** You can also add regularization, reduce model depth, or prune noisy features.
3. **Scikit-Learn Scoring Conventions**:
   In scikit-learn, all evaluation scorers follow the **maximization convention** (higher is better). Loss metrics (MSE, RMSE, MAE) are represented as **negative numbers** (e.g., `neg_mean_squared_error`). An RMSE of \$30,000 is reported as `-30000.0`. We negate these values back to positive physical dollars for clean visualization."""))

    # -------------------------------------------------------------------------
    # CODE CELL: LEARNING CURVES AND VALIDATION CURVES
    # -------------------------------------------------------------------------
    cells.append(("code", r"""from sklearn.model_selection import learning_curve, validation_curve

# 1. Compute Learning Curve for Ridge Regression
train_sizes, train_scores_ridge, val_scores_ridge = learning_curve(
    estimator=Ridge(alpha=100.0),
    X=X_train_processed,
    y=y_train,
    train_sizes=np.linspace(0.1, 1.0, 6),
    cv=5,
    scoring='neg_root_mean_squared_error',
    random_state=42
)

# Convert negative RMSE back to positive dollars
train_rmse_ridge = -train_scores_ridge.mean(axis=1)
val_rmse_ridge = -val_scores_ridge.mean(axis=1)

# Plot Learning Curve: Ridge
plt.figure()
plt.plot(train_sizes, train_rmse_ridge, 'o-', label='Training RMSE')
plt.plot(train_sizes, val_rmse_ridge, 's-', label='Validation RMSE')
plt.xlabel('Training Set Size (Samples)')
plt.ylabel('Root Mean Squared Error ($)')
plt.title('Learning Curve: Ridge Regression (Moderate Bias, Low Variance)')
plt.legend()
plt.show()

# 2. Compute Learning Curve for Deep Decision Tree (High Variance Demo)
train_sizes_dt, train_scores_dt, val_scores_dt = learning_curve(
    estimator=DecisionTreeRegressor(max_depth=15, random_state=42),
    X=X_train_processed,
    y=y_train,
    train_sizes=np.linspace(0.1, 1.0, 6),
    cv=5,
    scoring='neg_root_mean_squared_error',
    random_state=42
)

train_rmse_dt = -train_scores_dt.mean(axis=1)
val_rmse_dt = -val_scores_dt.mean(axis=1)

# Plot Learning Curve: Deep Decision Tree
plt.figure()
plt.plot(train_sizes_dt, train_rmse_dt, 'o-', label='Training RMSE')
plt.plot(train_sizes_dt, val_rmse_dt, 's-', label='Validation RMSE')
plt.xlabel('Training Set Size (Samples)')
plt.ylabel('Root Mean Squared Error ($)')
plt.title('Learning Curve: Deep Decision Tree (High Variance, Severe Overfitting)')
plt.legend()
plt.show()

# 3. Compute Validation Curve: Decision Tree Max Depth
param_range = np.array([2, 4, 6, 8, 10, 12, 14, 18])
train_scores_vc, val_scores_vc = validation_curve(
    estimator=DecisionTreeRegressor(random_state=42),
    X=X_train_processed,
    y=y_train,
    param_name='max_depth',
    param_range=param_range,
    cv=5,
    scoring='neg_root_mean_squared_error'
)

train_rmse_vc = -train_scores_vc.mean(axis=1)
val_rmse_vc = -val_scores_vc.mean(axis=1)

# Plot Validation Curve
plt.figure()
plt.plot(param_range, train_rmse_vc, 'o-', label='Training RMSE')
plt.plot(param_range, val_rmse_vc, 's-', label='Validation RMSE')
plt.xlabel('Decision Tree Max Depth')
plt.ylabel('Root Mean Squared Error ($)')
plt.title('Validation Curve: Impact of Tree Depth on Underfitting vs. Overfitting')
plt.legend()
plt.show()

# Print optimal sweet spot depth
best_depth_idx = np.argmin(val_rmse_vc)
print("Validation Curve Diagnosis:")
print("=" * 60)
print(f"Optimal Tree Depth for Minimal Validation RMSE: {param_range[best_depth_idx]}")
print(f"Validation RMSE at Optimal Depth              : ${val_rmse_vc[best_depth_idx]:,.2f}")
print(f"Validation RMSE at Depth 18 (Severe Overfit)  : ${val_rmse_vc[-1]:,.2f}")
print("=" * 60)"""))

    return cells
