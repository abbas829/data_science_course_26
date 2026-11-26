"""
part10_pipelines_and_tuning.py
Sections 16 and 17 for Week 10 Day 68:
- Section 16: Leakage-Safe Preprocessing and Mixed-Data Pipelines
  - ColumnTransformer, SimpleImputer, OneHotEncoder, and Pipeline
  - Sparse vs. Dense Matrix Compatibility
- Section 17: Hyperparameter Tuning and Cross-Validation
  - Search Space Design for Gradient Boosting
  - Systematic GridSearchCV Inside Preprocessing Pipeline
  - Unbiased Holdout Test-Set Validation
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 16: LEAKAGE-SAFE PREPROCESSING AND MIXED DATA
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 16 — Leakage-Safe Preprocessing and Mixed Data

### 16.1 The Architecture of Data Leakage in Ensembles

In applied machine learning, **Data Leakage** occurs when information from outside the training dataset (specifically from validation or test folds) inadvertently leaks into the feature creation, imputation, or model selection process.

#### Common Vectors of Preprocessing Leakage:
1. **Global Imputation**: Computing the column mean or median across the entire dataset before calling `train_test_split()`. The test set's distribution subtly pulls the imputation values, distorting out-of-sample performance.
2. **Global Categorical Encoding**: Fitting `OneHotEncoder` on all rows. If the test set contains categories not present in training, global encoding hides the production hazard of unseen categories.
3. **Feature Selection Before Cross-Validation**: Screening features on the full dataset before partitioning folds.

```
  INCORRECT (LEAKAGE):
  Full Raw Dataset (100%) ──► [Global Imputer + One-Hot] ──► Train/Test Split ──► Over-Optimistic CV!
  
  CORRECT (LEAKAGE-SAFE):
  Full Raw Dataset (100%) ──► Train/Test Split (80/20)
                                    │
                    ┌───────────────┴────────────────┐
                    ▼                                ▼
            Train Set (80%)                    Test Set (20%)
                    │                                │
         [Fit Imputer & Encoder]            [Transform ONLY]
                    │                                │
                    ▼                                ▼
         [Fit Gradient Boosting]            [Evaluate Generalization]
```

#### Tree Models and Feature Scaling
Unlike linear models, support vector machines, and neural networks, **decision trees and gradient boosted ensembles are completely invariant to monotonic transformations of continuous features**. 

Standardizing numerical features ($\frac{x - \mu}{\sigma}$) or min-max scaling ($[0, 1]$) does not alter tree split finding or final predictions. However, **missing-value imputation** and **categorical encoding** remain mandatory when deploying classical `GradientBoostingRegressor` and `GradientBoostingClassifier`.

---

### 16.2 Building an End-to-End Leakage-Safe Pipeline

We construct a synthetic mixed-type tabular dataset containing:
- Continuous numeric features with missing values (`np.nan`).
- Low-cardinality nominal categorical features.
- A continuous target.
"""))

    # Code Cell: Leakage-Safe Pipeline
    cells.append(("code", r"""import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Synthesize a realistic mixed-type dataset with missing values
rng = np.random.default_rng(42)
n_records = 2500

# Continuous numeric features
sqft = rng.normal(1800, 450, size=n_records).clip(500, 5000)
age = rng.uniform(0, 50, size=n_records)
income = rng.normal(65000, 15000, size=n_records).clip(20000, 150000)

# Categorical features
locations = rng.choice(["Urban", "Suburban", "Rural"], size=n_records, p=[0.4, 0.45, 0.15])
property_type = rng.choice(["SingleFamily", "Condo", "Townhouse"], size=n_records, p=[0.6, 0.25, 0.15])

# Inject missing values into continuous features
mask_sqft_nan = rng.random(size=n_records) < 0.08
mask_age_nan = rng.random(size=n_records) < 0.05
sqft[mask_sqft_nan] = np.nan
age[mask_age_nan] = np.nan

# True price target with interactions and non-linearities
base_price = (
    120.0 * np.nan_to_num(sqft, nan=1800) -
    800.0 * np.nan_to_num(age, nan=25) +
    1.2 * income +
    np.where(locations == "Urban", 45000, np.where(locations == "Suburban", 20000, 0)) +
    rng.normal(0, 15000, size=n_records)
)

df_mixed = pd.DataFrame({
    "sqft": sqft,
    "age": age,
    "income": income,
    "location": locations,
    "property_type": property_type,
    "price": base_price
})

print(f"Mixed Dataset: {df_mixed.shape[0]} rows, {df_mixed.shape[1]} columns.")
print(f"Missing Values: sqft={df_mixed['sqft'].isna().sum()}, age={df_mixed['age'].isna().sum()}")

# Step 2: STRICT Train/Test Partitioning BEFORE any preprocessing
X_df = df_mixed.drop(columns=["price"])
y_series = df_mixed["price"]

X_tr_mix, X_te_mix, y_tr_mix, y_te_mix = train_test_split(
    X_df, y_series, test_size=0.20, random_state=42
)

# Step 3: Construct Leakage-Safe ColumnTransformer
numeric_features = ["sqft", "age", "income"]
categorical_features = ["location", "property_type"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Step 4: Encapsulate Preprocessor and GradientBoostingRegressor into unified Pipeline
full_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=3,
        random_state=42
    ))
])

# Step 5: Fit strictly on training set
full_pipeline.fit(X_tr_mix, y_tr_mix)

# Step 6: Evaluate on holdout test set
y_te_pred_mix = full_pipeline.predict(X_te_mix)
pipe_rmse = np.sqrt(mean_squared_error(y_te_mix, y_te_pred_mix))
pipe_r2 = r2_score(y_te_mix, y_te_pred_mix)

print("=" * 80)
print("LEAKAGE-SAFE PIPELINE EVALUATION ON UNTOUCHED TEST SET")
print("=" * 80)
print(f"Test RMSE: ${pipe_rmse:,.2f}")
print(f"Test R^2:   {pipe_r2:.4f}")
"""))

    # -------------------------------------------------------------------------
    # SECTION 17: HYPERPARAMETER TUNING AND CROSS-VALIDATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 17 — Hyperparameter Tuning and Cross-Validation

### 17.1 Principled Search Space Design for Gradient Boosting

Hyperparameter tuning in GBDT requires navigating interconnected dimensions. Rather than running an unconstrained Cartesian product of dozens of parameters (which wastes CPU cycles on degenerate configurations), a skilled engineer focuses on the **vital triad**:
1. **Capacity Control**: `max_depth` (e.g., $\{2, 3, 4\}$) and `min_samples_leaf` ($\{5, 15\}$).
2. **Shrinkage & Iterations**: `learning_rate` ($\{0.05, 0.1\}$) and `n_estimators` ($\{100, 200\}$).
3. **Stochastic Regularization**: `subsample` ($\{0.8, 1.0\}$).

```
   Total Combinations = 2 (learning_rate) x 2 (n_estimators) x 2 (max_depth) x 2 (subsample) = 16 models
   Across 3-Fold Cross-Validation = 48 total fits (computable in seconds on 16GB RAM)
```

---

### 17.2 Systematic Cross-Validation with `GridSearchCV` inside a Pipeline
"""))

    # Code Cell: Systematic Tuning
    cells.append(("code", r"""import time
from sklearn.model_selection import GridSearchCV, KFold

# Define a compact, high-impact hyperparameter search space
param_grid = {
    "model__learning_rate": [0.05, 0.10],
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 4],
    "model__subsample": [0.8, 1.0]
}

# 3-Fold Cross-Validation for computational efficiency
cv_strategy = KFold(n_splits=3, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=full_pipeline,
    param_grid=param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv_strategy,
    n_jobs=-1,
    return_train_score=True
)

print("Executing GridSearchCV over 16 parameter configurations (48 total fits)...")
t_start = time.perf_counter()
grid_search.fit(X_tr_mix, y_tr_mix)
search_duration = time.perf_counter() - t_start

print(f"Search completed in {search_duration:.2f} seconds!")
print(f"Optimal CV Parameters: {grid_search.best_params_}")
print(f"Best CV RMSE:           ${-grid_search.best_score_:,.2f}")

# Final Unbiased Evaluation on Untouched Test Set
best_pipeline = grid_search.best_estimator_
y_final_test_pred = best_pipeline.predict(X_te_mix)
final_test_rmse = np.sqrt(mean_squared_error(y_te_mix, y_final_test_pred))
final_test_r2 = r2_score(y_te_mix, y_final_test_pred)

print(f"\nFinal Test Evaluation (Untouched Holdout Set):")
print(f"  Test RMSE: ${final_test_rmse:,.2f}")
print(f"  Test R^2:   {final_test_r2:.4f}")
"""))

    # Practice task
    cells.append(("markdown", r"""### 17.3 Practice Task 17.1

1. Why is it essential to embed `preprocessor` inside the `Pipeline` passed to `GridSearchCV`, rather than preprocessing the data once before calling `GridSearchCV`?
2. If `GridSearchCV` selected `max_depth=4`, `learning_rate=0.10`, and `subsample=0.8`, what does this indicate about the underlying interaction complexity of the data?
"""))

    return cells
