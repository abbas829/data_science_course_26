"""
part05_embedded_selection_and_mixed_data.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 10: Embedded Feature Selection (L1 Lasso, L2 Ridge, Elastic Net, Random Forest MDI, Permutation Importance, Gradient Boosting)
- Part 11: Feature Selection for Mixed Data (ColumnTransformer, Pipeline, OneHotEncoder, get_feature_names_out)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 10: Embedded Feature Selection
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 10: Embedded Feature Selection

Embedded methods integrate feature selection directly into the mathematical optimization of the model objective function.

### 10.1 Regularization in Linear Models: $L_1$ Lasso vs. $L_2$ Ridge vs. Elastic Net

Consider a penalized logistic regression loss function:
$$\min_{\mathbf{w}, b} \left\{ \frac{1}{N} \sum_{i=1}^N \mathcal{L}(y_i, \mathbf{w}^T \mathbf{x}_i + b) + \mathcal{R}(\mathbf{w}) \right\}$$

1. **$L_1$ Regularization (Lasso, $\mathcal{R}(\mathbf{w}) = \lambda \|\mathbf{w}\|_1 = \lambda \sum |\mathbf{w}_j|$):**
   * **Geometric Sparsity:** The $L_1$ penalty ball has sharp vertices along coordinate axes. The elliptical contours of the log-loss objective intersect the $L_1$ ball at these non-differentiable corners, forcing many weights $w_j$ to become **exactly zero**.
   * **Automatic Selection:** Features with $w_j = 0$ are completely removed from the decision boundary.
2. **$L_2$ Regularization (Ridge, $\mathcal{R}(\mathbf{w}) = \frac{\lambda}{2} \|\mathbf{w}\|_2^2 = \frac{\lambda}{2} \sum \mathbf{w}_j^2$):**
   * **Smooth Shrinkage:** The $L_2$ ball is a smooth hypersphere. Contours intersect tangentially off the axes. Weights shrink toward zero but **never equal zero**.
   * **Collinearity Handling:** When two features are collinear, $L_2$ splits the coefficient weight between them ($w_1 \approx w_2 \approx w^* / 2$), whereas $L_1$ arbitrarily chooses one and zeros the other.
3. **Elastic Net ($\mathcal{R}(\mathbf{w}) = \lambda \left[ \alpha \|\mathbf{w}\|_1 + \frac{1 - \alpha}{2} \|\mathbf{w}\|_2^2 \right]$):**
   * Combines the sparsity of $L_1$ with the grouping effect of $L_2$. Useful when features are strongly correlated.

> [!WARNING]
> **Why Standardization is Mandatory for Regularized Models:**
> The penalty $\lambda \sum |w_j|$ treats every coefficient equally. If feature $X_1$ is measured in dollars ($10^4$) and $X_2$ in tenure years ($10^1$), their raw coefficients differ by three orders of magnitude. The regularizer penalizes $w_2$ thousands of times more heavily simply due to units of measurement! Features must be scaled ($z$-scores) before fitting regularized linear models.
"""))

    cells.append(("code", """# Demonstrating L1 Lasso vs. L2 Ridge vs. Elastic Net on Standardized Training Data
from sklearn.linear_model import LogisticRegression

# 1. L1-Regularized Logistic Regression (Lasso) with SAGA solver
C_lasso = 0.15  # C = 1 / lambda (smaller C = stronger regularization)
model_l1 = LogisticRegression(
    penalty='l1',
    C=C_lasso,
    solver='saga',
    max_iter=300,
    random_state=GLOBAL_SEED
)
model_l1.fit(X_train_std, y_train)
l1_coefs = model_l1.coef_.ravel()

# 2. L2-Regularized Logistic Regression (Ridge)
model_l2 = LogisticRegression(
    penalty='l2',
    C=1.0,
    solver='lbfgs',
    max_iter=300,
    random_state=GLOBAL_SEED
)
model_l2.fit(X_train_std, y_train)
l2_coefs = model_l2.coef_.ravel()

# 3. Elastic Net Logistic Regression (l1_ratio = 0.5)
model_enet = LogisticRegression(
    penalty='elasticnet',
    C=C_lasso,
    l1_ratio=0.5,
    solver='saga',
    max_iter=300,
    random_state=GLOBAL_SEED
)
model_enet.fit(X_train_std, y_train)
enet_coefs = model_enet.coef_.ravel()

# Compile Regularization Comparison Table
reg_comparison = pd.DataFrame({
    'feature': X_train_std.columns,
    'L1_coef': l1_coefs.round(4),
    'L1_zeroed': (l1_coefs == 0.0),
    'L2_coef': l2_coefs.round(4),
    'ElasticNet_coef': enet_coefs.round(4)
}).sort_values('L1_coef', key=abs, ascending=False).reset_index(drop=True)

print("--- Regularized Linear Model Coefficients (Standardized Features) ---")
display(reg_comparison)

n_zeroed = (l1_coefs == 0.0).sum()
print(f"\\nL1 Lasso completely zeroed out {n_zeroed} of {len(l1_coefs)} features.")
"""))

    cells.append(("markdown", """### 10.2 Tree-Based Feature Importance (MDI) vs. Validation Permutation Importance

Tree ensemble algorithms provide intrinsic feature importance measurements, but their statistical interpretations differ drastically:

#### 1. Mean Decrease in Impurity (MDI / Gini Importance):
Measures the total reduction in criterion (Gini impurity or cross-entropy) brought by splits on feature $X_j$ across all trees:
$$\text{MDI}(X_j) = \frac{1}{T} \sum_{t=1}^T \sum_{s \in \text{splits}(t, X_j)} \Delta \text{Impurity}(s)$$
* **Severe Bias:** MDI is calculated strictly on **in-sample training splits**. It strongly favors continuous features with many unique split points and high-cardinality categories, even if they are pure noise!

#### 2. Permutation Feature Importance:
Evaluated on **unseen validation data** $D_{\text{val}}$:
1. Record baseline validation score: $\text{Score}_{\text{base}} = \mathcal{M}(f, D_{\text{val}})$.
2. For each feature $X_j$, shuffle its values across rows, destroying the dependency between $X_j$ and $y$ while preserving marginal distributions.
3. Compute the drop in validation score:
   $$\Delta \text{Score}(X_j) = \text{Score}_{\text{base}} - \mathcal{M}(f, D_{\text{val}}^{(j)})$$
* **Unbiased Metric:** Reflects genuine generalization value. If a feature was overfit noise, permuting it will not hurt the validation score (it may even improve it!).
* **Limitation with Correlated Predictors:** If $X_1$ and $X_2$ are collinear duplicates, shuffling $X_1$ alone will not degrade the model because the tree can route splits through $X_2$. Consequently, **both collinear features can receive falsely low permutation importance scores**.
"""))

    cells.append(("code", """# Comparing Tree MDI vs. Validation Permutation Importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# Standardize validation subset to match X_train_std
X_val_num = df_val_sanitized[num_cols].fillna(df_train_sanitized[num_cols].median())
X_val_std = pd.DataFrame(
    scaler.transform(X_val_num),
    columns=num_cols,
    index=df_val_sanitized.index
)
y_val = df_val_sanitized['is_fraud']

# Fit Random Forest on Training Subset (15,000 samples for swift benchmarking)
rf_sub_idx = rng.choice(len(X_train_std), size=15_000, replace=False)
X_rf_train = X_train_std.iloc[rf_sub_idx]
y_rf_train = y_train.iloc[rf_sub_idx]

rf_model = RandomForestClassifier(
    n_estimators=60,
    max_depth=10,
    min_samples_leaf=10,
    random_state=GLOBAL_SEED,
    n_jobs=1
)
rf_model.fit(X_rf_train, y_rf_train)

# 1. Tree MDI Importance
rf_mdi = rf_model.feature_importances_

# 2. Permutation Importance on Out-of-Time Validation Data
perm_res = permutation_importance(
    rf_model,
    X_val_std,
    y_val,
    scoring='average_precision',
    n_repeats=5,
    random_state=GLOBAL_SEED,
    n_jobs=1
)
perm_means = perm_res.importances_mean

# Compile Comparison Table
importance_df = pd.DataFrame({
    'feature': X_train_std.columns,
    'rf_mdi_importance': rf_mdi.round(4),
    'rf_mdi_rank': stats.rankdata(-rf_mdi, method='min').astype(int),
    'val_permutation_importance': perm_means.round(4),
    'val_perm_rank': stats.rankdata(-perm_means, method='min').astype(int)
}).sort_values('val_permutation_importance', ascending=False).reset_index(drop=True)

print("--- Tree-Based Importance vs. Validation Permutation Importance ---")
display(importance_df)
"""))

    cells.append(("markdown", """### Visual Comparison of Embedded Importance Profiles
We visualize how validation permutation importance contrasts with in-sample MDI.
"""))

    cells.append(("code", """# Matplotlib Visual: Validation Permutation Importance
sorted_imp = importance_df.sort_values('val_permutation_importance', ascending=True)

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(sorted_imp['feature'], sorted_imp['val_permutation_importance'], align='center')
ax.set_xlabel("Mean Validation Average Precision Drop")
ax.set_title("Validation Permutation Feature Importance (Random Forest)")
ax.grid(axis='x', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 11: Feature Selection for Mixed Data
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 11: Feature Selection for Mixed Data

Enterprise machine learning datasets comprise mixed data: continuous variables, ratios, ordinal counts, low-cardinality categories, and high-cardinality keys.

### Architectural Challenges in Mixed Pipelines:
1. **Raw Business Columns vs. Encoded Matrix Columns:**
   * An input DataFrame might have 12 business features (e.g., `amount`, `device_type`, `merchant_category`).
   * After one-hot encoding, `merchant_category` expands into 7 binary columns (`cat_groceries`, `cat_electronics`, ...).
   * Feature selection algorithms operate on the **encoded matrix columns**, not the original raw business attributes!
2. **Feature Name Alignment:**
   * Tracking feature provenance across multiple preprocessing stages requires leveraging Scikit-learn's `get_feature_names_out()` API.
3. **Handling Rare and Unseen Categories:**
   * In out-of-time inference, previously unseen categories will appear. Using `OneHotEncoder(handle_unknown='ignore')` prevents inference crashes by assigning an all-zero vector to unseen levels.

---

### Constructing the Reusable Mixed Preprocessor
We configure a `ColumnTransformer`:
* **Continuous Features:** Imputed with median $\to$ Scaled via `StandardScaler`.
* **Categorical Features:** Imputed with most frequent level $\to$ Encoded via `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
"""))

    cells.append(("code", """# Production ColumnTransformer for Heterogeneous Mixed Features
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Define explicit column groups from our sanitized dataset
raw_numerical_cols = [
    'amount', 'customer_age', 'customer_income', 'account_tenure_days',
    'historical_txn_count', 'historical_avg_amount', 'time_since_prev_txn_hours',
    'hour_of_day', 'is_weekend', 'amount_to_avg_ratio', 'velocity_risk_score'
]

raw_categorical_cols = [
    'merchant_category', 'payment_method', 'customer_region',
    'device_type', 'customer_segment'
]

# Build Preprocessing Pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, raw_numerical_cols),
        ('cat', categorical_transformer, raw_categorical_cols)
    ],
    remainder='drop'
)

# Fit preprocessor on training data only
preprocessor.fit(df_train_sanitized)

# Extract encoded feature names using modern Scikit-Learn API
encoded_feature_names = preprocessor.get_feature_names_out()
print(f"Total Raw Business Features   : {len(raw_numerical_cols) + len(raw_categorical_cols)}")
print(f"Total Encoded Matrix Features : {len(encoded_feature_names)}")
print(f"Sample Encoded Column Names   : {list(encoded_feature_names[:8])} ...")
"""))

    return cells
