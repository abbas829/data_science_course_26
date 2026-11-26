"""
part07_case_studies.py
Chapters 19 and 20 for Week 10 Day 66:
- Chapter 19: Regression Case Study: House-Price Prediction
- Chapter 20: Classification Case Study: Customer Churn Prediction
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 19 MARKDOWN: Regression Case Study: House-Price Prediction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART V — REGRESSION AND CLASSIFICATION CASE STUDIES

# Chapter 19 — Regression Case Study: House-Price Prediction

### 19.1 Problem Context & Data-Generating Process

In this capstone case study, we construct an end-to-end, leakage-safe regression pipeline to predict residential property prices.
The synthetic dataset comprises $N = 3,500$ residential housing transactions featuring non-linear price curves, complex location interactions, collinear features, and missing values:

- `living_area`: Continuous square footage (600 to 4,500 sqft). Non-linear square-root scaling with diminishing returns.
- `bedrooms`: Discrete count (1 to 6).
- `bathrooms`: Discrete/fractional count (1.0 to 4.5). Strongly correlated with living area and bedrooms.
- `property_age`: Property age in years (0 to 100). Depreciation curve with historic revival premium for very old homes.
- `distance_to_center`: Distance to urban center in kilometers (0.5 to 30 km). Exponential decay on land valuation.
- `neighborhood`: Categorical (`Downtown`, `Suburban`, `Rural`, `Historic_District`). Multiplicative interaction with area.
- `condition`: Categorical ordinal (`Poor`, `Fair`, `Good`, `Excellent`).
- `parking_spaces`: Discrete garage capacity (0 to 3).
- **Contamination**: Missing values injected randomly into `living_area` (4%) and `condition` (3%).
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: House Price Synthetic Dataset Generation
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 19 Code: Generating Synthetic House-Price Dataset (n=3,500)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n_houses = 3500

# 1. Generate Raw Predictors
living_area = rng.gamma(shape=6.0, scale=300.0, size=n_houses) + 400.0  # ~2200 sqft avg
bedrooms = np.clip(np.round(living_area / 550.0 + rng.normal(0, 0.6, size=n_houses)), 1, 6).astype(int)
bathrooms = np.clip(np.round(bedrooms * 0.65 + rng.normal(0, 0.4, size=n_houses) * 2) / 2.0, 1.0, 5.0)
property_age = rng.uniform(0, 80, size=n_houses)
distance_to_center = rng.exponential(scale=7.0, size=n_houses) + 0.5
parking_spaces = rng.choice([0, 1, 2, 3], p=[0.15, 0.45, 0.30, 0.10], size=n_houses)
neighborhood = rng.choice(['Downtown', 'Suburban', 'Rural', 'Historic_District'], p=[0.25, 0.45, 0.18, 0.12], size=n_houses)
condition = rng.choice(['Poor', 'Fair', 'Good', 'Excellent'], p=[0.10, 0.25, 0.45, 0.20], size=n_houses)

# 2. Complex Realistic Target Mechanics
# Base valuation: $120/sqft with non-linear scaling
base_val = 150.0 * np.sqrt(living_area) * 22.0
# Neighborhood multipliers
neigh_mult = {'Downtown': 1.45, 'Suburban': 1.05, 'Rural': 0.75, 'Historic_District': 1.30}
mult_vec = np.array([neigh_mult[n] for n in neighborhood])
# Condition bonuses
cond_add = {'Poor': -35000, 'Fair': -10000, 'Good': 15000, 'Excellent': 45000}
cond_vec = np.array([cond_add[c] for c in condition])
# Distance penalty: -$3,500 per km
dist_penalty = -3500.0 * distance_to_center
# Age effect: depreciation until 50 years, then historic premium
age_effect = -1200.0 * property_age + 20.0 * (property_age ** 2) / 3.0

price = (base_val * mult_vec + cond_vec + dist_penalty + age_effect +
         bedrooms * 8000.0 + bathrooms * 14000.0 + parking_spaces * 12000.0 +
         rng.normal(0, 22000, size=n_houses))
price = np.maximum(price, 65000.0) # minimum floor

df_house = pd.DataFrame({
    'living_area': living_area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'property_age': property_age,
    'distance_to_center': distance_to_center,
    'parking_spaces': parking_spaces,
    'neighborhood': neighborhood,
    'condition': condition,
    'price': price
})

# Inject 4% missing in living_area and 3% missing in condition
missing_mask_area = rng.uniform(0, 1, size=n_houses) < 0.04
missing_mask_cond = rng.uniform(0, 1, size=n_houses) < 0.03
df_house.loc[missing_mask_area, 'living_area'] = np.nan
df_house.loc[missing_mask_cond, 'condition'] = np.nan

print(f"Generated Housing Dataset Shape: {df_house.shape}")
print(f"Missing Values:\n{df_house.isna().sum()[df_house.isna().sum() > 0]}")
print(df_house.head(4).to_string())
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 2: Preprocessing and Model Benchmark Suite
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 19 Code: Building Leakage-Safe Pipelines and Benchmarking 6 Models
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

X_h = df_house.drop(columns=['price'])
y_h = df_house['price']

# Strict 80/20 train/test split
X_h_tr, X_h_te, y_h_tr, y_h_te = train_test_split(X_h, y_h, test_size=0.20, random_state=42)

# Define feature types
num_cols = ['living_area', 'bedrooms', 'bathrooms', 'property_age', 'distance_to_center', 'parking_spaces']
cat_cols = ['neighborhood', 'condition']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ]), cat_cols)
    ]
)

# Benchmark models dictionary
cv_kf = KFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "1. DummyRegressor (Baseline)": DummyRegressor(strategy='mean'),
    "2. LinearRegression": LinearRegression(),
    "3. DecisionTree (Unconstrained)": DecisionTreeRegressor(random_state=42),
    "4. DecisionTree (Pre-Pruned: depth=7, leaf=15)": DecisionTreeRegressor(max_depth=7, min_samples_leaf=15, random_state=42),
    "5. DecisionTree (Cost-Complexity Pruned)": DecisionTreeRegressor(ccp_alpha=4.5e6, random_state=42),
    "6. RandomForest (Benchmark, 50 trees)": RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
}

benchmark_rows = []

for name, estimator in models.items():
    pipe = Pipeline([
        ('prep', preprocessor),
        ('model', estimator)
    ])
    
    # Measure fit time and 5-fold CV RMSE
    t0 = time.time()
    cv_neg_rmse = cross_val_score(pipe, X_h_tr, y_h_tr, cv=cv_kf, scoring='neg_root_mean_squared_error')
    cv_neg_mae = cross_val_score(pipe, X_h_tr, y_h_tr, cv=cv_kf, scoring='neg_mean_absolute_error')
    fit_time = time.time() - t0
    
    # Train on full train set and evaluate on test set
    pipe.fit(X_h_tr, y_h_tr)
    preds_te = pipe.predict(X_h_te)
    
    test_rmse = root_mean_squared_error(y_h_te, preds_te)
    test_mae = mean_absolute_error(y_h_te, preds_te)
    test_r2 = r2_score(y_h_te, preds_te)
    
    # Extract tree structure if single tree
    model_obj = pipe.named_steps['model']
    if hasattr(model_obj, 'tree_'):
        n_nodes = model_obj.tree_.node_count
        n_leaves = model_obj.get_n_leaves()
        depth = model_obj.get_depth()
    else:
        n_nodes, n_leaves, depth = "-", "-", "-"
        
    benchmark_rows.append({
        "Model": name,
        "CV RMSE ($)": round(-cv_neg_rmse.mean(), 2),
        "CV MAE ($)": round(-cv_neg_mae.mean(), 2),
        "Test RMSE ($)": round(test_rmse, 2),
        "Test MAE ($)": round(test_mae, 2),
        "Test R²": round(test_r2, 4),
        "Nodes": n_nodes,
        "Leaves": n_leaves,
        "Depth": depth
    })

df_reg_bench = pd.DataFrame(benchmark_rows)
print("House Price Prediction Benchmark Results Table:")
print(df_reg_bench.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 3: Residual Diagnostics & Error Analysis by Price Tier
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 19 Code: Residual Diagnostics and Error Analysis by Price Tier
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Fit the optimal pre-pruned tree pipeline
best_tree_pipe = Pipeline([
    ('prep', preprocessor),
    ('model', DecisionTreeRegressor(max_depth=7, min_samples_leaf=15, random_state=42))
])
best_tree_pipe.fit(X_h_tr, y_h_tr)
test_preds = best_tree_pipe.predict(X_h_te)
residuals = y_h_te - test_preds

# Figure 19.1: Residuals vs. Predicted Values
plt.figure(figsize=(9, 5))
plt.scatter(test_preds, residuals, alpha=0.5, edgecolors='black')
plt.axhline(0, linestyle='--')
plt.xlabel("Predicted Price ($)")
plt.ylabel("Residual (Actual - Predicted, $)")
plt.title("Figure 19.1: Residual Plot for Decision Tree Regressor (Piecewise Steps Visible)")
plt.show()

# Residual Analysis by Price Tier (Low, Medium, High)
df_eval = pd.DataFrame({
    'Actual_Price': y_h_te,
    'Predicted_Price': test_preds,
    'Absolute_Error': np.abs(residuals)
})
df_eval['Price_Tier'] = pd.qcut(df_eval['Actual_Price'], q=3, labels=['Low (<33%)', 'Medium (33-66%)', 'High (>66%)'])

tier_summary = df_eval.groupby('Price_Tier', observed=False).agg(
    Sample_Count=('Actual_Price', 'count'),
    Mean_Actual_Price=('Actual_Price', 'mean'),
    Mean_Absolute_Error=('Absolute_Error', 'mean'),
    Median_Absolute_Error=('Absolute_Error', 'median')
).reset_index()

print("Residual Error Breakdown by Price Tier:")
print(tier_summary.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 20 MARKDOWN: Classification Case Study: Customer Churn
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 20 — Classification Case Study: Customer Churn or Default

### 20.1 Business Problem & Imbalanced Data Context

In subscription business models (telecom, SaaS, digital media), customer retention is critical. Acquiring a new customer costs 5 to 7 times more than retaining an existing one.

We generate a realistic Customer Churn dataset of $N = 3,500$ accounts with ~20% churn prevalence (imbalanced):
- `tenure_months`: Continuous account tenure (1 to 72 months). Churn risk drops exponentially after month 12.
- `monthly_charges`: Continuous monthly subscription billing (\$20 to \$120).
- `total_charges`: Cumulative billing.
- `support_tickets`: Number of customer care complaints filed (0 to 10). Critical non-linear interaction with churn.
- `contract_type`: Categorical (`Month-to-month`, `One_year`, `Two_year`).
- `payment_method`: Categorical (`Electronic_check`, `Mailed_check`, `Bank_transfer`, `Credit_card`).
- `internet_service`: Categorical (`Fiber_optic`, `DSL`, `No`).

---

### 20.2 The Deception of Accuracy in Imbalanced Classification

If 80% of customers do not churn, a naive `DummyClassifier` that always predicts "No Churn" achieves **80% Accuracy** while capturing **0% of churners** ($\text{Recall} = 0.0$), resulting in catastrophic business losses.
Therefore, our primary operational metrics are **Precision, Recall, F1-Score, and ROC-AUC**.

Furthermore, false positives and false negatives carry asymmetric business costs:
- **Cost of False Negative (FN)**: A churner is missed; customer cancels service. Lost Customer Lifetime Value = **\$500**.
- **Cost of False Positive (FP)**: A loyal customer is flagged as churning; company sends a retention discount voucher. Cost = **\$25**.
Because FN is $20\times$ more costly than FP, the operational decision threshold must be adjusted downward on validation data.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 4: Churn Synthetic Dataset Generation
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 20 Code: Generating Synthetic Customer Churn Dataset (n=3,500)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n_cust = 3500

# Predictors
tenure = rng.integers(1, 73, size=n_cust)
monthly_charges = rng.uniform(20.0, 115.0, size=n_cust)
total_charges = tenure * monthly_charges + rng.normal(0, 50, size=n_cust)
total_charges = np.maximum(total_charges, monthly_charges)
support_tickets = rng.poisson(lam=1.5, size=n_cust)
contract_type = rng.choice(['Month-to-month', 'One_year', 'Two_year'], p=[0.55, 0.25, 0.20], size=n_cust)
payment_method = rng.choice(['Electronic_check', 'Mailed_check', 'Bank_transfer', 'Credit_card'], p=[0.35, 0.20, 0.25, 0.20], size=n_cust)
internet_service = rng.choice(['Fiber_optic', 'DSL', 'No'], p=[0.45, 0.35, 0.20], size=n_cust)

# Log-odds of Churn (Ground Truth Mechanics)
log_odds = (
    -1.8  # baseline
    - 0.04 * tenure
    + 0.018 * monthly_charges
    + 0.45 * support_tickets
    + (contract_type == 'Month-to-month') * 0.90
    - (contract_type == 'Two_year') * 1.20
    + (internet_service == 'Fiber_optic') * 0.40
    + (payment_method == 'Electronic_check') * 0.35
    + (support_tickets >= 4) * (contract_type == 'Month-to-month') * 0.80  # Non-linear interaction
)

churn_probs = 1.0 / (1.0 + np.exp(-log_odds))
churn = rng.binomial(1, churn_probs)

df_churn = pd.DataFrame({
    'tenure_months': tenure,
    'monthly_charges': monthly_charges,
    'total_charges': total_charges,
    'support_tickets': support_tickets,
    'contract_type': contract_type,
    'payment_method': payment_method,
    'internet_service': internet_service,
    'churn': churn
})

# Inject 3% missing values
df_churn.loc[rng.uniform(0, 1, size=n_cust) < 0.03, 'monthly_charges'] = np.nan
df_churn.loc[rng.uniform(0, 1, size=n_cust) < 0.03, 'contract_type'] = np.nan

print(f"Customer Churn Dataset Shape: {df_churn.shape}")
print(f"Class Balance (Churn Rate): {df_churn['churn'].mean() * 100:.2f}%")
print(df_churn.head(4).to_string())
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 5: Classification Benchmark Suite
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 20 Code: Churn Benchmark Suite Across 6 Classification Pipelines
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

X_c = df_churn.drop(columns=['churn'])
y_c = df_churn['churn']

# Strict 3-way split: 60% Train, 20% Validation (for threshold tuning), 20% Test (Final Audit)
X_c_tr, X_c_temp, y_c_tr, y_c_temp = train_test_split(X_c, y_c, test_size=0.40, stratify=y_c, random_state=42)
X_c_val, X_c_te, y_c_val, y_c_te = train_test_split(X_c_temp, y_c_temp, test_size=0.50, stratify=y_c_temp, random_state=42)

churn_num = ['tenure_months', 'monthly_charges', 'total_charges', 'support_tickets']
churn_cat = ['contract_type', 'payment_method', 'internet_service']

churn_preprocessor = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='median'), churn_num),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ]), churn_cat)
    ]
)

clf_models = {
    "1. DummyClassifier (Stratified)": DummyClassifier(strategy='stratified', random_state=42),
    "2. LogisticRegression (Balanced)": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "3. DecisionTree (Unconstrained)": DecisionTreeClassifier(random_state=42),
    "4. DecisionTree (Pre-Pruned: depth=5, leaf=20)": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight='balanced', random_state=42),
    "5. DecisionTree (Cost-Complexity Pruned)": DecisionTreeClassifier(ccp_alpha=0.0035, class_weight='balanced', random_state=42),
    "6. RandomForest (Benchmark, 50 trees)": RandomForestClassifier(n_estimators=50, max_depth=8, class_weight='balanced', random_state=42, n_jobs=-1)
}

clf_benchmark_rows = []

for name, estimator in clf_models.items():
    pipe = Pipeline([
        ('prep', churn_preprocessor),
        ('model', estimator)
    ])
    pipe.fit(X_c_tr, y_c_tr)
    
    y_pred_te = pipe.predict(X_c_te)
    if hasattr(pipe, "predict_proba"):
        y_prob_te = pipe.predict_proba(X_c_te)[:, 1]
        auc = roc_auc_score(y_c_te, y_prob_te)
    else:
        auc = 0.5
        
    acc = accuracy_score(y_c_te, y_pred_te)
    prec = precision_score(y_c_te, y_pred_te, zero_division=0)
    rec = recall_score(y_c_te, y_pred_te, zero_division=0)
    f1 = f1_score(y_c_te, y_pred_te, zero_division=0)
    
    model_obj = pipe.named_steps['model']
    if hasattr(model_obj, 'tree_'):
        n_nodes = model_obj.tree_.node_count
        n_leaves = model_obj.get_n_leaves()
        depth = model_obj.get_depth()
    else:
        n_nodes, n_leaves, depth = "-", "-", "-"
        
    clf_benchmark_rows.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1 Score": round(f1, 4),
        "ROC-AUC": round(auc, 4),
        "Nodes": n_nodes,
        "Leaves": n_leaves,
        "Depth": depth
    })

df_clf_bench = pd.DataFrame(clf_benchmark_rows)
print("Customer Churn Benchmark Performance Table (Audited on Holdout Test Set):")
print(df_clf_bench.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 6: Validation-Based Decision Threshold Optimization
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 20 Code: Decision Threshold Optimization on Validation Set
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, confusion_matrix

# Select the pre-pruned balanced decision tree pipeline
tuned_churn_pipe = Pipeline([
    ('prep', churn_preprocessor),
    ('model', DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight='balanced', random_state=42))
])
tuned_churn_pipe.fit(X_c_tr, y_c_tr)

# Predict probabilities on Validation Set
val_probs = tuned_churn_pipe.predict_proba(X_c_val)[:, 1]

# Financial Cost Parameters
cost_fn = 500.0  # Missed churner cost
cost_fp = 25.0   # Unnecessary discount voucher cost

threshold_candidates = np.linspace(0.10, 0.90, 81)
total_costs = []

for thresh in threshold_candidates:
    val_pred = (val_probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_c_val, val_pred).ravel()
    business_cost = (fn * cost_fn) + (fp * cost_fp)
    total_costs.append(business_cost)

# Figure 20.1: Business Cost vs. Decision Threshold Curve
plt.figure(figsize=(9, 5))
plt.plot(threshold_candidates, total_costs, marker='.', label='Total Financial Cost ($)')
plt.xlabel("Classification Decision Threshold")
plt.ylabel("Expected Financial Loss ($)")
plt.title("Figure 20.1: Decision Threshold Cost Optimization on Validation Set")
plt.axvline(threshold_candidates[int(np.argmin(total_costs))], linestyle='--', label=f'Optimal Threshold ({threshold_candidates[int(np.argmin(total_costs))]:.2f})')
plt.legend()
plt.show()

opt_thresh = float(threshold_candidates[int(np.argmin(total_costs))])
print(f"Optimal Decision Threshold: {opt_thresh:.2f}")

# Evaluate Final Audited Performance at Standard (0.50) vs Optimal Threshold on Final Test Set
te_probs = tuned_churn_pipe.predict_proba(X_c_te)[:, 1]

pred_std = (te_probs >= 0.50).astype(int)
pred_opt = (te_probs >= opt_thresh).astype(int)

cm_std = confusion_matrix(y_c_te, pred_std)
cm_opt = confusion_matrix(y_c_te, pred_opt)

cost_std = (cm_std[1, 0] * cost_fn) + (cm_std[0, 1] * cost_fp)
cost_opt = (cm_opt[1, 0] * cost_fn) + (cm_opt[0, 1] * cost_fp)

print("\nFinal Test Set Business Audit:")
print(f"Standard Threshold (0.50): Cost = ${cost_std:,.2f} | Churners Caught (Recall) = {recall_score(y_c_te, pred_std)*100:.1f}%")
print(f"Optimal Threshold ({opt_thresh:.2f}):  Cost = ${cost_opt:,.2f} | Churners Caught (Recall) = {recall_score(y_c_te, pred_opt)*100:.1f}%")
print(f"Net Financial Savings from Threshold Tuning: ${cost_std - cost_opt:,.2f}")
"""))

    return cells
