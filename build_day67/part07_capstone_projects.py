"""
part07_capstone_projects.py
Sections N and O for Week 10 Day 67:
- Section N: Comprehensive Regression Capstone (House-Price Prediction, n=3,000)
- Section O: Comprehensive Classification Capstone (Customer Risk / Churn, n=3,000)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION N MARKDOWN: Comprehensive Regression Capstone
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section N — Comprehensive Regression Capstone: House-Price Prediction

### N.1 Business Framing & Documented Data-Generating Process

In this capstone, we develop an end-to-end regression benchmark comparing 8 distinct models on a realistic residential real estate valuation problem.
The dataset consists of $N = 3,000$ transactions generated from a documented physical relationship:

- `living_area`: Continuous square footage (700 to 4,500 sqft).
- `bedrooms`: Discrete count (1 to 6).
- `bathrooms`: Discrete count (1.0 to 4.5).
- `property_age`: Property age in years (0 to 80).
- `distance_to_center`: Distance to urban center in km (0.5 to 25 km).
- `parking_spaces`: Garage capacity (0 to 3).
- `area_sqm`: Redundant collinear predictor equal to $\text{living\_area} \times 0.0929$.
- `noise_1`, `noise_2`: Pure Gaussian random noise features carrying zero signal.

Target price includes square-root area scaling, distance decay, age depreciation with historic recovery, and non-linear interactions.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Regression Capstone Data Generation & Benchmark
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section N Code: Generating Data and Benchmarking 8 Regression Models
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    BaggingRegressor, RandomForestRegressor, ExtraTreesRegressor,
    AdaBoostRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
)
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

rng = np.random.default_rng(42)
n_houses = 3000

# 1. Generate Predictors
living_area = rng.gamma(shape=6.0, scale=320.0, size=n_houses) + 500.0
bedrooms = np.clip(np.round(living_area / 600.0 + rng.normal(0, 0.5, size=n_houses)), 1, 6).astype(int)
bathrooms = np.clip(np.round(bedrooms * 0.7 + rng.normal(0, 0.3, size=n_houses) * 2) / 2.0, 1.0, 5.0)
property_age = rng.uniform(0, 80, size=n_houses)
distance_to_center = rng.exponential(scale=6.5, size=n_houses) + 0.5
parking_spaces = rng.choice([0, 1, 2, 3], p=[0.2, 0.45, 0.25, 0.10], size=n_houses)

# Redundant and noise features
area_sqm = living_area * 0.092903
noise_1 = rng.normal(0, 1, size=n_houses)
noise_2 = rng.uniform(0, 100, size=n_houses)

# 2. Known Ground Truth Pricing Mechanics
base_val = 140.0 * np.sqrt(living_area) * 22.0
dist_effect = -4200.0 * distance_to_center
age_effect = -1400.0 * property_age + 22.0 * (property_age ** 2) / 3.0
interaction = (living_area > 2200) * (distance_to_center < 5.0) * 45000.0  # Urban luxury premium

price = (base_val + dist_effect + age_effect + interaction +
         bedrooms * 7500.0 + bathrooms * 12000.0 + parking_spaces * 11000.0 +
         rng.normal(0, 20000.0, size=n_houses))
price = np.maximum(price, 60000.0)

df_reg = pd.DataFrame({
    'living_area': living_area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'property_age': property_age,
    'distance_to_center': distance_to_center,
    'parking_spaces': parking_spaces,
    'area_sqm': area_sqm,
    'noise_1': noise_1,
    'noise_2': noise_2,
    'price': price
})

X_cap_r = df_reg.drop(columns=['price'])
y_cap_r = df_reg['price']

# Strict 80/20 train/test split
X_cr_tr, X_cr_te, y_cr_tr, y_cr_te = train_test_split(X_cap_r, y_cap_r, test_size=0.20, random_state=42)

# Benchmark 8 models
reg_models = {
    "1. Dummy Baseline": DummyRegressor(strategy='mean'),
    "2. Decision Tree": DecisionTreeRegressor(max_depth=7, random_state=42),
    "3. Bagging (80 Trees)": BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=7), n_estimators=80, random_state=42, n_jobs=-1),
    "4. Random Forest (100 Trees)": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
    "5. Extra Trees (100 Trees)": ExtraTreesRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
    "6. AdaBoost (100 Trees)": AdaBoostRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    "7. Gradient Boosting (100 Trees)": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42),
    "8. HistGradientBoosting": HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_depth=4, random_state=42)
}

reg_summary = []
fitted_reg = {}

for name, model in reg_models.items():
    t0 = time.time()
    model.fit(X_cr_tr, y_cr_tr)
    fit_time = time.time() - t0
    fitted_reg[name] = model
    
    preds_te = model.predict(X_cr_te)
    reg_summary.append({
        "Model": name,
        "Fit Time (s)": round(fit_time, 3),
        "Test RMSE ($)": round(root_mean_squared_error(y_cr_te, preds_te), 2),
        "Test MAE ($)": round(mean_absolute_error(y_cr_te, preds_te), 2),
        "Test R²": round(r2_score(y_cr_te, preds_te), 4)
    })

print("=== CAPSTONE REGRESSION BENCHMARK RESULTS (n=3,000) ===")
print(pd.DataFrame(reg_summary).to_string(index=False))

# Figure N.1: Residual Plot for Winning Gradient Boosting Model
best_reg = fitted_reg["7. Gradient Boosting (100 Trees)"]
residuals_best = y_cr_te - best_reg.predict(X_cr_te)

plt.figure(figsize=(9, 5))
plt.scatter(best_reg.predict(X_cr_te), residuals_best, alpha=0.5, edgecolors='black')
plt.axhline(0, linestyle='--')
plt.xlabel("Predicted Price ($)")
plt.ylabel("Residual (Actual - Predicted, $)")
plt.title("Figure N.1: Residual Plot for Gradient Boosting Regressor")
plt.show()
"""))

    # -------------------------------------------------------------------------
    # SECTION O MARKDOWN: Comprehensive Classification Capstone
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section O — Comprehensive Classification Capstone: Customer Churn / Risk

### O.1 Problem Framing & Cost Matrix

In this classification capstone, we evaluate ensemble architectures for subscription customer churn ($N = 3,000$ accounts, imbalanced with ~18% positive churn).
Features include account tenure, billing amount, support tickets, and random noise.

Financial Cost Matrix:
- **False Negative (FN)**: A churner is missed; customer cancels service. Lost Customer Lifetime Value = **\$500**.
- **False Positive (FP)**: A retained customer is flagged as churning; company sends an unnecessary discount voucher. Cost = **\$25**.
Because FN is $20\times$ more expensive than FP, we tune the operational decision threshold on validation data.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Classification Capstone Data Generation & Benchmark
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section O Code: Generating Churn Data and Benchmarking 9 Classification Models
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier,
    AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

rng = np.random.default_rng(42)
n_cust = 3000

tenure = rng.integers(1, 73, size=n_cust)
monthly_charges = rng.uniform(25.0, 120.0, size=n_cust)
total_charges = tenure * monthly_charges + rng.normal(0, 30, size=n_cust)
support_tickets = rng.poisson(lam=1.4, size=n_cust)
noise_c1 = rng.normal(0, 1, size=n_cust)
noise_c2 = rng.uniform(0, 50, size=n_cust)

# Log-odds of Churn
log_odds = (
    -2.0
    - 0.045 * tenure
    + 0.016 * monthly_charges
    + 0.50 * support_tickets
    + (support_tickets >= 4) * (monthly_charges > 80.0) * 0.90
)
churn_probs = 1.0 / (1.0 + np.exp(-log_odds))
churn = rng.binomial(1, churn_probs)

df_clf = pd.DataFrame({
    'tenure': tenure,
    'monthly_charges': monthly_charges,
    'total_charges': total_charges,
    'support_tickets': support_tickets,
    'noise_c1': noise_c1,
    'noise_c2': noise_c2,
    'churn': churn
})

X_cap_c = df_clf.drop(columns=['churn'])
y_cap_c = df_clf['churn']

# Strict 3-way split: 60% Train, 20% Validation (for threshold tuning), 20% Test (Final Audit)
X_cc_tr, X_cc_temp, y_cc_tr, y_cc_temp = train_test_split(X_cap_c, y_cap_c, test_size=0.40, stratify=y_cap_c, random_state=42)
X_cc_val, X_cc_te, y_cc_val, y_cc_te = train_test_split(X_cc_temp, y_cc_temp, test_size=0.50, stratify=y_cc_temp, random_state=42)

clf_models = {
    "1. Dummy Baseline": DummyClassifier(strategy='stratified', random_state=42),
    "2. Logistic Regression (Balanced)": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "3. Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42),
    "4. Bagging (80 Trees)": BaggingClassifier(n_estimators=80, random_state=42, n_jobs=-1),
    "5. Random Forest (100 Trees)": RandomForestClassifier(n_estimators=100, max_depth=8, class_weight='balanced', random_state=42, n_jobs=-1),
    "6. Extra Trees (100 Trees)": ExtraTreesClassifier(n_estimators=100, max_depth=8, class_weight='balanced', random_state=42, n_jobs=-1),
    "7. AdaBoost (100 Trees)": AdaBoostClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    "8. Gradient Boosting (100 Trees)": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42),
    "9. HistGradientBoosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=4, random_state=42)
}

clf_summary = []
fitted_clf = {}

for name, model in clf_models.items():
    t0 = time.time()
    model.fit(X_cc_tr, y_cc_tr)
    fit_time = time.time() - t0
    fitted_clf[name] = model
    
    preds_te = model.predict(X_cc_te)
    probs_te = model.predict_proba(X_cc_te)[:, 1] if hasattr(model, "predict_proba") else None
    auc = roc_auc_score(y_cc_te, probs_te) if probs_te is not None else 0.5
    
    clf_summary.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_cc_te, preds_te), 4),
        "Precision": round(precision_score(y_cc_te, preds_te, zero_division=0), 4),
        "Recall": round(recall_score(y_cc_te, preds_te, zero_division=0), 4),
        "F1 Score": round(f1_score(y_cc_te, preds_te, zero_division=0), 4),
        "ROC-AUC": round(auc, 4)
    })

print("=== CAPSTONE CLASSIFICATION BENCHMARK RESULTS (Test Set) ===")
print(pd.DataFrame(clf_summary).to_string(index=False))

# Figure O.1: Financial Cost Curve vs. Decision Threshold on Validation Set
best_clf = fitted_clf["8. Gradient Boosting (100 Trees)"]
val_probs = best_clf.predict_proba(X_cc_val)[:, 1]

thresholds = np.linspace(0.05, 0.90, 86)
costs = []
cost_fn, cost_fp = 500.0, 25.0

for t in thresholds:
    pred = (val_probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_cc_val, pred).ravel()
    costs.append(fn * cost_fn + fp * cost_fp)

opt_idx = np.argmin(costs)
opt_thresh = thresholds[opt_idx]

plt.figure(figsize=(9, 5))
plt.plot(thresholds, costs, marker='.', label='Validation Financial Loss ($)')
plt.axvline(opt_thresh, linestyle='--', label=f'Optimal Threshold = {opt_thresh:.2f}')
plt.xlabel("Decision Threshold")
plt.ylabel("Total Expected Loss ($)")
plt.title("Figure O.1: Cost-Curve Decision Threshold Optimization on Validation Set")
plt.legend()
plt.show()

# Final Business Audit on Sequestered Test Set
te_probs = best_clf.predict_proba(X_cc_te)[:, 1]
std_preds = (te_probs >= 0.50).astype(int)
opt_preds = (te_probs >= opt_thresh).astype(int)

cm_std = confusion_matrix(y_cc_te, std_preds).ravel()
cm_opt = confusion_matrix(y_cc_te, opt_preds).ravel()

cost_std = cm_std[2] * cost_fn + cm_std[1] * cost_fp
cost_opt = cm_opt[2] * cost_fn + cm_opt[1] * cost_fp

print(f"Standard Threshold (0.50) Test Cost: ${cost_std:,.2f} | Churn Recall = {recall_score(y_cc_te, std_preds)*100:.1f}%")
print(f"Optimal Threshold ({opt_thresh:.2f}) Test Cost:  ${cost_opt:,.2f} | Churn Recall = {recall_score(y_cc_te, opt_preds)*100:.1f}%")
print(f"Net Business Savings:                ${cost_std - cost_opt:,.2f}")
"""))

    return cells
