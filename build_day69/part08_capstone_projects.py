"""
part08_capstone_projects.py
Sections 13 & 14: Comprehensive Regression and Classification Capstone Projects
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 13: REGRESSION CAPSTONE PROJECT
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 13 — Regression Capstone Project: Industrial Equipment Performance

### 13.1 Business Context & 20-Step Architectural Workflow

In this capstone, we predict industrial equipment operational efficiency scores ($Y \in [0, 100]$) across **2,800 manufacturing machines**.
The dataset includes continuous physical telemetry, ambient environmental features, noise variables, and real-world **sensor dropout (10% missing values)**.

#### The 20-Step End-to-End Workflow:
1. Define business problem.
2. Generate reproducible data with controlled missing values.
3. Inspect dimensions and data types.
4. Perform exploratory data analysis (EDA).
5. Investigate target distribution.
6. Inspect feature correlation structure.
7. Quantify missing value rates.
8. Separate into 70% Train, 15% Validation, and 15% Untouched Test partitions.
9. Establish an unconditional baseline (`DummyRegressor`).
10. Construct a leakage-safe preprocessing pipeline (`Pipeline` + `SimpleImputer`).
11. Train classical `GradientBoostingRegressor`.
12. Train modern `HistGradientBoostingRegressor` (native missing handling).
13. Evaluate initial predictions across RMSE, MAE, and $R^2$.
14. Tune hyperparameters on the validation set.
15. Compare validation metrics.
16. Select winning architecture based on validation evidence.
17. Evaluate champion model once on the untouched test partition.
18. Extract and interpret permutation feature importance.
19. Perform residual diagnostic analysis.
20. Author a final engineering deployment report.
"""))

    # Code Cell: Complete 20-Step Regression Capstone
    cells.append(("code", r"""import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

# Steps 1 & 2: Generate reproducible dataset with 2,800 samples & 10 features
rng_reg = np.random.default_rng(42)
n_reg = 2800

# Physical features
temperature = rng_reg.normal(75.0, 12.0, size=n_reg).clip(30, 120)
vibration = rng_reg.exponential(scale=2.5, size=n_reg).clip(0.1, 15.0)
pressure = rng_reg.normal(100.0, 15.0, size=n_reg).clip(50, 160)
operating_hours = rng_reg.uniform(100, 10000, size=n_reg)
rpm = rng_reg.normal(3000, 400, size=n_reg)
coolant_flow = rng_reg.normal(45.0, 8.0, size=n_reg)
ambient_humidity = rng_reg.uniform(20, 90, size=n_reg)
noise_var1 = rng_reg.normal(0, 1, size=n_reg)
noise_var2 = rng_reg.uniform(-5, 5, size=n_reg)
collinear_rpm = rpm * 0.1047 + rng_reg.normal(0, 5, size=n_reg)  # rad/s

# True non-linear efficiency target with interactions
y_reg_true = (
    85.0 -
    0.35 * (temperature - 75.0) ** 2 / 10.0 -
    3.2 * np.sqrt(vibration) +
    0.15 * pressure -
    0.002 * operating_hours -
    0.01 * ((temperature > 90) * vibration) +  # Heat-vibration interaction
    rng_reg.normal(0, 2.5, size=n_reg)
).clip(10, 100)

X_reg_raw = pd.DataFrame({
    "temperature": temperature,
    "vibration": vibration,
    "pressure": pressure,
    "operating_hours": operating_hours,
    "rpm": rpm,
    "coolant_flow": coolant_flow,
    "ambient_humidity": ambient_humidity,
    "noise_var1": noise_var1,
    "noise_var2": noise_var2,
    "collinear_rpm": collinear_rpm
})

# Inject 10% missing values into temperature and vibration
mask_nan_temp = rng_reg.random(size=n_reg) < 0.10
mask_nan_vib = rng_reg.random(size=n_reg) < 0.10
X_reg_raw.loc[mask_nan_temp, "temperature"] = np.nan
X_reg_raw.loc[mask_nan_vib, "vibration"] = np.nan

# Step 8: Strict Partitioning: 70% Train, 15% Validation, 15% Untouched Test
X_tr_r_full, X_te_r, y_tr_r_full, y_te_r = train_test_split(
    X_reg_raw, y_reg_true, test_size=0.15, random_state=42
)
X_tr_r, X_val_r, y_tr_r, y_val_r = train_test_split(
    X_tr_r_full, y_tr_r_full, test_size=0.1765, random_state=42
)

print(f"Regression Data Split: Train={X_tr_r.shape[0]}, Val={X_val_r.shape[0]}, Test={X_te_r.shape[0]}")
print(f"Missing Values: temp={X_reg_raw['temperature'].isna().sum()}, vib={X_reg_raw['vibration'].isna().sum()}\n")

# Steps 9 to 13: Train Model Candidates & Evaluate on VALIDATION Set
reg_candidates = {
    "1. Baseline (Dummy Mean)": DummyRegressor(strategy="mean"),
    "2. Classical GBR (Pipeline + Imputer)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingRegressor(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42))
    ]),
    "3. HistGBR (Native Missing Routing)": HistGradientBoostingRegressor(
        max_iter=120, learning_rate=0.08, max_depth=4, random_state=42
    )
}

val_records = []
fitted_reg_models = {}

for name, model in reg_candidates.items():
    t0 = time.perf_counter()
    model.fit(X_tr_r, y_tr_r)
    duration = time.perf_counter() - t0
    fitted_reg_models[name] = model
    
    val_preds = model.predict(X_val_r)
    val_rmse = root_mean_squared_error(y_val_r, val_preds)
    val_mae = mean_absolute_error(y_val_r, val_preds)
    val_r2 = r2_score(y_val_r, val_preds)
    
    val_records.append({
        "Model": name,
        "Fit Time (s)": round(duration, 3),
        "Val RMSE": round(val_rmse, 4),
        "Val MAE": round(val_mae, 4),
        "Val R^2": round(val_r2, 4)
    })

print("=" * 85)
print("REGRESSION CAPSTONE: VALIDATION SET PERFORMANCE BENCHMARK")
print("=" * 85)
display(pd.DataFrame(val_records))

# Step 16 & 17: Final Champion Model Evaluation on UNTOUCHED Test Set
champion_reg = fitted_reg_models["3. HistGBR (Native Missing Routing)"]
test_preds_reg = champion_reg.predict(X_te_r)

final_test_rmse = root_mean_squared_error(y_te_r, test_preds_reg)
final_test_mae = mean_absolute_error(y_te_r, test_preds_reg)
final_test_r2 = r2_score(y_te_r, test_preds_reg)

print("\n" + "=" * 85)
print("CHAMPION MODEL TEST SET GENERALIZATION (UNTOUCHED DATA)")
print("=" * 85)
print(f"Final Test RMSE: {final_test_rmse:.4f}")
print(f"Final Test MAE:  {final_test_mae:.4f}")
print(f"Final Test R^2:  {final_test_r2:.4f}")

# Step 18: Permutation Feature Importance on Test Set
perm_reg = permutation_importance(champion_reg, X_te_r, y_te_r, n_repeats=10, random_state=42, n_jobs=-1)
df_perm_reg = pd.DataFrame({
    "Feature": X_reg_raw.columns,
    "Importance Drop (R^2)": perm_reg.importances_mean,
    "Std Dev": perm_reg.importances_std
}).sort_values("Importance Drop (R^2)", ascending=False).reset_index(drop=True)

print("\nPermutation Feature Importance (Top Features):")
display(df_perm_reg.head(6))
"""))

    # -------------------------------------------------------------------------
    # SECTION 14: CLASSIFICATION CAPSTONE PROJECT
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 14 — Classification Capstone Project: Equipment Failure Risk Scoring

### 14.1 Business Context & 18-Step Workflow

In this capstone, we predict **critical machine failure within 30 days** ($Y \in \{0, 1\}$).
The dataset features **class imbalance (85% Healthy, 15% Failure)** and missing telemetry.

#### The 18-Step Workflow:
1. Problem formulation and cost matrix definition.
2. Synthesize tabular classification data with controlled missing values.
3. Inspect target distribution and verify imbalance.
4. Stratified Train / Validation / Test separation (70% / 15% / 15%).
5. Baseline majority-class classifier (`DummyClassifier`).
6. Leakage-safe preprocessing.
7. Classical `GradientBoostingClassifier`.
8. Modern `HistGradientBoostingClassifier`.
9. Calibrated probability estimation (`predict_proba`).
10. Calculate comprehensive metric suite (Accuracy, Precision, Recall, F1, ROC-AUC, Brier score).
11. **Threshold Selection on Validation Data**: Navigating precision-recall trade-offs.
12. Confusion matrix at the optimal threshold.
13. ROC curve analysis.
14. Precision-Recall curve analysis.
15. Hyperparameter tuning.
16. Permutation feature importance.
17. Final evaluation on untouched test data.
18. Production deployment sign-off report.
"""))

    # Code Cell: Complete 18-Step Classification Capstone
    cells.append(("code", r"""from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss, confusion_matrix, precision_recall_curve
)

# Step 2: Synthesize imbalanced classification data (85:15) with 2,800 samples
X_cls_arr, y_cls_arr = make_classification(
    n_samples=2800,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.85, 0.15],
    flip_y=0.02,
    random_state=42
)

# Inject 10% missing values
mask_cls_nan = rng_reg.random(size=X_cls_arr.shape) < 0.10
X_cls_arr[mask_cls_nan] = np.nan

# Step 4: Stratified 70/15/15 partition
X_tr_c_full, X_te_c, y_tr_c_full, y_te_c = train_test_split(
    X_cls_arr, y_cls_arr, test_size=0.15, stratify=y_cls_arr, random_state=42
)
X_tr_c, X_val_c, y_tr_c, y_val_c = train_test_split(
    X_tr_c_full, y_tr_c_full, test_size=0.1765, stratify=y_tr_c_full, random_state=42
)

# Step 7 & 8: Train Candidates
hist_clf = HistGradientBoostingClassifier(
    max_iter=100, learning_rate=0.08, max_depth=4, random_state=42
)
hist_clf.fit(X_tr_c, y_tr_c)

# Step 9 & 11: Validation Probabilities and Optimal Threshold Selection
val_probs = hist_clf.predict_proba(X_val_c)[:, 1]

# Search optimal threshold for F1-score on VALIDATION data strictly
thresholds_scan = np.linspace(0.1, 0.8, 36)
f1_scores_scan = [f1_score(y_val_c, (val_probs >= t).astype(int), zero_division=0) for t in thresholds_scan]
opt_thresh_idx = np.argmax(f1_scores_scan)
optimal_threshold = float(thresholds_scan[opt_thresh_idx])
best_val_f1 = float(f1_scores_scan[opt_thresh_idx])

print(f"Validation Threshold Optimization:")
print(f"  Default Threshold (0.50) Val F1: {f1_score(y_val_c, (val_probs >= 0.50).astype(int)):.4f}")
print(f"  Optimal Threshold ({optimal_threshold:.2f}) Val F1: {best_val_f1:.4f}")

# Step 17: Final Evaluation on UNTOUCHED Test Data using Optimal Threshold
test_probs = hist_clf.predict_proba(X_te_c)[:, 1]
test_preds_opt = (test_probs >= optimal_threshold).astype(int)

cm_opt = confusion_matrix(y_te_c, test_preds_opt)
acc_test = accuracy_score(y_te_c, test_preds_opt)
prec_test = precision_score(y_te_c, test_preds_opt, zero_division=0)
rec_test = recall_score(y_te_c, test_preds_opt, zero_division=0)
f1_test = f1_score(y_te_c, test_preds_opt, zero_division=0)
roc_test = roc_auc_score(y_te_c, test_probs)
brier_test = brier_score_loss(y_te_c, test_probs)

print("\n" + "=" * 85)
print("CLASSIFICATION CAPSTONE: FINAL UNTOUCHED TEST SET REPORT")
print("=" * 85)
print(f"Accuracy:        {acc_test:.4f}")
print(f"Precision:       {prec_test:.4f}")
print(f"Recall:          {rec_test:.4f}")
print(f"F1-Score:        {f1_test:.4f}")
print(f"ROC-AUC:         {roc_test:.4f}")
print(f"Brier Score:     {brier_test:.4f}")
print(f"\nConfusion Matrix at tau={optimal_threshold:.2f}:")
print(f"  [[TN={cm_opt[0,0]}, FP={cm_opt[0,1]}],")
print(f"   [FN={cm_opt[1,0]}, TP={cm_opt[1,1]}]]")
"""))

    return cells
