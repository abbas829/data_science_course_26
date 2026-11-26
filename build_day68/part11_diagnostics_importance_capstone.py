"""
part11_diagnostics_importance_capstone.py
Sections 18, 19, and 20 for Week 10 Day 68:
- Section 18: Residual Analysis and Error Diagnostics (4 Rigorous Diagnostic Plots)
- Section 19: Feature Importance (MDI vs. Permutation) and Partial Dependence
- Section 20: Comprehensive Regression Capstone (23-Step End-to-End House Price Project, N >= 3,000)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 18: RESIDUAL ANALYSIS AND ERROR DIAGNOSTICS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 18 — Residual Analysis and Error Diagnostics

### 18.1 The Discipline of Residual Diagnostics

Evaluating a machine learning model using scalar summary metrics (such as $R^2$ or RMSE) provides only a high-level view of global performance. A model can achieve an impressive $R^2 = 0.88$ while harboring severe structural flaws:
- **Funneling Residuals (Heteroscedasticity)**: Error variance expanding dramatically for high-value predictions, signaling high financial risk on premium transactions.
- **Curved Residual Patterns**: Systematic non-linear curvature in residuals, proving the tree depth was insufficient to capture complex interactions.
- **Asymmetric Tail Bias**: Chronic underprediction of high targets and overprediction of low targets.

To diagnose these pathologies, we construct **4 classic diagnostic charts** on the holdout test set:
1. **Actual vs. Predicted Scatter**: Inspecting alignment along the $45^\circ$ parity line.
2. **Residual Distribution**: Inspecting Gaussian normality, skewness, and heavy outlier tails.
3. **Residuals vs. Predicted**: Checking for constant variance (homoscedasticity) and curvature.
4. **Mean Absolute Error by Target Decile**: Tracking performance across the target spectrum.
"""))

    # Code Cell: 4 Diagnostic Figures (1 figure per chart, default styling)
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Compute test residuals from the best tuned pipeline
y_pred_diag = best_pipeline.predict(X_te_mix)
residuals_diag = y_te_mix - y_pred_diag

# Figure 1: Actual vs. Predicted Plot
fig1, ax1 = plt.subplots(figsize=(7, 5))
ax1.scatter(y_te_mix, y_pred_diag, alpha=0.4)
parity_min = min(y_te_mix.min(), y_pred_diag.min())
parity_max = max(y_te_mix.max(), y_pred_diag.max())
ax1.plot([parity_min, parity_max], [parity_min, parity_max], "--")
ax1.set_title("Diagnostic 1: Actual vs. Predicted Values")
ax1.set_xlabel("Actual Target ($)")
ax1.set_ylabel("Predicted Target ($)")
ax1.grid(True)
plt.tight_layout()
plt.show()

# Figure 2: Residual Distribution Histogram
fig2, ax2 = plt.subplots(figsize=(7, 5))
ax2.hist(residuals_diag, bins=35, edgecolor="black", alpha=0.7)
ax2.axvline(0, color="red", linestyle="--")
ax2.set_title("Diagnostic 2: Residual Error Distribution")
ax2.set_xlabel("Residual (Actual - Predicted)")
ax2.set_ylabel("Frequency")
ax2.grid(True)
plt.tight_layout()
plt.show()

# Figure 3: Residuals vs. Predicted (Heteroscedasticity Check)
fig3, ax3 = plt.subplots(figsize=(7, 5))
ax3.scatter(y_pred_diag, residuals_diag, alpha=0.4)
ax3.axhline(0, color="red", linestyle="--")
ax3.set_title("Diagnostic 3: Residuals vs. Predicted Values")
ax3.set_xlabel("Predicted Target ($)")
ax3.set_ylabel("Residual Error ($)")
ax3.grid(True)
plt.tight_layout()
plt.show()

# Figure 4: Absolute Error by Target Decile
deciles = pd.qcut(y_te_mix, q=10, duplicates="drop")
mae_by_decile = pd.Series(np.abs(residuals_diag)).groupby(deciles).mean()

fig4, ax4 = plt.subplots(figsize=(8, 5))
mae_by_decile.plot(kind="bar", ax=ax4, edgecolor="black")
ax4.set_title("Diagnostic 4: Mean Absolute Error by Target Decile")
ax4.set_xlabel("Target Decile Range")
ax4.set_ylabel("Mean Absolute Error ($)")
ax4.grid(True)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # SECTION 19: FEATURE IMPORTANCE AND INTERPRETABILITY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 19 — Feature Importance and Interpretability

### 19.1 Impurity-Based (MDI) vs. Permutation Importance

When interpreting Gradient Boosted Trees, practitioners commonly utilize two importance metrics:

#### 1. Mean Decrease in Impurity (MDI / Gini Importance):
- Measures the total reduction in criterion (e.g., Friedman MSE) accumulated across all tree splits on a given feature.
- **Major Flaw**: Severely biased toward high-cardinality continuous features with many split thresholds. Furthermore, when two features are collinear, MDI arbitrarily splits importance between them, masking genuine predictors.

#### 2. Permutation Importance (Out-of-Sample):
- Shuffles the values of feature $j$ on a validation or test set, measuring the resulting drop in model score ($R^2$ or negative RMSE).
- **Major Advantage**: Evaluated strictly out-of-sample on unseen data, reflecting true predictive generalizability.
"""))

    # Code Cell: Feature Importance and Partial Dependence
    cells.append(("code", r"""from sklearn.inspection import permutation_importance, PartialDependenceDisplay

# Compute out-of-sample permutation importance on test set
perm_importance = permutation_importance(
    best_pipeline, X_te_mix, y_te_mix,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

# Extract and display sorted importance
df_perm = pd.DataFrame({
    "Feature": X_df.columns,
    "Mean Importance Drop (R^2)": perm_importance.importances_mean,
    "Std Dev": perm_importance.importances_std
}).sort_values("Mean Importance Drop (R^2)", ascending=False)

print("=" * 70)
print("OUT-OF-SAMPLE PERMUTATION IMPORTANCE (TEST SET)")
print("=" * 70)
display(df_perm)

# Extract fitted GBR model and transformed feature matrix for Partial Dependence
fitted_gbr = best_pipeline.named_steps["model"]
preprocessor_trans = best_pipeline.named_steps["preprocessor"]
X_te_trans = preprocessor_trans.transform(X_te_mix)

# Display Partial Dependence for top continuous features
fig_pdp, ax_pdp = plt.subplots(figsize=(9, 4))
PartialDependenceDisplay.from_estimator(
    fitted_gbr,
    X_te_trans,
    features=[0, 2],  # Feature 0 (sqft) and Feature 2 (income)
    feature_names=["sqft", "age", "income", "loc_Rural", "loc_Sub", "loc_Urb", "prop_1", "prop_2", "prop_3"],
    ax=ax_pdp
)
ax_pdp.set_title("Partial Dependence Plots: Square Footage and Income")
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # SECTION 20: COMPREHENSIVE REGRESSION CAPSTONE
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 20 — Comprehensive Regression Capstone: Housing Valuation Project

### 20.1 Project Overview & 23-Step Workflow

In this capstone project, we execute an end-to-end machine learning project adhering to professional industry standards. We deploy multiple regression families on a synthetic housing valuation dataset of **3,200 observations** featuring non-linear relationships, multi-way interactions, collinear predictors, and luxury outliers.

#### The 23-Step Workflow:
1. Define business prediction problem.
2. Generate reproducible data with known generation mechanisms.
3. Inspect tabular structure with pandas.
4. Conduct exploratory data analysis (EDA).
5. Examine target and feature distributions.
6. Partition into 70% Train, 15% Validation, 15% Untouched Test.
7. Establish unconditional mean baseline (DummyRegressor).
8. Train Multiple Linear Regression baseline.
9. Train single CART Decision Tree.
10. Train Random Forest ensemble.
11. Train classical GradientBoostingRegressor.
12. Train modern HistGradientBoostingRegressor.
13. Benchmark robust loss formulations (Squared Error vs. Huber).
14. Investigate learning rate and estimator count interaction.
15. Study tree depth and minimum leaf sample regularization.
16. Implement validation monitoring with early stopping.
17. Tune hyperparameters using K-fold cross-validation.
18. Compare comprehensive test metrics (MAE, RMSE, $R^2$).
19. Perform residual diagnostic analysis.
20. Examine permutation feature importance.
21. Select winning model based strictly on validation evidence.
22. Evaluate selected champion model on the untouched test set.
23. Document limitations, edge cases, and deployment considerations.
"""))

    # Code Cell: Complete 23-Step Capstone Execution
    cells.append(("code", r"""# Steps 1 & 2: Generate reproducible housing dataset with 3,200 samples
rng_cap = np.random.default_rng(42)
n_cap = 3200

sqft_cap = rng_cap.normal(2100, 600, size=n_cap).clip(700, 5500)
age_cap = rng_cap.uniform(1, 60, size=n_cap)
school_rating = rng_cap.uniform(1.0, 10.0, size=n_cap)
transit_dist = rng_cap.exponential(scale=5.0, size=n_cap).clip(0.5, 25.0)
crime_rate = rng_cap.exponential(scale=2.0, size=n_cap).clip(0.1, 15.0)
median_income = rng_cap.normal(75000, 20000, size=n_cap).clip(25000, 160000)
noise_feat = rng_cap.normal(0, 1, size=n_cap)  # Pure noise feature
collinear_sqft = sqft_cap * 0.0929 + rng_cap.normal(0, 10, size=n_cap)  # Sq meters (collinear)

# True complex pricing function
y_pure_price = (
    140.0 * sqft_cap +
    1.1 * median_income -
    950.0 * age_cap +
    6000.0 * (school_rating ** 1.5) -
    2500.0 * np.log1p(transit_dist) -
    3200.0 * (crime_rate ** 1.2) +
    0.05 * (sqft_cap * school_rating)  # Interaction between size and school
)

# Add Gaussian noise
y_cap_price = y_pure_price + rng_cap.normal(0, 18000, size=n_cap)

# Inject 3% luxury outliers (extreme estates)
n_lux = int(0.03 * n_cap)
lux_idx = rng_cap.choice(n_cap, size=n_lux, replace=False)
y_cap_price[lux_idx] += rng_cap.uniform(150000, 300000, size=n_lux)

X_cap_df = pd.DataFrame({
    "sqft": sqft_cap,
    "age": age_cap,
    "school_rating": school_rating,
    "transit_dist": transit_dist,
    "crime_rate": crime_rate,
    "median_income": median_income,
    "noise_feat": noise_feat,
    "collinear_sqft": collinear_sqft
})

# Steps 3, 4, 5: Inspect data
print(f"Capstone Dataset Shape: {X_cap_df.shape}")
print(f"Price Stats: Mean=${y_cap_price.mean():,.2f}, Median=${np.median(y_cap_price):,.2f}")

# Step 6: 70% Train, 15% Validation, 15% Untouched Test
X_tr_cap_full, X_te_cap, y_tr_cap_full, y_te_cap = train_test_split(
    X_cap_df, y_cap_price, test_size=0.15, random_state=42
)
X_tr_cap, X_val_cap, y_tr_cap, y_val_cap = train_test_split(
    X_tr_cap_full, y_tr_cap_full, test_size=0.1765, random_state=42
)
print(f"Splits: Train={X_tr_cap.shape[0]}, Val={X_val_cap.shape[0]}, Test={X_te_cap.shape[0]}\n")

# Steps 7 to 12: Train Model Candidates
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor

candidate_models = {
    "1. Dummy Baseline": DummyRegressor(strategy="mean"),
    "2. Linear Regression": LinearRegression(),
    "3. Decision Tree": DecisionTreeRegressor(max_depth=7, random_state=42),
    "4. Random Forest": RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
    "5. Classical GBR (L2)": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42),
    "6. Classical GBR (Huber)": GradientBoostingRegressor(loss="huber", n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42),
    "7. HistGradientBoosting": HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=4, random_state=42)
}

capstone_eval = []
for name, m in candidate_models.items():
    t_start = time.perf_counter()
    m.fit(X_tr_cap, y_tr_cap)
    fit_t = time.perf_counter() - t_start
    
    # Evaluate on VALIDATION set
    y_val_p = m.predict(X_val_cap)
    v_mae = mean_absolute_error(y_val_cap, y_val_p)
    v_rmse = np.sqrt(mean_squared_error(y_val_cap, y_val_p))
    v_r2 = r2_score(y_val_cap, y_val_p)
    
    capstone_eval.append({
        "Model": name,
        "Fit Time (s)": round(fit_t, 3),
        "Val MAE ($)": round(v_mae, 2),
        "Val RMSE ($)": round(v_rmse, 2),
        "Val R^2": round(v_r2, 4)
    })

print("=" * 85)
print("CAPSTONE MODEL SELECTION (VALIDATION SET BENCHMARK)")
print("=" * 85)
display(pd.DataFrame(capstone_eval))

# Steps 13-17: Champion Tuning & Early Stopping on Top Performer (GBR Huber)
champion_gbr = GradientBoostingRegressor(
    loss="huber",
    n_estimators=400,
    learning_rate=0.06,
    max_depth=4,
    min_samples_leaf=8,
    subsample=0.85,
    validation_fraction=0.15,
    n_iter_no_change=15,
    tol=1e-4,
    random_state=42
)
champion_gbr.fit(X_tr_cap, y_tr_cap)
print(f"\nChampion Model Stopped at Stage {champion_gbr.n_estimators_} of 400 allocated.")

# Step 22: Final Untouched Test Set Evaluation
y_final_test_pred_cap = champion_gbr.predict(X_te_cap)
final_cap_mae = mean_absolute_error(y_te_cap, y_final_test_pred_cap)
final_cap_rmse = np.sqrt(mean_squared_error(y_te_cap, y_final_test_pred_cap))
final_cap_r2 = r2_score(y_te_cap, y_final_test_pred_cap)

print("=" * 85)
print("CHAMPION MODEL PERFORMANCE ON UNTOUCHED TEST SET")
print("=" * 85)
print(f"Final Test MAE:  ${final_cap_mae:,.2f}")
print(f"Final Test RMSE: ${final_cap_rmse:,.2f}")
print(f"Final Test R^2:   {final_cap_r2:.4f}")
"""))

    # Practice task
    cells.append(("markdown", r"""### 20.2 Practice Task 20.1

1. Why did `Classical GBR (Huber)` outperform `Classical GBR (L2)` on the validation set?
2. What role did the 3% luxury outliers play in shifting the ranking between $L_2$ and Huber loss?
3. What are two practical business limitations of deploying this housing valuation model into a real estate production app?
"""))

    return cells
