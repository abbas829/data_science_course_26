"""part09_advanced_practical_experiments.py
Week 11 Day 72 - Part 09:
Section 10: Five Advanced Practical Experiments:
Experiment 1: Linear vs Polynomial vs Spline Non-Linear Features
Experiment 2: High-Cardinality Categorical Encoding (One-Hot vs Frequency vs Smoothed Target)
Experiment 3: Pruning Noisy & Redundant Predictors
Experiment 4: PCA Compression vs Feature Selection
Experiment 5: End-to-End Feature Engineering Impact on House Prices
Code Cell 10: Execution of the 5 Advanced Experiments
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 10 Overview
    md_sec10 = r"""# Section 10 — Five Advanced Practical Experiments

To develop rigorous engineering intuition, we conduct five focused empirical experiments designed to answer specific architectural questions in real-world tabular modeling:

1. **Experiment 1:** Can non-linear basis expansions (Polynomials vs B-Splines) allow linear models to capture complex curves without catastrophic boundary overfitting?
2. **Experiment 2:** How do One-Hot, Frequency, and Cross-Fitted Target Encoding scale in memory, matrix width, and ROC-AUC as categorical cardinality increases?
3. **Experiment 3:** Does pruning noisy and redundant features via L1 regularization and Mutual Information improve tree and linear model generalization?
4. **Experiment 4:** When does unsupervised dimensionality reduction (PCA) outperform supervised feature selection, and when does it discard critical weak signals?
5. **Experiment 5:** What is the cumulative end-to-end impact of domain-driven feature engineering on the synthetic Real Estate valuation problem?
"""
    cells.append(("markdown", md_sec10))

    # Code Cell 10: Execution of the 5 Advanced Experiments
    code_exp = """# Code Cell 10: Execution of the 5 Advanced Experiments
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, SplineTransformer, OneHotEncoder, TargetEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.metrics import root_mean_squared_error, r2_score

print("=" * 85)
print("EXECUTING FIVE ADVANCED FEATURE ENGINEERING PRACTICAL EXPERIMENTS")
print("=" * 85)

# =============================================================================
# EXPERIMENT 1: LINEAR VS POLYNOMIAL VS SPLINE BASES
# =============================================================================
# Target: Non-linear damped wave y = exp(-0.15*x) * cos(x) + noise
np.random.seed(GLOBAL_SEED)
x_exp1 = np.sort(np.random.uniform(0, 15, 250))
y_exp1 = np.exp(-0.15 * x_exp1) * np.cos(x_exp1) + np.random.normal(0, 0.1, 250)
X_exp1 = x_exp1.reshape(-1, 1)
cv_exp = KFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)

exp1_pipes = {
    'Linear Raw': Pipeline([('scaler', StandardScaler()), ('m', Ridge())]),
    'Poly Deg 3': Pipeline([('poly', PolynomialFeatures(3)), ('scaler', StandardScaler()), ('m', Ridge())]),
    'B-Spline (n_knots=8)': Pipeline([('spline', SplineTransformer(n_knots=8, degree=3)), ('m', Ridge(alpha=0.1))])
}

exp1_scores = {}
for name, p in exp1_pipes.items():
    exp1_scores[name] = np.mean(cross_val_score(p, X_exp1, y_exp1, cv=cv_exp, scoring='r2'))

print("EXPERIMENT 1: Non-Linear Basis Expansion Comparison (Mean CV R^2)")
for k, v in exp1_scores.items():
    print(f"  {k:22s}: R^2 = {v:.4f}")
print("-" * 85)

# =============================================================================
# EXPERIMENT 2: HIGH-CARDINALITY CATEGORICAL ENCODING COMPARISON
# =============================================================================
# Evaluated on Customer Churn territory column (45 categories)
exp2_df = df_churn[['cust_age', 'tenure_months', 'contract_type', 'territory']].copy()
y_exp2 = df_churn['churn'].values
cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)

exp2_pipes = {
    'One-Hot Encoding': Pipeline([
        ('prep', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['contract_type', 'territory'])], remainder='passthrough')),
        ('m', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
    ]),
    'Cross-Fit Target Encoding': Pipeline([
        ('prep', ColumnTransformer([
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['contract_type']),
            ('te', TargetEncoder(smooth='auto', cv=5, random_state=GLOBAL_SEED), ['territory'])
        ], remainder='passthrough')),
        ('m', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
    ])
}

exp2_results = {}
for name, p in exp2_pipes.items():
    auc = np.mean(cross_val_score(p, exp2_df, y_exp2, cv=cv_strat, scoring='roc_auc'))
    p.named_steps['prep'].fit(exp2_df, y_exp2)
    w = p.named_steps['prep'].transform(exp2_df).shape[1]
    exp2_results[name] = (auc, w)

print("EXPERIMENT 2: High-Cardinality Encoding Benchmark")
for k, (auc, w) in exp2_results.items():
    print(f"  {k:26s}: ROC-AUC = {auc:.4f} | Feature Width = {w:2d} cols")
print("-" * 85)

# =============================================================================
# EXPERIMENT 3: PRUNING NOISY FEATURES WITH L1 LASSO
# =============================================================================
# On Real Estate Dataset with 10 signal features + 3 pure noise features
exp3_features = ['area_sqft', 'bedrooms', 'bathrooms', 'property_age', 'dist_center_km', 'noisy_sensor_1', 'noisy_sensor_2', 'constant_feat']
X_exp3 = df_house[exp3_features].fillna(df_house[exp3_features].median()).values
y_exp3 = df_house['sale_price'].values

pipe_all = Pipeline([('s', StandardScaler()), ('m', Ridge(alpha=10.0))])
pipe_lasso = Pipeline([('s', StandardScaler()), ('m', Lasso(alpha=500.0, max_iter=2000, random_state=GLOBAL_SEED))])

r2_all = np.mean(cross_val_score(pipe_all, X_exp3, y_exp3, cv=cv_exp, scoring='r2'))
r2_lasso = np.mean(cross_val_score(pipe_lasso, X_exp3, y_exp3, cv=cv_exp, scoring='r2'))

pipe_lasso.fit(X_exp3, y_exp3)
n_active = np.sum(np.abs(pipe_lasso.named_steps['m'].coef_) > 1e-4)

print("EXPERIMENT 3: Noisy Feature Pruning via L1 Regularization")
print(f"  All Features (Ridge):   Mean CV R^2 = {r2_all:.4f} (Retains all 8 features)")
print(f"  L1 Lasso Pruning:       Mean CV R^2 = {r2_lasso:.4f} (Active Features Retained: {n_active}/8)")
print("-" * 85)

# =============================================================================
# EXPERIMENT 4: PCA VS FEATURE SELECTION
# =============================================================================
# Comparing 4 PCA components vs 4 best features selected via Mutual Information
pipe_pca = Pipeline([('s', StandardScaler()), ('pca', PCA(n_components=4)), ('m', Ridge())])
pipe_select = Pipeline([('s', StandardScaler()), ('sel', SelectKBest(mutual_info_regression, k=4)), ('m', Ridge())])

r2_pca = np.mean(cross_val_score(pipe_pca, X_exp3, y_exp3, cv=cv_exp, scoring='r2'))
r2_sel = np.mean(cross_val_score(pipe_select, X_exp3, y_exp3, cv=cv_exp, scoring='r2'))

print("EXPERIMENT 4: PCA Projection vs. Supervised Feature Selection (Target = 4 Dimensions)")
print(f"  PCA Compression (4 Components):     Mean CV R^2 = {r2_pca:.4f}")
print(f"  Supervised Selection (4 Best Features): Mean CV R^2 = {r2_sel:.4f}")
print("-" * 85)

# =============================================================================
# EXPERIMENT 5: END-TO-END DOMAIN FEATURE IMPACT (House Prices)
# =============================================================================
# Compare raw features vs domain-engineered features (Area * Quality, Area/Bed, Yeo-Johnson dist)
X_raw_house = df_house[['area_sqft', 'bedrooms', 'bathrooms', 'property_age', 'dist_center_km']].values
r2_base_house = np.mean(cross_val_score(Pipeline([('s', StandardScaler()), ('m', Ridge())]), X_raw_house, y_exp3, cv=cv_exp, scoring='r2'))

# Engineered features
area_qual = df_house['area_sqft'] * df_house['quality'].map({'Economy': 0.75, 'Standard': 1.0, 'Custom': 1.35, 'Luxury': 1.80})
dist_decay = np.exp(-df_house['dist_center_km'] / 12.0)
area_per_bed = df_house['area_sqft'] / np.maximum(df_house['bedrooms'], 1.0)
X_eng_house = np.column_stack([X_raw_house, area_qual, dist_decay, area_per_bed])

r2_eng_house = np.mean(cross_val_score(Pipeline([('s', StandardScaler()), ('m', Ridge())]), X_eng_house, y_exp3, cv=cv_exp, scoring='r2'))

print("EXPERIMENT 5: Cumulative Impact of Domain Feature Engineering on Real Estate Valuation")
print(f"  Baseline Raw Linear Model:       Mean CV R^2 = {r2_base_house:.4f}")
print(f"  Domain-Engineered Linear Model:  Mean CV R^2 = {r2_eng_house:.4f} (+{r2_eng_house - r2_base_house:+.4f} Improvement)")
print("=" * 85)
"""
    cells.append(("code", code_exp))

    return cells
