"""
part07_pipeline_transformer_automation.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Sections 43 to 45:
- Sec 43: Custom scikit-learn NumericalFeatureEngineer Transformer
- Sec 44: Parameterized Feature Engineering Pipeline Architecture
- Sec 45: GridSearchCV Optimization Over Feature Engineering Options
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 53: Section 43 & 44 — Reusable Parameterized Transformer
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 43. Numerical Feature Engineering Pipeline & 44. Parameterization

To deploy feature engineering in production and prevent cross-validation leakage, all transformations must be encapsulated inside an object adhering to the standard **scikit-learn Transformer API** (`BaseEstimator`, `TransformerMixin`).

```text
========================================================================================================
                          PRODUCTION SCIKIT-LEARN PIPELINE ARCHITECTURE
========================================================================================================
   Raw Data Matrix (X)
           │
           ▼
   ┌────────────────────────────────────────────────────────────────┐
   │ NumericalFeatureEngineer (Custom Transformer)                  │
   │  * Parameters: add_ratios, add_log, add_interact, add_domain   │
   │  * fit(): Learns group medians, means, archetype vectors       │
   │  * transform(): Emits vectorized, stable engineered features   │
   └────────────────────────────────────────────────────────────────┘
           │
           ▼
   ┌────────────────────────────────────────────────────────────────┐
   │ StandardScaler()                                               │
   │  * Centers and scales raw + engineered features                │
   └────────────────────────────────────────────────────────────────┘
           │
           ▼
   ┌────────────────────────────────────────────────────────────────┐
   │ Estimator (LogisticRegression / HistGradientBoosting)          │
   └────────────────────────────────────────────────────────────────┘
========================================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # CELL 54: Custom NumericalFeatureEngineer Implementation
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Production Scikit-Learn NumericalFeatureEngineer Transformer
from sklearn.base import BaseEstimator, TransformerMixin

class NumericalFeatureEngineer(BaseEstimator, TransformerMixin):
    # Production-grade scikit-learn transformer for advanced numerical feature engineering.
    # Fully parameterized, stateful, and leakage-safe.
    def __init__(
        self,
        add_ratios: bool = True,
        add_log_features: bool = True,
        add_interactions: bool = True,
        add_domain_features: bool = True,
        add_distances: bool = True,
        eps: float = 1e-7
    ):
        self.add_ratios = add_ratios
        self.add_log_features = add_log_features
        self.add_interactions = add_interactions
        self.add_domain_features = add_domain_features
        self.add_distances = add_distances
        self.eps = eps
        
        # Stateful statistics learned during fit()
        self.means_ = {}
        self.stds_ = {}
        self.prime_archetype_ = None
        self.default_archetype_ = None
        self.feature_names_out_ = None
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        
        # Learn means and stds for archetype distance calculations
        dist_cols = ['annual_income', 'debt', 'credit_score', 'late_payments']
        for col in dist_cols:
            if col in X_df.columns:
                self.means_[col] = float(X_df[col].mean())
                self.stds_[col] = float(max(X_df[col].std(), 1e-5))
                
        self.prime_archetype_ = np.array([2.0, -0.8, 1.8, -0.6])
        self.default_archetype_ = np.array([-1.2, 2.2, -2.0, 2.5])
        return self
        
    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        out = X_df.copy()
        
        # 1. Ratios and Solvency Capacity
        if self.add_ratios:
            if 'debt' in X_df.columns and 'annual_income' in X_df.columns:
                out['debt_to_income_ratio'] = safe_divide(X_df['debt'], X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 10.0))
            if 'monthly_spend' in X_df.columns and 'monthly_income' in X_df.columns:
                out['spend_to_income_ratio'] = safe_divide(X_df['monthly_spend'], X_df['monthly_income'], eps=self.eps, clip_bounds=(0.0, 5.0))
            if 'account_balance' in X_df.columns and 'debt' in X_df.columns:
                out['balance_to_debt_ratio'] = safe_divide(X_df['account_balance'], X_df['debt'], eps=self.eps, clip_bounds=(0.0, 20.0))
                
        # 2. Logarithmic Compressions
        if self.add_log_features:
            for col in ['annual_income', 'debt', 'monthly_spend', 'account_balance']:
                if col in X_df.columns:
                    out[f'log1p_{col}'] = np.log1p(np.maximum(X_df[col], 0.0))
                    
        # 3. Selective Domain Interactions
        if self.add_interactions:
            if 'annual_income' in X_df.columns and 'credit_score' in X_df.columns:
                out['interact_income_x_credit'] = (X_df['annual_income'] / 100000.0) * (X_df['credit_score'] / 100.0)
            if 'debt' in X_df.columns and 'late_payments' in X_df.columns:
                out['interact_debt_x_late_pmt'] = (X_df['debt'] / 100000.0) * X_df['late_payments']
                
        # 4. Domain Financial Logic
        if self.add_domain_features:
            if 'debt' in X_df.columns and 'loan_amount' in X_df.columns and 'annual_income' in X_df.columns:
                out['financial_burden'] = safe_divide(X_df['debt'] + X_df['loan_amount'], X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 10.0))
            if 'late_payments' in X_df.columns and 'credit_score' in X_df.columns:
                cs_stress = np.exp(np.clip((650.0 - X_df['credit_score']) / 100.0, -3.0, 3.0))
                out['payment_pressure'] = X_df['late_payments'] * cs_stress
            if 'account_balance' in X_df.columns and 'annual_income' in X_df.columns and 'debt' in X_df.columns:
                out['financial_buffer'] = (X_df['account_balance'] + 0.10 * X_df['annual_income']) - (0.20 * X_df['debt'])
                
        # 5. Distance to Archetypes
        if self.add_distances and self.means_:
            dist_cols = ['annual_income', 'debt', 'credit_score', 'late_payments']
            if all(c in X_df.columns for c in dist_cols):
                z_mat = np.column_stack([
                    (X_df[c].values - self.means_[c]) / self.stds_[c]
                    for c in dist_cols
                ])
                out['dist_to_prime_archetype'] = np.linalg.norm(z_mat - self.prime_archetype_, axis=1)
                out['dist_to_default_archetype'] = np.linalg.norm(z_mat - self.default_archetype_, axis=1)
                
        self.feature_names_out_ = out.columns.tolist()
        return out
        
    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)
"""))

    # -------------------------------------------------------------------------
    # CELL 55: Assembling and Testing Scikit-Learn Pipeline
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# End-to-End Scikit-Learn Pipeline Integration
from sklearn.pipeline import Pipeline

pipeline_lr = Pipeline([
    ('feat_eng', NumericalFeatureEngineer(
        add_ratios=True,
        add_log_features=True,
        add_interactions=True,
        add_domain_features=True,
        add_distances=True
    )),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=400, random_state=42))
])

# Fit full pipeline strictly on training data
pipeline_lr.fit(X_train_raw, y_train)

# Predict on test data
test_preds_prob = pipeline_lr.predict_proba(X_test_raw)[:, 1]
pipe_eval = evaluate_predictions(y_test, test_preds_prob)

print("Pipeline Integration Test Result:")
print(f"  Input Features  : {X_train_raw.shape[1]}")
print(f"  Output Features : {len(pipeline_lr.named_steps['feat_eng'].get_feature_names_out())}")
print(f"  Test ROC-AUC    : {pipe_eval['ROC_AUC']:.4f}")
print(f"  Test PR-AUC     : {pipe_eval['PR_AUC']:.4f}")
print(f"  Test F1-Score   : {pipe_eval['F1_Score']:.4f}")
"""))

    # -------------------------------------------------------------------------
    # CELL 56: Section 45 — Grid Search Over Feature Engineering Hypotheses
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 45. Grid Search Over Feature Engineering Hypotheses

Instead of guessing whether log features or interactions are helpful, we can treat feature engineering options as **hyperparameters** optimized inside cross-validation.
"""))

    # -------------------------------------------------------------------------
    # CELL 57: Grid Search Code
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Grid Search CV Over Feature Engineering Options
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Subsample 15,000 records for fast cross-validation tuning
cv_sub_idx = rng.choice(len(X_train_raw), size=15000, replace=False)
X_cv_sub = X_train_raw.iloc[cv_sub_idx]
y_cv_sub = y_train[cv_sub_idx]

param_grid = {
    'feat_eng__add_log_features': [True, False],
    'feat_eng__add_interactions': [True, False],
    'feat_eng__add_domain_features': [True, False]
}

grid_search = GridSearchCV(
    estimator=pipeline_lr,
    param_grid=param_grid,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring='roc_auc',
    n_jobs=1
)

grid_search.fit(X_cv_sub, y_cv_sub)

print("GridSearchCV Feature Engineering Optimization:")
print(f"  Best ROC-AUC Score: {grid_search.best_score_:.4f}")
print("  Optimal Feature Engineering Parameters:")
for param, val in grid_search.best_params_.items():
    print(f"    {param}: {val}")
"""))

    return cells
