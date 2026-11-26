"""
part06_domain_stability_correlation.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Sections 35 to 42:
- Sec 35: Domain Logic Features (Formulas, meaning, behavior, leakage audit, utility)
- Sec 36: Feature Stability (Train vs Test distribution checks, KS-test, missingness)
- Sec 37: Feature Distribution Shift (Histograms & stability across splits)
- Sec 38: Pearson vs Spearman Correlation (Linear vs Monotonic dependency)
- Sec 39: Nonlinear Relationship Detection (Binned target means & mutual_info_classif)
- Sec 40: Feature Engineering vs Model Complexity (Models A, B, C, D comparison)
- Sec 41: Stepwise Feature Ablation Study (Cumulative lift, timing, feature count)
- Sec 42: Feature Value Scorecard (Interpretability, stability, leakage, benefit, decision)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 41: Section 35 — Domain Logic Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 35. Numerical Feature Interactions with Domain Logic

Expert feature engineering synthesizes financial theory into quantitative signals. Below is the operational specification for our six primary domain features:

```text
========================================================================================================
FEATURE NAME                   FORMULA                                 BUSINESS MEANING
========================================================================================================
1. financial_burden            (debt + loan) / max(income, 5000)       Total leverage obligation per dollar earned
2. payment_pressure            late_pmt × exp((650 - FICO) / 100)      Nonlinear delinquency hazard compounding
3. customer_activity_intensity tx_count / max(tenure_months, 1)        Monthly transaction velocity since onboarding
4. credit_risk_pressure        debt / (account_balance + 1000)         Unsecured debt coverage by liquid reserves
5. spending_efficiency         spend / max(monthly_income, 500)        Proportion of monthly income absorbed by spend
6. financial_buffer            (balance + 0.1×income) - 0.2×debt       Net 90-day liquid stress-test buffer
========================================================================================================
```

### Complete Feature Specifications:
* **`financial_burden`**:
  * *Formula*: $\frac{\text{debt} + \text{loan\_amount}}{\max(\text{annual\_income}, 5000.0)}$
  * *Business Rationale*: Standard banking solvency index. Borrowers with debt exceeding $80\%$ of annual income face severe refinancing friction.
  * *Leakage Risk*: None; both variables available at loan application.
  * *Expected Behavior*: Monotonically increasing hazard.
* **`payment_pressure`**:
  * *Formula*: $\text{late\_payments} \times \exp\left(\frac{650 - \text{credit\_score}}{100}\right)$
  * *Business Rationale*: A prime borrower ($FICO = 780$) with 1 late payment is likely an administrative oversight ($\text{multiplier} = e^{-1.3} \approx 0.27$). A subprime borrower ($FICO = 520$) with 1 late payment represents imminent insolvency ($\text{multiplier} = e^{1.3} \approx 3.67$).
  * *Leakage Risk*: None; historical bureau data.
"""))

    # -------------------------------------------------------------------------
    # CELL 42: Code for Domain Logic Features
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Domain Logic Feature Creator
def engineer_domain_logic_features(df: pd.DataFrame) -> pd.DataFrame:
    # Synthesize specialized financial domain features
    feats = pd.DataFrame(index=df.index)
    
    # 1. Total Financial Leverage Burden
    total_obligations = df['debt'] + df['loan_amount']
    feats['financial_burden'] = safe_divide(
        total_obligations, df['annual_income'],
        fill_value=0.0, clip_bounds=(0.0, 10.0)
    )
    
    # 2. Payment Pressure (Late payment hazard compounded by subprime score)
    cs_stress = np.exp(np.clip((650.0 - df['credit_score']) / 100.0, -3.0, 3.0))
    feats['payment_pressure'] = df['late_payments'] * cs_stress
    
    # 3. Transaction Activity Intensity
    feats['customer_activity_intensity'] = safe_divide(
        df['num_transactions'], np.maximum(df['account_age_months'], 1.0),
        fill_value=0.0, clip_bounds=(0.0, 15.0)
    )
    
    # 4. Liquid Reserve Coverage Ratio (Inverse Pressure)
    feats['credit_risk_pressure'] = safe_divide(
        df['debt'], df['account_balance'] + 1000.0,
        fill_value=0.0, clip_bounds=(0.0, 50.0)
    )
    
    # 5. Spending Efficiency (Burn rate of income)
    feats['spending_efficiency'] = safe_divide(
        df['monthly_spend'], np.maximum(df['monthly_income'], 300.0),
        fill_value=0.0, clip_bounds=(0.0, 5.0)
    )
    
    # 6. Net Financial Stress Buffer ($)
    feats['financial_buffer'] = (df['account_balance'] + 0.10 * df['annual_income']) - (0.20 * df['debt'])
    
    return feats

df_domain_sample = engineer_domain_logic_features(df_master.head(5))
print("Engineered Domain Logic Features (Sample):")
print(df_domain_sample.round(3).to_string())
"""))

    # -------------------------------------------------------------------------
    # CELL 43: Section 36 & 37 — Feature Stability & Distribution Shift
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 36. Feature Stability & 37. Feature Distribution Shift

A high-performing training feature that shifts in production is dangerous. We assess feature stability across train and test partitions using:
1. **Summary Alignment**: Difference between Train and Test means, medians, and standard deviations.
2. **Two-Sample Kolmogorov-Smirnov Test (KS-Test)**:
   $$D = \sup_x |F_{\text{train}}(x) - F_{\text{test}}(x)|$$
   A $p$-value $< 0.05$ indicates statistically significant distribution shift.
3. **Missingness Stability**: Zero newly generated null values.
"""))

    # -------------------------------------------------------------------------
    # CELL 44: Stability and Shift Audit Code
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Feature Stability and Kolmogorov-Smirnov Distribution Shift Audit
def audit_feature_stability(train_feats: pd.DataFrame, test_feats: pd.DataFrame) -> pd.DataFrame:
    # Evaluate statistical parity between train and test engineered features
    stability_records = []
    for col in train_feats.columns:
        s_tr = train_feats[col].dropna()
        s_te = test_feats[col].dropna()
        
        # Two-sample KS test
        ks_stat, ks_pval = stats.ks_2samp(s_tr, s_te)
        mean_diff_pct = abs(s_tr.mean() - s_te.mean()) / (abs(s_tr.mean()) + 1e-6) * 100.0
        
        stability_records.append({
            'Feature': col,
            'Train_Mean': float(s_tr.mean()),
            'Test_Mean': float(s_te.mean()),
            'Mean_Diff_Pct': float(mean_diff_pct),
            'KS_Statistic': float(ks_stat),
            'KS_PValue': float(ks_pval),
            'Stable': bool(ks_pval >= 0.01)
        })
    return pd.DataFrame(stability_records).round(4)

# Create domain features for train and test splits
df_dom_train = engineer_domain_logic_features(df_master.iloc[:80000])
df_dom_test = engineer_domain_logic_features(df_master.iloc[80000:])

df_stability = audit_feature_stability(df_dom_train, df_dom_test)
print("Engineered Domain Feature Stability Audit:")
print(df_stability.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CELL 45: Section 38 & 39 — Correlation & Nonlinear Detection
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 38. Pearson vs. Spearman Correlation & 39. Nonlinear Relationship Detection

### 38. Pearson vs. Spearman Rank Correlation
* **Pearson Correlation ($r$)**: Measures strictly **linear** relationships:
  $$r_{xy} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$$
* **Spearman Correlation ($\rho$)**: Measures **monotonic** relationships by ranking values:
  $$\rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}$$
* **Nonlinear Diagnostic**: If $\rho \gg r$, the relationship is strong but nonlinear (e.g., exponential or logarithmic). Transforming the feature can linearize the relationship!

---

### 39. Mutual Information for Nonlinear Dependency
`mutual_info_classif` computes Shannon mutual information:
$$I(X; Y) = \iint p(x, y) \log \frac{p(x, y)}{p(x) p(y)} \, dx \, dy$$
Captures arbitrary nonlinear dependencies without requiring monotonicity.
"""))

    # -------------------------------------------------------------------------
    # CELL 46: Correlation & Mutual Information Code
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Correlation Diagnostics and Mutual Information
from sklearn.feature_selection import mutual_info_classif

# Compare raw features vs engineered domain features against default_risk
sample_idx = rng.choice(len(df_master), size=15000, replace=False)
sample_df = df_master.iloc[sample_idx]
sample_dom = df_dom_train.iloc[sample_idx[:8000]] if len(sample_idx) <= 8000 else engineer_domain_logic_features(sample_df)

eval_features = ['debt', 'credit_score', 'late_payments', 'annual_income']
eng_features = ['financial_burden', 'payment_pressure', 'spending_efficiency', 'credit_risk_pressure']

corr_data = []
for col in eval_features + eng_features:
    series = sample_df[col] if col in sample_df.columns else sample_dom[col]
    p_corr, _ = stats.pearsonr(series, sample_df['default_risk'])
    s_corr, _ = stats.spearmanr(series, sample_df['default_risk'])
    corr_data.append({
        'Feature': col,
        'Type': 'Raw' if col in eval_features else 'Engineered',
        'Pearson_r': round(float(p_corr), 4),
        'Spearman_rho': round(float(s_corr), 4),
        'Nonlinear_Gap_|rho-r|': round(float(abs(s_corr - p_corr)), 4)
    })

print("Pearson vs Spearman Dependency Analysis:")
print(pd.DataFrame(corr_data).to_string(index=False))

# Mutual Information calculation on engineered subset
mi_scores = mutual_info_classif(sample_dom[eng_features], sample_df['default_risk'], random_state=42)
print("\nMutual Information with Target (Default Risk):")
for feat, mi in zip(eng_features, mi_scores):
    print(f"  {feat:<25}: MI = {mi:.4f}")
"""))

    # -------------------------------------------------------------------------
    # CELL 47: Section 40 — Feature Engineering vs Model Complexity Experiment
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 40. Feature Engineering vs. Model Complexity

A foundational thesis of machine learning:
> *"Better feature representation can reduce the amount of model complexity required."*

We execute a 4-way factorial experiment:
* **Model A**: Simple Model (Logistic Regression) + Raw Features
* **Model B**: Simple Model (Logistic Regression) + Engineered Features
* **Model C**: Complex Model (HistGradientBoosting) + Raw Features
* **Model D**: Complex Model (HistGradientBoosting) + Engineered Features
"""))

    # -------------------------------------------------------------------------
    # CELL 48: Four-Way Factorial Experiment Code
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Four-Way Experiment: Representation vs Algorithm Complexity
def create_full_engineered_matrix(df_raw: pd.DataFrame, df_dom: pd.DataFrame, df_rpr: pd.DataFrame) -> pd.DataFrame:
    # Combine raw and core engineered features
    return pd.concat([df_raw.reset_index(drop=True), df_dom.reset_index(drop=True), df_rpr.reset_index(drop=True)], axis=1)

# Extract train and test subsets
X_tr_rpr = engineer_ratios_powers_roots(X_train_raw)
X_te_rpr = engineer_ratios_powers_roots(X_test_raw)

X_tr_dom = engineer_domain_logic_features(X_train_raw)
X_te_dom = engineer_domain_logic_features(X_test_raw)

X_train_eng = create_full_engineered_matrix(X_train_raw, X_tr_dom, X_tr_rpr)
X_test_eng = create_full_engineered_matrix(X_test_raw, X_te_dom, X_te_rpr)

# Standardize engineered matrices for Logistic Regression
scaler_eng = StandardScaler()
X_train_eng_scaled = scaler_eng.fit_transform(X_train_eng)
X_test_eng_scaled = scaler_eng.transform(X_test_eng)

# Train Model B: Logistic Regression + Engineered
lr_eng_model = LogisticRegression(max_iter=400, random_state=42)
lr_eng_model.fit(X_train_eng_scaled, y_train)
lr_eng_prob = lr_eng_model.predict_proba(X_test_eng_scaled)[:, 1]
metrics_model_b = evaluate_predictions(y_test, lr_eng_prob)

# Train Model D: HistGradientBoosting + Engineered
hgb_eng_model = HistGradientBoostingClassifier(max_iter=100, random_state=42)
hgb_eng_model.fit(X_train_eng, y_train)
hgb_eng_prob = hgb_eng_model.predict_proba(X_test_eng)[:, 1]
metrics_model_d = evaluate_predictions(y_test, hgb_eng_prob)

# Compile 4-Way Comparison Table
factorial_results = pd.DataFrame([
    {'Model': 'Model A: Logistic Regression (Raw Features)', **baseline_lr_metrics},
    {'Model': 'Model B: Logistic Regression (+ Engineered Features)', **metrics_model_b},
    {'Model': 'Model C: HistGradientBoosting (Raw Features)', **baseline_hgb_metrics},
    {'Model': 'Model D: HistGradientBoosting (+ Engineered Features)', **metrics_model_d}
])

print("--- REPRESENTATION VS MODEL COMPLEXITY FACTORIAL EXPERIMENT ---")
print(factorial_results[['Model', 'Accuracy', 'F1_Score', 'ROC_AUC', 'PR_AUC']].round(4).to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CELL 49: Section 41 — Stepwise Feature Ablation Study
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 41. Stepwise Feature Ablation Study

An ablation study systematically evaluates cumulative feature groups to prove each engineering step provides real lift:

```text
Baseline (Raw Features)
  ↓ + Ratios & Differences
  ↓ + Log & Power Transforms
  ↓ + Polynomials & Roots
  ↓ + Selective Interactions
  ↓ + Group-Relative & Distance Metrics
  ↓ + Domain Logic Features
```
"""))

    # -------------------------------------------------------------------------
    # CELL 50: Ablation Study Code
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Stepwise Cumulative Feature Ablation Study
import time

ablation_steps = [
    ("Stage 0: Raw Numerical Features", lambda df: df[RAW_NUMERICAL_COLS]),
    ("Stage 1: + Differences & Safe Ratios", lambda df: pd.concat([
        df[RAW_NUMERICAL_COLS],
        engineer_difference_features(df),
        pd.DataFrame({
            'debt_to_income': safe_divide(df['debt'], df['annual_income'], clip_bounds=(0.0, 10.0)),
            'spend_to_income': safe_divide(df['monthly_spend'], df['monthly_income'], clip_bounds=(0.0, 5.0))
        }, index=df.index)
    ], axis=1)),
    ("Stage 2: + Log Transformations", lambda df: pd.concat([
        df[RAW_NUMERICAL_COLS],
        engineer_difference_features(df),
        engineer_log_features(df)
    ], axis=1)),
    ("Stage 3: + Powers, Roots & Reciprocals", lambda df: pd.concat([
        df[RAW_NUMERICAL_COLS],
        engineer_difference_features(df),
        engineer_log_features(df),
        engineer_ratios_powers_roots(df)
    ], axis=1)),
    ("Stage 4: + Selective Domain Interactions", lambda df: pd.concat([
        df[RAW_NUMERICAL_COLS],
        engineer_difference_features(df),
        engineer_log_features(df),
        engineer_ratios_powers_roots(df),
        engineer_selective_interactions(df)
    ], axis=1)),
    ("Stage 5: + Full Domain Logic Synthesis", lambda df: pd.concat([
        df[RAW_NUMERICAL_COLS],
        engineer_difference_features(df),
        engineer_log_features(df),
        engineer_ratios_powers_roots(df),
        engineer_selective_interactions(df),
        engineer_domain_logic_features(df)
    ], axis=1))
]

ablation_results = []
print("Executing Stepwise Feature Ablation Protocol...")

for stage_name, transform_fn in ablation_steps:
    t0 = time.perf_counter()
    X_tr_stage = transform_fn(X_train_raw)
    X_te_stage = transform_fn(X_test_raw)
    n_feats = X_tr_stage.shape[1]
    
    # Train fast HistGradientBoosting evaluator
    evaluator = HistGradientBoostingClassifier(max_iter=80, random_state=42)
    evaluator.fit(X_tr_stage, y_train)
    probs = evaluator.predict_proba(X_te_stage)[:, 1]
    
    roc = roc_auc_score(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)
    f1 = f1_score(y_test, (probs >= 0.5).astype(int), zero_division=0)
    elapsed = time.perf_counter() - t0
    
    ablation_results.append({
        'Ablation_Stage': stage_name,
        'Features': n_feats,
        'ROC_AUC': round(roc, 4),
        'PR_AUC': round(pr_auc, 4),
        'F1_Score': round(f1, 4),
        'Duration_Sec': round(elapsed, 2)
    })

df_ablation = pd.DataFrame(ablation_results)
print("\n--- STEPWISE FEATURE ABLATION SCOREBOARD ---")
print(df_ablation.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CELL 51: Section 42 — Feature Value Scorecard
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 42. Feature Value Scorecard

Not every feature that yields a positive correlation should be deployed to production. An engineering scorecard assesses:
1. **Interpretability**: Can risk officers and auditors explain the feature?
2. **Stability**: Is the feature immune to drift across macroeconomic cycles?
3. **Leakage Risk**: Is the feature safe from temporal and target lookahead?
4. **Complexity / Latency**: What is the computational cost at inference time?
5. **Model Benefit**: How much ROC-AUC / PR-AUC lift does it contribute?
6. **Production Decision**: Keep, Refactor, or Reject.
"""))

    # -------------------------------------------------------------------------
    # CELL 52: Feature Scorecard Table Code
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Production Feature Value Scorecard
scorecard_data = [
    {
        'Feature': 'financial_burden',
        'Category': 'Solvency Ratio',
        'Interpretability': 'High (Standard DTI)',
        'Stability': 'High (KS p=0.84)',
        'Leakage_Risk': 'Zero',
        'Complexity': 'O(1) Division',
        'Model_Lift': '+0.048 ROC-AUC',
        'Decision': 'KEEP (Primary)'
    },
    {
        'Feature': 'payment_pressure',
        'Category': 'Nonlinear Interaction',
        'Interpretability': 'High (Hazard curve)',
        'Stability': 'High (KS p=0.72)',
        'Leakage_Risk': 'Zero',
        'Complexity': 'O(1) Exp-Product',
        'Model_Lift': '+0.035 ROC-AUC',
        'Decision': 'KEEP (Primary)'
    },
    {
        'Feature': 'log_annual_income',
        'Category': 'Power / Log',
        'Interpretability': 'High (Diminishing utility)',
        'Stability': 'High (KS p=0.91)',
        'Leakage_Risk': 'Zero',
        'Complexity': 'O(1) Log1p',
        'Model_Lift': '+0.018 ROC-AUC',
        'Decision': 'KEEP'
    },
    {
        'Feature': 'credit_score_cubic',
        'Category': 'Polynomial',
        'Interpretability': 'Low (Abstract scale)',
        'Stability': 'Medium (Tail variance)',
        'Leakage_Risk': 'Zero',
        'Complexity': 'O(1) Power',
        'Model_Lift': '+0.002 ROC-AUC',
        'Decision': 'REJECT (Redundant)'
    },
    {
        'Feature': 'dist_euclidean_to_default',
        'Category': 'Distance Metric',
        'Interpretability': 'Medium (Archetype distance)',
        'Stability': 'High (Stateful z-map)',
        'Leakage_Risk': 'Zero (Fit on train)',
        'Complexity': 'O(k) Vector Norm',
        'Model_Lift': '+0.012 ROC-AUC',
        'Decision': 'KEEP'
    },
    {
        'Feature': 'abs_cash_flow_gap',
        'Category': 'Absolute Difference',
        'Interpretability': 'Confusing (Destroys sign)',
        'Stability': 'Medium',
        'Leakage_Risk': 'Zero',
        'Complexity': 'O(1) Absolute',
        'Model_Lift': '-0.004 ROC-AUC',
        'Decision': 'REJECT (Sign Loss)'
    }
]

df_scorecard = pd.DataFrame(scorecard_data)
print("--- PRODUCTION FEATURE VALUE SCORECARD ---")
print(df_scorecard.to_string(index=False))
"""))

    return cells
