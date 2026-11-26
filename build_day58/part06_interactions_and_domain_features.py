"""
part06_interactions_and_domain_features.py
PART 6 — Advanced Feature Interactions and Domain Representations
Numerical x Numerical, Categorical Crosses, Ratios, 3-Way Domain Interactions, and Model Evaluation
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Principles of Advanced Feature Interactions
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 6 — Advanced Feature Interactions and Domain Representations

---

## 1. Moving Beyond Brute-Force Polynomials

In Day 57, we saw how naive polynomial expansion (`PolynomialFeatures(degree=2)`) computes all pairwise cross-products. For a dataset with $p = 50$ features, this expands the matrix to $\frac{50 \times 51}{2} = 1,275$ columns; for $p = 200$, it creates $20,100$ columns.

In high-stakes applied modeling, **brute-force expansion is disastrous**:
1. **Combinatorial Noise and Overfitting:** Multiplying uninformative features by other uninformative features generates thousands of spurious noise columns that fool sparse linear estimators ($L_1$) and bloat memory.
2. **Loss of Interpretability:** A feature named `feature_42 * feature_89` carries zero financial or domain intuition.
3. **Severe Multicollinearity:** Uncentered interaction terms share strong correlations with their parent constituents, inflating coefficient standard errors.

---

## 2. Six Principled Interaction Architectures

Instead of unguided polynomial generation, we design domain-driven composite representations:

1. **Numerical $\times$ Numerical Ratios (Velocity & Depletion):**
   - **Daily Income Depletion Ratio:**
     $$
     \text{ratio}_{\text{depletion}} = \frac{\text{transaction\_amount}}{\frac{\text{annual\_income}}{365} + 1.0}
     $$
     *Domain Intuition:* An $\$800$ charge is trivial for an executive earning $\$300\text{k}$/year ($\text{ratio} \approx 0.97$), but represents immediate catastrophe or fraud for an entry-level worker earning $\$24\text{k}$/year ($\text{ratio} \approx 12.16$).
   - **Spend Velocity Ratio:**
     $$
     \text{velocity}_{\text{spend}} = \frac{\text{transaction\_amount}}{\text{historical\_transaction\_count} + 1.0}
     $$

2. **Numerical $\times$ Categorical Modulation:**
   - Multiplies a continuous financial magnitude by a categorical indicator.
   - Example: $\text{amount} \times \mathbb{I}_{[\text{payment\_method} = \text{'crypto'}]}$. Captures the extreme compounding risk of large payments conducted over non-reversible rails.

3. **Categorical Crosses (Conjunctions):**
   - Creates a joint composite token from two independent categorical features:
     $$
     C_{\text{cross}} = \text{merchant\_category} \ \Vert \ \text{'__'} \ \Vert \ \text{payment\_method}
     $$
     *Example:* `'luxury__crypto'` represents an extreme fraud hazard compared to `'luxury__credit_card'` or `'grocery__crypto'`.

4. **Three-Way Domain Risk Indicator:**
   - Multiplies three boolean risk flags to identify compound risk states:
     $$
     \text{CompoundRisk} = \mathbb{I}_{[\text{amount} > \$1500]} \times \mathbb{I}_{[\text{tenure} < 90]} \times \mathbb{I}_{[\text{category} \in \{\text{'luxury'}, \text{'electronics'}\}]}
     $$
     Captures new, unverified accounts immediately purchasing high-liquidity electronics or jewelry.

5. **Historical Interaction Features:**
   - Relates current transaction intensity to account maturity:
     $$
     \text{intensity} = \frac{\text{historical\_transaction\_count}}{\frac{\text{account\_tenure\_days}}{30} + 1.0}
     $$
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Engineering Selected Domain Interactions
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# CONSTRUCTING DOMAIN-DRIVEN INTERACTIONS
# =============================================================================

def engineer_domain_interactions(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Construct carefully validated domain interactions and ratios without
    triggering combinatorial dimensionality explosion.
    
    Parameters
    ----------
    df_in : pd.DataFrame
        Input transaction dataset.
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing engineered interaction and ratio features.
    """
    out = pd.DataFrame(index=df_in.index)
    
    # 1. Daily Income Depletion Ratio
    daily_inc = (df_in['annual_income'] / 365.0) + 1.0
    out['income_depletion_ratio'] = df_in['transaction_amount'] / daily_inc
    
    # 2. Spend Velocity per Historical Transaction
    out['spend_velocity'] = df_in['transaction_amount'] / (df_in['historical_transaction_count'] + 1.0)
    
    # 3. Customer Lifecycle Monthly Transaction Density
    tenure_months = (df_in['account_tenure_days'] / 30.0) + 1.0
    out['monthly_tx_density'] = df_in['historical_transaction_count'] / tenure_months
    
    # 4. Numerical x Categorical Cross: High-risk payment rail modulation
    is_crypto = (df_in['payment_method'] == 'crypto').astype(float)
    is_bank_wire = (df_in['payment_method'] == 'bank_transfer').astype(float)
    out['amount_x_crypto'] = df_in['transaction_amount'] * is_crypto
    out['amount_x_wire'] = df_in['transaction_amount'] * is_bank_wire
    
    # 5. Categorical Cross: merchant_category + payment_method
    out['cat_payment_cross'] = df_in['merchant_category'].astype(str) + '__' + df_in['payment_method'].astype(str)
    
    # 6. Three-Way Compound Risk Flag
    is_high_amt = (df_in['transaction_amount'] > 1200.0).astype(int)
    is_young_acct = (df_in['account_tenure_days'] < 120).astype(int)
    is_target_cat = df_in['merchant_category'].isin(['luxury', 'electronics']).astype(int)
    out['compound_3way_risk'] = is_high_amt * is_young_acct * is_target_cat
    
    return out

# Generate interaction features for Train and Validation partitions
X_inter_train = engineer_domain_interactions(df_train)
X_inter_val = engineer_domain_interactions(df_val)

print("=" * 80)
print("DOMAIN-DRIVEN INTERACTION FEATURES CONSTRUCTED")
print("=" * 80)
print(f"Engineered {X_inter_train.shape[1]} interaction variables:")
for col in X_inter_train.columns:
    print(f" - {col:25s} (Dtype: {X_inter_train[col].dtype})")
print("\nSample Engineered Records:")
print(X_inter_train.head(4).round(3))
'''))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Empirical Benchmark: Linear Model With vs Without Interactions
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# EMPIRICAL VALIDATION: REGULARIZED LINEAR MODEL WITH VS. WITHOUT INTERACTIONS
# =============================================================================

# Baseline Feature Set: Basic numerical columns (StandardScaled)
num_base_cols = ['customer_age', 'annual_income', 'transaction_amount', 'account_tenure_days', 'historical_transaction_count']
scaler_base = StandardScaler()
X_base_tr = scaler_base.fit_transform(df_train[num_base_cols])
X_base_va = scaler_base.transform(df_val[num_base_cols])

y_tr = df_train['is_fraud'].values
y_va = df_val['is_fraud'].values

# Fit Baseline Logistic Regression
model_no_inter = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
bench_no_inter = evaluate_classification_model(
    model_no_inter, X_base_tr, y_tr, X_base_va, y_va,
    model_name="LogisticRegression", representation_name="Baseline (No Interactions)"
)

# Augmented Feature Set: Baseline + Selected Scaled Interactions
inter_num_cols = ['income_depletion_ratio', 'spend_velocity', 'monthly_tx_density', 'amount_x_crypto', 'amount_x_wire', 'compound_3way_risk']
scaler_inter = StandardScaler()
X_inter_num_tr = scaler_inter.fit_transform(X_inter_train[inter_num_cols])
X_inter_num_va = scaler_inter.transform(X_inter_val[inter_num_cols])

X_aug_tr = np.hstack([X_base_tr, X_inter_num_tr])
X_aug_va = np.hstack([X_base_va, X_inter_num_va])

# Fit Augmented Logistic Regression
model_with_inter = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
bench_with_inter = evaluate_classification_model(
    model_with_inter, X_aug_tr, y_tr, X_aug_va, y_va,
    model_name="LogisticRegression", representation_name="Augmented (With Selected Interactions)"
)

# Comparison Summary
print("\n" + "=" * 80)
print("INTERACTION IMPACT ON LINEAR MODEL PERFORMANCE")
print("=" * 80)
print(f"ROC-AUC Improvement : {bench_no_inter['ROC_AUC']:.4f}  --->  {bench_with_inter['ROC_AUC']:.4f} (+{bench_with_inter['ROC_AUC'] - bench_no_inter['ROC_AUC']:.4f})")
print(f"PR-AUC Improvement  : {bench_no_inter['PR_AUC']:.4f}  --->  {bench_with_inter['PR_AUC']:.4f} (+{bench_with_inter['PR_AUC'] - bench_no_inter['PR_AUC']:.4f})")
print(f"F1-Score Improvement : {bench_no_inter['F1_Score']:.4f}  --->  {bench_with_inter['F1_Score']:.4f} (+{bench_with_inter['F1_Score'] - bench_no_inter['F1_Score']:.4f})")
print("=" * 80)
print("Conclusion: Domain interactions inject non-linear boundary awareness into linear models without combinatorial explosion.")
'''))

    return cells
