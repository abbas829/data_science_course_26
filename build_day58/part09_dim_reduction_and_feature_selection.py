"""
part09_dim_reduction_and_feature_selection.py
PART 10 & PART 11 — Feature Selection vs. Feature Extraction and Redundancy Control
PCA on Numerical Features, TruncatedSVD on Sparse Text, Variance Filtering, Mutual Information, L1 Lasso, and Feature Quality Audit
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Theory of Selection vs Extraction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 10 & PART 11 — Feature Selection Versus Feature Extraction

---

## 1. The Fundamental Conceptual Distinction

As dimensionality expands through interaction engineering, one-hot encoding, and text vectorization, machine learning models face the curse of dimensionality, multicollinearity, and overfitting. Two distinct paradigms address this challenge:

```
Candidate Feature Pool (Dimension p)
       |
       +---> Feature Selection ----> Retains Subset S (Dimension k < p)
       |                             (Preserves original semantic meaning and units)
       |
       +---> Feature Extraction ---> Projects into Z (Dimension d < p)
                                     (Constructs new synthetic orthogonal axes, destroys original units)
```

### 1.1 Comparative Trade-Offs

| Attribute | Feature Selection ($X_S \subset X$) | Feature Extraction ($Z = f(X)$) |
| :--- | :--- | :--- |
| **Interpretability** | **High:** Retains original column names, business definitions, and physical units. | **Low:** New components are linear combinations of all original columns (e.g., $0.41 \cdot \text{age} - 0.28 \cdot \text{income}$). |
| **Data Requirements** | Can use univariate filters or model weights. | Requires continuous, non-collinear or scaled matrices. |
| **Collinearity Handling** | Discards redundant features; eliminates multicollinearity directly. | Compresses collinear axes into single orthogonal principal axes. |
| **Sparse Matrix Compatibility**| Direct (filters columns without touching values). | **PCA Fails** (mean centering destroys zeros); **TruncatedSVD succeeds**. |

---

## 2. Dimensionality Reduction: PCA vs. TruncatedSVD

### 2.1 Principal Component Analysis (PCA)
For a standardized continuous matrix $\mathbf{X}_c \in \mathbb{R}^{N \times p}$ with $\boldsymbol{\mu} = \mathbf{0}$:
The sample covariance matrix is $\mathbf{\Sigma} = \frac{1}{N-1} \mathbf{X}_c^T \mathbf{X}_c$.
Eigendecomposition yields $\mathbf{\Sigma} = \mathbf{V} \mathbf{\Lambda} \mathbf{V}^T$, where columns of $\mathbf{V}$ are eigenvectors (loadings) and $\mathbf{\Lambda}$ contains eigenvalues representing explained variance.
The projection is:
$$
\mathbf{Z} = \mathbf{X}_c \mathbf{V}_k \in \mathbb{R}^{N \times k}
$$

### 2.2 Truncated Singular Value Decomposition (TruncatedSVD)
Why can't we apply PCA to sparse TF-IDF matrices?
PCA strictly requires centering data around the mean ($\mathbf{x}_i - \boldsymbol{\mu}$). If a text matrix is $99.9\%$ zeros, subtracting the column means $\boldsymbol{\mu}$ turns all zero elements into non-zero negative floats. **Sparsity is destroyed**, and the matrix instantly explodes from 8 MB to 37 GB, exhausting RAM!

**TruncatedSVD performs factorization without mean centering:**
$$
\mathbf{X} \approx \mathbf{U}_k \mathbf{\Sigma}_k \mathbf{V}_k^T
$$
Operates directly on `scipy.sparse.csr_matrix`, computing low-rank latent semantic projections while keeping memory footprint minimal.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - PCA on Numerical Features & TruncatedSVD on TF-IDF
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =============================================================================
# FEATURE EXTRACTION: PCA ON NUMERICAL & TruncatedSVD ON SPARSE TEXT
# =============================================================================

# 1. PCA on Standardized Numerical Features
num_cols_for_pca = ['customer_age', 'annual_income', 'transaction_amount', 'account_tenure_days', 'historical_transaction_count']
scaler_pca = StandardScaler()
X_num_scaled_tr = scaler_pca.fit_transform(df_train[num_cols_for_pca])
X_num_scaled_va = scaler_pca.transform(df_val[num_cols_for_pca])

pca = PCA(n_components=len(num_cols_for_pca), random_state=RANDOM_STATE)
X_pca_tr = pca.fit_transform(X_num_scaled_tr)
X_pca_va = pca.transform(X_num_scaled_va)

explained_var = pca.explained_variance_ratio_
cum_explained_var = np.cumsum(explained_var)

print("=" * 80)
print("PCA ON NUMERICAL ATTRIBUTES (TRAINING SPLIT)")
print("=" * 80)
for i, (ev, cev) in enumerate(zip(explained_var, cum_explained_var), 1):
    print(f" Principal Component {i} : Explained Var = {ev*100:5.2f}% | Cumulative = {cev*100:6.2f}%")

# 2. TruncatedSVD on Sparse TF-IDF Matrix (Preserves CSR Sparsity)
svd = TruncatedSVD(n_components=10, random_state=RANDOM_STATE)
X_svd_text_tr = svd.fit_transform(X_tfidf_sparse_train)
X_svd_text_va = svd.transform(X_tfidf_sparse_val)

print(f"\nTruncatedSVD on Sparse TF-IDF Text Matrix:")
print(f" Reduced TF-IDF from {X_tfidf_sparse_train.shape[1]} sparse features to {X_svd_text_tr.shape[1]} dense latent semantic components.")
print(f" Total Text Variance Explained by 10 SVD Components: {svd.explained_variance_ratio_.sum()*100:.2f}%")
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Visualizing PCA Scree Plot (Standalone Figures)
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =============================================================================
# VISUALIZING PCA EXPLAINED VARIANCE (STANDALONE FIGURES)
# (Adhering to rule: Each chart has its own figure, no subplots, default styles)
# =============================================================================

# Chart 1: PCA Individual Explained Variance (Scree Plot)
plt.figure(figsize=(8, 5))
plt.bar([f"PC{i}" for i in range(1, len(explained_var)+1)], explained_var * 100)
plt.title("PCA Scree Plot: Percentage of Variance Explained per Component")
plt.xlabel("Principal Component")
plt.ylabel("Variance Explained (%)")
plt.show()

# Chart 2: Cumulative Explained Variance Curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cum_explained_var)+1), cum_explained_var * 100, marker='o')
plt.axhline(y=90.0, linestyle='--')
plt.title("Cumulative Explained Variance Curve (90% Threshold Indicated)")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Variance (%)")
plt.show()
"""))

    # -------------------------------------------------------------------------
    # Cell 4: Code - Feature Selection and Redundancy Control Workflow
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =============================================================================
# FEATURE SELECTION & REDUNDANCY CONTROL WORKFLOW
# =============================================================================

# Assemble candidate numerical & engineered features for selection audit
candidate_df_tr = pd.concat([
    df_train[['customer_age', 'annual_income', 'transaction_amount', 'account_tenure_days', 'historical_transaction_count']],
    X_inter_train[['income_depletion_ratio', 'spend_velocity', 'monthly_tx_density', 'amount_x_crypto', 'amount_x_wire', 'compound_3way_risk']],
    X_temp_train[['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_weekend', 'log_time_since_last_tx', 'cust_amount_relative_ratio', 'merchant_amount_relative_ratio']],
    X_lex_train[['text_char_count', 'text_word_count', 'alert_keyword_count', 'has_alert_keyword']]
], axis=1)

y_selection_tr = df_train['is_fraud'].values

# Step 1: Variance Threshold Filtering (Remove zero or near-zero variance features)
vt = VarianceThreshold(threshold=0.01)
vt.fit(candidate_df_tr)
retained_vt_cols = candidate_df_tr.columns[vt.get_support()].tolist()

# Step 2: Correlation Analysis (Detect severe multicollinearity |r| > 0.88)
corr_matrix = candidate_df_tr[retained_vt_cols].corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
highly_correlated_cols = [col for col in upper_tri.columns if any(upper_tri[col] > 0.88)]

# Step 3: Mutual Information Scoring (Univariate Non-linear Relevance)
# Impute any residual NaNs with median for MI computation
imputed_candidates = candidate_df_tr[retained_vt_cols].fillna(candidate_df_tr[retained_vt_cols].median())
mi_scores = mutual_info_classif(imputed_candidates, y_selection_tr, random_state=RANDOM_STATE)
mi_series = pd.Series(mi_scores, index=retained_vt_cols).sort_values(ascending=False)

# Step 4: L1-Penalized Logistic Regression (Embedded Sparse Selection)
scaler_l1 = StandardScaler()
X_cand_scaled = scaler_l1.fit_transform(imputed_candidates)
clf_l1 = LogisticRegression(penalty='l1', solver='liblinear', C=0.15, random_state=RANDOM_STATE)
clf_l1.fit(X_cand_scaled, y_selection_tr)
l1_coefs = pd.Series(clf_l1.coef_[0], index=retained_vt_cols)

# Assemble Comprehensive Feature-Quality Report
feature_report_records = []
for col in candidate_df_tr.columns:
    var_val = float(candidate_df_tr[col].var())
    is_collinear = col in highly_correlated_cols
    mi_val = float(mi_series.get(col, 0.0))
    l1_w = float(l1_coefs.get(col, 0.0))
    
    # Recommendation logic
    if var_val < 0.01:
        action = "DROP (Near-zero variance)"
    elif is_collinear and abs(l1_w) < 0.05:
        action = "DROP (Redundant collinear)"
    elif mi_val < 0.002 and abs(l1_w) == 0.0:
        action = "DROP (Zero predictive signal)"
    else:
        action = "RETAIN (Informative signal)"
        
    feature_report_records.append({
        'Feature': col,
        'Variance': round(var_val, 3),
        'Mutual_Info': round(mi_val, 4),
        'L1_Weight': round(l1_w, 4),
        'Is_Collinear': is_collinear,
        'Suggested_Action': action
    })

feature_quality_report = pd.DataFrame(feature_report_records)

print("=" * 80)
print("COMPREHENSIVE FEATURE QUALITY & SELECTION REPORT")
print("=" * 80)
print(feature_quality_report.to_string(index=False))
print("=" * 80)
print(f"Summary: Retained {sum(feature_quality_report['Suggested_Action'].str.startswith('RETAIN'))} features | Recommended Dropping {sum(feature_quality_report['Suggested_Action'].str.startswith('DROP'))} features.")
"""))

    return cells
