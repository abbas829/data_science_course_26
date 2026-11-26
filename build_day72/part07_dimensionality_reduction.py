"""part07_dimensionality_reduction.py
Week 11 Day 72 - Part 07:
Section 8: Dimensionality Reduction:
8.1 Mathematical Foundations of Dimensionality Reduction
8.2 Principal Component Analysis (Derivation, Covariance & Scree Plot)
8.3 PCA for Classification
8.4 PCA for Regression
8.5 Truncated SVD for Sparse High-Dimensional Matrices
8.6 Non-Linear Manifold Projections (t-SNE & UMAP Insights)
8.7 Selecting Component Counts via Validation
Code Cell 08: PCA Scree Plot, Reconstruction Error & Modeling Impact
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 8 Theory
    md_sec8 = r"""# Section 8 — Dimensionality Reduction

High-dimensional datasets frequently suffer from the **curse of dimensionality**: volume grows exponentially with dimension, distance metrics become equidistant, and models require exponentially more samples to avoid overfitting.

---

## 8.1 Feature Selection versus Feature Extraction

```
+----------------------------------------------------------------------------------------------------+
|                               SELECTION VERSUS EXTRACTION                                          |
+----------------------------------------------------------------------------------------------------+
| Dimension           Feature Selection                         Feature Extraction (PCA / SVD)       |
+----------------------------------------------------------------------------------------------------+
| Transformation      Subset: X[:, [1, 4, 7]]                   Linear Projection: Z = X * W         |
| Interpretability    Preserved (Original feature names remain) Lost (Linear combinations of all x)  |
| Information Loss    Discards unselected features entirely     Preserves maximum global variance    |
| Collinearity        Solves by dropping redundant columns      Solves by constructing orthogonal axes|
+----------------------------------------------------------------------------------------------------+
```

---

## 8.2 Principal Component Analysis: Mathematical Derivation

Let $\mathbf{X} \in \mathbb{R}^{N \times p}$ be a standardized, zero-mean feature matrix ($\mathbb{E}[x_j] = 0, \text{Var}(x_j) = 1$). We seek a unit-length projection vector $\mathbf{w}_1 \in \mathbb{R}^p$ ($\|\mathbf{w}_1\|_2 = 1$) such that the variance of the projected data $\mathbf{z}_1 = \mathbf{X} \mathbf{w}_1$ is maximized:

$$
\max_{\mathbf{w}_1} \operatorname{Var}(\mathbf{X} \mathbf{w}_1) = \max_{\mathbf{w}_1} \frac{1}{N} (\mathbf{X} \mathbf{w}_1)^T (\mathbf{X} \mathbf{w}_1) = \max_{\mathbf{w}_1} \mathbf{w}_1^T \left( \frac{1}{N} \mathbf{X}^T \mathbf{X} \right) \mathbf{w}_1 = \max_{\mathbf{w}_1} \mathbf{w}_1^T \mathbf{\Sigma} \mathbf{w}_1
$$

Subject to $\mathbf{w}_1^T \mathbf{w}_1 = 1$. Forming the Lagrangian:

$$
\mathcal{L}(\mathbf{w}_1, \lambda) = \mathbf{w}_1^T \mathbf{\Sigma} \mathbf{w}_1 - \lambda (\mathbf{w}_1^T \mathbf{w}_1 - 1)
$$

Setting the gradient $\nabla_{\mathbf{w}_1} \mathcal{L} = \mathbf{0}$:

$$
2 \mathbf{\Sigma} \mathbf{w}_1 - 2 \lambda \mathbf{w}_1 = \mathbf{0} \implies \mathbf{\Sigma} \mathbf{w}_1 = \lambda \mathbf{w}_1
$$

### Fundamental Properties of PCA:
1. **Eigenvectors as Principal Axes:** The projection vectors $\mathbf{w}_k$ are the orthonormal eigenvectors of the sample covariance matrix $\mathbf{\Sigma}$.
2. **Eigenvalues as Explained Variance:** The eigenvalue $\lambda_k$ equals the variance captured along the $k$-th principal component.
3. **Mutual Orthogonality:** $\mathbf{w}_j^T \mathbf{w}_k = 0$ for all $j \ne k$. The resulting features $\mathbf{z}_1, \mathbf{z}_2, \dots$ are completely uncorrelated ($\operatorname{Cov}(\mathbf{z}_j, \mathbf{z}_k) = 0$).
4. **Reconstruction Error:** The mean squared error incurred by truncating to $K$ components:
   $$
   \text{MSE}_{\text{recon}} = \frac{1}{N} \|\mathbf{X} - \mathbf{Z}_K \mathbf{W}_K^T\|_F^2 = \sum_{j = K+1}^p \lambda_j
   $$

---

## 8.3 Truncated SVD for Sparse Matrices

Standard PCA requires explicit mean-centering ($\mathbf{X} - \boldsymbol{\mu}$), which converts sparse matrices (e.g. TF-IDF text features or high-cardinality one-hot encodings) into dense matrices, immediately overflowing RAM.
- **Truncated SVD:** Computes the Singular Value Decomposition $\mathbf{X} \approx \mathbf{U}_K \mathbf{\Sigma}_K \mathbf{V}_K^T$ directly on sparse scipy matrices without mean-centering, making it the industry standard for text and categorical embeddings.

---

## 8.4 Non-Linear Manifold Projections: t-SNE & UMAP Insights

- **t-SNE & UMAP:** Non-linear dimensionality reduction algorithms designed to preserve local neighborhood topologies for 2D/3D human visualization.
- **Why NOT for Supervised Prediction:**
  - They lack a stable out-of-sample projection mapping for new test data.
  - They distort global distances and densities.
  - Embedding dimensions are non-convex and sensitive to random initialization.

---

## 8.5 Choosing Component Counts via Validation

> [!IMPORTANT]
> **The 95% Explained Variance Trap:**  
> Retaining components that capture $95\%$ of total variance does not guarantee optimal predictive performance. PCA is **unsupervised**: directions of high variance can represent high-magnitude noise, while subtle low-variance directions may contain the critical target signal! The optimal component count $K^*$ must always be tuned against cross-validation performance.
"""
    cells.append(("markdown", md_sec8))

    # Code Cell 8: PCA Scree Plot, Reconstruction Error & Modeling Impact
    code_pca_bench = """# Code Cell 08: PCA Scree Plot, Reconstruction Error & Modeling Impact
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

# Extract numerical features from Churn Dataset
num_churn_cols = ['cust_age', 'tenure_months', 'support_complaints']
X_pca_raw = df_churn[num_churn_cols].dropna().values
y_pca_target = df_churn.loc[df_churn[num_churn_cols].dropna().index, 'churn'].values

# Standardize before PCA
scaler = StandardScaler()
X_pca_scaled = scaler.fit_transform(X_pca_raw)

# Fit Full PCA
pca_full = PCA()
X_pcs = pca_full.fit_transform(X_pca_scaled)

explained_var = pca_full.explained_variance_ratio_
cum_var = np.cumsum(explained_var)

print("=" * 85)
print("PRINCIPAL COMPONENT ANALYSIS (PCA) AUDIT")
print("=" * 85)
for i, (ev, cv) in enumerate(zip(explained_var, cum_var), 1):
    print(f"Principal Component {i}: Explained Variance = {ev*100:.2f}% | Cumulative Variance = {cv*100:.2f}%")
print("-" * 85)

# Calculate Reconstruction Error across Component Counts K
recon_errors = []
for k in range(1, len(num_churn_cols) + 1):
    pca_k = PCA(n_components=k)
    X_k = pca_k.fit_transform(X_pca_scaled)
    X_recon = pca_k.inverse_transform(X_k)
    mse_recon = np.mean((X_pca_scaled - X_recon) ** 2)
    recon_errors.append(mse_recon)
    print(f"Reconstruction MSE with K = {k} Component(s): {mse_recon:.6f}")

print("-" * 85)

# Classification Performance: Raw Standardized vs. PCA Components
cv_clf = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
score_raw = cross_val_score(RidgeClassifier(), X_pca_scaled, y_pca_target, cv=cv_clf, scoring='roc_auc')
score_pca2 = cross_val_score(Pipeline([('pca', PCA(n_components=2)), ('clf', RidgeClassifier())]), X_pca_scaled, y_pca_target, cv=cv_clf, scoring='roc_auc')

print("Supervised Classification Impact (Ridge Classifier):")
print(f"  All 3 Raw Standardized Features: Mean ROC-AUC = {np.mean(score_raw):.4f}")
print(f"  2 Orthogonal PCA Components:     Mean ROC-AUC = {np.mean(score_pca2):.4f}")
print("=" * 85)

# Scree Plot (One chart per figure)
fig_pca, ax_pca = plt.subplots(figsize=(7, 4.5))
ax_pca.plot(range(1, len(explained_var) + 1), cum_var * 100, 'bo-', linewidth=2, markersize=8)
ax_pca.axhline(90, color='r', linestyle='--', label='90% Variance Threshold')
ax_pca.set_title("PCA Scree Plot: Cumulative Explained Variance")
ax_pca.set_xlabel("Number of Principal Components")
ax_pca.set_ylabel("Cumulative Explained Variance (%)")
ax_pca.set_xticks(range(1, len(explained_var) + 1))
ax_pca.grid(True, alpha=0.3)
ax_pca.legend(loc='lower right')
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_pca_bench))

    return cells
