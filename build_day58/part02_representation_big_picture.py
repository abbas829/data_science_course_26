"""
part02_representation_big_picture.py
PART 2 — Feature Representation: The Big Picture
Taxonomy, Representational Forms, Worked Comparative Examples, and Model Considerations
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Taxonomy of Feature Representations
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 2 — Feature Representation: The Big Picture

---

## 1. The Core Taxonomy of Representations

In applied machine learning, features are not static attributes inherited passively from databases; they are **mathematical representations** designed to expose underlying signal to specific optimization algorithms.

The fundamental taxonomy comprises seven distinct levels of representation:

```
Raw Signal ---> Engineered Feature ---> Transformed Feature ---> Encoded Feature
                                                                        |
                                                                        v
   Learned Representation <--- Extracted Feature <--- Selected Feature
```

### 1.1 Definitions and Mathematical Distinctions

1. **Raw Features ($x_{\text{raw}}$):**
   - The direct measurements as captured by the upstream source system (e.g., database timestamp string `'2026-10-12 14:22:01'`, user text memo `'wire transfer urgent'`, raw transaction value in cents `$45000`, raw merchant ID `'M_90123'`).
   - *Limitation:* Rarely directly consumable by statistical models without encoding, standardization, or type conversion.

2. **Engineered Features ($g(x_{\text{raw}})$):**
   - New semantic variables constructed via domain knowledge, business logic, or functional relationships across multiple raw columns.
   - *Examples:* Spend velocity $\frac{\text{amount}}{\text{days since registration} + 1}$, deviation from personal mean $\frac{x_i - \bar{x}_{\text{cust}}}{\sigma_{\text{cust}}}$, cyclical time features $\sin(2\pi \cdot \text{hour}/24)$.
   - *Purpose:* Infuses domain expertise and structural priors into the feature space.

3. **Transformed Features ($T(x)$):**
   - Monotonic or continuous mathematical mappings applied to numerical features to alter their distributional properties without changing their fundamental semantic identity.
   - *Examples:* Logarithmic mapping $\log(1 + x)$, Box-Cox / Yeo-Johnson power transformations, rank percentiles, quantile mappings to uniform or standard normal distributions.
   - *Purpose:* Stabilizes variance, compresses long tails, reduces outlier leverage, and satisfies linearity / homoscedasticity assumptions in parametric estimators.

4. **Encoded Features ($E(c)$):**
   - Mappings that translate qualitative, nominal, or ordinal categorical tokens into numerical vectors or scalar statistics.
   - *Examples:* One-hot vectors $\mathbf{e}_k$, frequency encoding $\frac{\text{count}(c)}{N}$, out-of-fold target encoding $\mathbb{E}[y \mid c]$.
   - *Purpose:* Enables linear algebra operations on non-numerical sets while managing cardinality.

5. **Selected Features ($X_{S} \subset X$):**
   - A strict subset of the existing candidate feature pool retained by filtering out constant, redundant, collinear, or uninformative variables.
   - *Examples:* Variance thresholding, Mutual Information top-k, Lasso ($L_1$) non-zero weights.
   - *Key Property:* Preserves the original identities and semantic interpretability of the retained features.

6. **Extracted Features ($Z = f(X)$):**
   - New synthetic continuous variables constructed by projecting the original feature space onto an orthogonal or lower-dimensional manifold.
   - *Examples:* Principal Component Analysis (PCA) linear projections $\mathbf{z} = \mathbf{W}^T (\mathbf{x} - \boldsymbol{\mu})$, TruncatedSVD for sparse document matrices.
   - *Trade-off:* Maximizes variance retention or compression, but obliterates direct individual feature interpretability.

7. **Learned Representations ($\mathbf{h} = \phi_\theta(x)$):**
   - Dense latent continuous vectors optimized end-to-end via gradient descent using deep neural networks or self-supervised models.
   - *Examples:* Word2Vec / BERT embeddings for transaction memos, Entity Embeddings (Guo & Berkhahn, 2016) for categorical merchant IDs, Graph Neural Network node embeddings for transaction networks.
   - *Advantage:* Highly compact and expressive, but requires extensive training data, compute, and specialized serving pipelines.

---

## 2. Why One Size Does Not Fit All: Model-Specific Representational Needs

Different machine learning algorithms perceive feature representations through entirely distinct mathematical lenses:

| Model Family | Sensitivity to Skew / Outliers | Need for Standard Scaling | Sensitivity to Collinearity | Ability to Capture Non-linear Interactions |
| :--- | :--- | :--- | :--- | :--- |
| **Linear / Logistic Regression** | **Extreme:** Outliers exert massive leverage on gradient and loss. | **Mandatory:** Unscaled features distort regularization penalties ($L_1/L_2$). | **Extreme:** Collinearity inflates variance of weights and destabilizes interpretation. | **Zero:** Must be explicitly engineered via cross-products and non-linear transforms. |
| **Tree-Based Ensembles (GBDT, RF)** | **Invariant:** Monotonic transformations do not change optimal split rank. | **None:** Split thresholds operate purely on monotonic coordinate ordering. | **Low (for prediction):** Trees pick one of correlated features; feature importance may split. | **High:** Recursively partitions feature space to capture step-wise interactions. |
| **Distance-Based (k-NN, SVM)** | **High:** Outliers distort Euclidean or Manhattan distance metrics. | **Mandatory:** Larger scale features completely dominate distance computations. | **Moderate:** Correlated axes overweight the underlying shared dimension. | **Moderate:** Kernel methods project, but k-NN relies purely on metric space. |
| **Neural Networks (MLP)** | **High:** Outliers cause exploding gradients and dead activation units. | **Mandatory:** Weights require zero-centered, unit-variance inputs for stable convergence. | **Moderate:** Can learn to ignore, but redundant features slow down training. | **High:** Learns complex non-linear combinations through stacked non-linear layers. |
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Comparative Worked Examples of Representations
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =============================================================================
# WORKED COMPARATIVE EXAMPLES: HOW REPRESENTATIONS TRANSFORM DATA
# =============================================================================

# Example 1: Raw Income vs. Log-Transformed Income
raw_incomes = rng.lognormal(mean=10.5, sigma=1.2, size=1000) # Heavy-tailed distribution
log_incomes = np.log1p(raw_incomes)

print("--- Example 1: Income Representation ---")
print(f"Raw Income    : Mean=${raw_incomes.mean():,.2f} | Std=${raw_incomes.std():,.2f} | Skewness={stats.skew(raw_incomes):.2f}")
print(f"Log1p Income  : Mean={log_incomes.mean():.2f}       | Std={log_incomes.std():.2f}       | Skewness={stats.skew(log_incomes):.2f}")

# Example 2: Continuous Age vs. Age Bands
sample_ages = np.array([19, 24, 32, 45, 62, 78])
age_bins = [0, 25, 40, 60, 100]
age_labels = ['<25', '25-40', '40-60', '60+']
binned_ages = pd.cut(sample_ages, bins=age_bins, labels=age_labels)
age_comp_df = pd.DataFrame({'Continuous_Age': sample_ages, 'Age_Band': binned_ages})

print("\n--- Example 2: Continuous Age vs. Binned Age Bands ---")
print(age_comp_df)

# Example 3: Categorical Variable vs. One-Hot Vector
payment_types = pd.Series(['Credit', 'Debit', 'Crypto', 'Debit', 'Credit'])
ohe_dummies = pd.get_dummies(payment_types, prefix='pay', dtype=int)

print("\n--- Example 3: Categorical vs. One-Hot Encoding ---")
print(pd.concat([payment_types.rename('Raw_Category'), ohe_dummies], axis=1))

# Example 4: Raw Text Description vs. TF-IDF Representation
sample_memos = [
    "urgent wire transfer overseas funds",
    "routine grocery store purchase market",
    "urgent account verification wire transfer",
    "coffee shop morning latte"
]
tfidf_toy = TfidfVectorizer(max_features=5)
tfidf_toy_matrix = tfidf_toy.fit_transform(sample_memos)
tfidf_toy_df = pd.DataFrame(
    tfidf_toy_matrix.toarray(),
    columns=tfidf_toy.get_feature_names_out(),
    index=[f"Doc_{i+1}" for i in range(len(sample_memos))]
)

print("\n--- Example 4: Raw Text vs. TF-IDF Vectors ---")
print("Vocabulary:", tfidf_toy.get_feature_names_out())
print(tfidf_toy_df.round(3))

# Example 5: Original Numerical Features vs. Principal Components
X_toy_num = np.column_stack([
    rng.normal(100, 15, 200),
    rng.normal(50, 10, 200)
])
# Induce strong collinearity in second variable
X_toy_num[:, 1] += 0.85 * X_toy_num[:, 0]

pca_toy = PCA(n_components=2)
X_pca_toy = pca_toy.fit_transform(StandardScaler().fit_transform(X_toy_num))

print("\n--- Example 5: Original Correlated Features vs. Principal Components ---")
print(f"Original Correlation : r = {np.corrcoef(X_toy_num[:, 0], X_toy_num[:, 1])[0, 1]:.3f}")
print(f"PCA Component 1 Variance Explained : {pca_toy.explained_variance_ratio_[0]*100:.2f}%")
print(f"PCA Component 2 Variance Explained : {pca_toy.explained_variance_ratio_[1]*100:.2f}%")
print(f"PCA Components Correlation          : r = {np.corrcoef(X_pca_toy[:, 0], X_pca_toy[:, 1])[0, 1]:.3e} (Orthogonal)")
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Visualizing Distributions of Representations (Own Figures)
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# =============================================================================
# VISUALIZING REPRESENTATIONAL IMPACT: STANDALONE FIGURES
# (Adhering to rule: Each chart has its own figure, no subplots, default styles)
# =============================================================================

# Chart 1: Raw Income Distribution (Positive Skew & Extreme Tail)
plt.figure(figsize=(8, 5))
plt.hist(raw_incomes, bins=50)
plt.title("Distribution of Raw Annual Income (Extreme Right Skew)")
plt.xlabel("Raw Income ($)")
plt.ylabel("Frequency")
plt.show()

# Chart 2: Log-Transformed Income Distribution (Symmetric Bell Shape)
plt.figure(figsize=(8, 5))
plt.hist(log_incomes, bins=50)
plt.title("Distribution of Log1p-Transformed Annual Income (Normalized)")
plt.xlabel("log(1 + Income)")
plt.ylabel("Frequency")
plt.show()

# Chart 3: Original Correlated Bivariate Features
plt.figure(figsize=(8, 5))
plt.scatter(X_toy_num[:, 0], X_toy_num[:, 1], alpha=0.6)
plt.title("Original Feature Space (Strong Multicollinearity, r ~ 0.94)")
plt.xlabel("Original Feature X1")
plt.ylabel("Original Feature X2")
plt.show()

# Chart 4: PCA Transformed Uncorrelated Latent Projections
plt.figure(figsize=(8, 5))
plt.scatter(X_pca_toy[:, 0], X_pca_toy[:, 1], alpha=0.6)
plt.title("PCA Feature Space (Orthogonalized Principal Components, r = 0.0)")
plt.xlabel("Principal Component 1 (Major Variance Axis)")
plt.ylabel("Principal Component 2 (Residual Orthogonal Axis)")
plt.show()
"""))

    return cells
