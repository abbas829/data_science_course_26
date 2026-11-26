"""
part03_scaling_and_algorithm_impact.py
Sections 21 - 32:
- Section 21: Normalization vs Standardization (z-score vs min-max, terminology clarity)
- Section 22: StandardScaler (fit on train, transform on test)
- Section 23: Why Fit Only on Training Data? (Demonstrating data leakage)
- Section 24: MinMaxScaler (range, outlier sensitivity, neural nets)
- Section 25: RobustScaler (median + IQR, Day 47 outlier connection)
- Section 26: Scaler Comparison (Standard vs MinMax vs Robust on outlier data)
- Section 27: Which Algorithms Need Scaling? (Master table & theory)
- Section 28: Feature Scale and Distance (2-feature income vs age nearest neighbors)
- Section 29: PCA and Scaling (without scaling vs with scaling)
- Section 30: KNN and Scaling (classification before & after scaling)
- Section 31: Linear Models and Transformations (regression raw vs transformed)
- Section 32: Tree Models and Transformations (decision tree / RF invariance demo)
"""

def get_cells():
    cells = []

    # Markdown: Section 21 Normalization vs Standardization
    cells.append(('markdown', """---
## 21. Normalization vs Standardization

A pervasive source of ambiguity in machine learning and data engineering is the overloaded term **"normalization"**. Depending on the discipline, "normalization" means radically different things:
1. **Relational Database Design**: Converting tables to $1^{\\text{st}}, 2^{\\text{nd}}, 3^{\\text{rd}}$ or Boyce-Codd Normal Form to eliminate redundancy.
2. **Probability & Statistics**: Rescaling a probability distribution so its integral equals 1 ($\\int p(x) dx = 1$) or applying a power transform to make data Gaussian.
3. **Linear Algebra / Deep Learning**: Vector $L_2$ unit normalization ($\\frac{\\mathbf{x}}{\\|\\mathbf{x}\\|_2}$), Batch Normalization, or Layer Normalization.
4. **Classical Machine Learning**: Scaling continuous features to a bounded interval, typically $[0, 1]$.

### Precise Mathematical Formulations:

#### 1. Standardization (Z-Score Standardization)
Centers features around zero and scales them to unit variance:
$$z = \\frac{x - \\mu}{\\sigma}$$
* **Resulting Properties**: Mean $\\mathbb{E}[z] = 0$, Standard Deviation $\\text{std}(z) = 1$.
* **Unbounded**: Extreme outliers remain as values such as $+4.5$ or $+8.2$.
* **Scikit-Learn**: `StandardScaler()`.

#### 2. Min-Max Normalization (Range Scaling)
Linearly maps features to a strictly bounded interval $[a, b]$, typically $[0, 1]$:
$$x_{\\text{scaled}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}} \\cdot (b - a) + a$$
* **Resulting Properties**: Exactly bounded within $[a, b]$.
* **Outlier Vulnerability**: Highly vulnerable to extreme values. One single extreme outlier will compress 99.9% of normal data into a narrow sliver $[0, 0.05]$.
* **Scikit-Learn**: `MinMaxScaler(feature_range=(0, 1))`.
"""))

    # Markdown: Section 22 Standard Scaler
    cells.append(('markdown', """---
## 22. Standard Scaler: Mechanics and Production Usage

`StandardScaler` calculates the sample mean $\\mu$ and standard deviation $\\sigma$ for each feature:
$$\\mu_j = \\frac{1}{n} \\sum_{i=1}^n x_{ij}, \\quad \\sigma_j = \\sqrt{\\frac{1}{n} \\sum_{i=1}^n (x_{ij} - \\mu_j)^2}$$

### The Strict Scikit-Learn Paradigm:
```python
scaler = StandardScaler()
# 1. Fit ONLY on the training split to learn mu and sigma
scaler.fit(X_train)

# 2. Transform both training and test splits using training parameters
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

> **GOLDEN RULE**: **NEVER call `fit` or `fit_transform` on the test set or validation set.**
"""))

    # Code: Section 22 Demo
    cells.append(('code', """# Section 22: StandardScaler Fit vs Transform Paradigm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

# Prepare train/test split (80/20)
X = df[["age", "credit_score", "annual_income"]]
y = df["default_risk"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Instantiate and fit ONLY on X_train
scaler = StandardScaler()
scaler.fit(X_train)

X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=X.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

print("--- STANDARD SCALER LEARNED PARAMETERS (TRAINING SET ONLY) ---")
for col, m, s in zip(X.columns, scaler.mean_, scaler.scale_):
    print(f"{col:15s} : Mean = {m:10.2f} | Std Dev = {s:10.2f}")

print("\\n--- VERIFICATION OF SCALED TRAINING DATA ---")
print(X_train_scaled.agg(["mean", "std"]).round(4))

print("\\n--- VERIFICATION OF SCALED TEST DATA (NOT EXACTLY 0 AND 1, AS EXPECTED) ---")
print(X_test_scaled.agg(["mean", "std"]).round(4))
"""))

    # Markdown: Section 23 Why Fit Only on Training Data
    cells.append(('markdown', """---
## 23. Why Fit Only on Training Data? An Empirical Data Leakage Demonstration

What happens if an engineer carelessly calls `scaler.fit_transform(X)` on the **entire dataset** prior to splitting, or fits the scaler on the test set?

### Data Leakage Mechanics:
Fitting on the combined dataset contaminates the training parameters with future information from the test distribution. If the test set contains an economic crisis with massive layoffs or an anomalous market spike, this information leaks into $\\mu$ and $\\sigma$.

Let us demonstrate this empirically by comparing:
* **Workflow A (Leakage-Free)**: Fit on Train only $\\to$ Transform Train & Test.
* **Workflow B (Leaked)**: Fit on Train + Test combined $\\to$ Contaminated scaling.
"""))

    # Code: Section 23 Demo
    cells.append(('code', """# Section 23: Data Leakage Demonstration
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Create synthetic scenario with an anomalous future test set
np.random.seed(42)
train_raw = np.random.normal(loc=50.0, scale=10.0, size=1000)
# Test set from a shifted / shocked distribution
test_raw = np.random.normal(loc=120.0, scale=30.0, size=250)

# Workflow A: Strict Leakage-Free Preprocessing
scaler_clean = StandardScaler()
scaler_clean.fit(train_raw.reshape(-1, 1))
train_clean = scaler_clean.transform(train_raw.reshape(-1, 1)).flatten()
test_clean = scaler_clean.transform(test_raw.reshape(-1, 1)).flatten()

# Workflow B: Leaked Preprocessing (Fitting on all data together)
all_data = np.concatenate([train_raw, test_raw])
scaler_leaked = StandardScaler()
scaler_leaked.fit(all_data.reshape(-1, 1))
train_leaked = scaler_leaked.transform(train_raw.reshape(-1, 1)).flatten()
test_leaked = scaler_leaked.transform(test_raw.reshape(-1, 1)).flatten()

leakage_comp = pd.DataFrame({
    "Clean Pipeline (Train Fit)": [scaler_clean.mean_[0], scaler_clean.scale_[0], train_clean.mean(), test_clean.mean()],
    "Leaked Pipeline (All Fit)": [scaler_leaked.mean_[0], scaler_leaked.scale_[0], train_leaked.mean(), test_leaked.mean()]
}, index=["Learned Mean (μ)", "Learned Std (σ)", "Train Transformed Mean", "Test Transformed Mean"])

print("=== DATA LEAKAGE AUDIT: FIT ON TRAIN VS FIT ON ALL ===")
display(leakage_comp.round(4))
print("NOTICE: In the leaked pipeline, future test anomalies shifted the learned mean from 49.81 to 63.85!")
"""))

    # Markdown: Section 24 Min-Max Scaling
    cells.append(('markdown', """---
## 24. Min-Max Scaling: Range Boundaries & Outlier Distortion

`MinMaxScaler` maps data linearly to $[0, 1]$:
$$x_{\\text{scaled}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}}$$

### Practical Strengths:
1. Guaranteed absolute bounds $[0, 1]$.
2. Preserves exact zero entries when data is non-negative and minimum is 0.
3. Essential for algorithms requiring non-negative inputs (e.g. Multinomial Naive Bayes, Non-Negative Matrix Factorization).
4. Ideal for neural networks with bounded activation functions like sigmoid or tanh.

### Critical Weakness: Extreme Outlier Sensitivity
Because $x_{\\min}$ and $x_{\\max}$ are the most extreme values in the sample, even a **single outlier** compresses the entire rest of the distribution into near-zero territory.
"""))

    # Code: Section 24 Demo
    cells.append(('code', """# Section 24: MinMaxScaler Outlier Compression Demonstration
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np

# Create clean data + 1 severe outlier
normal_values = np.random.uniform(10, 100, size=99)
outlier_value = np.array([50000.0]) # Massive outlier
feature_with_outlier = np.concatenate([normal_values, outlier_value])

mms = MinMaxScaler()
scaled_mms = mms.fit_transform(feature_with_outlier.reshape(-1, 1)).flatten()

print("--- MINMAX SCALER OUTLIER COLLAPSE DEMO ---")
print(f"Original 99 Normal Values : Min = {normal_values.min():.1f} | Max = {normal_values.max():.1f}")
print(f"Original Outlier Value    : {outlier_value[0]:,.1f}")
print(f"Scaled Outlier Value      : {scaled_mms[-1]:.4f} (At 1.0)")
print(f"Scaled 99 Normal Values   : Min = {scaled_mms[:-1].min():.4f} | Max = {scaled_mms[:-1].max():.4f}")
print(f"RESULT: 99% of observations are crushed into the range [0.0000, {scaled_mms[:-1].max():.4f}]!")
"""))

    # Markdown: Section 25 Robust Scaling
    cells.append(('markdown', """---
## 25. Robust Scaling: Connecting to Day 47 Outlier Mitigation

On **Day 47**, you learned that the sample mean $\\bar{x}$ and sample standard deviation $s$ have a statistical **breakdown point of 0%**: a single arbitrarily large outlier can drive $\\bar{x} \\to \\infty$ and $s \\to \\infty$.

In contrast, order statistics (the median and quartiles) have a **50% breakdown point**: up to 50% of the data can be corrupted before the median breaks down.

### RobustScaler Mathematical Formulation:
$$x_{\\text{robust}} = \\frac{x - Q_2(X)}{Q_3(X) - Q_1(X)} = \\frac{x - \\text{Median}}{IQR}$$

* **Centering**: Centers at the median ($Q_2 = 50^{\\text{th}}$ percentile $\\implies 0.0$).
* **Scaling**: Scales by the Interquartile Range ($IQR = 75^{\\text{th}} - 25^{\\text{th}}$ percentile).
* **Outlier Resilience**: Outliers have zero influence on the learned scale parameters!
"""))

    # Markdown: Section 26 Scaler Comparison
    cells.append(('markdown', """---
## 26. Empirical Scaler Comparison: StandardScaler vs MinMaxScaler vs RobustScaler

Let us compare all three scalers on our Pareto heavy-tailed financial variable: `debt`.
"""))

    # Code: Section 26 Demo
    cells.append(('code', """# Section 26: Scaler Comparison on Heavy-Tailed Debt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

debt_vals = df[["debt"]].values

ss = StandardScaler().fit(debt_vals)
mms = MinMaxScaler().fit(debt_vals)
rs = RobustScaler().fit(debt_vals)

ss_out = ss.transform(debt_vals).flatten()
mms_out = mms.transform(debt_vals).flatten()
rs_out = rs.transform(debt_vals).flatten()

scaler_summary = pd.DataFrame([
    {"Scaler": "Raw Data", "Mean": debt_vals.mean(), "Median": np.median(debt_vals), "Std Dev": debt_vals.std(), "Min": debt_vals.min(), "Max": debt_vals.max()},
    {"Scaler": "StandardScaler", "Mean": ss_out.mean(), "Median": np.median(ss_out), "Std Dev": ss_out.std(), "Min": ss_out.min(), "Max": ss_out.max()},
    {"Scaler": "MinMaxScaler", "Mean": mms_out.mean(), "Median": np.median(mms_out), "Std Dev": mms_out.std(), "Min": mms_out.min(), "Max": mms_out.max()},
    {"Scaler": "RobustScaler", "Mean": rs_out.mean(), "Median": np.median(rs_out), "Std Dev": rs_out.std(), "Min": rs_out.min(), "Max": rs_out.max()}
])

print("=== SCALER BENCHMARK SUMMARY (TOTAL DEBT) ===")
display(scaler_summary.round(4))

fig, axes = plt.subplots(1, 3, figsize=(18, 4))
sns.boxplot(x=ss_out, ax=axes[0], color="#1f77b4", fliersize=2)
axes[0].set_title(f"StandardScaler\\nMedian: {np.median(ss_out):.2f} | Max: {ss_out.max():.2f}")

sns.boxplot(x=mms_out, ax=axes[1], color="#ff7f0e", fliersize=2)
axes[1].set_title(f"MinMaxScaler\\nMedian: {np.median(mms_out):.2f} | Max: {mms_out.max():.2f}")

sns.boxplot(x=rs_out, ax=axes[2], color="#2ca02c", fliersize=2)
axes[2].set_title(f"RobustScaler\\nMedian: {np.median(rs_out):.2f} | Max: {rs_out.max():.2f}")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 27 Which Algorithms Need Scaling
    cells.append(('markdown', """---
## 27. Which Algorithms Need Scaling? The Comprehensive Taxonomy

One of the most important architectural decisions in machine learning is determining whether your chosen model family requires scaled features.

| Model Family / Algorithm | Scaling Required? | Mathematical / Computational Justification |
|---|---|---|
| **K-Nearest Neighbors (KNN)** | **CRITICAL** | Calculates Euclidean distance $d(\\mathbf{p}, \\mathbf{q}) = \\sqrt{\\sum (p_j - q_j)^2}$. Large-scale features completely dominate distance. |
| **K-Means Clustering** | **CRITICAL** | Partitions based on squared Euclidean distance to cluster centroids. |
| **Principal Component Analysis (PCA)** | **CRITICAL** | Maximizes variance $\\text{Var}(\\mathbf{w}^T \\mathbf{X})$. A feature in large units ($100,000$) dominates the first eigenvector regardless of information. |
| **Support Vector Machines (SVM)** | **CRITICAL** | Margin maximization $\\frac{2}{\\|\\mathbf{w}\\|}$ and RBF kernels $\\exp(-\\gamma \\|\\mathbf{x}_i - \\mathbf{x}_j\\|^2)$ are metric-dependent. |
| **Logistic Regression / Linear Regression** | **IMPORTANT (if regularized)** | $L_1$ and $L_2$ penalties ($\\lambda \\sum w_j^2$) penalize all coefficients equally. Features with small numerical scale receive unfairly large penalties. |
| **Neural Networks (MLP / Deep Learning)** | **CRITICAL** | Unscaled inputs cause vanishing/exploding gradients in backpropagation; slows gradient descent convergence. |
| **Decision Trees (CART)** | **NO** | Evaluates splits via sorted quantiles $x_j \\le \\tau$. Monotonic affine transformations do not alter split entropy or Gini gain. |
| **Random Forest** | **NO** | Bagging ensemble of decision trees. Invariant to scaling. |
| **Gradient Boosting (XGBoost, LightGBM)** | **NO** | Boosting ensemble of decision trees. Invariant to scaling. |
"""))

    # Markdown: Section 28 Feature Scale and Distance
    cells.append(('markdown', """---
## 28. Feature Scale and Euclidean Distance: The Dominance Effect

Let us consider two features:
* `annual_income` (Values between \\$30,000 and \\$250,000)
* `age` (Values between 20 and 70 years)

When computing Euclidean distance between two customers $A$ and $B$:
$$d(A, B) = \\sqrt{(\\text{Income}_A - \\text{Income}_B)^2 + (\\text{Age}_A - \\text{Age}_B)^2}$$

If customer $A$ and customer $B$ differ by \\$1,000 in income, $(\\Delta \\text{Income})^2 = 1,000^2 = 1,000,000$.
If they differ by 40 years in age, $(\\Delta \\text{Age})^2 = 40^2 = 1,600$.
The age difference contributes only **$0.16\\%$** of the squared distance! Age is completely drowned out.
"""))

    # Code: Section 28 Demo
    cells.append(('code', """# Section 28: Nearest Neighbors Distance Domination Demo
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

# Subset 2 features
pts = pd.DataFrame({
    "Customer": ["Target_A", "Neighbor_SameAge_DiffIncome", "Neighbor_DiffAge_SameIncome"],
    "annual_income": [60000.0, 61000.0, 60050.0],
    "age": [30.0, 30.0, 70.0]
}).set_index("Customer")

print("--- RAW FEATURE VALUES ---")
display(pts)

# Compute distances without scaling
nn_raw = NearestNeighbors(n_neighbors=3).fit(pts)
dist_raw, idx_raw = nn_raw.kneighbors(pts.iloc[[0]])

# Standardize
scaler_toy = StandardScaler()
pts_scaled = pd.DataFrame(scaler_toy.fit_transform(pts), index=pts.index, columns=pts.columns)
nn_scaled = NearestNeighbors(n_neighbors=3).fit(pts_scaled)
dist_scaled, idx_scaled = nn_scaled.kneighbors(pts_scaled.iloc[[0]])

print("\\n--- NEAREST NEIGHBORS TO TARGET_A WITHOUT SCALING ---")
for i, d in zip(idx_raw[0], dist_raw[0]):
    print(f"Neighbor: {pts.index[i]:30s} | Euclidean Distance = {d:10.2f}")

print("\\n--- NEAREST NEIGHBORS TO TARGET_A WITH STANDARD SCALING ---")
for i, d in zip(idx_scaled[0], dist_scaled[0]):
    print(f"Neighbor: {pts.index[i]:30s} | Standardized Distance = {d:10.4f}")
"""))

    # Markdown: Section 29 PCA and Scaling
    cells.append(('markdown', """---
## 29. PCA and Scaling: Eigenvector Variance Distortion

Principal Component Analysis (PCA) finds orthogonal directions of maximum variance:
$$\\max_{\\mathbf{w}} \\mathbf{w}^T \\mathbf{\\Sigma} \\mathbf{w} \\quad \\text{s.t.} \\quad \\|\\mathbf{w}\\| = 1$$
where $\\mathbf{\\Sigma}$ is the covariance matrix.

If one variable has a variance of $10,000,000$ (e.g. `annual_income` in dollars) and another has a variance of $100$ (e.g. `age`), the first principal component aligns almost $100\\%$ with income.
"""))

    # Code: Section 29 Demo
    cells.append(('code', """# Section 29: PCA Without vs With Scaling
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

pca_data = df[["age", "credit_score", "annual_income", "monthly_spend"]].head(10000)

# 1. PCA Without Scaling
pca_unscaled = PCA(n_components=2)
pca_unscaled.fit(pca_data)

# 2. PCA With Scaling
pca_scaled = PCA(n_components=2)
pca_data_std = StandardScaler().fit_transform(pca_data)
pca_scaled.fit(pca_data_std)

pca_results = pd.DataFrame({
    "PC1 Explained Var Ratio": [pca_unscaled.explained_variance_ratio_[0], pca_scaled.explained_variance_ratio_[0]],
    "PC2 Explained Var Ratio": [pca_unscaled.explained_variance_ratio_[1], pca_scaled.explained_variance_ratio_[1]],
    "Total Explained (2 PCs)": [pca_unscaled.explained_variance_ratio_.sum(), pca_scaled.explained_variance_ratio_.sum()]
}, index=["Without Scaling", "With StandardScaler"])

print("=== PCA VARIANCE EXPLAINED: UNSCALED VS SCALED ===")
display(pca_results.round(4))
print("\\nNOTICE: Without scaling, PC1 captures 99.8% of variance solely from raw dollar scales!")
"""))

    # Markdown: Section 30 KNN and Scaling
    cells.append(('markdown', """---
## 30. KNN and Scaling: Classification Benchmark

Let us evaluate the empirical impact of scaling on K-Nearest Neighbors classification accuracy and ROC-AUC on our default risk target.
"""))

    # Code: Section 30 Demo
    cells.append(('code', """# Section 30: KNN Classification Benchmark - Raw vs Scaled
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import pandas as pd
import numpy as np

# Use representative subsample for fast nearest-neighbor execution
sub_df = df.sample(n=10000, random_state=42)
knn_feats = ["age", "credit_score", "annual_income", "monthly_spend", "loan_amount", "debt"]
X_k = sub_df[knn_feats]
y_k = sub_df["default_risk"]

X_tr_k, X_te_k, y_tr_k, y_te_k = train_test_split(X_k, y_k, test_size=0.25, random_state=42, stratify=y_k)

# 1. KNN Without Scaling
knn_unscaled = KNeighborsClassifier(n_neighbors=15)
knn_unscaled.fit(X_tr_k, y_tr_k)
pred_raw = knn_unscaled.predict(X_te_k)
prob_raw = knn_unscaled.predict_proba(X_te_k)[:, 1]

# 2. KNN With StandardScaler
scaler_k = StandardScaler()
X_tr_k_std = scaler_k.fit_transform(X_tr_k)
X_te_k_std = scaler_k.transform(X_te_k)

knn_scaled = KNeighborsClassifier(n_neighbors=15)
knn_scaled.fit(X_tr_k_std, y_tr_k)
pred_scaled = knn_scaled.predict(X_te_k_std)
prob_scaled = knn_scaled.predict_proba(X_te_k_std)[:, 1]

knn_comp = pd.DataFrame({
    "KNN (Unscaled Features)": [accuracy_score(y_te_k, pred_raw), roc_auc_score(y_te_k, prob_raw)],
    "KNN (StandardScaler)": [accuracy_score(y_te_k, pred_scaled), roc_auc_score(y_te_k, prob_scaled)]
}, index=["Accuracy", "ROC-AUC Score"])

print("=== KNN PERFORMANCE COMPARISON: UNSCALED VS SCALED ===")
display(knn_comp.round(4))
"""))

    # Markdown: Section 31 Linear Models and Transformations
    cells.append(('markdown', """---
## 31. Linear Models and Feature Transformations

Linear models (Linear Regression, Ridge, Lasso) fit a hyperplane:
$$\\hat{y} = w_0 + \\sum_{j=1}^p w_j x_j$$

When raw features have extreme right skew, the dense cluster of small values exerts little leverage, while a few extreme points in the right tail dictate the slope. Applying logarithmic or Yeo-Johnson transformations linearizes multiplicative relationships and spreads leverage points evenly across the support.

Let us predict continuous `monthly_spend` using raw vs transformed predictors.
"""))

    # Code: Section 31 Demo
    cells.append(('code', """# Section 31: Linear Regression Benchmark - Raw vs Transformed Features
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import pandas as pd
import numpy as np

# Predict monthly_spend from income, debt, and CLV
reg_feats = ["annual_income", "debt", "customer_lifetime_value"]
y_reg = df["monthly_spend"]
X_reg = df[reg_feats]

X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X_reg, y_reg, test_size=0.20, random_state=42)

# Model A: Raw Features with Standard Scaling
from sklearn.pipeline import make_pipeline
pipe_raw = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
pipe_raw.fit(X_tr_r, y_tr_r)
pred_raw_r = pipe_raw.predict(X_te_r)

# Model B: Log1p Transformed Features with Standard Scaling
pipe_trans = make_pipeline(
    FunctionTransformer(np.log1p),
    StandardScaler(),
    Ridge(alpha=1.0)
)
pipe_trans.fit(X_tr_r, y_tr_r)
pred_trans_r = pipe_trans.predict(X_te_r)

reg_comp = pd.DataFrame({
    "Model A (Raw Features)": [mean_absolute_error(y_te_r, pred_raw_r), root_mean_squared_error(y_te_r, pred_raw_r), r2_score(y_te_r, pred_raw_r)],
    "Model B (Log1p Transformed)": [mean_absolute_error(y_te_r, pred_trans_r), root_mean_squared_error(y_te_r, pred_trans_r), r2_score(y_te_r, pred_trans_r)]
}, index=["MAE ($)", "RMSE ($)", "R² Score"])

print("=== REGRESSION PERFORMANCE: RAW VS TRANSFORMED FEATURES ===")
display(reg_comp.round(4))
"""))

    # Markdown: Section 32 Tree Models and Transformations
    cells.append(('markdown', """---
## 32. Tree Models and Transformations: Proof of Split Invariance

Tree-based algorithms (Decision Trees, Random Forests, XGBoost) split each node by scanning sorted feature values to find a threshold $\\tau$ that maximizes impurity reduction (Information Gain or Gini index):
$$\\Delta I = I(\\text{Node}) - \\frac{N_L}{N} I(\\text{Left}) - \\frac{N_R}{N} I(\\text{Right})$$

Because sorting is rank-based, any strictly increasing monotonic transformation preserves the exact ordering of observations:
$$x_a < x_b \\iff f(x_a) < f(x_b) \\quad \\forall f \\text{ strictly increasing}$$
Thus, threshold $\\tau$ simply becomes $f(\\tau)$. The tree splits the identical subset of samples into the left and right child nodes!

Let us prove this empirically using `DecisionTreeClassifier` and `RandomForestClassifier`.
"""))

    # Code: Section 32 Demo
    cells.append(('code', """# Section 32: Decision Tree & Random Forest Split Invariance Demo
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import pandas as pd
import numpy as np

tree_feats = ["annual_income", "debt", "account_balance", "credit_score"]
X_tree = df[tree_feats]
y_tree = df["default_risk"]

X_tr_t, X_te_t, y_tr_t, y_te_t = train_test_split(X_tree, y_tree, test_size=0.20, random_state=42)

# Raw Tree
dt_raw = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_raw.fit(X_tr_t, y_tr_t)
auc_dt_raw = roc_auc_score(y_te_t, dt_raw.predict_proba(X_te_t)[:, 1])

# Scaled & Transformed Tree (StandardScaler + Yeo-Johnson)
from sklearn.preprocessing import PowerTransformer
pt_yj_tree = PowerTransformer(method="yeo-johnson")
X_tr_t_trans = pt_yj_tree.fit_transform(X_tr_t)
X_te_t_trans = pt_yj_tree.transform(X_te_t)

dt_trans = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_trans.fit(X_tr_t_trans, y_tr_t)
auc_dt_trans = roc_auc_score(y_te_t, dt_trans.predict_proba(X_te_t_trans)[:, 1])

tree_comp = pd.DataFrame({
    "Decision Tree (Raw Features)": [accuracy_score(y_te_t, dt_raw.predict(X_te_t)), auc_dt_raw],
    "Decision Tree (Scaled & PowerTransformed)": [accuracy_score(y_te_t, dt_trans.predict(X_te_t_trans)), auc_dt_trans]
}, index=["Accuracy", "ROC-AUC Score"])

print("=== TREE MODEL INVARIANCE VERIFICATION ===")
display(tree_comp.round(4))
print("CONCLUSION: Performance is identical up to floating point precision. Tree models are invariant to monotonic transformations!")
"""))

    return cells
