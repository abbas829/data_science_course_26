"""
part04_statistical_and_wrapper_selection.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 8: Statistical and Information-Based Feature Selection (SelectKBest, f_classif, mutual_info_classif, chi2)
- Part 9: Wrapper-Based Feature Selection (RFE, RFECV with CV score curve, SequentialFeatureSelector)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 8: Statistical and Information-Based Feature Selection
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 8: Statistical and Information-Based Feature Selection

Univariate statistical filters evaluate the relationship between each predictor variable $X_j$ and the target $y$ independently, testing the null hypothesis $H_0$ that $X_j$ and $y$ are statistically independent.

### Choosing the Appropriate Scoring Function
The mathematical test chosen must match the statistical types of both the predictor and the target:

| Predictor Type ($X_j$) | Target Type ($y$) | Appropriate Statistical Metric | Scikit-Learn Function | Theoretical Assumption |
| :--- | :--- | :--- | :--- | :--- |
| **Continuous Numerical** | **Binary / Multi-Class** | ANOVA F-statistic ($F$-test) | `f_classif` | Normal distributions, equal group variances |
| **Categorical (Counts/Flags)** | **Binary / Multi-Class** | Pearson's Chi-Square ($\chi^2$) | `chi2` | Non-negative frequencies/counts, expected counts $\ge 5$ |
| **Any (Continuous / Discrete)** | **Binary / Categorical** | Mutual Information ($I(X; Y)$) | `mutual_info_classif` | Non-parametric; captures non-linear relationships |
| **Continuous Numerical** | **Continuous Target** | Pearson / Spearman Correlation | `f_regression` | Linear relationship between $X$ and $y$ |

---

### Mathematical Foundations of the Tests

#### 1. One-Way ANOVA F-Test (`f_classif`)
Compares the variance between target classes to the variance within target classes:
$$F = \frac{\text{Mean Square Between Groups}}{\text{Mean Square Within Groups}} = \frac{\frac{1}{K - 1} \sum_{k=1}^K n_k (\bar{x}_k - \bar{x})^2}{\frac{1}{N - K} \sum_{k=1}^K \sum_{i=1}^{n_k} (x_{ki} - \bar{x}_k)^2}$$
A high $F$-ratio (and correspondingly tiny $p$-value $< 0.05$) indicates that the mean of feature $X_j$ differs significantly between fraudulent and legitimate transactions.

#### 2. Mutual Information (`mutual_info_classif`)
Non-parametric information-theoretic measure of mutual dependence:
$$I(X; Y) = \sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} p(x, y) \log_2 \left(\frac{p(x, y)}{p(x) p(y)}\right) = H(Y) - H(Y \mid X)$$
Measures the reduction in uncertainty (entropy) of target $Y$ given knowledge of feature $X$.
* **Key Advantage:** Unlike Pearson correlation or ANOVA $F$-tests which assume linear relationships, Mutual Information detects arbitrary non-linear patterns (e.g., $Y = X^2$, sinusoidal relationships).

#### 3. Pearson's Chi-Square Test (`chi2`)
Tests independence between categorical frequencies:
$$\chi^2 = \sum \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$
* **Strict Constraint:** Requires strictly non-negative values ($X_{ij} \ge 0$). Applying `chi2` to standardized (mean-centered, negative) data throws a `ValueError`.
"""))

    cells.append(("code", """# Comparing Statistical Filter Scores: ANOVA F-Test vs. Mutual Information vs. Chi-Square
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, chi2
from sklearn.preprocessing import MinMaxScaler

# Prepare clean training subset for scoring demonstration
# We use numeric columns + one-hot encoded flags
X_stats = X_train_num.copy()
y_stats = y_train.copy()

# 1. ANOVA F-Classification
selector_f = SelectKBest(score_func=f_classif, k='all')
selector_f.fit(X_stats, y_stats)
f_scores = selector_f.scores_
f_pvalues = selector_f.pvalues_

# 2. Mutual Information Classification (Sample 10,000 rows for high-performance execution)
sample_idx = rng.choice(len(X_stats), size=10_000, replace=False)
X_mi_sample = X_stats.iloc[sample_idx]
y_mi_sample = y_stats.iloc[sample_idx]

mi_scores = mutual_info_classif(
    X_mi_sample,
    y_mi_sample,
    discrete_features=False,
    random_state=GLOBAL_SEED
)

# 3. Chi-Square (Requires non-negative inputs; use MinMaxScaler)
scaler_minmax = MinMaxScaler()
X_stats_nonneg = pd.DataFrame(
    scaler_minmax.fit_transform(X_stats),
    columns=X_stats.columns,
    index=X_stats.index
)
selector_chi2 = SelectKBest(score_func=chi2, k='all')
selector_chi2.fit(X_stats_nonneg, y_stats)
chi2_scores = selector_chi2.scores_

# Compile Comparative Statistical Ranking Table
stats_comp_df = pd.DataFrame({
    'feature': X_stats.columns,
    'f_score': f_scores.round(2),
    'f_pvalue': [f"{p:.2e}" for p in f_pvalues],
    'f_rank': stats.rankdata(-f_scores, method='min').astype(int),
    'mi_score': mi_scores.round(4),
    'mi_rank': stats.rankdata(-mi_scores, method='min').astype(int),
    'chi2_score': chi2_scores.round(2),
    'chi2_rank': stats.rankdata(-chi2_scores, method='min').astype(int)
}).sort_values('f_score', ascending=False).reset_index(drop=True)

print("--- Statistical Feature Selection Comparison (Training Data Only) ---")
display(stats_comp_df)
"""))

    cells.append(("markdown", """### The Fatal Blind Spot of Univariate Selection: The XOR Phenomenon
> [!IMPORTANT]
> **Why Univariate Filters Miss Vital Signals:**
> Univariate filters test features in total isolation. They cannot evaluate **joint information**.
>
> Consider the classic **XOR (Exclusive OR) problem**:
> * Let $X_1 \in \{0, 1\}$ and $X_2 \in \{0, 1\}$ be independent uniform coin flips ($P = 0.5$).
> * Target $Y = X_1 \oplus X_2$.
> * The univariate correlation between $X_1$ and $Y$ is strictly $0.0$.
> * The univariate mutual information $I(X_1; Y) = 0.0$.
> * The ANOVA $F$-statistic reports $p = 1.0$.
>
> Any univariate filter will discard both $X_1$ and $X_2$ as useless noise. Yet jointly, $\{X_1, X_2\}$ achieves $100\%$ classification accuracy!
>
> In fraud detection, an interaction like `amount_to_avg_ratio * is_night` contains intense joint signal that neither feature possesses alone. This is why **wrapper and embedded methods** are required.
"""))

    # -------------------------------------------------------------------------
    # PART 9: Wrapper-Based Feature Selection
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 9: Wrapper-Based Feature Selection

Wrapper methods use a machine learning estimator as an evaluation heuristic. They search through the combinatorial space of feature subsets, training candidate models and evaluating objective performance.

### 9.1 Recursive Feature Elimination (RFE)
RFE operates via backward greedy elimination:
1. Train the estimator on the full candidate feature set $S$.
2. Rank features by their importance metric:
   * For linear models: magnitude of coefficients $|\beta_j|$.
   * For tree ensembles: feature importances (e.g., Gini impurity decrease).
3. Prune the least important feature (or fraction of features, `step`).
4. Re-train the model on the pruned subset $S \setminus \{X_{\text{least}}\}$.
5. Repeat iteratively until the desired feature count $K$ is achieved.
"""))

    cells.append(("code", """# Demonstrating RFE on a Representative Training Sample
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

# Use a standardized training subset for clean linear modeling
scaler = StandardScaler()
X_train_std = pd.DataFrame(
    scaler.fit_transform(X_stats),
    columns=X_stats.columns,
    index=X_stats.index
)

# Initialize base linear estimator
base_lr = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=200, random_state=GLOBAL_SEED)

# Execute RFE to select the top 6 most informative features
TARGET_K = 6
rfe = RFE(estimator=base_lr, n_features_to_select=TARGET_K, step=1)
rfe.fit(X_train_std, y_train)

rfe_summary = pd.DataFrame({
    'feature': X_stats.columns,
    'selected': rfe.support_,
    'ranking': rfe.ranking_
}).sort_values('ranking').reset_index(drop=True)

print(f"--- RFE Feature Selection Results (Target K = {TARGET_K}) ---")
display(rfe_summary)
"""))

    cells.append(("markdown", """### 9.2 Recursive Feature Elimination with Cross-Validation (RFECV)

While standard RFE requires guessing the target count $K$, **RFECV** determines the mathematically optimal $K^*$ by evaluating cross-validation performance at every step.

#### Algorithmic Protocol:
1. Partition the training data into $K$ cross-validation folds.
2. For each candidate subset size $m \in \{1, \dots, p\}$, calculate the out-of-fold cross-validated scoring metric (e.g., Average Precision or ROC-AUC).
3. Select $K^* = \arg\max_m \text{Score}_{\text{CV}}(m)$.
4. Re-fit RFE on the entire training set with $K^*$ features.

#### Computational Budgeting Note:
Running RFECV on 100,000 rows across 50 features requires training dozens of models. To guarantee snappy execution without sacrificing statistical validity, we evaluate RFECV on a stratified 10,000-row training subset.
"""))

    cells.append(("code", """# Demonstrating RFECV with Stratified Cross-Validation
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold

# Subsample 10,000 rows from training data for rapid, representative RFECV
sub_idx = rng.choice(len(X_train_std), size=10_000, replace=False)
X_sub = X_train_std.iloc[sub_idx]
y_sub = y_train.iloc[sub_idx]

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=GLOBAL_SEED)
rfecv_estimator = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=200, random_state=GLOBAL_SEED)

rfecv = RFECV(
    estimator=rfecv_estimator,
    step=1,
    cv=cv,
    scoring='average_precision',
    min_features_to_select=2,
    n_jobs=1
)

t0 = time.time()
rfecv.fit(X_sub, y_sub)
rfecv_time = time.time() - t0

print(f"RFECV completed in {rfecv_time:.2f} seconds.")
print(f"Optimal Number of Features (K*): {rfecv.n_features_}")
print(f"Selected Features by RFECV     : {list(X_sub.columns[rfecv.support_])}")

# Plot RFECV Performance Curve (Matplotlib)
fig, ax = plt.subplots(figsize=(8, 5))
n_feat_range = range(rfecv.min_features_to_select, len(rfecv.cv_results_['mean_test_score']) + rfecv.min_features_to_select)

ax.plot(n_feat_range, rfecv.cv_results_['mean_test_score'], marker='o', linewidth=2)
ax.axvline(rfecv.n_features_, linestyle='--', alpha=0.7, label=f"Optimal K* = {rfecv.n_features_}")
ax.set_xlabel("Number of Features Selected")
ax.set_ylabel("Cross-Validated Average Precision")
ax.set_title("RFECV Optimization Trajectory (3-Fold CV)")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend()
plt.tight_layout()
plt.show()
"""))

    cells.append(("markdown", """### 9.3 Sequential Feature Selection (SFS)

Sequential Feature Selection uses a greedy search strategy that does not require the estimator to expose `.coef_` or `.feature_importances_`:
* **Sequential Forward Selection (SFS):** Starts with an empty set $\emptyset$. In each iteration, greedily adds the feature that yields the largest improvement in cross-validated score.
* **Sequential Backward Selection (SBS):** Starts with the full set $S$. Greedily prunes the feature whose removal least harms or most improves performance.

#### Practical Value:
SFS is ideal for non-parametric models (e.g., $k$-Nearest Neighbors, kernel SVMs, complex ensembles) where coefficient weights do not exist.
"""))

    cells.append(("code", """# Demonstrating Sequential Forward Selection (SFS)
from sklearn.feature_selection import SequentialFeatureSelector

# Run Forward SFS to pick top 4 features using HistGradientBoostingClassifier on subset
sfs_estimator = HistGradientBoostingClassifier(max_iter=30, random_state=GLOBAL_SEED)

sfs = SequentialFeatureSelector(
    estimator=sfs_estimator,
    n_features_to_select=4,
    direction='forward',
    scoring='average_precision',
    cv=3,
    n_jobs=1
)

t0 = time.time()
sfs.fit(X_sub, y_sub)
sfs_time = time.time() - t0

print(f"Forward SFS completed in {sfs_time:.2f} seconds.")
print(f"Features Selected by Forward SFS (4): {list(X_sub.columns[sfs.support_])}")
"""))

    return cells
