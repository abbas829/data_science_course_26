"""
part17_cheatsheets_and_mastery_exam.py
Sections 26, 27, and 28 for Week 10 Day 68:
- Section 26: 12 Reference Cheat Sheets and Tables & Model-Selection Checklist
- Section 27: Final Mastery Examination (20 Rigorous Questions, Separate Answer Key, and Rubric)
- Section 28: Day 68 Synthesis, Skills Mastered, Practical Assignment, and Preview of Day 69
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 26: CHEAT SHEETS AND PRACTICAL REFERENCE TABLES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 26 — Cheat Sheets and Practical Reference Tables

This section aggregates **12 rapid-reference cheat sheets** and an enterprise **Model Selection Checklist**.

---

### Table 1: Gradient Boosting Algorithm Steps
| Step | Operation | Mathematical Formula / Code |
| :--- | :--- | :--- |
| **0. Init** | Compute optimal baseline constant | $F_0(x) = \arg\min_\gamma \sum L(y_i, \gamma)$ (Mean for L2, Median for L1) |
| **1. Pseudo-Res** | Compute negative gradient for all $i$ | $r_{im} = -[\partial L(y_i, F(x_i)) / \partial F(x_i)]_{F = F_{m-1}}$ |
| **2. Base Tree** | Fit regression tree to pseudo-residuals | Partition feature space into terminal leaf regions $R_{jm}$ |
| **3. Leaf Opt** | Compute optimal step size per leaf | $\gamma_{jm} = \arg\min_\gamma \sum_{x_i \in R_{jm}} L(y_i, F_{m-1}(x_i) + \gamma)$ |
| **4. Shrinkage** | Scale update by learning rate $\eta$ | $F_m(x) = F_{m-1}(x) + \eta \sum \gamma_{jm} \mathbb{I}(x \in R_{jm})$ |
| **5. Iterate** | Repeat steps 1–4 for $M$ stages | Terminate if early stopping criterion is met |
| **6. Output** | Assemble final additive ensemble | $F_M(x) = F_0(x) + \sum_{m=1}^M \eta h_m(x)$ |

---

### Table 2: Loss Functions and Gradient Characteristics
| Loss Name | Formula $L(y, F)$ | Negative Gradient $r_i$ | Outlier Robustness | Optimal $F_0$ |
| :--- | :--- | :--- | :--- | :--- |
| **Squared Error ($L_2$)** | $\frac{1}{2}(y - F)^2$ | $y - F$ (Ordinary residual) | Very Low (quadratic penalty) | Sample Mean $\bar{y}$ |
| **Absolute Error ($L_1$)** | $|y - F|$ | $\text{sign}(y - F) \in \{-1, +1\}$ | Extremely High (median) | Sample Median |
| **Huber Loss** | Piecewise $L_2$ ($|r|\le\delta$) / $L_1$ ($|r|>\delta$) | $y-F$ if $|r|\le\delta$, else $\delta\cdot\text{sign}(y-F)$ | High (smooth transition) | Sample Median |
| **Quantile ($q$)** | $q(y-F)$ if $y\ge F$, else $(1-q)(F-y)$ | $q$ if $y\ge F$, else $q-1$ | Moderate (asymmetric) | $q$-th Percentile |
| **Binary Log-Loss** | $-[y\ln p + (1-y)\ln(1-p)]$ | $y - \sigma(F) = y - p$ | Moderate (bounded $(-1, 1)$) | $\ln(\bar{y} / (1-\bar{y}))$ |

---

### Table 3: Important Gradient Boosting Hyperparameters
| Parameter | Default | Range / Recommended | Impact on Bias / Variance |
| :--- | :--- | :--- | :--- |
| `learning_rate` ($\eta$) | `0.1` | $0.01$ to $0.15$ | Lower $\eta \to$ decreases variance, requires higher `n_estimators`. |
| `n_estimators` ($M$) | `100` | $100$ to $2000$ (w/ early stopping) | Higher $M \to$ decreases bias, risks overfitting if unbounded. |
| `max_depth` | `3` | $2$ to $6$ | Higher depth $\to$ models higher-order interactions, increases variance. |
| `subsample` | `1.0` | $0.7$ to $0.85$ | Lower fraction $\to$ reduces variance, speeds up training. |
| `min_samples_leaf` | `1` | $5$ to $50$ | Higher leaf size $\to$ regularizes terminal predictions, reduces variance. |
| `n_iter_no_change` | `None` | $10$ to $20$ | Automatically halts training when validation loss stops improving. |

---

### Table 4: Classical GBR vs. HistGBR Feature Matrix
| Dimension | Classical `GradientBoostingRegressor` | Modern `HistGradientBoostingRegressor` |
| :--- | :--- | :--- |
| **Underlying Algorithm** | Exact greedy sorting ($O(n \log n)$) | Histogram binning ($O(n_{\text{bins}})$) |
| **Optimal Sample Size** | $n < 10,000$ rows | $n \ge 10,000$ to $10,000,000+$ rows |
| **Feature Memory** | 64-bit float (`float64`, 8 bytes) | 8-bit unsigned int (`uint8`, 1 byte) |
| **Missing Values (`NaN`)** | Crashes; requires prior imputation | Native handling; routed to optimal branch |
| **Staged Predictions** | Yes: supports `.staged_predict()` | No: native internal C-level early stopping |
| **Feature Importance** | Exposes `.feature_importances_` (MDI) | Requires `permutation_importance()` |

---

### Table 5: Production Model Selection Checklist

```
  [ ] 1. BASELINE: Establish unconditional baseline (DummyRegressor / DummyClassifier).
  [ ] 2. LOSS SELECTION: Select loss matching business objective (Squared, Huber, Quantile, Log Loss).
  [ ] 3. SPLIT STRATEGY: Enforce strict train/validation/test sequestering (or Stratified K-Fold).
  [ ] 4. PREPROCESSING PIPELINE: Wrap imputer, encoder, and booster inside scikit-learn Pipeline.
  [ ] 5. INITIAL CAPACITY: Start with conservative shallow trees (max_depth=3 or 4).
  [ ] 6. SHRINKAGE COUPLING: Pair conservative learning rate (0.05) with high estimator budget (500).
  [ ] 7. EARLY STOPPING: Activate validation monitoring (n_iter_no_change=15, tol=1e-4).
  [ ] 8. STOCHASTIC REGULARIZATION: Set subsample=0.8 to decorrelate consecutive trees.
  [ ] 9. CROSS-VALIDATION: Run compact GridSearchCV over vital triad (learning_rate, depth, leaf size).
  [ ] 10. RESIDUAL DIAGNOSTICS: Inspect Actual vs. Predicted and Residuals vs. Fitted for heteroscedasticity.
  [ ] 11. INTERPRETABILITY: Calculate out-of-sample Permutation Importance on validation set.
  [ ] 12. UNTOUCHED EVALUATION: Run final evaluation once on untouched test set; log metrics and seed.
```
"""))

    # -------------------------------------------------------------------------
    # SECTION 27: FINAL MASTERY EXAMINATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 27 — Final Mastery Examination: 20 Assessment Questions

Test your mastery of Gradient Boosting by answering the following 20 examination questions. Complete all questions before checking the **Separate Answer Key** below.

---

### Examination Questions

1. *(Multiple Choice)* In Gradient Boosting under squared-error loss, what target is fitted by the weak learner at stage $m$?
   - A) The original target $y$
   - B) The class probabilities $p(x)$
   - C) The negative gradient, which equals the ordinary residual $y - F_{m-1}(x)$
   - D) The bootstrap sample of $y$

2. *(Mathematical)* Given observations $y = [2, 4, 9]$, compute the Stage 0 prediction $F_0$ and the three initial residuals under squared-error loss.

3. *(Multiple Choice)* Why does scikit-learn's `HistGradientBoostingRegressor` run dramatically faster than classical `GradientBoostingRegressor` on large datasets?
   - A) It uses deep decision trees instead of shallow trees.
   - B) It pre-discretizes continuous features into 256 integer bins, reducing split evaluations from $O(n \log n)$ to $O(n_{\text{bins}})$.
   - C) It skips the computation of pseudo-residuals.
   - D) It trains all trees in parallel like a Random Forest.

4. *(Debugging)* A data scientist sets `learning_rate=0.001` and `n_estimators=50` for a regression problem, obtaining $R^2 = 0.02$. What is the root cause, and how should it be corrected?

5. *(Mathematical)* If $F_0 = 10.0$, weak learner $h_1(x_i) = -4.0$, and $\eta = 0.05$, compute the updated prediction $F_1(x_i)$ and the remaining residual if true $y_i = 8.0$.

6. *(Multiple Choice)* Which loss function is most appropriate when underpredicting demand costs \$100/unit while overpredicting costs \$10/unit?
   - A) Squared-error loss
   - B) Absolute-error loss
   - C) Quantile loss with $q = 0.90$
   - D) Huber loss with $\delta = 1.0$

7. *(Code Output)* What does the following code print?
   ```python
   gbr = GradientBoostingRegressor(n_estimators=500, n_iter_no_change=10, validation_fraction=0.1, random_state=42)
   gbr.fit(X_train, y_train)
   print(len(gbr.estimators_))
   ```
   Will it always print 500? Explain.

8. *(Scenario)* Your production model predicts house prices. A Residuals vs. Fitted plot shows residuals expanding from $\pm \$10,000$ at $\$100\text{k}$ up to $\pm \$250,000$ at $\$2\text{M}$. What statistical issue is present, and what is the standard remedy?

9. *(Multiple Choice)* What is the maximum feature interaction order modeled by `GradientBoostingRegressor(max_depth=4)`?
   - A) 1
   - B) 2
   - C) 4
   - D) 16

10. *(Short Answer)* Why is Mean Decrease in Impurity (MDI) feature importance biased when features have widely differing numbers of unique categories?

11. *(Mathematical)* In binary classification boosting, what is the negative gradient $r_i$ for a sample with $y_i = 0$ and current predicted probability $p_i = 0.75$?

12. *(Multiple Choice)* In Stochastic Gradient Boosting, setting `subsample=0.8` means:
    - A) 80% of features are sampled without replacement at each split.
    - B) 80% of rows are sampled without replacement at each boosting stage.
    - C) 80% of rows are sampled with replacement via standard bootstrap.
    - D) 20% of data is permanently discarded before training starts.

13. *(Debugging)* An engineer fits `StandardScaler` and `SimpleImputer` on the entire dataset, splits into 5 folds, and tunes GBDT with `GridSearchCV`. What fatal flaw exists in this pipeline?

14. *(Short Answer)* Why does tree depth $d \ge 8$ typically harm generalization in GBDT, whereas Random Forests thrive with `max_depth=None`?

15. *(Mathematical)* Under absolute-error loss ($L_1$), what is the negative gradient for a sample with $y_i = 100$ and $F(x_i) = 10$?

16. *(Scenario)* A classification model predicts credit card fraud. Class 1 accounts for 0.5% of transactions. The model achieves 99.5% accuracy. Why is this metric deceptive, and what two metrics should replace it?

17. *(Multiple Choice)* Which estimator natively handles `np.nan` values in feature columns without requiring an imputer?
    - A) `LinearRegression`
    - B) `GradientBoostingRegressor`
    - C) `HistGradientBoostingRegressor`
    - D) `DecisionTreeRegressor`

18. *(Short Answer)* Explain why early stopping requires a `patience` parameter (`n_iter_no_change > 1`) rather than halting on the very first iteration where validation loss increases.

19. *(Mathematical)* For binary classification with positive class prevalence $\bar{y} = 0.20$, compute the optimal Stage 0 baseline log-odds prediction $F_0$.

20. *(Scenario)* A junior engineer argues: "We should run a grid search over 10 learning rates, 10 tree depths, 10 estimator counts, and 10 subsample rates across 10 folds to find the optimal model." How many total fits does this require, and what should you recommend instead?

---

### Separate Answer Key

**Ans 1**: **C**. Negative gradient, which equals the ordinary residual $y - F_{m-1}(x)$.
**Ans 2**: $F_0 = \frac{2 + 4 + 9}{3} = 5.0$. Residuals: $r_1 = 2 - 5 = -3.0$, $r_2 = 4 - 5 = -1.0$, $r_3 = 9 - 5 = +4.0$.
**Ans 3**: **B**. Pre-discretizing continuous features into 256 bins reduces split evaluations from $O(n \log n)$ to $O(n_{\text{bins}})$.
**Ans 4**: Root cause: $\eta = 0.001$ shrinks updates by 1,000x; with only 50 trees, the model barely moves from $F_0$ (underfitting). Correction: Increase $\eta$ to $0.05$ or increase `n_estimators` to $2,000$ with early stopping.
**Ans 5**: $F_1(x_i) = 10.0 + 0.05(-4.0) = 10.0 - 0.2 = 9.8$. Remaining residual: $y_i - F_1(x_i) = 8.0 - 9.8 = -1.8$.
**Ans 6**: **C**. Quantile loss with $q = 0.90$ (underpredicting incurs a 9x higher penalty than overpredicting).
**Ans 7**: No, it will not always print 500. `len(gbr.estimators_)` will print the actual number of trees fitted before early stopping triggered (e.g., 85 or 120), unless it never triggered, in which case it prints 500.
**Ans 8**: Heteroscedasticity (expanding error variance). Standard remedy: Log-transform the target variable ($\ln(y)$) before training, or deploy quantile regression bands.
**Ans 9**: **C**. 4-way interactions.
**Ans 10**: Continuous features with many unique values provide vastly more split threshold opportunities to reduce Gini impurity, artificially inflating their split frequency over low-cardinality features.
**Ans 11**: $r_i = y_i - p_i = 0 - 0.75 = -0.75$.
**Ans 12**: **B**. 80% of rows sampled without replacement at each boosting stage.
**Ans 13**: Data leakage. Fitting imputer and scaler on the full dataset leaks test fold distribution parameters into training folds, producing over-optimistic cross-validation scores.
**Ans 14**: Random Forest averages independent trees to reduce variance; deep trees ensure low bias. Boosting adds trees sequentially; deep trees overfit high-frequency residual noise, destroying the smooth additive regularizer.
**Ans 15**: $r_i = \text{sign}(y_i - F(x_i)) = \text{sign}(100 - 10) = +1.0$.
**Ans 16**: Predicting the majority class for 100% of samples yields 99.5% accuracy with 0% fraud recall. Replace accuracy with **PR-AUC (Average Precision)** and **Recall at fixed Precision** (or F1-score).
**Ans 17**: **C**. `HistGradientBoostingRegressor`.
**Ans 18**: Boosting validation loss curves contain stochastic fluctuations. Patience prevents premature stopping during temporary loss plateaus.
**Ans 19**: $F_0 = \ln\left(\frac{0.20}{1 - 0.20}\right) = \ln\left(\frac{0.20}{0.80}\right) = \ln(0.25) \approx -1.3863$.
**Ans 20**: Total fits $= 10 \times 10 \times 10 \times 10 \times 10 = 100,000$ model fits (computationally impossible). Recommend: Compact search over the vital triad ($\le 16$ configurations) or `RandomizedSearchCV` with 25 iterations.

---

### Self-Assessment Rubric

| Level | Score Range | Capabilities Demonstrated |
| :--- | :--- | :--- |
| **Beginner** | 0 – 12 correct | Understands additive formula and basic parameter roles. Needs practice on loss derivatives and leakage prevention. |
| **Competent** | 13 – 17 correct | Strong grasp of loss geometries, early stopping, and hyperparameter tuning. Ready to deploy GBDT in standard tasks. |
| **Advanced Mastery** | 18 – 20 correct | Expert command of function-space gradients, Newton leaf updates, residual diagnostics, and production pipelines. |
"""))

    # -------------------------------------------------------------------------
    # SECTION 28: FINAL ASSIGNMENT AND NEXT LESSON
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 28 — Final Synthesis and Preview of Day 69

### 28.1 Summary of Day 68 Core Insights

Today, on **Day 68**, we unlocked the mathematical machinery and production practices of Gradient Boosted Decision Trees:
1. **Functional Gradient Descent**: GBDT minimizes empirical risk $\sum L(y_i, F(x_i))$ by iteratively projecting negative gradients onto shallow regression trees.
2. **Loss Function Geometry**:
   - Squared error ($L_2$) targets the conditional mean $\mathbb{E}[Y \mid X]$ and equates negative gradients to ordinary residuals.
   - Absolute error ($L_1$) targets the conditional median and resists heavy-tailed outliers.
   - Huber loss smoothly balances quadratic efficiency near zero with linear clipping at $\delta$.
   - Quantile loss optimizes asymmetric business risk regimes.
   - Log-loss optimizes continuous probabilities via logit scores and Newton leaf updates.
3. **The Regularization Matrix**: Shrinkage $\eta$, estimator budget $M$, tree depth $d$, and subsampling $f$ form an interconnected system. Effective complexity scales with $\eta \times M$.
4. **Early Stopping with Rollback**: Monitors out-of-sample validation loss and rolls back overfitted tail trees to the empirical minimum.
5. **Histogram Binning**: `HistGradientBoosting` replaces $O(n \log n)$ sorting with $O(256)$ discrete bin evaluations, delivering order-of-magnitude speedups and native `NaN` handling.
6. **Leakage-Safe Pipelines**: Encapsulating preprocessing inside scikit-learn `Pipeline` objects guarantees complete train/validation/test isolation.

---

### 28.2 Skills Mastered Checklist

- [x] Derived squared-error and log-loss negative gradients from scratch.
- [x] Implemented an educational `MiniatureGradientBooster` in pure Python.
- [x] Trained and benchmarked classical `GradientBoostingRegressor` and `GradientBoostingClassifier`.
- [x] Profiled `HistGradientBoosting` scalability and native missing-value routing.
- [x] Diagnosed model pathologies using 4 residual diagnostic plots.
- [x] Evaluated feature importance using out-of-sample Permutation Importance.
- [x] Constructed leakage-safe scikit-learn `Pipeline` and `ColumnTransformer` workflows.
- [x] Completed a 23-step housing valuation capstone project on 3,200 observations.
- [x] Resolved 20 realistic enterprise debugging scenarios.
- [x] Solved 50 comprehensive exercises and 10 engineering challenges.

---

### 28.3 Preview of Week 10 Day 69: Advanced Boosting Architectures

Tomorrow, on **Day 69**, we build upon today's gradient boosting foundations to explore **Modern Advanced Boosting Systems**:

```
                 Week 10 Day 68: Classical GBDT & Foundations
                                       │
                                       ▼
            ┌────────────────────────────────────────────────────────┐
            │                     Week 10 Day 69                     │
            │              Advanced Boosting Architectures           │
            └────────────────────────────────────────────────────────┘
                                       │
         ┌───────────────────┬─────────────────────┬─────────────────┐
         │                   │                     │                 │
         ▼                   ▼                     ▼                 ▼
   XGBoost Algorithmic  Second-Order Taylor   LightGBM GOSS & EFB  CatBoost Symmetric
   Regularization (γ, λ) Optimization (Hessians) (Exclusive Feature)  Ordered Boosting
```

Topics for Day 69:
- **Second-Order Taylor Expansions**: Incorporating second-order Hessians ($h_i$) into tree building.
- **XGBoost Algorithmic Regularization**: Complexity penalties on leaf weights ($\lambda \sum w_j^2$) and split thresholds ($\gamma$).
- **LightGBM Innovations**: Gradient-Based One-Side Sampling (GOSS) and Exclusive Feature Bundling (EFB).
- **CatBoost Mechanisms**: Target statistics, ordered boosting, and oblivious (symmetric) trees.
- **Production Benchmarking & Model Selection**: Comparative trade-offs across tabular engines.
"""))

    return cells
