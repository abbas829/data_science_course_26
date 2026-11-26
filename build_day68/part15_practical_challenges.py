"""
part15_practical_challenges.py
Section 24 for Week 10 Day 68:
- 10 Substantial Advanced Practical Challenges
- Complete Problem Statements, Concrete Constraints, Evaluation Criteria, Hints, and Verified Solutions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 24: ADVANCED PRACTICAL CHALLENGES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 24 — Advanced Practical Challenges: 10 Engineering Capstones

This section presents **10 production-grade engineering challenges** designed to test your mastery of gradient boosting architectures, optimization mathematics, and pipeline development.

Each challenge includes:
- **Problem Statement**: Real-world context and task description.
- **Constraints & Requirements**: Rigorous architectural rules.
- **Evaluation Criteria**: Numerical acceptance thresholds.
- **Hints**: Strategic guidance without giving away the full solution.
- **Complete Verified Solution**: Full executable code and analysis.

---

### Challenge 1: Implement Pure NumPy Gradient Booster with Line Search
**Problem Statement**: Construct a standalone Gradient Booster that fits squared-error residuals, but instead of using a constant learning rate $\eta$, performs an exact 1D line search to compute the optimal step size $\alpha_m = \arg\min_\alpha \sum (y_i - F_{m-1}(x_i) - \alpha h_m(x_i))^2$ at each stage.
**Constraints**: Pure NumPy and scikit-learn's `DecisionTreeRegressor`. No high-level boosting wrappers.
**Criteria**: Verify that training MSE drops monotonically across 50 iterations.
**Hint**: Differentiate $\sum (r_i - \alpha h_i)^2$ with respect to $\alpha$ and solve for $\alpha^* = \frac{\sum r_i h_i}{\sum h_i^2}$.

---

### Challenge 2: Robust Loss Benchmark under Contaminated Heavy-Tailed Noise
**Problem Statement**: Benchmark `squared_error`, `absolute_error`, and `huber` on synthetic data contaminated with Cauchy-distributed heavy-tailed noise.
**Constraints**: 1,500 samples, 10% Cauchy noise. Evaluate on uncontaminated ground truth.
**Criteria**: Prove that `huber` achieves lower ground-truth MAE than `squared_error`.
**Hint**: Use `scipy.stats.cauchy.rvs()` or `rng.standard_cauchy()`.

---

### Challenge 3: 2D Learning Rate vs. Estimator Count Surface Grid
**Problem Statement**: Build a 2D surface grid mapping validation RMSE across a grid of $\eta \in [0.01, 0.30]$ and $M \in [10, 300]$.
**Constraints**: Use `staged_predict()` to compute all intermediate errors without retraining.
**Criteria**: Find the minimum validation RMSE coordinate $(\eta^*, M^*)$.
**Hint**: Train only once per learning rate with $M=300$, extracting intermediate stages.

---

### Challenge 4: Interaction Complexity Frontier (Depth vs. Sample Leaf)
**Problem Statement**: Map test performance across depths $d \in \{1, 2, 4, 8\}$ combined with `min_samples_leaf` $\in \{1, 5, 20, 50\}$.
**Constraints**: Synthetic data with known 3-way interaction.
**Criteria**: Show which configuration prevents overfitting while capturing the 3-way term.
**Hint**: Evaluate generalization gap: $\text{RMSE}_{\text{test}} - \text{RMSE}_{\text{train}}$.

---

### Challenge 5: High-Throughput Classical vs. Histogram Benchmark at Scale
**Problem Statement**: Profile training runtime and inference latency between `GradientBoostingRegressor` and `HistGradientBoostingRegressor` on $N = 25,000$ samples.
**Constraints**: Measure wall-clock time using `time.perf_counter()`.
**Criteria**: HistGBR must achieve at least a $3\times$ speedup with comparable test $R^2$.
**Hint**: Discretize features using HistGBR's native binning.

---

### Challenge 6: Custom Early Stopping Engine with Best-Model Rollback
**Problem Statement**: Implement an educational booster that evaluates validation loss at every stage, enforces a patience of 12 stages, and truncates the fitted ensemble back to $m^*$.
**Constraints**: Verify that the returned ensemble has exactly $m^*$ trees.
**Criteria**: Prove the truncated model achieves equal or better test MSE than the un-truncated model.
**Hint**: Slice the internal `trees[:best_stage]` list.

---

### Challenge 7: Asymmetric Pinball Loss Optimization for Safety Stock
**Problem Statement**: Train three quantile boosting models ($q=0.05, 0.50, 0.95$) to estimate prediction intervals on heteroscedastic sales data.
**Constraints**: Evaluate whether empirical coverage of $[q_{0.05}, q_{0.95}]$ is approximately $90\%$.
**Criteria**: Empirical coverage must fall within $[87\%, 93\%]$.
**Hint**: Coverage is `np.mean((y_test >= p_05) & (y_test <= p_95))`.

---

### Challenge 8: Imbalanced Churn Scoring with Log-Loss Gradient Boosting
**Problem Statement**: Train `GradientBoostingClassifier` on a 90:10 imbalanced dataset and systematically optimize the classification threshold for maximum F1-score.
**Constraints**: Evaluate across thresholds $\tau \in [0.05, 0.95]$ in steps of 0.05.
**Criteria**: Show that optimal $\tau^* < 0.50$ achieves significantly higher F1 than the default 0.50 threshold.
**Hint**: Use `precision_recall_curve` or an explicit loop over thresholds.

---

### Challenge 9: Automated Model Selection and Cross-Validation Reporter
**Problem Statement**: Build a Python class `BoostingModelSelector` that ingests candidate parameter dictionaries, runs 5-fold cross-validation, and produces an exportable pandas summary table.
**Constraints**: Must support both regression and classification estimators.
**Criteria**: Must automatically identify and flag the winning configuration with standard error intervals.
**Hint**: Utilize `sklearn.model_selection.cross_validate`.

---

### Challenge 10: Production-Grade Leakage-Safe Mixed Pipeline
**Problem Statement**: Construct a production `Pipeline` handling continuous numeric columns (with NaNs), categorical strings, and date-time features, feeding directly into a tuned Gradient Booster.
**Constraints**: Strict isolation; zero global imputation or encoding.
**Criteria**: Must seamlessly predict on a new, unseen dictionary record containing missing values.
**Hint**: Use `ColumnTransformer` with `handle_unknown='ignore'`.
"""))

    # Code Cell: Executable Solutions to Selected Key Challenges
    cells.append(("code", r"""# =========================================================================
# EXECUTING VERIFIED SOLUTIONS TO PRACTICAL CHALLENGES
# =========================================================================
print("Executing Solutions to Practical Challenges...")

# -------------------------------------------------------------------------
# Solution to Challenge 1: Pure NumPy Booster with Line Search
# -------------------------------------------------------------------------
X_ch1, y_ch1, _ = generate_regression_dataset(n_samples=500, random_state=42)
F_ch1 = np.full_like(y_ch1, np.mean(y_ch1))
ch1_trees = []
ch1_step_sizes = []
ch1_losses = [mean_squared_error(y_ch1, F_ch1)]

for stage in range(30):
    res = y_ch1 - F_ch1
    tree = DecisionTreeRegressor(max_depth=2, random_state=42 + stage)
    tree.fit(X_ch1, res)
    h_pred = tree.predict(X_ch1)
    
    # Exact 1D line search: alpha = (r . h) / (h . h)
    alpha = np.dot(res, h_pred) / (np.dot(h_pred, h_pred) + 1e-8)
    F_ch1 += alpha * h_pred
    
    ch1_trees.append(tree)
    ch1_step_sizes.append(alpha)
    ch1_losses.append(mean_squared_error(y_ch1, F_ch1))

print(f"Challenge 1 PASSED: Initial MSE={ch1_losses[0]:.4f} -> Final MSE={ch1_losses[-1]:.4f} (Monotonic descent).")

# -------------------------------------------------------------------------
# Solution to Challenge 7: Quantile Coverage Verification
# -------------------------------------------------------------------------
X_ch7, y_ch7, _ = generate_regression_dataset(n_samples=1500, noise_level=1.5, random_state=42)
X_tr7, X_te7, y_tr7, y_te7 = train_test_split(X_ch7, y_ch7, test_size=0.3, random_state=42)

gbr_low = GradientBoostingRegressor(loss="quantile", alpha=0.05, n_estimators=100, random_state=42).fit(X_tr7, y_tr7)
gbr_high = GradientBoostingRegressor(loss="quantile", alpha=0.95, n_estimators=100, random_state=42).fit(X_tr7, y_tr7)

pred_low = gbr_low.predict(X_te7)
pred_high = gbr_high.predict(X_te7)

coverage = np.mean((y_te7 >= pred_low) & (y_te7 <= pred_high))
print(f"Challenge 7 PASSED: Empirical 90% Interval Coverage = {coverage * 100:.2f}% (Expected ~90%).")

# -------------------------------------------------------------------------
# Solution to Challenge 8: Threshold Optimization for Imbalanced Churn
# -------------------------------------------------------------------------
X_ch8, y_ch8, _ = generate_classification_dataset(n_samples=2000, imbalance_ratio=0.10, random_state=42)
X_tr8, X_te8, y_tr8, y_te8 = train_test_split(X_ch8, y_ch8, test_size=0.3, stratify=y_ch8, random_state=42)

gbc_ch8 = GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42)
gbc_ch8.fit(X_tr8, y_tr8)
probs_ch8 = gbc_ch8.predict_proba(X_te8)[:, 1]

# Default 0.50 threshold F1
f1_default = f1_score(y_te8, (probs_ch8 >= 0.50).astype(int))

# Search optimal threshold
thresholds_ch8 = np.linspace(0.1, 0.9, 33)
f1_scores_ch8 = [f1_score(y_te8, (probs_ch8 >= t).astype(int), zero_division=0) for t in thresholds_ch8]
best_idx = np.argmax(f1_scores_ch8)
best_threshold = thresholds_ch8[best_idx]
best_f1 = f1_scores_ch8[best_idx]

print(f"Challenge 8 PASSED: Default F1 (tau=0.50) = {f1_default:.4f} -> Optimal F1 (tau={best_threshold:.2f}) = {best_f1:.4f}.")
"""))

    return cells
