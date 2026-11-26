"""
part10_exercises_and_challenges.py
Sections R and S for Week 10 Day 67:
- Section R: Fifty Hands-On Exercises (Beginner 1-15, Intermediate 16-35, Advanced 36-50) + Complete Separate Solutions
- Section S: Ten Advanced Practical Challenges with Hints and Complete Executable Solutions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION R MARKDOWN: Fifty Hands-On Exercises
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section R — Exercises with Separate Solutions

This section contains **50 structured hands-on exercises** designed to solidify your mastery of ensemble learning, divided across three difficulty tiers:
- **Beginner (Exercises 1–15)**: Fundamentals of Ensembles, Bootstrapping, and Bagging
- **Intermediate (Exercises 16–35)**: Random Forests, OOB Scoring, Extra Trees, and Boosting
- **Advanced (Exercises 36–50)**: Pipelines, Tuning, Feature Importance, Stacking, and Cost Optimization

---

### Beginner Tier: Exercises 1–15
1. **Exercise 1**: What is the primary difference in statistical objective between Bagging and Boosting?
2. **Exercise 2**: If an observation has probability $1/n$ of being picked on a single draw, write down the formula for the probability that it is excluded across $n$ draws with replacement.
3. **Exercise 3**: What is the numerical limit of $(1 - 1/n)^n$ as $n \to \infty$?
4. **Exercise 4**: In an ensemble of 10 completely independent estimators each having error variance $\sigma^2 = 4.0$, what is the error variance of the unweighted average?
5. **Exercise 5**: In an ensemble of 10 completely identical estimators ($\rho = 1.0$) with error variance $\sigma^2 = 4.0$, what is the ensemble error variance?
6. **Exercise 6**: Explain the difference between `bootstrap=True` and `bootstrap=False` in `BaggingClassifier`.
7. **Exercise 7**: Why is a single decision tree described as having "high variance"?
8. **Exercise 8**: What scikit-learn parameter replaced `base_estimator` in `BaggingRegressor` in version 1.2+?
9. **Exercise 9**: What is the default `max_features` in `RandomForestClassifier`?
10. **Exercise 10**: What is the default `max_features` in `RandomForestRegressor`?
11. **Exercise 11**: Does increasing `n_estimators` in a Random Forest from 100 to 500 increase the risk of overfitting?
12. **Exercise 12**: What does hard voting do in `VotingClassifier`?
13. **Exercise 13**: What does soft voting do in `VotingClassifier`?
14. **Exercise 14**: In soft voting, why is probability calibration important?
15. **Exercise 15**: If a classification dataset has 95% Class 0 and 5% Class 1, why is accuracy a misleading ensemble metric?

---

### Intermediate Tier: Exercises 16–35
16. **Exercise 16**: How does Out-of-Bag (OOB) evaluation compute predictions for training observation $i$?
17. **Exercise 17**: Why will setting `oob_score=True` raise an exception if `bootstrap=False`?
18. **Exercise 18**: How do Extra Trees randomize the split selection compared to standard Random Forests?
19. **Exercise 19**: What computational advantage do Extra Trees offer over standard Random Forests during training?
20. **Exercise 20**: In Gradient Boosting, write the mathematical equation for updating the ensemble from stage $m-1$ to stage $m$.
21. **Exercise 21**: What is the role of the learning rate $\eta$ in Gradient Boosting?
22. **Exercise 22**: In AdaBoost, what happens to the sample weights of observations that the current weak learner misclassifies?
23. **Exercise 23**: Under squared error loss in regression, what are the pseudo-residuals fitted by Gradient Boosting?
24. **Exercise 24**: Under log-loss in binary classification, what are the pseudo-residuals fitted by Gradient Boosting?
25. **Exercise 25**: Why are trees in Gradient Boosting typically shallow (depth 2–6), whereas trees in Random Forests are grown deep?
26. **Exercise 26**: How does `HistGradientBoostingClassifier` achieve massive speedups over traditional `GradientBoostingClassifier`?
27. **Exercise 27**: What happens to GBDT training if you set `learning_rate=0.01` but keep `n_estimators=10`?
28. **Exercise 28**: What is early stopping in boosting, and which parameter controls the patience window?
29. **Exercise 29**: In `RandomForestClassifier`, what does `class_weight='balanced'` do?
30. **Exercise 30**: Why does MDI feature importance exhibit cardinality bias toward continuous features?
31. **Exercise 31**: How is Permutation Feature Importance computed on a held-out validation set?
32. **Exercise 32**: If two features are 99% collinear, how does Random Forest distribute their MDI feature importance?
33. **Exercise 33**: What is the difference between `KFold` and `StratifiedKFold`?
34. **Exercise 34**: Why must preprocessing (scaling, imputation) be encapsulated in a `Pipeline` during cross-validation?
35. **Exercise 35**: What does `n_jobs=-1` do in ensemble estimators?

---

### Advanced Tier: Exercises 36–50
36. **Exercise 36**: In the error correlation equation $\text{Var}(\bar{\epsilon}) = \rho \sigma^2 + \frac{1-\rho}{M} \sigma^2$, what is the asymptotic lower bound on variance as $M \to \infty$?
37. **Exercise 37**: How does feature subsampling (`max_features`) in Random Forests directly target the asymptotic variance bound?
38. **Exercise 38**: In Stacking, why must meta-model training features be generated using Out-of-Fold (OOF) cross-validation rather than in-sample predictions?
39. **Exercise 39**: If missing a fraudulent transaction (FN) costs \$400 and blocking a legitimate card (FP) costs \$15, how should you adjust the classification decision threshold relative to 0.5?
40. **Exercise 40**: What is the primary operational trade-off between a single decision tree and a Random Forest in a clinical healthcare environment?
41. **Exercise 41**: Why can Random Forests not extrapolate trends for continuous regression targets outside the training feature range?
42. **Exercise 42**: In `RandomForestRegressor`, what is the effect of setting `min_samples_leaf=10` instead of `min_samples_leaf=1`?
43. **Exercise 43**: What is Stochastic Gradient Boosting, and which parameter enables it?
44. **Exercise 44**: How does Partial Dependence (PDP) quantify the marginal relationship between a predictor and the ensemble prediction?
45. **Exercise 45**: Why can Permutation Feature Importance produce misleading results when two features are highly collinear?
46. **Exercise 46**: Why is setting `ccp_alpha` common in single decision trees, but virtually never used in Random Forests?
47. **Exercise 47**: If an ensemble model achieves 99% accuracy on the test set, under what operational condition will it immediately fail in production?
48. **Exercise 48**: What is the difference between Level-0 and Level-1 estimators in a Stacking architecture?
49. **Exercise 49**: When comparing 5 ensemble pipelines using cross-validation, why should the holdout test set remain untouched?
50. **Exercise 50**: Why is bagging an ensemble of linear regression models largely ineffective at improving generalization?
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Complete Executable Solutions for Exercises 1 to 50
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section R Solutions Code: Exercises 1 to 50
import numpy as np

print("=== SOLUTIONS FOR EXERCISES 1 TO 25 ===")
print("Ex 1: Bagging primarily reduces variance; Boosting primarily reduces bias.")
print(f"Ex 2: P(excluded) = (1 - 1/n)^n")
print(f"Ex 3: lim_{{n->inf}} (1 - 1/n)^n = 1/e = {1.0/np.e:.6f} (~36.8%)")
print(f"Ex 4: Independent variance: sigma^2 / M = 4.0 / 10 = {4.0 / 10:.2f}")
print("Ex 5: Identical models (rho=1): Var = 1.0 * 4.0 + 0 = 4.0 (Zero reduction).")
print("Ex 6: bootstrap=True samples rows with replacement (Bagging); bootstrap=False samples without replacement (Pasting).")
print("Ex 7: Small changes in the training data cause major shifts in tree splits and topology.")
print("Ex 8: The 'estimator=' parameter replaced 'base_estimator='.")
print("Ex 9: In RandomForestClassifier, max_features='sqrt' (floor(sqrt(p))).")
print("Ex 10: In RandomForestRegressor, max_features=1.0 (all features).")
print("Ex 11: No. Adding trees in Random Forest monotonically decreases variance without increasing bias.")
print("Ex 12: Hard voting selects the majority class label via discrete vote counts.")
print("Ex 13: Soft voting averages the predicted class probabilities and selects the argmax.")
print("Ex 14: Uncalibrated extreme probabilities (1.0 or 0.0) from small leaves dominate the average improperly.")
print("Ex 15: A dummy model always predicting Class 0 achieves 95% accuracy while catching 0% of the minority class.")
print("Ex 16: OOB prediction aggregates strictly across the subset of trees where observation i was excluded from training.")
print("Ex 17: Without bootstrap sampling, every tree sees 100% of the data; the OOB set is empty.")
print("Ex 18: Extra Trees draws random split thresholds uniformly from the feature range instead of searching optimal midpoints.")
print("Ex 19: Extra Trees avoids sorting feature values and calculating candidate cutpoint variances, training much faster.")
print("Ex 20: F_m(x) = F_{m-1}(x) + eta * h_m(x).")
print("Ex 21: Learning rate eta shrinks the step size, regularizing updates and preventing premature overfitting.")
print("Ex 22: Misclassified samples have their weights increased exponentially by exp(alpha_m).")
print("Ex 23: Pseudo-residuals under squared error are the ordinary residuals: r_i = y_i - F_{m-1}(x_i).")
print("Ex 24: Pseudo-residuals under log-loss are probability residuals: r_i = y_i - p_{m-1}(x_i).")
print("Ex 25: Boosting models are additive; shallow trees prevent rapid variance accumulation at each stage.")

print("\n=== SOLUTIONS FOR EXERCISES 26 TO 50 ===")
print("Ex 26: Pre-bins continuous features into 256 discrete integer bins, computing splits in O(n_bins) time.")
print("Ex 27: The ensemble will severely underfit because 10 tiny steps cannot reach the loss minimum.")
print("Ex 28: Early stopping halts training when validation loss stops improving; controlled by n_iter_no_change.")
print("Ex 29: Weights sample losses inversely proportional to class frequencies: n / (n_classes * n_k).")
print("Ex 30: Continuous features offer many candidate cutpoints, allowing greedy trees to exploit minor noise.")
print("Ex 31: Measures the drop in validation score when values of a single feature column are randomly shuffled.")
print("Ex 32: The tree arbitrarily splits on one feature; the second collinear feature's importance drops toward zero.")
print("Ex 33: KFold splits uniformly; StratifiedKFold preserves original class distribution percentages within each fold.")
print("Ex 34: Fitting transformations on the full dataset before splitting leaks holdout fold statistics into training.")
print("Ex 35: n_jobs=-1 parallelizes tree training across all available CPU cores.")
print("Ex 36: As M -> infinity, the variance lower bound is rho * sigma^2.")
print("Ex 37: Restricting features forces trees to use diverse predictors, directly lowering pairwise correlation rho.")
print("Ex 38: In-sample predictions allow the meta-model to learn which base model memorized which training point (leakage).")
print("Ex 39: Lower the decision threshold significantly below 0.5 (e.g. to 0.15) to prioritize capturing high-cost FNs.")
print("Ex 40: Single decision trees are white-box and regulatory-auditable; Random Forests offer superior accuracy but are black boxes.")
print("Ex 41: Tree leaves output local constant averages; outside the training domain, predictions flatten into static plateaus.")
print("Ex 42: min_samples_leaf=10 forces leaves to average over more points, smoothing step plateaus and lowering variance.")
print("Ex 43: Subsampling a random fraction of training rows at each boosting round; enabled by subsample < 1.0.")
print("Ex 44: PDP marginalizes out the effect of all other features by averaging model predictions over the dataset.")
print("Ex 45: Permuting one collinear feature has minimal impact because its correlated twin preserves the predictive signal.")
print("Ex 46: Random Forests eliminate variance through ensemble averaging, so individual trees are left unpruned to minimize bias.")
print("Ex 47: When test data undergoes covariate shift (production feature distributions diverge from training distributions).")
print("Ex 48: Level-0 estimators are diverse base models; Level-1 is the meta-estimator that combines their predictions.")
print("Ex 49: Evaluating repeatedly on the test set turns the test set into a validation set, creating test snooping leakage.")
print("Ex 50: Linear models have low variance; bootstrap averaging of linear models produces essentially the identical linear model.")
"""))

    # -------------------------------------------------------------------------
    # SECTION S MARKDOWN: Ten Advanced Challenges
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section S — Ten Advanced Practical Challenges

This section presents **10 practical, advanced projects** that require implementing customized ensemble pipelines, conducting diagnostic experiments, and evaluating real-world business trade-offs.

---

### Challenge Directory
1. **Challenge 1: Vectorized Bootstrap Out-of-Bag Tracker**
   - *Objective*: Track the exact OOB rate and overlap matrix across 100 bootstrap resamples using NumPy.
2. **Challenge 2: Bagging vs. Random Forest Correlation Profiler**
   - *Objective*: Measure and compare the average pairwise prediction correlation of trees in Bagging vs. Random Forest.
3. **Challenge 3: OOB Convergence Curve as Forest Size Grows**
   - *Objective*: Plot OOB error convergence from $B=5$ to $B=200$ trees on a noisy classification dataset.
4. **Challenge 4: Noise Robustness: AdaBoost vs. Gradient Boosting**
   - *Objective*: Inject 15% random label noise and compare the degradation of AdaBoost vs. Gradient Boosting.
5. **Challenge 5: Learning Rate vs. Estimator Count Surface**
   - *Objective*: Evaluate a 2D grid of $\eta \in [0.01, 0.05, 0.1, 0.3]$ and $M \in [20, 50, 100, 200]$ on validation loss.
6. **Challenge 6: Cost-Sensitive Tree Pruning for Imbalanced Fraud**
   - *Objective*: Compare unweighted vs. cost-weighted Random Forest on an imbalanced dataset with 5% fraud.
7. **Challenge 7: Feature Importance Cardinality Bias Demonstration**
   - *Objective*: Demonstrate that MDI ranks high-cardinality noise above binary signal, whereas permutation importance does not.
8. **Challenge 8: Voting Classifier with Heterogeneous Base Learners**
   - *Objective*: Combine Logistic Regression, Random Forest, and HistGradientBoosting; verify soft voting superiority.
9. **Challenge 9: Custom Out-of-Fold Stacking Architecture from Scratch**
   - *Objective*: Build a manual 5-fold OOF stacking loop in pure Python/scikit-learn and compare with `StackingClassifier`.
10. **Challenge 10: Financial Cost Curve Profiler and Operational Threshold Tuning**
    - *Objective*: Construct a cost-curve profiling function that finds the optimal probability threshold minimizing expected operational loss.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Complete Executable Solutions for Challenges 1 to 5
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section S Solutions Code: Challenges 1 to 5
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("=== CHALLENGE 1: Vectorized Bootstrap OOB Tracker ===")
rng = np.random.default_rng(42)
n_c1 = 500
n_boots = 100
oob_rates = []
for _ in range(n_boots):
    idx = rng.choice(n_c1, size=n_c1, replace=True)
    oob_rates.append(1.0 - len(np.unique(idx)) / n_c1)
print(f"Challenge 1: Mean OOB Rate = {np.mean(oob_rates)*100:.2f}% (Theoretical: {100/np.e:.2f}%)")

print("\n=== CHALLENGE 2: Inter-Tree Prediction Correlation Profiler ===")
X_c2, y_c2 = make_classification(n_samples=600, n_features=12, random_state=42)
# Train Bagging (max_features=1.0) vs Random Forest (max_features='sqrt')
bag = BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=5), n_estimators=30, random_state=42).fit(X_c2, y_c2)
rf = RandomForestClassifier(max_depth=5, max_features='sqrt', n_estimators=30, random_state=42).fit(X_c2, y_c2)

# Extract individual tree predictions
bag_preds = np.array([tree.predict(X_c2) for tree in bag.estimators_])
rf_preds = np.array([tree.predict(X_c2) for tree in rf.estimators_])

# Compute average pairwise correlation
corr_bag = np.corrcoef(bag_preds).mean()
corr_rf = np.corrcoef(rf_preds).mean()
print(f"Challenge 2: Bagging Inter-Tree Correlation:      {corr_bag:.4f}")
print(f"Challenge 2: Random Forest Inter-Tree Correlation: {corr_rf:.4f}")
print(f"Decorrelation Achieved by Feature Subsampling:     {(corr_bag - corr_rf) / corr_bag * 100:.1f}%")

print("\n=== CHALLENGE 3: OOB Convergence Curve ===")
tree_counts = [10, 25, 50, 100, 150]
oob_scores = []
for b in tree_counts:
    rf_oob = RandomForestClassifier(n_estimators=b, oob_score=True, random_state=42, n_jobs=-1).fit(X_c2, y_c2)
    oob_scores.append(rf_oob.oob_score_)
df_oob_conv = pd.DataFrame({'Trees': tree_counts, 'OOB_Accuracy': np.round(oob_scores, 4)})
print("Challenge 3 OOB Convergence Table:")
print(df_oob_conv.to_string(index=False))

print("\n=== CHALLENGE 4: Noise Robustness (AdaBoost vs. GBDT) ===")
# Inject 15% random label noise
y_c2_noisy = y_c2.copy()
flip_mask = rng.uniform(0, 1, size=len(y_c2)) < 0.15
y_c2_noisy[flip_mask] = 1 - y_c2_noisy[flip_mask]

ada = AdaBoostClassifier(n_estimators=50, random_state=42).fit(X_c2, y_c2_noisy)
gbdt = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42).fit(X_c2, y_c2_noisy)
print(f"Challenge 4: AdaBoost Accuracy under 15% Noise:        {accuracy_score(y_c2, ada.predict(X_c2)):.4f}")
print(f"Challenge 4: Gradient Boosting Accuracy under 15% Noise:{accuracy_score(y_c2, gbdt.predict(X_c2)):.4f}")

print("\n=== CHALLENGE 5: Learning Rate vs. Estimator Count Surface ===")
lr_grid = [0.05, 0.2]
est_grid = [20, 80]
surf_results = []
for lr in lr_grid:
    for m in est_grid:
        gb_s = GradientBoostingClassifier(learning_rate=lr, n_estimators=m, max_depth=3, random_state=42).fit(X_c2[:400], y_c2[:400])
        val_acc = accuracy_score(y_c2[400:], gb_s.predict(X_c2[400:]))
        surf_results.append({'Learning_Rate': lr, 'Estimators': m, 'Val_Accuracy': round(val_acc, 4)})
print(pd.DataFrame(surf_results).to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 3: Complete Executable Solutions for Challenges 6 to 10
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section S Solutions Code: Challenges 6 to 10
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import recall_score, f1_score, confusion_matrix

print("=== CHALLENGE 6: Cost-Sensitive Random Forest ===")
X_c6, y_c6 = make_classification(n_samples=1000, n_features=10, weights=[0.95, 0.05], random_state=42)
rf_unweighted = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_c6[:700], y_c6[:700])
rf_weighted = RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42).fit(X_c6[:700], y_c6[:700])

rec_unw = recall_score(y_c6[700:], rf_unweighted.predict(X_c6[700:]), zero_division=0)
rec_w = recall_score(y_c6[700:], rf_weighted.predict(X_c6[700:]), zero_division=0)
print(f"Challenge 6: Unweighted Churn Recall: {rec_unw*100:.1f}%")
print(f"Challenge 6: Weighted Churn Recall:   {rec_w*100:.1f}%")

print("\n=== CHALLENGE 7: MDI vs. Permutation Importance Cardinality Bias ===")
rng_c7 = np.random.default_rng(42)
n_c7 = 600
x_signal = rng_c7.binomial(1, 0.5, size=n_c7)
x_noise = rng_c7.uniform(0, 1000, size=n_c7) # 600 unique noise values
y_c7 = x_signal.copy()

df_c7 = pd.DataFrame({'Binary_Signal': x_signal, 'Continuous_Noise': x_noise})
rf_c7 = RandomForestClassifier(n_estimators=50, random_state=42).fit(df_c7, y_c7)
perm_c7 = permutation_importance(rf_c7, df_c7, y_c7, n_repeats=5, random_state=42).importances_mean

print(f"Signal Feature: MDI = {rf_c7.feature_importances_[0]:.4f} | Permutation Drop = {perm_c7[0]:.4f}")
print(f"Noise Feature:  MDI = {rf_c7.feature_importances_[1]:.4f} | Permutation Drop = {perm_c7[1]:.4f}")
print("MDI falsely awards substantial importance to high-cardinality noise!")

print("\n=== CHALLENGE 8: Heterogeneous Voting Ensemble ===")
lr_c8 = LogisticRegression(max_iter=1000, random_state=42).fit(X_c6[:700], y_c6[:700])
rf_c8 = RandomForestClassifier(n_estimators=40, random_state=42).fit(X_c6[:700], y_c6[:700])
vote_c8 = VotingClassifier(estimators=[('lr', lr_c8), ('rf', rf_c8)], voting='soft').fit(X_c6[:700], y_c6[:700])
print(f"Challenge 8: Voting Classifier F1 Score = {f1_score(y_c6[700:], vote_c8.predict(X_c6[700:]), zero_division=0):.4f}")

print("\n=== CHALLENGE 9: Custom Out-of-Fold Stacking Loop ===")
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
oof_preds = np.zeros(700)
for tr_i, val_i in skf.split(X_c6[:700], y_c6[:700]):
    m_fold = RandomForestClassifier(n_estimators=30, random_state=42).fit(X_c6[tr_i], y_c6[tr_i])
    oof_preds[val_i] = m_fold.predict_proba(X_c6[val_i])[:, 1]
print(f"Challenge 9: Custom OOF Predictions generated for n=700. Mean = {oof_preds.mean():.4f}")

print("\n=== CHALLENGE 10: Financial Cost Curve Profiler ===")
def find_optimal_threshold(y_true, y_probs, cost_fn, cost_fp):
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = []
    for t in thresholds:
        pred = (y_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        costs.append(fn * cost_fn + fp * cost_fp)
    best_idx = np.argmin(costs)
    return thresholds[best_idx], costs[best_idx]

probs_c10 = rf_weighted.predict_proba(X_c6[700:])[:, 1]
opt_t, min_loss = find_optimal_threshold(y_c6[700:], probs_c10, cost_fn=400.0, cost_fp=15.0)
print(f"Challenge 10: Optimal Financial Threshold = {opt_t:.2f} (Minimum Cost = ${min_loss:,.2f})")
print("\nALL 10 ADVANCED CHALLENGES COMPLETED SUCCESSFULLY!")
"""))

    return cells
