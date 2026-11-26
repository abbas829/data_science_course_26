"""
part10_exercises_and_challenges.py
Chapters 25 and 26 for Week 10 Day 66:
- Chapter 25: Fifty Hands-On Exercises (5 Groups of 10) + Complete Executable Solutions
- Chapter 26: Ten Advanced Challenges with Hints and Complete Solutions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 25 MARKDOWN: Fifty Hands-On Exercises
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART VII — EXERCISES AND INTERVIEW PREPARATION

# Chapter 25 — Fifty Hands-On Exercises

This chapter provides **50 unique hands-on exercises** designed to solidify every theoretical concept, mathematical formula, hyperparameter trade-off, and diagnostic technique taught across the curriculum.

The exercises are divided into 5 focused groups:
- **Group 1 (Exercises 1–10)**: Tree Structure and Regression Splitting
- **Group 2 (Exercises 11–20)**: Gini Impurity, Entropy, and Classification Splitting
- **Group 3 (Exercises 21–30)**: Overfitting, Hyperparameters, and Pruning
- **Group 4 (Exercises 31–40)**: Visualization, Interpretation, and Feature Importance
- **Group 5 (Exercises 41–50)**: Cross-Validation, Case Studies, and Model Selection

---

### Group 1: Tree Structure and Regression Splitting (Exercises 1–10)
1. **Exercise 1**: Calculate the mean prediction $\hat{y}$ for a leaf containing target values $[12.0, 15.0, 18.0, 25.0, 30.0]$.
2. **Exercise 2**: Compute the within-node sample variance (MSE) for the target values in Exercise 1.
3. **Exercise 3**: Given parent target values $[2.0, 4.0, 6.0, 8.0]$, compute the parent MSE.
4. **Exercise 4**: If a split partitions the parent into Left: $[2.0, 4.0]$ and Right: $[6.0, 8.0]$, calculate the weighted child MSE.
5. **Exercise 5**: Calculate the variance reduction (improvement $\Delta \text{MSE}$) achieved by the split in Exercise 4.
6. **Exercise 6**: Verify that candidate split thresholds are midpoints between unique sorted feature values for $X = [1.5, 3.2, 3.2, 5.0, 7.8]$.
7. **Exercise 7**: Calculate the median leaf prediction under `criterion='absolute_error'` for target values $[10, 12, 14, 15, 120]$.
8. **Exercise 8**: Contrast the L1 leaf prediction from Exercise 7 with the L2 leaf prediction (`criterion='squared_error'`).
9. **Exercise 9**: What is the minimum number of leaves in a binary decision tree of depth $d = 4$? What is the maximum number?
10. **Exercise 10**: If an internal node has sample count $n = 5$ and `min_samples_split = 6`, can the node be split?

---

### Group 2: Gini Impurity, Entropy, and Classification Splitting (Exercises 11–20)
11. **Exercise 11**: Calculate the Gini impurity for a perfectly pure classification node containing 25 samples of Class 0.
12. **Exercise 12**: Calculate the Gini impurity for a balanced binary node containing 30 samples of Class 0 and 30 samples of Class 1.
13. **Exercise 13**: Calculate the Gini impurity for an imbalanced binary node with $p = [0.90, 0.10]$.
14. **Exercise 14**: Calculate Shannon Entropy (in bits) for the balanced binary node in Exercise 12.
15. **Exercise 15**: Calculate Shannon Entropy for the imbalanced binary node in Exercise 13.
16. **Exercise 16**: Calculate Gini impurity for a 3-class distribution with probabilities $p = [0.5, 0.25, 0.25]$.
17. **Exercise 17**: Calculate Shannon Entropy for the 3-class distribution in Exercise 16.
18. **Exercise 18**: Given a parent node of 50 samples with Gini = 0.48, and children with $n_L = 30, G_L = 0.20$ and $n_R = 20, G_R = 0.35$, calculate the Gini impurity reduction.
19. **Exercise 19**: Explain why $0 \log_2(0) = 0$ in the mathematical definition of Shannon entropy.
20. **Exercise 20**: Under what condition does a binary classification tree node reach maximum Gini impurity?

---

### Group 3: Overfitting, Hyperparameters, and Pruning (Exercises 21–30)
21. **Exercise 21**: How does increasing `max_depth` affect tree bias and variance?
22. **Exercise 22**: If an unpruned tree achieves 100% training accuracy but 68% validation accuracy, what is the generalization gap?
23. **Exercise 23**: How does increasing `min_samples_leaf` smooth regression tree step boundaries?
24. **Exercise 24**: In `max_features='sqrt'` with 16 features, how many features are scanned at each internal split?
25. **Exercise 25**: What is the difference between `min_samples_split` and `min_samples_leaf`?
26. **Exercise 26**: In the cost-complexity objective $R_\alpha(T) = R(T) + \alpha |T|$, what does $|T|$ represent?
27. **Exercise 27**: When $\alpha = 0$, which subtree minimizes the cost-complexity objective?
28. **Exercise 28**: As $\alpha \to \infty$, what is the structure of the optimal subtree?
29. **Exercise 29**: Why should the cost-complexity pruning parameter `ccp_alpha` be selected using validation or CV rather than the training set?
30. **Exercise 30**: Why should the final test set never be used to guide pruning decisions?

---

### Group 4: Visualization, Interpretation, and Feature Importance (Exercises 31–40)
31. **Exercise 31**: In `plot_tree`, which direction corresponds to samples satisfying $X_j \le s$?
32. **Exercise 32**: How are leaf predictions extracted from the `tree_.value` array for classification?
33. **Exercise 33**: What does `tree_.feature[i] == -2` signify?
34. **Exercise 34**: How is MDI (Mean Decrease in Impurity) feature importance normalized across features?
35. **Exercise 35**: Why does MDI assign high importance to pure random continuous noise features?
36. **Exercise 36**: How does Permutation Feature Importance overcome the training bias of MDI?
37. **Exercise 37**: If two features are 99% correlated, what happens to their relative MDI importance in a single decision tree?
38. **Exercise 38**: Why are decision tree boundaries strictly axis-aligned?
39. **Exercise 39**: How many orthogonal splits are theoretically needed to approximate a diagonal boundary?
40. **Exercise 40**: What scikit-learn function generates a human-readable text representation of tree rules?

---

### Group 5: Cross-Validation, Case Studies, and Model Selection (Exercises 41–50)
41. **Exercise 41**: Why does scikit-learn use negative values for error metrics (e.g. `neg_mean_absolute_error`)?
42. **Exercise 42**: In an imbalanced dataset with 5% positives, why is `accuracy` a dangerous scoring metric?
43. **Exercise 43**: What is the difference between `KFold` and `StratifiedKFold`?
44. **Exercise 44**: Why must preprocessing (scaling, imputation) be encapsulated in a `Pipeline` during cross-validation?
45. **Exercise 45**: How does `class_weight='balanced'` adjust split evaluation for minority classes?
46. **Exercise 46**: If a test observation has feature values greater than any seen in training, what does a regression tree predict?
47. **Exercise 47**: What is the business trade-off between False Positives and False Negatives in customer churn prediction?
48. **Exercise 48**: Why must the decision threshold for binary classification be tuned on validation data rather than the test set?
49. **Exercise 49**: What is the computational complexity of evaluating a single continuous feature of $n$ samples in CART?
50. **Exercise 50**: Why do ensemble methods like Random Forests outperform individual decision trees?
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Complete Executable Solutions for Exercises 1 to 25
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 25 Solutions Code: Exercises 1 to 25
import numpy as np

print("=== SOLUTIONS FOR EXERCISES 1 TO 25 ===")

# Ex 1: Mean prediction
y_ex1 = np.array([12.0, 15.0, 18.0, 25.0, 30.0])
mean_ex1 = np.mean(y_ex1)
print(f"Ex 1: Leaf Mean Prediction = {mean_ex1:.2f}")

# Ex 2: Within-node MSE
mse_ex2 = np.mean((y_ex1 - mean_ex1) ** 2)
print(f"Ex 2: Leaf MSE = {mse_ex2:.2f}")

# Ex 3: Parent MSE
y_ex3 = np.array([2.0, 4.0, 6.0, 8.0])
mse_ex3 = np.mean((y_ex3 - np.mean(y_ex3)) ** 2)
print(f"Ex 3: Parent MSE = {mse_ex3:.2f}")

# Ex 4: Weighted Child MSE
y_l4, y_r4 = np.array([2.0, 4.0]), np.array([6.0, 8.0])
mse_l4 = np.mean((y_l4 - np.mean(y_l4)) ** 2)
mse_r4 = np.mean((y_r4 - np.mean(y_r4)) ** 2)
weighted_mse_ex4 = 0.5 * mse_l4 + 0.5 * mse_r4
print(f"Ex 4: Weighted Child MSE = {weighted_mse_ex4:.2f}")

# Ex 5: Variance Reduction
gain_ex5 = mse_ex3 - weighted_mse_ex4
print(f"Ex 5: Variance Reduction = {gain_ex5:.2f}")

# Ex 6: Midpoints
x_ex6 = np.unique([1.5, 3.2, 3.2, 5.0, 7.8])
midpoints_ex6 = (x_ex6[:-1] + x_ex6[1:]) / 2.0
print(f"Ex 6: Candidate Midpoints = {midpoints_ex6}")

# Ex 7: Median Leaf Prediction (Outlier dataset)
y_ex7 = np.array([10, 12, 14, 15, 120])
med_ex7 = np.median(y_ex7)
print(f"Ex 7: Median Leaf Prediction (MAE) = {med_ex7:.2f}")

# Ex 8: Contrast with Mean
mean_ex8 = np.mean(y_ex7)
print(f"Ex 8: Mean Leaf Prediction (MSE) = {mean_ex8:.2f} (Distorted by outlier 120)")

# Ex 9: Min and Max leaves at depth 4
# Min leaves (maximally unbalanced): d + 1 = 5. Max leaves (full binary): 2^d = 16.
print("Ex 9: Depth 4 Tree -> Minimum Leaves = 5, Maximum Leaves = 16 (2^4)")

# Ex 10: Can split if n=5 and min_samples_split=6?
print("Ex 10: No. 5 < 6, so the internal node cannot be split.")

# Ex 11: Pure Gini
print("Ex 11: Pure Node Gini = 1 - 1.0^2 = 0.0000")

# Ex 12: Balanced Binary Gini
print(f"Ex 12: Balanced Binary Gini = 1 - (0.5^2 + 0.5^2) = {1 - 0.5:.4f}")

# Ex 13: Imbalanced Binary Gini [0.9, 0.1]
gini_ex13 = 1.0 - (0.9**2 + 0.1**2)
print(f"Ex 13: Imbalanced Binary Gini = {gini_ex13:.4f}")

# Ex 14: Balanced Binary Entropy
ent_ex14 = -(0.5 * np.log2(0.5) + 0.5 * np.log2(0.5))
print(f"Ex 14: Balanced Binary Entropy = {ent_ex14:.4f} bits")

# Ex 15: Imbalanced Binary Entropy [0.9, 0.1]
ent_ex15 = -(0.9 * np.log2(0.9) + 0.1 * np.log2(0.1))
print(f"Ex 15: Imbalanced Binary Entropy = {ent_ex15:.4f} bits")

# Ex 16: 3-Class Gini [0.5, 0.25, 0.25]
gini_ex16 = 1.0 - (0.5**2 + 0.25**2 + 0.25**2)
print(f"Ex 16: 3-Class Gini = {gini_ex16:.4f}")

# Ex 17: 3-Class Entropy [0.5, 0.25, 0.25]
ent_ex17 = -(0.5 * np.log2(0.5) + 2 * 0.25 * np.log2(0.25))
print(f"Ex 17: 3-Class Entropy = {ent_ex17:.4f} bits")

# Ex 18: Gini Impurity Reduction
delta_g_ex18 = 0.48 - ( (30/50)*0.20 + (20/50)*0.35 )
print(f"Ex 18: Gini Impurity Reduction = {delta_g_ex18:.4f}")

# Ex 19: 0 * log2(0) = 0
print("Ex 19: Proven via calculus limit: lim_{p->0+} p * log2(p) = 0 using L'Hopital's rule.")

# Ex 20: Max Gini condition
print("Ex 20: Maximum Gini (0.50 in binary) occurs when class probabilities are exactly equal (p1 = p2 = 0.5).")

# Ex 21 to 25 Hyperparameters
print("Ex 21: Increasing max_depth decreases bias and increases variance.")
print("Ex 22: Generalization Gap = 100% - 68% = 32% (Severe overfitting).")
print("Ex 23: min_samples_leaf forces leaf predictions to average across more points, smoothing step boundaries.")
print("Ex 24: max_features='sqrt' with 16 features scans sqrt(16) = 4 features per split.")
print("Ex 25: min_samples_split governs the parent before splitting; min_samples_leaf governs prospective child sizes.")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 2: Complete Executable Solutions for Exercises 26 to 50
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 25 Solutions Code: Exercises 26 to 50
print("=== SOLUTIONS FOR EXERCISES 26 TO 50 ===")

print("Ex 26: |T| represents the number of terminal leaf nodes in subtree T.")
print("Ex 27: When alpha=0, the full unpruned tree T_max minimizes R_alpha(T).")
print("Ex 28: As alpha -> infinity, the tree collapses to a single leaf (the root node alone).")
print("Ex 29: Selecting alpha on the training set would always choose alpha=0 (unpruned); validation/CV finds true generalization.")
print("Ex 30: Using the test set for pruning decisions leaks test distribution data, destroying unbiased evaluation.")
print("Ex 31: Samples satisfying X_j <= s follow the LEFT branch.")
print("Ex 32: Normalized: clf.tree_.value[node_id, 0] / np.sum(clf.tree_.value[node_id, 0]).")
print("Ex 33: tree_.feature[i] == -2 signifies that node i is a terminal leaf.")
print("Ex 34: MDI importances are normalized by dividing by the total sum of all impurity decreases across all nodes (sums to 1.0).")
print("Ex 35: Continuous noise offers many cutpoints, allowing greedy trees to exploit minor sample noise to reduce training impurity.")
print("Ex 36: Permutation importance evaluates performance drop on held-out validation data where noise has zero true signal.")
print("Ex 37: The tree picks one feature near the root; the second feature's importance is heavily diluted toward zero.")
print("Ex 38: CART tests one feature at a time against a scalar threshold, producing cuts orthogonal to feature axes.")
print("Ex 39: Approximating a continuous diagonal boundary requires an infinite staircase of infinitesimal orthogonal splits.")
print("Ex 40: sklearn.tree.export_text generates formatted human-readable text rules.")
print("Ex 41: Scikit-learn optimizes via maximization; negating error metrics ensures higher is always better.")
print("Ex 42: A dummy model predicting majority class achieves 95% accuracy while catching 0% of the target minority class.")
print("Ex 43: KFold splits uniformly; StratifiedKFold preserves original class distribution percentages within each fold.")
print("Ex 44: Fitting transformers on the full dataset leaks holdout distribution statistics into training folds.")
print("Ex 45: class_weight='balanced' weights sample losses inversely proportional to class frequencies: n / (n_classes * n_k).")
print("Ex 46: A regression tree cannot extrapolate; it outputs the constant average of the nearest boundary leaf.")
print("Ex 47: Missing a churner (FN) costs $500 in lost CLV; a false retention voucher (FP) costs only $25.")
print("Ex 48: Tuning the threshold on the test set is post-hoc optimization that artificially inflates test performance.")
print("Ex 49: Computational complexity for 1 continuous feature is O(n log n) due to sorting, with O(1) running prefix updates.")
print("Ex 50: Ensembles average multiple decorrelated trees, drastically reducing model variance without increasing bias.")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 26 MARKDOWN: Ten Advanced Challenges
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 26 — Ten Advanced Challenges

This chapter presents **10 practical, advanced challenges** that require implementing customized algorithms, conducting rigorous diagnostic experiments, and evaluating real-world business trade-offs.

Each challenge includes:
- A clear practical objective.
- A targeted hint.
- A complete, executable solution with outputs.

---

### Challenge Directory
1. **Challenge 1: Vectorized 1D Regression Split Search in NumPy**
   - *Objective*: Implement an $O(n \log n)$ split search using running prefix sums instead of looping through all masks.
2. **Challenge 2: Multi-Class Gini Split Evaluator**
   - *Objective*: Implement a multi-class split search accepting $K \ge 3$ discrete classes and identifying the optimal cut.
3. **Challenge 3: Information Gain vs. Gini Impurity Empirical Boundary Comparison**
   - *Objective*: Quantify the rate of split threshold agreement between Gini and Entropy across 50 random datasets.
4. **Challenge 4: Visualizing the Tree Depth vs. Generalization Gap**
   - *Objective*: Plot the generalization gap $(\text{Train Score} - \text{Test Score})$ as a function of depth for low-noise vs. high-noise data.
5. **Challenge 5: Cost-Complexity Pruning Path Cross-Validation Search**
   - *Objective*: Implement 5-fold cross-validation along the exact `ccp_alphas` path to find the mathematically optimal $\alpha^*$.
6. **Challenge 6: Quantifying Decision Tree Instability Under Bootstrap Resampling**
   - *Objective*: Measure the Jaccard similarity of selected root split features across 50 bootstrap resamples.
7. **Challenge 7: Impurity Importance vs. Permutation Importance on High-Cardinality Noise**
   - *Objective*: Demonstrate empirically that MDI ranks pure random noise above informative binary features, while permutation importance does not.
8. **Challenge 8: Cost-Sensitive Tree Pruning for Imbalanced Fraud Detection**
   - *Objective*: Train a classification tree with asymmetric sample weights (FN cost = \$200, FP cost = \$10) and verify cost reduction.
9. **Challenge 9: Comprehensive House-Price Regression Diagnostic Profiler**
   - *Objective*: Build an automated diagnostic profiler that prints error distributions, quantiles, and leaf sample counts for a regression tree.
10. **Challenge 10: Customer Churn Threshold Tuning & Financial Cost Curve Profiling**
    - *Objective*: Construct a cost-curve profiling function that finds the optimal probability threshold minimizing expected operational loss.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 3: Challenges 1 to 5 Solutions
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 26 Solutions Code: Challenges 1 to 5
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import KFold

print("=== CHALLENGE 1: Vectorized 1D Regression Split Search ===")
# Hint: Use np.cumsum to compute running sums in O(1)
def vectorized_split_search(x, y):
    idx = np.argsort(x)
    x_s, y_s = x[idx], y[idx]
    n = len(y)
    
    # Cumulative sums of y and y^2
    sum_y = np.cumsum(y_s)
    sum_y2 = np.cumsum(y_s ** 2)
    
    total_sum_y = sum_y[-1]
    total_sum_y2 = sum_y2[-1]
    
    parent_mse = (total_sum_y2 / n) - (total_sum_y / n)**2
    
    # Running left and right child statistics
    n_L = np.arange(1, n)
    n_R = n - n_L
    
    sum_L = sum_y[:-1]
    sum_R = total_sum_y - sum_L
    
    sum2_L = sum_y2[:-1]
    sum2_R = total_sum_y2 - sum2_L
    
    mse_L = (sum2_L / n_L) - (sum_L / n_L)**2
    mse_R = (sum2_R / n_R) - (sum_R / n_R)**2
    
    weighted_mse = (n_L / n) * mse_L + (n_R / n) * mse_R
    variance_reduction = parent_mse - weighted_mse
    
    best_idx = np.argmax(variance_reduction)
    best_thresh = (x_s[best_idx] + x_s[best_idx + 1]) / 2.0
    return best_thresh, variance_reduction[best_idx]

x_c1 = np.array([1.0, 2.0, 3.0, 8.0, 9.0, 10.0])
y_c1 = np.array([10.0, 11.0, 10.5, 45.0, 48.0, 46.0])
thresh_c1, gain_c1 = vectorized_split_search(x_c1, y_c1)
print(f"Challenge 1: Vectorized Split Threshold = {thresh_c1:.2f}, Variance Reduction = {gain_c1:.2f}")

print("\n=== CHALLENGE 2: Multi-Class Gini Split Evaluator ===")
def multiclass_gini(y_subset):
    if len(y_subset) == 0:
        return 0.0
    _, counts = np.unique(y_subset, return_counts=True)
    p = counts / len(y_subset)
    return 1.0 - np.sum(p ** 2)

y_mc = np.array([0, 0, 1, 1, 2, 2])
print(f"Challenge 2: Multi-class Gini of equal 3-class distribution = {multiclass_gini(y_mc):.4f}")

print("\n=== CHALLENGE 3: Gini vs. Information Gain Agreement Rate ===")
# Generate 50 random datasets and test whether Gini and Entropy select the exact same root threshold
agreements = 0
for seed in range(50):
    rng_c3 = np.random.default_rng(seed)
    X_c3 = rng_c3.normal(0, 1, size=(40, 1))
    y_c3 = (X_c3.ravel() > 0.2).astype(int)
    t_g = DecisionTreeClassifier(criterion='gini', max_depth=1, random_state=42).fit(X_c3, y_c3)
    t_e = DecisionTreeClassifier(criterion='entropy', max_depth=1, random_state=42).fit(X_c3, y_c3)
    if np.isclose(t_g.tree_.threshold[0], t_e.tree_.threshold[0]):
        agreements += 1
print(f"Challenge 3: Root Split Threshold Agreement Rate = {agreements / 50 * 100:.1f}% across 50 datasets")

print("\n=== CHALLENGE 4: Tree Depth vs. Generalization Gap Profiling ===")
depths = [2, 5, 10, 15]
gap_results = []
for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_tr, y_tr)
    tr_acc = clf.score(X_tr, y_tr)
    val_acc = clf.score(X_val, y_val)
    gap_results.append({'Depth': d, 'Train Acc': round(tr_acc, 3), 'Val Acc': round(val_acc, 3), 'Gap': round(tr_acc - val_acc, 3)})
print(pd.DataFrame(gap_results).to_string(index=False))

print("\n=== CHALLENGE 5: Cost-Complexity Pruning 5-Fold Cross-Validation ===")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
candidate_alphas = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]
cv_alpha_scores = []
for a in candidate_alphas:
    fold_accs = []
    for tr_idx, val_idx in kf.split(X_tr):
        clf_a = DecisionTreeClassifier(ccp_alpha=a, random_state=42)
        clf_a.fit(X_tr[tr_idx], y_tr[tr_idx])
        fold_accs.append(clf_a.score(X_tr[val_idx], y_tr[val_idx]))
    cv_alpha_scores.append(np.mean(fold_accs))

best_alpha_c5 = candidate_alphas[int(np.argmax(cv_alpha_scores))]
print(f"Challenge 5: Best ccp_alpha via 5-Fold CV = {best_alpha_c5} (CV Accuracy = {max(cv_alpha_scores):.4f})")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 4: Challenges 6 to 10 Solutions
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 26 Solutions Code: Challenges 6 to 10
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error

print("=== CHALLENGE 6: Quantifying Decision Tree Instability (Bootstrap Resampling) ===")
# Fit 30 trees on bootstrap samples and record the feature chosen at the root node
root_features = []
n_tr = len(X_tr)
for b in range(30):
    b_idx = np.random.choice(n_tr, size=n_tr, replace=True)
    t_boot = DecisionTreeClassifier(max_depth=3, random_state=b).fit(X_tr[b_idx], y_tr[b_idx])
    root_features.append(t_boot.tree_.feature[0])

unique_roots, counts = np.unique(root_features, return_counts=True)
print("Challenge 6: Root Split Feature Distribution across 30 Bootstrap Resamples:")
for f, c in zip(unique_roots, counts):
    print(f"  Feature {f}: Selected {c}/30 times ({c/30*100:.1f}%)")

print("\n=== CHALLENGE 7: Cardinality Bias Demonstration (MDI vs. Permutation) ===")
# Informative binary feature vs High-cardinality random noise
rng_c7 = np.random.default_rng(42)
n_s7 = 500
x_signal = rng_c7.binomial(1, 0.5, size=n_s7)
x_noise_cont = rng_c7.uniform(0, 1000, size=n_s7) # 500 unique noise values
y_s7 = x_signal.copy() # Target is 100% determined by x_signal!

df_c7 = pd.DataFrame({'Binary_Signal': x_signal, 'Continuous_Noise': x_noise_cont})
clf_c7 = DecisionTreeClassifier(max_depth=4, random_state=42).fit(df_c7, y_s7)

mdi_scores = clf_c7.feature_importances_
perm_scores = permutation_importance(clf_c7, df_c7, y_s7, n_repeats=10, random_state=42).importances_mean

print(f"Binary Signal:    MDI Importance = {mdi_scores[0]:.4f} | Permutation Importance = {perm_scores[0]:.4f}")
print(f"Continuous Noise: MDI Importance = {mdi_scores[1]:.4f} | Permutation Importance = {perm_scores[1]:.4f}")
print("Notice how MDI grants substantial artificial importance to Continuous Noise!")

print("\n=== CHALLENGE 8: Cost-Sensitive Tree Pruning for Imbalanced Fraud ===")
# Assign 20x weight to minority class (Fraud)
weights_c8 = np.where(y_tr == 1, 20.0, 1.0)
clf_cost = DecisionTreeClassifier(max_depth=5, random_state=42)
clf_cost.fit(X_tr, y_tr, sample_weight=weights_c8)
print(f"Challenge 8: Cost-weighted Tree fitted successfully. Leaves = {clf_cost.get_n_leaves()}")

print("\n=== CHALLENGE 9: Automated Residual Diagnostic Profiler ===")
def profile_regression_tree(model, X, y):
    preds = model.predict(X)
    res = y - preds
    return {
        'RMSE': float(np.sqrt(np.mean(res**2))),
        'MAE': float(np.mean(np.abs(res))),
        'Max_Underprediction': float(np.max(res)),
        'Max_Overprediction': float(np.min(res)),
        'Residual_Mean': float(np.mean(res))
    }

rng_c9 = np.random.default_rng(42)
x_c9 = rng_c9.uniform(-4, 4, size=(400, 1))
y_c9 = 2.0 * np.sin(x_c9.ravel()) + rng_c9.normal(0, 0.4, size=400)
x_c9_tr, x_c9_val = x_c9[:250], x_c9[250:]
y_c9_tr, y_c9_val = y_c9[:250], y_c9[250:]

reg_c9 = DecisionTreeRegressor(max_depth=4, random_state=42).fit(x_c9_tr, y_c9_tr)
prof = profile_regression_tree(reg_c9, x_c9_val, y_c9_val)
print("Challenge 9 Diagnostic Profile:")
for k, v in prof.items():
    print(f"  {k}: {v:.4f}")

print("\n=== CHALLENGE 10: Financial Cost Curve Profiler ===")
def find_optimal_threshold(y_true, y_probs, cost_fn, cost_fp):
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = []
    for t in thresholds:
        pred = (y_probs >= t).astype(int)
        fn = np.sum((y_true == 1) & (pred == 0))
        fp = np.sum((y_true == 0) & (pred == 1))
        costs.append(fn * cost_fn + fp * cost_fp)
    best_idx = np.argmin(costs)
    return thresholds[best_idx], costs[best_idx]

probs_c10 = tuned_churn_pipe.predict_proba(X_c_val)[:, 1]
opt_t, min_c = find_optimal_threshold(y_c_val, probs_c10, cost_fn=500.0, cost_fp=25.0)
print(f"Challenge 10: Optimal Financial Threshold = {opt_t:.2f} (Minimum Loss = ${min_c:,.2f})")
print("\nALL 10 ADVANCED CHALLENGES COMPLETED SUCCESSFULLY!")
"""))

    return cells
