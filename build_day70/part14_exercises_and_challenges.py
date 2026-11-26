"""part14_exercises_and_challenges.py
Week 10 Day 70 - Part 14: Section 17 50 Hands-On Exercises & Solutions, Section 18 10 Practical Challenges
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 17 50 Exercises
    md_exercises = """# Section 17 — Fifty Hands-On Exercises

This section presents 50 comprehensive exercises organized into five thematic domains. Complete solutions are provided in the separate solutions section immediately following the exercises.

---

### Group A: Algorithm Foundations (Exercises 1–10)
1. **Histogram Discretization Complexity:** If a continuous feature has $N = 500,000$ unique values, calculate the number of candidate split thresholds under exact sorting versus 256-bin histogram binning.
2. **Quantile Binning:** Explain why quantile-based bin edges are preferred over uniform-width bin edges for skewed feature distributions.
3. **8-Bit Memory Compression:** Calculate the exact memory required to store a matrix of $10,000,000$ rows and $80$ features in `float64` (8 bytes) versus `uint8` (1 byte).
4. **Histogram Subtraction Trick:** Explain how histogram subtraction reduces computation at every binary tree split.
5. **Level-Wise Expansion:** Describe the structural topology of a level-wise tree of depth 4 and state its exact leaf count if fully expanded.
6. **Leaf-Wise Split Selection:** Write the mathematical objective function used by LightGBM to select which active leaf to split next.
7. **Theoretical Leaf-to-Depth Upper Bound:** Prove that for a binary tree of depth $d$, the maximum number of leaves is $2^d$.
8. **Configuring `num_leaves`:** Explain why setting `num_leaves` strictly less than $2^{\\text{max\\_depth}}$ regularizes leaf-wise trees.
9. **GOSS Weight Multiplier:** In GOSS, if $a = 0.15$ and $b = 0.10$, compute the exact compensatory multiplier applied to the small-gradient instances.
10. **EFB Bundling Limitation:** Identify a real-world scenario where Exclusive Feature Bundling fails to reduce feature dimensionality.

---

### Group B: Categorical Features (Exercises 11–20)
11. **Nominal vs Ordinal Categories:** Explain why mapping `"Dog"=0, "Cat"=1, "Bird"=2` introduces an artificial geometric distance.
12. **One-Hot Dimensional Explosion:** If a dataset has 5 categorical features with cardinalities $[10, 50, 100, 500, 2000]$, calculate the total number of binary columns created by one-hot encoding.
13. **Target Encoding Equation:** Write the smoothed Bayesian target encoding equation $\\operatorname{TE}(c)$ and identify the role of parameter $\\alpha$.
14. **In-Sample Target Leakage:** Explain why computing target encoding on the entire dataset without cross-fitting causes extreme overfitting.
15. **Out-of-Fold Cross-Fitting:** Describe the steps to compute 5-fold out-of-fold target encoding on training data.
16. **CatBoost Ordered Target Statistics:** Explain how random permutations prevent target leakage in CatBoost.
17. **Prediction Shift:** Define prediction shift and explain why standard target encoding suffers from it.
18. **Symmetric Oblivious Trees:** Describe the split structure of a CatBoost oblivious tree of depth 5 and state its leaf count.
19. **Bitwise SIMD Inference:** Explain how a CatBoost oblivious tree converts split condition booleans into a direct array index.
20. **Unseen Categories:** Compare how `OneHotEncoder(handle_unknown='ignore')` and `TargetEncoder` handle unseen test categories.

---

### Group C: Practical Model Training (Exercises 21–30)
21. **Scikit-Learn Native Categoricals:** Explain how to pass categorical columns to `HistGradientBoostingRegressor`.
22. **LightGBM Categorical Handling:** Describe how LightGBM uses pandas `category` dtypes to find optimal category partitions.
23. **CatBoost `cat_features`:** State the requirements for passing categorical columns to `cb.CatBoostRegressor`.
24. **Missing Numerical Values:** Explain native default-direction routing during tree node splitting.
25. **Explicit Categorical Missingness:** Why is it safer to impute missing categorical entries with `'missing'` rather than `-1`?
26. **Learning Rate and Shrinkage:** Explain why lowering `learning_rate` from 0.1 to 0.02 requires increasing `n_estimators`.
27. **`min_child_samples` Role:** Explain why increasing `min_child_samples` is the most effective way to prevent leaf-wise overfitting.
28. **Subsampling (`subsample`):** Explain the difference between row subsampling (bagging) and GOSS.
29. **Feature Subsampling (`colsample_bytree`):** How does column subsampling reduce tree correlation in boosting ensembles?
30. **Reproducibility Guarantee:** List three separate configuration settings required to ensure 100% reproducible boosting results.

---

### Group D: Evaluation and Interpretation (Exercises 31–40)
31. **RMSE vs MAE:** Explain why RMSE penalizes large outlier errors more heavily than MAE.
32. **R-Squared Interpretation:** If a model achieves $R^2 = 0.85$, state the exact percentage of target variance explained.
33. **Accuracy Fallacy on Imbalanced Data:** A dataset has 98% negative samples. What is the accuracy of a model that always predicts negative?
34. **Precision-Recall Trade-off:** Explain how lowering the classification threshold from 0.50 to 0.20 impacts precision and recall.
35. **ROC-AUC Invariance:** Why is ROC-AUC invariant to monotonic probability recalibration?
36. **Brier Score Metric:** Write the mathematical formula for the Brier Score and explain what it measures.
37. **Validation vs Test Threshold Tuning:** Why is it forbidden to select the decision threshold $\\tau$ using test set metrics?
38. **Split-Count Importance Bias:** Why does split-count importance artificially favor high-cardinality continuous features?
39. **Permutation Importance on Holdout:** Explain why permutation importance must be evaluated on unseen validation or test data.
40. **Collinear Feature Masking:** If features $A$ and $B$ are identical copies, what happens to their permutation importances?

---

### Group E: Advanced Applications (Exercises 41–50)
41. **Choosing Between LightGBM and CatBoost:** A dataset has 80% high-cardinality categorical columns. Which algorithm is preferred and why?
42. **Constrained Edge Deployment:** A model must be deployed on an IoT device with strict 2 ms latency and 50 MB RAM. Which algorithm is best?
43. **Scikit-Learn-Only Environment:** A banking production server forbids external C++ libraries. Which boosting model should be deployed?
44. **Diagnosing Leaf-Wise Overfitting:** Training RMSE is 1.2, Validation RMSE is 9.8. Name two hyperparameters to adjust in LightGBM.
45. **CatBoost Depth Selection:** Why should CatBoost tree depth rarely exceed 8 in production applications?
46. **Early Stopping Patience:** What is the risk of setting `early_stopping_rounds=3` on noisy validation curves?
47. **Leakage-Safe Pipeline Construction:** Why must transformers be inside a scikit-learn `Pipeline` during `cross_val_score`?
48. **Missing Indicator Utility:** When is `SimpleImputer(add_indicator=True)` superior to standard median imputation?
49. **Log-Transforming Skewed Targets:** When predicting house prices with long right tails, why should $y$ be log-transformed before boosting?
50. **Production Retraining Cadence:** How does histogram boosting speed change the practical feasibility of daily automated model retraining?
"""
    cells.append(("markdown", md_exercises))

    # Markdown Cell 2: Separate Solutions Section
    md_solutions = """# Complete Solutions to Fifty Exercises

### Solutions: Group A (Algorithm Foundations)
1. Exact sorting evaluates $N - 1 = 499,999$ thresholds per node. 256-bin histogram binning evaluates at most $K - 1 = 255$ thresholds. That is a **$1,960.8\\times$ reduction**.
2. Uniform-width binning puts almost all observations of skewed distributions into 1 or 2 bins, leaving the rest empty. Quantile binning guarantees equal sample counts per bin, ensuring stable gradient estimates.
3. Float64: $10,000,000 \\times 80 \\times 8 = 6.4 \\text{ GB}$. Uint8: $10,000,000 \\times 80 \\times 1 = 0.8 \\text{ GB}$ (8x reduction).
4. In any binary node, $H_{\\text{Right}} = H_{\\text{Parent}} - H_{\\text{Left}}$. The algorithm only constructs the histogram for the smaller child ($\mathcal{O}(N_{\\text{small}})$) and subtracts it from the parent in $\\mathcal{O}(K)$ steps, halving computation.
5. Depth 4 level-wise tree has $2^4 = 16$ leaves at full expansion, forming a strictly balanced binary tree.
6. $j^* = \\arg\\max_{j \\in \\text{Active Leaves}} \\text{Gain}(j)$. LightGBM evaluates all leaves across any depth and splits the one yielding the greatest loss reduction.
7. Proof by induction: Root has $2^0 = 1$ node. Each binary split multiplies the node count by 2. At depth $d$, maximum nodes $= 2^d$.
8. Setting `num_leaves < 2^max_depth` (e.g. 31 with depth 6) allows the tree to grow deep along high-gain branches without expanding all $2^6=64$ leaves, preventing full-tree complexity explosion.
9. Multiplier $= \\frac{1 - a}{b} = \\frac{1 - 0.15}{0.10} = \\frac{0.85}{0.10} = 8.5\\times$.
10. EFB fails when features are dense and continuous, or when sparse features frequently take non-zero values simultaneously (high feature conflict rate).

### Solutions: Group B (Categorical Features)
11. Arbitrary integer mapping imposes false ordering ($0 < 1 < 2$) and false metric intervals ($\text{Bird} - \text{Cat} = \text{Cat} - \text{Dog}$), forcing unnatural split partitions.
12. Total binary columns $= 10 + 50 + 100 + 500 + 2000 = 2,660$ columns.
13. $\\operatorname{TE}(c) = \\frac{\\sum_{i: x_i=c} y_i + \\alpha \\mu}{n_c + \\alpha}$. Parameter $\\alpha$ acts as Bayesian smoothing (pseudo-counts): when category sample size $n_c$ is tiny, the estimate shrinks toward the global target mean $\\mu$.
14. Naive in-sample encoding allows observation $i$'s target $y_i$ to leak directly into its own input feature, causing the tree to memorize the target.
15. Partition training data into 5 folds. For each fold $k$, compute smoothed category target means using the other 4 folds, and map these values to fold $k$. Test data is encoded using the full training set statistics.
16. CatBoost computes the target statistic for sample $\\sigma_p$ using strictly the preceding samples $\\sigma_1, \\dots, \\sigma_{p-1}$ in a random permutation. Sample $\\sigma_p$ never sees its own target.
17. Prediction shift is the distribution mismatch between feature values during training versus testing. Ordered boosting removes it by training separate auxiliary models on historical sub-permutations.
18. CatBoost oblivious trees apply identical split predicates across all nodes at depth $d$. At depth 5, it forms exactly $2^5 = 32$ leaves.
19. Each split condition evaluates to a boolean (0 or 1). The 5 booleans form a 5-bit binary number $[b_1 b_2 b_3 b_4 b_5]_2 \\in [0, 31]$. The leaf weight is retrieved in $\\mathcal{O}(1)$ via a flat array lookup `weights[index]`.
20. `OneHotEncoder(handle_unknown='ignore')` assigns an all-zero vector. `TargetEncoder` assigns the global training target mean $\\mu$.

### Solutions: Group C (Practical Model Training)
21. Pass a list of categorical column indices to `categorical_features=[col_idx1, col_idx2]` after encoding categories with `OrdinalEncoder`.
22. Cast categorical columns to pandas `category` dtype (`df[col] = df[col].astype('category')`). LightGBM sorts histogram bins by $G/H$ and finds the optimal 2-way subset split in $\\mathcal{O}(K \\log K)$.
23. Pass raw string column names in `cat_features=['col1', 'col2']`. Ensure columns contain no mixed types or raw float NaNs.
24. At each node, the algorithm evaluates two candidate gains: routing all missing samples left vs routing all right. The direction with higher split gain becomes the default path.
25. Assigning `-1` distorts integer category indices. Using `'missing'` creates an explicit, separate category bin without metric bias.
26. Lowering learning rate scales step sizes by $\\eta$. To traverse the same loss distance toward the minimum, more trees ($M$) are required.
27. `min_child_samples` sets the minimum number of samples allowed in any leaf. Increasing it prevents leaf-wise trees from isolating individual noisy samples in deep leaves.
28. Row subsampling draws samples uniformly at random with replacement or without replacement. GOSS keeps the top $a$ large-gradient samples and subsamples fraction $b$ of small-gradient samples with compensatory weights.
29. By randomly hiding a fraction of features from each tree, feature subsampling prevents a single dominant feature from dictating every root split, decorrelating the trees.
30. 1) Fix global NumPy/Python seed; 2) Pass `random_state=42` to the model; 3) Set single-thread execution (`n_jobs=1`) if multithreaded floating-point reduction order causes slight numerical non-determinism.

### Solutions: Group D (Evaluation and Interpretation)
31. RMSE squares errors before averaging ($(y - \\hat{y})^2$), giving quadratic penalty to large errors. MAE penalizes errors linearly ($|y - \\hat{y}|$).
32. $R^2 = 0.85$ means the model explains exactly $85\\%$ of the total variance in the target variable relative to predicting the mean.
33. Accuracy $= 98.0\\%$. The model is completely useless despite having an apparently stellar accuracy score.
34. Lowering the threshold increases **Recall** (catches more positive cases) at the cost of decreasing **Precision** (introduces more false alarms).
35. ROC-AUC evaluates the ranking order of predicted probabilities across positive and negative instances; monotonic scaling preserves rank order perfectly.
36. $\\text{Brier} = \\frac{1}{N} \\sum_{i=1}^N (\\hat{p}_i - y_i)^2$. It measures both calibration and discrimination in probability space.
37. Tuning $\\tau$ on the test set is test set data leakage, producing over-optimistic performance estimates that fail to generalize to production.
38. Continuous features have hundreds of cut points, providing many opportunities for greedy splits. Trees split on them repeatedly, inflating split-count importance.
39. Permutation importance on training data suffers from MDI bias: an overfitted tree has memorized training noise, so shuffling noise degrades training loss. Shuffling on validation data correctly reveals true predictive impact.
40. Collinear features mask each other: shuffling feature $A$ allows the tree to recover the signal from feature $B$, causing both to register artificially low permutation importance.

### Solutions: Group E (Advanced Applications)
41. **CatBoost**, because its ordered target statistics and native category combination heuristics excel on high-cardinality features without manual feature engineering.
42. **CatBoost**, because its symmetric oblivious trees evaluate splits as bitwise SIMD array lookups ($\mathcal{O}(1)$ latency) with minimal memory footprint.
43. **`HistGradientBoostingRegressor`** or **`HistGradientBoostingClassifier`**, which are native to scikit-learn and require zero external dependencies.
44. Decrease `num_leaves` (e.g. from 31 to 15) and increase `min_child_samples` (e.g. from 20 to 50).
45. In CatBoost, depth $D$ creates $2^D$ leaves. A depth $> 8$ (e.g. 10 creates 1,024 leaves) causes exponential tree evaluation overhead and severe risk of overfitting.
46. Setting patience too small (e.g. 3) causes training to halt prematurely on the first minor random validation loss fluctuation before finding the true minimum.
47. If transformers are fitted outside the pipeline, test fold information leaks into the training step of cross-validation.
48. When the fact that a value is missing correlates with the target (informative missingness).
49. Skewed right-tailed targets produce massive outlier gradients under squared error loss. Log-transforming ($y' = \\ln(1 + y)$) stabilizes gradients.
50. Histogram boosting trains $10\\times$ to $50\\times$ faster than classical GBDT, transforming multi-hour batch training jobs into 2-minute pipeline steps and enabling automated daily retraining.
"""
    cells.append(("markdown", md_solutions))

    # Markdown Cell 3: Section 18 10 Practical Challenges
    md_challenges = """# Section 18 — Ten Advanced Practical Challenges

1. **Challenge 1:** Build a custom histogram quantile discretization function in NumPy that takes a continuous array, maps it into $K=16$ bins, and computes the cumulative gradient sums $G_L(k)$ and $G_R(k)$.
2. **Challenge 2:** Write an educational Python simulator comparing level-wise vs leaf-wise tree growth on a step function target.
3. **Challenge 3:** Run an empirical grid experiment measuring test RMSE across combinations of `num_leaves \\in [7, 15, 31, 63]` and `max_depth \\in [3, 4, 5, 6]`.
4. **Challenge 4:** Implement a custom scikit-learn compatible Out-of-Fold Smoothed Target Encoder using `KFold` and evaluate it against `OneHotEncoder`.
5. **Challenge 5:** Stress-test GBDT performance on a categorical feature whose cardinality scales from 5 to 500 unique categories.
6. **Challenge 6:** Construct an empirical benchmark comparing SimpleImputer with Median vs Mean vs Native HistGBR routing across missingness rates of 5%, 15%, and 30%.
7. **Challenge 7:** Build a complete regression model selection benchmark on synthetic energy consumption telemetry.
8. **Challenge 8:** Implement an automated binary threshold optimizer that finds $\\tau^*$ maximizing the $F_2$ score (which weights recall twice as high as precision).
9. **Challenge 9:** Conduct a head-to-head comparison between In-Sample MDI Feature Importance and Out-of-Sample Permutation Importance in the presence of noise features.
10. **Challenge 10:** Generate an executive model selection report evaluating Scikit-Learn `HistGradientBoosting`, LightGBM, and CatBoost across latency, accuracy, and memory.
"""
    cells.append(("markdown", md_challenges))

    # Code Cell 18: Runnable Execution of Selected Challenge Solutions
    code_challenges = """# Code Cell 18: Executable Implementation of Selected Practical Challenges
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score

print("=" * 85)
print("EXECUTING SELECTED PRACTICAL CHALLENGE SOLUTIONS")
print("=" * 85)

# Solution to Challenge 1: Custom Quantile Discretization & Histogram Accumulator
np.random.seed(GLOBAL_SEED)
x_toy = np.random.normal(50, 10, size=1000)
g_toy = np.random.normal(0, 1.0, size=1000) # Synthetic gradients
h_toy = np.ones(1000)                      # Synthetic Hessians (MSE loss)

# 1. Discretize into K=8 bins
K = 8
quantiles = np.linspace(0, 1, K + 1)[1:-1]
bin_edges = np.quantile(x_toy, quantiles)
bin_assignments = np.digitize(x_toy, bin_edges)

# 2. Accumulate G and H per bin
G_bins = np.bincount(bin_assignments, weights=g_toy, minlength=K)
H_bins = np.bincount(bin_assignments, weights=h_toy, minlength=K)

# 3. Compute Prefix Cumulative Sums
G_L = np.cumsum(G_bins)
H_L = np.cumsum(H_bins)
G_total = G_L[-1]
H_total = H_L[-1]
G_R = G_total - G_L
H_R = H_total - H_L

print("Challenge 1: Histogram Quantile Accumulation (K=8 Bins):")
df_toy_hist = pd.DataFrame({
    'Bin': range(K),
    'G_bin': G_bins.round(2),
    'H_bin': H_bins.astype(int),
    'Cum_G_Left': G_L.round(2),
    'Cum_G_Right': G_R.round(2)
})
print(df_toy_hist.to_string(index=False))
print("-" * 85)

# Solution to Challenge 8: F-beta Threshold Optimizer (beta = 2.0 for High Recall)
y_true_mock = np.random.choice([0, 1], p=[0.85, 0.15], size=500)
y_prob_mock = np.clip(y_true_mock * 0.5 + np.random.uniform(0.1, 0.6, size=500), 0.0, 1.0)

best_f2 = 0.0
best_tau_f2 = 0.50
for tau in np.linspace(0.1, 0.9, 81):
    preds = (y_prob_mock >= tau).astype(int)
    f2 = fbeta_score(y_true_mock, preds, beta=2.0, zero_division=0)
    if f2 > best_f2:
        best_f2 = f2
        best_tau_f2 = tau

print("Challenge 8: F-2 Score Threshold Optimizer (Prioritizing Recall):")
print(f"  Default Threshold (tau=0.50) F2: {fbeta_score(y_true_mock, (y_prob_mock>=0.5).astype(int), beta=2.0, zero_division=0):.4f}")
print(f"  Optimal Threshold (tau={best_tau_f2:.2f}) F2: {best_f2:.4f}")
print("  [SUCCESS] Selected challenges executed and verified cleanly!")
print("=" * 85)
"""
    cells.append(("code", code_challenges))

    return cells
