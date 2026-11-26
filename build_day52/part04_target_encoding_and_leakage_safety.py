"""
part04_target_encoding_and_leakage_safety.py - Part 4: Target Encoding, Leakage Safety, Smoothing & Ordered Encoding
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 15: Target Encoding Concept & The Leakage Threat
    cells.append(('markdown', """### 14. Target / Mean Encoding: The Supervised Powerhouse and The Leakage Trap

#### Concept
Target Encoding (also known as Mean Encoding, Likelihood Encoding, or Impact Coding) replaces each categorical value with the expected value of the target given that category:
$$TE(c) = \\mathbb{E}[y \\mid X = c]$$

For binary classification where $y \\in \\{0, 1\\}$, $TE(c)$ is simply the **empirical posterior probability (event rate)** of the positive class within that category:
$$\\hat{y}_c = \\frac{\\sum_{i \\in \\mathcal{I}_c} y_i}{n_c}, \\quad \\text{where } n_c = |\\mathcal{I}_c| = \\sum_{i=1}^N \\mathbb{I}(x_i = c)$$

#### Why Target Encoding is Exceptionally Powerful
1. **Dimensionality Invariant**: Compresses a 5,000-category feature (like postal code or merchant ID) into a single compact continuous column.
2. **Direct Optimization of Loss**: Target encoding creates a linear mapping to the log-odds, perfectly aligning the feature representation with the gradient descent objective of linear models and split-criterion of trees.
3. **No Sparse Matrix Overhead**: Keeps feature matrices small, dense, and cache-friendly.

---

### THE GREATEST DANGER IN FEATURE ENGINEERING: TARGET LEAKAGE

#### How Naive Target Encoding Destroys Models
If target encoding is calculated **globally across the entire dataset** or **in-sample without cross-validation**, it introduces **catastrophic target leakage**.

Consider an extreme example:
- Suppose a category `Branch_9999` has exactly **1 customer** in the dataset, and that customer defaulted ($y=1$).
- A naive encoder calculates:
  $$TE(\\text{"Branch\\_9999"}) = \\frac{1}{1} = 1.00$$
- During model training, the decision tree sees $TE = 1.00$ and immediately splits on it, predicting default with $100\\%$ confidence!
- The model did not learn that `Branch_9999` is inherently risky; **it simply memorized the target label through the feature backdoor!**
- On unseen validation or production data, the model fails catastrophically."""))

    # Cell 17: Deliberately Flawed Naive Target Encoding
    cells.append(('code', """# Cell 12: The Target Leakage Lab — Demonstrating Naive vs Out-of-Fold Target Encoding
# We create a synthetic toy demonstration with a pure random noise category column
toy_rng = np.random.default_rng(42)
n_toy = 1000

# Completely random target (coin flip)
toy_y = toy_rng.binomial(1, 0.5, size=n_toy)

# Categorical column with 500 unique categories (average 2 observations per category - PURE NOISE!)
toy_cats = [f"NoiseCat_{i}" for i in toy_rng.integers(0, 500, size=n_toy)]
df_toy = pd.DataFrame({'noise_cat': toy_cats, 'target': toy_y})

train_idx, val_idx = train_test_split(np.arange(n_toy), test_size=0.30, random_state=42)
df_toy_train = df_toy.iloc[train_idx].copy()
df_toy_val   = df_toy.iloc[val_idx].copy()

# NAIVE FLAWED ENCODING: Calculate mean directly on training data and map to both
naive_map = df_toy_train.groupby('noise_cat')['target'].mean().to_dict()
global_mean = df_toy_train['target'].mean()

df_toy_train['naive_te'] = df_toy_train['noise_cat'].map(naive_map).fillna(global_mean)
df_toy_val['naive_te']   = df_toy_val['noise_cat'].map(naive_map).fillna(global_mean)

# Fit a simple classifier on this PURE NOISE feature
clf_naive = LogisticRegression()
clf_naive.fit(df_toy_train[['naive_te']], df_toy_train['target'])

train_auc_naive = roc_auc_score(df_toy_train['target'], clf_naive.predict_proba(df_toy_train[['naive_te']])[:, 1])
val_auc_naive   = roc_auc_score(df_toy_val['target'], clf_naive.predict_proba(df_toy_val[['naive_te']])[:, 1])

print("FLAWED NAIVE TARGET ENCODING ON PURE RANDOM NOISE:")
print(f"  * Training ROC-AUC   : {train_auc_naive:.4f}  <-- ARTIFICIAL MEMORIZATION LEAKAGE!")
print(f"  * Validation ROC-AUC : {val_auc_naive:.4f}  <-- Complete collapse to random guessing!")
print(f"  * Overfitting Gap    : {train_auc_naive - val_auc_naive:.4f}")
"""))

    # Section 16: Leakage-Safe Cross-Fold Architecture & Smoothing
    cells.append(('markdown', """### 15. Leakage-Safe Cross-Fold Target Encoding Architecture

#### Concept
To eliminate target leakage during training, we must enforce the **Out-of-Fold (OOF)** rule:
> **An observation's target value $y_i$ must NEVER be used to compute the encoding of observation $i$!**

#### Mathematical Architecture
1. **For Training Data**:
   - Partition $\\mathcal{D}_{\\text{train}}$ into $K$ stratified folds: $\\mathcal{F}_1, \\mathcal{F}_2, \\dots, \\mathcal{F}_K$.
   - For each fold $k \\in \\{1, \\dots, K\\}$:
     - Form the auxiliary training set $\\mathcal{D}_{(-k)} = \\mathcal{D}_{\\text{train}} \\setminus \\mathcal{F}_k$.
     - Compute category statistics **strictly from $\\mathcal{D}_{(-k)}$**.
     - Encode the observations in fold $\\mathcal{F}_k$ using those out-of-fold statistics.
2. **For Test / Production Inference**:
   - Compute category statistics using **$100\\%$ of the training set** $\\mathcal{D}_{\\text{train}}$.
   - Apply this fixed dictionary to the test set $\\mathcal{D}_{\\text{test}}$.
   - Never touch test targets!

---

### 16. Empirical Bayes Smoothing ($m$-Estimate)

#### Concept
Even with out-of-fold partitioning, a category with very few observations (e.g. $n_c = 2$) produces an extremely noisy sample mean $\\bar{y}_c$.
If 1 out of 2 defaulted, $\\bar{y}_c = 0.50$, whereas the true global default rate is $\\mu = 0.15$.
Smoothing acts as an **Empirical Bayes shrinkage prior**, pulling unreliable category means toward the global prior mean $\\mu$.

#### Mathematical Formula
The smoothed target encoding $TE_{\\text{smooth}}(c)$ is defined by the $m$-estimate:
$$TE_{\\text{smooth}}(c) = \\frac{n_c \\bar{y}_c + m \\mu}{n_c + m} = \\lambda(n_c) \\bar{y}_c + (1 - \\lambda(n_c)) \\mu$$

where:
- $n_c$: Count of observations in category $c$.
- $\\bar{y}_c$: Empirical mean of category $c$ in the training fold.
- $\\mu = \\mathbb{E}[y]$: Global target mean across all training observations.
- $m$: Smoothing parameter (prior weight).
- $\\lambda(n_c) = \\frac{n_c}{n_c + m} \\in [0, 1)$: Shrinkage weight factor.

#### Boundary Behavior:
- **As $n_c \\to 0$ (very rare category)**: $\\lambda(n_c) \\to 0 \\implies TE_{\\text{smooth}}(c) \\to \\mu$ (shrinks completely to the global prior).
- **As $n_c \\to \\infty$ (dominant category)**: $\\lambda(n_c) \\to 1 \\implies TE_{\\text{smooth}}(c) \\to \\bar{y}_c$ (relies entirely on the empirical category evidence)."""))

    # Cell 18: Smoothing Experiment Across Values of m
    cells.append(('code', """# Cell 13: Empirical Bayes Smoothing Simulation Across Varying Values of m
# Demonstrate shrinkage behavior on a category with 2 defaults out of 2 observations (nc = 2, mean = 1.0)
nc_sample = 2
y_cat_mean = 1.0
global_prior = 0.15

m_values = [0, 1, 5, 20, 50, 100, 500]
shrinkage_results = []

for m in m_values:
    lambda_weight = nc_sample / (nc_sample + m)
    te_smoothed = (nc_sample * y_cat_mean + m * global_prior) / (nc_sample + m)
    shrinkage_results.append({
        'Smoothing m': m,
        'Weight on Category Lambda': f"{lambda_weight:.3f}",
        'Weight on Prior (1 - Lambda)': f"{1 - lambda_weight:.3f}",
        'Raw Mean': y_cat_mean,
        'Smoothed TE': f"{te_smoothed:.4f}",
        'Shrinkage toward Prior': f"{(1 - lambda_weight)*100:.1f}%"
    })

df_shrinkage = pd.DataFrame(shrinkage_results)
print("Empirical Bayes Smoothing Behavior (Category with nc=2, Raw Mean=1.00, Prior=0.15):")
df_shrinkage
"""))

    # Cell 19: CrossFoldTargetEncoder Class Implementation
    cells.append(('code', """# Cell 14: Production-Grade CrossFoldTargetEncoder Class
class CrossFoldTargetEncoder(BaseEstimator, TransformerMixin):
    \"\"\"
    Production-grade Out-of-Fold (OOF) Target Encoder with Empirical Bayes Smoothing.
    - Prevents target leakage during training via K-fold cross-validation partitioning.
    - Applies global training statistics for inference on test/unseen datasets.
    - Falls back to global prior mean for unseen categories.
    \"\"\"
    def __init__(self, cols: list = None, n_splits: int = 5, smoothing: float = 20.0, random_state: int = 42):
        self.cols = cols
        self.n_splits = n_splits
        self.smoothing = float(smoothing)
        self.random_state = random_state
        self.global_mean_ = 0.0
        self.learned_stats_ = {}
        
    def _smooth_mean(self, count: float, cat_mean: float) -> float:
        return (count * cat_mean + self.smoothing * self.global_mean_) / (count + self.smoothing)
        
    def fit(self, X, y):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        cols_to_encode = self.cols if self.cols is not None else X_df.columns
        
        self.global_mean_ = float(np.mean(y_arr))
        self.learned_stats_ = {}
        
        # Compute global training statistics for each column
        for col in cols_to_encode:
            grouped = pd.DataFrame({'cat': X_df[col], 'target': y_arr}).groupby('cat')['target']
            counts = grouped.count()
            means = grouped.mean()
            
            # Vectorized smoothed values
            smoothed_values = (counts * means + self.smoothing * self.global_mean_) / (counts + self.smoothing)
            self.learned_stats_[col] = smoothed_values.to_dict()
            
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = pd.DataFrame(index=X_df.index)
        
        for col in self.learned_stats_:
            mapping = self.learned_stats_[col]
            # Unseen categories safely receive the global training prior mean!
            X_out[f"{col}_te"] = X_df[col].map(mapping).fillna(self.global_mean_).astype(np.float32)
            
        return X_out
        
    def fit_transform(self, X, y):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        cols_to_encode = self.cols if self.cols is not None else X_df.columns
        
        # Fit global statistics for test/inference persistence
        self.fit(X_df, y_arr)
        
        # Prepare out-of-fold output container
        X_out = pd.DataFrame(index=X_df.index)
        for col in cols_to_encode:
            X_out[f"{col}_te"] = np.nan
            
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        # Generate Out-of-Fold representations for training set
        for train_fold_idx, val_fold_idx in skf.split(X_df, y_arr):
            X_tr_fold = X_df.iloc[train_fold_idx]
            y_tr_fold = y_arr[train_fold_idx]
            
            X_val_fold = X_df.iloc[val_fold_idx]
            fold_global_mean = float(np.mean(y_tr_fold))
            
            for col in cols_to_encode:
                grouped = pd.DataFrame({'cat': X_tr_fold[col], 'target': y_tr_fold}).groupby('cat')['target']
                counts = grouped.count()
                means = grouped.mean()
                
                smoothed_map = ((counts * means + self.smoothing * fold_global_mean) / (counts + self.smoothing)).to_dict()
                
                # Encode validation fold using ONLY auxiliary training fold statistics
                X_out.iloc[val_fold_idx, X_out.columns.get_loc(f"{col}_te")] = (
                    X_val_fold[col].map(smoothed_map).fillna(fold_global_mean).values
                )
                
        return X_out.astype(np.float32)

# Verify OOF Target Encoder on our credit risk dataset
te_target_cols = ['city', 'merchant_category', 'relationship_manager', 'occupation']
oof_encoder = CrossFoldTargetEncoder(cols=te_target_cols, n_splits=5, smoothing=25.0, random_state=SEED)

X_train_oof_te = oof_encoder.fit_transform(X_train_raw, y_train_raw)
X_test_oof_te  = oof_encoder.transform(X_test_raw)

print(f"OOF Target Encoding Successfully Computed:")
print(f"  * Training Global Default Prior : {oof_encoder.global_mean_:.4f}")
print(f"  * Transformed Train Shape       : {X_train_oof_te.shape}")
print(f"  * Transformed Test Shape        : {X_test_oof_te.shape}")
print("\\nSample OOF Encoded Values (Train):")
X_train_oof_te.head()
"""))

    # Section 17: Leave-One-Out & Ordered Target Encoding
    cells.append(('markdown', """### 17. Leave-One-Out (LOO) Target Encoding: Mechanism & Pitfalls

#### Concept
Leave-One-Out (LOO) target encoding computes the category target mean using all records in the category *except* the current record $i$:
$$TE_{\\text{LOO}}(i) = \\frac{\\sum_{j \\in \\mathcal{I}_{x_i}, j \\neq i} y_j}{n_{x_i} - 1} = \\frac{\\left(\\sum_{j \\in \\mathcal{I}_{x_i}} y_j\\right) - y_i}{n_{x_i} - 1}$$

#### The Hidden Leakage Risk in Binary Classification
While mathematically elegant for continuous regression with large sample sizes, LOO is **dangerous in binary classification**:
- If $n_c = 2$, and the observations have targets $y_1 = 1, y_2 = 0$:
  $$TE_{\\text{LOO}}(1) = \\frac{1 - 1}{2 - 1} = 0.00 \\quad (\\text{target was 1!})$$
  $$TE_{\\text{LOO}}(2) = \\frac{1 - 0}{2 - 1} = 1.00 \\quad (\\text{target was 0!})$$
- Notice what happened: **$TE_{\\text{LOO}}$ is perfectly inverted!** The model learns that $TE_{\\text{LOO}} = 0 \\implies y=1$ and $TE_{\\text{LOO}} = 1 \\implies y=0$. It exploits the feature as an inverted oracle, causing catastrophic out-of-sample failure.

---

### 18. Ordered Target Encoding: The CatBoost Innovation

#### Concept
To break target leakage without the computational complexity of nested folds, CatBoost introduced **Ordered Target Encoding**.
Instead of using future or global records, it imposes an artificial sequential ordering (or random permutation) on the training set:
$$\\sigma = (\\sigma(1), \\sigma(2), \\dots, \\sigma(N))$$

An observation $i$ is encoded using **strictly the history of observations that preceded it in the permutation**:
$$TE_{\\text{ordered}}(i) = \\frac{\\sum_{j < i, x_{\\sigma(j)} = x_{\\sigma(i)}} y_{\\sigma(j)} + s \\cdot \\mu}{\\sum_{j < i, x_{\\sigma(j)} = x_{\\sigma(i)}} 1 + s}$$
where $s$ is a smoothing prior weight.
Because observation $i$ cannot see itself or future records in the stream, target leakage is mathematically eliminated!"""))

    # Cell 20: Educational Implementation of Ordered Target Encoding
    cells.append(('code', """# Cell 15: Educational Implementation of Ordered Target Encoding
def ordered_target_encoding(
    categories: np.ndarray, 
    targets: np.ndarray, 
    smoothing: float = 1.0, 
    random_state: int = 42
) -> np.ndarray:
    \"\"\"
    Educational implementation of Ordered Target Encoding (CatBoost principle).
    Calculates cumulative statistics strictly over a random permutation stream.
    \"\"\"
    n_samples = len(categories)
    prior_mean = float(np.mean(targets))
    
    # 1. Generate random permutation
    perm_rng = np.random.default_rng(random_state)
    perm_indices = perm_rng.permutation(n_samples)
    
    # Ordered tracking accumulators
    cat_sum = {}
    cat_count = {}
    
    encoded_vals = np.empty(n_samples, dtype=float)
    
    # Stream through the ordered permutation
    for idx in perm_indices:
        cat = categories[idx]
        y_val = targets[idx]
        
        current_sum   = cat_sum.get(cat, 0.0)
        current_count = cat_count.get(cat, 0.0)
        
        # Calculate encoding strictly using past history
        encoded_vals[idx] = (current_sum + smoothing * prior_mean) / (current_count + smoothing)
        
        # Update history with current record
        cat_sum[cat]   = current_sum + y_val
        cat_count[cat] = current_count + 1.0
        
    return encoded_vals

sample_cats = X_train_raw['occupation'].head(1000).values
sample_y    = y_train_raw.head(1000).values
ordered_te_sample = ordered_target_encoding(sample_cats, sample_y, smoothing=5.0, random_state=42)

print("Ordered Target Encoding Sample Output (First 5 records):")
for i in range(5):
    print(f"  * Record {i:2d} | Category: {sample_cats[i]:20s} | Target: {sample_y[i]} | Ordered TE: {ordered_te_sample[i]:.4f}")
"""))

    return cells
