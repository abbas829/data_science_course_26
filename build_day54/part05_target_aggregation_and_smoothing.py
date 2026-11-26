"""
part05_target_aggregation_and_smoothing.py
Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
Sections 24, 25, 26, 31, 32: Target Aggregation, Out-of-Fold Encoding, Empirical Smoothing & Outlier Features.
"""

def get_cells():
    cells = []

    # Section 24
    cells.append(('markdown', """---

## 24. Target-Based Aggregation: Power, Peril & Catastrophic Leakage

### Concept
**Target-based aggregation** (also known as Mean Target Encoding) replaces a categorical entity identifier with the historical conditional expectation of the target variable given that entity:
$$\\text{TargetRate}_g = P(Y = 1 \\mid E = g) = \\frac{\\sum_{i \\in g} y_i}{n_g}$$

Examples:
- Historical fraud rate per merchant.
- Default rate per customer segment.
- Cancellation rate per product category.

### Why Target Aggregations Are Invaluable
High-cardinality entities (like 250 merchants or 5,000 customers) cannot be one-hot encoded without creating an unmanageable sparse matrix that causes tree models to split inefficiently. Target encoding collapses high-cardinality categories into a single, high-density continuous numerical signal directly aligned with model optimization objectives.

---

### The Fatal Mistake: Demonstrating Naive (Leaky) Target Encoding First
To truly understand why target encoding is dangerous, we must witness the **self-inclusion catastrophe**.

Suppose a rare merchant appears only once in the dataset ($n_g = 1$) and that transaction is fraudulent ($y_1 = 1$).
If we calculate the group mean over the whole dataset:
$$\\bar{y}_g = \\frac{1}{1} = 1.0$$
When the model evaluates row 1, it sees a feature value of $1.0$. The tree creates a split `if target_rate >= 0.99 -> Predict Fraud`. The model has essentially memorized its own label!
"""))

    cells.append(('code', """# Demonstration of Catastrophic Naive Target Encoding Leakage
def demonstrate_naive_target_leakage():
    # Synthetic micro-dataset with rare entities
    df_toy = pd.DataFrame({
        'merchant_id': ['M_RARE_1', 'M_RARE_2', 'M_COMMON', 'M_COMMON', 'M_COMMON', 'M_COMMON'],
        'amount': [500, 25, 100, 150, 80, 120],
        'is_fraud': [1, 0, 0, 0, 1, 0]  # M_RARE_1 has 1 transaction which is fraud!
    })

    print("Toy Dataset with Rare Entities:")
    display(df_toy)

    # NAIVE (LEAKY) COMPUTATION: Entire dataset grouped at once
    naive_map = df_toy.groupby('merchant_id')['is_fraud'].mean()
    df_toy['naive_leaky_target_rate'] = df_toy['merchant_id'].map(naive_map)

    print("\\nNaive Target-Encoded Feature (NOTE ROW 0):")
    display(df_toy[['merchant_id', 'is_fraud', 'naive_leaky_target_rate']])
    print("ANALYSIS OF THE DISASTER:")
    print("Row 0's feature value is EXACTLY 1.0 because Row 0's own target was included in its calculation!")
    print("In cross-validation or training, the classifier achieves near-perfect score without learning anything generalizable.")

demonstrate_naive_target_leakage()
"""))

    # Section 25
    cells.append(('markdown', """---

## 25. Leakage-Safe Target Aggregation: Out-of-Fold (OOF) Architecture

### The Solution: The Out-of-Fold Principle
To calculate a target-derived feature for observation $i$ during training, **observation $i$'s own label must never participate in the calculation**.

```text
========================================================================
           OUT-OF-FOLD (OOF) TARGET AGGREGATION PROTOCOL
========================================================================
 Training Data (K=5 Folds)
 ┌──────────────────────────────────────────────────────────────────┐
 │ Fold 1 (20%) │ Fold 2 (20%) │ Fold 3 (20%) │ Fold 4 (20%) │ Fold 5 (20%) │
 └──────────────────────────────────────────────────────────────────┘
 
 For Fold 1 Training Rows:
   1. Mask out Fold 1.
   2. Compute group target rates exclusively using Folds [2, 3, 4, 5].
   3. Apply smoothing against global mean of Folds [2, 3, 4, 5].
   4. Broadcast computed rates onto Fold 1 rows.
 
 Repeat for Folds 2, 3, 4, 5.
 
 For Hold-Out Validation / Test Rows:
   Compute target rates using 100% of the Training Folds combined.
   NEVER use validation or test target labels!
========================================================================
```

### Production Class: `OutOfFoldGroupTargetEncoder`
Below is a full scikit-learn compatible transformer implementing K-Fold isolation, empirical smoothing, and global prior fallbacks.
"""))

    cells.append(('code', """# Production-Grade Out-of-Fold Target Encoder
class OutOfFoldGroupTargetEncoder(BaseEstimator, TransformerMixin):
    \"\"\"Leakage-safe Out-of-Fold Group Target Encoder with Empirical Bayes Smoothing.\"\"\"
    
    def __init__(
        self,
        group_cols: Union[str, List[str]],
        target_col: str = 'is_fraud',
        smoothing: float = 20.0,
        n_splits: int = 5,
        random_state: int = 42
    ):
        self.group_cols = [group_cols] if isinstance(group_cols, str) else group_cols
        self.target_col = target_col
        self.smoothing = float(smoothing)
        self.n_splits = n_splits
        self.random_state = random_state
        
        self.global_mean_: float = 0.0
        self.full_mapping_: Dict[Any, float] = {}
        
    def _compute_smoothed_rate(
        self,
        counts: pd.Series,
        sums: pd.Series,
        global_mean: float
    ) -> pd.Series:
        \"\"\"Applies Empirical Bayes smoothing: (n * mean + m * global_mean) / (n + m).\"\"\"
        smoothed = (sums + (self.smoothing * global_mean)) / (counts + self.smoothing)
        return smoothed

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'OutOfFoldGroupTargetEncoder':
        \"\"\"Fits group target statistics on 100% of the training split.\"\"\"
        X_df = X.copy()
        target = y if y is not None else X_df[self.target_col]
        X_df['_target_'] = target.values
        
        self.global_mean_ = float(target.mean())

        # Full training mapping for test-time inference
        grouped = X_df.groupby(self.group_cols)['_target_']
        grp_counts = grouped.count()
        grp_sums = grouped.sum()
        
        smoothed_rates = self._compute_smoothed_rate(grp_counts, grp_sums, self.global_mean_)
        self.full_mapping_ = smoothed_rates.to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        \"\"\"Applies fitted training rates onto unseen test/inference data with global fallback.\"\"\"
        X_df = X.copy()
        out_col_name = f"oof_target_{'_'.join(self.group_cols)}"
        
        if len(self.group_cols) == 1:
            key_series = X_df[self.group_cols[0]]
            encoded_vals = key_series.map(self.full_mapping_).fillna(self.global_mean_)
        else:
            key_tuples = list(zip(*[X_df[c] for c in self.group_cols]))
            encoded_vals = pd.Series(
                [self.full_mapping_.get(k, self.global_mean_) for k in key_tuples],
                index=X_df.index
            )

        return pd.DataFrame({out_col_name: encoded_vals.astype(np.float32)}, index=X_df.index)

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        \"\"\"Computes Out-of-Fold target features for training rows using Stratified K-Fold.\"\"\"
        X_df = X.copy()
        target = y if y is not None else X_df[self.target_col]
        X_df['_target_'] = target.values
        
        # Fit master state
        self.fit(X, y)
        
        out_col_name = f"oof_target_{'_'.join(self.group_cols)}"
        oof_encoded = np.zeros(len(X_df), dtype=np.float32)

        # Stratified K-Fold partition
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        for train_idx, val_idx in skf.split(X_df, target):
            fold_train = X_df.iloc[train_idx]
            fold_val = X_df.iloc[val_idx]
            
            fold_global_mean = float(fold_train['_target_'].mean())
            
            # Compute stats strictly on out-of-fold training portion
            fold_grouped = fold_train.groupby(self.group_cols)['_target_']
            f_counts = fold_grouped.count()
            f_sums = fold_grouped.sum()
            f_smoothed = self._compute_smoothed_rate(f_counts, f_sums, fold_global_mean)
            f_map = f_smoothed.to_dict()

            if len(self.group_cols) == 1:
                val_keys = fold_val[self.group_cols[0]]
                oof_encoded[val_idx] = val_keys.map(f_map).fillna(fold_global_mean).values.astype(np.float32)
            else:
                val_tuples = list(zip(*[fold_val[c] for c in self.group_cols]))
                oof_encoded[val_idx] = np.array([f_map.get(k, fold_global_mean) for k in val_tuples], dtype=np.float32)

        return pd.DataFrame({out_col_name: oof_encoded}, index=X_df.index)

# Execute OOF Target Encoding on Merchant ID
encoder = OutOfFoldGroupTargetEncoder(
    group_cols='merchant_id',
    target_col='is_fraud',
    smoothing=15.0,
    n_splits=5,
    random_state=42
)

# Apply fit_transform on transactions
df_oof_merch = encoder.fit_transform(df_transactions)
print("Out-of-Fold Merchant Target Encoding Successfully Computed:")
print(f"  * Global Target Mean (Prior): {encoder.global_mean_ * 100:.2f}%")
print(f"  * OOF Feature Shape         : {df_oof_merch.shape}")
print(f"  * Non-Null Verification     : {df_oof_merch['oof_target_merchant_id'].isnull().sum() == 0}")
display(pd.concat([
    df_transactions[['merchant_id', 'is_fraud']].head(6),
    df_oof_merch.head(6)
], axis=1))
"""))

    # Section 26
    cells.append(('markdown', """---

## 26. Empirical Bayes Smoothing: Balancing Evidence & Priors

### Concept & Formula
When estimating a group rate (such as merchant fraud rate), sample size dictates estimation credibility.
- If Merchant $A$ has 5,000 transactions and 150 frauds ($3.0\\%$), our estimate has very tight confidence bounds.
- If Merchant $B$ has 2 transactions and 1 fraud ($50.0\\%$), trusting this $50\\%$ estimate would severely mislead the model.

**Empirical Bayes Smoothing Formula:**
$$\\text{SmoothedRate}_g = \\frac{n_g \\bar{y}_g + m \\mu}{n_g + m}$$
where:
- $n_g$ is the sample size (observation count) of group $g$.
- $\\bar{y}_g$ is the raw empirical sample mean of group $g$.
- $\\mu$ is the global prior mean across all training data.
- $m$ is the **smoothing strength (pseudocount parameter)**.

### Intuition of the Smoothing Weight $m$
- When $n_g \\ll m$ (tiny sample size), $\\text{SmoothedRate}_g \\approx \\mu$ (regresses heavily toward the global mean).
- When $n_g \\gg m$ (large sample size), $\\text{SmoothedRate}_g \\approx \\bar{y}_g$ (converges to empirical reality).
- When $n_g = m$, the empirical evidence and global prior receive exactly equal weight ($50\\% / 50\\%$).

---

### Demonstrating Smoothing Strengths Across Diverse Group Sizes
"""))

    cells.append(('code', """# Comparing Empirical Bayes Smoothing Strengths
def compare_smoothing_strengths(
    sample_sizes: List[int],
    empirical_rates: List[float],
    global_mean: float = 0.035,
    m_values: List[float] = [2.0, 10.0, 50.0, 200.0]
) -> pd.DataFrame:
    \"\"\"Computes smoothed rates across a spectrum of group sizes and smoothing strengths.\"\"\"
    records = []
    for n, raw_rate in zip(sample_sizes, empirical_rates):
        row = {
            'Group Size (n)': n,
            'Raw Empirical Rate': f"{raw_rate * 100:.1f}%"
        }
        sums = n * raw_rate
        for m in m_values:
            smoothed = (sums + (m * global_mean)) / (n + m)
            row[f'Smoothed (m={int(m)})'] = f"{smoothed * 100:.2f}%"
        records.append(row)
    return pd.DataFrame(records)

df_smoothing_comparison = compare_smoothing_strengths(
    sample_sizes=[1, 2, 5, 20, 100, 1000],
    empirical_rates=[1.0, 0.50, 0.20, 0.15, 0.10, 0.08],
    global_mean=0.035,
    m_values=[5.0, 20.0, 50.0, 100.0]
)

print("Empirical Bayes Smoothing Across Group Sizes (Global Prior = 3.50%):")
display(df_smoothing_comparison)
"""))

    # Section 31
    cells.append(('markdown', """---

## 31. Group-Based Outlier & Anomaly Features (Unsupervised)

### Concept
While target encoding leverages the dependent label $Y$, **unsupervised group outlier features** leverage solely the feature distribution $X$ relative to its peer group. These features are:
- 100% immune to target leakage.
- Completely valid at inference time.
- Highly predictive of fraud, money laundering, and data entry errors.

### Engineered Outlier Signals
1. `is_amount_above_cust_median`: Binary flag indicating whether the transaction exceeds the customer's typical median amount.
2. `is_amount_above_merch_p95`: Flag indicating whether the transaction exceeds the 95th percentile for that merchant.
3. `is_extreme_group_zscore`: Binary indicator whether $|Z_{\\text{group}}| > 3.0$ (Chebyshev/Normal extreme tail).
"""))

    cells.append(('code', """# Unsupervised Group Anomaly Feature Engine
def engineer_group_outlier_features(transactions: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Generates unsupervised group-relative anomaly flags and threshold crossings.\"\"\"
    tx = transactions[['customer_id', 'merchant_id', 'transaction_amount']].copy()

    # 1. Customer median threshold
    cust_median = tx.groupby('customer_id')['transaction_amount'].transform('median')
    is_above_cust_median = (tx['transaction_amount'] > cust_median).astype(np.int8)

    # 2. Customer 95th percentile
    cust_p95 = tx.groupby('customer_id')['transaction_amount'].transform(lambda x: x.quantile(0.95))
    is_above_cust_p95 = (tx['transaction_amount'] > cust_p95).astype(np.int8)

    # 3. Merchant standard z-score
    merch_mean = tx.groupby('merchant_id')['transaction_amount'].transform('mean')
    merch_std = tx.groupby('merchant_id')['transaction_amount'].transform('std').fillna(0.0)
    merch_z = ((tx['transaction_amount'] - merch_mean) / merch_std.replace(0.0, np.nan)).fillna(0.0)
    is_extreme_merch_outlier = (merch_z > 3.0).astype(np.int8)

    return pd.DataFrame({
        'is_above_cust_median': is_above_cust_median,
        'is_above_cust_p95': is_above_cust_p95,
        'merch_amount_zscore': merch_z.round(3).astype(np.float32),
        'is_extreme_merch_outlier': is_extreme_merch_outlier
    }, index=transactions.index)

df_outlier_feats = engineer_group_outlier_features(df_transactions)
print("Unsupervised Group Outlier Features (Sample Rows):")
display(pd.concat([
    df_transactions[['customer_id', 'merchant_id', 'transaction_amount']].head(6),
    df_outlier_feats.head(6)
], axis=1))
"""))

    # Section 32
    cells.append(('markdown', """---

## 32. Multi-Level Group-Based Normalization Architecture

### Concept & Training-Serving Boundaries
Standardization is often performed globally across the training matrix:
$$X_{\\text{scaled}} = \\frac{X - \\mu_{\\text{train}}}{\\sigma_{\\text{train}}}$$

However, in multi-entity tabular problems, features can be normalized at multiple granularities:
1. **Global Normalization:** Entire dataset scaled to zero mean and unit variance.
2. **Entity-Level Normalization:** Standardized within the customer's own history.
3. **Peer-Level Normalization:** Standardized within the customer's segment or merchant's category.

### Strict Leakage Rule for Normalization
Group parameters $(\\mu_{\\text{group}}, \\sigma_{\\text{group}})$ **must be fitted strictly on the training partition**. When scoring inference or test records, we map the pre-computed training parameters onto the test entities. Unseen entities fall back to the global training baseline.
"""))

    return cells
