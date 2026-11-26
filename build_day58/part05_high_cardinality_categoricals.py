"""
part05_high_cardinality_categoricals.py
PART 5 — High-Cardinality Categorical Feature Engineering
Challenges, FrequencyEncoder Transformer, Leakage-Free Out-of-Fold Target Encoding with Smoothing, and Category Crosses
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Theory of High-Cardinality Categoricals
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 5 — High-Cardinality Categorical Feature Engineering

---

## 1. The High-Cardinality Dilemma

In real-world fraud and risk systems, categorical features like `merchant_id` (850 categories), IP subnets, or postal codes frequently exhibit hundreds or thousands of unique discrete levels.

Applying standard One-Hot Encoding (OHE) directly to high-cardinality features causes severe failure modes:
1. **Curse of Dimensionality:** Expanding an 850-level categorical adds 850 sparse binary columns, drastically diluting sample density and slowing optimization.
2. **Memory and Cache Inefficiency:** A dense matrix of 850 one-hot columns across 35,000 rows consumes substantial RAM and degrades CPU L1/L2 cache locality during matrix multiplications.
3. **Tree Ensemble Degradation:** Decision trees partition one feature at a time. In a one-hot encoded matrix, selecting one sparse binary dummy ($99.8\%$ zeros) provides almost zero variance reduction, causing trees to waste depth and overfit rare categories.
4. **Unseen Levels in Production:** Out-of-vocabulary merchants in production cannot be represented without predefined fallback mechanisms.

---

## 2. Encoding Strategies for High-Cardinality Variables

| Strategy | Dimensionality Output | Handles Unseen Levels? | Preserves Target Monotonicity? | Leakage Vulnerability |
| :--- | :--- | :--- | :--- | :--- |
| **One-Hot Encoding with Rare Pooling** | Controlled (e.g., top 30 + `'Other'`) | Yes (routed to `'Other'`) | No (unordered binaries) | Low (if threshold learned on train) |
| **Frequency / Count Encoding** | Exactly 1 continuous column | Yes (maps to 0 or rare count) | Captures popularity/prevalence | Zero (unsupervised statistic) |
| **Feature Hashing (Hash Trick)** | Fixed $B$ buckets (e.g., 64) | Yes (deterministic hash) | No (hash collisions induce noise) | Zero (fixed algorithm) |
| **Out-of-Fold (OOF) Target Encoding** | Exactly 1 continuous column | Yes (fallback to global mean) | Strong (direct estimate of $\mathbb{E}[y \mid c]$) | **Critical:** Must use out-of-fold splitting to prevent catastrophic leakage |

---

## 3. The Mathematics of Leak-Free Out-of-Fold Target Encoding with Smoothing

Target encoding replaces category level $c$ with the expected target value conditional on that category: $\hat{S}_c \approx \mathbb{E}[y \mid X_{\text{cat}} = c]$.

### 3.1 Catastrophic Naive Target Encoding (Why It Leaks)
If we compute:
$$
\hat{S}_c = \frac{1}{N_c} \sum_{i \in c} y_i
$$
and apply this directly to the training rows, the feature for row $i$ contains its own target $y_i$. For rare categories with $N_c = 1$, the encoded feature becomes exactly $y_i$. A decision tree or linear model simply splits on $\hat{S}_c = 1.0$, achieving $100\%$ training accuracy and near-zero test generalization.

### 3.2 Solution: K-Fold Out-of-Fold (OOF) Splitting + Bayesian Smoothing
To eliminate leakage, the training set is partitioned into $K$ disjoint folds. For any training observation $i \in \text{Fold}_k$, the category statistic is computed **strictly using out-of-fold observations** $\text{Fold}_{-k}$:

$$
\hat{S}_{c, -k} = \frac{n_{c, -k} \cdot \bar{y}_{c, -k} + m \cdot \bar{y}_{\text{global}, -k}}{n_{c, -k} + m}
$$

where:
- $n_{c, -k}$ is the count of category $c$ in all folds except $k$.
- $\bar{y}_{c, -k}$ is the mean target for category $c$ in all folds except $k$.
- $\bar{y}_{\text{global}, -k}$ is the global target mean across all folds except $k$.
- $m \ge 0$ is the **Bayesian smoothing weight** (shrinkage parameter). For small sample sizes ($n \ll m$), the estimate shrinks towards the global prior mean $\bar{y}_{\text{global}}$, preventing overfitting on rare merchants.

For inference on validation and test sets, the encoder uses the global smoothed statistics computed across the entire training set.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - FrequencyEncoder Implementation with Unit Tests
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# REUSABLE CUSTOM TRANSFORMER: FrequencyEncoder
# =============================================================================

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """
    Transforms categorical columns into their empirical relative frequencies
    learned strictly from the training partition.
    
    Parameters
    ----------
    cols : Optional[List[str]]
        List of categorical column names to encode. If None, encodes all object/category columns.
    unseen_value : float, default=0.0
        Fallback value assigned to unseen categories encountered at inference time.
    normalize : bool, default=True
        If True, returns proportion (count / N); if False, returns raw counts.
    """
    def __init__(self, cols: Optional[List[str]] = None, unseen_value: float = 0.0, normalize: bool = True):
        self.cols = cols
        self.unseen_value = unseen_value
        self.normalize = normalize
        self.freq_maps_: Dict[str, Dict[Any, float]] = {}
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FrequencyEncoder':
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        target_cols = self.cols if self.cols is not None else X.select_dtypes(include=['object', 'category']).columns.tolist()
        self.target_cols_ = target_cols
        self.freq_maps_ = {}
        n_rows = len(X)
        
        for c in target_cols:
            val_counts = X[c].value_counts(dropna=False)
            if self.normalize:
                freq_dict = (val_counts / n_rows).to_dict()
            else:
                freq_dict = val_counts.to_dict()
            self.freq_maps_[c] = freq_dict
            
        self.feature_names_out_ = [f"{c}_freq" for c in target_cols]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        X_out = pd.DataFrame(index=X.index)
        for c, out_col in zip(self.target_cols_, self.feature_names_out_):
            mapping = self.freq_maps_.get(c, {})
            # Map category; if unseen, fill with unseen_value
            X_out[out_col] = X[c].map(mapping).fillna(self.unseen_value).astype(float)
            
        return X_out

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        return np.array(self.feature_names_out_)


# --- UNIT TEST FOR FrequencyEncoder ---
def test_frequency_encoder():
    df_test_train = pd.DataFrame({'cat': ['A', 'A', 'A', 'B', 'C']})
    df_test_val = pd.DataFrame({'cat': ['A', 'B', 'D', np.nan]}) # 'D' is unseen
    
    enc = FrequencyEncoder(cols=['cat'], unseen_value=0.0, normalize=True)
    res_train = enc.fit_transform(df_test_train)
    res_val = enc.transform(df_test_val)
    
    assert res_train['cat_freq'].iloc[0] == 0.6, f"Expected 0.6, got {res_train['cat_freq'].iloc[0]}"
    assert res_train['cat_freq'].iloc[3] == 0.2, f"Expected 0.2, got {res_train['cat_freq'].iloc[3]}"
    assert res_val['cat_freq'].iloc[0] == 0.6, f"Validation 'A' should be 0.6"
    assert res_val['cat_freq'].iloc[2] == 0.0, f"Unseen 'D' should be mapped to 0.0"
    assert len(enc.get_feature_names_out()) == 1, "Feature names out should have 1 element"
    print("FrequencyEncoder Unit Tests PASSED successfully!")

test_frequency_encoder()
'''))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Leak-Free Out-of-Fold Target Encoder Implementation
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# LEAKAGE-FREE OUT-OF-FOLD (OOF) TARGET ENCODER WITH BAYESIAN SMOOTHING
# =============================================================================

class OutOfFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """
    Leak-free Out-of-Fold Target Encoder with Bayesian empirical m-smoothing.
    
    Uses K-Fold partitioning during fit_transform to ensure no training row
    leaks its own target label into its encoded representation.
    
    Parameters
    ----------
    col : str
        Target categorical column to encode (e.g. 'merchant_id').
    n_splits : int, default=5
        Number of out-of-fold splits for training encoding.
    smoothing : float, default=20.0
        Bayesian shrinkage weight (m). Higher values shrink estimates toward prior.
    random_state : int, default=42
        Reproducibility seed for K-Fold generation.
    """
    def __init__(self, col: str, n_splits: int = 5, smoothing: float = 20.0, random_state: int = 42):
        self.col = col
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state
        self.global_mean_: float = 0.0
        self.mapping_: Dict[Any, float] = {}
        self.feature_name_out_: str = f"{col}_oof_te"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'OutOfFoldTargetEncoder':
        y_arr = np.asarray(y)
        self.global_mean_ = float(np.mean(y_arr))
        m = self.smoothing
        
        # Calculate full training set smoothed estimates for inference
        stats_df = pd.DataFrame({'cat': X[self.col], 'target': y_arr})
        grouped = stats_df.groupby('cat')['target'].agg(['count', 'mean'])
        
        # Bayesian m-estimate formula: (n * mean + m * prior) / (n + m)
        smoothed_series = (grouped['count'] * grouped['mean'] + m * self.global_mean_) / (grouped['count'] + m)
        self.mapping_ = smoothed_series.to_dict()
        return self

    def fit_transform_train(self, X: pd.DataFrame, y: pd.Series) -> pd.Series:
        """
        Compute out-of-fold target encoding for training rows to eliminate target leakage.
        """
        self.fit(X, y)
        y_arr = np.asarray(y)
        oof_series = pd.Series(index=X.index, dtype=float)
        
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        m = self.smoothing
        
        for train_idx, oof_idx in kf.split(X):
            X_tr_fold = X.iloc[train_idx]
            y_tr_fold = y_arr[train_idx]
            fold_global_mean = float(np.mean(y_tr_fold))
            
            # Compute fold statistics strictly on out-of-fold training data
            fold_df = pd.DataFrame({'cat': X_tr_fold[self.col], 'target': y_tr_fold})
            grp = fold_df.groupby('cat')['target'].agg(['count', 'mean'])
            fold_smoothed = (grp['count'] * grp['mean'] + m * fold_global_mean) / (grp['count'] + m)
            fold_map = fold_smoothed.to_dict()
            
            # Encode the held-out fold
            oof_cats = X.iloc[oof_idx][self.col]
            oof_series.iloc[oof_idx] = oof_cats.map(fold_map).fillna(fold_global_mean).values
            
        return oof_series

    def transform(self, X: pd.DataFrame) -> pd.Series:
        """
        Transform validation or test sets using the global smoothed statistics.
        """
        return X[self.col].map(self.mapping_).fillna(self.global_mean_).astype(float)


# --- Apply Frequency and Target Encoding to merchant_id (850 categories) ---
freq_enc_merchant = FrequencyEncoder(cols=['merchant_id'], normalize=True)
freq_enc_merchant.fit(df_train)
train_merchant_freq = freq_enc_merchant.transform(df_train)
val_merchant_freq = freq_enc_merchant.transform(df_val)

oof_te_merchant = OutOfFoldTargetEncoder(col='merchant_id', n_splits=5, smoothing=15.0, random_state=RANDOM_STATE)
train_merchant_oof_te = oof_te_merchant.fit_transform_train(df_train, df_train['is_fraud'])
val_merchant_te = oof_te_merchant.transform(df_val)

# Attach encoded columns to temporary evaluation subsets
df_train_cat_enc = pd.DataFrame({
    'merchant_id': df_train['merchant_id'],
    'merchant_freq': train_merchant_freq['merchant_id_freq'],
    'merchant_oof_te': train_merchant_oof_te,
    'is_fraud': df_train['is_fraud']
})

print("=" * 80)
print("HIGH-CARDINALITY CATEGORICAL ENCODING INSPECTION (merchant_id)")
print("=" * 80)
print(f"Total Unique Merchants in Training Set: {df_train['merchant_id'].nunique():,}")
print(f"Global Prior Fraud Rate: {oof_te_merchant.global_mean_*100:.2f}%\n")
print(df_train_cat_enc.head(8))

# Check correlation of OOF encoded merchant with fraud target vs naive leak
corr_oof = np.corrcoef(df_train_cat_enc['merchant_oof_te'], df_train_cat_enc['is_fraud'])[0, 1]
print(f"\nEmpirical Correlation with Target (OOF Encoded) : r = {corr_oof:.3f} (Realistic predictive signal)")
'''))

    return cells
