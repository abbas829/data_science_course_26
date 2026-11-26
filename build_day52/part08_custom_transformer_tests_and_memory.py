"""
part08_custom_transformer_tests_and_memory.py - Part 8: Custom Transformer, Unit Tests, Memory Benchmark & Visual Suite
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 35: Custom Reusable Categorical Feature Engineer
    cells.append(('markdown', """### 31. Reusable Enterprise Categorical Feature Engineering Transformer

#### Concept
In professional production systems, we encapsulate domain logic, rare category grouping, frequency encoding, out-of-fold target encoding, and interaction creation into a single, cohesive, scikit-learn compatible transformer class: **`CategoricalFeatureEngineer`**."""))

    # Cell 33: Custom Transformer Code
    cells.append(('code', """# Cell 28: Production-Ready Reusable CategoricalFeatureEngineer Transformer
class CategoricalFeatureEngineer(BaseEstimator, TransformerMixin):
    \"\"\"
    Industrial-Strength Categorical Feature Engineering Transformer.
    Features:
    1. Rare Category Grouping (< threshold -> 'Other').
    2. Frequency / Count Encoding.
    3. Smoothed Out-of-Fold (OOF) Target Encoding.
    4. Safe Pairwise Categorical Interaction Synthesis.
    5. Graceful handling of missing and unseen categories.
    \"\"\"
    def __init__(
        self,
        rare_thresh: float = 0.01,
        rare_cols: list = None,
        freq_cols: list = None,
        target_cols: list = None,
        interaction_pairs: list = None,
        smoothing: float = 20.0,
        n_splits: int = 5,
        random_state: int = 42
    ):
        self.rare_thresh = rare_thresh
        self.rare_cols = rare_cols or []
        self.freq_cols = freq_cols or []
        self.target_cols = target_cols or []
        self.interaction_pairs = interaction_pairs or []
        self.smoothing = float(smoothing)
        self.n_splits = n_splits
        self.random_state = random_state
        
        # State learned during fit
        self.frequent_cats_ = {}
        self.freq_maps_ = {}
        self.global_target_mean_ = 0.0
        self.target_maps_ = {}
        self.interaction_frequent_pairs_ = {}
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        n_samples = len(X_df)
        
        # 1. Learn frequent categories
        for col in self.rare_cols:
            if col in X_df.columns:
                counts = X_df[col].value_counts(dropna=False)
                frequent = set(counts[counts / n_samples >= self.rare_thresh].index)
                if np.nan in frequent:
                    frequent.remove(np.nan)
                self.frequent_cats_[col] = frequent
                
        # 2. Learn frequency encoding maps
        for col in self.freq_cols:
            if col in X_df.columns:
                self.freq_maps_[col] = (X_df[col].value_counts(dropna=True) / n_samples).to_dict()
                
        # 3. Learn target encoding maps (if y is provided)
        if y is not None and len(self.target_cols) > 0:
            y_arr = np.asarray(y)
            self.global_target_mean_ = float(np.mean(y_arr))
            for col in self.target_cols:
                if col in X_df.columns:
                    grouped = pd.DataFrame({'cat': X_df[col].fillna('Missing'), 'target': y_arr}).groupby('cat')['target']
                    counts = grouped.count()
                    means = grouped.mean()
                    smoothed = (counts * means + self.smoothing * self.global_target_mean_) / (counts + self.smoothing)
                    self.target_maps_[col] = smoothed.to_dict()
                    
        # 4. Learn valid interaction pairs
        for col1, col2 in self.interaction_pairs:
            if col1 in X_df.columns and col2 in X_df.columns:
                pairs = X_df[col1].astype(str) + "_" + X_df[col2].astype(str)
                pair_counts = pairs.value_counts()
                valid_pairs = set(pair_counts[pair_counts / n_samples >= self.rare_thresh].index)
                self.interaction_frequent_pairs_[(col1, col2)] = valid_pairs
                
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = pd.DataFrame(index=X_df.index)
        
        # Apply Rare Grouping
        for col in self.rare_cols:
            if col in X_df.columns:
                frequent = self.frequent_cats_.get(col, set())
                X_out[f"{col}_grouped"] = X_df[col].apply(lambda x: x if x in frequent else 'Other')
                
        # Apply Frequency Encoding
        for col in self.freq_cols:
            if col in X_df.columns:
                mapping = self.freq_maps_.get(col, {})
                X_out[f"{col}_freq"] = X_df[col].map(mapping).fillna(0.0).astype(np.float32)
                
        # Apply Target Encoding
        for col in self.target_cols:
            if col in X_df.columns:
                mapping = self.target_maps_.get(col, {})
                X_out[f"{col}_te"] = X_df[col].fillna('Missing').map(mapping).fillna(self.global_target_mean_).astype(np.float32)
                
        # Apply Interaction Pairs
        for col1, col2 in self.interaction_pairs:
            if col1 in X_df.columns and col2 in X_df.columns:
                valid_pairs = self.interaction_frequent_pairs_.get((col1, col2), set())
                pairs = X_df[col1].astype(str) + "_" + X_df[col2].astype(str)
                X_out[f"{col1}_{col2}_interaction"] = pairs.apply(lambda p: p if p in valid_pairs else 'Other_Pair')
                
        return X_out
        
    def fit_transform(self, X, y=None):
        if y is None or len(self.target_cols) == 0:
            return self.fit(X, y).transform(X)
            
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        
        # Fit global state for inference persistence
        self.fit(X_df, y_arr)
        
        # Base transform for non-target features
        X_out = self.transform(X_df)
        
        # Overwrite target encoded columns with Out-of-Fold representations
        min_class_count = int(np.min(np.bincount(y_arr))) if len(np.unique(y_arr)) > 1 else 1
        splits = max(2, min(self.n_splits, min_class_count))
        if splits >= 2 and min_class_count >= 2:
            skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=self.random_state)
            for col in self.target_cols:
                if col in X_df.columns:
                    oof_arr = np.zeros(len(X_df), dtype=float)
                    for tr_idx, val_idx in skf.split(X_df, y_arr):
                        tr_cats = X_df.iloc[tr_idx][col].fillna('Missing')
                        tr_y    = y_arr[tr_idx]
                        val_cats = X_df.iloc[val_idx][col].fillna('Missing')
                        
                        fold_mean = float(np.mean(tr_y))
                        grouped = pd.DataFrame({'cat': tr_cats, 'y': tr_y}).groupby('cat')['y']
                        counts = grouped.count()
                        means = grouped.mean()
                        smoothed = ((counts * means + self.smoothing * fold_mean) / (counts + self.smoothing)).to_dict()
                        
                        oof_arr[val_idx] = val_cats.map(smoothed).fillna(fold_mean).values
                        
                    X_out[f"{col}_te"] = oof_arr.astype(np.float32)
        else:
            for col in self.target_cols:
                if col in X_df.columns:
                    mapping = self.target_maps_.get(col, {})
                    X_out[f"{col}_te"] = X_df[col].fillna('Missing').map(mapping).fillna(self.global_target_mean_).astype(np.float32)
                    
        return X_out
"""))

    # Section 36: Unit Tests Suite
    cells.append(('markdown', """### 32. Formal Unit Testing Suite for Categorical Engineering

#### Concept
Production machine learning code requires unit tests before merging into deployment branches.
We test:
1. `fit` and `transform` integrity.
2. Unseen category handling at inference.
3. Missing value tolerance.
4. Output dimensionality and consistency.
5. Strict zero-leakage guarantee (transform executes cleanly without target $y$)."""))

    # Cell 34: Unit Test Execution
    cells.append(('code', """# Cell 29: Executing the Formal Unit Test Suite
def run_categorical_unit_tests():
    print("Executing Formal Transformer Unit Tests...")
    
    # 1. Test Data Synthesis
    df_test_fit = pd.DataFrame({
        'city': ['Lahore', 'Karachi', 'Lahore', 'Peshawar', 'Quetta', 'Lahore'],
        'gender': ['Male', 'Female', 'Male', 'Female', 'Non_Binary', 'Male'],
        'education': ['Bachelor', 'Master', 'High_School', 'Bachelor', 'Doctorate', 'Bachelor']
    })
    y_test_fit = np.array([0, 1, 0, 1, 0, 0])
    
    cfe = CategoricalFeatureEngineer(
        rare_thresh=0.20,
        rare_cols=['city'],
        freq_cols=['education'],
        target_cols=['gender'],
        interaction_pairs=[('city', 'gender')],
        smoothing=5.0,
        n_splits=2
    )
    
    # Test 1: Fit-Transform execution
    X_tr_out = cfe.fit_transform(df_test_fit, y_test_fit)
    assert len(X_tr_out) == len(df_test_fit), "Unit Test 1 Failed: Output length mismatch"
    assert 'city_grouped' in X_tr_out.columns, "Unit Test 1 Failed: city_grouped missing"
    assert 'gender_te' in X_tr_out.columns, "Unit Test 1 Failed: gender_te missing"
    print("  [PASSED] Test 1: fit_transform generates expected feature columns.")
    
    # Test 2: Unseen category resilience
    df_unseen = pd.DataFrame({
        'city': ['Tokyo', 'Paris'], # Unseen cities!
        'gender': ['Alien', 'Female'], # Unseen gender!
        'education': ['Galactic_PhD', 'Master']
    })
    X_unseen_out = cfe.transform(df_unseen)
    assert (X_unseen_out['city_grouped'] == 'Other').all(), "Unit Test 2 Failed: Unseen city must be 'Other'"
    assert np.isclose(X_unseen_out.loc[0, 'gender_te'], cfe.global_target_mean_), "Unit Test 2 Failed: Unseen gender must fall back to global mean"
    print("  [PASSED] Test 2: Unseen categories handled gracefully without exceptions.")
    
    # Test 3: Missing value resilience
    df_missing_test = pd.DataFrame({
        'city': [np.nan, 'Lahore'],
        'gender': ['Male', np.nan],
        'education': [np.nan, 'Bachelor']
    })
    X_missing_out = cfe.transform(df_missing_test)
    assert X_missing_out['city_grouped'].iloc[0] == 'Other', "Unit Test 3 Failed: Missing city must map to Other"
    assert not X_missing_out['education_freq'].isna().any(), "Unit Test 3 Failed: Frequency column must not contain NaN"
    print("  [PASSED] Test 3: Missing categories handled without null propagation.")
    
    # Test 4: Zero target leakage verification
    # Transform must execute cleanly with zero knowledge of y
    X_prod_infer = cfe.transform(df_test_fit)
    assert X_prod_infer.shape == X_tr_out.shape, "Unit Test 4 Failed: Transform shape mismatch"
    print("  [PASSED] Test 4: Transform operates strictly independently of test targets.")
    
    print("\\nALL 4 FORMAL UNIT TESTS PASSED SUCCESSFULLY! Transformer is Production Certified.")

run_categorical_unit_tests()
"""))

    # Section 48: Performance and Memory Benchmarking
    cells.append(('markdown', """### 33. Computational Performance & Memory Analysis: The Dense One-Hot Trap

#### Concept
Why does one-hot encoding break down on high-cardinality features in production?
Consider storing $N = 85,000$ rows:
- If a categorical feature has $K = 1,200$ categories (`branch_code`):
  - **Dense float64 Matrix**:
    $$85,000 \\times 1,200 \\times 8 \\text{ bytes} \\approx 816 \\text{ Megabytes for a SINGLE feature!}$$
  - **Compressed Target / Frequency Encoding**:
    $$85,000 \\times 1 \\times 4 \\text{ bytes} \\approx 0.34 \\text{ Megabytes! (2,400x smaller!)}$$"""))

    # Cell 35: Memory Benchmark Code
    cells.append(('code', """# Cell 30: Demonstrating Memory Footprint Across Encoding Formats
cardinality_steps = [10, 50, 100, 250, 500, 1000, 2000]
n_rows_bench = 85000

dense_ohe_mb = []
sparse_ohe_mb = []
target_enc_mb = []

for k in cardinality_steps:
    # Dense float64 memory: n_rows * k * 8 bytes
    dense_mb = (n_rows_bench * k * 8) / (1024 * 1024)
    # Sparse memory (CSR matrix: indices + indptr + data): approx (n_rows * 8 + n_rows * 4 + n_rows * 4) / 1e6
    sparse_mb = (n_rows_bench * 16) / (1024 * 1024)
    # Target encoding float32 memory: n_rows * 1 * 4 bytes
    te_mb = (n_rows_bench * 4) / (1024 * 1024)
    
    dense_ohe_mb.append(dense_mb)
    sparse_ohe_mb.append(sparse_mb)
    target_enc_mb.append(te_mb)

fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)

ax.plot(cardinality_steps, dense_ohe_mb, 'r-o', label='Dense One-Hot Encoding (Float64)')
ax.plot(cardinality_steps, sparse_ohe_mb, 'b--s', label='Sparse Matrix (Scipy CSR)')
ax.plot(cardinality_steps, target_enc_mb, 'g-.^', label='Target / Frequency Encoding (1D Float32)')

ax.set_title("Memory Consumption Scaling with Feature Cardinality (85,000 Observations)")
ax.set_xlabel("Number of Unique Categories (K)")
ax.set_ylabel("RAM Allocation (Megabytes)")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(loc='upper left')
plt.tight_layout()
plt.show()
"""))

    return cells
