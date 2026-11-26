"""
part05_automated_feature_generator.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Sections 9 & 10: Automated Feature Engineering Fundamentals, Reusable AutomatedFeatureGenerator Class & Comprehensive 10-Point Unit Test Suite.
"""

def get_cells():
    cells = []

    # Section 9: Automated Feature Engineering Fundamentals Markdown
    cells.append(('markdown', r"""---

## 9. Automated Feature Engineering Fundamentals

### 9.1 The Paradigm of Controlled Transformation Search
Manual feature engineering requires data scientists to craft ad-hoc mathematical combinations based on intuition or domain interviews. While domain expertise is indispensable, manual exploration is inherently:
1. **Incomplete:** Subtle high-order relationships and cross-entity synergies are routinely overlooked.
2. **Error-Prone:** Manual scripts frequently leak point-in-time state or break when encountering production missingness.
3. **Unstandardized:** Ad-hoc scripts lack clear provenance metadata and cannot be audited.

**Automated Feature Engineering (AFE)** reframes feature creation as a **systematic, constrained search over a structured space of mathematical primitives**.

```
                ┌────────────────────────────────────────────────────────┐
                │                  FEATURE PRIMITIVES                    │
                └────────────────────────────────────────────────────────┘
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
    ┌──────────────────────────┐            ┌──────────────────────────┐
    │ TRANSFORMATION PRIMITIVES│            │  AGGREGATION PRIMITIVES  │
    │ Applied to single rows   │            │ Applied across groups    │
    │  * x1 * x2               │            │  * count(events)         │
    │  * x1 / (x2 + eps)       │            │  * mean(amount)          │
    │  * log(x + 1), x^2       │            │  * std(amount)           │
    │  * cat1_x_cat2           │            │  * max(amount)           │
    └──────────────────────────┘            └──────────────────────────┘
```

---

### 9.2 Deep Feature Synthesis (DFS) Principles
Pioneered in automated systems such as Featuretools, Deep Feature Synthesis traverses relational database entity graphs:
- **Entity Graph:** Tables linked by foreign keys (e.g., $Customers \xrightarrow{1:M} Accounts \xrightarrow{1:M} Transactions$).
- **Feature Depth:** The number of cascaded primitive operations applied sequentially.
  - *Depth 1:* Direct aggregations on immediate child records (e.g., `customer_mean_transaction_amount`).
  - *Depth 2:* Aggregations of transformed values or multi-hop traversals (e.g., `customer_mean(transaction_amount * risk_score)`).
- **Search Space Control:** Unconstrained DFS with depth $\ge 3$ triggers exponential search-space explosion. Enterprise pipelines enforce strict constraints: maximum depth $\le 2$, minimum variance filtering, and domain-exclusion masks.
"""))

    # Section 10: Build Lightweight AutomatedFeatureGenerator Class
    cells.append(('markdown', r"""---

## 10. Building the Production-Grade `AutomatedFeatureGenerator`

We now implement `AutomatedFeatureGenerator`—a lightweight, standalone, Scikit-Learn compatible transformer that implements controlled transformation search without external heavy dependencies.

### Key Architectural Safeguards:
1. **Target Immunity:** Explicitly rejects any input containing the target column (`y` or designated target names).
2. **Safe Division:** Implements guarded division with epsilon damping and non-finite value capping.
3. **Strict Column Provenance:** Tracks parent input features, transformation primitive, and generation tier for every synthetic feature.
4. **Budget Enforcement:** Caps total generated features to `max_features` based on an explicit priority hierarchy.
5. **Deterministic Ordering:** Feature names and matrix column orders are guaranteed deterministic across train, validation, and test splits.
"""))

    cells.append(('code', r"""# 10.1 Production-Grade AutomatedFeatureGenerator Implementation

class AutomatedFeatureGenerator(BaseEstimator, TransformerMixin):
    '''
    A robust, scikit-learn compatible Automated Feature Generator.
    
    Synthesizes pairwise products, ratios, powers, and categorical crosses
    under strict search-space and safety constraints.
    '''
    def __init__(
        self,
        numerical_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
        generate_products: bool = True,
        generate_ratios: bool = True,
        generate_powers: bool = True,
        generate_cat_crosses: bool = True,
        max_features: int = 50,
        max_depth: int = 1,
        epsilon: float = 1e-5,
        target_col_names: Optional[List[str]] = None
    ):
        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols
        self.generate_products = generate_products
        self.generate_ratios = generate_ratios
        self.generate_powers = generate_powers
        self.generate_cat_crosses = generate_cat_crosses
        self.max_features = max_features
        self.max_depth = max_depth
        self.epsilon = epsilon
        self.target_col_names = target_col_names or ['is_fraud', 'target', 'label', 'y']
        
        # Fitted attributes (learned exclusively during fit)
        self.fitted_num_cols_: List[str] = []
        self.fitted_cat_cols_: List[str] = []
        self.generated_feature_specs_: List[Dict[str, Any]] = []
        self.feature_names_out_: List[str] = []
        self.num_medians_: Dict[str, float] = {}

    def _validate_inputs(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Input X must be a pandas DataFrame, got {type(X).__name__}")
        
        # Enforce target rejection
        for col in X.columns:
            if col.lower() in [t.lower() for t in self.target_col_names]:
                raise ValueError(f"Target column '{col}' detected in feature matrix! Rejected to prevent data leakage.")

    def fit(self, X: pd.DataFrame, y=None) -> 'AutomatedFeatureGenerator':
        self._validate_inputs(X)
        
        # 1. Resolve column subsets
        if self.numerical_cols is None:
            self.fitted_num_cols_ = list(X.select_dtypes(include=[np.number]).columns)
        else:
            self.fitted_num_cols_ = [c for c in self.numerical_cols if c in X.columns]
            
        if self.categorical_cols is None:
            self.fitted_cat_cols_ = list(X.select_dtypes(include=['object', 'category']).columns)
        else:
            self.fitted_cat_cols_ = [c for c in self.categorical_cols if c in X.columns]
            
        # Record training medians for safe imputations
        self.num_medians_ = {c: float(X[c].median()) for c in self.fitted_num_cols_}
        
        # 2. Plan Candidate Transformations
        candidate_specs: List[Dict[str, Any]] = []
        
        # Primitive A: Squared Powers (x_i^2)
        if self.generate_powers:
            for col in self.fitted_num_cols_:
                feat_name = f"afe_sq__{col}"
                candidate_specs.append({
                    'name': feat_name,
                    'primitive': 'square',
                    'parents': (col,),
                    'depth': 1
                })
                
        # Primitive B: Multiplicative Products (x_i * x_j)
        if self.generate_products:
            num_cols = self.fitted_num_cols_
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    c1, c2 = num_cols[i], num_cols[j]
                    feat_name = f"afe_prod__{c1}__X__{c2}"
                    candidate_specs.append({
                        'name': feat_name,
                        'primitive': 'product',
                        'parents': (c1, c2),
                        'depth': 1
                    })
                    
        # Primitive C: Safe Ratios (x_i / (x_j + eps))
        if self.generate_ratios:
            num_cols = self.fitted_num_cols_
            for i in range(len(num_cols)):
                for j in range(len(num_cols)):
                    if i != j:
                        c1, c2 = num_cols[i], num_cols[j]
                        feat_name = f"afe_ratio__{c1}__DIV__{c2}"
                        candidate_specs.append({
                            'name': feat_name,
                            'primitive': 'ratio',
                            'parents': (c1, c2),
                            'depth': 1
                        })
                        
        # Primitive D: Categorical Crosses (cat_1 x cat_2)
        if self.generate_cat_crosses and len(self.fitted_cat_cols_) >= 2:
            cat_cols = self.fitted_cat_cols_
            for i in range(len(cat_cols)):
                for j in range(i + 1, len(cat_cols)):
                    c1, c2 = cat_cols[i], cat_cols[j]
                    feat_name = f"afe_cross__{c1}__X__{c2}"
                    candidate_specs.append({
                        'name': feat_name,
                        'primitive': 'cat_cross',
                        'parents': (c1, c2),
                        'depth': 1
                    })
                    
        # 3. Apply Budget Constraints (max_features limit)
        self.generated_feature_specs_ = candidate_specs[:self.max_features]
        self.feature_names_out_ = [spec['name'] for spec in self.generated_feature_specs_]
        
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_inputs(X)
        if not self.generated_feature_specs_:
            return pd.DataFrame(index=X.index)
            
        out_dict = {}
        for spec in self.generated_feature_specs_:
            feat_name = spec['name']
            prim = spec['primitive']
            parents = spec['parents']
            
            # Check parent presence
            for p in parents:
                if p not in X.columns:
                    raise KeyError(f"Expected input column '{p}' missing from DataFrame during transform!")
                    
            if prim == 'square':
                p_col = parents[0]
                vals = X[p_col].fillna(self.num_medians_[p_col]).values
                out_dict[feat_name] = (vals ** 2).astype(np.float32)
                
            elif prim == 'product':
                p1, p2 = parents
                v1 = X[p1].fillna(self.num_medians_[p1]).values
                v2 = X[p2].fillna(self.num_medians_[p2]).values
                out_dict[feat_name] = (v1 * v2).astype(np.float32)
                
            elif prim == 'ratio':
                p1, p2 = parents
                v1 = X[p1].fillna(self.num_medians_[p1]).values
                v2 = X[p2].fillna(self.num_medians_[p2]).values
                # Safe division with epsilon and finite capping
                denom = np.where(np.abs(v2) < self.epsilon, np.sign(v2 + 1e-12) * self.epsilon, v2)
                ratio_vals = v1 / denom
                ratio_vals = np.nan_to_num(ratio_vals, nan=0.0, posinf=1e6, neginf=-1e6)
                out_dict[feat_name] = ratio_vals.astype(np.float32)
                
            elif prim == 'cat_cross':
                p1, p2 = parents
                c1 = X[p1].astype(str).values
                c2 = X[p2].astype(str).values
                out_dict[feat_name] = [f"{v1}_x_{v2}" for v1, v2 in zip(c1, c2)]
                
        out_df = pd.DataFrame(out_dict, index=X.index)
        return out_df

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return list(self.feature_names_out_)

    def get_feature_metadata(self) -> pd.DataFrame:
        '''Returns comprehensive feature provenance audit table.'''
        records = []
        for spec in self.generated_feature_specs_:
            records.append({
                'FeatureName': spec['name'],
                'Primitive': spec['primitive'],
                'ParentColumns': ", ".join(spec['parents']),
                'Depth': spec['depth']
            })
        return pd.DataFrame(records)

print("AutomatedFeatureGenerator class defined and ready.")
"""))

    # Comprehensive 10-Point Unit Test Suite
    cells.append(('markdown', r"""### 10.2 Comprehensive 10-Point Unit Test Suite

We now subject `AutomatedFeatureGenerator` to a rigorous 10-test verification battery to prove enterprise readiness:
1. **Test 1: Output Shape Verification** (Ensures rows match input and columns match planned budget).
2. **Test 2: Deterministic Feature Naming** (Validates name formatting consistency).
3. **Test 3: Repeated Transformation Idempotency** (Transforming twice on identical data yields identical results).
4. **Test 4: Missing Column Rejection** (Raises `KeyError` if expected parent column is absent).
5. **Test 5: Division by Zero Guard** (Denominator with zeros does not crash or yield unhandled infinities).
6. **Test 6: Infinite-Value Handling** (Resulting matrix contains strictly finite numbers).
7. **Test 7: Deterministic Output Across Splits** (Fit on Train, transform on Val produces exact column alignment).
8. **Test 8: Train/Test Schema Consistency** (Data types and ordering match across partitions).
9. **Test 9: Strict Target Column Exclusion** (Throws `ValueError` when target column is present in input).
10. **Test 10: Feature-Count Budget Enforcement** (Output never exceeds configured `max_features`).
"""))

    cells.append(('code', r"""# 10.2 Automated Unit Test Verification Battery

def run_afe_unit_tests():
    print("=" * 70)
    print("STARTING 10-POINT UNIT TEST SUITE FOR AutomatedFeatureGenerator")
    print("=" * 70)
    
    # Toy Test Fixtures
    df_toy_train = pd.DataFrame({
        'feat_a': [1.0, 2.0, 0.0, 4.0, 5.0],
        'feat_b': [10.0, 0.0, 5.0, 20.0, 0.0],  # contains zeros for div-by-zero check
        'category_x': ['A', 'B', 'A', 'C', 'B'],
        'category_y': ['X', 'Y', 'X', 'X', 'Y']
    })
    
    df_toy_val = pd.DataFrame({
        'feat_a': [3.0, 0.0],
        'feat_b': [0.0, 15.0],
        'category_x': ['A', 'D'],
        'category_y': ['Y', 'X']
    })
    
    # Test 1: Output Shape Verification
    afe = AutomatedFeatureGenerator(max_features=6)
    res_tr = afe.fit_transform(df_toy_train)
    assert res_tr.shape[0] == 5, f"Test 1 Failed: Expected 5 rows, got {res_tr.shape[0]}"
    assert res_tr.shape[1] == 6, f"Test 1 Failed: Expected 6 columns, got {res_tr.shape[1]}"
    print("  [PASS] Test 01: Output Shape Verification")
    
    # Test 2: Deterministic Feature Naming
    names = afe.get_feature_names_out()
    assert all(isinstance(n, str) and n.startswith('afe_') for n in names), "Test 2 Failed: Invalid names"
    print("  [PASS] Test 02: Deterministic Feature Naming")
    
    # Test 3: Repeated Transformation Idempotency
    res_tr_second = afe.transform(df_toy_train)
    pd.testing.assert_frame_equal(res_tr, res_tr_second)
    print("  [PASS] Test 03: Repeated Transformation Idempotency")
    
    # Test 4: Missing Column Rejection
    broken_df = df_toy_train.drop(columns=['feat_a'])
    try:
        afe.transform(broken_df)
        assert False, "Test 4 Failed: KeyError not raised on missing column"
    except KeyError:
        print("  [PASS] Test 04: Missing Column Rejection")
        
    # Test 5: Division by Zero Guard
    afe_ratio = AutomatedFeatureGenerator(
        generate_products=False, generate_powers=False, generate_cat_crosses=False, generate_ratios=True
    )
    res_ratio = afe_ratio.fit_transform(df_toy_train)
    assert not res_ratio.isna().any().any(), "Test 5 Failed: NaN detected in ratio"
    print("  [PASS] Test 05: Division by Zero Guard")
    
    # Test 6: Infinite-Value Handling
    assert not np.isinf(res_ratio.values).any(), "Test 6 Failed: Infinite values detected in output"
    print("  [PASS] Test 06: Infinite-Value Handling")
    
    # Test 7: Deterministic Output Across Splits
    res_val = afe.transform(df_toy_val)
    assert list(res_tr.columns) == list(res_val.columns), "Test 7 Failed: Column mismatch across splits"
    print("  [PASS] Test 07: Deterministic Output Across Splits")
    
    # Test 8: Train/Test Schema Consistency
    for col in res_tr.columns:
        assert res_tr[col].dtype == res_val[col].dtype, f"Test 8 Failed: Dtype mismatch on {col}"
    print("  [PASS] Test 08: Train/Test Schema Consistency")
    
    # Test 9: Strict Target Column Exclusion
    df_leaky = df_toy_train.copy()
    df_leaky['is_fraud'] = [0, 1, 0, 0, 1]
    try:
        afe.fit(df_leaky)
        assert False, "Test 9 Failed: Target column was not rejected!"
    except ValueError:
        print("  [PASS] Test 09: Strict Target Column Exclusion")
        
    # Test 10: Feature-Count Budget Enforcement
    afe_budget = AutomatedFeatureGenerator(max_features=3)
    res_budget = afe_budget.fit_transform(df_toy_train)
    assert res_budget.shape[1] == 3, f"Test 10 Failed: Expected 3 features, got {res_budget.shape[1]}"
    print("  [PASS] Test 10: Feature-Count Budget Enforcement")
    
    print("=" * 70)
    print("ALL 10 UNIT TESTS PASSED PERFECTLY!")
    print("=" * 70)

run_afe_unit_tests()
"""))

    # Demonstration on df_train
    cells.append(('code', r"""# Fit AutomatedFeatureGenerator on df_train Transaction Fact Table
afe_generator = AutomatedFeatureGenerator(
    numerical_cols=['transaction_amount', 'customer_risk_score', 'account_tenure_days', 'historical_average_amount'],
    categorical_cols=['merchant_category', 'payment_method'],
    max_features=16,
    epsilon=1e-4
)

afe_generator.fit(df_train.drop(columns=['is_fraud']))
df_afe_train_sample = afe_generator.transform(df_train.drop(columns=['is_fraud']).head(5))
meta_df = afe_generator.get_feature_metadata()

print(f"Generated {len(meta_df)} features automatically. Provenance metadata:")
display(meta_df)
"""))

    return cells
