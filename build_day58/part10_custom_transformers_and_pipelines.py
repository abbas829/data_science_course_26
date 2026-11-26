"""
part10_custom_transformers_and_pipelines.py
PART 12 & PART 13 — Custom Transformer Engineering and Complete Preprocessing Pipelines
Production Scikit-Learn Estimators with Unit Tests, Composable ColumnTransformers, and 3 End-to-End Pipelines
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Custom Transformer Engineering Principles
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 12 & PART 13 — Custom Transformer Engineering & Complete Preprocessing Pipelines

---

## 1. Principles of Production Custom Transformers

In enterprise machine learning, ad-hoc Pandas lambda expressions and loose functions cannot be safely deployed to production inference endpoints. They introduce schema drift, missing column errors, and unversioned training-serving skew.

To guarantee reproducibility and zero-leakage serialization, custom transformations must be encapsulated as **Scikit-learn compliant estimators**:
1. Inherit from `BaseEstimator` and `TransformerMixin`.
2. Do not use `*args` or `**kwargs` in `__init__`; declare all hyperparameters explicitly as named keyword arguments to ensure compatibility with `sklearn.base.clone()`.
3. In `fit()`, learn all statistics **strictly from the training partition**, store learned state in attributes ending with a trailing underscore (e.g., `self.mean_`, `self.mapping_`), and return `self`.
4. In `transform()`, apply learned mappings deterministically, validate input shapes and dtypes, and preserve row ordering.
5. Implement `get_feature_names_out()` to allow downstream inspection in `ColumnTransformer`.

### Stateless vs. Stateful Transformers:
- **Stateless Transformers:** Apply fixed mathematical rules with no learned statistics (e.g., `SafeRatioTransformer`, $\log(x + 1)$, $\sin(2\pi t / 24)$). `fit()` merely validates schema.
- **Stateful Transformers:** Learn parameters from data during fitting (e.g., `FrequencyEncoder`, `StandardScaler`, `PowerTransformer`, `OutOfFoldTargetEncoder`). Re-computing parameters during `transform()` is catastrophic leakage.

---

## 2. Construction of Production Transformers: `SafeRatioTransformer` and `DomainRiskTransformer`

We implement two production-grade custom transformers with complete type annotations, docstrings, epsilon guards against division by zero, and unit test suites.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Custom Transformers: SafeRatioTransformer & DomainRiskTransformer
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# REUSABLE PRODUCTION TRANSFORMER: SafeRatioTransformer
# =============================================================================

class SafeRatioTransformer(BaseEstimator, TransformerMixin):
    """
    Computes robust numerical ratios between numerator and denominator columns,
    protecting against division-by-zero, negative denominators, and infinite values.
    
    Formula: ratio = numerator / max(denominator + epsilon, min_denominator)
    
    Parameters
    ----------
    num_col : str
        Column name of numerator.
    denom_col : str
        Column name of denominator.
    out_col : str
        Name of resulting output ratio feature.
    epsilon : float, default=1e-5
        Small positive constant added to denominator to prevent division by zero.
    clip_upper : Optional[float], default=1000.0
        Upper bound to clip extreme ratio values and prevent runaway outliers.
    """
    def __init__(
        self,
        num_col: str,
        denom_col: str,
        out_col: str,
        epsilon: float = 1e-5,
        clip_upper: Optional[float] = 1000.0
    ):
        self.num_col = num_col
        self.denom_col = denom_col
        self.out_col = out_col
        self.epsilon = epsilon
        self.clip_upper = clip_upper

    def fit(self, X: Any, y: Optional[Any] = None) -> 'SafeRatioTransformer':
        # Stateless transformer: validate input presence
        if isinstance(X, pd.DataFrame):
            if self.num_col not in X.columns or self.denom_col not in X.columns:
                raise ValueError(f"Required columns {self.num_col}, {self.denom_col} not found in input DataFrame.")
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        num = pd.to_numeric(X[self.num_col], errors='coerce').fillna(0.0)
        denom = pd.to_numeric(X[self.denom_col], errors='coerce').fillna(0.0)
        
        # Guard against zero or negative denominators
        safe_denom = np.maximum(denom + self.epsilon, self.epsilon)
        ratio = num / safe_denom
        
        if self.clip_upper is not None:
            ratio = np.clip(ratio, 0.0, self.clip_upper)
            
        out_df = pd.DataFrame({self.out_col: ratio}, index=X.index)
        return out_df

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        return np.array([self.out_col])


# =============================================================================
# REUSABLE PRODUCTION TRANSFORMER: DomainRiskTransformer
# =============================================================================

class DomainRiskTransformer(BaseEstimator, TransformerMixin):
    """
    Learns training-set baseline statistics to construct domain-specific
    composite financial risk indices without lookahead bias.
    
    Parameters
    ----------
    amount_col : str, default='transaction_amount'
    income_col : str, default='annual_income'
    tenure_col : str, default='account_tenure_days'
    risk_col : str, default='risk_score'
    """
    def __init__(
        self,
        amount_col: str = 'transaction_amount',
        income_col: str = 'annual_income',
        tenure_col: str = 'account_tenure_days',
        risk_col: str = 'risk_score'
    ):
        self.amount_col = amount_col
        self.income_col = income_col
        self.tenure_col = tenure_col
        self.risk_col = risk_col

    def fit(self, X: pd.DataFrame, y: Optional[Any] = None) -> 'DomainRiskTransformer':
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        # Learn median baseline values strictly on training data
        self.median_amount_ = float(X[self.amount_col].median())
        self.median_income_ = float(X[self.income_col].median())
        self.median_tenure_ = float(X[self.tenure_col].median())
        self.median_risk_ = float(X[self.risk_col].dropna().median())
        
        self.feature_names_out_ = [
            'composite_depletion_index',
            'tenure_risk_multiplier',
            'normalized_bureau_risk'
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        out = pd.DataFrame(index=X.index)
        
        amt = X[self.amount_col].fillna(self.median_amount_).values
        inc = X[self.income_col].fillna(self.median_income_).values
        tenure = X[self.tenure_col].fillna(self.median_tenure_).values
        risk = X[self.risk_col].fillna(self.median_risk_).values
        
        # 1. Composite Depletion Index
        daily_inc = (inc / 365.0) + 1.0
        out['composite_depletion_index'] = np.clip(amt / daily_inc, 0.0, 50.0)
        
        # 2. Tenure Risk Multiplier (Newer accounts have higher exposure)
        tenure_factor = 1.0 / (np.log1p(tenure) + 1.0)
        out['tenure_risk_multiplier'] = (amt / (self.median_amount_ + 1.0)) * tenure_factor
        
        # 3. Normalized Bureau Risk Deviation
        out['normalized_bureau_risk'] = (risk - self.median_risk_) / 25.0
        
        return out

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        return np.array(self.feature_names_out_)


# --- UNIT TESTS FOR CUSTOM TRANSFORMERS ---
def test_custom_transformers():
    df_test = pd.DataFrame({
        'transaction_amount': [100.0, 5000.0, 0.0, 200.0],
        'annual_income': [50000.0, 25000.0, 100000.0, 0.0], # 4th row has 0 income
        'account_tenure_days': [300, 15, 800, 50],
        'risk_score': [45.0, 85.0, np.nan, 50.0]
    })
    
    # Test SafeRatioTransformer
    ratio_tf = SafeRatioTransformer('transaction_amount', 'annual_income', 'amt_inc_ratio')
    ratio_res = ratio_tf.fit_transform(df_test)
    assert not np.isinf(ratio_res['amt_inc_ratio']).any(), "Infinite values must be guarded by epsilon."
    assert not ratio_res['amt_inc_ratio'].isna().any(), "No NaNs should be produced."
    
    # Test DomainRiskTransformer
    domain_tf = DomainRiskTransformer()
    domain_tf.fit(df_test)
    domain_res = domain_tf.transform(df_test)
    assert domain_res.shape[1] == 3, "Expected 3 composite risk features."
    assert len(domain_tf.get_feature_names_out()) == 3, "get_feature_names_out must return 3 names."
    print("All Custom Transformer Unit Tests PASSED successfully!")

test_custom_transformers()
'''))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Building Three Reusable Preprocessing Pipelines
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# BUILDING THREE COMPLETE PREPROCESSING & MODELING PIPELINES
# =============================================================================

# Specify column groups
num_features = ['customer_age', 'annual_income', 'transaction_amount', 'account_tenure_days', 'historical_transaction_count']
cat_low_features = ['merchant_category', 'payment_method', 'region', 'customer_segment']
cat_high_features = ['merchant_id']
text_feature = 'customer_description'

# -----------------------------------------------------------------------------
# PIPELINE 1: Robust Numerical & Low-Cardinality Categorical Preprocessor
# -----------------------------------------------------------------------------
num_transformer_p1 = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('power', PowerTransformer(method='yeo-johnson')),
    ('scaler', StandardScaler())
])

cat_transformer_p1 = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, min_frequency=0.01))
])

preprocessor_p1 = ColumnTransformer(
    transformers=[
        ('num', num_transformer_p1, num_features),
        ('cat', cat_transformer_p1, cat_low_features)
    ],
    remainder='drop'
)

pipeline_1 = Pipeline([
    ('preprocessor', preprocessor_p1),
    ('classifier', LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE))
])

# -----------------------------------------------------------------------------
# PIPELINE 2: Multi-Modal Pipeline (Numerical + Categorical + TF-IDF Text + SVD)
# -----------------------------------------------------------------------------
text_transformer_p2 = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.85, max_features=100)),
    ('svd', TruncatedSVD(n_components=12, random_state=RANDOM_STATE))
])

preprocessor_p2 = ColumnTransformer(
    transformers=[
        ('num', num_transformer_p1, num_features),
        ('cat', cat_transformer_p1, cat_low_features),
        ('text', text_transformer_p2, text_feature)
    ],
    remainder='drop'
)

pipeline_2 = Pipeline([
    ('preprocessor', preprocessor_p2),
    ('classifier', HistGradientBoostingClassifier(max_iter=120, random_state=RANDOM_STATE))
])

# -----------------------------------------------------------------------------
# PIPELINE 3: Feature Selection Pipeline (Preprocessor + SelectKBest + Classifier)
# -----------------------------------------------------------------------------
pipeline_3 = Pipeline([
    ('preprocessor', preprocessor_p2),
    ('selection', SelectKBest(score_func=f_classif, k=25)),
    ('classifier', LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE))
])

print("=" * 80)
print("THREE COMPOSABLE PRODUCTION PIPELINES ASSEMBLED")
print("=" * 80)
print("Pipeline 1: Numerical (Yeo-Johnson + Scaler) + Low-Cardinality OHE + LogisticRegression")
print("Pipeline 2: Multi-Modal (Num + OHE Cat + Text TF-IDF SVD) + HistGradientBoosting")
print("Pipeline 3: Full Multi-Modal Preprocessing + SelectKBest(k=25) + Regularized Classifier")
'''))

    return cells
