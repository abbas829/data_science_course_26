"""
part03_classic_unsupervised_encodings.py - Part 3: One-Hot, Ordinal, Binary, Frequency & Rank Encodings
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 10: One-Hot Encoding
    cells.append(('markdown', """### 9. One-Hot Encoding: Foundations, Mathematical Mechanics & Production Constraints

#### Concept
One-Hot Encoding (also known as dummy encoding or indicator encoding) transforms a nominal categorical feature with $K$ unique categories into $K$ orthogonal binary indicator variables.

#### Mathematical Intuition
For a categorical variable $X$ with distinct categories $\\mathcal{C} = \\{c_1, c_2, \\dots, c_K\\}$, the $j$-th one-hot column for observation $i$ is:
$$\\mathbf{e}_j(x_i) = \\begin{cases} 1 & \\text{if } x_i = c_j \\\\ 0 & \\text{if } x_i \\neq c_j \\end{cases}$$

In matrix notation, a vector of $N$ categorical observations is mapped to an indicator design matrix:
$$\\mathbf{X}_{\\text{OHE}} \\in \\{0, 1\\}^{N \\times K}, \\quad \\sum_{j=1}^K [\\mathbf{X}_{\\text{OHE}}]_{i,j} = 1 \\quad \\forall i$$

#### The Dummy Variable Trap vs. Regularization
- In unregularized Ordinary Least Squares (OLS) or standard linear regression with an intercept $\\beta_0$, the columns of $\\mathbf{X}_{\\text{OHE}}$ sum exactly to $\\mathbf{1}$, causing **perfect multicollinearity**:
  $$\\sum_{j=1}^K \\mathbf{e}_j - \\mathbf{1} = \\mathbf{0}$$
  To prevent non-invertibility of $\\mathbf{X}^T \\mathbf{X}$, we must drop one reference category (`drop='first'`), resulting in $K-1$ columns.
- However, in regularized models (Lasso, Ridge, Logistic Regression with $C$) and tree-based models (Random Forest, Gradient Boosting), **we should NOT drop a category (`drop=None`)**:
  - Regularization handles multicollinearity smoothly.
  - Dropping a category asymmetricizes the penalization: the dropped baseline category is forced to zero, so other categories are penalized relative to an arbitrary baseline.
  - In tree-based models, dropping a category forces the tree to make an unnatural split (requiring all remaining $K-1$ features to be 0 to identify the dropped category).

#### Production Requirement: `handle_unknown='ignore'`
In production inference, if an unseen category arrives:
- With `handle_unknown='error'`: The pipeline throws a fatal exception and crashes the application.
- With `handle_unknown='ignore'`: The encoder safely assigns zeros across all $K$ indicator columns, preserving the pipeline execution without crashing."""))

    # Cell 12: Manual Toy OHE and Sklearn OHE
    cells.append(('code', """# Cell 7: Manual Toy OHE vs Scikit-Learn OneHotEncoder with Production Configurations
# Step 1: Toy Example demonstrating indicator mapping and unknown category handling
toy_train = pd.DataFrame({'device': ['Android', 'iOS', 'Android', 'Web']})
toy_test  = pd.DataFrame({'device': ['iOS', 'Web', 'Android', 'SmartTV']}) # 'SmartTV' is unseen!

print("--- Step 1: Small Toy Demonstration ---")
# Fit production-ready OneHotEncoder
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
toy_train_ohe = ohe.fit_transform(toy_train)
toy_test_ohe  = ohe.transform(toy_test)

df_toy_train_enc = pd.DataFrame(toy_train_ohe, columns=ohe.get_feature_names_out(['device']))
df_toy_test_enc  = pd.DataFrame(toy_test_ohe, columns=ohe.get_feature_names_out(['device']))

print("Learned Categories:", ohe.categories_[0])
print("\\nTrain Encoded:\\n", df_toy_train_enc)
print("\\nTest Encoded (Notice row 3 'SmartTV' safely outputs all zeros):\\n", df_toy_test_enc)

# Step 2: Full Dataset OneHotEncoder with min_frequency
print("\\n--- Step 2: One-Hot Encoding on Enterprise Dataset ---")
ohe_prod = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore',
    min_frequency=0.02, # Automatically groups categories with <2% frequency!
    drop=None
)

low_card_cols = ['gender', 'marital_status', 'device_type', 'has_dependents']
ohe_prod.fit(X_train_raw[low_card_cols])
low_card_features = ohe_prod.get_feature_names_out(low_card_cols)

print(f"Original 4 Low-Cardinality Columns expanded to {len(low_card_features)} One-Hot Columns:")
for feat in low_card_features:
    print(f"  * {feat}")
"""))

    # Section 11: Ordinal Encoding
    cells.append(('markdown', """### 10. Ordinal Encoding: When Order Exists vs. The Nominal Integer Trap

#### Concept
Ordinal encoding maps discrete categories to integers:
$$c_k \\mapsto k, \\quad k \\in \\{0, 1, \\dots, K-1\\}$$

#### When Ordinal Encoding is Mathematically Appropriate
Ordinal encoding is appropriate **strictly when a monotonic ordering exists in nature or domain logic**:
- `education`: $\\text{High\\_School} (0) < \\text{Associate} (1) < \\text{Bachelor} (2) < \\text{Master} (3) < \\text{Doctorate} (4)$
- `income_group`: $\\text{Low} (0) < \\text{Lower\\_Middle} (1) < \\text{Middle} (2) < \\text{Upper\\_Middle} (3) < \\text{High} (4) < \\text{Ultra\\_High} (5)$
- `risk_band`: $\\text{A\\_Low} (0) < \\text{B\\_Moderate} (1) < \\text{C\\_Medium} (2) < \\text{D\\_High} (3) < \\text{E\\_Subprime} (4)$

#### The Nominal Integer Trap (A Major Data Science Pitfall)
Assigning arbitrary integers to nominal categories is dangerous:
$$\\text{Apple} = 0, \\quad \\text{BMW} = 1, \\quad \\text{Toyota} = 2$$
This introduces false mathematical relationships that corrupt models:
- A linear model assumes:
  $$\\beta \\cdot \\text{Toyota} = 2 \\times (\\beta \\cdot \\text{BMW})$$
  $$\\text{Toyota} - \\text{BMW} = \\text{BMW} - \\text{Apple} = 1$$
- A decision tree splitting at $\\text{Category} \\le 1.5$ groups Apple and BMW together while isolating Toyota, which is completely nonsensical.

#### Production Configuration: Handling Unseen Categories
Scikit-Learn's `OrdinalEncoder` supports:
```python
handle_unknown = 'use_encoded_value'
unknown_value = -1
```
This maps unseen categories to a sentinel value (e.g. $-1$) instead of crashing."""))

    # Cell 13: Ordinal Encoding Code
    cells.append(('code', """# Cell 8: Proper Explicit Ordinal Encoding vs The Arbitrary Label Encoding Trap
# 1. Define explicit domain hierarchies
education_order = ['High_School', 'Associate', 'Bachelor', 'Master', 'Doctorate']
income_order    = ['Low', 'Lower_Middle', 'Middle', 'Upper_Middle', 'High', 'Ultra_High']
risk_band_order = ['A_Low', 'B_Moderate', 'C_Medium', 'D_High', 'E_Subprime']

ordinal_enc = OrdinalEncoder(
    categories=[education_order, income_order, risk_band_order],
    handle_unknown='use_encoded_value',
    unknown_value=-1
)

ord_cols = ['education', 'income_group', 'risk_band']
train_ord_features = ordinal_enc.fit_transform(X_train_raw[ord_cols])
df_train_ord = pd.DataFrame(train_ord_features, columns=[f"{c}_ordinal" for c in ord_cols])

# Test unseen category resilience
toy_unseen_test = pd.DataFrame({
    'education': ['Master', 'PostDoc_Alien'], # 'PostDoc_Alien' is unseen!
    'income_group': ['Low', 'Billionaire'],    # 'Billionaire' is unseen!
    'risk_band': ['A_Low', 'F_Toxic']         # 'F_Toxic' is unseen!
})
test_ord_transformed = ordinal_enc.transform(toy_unseen_test)
df_test_ord = pd.DataFrame(test_ord_transformed, columns=[f"{c}_ordinal" for c in ord_cols])

print("Demonstration of Safe Ordinal Encoding:")
print("Learned Hierarchies:")
for col, cats in zip(ord_cols, ordinal_enc.categories_):
    print(f"  * {col:15s}: {' < '.join(cats)}")

print("\\nEncoded Test Sample with Unseen Categories (mapped to -1):")
df_test_ord
"""))

    # Section 12: Binary Encoding of Binary Features
    cells.append(('markdown', """### 11. Binary Categorical Variables: Pure 0/1 Representation

#### Concept
A binary categorical variable has exactly two states (e.g. `has_dependents`: Yes/No).
One-hot encoding a binary feature generates two columns: `has_dependents_No` and `has_dependents_Yes`.
Because $\\text{No} = 1 - \\text{Yes}$, the second column contains $0\\%$ new information and wastes memory, compute, and parameter space.

#### Mathematical Mapping
$$x_i^{\\text{binary}} = \\begin{cases} 1 & \\text{if } x_i = \\text{"Yes"} \\\\ 0 & \\text{if } x_i = \\text{"No"} \\end{cases}$$"""))

    # Cell 14: Binary Feature Mapping Code
    cells.append(('code', """# Cell 9: Efficient 0/1 Binary Feature Mapping
def encode_binary_feature(series: pd.Series, positive_val: str = 'Yes', fill_missing: int = 0) -> pd.Series:
    \"\"\"Vectorized binary encoder returning clean 0/1 integer series.\"\"\"
    return series.apply(lambda x: 1 if x == positive_val else (0 if pd.notna(x) else fill_missing)).astype(np.int8)

binary_series = encode_binary_feature(X_train_raw['has_dependents'], positive_val='Yes')
print(f"Binary Feature Transformation for 'has_dependents':")
print(f"  * Value Counts:\\n{binary_series.value_counts(normalize=True)}")
print(f"  * Memory per million rows: ~1 MB (vs ~16 MB for two float64 one-hot columns)")
"""))

    # Section 13: Frequency & Count Encoding
    cells.append(('markdown', """### 12. Frequency and Count Encoding: Capturing Empirical Popularity

#### Concept
Frequency Encoding replaces each categorical label with its normalized empirical frequency in the training dataset.
Count Encoding replaces the label with its raw frequency count.

#### Mathematical Formulas
For training dataset of size $N_{\\text{train}}$:
1. **Count Encoding**:
   $$CE(c) = \\sum_{i=1}^{N_{\\text{train}}} \\mathbb{I}(x_i = c)$$
2. **Frequency Encoding**:
   $$FE(c) = \\frac{CE(c)}{N_{\\text{train}}} = \\frac{1}{N_{\\text{train}}} \\sum_{i=1}^{N_{\\text{train}}} \\mathbb{I}(x_i = c)$$

#### Why Frequency Encoding Matters
- **Compresses Extreme Cardinality**: Whether a variable has 10 categories or 100,000 categories, Frequency Encoding projects it into a single continuous 1D numeric feature!
- **Preserves Popularity Signal**: In fraud detection, credit risk, and e-commerce, common categories (e.g. major metro city, top merchant) behave fundamentally differently from obscure, long-tail categories.
- **Tree Friendly**: Decision trees can split easily on frequency, separating mainstream customer segments from boutique/niche segments.

#### Critical Limitations
1. **Collisions**: Two completely different categories with similar frequencies receive identical encoded values:
   $$FE(\\text{"Doctor"}) \\approx FE(\\text{"Delivery\\_Driver"}) \\implies \\text{Encoded Value Identical!}$$
   The model loses the ability to distinguish their distinct identities if only frequency is used.
2. **Temporal Drift**: Category popularity shifts over time (e.g. a seasonal product category or emerging city), causing feature drift between training and production inference."""))

    # Cell 15: Frequency & Count Encoding Code
    cells.append(('code', """# Cell 10: Vectorized Frequency & Count Encoding Transformer
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols: list = None, normalize: bool = True, fill_unseen: float = 0.0):
        self.cols = cols
        self.normalize = normalize
        self.fill_unseen = fill_unseen
        self.mappings_ = {}
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cols_to_fit = self.cols if self.cols is not None else X_df.columns
        n_samples = len(X_df)
        
        for col in cols_to_fit:
            counts = X_df[col].value_counts(dropna=True)
            if self.normalize:
                self.mappings_[col] = (counts / n_samples).to_dict()
            else:
                self.mappings_[col] = counts.to_dict()
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = pd.DataFrame(index=X_df.index)
        
        for col in self.mappings_:
            mapping = self.mappings_[col]
            col_suffix = 'freq' if self.normalize else 'count'
            X_out[f"{col}_{col_suffix}"] = X_df[col].map(mapping).fillna(self.fill_unseen).astype(np.float32)
            
        return X_out

# Execute on high-cardinality features
high_card_subset = ['city', 'merchant_category', 'relationship_manager']
freq_encoder = FrequencyEncoder(cols=high_card_subset, normalize=True)
freq_encoder.fit(X_train_raw)

train_freq_encoded = freq_encoder.transform(X_train_raw)
test_freq_encoded  = freq_encoder.transform(X_test_raw)

print("Frequency Encoded High-Cardinality Variables (Sample):")
train_freq_encoded.head()
"""))

    # Section 14: Category Rank & Popularity Features
    cells.append(('markdown', """### 13. Category Rank & Popularity Features

#### Concept
While Frequency Encoding provides an absolute density score ($0.021$), **Popularity Rank** and **Percentile Buckets** provide scale-invariant ranking features.
This distinguishes **Category Identity** (what the entity is) from **Category Dominance** (where it sits in the market distribution).

#### Engineered Features:
1. **Popularity Rank**:
   $$\\text{Rank}(c) \\in \\{1, 2, \\dots, K\\}, \\quad \\text{where } 1 = \\text{most common category}$$
2. **Category Percentile**:
   $$\\text{Pct}(c) = \\frac{\\text{Rank}(c)}{K} \\in (0, 1]$$
3. **Popularity Tier Bucket**:
   $$\\text{Tier}(c) = \\begin{cases} \\text{"Tier\\_1\\_Dominant"} & \\text{if } FE(c) > 0.05 \\\\ \\text{"Tier\\_2\\_Mainstream"} & \\text{if } 0.01 \\le FE(c) \\le 0.05 \\\\ \\text{"Tier\\_3\\_Niche"} & \\text{if } FE(c) < 0.01 \\end{cases}$$"""))

    # Cell 16: Category Rank Code
    cells.append(('code', """# Cell 11: Engineering Category Popularity Ranks & Tiers
def create_popularity_features(train_series: pd.Series, test_series: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Compute rank on training series strictly
    counts = train_series.value_counts(dropna=True)
    rank_map = {cat: rank + 1 for rank, cat in enumerate(counts.index)}
    total_cats = len(counts)
    
    def transform_series(s):
        rank_col = s.map(rank_map).fillna(total_cats + 1).astype(int)
        pct_col  = rank_col / total_cats
        tier_col = pd.cut(
            pct_col, 
            bins=[-0.1, 0.10, 0.40, 2.0], 
            labels=['Dominant_Top10Pct', 'MidTier_Top40Pct', 'LongTail_Niche']
        ).astype(str)
        return pd.DataFrame({
            f"{s.name}_popularity_rank": rank_col,
            f"{s.name}_popularity_pct": pct_col,
            f"{s.name}_tier": tier_col
        })
        
    return transform_series(train_series), transform_series(test_series)

train_pop, test_pop = create_popularity_features(X_train_raw['city'], X_test_raw['city'])
print("Engineered Popularity Features for 'city':")
train_pop.head()
"""))

    return cells
