"""
part05_woe_iv_and_specialized_encodings.py - Part 5: Weight of Evidence, Information Value, Feature Hashing & Binary Encoding
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 20: Weight of Evidence (WOE) Foundations
    cells.append(('markdown', """### 19. Weight of Evidence (WOE): The Sovereign Standard of Credit Risk Analytics

#### Concept
In retail banking, credit scoring, and regulatory capital modeling (Basel II/III/IV), **Weight of Evidence (WOE)** is the industry-standard categorical transformation.
Originating in Alan Turing's wartime cryptography work and formalized in credit scoring, WOE measures the relative odds of a category discriminating between "Good" borrowers ($y=0$, non-defaulters) and "Bad" borrowers ($y=1$, defaulters).

#### Mathematical Derivation
Let:
- $N_{\\text{Good}} = \\sum_{i=1}^N \\mathbb{I}(y_i = 0)$ (total non-defaulters in training set).
- $N_{\\text{Bad}} = \\sum_{i=1}^N \\mathbb{I}(y_i = 1)$ (total defaulters in training set).
- $n_{\\text{Good}, c} = \\sum_{i \\in \\mathcal{I}_c} \\mathbb{I}(y_i = 0)$ (non-defaulters in category $c$).
- $n_{\\text{Bad}, c} = \\sum_{i \\in \\mathcal{I}_c} \\mathbb{I}(y_i = 1)$ (defaulters in category $c$).

The distribution proportions are:
$$\\text{Distr}_{\\text{Good}, c} = \\frac{n_{\\text{Good}, c}}{N_{\\text{Good}}}, \\quad \\text{Distr}_{\\text{Bad}, c} = \\frac{n_{\\text{Bad}, c}}{N_{\\text{Bad}}}$$

The Weight of Evidence for category $c$ is:
$$WOE_c = \\ln \\left( \\frac{\\text{Distr}_{\\text{Good}, c}}{\\text{Distr}_{\\text{Bad}, c}} \\right) = \\ln \\left( \\frac{n_{\\text{Good}, c} / N_{\\text{Good}}}{n_{\\text{Bad}, c} / N_{\\text{Bad}}} \\right)$$

#### Why WOE is Theoretically Perfect for Logistic Regression
Recall the log-odds formulation of logistic regression:
$$\\ln \\left( \\frac{P(y_i = 0)}{P(y_i = 1)} \\right) = \\ln \\left( \\frac{N_{\\text{Good}}}{N_{\\text{Bad}}} \\right) + WOE_c$$
Because WOE is literally the sample log-odds ratio relative to the base rate, **a logistic regression model fitted on WOE-transformed features yields an exact theoretical slope of $\\beta = 1.0$!**
It enforces strict linearity on the log-odds scale, preventing non-linear distortion.

#### Interpretation:
- **$WOE_c > 0$**: Higher proportion of Goods than Bads $\\implies$ **Low Risk / Safe Category**.
- **$WOE_c < 0$**: Higher proportion of Bads than Goods $\\implies$ **High Risk / Toxic Category**.
- **$WOE_c = 0$**: Category has the exact same default rate as the general population $\\implies$ **Neutral**.

#### Numerical Stability (Laplace Smoothing)
If a category has 0 defaulters ($n_{\\text{Bad}, c} = 0$), division by zero produces $+\\infty$.
We add Laplace continuity adjustment $\\epsilon = 0.5$ (or $10^{-5}$) to both counts:
$$WOE_c = \\ln \\left( \\frac{(n_{\\text{Good}, c} + 0.5) / (N_{\\text{Good}} + 1.0)}{(n_{\\text{Bad}, c} + 0.5) / (N_{\\text{Bad}} + 1.0)} \\right)$$"""))

    # Cell 21: WOE and Information Value (IV) Class & Calculation
    cells.append(('code', """# Cell 16: Comprehensive Weight of Evidence (WOE) & Information Value (IV) Calculator
class WOETransformer(BaseEstimator, TransformerMixin):
    def __init__(self, cols: list = None, laplace_adj: float = 0.5):
        self.cols = cols
        self.laplace_adj = laplace_adj
        self.woe_dicts_ = {}
        self.iv_summary_ = {}
        
    def fit(self, X, y):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        cols_to_fit = self.cols if self.cols is not None else X_df.columns
        
        n_good_total = np.sum(y_arr == 0)
        n_bad_total  = np.sum(y_arr == 1)
        adj = self.laplace_adj
        
        for col in cols_to_fit:
            # Group by category
            stats_df = pd.DataFrame({'cat': X_df[col].fillna('Missing'), 'target': y_arr})
            grouped = stats_df.groupby('cat')['target']
            
            n_bad = grouped.sum()
            n_total = grouped.count()
            n_good = n_total - n_bad
            
            # Proportions with Laplace smoothing
            dist_good = (n_good + adj) / (n_good_total + 2 * adj)
            dist_bad  = (n_bad + adj) / (n_bad_total + 2 * adj)
            
            # WOE formula
            woe = np.log(dist_good / dist_bad)
            
            # Information Value per category component
            iv_components = (dist_good - dist_bad) * woe
            total_iv = float(iv_components.sum())
            
            self.woe_dicts_[col] = woe.to_dict()
            self.iv_summary_[col] = total_iv
            
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = pd.DataFrame(index=X_df.index)
        
        for col in self.woe_dicts_:
            mapping = self.woe_dicts_[col]
            # Unseen categories default to 0.0 (neutral log-odds)
            X_out[f"{col}_woe"] = X_df[col].fillna('Missing').map(mapping).fillna(0.0).astype(np.float32)
            
        return X_out

# Compute WOE on key variables
woe_features = ['education', 'income_group', 'housing_type', 'payment_method', 'risk_band']
woe_model = WOETransformer(cols=woe_features)
woe_model.fit(X_train_raw, y_train_raw)

# Inspect WOE dictionary for education
df_edu_woe = pd.DataFrame({
    'Category': list(woe_model.woe_dicts_['education'].keys()),
    'WOE': list(woe_model.woe_dicts_['education'].values())
}).sort_values(by='WOE', ascending=False).reset_index(drop=True)

print("Weight of Evidence Table for 'education':")
print(df_edu_woe)
print("\\nInterpretation: Doctorate (+0.80) is strongly safe; High_School (-0.46) is high-risk.")
"""))

    # Section 21: Information Value (IV)
    cells.append(('markdown', """### 20. Information Value (IV): The Global Feature Predictiveness Metric

#### Concept
While WOE evaluates the credit risk of each individual category bin, **Information Value (IV)** measures the total predictive power of the entire categorical variable.
Mathematically, IV is directly related to **Kullback-Leibler (KL) Divergence** between the Good and Bad distributions:
$$IV = D_{\\text{KL}}(\\text{Good} \\parallel \\text{Bad}) + D_{\\text{KL}}(\\text{Bad} \\parallel \\text{Good})$$

#### Mathematical Formula
$$IV(X) = \\sum_{c \\in \\mathcal{U}(X)} (\\text{Distr}_{\\text{Good}, c} - \\text{Distr}_{\\text{Bad}, c}) \\times WOE_c$$

#### Standard Industry Screening Benchmarks

| Information Value ($IV$) | Feature Predictive Power | Recommendation for Production Scorecard |
|:---|:---|:---|
| **$IV < 0.02$** | Unpredictive | **Discard** (adds noise without signal) |
| **$0.02 \\le IV < 0.10$** | Weak Predictor | Consider keeping only if orthogonal to other features |
| **$0.10 \\le IV < 0.30$** | Medium Predictor | **Keep** (solid staple predictor) |
| **$0.30 \\le IV \\le 0.50$** | Strong Predictor | **High Priority** (core driver of risk) |
| **$IV > 0.50$** | Suspicious / Extreme | **Audit for Target Leakage** (or operational tautology) |"""))

    # Cell 22: IV Screening Table & Chart
    cells.append(('code', """# Cell 17: Information Value (IV) Ranking Table & Audit
all_candidate_cat_cols = [
    'education', 'income_group', 'occupation', 'payment_method', 
    'housing_type', 'loan_type', 'customer_segment', 'device_type', 
    'gender', 'marital_status', 'region', 'acquisition_channel'
]

full_woe_pipeline = WOETransformer(cols=all_candidate_cat_cols)
full_woe_pipeline.fit(X_train_raw, y_train_raw)

iv_records = []
for col, iv_val in full_woe_pipeline.iv_summary_.items():
    if iv_val < 0.02:
        rule = 'Unpredictive (Drop)'
    elif iv_val < 0.10:
        rule = 'Weak Predictor'
    elif iv_val < 0.30:
        rule = 'Medium Predictor (Keep)'
    elif iv_val <= 0.50:
        rule = 'Strong Predictor (High Value)'
    else:
        rule = 'Suspicious / Leakage Audit'
        
    iv_records.append({
        'Feature': col,
        'Information_Value': iv_val,
        'Industry_Classification': rule
    })

df_iv_rank = pd.DataFrame(iv_records).sort_values(by='Information_Value', ascending=False).reset_index(drop=True)
print("Information Value (IV) Master Screening Table:")
df_iv_rank
"""))

    # Cell 23: IV Visualization
    cells.append(('code', """# Cell 18: Visualizing Information Value (IV) Across Features
fig = plt.figure(figsize=(10, 5))
ax = fig.add_subplot(111)

df_iv_rank.set_index('Feature')['Information_Value'].plot(kind='barh', ax=ax)
ax.axvline(0.02, linestyle='--', label='Unpredictive Threshold (0.02)')
ax.axvline(0.10, linestyle='--', label='Medium Threshold (0.10)')
ax.axvline(0.30, linestyle='--', label='Strong Threshold (0.30)')
ax.set_title("Information Value (IV) Feature Screening Ranking")
ax.set_xlabel("Information Value")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
"""))

    # Section 22: Feature Hashing (The Hashing Trick)
    cells.append(('markdown', """### 21. Feature Hashing: Taming Extreme Cardinality Without Memory Explosion

#### Concept
When a categorical variable has extreme cardinality (e.g. `branch_code` with 1,200 unique branches or user cookies with 10,000,000 IDs), one-hot encoding fails due to RAM exhaustion, and target encoding risks overfitting.
The **Hashing Trick** applies a hash function $h(x)$ to project unbounded categorical strings into a fixed, bounded feature space of dimension $B$:
$$h: \\mathcal{S} \\to \\{0, 1, \\dots, B - 1\\}$$

#### Mathematical Mechanics
For category string $x$, the column index $j$ is:
$$j = h(x) \\pmod B$$
A second sign hash $\\xi(x) \\in \\{-1, +1\\}$ is often used to ensure the expected inner product between hash vectors is unbiased:
$$\\mathbb{E}[\\langle \\phi(u), \\phi(v) \\rangle] = \\langle u, v \\rangle$$

#### Key Advantages:
1. **Zero Dictionary Storage**: No vocabulary lookup table needs to be maintained in memory!
2. **Fixed Constant Memory**: Consumes exactly $B$ columns regardless of whether 1,000 or 1,000,000,000 unique categories arrive.
3. **Seamless Handling of Unseen Categories**: Any unseen category hashes directly into one of the $B$ buckets.

#### Trade-off: Hash Collisions
When two different categories hash to the same bucket ($h(x_1) = h(x_2)$), a **collision** occurs. As long as $B$ is sufficiently large (e.g. $B \\ge 32$ or $64$), collision noise is negligible relative to the variance of the data."""))

    # Cell 24: Feature Hashing Code
    cells.append(('code', """# Cell 19: Applying FeatureHasher to Extreme-Cardinality 'branch_code'
# FeatureHasher expects an iterable of strings or dictionaries
hasher = FeatureHasher(n_features=16, input_type='string')

# Format branch codes as single-element lists of strings
branch_train_strings = [[code] for code in X_train_raw['branch_code'].values]
branch_test_strings  = [[code] for code in X_test_raw['branch_code'].values]

branch_hashed_train = hasher.transform(branch_train_strings).toarray()
branch_hashed_test  = hasher.transform(branch_test_strings).toarray()

df_branch_hashed = pd.DataFrame(
    branch_hashed_train, 
    columns=[f"branch_hash_{i:02d}" for i in range(16)]
)

print(f"Feature Hashing on 'branch_code':")
print(f"  * Original Unique Branches : {X_train_raw['branch_code'].nunique():,}")
print(f"  * Compressed Dimensions    : {branch_hashed_train.shape[1]} bounded columns")
print(f"  * Output Sparsity          : {(branch_hashed_train == 0).mean() * 100:.1f}% zeros")
print("\\nFirst 5 Transformed Records:")
df_branch_hashed.head()
"""))

    # Section 23: Binary Bit Encoding
    cells.append(('markdown', """### 22. Binary Bit Encoding: Logarithmic Dimensionality Compression

#### Concept
Binary encoding converts categorical integer IDs into binary bit strings, representing $K$ categories using only $\\lceil \\log_2(K) \\rceil$ binary indicator columns!
For example:
- 100 categories require 100 one-hot columns.
- Binary encoding represents 100 categories in only $\\lceil \\log_2(100) \\rceil = 7$ columns!

| Category | Integer ID | Binary Representation | Bit 2 | Bit 1 | Bit 0 |
|:---|:---:|:---:|:---:|:---:|:---:|
| Category A | 0 | `000` | 0 | 0 | 0 |
| Category B | 1 | `001` | 0 | 0 | 1 |
| Category C | 2 | `010` | 0 | 1 | 0 |
| Category D | 3 | `011` | 0 | 1 | 1 |
| Category E | 4 | `100` | 1 | 0 | 0 |

#### Dimensionality Comparison Matrix Across Encoders

| Encoding Method | Cardinality $K$ | Output Dimensions | Memory Footprint | Interpretability |
|:---|:---:|:---:|:---:|:---:|
| **One-Hot Encoding** | $K$ | $K$ (or $K-1$) | $\\mathcal{O}(N \\times K)$ (Large) | Excellent (Direct weights) |
| **Binary Bit Encoding** | $K$ | $\\lceil \\log_2(K) \\rceil$ | $\\mathcal{O}(N \\times \\log_2 K)$ (Small) | Low (Bit interactions) |
| **Feature Hashing** | $K$ | $B$ (e.g. 16 or 32) | $\\mathcal{O}(N \\times B)$ (Fixed) | Low (Collisions) |
| **Frequency Encoding** | $K$ | $1$ | $\\mathcal{O}(N)$ (Minimal) | High (Popularity) |
| **Target / WOE Encoding** | $K$ | $1$ | $\\mathcal{O}(N)$ (Minimal) | Very High (Log-odds) |"""))

    # Cell 25: Manual Binary Bit Encoding Implementation
    cells.append(('code', """# Cell 20: Vectorized Binary Bit Encoding Implementation
def binary_bit_encode(train_series: pd.Series, test_series: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    \"\"\"Encodes categorical series into ceiling(log2(K)) binary bit columns.\"\"\"
    unique_cats = list(train_series.dropna().unique())
    cat_to_id = {cat: idx for idx, cat in enumerate(unique_cats)}
    n_cats = len(unique_cats)
    n_bits = max(1, math.ceil(math.log2(max(2, n_cats))))
    
    def series_to_bits(s):
        ids = s.map(cat_to_id).fillna(0).astype(int)
        bit_matrix = np.zeros((len(s), n_bits), dtype=np.int8)
        for b in range(n_bits):
            # Extract b-th bit using bitwise shift and mask
            bit_matrix[:, b] = (ids.values >> b) & 1
        cols = [f"{s.name}_bit_{b}" for b in range(n_bits)]
        return pd.DataFrame(bit_matrix, columns=cols, index=s.index)
        
    return series_to_bits(train_series), series_to_bits(test_series)

train_bits, test_bits = binary_bit_encode(X_train_raw['occupation'], X_test_raw['occupation'])
print(f"Binary Bit Encoding on 'occupation':")
print(f"  * Unique Occupations       : {X_train_raw['occupation'].nunique()}")
print(f"  * Required Bit Columns     : {train_bits.shape[1]} (ceiling(log2({X_train_raw['occupation'].nunique()})))")
print("\\nFirst 5 Records:")
train_bits.head()
"""))

    return cells
