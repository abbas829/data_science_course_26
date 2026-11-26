"""
part06_combinations_hierarchies_drift.py - Part 6: Combinations, Hierarchies, Drift & Model Selection Strategy
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 24: Category Combinations & Interactions
    cells.append(('markdown', """### 23. Category Combinations: Capturing Non-Linear Categorical Interactions

#### Concept
Single categorical features often cannot capture multiplicative business dynamics.
For instance:
- A customer with `education = High_School` and `occupation = Doctor` is practically nonexistent or a data entry error.
- A customer with `education = Doctorate` and `occupation = Software_Engineer` has vastly different risk than `High_School` and `Delivery_Driver`.
Combining categorical variables allows linear models and shallow trees to capture these **cross-feature interaction terms** directly:
$$c_{\\text{combined}} = c_A \\otimes c_B = \\text{str}(x_A) \\, \\Vert \\, \\text{"_"} \\, \\Vert \\, \\text{str}(x_B)$$

#### The Hazard: Combinatorial Cardinality Explosion
If feature $A$ has $|\\mathcal{U}(A)| = 50$ categories and feature $B$ has $|\\mathcal{U}(B)| = 40$ categories, the Cartesian product space contains:
$$|\\mathcal{U}(A \\otimes B)| = 50 \\times 40 = 2,000 \\text{ possible categories!}$$
Most of these pairs will have tiny sample sizes ($n < 5$).
> **MANDATORY SAFEGUARD**: Always apply rare category grouping ($< 1\\%$) immediately after creating categorical combinations!"""))

    # Cell 26: Category Combinations Code
    cells.append(('code', """# Cell 21: Constructing Safe Categorical Interaction Combinations
def create_categorical_interaction(
    train_df: pd.DataFrame, 
    test_df: pd.DataFrame, 
    col1: str, 
    col2: str, 
    min_count: int = 50, 
    fill_rare: str = 'Other_Combination'
) -> tuple[pd.Series, pd.Series]:
    \"\"\"
    Creates interaction string combination col1_col2 with strict training thresholding.
    \"\"\"
    train_combo = train_df[col1].astype(str) + "_" + train_df[col2].astype(str)
    test_combo  = test_df[col1].astype(str)  + "_" + test_df[col2].astype(str)
    
    # Identify frequent pairs on train strictly
    counts = train_combo.value_counts()
    valid_pairs = set(counts[counts >= min_count].index)
    
    train_clean = train_combo.apply(lambda x: x if x in valid_pairs else fill_rare)
    test_clean  = test_combo.apply(lambda x: x if x in valid_pairs else fill_rare)
    
    return train_clean, test_clean

train_edu_occ, test_edu_occ = create_categorical_interaction(
    X_train_raw, X_test_raw, 
    col1='education', col2='occupation', 
    min_count=100
)

print("Engineered Categorical Interaction 'education_occupation':")
print(f"  * Total Theoretical Pairs : {X_train_raw['education'].nunique() * X_train_raw['occupation'].nunique()}")
print(f"  * Retained Frequent Pairs  : {train_edu_occ.nunique() - 1} (+ 1 'Other_Combination')")
print("\\nTop 5 Most Frequent Pairs:")
print(train_edu_occ.value_counts().head(5))
"""))

    # Section 25: Hierarchical Categorical Features
    cells.append(('markdown', """### 24. Hierarchical Categorical Features: Region $\\to$ State $\\to$ City

#### Concept
When categories follow a natural geographic or organizational hierarchy:
$$\\text{Region} \\implies \\text{State} \\implies \\text{City}$$
treating `city` merely as 80 independent strings discards the nested variance structure.

#### Hierarchical Feature Engineering
1. **Parent Frequency**: The empirical frequency of the parent `state` in the nation:
   $$FE(\\text{State}) = \\frac{n_{\\text{State}}}{N}$$
2. **Conditional Within-Group Popularity**: The share of the state's volume represented by this specific city:
   $$P(\\text{City} \\mid \\text{State}) = \\frac{n_{\\text{City}}}{n_{\\text{State}}}$$
3. **Multi-Scale Risk Conditioning**: Leakage-safe target rate at both the coarse `region` level and granular `city` level."""))

    # Cell 27: Hierarchical Features Code
    cells.append(('code', """# Cell 22: Engineering Hierarchical Geographic Features
def build_hierarchical_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 1. State global frequency (learned on train)
    state_counts = train_df['state'].value_counts()
    n_train = len(train_df)
    state_freq_map = (state_counts / n_train).to_dict()
    
    # 2. City within State conditional frequency
    city_state_counts = train_df.groupby(['state', 'city']).size()
    state_totals = train_df.groupby('state').size()
    cond_prob_series = (city_state_counts / state_totals)
    cond_prob_map = cond_prob_series.to_dict()
    
    def transform_df(df):
        out = pd.DataFrame(index=df.index)
        out['state_macro_freq'] = df['state'].map(state_freq_map).fillna(0.0).astype(np.float32)
        
        # Look up conditional frequency
        out['city_cond_share_in_state'] = df.apply(
            lambda row: cond_prob_map.get((row['state'], row['city']), 0.0), 
            axis=1
        ).astype(np.float32)
        return out
        
    return transform_df(train_df), transform_df(test_df)

train_geo_hier, test_geo_hier = build_hierarchical_features(X_train_raw, X_test_raw)
print("Engineered Hierarchical Geographic Features:")
train_geo_hier.head()
"""))

    # Section 26: High-Cardinality Strategy Framework
    cells.append(('markdown', """### 25. The High-Cardinality Feature Engineering Decision Framework

When dealing with real enterprise data, use this proven architectural blueprint:

```
                          ┌──────────────────────────┐
                          │   Categorical Feature    │
                          └─────────────┬────────────┘
                                        │
                         Cardinality Tier Assessment
                                        │
         ┌──────────────┬───────────────┴──────────────┬──────────────┐
         ▼              ▼                              ▼              ▼
     Tier 1:        Tier 2:                        Tier 3:        Tier 4:
     Very Low       Medium                         High           Extreme
     (<= 10)        (11 - 50)                      (51 - 500)     (> 500)
         │              │                              │              │
         ▼              ▼                              ▼              ▼
   • One-Hot      • Rare Grouping (<1%)          • Out-of-Fold  • Feature Hashing
   • Binary (0/1) • One-Hot (sparse)               Smoothed TE    (16-64 dims)
   • Explicit     • Frequency Encoding           • WOE          • High-Shrinkage
     Ordinal      • Supervised Target Encoding   • Frequency      Smoothed TE
                    (if tree models)               Encoding     • Group/Aggregate
```"""))

    # Section 27: Train/Test Mismatch & Distribution Drift
    cells.append(('markdown', """### 26. Train/Test Category Mismatch & Population Stability Index (PSI)

#### Concept
In production machine learning systems, data is non-stationary:
1. **Unseen Categories**: New merchants, new cities, or new marketing campaigns appear after deployment.
2. **Disappearing Categories**: Obsolete product tiers or retired branches stop generating transactions.
3. **Category Distribution Drift**: The empirical distribution $P(X)$ shifts between the training baseline and the live production scoring environment.

#### Population Stability Index (PSI) for Categorical Features
PSI is the industry benchmark metric for monitoring categorical distribution drift:
$$PSI = \\sum_{c \\in \\mathcal{U}} \\Big( P_{\\text{Production}}(c) - P_{\\text{Baseline}}(c) \\Big) \\times \\ln \\left( \\frac{P_{\\text{Production}}(c)}{P_{\\text{Baseline}}(c)} \\right)$$

#### Monitoring Action Rules:
- **$PSI < 0.10$**: **Stable Population** $\\implies$ No retraining required.
- **$0.10 \\le PSI < 0.25$**: **Moderate Drift** $\\implies$ Investigate data pipeline; prepare model retraining.
- **$PSI \\ge 0.25$**: **Significant Drift** $\\implies$ Immediate retrain or fall back to conservative baseline!"""))

    # Cell 28: Categorical Drift Report & PSI
    cells.append(('code', """# Cell 23: Production Categorical Drift Report & PSI Calculator
def categorical_drift_report(train_series: pd.Series, test_series: pd.Series, eps: float = 1e-4) -> dict:
    \"\"\"
    Generates comprehensive drift diagnostics: unseen categories, disappearing categories,
    and categorical Population Stability Index (PSI).
    \"\"\"
    train_counts = train_series.value_counts(dropna=False)
    test_counts  = test_series.value_counts(dropna=False)
    
    train_cats = set(train_counts.index)
    test_cats  = set(test_counts.index)
    
    unseen_in_test   = test_cats - train_cats
    vanished_in_test = train_cats - test_cats
    
    all_cats = list(train_cats | test_cats)
    
    # Proportions
    p_train = np.array([train_counts.get(c, 0) / len(train_series) for c in all_cats])
    p_test  = np.array([test_counts.get(c, 0) / len(test_series) for c in all_cats])
    
    # Smooth zero probabilities with epsilon
    p_train = np.maximum(p_train, eps)
    p_test  = np.maximum(p_test, eps)
    
    # Re-normalize
    p_train /= p_train.sum()
    p_test  /= p_test.sum()
    
    # PSI calculation
    psi_components = (p_test - p_train) * np.log(p_test / p_train)
    total_psi = float(np.sum(psi_components))
    
    return {
        'Feature': train_series.name,
        'Train_Unique_Categories': len(train_cats),
        'Test_Unique_Categories': len(test_cats),
        'Unseen_Categories_Count': len(unseen_in_test),
        'Vanished_Categories_Count': len(vanished_in_test),
        'Categorical_PSI': total_psi,
        'Drift_Status': 'Stable' if total_psi < 0.10 else ('Moderate Drift' if total_psi < 0.25 else 'Significant Drift')
    }

# Compute drift reports for representative features
drift_reports = [
    categorical_drift_report(X_train_raw['city'], X_test_raw['city']),
    categorical_drift_report(X_train_raw['payment_method'], X_test_raw['payment_method']),
    categorical_drift_report(X_train_raw['occupation'], X_test_raw['occupation'])
]

df_drift_summary = pd.DataFrame(drift_reports)
print("Categorical Distribution Drift & Stability Report:")
df_drift_summary
"""))

    # Section 28: Encoding Selection by Model Type Table
    cells.append(('markdown', """### 27. Supervised vs. Unsupervised Encoding & Model Compatibility Matrix

#### Supervised vs. Unsupervised Categorical Encodings

| Attribute | Unsupervised (One-Hot, Ordinal, Freq, Hash) | Supervised (Target, WOE, Ordered TE) |
|:---|:---|:---|
| **Requires Target $y$?** | No | Yes (Conditioned on target) |
| **Leakage Risk** | **Zero** | **Severe** if unregularized / pre-split |
| **Dimension Scaling** | Large for One-Hot; 1D for Freq; B for Hash | Always 1 continuous column per feature |
| **Information Captured** | Orthogonality, Order, or Popularity | Exact posterior log-odds |
| **CV Architecture** | Standard transform | Out-of-Fold partitioning mandatory |

#### Model Architecture Compatibility Matrix

| Encoding Strategy | Logistic Regression | Decision Trees / RF | Gradient Boosting (XGB/LGB) | High Cardinality ($>500$) |
|:---|:---:|:---:|:---:|:---:|
| **One-Hot Encoding** | **Excellent** (linear independence) | Fair (sparse splits) | Good (with regularization) | **Failure** (RAM / sparse matrix) |
| **Ordinal Encoding** | **Dangerous** (if nominal) | **Good** (can isolate ranges) | **Good** | Moderate |
| **Frequency Encoding** | Moderate | **Good** (separates niche/popular) | **Good** | **Excellent** |
| **Smoothed Target (OOF)** | **Outstanding** (linear log-odds) | **Outstanding** | **Outstanding** | **Outstanding** |
| **Weight of Evidence (WOE)** | **The Gold Standard** ($\beta \\approx 1.0$) | **Excellent** | **Excellent** | **Good** |
| **Feature Hashing** | **Good** (sparse dot products) | Poor (arbitrary buckets) | Fair | **Outstanding** |"""))

    return cells
