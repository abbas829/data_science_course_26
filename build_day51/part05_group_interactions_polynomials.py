"""
part05_group_interactions_polynomials.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Sections 26 to 34:
- Sec 26: Group-Relative Numerical Features (Strict leakage-safe train/test mapping)
- Sec 27: Normalized Business Features (Magnitude vs Rate vs Intensity vs Burden)
- Sec 28: Interaction Features (Multiplicative synergy, conditional risk)
- Sec 29: Three-Way Interactions (Expressive power, overfitting risk, selective design)
- Sec 30: Polynomial Features (PolynomialFeatures, degree 1 vs 2 vs 3, combinatorial count)
- Sec 31: Feature Explosion (Combinatorial table for p in {5,10,20,50} and degree 1 to 4)
- Sec 32: Selective Interactions vs Brute Force
- Sec 33: Distance Features (Euclidean, Manhattan in standardized space)
- Sec 34: Distance to Business Benchmarks (Prime, Default, and Average archetypes)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 32: Section 26 — Group-Relative Features (Leakage-Safe Architecture)
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 26. Group-Relative Numerical Features (Leakage-Safe Implementation)

Customer attributes are often relative to their demographic or segment cohort. A spending level of $\$3,000/\text{month}$ may be modest for a corporate executive in Metropolis, but highly leveraged for a student in a rural market.

We engineer:
$$\Delta_{\text{group}} = x_i - \bar{x}_{\text{group}}$$

```text
========================================================================================================
                               LEAKAGE-SAFE GROUP FEATURE WORKFLOW
========================================================================================================
  [TRAINING SET]                                              [TEST / PRODUCTION]
  1. Group by 'customer_segment'                              1. Receive unseen raw records
  2. Compute segment means: μ_seg                             2. Map learned μ_seg by segment key
  3. Compute global fallback: μ_global                        3. Fallback to μ_global for unseen segments
  4. Output: x_train - μ_seg                                  4. Output: x_test - μ_seg (LEAK-FREE!)
========================================================================================================
```

> **CRITICAL LEAKAGE RULE**: Never compute `df.groupby('segment')['income'].transform('mean')` on the entire dataset prior to splitting! Group statistics must be learned **only** on the training fold.
"""))

    # -------------------------------------------------------------------------
    # CELL 33: Leakage-Safe Group Transformer Code
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Leakage-Safe Group-Relative Feature Engineering
class GroupRelativeFeatureLearner:
    # Learns group-level numerical statistics strictly on training data
    def __init__(self, group_col: str, target_cols: list):
        self.group_col = group_col
        self.target_cols = target_cols
        self.group_stats_ = {}
        self.global_fallbacks_ = {}
        
    def fit(self, df_train: pd.DataFrame):
        for col in self.target_cols:
            self.global_fallbacks_[col] = float(df_train[col].mean())
            self.group_stats_[col] = df_train.groupby(self.group_col)[col].mean().to_dict()
        return self
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.target_cols:
            # Map group mean with global fallback
            group_mean = df[self.group_col].map(self.group_stats_[col]).fillna(self.global_fallbacks_[col])
            out[f'{col}_minus_segment_mean'] = df[col] - group_mean
            out[f'{col}_ratio_to_segment_mean'] = safe_divide(df[col], group_mean, fill_value=1.0, clip_bounds=(0.0, 10.0))
        return out

# Demonstrate on Master Dataset using train fold
group_engineer = GroupRelativeFeatureLearner(
    group_col='customer_segment',
    target_cols=['annual_income', 'monthly_spend', 'credit_score']
)

# Fit on training data
group_engineer.fit(df_master.iloc[:80000])

# Transform validation / test slice
df_group_feats_test = group_engineer.transform(df_master.iloc[80000:80005])
print("Learned Group Means for Annual Income by Segment:")
for seg, val in group_engineer.group_stats_['annual_income'].items():
    print(f"  Segment '{seg}': ${val:,.2f}")

print("\nEngineered Leakage-Free Group Features on Test Data:")
print(df_group_feats_test.to_string())
"""))

    # -------------------------------------------------------------------------
    # CELL 34: Section 27 — Normalized Business Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 27. Normalized Business Features

A mature feature engineer separates numerical features into four fundamental operational concepts:

```text
========================================================================================================
CATEGORY           DEFINITION                                              BUSINESS EXAMPLE
========================================================================================================
1. Magnitude       Absolute volume or currency scale                       Annual Income ($65,000)
2. Rate            Frequency of events per unit time                       Transactions per Month (18 tx/mo)
3. Intensity       Average volume or load per event unit                   Spend per Transaction ($75.40/tx)
4. Burden          Commitment obligations relative to resource capacity     Debt-to-Income (0.42), Spend/Income
========================================================================================================
```

Models perform dramatically better when raw magnitudes are decoupled into explicit **intensity** and **burden** metrics.
"""))

    # -------------------------------------------------------------------------
    # CELL 35: Code for Normalized Business Features
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Engineering Intensity, Rate, and Burden Features
def engineer_normalized_business_features(df: pd.DataFrame) -> pd.DataFrame:
    # Synthesize operational intensity, rate, and burden indicators
    feats = pd.DataFrame(index=df.index)
    
    # 1. Intensity: Average spend per transaction
    feats['spend_per_transaction'] = safe_divide(
        df['monthly_spend'], np.maximum(df['num_transactions'], 1),
        fill_value=0.0, clip_bounds=(0.0, 1000.0)
    )
    
    # 2. Friction Intensity: Support calls per transaction
    feats['support_calls_per_tx'] = safe_divide(
        df['support_calls'], np.maximum(df['num_transactions'], 1),
        fill_value=0.0, clip_bounds=(0.0, 2.0)
    )
    
    # 3. Monthly Financial Commitment Burden
    monthly_debt_service = (df['debt'] * 0.03) + (df['loan_amount'] * 0.05)  # Estimated 3% revolving + 5% installment
    feats['debt_service_burden'] = safe_divide(
        monthly_debt_service, df['monthly_income'],
        fill_value=0.0, clip_bounds=(0.0, 5.0)
    )
    
    # 4. Solvency Buffer: Liquid balance per monthly spend
    feats['liquidity_runway_months'] = safe_divide(
        df['account_balance'], np.maximum(df['monthly_spend'], 100.0),
        fill_value=0.0, clip_bounds=(0.0, 60.0)
    )
    
    return feats

df_norm_sample = engineer_normalized_business_features(df_master.head(5))
print("Normalized Business Features (Sample):")
print(df_norm_sample.to_string())
"""))

    # -------------------------------------------------------------------------
    # CELL 36: Section 28 & 29 — Two-Way and Three-Way Interactions
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 28. Interaction Features & 29. Three-Way Interactions

### 28. Multiplicative Interactions ($x_1 \times x_2$)
An interaction term allows the marginal effect of $x_1$ on $\hat{y}$ to depend directly on the value of $x_2$:
$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_{12} (x_1 \cdot x_2) \implies \frac{\partial \hat{y}}{\partial x_1} = \beta_1 + \beta_{12} x_2$$

* **Financial Synergy Examples**:
  * $\text{income} \times \text{credit\_score}$: A high credit score indicates prime reliability, but when multiplied by high income, solvency capacity is compounded.
  * $\text{debt} \times \text{late\_payments}$: Having high debt with zero late payments is manageable revolving balance; having high debt **and** repeated late payments is an acute default emergency.

---

### 29. Three-Way Interactions ($x_1 \times x_2 \times x_3$)
$$\text{Toxic Risk Cluster} = \text{Debt Ratio} \times \text{Late Payments} \times \frac{1}{\text{Credit Score}}$$
* **Expressive Power vs. Overfitting**: Three-way products create extreme tail leverage. They should be constructed sparingly and always using standardized or bounded components.
"""))

    # -------------------------------------------------------------------------
    # CELL 37: Section 30, 31 & 32 — Polynomial Features & Feature Explosion
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 30. Polynomial Features, 31. Feature Explosion & 32. Selective Interactions

### 30. Combinatorial Dimension Formula
Given $p$ features expanded to degree $d$ (including interactions, without bias):
$$\text{Total Features} = \binom{p + d}{d} - 1 = \frac{(p + d)!}{p! \, d!} - 1$$

---

### 31. The Combinatorial Explosion Table

```text
========================================================================================================
RAW FEATURES (p)       DEGREE 1 (Original)      DEGREE 2 (Squares + Pairs)      DEGREE 3 (Cubics + Triples)
========================================================================================================
5                      5                        20                              55
10                     10                       65                              285
20                     20                       230                             1,770
50                     50                       1,325                           23,425
100                    100                      5,150                           176,850
========================================================================================================
```

* **Consequences of Blind Polynomial Expansion**:
  1. Exponential memory consumption and matrix multiplication slowdowns.
  2. Collinearity catastrophe ($\text{Corr}(x, x^2) \to 1.0$), degrading linear coefficient stability.
  3. Overfitting: Massive degrees of freedom enable models to memorize training noise.

---

### 32. Selective Domain Interactions vs. Brute Force
Instead of expanding all 19 raw features into 209 blind degree-2 terms, professional engineers create **targeted, domain-grounded pairs** that correspond to physical hypotheses.
"""))

    # -------------------------------------------------------------------------
    # CELL 38: Code Demonstrating Feature Explosion and Selective Interactions
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Demonstrating Polynomial Expansion vs Selective Interactions
from sklearn.preprocessing import PolynomialFeatures
import math

def calculate_poly_features(p, d):
    return math.comb(p + d, d) - 1

print("Mathematical Demonstration of Polynomial Feature Expansion:")
for p_count in [5, 10, 19, 50]:
    d2 = calculate_poly_features(p_count, 2)
    d3 = calculate_poly_features(p_count, 3)
    print(f"  p = {p_count:2d} features -> Degree 2: {d2:5d} features | Degree 3: {d3:7d} features")

# Selective Domain Interaction Engineering
def engineer_selective_interactions(df: pd.DataFrame) -> pd.DataFrame:
    # Create hypothesis-driven 2-way and 3-way interactions with scaled variables
    feats = pd.DataFrame(index=df.index)
    
    # Scale components to prevent exploding gradients
    income_k = df['annual_income'] / 100_000.0
    debt_k = df['debt'] / 100_000.0
    cs_norm = df['credit_score'] / 100.0
    late_pmt = df['late_payments']
    
    # 1. Debt Burden & Late Payment Synergy (Toxic Credit Combination)
    feats['interact_debt_x_late_pmt'] = debt_k * late_pmt
    
    # 2. Income & Credit Score Prime Multiplier
    feats['interact_income_x_credit'] = income_k * cs_norm
    
    # 3. Spend-to-Income & Late Payments
    spend_income_ratio = safe_divide(df['monthly_spend'], df['monthly_income'], fill_value=0.0, clip_bounds=(0.0, 5.0))
    feats['interact_spend_ratio_x_late_pmt'] = spend_income_ratio * late_pmt
    
    # 4. Three-Way Toxicity Index
    feats['three_way_risk_toxic_index'] = debt_k * (late_pmt + 0.1) * (10.0 / cs_norm)
    
    return feats

df_interact_sample = engineer_selective_interactions(df_master.head(5))
print("\nSelective Domain Interactions (Sample):")
print(df_interact_sample.to_string())
"""))

    # -------------------------------------------------------------------------
    # CELL 39: Section 33 & 34 — Distance Features to Reference Benchmarks
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 33. Distance Features & 34. Distance to Business Benchmarks

### 33. Distance Metrics in Scaled Feature Space
Rather than feeding 10 individual variables into a model, we can compute the geometric distance between an observation $\mathbf{x}$ and a defined target profile $\mathbf{x}_{\text{target}}$:
* **Euclidean Distance ($L_2$)**:
  $$d_2(\mathbf{x}, \mathbf{x}_{\text{target}}) = \sqrt{\sum_{j=1}^k (z_j - z_{\text{target}, j})^2}$$
* **Manhattan Distance ($L_1$)**:
  $$d_1(\mathbf{x}, \mathbf{x}_{\text{target}}) = \sum_{j=1}^k |z_j - z_{\text{target}, j}|$$

---

### 34. Domain Archetype Benchmarks
We define three business archetypes in standardized feature space:
1. **Prime Ideal Customer**: High income ($+2\sigma$), zero debt ($-1\sigma$), perfect credit score ($+2\sigma$), zero late payments ($-0.8\sigma$).
2. **Acute Default Archetype**: Low income ($-1.5\sigma$), high debt ($+2.5\sigma$), poor credit score ($-2.5\sigma$), frequent late payments ($+3\sigma$).
3. **Average Population Centroid**: Origin $[0, 0, 0, 0]$.
"""))

    # -------------------------------------------------------------------------
    # CELL 40: Code for Distance to Archetypes
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Benchmark Archetype Distance Engineering
class ArchetypeDistanceEngineer:
    # Computes Euclidean and Manhattan distances to financial risk archetypes
    def __init__(self, feature_cols: list):
        self.feature_cols = feature_cols
        self.means_ = {}
        self.stds_ = {}
        
    def fit(self, df_train: pd.DataFrame):
        for col in self.feature_cols:
            self.means_[col] = float(df_train[col].mean())
            self.stds_[col] = float(max(df_train[col].std(), 1e-5))
            
        # Define archetypes in standardized z-score space
        self.prime_archetype_ = np.array([2.0, -0.8, 1.8, -0.6])
        self.default_archetype_ = np.array([-1.2, 2.2, -2.0, 2.5])
        self.centroid_archetype_ = np.array([0.0, 0.0, 0.0, 0.0])
        return self
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        # Standardize features using learned training statistics
        z_matrix = np.column_stack([
            (df[col].values - self.means_[col]) / self.stds_[col]
            for col in self.feature_cols
        ])
        
        feats = pd.DataFrame(index=df.index)
        
        # Euclidean Distances (L2)
        feats['dist_euclidean_to_prime'] = np.linalg.norm(z_matrix - self.prime_archetype_, axis=1)
        feats['dist_euclidean_to_default'] = np.linalg.norm(z_matrix - self.default_archetype_, axis=1)
        feats['dist_euclidean_to_centroid'] = np.linalg.norm(z_matrix - self.centroid_archetype_, axis=1)
        
        # Manhattan Distances (L1)
        feats['dist_manhattan_to_default'] = np.sum(np.abs(z_matrix - self.default_archetype_), axis=1)
        
        # Relative Proximity Ratio (Closer to default than prime?)
        feats['default_proximity_ratio'] = safe_divide(
            feats['dist_euclidean_to_prime'],
            feats['dist_euclidean_to_prime'] + feats['dist_euclidean_to_default'],
            fill_value=0.5, clip_bounds=(0.0, 1.0)
        )
        
        return feats

dist_engineer = ArchetypeDistanceEngineer(
    feature_cols=['annual_income', 'debt', 'credit_score', 'late_payments']
)
dist_engineer.fit(df_master.iloc[:80000])
df_dist_sample = dist_engineer.transform(df_master.head(5))

print("Distance to Business Archetypes (Sample):")
print(df_dist_sample.round(3).to_string())
"""))

    return cells
