"""
part04_interactions_and_binning.py
Week 9 Day 57: Feature Engineering: Feature Creation, Transformation, and Practical Implementation
Covers:
- Part 7: Interaction Features (Num x Num, Num x Cat, Cat x Cat, Num x Bin, 3-way, Hierarchy Principle)
- Part 8: Numerical Binning and Discretization (Equal-Width, Equal-Frequency, KBinsDiscretizer, Domain Bins, Trade-offs)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 7: Interaction Features
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 7: Interaction Features & Cross-Feature Dynamics

An **interaction effect** occurs when the relationship between an input feature $x_1$ and the target $y$ varies as a function of another feature $x_2$. 

### The Five Canonical Interaction Topologies

1. **Numerical $\\times$ Numerical:**
   $$f(x_1, x_2) = x_1 \cdot x_2$$
   *Real estate example:* $\text{house\_size} \times \text{lot\_size}$. An extra 500 sq ft on an expansive 2-acre private lot commands a far higher price premium than the exact same 500 sq ft on a zero-lot-line townhouse.
2. **Numerical $\\times$ Categorical:**
   $$f(x_1, C) = x_1 \cdot \mathbb{I}(C = c_k)$$
   Allows a model to learn **category-specific slopes** (differing marginal price per square foot across property types or neighborhoods) in a single linear model.
3. **Categorical $\\times$ Categorical (Feature Cross):**
   $$C_{1 \times 2} = C_1 \,\|\, \text{"\_"} \,\|\, C_2$$
   Creates distinct sub-populations, such as `"Downtown_Penthouse"` or `"Suburbs_SingleFamily"`.
4. **Numerical $\\times$ Binary:**
   $$f(x, b) = x \cdot b$$
   Switches a continuous slope on or off based on a condition (e.g., property age depreciation multiplier active only if `is_historic == 0`).
5. **Selected 3-Way Domain Interactions:**
   $$f(x_1, x_2, x_3) = x_1 \cdot x_2 \cdot x_3$$
   E.g., $\text{house\_size} \times \text{condition\_score} \times \text{is\_close\_to\_city}$. Luxury condition and large size near downtown generate compounding super-linear premiums.

### The Hierarchical Principle of Interactions
In statistical learning, the **Hierarchical Principle** (or Marginality Principle) mandates:
> *If an interaction term $x_1 x_2$ is included in a linear or generalized linear model, both corresponding main effects $x_1$ and $x_2$ must be retained in the model, even if their individual p-values appear insignificant.*

**Mathematical Reason:** Dropping main effects renders the model **non-invariant under simple origin shifts**. If you measure temperature in Celsius vs Fahrenheit ($x_1 \to x_1 + 32$), omitting the main effect $x_2$ alters the entire fitted slope of $x_1 x_2$. Retaining main effects guarantees translational invariance.

### Brute-Force vs. Domain-Guided Selection
Generating all pairwise interactions across 50 features produces $\binom{50}{2} = 1,225$ columns, causing severe parameter inflation, multicollinearity, and overfitting. Best practice is to construct **hypothesis-driven domain interactions** rather than unconstrained Cartesian expansions.
"""))

    cells.append(("code", """# Interaction Feature Construction & Predictive Analysis
print("=== Engineering 5 Interaction Modalities ===")

df_inter = df_train.copy()

# Condition numeric mapping
cond_map = {'Poor': 1, 'Fair': 2, 'Good': 3, 'Very_Good': 4, 'Excellent': 5}
df_inter['condition_score'] = df_inter['condition'].map(cond_map)

# 1. Numerical x Numerical: house_size * lot_size
df_inter['inter_size_lot'] = df_inter['house_size'] * df_inter['lot_size'].fillna(df_inter['lot_size'].median())

# 2. Numerical x Categorical: house_size * property_type
for ptype in ['Single_Family', 'Townhouse', 'Condo', 'Multi_Family']:
    ind = (df_inter['property_type'] == ptype).astype(float)
    df_inter[f'inter_size_x_{ptype}'] = df_inter['house_size'] * ind

# 3. Categorical x Categorical Cross: neighborhood x property_type
df_inter['cross_hood_ptype'] = df_inter['neighborhood'].astype(str) + "_" + df_inter['property_type'].astype(str)

# 4. Numerical x Binary: house_size * is_historic
df_inter['inter_size_x_historic'] = df_inter['house_size'] * (df_inter['house_age'] >= 50).astype(float)

# 5. Selected 3-Way Domain Interaction: house_size * condition_score * is_close_to_city
df_inter['inter_size_cond_close'] = (
    df_inter['house_size'] * 
    df_inter['condition_score'] * 
    (df_inter['distance_to_city'] <= 5.0).astype(float)
)

# Audit correlations with target sale_price
inter_candidates = [
    'house_size', 'condition_score', 'inter_size_lot',
    'inter_size_x_Single_Family', 'inter_size_x_Condo',
    'inter_size_x_historic', 'inter_size_cond_close'
]

corr_targets = df_inter[inter_candidates + ['sale_price']].corr()['sale_price'].sort_values(ascending=False)
print("\\n--- Correlation of Main Effects & Interactions with sale_price ---")
display(pd.DataFrame({'Pearson Correlation with sale_price': corr_targets.round(4)}))
"""))

    # -------------------------------------------------------------------------
    # PART 8: Binning and Discretization
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 8: Numerical Binning and Discretization

**Binning** (discretization) converts a continuous numerical predictor into categorical bins or discrete intervals.

### Primary Binning Methodologies

1. **Equal-Width Binning (`pd.cut`):**
   Divides the range $[x_{\min}, x_{\max}]$ into $k$ intervals of identical width:
   $$w = \frac{x_{\max} - x_{\min}}{k}$$
   *Weakness:* Severe vulnerability to outliers. If one mansion is 12,000 sq ft while most homes are 1,500–2,500 sq ft, high bins become nearly empty.
2. **Equal-Frequency / Quantile Binning (`pd.qcut`):**
   Divides data into $k$ intervals such that each bin contains roughly the same count of records ($N / k$):
   *Advantage:* Uniform sample density across all bins; robust to extreme values.
3. **K-Means / Adaptive Clustering Discretization:**
   Clusters 1D continuous data using 1D $k$-means to locate natural data groupings.
4. **Domain-Specific Architectural Discretization:**
   Constructs intervals defined by institutional real estate knowledge:
   * Example: `house_age` segmented into `['New_Construction (0-3)', 'Modern (4-15)', 'Established (16-39)', 'Mature (40-69)', 'Historic (70+)']`.

### The Fundamental Trade-Off of Discretization

| Advantages | Disadvantages |
| :--- | :--- |
| **Captures Non-Linear Step Functions:** Enables linear models to fit arbitrary piecewise constant curves without polynomial terms. | **Information Destruction:** Discards fine-grained continuous variance inside bins (a home of 2,001 sq ft is treated identically to 2,999 sq ft). |
| **Immunizes Against Outliers:** Extreme values are contained in the highest/lowest bucket without distorting parameter estimates. | **Boundary Discontinuities:** Two virtually identical samples (e.g., 2,999 sq ft vs 3,001 sq ft) fall into different bins and receive discontinuous predictions. |
| **Enables Business Rule Transparency:** Allows clear rule engines (e.g., insurance risk tier based on credit bin). | **Curse of Dimensionality:** One-hot encoding $k$ bins expands the feature space and risks overfitting in sparse bins. |

### Best Practice Rule of Thumb:
For modern tree-based algorithms (XGBoost, LightGBM, `HistGradientBoosting`), **explicit binning is rarely necessary and often counter-productive**, because histogram-based trees already discretize continuous features natively into 256 optimal quantiles. Binning is most impactful for **regularized linear models, logistic scorecards, and human-facing rule systems**.
"""))

    cells.append(("code", """# Discretization Implementations & Distribution Comparison
from sklearn.preprocessing import KBinsDiscretizer

age_series = df_train['house_age'].copy()

# 1. Equal-Width Discretization using pd.cut
df_bin = pd.DataFrame({'house_age': age_series})
df_bin['age_equal_width'] = pd.cut(df_bin['house_age'], bins=5, labels=['W1', 'W2', 'W3', 'W4', 'W5'])

# 2. Equal-Frequency Discretization using pd.qcut
df_bin['age_equal_freq'] = pd.qcut(df_bin['house_age'], q=5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])

# 3. Scikit-Learn KBinsDiscretizer (Quantile strategy, Ordinal output)
kbd = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile', random_state=GLOBAL_SEED)
df_bin['age_kbd_quantile'] = kbd.fit_transform(df_bin[['house_age']]).flatten().astype(int)

# 4. Domain-Driven Custom Real Estate Eras
age_bins = [-np.inf, 3, 15, 39, 69, np.inf]
age_labels = ['New_Construction (0-3)', 'Modern (4-15)', 'Established (16-39)', 'Mature (40-69)', 'Historic (70+)']
df_bin['age_domain_era'] = pd.cut(df_bin['house_age'], bins=age_bins, labels=age_labels)

print("=== Discretization Bin Distribution Counts ===")
print("\\n--- Equal-Width Distribution (Note uneven bin counts) ---")
print(df_bin['age_equal_width'].value_counts().sort_index())

print("\\n--- Equal-Frequency / Quantile Distribution (Balanced counts) ---")
print(df_bin['age_equal_freq'].value_counts().sort_index())

print("\\n--- Domain-Specific Era Distribution ---")
print(df_bin['age_domain_era'].value_counts())

# Inspect bin cut edges learned by KBinsDiscretizer
print("\\n--- KBinsDiscretizer Learned Quantile Edges ---")
for i, edge in enumerate(kbd.bin_edges_[0]):
    print(f"Edge {i}: {edge:.2f} years")
"""))

    return cells
