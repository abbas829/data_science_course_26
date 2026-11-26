"""
part02_taxonomy_missing_and_rare.py - Part 2: Categorical Taxonomy, Missing Strategies & Rare Category Handling
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 6: Categorical Data Taxonomy & Decision Matrix
    cells.append(('markdown', """### 6. Categorical Data Taxonomy & The Feature Engineering Decision Framework

#### Concept
Categorical variables cannot all be treated with the same transformation. They fall into five fundamental mathematical taxonomies:
1. **Nominal Variables**: Unordered discrete states where the only valid mathematical relation is equality ($x_i = x_j$ or $x_i \\neq x_j$). Arithmetic operators ($+$, $-$, $\\times$, $<$, $>$) have zero valid meaning.
   - *Examples*: `payment_method`, `marital_status`, `device_type`.
2. **Ordinal Variables**: Discrete states with a strict, transitive natural ordering:
   $$c_1 < c_2 < c_3 < \\dots < c_K$$
   The distance between states may not be uniform, but the directional monotonicity is known.
   - *Examples*: `education` (High School < Associate < Bachelor < Master < Doctorate), `income_group` (Low < ... < Ultra_High).
3. **Binary Variables**: Exactly two mutual exclusivity states ($|\\mathcal{U}| = 2$).
   - *Examples*: `has_dependents` (Yes/No), `churn` (0/1).
4. **Hierarchical Categorical Variables**: Multi-level nested relational structures where fine-grained categories nest inside coarse parent groups.
   - *Examples*: `region \\rightarrow state \\rightarrow city` or `industry \\rightarrow sector \\rightarrow subsector`.
5. **High-Cardinality Variables**: Variables with dozens, hundreds, or thousands of distinct categories, often following power-law / Zipfian frequency distributions.
   - *Examples*: `relationship_manager`, `merchant_category`, `branch_code`.

#### The Master Categorical Encoding Decision Matrix

| Variable Type | Dominant Property | Recommended Encodings | Risky / Anti-Patterns | Leakage Danger |
|:---|:---|:---|:---|:---|
| **Binary** | 2 categories | Direct 0/1 indicator mapping | One-hot with 2 columns (redundant dummy) | Zero |
| **Nominal (Low, $\\le 10$)** | No order, few states | One-Hot Encoding (`handle_unknown='ignore'`) | Arbitrary integer/ordinal encoding | Low |
| **Ordinal** | Monotonic hierarchy | Explicit Ordinal Integer Mapping | One-hot encoding (discards order) | Low |
| **Nominal (Medium, 10–50)** | Moderate cardinality | One-Hot with `min_frequency`, Frequency Encoding | Dense unregularized target encoding | Low–Medium |
| **High Cardinality (50–500)** | Power-law distribution | Smoothed Target Encoding, WOE, Frequency | Naive One-Hot (sparse explosion) | High (if unregularized) |
| **Hierarchical** | Nested groups | Target conditioning by parent, Group Frequencies | Flattening and dropping parent tiers | Medium |
| **Extreme ($> 500$)** | Identifier-like | Feature Hashing (`FeatureHasher`), High-Shrinkage TE | One-hot, Label encoding without trees | High |"""))

    # Section 7: Missing Categorical Values
    cells.append(('markdown', """### 7. Missing Categorical Values: When Absence Carries Information

#### Concept
In credit and business risk, a missing categorical value is almost never purely **Missing Completely At Random (MCAR)**.
- A borrower who leaves `housing_type` blank may be living in informal, unstable housing.
- An applicant with no assigned `relationship_manager` is an unmanaged, digital-only, lower-touch customer.
- Imputing missing values with the simple statistical mode (`Most Frequent`) discards this latent signal and falsely inflates the variance of the mode category!

#### Mathematical Intuition & The Four Strategies
Let variable $X$ contain observed categories $\\mathcal{C} = \\{c_1, \\dots, c_K\\}$ and missing values $\\text{NaN}$.
1. **Strategy 1: Most Frequent Category (Mode)**:
   $$x_i^{\\text{imputed}} = \\text{Mode}(X) \\quad \\text{if } x_i \\text{ is NaN}$$
   *Risk*: Falsely attributes average/majority characteristics to unobserved records.
2. **Strategy 2: Explicit `"Missing"` Category**:
   $$x_i^{\\text{imputed}} = \\text{"Missing"} \\quad \\text{if } x_i \\text{ is NaN}$$
   *Advantage*: Treats absence as its own distinct category, allowing tree models and encoders to assign dedicated parameters/odds to missingness.
3. **Strategy 3: Domain-Specific Categorical Imputation**:
   $$x_i^{\\text{imputed}} = \\text{"Not_Applicable" or "Unassigned"}$$
   *Advantage*: Retains regulatory compliance and interpretability.
4. **Strategy 4: Missingness Binary Indicator**:
   $$x_i^{\\text{imputed}} = \\text{Mode}(X), \\quad M_i = \\mathbb{I}(x_i \\text{ is NaN})$$
   *Advantage*: Retains observed mode for the main feature while explicitly isolating the missingness signal in a separate orthogonal column."""))

    # Cell 8: Missing Strategy Code Demo
    cells.append(('code', """# Cell 4: Demonstrating the 4 Missing Categorical Strategies on 'housing_type'
# Inspect default risk across observed housing types vs missing values
raw_housing = df_master[['housing_type', 'default']].copy()

# Compute true empirical default rate for observed vs missing housing_type
is_missing = raw_housing['housing_type'].isna()
default_rate_observed = raw_housing.loc[~is_missing, 'default'].mean()
default_rate_missing = raw_housing.loc[is_missing, 'default'].mean()

print(f"Empirical Default Rates:")
print(f"  * Observed Housing Type Default Rate : {default_rate_observed:.4f}")
print(f"  * Missing Housing Type Default Rate  : {default_rate_missing:.4f}")
print(f"  * Relative Risk Difference           : {((default_rate_missing / default_rate_observed) - 1.0)*100:+.2f}%")

# Strategy Comparison Simulation:
# 1. Mode Imputation
mode_val = raw_housing['housing_type'].mode()[0]
strat1_series = raw_housing['housing_type'].fillna(mode_val)

# 2. Explicit "Missing" category
strat2_series = raw_housing['housing_type'].fillna('Missing')

# 3. Domain Specific "Unverified_Housing"
strat3_series = raw_housing['housing_type'].fillna('Unverified_Housing')

# 4. Mode + Binary Indicator
strat4_series = raw_housing['housing_type'].fillna(mode_val)
strat4_indicator = is_missing.astype(int)

df_missing_summary = pd.DataFrame({
    'Strategy': [
        '1. Mode Imputation', 
        '2. Explicit "Missing" Category', 
        '3. Domain "Unverified_Housing"', 
        '4. Mode + Missing Indicator Flag'
    ],
    'Unique Categories Created': [
        strat1_series.nunique(),
        strat2_series.nunique(),
        strat3_series.nunique(),
        f"{strat4_series.nunique()} (+ 1 binary col)"
    ],
    'Missingness Signal Preserved?': ['NO (Lost)', 'YES (Dedicated Category)', 'YES (Domain Mapped)', 'YES (Orthogonal Feature)'],
    'Best Use Case': [
        'Missingness is verified MCAR noise',
        'Tree-based models & Target Encoding',
        'Regulated credit risk scorecards',
        'Linear models requiring clean baseline'
    ]
})
df_missing_summary
"""))

    # Section 8: Rare Category Handling Concept
    cells.append(('markdown', """### 8. Rare Category Handling & Frequency Thresholding

#### Concept
In enterprise datasets, high and medium cardinality features invariably exhibit a "long tail": dozens or hundreds of rare categories with very few observations.
For example, in `merchant_category`, the top 10 categories account for $75\\%$ of all transactions, while the bottom 30 categories each appear in less than $0.1\\%$ of records.

#### Why Rare Categories are Toxic to Machine Learning Models
1. **Tree Overfitting**: A decision tree splitting on a category with only 3 observations can achieve zero training impurity by memorizing idiosyncratic noise, leading to catastrophic generalization error.
2. **Coefficient Instability in Linear / Logistic Models**: If a rare category has 5 observations and all 5 defaulted, the maximum likelihood estimate for its coefficient diverges towards $+\\infty$ (separation problem).
3. **Train / Test Mismatch & Dimension Blowout**: One-hot encoding rare categories adds dozens of columns that almost never fire, creating sparse matrices that waste RAM and degrade the condition number of the design matrix.

#### Mathematical Formulation
Given training set $\\mathcal{D}_{\\text{train}}$ of size $N_{\\text{train}}$, define the empirical frequency for category $c \\in \\mathcal{U}(X)$:
$$\\hat{p}(c) = \\frac{1}{N_{\\text{train}}} \\sum_{i=1}^{N_{\\text{train}}} \\mathbb{I}(x_i = c)$$

For a threshold $\\tau \\in (0, 1)$ (typically $\\tau = 0.01$ or $1\\%$):
$$x_i^{\\text{grouped}} = \\begin{cases} x_i & \\text{if } \\hat{p}(x_i) \\ge \\tau \\\\ \\text{"Other"} & \\text{if } \\hat{p}(x_i) < \\tau \\text{ or } x_i \\notin \\mathcal{U}_{\\text{train}} \\end{cases}$$

> **CRITICAL RULE**: The frequent category dictionary $\\mathcal{C}_{\\text{frequent}} = \\{c \\mid \\hat{p}(c) \\ge \\tau\\}$ MUST be computed **strictly on the training split**. Unseen categories in the test set or categories that were frequent in test but rare in train must be mapped to `"Other"` without leakage."""))

    # Cell 9: Rare Category Grouping Function & Demo
    cells.append(('code', """# Cell 5: Production-Grade Reusable Rare Category Grouping Function
def group_rare_categories(
    train_df: pd.DataFrame, 
    test_df: pd.DataFrame, 
    columns: list, 
    threshold: float = 0.01, 
    fill_value: str = 'Other'
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    \"\"\"
    Groups rare categories (empirical frequency < threshold) into a single 'fill_value' category.
    Learns frequent categories STRICTLY from train_df to eliminate leakage.
    Maps unseen categories in test_df to fill_value automatically.
    \"\"\"
    train_out = train_df.copy()
    test_out = test_df.copy()
    learned_mappings = {}
    
    n_train = len(train_df)
    
    for col in columns:
        # Calculate training frequencies
        freqs = train_df[col].value_counts(dropna=False) / n_train
        frequent_categories = set(freqs[freqs >= threshold].index)
        
        # Ensure NaN is not grouped into frequent unless explicitly handled
        if np.nan in frequent_categories:
            frequent_categories.remove(np.nan)
            
        learned_mappings[col] = frequent_categories
        
        # Apply to train: if not in frequent_categories, replace with fill_value
        train_out[col] = train_df[col].apply(lambda x: x if x in frequent_categories else fill_value)
        
        # Apply to test: if not in frequent_categories (including unseen test categories), replace with fill_value
        test_out[col] = test_df[col].apply(lambda x: x if x in frequent_categories else fill_value)
        
    return train_out, test_out, learned_mappings

# Demonstration on Train/Test Split
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    df_master.drop(columns=['default', 'customer_id']),
    df_master['default'],
    test_size=0.20,
    random_state=SEED,
    stratify=df_master['default']
)

target_cols_to_group = ['merchant_category', 'payment_method', 'occupation']

print("Before Rare Grouping (Training Set):")
for col in target_cols_to_group:
    print(f"  * {col:20s}: {X_train_raw[col].nunique()} unique categories")

X_train_grp, X_test_grp, rare_mappings = group_rare_categories(
    X_train_raw, X_test_raw, 
    columns=target_cols_to_group, 
    threshold=0.015,  # 1.5% threshold
    fill_value='Other'
)

print("\\nAfter Rare Grouping (Threshold = 1.5%):")
for col in target_cols_to_group:
    print(f"  * {col:20s}: {X_train_grp[col].nunique()} unique categories (Retained: {len(rare_mappings[col])} + 'Other')")
    
# Verification of Test Set Consistency
print("\\nTest Set Verification:")
for col in target_cols_to_group:
    unseen_in_test = set(X_test_grp[col].unique()) - (rare_mappings[col] | {'Other'})
    print(f"  * {col:20s}: Unseen categories remaining in Test = {len(unseen_in_test)}")
"""))

    # Cell 10: Before/After Visualization of Rare Categories
    cells.append(('code', """# Cell 6: Visualizing Distribution Before and After Rare Category Grouping
fig = plt.figure(figsize=(10, 5))
ax = fig.add_subplot(111)

# Raw Merchant Category top 25 distribution
raw_top25 = X_train_raw['merchant_category'].value_counts(normalize=True).head(25)
raw_top25.plot(kind='bar', ax=ax)
ax.set_title("Merchant Category Empirical Frequency Distribution (Long-Tail Decay)")
ax.set_xlabel("Merchant Category Code")
ax.set_ylabel("Empirical Frequency (Proportion)")
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# After grouping plot
fig = plt.figure(figsize=(10, 5))
ax = fig.add_subplot(111)
grp_dist = X_train_grp['merchant_category'].value_counts(normalize=True)
grp_dist.plot(kind='bar', ax=ax)
ax.set_title("Merchant Category Post Rare-Category Grouping (Consolidated 'Other' Bucket)")
ax.set_xlabel("Retained Categories + 'Other'")
ax.set_ylabel("Empirical Frequency (Proportion)")
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
"""))

    # Cell 11: Interpretation of Rare Grouping
    cells.append(('markdown', """### Interpretation of Rare Category Grouping Results

1. **Dimensionality Reduction**: In `merchant_category`, the number of distinct categories plummeted from 60 to 22. In `payment_method`, tiny categories like `Cheque` (<1%) were cleanly absorbed into `Other`.
2. **Noise Suppression**: By eliminating sparse categories that only fired on a handful of records, we eliminate high-variance splits in trees and unbounded log-odds in linear models.
3. **Inference Safety**: Any new merchant category appearing in next month's production transactions will automatically map to `Other` without throwing a `ValueError` or generating an all-zero vector."""))

    return cells
