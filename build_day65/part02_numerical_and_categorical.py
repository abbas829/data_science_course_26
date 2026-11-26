"""
part02_numerical_and_categorical.py
Chapters 4, 5 & 6 for Week 10 Day 65:
- Chapter 4: Numerical Feature Engineering
- Chapter 5: Categorical Feature Engineering
- Chapter 6: Date and Time Features
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 4: NUMERICAL FEATURE ENGINEERING
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 4: Numerical Feature Engineering

Raw physical measurements rarely represent the optimal form of information for machine learning algorithms. Linear models can only learn hyperplanes ($y = \mathbf{w}^T \mathbf{x} + b$). If the true phenomenon involves geometric proportions, physical density, or non-linear decay, the data scientist must engineer features that expose these structures explicitly.

### 4.1 Seven Core Numerical Feature Engineering Operations

1. **Ratios & Densities**:
   - `area_per_room = living_area / total_rooms` (Spaciousness index).
   - `baths_per_bed = bathrooms / np.maximum(bedrooms, 1)` (Luxury/convenience ratio).
   - *Denominator Safeguard*: Never compute raw ratios without handling zero or near-zero denominators. Always use `np.maximum(denom, epsilon)` or clip denominators to prevent infinite values (`np.inf`).
2. **Differences & Relative Deltas**:
   - `effective_age = sale_year - construction_year` (Actual physical age at sale time).
3. **Polynomial Expansions**:
   - `age_squared = property_age ** 2` (Captures non-linear aging: classic homes depreciate quickly at first, then stabilize or appreciate as historic antiques).
4. **Logarithmic & Power Transformations**:
   - `log_distance = np.log1p(distance_to_center)` (Compresses long right tails and captures exponential price decay away from the urban center).
5. **Multiplicative Interaction Terms**:
   - `area_x_condition = living_area * condition_score` (A 3,000 sq ft home in Excellent condition commands a much higher marginal price per square foot than a 3,000 sq ft home in Poor condition).

---

### 4.2 The 7-Point Engineering Feature Audit

For every engineered feature, we evaluate:
1. **Domain Motivation**: Why should this combination matter physically or economically?
2. **Mathematical Formula**: Clear mathematical representation.
3. **Robust Implementation**: Vectorized NumPy/pandas calculation.
4. **Data Assumptions**: Linearity, monotonicity, scale.
5. **Denominator / Boundary Risks**: Division by zero, negative values in logarithms, extreme outliers.
6. **Model Family Suitability**: Will this assist linear models, tree models, or both? (Ratios and interactions assist linear models dramatically; trees can approximate them but require deep splits).
7. **Empirical Validation**: Testing incremental performance gain on held-out validation data.

Let us build a custom, scikit-learn compatible transformer implementing these numerical features."""))

    # -------------------------------------------------------------------------
    # CODE CELL: NUMERICAL FEATURE TRANSFORMER
    # -------------------------------------------------------------------------
    cells.append(("code", r"""class NumericalFeatureEngineer(BaseEstimator, TransformerMixin):
    '''
    Custom scikit-learn transformer engineering domain ratios, non-linear terms,
    and interactions with defensive zero-denominator safeguards.
    '''
    def __init__(self, add_ratios: bool = True, add_polynomials: bool = True, add_log: bool = True):
        self.add_ratios = add_ratios
        self.add_polynomials = add_polynomials
        self.add_log = add_log
        
    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self
        
    def transform(self, X):
        # Assume X is a pandas DataFrame
        X_out = X.copy()
        
        # 1. Ratios with Zero-Denominator Safeguard
        if self.add_ratios:
            # Safe baths per bedroom: clip bedrooms to minimum of 1
            safe_beds = np.maximum(X_out['bedrooms'].values, 1.0)
            X_out['baths_per_bed'] = np.round(X_out['bathrooms'].values / safe_beds, 3)
            
            # Safe area per room: clip total_rooms to minimum of 1
            safe_rooms = np.maximum(X_out['total_rooms'].values, 1.0)
            X_out['area_per_room'] = np.round(X_out['living_area'].values / safe_rooms, 2)
            
        # 2. Non-linear Polynomials
        if self.add_polynomials:
            X_out['property_age_squared'] = np.round(X_out['property_age'].values ** 2, 1)
            X_out['living_area_squared'] = np.round(X_out['living_area'].values ** 2, 1)
            
        # 3. Logarithmic Transformations
        if self.add_log:
            # log1p handles distance >= 0 safely
            X_out['log_distance_to_center'] = np.round(np.log1p(X_out['distance_to_center'].values), 3)
            
        return X_out

# Test transformer on training data
num_engineer = NumericalFeatureEngineer()
df_train_engineered = num_engineer.fit_transform(X_train_clean)

print("Engineered Numerical Features Sample:")
print("=" * 80)
display(df_train_engineered[['living_area', 'bedrooms', 'bathrooms', 'baths_per_bed', 'area_per_room', 'property_age_squared', 'log_distance_to_center']].head(5))"""))

    # -------------------------------------------------------------------------
    # CHAPTER 5: CATEGORICAL FEATURE ENGINEERING
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 5: Categorical Feature Engineering

Categorical features represent discrete qualitative states. Algorithms cannot compute dot products with strings (`'Downtown'`); categories must be encoded numerically.

### 5.1 Categorical Encoding Architectures

1. **Nominal Variables (Unordered Categories)**:
   - Examples: `neighborhood` (`'Downtown'`, `'Suburban'`, `'Rural'`, `'Waterfront'`), `parking` (`'None'`, `'Street'`, `'Garage'`).
   - **Method**: **One-Hot Encoding** (`OneHotEncoder`). Creates $K-1$ binary indicators to prevent the **dummy variable trap** in linear models with an intercept.
   - *Unknown Category Handling*: Use `handle_unknown='ignore'` so that previously unseen categories at inference time are safely encoded as all zeroes rather than raising fatal runtime exceptions.
2. **Ordinal Variables (Inherently Ordered Scales)**:
   - Example: `property_condition` (`'Poor' < 'Fair' < 'Good' < 'Excellent'`).
   - **Method**: **Ordinal Integer Mapping** (`{'Poor': 1, 'Fair': 2, 'Good': 3, 'Excellent': 4}`).
   - Unlike nominal encoding, preserving order allows linear models to estimate a single monotonic slope parameter $\beta_{\text{cond}}$, drastically reducing degrees of freedom.
3. **High-Cardinality Categoricals & Target Encoding**:
   - If a categorical feature has hundreds of levels (e.g., zip codes), one-hot encoding creates hundreds of sparse columns.
   - **Target Encoding** replaces each category with the average target value $\bar{y}_c$ of that category.
   - *The Severe Leakage Trap*: Target encoding computed on the full dataset causes catastrophic target leakage. If used, it must be computed strictly via **out-of-fold cross-fitting** with Bayesian smoothing (m-estimate smoothing).

Let us implement ordinal mapping and one-hot encoding pipelines."""))

    # -------------------------------------------------------------------------
    # CODE CELL: CATEGORICAL ENCODING PIPELINES
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Define genuine ordinal mapping for property_condition
condition_mapping = {'Poor': 1, 'Fair': 2, 'Good': 3, 'Excellent': 4}

class CustomCategoricalMapper(BaseEstimator, TransformerMixin):
    '''Maps property condition to ordinal integer while preserving NaNs for imputation.'''
    def __init__(self, mapping: dict):
        self.mapping = mapping
        
    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self
        
    def transform(self, X):
        X_out = X.copy()
        if 'property_condition' in X_out.columns:
            X_out['condition_ordinal'] = X_out['property_condition'].map(self.mapping)
        return X_out

# Test Ordinal Mapping
cat_mapper = CustomCategoricalMapper(mapping=condition_mapping)
df_train_mapped = cat_mapper.fit_transform(df_train_engineered)

print("Ordinal Mapping for Property Condition:")
print("=" * 60)
print(df_train_mapped[['property_condition', 'condition_ordinal']].drop_duplicates())"""))

    # -------------------------------------------------------------------------
    # CHAPTER 6: DATE AND TIME FEATURES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 6: Date and Time Features

A raw timestamp (`2024-03-15 14:22:00`) cannot be passed directly into a regression estimator. Furthermore, treating month as a simple numeric integer ($1, 2, \dots, 12$) introduces severe mathematical distortion.

### 6.1 The Discontinuity Problem of Linear Months

In real estate, retail, and energy demand, seasonal patterns follow annual cycles.
- December (Month 12) and January (Month 1) are physically contiguous winter months separated by only a few days.
- In a linear model, a regressor $\beta \cdot \text{month}$ treats month 12 and month 1 as separated by **11 units**, the maximum possible distance in the feature space!

### 6.2 Cyclical Encoding via Sine and Cosine Transformations

To preserve the true topology of cyclical time, we project periodic features onto the 2D Cartesian unit circle using trigonometric transformations:

$$\text{month\_sin} = \sin\left( \frac{2 \pi \cdot \text{month}}{12} \right), \quad \text{month\_cos} = \cos\left( \frac{2 \pi \cdot \text{month}}{12} \right)$$

```
                           month_sin (+1.0) [April]
                                  ^
                                  |
            [Jan] *               |               * [July]
                  \               |               /
  month_cos (-1.0) +--------------+--------------+---> month_cos (+1.0) [Oct]
                  /               |               \
            [Dec] *               |               * [Sept]
                                  v
                           month_sin (-1.0) [Oct]
```

- In this 2D representation, the Euclidean distance between December ($\text{month}=12$) and January ($\text{month}=1$) is identical to the distance between May and June.
- Any linear combination of sine and cosine can represent an arbitrary phase shift and amplitude:
  $$A \sin(\omega t + \phi) = \beta_1 \sin(\omega t) + \beta_2 \cos(\omega t)$$

Let us implement date feature engineering and cyclical encoding."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DATE AND CYCLICAL ENCODING
    # -------------------------------------------------------------------------
    cells.append(("code", r"""class DateTimeFeatureEngineer(BaseEstimator, TransformerMixin):
    '''Extracts calendar components and cyclical sine/cosine encodings from timestamps.'''
    def __init__(self, date_column: str = 'sale_date'):
        self.date_column = date_column
        
    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self
        
    def transform(self, X):
        X_out = X.copy()
        if self.date_column in X_out.columns:
            dates = pd.to_datetime(X_out[self.date_column])
            X_out['sale_year'] = dates.dt.year
            X_out['sale_month'] = dates.dt.month
            X_out['sale_quarter'] = dates.dt.quarter
            X_out['sale_dayofweek'] = dates.dt.dayofweek
            
            # Days elapsed since benchmark reference date (captures macro time trend)
            ref_date = pd.Timestamp('2020-01-01')
            X_out['days_since_ref'] = (dates - ref_date).dt.days
            
            # Cyclical encoding for month
            X_out['month_sin'] = np.round(np.sin(2.0 * np.pi * dates.dt.month / 12.0), 4)
            X_out['month_cos'] = np.round(np.cos(2.0 * np.pi * dates.dt.month / 12.0), 4)
            
            # Drop raw date timestamp
            X_out = X_out.drop(columns=[self.date_column])
            
        return X_out

date_engineer = DateTimeFeatureEngineer(date_column='sale_date')
df_train_temporal = date_engineer.fit_transform(df_train_mapped)

# Plot Cyclical Encoding Topology
plt.figure()
plt.scatter(df_train_temporal['month_cos'], df_train_temporal['month_sin'], alpha=0.3)
for m in range(1, 13):
    angle = 2.0 * np.pi * m / 12.0
    plt.text(np.cos(angle) * 1.1, np.sin(angle) * 1.1, f'M{m}', ha='center', va='center')
plt.xlabel('Cosine Component (month_cos)')
plt.ylabel('Sine Component (month_sin)')
plt.title('Cyclical 2D Unit-Circle Encoding of Annual Months')
plt.xlim(-1.3, 1.3)
plt.ylim(-1.3, 1.3)
plt.gca().set_aspect('equal', adjustable='box')
plt.show()

print("Engineered Temporal Features Sample:")
print("=" * 80)
display(df_train_temporal[['sale_year', 'sale_month', 'month_sin', 'month_cos', 'days_since_ref']].head(5))"""))

    return cells
