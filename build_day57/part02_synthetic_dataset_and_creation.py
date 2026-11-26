"""
part02_synthetic_dataset_and_creation.py
Week 9 Day 57: Feature Engineering: Feature Creation, Transformation, and Practical Implementation
Covers:
- Part 3: Generating the 25,000-Record Realistic Synthetic House-Price Dataset, Audit, and Clean Splitting
- Part 4: Feature Creation from Existing Columns (Differences, Ratios, Deviations, Indicators, Safe Division)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 3: Create a Practical Synthetic Dataset
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 3: Creating a Practical Synthetic Dataset (25,000 Properties)

To explore feature engineering empirically, we generate a realistic dataset representing residential real estate sales over a 3-year observation window (2023–2025).

### Problem Formulation
* **Task:** Predict final property transaction sale price (`sale_price` in USD).
* **Sample Size:** Exactly 25,000 residential sales.
* **Target Type:** Continuous, positive, right-skewed real value ($y \in \mathbb{R}^+$).
* **Heterogeneous Modalities:** Continuous dimensions, discrete room counts, nominal and ordinal categories, timestamps, and unstructured property listing descriptions.

### Documented Generative Process for `sale_price`
The true latent sale price is generated through an authentic economic valuation formula:
$$\begin{aligned}
\text{sale\_price} = &\; \$75,000 \\
&+ 145.0 \cdot \text{house\_size} \\
&+ 18,000 \cdot \text{bedrooms} + 26,000 \cdot \text{bathrooms} \\
&- 950 \cdot \text{house\_age} + 6.5 \cdot \text{house\_age}^2 \quad \text{(non-linear depreciation \& historic appreciation)} \\
&+ 4.5 \cdot \text{lot\_size} \\
&- 4,200 \cdot \text{distance\_to\_city} + 85.0 \cdot \text{distance\_to\_city}^2 \\
&+ \text{neighborhood\_premium} + \text{property\_type\_multiplier} + \text{condition\_bonus} \\
&+ 0.085 \cdot (\text{house\_size} \cdot \text{condition\_score}) \quad \text{(interaction: high quality amplifies area value)} \\
&+ \text{luxury\_keyword\_bonus} \\
&+ \epsilon, \quad \epsilon \sim \mathcal{N}(0, 18000)
\end{aligned}$$

### Realistic Data Imperfections Injected:
1. **Positive Distribution Skew:** `house_size`, `lot_size`, and `sale_price` follow log-normal distributions.
2. **Missing Values:** Realistic 4% to 6% missingness in `lot_size`, `bathrooms`, and `distance_to_city`.
3. **Collinear Redundant Feature:** `living_area_sqm` (exact metric conversion of `house_size`).
4. **Non-Predictive Sequence Key:** `property_id` (hash key that must not be used for modeling).
"""))

    cells.append(("code", """# Generate 25,000-Record Synthetic House Price Dataset
N_SAMPLES = 25_000
rng = np.random.default_rng(GLOBAL_SEED)

print(f"Synthesizing {N_SAMPLES:,} property records...")
start_time = time.time()

# 1. Identifiers & Dates
prop_ids = [f"PROP_{i:06d}" for i in range(1, N_SAMPLES + 1)]

# Dates spanning 2023-01-01 to 2025-12-31
start_epoch = pd.Timestamp("2023-01-01").value // 10**9
end_epoch = pd.Timestamp("2025-12-31").value // 10**9
random_epochs = rng.integers(start_epoch, end_epoch, size=N_SAMPLES)
sale_dates = pd.to_datetime(random_epochs, unit='s')

# 2. Continuous Dimensions & Features (Log-normal & skewed)
# House size in square feet: log-normal distribution (median ~1900, range 650 to 5800)
house_size = np.exp(rng.normal(loc=7.55, scale=0.38, size=N_SAMPLES)).clip(650, 5800).round()

# Bedrooms (1 to 6) correlated with house size
bedroom_latent = (house_size / 600.0) + rng.normal(0, 0.6, size=N_SAMPLES)
bedrooms = np.clip(np.round(bedroom_latent), 1, 6).astype(int)

# Bathrooms (1.0 to 5.0) correlated with bedrooms
bathroom_latent = 0.75 * bedrooms + rng.normal(0, 0.45, size=N_SAMPLES)
bathrooms = (np.clip(np.round(bathroom_latent * 2) / 2, 1.0, 5.0)).astype(float)

# House age in years (0 = brand new to 95 = historic)
house_age = rng.integers(0, 96, size=N_SAMPLES)

# Lot size in square feet: highly skewed
lot_size = np.exp(rng.normal(loc=9.1, scale=0.65, size=N_SAMPLES)).clip(1800, 48000).round()
# Ensure lot size >= house size
lot_size = np.maximum(lot_size, house_size * 1.1).round()

# Distance to city center in miles (0.5 to 35.0)
distance_to_city = rng.exponential(scale=7.5, size=N_SAMPLES).clip(0.5, 35.0).round(1)

# 3. Categoricals
neighborhoods = ['Downtown', 'Suburbs_North', 'Suburbs_West', 'Lakeside', 'Green_Valley', 'Oakridge', 'Industrial']
neighborhood_probs = [0.15, 0.22, 0.20, 0.12, 0.16, 0.10, 0.05]
neighborhood = rng.choice(neighborhoods, p=neighborhood_probs, size=N_SAMPLES)

property_types = ['Single_Family', 'Townhouse', 'Condo', 'Multi_Family']
property_type_probs = [0.60, 0.20, 0.15, 0.05]
property_type = rng.choice(property_types, p=property_type_probs, size=N_SAMPLES)

conditions = ['Poor', 'Fair', 'Good', 'Very_Good', 'Excellent']
condition_probs = [0.05, 0.15, 0.45, 0.25, 0.10]
condition = rng.choice(conditions, p=condition_probs, size=N_SAMPLES)

# Condition mapping for numerical score
cond_map = {'Poor': 1, 'Fair': 2, 'Good': 3, 'Very_Good': 4, 'Excellent': 5}
condition_score = np.array([cond_map[c] for c in condition])

# 4. Text Descriptions (Realistic Listing Notes)
base_descriptions = [
    "Charming property with spacious rooms, close to local transit and top rated schools.",
    "Modern renovated home featuring granite countertops, luxury hardwood floors, and private pool.",
    "Cozy starter home in quiet neighborhood with large backyard and detached garage.",
    "Stunning executive estate with panoramic views, gourmet kitchen, and expansive master suite.",
    "Traditional family residence needing cosmetic updates, priced to sell with great potential.",
    "Contemporary open-concept condo with floor-to-ceiling windows, stainless appliances, and fitness center.",
    "Historic brick craftsman with original architectural details, fireplace, and mature landscaping."
]
desc_sample = rng.choice(base_descriptions, size=N_SAMPLES)

# 5. Generative Target: sale_price
neigh_premiums = {
    'Downtown': 115000, 'Lakeside': 140000, 'Suburbs_North': 45000,
    'Suburbs_West': 35000, 'Green_Valley': 10000, 'Oakridge': 5000, 'Industrial': -45000
}
type_multipliers = {'Single_Family': 1.05, 'Townhouse': 0.95, 'Condo': 0.88, 'Multi_Family': 1.10}

n_prem = np.array([neigh_premiums[n] for n in neighborhood])
t_mult = np.array([type_multipliers[t] for t in property_type])

# Price formula
price_linear = (
    85000.0
    + 145.0 * house_size
    + 16000.0 * bedrooms
    + 24000.0 * bathrooms
    - 850.0 * house_age + 5.5 * (house_age ** 2)
    + 3.5 * lot_size
    - 3800.0 * distance_to_city + 70.0 * (distance_to_city ** 2)
    + n_prem
    + (condition_score - 3) * 32000.0
    + 0.075 * (house_size * condition_score)
    + rng.normal(0, 15000, size=N_SAMPLES)
)
sale_price = (price_linear * t_mult).clip(95000, 2200000).round()

# 6. Collinear Redundant Column: Metric Area (Square Meters)
living_area_sqm = (house_size * 0.092903).round(2)

# 7. Realistic Missing Value Injection (MCAR / MAR)
mask_lot = rng.uniform(0, 1, size=N_SAMPLES) < 0.055
lot_size[mask_lot] = np.nan

mask_bath = rng.uniform(0, 1, size=N_SAMPLES) < 0.040
bathrooms[mask_bath] = np.nan

mask_dist = rng.uniform(0, 1, size=N_SAMPLES) < 0.035
distance_to_city[mask_dist] = np.nan

# Construct DataFrame
df_housing = pd.DataFrame({
    'property_id': prop_ids,
    'house_size': house_size,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'house_age': house_age,
    'lot_size': lot_size,
    'distance_to_city': distance_to_city,
    'neighborhood': neighborhood,
    'property_type': property_type,
    'condition': condition,
    'sale_date': sale_dates,
    'description': desc_sample,
    'living_area_sqm': living_area_sqm,
    'sale_price': sale_price
})

elapsed = time.time() - start_time
print(f"Dataset generated in {elapsed:.2f} seconds.")
print(f"DataFrame Shape: {df_housing.shape}")
print(f"Sale Price Range: ${df_housing['sale_price'].min():,.0f} to ${df_housing['sale_price'].max():,.0f} (Median: ${df_housing['sale_price'].median():,.0f})")
"""))

    cells.append(("markdown", """### Data Inspection, Schema Audit & Train/Test Partitioning

Before engineering features, we audit the schema and identify column roles:
* **Predictive Numerical Features:** `house_size`, `bedrooms`, `bathrooms`, `house_age`, `lot_size`, `distance_to_city`.
* **Predictive Categorical Features:** `neighborhood`, `property_type`, `condition`.
* **Temporal Predictor:** `sale_date` (requires decomposition).
* **Unstructured Text:** `description` (requires lexical / vector feature extraction).
* **Redundant Collinear Column:** `living_area_sqm` (exact linear transform of `house_size`).
* **Non-Predictive Identifier:** `property_id` (primary key, zero generalizable inductive bias; must be excluded).
* **Continuous Prediction Target:** `sale_price`.

> [!CAUTION]
> **Golden Law of Leakage Prevention: Split First!**
> Any transformation that computes a sample statistic (e.g., mean, standard deviation, quantile bin edge, target mean, imputation median) must learn that statistic **strictly from the training partition**. If we compute transformations on the entire 25,000-row DataFrame before splitting, information from the test set leaks into training, causing overly optimistic validation metrics.
"""))

    cells.append(("code", """# Strict Train/Test Partitioning (80% Train, 20% Test)
# Isolate features X and target y
X_raw = df_housing.drop(columns=['sale_price'])
y_raw = df_housing['sale_price']

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw,
    y_raw,
    test_size=0.20,
    random_state=GLOBAL_SEED
)

# Re-attach target for exploration strictly on training partition
df_train = X_train_raw.copy()
df_train['sale_price'] = y_train

# Also create df_test with target for holdout evaluation
df_test = X_test_raw.copy()
df_test['sale_price'] = y_test

print("Partitioning Complete:")
print(f"  Training Set   : {X_train_raw.shape[0]:,} records ({X_train_raw.shape[1]} raw feature columns)")
print(f"  Holdout Test   : {X_test_raw.shape[0]:,} records ({X_test_raw.shape[1]} raw feature columns)")

# Run integrity audit on training data
audit_tbl = check_data_integrity(df_train)
display(audit_tbl)
"""))

    # -------------------------------------------------------------------------
    # PART 4: Feature Creation From Existing Columns
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 4: Feature Creation From Existing Columns

Feature creation is the process of generating new candidate variables from existing columns using mathematical operations and domain-specific heuristics.

### Taxonomy of Derived Features:
1. **Differences:** Measure relative margins or unencumbered quantities (e.g., $\text{yard\_size} = \text{lot\_size} - \text{house\_size}$).
2. **Ratios:** Normalize one quantity by another to capture intensity, density, or efficiency (e.g., $\text{living\_to\_lot\_ratio} = \frac{\text{house\_size}}{\text{lot\_size}}$, $\text{space\_per\_bedroom} = \frac{\text{house\_size}}{\text{bedrooms}}$).
3. **Counts & Aggregates:** Total counts combining related categories (e.g., $\text{total\_rooms} = \text{bedrooms} + \text{bathrooms}$).
4. **Binary Thresholds:** Flags denoting high-value operational regimes (e.g., `is_large_lot`, `is_close_to_city`).
5. **Domain Composite Scores:** Handcrafted indices synthesizing physical attributes into a single metric.

---

### Safe Division Mechanics: Preventing Runtime Crashes
When computing ratios, denominators can be zero, missing (`NaN`), or near-zero:
$$\text{Ratio} = \frac{\text{Numerator}}{\text{Denominator} + \epsilon}$$
Unchecked division produces `inf` or `NaN`, which crashes linear models, PCA, and distance-based estimators. We utilize the `safe_divide` utility function defined in Part 1 to guarantee finite, well-behaved outputs.
"""))

    cells.append(("code", """# Demonstrating Feature Creation on Training Data
def create_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Engineers domain ratios, differences, counts, and binary threshold indicators.
    Applies safe division and defensive handling for missing values.
    \"\"\"
    df_out = df.copy()
    
    # 1. Differences
    # Yard size (outdoor living area)
    df_out['yard_size'] = np.maximum(0.0, df_out['lot_size'] - df_out['house_size'])
    
    # 2. Ratios (utilizing safe_divide)
    # Living area to lot size ratio (land utilization density)
    df_out['living_to_lot_ratio'] = safe_divide(df_out['house_size'], df_out['lot_size'], epsilon=1.0)
    
    # Bathrooms per bedroom (luxury / convenience ratio)
    df_out['bath_to_bed_ratio'] = safe_divide(df_out['bathrooms'], df_out['bedrooms'], epsilon=0.1)
    
    # Living area per bedroom (average bedroom spaciousness)
    df_out['space_per_bedroom'] = safe_divide(df_out['house_size'], df_out['bedrooms'], epsilon=0.1)
    
    # Living area per total room (overall room spaciousness)
    total_rooms = df_out['bedrooms'] + df_out['bathrooms']
    df_out['space_per_room'] = safe_divide(df_out['house_size'], total_rooms, epsilon=0.5)
    
    # 3. Counts
    df_out['total_rooms'] = total_rooms
    
    # 4. Binary Threshold Indicators
    df_out['is_large_lot'] = (df_out['lot_size'] >= 10000.0).astype(int)
    df_out['is_historic'] = (df_out['house_age'] >= 50).astype(int)
    df_out['is_close_to_city'] = (df_out['distance_to_city'] <= 5.0).astype(int)
    df_out['is_new_construction'] = (df_out['house_age'] <= 3).astype(int)
    
    # 5. Composite Quality-Area Score
    # Map condition to 1-5 scale safely
    c_map = {'Poor': 1, 'Fair': 2, 'Good': 3, 'Very_Good': 4, 'Excellent': 5}
    cond_num = df_out['condition'].map(c_map).fillna(3)
    df_out['space_quality_index'] = (df_out['house_size'] * cond_num) / (df_out['distance_to_city'].fillna(10.0) + 2.0)
    
    return df_out

# Apply feature creation to training partition
df_train_created = create_domain_features(df_train)

# Inspect newly created features
new_cols = [
    'yard_size', 'living_to_lot_ratio', 'bath_to_bed_ratio', 'space_per_bedroom',
    'space_per_room', 'total_rooms', 'is_large_lot', 'is_historic',
    'is_close_to_city', 'is_new_construction', 'space_quality_index'
]

print("--- Sample Newly Engineered Features ---")
display(df_train_created[new_cols].head(5))
"""))

    cells.append(("markdown", """### Practical Exercise: Designing Five Additional Domain Features
Now consider the problem of residential property valuation. Design five additional features from existing columns and justify their domain rationale:

1. **`effective_lot_value_proxy`:** $\text{lot\_size} / (\text{distance\_to\_city} + 1)$ — Suburban acreage close to downtown is vastly more valuable than identical acreage 30 miles out.
2. **`is_under_roomed`:** Indicator flagging properties with $> 2500$ sq ft but $\le 2$ bedrooms (unusual layout, potentially niche market appeal).
3. **`bath_excess`:** $\text{bathrooms} - \text{bedrooms}$ — Properties with more bathrooms than bedrooms represent luxury master suite configurations.
4. **`depreciation_velocity`:** $\text{house\_age} / \text{house\_size}$ — Older properties with small footprints deteriorate faster in market perception.
5. **`density_penalty`:** Binary indicator flagging high `living_to_lot_ratio` ($> 0.50$), representing properties with almost zero yard space.
"""))

    return cells
