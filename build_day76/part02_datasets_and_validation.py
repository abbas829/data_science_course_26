"""part02_datasets_and_validation.py
Sections 3, 4, and 5:
- Section 3: Generate Reference and Production-Like Data
- Section 4: Data Validation Fundamentals
- Section 5: Data Contracts and Feature Schemas
"""

def get_cells():
    cells = []

    # Section 3: Generate Reference and Production-Like Data
    cells.append(("markdown", """# SECTION 3 — Generate Reference and Production-Like Data

### 3.1 Controlled Synthetic Real Estate Valuation Dataset
To study the complete lifecycle, we generate four distinct, independent, and reproducible datasets for our real estate valuation system:
1. **Historical Training Dataset ($D_{\\text{train}}$):** Historical properties used to fit preprocessing transformations and train baseline/candidate estimators.
2. **Validation Dataset ($D_{\\text{val}}$):** Independent holdout used strictly for hyperparameter selection, candidate validation, and acceptance gate checks.
3. **Final Holdout Test Dataset ($D_{\\text{test}}$):** Strictly isolated final audit dataset, never used for model selection or acceptance tuning.
4. **Simulated Production Dataset ($D_{\\text{prod}}$):** Newly arrived streaming/batch records representing live production data, injected with realistic imperfections, missingness, and controlled distribution shifts.

#### Features and Target Specification:
- **Numerical Features:**
  - `area_sqft`: Continuous gross living area ($600 - 5500$ sqft).
  - `bedrooms`: Discrete count of bedrooms ($1 - 5$).
  - `bathrooms`: Discrete count of bathrooms ($1.0 - 5.0$).
  - `age_years`: Continuous structure age ($0 - 60$ years).
  - `distance_to_city_km`: Continuous distance to commercial center ($1.0 - 50.0$ km).
- **Categorical Features:**
  - `location`: Neighborhood classification (`Urban`, `Suburban`, `Rural`).
  - `property_type`: Structural type (`Single Family`, `Townhouse`, `Condo`).
- **Target:**
  - `price`: Continuous market transaction price in USD.
"""))

    # Section 3 Code: Data Generation
    cells.append(("code", '''# ==============================================================================
# SECTION 3: REPRODUCIBLE DATASET GENERATION
# ==============================================================================

def generate_property_records(
    n_samples: int,
    seed: int,
    area_mean: float = 2150.0,
    area_std: float = 580.0,
    age_max: float = 50.0,
    dist_scale: float = 12.0,
    loc_probs: list = [0.35, 0.45, 0.20],
    prop_probs: list = [0.55, 0.25, 0.20],
    price_noise_scale: float = 24000.0,
    loc_multipliers: dict = {"Urban": 1.25, "Suburban": 1.05, "Rural": 0.82},
    prop_multipliers: dict = {"Single Family": 1.15, "Townhouse": 1.00, "Condo": 0.88}
) -> pd.DataFrame:
    """Generate realistic property valuation data with non-linear relationships."""
    gen = np.random.default_rng(seed)
    
    area_sqft = gen.normal(loc=area_mean, scale=area_std, size=n_samples).clip(600, 6000).round(1)
    bedrooms = gen.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.05, 0.25, 0.45, 0.20, 0.05])
    bathrooms = (bedrooms * 0.7 + gen.choice([0.5, 1.0, 1.5], size=n_samples)).round().clip(1, 5)
    age_years = gen.uniform(0.0, age_max, size=n_samples).round(1)
    distance_to_city_km = gen.exponential(scale=dist_scale, size=n_samples).clip(1.0, 50.0).round(2)
    
    locations = gen.choice(["Urban", "Suburban", "Rural"], size=n_samples, p=loc_probs)
    property_types = gen.choice(["Single Family", "Townhouse", "Condo"], size=n_samples, p=prop_probs)
    
    # Ground-truth valuation equation
    base_price = (
        125_000
        + (area_sqft * 118)
        + (bedrooms * 21_000)
        + (bathrooms * 17_000)
        - (age_years * 1_450)
        - (distance_to_city_km * 2_200)
    )
    
    mult_factor = np.array([loc_multipliers[l] * prop_multipliers[p] for l, p in zip(locations, property_types)])
    noise = gen.normal(loc=0.0, scale=price_noise_scale, size=n_samples)
    price = (base_price * mult_factor + noise).clip(80_000, 1_300_000).round(-2)
    
    df = pd.DataFrame({
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age_years,
        "distance_to_city_km": distance_to_city_km,
        "location": locations,
        "property_type": property_types,
        "price": price
    })
    return df

# 1. Historical Training Data (1,500 samples)
df_train = generate_property_records(n_samples=1500, seed=42)

# 2. Validation Data for Model Selection & Acceptance (500 samples)
df_val = generate_property_records(n_samples=500, seed=101)

# 3. Final Holdout Test Data for Independent Audit (500 samples)
df_test = generate_property_records(n_samples=500, seed=202)

# 4. Simulated Live Production Data (600 samples) with Controlled Imperfections & Shift
# - Covariate Shift: Larger homes, more suburban/rural migration, slightly older homes
df_prod = generate_property_records(
    n_samples=600,
    seed=303,
    area_mean=2450.0, # Mean shifted +300 sqft
    dist_scale=16.0,  # Farther from city
    loc_probs=[0.20, 0.55, 0.25], # Suburban expansion
    price_noise_scale=28000.0
)

# Inject controlled production imperfections
prod_rng = np.random.default_rng(999)

# A. Realistic Missing Values (~3% in age, ~2% in location)
mask_null_age = prod_rng.random(len(df_prod)) < 0.03
df_prod.loc[mask_null_age, "age_years"] = np.nan

mask_null_loc = prod_rng.random(len(df_prod)) < 0.02
df_prod.loc[mask_null_loc, "location"] = np.nan

# B. Duplicate Records (5 duplicate rows)
df_prod = pd.concat([df_prod, df_prod.iloc[0:5]], ignore_index=True)

# C. Out-of-Range Boundary Anomaly (1 corrupt entry: negative age)
df_prod.loc[12, "age_years"] = -5.0

# D. Unexpected New Categorical Level (1 entry: 'Waterfront')
df_prod.loc[25, "location"] = "Waterfront"

# Save datasets to data directory
df_train.to_csv(DATA_DIR / "training_data.csv", index=False)
df_val.to_csv(DATA_DIR / "validation_data.csv", index=False)
df_test.to_csv(DATA_DIR / "holdout_test_data.csv", index=False)
df_prod.to_csv(DATA_DIR / "production_simulated_data.csv", index=False)

print(f"Training Set   : {df_train.shape[0]} rows, {df_train.shape[1]} columns")
print(f"Validation Set : {df_val.shape[0]} rows, {df_val.shape[1]} columns")
print(f"Holdout Test   : {df_test.shape[0]} rows, {df_test.shape[1]} columns")
print(f"Production Set : {df_prod.shape[0]} rows (injected with duplicates, nulls, anomalies)")
print(f"Price Range (Train) : ${df_train['price'].min():,.0f} - ${df_train['price'].max():,.0f}")
'''))

    # Section 4: Data Validation Fundamentals
    cells.append(("markdown", """# SECTION 4 — Data Validation Fundamentals

### 4.1 Why Data Validation Precedes Feature Engineering
In traditional software, bad inputs produce immediate syntax crashes. In machine learning, bad inputs produce **silent numerical failure**:
- A column missing from an input table might be skipped or cause downstream matrix dimensionality errors.
- Unconstrained negative ages or square footages lead to absurd valuations.
- A sudden spike in missing values degrades model accuracy without throwing an exception.

A production data-validation system must act as a **firewall** protecting the training and inference workflows.

### 4.2 Severity Taxonomy
- **INFO / NOTICE:** Minor event that requires no corrective action (e.g., extra ignored metadata columns).
- **WARNING:** Non-fatal anomaly within tolerable thresholds (e.g., missing values at 1.5% where imputer budget is 5.0%).
- **ERROR / VALIDATION FAILURE:** Schema violation or boundary breach that halts candidate training or quarantines an inference batch.
- **FATAL ERROR:** System corruption preventing execution (missing primary key, unreadable file format, empty dataset).
"""))

    # Section 4 Code: Validation Functions
    cells.append(("code", '''# ==============================================================================
# SECTION 4: REUSABLE DATA VALIDATION FUNCTIONS & REPORTING
# ==============================================================================

from typing import List, Dict, Tuple, Any

def validate_required_columns(data: pd.DataFrame, required_columns: List[str]) -> Tuple[bool, List[str]]:
    """Verify that all mandatory feature columns exist in the DataFrame."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, received {type(data).__name__}.")
    missing = set(required_columns) - set(data.columns)
    if missing:
        return False, [f"Missing required columns: {sorted(list(missing))}"]
    return True, []

def validate_missingness(data: pd.DataFrame, maximum_missing_fraction: float = 0.05) -> Tuple[bool, Dict[str, float]]:
    """Verify that missing-value percentages do not exceed the configured threshold."""
    null_fractions = data.isna().mean().to_dict()
    violations = {col: pct for col, pct in null_fractions.items() if pct > maximum_missing_fraction}
    passed = len(violations) == 0
    return passed, null_fractions

def validate_numeric_ranges(
    data: pd.DataFrame,
    allowed_ranges: Dict[str, Tuple[float, float]]
) -> Tuple[bool, Dict[str, int]]:
    """Audit continuous features for values violating physiological/domain boundaries."""
    violations = {}
    for col, (low, high) in allowed_ranges.items():
        if col in data.columns:
            # Audit valid non-null rows
            col_data = data[col].dropna()
            out_of_bounds = (col_data < low) | (col_data > high)
            count = int(out_of_bounds.sum())
            if count > 0:
                violations[col] = count
    passed = len(violations) == 0
    return passed, violations

def validate_categorical_domains(
    data: pd.DataFrame,
    allowed_categories: Dict[str, List[str]]
) -> Tuple[bool, Dict[str, List[str]]]:
    """Audit categorical features for unexpected, novel, or malformed levels."""
    unexpected = {}
    for col, valid_levels in allowed_categories.items():
        if col in data.columns:
            observed = set(data[col].dropna().unique())
            diff = observed - set(valid_levels)
            if diff:
                unexpected[col] = sorted(list(diff))
    passed = len(unexpected) == 0
    return passed, unexpected

def generate_data_validation_report(
    data: pd.DataFrame,
    required_cols: List[str],
    allowed_ranges: Dict[str, Tuple[float, float]],
    allowed_categories: Dict[str, List[str]],
    max_missing_pct: float = 0.05
) -> Dict[str, Any]:
    """Execute end-to-end data audit and return a structured JSON report."""
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": len(data),
        "total_columns": len(data.columns),
        "duplicate_rows": int(data.duplicated().sum()),
        "validation_passed": True,
        "checks": {}
    }
    
    # 1. Required Columns Check
    pass_cols, err_cols = validate_required_columns(data, required_cols)
    report["checks"]["required_columns"] = {"passed": pass_cols, "details": err_cols}
    if not pass_cols:
        report["validation_passed"] = False
        
    # 2. Missingness Check
    pass_null, null_rates = validate_missingness(data, max_missing_pct)
    report["checks"]["missingness"] = {"passed": pass_null, "rates": {k: round(v, 4) for k, v in null_rates.items()}}
    if not pass_null:
        report["validation_passed"] = False
        
    # 3. Numeric Ranges Check
    pass_ranges, range_errs = validate_numeric_ranges(data, allowed_ranges)
    report["checks"]["numeric_ranges"] = {"passed": pass_ranges, "violations": range_errs}
    if not pass_ranges:
        report["validation_passed"] = False
        
    # 4. Categorical Domains Check
    pass_cats, cat_errs = validate_categorical_domains(data, allowed_categories)
    report["checks"]["categorical_domains"] = {"passed": pass_cats, "unexpected": cat_errs}
    if not pass_cats:
        report["validation_passed"] = False
        
    return report

# ------------------------------------------------------------------------------
# Demonstration of Validation on Clean vs Corrupted Data
# ------------------------------------------------------------------------------
FEATURE_CONTRACT = [
    "area_sqft", "bedrooms", "bathrooms", "age_years",
    "distance_to_city_km", "location", "property_type"
]
ALLOWED_RANGES = {
    "area_sqft": (300.0, 10000.0),
    "bedrooms": (1, 10),
    "bathrooms": (1.0, 8.0),
    "age_years": (0.0, 150.0), # No negative ages!
    "distance_to_city_km": (0.1, 100.0)
}
ALLOWED_CATEGORIES = {
    "location": ["Urban", "Suburban", "Rural"],
    "property_type": ["Single Family", "Townhouse", "Condo"]
}

# Audit Clean Training Set
clean_report = generate_data_validation_report(
    df_train, FEATURE_CONTRACT + ["price"], ALLOWED_RANGES, ALLOWED_CATEGORIES
)
print("=" * 65)
print(f"TRAINING SET VALIDATION REPORT : Status = [{clean_report['validation_passed']}]")
print("=" * 65)
print(f"  Total Rows: {clean_report['total_rows']} | Duplicates: {clean_report['duplicate_rows']}")

# Audit Corrupted Production Batch
prod_report = generate_data_validation_report(
    df_prod, FEATURE_CONTRACT, ALLOWED_RANGES, ALLOWED_CATEGORIES
)
print("\\n" + "=" * 65)
print(f"PRODUCTION BATCH VALIDATION    : Status = [{prod_report['validation_passed']}]")
print("=" * 65)
print(f"  Duplicate Rows Found       : {prod_report['duplicate_rows']}")
print(f"  Range Violations           : {prod_report['checks']['numeric_ranges']['violations']}")
print(f"  Unexpected Categories      : {prod_report['checks']['categorical_domains']['unexpected']}")
print(f"  Overall Validation Gate    : [{'PASS' if prod_report['validation_passed'] else 'FAIL - QUARANTINE TRIGGERED'}]")

# Persist validation report
with open(REPORT_DIR / "data_validation_report.json", "w", encoding="utf-8") as f:
    json.dump(prod_report, f, indent=4)
'''))

    # Section 5: Data Contracts and Feature Schemas
    cells.append(("markdown", r"""# SECTION 5 — Data Contracts and Feature Schemas

### 5.1 What Is a Data Contract?
A **Data Contract** is an explicit, version-controlled agreement between upstream data producers (data engineers, backend developers, IoT devices) and downstream consumers (machine learning systems).

A complete Data Contract specifies:
1. **Schema Definition:** Exact column names and mandatory status.
2. **Type Semantics:** Exact mathematical data types (`float64`, `int32`, `string`).
3. **Physical Units:** Critical for preventing silent unit mismatches (e.g., `sqft` vs `sqm`, `km` vs `miles`).
4. **Boundary Invariants:** Permitted domain ranges and categorical cardinality.
5. **Evolution Rules:** SemVer-guided deprecation policies for breaking vs compatible changes.

---

### 5.2 The Danger of Silent Unit Mismatches
Consider a real estate service where the training data used **square feet** (`area_sqft`), but an upstream engineering team refactors an international client app to send area in **square meters** (`area_sqm`) without notifying the MLOps team.

$$1 \\text{ sq meter} \\approx 10.764 \\text{ sq feet}$$

A 200 sqm modern luxury apartment is passed into the model as `200.0`. The model interprets this as a tiny 200 sqft shack, predicting a valuation of \$85,000 instead of \$650,000! **No Python error is raised; the server returns HTTP 200 OK, but the business suffers catastrophic financial loss.**
"""))

    # Section 5 Code: Data Contract Specification & Unit Mismatch Demo
    cells.append(("code", '''# ==============================================================================
# SECTION 5: DATA CONTRACT ENFORCEMENT & UNIT MISMATCH DEMO
# ==============================================================================

# Define an explicit Data Contract configuration dictionary
DATA_CONTRACT_V1 = {
    "contract_name": "real_estate_valuation_contract",
    "contract_version": "1.0.0",
    "target": {
        "name": "price",
        "type": "float",
        "units": "USD",
        "min": 50000.0,
        "max": 2000000.0
    },
    "features": {
        "area_sqft": {"type": "float", "units": "square_feet", "min": 300.0, "max": 10000.0},
        "bedrooms": {"type": "int", "units": "count", "min": 1, "max": 10},
        "bathrooms": {"type": "float", "units": "count", "min": 1.0, "max": 8.0},
        "age_years": {"type": "float", "units": "years", "min": 0.0, "max": 150.0},
        "distance_to_city_km": {"type": "float", "units": "kilometers", "min": 0.1, "max": 100.0},
        "location": {"type": "categorical", "allowed": ["Urban", "Suburban", "Rural"]},
        "property_type": {"type": "categorical", "allowed": ["Single Family", "Townhouse", "Condo"]}
    }
}

# Save Data Contract to metadata directory
with open(METADATA_DIR / "data_contract_v1.json", "w", encoding="utf-8") as f:
    json.dump(DATA_CONTRACT_V1, f, indent=4)

print(f"Data Contract v1.0.0 persisted to: {(METADATA_DIR / 'data_contract_v1.json').resolve()}")

# ------------------------------------------------------------------------------
# Demonstration: Silent Unit Mismatch Failure vs Contract Interception
# ------------------------------------------------------------------------------
# Simulating an incoming payload from a European client in square meters:
sample_european_property = pd.DataFrame([{
    "area_sqft": 220.0, # Client sent 220 SQ METERS (~2,368 sqft), but labeled it area_sqft!
    "bedrooms": 3,
    "bathrooms": 2.0,
    "age_years": 5.0,
    "distance_to_city_km": 10.0,
    "location": "Suburban",
    "property_type": "Single Family"
}])

# Contract boundary check detects that 220 is outside the allowable residential range
pass_range, violations = validate_numeric_ranges(sample_european_property, {"area_sqft": (300.0, 10000.0)})

print("\\nUnit Mismatch Audit Simulation:")
print(f"  Incoming Value     : {sample_european_property['area_sqft'].iloc[0]} units")
print(f"  Allowed Range      : [300.0, 10000.0] square feet")
print(f"  Contract Status    : [{'PASSED' if pass_range else 'REJECTED BY CONTRACT GUARDIAN'}]")
if not pass_range:
    print(f"  Violation Details  : {violations} (Prevented absurd valuation!)")
'''))

    return cells
