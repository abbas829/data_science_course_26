"""
part01_fundamentals_and_dataset.py
Chapters 1, 2 & 3 for Week 10 Day 65:
- Chapter 1: The Role of Features in Machine Learning
- Chapter 2: Synthetic Dataset and Data-Generating Process
- Chapter 3: Data Leakage and Feature Availability
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # NOTEBOOK TITLE & CHAPTER 1 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Week 10 Day 65 — Feature Selection, Feature Engineering, and Multicollinearity-Aware Modeling

## Course Context & Learning Objectives

Welcome to **Week 10, Day 65** of the Data Science and Machine Learning Curriculum. Over the previous lessons, we established mathematical foundations in multiple linear regression, residual diagnostics, cross-validation architectures, and regularized estimation (Ridge, Lasso, Elastic Net) with the bias–variance trade-off.

Now, we address what is arguably the single most impactful activity in applied predictive modeling: **Feature Engineering, Multicollinearity Diagnosis, and Feature Selection**.

In real-world data science, algorithms do not see reality; they see only the **features** we provide to represent reality. As Pedro Domingos noted in *A Few Useful Things to Know about Machine Learning*:
> *"At the end of the day, some machine learning projects succeed and some fail. What makes the difference? Easily the most important factor is the features used."*

However, naive feature engineering frequently introduces severe production failure modes:
1. **The Curse of Dimensionality & Redundancy**: Generating dozens of ratios, polynomials, and one-hot encodings without disciplined pruning creates severe multicollinearity, exploding coefficient variance and degrading generalization.
2. **Data Leakage in Feature Pipelines**: Preprocessing, target-encoding, or selecting features on the full dataset before splitting leaks holdout distribution signatures, creating optimistically biased validation scores that collapse in production.
3. **Prediction-Time Unavailability**: Incorporating variables that are statistically predictive but operationally unavailable when predictions must be made (e.g., post-sale deed taxes used to predict property listing prices).
4. **Instability in Feature Selection**: Correlated predictors cause greedy selection algorithms (Lasso, RFE) to select different features across bootstrap folds, misleading stakeholders about feature importance.

---

### Core Learning Outcomes

By completing this notebook, you will master:
1. **The Feature Hierarchy**: Distinguish raw features, derived features, transformed features, extracted features, metadata, identifiers, and prediction targets.
2. **Leakage-Safe Feature Engineering**: Construct ratios, interactions, polynomial terms, date-time features, and cyclical sine/cosine encodings with zero denominator handling and strict fold isolation.
3. **Multicollinearity Diagnostics**: Quantify linear dependence using correlation heatmaps, Variance Inflation Factors (VIF), and design matrix condition numbers ($\kappa$).
4. **Filter, Wrapper & Embedded Selection**: Implement and contrast `VarianceThreshold`, `mutual_info_regression`, `RFE` / `RFECV`, `SelectFromModel`, and regularized penalties inside `Pipeline`.
5. **Feature Selection Stability**: Quantify selection variance across bootstrap resamples to identify robust core predictors vs. arbitrary collinear substitutes.
6. **Production Capstone Execution**: Build an end-to-end 23-step house-price engineering and selection workflow on a 4,000-record dataset with known data-generating mechanics and produce an executive-ready model report.

---

# Chapter 1: The Role of Features in Machine Learning

### 1.1 The Anatomy of Data Representations

A **feature** is an individual measurable property or characteristic of a phenomenon being observed. In tabular machine learning, features correspond to columns in a design matrix $\mathbf{X} \in \mathbb{R}^{n \times p}$.

We must rigorously delineate the distinct roles of columns in enterprise datasets:

| Column Category | Definition | Example in Housing | Safe for Model Training? |
| :--- | :--- | :--- | :--- |
| **Raw Features** | Direct observational attributes recorded at the source without alteration. | `living_area`, `bedrooms`, `zip_code` | Yes (after validation & scaling). |
| **Derived Features** | New variables computed by combining or transforming raw features via domain logic. | `area_per_bedroom = living_area / bedrooms` | **Yes** (high predictive value). |
| **Transformed Features** | Mathematical functions applied to alter scale, shape, or distribution. | `log(living_area)`, `StandardScaler(x)` | **Yes** (must fit only on train). |
| **Selected Features** | The subset of candidate predictors chosen by an algorithm or domain expert. | Top 12 features chosen via RFECV | **Yes** (reduces variance). |
| **Extracted Features** | Low-dimensional orthogonal projections of the original feature space. | Principal Components (PCA 1, 2) | Yes (sacrifices interpretability). |
| **Identifiers (IDs)** | Unique database primary keys assigned arbitrarily to index records. | `property_id = 948102` | **STRICTLY FORBIDDEN** (overfitting trap). |
| **Metadata** | Operational tracking data about system logging, extract times, or ETL batch IDs. | `etl_batch_timestamp`, `scraper_ip` | **STRICTLY FORBIDDEN** (spurious signal). |
| **Leaked Features** | Variables generated during or after the target event that contain future signal. | `deed_recording_tax_paid` | **STRICTLY FORBIDDEN** (target leakage). |

---

### 1.2 Distinguishing Five Core Data-Shaping Operations

Junior practitioners often conflate feature engineering, selection, extraction, dimensionality reduction, and regularization:

```mermaid
flowchart TD
    A["Raw Raw Data (X_raw)"] --> B["1. Feature Engineering"]
    B -->|"Ratios, Interactions, Date/Time, Encodings"| C["Expanded Feature Space (X_expanded)"]
    C --> D["2. Feature Selection (Filter / Wrapper / Embedded)"]
    C --> E["3. Feature Extraction (PCA / SVD)"]
    D -->|"Pruned Feature Subset (Original Columns)"| F["Model Training with Regularization (Ridge / Lasso)"]
    E -->|"Projected Components (Orthogonal Subspace)"| F
```

1. **Feature Engineering**: Creating *new*, domain-inspired representations from existing raw data to expose non-linear relationships or physical laws to simpler algorithms.
2. **Feature Selection**: Choosing a *subset* of the existing features without altering their original physical identities, preserving direct human interpretability.
3. **Feature Extraction**: Constructing *entirely new* linear or non-linear combinations of features (e.g., PCA, t-SNE) that capture maximal variance or manifold structure, discarding original variable semantics.
4. **Dimensionality Reduction**: The umbrella term encompassing both feature selection and feature extraction to map $\mathbb{R}^p \to \mathbb{R}^k$ where $k \ll p$.
5. **Regularization**: Applying mathematical penalties ($\|\boldsymbol{\beta}\|_2^2$, $\|\boldsymbol{\beta}\|_1$) during parameter optimization to shrink weights or induce sparsity *without* explicitly deleting feature columns prior to fitting.

---

### 1.3 The Myth of "More Features Is Always Better"

Adding features to a machine learning model is subject to diminishing returns and severe operational penalties:

```
Predictive Value
      ^                 Optimal Feature Count
      |                         |
      |                     * * * *
      |                   *         *  Overfitting & Multicollinearity
      |                 *             *
      |               *                 *  Curse of Dimensionality
      |             *                     *
      |            *                       v
      +---------------------------------------------> Feature Count (p)
           Low Bias                    High Variance & Latency
```

- **Curse of Dimensionality**: In high-dimensional spaces ($p \gg 1$), volume grows exponentially, data becomes extremely sparse, and Euclidean distances between points converge to uniformity.
- **Multicollinearity Explosion**: Adding correlated derived features inflates parameter standard errors, causing linear models to become unstable.
- **Inference Latency & Maintenance**: Each additional feature increases upstream ETL failure points, API payload sizes, and real-time inference latency.

Let us initialize our Python environment and configure reproducibility seeds."""))

    # -------------------------------------------------------------------------
    # CODE CELL: ENVIRONMENT SETUP
    # -------------------------------------------------------------------------
    cells.append(("code", r"""import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_regression,
    mutual_info_regression,
    RFE,
    RFECV,
    SelectFromModel
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Optional statsmodels import for VIF
try:
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

rng = np.random.default_rng(42)
RANDOM_STATE = 42

print("Environment Initialized Successfully:")
print(f"  Python Version      : {sys.version.split()[0]}")
print(f"  NumPy Version       : {np.__version__}")
print(f"  pandas Version      : {pd.__version__}")
print(f"  scikit-learn Version: {sklearn.__version__}")
print(f"  Statsmodels Available: {HAS_STATSMODELS}")
print(f"  Random Seed Config  : PCG64 rng(42), random_state=42")"""))

    # -------------------------------------------------------------------------
    # CHAPTER 2 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 2: Synthetic Dataset and Data-Generating Process

To study feature selection, multicollinearity, and leakage with scientific rigor, we construct an authentic synthetic dataset where the **true underlying Data-Generating Process (DGP)** is mathematically documented.

### 2.1 The Data-Generating Mathematical Formulation

Our dataset consists of $N = 4,000$ residential housing transactions. The true target sale price $y$ is determined by the following structural equation:

$$\begin{aligned}
y = &\; 135,000 \\
&+ 120.0 \cdot \text{living\_area} - 0.006 \cdot (\text{living\_area})^2 \\
&+ 10,000 \cdot \text{bedrooms} + 15,000 \cdot \text{bathrooms} \\
&- 950.0 \cdot \text{property\_age} + 6.0 \cdot (\text{property\_age})^2 \\
&- 38,000 \cdot \ln(1 + \text{distance\_to\_center}) \\
&+ \text{Condition\_Premium}(\text{condition}) \\
&+ \text{Parking\_Premium}(\text{parking}) \\
&+ \text{Neighborhood\_Multiplier}(\text{neighborhood}) \\
&+ 30.0 \cdot (\text{living\_area} \cdot (\text{Neighborhood\_Factor} - 1.0)) \\
&+ \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma_i^2)
\end{aligned}$$

#### Deliberately Injected Complexities:
1. **Redundant Columns**:
   - `living_area_sqm` = `living_area` $\times 0.092903$ (Perfect linear dependence, $r = 1.0$).
   - `construction_year` = $2024 - \text{property\_age}$ (Perfect collinearity with age, $r = -1.0$).
   - `total_rooms` = $\text{bedrooms} + \text{bathrooms} + \text{noise}$ (High multicollinearity, $r > 0.85$).
   - `sqft_tax_proxy` = $\text{living\_area} + \mathcal{N}(0, 20)$ (Near-perfect proxy collinearity, $r = 0.998$).
2. **Irrelevant Noise Features**:
   - `noise_lottery_draw` $\sim \text{Uniform}(1, 100)$ (Pure independent noise).
   - `noise_seller_fav_color` $\in \{\text{'Red'}, \text{'Blue'}, \text{'Green'}\}$ (Pure categorical noise).
   - `noise_ambient_decibels` $\sim \mathcal{N}(55, 8)$ (Pure continuous noise).
3. **Identifier Trap**:
   - `property_id` = Unique integer ID ($100,001$ to $104,000$) simulating database primary keys.
4. **Leakage Columns**:
   - `post_sale_deed_recording_tax` = $0.015 \cdot y + \mathcal{N}(0, 50)$ (Severe target leakage).
5. **Controlled Missingness**:
   - $3.5\%$ missing values in `property_condition` and $2.5\%$ in `parking`.

Let us generate this dataset and construct a complete Data Dictionary."""))

    # -------------------------------------------------------------------------
    # CODE CELL: DATASET GENERATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""def generate_enterprise_housing_dataset(n_samples: int = 4000, random_seed: int = 42) -> pd.DataFrame:
    '''
    Generates a 4,000-sample housing dataset with known non-linearities, interactions,
    redundant collinear columns, irrelevant noise, identifiers, and leaked variables.
    '''
    local_rng = np.random.default_rng(random_seed)
    
    # 1. Base Independent Predictors
    living_area = np.clip(local_rng.gamma(shape=9.0, scale=200.0, size=n_samples), 600.0, 5500.0)
    bedrooms = np.clip(np.round(living_area / 550.0 + local_rng.normal(0, 0.6, size=n_samples)), 1, 6).astype(int)
    bathrooms = np.clip(np.round(living_area / 800.0 + local_rng.normal(0, 0.4, size=n_samples) * 0.5) * 0.5 + 1.0, 1.0, 5.0)
    property_age = local_rng.uniform(0.0, 80.0, size=n_samples)
    distance_to_center = np.clip(local_rng.exponential(scale=8.0, size=n_samples) + 0.5, 0.5, 40.0)
    
    neighborhoods = local_rng.choice(['Downtown', 'Suburban', 'Rural', 'Waterfront'], size=n_samples, p=[0.25, 0.50, 0.15, 0.10])
    conditions = local_rng.choice(['Poor', 'Fair', 'Good', 'Excellent'], size=n_samples, p=[0.10, 0.30, 0.45, 0.15])
    parking = local_rng.choice(['None', 'Street', 'Garage'], size=n_samples, p=[0.15, 0.35, 0.50])
    
    # Generate Transaction Date (2020 to 2024)
    start_timestamp = pd.Timestamp('2020-01-01').value // 10**9
    end_timestamp = pd.Timestamp('2024-12-31').value // 10**9
    random_timestamps = local_rng.integers(start_timestamp, end_timestamp, size=n_samples)
    sale_date = pd.to_datetime(random_timestamps, unit='s')
    
    # 2. Mathematical Target Construction (Known DGP)
    base_price = 135000.0
    area_effect = 120.0 * living_area - 0.006 * (living_area ** 2)
    room_effect = bedrooms * 10000.0 + bathrooms * 15000.0
    age_effect = -950.0 * property_age + 6.0 * (property_age ** 2)
    dist_effect = -38000.0 * np.log1p(distance_to_center)
    
    neigh_mult = {'Downtown': 1.35, 'Waterfront': 1.65, 'Suburban': 1.00, 'Rural': 0.75}
    cond_add = {'Poor': -35000.0, 'Fair': -8000.0, 'Good': 15000.0, 'Excellent': 48000.0}
    park_add = {'None': -8000.0, 'Street': 0.0, 'Garage': 18000.0}
    
    neigh_factors = np.array([neigh_mult[n] for n in neighborhoods])
    cond_factors = np.array([cond_add[c] for c in conditions])
    park_factors = np.array([park_add[p] for p in parking])
    
    # Interaction between area and neighborhood
    interaction_effect = (living_area * 30.0) * (neigh_factors - 1.0)
    
    deterministic_price = (base_price + area_effect + room_effect + age_effect + dist_effect + cond_factors + park_factors + interaction_effect) * (0.85 + 0.15 * neigh_factors)
    
    # Heteroscedastic noise (luxury homes have higher dollar spread)
    noise_sigma = 15000.0 + 0.05 * deterministic_price
    random_noise = local_rng.normal(0.0, noise_sigma, size=n_samples)
    price = np.clip(deterministic_price + random_noise, 60000.0, None)
    
    # 3. Construct Injected Redundant and Collinear Features
    living_area_sqm = living_area * 0.092903 # Perfect collinearity (sq meters)
    construction_year = 2024 - np.round(property_age).astype(int) # Perfect collinearity with age
    sqft_tax_proxy = living_area + local_rng.normal(0, 18.0, size=n_samples) # Collinear proxy r=0.998
    total_rooms = bedrooms + np.round(bathrooms).astype(int) + local_rng.integers(1, 4, size=n_samples) # Collinear room count
    
    # 4. Construct Irrelevant Noise Features
    noise_lottery_draw = local_rng.uniform(1.0, 100.0, size=n_samples)
    noise_seller_fav_color = local_rng.choice(['Red', 'Blue', 'Green'], size=n_samples)
    noise_ambient_decibels = local_rng.normal(55.0, 8.0, size=n_samples)
    
    # 5. Construct Identifier and Leaked Feature
    property_id = np.arange(100001, 100001 + n_samples)
    # Target Leakage: Deed recording tax paid upon deed registration (calculated from actual sale price!)
    post_sale_deed_recording_tax = 0.015 * price + local_rng.normal(0, 45.0, size=n_samples)
    
    df = pd.DataFrame({
        'property_id': property_id,
        'sale_date': sale_date,
        'living_area': np.round(living_area, 1),
        'living_area_sqm': np.round(living_area_sqm, 2),
        'sqft_tax_proxy': np.round(sqft_tax_proxy, 1),
        'bedrooms': bedrooms,
        'bathrooms': np.round(bathrooms, 1),
        'total_rooms': total_rooms,
        'property_age': np.round(property_age, 1),
        'construction_year': construction_year,
        'distance_to_center': np.round(distance_to_center, 2),
        'neighborhood': neighborhoods,
        'property_condition': conditions,
        'parking': parking,
        'noise_lottery_draw': np.round(noise_lottery_draw, 2),
        'noise_seller_fav_color': noise_seller_fav_color,
        'noise_ambient_decibels': np.round(noise_ambient_decibels, 2),
        'post_sale_deed_recording_tax': np.round(post_sale_deed_recording_tax, 2),
        'price': np.round(price, 2)
    })
    
    # 6. Inject Controlled Missingness
    missing_cond_idx = local_rng.choice(n_samples, size=int(0.035 * n_samples), replace=False)
    missing_park_idx = local_rng.choice(n_samples, size=int(0.025 * n_samples), replace=False)
    df.loc[missing_cond_idx, 'property_condition'] = np.nan
    df.loc[missing_park_idx, 'parking'] = np.nan
    
    return df

df_raw = generate_enterprise_housing_dataset(n_samples=4000, random_seed=RANDOM_STATE)
print("Synthetic Enterprise Housing Dataset Generated:")
print(f"  Dimensions: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
print(f"  Target Price Range: ${df_raw['price'].min():,.2f} to ${df_raw['price'].max():,.2f}")"""))

    # -------------------------------------------------------------------------
    # MARKDOWN & CODE: DATA DICTIONARY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 2.2 Enterprise Data Dictionary

Below is the structured data dictionary documenting the schema, data types, business meaning, role, and known ground truth for every column in our synthetic dataset:"""))

    cells.append(("code", r"""data_dictionary = [
    {'Column': 'property_id', 'Type': 'int64', 'Role': 'Identifier', 'Available at Prediction?': 'Yes', 'Known Truth': 'Arbitrary unique ID; zero predictive signal.'},
    {'Column': 'sale_date', 'Type': 'datetime64', 'Role': 'Temporal Timestamp', 'Available at Prediction?': 'Yes', 'Known Truth': 'Transaction date; enables macro/cyclical feature engineering.'},
    {'Column': 'living_area', 'Type': 'float64', 'Role': 'Primary Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'True quadratic signal (+$120/sqft, -0.006*sqft^2).'},
    {'Column': 'living_area_sqm', 'Type': 'float64', 'Role': 'Redundant Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'Exact unit conversion (sqft * 0.0929); perfect collinearity r=1.0.'},
    {'Column': 'sqft_tax_proxy', 'Type': 'float64', 'Role': 'Collinear Proxy', 'Available at Prediction?': 'Yes', 'Known Truth': 'Municipal tax proxy of area; near-perfect collinearity r=0.998.'},
    {'Column': 'bedrooms', 'Type': 'int64', 'Role': 'Primary Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'Linear premium (+$10,000/bed). Correlated with area.'},
    {'Column': 'bathrooms', 'Type': 'float64', 'Role': 'Primary Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'Linear premium (+$15,000/bath). Correlated with area.'},
    {'Column': 'total_rooms', 'Type': 'int64', 'Role': 'Collinear Aggregate', 'Available at Prediction?': 'Yes', 'Known Truth': 'Sum of beds + baths + noise; multicollinear with beds/baths.'},
    {'Column': 'property_age', 'Type': 'float64', 'Role': 'Primary Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'Non-linear depreciation (-$950*age + 6*age^2).'},
    {'Column': 'construction_year', 'Type': 'int64', 'Role': 'Redundant Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': '2024 - property_age; exact collinearity r = -1.0.'},
    {'Column': 'distance_to_center', 'Type': 'float64', 'Role': 'Primary Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'Non-linear logarithmic decay (-$38k * ln(1+dist)).'},
    {'Column': 'neighborhood', 'Type': 'object', 'Role': 'Categorical Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'Categorical pricing tier multiplier (Waterfront=1.65, Rural=0.75).'},
    {'Column': 'property_condition', 'Type': 'object', 'Role': 'Categorical Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'Additive valuation adjustment; 3.5% missing values.'},
    {'Column': 'parking', 'Type': 'object', 'Role': 'Categorical Predictor', 'Available at Prediction?': 'Yes', 'Known Truth': 'Additive valuation adjustment; 2.5% missing values.'},
    {'Column': 'noise_lottery_draw', 'Type': 'float64', 'Role': 'Irrelevant Noise', 'Available at Prediction?': 'Yes', 'Known Truth': 'Independent uniform noise; true beta = 0.0.'},
    {'Column': 'noise_seller_fav_color', 'Type': 'object', 'Role': 'Irrelevant Noise', 'Available at Prediction?': 'Yes', 'Known Truth': 'Independent categorical noise; true beta = 0.0.'},
    {'Column': 'noise_ambient_decibels', 'Type': 'float64', 'Role': 'Irrelevant Noise', 'Available at Prediction?': 'Yes', 'Known Truth': 'Independent continuous noise; true beta = 0.0.'},
    {'Column': 'post_sale_deed_recording_tax', 'Type': 'float64', 'Role': 'LEAKED FEATURE', 'Available at Prediction?': 'NO (Post-Sale)', 'Known Truth': 'Computed from sale price; 100% target leakage!'},
    {'Column': 'price', 'Type': 'float64', 'Role': 'Prediction Target (y)', 'Available at Prediction?': 'Target', 'Known Truth': 'Final closed transaction price.'}
]

df_dict = pd.DataFrame(data_dictionary)
display(df_dict)"""))

    # -------------------------------------------------------------------------
    # CHAPTER 3: DATA LEAKAGE AND FEATURE AVAILABILITY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 3: Data Leakage and Feature Availability

**Data Leakage** is the unintentional introduction of information from outside the training partition into the model-building process. It is the leading cause of machine learning systems achieving near-perfect offline validation scores while failing completely upon production deployment.

### 3.1 Taxonomy of Feature Leakage

1. **Target Leakage**: Using a predictor that is a direct mathematical consequence or downstream proxy of the target variable.
   - *Example*: Including `post_sale_deed_recording_tax` to predict house price. The tax is calculated as $1.5\%$ of the sale price at deed registration. In production at listing time, the deed has not been recorded, and the tax does not exist.
2. **Temporal / Lookahead Leakage**: Using information from future time periods $t + k$ to predict an event at time $t$.
   - *Example*: Calculating average neighborhood price trends using sales that occurred in December 2024 to predict a listing in March 2024.
3. **Preprocessing Contamination**: Fitting scalers, imputers, or encoders on the combined dataset before train/test splitting.
   - *Example*: Computing global mean or standard deviation across all 4,000 rows. The test partition distribution leaks into the training features.
4. **Selection Leakage**: Selecting features (via correlation filtering, ANOVA, or mutual information) on the entire dataset prior to cross-validation.
   - *Example*: Testing 1,000 noise columns against $y$, selecting the top 10 columns that correlate by random chance, and then running cross-validation. The validation folds evaluate on features pre-screened on their own targets!
5. **Identifier Memorization Trap**: Including unique database primary keys (`property_id`) as numeric regressors. In linear models or decision trees, unpruned nodes can memorize specific ID numbers, achieving zero training error while having zero generalizability.

Let us demonstrate how a leaked feature and an identifier produce catastrophic evaluation artifacts."""))

    # -------------------------------------------------------------------------
    # CODE CELL: LEAKAGE DEMONSTRATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# 1. Split Data into Train (80%) and Test (20%)
X_full = df_raw.drop(columns=['price'])
y_full = df_raw['price'].values

X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X_full, y_full, test_size=0.20, random_state=RANDOM_STATE
)

# 2. Case A: Model Trained on Leaked Feature (post_sale_deed_recording_tax)
pipe_leaked = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])
pipe_leaked.fit(X_train_raw[['post_sale_deed_recording_tax']], y_train_raw)
y_pred_leaked = pipe_leaked.predict(X_test_raw[['post_sale_deed_recording_tax']])
r2_leaked = r2_score(y_test_raw, y_pred_leaked)
rmse_leaked = np.sqrt(mean_squared_error(y_test_raw, y_pred_leaked))

# 3. Case B: Model Trained on Unique Identifier (property_id)
pipe_id = Pipeline([
    ('model', RandomForestRegressor(n_estimators=50, max_depth=20, random_state=RANDOM_STATE))
])
pipe_id.fit(X_train_raw[['property_id']], y_train_raw)
train_r2_id = r2_score(y_train_raw, pipe_id.predict(X_train_raw[['property_id']]))
test_r2_id = r2_score(y_test_raw, pipe_id.predict(X_test_raw[['property_id']]))

print("The Illusion of Data Leakage & Identifier Traps:")
print("=" * 75)
print(f"Case A: Target Leakage (Deed Recording Tax):")
print(f"  Holdout Test R^2  : {r2_leaked:.4f}  (Deceptively Near-Perfect!)")
print(f"  Holdout Test RMSE : ${rmse_leaked:,.2f}")
print(f"  Production Reality: FATAL! Deed tax is generated AFTER sale; unavailable at inference.")
print("-" * 75)
print(f"Case B: Identifier Trap (property_id with Decision Tree):")
print(f"  Training R^2      : {train_r2_id:.4f}  (Model memorized database IDs!)")
print(f"  Holdout Test R^2  : {test_r2_id:.4f}  (Completely useless on unseen IDs!)")
print("=" * 75)"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: PREDICTION-TIME AUDIT CHECKLIST
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 3.2 The Prediction-Time Feature Availability Checklist

Before writing a single line of feature engineering code, every candidate predictor must pass this 5-point audit:

1. **Prediction-Time Timestamp Check**: *Is this feature definitively populated in production databases at the exact microsecond the model must generate a prediction?* (If a feature requires a human inspection report that is filed 3 days after listing, it cannot be used for instant listing valuation).
2. **Causal Direction Check**: *Could this feature be influenced by the outcome $y$?* If the answer is yes, target leakage is present.
3. **Data Preprocessing Boundary**: *Are all imputation medians, scaling means, and categorical encodings computed exclusively on the training partition?*
4. **Feature Selection Boundary**: *Was feature filtering (correlation, mutual info) performed strictly inside cross-validation loops?*
5. **Entity Independence**: *Are arbitrary database keys, auto-incrementing row IDs, and scraper metadata excluded from the feature matrix?*

We now drop `post_sale_deed_recording_tax` and `property_id` from our candidate feature set permanently."""))

    # -------------------------------------------------------------------------
    # CODE CELL: PRUNING LEAKED AND IDENTIFIER COLUMNS
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Purge leaked feature and identifier column from development datasets
X_train_clean = X_train_raw.drop(columns=['post_sale_deed_recording_tax', 'property_id']).copy()
X_test_clean = X_test_raw.drop(columns=['post_sale_deed_recording_tax', 'property_id']).copy()

print(f"Sanitized Development Feature Space: {X_train_clean.shape[1]} legitimate candidate features remaining.")
print(f"Columns: {list(X_train_clean.columns)}")"""))

    return cells
