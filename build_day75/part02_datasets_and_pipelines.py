"""part02_datasets_and_pipelines.py
Sections 4, 5, and 6:
- Section 4: Create Realistic Synthetic Datasets (House Prices & Customer Risk)
- Section 5: Build Production-Style Preprocessing Pipelines (ColumnTransformer, Imputation, OneHotEncoder, Scaling, RandomForest)
- Section 6: Model Serialization Fundamentals (Joblib, Pickle, ONNX, Framework Formats, Security Warning)
"""

def get_cells():
    cells = []

    # Section 4: Realistic Synthetic Datasets
    cells.append(("markdown", """# SECTION 4 — Create Realistic Synthetic Datasets

To understand enterprise deployment, we will build two independent, realistic projects:
1. **Project A (Regression):** Real Estate Valuation and House-Price Prediction.
2. **Project B (Classification):** Customer Default and Financial Risk Scoring.

### Why Synthetic Data Is Ideal for MLOps Education
Real-world enterprise datasets often contain confidential customer identifiers, intellectual property, or restrictive licensing terms. Synthetic data generated via controlled statistical distributions offers:
- **Exact Ground-Truth Verification:** We know the true data-generating process and can evaluate whether models recover genuine relationships.
- **Controlled Noise & Non-Linearities:** We can inject controlled collinearity, outliers, and interaction terms.
- **Realistic Imperfections:** We can intentionally introduce missing values, categorical cardinality, and distribution drift.
- **Zero Privacy Risk:** Safe for redistribution, open-source sharing, and classroom exercises.

> [!NOTE]
> **Production Context:** Synthetic datasets demonstrate the *mechanics* of deployment and testing. However, synthetic data cannot replicate the unpredictable edge cases, subtle systemic biases, or complex domain nuances of live production environments.
"""))

    # Section 4 Code: Generating both datasets
    cells.append(("code", """# ==============================================================================
# SECTION 4: SYNTHETIC DATASET GENERATION
# ==============================================================================

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

# ------------------------------------------------------------------------------
# Project A: House-Price Regression Dataset
# ------------------------------------------------------------------------------
n_houses = 1200

area_sqft = rng.normal(loc=2100, scale=600, size=n_houses).clip(600, 5500)
bedrooms = rng.choice([1, 2, 3, 4, 5], size=n_houses, p=[0.05, 0.25, 0.45, 0.20, 0.05])
bathrooms = (bedrooms * 0.7 + rng.choice([0.5, 1.0, 1.5], size=n_houses)).round().clip(1, 5)
age_years = rng.uniform(0, 50, size=n_houses).round(1)
distance_to_city_km = rng.exponential(scale=12, size=n_houses).clip(1, 45).round(2)

location = rng.choice(["Urban", "Suburban", "Rural"], size=n_houses, p=[0.35, 0.45, 0.20])
property_type = rng.choice(["Single Family", "Townhouse", "Condo"], size=n_houses, p=[0.55, 0.25, 0.20])

# Realistic non-linear price generation
loc_mult = {"Urban": 1.25, "Suburban": 1.05, "Rural": 0.82}
prop_mult = {"Single Family": 1.15, "Townhouse": 1.00, "Condo": 0.88}

base_price = (
    120_000
    + (area_sqft * 115)
    + (bedrooms * 22_000)
    + (bathrooms * 16_000)
    - (age_years * 1_400)
    - (distance_to_city_km * 2_100)
)

mult_factor = np.array([loc_mult[l] * prop_mult[p] for l, p in zip(location, property_type)])
price_noise = rng.normal(loc=0, scale=25_000, size=n_houses)
price = (base_price * mult_factor + price_noise).clip(85_000, 1_200_000).round(-2)

df_house = pd.DataFrame({
    "area_sqft": area_sqft.round(1),
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age_years,
    "distance_to_city_km": distance_to_city_km,
    "location": location,
    "property_type": property_type,
    "price": price
})

# Inject ~3.5% realistic missing values into selected columns
mask_age = rng.random(n_houses) < 0.035
df_house.loc[mask_age, "age_years"] = np.nan

mask_loc = rng.random(n_houses) < 0.025
df_house.loc[mask_loc, "location"] = np.nan

# ------------------------------------------------------------------------------
# Project B: Customer-Risk Classification Dataset
# ------------------------------------------------------------------------------
n_customers = 1500

age = rng.normal(loc=42, scale=12, size=n_customers).clip(18, 75).round().astype(int)
income = (rng.lognormal(mean=10.8, sigma=0.55, size=n_customers)).clip(20_000, 250_000).round(-2)
account_tenure = rng.uniform(1, 120, size=n_customers).round(1) # months
monthly_spending = (income * rng.uniform(0.08, 0.35, size=n_customers) / 12).round(2)
support_tickets = rng.poisson(lam=1.8, size=n_customers).clip(0, 12)
membership_type = rng.choice(["Standard", "Premium", "VIP"], size=n_customers, p=[0.60, 0.30, 0.10])

# Logistic risk function
z = (
    -0.85
    + (0.025 * (55 - age))
    - (0.000030 * income)
    - (0.015 * account_tenure)
    + (0.00065 * monthly_spending)
    + (0.42 * support_tickets)
    + np.array([{"Standard": 0.35, "Premium": -0.20, "VIP": -0.65}[m] for m in membership_type])
    + rng.normal(0, 0.45, size=n_customers)
)
prob_high_risk = 1.0 / (1.0 + np.exp(-z))
high_risk = (prob_high_risk > 0.48).astype(int)

df_customer = pd.DataFrame({
    "age": age,
    "income": income,
    "account_tenure": account_tenure,
    "monthly_spending": monthly_spending,
    "support_tickets": support_tickets,
    "membership_type": membership_type,
    "high_risk": high_risk
})

# Inject missing values
mask_spending = rng.random(n_customers) < 0.03
df_customer.loc[mask_spending, "monthly_spending"] = np.nan

mask_member = rng.random(n_customers) < 0.02
df_customer.loc[mask_member, "membership_type"] = np.nan

# Save synthetic datasets to project data directory
DATA_DIR = Path("mlops_day75_project") / "data"
df_house.to_csv(DATA_DIR / "synthetic_house_prices.csv", index=False)
df_customer.to_csv(DATA_DIR / "synthetic_customer_risk.csv", index=False)

print(f"Project A (House Prices)  : {df_house.shape[0]} rows, {df_house.shape[1]} columns")
print(f"  Missing values in age   : {df_house['age_years'].isna().sum()}")
print(f"  Missing values in loc   : {df_house['location'].isna().sum()}")
print(f"  Target Price Range      : ${df_house['price'].min():,.0f} - ${df_house['price'].max():,.0f}")
print(f"\\nProject B (Customer Risk) : {df_customer.shape[0]} rows, {df_customer.shape[1]} columns")
print(f"  High-Risk Prevalence    : {df_customer['high_risk'].mean():.2%}")
print(f"  Missing values spending : {df_customer['monthly_spending'].isna().sum()}")
print(f"  Missing values member   : {df_customer['membership_type'].isna().sum()}")
"""))

    # Section 5: Preprocessing Pipelines
    cells.append(("markdown", """# SECTION 5 — Build a Production-Style Preprocessing Pipeline

### 5.1 Why Preprocessing Must Be Coupled with the Model
A catastrophic mistake in machine learning engineering is separating preprocessing transformations from the estimator. 

Consider this flawed workflow:
```python
# ANTI-PATTERN: Data leakage and training-serving skew!
df_train['area_scaled'] = (df_train['area_sqft'] - df_train['area_sqft'].mean()) / df_train['area_sqft'].std()
model.fit(df_train[['area_scaled']], y_train)

# In production serving:
df_new['area_scaled'] = (df_new['area_sqft'] - df_new['area_sqft'].mean()) / df_new['area_sqft'].std() # DISASTER!
```
**Why is this a disaster?**
1. **Single-Record Inference Breakdown:** When a single user requests a price quote, `df_new['area_sqft'].std()` evaluates to `0` or `NaN`. Division by zero crashes the server!
2. **Distribution Mismatch:** The mean and standard deviation of production batches will inevitably deviate from the historical training distribution, distorting feature magnitude.
3. **Training-Serving Skew:** Unseen categorical levels crash custom encoders unless explicitly guarded.

### 5.2 The Unified Scikit-Learn Pipeline Solution
By bundling feature transformations into a scikit-learn `Pipeline` via `ColumnTransformer`:
- **State Is Learned Only Once:** Median imputation values, scaler means, variances, and one-hot categories are calculated strictly from the training split during `fit()`.
- **Zero Leakage:** Test sets and production payloads are transformed strictly using learned training parameters via `transform()`.
- **Atomic Serialization:** Saving the pipeline object serializes both the preprocessing graph and the model weights into a single immutable artifact.
- **Handling Unknowns:** Setting `handle_unknown="ignore"` in `OneHotEncoder` guarantees that novel categories introduced in production are safely mapped to all-zero vectors rather than raising unhandled exceptions.
"""))

    # Section 5 Code: Preprocessing pipelines for both projects
    cells.append(("code", """# ==============================================================================
# SECTION 5: PRODUCTION PIPELINE IMPLEMENTATION & EVALUATION
# ==============================================================================

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ------------------------------------------------------------------------------
# 1. Project A: House-Price Regression Pipeline
# ------------------------------------------------------------------------------
house_features = [
    "area_sqft", "bedrooms", "bathrooms", "age_years",
    "distance_to_city_km", "location", "property_type"
]
house_target = "price"

X_h = df_house[house_features]
y_h = df_house[house_target]

# Strict split before ANY transformation to guarantee zero data leakage
X_h_train, X_h_test, y_h_train, y_h_test = train_test_split(
    X_h, y_h, test_size=0.20, random_state=RANDOM_STATE
)

numeric_features_h = ["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_to_city_km"]
categorical_features_h = ["location", "property_type"]

# Numerical: Impute with median, then standardize
numeric_transformer_h = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical: Impute with mode, then One-Hot Encode (handling unseen levels safely)
categorical_transformer_h = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor_h = ColumnTransformer([
    ("num", numeric_transformer_h, numeric_features_h),
    ("cat", categorical_transformer_h, categorical_features_h)
])

# Full unified regression pipeline
house_price_pipeline = Pipeline([
    ("preprocessor", preprocessor_h),
    ("regressor", RandomForestRegressor(n_estimators=100, max_depth=12, random_state=RANDOM_STATE))
])

# Fit on training data ONLY
house_price_pipeline.fit(X_h_train, y_h_train)

# Evaluate on held-out test data
y_h_pred = house_price_pipeline.predict(X_h_test)
mae_h = mean_absolute_error(y_h_test, y_h_pred)
rmse_h = np.sqrt(mean_squared_error(y_h_test, y_h_pred))
r2_h = r2_score(y_h_test, y_h_pred)

print("=" * 65)
print("PROJECT A: HOUSE-PRICE REGRESSION PIPELINE EVALUATION")
print("=" * 65)
print(f"Mean Absolute Error (MAE) : ${mae_h:,.2f}")
print(f"Root Mean Sq Error (RMSE) : ${rmse_h:,.2f}")
print(f"R-squared Score (R2)      : {r2_h:.4f}")

# ------------------------------------------------------------------------------
# 2. Project B: Customer-Risk Classification Pipeline
# ------------------------------------------------------------------------------
customer_features = [
    "age", "income", "account_tenure", "monthly_spending",
    "support_tickets", "membership_type"
]
customer_target = "high_risk"

X_c = df_customer[customer_features]
y_c = df_customer[customer_target]

# Stratified split to maintain identical positive class ratio
X_c_train, X_c_test, y_c_train, y_c_test = train_test_split(
    X_c, y_c, test_size=0.20, random_state=RANDOM_STATE, stratify=y_c
)

numeric_features_c = ["age", "income", "account_tenure", "monthly_spending", "support_tickets"]
categorical_features_c = ["membership_type"]

numeric_transformer_c = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer_c = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor_c = ColumnTransformer([
    ("num", numeric_transformer_c, numeric_features_c),
    ("cat", categorical_transformer_c, categorical_features_c)
])

# Full unified classification pipeline
customer_risk_pipeline = Pipeline([
    ("preprocessor", preprocessor_c),
    ("classifier", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=RANDOM_STATE))
])

customer_risk_pipeline.fit(X_c_train, y_c_train)

# Evaluate classification metrics
y_c_pred = customer_risk_pipeline.predict(X_c_test)
y_c_prob = customer_risk_pipeline.predict_proba(X_c_test)[:, 1]

acc_c = accuracy_score(y_c_test, y_c_pred)
prec_c = precision_score(y_c_test, y_c_pred)
rec_c = recall_score(y_c_test, y_c_pred)
f1_c = f1_score(y_c_test, y_c_pred)
auc_c = roc_auc_score(y_c_test, y_c_prob)

print("\\n" + "=" * 65)
print("PROJECT B: CUSTOMER-RISK CLASSIFICATION PIPELINE EVALUATION")
print("=" * 65)
print(f"Accuracy                  : {acc_c:.4f}")
print(f"Precision                 : {prec_c:.4f}")
print(f"Recall                    : {rec_c:.4f}")
print(f"F1-Score                  : {f1_c:.4f}")
print(f"ROC-AUC Score             : {auc_c:.4f}")
"""))

    # Section 6: Model Serialization Fundamentals
    cells.append(("markdown", """# SECTION 6 — Model Serialization Fundamentals

### 6.1 What Is Model Serialization?
**Serialization** (often called "pickling", "marshalling", or "deflating") is the process of translating an active, in-memory Python object hierarchy into a persistent sequence of bytes (a binary file or byte buffer).

**Deserialization** is the inverse operation: reconstructing the exact in-memory Python object graph from that byte stream.

### 6.2 Comparison of Common Serialization Technologies

| Technology | Supported Formats | Primary Strength | Key Limitation | Recommended Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **`joblib`** | `.joblib` binary | Fast, disk-optimized for scikit-learn models with large embedded NumPy arrays | Python-only; executes arbitrary bytecode on load | Default standard for scikit-learn & scientific Python |
| **`pickle`** | `.pkl`, `.pickle` | Standard library; universal across all Python objects | Slower for massive numeric buffers; uncompressed | General Python object persistence |
| **`ONNX`** | `.onnx` protobuf | Universal cross-platform/cross-language runtime (C++, Java, Rust, JS) | Complex export process; limited support for custom estimators | Multi-language high-performance production serving |
| **`Keras / SavedModel`** | `.keras`, `.h5` | Native serialization for deep learning graph, weights, and optimizer state | Confined to TensorFlow / Keras ecosystem | Deep neural network deployment |
| **`TorchScript / Safetensors`** | `.pt`, `.safetensors` | JIT-compiled C++ execution; zero arbitrary code execution (`safetensors`) | Confined to PyTorch ecosystem | PyTorch deep learning & LLM serving |

---

### 6.3 Critical Security Warning: Deserialization Vulnerabilities
> [!CAUTION]
> **CRITICAL SECURITY RISK — ARBITRARY CODE EXECUTION:**
> Both Python's standard `pickle` and `joblib` formats are **fundamentally insecure by design**. 
> 
> During deserialization, Python interprets the `__reduce__` magic method contained in the byte stream. An attacker who crafts a malicious `.joblib` or `.pkl` file can execute arbitrary system commands (e.g., launching reverse shells, wiping hard drives, stealing environment secrets) immediately upon calling `joblib.load()` or `pickle.load()`.
> 
> **Production Best Practices:**
> 1. **Never** load a serialized `.joblib` or `.pkl` file from untrusted sources, public URLs, or unauthenticated client uploads.
> 2. **Enforce** cryptographic checksum verification (SHA-256) on all model artifacts before deserializing.
> 3. **Store** model artifacts in access-controlled object storage (e.g., AWS S3, Google Cloud Storage) behind strict IAM policies.
> 4. For cross-boundary or external client serving, prefer safe formats like **ONNX** or **Safetensors**, which store purely numeric tensors and computation graphs without arbitrary bytecode execution.
"""))

    return cells
