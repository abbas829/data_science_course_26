"""part03_features_training_and_selection.py
Sections 8 through 10:
- Section 8: Feature Engineering Architecture (ColumnTransformer, Pipelines, Feature Stores, Time Travel)
- Section 9: Training Data Design and Evaluation Strategy (Splits, Leakage Prevention, Group/Temporal Validation)
- Section 10: Model Selection and Algorithm Trade-Offs (Algorithm Comparison Decision Table)
"""

def get_cells():
    cells = []

    # Section 8
    cells.append(("markdown", """# SECTION 8 — Feature Engineering Architecture

### 8.1 Transforming Raw Data into Model-Ready Signals
Feature engineering is the process of extracting predictive mathematical representations from raw ingested entities. A production feature architecture must support multiple signal modalities:

1. **Numerical Transformations:** Robust scaling, log1p transforms for power-law distributions, percentile binning, outlier clipping.
2. **Categorical Encodings:** One-hot encoding for low-cardinality keys ($< 20$), target encoding with empirical Bayes smoothing for high-cardinality keys (e.g., zipcodes, merchant IDs), frequency encoding.
3. **Missing Value Imputation:** Domain-aware imputation (e.g., median for skewed distributions) coupled with binary missingness indicator flags (`is_missing_sqft`).
4. **Temporal Features:** Extraction of hour of day, day of week, weekend flags, days since last purchase, cyclical transformations ($\sin(2\pi t / T), \cos(2\pi t / T)$).
5. **Entity Aggregations:** Rolling averages, 7-day transaction counts, 30-day refund sums.
6. **Interaction & Domain Ratios:** Price per square foot, debt-to-income ratio, bed-to-bath ratio.
7. **Text & Unstructured Signals:** TF-IDF vectors, entity length, sentiment scores, dense embeddings.

---

### 8.2 Training-Serving Skew: The Number One Killer of Production ML
**Training-Serving Skew** occurs when the feature values fed to the model during real-time inference differ systematically from the feature values on which the model was trained.

Common causes include:
- **Discrepant Code Implementations:** Training features computed in SQL/Spark, but inference features computed in Python or C++.
- **Missing Value Inconsistency:** Training data fills missing values with `0`, but API payload serializer converts `null` to `NaN` or `-1`.
- **Unseen Categories:** Production API receives a new categorical value (e.g., a newly created zipcode `94199`) that crashes an un-defended encoder or throws an index error.
- **Feature Ordering Mismatch:** Training data ordered columns as `[sqft, beds, baths]`, but API parses JSON keys as `[baths, beds, sqft]`.

---

### 8.3 Building a Leakage-Safe, Production-Grade Pipeline
To guarantee 100% training-serving consistency, scikit-learn `Pipeline` and `ColumnTransformer` should encapsulate **all** preprocessing, imputing, and encoding logic in a single atomic artifact.

Let us construct a production pipeline handling missing values, custom ratio features, and unseen categories defensively.
"""))

    # Section 8 Code
    cells.append(("code", """import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge

# 1. Custom Ratio Engineering Transformer (Defensive & Serializable)
class RealEstateFeatureEngineer(BaseEstimator, TransformerMixin):
    \"\"\"Generates domain-specific interaction ratios defensively.\"\"\"
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self # Stateless transformer
        
    def transform(self, X):
        # Convert to DataFrame if NumPy array
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=["sq_footage", "bedrooms", "bathrooms", "zipcode"])
        else:
            X = X.copy()
            
        # Avoid division by zero defensively
        X["bed_to_bath_ratio"] = X["bedrooms"] / np.maximum(X["bathrooms"], 0.5)
        X["sqft_per_bedroom"] = X["sq_footage"] / np.maximum(X["bedrooms"], 1.0)
        return X

# 2. Simulate Training Dataset
df_train = pd.DataFrame({
    "sq_footage": [1200.0, 2400.0, np.nan, 1850.0, 3100.0],
    "bedrooms": [2, 4, 3, 3, 5],
    "bathrooms": [1.0, 2.5, 2.0, 1.5, 3.5],
    "zipcode": ["94102", "94103", "94102", "94107", "94103"],
    "sale_price": [750000.0, 1450000.0, 920000.0, 1100000.0, 1890000.0]
})

X_train = df_train[["sq_footage", "bedrooms", "bathrooms", "zipcode"]]
y_train = df_train["sale_price"]

# 3. Define Preprocessing Pipelines
numeric_features = ["sq_footage", "bedrooms", "bathrooms", "bed_to_bath_ratio", "sqft_per_bedroom"]
categorical_features = ["zipcode"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)) # CRITICAL: handle_unknown='ignore'
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 4. Assemble Full Production Pipeline
full_pipeline = Pipeline(steps=[
    ("domain_features", RealEstateFeatureEngineer()),
    ("preprocessor", preprocessor),
    ("regressor", Ridge(alpha=1.0))
])

# Fit on training data
full_pipeline.fit(X_train, y_train)
print("Production Feature Pipeline fitted successfully!")

# 5. Simulate Production Inference with Unseen Category & Missing Data
# Notice zipcode '99999' was never seen in training!
df_production_request = pd.DataFrame({
    "sq_footage": [np.nan],             # Missing value in inference
    "bedrooms": [3],
    "bathrooms": [2.0],
    "zipcode": ["99999"]                # Completely novel unseen category!
})

pred_price = full_pipeline.predict(df_production_request)
print(f"Production Inference Request Handled Safely:")
print(f"Input: {df_production_request.to_dict(orient='records')[0]}")
print(f"Predicted Property Valuation: ${pred_price[0]:,.2f}")
"""))

    # Section 8 Feature Store
    cells.append(("markdown", """### 8.4 The Feature Store Architecture
In large enterprise ML organizations, multiple teams build models that consume the same core entities (e.g., users, merchants, products). Without centralized management, each team re-invents the same feature pipelines, creating data duplication and training-serving skew.

A **Feature Store** (e.g., Feast, Hopsworks, Tecton) solves this via dual storage:
1. **Offline Feature Store (Data Lake / Warehouse):** Optimized for low-cost, high-throughput batch retrieval over months or years of historical data. Used for model training and backtesting.
2. **Online Feature Store (In-Memory Key-Value Cache, e.g., Redis):** Optimized for ultra-low latency (< 5 ms) point lookups of the latest feature values. Used for real-time model inference.
3. **Feature Materialization:** Scheduled batch or continuous streaming jobs that synchronize precomputed features from the offline store to the online store.

```
                                    +------------------------------+
                                    | Raw Data Lake / Event Stream |
                                    +------------------------------+
                                                   |
                                                   v
                                    +------------------------------+
                                    | Feature Engineering Engine   |
                                    +------------------------------+
                                        /                      \\
                                       /                        \\
                                      v                          v
                        +---------------------------+  +--------------------------+
                        | Offline Feature Store     |  | Online Feature Store     |
                        | (Parquet / Snowflake)     |  | (Redis / DynamoDB)       |
                        +---------------------------+  +--------------------------+
                                      |                              |
                                      v                              v
                           [Model Training Jobs]           [Real-Time Serving API]
```

---

### 8.5 Point-in-Time Correctness ("Time Travel")
When training models on historical event data (e.g., predicting whether a loan defaults or a user churns), joining features based strictly on the entity ID (`user_id`) without considering timestamps introduces catastrophic **Lookahead Data Leakage**.

```
Historical Loan Event:
User 42 applied for a loan on: 2024-03-01.

Naive Join:
Pulls User 42's credit score from TODAY (2026-11-01): Credit Score = 580 (After default!).
Result: Model learns that borrowers with score 580 default.

Point-in-Time Correct Join:
Pulls User 42's credit score AS OF 2024-03-01: Credit Score = 740.
Result: Model learns the true predictive signal available at decision time.
```

**Point-in-time correctness** ensures that for every historical training observation $(e_i, t_i)$ (entity $e_i$ at event timestamp $t_i$), the feature store retrieves feature values that were materialized strictly at or before $t_i$ ($t_{feature} \le t_i$).
"""))

    # Section 9
    cells.append(("markdown", """# SECTION 9 — Training Data Design and Evaluation Strategy

### 9.1 Data Splitting Strategies: Matching Production Reality
The fundamental rule of evaluation data design is: **The validation partition must mirror the exact temporal and operational conditions under which the model will make predictions in production.**

| Splitting Strategy | How It Works | When to Use | When It Fails Catastrophically |
|---|---|---|---|
| **Random Split** | Uniform random assignment across rows. | Independent & Identically Distributed (I.I.D.) cross-sectional data. | Time series, user-grouped data, sequential events. |
| **Stratified Split** | Preserves class proportion across splits. | Imbalanced classification tasks (e.g., fraud, rare disease). | Non-I.I.D. temporal sequences. |
| **Group Split (`GroupKFold`)**| Ensures all rows for a given entity (user, patient) exist exclusively in train or test. | Data with repeated observations per entity (e.g., multiple ECGs per patient). | When identical entities leak into test sets, giving inflated scores. |
| **Time-Based Split** | Cutoff date: train on past ($t < T$), test on future ($t \ge T$). | Any problem with temporal evolution (sales, financial markets, clickstreams). | Random splitting here causes severe lookahead leakage! |
| **K-Fold Cross-Validation**| Divides data into $K$ non-overlapping folds. | Small-to-medium tabular datasets without temporal order. | High compute overhead on massive datasets; temporal leakage. |
| **Nested Cross-Validation**| Inner loop for hyperparameter tuning, outer loop for unbiased evaluation. | Rigorous academic benchmarks and high-stakes low-sample medical modeling. | Prohibitively expensive on enterprise big data ($O(K_1 \times K_2)$). |

---

### 9.2 Practical Demonstration: The Danger of Random Splitting on Temporal Data
Let us simulate non-stationary trending sales data and demonstrate how random splitting produces a deceptively high $R^2$ score by interpolating between dates, whereas a proper chronological time-based split reveals the true generalization capability.
"""))

    # Section 9 Code
    cells.append(("code", """import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Simulate 365 days of non-stationary sales data with an upward trend
days = np.arange(365)
daily_trend = 0.05 * days
seasonality = 1.5 * np.sin(2 * np.pi * days / 7.0) # Weekly seasonality
noise = rng.normal(0, 0.4, size=365)
sales = 10.0 + daily_trend + seasonality + noise

df_sales = pd.DataFrame({
    "day_index": days,
    "day_of_week": days % 7,
    "lag_1_day": np.roll(sales, 1),
    "sales": sales
}).iloc[1:].copy() # Drop first day due to lag

X = df_sales[["day_of_week", "lag_1_day"]]
y = df_sales["sales"]

# A. NAIVE EVALUATION: Random Train-Test Split (TEMPORAL LEAKAGE!)
X_train_rand, X_test_rand, y_train_rand, y_test_rand = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
rf_rand = RandomForestRegressor(n_estimators=50, random_state=RANDOM_STATE)
rf_rand.fit(X_train_rand, y_train_rand)
y_pred_rand = rf_rand.predict(X_test_rand)
r2_rand = r2_score(y_test_rand, y_pred_rand)
rmse_rand = np.sqrt(mean_squared_error(y_test_rand, y_pred_rand))

# B. RIGOROUS EVALUATION: Time-Based Chronological Split (Train: Days 1-290, Test: Days 291-364)
split_idx = int(len(df_sales) * 0.8)
X_train_time, X_test_time = X.iloc[:split_idx], X.iloc[split_idx:]
y_train_time, y_test_time = y.iloc[:split_idx], y.iloc[split_idx:]

rf_time = RandomForestRegressor(n_estimators=50, random_state=RANDOM_STATE)
rf_time.fit(X_train_time, y_train_time)
y_pred_time = rf_time.predict(X_test_time)
r2_time = r2_score(y_test_time, y_pred_time)
rmse_time = np.sqrt(mean_squared_error(y_test_time, y_pred_time))

print("=" * 65)
print("EVALUATION LEAKAGE AUDIT: RANDOM SPLIT VS. CHRONOLOGICAL SPLIT")
print("=" * 65)
print(f"Random Split R2 Score:        {r2_rand:.4f}  (Deceptively optimistic)")
print(f"Random Split RMSE:            ${rmse_rand:.3f}")
print("-" * 65)
print(f"Chronological Split R2 Score: {r2_time:.4f}  (Realistic production performance)")
print(f"Chronological Split RMSE:     ${rmse_time:.3f}")
print("=" * 65)
print("Takeaway: Random splitting interpolates between future and past days,")
print("masking trend extrapolation failure and creating fatal model overconfidence.")
"""))

    # Section 10
    cells.append(("markdown", """# SECTION 10 — Model Selection and Algorithm Trade-Offs

### 10.1 The Model Selection Decision Matrix
No single machine learning algorithm is universally superior (*No Free Lunch Theorem*). The choice of model is an architectural trade-off balancing predictive power, training time, inference latency, memory footprint, and regulatory interpretability.

| Algorithm Family | Suitable Data Modalities | Key Strengths | Key Weaknesses | Interpretability | Inference Latency | Training Resource Cost | Typical Enterprise Use Case |
|---|---|---|---|---|---|---|---|
| **Linear / Ridge / Lasso** | Clean tabular numeric data; sparse one-hot text. | Extremely fast inference ($< 1$ ms); low memory; convex optimization. | Cannot capture non-linear interactions without manual feature crosses. | High (direct regression weights). | Ultra-Fast ($< 0.5$ ms) | Minimal (Seconds) | Baseline modeling; credit scoring; real-time ad bidding. |
| **Logistic Regression** | Tabular classification; high-dimensional sparse text. | Calibrated probabilities; fast training; resilient to mild noise. | Linear decision boundary; underfits complex manifolds. | High (Odds ratios). | Ultra-Fast ($< 0.5$ ms) | Minimal (Seconds) | Click-through-rate (CTR) prediction; medical risk triage. |
| **Decision Trees (CART)** | Tabular mixed types. | Intuitive; handles non-linearities and missing values naturally. | High variance; prone to severe overfitting; unstable to small perturbations. | High (Visual tree rules). | Fast ($< 1$ ms) | Very Low | Rule extraction; rapid exploratory prototyping. |
| **Random Forests** | Medium tabular datasets. | High accuracy out-of-the-box; robust to outliers; low variance. | Large model file size ($> 500$ MB); slower inference than linear models. | Moderate (Feature importance, TreeSHAP). | Moderate ($5 - 15$ ms) | Moderate | Insurance underwriting; asset valuation; churn baselines. |
| **Gradient Boosting (GBDT)** | Tabular tabular tabular! (Kaggle champions). | State-of-the-art tabular accuracy; captures subtle feature interactions. | Sequential training; requires hyperparameter tuning; susceptible to label noise. | Moderate (SHAP values, partial dependence). | Fast ($1 - 5$ ms) | Moderate-High | Fraud detection; ranking; demand forecasting; credit risk. |
| **Support Vector Machines** | High-dimensional data ($D > N$); text classifications. | Strong theoretical bounds via margin maximization; effective with kernels. | $O(N^3)$ training complexity; sensitive to feature scaling; slow inference. | Low (Black box with RBF kernel). | Slow ($10 - 50$ ms) | High on large $N$ | Bioinformatics; specialized text categorization. |
| **K-Nearest Neighbors (KNN)**| Low-dimensional metric spaces ($D < 20$). | No training phase (lazy learner); intuitive local non-parametric behavior. | $O(N \cdot D)$ inference latency; curse of dimensionality; huge memory footprint. | Moderate (Inspect neighbors). | Very Slow ($20 - 200$ ms)| Zero training | Local recommendation; finding similar clinical cases. |
| **Naive Bayes** | High-dimensional sparse text (bag-of-words). | Lightning fast training; works remarkably well with tiny sample sizes. | Strong independence assumption violates real-world correlated features. | High (Class likelihoods). | Ultra-Fast ($< 1$ ms) | Instantaneous | Spam filtering; basic text topic categorization. |
| **K-Means / Clustering** | Unlabeled customer behavioral vectors. | Fast; intuitive centroid interpretation; scales linearly with data. | Sensitive to scale and outliers; assumes spherical clusters; hard to choose $K$. | Moderate (Centroid profiling). | Fast ($1 - 3$ ms) | Low | Customer persona segmentation; data compression. |
| **Deep Neural Networks** | Tabular, sequential, and multimodal embeddings. | Arbitrary non-linear representation capacity; end-to-end differentiable. | Requires massive data; computationally expensive; hyperparameter sensitive. | Very Low (Black box). | Moderate-High ($10 - 50$ ms)| High (GPU needed) | Large-scale recommender systems (Two-Tower networks). |
| **Transformers / LLMs** | Unstructured text, audio, images, code. | Emergent zero-shot reasoning; world knowledge; multimodal generation. | Massive latency ($> 200$ ms); enormous infrastructure cost; hallucinations. | Opaque. | High ($100 - 2000$ ms) | Extremely High | Customer support chatbots; document parsing; summarization. |

---

### 10.2 The Principle of Baseline Parsimony
A senior ML engineer's hallmark is **starting with the simplest possible baseline**:
1. First, establish a **heuristic baseline** (e.g., predicting the mean or a 2-line business rule).
2. Second, fit an **interpretable linear model** (`LogisticRegression` or `Ridge`).
3. Only if the linear model fails to meet the business KPI should you graduate to a **Gradient Boosted Tree** (`HistGradientBoostingRegressor`, `LightGBM`).
4. Only if tabular GBDTs reach a performance ceiling on massive data should you introduce **Deep Neural Networks**.
"""))

    return cells
