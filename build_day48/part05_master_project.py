"""
part05_master_project.py
Section 48:
Master Project: "Production-Ready Feature Transformation System"
12-Stage End-to-End System:
- Stage 1: Raw Data Generation / Ingestion
- Stage 2: Distribution Diagnostics Audit
- Stage 3: Automated Feature Taxonomy Identification
- Stage 4: Transformation & Scaler Selection Strategy
- Stage 5: Numerical Branch Construction
- Stage 6: Categorical Branch Construction
- Stage 7: ColumnTransformer Integration
- Stage 8: Machine Learning Estimator Integration
- Stage 9: 5-Fold Cross-Validation Evaluation
- Stage 10: Baseline Benchmark Comparison
- Stage 11: Transformed Matrix Integrity Validation
- Stage 12: Production Inference on Unseen Batch with Out-of-Distribution Inputs
"""

def get_cells():
    cells = []

    # Markdown: Master Project Header
    cells.append(('markdown', """---
# 48. MASTER PROJECT: Production-Ready Feature Transformation System

### **Project Mission & Architecture**
In this capstone project, you will build an **End-to-End Production-Ready Feature Transformation System**. This system will automate the diagnostic identification of distributional pathologies, route features into specialized transformation sub-pipelines, ensure zero data leakage, and deploy an inference-ready pipeline capable of handling real-world production edge cases (unseen categories, extreme financial values, and negative account overdrafts).

```text
                                       12-STAGE ARCHITECTURE
                                                 │
 ┌───────────────────────────────────────────────┴───────────────────────────────────────────────┐
 │ Stage 1: Ingest Raw Production Portfolio (50,000 Records)                                      │
 │ Stage 2: Execute Automated Distribution Diagnostics Report                                    │
 │ Stage 3: Identify Skewed, Heavy-Tailed, Count, and Rare Categorical Columns                  │
 │ Stage 4: Select Mathematical Transformations & Scaling Strategies                            │
 │ Stage 5: Construct Multi-Branch Numerical Pipelines (Log1p, Sqrt, Yeo-Johnson, StandardScaler)│
 │ Stage 6: Construct Categorical Pipeline (RareCategoryEncoder + OneHotEncoder ignore)         │
 │ Stage 7: Assemble Unified ColumnTransformer Architecture                                      │
 │ Stage 8: Attach Regularized Machine Learning Classifier (Logistic Regression)                 │
 │ Stage 9: Execute Stratified 5-Fold Cross-Validation Benchmark                                 │
 │ Stage 10: Rigorously Compare Against Naive Baseline Preprocessing                             │
 │ Stage 11: Programmatically Validate Output Matrix Integrity (NaNs, Infs, Rank, Variance)     │
 │ Stage 12: Production Deployment Test: Score Unseen Batch with Novel Categories & Shock Inputs │
 └───────────────────────────────────────────────────────────────────────────────────────────────┘
```
"""))

    # Code: Stages 1 to 4
    cells.append(('code', """# Master Project - Stages 1 to 4: Data Ingestion, Diagnostics, Taxonomy, & Strategy Selection
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

print("=== STAGE 1: INGEST RAW PRODUCTION PORTFOLIO ===")
# Use our 50,000 observation master dataset
raw_df = df.copy()
print(f"Ingested Dataset Shape: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")

print("\\n=== STAGE 2: EXECUTE AUTOMATED DISTRIBUTION DIAGNOSTICS REPORT ===")
proj_dist_report = numerical_distribution_report(raw_df)
display(proj_dist_report[["Feature", "Mean", "Median (P50)", "Skewness", "Kurtosis", "Zeros?", "Negatives?", "Shape Diagnostic"]].head(10))

print("\\n=== STAGE 3: AUTOMATED FEATURE TAXONOMY IDENTIFICATION ===")
all_num_raw = raw_df.select_dtypes(include=[np.number]).columns.drop("default_risk", errors="ignore").tolist()
count_cols = ["transaction_count", "website_visits"]
negative_support_cols = [c for c in all_num_raw if (raw_df[c] < 0).any()]
approx_symmetric_cols = ["age", "credit_score"]
heavy_right_skew_cols = [c for c in all_num_raw if c not in count_cols and c not in negative_support_cols and c not in approx_symmetric_cols]
categorical_cols = raw_df.select_dtypes(include=["object"]).columns.tolist()

print(f"1. Heavy Right-Skewed Continuous (Log1p Candidates) : {heavy_right_skew_cols}")
print(f"2. Negative/Zero Mixed Domain (Yeo-Johnson Candidates): {negative_support_cols}")
print(f"3. Poisson Count Variables (Sqrt Candidates)          : {count_cols}")
print(f"4. Approximately Symmetric (Direct Scaling Only)      : {approx_symmetric_cols}")
print(f"5. Categorical Features (Rare Grouping + One-Hot)     : {categorical_cols}")

print("\\n=== STAGE 4: TRANSFORMATION & SCALER SELECTION STRATEGY ===")
print("Strategy formulated: Specialized sub-pipelines routed via ColumnTransformer.")
"""))

    # Code: Stages 5 to 7
    cells.append(('code', """# Master Project - Stages 5 to 7: Pipeline Assembly & ColumnTransformer Integration
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder, FunctionTransformer

print("=== STAGE 5: BUILD SPECIALIZED NUMERICAL SUB-PIPELINES ===")
# 5a. Log1p Pipeline for right-skewed positive features
pipe_log = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("log1p", FunctionTransformer(np.log1p, validate=True)),
    ("scaler", StandardScaler())
])

# 5b. Sqrt Pipeline for count variables
pipe_sqrt = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("sqrt", FunctionTransformer(np.sqrt, validate=True)),
    ("scaler", StandardScaler())
])

# 5c. Yeo-Johnson Pipeline for negative/overdraft variables
pipe_yj = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("yeo_johnson", PowerTransformer(method="yeo-johnson")),
    ("scaler", StandardScaler())
])

# 5d. Direct Standard Scaling for symmetric features
pipe_sym = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

print("=== STAGE 6: BUILD CATEGORICAL SUB-PIPELINE ===")
pipe_cat = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("rare_encoder", RareCategoryEncoder(min_frequency=0.015, other_label="Other")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

print("=== STAGE 7: ASSEMBLE UNIFIED COLUMNTRANSFORMER ARCHITECTURE ===")
master_preprocessor = ColumnTransformer(
    transformers=[
        ("log_branch", pipe_log, heavy_right_skew_cols),
        ("sqrt_branch", pipe_sqrt, count_cols),
        ("yj_branch", pipe_yj, negative_support_cols),
        ("sym_branch", pipe_sym, approx_symmetric_cols),
        ("cat_branch", pipe_cat, categorical_cols)
    ],
    remainder="drop"
)
print("Unified ColumnTransformer successfully constructed.")
"""))

    # Code: Stages 8 to 10
    cells.append(('code', """# Master Project - Stages 8 to 10: Model Integration, 5-Fold CV, & Baseline Comparison
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

print("=== STAGE 8: ATTACH REGULARIZED CLASSIFIER ===")
master_system = Pipeline([
    ("preprocessor", master_preprocessor),
    ("classifier", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42))
])

# Prepare Train / Test Split
X = raw_df.drop(columns=["default_risk"])
y = raw_df["default_risk"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

print("=== STAGE 9: EXECUTE STRATIFIED 5-FOLD CROSS-VALIDATION ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring_metrics = ["roc_auc", "accuracy", "f1"]

cv_results_master = cross_validate(master_system, X_train, y_train, cv=cv, scoring=scoring_metrics)

print("=== STAGE 10: RIGOROUSLY COMPARE AGAINST NAIVE BASELINE ===")
# Build naive baseline (no power transforms, standard scaler only, standard OHE)
all_num_cols = heavy_right_skew_cols + count_cols + negative_support_cols + approx_symmetric_cols
naive_preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), all_num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical_cols)
    ]
)
naive_system = Pipeline([
    ("preprocessor", naive_preprocessor),
    ("classifier", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42))
])

cv_results_naive = cross_validate(naive_system, X_train, y_train, cv=cv, scoring=scoring_metrics)

comparison_df = pd.DataFrame({
    "Naive Baseline Preprocessing": [
        cv_results_naive["test_roc_auc"].mean(),
        cv_results_naive["test_accuracy"].mean(),
        cv_results_naive["test_f1"].mean()
    ],
    "Master Production Preprocessing": [
        cv_results_master["test_roc_auc"].mean(),
        cv_results_master["test_accuracy"].mean(),
        cv_results_master["test_f1"].mean()
    ]
}, index=["Mean CV ROC-AUC", "Mean CV Accuracy", "Mean CV F1-Score"])

print("=== CAPSTONE PREPROCESSING BENCHMARK RESULTS ===")
display(comparison_df.round(4))
"""))

    # Code: Stages 11 and 12
    cells.append(('code', """# Master Project - Stages 11 & 12: Integrity Validation & Production Deployment Test
print("=== STAGE 11: PROGRAMMATICALLY VALIDATE OUTPUT MATRIX INTEGRITY ===")
# Fit master system on full training set
master_system.fit(X_train, y_train)

# Transform test set and validate
X_test_transformed = master_system.named_steps["preprocessor"].transform(X_test)
validation_audit = validate_transformed_data(X_test_transformed, expected_min_features=25)

print("Transformed Feature Matrix Health Audit:")
for k, v in validation_audit.items():
    print(f"  {k:25s} : {v}")

print("\\n=== STAGE 12: PRODUCTION DEPLOYMENT TEST (UNSEEN SHOCK BATCH) ===")
# Generate a challenging production batch containing:
# 1. Unseen cities not in training
# 2. Extreme financial shocks (debt = $500,000)
# 3. Severe negative overdrafts (balance = -$5,000)
production_shock_batch = pd.DataFrame({
    "age": [25, 62, 44],
    "credit_score": [520, 810, 640],
    "annual_income": [32000.0, 480000.0, 75000.0],
    "monthly_spend": [1800.0, 12500.0, 3100.0],
    "account_balance": [-4500.0, 125000.0, 0.0], # Negative, positive, zero
    "loan_amount": [15000.0, 75000.0, 25000.0],
    "debt": [85000.0, 12000.0, 550000.0], # Massive debt outlier
    "transaction_count": [12, 65, 34],
    "avg_transaction_value": [45.0, 250.0, 85.0],
    "customer_lifetime_value": [1200.0, 85000.0, 14000.0],
    "website_visits": [4, 45, 18],
    "support_calls": [8, 0, 2],
    "discount_amount": [0.0, 150.0, 0.0],
    "delivery_time": [2.5, 1.2, 3.8],
    "city": ["Atlantis_Metropolis", "Gotham_City", "New York"], # 2 completely unseen cities!
    "employment_type": ["Unemployed", "Salaried", "Self-Employed"],
    "customer_segment": ["Standard", "VIP", "Gold"],
    "product_category": ["Personal Loan", "Wealth Management", "Credit Card"]
})

print("Unseen Production Batch Ingested (contains unseen cities and shock values):")
display(production_shock_batch[["city", "account_balance", "debt", "annual_income"]])

# Predict through master system pipeline
prod_preds = master_system.predict(production_shock_batch)
prod_probs = master_system.predict_proba(production_shock_batch)[:, 1]

production_shock_batch["Predicted_Default_Risk"] = prod_preds
production_shock_batch["Default_Probability"] = np.round(prod_probs, 4)

print("\\nProduction Scoring Successfully Completed Without Error:")
display(production_shock_batch[["city", "debt", "account_balance", "Predicted_Default_Risk", "Default_Probability"]])
print("SUCCESS: The pipeline smoothly handled unseen cities and extreme shock inputs without crashing!")
"""))

    return cells
