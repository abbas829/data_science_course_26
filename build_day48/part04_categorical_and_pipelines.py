"""
part04_categorical_and_pipelines.py
Sections 33 - 47:
- Section 33: Categorical Feature Transformation (cardinality, explosion, memory)
- Section 34: Rare Category Handling (group_rare_categories reusable function)
- Section 35: Frequency Encoding (train-only calculation, pros/cons)
- Section 36: Target Encoding — Concept Only + Safe Demo (leakage risk, smoothed out-of-fold)
- Section 37: One-Hot Encoding Revisited (handle_unknown="ignore", unseen test categories)
- Section 38: Ordinal vs Nominal Encoding Pitfalls
- Section 39: Rare Categories + One-Hot Pipeline (Custom RareCategoryEncoder)
- Section 40: Complete Transformation Pipeline (ColumnTransformer + Pipeline: Num + Cat)
- Section 41: Custom Transformation Pipeline (FunctionTransformer for safe log1p with inverse)
- Section 42: Transformation + Model Pipeline (End-to-end with LogisticRegression)
- Section 43: Before vs After Transformation Experiment (5-Fold CV comparison)
- Section 44: Transformation Validation (validate_transformed_data function)
- Section 45: Inverse Transformation (scaler.inverse_transform, power inverse)
- Section 46: Interpretability After Transformation (log-linear, log-log elasticity)
- Section 47: Data Transformation Audit Table
"""

def get_cells():
    cells = []

    # Markdown: Section 33 Categorical Transformation
    cells.append(('markdown', """---
## 33. Categorical Feature Transformation: High-Cardinality Challenges

In real-world data science, categorical variables rarely present themselves as neat binary pairs. Features like `city`, `zip_code`, `occupation`, and `merchant_id` frequently contain dozens, hundreds, or thousands of unique discrete levels.

### The Three Critical Production Challenges:
1. **One-Hot Explosion (Curse of Dimensionality)**:
   Encoding a feature with 500 levels creates 500 sparse indicator columns. This dramatically expands memory footprint, dilutes statistical degrees of freedom, and leads to high-variance overfitted models.
2. **Rare Categories (Tail Instability)**:
   Categories that appear only 2 or 3 times in a training set provide virtually zero reliable statistical support. A model may memorize noisy label associations (e.g. 1 default out of 1 customer in `"Town_39"` $\\implies 100\\%$ default probability), leading to catastrophic generalization errors.
3. **Unseen Categories in Production**:
   New customers from unobserved cities will inevitably arrive in production. If your encoding scheme cannot gracefully handle unobserved levels, the production inference pipeline crashes.
"""))

    # Markdown: Section 34 Rare Category Handling
    cells.append(('markdown', """---
## 34. Rare Category Handling: Grouping into `"Other"`

A robust, enterprise-standard practice is to identify categorical levels whose frequency falls below a minimum threshold and collapse them into a single aggregate level: `"Other"`.

### Threshold Rules of Thumb:
* **Relative Frequency**: Categories appearing in less than $1\\%$ (or $0.5\\%$) of training records:
  $$\\frac{\\text{Count}(c)}{N_{\\text{train}}} < \\theta_{\\text{min}}$$
* **Absolute Count**: Categories with fewer than $k$ samples (e.g. $k < 50$).

Below is our reusable function: `group_rare_categories(series, min_frequency)`.
"""))

    # Code: Section 34 Demo
    cells.append(('code', """# Section 34: Reusable Rare Category Grouping Function
import pandas as pd
import numpy as np

def group_rare_categories(series, min_frequency=0.01, other_label="Other"):
    \"\"\"
    Groups rare categorical levels that fall below min_frequency into an 'Other' bucket.
    
    Parameters
    ----------
    series : pd.Series
        Categorical input series.
    min_frequency : float, default=0.01
        Minimum relative frequency required to retain an independent category.
    other_label : str, default='Other'
        Replacement label for rare levels.
        
    Returns
    -------
    pd.Series, set:
        Clean series and set of preserved frequent categories.
    \"\"\"
    freqs = series.value_counts(normalize=True)
    frequent_categories = set(freqs[freqs >= min_frequency].index)
    clean_series = series.apply(lambda x: x if x in frequent_categories else other_label)
    return clean_series, frequent_categories

# Apply to City feature
raw_cities = df["city"]
clean_cities, kept_cities = group_rare_categories(raw_cities, min_frequency=0.02)

print("--- RARE CATEGORY COLLAPSE: CITY FEATURE ---")
print(f"Original Unique Cities : {raw_cities.nunique()}")
print(f"Kept Frequent Cities   : {len(kept_cities)}")
print(f"Post-Grouping Levels   : {clean_cities.nunique()} (including '{clean_cities.value_counts().index[-1]}')")
print("\\nTop Categories After Grouping:")
print(clean_cities.value_counts(normalize=True).head(8).round(4))
"""))

    # Markdown: Section 35 Frequency Encoding
    cells.append(('markdown', """---
## 35. Frequency Encoding: Capturing Prevalence Without Dimensionality

**Frequency Encoding** (also known as Count Encoding) replaces each categorical level with its observed frequency (or relative prevalence) in the training dataset:
$$\\text{Enc}(c) = \\frac{\\text{Count}_{\\text{train}}(c)}{N_{\\text{train}}}$$

### Strengths & Limitations:
* **Strengths**: Keeps feature space strictly 1-dimensional (no one-hot expansion); captures empirical commonality.
* **Limitations**: If two distinct categories have identical frequency (e.g. `"Town_01"` has $0.25\\%$ and `"Town_02"` has $0.25\\%$), frequency encoding assigns them identical numbers, destroying semantic distinction.
* **Leakage Requirement**: The frequency mapping dictionary **must be learned strictly from training data**! Unseen categories in test data receive $0.0$ or a training prior.
"""))

    # Code: Section 35 Demo
    cells.append(('code', """# Section 35: Leakage-Safe Frequency Encoding Demonstration
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

X_train_c, X_test_c = train_test_split(df[["city"]], test_size=0.20, random_state=42)

# Step 1: Learn frequency map STRICTLY on X_train_c
freq_map = X_train_c["city"].value_counts(normalize=True).to_dict()

# Step 2: Map train and test using training frequencies
X_train_freq = X_train_c["city"].map(freq_map)
# Fill unseen categories with 0.0 or minimum frequency
X_test_freq = X_test_c["city"].map(freq_map).fillna(0.0)

print("--- FREQUENCY ENCODING LEARNED FROM TRAINING SPLIT ---")
for k in list(freq_map.keys())[:5]:
    print(f"City: {k:20s} -> Frequency Value: {freq_map[k]:.4f}")

print(f"\\nAny missing frequencies in test set? {X_test_freq.isna().any()}")
"""))

    # Markdown: Section 36 Target Encoding
    cells.append(('markdown', """---
## 36. Target Encoding: Conceptual Mechanics & Safe Leakage Prevention

**Target Encoding** (Mean Target Encoding) replaces each categorical level with the expected value of the target given that category:
$$\\hat{S}(c) = \\mathbb{E}[Y \\mid X = c] = \\frac{\\sum_{i \\in c} y_i}{n_c}$$

### The Fatal Data Leakage Risk:
If computed naively across the entire dataset, target encoding creates catastrophic **target leakage**:
* Suppose category `"Town_40"` contains exactly one record with $y = 1$.
* Target encoding assigns `"Town_40"` a score of $1.0$.
* A tree or linear model discovers that score $= 1.0$ perfectly predicts $y = 1$, creating 100% training accuracy while completely failing on new test data!

### The Two Enterprise Safeguards:
1. **Empirical Bayes / m-Estimate Smoothing**:
   Blends the category mean with the global prior target mean $\\bar{y}$ based on sample size $n_c$ and smoothing weight $m$:
   $$S_c = \\frac{n_c \\cdot \\bar{y}_c + m \\cdot \\bar{y}_{\\text{global}}}{n_c + m}$$
2. **Out-of-Fold (Cross-Fitting) Computation**:
   Encodes training samples using target means calculated strictly on out-of-fold partitions (e.g. 5-fold CV) so that sample $i$'s own target $y_i$ never influences its own encoded value.

Below is a self-contained, leakage-safe implementation without external libraries.
"""))

    # Code: Section 36 Demo
    cells.append(('code', """# Section 36: Self-Contained Leakage-Safe Target Encoder with Smoothing
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

class SafeTargetEncoder:
    def __init__(self, smoothing=10.0, cv=5, random_state=42):
        self.smoothing = smoothing
        self.cv = cv
        self.random_state = random_state
        self.mapping_ = {}
        self.global_mean_ = 0.0
        
    def fit(self, X_series, y_series):
        self.global_mean_ = y_series.mean()
        stats = pd.DataFrame({"cat": X_series, "y": y_series}).groupby("cat")["y"].agg(["count", "mean"])
        
        # Smoothed target mean: (count * mean + m * global_mean) / (count + m)
        counts = stats["count"]
        means = stats["mean"]
        smoothed = (counts * means + self.smoothing * self.global_mean_) / (counts + self.smoothing)
        self.mapping_ = smoothed.to_dict()
        return self
        
    def fit_transform(self, X_series, y_series):
        self.fit(X_series, y_series)
        # Out-of-fold cross-fitting for training data
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        oof_encoded = pd.Series(index=X_series.index, dtype=float)
        
        for tr_idx, val_idx in kf.split(X_series):
            X_tr, y_tr = X_series.iloc[tr_idx], y_series.iloc[tr_idx]
            fold_global = y_tr.mean()
            fold_stats = pd.DataFrame({"cat": X_tr, "y": y_tr}).groupby("cat")["y"].agg(["count", "mean"])
            fold_smoothed = (fold_stats["count"] * fold_stats["mean"] + self.smoothing * fold_global) / (fold_stats["count"] + self.smoothing)
            fold_dict = fold_smoothed.to_dict()
            oof_encoded.iloc[val_idx] = X_series.iloc[val_idx].map(fold_dict).fillna(fold_global)
            
        return oof_encoded
        
    def transform(self, X_series):
        # Production transform uses fitted mapping
        return X_series.map(self.mapping_).fillna(self.global_mean_)

# Demonstrate Safe Target Encoding on Employment Type
emp_s = df["employment_type"]
y_s = df["default_risk"]

ste = SafeTargetEncoder(smoothing=20.0, cv=5)
emp_encoded_oof = ste.fit_transform(emp_s, y_s)

print("--- SAFE SMOOTHED TARGET ENCODING (EMPLOYMENT TYPE) ---")
print(f"Global Default Rate: {ste.global_mean_:.4f}")
for cat, enc_val in ste.mapping_.items():
    print(f"Employment: {cat:15s} -> Smoothed Target Mean: {enc_val:.4f}")
"""))

    # Markdown: Section 37 One-Hot Encoding Revisited
    cells.append(('markdown', """---
## 37. One-Hot Encoding Revisited: Production Safety with `handle_unknown="ignore"`

On **Day 46**, you used `OneHotEncoder()` in a standard script. In production systems, standard one-hot encoding fails catastrophic tests when **unseen categories** arrive in test or production inference.

### The Catastrophic Failure: `handle_unknown="error"` (Default in Older Scikit-Learn)
If a customer in the test set lives in `"Atlantis"` and `"Atlantis"` was never in the training set:
`ValueError: Found unknown categories ['Atlantis'] in column 0 during transform`
The entire production API crashes.

### The Production Solution: `handle_unknown="ignore"`
Setting `handle_unknown="ignore"` instructs `OneHotEncoder` to encode any unseen category as **all zeros** across all generated one-hot columns:
$$\\mathbf{x}_{\\text{Atlantis}} = [0, 0, 0, \\dots, 0]$$
The model treats the unknown category as a baseline zero vector, preserving pipeline continuity without crashing.
"""))

    # Code: Section 37 Demo
    cells.append(('code', """# Section 37: OneHotEncoder handle_unknown="ignore" Production Verification
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

train_segments = pd.DataFrame({"segment": ["Standard", "Silver", "Gold", "Platinum"]})
test_segments = pd.DataFrame({"segment": ["Silver", "VIP_Elite", "Gold", "Super_Diamond"]})

# Production-grade OneHotEncoder
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ohe.fit(train_segments)

train_ohe = pd.DataFrame(ohe.transform(train_segments), columns=ohe.get_feature_names_out())
test_ohe = pd.DataFrame(ohe.transform(test_segments), columns=ohe.get_feature_names_out(), index=test_segments["segment"])

print("--- TRAINING ONE-HOT ENCODING ---")
display(train_ohe)

print("\\n--- TEST ONE-HOT ENCODING (UNSEEN CATEGORIES 'VIP_Elite' & 'Super_Diamond' BECOME ALL 0s) ---")
display(test_ohe)
"""))

    # Markdown: Section 38 Ordinal vs Nominal
    cells.append(('markdown', """---
## 38. Ordinal vs Nominal: Pitfalls of Arbitrary Integer Encoding

* **Nominal Features**: Categories have no natural ordering (`product_category`: Credit Card, Checking, Auto Loan).
* **Ordinal Features**: Categories have a strict, inherent ranking (`customer_segment`: Standard < Silver < Gold < Platinum < VIP).

### The Peril of Arbitrary Integer Encoding:
Applying `OrdinalEncoder` to nominal features assigns arbitrary numbers:
$$\\text{Credit Card} \\to 0, \\quad \\text{Checking} \\to 1, \\quad \\text{Auto Loan} \\to 2$$
Linear models and distance metrics assume mathematical magnitude and distance:
$$|\\text{Auto Loan} - \\text{Credit Card}| = 2 \\quad \\text{vs} \\quad |\\text{Checking} - \\text{Credit Card}| = 1$$
This injects artificial geometric structure that corrupts model optimization.
* **Rule**: Use `OneHotEncoder` (or Target/Frequency encoding) for **Nominal** features.
* **Rule**: Use `OrdinalEncoder(categories=[[...ordered list...]])` **only** for strictly ordered **Ordinal** features.
"""))

    # Markdown: Section 39 Rare Categories + One-Hot Pipeline
    cells.append(('markdown', """---
## 39. Custom Rare Category Transformer for Production Pipelines

To integrate rare category grouping seamlessly into Scikit-Learn `Pipeline` and `ColumnTransformer` objects without data leakage, we build a custom transformer complying with Scikit-Learn's `BaseEstimator` and `TransformerMixin` API.
"""))

    # Code: Section 39 Demo
    cells.append(('code', """# Section 39: Custom Scikit-Learn Rare Category Encoder
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np

class RareCategoryEncoder(BaseEstimator, TransformerMixin):
    \"\"\"
    Scikit-Learn compliant transformer that learns frequent categories
    from the training split and groups rare categories into 'Other'.
    Works seamlessly with both DataFrames and NumPy arrays.
    \"\"\"
    def __init__(self, min_frequency=0.01, other_label="Other"):
        self.min_frequency = min_frequency
        self.other_label = other_label
        self.frequent_categories_ = []
        
    def fit(self, X, y=None):
        X_mat = np.asarray(X, dtype=object)
        n_rows, n_cols = X_mat.shape
        self.frequent_categories_ = []
        for j in range(n_cols):
            vals, counts = np.unique(X_mat[:, j], return_counts=True)
            freqs = counts / n_rows
            frequent = set(vals[freqs >= self.min_frequency])
            self.frequent_categories_.append(frequent)
        return self
        
    def transform(self, X):
        X_mat = np.asarray(X, dtype=object).copy()
        n_rows, n_cols = X_mat.shape
        out = np.empty_like(X_mat)
        for j in range(n_cols):
            frequent = self.frequent_categories_[j] if j < len(self.frequent_categories_) else set()
            col = X_mat[:, j]
            out[:, j] = np.where(np.isin(col, list(frequent)), col, self.other_label)
        return out

# Test Custom Transformer
rce = RareCategoryEncoder(min_frequency=0.02)
sample_city = df[["city"]].head(1000)
rce.fit(sample_city)
transformed_cities = rce.transform(sample_city)

print(f"Learned Frequent Cities Count: {len(rce.frequent_categories_[0])}")
print("Sample Transformed Output (first 5):", transformed_cities[:5].flatten())
"""))

    # Markdown: Section 40 Complete Transformation Pipeline
    cells.append(('markdown', """---
## 40. Complete Transformation Pipeline: Numerical & Categorical Branches

We now assemble the full enterprise preprocessing pipeline using `ColumnTransformer` and `Pipeline`:

```text
                               RAW INPUT DATA
                                     │
           ┌─────────────────────────┴─────────────────────────┐
           ▼                                                   ▼
   Numerical Branch                                    Categorical Branch
(Income, Spend, Debt, Age, etc.)                      (City, Employment, Segment)
           │                                                   │
  SimpleImputer(median)                               SimpleImputer(most_frequent)
           │                                                   │
PowerTransformer(yeo-johnson)                         RareCategoryEncoder(min_freq=0.01)
           │                                                   │
     StandardScaler                                   OneHotEncoder(handle_unknown="ignore")
           │                                                   │
           └─────────────────────────┬─────────────────────────┘
                                     ▼
                            ColumnTransformer
                                     │
                                     ▼
                          Combined Clean Feature Matrix
```
"""))

    # Code: Section 40 Demo
    cells.append(('code', """# Section 40: Building the Complete ColumnTransformer Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder
import pandas as pd
import numpy as np

# Define feature subsets
num_features = [
    "age", "credit_score", "annual_income", "monthly_spend", 
    "account_balance", "loan_amount", "debt", "transaction_count", 
    "avg_transaction_value", "customer_lifetime_value", 
    "website_visits", "support_calls", "discount_amount", "delivery_time"
]

cat_features = ["city", "employment_type", "customer_segment", "product_category"]

# 1. Numerical Pipeline: Median Imputation -> Yeo-Johnson Power Transform -> Standard Scaling
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("power_transform", PowerTransformer(method="yeo-johnson")),
    ("scaler", StandardScaler())
])

# 2. Categorical Pipeline: Frequent Imputation -> Rare Category Grouping -> OneHotEncoder
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("rare_encoder", RareCategoryEncoder(min_frequency=0.015, other_label="Other")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

# 3. Combine into ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipeline, num_features),
        ("cat", cat_pipeline, cat_features)
    ],
    remainder="drop"
)

print("Preprocessor Architecture Assembled Successfully:")
print(preprocessor)
"""))

    # Markdown: Section 41 Custom FunctionTransformer Pipeline
    cells.append(('markdown', """---
## 41. Custom Transformation Pipeline: `FunctionTransformer` with Inverses

For features where a domain-specific mathematical operation (such as `np.log1p`) is preferred over parametric estimation, Scikit-Learn provides `FunctionTransformer(func=..., inverse_func=...)`.

### Key Advantage:
Embedding `FunctionTransformer` inside a `Pipeline` guarantees that test data and production inference undergo the exact same mathematical transformation, while maintaining full support for `inverse_transform` to recover the native scale.
"""))

    # Code: Section 41 Demo
    cells.append(('code', """# Section 41: FunctionTransformer with Inverse Function
from sklearn.preprocessing import FunctionTransformer
import numpy as np

# Safe log1p with exact inverse expm1
log_transformer = FunctionTransformer(
    func=np.log1p,
    inverse_func=np.expm1,
    validate=True
)

sample_data = np.array([[0.0], [9.0], [99.0], [999.0]])
transformed = log_transformer.fit_transform(sample_data)
recovered = log_transformer.inverse_transform(transformed)

print("--- FUNCTION TRANSFORMER LOG1P <-> EXPM1 CYCLE ---")
for raw, tf, rec in zip(sample_data.flatten(), transformed.flatten(), recovered.flatten()):
    print(f"Raw: {raw:8.1f} -> Transformed: {tf:8.4f} -> Recovered: {rec:8.1f}")
"""))

    # Markdown: Section 42 End-to-End Model Pipeline
    cells.append(('markdown', """---
## 42. End-to-End Transformation + Model Pipeline

We now integrate our complete `ColumnTransformer` preprocessor with a predictive classification model (`LogisticRegression`) into an atomic, production-ready `Pipeline`.
"""))

    # Code: Section 42 Demo
    cells.append(('code', """# Section 42: End-to-End Preprocessing + Logistic Regression Pipeline
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

X_full = df.drop(columns=["default_risk"])
y_full = df["default_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X_full, y_full, test_size=0.20, random_state=42, stratify=y_full
)

full_model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

# Fit on training set only!
full_model_pipeline.fit(X_train, y_train)

# Evaluate on held-out test set
y_pred = full_model_pipeline.predict(X_test)
y_prob = full_model_pipeline.predict_proba(X_test)[:, 1]

test_auc = roc_auc_score(y_test, y_prob)
print(f"--- END-TO-END PIPELINE EVALUATION ON TEST SET ---")
print(f"Test Set ROC-AUC Score: {test_auc:.4f}")
print("\\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))
"""))

    # Markdown: Section 43 Before vs After Experiment
    cells.append(('markdown', """---
## 43. Before vs After Transformation: Rigorous Cross-Validation Experiment

To scientifically quantify the impact of distribution correction and scaling, we conduct a 5-fold cross-validation experiment comparing two preprocessing strategies on the identical model (`LogisticRegression`):

* **Version 1 (Minimal Preprocessing)**:
  Median imputation + Raw numerical features + Standard One-Hot Encoding (No power transform, No scaling).
* **Version 2 (Advanced Transformation & Scaling)**:
  Yeo-Johnson power transform + Standard scaling + Rare category grouping + `OneHotEncoder(handle_unknown="ignore")`.
"""))

    # Code: Section 43 Demo
    cells.append(('code', """# Section 43: 5-Fold Cross-Validation Comparison - Minimal vs Advanced
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np

cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Pipeline 1: Minimal Preprocessing (Raw Numerical, Standard OHE)
min_preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)
    ]
)
pipe_minimal = Pipeline([
    ("prep", min_preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])

# Pipeline 2: Advanced Preprocessing (Assembled in Section 40)
pipe_advanced = full_model_pipeline

# Execute 5-fold CV on training split
scores_min = cross_val_score(pipe_minimal, X_train, y_train, cv=cv_strategy, scoring="roc_auc", n_jobs=1)
scores_adv = cross_val_score(pipe_advanced, X_train, y_train, cv=cv_strategy, scoring="roc_auc", n_jobs=1)

cv_comparison = pd.DataFrame({
    "Minimal Preprocessing (No Transform, No Scale)": [scores_min.mean(), scores_min.std(), scores_min.min(), scores_min.max()],
    "Advanced Preprocessing (Yeo-Johnson + Scaling + Rare)": [scores_adv.mean(), scores_adv.std(), scores_adv.min(), scores_adv.max()]
}, index=["Mean ROC-AUC", "Std Dev", "Min Fold AUC", "Max Fold AUC"])

print("=== 5-FOLD CROSS-VALIDATION BENCHMARK RESULTS ===")
display(cv_comparison.round(4))
"""))

    # Markdown: Section 44 Transformation Validation
    cells.append(('markdown', """---
## 44. Transformation Validation: Enterprise Data Health Verification

In production systems, preprocessing pipelines must be programmatically validated before feeding downstream estimators. A silent transformation error (such as unexpected NaNs, infinite values from logarithms, zero-variance columns, or matrix rank collapse) can corrupt models without throwing overt syntax errors.

Below is our reusable validation function: `validate_transformed_data(X)`.
"""))

    # Code: Section 44 Demo
    cells.append(('code', """# Section 44: Reusable Transformed Data Validation Function
import numpy as np
import pandas as pd

def validate_transformed_data(X_transformed, expected_min_features=1):
    \"\"\"
    Validates the mathematical and structural integrity of a transformed feature matrix.
    
    Checks:
    - Finite values (no NaNs, no +inf, no -inf)
    - Shape and feature count
    - Constant / zero-variance features
    - Numerical stability
    
    Returns
    -------
    dict: Validation report and pass/fail status.
    \"\"\"
    if hasattr(X_transformed, "toarray"):
        X_mat = X_transformed.toarray()
    elif isinstance(X_transformed, pd.DataFrame):
        X_mat = X_transformed.values
    else:
        X_mat = np.asarray(X_transformed)
        
    n_rows, n_cols = X_mat.shape
    nan_count = np.isnan(X_mat).sum()
    pos_inf_count = np.isposinf(X_mat).sum()
    neg_inf_count = np.isneginf(X_mat).sum()
    
    # Check for zero-variance (constant) columns
    col_stds = np.std(X_mat, axis=0)
    zero_var_cols = int((col_stds == 0).sum())
    
    is_valid = (nan_count == 0) and (pos_inf_count == 0) and (neg_inf_count == 0) and (n_cols >= expected_min_features)
    
    report = {
        "Status": "PASSED" if is_valid else "FAILED",
        "Row Count": n_rows,
        "Feature Count": n_cols,
        "NaN Count": nan_count,
        "Pos Inf Count": pos_inf_count,
        "Neg Inf Count": neg_inf_count,
        "Zero Variance Columns": zero_var_cols,
        "Global Min": float(np.min(X_mat)),
        "Global Max": float(np.max(X_mat)),
        "Global Mean": float(np.mean(X_mat))
    }
    return report

# Validate preprocessor output on X_test
X_test_trans = preprocessor.transform(X_test)
val_results = validate_transformed_data(X_test_trans, expected_min_features=10)

print("=== PROGRAMMATIC TRANSFORMATION VALIDATION AUDIT ===")
for k, v in val_results.items():
    print(f"{k:25s} : {v}")
"""))

    # Markdown: Section 45 Inverse Transformation
    cells.append(('markdown', """---
## 45. Inverse Transformation: Recovering Native Business Scale

When predicting target variables or reporting feature contributions to business stakeholders, predictions must be returned to their native scale (e.g. \\$ dollars, days, or units).

### Scikit-Learn Inversion Paradigm:
Transformers implementing the inverse interface provide `inverse_transform()`:
* `StandardScaler`: $\\hat{x} = z \\cdot \\sigma + \\mu$
* `MinMaxScaler`: $\\hat{x} = x_{\\text{scaled}} \\cdot (x_{\\max} - x_{\\min}) + x_{\\min}$
* `PowerTransformer`: Inverts the Box-Cox or Yeo-Johnson equation analytically.
* `FunctionTransformer`: Inverts via user-supplied `inverse_func` (e.g. `np.expm1`).
"""))

    # Code: Section 45 Demo
    cells.append(('code', """# Section 45: Inverse Transformation Recovery Demo
from sklearn.preprocessing import PowerTransformer
import numpy as np

# Demonstrate inverse transformation with Yeo-Johnson
raw_sample = df[["account_balance"]].head(5).values

pt = PowerTransformer(method="yeo-johnson", standardize=True)
transformed_sample = pt.fit_transform(raw_sample)
recovered_sample = pt.inverse_transform(transformed_sample)

print("--- YEO-JOHNSON INVERSE TRANSFORMATION RECOVERY ---")
for r, t, rec in zip(raw_sample.flatten(), transformed_sample.flatten(), recovered_sample.flatten()):
    print(f"Raw: ${r:10.2f} -> Transformed: {t:8.4f} -> Recovered: ${rec:10.2f} | Diff: {abs(r - rec):.6f}")
"""))

    # Markdown: Section 46 Interpretability After Transformation
    cells.append(('markdown', """---
## 46. Interpretability After Transformation: The Four Functional Forms

Applying non-linear transformations changes the econometric and statistical interpretation of regression coefficients $\\beta_j$:

| Model Specification | Mathematical Form | Mathematical Interpretation of $\\beta_1$ | Practical Example |
|---|---|---|---|
| **Level-Level** | $y = \\beta_0 + \\beta_1 x$ | A 1 unit increase in $x$ yields a $\\beta_1$ unit change in $y$. | Each additional year of age increases spend by \\$\\beta_1$. |
| **Log-Level** | $\\ln(y) = \\beta_0 + \\beta_1 x$ | A 1 unit increase in $x$ yields an approximate $(100 \\times \\beta_1)\\%$ change in $y$. (Exact: $(e^{\\beta_1} - 1) \\times 100\\%$). | Each credit score point increases balance by $0.3\\%$. |
| **Level-Log** | $y = \\beta_0 + \\beta_1 \\ln(x)$ | A $1\\%$ increase in $x$ yields a $(\\beta_1 / 100)$ unit change in $y$. | A $1\\%$ increase in income increases spend by \\$\\frac{\\beta_1}{100}$. |
| **Log-Log** | $\\ln(y) = \\beta_0 + \\beta_1 \\ln(x)$ | A $1\\%$ increase in $x$ yields a $\\beta_1\\%$ change in $y$ (**Constant Elasticity**). | Price elasticity: A $1\\%$ price rise cuts demand by $\\beta_1\\%$. |
"""))

    # Markdown: Section 47 Data Transformation Audit Table
    cells.append(('markdown', """---
## 47. Comprehensive Enterprise Data Transformation Audit Table

Below is the definitive transformation audit mapping every feature in our master customer dataset, documenting its baseline distribution, selected transformation, chosen scaling strategy, and business rationale.

| Feature Name | Baseline Distribution | Sign / Zeros | Chosen Transformation | Chosen Scaler | Statistical / Engineering Justification |
|---|---|---|---|---|---|
| `age` | Approx. Normal | Strictly positive | None | `StandardScaler` | Symmetric bell shape; linear scaling preserves Gaussian geometry. |
| `credit_score` | Approx. Normal | Strictly positive | None | `StandardScaler` | FICO score is symmetric; no non-linear compression required. |
| `annual_income` | Heavy Right Skew | Strictly positive | `np.log1p` / Yeo-Johnson | `StandardScaler` | Compresses right tail; linearizes multiplicative income elasticity. |
| `monthly_spend` | Heavy Right Skew | Strictly positive | `np.log1p` | `StandardScaler` | Stabilizes heteroscedastic expenditure variance. |
| `account_balance` | Right Skew with Overdrafts | Positives, Zeros, Negatives | `PowerTransformer(yeo-johnson)` | Built-in Standardize | Handles negative overdrafts gracefully without ad-hoc shifts. |
| `loan_amount` | Moderate Right Skew | Strictly positive | `np.log1p` | `StandardScaler` | Compresses principal amounts to linearize repayment relations. |
| `debt` | Heavy-Tailed Pareto | Strictly positive | `np.log1p` / Yeo-Johnson | `RobustScaler` / Standard | Mitigates massive Pareto extreme outliers. |
| `transaction_count`| Count / Poisson | Non-negative integers | `np.sqrt` / `np.log1p` | `StandardScaler` | Stabilizes Poisson variance ($\\text{Var}(\\sqrt{X}) \\approx 0.25$). |
| `avg_transaction_value`| Right Skew | Strictly positive | `np.log1p` | `StandardScaler` | Compresses large purchase outliers. |
| `customer_lifetime_value`| Extreme Right Skew | Strictly positive | `np.log1p` | `StandardScaler` | Stabilizes exponential margin variance across customer cohorts. |
| `website_visits` | Count / Poisson | Non-negative integers | `np.sqrt` | `StandardScaler` | Milder compression for moderate counts. |
| `support_calls` | Zero-Inflated Count | Non-negative (many 0s) | `np.log1p` | `StandardScaler` | Maps zero calls to 0.0 while compressing high-frequency callers. |
| `discount_amount`| Zero-Inflated Continuous | Non-negative (45% 0s) | `np.log1p` | `StandardScaler` | Safely handles 0.0 discounts while compressing large promotional claims. |
| `delivery_time` | Moderate Right Skew | Strictly positive | None / `np.log1p` | `StandardScaler` | Modest skewness; standard scaling is sufficient. |
| `city` | High Cardinality Categorical | 50 unique strings | `RareCategoryEncoder(min=0.015)` | `OneHotEncoder(ignore)` | Collapses 40 rare rural towns into "Other", preventing one-hot explosion. |
| `employment_type`| Nominal Categorical | 6 unique strings | None | `OneHotEncoder(ignore)` | Low cardinality; standard one-hot encoding preserves distinct job types. |
| `customer_segment`| Ordinal Categorical | 5 ranked tiers | Ordinal / One-Hot | `OneHotEncoder(ignore)` | Low cardinality; treated safely via one-hot. |
| `product_category`| Nominal Categorical | 6 unique products | None | `OneHotEncoder(ignore)` | Low cardinality nominal; clean one-hot encoding. |
"""))

    return cells
