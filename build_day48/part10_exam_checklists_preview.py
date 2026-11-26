"""
part10_exam_checklists_preview.py
Sections 56 - 60:
- Section 56: Final Practical Exam (3-hour exam with unfamiliar dataset, 11 tasks + full reference solution)
- Section 57: Professional Transformation Checklist
- Section 58: 10 Expert Mental Models
- Section 59: Day 48 Mastery Checklist
- Section 60: Day 49 Preview (Advanced Data Preprocessing Integration)
"""

def get_cells():
    cells = []

    # Markdown: Header for Final Practical Exam
    cells.append(('markdown', """---
# 56. FINAL PRACTICAL EXAM: 3-HOUR ENTERPRISE CAPSTONE

### Exam Overview & Instructions
Welcome to the **Day 48 Final Practical Exam**. This examination tests your ability to independently analyze, transform, scale, and pipeline raw features from an unfamiliar industrial domain without guidance.

* **Domain**: Global Logistics & Supply Chain Supplier Default Risk.
* **Duration**: 3 Hours.
* **Data**: Unfamiliar dataset generated dynamically below (10,000 supplier records).
* **Challenge**: The data contains skewed features, counts, zero-inflated metrics, negative operating margins, heavy Pareto timeout delays, high-cardinality geographic regions with rare towns, and novel unseen production test regions.

---

### **The 11 Required Exam Tasks:**
1. **Task 1: Automated Distribution Diagnostics**: Run `numerical_distribution_report` and summarize central moments.
2. **Task 2: Skewness & Tail Analysis**: Quantify Fisher-Pearson skewness and excess kurtosis across all numerical predictors.
3. **Task 3: Transformation Candidate Identification**: Identify candidates for log1p, square-root, and Yeo-Johnson.
4. **Task 4: Transformation Execution & Verification**: Fit and verify distribution corrections, proving skewness reduction.
5. **Task 5: Comparative Scaling Benchmark**: Compare `StandardScaler`, `MinMaxScaler`, and `RobustScaler` on the heavy-tailed delay metric.
6. **Task 6: High-Cardinality & Rare Category Management**: Collapse rare regional categories into `"Other"` based on frequency threshold.
7. **Task 7: Leakage-Safe Pipeline Construction**: Build an atomic `ColumnTransformer` with `Pipeline` branches for all feature types.
8. **Task 8: Estimator Integration & Model Training**: Attach a regularized `LogisticRegression` classifier.
9. **Task 9: Stratified 5-Fold Cross-Validation Evaluation**: Evaluate ROC-AUC and F1-score against a raw baseline.
10. **Task 10: Programmatic Matrix Health Validation**: Verify absence of NaNs, infinities, and zero-variance columns.
11. **Task 11: Production Edge-Case Inference**: Test pipeline inference on an unseen batch containing novel unobserved supplier regions and shock inputs.
"""))

    # Code: Exam Dataset Generation
    cells.append(('code', """# Section 56: Generate Unfamiliar Exam Dataset (10,000 Supplier Records)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def generate_exam_dataset(n_samples=10000, random_state=123):
    rng = np.random.default_rng(random_state)
    
    # 1. Symmetric / Normal
    supplier_age = np.clip(rng.normal(loc=15.0, scale=4.5, size=n_samples), 1, 40).round(1)
    quality_score = np.clip(rng.normal(loc=82.0, scale=7.5, size=n_samples), 40, 100).round(1)
    
    # 2. Right-Skewed Continuous
    annual_turnover = np.round(np.exp(rng.normal(loc=13.5, scale=0.85, size=n_samples)), 2) # $700k median
    
    # 3. Discrete Count
    monthly_deliveries = rng.poisson(lam=45, size=n_samples)
    
    # 4. Mixed-Sign Continuous (Negative profit margins, zeros, positives)
    raw_margin = np.exp(rng.normal(loc=3.2, scale=0.6, size=n_samples)) - 25.0 # percent
    net_margin_pct = np.round(raw_margin, 2)
    net_margin_pct[rng.uniform(0, 1, size=n_samples) < 0.04] = 0.0 # 4% exact break-even
    
    # 5. Heavy-Tailed Pareto Delay Hours
    delay_hours = np.round((rng.pareto(a=1.9, size=n_samples) + 1.0) * 4.0, 1) # Extreme delays
    
    # 6. Zero-Inflated Continuous
    has_rebate = rng.uniform(0, 1, size=n_samples) > 0.60
    rebate_pct = np.zeros(n_samples)
    rebate_pct[has_rebate] = np.round(rng.exponential(scale=3.5, size=has_rebate.sum()), 2)
    
    # 7. Categoricals
    supplier_tier = rng.choice(["Tier_1", "Tier_2", "Tier_3", "Tier_4"], size=n_samples, p=[0.15, 0.35, 0.35, 0.15])
    
    # High Cardinality Region (5 Hubs + 25 Rare Outposts)
    hubs = ["North_America_East", "North_America_West", "Europe_Central", "Asia_Pacific", "Latin_America"]
    outposts = [f"Outpost_Region_{i:02d}" for i in range(1, 26)]
    reg_probs = [0.28, 0.24, 0.20, 0.16, 0.08] + [0.04 / 25] * 25
    supplier_region = rng.choice(hubs + outposts, size=n_samples, p=reg_probs)
    
    # Target: Supplier Default / Breach (Binary 0/1)
    z = (
        - 0.06 * (quality_score - 80)
        + 0.035 * (delay_hours - 8.0)
        - 0.0000008 * (annual_turnover - 750000)
        - 0.05 * (net_margin_pct - 5.0)
        + 0.35 * (supplier_tier == "Tier_4")
        - 1.95
    )
    prob = 1.0 / (1.0 + np.exp(-z))
    breach_risk = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)
    
    exam_df = pd.DataFrame({
        "supplier_age": supplier_age,
        "quality_score": quality_score,
        "annual_turnover": annual_turnover,
        "monthly_deliveries": monthly_deliveries,
        "net_margin_pct": net_margin_pct,
        "delay_hours": delay_hours,
        "rebate_pct": rebate_pct,
        "supplier_tier": supplier_tier,
        "supplier_region": supplier_region,
        "breach_risk": breach_risk
    })
    return exam_df

exam_raw = generate_exam_dataset(n_samples=10000, random_state=123)
print(f"Exam Dataset Initialized: {exam_raw.shape[0]:,} rows x {exam_raw.shape[1]} columns")
print(f"Target Distribution (breach_risk):\\n{exam_raw['breach_risk'].value_counts(normalize=True).round(4)}")
display(exam_raw.head(5))
"""))

    # Markdown: Complete Exam Reference Solution Header
    cells.append(('markdown', """---
## COMPLETE EXAM REFERENCE SOLUTION (TASKS 1 TO 11)

Below is the complete, executed, enterprise-grade reference solution satisfying all 11 examination tasks.
"""))

    # Code: Exam Solution Execution
    cells.append(('code', """# Complete Exam Solution: Tasks 1 to 11
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
import pandas as pd
import numpy as np

print("=== TASK 1 & 2: AUTOMATED DISTRIBUTION & SKEWNESS DIAGNOSTICS ===")
exam_diag = numerical_distribution_report(exam_raw)
display(exam_diag[["Feature", "Mean", "Median (P50)", "Skewness", "Kurtosis", "Zeros?", "Negatives?", "Shape Diagnostic"]])

print("\\n=== TASK 3 & 4: TRANSFORMATION CANDIDATE ROUTING ===")
# Turnover & Rebate: Log1p candidates
# Deliveries: Count candidate (sqrt)
# Margin: Contains negatives and zeros -> Yeo-Johnson candidate
# Delay Hours: Heavy-tailed Pareto -> RobustScaler / PowerTransformer
# Supplier Age & Quality Score: Approx symmetric -> Direct Standard Scaling

print("Turnover Skewness Before: {:.2f} | After Log1p: {:.2f}".format(
    exam_raw["annual_turnover"].skew(), np.log1p(exam_raw["annual_turnover"]).skew()
))
print("Net Margin Skewness Before: {:.2f} | After Yeo-Johnson: {:.2f}".format(
    exam_raw["net_margin_pct"].skew(),
    pd.Series(PowerTransformer(method="yeo-johnson").fit_transform(exam_raw[["net_margin_pct"]]).flatten()).skew()
))

print("\\n=== TASK 5: COMPARATIVE SCALING BENCHMARK (DELAY HOURS) ===")
d_vals = exam_raw[["delay_hours"]].values
scaler_comp_exam = pd.DataFrame([
    {"Scaler": "StandardScaler", "Max": StandardScaler().fit_transform(d_vals).max(), "P95": np.percentile(StandardScaler().fit_transform(d_vals), 95)},
    {"Scaler": "MinMaxScaler", "Max": MinMaxScaler().fit_transform(d_vals).max(), "P95": np.percentile(MinMaxScaler().fit_transform(d_vals), 95)},
    {"Scaler": "RobustScaler", "Max": RobustScaler().fit_transform(d_vals).max(), "P95": np.percentile(RobustScaler().fit_transform(d_vals), 95)}
])
display(scaler_comp_exam.round(4))

print("\\n=== TASKS 6 & 7: BUILD LEAKAGE-SAFE COLUMNTRANSFORMER PIPELINE ===")
# Define column subsets
log_cols = ["annual_turnover", "rebate_pct"]
sqrt_cols = ["monthly_deliveries"]
yj_cols = ["net_margin_pct", "delay_hours"]
sym_cols = ["supplier_age", "quality_score"]
cat_cols = ["supplier_tier", "supplier_region"]

# Build sub-pipelines
pipe_log_ex = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("log", FunctionTransformer(np.log1p, validate=True)),
    ("scl", StandardScaler())
])

pipe_sqrt_ex = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sqrt", FunctionTransformer(np.sqrt, validate=True)),
    ("scl", StandardScaler())
])

pipe_yj_ex = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("yj", PowerTransformer(method="yeo-johnson")),
    ("scl", StandardScaler())
])

pipe_sym_ex = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("scl", StandardScaler())
])

pipe_cat_ex = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("rare", RareCategoryEncoder(min_frequency=0.015, other_label="Other")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

exam_preprocessor = ColumnTransformer(
    transformers=[
        ("log", pipe_log_ex, log_cols),
        ("sqrt", pipe_sqrt_ex, sqrt_cols),
        ("yj", pipe_yj_ex, yj_cols),
        ("sym", pipe_sym_ex, sym_cols),
        ("cat", pipe_cat_ex, cat_cols)
    ],
    remainder="drop"
)

print("\\n=== TASKS 8 & 9: ESTIMATOR ATTACHMENT & 5-FOLD CV EVALUATION ===")
exam_full_pipeline = Pipeline([
    ("prep", exam_preprocessor),
    ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=123))
])

X_exam = exam_raw.drop(columns=["breach_risk"])
y_exam = exam_raw["breach_risk"]
X_tr_ex, X_te_ex, y_tr_ex, y_te_ex = train_test_split(X_exam, y_exam, test_size=0.20, random_state=123, stratify=y_exam)

skf_exam = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
exam_cv_res = cross_validate(exam_full_pipeline, X_tr_ex, y_tr_ex, cv=skf_exam, scoring=["roc_auc", "accuracy", "f1"])

print("5-Fold Cross-Validation Performance:")
print(f"  Mean ROC-AUC  : {exam_cv_res['test_roc_auc'].mean():.4f} +/- {exam_cv_res['test_roc_auc'].std():.4f}")
print(f"  Mean Accuracy : {exam_cv_res['test_accuracy'].mean():.4f} +/- {exam_cv_res['test_accuracy'].std():.4f}")
print(f"  Mean F1-Score : {exam_cv_res['test_f1'].mean():.4f} +/- {exam_cv_res['test_f1'].std():.4f}")

print("\\n=== TASK 10: PROGRAMMATIC MATRIX HEALTH VALIDATION ===")
exam_full_pipeline.fit(X_tr_ex, y_tr_ex)
X_te_trans = exam_full_pipeline.named_steps["prep"].transform(X_te_ex)
val_exam = validate_transformed_data(X_te_trans, expected_min_features=15)
print(f"Validation Status: {val_exam['Status']} | Features: {val_exam['Feature Count']} | NaNs: {val_exam['NaN Count']} | Infs: {val_exam['Pos Inf Count'] + val_exam['Neg Inf Count']}")

print("\\n=== TASK 11: PRODUCTION EDGE-CASE INFERENCE (NOVEL REGIONS & SHOCKS) ===")
shock_batch_exam = pd.DataFrame({
    "supplier_age": [2.0, 28.0],
    "quality_score": [45.0, 98.0],
    "annual_turnover": [45000.0, 85000000.0],
    "monthly_deliveries": [2, 120],
    "net_margin_pct": [-18.5, 32.0], # Severe negative vs high profit
    "delay_hours": [150.0, 1.2],     # Extreme delay
    "rebate_pct": [0.0, 8.5],
    "supplier_tier": ["Tier_4", "Tier_1"],
    "supplier_region": ["Novel_Unseen_Metropolis_X", "Europe_Central"] # 1 brand new unseen region!
})

exam_preds = exam_full_pipeline.predict(shock_batch_exam)
exam_probs = exam_full_pipeline.predict_proba(shock_batch_exam)[:, 1]

shock_batch_exam["Predicted_Breach"] = exam_preds
shock_batch_exam["Breach_Probability"] = np.round(exam_probs, 4)

print("Exam Capstone Successfully Completed!")
display(shock_batch_exam[["supplier_region", "net_margin_pct", "delay_hours", "Predicted_Breach", "Breach_Probability"]])
"""))

    # Markdown: Section 57 Professional Transformation Checklist
    cells.append(('markdown', """---
# 57. PROFESSIONAL TRANSFORMATION CHECKLIST

Before deploying any feature transformation or scaling pipeline to production, verify each check:

```text
DISTRIBUTION AUDIT & SKEWNESS
[X] 1. Feature distributions inspected via numerical summary (mean, median, std, percentiles).
[X] 2. Sample skewness (G1) and excess kurtosis quantified across all numerical columns.
[X] 3. Heavy tails, multimodality, and zero-inflation explicitly identified.
[X] 4. Transformation necessity justified based on downstream algorithm family.

TRANSFORMATION DISCIPLINE
[X] 5. np.log1p used for non-negative right-skewed continuous features.
[X] 6. Pure np.log prohibited on any feature containing potential zeros.
[X] 7. Negative values handled via Yeo-Johnson rather than arbitrary shift constants.
[X] 8. Poisson count variables stabilized via square-root transformations.
[X] 9. Box-Cox restricted strictly to provably positive features (x > 0).
[X] 10. QuantileTransformer scrutinized for metric distance loss and boundary clamping.

FEATURE SCALING DISCIPLINE
[X] 11. Scaling need evaluated (KNN, K-Means, SVM, PCA, Regularized Linear Models = Mandatory).
[X] 12. Tree-based models (XGBoost, LightGBM, Random Forest) left unscaled unless combined with linear units.
[X] 13. StandardScaler chosen for approximately Gaussian or general parametric features.
[X] 14. RobustScaler deployed for heavy-tailed financial distributions with severe outliers.
[X] 15. MinMaxScaler restricted strictly to physically bounded signals (e.g. pixels [0, 255]).
[X] 16. MaxAbsScaler deployed on sparse matrices to preserve memory sparsity.

CATEGORICAL & PIPELINE ARCHITECTURE
[X] 17. High-cardinality categories audited; rare categories collapsed into "Other".
[X] 18. OneHotEncoder configured with handle_unknown="ignore" to prevent production crashes.
[X] 19. Target encoding computed strictly out-of-fold with empirical Bayes smoothing.
[X] 20. All transformations and scalers fit STRICTLY on training split (ZERO test leakage).
[X] 21. Multi-branch processing assembled inside an atomic ColumnTransformer and Pipeline.
[X] 22. Transformed matrices validated for absence of NaNs, infinities, and rank collapse.
```
"""))

    # Markdown: Section 58 10 Expert Mental Models
    cells.append(('markdown', """---
# 58. 10 EXPERT MENTAL MODELS FOR FEATURE TRANSFORMATION

### Mental Model 1: Transformation Changes Shape; Scaling Changes Scale
> Non-linear transformation modifies relative spacing and corrects skewness; linear scaling stretches axes to equalize coordinate weighting without changing distribution shape.

### Mental Model 2: Not Every Feature Needs Transformation
> Symmetric, bell-shaped distributions (Age, FICO scores) are degraded by non-linear power transforms. If $|S| < 0.5$, leave the shape untouched.

### Mental Model 3: Tree Ensembles are Split-Invariant
> Decision Trees partition samples via rank inequalities $x_j \\le \\tau$. Monotonic transformations and affine scalers do not change sample partitions. Spend engineering time on interaction features, not normalization, for LightGBM/XGBoost.

### Mental Model 4: Distributional Symmetry is Not Automatically Model Improvement
> A mathematically symmetric feature does not guarantee higher validation accuracy. Always validate preprocessing decisions empirically via cross-validation against a raw baseline.

### Mental Model 5: Scaling Must Be Learned Strictly from Training Data
> The parameters $\\mu, \\sigma, x_{\\min}, x_{\\max}$ are model parameters. Fitting them on test or validation splits leaks future information and invalidates benchmark integrity.

### Mental Model 6: Target Encoding is Powerful but Inherently Radioactive
> Target encoding condenses high-cardinality signal into a 1D expectation, but computing it globally creates catastrophic target leakage. Always smooth and cross-fit.

### Mental Model 7: Rare Categories are Representation Challenges, Not Outliers
> A customer from a rural outpost is a valid customer, not an error. Collapse the long tail into `"Other"` to bound variance while retaining representation.

### Mental Model 8: Transformations Linearize Multiplicative Phenomena
> Many business processes (income elasticity, compound interest, viral reach) are multiplicative. Logarithmic transformations convert multiplicative processes into additive equations that linear models can solve.

### Mental Model 9: Transformation Strategy Depends on Domain, Algorithm, and SLA
> Deep learning demands standardization; real-time C++ inference demands lightweight explicit `log1p`; regulatory scorecards demand interpretable functional forms.

### Mental Model 10: Production Pipelines Must Be Atomic and Deterministic
> An ad-hoc collection of DataFrame scripts will fail in production. Encapsulate all transformations inside Scikit-Learn `Pipeline` and `ColumnTransformer` objects to guarantee deterministic inference.
"""))

    # Markdown: Section 59 Day 48 Mastery Checklist
    cells.append(('markdown', """---
# 59. DAY 48 MASTERY CHECKLIST

Confirm your complete mastery of Day 48 concepts:

```text
[X] I can explain the exact mathematical difference between transformation and scaling.
[X] I can calculate and interpret adjusted Fisher-Pearson sample skewness (G1).
[X] I can explain why skewness heuristics (|S| > 1.0) are guidelines, not dogma.
[X] I know why np.log(0) produces -inf and how np.log1p solves it.
[X] I know why shifting negative numbers by |min(X)| + 1 before logging is dangerous.
[X] I understand how the square-root transformation stabilizes Poisson variance.
[X] I know why reciprocal transformations reverse feature direction and risk zero division.
[X] I can implement Box-Cox and explain its strict x > 0 requirement.
[X] I can implement Yeo-Johnson for positive, zero, and negative real numbers.
[X] I can explain how QuantileTransformer works via empirical CDF inversion.
[X] I can articulate the risks of QuantileTransformer regarding distance loss and clamping.
[X] I can implement and compare StandardScaler, MinMaxScaler, and RobustScaler.
[X] I understand why RobustScaler has a 50% breakdown point while StandardScaler has 0%.
[X] I know why KNN, K-Means, SVM, and regularized linear models require scaling.
[X] I can prove mathematically and empirically why tree models are scaling-invariant.
[X] I know how to group rare categories into "Other" using dynamic frequency thresholds.
[X] I understand frequency encoding and how to provide fallback values for unseen levels.
[X] I understand how out-of-fold target encoding prevents target leakage.
[X] I know why handle_unknown="ignore" is mandatory for OneHotEncoder in production.
[X] I can construct multi-branch ColumnTransformer pipelines with nested Pipelines.
[X] I can implement custom Scikit-Learn transformers with get_feature_names_out.
[X] I can build automated validation suites checking transformed matrix health.
[X] I can interpret regression coefficients under Level-Level, Log-Level, Level-Log, and Log-Log forms.
[X] I can execute inverse transformations to return model predictions to native business units.
```
"""))

    # Markdown: Section 60 Day 49 Preview
    cells.append(('markdown', """---
# 60. DAY 49 PREVIEW: ADVANCED DATA PREPROCESSING INTEGRATION

Congratulations on completing **Day 48: Advanced Feature Transformation, Distribution Correction & Scaling**!

Tomorrow on **Day 49**, we synthesize all strands of Phase 5 into **Advanced Data Preprocessing Integration**:
* **Complete Preprocessing Architecture**: Unifying data quality validation, multivariate missingness imputation, outlier handling, distribution transformation, and high-cardinality encoding into a single enterprise system.
* **Feature Selection Foundations**: Variance thresholding, univariate statistical tests, Mutual Information scores, and recursive feature elimination.
* **Leakage Detection & Auditing**: Automated unit tests for detecting target and train/test leakage across complex cross-validation folds.
* **Model-Family Tailored Preprocessing**: Designing specialized preprocessing branches optimized specifically for Gradient Boosted Trees vs ElasticNet vs Deep Neural Networks.
* **Production Deployment & Serialization**: Exporting full pipelines via Joblib/ONNX for sub-millisecond cloud inference.

Get ready for Day 49!
"""))

    return cells
