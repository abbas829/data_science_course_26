"""part02_fundamentals_and_leakage.py
Week 11 Day 72 - Part 02:
Section 3: Feature Engineering Fundamentals:
3.1 What is a Feature?
3.2 Why Feature Engineering Matters (Linear Model vs Non-Linearity)
3.3 Feature Engineering vs Feature Selection
3.4 Leakage-Safe Feature Engineering (The 8 Leakage Vectors & Pipeline Guardrails)
Code Cell 03: Demonstration of Representation Impact & Leaky vs Safe Preprocessing
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 3 Overview & 3.1 - 3.3
    md_sec3 = r"""# Section 3 — Feature Engineering Fundamentals

---

## 3.1 What Is a Feature?

In statistical learning, an observation is represented as a feature vector $\mathbf{x} = [x_1, x_2, \dots, x_p]^T \in \mathbb{R}^p$. However, the mathematical format in which reality is captured dictates the hypothesis space reachable by a learning algorithm. We categorize features into seven distinct operational taxonomies:

```
+----------------------------------------------------------------------------------------------------+
|                                    FEATURE TAXONOMY IN MACHINE LEARNING                             |
+----------------------------------------------------------------------------------------------------+
| Type               Definition                                    Concrete Example                  |
+----------------------------------------------------------------------------------------------------+
| 1. Raw             Directly measured unprocessed signals         Temperature, living area, raw text|
| 2. Derived         Deterministic algebraic combinations          Debt-to-Income ratio, Price/sqft  |
| 3. Transformed     Monotonic functional mappings                 log(Income), Box-Cox, PowerTrans  |
| 4. Interaction     Multiplicative or joint non-linear products   Area * Quality, Spend * Complaints|
| 5. Spline / Poly   Piecewise polynomial basis functions          B-splines, x^2, x^3 basis vectors |
| 6. Latent          Low-dimensional compressed projections        PCA Principal Components, SVD     |
| 7. Target-Encoded  Conditional posterior expectations            E[y | Neighborhood = 'Lakeside']  |
+----------------------------------------------------------------------------------------------------+
```

---

## 3.2 Why Feature Engineering Matters: Representation vs. Complexity

A common misconception among early-career practitioners is that complex algorithms (such as Deep Neural Networks or 500-tree Gradient Boosters) render feature engineering obsolete. In practice:
1. **The Representation Principle:** If a problem's underlying geometry is non-linear, a linear algorithm cannot solve it in the original coordinate space without high bias. However, mapping $\mathbf{x} \mapsto \phi(\mathbf{x})$ into an algebraically informative feature space allows a simple, regularized linear model to achieve zero approximation bias.
2. **Computational & Sample Efficiency:** Tree-based models require deep, high-variance splitting cascades to approximate smooth non-linear surfaces (e.g. circles or diagonal ratios). Supplying an explicit ratio ($x_1 / x_2$) or Euclidean radius ($\sqrt{x_1^2 + x_2^2}$) solves the problem in a single split, reducing required training samples by orders of magnitude.
3. **Inference Latency & Edge Deployment:** A linear model with 10 engineered features executes in $< 1\mu\text{s}$ with zero GPU requirements, whereas an unguided 1,000-tree ensemble may take $25\text{ms}$ and consume gigabytes of memory.

---

## 3.3 Feature Engineering Versus Feature Selection

It is vital to distinguish between **creation** and **pruning**:
- **Feature Engineering (Construction):** $\mathbb{R}^p \to \mathbb{R}^{p + k}$. Expands the feature space by creating new signals, domain interactions, and polynomial bases.
- **Feature Selection (Pruning):** $\mathbb{R}^{p + k} \to \mathbb{R}^m$ where $m \ll p + k$. Eliminates noisy, uninformative, collinear, and redundant features to prevent variance explosion, overfitting, and the curse of dimensionality.

Feature engineering without feature selection leads to combinatorial explosion; feature selection without feature engineering restricts the model to naive raw measurements.

---

## 3.4 Leakage-Safe Feature Engineering: The Eight Vectors of Leakage

> [!CAUTION]
> **Data Leakage** occurs whenever information from outside the training partition influences feature creation, transformation, or selection. Leakage produces falsely optimistic cross-validation scores that collapse in production.

```
+----------------------------------------------------------------------------------------------------+
|                               THE EIGHT VECTORS OF FEATURE DATA LEAKAGE                            |
+----------------------------------------------------------------------------------------------------+
| Leakage Vector           Mechanism of Failure                     Correct Production Architecture   |
+----------------------------------------------------------------------------------------------------+
| 1. Preprocessing Leak    Calling .fit() on entire dataset         Encapsulate inside Pipeline       |
| 2. Feature Selection     Selecting top K features before CV       Run SelectKBest strictly inside CV|
| 3. Target Encoding       Using sample's own label in mean         Cross-fitting / Out-of-fold smooth|
| 4. Temporal Look-ahead   Using t+k signals to predict at t        TimeSeriesSplit / Purged splits   |
| 5. Group Contamination   Subject records split across folds       GroupKFold by Entity ID           |
| 6. Global Normalization  StandardScaler before Train/Test split   Fit on Train, transform Val/Test  |
| 7. Outlier Clipping      Percentiles computed on full dataset     Quantiles learned on Train only   |
| 8. Imputation Leakage    Global median used to fill NaNs          Imputer fitted inside fold pipeline|
+----------------------------------------------------------------------------------------------------+
```

### The Immutable Pipeline Rule:
**Every transformer that learns parameters ($\mu, \sigma$, quantiles, target frequencies, principal components, or selection masks) must be fitted strictly on training folds and applied to validation/test sets via `.transform()`.**
"""
    cells.append(("markdown", md_sec3))

    # Code Cell 3: Demonstration of Representation Impact & Leaky vs Safe Preprocessing
    code_rep_leak = """# Code Cell 03: Demonstration of Representation Impact & Leaky vs. Safe Preprocessing
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression

# =============================================================================
# PART A: DEMONSTRATING THE POWER OF FEATURE REPRESENTATION
# =============================================================================
# Non-linear physical relationship: Kinetic energy E = 0.5 * m * v^2
np.random.seed(GLOBAL_SEED)
N_sim = 500
mass = np.random.uniform(1.0, 50.0, size=N_sim)
velocity = np.random.uniform(5.0, 40.0, size=N_sim)
true_energy = 0.5 * mass * (velocity ** 2) + np.random.normal(0, 25.0, size=N_sim)

X_raw = np.column_stack([mass, velocity])
# Representation 1: Raw features
lr_raw = LinearRegression().fit(X_raw, true_energy)
r2_raw = r2_score(true_energy, lr_raw.predict(X_raw))

# Representation 2: Domain Engineered Interaction Feature (v^2 and mass * v^2)
kinetic_term = 0.5 * mass * (velocity ** 2)
X_engineered = np.column_stack([mass, velocity, kinetic_term])
lr_eng = LinearRegression().fit(X_engineered, true_energy)
r2_eng = r2_score(true_energy, lr_eng.predict(X_engineered))

print("=" * 85)
print("DEMONSTRATION 1: IMPACT OF MATHEMATICAL FEATURE REPRESENTATION")
print("=" * 85)
print(f"Linear Model with Raw Features [m, v]:            R^2 = {r2_raw:.4f} (Underfitting Non-Linearity)")
print(f"Linear Model with Engineered Feature [0.5*m*v^2]: R^2 = {r2_eng:.4f} (Perfect Linear Geometry)")
print("-" * 85)

# =============================================================================
# PART B: LEAKY VS. LEAKAGE-SAFE FEATURE SELECTION EXPERIMENT
# =============================================================================
# Generate 150 pure noise features and independent random target (Zero true relationship)
N_noise, P_noise = 200, 150
X_noise = np.random.normal(0, 1, size=(N_noise, P_noise))
y_noise = np.random.normal(0, 1, size=N_noise)  # Completely independent noise!

# 1. LEAKY WORKFLOW: Select top 5 features on ENTIRE dataset, then evaluate with CV
selector_leaky = SelectKBest(score_func=f_regression, k=5)
X_selected_leaky = selector_leaky.fit_transform(X_noise, y_noise)
cv = KFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
leaky_scores = cross_val_score(LinearRegression(), X_selected_leaky, y_noise, cv=cv, scoring='r2')

# 2. LEAKAGE-SAFE WORKFLOW: Embed SelectKBest INSIDE scikit-learn Pipeline
safe_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('selector', SelectKBest(score_func=f_regression, k=5)),
    ('model', LinearRegression())
])
safe_scores = cross_val_score(safe_pipeline, X_noise, y_noise, cv=cv, scoring='r2')

print("DEMONSTRATION 2: THE DATA LEAKAGE TRAP (Pure Noise Target)")
print("=" * 85)
print(f"Leaky Workflow (Selection BEFORE CV):  Mean CV R^2 = {np.mean(leaky_scores):+.4f} (SPURIOUS OPTIMISM!)")
print(f"Safe Workflow  (Selection INSIDE CV):  Mean CV R^2 = {np.mean(safe_scores):+.4f} (HONEST NEGATIVE R^2)")
print("=" * 85)
print("Conclusion: Pre-selecting features before splitting invents false predictive relationships.")
print("=" * 85)
"""
    cells.append(("code", code_rep_leak))

    return cells
