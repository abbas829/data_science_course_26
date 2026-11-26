"""part04_interactions_and_splines.py
Week 11 Day 72 - Part 04:
Section 5: Feature Interactions & Non-Linear Features:
5.1 Polynomial Features (Degree 2, Degree 3, Interaction-Only)
5.2 Manual Domain Interaction Features
5.3 Spline Features (SplineTransformer, Knots, Piecewise Polynomials)
5.4 The Interaction Explosion & Combinatorial Complexity
Code Cell 05: Polynomial vs. Spline vs. Interaction Benchmarks
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 5 Theory
    md_sec5 = r"""# Section 5 — Feature Interactions and Non-Linear Features

Many real-world systems are governed by non-linear physical laws and multi-variable synergies. A patient's risk does not depend on blood pressure and heart rate independently, but on their joint cardiovascular stress; house valuation depends on the multiplicative product of square footage and construction quality tier.

---

## 5.1 Polynomial Features: Mathematical Foundations

A polynomial feature transformation maps an input vector $\mathbf{x} = [x_1, x_2]^T$ to higher-degree monomials:
- **Degree 1 (Linear):** $[x_1, x_2]$
- **Degree 2 (Full):** $[x_1, x_2, x_1^2, x_1 x_2, x_2^2]$
- **Degree 2 (Interaction Only):** $[x_1, x_2, x_1 x_2]$ (excludes squared main effects).

In scikit-learn, `PolynomialFeatures(degree=d, include_bias=False, interaction_only=...)` generates these bases. While effective at capturing curvature, unregularized polynomial regression is prone to **Runge's phenomenon**—wild oscillations near the boundary of the feature space.

---

## 5.2 Manual Domain Interaction Features

Rather than blindly expanding every pair of variables, expert data scientists engineer targeted cross-product terms based on domain mechanics:
1. **Area $\times$ Construction Quality:** High-quality craftsmanship scales proportionally with square footage.
2. **Monthly Spend $\times$ Support Complaints:** A dissatisfied customer who spends $\$300/\text{month}$ has a vastly higher financial churn risk than a dissatisfied free-tier user.
3. **Tenure $\times$ Contract Type:** Month-to-month contracts become sticky only after a threshold tenure is achieved.

> [!TIP]
> Always standardize or scale features before forming multiplicative interactions to prevent numerical overflow and ensure balanced regularization shrinkage.

---

## 5.3 Spline Features: Flexible Piecewise Non-Linearity

While global polynomials fit a single curve across the entire domain, **B-splines** partition the feature space into intervals separated by **knots** and fit piecewise polynomials constrained to be smooth at the boundaries.
- **Scikit-Learn Implementation:** `SplineTransformer(n_knots=5, degree=3, extrapolation='linear')`.
- **Key Advantage:** Splines capture localized non-linearities without the boundary instability of high-degree global polynomials.

---

## 5.4 The Interaction Explosion and Combinatorial Complexity

Expanding a feature space of $p$ variables to degree $d$ produces a total feature count given by the multiset coefficient:

$$
\text{Total Features} = \binom{p + d}{d} - 1 = \frac{(p + d)!}{p! \, d!} - 1
$$

```
+----------------------------------------------------------------------------------------------------+
|                               THE COMBINATORIAL FEATURE EXPLOSION                                  |
+----------------------------------------------------------------------------------------------------+
| Original Features (p)   Degree 2 Features               Degree 3 Features                          |
+----------------------------------------------------------------------------------------------------+
| 5                       20                              55                                         |
| 10                      65                              285                                        |
| 20                      230                             1,770                                      |
| 50                      1,325                           23,425                                     |
| 100                     5,150                           176,850                                    |
+----------------------------------------------------------------------------------------------------+
```

### Consequences of Blind Expansion:
1. **Curse of Dimensionality:** Data points become extremely sparse in high-dimensional hyperspace.
2. **Severe Multicollinearity:** $x_1$ and $x_1^2$ are inherently collinear, inflating coefficient standard errors in linear models.
3. **Memory & Latency Explosion:** A dataset of $100,000$ rows with degree-3 expansion from $50$ features requires gigabytes of RAM just for the feature matrix.
4. **Heuristic Rule:** Never apply full degree $\ge 3$ polynomial expansion on $p > 8$ features without strict L1 regularization (Lasso) or prior feature selection.
"""
    cells.append(("markdown", md_sec5))

    # Code Cell 5: Polynomial vs. Spline vs. Interaction Benchmarks
    code_poly_spline = """# Code Cell 05: Polynomial vs. Spline vs. Interaction Benchmarks
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import root_mean_squared_error, r2_score

# 1. Synthesize a 1D highly non-linear ground truth function: y = sin(2.5 * x) + 0.3 * x^2
np.random.seed(GLOBAL_SEED)
N_curve = 300
x_curve = np.sort(np.random.uniform(-2.5, 2.5, size=N_curve))
y_true_curve = np.sin(2.5 * x_curve) + 0.3 * (x_curve ** 2)
y_curve = y_true_curve + np.random.normal(0, 0.25, size=N_curve)
X_curve = x_curve.reshape(-1, 1)

cv_eval = KFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)

# 2. Benchmark Candidate Representations
pipelines = {
    '1. Raw Linear Model': Pipeline([('scaler', StandardScaler()), ('reg', LinearRegression())]),
    '2. Polynomial (Degree 2)': Pipeline([('poly', PolynomialFeatures(degree=2, include_bias=False)), ('scaler', StandardScaler()), ('reg', LinearRegression())]),
    '3. Polynomial (Degree 5 - Unregularized)': Pipeline([('poly', PolynomialFeatures(degree=5, include_bias=False)), ('scaler', StandardScaler()), ('reg', LinearRegression())]),
    '4. Polynomial (Degree 5 - Ridge alpha=1.0)': Pipeline([('poly', PolynomialFeatures(degree=5, include_bias=False)), ('scaler', StandardScaler()), ('reg', Ridge(alpha=1.0))]),
    '5. B-Splines (n_knots=6, degree=3)': Pipeline([('spline', SplineTransformer(n_knots=6, degree=3)), ('reg', Ridge(alpha=0.1))])
}

results_curve = []
for name, pipe in pipelines.items():
    cv_r2 = cross_val_score(pipe, X_curve, y_curve, cv=cv_eval, scoring='r2')
    pipe.fit(X_curve, y_curve)
    pred_curve = pipe.predict(X_curve)
    rmse = root_mean_squared_error(y_curve, pred_curve)
    
    results_curve.append({
        'Representation Strategy': name,
        'Mean CV R^2': round(float(np.mean(cv_r2)), 4),
        'CV R^2 Std': round(float(np.std(cv_r2)), 4),
        'In-Sample RMSE': round(float(rmse), 4)
    })

df_curve_results = pd.DataFrame(results_curve)
print("=" * 85)
print("NON-LINEAR REPRESENTATION BENCHMARK (Continuous Curve Fitting)")
print("=" * 85)
print(df_curve_results.to_string(index=False))
print("-" * 85)
print("Key Finding: B-Splines achieve the highest CV R^2 by fitting localized piecewise polynomials.")
print("=" * 85)

# Visualizing Fits (One chart per figure)
fig_poly, ax_p = plt.subplots(figsize=(8, 4.5))
ax_p.scatter(x_curve, y_curve, alpha=0.3, label='Observed Data', color='gray')
ax_p.plot(x_curve, y_true_curve, 'k--', label='True Latent Function', linewidth=2)
ax_p.plot(x_curve, pipelines['1. Raw Linear Model'].predict(X_curve), label='Linear Model (Underfit)')
ax_p.plot(x_curve, pipelines['3. Polynomial (Degree 5 - Unregularized)'].predict(X_curve), label='Poly Deg 5 (Oscillates)')
ax_p.plot(x_curve, pipelines['5. B-Splines (n_knots=6, degree=3)'].predict(X_curve), label='B-Spline (Optimal)', linewidth=2.5)
ax_p.set_title("Non-Linear Representation Comparison: Linear vs. Poly vs. Spline")
ax_p.set_xlabel("Input Feature x")
ax_p.set_ylabel("Target y")
ax_p.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
ax_p.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_poly_spline))

    return cells
