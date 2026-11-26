"""
part01_setup_and_intro.py
Chapters 1 & 2 for Week 9 Day 61:
- Chapter 1: Environment Setup, Library Architecture, and Reproducibility
- Chapter 2: Understanding Regression Through a Concrete Data-Generating Process
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # NOTEBOOK TITLE & CHAPTER 1 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Week 9 Day 61 — Linear Regression: Mathematics, Optimization, Assumptions, Diagnostics, and Implementation

## Course Context & Learning Objectives

Welcome to **Week 9, Day 61** of the Data Science and Machine Learning Curriculum. Having established foundational competence in Python, NumPy, Pandas, probability, exploratory visualization, data hygiene, leakage-safe pipelines, and baseline supervised learning, we now embark on an in-depth mathematical, computational, and diagnostic study of **Linear Regression**.

Linear regression is frequently introduced as an elementary call to an API like `LinearRegression().fit(X, y)`. However, in professional data science, applied machine learning, and quantitative research, linear regression is an elegant mathematical framework situated at the convergence of three foundational disciplines:
1. **Applied Linear Algebra**: Subspace projection, the normal equations, singular value decomposition (SVD), rank deficiency, and numerical conditioning.
2. **Mathematical Optimization**: Convex loss surfaces, analytical vs iterative solutions, closed-form ordinary least squares (OLS) versus first-order gradient descent, and learning rate dynamics.
3. **Statistical Inference & Econometric Diagnostics**: The Gauss-Markov theorem, conditional expectation functions, homoscedasticity, exogeneity, residual geometry, influence diagnostics, and regularized shrinkage (Ridge and Lasso).

---

### Core Learning Outcomes

By completing this notebook, you will achieve rigorous mastery across the following dimensions:
1. **Mathematical Foundations**: Express simple and multiple linear regression using both summation and matrix-vector notation; derive the Ordinary Least Squares (OLS) estimator analytically via multivariate calculus and vector projections.
2. **Computational Implementation**: Build fully vectorized NumPy estimators from scratch without external ML libraries, utilizing numerically stable algorithms (`np.linalg.lstsq`) rather than naïve matrix inversion.
3. **Loss Geometry & Optimization**: Implement batch gradient descent from first principles, visualize convex loss trajectories, analyze the effect of learning rates, and understand the critical role of feature scaling.
4. **Classical Assumptions & Diagnostics**: Master the 7 classical linear regression assumptions (linearity, exogeneity, homoscedasticity, independence, absence of collinearity, error normality, and measurement validity).
5. **Residual Geometry**: Interpret residual plots, normal Q-Q plots, scale-location plots, and leverage-influence diagnostics (Cook's distance, studentized residuals, hat matrix diagonals).
6. **Collinearity & Diagnostics**: Compute and interpret Variance Inflation Factors (VIF), understand condition numbers, and diagnose variance explosion in correlated regimes.
7. **Modern Model Selection & Regularization**: Derive L2 (Ridge) and L1 (Lasso) penalty formulations, examine their geometric optimization constraints, and tune shrinkage parameters using leakage-safe cross-validation pipelines.
8. **End-to-End Capstone & Engineering Best Practices**: Execute a rigorous 21-step capstone regression study on synthetic housing data, freeze the pipeline, test round-trip serialization (`joblib`), and verify robustness through comprehensive unit tests and a 20-scenario debugging laboratory.

---

# Chapter 1: Environment Setup and Reproducibility

### 1.1 Technical Architecture and Libraries
To conduct both exact mathematical computations and enterprise-grade modeling, we utilize the modern Python scientific stack:
- **`numpy` (Numerical Computing)**: High-performance vectorized multidimensional arrays, linear algebra primitives (`np.linalg`), and pseudo-random number generators via the modern PCG64-based `np.random.default_rng`.
- **`pandas` (Tabular Data Structures)**: DataFrames and Series for structured tabular manipulation, feature indexing, and summary statistics.
- **`matplotlib.pyplot` (Visualization Engine)**: Clean, headless-compatible figure generation following strict publication guidelines (one dedicated figure per chart, using default system palettes).
- **`scipy.stats` (Statistical Computing)**: Probability distributions, Q-Q projections, and hypothesis testing primitives.
- **`scikit-learn` (Machine Learning Toolchain)**: Production-grade estimators (`LinearRegression`, `Ridge`, `Lasso`), preprocessing transformers (`StandardScaler`, `PolynomialFeatures`, `SimpleImputer`), and leakage-safe validation architectures (`Pipeline`, `ColumnTransformer`, `cross_validate`).
- **`statsmodels` (Optional Econometric Diagnostics)**: Advanced statistical inference, ANOVA decompositions, variance inflation factors, and hypothesis tests (Breusch-Pagan, Durbin-Watson, Jarque-Bera).
- **`joblib` (Artifact Serialization)**: High-efficiency pipeline persistence for deployment.

Let us initialize the environment, configure reproducibility seeds, verify package versions, and define foundational evaluation utilities."""))

    # -------------------------------------------------------------------------
    # CHAPTER 1 CODE CELL
    # -------------------------------------------------------------------------
    cells.append(("code", """import sys
import os
import time
import math
import warnings
from typing import Dict, Any, Tuple, List, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
import sklearn
from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso, RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.dummy import DummyRegressor
import joblib

# Optional statistical diagnostics package
try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson
    from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

# Suppress minor non-critical convergence or deprecation warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Reproducibility Setup
RANDOM_STATE: int = 42
rng: np.random.Generator = np.random.default_rng(RANDOM_STATE)

print("=" * 80)
print("WEEK 9 DAY 61 — SCIENTIFIC COMPUTING ENVIRONMENT INITIALIZED")
print("=" * 80)
print(f"Python Platform       : {sys.version.split()[0]} on {sys.platform}")
print(f"NumPy Version         : {np.__version__}")
print(f"Pandas Version        : {pd.__version__}")
print(f"Matplotlib Version    : {plt.matplotlib.__version__}")
print(f"SciPy Version         : {stats.__name__} (scipy loaded)")
print(f"Scikit-Learn Version  : {sklearn.__version__}")
print(f"Statsmodels Available : {HAS_STATSMODELS} (v{sm.__version__ if HAS_STATSMODELS else 'N/A'})")
print(f"Reproducibility Seed  : {RANDOM_STATE} (via np.random.default_rng)")
print("=" * 80)
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 2 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 2: Understand Regression Through a Concrete Data-Generating Process

### 2.1 The Concept of a Data-Generating Process (DGP)
In observational science and machine learning, we observe a sample of data $\\mathcal{D} = \\{(\\mathbf{x}_i, y_i)\\}_{i=1}^n$. Behind this sample lies an unobserved physical or economic reality known as the **Data-Generating Process (DGP)**.

Mathematically, the universe produces the target $y$ according to an unknown true mapping $f(\\mathbf{x})$ perturbed by stochastic, unobservable noise $\\varepsilon$:
$$y = f(\\mathbf{x}) + \\varepsilon, \\quad \\mathbb{E}[\\varepsilon \\mid \\mathbf{x}] = 0$$

When we fit a linear regression model, we posit an approximation:
$$\\hat{y} = \\hat{f}(\\mathbf{x}) = \\beta_0 + \\sum_{j=1}^p \\beta_j x_j = \\mathbf{x}^T \\boldsymbol{\\beta}$$

It is essential to distinguish between:
1. **The True Population Parameters ($\\boldsymbol{\\beta}^*$)**: The invariant physical weights of the true DGP.
2. **The Sample-Estimated Parameters ($\\hat{\\boldsymbol{\\beta}}$)**: Random variables calculated from a finite sample that fluctuate across different draws from the population.

### 2.2 Constructing a Realistic Synthetic Real Estate Dataset
To ground our mathematical derivations in tangible data with known ground truth, we construct a synthetic real estate valuation dataset consisting of $n = 1,000$ housing transactions.

The feature space comprises:
- `area_sqft`: Continuous interior living space ($800$ to $3,800$ sq.ft.).
- `bedrooms`: Discrete count of bedrooms ($1$ to $5$).
- `bathrooms`: Continuous count of bathrooms ($1.0$ to $4.0$).
- `house_age`: Property age in years ($0$ to $65$ years).
- `distance_to_city`: Commute distance to metropolitan employment hub ($1.0$ to $35.0$ miles).

The true underlying data-generating equation is deliberately parameterized as:
$$\\text{price} = 65{,}000 + 175 \\times \\text{area} + 12{,}500 \\times \\text{beds} + 14{,}000 \\times \\text{baths} - 1{,}100 \\times \\text{age} - 3{,}200 \\times \\text{dist} + \\varepsilon$$
where $\\varepsilon \\sim \\mathcal{N}(0, \\sigma^2 = 25{,}000^2)$.

Let us generate this dataset, examine summary statistics, inspect feature relationships, and demonstrate the distinction between empirical correlation and structural regression."""))

    # -------------------------------------------------------------------------
    # CHAPTER 2 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Generate synthetic housing dataset with known ground-truth DGP
n_samples: int = 1000

# Continuous and discrete features
area_sqft = rng.uniform(800.0, 3800.0, size=n_samples)
bedrooms = rng.integers(1, 6, size=n_samples)
bathrooms = np.round(rng.uniform(1.0, 4.5, size=n_samples) * 2) / 2  # half-baths
house_age = rng.uniform(0.0, 65.0, size=n_samples)
distance_to_city = rng.uniform(1.0, 35.0, size=n_samples)

# True structural coefficients
TRUE_INTERCEPT: float = 65000.0
TRUE_BETA_AREA: float = 175.0
TRUE_BETA_BEDS: float = 12500.0
TRUE_BETA_BATHS: float = 14000.0
TRUE_BETA_AGE: float = -1100.0
TRUE_BETA_DIST: float = -3200.0
TRUE_SIGMA_NOISE: float = 25000.0

noise = rng.normal(loc=0.0, scale=TRUE_SIGMA_NOISE, size=n_samples)

# Structural Target Generation
price = (
    TRUE_INTERCEPT
    + TRUE_BETA_AREA * area_sqft
    + TRUE_BETA_BEDS * bedrooms
    + TRUE_BETA_BATHS * bathrooms
    + TRUE_BETA_AGE * house_age
    + TRUE_BETA_DIST * distance_to_city
    + noise
)

# Assemble into a clean DataFrame
df_housing = pd.DataFrame({
    'area_sqft': area_sqft,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'house_age': house_age,
    'distance_to_city': distance_to_city,
    'price': price
})

print("Synthetic Housing Dataset Sample (First 5 Rows):")
print(df_housing.head())
print("\\nDescriptive Summary Statistics:")
print(df_housing.describe().round(2))
"""))

    # Visualization cells for Chapter 2 (one figure per chart, default styles, no explicit colors/styles)
    cells.append(("markdown", """### 2.3 Exploratory Visualizations: Bivariate Scatters, Distributions, and OLS Baseline

We now generate four distinct diagnostic charts to explore the raw relationships:
1. **Figure 1**: Living Area (`area_sqft`) versus Property Price (`price`).
2. **Figure 2**: Property Age (`house_age`) versus Property Price (`price`).
3. **Figure 3**: Empirical Target Distribution of Property Price (`price`).
4. **Figure 4**: Simple Bivariate OLS Fitted Regression Line (`price` regressed on `area_sqft`).

*Note: In accordance with production styling standards, each visualization is rendered in its own dedicated figure using default plotting aesthetics without artificial style overrides.*"""))

    cells.append(("code", """# Figure 1: Area vs Price
plt.figure(figsize=(8, 5))
plt.scatter(df_housing['area_sqft'], df_housing['price'], alpha=0.5)
plt.title("Figure 1: Interior Living Area vs House Price")
plt.xlabel("Living Area (sq. ft.)")
plt.ylabel("Sale Price ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 2: House Age vs Price
plt.figure(figsize=(8, 5))
plt.scatter(df_housing['house_age'], df_housing['price'], alpha=0.5)
plt.title("Figure 2: Property Age vs House Price")
plt.xlabel("House Age (Years)")
plt.ylabel("Sale Price ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 3: Actual Price Distribution
plt.figure(figsize=(8, 5))
plt.hist(df_housing['price'], bins=30, edgecolor='none')
plt.title("Figure 3: Empirical Distribution of House Prices")
plt.xlabel("Sale Price ($)")
plt.ylabel("Frequency (Count)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 4: Simple Fitted Regression Line (Area vs Price)
x_simple = df_housing['area_sqft'].values
y_simple = df_housing['price'].values

# Compute simple OLS slope and intercept directly
x_bar = np.mean(x_simple)
y_bar = np.mean(y_simple)
beta_1_est = np.sum((x_simple - x_bar) * (y_simple - y_bar)) / np.sum((x_simple - x_bar)**2)
beta_0_est = y_bar - beta_1_est * x_bar

x_grid = np.linspace(x_simple.min(), x_simple.max(), 200)
y_grid_pred = beta_0_est + beta_1_est * x_grid

plt.figure(figsize=(8, 5))
plt.scatter(x_simple, y_simple, alpha=0.4, label="Observed Houses")
plt.plot(x_grid, y_grid_pred, linewidth=2.5, label=f"OLS Fit: y = {beta_0_est:,.0f} + {beta_1_est:.2f}x")
plt.title("Figure 4: Bivariate OLS Fit of Price on Living Area")
plt.xlabel("Living Area (sq. ft.)")
plt.ylabel("Sale Price ($)")
plt.legend()
plt.grid(True)
plt.show()

print(f"Estimated Simple OLS Intercept (b0): ${beta_0_est:,.2f}")
print(f"Estimated Simple OLS Slope (b1)    : ${beta_1_est:.2f} per sq.ft.")
"""))

    cells.append(("markdown", """### 2.4 Correlation vs. Regression, and Association vs. Causation

#### Correlation vs. Regression: A Crucial Distinction
1. **Pearson Correlation ($r_{xy}$)**:
   $$r_{xy} = \\frac{\\sum_{i=1}^n (x_i - \\bar{x})(y_i - \\bar{y})}{\\sqrt{\\sum_{i=1}^n (x_i - \\bar{x})^2} \\sqrt{\\sum_{i=1}^n (y_i - \\bar{y})^2}}$$
   - Correlation is **symmetric**: $r_{xy} = r_{yx}$. It provides a dimensionless measure in $[-1, 1]$ of the strength and direction of linear co-movement between two random variables.
   - It implies no directional dependency, no functional mapping, and no scale.
2. **Regression Slope ($\\hat{\\beta}_1$)**:
   $$\\hat{\\beta}_1 = \\frac{\\text{Cov}(x, y)}{\\text{Var}(x)} = r_{xy} \\cdot \\frac{s_y}{s_x}$$
   - Regression is **directional and asymmetric**: Regressing $y$ on $x$ yields a slope with units (e.g., dollars per square foot), whereas regressing $x$ on $y$ yields square feet per dollar.
   - Regression models the **conditional expectation function**: $\\mathbb{E}[y \\mid x] = \\beta_0 + \\beta_1 x$.

#### Association vs. Causation
A strong correlation or a statistically significant regression slope does **not** establish a causal relationship:
- **Omitted Variable Bias (Confounding)**: If larger houses are built in wealthy neighborhoods with superior schools, the apparent price premium of square footage may conflate building dimensions with neighborhood amenities.
- **Reverse Causality / Simultaneity**: In macroeconomic contexts, prices and quantities are determined simultaneously by supply and demand equilibrium.
- **Selection Bias**: In observational data, homes that enter the market may systematically differ from homes that do not.
Regression coefficients quantify **conditional statistical associations** under the specific model specification—they represent structural causal effects only when stringent identification conditions (such as conditional exogeneity $\\mathbb{E}[\\varepsilon \\mid X] = 0$) are justified by experimental design or institutional knowledge."""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part01_setup_and_intro.py generated {len(c)} cells successfully.")
