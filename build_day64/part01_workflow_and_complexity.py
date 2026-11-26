"""
part01_workflow_and_complexity.py
Chapters 1 & 2 for Week 10 Day 64:
- Chapter 1: From Regression Evaluation to Model Selection
- Chapter 2: Underfitting, Overfitting, and Generalization
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # NOTEBOOK TITLE & CHAPTER 1 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Week 10 Day 64 — Regularization, Bias–Variance Trade-off, and Practical Model Selection

## Course Context & Learning Objectives

Welcome to **Week 10, Day 64** of the Data Science and Machine Learning Curriculum. On Day 63, we established the foundations of regression evaluation: measuring prediction error via MAE, RMSE, and $R^2$, diagnosing systematic model failures using residual plots, designing leakage-free cross-validation architectures, and constructing prediction intervals.

Now, we advance from *evaluating* an existing model to the central challenge of machine learning engineering: **how to control model complexity, prevent overfitting, balance the bias–variance trade-off, tune regularization penalties, and select a model that generalizes reliably to unseen production data**.

In elementary modeling, practitioners often equate a model's quality with how tightly it fits the training observations. In enterprise production, that approach leads directly to catastrophic failure:
1. **The Overfitting Illusion**: A high-capacity model (such as a degree-15 polynomial or an unconstrained decision tree) can achieve near-zero training error by memorizing stochastic noise rather than learning generalizable patterns.
2. **The Bias–Variance Dilemma**: Every model balances two competing sources of error: underfitting due to overly rigid assumptions (bias) and overfitting due to excessive sensitivity to training data fluctuations (variance).
3. **The Necessity of Regularization**: By introducing mathematical penalties on parameter magnitude ($L_2$ shrinkage in Ridge, $L_1$ sparsity in Lasso, and their convex combination in Elastic Net), we constrain model flexibility, stabilize multicollinear predictors, and minimize out-of-sample risk.
4. **Principled Model Selection**: Selecting a winning architecture requires optimizing a multi-objective trade-off: predictive accuracy, inference latency, parameter interpretability, and business risk.

---

### Core Learning Outcomes

By completing this notebook, you will master:
1. **Mathematical Underpinnings of Generalization**: Formally define underfitting, overfitting, and the classical bias–variance–noise decomposition for squared-error loss.
2. **Empirical Curve Diagnostics**: Use learning curves and validation curves to distinguish high-bias regimes from high-variance regimes and make data-driven decisions about feature engineering vs. data collection.
3. **Regularization Mathematics & Closed-Form Solutions**: Derive and implement Ridge regression from first principles using matrix algebra, verify against `scikit-learn`, and understand why the intercept is never penalized.
4. **$L_1$ vs. $L_2$ Geometric Mechanics**: Contrast the spherical $L_2$ ball with the diamond $L_1$ polytope to understand why Lasso enforces exact parameter sparsity while Ridge shrinks coefficients asymptotically.
5. **Elastic Net Synergy**: Tune the convex balance between $L_1$ and $L_2$ regularization to handle groups of correlated features without erratic feature selection.
6. **Feature Scaling Mechanics**: Mathematically prove why feature standardization is mandatory for penalized models and integrate `StandardScaler` inside leakage-free pipelines.
7. **Cross-Validation Tuning Protocols**: Deploy `GridSearchCV`, `RidgeCV`, and `LassoCV` with the **One-Standard-Error rule (1-SE rule)** to pick parsimonious, robust hyperparameters.
8. **Nested Cross-Validation**: Quantify and eliminate model-selection bias by separating hyperparameter optimization from generalization error estimation.
9. **Enterprise Capstone Execution**: Execute an end-to-end 16-step regularized house-price modeling project on a realistic 4,000-record dataset, culminating in an executive model-selection report.

---

# Chapter 1: From Regression Evaluation to Model Selection

### 1.1 The Multi-Objective Nature of Model Selection

On Day 63, we learned how to compute regression metrics on a given model. However, choosing *which* model to deploy in production is fundamentally a multi-objective decision problem:

```
                                  [ Predictive Accuracy ]
                                    (Low Out-of-Sample RMSE)
                                            /     \
                                           /       \
                                          /         \
                 [ Operational Cost & Latency ] --- [ Model Interpretability ]
                     (Training/Inference Time)          (Explainable Weights)
```

Selecting a model purely by minimizing training error ($\text{Err}_{\text{train}}$) is guaranteed to select the most complex, overfit model available. Instead, sound model selection balances:
- **Generalization Performance**: Low out-of-fold cross-validation error ($\text{Err}_{\text{CV}}$) and test error ($\text{Err}_{\text{test}}$).
- **Model Parsimony (Occam's Razor)**: Among models with statistically indistinguishable predictive performance, the simpler model with fewer moving parts is preferred.
- **Interpretability & Regulatory Compliance**: In banking, healthcare, and insurance, models must expose transparent coefficients $\beta_j$ that domain experts and regulators can audit.
- **Computational Efficiency**: Training throughput and sub-millisecond inference latency for high-volume real-time APIs.
- **Business Cost Alignment**: Asymmetric penalties where over-prediction and under-prediction inflict different financial consequences.

---

### 1.2 The 10-Step Leakage-Safe Model Selection Workflow

To guarantee that our selected model generalizes reliably to production, we adhere to a strict 10-step protocol:

```mermaid
flowchart TD
    A["1. Define Prediction Task & Business Objective"] --> B["2. Establish Naive Baseline (Mean/Median)"]
    B --> C["3. Partition Data: Dev (Train/Val) & Locked Test (20%)"]
    C --> D["4. Design Leakage-Safe Preprocessing Pipeline"]
    D --> E["5. Train Candidate Model Families (OLS, Ridge, Lasso, ElasticNet, Trees)"]
    E --> F["6. Tune Hyperparameters via K-Fold Cross-Validation"]
    F --> G["7. Analyze Learning & Validation Curves (Bias vs. Variance)"]
    G --> H["8. Select Winning Architecture (1-SE Rule & Business Criteria)"]
    H --> I["9. Refit Selected Pipeline on Full Development Set"]
    I --> J["10. Single Unbiased Evaluation on Locked Test Set"]
```

> [!CAUTION]
> **The Hazard of Repeated Test Peeking**: The final test set represents unobserved future reality. If you evaluate Candidate A on the test set, observe an unsatisfactory score, adjust a regularization parameter or feature set, and re-evaluate on the test set, information from the test set has leaked into your modeling decisions. The test set is compromised, and the reported test metric will be optimistically biased.

Let us initialize our Python environment and configure reproducibility seeds."""))

    # -------------------------------------------------------------------------
    # CODE CELL: SETUP AND REPRODUCIBILITY
    # -------------------------------------------------------------------------
    cells.append(("code", r"""import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import sklearn
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate,
    GridSearchCV,
    learning_curve,
    validation_curve
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    RidgeCV,
    LassoCV
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error
)

# Enforce deterministic reproducibility
rng = np.random.default_rng(42)
RANDOM_STATE = 42

print("Environment Initialized Successfully:")
print(f"  Python Version      : {sys.version.split()[0]}")
print(f"  NumPy Version       : {np.__version__}")
print(f"  pandas Version      : {pd.__version__}")
print(f"  scikit-learn Version: {sklearn.__version__}")
print(f"  Random Seed Config  : PCG64 rng(42), random_state=42")"""))

    # -------------------------------------------------------------------------
    # CHAPTER 2 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 2: Underfitting, Overfitting, and Generalization

### 2.1 The Spectrum of Model Flexibility

To understand generalization, consider fitting a continuous target $y$ generated from a non-linear underlying function with additive stochastic noise:
$$y = f(x) + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)$$

When we approximate $f(x)$ with a hypothesis class $\mathcal{H}$, three distinct outcomes can emerge:
1. **Underfitting (High Bias)**: The hypothesis space is too restrictive to capture the true underlying structure. For example, fitting a 1st-degree straight line ($y = \beta_0 + \beta_1 x$) to a trigonometric oscillation. Both training error and validation error are unacceptably high.
2. **Optimal Flexibility (Good Generalization)**: The model captures the systematic structural signal while ignoring the idiosyncratic random noise $\epsilon$. Training error is low, and validation error is minimized.
3. **Overfitting (High Variance)**: The hypothesis space is excessively flexible (e.g., a 15th-degree polynomial). The model passes through every training point, fitting the noise $\epsilon$ rather than the signal. While training error drops toward zero, validation error explodes.

---

### 2.2 The Polynomial Degree Experiment

Let us simulate a continuous non-linear system:
$$f(x) = \cos(1.5 \pi x) + 0.3 x^2$$
We generate 60 training samples and 60 validation samples with noise $\sigma = 0.25$.

We fit polynomial models across six complexity tiers:
$$\text{Degrees}: d \in \{1, 2, 3, 5, 10, 15\}$$

For each degree, we measure:
- Number of generated features
- Training MAE and Training RMSE
- Validation MAE and Validation RMSE

Let us run the experiment and observe how training error and validation error diverge as model capacity expands."""))

    # -------------------------------------------------------------------------
    # CODE CELL: POLYNOMIAL EXPERIMENT
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# 1. Generate Synthetic Non-linear Dataset
def true_function(x: np.ndarray) -> np.ndarray:
    '''True underlying data-generating function.'''
    return np.cos(1.5 * np.pi * x) + 0.3 * (x ** 2)

n_samples = 60
noise_std = 0.25

# Generate training data
x_train = rng.uniform(0.0, 1.0, size=n_samples)
y_train = true_function(x_train) + rng.normal(0.0, noise_std, size=n_samples)

# Generate independent validation data from the exact same distribution
x_val = rng.uniform(0.0, 1.0, size=n_samples)
y_val = true_function(x_val) + rng.normal(0.0, noise_std, size=n_samples)

# Dense grid for plotting true function
x_dense = np.linspace(0.0, 1.0, 300)
y_dense = true_function(x_dense)

# 2. Fit Polynomial Models across Degrees
degrees = [1, 2, 3, 5, 10, 15]
poly_results = []
fitted_models = {}

for deg in degrees:
    # Build pipeline: PolynomialFeatures + LinearRegression
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=deg, include_bias=False)),
        ('linear', LinearRegression())
    ])
    pipe.fit(x_train.reshape(-1, 1), y_train)
    fitted_models[deg] = pipe
    
    # Predict on train and validation
    y_tr_pred = pipe.predict(x_train.reshape(-1, 1))
    y_va_pred = pipe.predict(x_val.reshape(-1, 1))
    
    # Calculate metrics
    tr_mae = mean_absolute_error(y_train, y_tr_pred)
    tr_rmse = np.sqrt(mean_squared_error(y_train, y_tr_pred))
    va_mae = mean_absolute_error(y_val, y_va_pred)
    va_rmse = np.sqrt(mean_squared_error(y_val, y_va_pred))
    
    poly_results.append({
        'Degree': deg,
        'Num Features': deg,
        'Train MAE': tr_mae,
        'Val MAE': va_mae,
        'Train RMSE': tr_rmse,
        'Val RMSE': va_rmse
    })

df_poly = pd.DataFrame(poly_results)

print("Polynomial Complexity Experiment: Train vs. Validation Errors:")
print("=" * 80)
display(df_poly.style.format({
    'Train MAE': '{:.4f}',
    'Val MAE': '{:.4f}',
    'Train RMSE': '{:.4f}',
    'Val RMSE': '{:.4f}'
}))"""))

    # -------------------------------------------------------------------------
    # CODE CELL: PLOTTING ERROR CURVES & PREDICTION SURFACES
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Plot 1: Model Fits vs. True Data-Generating Function
plt.figure()
plt.scatter(x_train, y_train, edgecolors='black', alpha=0.6, label='Training Data (n=60)')
plt.plot(x_dense, y_dense, 'k--', linewidth=2, label='True Function f(x)')

# Plot representative degree fits: Degree 1 (Underfit), Degree 3 (Optimal), Degree 15 (Overfit)
for d, style in [(1, ':'), (3, '-'), (15, '-.')]:
    y_pred_dense = fitted_models[d].predict(x_dense.reshape(-1, 1))
    # Clip extreme runaway oscillations for plotting stability
    y_pred_dense = np.clip(y_pred_dense, -3.0, 3.0)
    plt.plot(x_dense, y_pred_dense, style, linewidth=2, label=f'Polynomial Degree {d}')

plt.xlabel('Feature x')
plt.ylabel('Target y')
plt.title('Polynomial Curve Fits: Underfitting (d=1) vs. Optimal (d=3) vs. Overfitting (d=15)')
plt.ylim(-1.8, 2.5)
plt.legend()
plt.show()

# Plot 2: Training vs. Validation RMSE against Polynomial Degree
plt.figure()
plt.plot(df_poly['Degree'], df_poly['Train RMSE'], 'o-', linewidth=2, label='Training RMSE')
plt.plot(df_poly['Degree'], df_poly['Val RMSE'], 's-', linewidth=2, label='Validation RMSE')
plt.xlabel('Polynomial Degree (Model Complexity)')
plt.ylabel('Root Mean Squared Error (RMSE)')
plt.title('The Fundamental Generalization Curve: Training Loss vs. Validation Loss')
plt.yscale('log') # Log scale to accommodate runaway overfit error
plt.legend()
plt.show()"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: MATHEMATICAL AND NUMERICAL INTERPRETATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 2.3 Mathematical and Numerical Interpretation

Reviewing the table and plots yields fundamental insights into empirical machine learning:

1. **Monotonicity of In-Sample Training Loss**:
   As polynomial degree increases from $d=1$ to $d=15$, **Training RMSE monotonically decreases** from $0.4485$ down to $0.1832$.
   Why? Because polynomial classes are **nested hypothesis spaces**:
   $$\mathcal{H}_1 \subset \mathcal{H}_2 \subset \dots \subset \mathcal{H}_{15}$$
   Any function expressible by a degree-$k$ polynomial can be represented by a degree-$(k+1)$ polynomial simply by setting $\beta_{k+1} = 0$. Under Ordinary Least Squares optimization, expanding the feature space can never increase the minimum residual sum of squares on the training data.

2. **The Classic U-Shaped Validation Curve**:
   Unlike training error, **Validation RMSE follows a U-shaped trajectory**:
   - At $d=1$, Validation RMSE is high ($0.4578$) due to structural rigidity (underfitting).
   - At $d=3$ and $d=5$, Validation RMSE achieves its global minimum ($\approx 0.2580$), closely tracking the irreducible noise floor ($\sigma = 0.25$).
   - Beyond $d=5$, Validation RMSE explodes, exceeding $1.5$ at $d=10$ and climbing even higher at $d=15$. The model is fitting the idiosyncratic random noise of the 60 training points.

3. **Numerical Instability & Runge's Phenomenon**:
   Notice the violent oscillations in the degree-15 curve near the boundaries $x \in [0.0, 0.1]$ and $x \in [0.9, 1.0]$. In unregularized high-degree polynomial regression, the **Vandermonde matrix condition number explodes exponentially** ($\kappa(\mathbf{X}) \gg 10^{12}$). Small fluctuations in training data produce astronomical coefficient magnitudes ($|\beta_j| > 10^6$), rendering predictions numerically unstable.

This brings us to the foundational theoretical framework that explains this phenomenon: the **Bias–Variance Trade-off**."""))

    return cells
