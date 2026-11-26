"""
part01_workflow_and_metrics.py
Chapters 1 & 2 for Week 9 Day 63:
- Chapter 1: The Complete Regression Evaluation Workflow
- Chapter 2: Regression Metrics: Mathematics and Implementation
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # NOTEBOOK TITLE & CHAPTER 1 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Week 9 Day 63 — Regression Evaluation, Residual Analysis, and Reliable Model Validation

## Course Context & Learning Objectives

Welcome to **Week 9, Day 63** of the Data Science and Machine Learning Curriculum. Having established foundational mathematical principles of simple and multiple linear regression, gradient optimization, interactions, multicollinearity, Ridge, and Lasso in previous lessons, we now enter a vital phase of real-world machine learning engineering: **how to evaluate regression models correctly, diagnose their failures, validate their generalization capability, estimate their uncertainty, and align modeling decisions with real business objectives**.

In beginner tutorials, regression evaluation is frequently reduced to a single command: calling `model.score(X_test, y_test)` and reporting an $R^2$ of 0.82. In enterprise production systems, that superficial approach is catastrophic:
1. **Misleading Metrics**: A single summary metric like $R^2$ or MAE can look acceptable while masking catastrophic errors on premium properties, massive heteroscedasticity, or failure on distinct demographic subgroups.
2. **Data Leakage & Test-Set Overfitting**: Iterating on features while repeatedly evaluating on the test set turns the test set into a hidden training set, leading to severe performance drops upon deployment.
3. **Invalid Assumptions**: Regression models make structural assumptions about error distributions. Without residual analysis, hidden non-linearities, funnel-shaped error variance, and influential leverage points go undetected.
4. **Misaligned Business Costs**: In commercial valuation platforms, an underestimate may cause seller churn while an overestimate causes mortgage default risk. Symmetric loss functions like MSE or MAE fail to reflect these asymmetric penalties.
5. **Absence of Uncertainty Bounds**: Point predictions without confidence or prediction intervals give decision-makers a false sense of certainty.

---

### Core Learning Outcomes

By completing this notebook, you will master:
1. **Selecting Regression Metrics**: Choose between MAE, MSE, RMSE, $R^2$, Adjusted $R^2$, Median AE, MAPE, and sMAPE based on error penalties, unit interpretability, and business constraints.
2. **Diagnosing Metric Failure Modes**: Identify when metrics break down (e.g., zero denominators in MAPE, negative test $R^2$, squared-error sensitivity to outliers).
3. **Residual Diagnostics**: Construct and interpret nine distinct diagnostic plots to identify non-linearity, heteroscedasticity, non-normality, autocorrelation, and subgroup bias.
4. **Validation Architectures**: Design leakage-free validation strategies using K-Fold, Repeated K-Fold, Group K-Fold (for clustered entities), and TimeSeriesSplit (for temporal data).
5. **Learning & Validation Curves**: Diagnose high-bias (underfitting) vs. high-variance (overfitting) regimes and evaluate whether collecting additional data will improve performance.
6. **Leakage-Safe Pipelines**: Encapsulate imputation, one-hot encoding, and feature scaling inside scikit-learn `Pipeline` and `ColumnTransformer` objects to ensure test data remains untouched.
7. **Subgroup & Error Slicing**: Deconstruct aggregate errors across property price tiers, neighborhood types, and data quality flags.
8. **Prediction Intervals & Uncertainty**: Compute and interpret prediction intervals using parametric OLS (`statsmodels`), residual bootstrap, and split-conformal prediction with finite-sample coverage guarantees.
9. **Business Cost Optimization**: Formalize asymmetric financial cost functions and select models that minimize financial loss rather than just statistical loss.
10. **Enterprise Capstone Execution**: Execute an end-to-end 18-step valuation project on a realistic 4,000-record housing dataset and produce an executive-ready regression evaluation report.

---

# Chapter 1: The Complete Regression Evaluation Workflow

### 1.1 The Lifecycle of Regression Model Evaluation

A reliable machine learning model is the product of a disciplined evaluation lifecycle. Jumping straight to model training without a structured validation strategy is the leading cause of failed data science projects.

The complete regression evaluation lifecycle consists of 11 sequential stages:
1. **Define the Prediction Target and Prediction Time**: Clarify what is being predicted (e.g., final recorded transaction price) and when the prediction occurs (e.g., at listing time, when subsequent appraisal or renovation data is unavailable).
2. **Understand the Business Cost of Errors**: Determine whether overestimates and underestimates carry equal financial or operational consequences.
3. **Establish a Naive Baseline**: Compute a simple benchmark (e.g., mean or median of the training target) before fitting any machine learning model. If a complex model cannot significantly outperform the baseline, it should not be deployed.
4. **Split the Data According to Domain Reality**: Partition data into training, validation, and test sets using a strategy that mirrors production deployment (e.g., temporal split for time-dependent data, grouped split for multi-property landlords).
5. **Fit Preprocessing Only on Training Data**: Learn all imputations, scalers, and encoders exclusively on training folds to prevent data leakage.
6. **Train Candidate Model Families**: Train a diverse spectrum of estimators (Linear, Ridge, Lasso, Trees, Ensembles).
7. **Select and Tune Models via Cross-Validation**: Use out-of-fold validation scores to tune hyperparameters and choose the best candidate.
8. **Perform Residual Diagnostics and Error Analysis**: Inspect the distribution and pattern of residuals to verify model assumptions and detect blind spots.
9. **Finalize the Selected Model**: Fit the selected architecture with optimal hyperparameters on the combined training and validation data.
10. **Evaluate Exactly Once on Untouched Test Set**: Obtain an unbiased estimate of real-world generalization performance.
11. **Communicate Results and Operational Limitations**: Present findings using business metrics, error breakdowns by subgroup, and honest disclosures of where the model fails.

```mermaid
flowchart TD
    A["1. Define Target & Prediction Time"] --> B["2. Understand Cost of Errors"]
    B --> C["3. Establish Naive Baseline (Mean/Median)"]
    C --> D["4. Design Leakage-Safe Data Split"]
    D --> E["Training Set"]
    D --> F["Untouched Holdout Test Set"]
    E --> G["5. Fit Preprocessing Inside Folds"]
    G --> H["6. Train Candidate Models (Linear, Ridge, Lasso, Trees)"]
    H --> I["7. Model Selection & Tuning via Cross-Validation"]
    I --> J["8. Residual Diagnostics & Subgroup Error Analysis"]
    J --> K["9. Finalize Model on Full Training Set"]
    K --> L["10. Single Unbiased Evaluation on Test Set"]
    F -.-> L
    L --> M["11. Executive Report & Production Deployment"]
```

---

### 1.2 Distinct Purposes of Data Partitions

To evaluate models reliably, we must strictly delineate the roles of each data partition:

| Partition | Primary Purpose | How Many Times Accessed? | Leakage Risk / Common Failure |
| :--- | :--- | :--- | :--- |
| **Training Set** | Parameter optimization (estimating weights $\mathbf{w}$, tree splits, intercept $b$). | Continuous during model fitting. | Fitting preprocessing on the entire dataset before splitting leaks test distribution. |
| **Validation Set** | Hyperparameter selection, feature selection, and candidate model architecture comparison. | Iteratively across candidate models. | Repeated manual tweaking on a fixed validation set causes validation overfitting. |
| **Cross-Validation** | Robust variance and performance estimation across $K$ folds without relying on a single lucky split. | Repeated across folds during training phase. | Neglecting group or temporal structure leaks correlated entities across folds. |
| **Holdout Test Set** | Unbiased estimation of future real-world generalization error. | **Exactly once** at the very end of the project. | Evaluating candidate models repeatedly on the test set turns it into training data. |

> [!CAUTION]
> **Test-Set Overfitting**: If you evaluate Model A on the test set, observe an error of \$25,000, adjust a regularization parameter or drop a feature, re-evaluate on the test set, and repeat this cycle 20 times, your test set is no longer an independent test set. You have used information from the test set to guide modeling decisions. The reported test error will be optimistically biased, and the model will disappoint in production."""))

    # -------------------------------------------------------------------------
    # CHAPTER 2: REGRESSION METRICS (MARKDOWN & CODE)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 2: Regression Metrics: Mathematics and Implementation

Evaluating a regression model requires measuring the discrepancy between the actual target values $y_i$ and the model's predictions $\hat{y}_i$. Unlike classification where errors are categorical (correct vs. incorrect), regression errors possess **magnitude**, **direction**, and **differing real-world economic impacts**.

Let the residual (prediction error) for observation $i$ be defined as:
$$e_i = y_i - \hat{y}_i$$

We will implement each metric from first principles using NumPy, explain its mathematical properties, explore its limitations, and verify it against scikit-learn.

---

### 2.1 Mean Absolute Error (MAE)

The **Mean Absolute Error** measures the average magnitude of the residuals without regard to direction:
$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i| = \frac{1}{n} \sum_{i=1}^{n} |e_i|$$

**Key Properties:**
- **Units**: Identical to the target variable $y$ (e.g., dollars, square feet, days).
- **Linear Penalty**: An error of \$20,000 is penalized exactly twice as much as an error of \$10,000.
- **Robustness**: Because residuals are not squared, MAE is much less sensitive to extreme outliers than MSE or RMSE.
- **Optimization Target**: Minimizing MAE under convex optimization yields the **conditional median** of $y$ given $X$, rather than the conditional mean.
- **Limitation**: MAE treats all errors of magnitude $|e_i|$ identically, regardless of whether a few massive errors could bankrupt the business.

---

### 2.2 Mean Squared Error (MSE) and Root Mean Squared Error (RMSE)

The **Mean Squared Error** measures the average of the squared prediction errors:
$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \frac{1}{n} \sum_{i=1}^{n} e_i^2$$

The **Root Mean Squared Error** is the square root of the MSE:
$$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

**Key Properties:**
- **Quadratic Penalty**: Squaring disproportionately penalizes large errors. An error of \$20,000 contributes $400,000,000$ to the sum, four times more than an error of \$10,000 ($100,000,000$).
- **Units**: MSE is expressed in **squared units** (e.g., $\text{dollars}^2$), making direct communication with stakeholders difficult. RMSE restores the original units (dollars).
- **Optimization Target**: Minimizing MSE/RMSE yields the **conditional mean** of $y$ given $X$.
- **Mathematical Relationship Between RMSE and MAE**:
  By Jensen's Inequality and the Cauchy-Schwarz inequality, for any set of errors:
  $$\text{MAE} \le \text{RMSE} \le \sqrt{n} \cdot \text{MAE}$$
  - $\text{RMSE} = \text{MAE}$ **if and only if** all absolute errors are exactly identical ($|e_1| = |e_2| = \dots = |e_n|$).
  - The ratio $\frac{\text{RMSE}}{\text{MAE}}$ serves as an indicator of error variance. A high ratio indicates the presence of a few very large errors.

---

### 2.3 Coefficient of Determination ($R^2$) and Adjusted $R^2$

The **Coefficient of Determination** ($R^2$) measures the proportion of variance in the dependent variable that is predictable from the independent variables relative to a constant baseline (the mean of $y$):
$$R^2 = 1 - \frac{\text{RSS}}{\text{TSS}} = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$$
where:
- $\text{RSS} = \sum_{i=1}^n (y_i - \hat{y}_i)^2$ is the **Residual Sum of Squares**.
- $\text{TSS} = \sum_{i=1}^n (y_i - \bar{y})^2$ is the **Total Sum of Squares** (the variance of $y$ scaled by $n-1$).

**Critical Insights on $R^2$:**
- **Baseline Comparison**: An $R^2$ of 0 means the model performs no better than predicting the training target mean $\bar{y}$.
- **Can $R^2$ Be Negative?** **Yes!** When evaluated on out-of-sample validation or test data, if the model's predictions have larger squared error than simply predicting the mean of the test data ($\text{RSS} > \text{TSS}$), $R^2 < 0$. This indicates severe model failure or distribution shift.
- **High $R^2 \ne$ Valid Model**: You can have an $R^2$ of 0.95 on a model that severely violates linearity, exhibits massive heteroscedasticity, or fails completely on high-value outliers.
- **Correlation $\ne$ Causation**: $R^2$ measures linear association and variance explained; it provides zero evidence of causal mechanisms.

#### Adjusted $R^2$
In multiple linear regression fitted via OLS, adding any regressor to the model mechanically decreases RSS (or leaves it unchanged), causing raw $R^2$ to increase monotonically even if the added feature is pure random noise.

**Adjusted $R^2$** penalizes the inclusion of extraneous predictors by dividing each sum of squares by its respective degrees of freedom:
$$R^2_{\text{adj}} = 1 - \left[ \frac{(1 - R^2)(n - 1)}{n - p - 1} \right] = 1 - \frac{\text{RSS} / (n - p - 1)}{\text{TSS} / (n - 1)}$$
where $n$ is the sample size and $p$ is the number of predictors (excluding the intercept).

> [!NOTE]
> **Limitations of Adjusted $R^2$**: Adjusted $R^2$ is strictly valid only for OLS models evaluated on the training set under classical Gauss-Markov assumptions. It cannot be used to compare models across different validation splits, nor is it meaningful for non-linear models (Decision Trees, Random Forests) where the effective number of parameters $p$ is undefined.

---

### 2.4 Median Absolute Error (MedAE)

The **Median Absolute Error** is defined as:
$$\text{MedAE} = \text{median}(|y_1 - \hat{y}_1|, |y_2 - \hat{y}_2|, \dots, |y_n - \hat{y}_n|)$$

- **Extreme Robustness**: MedAE completely ignores the magnitude of the largest 50% of errors. If 5% of properties have catastrophic data entry errors (\$10M instead of \$100k), MedAE remains completely unchanged.
- **Use Case**: Determining the typical error experienced by the median user or transaction when the error distribution is heavily skewed or contaminated with anomalies.

---

### 2.5 Percentage Metrics: MAPE and sMAPE

The **Mean Absolute Percentage Error (MAPE)** expresses errors as a percentage of actual values:
$$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \left| \frac{y_i - \hat{y}_i}{y_i} \right|$$

**Critical Failure Modes of MAPE:**
1. **Division by Zero**: If any actual target $y_i = 0$, MAPE is strictly undefined ($\infty$).
2. **Extreme Value Sensitivity Near Zero**: If $y_i = 0.01$ and $\hat{y}_i = 1.0$, the percentage error is $9,900\%$, completely dominating the metric.
3. **Asymmetric Penalty**: For a true value of $y = 100$:
   - An underprediction of $\hat{y} = 0$ yields $|100 - 0| / 100 = 100\%$ error.
   - An overprediction of $\hat{y} = 300$ yields $|100 - 300| / 100 = 200\%$ error.
   MAPE systematically penalizes overpredictions much more heavily than underpredictions.
4. **Negative Values**: If target values can be negative (e.g., profit/loss, temperature), percentage errors become nonsensical.

To address MAPE's asymmetry and unbounded upper limit, the **Symmetric Mean Absolute Percentage Error (sMAPE)** is commonly used:
$$\text{sMAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \frac{2 |y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$$
- Bounds each term between $0\%$ and $200\%$.
- Treats overestimates and underestimates more symmetrically.
- Still undefined if both $y_i = 0$ and $\hat{y}_i = 0$ (must handle $0/0$ explicitly as $0\%$).

Let us now implement every metric from scratch in Python and verify our implementations against scikit-learn."""))

    # -------------------------------------------------------------------------
    # CODE CELL: MANUAL METRICS & SKLEARN COMPARISON
    # -------------------------------------------------------------------------
    cells.append(("code", r"""import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    mean_absolute_percentage_error
)

# -------------------------------------------------------------------------
# Manual NumPy Implementations of Regression Metrics
# -------------------------------------------------------------------------
def manual_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    '''Calculate Mean Absolute Error manually.'''
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def manual_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    '''Calculate Mean Squared Error manually.'''
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))

def manual_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    '''Calculate Root Mean Squared Error manually.'''
    return float(np.sqrt(manual_mse(y_true, y_pred)))

def manual_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    '''Calculate Coefficient of Determination (R^2) manually.'''
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        return 0.0 if ss_res == 0.0 else -np.inf
    return float(1.0 - (ss_res / ss_tot))

def manual_adjusted_r2(y_true: np.ndarray, y_pred: np.ndarray, num_features: int) -> float:
    '''Calculate Adjusted R^2 manually.'''
    n = len(y_true)
    r2 = manual_r2(y_true, y_pred)
    df_denom = n - num_features - 1
    if df_denom <= 0:
        raise ValueError(f"Sample size n={n} must be greater than num_features+1={num_features+1}")
    return float(1.0 - ((1.0 - r2) * (n - 1) / df_denom))

def manual_medae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    '''Calculate Median Absolute Error manually.'''
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.median(np.abs(y_true - y_pred)))

def manual_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    '''
    Calculate Mean Absolute Percentage Error (expressed as fraction 0.0 - 1.0).
    Raises ValueError if any actual value is zero.
    '''
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if np.any(y_true == 0.0):
        raise ValueError("MAPE is undefined when actual target values contain zero. Use WAPE or MAE instead.")
    return float(np.mean(np.abs((y_true - y_pred) / y_true)))

def manual_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    '''
    Calculate Symmetric Mean Absolute Percentage Error (expressed as percentage 0 - 100%).
    Handles y_true == y_pred == 0 safely as 0.0 error.
    '''
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    zero_mask = (y_true == 0.0) & (y_pred == 0.0)
    
    # Avoid division by zero
    ratio = np.zeros_like(y_true)
    non_zero = ~zero_mask
    ratio[non_zero] = np.abs(y_pred[non_zero] - y_true[non_zero]) / denominator[non_zero]
    return float(np.mean(ratio) * 100.0)

# -------------------------------------------------------------------------
# Test Verification on Synthetic Benchmark Vectors
# -------------------------------------------------------------------------
y_actual = np.array([300000.0, 450000.0, 220000.0, 580000.0, 390000.0, 710000.0])
y_predicted = np.array([315000.0, 430000.0, 240000.0, 550000.0, 410000.0, 680000.0])
p_features = 3

# Compute manual values
m_mae = manual_mae(y_actual, y_predicted)
m_mse = manual_mse(y_actual, y_predicted)
m_rmse = manual_rmse(y_actual, y_predicted)
m_r2 = manual_r2(y_actual, y_predicted)
m_adj_r2 = manual_adjusted_r2(y_actual, y_predicted, p_features)
m_medae = manual_medae(y_actual, y_predicted)
m_mape = manual_mape(y_actual, y_predicted)
m_smape = manual_smape(y_actual, y_predicted)

# Compute scikit-learn values
sk_mae = mean_absolute_error(y_actual, y_predicted)
sk_mse = mean_squared_error(y_actual, y_predicted)
sk_rmse = mean_squared_error(y_actual, y_predicted, squared=False) if 'squared' in mean_squared_error.__code__.co_varnames else np.sqrt(sk_mse)
sk_r2 = r2_score(y_actual, y_predicted)
sk_medae = median_absolute_error(y_actual, y_predicted)
sk_mape = mean_absolute_percentage_error(y_actual, y_predicted)

# Validate exact agreement
assert np.isclose(m_mae, sk_mae), "MAE mismatch!"
assert np.isclose(m_mse, sk_mse), "MSE mismatch!"
assert np.isclose(m_rmse, sk_rmse), "RMSE mismatch!"
assert np.isclose(m_r2, sk_r2), "R^2 mismatch!"
assert np.isclose(m_medae, sk_medae), "MedAE mismatch!"
assert np.isclose(m_mape, sk_mape), "MAPE mismatch!"

print("Manual vs. scikit-learn Verification Summary:")
print("=" * 65)
print(f"{'Metric':<22} | {'Manual NumPy':<18} | {'scikit-learn':<18}")
print("-" * 65)
print(f"{'MAE ($)':<22} | {m_mae:<18.2f} | {sk_mae:<18.2f}")
print(f"{'MSE ($^2)':<22} | {m_mse:<18.2e} | {sk_mse:<18.2e}")
print(f"{'RMSE ($)':<22} | {m_rmse:<18.2f} | {sk_rmse:<18.2f}")
print(f"{'R^2':<22} | {m_r2:<18.4f} | {sk_r2:<18.4f}")
print(f"{'Adjusted R^2 (p=3)':<22} | {m_adj_r2:<18.4f} | {'N/A (statsmodels)':<18}")
print(f"{'Median AE ($)':<22} | {m_medae:<18.2f} | {sk_medae:<18.2f}")
print(f"{'MAPE (fraction)':<22} | {m_mape:<18.4f} | {sk_mape:<18.4f}")
print(f"{'sMAPE (%)':<22} | {m_smape:<18.2f} | {'Custom Metric':<18}")
print("=" * 65)
print("All manual implementations match scikit-learn perfectly!")"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: MATHEMATICAL COMPARISON TABLE & PRACTICAL EXERCISE
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 2.6 Comprehensive Metric Comparison Table

Selecting the proper evaluation metric depends on error distribution, presence of outliers, and business risk:

| Metric | Mathematical Formula | Units | Sensitivity to Large Errors | Main Strengths | Main Weaknesses | Recommended Use Cases |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MAE** | $\frac{1}{n} \sum \|y_i - \hat{y}_i\|$ | Same as $y$ | Moderate (linear) | Intuitive, easy to explain to stakeholders, robust to minor outliers. | Does not penalize occasional catastrophic errors heavily. | Analytics dashboards, real estate appraisal where typical error matters. |
| **MSE** | $\frac{1}{n} \sum (y_i - \hat{y}_i)^2$ | Squared $(y^2)$ | Extremely high (quadratic) | Smooth, differentiable loss function ideal for gradient optimization. | Squared units lack intuitive interpretation; dominated by outliers. | Loss function for training algorithms; internal optimization. |
| **RMSE** | $\sqrt{\text{MSE}}$ | Same as $y$ | High (quadratic inside root) | Preserves original units while heavily penalizing large deviations. | Sensitive to outliers; high variance in heavy-tailed distributions. | Risk-sensitive pricing, safety-critical predictions, mortgage default modeling. |
| **$R^2$** | $1 - \frac{\text{RSS}}{\text{TSS}}$ | Unitless $(-\infty, 1]$ | High (based on squared errors) | Standardized scale relative to mean baseline; comparable across domains. | Can be misleadingly high in non-linear models; can be negative out-of-sample. | High-level model benchmarking and academic reporting. |
| **Adj. $R^2$** | $1 - \frac{\text{RSS}/(n-p-1)}{\text{TSS}/(n-1)}$ | Unitless $(-\infty, 1]$ | High | Penalizes redundant predictors during in-sample feature selection. | Only valid for linear models on training set; invalid for trees or CV splits. | In-sample OLS feature subset selection in econometrics. |
| **MedAE** | $\text{median}(\|y_i - \hat{y}_i\|)$ | Same as $y$ | Zero (breakdown point 50%) | Completely unaffected by anomalies and extreme outliers. | Disregards 50% of the distribution; hides severe catastrophic tail risks. | Heavily contaminated data, user-experience tracking, typical error estimation. |
| **MAPE** | $\frac{100\%}{n} \sum \|\frac{y_i - \hat{y}_i}{y_i}\|$ | Percentage $\%$ | Moderate | Scale-independent; allows comparison across different price tiers. | Undefined for $y=0$; explodes near zero; asymmetrically penalizes overpredictions. | Sales forecasting with strictly positive, uniformly scaled targets. |
| **sMAPE** | $\frac{100\%}{n} \sum \frac{2\|y_i - \hat{y}_i\|}{\|y_i\|+\|\hat{y}_i\|}$ | Percentage $\%$ | Moderate | Symmetric bounds $[0, 200\%]$; bounded impact of individual extreme ratios. | Complex interpretation; still unstable when both values approach zero. | Supply chain and inventory forecasting across multi-tier catalogs. |

---

### 2.7 Practical Exercise: The MAE vs. RMSE Trade-Off

Can Model A have a **better MAE** than Model B, but a **worse RMSE**?
Let us prove this mathematically and computationally.

Suppose a housing valuation engine evaluates 10 properties with true prices $y = [300, 300, 300, 300, 300, 300, 300, 300, 300, 300]$ (in thousands of dollars).
- **Model A (Robust Core, Heavy Tails)**: Predicts 9 properties with tiny errors of \$5k, but makes one massive error of \$90k (perhaps an unusual luxury mansion).
  Errors: $[5, 5, 5, 5, 5, 5, 5, 5, 5, 90]$
- **Model B (Uniform Moderate Spread)**: Predicts all 10 properties with consistent moderate errors of \$20k.
  Errors: $[20, 20, 20, 20, 20, 20, 20, 20, 20, 20]$

Let us calculate both metrics and analyze the business implications."""))

    # -------------------------------------------------------------------------
    # CODE CELL: MAE VS RMSE TRADE-OFF DEMO
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Errors in thousands of dollars
errors_A = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 90.0])
errors_B = np.array([20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0])

mae_A = np.mean(errors_A)
rmse_A = np.sqrt(np.mean(errors_A ** 2))

mae_B = np.mean(errors_B)
rmse_B = np.sqrt(np.mean(errors_B ** 2))

print("MAE vs. RMSE Divergence Analysis:")
print("=" * 60)
print(f"Model A (9 small errors, 1 huge error):")
print(f"  MAE  : ${mae_A:6.2f}k   <-- WINNER on MAE (Lower average error!)")
print(f"  RMSE : ${rmse_A:6.2f}k   <-- LOSER on RMSE (Severe quadratic penalty)")
print(f"  Ratio RMSE / MAE: {rmse_A / mae_A:.2f}")
print("-" * 60)
print(f"Model B (10 uniform moderate errors):")
print(f"  MAE  : ${mae_B:6.2f}k   <-- LOSER on MAE")
print(f"  RMSE : ${rmse_B:6.2f}k   <-- WINNER on RMSE (No extreme outliers)")
print(f"  Ratio RMSE / MAE: {rmse_B / mae_B:.2f} (Exactly 1.0 because errors are uniform)")
print("=" * 60)

# Strategic Business Interpretation
print("\nStrategic Business Decision:")
print("1. If this is a casual consumer browsing portal: Model A is preferable.")
print("   90% of visitors see an amazingly accurate valuation ($5k error), and the median error is $5k.")
print("2. If this is an iBuyer algorithm purchasing homes directly with company capital:")
print("   Model B is mandatory! A single $90k overestimate on a purchase causes massive balance sheet loss.")
print("   RMSE correctly penalizes the existential financial risk of Model A.")"""))

    return cells
