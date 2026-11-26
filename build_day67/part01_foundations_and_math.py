"""
part01_foundations_and_math.py
Sections A and B for Week 10 Day 67:
- Notebook Title and Curriculum Context
- Section A: Introduction to Ensemble Learning
- Section B: Mathematical Foundations of Combining Predictions
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # NOTEBOOK TITLE & CURRICULUM CONTEXT
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Week 10 Day 67 — Ensemble Learning Fundamentals: Bagging, Random Forests, Extra Trees, Boosting, and Model Combination

## Course Context & Learning Objectives

Welcome to **Week 10, Day 67** of our Data Science and Machine Learning curriculum. On Day 66, we explored decision trees for regression and classification: recursive partitioning, axis-aligned splits, Gini impurity, Shannon entropy, variance reduction, pre-pruning constraints, and minimal cost-complexity post-pruning ($R_\alpha(T) = R(T) + \alpha |T|$).

While decision trees provide intuitive decision rules, handle non-linear interactions, and require minimal feature scaling, we uncovered their primary structural flaw: **high variance**. A small perturbation in the training dataset can radically alter the root split, cascading through downstream branches and producing an entirely different model topology. Furthermore, an unconstrained tree easily memorizes random training noise, resulting in severe overfitting and poor generalization.

Today, we resolve this limitation through **Ensemble Learning**. Ensemble learning is the discipline of strategically constructing and combining multiple diverse base estimators to create a unified meta-predictor that achieves superior predictive accuracy, stability, and generalization than any individual component model could achieve alone.

Ensemble methods form the undisputed bedrock of competitive tabular machine learning. Across commercial systems—from credit fraud scoring and algorithmic underwriting to search ranking and churn prevention—ensembles such as Random Forests and Gradient Boosted Decision Trees dominate performance benchmarks.

---

### Core Learning Outcomes

By completing this master-class notebook, you will be able to:
1. **Explain the Variance Reduction Principle**: Mathematically and graphically demonstrate why averaging diverse, low-bias estimators reduces variance without sacrificing predictive capacity.
2. **Master Bootstrap Sampling**: Implement sampling with replacement in NumPy, compute the unique sample proportion, and prove why $P(\text{excluded}) = (1 - 1/n)^n \approx e^{-1} \approx 36.8\%$.
3. **Train Bagging Architectures**: Deploy `BaggingRegressor` and `BaggingClassifier` across various base estimators, sample fractions, and feature subsampling configurations.
4. **Dissect Random Forests from First Principles**: Trace the double-randomization mechanism (bootstrap rows + random feature subsets at every split) and examine hyperparameter trade-offs (`n_estimators`, `max_features`, `min_samples_leaf`).
5. **Leverage Out-of-Bag (OOB) Evaluation**: Derive OOB scoring mechanics, inspect `oob_score_`, and contrast OOB estimates with cross-validation and sequestered holdout test sets.
6. **Deploy Extra Trees (Extremely Randomized Trees)**: Implement `ExtraTreesClassifier` and `ExtraTreesRegressor`, comparing their randomized threshold search against standard Random Forests.
7. **Understand Sequential Boosting**: Differentiate parallel variance reduction (bagging) from sequential bias reduction (boosting), understanding additive updates $F_m(x) = F_{m-1}(x) + \eta h_m(x)$.
8. **Train AdaBoost, Gradient Boosting, and HistGradientBoosting**: Build and compare classic adaptive boosting, negative-gradient residual fitting, and binned histogram-based tree engines.
9. **Execute Leakage-Safe Pipelines**: Encapsulate imputation, encoding, and ensemble models inside scikit-learn `Pipeline` and `ColumnTransformer` workflows.
10. **Build Comprehensive Capstones & Debugging Laboratories**: Execute end-to-end regression (House Prices) and classification (Customer Risk) capstones, resolve 20 realistic production bugs, and complete 50 exercises, 10 advanced challenges, and 40 interview questions.

---

# Section A — Introduction to Ensemble Learning

### A.1 Why Single Models Struggle to Generalize

When fitting a single predictive model—whether an ordinary least squares regression, a logistic classifier, or an unpruned CART decision tree—the model is constrained by its specific inductive biases:
- **High Bias (Underfitting)**: Simple parametric models (e.g., linear regression) impose rigid structural assumptions. If the true data-generating process contains non-linear interactions, the model cannot capture them regardless of sample size.
- **High Variance (Overfitting)**: Highly flexible non-parametric models (e.g., deep decision trees) have near-infinite capacity. They fit the specific sample idiosyncrasies and random noise of the training data, leading to a large generalization gap.
- **Sample Sensitivity**: A single decision tree is unstable. Re-sampling 10% of the training data often produces an entirely different set of splits.

Ensemble learning addresses these vulnerabilities by aggregating the predictions of multiple base estimators. The core intuition is inspired by **Condorcet's Jury Theorem** (1785): if a group of independent, diverse decision-makers each has an individual probability $p > 0.5$ of making a correct decision, the probability that the majority vote is correct approaches $1.0$ as the number of voters increases.

---

### A.2 Model Diversity: The Sine Qua Non of Ensembles

Combining multiple copies of the **identical** model provides zero benefit:
$$\frac{1}{M} \sum_{m=1}^M \hat{y}(x) = \hat{y}(x)$$

For an ensemble to outperform its constituent parts, the individual base models must be **diverse**—their prediction errors must be largely uncorrelated. When model $A$ makes an error on an observation, models $B$ and $C$ should predict correctly, allowing the aggregate consensus to cancel out individual errors.

Diversity can be introduced through several orthogonal mechanisms:
1. **Data Perturbation**: Training each model on a distinct subset or bootstrap resample of the training observations (Bagging).
2. **Feature Perturbation**: Restricting each decision split to evaluate only a random subset of available features (Random Forests).
3. **Algorithm Perturbation**: Combining fundamentally different model families (e.g., averaging a Logistic Regression, a k-Nearest Neighbors, and a Decision Tree via Voting or Stacking).
4. **Target / Residual Perturbation**: Sequentially fitting subsequent models to the pseudo-residuals or misclassified sample weights of prior iterations (Boosting).

---

### A.3 The Major Ensemble Families

| Method | Core Mechanism | Base Learners | Primary Objective | Training Nature |
| :--- | :--- | :--- | :--- | :--- |
| **Bagging (Bootstrap Aggregating)** | Bootstrap sampling with replacement; parallel model fitting; simple averaging or voting. | Deep, low-bias decision trees (or other high-variance models). | **Reduce Variance** | Parallel (embarrassingly parallelizable across CPU cores). |
| **Random Forest** | Bagging + random feature subsampling (`max_features`) at every split. | Deep, unpruned decision trees. | **Reduce Variance & Tree Correlation** | Parallel. |
| **Extra Trees (Extremely Randomized Trees)** | Random Forests + drawn random split thresholds for candidate features. | Deep, unpruned decision trees. | **Reduce Variance & Accelerate Training** | Parallel. |
| **Boosting (AdaBoost, GBDT, HistGBDT)** | Sequential additive learning; each new learner fits errors or gradients of prior models. | Shallow, high-bias decision trees (stumps or depth 3–6). | **Reduce Bias & Improve Accuracy** | Sequential (dependent on previous step). |
| **Voting / Averaging** | Parallel training of diverse model classes; aggregate via majority vote or mean probabilities. | Heterogeneous algorithms (e.g. Ridge + SVM + Random Forest). | **Exploit Complementary Strengths** | Parallel. |
| **Stacking (Stacked Generalization)** | Out-of-fold predictions from base models serve as training features for a meta-estimator. | Heterogeneous base estimators + linear/logistic meta-model. | **Learn Optimal Combination Weights** | Two-tier cross-validated training. |

> [!WARNING]
> **Ensemble Overfitting and Distribution Shift**: While ensembles reduce variance or bias, they are not immune to failure. A poorly tuned gradient booster with too many trees will memorize noise. Furthermore, if the test distribution shifts fundamentally from the training distribution (covariate shift), an ensemble will fail just as catastrophically as a single model.
"""))
    # -------------------------------------------------------------------------
    # SECTION B MARKDOWN: Mathematical Foundations of Combining Predictions
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section B — Mathematical Foundations of Combining Predictions

### B.1 Mathematical Formulation of Regression Averaging

Consider an ensemble of $M$ individual regression estimators $\hat{f}_1(\mathbf{x}), \hat{f}_2(\mathbf{x}), \dots, \hat{f}_M(\mathbf{x})$.
The unweighted ensemble prediction is the arithmetic mean:
$$\hat{f}_{\text{ens}}(\mathbf{x}) = \frac{1}{M} \sum_{m=1}^M \hat{f}_m(\mathbf{x})$$

More generally, a weighted ensemble assigns non-negative weights $w_m \ge 0$ satisfying $\sum_{m=1}^M w_m = 1$:
$$\hat{f}_{\text{ens}}(\mathbf{x}) = \sum_{m=1}^M w_m \hat{f}_m(\mathbf{x})$$

---

### B.2 The Error Correlation Theorem (Why Correlation Dictates Gain)

Let the prediction error of model $m$ on an observation $\mathbf{x}$ be $\epsilon_m = \hat{f}_m(\mathbf{x}) - y(\mathbf{x})$.
Assume each model is unbiased ($\mathbb{E}[\epsilon_m] = 0$) with identical error variance $\text{Var}(\epsilon_m) = \sigma^2$, and the pairwise correlation between any two distinct models' errors is $\rho \in [-1, 1]$:
$$\text{Corr}(\epsilon_j, \epsilon_k) = \rho \quad \forall j \ne k$$

The error of the unweighted average ensemble is $\bar{\epsilon} = \frac{1}{M} \sum_{m=1}^M \epsilon_m$.
The expected variance of the ensemble error is:
$$\text{Var}(\bar{\epsilon}) = \text{Var}\left( \frac{1}{M} \sum_{m=1}^M \epsilon_m \right) = \frac{1}{M^2} \left[ \sum_{m=1}^M \text{Var}(\epsilon_m) + \sum_{j=1}^M \sum_{k \ne j}^M \text{Cov}(\epsilon_j, \epsilon_k) \right]$$

Since there are $M$ variance terms and $M(M - 1)$ covariance terms where $\text{Cov}(\epsilon_j, \epsilon_k) = \rho \sigma^2$:
$$\text{Var}(\bar{\epsilon}) = \frac{1}{M^2} \left[ M \sigma^2 + M(M - 1) \rho \sigma^2 \right] = \frac{\sigma^2}{M} + \frac{M - 1}{M} \rho \sigma^2$$

Rearranging into its canonical form:
$$\text{Var}(\bar{\epsilon}) = \rho \sigma^2 + \frac{1 - \rho}{M} \sigma^2$$

> [!IMPORTANT]
> **Implications of the Correlation Theorem**:
> 1. **Zero Correlation ($\rho = 0$)**: If base models are completely independent, $\text{Var}(\bar{\epsilon}) = \frac{\sigma^2}{M}$. As $M \to \infty$, the ensemble error variance approaches **zero**.
> 2. **Perfect Correlation ($\rho = 1$)**: If base models are identical, $\text{Var}(\bar{\epsilon}) = 1 \cdot \sigma^2 + 0 = \sigma^2$. Averaging provides **zero variance reduction**.
> 3. **The Asymptotic Floor**: As ensemble size $M \to \infty$, the term $\frac{1-\rho}{M} \sigma^2 \to 0$. The variance of the ensemble is strictly bounded below by $\rho \sigma^2$. Therefore, the only way to achieve superior ensemble performance is to **reduce the inter-model correlation $\rho$**.

---

### B.3 Classification Combining Rules

For classification into $K$ classes, models output either discrete class predictions $\hat{y}_m \in \{1, \dots, K\}$ or class probability vectors $\hat{\mathbf{p}}_m(\mathbf{x}) = [\hat{p}_{m,1}, \dots, \hat{p}_{m,K}]^T$.

1. **Hard Voting (Majority / Plurality Vote)**:
   $$\hat{y}_{\text{ens}}(\mathbf{x}) = \arg\max_{k \in \{1, \dots, K\}} \sum_{m=1}^M \mathbb{I}(\hat{y}_m(\mathbf{x}) = k)$$
   Each base model casts a single vote. The class receiving the most votes wins.
2. **Soft Voting (Probability Averaging)**:
   $$\hat{p}_{\text{ens}, k}(\mathbf{x}) = \frac{1}{M} \sum_{m=1}^M \hat{p}_{m,k}(\mathbf{x}), \quad \hat{y}_{\text{ens}}(\mathbf{x}) = \arg\max_{k} \hat{p}_{\text{ens}, k}(\mathbf{x})$$
   Predicted probabilities are averaged across all models. Soft voting typically outperforms hard voting because it weights high-confidence predictions more heavily than marginal 51/49 split votes.
3. **Probability Calibration in Soft Voting**:
   Soft voting assumes that base model probabilities represent genuine, calibrated posterior likelihoods. If an unpruned decision tree outputs extreme overconfident probabilities ($1.0$ or $0.0$) due to small leaf sizes, it will drown out well-calibrated probabilities from logistic or regularized estimators.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Simulation of Ensemble Variance vs. Correlation
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section B Code: Simulating Ensemble Variance Reduction Across Correlation Levels
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Fixed random generator
rng = np.random.default_rng(42)

# Parameters
sigma_sq = 1.0       # Base model error variance
m_values = np.arange(1, 51)  # Number of estimators M from 1 to 50
correlations = [0.0, 0.2, 0.5, 0.8, 1.0]

results = {}
for rho in correlations:
    # Var(ensemble) = rho * sigma^2 + (1 - rho) / M * sigma^2
    var_ens = rho * sigma_sq + ((1.0 - rho) / m_values) * sigma_sq
    results[f"rho={rho}"] = var_ens

df_sim = pd.DataFrame(results, index=m_values)
df_sim.index.name = "Estimator_Count_M"

# Figure B.1: Theoretical Error Variance vs. Ensemble Size
plt.figure(figsize=(9, 5))
for rho in correlations:
    plt.plot(m_values, results[f"rho={rho}"], label=f"Correlation rho = {rho:.1f}")

plt.xlabel("Number of Estimators (M)")
plt.ylabel("Ensemble Error Variance Var(eps)")
plt.title("Figure B.1: The Error Correlation Theorem — Variance Reduction vs. Correlation")
plt.legend()
plt.show()

# Print milestone comparison table
milestones = [1, 5, 10, 25, 50]
print("Milestone Ensemble Variance Comparison:")
print(df_sim.loc[milestones].to_string())
"""))

    return cells
