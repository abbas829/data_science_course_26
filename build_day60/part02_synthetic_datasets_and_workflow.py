"""
part02_synthetic_datasets_and_workflow.py
Chapter 3: Build a Simple Synthetic Dataset
Chapter 4: The Machine Learning Workflow
"""

def get_cells():
    cells = []
    
    # Chapter 3 Markdown
    cells.append(("markdown", r"""# Chapter 3: Build a Simple Synthetic Dataset

## 1. Concept and Definition
A **synthetic dataset** is an artificially generated collection of data points created algorithmically according to known mathematical functions and probabilistic sampling rules. 

In this chapter, we synthesize two benchmark datasets:
1. **Dataset A (House Prices):** A continuous regression dataset with $N = 2,000$ residential housing transactions.
2. **Dataset B (Customer Churn):** A binary classification dataset with $N = 3,000$ telecommunication customer accounts exhibiting realistic class imbalance.

## 2. Why Synthetic Data Matters in Machine Learning Pedagogy
* **Known Ground Truth:** In real-world data, the true underlying function $f^*(\mathbf{x})$ is unknown and obscured by measurement error, hidden confounders, and survivorship bias. With synthetic data, we define $f^*(\mathbf{x})$ explicitly. This allows us to observe whether our trained models actually recover the true data-generating parameters.
* **Controlled Diagnostics:** We can systematically alter feature collinearity, noise magnitude ($\sigma_\epsilon$), non-linearity, and class imbalance to evaluate how different algorithms respond under isolated stresses.

> **Cautionary Principle:** Excellent performance on synthetic data does **not** guarantee real-world success. Real-world data exhibits distribution drift, unobserved confounding variables, non-Gaussian noise, missingness mechanisms (MNAR), and non-stationary feedback loops that synthetic generators rarely capture.

## 3. Mathematical Specification of Dataset A (House Prices)
We generate $N = 2,000$ observations with 5 features:
* `area_sqft` $\sim \mathcal{U}(650, 4200)$
* `bedrooms` $\sim \text{Categorical}(\{1, 2, 3, 4, 5\})$ correlated with area
* `bathrooms` $\sim \text{Round}(1.0 + 0.6 \times \text{bedrooms} + \mathcal{U}(0, 1))$
* `house_age` $\sim \mathcal{U}(0, 50)$ (years)
* `distance_to_city` $\sim \mathcal{U}(1.2, 35.0)$ (miles)

The true continuous price generating process is:
$$\text{Price} = 65{,}000 + 175 \times \text{area\_sqft} + 14{,}000 \times \text{bedrooms} + 9{,}500 \times \text{bathrooms} - 1{,}400 \times \text{house\_age} - 3{,}200 \times \text{distance\_to\_city} + \epsilon$$
where $\epsilon \sim \mathcal{N}(0, 28{,}000^2)$ represents irreducible market valuation noise.
"""))

    # Chapter 3 Code: Dataset A Generation
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Dataset A: House Prices Regression Dataset (N = 2,000)
# -------------------------------------------------------------------------
N_HOUSES: int = 2000

# Generate features using explicit generator rng
area_sqft = rng.uniform(700, 4200, size=N_HOUSES)
bedrooms = np.clip(np.round(1 + (area_sqft / 1000) + rng.normal(0, 0.5, size=N_HOUSES)), 1, 5).astype(int)
bathrooms = np.clip(np.round(0.75 * bedrooms + rng.uniform(0.2, 1.2, size=N_HOUSES)), 1, 4).astype(int)
house_age = np.round(rng.uniform(0, 50, size=N_HOUSES), 1)
distance_to_city = np.round(rng.uniform(1.0, 35.0, size=N_HOUSES), 2)

# Transparent linear data-generating function + Gaussian noise
true_intercept = 65000.0
beta_area = 175.0
beta_beds = 14000.0
beta_baths = 9500.0
beta_age = -1400.0
beta_dist = -3200.0
noise_std = 28000.0

noise = rng.normal(0.0, noise_std, size=N_HOUSES)

price = (
    true_intercept
    + beta_area * area_sqft
    + beta_beds * bedrooms
    + beta_baths * bathrooms
    + beta_age * house_age
    + beta_dist * distance_to_city
    + noise
)

# Minimum price clamp to preserve realism
price = np.maximum(price, 85000.0).round(2)

df_housing = pd.DataFrame({
    'area_sqft': np.round(area_sqft, 1),
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'house_age': house_age,
    'distance_to_city': distance_to_city,
    'price': price
})

print(f"Dataset A (House Prices) Generated: Shape = {df_housing.shape}")
df_housing.info()
"""))

    # Chapter 3 Code: Inspect Housing Data
    cells.append(("code", r"""# Summary statistics for House Prices
df_housing_desc = df_housing.describe().round(2)
display(df_housing_desc)
"""))

    # Chapter 3 Markdown: Dataset B Specification
    cells.append(("markdown", r"""## 4. Mathematical Specification of Dataset B (Customer Churn)
We generate $N = 3,000$ customer accounts for a binary classification task:
* `tenure_months` $\sim \mathcal{U}(1, 72)$ (integer months)
* `monthly_charges` $\sim \mathcal{U}(20.0, 120.0)$ (\$ per month)
* `support_calls` $\sim \text{Poisson}(\lambda=1.8)$
* `contract_type` $\in \{\text{"Month-to-Month"}, \text{"One-Year"}, \text{"Two-Year"}\}$
* `payment_method` $\in \{\text{"Electronic Check"}, \text{"Credit Card"}, \text{"Bank Transfer"}\}$

The latent log-odds (logit $z$) of churning are defined as:
$$z = -1.10 - 0.045 \times \text{tenure} + 0.018 \times \text{monthly\_charges} + 0.42 \times \text{support\_calls} + \gamma_{\text{contract}} + \gamma_{\text{payment}} + \epsilon_{\text{churn}}$$
The churn probability is obtained via the logistic sigmoid:
$$p = \sigma(z) = \frac{1}{1 + e^{-z}}$$
and observed churn $y_i \sim \text{Bernoulli}(p_i)$ yields an imbalanced target ($\approx 22\text{--}26\%$ churners).
"""))

    # Chapter 3 Code: Dataset B Generation
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Dataset B: Customer Churn Classification Dataset (N = 3,000)
# -------------------------------------------------------------------------
N_CUSTOMERS: int = 3000

tenure_months = rng.integers(1, 73, size=N_CUSTOMERS)
monthly_charges = np.round(rng.uniform(20.0, 120.0, size=N_CUSTOMERS), 2)
support_calls = rng.poisson(lam=1.8, size=N_CUSTOMERS)

contract_types = np.array(["Month-to-Month", "One-Year", "Two-Year"])
contract_weights = [0.55, 0.25, 0.20]
contract_type = rng.choice(contract_types, p=contract_weights, size=N_CUSTOMERS)

payment_methods = np.array(["Electronic Check", "Credit Card", "Bank Transfer"])
payment_weights = [0.45, 0.30, 0.25]
payment_method = rng.choice(payment_methods, p=payment_weights, size=N_CUSTOMERS)

# Map categorical effects on latent logit
contract_effect_map = {"Month-to-Month": 0.70, "One-Year": -0.40, "Two-Year": -1.20}
payment_effect_map = {"Electronic Check": 0.35, "Credit Card": -0.15, "Bank Transfer": -0.20}

contract_effects = np.vectorize(contract_effect_map.get)(contract_type)
payment_effects = np.vectorize(payment_effect_map.get)(payment_method)

# Latent logit calculation
latent_logit = (
    -1.10
    - 0.045 * tenure_months
    + 0.018 * monthly_charges
    + 0.420 * support_calls
    + contract_effects
    + payment_effects
    + rng.normal(0, 0.25, size=N_CUSTOMERS)
)

# Sigmoid link function
churn_prob = 1.0 / (1.0 + np.exp(-latent_logit))
churn = (rng.uniform(size=N_CUSTOMERS) < churn_prob).astype(int)

df_churn = pd.DataFrame({
    'tenure_months': tenure_months,
    'monthly_charges': monthly_charges,
    'support_calls': support_calls,
    'contract_type': contract_type,
    'payment_method': payment_method,
    'churn': churn
})

print(f"Dataset B (Customer Churn) Generated: Shape = {df_churn.shape}")
print(f"Target Class Distribution (Churn):\n{df_churn['churn'].value_counts(normalize=True).round(4)}")
df_churn.info()
"""))

    # Chapter 3 Visualizations (One figure per chart, default styles, no explicit colors/styles!)
    cells.append(("markdown", r"""### 3.1 Exploratory Visualizations of Synthetic Datasets
We visualize key relationships. In accordance with strict styling standards, each chart is generated in its own independent figure using default Matplotlib formatting without manually hardcoded color or style overrides.
"""))

    cells.append(("code", r"""# Figure 1: House Prices vs Living Area (Scatter Plot)
plt.figure()
plt.scatter(df_housing['area_sqft'], df_housing['price'], alpha=0.4)
plt.title("House Price vs. Living Area (Square Feet)")
plt.xlabel("Living Area (sqft)")
plt.ylabel("Price ($)")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", r"""# Figure 2: Customer Churn Rate by Contract Type (Bar Plot)
contract_churn = df_churn.groupby('contract_type')['churn'].mean().reset_index()

plt.figure()
plt.bar(contract_churn['contract_type'], contract_churn['churn'])
plt.title("Observed Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Proportion Churned")
plt.grid(True)
plt.show()
"""))

    # Chapter 4 Markdown: The Machine Learning Workflow
    cells.append(("markdown", r"""# Chapter 4: The Machine Learning Workflow

## 1. Concept and Definition
A production-grade **Machine Learning Workflow** is a disciplined, leakage-free lifecycle spanning 12 sequential stages from initial problem definition to post-deployment monitoring. 

Machine learning is not merely calling `.fit()` and `.predict()`. It is an empirical engineering discipline requiring strict separation between hypothesis formulation, model exploration, and final generalization testing.

## 2. The 12-Stage Supervised Learning Lifecycle

```
[1. Problem Definition] 
       │
[2. Target & Metric Alignment]
       │
[3. Raw Data Audit & Exploration]
       │
[4. Partitioning Strategy (Train / Val / Test)] ──> [Freeze Test Set!]
       │
[5. Heuristic Baseline Establishment] (DummyRegressor / DummyClassifier)
       │
[6. Candidate Model Exploration] (Linear, Trees, Ensembles)
       │
[7. Validation & Cross-Validation] (Strict fold-level preprocessing)
       │
[8. Model Comparison & Diagnostics]
       │
[9. Candidate Selection & Hyperparameter Tuning]
       │
[10. Final Evaluation on Untouched Test Set] (Exactly ONCE)
       │
[11. Full Pipeline Serialization] (joblib.dump: Imputer + Scaler + Model)
       │
[12. Deployment Monitoring & Drift Detection]
```

## 3. Review of Data Leakage Prevention (Day 59 Foundations)
Data leakage occurs when training algorithms inadvertently access target information or statistical parameters from validation or test partitions.

### The Three Cardinal Leakage Rules:
1. **Never fit preprocessing on the full dataset:** Scalers (`StandardScaler`), encoders (`OneHotEncoder`), and imputers (`SimpleImputer`) must compute statistics ($\mu, \sigma$, categories) **exclusively on the training partition**. Fitting before splitting creates severe preprocessing leakage.
2. **Never leak the target into the feature matrix:** Avoid features that represent post-event facts, proxy target labels, or operational artifacts created after the prediction window closes.
3. **Keep the test partition frozen:** The test set must be sealed in a cryptographic vault until all modeling decisions, algorithm selections, feature choices, and hyperparameter tunings are final. Evaluating candidates repeatedly on the test set causes **adaptive overfitting (test set snooping)**.
"""))

    return cells
