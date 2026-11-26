"""
part03_splits_and_baselines.py
Chapter 5: Training, Validation, and Test Data
Chapter 6: Establish a Baseline Model
"""

def get_cells():
    cells = []
    
    # Chapter 5 Markdown
    cells.append(("markdown", r"""# Chapter 5: Training, Validation, and Test Data

## 1. Concept and Definition
Data partitioning is the foundational procedure of splitting an available dataset into distinct, non-overlapping subsets before model learning. 

We partition data into three strictly isolated sets:
1. **Training Set ($\mathcal{D}_{\text{train}}$, typically 60%):** The optimization algorithm adjusts model parameters $\theta$ (coefficients, splits, weights) to minimize loss on this data.
2. **Validation Set ($\mathcal{D}_{\text{val}}$, typically 20%):** The practitioner evaluates candidate models, tunes hyperparameters, selects decision thresholds, and detects overfitting on this data.
3. **Test Set ($\mathcal{D}_{\text{test}}$, typically 20%):** An untouched benchmark that provides a clean, unbiased estimate of generalization performance once all engineering decisions are frozen.

## 2. Why Triple-Partition Splitting Matters
If you evaluate your models directly on the training set, you will reward models that memorize random noise.
If you tune hyperparameters repeatedly on the test set, your hyperparameter choices adapt to the idiosyncrasies of that specific sample. This phenomenon, known as **adaptive overfitting** or **test-set snooping**, yields overly optimistic performance metrics that fail upon deployment.

```
Total Dataset (100%)
┌─────────────────────────────────────────────────────────────┐
│                      Available Data                         │
└─────────────────────────────────────────────────────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
Development Data (80%)                          Test Partition (20%)
┌──────────────────────────────────────┐        ┌───────────────────┐
│              Dev Set                 │        │  FROZEN IN VAULT  │
└──────────────────────────────────────┘        └───────────────────┘
        │                                         ▲
        ├───────────────────────┐                 │ Evaluated
        ▼                       ▼                 │ Exactly ONCE
Training Partition (60%)   Validation Partition (20%)
┌──────────────────────┐   ┌───────────────────────┐
│ Fit Model Parameters │   │ Model Comparison &    │
│       θ*             │   │ Hyperparameter Tuning │
└──────────────────────┘   └───────────────────────┘
```

## 3. Stratification for Classification
When the target class distribution is imbalanced (such as in customer churn, fraud detection, or disease diagnosis), random splitting can accidentally produce partitions with disparate positive-class proportions. **Stratified splitting** enforces identical target class frequencies across the training, validation, and test sets.

$$\frac{|\{i \in \mathcal{D}_{\text{train}} : y_i = 1\}|}{|\mathcal{D}_{\text{train}}|} \approx \frac{|\{i \in \mathcal{D}_{\text{val}} : y_i = 1\}|}{|\mathcal{D}_{\text{val}}|} \approx \frac{|\{i \in \mathcal{D}_{\text{test}} : y_i = 1\}|}{|\mathcal{D}_{\text{test}}|}$$

## 4. Alternative Splitting Paradigms
* **Group-Aware Splitting (`GroupShuffleSplit`, `GroupKFold`):** When multiple rows belong to the same entity (e.g., patient, customer, device), all rows for a given entity must reside in the same partition to prevent identity leakage.
* **Temporal Splitting (`TimeSeriesSplit`, Chronological cutoff):** When data has a time dimension, past data must predict future data. Random splitting across time leaks future trends into past predictions.
"""))

    # Chapter 5 Code: Triple Splitting with Assertions
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Partitioning Dataset A: House Prices (Regression)
# -------------------------------------------------------------------------
X_house = df_housing.drop(columns=['price'])
y_house = df_housing['price']

# Step 1: Split into Development (80%) and Test (20%)
X_house_dev, X_house_test, y_house_dev, y_house_test = train_test_split(
    X_house, y_house, test_size=0.20, random_state=SEED
)

# Step 2: Split Development into Train (75% of 80% = 60%) and Val (25% of 80% = 20%)
X_house_train, X_house_val, y_house_train, y_house_val = train_test_split(
    X_house_dev, y_house_dev, test_size=0.25, random_state=SEED
)

# Rigorous partition verification assertions
assert len(X_house_train) == 1200, f"Expected 1200 train rows, got {len(X_house_train)}"
assert len(X_house_val) == 400, f"Expected 400 val rows, got {len(X_house_val)}"
assert len(X_house_test) == 400, f"Expected 400 test rows, got {len(X_house_test)}"
assert len(X_house_train) + len(X_house_val) + len(X_house_test) == len(df_housing)

# Verify disjoint index sets (zero overlap)
idx_train = set(X_house_train.index)
idx_val = set(X_house_val.index)
idx_test = set(X_house_test.index)
assert idx_train.isdisjoint(idx_val)
assert idx_train.isdisjoint(idx_test)
assert idx_val.isdisjoint(idx_test)

print("Dataset A (House Prices) Splitting Summary:")
print(f"  Training Set   : {X_house_train.shape[0]} rows (60%)")
print(f"  Validation Set : {X_house_val.shape[0]} rows (20%)")
print(f"  Test Set       : {X_house_test.shape[0]} rows (20%) [FROZEN]")
"""))

    cells.append(("code", r"""# -------------------------------------------------------------------------
# Partitioning Dataset B: Customer Churn (Classification with Stratification)
# -------------------------------------------------------------------------
X_churn = df_churn.drop(columns=['churn'])
y_churn = df_churn['churn']

# Step 1: Split into Dev (80%) and Test (20%) with Stratification
X_churn_dev, X_churn_test, y_churn_dev, y_churn_test = train_test_split(
    X_churn, y_churn, test_size=0.20, random_state=SEED, stratify=y_churn
)

# Step 2: Split Dev into Train (60%) and Val (20%) with Stratification
X_churn_train, X_churn_val, y_churn_train, y_churn_val = train_test_split(
    X_churn_dev, y_churn_dev, test_size=0.25, random_state=SEED, stratify=y_churn_dev
)

# Verify partition sizes
assert len(X_churn_train) == 1800
assert len(X_churn_val) == 600
assert len(X_churn_test) == 600

# Verify stratification consistency across all partitions
train_churn_rate = float(y_churn_train.mean())
val_churn_rate = float(y_churn_val.mean())
test_churn_rate = float(y_churn_test.mean())
total_churn_rate = float(y_churn.mean())

assert abs(train_churn_rate - total_churn_rate) < 0.015
assert abs(val_churn_rate - total_churn_rate) < 0.015
assert abs(test_churn_rate - total_churn_rate) < 0.015

print("\nDataset B (Customer Churn) Stratified Splitting Summary:")
print(f"  Training Set   : {X_churn_train.shape[0]} rows | Churn Rate: {train_churn_rate:.4f}")
print(f"  Validation Set : {X_churn_val.shape[0]} rows | Churn Rate: {val_churn_rate:.4f}")
print(f"  Test Set       : {X_churn_test.shape[0]} rows | Churn Rate: {test_churn_rate:.4f} [FROZEN]")
"""))

    # Chapter 6 Markdown: Establish a Baseline Model
    cells.append(("markdown", r"""# Chapter 6: Establish a Baseline Model

## 1. Concept and Definition
A **baseline model** is a minimal, computationally trivial reference rule used as the ground floor for evaluating machine learning algorithms.

In Scikit-learn:
* **Regression Baseline:** `DummyRegressor(strategy="mean")` predicts the arithmetic mean of the training target $\bar{y}_{\text{train}}$ for every single observation.
* **Classification Baseline:** `DummyClassifier(strategy="most_frequent")` predicts the majority class label observed in the training partition for every observation.

## 2. Why Every Serious Machine Learning Project Begins with a Baseline
1. **The Minimum Bar for Model Utility:** If a deep neural network, gradient-boosted tree, or polynomial regression cannot beat the performance of predicting a constant value, the model is completely worthless.
2. **Detection of False Accuracy:** On an imbalanced dataset where 95% of transactions are legitimate and 5% are fraudulent, a `DummyClassifier` achieves 95% accuracy by simply predicting 0 every time. Without this baseline, a practitioner might mistakenly celebrate a 92% accurate complex model that is actually *worse* than guessing the majority class!
3. **Benchmarking Return on Complexity:** A complex random forest that requires 200 milliseconds of latency and 4 GB of memory must deliver a substantial performance margin over a baseline to justify its engineering complexity and operational cost.

## 3. Mathematical Properties of Baselines
### Regression Mean Baseline:
$$\hat{y}_{\text{dummy}} = \bar{y}_{\text{train}} = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} y_i$$
When evaluated on unseen validation data:
$$R^2_{\text{dummy}} = 1 - \frac{\sum (y_{\text{val}} - \bar{y}_{\text{train}})^2}{\sum (y_{\text{val}} - \bar{y}_{\text{val}})^2} \approx 0.0$$
If $\bar{y}_{\text{train}} \approx \bar{y}_{\text{val}}$, $R^2 \approx 0$. If there is distribution drift between train and val, $R^2$ will actually be negative!

### Classification Majority Class Baseline:
$$\hat{y}_{\text{dummy}} = \arg\max_c \sum_{i=1}^{N_{\text{train}}} \mathbb{I}(y_i = c)$$
For binary targets where class 0 is the majority:
$$\text{Accuracy}_{\text{dummy}} = \frac{N_{\text{val, class 0}}}{N_{\text{val}}}, \quad \text{Precision}_{\text{dummy}} = 0.0, \quad \text{Recall}_{\text{dummy}} = 0.0, \quad \text{ROC-AUC}_{\text{dummy}} = 0.50$$
"""))

    # Chapter 6 Code: Fit and Evaluate Baselines
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Step 1: Fit and Evaluate DummyRegressor on House Prices
# -------------------------------------------------------------------------
dummy_reg = DummyRegressor(strategy="mean")
dummy_reg.fit(X_house_train, y_house_train)

y_val_house_dummy = dummy_reg.predict(X_house_val)
metrics_reg_dummy = compute_regression_metrics(y_house_val, y_val_house_dummy)

print("Baseline Regression (DummyRegressor) Validation Performance:")
for k, v in metrics_reg_dummy.items():
    print(f"  {k:6s}: {v:12.2f}")
    
# -------------------------------------------------------------------------
# Step 2: Fit and Evaluate DummyClassifier on Customer Churn
# -------------------------------------------------------------------------
dummy_clf = DummyClassifier(strategy="most_frequent")
dummy_clf.fit(X_churn_train, y_churn_train)

y_val_churn_dummy_pred = dummy_clf.predict(X_churn_val)
y_val_churn_dummy_prob = dummy_clf.predict_proba(X_churn_val)[:, 1]

metrics_clf_dummy = compute_classification_metrics(
    y_churn_val, y_val_churn_dummy_pred, y_val_churn_dummy_prob
)

print("\nBaseline Classification (DummyClassifier) Validation Performance:")
for k, v in metrics_clf_dummy.items():
    print(f"  {k:10s}: {v:8.4f}")
"""))

    cells.append(("markdown", r"""### 6.1 Limitations of Baselines
While beating a dummy baseline is a non-negotiable prerequisite, it is rarely sufficient for operational deployment.
* A regression model achieving $R^2 = 0.15$ beats the dummy ($R^2 = 0.0$), but an $R^2$ of 0.15 means 85% of variance remains unexplained.
* A classification model with 80% accuracy beats a 75% majority baseline, but if it has a Recall of 0.10 for the positive class, it misses 90% of churning customers.
* Real-world acceptance criteria must be tied to **business value and operational decision thresholds**, not just outperforming trivial baselines.
"""))

    return cells
