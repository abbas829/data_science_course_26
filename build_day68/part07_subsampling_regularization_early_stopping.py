"""
part07_subsampling_regularization_early_stopping.py
Sections 10, 11, and 12 for Week 10 Day 68:
- Section 10: Subsampling and Stochastic Gradient Boosting (Friedman 2002)
- Section 11: The 8 Regularization Mechanisms in Gradient Boosting
- Section 12: Early Stopping and Validation Curves (Classical & Manual Implementations)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 10: SUBSAMPLING AND STOCHASTIC GRADIENT BOOSTING
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 10 — Subsampling and Stochastic Gradient Boosting

### 10.1 The Stochastic Gradient Boosting Principle

In 2002, Jerome Friedman introduced **Stochastic Gradient Boosting**. At each boosting stage $m$, instead of fitting the regression tree $h_m(x)$ to all $n$ training pseudo-residuals, a random subsample of the training set of size $f \cdot n$ (where $f \in (0, 1]$ is the `subsample` fraction) is drawn **without replacement**.

The tree $h_m(x)$ and its optimal leaf values $\gamma_{jm}$ are computed strictly using this random subsample. The ensemble prediction is then updated for all samples:

$$F_m(x) = F_{m-1}(x) + \eta h_m(x)$$

```
  Stage m: Full Training Set (n samples)
             │
             ▼ Draw random fraction f without replacement (e.g., f = 0.7)
           Subsample Dataset (0.7·n samples)
             │
             ▼ Compute pseudo-residuals & fit tree h_m(x)
           Tree Splits & Leaf Values Determined
             │
             ▼ Add to global ensemble with shrinkage
           F_m(x) = F_{m-1}(x) + η·h_m(x)
```

#### Why Subsampling Acts as a Powerful Regularizer:
1. **Variance Reduction Through Decorrelation**: Just as bootstrap row sampling decorrelates trees in Random Forests, stochastic subsampling introduces randomness into the residual targets, decorrelating consecutive boosting stages.
2. **Computational Acceleration**: Evaluating split criteria on $70\%$ of the data reduces the per-tree computation time by $\approx 30\%$.
3. **Out-of-Bag Gradient Validation**: Observations omitted from the stage-$m$ subsample can be used as an independent check to monitor gradient alignment.

> [!IMPORTANT]
> **Subsampling vs. Random Forest Bootstrapping**:
> - In Random Forests, rows are sampled **with replacement** (standard bootstrap), with $\approx 63.2\%$ unique samples per tree.
> - In Stochastic Gradient Boosting, rows are sampled **without replacement** at a user-defined fraction $f = \text{`subsample`}$ (typically $0.7$–$0.8$). If $f = 1.0$, boosting is deterministic.
> - Values of `subsample < 0.5` often inject excessive gradient variance, causing the ensemble to diverge or underfit unless the learning rate is drastically lowered.

---

### 10.2 Controlled Experiment: Comparing Subsample Fractions

We compare four subsample fractions: $f \in \{1.0, 0.8, 0.5, 0.3\}$ on our regression benchmark.
"""))

    # Code Cell: Subsample experiment
    cells.append(("code", r"""import numpy as np
import pandas as pd
import time
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

subsample_fractions = [1.0, 0.8, 0.5, 0.3]
subsample_records = []

for frac in subsample_fractions:
    t_start = time.perf_counter()
    gbr_sub = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=3,
        subsample=frac,
        random_state=42
    )
    gbr_sub.fit(X_train_bm, y_train_bm)
    duration = time.perf_counter() - t_start
    
    tr_mse = mean_squared_error(y_train_bm, gbr_sub.predict(X_train_bm))
    te_mse = mean_squared_error(y_test_bm, gbr_sub.predict(X_test_bm))
    te_r2 = r2_score(y_test_bm, gbr_sub.predict(X_test_bm))
    
    subsample_records.append({
        "Subsample Fraction": frac,
        "Fit Time (s)": round(duration, 3),
        "Train MSE": round(tr_mse, 4),
        "Test MSE": round(te_mse, 4),
        "Test R^2": round(te_r2, 4),
        "Generalization Gap": round(te_mse - tr_mse, 4)
    })

df_sub_summary = pd.DataFrame(subsample_records)
print("=" * 80)
print("STOCHASTIC GRADIENT BOOSTING: EFFECT OF SUBSAMPLING FRACTION")
print("=" * 80)
display(df_sub_summary)
"""))

    # -------------------------------------------------------------------------
    # SECTION 11: REGULARIZATION IN GRADIENT BOOSTING
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 11 — The 8 Regularization Mechanisms in Gradient Boosting

Gradient Boosted Decision Trees possess immense expressive power. Without strict regularization, an ensemble of 500 trees can easily achieve $0.00$ training error by carving out microscopic leaves around individual noisy training points.

In modern machine learning engineering, controlling model capacity requires coordinating **8 interconnected regularization mechanisms**:

```
                              ┌─────────────────────────────────────────┐
                              │  The 8 GBDT Regularization Mechanisms   │
                              └─────────────────────────────────────────┘
                                                   │
         ┌───────────────────┬─────────────────────┼────────────────────┬────────────────────┐
         │                   │                     │                    │                    │
         ▼                   ▼                     ▼                    ▼                    ▼
   [1] Shrinkage        [2] Estimators        [3] Tree Depth       [4] Leaf Size        [5] Split Samples
   (learning_rate)     (n_estimators)          (max_depth)      (min_samples_leaf)    (min_samples_split)
         │                   │                     │                    │                    │
         └───────────────────┼─────────────────────┴────────────────────┴────────────────────┘
                             │
         ┌───────────────────┴─────────────────────┐
         ▼                                         ▼
   [6] Subsampling                           [7] Early Stopping              [8] Robust Loss Selection
    (subsample < 1.0)                      (n_iter_no_change)                    ('huber', 'absolute_error')
```

### The 8 Mechanisms Explained:
1. **Shrinkage (`learning_rate`)**: Scales each tree's update by $\eta$. Smaller $\eta$ forces conservative, smooth function steps.
2. **Estimator Count (`n_estimators`)**: Limits the total number of boosting stages, preventing infinite functional expansion.
3. **Maximum Depth (`max_depth` / `max_leaf_nodes`)**: Constrains tree interaction complexity. Restricting depth to 2–4 prevents hyper-localized memorization.
4. **Minimum Samples per Leaf (`min_samples_leaf`)**: Guarantees that terminal predictions are averaged over at least $k$ samples, smoothing boundary variance.
5. **Minimum Samples per Split (`min_samples_split`)**: Prohibits branching on thin partitions.
6. **Subsampling (`subsample`)**: Stochastic row sampling injects noise into gradient targets, preventing deterministic over-specialization.
7. **Early Stopping (`n_iter_no_change`)**: Halts training automatically when out-of-sample validation loss stops improving.
8. **Robust Loss Selection (`loss`)**: Selecting Huber or Quantile loss prevents individual outlier labels from generating catastrophic gradient spikes.

---

### Controlled Comparison: High-Capacity vs. Regularized GBDT
"""))

    # Code Cell: Regularized vs Overfitted GBDT
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. High-Capacity / Under-Regularized Model
# Deep trees, high learning rate, no subsampling, no leaf constraints
high_capacity_model = GradientBoostingRegressor(
    n_estimators=250,
    learning_rate=0.30,
    max_depth=7,
    min_samples_leaf=1,
    subsample=1.0,
    random_state=42
)
high_capacity_model.fit(X_train_bm, y_train_bm)

# 2. Balanced / Well-Regularized Model
# Shallow trees, conservative shrinkage, leaf constraints, stochastic subsampling
regularized_model = GradientBoostingRegressor(
    n_estimators=250,
    learning_rate=0.06,
    max_depth=3,
    min_samples_leaf=10,
    subsample=0.8,
    random_state=42
)
regularized_model.fit(X_train_bm, y_train_bm)

# Evaluate both models
models_reg = {
    "Under-Regularized (Overfitted)": high_capacity_model,
    "Well-Regularized (Balanced)": regularized_model
}

reg_comparison = []
for name, m in models_reg.items():
    tr_pred = m.predict(X_train_bm)
    te_pred = m.predict(X_test_bm)
    
    tr_mse = mean_squared_error(y_train_bm, tr_pred)
    te_mse = mean_squared_error(y_test_bm, te_pred)
    te_r2 = r2_score(y_test_bm, te_pred)
    
    reg_comparison.append({
        "Model Configuration": name,
        "Train MSE": round(tr_mse, 4),
        "Test MSE": round(te_mse, 4),
        "Test R^2": round(te_r2, 4),
        "Train/Test Divergence Gap": round(te_mse - tr_mse, 4)
    })

print("=" * 80)
print("REGULARIZATION EFFECTIVENESS COMPARISON")
print("=" * 80)
display(pd.DataFrame(reg_comparison))

# Plot staged test error comparison
fig, ax = plt.subplots(figsize=(10, 5))
hc_staged_test = [mean_squared_error(y_test_bm, p) for p in high_capacity_model.staged_predict(X_test_bm)]
reg_staged_test = [mean_squared_error(y_test_bm, p) for p in regularized_model.staged_predict(X_test_bm)]

ax.plot(range(1, 251), hc_staged_test, label="Under-Regularized Test MSE (Overfitting)")
ax.plot(range(1, 251), reg_staged_test, linewidth=2, label="Well-Regularized Test MSE (Stable Generalization)")
ax.set_title("Test Generalization: Under-Regularized vs. Well-Regularized GBDT")
ax.set_xlabel("Boosting Iteration")
ax.set_ylabel("Mean Squared Error")
ax.set_ylim(1.0, 5.0)
ax.grid(True)
ax.legend()
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # SECTION 12: EARLY STOPPING AND VALIDATION CURVES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 12 — Early Stopping and Validation Curves

### 12.1 The Theory of Early Stopping

Because gradient boosting sequentially minimizes training error at every step, training empirical risk is monotonically non-increasing. However, validation error typically exhibits a **U-shaped curve**:
1. **Initial Phase**: Both training and validation errors decrease as the ensemble learns genuine non-linear patterns.
2. **Optimal Checkpoint ($m^*$)**: Validation error reaches its global minimum. The ensemble has captured all extractable signal.
3. **Overfitting Phase**: Training error continues descending toward zero, but validation error begins rising as subsequent trees memorize observation noise.

```
   Loss (MSE)
     ▲
     │ \
     │  \           Validation Loss (Out-of-sample)
     │   \             /‾‾‾‾‾‾‾‾ Overfitting Regime
     │    \      ___--*  <-- Optimal Checkpoint (m*)
     │     \__---
     │      \
     │       \______ Training Loss (Monotonic descent)
     │              \_________________
     └────────────────────────────────────────► Boosting Stages (m)
```

**Early Stopping** monitors validation loss at each stage and terminates training when:
$$\text{ValLoss}_{m} > \min_{k \le m} \text{ValLoss}_k - \text{tol}$$
for `n_iter_no_change` consecutive iterations (**patience**).

---

### 12.2 Scikit-Learn Native Early Stopping

Scikit-learn implements automated early stopping through:
- `validation_fraction=0.15`: Sequestering 15% of the training set.
- `n_iter_no_change=15`: Patience window of 15 boosting stages.
- `tol=1e-4`: Minimum required loss reduction.
- After early stopping triggers, `estimator.n_estimators_` reports the actual number of trees fitted before termination.
"""))

    # Code Cell: Native early stopping in Scikit-Learn
    cells.append(("code", r"""from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Fit GBR with native automated early stopping
gbr_early = GradientBoostingRegressor(
    n_estimators=500,           # High initial budget
    learning_rate=0.08,
    max_depth=3,
    validation_fraction=0.15,   # Withhold 15% of training samples for early stopping
    n_iter_no_change=15,        # Patience of 15 iterations without improvement
    tol=1e-4,                   # Minimum improvement threshold
    random_state=42
)

t_start = time.perf_counter()
gbr_early.fit(X_train_bm, y_train_bm)
early_fit_duration = time.perf_counter() - t_start

actual_trees = gbr_early.n_estimators_
test_mse_early = mean_squared_error(y_test_bm, gbr_early.predict(X_test_bm))
test_r2_early = r2_score(y_test_bm, gbr_early.predict(X_test_bm))

print("=" * 80)
print("SCIKIT-LEARN NATIVE EARLY STOPPING RESULTS")
print("=" * 80)
print(f"Allocated Budget (n_estimators):     500 trees")
print(f"Actual Trees Fitted before Halt:     {actual_trees} trees")
print(f"Computation Time Saved:              {(1 - actual_trees / 500) * 100:.1f}%")
print(f"Fit Duration:                        {early_fit_duration:.3f} seconds")
print(f"Test MSE at Early Stopped Iteration: {test_mse_early:.4f}")
print(f"Test R^2:                            {test_r2_early:.4f}")
"""))

    # 12.3: Manual Early Stopping Loop
    cells.append(("markdown", r"""### 12.3 Manual Educational Early Stopping with Model Rollback

While scikit-learn's native early stopping is convenient, an elite ML practitioner must understand how to construct a custom early stopping loop from first principles.

#### Critical Implementation Requirement: Model Rollback
When early stopping triggers after $P$ iterations of patience, the current model has executed $P$ stages **past** the optimal checkpoint! A correct implementation must either:
1. Retain a snapshot of the model weights at iteration $m^*$, or
2. Truncate the ensemble trees up to $m^*$, discarding the overfitted tail.
"""))

    # Code Cell: Custom manual early stopping engine
    cells.append(("code", r"""from typing import Tuple, Dict, Any
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
import copy

def fit_gradient_boosting_with_early_stopping(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    max_stages: int = 400,
    learning_rate: float = 0.08,
    max_depth: int = 3,
    patience: int = 15,
    tol: float = 1e-4,
    random_state: int = 42
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    '''
    Manual Gradient Boosting training loop with rigorous early stopping and optimal rollback.
    '''
    F_0 = float(np.mean(y_train))
    F_train = np.full(X_train.shape[0], F_0, dtype=np.float64)
    F_val = np.full(X_val.shape[0], F_0, dtype=np.float64)
    
    trees = []
    train_history = [mean_squared_error(y_train, F_train)]
    val_history = [mean_squared_error(y_val, F_val)]
    
    best_val_loss = val_history[0]
    best_stage = 0
    best_trees_snapshot = []
    no_improvement_counter = 0
    
    for stage in range(1, max_stages + 1):
        residuals = y_train - F_train
        tree = DecisionTreeRegressor(max_depth=max_depth, random_state=random_state + stage)
        tree.fit(X_train, residuals)
        trees.append(tree)
        
        # Update train and validation predictions
        F_train += learning_rate * tree.predict(X_train)
        F_val += learning_rate * tree.predict(X_val)
        
        tr_loss = mean_squared_error(y_train, F_train)
        v_loss = mean_squared_error(y_val, F_val)
        train_history.append(tr_loss)
        val_history.append(v_loss)
        
        # Check for significant improvement
        if v_loss < (best_val_loss - tol):
            best_val_loss = v_loss
            best_stage = stage
            best_trees_snapshot = list(trees)  # Snapshot trees at optimal stage
            no_improvement_counter = 0
        else:
            no_improvement_counter += 1
            
        if no_improvement_counter >= patience:
            print(f"Early stopping triggered at stage {stage}! Best stage was {best_stage}.")
            break
            
    model_artifact = {
        "F_0": F_0,
        "learning_rate": learning_rate,
        "best_stage": best_stage,
        "halt_stage": len(trees),
        "best_trees": best_trees_snapshot,
        "best_val_loss": best_val_loss
    }
    return model_artifact, np.array(train_history), np.array(val_history)

# Split benchmark train data into sub-train (80%) and validation (20%)
X_subtr, X_val_es, y_subtr, y_val_es = train_test_split(
    X_train_bm, y_train_bm, test_size=0.20, random_state=42
)

artifact, tr_hist, val_hist = fit_gradient_boosting_with_early_stopping(
    X_subtr, y_subtr, X_val_es, y_val_es,
    max_stages=350,
    learning_rate=0.08,
    max_depth=3,
    patience=15,
    tol=1e-4
)

print(f"\nManual Engine Summary:")
print(f"  Best Validation Stage: {artifact['best_stage']}")
print(f"  Halt Stage:            {artifact['halt_stage']}")
print(f"  Rollback Truncation:   Discarded final {artifact['halt_stage'] - artifact['best_stage']} overfitted trees.")
print(f"  Best Validation MSE:   {artifact['best_val_loss']:.4f}")

# Predict on test set using rolled-back optimal snapshot
def predict_with_artifact(artifact, X):
    preds = np.full(X.shape[0], artifact["F_0"])
    for tree in artifact["best_trees"]:
        preds += artifact["learning_rate"] * tree.predict(X)
    return preds

y_test_rolled_back = predict_with_artifact(artifact, X_test_bm)
test_mse_rolled_back = mean_squared_error(y_test_bm, y_test_rolled_back)
print(f"  Untouched Test Set MSE: {test_mse_rolled_back:.4f}")
"""))

    # Practice task
    cells.append(("markdown", r"""### 12.4 Practice Task 12.1

1. Why must the validation set used for early stopping remain strictly separate from the final test set?
2. If `patience=1` is used, why might training terminate prematurely on a noisy loss curve?
3. If an engineer simply saves the model after the loop finishes without rollback, how many sub-optimal, overfitted trees does the production model retain?
"""))

    return cells
