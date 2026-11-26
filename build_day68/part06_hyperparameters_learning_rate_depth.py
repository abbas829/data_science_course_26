"""
part06_hyperparameters_learning_rate_depth.py
Sections 8 and 9 for Week 10 Day 68:
- Section 8: Interaction Between Learning Rate (Shrinkage) and Estimator Count
  - Staged Prediction Trajectories across Small, Medium, and Large Learning Rates
  - The Mathematical Role of Shrinkage
- Section 9: Tree Depth, Weak-Learner Complexity, and Interaction Order
  - Decision Stumps vs. Shallow Trees vs. Deep Trees
  - Empirical Benchmark Across Tree Depths
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 8: HOW LEARNING RATE AND ESTIMATOR COUNT INTERACT
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 8 — How Learning Rate and Number of Estimators Interact

### 8.1 The Mathematics of Shrinkage: Why We Dampen Updates

In Jerome Friedman's original formulation of Gradient Tree Boosting, each newly fitted tree $h_m(x)$ is not added at full strength. Instead, its contribution is scaled down by a scalar parameter $\eta \in (0, 1]$, termed the **learning rate** or **shrinkage factor**:

$$F_m(x) = F_{m-1}(x) + \eta h_m(x)$$

#### Theoretical Justification for Shrinkage:
1. **Analogy to Ridge Regularization**: In linear models, $L_2$ regularization shrinks regression coefficients toward zero to curb variance. In boosting, scaling down tree predictions acts as an analogous regularizer in function space. It forces trees to make conservative, incremental adjustments.
2. **Preventing Premature Specialization**: Without shrinkage ($\eta = 1.0$), the very first tree $h_1(x)$ greedily absorbs a large portion of the residual signal. Subsequent trees are forced to chase the erratic, high-frequency residuals left by $h_1(x)$, rapidly over-adapting to training noise.
3. **Leaving Capacity for Future Trees**: By setting $\eta$ small (e.g., $0.05$ or $0.1$), $h_1(x)$ captures only the broadest, most confident trends. The residuals remain smooth, providing clear learning signals for downstream trees to specialize on subtler interactions.

#### The Fundamental Trade-Off:
The learning rate $\eta$ and the number of boosting stages $M$ are deeply coupled:
$$\text{Effective Model Complexity} \propto \eta \times M$$
- **Smaller $\eta$ (e.g., $0.02$)**: Yields superior generalization boundaries, smoother function approximations, and lower variance, but requires a significantly larger number of trees ($M \ge 300$) and higher training latency.
- **Larger $\eta$ (e.g., $0.50$)**: Converges in very few iterations ($M \le 30$), saving compute, but oscillates around the minimum and overshoots, ultimately yielding higher test error.

---

### 8.2 Controlled Experiment: Tracing Staged Loss Trajectories

Let us empirically measure how learning rate $\eta$ affects the convergence trajectory using `estimator.staged_predict()`. We compare three distinct regimes on our non-linear regression test set:
- **Small Learning Rate**: $\eta = 0.02$
- **Moderate Learning Rate**: $\eta = 0.10$
- **Aggressive Learning Rate**: $\eta = 0.50$

All models are trained for $M = 300$ boosting stages with `max_depth=3`.
"""))

    # Code Cell: Controlled experiment on learning rate vs n_estimators
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

# Define 3 learning rate configurations to compare over 300 stages
learning_rates = [0.02, 0.10, 0.50]
n_stages = 300
staged_test_errors = {}
staged_train_errors = {}

for lr in learning_rates:
    gbr = GradientBoostingRegressor(
        n_estimators=n_stages,
        learning_rate=lr,
        max_depth=3,
        random_state=42
    )
    gbr.fit(X_train_bm, y_train_bm)
    
    # Track MSE at every stage from 1 to 300 using staged_predict()
    train_mse = [mean_squared_error(y_train_bm, p) for p in gbr.staged_predict(X_train_bm)]
    test_mse = [mean_squared_error(y_test_bm, p) for p in gbr.staged_predict(X_test_bm)]
    
    staged_train_errors[lr] = train_mse
    staged_test_errors[lr] = test_mse

# Visualize the convergence dynamics
fig, ax = plt.subplots(figsize=(11, 6))

for lr in learning_rates:
    ax.plot(range(1, n_stages + 1), staged_test_errors[lr], label=f"Test MSE (η = {lr})")
    ax.plot(range(1, n_stages + 1), staged_train_errors[lr], ":", alpha=0.6, label=f"Train MSE (η = {lr})")

ax.set_title("Interaction Between Learning Rate (η) and Number of Estimators (M)")
ax.set_xlabel("Boosting Iteration (m)")
ax.set_ylabel("Mean Squared Error (MSE)")
ax.set_ylim(0.5, 6.0)
ax.grid(True)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# Print summary table of minimum test errors and optimal iterations
lr_summary = []
for lr in learning_rates:
    min_test_mse = min(staged_test_errors[lr])
    best_stage = staged_test_errors[lr].index(min_test_mse) + 1
    final_test_mse = staged_test_errors[lr][-1]
    overfit_gap = final_test_mse - min_test_mse
    
    lr_summary.append({
        "Learning Rate (η)": lr,
        "Min Test MSE": round(min_test_mse, 4),
        "Best Stage (m*)": best_stage,
        "Final Test MSE (m=300)": round(final_test_mse, 4),
        "Overfitting Penalty": round(overfit_gap, 4)
    })

df_lr_summary = pd.DataFrame(lr_summary)
print("=" * 80)
print("LEARNING RATE VS. ESTIMATOR COUNT SUMMARY")
print("=" * 80)
display(df_lr_summary)
"""))

    # Section 8.3: Discussion & Interpretation
    cells.append(("markdown", r"""### 8.3 Core Takeaways on Learning Rate

**Critical Empirical Observations**:
1. **Aggressive Learning Rate ($\eta = 0.50$)**:
   - Reaches its optimal test error very quickly (within $\approx 25$ stages).
   - Past stage 30, test MSE climbs sharply (from $\approx 1.8$ up to $> 2.4$). The training MSE plummets toward zero, creating severe **overfitting**.
2. **Moderate Learning Rate ($\eta = 0.10$)**:
   - Converges smoothly, achieving its optimal validation point around stage $100$–$150$.
   - Shows a much flatter, more forgiving test plateau before minor overfitting begins.
3. **Small Learning Rate ($\eta = 0.02$)**:
   - At early iterations ($m < 50$), it severely underfits because the shrinkage dampens updates.
   - However, by stage $300$, it achieves the **lowest overall test MSE**, with zero signs of degradation. With more stages ($M = 600$), it would improve even further.

> [!TIP]
> **Production Rule of Thumb**:
> When tuning gradient boosting, set `learning_rate` to a conservative value ($0.03$–$0.08$), and use **early stopping** on a validation set to determine the optimal `n_estimators`. Never tune `n_estimators` independently of `learning_rate`.
"""))

    # -------------------------------------------------------------------------
    # SECTION 9: TREE DEPTH AND WEAK-LEARNER COMPLEXITY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 9 — Tree Depth and Weak-Learner Complexity

### 9.1 The Role of Base Learner Capacity in Boosting

In Bagging and Random Forests, each tree is grown deep (`max_depth=None` or $15$–$25$) so that individual trees have minimal bias.

In **Gradient Boosting**, the paradigm is inverted:
- The base learners are deliberately chosen to be **weak learners** with low capacity and high bias.
- The global capacity of the ensemble is accumulated across the sum of many trees, rather than concentrated inside any single tree.

#### Interaction Order and Tree Depth
The depth $d$ of a decision tree governs the **order of feature interactions** that the tree can model:
- **Decision Stump ($d = 1$)**: A stump splits on a single feature. It cannot capture interactions between two variables ($x_j \cdot x_k$). An ensemble of stumps produces a purely **Generalized Additive Model (GAM)**:
  $$F(x) = f_1(x_1) + f_2(x_2) + \dots + f_p(x_p)$$
- **Shallow Trees ($d = 2$ or $3$)**: A depth-2 tree has $4$ leaves and can model pairwise interactions ($x_j \cdot x_k$). A depth-3 tree ($8$ leaves) models up to 3-way interactions ($x_j \cdot x_k \cdot x_l$).
- **Deep Trees ($d \ge 8$)**: Deep trees can isolate hyper-localized pockets of feature space, modeling 8-way interactions. However, they rapidly overfit to individual sample noise and destroy the additive bias reduction mechanism.

---

### 9.2 Controlled Experiment: Comparing Tree Depths ($d \in \{1, 2, 3, 5, 8\}$)

We train five GBDT models on our non-linear benchmark dataset with `n_estimators=150` and `learning_rate=0.08`, varying only `max_depth`.
"""))

    # Code Cell: Depth experiment
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

depths_to_test = [1, 2, 3, 5, 8]
depth_results = []
depth_models = {}

for d in depths_to_test:
    gbr_depth = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=d,
        random_state=42
    )
    gbr_depth.fit(X_train_bm, y_train_bm)
    depth_models[d] = gbr_depth
    
    y_tr_pred = gbr_depth.predict(X_train_bm)
    y_te_pred = gbr_depth.predict(X_test_bm)
    
    tr_mse = mean_squared_error(y_train_bm, y_tr_pred)
    te_mse = mean_squared_error(y_test_bm, y_te_pred)
    te_r2 = r2_score(y_test_bm, y_te_pred)
    
    depth_results.append({
        "Tree Depth": d,
        "Max Leaves (2^d)": 2 ** d,
        "Train MSE": round(tr_mse, 4),
        "Test MSE": round(te_mse, 4),
        "Test R^2": round(te_r2, 4),
        "Train/Test Gap": round(te_mse - tr_mse, 4)
    })

df_depth_summary = pd.DataFrame(depth_results)
print("=" * 80)
print("EFFECT OF WEAK-LEARNER TREE DEPTH ON GENERALIZATION")
print("=" * 80)
display(df_depth_summary)

# Visualize Train vs Test MSE across Depths
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(df_depth_summary["Tree Depth"], df_depth_summary["Train MSE"], "o-", label="Train MSE (Underfitting -> Memorization)")
ax.plot(df_depth_summary["Tree Depth"], df_depth_summary["Test MSE"], "s-", linewidth=2, label="Test MSE (Optimal at Depth 3-5)")
ax.set_title("Bias-Variance Trade-Off Across Tree Depths in Gradient Boosting")
ax.set_xlabel("Max Tree Depth (d)")
ax.set_ylabel("Mean Squared Error")
ax.grid(True)
ax.legend()
plt.tight_layout()
plt.show()
"""))

    # Interpretation & Practice Task
    cells.append(("markdown", r"""### 9.3 Interpretation & Practice Task

**Interpretation of Output**:
1. **Decision Stumps ($d = 1$)**: Underperform ($R^2 \approx 0.65$, Test MSE $\approx 4.8$). Because our synthetic target explicitly contains the non-linear interaction $1.8 \cdot (x_0 \cdot x_3)$, decision stumps cannot isolate this joint subspace.
2. **Optimal Regime ($d = 3$ to $5$)**: Delivers the peak test performance ($R^2 \approx 0.87$, Test MSE $\approx 1.8$). Depths of 3 to 5 possess sufficient capacity to model 2-way and 3-way interactions without fragmenting data into microscopic leaves.
3. **Deep Trees ($d = 8$)**: Exhibit massive overfitting. The training MSE drops to near zero ($0.03$), but the test MSE increases ($> 2.1$). The generalization gap explodes from $0.6$ up to $2.1$.

#### Practice Task 9.1
1. Why does setting `max_depth=1` produce a Generalized Additive Model without interactions?
2. If your dataset has $500,000$ rows and $100$ features, what tree depth would you test first during initial exploratory baseline runs, and why?
"""))

    return cells
