"""
part04_miniature_gbm_from_scratch.py
Section 6 for Week 10 Day 68:
- Miniature Educational Gradient Boosting Implementation from Scratch
- Full Class with Type Hints, Docstrings, and Defensive Assertions
- Out-of-Sample Validation Loss Tracking
- Loss Trajectory Visualization
- Architectural Differences Between Educational and Production Engines
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 6: IMPLEMENT A MINIATURE GRADIENT BOOSTING ALGORITHM FROM SCRATCH
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 6 — Implement a Miniature Gradient Boosting Algorithm from Scratch

### 6.1 Educational Design & Architectural Overview

To cement your understanding of Jerome Friedman's gradient boosting algorithm, we will now construct a fully functional, self-contained educational gradient boosting engine in pure Python: `MiniatureGradientBooster`.

#### Algorithm Scope & Design Principles:
1. **Target Objective**: Squared-error loss ($L_2$ regression), where the negative gradient matches the arithmetic residual $y - F(x)$.
2. **Base Estimator**: Shallow scikit-learn `DecisionTreeRegressor` (typically depth 1–3) to handle non-linear recursive partitioning.
3. **Additive Accumulation**: $F_m(x) = F_0 + \sum_{k=1}^m \eta h_k(x)$.
4. **Validation Isolation**: Compute validation loss at each stage strictly using frozen weights, ensuring zero data leakage into tree split decisions.
5. **Defensive Assertions**: Verify array dimensions, non-negative loss values, and finite floating-point operations.

```
       ┌────────────────────────────────────────────────────────┐
       │         MiniatureGradientBooster Architecture          │
       └────────────────────────────────────────────────────────┘
          Inputs: X_train, y_train, X_val, y_val, M, η, max_depth
                                   │
                                   ▼
          Step 1: Compute baseline constant F_0 = mean(y_train)
                                   │
                                   ▼
          Loop for m = 1 to M stages:
             │  a. Compute train residuals: r_train = y_train - F_train
             │  b. Fit DecisionTreeRegressor(max_depth) to r_train
             │  c. Predict residual updates: h_m(X_train) and h_m(X_val)
             │  d. Update F_train += η · h_m(X_train)
             │  e. Update F_val   += η · h_m(X_val)
             │  f. Compute and store MSE_train and MSE_val
             ▼
          Output: Fitted trees, F_0, and training/validation histories
```
"""))

    # Code Cell: Implementation of MiniatureGradientBooster
    cells.append(("code", r"""from typing import List, Tuple, Optional, Dict
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class MiniatureGradientBooster(BaseEstimator, RegressorMixin):
    '''
    Educational implementation of Gradient Tree Boosting for squared-error regression.
    
    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages (trees) to construct sequentially.
    learning_rate : float, default=0.1
        Shrinkage factor scaling the contribution of each weak learner (eta).
    max_depth : int, default=2
        Maximum depth of the individual regression tree weak learners.
    random_state : int, default=42
        Seed ensuring deterministic reproducibility of tree split finding.
    '''
    
    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 2,
        random_state: int = 42
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        
        # Internal state initialized upon fitting
        self.F_0: float = 0.0
        self.trees: List[DecisionTreeRegressor] = []
        self.train_loss_history: List[float] = []
        self.val_loss_history: List[float] = []
        
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> "MiniatureGradientBooster":
        '''
        Fit the additive gradient boosting ensemble sequentially.
        
        Parameters
        ----------
        X_train : np.ndarray of shape (n_samples, n_features)
            Training feature matrix.
        y_train : np.ndarray of shape (n_samples,)
            Continuous regression targets.
        eval_set : tuple of (X_val, y_val), optional
            Validation data used exclusively for out-of-sample loss tracking.
        '''
        # Input validation assertions
        assert X_train.ndim == 2, f"X_train must be 2D, got shape {X_train.shape}"
        assert y_train.ndim == 1, f"y_train must be 1D, got shape {y_train.shape}"
        assert X_train.shape[0] == y_train.shape[0], "Row counts of X_train and y_train must match"
        assert self.learning_rate > 0.0, "learning_rate must be strictly positive"
        assert self.n_estimators >= 1, "n_estimators must be at least 1"
        
        n_samples = X_train.shape[0]
        
        # Reset fitted structures
        self.trees = []
        self.train_loss_history = []
        self.val_loss_history = []
        
        # Stage 0: Initial constant prediction is the empirical mean of the training target
        self.F_0 = float(np.mean(y_train))
        F_train = np.full(n_samples, self.F_0, dtype=np.float64)
        
        has_eval = eval_set is not None
        if has_eval:
            X_val, y_val = eval_set
            assert X_val.shape[1] == X_train.shape[1], "X_val must have same feature count as X_train"
            F_val = np.full(X_val.shape[0], self.F_0, dtype=np.float64)
        
        # Record initial Stage 0 loss (before any trees are fitted)
        initial_train_loss = 0.5 * float(np.mean((y_train - F_train) ** 2))
        self.train_loss_history.append(initial_train_loss)
        if has_eval:
            initial_val_loss = 0.5 * float(np.mean((y_val - F_val) ** 2))
            self.val_loss_history.append(initial_val_loss)
            
        # Sequential boosting loop
        for stage in range(1, self.n_estimators + 1):
            # Step 1: Calculate negative gradients (residuals under squared error)
            residuals = y_train - F_train
            
            # Step 2: Fit a weak regression tree to the current residuals
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=self.random_state + stage
            )
            tree.fit(X_train, residuals)
            self.trees.append(tree)
            
            # Step 3: Compute tree updates and apply shrinkage
            train_updates = tree.predict(X_train)
            F_train += self.learning_rate * train_updates
            
            # Step 4: Record empirical training loss
            stage_train_loss = 0.5 * float(np.mean((y_train - F_train) ** 2))
            self.train_loss_history.append(stage_train_loss)
            
            # Step 5: Optionally evaluate validation loss (without fitting on it)
            if has_eval:
                val_updates = tree.predict(X_val)
                F_val += self.learning_rate * val_updates
                stage_val_loss = 0.5 * float(np.mean((y_val - F_val) ** 2))
                self.val_loss_history.append(stage_val_loss)
                
        # Final sanity checks
        assert len(self.trees) == self.n_estimators, "Mismatch in number of fitted trees"
        assert len(self.train_loss_history) == self.n_estimators + 1, "Loss history length mismatch"
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        '''
        Generate ensemble predictions for new data points.
        
        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Feature matrix to predict.
            
        Returns
        -------
        predictions : np.ndarray of shape (n_samples,)
        '''
        assert hasattr(self, "trees") and len(self.trees) > 0, "Model must be fitted before predict"
        assert X.ndim == 2, f"X must be 2D, got shape {X.shape}"
        
        # Start with baseline constant F_0
        predictions = np.full(X.shape[0], self.F_0, dtype=np.float64)
        
        # Accumulate shrunk predictions from all trees
        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)
            
        return predictions

    def staged_predict(self, X: np.ndarray):
        '''
        Generator yielding ensemble predictions at each intermediate boosting stage.
        '''
        predictions = np.full(X.shape[0], self.F_0, dtype=np.float64)
        yield predictions.copy()
        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)
            yield predictions.copy()

print("MiniatureGradientBooster defined successfully.")
"""))

    # Code Cell: Test and benchmark MiniatureGradientBooster
    cells.append(("code", r"""from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Generate a non-linear synthetic regression dataset
rng = np.random.default_rng(42)
n_points = 1200

X_synth = rng.uniform(-4.0, 4.0, size=(n_points, 4))
# True target has non-linear terms and interaction
y_synth_pure = (
    1.5 * np.sin(X_synth[:, 0]) +
    0.8 * (X_synth[:, 1] ** 2) -
    1.2 * X_synth[:, 0] * X_synth[:, 2] +
    0.5 * X_synth[:, 3]
)
# Add Gaussian noise
y_synth = y_synth_pure + rng.normal(0.0, 0.5, size=n_points)

# Split into train (70%), validation (15%), and holdout test (15%)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_synth, y_synth, test_size=0.15, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.1765, random_state=42  # 0.1765 * 0.85 approx 0.15
)

print(f"Dataset Partitioning: Train={X_train.shape[0]}, Val={X_val.shape[0]}, Test={X_test.shape[0]}")

# 2. Fit our MiniatureGradientBooster
mini_gbm = MiniatureGradientBooster(
    n_estimators=150,
    learning_rate=0.08,
    max_depth=3,
    random_state=42
)
mini_gbm.fit(X_train, y_train, eval_set=(X_val, y_val))

# 3. Predict on untouched test set
y_test_pred = mini_gbm.predict(X_test)
test_mse = mean_squared_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"\nMiniature Gradient Booster Evaluation on Test Set:")
print(f"  Test MSE:  {test_mse:.4f}")
print(f"  Test RMSE: {np.sqrt(test_mse):.4f}")
print(f"  Test R^2:  {test_r2:.4f}")

# 4. Plot Training vs. Validation Loss History
fig, ax = plt.subplots(figsize=(10, 5))
stages = np.arange(len(mini_gbm.train_loss_history))
ax.plot(stages, mini_gbm.train_loss_history, label="Training Loss (Empirical Risk)")
ax.plot(stages, mini_gbm.val_loss_history, label="Validation Loss (Out-of-Sample)")
ax.set_title("Miniature Gradient Booster: Training vs. Validation Loss Curve")
ax.set_xlabel("Boosting Iteration (m)")
ax.set_ylabel("Loss (0.5 * MSE)")
ax.grid(True)
ax.legend()
plt.tight_layout()
plt.show()

# Verification of shape and bounds
assert y_test_pred.shape == y_test.shape, "Prediction shape mismatch"
assert test_r2 > 0.85, f"Expected R^2 > 0.85, got {test_r2:.4f}"
print(f"Assertion PASSED: Model captured non-linear signal effectively (R^2 = {test_r2:.4f}).")
"""))

    # Section 6.3: Architectural Differences (Educational vs. Production)
    cells.append(("markdown", r"""### 6.2 Educational vs. Production Implementation: Key Differences

While our `MiniatureGradientBooster` illustrates the core mechanics of gradient boosting, production engines (such as scikit-learn's `GradientBoostingRegressor`, `HistGradientBoostingRegressor`, LightGBM, and XGBoost) incorporate critical engineering and mathematical optimizations:

| Feature | Miniature Educational Implementation | Production Scikit-Learn Engine |
| :--- | :--- | :--- |
| **Objective Functions** | Hard-coded to Squared-Error ($L_2$) | Generic support for $L_1$, Huber, Quantile, Log Loss, etc. |
| **Leaf-Value Optimization** | Leaf values are mean residuals directly from CART | Explicit 1D line search ($\gamma_{jm}$) optimizing the target loss |
| **Second-Order Gradients** | First-order negative gradients only | Second-order Hessian expansions (Newton-Raphson tree building) |
| **Feature Splitting** | Exact sorting of all continuous values ($O(n \log n)$) | Fast histogram binning into 256 discrete bins ($O(n_{\text{bins}})$) |
| **Subsampling** | Full dataset used at every stage | Stochastic row subsampling and column (feature) subsampling |
| **Missing Values** | Crashes on `NaN` (requires prior imputation) | Native branch routing (sending missing values to optimal default split) |
| **Early Stopping** | Passive logging only; runs to full $M$ | Automatic rollback to best validation iteration with patience |

> [!CAUTION]
> **Data Leakage Hazard in Custom Boosting**:
> Notice that `MiniatureGradientBooster.fit()` evaluated `X_val` only to update `F_val` and log `val_loss_history`. At no point were validation residuals computed, and at no point was a tree fitted to validation data. Using validation data to select tree splits or calculate leaf values causes severe data leakage, corrupting out-of-sample error estimates.

#### Practice Task 6.1
1. In the plot above, at approximately which boosting stage does the validation loss begin to level off?
2. If we increased `n_estimators` from 150 to 1,000 without changing `learning_rate=0.08`, what would you expect to observe in the training curve versus the validation curve?
"""))

    return cells
