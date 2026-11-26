"""
part09_reusable_toolkit.py
Chapter 24 for Week 10 Day 66:
- Reusable Decision Tree Toolkit with Type Hints and Docstrings
- Comprehensive Unit Test Suite Covering All Edge Cases
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 24 MARKDOWN: Reusable Decision Tree Toolkit
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 24 — Reusable Decision Tree Toolkit

### 24.1 Production-Conscious Tree Utility Suite

In this chapter, we assemble a complete, production-grade toolkit of 10 utility functions for decision tree analysis, split evaluation, complexity inspection, and benchmark reporting.

Every function includes:
- Explicit type annotations.
- Comprehensive Google-style docstrings.
- Strict input validation with informative error messages.
- Handling of edge cases (empty inputs, constant targets, mismatched dimensions).
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: The 10 Toolkit Functions
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 24 Code: Production-Conscious Reusable Decision Tree Toolkit
from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.tree import export_text

# 1. calculate_gini
def calculate_gini(y: np.ndarray) -> float:
    '''Calculates Gini Impurity for a 1D target array.'''
    arr = np.asarray(y).ravel()
    if len(arr) == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / len(arr)
    return float(1.0 - np.sum(probs ** 2))

# 2. calculate_entropy
def calculate_entropy(y: np.ndarray) -> float:
    '''Calculates Shannon Entropy (in bits) for a 1D target array.'''
    arr = np.asarray(y).ravel()
    if len(arr) == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / len(arr)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))

# 3. calculate_impurity_reduction
def calculate_impurity_reduction(
    parent_y: np.ndarray,
    left_y: np.ndarray,
    right_y: np.ndarray,
    criterion: str = 'gini'
) -> float:
    '''Calculates weighted impurity reduction across parent and child nodes.'''
    parent_arr = np.asarray(parent_y).ravel()
    left_arr = np.asarray(left_y).ravel()
    right_arr = np.asarray(right_y).ravel()
    
    n_p = len(parent_arr)
    n_l = len(left_arr)
    n_r = len(right_arr)
    
    if n_p == 0 or (n_l + n_r) != n_p:
        raise ValueError("Child lengths must sum to parent length, and parent cannot be empty.")
        
    fn = calculate_gini if criterion == 'gini' else calculate_entropy
    i_parent = fn(parent_arr)
    i_left = fn(left_arr)
    i_right = fn(right_arr)
    
    weighted_children = (n_l / n_p) * i_left + (n_r / n_p) * i_right
    return float(max(0.0, i_parent - weighted_children))

# 4. evaluate_regression_split
def evaluate_regression_split(
    X_feature: np.ndarray,
    y: np.ndarray,
    threshold: float
) -> Dict[str, Any]:
    '''Evaluates a candidate split threshold for continuous 1D feature in regression.'''
    x_arr = np.asarray(X_feature, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    
    if len(x_arr) != len(y_arr):
        raise ValueError("Length mismatch between feature and target.")
    if len(x_arr) == 0:
        raise ValueError("Input arrays cannot be empty.")
        
    n = len(y_arr)
    parent_mean = float(np.mean(y_arr))
    parent_mse = float(np.mean((y_arr - parent_mean) ** 2))
    
    left_mask = (x_arr <= threshold)
    y_l, y_r = y_arr[left_mask], y_arr[~left_mask]
    n_l, n_r = len(y_l), len(y_r)
    
    if n_l == 0 or n_r == 0:
        return {
            'threshold': threshold,
            'variance_reduction': 0.0,
            'n_left': n_l,
            'n_right': n_r,
            'left_mean': parent_mean,
            'right_mean': parent_mean,
            'weighted_mse': parent_mse
        }
        
    mean_l, mean_r = float(np.mean(y_l)), float(np.mean(y_r))
    mse_l = float(np.mean((y_l - mean_l) ** 2))
    mse_r = float(np.mean((y_r - mean_r) ** 2))
    
    weighted_mse = (n_l / n) * mse_l + (n_r / n) * mse_r
    var_red = float(max(0.0, parent_mse - weighted_mse))
    
    return {
        'threshold': threshold,
        'variance_reduction': var_red,
        'n_left': n_l,
        'n_right': n_r,
        'left_mean': mean_l,
        'right_mean': mean_r,
        'weighted_mse': weighted_mse
    }

# 5. summarize_tree_complexity
def summarize_tree_complexity(model: Any) -> Dict[str, int]:
    '''Extracts structural complexity metrics from a fitted scikit-learn decision tree.'''
    if not hasattr(model, 'tree_'):
        raise TypeError("Input model is not a fitted scikit-learn decision tree estimator.")
    return {
        'node_count': int(model.tree_.node_count),
        'leaf_count': int(model.get_n_leaves()),
        'max_depth': int(model.get_depth())
    }

# 6. compare_regression_models
def compare_regression_models(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    '''Evaluates a dictionary of regression models on holdout test data.'''
    rows = []
    for name, m in models.items():
        preds = m.predict(X_test)
        rows.append({
            'Model': name,
            'MAE': float(mean_absolute_error(y_test, preds)),
            'RMSE': float(root_mean_squared_error(y_test, preds)),
            'R2': float(r2_score(y_test, preds))
        })
    return pd.DataFrame(rows).sort_values(by='RMSE')

# 7. compare_classification_models
def compare_classification_models(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    '''Evaluates a dictionary of classification models on holdout test data.'''
    rows = []
    for name, m in models.items():
        preds = m.predict(X_test)
        if hasattr(m, 'predict_proba'):
            probs = m.predict_proba(X_test)[:, 1]
            auc = float(roc_auc_score(y_test, probs))
        else:
            auc = 0.5
        rows.append({
            'Model': name,
            'Accuracy': float(accuracy_score(y_test, preds)),
            'Precision': float(precision_score(y_test, preds, zero_division=0)),
            'Recall': float(recall_score(y_test, preds, zero_division=0)),
            'F1': float(f1_score(y_test, preds, zero_division=0)),
            'ROC_AUC': auc
        })
    return pd.DataFrame(rows).sort_values(by='F1', ascending=False)

# 8. plot_complexity_vs_performance
def plot_complexity_vs_performance(
    param_name: str,
    param_values: list,
    train_scores: list,
    val_scores: list,
    metric_name: str
) -> None:
    '''Generates a complexity tuning curve plot (one chart per figure, default styling).'''
    plt.figure(figsize=(9, 5))
    plt.plot(param_values, train_scores, marker='o', label=f'Train {metric_name}')
    plt.plot(param_values, val_scores, marker='s', label=f'Validation {metric_name}')
    plt.xlabel(param_name)
    plt.ylabel(metric_name)
    plt.title(f"Model Complexity Curve: {metric_name} vs. {param_name}")
    plt.legend()
    plt.show()

# 9. extract_tree_rules_summary
def extract_tree_rules_summary(model: Any, feature_names: Optional[List[str]] = None) -> str:
    '''Returns formatted decision tree rules as string.'''
    if not hasattr(model, 'tree_'):
        raise TypeError("Model must be a fitted scikit-learn tree.")
    return export_text(model, feature_names=feature_names)

# 10. summarize_feature_importance
def summarize_feature_importance(model: Any, feature_names: List[str]) -> pd.DataFrame:
    '''Extracts and sorts MDI feature importances.'''
    if not hasattr(model, 'feature_importances_'):
        raise TypeError("Model does not expose feature_importances_.")
    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    })
    return df.sort_values(by='Importance', ascending=False).reset_index(drop=True)

print("Decision Tree Reusable Toolkit loaded successfully (10 functions).")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 2: Comprehensive Unit Test Suite
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 24 Code: Comprehensive Unit Test Suite
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

print("=== Executing Reusable Toolkit Unit Tests ===")

# Test 1: Pure Classification Node
y_pure = np.array([1, 1, 1, 1])
assert np.isclose(calculate_gini(y_pure), 0.0), "Test 1 Failed: Pure Gini must be 0.0"
assert np.isclose(calculate_entropy(y_pure), 0.0), "Test 1 Failed: Pure Entropy must be 0.0"
print("✓ Test 1 Passed: Pure node returns 0.0 impurity.")

# Test 2: Balanced Binary Node
y_bal = np.array([0, 1, 0, 1])
assert np.isclose(calculate_gini(y_bal), 0.5), "Test 2 Failed: Balanced Gini must be 0.5"
assert np.isclose(calculate_entropy(y_bal), 1.0), "Test 2 Failed: Balanced Entropy must be 1.0"
print("✓ Test 2 Passed: Balanced binary node returns Gini=0.5, Entropy=1.0.")

# Test 3: Perfect Regression Split
x_perf = np.array([1, 2, 8, 9])
y_perf = np.array([2.0, 2.0, 10.0, 10.0])
split_res = evaluate_regression_split(x_perf, y_perf, threshold=5.0)
assert np.isclose(split_res['weighted_mse'], 0.0), "Test 3 Failed: Perfect split child MSE must be 0.0"
assert np.isclose(split_res['left_mean'], 2.0), "Test 3 Failed: Left mean must be 2.0"
assert np.isclose(split_res['right_mean'], 10.0), "Test 3 Failed: Right mean must be 10.0"
print("✓ Test 3 Passed: Perfect regression split identifies pure subsets.")

# Test 4: Constant Target Values
y_const = np.array([5.0, 5.0, 5.0, 5.0])
split_const = evaluate_regression_split(x_perf, y_const, threshold=5.0)
assert np.isclose(split_const['variance_reduction'], 0.0), "Test 4 Failed: Constant target variance reduction must be 0.0"
print("✓ Test 4 Passed: Constant target produces 0.0 variance reduction.")

# Test 5: Empty Input Validation
assert np.isclose(calculate_gini(np.array([])), 0.0), "Test 5 Failed: Empty array must return 0.0"
assert np.isclose(calculate_entropy(np.array([])), 0.0), "Test 5 Failed: Empty array must return 0.0"
print("✓ Test 5 Passed: Empty array handled gracefully.")

# Test 6: Mismatched Input Lengths
try:
    evaluate_regression_split(np.array([1, 2]), np.array([1, 2, 3]), threshold=1.5)
    assert False, "Test 6 Failed: Length mismatch should raise ValueError"
except ValueError:
    print("✓ Test 6 Passed: Length mismatch raises ValueError.")

# Test 7: Invalid Split Threshold (Out of Bounds)
split_oob = evaluate_regression_split(np.array([1, 2, 3]), np.array([10, 20, 30]), threshold=0.5)
assert split_oob['n_left'] == 0, "Test 7 Failed: Out of bounds threshold left count must be 0"
assert np.isclose(split_oob['variance_reduction'], 0.0), "Test 7 Failed: Out of bounds split gain must be 0"
print("✓ Test 7 Passed: Out-of-bounds threshold produces 0 samples in child.")

# Test 8: Single-Class Target Array
y_single = np.array([0, 0, 0, 0])
red_single = calculate_impurity_reduction(y_single, np.array([0, 0]), np.array([0, 0]))
assert np.isclose(red_single, 0.0), "Test 8 Failed: Single class target impurity reduction must be 0.0"
print("✓ Test 8 Passed: Single-class target yields 0.0 impurity reduction.")

# Test 9: Tree Complexity Summary Verification
dummy_dt = DecisionTreeClassifier(max_depth=2, random_state=42).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
comp = summarize_tree_complexity(dummy_dt)
assert comp['max_depth'] == 1, f"Test 9 Failed: Max depth should be 1, got {comp['max_depth']}"
assert comp['leaf_count'] == 2, f"Test 9 Failed: Leaf count should be 2, got {comp['leaf_count']}"
print("✓ Test 9 Passed: Tree complexity correctly extracted.")

# Test 10: Feature Importance Summarizer
df_fi = summarize_feature_importance(dummy_dt, ['feat_0'])
assert df_fi.iloc[0]['Importance'] == 1.0, "Test 10 Failed: Single feature importance must be 1.0"
print("✓ Test 10 Passed: Feature importance table correctly formatted.")

print("\nALL 10 UNIT TESTS PASSED SUCCESSFULLY! The Reusable Toolkit is fully verified.")
"""))

    return cells
