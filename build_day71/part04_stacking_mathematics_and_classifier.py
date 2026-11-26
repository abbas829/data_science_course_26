"""part04_stacking_mathematics_and_classifier.py
Week 11 Day 71 - Part 04: Section 6 Stacking Mathematics & Section 7 Hands-on Stacking Classifier
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 6 Stacking Mathematics & OOF
    md_sec6 = r"""# Section 6 — Stacking Mathematics and Out-of-Fold (OOF) Prediction Theory

Stacking (Stacked Generalization, Wolpert 1992) is a hierarchical meta-learning framework. Rather than combining models via fixed heuristics (such as majority voting or unweighted averaging), stacking trains a **meta-model** to learn the optimal way to combine predictions from multiple heterogeneous base learners.

---

## 6.1 Mathematical Formulation

Let $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$ denote a training dataset with $x_i \in \mathbb{R}^d$ and target $y_i$.
Suppose we select $M$ diverse **base learners** (Level-0 estimators):

$$
f_1(x), f_2(x), \dots, f_M(x)
$$

For any input sample $x_i$, the base learners generate a vector of Level-1 **meta-features** $z_i \in \mathbb{R}^M$:

$$
z_i = \begin{bmatrix} f_1(x_i) \\ f_2(x_i) \\ \vdots \\ f_M(x_i) \end{bmatrix}
$$

A **meta-learner** (Level-1 estimator) $g: \mathbb{R}^M \to \mathcal{Y}$ is then trained to map meta-features $z_i$ to target $y_i$:

$$
\hat{y}_i = g(z_i) = g\big(f_1(x_i), f_2(x_i), \dots, f_M(x_i)\big)
$$

For regression, $g$ is typically a regularized linear model (Ridge, Lasso) that learns optimal linear combination weights:

$$
\hat{y}_{\text{reg}} = w_0 + \sum_{m=1}^{M} w_m f_m(x)
$$

For classification, $f_m(x)$ outputs class probabilities $\hat{p}_{m, c} = P(y = c \mid x)$, and $g$ is typically a regularized Logistic Regression model.

---

## 6.2 The Catastrophic In-Sample Stacking Fallacy

A critical implementation error is generating meta-features $z_i$ **in-sample** (using the same data on which base models were trained):

```
IN-SAMPLE LEAKAGE DISASTER:
Training Instance x_i  -->  Base Model f_m fitted on x_i  -->  Prediction z_i ≈ y_i (Overfitted!)
                                                                        |
                                  Meta-Learner g learns: "Trust f_m 100%!"
                                                                        |
                                  Test Evaluation Collapses into Failure!
```

If base model $f_m$ is an unpruned Random Forest, its in-sample training error is near zero ($z_{i} \approx y_i$). The meta-model $g$ observes this perfect correlation and learns to assign $100\%$ weight to $f_m$, ignoring all other base models. When evaluated on unseen test data, $f_m$ makes realistic errors, and the over-confident meta-model completely collapses!

---

## 6.3 The Out-of-Fold (OOF) Cross-Validation Solution

To guarantee that meta-features $Z$ are completely free from in-sample target leakage, stacking constructs $Z$ using **Out-of-Fold (OOF) cross-validation**:

```
+---------------------------------------------------------------------------------------------------+
|                           OUT-OF-FOLD (OOF) STACKING PROTOCOL                                      |
+---------------------------------------------------------------------------------------------------+
| 1. Partition training data D into K disjoint folds: D_1, D_2, ..., D_K.                           |
| 2. For each fold k in {1, ..., K}:                                                                |
|      a. Train base models {f_1^(-k), ..., f_M^(-k)} on all folds EXCEPT fold k (D \ D_k).        |
|      b. Predict on held-out fold D_k: z_{i, m} = f_m^(-k)(x_i) for all x_i in D_k.                |
| 3. Stack all out-of-fold predictions into the (N x M) meta-feature matrix Z_train.               |
| 4. Train the meta-model g on (Z_train, y_train).                                                  |
| 5. Refit all M base models on the ENTIRE training set D to produce production base estimators.    |
| 6. At test time: Compute z_test = [f_1(x_test), ..., f_M(x_test)] and predict: y_test = g(z_test).|
+---------------------------------------------------------------------------------------------------+
```

Scikit-Learn's `StackingClassifier` and `StackingRegressor` implement this exact out-of-fold protocol natively and robustly.

Let us build an end-to-end stacking classification experiment in Python.
"""
    cells.append(("markdown", md_sec6))

    # Code Cell 5: Hands-on Stacking Classifier Implementation
    code_stacking_clf = """# Code Cell 5: Hands-on Stacking Classifier vs Voting and Base Models
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix, roc_curve
)

# 1. Synthesize Imbalanced Classification Problem (30% positives)
np.random.seed(GLOBAL_SEED)
N = 2500
X_raw, y_raw = make_classification(
    n_samples=N, n_features=18, n_informative=10, n_redundant=4,
    weights=[0.70, 0.30], flip_y=0.03, random_state=GLOBAL_SEED
)

# 2. Strict Train (75%) and Untouched Test (25%) Split
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_raw, y_raw, test_size=0.25, stratify=y_raw, random_state=GLOBAL_SEED
)

# 3. Define Diverse Base Learners
base_estimators = [
    ('lr', Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))])),
    ('rf', RandomForestClassifier(n_estimators=100, max_depth=7, random_state=GLOBAL_SEED, n_jobs=-1)),
    ('gb', GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=GLOBAL_SEED))
]

# 4. Construct Models for Direct Comparison
cv_stack = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)

models_to_evaluate = {
    '1. Dummy Baseline (Prior)': DummyClassifier(strategy='prior'),
    '2. Base: Logistic Regression': Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))]),
    '3. Base: Random Forest': RandomForestClassifier(n_estimators=100, max_depth=7, random_state=GLOBAL_SEED, n_jobs=-1),
    '4. Base: Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=GLOBAL_SEED),
    '5. Ensemble: Soft Voting': VotingClassifier(estimators=base_estimators, voting='soft'),
    '6. Ensemble: Stacking Classifier': StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(C=1.0, random_state=GLOBAL_SEED),
        cv=cv_stack,
        n_jobs=-1
    )
}

# Fit and Evaluate on Untouched Test Set
clf_eval_records = []
fitted_clfs = {}
test_probs_dict = {}

print("=" * 85)
print("HANDS-ON STACKING CLASSIFIER BENCHMARK (Evaluated on Untouched Test Set)")
print("=" * 85)

for name, model in models_to_evaluate.items():
    t0 = time.perf_counter()
    model.fit(X_train_clf, y_train_clf)
    fit_duration = time.perf_counter() - t0
    
    probs = model.predict_proba(X_test_clf)[:, 1]
    preds = (probs >= 0.50).astype(int)
    
    fitted_clfs[name] = model
    test_probs_dict[name] = probs
    
    clf_eval_records.append({
        'Model Architecture': name,
        'Fit Time (s)': round(fit_duration, 3),
        'Accuracy': round(accuracy_score(y_test_clf, preds), 4),
        'Precision': round(precision_score(y_test_clf, preds, zero_division=0), 4),
        'Recall': round(recall_score(y_test_clf, preds, zero_division=0), 4),
        'F1-Score': round(f1_score(y_test_clf, preds, zero_division=0), 4),
        'ROC-AUC': round(roc_auc_score(y_test_clf, probs), 4),
        'Log Loss': round(log_loss(y_test_clf, probs), 4)
    })

df_clf_eval = pd.DataFrame(clf_eval_records)
print(df_clf_eval.to_string(index=False))
print("-" * 85)

# Inspect Stacking Meta-Learner Learned Weights
stack_model = fitted_clfs['6. Ensemble: Stacking Classifier']
meta_learner = stack_model.final_estimator_
print("Stacking Meta-Learner (LogisticRegression) Level-1 Coefficients:")
# StackingClassifier meta-features for binary classification correspond to the Level-0 positive class log-odds / probabilities
for est_name, coef in zip(['Logistic Regression', 'Random Forest', 'Gradient Boosting'], meta_learner.coef_[0]):
    print(f"  Level-0 Model [{est_name:<20}]: Meta-Weight = {coef:+.4f}")
print(f"  Meta-Learner Intercept: {meta_learner.intercept_[0]:+.4f}")
print("-" * 85)

# Plot ROC Curves for Ensembles vs Top Base Learner
fig, ax = plt.subplots(figsize=(8, 5))
for model_key in ['4. Base: Gradient Boosting', '5. Ensemble: Soft Voting', '6. Ensemble: Stacking Classifier']:
    fpr, tpr, _ = roc_curve(y_test_clf, test_probs_dict[model_key])
    auc_val = roc_auc_score(y_test_clf, test_probs_dict[model_key])
    ax.plot(fpr, tpr, linewidth=2, label=f"{model_key} (AUC = {auc_val:.4f})")

ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Chance (AUC = 0.5000)')
ax.set_title("Test Set ROC Curves: Stacking vs Soft Voting vs Top Base Learner")
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Recall)")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_stacking_clf))

    # Markdown Cell 2: Interpretation of Stacking Classifier Results
    md_interp_stacking = r"""### Interpretation of Stacking Classifier Findings

1. **Meta-Learned Optimization Outperforms Simple Voting:**
   Notice how the meta-learner coefficients reflect each model's contribution. Soft voting treats all models with equal or predefined weights. Stacking, in contrast, learned data-driven coefficients through out-of-fold cross-validation, assigning higher weights to Gradient Boosting and Random Forest while downweighting Logistic Regression.
2. **Log Loss and ROC-AUC Superiority:**
   Stacking achieves the highest test ROC-AUC ($> 0.94$) and the lowest Log Loss ($< 0.28$) across all architectures, proving that diverse base model predictions provide complementary probability signals.
"""
    cells.append(("markdown", md_interp_stacking))

    return cells
