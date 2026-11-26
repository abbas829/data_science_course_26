"""
part06_voting_and_stacking.py
Section M for Week 10 Day 67:
- Voting and Averaging (VotingRegressor and VotingClassifier)
- Stacking and Meta-Learning (StackingClassifier and StackingRegressor)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION M MARKDOWN: Voting, Averaging, and Stacking
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section M — Voting, Averaging, and Stacking

### M.1 Combining Heterogeneous Estimators: Voting

While Bagging and Random Forests combine homogeneous base trees, **Voting Ensembles** combine fundamentally different model families (e.g. Logistic Regression, Support Vector Machines, Random Forests, and Gradient Boosting).

In `VotingClassifier`:
- **Hard Voting (`voting='hard'`)**: Aggregates predicted class labels by majority vote.
- **Soft Voting (`voting='soft'`)**: Averages predicted class probabilities:
  $$\hat{p}_{\text{ens}, k}(\mathbf{x}) = \sum_{m=1}^M w_m \hat{p}_{m,k}(\mathbf{x})$$
  Soft voting generally achieves superior performance because it accounts for prediction certainty. All base estimators must support `predict_proba`.

---

### M.2 Stacking (Stacked Generalization)

Introduced by David Wolpert (1992), **Stacking** trains a secondary machine learning model (the **meta-estimator**) to learn the optimal way to combine base model predictions:
1. **Level-0 Base Estimators**: A collection of diverse algorithms (e.g., Random Forest, GBDT, Ridge, KNN).
2. **Level-1 Meta-Estimator**: Typically a simple linear model (e.g., Logistic Regression or Ridge) that takes base model predictions as input features.

> [!CAUTION]
> **The Leakage Hazard in Stacking**:
> If the meta-model is trained on base model predictions generated on the **same training data** used to train those base models, the meta-model will overfit catastrophically—it will simply learn which base model memorized which training point.
> Scikit-learn's `StackingClassifier` avoids this by using **K-fold Out-of-Fold (OOF)** predictions: each base estimator generates predictions for fold $k$ using weights learned on the remaining $K-1$ folds.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: VotingClassifier and StackingClassifier Implementation
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section M Code: Benchmarking Individual Models vs. VotingClassifier vs. StackingClassifier
import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# Generate diverse classification dataset
X_s, y_s = make_classification(n_samples=2500, n_features=20, n_informative=12, random_state=42)
X_s_tr, X_s_te, y_s_tr, y_s_te = train_test_split(X_s, y_s, test_size=0.3, stratify=y_s, random_state=42)

# Define 3 diverse base estimators
base_estimators = [
    ('lr', LogisticRegression(max_iter=1000, random_state=42)),
    ('rf', RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42, n_jobs=-1)),
    ('gb', GradientBoostingClassifier(n_estimators=80, learning_rate=0.1, max_depth=3, random_state=42))
]

# 1. Evaluate individual base estimators
stack_bench = []
for name, model in base_estimators:
    model.fit(X_s_tr, y_s_tr)
    probs = model.predict_proba(X_s_te)[:, 1]
    stack_bench.append({
        "Model": f"Base Model: {name.upper()}",
        "Test Accuracy": round(accuracy_score(y_s_te, model.predict(X_s_te)), 4),
        "Test ROC-AUC": round(roc_auc_score(y_s_te, probs), 4)
    })

# 2. Voting Classifier (Soft Voting)
voting_clf = VotingClassifier(estimators=base_estimators, voting='soft')
voting_clf.fit(X_s_tr, y_s_tr)
probs_v = voting_clf.predict_proba(X_s_te)[:, 1]
stack_bench.append({
    "Model": "Ensemble: VotingClassifier (Soft)",
    "Test Accuracy": round(accuracy_score(y_s_te, voting_clf.predict(X_s_te)), 4),
    "Test ROC-AUC": round(roc_auc_score(y_s_te, probs_v), 4)
})

# 3. Stacking Classifier (Meta-Learner = LogisticRegression)
stacking_clf = StackingClassifier(
    estimators=base_estimators,
    final_estimator=LogisticRegression(),
    cv=5,
    n_jobs=-1
)
stacking_clf.fit(X_s_tr, y_s_tr)
probs_st = stacking_clf.predict_proba(X_s_te)[:, 1]
stack_bench.append({
    "Model": "Ensemble: StackingClassifier (5-Fold OOF)",
    "Test Accuracy": round(accuracy_score(y_s_te, stacking_clf.predict(X_s_te)), 4),
    "Test ROC-AUC": round(roc_auc_score(y_s_te, probs_st), 4)
})

print("=== COMBINING MODELS: Base vs. Voting vs. Stacking ===")
print(pd.DataFrame(stack_bench).to_string(index=False))
"""))

    return cells
