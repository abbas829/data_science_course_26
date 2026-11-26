"""
part09_classification_in_depth.py
Section 15 for Week 10 Day 68:
- Classification Gradient Boosting in Depth
- Reproducible Imbalanced Dataset (N >= 2,500, 80:20 Ratio)
- Model Comparison: Dummy vs. Logistic vs. Decision Tree vs. Random Forest vs. GBC vs. HistGBC
- Metric Suite: Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss, Brier Score
- Log-Odds Gradients and Newton-Raphson Terminal Node Updates
- Decision Thresholds and Probability Calibration
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 15: CLASSIFICATION GRADIENT BOOSTING IN DEPTH
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 15 — Classification Gradient Boosting in Depth

### 15.1 Mathematical Engine: Log-Odds Boosting and Terminal Node Updates

In binary classification with labels $y_i \in \{0, 1\}$, attempting to fit decision trees directly to discrete 0/1 residuals ($y_i - \hat{y}_i$) is fundamentally flawed because probabilities must remain bounded within $[0, 1]$, whereas additive models produce unbounded sums.

To resolve this, Gradient Boosting constructs an additive model in **Log-Odds (Logit) Space**:

$$F(x) = \ln\left(\frac{p(x)}{1 - p(x)}\right) = F_0 + \sum_{m=1}^M \eta h_m(x) \in (-\infty, +\infty)$$

Probabilities are recovered via the standard **sigmoid link**:

$$p(x) = P(Y=1 \mid X=x) = \sigma(F(x)) = \frac{1}{1 + e^{-F(x)}}$$

#### The Negative Gradient (Continuous Pseudo-Residual)
As derived in Section 4, the negative gradient of binary cross-entropy with respect to $F(x)$ is:

$$r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{m-1}} = y_i - p_{m-1}(x_i) \in (-1, 1)$$

Even though the labels are discrete $\{0, 1\}$, every weak learner $h_m(x)$ is a **regression tree** fitted to continuous pseudo-residuals $r_{im}$.

#### Terminal Leaf Node Optimization ($\gamma_{jm}$)
When a regression tree partitions the data into terminal leaf regions $R_{jm}$, standard CART assigns the leaf prediction as the simple mean of the residuals: $\frac{1}{|R_{jm}|}\sum r_{im}$. 

However, in log-odds space, empirical loss minimization requires solving:

$$\gamma_{jm} = \arg\min_\gamma \sum_{x_i \in R_{jm}} L\left(y_i, F_{m-1}(x_i) + \gamma\right)$$

Because this equation has no closed-form solution, Jerome Friedman applied a single-step **second-order Newton-Raphson approximation**:

$$\gamma_{jm} \approx \frac{\sum_{x_i \in R_{jm}} \text{Negative Gradient}}{\sum_{x_i \in R_{jm}} \text{Hessian (Second Derivative)}} = \frac{\sum_{x_i \in R_{jm}} (y_i - p_i)}{\sum_{x_i \in R_{jm}} p_i(1 - p_i)}$$

Where:
- The numerator is the sum of the pseudo-residuals in leaf $j$.
- The denominator is the sum of the Bernoulli variances $p_i(1 - p_i)$ in leaf $j$.

---

### 15.2 Controlled Benchmark on Imbalanced Tabular Data ($N = 3,000$)

We generate a realistic, moderately imbalanced dataset (80% Class 0, 20% Class 1) with 3,000 samples and 12 features. We benchmark six distinct classification architectures using stratified splitting.
"""))

    # Code Cell: Classification benchmark
    cells.append(("code", r"""import numpy as np
import pandas as pd
import time
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix, brier_score_loss
)

# Step 1: Synthesize imbalanced classification data (80% Class 0, 20% Class 1)
X_cls_raw, y_cls_raw = make_classification(
    n_samples=3000,
    n_features=12,
    n_informative=8,
    n_redundant=2,
    n_repeated=0,
    weights=[0.80, 0.20],  # 80:20 Class Imbalance
    flip_y=0.02,           # 2% label noise
    class_sep=0.85,        # Moderate separation
    random_state=42
)

# Step 2: Stratified 80/20 train/test partition
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X_cls_raw, y_cls_raw, test_size=0.20, stratify=y_cls_raw, random_state=42
)

print(f"Classification Dataset: {X_cls_raw.shape[0]} samples, {X_cls_raw.shape[1]} features.")
print(f"Class Distribution: Class 0 = {(y_cls_raw == 0).sum()} ({(y_cls_raw == 0).mean()*100:.1f}%), Class 1 = {(y_cls_raw == 1).sum()} ({(y_cls_raw == 1).mean()*100:.1f}%)")

# Step 3: Define 6 classification models
clf_models = {
    "1. Dummy (Most Frequent)": DummyClassifier(strategy="most_frequent"),
    "2. Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "3. Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "4. Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),
    "5. Gradient Boosting (GBC)": GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42),
    "6. HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_depth=4, random_state=42)
}

# Step 4: Train and evaluate all candidates
clf_results = []

for name, clf in clf_models.items():
    t_start = time.perf_counter()
    clf.fit(X_tr_c, y_tr_c)
    fit_time = time.perf_counter() - t_start
    
    y_pred = clf.predict(X_te_c)
    y_prob = clf.predict_proba(X_te_c)[:, 1]
    
    acc = accuracy_score(y_te_c, y_pred)
    prec = precision_score(y_te_c, y_pred, zero_division=0)
    rec = recall_score(y_te_c, y_pred, zero_division=0)
    f1 = f1_score(y_te_c, y_pred, zero_division=0)
    roc = roc_auc_score(y_te_c, y_prob)
    ll = log_loss(y_te_c, y_prob)
    brier = brier_score_loss(y_te_c, y_prob)
    
    clf_results.append({
        "Model": name,
        "Fit Time (s)": round(fit_time, 3),
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(roc, 4),
        "Log Loss": round(ll, 4),
        "Brier Score": round(brier, 4)
    })

df_clf_results = pd.DataFrame(clf_results)
print("=" * 95)
print("CLASSIFICATION BENCHMARK ON MODERATELY IMBALANCED DATA (80:20)")
print("=" * 95)
display(df_clf_results)
"""))

    # 15.3: Decision Threshold Tuning & Calibration
    cells.append(("markdown", r"""### 15.3 Decision Threshold Tuning and Probability Calibration

#### The Peril of the Default 0.5 Threshold
By default, `estimator.predict()` classifies an observation as positive if and only if $P(Y=1 \mid X) \ge 0.5$. On imbalanced datasets, this default threshold often yields unacceptable recall on the minority class.

By systematically shifting the decision threshold $\tau \in [0.1, 0.9]$, an engineer can navigate the precision-recall trade-off to match business economics.
"""))

    # Code Cell: Threshold Analysis
    cells.append(("code", r"""import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

# Obtain predicted probabilities from GradientBoostingClassifier
gbc_best = clf_models["5. Gradient Boosting (GBC)"]
y_probs_gbc = gbc_best.predict_proba(X_te_c)[:, 1]

# Compute precision-recall curve across all thresholds
precisions, recalls, thresholds = precision_recall_curve(y_te_c, y_probs_gbc)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(thresholds, precisions[:-1], label="Precision (Positive Predictive Value)")
ax.plot(thresholds, recalls[:-1], label="Recall (Sensitivity / True Positive Rate)")
ax.axvline(0.5, color="red", linestyle="--", label="Default Threshold (0.50)")
ax.set_title("Gradient Boosting: Precision and Recall vs. Decision Threshold")
ax.set_xlabel("Decision Threshold (tau)")
ax.set_ylabel("Metric Score")
ax.grid(True)
ax.legend()
plt.tight_layout()
plt.show()

# Table showing metric trade-offs at varying thresholds
threshold_grid = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
threshold_records = []

for tau in threshold_grid:
    y_pred_tau = (y_probs_gbc >= tau).astype(int)
    cm = confusion_matrix(y_te_c, y_pred_tau)
    tn, fp, fn, tp = cm.ravel()
    threshold_records.append({
        "Threshold (tau)": tau,
        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,
        "Precision": round(precision_score(y_te_c, y_pred_tau, zero_division=0), 4),
        "Recall": round(recall_score(y_te_c, y_pred_tau, zero_division=0), 4),
        "F1-Score": round(f1_score(y_te_c, y_pred_tau, zero_division=0), 4)
    })

print("=" * 80)
print("DECISION THRESHOLD SENSITIVITY GRID")
print("=" * 80)
display(pd.DataFrame(threshold_records))
"""))

    # Practice task
    cells.append(("markdown", r"""### 15.4 Practice Task 15.1

1. In fraud detection, why might a business choose a decision threshold of $\tau = 0.20$ rather than the default $\tau = 0.50$?
2. What happens to Precision and Recall as $\tau \to 1.0$?
3. Why is Brier Score ($E[(y - \hat{p})^2]$) a valuable metric alongside ROC-AUC for credit risk scoring?
"""))

    return cells
