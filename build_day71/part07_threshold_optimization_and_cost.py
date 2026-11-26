"""part07_threshold_optimization_and_cost.py
Week 11 Day 71 - Part 07: Section 12-15 Threshold Optimization, Cost Functions & Uncertainty
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 12 & 13 Threshold Optimization and Cost
    md_sec12 = r"""# Section 12 — Classification Threshold Optimization

In standard binary classification, scikit-learn models default to a decision threshold of $\tau = 0.50$:

$$
\hat{y} = \begin{cases} 1, & \text{if } P(y = 1 \mid x) \ge 0.50 \\ 0, & \text{if } P(y = 1 \mid x) < 0.50 \end{cases}
$$

### Why $\tau = 0.50$ Fails in Real-World Machine Learning:
1. **Class Imbalance:** If only $2\%$ of transactions are fraudulent, the model's raw probabilities naturally cluster near $0.02$. At $\tau = 0.50$, the model will predict negative for almost every transaction, achieving $98\%$ accuracy while catching zero fraud (Recall $= 0.0$)!
2. **Asymmetrical Business Costs:**
   - In loan underwriting, a False Negative (default on a $\$200,000$ loan) is exponentially more expensive than a False Positive (rejecting a creditworthy applicant).
   - In spam filtering, a False Positive (moving a critical job offer to spam) is far more damaging than a False Negative (letting a spam email into the inbox).

---

# Section 13 — Cost-Sensitive Classification and Expected Cost Minimization

When business stakeholders can quantify operational costs, we formulate the **Expected Cost Objective Function**:

$$
\mathcal{C}(\tau) = C_{\text{FP}} \cdot \text{FP}(\tau) + C_{\text{FN}} \cdot \text{FN}(\tau)
$$

Where:
- $C_{\text{FP}}$ is the financial cost incurred for every False Positive.
- $C_{\text{FN}}$ is the financial cost incurred for every False Negative.
- $\text{FP}(\tau)$ and $\text{FN}(\tau)$ are the counts of false alarms and missed detections evaluated at decision threshold $\tau$.

The optimal decision threshold $\tau^*$ is the one that minimizes expected financial loss:

$$
\tau^* = \arg\min_{\tau \in (0, 1)} \mathcal{C}(\tau)
$$

---

# Section 14 — Threshold Selection Without Data Leakage

> [!CAUTION]
> **Threshold Selection Leakage:**
> Never sweep decision thresholds on the final test set! Tuning $\tau$ to maximize test set $F_1$ or minimize test cost is a direct form of test data leakage. The resulting score is over-optimistic and unrepresentative of production performance.

### The Leak-Free Threshold Protocol:
1. Train the classifier on the **Training partition**.
2. Generate continuous probability predictions $\hat{p}_{\text{val}}$ on the **Validation partition**.
3. Sweep candidate thresholds $\tau \in [0.05, 0.95]$ on validation probabilities to find $\tau^*$ that minimizes $\mathcal{C}(\tau)$ or maximizes $F_1$.
4. **Freeze $\tau^*$ and the model.**
5. Evaluate the frozen model and frozen $\tau^*$ **once** on the untouched Test set.

Let us implement this complete leak-free workflow in Python.
"""
    cells.append(("markdown", md_sec12))

    # Code Cell 8: Threshold Sweeping and Cost-Sensitive Optimization
    code_threshold_opt = """# Code Cell 8: Leak-Free Classification Threshold Optimization & Cost Minimization
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_auc_score, brier_score_loss
)

# 1. Synthesize Imbalanced Fraud Detection Dataset (12% fraud prevalence)
np.random.seed(GLOBAL_SEED)
N = 3000
X_raw, y_raw = make_classification(
    n_samples=N, n_features=16, n_informative=8, n_redundant=3,
    weights=[0.88, 0.12], random_state=GLOBAL_SEED
)

# 2. Strict Partitioning: Train (60%), Validation (20%), Untouched Test (20%)
X_tr, X_temp, y_tr, y_temp = train_test_split(X_raw, y_raw, test_size=0.40, stratify=y_raw, random_state=GLOBAL_SEED)
X_val, X_te, y_val, y_te = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=GLOBAL_SEED)

# 3. Fit Classifier on Training Partition
fraud_model = HistGradientBoostingClassifier(max_iter=120, max_depth=5, random_state=GLOBAL_SEED)
fraud_model.fit(X_tr, y_tr)

# 4. Predict Probabilities on Validation Partition (for threshold tuning)
probs_val = fraud_model.predict_proba(X_val)[:, 1]

# 5. Define Business Cost Matrix
# Missing a fraud transaction costs $500 (C_FN); a false fraud alert costs $25 (C_FP)
COST_FN = 500.0
COST_FP = 25.0

thresholds = np.linspace(0.05, 0.90, 86)
val_metrics = []

for t in thresholds:
    binary_preds = (probs_val >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, binary_preds).ravel()
    
    total_cost = (COST_FP * fp) + (COST_FN * fn)
    prec = precision_score(y_val, binary_preds, zero_division=0)
    rec = recall_score(y_val, binary_preds, zero_division=0)
    f1 = f1_score(y_val, binary_preds, zero_division=0)
    
    val_metrics.append({
        'Threshold': t,
        'Cost': total_cost,
        'Precision': prec,
        'Recall': rec,
        'F1': f1,
        'FP': fp,
        'FN': fn
    })

df_thresholds = pd.DataFrame(val_metrics)

# Optimal Thresholds under different business objectives (Selected on Validation Set)
t_min_cost_record = df_thresholds.loc[df_thresholds['Cost'].idxmin()]
t_opt_cost = t_min_cost_record['Threshold']

t_max_f1_record = df_thresholds.loc[df_thresholds['F1'].idxmax()]
t_opt_f1 = t_max_f1_record['Threshold']

# Default Threshold metrics (tau = 0.50)
t_default_record = df_thresholds.iloc[(df_thresholds['Threshold'] - 0.50).abs().argsort()[:1]].iloc[0]

print("=" * 85)
print("VALIDATION SET THRESHOLD OPTIMIZATION RESULTS")
print("=" * 85)
print(f"Cost Matrix: False Negative = ${COST_FN:.0f} | False Positive = ${COST_FP:.0f}")
print("-" * 85)
print(f"1. Default Threshold (tau = 0.50):    Val F1 = {t_default_record['F1']:.4f} | Recall = {t_default_record['Recall']*100:.1f}% | Expected Cost = ${t_default_record['Cost']:,.0f}")
print(f"2. F1-Maximizing Threshold (tau = {t_opt_f1:.2f}): Val F1 = {t_max_f1_record['F1']:.4f} | Recall = {t_max_f1_record['Recall']*100:.1f}% | Expected Cost = ${t_max_f1_record['Cost']:,.0f}")
print(f"3. Cost-Minimizing Threshold (tau = {t_opt_cost:.2f}):Val F1 = {t_min_cost_record['F1']:.4f} | Recall = {t_min_cost_record['Recall']*100:.1f}% | Expected Cost = ${t_min_cost_record['Cost']:,.0f}")
print("-" * 85)
print(f"Expected Financial Savings: ${t_default_record['Cost'] - t_min_cost_record['Cost']:,.0f} reduction in validation losses!")
print("=" * 85)

# 6. Apply Frozen Selected Thresholds to Untouched Final Test Set
probs_test = fraud_model.predict_proba(X_te)[:, 1]

def evaluate_test_threshold(tau, name):
    binary_preds = (probs_test >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, binary_preds).ravel()
    cost = (COST_FP * fp) + (COST_FN * fn)
    f1 = f1_score(y_te, binary_preds, zero_division=0)
    rec = recall_score(y_te, binary_preds, zero_division=0)
    prec = precision_score(y_te, binary_preds, zero_division=0)
    return {
        'Threshold Policy': name,
        'Threshold (tau)': round(tau, 2),
        'Test F1': round(f1, 4),
        'Test Recall': round(rec, 4),
        'Test Precision': round(prec, 4),
        'Missed Frauds (FN)': fn,
        'False Alarms (FP)': fp,
        'Test Expected Cost ($)': int(cost)
    }

test_report = [
    evaluate_test_threshold(0.50, "Default Baseline"),
    evaluate_test_threshold(t_opt_f1, "Optimal F1 Policy"),
    evaluate_test_threshold(t_opt_cost, "Cost-Minimizing Policy")
]

df_test_report = pd.DataFrame(test_report)
print("FINAL UNTOUCHED TEST SET REPORT (Frozen Models & Frozen Thresholds):")
print(df_test_report.to_string(index=False))
print("=" * 85)

# 7. Plot Threshold Optimization Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Subplot 1: Precision, Recall, and F1 vs Threshold
ax1.plot(df_thresholds['Threshold'], df_thresholds['Precision'], label='Precision', linewidth=2)
ax1.plot(df_thresholds['Threshold'], df_thresholds['Recall'], label='Recall', linewidth=2)
ax1.plot(df_thresholds['Threshold'], df_thresholds['F1'], label='F1-Score', linewidth=2)
ax1.axvline(t_opt_f1, color='green', linestyle='--', label=f'Max F1 (tau = {t_opt_f1:.2f})')
ax1.axvline(0.50, color='gray', linestyle=':', label='Default (tau = 0.50)')
ax1.set_title("1. Precision, Recall, and F1 vs Decision Threshold")
ax1.set_xlabel("Probability Decision Threshold (tau)")
ax1.set_ylabel("Metric Score")
ax1.grid(True, alpha=0.3)
ax1.legend()

# Subplot 2: Expected Financial Cost vs Threshold
ax2.plot(df_thresholds['Threshold'], df_thresholds['Cost'], color='red', linewidth=2, label='Expected Cost ($)')
ax2.axvline(t_opt_cost, color='blue', linestyle='--', label=f'Min Cost (tau = {t_opt_cost:.2f})')
ax2.axvline(0.50, color='gray', linestyle=':', label='Default (tau = 0.50)')
ax2.set_title("2. Expected Financial Loss vs Decision Threshold")
ax2.set_xlabel("Probability Decision Threshold (tau)")
ax2.set_ylabel("Total Operational Cost ($)")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_threshold_opt))

    # Markdown Cell 2: Section 15 Evaluating Model Uncertainty
    md_sec15 = r"""# Section 15 — Evaluating Model Uncertainty in Cross-Validation

A pervasive error in applied machine learning is treating cross-validation fold scores as independent and identically distributed (I.I.D.) random variables to construct standard Student's $t$ or Gaussian confidence intervals:

$$
\text{Naive (Invalid) CI} = \bar{M} \pm t_{\alpha/2, K-1} \cdot \frac{\sigma_{CV}}{\sqrt{K}}
$$

### Why Naive Cross-Validation Confidence Intervals Are Statistically Invalid:
1. **Fold Dependency:** Training sets across different cross-validation folds overlap substantially. In a 5-fold CV scheme, any two training sets share exactly $\frac{K-2}{K-1} = \frac{3}{4} = 75\%$ of their data!
2. **Underestimated Variance:** Because the training sets share $75\%$ of the same observations, the resulting validation errors are positively correlated. Treating them as independent underestimates true uncertainty, creating falsely narrow confidence intervals.
3. **Descriptive Standard Deviation:** In professional practice, report the descriptive sample standard deviation $\sigma_{CV} = \sqrt{\frac{1}{K-1} \sum (M_k - \bar{M})^2}$ to illustrate fold-to-fold sensitivity, rather than claiming a formal statistical confidence bound.
"""
    cells.append(("markdown", md_sec15))

    return cells
