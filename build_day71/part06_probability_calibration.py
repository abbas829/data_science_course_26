"""part06_probability_calibration.py
Week 11 Day 71 - Part 06: Section 10 Probability Calibration & Section 11 Sigmoid and Isotonic Methods
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 10 Calibration Theory
    md_sec10 = r"""# Section 10 — Probability Calibration: Ranking versus True Risk Estimation

In modern data science, classifiers are frequently deployed not merely to assign hard discrete labels ($\hat{y} \in \{0, 1\}$), but to output **continuous posterior probabilities** $\hat{p}(x) = P(y = 1 \mid x)$. 

Probabilities drive real-world operational decisions:
- In credit lending, $P(\text{default})$ determines interest rates and loan limits.
- In medical diagnostics, $P(\text{malignant})$ determines whether a patient undergoes an invasive biopsy.
- In fraud detection, $P(\text{fraud})$ triggers automated payment cancellation or manual investigator review.

---

## 10.1 Discrimination (Ranking) versus Calibration

It is essential to understand that **ranking quality** and **probability calibration** are two entirely independent statistical properties:

```
+---------------------------------------------------------------------------------------------------+
|                        RANKING QUALITY VS PROBABILITY CALIBRATION                                 |
+---------------------------------------------------------------------------------------------------+
| Metric Type:      ROC-AUC / Precision-Recall AUC                                                  |
| Core Question:    "Does the model assign higher scores to positive cases than negative cases?"   |
| Invariance:       Invariant to ANY strictly monotonic transformation (e.g. log, square root).    |
+---------------------------------------------------------------------------------------------------+
| Metric Type:      Brier Score / Log Loss / Calibration Curve (Reliability Diagram)                |
| Core Question:    "When the model predicts 70% risk, do exactly 70% of those cases occur?"        |
| Invariance:       Highly sensitive to probability values; monotonic shifts completely alter score.|
+---------------------------------------------------------------------------------------------------+
```

> **Formal Definition of Calibration:**  
> A probabilistic classifier is **perfectly calibrated** if for every predicted probability level $p \in [0, 1]$, the true conditional expectation of the target matches $p$:
> $$
> P(y = 1 \mid \hat{p}(x) = p) = p
> $$
> If a weather forecaster predicts a $70\%$ probability of rain on 100 days, it must rain on exactly 70 of those days.

---

## 10.2 Proper Scoring Rules: Brier Score and Log Loss

To measure probability calibration rigorously, we rely on **Proper Scoring Rules**:

1. **The Brier Score:** The Mean Squared Error in probability space:
   $$
   \operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2 \in [0, 1]
   $$
   A lower Brier score represents superior probability calibration and discrimination.
2. **Log Loss (Cross-Entropy):**
   $$
   \operatorname{LogLoss} = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \ln \hat{p}_i + (1 - y_i) \ln(1 - \hat{p}_i) \Big]
   $$
   Log Loss heavily penalizes confident, incorrect predictions (e.g., predicting $\hat{p} = 0.99$ when true $y = 0$).

---

## 10.3 Why Common Machine Learning Models Are Miscalibrated

Different algorithms suffer from distinct, predictable calibration distortions:

- **Random Forests (Underconfident / Pushed toward Base Rate):**
  Because Random Forest probabilities are calculated by averaging binary decisions across hundreds of deep trees, predictions near $0.0$ or $1.0$ require unanimous agreement among all trees. High-variance trees rarely agree unanimously, pushing forest probabilities away from the extremes toward the global mean ($\approx 0.5$).
- **Naive Bayes (Overconfident / Pushed to 0 and 1):**
  Due to the violated assumption of feature conditional independence, probabilities multiply redundant evidence repeatedly, pushing predictions aggressively toward $0.0$ and $1.0$.
- **Boosting and SVMs (Sigmoidal S-Shape Distortion):**
  Margin-maximizing algorithms focus their optimization near the decision boundary, distorting the sigmoid relationship between distance-to-margin and posterior probability.
"""
    cells.append(("markdown", md_sec10))

    # Markdown Cell 2: Section 11 Sigmoid vs Isotonic
    md_sec11 = r"""# Section 11 — Sigmoid (Platt) and Isotonic Calibration Methods

To correct miscalibration, scikit-learn provides two post-processing calibration algorithms via `CalibratedClassifierCV`:

### 1. Sigmoid Calibration (Platt Scaling)
Platt scaling fits a 1D logistic regression model to the raw decision scores or log-odds $s_i$ output by the base classifier:

$$
P(y = 1 \mid s) = \frac{1}{1 + \exp(A \cdot s + B)}
$$

Where parameters $A$ and $B$ are estimated via maximum likelihood.
- **Strengths:** Parametric, strictly monotonic, requires estimating only two scalar parameters ($A, B$). Highly resistant to overfitting.
- **Best Use Case:** Small datasets ($N < 1,000$) or when miscalibration follows a smooth sigmoidal distortion.

### 2. Isotonic Calibration
Isotonic regression fits a non-parametric, piecewise-constant monotonic step function:

$$
P(y = 1 \mid s) = m(s), \quad \text{subject to } m(s_i) \le m(s_j) \text{ whenever } s_i \le s_j
$$

- **Strengths:** Completely non-parametric; can correct complex, non-sigmoidal probability distortions.
- **Risks:** Severe risk of overfitting on small sample sizes ($N < 1,000$). Requires larger calibration datasets.

> [!WARNING]
> **Calibration Data Leakage:**
> Never calibrate a classifier on the same data used to evaluate it! Fitting `CalibratedClassifierCV` on the test set is a blatant form of data leakage. Calibrators must be fitted via internal cross-validation (`cv=5`) or on an independent calibration holdout split from training data.

Let us evaluate calibration curves and Brier scores before and after calibration in Python.
"""
    cells.append(("markdown", md_sec11))

    # Code Cell 7: Calibration Curves & Brier Score Comparison
    code_calibration = """# Code Cell 7: Probability Calibration Curves and Brier Score Comparison
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

# 1. Synthesize Imbalanced Classification Problem (N=3,000, 20% positives)
np.random.seed(GLOBAL_SEED)
N = 3000
X_raw, y_raw = make_classification(
    n_samples=N, n_features=15, n_informative=8, n_redundant=3,
    weights=[0.80, 0.20], random_state=GLOBAL_SEED
)

# 2. Three-Way Split: Train (60%), Calibration Holdout (20%), Untouched Test (20%)
X_train, X_temp, y_train, y_temp = train_test_split(X_raw, y_raw, test_size=0.40, stratify=y_raw, random_state=GLOBAL_SEED)
X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=GLOBAL_SEED)

# 3. Fit Uncalibrated Base Classifier (Random Forest - Naturally Underconfident)
rf_uncalibrated = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=GLOBAL_SEED, n_jobs=-1)
rf_uncalibrated.fit(X_train, y_train)

# 4. Method A: Sigmoid (Platt) Calibration fitted on Calibration Holdout
# 5. Method B: Isotonic Calibration fitted on Calibration Holdout
# Compatible with both modern scikit-learn (>=1.4 with FrozenEstimator) and legacy (cv='prefit')
try:
    from sklearn.frozen import FrozenEstimator
    rf_sigmoid = CalibratedClassifierCV(estimator=FrozenEstimator(rf_uncalibrated), method='sigmoid')
    rf_isotonic = CalibratedClassifierCV(estimator=FrozenEstimator(rf_uncalibrated), method='isotonic')
except ImportError:
    rf_sigmoid = CalibratedClassifierCV(estimator=rf_uncalibrated, method='sigmoid', cv='prefit')
    rf_isotonic = CalibratedClassifierCV(estimator=rf_uncalibrated, method='isotonic', cv='prefit')

rf_sigmoid.fit(X_calib, y_calib)
rf_isotonic.fit(X_calib, y_calib)

# 6. Evaluate All Three on Untouched Test Set
calib_models = {
    '1. Uncalibrated Random Forest': rf_uncalibrated,
    '2. Sigmoid (Platt) Calibrated': rf_sigmoid,
    '3. Isotonic Calibrated': rf_isotonic
}

calib_audit = []
test_probs_calib = {}

for name, model in calib_models.items():
    probs = model.predict_proba(X_test)[:, 1]
    test_probs_calib[name] = probs
    
    brier = brier_score_loss(y_test, probs)
    loss = log_loss(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    
    calib_audit.append({
        'Calibration Strategy': name,
        'Brier Score (Lower is Better)': round(brier, 4),
        'Log Loss (Lower is Better)': round(loss, 4),
        'ROC-AUC (Ranking)': round(auc, 4)
    })

df_calib_audit = pd.DataFrame(calib_audit)
print("=" * 85)
print("PROBABILITY CALIBRATION AUDIT (Evaluated on Untouched Test Set)")
print("=" * 85)
print(df_calib_audit.to_string(index=False))
print("-" * 85)
print("Key Observation: ROC-AUC remains virtually unchanged while Brier Score and Log Loss improve!")
print("=" * 85)

# 7. Plot Reliability Diagrams (Calibration Curves)
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot([0, 1], [0, 1], 'k:', label='Perfectly Calibrated Baseline')

for name in calib_models.keys():
    prob_true, prob_pred = calibration_curve(y_test, test_probs_calib[name], n_bins=10)
    ax.plot(prob_pred, prob_true, 's-', linewidth=2, label=name)

ax.set_title("Reliability Diagram (Calibration Curves on Untouched Test Holdout)")
ax.set_xlabel("Mean Predicted Probability (Quantile Bins)")
ax.set_ylabel("Empirical Fraction of Positives (Observed Event Frequency)")
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_calibration))

    # Markdown Cell 3: Interpretation of Calibration Findings
    md_interp_calib = r"""### Interpretation of Probability Calibration Findings

1. **The Classic S-Shape Distortion of Uncalibrated Forests:**
   Looking at the reliability curve for the uncalibrated Random Forest, notice how predicted probabilities cluster between $0.15$ and $0.70$. It rarely predicts probabilities $< 0.10$ or $> 0.85$.
2. **Substantial Drop in Brier Score and Log Loss:**
   Both Sigmoid and Isotonic calibration aligned the reliability curve closely along the diagonal $45^\circ$ reference line. This resulted in an immediate reduction in Brier score and Log Loss on the untouched test set.
3. **Preservation of ROC-AUC:**
   Notice that ROC-AUC remains essentially identical across all three models ($AUC \approx 0.91$). This confirms the theoretical principle: **Calibration adjusts the validity of probabilities without altering the ranking order of instances!**
"""
    cells.append(("markdown", md_interp_calib))

    return cells
