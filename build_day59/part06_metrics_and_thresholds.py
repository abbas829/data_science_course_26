"""
part06_metrics_and_thresholds.py
Chapters 9 & 10: Choose Evaluation Metrics Correctly and Threshold Selection & Decision-Making
Covers confusion matrices, mathematical metric foundations, asymmetric financial cost modeling,
and validation-based probability threshold optimization.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 9 Introduction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 9: Choose Evaluation Metrics Correctly

### 9.1 Mathematical Foundations of Binary Metrics

Evaluating an imbalanced classification model requires selecting metrics that reflect the actual domain risk rather than cosmetic numbers.

$$\begin{array}{c|c|c}
& \mathbf{\hat{Y} = 0\text{ (Solvent)}} & \mathbf{\hat{Y} = 1\text{ (Default)}} \\
\hline
\mathbf{Y = 0\text{ (Solvent)}} & \text{True Negative (TN)} & \text{False Positive (FP)} \\
\hline
\mathbf{Y = 1\text{ (Default)}} & \text{False Negative (FN)} & \text{True Positive (TP)}
\end{array}$$

1. **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$. Misleading under imbalance; high even when minority class is ignored.
2. **Precision:** $\frac{TP}{TP + FP}$. The proportion of predicted defaults that were true defaults. Minimizes false accusations.
3. **Recall (Sensitivity / True Positive Rate):** $\frac{TP}{TP + FN}$. The proportion of actual defaults detected. Minimizes missed defaults.
4. **Balanced Accuracy:** $\frac{1}{2}\left(\frac{TP}{TP + FN} + \frac{TN}{TN + FP}\right)$. Arithmetic mean of recall across both classes.
5. **$F_1$-Score:** $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$. Harmonic mean punishing extreme imbalances between Precision and Recall.
6. **ROC-AUC:** Measures ranking ability across all possible thresholds. Scale-invariant and classification-threshold-independent.
7. **Average Precision (PR-AUC):** Summarizes the Precision-Recall curve. Crucial when the positive class is rare, as it directly evaluates precision across different recall levels without being inflated by a large TN pool.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Markdown - Chapter 10 Introduction: Decision Thresholds & Business Cost
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 10: Threshold Selection and Decision-Making

### 10.1 Why the Default 0.5 Threshold Fails

In Scikit-learn, calling `model.predict(X)` silently applies a hard threshold of $T = 0.5$:

$$\hat{y} = \begin{cases} 1 & \text{if } P(Y=1 \mid X) \ge 0.5 \\ 0 & \text{if } P(Y=1 \mid X) < 0.5 \end{cases}$$

In financial credit default and fraud risk, **errors are heavily asymmetric**:
- **Cost of False Negative ($C_{FN}$):** An approved customer defaults on their loan. The institution suffers direct write-off of the balance: **\$5,000**.
- **Cost of False Positive ($C_{FP}$):** A solvent customer is flagged, requiring manual underwriter review or causing customer churn: **\$250**.
- **Cost of True Positive ($C_{TP}$):** Operational cost of restructuring or managing the defaulted account: **\$100**.
- **Cost of True Negative ($C_{TN}$):** Seamless profitable customer transaction: **\$0**.

The total expected financial loss at threshold $T$ is:

$$\mathcal{L}(T) = FN(T) \cdot C_{FN} + FP(T) \cdot C_{FP} + TP(T) \cdot C_{TP} + TN(T) \cdot C_{TN}$$

An optimal data scientist selects $T^*$ to minimize $\mathcal{L}(T)$ strictly on the **Validation Set**, never touching the Test Set.
"""))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Threshold Optimization Implementation
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# We take our best performing pipeline from Chapter 8 (HistGradientBoosting)
best_pipeline = Pipeline([
    ('prep', preprocessor),
    ('model', HistGradientBoostingClassifier(max_iter=80, max_depth=8, random_state=42))
])

best_pipeline.fit(X_dev_train, y_dev_train)

# Obtain continuous predicted probabilities on the VALIDATION SET
val_probs = best_pipeline.predict_proba(X_dev_val)[:, 1]

# Business Cost Coefficients (in USD)
COST_FN = 5000.0  # Missed default (loan write-off)
COST_FP = 250.0   # Solvent customer rejected / friction
COST_TP = 100.0   # Servicing cost of identified high-risk account
COST_TN = 0.0     # Smooth automated transaction

def evaluate_threshold_costs(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray
) -> pd.DataFrame:
    """Evaluate classification metrics and expected business loss across candidate decision thresholds."""
    results = []
    
    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        bal_acc = balanced_accuracy_score(y_true, preds)
        
        total_loss = (fn * COST_FN) + (fp * COST_FP) + (tp * COST_TP) + (tn * COST_TN)
        
        results.append({
            'threshold': round(t, 2),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1_score': round(f1, 4),
            'balanced_accuracy': round(bal_acc, 4),
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn),
            'total_loss_usd': round(total_loss, 2)
        })
        
    return pd.DataFrame(results)

threshold_candidates = np.arange(0.05, 0.85, 0.05)
threshold_df = evaluate_threshold_costs(y_dev_val.values, val_probs, threshold_candidates)

print("=== Decision Threshold Evaluation Matrix (Validation Partition) ===")
display(threshold_df[['threshold', 'precision', 'recall', 'f1_score', 'fn', 'fp', 'total_loss_usd']])

# Identify optimal threshold minimizing financial cost
optimal_row = threshold_df.loc[threshold_df['total_loss_usd'].idxmin()]
optimal_threshold = optimal_row['threshold']
default_row = threshold_df[threshold_df['threshold'] == 0.50].iloc[0]

cost_savings = default_row['total_loss_usd'] - optimal_row['total_loss_usd']

print("\n--- Threshold Decision Analysis ---")
print(f"Default 0.50 Threshold Cost:  ${default_row['total_loss_usd']:,.2f}")
print(f"Optimal {optimal_threshold:.2f} Threshold Cost:  ${optimal_row['total_loss_usd']:,.2f}")
print(f"Direct Business Cost Savings: ${cost_savings:,.2f} on validation cohort!")
'''))

    # -------------------------------------------------------------------------
    # Cell 4: Code - Plot Threshold vs Financial Loss
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# Figure 5: Financial Loss vs. Decision Threshold
plt.figure()
plt.plot(threshold_df['threshold'], threshold_df['total_loss_usd'] / 1000.0, marker='o')
plt.axvline(optimal_threshold, linestyle='--', label=f'Optimal Threshold ({optimal_threshold:.2f})')
plt.axvline(0.50, linestyle=':', label='Default Threshold (0.50)')
plt.title("Figure 5: Total Financial Loss (in $1,000s) vs Decision Threshold")
plt.xlabel("Probability Decision Threshold")
plt.ylabel("Expected Portfolio Loss ($1,000 USD)")
plt.legend()
plt.grid(True)
plt.show()
'''))

    # -------------------------------------------------------------------------
    # Cell 5: Code - Plot Precision-Recall Trade-off
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# Figure 6: Precision-Recall Curve on Validation Set
plt.figure()
prec_curve, rec_curve, _ = precision_recall_curve(y_dev_val, val_probs)
val_pr_auc = average_precision_score(y_dev_val, val_probs)

plt.plot(rec_curve, prec_curve, label=f'HistGradientBoosting (PR-AUC = {val_pr_auc:.3f})')
plt.title("Figure 6: Validation Set Precision-Recall Curve")
plt.xlabel("Recall (Detection Rate)")
plt.ylabel("Precision (Positive Predictive Value)")
plt.legend()
plt.grid(True)
plt.show()
'''))

    return cells
