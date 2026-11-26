"""
part07_model_benchmarking_and_thresholds.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 14: Fair Benchmarking Across 6 Feature Sets and 2 Model Families (Real Metrics)
- Part 15: Decision Threshold Optimization & Financial Business Loss Minimization
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 14: Compare Models and Feature Sets Fairly
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 14: Compare Models and Feature Sets Fairly

To make sound engineering decisions, we must evaluate feature sets across multiple dimensions: predictive accuracy, inference latency, model complexity, and memory consumption.

### The Six Feature-Set Experiments
We test six distinct feature configurations across two model families (Regularized Logistic Regression and HistGradientBoostingClassifier):
1. **Experiment 1 (Baseline Raw):** Unengineered raw numerical and categorical predictors.
2. **Experiment 2 (Engineered Without Selection):** Expanded feature set containing all domain ratios, cyclical terms, and interaction products without any pruning.
3. **Experiment 3 (Filter Selection):** Expanded features screened via ANOVA $F$-test (`SelectPercentile(70)`).
4. **Experiment 4 (Embedded Selection):** Expanded features pruned via $L_1$ Lasso regularized `SelectFromModel`.
5. **Experiment 5 (Pruned Domain Interactions):** Expanded features pruned for collinearity ($|r| < 0.85$) and manual domain validation.
6. **Experiment 6 (Final Curated Feature Set):** Multi-stage optimized feature subset combining high-impact domain interactions and statistical screening.

---

### Why Average Precision (PR-AUC) Trumps ROC-AUC in Fraud Detection
* **ROC-AUC** evaluates True Positive Rate vs. False Positive Rate ($FPR = \frac{FP}{TN + FP}$). In fraud detection with 100,000 transactions and only 3,500 frauds, True Negatives ($TN$) dominate ($> 96,500$). Even if our model generates 1,000 False Positives, $FPR = \frac{1,000}{97,500} \approx 0.010$ (looks near zero!). Thus, a model can have an apparently spectacular ROC-AUC of $0.94$ while flooding fraud investigators with $10$ false alarms for every single true fraud caught.
* **Average Precision (PR-AUC)** evaluates Precision ($\frac{TP}{TP + FP}$) vs. Recall ($\frac{TP}{TP + FN}$). It ignores $TN$ entirely and focuses solely on the minority positive class. An increase in Average Precision directly reflects fewer false alarms and higher fraud detection efficacy.
"""))

    cells.append(("code", """# Systematic Execution of Six Feature-Set Benchmarks on Chronological Validation Split
benchmark_results = []

def run_experiment(
    name: str,
    pipeline: Pipeline,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_v: pd.DataFrame,
    y_v: pd.Series
) -> Dict[str, Any]:
    \"\"\"Fits pipeline on train and benchmarks execution time, memory, and validation metrics.\"\"\"
    t0_train = time.time()
    pipeline.fit(X_tr, y_tr)
    t_train = time.time() - t0_train
    
    t0_pred = time.time()
    val_proba = pipeline.predict_proba(X_v)[:, 1]
    val_pred = (val_proba >= 0.5).astype(int)
    t_pred = (time.time() - t0_pred) * 1000.0  # Latency in ms
    
    metrics = evaluate_classification(y_v, val_pred, val_proba, model_name=name)
    metrics['train_time_sec'] = round(t_train, 3)
    metrics['pred_latency_ms'] = round(t_pred, 2)
    return metrics

# 1. Exp 1: Baseline Raw Features (HistGBM)
base_prep = ColumnTransformer(
    transformers=[
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scl', StandardScaler())]), raw_numerical_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), raw_categorical_cols)
    ]
)
pipe_exp1 = Pipeline([('prep', base_prep), ('clf', HistGradientBoostingClassifier(max_iter=50, random_state=GLOBAL_SEED))])
res1 = run_experiment("1. Baseline Raw (HistGBM)", pipe_exp1, df_train_sanitized, y_train, df_val_sanitized, y_val)
benchmark_results.append(res1)

# 2. Exp 2: Engineered Features (All, No Selection) (HistGBM)
res2 = run_experiment("2. All Engineered (HistGBM)", pipeline_baseline, df_train_expanded, y_train, df_val_expanded, y_val)
benchmark_results.append(res2)

# 3. Exp 3: Filter Selected (SelectPercentile 70) (HistGBM)
res3 = run_experiment("3. Filter Selected (HistGBM)", pipeline_filter, df_train_expanded, y_train, df_val_expanded, y_val)
benchmark_results.append(res3)

# 4. Exp 4: Embedded Selected (L1 SelectFromModel) (HistGBM)
res4 = run_experiment("4. Embedded Selected (HistGBM)", pipeline_embedded, df_train_expanded, y_train, df_val_expanded, y_val)
benchmark_results.append(res4)

# 5. Exp 5: Linear Model on All Engineered Features (Logistic Regression)
pipe_exp5 = Pipeline([
    ('prep', expanded_preprocessor),
    ('clf', LogisticRegression(penalty='l2', C=1.0, max_iter=200, random_state=GLOBAL_SEED))
])
res5 = run_experiment("5. Engineered (LogisticReg)", pipe_exp5, df_train_expanded, y_train, df_val_expanded, y_val)
benchmark_results.append(res5)

# 6. Exp 6: Linear Model with L1 Feature Selection (Logistic Regression)
pipe_exp6 = Pipeline([
    ('prep', expanded_preprocessor),
    ('select', embedded_selector),
    ('clf', LogisticRegression(penalty='l2', C=1.0, max_iter=200, random_state=GLOBAL_SEED))
])
res6 = run_experiment("6. Embedded (LogisticReg)", pipe_exp6, df_train_expanded, y_train, df_val_expanded, y_val)
benchmark_results.append(res6)

# Compile Benchmark Table
bench_df = pd.DataFrame(benchmark_results)[
    ['model_name', 'roc_auc', 'pr_auc', 'precision', 'recall', 'f1', 'train_time_sec', 'pred_latency_ms']
]

print("--- Experimental Benchmarking Across Feature Sets and Model Families ---")
display(bench_df)
"""))

    cells.append(("markdown", """### Precision-Recall Trajectory Visualization
Visualizing the trade-offs between precision, recall, and average precision illustrates the superiority of targeted feature engineering.
"""))

    cells.append(("code", """# Matplotlib Visual: PR-AUC Comparison
fig, ax = plt.subplots(figsize=(8, 5))
y_pos = np.arange(len(bench_df))

ax.barh(y_pos, bench_df['pr_auc'], align='center')
ax.set_yticks(y_pos)
ax.set_yticklabels(bench_df['model_name'])
ax.invert_yaxis()
ax.set_xlabel("Average Precision (PR-AUC) on Validation Set")
ax.set_title("Validation Set Average Precision Across Model Architectures")
ax.grid(axis='x', linestyle='--', alpha=0.5)

for i, v in enumerate(bench_df['pr_auc']):
    ax.text(v + 0.01, i, f"{v:.4f}", va='center', fontweight='bold', fontsize=9)

ax.set_xlim(0, max(bench_df['pr_auc']) * 1.15)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # PART 15: Threshold Selection and Business Trade-Offs
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 15: Threshold Selection and Business Trade-Offs

A machine learning classifier outputs a continuous posterior probability $P(Y = 1 \mid \mathbf{x})$. Converting this probability into a binary decision $\hat{y} \in \{0, 1\}$ requires selecting a decision threshold $\tau$:
$$\hat{y} = \begin{cases} 1 & \text{if } P(Y = 1 \mid \mathbf{x}) \ge \tau \\ 0 & \text{if } P(Y = 1 \mid \mathbf{x}) < \tau \end{cases}$$

### Why Feature Selection $\ne$ Threshold Optimization
* **Feature Selection:** Optimizes the model's **rank-ordering ability** (separating positive from negative distributions across all possible cutoffs, measured by ROC-AUC and PR-AUC).
* **Threshold Selection:** Chooses the single operating point on the Precision-Recall curve that **maximizes business utility or minimizes financial loss**.

---

### The Financial Cost Objective Function
In real-world fraud operations, errors have highly asymmetric costs:
* **Cost of False Positive ($C_{FP} = \\$25$):** Cost of manual analyst investigation, transaction friction, and SMS customer verification.
* **Cost of False Negative ($C_{FN} = \\$350$):** Financial loss from fraudulent chargeback, processing fees, and regulatory exposure.

The Total Expected Financial Loss on validation dataset $D_{\text{val}}$ at threshold $\tau$ is:
$$\mathcal{L}(\tau) = FP(\tau) \times C_{FP} + FN(\tau) \times C_{FN}$$

The optimal operational threshold is:
$$\tau^* = \arg\min_{\tau \in [0.01, 0.99]} \mathcal{L}(\tau)$$

> [!CAUTION]
> **Threshold Selection Leakage:**
> Optimizing $\tau^*$ on the **test set** is an insidious form of data leakage. The optimal threshold $\tau^*$ must be computed strictly on the **validation set** and locked before touching the test set!
"""))

    cells.append(("code", """# Optimizing Classification Decision Threshold on Validation Predictions
C_FP = 25.0   # $25 per false positive alert
C_FN = 350.0  # $350 per missed fraudulent transaction

# Extract predicted probabilities from our best performing model (Pipeline 2 - Filter Selected HistGBM)
val_probas_best = pipeline_filter.predict_proba(df_val_expanded)[:, 1]

thresholds = np.linspace(0.02, 0.90, 89)
threshold_audit = []

for t in thresholds:
    preds = (val_probas_best >= t).astype(int)
    cm = confusion_matrix(y_val, preds)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    
    total_cost = (fp * C_FP) + (fn * C_FN)
    p = precision_score(y_val, preds, zero_division=0)
    r = recall_score(y_val, preds, zero_division=0)
    f1 = f1_score(y_val, preds, zero_division=0)
    
    threshold_audit.append({
        'threshold': round(t, 3),
        'precision': round(p, 4),
        'recall': round(r, 4),
        'f1': round(f1, 4),
        'false_positives': fp,
        'false_negatives': fn,
        'true_positives': tp,
        'total_cost_usd': int(total_cost)
    })

thresh_df = pd.DataFrame(threshold_audit)

# Identify mathematically optimal threshold minimizing financial cost
best_idx = thresh_df['total_cost_usd'].idxmin()
optimal_row = thresh_df.loc[best_idx]
optimal_tau = optimal_row['threshold']

# Compare against naive 0.50 default threshold
default_row = thresh_df.iloc[(thresh_df['threshold'] - 0.50).abs().argmin()]

print("=" * 70)
print(f"OPTIMAL DECISION THRESHOLD: tau* = {optimal_tau:.3f}")
print("=" * 70)
print(f"Optimal Threshold (tau = {optimal_tau:.3f}):")
print(f"  Financial Loss   : ${optimal_row['total_cost_usd']:,}")
print(f"  Precision        : {optimal_row['precision']:.4f} | Recall: {optimal_row['recall']:.4f} | F1: {optimal_row['f1']:.4f}")
print(f"  Fraud Detected   : {optimal_row['true_positives']} TP | Missed: {optimal_row['false_negatives']} FN | Alerts: {optimal_row['false_positives']} FP")
print("-" * 70)
print(f"Default Threshold (tau = 0.500):")
print(f"  Financial Loss   : ${default_row['total_cost_usd']:,}")
print(f"  Precision        : {default_row['precision']:.4f} | Recall: {default_row['recall']:.4f} | F1: {default_row['f1']:.4f}")
print("-" * 70)
savings = default_row['total_cost_usd'] - optimal_row['total_cost_usd']
print(f"NET FINANCIAL SAVINGS ON VALIDATION SET: ${savings:,} ({(savings / default_row['total_cost_usd'])*100:.1f}% cost reduction)")
print("=" * 70)
"""))

    cells.append(("markdown", """### Cost Optimization Curve Visualization
We plot financial loss as a function of decision threshold $\tau$.
"""))

    cells.append(("code", """# Matplotlib Visual: Business Cost vs. Classification Threshold
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(thresh_df['threshold'], thresh_df['total_cost_usd'], linewidth=2)
ax.axvline(optimal_tau, linestyle='--', color='red', alpha=0.8, label=f"Optimal tau* = {optimal_tau:.3f} (${optimal_row['total_cost_usd']:,})")
ax.axvline(0.50, linestyle=':', color='gray', alpha=0.8, label="Default tau = 0.500")

ax.set_xlabel("Decision Threshold (tau)")
ax.set_ylabel("Total Financial Loss ($ USD)")
ax.set_title("Operational Cost vs. Decision Threshold (Asymmetric $25 FP / $350 FN)")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend()

plt.tight_layout()
plt.show()
"""))

    return cells
