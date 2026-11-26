"""
part05_classification_fundamentals.py
Chapter 8: Classification Fundamentals
"""

def get_cells():
    cells = []
    
    # Chapter 8 Markdown: Theory of Classification & Logistic Regression
    cells.append(("markdown", r"""# Chapter 8: Classification Fundamentals

## 1. Concept and Definition
**Classification** is the supervised learning task where the target variable $y$ is discrete and categorical rather than continuous. In binary classification:
$$y_i \in \{0, 1\}$$
where $y = 1$ denotes the positive class (e.g., churned, fraudulent, diseased) and $y = 0$ denotes the negative class (retained, legitimate, healthy).

## 2. Why Logistic Regression Is a Classification Algorithm Despite Its Name
Linear regression cannot be applied directly to probabilities because:
* A linear model $\mathbf{x}^T \boldsymbol{\beta}$ is unbounded: it produces predictions $< 0$ and $> 1$, which violate probability axioms.
* Error variances are heteroscedastic for binary outcomes ($\text{Var}(y|x) = p(x)(1 - p(x))$).
* Errors are inherently non-Gaussian.

**Logistic Regression** resolves this by modeling the **log-odds (logit)** of the positive class as a linear function of features:

$$\ln\left( \frac{P(Y=1|\mathbf{x})}{1 - P(Y=1|\mathbf{x})} \right) = \beta_0 + \beta_1 x_1 + \dots + \beta_p x_p = \mathbf{x}^T \boldsymbol{\beta}$$

Solving for the conditional probability $p(\mathbf{x}) = P(Y=1|\mathbf{x})$ yields the **Standard Logistic Sigmoid Function**:

$$p(\mathbf{x}) = \sigma(\mathbf{x}^T \boldsymbol{\beta}) = \frac{1}{1 + e^{-\mathbf{x}^T \boldsymbol{\beta}}}$$

```
                Sigmoid Function σ(z) = 1 / (1 + e^-z)
    1.0 ┤                                     ╭──────
        │                                  ╭──╯
    0.5 ┼─────────────────┼──────────────╭─╯
        │                     ╭──────────╯
    0.0 ┴───────╭─────────────┴───────────────────────
               -4            0            +4          z = x^T β
```

## 3. Predicted Probabilities vs. Predicted Class Labels
A classification model produces continuous probabilities:
$$\hat{p}_i = P(Y_i = 1 | \mathbf{x}_i) \in [0, 1]$$
To take an operational action, the continuous probability is mapped to a discrete decision using a **decision threshold $\tau \in [0, 1]$**:

$$\hat{y}_i = \begin{cases} 1 & \text{if } \hat{p}_i \ge \tau \\ 0 & \text{if } \hat{p}_i < \tau \end{cases}$$

By default, software packages use $\tau = 0.50$. However, in real-world systems, $\tau = 0.50$ is almost never optimal because the costs of False Positives and False Negatives are rarely equal.
"""))

    # Chapter 8 Code: Build Leakage-Safe Logistic Regression Pipeline
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Build and Train Logistic Regression Pipeline for Customer Churn
# -------------------------------------------------------------------------
num_cols_churn = ['tenure_months', 'monthly_charges', 'support_calls']
cat_cols_churn = ['contract_type', 'payment_method']

# Define leakage-safe ColumnTransformer
preprocessor_churn = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols_churn),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols_churn)
    ]
)

# Complete Pipeline: Preprocessing + Logistic Regression Estimator
pipe_logreg = Pipeline(steps=[
    ('preprocessor', preprocessor_churn),
    ('classifier', LogisticRegression(random_state=SEED))
])

# Fit ONLY on the training partition
pipe_logreg.fit(X_churn_train, y_churn_train)

# Generate predictions and probabilities on validation data
y_val_churn_pred = pipe_logreg.predict(X_churn_val)
y_val_churn_prob = pipe_logreg.predict_proba(X_churn_val)[:, 1]

# Compute metrics
metrics_clf_logreg = compute_classification_metrics(
    y_churn_val, y_val_churn_pred, y_val_churn_prob
)

print("Logistic Regression Validation Performance (Default Threshold tau = 0.50):")
for k, v in metrics_clf_logreg.items():
    print(f"  {k:12s}: {v:8.4f}")
"""))

    # Chapter 8 Markdown: Classification Metrics Deep-Dive
    cells.append(("markdown", r"""## 4. The Classification Confusion Matrix and Metrics

$$\begin{array}{c|cc}
& \mathbf{\hat{y} = 0 \text{ (Pred No)}} & \mathbf{\hat{y} = 1 \text{ (Pred Yes)}} \\
\hline
\mathbf{y = 0 \text{ (Actual No)}} & \text{True Negative (TN)} & \text{False Positive (FP, Type I)} \\
\mathbf{y = 1 \text{ (Actual Yes)}} & \text{False Negative (FN, Type II)} & \text{True Positive (TP)}
\end{array}$$

* **Accuracy:** $\frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$ (Overall proportion correct). Dangerously deceptive when classes are imbalanced!
* **Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}}$ (Of all instances predicted as positive, how many were truly positive?). Critical when False Positives are costly (e.g., spam filtering).
* **Recall (Sensitivity):** $\frac{\text{TP}}{\text{TP} + \text{FN}}$ (Of all actual positive instances, how many did we catch?). Critical when False Negatives are catastrophic (e.g., medical diagnoses, fraud).
* **F1-Score:** $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ (Harmonic mean balancing precision and recall).
* **ROC-AUC:** Area under the True Positive Rate vs. False Positive Rate curve across all thresholds. Measures ranking quality independent of threshold.
* **Average Precision (PR-AUC):** Area under the Precision vs. Recall curve. The gold standard metric for severely imbalanced classes.
"""))

    # Chapter 8 Code: Confusion Matrix Display
    cells.append(("code", r"""# Display Confusion Matrix
cm = confusion_matrix(y_churn_val, y_val_churn_pred)
df_cm = pd.DataFrame(
    cm,
    index=['Actual Retained (0)', 'Actual Churned (1)'],
    columns=['Predicted Retained (0)', 'Predicted Churned (1)']
)
print("Validation Confusion Matrix (tau = 0.50):")
display(df_cm)
"""))

    # Chapter 8 Markdown: Threshold Selection
    cells.append(("markdown", r"""## 5. Threshold Selection & Asymmetric Business Costs
In customer churn:
* If a customer churns (FN), the business loses **\$450** in lifetime value.
* If we proactively intervene on a non-churner (FP), the discount offer costs **\$30**.

Because $\text{Cost}(FN) \gg \text{Cost}(FP)$, the optimal decision threshold $\tau^*$ is much lower than 0.50! We must evaluate alternative thresholds **exclusively on the validation partition**.
"""))

    # Chapter 8 Code: Threshold Tuning on Validation Set
    cells.append(("code", r"""# Sweep thresholds on validation data
threshold_candidates = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
threshold_results = []

for tau in threshold_candidates:
    y_pred_tau = (y_val_churn_prob >= tau).astype(int)
    m = compute_classification_metrics(y_churn_val, y_pred_tau, y_val_churn_prob)
    
    # Calculate simulated business cost
    cm_tau = confusion_matrix(y_churn_val, y_pred_tau)
    tn, fp, fn, tp = cm_tau.ravel()
    simulated_cost = (fn * 450.0) + (fp * 30.0)
    
    threshold_results.append({
        'Threshold': tau,
        'Accuracy': m['Accuracy'],
        'Precision': m['Precision'],
        'Recall': m['Recall'],
        'F1': m['F1'],
        'False Negatives': fn,
        'False Positives': fp,
        'Expected Cost ($)': simulated_cost
    })

df_thresholds = pd.DataFrame(threshold_results)
print("Validation Threshold Optimization Table:")
display(df_thresholds.round(4))
"""))

    # Chapter 8 Visualizations: 4 Separate Figures, default styles!
    cells.append(("markdown", r"""### 8.1 Visual Diagnostics for Classification
We generate four independent figures using default Matplotlib formatting without hardcoded color overrides:
1. **Confusion Matrix Bar/Grid Representation**
2. **Receiver Operating Characteristic (ROC) Curve**
3. **Precision-Recall (PR) Curve**
4. **Predicted Probability Distributions by Actual Class**
"""))

    cells.append(("code", r"""# Figure 1: Receiver Operating Characteristic (ROC) Curve
fpr, tpr, _ = roc_curve(y_churn_val, y_val_churn_prob)

plt.figure()
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {metrics_clf_logreg['ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], linestyle='--', label="Random Guess (AUC = 0.500)")
plt.title("Receiver Operating Characteristic (ROC) Curve")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Recall)")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", r"""# Figure 2: Precision-Recall Curve
precision_vals, recall_vals, _ = precision_recall_curve(y_churn_val, y_val_churn_prob)

plt.figure()
plt.plot(recall_vals, precision_vals, label=f"PR Curve (AP = {metrics_clf_logreg['PR-AUC']:.3f})")
plt.title("Precision-Recall Curve (Validation Set)")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend(loc="lower left")
plt.grid(True)
plt.show()
"""))

    cells.append(("code", r"""# Figure 3: Predicted Probability Distributions by Actual Class
prob_retained = y_val_churn_prob[y_churn_val == 0]
prob_churned = y_val_churn_prob[y_churn_val == 1]

plt.figure()
plt.hist(prob_retained, bins=25, alpha=0.5, density=True, label="Actual Retained (Class 0)")
plt.hist(prob_churned, bins=25, alpha=0.5, density=True, label="Actual Churned (Class 1)")
plt.axvline(0.50, linestyle='--', label="Default Threshold (0.50)")
plt.title("Predicted Churn Probability Distribution by Class")
plt.xlabel("Predicted Churn Probability")
plt.ylabel("Density")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", r"""# Figure 4: Cost Curve vs Threshold
plt.figure()
plt.plot(df_thresholds['Threshold'], df_thresholds['Expected Cost ($)'], marker='o')
plt.title("Simulated Business Cost vs. Classification Threshold")
plt.xlabel("Threshold (tau)")
plt.ylabel("Total Expected Loss ($)")
plt.grid(True)
plt.show()
"""))

    return cells
