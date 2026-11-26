"""
part02_transformations_deep_dive.py
Sections 8 - 20:
- Section 8: Log Transformation (np.log vs np.log1p, before/after comparison)
- Section 9: Log Transformation with Zero Values (np.log(0) issue, np.log1p)
- Section 10: Log Transformation with Negative Values (shifting pitfalls, Yeo-Johnson)
- Section 11: Square-Root Transformation (np.sqrt, count data, Poisson variance stabilization)
- Section 12: Reciprocal Transformation (1/x, order reversal, pitfalls)
- Section 13: Transformation Comparison Table & Plots
- Section 14: Power Transformations (PowerTransformer, MLE lambda)
- Section 15: Box-Cox Transformation (x > 0 rule, optimal lambda)
- Section 16: Yeo-Johnson Transformation (negatives, zeros, math formula)
- Section 17: Box-Cox vs Yeo-Johnson Comparison Table
- Section 18: Quantile Transformation (rank mapping, normal vs uniform)
- Section 19: Quantile Transformation Limitations (distance loss, ties, extrapolation)
- Section 20: Transformation Selection Framework (Flowchart & Rules)
"""

def get_cells():
    cells = []

    # Markdown: Section 8 Log Transformation
    cells.append(('markdown', """---
## 8. Log Transformation: `np.log` vs `np.log1p`

The logarithmic transformation is the workhorse of non-linear distribution correction in data science. It is an increasing, concave function:
$$\\frac{d}{dx} \\ln(x) = \\frac{1}{x} > 0, \\quad \\frac{d^2}{dx^2} \\ln(x) = -\\frac{1}{x^2} < 0 \\quad \\text{for } x > 0$$

Because its slope decreases as $x$ increases, the logarithm compresses large values drastically while expanding small differences close to zero.

### Mathematical Distinction: `np.log` vs `np.log1p`
* **Natural Logarithm**: $y = \\ln(x)$. Valid strictly for $x > 0$. If $x \\in (0, 1)$, $\\ln(x) < 0$. If $x = 1$, $\\ln(x) = 0$.
* **Log One Plus**: $y = \\ln(1 + x)$. Valid for $x > -1$. For non-negative data ($x \\ge 0$):
  $$x = 0 \\implies \\ln(1 + 0) = \\ln(1) = 0$$
  $$\\text{For small } x \\ll 1, \\quad \\ln(1 + x) \\approx x - \\frac{x^2}{2} + \\mathcal{O}(x^3) \\approx x$$

The function `np.log1p(x)` utilizes specialized floating-point algorithms (`log1p` in C99 standard) that avoid catastrophic precision cancellation when $x$ is near 0.

Let us evaluate the logarithmic transformation on `annual_income`.
"""))

    # Code: Section 8 Demo
    cells.append(('code', """# Section 8: Log Transformation on Annual Income
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

income_raw = df["annual_income"]
income_log = np.log(income_raw)
income_log1p = np.log1p(income_raw)

# Comparative metrics
log_comparison = pd.DataFrame({
    "Original Income": [income_raw.mean(), income_raw.median(), income_raw.std(), income_raw.skew(), income_raw.kurtosis()],
    "np.log(Income)": [income_log.mean(), income_log.median(), income_log.std(), income_log.skew(), income_log.kurtosis()],
    "np.log1p(Income)": [income_log1p.mean(), income_log1p.median(), income_log1p.std(), income_log1p.skew(), income_log1p.kurtosis()]
}, index=["Mean", "Median", "Std Dev", "Skewness", "Kurtosis"])

print("--- LOG TRANSFORMATION EVALUATION: ANNUAL INCOME ---")
display(log_comparison.round(4))

# Visual comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(income_raw, kde=True, ax=axes[0], color="#1f77b4", bins=40)
axes[0].set_title(f"Original Annual Income\\nSkewness: {income_raw.skew():.2f}")
axes[0].set_xlabel("Dollars ($)")

sns.histplot(income_log1p, kde=True, ax=axes[1], color="#2ca02c", bins=40)
axes[1].set_title(f"Log1p Transformed Annual Income\\nSkewness: {income_log1p.skew():.2f}")
axes[1].set_xlabel("log(1 + Income)")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 9 Log Transformation with Zero Values
    cells.append(('markdown', """---
## 9. Log Transformation with Zero Values: The Danger of `np.log(0)`

In real-world data, non-negative variables frequently contain true zeros:
* `discount_amount`: Customers who received no discount ($0.00).
* `support_calls`: Customers who never called support ($0$).
* `overtime_hours`: Employees working no overtime ($0$).

Evaluating the standard natural logarithm on zero produces **negative infinity**:
$$\\lim_{x \\to 0^+} \\ln(x) = -\\infty$$

In Python, `np.log(0.0)` triggers a runtime warning and returns `-inf`. Any downstream machine learning model (Scikit-Learn, PyTorch, LightGBM) receiving `-inf` will crash with `ValueError: Input contains NaN, infinity or a value too large for dtype('float64')`.

### The Solution: `np.log1p(x)`
`np.log1p(x)` maps $0$ to $\\ln(1 + 0) = 0$. Zero values remain non-negative, finite, and well-behaved.
"""))

    # Code: Section 9 Demo
    cells.append(('code', """# Section 9: Handling Zero Values with np.log vs np.log1p
import numpy as np
import pandas as pd

discount_sample = df["discount_amount"].head(10)
print("--- RAW DISCOUNT AMOUNT (CONTAINS ZEROS) ---")
print(discount_sample.values)

# Attempt np.log (Demonstrating warning and -inf)
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    log_discount = np.log(discount_sample)

print("\\n--- NP.LOG (PRODUCES -inf ON ZERO) ---")
print(log_discount.values)

# Deploy np.log1p (Safe and mathematically robust)
log1p_discount = np.log1p(discount_sample)
print("\\n--- NP.LOG1P (SAFELY MAPS 0 -> 0.0) ---")
print(log1p_discount.values.round(4))

# Check entire discount_amount column
all_log1p = np.log1p(df["discount_amount"])
print(f"\\nAny non-finite values in full log1p discount? {np.isinf(all_log1p).any() or np.isnan(all_log1p).any()}")
print(f"Skewness before log1p: {df['discount_amount'].skew():.2f}")
print(f"Skewness after log1p : {all_log1p.skew():.2f}")
"""))

    # Markdown: Section 10 Log with Negative Values
    cells.append(('markdown', """---
## 10. Log Transformation with Negative Values

In commercial finance and economics, many features take both positive and negative values:
* `account_balance`: Depository accounts with overdraft liabilities ($-\\text{\\$1,500}$).
* `net_profit_margin`: Negative when operations run at a net loss.
* `portfolio_returns`: Negative during market downturns.

For real numbers, the logarithm is **undefined** for $x \\le 0$:
$$\\ln(x) \\notin \\mathbb{R} \\quad \\forall x \\le 0$$

### The Naive Workaround: Shifting ($x + c$)
A common ad-hoc trick seen in informal pipelines is adding an arbitrary shift constant:
$$x' = \\ln(x - \\min(X) + 1)$$

### Why Blindly Shifting is Statistically Problematic:
1. **Destroys the Natural Origin ($0$)**: In finance, $0$ represents the break-even solvency boundary. Adding $c = 2501$ maps $-\\$2500 \\to 0$, $-\\$100 \\to \\ln(2401)$, and $+\\$100 \\to \\ln(2601)$, completely compressing and distorting the economic distinction between solvency and insolvency.
2. **Breaks on Production Inference**: If a new customer in production exhibits an overdraft of $-\\$3,000$ (lower than the training minimum of $-\\$2,500$), $x - \\min(X_{\\text{train}}) + 1$ becomes negative, crashing production inference!
3. **Arbitrary Choice of Constant**: Different values of $c$ yield completely different skewness, kurtosis, and regression coefficients.

### Professional Alternatives:
1. **Yeo-Johnson Power Transformation** (The gold standard, covered in Section 16).
2. **Sign-Preserving Log Transformation**:
   $$f(x) = \\text{sign}(x) \\cdot \\ln(1 + |x|)$$
"""))

    # Code: Section 10 Demo
    cells.append(('code', """# Section 10: Negative Values - Shifting vs Sign-Preserving Log
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

bal_raw = df["account_balance"]
print(f"Account Balance Min: ${bal_raw.min():,.2f} | Max: ${bal_raw.max():,.2f} | Pct Negative: {(bal_raw < 0).mean()*100:.2f}%")

# Method 1: Shift by abs(min) + 1
shift_const = abs(bal_raw.min()) + 1.0
bal_shifted = np.log1p(bal_raw + shift_const)

# Method 2: Sign-preserving log
bal_sign_log = np.sign(bal_raw) * np.log1p(np.abs(bal_raw))

print(f"Raw Skewness             : {bal_raw.skew():.2f}")
print(f"Shifted Log1p Skewness   : {bal_shifted.skew():.2f}")
print(f"Sign-Preserving Skewness : {bal_sign_log.skew():.2f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(bal_raw, kde=True, ax=axes[0], color="#1f77b4", bins=40)
axes[0].set_title(f"Raw Balance\\nSkew: {bal_raw.skew():.2f}")

sns.histplot(bal_shifted, kde=True, ax=axes[1], color="#ff7f0e", bins=40)
axes[1].set_title(f"Shifted Log1p\\nSkew: {bal_shifted.skew():.2f}")

sns.histplot(bal_sign_log, kde=True, ax=axes[2], color="#2ca02c", bins=40)
axes[2].set_title(f"Sign-Preserving Log1p\\nSkew: {bal_sign_log.skew():.2f}")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 11 Square-Root Transformation
    cells.append(('markdown', """---
## 11. Square-Root Transformation: Sublinear Compression for Count Data

The square-root transformation $f(x) = \\sqrt{x} = x^{0.5}$ is a power transformation situated between the linear identity ($x^1$) and the logarithmic transformation ($x^0$).

### Mathematical Properties:
1. **Sublinear, Milder Compression**: For large $x$, $\\sqrt{x}$ grows much faster than $\\ln(x)$ but much slower than $x$. If a log transform over-corrects a distribution (creating an artificial left skew), the square root is the ideal intermediate choice.
2. **Valid for Zero**: $\\sqrt{0} = 0$, requiring no shift parameter for non-negative data.
3. **Variance-Stabilizing Transformation for Poisson Processes**:
   In count data where $X \\sim \\text{Poisson}(\\lambda)$, the variance equals the mean:
   $$\\mathbb{E}[X] = \\lambda, \\quad \\text{Var}(X) = \\lambda$$
   Using the delta method, the variance of $\\sqrt{X}$ is approximately constant:
   $$\\text{Var}(\\sqrt{X}) \\approx \\left( \\frac{d}{dx} \\sqrt{x} \\Big|_{x=\\lambda} \\right)^2 \\text{Var}(X) = \\left( \\frac{1}{2\\sqrt{\\lambda}} \\right)^2 \\lambda = \\frac{1}{4\\lambda} \\cdot \\lambda = \\frac{1}{4} = 0.25$$
   The variance becomes **homoscedastic** (independent of $\\lambda$).
"""))

    # Code: Section 11 Demo
    cells.append(('code', """# Section 11: Square-Root Transformation on Count Variables
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

tc_raw = df["transaction_count"]
tc_sqrt = np.sqrt(tc_raw)
tc_log1p = np.log1p(tc_raw)

count_comp = pd.DataFrame({
    "Original": [tc_raw.mean(), tc_raw.var(), tc_raw.skew()],
    "Square-Root": [tc_sqrt.mean(), tc_sqrt.var(), tc_sqrt.skew()],
    "Log1p": [tc_log1p.mean(), tc_log1p.var(), tc_log1p.skew()]
}, index=["Mean", "Variance", "Skewness"])

print("--- COUNT VARIABLE TRANSFORMATION (TRANSACTION COUNT) ---")
display(count_comp.round(4))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(tc_raw, kde=True, ax=axes[0], color="#1f77b4", bins=30)
axes[0].set_title(f"Raw Count\\nSkew: {tc_raw.skew():.2f}")

sns.histplot(tc_sqrt, kde=True, ax=axes[1], color="#2ca02c", bins=30)
axes[1].set_title(f"Square-Root\\nSkew: {tc_sqrt.skew():.2f} (Stabilized)")

sns.histplot(tc_log1p, kde=True, ax=axes[2], color="#d62728", bins=30)
axes[2].set_title(f"Log1p\\nSkew: {tc_log1p.skew():.2f} (Over-compressed)")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 12 Reciprocal Transformation
    cells.append(('markdown', """---
## 12. Reciprocal Transformation: $f(x) = \\frac{1}{x}$

The reciprocal (inverse) transformation maps $x \\to \\frac{1}{x} = x^{-1}$.

### Mathematical Properties & Practical Cautions:
1. **Aggressive Tail Compression**: For positive data, large values are compressed into an infinitesimal interval near 0:
   $$100 \\to 0.01, \\quad 10,000 \\to 0.0001, \\quad 1,000,000 \\to 0.000001$$
2. **Explosion Near Zero**: As $x \\to 0^+$, $\\frac{1}{x} \\to +\\infty$. If data contains values close to zero, the reciprocal creates extreme right-side leverage points.
3. **Strict Zero Prohibition**: Division by zero is undefined ($1/0$).
4. **Order / Direction Reversal**: The reciprocal is a monotonically decreasing function for $x > 0$:
   $$x_1 < x_2 \\implies \\frac{1}{x_1} > \\frac{1}{x_2}$$
   The largest raw values become the smallest transformed values, reversing the sign of correlation coefficients and model weights.
5. **Domain Context Meaning**: When used meaningfully, it transforms rates into times or vice-versa:
   * Speed (miles/hour) $\\to$ Travel Time (hours/mile).
   * Delivery Duration (days) $\\to$ Fulfillment Frequency (orders/day).
"""))

    # Code: Section 12 Demo
    cells.append(('code', """# Section 12: Reciprocal Transformation on Delivery Time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

deliv_raw = df["delivery_time"] # Strictly positive: 1.0 to 15.0 days
deliv_recip = 1.0 / deliv_raw

print(f"Delivery Time Raw     - Skew: {deliv_raw.skew():.2f} | Min: {deliv_raw.min():.1f} | Max: {deliv_raw.max():.1f}")
print(f"Delivery Time 1/x     - Skew: {deliv_recip.skew():.2f} | Min: {deliv_recip.min():.4f} | Max: {deliv_recip.max():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(deliv_raw, kde=True, ax=axes[0], color="#1f77b4", bins=25)
axes[0].set_title(f"Delivery Time (Days)\\nSkew: {deliv_raw.skew():.2f}")
axes[0].set_xlabel("Days")

sns.histplot(deliv_recip, kde=True, ax=axes[1], color="#9467bd", bins=25)
axes[1].set_title(f"Reciprocal (1 / Delivery Time)\\nSkew: {deliv_recip.skew():.2f} (Order Inverted)")
axes[1].set_xlabel("Fulfillments per Day (1 / Days)")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 13 Transformation Comparison
    cells.append(('markdown', """---
## 13. Comprehensive Transformation Comparison

Let us benchmark the four primary mathematical transformations side-by-side on our heavy-tailed financial variable: `debt` (Pareto distributed).

| Transformation | Formula | Supported Domain | Order Preserving? | Variance Stabilization | Downstream Interpretability |
|---|---|---|---|---|---|
| **Original** | $x$ | All $\\mathbb{R}$ | Yes | None | Native units (\\$) |
| **Square Root** | $\\sqrt{x}$ | $x \\ge 0$ | Yes | Moderate (Poisson) | Moderate ($\\sqrt{\\text{\\$}}$) |
| **Log1p** | $\\ln(1 + x)$ | $x > -1$ | Yes | High | Elasticity / % change |
| **Reciprocal** | $1 / x$ | $x \\neq 0$ | **No (Reversed)** | Variable | Inverted rate |
"""))

    # Code: Section 13 Comparison Table & Plots
    cells.append(('code', """# Section 13: Empirical Transformation Comparison on Total Debt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

debt_raw = df["debt"]
debt_sqrt = np.sqrt(debt_raw)
debt_log1p = np.log1p(debt_raw)
debt_recip = 1.0 / debt_raw

comp_table = pd.DataFrame([
    {"Transformation": "Original (Raw)", "Skewness": debt_raw.skew(), "Kurtosis": debt_raw.kurtosis(), "Median": debt_raw.median(), "Std Dev": debt_raw.std(), "Interpretation": "Original units ($)"},
    {"Transformation": "Square Root", "Skewness": debt_sqrt.skew(), "Kurtosis": debt_sqrt.kurtosis(), "Median": debt_sqrt.median(), "Std Dev": debt_sqrt.std(), "Interpretation": "Mild compression, retains right skew"},
    {"Transformation": "Log1p", "Skewness": debt_log1p.skew(), "Kurtosis": debt_log1p.kurtosis(), "Median": debt_log1p.median(), "Std Dev": debt_log1p.std(), "Interpretation": "Optimal Gaussian symmetry, percentage scale"},
    {"Transformation": "Reciprocal (1/x)", "Skewness": debt_recip.skew(), "Kurtosis": debt_recip.kurtosis(), "Median": debt_recip.median(), "Std Dev": debt_recip.std(), "Interpretation": "Inverted order, extreme left skew"}
])

print("=== TRANSFORMATION BENCHMARK TABLE: TOTAL DEBT ===")
display(comp_table.round(4))

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
sns.histplot(debt_raw, kde=True, ax=axes[0, 0], color="#1f77b4", bins=40)
axes[0, 0].set_title(f"1. Original Debt | Skew: {debt_raw.skew():.2f}")

sns.histplot(debt_sqrt, kde=True, ax=axes[0, 1], color="#ff7f0e", bins=40)
axes[0, 1].set_title(f"2. Square Root Debt | Skew: {debt_sqrt.skew():.2f}")

sns.histplot(debt_log1p, kde=True, ax=axes[1, 0], color="#2ca02c", bins=40)
axes[1, 0].set_title(f"3. Log1p Debt | Skew: {debt_log1p.skew():.2f}")

sns.histplot(debt_recip, kde=True, ax=axes[1, 1], color="#d62728", bins=40)
axes[1, 1].set_title(f"4. Reciprocal Debt (1/x) | Skew: {debt_recip.skew():.2f}")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 14 Power Transformations
    cells.append(('markdown', """---
## 14. Power Transformations: Parametric Estimation via `PowerTransformer`

Rather than guessing between square root, logarithm, or reciprocal, **power transformations** formulate the choice as a parametric optimization problem. A continuous parameter $\\lambda$ defines a spectrum of non-linear transformations:
* $\\lambda = 2$: Quadratic expansion ($x^2$).
* $\\lambda = 1$: Identity / no transformation ($x$).
* $\\lambda = 0.5$: Square root ($\\sqrt{x}$).
* $\\lambda = 0$: Logarithmic transformation ($\\ln x$).
* $\\lambda = -1$: Reciprocal ($1/x$).

Scikit-Learn implements this via `PowerTransformer(method="box-cox" | "yeo-johnson")`. The optimal parameter $\\hat{\\lambda}$ is estimated using **Maximum Likelihood Estimation (MLE)** to maximize the profile log-likelihood of the transformed data matching a normal distribution $\\mathcal{N}(\\mu, \\sigma^2)$.
"""))

    # Markdown: Section 15 Box-Cox
    cells.append(('markdown', """---
## 15. Box-Cox Transformation ($x > 0$)

Introduced by George Box and David Cox (1964), the **Box-Cox transformation** is defined strictly for strictly positive values:

$$y^{(\\lambda)} = \\begin{cases} 
\\frac{x^\\lambda - 1}{\\lambda} & \\text{if } \\lambda \\neq 0 \\\\[6pt]
\\ln(x) & \\text{if } \\lambda = 0 
\\end{cases}$$

### Strict Mathematical Requirement:
$$x_i > 0 \\quad \\forall i$$
If any observation is $\\le 0$, Box-Cox fails immediately with `ValueError: The Box-Cox transformation can only be applied to strictly positive data`.

Let us apply Box-Cox via `sklearn.preprocessing.PowerTransformer(method="box-cox")` to `annual_income`.
"""))

    # Code: Section 15 Demo
    cells.append(('code', """# Section 15: Box-Cox Transformation via PowerTransformer
from sklearn.preprocessing import PowerTransformer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Box-Cox requires 2D array and strictly positive inputs
pt_boxcox = PowerTransformer(method="box-cox", standardize=True)
income_2d = df[["annual_income"]]

# Fit and transform
income_bc = pt_boxcox.fit_transform(income_2d).flatten()
lambda_bc = pt_boxcox.lambdas_[0]

print("--- BOX-COX TRANSFORMATION RESULTS ---")
print(f"Optimal Estimated Lambda (λ) : {lambda_bc:.4f}")
print(f"Original Skewness            : {df['annual_income'].skew():.4f}")
print(f"Transformed Skewness         : {pd.Series(income_bc).skew():.4f}")
print(f"Transformed Mean (Standardized): {income_bc.mean():.4f} | Std: {income_bc.std():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(df["annual_income"], kde=True, ax=axes[0], color="#1f77b4", bins=40)
axes[0].set_title(f"Original Annual Income\\nSkew: {df['annual_income'].skew():.2f}")

sns.histplot(income_bc, kde=True, ax=axes[1], color="#2ca02c", bins=40)
axes[1].set_title(f"Box-Cox Transformed (λ = {lambda_bc:.3f})\\nSkew: {pd.Series(income_bc).skew():.2f}")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 16 Yeo-Johnson
    cells.append(('markdown', """---
## 16. Yeo-Johnson Transformation (Any Real $x \\in \\mathbb{R}$)

Introduced by In-Kwon Yeo and Richard Johnson (2000), the **Yeo-Johnson transformation** overcomes the fatal positive-only limitation of Box-Cox. It is defined across the entire real number line:

$$\\psi(\\lambda, x) = \\begin{cases}
\\frac{(x + 1)^\\lambda - 1}{\\lambda} & \\text{if } \\lambda \\neq 0, \\, x \\ge 0 \\\\[6pt]
\\ln(x + 1) & \\text{if } \\lambda = 0, \\, x \\ge 0 \\\\[6pt]
-\\frac{(-x + 1)^{2 - \\lambda} - 1}{2 - \\lambda} & \\text{if } \\lambda \\neq 2, \\, x < 0 \\\\[6pt]
-\\ln(-x + 1) & \\text{if } \\lambda = 2, \\, x < 0
\\end{cases}$$

### Key Properties:
1. Continuous and smooth at $x = 0$.
2. Monotonically strictly increasing for all $x$.
3. Handles positive numbers, zeros, and negative numbers seamlessly without ad-hoc shifting.

Let us apply Yeo-Johnson to `account_balance`, which contains negative overdrafts, exact zeros, and positive balances.
"""))

    # Code: Section 16 Demo
    cells.append(('code', """# Section 16: Yeo-Johnson Transformation on Negative & Positive Data
from sklearn.preprocessing import PowerTransformer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pt_yj = PowerTransformer(method="yeo-johnson", standardize=True)
bal_2d = df[["account_balance"]]

bal_yj = pt_yj.fit_transform(bal_2d).flatten()
lambda_yj = pt_yj.lambdas_[0]

print("--- YEO-JOHNSON TRANSFORMATION RESULTS ---")
print(f"Optimal Estimated Lambda (λ) : {lambda_yj:.4f}")
print(f"Original Skewness            : {df['account_balance'].skew():.4f}")
print(f"Transformed Skewness         : {pd.Series(bal_yj).skew():.4f}")
print(f"Transformed Mean             : {bal_yj.mean():.4f} | Std: {bal_yj.std():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(df["account_balance"], kde=True, ax=axes[0], color="#1f77b4", bins=40)
axes[0].set_title(f"Original Account Balance (Includes < 0)\\nSkew: {df['account_balance'].skew():.2f}")

sns.histplot(bal_yj, kde=True, ax=axes[1], color="#2ca02c", bins=40)
axes[1].set_title(f"Yeo-Johnson Transformed (λ = {lambda_yj:.3f})\\nSkew: {pd.Series(bal_yj).skew():.2f}")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 17 Box-Cox vs Yeo-Johnson
    cells.append(('markdown', """---
## 17. Box-Cox vs Yeo-Johnson: Enterprise Comparison

| Property | Box-Cox (1964) | Yeo-Johnson (2000) |
|---|---|---|
| **Mathematical Domain** | Strictly positive ($x > 0$) | Entire real line ($x \\in \\mathbb{R}$) |
| **Zero Support ($x = 0$)** | **No** (Throws exception) | **Yes** (Evaluates to 0) |
| **Negative Support ($x < 0$)** | **No** (Undefined) | **Yes** (Continuously parameterized) |
| **Estimation Objective** | Profile log-likelihood of Gaussian | Profile log-likelihood of Gaussian |
| **Scikit-Learn Implementation** | `PowerTransformer(method="box-cox")` | `PowerTransformer(method="yeo-johnson")` |
| **Default Production Recommendation** | Use when feature is guaranteed positive by physical laws (e.g. Kelvin, Price) | **Recommended default** across general machine learning features |
| **Leakage Rule** | Must `fit` on Training set only | Must `fit` on Training set only |
"""))

    # Markdown: Section 18 Quantile Transformation
    cells.append(('markdown', """---
## 18. Quantile Transformation: Non-Parametric Rank-Based Mapping

When a feature distribution exhibits extreme multimodality, severe clumping, or non-linear structures that no power transformation can normalize, **Quantile Transformation** provides a non-parametric mapping.

### Two-Step Algorithmic Mechanism:
1. **Rank observations and compute Empirical CDF**:
   $$U_i = F_n(x_i) = \\frac{\\text{rank}(x_i) - 0.5}{n} \\in [0, 1]$$
   This maps the feature strictly to a **Uniform distribution** $\\mathcal{U}(0, 1)$, breaking all raw metric distances while preserving strict rank ordering.
2. **Invert to Target Distribution**:
   * **Uniform Output** (`output_distribution="uniform"`): Retains the mapped uniform quantiles.
   * **Normal Output** (`output_distribution="normal"`): Inverts uniform quantiles through the Gaussian probit (inverse normal CDF) function:
     $$Z_i = \\Phi^{-1}(U_i) = \\Phi^{-1}(F_n(x_i))$$
"""))

    # Code: Section 18 Demo
    cells.append(('code', """# Section 18: Quantile Transformation (Uniform & Normal Targets)
from sklearn.preprocessing import QuantileTransformer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

qt_uniform = QuantileTransformer(output_distribution="uniform", n_quantiles=2000, random_state=42)
qt_normal = QuantileTransformer(output_distribution="normal", n_quantiles=2000, random_state=42)

clv_2d = df[["customer_lifetime_value"]]
clv_u = qt_uniform.fit_transform(clv_2d).flatten()
clv_n = qt_normal.fit_transform(clv_2d).flatten()

print("--- QUANTILE TRANSFORMER RESULTS: CUSTOMER LIFETIME VALUE ---")
print(f"Raw Skewness     : {df['customer_lifetime_value'].skew():.4f}")
print(f"Normal-Mapped    : Mean = {clv_n.mean():.4f} | Std = {clv_n.std():.4f} | Skew = {pd.Series(clv_n).skew():.4f}")
print(f"Uniform-Mapped   : Min = {clv_u.min():.4f} | Max = {clv_u.max():.4f} | Skew = {pd.Series(clv_u).skew():.4f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 4))
sns.histplot(df["customer_lifetime_value"], kde=True, ax=axes[0], color="#1f77b4", bins=40)
axes[0].set_title(f"Original CLV\\nSkew: {df['customer_lifetime_value'].skew():.2f}")

sns.histplot(clv_u, ax=axes[1], color="#ff7f0e", bins=40)
axes[1].set_title("Quantile Transformed (Uniform)")
axes[1].set_xlabel("Uniform Quantile [0, 1]")

sns.histplot(clv_n, kde=True, ax=axes[2], color="#2ca02c", bins=40)
axes[2].set_title(f"Quantile Transformed (Normal)\\nSkew: {pd.Series(clv_n).skew():.2f}")
axes[2].set_xlabel("Normal Score")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 19 Quantile Transformation Limitations
    cells.append(('markdown', """---
## 19. Quantile Transformation: Critical Limitations & Production Risks

While `QuantileTransformer` can force any distribution into a Gaussian bell curve, it carries **severe architectural risks**:

### 1. Destroys Relative Metric Distance
Because quantile transformation maps ranks rather than values:
* In the dense body (where 1,000 points sit between \\$49,000 and \\$51,000), small differences of \\$10 are stretched out dramatically.
* In the sparse tail (where only 5 points sit between \\$250,000 and \\$500,000), massive differences of \\$100,000 are compressed to adjacent quantiles.
The metric meaning of distance is completely destroyed.

### 2. Extrapolation Clamping on Production Batches
Any test or production sample outside the minimum or maximum observed during training is **clamped to the boundary bounds**:
$$x_{\\text{test}} > \\max(X_{\\text{train}}) \\implies U_{\\text{test}} = 1.0 \\implies Z_{\\text{test}} \\approx +5.2$$
A production transaction of \\$10,000,000 receives the exact same score as \\$600,000.

### 3. Repeated Values (Ties) Create Step Artifacts
When features have repeated discrete values (e.g. 45% zeros in `discount_amount`), ranking introduces artificial noise or discontinuous spikes in the transformed distribution.
"""))

    # Code: Section 19 Demo
    cells.append(('code', """# Section 19: Demonstration of Quantile Transformer Clamping & Ties
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

# Demonstration of Clamping on Out-of-Distribution Test Samples
train_sample = np.array([10, 20, 30, 40, 50, 100, 200, 500]).reshape(-1, 1)
test_sample = np.array([500, 1000, 50000]).reshape(-1, 1)

qt_demo = QuantileTransformer(output_distribution="uniform", n_quantiles=8)
qt_demo.fit(train_sample)

train_tf = qt_demo.transform(train_sample).flatten()
test_tf = qt_demo.transform(test_sample).flatten()

print("--- QUANTILE TRANSFORMER EXTRAPOLATION CLAMPING DEMO ---")
print(f"Training Max Value ($500) Mapped To : {train_tf[-1]:.4f}")
for val, tf_val in zip(test_sample.flatten(), test_tf):
    print(f"Test Value (${val:5d}) Mapped To        : {tf_val:.4f} (CLAMPED TO 1.0)")
"""))

    # Markdown: Section 20 Transformation Selection Framework
    cells.append(('markdown', """---
## 20. Enterprise Transformation Selection Framework

When should you apply which transformation? Use this definitive decision framework:

```text
                                START: Inspect Feature
                                          │
                     ┌────────────────────┴────────────────────┐
                     ▼                                         ▼
            Feature is Categorical                    Feature is Numerical
                     │                                         │
        Go to Section 33-39                                    ▼
                                                       Are Values Strictly > 0?
                                                               │
                           ┌───────────────────────────────────┴───────────────────────────────────┐
                           ▼                                                                       ▼
                          YES                                                                      NO
                           │                                                                       │
             Is Skewness High (|S| > 1.0)?                                           Does it contain Zeros and Negatives?
                           │                                                                       │
            ┌──────────────┴──────────────┐                                       ┌────────────────┴────────────────┐
            ▼                             ▼                                       ▼                                 ▼
           YES                            NO                               Contains Zeros Only             Contains Negatives
            │                             │                                       │                                 │
   Is it Count/Poisson?        No transformation needed;                   Use np.log1p(x)               Use PowerTransformer
    ┌───────┴───────┐             Proceed to Scaling                              or                     (method="yeo-johnson")
    ▼               ▼                                                    PowerTransformer
   YES              NO                                                 (method="yeo-johnson")
    │               │
Use np.sqrt(x)  Does it require pure Gaussian?
                ┌───┴───┐
               YES      NO
                │       │
       PowerTransformer Use np.log1p(x)
      (method="box-cox")
```

### Core Heuristics Summary:
1. **Count Variables** ($0, 1, 2, \\dots$): Use `np.sqrt` or `np.log1p`.
2. **Positive Financial Magnitudes** (Income, Spend, CLV, Debt): Use `np.log1p`.
3. **Variables with True Zeros** (Discounts, Fees): Use `np.log1p` or `Yeo-Johnson`.
4. **Variables with Negative Overdrafts / Balances**: Use `PowerTransformer(method="yeo-johnson")`.
5. **Multimodal / Complex Heavy Tails for Non-linear Models**: Use `QuantileTransformer` (with caution regarding distance and extrapolation).
6. **Symmetric Features** (Age, FICO Credit Score): Do **NOT** transform; proceed directly to scaling.
"""))

    return cells
