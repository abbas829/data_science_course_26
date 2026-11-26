"""
part03_ratios_differences_powers.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Sections 6 to 15:
- Sec 6: Numerical Feature Engineering Taxonomy
- Sec 7: Difference Features (Dimensional consistency, surplus vs deficit)
- Sec 8: Absolute Difference (Magnitude vs Direction)
- Sec 9: Relative Difference ((a - b) / b, denominator choice, zero safeguards)
- Sec 10: Percentage Features vs Ratios
- Sec 11: Safe Ratio Engineering (safe_divide implementation & unit tests)
- Sec 12: Reciprocal Features (1/x, time vs frequency, instability near zero)
- Sec 13: Square Features (Parabolic curvature in linear models)
- Sec 14: Cubic Features (Inflection points, degree 1 vs 2 vs 3 comparison)
- Sec 15: Root Features (Square and cube roots, variance stabilization)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 13: Section 6 — Numerical Feature Engineering Taxonomy
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 6. Numerical Feature Engineering Taxonomy

Numerical feature engineering is not a collection of arbitrary arithmetic tricks. It is a systematic taxonomy of mathematical operations designed to reshape feature spaces:

```text
Raw Numerical Features
        │
        ├── Proportional & Solvency
        │     ├── Ratios (Debt-to-Income, Spend-to-Balance)
        │     ├── Percentages (Spend of Income, Utilization)
        │     └── Relative Differences ((A - B) / B)
        │
        ├── Magnitude & Margin
        │     ├── Absolute Differences (|A - B|)
        │     └── Directional Differences (A - B)
        │
        ├── Curvature & Polynomial Geometry
        │     ├── Squares (x²)
        │     ├── Cubics (x³)
        │     └── General Polynomial Expansions
        │
        ├── Compressive & Tail-Stabilizing
        │     ├── Logarithmic (log1p)
        │     ├── Square & Cube Roots (√x, ∛x)
        │     ├── Power Transforms (Box-Cox, Yeo-Johnson)
        │     └── Reciprocals (1 / x)
        │
        ├── Rank & Distributional
        │     ├── Percentile Ranks (rank(pct=True))
        │     ├── Quantile Bins (qcut)
        │     └── Quantile Transforms (Uniform / Normal)
        │
        ├── Relative Reference & Distance
        │     ├── Z-Score Extremes ((x - μ) / σ)
        │     ├── Deviation from Mean / Median
        │     ├── Group-Relative Metrics (x - μ_group)
        │     └── Benchmark Vector Distances (Euclidean, Manhattan)
        │
        └── Interaction & Synergy
              ├── Pairwise Products (x₁ × x₂)
              ├── Higher-Order Products (x₁ × x₂ × x₃)
              └── Domain Logic Syntheses (Burden, Solvency Buffers)
```

### When to Deploy Each Branch:
1. **Ratios & Proportions**: When scale is irrelevant but capacity, rate, or solvency determines the outcome.
2. **Differences**: When two features share identical physical or financial units and their net surplus/deficit is informative.
3. **Log & Roots**: When data is strictly positive, spans orders of magnitude, or exhibits diminishing marginal returns.
4. **Powers & Polynomials**: When physical laws or risk thresholds accelerate nonlinearly (e.g., kinetic energy $v^2$, hazard acceleration).
5. **Ranks & Quantiles**: When heavy outliers distort linear gradients or when relative ordering within the population governs decisions.
6. **Group-Relative**: When absolute performance depends on cohort context (e.g., spending relative to local cost-of-living).
"""))

    # -------------------------------------------------------------------------
    # CELL 14: Section 7 & 8 — Differences & Absolute Differences
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 7. Difference Features & 8. Absolute Difference

### 7. Directional Differences
Directional differences require **identical units of measurement**:
$$\Delta = A - B$$

* **Financial Meaning**: Net financial liquidity or surplus.
  * $\text{income\_minus\_spend} = \text{annual\_income} - (12 \times \text{monthly\_spend})$ (Net annual cash flow surplus)
  * $\text{balance\_minus\_loan} = \text{account\_balance} - \text{loan\_amount}$ (Net immediate liquid solvency)
  * $\text{credit\_minus\_baseline} = \text{credit\_score} - 650.0$ (Deviation from prime lending threshold)
* **Mathematical Insight**: Linear models can technically learn $\beta_1 A + \beta_2 B$. However, when $A$ and $B$ are collinear, coefficient estimation suffers high variance. Explicitly creating $A - B$ forces the model to measure the net residual with a single, stable degree of freedom.

---

### 8. Absolute Differences
$$\Delta_{\text{abs}} = |A - B|$$

* **When to Use**: When distance or tracking error matters, regardless of sign (e.g., forecast error, budget deviation).
* **When NOT to Use**: In solvency and credit risk!
  * If customer A has $\$50,000$ surplus ($A - B = +50,000$), risk is very low.
  * If customer B has $\$50,000$ deficit ($A - B = -50,000$), default is imminent.
  * Taking $|A - B|$ maps both to $+50,000$, destroying the vital polarity between wealth and insolvency.
"""))

    # -------------------------------------------------------------------------
    # CELL 15: Code for Differences & Absolute Differences
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Engineering Directional and Absolute Differences
def engineer_difference_features(df: pd.DataFrame) -> pd.DataFrame:
    # Create unit-consistent directional and absolute difference features
    feats = pd.DataFrame(index=df.index)
    
    # 1. Net Annual Cash Flow Surplus (Income - Annualized Spend)
    feats['net_annual_cash_surplus'] = df['annual_income'] - (df['monthly_spend'] * 12.0)
    
    # 2. Net Liquid Buffer (Balance - Loan Amount)
    feats['net_liquid_buffer'] = df['account_balance'] - df['loan_amount']
    
    # 3. Solvency Reserve (Annual Income - Total Debt)
    feats['income_minus_debt'] = df['annual_income'] - df['debt']
    
    # 4. Credit Score Gap from Prime Cutoff (650)
    feats['credit_prime_gap'] = df['credit_score'] - 650.0
    
    # 5. Absolute Cash Flow Gap (Disregards sign - contrast analysis)
    feats['abs_cash_flow_gap'] = (df['annual_income'] - (df['monthly_spend'] * 12.0)).abs()
    
    return feats

df_diff_demo = engineer_difference_features(df_master.head(5))
print("Sample Difference Features:")
print(df_diff_demo.to_string())
"""))

    # -------------------------------------------------------------------------
    # CELL 16: Section 9 & 10 — Relative Differences & Percentage Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 9. Relative Differences & 10. Percentage Features

### 9. Relative Difference / Percentage Gap
$$\text{Relative Gap} = \frac{A - B}{B} = \frac{A}{B} - 1$$

* **Denominator Pitfall**: If $B \le 0$ or $B \to 0$, the relative difference diverges to $\pm \infty$.
* **Sign Reversal Paradox**: If $A = 100$ and $B = -50$, $(100 - (-50))/(-50) = 150 / -50 = -3.0$. A positive increase over a negative baseline results in a negative percentage change.

---

### 10. Percentage vs. Ratio
* **Ratio**: $\frac{A}{B}$, unbounded $[0, \infty)$ when $A, B \ge 0$. Measures relative scale (e.g., debt-to-income).
* **Part-to-Whole Percentage**: $\frac{A}{A + B} \times 100$ or $\frac{A}{\text{Total}} \times 100$, bounded $[0, 100]\%$.
* **Capacity Percentage**: Monthly spend as a percentage of monthly income ($\frac{\text{monthly\_spend}}{\text{monthly\_income}} \times 100$).
"""))

    # -------------------------------------------------------------------------
    # CELL 17: Section 11 — Safe Ratio Engineering Implementation & Unit Tests
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 11. Safe Ratio Engineering

Division in machine learning pipelines is the #1 source of production crashes, silent NaN propagation, and gradient explosions. A robust ratio function must handle:
1. Exact zeros in denominators ($B = 0$).
2. Near-zero values ($|B| < \epsilon = 10^{-7}$) that inflate ratios to astronomically absurd numbers.
3. Missing values ($\text{NaN}$) in numerator or denominator.
4. Division by negative numbers where only non-negative ratios are physically meaningful.
5. Upper-bound clipping to protect downstream linear models and neural networks.
"""))

    # -------------------------------------------------------------------------
    # CELL 18: safe_divide Implementation and Unit Test Suite
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Production Safe Divide Implementation with Full Safeguards
import numpy as np
import pandas as pd

def safe_divide(
    numerator,
    denominator,
    fill_value: float = 0.0,
    eps: float = 1e-7,
    clip_bounds: tuple = (None, None)
):
    # Perform numerically stable vectorized division resistant to zero, near-zero, NaN, and inf
    is_series = isinstance(numerator, pd.Series) or isinstance(denominator, pd.Series)
    idx = numerator.index if isinstance(numerator, pd.Series) else (denominator.index if isinstance(denominator, pd.Series) else None)
    name = numerator.name if isinstance(numerator, pd.Series) else None
    
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    
    # Broadcast scalar shapes
    if num.ndim == 0 and den.ndim == 0:
        if np.isnan(num) or np.isnan(den) or abs(den) <= eps:
            val = fill_value
        else:
            val = num / den
            if np.isinf(val) or np.isnan(val):
                val = fill_value
            c_min, c_max = clip_bounds
            if c_min is not None or c_max is not None:
                val = np.clip(val, c_min, c_max)
        return float(val)
        
    num, den = np.broadcast_arrays(num, den)
    result = np.full_like(num, fill_value=fill_value, dtype=float)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        valid_mask = (~np.isnan(num)) & (~np.isnan(den)) & (np.abs(den) > eps)
        result[valid_mask] = num[valid_mask] / den[valid_mask]
        result[np.isinf(result) | np.isnan(result)] = fill_value
        
        c_min, c_max = clip_bounds
        if c_min is not None or c_max is not None:
            result = np.clip(result, a_min=c_min, a_max=c_max)
            
    if is_series and idx is not None:
        return pd.Series(result, index=idx, name=name)
    return result

# Comprehensive Unit Test Suite
def test_safe_divide():
    # Verify safe_divide across boundary edge cases
    print("Executing safe_divide Unit Test Suite...")
    
    # Test 1: Standard division
    assert safe_divide(10.0, 2.0) == 5.0, "Failed normal division"
    
    # Test 2: Exact zero denominator
    assert safe_divide(10.0, 0.0, fill_value=0.0) == 0.0, "Failed zero denominator"
    
    # Test 3: Near-zero epsilon threshold
    assert safe_divide(10.0, 1e-9, fill_value=-1.0, eps=1e-7) == -1.0, "Failed epsilon guard"
    
    # Test 4: NaN inputs
    assert safe_divide(np.nan, 5.0, fill_value=0.0) == 0.0, "Failed NaN numerator"
    assert safe_divide(5.0, np.nan, fill_value=0.0) == 0.0, "Failed NaN denominator"
    
    # Test 5: Vectorized series with clipping
    num_s = pd.Series([100.0, 50.0, 0.0, 10.0])
    den_s = pd.Series([10.0, 0.0, 5.0, 0.1])
    res_s = safe_divide(num_s, den_s, fill_value=0.0, clip_bounds=(0.0, 20.0))
    
    expected = pd.Series([10.0, 0.0, 0.0, 20.0])  # 10/0.1=100 clipped to 20
    np.testing.assert_allclose(res_s.values, expected.values, atol=1e-5)
    
    print("ALL UNIT TESTS PASSED: safe_divide is verified production-ready.")

test_safe_divide()
"""))

    # -------------------------------------------------------------------------
    # CELL 19: Section 12 — Reciprocal Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 12. Reciprocal Features ($1 / x$)

A reciprocal transformation maps a variable to its mathematical inverse:
$$f(x) = \frac{1}{x + c}$$

### When Does a Reciprocal Make Physical / Domain Sense?
* **Rate vs. Time Duals**:
  * In operations: Frequency ($\frac{\text{events}}{\text{month}}$) $\leftrightarrow$ Interval ($\frac{\text{months}}{\text{event}}$).
  * In finance: Yield $\leftrightarrow$ Price multiple.
  * In physics: Resistance $\leftrightarrow$ Conductance.
* **Nonlinear Risk Amplification**:
  * If credit score $S$ represents solvency, $\frac{1}{S}$ grows exponentially as $S \to 300$, linearizing default odds.
  * Inverse transaction frequency: $\frac{1}{\text{num\_transactions} + 1}$ measures customer dormancy.

### Pitfalls to Avoid:
* Inverting features that cross zero or have high variance near zero causes hyper-extreme values. Always add an offset $c$ or apply clipping!
"""))

    # -------------------------------------------------------------------------
    # CELL 20: Section 13, 14 & 15 — Square, Cubic & Root Features
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 13. Square Features, 14. Cubic Features & 15. Root Features

### 13. Square Features ($x^2$)
Allows linear algorithms to fit a quadratic parabola:
$$y = \beta_0 + \beta_1 x + \beta_2 x^2$$
* **Turning Point**: The vertex occurs at $x^* = -\frac{\beta_1}{2 \beta_2}$.
* **Domain Use Case**: Age vs. default risk. Risk is elevated for young borrowers (under 25), drops in prime career years (35–55), and rises again in retirement. A linear model cannot capture this without $x^2$.

---

### 14. Cubic Features ($x^3$)
$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3$$
* Allows an S-shaped inflection curve.
* **Risk**: Scales explode rapidly ($1000^3 = 10^9$), triggering numerical instability in gradient descent. Regularization and scaling are mandatory.

---

### 15. Root Features ($\sqrt{x}$, $\sqrt[3]{x}$)
* **Variance Stabilizer**: For Poisson-distributed count features ($\text{Var}(x) = \mu$), the square root $\sqrt{x}$ achieves constant variance $\sigma^2 \approx 0.25$ (Anscombe transform).
* **Outlier Compression**: Roots compress high values without collapsing the lower boundary into negative infinity (as $\ln(0)$ does).
"""))

    # -------------------------------------------------------------------------
    # CELL 21: Code Implementing Ratios, Reciprocals, Powers & Roots
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Engineering Ratios, Reciprocals, Powers, and Roots
def engineer_ratios_powers_roots(df: pd.DataFrame) -> pd.DataFrame:
    # Generate proportional, reciprocal, polynomial, and root features
    feats = pd.DataFrame(index=df.index)
    
    # 1. Financial Solvency Ratios
    feats['debt_to_income_ratio'] = safe_divide(df['debt'], df['annual_income'], fill_value=0.0, clip_bounds=(0.0, 10.0))
    feats['loan_to_income_ratio'] = safe_divide(df['loan_amount'], df['annual_income'], fill_value=0.0, clip_bounds=(0.0, 10.0))
    feats['spend_to_income_ratio'] = safe_divide(df['monthly_spend'], df['monthly_income'], fill_value=0.0, clip_bounds=(0.0, 5.0))
    feats['balance_to_debt_ratio'] = safe_divide(df['account_balance'], df['debt'], fill_value=0.0, clip_bounds=(0.0, 20.0))
    
    # 2. Percentage Capacity Features (0 to 100%)
    feats['spend_pct_of_income'] = safe_divide(df['monthly_spend'] * 12.0, df['annual_income'], fill_value=0.0, clip_bounds=(0.0, 300.0)) * 100.0
    feats['debt_pct_of_income'] = safe_divide(df['debt'], df['annual_income'], fill_value=0.0, clip_bounds=(0.0, 500.0)) * 100.0
    
    # 3. Reciprocal Features
    feats['inverse_credit_score'] = safe_divide(1000.0, df['credit_score'], fill_value=0.0, clip_bounds=(1.0, 4.0))
    feats['dormancy_period_months'] = safe_divide(1.0, df['num_transactions'] + 1.0, fill_value=1.0, clip_bounds=(0.0, 1.0))
    
    # 4. Square & Cubic Features
    feats['age_squared'] = (df['age'] / 10.0) ** 2  # Scaled by 10 to keep numerical scale stable
    feats['credit_score_squared'] = (df['credit_score'] / 100.0) ** 2
    feats['debt_to_income_squared'] = feats['debt_to_income_ratio'] ** 2
    feats['credit_score_cubic'] = (df['credit_score'] / 100.0) ** 3
    
    # 5. Root Features
    feats['sqrt_income'] = np.sqrt(np.maximum(df['annual_income'], 0.0))
    feats['sqrt_debt'] = np.sqrt(np.maximum(df['debt'], 0.0))
    feats['sqrt_transactions'] = np.sqrt(np.maximum(df['num_transactions'], 0.0))
    feats['cbrt_balance'] = np.cbrt(np.maximum(df['account_balance'], 0.0))
    
    return feats

df_rpr_sample = engineer_ratios_powers_roots(df_master.head(5))
print("Engineered Ratios, Powers & Roots (Sample Columns):")
print(df_rpr_sample[['debt_to_income_ratio', 'spend_to_income_ratio', 'inverse_credit_score', 'age_squared', 'sqrt_debt']].to_string())
"""))

    return cells
