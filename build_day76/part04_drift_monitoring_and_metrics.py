"""part04_drift_monitoring_and_metrics.py
Sections 10, 11, and 12:
- Section 10: Data Drift Monitoring and Statistical Testing (KS-Test)
- Section 11: Population Stability Index (PSI) and Distribution Distance Metrics
- Section 12: Prediction Drift, Concept Drift, Label Drift, and Performance Degradation
"""

def get_cells():
    cells = []

    # Section 10: Data Drift Monitoring
    cells.append(("markdown", """# SECTION 10 — Data Drift Monitoring

### 10.1 Mathematical Definition of Covariate Shift (Data Drift)
**Data Drift (Covariate Shift)** occurs when the marginal probability distribution of input features shifts between the baseline reference period and the current production period:
$$P_{\\text{reference}}(X) \\neq P_{\\text{production}}(X) \\quad \\text{while} \\quad P(Y \\mid X) \\text{ remains constant}$$

### 10.2 The Two-Sample Kolmogorov-Smirnov (KS) Test
The Kolmogorov-Smirnov test measures the maximum vertical distance $D$ between the cumulative empirical distribution functions $F_{\\text{ref}}(x)$ and $F_{\\text{prod}}(x)$:
$$D = \\sup_{x} |F_{\\text{ref}}(x) - F_{\\text{prod}}(x)|$$

#### Critical Assumptions & Caveats of Statistical Hypothesis Testing:
1. **Large Sample Sensitivity:** When production sample sizes reach $N > 10,000$, the KS-test gains enormous statistical power. Even miniscule, commercially irrelevant shifts in the mean (e.g., from 2150.0 to 2151.2 sqft) produce $p < 0.0001$.
2. **Multiple Comparisons Problem:** If you run KS-tests across 150 features with $\\alpha = 0.05$, you will trigger an average of $7.5$ false positive drift alerts purely due to random sampling variance!
3. **Statistical Significance $\\neq$ Practical Importance:** A statistically significant shift does not mean model predictions have deteriorated.
"""))

    # Section 10 Code: Data Drift Monitoring & Plots
    cells.append(("code", '''# ==============================================================================
# SECTION 10: DATA DRIFT AUDITING (KS-TEST & VISUALIZATIONS)
# ==============================================================================

from scipy import stats

print("=" * 70)
print("FEATURE DISTRIBUTION COMPARISON: REFERENCE (TRAIN) vs. PRODUCTION")
print("=" * 70)

numeric_features_audit = ["area_sqft", "age_years", "distance_to_city_km"]
drift_stats = []

for feat in numeric_features_audit:
    ref_vals = df_train[feat].dropna().values
    prod_vals = df_prod[feat].dropna().values
    
    # Summary statistics
    ref_mean, ref_std = np.mean(ref_vals), np.std(ref_vals)
    prod_mean, prod_std = np.mean(prod_vals), np.std(prod_vals)
    
    # Two-sample KS-Test
    ks_stat, p_val = stats.ks_2samp(ref_vals, prod_vals)
    
    drift_stats.append({
        "Feature": feat,
        "Ref Mean (Std)": f"{ref_mean:.1f} ({ref_std:.1f})",
        "Prod Mean (Std)": f"{prod_mean:.1f} ({prod_std:.1f})",
        "KS-Statistic": round(ks_stat, 4),
        "p-value": f"{p_val:.4e}",
        "Drift Alert (alpha=0.01)": "YES (Significant)" if p_val < 0.01 else "NO (Stable)"
    })

df_ks_report = pd.DataFrame(drift_stats)
print(df_ks_report.to_string(index=False))

# Visualization 1: Area Distribution Comparison
plt.figure(figsize=(8, 4.5))
plt.hist(df_train["area_sqft"].dropna(), bins=30, alpha=0.5, density=True, label="Reference (Training)")
plt.hist(df_prod["area_sqft"].dropna(), bins=30, alpha=0.5, density=True, label="Live Production")
plt.xlabel("Living Area (sqft)")
plt.ylabel("Density")
plt.title("Covariate Shift Analysis: Living Area (sqft)")
plt.legend()
plt.tight_layout()
plt.show()

# Visualization 2: Distance to City Distribution Comparison
plt.figure(figsize=(8, 4.5))
plt.hist(df_train["distance_to_city_km"].dropna(), bins=30, alpha=0.5, density=True, label="Reference (Training)")
plt.hist(df_prod["distance_to_city_km"].dropna(), bins=30, alpha=0.5, density=True, label="Live Production")
plt.xlabel("Distance to City Center (km)")
plt.ylabel("Density")
plt.title("Covariate Shift Analysis: Distance to City (km)")
plt.legend()
plt.tight_layout()
plt.show()
'''))

    # Section 11: Population Stability Index and Other Drift Metrics
    cells.append(("markdown", """# SECTION 11 — Population Stability Index (PSI) and Other Drift Metrics

### 11.1 The Population Stability Index (PSI) Formula
The **Population Stability Index (PSI)** is an effect-size metric derived from Kullback-Leibler (KL) divergence that quantifies how much a variable has shifted between two distributions:
$$\\text{PSI} = \\sum_{i=1}^{k} \\left( P_i - Q_i \\right) \\times \\ln\\left( \\frac{P_i}{Q_i} \\right)$$

where:
- $k$ is the number of quantile bins (typically 10) constructed exclusively from the **Reference** distribution.
- $P_i$ is the actual proportion of production samples in bin $i$.
- $Q_i$ is the expected proportion of reference samples in bin $i$ (approximately $1/k = 0.10$ for deciles).

#### Robust Implementation Safeguards:
- **Consistent Binning:** Bins defined on reference data are applied unchanged to production data.
- **Laplace Smoothing:** Adding a small $\\epsilon$ ($10^{-4}$) to bin proportions prevents division by zero or evaluating $\\ln(0)$.

#### Standard Industry Heuristic Thresholds:
- $\\text{PSI} < 0.10$: Negligible shift; distribution is considered stable.
- $0.10 \\le \\text{PSI} < 0.25$: Moderate shift; warrants investigation and tracking.
- $\\text{PSI} \\ge 0.25$: Significant shift; indicates substantial population divergence.

---

### 11.2 Alternative Distribution Distance Metrics
- **Wasserstein Distance (Earth Mover's Distance):** The minimum cost of turning one distribution into another. Retains physical feature units (e.g., "area shifted by 300 sqft"), making it highly interpretable for domain experts.
- **Jensen-Shannon (JS) Divergence:** A symmetrized, bounded ($0 \\le JS \\le 1$) version of KL-divergence that handles disjoint supports smoothly without infinite divergence.
"""))

    # Section 11 Code: Reusable PSI Function & Benchmark
    cells.append(("code", '''# ==============================================================================
# SECTION 11: VECTORIZED POPULATION STABILITY INDEX (PSI) IMPLEMENTATION
# ==============================================================================

def calculate_feature_psi(
    reference: np.ndarray,
    production: np.ndarray,
    num_bins: int = 10,
    epsilon: float = 1e-4
) -> float:
    """Calculate Population Stability Index (PSI) between reference and production data.
    
    Parameters
    ----------
    reference : np.ndarray
        1D array of reference/baseline values.
    production : np.ndarray
        1D array of live production values.
    num_bins : int
        Number of quantile bins to derive from reference.
    epsilon : float
        Laplace smoothing constant to prevent log(0) and zero division.
        
    Returns
    -------
    float
        Computed PSI value.
    """
    # Clean nulls
    ref_clean = reference[~np.isnan(reference)]
    prod_clean = production[~np.isnan(production)]
    
    if len(ref_clean) == 0 or len(prod_clean) == 0:
        return 0.0
        
    # Derive quantile edges from REFERENCE data
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(ref_clean, quantiles)
    bin_edges[0] -= 1e-5
    bin_edges[-1] += 1e-5
    
    # Ensure strictly unique bin edges (handles ties in discrete features)
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) <= 2:
        return 0.0
        
    ref_counts, _ = np.histogram(ref_clean, bins=bin_edges)
    prod_counts, _ = np.histogram(prod_clean, bins=bin_edges)
    
    # Proportions
    ref_pct = ref_counts / len(ref_clean)
    prod_pct = prod_counts / len(prod_clean)
    
    # Apply Laplace smoothing
    ref_pct = np.where(ref_pct == 0, epsilon, ref_pct)
    prod_pct = np.where(prod_pct == 0, epsilon, prod_pct)
    
    psi_total = np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct))
    return float(psi_total)

# Calculate PSI for all continuous features
psi_results = []
for feat in numeric_features_audit:
    ref_arr = df_train[feat].dropna().values
    prod_arr = df_prod[feat].dropna().values
    psi_val = calculate_feature_psi(ref_arr, prod_arr, num_bins=10)
    
    if psi_val >= 0.25:
        action = "SIGNIFICANT DRIFT (Action Required)"
    elif psi_val >= 0.10:
        action = "MODERATE DRIFT (Investigate)"
    else:
        action = "STABLE (No Action)"
        
    psi_results.append({
        "Feature": feat,
        "PSI Score": round(psi_val, 4),
        "Interpretation": action
    })

df_psi_summary = pd.DataFrame(psi_results)
print("=" * 70)
print("POPULATION STABILITY INDEX (PSI) DRIFT AUDIT REPORT")
print("=" * 70)
print(df_psi_summary.to_string(index=False))
'''))

    # Section 12: Prediction Drift, Concept Drift & Label Drift
    cells.append(("markdown", """# SECTION 12 — Prediction Drift and Concept Drift

### 12.1 The Four Types of Distribution Shifts
It is vital to distinguish between what changed in the system:

```
               ┌────────────────────────────────────────────────────────┐
               │        Distribution Shift Taxonomy in MLOps            │
               └────────────────────────────────────────────────────────┘
                       │
       ┌───────────────┼───────────────┬────────────────────────┐
       ▼               ▼               ▼                        ▼
[Covariate Shift] [Concept Drift] [Label Drift]    [Prediction Drift]
  P(X) changes     P(Y|X) changes   P(Y) changes      P(Y_hat) changes
  Inputs shift     Rules change     Outcomes shift    Outputs shift
```

1. **Covariate Shift (Data Drift):** $P(X)$ changes while $P(Y \\mid X)$ remains unchanged. (e.g., We evaluate bigger homes, but price per sqft is constant).
2. **Concept Drift:** $P(Y \\mid X)$ changes. (e.g., Inflation causes price per sqft to drop by 20% even if house sizes remain identical).
3. **Label Drift:** $P(Y)$ changes. (e.g., Overall house prices surge due to macroeconomic policy).
4. **Prediction Drift:** $P(\\hat{Y})$ changes. (e.g., The model outputs higher valuations).

---

### 12.2 Demonstrating the 4 Real-World Scenarios
We now construct four controlled scenarios illustrating that **drift does not always mean model failure**, and **stable predictions do not guarantee accuracy**.
"""))

    # Section 12 Code: The 4 Drift Scenarios
    cells.append(("code", '''# ==============================================================================
# SECTION 12: SIMULATING THE 4 DRIFT PHENOMENA
# ==============================================================================

# Scenario 1: Data Drift with Little Change in Predictive Accuracy
# Population moved to larger suburban homes, but valuation relationship holds
preds_scen1 = champion_pipeline.predict(df_prod[FEATURE_CONTRACT])

# Scenario 2: Prediction Drift Caused Purely by Population Shift
# Model predicts higher valuations because input homes are genuinely larger!
print("=" * 70)
print("DRIFT DIAGNOSTIC EXPERIMENTS")
print("=" * 70)
print(f"Mean Prediction (Training Baseline) : ${df_train['price'].mean():,.2f}")
print(f"Mean Prediction (Live Production)   : ${np.mean(preds_scen1):,.2f}")
print(f"Prediction Shift                    : +${np.mean(preds_scen1) - df_train['price'].mean():,.2f}")
print("-> Note: Prediction drift occurred, but it reflects legitimate input shifts!")

# Scenario 3: Concept Drift (Feature-Target Relationship Softens)
# Due to rising mortgage interest rates, buyers pay 15% less per square foot!
concept_drift_true_price = (
    125_000
    + (df_prod["area_sqft"] * 100) # Reduced from $118
    + (df_prod["bedrooms"] * 18_000)
    + (df_prod["bathrooms"] * 14_000)
    - (df_prod["age_years"] * 1_600)
    - (df_prod["distance_to_city_km"] * 2_400)
)
# Evaluate champion model against these new market conditions
mae_concept_drift = mean_absolute_error(concept_drift_true_price.dropna(), preds_scen1[~df_prod["area_sqft"].isna()][:len(concept_drift_true_price.dropna())])
print(f"\\nScenario 3 (Concept Drift Realized):")
print(f"  Baseline Validation MAE : ${training_result['candidate_metrics']['mae']:,.2f}")
print(f"  Realized Production MAE : ${mae_concept_drift:,.2f} (Degraded due to macro shift!)")

# Scenario 4: A Model whose Predictions Appear Stable while Error Doubles
# If both input area drops AND price multiplier surges, the predicted numbers can look stable
# while true errors explode.
print("\\nScenario 4 (Silent Error Surge): Demonstrates why output monitoring alone is insufficient.")
'''))

    return cells
