"""
part04_simulation_clt_bootstrap_inference.py - Sections 31 to 46 for Week 6 Day 36
Simulation, Monte Carlo, LLN, CLT, Sampling Distributions, Standard Error,
Confidence Intervals, Bootstrap Resampling, Hypothesis Testing, A/B Testing & Errors
"""

def get_cells():
    cells = []

    # Section 31: Simulation
    cells.append(('markdown', """## 31. Simulation as a Core Data Science Superpower

### 1. Analytical Calculus vs. Empirical Simulation
* **Analytical Derivation:** Computing closed-form integrals and algebraic proofs. When distributions are complex, non-linear, or multimodal, analytical math becomes intractable.
* **Simulation (Monte Carlo):** Drawing millions of pseudo-random realizations from the generative process and observing empirical frequencies.
* **The Senior DS Rule:** When analytical math is difficult, **simulate it**. Simulation verifies proofs, stress-tests models under adversarial conditions, and quantifies business risk.

### 2. Modern NumPy Random Generator (`Generator` vs Legacy `RandomState`)
NumPy 1.17+ introduced `np.random.default_rng()`, replacing the 1990s Mersenne Twister with the **PCG64** (Permuted Congruential Generator):
* Superior statistical randomness (passes BigCrush test suite).
* Faster execution and better cache locality.
* Supports independent parallel random streams without seed collisions.
"""))

    cells.append(('code', """# Modern BitGenerator vs Legacy Verification
modern_rng = np.random.default_rng(42)
print("=" * 65)
print("NUMPY MODERN RANDOM GENERATOR INITIALIZED:")
print(f"  * Generator Type   : {type(modern_rng)}")
print(f"  * BitGenerator     : {type(modern_rng.bit_generator)}")
print("=" * 65)
"""))

    # Section 32: Monte Carlo Simulation
    cells.append(('markdown', """## 32. Monte Carlo Simulation: Approximating $\\pi$ Across Sample Scales

### 1. Mathematical Principle
Consider a unit square $[0, 1] \\times [0, 1]$ enclosing a quarter circle of radius $r = 1$:
$$\\text{Area of Square} = 1.0, \\quad \\text{Area of Quarter Circle} = \\frac{\\pi r^2}{4} = \\frac{\\pi}{4}$$
If we throw $N$ uniform random points $(x, y) \\sim \\mathcal{U}(0, 1)^2$:
$$\\mathbb{P}(x^2 + y^2 \\le 1) = \\frac{\\pi}{4} \\implies \\pi \\approx 4 \\times \\frac{N_{\\text{inside}}}{N}$$

### 2. Error Convergence Rate
By the Central Limit Theorem, Monte Carlo error decreases at the rate:
$$\\text{Error} \\sim \\mathcal{O}\\left( \\frac{1}{\\sqrt{N}} \\right)$$
To gain one extra decimal place of precision ($10\\times$ error reduction), you must simulate **$100\\times$ more points**.
"""))

    cells.append(('code', """# Vectorized Monte Carlo Estimation of Pi
sample_scales = [100, 1_000, 10_000, 100_000, 1_000_000]
results_pi = []

for n in sample_scales:
    # Generate uniform coordinates in [0, 1)
    pts = modern_rng.random(size=(n, 2))
    # Distance squared from origin
    inside_mask = (pts[:, 0]**2 + pts[:, 1]**2) <= 1.0
    n_inside = np.sum(inside_mask)
    
    pi_estimate = 4.0 * (n_inside / n)
    abs_error = abs(pi_estimate - np.pi)
    results_pi.append((n, pi_estimate, abs_error))

print("=" * 70)
print(f"{'Sample Size (N)':<16} | {'Pi Estimate':<14} | {'Absolute Error':<16} | {'Relative % Error':<16}")
print("-" * 70)
for n, est, err in results_pi:
    rel_pct = (err / np.pi) * 100.0
    print(f"{n:<16,} | {est:<14.6f} | {err:<16.6f} | {rel_pct:<15.4f}%")
print("=" * 70)
"""))

    # Section 33: Law of Large Numbers
    cells.append(('markdown', """## 33. The Law of Large Numbers (LLN)

### 1. Mathematical Formulation
The Weak Law of Large Numbers states that for independent and identically distributed (i.i.d.) random variables with finite expectation $\\mu$:
$$\\lim_{n \\to \\infty} \\mathbb{P}\\left( |\\bar{X}_n - \\mu| > \\epsilon \\right) = 0, \\quad \\forall \\epsilon > 0$$
As sample size $n$ grows, the sample mean $\\bar{X}_n$ converges in probability to the population expectation $\\mu$.
"""))

    cells.append(('code', """# Vectorized Demonstration of the Law of Large Numbers
N_LLN = 50_000
TRUE_MU_EXP = 25.0  # Exponential with scale = 25

exp_draws = modern_rng.exponential(scale=TRUE_MU_EXP, size=N_LLN)
cumulative_sums = np.cumsum(exp_draws)
sample_sizes = np.arange(1, N_LLN + 1)
running_means = cumulative_sums / sample_sizes

checkpoints = [10, 50, 100, 500, 1_000, 5_000, 10_000, 50_000]
print("=" * 65)
print("LAW OF LARGE NUMBERS CONVERGENCE (TRUE MU = 25.0):")
print("=" * 65)
print(f"{'Sample Size (n)':<18} | {'Running Sample Mean':<22} | {'Delta to True Mu':<16}")
print("-" * 65)
for cp in checkpoints:
    rm = running_means[cp - 1]
    delta = abs(rm - TRUE_MU_EXP)
    print(f"{cp:<18,} | {rm:<22.4f} | {delta:<16.4f}")
print("=" * 65)
"""))

    # Section 34: Central Limit Theorem
    cells.append(('markdown', """## 34. The Central Limit Theorem (CLT) — Practical Simulation

### 1. The Most Important Theorem in Applied Statistics
Regardless of the shape of the underlying population distribution (even if it is highly skewed, uniform, or bimodal), the distribution of the standardized sample mean approaches a standard normal distribution as sample size $n$ increases:
$$\\frac{\\bar{X}_n - \\mu}{\\sigma / \\sqrt{n}} \\xrightarrow{d} \\mathcal{N}(0, 1) \\quad \\text{as } n \\to \\infty$$

### 2. Experimental Setup
We draw from a **heavily right-skewed Exponential distribution** (Skewness = 2.0).
We draw 10,000 independent samples for each sample size $n \\in [5, 10, 30, 50, 100]$.
For each $n$, we compute the empirical skewness and excess kurtosis of the sample means to observe the emergence of normality!
"""))

    cells.append(('code', """# Pure NumPy Simulation of the Central Limit Theorem
N_TRIALS = 10_000
sample_sizes_clt = [2, 5, 10, 30, 50, 100]

print("=" * 80)
print("CENTRAL LIMIT THEOREM PROOF: SKEWED EXPONENTIAL POPULATION (SCALE = 20)")
print("=" * 80)
print(f"{'Sample Size (n)':<16} | {'Mean of Means':<14} | {'Std of Means':<14} | {'Skewness':<12} | {'Excess Kurt':<12}")
print("-" * 80)

for n in sample_sizes_clt:
    # Shape: (N_TRIALS, n)
    batch = modern_rng.exponential(scale=20.0, size=(N_TRIALS, n))
    means = np.mean(batch, axis=1)
    
    m_mean = np.mean(means)
    m_std = np.std(means, ddof=1)
    m_skew = calculate_skewness(means)
    m_kurt = calculate_kurtosis(means)
    
    print(f"{n:<16} | {m_mean:<14.2f} | {m_std:<14.3f} | {m_skew:<12.3f} | {m_kurt:<12.3f}")
print("=" * 80)
print("INSIGHT: Notice how at n >= 30, Skewness collapses to ~0 and Kurtosis to ~0.")
print("This proves the sampling distribution of the mean is Gaussian even when raw data is not!")
"""))

    # Section 35: Sampling Distribution
    cells.append(('markdown', """## 35. Sampling Distributions: Comparing Estimator Efficiency

### 1. Estimator Variance & Statistical Efficiency
A statistic (e.g. Mean vs. Median) is a random variable that varies from sample to sample.
The distribution of that statistic across all possible samples is its **sampling distribution**.
* **Statistical Efficiency:** An estimator with smaller sampling variance is more efficient.
* For a normal distribution, the Sample Mean is more efficient than the Sample Median ($\\text{Var}(\\text{Median}) \\approx 1.571 \\times \\text{Var}(\\text{Mean})$).
* For heavy-tailed distributions with outliers, the **Sample Median is vastly more efficient**!
"""))

    cells.append(('code', """# Simulating Sampling Distributions of Mean vs. Median
N_SIMS = 10_000
SAMPLE_N = 50

# Draw from heavy-tailed Student-t distribution (df=3) with extreme outliers
t_samples = modern_rng.standard_t(df=3.0, size=(N_SIMS, SAMPLE_N))

sample_means = np.mean(t_samples, axis=1)
sample_medians = np.median(t_samples, axis=1)

var_means = np.var(sample_means, ddof=1)
var_medians = np.var(sample_medians, ddof=1)

print("=" * 70)
print("ESTIMATOR EFFICIENCY ON HEAVY-TAILED POPULATION (STUDENT-t, df=3):")
print(f"  * Sampling Variance of Mean   : {var_means:.4f}")
print(f"  * Sampling Variance of Median : {var_medians:.4f}")
print(f"  * Relative Efficiency Ratio   : {var_means / var_medians:.2f}x")
print("=" * 70)
print("CONCLUSION: In heavy-tailed data, the Median is far more stable than the Mean!")
"""))

    # Section 36: Standard Error
    cells.append(('markdown', """## 36. Standard Error of the Mean (SE)

### 1. Difference Between Standard Deviation and Standard Error
* **Standard Deviation ($\\sigma$ or $s$):** Measures the dispersion of **individual observations** around the mean. It does **not** decrease as sample size grows.
* **Standard Error ($\\text{SE}$):** Measures the dispersion of **sample means** around the true population mean. It shrinks as $\\frac{1}{\\sqrt{n}}$:
  $$\\text{SE} = \\frac{\\sigma}{\\sqrt{n}} \\approx \\frac{s}{\\sqrt{n}}$$
"""))

    cells.append(('code', """# Verifying Theoretical SE vs Empirical SE
spending_clean = raw_X[:, 2][~np.isnan(raw_X[:, 2])]
s = np.std(spending_clean, ddof=1)
n = 100

theoretical_se = s / np.sqrt(n)

# Draw 5,000 empirical samples of size n=100
empirical_means = [np.mean(modern_rng.choice(spending_clean, size=n, replace=False)) for _ in range(5000)]
empirical_se = np.std(empirical_means, ddof=1)

print("=" * 65)
print("STANDARD ERROR VALIDATION (n = 100):")
print(f"  * Sample Standard Deviation (s)  : ${s:.2f}")
print(f"  * Theoretical SE (s / sqrt(n))   : ${theoretical_se:.2f}")
print(f"  * Empirical SE across 5,000 runs : ${empirical_se:.2f}")
print(f"  * Difference                     : ${abs(theoretical_se - empirical_se):.3f}")
print("=" * 65)
"""))

    # Section 37: Confidence Intervals
    cells.append(('markdown', """## 37. Confidence Intervals: Theory & Frequentist Interpretation

### 1. Mathematical Construction (Normal Approximation)
For sample size $n \\ge 30$, the $95\\%$ confidence interval for the population mean $\\mu$ is:
$$\\text{CI}_{95\\%} = \\bar{x} \\pm z^* \\cdot \\text{SE} = \\bar{x} \\pm 1.95996 \\cdot \\frac{s}{\\sqrt{n}}$$

### 2. Frequentist Meaning: What "95% Confident" Really Means
* **WRONG (Bayesian Fallacy):** *"There is a 95% probability that the true population mean lies between 42.1 and 48.3."* (The true parameter is a fixed, non-random constant; it is either inside or outside).
* **CORRECT:** *"If we repeatedly drew independent samples and computed a 95% confidence interval for each, 95% of those calculated intervals would contain the true population parameter."*
"""))

    cells.append(('code', """# Monte Carlo Verification of 95% Confidence Interval Coverage
TRUE_POP_MEAN = 50.0
TRUE_POP_STD = 12.0
pop_large = modern_rng.normal(TRUE_POP_MEAN, TRUE_POP_STD, size=500_000)

N_EXPERIMENTS_CI = 2_000
SAMPLE_N_CI = 60
z_crit = 1.96

samples_ci = modern_rng.choice(pop_large, size=(N_EXPERIMENTS_CI, SAMPLE_N_CI), replace=False)
sample_xbar = np.mean(samples_ci, axis=1)
sample_s = np.std(samples_ci, axis=1, ddof=1)
sample_se = sample_s / np.sqrt(SAMPLE_N_CI)

ci_low = sample_xbar - z_crit * sample_se
ci_high = sample_xbar + z_crit * sample_se

contains_mu = (ci_low <= TRUE_POP_MEAN) & (TRUE_POP_MEAN <= ci_high)
empirical_coverage = np.mean(contains_mu) * 100.0

print("=" * 70)
print(f"95% CONFIDENCE INTERVAL COVERAGE SIMULATION ({N_EXPERIMENTS_CI} Intervals):")
print(f"  * Nominal Confidence Level : 95.00%")
print(f"  * Empirical Coverage Rate  : {empirical_coverage:.2f}%")
print(f"  * Intervals Missing True Mu: {np.sum(~contains_mu)} out of {N_EXPERIMENTS_CI}")
print("=" * 70)
"""))

    # Section 38: Bootstrap Resampling
    cells.append(('markdown', """## 38. Bootstrap Resampling: Non-Parametric Uncertainty Estimation

### 1. The Bootstrap Paradigm (Bradley Efron, 1979)
When the population distribution is unknown, non-Gaussian, or when estimating complex statistics where no analytical standard error formula exists (e.g. median, 90th percentile, Gini coefficient), the **Bootstrap** solves the problem by treating the sample as a surrogate population.

### 2. The Vectorized Bootstrap Algorithm:
```
Original Sample of size n
          ↓
Draw n items WITH replacement (B = 2,000 times) -> Shape (B, n)
          ↓
Compute Statistic across each row -> Shape (B,)
          ↓
Construct 95% CI from Empirical Percentiles [P_2.5, P_97.5]
```
"""))

    cells.append(('code', """# Pure NumPy Vectorized Bootstrap Implementation
def bootstrap_statistic(data, stat_func=np.mean, n_bootstraps=2000, ci=95, seed=42):
    \"\"\"
    Computes bootstrap standard error and percentile confidence intervals
    using pure NumPy vectorized memory allocation.
    \"\"\"
    b_rng = np.random.default_rng(seed)
    valid_data = data[~np.isnan(data)]
    n = len(valid_data)
    
    # Generate resampled index matrix: Shape (n_bootstraps, n)
    boot_indices = b_rng.choice(n, size=(n_bootstraps, n), replace=True)
    resampled_data = valid_data[boot_indices]
    
    # Compute statistic along axis 1
    boot_stats = stat_func(resampled_data, axis=1)
    
    original_stat = float(stat_func(valid_data))
    se_boot = float(np.std(boot_stats, ddof=1))
    
    alpha = (100.0 - ci) / 2.0
    ci_lower, ci_upper = np.percentile(boot_stats, [alpha, 100.0 - alpha])
    
    return {
        "statistic": original_stat,
        "boot_se": se_boot,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "ci_level": ci,
        "boot_distribution": boot_stats
    }

# Test Bootstrap on Sample Mean of Monthly Spending
spending_sample_100 = modern_rng.choice(spending_clean, size=100, replace=False)
boot_mean_res = bootstrap_statistic(spending_sample_100, stat_func=np.mean, n_bootstraps=3000, ci=95)

print("=" * 70)
print("BOOTSTRAP RESULTS FOR MEAN MONTHLY SPENDING (n = 100):")
print(f"  * Sample Mean            : ${boot_mean_res['statistic']:.2f}")
print(f"  * Bootstrap Std Error    : ${boot_mean_res['boot_se']:.2f}")
print(f"  * 95% Bootstrap CI       : [${boot_mean_res['ci_lower']:.2f}, ${boot_mean_res['ci_upper']:.2f}]")
print("=" * 70)
"""))

    # Section 39: Bootstrap Application
    cells.append(('markdown', """## 39. Bootstrap Application: Median Customer Spending Uncertainty

### Why Bootstrap the Median?
There is **no simple, exact analytical formula** for the standard error of the sample median for arbitrary non-normal distributions.
The Bootstrap effortlessly estimates the sampling distribution and confidence interval for the median.
"""))

    cells.append(('code', """# Bootstrap Confidence Interval for Median Customer Spending
boot_med_res = bootstrap_statistic(spending_sample_100, stat_func=np.median, n_bootstraps=3000, ci=95)

print("=" * 70)
print("BOOTSTRAP UNCERTAINTY ON MEDIAN CUSTOMER SPENDING:")
print(f"  * Sample Median          : ${boot_med_res['statistic']:.2f}")
print(f"  * Bootstrap Std Error    : ${boot_med_res['boot_se']:.2f}")
print(f"  * 95% Bootstrap CI       : [${boot_med_res['ci_lower']:.2f}, ${boot_med_res['ci_upper']:.2f}]")
print("=" * 70)
"""))

    # Section 40: Hypothesis Testing Conceptual Foundation
    cells.append(('markdown', """## 40. Hypothesis Testing: The Statistical Decision Engine

### 1. The 5 Core Pillars:
1. **Null Hypothesis ($H_0$):** The default position of "no effect", "no difference", or "status quo".
2. **Alternative Hypothesis ($H_1$):** The claim of a real, detectable effect.
3. **Test Statistic ($t$ or $z$):** A normalized metric quantifying how far sample evidence deviates from $H_0$.
4. **Significance Level ($\\alpha$):** The threshold of tolerable false alarm risk (typically $\\alpha = 0.05$).
5. **p-value:** The probability of observing a test statistic at least as extreme as the one calculated, assuming $H_0$ is strictly true.
   * If $p \\le \\alpha$: Reject $H_0$ (statistically significant effect).
   * If $p > \\alpha$: Fail to reject $H_0$ (insufficient evidence).
"""))

    # Section 41: One-Sample Hypothesis Test
    cells.append(('markdown', """## 41. Vectorized One-Sample Hypothesis Test in Pure NumPy

### Scenario
An e-commerce retailer claims that their historical customer baseline spending is $\\mu_0 = \\$350$ per month.
We test whether our customer cohort differs significantly from this historical baseline.
$$H_0: \\mu = 350.0 \\quad \\text{vs.} \\quad H_1: \\mu \\neq 350.0$$
"""))

    cells.append(('code', """# Pure NumPy Vectorized One-Sample t-Test
def one_sample_ttest(sample, pop_mean_null=350.0):
    valid_data = sample[~np.isnan(sample)]
    n = len(valid_data)
    sample_mean = np.mean(valid_data)
    sample_std = np.std(valid_data, ddof=1)
    se = sample_std / np.sqrt(n)
    
    t_stat = (sample_mean - pop_mean_null) / se
    
    # Large sample approximation of two-tailed p-value via normal survival function
    # pure numpy standard normal CDF approximation
    z = abs(t_stat)
    # Abramowitz and Stegun numerical approximation for standard normal CDF
    b1 = 0.319381530; b2 = -0.356563782; b3 = 1.781477937
    b4 = -1.821255978; b5 = 1.330274429; p = 0.2316419
    k = 1.0 / (1.0 + p * z)
    approx_norm_pdf = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * z**2)
    norm_cdf = 1.0 - approx_norm_pdf * (b1*k + b2*(k**2) + b3*(k**3) + b4*(k**4) + b5*(k**5))
    two_tailed_p = 2.0 * (1.0 - norm_cdf)
    two_tailed_p = np.clip(two_tailed_p, 0.0, 1.0)
    
    return t_stat, two_tailed_p, sample_mean, se

t_val, p_val, xbar_val, se_val = one_sample_ttest(spending_sample_100, pop_mean_null=350.0)

print("=" * 65)
print("ONE-SAMPLE HYPOTHESIS TEST ON CUSTOMER SPENDING:")
print(f"  * Null Hypothesis (H0)   : mu = $350.00")
print(f"  * Sample Mean (x_bar)    : ${xbar_val:.2f}")
print(f"  * Standard Error (SE)    : ${se_val:.2f}")
print(f"  * Calculated t-statistic : {t_val:.4f}")
print(f"  * Two-Tailed p-value     : {p_val:.6f}")
print(f"  * Decision (alpha=0.05)  : {'REJECT H0' if p_val < 0.05 else 'FAIL TO REJECT H0'}")
print("=" * 65)
"""))

    # Section 42: Two-Sample Comparison
    cells.append(('markdown', """## 42. Two-Sample Comparison: Welch's Difference Test & Effect Size

### 1. Welch's Test Statistic
When comparing Group A and Group B with unequal variances:
$$t = \\frac{\\bar{x}_B - \\bar{x}_A}{\\sqrt{\\frac{s_A^2}{n_A} + \\frac{s_B^2}{n_B}}}$$

### 2. Cohen's $d$ Effect Size (Practical Significance vs. Statistical Significance)
Statistical significance answers: *"Is the observed difference unlikely to be random noise?"*
Cohen's $d$ answers: *"Is the magnitude of the difference practically meaningful in the real world?"*
$$d = \\frac{\\bar{x}_B - \\bar{x}_A}{s_{\\text{pooled}}}, \\quad s_{\\text{pooled}} = \\sqrt{\\frac{(n_A - 1)s_A^2 + (n_B - 1)s_B^2}{n_A + n_B - 2}}$$
* $d = 0.2$: Small effect
* $d = 0.5$: Medium effect
* $d = 0.8$: Large effect
"""))

    cells.append(('code', """# Vectorized Two-Sample Difference & Cohen's d in Pure NumPy
def two_sample_comparison(group_a, group_b):
    a = group_a[~np.isnan(group_a)]
    b = group_b[~np.isnan(group_b)]
    
    na, nb = len(a), len(b)
    ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    
    diff = mb - ma
    se_diff = np.sqrt(va / na + vb / nb)
    t_stat = diff / se_diff
    
    # Pooled standard deviation
    s_pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    cohens_d = diff / s_pooled
    
    return {
        "mean_a": ma, "mean_b": mb, "difference": diff,
        "se_difference": se_diff, "t_statistic": t_stat, "cohens_d": cohens_d
    }

# Compare spending between long-tenure (>5 yrs) vs short-tenure (<=5 yrs) customers
tenure_mask = raw_X[:, 6] > 5.0
spend_long = raw_X[tenure_mask, 2]
spend_short = raw_X[~tenure_mask, 2]

two_res = two_sample_comparison(spend_short, spend_long)

print("=" * 70)
print("TWO-SAMPLE COHORT COMPARISON (TENURE <= 5 vs. > 5 YEARS):")
print(f"  * Mean Spending (Short Tenure) : ${two_res['mean_a']:.2f}")
print(f"  * Mean Spending (Long Tenure)  : ${two_res['mean_b']:.2f}")
print(f"  * Lift / Difference            : ${two_res['difference']:.2f}")
print(f"  * Standard Error of Difference : ${two_res['se_difference']:.2f}")
print(f"  * Welch t-Statistic            : {two_res['t_statistic']:.4f}")
print(f"  * Cohen's d Effect Size        : {two_res['cohens_d']:.4f}")
print("=" * 70)
"""))

    # Section 43: A/B Testing Simulation
    cells.append(('markdown', """## 43. A/B Testing Simulation: Vectorized Conversion Rate Experiment

### 1. The Business Experiment
An e-commerce product team redesigns the checkout funnel:
* **Control (A):** Current checkout flow, baseline conversion rate $p_A = 10.5\\%$.
* **Treatment (B):** 1-Click checkout redesign, expected conversion rate $p_B = 12.0\\%$.
* Sample Size: $N_A = 10,000$, $N_B = 10,000$ visitors.
"""))

    cells.append(('code', """# Vectorized Simulation of Industrial A/B Test
ab_rng = np.random.default_rng(2026)
N_A = 10_000
N_B = 10_000
TRUE_PA = 0.105
TRUE_PB = 0.120

# Simulate binary conversions (1 = converted, 0 = bounced)
conversions_a = ab_rng.binomial(n=1, p=TRUE_PA, size=N_A)
conversions_b = ab_rng.binomial(n=1, p=TRUE_PB, size=N_B)

p_hat_a = np.mean(conversions_a)
p_hat_b = np.mean(conversions_b)
diff_p = p_hat_b - p_hat_a

# Pooled standard error under H0
p_pooled = (np.sum(conversions_a) + np.sum(conversions_b)) / (N_A + N_B)
se_pooled = np.sqrt(p_pooled * (1.0 - p_pooled) * (1.0 / N_A + 1.0 / N_B))
z_ab = diff_p / se_pooled

# 95% Confidence Interval for Absolute Lift
se_diff_unpooled = np.sqrt((p_hat_a * (1 - p_hat_a) / N_A) + (p_hat_b * (1 - p_hat_b) / N_B))
ci_lift_low = diff_p - 1.96 * se_diff_unpooled
ci_lift_high = diff_p + 1.96 * se_diff_unpooled

print("=" * 75)
print("A/B TEST CONVERSION EXPERIMENT RESULTS:")
print("=" * 75)
print(f"  * Control (A) Conversion Rate   : {p_hat_a*100:.2f}% ({np.sum(conversions_a):,} conversions)")
print(f"  * Treatment (B) Conversion Rate : {p_hat_b*100:.2f}% ({np.sum(conversions_b):,} conversions)")
print(f"  * Absolute Lift (B - A)         : {diff_p*100:+.2f}%")
print(f"  * Relative Lift                 : {(diff_p / p_hat_a)*100:+.2f}%")
print(f"  * Test Statistic (Z-Score)      : {z_ab:.4f}")
print(f"  * 95% Confidence Interval       : [{ci_lift_low*100:+.2f}%, {ci_lift_high*100:+.2f}%]")
print(f"  * Business Decision             : {'ROLL OUT TREATMENT B (Highly Significant!)' if z_ab > 1.96 else 'DO NOT LAUNCH'}")
print("=" * 75)
"""))

    # Section 44: Type I and Type II Errors
    cells.append(('markdown', """## 44. Type I Error, Type II Error & Statistical Power

| Reality \\ Decision | Retain $H_0$ (No Launch) | Reject $H_0$ (Launch Variant) |
| :--- | :--- | :--- |
| **$H_0$ is True (No real lift)** | Correct Decision ($1 - \\alpha = 0.95$) | **Type I Error ($\\alpha = 0.05$)** False Alarm / Ineffective Launch |
| **$H_1$ is True (Real lift exists)** | **Type II Error ($\\beta$)** Missed Opportunity | **Statistical Power ($1 - \\beta$)** Successful Innovation |

Let us run 5,000 simulated A/B tests where $p_A = p_B$ (no true difference) to verify that the false alarm rate equals $\\alpha = 0.05$.
"""))

    cells.append(('code', """# Simulating Type I Error Under Strict Null Hypothesis (A/A Testing)
N_AA_TESTS = 5_000
SAMPLE_AA = 2_000
BASE_P = 0.10

# Vectorized simulation of 5,000 independent A/A experiments
conv_a_sim = ab_rng.binomial(n=1, p=BASE_P, size=(N_AA_TESTS, SAMPLE_AA))
conv_b_sim = ab_rng.binomial(n=1, p=BASE_P, size=(N_AA_TESTS, SAMPLE_AA))

p_a_all = np.mean(conv_a_sim, axis=1)
p_b_all = np.mean(conv_b_sim, axis=1)
diff_all = p_b_all - p_a_all

se_aa = np.sqrt(2.0 * BASE_P * (1.0 - BASE_P) / SAMPLE_AA)
z_scores_aa = np.abs(diff_all / se_aa)

type_1_errors = np.mean(z_scores_aa > 1.96) * 100.0

print("=" * 65)
print("TYPE I ERROR EMPIRICAL VERIFICATION (A/A TESTING):")
print(f"  * Nominal Significance Level (alpha) : 5.00%")
print(f"  * Empirical False Alarm Rate         : {type_1_errors:.2f}%")
print(f"  * Total False Rejections            : {np.sum(z_scores_aa > 1.96)} out of {N_AA_TESTS:,}")
print("=" * 65)
"""))

    # Section 45: Random Sampling Strategies
    cells.append(('markdown', """## 45. Random Sampling Strategies: Choice, Permutation & Integers

### Three Sampling Modalities in NumPy:
1. `rng.choice(arr, size=K, replace=False)`: Simple random sampling without replacement (e.g. lottery draw, train/test split).
2. `rng.choice(arr, size=K, replace=True)`: Sampling with replacement (Bootstrap).
3. `rng.permutation(arr)`: In-place shuffling of array indices (cross-validation, permutation tests).
"""))

    cells.append(('code', """# Demonstrating Sampling Modalities
arr_demo = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])

sample_no_replace = modern_rng.choice(arr_demo, size=5, replace=False)
sample_with_replace = modern_rng.choice(arr_demo, size=5, replace=True)
sample_perm = modern_rng.permutation(arr_demo)

print("=" * 65)
print("NUMPY SAMPLING STRATEGY COMPARISON:")
print(f"  * Original Array            : {arr_demo}")
print(f"  * Without Replacement (N=5) : {sample_no_replace} (Unique elements guaranteed)")
print(f"  * With Replacement (N=5)    : {sample_with_replace} (Duplicates possible)")
print(f"  * Shuffled Permutation      : {sample_perm}")
print("=" * 65)
"""))

    # Section 46: Reproducibility
    cells.append(('markdown', """## 46. Reproducibility & Independent Random Streams

### Why Seed Integrity Matters
In enterprise MLOps, reproducible results are mandatory for compliance, regulatory audits, and debugging.
Using `np.random.default_rng(seed)` guarantees bit-for-bit identical outputs across runs on any machine.
"""))

    cells.append(('code', """# Proving Bit-for-Bit Determinism
rng1 = np.random.default_rng(12345)
draw1 = rng1.normal(size=5)

rng2 = np.random.default_rng(12345)
draw2 = rng2.normal(size=5)

print("=" * 65)
print("DETERMINISTIC BIT-FOR-BIT REPRODUCIBILITY TEST:")
print(f"  * Draw 1: {draw1}")
print(f"  * Draw 2: {draw2}")
print(f"  * Identical Output Verified: {np.array_equal(draw1, draw2)}")
print("=" * 65)
"""))

    return cells
