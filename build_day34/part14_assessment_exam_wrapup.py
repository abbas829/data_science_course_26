"""
part14_assessment_exam_wrapup.py - Sections 56 to 60 for Week 6 Day 34
"""

def get_cells():
    cells = []

    # 56. Final Assessment (100 Questions)
    cells.append(('markdown', """## 56. Comprehensive Final Assessment: 100 Examination Questions

Validate your end-to-end knowledge across five rigor domains:
* **Section A: Conceptual Foundations (30 Questions)**
* **Section B: Code Output Prediction (30 Questions)**
* **Section C: Debugging & Root Cause Analysis (20 Questions)**
* **Section D: Numerical & Algebraic Computations (10 Questions)**
* **Section E: Real-World Data Science Applications (10 Questions)**

---

### Section A: Conceptual Foundations (30 Questions)
1. Why does an ndarray require all elements to have the exact same data type?
2. What hardware mechanism allows NumPy to achieve massive speedups over Python lists?
3. How does NumPy store multi-dimensional arrays in physical system memory?
4. What is the formal definition of the 'Dimensional Collapse Rule' for axis aggregations?
5. Why does `np.empty()` execute faster than `np.zeros()`?
6. When should you choose `np.linspace()` over `np.arange()`?
7. What happens when an 8-bit signed integer (`int8`) exceeds the value 127?
8. Explain the difference between array size (`arr.size`) and array memory footprint (`arr.nbytes`).
9. What is the fundamental difference between a view and a copy in NumPy?
10. Which indexing operations guarantee a view, and which force a memory copy?
11. What does `arr.base` return for an array that owns its memory?
12. Why does Python's `and` keyword fail when applied between two boolean NumPy arrays?
13. What is the primary role of the `@` operator introduced in Python 3.5?
14. State the four formal rules of NumPy tensor broadcasting.
15. What is the difference between `np.concatenate()` and `np.stack()`?
16. Under what circumstances does `np.split()` raise a `ValueError`?
17. Why is `np.array_split()` preferred when partitioning datasets for cross-validation?
18. What is the mathematical definition of a universal function (`ufunc`)?
19. How does `np.maximum()` differ from `np.max()`?
20. What is the difference between `np.max()` and `np.argmax()`?
21. What does `ddof=1` signify when passed to `np.var()` or `np.std()`?
22. Why does `arr == np.nan` fail to identify missing values?
23. What is the advantage of `np.nanmean()` over `np.mean()`?
24. How does `ravel()` differ from `flatten()` regarding memory mutation?
25. What is the purpose of the `-1` wildcard in `arr.reshape(N, -1)`?
26. Why should you avoid `np.linalg.inv(A) @ b` when solving linear systems?
27. What is an identity matrix, and how is it instantiated in NumPy?
28. How does `keepdims=True` assist in subsequent broadcasting operations?
29. Why was `np.random.default_rng()` introduced to replace `np.random.seed()`?
30. How does Min-Max normalization differ conceptually from Z-Score standardization?

---

### Section B: Code Output Prediction (30 Questions)
Predict the exact output or shape produced by each code snippet:
31. `np.array([1, 2, 3]) * 2`
32. `[1, 2, 3] * 2`
33. `np.arange(1, 10, 3)`
34. `np.linspace(0, 1, 3)`
35. `np.zeros((2, 3)).shape`
36. `np.ones((3, 2)).ndim`
37. `np.array([[1, 2], [3, 4]]).sum(axis=0)`
38. `np.array([[1, 2], [3, 4]]).sum(axis=1)`
39. `np.array([10, 20, 30])[1:]`
40. `np.array([10, 20, 30])[::-1]`
41. `np.array([[1, 2, 3], [4, 5, 6]])[:, 1]`
42. `np.array([10, 25, 50]) > 20`
43. `np.array([10, 25, 50])[(np.array([10, 25, 50]) > 15) & (np.array([10, 25, 50]) < 40)]`
44. `np.where(np.array([1, 0, 1, 0]), 10, 20)`
45. `np.arange(6).reshape(2, 3).shape`
46. `np.arange(12).reshape(3, -1).shape`
47. `np.array([[1, 2], [3, 4]]).T`
48. `np.concatenate([np.ones((2, 2)), np.zeros((2, 2))], axis=0).shape`
49. `np.concatenate([np.ones((2, 2)), np.zeros((2, 2))], axis=1).shape`
50. `np.stack([np.zeros((3,)), np.ones((3,))], axis=0).shape`
51. `np.array([1, 2, 3]) + 10`
52. `(np.ones((3, 3)) + np.array([1, 2, 3])).shape`
53. `(np.ones((3, 3)) + np.array([[1], [2], [3]])).shape`
54. `np.array([[1, 2], [3, 4]]) * np.array([[2, 0], [1, 2]])`
55. `np.array([[1, 2], [3, 4]]) @ np.array([[2, 0], [1, 2]])`
56. `np.argmax(np.array([45, 88, 72, 91, 60]))`
57. `np.argmin(np.array([45, 88, 72, 91, 60]))`
58. `np.unique(np.array([1, 2, 1, 3, 2, 1]))`
59. `np.clip(np.array([-5, 10, 50, 120]), 0, 100)`
60. `np.isnan(np.array([1.0, np.nan, 3.0]))`

---

### Section C: Debugging & Error Identification (20 Questions)
Identify the exception, logic bug, or performance pitfall in each case:
61. `np.ones(3, 4)`
62. `np.arange(10).reshape(3, 3)`
63. `arr = np.array([1, 2, 3]); arr[arr > 1 and arr < 3]`
64. `arr = np.array([1, 2, 3]); arr[arr > 1 & arr < 3]`
65. `np.ones((2, 3)) + np.array([1, 2])`
66. `np.ones((2, 3)) @ np.ones((2, 3))`
67. `arr = np.array([10, 20, 30]); val = arr[3]`
68. `arr = np.array([1, 2, 3]); s = arr.sort()`
69. `arr = np.array([1.0, np.nan, 2.0]); print(arr == np.nan)`
70. `arr = np.array([1.0, np.nan, 2.0]); print(np.mean(arr))`
71. `arr = np.arange(12); arr.reshape(-1, -1)`
72. `A = np.ones((2, 3)); B = np.ones((2, 4)); np.concatenate([A, B], axis=0)`
73. `a = np.array([1, 2, 3]); b = a[:2]; b[0] = 99  # developer expects a to be untouched`
74. `a = np.array([127], dtype=np.int8); a += 1`
75. `a = np.array([1, 2, 3], dtype=np.int32); a[0] = 5.9`
76. `a = np.array([[1, 2], [3, 4]]); print(a[0][1])`
77. `grid = np.arange(0.0, 1.0, 0.1)  # expected exactly 10 points guaranteed`
78. `M = np.array([[1, 2], [2, 4]]); np.linalg.inv(M)`
79. `M = np.array([[10, 50], [90, 20]]); np.argmax(M)  # expected (row, col)`
80. `arr = np.array([1, 2, 3]); arr.flags.writeable = False; arr[0] = 10`

---

### Section D: Numerical & Algebraic Computations (10 Questions)
Calculate the exact numerical answers:
81. For matrix `M = [[1, 2], [3, 4]]`, what is `det(M)`?
82. For vector `v = [3, 4]`, what is its Euclidean L2 norm `np.linalg.norm(v)`?
83. What is the dot product of `u = [2, -1, 3]` and `v = [4, 5, 1]`?
84. For array `x = [10, 20, 30, 40, 50]`, what is the population variance `np.var(x)`?
85. For array `x = [10, 20, 30, 40, 50]`, what is the sample standard deviation `np.std(x, ddof=1)`?
86. What is the peak-to-peak range of `[-15, 2, 45, 12, -3]`?
87. If feature `f` has min=20 and max=80, what is the Min-Max normalized value of 50?
88. If feature `f` has mean=100 and std=15, what is the standardized Z-score of 130?
89. In central finite differences with $h=10^{-4}$, approximate $f'(2)$ for $f(x) = x^3$.
90. In Monte Carlo Pi estimation, if 7,854 out of 10,000 random points fall inside the unit quarter circle, what is $\\hat{\\pi}$?

---

### Section E: Real-World Data Science Applications (10 Questions)
91. Why must feature scaling parameters (min, max, mean, std) be computed on training data and broadcasted to test data?
92. How does NumPy vectorization eliminate the Python GIL during heavy numerical batching?
93. In neural network layers, what mathematical operation computes the activations $A = \\sigma(X W + b)$?
94. When preprocessing right-skewed sales data, why is `np.log1p` preferred over `np.log`?
95. How does one perform stratified or random train/test splitting using `rng.permutation`?
96. How is an RGB image converted to grayscale using matrix multiplication?
97. What is the role of `np.clip` in preventing exploding gradients in deep learning?
98. In linear regression, what is the Normal Equation expressed in NumPy syntax?
99. How does boolean masking enable data cleaning of sensor anomalies?
100. Why is NumPy considered the common lingua franca of scientific Python?
"""))

    # Assessment Solutions
    cells.append(('markdown', """---
## Complete Reference Solutions: Final Assessment (Questions 1 to 100)

### Section A Solutions (Conceptual)
1. Homogeneous typing guarantees that every element has identical byte width, allowing single-instruction memory address calculation ($base + i \\times itemsize$) and SIMD vectorization.
2. Contiguous C-memory layouts, hardware cache line prefetching, unboxed native primitives, and SIMD execution.
3. As a 1D contiguous block of physical binary memory, indexed logically via a shape tuple and byte strides.
4. When aggregating along `axis=k`, dimension $k$ is collapsed and eliminated from the resulting shape.
5. `np.empty()` does not write zeros to memory; it simply claims the RAM block, leaving whatever previous bits were present.
6. Use `linspace` when the exact number of evenly spaced points is known or when working with fractional intervals; use `arange` when the step is an exact integer.
7. Silent overflow: wraps around modulo 256 to negative values (-128).
8. `size` is total element count ($N$); `nbytes` is total memory consumed ($N \\times itemsize$).
9. A view shares the same memory buffer as the source array; a copy allocates a new independent memory block.
10. Slicing (`arr[a:b]`) creates a view; boolean masking and fancy integer indexing create copies.
11. Returns `None`.
12. `and` calls `bool()` on the container, which is ambiguous for multi-element arrays.
13. True algebraic matrix multiplication (`__matmul__`).
14. Align right-to-left; prepend 1s to smaller ranks; dimensions are compatible if equal or if one is 1; expand dimension 1 to match.
15. `concatenate` joins along an existing axis; `stack` creates a brand new axis.
16. When the array cannot be divided equally along the target axis.
17. It supports unequal division, producing balanced partitions.
18. A vectorized C function that operates element-by-element across ndarrays supporting broadcasting.
19. `np.maximum` is an element-wise comparison between two arrays; `np.max` is an aggregation reduction across an axis.
20. `np.max` returns the value; `np.argmax` returns the coordinate index.
21. Delta Degrees of Freedom: `ddof=1` computes sample variance (divisor $N-1$).
22. IEEE 754 standard specifies `NaN != NaN`.
23. `nanmean` ignores missing values; `mean` propagates `NaN`.
24. `flatten()` always allocates a copy; `ravel()` returns a view if contiguous.
25. Directs NumPy to automatically infer that single dimension from `size / known_dims`.
26. Direct inversion is $O(N^3)$, computationally slow, and numerically unstable.
27. A square matrix with 1 on the main diagonal and 0 elsewhere; created via `np.eye()` or `np.identity()`.
28. Prevents the collapsed axis from being removed, retaining size 1 for instant broadcasting.
29. Superior statistical distribution properties, faster speed, and thread-safe isolated state.
30. Min-Max bounds data to $[0, 1]$; Standardization centers data at $\\mu=0$ with unit variance $\\sigma=1$.

### Section B Solutions (Output Predictions)
31. `array([2, 4, 6])`
32. `[1, 2, 3, 1, 2, 3]`
33. `array([1, 4, 7])`
34. `array([0. , 0.5, 1. ])`
35. `(2, 3)`
36. `2`
37. `array([4, 6])`
38. `array([3, 7])`
39. `array([20, 30])`
40. `array([30, 20, 10])`
41. `array([2, 5])`
42. `array([False,  True,  True])`
43. `array([25])`
44. `array([10, 20, 10, 20])`
45. `(2, 3)`
46. `(3, 4)`
47. `array([[1, 3], [2, 4]])`
48. `(4, 2)`
49. `(2, 4)`
50. `(2, 3)`
51. `array([11, 12, 13])`
52. `(3, 3)`
53. `(3, 3)`
54. `array([[2, 0], [3, 8]])`
55. `array([[ 4,  4], [10,  8]])`
56. `3`
57. `0`
58. `array([1, 2, 3])`
59. `array([  0,  10,  50, 100])`
60. `array([False,  True, False])`

### Section C Solutions (Debugging)
61. Pass shape as a tuple: `np.ones((3, 4))`.
62. Incompatible size: 10 elements cannot reshape into $3 \\times 3 = 9$.
63. Replace `and` with bitwise `&` and wrap conditions in parentheses: `arr[(arr > 1) & (arr < 3)]`.
64. Wrap conditions in parentheses: `arr[(arr > 1) & (arr < 3)]`.
65. Incompatible broadcast: trailing dimensions 3 and 2 mismatch.
66. Incompatible matrix product: inner dimensions 3 and 2 mismatch.
67. Index out of bounds (valid indices are 0, 1, 2). Use `arr[2]` or `arr[-1]`.
68. `arr.sort()` sorts in-place and returns `None`. Use `s = np.sort(arr)`.
69. Use `np.isnan(arr)` instead of equality comparison.
70. Use `np.nanmean(arr)` to avoid propagating `NaN`.
71. Only one dimension can be inferred with `-1`.
72. Dimension mismatch along axis 1 (columns 3 != 4). Concatenate along `axis=1`.
73. Slicing creates a view. Call `.copy()`: `b = a[:2].copy()`.
74. Signed 8-bit overflow. Upcast to `int32` before incrementing.
75. Integer array truncates floats. Declare array with `dtype=np.float64`.
76. Replace chained brackets with single tuple index `a[0, 1]`.
77. Floating point step drift. Use `np.linspace(0.0, 1.0, 11)`.
78. Singular matrix (det=0). Use `np.linalg.pinv(M)`.
79. Use `np.unravel_index(np.argmax(M), M.shape)` to get 2D coordinates.
80. Array is marked read-only. Make a copy: `arr = arr.copy()`.

### Section D Solutions (Numerical Calculations)
81. $\\det(M) = (1)(4) - (2)(3) = 4 - 6 = -2$.
82. $\\|v\\| = \\sqrt{3^2 + 4^2} = \\sqrt{25} = 5.0$.
83. $u \\cdot v = (2)(4) + (-1)(5) + (3)(1) = 8 - 5 + 3 = 6$.
84. Mean $\\mu = 30$. $\\text{Var} = \\frac{1}{5}[(-20)^2 + (-10)^2 + 0^2 + 10^2 + 20^2] = \\frac{1000}{5} = 200.0$.
85. Sample Std: $\\sqrt{\\frac{1000}{4}} = \\sqrt{250} \\approx 15.81$.
86. $\\text{PTP} = 45 - (-15) = 60$.
87. $\\frac{50 - 20}{80 - 20} = \\frac{30}{60} = 0.50$.
88. $Z = \\frac{130 - 100}{15} = \\frac{30}{15} = +2.0$.
89. $f'(2) = 3(2)^2 = 12.0$.
90. $\\hat{\\pi} = 4 \\times \\frac{7854}{10000} = 3.1416$.

### Section E Solutions (Data Science Applications)
91. To prevent data leakage from the test set into training representations.
92. Operations execute in compiled C routines that release the GIL, running at native hardware speeds.
93. Matrix dot product $X W$, broadcast addition $+ b$, and element-wise activation function $\\sigma()$.
94. It computes $\\ln(1 + x)$ accurately for values near zero and prevents $-\\infty$ when $x = 0$.
95. `perm = rng.permutation(len(data))`, then slice `train_idx = perm[:split]` and `test_idx = perm[split:]`.
96. Contracting the channel dimension with luminance weights: `gray = rgb_image @ [0.299, 0.587, 0.114]`.
97. Clamping gradient values to a maximum threshold ($[-c, c]$) prevents numerical instability and overflow.
98. `theta = np.linalg.solve(X.T @ X, X.T @ y)`.
99. By generating boolean masks for extreme thresholds and substituting missing indicators with `np.where`.
100. It provides the universal contiguous memory buffer and tensor API that unites Pandas, Scikit-learn, PyTorch, and TensorFlow.
"""))

    # 57. Practical Exam (90-Minute)
    cells.append(('markdown', """## 57. Practical 90-Minute Examination: Renewable Wind Energy Grid Analytics

### Scenario Description
You are the Lead Data Scientist for a renewable energy grid.
You receive real-time telemetry from **6 industrial wind turbines** collected over **24 hours** across **4 sensor metrics**:
$$\\text{Sensor Tensor Shape: } (6, 24, 4)$$
* **Metric 0:** Wind Speed ($m/s$) [Expected range: $2.0$ to $25.0$]
* **Metric 1:** Air Temperature (deg C) [Expected range: $-10.0$ to $40.0$]
* **Metric 2:** Air Density ($\\rho$ in $kg/m^3$) [Expected range: $1.15$ to $1.30$]
* **Metric 3:** Measured Power Output ($kW$) [Expected range: $0$ to $2500$]

The raw telemetry contains missing values (`NaN`), sensor glitches (negative power/wind), and noise.

### Exam Tasks (Complete in Candidate Workspace):
1. **Ingestion & Data Sanitization:** Replace negative wind and power values with `NaN`. Impute NaNs with turbine-specific metric medians.
2. **Theoretical Power Calculation (Vectorization):** The aerodynamic power available in wind is given by:
   $$P_{\\text{theo}} = \\frac{1}{2} \\rho A v^3 C_p$$
   Assume rotor area $A = 5000\\, m^2$ and power coefficient $C_p = 0.42$. Calculate $P_{\\text{theo}}$ (in $kW$) across all turbines and hours.
3. **Turbine Efficiency & Ranking:** Compute the capacity factor (actual power / theoretical power) for each turbine, and rank the turbines from highest to lowest efficiency.
4. **Broadcasting & Curtailment Adjustment:** Apply a peak-hour grid curtailment reduction of $15\\%$ to all turbines during peak hours 14 to 18 (indices 14:19) via broadcasting.
5. **Linear Grid Revenue Projection:** Compute total grid financial yield given hourly tariff weights vector $w$ ($24$ hours) using matrix multiplication `@`.

---
"""))

    # Candidate Exam Starter
    cells.append(('code', """# [90-MINUTE PRACTICAL EXAM WORKSPACE]
# Candidate starter environment
rng = np.random.default_rng(2026)
N_TURBINES, N_HOURS, N_FEATS = 6, 24, 4

# Synthesize raw telemetry with realistic noise and flaws
wind_speed = rng.uniform(3.0, 18.0, size=(N_TURBINES, N_HOURS, 1))
air_temp   = rng.normal(15.0, 5.0, size=(N_TURBINES, N_HOURS, 1))
air_density= rng.uniform(1.18, 1.25, size=(N_TURBINES, N_HOURS, 1))
power_out  = 0.5 * air_density * 5000.0 * (wind_speed ** 3) * 0.38 / 1000.0 # ~kW

raw_telemetry = np.concatenate([wind_speed, air_temp, air_density, power_out], axis=2)

# Inject glitches
raw_telemetry[2, 5, 0] = -9.0   # Negative wind glitch
raw_telemetry[4, 12, 3] = np.nan # Missing power sensor reading

print(f"Raw Telemetry Initialized: Shape = {raw_telemetry.shape}")
# TODO: Implement Tasks 1 to 5
"""))

    # Complete Reference Solution for Practical Exam
    cells.append(('markdown', """---
### Complete Reference Solution: Practical Examination
"""))

    cells.append(('code', """# Reference Solution: Renewable Wind Energy Grid Analytics Exam
# Re-initialize telemetry dataset
rng = np.random.default_rng(2026)
N_TURBINES, N_HOURS, N_FEATS = 6, 24, 4

wind_speed = rng.uniform(3.0, 18.0, size=(N_TURBINES, N_HOURS, 1))
air_temp   = rng.normal(15.0, 5.0, size=(N_TURBINES, N_HOURS, 1))
air_density= rng.uniform(1.18, 1.25, size=(N_TURBINES, N_HOURS, 1))
power_out  = 0.5 * air_density * 5000.0 * (wind_speed ** 3) * 0.38 / 1000.0

raw_telemetry = np.concatenate([wind_speed, air_temp, air_density, power_out], axis=2)
raw_telemetry[2, 5, 0] = -9.0
raw_telemetry[4, 12, 3] = np.nan

# -------------------------------------------------------------
# TASK 1: INGESTION & DATA SANITIZATION
# -------------------------------------------------------------
# Replace physically impossible values (< 0 for wind and power) with NaN
raw_telemetry[:, :, 0] = np.where(raw_telemetry[:, :, 0] < 0, np.nan, raw_telemetry[:, :, 0])
raw_telemetry[:, :, 3] = np.where(raw_telemetry[:, :, 3] < 0, np.nan, raw_telemetry[:, :, 3])

# Impute NaNs with turbine-specific metric medians
for t in range(N_TURBINES):
    for m in range(N_FEATS):
        series = raw_telemetry[t, :, m]
        if np.isnan(series).any():
            med = np.nanmedian(series)
            raw_telemetry[t, :, m] = np.where(np.isnan(series), med, series)

print("TASK 1 COMPLETE: Missing values remaining:", np.sum(np.isnan(raw_telemetry)))

# -------------------------------------------------------------
# TASK 2: THEORETICAL POWER CALCULATION (VECTORIZATION)
# -------------------------------------------------------------
# P_theo = 0.5 * rho * A * (v^3) * Cp / 1000 (in kW)
A = 5000.0
Cp = 0.42
v = raw_telemetry[:, :, 0]
rho = raw_telemetry[:, :, 2]
p_actual = raw_telemetry[:, :, 3]

p_theoretical = (0.5 * rho * A * (v**3) * Cp) / 1000.0 # Shape (6, 24)
print(f"TASK 2 COMPLETE: Mean Theoretical Power: {np.mean(p_theoretical):,.1f} kW")

# -------------------------------------------------------------
# TASK 3: TURBINE EFFICIENCY & RANKING
# -------------------------------------------------------------
# Capacity efficiency = total actual power / total theoretical power
turbine_actual_totals = np.sum(p_actual, axis=1)
turbine_theo_totals   = np.sum(p_theoretical, axis=1)
efficiencies = (turbine_actual_totals / turbine_theo_totals) * 100.0

turbine_rankings = np.argsort(-efficiencies)
print("\\nTASK 3 COMPLETE: Turbine Performance Rankings:")
for rank, t_idx in enumerate(turbine_rankings, 1):
    print(f"  Rank #{rank}: Turbine {t_idx} | Efficiency: {efficiencies[t_idx]:.2f}% | Actual: {turbine_actual_totals[t_idx]:,.1f} kWh")

# -------------------------------------------------------------
# TASK 4: BROADCASTING & CURTAILMENT ADJUSTMENT
# -------------------------------------------------------------
# Apply 15% reduction to hours 14 to 18 (peak load constraint)
# Curtailed power = actual power * 0.85 during hours 14:19
curtailed_power = p_actual.copy()
curtailed_power[:, 14:19] *= 0.85
diff_curtailed = np.sum(p_actual) - np.sum(curtailed_power)
print(f"\\nTASK 4 COMPLETE: Total Energy Curtailed: {diff_curtailed:,.1f} kWh")

# -------------------------------------------------------------
# TASK 5: LINEAR GRID REVENUE PROJECTION VIA MATRIX MULTIPLICATION
# -------------------------------------------------------------
# Hourly tariff rates ($/kWh): baseline $0.12, surge to $0.28 during peak hours 14:19
hourly_tariffs = np.full(24, 0.12)
hourly_tariffs[14:19] = 0.28

# Matrix multiplication: (6 turbines x 24 hours) @ (24 tariffs,) -> (6 turbine revenues)
turbine_revenues = curtailed_power @ hourly_tariffs
total_grid_revenue = np.sum(turbine_revenues)

print(f"\\nTASK 5 COMPLETE: Projected Total Daily Grid Revenue: ${total_grid_revenue:,.2f}")
for t_idx in range(N_TURBINES):
    print(f"  Turbine {t_idx} Daily Revenue: ${turbine_revenues[t_idx]:,.2f}")
"""))

    # 58. Mastery Checklist
    cells.append(('markdown', """## 58. Technical Mastery Checklist

Review each capability before proceeding to Day 35. You should be able to check off every single item:

* [x] **I understand `ndarray`** and its contiguous C-buffer architecture.
* [x] **I understand dimensions (`ndim`)** from 1D vectors to N-D tensors.
* [x] **I understand shape** and its spatial geometry tuple.
* [x] **I understand size** as the total product of dimension lengths.
* [x] **I understand dtype** and physical byte-level sizing (`itemsize`).
* [x] **I understand axis** and the **Dimensional Collapse Principle**.
* [x] **I can create arrays** with `zeros`, `ones`, `full`, `arange`, and `linspace`.
* [x] **I can index arrays** using comma-separated coordinates in multi-dimensional space.
* [x] **I can slice arrays** to extract submatrices and strided subsets.
* [x] **I can use Boolean masks** with bitwise operators `&`, `|`, and `~`.
* [x] **I can use `np.where`** for vectorized conditional substitution.
* [x] **I can reshape arrays** and infer missing axes using `-1`.
* [x] **I understand `flatten` (copy) vs. `ravel` (view)** and their mutation behaviors.
* [x] **I understand transpose (`.T`)** and its zero-copy stride reversal.
* [x] **I can concatenate arrays** along existing axes with strict shape alignment.
* [x] **I understand stacking** (`vstack`, `hstack`, `stack`) and creating new axes.
* [x] **I understand splitting** with `np.split` and `np.array_split`.
* [x] **I understand vectorization** and SIMD hardware execution.
* [x] **I understand `ufuncs`** across exponential, logarithmic, and trigonometric functions.
* [x] **I can calculate statistics** (`mean`, `median`, `var`, `std`, `ptp`) across axes.
* [x] **I understand broadcasting** and the four formal dimension alignment rules.
* [x] **I can perform matrix multiplication** with `@` and distinguish it from `*`.
* [x] **I understand `np.linalg`** and why `np.linalg.solve` is superior to `inv()`.
* [x] **I can handle NaN** using `np.isnan` and NaN-aware aggregations (`nanmean`).
* [x] **I understand views and copies** and can inspect memory sharing via `.base`.
* [x] **I understand NumPy random generation** using the modern `default_rng(PCG64)`.
* [x] **I can normalize data** using Min-Max scaling to $[0, 1]$.
* [x] **I can standardize data** using Z-score scaling (zero mean, unit variance).
* [x] **I can use NumPy for ML preparation** by engineering $X$ and computing $X W + b$.
* [x] **I can solve numerical problems independently** without relying on Python loops.
"""))

    # 59. Day 34 Final Review
    cells.append(('markdown', """## 59. Day 34 Architectural Synthesis & Concept Progression

### The Hierarchy of Numerical Computing
Every concept mastered today builds directly upon the preceding layer:

```text
                     +-------------------------------+
                     |         Python Lists          |  <-- Inefficient object pointers,
                     +-------------------------------+      boxing overhead, cache misses
                                     |
                                     v
                     +-------------------------------+
                     |         NumPy ndarray         |  <-- Contiguous C buffer, homogeneous,
                     +-------------------------------+      direct hardware memory mapping
                                     |
                                     v
                     +-------------------------------+
                     |    Shape / Dimensions / Axis  |  <-- Spatial coordinates,
                     +-------------------------------+      Dimensional Collapse Principle
                                     |
                                     v
                     +-------------------------------+
                     |       Indexing / Slicing      |  <-- O(1) stride arithmetic,
                     +-------------------------------+      zero-copy memory views
                                     |
                                     v
                     +-------------------------------+
                     |        Boolean Masking        |  <-- Vectorized conditional filters,
                     +-------------------------------+      bitwise logical algebra (&, |, ~)
                                     |
                                     v
                     +-------------------------------+
                     |         Vectorization         |  <-- SIMD registers, loop unrolling,
                     +-------------------------------+      C-level speed
                                     |
                                     v
                     +-------------------------------+
                     |          Broadcasting         |  <-- Shape compatibility algebra,
                     +-------------------------------+      zero-copy dimension expansion
                                     |
                                     v
                     +-------------------------------+
                     |          Aggregation          |  <-- Statistical reductions,
                     +-------------------------------+      mean, median, variance, std
                                     |
                                     v
                     +-------------------------------+
                     |        Linear Algebra         |  <-- Matrix products (@), systems
                     +-------------------------------+      solving (solve), decompositions
                                     |
                                     v
                     +-------------------------------+
                     |      Numerical Computing      |  <-- Cleaning, normalization,
                     +-------------------------------+      simulations, image tensors
                                     |
                                     v
                     +-------------------------------+
                     |     Applied Data Science      |  <-- Feature matrices for ML/DL,
                     +-------------------------------+      Pandas & PyTorch interoperability
```
"""))

    # 60. Day 35 Preview
    cells.append(('markdown', """## 60. Day 35 Preview: Advanced NumPy & High-Performance Computing

Tomorrow, in **Week 6 Day 35**, we advance from foundational array operations to advanced low-level mechanics and high-performance computing:

### Advanced Topics You Will Master Tomorrow:
* **Advanced & Fancy Indexing:** Integer array indexing, multi-dimensional boolean indexing masks, and index array broadcasting.
* **Specialized Selection Functions:** `np.take()`, `np.put()`, `np.select()`, `np.choose()`, and `np.piecewise()`.
* **Deep Memory Architecture & Strides:** Inspecting `arr.strides`, constructing custom views via `as_strided`, and understanding row-major (C) vs. column-major (Fortran) memory traversal.
* **Einstein Summation Notation (`np.einsum`):** The universal tensor contraction operator used across Quantum Physics, Deep Learning, and Attention Mechanisms in Transformers.
* **Advanced Linear Algebra:** Singular Value Decomposition (SVD), Cholesky decomposition, QR factorization, and condition numbers.
* **Vectorization Patterns & Custom ufuncs:** Compiling C-level ufuncs via `np.frompyfunc` and Cython/Numba interoperability.
* **Numerical Stability:** Mitigating catastrophic cancellation, log-sum-exp tricks, and handling floating-point underflow/overflow in AI algorithms.

---
**Congratulations on completing Week 6 Day 34: NumPy Fundamentals! You have established a world-class foundation in numerical computing.**
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 14 loaded successfully with {len(cells)} cells.")
