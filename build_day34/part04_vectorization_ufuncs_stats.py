"""
part04_vectorization_ufuncs_stats.py - Sections 23 to 30 for Week 6 Day 34
"""

def get_cells():
    cells = []

    # 23. Vectorization
    cells.append(('markdown', """## 23. SIMD Vectorization: The Engine of Data Science

### 1. Explanation: What is Vectorization?
**Vectorization** means delegating iterative mathematical computations to compiled C/Fortran routines that operate on contiguous blocks of memory, rather than writing explicit loops in Python bytecode.

At the hardware level, vectorization leverages **SIMD (Single Instruction, Multiple Data)** CPU registers (such as Intel AVX-512 or ARM NEON):
* In a Python `for` loop, the CPU processes one element at a time, incurring dynamic typing checks, reference counting, and interpreter overhead on every iteration.
* In a vectorized NumPy operation, the CPU loads 4, 8, or 16 floating-point numbers into a single SIMD vector register and executes the arithmetic instruction across all of them in a **single clock cycle**.

### 2. Basic Arithmetic Vectorization
Every mathematical operator (`+`, `-`, `*`, `/`, `**`, `//`, `%`) is automatically vectorized across arrays:
"""))

    cells.append(('code', """# Vectorization Demonstrations: Arithmetic Operators
a = np.array([10.0, 20.0, 30.0, 40.0])
b = np.array([2.0, 4.0, 5.0, 8.0])

print("Array a:", a)
print("Array b:", b)
print("-" * 45)
print("a + b (Addition)       :", a + b)
print("a - b (Subtraction)    :", a - b)
print("a * b (Multiplication) :", a * b)
print("a / b (Division)       :", a / b)
print("a ** 2 (Powers)        :", a ** 2)
print("a // b (Floor Division):", a // b)
print("a % b (Modulo)         :", a % b)
print("a > 25 (Comparisons)   :", a > 25)
"""))

    cells.append(('markdown', """### 3. Why Vectorization is Crucial in Data Science
1. **Computational Feasibility:** Analyzing millions of rows in Pandas, computing gradient steps in Machine Learning, or calculating distance matrices in clustering would take hours or days using Python loops. Vectorization reduces runtimes to milliseconds.
2. **Declarative Code:** Expressing formulas mathematically (e.g., `(y_true - y_pred)**2`) matches linear algebra notation directly, eliminating nested loop boilerplate and off-by-one indexing errors.
3. **Hardware Acceleration Bridge:** The vectorization concepts learned here transfer directly to GPU computing in PyTorch, TensorFlow, and CuPy.
"""))

    # 24. Universal Functions (ufuncs)
    cells.append(('markdown', """## 24. Universal Functions (`ufuncs`)

### 1. Explanation
A **Universal Function** (or `ufunc`) is a fast, vectorized wrapper around a core mathematical C function that operates element-by-element on `ndarray` objects.
NumPy provides dozens of built-in `ufuncs` supporting broadcasting, type casting, and reduction.

### 2. Ten Essential Universal Functions with Real-World Numerical Examples:
1. `np.sqrt()`: Square root (calculating standard errors, Euclidean norms).
2. `np.exp()`: Natural exponential $e^x$ (softmax activation, compound interest).
3. `np.log()`: Natural logarithm $\\ln(x)$ (log-transforming right-skewed revenue/price data).
4. `np.log10()`: Base-10 logarithm (decibel scaling, Richter scale calculations).
5. `np.abs()`: Absolute value (calculating Mean Absolute Error).
6. `np.round()`: Rounding to specified decimal places (financial reporting).
7. `np.floor()`: Rounding down to nearest integer (binning, discrete indexing).
8. `np.ceil()`: Rounding up to nearest integer (capacity planning, pagination).
9. `np.maximum()`: Element-wise maximum of two arrays (ReLU activation $\\max(0, x)$).
10. `np.minimum()`: Element-wise minimum of two arrays (budget constraints, ceiling clipping).
"""))

    cells.append(('code', """# Universal Functions (ufuncs) Reference Demonstrations
vals = np.array([0.5, 1.0, 2.5, 4.0, 9.0])
neg_vals = np.array([-3.7, -1.2, 0.0, 2.4, 8.9])

print("Values               :", vals)
print("1. np.sqrt(vals)     :", np.sqrt(vals))
print("2. np.exp(vals[:3])  :", np.exp(vals[:3]))
print("3. np.log(vals)      :", np.log(vals))
print("4. np.log10(vals)    :", np.log10(vals))
print("5. np.abs(neg_vals)  :", np.abs(neg_vals))
print("6. np.round(neg_vals):", np.round(neg_vals))
print("7. np.floor(neg_vals):", np.floor(neg_vals))
print("8. np.ceil(neg_vals) :", np.ceil(neg_vals))

# Element-wise Maximum and Minimum
limit_floor = np.zeros_like(neg_vals) # array of zeros
print("\\n9. np.maximum(0, neg_vals) [ReLU Activation]:", np.maximum(limit_floor, neg_vals))

upper_cap = np.full_like(neg_vals, 5.0) # array of 5.0
print("10. np.minimum(5, neg_vals) [Capped at 5.0]  :", np.minimum(upper_cap, neg_vals))
"""))

    # 25. Aggregation Functions
    cells.append(('markdown', """## 25. Descriptive Statistical Aggregations

### 1. Explanation
NumPy provides blazing-fast aggregation routines to summarize data distributions.
Connecting directly to the **Statistics** studied in Phase 2:
* **Central Tendency:**
  * `np.mean()`: Arithmetic mean $\\mu = \\frac{1}{N} \\sum x_i$ (sensitive to outliers).
  * `np.median()`: 50th percentile (robust central tendency for skewed data).
* **Dispersion & Spread:**
  * `np.var()`: Variance $\\sigma^2 = \\frac{1}{N} \\sum (x_i - \\mu)^2$. (Note: pass `ddof=1` for sample variance!).
  * `np.std()`: Standard deviation $\\sigma = \\sqrt{\\sigma^2}$.
  * `np.ptp()`: Peak-to-peak range $(\\max(x) - \\min(x))$.
* **Extrema:**
  * `np.min()`, `np.max()`, `np.sum()`.

### 2. Multi-Dimensional Axis Aggregations
All aggregations accept an `axis` argument to aggregate across specific dimensions.
"""))

    cells.append(('code', """# Statistical Aggregations on Student Exam Scores
# Matrix: 5 students (rows) x 3 exams (columns)
scores = np.array([
    [78, 85, 92],
    [62, 70, 68],
    [95, 98, 94],
    [88, 82, 90],
    [45, 52, 60]
], dtype=np.float64)

print("Score Matrix (5 students x 3 exams):\\n", scores)
print("-" * 55)

# Overall cohort statistics
print(f"Overall Cohort Sum    : {np.sum(scores):.1f}")
print(f"Overall Mean Score    : {np.mean(scores):.2f}")
print(f"Overall Median Score  : {np.median(scores):.2f}")
print(f"Overall Min / Max     : {np.min(scores):.1f} / {np.max(scores):.1f}")
print(f"Overall Variance (pop): {np.var(scores):.2f}")
print(f"Overall Std Dev (pop) : {np.std(scores):.2f}")
print(f"Peak-to-Peak (ptp)    : {np.ptp(scores):.1f}")
print("-" * 55)

# Exam-wise Statistics (Collapse Axis 0 -> Down columns)
print("Exam-Wise Means (axis=0)    :", np.round(np.mean(scores, axis=0), 2))
print("Exam-Wise Std Devs (axis=0) :", np.round(np.std(scores, axis=0), 2))

# Student-wise Statistics (Collapse Axis 1 -> Across rows)
print("Student Overall Means (axis=1):", np.round(np.mean(scores, axis=1), 2))
"""))

    # 26. Argument Functions
    cells.append(('markdown', """## 26. Argument Functions: `argmin`, `argmax`, and `argsort`

### 1. Explanation: Value vs. Index
A common interview question and practical distinction:
* **`np.max()`**: Returns the **actual maximum value** in the array.
* **`np.argmax()`**: Returns the **index/position** of the maximum value.
* **`np.argmin()`**: Returns the **index/position** of the minimum value.
* **`np.argsort()`**: Returns the **permutation of indices** that would sort the array in ascending order.

### 2. Real-World Applications:
* **Classification:** In multiclass classification, the neural network outputs a softmax probability vector $[0.05, 0.85, 0.10]$. Calling `np.argmax(probs)` yields class index `1`.
* **Top Performers:** Identifying which salesperson or product achieved the highest monthly revenue.
"""))

    cells.append(('code', """# Argument Functions Demonstrations
product_names = np.array(["Laptop", "Smartphone", "Tablet", "Monitor", "Headphones"])
monthly_revenue = np.array([45000, 78000, 23000, 31000, 15000])

print("Products :", product_names)
print("Revenues :", monthly_revenue)
print("-" * 50)

# Highest & Lowest Performers
best_idx = np.argmax(monthly_revenue)
worst_idx = np.argmin(monthly_revenue)

print(f"Max Revenue Value (np.max)     : ${np.max(monthly_revenue):,}")
print(f"Top Product Index (np.argmax)   : {best_idx} -> {product_names[best_idx]} (${monthly_revenue[best_idx]:,})")
print(f"Lowest Product Index (np.argmin): {worst_idx} -> {product_names[worst_idx]} (${monthly_revenue[worst_idx]:,})")

# argsort: Generating rankings
sort_indices = np.argsort(monthly_revenue)
print("\\nIndices sorted ascending (argsort):", sort_indices)
print("Products ranked by revenue (lowest to highest):")
for rank, idx in enumerate(sort_indices, 1):
    print(f"  #{rank}: {product_names[idx]:12s} - ${monthly_revenue[idx]:,}")
"""))

    # 27. Sorting
    cells.append(('markdown', """## 27. Array Sorting: `np.sort()` vs. `arr.sort()`

### 1. Explanation
* **`np.sort(arr)`**: Returns a **new sorted copy** of the array. The original array remains unchanged.
* **`arr.sort()`**: Performs an **in-place sort**, mutating the array's memory buffer directly and returning `None`.

### 2. Multi-Dimensional Sorting:
Both functions accept an `axis` argument:
* `axis=1` (default for 2D): Sorts elements along each row independently.
* `axis=0`: Sorts elements along each column independently.
* `axis=None`: Flattens the array before sorting.
"""))

    cells.append(('code', """# Sorting Demonstrations
raw_nums = np.array([42, 17, 89, 5, 23, 71])
print("Original Numbers:", raw_nums)

# np.sort (returns sorted copy)
sorted_copy = np.sort(raw_nums)
print("np.sort(raw_nums):", sorted_copy)
print("Original untouched:", raw_nums)

# arr.sort (in-place mutation)
raw_nums.sort()
print("After raw_nums.sort():", raw_nums)

# 2D Axis Sorting
matrix_unsorted = np.array([
    [9, 2, 7],
    [4, 8, 1],
    [6, 3, 5]
])
print("\\nUnsorted 2D Matrix:\\n", matrix_unsorted)
print("Sort each row (axis=1):\\n", np.sort(matrix_unsorted, axis=1))
print("Sort each column (axis=0):\\n", np.sort(matrix_unsorted, axis=0))
"""))

    # 28. Unique Values
    cells.append(('markdown', """## 28. Unique Values & Frequency Analysis: `np.unique()`

### 1. Explanation
`np.unique()` finds the sorted unique elements of an array.
With optional parameters, it acts as an analytical frequency counter:
* `return_counts=True`: Returns the frequency count for each unique item (NumPy's equivalent to SQL `GROUP BY ... COUNT(*)` or Pandas `value_counts()`).
* `return_index=True`: Returns the indices of the first occurrences.
* `return_inverse=True`: Returns integer codes to reconstruct the original array (label encoding!).

### 2. When to Use NumPy vs. Pandas for Unique Analysis:
* **Use NumPy:** For pure numerical codes, categorical class labels in ML pipelines, or high-performance simulations where Pandas DataFrame overhead is prohibitive.
* **Use Pandas:** When working with heterogeneous tables, mixed string/null values, formatted date times, or complex hierarchical aggregations.
"""))

    cells.append(('code', """# Unique Values and Frequency Analysis
# Categorical customer segment codes: 1=Bronze, 2=Silver, 3=Gold, 4=Platinum
customer_segments = np.array([1, 2, 1, 3, 2, 2, 4, 1, 3, 2, 4, 1, 2])

# Extract unique elements and their frequency counts
uniques, counts = np.unique(customer_segments, return_counts=True)

segment_names = {1: "Bronze", 2: "Silver", 3: "Gold", 4: "Platinum"}
print("Customer Segment Frequency Breakdown:")
print("-" * 40)
for u, c in zip(uniques, counts):
    pct = (c / len(customer_segments)) * 100
    print(f"Segment {u} ({segment_names[u]:8s}): Count = {c:2d} ({pct:.1f}%)")
"""))

    # 29. Random Number Generation
    cells.append(('markdown', """## 29. Modern Random Number Generation (`default_rng`)

### 1. Explanation: Legacy vs. Modern NumPy Random APIs
Prior to NumPy 1.17, developers used the legacy functions:
```python
np.random.seed(42)  # LEGACY - Avoid in new code!
np.random.rand(5)   # LEGACY
```
The legacy API used the Mersenne Twister algorithm (MT19937), which had a shared global state, statistical flaws in high dimensions, and poor threading performance.

NumPy's modern API uses an explicit **`Generator`** instance backed by the **PCG64** bit generator:
```python
rng = np.random.default_rng(seed=42)
```

### 2. Core Generator Methods:
* `rng.random(size)`: Uniform floats in half-open interval $[0.0, 1.0)$.
* `rng.integers(low, high, size, endpoint=False)`: Discrete random integers.
* `rng.uniform(low, high, size)`: Continuous uniform distribution over $[\\text{low}, \\text{high})$.
* `rng.normal(loc, scale, size)`: Gaussian (Normal) distribution with mean $\\mu=\\text{loc}$ and standard deviation $\\sigma=\\text{scale}$.
* `rng.choice(a, size, replace=True, p=probabilities)`: Random sampling from 1D array.
* `rng.shuffle(x)`: Shuffles an array in-place along its first axis.
"""))

    cells.append(('code', """# Modern Random Generation Demonstrations
rng = np.random.default_rng(42)

print("1. Uniform floats [0, 1)      :", rng.random(size=4))
print("2. Discrete integers [1, 100) :", rng.integers(low=1, high=100, size=5))
print("3. Continuous uniform [10, 20):", np.round(rng.uniform(low=10.0, high=20.0, size=4), 2))
print("4. Normal distribution (N(0,1)):", np.round(rng.normal(loc=0.0, scale=1.0, size=4), 2))

# Random sampling with probabilities
items = np.array(["A", "B", "C"])
probs = [0.7, 0.2, 0.1] # 70% A, 20% B, 10% C
sample_draws = rng.choice(items, size=10, p=probs)
print("5. Weighted choice sampling   :", sample_draws)

# In-place shuffling
deck = np.arange(10)
print("\\nBefore shuffle:", deck)
rng.shuffle(deck)
print("After shuffle :", deck)
"""))

    # 30. Random Distributions
    cells.append(('markdown', """## 30. Visualizing Random Distributions with Matplotlib

### 1. Explanation: Connecting Distributions to Machine Learning
* **Uniform Distribution:** Models complete uncertainty or bounded hyperparameter search (e.g. Random Search in scikit-learn).
* **Normal (Gaussian) Distribution:** Governed by the Central Limit Theorem. Used for weight initialization (He/Xavier initialization in deep neural networks) and modeling natural measurement noise.
* **Discrete Integers:** Used for synthetic dataset generation, index sampling, and bootstrapping.
"""))

    cells.append(('code', """# Visualizing Probability Distributions
rng = np.random.default_rng(42)
N_SAMPLES = 20_000

uniform_data = rng.uniform(low=-3.0, high=3.0, size=N_SAMPLES)
normal_data  = rng.normal(loc=0.0, scale=1.0, size=N_SAMPLES)
int_data     = rng.integers(low=1, high=7, size=N_SAMPLES) # 6-sided die simulation

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# 1. Uniform
axes[0].hist(uniform_data, bins=30, density=True, color='skyblue', edgecolor='black', alpha=0.7)
axes[0].set_title("Continuous Uniform U(-3, 3)", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Value")
axes[0].set_ylabel("Density")
axes[0].grid(True, linestyle='--', alpha=0.5)

# 2. Normal
axes[1].hist(normal_data, bins=40, density=True, color='salmon', edgecolor='black', alpha=0.7)
axes[1].set_title("Standard Normal N(0, 1)", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Value")
axes[1].set_ylabel("Density")
axes[1].grid(True, linestyle='--', alpha=0.5)

# 3. Discrete Integers
axes[2].hist(int_data, bins=np.arange(0.5, 7.5, 1), density=True, color='lightgreen', edgecolor='black', rwidth=0.8)
axes[2].set_title("Discrete Uniform (Die Rolls 1-6)", fontsize=12, fontweight='bold')
axes[2].set_xlabel("Die Face")
axes[2].set_ylabel("Probability")
axes[2].set_xticks(range(1, 7))
axes[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 04 loaded successfully with {len(cells)} cells.")
