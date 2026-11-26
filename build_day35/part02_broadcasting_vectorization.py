"""
part02_broadcasting_vectorization.py - Sections 17 to 26 for Week 6 Day 35
"""

def get_cells():
    cells = []

    # 17. Advanced Broadcasting
    cells.append(('markdown', """## 17. Advanced Tensor Broadcasting Mechanics

### 1. Multi-Dimensional Dimensional Alignment
In production Deep Learning and Computer Vision, broadcasting operates across 3D, 4D, and 5D tensors:
* Image Batch: `(Batch_Size, Channels, Height, Width) = (64, 3, 224, 224)`
* Channel Normalization Mean: `(3, 1, 1)`
* Broadcast Result: `(64, 3, 224, 224)`

### 2. High-Dimensional Trailing Alignment Rule:
NumPy aligns shapes from right to left:
```text
Tensor A:   ( 64,   3,  224,  224 )
Tensor B:   (       3,    1,    1 )  --> Prepends 1: ( 1, 3, 1, 1 )
Alignment:   64=1   3=3  224=1 224=1
Result:     ( 64,   3,  224,  224 )
```
Any axis of size 1 repeats along that dimension by assigning a byte stride of 0 in the C-struct, consuming zero additional RAM.
"""))

    # 18. Broadcasting Shape Analysis (15 Rigorous Test Cases)
    cells.append(('markdown', """## 18. Broadcasting Shape Analysis: 15 Rigorous Test Cases

Determine whether the following tensor shape combinations broadcast successfully, and predict the resulting shape:

| # | Shape A | Shape B | Broadcasts? | Result Shape | Mathematical Explanation |
| :-: | :--- | :--- | :-: | :--- | :--- |
| **1** | `(8, 1, 6, 1)` | `(7, 1, 5)` | **YES** | `(8, 7, 6, 5)` | Shape B prepended to `(1, 7, 1, 5)`. Dimensions 1 expand to 7, 6, 5. |
| **2** | `(5, 4)` | `(4,)` | **YES** | `(5, 4)` | `(4,)` prepended to `(1, 4)`. Trailing dimension 4 matches; axis 0 expands to 5. |
| **3** | `(5, 4)` | `(5,)` | **NO** | *Fails* | `(5,)` prepended to `(1, 5)`. Trailing dimensions 4 and 5 mismatch (neither is 1). |
| **4** | `(5, 4)` | `(5, 1)` | **YES** | `(5, 4)` | Axis 1 of size 1 expands across all 4 columns. |
| **5** | `(15, 3, 5)` | `(15, 1, 5)` | **YES** | `(15, 3, 5)` | Axis 1 expands from 1 to 3; axes 0 and 2 match exactly. |
| **6** | `(15, 3, 5)` | `(3, 5)` | **YES** | `(15, 3, 5)` | Shape B prepended to `(1, 3, 5)`. Leading axis expands to 15. |
| **7** | `(15, 3, 5)` | `(3, 1)` | **YES** | `(15, 3, 5)` | Prepended to `(1, 3, 1)`. Axis 0 expands to 15, axis 2 expands to 5. |
| **8** | `(3, 1, 4)` | `(2, 4)` | **YES** | `(3, 2, 4)` | Shape B prepended to `(1, 2, 4)`. Axis 1 expands to 2, axis 0 expands to 3. |
| **9** | `(10, 1, 1)` | `(1, 20, 30)` | **YES** | `(10, 20, 30)` | Mutually orthogonal expansion across all three axes. |
| **10** | `(10, 5)` | `(10, 2)` | **NO** | *Fails* | Trailing dimensions 5 and 2 mismatch (neither is 1). |
| **11** | `(1, 1, 1)` | `(128, 64, 32)`| **YES** | `(128, 64, 32)`| Scalar-like singleton expands across all three dimensions. |
| **12** | `(4, 3, 2)` | `(2,)` | **YES** | `(4, 3, 2)` | `(2,)` aligns with trailing axis; outer axes 4 and 3 broadcast. |
| **13** | `(4, 3, 2)` | `(3, 1)` | **YES** | `(4, 3, 2)` | Prepended to `(1, 3, 1)`. Axis 0 expands to 4, axis 2 expands to 2. |
| **14** | `(256, 256, 3)`| `(3,)` | **YES** | `(256, 256, 3)`| RGB color channel vector broadcasts across all spatial pixels. |
| **15** | `(256, 256, 3)`| `(256,)` | **NO** | *Fails* | Trailing dimensions 3 and 256 mismatch. |
"""))

    # 19. np.broadcast_shapes()
    cells.append(('markdown', """## 19. Pre-Flight Validation with `np.broadcast_shapes()`

### 1. Explanation
In large machine learning pipelines, running an incompatible tensor operation after hours of data loading causes costly pipeline crashes.
NumPy provides **`np.broadcast_shapes(*shapes)`** to validate and compute the resulting shape **without instantiating or allocating any memory**:
"""))

    cells.append(('code', """# Pre-Flight Pipeline Shape Validation with np.broadcast_shapes
shape_a = (64, 1, 224, 224)
shape_b = (3, 1, 1)

# Validate compatibility and predict resulting shape
result_shape = np.broadcast_shapes(shape_a, shape_b)
print("Shape A       :", shape_a)
print("Shape B       :", shape_b)
print("Predicted Output Shape:", result_shape)

# Incompatible shape verification:
incompatible_shape = (5, 4)
try:
    np.broadcast_shapes(shape_a, incompatible_shape)
except ValueError as e:
    print("\\nIncompatible Shape Caught Safely Before Memory Allocation:")
    print(" ", e)
"""))

    # 20. Explicit Broadcasting
    cells.append(('markdown', """## 20. Explicit Broadcasting: `np.broadcast_to()`

### 1. Explanation: Zero-Copy Stride Replication
`np.broadcast_to(array, shape)` creates an explicit broadcasted view of an existing array into a larger shape.
* **Memory Footprint:** It consumes $0$ extra bytes of buffer memory because it sets the byte strides of the expanded dimensions to `0`!
* **Read-Only Safety:** The resulting array has `WRITEABLE = False` to prevent a single modification from corrupting all virtual cells.
"""))

    cells.append(('code', """# Explicit Zero-Copy Broadcasting via np.broadcast_to
base_vector = np.array([1, 2, 3])
print(f"Base Vector: {base_vector} | Shape: {base_vector.shape} | Bytes: {base_vector.nbytes}")

# Broadcast 1D vector of shape (3,) to 2D matrix of shape (4, 3)
broadcasted_matrix = np.broadcast_to(base_vector, (4, 3))

print("\\nBroadcasted View (Shape 4x3):\\n", broadcasted_matrix)
print("Shares memory with base_vector :", broadcasted_matrix.base is base_vector)
print("Byte Strides of Broadcasted View:", broadcasted_matrix.strides)
print("Is Writeable?                  :", broadcasted_matrix.flags.writeable)
"""))

    # 21. Vectorization — Advanced
    cells.append(('markdown', """## 21. Advanced SIMD Vectorization Patterns

### 1. The Vectorization Spectrum
True vectorization replaces scalar Python loops with compiled SIMD instructions:
* **Level 1:** Elementary arithmetic (`arr * 2`)
* **Level 2:** Multi-axis broadcasting (`matrix - col_means[:, None]`)
* **Level 3:** Universal function accumulation (`np.add.accumulate`)
* **Level 4:** Matrix contractions (`X @ w`)
* **Level 5:** Einstein tensor contractions (`np.einsum`)
"""))

    # 22. Loop -> Vectorize Lab (10 Real-World Benchmarks)
    cells.append(('markdown', """## 22. Loop-to-Vectorization Lab: 10 Industrial Refactorings

We will systematically benchmark and refactor 10 classic data science operations from slow Python loops to vectorized NumPy:
1. **Sales Tax Application**
2. **Column Standardization**
3. **Weighted Portfolio Scoring**
4. **Temperature Conversion**
5. **Observation Clipping**
6. **Euclidean Distance to Origin**
7. **Threshold Event Detection**
8. **Lagged Differencing**
9. **Log-Transform Feature Scaling**
10. **Linear Model Predictions**
"""))

    cells.append(('code', """# 10 Loop-to-Vectorization Benchmarks
import time

N = 200_000
test_data = rng.uniform(10.0, 100.0, size=N)
weights_vec = rng.uniform(0.1, 1.0, size=N)

print("=" * 65)
print(f"BENCHMARKING 10 DATA SCIENCE OPERATIONS (N = {N:,} items)")
print("=" * 65)

benchmarks = [
    # 1. Tax Application (tax = price * 0.0825)
    ("1. Sales Tax Application",
     lambda: [p * 0.0825 for p in test_data],
     lambda: test_data * 0.0825),

    # 2. Temperature Conversion (C to F)
    ("2. Temperature Conversion",
     lambda: [(c * 9/5) + 32 for c in test_data],
     lambda: (test_data * 9/5) + 32),

    # 3. Weighted Dot Product
    ("3. Weighted Scoring",
     lambda: sum(test_data[i] * weights_vec[i] for i in range(N)),
     lambda: np.dot(test_data, weights_vec)),

    # 4. Outlier Threshold Clipping (> 80 clamped to 80)
    ("4. Threshold Clamping",
     lambda: [80.0 if x > 80.0 else x for x in test_data],
     lambda: np.clip(test_data, None, 80.0)),

    # 5. Distance to Origin (sqrt(x^2 + y^2))
    ("5. Distance Calculation",
     lambda: [ (test_data[i]**2 + weights_vec[i]**2)**0.5 for i in range(N) ],
     lambda: np.sqrt(test_data**2 + weights_vec**2)),

    # 6. Boolean Event Detection (val > 50)
    ("6. Event Detection Mask",
     lambda: [x > 50.0 for x in test_data],
     lambda: test_data > 50.0),

    # 7. Logarithmic Transformation log(1 + x)
    ("7. Log Transform",
     lambda: [np.log(1.0 + x) for x in test_data[:50_000]],
     lambda: np.log1p(test_data[:50_000])),

    # 8. Lagged Differences (x[t] - x[t-1])
    ("8. Lagged Differencing",
     lambda: [test_data[i] - test_data[i-1] for i in range(1, len(test_data[:50_000]))],
     lambda: np.diff(test_data[:50_000])),

    # 9. Polynomial Evaluation 3x^2 - 2x + 5
    ("9. Polynomial Evaluation",
     lambda: [3*x**2 - 2*x + 5 for x in test_data[:50_000]],
     lambda: 3*(test_data[:50_000]**2) - 2*test_data[:50_000] + 5),

    # 10. Normalization (x - min) / (max - min)
    ("10. Min-Max Normalization",
     lambda: [(x - 10.0) / 90.0 for x in test_data[:50_000]],
     lambda: (test_data[:50_000] - 10.0) / 90.0)
]

for title, loop_fn, vec_fn in benchmarks:
    t0 = time.perf_counter()
    loop_fn()
    t1 = time.perf_counter()
    loop_time = t1 - t0

    t2 = time.perf_counter()
    vec_fn()
    t3 = time.perf_counter()
    vec_time = t3 - t2

    speedup = loop_time / vec_time if vec_time > 0 else 1.0
    print(f"{title:28s} | Loop: {loop_time*1000:6.1f} ms | Vec: {vec_time*1000:5.2f} ms | Speedup: {speedup:5.1f}x")
print("=" * 65)
"""))

    # 23. np.vectorize Deep Dive
    cells.append(('markdown', """## 23. The `np.vectorize` Fallacy: Convenience vs. Performance

### 1. Explanation: Why `np.vectorize` is NOT Fast
A dangerous and ubiquitous myth in Python data science is that wrapping a Python function in `np.vectorize()` makes it run at C speed.
**It does not!**
* `np.vectorize()` is fundamentally an ergonomic convenience tool that allows a scalar Python function to accept array arguments.
* Internally, it executes a **standard Python `for` loop** over the array, calling the Python interpreter on every single element!

### 2. The Benchmark: Python Loop vs. `np.vectorize` vs. True Vectorization
"""))

    cells.append(('code', """# The np.vectorize Myth Exposed
def custom_math(x):
    if x > 50:
        return x * 1.5
    else:
        return x * 0.5

# 1. np.vectorize wrapper
vec_custom_math = np.vectorize(custom_math)

# Test array of 100,000 floats
sample_arr = rng.uniform(0, 100, size=100_000)

# Benchmark 1: Python list comprehension
t0 = time.perf_counter()
res_py = [custom_math(x) for x in sample_arr]
t1 = time.perf_counter()

# Benchmark 2: np.vectorize
t2 = time.perf_counter()
res_np_vec = vec_custom_math(sample_arr)
t3 = time.perf_counter()

# Benchmark 3: True NumPy Vectorization (np.where)
t4 = time.perf_counter()
res_true_vec = np.where(sample_arr > 50, sample_arr * 1.5, sample_arr * 0.5)
t5 = time.perf_counter()

print(f"1. Pure Python Comprehension : {(t1 - t0)*1000:6.2f} ms")
print(f"2. np.vectorize Wrapper      : {(t3 - t2)*1000:6.2f} ms (NO SPEEDUP!)")
print(f"3. True Vectorized np.where  : {(t5 - t4)*1000:6.2f} ms")
print(f"-> True vectorization is {(t3 - t2) / (t5 - t4):.1f}x FASTER than np.vectorize!")
"""))

    # 24. Conditional Vectorization
    cells.append(('markdown', """## 24. Conditional Vectorization: Business Logic Without Loops

### 1. Explanation
Complex business logic (e.g. credit risk scoring, insurance premium underwriting, pricing rules) often features cascading conditions:
* Use `np.select()` for multiple sequential priority rules.
* Use `np.where()` for binary conditions.
* Use boolean masks for selective subsets.
"""))

    cells.append(('code', """# Multi-Feature Credit Underwriting Engine
# Dataset: 6 applicants x 3 features [CreditScore, DebtToIncome, AnnualIncome($k)]
applicants = np.array([
    [750, 0.22, 110], # Prime
    [620, 0.45, 45],  # High Risk
    [810, 0.15, 140], # Super Prime
    [580, 0.52, 38],  # Subprime Reject
    [690, 0.32, 75],  # Near Prime
    [640, 0.38, 60]   # Moderate
])

scores = applicants[:, 0]
dti    = applicants[:, 1]
income = applicants[:, 2]

# Cascading credit decisioning conditions
conditions = [
    (scores >= 750) & (dti <= 0.25),          # Tier 1: Automated Prime Approval
    (scores >= 680) & (dti <= 0.35),          # Tier 2: Standard Approval
    (scores >= 620) & (income >= 50),         # Tier 3: Manual Review
]

actions = [
    "AUTO-APPROVE: Prime Rate (4.5%)",
    "APPROVE: Standard Rate (6.5%)",
    "REFER: Manual Underwriter Review"
]

decisions = np.select(conditions, actions, default="DECLINE: Subprime Profile")

print("Vectorized Credit Underwriting Decisions:")
print("-" * 65)
for i, d in enumerate(decisions):
    print(f"Applicant #{i+1} [Score={scores[i]:.0f}, DTI={dti[i]:.2f}] -> {d}")
"""))

    # 25. Cumulative Operations
    cells.append(('markdown', """## 25. Cumulative Operations: `cumsum`, `cumprod`, and `accumulate`

### 1. Explanation
* `np.cumsum(arr, axis=...)`: Running cumulative sum (cumulative revenue, volume).
* `np.cumprod(arr, axis=...)`: Running cumulative product (compound portfolio returns).
* `np.minimum.accumulate(arr)`: Running watermark low (maximum drawdown analysis).
* `np.maximum.accumulate(arr)`: Running peak watermark (peak high in time series).
"""))

    cells.append(('code', """# Cumulative Financial Portfolio Analytics
# Daily percentage returns for 6 trading days: [+1.5%, -0.8%, +2.1%, -1.2%, +0.5%, +3.0%]
daily_returns = np.array([0.015, -0.008, 0.021, -0.012, 0.005, 0.030])

# Cumulative portfolio growth multipliers (starting at $10,000 base)
growth_factors = 1.0 + daily_returns
cum_growth = np.cumprod(growth_factors)
portfolio_val = 10_000 * cum_growth

# Running Peak Watermark
peak_watermark = np.maximum.accumulate(portfolio_val)

# Drawdown from peak
drawdown_pct = ((portfolio_val - peak_watermark) / peak_watermark) * 100.0

print("Day-by-Day Portfolio Tracking:")
print("-" * 60)
for day in range(len(daily_returns)):
    print(f"Day {day+1}: Ret={daily_returns[day]:+5.1%} | Value=${portfolio_val[day]:9.2f} | Peak=${peak_watermark[day]:9.2f} | DD={drawdown_pct[day]:5.2f}%")
"""))

    # 26. Differences
    cells.append(('markdown', """## 26. Discrete Differences with `np.diff()`

### 1. Explanation
`np.diff(a, n=1, axis=-1)` computes the $n$-th discrete difference along an axis:
* $n=1$: First difference $\\Delta x_t = x_t - x_{t-1}$ (velocity, daily price change, stationary time series).
* $n=2$: Second difference $\\Delta^2 x_t = \\Delta x_t - \\Delta x_{t-1}$ (acceleration, convexity).
* The resulting array length along that axis decreases by $n$.
"""))

    cells.append(('code', """# Discrete Differencing in Time Series
daily_stock_prices = np.array([100.0, 102.5, 101.0, 105.0, 104.5, 108.0])
print("Daily Stock Prices:", daily_stock_prices)

# First difference: Daily absolute price change
delta_p = np.diff(daily_stock_prices, n=1)
print("\\n1st Difference (Daily Price Delta)  :", delta_p)

# Second difference: Price acceleration / curvature
delta_2p = np.diff(daily_stock_prices, n=2)
print("2nd Difference (Price Acceleration) :", delta_2p)
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 02 loaded successfully with {len(cells)} cells.")
