"""
part04_performance_einsum_distances.py - Sections 39 to 47 for Week 6 Day 35
"""

def get_cells():
    cells = []

    # 39. Memory-Safe NumPy
    cells.append(('markdown', """## 39. Memory-Safe NumPy Engineering for Large Datasets

### 1. The Realities of Production Scale
When processing gigabyte-scale feature matrices or video tensors, naive array operations will trigger `MemoryError` or exhaust swap space.
Follow these **seven core defensive memory rules**:

1. **Downcast Immediately Upon Ingestion:** Convert `float64` to `float32` (saving $50\\%$ RAM) or `int64` to `int32`/`int16` when precision limits permit.
2. **Never Materialize Broadcasted Tensors:** Use virtual broadcasting operators (`@`, `*`, `+`) rather than allocating explicit duplicate arrays with `np.tile()`.
3. **Use In-Place Operators:** `a += b` mutates the existing buffer in-place, whereas `a = a + b` creates an intermediate temporary array before rebinding.
4. **Leverage Views for Slicing and Windowing:** Slices, strides, and transpositions do not consume heap memory.
5. **Delete Unused Intermediate Tensors:** Call `del large_arr` and trigger garbage collection when intermediate data is no longer needed.
6. **Process Massive Datasets in Mini-Batches:** Never attempt an $O(N^2)$ pairwise distance calculation on $100,000$ points in a single call.
7. **Inspect `arr.nbytes` Continuously:** Profile tensor memory allocations at pipeline boundaries.
"""))

    # 40. Performance Benchmarking
    cells.append(('markdown', """## 40. Scientific Performance Benchmarking Methodology

### 1. Explanation: Why Microbenchmarks Can Mislead
When benchmarking numerical code, naive wall-clock timing can be distorted by:
* Operating system background tasks
* CPU thermal throttling and frequency scaling
* JIT or compilation warm-up
* Memory garbage collection spikes

Use `timeit` or high-resolution `time.perf_counter()` with multiple runs to compute minimum or mean execution times across identical workloads.
"""))

    cells.append(('code', """# High-Resolution Scientific Benchmarking Methodology
import time

def benchmark_routine(func, n_runs=10, warmup=2):
    \"\"\"Benchmarks a function across multiple repetitions, reporting mean and std execution time.\"\"\"
    for _ in range(warmup):
        func()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        func()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.mean(times) * 1000, np.std(times) * 1000

# Benchmark comparing Vectorized Sum vs. Python Builtin Sum
N_BENCH = 1_000_000
bench_arr = np.arange(N_BENCH, dtype=np.float64)

mean_np, std_np = benchmark_routine(lambda: np.sum(bench_arr))
mean_py, std_py = benchmark_routine(lambda: sum(bench_arr))

print(f"NumPy np.sum() : {mean_np:6.2f} ms +/- {std_np:.2f} ms")
print(f"Python sum()   : {mean_py:6.2f} ms +/- {std_py:.2f} ms")
print(f"Speedup Factor : {mean_py / mean_np:.1f}x FASTER!")
"""))

    # 41. Performance Anti-Patterns
    cells.append(('markdown', """## 41. Eight Fatal NumPy Performance Anti-Patterns

Recognizing and eliminating these eight anti-patterns will transform your code efficiency:

### Anti-Pattern 1: Repeated Dynamic Array Appending (`np.append` in a loop)
* **Flaw:** `np.append` reallocates an entirely new buffer on every iteration, leading to $O(N^2)$ quadratic complexity.
* **Fix:** Pre-allocate with `np.empty(N)` or collect into a Python list and convert once.

### Anti-Pattern 2: Repeated Column Concatenation
* **Flaw:** Calling `np.concatenate` repeatedly in feature engineering copies data continuously.
* **Fix:** Pre-allocate a 2D matrix $X$ of shape `(N, total_features)` and assign slices in-place.

### Anti-Pattern 3: Converting NumPy Arrays to Python Lists
* **Flaw:** Calling `.tolist()` or iterating over an array creates millions of boxed `PyObject` structs.
* **Fix:** Keep data in the native `ndarray` throughout the analytical pipeline.

### Anti-Pattern 4: Using `*` When `@` Was Intended
* **Flaw:** Multiplying matrices with `*` creates an unwanted Hadamard element-wise product instead of matrix dot product.

### Anti-Pattern 5: Unnecessary Full Sorting for Top-$K$ Problems
* **Flaw:** Using `np.sort` or `np.argsort` ($O(N \\log N)$) when only the top 5 values are needed.
* **Fix:** Use `np.argpartition` ($O(N)$).

### Anti-Pattern 6: Overusing `np.vectorize` Expecting Speedups
* **Flaw:** `np.vectorize` is a convenience wrapper, not a performance compiler.
* **Fix:** Write pure vector math or use Numba/Cython if custom loops are required.

### Anti-Pattern 7: Non-Contiguous Axis Traversal
* **Flaw:** Aggregating along columns of a C-contiguous matrix causes constant CPU cache misses.
* **Fix:** Use `np.asfortranarray()` or arrange operations to traverse contiguous axes.

### Anti-Pattern 8: Materializing Huge Outer Products Unnecessarily
* **Flaw:** Creating an $N \\times N$ distance tensor when only nearest-neighbor statistics are required.
* **Fix:** Compute distances in mini-batches.
"""))

    # 42. Pre-allocation
    cells.append(('markdown', """## 42. Buffer Pre-Allocation: `np.empty()` vs. Dynamic Appending

### 1. Empirical Proof: Pre-Allocation vs. Dynamic Concatenation
Let us compare dynamically growing an array 5,000 times versus pre-allocating the buffer upfront.
"""))

    cells.append(('code', """# Benchmark: Dynamic Append vs. Pre-Allocation
import time

ITERATIONS = 5_000

# Approach A: Dynamic appending (Anti-pattern!)
t0 = time.perf_counter()
growing_arr = np.array([])
for i in range(ITERATIONS):
    growing_arr = np.append(growing_arr, i * 2.0)
t1 = time.perf_counter()
time_dynamic = t1 - t0

# Approach B: Pre-allocation (Best Practice!)
t2 = time.perf_counter()
prealloc_arr = np.empty(ITERATIONS, dtype=np.float64)
for i in range(ITERATIONS):
    prealloc_arr[i] = i * 2.0
t3 = time.perf_counter()
time_prealloc = t3 - t2

print(f"Dynamic np.append in loop : {time_dynamic * 1000:6.1f} ms")
print(f"Pre-allocated buffer       : {time_prealloc * 1000:6.1f} ms")
print(f"Pre-allocation is {time_dynamic / time_prealloc:.1f}x FASTER!")
"""))

    # 43. einsum Introduction
    cells.append(('markdown', """## 43. Einstein Summation Notation (`np.einsum`): The Universal Tensor Engine

### 1. Conceptual Foundation
Developed by Albert Einstein in 1916 for General Relativity, **Einstein Summation Notation** provides a concise, expressive syntax for multidimensional linear algebra and tensor contractions.
Instead of memorizing dozens of function names (`dot`, `matmul`, `tensordot`, `trace`, `outer`, `transpose`), `einsum` represents them all through **index subscripts**:

```text
'subscripts_A,subscripts_B->output_subscripts'
```

### 2. The Two Golden Rules of Einstein Summation:
1. **Repeated Indices in Inputs that Omit from Output are SUMMED OVER:**
   If an index label (e.g. `k`) appears in the input arguments but does **not** appear after the arrow `->`, that dimension is summed (contracted) out:
   $$\\text{'ik,kj->ij'} \\implies C_{i, j} = \\sum_{k} A_{i, k} B_{k, j} \\quad (\\text{Matrix Multiplication!})$$
2. **Indices that Appear in Output are RETAINED:**
   Any index label present after `->` is preserved as an axis in the resulting tensor.
"""))

    # 44. einsum Simple Examples
    cells.append(('markdown', """## 44. `einsum` Simple Examples: Step-by-Step Character Dissection

Let us dissect the syntax character-by-character:

### Example 1: Vector Dot Product
```python
np.einsum('i,i->', a, b)
```
* `'i'`: 1D vector `a` with index $i$.
* `','`: Delimiter separating operands.
* `'i'`: 1D vector `b` with index $i$.
* `'->'`: Produces output.
* `''` (Empty output): Index $i$ is omitted, so it is summed over all elements! Result: scalar dot product $\\sum_i a_i b_i$.

### Example 2: Matrix-Vector Product ($X w$)
```python
np.einsum('ij,j->i', X, w)
```
* `'ij'`: Matrix $X$ with row index $i$ and column index $j$.
* `'j'`: Vector $w$ with index $j$.
* `'->i'`: Index $j$ is omitted (summed over); index $i$ is retained. Result: 1D vector of length $M$.
"""))

    cells.append(('code', """# Basic einsum Demonstrations
a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])

# 1. Vector Dot Product
dot_einsum = np.einsum('i,i->', a, b)
print("1. Vector Dot Product (np.einsum('i,i->', a, b)):", dot_einsum)
print("   Verification with np.dot                      :", np.dot(a, b))

# 2. Vector Outer Product: a (3,) x b (3,) -> (3, 3) matrix
outer_einsum = np.einsum('i,j->ij', a, b)
print("\\n2. Outer Product (np.einsum('i,j->ij', a, b)):\\n", outer_einsum)

# 3. Matrix-Vector Product: X (3x2) @ w (2,) -> (3,)
X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
w = np.array([0.5, 2.0])
mv_einsum = np.einsum('ij,j->i', X, w)
print("\\n3. Matrix-Vector Product (np.einsum('ij,j->i', X, w)):", mv_einsum)
print("   Verification with X @ w                               :", X @ w)
"""))

    # 45. einsum Advanced Examples
    cells.append(('markdown', """## 45. Advanced `einsum` Patterns: Trace, Diagonal, Batched Matmul & Covariance

Let us explore high-level operations that are awkward or verbose with standard matrix operators:
1. **Matrix Trace:** Summing diagonal elements $\\sum_i A_{i, i}$: `'ii->'`
2. **Matrix Diagonal Extraction:** Pulling the diagonal vector without summing: `'ii->i'`
3. **Batched Matrix Multiplication:** Multiplying a batch of matrices $B \\times M \\times K$ by $B \\times K \\times N$: `'bij,bjk->bik'`
4. **Covariance Matrix Inner Contraction:** $X^T X$ for feature matrix $X$: `'ij,ik->jk'`
"""))

    cells.append(('code', """# Advanced einsum Patterns
M = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

# 1. Matrix Trace: np.einsum('ii->', M)
trace_val = np.einsum('ii->', M)
print(f"1. Matrix Trace (Sum of diagonal 10+50+90): {trace_val}")

# 2. Diagonal Vector Extraction: np.einsum('ii->i', M)
diag_vec = np.einsum('ii->i', M)
print(f"2. Diagonal Vector: {diag_vec}")

# 3. Matrix Transpose: np.einsum('ij->ji', M)
transposed_einsum = np.einsum('ij->ji', M)
print("\\n3. Transpose via einsum:\\n", transposed_einsum)

# 4. Batched Matrix Multiplication (B=2 batches, 3x2 @ 2x4 -> 2x3x4)
batch_A = rng.normal(size=(2, 3, 2))
batch_B = rng.normal(size=(2, 2, 4))
batch_C = np.einsum('bij,bjk->bik', batch_A, batch_B)
print(f"\\n4. Batched MatMul Shape (bij,bjk->bik): {batch_C.shape}")

# 5. Feature Cross-Product (X.T @ X) without explicit transposition:
X_feats = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
xtx_einsum = np.einsum('ij,ik->jk', X_feats, X_feats)
print("\\n5. X.T @ X via einsum ('ij,ik->jk'):\\n", xtx_einsum)
print("   Verification with X_feats.T @ X_feats:\\n", X_feats.T @ X_feats)
"""))

    # 46. einsum vs Matmul
    cells.append(('markdown', """## 46. Decision Guide: `@` vs. `np.matmul()` vs. `np.einsum()`

| Dimension | `@` Operator | `np.matmul()` | `np.einsum()` |
| :--- | :--- | :--- | :--- |
| **Readability** | Exceptional (standard math syntax) | High | Requires understanding subscript notation |
| **Flexibility** | Standard 2D and batched matmul only | Standard 2D and batched matmul | Arbitrary N-D contractions, diagonals, traces, transpositions |
| **Performance** | Calls hardware-tuned BLAS (`dgemm`) | Calls hardware-tuned BLAS (`dgemm`) | Highly optimized C loop, sometimes matching BLAS |
| **Best Practice Rule** | **Default choice** for standard matrix products $A @ B$. | Use when functional syntax or kwargs are needed. | Use for **complex tensor contractions, multi-axis traces, or batched custom operations**. |
"""))

    # 47. Pairwise Distances
    cells.append(('markdown', """## 47. Vectorized Pairwise Euclidean Distances

### 1. The Mathematical Problem
Given a dataset of $N$ observations in $D$-dimensional space ($N \\times D$ feature matrix $X$), calculate the $N \\times N$ Euclidean distance matrix where:
$$D_{i, j} = \\|X_i - X_j\\|_2 = \\sqrt{\\sum_{k=1}^D (X_{i, k} - X_{j, k})^2}$$

### 2. Two Vectorized Approaches Without Python Loops:
* **Approach A (Broadcasting Difference Tensor):**
  Expand $X$ to shape $(N, 1, D)$ and $(1, N, D)$. Compute difference $(N, N, D)$, square, sum over axis $-1$, and take square root.
  * *Pros:* Direct, intuitive, highly accurate.
  * *Cons:* Materializes an intermediate $N \\times N \\times D$ tensor in memory!
* **Approach B (Algebraic Expansion via Matrix Multiplication):**
  Leverage the binomial expansion:
  $$\\|X_i - X_j\\|^2 = \\|X_i\\|^2 + \\|X_j\\|^2 - 2 \\langle X_i, X_j \\rangle$$
  Where $\\langle X_i, X_j \\rangle = X X^T$.
  * *Pros:* $O(N^2)$ memory rather than $O(N^2 D)$. Much faster BLAS execution!
"""))

    cells.append(('code', """# Pairwise Euclidean Distance Benchmark: Broadcasting vs. Matrix Expansion
N_PTS = 500
D_FEATS = 10
pts = rng.normal(size=(N_PTS, D_FEATS))

# Method A: Broadcasting (N, 1, D) - (1, N, D)
def dist_broadcasting(X):
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :] # Shape (N, N, D)
    return np.sqrt(np.sum(diff ** 2, axis=-1))

# Method B: Matrix Expansion (||x||^2 + ||y||^2 - 2*X@X.T)
def dist_algebraic(X):
    sq_norms = np.sum(X ** 2, axis=1, keepdims=True) # Shape (N, 1)
    sq_dists = sq_norms + sq_norms.T - 2.0 * (X @ X.T)
    # Clip small negative floating point rounding errors to 0
    return np.sqrt(np.maximum(sq_dists, 0.0))

# Verify numerical equivalence
dist_A = dist_broadcasting(pts)
dist_B = dist_algebraic(pts)
max_discrepancy = np.max(np.abs(dist_A - dist_B))

print(f"Max Discrepancy between Broadcasting and Algebraic: {max_discrepancy:.2e}")

# Performance Comparison
t0 = time.perf_counter()
for _ in range(10):
    dist_broadcasting(pts)
t1 = time.perf_counter()

t2 = time.perf_counter()
for _ in range(10):
    dist_algebraic(pts)
t3 = time.perf_counter()

print(f"Broadcasting Approach Time : {(t1 - t0)*100:.2f} ms")
print(f"Algebraic BLAS Approach Time: {(t3 - t2)*100:.2f} ms")
print(f"Algebraic BLAS is { (t1 - t0) / (t3 - t2):.1f}x FASTER!")
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 04 loaded successfully with {len(cells)} cells.")
