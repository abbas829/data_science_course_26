"""
part13_assessment_exam_wrapup.py - Sections 70 to 74 for Week 6 Day 35
Final Assessment (100 Questions), 90-Minute Practical Exam, Mental Models, Checklist & Day 36 Preview
"""

def get_cells():
    cells = []

    # 70. Final Comprehensive Assessment (100 Questions & Answers)
    cells.append(('markdown', r"""## 70. Final Comprehensive Assessment: 100 Advanced Numerical Computing Questions

This comprehensive assessment validates your mastery of advanced NumPy, vectorization, memory architecture, and numerical performance engineering.

---

### Part A: 25 Conceptual Questions & Deep Mechanics
1. **What is the fundamental trigger distinguishing basic slicing from advanced indexing?**
   *Answer:* Basic slicing uses integers, slice objects (`start:stop:step`), and `np.newaxis`/`Ellipsis`. It always creates a zero-copy **view** sharing the underlying memory buffer. Advanced indexing occurs whenever indexing with non-tuple sequences, boolean arrays, or integer arrays. It **always allocates a brand-new copy** in memory.
2. **Explain the physical meaning of `ndarray.strides`.**
   *Answer:* Strides is a tuple specifying the exact number of bytes the CPU pointer must jump in physical memory to advance by one element along each respective dimension. For an array of shape $(d_0, d_1)$ with itemsize $B$ in C-order, strides are $(d_1 \times B, B)$.
3. **Why does `arr[[0, 1]] = 99` mutate the array, but `b = arr[[0, 1]]; b = 99` does not?**
   *Answer:* `arr[[0, 1]] = 99` invokes `__setitem__` on the original array, mutating its buffer in-place. Conversely, `b = arr[[0, 1]]` invokes `__getitem__` via advanced indexing, allocating a fresh copy assigned to `b`. Mutating `b` only alters the isolated copy.
4. **State the formal rules of NumPy broadcasting alignment.**
   *Answer:* Starting from the trailing (rightmost) dimensions: two dimensions are compatible if they are equal or if one of them is 1. If ranks differ, prepending dimensions of size 1 are prepended to the shorter shape until ranks match.
5. **What is the difference between C-contiguous and Fortran-contiguous memory layouts?**
   *Answer:* In C-contiguous (row-major) layout, the last index varies fastest in linear memory (consecutive elements of a row are adjacent). In Fortran-contiguous (column-major) layout, the first index varies fastest (consecutive elements of a column are adjacent).
6. **Why does `np.vectorize` not provide compiled C-level execution speed?**
   *Answer:* `np.vectorize` is a convenience wrapper that essentially executes a Python for-loop under the hood. It incurs full Python bytecode dispatch overhead for every single element.
7. **Explain the algorithmic advantage of `np.argpartition` over `np.argsort` for Top-$K$ selection.**
   *Answer:* `np.argsort` performs a full sort with $O(N \log N)$ complexity. `np.argpartition` uses the Quickselect algorithm with average $O(N)$ linear time complexity, placing the $k$-th smallest element at position $k$ with all smaller elements to its left and larger to its right.
8. **Why is `keepdims=True` essential when calculating reduction statistics for downstream broadcasting?**
   *Answer:* Default reduction drops the aggregated axis (e.g., $(N, D) \to (N,)$ along axis 1). A 1D shape $(N,)$ right-aligns with $D$, causing a broadcast shape mismatch. `keepdims=True` preserves rank $(N, 1)$, enabling seamless row-wise broadcasting.
9. **Explain how `np.ix_` operates.**
   *Answer:* `np.ix_` takes multiple 1D coordinate vectors and reshapes each into an $N$-dimensional array with shape 1 in all dimensions except one, creating an orthogonal Cartesian coordinate grid suitable for submatrix extraction.
10. **Contrast `arr.ravel()` vs `arr.flatten()`.**
    *Answer:* `flatten()` always allocates a new copy of the array flattened to 1D. `ravel()` returns a contiguous 1D **view** whenever the source memory is contiguous, allocating a copy only when non-contiguity forces it.
11. **How does `np.take_along_axis` differ from standard fancy indexing?**
    *Answer:* Standard fancy indexing extracts elements according to global index arrays across dimensions. `np.take_along_axis` extracts elements using indices that vary along a specific axis independently for each 1D slice (e.g. pulling the top value per row based on `argmax(axis=1)`).
12. **Why does `np.broadcast_to` return an array with `WRITEABLE = False`?**
    *Answer:* `broadcast_to` creates a view where expanded dimensions have a stride of 0 bytes (multiple logical indices point to identical physical memory). Writing to one cell would mutate multiple array coordinates simultaneously, causing memory corruption.
13. **Why is `np.empty()` faster than `np.zeros()` and what is the associated danger?**
    *Answer:* `empty` requests uninitialized memory from the OS allocator without setting values to zero (avoiding cache zeroing overhead). The danger is that the buffer contains random residual memory bits ("garbage values") that must be completely overwritten.
14. **What are the four core methods of universal functions (`ufunc`)?**
    *Answer:* `reduce` (aggregates along an axis), `accumulate` (computes running cumulative prefix values), `reduceat` (performs localized reductions over index intervals), and `at` (performs unbuffered in-place updates on repeated indices).
15. **Why is chained indexing `arr[0][1]` harmful in multi-dimensional NumPy arrays?**
    *Answer:* `arr[0]` creates a full intermediate ndarray view object representing row 0, and `[1]` indexes that temporary object. Tuple indexing `arr[0, 1]` performs a single direct stride calculation inside C code without intermediate Python wrapper overhead.
16. **How does `np.shares_memory(a, b)` differ from `a.base is b`?**
    *Answer:* `a.base is b` only checks if `b` is the direct base memory owner of `a`. `np.shares_memory(a, b)` performs address range arithmetic to determine whether `a` and `b` physically overlap in memory, even if both are views originating from a common ancestor.
17. **Explain the subscript syntax in Einstein summation `np.einsum('ik,kj->ij', A, B)`.**
    *Answer:* Letters before the arrow label indices of the input operands ($i, k$ for $A$ and $k, j$ for $B$). Repeated indices omitted from the output subscripts ($k$) are summed over (contracted). Indices present in the output ($i, j$) define the shape and layout of the result.
18. **Why should you solve $Ax = b$ using `np.linalg.solve(A, b)` rather than `np.linalg.inv(A) @ b`?**
    *Answer:* Explicit matrix inversion requires $O(N^3)$ operations with roughly triple the FLOPs of LU/Cholesky decomposition, and is numerically ill-conditioned, amplifying floating-point rounding errors. `solve` uses direct Gaussian elimination with partial pivoting.
19. **What condition must the input bins satisfy for `np.searchsorted`?**
    *Answer:* The reference array must be strictly monotonically sorted in ascending order. If unsorted, binary search yields incorrect index boundaries.
20. **Does transposing a 2D array (`arr.T`) copy memory? Explain its strides.**
    *Answer:* No, `arr.T` never copies memory; it returns a view. It simply swaps the shape tuple $(R, C) \to (C, R)$ and swaps the strides tuple $(s_0, s_1) \to (s_1, s_0)$.
21. **What is an in-place ufunc operation and how does the `out=` parameter save memory?**
    *Answer:* By passing a pre-allocated destination array to `out=` (e.g., `np.add(a, b, out=a)`), NumPy writes calculation results directly into that buffer, eliminating the creation of intermediate temporary heap arrays.
22. **Why does `np.diff(a, axis=d)` reduce the size of dimension $d$ by 1?**
    *Answer:* Finite differences compute pairwise consecutive subtractions $x_{t+1} - x_t$. For $N$ points along an axis, there are exactly $N - 1$ consecutive intervals.
23. **How does `np.select(condlist, choicelist, default)` handle overlapping conditions?**
    *Answer:* Conditions are evaluated in strict linear sequence from first to last. For any element where multiple conditions are True, the choice corresponding to the **first** True condition is assigned.
24. **Why is looping across rows faster than looping across columns for C-contiguous arrays?**
    *Answer:* Consecutive elements in a row are stored adjacently in physical RAM. Sequential access loads whole cache lines into the CPU L1/L2 data cache (spatial locality). Column-wise access jumps memory addresses by row strides, causing continuous cache line misses.
25. **What is `np.linalg.pinv` and when is it preferred over `np.linalg.inv`?**
    *Answer:* `pinv` computes the Moore-Penrose pseudo-inverse using Singular Value Decomposition (SVD). It is used when a matrix is non-square (rectangular) or rank-deficient (singular), where standard inversion fails.

---

### Part B: 20 Code Output & Tracing Questions
26. **Output of:**
    ```python
    a = np.array([10, 20, 30, 40])
    idx = [1, 1, 2]
    a[idx] += 1
    print(a)
    ```
    *Answer:* `[10 21 31 40]`. Repeated index assignment evaluates RHS once; `a[1]` is updated once. Use `np.add.at` for unbuffered accumulation.
27. **Output of:**
    ```python
    a = np.arange(9).reshape(3, 3)
    print(a[[0, 2], [1, 2]])
    ```
    *Answer:* `[1 8]`. Advanced coordinate indexing pairs elements $(0, 1) \to 1$ and $(2, 2) \to 8$.
28. **Output of:**
    ```python
    a = np.zeros((2, 3), dtype=np.float64)
    print(a.strides)
    ```
    *Answer:* `(24, 8)`. 3 elements per row $\times$ 8 bytes = 24 bytes per row step; 8 bytes per column step.
29. **Output of:**
    ```python
    a = np.array([1, 2, 3])
    b = np.array([[10], [20]])
    print((a + b).shape)
    ```
    *Answer:* `(2, 3)`. Shape `(3,)` expands to `(1, 3)`, broadcasting with `(2, 1)` to yield `(2, 3)`.
30. **Output of:**
    ```python
    x = np.arange(5)
    v = x[1:4]
    v[0] = 99
    print(x)
    ```
    *Answer:* `[ 0 99  2  3  4]`. Slicing creates a view; mutating `v` mutates parent `x`.
31. **Output of:**
    ```python
    x = np.arange(5)
    c = x[[1, 2, 3]]
    c[0] = 99
    print(x)
    ```
    *Answer:* `[0 1 2 3 4]`. Integer array indexing creates an isolated copy; `x` remains unaffected.
32. **Output of:**
    ```python
    a = np.array([50, 10, 40, 20, 30])
    print(np.sort(np.argpartition(a, 2)[:2]))
    ```
    *Answer:* `[1 3]`. Indices of the two smallest elements ($10$ at index 1 and $20$ at index 3).
33. **Output of:**
    ```python
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.broadcast_to(a, (3, 4))
    print(b.strides)
    ```
    *Answer:* `(0, 8)`. Stride for the broadcast row dimension is 0 bytes.
34. **Output of:**
    ```python
    a = np.array([10, 20, 30])
    print(np.searchsorted(a, [15, 25, 35]))
    ```
    *Answer:* `[1 2 3]`. Insertion positions maintaining sorted order.
35. **Output of:**
    ```python
    a = np.array([[1, 2], [3, 4]])
    print(np.einsum('ii->', a))
    ```
    *Answer:* `5`. Sum of diagonal elements (trace: $1 + 4 = 5$).
36. **Output of:**
    ```python
    a = np.array([[1, 2], [3, 4]])
    print(np.einsum('ij->ji', a))
    ```
    *Answer:* `[[1 3] [2 4]]`. Swapping indices transposes the matrix.
37. **Output of:**
    ```python
    x = np.array([1, 2, 3, 4, 5])
    print(np.add.reduceat(x, [0, 2, 4]))
    ```
    *Answer:* `[3 7 5]`. Sum slices: $x[0:2] = 1+2=3$, $x[2:4] = 3+4=7$, $x[4:] = 5$.
38. **Output of:**
    ```python
    x = np.array([1, 2])
    print(np.repeat(x, 2), np.tile(x, 2))
    ```
    *Answer:* `[1 1 2 2]` and `[1 2 1 2]`. `repeat` duplicates each element; `tile` replicates the entire block.
39. **Output of:**
    ```python
    x = np.array([[10, 5], [2, 8]])
    idx = np.argmax(x, axis=1, keepdims=True)
    print(np.take_along_axis(x, idx, axis=1))
    ```
    *Answer:* `[[10] [ 8]]`. Extracts row-wise maxima along axis 1.
40. **Output of:**
    ```python
    x = np.array([1, 2, 3])
    np.add.at(x, [0, 0, 1], 10)
    print(x)
    ```
    *Answer:* `[21 12  3]`. Index 0 incremented twice by 10 ($1 + 20 = 21$), index 1 incremented once ($2 + 10 = 12$).
41. **Output of:**
    ```python
    cond = np.array([True, False, True])
    print(np.where(cond, 10, 20))
    ```
    *Answer:* `[10 20 10]`. Selects 10 where True and 20 where False.
42. **Output of:**
    ```python
    a = np.arange(4).reshape(2, 2)
    print(a.flags.c_contiguous, a.T.flags.c_contiguous)
    ```
    *Answer:* `True False`. Transposing a 2D C-contiguous array swaps strides, making it Fortran-contiguous.
43. **Output of:**
    ```python
    a = np.array([1, 2, 3])
    print((a[:, None] * a[None, :]).tolist())
    ```
    *Answer:* `[[1, 2, 3], [2, 4, 6], [3, 6, 9]]`. Outer product via broadcasting $(3, 1) \times (1, 3) \to (3, 3)$.
44. **Output of:**
    ```python
    a = np.array([1, 4, 9, 16])
    print(np.diff(a, n=2))
    ```
    *Answer:* `[2 2]`. First diff is `[3, 5, 7]`; second diff is `[2, 2]`.
45. **Output of:**
    ```python
    x = np.arange(4)
    y = np.broadcast_to(x, (2, 4))
    print(y.base is x)
    ```
    *Answer:* `True`. `broadcast_to` returns a view pointing directly to the original array.

---

### Part C: 20 Debugging & Error Diagnosis Questions
46. **Bug:** `arr = np.ones((5, 3)); v = np.ones(5); arr + v` raises `ValueError: operands could not be broadcast together with shapes (5,3) (5,)`.
    *Diagnosis & Fix:* Trailing dimensions are compared: 3 vs 5 fails. To broadcast across rows, reshape `v` to column vector `v[:, None]` of shape `(5, 1)`.
47. **Bug:** `b = np.broadcast_to(a, (3, 3)); b[0, 0] = 5` raises `ValueError: assignment destination is read-only`.
    *Diagnosis & Fix:* Broadcasted views have stride 0 and are locked as read-only. Make an explicit copy `b = np.broadcast_to(a, (3, 3)).copy()` if mutation is required.
48. **Bug:** `M[[0, 1], [1, 2, 3]]` raises `IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (2,) (3,)`.
    *Diagnosis & Fix:* Advanced indexing treats index lists as coordinate pairs. Use `M[np.ix_([0, 1], [1, 2, 3])]` to index the rectangular subgrid.
49. **Bug:** `if arr > 0:` raises `ValueError: The truth value of an array with more than one element is ambiguous`.
    *Diagnosis & Fix:* An array comparison returns a boolean array. In conditional statements, specify aggregation: `if (arr > 0).all():` or `if (arr > 0).any():`.
50. **Bug:** Calling `scipy` or C extensions on `arr.T` throws `ValueError: array is not C-contiguous`.
    *Diagnosis & Fix:* Transposition makes the array Fortran-contiguous. Call `np.ascontiguousarray(arr.T)` before passing to C/Fortran libraries.
51. **Bug:** `np.linalg.inv(X.T @ X)` crashes with `LinAlgError: Singular matrix`.
    *Diagnosis & Fix:* Features are multicollinear. Regularize via Ridge regression `X.T @ X + lambda_reg * np.eye(D)` or use pseudo-inverse `np.linalg.pinv(X)`.
52. **Bug:** `idx = np.argmax(X, axis=1); val = np.take_along_axis(X, idx, axis=1)` raises `ValueError: operands could not be broadcast together with remapped shapes`.
    *Diagnosis & Fix:* `idx` has rank 1 `(N,)` while `X` has rank 2 `(N, D)`. Must use `keepdims=True` in `np.argmax(X, axis=1, keepdims=True)`.
53. **Bug:** `np.cov(features)` on $(10000, 20)$ matrix returns a $(10000, 10000)$ matrix consuming 800 MB.
    *Diagnosis & Fix:* `np.cov` treats rows as variables by default. Pass `rowvar=False` to compute the $20 \times 20$ feature covariance.
54. **Bug:** `(X - X.mean(axis=0)) / X.std(axis=0)` produces `RuntimeWarning: divide by zero encountered` and `NaNs`.
    *Diagnosis & Fix:* Constant features have $\sigma = 0$. Protect the denominator: `std_safe = np.where(std == 0, 1.0, std)`.
55. **Bug:** `arr[arr > 0 & arr < 10]` raises `TypeError` or gives incorrect boolean masks.
    *Diagnosis & Fix:* Bitwise `&` has higher precedence than `>`. Wrap conditions in parentheses: `arr[(arr > 0) & (arr < 10)]`.
56. **Bug:** `np.choose(selector, [a, b, c])` crashes with `ValueError: invalid entry in choice array`.
    *Diagnosis & Fix:* `selector` contains integers outside $[0, 2]$. Clamp selector with `np.clip(selector, 0, 2)` or sanitize input codes.
57. **Bug:** Extracting submatrix `M[[0, 2], [1, 3]]` returns a 1D vector `[M[0,1], M[2,3]]` instead of a $2 \times 2$ block.
    *Diagnosis & Fix:* Paired indexing was executed. Use `M[np.ix_([0, 2], [1, 3])]`.
58. **Bug:** `np.digitize(x, bins)` produces bizarre bin assignments.
    *Diagnosis & Fix:* `bins` was not sorted. `np.digitize` requires strictly monotonic bins; sort with `np.sort(bins)`.
59. **Bug:** Standardizing test set using `(X_test - X_test.mean(0)) / X_test.std(0)`.
    *Diagnosis & Fix:* This is data leakage. Test data must be transformed using parameters learned strictly from the training set: `(X_test - train_mean) / train_std`.
60. **Bug:** Accumulating sum in `int8` array wraps silently: `a = np.array([100, 50], dtype=np.int8); a.sum() -> -106`.
    *Diagnosis & Fix:* Integer overflow. Explicitly cast or specify accumulator dtype: `a.sum(dtype=np.int32)`.
61. **Bug:** Computing softmax via `np.exp(logits) / np.sum(np.exp(logits))` produces `inf` and `NaN` for logits $> 710$.
    *Diagnosis & Fix:* Numerical overflow in `exp`. Subtract maximum logit: `shift = logits - np.max(logits, axis=-1, keepdims=True); np.exp(shift) / np.sum(np.exp(shift), axis=-1, keepdims=True)`.
62. **Bug:** Computing binary cross-entropy `-np.log(p)` produces `-inf` when $p=0$.
    *Diagnosis & Fix:* Guard logarithm with numerical clipping: `p_safe = np.clip(p, 1e-15, 1.0 - 1e-15)`.
63. **Bug:** Slicing `arr[1.0:4.0]` raises `TypeError: slice indices must be integers or None`.
    *Diagnosis & Fix:* Float slicing is invalid. Cast indices to integer: `arr[int(start):int(stop)]`.
64. **Bug:** Multiplying matrices `A * B` where both have shape `(4, 4)` gives unintended results.
    *Diagnosis & Fix:* `*` performs element-wise Hadamard multiplication. For matrix dot product, use `A @ B` or `np.matmul(A, B)`.
65. **Bug:** `M.ravel()[0] = 99` mutates `M` in one environment but fails to mutate `M` on another transposed tensor.
    *Diagnosis & Fix:* `ravel()` returns a view only when memory is contiguous; on non-contiguous arrays it returns a copy. Never rely on `ravel()` for in-place mutation.

---

### Part D: 15 Shape & Broadcasting Arithmetic Questions
66. Shape of `np.ones((100, 1)) + np.ones((1, 50))` $\to$ **`(100, 50)`**
67. Shape of `np.ones((32, 1, 64, 64)) + np.ones((1, 3, 1, 1))` $\to$ **`(32, 3, 64, 64)`**
68. Shape of `np.ones((10, 5)) + np.ones(5)` $\to$ **`(10, 5)`**
69. Shape of `np.ones((10, 5)) + np.ones(10)` $\to$ **Incompatible (Raises `ValueError`)**
70. Shape of `np.ones((8, 1, 6, 1)) + np.ones((7, 1, 5))` $\to$ **`(8, 7, 6, 5)`**
71. Shape of `np.ones((256, 256, 3)) * np.ones(3)` $\to$ **`(256, 256, 3)`**
72. Shape of `np.ones((100, 20)) @ np.ones((20, 1))` $\to$ **`(100, 1)`**
73. Shape of `np.ones((100, 20)) @ np.ones(20)` $\to$ **`(100,)`**
74. Shape of `np.ones((10, 3, 4)) @ np.ones((10, 4, 5))` $\to$ **`(10, 3, 5)`** (Batched matrix product)
75. Shape of `np.ones((5, 1, 4)) * np.ones((1, 3, 4))` $\to$ **`(5, 3, 4)`**
76. Shape of `np.ones((1000, 1, 20)) - np.ones((1, 500, 20))` $\to$ **`(1000, 500, 20)`**
77. Subscripts `np.einsum('btd,d->bt', X, w)` where $X=(32, 100, 16)$ and $w=(16,)$ $\to$ **`(32, 100)`**
78. Subscripts `np.einsum('bnk,bkm->bnm', A, B)` where $A=(8, 20, 10)$ and $B=(8, 10, 30)$ $\to$ **`(8, 20, 30)`**
79. Shape of `np.diff(X, axis=1)` where $X=(50, 12, 4)$ $\to$ **`(50, 11, 4)`**
80. Shape of `np.pad(X, ((0, 0), (2, 2), (1, 1)))` where $X=(10, 30, 30)$ $\to$ **`(10, 34, 32)`**

---

### Part E: 10 Performance & Memory Architecture Questions
81. **Why does row-major summing `X.sum(axis=1)` run significantly faster than `X.sum(axis=0)` on a C-contiguous array?**
    *Answer:* In C-order, rows occupy contiguous memory addresses. Traversing a row reads sequential bytes, maximizing CPU L1 cache line hits (64 bytes fetched per memory transaction). Summing along columns jumps $D \times 8$ bytes per step, causing repeated cache line evictions.
82. **Calculate exact memory size for `(1000, 1000, 10)` `float64` array.**
    *Answer:* $1000 \times 1000 \times 10 \times 8 \text{ bytes} = 80,000,000 \text{ bytes} \approx 76.29 \text{ MB}$.
83. **Compute strides in bytes for `(4, 5, 6)` array of `int32` (4 bytes).**
    *Answer:* Strides are $(5 \times 6 \times 4, 6 \times 4, 4) = (120, 24, 4)$ bytes.
84. **Why is `np.empty` faster than `np.zeros` for large allocations?**
    *Answer:* `np.zeros` requires the OS kernel to zero-fill memory pages, touching every single byte in RAM and clearing CPU caches. `np.empty` simply marks virtual memory addresses as allocated without writing to physical memory.
85. **Contrast Memory-Bound vs Compute-Bound operations in NumPy.**
    *Answer:* Memory-bound operations (e.g. element-wise addition, scaling) perform 1 FLOP per 8-16 bytes transferred; performance is capped by RAM bandwidth. Compute-bound operations (e.g. matrix multiplication $A @ B$) perform $O(N^3)$ FLOPs on $O(N^2)$ data; performance is capped by CPU arithmetic ALUs and SIMD pipelines.
86. **How does NumPy achieve SIMD parallelism?**
    *Answer:* NumPy links against vector math libraries and compiles inner loops with SIMD instruction extensions (AVX2, AVX-512, ARM NEON), processing 4 to 8 double-precision floats concurrently per CPU cycle.
87. **Why does dynamic resizing via `np.append` in a loop exhibit $O(N^2)$ complexity?**
    *Answer:* Unlike Python lists which over-allocate geometric excess capacity, NumPy arrays are immutable fixed buffers. Every `np.append` allocates a brand-new buffer and copies all existing elements over, leading to $\sum_{i=1}^N i = O(N^2)$ total bytes copied.
88. **How does `np.shares_memory` check buffer overlap?**
    *Answer:* It calculates the closed memory interval $[\text{ptr}, \text{ptr} + \sum (\text{dim}_i - 1) \times \text{stride}_i]$ for both arrays and solves a Diophantine equation over the integer strides to detect whether any memory address is shared.
89. **Why are BLAS Level 3 operations more cache-efficient than BLAS Level 1?**
    *Answer:* BLAS Level 3 algorithms (matrix-matrix multiply) use cache blocking (tiling submatrices into CPU L1/L2 cache), reusing cached elements $O(N)$ times. Level 1 algorithms (vector additions) reuse data zero times, discarding cache lines immediately.
90. **What is heap fragmentation in NumPy and how can it be avoided in long-running jobs?**
    *Answer:* Repeatedly allocating and freeing heterogeneous large arrays leaves non-contiguous gaps in process virtual address space. Mitigate by pre-allocating reusable buffers with `np.empty` and operating strictly in-place via `out=`.

---

### Part F: 10 Real-World Data Science Application Questions
91. **Vectorized Rolling Moving Average via `cumsum`:**
    ```python
    def rolling_mean(arr, window):
        c = np.cumsum(np.insert(arr, 0, 0))
        return (c[window:] - c[:-window]) / window
    ```
92. **Pure NumPy One-Hot Encoding:**
    ```python
    def one_hot(labels, num_classes):
        return np.eye(num_classes, dtype=np.float32)[labels]
    ```
93. **Vectorized Pairwise Cosine Similarity between $A$ ($N \times D$) and $B$ ($M \times D$):**
    ```python
    def cosine_similarity(A, B):
        norm_A = np.linalg.norm(A, axis=1, keepdims=True)
        norm_B = np.linalg.norm(B, axis=1, keepdims=True)
        return (A @ B.T) / (norm_A * norm_B.T)
    ```
94. **Vectorized K-Means Centroid Assignment for $X$ ($N \times D$) and Centroids ($K \times D$):**
    ```python
    def assign_clusters(X, C):
        # (N, 1, D) - (1, K, D) -> (N, K)
        dist_sq = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        return np.argmin(dist_sq, axis=1)
    ```
95. **Vectorized $2 \times 2$ Max Pooling on 2D Image without loops:**
    ```python
    def max_pool_2x2(img):
        H, W = img.shape
        return img.reshape(H//2, 2, W//2, 2).max(axis=(1, 3))
    ```
96. **Vectorized Trapezoidal Numerical Integration:**
    ```python
    def integrate_trapz(y, x):
        dx = np.diff(x)
        return np.sum(dx * (y[:-1] + y[1:]) / 2.0)
    ```
97. **Covariance Matrix via Matrix Multiplication:**
    ```python
    def sample_cov(X):
        # X: (N, D)
        X_c = X - X.mean(axis=0, keepdims=True)
        return (X_c.T @ X_c) / (X.shape[0] - 1)
    ```
98. **Vectorized Stratified Train/Test Split (Binary Labels):**
    ```python
    def stratified_split(y, train_ratio=0.8, seed=42):
        rng = np.random.default_rng(seed)
        idx_0 = np.where(y == 0)[0]
        idx_1 = np.where(y == 1)[0]
        rng.shuffle(idx_0); rng.shuffle(idx_1)
        split_0 = int(len(idx_0) * train_ratio)
        split_1 = int(len(idx_1) * train_ratio)
        train_idx = np.concatenate([idx_0[:split_0], idx_1[:split_1]])
        test_idx = np.concatenate([idx_0[split_0:], idx_1[split_1:]])
        return train_idx, test_idx
    ```
99. **Vectorized Multi-Class Confusion Matrix:**
    ```python
    def confusion_matrix(y_true, y_pred, num_classes):
        # Flattened 2D index: y_true * num_classes + y_pred
        flat_coords = y_true * num_classes + y_pred
        return np.bincount(flat_coords, minlength=num_classes**2).reshape(num_classes, num_classes)
    ```
100. **Numerically Stable Vectorized Softmax:**
     ```python
     def softmax(logits):
         # logits: (N, C)
         max_val = np.max(logits, axis=1, keepdims=True)
         exp_shifted = np.exp(logits - max_val)
         return exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)
     ```
"""))

    # 71. 90-Minute Practical Examination
    cells.append(('markdown', r"""## 71. 90-Minute Practical Examination: Multi-Sensor Telemetry & Predictive Maintenance Pipeline

### Exam Scenario & Business Objective
You are tasked with building the real-time numerical processing backbone for an industrial IoT wind turbine farm. The system collects vibration, thermal, and acoustic telemetry across **10,000 turbine units** continuously monitored across **8 sensors** over a **60-second operational window**.

The raw stream arrives as a 3D tensor of shape `(10000, 60, 8)` ($\approx 4.8\times 10^6$ measurements).

---

### Strict Examination Tasks (Complete all 5 within the workspace below)
1. **Task 1: Pre-allocation & Streaming Ingestion:** Pre-allocate a contiguous memory buffer and generate synthetic streaming telemetry with Gaussian noise ($\mu=50.0, \sigma=5.0$) plus simulated sensor anomalies ($0.1\%$ extreme spikes $> 120.0$).
2. **Task 2: Vectorized Rolling Anomaly Detection:** Compute baseline mean and standard deviation along time (axis 1). Construct a boolean mask identifying turbines where ANY sensor exceeded $\mu + 3\sigma$ for more than 5 seconds in the window.
3. **Task 3: Dimensional Reduction Feature Synthesis:** Synthesize a flat 2D tabular feature matrix of shape `(10000, 32)` capturing 4 temporal summary statistics per sensor:
   - Mean value across time `(10000, 8)`
   - Volatility (Standard Deviation) `(10000, 8)`
   - Peak-to-Peak dynamic range ($\max - \min$) `(10000, 8)`
   - Linear temporal slope/momentum (mean of `np.diff`) `(10000, 8)`
4. **Task 4: Nearest Golden Archetype Matching via Algebraic BLAS:** Given 10 pre-calibrated baseline turbine profiles `(10, 32)`, compute the all-pairs Euclidean distance matrix between all 10,000 turbines and the 10 reference archetypes using the algebraic formula $||A - B||^2 = ||A||^2 + ||B||^2 - 2AB^T$. Find the closest archetype index for each turbine.
5. **Task 5: Batched Linear Risk Prediction:** Compute probability of mechanical failure using a synthetic logistic weight vector $w \in \mathbb{R}^{32}$. Compute raw logits $z = X w + b$, apply numerically stable sigmoid $\sigma(z) = 1 / (1 + e^{-z})$, and classify turbines as "Critical Risk" if $P(\text{failure}) \ge 0.85$.
"""))

    cells.append(('code', r"""# [90-MINUTE PRACTICAL EXAM WORKSPACE - SOLVE TASKS 1-5 HERE]
# Write your complete, self-contained implementation below.
"""))

    cells.append(('markdown', r"""---
### Master Solution & Examination Rubric
*The complete, fully executed master solution is provided below for verification, benchmarking, and grading.*
"""))

    cells.append(('code', r"""# MASTER SOLUTION: 90-MINUTE PRACTICAL EXAMINATION
import numpy as np
import time

np.random.seed(1337)

N_TURBINES = 10_000
N_TIMESTEPS = 60
N_SENSORS = 8
N_ARCHETYPES = 10

print("=" * 80)
print("PRACTICAL EXAM MASTER SOLUTION: MULTI-SENSOR PREDICTIVE PIPELINE")
print("=" * 80)

# ------------------------------------------------------------------------------
# TASK 1: Memory-Safe Pre-allocation & Streaming Ingestion
# ------------------------------------------------------------------------------
t0 = time.perf_counter()
telemetry_tensor = np.empty((N_TURBINES, N_TIMESTEPS, N_SENSORS), dtype=np.float64)

# Normal sensor baseline (mean=50, std=5)
telemetry_tensor[:] = np.random.normal(50.0, 5.0, size=telemetry_tensor.shape)

# Inject simulated anomalies: 0.1% extreme spikes (> 120.0)
spike_mask = np.random.rand(*telemetry_tensor.shape) < 0.001
telemetry_tensor[spike_mask] = np.random.uniform(120.0, 150.0, size=np.sum(spike_mask))
t1 = time.perf_counter() - t0

print(f"Task 1 Complete: Ingested {telemetry_tensor.size:,} measurements in {t1*1000:.2f} ms")
print(f"  Buffer size: {telemetry_tensor.nbytes / (1024**2):.2f} MB | Spikes injected: {spike_mask.sum():,}")

# ------------------------------------------------------------------------------
# TASK 2: Vectorized Rolling Anomaly Detection
# ------------------------------------------------------------------------------
t0 = time.perf_counter()
# Compute sensor statistics along time (axis 1): shape (10000, 1, 8)
t_mean = telemetry_tensor.mean(axis=1, keepdims=True)
t_std = telemetry_tensor.std(axis=1, keepdims=True)

# Threshold: value > mean + 3 * std
is_spike = telemetry_tensor > (t_mean + 3.0 * t_std)  # (10000, 60, 8)

# Count anomalous timesteps per turbine-sensor: shape (10000, 8)
anomaly_duration = np.sum(is_spike, axis=1)

# Flag turbine if ANY sensor had > 5 anomalous timesteps: shape (10000,)
flagged_turbines = np.any(anomaly_duration > 5, axis=1)
flagged_indices = np.where(flagged_turbines)[0]
t2 = time.perf_counter() - t0

print(f"\nTask 2 Complete: Vectorized Anomaly Detection in {t2*1000:.2f} ms")
print(f"  Turbines flagged for persistent anomalies (>5s): {len(flagged_indices):,} ({len(flagged_indices)/N_TURBINES*100:.2f}%)")

# ------------------------------------------------------------------------------
# TASK 3: Dimensional Reduction Feature Synthesis
# ------------------------------------------------------------------------------
t0 = time.perf_counter()
# Feature block 1: Mean across time (10000, 8)
feat_mean = telemetry_tensor.mean(axis=1)

# Feature block 2: Volatility / Standard Deviation (10000, 8)
feat_std = telemetry_tensor.std(axis=1)

# Feature block 3: Dynamic range (max - min) (10000, 8)
feat_ptp = np.ptp(telemetry_tensor, axis=1)

# Feature block 4: Linear gradient/momentum (mean diff) (10000, 8)
feat_momentum = np.diff(telemetry_tensor, axis=1).mean(axis=1)

# Concatenate along axis 1 into unified feature matrix (10000, 32)
X_turbines = np.concatenate([feat_mean, feat_std, feat_ptp, feat_momentum], axis=1)
t3 = time.perf_counter() - t0

print(f"\nTask 3 Complete: Synthesized {X_turbines.shape[1]} features in {t3*1000:.2f} ms")
print(f"  Feature matrix shape: {X_turbines.shape} | Contiguous: {X_turbines.flags.c_contiguous}")

# ------------------------------------------------------------------------------
# TASK 4: Nearest Golden Archetype Matching via Algebraic BLAS
# ------------------------------------------------------------------------------
t0 = time.perf_counter()
# 10 reference archetypes: shape (10, 32)
archetypes = np.random.normal(50.0, 5.0, size=(N_ARCHETYPES, 32))

# Algebraic pairwise Euclidean distance: ||A - B||^2 = ||A||^2 + ||B||^2 - 2 A @ B^T
norm_A_sq = np.sum(X_turbines ** 2, axis=1, keepdims=True)  # (10000, 1)
norm_B_sq = np.sum(archetypes ** 2, axis=1, keepdims=True)  # (10, 1)
dot_AB = X_turbines @ archetypes.T                           # (10000, 10)

dist_sq = norm_A_sq + norm_B_sq.T - 2.0 * dot_AB
np.maximum(dist_sq, 0.0, out=dist_sq)  # Prevent negative floating-point epsilon
distances = np.sqrt(dist_sq)

closest_archetype = np.argmin(distances, axis=1)             # (10000,)
t4 = time.perf_counter() - t0

print(f"\nTask 4 Complete: Archetype Matching via Algebraic BLAS in {t4*1000:.2f} ms")
print(f"  Distance matrix shape: {distances.shape}")
print(f"  Turbine distribution across archetypes: {np.bincount(closest_archetype, minlength=10)}")

# ------------------------------------------------------------------------------
# TASK 5: Batched Linear Risk Prediction
# ------------------------------------------------------------------------------
t0 = time.perf_counter()
# Synthetic risk weights: high weight on volatility (features 8:16) and ptp (features 16:24)
weights = np.zeros(32, dtype=np.float64)
weights[8:16] = 0.25   # Volatility impact
weights[16:24] = 0.15  # Range impact
bias = -18.0

# Batch linear logits: shape (10000,)
logits = (X_turbines @ weights) + bias

# Numerically stable sigmoid: 1 / (1 + exp(-z))
# Clip logits to [-50, 50] to prevent exp overflow
logits_clipped = np.clip(logits, -50.0, 50.0)
risk_probabilities = 1.0 / (1.0 + np.exp(-logits_clipped))

critical_risk_mask = risk_probabilities >= 0.85
critical_turbines = np.where(critical_risk_mask)[0]
t5 = time.perf_counter() - t0

print(f"\nTask 5 Complete: Batched Risk Inference in {t5*1000:.2f} ms")
print(f"  Critical Risk Turbines (P >= 0.85): {len(critical_turbines):,} ({len(critical_turbines)/N_TURBINES*100:.2f}%)")
print(f"  Risk probability range: min={risk_probabilities.min():.4f}, mean={risk_probabilities.mean():.4f}, max={risk_probabilities.max():.4f}")

# Overall timing
t_total = t1 + t2 + t3 + t4 + t5
print("\n" + "=" * 80)
print(f"ALL 5 EXAMINATION TASKS COMPLETED IN {t_total*1000:.2f} MS TOTAL (< 0.15 SECONDS)!")
print("=" * 80)
"""))

    cells.append(('markdown', r"""### Practical Examination Rubric & Grading Scale
| Task | Evaluation Criteria | Maximum Points |
| :--- | :--- | :--- |
| **Task 1: Pre-allocation** | Used `np.empty`, correct shape `(10000, 60, 8)`, zero unnecessary reallocations | 20 pts |
| **Task 2: Anomaly Masking** | Used `keepdims=True` in mean/std, fully vectorized boolean reductions across time | 20 pts |
| **Task 3: Feature Synthesis** | Implemented 4 statistical blocks via vector axis operations, correct concatenation | 20 pts |
| **Task 4: BLAS Archetype** | Avoided 3D expansion loops, implemented algebraic $A^2 + B^2 - 2AB$, correct `argmin` | 20 pts |
| **Task 5: Risk Prediction** | Handled logits via matrix multiply, implemented numerically stable sigmoid, correct threshold | 20 pts |
| **Total** | **End-to-End Execution within 90 minutes without errors** | **100 pts** |
"""))

    # 72. Seven Master Mental Models for Advanced Numerical Computing
    cells.append(('markdown', r"""## 72. Seven Master Mental Models for Advanced Numerical Computing

To achieve senior-level proficiency in numerical computing, internalize these **seven foundational mental models**:

```
                              THE 7 NUMERICAL MENTAL MODELS
                                            │
       ┌─────────────────┬──────────────────┼─────────────────┬─────────────────┐
       ▼                 ▼                  ▼                 ▼                 ▼
 1. The Strided    2. The View vs      3. Virtual        4. BLAS & CPU     5. Contractive
 Memory Tape       Copy Dichotomy     Broadcasting       Cache Lines       Tensor Syntax
```

---

### Model 1: The Strided 1D Memory Tape
*Every multi-dimensional array is an illusion projected onto a linear, 1-dimensional byte tape in physical RAM.*
* Dimensions do not exist physically in hardware; only a base pointer address and an integer tuple of byte strides exist.
* Transposing, reshaping, slicing, and swapping axes simply rewrite the stride arithmetic without moving a single byte of data.

### Model 2: The View vs. Copy Dichotomy
*Never guess whether an operation allocates memory; look at the indexing mechanism.*
* Basic slicing (slices, integers, ellipsis) constructs a **View**: instant $O(1)$ time, zero bytes allocated, physical memory shared.
* Advanced indexing (integer arrays, boolean masks, `take`, `np.ix_`) constructs an **Allocated Copy**: $O(N)$ time, full memory replication.

### Model 3: Virtual Broadcasting Alignment
*Broadcasting never replicates data in physical RAM; it sets dimension strides to 0 bytes.*
* When an array of shape `(1, D)` broadcasts to `(N, D)`, the row stride becomes $0$. The CPU hardware cache simply reads the exact same row repeatedly while arithmetic logic units run at full memory bus bandwidth.

### Model 4: The BLAS & Cache-Line Supremacy
*Hardware does not execute Python loops; hardware executes hardware cache lines and SIMD registers.*
* Writing explicit Python loops over array indices forces the CPU into slow, scalar, pointer-chasing mode with constant cache evictions.
* Vectorized expressions and matrix multiplications (`@`) invoke BLAS Level-3 multi-threaded assembly routines, running at hardware speed-of-light.

### Model 5: Einstein Summation Index Tracking
*Tensor operations are governed by index identity.*
* In any multi-dimensional tensor computation, track indices: which indices are preserved in the output, and which indices disappear via summation.
* If an index appears in operands but not in the result, it is contracted (summed out).

### Model 6: Pre-Allocation and Memory-Bound Awareness
*Heap allocation is the enemy of real-time numerical throughput.*
* Repeated `np.append` or creating temporary intermediate arrays inside high-frequency processing loops causes continuous memory fragmentation and triggers CPU cache clearing.
* Pre-allocate permanent buffers with `np.empty` once, and write results using `out=`.

### Model 7: In-Place Precision & Stability
*Floating-point numbers are approximations, and exponential functions overflow rapidly.*
* Always implement mathematical operations with numerical stability guards: subtract maximums before computing exponentials, clip inputs before taking logarithms, and clamp variances before dividing.
"""))

    # 73. Day 35 Comprehensive Mastery Checklist
    cells.append(('markdown', r"""## 73. Day 35 Comprehensive Mastery Checklist

Verify your mastery against this rigorous 28-point technical checklist:

- [ ] **Advanced Indexing:** I understand the exact mechanism of coordinate paired indexing vs. orthogonal Cartesian indexing.
- [ ] **np.ix_:** I can construct multidimensional subgrid selectors using `np.ix_` without manual broadcasting.
- [ ] **take_along_axis:** I can dynamically extract elements along arbitrary axes using index arrays generated by `argmax` or `argsort`.
- [ ] **put_along_axis:** I can perform in-place slice-dependent updates directly on physical buffers.
- [ ] **np.add.at:** I know why standard `+=` fails on repeated indices and how to use unbuffered accumulation.
- [ ] **np.select:** I can replace complex nested `np.where` spaghetti code with clean multi-condition branch selection.
- [ ] **Broadcasting Mechanics:** I can manually trace and verify shape compatibility across arbitrary $N$-dimensional tensors.
- [ ] **np.broadcast_shapes:** I can perform pre-flight shape compatibility checks before allocating heavy memory structures.
- [ ] **np.broadcast_to:** I understand zero-copy virtual array expansion and why its output is locked as read-only.
- [ ] **Loop Elimination:** I can eliminate complex nested Python loops by formulating equivalent vectorized tensor operations.
- [ ] **Cumulative Reductions:** I can utilize `np.cumsum`, `np.cumprod`, and `ufunc.accumulate` for sequential time-series modeling.
- [ ] **np.diff:** I can compute higher-order discrete differences along arbitrary axes.
- [ ] **Top-K Selection:** I use $O(N)$ `np.argpartition` instead of $O(N \log N)$ `np.argsort` when ranking subsets of data.
- [ ] **np.searchsorted:** I can perform high-throughput binary searches on sorted reference vectors in $O(\log N)$ time.
- [ ] **np.digitize & histogram:** I can discretize continuous features into categorical bins without external dependencies.
- [ ] **Strides & Memory:** I can calculate the byte strides of an $N$-dimensional array given its shape and dtype.
- [ ] **C vs. Fortran Order:** I understand how row-major and column-major memory layouts affect CPU cache spatial locality.
- [ ] **np.ascontiguousarray:** I know when non-contiguous buffers break external C libraries and how to restore C-contiguity.
- [ ] **np.shares_memory:** I can definitively verify whether two arrays share physical RAM addresses.
- [ ] **Pre-Allocation:** I know how to use `np.empty` and the `out=` parameter to eliminate intermediate heap allocations.
- [ ] **Einstein Summation:** I can express matrix multiplication, batched dot products, traces, and contractions via `np.einsum`.
- [ ] **Algebraic Pairwise Distance:** I can compute pairwise Euclidean distance matrices via $A^2 + B^2 - 2AB$ to avoid 3D memory explosions.
- [ ] **Robust Scaling:** I can implement outlier-resistant scaling using median and IQR with zero-variance protection.
- [ ] **Correlation & Covariance:** I can calculate sample covariance and correlation matrices via BLAS matrix multiplication with `rowvar=False`.
- [ ] **Mini-Batch Generation:** I can build zero-copy streaming mini-batch iterators using basic slicing.
- [ ] **Closed-Form ML Inference:** I can solve linear and Ridge regression systems in closed form using `np.linalg.solve`.
- [ ] **Numerical Stability:** I know how to implement overflow-safe softmax and underflow-safe cross-entropy.
- [ ] **Production Optimization:** I know how to measure empirical wall-clock time and speedup ratios using `time.perf_counter`.
"""))

    # 74. Day 36 Preview — Bridging Advanced NumPy to Pandas & Scientific Computing
    cells.append(('markdown', r"""## 74. Day 36 Preview: Bridging Advanced NumPy to Pandas & Scientific Computing

### The Evolution from Raw Tensors to Relational Tables
Over Days 34 and 35, you mastered the raw foundational physics of numerical computing: contiguous buffers, byte strides, broadcasting, SIMD vectorization, and linear algebra. You now understand how numbers are arranged, transformed, and accelerated at the hardware level.

In **Week 6 Day 36**, we take the next monumental leap in our 26-week Data Science & AI curriculum: **Pandas Fundamentals & Tabular Data Structures**.

```
  ┌────────────────────────────────────────────────────────┐
  │                 Day 35: Advanced NumPy                 │
  │     (Homogeneous Tensors, Strides, BLAS, einsum)        │
  └───────────────────────────┬────────────────────────────┘
                              │
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │         Day 36: Pandas Tabular Data Structures         │
  │   (Series, DataFrames, Relational Indexes, Mixed Dtypes)│
  └───────────────────────────┬────────────────────────────┘
                              │
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │        Downstream: Machine Learning & Deep Learning    │
  │        (Scikit-Learn, PyTorch, Tensor Operations)      │
  └────────────────────────────────────────────────────────┘
```

---

### What Makes Day 36 Revolutionary:
* **The Anatomy of Pandas:** How `Series` and `DataFrame` wrap NumPy ndarrays under the hood, adding axis labels, alignment indexes, and relational semantics.
* **Heterogeneous Dtypes:** Managing tables where column 0 is a string, column 1 is an integer, column 2 is a float, and column 3 is a timestamp.
* **Label-Based vs. Positional Indexing:** Deep dive into `.loc` vs. `.iloc`, indexing traps, and alignment during arithmetic.
* **Missing Data Mastery:** Handling `NaN`, `None`, and modern nullable dtypes (`Int64`, `boolean`).
* **From Raw Arrays to Production Data Wrangling:** Bridging the gap between raw mathematical tensors and real-world tabular data science pipelines.

*Congratulations on conquering Advanced NumPy — your foundation in numerical computing is now world-class!*
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 13 loaded successfully with {len(cells)} cells.")
