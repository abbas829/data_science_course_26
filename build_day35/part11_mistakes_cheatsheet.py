"""
part11_mistakes_cheatsheet.py - Sections 66 & 67 for Week 6 Day 35
"""

def get_cells():
    cells = []

    # 66. Common Advanced NumPy Mistakes (50 Mistakes)
    cells.append(('markdown', r"""## 66. Comprehensive Engineering Guide: 50 Common Advanced NumPy Mistakes

Production machine learning and numerical pipelines frequently break due to subtle misunderstandings of array semantics.
Here is the exhaustive catalog of **50 classic advanced NumPy mistakes**, detailing the flawed code, root cause, and correct engineering pattern:

---

### Mistakes 1 to 10: Advanced Indexing & Views vs. Copies
1. **Assuming Fancy Indexing Returns a View:** `b = a[[0, 1]]; b[0] = 99`. Fancy indexing returns an independent copy. Mutating `b` leaves `a` untouched. Use `a[[0, 1]] = 99` for in-place updates.
2. **Expecting M[rows, cols] to Extract a Submatrix:** `M[[0, 2], [1, 3]]` pairs coordinates into a 1D vector (2,). To extract a 2D rectangular subgrid, use `M[np.ix_([0, 2], [1, 3])]`.
3. **Repeated Indices In-Place Increment Trap:** `a[[1, 1]] += 1`. Evaluates once; `a[1]` is incremented by 1, not 2. Use `np.add.at(a, [1, 1], 1)` for true unbuffered in-place accumulation.
4. **Modifying Read-Only Broadcast Views:** `b = np.broadcast_to(v, (4, 3)); b[0] = 9`. Raises `ValueError: assignment destination is read-only`. Make a copy or use `np.tile()` if mutation is necessary.
5. **Forgetting keepdims in take_along_axis:** `idx = np.argmax(X, axis=1); np.take_along_axis(X, idx, axis=1)`. Fails with `ValueError` because `idx` is 1D while `X` is 2D. Always specify `keepdims=True` in the index calculation.
6. **Passing Lists of Different Lengths to Advanced 2D Indexing:** `M[[0, 1], [1, 2, 3]]`. Raises `IndexError: shape mismatch`. Use `np.ix_()` to construct broadcastable Cartesian coordinate grids.
7. **Assuming ravel() Always Returns a View:** `r = M.ravel()`. If `M` is non-contiguous (e.g. transposed or sliced), `ravel()` silently returns a copy. Verify contiguity or use `r.base is M`.
8. **Assuming flatten() Can Return a View:** `f = M.flatten()`. `flatten()` ALWAYS allocates a copy, even on contiguous buffers. Use `ravel()` when read-only views are desired.
9. **Chained Bracket Lookups on Multi-Dimensional Tensors:** `tensor[0][1][2]`. Creates 2 intermediate 1D/2D temporary arrays. Always use a single tuple index: `tensor[0, 1, 2]`.
10. **Slicing In-Place Mutation Accident:** `sub = data[:10]; sub *= 2`. Silently mutates the parent `data` array because slicing creates a view. Call `.copy()` if mutation should be isolated.

---

### Mistakes 11 to 20: Broadcasting & Dimensional Alignment
11. **Broadcasting Along Wrong Axis:** `(N, D) + (N,)`. Aligns `N` with `D`, raising `ValueError` if `N != D`. Reshape `(N,)` to `(N, 1)` to broadcast across rows.
12. **Materializing Massive Tiled Arrays:** Using `np.tile(A, (1000, 1000))` instead of virtual zero-copy broadcasting `A[None, None, :]`. Consumes gigabytes of redundant RAM.
13. **Forgetting Right-to-Left Alignment:** Assuming `(3, 4) + (3,)` broadcasts. Right-to-left compares 4 with 3, which fails.
14. **Unintended 3D Tensor Transposition:** Calling `.T` on a 3D tensor reverses all axes `(0, 1, 2) -> (2, 1, 0)`. To swap only the spatial axes, specify `np.transpose(t, (0, 2, 1))`.
15. **Overusing np.newaxis and Confusing Rows vs Columns:** `arr[None, :]` creates a row vector `(1, N)`. `arr[:, None]` creates a column vector `(N, 1)`.
16. **Pre-Flight Calculation Crashes:** Running heavy operations without validating shapes via `np.broadcast_shapes()`.
17. **Scalar Expansion Overhead:** Allocating `np.full((N, D), 5.0)` to add a constant. Just do `X + 5.0` via scalar broadcasting.
18. **Unexpected Outer Product:** Subtracting `(N,) - (N, 1)` produces an `(N, N)` matrix rather than an `(N,)` vector. Check ranks before subtraction.
19. **keepdims Omission in Normalization:** `(X - X.mean(axis=1))`. Fails because `(N,)` cannot broadcast across columns of `(N, D)`. Use `X.mean(axis=1, keepdims=True)`.
20. **Applying np.broadcast_to on Non-Contiguous Inputs:** Can produce complex strided memory layouts that break downstream BLAS routines.

---

### Mistakes 21 to 30: Vectorization, Logic & Functions
21. **Believing np.vectorize Boosts Speed:** `np.vectorize` is a Python loop wrapper. Use true vector math or Numba for true C execution.
22. **Using Python and / or in Array Logic:** `(a > 0) and (a < 5)`. Raises `ValueError`. Use bitwise `(a > 0) & (a < 5)`.
23. **Omitting Parentheses in Bitwise Expressions:** `a > 0 & a < 5`. Bitwise `&` binds tighter than `>`, evaluating `0 & a` first.
24. **Nested np.where Spaghetti:** Nesting 4 levels of `np.where()` instead of using `np.select(conditions, choices)`.
25. **np.select Array Length Mismatch:** Passing 3 conditions but only 2 choices to `np.select()`.
26. **np.choose Selector Out of Range:** Passing selector codes outside `[0, len(choices)-1]`, raising `ValueError`.
27. **np.diff Length Loss Forgetfulness:** Combining `np.diff(ts)` with `ts` without slicing `ts[1:]`, causing shape mismatch.
28. **Inverted Relational Thresholds:** Clamping outliers with `X[X > upper] = lower` instead of `= upper`.
29. **Using math Functions on Arrays:** Calling `math.sqrt(arr)` instead of vectorized `np.sqrt(arr)`.
30. **Unnecessary List Comprehensions:** Writing `[np.mean(row) for row in matrix]` instead of `matrix.mean(axis=1)`.

---

### Mistakes 31 to 40: Memory, Contiguity & Strides
31. **Non-Contiguous Traversal Performance Loss:** Summing across columns of a C-contiguous array, causing continuous CPU cache misses.
32. **Repeated Dynamic Appending in Loops:** Growing arrays with `np.append()` inside a loop ($O(N^2)$ reallocations). Pre-allocate with `np.empty()`.
33. **Memory Explosion in Pairwise Distances:** Materializing an $N \times N \times D$ difference tensor for $N = 50,000$. Use algebraic BLAS or row chunking.
34. **Leaving Intermediate Tensors in Scope:** Failing to `del` huge temporary matrices before downstream steps, triggering `MemoryError`.
35. **Silent Memory Fragmentation:** Allocating and deallocating many large arrays, fragmenting process heap memory.
36. **Converting Arrays to Python Lists and Back:** Calling `.tolist()` on millions of rows, wasting RAM on boxed `PyObject` wrappers.
37. **Forgetting that ascontiguousarray Allocates Memory if Non-Contiguous:** Calling it inside an inner loop on non-contiguous arrays causes hidden allocations.
38. **Dtype Precision Waste:** Storing boolean flags or integers as `float64` (8 bytes) instead of `bool` or `int8` (1 byte).
39. **Integer Overflow in Fixed Dtypes:** Adding to an `int8` array at 127 wraps silently to -128.
40. **Modifying an Array via an Unexpected Shared Base:** Forgetting that `b = a.T` shares memory; mutating `b` mutates `a`.

---

### Mistakes 41 to 50: einsum, Linear Algebra & ML Pipelines
41. **Using * Instead of @ for Matrix Multiplication:** `A * B` computes element-wise Hadamard product, not matrix multiplication.
42. **Contracting Wrong Indices in einsum:** Writing `'ij,kj->ij'` instead of `'ij,jk->ik'`, causing unintended outer/inner dimensions.
43. **Omitting Output Subscripts in einsum:** `'ij,jk->'` sums out all axes and returns a scalar instead of a matrix.
44. **Inverting Singular Matrices with np.linalg.inv:** Raises `LinAlgError`. Use `np.linalg.pinv()` (SVD pseudo-inverse) or `np.linalg.solve()`.
45. **Solving Ax = b via Explicit Matrix Inversion:** Writing `np.linalg.inv(A) @ b` ($O(N^3)$ and numerically unstable) instead of `np.linalg.solve(A, b)`.
46. **Data Leakage Across Train/Test Splits:** Standardizing the whole dataset before splitting into train/test sets.
47. **Log-Sum-Exp Overflow:** Computing `np.log(np.sum(np.exp(logits)))` without subtracting `max(logits)`, causing overflow to `inf`.
48. **Binary Cross-Entropy log(0) Crash:** Computing `log(p)` without clipping `p` to `[1e-15, 1 - 1e-15]`, producing `-inf`.
49. **Inverting rowvar in np.cov:** Forgetting `rowvar=False` on an $N \times D$ feature matrix, yielding an $N \times N$ matrix instead of $D \times D$.
50. **Zero-Variance Feature Division:** Computing $(X - \mu) / \sigma$ on constant columns without guarding against $\sigma = 0$.
"""))

    # 67. Advanced NumPy Cheat Sheet
    cells.append(('markdown', r"""## 67. Industrial Advanced NumPy Cheat Sheet & Quick Reference

| Operational Domain | Function / Syntax | Purpose | Example | Critical Warning |
| :--- | :--- | :--- | :--- | :--- |
| **Advanced Indexing** | `M[np.ix_(rows, cols)]` | Cartesian submatrix cross-section | `M[np.ix_([0, 2], [1, 3])]` | Always creates a deep copy in memory! |
| **Dynamic Indexing** | `np.take_along_axis(a, idx, axis)` | Pull values using per-slice coordinates | `np.take_along_axis(X, argmax, axis=1)` | Index array must match source array rank (`keepdims=True`). |
| **Dynamic Mutation** | `np.put_along_axis(a, idx, val, axis)`| In-place slice-dependent assignment | `np.put_along_axis(X, idx, 0, axis=1)` | Mutates source buffer directly in-place. |
| **Flat Extraction** | `np.take(a, indices, axis=None)` | Extract elements along axis or flattened | `np.take(a, [0, 4, 8])` | Copies data; use basic slicing if contiguous view is desired. |
| **Flat Mutation** | `np.put(a, indices, values)` | In-place flat buffer modification | `np.put(a, [0, 4, 8], 99)` | Operates on linear 1D memory offsets. |
| **Multi-Condition** | `np.select(condlist, choicelist, default)`| Vectorized multi-branch branching | `np.select([x>80, x>60], ['A', 'B'], 'C')`| Conditions evaluated sequentially; first match wins. |
| **Code Mapping** | `np.choose(codes, choices)` | Map integer codes to arrays/scalars | `np.choose(codes, [10, 20, 30])` | Codes must strictly satisfy $0 \le c < K$. |
| **Shape Validation**| `np.broadcast_shapes(*shapes)` | Pre-flight broadcast compatibility check | `np.broadcast_shapes((10, 1), (1, 5))` | Raises ValueError before allocating any memory. |
| **Explicit Broadcast**| `np.broadcast_to(arr, shape)` | Zero-copy virtual broadcasted view | `np.broadcast_to(v, (10, 5))` | View is marked read-only (`WRITEABLE = False`). |
| **Partial Sorting** | `np.argpartition(arr, kth, axis)` | Linear-time $O(N)$ Top-$K$ selection | `np.argpartition(sales, -5)[-5:]` | Does NOT sort elements beyond the $k$-th position. |
| **Binary Search** | `np.searchsorted(sorted_arr, vals)` | $O(\log N)$ sorted insertion index | `np.searchsorted(bins, scores)` | Reference array MUST be strictly sorted monotonic ascending. |
| **Feature Binning** | `np.digitize(x, bins)` | Discretize continuous variable into bins | `np.digitize(ages, [18, 35, 65])` | Bins must be strictly monotonic. |
| **Numerical Density**| `np.histogram(a, bins)` | Fast numerical bin counts without GUI | `counts, edges = np.histogram(data, 10)`| Returns `len(edges) == len(counts) + 1`. |
| **Contiguity Check**| `arr.flags['C_CONTIGUOUS']` | Check row-major memory layout | `arr.flags.c_contiguous` | Non-contiguous buffers degrade BLAS/C extensions. |
| **Contiguity Fix** | `np.ascontiguousarray(arr)` | Restore C-contiguity | `c_arr = np.ascontiguousarray(arr.T)` | Allocates memory if input is non-contiguous. |
| **Strides Access** | `arr.strides` | Byte jump offsets per dimension | `arr.strides -> (32, 8)` | Do not modify strides manually; use high-level ops. |
| **Memory Overlap** | `np.shares_memory(a, b)` | Exact memory sharing verification | `np.shares_memory(orig, slice_a)` | Returns boolean indicating physical buffer overlap. |
| **Pre-Allocation** | `np.empty(shape, dtype)` | Instant uninitialized buffer allocation | `buf = np.empty((N, D), dtype=np.float32)`| Contains random RAM garbage until overwritten! |
| **Einstein Sum** | `np.einsum('subscripts->out', *ops)` | Universal tensor contraction engine | `np.einsum('ij,j->i', X, w)` | Ensure contracted indices are omitted from output string. |
| **Matrix Multiply** | `A @ B` | Standard matrix dot product (BLAS) | `C = A @ B` | Inner dimensions must match: $(M \times K) @ (K \times N)$. |
| **Linear Solve** | `np.linalg.solve(A, b)` | Solve $Ax = b$ via LU decomposition | `x = np.linalg.solve(A, b)` | Never invert $A^{-1} b$ explicitly; solve is faster and stable. |
| **Pseudo-Inverse** | `np.linalg.pinv(A)` | SVD Moore-Penrose pseudo-inverse | `invA = np.linalg.pinv(A)` | Works on singular and rectangular matrices. |
| **Robust Scaling** | `(X - median) / IQR` | Outlier-resilient feature scaling | `(X - med) / np.where(iqr==0, 1, iqr)` | Guard against constant features where IQR = 0. |
| **Covariance** | `np.cov(X, rowvar=False)` | Sample covariance matrix for features | `cov = np.cov(X, rowvar=False)` | Omitting `rowvar=False` computes sample covariance across rows! |
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 11 loaded successfully with {len(cells)} cells.")
