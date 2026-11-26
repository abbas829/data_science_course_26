"""
part08_debugging_lab.py - Section 63: 30 Debugging Lab Exercises for Week 6 Day 35
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 63. Advanced NumPy Debugging Lab: 30 Broken Programs

Diagnose, explain, and correct these **30 realistic production bugs** encountered in advanced numerical computing and machine learning workflows.
Each case follows the structured diagnosis format:
`Broken Code` -> `Expected Problem` -> `Diagnosis` -> `Correct Code` -> `Explanation`.
"""))

    cases = [
        ("Bug 01: Advanced Indexing Submatrix Misconception",
         "M = np.arange(16).reshape(4, 4); sub = M[[0, 2], [1, 3]]",
         "IndexError or extracts 2 coordinate pairs ([1, 11]) instead of the expected 2x2 submatrix.",
         "Direct integer indexing M[rows, cols] performs coordinate-by-coordinate pairing.",
         "M = np.arange(16).reshape(4, 4)\nsub = M[np.ix_([0, 2], [1, 3])]\nprint('Bug 01 Fixed:\\n', sub)",
         "Use np.ix_ to broadcast row and column vectors into a 2D Cartesian cross-grid."),

        ("Bug 02: Missing keepdims in take_along_axis",
         "A = np.array([[10, 20], [30, 15]]); idx = np.argmax(A, axis=1); vals = np.take_along_axis(A, idx, axis=1)",
         "ValueError: Index array must have the same number of dimensions as the input array.",
         "np.argmax without keepdims=True returns a 1D vector of shape (2,), whereas A is 2D.",
         "A = np.array([[10, 20], [30, 15]])\nidx = np.argmax(A, axis=1, keepdims=True)\nvals = np.take_along_axis(A, idx, axis=1)\nprint('Bug 02 Fixed:', vals.ravel())",
         "take_along_axis requires the index array to possess the exact same rank as the source array."),

        ("Bug 03: Incorrect einsum Subscripts for Matrix Product",
         "A = np.ones((3, 4)); B = np.ones((4, 2)); C = np.einsum('ij,jk->', A, B)",
         "Returns a scalar sum of all matrix product elements instead of a (3, 2) matrix.",
         "Omitting output indices after -> causes einsum to sum over ALL indices.",
         "A = np.ones((3, 4)); B = np.ones((4, 2))\nC = np.einsum('ij,jk->ik', A, B)\nprint('Bug 03 Fixed Shape:', C.shape)",
         "Specify ->ik to retain row index i and column index k in the resulting matrix."),

        ("Bug 04: Incompatible einsum Contraction Dimensions",
         "A = np.ones((3, 4)); B = np.ones((5, 2)); C = np.einsum('ij,jk->ik', A, B)",
         "ValueError: operand has dims on index j that do not match: 4 != 5",
         "Contracted index j has size 4 in operand A and size 5 in operand B.",
         "A = np.ones((3, 4)); B = np.ones((4, 2))\nC = np.einsum('ij,jk->ik', A, B)\nprint('Bug 04 Fixed Shape:', C.shape)",
         "Inner contracted dimensions must have identical sizes."),

        ("Bug 05: Modifying a Broadcasted Read-Only View",
         "v = np.array([1, 2, 3]); b = np.broadcast_to(v, (4, 3)); b[0, 0] = 99",
         "ValueError: assignment destination is read-only",
         "np.broadcast_to sets WRITEABLE = False to prevent multi-cell memory corruption.",
         "v = np.array([1, 2, 3])\nb = np.tile(v, (4, 1))\nb[0, 0] = 99\nprint('Bug 05 Fixed (Writeable Tile):\\n', b)",
         "If mutation is required across tiled blocks, use np.tile or explicitly copy the view."),

        ("Bug 06: Assuming Fancy Indexing Returns a View",
         "a = np.array([10, 20, 30, 40]); b = a[[0, 2]]; b[0] = 999; print(a[0])",
         "Silent Logic Bug: Developer expects a[0] to be 999, but it remains 10.",
         "Fancy indexing with an integer list always returns an independent memory copy.",
         "a = np.array([10, 20, 30, 40])\na[[0, 2]] = [999, 30] # In-place advanced assignment\nprint('Bug 06 Fixed:', a)",
         "Perform assignment directly on the parent array: a[indices] = values."),

        ("Bug 07: Unintended Flattening in argpartition",
         "M = np.array([[50, 10], [20, 80]]); top_k = np.argpartition(M, 1)",
         "Silent Logic Error: Returns 1D index array because axis was omitted.",
         "When axis is omitted, argpartition flattens the array.",
         "M = np.array([[50, 10], [20, 80]])\ntop_k = np.argpartition(M, 1, axis=1)\nprint('Bug 07 Fixed (Per-Row Partition):\\n', top_k)",
         "Always pass explicit axis=... to argpartition when working with matrices."),

        ("Bug 08: np.select Length Mismatch Between Conditions and Choices",
         "x = np.array([10, 20, 30]); conds = [x < 15, x < 25]; choices = ['Low']; res = np.select(conds, choices)",
         "ValueError: list of cases, can't be empty or different length from condlist",
         "condlist has length 2 while choicelist has length 1.",
         "x = np.array([10, 20, 30])\nconds = [x < 15, x < 25]\nchoices = ['Low', 'Medium']\nres = np.select(conds, choices, default='High')\nprint('Bug 08 Fixed:', res)",
         "len(condlist) must equal len(choicelist)."),

        ("Bug 09: np.choose Index Out of Bounds",
         "codes = np.array([0, 1, 3]); choices = ['A', 'B', 'C']; res = np.choose(codes, choices)",
         "ValueError: invalid entry in choice array; choice 3 out of bounds for 3 choices",
         "Code 3 is invalid for 3 choices (valid indices are 0, 1, 2).",
         "codes = np.array([0, 1, 2])\nchoices = ['A', 'B', 'C']\nres = np.choose(codes, choices)\nprint('Bug 09 Fixed:', res)",
         "All selector codes in np.choose must satisfy 0 <= code < len(choices)."),

        ("Bug 10: Inverted rowvar in np.cov",
         "X = np.ones((100, 5)); cov = np.cov(X)",
         "Returns a 100x100 matrix instead of a 5x5 feature covariance matrix.",
         "By default, np.cov treats rows as variables and columns as samples.",
         "X = np.ones((100, 5))\ncov = np.cov(X, rowvar=False)\nprint('Bug 10 Fixed Shape:', cov.shape)",
         "Always set rowvar=False when computing covariance of tabular feature matrices."),

        ("Bug 11: Constant Feature Division by Zero in Normalization",
         "X = np.array([[5.0], [5.0], [5.0]]); X_norm = (X - X.min()) / (X.max() - X.min())",
         "Produces NaN values and RuntimeWarning: invalid value encountered in divide.",
         "Feature is constant; max - min = 0, causing division by zero.",
         "X = np.array([[5.0], [5.0], [5.0]])\nrng_val = X.max() - X.min()\nsafe_rng = 1.0 if rng_val == 0 else rng_val\nX_norm = (X - X.min()) / safe_rng\nprint('Bug 11 Fixed:', X_norm.ravel())",
         "Always guard against zero-variance columns in scaling functions."),

        ("Bug 12: Data Leakage in Train/Test Preprocessing",
         "X = rng.normal(size=(100, 4)); X_scaled = (X - X.mean(axis=0)) / X.std(axis=0); X_tr, X_te = X_scaled[:80], X_scaled[80:]",
         "Silent Data Science Flaw: Test set statistics leak into training standardization parameters.",
         "Scaling before splitting leaks evaluation distribution metadata into the model.",
         "X = rng.normal(size=(100, 4))\nX_tr_raw, X_te_raw = X[:80], X[80:]\nmu, sigma = X_tr_raw.mean(axis=0), X_tr_raw.std(axis=0)\nX_tr = (X_tr_raw - mu) / sigma\nX_te = (X_te_raw - mu) / sigma\nprint('Bug 12 Fixed: Zero Data Leakage verified.')",
         "Always fit scaling parameters strictly on training data, then transform test data."),

        ("Bug 13: Shape Drop in 1D Slicing Causing Matrix Product Failure",
         "X = np.ones((10, 4)); w = np.ones(4); sample = X[0, :]; pred = sample @ w.T",
         "sample is 1D (4,), and w is 1D (4,). Transposing w.T does nothing on 1D vectors.",
         "1D arrays have ndim=1; .T on 1D vector is a no-op.",
         "X = np.ones((10, 4)); w = np.ones(4)\nsample = X[0, :]\npred = sample @ w # or sample.reshape(1, -1) @ w\nprint('Bug 13 Fixed:', pred)",
         "Dot products between 1D vectors require no transposition."),

        ("Bug 14: Non-Contiguous Array Passed to Cython/BLAS",
         "M = np.ones((100, 100)).T; assert M.flags.c_contiguous",
         "AssertionError: Transposed array is F-contiguous, not C-contiguous.",
         "Transposition reverses strides, breaking C-row-major contiguity.",
         "M = np.ones((100, 100)).T\nM_c = np.ascontiguousarray(M)\nprint('Bug 14 Fixed Contiguous?:', M_c.flags.c_contiguous)",
         "Use np.ascontiguousarray() before passing arrays into C extensions."),

        ("Bug 15: Outlier Distortion in Standardization",
         "X = np.array([1.0, 2.0, 3.0, 1000.0]); z = (X - X.mean()) / X.std()",
         "Standard data points [1, 2, 3] end up clumped at z = -0.5 due to extreme outlier 1000.",
         "Mean and standard deviation are not robust to severe outliers.",
         "X = np.array([1.0, 2.0, 3.0, 1000.0])\nmed = np.median(X)\niqr = np.percentile(X, 75) - np.percentile(X, 25)\nz_rob = (X - med) / (iqr if iqr > 0 else 1.0)\nprint('Bug 15 Fixed (Robust Z-scores):', np.round(z_rob, 2))",
         "Use Robust Scaling (Median/IQR) when data contains extreme anomalies."),

        ("Bug 16: Accumulate on Non-Ufunc Function",
         "arr = np.array([1, 2, 3]); np.mean.accumulate(arr)",
         "AttributeError: 'function' object has no attribute 'accumulate'",
         "accumulate is a method of ufuncs (like np.add, np.maximum), not reduction functions like np.mean.",
         "arr = np.array([1, 2, 3])\nrunning_mean = np.cumsum(arr) / np.arange(1, len(arr) + 1)\nprint('Bug 16 Fixed (Running Mean):', running_mean)",
         "Compute running means using cumsum divided by element counts."),

        ("Bug 17: np.diff Dimension Mismatch on Time Series Slices",
         "ts = np.array([10, 20, 30, 40]); diff = np.diff(ts); combo = ts + diff",
         "ValueError: operands could not be broadcast together with shapes (4,) (3,)",
         "np.diff reduces the axis length by 1.",
         "ts = np.array([10, 20, 30, 40])\ndiff = np.diff(ts)\ncombo = ts[1:] + diff\nprint('Bug 17 Fixed Shape:', combo.shape)",
         "Align original series with ts[1:] when combining with first differences."),

        ("Bug 18: Unintended Memory Duplication via np.tile",
         "M = np.ones((1000, 1000)); tiled = np.tile(M, (10, 10))",
         "Consumes 800 MB RAM unnecessarily for a static tensor.",
         "np.tile duplicates physical memory blocks.",
         "M = np.ones((1000, 1000))\n# Use zero-copy broadcast view\nb_view = np.broadcast_to(M, (10, 1000, 1000))\nprint('Bug 18 Fixed: Zero-copy view bytes =', b_view.nbytes, 'vs buffer =', M.nbytes)",
         "Avoid tile when broadcasting can perform the calculation without copying."),

        ("Bug 19: Silent Loss of Batch Axis in Loss Aggregation",
         "loss_matrix = np.ones((32, 10)); total_loss = loss_matrix.mean(axis=1)",
         "Returns 32 individual loss scalars instead of a single scalar optimization objective.",
         "axis=1 preserves the batch dimension.",
         "loss_matrix = np.ones((32, 10))\nscalar_loss = loss_matrix.mean() # Overall scalar\nprint('Bug 19 Fixed Scalar Loss:', scalar_loss)",
         "Omit axis or call .mean() globally to get a single scalar loss."),

        ("Bug 20: Inverted Boolean Mask in Filter Assignment",
         "data = np.array([10, -5, 20, -1]); data[data > 0] = 0",
         "Zeroes out valid positive numbers instead of negative noise.",
         "Condition was inverted.",
         "data = np.array([10, -5, 20, -1])\ndata[data < 0] = 0\nprint('Bug 20 Fixed (ReLU):', data)",
         "Double check relational operator polarity (< vs >)."),

        ("Bug 21: NaN Propagation in Missing Data Imputation",
         "X = np.array([1.0, np.nan, 3.0]); X[np.isnan(X)] = np.mean(X)",
         "Imputes NaN with NaN because np.mean(X) evaluates to nan.",
         "Standard np.mean propagates NaN.",
         "X = np.array([1.0, np.nan, 3.0])\nX[np.isnan(X)] = np.nanmean(X)\nprint('Bug 21 Fixed:', X)",
         "Always use nan-aware statistics (nanmean, nanmedian) for imputations."),

        ("Bug 22: Binary Search on Unsorted Array with searchsorted",
         "unsorted = np.array([50, 10, 30]); idx = np.searchsorted(unsorted, 25)",
         "Returns incorrect index because searchsorted requires a pre-sorted array.",
         "Binary search requires monotonic sorted ordering.",
         "unsorted = np.array([50, 10, 30])\nsorted_arr = np.sort(unsorted)\nidx = np.searchsorted(sorted_arr, 25)\nprint('Bug 22 Fixed (Index in sorted):', idx)",
         "Ensure the reference array is strictly sorted before calling searchsorted."),

        ("Bug 23: Mini-Batch Index Drop on Last Partial Batch",
         "N = 105; b_size = 32; batches = [list(range(i, i+b_size)) for i in range(0, N, b_size)]",
         "Last batch index exceeds array boundaries (105 to 128).",
         "Loop did not bound end index to min(i + b_size, N).",
         "N = 105; b_size = 32\nbatches = [list(range(i, min(i+b_size, N))) for i in range(0, N, b_size)]\nprint('Bug 23 Fixed: Last batch size =', len(batches[-1]))",
         "Always cap batch slices with min(start + batch_size, total_records)."),

        ("Bug 24: Corrupting Shared Memory in Custom Transformer Layers",
         "def layer(X): X[:, 0] += 10.0; return X",
         "Mutates the input tensor X in-place, corrupting residual skip connections.",
         "In-place += mutates the caller's memory buffer directly.",
         "def layer(X): X_out = X.copy(); X_out[:, 0] += 10.0; return X_out\nprint('Bug 24 Fixed: Caller memory protected via copy.')",
         "Make defensive copies when mutating tensors in non-linear pipeline stages."),

        ("Bug 25: Integer Division Precision Loss in Target Scaling",
         "y = np.array([10, 20, 30], dtype=np.int32); y_scaled = y / 100",
         "Works in Python 3, but assigning back to integer array `y[:] = y / 100` truncates all to 0.",
         "Assigning floats to an int32 buffer silently casts to 0.",
         "y = np.array([10, 20, 30], dtype=np.float64)\ny[:] = y / 100.0\nprint('Bug 25 Fixed:', y)",
         "Ensure target arrays are initialized with float dtype before decimal scaling."),

        ("Bug 26: Inconsistent Coordinate Shapes in Advanced 3D Indexing",
         "t = np.ones((4, 5, 6)); res = t[np.array([0, 1]), :, np.array([2, 3, 4])]",
         "IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (2,) (3,)",
         "Indices along axis 0 and axis 2 have incompatible lengths that cannot broadcast.",
         "t = np.ones((4, 5, 6))\nres = t[np.array([0, 1])[:, None], :, np.array([2, 3, 4])]\nprint('Bug 26 Fixed Shape:', res.shape)",
         "Use [:, None] to broadcast coordinate index arrays across different axes."),

        ("Bug 27: Applying Vectorized Ufunc on Object Array",
         "arr = np.array([1.0, '2.0', 3.0], dtype=object); np.sqrt(arr)",
         "TypeError: loop of ufunc does not support argument 0 of type str which has no callable sqrt method",
         "Object arrays contain arbitrary Python pointers, destroying vectorization.",
         "arr = np.array([1.0, '2.0', 3.0], dtype=np.float64)\nres = np.sqrt(arr)\nprint('Bug 27 Fixed:', np.round(res, 3))",
         "Clean and cast object arrays to native numerical dtypes before applying ufuncs."),

        ("Bug 28: np.digitize Out of Bounds with Decreasing Bins",
         "bins = np.array([50, 40, 30]); x = np.array([35]); np.digitize(x, bins)",
         "Produces incorrect bin indices or undefined behavior.",
         "np.digitize assumes bins are strictly monotonically increasing or decreasing.",
         "bins = np.array([30, 40, 50]) # Monotonically increasing\nx = np.array([35])\ncode = np.digitize(x, bins)\nprint('Bug 28 Fixed Bin Code:', code)",
         "Always pass sorted, monotonic bin edges to np.digitize."),

        ("Bug 29: Inverting High-Dimensional Matrix with np.linalg.inv",
         "A = rng.normal(size=(10, 5, 5)); invA = np.linalg.inv(A)",
         "Works for well-conditioned matrices, but crashes with LinAlgError if any matrix in the batch is singular.",
         "inv raises an unhandled exception on singular matrices.",
         "A = np.zeros((2, 3, 3)) # Singular batch!\ninvA = np.linalg.pinv(A) # Moore-Penrose Pseudo-Inverse\nprint('Bug 29 Fixed Shape:', invA.shape)",
         "Use np.linalg.pinv() for batched inversions that may contain ill-conditioned matrices."),

        ("Bug 30: Unintended Transposition in Feature Dot Product",
         "X = np.ones((10, 5)); w = np.ones((5, 1)); pred = X.T @ w",
         "ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0 (size 5 is different from 10)",
         "Transposing X produced (5, 10) @ (5, 1), which fails dimension matching.",
         "X = np.ones((10, 5)); w = np.ones((5, 1))\npred = X @ w\nprint('Bug 30 Fixed Prediction Shape:', pred.shape)",
         "X (N x D) multiplies w (D x 1) directly to produce predictions (N x 1).")
    ]

    for title, broken, err, cause, fix, expl in cases:
        md = f"""### {title}
* **Broken Code:** `{broken}`
* **Expected Problem:** `{err}`
* **Diagnosis:** {cause}
* **Explanation:** {expl}
"""
        cells.append(('markdown', md))
        cells.append(('code', fix))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 08 loaded successfully with {len(cells)} cells.")
