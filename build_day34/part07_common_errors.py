"""
part07_common_errors.py - Section 48: 30 Common NumPy Production Errors for Week 6 Day 34
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 48. Comprehensive Troubleshooting Guide: 30 Common NumPy Errors

In production data science, subtle NumPy bugs can corrupt feature matrices, cause silent training failure in neural networks, or leak memory.
This section details **30 classic NumPy errors**, structured with the required analytical framework:
```text
Problem
  |--> Example
  |--> Why it happens
  |--> Correct solution
  |--> How to prevent it
```
"""))

    errors = [
        ("1. Shape Mismatch in Element-Wise Operations",
         "a = np.array([1, 2, 3]); b = np.array([1, 2]); c = a + b",
         "Arrays must have identical shapes or satisfy broadcasting rules. Shapes (3,) and (2,) share no common or unit dimension.",
         "Ensure dimensions match before operation: a[:2] + b or pad/slice intentionally.",
         "Always verify arr.shape of incoming arrays before executing arithmetic."),

        ("2. Incompatible Broadcasting Shapes",
         "A = np.ones((3, 3)); v = np.array([10, 20]); res = A + v",
         "Broadcasting aligns shapes from the right. A is (3, 3), v is (2,). 3 != 2 and neither is 1, causing ValueError.",
         "v_compatible = np.array([10, 20, 30]); res = A + v_compatible",
         "Write down the shape alignment table right-to-left before combining tensors of differing rank."),

        ("3. Wrong Axis Selection in Aggregations",
         "arr = np.array([[1, 2], [3, 4]]); col_sums = arr.sum(axis=1)",
         "axis=1 collapses columns and computes row totals ([3, 7]). The developer intended column totals ([4, 6]), which requires axis=0.",
         "col_sums = arr.sum(axis=0)",
         "Remember the Dimensional Collapse Rule: axis=k eliminates dimension k."),

        ("4. Out-of-Bounds Indexing Error",
         "arr = np.array([10, 20, 30]); val = arr[3]",
         "NumPy is 0-indexed. An array of size 3 has valid indices 0, 1, 2. Index 3 raises IndexError.",
         "val = arr[2]  # or arr[-1] for last element",
         "Use len(arr) or arr.shape[0] to bound dynamic index pointers."),

        ("5. Incorrect Multi-Dimensional Indexing Syntax",
         "mat = np.array([[1, 2], [3, 4]]); val = mat[0][1]",
         "mat[0][1] works in Python lists by chaining two lookups, but in NumPy it creates an intermediate temporary array, degrading performance and breaking multidimensional slicing.",
         "val = mat[0, 1]  # Single tuple index",
         "Always use comma-separated indices mat[row, col] inside a single set of brackets."),

        ("6. Using Python 'and' / 'or' Instead of Bitwise '&' / '|'",
         "arr = np.array([1, 5, 10]); mask = (arr > 2) and (arr < 8)",
         "Python 'and' calls bool() on the array, which raises 'ValueError: The truth value of an array with more than one element is ambiguous.'",
         "mask = (arr > 2) & (arr < 8)",
         "Always use bitwise operators &, |, ~ for element-wise boolean filtering in NumPy and Pandas."),

        ("7. Forgetting Parentheses in Boolean Compound Expressions",
         "arr = np.array([1, 5, 10]); mask = arr > 2 & arr < 8",
         "In Python operator precedence, bitwise & binds tighter than comparison >. '2 & arr' is evaluated first, producing nonsensical boolean results or TypeError.",
         "mask = (arr > 2) & (arr < 8)",
         "Enclose every individual comparison condition inside parentheses when combining masks."),

        ("8. Confusing Element-Wise Multiplication (*) with Matrix Multiplication (@)",
         "A = np.array([[1, 2], [3, 4]]); B = np.array([[2, 0], [1, 2]]); C = A * B",
         "The * operator computes Hadamard product ([[2, 0], [3, 8]]), not the algebraic matrix dot product ([[4, 4], [10, 8]]).",
         "C = A @ B  # or np.matmul(A, B)",
         "Reserve * strictly for element-wise multiplication; use @ for matrix dot products."),

        ("9. Matrix Multiplication Dimension Incompatibility",
         "A = np.ones((2, 3)); B = np.ones((2, 3)); C = A @ B",
         "Matrix multiplication requires the inner dimensions to match: (M x K) @ (K x N). Here (2 x 3) @ (2 x 3) fails because 3 != 2.",
         "C = A @ B.T  # Transpose B to (3, 2), resulting in (2, 2)",
         "Verify that A.shape[1] == B.shape[0] prior to executing @."),

        ("10. Accidental Mutation via Slicing (View Confusion)",
         "a = np.array([1, 2, 3]); b = a[:2]; b[0] = 99",
         "Slicing in NumPy creates a view sharing memory with 'a'. Mutating 'b' silently mutates 'a'.",
         "b = a[:2].copy(); b[0] = 99",
         "Explicitly invoke .copy() whenever a slice needs to be transformed independently."),

        ("11. Confusing flatten() and ravel()",
         "a = np.array([[1, 2], [3, 4]]); r = a.ravel(); r[0] = 100",
         "ravel() returns a memory view if contiguous, mutating 'a'. The developer expected an isolated 1D copy.",
         "r = a.flatten()  # Always creates a new copy",
         "Use ravel() strictly for read-only iteration; use flatten() when modifying elements."),

        ("12. Reshaping with Incompatible Element Count",
         "arr = np.arange(10); mat = arr.reshape(3, 4)",
         "prod(new_shape) must equal arr.size. 3 * 4 = 12, but arr has only 10 elements.",
         "mat = arr[:8].reshape(2, 4)  # or ensure size matches: np.arange(12).reshape(3, 4)",
         "Check arr.size == np.prod(desired_shape) before reshaping."),

        ("13. Multiple '-1' Wildcards in Reshape Call",
         "arr = np.arange(12); mat = arr.reshape(-1, -1)",
         "NumPy can infer at most one unknown dimension. Supplying multiple -1 flags raises ValueError.",
         "mat = arr.reshape(3, -1)  # Infers 4 columns",
         "Only specify -1 for a single axis in any reshape operation."),

        ("14. Concatenation Along Incompatible Dimension",
         "A = np.ones((2, 3)); B = np.ones((2, 4)); C = np.concatenate([A, B], axis=0)",
         "When concatenating along axis=0, all OTHER dimensions (columns) must match exactly. Here 3 != 4.",
         "C = np.concatenate([A, B], axis=1)  # Row dimensions match (2 == 2)",
         "All axes except the concatenation axis must be identical in size."),

        ("15. Integer Division Truncation in dtype=int",
         "arr = np.array([1, 2, 3]); arr[0] = 5.8",
         "Because arr has dtype=int64, assigning a float silently truncates the decimal part (5.8 becomes 5).",
         "arr = np.array([1, 2, 3], dtype=np.float64); arr[0] = 5.8",
         "Declare arrays as float64 if they will hold decimal values."),

        ("16. Silent Integer Overflow in Fixed-Width Integers",
         "arr = np.array([120, 125, 127], dtype=np.int8); result = arr + 10",
         "Signed int8 max is 127. Adding 10 wraps around to negative numbers without raising an exception.",
         "result = arr.astype(np.int32) + 10",
         "Upcast smaller integer types before performing additions or multiplications."),

        ("17. Testing for NaN with '== np.nan'",
         "arr = np.array([1.0, np.nan, 3.0]); has_nan = (arr == np.nan)",
         "By IEEE 754 standard, NaN != NaN. Comparing with == evaluates to False for every element.",
         "has_nan = np.isnan(arr)",
         "Always use np.isnan() to detect missing values."),

        ("18. Aggregating Over NaNs with Standard Functions",
         "arr = np.array([1.0, np.nan, 3.0]); avg = np.mean(arr)",
         "A single NaN in standard aggregations propagates, resulting in np.nan.",
         "avg = np.nanmean(arr)",
         "Use nan-aware functions (nanmean, nanstd, nansum, nanmedian) on untrusted data."),

        ("19. Passing Loose Dimensions to np.zeros Instead of Shape Tuple",
         "z = np.zeros(2, 3)",
         "The second argument to np.zeros is 'dtype'. Passing 3 causes TypeError: data type not understood.",
         "z = np.zeros((2, 3))  # Shape must be a tuple or list",
         "Always wrap multi-dimensional dimensions in parentheses: np.zeros((rows, cols))."),

        ("20. np.arange Floating-Point Step Inaccuracy",
         "grid = np.arange(0.0, 1.0, 0.1)",
         "Floating-point round-off can cause the stop boundary to be included or excluded unpredictably.",
         "grid = np.linspace(0.0, 1.0, 11)",
         "Use np.linspace whenever working with fractional step sizes."),

        ("21. Confusing np.max() with np.argmax()",
         "scores = np.array([45, 88, 72]); top = np.argmax(scores)",
         "np.argmax returns index 1, not the score 88. Treating top as a score causes incorrect calculations.",
         "top_score = np.max(scores); top_index = np.argmax(scores)",
         "Remember: 'arg' prefix always indicates index / argument."),

        ("22. argmax Flattening Dimension when Axis is Omitted on 2D Matrix",
         "mat = np.array([[10, 50], [90, 20]]); idx = np.argmax(mat)",
         "When axis is omitted, argmax treats the matrix as a flattened 1D array and returns flat index 2.",
         "col_best = np.argmax(mat, axis=0); row_best = np.argmax(mat, axis=1)",
         "Explicitly specify the axis in argmax when working with multi-dimensional matrices."),

        ("23. In-Place Sorting Method (arr.sort()) Returning None",
         "arr = np.array([3, 1, 2]); sorted_arr = arr.sort()",
         "arr.sort() modifies arr in-place and returns None. sorted_arr becomes None!",
         "sorted_arr = np.sort(arr)  # or call arr.sort() without assignment",
         "Distinguish between function np.sort(a) (returns copy) and method a.sort() (in-place)."),

        ("24. Legacy Random State Contamination",
         "np.random.seed(42); val = np.random.rand(5)",
         "Legacy global random state is shared across libraries, causing thread contention and reproducibility bugs.",
         "rng = np.random.default_rng(42); val = rng.random(5)",
         "Always instantiate modern np.random.default_rng() Generator instances."),

        ("25. Assigning String to Homogeneous Float Array",
         "arr = np.array([1.5, 2.5]); arr[0] = 'N/A'",
         "NumPy arrays are strictly homogeneous. Assigning a string to a float array raises ValueError.",
         "arr[0] = np.nan  # Use np.nan for numerical missingness",
         "Never mix data types in a single numerical array; use np.nan for missing indicators."),

        ("26. Unnecessary Memory Duplication via Redundant .copy() in Loops",
         "def proc(arr): return arr.copy().reshape(-1, 1).copy()",
         "Chaining multiple .copy() calls allocates duplicate heap memory buffers, degrading performance.",
         "def proc(arr): return arr.reshape(-1, 1).copy()  # Single copy at final boundary",
         "Profile memory with arr.nbytes and avoid copying unless mutating in-place."),

        ("27. Modifying a Read-Only Array View",
         "arr = np.array([1, 2, 3]); arr.flags.writeable = False; arr[0] = 99",
         "Attempting to mutate an array marked as read-only raises ValueError: assignment destination is read-only.",
         "writeable_arr = arr.copy(); writeable_arr[0] = 99",
         "Check arr.flags.writeable before performing in-place updates on shared buffers."),

        ("28. Using Deprecated np.matrix Instead of ndarray",
         "M = np.matrix([[1, 2], [3, 4]])",
         "np.matrix is officially deprecated by the NumPy steering council because it enforces 2D constraints and breaks interoperability with modern N-D libraries.",
         "M = np.array([[1, 2], [3, 4]])  # Use standard ndarray with @ operator",
         "Never use np.matrix in modern Python data science code."),

        ("29. Inverting Singular Matrix with np.linalg.inv",
         "A = np.array([[1, 2], [2, 4]]); invA = np.linalg.inv(A)",
         "Matrix A has determinant 0 (columns are collinear), raising LinAlgError: Singular matrix.",
         "invA = np.linalg.pinv(A)  # Moore-Penrose Pseudo-Inverse via SVD",
         "Use np.linalg.pinv() or solve() with regularization (ridge penalty) when matrices may be ill-conditioned."),

        ("30. Dimension Loss During 1D Slicing Causing Unexpected Broadcasts",
         "mat = np.ones((3, 3)); row_slice = mat[0, :]; res = mat + row_slice[:, None]",
         "Slicing a row produces a 1D vector (3,). Reshaping with [:, None] turns it into a column (3, 1), broadcasting across rows instead of columns.",
         "res = mat + row_slice  # (3,) broadcasts naturally across rows",
         "Inspect array.shape explicitly after slicing before applying broadcasting.")
    ]

    # Render all 30 errors in code and markdown
    for title, example, why, fix, prevent in errors:
        content = f"""### {title}
* **Flawed Code:** `{example}`
* **Why it happens:** {why}
* **Correct Solution:** `{fix}`
* **How to prevent it:** {prevent}
"""
        cells.append(('markdown', content))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 07 loaded successfully with {len(cells)} cells.")
