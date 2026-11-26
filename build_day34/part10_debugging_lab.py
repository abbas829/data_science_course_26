"""
part10_debugging_lab.py - Section 51: 25 Debugging Lab Exercises for Week 6 Day 34
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 51. NumPy Debugging Lab: 25 Realistic Broken Programs

In professional engineering, fixing buggy numerical code requires diagnosing root mathematical and memory causes.
For each of the **25 broken programs below**, analyze:
1. **The Error Encountered** (Exception or silent numerical corruption)
2. **The Underlying Cause**
3. **The Corrected Code**
4. **The Technical Explanation**
"""))

    debug_cases = [
        ("Bug 01: Shape Mismatch in Element-Wise Addition",
         """# BROKEN CODE:
a = np.array([1, 2, 3, 4])
b = np.array([10, 20])
c = a + b""",
         "ValueError: operands could not be broadcast together with shapes (4,) (2,)",
         "Arrays have incompatible trailing dimensions that cannot be broadcast.",
         """a = np.array([1, 2, 3, 4])
b = np.array([10, 20])
c = a[:2] + b  # Slice matching shape
print("Bug 01 Fixed:", c)""",
         "Either slice 'a' to match 'b', or align dimensions explicitly."),

        ("Bug 02: Axis Inversion in Feature Aggregation",
         """# BROKEN CODE:
# Matrix of 4 students x 3 exams. Goal: Student average scores.
scores = np.array([[80, 90, 100], [70, 75, 80], [60, 65, 70], [90, 95, 95]])
student_averages = scores.mean(axis=0)  # WRONG AXIS!""",
         "Silent Logic Error: Returns 3 exam averages instead of 4 student averages.",
         "axis=0 collapses rows, computing column means. Student means require collapsing columns (axis=1).",
         """scores = np.array([[80, 90, 100], [70, 75, 80], [60, 65, 70], [90, 95, 95]])
student_averages = scores.mean(axis=1)
print("Bug 02 Fixed (Student Means):", np.round(student_averages, 2))""",
         "The Dimensional Collapse Principle dictates that aggregating across rows requires axis=1."),

        ("Bug 03: Chained Bracket Multi-Index Lookup",
         """# BROKEN CODE:
M = np.array([[10, 20], [30, 40]])
val = M[0][1]  # Anti-pattern in NumPy""",
         "Performance Degradation / Sub-optimal memory lookup.",
         "M[0][1] extracts row 0 as a temporary intermediate 1D array, then indexes element 1. It also breaks multi-axis slicing.",
         """M = np.array([[10, 20], [30, 40]])
val = M[0, 1]  # Single tuple lookup
print("Bug 03 Fixed:", val)""",
         "Always index multidimensional ndarrays using single comma-separated coordinates: M[r, c]."),

        ("Bug 04: Out of Bounds Indexing",
         """# BROKEN CODE:
arr = np.array([100, 200, 300])
item = arr[3]""",
         "IndexError: index 3 is out of bounds for axis 0 with size 3",
         "NumPy is 0-indexed; an array of length 3 has maximum index 2.",
         """arr = np.array([100, 200, 300])
item = arr[-1]  # Access last element
print("Bug 04 Fixed:", item)""",
         "Use negative index -1 or bound check against len(arr) - 1."),

        ("Bug 05: Python 'and' in Boolean Array Filtering",
         """# BROKEN CODE:
data = np.array([5, 15, 25, 35])
filtered = data[(data > 10) and (data < 30)]""",
         "ValueError: The truth value of an array with more than one element is ambiguous.",
         "Python 'and' attempts to evaluate bool() on the entire array container.",
         """data = np.array([5, 15, 25, 35])
filtered = data[(data > 10) & (data < 30)]
print("Bug 05 Fixed:", filtered)""",
         "Use bitwise & for element-wise boolean array intersection."),

        ("Bug 06: Missing Parentheses in Compound Boolean Expressions",
         """# BROKEN CODE:
data = np.array([5, 15, 25, 35])
filtered = data[data > 10 & data < 30]""",
         "TypeError or incorrect logic.",
         "Bitwise & has higher operator precedence than comparison >. '10 & data' evaluates first.",
         """data = np.array([5, 15, 25, 35])
filtered = data[(data > 10) & (data < 30)]
print("Bug 06 Fixed:", filtered)""",
         "Always wrap each condition inside parentheses: (cond1) & (cond2)."),

        ("Bug 07: Confusing Element-Wise (*) with Matrix Product (@)",
         """# BROKEN CODE:
A = np.array([[1, 2], [3, 4]])
B = np.array([[2, 0], [1, 2]])
C = A * B  # Wanted matrix multiplication!""",
         "Silent Logic Error: Returns Hadamard element-wise product ([[2, 0], [3, 8]]).",
         "The * operator is strictly element-wise in NumPy.",
         """A = np.array([[1, 2], [3, 4]])
B = np.array([[2, 0], [1, 2]])
C = A @ B  # Matrix product
print("Bug 07 Fixed:\\n", C)""",
         "Use @ or np.matmul for algebraic matrix dot products."),

        ("Bug 08: Incompatible Matrix Multiplication Inner Dimensions",
         """# BROKEN CODE:
A = np.ones((3, 4))
B = np.ones((3, 4))
C = A @ B""",
         "ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 4 is different from 3)",
         "Inner dimensions must match: (3 x 4) @ (3 x 4) fails because 4 != 3.",
         """A = np.ones((3, 4))
B = np.ones((3, 4))
C = A @ B.T  # Transpose B to (4, 3) -> result (3, 3)
print("Bug 08 Fixed Shape:", C.shape)""",
         "Transpose one operand or verify that A.shape[1] == B.shape[0]."),

        ("Bug 09: Accidental View Mutation Corrupting Source Matrix",
         """# BROKEN CODE:
master = np.array([10, 20, 30, 40])
sub = master[:2]
sub[0] = 999  # Corrupts master!""",
         "Silent Data Corruption: master[0] is modified unexpectedly.",
         "Slicing creates a shared memory view, not a copy.",
         """master = np.array([10, 20, 30, 40])
sub = master[:2].copy()  # Explicit copy
sub[0] = 999
print("Bug 09 Fixed: master remains", master)""",
         "Always invoke .copy() when mutating a subset independently."),

        ("Bug 10: Mutating Array via ravel() View",
         """# BROKEN CODE:
mat = np.array([[1, 2], [3, 4]])
flat = mat.ravel()
flat[0] = 777  # Mutates mat!""",
         "Silent Data Corruption: mat is mutated.",
         "ravel() returns a memory view if array is contiguous.",
         """mat = np.array([[1, 2], [3, 4]])
flat = mat.flatten()  # Guaranteed deep copy
flat[0] = 777
print("Bug 10 Fixed: mat remains\\n", mat)""",
         "Use flatten() when creating a 1D copy to mutate."),

        ("Bug 11: Reshaping with Incompatible Element Count",
         """# BROKEN CODE:
arr = np.arange(10)
mat = arr.reshape(3, 4)""",
         "ValueError: cannot reshape array of size 10 into shape (3,4)",
         "Total elements must match: 3 * 4 = 12, but arr has 10.",
         """arr = np.arange(12)
mat = arr.reshape(3, 4)
print("Bug 11 Fixed Shape:", mat.shape)""",
         "Verify arr.size == np.prod(new_shape)."),

        ("Bug 12: Specifying Multiple -1 Dimensions in Reshape",
         """# BROKEN CODE:
arr = np.arange(12)
mat = arr.reshape(-1, -1)""",
         "ValueError: can only specify one unknown dimension",
         "NumPy can infer at most one unknown dimension per reshape call.",
         """arr = np.arange(12)
mat = arr.reshape(3, -1)  # Infers 4 columns
print("Bug 12 Fixed Shape:", mat.shape)""",
         "Only pass -1 to a single axis."),

        ("Bug 13: Incompatible Concatenation Axis",
         """# BROKEN CODE:
A = np.ones((2, 3))
B = np.ones((2, 5))
C = np.concatenate([A, B], axis=0)""",
         "ValueError: all the input array dimensions for the concatenation axis must match exactly, but along dimension 1, the array at index 0 has size 3 and the array at index 1 has size 5",
         "Along axis=0, column counts must match. 3 != 5.",
         """A = np.ones((2, 3))
B = np.ones((2, 5))
C = np.concatenate([A, B], axis=1)  # Concatenate along columns
print("Bug 13 Fixed Shape:", C.shape)""",
         "All axes except the concatenation axis must be identical in size."),

        ("Bug 14: Float Truncation in Integer Array",
         """# BROKEN CODE:
arr = np.array([1, 2, 3], dtype=np.int32)
arr[0] = 4.9  # Silently stores 4!""",
         "Silent Precision Loss: Float 4.9 is truncated to int 4.",
         "The array's dtype is int32, which cannot store fractional parts.",
         """arr = np.array([1, 2, 3], dtype=np.float64)
arr[0] = 4.9
print("Bug 14 Fixed:", arr)""",
         "Declare float dtype if assigning decimal numbers."),

        ("Bug 15: Silent Integer Overflow in int8",
         """# BROKEN CODE:
vals = np.array([120, 125], dtype=np.int8)
result = vals + 10  # Wraps around to negative!""",
         "Silent Numerical Error: 125 + 10 becomes -121.",
         "Signed int8 maximum is 127. Values wrap around modulo 256.",
         """vals = np.array([120, 125], dtype=np.int8)
result = vals.astype(np.int32) + 10
print("Bug 15 Fixed:", result)""",
         "Cast to int32/int64 before arithmetic operations."),

        ("Bug 16: Equality Check for NaN",
         """# BROKEN CODE:
arr = np.array([1.0, np.nan, 3.0])
has_nan = (arr == np.nan)  # All False!""",
         "Silent Logic Error: Returns array of all False.",
         "By IEEE 754 standard, NaN != NaN.",
         """arr = np.array([1.0, np.nan, 3.0])
has_nan = np.isnan(arr)
print("Bug 16 Fixed:", has_nan)""",
         "Always detect missing values using np.isnan(arr)."),

        ("Bug 17: NaN Propagation in Standard Aggregations",
         """# BROKEN CODE:
data = np.array([10.0, np.nan, 30.0])
avg = np.mean(data)  # Evaluates to nan!""",
         "Silent Contamination: Mean evaluates to nan.",
         "Standard aggregations propagate NaN.",
         """data = np.array([10.0, np.nan, 30.0])
avg = np.nanmean(data)
print(f"Bug 17 Fixed: {avg:.1f}")""",
         "Use nanmean, nanstd, nansum on data with possible missing values."),

        ("Bug 18: Passing Loose Dimensions to np.zeros",
         """# BROKEN CODE:
grid = np.zeros(3, 4)""",
         "TypeError: data type not understood",
         "The second parameter to np.zeros is 'dtype'. Passing 4 is invalid.",
         """grid = np.zeros((3, 4))  # Pass shape as tuple
print("Bug 18 Fixed Shape:", grid.shape)""",
         "Enclose multi-dimensional shapes in a tuple: np.zeros((rows, cols))."),

        ("Bug 19: Floating Point Endpoint Drift in np.arange",
         """# BROKEN CODE:
grid = np.arange(0.0, 1.0, 0.1)  # May unpredictably omit 1.0 or produce 10 vs 11 items""",
         "Non-deterministic Grid Spacing.",
         "IEEE 754 precision drift causes rounding errors at step boundaries.",
         """grid = np.linspace(0.0, 1.0, 11)  # Exact 11 points including 1.0
print("Bug 19 Fixed Endpoints:", grid[0], grid[-1])""",
         "Use np.linspace for floating-point intervals."),

        ("Bug 20: argmax Flattening Coordinates",
         """# BROKEN CODE:
M = np.array([[10, 50], [90, 20]])
peak = np.argmax(M)  # Returns flat index 2 instead of (1, 0)""",
         "Incorrect Coordinate Format.",
         "When axis is omitted, argmax returns the flat 1D index.",
         """M = np.array([[10, 50], [90, 20]])
peak_coords = np.unravel_index(np.argmax(M), M.shape)
print("Bug 20 Fixed (2D Coordinates):", peak_coords)""",
         "Use np.unravel_index to map flat argmax to multi-dimensional row/col."),

        ("Bug 21: In-Place Sort Returning None",
         """# BROKEN CODE:
a = np.array([4, 2, 1, 3])
sorted_a = a.sort()  # sorted_a is None!""",
         "TypeError: 'NoneType' object is not subscriptable.",
         "arr.sort() mutates in-place and returns None.",
         """a = np.array([4, 2, 1, 3])
sorted_a = np.sort(a)  # Returns sorted copy
print("Bug 21 Fixed:", sorted_a)""",
         "Use np.sort(a) when assigning to a new variable."),

        ("Bug 22: Division by Zero Generating inf/nan",
         """# BROKEN CODE:
a = np.array([10.0, 20.0, 30.0])
b = np.array([2.0, 0.0, 5.0])
c = a / b  # Produces inf and RuntimeWarning""",
         "RuntimeWarning: divide by zero encountered in divide.",
         "Zero divisor produces infinity.",
         """a = np.array([10.0, 20.0, 30.0])
b = np.array([2.0, 0.0, 5.0])
c = np.divide(a, b, out=np.zeros_like(a), where=(b != 0))
print("Bug 22 Fixed:", c)""",
         "Use np.divide with the 'where' and 'out' arguments to handle zero denominators safely."),

        ("Bug 23: Assigning String to Float Array",
         """# BROKEN CODE:
arr = np.array([1.5, 2.5])
arr[0] = 'Missing'""",
         "ValueError: could not convert string to float",
         "NumPy arrays are strictly homogeneous and cannot store strings in a float buffer.",
         """arr = np.array([1.5, 2.5])
arr[0] = np.nan  # Use np.nan for numerical missingness
print("Bug 23 Fixed:", arr)""",
         "Represent missing numerical data with np.nan."),

        ("Bug 24: Inverting Singular Matrix",
         """# BROKEN CODE:
A = np.array([[1, 2], [2, 4]])
invA = np.linalg.inv(A)""",
         "LinAlgError: Singular matrix",
         "The determinant is 0; row 2 is a linear multiple of row 1.",
         """A = np.array([[1, 2], [2, 4]])
invA = np.linalg.pinv(A)  # Pseudo-inverse via SVD
print("Bug 24 Fixed (Pseudo-Inverse):\\n", np.round(invA, 3))""",
         "Use np.linalg.pinv() for singular or non-square matrices."),

        ("Bug 25: Unintended Column Broadcasting via Slicing",
         """# BROKEN CODE:
# Matrix 3x3, subtract row 0 from all rows
M = np.ones((3, 3))
row0 = M[0, :] # shape (3,)
M_adj = M - row0[:, None] # Accidentally reshaped to (3, 1), broadcasting across rows instead of cols!""",
         "Silent Logic Error: Subtracts row0 transposed across columns.",
         "Unnecessary [:, None] forces column vector broadcasting.",
         """M = np.ones((3, 3))
row0 = M[0, :]
M_adj = M - row0  # Naturally broadcasts (3,) across rows
print("Bug 25 Fixed:\\n", M_adj)""",
         "Keep dimensions aligned with broadcast rules.")
    ]

    for title, broken, err, cause, fix, expl in debug_cases:
        md = f"""### {title}
* **Broken Code:**
```python
{broken}
```
* **Error Encountered:** `{err}`
* **Root Cause:** {cause}
* **Explanation:** {expl}
"""
        cells.append(('markdown', md))
        cells.append(('code', fix))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 10 loaded successfully with {len(cells)} cells.")
